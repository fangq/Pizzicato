/*
 * pzmerge.c - merge bracketed exposures into one HDR photo
 *
 * Each frame is read as linear light: a camera raw through LibRaw at 16 bits
 * with no gamma and no auto-brightness, any other photo through the sRGB
 * curve. The frames are aligned to the middle exposure by median threshold
 * bitmaps (Ward 2003: per-image median thresholds do not care about
 * exposure), on an image pyramid, translation only. Their exposures relative
 * to the middle one come from the pixels both see well (median ratio), or
 * from EXIF (time x ISO / f-number^2) when too few are. Each pixel is then
 * the weighted mean of value / exposure over the frames: clipped and
 * near-black samples are left out, longer exposures (less noise) count more.
 *
 * The result is written as
 *   - a linear DNG (LinearRaw, 16-bit, uncompressed, sRGB primaries): a true
 *     HDR raw for Lightroom, darktable, RawTherapee; BaselineExposure makes
 *     the middle exposure its default look. Its preview (IFD0, a full-size
 *     JPEG) is the tone-mapped merge, which is what viewers show;
 *   - the same tone-mapped merge as a JPEG.
 */
#include "pzcore.h"

#include <libraw/libraw.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int w, h;
    float* rgb;   /* linear, 3 per pixel, 1 = clipped */
    pz_meta meta;
    double ev;    /* exposure relative to the reference (1 = same) */
    double evc[3];  /* the same per channel */
    int dx, dy;   /* where the reference's (x, y) is in this frame: (x+dx, y+dy) */
    uint8_t* g;   /* gray for the alignment */
} frame;

static void set_err(pz_merge_info* info, const char* fmt, const char* a) {
    if (info) {
        snprintf(info->error, sizeof(info->error), fmt, a ? a : "");
    }
}

static float srgb_to_lin(float v) {
    return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f);
}

/* a raw's camera white balance (multipliers), for all the frames: each
 * frame's own differs a little (auto white balance), and the merge would
 * show the difference as colour steps where one frame hands over to the next */
static int raw_wb(const char* path, float* mul) {
    libraw_data_t* lr;
    int ok = 0, k;

    if (pz_format_of(path) != PZ_FMT_RAW || !(lr = libraw_init(0))) {
        return 0;
    }

    if (libraw_open_file(lr, path) == LIBRAW_SUCCESS && lr->color.cam_mul[0] > 0 && lr->color.cam_mul[1] > 0) {
        for (k = 0; k < 4; k++) {
            mul[k] = lr->color.cam_mul[k];
        }

        if (mul[3] <= 0) {
            mul[3] = mul[1];
        }

        ok = 1;
    }

    libraw_close(lr);
    return ok;
}

/* a frame as linear RGB, upright; wb: the raw white balance to use, or NULL */
static int load_linear(const char* path, frame* f, const float* wb) {
    memset(&f->meta, 0, sizeof(f->meta));
    pz_probe(path, &f->meta);

    if (pz_format_of(path) == PZ_FMT_RAW) {
        libraw_data_t* lr = libraw_init(0);
        int rc = -1, err = 0;

        if (!lr) {
            return -1;
        }

        lr->params.output_bps = 16;
        lr->params.gamm[0] = 1.0;
        lr->params.gamm[1] = 1.0;
        lr->params.no_auto_bright = 1;
        lr->params.use_camera_wb = 1;
        lr->params.output_color = 1; /* sRGB primaries, linear */
        lr->params.user_qual = 3;    /* AHD */
        lr->params.highlight = 0;    /* clip: clipped samples are left out anyway */

        if (wb) {
            int k;

            for (k = 0; k < 4; k++) {
                lr->params.user_mul[k] = wb[k];
            }
        }

        if (libraw_open_file(lr, path) == LIBRAW_SUCCESS && libraw_unpack(lr) == LIBRAW_SUCCESS &&
                libraw_dcraw_process(lr) == LIBRAW_SUCCESS) {
            libraw_processed_image_t* pi = libraw_dcraw_make_mem_image(lr, &err);

            if (pi && pi->colors == 3 && pi->bits == 16) {
                size_t n = (size_t)pi->width * pi->height, i;
                const uint16_t* s = (const uint16_t*)pi->data;
                f->w = pi->width;
                f->h = pi->height;
                f->rgb = (float*)malloc(n * 3 * sizeof(float));

                if (f->rgb) {
                    #pragma omp parallel for schedule(static)

                    for (i = 0; i < n * 3; i++) {
                        f->rgb[i] = s[i] * (1.f / 65535.f);
                    }

                    rc = 0;
                }
            }

            if (pi) {
                libraw_dcraw_clear_mem(pi);
            }
        }

        libraw_close(lr);
        return rc;
    } else {
        pz_image img = {0, 0, NULL};
        pz_meta m;
        float lut[256];
        size_t n, i;
        int k;

        if (pz_load(path, 0, 0, PZ_RAW_FULL, &img, &m) != 0) {
            return -1;
        }

        for (k = 0; k < 256; k++) {
            lut[k] = srgb_to_lin(k / 255.f);
        }

        n = (size_t)img.w * img.h;
        f->w = img.w;
        f->h = img.h;
        f->rgb = (float*)malloc(n * 3 * sizeof(float));

        if (!f->rgb) {
            pz_free(&img);
            return -1;
        }

        for (i = 0; i < n; i++) {
            uint32_t p = img.px[i];
            f->rgb[3 * i] = lut[(p >> 16) & 255];
            f->rgb[3 * i + 1] = lut[(p >> 8) & 255];
            f->rgb[3 * i + 2] = lut[p & 255];
        }

        pz_free(&img);
        return 0;
    }
}

static inline float lum(const float* p) {
    return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
}

/* ---- alignment: median threshold bitmaps on a pyramid ---- */

typedef struct {
    int w, h;
    uint8_t* tb;  /* above the median */
    uint8_t* eb;  /* not within 4 of the median (decided) */
} mtb;

static void mtb_make(const uint8_t* g, int w, int h, mtb* m) {
    int hist[256] = {0}, med = 0, acc = 0;
    size_t n = (size_t)w * h, i;

    for (i = 0; i < n; i++) {
        hist[g[i]]++;
    }

    while (med < 255 && (acc += hist[med]) * 2 < (int64_t)n) {
        med++;
    }

    m->w = w;
    m->h = h;
    m->tb = (uint8_t*)malloc(n);
    m->eb = (uint8_t*)malloc(n);

    for (i = 0; i < n; i++) {
        m->tb[i] = g[i] > med;
        m->eb[i] = g[i] > med + 4 || g[i] < med - 4;
    }
}

static uint8_t* half_gray(const uint8_t* g, int w, int h, int* ow, int* oh) {
    int W = w / 2, H = h / 2, x, y;
    uint8_t* o = (uint8_t*)malloc((size_t)W * H);

    for (y = 0; y < H; y++) {
        for (x = 0; x < W; x++) {
            const uint8_t* p = g + (size_t)(2 * y) * w + 2 * x;
            o[(size_t)y * W + x] = (uint8_t)((p[0] + p[1] + p[w] + p[w + 1] + 2) / 4);
        }
    }

    *ow = W;
    *oh = H;
    return o;
}

/* the XOR count of a and b shifted by (dx, dy), over pixels decided in both */
static int64_t mtb_cost(const mtb* a, const mtb* b, int dx, int dy) {
    int64_t c = 0;
    int y;

    #pragma omp parallel for reduction(+:c) schedule(static)

    for (y = 0; y < a->h; y++) {
        int yy = y + dy, x;

        if (yy < 0 || yy >= b->h) {
            continue;
        }

        for (x = 0; x < a->w; x++) {
            int xx = x + dx;
            size_t i = (size_t)y * a->w + x, j;

            if (xx < 0 || xx >= b->w) {
                continue;
            }

            j = (size_t)yy * b->w + xx;
            c += (a->tb[i] ^ b->tb[j]) & a->eb[i] & b->eb[j];
        }
    }

    return c;
}

#define MTB_LEVELS 6

/* where ref's pixels are in img: (dx, dy), up to +-2^MTB_LEVELS px */
static void mtb_align(const uint8_t* gref, const uint8_t* gimg, int w, int h, int* dx, int* dy) {
    const uint8_t* pr[MTB_LEVELS + 1], *pi[MTB_LEVELS + 1];
    int pw[MTB_LEVELS + 1], ph[MTB_LEVELS + 1], L, k, sx = 0, sy = 0;

    pr[0] = gref;
    pi[0] = gimg;
    pw[0] = w;
    ph[0] = h;

    for (L = 1; L <= MTB_LEVELS && pw[L - 1] >= 64 && ph[L - 1] >= 64; L++) {
        pr[L] = half_gray(pr[L - 1], pw[L - 1], ph[L - 1], &pw[L], &ph[L]);
        pi[L] = half_gray(pi[L - 1], pw[L - 1], ph[L - 1], &pw[L], &ph[L]);
    }

    for (k = L - 1; k >= 0; k--) {
        mtb a, b;
        int64_t best = -1;
        int bx = 0, by = 0, i, j;

        mtb_make(pr[k], pw[k], ph[k], &a);
        mtb_make(pi[k], pw[k], ph[k], &b);
        sx *= 2;
        sy *= 2;

        for (j = -1; j <= 1; j++) {
            for (i = -1; i <= 1; i++) {
                int64_t c = mtb_cost(&a, &b, sx + i, sy + j);

                if (best < 0 || c < best) {
                    best = c;
                    bx = sx + i;
                    by = sy + j;
                }
            }
        }

        sx = bx;
        sy = by;
        free(a.tb);
        free(a.eb);
        free(b.tb);
        free(b.eb);
    }

    for (k = 1; k < L; k++) {
        free((void*)pr[k]);
        free((void*)pi[k]);
    }

    *dx = sx;
    *dy = sy;
}

/* ---- the DNG ---- */

typedef struct {
    uint8_t* b;
    size_t n, cap;
} buf;

static void put(buf* o, const void* p, size_t n) {
    if (o->n + n > o->cap) {
        size_t c = o->cap ? o->cap : 4096;

        while (c < o->n + n) {
            c *= 2;
        }

        o->b = (uint8_t*)realloc(o->b, c);
        o->cap = c;
    }

    memcpy(o->b + o->n, p, n);
    o->n += n;
}

static void put16(buf* o, uint16_t v) {
    put(o, &v, 2);
}

static void put32(buf* o, uint32_t v) {
    put(o, &v, 4);
}

static void set32(buf* o, size_t at, uint32_t v) {
    memcpy(o->b + at, &v, 4);
}

typedef struct {
    uint16_t tag, type;
    uint32_t count;
    const void* data;  /* count values of type */
    uint32_t value;    /* when data is NULL: one value of SHORT/LONG */
} tifftag;

static int tsize(uint16_t type) {
    switch (type) {
        case 1:
        case 2:
        case 7:
            return 1;

        case 3:
            return 2;

        case 4:
        case 9:
            return 4;

        default:
            return 8; /* RATIONAL, SRATIONAL */
    }
}

/* an IFD at the end of o (tags sorted by number), its out-of-line values
 * after it; returns the IFD's offset; the next-IFD link is 0. Offsets of
 * the entries whose values are patched later go to at[k] for tag patch[k]. */
static uint32_t put_ifd(buf* o, tifftag* t, int nt, const uint16_t* patch, size_t* at, int np) {
    uint32_t off, extra;
    int i, k;

    if (o->n & 1) {
        put(o, "", 1);
    }

    off = (uint32_t)o->n;
    extra = off + 2 + 12 * nt + 4;
    put16(o, (uint16_t)nt);

    for (i = 0; i < nt; i++) {
        uint32_t sz = (uint32_t)tsize(t[i].type) * t[i].count;
        put16(o, t[i].tag);
        put16(o, t[i].type);
        put32(o, t[i].count);

        for (k = 0; k < np; k++) {
            if (patch[k] == t[i].tag) {
                at[k] = o->n;
            }
        }

        if (!t[i].data) {
            if (t[i].type == 3) {
                put16(o, (uint16_t)t[i].value);
                put16(o, 0);
            } else {
                put32(o, t[i].value);
            }
        } else if (sz <= 4) {
            uint8_t v[4] = {0, 0, 0, 0};
            memcpy(v, t[i].data, sz);
            put(o, v, 4);
        } else {
            put32(o, extra);
            extra += (sz + 1) & ~1u;
        }
    }

    put32(o, 0);

    for (i = 0; i < nt; i++) {
        uint32_t sz = (uint32_t)tsize(t[i].type) * t[i].count;

        if (t[i].data && sz > 4) {
            put(o, t[i].data, sz);

            if (sz & 1) {
                put(o, "", 1);
            }
        }
    }

    return off;
}

static int write_dng(const char* path, const float* R, int W, int H, float scale, float baseline,
                     const unsigned char* jpg, unsigned long jlen, const pz_meta* m) {
    buf o = {NULL, 0, 0};
    FILE* fp;
    size_t n = (size_t)W * H, i;
    size_t at0[2], at1[1], atx[1];
    uint32_t raw_off, jpg_off, ifd1, exif, ifd0;
    char date[20] = "", model[96];
    int ok;

    /* header; IFD0 is linked at the end */
    put(&o, "II", 2);
    put16(&o, 42);
    put32(&o, 0);

    /* the raw data */
    raw_off = (uint32_t)o.n;

    for (i = 0; i < n * 3; i++) {
        float v = R[i] * scale;
        put16(&o, (uint16_t)(v <= 0 ? 0 : v >= 65535.f ? 65535 : lrintf(v)));
    }

    jpg_off = (uint32_t)o.n;
    put(&o, jpg, jlen);

    if (m->taken > 0) {
        time_t tt = (time_t)m->taken;
        struct tm tm;
        gmtime_r(&tt, &tm);
        strftime(date, sizeof(date), "%Y:%m:%d %H:%M:%S", &tm);
    }

    /* the raw IFD */
    {
        static const uint16_t bps[3] = {16, 16, 16};
        uint32_t len = (uint32_t)(n * 6);
        tifftag t[] = {
            {254, 4, 1, NULL, 0},           /* NewSubFileType: main */
            {256, 4, 1, NULL, (uint32_t)W},
            {257, 4, 1, NULL, (uint32_t)H},
            {258, 3, 3, bps, 0},
            {259, 3, 1, NULL, 1},           /* uncompressed */
            {262, 3, 1, NULL, 34892},       /* LinearRaw */
            {273, 4, 1, NULL, raw_off},
            {277, 3, 1, NULL, 3},
            {278, 4, 1, NULL, (uint32_t)H},
            {279, 4, 1, NULL, len},
            {284, 3, 1, NULL, 1},
            {50717, 4, 1, NULL, 65535},     /* WhiteLevel */
        };
        ifd1 = put_ifd(&o, t, (int)(sizeof(t) / sizeof(t[0])), NULL, NULL, 0);
    }

    /* EXIF: when, and the middle exposure */
    {
        uint32_t et[2] = {0, 1}, fn[2] = {0, 1};
        uint16_t iso = (uint16_t)(m->iso > 0 ? m->iso : 0);
        tifftag t[4];
        int k = 0;

        if (m->exposure > 0) {
            if (m->exposure < 1) {
                et[0] = 1;
                et[1] = (uint32_t)lrintf(1.f / m->exposure);
            } else {
                et[0] = (uint32_t)lrintf(m->exposure * 10);
                et[1] = 10;
            }

            t[k++] = (tifftag) {
                33434, 5, 1, et, 0
            };
        }

        if (m->fnumber > 0) {
            fn[0] = (uint32_t)lrintf(m->fnumber * 10);
            fn[1] = 10;
            t[k++] = (tifftag) {
                33437, 5, 1, fn, 0
            };
        }

        if (iso) {
            t[k++] = (tifftag) {
                34855, 3, 1, NULL, iso
            };
        }

        if (date[0]) {
            t[k++] = (tifftag) {
                36867, 2, 20, date, 0
            };
        }

        exif = k ? put_ifd(&o, t, k, NULL, NULL, 0) : 0;
        (void)atx;
    }

    /* IFD0: the preview (a full-size JPEG) and the DNG tags */
    {
        static const uint8_t ver[4] = {1, 4, 0, 0}, back[4] = {1, 1, 0, 0};
        static const uint16_t bps8[3] = {8, 8, 8};
        /* XYZ (D65) -> linear sRGB, in DNG's SRATIONAL / 10000 */
        static const int32_t cm[18] = {
            32406, 10000, -15372, 10000, -4986, 10000,
            -9689, 10000, 18758, 10000, 415, 10000,
            557, 10000, -2040, 10000, 10570, 10000
        };
        static const uint32_t neutral[6] = {1, 1, 1, 1, 1, 1};
        int32_t be[2] = {(int32_t)lrintf(baseline * 100), 100};
        char make[40], ucm[128];
        uint32_t subifd = ifd1;
        static const uint16_t patch[2] = {273, 279};

        snprintf(make, sizeof(make), "%s", m->make[0] ? m->make : "Pizzicato");
        snprintf(model, sizeof(model), "%s", m->model[0] ? m->model : "HDR");
        snprintf(ucm, sizeof(ucm), "%s %s (Pizzicato HDR merge)", make, model);
        tifftag t[] = {
            {254, 4, 1, NULL, 1},           /* NewSubFileType: a preview */
            {256, 4, 1, NULL, (uint32_t)W},
            {257, 4, 1, NULL, (uint32_t)H},
            {258, 3, 3, bps8, 0},
            {259, 3, 1, NULL, 7},           /* JPEG */
            {262, 3, 1, NULL, 6},           /* YCbCr */
            {271, 2, (uint32_t)strlen(make) + 1, make, 0},
            {272, 2, (uint32_t)strlen(model) + 1, model, 0},
            {273, 4, 1, NULL, jpg_off},
            {274, 3, 1, NULL, 1},           /* upright */
            {277, 3, 1, NULL, 3},
            {278, 4, 1, NULL, (uint32_t)H},
            {279, 4, 1, NULL, (uint32_t)jlen},
            {305, 2, 10, "Pizzicato", 0},
            {306, 2, date[0] ? 20 : 1, date[0] ? date : "", 0},
            {330, 4, 1, NULL, subifd},      /* SubIFDs: the raw */
            {34665, 4, 1, NULL, exif},      /* EXIF */
            {50706, 1, 4, ver, 0},          /* DNGVersion */
            {50707, 1, 4, back, 0},         /* DNGBackwardVersion */
            {50708, 2, (uint32_t)strlen(ucm) + 1, ucm, 0},
            {50721, 10, 9, cm, 0},          /* ColorMatrix1 */
            {50728, 5, 3, neutral, 0},      /* AsShotNeutral */
            {50730, 10, 1, be, 0},          /* BaselineExposure */
            {50778, 3, 1, NULL, 21},        /* CalibrationIlluminant1: D65 */
        };
        int nt = (int)(sizeof(t) / sizeof(t[0]));

        if (!exif) { /* drop the EXIF link */
            memmove(&t[16], &t[17], sizeof(tifftag) * (size_t)(nt - 17));
            nt--;
        }

        ifd0 = put_ifd(&o, t, nt, patch, at0, 2);
        (void)at1;
    }

    set32(&o, 4, ifd0);
    fp = fopen(path, "wb");
    ok = fp && fwrite(o.b, 1, o.n, fp) == o.n;

    if (fp) {
        ok = (fclose(fp) == 0) && ok;
    }

    free(o.b);
    return ok ? 0 : -1;
}

/* the median of a[0..n-1] (reordered), by a quick selection */
static float median_of(float* a, size_t n) {
    size_t lo = 0, hi = n - 1, k = n / 2;

    while (lo < hi) {
        float piv = a[(lo + hi) / 2];
        size_t i = lo, j = hi;

        while (i <= j) {
            while (a[i] < piv) {
                i++;
            }

            while (a[j] > piv) {
                j--;
            }

            if (i <= j) {
                float t = a[i];
                a[i] = a[j];
                a[j] = t;
                i++;

                if (j == 0) {
                    break;
                }

                j--;
            }
        }

        if (k <= j) {
            hi = j;
        } else if (k >= i) {
            lo = i;
        } else {
            break;
        }
    }

    return a[k];
}

/* ---- the merge ---- */

int pz_hdr_merge(const char* const* paths, int n, const char* out_dng, const char* out_jpg,
                 float tone, pz_merge_info* info) {
    frame f[PZ_MERGE_MAX];
    int i, ref = 0, W, H, rc = -1;
    double e[PZ_MERGE_MAX];
    float* R = NULL;
    size_t np, p;
    pz_image tm = {0, 0, NULL};
    float wb[4], *wm[PZ_MERGE_MAX];
    int have_wb, bs = 4, bw, bh, rb;

    memset(wm, 0, sizeof(wm));

    if (info) {
        memset(info, 0, sizeof(*info));
    }

    if (n < 2 || n > PZ_MERGE_MAX) {
        set_err(info, "merge 2 to 5 photos%s", NULL);
        return -1;
    }

    have_wb = raw_wb(paths[0], wb);

    memset(f, 0, sizeof(f));

    for (i = 0; i < n; i++) {
        if (load_linear(paths[i], &f[i], have_wb ? wb : NULL) != 0) {
            set_err(info, "cannot read %s", paths[i]);
            goto done;
        }

        if (i > 0 && (f[i].w != f[0].w || f[i].h != f[0].h)) {
            set_err(info, "%s is not the same size as the others", paths[i]);
            goto done;
        }
    }

    W = f[0].w;
    H = f[0].h;
    np = (size_t)W * H;

    /* EXIF exposures (time x ISO / N^2); the reference is the middle one */
    for (i = 0; i < n; i++) {
        const pz_meta* m = &f[i].meta;
        e[i] = m->exposure > 0 ? m->exposure * (m->iso > 0 ? m->iso : 100) /
               (m->fnumber > 0 ? m->fnumber * m->fnumber : 1) : 0;
    }

    {
        int order[PZ_MERGE_MAX], j, k, have = 1;
        double mean[PZ_MERGE_MAX];

        for (i = 0; i < n; i++) {
            have &= e[i] > 0;
            mean[i] = 0;

            for (p = 0; p < np; p += 97) {
                mean[i] += lum(f[i].rgb + 3 * p);
            }
        }

        for (i = 0; i < n; i++) {
            order[i] = i;
        }

        for (i = 0; i < n; i++) {
            for (j = i + 1; j < n; j++) {
                double a = have ? e[order[i]] : mean[order[i]], b = have ? e[order[j]] : mean[order[j]];

                if (b < a) {
                    k = order[i];
                    order[i] = order[j];
                    order[j] = k;
                }
            }
        }

        ref = order[n / 2];
    }

    /* gray for the alignment: each frame's own tones (MTB does not mind) */
    for (i = 0; i < n; i++) {
        f[i].g = (uint8_t*)malloc(np);

        if (!f[i].g) {
            goto done;
        }

        #pragma omp parallel for schedule(static)

        for (p = 0; p < np; p++) {
            float v = lum(f[i].rgb + 3 * p);
            f[i].g[p] = (uint8_t)lrintf(255.f * sqrtf(v > 1 ? 1 : v < 0 ? 0 : v));
        }
    }

    for (i = 0; i < n; i++) {
        if (i != ref) {
            mtb_align(f[ref].g, f[i].g, W, H, &f[i].dx, &f[i].dy);
        }
    }

    /* exposures from the pixels both frames see well (all channels between
     * 2% and 80% in both); EXIF when too few. Also per channel: the frames'
     * colour balance differs by a few percent even with one white balance,
     * which would show as a colour step where one frame hands over */
    for (i = 0; i < n; i++) {
        float* rat[4];
        size_t cnt = 0;
        int c;

        f[i].ev = 1;
        f[i].evc[0] = f[i].evc[1] = f[i].evc[2] = 1;

        if (i == ref) {
            continue;
        }

        for (c = 0; c < 4; c++) {
            rat[c] = (float*)malloc(sizeof(float) * (np / 16 + 1));
        }

        for (p = 0; rat[0] && rat[1] && rat[2] && rat[3] && p < np; p += 16) {
            int x = (int)(p % W) + f[i].dx, y = (int)(p / W) + f[i].dy, ok = 1;
            const float* va, *vb;

            if (x < 0 || y < 0 || x >= W || y >= H) {
                continue;
            }

            va = f[ref].rgb + 3 * p;
            vb = f[i].rgb + 3 * ((size_t)y * W + x);

            for (c = 0; c < 3; c++) {
                ok &= va[c] > 0.02f && va[c] < 0.8f && vb[c] > 0.02f && vb[c] < 0.8f;
            }

            if (ok) {
                for (c = 0; c < 3; c++) {
                    rat[c][cnt] = vb[c] / va[c];
                }

                rat[3][cnt++] = lum(vb) / lum(va);
            }
        }

        if (cnt > 2000) {
            f[i].ev = median_of(rat[3], cnt);

            for (c = 0; c < 3; c++) {
                f[i].evc[c] = median_of(rat[c], cnt);
            }
        } else if (e[i] > 0 && e[ref] > 0) {
            f[i].ev = e[i] / e[ref];
            f[i].evc[0] = f[i].evc[1] = f[i].evc[2] = f[i].ev;
        }

        for (c = 0; c < 4; c++) {
            free(rat[c]);
        }
    }

    /* each frame's weight: 1 where it is well exposed, fading out towards
     * clipping (from 0.75 of white) and towards black. Per pixel, the
     * frame that carries a pixel would change along brightness contours, and
     * any small disagreement between frames shows there as a step; so the
     * weights are made smooth in space: on 4 x 4 blocks, eroded (each block
     * the least of its neighbourhood) and then blurred over the same reach,
     * which never gives a clipped pixel any weight but spreads each
     * hand-over across ~0.25% of the photo */
    bw = (W + bs - 1) / bs;
    bh = (H + bs - 1) / bs;
    rb = (int)lrintf(0.0025f * (W > H ? W : H) / bs);
    rb = rb < 1 ? 1 : rb;

    for (i = 0; i < n; i++) {
        float* t;
        int by;

        wm[i] = (float*)malloc(sizeof(float) * (size_t)bw * bh);
        t = (float*)malloc(sizeof(float) * (size_t)bw * bh);

        if (!wm[i] || !t) {
            free(t);
            set_err(info, "out of memory%s", NULL);
            goto done;
        }

        #pragma omp parallel for schedule(static)

        for (by = 0; by < bh; by++) {
            int bx;

            for (bx = 0; bx < bw; bx++) {
                float mn = 1;
                int x, y;

                for (y = by * bs; y < by * bs + bs && y < H; y++) {
                    for (x = bx * bs; x < bx * bs + bs && x < W; x++) {
                        int xx = x + f[i].dx, yy = y + f[i].dy;
                        float w = 0;

                        if (xx >= 0 && yy >= 0 && xx < W && yy < H) {
                            const float* v = f[i].rgb + 3 * ((size_t)yy * W + xx);
                            float mx = v[0] > v[1] ? (v[0] > v[2] ? v[0] : v[2]) : (v[1] > v[2] ? v[1] : v[2]);
                            w = mx >= 0.97f ? 0 : mx > 0.75f ? (0.97f - mx) / 0.22f : 1;
                            w *= mx < 0.002f ? 0.05f : mx < 0.02f ? mx / 0.02f : 1;
                        }

                        mn = w < mn ? w : mn;
                    }
                }

                wm[i][(size_t)by * bw + bx] = mn;
            }
        }

        /* erode (a min over rb + 1 blocks, rows then columns), then two box
         * blurs of rb / 2 + 1 */
        {
            int er = rb + 1, k, pass;

            for (by = 0; by < bh; by++) {
                int bx;

                for (bx = 0; bx < bw; bx++) {
                    float mn = 1;

                    for (k = bx - er; k <= bx + er; k++) {
                        float v = k >= 0 && k < bw ? wm[i][(size_t)by * bw + k] : 1;
                        mn = v < mn ? v : mn;
                    }

                    t[(size_t)by * bw + bx] = mn;
                }
            }

            for (by = 0; by < bh; by++) {
                int bx;

                for (bx = 0; bx < bw; bx++) {
                    float mn = 1;

                    for (k = by - er; k <= by + er; k++) {
                        float v = k >= 0 && k < bh ? t[(size_t)k * bw + bx] : 1;
                        mn = v < mn ? v : mn;
                    }

                    wm[i][(size_t)by * bw + bx] = mn;
                }
            }

            for (pass = 0; pass < 2; pass++) {
                int br = rb / 2 + 1;

                for (by = 0; by < bh; by++) {
                    int bx;

                    for (bx = 0; bx < bw; bx++) {
                        float acc = 0;
                        int cnt = 0;

                        for (k = bx - br; k <= bx + br; k++) {
                            if (k >= 0 && k < bw) {
                                acc += wm[i][(size_t)by * bw + k];
                                cnt++;
                            }
                        }

                        t[(size_t)by * bw + bx] = acc / cnt;
                    }
                }

                for (by = 0; by < bh; by++) {
                    int bx;

                    for (bx = 0; bx < bw; bx++) {
                        float acc = 0;
                        int cnt = 0;

                        for (k = by - br; k <= by + br; k++) {
                            if (k >= 0 && k < bh) {
                                acc += t[(size_t)k * bw + bx];
                                cnt++;
                            }
                        }

                        wm[i][(size_t)by * bw + bx] = acc / cnt;
                    }
                }
            }
        }

        free(t);
    }

    /* the merge, in the reference's units (1 = its white) */
    R = (float*)malloc(np * 3 * sizeof(float));

    if (!R) {
        set_err(info, "out of memory%s", NULL);
        goto done;
    }

    {
        int lo = ref, hi = ref;

        for (i = 0; i < n; i++) {
            lo = f[i].ev < f[lo].ev ? i : lo;
            hi = f[i].ev > f[hi].ev ? i : hi;
        }

        #pragma omp parallel for schedule(static)

        for (p = 0; p < np; p++) {
            int x = (int)(p % W), y = (int)(p / W), j, c, any = 0;
            double s[3] = {0, 0, 0}, ws = 0;

            for (j = 0; j < n; j++) {
                int xx = x + f[j].dx, yy = y + f[j].dy;
                const float* v;
                float mx, w;

                if (xx < 0 || yy < 0 || xx >= W || yy >= H) {
                    continue;
                }

                v = f[j].rgb + 3 * ((size_t)yy * W + xx);
                mx = v[0] > v[1] ? (v[0] > v[2] ? v[0] : v[2]) : (v[1] > v[2] ? v[1] : v[2]);
                any = 1;

                /* the smooth weight (bilinear between blocks), never for a
                 * clipped sample; longer exposures count more */
                {
                    float fx = (x + 0.5f) / bs - 0.5f, fy = (y + 0.5f) / bs - 0.5f, ax, ay;
                    int x0, y0, x1, y1;
                    const float* m = wm[j];

                    fx = fx < 0 ? 0 : fx;
                    fy = fy < 0 ? 0 : fy;
                    x0 = (int)fx;
                    y0 = (int)fy;
                    ax = fx - x0;
                    ay = fy - y0;
                    x0 = x0 < bw ? x0 : bw - 1;
                    y0 = y0 < bh ? y0 : bh - 1;
                    x1 = x0 + 1 < bw ? x0 + 1 : x0;
                    y1 = y0 + 1 < bh ? y0 + 1 : y0;
                    w = (m[(size_t)y0 * bw + x0] * (1 - ax) + m[(size_t)y0 * bw + x1] * ax) * (1 - ay) +
                        (m[(size_t)y1 * bw + x0] * (1 - ax) + m[(size_t)y1 * bw + x1] * ax) * ay;
                }

                if (mx >= 0.97f) {
                    w = 0;
                }

                w *= (float)f[j].ev;

                for (c = 0; c < 3; c++) {
                    s[c] += w * v[c] / f[j].evc[c];
                }

                ws += w;
            }

            if (ws > 1e-9) {
                for (c = 0; c < 3; c++) {
                    R[3 * p + c] = (float)(s[c] / ws);
                }
            } else if (!any) {
                R[3 * p] = R[3 * p + 1] = R[3 * p + 2] = 0;
            } else {
                /* clipped everywhere: the shortest exposure; black: the longest */
                const frame* g = &f[lo];
                int xx = x + g->dx, yy = y + g->dy;

                if (!any || xx < 0 || yy < 0 || xx >= W || yy >= H) {
                    g = &f[ref];
                    xx = x;
                    yy = y;
                }

                for (c = 0; c < 3; c++) {
                    float v = g->rgb[3 * ((size_t)yy * W + xx) + c];
                    R[3 * p + c] = v < 0.02f ? f[hi].rgb[3 * p + c] / (float)f[hi].evc[c] : v / (float)g->evc[c];
                }
            }
        }
    }

    if (getenv("PZ_MERGE_DUMP")) { /* debugging: the radiance and the frames */
        FILE* df = fopen(getenv("PZ_MERGE_DUMP"), "wb");

        if (df) {
            fwrite(&W, 4, 1, df);
            fwrite(&H, 4, 1, df);
            fwrite(R, sizeof(float), np * 3, df);

            for (i = 0; i < n; i++) {
                fwrite(&f[i].dx, 4, 1, df);
                fwrite(&f[i].dy, 4, 1, df);
                fwrite(&f[i].ev, 8, 1, df);
                fwrite(f[i].rgb, sizeof(float), np * 3, df);
            }

            fclose(df);
        }
    }

    for (i = 0; i < n; i++) {
        free(f[i].rgb);
        f[i].rgb = NULL;
    }

    /* an exposure for the merge: brackets from a phone or of a dim scene
     * can sit far below white; bring the bright end (99th percentile of
     * luminance) to 0.9, never darker than the middle frame */
    {
        int hist[4096] = {0}, k;
        size_t cnt = 0, m = 0;
        double g;

        for (p = 0; p < np; p += 7, m++) {
            k = (int)(log2f(lum(R + 3 * p) + 1e-6f) * 128 + 2048);
            hist[k < 0 ? 0 : k > 4095 ? 4095 : k]++;
        }

        for (k = 4095; k > 0 && cnt * 100 < m; k--) {
            cnt += hist[k];
        }

        g = 0.9 / exp2((k - 2048) / 128.0);
        g = g < 1 ? 1 : g > 64 ? 64 : g;

        if (g > 1.01) {
            #pragma omp parallel for schedule(static)

            for (p = 0; p < np * 3; p++) {
                R[p] *= (float)g;
            }
        }

        if (info) {
            info->gain_ev = (float)log2(g);
        }
    }

    /* the tone-mapped merge */
    if (pz_alloc(&tm, W, H) != 0) {
        set_err(info, "out of memory%s", NULL);
        goto done;
    }

    pz_tonemap(NULL, R, W, H, tone, tm.px);

    if (out_jpg && pz_save_jpeg(out_jpg, &tm, 94) != 0) {
        set_err(info, "cannot write %s", out_jpg);
        goto done;
    }

    if (out_dng) {
        unsigned char* j = NULL;
        unsigned long jl = 0;
        float mx = 1e-6f, scale;
        double hist_max;

        /* the scale: the brightest 0.01% at 65535 */
        {
            int hist[4096] = {0}, k;
            size_t cnt = 0;

            for (p = 0; p < np; p += 7) {
                float v = R[3 * p] > R[3 * p + 1] ? R[3 * p] : R[3 * p + 1];
                v = v > R[3 * p + 2] ? v : R[3 * p + 2];
                mx = v > mx ? v : mx;
                k = (int)(log2f(v + 1e-6f) * 128 + 2048);
                hist[k < 0 ? 0 : k > 4095 ? 4095 : k]++;
            }

            for (k = 4095; k > 0 && cnt * 10000 < np / 7; k--) {
                cnt += hist[k];
            }

            hist_max = exp2((k - 2048) / 128.0);
            hist_max = hist_max < 1 ? 1 : hist_max;
        }

        scale = (float)(65535.0 / hist_max);

        if (pz_encode_jpeg_mem(&tm, 92, &j, &jl) != 0) {
            set_err(info, "cannot encode the preview%s", NULL);
            goto done;
        }

        /* the middle exposure's white sits at 65535 / hist_max: show it as white */
        if (write_dng(out_dng, R, W, H, scale, (float)log2(hist_max), j, jl, &f[ref].meta) != 0) {
            pz_free_mem(j);
            set_err(info, "cannot write %s", out_dng);
            goto done;
        }

        pz_free_mem(j);

        if (info) {
            info->range_ev = (float)log2(hist_max);
        }

        (void)mx;
    }

    if (info) {
        info->ref = ref;
        info->w = W;
        info->h = H;

        for (i = 0; i < n; i++) {
            info->dx[i] = f[i].dx;
            info->dy[i] = f[i].dy;
            info->ev[i] = (float)log2(f[i].ev);
        }
    }

    rc = 0;
done:

    for (i = 0; i < n; i++) {
        free(f[i].rgb);
        free(f[i].g);
        free(wm[i]);
    }

    free(R);
    pz_free(&tm);
    return rc;
}

/* ---- highlight recovery ----
 *
 * A raw decoded with headroom: 2 stops darker (LibRaw's exposure shift
 * before the white balance, so no channel clips on the way) with LibRaw's
 * highlight blend for the pixels the sensor itself clipped, kept linear at
 * 16 bits (65535 = 4x white). The exposure that matches LibRaw's usual
 * render (its auto-brightness: the top 1% at white) is found once; then
 * mapping to the photo is cheap: up to a knee the tones are as usual, above
 * it they roll off (tanh, slope 1 at the knee) instead of clipping, so what
 * was white comes back with its detail. amount 0..1 lowers the knee from
 * white to 0.55. */

int pz_raw_linear(const char* path, int half, pz_lin16* out) {
    libraw_data_t* lr = libraw_init(0);
    int rc = -1, err = 0;

    memset(out, 0, sizeof(*out));

    if (!lr) {
        return -1;
    }

    lr->params.output_bps = 16;
    lr->params.gamm[0] = 1.0;
    lr->params.gamm[1] = 1.0;
    lr->params.no_auto_bright = 1;
    lr->params.use_camera_wb = 1;
    lr->params.output_color = 0;   /* camera RGB: the clipping is per sensor channel */
    lr->params.highlight = 0;
    lr->params.half_size = half ? 1 : 0;
    lr->params.user_qual = half ? 0 : 3;
    lr->params.exp_correc = 1;
    lr->params.exp_shift = 0.25f;  /* 2 stops of headroom */
    lr->params.exp_preser = 0;

    if (libraw_open_file(lr, path) == LIBRAW_SUCCESS && libraw_unpack(lr) == LIBRAW_SUCCESS &&
            libraw_dcraw_process(lr) == LIBRAW_SUCCESS) {
        libraw_processed_image_t* pi = libraw_dcraw_make_mem_image(lr, &err);

        if (pi && pi->colors == 3 && pi->bits == 16) {
            const ptrdiff_t n = (ptrdiff_t)pi->width * pi->height;
            const uint16_t* src = (const uint16_t*)pi->data;
            float M[3] = {0, 0, 0}, sat[3], cm[9];
            ptrdiff_t i;
            int c, k;

            out->px = (uint16_t*)malloc((size_t)n * 3 * sizeof(uint16_t));

            for (c = 0; c < 3; c++) {
                for (k = 0; k < 3; k++) {
                    cm[3 * c + k] = lr->color.rgb_cam[c][k];
                }
            }

            /* each channel's clip level: its top value, if enough pixels
             * sit there (else it never clipped) */
            for (i = 0; i < n; i++) {
                for (c = 0; c < 3; c++) {
                    M[c] = src[3 * i + c] > M[c] ? src[3 * i + c] : M[c];
                }
            }

            for (c = 0; c < 3; c++) {
                ptrdiff_t at = 0;

                for (i = 0; i < n; i += 3) {
                    at += src[3 * i + c] >= 0.995f * M[c];
                }

                sat[c] = at * 3 > n / 20000 + 2 ? M[c] : 1e9f;
            }

            if (out->px) {
                int hist[1024] = {0};
                size_t cnt = 0, m = 0;

                #pragma omp parallel for schedule(static)

                for (i = 0; i < n; i++) {
                    float v[3], o[3], mr = 0, top = 0, t;
                    int cc;

                    for (cc = 0; cc < 3; cc++) {
                        v[cc] = src[3 * i + cc];
                        mr = v[cc] / sat[cc] > mr ? v[cc] / sat[cc] : mr;
                        top = v[cc] > top ? v[cc] : top;
                    }

                    /* a channel near its clip: the colour is unknown there;
                     * towards a neutral at the brightest channel */
                    t = (mr - 0.9f) / 0.1f;

                    if (t > 0) {
                        t = t > 1 ? 1 : t;
                        t = t * t * (3 - 2 * t);

                        for (cc = 0; cc < 3; cc++) {
                            v[cc] += (top - v[cc]) * t;
                        }
                    }

                    for (cc = 0; cc < 3; cc++) {
                        o[cc] = cm[3 * cc] * v[0] + cm[3 * cc + 1] * v[1] + cm[3 * cc + 2] * v[2];
                        out->px[3 * i + cc] = (uint16_t)(o[cc] <= 0 ? 0 : o[cc] >= 65535 ? 65535 : lrintf(o[cc]));
                    }
                }

                out->w = pi->width;
                out->h = pi->height;

                /* LibRaw's auto-brightness, on the brightest channel: the
                 * top 1% at white */
                for (i = 0; i < n; i += 5, m++) {
                    const uint16_t* p = out->px + 3 * i;
                    int vv = p[0] > p[1] ? (p[0] > p[2] ? p[0] : p[2]) : (p[1] > p[2] ? p[1] : p[2]);
                    hist[vv >> 6]++;
                }

                for (k = 1023; k > 0 && cnt * 100 < m; k--) {
                    cnt += hist[k];
                }

                /* value k*64 (16384 = white at the -2 EV decode) becomes
                 * white; LibRaw's auto-brightness only ever brightens */
                out->gain = 16384.f / (float)(k * 64 + 32);
                out->gain = out->gain < 1 ? 1 : out->gain > 64 ? 64 : out->gain;
                rc = 0;
            }
        }

        if (pi) {
            libraw_dcraw_clear_mem(pi);
        }
    }

    libraw_close(lr);
    return rc;
}

void pz_lin16_free(pz_lin16* l) {
    free(l->px);
    l->px = NULL;
    l->w = l->h = 0;
}

int pz_hlr_map(const pz_lin16* l, float amount, pz_image* out) {
    static uint8_t enc[8192];
    static int init = 0;
    const ptrdiff_t n = (ptrdiff_t)l->w * l->h;
    const float knee = 1.f - 0.45f * (amount < 0 ? 0 : amount > 1 ? 1 : amount);
    const float g = l->gain / 16384.f; /* 16384 = white at the -2 EV decode */
    ptrdiff_t i;
    int k;

    if (!l->px || pz_alloc(out, l->w, l->h) != 0) {
        return -1;
    }

    if (!init) {
        /* LibRaw's usual output curve (BT.709: 0.45 power, 4.5 toe) */
        for (k = 0; k < 8192; k++) {
            double v = k / 8191.0;
            v = v < 0.018 ? 4.5 * v : 1.099 * pow(v, 0.45) - 0.099;
            enc[k] = (uint8_t)lrint(v * 255);
        }

        init = 1;
    }

    #pragma omp parallel for schedule(static)

    for (i = 0; i < n; i++) {
        const uint16_t* p = l->px + 3 * i;
        uint32_t o = 0xFF000000u;
        int c;

        for (c = 0; c < 3; c++) {
            float v = p[c] * g;
            int q;

            if (v > knee) {
                v = knee < 1 ? knee + (1 - knee) * tanhf((v - knee) / (1 - knee)) : 1;
            }

            q = (int)(v * 8191.f + 0.5f);
            o |= (uint32_t)enc[q < 0 ? 0 : q > 8191 ? 8191 : q] << (16 - 8 * c);
        }

        out->px[i] = o;
    }

    return 0;
}
