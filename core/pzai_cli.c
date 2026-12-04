/*
 * pzai_cli - run a Pizzicato AI model from the command line, for testing
 * and timing (built with make AI=1):
 *
 *   pzai_cli [-d cpu|opencl|vulkan] [-t tile] [-o overlap] [-q quality]
 *            model.mnn in.(jpg|dng|...) out.jpg
 *   pzai_cli [-d ...] [-t tile] --raw model.mnn in.f32 out.f32
 *   pzai_cli [-d ...] --clip-image vision.mnn photo.jpg out.f32
 *   pzai_cli [-d ...] --clip-text text.mnn vocab.json merges.txt "words" out.f32
 *   pzai_cli [-d ...] --faces yunet.mnn sface.mnn photo out.txt   (boxes + embeddings)
 *   pzai_cli [-d ...] --caption smolvlm_dir photo...   (one caption per photo)
 *   pzai_cli [-d ...] [-t size] --lensblur depth.mnn photo "x,y" amount out.jpg
 *       (focus at x,y -- 0..1 of the photo -- and blur by depth; amount 0..1;
 *        the photo at full size, or fitted in size x size; also out.depth.png)
 *   pzai_cli [-d ...] [-t size] --restore-faces yunet.mnn gfpgan.mnn photo out.jpg
 *       (GFPGAN on each face; the photo at full size or fitted in size x size)
 *   pzai_cli [-d ...] [-t res] [-s smooth] [-v vol.bnii] [--complete trellis_dir [--trellis-surface]] --splat backbone.mnn heads.mnn out.ply out.(jmsh|bmsh) photo...
 *       (AnySplat: 3-D Gaussians and a coloured mesh from 2..32 photos; res:
 *        the mesh grid, 0 = around the subject; smooth: 0 none, 10 light (the
 *        default), 30 strong; vol: the distance volume as JNIfTI; "-" skips an output;
 *        --complete: the hidden sides of the object on the table from TRELLIS;
 *        --trellis-surface with it: TRELLIS's surface for all of the object)
 *   pzai_cli [-d ...] [--t0 t] [--cfg s] [--noise noise.f32] --trellis model_dir out.occ init.occ|- photo mask ...
 *       (TRELLIS stage 1: the coarse 64^3 occupancy of the object in the photos,
 *        each cut out by its mask; init: a 64^3 occupancy (bytes) to refine from
 *        flow time t (default 0.5), "-" to generate; also out.occ.logits.f32)
 *   pzai_cli [-d ...] --remove sam_enc.mnn sam_dec.mnn lama.mnn photo "x,y" out.jpg
 *       (select the subject at x,y -- 0..1 of the photo -- and remove it;
 *        also writes out.jpg.mask.png-like out.mask.pgm)
 *
 * --raw runs one forward pass on a float NCHW RGB tile, for parity tests
 * against onnxruntime (tests/ai_parity.py).
 */
#include "pzai.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int progress(void* user, int done, int total) {
    (void)user;
    fprintf(stderr, "\r  tile %d / %d", done, total);

    if (done == total) {
        fputc('\n', stderr);
    }

    return 0;
}

/* the 3-D job: its progress in 0..1000 and what it is doing */
static int splat_progress(void* user, int done, int total) {
    (void)user;
    fprintf(stderr, "\r  %3d%%  %-60.60s", total > 0 ? done * 100 / total : 0, pz_ai_stage());

    if (done == total) {
        fputc('\n', stderr);
    }

    return 0;
}

int main(int argc, char** argv) {
    int device = PZ_AI_OPENCL, smooth = 10, tile = 0, overlap = 32, quality = 95, raw = 0, clip = 0, i;
    const char* a[64], *vol = NULL, *noisef = NULL, *trellisdir = NULL;
    int trsurf = 0;
    float t0arg = 0.5f, cfgarg = 7.5f;
    int na = 0;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-d") && i + 1 < argc) {
            i++;
            device = !strcmp(argv[i], "cpu") ? PZ_AI_CPU : !strcmp(argv[i], "vulkan") ? PZ_AI_VULKAN : PZ_AI_OPENCL;
        } else if (!strcmp(argv[i], "-t") && i + 1 < argc) {
            tile = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "-v") && i + 1 < argc) {
            vol = argv[++i];
        } else if (!strcmp(argv[i], "-s") && i + 1 < argc) {
            smooth = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
            overlap = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "-q") && i + 1 < argc) {
            quality = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--raw")) {
            raw = 1;
        } else if (!strcmp(argv[i], "--clip-image")) {
            clip = 1;
        } else if (!strcmp(argv[i], "--clip-text")) {
            clip = 2;
        } else if (!strcmp(argv[i], "--faces")) {
            clip = 3;
        } else if (!strcmp(argv[i], "--remove")) {
            clip = 4;
        } else if (!strcmp(argv[i], "--caption")) {
            clip = 5;
        } else if (!strcmp(argv[i], "--lensblur")) {
            clip = 6;
        } else if (!strcmp(argv[i], "--restore-faces")) {
            clip = 7;
        } else if (!strcmp(argv[i], "--splat")) {
            clip = 8;
        } else if (!strcmp(argv[i], "--trellis")) {
            clip = 9;
        } else if (!strcmp(argv[i], "--t0") && i + 1 < argc) {
            t0arg = (float)atof(argv[++i]);
        } else if (!strcmp(argv[i], "--cfg") && i + 1 < argc) {
            cfgarg = (float)atof(argv[++i]);
        } else if (!strcmp(argv[i], "--complete") && i + 1 < argc) {
            trellisdir = argv[++i];
        } else if (!strcmp(argv[i], "--trellis-surface")) {
            trsurf = 1;
        } else if (!strcmp(argv[i], "--noise") && i + 1 < argc) {
            noisef = argv[++i];
        } else if (na < 64) {
            a[na++] = argv[i];
        }
    }

    if (clip == 7 && na >= 4) {
        pz_ai* det, *gfp;
        pz_image img = {0, 0, NULL};
        pz_meta meta;
        double t0;
        int nf = 0;

        if (pz_ai_open(a[0], device, -1, 0, &det) != 0 || pz_ai_open(a[1], device, -1, 0, &gfp) != 0) {
            fprintf(stderr, "open: %s\n", pz_ai_error());
            return 1;
        }

        if (pz_load(a[2], tile, tile, tile > 0 ? 0 : PZ_RAW_FULL, &img, &meta) != 0) {
            fprintf(stderr, "cannot load %s\n", a[2]);
            return 1;
        }

        for (int k = 0; k < 2; k++) {
            pz_image c = {0, 0, NULL};
            pz_copy(&img, &c);
            t0 = now();

            if (pz_ai_face_restore(det, gfp, &c, &nf) != 0) {
                fprintf(stderr, "restore: %s\n", pz_ai_error());
                return 1;
            }

            fprintf(stderr, "restore %d: %d faces in %dx%d, %.0f ms\n", k, nf, c.w, c.h, (now() - t0) * 1e3);

            if (k == 1) {
                pz_save_jpeg(a[3], &c, 92);
            }

            pz_free(&c);
        }

        pz_free(&img);
        pz_ai_close(det);
        pz_ai_close(gfp);
        return 0;
    }

    if (clip == 5 && na >= 2) {
        pz_ai* h;
        double t0 = now();
        int k;

        if (pz_ai_caption_open(a[0], device, &h) != 0) {
            fprintf(stderr, "open: %s\n", pz_ai_error());
            return 1;
        }

        fprintf(stderr, "captioner (%s) open %.0f ms\n", pz_ai_backend(h), (now() - t0) * 1e3);

        for (k = 1; k < na; k++) {
            pz_image img = {0, 0, NULL};
            pz_meta meta;
            char txt[512];

            if (pz_load(a[k], 1024, 1024, 0, &img, &meta) != 0) {
                fprintf(stderr, "cannot load %s\n", a[k]);
                continue;
            }

            t0 = now();

            if (pz_ai_caption(h, &img, txt, sizeof(txt)) != 0) {
                fprintf(stderr, "caption: %s\n", pz_ai_error());
                pz_free(&img);
                pz_ai_close(h);
                return 1;
            }

            printf("%.0f ms  %s  %s\n", (now() - t0) * 1e3, a[k], txt);
            pz_free(&img);
        }

        pz_ai_close(h);
        return 0;
    }

    if (clip == 9 && na >= 5 && (na - 3) % 2 == 0) {
        int nv = (na - 3) / 2, k, rc;
        pz_image* ph = (pz_image*)calloc((size_t)nv, sizeof(pz_image));
        unsigned char** mk = (unsigned char**)calloc((size_t)nv, sizeof(unsigned char*));
        unsigned char* occ = (unsigned char*)malloc(64 * 64 * 64), *init = NULL;
        float* lg = (float*)malloc(64 * 64 * 64 * sizeof(float)), *nz = NULL;
        char info[256], path[1024];
        double t0 = now();

        for (k = 0; k < nv; k++) {
            pz_meta meta;
            pz_image m = {0, 0, NULL};

            if (pz_load(a[3 + 2 * k], 0, 0, 0, ph + k, &meta) != 0 || pz_load(a[4 + 2 * k], 0, 0, 0, &m, &meta) != 0 ||
                    m.w != ph[k].w || m.h != ph[k].h) {
                fprintf(stderr, "cannot load %s and its mask %s (same size)\n", a[3 + 2 * k], a[4 + 2 * k]);
                return 1;
            }

            mk[k] = (unsigned char*)malloc((size_t)m.w * m.h);

            for (size_t j = 0; j < (size_t)m.w * m.h; j++) {
                mk[k][j] = (unsigned char)((m.px[j] >> 8) & 255);
            }

            pz_free(&m);
        }

        if (strcmp(a[2], "-")) {
            FILE* f = fopen(a[2], "rb");
            init = (unsigned char*)malloc(64 * 64 * 64);

            if (!f || fread(init, 1, 64 * 64 * 64, f) != 64 * 64 * 64) {
                fprintf(stderr, "cannot read the 64^3 occupancy %s\n", a[2]);
                return 1;
            }

            fclose(f);
        }

        if (noisef) {
            FILE* f = fopen(noisef, "rb");
            nz = (float*)malloc(8 * 16 * 16 * 16 * sizeof(float));

            if (!f || fread(nz, sizeof(float), 8 * 16 * 16 * 16, f) != 8 * 16 * 16 * 16) {
                fprintf(stderr, "cannot read the noise %s\n", noisef);
                return 1;
            }

            fclose(f);
        }

        fprintf(stderr, "%d views loaded in %.0f ms\n", nv, (now() - t0) * 1e3);
        t0 = now();
        float* fine = NULL;
        unsigned char* fok = NULL;

        if (getenv("PZ_TRELLIS_FINE")) { /* stage 2 too: out.occ.fine.f32 and .fine_ok */
            fine = (float*)malloc(sizeof(float) * 257 * 257 * 257);
            fok = (unsigned char*)malloc(257 * 257 * 257);
        }

        rc = pz_ai_trellis_coarse(a[0], device, ph, (const unsigned char* const*)mk, nv, init, t0arg, cfgarg, 25, 1, nz,
                                  occ, lg, fine, fok, progress, NULL, info, sizeof(info));

        if (rc == 0 && fine) {
            snprintf(path, sizeof(path), "%s.fine.f32", a[1]);
            FILE* ff = fopen(path, "wb");

            if (ff) {
                fwrite(fine, sizeof(float), 257 * 257 * 257, ff);
                fclose(ff);
            }

            snprintf(path, sizeof(path), "%s.fine_ok", a[1]);
            ff = fopen(path, "wb");

            if (ff) {
                fwrite(fok, 1, 257 * 257 * 257, ff);
                fclose(ff);
            }
        }

        free(fine);
        free(fok);

        if (rc != 0) {
            fprintf(stderr, "trellis: %s\n", pz_ai_error());
            return 1;
        }

        FILE* f = fopen(a[1], "wb");

        if (f) {
            fwrite(occ, 1, 64 * 64 * 64, f);
            fclose(f);
        }

        snprintf(path, sizeof(path), "%s.logits.f32", a[1]);
        f = fopen(path, "wb");

        if (f) {
            fwrite(lg, sizeof(float), 64 * 64 * 64, f);
            fclose(f);
        }

        printf("%s in %.1f s\n", info, now() - t0);

        for (k = 0; k < nv; k++) {
            pz_free(ph + k);
            free(mk[k]);
        }

        free(ph);
        free(mk);
        free(occ);
        free(init);
        free(lg);
        free(nz);
        return 0;
    }

    if (clip == 8 && na >= 6) {
        int np = na - 4, k, rc;
        pz_image* ph = (pz_image*)calloc((size_t)np, sizeof(pz_image));
        char info[256];
        double t0 = now();

        for (k = 0; k < np; k++) {
            pz_meta meta;

            if (pz_load(a[4 + k], 1024, 1024, 0, ph + k, &meta) != 0) {
                fprintf(stderr, "cannot load %s\n", a[4 + k]);
                return 1;
            }
        }

        fprintf(stderr, "%d photos loaded in %.0f ms\n", np, (now() - t0) * 1e3);
        t0 = now();
        rc = pz_ai_splat_make(a[0], a[1], device, ph, np, strcmp(a[2], "-") ? a[2] : NULL,
                              strcmp(a[3], "-") ? a[3] : NULL, vol, tile, smooth, trellisdir, trsurf, splat_progress, NULL, info, sizeof(info));

        for (k = 0; k < np; k++) {
            pz_free(ph + k);
        }

        free(ph);

        if (rc != 0) {
            fprintf(stderr, "splat: %s\n", pz_ai_error());
            return 1;
        }

        printf("%s in %.1f s\n", info, now() - t0);
        return 0;
    }

    if (na < 3) {
        fprintf(stderr, "usage: pzai_cli [-d cpu|opencl|vulkan] [-t tile] [-o overlap] [--raw] model.mnn in out\n");
        return 2;
    }

    if (!pz_ai_available()) {
        fprintf(stderr, "%s\n", pz_ai_error());
        return 1;
    }

    double t0 = now();
    pz_ai* h;

    if (clip == 6) {
        pz_image img = {0, 0, NULL}, dep = {0, 0, NULL};
        pz_meta meta;
        float fx, fy;
        char dp[1024];

        if (na < 5 || pz_ai_open(a[0], device, -1, 0, &h)) {
            fprintf(stderr, "open: %s\n", pz_ai_error());
            return 1;
        }

        if (pz_load(a[1], tile, tile, tile > 0 ? 0 : PZ_RAW_FULL, &img, &meta) != 0 ||
                sscanf(a[2], "%f,%f", &fx, &fy) != 2) {
            fprintf(stderr, "cannot load %s or parse %s\n", a[1], a[2]);
            return 1;
        }

        int dw = img.w >= img.h ? 1024 : 1024 * img.w / img.h;
        int dh = img.w >= img.h ? 1024 * img.h / img.w : 1024;
        int k;

        for (k = 0; k < 2; k++) {
            pz_free(&dep);
            t0 = now();

            if (pz_ai_depth(h, &img, dw, dh, &dep) != 0) {
                fprintf(stderr, "depth: %s\n", pz_ai_error());
                return 1;
            }

            fprintf(stderr, "  depth %d: %.1f ms (%s)\n", k, (now() - t0) * 1e3, pz_ai_backend(h));
        }

        snprintf(dp, sizeof(dp), "%s.depth.png", a[4]);
        unsigned char* g = malloc((size_t)dep.w * dep.h);

        for (k = 0; k < dep.w * dep.h; k++) {
            g[k] = dep.px[k] & 255;
        }

        pz_save_png_gray(dp, dep.w, dep.h, g);
        free(g);
        t0 = now();

        if (pz_lensblur(&img, &dep, fx, fy, (float)atof(a[3])) != 0) {
            fprintf(stderr, "lens blur: out of memory\n");
            return 1;
        }

        fprintf(stderr, "  lens blur %dx%d: %.1f ms\n", img.w, img.h, (now() - t0) * 1e3);
        pz_save_jpeg(a[4], &img, quality);
        pz_free(&img);
        pz_free(&dep);
        pz_ai_close(h);
        return 0;
    }

    if (clip == 4) {
        pz_ai* enc, *dec, *lama;
        pz_image img = {0, 0, NULL};
        pz_meta meta;
        float px, py, pt[2];
        int lab = 1;

        if (na < 6 || pz_ai_open(a[0], device, -1, 0, &enc) || pz_ai_open(a[1], PZ_AI_CPU, -1, 0, &dec) ||
                pz_ai_open(a[2], device, -1, 0, &lama)) {
            fprintf(stderr, "open: %s\n", pz_ai_error());
            return 1;
        }

        if (pz_load(a[3], 1600, 1600, 0, &img, &meta) != 0 || sscanf(a[4], "%f,%f", &px, &py) != 2) {
            fprintf(stderr, "cannot load %s or parse %s\n", a[3], a[4]);
            return 1;
        }

        float* emb = malloc(PZ_SAM_EMB * sizeof(float));
        unsigned char* m = malloc((size_t)img.w * img.h);
        int k;

        for (k = 0; k < 2; k++) {
            t0 = now();

            if (pz_ai_sam_encode(enc, &img, emb) != 0) {
                fprintf(stderr, "encode: %s\n", pz_ai_error());
                return 1;
            }

            fprintf(stderr, "  SAM encode %d: %.1f ms (%s)\n", k, (now() - t0) * 1e3, pz_ai_backend(enc));
        }

        pt[0] = px * img.w;
        pt[1] = py * img.h;

        for (k = 0; k < 2; k++) {
            t0 = now();

            if (pz_ai_sam_mask(dec, emb, img.w, img.h, pt, &lab, 1, m) != 0) {
                fprintf(stderr, "mask: %s\n", pz_ai_error());
                return 1;
            }

            fprintf(stderr, "  SAM mask %d: %.1f ms\n", k, (now() - t0) * 1e3);
        }

        size_t on = 0, q;

        for (q = 0; q < (size_t)img.w * img.h; q++) {
            on += m[q] != 0;
        }

        fprintf(stderr, "  mask covers %.1f%%\n", 100.0 * on / ((double)img.w * img.h));
        char mp[1024];
        snprintf(mp, sizeof(mp), "%s.mask.pgm", a[5]);
        FILE* f = fopen(mp, "wb");
        fprintf(f, "P5 %d %d 255\n", img.w, img.h);
        fwrite(m, 1, (size_t)img.w * img.h, f);
        fclose(f);

        for (k = 0; k < 2; k++) {
            pz_image c = {0, 0, NULL};
            pz_copy(&img, &c);
            t0 = now();

            if (pz_ai_inpaint(lama, &c, m) != 0) {
                fprintf(stderr, "inpaint: %s\n", pz_ai_error());
                return 1;
            }

            fprintf(stderr, "  LaMa %d: %.1f ms (%s)\n", k, (now() - t0) * 1e3, pz_ai_backend(lama));

            if (k == 1) {
                pz_save_jpeg(a[5], &c, 92);
            }

            pz_free(&c);
        }

        return 0;
    }

    if (clip == 3) {
        pz_ai* rec;
        pz_image img = {0, 0, NULL};
        pz_meta meta;
        pz_face fc[64];
        float emb[128];
        int n, k, j;

        if (na < 4 || pz_ai_open(a[0], device, -1, 0, &h) != 0 || pz_ai_open(a[1], device, -1, 0, &rec) != 0) {
            fprintf(stderr, "open: %s\n", pz_ai_error());
            return 1;
        }

        if (pz_load(a[2], 1600, 1600, 0, &img, &meta) != 0) {
            fprintf(stderr, "cannot load %s\n", a[2]);
            return 1;
        }

        for (k = 0; k < 3; k++) {
            t0 = now();
            n = pz_ai_faces(h, &img, tile > 0 ? tile : 960, 0.7f, fc, 64);
            fprintf(stderr, "  detect %d: %d faces, %.1f ms (%s)\n", k, n, (now() - t0) * 1e3, pz_ai_backend(h));
        }

        FILE* f = fopen(a[3], "w");
        fprintf(f, "%d %d\n", img.w, img.h);

        for (k = 0; k < n; k++) {
            t0 = now();

            if (pz_ai_face_embed(rec, &img, &fc[k], emb) != 0) {
                fprintf(stderr, "embed: %s\n", pz_ai_error());
                return 1;
            }

            fprintf(f, "%.1f %.1f %.1f %.1f %.3f", fc[k].x, fc[k].y, fc[k].w, fc[k].h, fc[k].score);

            for (j = 0; j < 10; j++) {
                fprintf(f, " %.1f", fc[k].lm[j]);
            }

            for (j = 0; j < 128; j++) {
                fprintf(f, " %.5f", emb[j]);
            }

            fprintf(f, "\n");

            if (k == 0) {
                fprintf(stderr, "  embed: %.1f ms\n", (now() - t0) * 1e3);
            }
        }

        fclose(f);
        pz_free(&img);
        pz_ai_close(rec);
        pz_ai_close(h);
        return 0;
    }

    if (clip) {
        float emb[1024];
        int k, rc = -1;

        if (pz_ai_open(a[0], device, -1, 0, &h) != 0) {
            fprintf(stderr, "open: %s\n", pz_ai_error());
            return 1;
        }

        fprintf(stderr, "model %s: backend %s, open %.0f ms\n", a[0], pz_ai_backend(h), (now() - t0) * 1e3);

        for (k = 0; k < 3; k++) {
            t0 = now();

            if (clip == 1) {
                pz_image img = {0, 0, NULL};
                pz_meta meta;

                if (pz_load(a[1], 0, 0, 0, &img, &meta) != 0) {
                    fprintf(stderr, "cannot load %s\n", a[1]);
                    return 1;
                }

                rc = pz_ai_clip_image(h, &img, emb);
                pz_free(&img);
            } else {
                if (na < 5 || (k == 0 && pz_ai_clip_load_bpe(h, a[1], a[2]) != 0)) {
                    fprintf(stderr, "bpe: %s\n", pz_ai_error());
                    return 1;
                }

                if (k == 0) {
                    int ids[77], n = pz_ai_clip_tokenize(h, a[3], ids, 77), j;
                    printf("tokens:");

                    for (j = 0; j < n; j++) {
                        printf(" %d", ids[j]);
                    }

                    printf("\n");
                }

                rc = pz_ai_clip_text(h, a[3], emb);
            }

            if (rc != 0) {
                fprintf(stderr, "run: %s\n", pz_ai_error());
                return 1;
            }

            fprintf(stderr, "  embed %d: %.1f ms\n", k, (now() - t0) * 1e3);
        }

        FILE* f = fopen(a[clip == 1 ? 2 : 4], "wb");
        fwrite(emb, sizeof(float), pz_ai_dim(h), f);
        fclose(f);
        pz_ai_close(h);
        return 0;
    }

    if (pz_ai_open(a[0], device, tile, 0, &h) != 0) {
        fprintf(stderr, "open: %s\n", pz_ai_error());
        return 1;
    }

    fprintf(stderr, "model %s: backend %s, tile %d, scale %d, open %.0f ms\n", a[0],
            pz_ai_backend(h), pz_ai_tile(h), pz_ai_scale(h), (now() - t0) * 1e3);

    if (raw) {
        size_t n = 3ul * pz_ai_tile(h) * pz_ai_tile(h), m = n * pz_ai_scale(h) * pz_ai_scale(h);
        float* in = malloc(n * sizeof(float)), *out = malloc(m * sizeof(float));
        FILE* f = fopen(a[1], "rb");

        if (!f || fread(in, sizeof(float), n, f) != n) {
            fprintf(stderr, "cannot read %zu floats from %s\n", n, a[1]);
            return 1;
        }

        fclose(f);
        int k;

        for (k = 0; k < 3; k++) { /* the first runs include GPU tuning */
            t0 = now();

            if (pz_ai_run_raw(h, in, out) != 0) {
                fprintf(stderr, "run: %s\n", pz_ai_error());
                return 1;
            }

            fprintf(stderr, "  forward %d: %.1f ms\n", k, (now() - t0) * 1e3);
        }

        f = fopen(a[2], "wb");
        fwrite(out, sizeof(float), m, f);
        fclose(f);
        pz_ai_close(h);
        return 0;
    }

    pz_image img = {0, 0, NULL}, out = {0, 0, NULL};
    pz_meta meta;
    t0 = now();

    if (pz_load(a[1], 0, 0, PZ_RAW_FULL, &img, &meta) != 0) {
        fprintf(stderr, "cannot load %s\n", a[1]);
        return 1;
    }

    fprintf(stderr, "image %dx%d, load %.0f ms\n", img.w, img.h, (now() - t0) * 1e3);
    t0 = now();
    int rc = pz_ai_run_tiled(h, &img, &out, overlap, 0, 0, 0, 0, progress, NULL);

    if (rc != 0) {
        fprintf(stderr, "run: %s\n", pz_ai_error());
        return 1;
    }

    double dt = now() - t0;
    fprintf(stderr, "run %.0f ms (%.1f ms/MP of input)\n", dt * 1e3, dt * 1e3 / (img.w * (double)img.h / 1e6));
    pz_save_jpeg(a[2], &out, quality);
    pz_free(&img);
    pz_free(&out);
    pz_ai_close(h);
    return 0;
}
