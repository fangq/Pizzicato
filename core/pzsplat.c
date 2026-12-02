/*
 * pzsplat.c - 3-D Gaussians and a surface mesh from AnySplat's network output
 * (see pzsplat.h)
 *
 * The Gaussians follow AnySplat's encoder (InternRobotics/AnySplat, MIT):
 * depth unprojected through VGGT's cameras, the per-pixel parameters merged
 * per voxel (a softmax of the confidence as weights), then its Gaussian
 * adapter (0.001 softplus scales capped at 0.3, normalised quaternions, the
 * SH mask 0.1 * 0.25^degree). The mesh is a TSDF of the depth maps and
 * marching tetrahedra (six tetrahedra per cube around its main diagonal, so
 * neighbouring cubes share faces and the surface is closed where it is
 * observed).
 */
#include "pzsplat.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

/* ---------------- cameras ---------------- */

void pz_splat_cameras(int V, int S, const float* pose, float* w2c, float* k) {
    int i;

    for (i = 0; i < V; i++) {
        const float* p = pose + 9 * i;
        double x = p[3], y = p[4], z = p[5], w = p[6];
        double s = 2.0 / (x * x + y * y + z * z + w * w + 1e-12);
        float* m = w2c + 12 * i;

        /* VGGT's quat_to_mat (scalar last) */
        m[0] = (float)(1 - s * (y * y + z * z));
        m[1] = (float)(s * (x * y - z * w));
        m[2] = (float)(s * (x * z + y * w));
        m[4] = (float)(s * (x * y + z * w));
        m[5] = (float)(1 - s * (x * x + z * z));
        m[6] = (float)(s * (y * z - x * w));
        m[8] = (float)(s * (x * z - y * w));
        m[9] = (float)(s * (y * z + x * w));
        m[10] = (float)(1 - s * (x * x + y * y));
        m[3] = p[0];
        m[7] = p[1];
        m[11] = p[2];
        /* pose_encoding_to_extri_intri: fov to focal (with its +1e-3) */
        k[4 * i] = (float)((S / 2.0) / (tan(p[8] / 2.0) + 1e-3));
        k[4 * i + 1] = (float)((S / 2.0) / (tan(p[7] / 2.0) + 1e-3));
        k[4 * i + 2] = S / 2.0f;
        k[4 * i + 3] = S / 2.0f;
    }
}

/* pixel (u, v) of view i at depth d to world coordinates */
static void unproject(const float* m, const float* k, int u, int v, float d, float* out) {
    float c[3] = {(u - k[2])* d / k[0] - m[3], (v - k[3])* d / k[1] - m[7], d - m[11]};

    /* world = R^T (cam - t) */
    out[0] = m[0] * c[0] + m[4] * c[1] + m[8] * c[2];
    out[1] = m[1] * c[0] + m[5] * c[1] + m[9] * c[2];
    out[2] = m[2] * c[0] + m[6] * c[1] + m[10] * c[2];
}

static int save_jnifti(const char* path, const float* val, const uint8_t* wgt, int nx, int ny, int nz, float cell,
                       float trunc, const double affine[12]);

/* ---------------- Gaussians ---------------- */

typedef struct {
    uint64_t key;
    uint32_t idx;
} keyed;

static int cmp_keyed(const void* a, const void* b) {
    uint64_t x = ((const keyed*)a)->key, y = ((const keyed*)b)->key;
    return x < y ? -1 : x > y;
}

static float softplus(float x) {
    return x > 20 ? x : log1pf(expf(x));
}

void pz_splat_free(pz_splat* s) {
    if (!s) {
        return;
    }

    free(s->pos);
    free(s->scale);
    free(s->rot);
    free(s->opacity);
    free(s->sh);
    memset(s, 0, sizeof(*s));
}

int pz_splat_build(int V, int S, const float* pose, const float* depth, const float* gs, float voxel,
                   float min_opacity, pz_splat* out) {
    const size_t P = (size_t)S * S, N = (size_t)V * P;
    const int F = PZ_SPLAT_FEAT - 1; /* the parameters; the last channel is the confidence */
    float* w2c = (float*)malloc(sizeof(float) * 12 * V);
    float* kk = (float*)malloc(sizeof(float) * 4 * V);
    float* pts = (float*)malloc(sizeof(float) * 3 * N);
    keyed* ks = (keyed*)malloc(sizeof(keyed) * N);
    float shmask[PZ_SPLAT_SH];
    size_t i, j, nk = 0, ng = 0, cap;
    int d;

    memset(out, 0, sizeof(*out));

    if (!w2c || !kk || !pts || !ks || V < 1 || S < 2 || voxel <= 0) {
        free(w2c);
        free(kk);
        free(pts);
        free(ks);
        return -1;
    }

    pz_splat_cameras(V, S, pose, w2c, kk);

    for (i = 0; i < N; i++) {
        size_t v = i / P, p = i % P;
        float* q = pts + 3 * i;
        long c[3];

        unproject(w2c + 12 * v, kk + 4 * v, (int)(p % S), (int)(p / S), depth[i], q);

        for (d = 0; d < 3; d++) {
            c[d] = lrintf(q[d] / voxel);
        }

        if (!isfinite(q[0] + q[1] + q[2]) || labs(c[0]) >= (1 << 20) || labs(c[1]) >= (1 << 20) ||
                labs(c[2]) >= (1 << 20)) {
            continue;
        }

        ks[nk].key = ((uint64_t)(c[0] + (1 << 20)) << 42) | ((uint64_t)(c[1] + (1 << 20)) << 21) |
                     (uint64_t)(c[2] + (1 << 20));
        ks[nk].idx = (uint32_t)i;
        nk++;
    }

    qsort(ks, nk, sizeof(keyed), cmp_keyed);

    for (i = 0; i < nk; i = j) {
        for (j = i + 1; j < nk && ks[j].key == ks[i].key; j++) {
        }

        ng++;
    }

    cap = ng;
    out->pos = (float*)malloc(sizeof(float) * 3 * cap);
    out->scale = (float*)malloc(sizeof(float) * 3 * cap);
    out->rot = (float*)malloc(sizeof(float) * 4 * cap);
    out->opacity = (float*)malloc(sizeof(float) * cap);
    out->sh = (float*)malloc(sizeof(float) * 3 * PZ_SPLAT_SH * cap);

    if (!out->pos || !out->scale || !out->rot || !out->opacity || !out->sh) {
        pz_splat_free(out);
        free(w2c);
        free(kk);
        free(pts);
        free(ks);
        return -1;
    }

    for (d = 0; d < PZ_SPLAT_SH; d++) {
        int deg = (int)floor(sqrt((double)d) + 1e-9);
        shmask[d] = deg == 0 ? 1.0f : (float)(0.1 * pow(0.25, deg));
    }

    for (i = 0; i < nk; i = j) {
        float cmax = -1e30f, wsum = 0, f[PZ_SPLAT_FEAT - 1], p[3] = {0, 0, 0}, o, r, qn;
        size_t m;

        for (j = i; j < nk && ks[j].key == ks[i].key; j++) {
            size_t idx = ks[j].idx;
            float c = gs[(idx / P * PZ_SPLAT_FEAT + F) * P + idx % P];

            cmax = c > cmax ? c : cmax;
        }

        memset(f, 0, sizeof(f));

        for (m = i; m < j; m++) {
            size_t idx = ks[m].idx, v = idx / P, px = idx % P;
            float w = expf(gs[(v * PZ_SPLAT_FEAT + F) * P + px] - cmax);

            wsum += w;
        }

        for (m = i; m < j; m++) {
            size_t idx = ks[m].idx, v = idx / P, px = idx % P;
            const float* g = gs + v * PZ_SPLAT_FEAT * P + px;
            float w = expf(g[F * P] - cmax) / (wsum + 1e-6f);

            for (d = 0; d < 3; d++) {
                p[d] += pts[3 * idx + d] * w;
            }

            for (d = 0; d < F; d++) {
                f[d] += g[d * P] * w;
            }
        }

        o = 1.0f / (1.0f + expf(-f[0]));

        if (o < min_opacity) {
            continue;
        }

        out->opacity[out->n] = o;

        for (d = 0; d < 3; d++) {
            out->pos[3 * out->n + d] = p[d];
            r = 0.001f * softplus(f[1 + d]);
            out->scale[3 * out->n + d] = r > 0.3f ? 0.3f : r;
        }

        /* x y z w to w x y z */
        qn = sqrtf(f[4] * f[4] + f[5] * f[5] + f[6] * f[6] + f[7] * f[7]) + 1e-8f;
        out->rot[4 * out->n] = f[7] / qn;
        out->rot[4 * out->n + 1] = f[4] / qn;
        out->rot[4 * out->n + 2] = f[5] / qn;
        out->rot[4 * out->n + 3] = f[6] / qn;

        for (d = 0; d < 3 * PZ_SPLAT_SH; d++) {
            out->sh[(size_t)3 * PZ_SPLAT_SH * out->n + d] = f[8 + d] * shmask[d % PZ_SPLAT_SH];
        }

        out->n++;
    }

    free(w2c);
    free(kk);
    free(pts);
    free(ks);
    return 0;
}

int pz_splat_save_ply(const pz_splat* s, const char* path) {
    FILE* f = fopen(path, "wb");
    int i, c, k;

    if (!f) {
        return -1;
    }

    fprintf(f, "ply\nformat binary_little_endian 1.0\nelement vertex %d\n", s->n);
    fprintf(f, "property float x\nproperty float y\nproperty float z\n");
    fprintf(f, "property float nx\nproperty float ny\nproperty float nz\n");

    for (i = 0; i < 3; i++) {
        fprintf(f, "property float f_dc_%d\n", i);
    }

    for (i = 0; i < 45; i++) {
        fprintf(f, "property float f_rest_%d\n", i);
    }

    fprintf(f, "property float opacity\n");

    for (i = 0; i < 3; i++) {
        fprintf(f, "property float scale_%d\n", i);
    }

    for (i = 0; i < 4; i++) {
        fprintf(f, "property float rot_%d\n", i);
    }

    fprintf(f, "end_header\n");

    for (i = 0; i < s->n; i++) {
        float r[62], o = s->opacity[i];
        const float* sh = s->sh + (size_t)3 * PZ_SPLAT_SH * i;
        int n = 0;

        for (c = 0; c < 3; c++) {
            r[n++] = s->pos[3 * i + c];
        }

        r[n++] = 0;
        r[n++] = 0;
        r[n++] = 0;

        for (c = 0; c < 3; c++) {
            r[n++] = sh[c * PZ_SPLAT_SH];
        }

        /* degree 1..3, per colour (3DGS's layout) */
        for (c = 0; c < 3; c++) {
            for (k = 1; k < 16; k++) {
                r[n++] = sh[c * PZ_SPLAT_SH + k];
            }
        }

        o = o < 1e-6f ? 1e-6f : o > 1 - 1e-6f ? 1 - 1e-6f : o;
        r[n++] = logf(o / (1 - o));

        for (c = 0; c < 3; c++) {
            r[n++] = logf(s->scale[3 * i + c] + 1e-12f);
        }

        for (c = 0; c < 4; c++) {
            r[n++] = s->rot[4 * i + c];
        }

        fwrite(r, sizeof(float), (size_t)n, f);
    }

    return fclose(f) == 0 ? 0 : -1;
}

/* ---------------- mesh: TSDF and marching tetrahedra ---------------- */

void pz_mesh_free(pz_mesh* m) {
    if (!m) {
        return;
    }

    free(m->v);
    free(m->rgb);
    free(m->f);
    memset(m, 0, sizeof(*m));
}

static int cmp_float(const void* a, const void* b) {
    float x = *(const float*)a, y = *(const float*)b;
    return x < y ? -1 : x > y;
}

/* the q-quantile of n values (sampled: at most 65536) */
static float quantile(const float* v, size_t n, size_t stride, float q) {
    size_t m = n < 65536 ? n : 65536, i;
    float* t = (float*)malloc(sizeof(float) * m), r;

    if (!t || !n) {
        free(t);
        return 0;
    }

    for (i = 0; i < m; i++) {
        t[i] = v[(i * (n / m)) * stride];
    }

    qsort(t, m, sizeof(float), cmp_float);
    r = t[(size_t)(q * (m - 1))];
    free(t);
    return r;
}

typedef struct {
    uint64_t key; /* the lattice edge: (lower << 32) | upper point index */
    float p[3];
    float c[3];
} evert;

static int cmp_evert(const void* a, const void* b) {
    uint64_t x = ((const evert*)a)->key, y = ((const evert*)b)->key;
    return x < y ? -1 : x > y;
}

typedef struct {
    evert* v;
    size_t n, cap;
} evlist;

static int ev_push(evlist* l, const evert* e) {
    if (l->n == l->cap) {
        size_t c = l->cap ? l->cap * 2 : 4096;
        evert* t = (evert*)realloc(l->v, c * sizeof(evert));

        if (!t) {
            return -1;
        }

        l->v = t;
        l->cap = c;
    }

    l->v[l->n++] = *e;
    return 0;
}

int pz_splat_mesh(int V, int S, const float* pose, const float* depth, const float* conf, const float* images,
                  int res, float keep, const char* volume, pz_mesh* out) {
    const size_t P = (size_t)S * S;
    float* w2c = (float*)malloc(sizeof(float) * 12 * V);
    float* kk = (float*)malloc(sizeof(float) * 4 * V);
    uint8_t* ok = (uint8_t*)malloc((size_t)V * P);
    float lo[3], hi[3], cell, trunc, *val = NULL;
    uint8_t* wgt = NULL, *col = NULL; /* 8 bytes a lattice point in all */
    int nx, ny, nz, z, d, v, rc = -1;
    size_t NP, i;
    evlist* lists = NULL;
    int nthr = 1;

    memset(out, 0, sizeof(*out));

    if (!w2c || !kk || !ok || V < 1 || S < 4) {
        goto done;
    }

    if (res > 0 && res < 16) {
        res = 16;
    }

    pz_splat_cameras(V, S, pose, w2c, kk);

    /* the pixels to trust: confidence above the view's `keep` quantile, and
     * not on a depth edge (the "flying pixels" between near and far) */
    for (v = 0; v < V; v++) {
        const float* dp = depth + v * P;
        float th = quantile(conf + v * P, P, 1, keep);
        int x, y;

        for (y = 0; y < S; y++) {
            for (x = 0; x < S; x++) {
                size_t p = (size_t)y * S + x;
                float dd = dp[p], g = 0;

                if (x > 0) {
                    g = fmaxf(g, fabsf(dd - dp[p - 1]));
                }

                if (x < S - 1) {
                    g = fmaxf(g, fabsf(dd - dp[p + 1]));
                }

                if (y > 0) {
                    g = fmaxf(g, fabsf(dd - dp[p - S]));
                }

                if (y < S - 1) {
                    g = fmaxf(g, fabsf(dd - dp[p + S]));
                }

                ok[v * P + p] = conf[v * P + p] >= th && dd > 0 && g < 0.03f * dd;
            }
        }
    }

    /* the grid: around the trusted points (their 1st..99th percentiles) */
    {
        float* c[3];
        size_t n = 0;

        for (d = 0; d < 3; d++) {
            c[d] = (float*)malloc(sizeof(float) * V * P);
        }

        if (!c[0] || !c[1] || !c[2]) {
            for (d = 0; d < 3; d++) {
                free(c[d]);
            }

            goto done;
        }

        for (i = 0; i < V * P; i++) {
            if (ok[i]) {
                float q[3];

                unproject(w2c + 12 * (i / P), kk + 4 * (i / P), (int)(i % P % S), (int)(i % P / S), depth[i], q);

                for (d = 0; d < 3; d++) {
                    c[d][n] = q[d];
                }

                n++;
            }
        }

        for (d = 0; d < 3; d++) {
            float a = quantile(c[d], n, 1, 0.01f), b = quantile(c[d], n, 1, 0.99f), m = (b - a) * 0.05f + 1e-6f;

            lo[d] = a - m;
            hi[d] = b + m;
            free(c[d]);
        }

        if (n < 100) {
            goto done;
        }
    }

    if (res > 0) {
        cell = fmaxf(hi[0] - lo[0], fmaxf(hi[1] - lo[1], hi[2] - lo[2])) / res;
    } else {
        /* automatic: around the subject -- the point the cameras look at
         * (nearest to all their optical axes), as far out as the widest view
         * sees there -- with cells the size of a depth pixel there (a
         * median view's) */
        double A[9] = {0}, bb[3] = {0}, det;
        float f[3], zs[64], fs[64];
        int nz0 = 0;

        for (v = 0; v < V; v++) {
            const float* m = w2c + 12 * v;
            float c[3], dir[3] = {m[8], m[9], m[10]};
            int r, q;

            unproject(m, kk + 4 * v, (int)kk[4 * v + 2], (int)kk[4 * v + 3], 0, c); /* the centre */

            for (r = 0; r < 3; r++) {
                for (q = 0; q < 3; q++) {
                    double e = (r == q) - dir[r] * dir[q];
                    A[3 * r + q] += e;
                    bb[r] += e * c[q];
                }
            }
        }

        det = A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);

        if (fabs(det) > 1e-6 * V * V * V) {
            double inv[9] = {A[4]* A[8] - A[5]* A[7], A[2]* A[7] - A[1]* A[8], A[1]* A[5] - A[2]* A[4],
                             A[5]* A[6] - A[3]* A[8], A[0]* A[8] - A[2]* A[6], A[2]* A[3] - A[0]* A[5],
                             A[3]* A[7] - A[4]* A[6], A[1]* A[6] - A[0]* A[7], A[0]* A[4] - A[1]* A[3]
                            };

            for (d = 0; d < 3; d++) {
                f[d] = (float)((inv[3 * d] * bb[0] + inv[3 * d + 1] * bb[1] + inv[3 * d + 2] * bb[2]) / det);
            }
        } else { /* the cameras side by side: the middle of the scene */
            for (d = 0; d < 3; d++) {
                f[d] = 0.5f * (lo[d] + hi[d]);
            }
        }

        for (v = 0; v < V && nz0 < 64; v++) {
            const float* m = w2c + 12 * v;
            float z = m[8] * f[0] + m[9] * f[1] + m[10] * f[2] + m[11];

            if (z > 0) {
                zs[nz0] = z * (S / 2.0f) / fminf(kk[4 * v], kk[4 * v + 1]); /* half the view there */
                fs[nz0++] = z / fmaxf(kk[4 * v], kk[4 * v + 1]);          /* a pixel there */
            }
        }

        if (nz0 > 0) {
            float r = quantile(zs, nz0, 1, 1.0f); /* the widest view: what any photo sees there */

            cell = quantile(fs, nz0, 1, 0.5f);

            for (d = 0; d < 3; d++) {
                lo[d] = fmaxf(lo[d], f[d] - r);
                hi[d] = fminf(hi[d], f[d] + r);

                if (hi[d] <= lo[d]) { /* no trusted points there: give up the focus */
                    nz0 = 0;
                }
            }
        }

        if (nz0 == 0) {
            cell = fmaxf(hi[0] - lo[0], fmaxf(hi[1] - lo[1], hi[2] - lo[2])) / 256;
        }

        /* at most 100 million lattice points (800 MB) */
        while (((double)(hi[0] - lo[0]) / cell + 1) * ((hi[1] - lo[1]) / cell + 1) * ((hi[2] - lo[2]) / cell + 1) > 100e6) {
            cell *= 1.1f;
        }
    }

    nx = (int)ceilf((hi[0] - lo[0]) / cell) + 1;
    ny = (int)ceilf((hi[1] - lo[1]) / cell) + 1;
    nz = (int)ceilf((hi[2] - lo[2]) / cell) + 1;
    /* the views' depths disagree by a few cells (on a table seen at a slant,
       more): a narrower band leaves each view its own sheet of surface */
    trunc = 10 * cell;
    NP = (size_t)nx * ny * nz;

    if (getenv("PZ_AI_VERBOSE")) {
        fprintf(stderr, "[splat] TSDF grid %d x %d x %d, cell %.5f, box %.3f..%.3f %.3f..%.3f %.3f..%.3f\n", nx, ny, nz, cell,
                lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]);
    }

    val = (float*)malloc(sizeof(float) * NP);
    wgt = (uint8_t*)malloc(NP);
    col = (uint8_t*)malloc(3 * NP);

    if (!val || !wgt || !col) {
        goto done;
    }

    /* integrate: every lattice point against every view */
    #pragma omp parallel for schedule(dynamic, 1)

    for (z = 0; z < nz; z++) {
        int x, y, vv, d;

        for (y = 0; y < ny; y++) {
            for (x = 0; x < nx; x++) {
                size_t g = ((size_t)z * ny + y) * nx + x;
                float p[3] = {lo[0] + x * cell, lo[1] + y * cell, lo[2] + z * cell};
                float sd = 0, sw = 0, c[3] = {0, 0, 0}, cw = 0;
                int nearv = 0;

                for (vv = 0; vv < V; vv++) {
                    const float* m = w2c + 12 * vv, *k = kk + 4 * vv;
                    float cx = m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3];
                    float cy = m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7];
                    float cz = m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11], sdf;
                    long u, w;
                    size_t px;

                    if (cz <= 1e-6f) {
                        continue;
                    }

                    u = lrintf(k[0] * cx / cz + k[2]);
                    w = lrintf(k[1] * cy / cz + k[3]);

                    if (u < 0 || w < 0 || u >= S || w >= S) {
                        continue;
                    }

                    px = (size_t)vv * P + (size_t)w * S + u;

                    if (!ok[px]) {
                        continue;
                    }

                    sdf = depth[px] - cz;

                    if (sdf < -trunc) {
                        continue;
                    }

                    sd += sdf > trunc ? 1.0f : sdf / trunc;
                    sw += 1;
                    nearv += sdf < trunc;

                    if (fabsf(sdf) < 0.4f * trunc) { /* the colour: nearer */
                        const float* im = images + (size_t)vv * 3 * P + (size_t)w * S + u;

                        c[0] += im[0];
                        c[1] += im[P];
                        c[2] += im[2 * P];
                        cw += 1;
                    }
                }

                val[g] = sw > 0 ? sd / sw : 1.0f;

                /* a surface only where two views put one (of three or more):
                   one view's stray depth makes the floating bits */
                if (V >= 3 && nearv < 2 && val[g] < 0) {
                    val[g] = 0.05f;
                }

                wgt[g] = (uint8_t)(sw > 255 ? 255 : sw);

                for (d = 0; d < 3; d++) {
                    float cc = cw > 0 ? c[d] / cw : 0.5f;

                    col[3 * g + d] = (uint8_t)lrintf((cc < 0 ? 0 : cc > 1 ? 1 : cc) * 255);
                }
            }
        }
    }

    if (volume && *volume) {
        /* voxel (i, j, k) at lo + cell (i, j, k), shown z up like the mesh:
           (x, z, -y) */
        double af[12] = {cell, 0, 0, lo[0], 0, 0, cell, lo[2], 0, -cell, 0, -lo[1]};

        if (save_jnifti(volume, val, wgt, nx, ny, nz, cell, trunc, af) != 0) {
            goto done;
        }
    }

    /* marching tetrahedra, slab by slab into per-thread lists of triangle
       corners (each a lattice edge with its position and colour) */
#ifdef _OPENMP
    {
        extern int omp_get_max_threads(void);
        nthr = omp_get_max_threads();
    }
#endif
    lists = (evlist*)calloc((size_t)nthr, sizeof(evlist));

    if (!lists) {
        goto done;
    }

    {
        static const int tets[6][4] = {{0, 1, 3, 7}, {0, 2, 3, 7}, {0, 2, 6, 7},
            {0, 4, 6, 7}, {0, 4, 5, 7}, {0, 1, 5, 7}
        };
        int fail = 0;

        #pragma omp parallel for schedule(dynamic, 1)

        for (z = 0; z < nz - 1; z++) {
            int x, y, t, a, d, tid = 0;
            evlist* L;

#ifdef _OPENMP
            {
                extern int omp_get_thread_num(void);
                tid = omp_get_thread_num();
            }
#endif
            L = lists + tid;

            for (y = 0; y < ny - 1; y++) {
                for (x = 0; x < nx - 1; x++) {
                    size_t g[8];
                    float f[8];
                    int skip = 0;

                    for (a = 0; a < 8; a++) {
                        g[a] = ((size_t)(z + (a >> 2)) * ny + (y + ((a >> 1) & 1))) * nx + x + (a & 1);
                        f[a] = val[g[a]];

                        if (wgt[g[a]] == 0) {
                            skip = 1;
                        }
                    }

                    if (skip) {
                        continue;
                    }

                    for (t = 0; t < 6; t++) {
                        int in[4], out_[4], ni = 0, no = 0, e, nc = 0;
                        evert c[4];

                        for (a = 0; a < 4; a++) {
                            int k = tets[t][a];

                            if (f[k] < 0) {
                                in[ni++] = k;
                            } else {
                                out_[no++] = k;
                            }
                        }

                        if (ni == 0 || no == 0) {
                            continue;
                        }

                        /* the crossings: 1 or 3 inside give a triangle, 2 a quad
                           (in0-out0, in0-out1, in1-out1, in1-out0: a cycle) */
                        {
                            int pairs[4][2], np = 0;

                            if (ni == 1) {
                                for (e = 0; e < 3; e++) {
                                    pairs[np][0] = in[0];
                                    pairs[np++][1] = out_[e];
                                }
                            } else if (no == 1) {
                                for (e = 0; e < 3; e++) {
                                    pairs[np][0] = in[e];
                                    pairs[np++][1] = out_[0];
                                }
                            } else {
                                pairs[0][0] = in[0];
                                pairs[0][1] = out_[0];
                                pairs[1][0] = in[0];
                                pairs[1][1] = out_[1];
                                pairs[2][0] = in[1];
                                pairs[2][1] = out_[1];
                                pairs[3][0] = in[1];
                                pairs[3][1] = out_[0];
                                np = 4;
                            }

                            for (e = 0; e < np; e++) {
                                int A = pairs[e][0], B = pairs[e][1];
                                size_t ga = g[A], gb = g[B];
                                float s = f[A] / (f[A] - f[B]);
                                float pa[3] = {lo[0] + (x + (A & 1))* cell, lo[1] + (y + ((A >> 1) & 1))* cell,
                                               lo[2] + (z + (A >> 2))* cell
                                              };
                                float pb[3] = {lo[0] + (x + (B & 1))* cell, lo[1] + (y + ((B >> 1) & 1))* cell,
                                               lo[2] + (z + (B >> 2))* cell
                                              };

                                c[nc].key = ga < gb ? ((uint64_t)ga << 32) | gb : ((uint64_t)gb << 32) | ga;

                                for (d = 0; d < 3; d++) {
                                    c[nc].p[d] = pa[d] + s * (pb[d] - pa[d]);
                                    c[nc].c[d] = (col[3 * ga + d] + s * (col[3 * gb + d] - col[3 * ga + d])) / 255.f;
                                }

                                nc++;
                            }

                            /* orient: the normal toward the outside (from an
                               inside corner to an outside one) */
                            {
                                float u1[3], u2[3], nrm[3], dir[3];
                                int A = in[0], B = out_[0];

                                for (d = 0; d < 3; d++) {
                                    u1[d] = c[1].p[d] - c[0].p[d];
                                    u2[d] = c[2].p[d] - c[0].p[d];
                                }

                                nrm[0] = u1[1] * u2[2] - u1[2] * u2[1];
                                nrm[1] = u1[2] * u2[0] - u1[0] * u2[2];
                                nrm[2] = u1[0] * u2[1] - u1[1] * u2[0];
                                dir[0] = (float)((B & 1) - (A & 1));
                                dir[1] = (float)(((B >> 1) & 1) - ((A >> 1) & 1));
                                dir[2] = (float)((B >> 2) - (A >> 2));

                                if (nrm[0] * dir[0] + nrm[1] * dir[1] + nrm[2] * dir[2] < 0) {
                                    /* reverse the cycle */
                                    evert tmp = c[1];

                                    c[1] = c[nc - 1];
                                    c[nc - 1] = tmp;
                                }
                            }

                            if (ev_push(L, &c[0]) || ev_push(L, &c[1]) || ev_push(L, &c[2])) {
                                fail = 1;
                            }

                            if (nc == 4 && (ev_push(L, &c[0]) || ev_push(L, &c[2]) || ev_push(L, &c[3]))) {
                                fail = 1;
                            }
                        }
                    }
                }
            }
        }

        if (fail) {
            goto done;
        }
    }

    /* weld: one vertex per lattice edge */
    {
        size_t total = 0, k, nv = 0;
        evert* all, *uniq;
        int t;

        for (t = 0; t < nthr; t++) {
            total += lists[t].n;
        }

        if (total < 3) {
            goto done;
        }

        all = (evert*)malloc(sizeof(evert) * total);
        uniq = (evert*)malloc(sizeof(evert) * total);
        out->f = (int32_t*)malloc(sizeof(int32_t) * total);

        if (!all || !uniq || !out->f) {
            free(all);
            free(uniq);
            goto done;
        }

        for (t = 0, k = 0; t < nthr; t++) {
            memcpy(all + k, lists[t].v, lists[t].n * sizeof(evert));
            k += lists[t].n;
        }

        memcpy(uniq, all, total * sizeof(evert));
        qsort(uniq, total, sizeof(evert), cmp_evert);

        for (k = 0; k < total; k++) {
            if (nv == 0 || uniq[k].key != uniq[nv - 1].key) {
                uniq[nv++] = uniq[k];
            }
        }

        out->v = (float*)malloc(sizeof(float) * 3 * nv);
        out->rgb = (uint8_t*)malloc(3 * nv);

        if (!out->v || !out->rgb) {
            free(all);
            free(uniq);
            goto done;
        }

        for (k = 0; k < nv; k++) {
            /* z up: the first camera's (x right, y down, z forward) turned to
               (x, z, -y), a rotation (the triangles keep their winding), so a
               mesh viewer shows the model upright */
            out->v[3 * k] = uniq[k].p[0];
            out->v[3 * k + 1] = uniq[k].p[2];
            out->v[3 * k + 2] = -uniq[k].p[1];

            for (d = 0; d < 3; d++) {
                float c = uniq[k].c[d];

                out->rgb[3 * k + d] = (uint8_t)lrintf((c < 0 ? 0 : c > 1 ? 1 : c) * 255);
            }
        }

        for (k = 0; k < total; k++) {
            size_t a = 0, b = nv;

            while (a + 1 < b) {
                size_t m = (a + b) / 2;

                if (uniq[m].key <= all[k].key) {
                    a = m;
                } else {
                    b = m;
                }
            }

            out->f[k] = (int32_t)a;
        }

        out->nv = (int)nv;
        out->nf = (int)(total / 3);
        free(all);
        free(uniq);
    }

    rc = 0;
done:

    if (lists) {
        int t;

        for (t = 0; t < nthr; t++) {
            free(lists[t].v);
        }

        free(lists);
    }

    if (rc) {
        pz_mesh_free(out);
    }

    free(w2c);
    free(kk);
    free(ok);
    free(val);
    free(wgt);
    free(col);
    return rc;
}

/* ---------------- JMesh ---------------- */

typedef struct {
    FILE* f;
    int bin;
} jw;

static void b64(FILE* f, const uint8_t* s, size_t n) {
    static const char t[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t i;

    for (i = 0; i + 2 < n; i += 3) {
        fputc(t[s[i] >> 2], f);
        fputc(t[((s[i] & 3) << 4) | (s[i + 1] >> 4)], f);
        fputc(t[((s[i + 1] & 15) << 2) | (s[i + 2] >> 6)], f);
        fputc(t[s[i + 2] & 63], f);
    }

    if (n - i == 1) {
        fputc(t[s[i] >> 2], f);
        fputc(t[(s[i] & 3) << 4], f);
        fputs("==", f);
    } else if (n - i == 2) {
        fputc(t[s[i] >> 2], f);
        fputc(t[((s[i] & 3) << 4) | (s[i + 1] >> 4)], f);
        fputc(t[(s[i + 1] & 15) << 2], f);
        fputc('=', f);
    }
}

/* BJData (little-endian) integers: always int32 'l' or int64 'L' */
static void bj_int(FILE* f, int64_t v) {
    if (v >= INT32_MIN && v <= INT32_MAX) {
        int32_t x = (int32_t)v;

        fputc('l', f);
        fwrite(&x, 4, 1, f);
    } else {
        fputc('L', f);
        fwrite(&v, 8, 1, f);
    }
}

/* an object key: "name": (text) or its length and bytes (BJData) */
static void j_key(jw* w, const char* k, int first) {
    if (w->bin) {
        bj_int(w->f, (int64_t)strlen(k));
        fputs(k, w->f);
    } else {
        fprintf(w->f, "%s\"%s\":", first ? "" : ",", k);
    }
}

static void j_str(jw* w, const char* s) {
    if (w->bin) {
        fputc('S', w->f);
        bj_int(w->f, (int64_t)strlen(s));
        fputs(s, w->f);
    } else {
        fprintf(w->f, "\"%s\"", s);
    }
}

static void j_open(jw* w) {
    fputc('{', w->f);
}

static void j_close(jw* w) {
    fputc('}', w->f);
}

/* a list of integers / numbers */
static void j_ints(jw* w, const int64_t* v, int n) {
    int i;

    fputc('[', w->f);

    for (i = 0; i < n; i++) {
        if (w->bin) {
            bj_int(w->f, v[i]);
        } else {
            fprintf(w->f, "%s%lld", i ? "," : "", (long long)v[i]);
        }
    }

    fputc(']', w->f);
}

static void j_num(jw* w, double v) {
    if (w->bin) {
        fputc('D', w->f);
        fwrite(&v, 8, 1, w->f);
    } else {
        fprintf(w->f, "%.9g", v);
    }
}

static void j_nums(jw* w, const double* v, int n) {
    int i;

    fputc('[', w->f);

    for (i = 0; i < n; i++) {
        if (!w->bin && i) {
            fputc(',', w->f);
        }

        j_num(w, v[i]);
    }

    fputc(']', w->f);
}

/* a JData annotated array: zlib-compressed, base64 in text */
static int j_arrayn(jw* w, const void* data, size_t nbytes, const char* type, int nd, const int64_t* dims) {
    uLongf zn = compressBound((uLong)nbytes);
    uint8_t* z = (uint8_t*)malloc(zn);
    int64_t n = 1;
    int i;

    for (i = 0; i < nd; i++) {
        n *= dims[i];
    }

    if (!z || compress2(z, &zn, (const Bytef*)data, (uLong)nbytes, 1) != Z_OK) {
        free(z);
        return -1;
    }

    j_open(w);
    j_key(w, "_ArrayType_", 1);
    j_str(w, type);
    j_key(w, "_ArraySize_", 0);
    j_ints(w, dims, nd);

    j_key(w, "_ArrayZipType_", 0);
    j_str(w, "zlib");
    j_key(w, "_ArrayZipSize_", 0);

    if (w->bin) {
        fputc('[', w->f);
        bj_int(w->f, 1);
        bj_int(w->f, n);
        fputc(']', w->f);
    } else {
        fprintf(w->f, "[1,%lld]", (long long)n);
    }

    j_key(w, "_ArrayZipData_", 0);

    if (w->bin) {
        /* an optimised uint8 array: [$U#<count><bytes> */
        fputs("[$U#", w->f);
        bj_int(w->f, (int64_t)zn);
        fwrite(z, 1, zn, w->f);
    } else {
        fputc('"', w->f);
        b64(w->f, z, zn);
        fputc('"', w->f);
    }

    j_close(w);
    free(z);
    return 0;
}

static int j_array(jw* w, const void* data, size_t nbytes, const char* type, int64_t rows, int64_t cols) {
    int64_t d[2] = {rows, cols};

    return j_arrayn(w, data, nbytes, type, 2, d);
}

/* one JNIfTI file (neurojson.org/jnifti): NIFTIHeader + NIFTIData, a 3-D
 * row-major [nx, ny, nz] volume; affine: voxel (i, j, k) to the mesh's
 * coordinates; trunc > 0 is stored as the header's Truncation */
static int save_jnii1(const char* path, const void* data, int isfloat, int nx, int ny, int nz, float cell,
                      float trunc, const double affine[12], const char* name, const char* descr,
                      const char* comment) {
    size_t N = (size_t)nx * ny * nz, L = strlen(path);
    int64_t dim[3] = {nx, ny, nz};
    double vs[3] = {cell, cell, cell}, row[4];
    jw w;
    int rc, k;

    w.f = fopen(path, "wb");
    w.bin = !(L > 5 && !strcmp(path + L - 5, ".jnii"));

    if (!w.f) {
        return -1;
    }

    j_open(&w);
    j_key(&w, "_DataInfo_", 1);
    j_open(&w);
    j_key(&w, "JNIfTIVersion", 1);
    j_str(&w, "0.5");
    j_key(&w, "Comment", 0);
    j_str(&w, comment);
    j_close(&w);
    j_key(&w, "NIFTIHeader", 0);
    j_open(&w);
    j_key(&w, "Dim", 1);
    j_ints(&w, dim, 3);
    j_key(&w, "DataType", 0);
    j_str(&w, isfloat ? "single" : "uint8");
    j_key(&w, "BitDepth", 0);
    j_num(&w, isfloat ? 32 : 8);
    j_key(&w, "VoxelSize", 0);
    j_nums(&w, vs, 3);
    j_key(&w, "ScaleSlope", 0);
    j_num(&w, 1);
    j_key(&w, "ScaleOffset", 0);
    j_num(&w, 0);
    j_key(&w, "Description", 0);
    j_str(&w, descr);
    j_key(&w, "Name", 0);
    j_str(&w, name);
    j_key(&w, "QForm", 0);
    j_num(&w, 0);
    j_key(&w, "SForm", 0);
    j_num(&w, 2);
    j_key(&w, "Affine", 0);
    fputc('[', w.f);

    for (k = 0; k < 3; k++) {
        memcpy(row, affine + 4 * k, sizeof(row));

        if (!w.bin && k) {
            fputc(',', w.f);
        }

        j_nums(&w, row, 4);
    }

    fputc(']', w.f);

    if (trunc > 0) {
        j_key(&w, "Truncation", 0);
        j_num(&w, trunc);
    }

    j_close(&w);
    j_key(&w, "NIFTIData", 0);
    rc = j_arrayn(&w, data, isfloat ? sizeof(float) * N : N, isfloat ? "single" : "uint8", 3, dim);
    j_close(&w);
    return (fclose(w.f) == 0 && rc == 0) ? 0 : -1;
}

/* the fused distance volume and its weights, as two JNIfTI files: path, and
 * path with _weight before the extension; val, wgt: the lattice's values
 * (in truncations) and photo counts, x fastest */
static int save_jnifti(const char* path, const float* val, const uint8_t* wgt, int nx, int ny, int nz, float cell,
                       float trunc,
                       const double affine[12]) {
    size_t N = (size_t)nx * ny * nz, x, y, z, L = strlen(path);
    float* d = (float*)malloc(sizeof(float) * N);
    uint8_t* wt = (uint8_t*)malloc(N);
    char* wpath = (char*)malloc(L + 16);
    const char* dot = strrchr(path, '.');
    const char* slash = strrchr(path, '/');
    size_t stem = (dot && (!slash || dot > slash)) ? (size_t)(dot - path) : L;
    int rc = -1;

    if (!d || !wt || !wpath) {
        goto done;
    }

    memcpy(wpath, path, stem);
    strcpy(wpath + stem, "_weight");
    strcat(wpath, path + stem);

    /* row-major [nx, ny, nz] (JData's order), the distance in model units */
    for (z = 0; z < (size_t)nz; z++) {
        for (y = 0; y < (size_t)ny; y++) {
            for (x = 0; x < (size_t)nx; x++) {
                size_t g = (z * ny + y) * nx + x, o = (x * ny + y) * nz + z;
                /* unseen: + the truncation, as empty space (TSDF's usual
                   convention; NaN blanks whole volumes in many viewers) --
                   the weight file's 0 tells them apart */
                d[o] = wgt[g] ? val[g] * trunc : trunc;
                wt[o] = wgt[g];
            }
        }
    }

    if (save_jnii1(path, d, 1, nx, ny, nz, cell, trunc, affine, "tsdf", "truncated signed distance, model units",
                   "generated by Pizzicato: AnySplat depth maps fused into a truncated signed distance "
                   "field (positive in front of the surface, negative behind, |d| at most the Truncation; "
                   "where no photo looked, +Truncation: the _weight file has 0 photos there)") == 0 &&
            save_jnii1(wpath, wt, 0, nx, ny, nz, cell, 0, affine, "weight", "photos seeing each voxel",
                       "generated by Pizzicato: the number of photos averaged into each voxel of the "
                       "distance volume (0: unseen)") == 0) {
        rc = 0;
    }

done:
    free(d);
    free(wt);
    free(wpath);
    return rc;
}

int pz_mesh_save_jmesh(const pz_mesh* m, const char* path, int binary) {
    jw w;
    int32_t* f1;
    int i, rc = 0;

    if (!m || m->nv < 3 || m->nf < 1) {
        return -1;
    }

    f1 = (int32_t*)malloc(sizeof(int32_t) * 3 * (size_t)m->nf);

    if (!f1) {
        return -1;
    }

    for (i = 0; i < 3 * m->nf; i++) {
        f1[i] = m->f[i] + 1; /* JMesh indices start at 1 */
    }

    w.f = fopen(path, "wb");
    w.bin = binary;

    if (!w.f) {
        free(f1);
        return -1;
    }

    j_open(&w);
    j_key(&w, "_DataInfo_", 1);
    j_open(&w);
    j_key(&w, "JMeshVersion", 1);
    j_str(&w, "0.5");
    j_key(&w, "Comment", 0);
    j_str(&w, "generated by Pizzicato (AnySplat depth, TSDF, marching tetrahedra)");
    j_close(&w);
    j_key(&w, "MeshVertex3", 0);
    j_open(&w);
    j_key(&w, "Data", 1);
    rc |= j_array(&w, m->v, sizeof(float) * 3 * (size_t)m->nv, "single", m->nv, 3);
    j_key(&w, "Properties", 0);
    j_open(&w);
    j_key(&w, "Color", 1);
    rc |= j_array(&w, m->rgb, 3 * (size_t)m->nv, "uint8", m->nv, 3);
    j_close(&w);
    j_close(&w);
    j_key(&w, "MeshTri3", 0);
    j_open(&w);
    j_key(&w, "Data", 1);
    rc |= j_array(&w, f1, sizeof(int32_t) * 3 * (size_t)m->nf, "int32", m->nf, 3);
    j_close(&w);
    j_close(&w);
    free(f1);
    return (fclose(w.f) == 0 && rc == 0) ? 0 : -1;
}

/* ---------------- clean-up ---------------- */

static int uf_find(int* p, int a) {
    while (p[a] != a) {
        p[a] = p[p[a]];
        a = p[a];
    }

    return a;
}

int pz_mesh_clean(pz_mesh* m, float min_part, int smooth) {
    int nv = m->nv, nf = m->nf, i, k, d;
    int* par = NULL, *cnt = NULL, *map = NULL, *deg = NULL, *adj = NULL;
    float* tmp = NULL;
    int rc = -1, big = 0, nv2 = 0, nf2 = 0;

    if (nv < 3 || nf < 1) {
        return 0;
    }

    par = (int*)malloc(sizeof(int) * nv);
    cnt = (int*)calloc(nv, sizeof(int));
    map = (int*)malloc(sizeof(int) * nv);

    if (!par || !cnt || !map) {
        goto done;
    }

    /* the connected pieces; those under min_part of the largest go */
    for (i = 0; i < nv; i++) {
        par[i] = i;
    }

    for (k = 0; k < nf; k++) {
        int a = uf_find(par, m->f[3 * k]), b = uf_find(par, m->f[3 * k + 1]), c = uf_find(par, m->f[3 * k + 2]);

        if (a != b) {
            par[b] = a;
        }

        c = uf_find(par, c);
        a = uf_find(par, a);

        if (a != c) {
            par[c] = a;
        }
    }

    for (k = 0; k < nf; k++) {
        int r = uf_find(par, m->f[3 * k]);

        if (++cnt[r] > big) {
            big = cnt[r];
        }
    }

    for (i = 0; i < nv; i++) {
        map[i] = -1;
    }

    for (k = 0; k < nf; k++) {
        if (cnt[uf_find(par, m->f[3 * k])] >= min_part * big) {
            for (d = 0; d < 3; d++) {
                int v = m->f[3 * k + d];

                if (map[v] < 0) {
                    map[v] = nv2;
                    nv2++;
                }

                m->f[3 * nf2 + d] = map[v];
            }

            nf2++;
        }
    }

    /* compact the vertices (map is increasing in first use, not in index:
       copy through a buffer) */
    {
        float* v2 = (float*)malloc(sizeof(float) * 3 * nv2);
        uint8_t* c2 = (uint8_t*)malloc(3 * (size_t)nv2);

        if (!v2 || !c2) {
            free(v2);
            free(c2);
            goto done;
        }

        for (i = 0; i < nv; i++) {
            if (map[i] >= 0) {
                memcpy(v2 + 3 * map[i], m->v + 3 * i, sizeof(float) * 3);
                memcpy(c2 + 3 * map[i], m->rgb + 3 * i, 3);
            }
        }

        free(m->v);
        free(m->rgb);
        m->v = v2;
        m->rgb = c2;
        m->nv = nv = nv2;
        m->nf = nf = nf2;
    }

    /* Taubin's lambda|mu smoothing (no shrinking), uniform weights over the
       edge neighbours */
    if (smooth > 0 && nv > 0) {
        int* off;

        deg = (int*)calloc((size_t)nv + 1, sizeof(int));
        adj = (int*)malloc(sizeof(int) * 6 * (size_t)nf);
        tmp = (float*)malloc(sizeof(float) * 3 * (size_t)nv);

        if (!deg || !adj || !tmp) {
            goto done;
        }

        for (k = 0; k < nf; k++) {
            for (d = 0; d < 3; d++) {
                deg[m->f[3 * k + d] + 1] += 2;
            }
        }

        for (i = 0; i < nv; i++) {
            deg[i + 1] += deg[i];
        }

        off = map; /* reuse: the fill position of each vertex */

        for (i = 0; i < nv; i++) {
            off[i] = deg[i];
        }

        for (k = 0; k < nf; k++) {
            for (d = 0; d < 3; d++) {
                int a = m->f[3 * k + d];

                adj[off[a]++] = m->f[3 * k + (d + 1) % 3];
                adj[off[a]++] = m->f[3 * k + (d + 2) % 3];
            }
        }

        for (k = 0; k < 2 * smooth; k++) {
            float f = (k & 1) ? -0.53f : 0.5f;

            #pragma omp parallel for

            for (i = 0; i < nv; i++) {
                float s[3] = {0, 0, 0};
                int j, n = deg[i + 1] - deg[i], e;

                for (j = deg[i]; j < deg[i + 1]; j++) {
                    for (e = 0; e < 3; e++) {
                        s[e] += m->v[3 * adj[j] + e];
                    }
                }

                for (e = 0; e < 3; e++) {
                    tmp[3 * i + e] = n > 0 ? m->v[3 * i + e] + f * (s[e] / n - m->v[3 * i + e]) : m->v[3 * i + e];
                }
            }

            memcpy(m->v, tmp, sizeof(float) * 3 * (size_t)nv);
        }
    }

    rc = 0;
done:
    free(par);
    free(cnt);
    free(map);
    free(deg);
    free(adj);
    free(tmp);
    return rc;
}
