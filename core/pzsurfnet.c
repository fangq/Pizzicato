/*
 * pzsurfnet.c -- SurfaceNets of a scalar field (pzsplat.h: pz_surfnet), the
 * CPU (OpenMP) path of gpu_brain2mesh's grayscale extractor (b2m_sn_grayscale,
 * b2m_sn_cpu; GPL-3.0-or-later, Copyright (C) 2026 Qianqian Fang), in C: the
 * shared body b2m_surfnet_body.cl included as is. One vertex per sheet of each
 * cell the level passes through, at the centroid of its sub-voxel edge
 * crossings; one quad per crossed grid edge; Taubin-paired Jacobi relaxation
 * that keeps each vertex within maxdist of its cell's centre.
 */
#include "pzsplat.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define inline static inline
#define B2M_G
#define SN_U64 uint64_t
#define SN_U32 uint32_t
#define SN_U16 uint16_t
#define SN_U8 uint8_t
#include "b2m_surfnet_body.cl"
#undef inline

/* Taubin's outward rate for the inward one (pass band 0.1), 0 if the pair would amplify */
static float taubin_mu(float lam) {
    const float mu = 1.0f / (0.1f - 1.0f / lam);

    return fabsf((1.0f - 2.0f * lam) * (1.0f - 2.0f * mu)) <= 1.0f ? mu : 0.0f;
}

typedef struct {
    uint64_t key;
} sn_edge;

static int cmp_edge(const void* a, const void* b) {
    const uint64_t x = ((const sn_edge*)a)->key, y = ((const sn_edge*)b)->key;

    return x < y ? -1 : x > y;
}

/* the relaxation neighbours (CSR): a vertex on a sheet averages its quad-edge
   neighbours; one on a boundary or non-manifold curve (an edge not in exactly two
   quads) only its two curve neighbours; a curve's end or branch point stays */
static int relax_neighbors(int nv, const int32_t* quads, size_t nq, int** ns_out, int** nb_out) {
    sn_edge* ek = (sn_edge*)malloc(sizeof(sn_edge) * nq * 4 + 1);
    int* na = (int*)calloc((size_t)nv + 1, sizeof(int)), *nj = (int*)calloc((size_t)nv + 1, sizeof(int));
    int* sa = NULL, *sj = NULL, *ca = NULL, *cj = NULL, *ns = NULL, *nb = NULL;
    size_t i, j, k, ne = nq * 4;
    int v, rc = -1;

    if (!ek || !na || !nj) {
        goto done;
    }

    for (i = 0; i < nq; i++) {
        for (k = 0; k < 4; k++) {
            uint32_t s = (uint32_t)quads[4 * i + k], t = (uint32_t)quads[4 * i + (k + 1) % 4];

            if (s > t) {
                uint32_t w = s;

                s = t;
                t = w;
            }

            ek[4 * i + k].key = ((uint64_t)s << 32) | t;
        }
    }

    qsort(ek, ne, sizeof(sn_edge), cmp_edge);

    /* two passes over the edge groups: count, then fill */
    for (i = 0; i < ne; i = j) {
        int s = (int)(ek[i].key >> 32), t = (int)(ek[i].key & 0xffffffffu);

        for (j = i; j < ne && ek[j].key == ek[i].key; j++) {
        }

        if (s != t) {
            na[s]++;
            na[t]++;

            if (j - i != 2) {
                nj[s]++;
                nj[t]++;
            }
        }
    }

    sa = (int*)malloc(sizeof(int) * ((size_t)nv + 1));
    sj = (int*)malloc(sizeof(int) * ((size_t)nv + 1));

    if (!sa || !sj) {
        goto done;
    }

    sa[0] = sj[0] = 0;

    for (v = 0; v < nv; v++) {
        sa[v + 1] = sa[v] + na[v];
        sj[v + 1] = sj[v] + nj[v];
    }

    ca = (int*)malloc(sizeof(int) * ((size_t)sa[nv] + 1));
    cj = (int*)malloc(sizeof(int) * ((size_t)sj[nv] + 1));

    if (!ca || !cj) {
        goto done;
    }

    memset(na, 0, sizeof(int) * (size_t)nv);
    memset(nj, 0, sizeof(int) * (size_t)nv);

    for (i = 0; i < ne; i = j) {
        int s = (int)(ek[i].key >> 32), t = (int)(ek[i].key & 0xffffffffu);

        for (j = i; j < ne && ek[j].key == ek[i].key; j++) {
        }

        if (s != t) {
            ca[sa[s] + na[s]++] = t;
            ca[sa[t] + na[t]++] = s;

            if (j - i != 2) {
                cj[sj[s] + nj[s]++] = t;
                cj[sj[t] + nj[t]++] = s;
            }
        }
    }

    ns = (int*)malloc(sizeof(int) * ((size_t)nv + 1));
    nb = (int*)malloc(sizeof(int) * ((size_t)sa[nv] + 1));

    if (!ns || !nb) {
        goto done;
    }

    ns[0] = 0;

    for (v = 0; v < nv; v++) {
        int n = 0;

        if (nj[v] == 0) {               /* on one sheet */
            memcpy(nb + ns[v], ca + sa[v], sizeof(int) * (size_t)na[v]);
            n = na[v];
        } else if (nj[v] == 2) {        /* along a boundary / junction curve */
            memcpy(nb + ns[v], cj + sj[v], sizeof(int) * 2);
            n = 2;
        }                               /* else fixed */

        ns[v + 1] = ns[v] + n;
    }

    *ns_out = ns;
    *nb_out = nb;
    ns = nb = NULL;
    rc = 0;
done:
    free(ek);
    free(na);
    free(nj);
    free(sa);
    free(sj);
    free(ca);
    free(cj);
    free(ns);
    free(nb);
    return rc;
}

int pz_surfnet(const float* field, int nx, int ny, int nz, float iso, int iters, float factor, float maxdist,
               pz_mesh* out) {
    const int px = nx + 2, py = ny + 2, pz = nz + 2, cx = px - 1, cy = py - 1, cz = pz - 1;
    const size_t nvox = (size_t)px * py * pz;
    const int64_t nc = (int64_t)cx * cy * cz, np = (int64_t)nvox;
    uint16_t* L = NULL;
    float* F = NULL, *P = NULL, *Pn = NULL;
    uint8_t* ncomp = NULL;
    uint64_t* packed = NULL;
    int* vbase = NULL, *home = NULL, *qoff = NULL, *ns = NULL, *nb = NULL;
    int32_t* quads = NULL;
    int64_t id, nv = 0, nq;
    int rc = -1, x, y, z;

    memset(out, 0, sizeof(*out));

    if (nx < 1 || ny < 1 || nz < 1) {
        return -1;
    }

    /* the padded grid: one voxel of 0 (outside) around, so the surface is closed */
    L = (uint16_t*)calloc(nvox, sizeof(uint16_t));
    F = (float*)calloc(nvox, sizeof(float));
    ncomp = (uint8_t*)malloc((size_t)nc);
    packed = (uint64_t*)malloc(sizeof(uint64_t) * (size_t)nc);
    vbase = (int*)malloc(sizeof(int) * (size_t)nc);
    qoff = (int*)calloc((size_t)np + 1, sizeof(int));

    if (!L || !F || !ncomp || !packed || !vbase || !qoff) {
        goto done;
    }

    #pragma omp parallel for private(x, y)

    for (z = 0; z < nz; z++) {
        for (y = 0; y < ny; y++) {
            for (x = 0; x < nx; x++) {
                const size_t d = (size_t)(x + 1) + (size_t)px * ((size_t)(y + 1) + (size_t)py * (size_t)(z + 1));
                const float f = field[((size_t)z * ny + y) * nx + x];

                F[d] = f;
                L[d] = f >= iso;
            }
        }
    }

    /* 1. sheets per cell */
    #pragma omp parallel for schedule(static)

    for (id = 0; id < nc; id++) {
        int lab[8];

        sn_cell_labels(L, px, py, (int)(id % cx), (int)((id / cx) % cy), (int)(id / ((int64_t)cx * cy)), lab);
        ncomp[id] = (uint8_t)sn_components(lab, -1, &packed[id]);
    }

    /* 2. vertex numbering, 3. positions and home cells */
    for (id = 0; id < nc; id++) {
        vbase[id] = (int)nv;
        nv += ncomp[id];
    }

    P = (float*)malloc(sizeof(float) * 3 * (size_t)nv + 1);
    Pn = (float*)malloc(sizeof(float) * 3 * (size_t)nv + 1);
    home = (int*)malloc(sizeof(int) * 3 * (size_t)nv + 1);

    if (!P || !Pn || !home) {
        goto done;
    }

    #pragma omp parallel for schedule(static)

    for (id = 0; id < nc; id++) {
        const int cx0 = (int)(id % cx), cy0 = (int)((id / cx) % cy), cz0 = (int)(id / ((int64_t)cx * cy));
        int k;

        for (k = 0; k < ncomp[id]; k++) {
            const int v = vbase[id] + k;

            sn_place(1, L, F, nvox, iso, -1, px, py, cx0, cy0, cz0, packed[id], k, &P[3 * v]);
            home[3 * v] = cx0;
            home[3 * v + 1] = cy0;
            home[3 * v + 2] = cz0;
        }
    }

    /* 4. quads: count per grid point, prefix, fill */
    #pragma omp parallel for schedule(static)

    for (id = 0; id < np; id++) {
        int q[4], la, lb, a, n = 0;

        for (a = 0; a < 3; a++) {
            n += sn_quad(L, packed, vbase, px, py, pz, (int)(id % px), (int)((id / px) % py),
                         (int)(id / ((int64_t)px * py)), a, -1, -1, q, &la, &lb);
        }

        qoff[id + 1] = n;
    }

    for (id = 0; id < np; id++) {
        qoff[id + 1] += qoff[id];
    }

    nq = qoff[np];
    quads = (int32_t*)malloc(sizeof(int32_t) * 4 * (size_t)nq + 1);

    if (!quads) {
        goto done;
    }

    #pragma omp parallel for schedule(static)

    for (id = 0; id < np; id++) {
        int o = qoff[id], q[4], la, lb, a, k;

        if (qoff[id + 1] == o) {
            continue;
        }

        for (a = 0; a < 3; a++) {
            if (sn_quad(L, packed, vbase, px, py, pz, (int)(id % px), (int)((id / px) % py),
                        (int)(id / ((int64_t)px * py)), a, -1, -1, q, &la, &lb)) {
                for (k = 0; k < 4; k++) {
                    quads[4 * (size_t)o + k] = q[k];
                }

                o++;
            }
        }
    }

    /* 5. relaxation: Jacobi sweeps, Taubin pairs */
    if (iters > 0 && nv > 0) {
        const float mu = taubin_mu(factor);
        int it, pass;

        if (relax_neighbors((int)nv, quads, (size_t)nq, &ns, &nb) != 0) {
            goto done;
        }

        for (it = 0; it < iters; it++) {
            for (pass = 0; pass < (mu != 0.0f ? 2 : 1); pass++) {
                const float rate = pass ? mu : factor;
                float* t;
                int64_t v;

                #pragma omp parallel for schedule(static)

                for (v = 0; v < nv; v++) {
                    sn_relax_one((int)v, P, ns, nb, home, rate, maxdist, Pn);
                }

                t = P;
                P = Pn;
                Pn = t;
            }
        }
    }

    /* the mesh: vertices in the unpadded grid's index units, two triangles a quad
       facing out of the high side */
    out->nv = (int)nv;
    out->nf = (int)(2 * nq);
    out->v = (float*)malloc(sizeof(float) * 3 * (size_t)nv + 1);
    out->rgb = (uint8_t*)calloc(3 * (size_t)nv + 1, 1);
    out->f = (int32_t*)malloc(sizeof(int32_t) * 6 * (size_t)nq + 1);

    if (!out->v || !out->rgb || !out->f) {
        goto done;
    }

    {
        int64_t i;
        double vol = 0;

        for (i = 0; i < nv; i++) {
            out->v[3 * i] = P[3 * i] - 1.0f;
            out->v[3 * i + 1] = P[3 * i + 1] - 1.0f;
            out->v[3 * i + 2] = P[3 * i + 2] - 1.0f;
        }

        for (i = 0; i < nq; i++) {
            const int32_t* q = quads + 4 * i;
            int32_t* f = out->f + 6 * i;

            f[0] = q[0];
            f[1] = q[1];
            f[2] = q[2];
            f[3] = q[0];
            f[4] = q[2];
            f[5] = q[3];
        }

        /* the signed volume: negative, the triangles face in -- turn them */
        for (i = 0; i < 2 * nq; i++) {
            const float* a = out->v + 3 * out->f[3 * i], *b = out->v + 3 * out->f[3 * i + 1], *c = out->v + 3 * out->f[3 * i + 2];

            vol += a[0] * ((double)b[1] * c[2] - (double)b[2] * c[1]) - a[1] * ((double)b[0] * c[2] - (double)b[2] * c[0]) +
                   a[2] * ((double)b[0] * c[1] - (double)b[1] * c[0]);
        }

        if (vol < 0) {
            for (i = 0; i < 2 * nq; i++) {
                int32_t t = out->f[3 * i + 1];

                out->f[3 * i + 1] = out->f[3 * i + 2];
                out->f[3 * i + 2] = t;
            }
        }
    }

    out->cell = 1.0f;
    rc = 0;
done:

    if (rc != 0) {
        pz_mesh_free(out);
    }

    free(L);
    free(F);
    free(ncomp);
    free(packed);
    free(vbase);
    free(qoff);
    free(P);
    free(Pn);
    free(home);
    free(quads);
    free(ns);
    free(nb);
    return rc;
}
