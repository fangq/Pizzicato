// SPDX-License-Identifier: GPL-3.0-or-later
//
// gpu_brain2mesh -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>
//
// b2m_surfnet_body.cl -- multi-material SurfaceNets (Gibson 1998, the dual of
// marching cubes), written from the published method. The construction and its
// conventions follow mimamo's mmm_surfacenets.hpp (Qianqian Fang, BSD-3-Clause):
// one vertex per cell the interface passes through, at the centroid of that
// cell's edge crossings; one quad per crossing grid edge, joining the vertices
// of the four cells around it listed as a cycle (convex, never bow-tied); a
// relaxation that keeps every vertex inside its own cell. As in mimamo, the cube
// edge and face tables are DERIVED from the corner numbering rather than
// transcribed (corner c = (c&1, (c>>1)&1, (c>>2)&1)).
//
// Added for meshing (not in mimamo):
//  * one vertex per SHEET rather than per cell (manifold dual contouring,
//    Schaefer, Ju & Warren 2007): where the interface passes a cell as several
//    disconnected sheets, each sheet gets its own vertex, so the net does not
//    pinch into non-manifold edges;
//  * sub-voxel crossings for a scalar field (level crossing) and for a TPM (where
//    the two corner tissues' probabilities are equal);
//  * a reserved padding label closing the field of view;
//  * junction-aware relaxation: a vertex on a junction curve (where 3+ materials
//    meet) moves only along that curve, a curve's branch/end points stay fixed.
//
// Like the other bodies this compiles BOTH as OpenCL (kernels at the bottom) and
// via #include as the host OpenMP reference (b2m_sn_cpu.cpp), so the CPU and GPU
// nets are the same code. The includer defines B2M_G (__global or nothing), and
// SN_U64 / SN_U32 / SN_U16 / SN_U8 (unsigned integer types).

#define SN_NOCOMP 0xFu     // packed per-edge component: 4 bits, 0xF = edge not crossed

// ---- cube tables, derived from the corner numbering --------------------------
// Edge e runs along axis a = e/4; its index k = e%4 gives the corner bits on the
// two other axes (lower axis -> bit 0 of k, higher axis -> bit 1).
inline void sn_edge_corners(int e, int* ca, int* cb) {
    const int a = e >> 2, k = e & 3;
    const int p0 = a == 0 ? 1 : 0, p1 = a == 2 ? 1 : 2;
    *ca = ((k & 1) << p0) | (((k >> 1) & 1) << p1);
    *cb = *ca | (1 << a);
}

// the edge joining corners ca, cb (which must differ in exactly one bit)
inline int sn_edge_of(int ca, int cb) {
    const int d = ca ^ cb;
    const int a = d == 1 ? 0 : (d == 2 ? 1 : 2);
    const int lo = ca < cb ? ca : cb;
    const int p0 = a == 0 ? 1 : 0, p1 = a == 2 ? 1 : 2;
    return a * 4 + ((lo >> p0) & 1) + 2 * ((lo >> p1) & 1);
}

// ---- sheets of one cell (manifold dual contouring) ---------------------------
inline int sn_find(int* par, int x) {
    while (par[x] != x) {
        par[x] = par[par[x]];
        x = par[x];
    }

    return x;
}

// Partition the crossed edges of a cell with corner labels lab[8] into sheets.
// Two crossed edges of one face belong to the same sheet when the face's
// interface curve joins them: always for 2 crossings; for 3 (a triple point on
// the face) and for 4 with 3+ labels (a multi-way junction) all of them; for a
// 2-label saddle (a checkerboard face) the crossings are paired around each
// corner of the HIGHER label -- a rule that depends on the face alone, so both
// cells sharing it agree. A cell touching the padding label keeps one sheet (the
// FOV cap is planar). Returns the sheet count; *packed gets 4 bits per edge.
inline int sn_components(const int* lab, int padlab, SN_U64* packed) {
    int cross[12], par[12];
    int haspad = 0;

    for (int c = 0; c < 8; ++c) {
        haspad |= (lab[c] == padlab);
    }

    for (int e = 0; e < 12; ++e) {
        int ca, cb;
        sn_edge_corners(e, &ca, &cb);
        cross[e] = lab[ca] != lab[cb];
        par[e] = e;
    }

    if (!haspad) {
        for (int f = 0; f < 6; ++f) {
            const int a = f >> 1, side = f & 1;
            int fe[4], n = 0, fc[4], nf = 0, lmax = -1, nlab = 0, seen[4];

            // the 4 edges lying in face f: not along its axis, both corners on its side
            for (int e = 0; e < 12; ++e) {
                int ca, cb;
                sn_edge_corners(e, &ca, &cb);

                if ((e >> 2) != a && ((ca >> a) & 1) == side && cross[e]) {
                    fe[n++] = e;
                }
            }

            if (n < 2) {
                continue;
            }

            for (int c = 0; c < 8; ++c)
                if (((c >> a) & 1) == side) {
                    fc[nf++] = c;
                    lmax = lab[c] > lmax ? lab[c] : lmax;
                    int dup = 0;

                    for (int t = 0; t < nlab; ++t) {
                        dup |= (seen[t] == lab[c]);
                    }

                    if (!dup) {
                        seen[nlab++] = lab[c];
                    }
                }

            if (n == 2 || n == 3 || nlab > 2) {
                for (int i = 1; i < n; ++i) {
                    par[sn_find(par, fe[i])] = sn_find(par, fe[0]);
                }
            } else {   // 2-label saddle: join the two crossings at each higher-label corner
                for (int j = 0; j < nf; ++j) {
                    if (lab[fc[j]] != lmax) {
                        continue;
                    }

                    int first = -1;

                    for (int i = 0; i < n; ++i) {
                        int ca, cb;
                        sn_edge_corners(fe[i], &ca, &cb);

                        if (ca == fc[j] || cb == fc[j]) {
                            if (first < 0) {
                                first = fe[i];
                            } else {
                                par[sn_find(par, fe[i])] = sn_find(par, first);
                            }
                        }
                    }
                }
            }
        }
    }

    int remap[12], nc = 0;
    SN_U64 pk = 0;

    for (int e = 0; e < 12; ++e) {
        remap[e] = -1;
    }

    for (int e = 0; e < 12; ++e) {
        SN_U64 v = SN_NOCOMP;

        if (cross[e]) {
            const int r = haspad ? 0 : sn_find(par, e);

            if (remap[r] < 0) {
                remap[r] = nc++;
            }

            v = (SN_U64)remap[r];
        }

        pk |= v << (4 * e);
    }

    *packed = pk;
    return nc;
}

// corner labels of the cell whose lowest corner is voxel (x,y,z) of the padded grid
inline void sn_cell_labels(B2M_G const SN_U16* L, int px, int py, int x, int y, int z, int* lab) {
    for (int c = 0; c < 8; ++c) {
        lab[c] = L[(x + (c & 1)) + (size_t)px * ((y + ((c >> 1) & 1)) + (size_t)py * (z + ((c >> 2) & 1)))];
    }
}

// Where along edge (ca -> cb) of cell (x,y,z) the interface falls, in [0,1].
//  mode 0: a label map -- no sub-voxel information, the midpoint;
//  mode 1: a scalar field F (padded like L) at level iso;
//  mode 2: a TPM (F = SN_NCH padded channels of size nvox): where the two
//          corner tissues' probabilities are equal along the edge.
inline float sn_cross(int mode, B2M_G const float* F, size_t nvox, float iso, int padlab, const int* lab,
                      int px, int py, int x, int y, int z, int ca, int cb) {
    if (mode == 0) {
        return 0.5f;
    }

    const size_t ia = (x + (ca & 1)) + (size_t)px * ((y + ((ca >> 1) & 1)) + (size_t)py * (z + ((ca >> 2) & 1)));
    const size_t ib = (x + (cb & 1)) + (size_t)px * ((y + ((cb >> 1) & 1)) + (size_t)py * (z + ((cb >> 2) & 1)));
    float t = 0.5f;

    if (mode == 1) {
        const float d = F[ib] - F[ia];
        t = d != 0.0f ? (iso - F[ia]) / d : 0.5f;
    } else {
        const int la = lab[ca], lb = lab[cb];

        if (la == padlab || lb == padlab) {
            return 0.5f;
        }

        const float pAa = F[(size_t)la * nvox + ia], pAb = F[(size_t)la * nvox + ib];
        const float pBa = F[(size_t)lb * nvox + ia], pBb = F[(size_t)lb * nvox + ib];
        const float d = (pAb - pAa) - (pBb - pBa);
        t = d != 0.0f ? (pBa - pAa) / d : 0.5f;
    }

    return t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
}

// Vertex of sheet `comp` of cell (x,y,z): the centroid of its crossings,
// in padded-grid coordinates.
inline void sn_place(int mode, B2M_G const SN_U16* L, B2M_G const float* F, size_t nvox, float iso, int padlab,
                     int px, int py, int x, int y, int z, SN_U64 packed, int comp, float* out) {
    int lab[8];
    sn_cell_labels(L, px, py, x, y, z, lab);
    float s[3];
    s[0] = s[1] = s[2] = 0.0f;
    int hits = 0;

    for (int e = 0; e < 12; ++e) {
        if ((int)((packed >> (4 * e)) & 0xFu) != comp) {
            continue;
        }

        int ca, cb;
        sn_edge_corners(e, &ca, &cb);
        const float t = sn_cross(mode, F, nvox, iso, padlab, lab, px, py, x, y, z, ca, cb);

        for (int d = 0; d < 3; ++d) {
            const float a = (float)((ca >> d) & 1), b = (float)((cb >> d) & 1);
            s[d] += a + t * (b - a);
        }

        ++hits;
    }

    out[0] = x + (hits ? s[0] / hits : 0.5f);
    out[1] = y + (hits ? s[1] / hits : 0.5f);
    out[2] = z + (hits ? s[2] / hits : 0.5f);
}

// ---- quads ---------------------------------------------------------------------
// Grid edge from voxel p=(x,y,z) along axis a is crossed when its two end labels
// differ. Its quad joins the vertices of the four cells around it, listed as the
// cycle (0,0),(-1,0),(-1,-1),(0,-1) in the two other axes (u,w) = (a+1,a+2)%3,
// which winds counter-clockwise about +a. Returns 1 and fills q[4] if a quad is
// emitted. Wound so the normal points toward the HIGHER label (this project's
// convention: a 0/1 mask's surface faces inward; b2m_shells flips it).
// cap: < 0 drop every quad touching the padding; >= 0 keep material<->padding
// quads (an FOV end-cap) except when the material is `cap`.
inline int sn_quad(B2M_G const SN_U16* L, B2M_G const SN_U64* packed, B2M_G const int* vbase, int px, int py,
                   int pz, int x, int y, int z, int a, int padlab, int cap, int* q, int* la_out, int* lb_out) {
    int p[3], hi[3];
    p[0] = x;
    p[1] = y;
    p[2] = z;
    hi[0] = px;
    hi[1] = py;
    hi[2] = pz;

    if (p[a] + 1 >= hi[a]) {
        return 0;
    }

    const size_t ip = x + (size_t)px * (y + (size_t)py * z);
    const size_t iq = ip + (a == 0 ? 1 : (a == 1 ? (size_t)px : (size_t)px * py));
    const int la = L[ip], lb = L[iq];

    if (la == lb) {
        return 0;
    }

    if (la == padlab || lb == padlab) {
        if (cap < 0 || (la == padlab ? lb : la) == cap) {
            return 0;
        }
    }

    const int u = (a + 1) % 3, w = (a + 2) % 3;
    const int cu[4] = { 0, -1, -1, 0 }, cw[4] = { 0, 0, -1, -1 };
    const int cx = px - 1, cy = py - 1, cz = pz - 1;
    int ring[4];

    for (int k = 0; k < 4; ++k) {
        int c[3];
        c[0] = p[0];
        c[1] = p[1];
        c[2] = p[2];
        c[u] += cu[k];
        c[w] += cw[k];

        if (c[0] < 0 || c[1] < 0 || c[2] < 0 || c[0] >= cx || c[1] >= cy || c[2] >= cz) {
            return 0;    // the grid's own boundary: leave the surface open there
        }

        // the edge seen from this cell: its lower corner sits at p - c
        const int lc = (p[0] - c[0]) | ((p[1] - c[1]) << 1) | ((p[2] - c[2]) << 2);
        const int e = sn_edge_of(lc, lc | (1 << a));
        const size_t cid = c[0] + (size_t)cx * (c[1] + (size_t)cy * c[2]);
        const int comp = (int)((packed[cid] >> (4 * e)) & 0xFu);
        ring[k] = vbase[cid] + (comp == (int)SN_NOCOMP ? 0 : comp);
    }

    const int fwd = lb > la;   // ring order faces +a, i.e. toward q

    for (int k = 0; k < 4; ++k) {
        q[k] = ring[fwd ? k : 3 - k];
    }

    *la_out = la;
    *lb_out = lb;
    return 1;
}

// ---- relaxation ------------------------------------------------------------------
// One Jacobi sweep for vertex v: move by `rate` toward the mean of its relaxation
// neighbours nb[ns[v]..ns[v+1]) (all quad-edge neighbours on a sheet, the two
// polyline neighbours on a junction curve, none at a fixed point), then clamp to
// the box [home+0.5-maxd, home+0.5+maxd] of its own cell.
inline void sn_relax_one(int v, B2M_G const float* P, B2M_G const int* ns, B2M_G const int* nb,
                         B2M_G const int* home, float rate, float maxd, B2M_G float* Pn) {
    const int s = ns[v], e = ns[v + 1];

    for (int d = 0; d < 3; ++d) {
        float p = P[3 * v + d];

        if (e > s) {
            float avg = 0.0f;

            for (int k = s; k < e; ++k) {
                avg += P[3 * nb[k] + d];
            }

            p += rate * (avg / (float)(e - s) - p);
        }

        const float c = (float)home[3 * v + d] + 0.5f;
        p = p < c - maxd ? c - maxd : (p > c + maxd ? c + maxd : p);
        Pn[3 * v + d] = p;
    }
}

#ifdef __OPENCL_VERSION__
// ------------------------------------------------------------------ kernels ---
__kernel void sn_classify(__global const ushort* L, int px, int py, int pz, int padlab,
                          __global uchar* ncomp, __global ulong* packed) {
    const int cx = px - 1, cy = py - 1, cz = pz - 1;
    const long id = get_global_id(0);

    if (id >= (long)cx * cy * cz) {
        return;
    }

    const int x = (int)(id % cx), y = (int)((id / cx) % cy), z = (int)(id / ((long)cx * cy));
    int lab[8];
    sn_cell_labels(L, px, py, x, y, z, lab);
    ulong pk;
    ncomp[id] = (uchar)sn_components(lab, padlab, &pk);
    packed[id] = pk;
}

__kernel void sn_place_k(int mode, __global const ushort* L, __global const float* F, ulong nvox, float iso,
                         int padlab, int px, int py, int pz, __global const uchar* ncomp,
                         __global const ulong* packed, __global const int* vbase, __global float* V,
                         __global int* home) {
    const int cx = px - 1, cy = py - 1, cz = pz - 1;
    const long id = get_global_id(0);

    if (id >= (long)cx * cy * cz || ncomp[id] == 0) {
        return;
    }

    const int x = (int)(id % cx), y = (int)((id / cx) % cy), z = (int)(id / ((long)cx * cy));

    for (int k = 0; k < ncomp[id]; ++k) {
        float o[3];
        sn_place(mode, L, F, (size_t)nvox, iso, padlab, px, py, x, y, z, packed[id], k, o);
        const int v = vbase[id] + k;
        V[3 * v] = o[0];
        V[3 * v + 1] = o[1];
        V[3 * v + 2] = o[2];
        home[3 * v] = x;
        home[3 * v + 1] = y;
        home[3 * v + 2] = z;
    }
}

// quads per grid point (0..3), for the prefix sum
__kernel void sn_qcount(__global const ushort* L, __global const ulong* packed, __global const int* vbase, int px,
                        int py, int pz, int padlab, int cap, __global int* qn) {
    const long id = get_global_id(0);

    if (id >= (long)px * py * pz) {
        return;
    }

    const int x = (int)(id % px), y = (int)((id / px) % py), z = (int)(id / ((long)px * py));
    int n = 0, q[4], la, lb;

    for (int a = 0; a < 3; ++a) {
        n += sn_quad(L, packed, vbase, px, py, pz, x, y, z, a, padlab, cap, q, &la, &lb);
    }

    qn[id] = n;
}

__kernel void sn_qfill(__global const ushort* L, __global const ulong* packed, __global const int* vbase, int px,
                       int py, int pz, int padlab, int cap, __global const int* qoff, __global int* Q,
                       __global int* QL) {
    const long id = get_global_id(0);

    if (id >= (long)px * py * pz) {
        return;
    }

    const int x = (int)(id % px), y = (int)((id / px) % py), z = (int)(id / ((long)px * py));
    int o = qoff[id], q[4], la, lb;

    for (int a = 0; a < 3; ++a)
        if (sn_quad(L, packed, vbase, px, py, pz, x, y, z, a, padlab, cap, q, &la, &lb)) {
            for (int k = 0; k < 4; ++k) {
                Q[4 * o + k] = q[k];
            }

            QL[2 * o] = la;
            QL[2 * o + 1] = lb;
            ++o;
        }
}

__kernel void sn_relax_k(__global const float* P, __global const int* ns, __global const int* nb,
                         __global const int* home, float rate, float maxd, __global float* Pn, int nv) {
    const int v = get_global_id(0);

    if (v < nv) {
        sn_relax_one(v, P, ns, nb, home, rate, maxd, Pn);
    }
}

// exclusive scan of one work-group's slice; block totals to bsum
__kernel void sn_scan_block(__global const int* in, __global int* out, __global int* bsum, int n,
                            __local int* tmp) {
    int gid = get_global_id(0), lid = get_local_id(0), ls = get_local_size(0);
    int v = gid < n ? in[gid] : 0;
    tmp[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int off = 1; off < ls; off <<= 1) {
        int a = lid >= off ? tmp[lid - off] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        tmp[lid] += a;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (gid < n) {
        out[gid] = tmp[lid] - v;
    }

    if (lid == ls - 1) {
        bsum[get_group_id(0)] = tmp[lid];
    }
}

__kernel void sn_scan_add(__global int* out, __global const int* boff, int n) {
    int gid = get_global_id(0);

    if (gid < n) {
        out[gid] += boff[get_group_id(0)];
    }
}

// uchar counts -> int (scan input)
__kernel void sn_widen(__global const uchar* c, __global int* o, int n) {
    int gid = get_global_id(0);

    if (gid < n) {
        o[gid] = c[gid];
    }
}
#endif
