/*
 * pzsplat - 3-D Gaussians and a surface mesh from a few photos (AnySplat's
 * network output; core/pzai.cpp runs the network)
 *
 * The network (tools/export_anysplat.py) gives, for V views of S x S pixels:
 *   pose  [V, 9]        VGGT's absT_quaR_FoV: world-to-camera translation,
 *                       rotation quaternion (x y z w), vertical and
 *                       horizontal field of view; the first camera is the
 *                       world frame
 *   depth [V, S, S]     depth along each camera's z
 *   conf  [V, S, S]     the depth's confidence (1 + exp: >= 1)
 *   gs    [V, 84, S, S] per pixel: density, 3 scales, 4 rotation (x y z w),
 *                       75 spherical-harmonic coefficients (3 colours x 25),
 *                       and the fusion confidence
 * Everything here is plain C on those arrays.
 */
#ifndef PZSPLAT_H
#define PZSPLAT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PZ_SPLAT_FEAT 84
#define PZ_SPLAT_SH 25 /* degree 4 */

/* the cameras: world-to-camera [R | t] (3 x 4, row-major) and pixel
 * intrinsics, for view i at w2c + 12 i and k + 4 i (fx fy cx cy) */
void pz_splat_cameras(int V, int S, const float* pose, float* w2c, float* k);

typedef struct {
    int n;
    float* pos;      /* 3n */
    float* scale;    /* 3n, world units */
    float* rot;      /* 4n, unit quaternion w x y z */
    float* opacity;  /* n, 0..1 */
    float* sh;       /* n * 3 * 25, per colour 25 coefficients (DC first) */
} pz_splat;

/* AnySplat's Gaussians: every pixel unprojected, then merged per voxel of
 * `voxel` world units (0.002 in AnySplat) with weights softmax(confidence);
 * Gaussians below `min_opacity` are dropped (0: keep all). 0 or -1. */
int pz_splat_build(int V, int S, const float* pose, const float* depth, const float* gs, float voxel,
                   float min_opacity, pz_splat* out);
void pz_splat_free(pz_splat* s);

/* the usual 3DGS .ply (binary; spherical harmonics to degree 3, opacity as a
 * logit, log scales): what splat viewers read. 0 or -1. */
int pz_splat_save_ply(const pz_splat* s, const char* path);

typedef struct {
    int nv, nf;
    float* v;       /* 3 nv; z up: the first camera's (x, z, -y) */
    uint8_t* rgb;   /* 3 nv */
    int32_t* f;     /* 3 nf, 0-based, counter-clockwise seen from outside */
    float cell;     /* the grid cell it was made on (pz_splat_mesh) */
} pz_mesh;

/* an object's own frame: a mesh point m (z up) goes to q = R (m - c0) - ctr
 * (z the table's normal, the object centred), and to its 64^3 voxel
 * floor((q scale + 0.5) 64) (TRELLIS's: the longest side 0.98 of the cube) */
typedef struct {
    float R[9], c0[3], ctr[3], scale;
} pz_frame;

/* a shape for pz_splat_mesh to fill in what the photos did not see: a 64^3
 * surface occupancy ([x][y][z], x slowest) in frame fr */
typedef struct {
    pz_frame fr;
    const uint8_t* occ;
    /* finer (may be NULL): a signed distance (in units of the frame's cube) at
     * the (res+1)^3 vertices of a res^3 grid over the same cube, x slowest;
     * fine_ok marks the vertices it is known at (elsewhere occ decides) */
    const float* fine;
    const uint8_t* fine_ok;
    int fine_res;
} pz_prior;

/* a surface: the depth maps fused into a truncated signed distance field on
 * a grid `res` cells along the scene's longest side (0: automatic -- around
 * the point the cameras look at, cells a depth pixel there), confidences below
 * each view's `keep` quantile dropped (0.3: the least sure 30%), then
 * marching tetrahedra. images: the views, [V, 3, S, S] RGB in 0..1, for the
 * vertex colours. volume (NULL: none): the distance field also saved as
 * JNIfTI, .jnii text or else .bnii binary: `volume` the signed distance
 * (float; unseen voxels +truncation, like empty space), and `volume` with _weight before the extension the
 * photos seeing each voxel (uint8); both with the Affine to the mesh's
 * coordinates. 0 or -1. */
int pz_splat_mesh(int V, int S, const float* pose, const float* depth, const float* conf, const float* images,
                  int res, float keep, const char* volume, const pz_prior* prior, pz_mesh* out);
/* (prior, NULL for none: where fewer than two views put a surface and none saw
 * the space empty, the prior's signed distance stands in -- the hidden sides,
 * the underside, the holes -- coloured from the nearest seen surface) */

/* the object on a table: the table by RANSAC over the mesh's vertices, the
 * biggest piece standing on it; its frame and its 64^3 surface occupancy;
 * fig (m->nv bytes, may be NULL) marks its vertices. 0, or -1 when there is no
 * table or nothing on it */
int pz_splat_figure(const pz_mesh* m, pz_frame* fr, uint8_t* occ64, uint8_t* fig);

/* the object's silhouette in each view (V x S x S bytes, 0 or 255): its
 * vertices (fig) projected with the views' cameras, closed, filled, opened */
void pz_splat_masks(int V, int S, const float* pose, const pz_mesh* m, const uint8_t* fig, uint8_t* masks);

/* SurfaceNets (pzsurfnet.c, after gpu_brain2mesh) of the level iso of a scalar
 * field (nx x ny x nz, x fastest; inside where field >= iso, the outside of the
 * grid outside): vertices in the grid's index units, triangles facing out of the
 * inside, rgb 0; iters Taubin-paired relaxation sweeps at rate factor (0.4),
 * each vertex kept within maxdist (0.5) of its cell's centre. 0 or -1 */
int pz_surfnet(const float* field, int nx, int ny, int nz, float iso, int iters, float factor, float maxdist,
               pz_mesh* out);

/* a mesh's colours from the views ([V, 3, S, S] RGB in 0..1, poses and depth
 * maps as pz_splat_mesh's): each vertex from the views whose depth there (and
 * in the 3 x 3 around: not on a depth edge) is within tol of it and that face
 * it, weighted by cos^2 of the angle; the vertices no
 * view sees from their neighbours' along the mesh. 0 or -1 */
int pz_mesh_color_views(pz_mesh* m, int V, int S, const float* pose, const float* depth, const float* images, float tol);
void pz_mesh_free(pz_mesh* m);

/* clean a mesh in place: the connected pieces with fewer than min_part
 * (0.02) of the largest one's triangles dropped, then `smooth` rounds of
 * Taubin's lambda|mu smoothing (0: none; 10 light, 30 strong), which
 * evens out bumps without shrinking the model. 0 or -1. */
int pz_mesh_clean(pz_mesh* m, float min_part, int smooth);

/* JMesh (neurojson.org/jmesh): MeshVertex3 {Data, Properties.Color} and
 * MeshTri3 (1-based), arrays zlib-compressed as JData annotated arrays;
 * binary 1 writes BJData (.bmsh), 0 text JSON (.jmsh). 0 or -1. */
int pz_mesh_save_jmesh(const pz_mesh* m, const char* path, int binary);

#ifdef __cplusplus
}
#endif

#endif
