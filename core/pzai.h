/*
 * pzai - neural-network image operations for Pizzicato (denoise,
 * super-resolution, subject masks, ...) on MNN, with its OpenCL backend on
 * the GPU and its CPU backend as the fallback.
 *
 * Plain C ABI, like pzcore.h. Built from pzai.cpp with `make AI=1`; without
 * it pzai_stub.c provides the same symbols and pz_ai_available() is 0.
 *
 * Images are pzcore's BGRA pz_image. Models take NCHW RGB float in [0,1].
 * A handle is not thread-safe: use one per thread (Pizzicato runs all AI
 * work on one GPU worker thread).
 */
#ifndef PZAI_H
#define PZAI_H

#include "pzcore.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pz_ai pz_ai;

enum { PZ_AI_CPU = 0, PZ_AI_OPENCL = 1, PZ_AI_VULKAN = 2 };

/* progress callback: done and total tiles; return nonzero to cancel */
typedef int (*pz_ai_progress)(void* user, int done, int total);

/* 1 when built with MNN */
int pz_ai_available(void);
/* the last error of this thread, "" if none */
const char* pz_ai_error(void);
/* what the long job running on this thread is doing ("TRELLIS: the detail, step 3 of
   10"): for its progress callback, valid until the next call into pzai */
const char* pz_ai_stage(void);
/* where MNN keeps its GPU auto-tuning caches (default ~/.cache/pizzicato/mnn) */
void pz_ai_set_cache_dir(const char* dir);

/* Load a .mnn model for tiles of tile x tile pixels (0 = the model's own
 * fixed input size). device: PZ_AI_*; a GPU that cannot run the model
 * falls back to the CPU. threads: CPU threads (0 = auto). */
int  pz_ai_open(const char* model, int device, int tile, int threads, pz_ai** h);
void pz_ai_close(pz_ai* h);
/* the backend actually in use: "opencl", "vulkan" or "cpu" */
const char* pz_ai_backend(const pz_ai* h);
/* the model's input tile and its output scale (1 for denoise, 4 for x4 SR) */
int  pz_ai_tile(const pz_ai* h);
int  pz_ai_scale(const pz_ai* h);

/* Run the model over in, tile by tile with overlap pixels of feathered
 * overlap, into out (in.w*scale x in.h*scale). When out->px is NULL it is
 * allocated; otherwise it must have that size, and only the tiles covering
 * the region of interest (rx,ry,rw,rh in input pixels; rw <= 0 = all) are
 * computed into it, so a caller can do the visible part first.
 * Returns 0, 1 when cancelled, negative on error. */
int  pz_ai_run_tiled(pz_ai* h, const pz_image* in, pz_image* out, int overlap,
                     int rx, int ry, int rw, int rh,
                     pz_ai_progress cb, void* user);

/* One raw forward pass on a float NCHW RGB tile (3 x tile x tile) into
 * out (3 x tile*scale x tile*scale), for parity tests against onnxruntime. */
int  pz_ai_run_raw(pz_ai* h, const float* in, float* out);

/* ---- embedding models (CLIP) ----
 * pz_ai_open with tile < 0 opens a model without the image-to-image
 * set-up; these calls then size its input themselves. Embeddings are
 * L2-normalised; dim = pz_ai_dim(h) floats. */
int  pz_ai_dim(const pz_ai* h);
/* CLIP image tower: shortest edge to 224, centre crop, CLIP's mean/std */
int  pz_ai_clip_image(pz_ai* h, const pz_image* img, float* emb);
/* CLIP text tower: load the byte-level BPE (vocab.json, merges.txt) once */
int  pz_ai_clip_load_bpe(pz_ai* h, const char* vocab_json, const char* merges_txt);
int  pz_ai_clip_tokenize(pz_ai* h, const char* text, int* ids, int max);
int  pz_ai_clip_text(pz_ai* h, const char* text, float* emb);

/* ---- faces: YuNet detection, SFace recognition (OpenCV zoo models) ---- */
typedef struct {
    float x, y, w, h;   /* box in image pixels */
    float score;
    float lm[10];       /* eyes, nose tip, mouth corners (x, y) */
} pz_face;

/* faces in img, best first, at most max; size: the detector's input edge
 * (a multiple of 32; larger finds smaller faces). Returns the count. */
int  pz_ai_faces(pz_ai* det, const pz_image* img, int size, float thresh, pz_face* faces, int max);
/* a face's 128-d identity embedding (L2-normalised; same person: cos > ~0.36) */
int  pz_ai_face_embed(pz_ai* rec, const pz_image* img, const pz_face* f, float* emb);

/* restore the faces in img (GFPGAN v1.4 at 512 px, faces found by YuNet
 * det): each is aligned to FFHQ's 5 landmarks, restored, and pasted back
 * with a soft edge. nfaces, when given, gets how many were restored. */
int  pz_ai_face_restore(pz_ai* det, pz_ai* gfp, pz_image* img, int* nfaces);

/* ---- subject masks (MobileSAM) and object removal (LaMa) ---- */
#define PZ_SAM_EMB (256 * 64 * 64)
/* MobileSAM image encoder: img's long edge goes to 1024; emb gets
 * PZ_SAM_EMB floats. Done once per photo. */
int  pz_ai_sam_encode(pz_ai* enc, const pz_image* img, float* emb);
/* the decoder: n points (x, y in img pixels; label 1 = on the subject,
 * 0 = not) -> mask (w x h bytes, 255 = subject) for an image of w x h */
int  pz_ai_sam_mask(pz_ai* dec, const float* emb, int w, int h, const float* pts,
                    const int* labels, int n, unsigned char* mask);
/* fill the masked area (mask: img.w x img.h bytes, nonzero = remove) from
 * its surroundings: the mask's neighbourhood goes through LaMa at 512 px
 * and the result is blended back with a soft edge. In place. */
int  pz_ai_inpaint(pz_ai* lama, pz_image* img, const unsigned char* mask);

/* Depth Anything V2 (opened with tile < 0): the photo's relative depth as a
 * gray ow x oh image, 255 = nearest, 0 = farthest (stretched per photo) */
int  pz_ai_depth(pz_ai* h, const pz_image* img, int ow, int oh, pz_image* out);

/* ---- scene captions (SmolVLM-256M on MNN-LLM) ----
 * dir holds the MNN-LLM export (config.json, llm.mnn, visual.mnn, ...).
 * Needs an MNN built with MNN_LLM=1; otherwise open fails. */
int  pz_ai_caption_open(const char* dir, int device, pz_ai** h);
/* a one-sentence description of img into text (UTF-8, at most max bytes
 * with the NUL); the same photo always gets the same caption */
int  pz_ai_caption(pz_ai* h, const pz_image* img, char* text, int max);

/* ---- 3-D from photos (AnySplat: VGGT-1B + a Gaussian head, MIT) ----
 * n photos (2..32; best 3..8 of one subject from different sides) -> 3-D
 * Gaussians (.ply, 3DGS's layout; NULL: none) and a coloured surface mesh
 * (JMesh: .bmsh binary, else .jmsh text; NULL: none). backbone/heads: the
 * two halves of tools/export_anysplat.py. Each photo is cropped to its
 * centre square at 448 px. The backbone runs on the GPU up to 8 photos
 * (PZ_SPLAT_GPU_MAX), else on the CPU; res: the mesh grid, cells along
 * the scene (0: automatic, around the subject at the depth maps' detail);
 * smooth: rounds of smoothing on the mesh (0 none, 10 light, 30 strong;
 * floating bits are dropped either way, pz_mesh_clean); volume (NULL:
 * none): the fused distance field as JNIfTI (.bnii / .jnii), its weights
 * in a second file, name_weight.bnii (pz_splat_mesh).
 * cb gets (done, 1000): the whole job's progress, weighted by where the time goes,
 * with pz_ai_stage() saying what it is doing. info (may be NULL) gets a one-line summary.
 * 0, 1 when cancelled, negative on error. */
int  pz_ai_splat_make(const char* backbone, const char* heads, int device, const pz_image* photos, int n,
                      const char* ply, const char* mesh, const char* volume, int res, int smooth,
                      const char* trellis, int trellis_surface, pz_ai_progress cb, void* user,
                      char* info, int infolen);
/* (trellis, NULL for none: TRELLIS's models (see pz_ai_trellis_coarse); the
 * object standing on a table then gets its hidden sides from TRELLIS, which
 * refines AnySplat's shape of it seen in the photos. trellis_surface: 0, the
 * object's surface from the photos' depth, TRELLIS's only where they saw none;
 * 1, TRELLIS's surface for all of the object (smoother; its shape, not the
 * photos' measurement), coloured from the photos) */

/* TRELLIS (TRELLIS-image-large, MIT), stage 1: the coarse shape of the object
 * the views show, as a 64^3 occupancy in TRELLIS's frame (the object centred
 * in [-0.5, 0.5]^3, z up; voxel [x][y][z], x slowest).
 *   dir     the models: trellis_dino.mnn (DINOv2 ViT-L/14-reg), trellis_flow.mnn
 *           (the flow transformer), trellis_ssenc.mnn / trellis_ssdec.mnn (the coarse VAE)
 *   views   n photos of the object; masks[i] (w x h bytes, > 204 = the object)
 *           cuts each out, as TRELLIS's preprocessing does
 *   init    NULL: generated from noise; else a 64^3 occupancy to refine (SDEdit
 *           from flow time t0, 0 < t0 < 1: lower keeps more of it)
 *   cfg     guidance strength (TRELLIS: 7.5), steps the schedule's length (25)
 *   noise   NULL: from seed; else 8 * 16^3 floats (for reproducing a run)
 *   occ     out: 64^3 bytes, 1 = occupied; logits (may be NULL): 64^3 floats
 *   fine, fine_ok (both NULL: stage 1 only): TRELLIS's stage 2 as well (needs
 *           trellis_slat.mnn, the structured-latent flow, and trellis_sdec.mnn, the
 *           mesh decoder): the signed distance at the 257^3 vertices of a 256^3 grid
 *           over the same cube (cube units, x slowest), and where it is known
 * Returns 0, 1 when cancelled, -1 (pz_ai_error). */
int  pz_ai_trellis_coarse(const char* dir, int device, const pz_image* views, const unsigned char* const* masks,
                          int n, const unsigned char* init, float t0, float cfg, int steps, unsigned seed,
                          const float* noise, unsigned char* occ, float* logits, float* fine, unsigned char* fine_ok,
                          pz_ai_progress cb, void* user, char* info, int infolen);

#ifdef __cplusplus
}
#endif

#endif
