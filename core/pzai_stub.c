/*
 * pzai_stub.c - the pzai.h API when Pizzicato is built without MNN
 * (plain `make`): nothing is available, every call reports that.
 */
#include "pzai.h"

#include <stddef.h>

static const char* MSG = "built without AI support (rebuild with make AI=1)";

int pz_ai_available(void) {
    return 0;
}

const char* pz_ai_error(void) {
    return MSG;
}

const char* pz_ai_stage(void) {
    return "";
}

void pz_ai_set_cache_dir(const char* dir) {
    (void)dir;
}

int pz_ai_open(const char* model, int device, int tile, int threads, pz_ai** h) {
    (void)model;
    (void)device;
    (void)tile;
    (void)threads;
    *h = NULL;
    return -1;
}

void pz_ai_close(pz_ai* h) {
    (void)h;
}

const char* pz_ai_backend(const pz_ai* h) {
    (void)h;
    return "";
}

int pz_ai_tile(const pz_ai* h) {
    (void)h;
    return 0;
}

int pz_ai_scale(const pz_ai* h) {
    (void)h;
    return 1;
}

int pz_ai_run_tiled(pz_ai* h, const pz_image* in, pz_image* out, int overlap,
                    int rx, int ry, int rw, int rh, pz_ai_progress cb, void* user) {
    (void)h;
    (void)in;
    (void)out;
    (void)overlap;
    (void)rx;
    (void)ry;
    (void)rw;
    (void)rh;
    (void)cb;
    (void)user;
    return -1;
}

int pz_ai_run_raw(pz_ai* h, const float* in, float* out) {
    (void)h;
    (void)in;
    (void)out;
    return -1;
}

int pz_ai_dim(const pz_ai* h) {
    (void)h;
    return 0;
}

int pz_ai_clip_image(pz_ai* h, const pz_image* img, float* emb) {
    (void)h;
    (void)img;
    (void)emb;
    return -1;
}

int pz_ai_clip_load_bpe(pz_ai* h, const char* vocab_json, const char* merges_txt) {
    (void)h;
    (void)vocab_json;
    (void)merges_txt;
    return -1;
}

int pz_ai_clip_tokenize(pz_ai* h, const char* text, int* ids, int max) {
    (void)h;
    (void)text;
    (void)ids;
    (void)max;
    return -1;
}

int pz_ai_clip_text(pz_ai* h, const char* text, float* emb) {
    (void)h;
    (void)text;
    (void)emb;
    return -1;
}

int pz_ai_faces(pz_ai* det, const pz_image* img, int size, float thresh, pz_face* faces, int max) {
    (void)det;
    (void)img;
    (void)size;
    (void)thresh;
    (void)faces;
    (void)max;
    return -1;
}

int pz_ai_face_embed(pz_ai* rec, const pz_image* img, const pz_face* f, float* emb) {
    (void)rec;
    (void)img;
    (void)f;
    (void)emb;
    return -1;
}

int pz_ai_face_restore(pz_ai* det, pz_ai* gfp, pz_image* img, int* nfaces) {
    (void)det;
    (void)gfp;
    (void)img;

    if (nfaces) {
        *nfaces = 0;
    }

    return -1;
}

int pz_ai_sam_encode(pz_ai* enc, const pz_image* img, float* emb) {
    (void)enc;
    (void)img;
    (void)emb;
    return -1;
}

int pz_ai_sam_mask(pz_ai* dec, const float* emb, int w, int h, const float* pts,
                   const int* labels, int n, unsigned char* mask) {
    (void)dec;
    (void)emb;
    (void)w;
    (void)h;
    (void)pts;
    (void)labels;
    (void)n;
    (void)mask;
    return -1;
}

int pz_ai_inpaint(pz_ai* lama, pz_image* img, const unsigned char* mask) {
    (void)lama;
    (void)img;
    (void)mask;
    return -1;
}

int pz_ai_caption_open(const char* dir, int device, pz_ai** h) {
    (void)dir;
    (void)device;
    *h = NULL;
    return -1;
}

int pz_ai_caption(pz_ai* h, const pz_image* img, char* text, int max) {
    (void)h;
    (void)img;

    if (max > 0) {
        text[0] = 0;
    }

    return -1;
}

int pz_ai_depth(pz_ai* h, const pz_image* img, int ow, int oh, pz_image* out) {
    (void)h;
    (void)img;
    (void)ow;
    (void)oh;
    (void)out;
    return -1;
}

int pz_ai_splat_make(const char* backbone, const char* heads, int device, const pz_image* photos, int n,
                     const char* ply, const char* mesh, const char* volume, int res, int smooth, const char* trellis,
                     int trellis_surface, pz_ai_progress cb, void* user, char* info, int infolen) {
    (void)trellis;
    (void)trellis_surface;
    (void)backbone;
    (void)heads;
    (void)device;
    (void)photos;
    (void)n;
    (void)ply;
    (void)mesh;
    (void)volume;
    (void)res;
    (void)smooth;
    (void)cb;
    (void)user;
    (void)info;
    (void)infolen;
    return -1;
}

int pz_ai_trellis_coarse(const char* dir, int device, const pz_image* views, const unsigned char* const* masks,
                         int n, const unsigned char* init, float t0, float cfg, int steps, unsigned seed,
                         const float* noise, unsigned char* occ, float* logits, float* fine, unsigned char* fine_ok,
                         pz_ai_progress cb, void* user, char* info, int infolen) {
    (void)dir;
    (void)device;
    (void)views;
    (void)masks;
    (void)n;
    (void)init;
    (void)t0;
    (void)cfg;
    (void)steps;
    (void)seed;
    (void)noise;
    (void)occ;
    (void)logits;
    (void)fine;
    (void)fine_ok;
    (void)cb;
    (void)user;
    (void)info;
    (void)infolen;
    return -1;
}
