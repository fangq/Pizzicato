/*
 * pzlens.c - lens corrections from the lensfun database (LGPL-3, the system's
 * liblensfun and its data)
 *
 * The lens is found from the photo's EXIF (camera make and model, lens
 * model; lensfun matches names loosely), then distortion, lateral
 * chromatic aberration (TCA) and vignetting are corrected for the focal
 * length and aperture the photo was taken at. Distortion and TCA are one
 * resampling: for each output pixel lensfun gives the source position of
 * each colour; the image is scaled so no empty border shows. Vignetting is
 * a gain in linear light. All three are symmetric about the centre, so
 * they work on the upright (rotated) photo at any size.
 */
#include "pzcore.h"

#include <lensfun/lensfun.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static lfDatabase* g_db;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static void db_load(void) {
    g_db = lf_db_new();

    if (g_db && lf_db_load(g_db) != LF_NO_ERROR) {
        lf_db_destroy(g_db);
        g_db = NULL;
    }
}

/* the camera and the lens, or 0 */
static int find(const char* make, const char* model, const char* lens, const lfCamera** cam,
                const lfLens** len) {
    const lfCamera** cams;
    const lfLens** lenses;

    pthread_once(&g_once, db_load);
    *cam = NULL;
    *len = NULL;

    if (!g_db || !lens || !lens[0]) {
        return 0;
    }

    pthread_mutex_lock(&g_lock);
    cams = lf_db_find_cameras(g_db, make && make[0] ? make : NULL, model && model[0] ? model : NULL);

    if (cams && cams[0]) {
        *cam = cams[0];
    }

    lenses = lf_db_find_lenses_hd(g_db, *cam, NULL, lens, 0);

    if (lenses && lenses[0]) {
        *len = lenses[0];
    }

    lf_free(cams);
    lf_free(lenses);
    pthread_mutex_unlock(&g_lock);
    return *len != NULL;
}

int pz_lens_find(const char* make, const char* model, const char* lens, char* name, int namelen) {
    const lfCamera* cam;
    const lfLens* len;

    if (name && namelen > 0) {
        name[0] = 0;
    }

    if (!find(make, model, lens, &cam, &len)) {
        return -1;
    }

    if (name && namelen > 0) {
        /* the model alone: it finds the same lens again (with the maker in
         * front, lensfun's loose match does not) */
        snprintf(name, (size_t)namelen, "%s", len->Model ? lf_mlstr_get(len->Model) : "");
    }

    return 0;
}

int pz_lens_correct(pz_image* img, const char* make, const char* model, const char* lens, float focal,
                    float aperture, int what) {
    const lfCamera* cam;
    const lfLens* len;
    lfModifier* mod;
    const int W = img->w, H = img->h;
    float crop, scale;
    int flags = 0, got, y;

    if (!img->px || W < 8 || H < 8 || focal <= 0 || !find(make, model, lens, &cam, &len)) {
        return -1;
    }

    crop = cam && cam->CropFactor > 0 ? cam->CropFactor : (len->CropFactor > 0 ? len->CropFactor : 1.5f);

    if (aperture <= 0) {
        aperture = len->MinAperture > 0 ? len->MinAperture : 8;
    }

    if (what & PZ_LENS_DISTORTION) {
        flags |= LF_MODIFY_DISTORTION;
    }

    if (what & PZ_LENS_TCA) {
        flags |= LF_MODIFY_TCA;
    }

    if (what & PZ_LENS_VIGNETTING) {
        flags |= LF_MODIFY_VIGNETTING;
    }

    if (!flags) {
        return 0;
    }

    /* lensfun's modifier is not documented as thread-safe to build; the
     * corrections themselves run outside the lock */
    pthread_mutex_lock(&g_lock);
    mod = lf_modifier_new(len, crop, W, H);

    if (!mod) {
        pthread_mutex_unlock(&g_lock);
        return -1;
    }

    got = lf_modifier_initialize(mod, len, LF_PF_F32, focal, aperture, 1000.f, 1.0f, len->Type,
                                 flags | ((flags & (LF_MODIFY_DISTORTION | LF_MODIFY_TCA)) ? LF_MODIFY_SCALE : 0),
                                 0);
    scale = lf_modifier_get_auto_scale(mod, 0);
    lf_modifier_destroy(mod);
    mod = lf_modifier_new(len, crop, W, H);
    got = lf_modifier_initialize(mod, len, LF_PF_F32, focal, aperture, 1000.f, scale > 0 ? scale : 1.0f,
                                 len->Type, flags | LF_MODIFY_SCALE, 0);
    pthread_mutex_unlock(&g_lock);

    {
        static float lin[256];
        static uint8_t enc[4096];
        static int init = 0;
        const size_t n = (size_t)W * H;
        float* src = (float*)malloc(n * 3 * sizeof(float));
        size_t i;
        int k;

        if (!src) {
            lf_modifier_destroy(mod);
            return -1;
        }

        if (!init) {
            for (k = 0; k < 256; k++) {
                double v = k / 255.0;
                lin[k] = (float)(v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4));
            }

            for (k = 0; k < 4096; k++) {
                double v = k / 4095.0;
                v = v <= 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1 / 2.4) - 0.055;
                enc[k] = (uint8_t)lrint(v * 255);
            }

            init = 1;
        }

        for (i = 0; i < n; i++) {
            uint32_t p = img->px[i];
            src[3 * i] = lin[(p >> 16) & 255];
            src[3 * i + 1] = lin[(p >> 8) & 255];
            src[3 * i + 2] = lin[p & 255];
        }

        /* vignetting: a gain on the source, in place */
        if (got & LF_MODIFY_VIGNETTING) {
            #pragma omp parallel for schedule(static)

            for (y = 0; y < H; y++) {
                lf_modifier_apply_color_modification(mod, src + (size_t)y * W * 3, 0, (float)y, W, 1,
                                                     LF_CR_3(RED, GREEN, BLUE), W * 3 * (int)sizeof(float));
            }
        }

        /* distortion, TCA and the scale: where each output pixel's colours come from */
        if (got & (LF_MODIFY_DISTORTION | LF_MODIFY_TCA | LF_MODIFY_SCALE)) {
            #pragma omp parallel for schedule(dynamic, 16)

            for (y = 0; y < H; y++) {
                float* pos = (float*)malloc(sizeof(float) * 6 * W);
                int x, c;

                if (!pos) {
                    continue;
                }

                if (!lf_modifier_apply_subpixel_geometry_distortion(mod, 0, (float)y, W, 1, pos)) {
                    free(pos);
                    continue;
                }

                for (x = 0; x < W; x++) {
                    uint32_t o = 0xFF000000u & img->px[(size_t)y * W + x];

                    for (c = 0; c < 3; c++) {
                        float sx = pos[6 * x + 2 * c], sy = pos[6 * x + 2 * c + 1], ax, ay, v;
                        int x0, y0, x1, y1, q;

                        sx = sx < 0 ? 0 : sx > W - 1 ? W - 1 : sx;
                        sy = sy < 0 ? 0 : sy > H - 1 ? H - 1 : sy;
                        x0 = (int)sx;
                        y0 = (int)sy;
                        x1 = x0 + 1 < W ? x0 + 1 : x0;
                        y1 = y0 + 1 < H ? y0 + 1 : y0;
                        ax = sx - x0;
                        ay = sy - y0;
                        v = (src[((size_t)y0 * W + x0) * 3 + c] * (1 - ax) + src[((size_t)y0 * W + x1) * 3 + c] * ax) *
                            (1 - ay) +
                            (src[((size_t)y1 * W + x0) * 3 + c] * (1 - ax) + src[((size_t)y1 * W + x1) * 3 + c] * ax) * ay;
                        q = (int)(v * 4095.f + 0.5f);
                        o |= (uint32_t)enc[q < 0 ? 0 : q > 4095 ? 4095 : q] << (16 - 8 * c);
                    }

                    img->px[(size_t)y * W + x] = o;
                }

                free(pos);
            }
        } else {
            #pragma omp parallel for schedule(static)

            for (y = 0; y < H; y++) {
                int x, c;

                for (x = 0; x < W; x++) {
                    size_t j = (size_t)y * W + x;
                    uint32_t o = img->px[j] & 0xFF000000u;

                    for (c = 0; c < 3; c++) {
                        int q = (int)(src[3 * j + c] * 4095.f + 0.5f);
                        o |= (uint32_t)enc[q < 0 ? 0 : q > 4095 ? 4095 : q] << (16 - 8 * c);
                    }

                    img->px[j] = o;
                }
            }
        }

        free(src);
    }

    lf_modifier_destroy(mod);
    return 0;
}
