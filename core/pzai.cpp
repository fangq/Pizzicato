/*
 * pzai.cpp - MNN-backed neural image operations (see pzai.h).
 *
 * The MNN set-up follows siamize's engine_mnn.cpp: OpenCL with FAST
 * auto-tuning (its sweep found FAST as fast as WIDE where WIDE wins and much
 * faster to tune), fp16 on the GPU, a per-model tuning cache file, and a
 * RESIZE_STATUS check because resizeSession reports out-of-memory only there.
 */
#include "pzai.h"
#include "pzsplat.h"

/* makes MNNDeviceContext visible, for choosing one of several GPUs */
#define MNN_USER_SET_DEVICE
#include <MNN/Interpreter.hpp>
#include <MNN/MNNSharedContext.h>
#include <MNN/Tensor.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>
/* MNN-LLM (tools/fetch_mnn.sh MNN_LLM=1) runs the SmolVLM captioner */
#if __has_include(<llm/llm.hpp>)
#include <llm/llm.hpp>
#define PZ_HAVE_LLM 1
#endif

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static thread_local std::string g_err;
static thread_local std::string g_stage;   /* what a long job is doing, for its progress callback */
static std::string g_cache_dir;

static void set_stage(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void set_stage(const char* fmt, ...) {
    char b[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof(b), fmt, ap);
    va_end(ap);
    g_stage = b;
}

static int fail(const std::string& msg) {
    g_err = msg;
    return -1;
}

struct pz_ai {
    std::shared_ptr<MNN::Interpreter> net;
    MNN::Session* sess = nullptr;
    MNN::Tensor* in = nullptr;
    MNN::Tensor* out = nullptr;
    std::unique_ptr<MNN::Tensor> hin, hout;
    int tile = 0, scale = 1;
    std::string backend = "cpu";
    bool cache_dirty = false;
    MNNDeviceContext dev{};
    MNN::BackendConfig bcfg;
    /* embedding models */
    bool generic = false;
    int dim = 0;
    std::vector<int> in_shape;
    std::unordered_map<std::string, int> vocab;
    std::map<std::pair<std::string, std::string>, int> ranks;
    std::string byte2u[256];
    std::unordered_map<std::string, std::vector<int>> bpe_cache;
    /* models with data-dependent shapes (SAM's decoder) run as an Express
       Module instead of a session */
    std::shared_ptr<MNN::Express::Module> mod[8]; /* SAM: by point count */
    std::string dec_base;
#ifdef PZ_HAVE_LLM
    /* the scene captioner (SmolVLM, a vision-language model) */
    MNN::Transformer::Llm* llm = nullptr;
#endif
};

/* MNN prints its CPU probe ("CPU Group: [...]", "The device supports: ...")
 * to stdout the first time a CPU runtime is made. Make one up front with
 * stdout sent to /dev/null; PZ_AI_VERBOSE=1 keeps the lines. */
static void quiet_init(void) {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* v = getenv("PZ_AI_VERBOSE");
        int nul, keep;

        if (v && *v && *v != '0') {
            return;
        }

        fflush(stdout);
        nul = open("/dev/null", O_WRONLY);
        keep = nul >= 0 ? dup(1) : -1;

        if (keep >= 0) {
            dup2(nul, 1);
        }

        {
            MNN::ScheduleConfig c;
            c.type = MNN_FORWARD_CPU;
            c.numThread = 1;
            std::vector<MNN::ScheduleConfig> cs{c};
            MNN::Interpreter::createRuntime(cs);
        }

        fflush(stdout);

        if (keep >= 0) {
            dup2(keep, 1);
            close(keep);
        }

        if (nul >= 0) {
            close(nul);
        }
    });
}

extern "C" int pz_ai_available(void) {
    return 1;
}

extern "C" const char* pz_ai_stage(void) {
    return g_stage.c_str();
}

extern "C" const char* pz_ai_error(void) {
    return g_err.c_str();
}

extern "C" void pz_ai_set_cache_dir(const char* dir) {
    g_cache_dir = dir ? dir : "";
}

static void mkdirs(const std::string& p) {
    std::string cur;

    for (size_t i = 0; i < p.size(); i++) {
        cur += p[i];

        if (p[i] == '/' && cur.size() > 1) {
            mkdir(cur.c_str(), 0755);
        }
    }

    mkdir(p.c_str(), 0755);
}

static std::string cache_file(const char* model, const char* backend) {
    std::string dir = g_cache_dir;

    if (dir.empty()) {
        const char* home = getenv("HOME");

        if (!home) {
            return "";
        }

        dir = std::string(home) + "/.cache/pizzicato/mnn";
    }

    mkdirs(dir);
    std::string base = model;
    size_t k = base.find_last_of('/');

    if (k != std::string::npos) {
        base = base.substr(k + 1);
    }

    const char* g = getenv("PZ_AI_GPU");
    const char* bf = getenv("PZ_AI_BUFFER");
    char host[64] = "";
    gethostname(host, sizeof(host) - 1);
    /* tuning differs per GPU and memory layout: one cache each */
    return dir + "/" + base + "-" + backend + "-" + host + (g ? std::string("-g") + g : "") +
           (bf ? std::string("-b") + bf : "") + ".cache";
}

/* MNN's Interpreter::GPU_TENSOR_CORES (NeuroJSON/MNN pz-fast-weight-pack): by value, so this
   builds against an MNN without it, which ignores the hint */
static const int PZ_MNN_GPU_TENSOR_CORES = 19;
/* Interpreter::KEEP_SESSION_INPUTS (the same): inputs not recycled after their last reader */
static const int PZ_MNN_KEEP_SESSION_INPUTS = 20;

/* build the session on one backend; false (and the interpreter untouched
 * for a retry) when this backend cannot run the model. tc: let MNN run the
 * 1x1 convolutions and attention on NVIDIA's tensor cores (fp16 operands, fp32
 * sums) -- only for models made for fp16 (TRELLIS's transformers): on others
 * it can be too coarse (AnySplat's object came out half its size) */
static bool make_session(pz_ai* h, const char* model, int device, int tile, int threads, bool tc) {
    MNN::ScheduleConfig cfg;
    bool gpu = device == PZ_AI_OPENCL || device == PZ_AI_VULKAN;
    cfg.type = device == PZ_AI_OPENCL ? MNN_FORWARD_OPENCL :
               device == PZ_AI_VULKAN ? MNN_FORWARD_VULKAN : MNN_FORWARD_CPU;
    cfg.backupType = MNN_FORWARD_CPU;

    if (gpu) {
        cfg.mode = device == PZ_AI_VULKAN ? MNN_GPU_TUNING_WIDE : MNN_GPU_TUNING_FAST;
        /* PZ_AI_TUNE=none|fast|normal|wide|heavy, PZ_AI_BUFFER=1: for experiments */
        const char* tn = getenv("PZ_AI_TUNE");

        if (tn && *tn) {
            cfg.mode = !strcmp(tn, "none") ? MNN_GPU_TUNING_NONE : !strcmp(tn, "normal") ? MNN_GPU_TUNING_NORMAL :
                       !strcmp(tn, "wide") ? MNN_GPU_TUNING_WIDE : !strcmp(tn, "heavy") ? MNN_GPU_TUNING_HEAVY :
                       MNN_GPU_TUNING_FAST;
        }

        const char* bf = getenv("PZ_AI_BUFFER");

        /* buffers, not images: 4x faster for SCUNet on NVIDIA's OpenCL */
        if (bf && *bf == '0') {
            cfg.mode |= MNN_GPU_MEMORY_IMAGE;
        } else if (device == PZ_AI_OPENCL) {
            cfg.mode |= MNN_GPU_MEMORY_BUFFER;
        }
    } else {
        cfg.numThread = threads > 0 ? threads :
                        std::max(1, std::min(8, (int)sysconf(_SC_NPROCESSORS_ONLN)));
    }

    h->bcfg.precision = gpu ? MNN::BackendConfig::Precision_Low :
                        MNN::BackendConfig::Precision_Normal;
    /* PZ_AI_PRECISION=high: fp32 on the GPU too, for testing */
    const char* pr = getenv("PZ_AI_PRECISION");

    if (pr && !strcmp(pr, "high")) {
        h->bcfg.precision = MNN::BackendConfig::Precision_High;
    } else if (pr && !strcmp(pr, "normal")) {
        h->bcfg.precision = MNN::BackendConfig::Precision_Normal;
    }
    h->bcfg.memory = MNN::BackendConfig::Memory_Normal;
    h->bcfg.power = MNN::BackendConfig::Power_High;
    /* PZ_AI_GPU=n picks the n-th OpenCL GPU (a machine may have several) */
    const char* g = getenv("PZ_AI_GPU");

    if (device == PZ_AI_OPENCL && g && *g) {
        /* "d" or "platform:device" (a CPU OpenCL such as PoCL may be platform 0) */
        const char* c = strchr(g, ':');
        h->dev.platformId = c ? (uint32_t)atoi(g) : 0;
        h->dev.deviceId = (uint32_t)atoi(c ? c + 1 : g);
        h->bcfg.sharedContext = &h->dev;
    }

    cfg.backendConfig = &h->bcfg;
    const char* bname = device == PZ_AI_OPENCL ? "opencl" : device == PZ_AI_VULKAN ? "vulkan" : "cpu";

    if (gpu) {
        std::string cf = cache_file(model, (std::string(bname) + (h->bcfg.precision == MNN::BackendConfig::Precision_Low ? "" : h->bcfg.precision == MNN::BackendConfig::Precision_High ? "-fp32" : "-normal")).c_str());

        if (!cf.empty()) {
            h->net->setCacheFile(cf.c_str());
        }
    }

    if (tc && device == PZ_AI_OPENCL) {
        h->net->setSessionHint((MNN::Interpreter::HintMode)PZ_MNN_GPU_TENSOR_CORES, 1);
    }

    if (tc) {   /* TRELLIS's flows: the tables and tokens set once for all steps */
        h->net->setSessionHint((MNN::Interpreter::HintMode)PZ_MNN_KEEP_SESSION_INPUTS, 1);
    }

    h->sess = h->net->createSession(cfg);

    if (!h->sess) {
        return false;
    }

    h->in = h->net->getSessionInput(h->sess, nullptr);

    if (!h->in && tile < 0) { /* several inputs: the calls name theirs */
        const auto& all = h->net->getSessionInputAll(h->sess);

        if (!all.empty()) {
            h->in = all.begin()->second;
        }
    }

    if (!h->in) {
        g_err = "the model has no input";
        return false;
    }

    if (tile < 0) { /* an embedding model: the caller sizes the input */
        h->generic = true;
        h->out = h->net->getSessionOutput(h->sess, nullptr);

        if (!h->out) {
            const auto& all = h->net->getSessionOutputAll(h->sess);

            if (!all.empty()) {
                h->out = all.begin()->second;
            }
        }
        int fwd = cfg.type;
        h->net->getSessionInfo(h->sess, MNN::Interpreter::BACKENDS, &fwd);
        h->backend = fwd == MNN_FORWARD_OPENCL ? "opencl" : fwd == MNN_FORWARD_VULKAN ? "vulkan" : "cpu";
        h->cache_dirty = gpu;
        return h->out != nullptr;
    }

    std::vector<int> shp = h->in->shape();
    int fixed = (shp.size() == 4 && shp[2] > 0 && shp[2] == shp[3]) ? shp[2] : 0;

    if (tile <= 0) {
        tile = fixed > 0 ? fixed : 256;
    }

    if (fixed > 0 && tile != fixed) {
        tile = fixed; /* fixed-shape export: its own size only */
    }

    h->net->resizeTensor(h->in, {1, 3, tile, tile});
    h->net->resizeSession(h->sess);
    int status = 0;
    h->net->getSessionInfo(h->sess, MNN::Interpreter::RESIZE_STATUS, &status);

    if (status != 0) {
        g_err = "out of memory for a " + std::to_string(tile) + " px tile";
        h->net->releaseSession(h->sess);
        h->sess = nullptr;
        return false;
    }

    h->out = h->net->getSessionOutput(h->sess, nullptr);
    std::vector<int> os = h->out ? h->out->shape() : std::vector<int>();

    if (os.size() != 4 || os[1] != 3 || os[2] % tile != 0) {
        g_err = "the model's output is not a 3-channel image";
        return false;
    }

    h->tile = tile;
    h->scale = os[2] / tile;
    h->hin.reset(MNN::Tensor::create<float>({1, 3, tile, tile}, nullptr, MNN::Tensor::CAFFE));
    h->hout.reset(MNN::Tensor::create<float>(os, nullptr, MNN::Tensor::CAFFE));
    /* which backend really runs it: MNN may put the whole graph on the CPU */
    int fwd = cfg.type;
    h->net->getSessionInfo(h->sess, MNN::Interpreter::BACKENDS, &fwd);
    h->backend = fwd == MNN_FORWARD_OPENCL ? "opencl" : fwd == MNN_FORWARD_VULKAN ? "vulkan" : "cpu";
    h->cache_dirty = gpu;
    return true;
}

static int ai_open(const char* model, int device, int tile, int threads, bool tc, pz_ai** out) {
    quiet_init();
    *out = nullptr;
    g_err.clear();
    std::unique_ptr<pz_ai> h(new pz_ai());

    if (tile < 0 && strstr(model, "_dec")) {
        /* SAM's decoder, converted once per point count (MNN mis-converts
           its dynamic shapes): <base>2.mnn .. <base>6.mnn, loaded as needed */
        std::string b = model;

        if (b.size() > 4 && b.compare(b.size() - 4, 4, ".mnn") == 0) {
            b.resize(b.size() - 4);
        }

        h->dec_base = b;

        if (access((b + "2.mnn").c_str(), R_OK) != 0) {
            return fail("cannot find " + b + "2.mnn");
        }

        h->generic = true;
        h->backend = "cpu";
        *out = h.release();
        return 0;
    }

    h->net.reset(MNN::Interpreter::createFromFile(model), MNN::Interpreter::destroy);

    if (!h->net) {
        return fail(std::string("cannot load model ") + model);
    }

    if (!make_session(h.get(), model, device, tile, threads, tc)) {
        if (device == PZ_AI_CPU) {
            return fail(g_err.empty() ? "cannot create an MNN session" : g_err);
        }

        /* the GPU cannot run it: fall back to the CPU */
        h->net.reset(MNN::Interpreter::createFromFile(model), MNN::Interpreter::destroy);

        if (!h->net || !make_session(h.get(), model, PZ_AI_CPU, tile, threads, false)) {
            return fail(g_err.empty() ? "cannot create an MNN session" : g_err);
        }
    }

    *out = h.release();
    return 0;
}

extern "C" int pz_ai_open(const char* model, int device, int tile, int threads, pz_ai** out) {
    return ai_open(model, device, tile, threads, false, out);
}

extern "C" void pz_ai_close(pz_ai* h) {
    if (!h) {
        return;
    }

    if (h->sess && h->cache_dirty) {
        h->net->updateCacheFile(h->sess);
    }

    h->hin.reset();
    h->hout.reset();
    for (auto& m : h->mod) {
        m.reset();
    }

    if (h->sess) {
        h->net->releaseSession(h->sess);
    }

#ifdef PZ_HAVE_LLM
    if (h->llm) {
        MNN::Transformer::Llm::destroy(h->llm);
    }
#endif

    delete h;
}

extern "C" const char* pz_ai_backend(const pz_ai* h) {
    return h ? h->backend.c_str() : "";
}

extern "C" int pz_ai_tile(const pz_ai* h) {
    return h ? h->tile : 0;
}

extern "C" int pz_ai_scale(const pz_ai* h) {
    return h ? h->scale : 1;
}

static int forward(pz_ai* h) {
    if (!h->in->copyFromHostTensor(h->hin.get())) {
        return fail("cannot upload a tile");
    }

    if (h->net->runSession(h->sess) != MNN::NO_ERROR) {
        return fail("MNN runSession failed");
    }

    if (!h->out->copyToHostTensor(h->hout.get())) {
        return fail("cannot download a tile");
    }

    if (h->cache_dirty) {
        /* save the GPU tuning after the first run, so it survives a crash */
        h->net->updateCacheFile(h->sess);
        h->cache_dirty = false;
    }

    return 0;
}

extern "C" int pz_ai_run_raw(pz_ai* h, const float* in, float* out) {
    size_t n = 3ull * h->tile * h->tile;
    memcpy(h->hin->host<float>(), in, n * sizeof(float));

    if (forward(h) != 0) {
        return -1;
    }

    size_t m = n * h->scale * h->scale;
    memcpy(out, h->hout->host<float>(), m * sizeof(float));
    return 0;
}

/* tile origins along one axis: 0, step, 2 step, ... with the last flush
 * against the far edge; a single tile at 0 when the image is smaller */
static std::vector<int> origins(int len, int tile, int step) {
    std::vector<int> v;

    if (len <= tile) {
        v.push_back(0);
        return v;
    }

    for (int x = 0;; x += step) {
        if (x + tile >= len) {
            v.push_back(len - tile);
            break;
        }

        v.push_back(x);
    }

    return v;
}

static inline int mirror(int i, int n) {
    if (n == 1) {
        return 0;
    }

    while (i < 0 || i >= n) {
        i = i < 0 ? -i - 1 : 2 * n - i - 1;
    }

    return i;
}

/* feathering weight across a tile: a ramp over the overlap on the sides
 * that meet another tile, flat on the sides at the image edge */
static inline float ramp(int d, int len, int ov, bool lo_edge, bool hi_edge) {
    float w = 1.f;

    if (ov > 0) {
        if (!lo_edge && d < ov) {
            w = std::min(w, (d + 0.5f) / ov);
        }

        if (!hi_edge && len - 1 - d < ov) {
            w = std::min(w, (len - d - 0.5f) / ov);
        }
    }

    return w;
}

/* has a same-size model's output run away from its input? Denoising and
 * deblurring move pixels about a local mean that stays put: the change
 * averaged over any 8 x 8 block is a percent or two. A blown tile has
 * blobs of colour that shift whole blocks by tens of percent. in and out
 * are planar RGB tiles of T x T */
static bool blown(const float* in, const float* out, int T) {
    const size_t plane = (size_t)T * T;
    size_t wild = 0;

    for (size_t k = 0; k < 3 * plane; k++) {
        wild += out[k] < -0.25f || out[k] > 1.25f;
    }

    if (wild > plane / 100) {
        return true;
    }

    for (int c = 0; c < 3; c++) {
        for (int by = 0; by + 8 <= T; by += 8) {
            for (int bx = 0; bx + 8 <= T; bx += 8) {
                float d = 0;

                for (int y = by; y < by + 8; y++) {
                    for (int x = bx; x < bx + 8; x++) {
                        size_t k = c * plane + (size_t)y * T + x;
                        d += out[k] - in[k];
                    }
                }

                if (fabsf(d) > 0.08f * 64) {
                    return true;
                }
            }
        }
    }

    return false;
}

/* a fixed faint noise, about rms/255, from a hash of the index */
static inline float dither(uint32_t k, float rms) {
    k ^= k >> 16;
    k *= 0x7feb352dU;
    k ^= k >> 15;
    k *= 0x846ca68bU;
    k ^= k >> 16;
    return ((k & 0xFFFF) / 65535.f - 0.5f) * (3.4641f * rms / 255.f);
}

extern "C" int pz_ai_run_tiled(pz_ai* h, const pz_image* in, pz_image* out, int overlap,
                               int rx, int ry, int rw, int rh,
                               pz_ai_progress cb, void* user) {
    g_err.clear();

    if (!h || !in || !in->px || in->w <= 0 || in->h <= 0) {
        return fail("no image");
    }

    const int T = h->tile, s = h->scale, W = in->w, H = in->h;
    const int OW = W * s, OH = H * s;
    overlap = std::max(0, std::min(overlap, T / 2));
    const int step = T - overlap;

    if (!out->px) {
        if (pz_alloc(out, OW, OH) != 0) {
            return fail("out of memory");
        }

        if (s == 1) {
            memcpy(out->px, in->px, (size_t)W * H * 4);
        }

        rw = 0; /* a fresh output needs every tile */
    } else if (out->w != OW || out->h != OH) {
        return fail("the output has the wrong size");
    }

    if (rw <= 0 || rh <= 0) {
        rx = 0;
        ry = 0;
        rw = W;
        rh = H;
    }

    rx = std::max(0, rx);
    ry = std::max(0, ry);
    rw = std::min(rw, W - rx);
    rh = std::min(rh, H - ry);

    if (rw <= 0 || rh <= 0) {
        return 0;
    }

    std::vector<int> xs0 = origins(W, T, step), ys0 = origins(H, T, step), xs, ys;

    for (int x : xs0) if (x < rx + rw && x + T > rx) {
            xs.push_back(x);
        }

    for (int y : ys0) if (y < ry + rh && y + T > ry) {
            ys.push_back(y);
        }

    const int total = (int)(xs.size() * ys.size());
    /* accumulate one band of tile rows at a time: rows of out above the
     * next tile row are final and get written out, so memory stays at
     * about one tile row even for a 4x upscale of a large photo */
    const int ax0 = xs.front() * s, ax1 = std::min(OW, (xs.back() + T) * s);
    const int AW = ax1 - ax0, AH = T * s;
    std::vector<float> acc((size_t)AW * AH * 3, 0.f), wsum((size_t)AW * AH, 0.f);
    int base = ys.front() * s; /* output row of acc's first row */
    const int ox0 = rx * s, ox1 = (rx + rw) * s, oy0 = ry * s, oy1 = (ry + rh) * s;
    float* tin = h->hin->host<float>();
    const size_t plane = (size_t)T * T, oplane = (size_t)T * s * T * s;
    int done = 0;

    auto flush = [&](int upto) { /* write out rows [base, upto) */
        upto = std::min(upto, OH);

        for (int y = base; y < upto; y++) {
            if (y < oy0 || y >= oy1) {
                continue;
            }

            const float* a = &acc[(size_t)(y - base) * AW * 3];
            const float* ws = &wsum[(size_t)(y - base) * AW];
            uint32_t* o = out->px + (size_t)y * OW;

            for (int x = std::max(ax0, ox0); x < std::min(ax1, ox1); x++) {
                int i = x - ax0;
                float w = ws[i] > 0 ? 1.f / ws[i] : 0.f;
                int r = (int)lrintf(std::min(1.f, std::max(0.f, a[i * 3] * w)) * 255.f);
                int g = (int)lrintf(std::min(1.f, std::max(0.f, a[i * 3 + 1] * w)) * 255.f);
                int b = (int)lrintf(std::min(1.f, std::max(0.f, a[i * 3 + 2] * w)) * 255.f);
                o[x] = (uint32_t)b | ((uint32_t)g << 8) | ((uint32_t)r << 16) | (o[x] & 0xFF000000u);

                if (s > 1) {
                    o[x] |= 0xFF000000u;
                }
            }
        }

        int keep = base + AH - upto;

        if (upto > base && keep > 0) {
            memmove(&acc[0], &acc[(size_t)(upto - base) * AW * 3], (size_t)keep * AW * 3 * sizeof(float));
            memmove(&wsum[0], &wsum[(size_t)(upto - base) * AW], (size_t)keep * AW * sizeof(float));
            std::fill(acc.begin() + (size_t)keep * AW * 3, acc.end(), 0.f);
            std::fill(wsum.begin() + (size_t)keep * AW, wsum.end(), 0.f);
        } else if (upto > base) {
            std::fill(acc.begin(), acc.end(), 0.f);
            std::fill(wsum.begin(), wsum.end(), 0.f);
        }

        base = std::max(base, upto);
    };

    for (size_t j = 0; j < ys.size(); j++) {
        const int ty = ys[j];
        flush(ty * s);

        for (size_t i = 0; i < xs.size(); i++) {
            const int tx = xs[i];

            /* BGRA -> planar RGB in [0,1], mirrored past the image edge */
            for (int y = 0; y < T; y++) {
                const uint32_t* row = in->px + (size_t)mirror(ty + y, H) * W;

                for (int x = 0; x < T; x++) {
                    uint32_t p = row[mirror(tx + x, W)];
                    size_t k = (size_t)y * T + x;
                    tin[k] = ((p >> 16) & 255) * (1.f / 255.f);
                    tin[plane + k] = ((p >> 8) & 255) * (1.f / 255.f);
                    tin[2 * plane + k] = (p & 255) * (1.f / 255.f);
                }
            }

            if (forward(h) != 0) {
                return -1;
            }

            /* a restoration model can blow up on input unlike what it was
             * trained on: NAFNet-SIDD turns a clean, dark ISO 100 patch into
             * colour noise of +-100. Such a tile is run again over a faint
             * fixed dither, which keeps it in range, else left as it was */
            if (s == 1 && blown(tin, h->hout->host<float>(), T)) {
                std::vector<float> keep(tin, tin + 3 * plane);
                bool ok = false;

                for (float rms = 3.f; rms < 10.f && !ok; rms *= 2) {
                    for (size_t k = 0; k < 3 * plane; k++) {
                        tin[k] = keep[k] + dither((uint32_t)k, rms);
                    }

                    if (forward(h) != 0) {
                        return -1;
                    }

                    ok = !blown(keep.data(), h->hout->host<float>(), T);
                }

                if (!ok) {
                    memcpy(h->hout->host<float>(), keep.data(), 3 * plane * sizeof(float));
                }

                if (getenv("PZ_AI_DEBUG")) {
                    fprintf(stderr, "  tile %d,%d blew up: %s\n", tx, ty, ok ? "redone over a dither" : "left as it was");
                }

                memcpy(tin, keep.data(), 3 * plane * sizeof(float));
            }

            const float* to = h->hout->host<float>();
            const int TS = T * s, ovs = overlap * s;
            const bool l = tx == 0, r = tx + T >= W, t = ty == 0, b = ty + T >= H;

            for (int y = 0; y < TS; y++) {
                const int oy = ty * s + y;

                if (oy >= OH) {
                    break;
                }

                const float wy = ramp(y, TS, ovs, t, b);
                float* a = &acc[(size_t)(oy - base) * AW * 3];
                float* ws = &wsum[(size_t)(oy - base) * AW];

                for (int x = 0; x < TS; x++) {
                    const int ox = tx * s + x;

                    if (ox >= OW) {
                        break;
                    }

                    const float w = wy * ramp(x, TS, ovs, l, r);
                    const size_t k = (size_t)y * TS + x;
                    const int ai = ox - ax0;
                    a[ai * 3] += w * to[k];
                    a[ai * 3 + 1] += w * to[oplane + k];
                    a[ai * 3 + 2] += w * to[2 * oplane + k];
                    ws[ai] += w;
                }
            }

            done++;

            if (cb && cb(user, done, total)) {
                return 1;
            }
        }
    }

    flush(base + AH);
    return 0;
}

/* ---------------- embedding models ---------------- */

extern "C" int pz_ai_dim(const pz_ai* h) {
    return h ? h->dim : 0;
}

/* size the input once (a fixed shape keeps the GPU from re-tuning) */
static int shape_input(pz_ai* h, const std::vector<int>& shp) {
    if (h->in_shape == shp) {
        return 0;
    }

    h->net->resizeTensor(h->in, shp);
    h->net->resizeSession(h->sess);
    int status = 0;
    h->net->getSessionInfo(h->sess, MNN::Interpreter::RESIZE_STATUS, &status);

    if (status != 0) {
        return fail("cannot allocate the model's buffers");
    }

    h->out = h->net->getSessionOutput(h->sess, nullptr);
    h->in_shape = shp;
    h->hin.reset(MNN::Tensor::create(shp, h->in->getType(), nullptr, MNN::Tensor::CAFFE));
    h->hout.reset(new MNN::Tensor(h->out, MNN::Tensor::CAFFE));
    std::vector<int> os = h->out->shape();
    h->dim = os.empty() ? 0 : os.back();
    return 0;
}

static int run_embed(pz_ai* h, float* emb) {
    if (forward(h) != 0) {
        return -1;
    }

    const float* o = h->hout->host<float>();
    double n2 = 0;

    for (int i = 0; i < h->dim; i++) {
        n2 += (double)o[i] * o[i];
    }

    float inv = n2 > 0 ? (float)(1.0 / std::sqrt(n2)) : 0.f;

    for (int i = 0; i < h->dim; i++) {
        emb[i] = o[i] * inv;
    }

    return 0;
}

extern "C" int pz_ai_clip_image(pz_ai* h, const pz_image* img, float* emb) {
    g_err.clear();

    if (!h || !img || !img->px || img->w < 2 || img->h < 2) {
        return fail("no image");
    }

    const int S = 224;

    if (shape_input(h, {1, 3, S, S}) != 0) {
        return -1;
    }

    /* shortest edge to 224, then the centre 224 x 224 */
    double f = (double)S / std::min(img->w, img->h);
    int w = std::max(S, (int)lrint(img->w * f)), hh = std::max(S, (int)lrint(img->h * f));
    pz_image r = {0, 0, NULL};

    if (pz_resize(img, w, hh, &r) != 0) {
        return fail("out of memory");
    }

    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    float* t = h->hin->host<float>();
    const int x0 = (w - S) / 2, y0 = (hh - S) / 2;

    for (int y = 0; y < S; y++) {
        for (int x = 0; x < S; x++) {
            uint32_t p = r.px[(size_t)(y0 + y) * w + x0 + x];
            float c[3] = {((p >> 16) & 255) / 255.f, ((p >> 8) & 255) / 255.f, (p & 255) / 255.f};

            for (int k = 0; k < 3; k++) {
                t[(size_t)k * S * S + y * S + x] = (c[k] - mean[k]) / stdv[k];
            }
        }
    }

    pz_free(&r);
    return run_embed(h, emb);
}

/* JSON string body -> UTF-8 (\uXXXX, surrogate pairs and the usual escapes) */
static void put_utf8(std::string& o, unsigned cp) {
    if (cp < 0x80) {
        o += (char)cp;
    } else if (cp < 0x800) {
        o += (char)(0xC0 | (cp >> 6));
        o += (char)(0x80 | (cp & 63));
    } else if (cp < 0x10000) {
        o += (char)(0xE0 | (cp >> 12));
        o += (char)(0x80 | ((cp >> 6) & 63));
        o += (char)(0x80 | (cp & 63));
    } else {
        o += (char)(0xF0 | (cp >> 18));
        o += (char)(0x80 | ((cp >> 12) & 63));
        o += (char)(0x80 | ((cp >> 6) & 63));
        o += (char)(0x80 | (cp & 63));
    }
}

extern "C" int pz_ai_clip_load_bpe(pz_ai* h, const char* vocab_json, const char* merges_txt) {
    g_err.clear();
    std::ifstream fv(vocab_json, std::ios::binary);

    if (!fv) {
        return fail(std::string("cannot read ") + vocab_json);
    }

    std::stringstream ss;
    ss << fv.rdbuf();
    const std::string js = ss.str();
    size_t i = 0;

    while (true) {
        i = js.find('"', i);

        if (i == std::string::npos) {
            break;
        }

        std::string key;
        i++;

        while (i < js.size() && js[i] != '"') {
            if (js[i] == '\\' && i + 1 < js.size()) {
                char e = js[++i];

                if (e == 'u') {
                    unsigned cp = (unsigned)strtoul(js.substr(i + 1, 4).c_str(), nullptr, 16);
                    i += 4;

                    if (cp >= 0xD800 && cp < 0xDC00 && js.compare(i + 1, 2, "\\u") == 0) {
                        unsigned lo = (unsigned)strtoul(js.substr(i + 3, 4).c_str(), nullptr, 16);
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        i += 6;
                    }

                    put_utf8(key, cp);
                } else {
                    key += e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == 'b' ? '\b' : e == 'f' ? '\f' : e;
                }
            } else {
                key += js[i];
            }

            i++;
        }

        size_t c = js.find(':', i);

        if (c == std::string::npos) {
            break;
        }

        h->vocab[key] = atoi(js.c_str() + c + 1);
        i = js.find_first_of(",}", c);

        if (i == std::string::npos) {
            break;
        }
    }

    std::ifstream fm(merges_txt);

    if (!fm) {
        return fail(std::string("cannot read ") + merges_txt);
    }

    std::string line;
    int rank = 0;

    while (std::getline(fm, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }

        size_t sp = line.find(' ');

        if (sp == std::string::npos) {
            continue;
        }

        h->ranks[ {line.substr(0, sp), line.substr(sp + 1)}] = rank++;
    }

    /* GPT-2's byte -> printable unicode map */
    std::vector<int> bs;

    for (int b = '!'; b <= '~'; b++) {
        bs.push_back(b);
    }

    for (int b = 0xA1; b <= 0xAC; b++) {
        bs.push_back(b);
    }

    for (int b = 0xAE; b <= 0xFF; b++) {
        bs.push_back(b);
    }

    std::vector<int> cs = bs;
    int n = 0;

    for (int b = 0; b < 256; b++) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n++);
        }
    }

    for (size_t k = 0; k < bs.size(); k++) {
        h->byte2u[bs[k]].clear();
        put_utf8(h->byte2u[bs[k]], (unsigned)cs[k]);
    }

    if (h->vocab.empty() || h->ranks.empty()) {
        return fail("empty CLIP vocabulary");
    }

    return 0;
}

/* split UTF-8 into code points */
static std::vector<std::pair<unsigned, std::string>> codepoints(const std::string& s) {
    std::vector<std::pair<unsigned, std::string>> v;

    for (size_t i = 0; i < s.size();) {
        unsigned char c = s[i];
        int n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        unsigned cp = n == 1 ? c : n == 2 ? c & 31 : n == 3 ? c & 15 : c & 7;

        for (int k = 1; k < n && i + k < s.size(); k++) {
            cp = (cp << 6) | (s[i + k] & 63);
        }

        v.push_back({cp, s.substr(i, n)});
        i += n;
    }

    return v;
}

static bool is_space(unsigned cp) {
    return cp == ' ' || (cp >= 9 && cp <= 13) || cp == 0xA0 || cp == 0x3000 || (cp >= 0x2000 && cp <= 0x200A);
}

/* letters: ASCII letters and, approximately, every non-ASCII code point that
 * is not a space or a common punctuation block */
static bool is_letter(unsigned cp) {
    if (cp < 128) {
        return isalpha((int)cp) != 0;
    }

    return !(cp >= 0x2010 && cp <= 0x206F) && !(cp >= 0x3000 && cp <= 0x303F) && !(cp >= 0xFF00 && cp <= 0xFF0F)
           && !(cp >= 0xA1 && cp <= 0xBF) && cp != 0xD7 && cp != 0xF7;
}

static void bpe_word(pz_ai* h, const std::string& word, std::vector<int>& out) {
    auto it = h->bpe_cache.find(word);

    if (it != h->bpe_cache.end()) {
        out.insert(out.end(), it->second.begin(), it->second.end());
        return;
    }

    std::vector<std::string> sym;

    for (unsigned char b : word) {
        sym.push_back(h->byte2u[b]);
    }

    if (sym.empty()) {
        return;
    }

    sym.back() += "</w>";

    while (sym.size() > 1) {
        int best = -1, bi = -1;

        for (size_t k = 0; k + 1 < sym.size(); k++) {
            auto r = h->ranks.find({sym[k], sym[k + 1]});

            if (r != h->ranks.end() && (best < 0 || r->second < best)) {
                best = r->second;
                bi = (int)k;
            }
        }

        if (bi < 0) {
            break;
        }

        /* merge every occurrence of that pair, left to right */
        const std::string a = sym[bi], b = sym[bi + 1];
        std::vector<std::string> ns;

        for (size_t k = 0; k < sym.size(); k++) {
            if (k + 1 < sym.size() && sym[k] == a && sym[k + 1] == b) {
                ns.push_back(a + b);
                k++;
            } else {
                ns.push_back(sym[k]);
            }
        }

        sym.swap(ns);
    }

    std::vector<int> ids;

    for (auto& t : sym) {
        auto v = h->vocab.find(t);

        if (v != h->vocab.end()) {
            ids.push_back(v->second);
        }
    }

    h->bpe_cache[word] = ids;
    out.insert(out.end(), ids.begin(), ids.end());
}

extern "C" int pz_ai_clip_tokenize(pz_ai* h, const char* text, int* ids, int max) {
    if (!h || h->vocab.empty()) {
        return fail("no CLIP vocabulary loaded");
    }

    /* lower case, then CLIP's pre-tokenizer: contractions, letter runs,
     * single digits, runs of other symbols */
    std::string low;

    for (const char* p = text; *p; p++) {
        low += (char)tolower((unsigned char)*p);
    }

    auto cps = codepoints(low);
    std::vector<int> tok = {49406};
    size_t i = 0;

    while (i < cps.size()) {
        unsigned cp = cps[i].first;

        if (is_space(cp)) {
            i++;
            continue;
        }

        std::string w;

        if (cp == '\'' && i + 1 < cps.size()) {
            static const char* con[] = {"s", "t", "re", "ve", "m", "ll", "d"};
            bool hit = false;

            for (const char* c : con) {
                size_t n = strlen(c), k;

                for (k = 0; k < n && i + 1 + k < cps.size() && cps[i + 1 + k].first == (unsigned char)c[k]; k++);

                if (k == n) {
                    w = std::string("'") + c;
                    i += 1 + n;
                    hit = true;
                    break;
                }
            }

            if (hit) {
                bpe_word(h, w, tok);
                continue;
            }
        }

        if (is_letter(cp)) {
            while (i < cps.size() && is_letter(cps[i].first)) {
                w += cps[i++].second;
            }
        } else if (cp < 128 && isdigit((int)cp)) {
            w = cps[i++].second;
        } else {
            while (i < cps.size() && !is_space(cps[i].first) && !is_letter(cps[i].first) &&
                    !(cps[i].first < 128 && isdigit((int)cps[i].first))) {
                w += cps[i++].second;
            }
        }

        bpe_word(h, w, tok);
    }

    tok.push_back(49407);

    if ((int)tok.size() > max) { /* keep the end-of-text token */
        tok.resize(max);
        tok[max - 1] = 49407;
    }

    for (size_t k = 0; k < tok.size(); k++) {
        ids[k] = tok[k];
    }

    return (int)tok.size();
}

extern "C" int pz_ai_clip_text(pz_ai* h, const char* text, float* emb) {
    g_err.clear();
    int ids[77];
    int n = pz_ai_clip_tokenize(h, text, ids, 77);

    if (n <= 0) {
        return -1;
    }

    /* the exact length: run this tower on the CPU (MNN's OpenCL gives the
     * same embedding for every query here), where a new length is cheap */
    const int L = n;

    if (shape_input(h, {1, L}) != 0) {
        return -1;
    }

    halide_type_t t = h->hin->getType();

    for (int k = 0; k < L; k++) {
        int v = k < n ? ids[k] : 49407;

        if (t.code == halide_type_int && t.bits == 64) {
            h->hin->host<int64_t>()[k] = v;
        } else if (t.code == halide_type_float) {
            h->hin->host<float>()[k] = (float)v;
        } else {
            h->hin->host<int32_t>()[k] = v;
        }
    }

    return run_embed(h, emb);
}

/* ---------------- faces ---------------- */

static MNN::Tensor* named_out(pz_ai* h, const char* name, std::vector<std::unique_ptr<MNN::Tensor>>& keep) {
    MNN::Tensor* t = h->net->getSessionOutput(h->sess, name);

    if (!t) {
        return nullptr;
    }

    keep.emplace_back(new MNN::Tensor(t, MNN::Tensor::CAFFE));
    t->copyToHostTensor(keep.back().get());
    return keep.back().get();
}

static float iou(const pz_face& a, const pz_face& b) {
    float x0 = std::max(a.x, b.x), y0 = std::max(a.y, b.y);
    float x1 = std::min(a.x + a.w, b.x + b.w), y1 = std::min(a.y + a.h, b.y + b.h);
    float in = std::max(0.f, x1 - x0) * std::max(0.f, y1 - y0);
    float u = a.w * a.h + b.w * b.h - in;
    return u > 0 ? in / u : 0.f;
}

extern "C" int pz_ai_faces(pz_ai* h, const pz_image* img, int size, float thresh, pz_face* faces, int max) {
    g_err.clear();

    if (!h || !img || !img->px || img->w < 8 || img->h < 8) {
        return fail("no image");
    }

    size = std::max(160, (size + 31) / 32 * 32);

    if (shape_input(h, {1, 3, size, size}) != 0) {
        return -1;
    }

    /* letterbox: the long edge to size, padded right and bottom */
    double f = (double)size / std::max(img->w, img->h);
    int w = std::max(1, (int)lrint(img->w * f)), hh = std::max(1, (int)lrint(img->h * f));
    pz_image r = {0, 0, NULL};

    if (pz_resize(img, w, hh, &r) != 0) {
        return fail("out of memory");
    }

    float* t = h->hin->host<float>();
    const size_t pl = (size_t)size * size;
    std::fill(t, t + 3 * pl, 0.f);

    for (int y = 0; y < hh; y++) {
        for (int x = 0; x < w; x++) {
            uint32_t p = r.px[(size_t)y * w + x];
            size_t k = (size_t)y * size + x;
            t[k] = (float)(p & 255);              /* B */
            t[pl + k] = (float)((p >> 8) & 255);  /* G */
            t[2 * pl + k] = (float)((p >> 16) & 255); /* R */
        }
    }

    pz_free(&r);

    if (!h->in->copyFromHostTensor(h->hin.get()) || h->net->runSession(h->sess) != MNN::NO_ERROR) {
        return fail("MNN runSession failed");
    }

    if (h->cache_dirty) {
        h->net->updateCacheFile(h->sess);
        h->cache_dirty = false;
    }

    std::vector<pz_face> cand;
    std::vector<std::unique_ptr<MNN::Tensor>> keep;
    const int strides[3] = {8, 16, 32};

    for (int si = 0; si < 3; si++) {
        const int st = strides[si], cols = size / st, rows = size / st;
        char n[16];
        snprintf(n, sizeof(n), "cls_%d", st);
        MNN::Tensor* cls = named_out(h, n, keep);
        snprintf(n, sizeof(n), "obj_%d", st);
        MNN::Tensor* obj = named_out(h, n, keep);
        snprintf(n, sizeof(n), "bbox_%d", st);
        MNN::Tensor* box = named_out(h, n, keep);
        snprintf(n, sizeof(n), "kps_%d", st);
        MNN::Tensor* kps = named_out(h, n, keep);

        if (!cls || !obj || !box || !kps) {
            return fail("not a YuNet model");
        }

        const float* c = cls->host<float>(), *o = obj->host<float>(), *b = box->host<float>(), *k = kps->host<float>();

        for (int i = 0; i < rows * cols; i++) {
            float sc = std::sqrt(std::min(1.f, std::max(0.f, c[i])) * std::min(1.f, std::max(0.f, o[i])));

            if (sc < thresh) {
                continue;
            }

            const int cx = i % cols, cy = i / cols;
            pz_face fc;
            float bw = std::exp(b[i * 4 + 2]) * st, bh = std::exp(b[i * 4 + 3]) * st;
            float px = (cx + b[i * 4]) * st, py = (cy + b[i * 4 + 1]) * st;
            fc.x = (float)((px - bw / 2) / f);
            fc.y = (float)((py - bh / 2) / f);
            fc.w = (float)(bw / f);
            fc.h = (float)(bh / f);
            fc.score = sc;

            for (int j = 0; j < 5; j++) {
                fc.lm[2 * j] = (float)((k[i * 10 + 2 * j] + cx) * st / f);
                fc.lm[2 * j + 1] = (float)((k[i * 10 + 2 * j + 1] + cy) * st / f);
            }

            cand.push_back(fc);
        }
    }

    std::sort(cand.begin(), cand.end(), [](const pz_face & a, const pz_face & b) {
        return a.score > b.score;
    });
    int n = 0;

    for (size_t i = 0; i < cand.size() && n < max; i++) {
        bool dup = false;

        for (int j = 0; j < n && !dup; j++) {
            dup = iou(cand[i], faces[j]) > 0.3f;
        }

        if (!dup) {
            faces[n++] = cand[i];
        }
    }

    return n;
}

extern "C" int pz_ai_face_embed(pz_ai* h, const pz_image* img, const pz_face* f, float* emb) {
    g_err.clear();

    if (!h || !img || !img->px || !f) {
        return fail("no face");
    }

    if (shape_input(h, {1, 3, 112, 112}) != 0) {
        return -1;
    }

    /* the similarity transform taking the 5 landmarks onto ArcFace's 112 px
     * template (least squares, Umeyama without reflection) */
    static const float T[10] = {38.2946f, 51.6963f, 73.5318f, 51.5014f, 56.0252f, 71.7366f,
                                41.5493f, 92.3655f, 70.7299f, 92.2041f
                               };
    double mx = 0, my = 0, tx = 0, ty = 0;

    for (int i = 0; i < 5; i++) {
        mx += f->lm[2 * i];
        my += f->lm[2 * i + 1];
        tx += T[2 * i];
        ty += T[2 * i + 1];
    }

    mx /= 5;
    my /= 5;
    tx /= 5;
    ty /= 5;
    double sxx = 0, a = 0, b = 0;

    for (int i = 0; i < 5; i++) {
        double px = f->lm[2 * i] - mx, py = f->lm[2 * i + 1] - my;
        double qx = T[2 * i] - tx, qy = T[2 * i + 1] - ty;
        sxx += px * px + py * py;
        a += px * qx + py * qy;
        b += px * qy - py * qx;
    }

    if (sxx <= 0) {
        return fail("degenerate landmarks");
    }

    a /= sxx;
    b /= sxx; /* q = [a -b; b a] (p - m) + t */
    /* inverse: p = [a b; -b a] (q - t) / (a^2 + b^2) + m */
    const double d = a * a + b * b;
    float* in = h->hin->host<float>();
    const size_t pl = 112 * 112;

    for (int y = 0; y < 112; y++) {
        for (int x = 0; x < 112; x++) {
            double qx = x - tx, qy = y - ty;
            double sx = (a * qx + b * qy) / d + mx, sy = (-b * qx + a * qy) / d + my;
            int x0 = (int)std::floor(sx), y0 = (int)std::floor(sy);
            double fx = sx - x0, fy = sy - y0;
            double acc[3] = {0, 0, 0};

            for (int k = 0; k < 4; k++) {
                int xx = x0 + (k & 1), yy = y0 + (k >> 1);
                double w = ((k & 1) ? fx : 1 - fx) * ((k >> 1) ? fy : 1 - fy);
                uint32_t p = 0;

                if (xx >= 0 && yy >= 0 && xx < img->w && yy < img->h) {
                    p = img->px[(size_t)yy * img->w + xx];
                }

                acc[0] += w * ((p >> 16) & 255);
                acc[1] += w * ((p >> 8) & 255);
                acc[2] += w * (p & 255);
            }

            /* RGB, 0..255 (OpenCV's FaceRecognizerSF: swapRB, no scaling) */
            for (int c = 0; c < 3; c++) {
                in[c * pl + (size_t)y * 112 + x] = (float)acc[c];
            }
        }
    }

    return run_embed(h, emb);
}

/* ---------------- face restoration (GFPGAN) ---------------- */

/* the similarity q = [a -b; b a] (p - m) + t taking 5 landmarks onto a
 * template, least squares (Umeyama without reflection) */
static bool sim5(const float* lm, const float* T, double& a, double& b, double& mx, double& my,
                 double& tx, double& ty) {
    mx = my = tx = ty = 0;

    for (int i = 0; i < 5; i++) {
        mx += lm[2 * i];
        my += lm[2 * i + 1];
        tx += T[2 * i];
        ty += T[2 * i + 1];
    }

    mx /= 5;
    my /= 5;
    tx /= 5;
    ty /= 5;
    double sxx = 0;
    a = b = 0;

    for (int i = 0; i < 5; i++) {
        double px = lm[2 * i] - mx, py = lm[2 * i + 1] - my;
        double qx = T[2 * i] - tx, qy = T[2 * i + 1] - ty;
        sxx += px * px + py * py;
        a += px * qx + py * qy;
        b += px * qy - py * qx;
    }

    if (sxx <= 0) {
        return false;
    }

    a /= sxx;
    b /= sxx;
    return a * a + b * b > 0;
}

static inline void bilinear(const pz_image* img, double sx, double sy, const double* fill, double* out) {
    int x0 = (int)std::floor(sx), y0 = (int)std::floor(sy);
    double fx = sx - x0, fy = sy - y0;
    out[0] = out[1] = out[2] = 0;

    for (int k = 0; k < 4; k++) {
        int xx = x0 + (k & 1), yy = y0 + (k >> 1);
        double w = ((k & 1) ? fx : 1 - fx) * ((k >> 1) ? fy : 1 - fy);

        if (xx >= 0 && yy >= 0 && xx < img->w && yy < img->h) {
            uint32_t p = img->px[(size_t)yy * img->w + xx];
            out[0] += w * ((p >> 16) & 255);
            out[1] += w * ((p >> 8) & 255);
            out[2] += w * (p & 255);
        } else {
            out[0] += w * fill[0];
            out[1] += w * fill[1];
            out[2] += w * fill[2];
        }
    }
}

extern "C" int pz_ai_face_restore(pz_ai* det, pz_ai* gfp, pz_image* img, int* nfaces) {
    g_err.clear();

    if (nfaces) {
        *nfaces = 0;
    }

    if (!det || !gfp || !img || !img->px || img->w < 16 || img->h < 16) {
        return fail("no image");
    }

    /* the faces: the detector sees the photo's long edge at up to 1280 px */
    std::vector<pz_face> fs(64);
    int big = std::max(img->w, img->h);
    int n = pz_ai_faces(det, img, std::min(1280, std::max(320, big)), 0.6f, fs.data(), (int)fs.size());

    if (n < 0) {
        return -1;
    }

    if (shape_input(gfp, {1, 3, 512, 512}) != 0) {
        return -1;
    }

    /* FFHQ's 5 landmarks in GFPGAN's 512 px face (facexlib's template) */
    static const float T[10] = {192.98138f, 239.94708f, 318.90277f, 240.1936f, 256.63416f, 314.01935f,
                                201.26117f, 371.41043f, 313.08905f, 371.15118f
                               };
    static const double gray[3] = {132, 133, 135}; /* facexlib's border, RGB */
    const size_t pl = 512 * 512;
    int done = 0;

    for (int f = 0; f < n; f++) {
        const float* lm = fs[f].lm;
        double eye = std::hypot(lm[2] - lm[0], lm[3] - lm[1]);

        /* too small to say anything about (facexlib skips under 5 px) */
        if (eye < 8) {
            continue;
        }

        double a, b, mx, my, tx, ty;

        if (!sim5(lm, T, a, b, mx, my, tx, ty)) {
            continue;
        }

        const double d = a * a + b * b;
        float* in = gfp->hin->host<float>();

        /* the aligned face, RGB in -1..1 */
        for (int y = 0; y < 512; y++) {
            for (int x = 0; x < 512; x++) {
                double qx = x - tx, qy = y - ty, c[3];
                bilinear(img, (a * qx + b * qy) / d + mx, (-b * qx + a * qy) / d + my, gray, c);

                for (int k = 0; k < 3; k++) {
                    in[k * pl + (size_t)y * 512 + x] = (float)(c[k] / 127.5 - 1.0);
                }
            }
        }

        if (forward(gfp) != 0) {
            return -1;
        }

        /* the restored face back to 0..255, as an image to sample */
        const float* o = gfp->hout->host<float>();
        pz_image R = {0, 0, NULL};

        if (pz_alloc(&R, 512, 512) != 0) {
            return fail("out of memory");
        }

        for (size_t i = 0; i < pl; i++) {
            int c[3];

            for (int k = 0; k < 3; k++) {
                float v = (o[k * pl + i] + 1.f) * 127.5f;
                c[k] = v <= 0 ? 0 : v >= 255 ? 255 : (int)lrintf(v);
            }

            R.px[i] = 0xFF000000u | ((uint32_t)c[0] << 16) | ((uint32_t)c[1] << 8) | (uint32_t)c[2];
        }

        /* paste it back over the face's square, faded in over its outer
         * tenth (facexlib erodes and blurs by about 1/20 of the face) */
        double cx[4] = {0, 511, 0, 511}, cy[4] = {0, 0, 511, 511};
        double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;

        for (int k = 0; k < 4; k++) {
            double qx = cx[k] - tx, qy = cy[k] - ty;
            double px = (a * qx + b * qy) / d + mx, py = (-b * qx + a * qy) / d + my;
            x0 = std::min(x0, px);
            x1 = std::max(x1, px);
            y0 = std::min(y0, py);
            y1 = std::max(y1, py);
        }

        int X0 = std::max(0, (int)std::floor(x0)), X1 = std::min(img->w - 1, (int)std::ceil(x1));
        int Y0 = std::max(0, (int)std::floor(y0)), Y1 = std::min(img->h - 1, (int)std::ceil(y1));
        const double fade = 512 / 10.0, edge = 6;

        for (int y = Y0; y <= Y1; y++) {
            for (int x = X0; x <= X1; x++) {
                double px = x - mx, py = y - my;
                double qx = a * px - b * py + tx, qy = b * px + a * py + ty;
                double m = std::min(std::min(qx, qy), std::min(511 - qx, 511 - qy)) - edge;

                if (m <= 0) {
                    continue;
                }

                double al = m >= fade ? 1.0 : m / fade;
                al = al * al * (3 - 2 * al);
                double c[3];
                bilinear(&R, qx, qy, gray, c);
                uint32_t& p = img->px[(size_t)y * img->w + x];
                double o3[3] = {(double)((p >> 16) & 255), (double)((p >> 8) & 255), (double)(p & 255)};
                int v[3];

                for (int k = 0; k < 3; k++) {
                    double t = o3[k] + (c[k] - o3[k]) * al;
                    v[k] = t <= 0 ? 0 : t >= 255 ? 255 : (int)lrint(t);
                }

                p = (p & 0xFF000000u) | ((uint32_t)v[0] << 16) | ((uint32_t)v[1] << 8) | (uint32_t)v[2];
            }
        }

        pz_free(&R);
        done++;
    }

    if (nfaces) {
        *nfaces = done;
    }

    return 0;
}

/* ---------------- depth ---------------- */

extern "C" int pz_ai_depth(pz_ai* h, const pz_image* img, int ow, int oh, pz_image* out) {
    g_err.clear();

    if (!h || !img || !img->px || img->w < 2 || img->h < 2 || ow < 1 || oh < 1) {
        return fail("no image");
    }

    /* Depth Anything V2 Small, exported at 518 x 518 (37 x 37 patches of 14):
     * the photo squashed to it, ImageNet mean and deviation */
    const int S = 518;

    if (shape_input(h, {1, 3, S, S}) != 0) {
        return -1;
    }

    pz_image r = {0, 0, NULL};

    if (pz_resize(img, S, S, &r) != 0) {
        return fail("out of memory");
    }

    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stdv[3] = {0.229f, 0.224f, 0.225f};
    float* t = h->hin->host<float>();

    for (int i = 0; i < S * S; i++) {
        uint32_t p = r.px[i];
        float c[3] = {((p >> 16) & 255) / 255.f, ((p >> 8) & 255) / 255.f, (p & 255) / 255.f};

        for (int k = 0; k < 3; k++) {
            t[(size_t)k * S * S + i] = (c[k] - mean[k]) / stdv[k];
        }
    }

    if (forward(h) != 0) {
        pz_free(&r);
        return -1;
    }

    std::vector<int> os = h->out->shape();
    size_t n = 1;

    for (int d : os) {
        n *= d;
    }

    if (n != (size_t)S * S) {
        pz_free(&r);
        return fail("unexpected depth output shape");
    }

    /* relative inverse depth (larger = nearer), stretched to 0..255 between
     * its 0.5th and 99.5th percentiles */
    const float* o = h->hout->host<float>();
    std::vector<float> v(o, o + n);
    std::nth_element(v.begin(), v.begin() + n / 200, v.end());
    float lo = v[n / 200];
    std::nth_element(v.begin(), v.begin() + n - 1 - n / 200, v.end());
    float hi = v[n - 1 - n / 200];
    float sc = hi > lo ? 255.f / (hi - lo) : 0.f;

    for (size_t i = 0; i < n; i++) {
        int g = (int)lrintf(std::min(255.f, std::max(0.f, (o[i] - lo) * sc)));
        r.px[i] = 0xFF000000u | ((uint32_t)g << 16) | ((uint32_t)g << 8) | (uint32_t)g;
    }

    int rc = pz_resize(&r, ow, oh, out);
    pz_free(&r);
    return rc == 0 ? 0 : fail("out of memory");
}

/* ---------------- SAM and LaMa ---------------- */

/* fill a named input from floats (resizing it to shp first) */
static int set_input(pz_ai* h, const char* name, const std::vector<int>& shp, const float* data,
                     bool resize) {
    MNN::Tensor* t = h->net->getSessionInput(h->sess, name);

    if (!t) {
        return fail(std::string("the model has no input ") + name);
    }

    if (resize) {
        h->net->resizeTensor(t, shp);
    }

    (void)data;
    return 0;
}

static int copy_input(pz_ai* h, const char* name, const std::vector<int>& shp, const float* data) {
    MNN::Tensor* t = h->net->getSessionInput(h->sess, name);

    if (!t) {
        return fail(std::string("the model has no input ") + name);
    }

    std::unique_ptr<MNN::Tensor> host(MNN::Tensor::create<float>(shp, nullptr, MNN::Tensor::CAFFE));
    size_t n = 1;

    for (int d : shp) {
        n *= d;
    }

    memcpy(host->host<float>(), data, n * sizeof(float));
    return t->copyFromHostTensor(host.get()) ? 0 : fail("cannot upload an input");
}

static int run_resized(pz_ai* h) {
    h->net->resizeSession(h->sess);
    int status = 0;
    h->net->getSessionInfo(h->sess, MNN::Interpreter::RESIZE_STATUS, &status);
    return status == 0 ? 0 : fail("cannot allocate the model's buffers");
}

extern "C" int pz_ai_sam_encode(pz_ai* h, const pz_image* img, float* emb) {
    g_err.clear();

    if (!h || !img || !img->px) {
        return fail("no image");
    }

    double f = 1024.0 / std::max(img->w, img->h);
    int w = std::max(1, (int)lrint(img->w * f)), hh = std::max(1, (int)lrint(img->h * f));
    pz_image r = {0, 0, NULL};

    if (pz_resize(img, w, hh, &r) != 0) {
        return fail("out of memory");
    }

    /* always 1024 x 1024: the model normalises, then pads with zeros, so
       padding here with SAM's mean colour is the same -- and keeps MNN's
       shape-dependent padding out of it */
    const int S = 1024;
    std::vector<int> shp = {S, S, 3};

    if (h->in_shape != shp) {
        set_input(h, nullptr, shp, nullptr, true);

        if (run_resized(h) != 0) {
            pz_free(&r);
            return -1;
        }

        h->in_shape = shp;
    }

    std::vector<float> buf((size_t)S * S * 3);

    for (size_t i = 0; i < (size_t)S * S; i++) {
        buf[i * 3] = 123.675f;
        buf[i * 3 + 1] = 116.28f;
        buf[i * 3 + 2] = 103.53f;
    }

    for (int y = 0; y < hh; y++) {
        for (int x = 0; x < w; x++) { /* HWC RGB 0..255 */
            uint32_t p = r.px[(size_t)y * w + x];
            float* q = &buf[((size_t)y * S + x) * 3];
            q[0] = (float)((p >> 16) & 255);
            q[1] = (float)((p >> 8) & 255);
            q[2] = (float)(p & 255);
        }
    }

    pz_free(&r);
    MNN::Tensor* in = h->net->getSessionInput(h->sess, nullptr);
    /* a plain H x W x 3 buffer: the host tensor takes the input's own
       layout, so nothing gets reordered on the way in */
    std::unique_ptr<MNN::Tensor> host(new MNN::Tensor(in, in->getDimensionType()));
    memcpy(host->host<float>(), buf.data(), buf.size() * sizeof(float));

    if (!in->copyFromHostTensor(host.get()) || h->net->runSession(h->sess) != MNN::NO_ERROR) {
        return fail("MNN runSession failed");
    }

    MNN::Tensor* out = h->net->getSessionOutput(h->sess, nullptr);
    std::unique_ptr<MNN::Tensor> ho(new MNN::Tensor(out, MNN::Tensor::CAFFE));
    out->copyToHostTensor(ho.get());

    if (ho->elementSize() != PZ_SAM_EMB) {
        return fail("unexpected SAM embedding size");
    }

    memcpy(emb, ho->host<float>(), PZ_SAM_EMB * sizeof(float));

    if (getenv("PZ_AI_DEBUG")) {
        double m = 0, q = 0;

        for (int i = 0; i < PZ_SAM_EMB; i++) {
            m += emb[i];
            q += (double)emb[i] * emb[i];
        }

        m /= PZ_SAM_EMB;
        fprintf(stderr, "[sam] input %dx%d, emb mean %g std %g\n", w, hh, m, std::sqrt(q / PZ_SAM_EMB - m * m));
    }

    if (h->cache_dirty) {
        h->net->updateCacheFile(h->sess);
        h->cache_dirty = false;
    }

    return 0;
}

extern "C" int pz_ai_sam_mask(pz_ai* h, const float* emb, int w, int hgt, const float* pts,
                              const int* labels, int n, unsigned char* mask) {
    using namespace MNN::Express;
    g_err.clear();

    if (!h || h->dec_base.empty() || !emb || n <= 0 || w <= 0 || hgt <= 0) {
        return fail("nothing to select");
    }

    /* SAM's points live in the 1024 px frame; a padding point (-1) goes
     * last when there is no box */
    const double f = 1024.0 / std::max(w, hgt);
    /* the clicks (up to 5), then SAM's one padding point (label -1) */
    n = std::min(n, 5);
    const int NP = n + 1;

    if (!h->mod[NP]) {
        h->mod[NP].reset(MNN::Express::Module::load({"image_embeddings", "point_coords", "point_labels",
                         "mask_input", "has_mask_input", "orig_im_size"}, {"low_res_masks"},
                         (h->dec_base + std::to_string(NP) + ".mnn").c_str()));

        if (!h->mod[NP]) {
            return fail("cannot load the SAM decoder for " + std::to_string(n) + " points");
        }
    }

    VARP E = _Input({1, 256, 64, 64}, NCHW), P = _Input({1, NP, 2}, NCHW), L = _Input({1, NP}, NCHW);
    VARP MI = _Input({1, 1, 256, 256}, NCHW), HM = _Input({1}, NCHW), OS = _Input({2}, NCHW);
    memcpy(E->writeMap<float>(), emb, PZ_SAM_EMB * sizeof(float));
    float* pc = P->writeMap<float>(), *pl = L->writeMap<float>();

    for (int i = 0; i < n; i++) {
        pc[i * 2] = (float)((pts[i * 2] + 0.5) * f);
        pc[i * 2 + 1] = (float)((pts[i * 2 + 1] + 0.5) * f);
        pl[i] = (float)labels[i];
    }

    for (int i = n; i < NP; i++) {
        pc[i * 2] = 0;
        pc[i * 2 + 1] = 0;
        pl[i] = -1;
    }

    memset(MI->writeMap<float>(), 0, 256 * 256 * sizeof(float));
    HM->writeMap<float>()[0] = 0;
    OS->writeMap<float>()[0] = (float)hgt;
    OS->writeMap<float>()[1] = (float)w;
    std::vector<VARP> outs = h->mod[NP]->onForward({E, P, L, MI, HM, OS});

    if (outs.empty()) {
        return fail("the SAM decoder failed");
    }

    /* the low-res logits (256 px over the padded 1024 frame), upsampled
     * here to w x hgt */
    VARP lo = _Convert(outs[0], NCHW);
    const float* Lg = lo->readMap<float>();

    if (!Lg || lo->getInfo()->size < 256 * 256) {
        return fail("unexpected SAM decoder output");
    }

    if (getenv("PZ_AI_DEBUG")) {
        auto info = lo->getInfo();
        float mn = 1e9f, mx = -1e9f;
        int pos = 0;

        for (int i = 0; i < 256 * 256; i++) {
            mn = std::min(mn, Lg[i]);
            mx = std::max(mx, Lg[i]);
            pos += Lg[i] > 0;
        }

        fprintf(stderr, "[sam] low-res dims %d x %d x %d x %d, range %g..%g, %.1f%% > 0\n",
                info->dim.size() > 0 ? info->dim[0] : -1, info->dim.size() > 1 ? info->dim[1] : -1,
                info->dim.size() > 2 ? info->dim[2] : -1, info->dim.size() > 3 ? info->dim[3] : -1, mn, mx,
                pos * 100.0 / 65536);
    }

    for (int y = 0; y < hgt; y++) {
        for (int x = 0; x < w; x++) {
            double sx = (x + 0.5) * f / 4.0 - 0.5, sy = (y + 0.5) * f / 4.0 - 0.5;
            int x0 = std::max(0, std::min(255, (int)std::floor(sx))), y0 = std::max(0, std::min(255, (int)std::floor(sy)));
            int x1 = std::min(255, x0 + 1), y1 = std::min(255, y0 + 1);
            double fx = std::max(0.0, std::min(1.0, sx - x0)), fy = std::max(0.0, std::min(1.0, sy - y0));
            double v = (Lg[y0 * 256 + x0] * (1 - fx) + Lg[y0 * 256 + x1] * fx) * (1 - fy) +
                       (Lg[y1 * 256 + x0] * (1 - fx) + Lg[y1 * 256 + x1] * fx) * fy;
            mask[(size_t)y * w + x] = v > 0 ? 255 : 0;
        }
    }

    return 0;
}

extern "C" int pz_ai_inpaint(pz_ai* h, pz_image* img, const unsigned char* mask) {
    g_err.clear();

    if (!h || !img || !img->px || !mask) {
        return fail("nothing to remove");
    }

    const int W = img->w, H = img->h;
    int x0 = W, y0 = H, x1 = -1, y1 = -1;

    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            if (mask[(size_t)y * W + x]) {
                x0 = std::min(x0, x);
                x1 = std::max(x1, x);
                y0 = std::min(y0, y);
                y1 = std::max(y1, y);
            }
        }
    }

    if (x1 < 0) {
        return 0; /* empty mask */
    }

    /* a square of context around the mask, about twice its size */
    int side = std::max(x1 - x0 + 1, y1 - y0 + 1);
    side = std::min(std::max(W, H), std::max(64, side * 2));
    int cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    int bx = std::max(0, std::min(W - std::min(side, W), cx - side / 2));
    int by = std::max(0, std::min(H - std::min(side, H), cy - side / 2));
    int bw = std::min(side, W), bh = std::min(side, H);
    const int S = 512;
    /* the crop and its mask (grown a little: SAM's edges are tight) */
    pz_image crop = {0, 0, NULL}, cs = {0, 0, NULL};

    if (pz_alloc(&crop, bw, bh) != 0) {
        return fail("out of memory");
    }

    for (int y = 0; y < bh; y++) {
        memcpy(crop.px + (size_t)y * bw, img->px + (size_t)(by + y) * W + bx, (size_t)bw * 4);
    }

    if (pz_resize(&crop, S, S, &cs) != 0) {
        pz_free(&crop);
        return fail("out of memory");
    }

    pz_free(&crop);
    std::vector<float> im(3 * S * S), mk(S * S);
    const int grow = std::max(2, S / 64);
    std::vector<unsigned char> m512(S * S, 0);

    for (int y = 0; y < S; y++) {
        for (int x = 0; x < S; x++) {
            int sx = bx + (int)((x + 0.5) * bw / S), sy = by + (int)((y + 0.5) * bh / S);
            m512[y * S + x] = mask[(size_t)std::min(H - 1, sy) * W + std::min(W - 1, sx)] ? 1 : 0;
        }
    }

    for (int y = 0; y < S; y++) {
        for (int x = 0; x < S; x++) {
            bool on = false;

            for (int dy = -grow; dy <= grow && !on; dy++) {
                for (int dx = -grow; dx <= grow && !on; dx++) {
                    int yy = y + dy, xx = x + dx;
                    on = yy >= 0 && xx >= 0 && yy < S && xx < S && m512[yy * S + xx];
                }
            }

            mk[y * S + x] = on ? 1.f : 0.f;
            uint32_t p = cs.px[y * S + x];
            im[y * S + x] = ((p >> 16) & 255) / 255.f;
            im[S * S + y * S + x] = ((p >> 8) & 255) / 255.f;
            im[2 * S * S + y * S + x] = (p & 255) / 255.f;
        }
    }

    pz_free(&cs);

    if (h->in_shape.empty()) {
        set_input(h, "image", {1, 3, S, S}, nullptr, true);
        set_input(h, "mask", {1, 1, S, S}, nullptr, true);

        if (run_resized(h) != 0) {
            return -1;
        }

        h->in_shape = {1, 3, S, S};
    }

    if (copy_input(h, "image", {1, 3, S, S}, im.data()) || copy_input(h, "mask", {1, 1, S, S}, mk.data())) {
        return -1;
    }

    if (h->net->runSession(h->sess) != MNN::NO_ERROR) {
        return fail("MNN runSession failed");
    }

    MNN::Tensor* out = h->net->getSessionOutput(h->sess, nullptr);
    std::unique_ptr<MNN::Tensor> ho(new MNN::Tensor(out, MNN::Tensor::CAFFE));
    out->copyToHostTensor(ho.get());

    if (h->cache_dirty) {
        h->net->updateCacheFile(h->sess);
        h->cache_dirty = false;
    }

    const float* o = ho->host<float>();
    /* LaMa's 512 px result back at the crop's size, then blended in where
     * the (grown) mask is, with a soft edge */
    pz_image res = {0, 0, NULL}, rb = {0, 0, NULL};
    pz_alloc(&res, S, S);

    for (int i = 0; i < S * S; i++) {
        int r = (int)std::min(255.f, std::max(0.f, o[i])), g = (int)std::min(255.f, std::max(0.f, o[S * S + i])),
            b = (int)std::min(255.f, std::max(0.f, o[2 * S * S + i]));
        res.px[i] = 0xFF000000u | ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
    }

    if (pz_resize(&res, bw, bh, &rb) != 0) {
        pz_free(&res);
        return fail("out of memory");
    }

    pz_free(&res);
    const int feather = std::max(2, grow * bw / S);

    for (int y = 0; y < bh; y++) {
        for (int x = 0; x < bw; x++) {
            /* the grown 512 px mask, sampled at this pixel, softened */
            double a = 0;
            int nn = 0;

            for (int dy = -feather; dy <= feather; dy += std::max(1, feather / 2)) {
                for (int dx = -feather; dx <= feather; dx += std::max(1, feather / 2)) {
                    int mx = (int)((x + dx + 0.5) * S / bw), my = (int)((y + dy + 0.5) * S / bh);

                    if (mx >= 0 && my >= 0 && mx < S && my < S) {
                        a += mk[my * S + mx];
                    }

                    nn++;
                }
            }

            a /= std::max(1, nn);

            if (a <= 0) {
                continue;
            }

            uint32_t& d = img->px[(size_t)(by + y) * W + bx + x];
            uint32_t s2 = rb.px[(size_t)y * bw + x];
            uint32_t v = d & 0xFF000000u;

            for (int c = 0; c < 24; c += 8) {
                double q = ((d >> c) & 255) * (1 - a) + ((s2 >> c) & 255) * a;
                v |= (uint32_t)lrint(q) << c;
            }

            d = v;
        }
    }

    pz_free(&rb);
    return 0;
}

/* ---- scene captions: SmolVLM-256M through MNN-LLM ---- */

/* the caption prompt; SmolVLM answers in one or two plain sentences */
#define PZ_CAPTION_PROMPT "Describe this photo in one sentence."
/* the vision tower's input edge: one global 512 x 512 view (no tiling) */
#define PZ_CAPTION_EDGE 512

/* the longest caption, in tokens (SmolVLM's are 10-30) */
#define CAPTION_TOKENS 48

/* SmolVLM's captions open with "In this image we can see ..." and the
   like: drop that, so the caption reads as a description (and a search
   for "image" does not match every photo); one line; a caption cut off by
   CAPTION_TOKENS ends at its last full sentence */
static std::string tidy_caption(std::string s, bool cut_off) {
    static const char* lead[] = {
        "in this image, we can see ", "in this image we can see ", "in this picture we can see ",
        "in this image i can see ", "in this picture i can see ", "in the image we can see ",
        "in this image, there is ", "in this image, there are ", "in this image there is ",
        "in this image there are ", "in this picture there is ", "in this picture there are ",
        "in this image we can see that ", "this picture shows ", "this image shows ",
        "this is an image of ", "this is a picture of ", "the image shows ", "this is a photo of ",
        "in this image, ", "in this picture, ", "in this image ", "in this picture ",
    };

    for (auto& c : s) {
        if (c == '\n' || c == '\r' || c == '\t') {
            c = ' ';
        }
    }

    size_t a = s.find_first_not_of(' '), b = s.find_last_not_of(' ');
    s = a == std::string::npos ? std::string() : s.substr(a, b - a + 1);

    std::string low = s;

    for (auto& c : low) {
        c = (char)tolower((unsigned char)c);
    }

    for (const char* l : lead) {
        size_t n = strlen(l);

        if (low.compare(0, n, l) == 0 && s.size() > n + 2) {
            s = s.substr(n);
            break;
        }
    }

    if (!s.empty() && s[0] >= 'a' && s[0] <= 'z') {
        s[0] = (char)(s[0] - 'a' + 'A');
    }

    if (cut_off) {
        size_t dot = s.rfind(". ");

        if (dot != std::string::npos) {
            s.resize(dot + 1);
        } else if (s.empty() || s.back() != '.') {
            size_t sp = s.rfind(' ');

            if (sp != std::string::npos) {
                s.resize(sp);
            }

            while (!s.empty() && (s.back() == ',' || s.back() == ' ')) {
                s.pop_back();
            }

            s += "...";
        }
    }

    return s;
}

extern "C" int pz_ai_caption_open(const char* dir, int device, pz_ai** out) {
    quiet_init();
    *out = nullptr;
#ifndef PZ_HAVE_LLM
    (void)dir;
    (void)device;
    return fail("this MNN was built without MNN-LLM (tools/fetch_mnn.sh MNN_LLM=1)");
#else
    std::string cfg = std::string(dir) + "/config.json";
    struct stat st;

    if (stat(cfg.c_str(), &st) != 0) {
        return fail("no captioner at " + cfg);
    }

    const bool gpu = device == PZ_AI_OPENCL;
    const char* be = gpu ? "opencl" : "cpu";
    const int nt = gpu ? 68 : 8; /* OpenCL: 64 = buffer memory, 4 = fast tuning */

    /* MNN-LLM reads the vision tower's backend ("mllm") only from the
       config file, so write a config for this backend that points back at
       the model (base_dir); it also keeps the OpenCL tuning cache. Greedy
       decoding: the same photo always gets the same caption. */
    std::string tmp = (g_cache_dir.empty() ? std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp")
                       : g_cache_dir) + "/smolvlm-" + be;
    mkdirs(tmp);
    std::string mine = tmp + "/config.json";
    {
        std::ofstream f(mine);
        f << "{\"base_dir\":\"" << dir << "/\",\"llm_model\":\"llm.mnn\",\"llm_weight\":\"llm.mnn.weight\","
          << "\"tokenizer_file\":\"tokenizer.mtok\",\"backend_type\":\"" << be << "\",\"thread_num\":" << nt << ","
          << "\"precision\":\"low\",\"memory\":\"low\",\"sampler_type\":\"greedy\",\"max_new_tokens\":" << CAPTION_TOKENS << ","
          << "\"tmp_path\":\"" << tmp << "\","
          << "\"mllm\":{\"backend_type\":\"" << be << "\",\"thread_num\":" << nt << ","
          << "\"precision\":\"" << (gpu ? "low" : "normal") << "\",\"memory\":\"low\"}}\n";

        if (!f) {
            mine = cfg; /* cannot write: the model's own (CPU) config */
        }
    }

    std::unique_ptr<pz_ai> h(new pz_ai);
    h->generic = true;
    h->llm = MNN::Transformer::Llm::createLLM(mine);

    if (!h->llm) {
        return fail("cannot read " + mine);
    }

    if (!h->llm->load()) {
        return fail("cannot load the captioner in " + std::string(dir));
    }

    h->backend = gpu ? "opencl" : "cpu";
    *out = h.release();
    return 0;
#endif
}

extern "C" int pz_ai_caption(pz_ai* h, const pz_image* img, char* text, int max) {
    if (max > 0) {
        text[0] = 0;
    }
#ifndef PZ_HAVE_LLM
    (void)h;
    (void)img;
    return fail("built without MNN-LLM");
#else
    using namespace MNN::Express;

    if (!h || !h->llm) {
        return fail("not a captioner");
    }

    if (!img || !img->px || img->w <= 0 || img->h <= 0) {
        return fail("empty image");
    }

    /* shrink to about the vision tower's size here (cheap, and MNN's own
       resize to 512 x 512 then only interpolates); BGRA -> BGR bytes */
    const int E = PZ_CAPTION_EDGE;
    pz_image small = {0, 0, nullptr};
    const pz_image* src = img;

    if (img->w > 2 * E || img->h > 2 * E) {
        double f = (double)E / std::min(img->w, img->h);

        if (pz_resize(img, std::max(1, (int)lrint(img->w * f)), std::max(1, (int)lrint(img->h * f)), &small) == 0) {
            src = &small;
        }
    }

    VARP v = _Input({src->h, src->w, 3}, NHWC, halide_type_of<uint8_t>());
    uint8_t* d = v->writeMap<uint8_t>();
    const size_t n = (size_t)src->w * src->h;

    for (size_t i = 0; i < n; i++) {
        uint32_t p = src->px[i];
        d[3 * i] = p & 255;
        d[3 * i + 1] = (p >> 8) & 255;
        d[3 * i + 2] = (p >> 16) & 255;
    }

    pz_free(&small);

    MNN::Transformer::MultimodalPrompt mp;
    mp.prompt_template = "<img>photo</img>" PZ_CAPTION_PROMPT;
    mp.images["photo"] = {v, E, E};

    std::ostringstream os;
    h->llm->reset(); /* every photo on its own, no chat history */
    h->llm->response(mp, &os, "");

    auto ctx = h->llm->getContext();

    if (!ctx || ctx->status == MNN::Transformer::LlmStatus::INTERNAL_ERROR) {
        return fail("the captioner failed");
    }

    if (getenv("PZ_AI_TIMING")) {
        fprintf(stderr, "caption: vision %.0f ms, prefill %d tok %.0f ms, decode %d tok %.0f ms\n",
                ctx->vision_us / 1e3, ctx->prompt_len, ctx->prefill_us / 1e3, ctx->gen_seq_len,
                ctx->decode_us / 1e3);
    }

    std::string s = tidy_caption(os.str(), ctx->gen_seq_len >= CAPTION_TOKENS);

    /* cut at a word boundary when it does not fit */
    if ((int)s.size() >= max) {
        size_t cut = s.rfind(' ', max > 1 ? max - 1 : 0);
        s.resize(cut != std::string::npos && cut > 0 ? cut : std::max(0, max - 1));
    }

    if (max > 0) {
        memcpy(text, s.c_str(), s.size() + 1);
    }

    return 0;
#endif
}

/* ---------------- 3-D from photos (AnySplat) ---------------- */

/* the free memory of the GPU MNN uses, in MB, from NVIDIA's NVML (loaded at
 * run time); -1 when it cannot tell (no NVML: another vendor) */
static long gpu_free_mb(void) {
    typedef int (*init_t)(void);
    typedef int (*handle_t)(unsigned, void**);
    typedef int (*mem_t)(void*, unsigned long long*);
    static void* lib = nullptr;
    static bool tried = false;
    static init_t init = nullptr;
    static handle_t handle = nullptr;
    static mem_t mem = nullptr;

    if (!tried) {
        tried = true;
        lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);

        if (lib) {
            init = (init_t)dlsym(lib, "nvmlInit_v2");
            handle = (handle_t)dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
            mem = (mem_t)dlsym(lib, "nvmlDeviceGetMemoryInfo");

            if (!init || !handle || !mem || init() != 0) {
                mem = nullptr;
            }
        }
    }

    if (!mem) {
        return -1;
    }

    /* PZ_AI_GPU picks the OpenCL device ("d" or "platform:d"); NVIDIA lists
       its GPUs in the same order to both */
    const char* g = getenv("PZ_AI_GPU");
    const char* c = g ? strchr(g, ':') : nullptr;
    unsigned idx = g && *g ? (unsigned)atoi(c ? c + 1 : g) : 0;
    /* NVML numbers every GPU, OpenCL only those CUDA_VISIBLE_DEVICES leaves:
       the idx-th entry of a list of indices (not of UUIDs) is NVML's */
    const char* vis = getenv("CUDA_VISIBLE_DEVICES");

    if (vis && *vis >= '0' && *vis <= '9') {
        const char* q = vis;

        for (unsigned k = 0; k < idx && q; k++) {
            q = strchr(q, ',');
            q = q ? q + 1 : nullptr;
        }

        if (!q || *q < '0' || *q > '9') {
            return -1;
        }

        idx = (unsigned)atoi(q);
    }

    void* h = nullptr;
    unsigned long long m[3] = {0, 0, 0}; /* total, free, used */

    if (handle(idx, &h) != 0 || mem(h, m) != 0) {
        return -1;
    }

    return (long)(m[1] >> 20);
}

/* the GPU has mb free (or cannot say) */
static bool gpu_has_mb(long mb) {
    long f = gpu_free_mb();
    return f < 0 || f >= mb;
}

static bool all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; i += 7) {
        if (!std::isfinite(v[i])) {
            return false;
        }
    }

    return true;
}

/* the backbone (all views at once): pose [V, 9] and the four layers' tokens
 * [V, 4, P, 2048] */
static int splat_backbone(pz_ai* h, const std::vector<float>& rgb, int V, int S, std::vector<float>& pose,
                          std::vector<float>& tok) {
    MNN::Tensor* in = h->net->getSessionInput(h->sess, "images");

    if (!in) {
        return fail("not AnySplat's backbone");
    }

    h->net->resizeTensor(in, {V, 3, S, S});
    h->net->resizeSession(h->sess);
    int status = 0;
    h->net->getSessionInfo(h->sess, MNN::Interpreter::RESIZE_STATUS, &status);

    if (status != 0) {
        return fail("cannot allocate the 3-D model's buffers");
    }

    /* the input every run: MNN may use its buffer as scratch */
    std::unique_ptr<MNN::Tensor> hin(new MNN::Tensor(in, MNN::Tensor::CAFFE));
    memcpy(hin->host<float>(), rgb.data(), rgb.size() * sizeof(float));
    in->copyFromHostTensor(hin.get());

    if (h->net->runSession(h->sess) != MNN::NO_ERROR) {
        return fail("MNN runSession failed");
    }

    if (h->cache_dirty) {
        h->net->updateCacheFile(h->sess);
        h->cache_dirty = false;
    }

    MNN::Tensor* po = h->net->getSessionOutput(h->sess, "pose");
    MNN::Tensor* to = h->net->getSessionOutput(h->sess, "tokens");

    if (!po || !to) {
        return fail("not AnySplat's backbone");
    }

    MNN::Tensor hp(po, MNN::Tensor::CAFFE), ht(to, MNN::Tensor::CAFFE);
    po->copyToHostTensor(&hp);
    to->copyToHostTensor(&ht);
    pose.assign(hp.host<float>(), hp.host<float>() + hp.elementSize());
    tok.assign(ht.host<float>(), ht.host<float>() + ht.elementSize());

    if (pose.size() != (size_t)V * 9 || !all_finite(pose.data(), pose.size()) ||
            !all_finite(tok.data(), tok.size())) {
        return fail("the 3-D model's output is not finite");
    }

    return 0;
}

/* the heads, one view at a time: depth, its confidence, the Gaussians.
 * 0, 1 when cancelled, -1 */
static int splat_heads(const char* heads, int device, const std::vector<float>& rgb, const std::vector<float>& tok,
                       int n, size_t P, std::vector<float>& depth, std::vector<float>& conf, std::vector<float>& gs,
                       pz_ai_progress cb, void* user, std::string& be) {
    {
        pz_ai* h = nullptr;

        if (pz_ai_open(heads, device, -1, 0, &h) != 0) {
            return -1;
        }

        be = pz_ai_backend(h);

        MNN::Tensor* ii = h->net->getSessionInput(h->sess, "image");
        MNN::Tensor* ti = h->net->getSessionInput(h->sess, "tokens");

        if (!ii || !ti) {
            pz_ai_close(h);
            return fail("not AnySplat's heads");
        }

        std::unique_ptr<MNN::Tensor> hi(new MNN::Tensor(ii, MNN::Tensor::CAFFE));
        std::unique_ptr<MNN::Tensor> ht(new MNN::Tensor(ti, MNN::Tensor::CAFFE));
        size_t per = (size_t)ht->elementSize();

        if (per * n != tok.size() || (size_t)hi->elementSize() != 3 * P) {
            pz_ai_close(h);
            return fail("AnySplat's backbone and heads do not match");
        }

        for (int v = 0; v < n; v++) {
            memcpy(hi->host<float>(), rgb.data() + (size_t)v * 3 * P, 3 * P * sizeof(float));
            memcpy(ht->host<float>(), tok.data() + (size_t)v * per, per * sizeof(float));
            ii->copyFromHostTensor(hi.get());
            ti->copyFromHostTensor(ht.get());

            if (h->net->runSession(h->sess) != MNN::NO_ERROR) {
                pz_ai_close(h);
                return fail("MNN runSession failed");
            }

            if (h->cache_dirty) {
                h->net->updateCacheFile(h->sess);
                h->cache_dirty = false;
            }

            struct {
                const char* name;
                float* dst;
                size_t n;
            } outs[3] = {{"depth", depth.data() + (size_t)v * P, P}, {"depth_conf", conf.data() + (size_t)v * P, P},
                {"gs", gs.data() + (size_t)v * PZ_SPLAT_FEAT * P, PZ_SPLAT_FEAT * P}
            };

            for (auto& o : outs) {
                MNN::Tensor* t = h->net->getSessionOutput(h->sess, o.name);

                if (!t) {
                    pz_ai_close(h);
                    return fail("not AnySplat's heads");
                }

                MNN::Tensor ho(t, MNN::Tensor::CAFFE);
                t->copyToHostTensor(&ho);

                if ((size_t)ho.elementSize() != o.n) {
                    pz_ai_close(h);
                    return fail("unexpected 3-D output shape");
                }

                memcpy(o.dst, ho.host<float>(), o.n * sizeof(float));
            }

            set_stage("AnySplat: depth, photo %d of %d", v + 1, n);

            if (cb && cb(user, v + 1, n)) {
                pz_ai_close(h);
                return 1;
            }
        }

        pz_ai_close(h);
    }

    return 0;
}

/* the depth maps look like depth: finite, and mostly positive (a GPU out of
 * memory runs on and leaves garbage) */
static bool depth_sane(const std::vector<float>& depth, const std::vector<float>& conf) {
    size_t good = 0;

    for (size_t i = 0; i < depth.size(); i += 3) {
        if (!std::isfinite(depth[i]) || !std::isfinite(conf[i])) {
            return false;
        }

        good += depth[i] > 0;
    }

    return good * 3 > depth.size() * 9 / 10;
}

static double splat_now() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* TRELLIS's own surface for the object (pz_ai_splat_make, trellis_surface): m's
 * triangles in the object's cube above its base go; SurfaceNets of TRELLIS's
 * 257^3 field (fine, fine_ok: pz_ai_trellis_coarse's, in fr's cube) takes their
 * place, coloured from the views. 0 or -1 (m unchanged) */
static int trellis_object_surface(pz_mesh* m, const pz_frame& fr, const float* fine, const unsigned char* fine_ok, int V,
                                  int S, const float* pose, const float* depth, const float* images) {
    const int R = 256, NV = R + 1;
    const size_t N = (size_t)NV * NV * NV;
    auto at = [&](int x, int y, int z) { return ((size_t)x * NV + y) * NV + z; };   /* TRELLIS: x slowest */
    /* the vertices it does not know: outside where joined to the cube's border through
       unknown ones, else inside (the object's core) */
    std::vector<unsigned char> out(N, 0);
    std::vector<size_t> q;
    q.reserve(1 << 20);

    for (int a = 0; a < NV; a++) {
        for (int b = 0; b < NV; b++) {
            const size_t c[6] = {at(0, a, b), at(R, a, b), at(a, 0, b), at(a, R, b), at(a, b, 0), at(a, b, R)};

            for (size_t e : c) {
                if (!out[e] && (!fine_ok[e] || fine[e] > 0)) {
                    out[e] = 1;
                    q.push_back(e);
                }
            }
        }
    }

    for (size_t h = 0; h < q.size(); h++) {
        const size_t e = q[h];
        const int x = (int)(e / ((size_t)NV * NV)), y = (int)(e / NV % NV), z = (int)(e % NV);
        const int d[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

        for (const auto& o : d) {
            const int a = x + o[0], b = y + o[1], c = z + o[2];

            if (a < 0 || b < 0 || c < 0 || a > R || b > R || c > R) {
                continue;
            }

            const size_t g = at(a, b, c);

            if (!out[g] && !fine_ok[g]) {
                out[g] = 1;
                q.push_back(g);
            }
        }
    }

    std::vector<size_t>().swap(q);
    /* pz_surfnet's field: x fastest, inside high, the surface at 0.5, a cell of
       distance (1/256 of the cube) from 0.5 to 0 or 1 */
    std::vector<float> fld(N);
    int zmin = NV;

    for (int x = 0; x < NV; x++) {
        for (int y = 0; y < NV; y++) {
            for (int z = 0; z < NV; z++) {
                const size_t e = at(x, y, z);
                const float v = fine_ok[e] ? 0.5f - fine[e] * (R * 0.5f) : out[e] ? 0.0f : 1.0f;

                fld[((size_t)z * NV + y) * NV + x] = v < 0 ? 0 : v > 1 ? 1 : v;

                if (v >= 0.5f && z < zmin) {
                    zmin = z;
                }
            }
        }
    }

    std::vector<unsigned char>().swap(out);

    if (zmin >= NV) {
        return fail("TRELLIS's field has no inside");
    }

    /* the photos' small pieces out first, against the largest WITH the object: cut out
       below, the table alone would let pieces through that the photos' mesh drops */
    if (pz_mesh_clean(m, 0.02f, 0) != 0) {
        return fail("out of memory");
    }

    pz_mesh o;

    /* 80 Taubin sweeps: as smooth as TRELLIS's FlexiCubes (run1's sde0.7), each vertex
       within half a cell (0.5 / 256 of the cube) of where the field puts it */
    if (pz_surfnet(fld.data(), NV, NV, NV, 0.5f, 80, 0.4f, 0.5f, &o) != 0) {
        return fail("out of memory");
    }

    std::vector<float>().swap(fld);

    /* its vertices from the grid to the mesh: q = (g / R - 0.5) / scale, m = R^T (q + ctr) + c0 */
    for (int i = 0; i < o.nv; i++) {
        float g[3], mm[3];

        for (int d = 0; d < 3; d++) {
            g[d] = (o.v[3 * i + d] / R - 0.5f) / fr.scale + fr.ctr[d];
        }

        for (int d = 0; d < 3; d++) {
            mm[d] = fr.R[d] * g[0] + fr.R[3 + d] * g[1] + fr.R[6 + d] * g[2] + fr.c0[d];
        }

        memcpy(o.v + 3 * i, mm, sizeof(mm));
    }

    o.cell = m->cell;

    if (pz_mesh_color_views(&o, V, S, pose, depth, images, 4 * m->cell) != 0) {
        pz_mesh_free(&o);
        return fail("out of memory");
    }

    /* the photos' triangles of the object: centre in the cube, above the base (a cell
       up, so the table under it stays) */
    const float zcut = ((zmin + 1.0f) / R - 0.5f) / fr.scale;
    std::vector<int> keep;
    keep.reserve((size_t)m->nf);

    for (int i = 0; i < m->nf; i++) {
        float c[3] = {0, 0, 0}, qq[3];

        for (int k = 0; k < 3; k++) {
            for (int d = 0; d < 3; d++) {
                c[d] += m->v[3 * m->f[3 * i + k] + d] / 3;
            }
        }

        for (int d = 0; d < 3; d++) {
            qq[d] = fr.R[3 * d] * (c[0] - fr.c0[0]) + fr.R[3 * d + 1] * (c[1] - fr.c0[1]) + fr.R[3 * d + 2] * (c[2] - fr.c0[2]) -
                    fr.ctr[d];
        }

        const bool obj = fabsf(qq[0] * fr.scale) < 0.5f && fabsf(qq[1] * fr.scale) < 0.5f && fabsf(qq[2] * fr.scale) < 0.5f &&
                         qq[2] > zcut;

        if (!obj) {
            keep.push_back(i);
        }
    }

    /* the merged mesh: the photos' kept triangles (their vertices renumbered), then the object */
    std::vector<int> remap((size_t)m->nv, -1);
    int nv = 0;

    for (int i : keep) {
        for (int k = 0; k < 3; k++) {
            int& r = remap[m->f[3 * i + k]];

            if (r < 0) {
                r = nv++;
            }
        }
    }

    pz_mesh u;
    u.nv = nv + o.nv;
    u.nf = (int)keep.size() + o.nf;
    u.v = (float*)malloc(sizeof(float) * 3 * (size_t)u.nv + 1);
    u.rgb = (uint8_t*)malloc(3 * (size_t)u.nv + 1);
    u.f = (int32_t*)malloc(sizeof(int32_t) * 3 * (size_t)u.nf + 1);
    u.cell = m->cell;

    if (!u.v || !u.rgb || !u.f) {
        pz_mesh_free(&u);
        pz_mesh_free(&o);
        return fail("out of memory");
    }

    for (int i = 0; i < m->nv; i++) {
        if (remap[i] >= 0) {
            memcpy(u.v + 3 * (size_t)remap[i], m->v + 3 * (size_t)i, sizeof(float) * 3);
            memcpy(u.rgb + 3 * (size_t)remap[i], m->rgb + 3 * (size_t)i, 3);
        }
    }

    memcpy(u.v + 3 * (size_t)nv, o.v, sizeof(float) * 3 * (size_t)o.nv);
    memcpy(u.rgb + 3 * (size_t)nv, o.rgb, 3 * (size_t)o.nv);

    for (size_t j = 0; j < keep.size(); j++) {
        for (int k = 0; k < 3; k++) {
            u.f[3 * j + k] = remap[m->f[3 * keep[j] + k]];
        }
    }

    for (int i = 0; i < o.nf; i++) {
        for (int k = 0; k < 3; k++) {
            u.f[3 * (keep.size() + i) + k] = o.f[3 * i + k] + nv;
        }
    }

    pz_mesh_free(&o);
    pz_mesh_free(m);
    *m = u;
    return 0;
}

/* one progress for the whole 3-D job: each part's own count mapped into its share
   [a, b] of 0..1000 (the shares: roughly where the time goes on a GPU) */
struct splat_prog {
    pz_ai_progress cb;
    void* user;
    double a, b;
};

static int splat_prog_fwd(void* u, int done, int total) {
    splat_prog* p = (splat_prog*)u;

    if (!p->cb) {
        return 0;
    }

    double f = total > 0 ? std::min(1.0, std::max(0.0, (double)done / total)) : 0.0;
    return p->cb(p->user, (int)lround(1000 * (p->a + (p->b - p->a) * f)), 1000);
}

/* a part starts: [a, b] its share, the stage already set */
static int splat_part(splat_prog& p, double a, double b) {
    p.a = a;
    p.b = b;
    return splat_prog_fwd(&p, 0, 1);
}

extern "C" int pz_ai_splat_make(const char* backbone, const char* heads, int device, const pz_image* photos, int n,
                                const char* ply, const char* mesh, const char* volume, int res, int smooth,
                                const char* trellis, int trellis_surface, pz_ai_progress cb, void* user,
                                char* info, int infolen) {
    const int S = 448;
    const size_t P = (size_t)S * S;
    g_err.clear();

    if (info && infolen > 0) {
        info[0] = 0;
    }

    if (n < 2 || n > 32 || !photos) {
        return fail("3-D needs 2 to 32 photos");
    }

    /* each photo: its short side to 448, the centre square (AnySplat's
     * process_image), as planar RGB in 0..1 */
    std::vector<float> rgb((size_t)n * 3 * P);

    for (int v = 0; v < n; v++) {
        const pz_image* im = photos + v;

        if (!im->px || im->w < 8 || im->h < 8) {
            return fail("a photo is empty");
        }

        int w = im->w <= im->h ? S : (int)((long long)im->w * S / im->h);
        int hh = im->w <= im->h ? (int)((long long)im->h * S / im->w) : S;
        pz_image r = {0, 0, NULL};

        if (pz_resize(im, w, hh, &r) != 0) {
            return fail("out of memory");
        }

        int x0 = (w - S) / 2, y0 = (hh - S) / 2;
        float* o = rgb.data() + (size_t)v * 3 * P;

        for (int y = 0; y < S; y++) {
            for (int x = 0; x < S; x++) {
                uint32_t p = r.px[(size_t)(y + y0) * w + x + x0];
                size_t k = (size_t)y * S + x;
                o[k] = ((p >> 16) & 255) / 255.f;
                o[P + k] = ((p >> 8) & 255) / 255.f;
                o[2 * P + k] = (p & 255) / 255.f;
            }
        }

        pz_free(&r);
    }

    /* the backbone: global attention over all views' tokens, so its memory
       grows with the square of the count; the GPU holds 8 at 448 px (12 GB) */
    int gmax = 8;
    const char* gm = getenv("PZ_SPLAT_GPU_MAX");

    if (gm && *gm) {
        gmax = atoi(gm);
    }

    std::vector<float> pose, tok;
    std::string be;
    int rc = -1;
    /* the shares: with TRELLIS, it takes most of the time */
    const bool tr = trellis && *trellis && ((mesh && *mesh) || (volume && *volume));
    const double sB = tr ? 0.14 : 0.65, sH = tr ? 0.18 : 0.85, sM = tr ? 0.205 : 0.97, sT = tr ? 0.985 : 0.97;
    splat_prog pm = {cb, user, 0, 0};

    for (int pass = 0; pass < 2 && rc != 0; pass++) {
        /* (measured on a 12 GB TITAN V: 7.2 GB and 0.37 GB a photo; a GPU
           that runs out of memory mid-way gives garbage, not an error) */
        int dev = PZ_AI_CPU;

        if (pass == 0 && n <= gmax && device != PZ_AI_CPU) {
            /* other work may be letting the GPU go (Pizzicato's indexers close
               their models when asked): give it 15 s before the CPU */
            if (!gpu_has_mb(7400 + 400L * n)) {
                set_stage("AnySplat: waiting for the GPU");

                if (splat_part(pm, 0, sB)) {
                    return 1;
                }
            }

            for (int w = 0; w < 60 && !gpu_has_mb(7400 + 400L * n); w++) {
                usleep(250000);
            }

            if (gpu_has_mb(7400 + 400L * n)) {
                dev = device;
            }
        }
        pz_ai* h = nullptr;

        if (pass == 1 && dev == PZ_AI_CPU && be == "cpu") {
            break;    /* the CPU already failed */
        }

        set_stage(dev == PZ_AI_CPU ? "AnySplat: the cameras and depth of %d photos (on the CPU)" :
                  "AnySplat: the cameras and depth of %d photos", n);

        if (splat_part(pm, 0, sB)) {
            return 1;
        }

        double t0 = splat_now();

        if (pz_ai_open(backbone, dev, -1, 0, &h) != 0) {
            return -1;
        }

        be = pz_ai_backend(h);
        double t1 = splat_now();
        rc = splat_backbone(h, rgb, n, S, pose, tok);

        if (getenv("PZ_AI_VERBOSE")) {
            fprintf(stderr, "[splat] backbone on %s: open %.1f s, run %.1f s%s%s\n", be.c_str(), t1 - t0,
                    splat_now() - t1, rc ? ": " : "", rc ? g_err.c_str() : "");
        }

        pz_ai_close(h);
    }

    if (rc != 0) {
        return -1;
    }

    set_stage("AnySplat: depth, photo 1 of %d", n);

    if (splat_part(pm, sB, sH)) {
        return 1;
    }

    /* the heads; on the GPU only when it has the room, and again on the CPU
       when what came back is not depth */
    std::vector<float> depth((size_t)n * P), conf((size_t)n * P), gs((size_t)n * PZ_SPLAT_FEAT * P);
    std::string hbe;
    {
        int hdev = device != PZ_AI_CPU && gpu_has_mb(2800) ? device : PZ_AI_CPU;
        int e = splat_heads(heads, hdev, rgb, tok, n, P, depth, conf, gs, splat_prog_fwd, &pm, hbe);

        if (e == 0 && hbe != "cpu" && !depth_sane(depth, conf)) {
            e = splat_heads(heads, PZ_AI_CPU, rgb, tok, n, P, depth, conf, gs, splat_prog_fwd, &pm, hbe);
        }

        if (e != 0) {
            return e;
        }

        if (!depth_sane(depth, conf)) {
            return fail("the 3-D model gave no usable depth");
        }
    }

    int ng = 0, nv = 0, nf = 0;
    std::string tr_note;

    /* for working on the mesh without the network: the raw arrays */
    if (const char* dd = getenv("PZ_SPLAT_DUMP")) {
        FILE* fp = fopen(dd, "wb");

        if (fp) {
            int hdr[2] = {n, S};
            fwrite(hdr, sizeof(int), 2, fp);
            fwrite(pose.data(), sizeof(float), pose.size(), fp);
            fwrite(depth.data(), sizeof(float), depth.size(), fp);
            fwrite(conf.data(), sizeof(float), conf.size(), fp);
            fwrite(rgb.data(), sizeof(float), rgb.size(), fp);
            fclose(fp);
        }
    }

    if (ply && *ply) {
        pz_splat sp;

        if (pz_splat_build(n, S, pose.data(), depth.data(), gs.data(), 0.002f, 0.005f, &sp) != 0) {
            return fail("cannot build the Gaussians");
        }

        ng = sp.n;
        int e = pz_splat_save_ply(&sp, ply);
        pz_splat_free(&sp);

        if (e != 0) {
            return fail(std::string("cannot write ") + ply);
        }
    }

    if ((mesh && *mesh) || (volume && *volume)) {
        pz_mesh m;
        size_t L = mesh ? strlen(mesh) : 0;
        int bin = L > 5 && !strcmp(mesh + L - 5, ".bmsh");

        set_stage("the surface from the photos");

        if (splat_part(pm, sH, sM)) {
            return 1;
        }

        if (pz_splat_mesh(n, S, pose.data(), depth.data(), conf.data(), rgb.data(), res, 0.3f, volume, NULL, &m) != 0) {
            return fail(volume && *volume ? "cannot build the mesh or write the volume" : "cannot build the mesh");
        }

        /* TRELLIS: the object on the table refined from its views, its shape
           then filling in what the photos left open */
        if (trellis && *trellis) {
            pz_frame fr;
            std::vector<uint8_t> occ0(64 * 64 * 64), occ1(64 * 64 * 64), fig(m.nv);

            if (pz_splat_figure(&m, &fr, occ0.data(), fig.data()) != 0) {
                tr_note = "no object standing on a table for TRELLIS";
            } else {
                std::vector<uint8_t> m448((size_t)n * P);
                std::vector<pz_image> vw(n);
                std::vector<std::vector<uint8_t>> mk(n);
                std::vector<const unsigned char*> mp(n);
                std::vector<float> fine;
                std::vector<uint8_t> fine_ok;
                char tinfo[256] = "";
                int e = 0;

                pz_splat_masks(n, S, pose.data(), &m, fig.data(), m448.data());

                /* each view: the photo's middle square (what AnySplat saw), at
                   most 1024 pixels; the mask scaled to it */
                for (int v = 0; v < n && e == 0; v++) {
                    const pz_image* im = photos + v;
                    int side = std::min(im->w, im->h), x0 = (im->w - side) / 2, y0 = (im->h - side) / 2;
                    pz_image sq = {side, side, (uint32_t*)malloc(sizeof(uint32_t) * side * side)};

                    if (!sq.px) {
                        e = -1;
                        break;
                    }

                    for (int y = 0; y < side; y++) {
                        memcpy(sq.px + (size_t)y * side, im->px + (size_t)(y + y0) * im->w + x0, sizeof(uint32_t) * side);
                    }

                    if (side > 1024) {
                        pz_image r = {0, 0, NULL};

                        e = pz_resize(&sq, 1024, 1024, &r);
                        pz_free(&sq);
                        sq = r;
                    }

                    vw[v] = sq;
                    mk[v].resize((size_t)sq.w * sq.h);

                    for (int y = 0; y < sq.h; y++) {
                        float fy = (y + 0.5f) * S / sq.h - 0.5f;
                        int iy = std::max(0, std::min(S - 2, (int)floorf(fy)));
                        float wy = std::max(0.f, std::min(1.f, fy - iy));

                        for (int x = 0; x < sq.w; x++) {
                            float fx = (x + 0.5f) * S / sq.w - 0.5f;
                            int ix = std::max(0, std::min(S - 2, (int)floorf(fx)));
                            float wx = std::max(0.f, std::min(1.f, fx - ix));
                            const uint8_t* q = m448.data() + (size_t)v * P + (size_t)iy * S + ix;
                            float a = (1 - wy) * ((1 - wx) * q[0] + wx * q[1]) + wy * ((1 - wx) * q[S] + wx * q[S + 1]);

                            mk[v][(size_t)y * sq.w + x] = a > 127 ? 255 : 0;
                        }
                    }

                    mp[v] = mk[v].data();
                }

                if (e == 0) {
                    /* stage 2 too, when its models are there */
                    bool two = (access((std::string(trellis) + "/trellis_slat.mnn").c_str(), R_OK) == 0 ||
                                access((std::string(trellis) + "/trellis_slatb.mnn").c_str(), R_OK) == 0) &&
                               access((std::string(trellis) + "/trellis_sdec.mnn").c_str(), R_OK) == 0 && !getenv("PZ_TRELLIS_COARSE");

                    if (two) {
                        fine.resize((size_t)257 * 257 * 257);
                        fine_ok.resize((size_t)257 * 257 * 257);
                    }

                    /* the coarse shape from AnySplat's noised to t0: 0.5 to fill in (close to the
                       photos), 0.7 for TRELLIS's own surface (freer: its best in the Python
                       comparison, run1's sde0.7); PZ_TRELLIS_T0 overrides */
                    const char* et0 = getenv("PZ_TRELLIS_T0");
                    const float t0 = et0 && atof(et0) > 0 && atof(et0) <= 1 ? (float)atof(et0) : trellis_surface ? 0.7f : 0.5f;

                    set_stage("TRELLIS: starting");
                    pm.a = sM;
                    pm.b = sT;
                    e = pz_ai_trellis_coarse(trellis, device, vw.data(), mp.data(), n, occ0.data(), t0, 7.5f, 25, 1, nullptr,
                                             occ1.data(), nullptr, two ? fine.data() : nullptr, two ? fine_ok.data() : nullptr,
                                             splat_prog_fwd, &pm, tinfo, sizeof(tinfo));

                    if (e == 1) {   /* cancelled */
                        for (pz_image& q : vw) {
                            pz_free(&q);
                        }

                        pz_mesh_free(&m);
                        return 1;
                    }
                }

                for (pz_image& q : vw) {
                    pz_free(&q);
                }

                if (e == 0) {
                    pz_prior pr;
                    pz_mesh m2;

                    pr.fr = fr;
                    pr.occ = occ1.data();
                    pr.fine = fine.empty() ? nullptr : fine.data();
                    pr.fine_ok = fine_ok.empty() ? nullptr : fine_ok.data();
                    pr.fine_res = 256;

                    if (getenv("PZ_TRELLIS_DUMP") && !fine.empty()) {   /* the fine field, for tools */
                        FILE* df = fopen(getenv("PZ_TRELLIS_DUMP"), "wb");

                        if (df) {
                            fwrite(fine.data(), sizeof(float), fine.size(), df);
                            fwrite(fine_ok.data(), 1, fine_ok.size(), df);
                            fclose(df);
                        }
                    }

                    if (getenv("PZ_AI_VERBOSE")) {   /* the object's frame (pzsplat.h), for tools */
                        fprintf(stderr, "[splat] object frame R %g %g %g %g %g %g %g %g %g c0 %g %g %g ctr %g %g %g scale %g\n",
                                fr.R[0], fr.R[1], fr.R[2], fr.R[3], fr.R[4], fr.R[5], fr.R[6], fr.R[7], fr.R[8], fr.c0[0],
                                fr.c0[1], fr.c0[2], fr.ctr[0], fr.ctr[1], fr.ctr[2], fr.scale);
                    }

                    if (pz_splat_mesh(n, S, pose.data(), depth.data(), conf.data(), rgb.data(), res, 0.3f, volume, &pr, &m2) == 0) {
                        pz_mesh_free(&m);
                        m = m2;
                        tr_note = std::string("TRELLIS ") + tinfo;

                        /* TRELLIS's own surface for the object, in place of the photos' */
                        if (trellis_surface && !fine.empty()) {
                            const double t1 = splat_now();
                            set_stage("TRELLIS's surface for the object");
                            splat_part(pm, sT, sT);

                            if (trellis_object_surface(&m, fr, fine.data(), fine_ok.data(), n, S, pose.data(), depth.data(),
                                                       rgb.data()) == 0) {
                                tr_note += "; TRELLIS's surface";

                                if (getenv("PZ_AI_VERBOSE")) {
                                    fprintf(stderr, "[splat] the object's surface from TRELLIS's field in %.1f s\n", splat_now() - t1);
                                }
                            } else {
                                tr_note += "; TRELLIS's surface failed, the photos' kept";
                            }
                        }
                    } else {
                        tr_note = "TRELLIS: cannot build the mesh with its shape";
                    }
                } else {
                    tr_note = std::string("TRELLIS failed: ") + g_err;
                    g_err.clear();
                }
            }

            if (getenv("PZ_AI_VERBOSE")) {
                fprintf(stderr, "[splat] %s\n", tr_note.c_str());
            }
        }

        if (!mesh || !*mesh) {
            pz_mesh_free(&m);
        } else {

        set_stage("cleaning and saving the mesh");

        if (splat_part(pm, sT, 1.0)) {
            pz_mesh_free(&m);
            return 1;
        }

        if (pz_mesh_clean(&m, 0.02f, smooth) != 0) {
            pz_mesh_free(&m);
            return fail("out of memory");
        }

        nv = m.nv;
        nf = m.nf;
        int e = pz_mesh_save_jmesh(&m, mesh, bin);
        pz_mesh_free(&m);

        if (e != 0) {
            return fail(std::string("cannot write ") + mesh);
        }
        }
    }

    set_stage("done");
    splat_part(pm, 1.0, 1.0);

    if (info && infolen > 0) {
        std::string what;

        if (ply && *ply) {
            what = std::to_string(ng) + " Gaussians";
        }

        if (mesh && *mesh) {
            what += (what.empty() ? "" : ", ") + std::string("a mesh of ") + std::to_string(nv) + " vertices and " +
                    std::to_string(nf) + " triangles";
        }

        if (volume && *volume) {
            what += (what.empty() ? "" : ", ") + std::string("a distance volume");
        }

        std::string where = be == hbe ? be : be + " + " + hbe;

        if (device != PZ_AI_CPU && where.find("cpu") != std::string::npos) {
            where += ": the GPU was busy or too small";
        }

        if (!tr_note.empty()) {
            what += "; " + tr_note;
        }

        snprintf(info, (size_t)infolen, "%d photos (%s): %s", n, where.c_str(), what.c_str());
    }

    return 0;
}

/* ---------------- TRELLIS stage 1: the coarse shape ---------------- */

/* TRELLIS-image-large (MIT): DINOv2 tokens of each view condition a flow
 * transformer that denoises a 16^3 x 8 latent; the coarse VAE decodes it to a
 * 64^3 occupancy. Exported from the PyTorch models (trellis/export_s1.py); the
 * sampler below is TRELLIS's FlowEulerGuidanceIntervalSampler, with the
 * guided velocity averaged over the views. */

static const int TR_S = 518, TR_TOK = 1374, TR_C = 1024, TR_LAT = 8 * 16 * 16 * 16, TR_OCC = 64 * 64 * 64;

/* Pillow's Lanczos (a = 3, the kernel widened when shrinking) from in to out samples */
static void tr_coeffs(int in, int out, std::vector<int>& st, std::vector<int>& cnt, std::vector<float>& w, int& maxk) {
    double scale = (double)in / out, fs = scale > 1 ? scale : 1, support = 3.0 * fs;
    maxk = (int)ceil(support) * 2 + 1;
    st.assign(out, 0);
    cnt.assign(out, 0);
    w.assign((size_t)out * maxk, 0.f);

    for (int i = 0; i < out; i++) {
        double c = (i + 0.5) * scale;
        int x0 = std::max((int)(c - support + 0.5), 0), x1 = std::min((int)(c + support + 0.5), in);
        double sum = 0;

        for (int x = x0; x < x1; x++) {
            double t = (x - c + 0.5) / fs, k = 0;

            if (t == 0) {
                k = 1;
            } else if (fabs(t) < 3) {
                k = 3 * sin(M_PI * t) * sin(M_PI * t / 3) / (M_PI * M_PI * t * t);
            }

            w[(size_t)i * maxk + (x - x0)] = (float)k;
            sum += k;
        }

        for (int x = x0; x < x1; x++) {
            w[(size_t)i * maxk + (x - x0)] = (float)(w[(size_t)i * maxk + (x - x0)] / (sum != 0 ? sum : 1));
        }

        st[i] = x0;
        cnt[i] = x1 - x0;
    }
}

/* one view as TRELLIS's preprocess_image + encode_image make it: the mask's box
 * (> 0.8 opaque), a square 1.2 times its longer side around its centre, the
 * object over black (premultiplied), Lanczos to 518 x 518, 8-bit steps; planar
 * RGB 0..1 */
static int tr_prep(const pz_image* im, const unsigned char* mask, float* out) {
    int W = im->w, H = im->h, bx0 = W, by0 = H, bx1 = -1, by1 = -1;

    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            if (mask[(size_t)y * W + x] > 204) {
                bx0 = std::min(bx0, x);
                bx1 = std::max(bx1, x);
                by0 = std::min(by0, y);
                by1 = std::max(by1, y);
            }
        }
    }

    if (bx1 < 0) {
        return fail("a view's mask is empty");
    }

    double cx = (bx0 + bx1) / 2.0, cy = (by0 + by1) / 2.0;
    int size = (int)(std::max(bx1 - bx0, by1 - by0) * 1.2), half = size / 2;
    /* PIL's crop rounds the box to whole pixels with Python's round(): halves to even */
    int x0 = (int)std::nearbyint(cx - half), y0 = (int)std::nearbyint(cy - half), cs = 2 * half;

    if (cs < 8) {
        return fail("a view's object is too small");
    }

    if (getenv("PZ_AI_VERBOSE")) {
        fprintf(stderr, "[trellis] view %d x %d: the object's square %d px to %d\n", W, H, cs, TR_S);
    }

    /* the premultiplied crop, transparent (black) outside the photo */
    std::vector<float> crop((size_t)3 * cs * cs, 0.f);

    for (int y = 0; y < cs; y++) {
        int sy = y0 + y;

        if (sy < 0 || sy >= H) {
            continue;
        }

        for (int x = 0; x < cs; x++) {
            int sx = x0 + x;

            if (sx < 0 || sx >= W) {
                continue;
            }

            uint32_t p = im->px[(size_t)sy * W + sx];
            float a = mask[(size_t)sy * W + sx] / 255.f;
            size_t k = (size_t)y * cs + x;
            crop[k] = ((p >> 16) & 255) / 255.f * a;
            crop[(size_t)cs * cs + k] = ((p >> 8) & 255) / 255.f * a;
            crop[(size_t)2 * cs * cs + k] = (p & 255) / 255.f * a;
        }
    }

    std::vector<int> st, cnt;
    std::vector<float> w;
    int mk;
    tr_coeffs(cs, TR_S, st, cnt, w, mk);
    std::vector<float> tmp((size_t)cs * TR_S);

    for (int c = 0; c < 3; c++) {
        const float* src = crop.data() + (size_t)c * cs * cs;

        for (int y = 0; y < cs; y++) {   /* rows */
            for (int i = 0; i < TR_S; i++) {
                float s = 0;
                const float* wk = w.data() + (size_t)i * mk;
                const float* r = src + (size_t)y * cs + st[i];

                for (int j = 0; j < cnt[i]; j++) {
                    s += wk[j] * r[j];
                }

                tmp[(size_t)y * TR_S + i] = s;
            }
        }

        float* o = out + (size_t)c * TR_S * TR_S;

        for (int i = 0; i < TR_S; i++) {   /* columns */
            for (int x = 0; x < TR_S; x++) {
                float s = 0;
                const float* wk = w.data() + (size_t)i * mk;

                for (int j = 0; j < cnt[i]; j++) {
                    s += wk[j] * tmp[(size_t)(st[i] + j) * TR_S + x];
                }

                /* Pillow rounds to 8 bits, TRELLIS then truncates the premultiplied value */
                s = std::min(std::max(s, 0.f), 1.f);
                o[(size_t)i * TR_S + x] = floorf(s * 255.f + 1e-4f) / 255.f;
            }
        }
    }

    return 0;
}

/* one run of a TRELLIS model: named float inputs in, one named output out */
struct tr_in {
    const char* name;
    std::vector<int> shape;
    const float* data;
};

static int tr_run(pz_ai* h, const std::vector<tr_in>& ins, const char* oname, float* out, size_t n) {
    for (const tr_in& i : ins) {
        if (copy_input(h, i.name, i.shape, i.data) != 0) {
            return -1;
        }
    }

    if (h->net->runSession(h->sess) != MNN::NO_ERROR) {
        return fail("MNN runSession failed");
    }

    if (h->cache_dirty) {
        h->net->updateCacheFile(h->sess);
        h->cache_dirty = false;
    }

    MNN::Tensor* t = h->net->getSessionOutput(h->sess, oname);

    if (!t || (size_t)t->elementSize() != n) {
        return fail(std::string("not the TRELLIS model expected (output ") + oname + ")");
    }

    MNN::Tensor host(t, MNN::Tensor::CAFFE);
    t->copyToHostTensor(&host);
    memcpy(out, host.host<float>(), n * sizeof(float));
    return all_finite(out, n) ? 0 : fail("the TRELLIS model's output is not finite");
}

/* open a model on the GPU when it has mb free, else on the CPU */
static int tr_open(const std::string& path, int device, long mb, pz_ai** h, std::string& be) {
    int dev = device != PZ_AI_CPU && gpu_has_mb(mb) ? device : PZ_AI_CPU;
    /* the flow transformers and the mesh decoder: TRELLIS runs them in fp16 itself */
    const bool tc = path.find("trellis_flow") != std::string::npos || path.find("trellis_slat") != std::string::npos ||
                    path.find("trellis_sdec") != std::string::npos;

    if (ai_open(path.c_str(), dev, -1, 0, tc, h) != 0) {
        return -1;
    }

    be = pz_ai_backend(*h);
    return 0;
}

/* run fn on the GPU (when it has the room); on garbage or failure, once more on the CPU */
template <class F>
static int tr_with(const std::string& path, int device, long mb, const char* what, F fn, std::string& be) {
    for (int pass = 0; pass < 2; pass++) {
        pz_ai* h = nullptr;
        double t0 = splat_now();

        if (tr_open(path, pass ? PZ_AI_CPU : device, mb, &h, be) != 0) {
            return -1;
        }

        double t1 = splat_now();
        int rc = fn(h);

        if (getenv("PZ_AI_VERBOSE")) {
            fprintf(stderr, "\n[trellis] %s on %s (GPU free %ld MB, wanted %ld): open %.1f s, run %.1f s%s%s\n", what,
                    be.c_str(), gpu_free_mb(), mb, t1 - t0, splat_now() - t1, rc < 0 ? ": " : "", rc < 0 ? g_err.c_str() : "");
        }

        pz_ai_close(h);

        if (rc >= 0 || be == "cpu" || getenv("PZ_TRELLIS_GPU_ONLY")) {   /* tests: no CPU retry */
            return rc;
        }
    }

    return -1;
}


/* stage 2's models take index tables (int32) and change shape with the object:
   typed inputs, the session resized to them once */
struct tr_in2 {
    const char* name;
    std::vector<int> shape;
    const void* data;
    bool isint;
};

static int tr_resize2(pz_ai* h, const std::vector<tr_in2>& ins) {
    for (const tr_in2& i : ins) {
        MNN::Tensor* t = h->net->getSessionInput(h->sess, i.name);

        if (!t) {
            return fail(std::string("not the TRELLIS model expected (input ") + i.name + ")");
        }

        h->net->resizeTensor(t, i.shape);
    }

    double t0 = splat_now();
    h->net->resizeSession(h->sess);
    int status = 0;
    h->net->getSessionInfo(h->sess, MNN::Interpreter::RESIZE_STATUS, &status);

    if (getenv("PZ_AI_VERBOSE_RUN")) {   /* stage 2's timings, step by step */
        fprintf(stderr, "[trellis]   resize %.2f s\n", splat_now() - t0);
    }

    return status == 0 ? 0 : fail("cannot allocate TRELLIS's buffers");
}

/* whether a run left the inputs as they were set (an MNN without KEEP_SESSION_INPUTS
   reuses their memory after their last reader): every 997th value compared */
static bool tr_inputs_kept(pz_ai* h, const std::vector<tr_in2>& ins) {
    for (const tr_in2& i : ins) {
        MNN::Tensor* t = h->net->getSessionInput(h->sess, i.name);
        MNN::Tensor host(t, MNN::Tensor::CAFFE);
        t->copyToHostTensor(&host);
        size_t cnt = 1;

        for (int d : i.shape) {
            cnt *= d;
        }

        for (size_t e = 0; e < cnt; e += 997) {
            if (memcmp(host.host<char>() + 4 * e, (const char*)i.data + 4 * e, 4) != 0) {
                return false;
            }
        }
    }

    return true;
}

/* only: the inputs to upload (nullptr-terminated names), the others left as the last run
   left them; nullptr: all */
static int tr_run2(pz_ai* h, const std::vector<tr_in2>& ins, const char* oname, float* out, size_t n,
                   const char* const* only = nullptr) {
    const bool verbose = getenv("PZ_AI_VERBOSE_RUN") != nullptr;
    double t0 = splat_now();

    for (const tr_in2& i : ins) {
        if (only) {
            bool want = false;

            for (const char* const* o = only; *o; o++) {
                want = want || strcmp(*o, i.name) == 0;
            }

            if (!want) {
                continue;
            }
        }

        MNN::Tensor* t = h->net->getSessionInput(h->sess, i.name);
        size_t cnt = 1;

        for (int d : i.shape) {
            cnt *= d;
        }

        if (i.isint) {
            std::unique_ptr<MNN::Tensor> host(MNN::Tensor::create<int>(i.shape, nullptr, MNN::Tensor::CAFFE));
            memcpy(host->host<int>(), i.data, cnt * sizeof(int));
            t->copyFromHostTensor(host.get());
        } else {
            std::unique_ptr<MNN::Tensor> host(MNN::Tensor::create<float>(i.shape, nullptr, MNN::Tensor::CAFFE));
            memcpy(host->host<float>(), i.data, cnt * sizeof(float));
            t->copyFromHostTensor(host.get());
        }
    }

    double t1 = splat_now();

    if (h->net->runSession(h->sess) != MNN::NO_ERROR) {
        return fail("MNN runSession failed");
    }

    if (h->cache_dirty) {
        h->net->updateCacheFile(h->sess);
        h->cache_dirty = false;
    }

    MNN::Tensor* t = h->net->getSessionOutput(h->sess, oname);

    if (!t || (size_t)t->elementSize() < n) {
        return fail(std::string("not the TRELLIS model expected (output ") + oname + ")");
    }

    if (verbose) {
        t->wait(MNN::Tensor::MAP_TENSOR_READ, true);
    }

    double t2 = splat_now();
    MNN::Tensor host(t, MNN::Tensor::CAFFE);
    t->copyToHostTensor(&host);
    memcpy(out, host.host<float>(), n * sizeof(float));

    if (verbose) {
        fprintf(stderr, "[trellis]   upload %.3f s, run %.3f s, readback %.3f s\n", t1 - t0, t2 - t1, splat_now() - t2);
    }

    return all_finite(out, n) ? 0 : fail("the TRELLIS model's output is not finite");
}

/* the 27 neighbours (3 x 3 x 3, the first index slowest) of each of the first `nreal` of `rows`
   voxels at resolution R, by a dense lookup; absent ones (and the padding's) -> `absent` */
static void tr_nbrs(const std::vector<int>& c, int nreal, int rows, int R, int absent, std::vector<int>& out) {
    std::vector<int> L((size_t)R * R * R, -1);

    for (int i = 0; i < nreal; i++) {
        L[((size_t)c[3 * i] * R + c[3 * i + 1]) * R + c[3 * i + 2]] = i;
    }

    out.assign((size_t)27 * rows, absent);

    for (int i = 0; i < nreal; i++) {
        for (int k = 0; k < 27; k++) {
            int x = c[3 * i] + k / 9 - 1, y = c[3 * i + 1] + k / 3 % 3 - 1, z = c[3 * i + 2] + k % 3 - 1;

            if (x >= 0 && y >= 0 && z >= 0 && x < R && y < R && z < R) {
                int j = L[((size_t)x * R + y) * R + z];

                if (j >= 0) {
                    out[(size_t)k * rows + i] = j;
                }
            }
        }
    }
}

/* each row's 8 children (x, y, z bits, z fastest: TRELLIS's SparseSubdivide), row i*8+j */
static void tr_subdiv(const std::vector<int>& c, std::vector<int>& out) {
    size_t n = c.size() / 3;
    out.resize(n * 24);

    for (size_t i = 0; i < n; i++) {
        for (int j = 0; j < 8; j++) {
            out[24 * i + 3 * j] = 2 * c[3 * i] + (j >> 2);
            out[24 * i + 3 * j + 1] = 2 * c[3 * i + 1] + ((j >> 1) & 1);
            out[24 * i + 3 * j + 2] = 2 * c[3 * i + 2] + (j & 1);
        }
    }
}

extern "C" int pz_ai_trellis_coarse(const char* dir, int device, const pz_image* views, const unsigned char* const* masks,
                                    int n, const unsigned char* init, float t0, float cfg, int steps, unsigned seed,
                                    const float* noise, unsigned char* occ, float* logits, float* fine, unsigned char* fine_ok,
                                    pz_ai_progress cb, void* user, char* info, int infolen) {
    g_err.clear();

    if (info && infolen > 0) {
        info[0] = 0;
    }

    if (n < 1 || n > 32 || !views || !masks || !occ) {
        return fail("TRELLIS needs 1 to 32 views");
    }

    if (steps < 1 || steps > 200) {
        steps = 25;
    }

    const std::string d = std::string(dir) + "/";
    const size_t I = (size_t)3 * TR_S * TR_S, T = (size_t)TR_TOK * TR_C;

    /* the schedule: TRELLIS's, t' = 3 t / (1 + 2 t) over steps + 1 even points */
    const double RT = 3.0, SMIN = 1e-5;
    std::vector<double> ts(steps + 1);

    for (int i = 0; i <= steps; i++) {
        double t = 1.0 - (double)i / steps;
        ts[i] = RT * t / (1 + (RT - 1) * t);
    }

    int k0 = 0;   /* the first step at or below t0 */

    if (init) {
        while (k0 < steps && ts[k0] > t0 + 1e-9) {
            k0++;
        }
    }

    /* progress in units of about the same time on a GPU: a view 1, the encoder 3, a
       coarse step 3, the decoder 1, a detail step 1, the detail's surface 2 */
    int nsteps = steps - k0, total = n + 3 + 3 * nsteps + 1 + (fine && fine_ok ? steps + 2 : 0), done = 0;

    /* 1. the views and their DINOv2 tokens */
    std::vector<float> img(I), tok((size_t)n * T);
    std::string be_dino, be_flow, be_vae;
    int rc = 0;
    const char* tokf = getenv("PZ_TRELLIS_TOK");   /* tests: the tokens from a file */

    if (tokf && *tokf) {
        FILE* f = fopen(tokf, "rb");

        if (!f || fread(tok.data(), sizeof(float), tok.size(), f) != tok.size()) {
            if (f) {
                fclose(f);
            }

            return fail(std::string("cannot read the tokens ") + tokf);
        }

        fclose(f);
        done = n;
    } else rc = tr_with(d + "trellis_dino.mnn", device, 2600, "DINOv2", [&](pz_ai * h) {
        for (int v = 0; v < n; v++) {
            set_stage("TRELLIS: reading photo %d of %d", v + 1, n);
            if (tr_prep(views + v, masks[v], img.data()) != 0) {
                return -1;
            }

            if (const char* dd = getenv("PZ_TRELLIS_DUMP")) {
                char p[1024];
                snprintf(p, sizeof(p), "%s_img%d.bin", dd, v);
                if (FILE* f = fopen(p, "wb")) {
                    fwrite(img.data(), sizeof(float), img.size(), f);
                    fclose(f);
                }
            }

            if (
                    tr_run(h, {{"img", {1, 3, TR_S, TR_S}, img.data()}}, "tok", tok.data() + (size_t)v * T, T) != 0) {
                return -1;
            }

            if (cb && cb(user, ++done, total)) {
                return 1;
            }
        }

        return 0;
    }, be_dino);

    if (rc != 0) {
        return rc;
    }

    if (const char* dd = getenv("PZ_TRELLIS_DUMP")) {
        std::string p = std::string(dd) + "_tok.bin";
        if (FILE* f = fopen(p.c_str(), "wb")) {
            fwrite(tok.data(), sizeof(float), tok.size(), f);
            fclose(f);
        }
    }

    /* 2. where the flow starts: noise, or the given shape noised to t0 */
    std::vector<float> x(TR_LAT), z0(TR_LAT, 0.f);

    if (noise) {
        memcpy(x.data(), noise, TR_LAT * sizeof(float));
    } else {
        std::mt19937 g(seed);
        std::normal_distribution<float> nd(0.f, 1.f);

        for (float& e : x) {
            e = nd(g);
        }
    }

    double tstart = init ? ts[k0] : 1.0;

    if (init && k0 > 0) {
        std::vector<float> o(TR_OCC);

        for (int i = 0; i < TR_OCC; i++) {
            o[i] = init[i] ? 1.f : 0.f;
        }

        rc = tr_with(d + "trellis_ssenc.mnn", device, 1500, "encoder", [&](pz_ai * h) {
            return tr_run(h, {{"occ", {1, 1, 64, 64, 64}, o.data()}}, "z", z0.data(), TR_LAT);
        }, be_vae);

        if (rc != 0) {
            return rc;
        }

        double a = 1 - tstart, b = SMIN + (1 - SMIN) * tstart;

        for (int i = 0; i < TR_LAT; i++) {
            x[i] = (float)(a * z0[i] + b * x[i]);
        }
    }

    if (cb && cb(user, done += 3, total)) {
        return 1;
    }

    /* 3. Euler steps of the guided flow, the velocity averaged over the views
       (the unconditional one, with all-zero tokens, is the same for each) */
    rc = tr_with(d + "trellis_flow.mnn", device, 6500, "flow", [&](pz_ai * h) {
        std::vector<float> v(TR_LAT), vc(TR_LAT), zero(T, 0.f);

        for (int k = k0; k < steps; k++) {
            set_stage("TRELLIS: the coarse shape, step %d of %d", k - k0 + 1, nsteps);
            float tt = (float)(1000.0 * ts[k]);
            std::fill(vc.begin(), vc.end(), 0.f);

            for (int i = 0; i < n; i++) {
                if (tr_run(h, {{"x", {1, 8, 16, 16, 16}, x.data()}, {"t", {1}, &tt}, {"cond", {1, TR_TOK, TR_C}, tok.data() + (size_t)i * T}},
                           "v", v.data(), TR_LAT) != 0) {
                    return -1;
                }

                for (int j = 0; j < TR_LAT; j++) {
                    vc[j] += v[j] / n;
                }
            }

            if (ts[k] >= 0.5 && ts[k] <= 1.0 && cfg != 0) {
                if (tr_run(h, {{"x", {1, 8, 16, 16, 16}, x.data()}, {"t", {1}, &tt}, {"cond", {1, TR_TOK, TR_C}, zero.data()}},
                           "v", v.data(), TR_LAT) != 0) {
                    return -1;
                }

                for (int j = 0; j < TR_LAT; j++) {
                    vc[j] = (1 + cfg) * vc[j] - cfg * v[j];
                }
            }

            float dt = (float)(ts[k] - ts[k + 1]);

            for (int j = 0; j < TR_LAT; j++) {
                x[j] -= dt * vc[j];
            }

            if (const char* dd = getenv("PZ_TRELLIS_DUMP")) {
                char p[1024];
                snprintf(p, sizeof(p), "%s_x%02d.bin", dd, k - k0);
                if (FILE* f = fopen(p, "wb")) {
                    fwrite(x.data(), sizeof(float), TR_LAT, f);
                    fclose(f);
                }
            }

            if (cb && cb(user, done += 3, total)) {
                return 1;
            }
        }

        return 0;
    }, be_flow);

    if (rc != 0) {
        return rc;
    }

    /* 4. the occupancy */
    set_stage("TRELLIS: the coarse shape's voxels");
    std::vector<float> lg(TR_OCC);
    rc = tr_with(d + "trellis_ssdec.mnn", device, 1500, "decoder", [&](pz_ai * h) {
        return tr_run(h, {{"z", {1, 8, 16, 16, 16}, x.data()}}, "logits", lg.data(), TR_OCC);
    }, be_vae);

    if (rc != 0) {
        return rc;
    }

    if (cb && cb(user, ++done, total)) {
        return 1;
    }

    int nv = 0, nfine = 0;
    std::string fine2_err;

    for (int i = 0; i < TR_OCC; i++) {
        occ[i] = lg[i] > 0;
    }

    if (const char* of = getenv("PZ_TRELLIS_OCC")) { /* tests: stage 1's result from a file */
        FILE* f = fopen(of, "rb");

        if (!f || fread(occ, 1, TR_OCC, f) != (size_t)TR_OCC) {
            if (f) {
                fclose(f);
            }

            return fail(std::string("cannot read the occupancy ") + of);
        }

        fclose(f);
    }

    for (int i = 0; i < TR_OCC; i++) {
        nv += occ[i] != 0;
    }

    if (logits) {
        memcpy(logits, lg.data(), TR_OCC * sizeof(float));
    }


    /* 5. stage 2: the structured latent on those voxels (its flow, the same
       sampler), decoded to the signed distance of a 256^3 grid */
    if (fine && fine_ok) {
        static const float MEAN[8] = {-2.1687545776f, -0.0043470464f, -0.1335234940f, -0.0841807276f,
                                      -0.5271206498f, 0.7238689065f, -1.1414450407f, 1.2039363384f
                                     };
        static const float STD[8] = {2.3776507378f, 2.3863782883f, 2.1244180202f, 2.1748552322f,
                                     2.6639447212f, 2.3711922169f, 2.6217446327f, 2.6845231056f
                                    };
        const char* c2 = getenv("PZ_TRELLIS_CFG2");
        const float cfg2 = c2 && *c2 ? (float)atof(c2) : 3.0f;
        std::vector<int> c64;

        for (int i = 0; i < TR_OCC; i++) {
            if (occ[i]) {
                c64.push_back(i / 4096);
                c64.push_back(i / 64 % 64);
                c64.push_back(i % 64);
            }
        }

        /* padded: a multiple of 32 (the exports split the queries into 32 equal
           chunks; MNN's OpenCL wants row counts of multiples of 4) */
        const int N = (int)c64.size() / 3, Np = (N + 31) / 32 * 32;

        if (N < 8) {
            return fail("TRELLIS's coarse shape is empty");
        }

        c64.resize((size_t)3 * Np, 0);

        /* the 32^3 parents: the mean of the children (TRELLIS counts its zero
           start too), and back */
        std::vector<int> L32(32 * 32 * 32, -1), c32, up(Np, 0), nb64, nb32;

        for (int i = 0; i < N; i++) {
            int k = ((c64[3 * i] / 2) * 32 + c64[3 * i + 1] / 2) * 32 + c64[3 * i + 2] / 2;

            if (L32[k] < 0) {
                L32[k] = (int)c32.size() / 3;
                c32.push_back(c64[3 * i] / 2);
                c32.push_back(c64[3 * i + 1] / 2);
                c32.push_back(c64[3 * i + 2] / 2);
            }

            up[i] = L32[k];
        }

        const int M = (int)c32.size() / 3, Mp = (M + 7) / 8 * 8;
        std::vector<int> down((size_t)8 * Mp, Np), fill(Mp, 0);
        std::vector<float> cnt(Mp, 1.f), pos32((size_t)3 * Mp, 0.f), km32(Mp, 0.f);

        for (int i = 0; i < N; i++) {
            down[(size_t)fill[up[i]]++ * Mp + up[i]] = i;
        }

        for (int p = 0; p < Mp; p++) {
            if (p < M) {
                cnt[p] = (float)(fill[p] + 1);

                for (int d = 0; d < 3; d++) {
                    pos32[3 * p + d] = (float)c32[3 * p + d];
                }
            } else {
                km32[p] = -1e9f;
            }
        }

        tr_nbrs(c64, N, Np, 64, Np, nb64);
        tr_nbrs(c32, M, Mp, 32, Mp, nb32);

        /* the noise: from the seed, or a file (to reproduce a run) */
        std::vector<float> xs((size_t)8 * Np, 0.f), vs((size_t)8 * Np), vc((size_t)8 * Np), zero(T, 0.f);
        const char* nf = getenv("PZ_TRELLIS_NOISE2");

        if (nf && *nf) {
            FILE* f = fopen(nf, "rb");

            if (!f || fread(xs.data(), sizeof(float), (size_t)8 * N, f) != (size_t)8 * N) {
                if (f) {
                    fclose(f);
                }

                return fail(std::string("cannot read the noise ") + nf);
            }

            fclose(f);
        } else {
            std::mt19937 g(seed + 1);
            std::normal_distribution<float> nd(0.f, 1.f);

            for (size_t i = 0; i < (size_t)8 * N; i++) {
                xs[i] = nd(g);
            }
        }

        std::vector<double> ts2(steps + 1);

        for (int i = 0; i <= steps; i++) {
            double t = 1.0 - (double)i / steps;
            ts2[i] = RT * t / (1 + (RT - 1) * t);
        }

        std::string be2;
        /* the views batched in one run a step (trellis_slatb.mnn: cond [B, ...], v [B, Np, 8],
           the all-zero unconditional row last), else one run a view */
        const bool batched = access((d + "trellis_slatb.mnn").c_str(), R_OK) == 0 && !getenv("PZ_TRELLIS_UNBATCHED");

        if (batched) {
            std::vector<float> condb((size_t)(n + 1) * T, 0.f), vb((size_t)(n + 1) * 8 * Np);
            memcpy(condb.data(), tok.data(), (size_t)n * T * sizeof(float));
            rc = tr_with(d + "trellis_slatb.mnn", device, 6000, "structured-latent flow (batched)", [&](pz_ai * h) {
                float tt = 0;
                std::vector<tr_in2> in = {
                    {"x", {Np, 8}, xs.data(), false}, {"nbr64", {27, Np}, nb64.data(), true},
                    {"down", {8, Mp}, down.data(), true}, {"cnt", {Mp, 1}, cnt.data(), false},
                    {"up", {Np}, up.data(), true}, {"nbr32", {27, Mp}, nb32.data(), true},
                    {"pos32", {Mp, 3}, pos32.data(), false}, {"kmask", {1, 1, 1, Mp}, km32.data(), false},
                    {"t", {1}, &tt, false}, {"cond", {n + 1, TR_TOK, TR_C}, condb.data(), false}
                };

                if (tr_resize2(h, in) != 0) {
                    return -1;
                }

                /* the tables and the tokens once, then the latent and the time a step,
                   when the run keeps its inputs (KEEP_SESSION_INPUTS; checked after the first
                   step, the latent excepted: PZ_TRELLIS_UPLOAD_ALL uploads everything always) */
                static const char* const step_in[] = {"x", "t", nullptr};
                bool all = getenv("PZ_TRELLIS_UPLOAD_ALL") != nullptr;
                for (int k = 0; k < steps; k++) {
                    tt = (float)(1000.0 * ts2[k]);
                    set_stage("TRELLIS: the detail, step %d of %d", k + 1, steps);

                    if (tr_run2(h, in, "v", vb.data(), vb.size(), k == 0 || all ? nullptr : step_in) != 0) {
                        return -1;
                    }

                    if (k == 0 && !all) {
                        all = !tr_inputs_kept(h, std::vector<tr_in2>(in.begin() + 1, in.end()));
                        if (getenv("PZ_AI_VERBOSE_RUN")) {
                            fprintf(stderr, "[trellis]   inputs %s\n", all ? "recycled by the run: all uploaded a step" : "kept");
                        }
                    }

                    const bool guided = ts2[k] >= 0.5 && ts2[k] <= 1.0 && cfg2 != 0;
                    const float* neg = vb.data() + (size_t)n * 8 * Np;

                    for (size_t j = 0; j < (size_t)8 * N; j++) {
                        float m = 0;

                        for (int i = 0; i < n; i++) {
                            m += vb[(size_t)i * 8 * Np + j];
                        }

                        m /= n;
                        vc[j] = guided ? (1 + cfg2) * m - cfg2 * neg[j] : m;
                    }

                    float dt = (float)(ts2[k] - ts2[k + 1]);

                    for (size_t j = 0; j < (size_t)8 * N; j++) {
                        xs[j] -= dt * vc[j];
                    }

                    if (cb && cb(user, ++done, total)) {
                        return 1;
                    }
                }

                return 0;
            }, be2);
        } else
        rc = tr_with(d + "trellis_slat.mnn", device, 4500, "structured-latent flow", [&](pz_ai * h) {
            float tt = 0;
            std::vector<tr_in2> in = {
                {"x", {Np, 8}, xs.data(), false}, {"nbr64", {27, Np}, nb64.data(), true},
                {"down", {8, Mp}, down.data(), true}, {"cnt", {Mp, 1}, cnt.data(), false},
                {"up", {Np}, up.data(), true}, {"nbr32", {27, Mp}, nb32.data(), true},
                {"pos32", {Mp, 3}, pos32.data(), false}, {"kmask", {1, 1, 1, Mp}, km32.data(), false},
                {"t", {1}, &tt, false}, {"cond", {1, TR_TOK, TR_C}, tok.data(), false}
            };

            if (tr_resize2(h, in) != 0) {
                return -1;
            }

            for (int k = 0; k < steps; k++) {
                tt = (float)(1000.0 * ts2[k]);
                set_stage("TRELLIS: the detail, step %d of %d", k + 1, steps);
                std::fill(vc.begin(), vc.end(), 0.f);

                for (int i = 0; i < n; i++) {
                    in[9].data = tok.data() + (size_t)i * T;

                    if (tr_run2(h, in, "v", vs.data(), (size_t)8 * Np) != 0) {
                        return -1;
                    }

                    for (size_t j = 0; j < (size_t)8 * N; j++) {
                        vc[j] += vs[j] / n;
                    }
                }

                if (ts2[k] >= 0.5 && ts2[k] <= 1.0 && cfg2 != 0) {
                    in[9].data = zero.data();

                    if (tr_run2(h, in, "v", vs.data(), (size_t)8 * Np) != 0) {
                        return -1;
                    }

                    for (size_t j = 0; j < (size_t)8 * N; j++) {
                        vc[j] = (1 + cfg2) * vc[j] - cfg2 * vs[j];
                    }
                }

                float dt = (float)(ts2[k] - ts2[k + 1]);

                for (size_t j = 0; j < (size_t)8 * N; j++) {
                    xs[j] -= dt * vc[j];
                }

                if (cb && cb(user, ++done, total)) {
                    return 1;
                }
            }

            return 0;
        }, be2);

        if (rc == 1) {
            return 1;
        }

        if (rc == 0) if (const char* dd = getenv("PZ_TRELLIS_DUMP")) {
            std::string p = std::string(dd) + "_slat.bin";
            if (FILE* f = fopen(p.c_str(), "wb")) {
                fwrite(xs.data(), sizeof(float), (size_t)8 * N, f);
                fclose(f);
            }
        }

        /* the decoder: the latent denormalised; swin windows of 8^3 (shifted by
           4 every other block); subdivided twice, all Np rows (the padding's
           children no one's neighbours) */
        /* the group norms over the real rows: masks of 1 / (rows x channels a
           group: 768, 192 and 96 channels in 32 groups) */
        std::vector<float> slat((size_t)8 * Np, 0.f), pos64((size_t)3 * Np, 0.f), w0(Np, -1.f), w1(Np, -1.f),
            km64(Np, 0.f), rm64(Np, 0.f), rm128((size_t)8 * Np, 0.f), rm256((size_t)64 * Np, 0.f);

        std::fill(rm128.begin(), rm128.begin() + (size_t)8 * N, 1.0f / (8.0f * N * 6));
        std::fill(rm256.begin(), rm256.begin() + (size_t)64 * N, 1.0f / (64.0f * N * 3));

        for (int i = 0; i < Np; i++) {
            if (i < N) {
                for (int c = 0; c < 8; c++) {
                    slat[8 * i + c] = xs[8 * i + c] * STD[c] + MEAN[c];
                }

                for (int dd = 0; dd < 3; dd++) {
                    pos64[3 * i + dd] = (float)c64[3 * i + dd];
                }

                w0[i] = (float)(((c64[3 * i] / 8) * 9 + c64[3 * i + 1] / 8) * 9 + c64[3 * i + 2] / 8);
                w1[i] = (float)((((c64[3 * i] + 4) / 8) * 9 + (c64[3 * i + 1] + 4) / 8) * 9 + (c64[3 * i + 2] + 4) / 8);
                rm64[i] = 1.0f / ((float)N * 24);
            } else {
                km64[i] = -1e9f;
            }
        }

        std::vector<int> c128, c256, nb128, nb256;
        tr_subdiv(c64, c128);
        tr_subdiv(c128, c256);
        tr_nbrs(c128, 8 * N, 8 * Np, 128, 8 * Np, nb128);
        tr_nbrs(c256, 64 * N, 64 * Np, 256, 64 * Np, nb256);
        /* the decoder's channels a voxel: the first 8 its corners' signed distances (the
           output layer's 101 -- deformations, weights, colours after them -- or only
           those 8) */
        int FC = 0;
        std::vector<float> f;
        set_stage("TRELLIS: the detail's surface");
        if (rc == 0) rc = tr_with(d + "trellis_sdec.mnn", device, 3500, "mesh decoder", [&](pz_ai * h) {
            std::vector<tr_in2> in = {
                {"slat", {Np, 8}, slat.data(), false}, {"pos64", {Np, 3}, pos64.data(), false},
                {"wid0", {Np}, w0.data(), false}, {"wid1", {Np}, w1.data(), false},
                {"kmask", {1, 1, 1, Np}, km64.data(), false}, {"rm64", {Np, 1}, rm64.data(), false},
                {"rm128", {8 * Np, 1}, rm128.data(), false}, {"rm256", {64 * Np, 1}, rm256.data(), false},
                {"nbr128", {27, 8 * Np}, nb128.data(), true},
                {"nbr256", {27, 64 * Np}, nb256.data(), true}
            };

            if (tr_resize2(h, in) != 0) {
                return -1;
            }

            MNN::Tensor* fo = h->net->getSessionOutput(h->sess, "f");
            FC = fo && fo->dimensions() == 2 ? fo->length(1) : 0;

            if (FC < 8) {
                return fail("not the TRELLIS model expected (output f)");
            }

            f.assign((size_t)64 * N * FC, 0.f);
            return tr_run2(h, in, "f", f.data(), (size_t)64 * N * FC);
        }, be2);

        /* stage 2 failing leaves stage 1's shape: no fine field, a note */
        if (rc != 0) {
            fine2_err = g_err;
            g_err.clear();
            memset(fine_ok, 0, (size_t)257 * 257 * 257);
            rc = 0;
        } else {

        /* the 257^3 vertices: each the mean of the corners it is (TRELLIS's
           sparse_cube2verts; corners x fastest, the sdf biased by -1/256) */
        const size_t V3 = (size_t)257 * 257 * 257;
        memset(fine_ok, 0, V3);
        memset(fine, 0, V3 * sizeof(float));

        for (int r = 0; r < 64 * N; r++) {
            for (int k = 0; k < 8; k++) {
                size_t v = ((size_t)(c256[3 * r] + (k & 1)) * 257 + c256[3 * r + 1] + ((k >> 1) & 1)) * 257 +
                           c256[3 * r + 2] + (k >> 2);

                fine[v] += f[(size_t)r * FC + k] - 1.0f / 256;

                if (fine_ok[v] < 255) {
                    fine_ok[v]++;
                }
            }
        }

        for (size_t v = 0; v < V3; v++) {
            if (fine_ok[v]) {
                fine[v] /= fine_ok[v];
                fine_ok[v] = 1;
            }
        }

        nfine = 64 * N;
        }
    }

    if (cb) {
        cb(user, total, total);
    }

    if (info && infolen > 0) {
        snprintf(info, (size_t)infolen, "%d views (%s): %d of 64^3 voxels, %d steps from t = %.2f%s", n,
                 be_flow.c_str(), nv, nsteps, tstart, nfine ? (", " + std::to_string(nfine) + " of 256^3 in detail").c_str() :
                 !fine2_err.empty() ? (", no detail: " + fine2_err).c_str() : "");
    }

    return 0;
}
