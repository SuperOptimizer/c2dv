/* c2dv_metal — native Metal decode backend. See c2dv_metal.h.
 *
 * Built only when C2DV_HAVE_METAL is defined. Uses metal-cpp (header-only C++
 * Metal bindings) and compiles the embedded .metal source at runtime, so no
 * offline `metal` toolchain is required.
 */
#include "c2dv_metal.h"

#ifndef C2DV_HAVE_METAL

extern "C" {
bool c2dv_metal_available(void) { return false; }
c2dv_metal *c2dv_metal_new(void) { return nullptr; }
void c2dv_metal_free(c2dv_metal *m) { (void)m; }
void c2dv_metal_dwt_inverse(c2dv_metal *m, float *t, uint32_t n, c2dv_metal_wavelet w, uint32_t a) { (void)m;(void)t;(void)n;(void)w;(void)a; }
void c2dv_metal_dct_inverse(c2dv_metal *m, float *t, uint32_t n) { (void)m;(void)t;(void)n; }
void c2dv_metal_dequantize(c2dv_metal *m, const int32_t *c, float *t, uint32_t n, uint32_t l, float q) { (void)m;(void)c;(void)t;(void)n;(void)l;(void)q; }
void c2dv_metal_motion_comp(c2dv_metal *m, const float *r, uint32_t pw, uint32_t ph, const int32_t *meta, uint32_t n, float *p) { (void)m;(void)r;(void)pw;(void)ph;(void)meta;(void)n;(void)p; }
}

#else /* C2DV_HAVE_METAL */

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include <Metal/Metal.hpp>

#include <cstring>
#include <cstdio>
#include "c2dv_metal_src.h"

static const int TILE_FLOATS = 128 * 128;

enum { K_DWT97_INV, K_DWT53_INV, K_DCT8_INV, K_DEQUANT, K_MC, K_COUNT };
static const char *k_names[K_COUNT] = {
    "dwt97_inverse", "dwt53_inverse", "dct8_inverse", "dequantize", "motion_comp"
};

struct c2dv_metal {
    MTL::Device            *dev;
    MTL::CommandQueue      *queue;
    MTL::ComputePipelineState *pipe[K_COUNT];
};

extern "C" bool c2dv_metal_available(void)
{
    MTL::Device *d = MTL::CreateSystemDefaultDevice();
    bool ok = (d != nullptr);
    if (d) d->release();
    return ok;
}

extern "C" c2dv_metal *c2dv_metal_new(void)
{
    MTL::Device *dev = MTL::CreateSystemDefaultDevice();
    if (!dev) return nullptr;
    c2dv_metal *m = new c2dv_metal();
    m->dev = dev;
    m->queue = dev->newCommandQueue();

    NS::Error *err = nullptr;
    NS::String *src = NS::String::string(c2dv_metal_src, NS::UTF8StringEncoding);
    MTL::Library *lib = dev->newLibrary(src, nullptr, &err);
    if (!lib) {
        if (err) fprintf(stderr, "c2dv_metal: shader compile failed: %s\n",
                         err->localizedDescription()->utf8String());
        m->queue->release(); dev->release(); delete m; return nullptr;
    }
    for (int i = 0; i < K_COUNT; i++) {
        NS::String *fn = NS::String::string(k_names[i], NS::UTF8StringEncoding);
        MTL::Function *f = lib->newFunction(fn);
        m->pipe[i] = dev->newComputePipelineState(f, &err);
        f->release();
    }
    lib->release();
    return m;
}

extern "C" void c2dv_metal_free(c2dv_metal *m)
{
    if (!m) return;
    for (int i = 0; i < K_COUNT; i++) if (m->pipe[i]) m->pipe[i]->release();
    m->queue->release();
    m->dev->release();
    delete m;
}

/* Dispatch a kernel: buffers[0..nbuf), an inline push-constant blob bound at
 * index `push_index`, threadgroups + threads-per-group, optional threadgroup
 * memory bytes. Synchronous. */
static void dispatch(c2dv_metal *m, int kernel,
                     MTL::Buffer **bufs, int nbuf,
                     const void *push, size_t push_size, int push_index,
                     uint32_t groups, uint32_t threads_per_group,
                     size_t tg_mem)
{
    MTL::CommandBuffer *cmd = m->queue->commandBuffer();
    MTL::ComputeCommandEncoder *enc = cmd->computeCommandEncoder();
    enc->setComputePipelineState(m->pipe[kernel]);
    for (int i = 0; i < nbuf; i++) enc->setBuffer(bufs[i], 0, i);
    if (push) enc->setBytes(push, push_size, push_index);
    if (tg_mem) enc->setThreadgroupMemoryLength(tg_mem, 0);
    enc->dispatchThreadgroups(MTL::Size(groups, 1, 1),
                              MTL::Size(threads_per_group, 1, 1));
    enc->endEncoding();
    cmd->commit();
    cmd->waitUntilCompleted();
}

static MTL::Buffer *mkbuf(c2dv_metal *m, const void *src, size_t bytes)
{
    MTL::Buffer *b = m->dev->newBuffer(bytes, MTL::ResourceStorageModeShared);
    if (src) memcpy(b->contents(), src, bytes);
    return b;
}

struct InvPush { uint32_t n_tiles, apply_levels; };
struct DctPush { uint32_t n_tiles; };
struct QuantPush { uint32_t n_tiles, layout_id; float qstep; };
struct McPush { uint32_t n_tiles, pw, ph; };

extern "C" void c2dv_metal_dwt_inverse(c2dv_metal *m, float *tiles,
                                       uint32_t n_tiles, c2dv_metal_wavelet w,
                                       uint32_t apply_levels)
{
    size_t bytes = (size_t)n_tiles * TILE_FLOATS * sizeof(float);
    MTL::Buffer *b = mkbuf(m, tiles, bytes);
    MTL::Buffer *bufs[1] = { b };
    InvPush pc = { n_tiles, apply_levels };
    int k = (w == C2DV_METAL_DWT_53) ? K_DWT53_INV : K_DWT97_INV;
    dispatch(m, k, bufs, 1, &pc, sizeof(pc), 1, n_tiles, 128,
             (size_t)TILE_FLOATS * sizeof(float));
    memcpy(tiles, b->contents(), bytes);
    b->release();
}

extern "C" void c2dv_metal_dct_inverse(c2dv_metal *m, float *tiles, uint32_t n_tiles)
{
    size_t bytes = (size_t)n_tiles * TILE_FLOATS * sizeof(float);
    MTL::Buffer *b = mkbuf(m, tiles, bytes);
    MTL::Buffer *bufs[1] = { b };
    DctPush pc = { n_tiles };
    dispatch(m, K_DCT8_INV, bufs, 1, &pc, sizeof(pc), 1, n_tiles, 256, 0);
    memcpy(tiles, b->contents(), bytes);
    b->release();
}

extern "C" void c2dv_metal_dequantize(c2dv_metal *m, const int32_t *coef,
                                      float *tiles, uint32_t n_tiles,
                                      uint32_t layout_id, float qstep)
{
    size_t bytes = (size_t)n_tiles * TILE_FLOATS * sizeof(float);
    MTL::Buffer *cb = mkbuf(m, coef, bytes);
    MTL::Buffer *fb = mkbuf(m, nullptr, bytes);
    MTL::Buffer *bufs[2] = { cb, fb };
    QuantPush pc = { n_tiles, layout_id, qstep };
    /* grid-stride: launch a fixed number of groups of 256 threads */
    dispatch(m, K_DEQUANT, bufs, 2, &pc, sizeof(pc), 2, 64, 256, 0);
    memcpy(tiles, fb->contents(), bytes);
    cb->release(); fb->release();
}

extern "C" void c2dv_metal_motion_comp(c2dv_metal *m, const float *ref_plane,
                                       uint32_t pw, uint32_t ph,
                                       const int32_t *meta, uint32_t n_tiles,
                                       float *pred_tiles)
{
    MTL::Buffer *rb = mkbuf(m, ref_plane, (size_t)pw * ph * sizeof(float));
    MTL::Buffer *pb = mkbuf(m, nullptr, (size_t)n_tiles * TILE_FLOATS * sizeof(float));
    MTL::Buffer *mb = mkbuf(m, meta, (size_t)n_tiles * 4 * sizeof(int32_t));
    MTL::Buffer *bufs[3] = { rb, pb, mb };
    McPush pc = { n_tiles, pw, ph };
    dispatch(m, K_MC, bufs, 3, &pc, sizeof(pc), 3, n_tiles, 128, 0);
    memcpy(pred_tiles, pb->contents(), (size_t)n_tiles * TILE_FLOATS * sizeof(float));
    rb->release(); pb->release(); mb->release();
}

#endif /* C2DV_HAVE_METAL */
