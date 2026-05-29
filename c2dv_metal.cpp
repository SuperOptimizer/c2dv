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
void c2dv_metal_rans_decode(c2dv_metal *m, const uint8_t *b, size_t bl, const uint32_t *d, const uint32_t *co, uint32_t n, int32_t *c, size_t cc) { (void)m;(void)b;(void)bl;(void)d;(void)co;(void)n;(void)c;(void)cc; }
size_t c2dv_metal_rans_encode(c2dv_metal *m, const int32_t *c, size_t cc, const uint32_t *d, uint32_t n, uint8_t *o, size_t oc, uint32_t *bo, uint32_t *bl) { (void)m;(void)c;(void)cc;(void)d;(void)n;(void)o;(void)oc;(void)bo;(void)bl; return 0; }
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

enum { K_DWT97_INV, K_DWT53_INV, K_DCT8_INV, K_DEQUANT, K_MC,
       K_RANS_DEC, K_RANS_ENC_P1, K_RANS_ENC_P2, K_COUNT };
static const char *k_names[K_COUNT] = {
    "dwt97_inverse", "dwt53_inverse", "dct8_inverse", "dequantize", "motion_comp",
    "rans_decode", "rans_enc_p1", "rans_enc_p2"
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

/* ---- GPU rANS ------------------------------------------------------------ */

struct RansPush { uint32_t n_layers; };
static const uint32_t RANS_ALPHA = 65u;

/* Round a byte count up to a u32 word multiple. */
static size_t round4(size_t n) { return (n + 3u) & ~(size_t)3u; }

extern "C" void c2dv_metal_rans_decode(c2dv_metal *m, const uint8_t *bytes,
                                       size_t bytes_len, const uint32_t *desc,
                                       const uint32_t *coef_off, uint32_t n_layers,
                                       int32_t *coef, size_t coef_count)
{
    MTL::Buffer *bb = mkbuf(m, nullptr, round4(bytes_len));
    memcpy(bb->contents(), bytes, bytes_len);
    MTL::Buffer *db = mkbuf(m, desc, (size_t)n_layers * 2 * sizeof(uint32_t));
    MTL::Buffer *ob = mkbuf(m, coef_off, (size_t)n_layers * sizeof(uint32_t));
    MTL::Buffer *cb = mkbuf(m, nullptr, coef_count * sizeof(int32_t));
    MTL::Buffer *bufs[4] = { bb, db, ob, cb };
    RansPush pc = { n_layers };
    uint32_t groups = (n_layers + 63u) / 64u;
    dispatch(m, K_RANS_DEC, bufs, 4, &pc, sizeof(pc), 4, groups, 64, 0);
    memcpy(coef, cb->contents(), coef_count * sizeof(int32_t));
    bb->release(); db->release(); ob->release(); cb->release();
}

extern "C" size_t c2dv_metal_rans_encode(c2dv_metal *m, const int32_t *coef,
                                         size_t coef_count, const uint32_t *idesc,
                                         uint32_t n_layers, uint8_t *out,
                                         size_t out_cap, uint32_t *body_off,
                                         uint32_t *body_len)
{
    MTL::Buffer *cb = mkbuf(m, coef, coef_count * sizeof(int32_t));
    MTL::Buffer *idb = mkbuf(m, idesc, (size_t)n_layers * 2 * sizeof(uint32_t));
    MTL::Buffer *fb = mkbuf(m, nullptr, (size_t)n_layers * RANS_ALPHA * sizeof(uint32_t));
    MTL::Buffer *sb = mkbuf(m, nullptr, (size_t)n_layers * 3 * sizeof(uint32_t));
    RansPush pc = { n_layers };
    uint32_t groups = (n_layers + 63u) / 64u;

    /* Pass 1: histogram + normalize + sizes. */
    MTL::Buffer *p1[4] = { cb, idb, fb, sb };
    dispatch(m, K_RANS_ENC_P1, p1, 4, &pc, sizeof(pc), 4, groups, 64, 0);

    /* Host: prefix-sum body sizes into offsets. Body = 1 + nz*3 (freq table)
     * + 4 + rans_len + 4 + esc_len. */
    const uint32_t *sizes = (const uint32_t *)sb->contents();
    uint32_t off = 0;
    uint32_t *boff = (uint32_t *)malloc((size_t)n_layers * sizeof(uint32_t));
    for (uint32_t i = 0; i < n_layers; i++) {
        uint32_t rans_len = sizes[i*3+0], esc_len = sizes[i*3+1], nz = sizes[i*3+2];
        uint32_t blen = 1u + nz*3u + 4u + rans_len + 4u + esc_len;
        boff[i] = off;
        if (body_off) body_off[i] = off;
        if (body_len) body_len[i] = blen;
        off += blen;
    }
    if ((size_t)off > out_cap) { free(boff); cb->release(); idb->release(); fb->release(); sb->release(); return 0; }

    /* Pass 2: write bodies into a zeroed output buffer (atomic byte writes). */
    MTL::Buffer *bob = mkbuf(m, boff, (size_t)n_layers * sizeof(uint32_t));
    MTL::Buffer *outb = mkbuf(m, nullptr, round4(off));
    memset(outb->contents(), 0, round4(off));
    MTL::Buffer *p2[6] = { cb, idb, fb, bob, sb, outb };
    dispatch(m, K_RANS_ENC_P2, p2, 6, &pc, sizeof(pc), 6, groups, 64, 0);
    memcpy(out, outb->contents(), off);

    free(boff);
    cb->release(); idb->release(); fb->release(); sb->release();
    bob->release(); outb->release();
    return off;
}

#endif /* C2DV_HAVE_METAL */
