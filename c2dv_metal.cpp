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
void c2dv_metal_gpn_dct_inverse(c2dv_metal *m, float *t, uint32_t n, uint32_t b) { (void)m;(void)t;(void)n;(void)b; }
void c2dv_metal_gpn_dct_forward(c2dv_metal *m, float *t, uint32_t n, uint32_t b) { (void)m;(void)t;(void)n;(void)b; }
void c2dv_metal_gpn_decode_fused(c2dv_metal *m, const int32_t *c, uint32_t n, uint32_t b, uint32_t a, float q, float *o) { (void)m;(void)c;(void)n;(void)b;(void)a;(void)q;(void)o; }
int32_t *c2dv_metal_gpn_coef_ptr(c2dv_metal *m, uint32_t n) { (void)m;(void)n; return nullptr; }
float *c2dv_metal_gpn_run_fused(c2dv_metal *m, uint32_t n, uint32_t b, uint32_t a, float q) { (void)m;(void)n;(void)b;(void)a;(void)q; return nullptr; }
int32_t *c2dv_metal_gpn_coef_ptr_slot(c2dv_metal *m, uint32_t s, uint32_t n) { (void)m;(void)s;(void)n; return nullptr; }
void c2dv_metal_gpn_submit_slot(c2dv_metal *m, uint32_t s, uint32_t n, uint32_t b, uint32_t a, float q) { (void)m;(void)s;(void)n;(void)b;(void)a;(void)q; }
float *c2dv_metal_gpn_wait_slot(c2dv_metal *m, uint32_t s) { (void)m;(void)s; return nullptr; }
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
       K_RANS_DEC, K_RANS_ENC_P1, K_RANS_ENC_P2,
       K_GPN_DCT_INV, K_GPN_DCT_FWD, K_GPN_SCATTER, K_GPN_DCT_INV_TG, K_COUNT };
static const char *k_names[K_COUNT] = {
    "dwt97_inverse", "dwt53_inverse", "dct8_inverse", "dequantize", "motion_comp",
    "rans_decode", "rans_enc_p1", "rans_enc_p2",
    "gpn_dct_inverse", "gpn_dct_forward", "gpn_scatter_dequant", "gpn_dct_inverse_tg"
};

/* A persistent, reusable Shared (zero-copy on unified memory) buffer. Grown on
 * demand and kept across calls so the per-frame decode path never re-allocates
 * or maps — the overhead the GPU-ceiling probes blamed for the earlier loss. */
struct PBuf {
    MTL::Buffer *buf = nullptr;
    size_t       cap = 0;
};

struct c2dv_metal {
    MTL::Device            *dev;
    MTL::CommandQueue      *queue;
    MTL::ComputePipelineState *pipe[K_COUNT];
    /* Persistent buffer pool for the fused GPU-native decode path. */
    PBuf p_coef;   /* int32 layered coefficients (input to scatter)            */
    PBuf p_tiles;  /* float spatial tiles (scatter out / transform in+out)     */
    PBuf p_desc;   /* misc small descriptor arrays                             */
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
    if (m->p_coef.buf)  m->p_coef.buf->release();
    if (m->p_tiles.buf) m->p_tiles.buf->release();
    if (m->p_desc.buf)  m->p_desc.buf->release();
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

/* Ensure a persistent buffer holds at least `bytes`; reuse if already big
 * enough. Returns the MTLBuffer (its contents() pointer is host-visible). */
static MTL::Buffer *pbuf_ensure(c2dv_metal *m, PBuf *p, size_t bytes)
{
    if (p->cap < bytes) {
        if (p->buf) p->buf->release();
        /* Round up to reduce churn as frame sizes wobble. */
        size_t cap = bytes + (bytes >> 2) + 4096;
        p->buf = m->dev->newBuffer(cap, MTL::ResourceStorageModeShared);
        p->cap = cap;
    }
    return p->buf;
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

struct GpnPush { uint32_t n_tiles, blkN; };

/* GPU-native configurable matmul-DCT. One thread per NxN block (blocks-per-tile
 * = (128/N)^2), one threadgroup per tile. */
static void gpn_dct(c2dv_metal *m, int kernel, float *tiles,
                    uint32_t n_tiles, uint32_t blkN)
{
    size_t bytes = (size_t)n_tiles * TILE_FLOATS * sizeof(float);
    MTL::Buffer *b = mkbuf(m, tiles, bytes);
    MTL::Buffer *bufs[1] = { b };
    GpnPush pc = { n_tiles, blkN };
    uint32_t bpr = 128u / blkN;
    uint32_t threads = bpr * bpr;       /* one thread per block within the tile */
    dispatch(m, kernel, bufs, 1, &pc, sizeof(pc), 1, n_tiles, threads, 0);
    memcpy(tiles, b->contents(), bytes);
    b->release();
}

extern "C" void c2dv_metal_gpn_dct_inverse(c2dv_metal *m, float *tiles,
                                           uint32_t n_tiles, uint32_t blkN)
{
    gpn_dct(m, K_GPN_DCT_INV, tiles, n_tiles, blkN);
}
extern "C" void c2dv_metal_gpn_dct_forward(c2dv_metal *m, float *tiles,
                                           uint32_t n_tiles, uint32_t blkN)
{
    gpn_dct(m, K_GPN_DCT_FWD, tiles, n_tiles, blkN);
}

struct GpnDeqPush { uint32_t n_tiles, blkN, apply_layers; float qstep; };

/* Fused GPU-native INTRA decode: scatter+dequant (layered coef -> spatial) and
 * the inverse matmul-DCT in ONE command buffer over PERSISTENT shared buffers.
 * `coef` is n_tiles*16384 int32 layered coefs; writes n_tiles*16384 float tiles
 * to `out`. The persistent buffers + single submit/wait remove the per-call
 * alloc/map + per-dispatch submit latency that made the naive path slow. */
extern "C" void c2dv_metal_gpn_decode_fused(c2dv_metal *m, const int32_t *coef,
                                            uint32_t n_tiles, uint32_t blkN,
                                            uint32_t apply_layers, float qstep,
                                            float *out)
{
    size_t cbytes = (size_t)n_tiles * TILE_FLOATS * sizeof(int32_t);
    size_t fbytes = (size_t)n_tiles * TILE_FLOATS * sizeof(float);
    MTL::Buffer *cbuf = pbuf_ensure(m, &m->p_coef, cbytes);
    MTL::Buffer *tbuf = pbuf_ensure(m, &m->p_tiles, fbytes);
    memcpy(cbuf->contents(), coef, cbytes);          /* one copy in            */

    GpnDeqPush dpc = { n_tiles, blkN, apply_layers, qstep };
    GpnPush    tpc = { n_tiles, blkN };
    uint32_t bpr = 128u / blkN, blk_threads = bpr * bpr;

    MTL::CommandBuffer *cmd = m->queue->commandBuffer();
    /* pass 1: scatter+dequant (coef -> tiles), 256 threads/tile grid-stride */
    {
        MTL::ComputeCommandEncoder *e = cmd->computeCommandEncoder();
        e->setComputePipelineState(m->pipe[K_GPN_SCATTER]);
        e->setBuffer(cbuf, 0, 0); e->setBuffer(tbuf, 0, 1);
        e->setBytes(&dpc, sizeof(dpc), 2);
        e->dispatchThreadgroups(MTL::Size(n_tiles,1,1), MTL::Size(256,1,1));
        e->endEncoding();
    }
    /* pass 2: inverse matmul-DCT in place on tiles (one thread per block) */
    {
        MTL::ComputeCommandEncoder *e = cmd->computeCommandEncoder();
        e->setComputePipelineState(m->pipe[K_GPN_DCT_INV]);
        e->setBuffer(tbuf, 0, 0);
        e->setBytes(&tpc, sizeof(tpc), 1);
        e->dispatchThreadgroups(MTL::Size(n_tiles,1,1), MTL::Size(blk_threads,1,1));
        e->endEncoding();
    }
    cmd->commit();
    cmd->waitUntilCompleted();                       /* one submit/wait        */
    memcpy(out, tbuf->contents(), fbytes);           /* one copy out           */
}

/* ---- ZERO-COPY fused path (the "last wall"): no host<->device memcpy ----
 * On unified memory the persistent Shared buffers are host-visible, so the
 * caller can (1) get the coef buffer pointer and decode entropy DIRECTLY into
 * it, (2) run the fused scatter+iDCT in place, (3) read the tiles straight from
 * the tiles buffer pointer. No gather buffer, no copy in, no copy out. */

/* Ensure the coef buffer holds n_tiles*16384 int32 and return its host pointer.
 * The caller writes layered coefficients straight here (zero-copy on UMA). */
extern "C" int32_t *c2dv_metal_gpn_coef_ptr(c2dv_metal *m, uint32_t n_tiles)
{
    size_t cbytes = (size_t)n_tiles * TILE_FLOATS * sizeof(int32_t);
    MTL::Buffer *cbuf = pbuf_ensure(m, &m->p_coef, cbytes);
    return (int32_t *)cbuf->contents();
}

/* Run scatter+dequant + inverse matmul-DCT in place on the resident buffers
 * (coef already filled via c2dv_metal_gpn_coef_ptr). Returns the host-visible
 * tiles pointer; the caller reads reconstructed tiles directly — no copy. */
extern "C" float *c2dv_metal_gpn_run_fused(c2dv_metal *m, uint32_t n_tiles,
                                           uint32_t blkN, uint32_t apply_layers,
                                           float qstep)
{
    size_t fbytes = (size_t)n_tiles * TILE_FLOATS * sizeof(float);
    MTL::Buffer *cbuf = m->p_coef.buf;               /* filled by coef_ptr      */
    MTL::Buffer *tbuf = pbuf_ensure(m, &m->p_tiles, fbytes);

    GpnDeqPush dpc = { n_tiles, blkN, apply_layers, qstep };
    GpnPush    tpc = { n_tiles, blkN };
    uint32_t bpr = 128u / blkN, blk_threads = bpr * bpr;

    MTL::CommandBuffer *cmd = m->queue->commandBuffer();
    {
        MTL::ComputeCommandEncoder *e = cmd->computeCommandEncoder();
        e->setComputePipelineState(m->pipe[K_GPN_SCATTER]);
        e->setBuffer(cbuf, 0, 0); e->setBuffer(tbuf, 0, 1);
        e->setBytes(&dpc, sizeof(dpc), 2);
        e->dispatchThreadgroups(MTL::Size(n_tiles,1,1), MTL::Size(256,1,1));
        e->endEncoding();
    }
    {
        /* Cooperative iDCT: one threadgroup per block, NN threads, shared mem
         * (no private float[1024] spill). Grid = total blocks. */
        MTL::ComputeCommandEncoder *e = cmd->computeCommandEncoder();
        e->setComputePipelineState(m->pipe[K_GPN_DCT_INV_TG]);
        e->setBuffer(tbuf, 0, 0);
        e->setBytes(&tpc, sizeof(tpc), 1);
        uint32_t bpt = bpr * bpr;
        e->setBytes(&bpt, sizeof(bpt), 2);
        e->dispatchThreadgroups(MTL::Size(n_tiles * bpt,1,1), MTL::Size(blkN*blkN,1,1));
        e->endEncoding();
    }
    cmd->commit();
    cmd->waitUntilCompleted();
    return (float *)tbuf->contents();
}

/* ---- async double-buffered variant (multi-frame pipelining) ----
 * Two sets of resident coef/tiles buffers ping-pong across frames. *_submit
 * enqueues frame N's transform WITHOUT waiting and returns the slot; the caller
 * does CPU-side work (next frame's entropy, prev frame's MC/color) meanwhile,
 * then calls *_wait(slot) to block on completion and read the tiles. This hides
 * the GPU transform latency under independent CPU work. */
#define GPN_SLOTS 2
struct GpnAsync {
    PBuf coef[GPN_SLOTS], tiles[GPN_SLOTS];
    MTL::CommandBuffer *cmd[GPN_SLOTS];
    bool inited;
};
static GpnAsync g_gpn_async = {};

/* Return the host pointer to slot's coef buffer (caller decodes entropy into it). */
extern "C" int32_t *c2dv_metal_gpn_coef_ptr_slot(c2dv_metal *m, uint32_t slot, uint32_t n_tiles)
{
    if (slot >= GPN_SLOTS) return nullptr;
    size_t cbytes = (size_t)n_tiles * TILE_FLOATS * sizeof(int32_t);
    MTL::Buffer *b = pbuf_ensure(m, &g_gpn_async.coef[slot], cbytes);
    return (int32_t *)b->contents();
}

/* Submit slot's scatter+iDCT without waiting. */
extern "C" void c2dv_metal_gpn_submit_slot(c2dv_metal *m, uint32_t slot, uint32_t n_tiles,
                                           uint32_t blkN, uint32_t apply_layers, float qstep)
{
    if (slot >= GPN_SLOTS) return;
    size_t fbytes = (size_t)n_tiles * TILE_FLOATS * sizeof(float);
    MTL::Buffer *cbuf = g_gpn_async.coef[slot].buf;
    MTL::Buffer *tbuf = pbuf_ensure(m, &g_gpn_async.tiles[slot], fbytes);
    GpnDeqPush dpc = { n_tiles, blkN, apply_layers, qstep };
    GpnPush    tpc = { n_tiles, blkN };
    uint32_t bpr = 128u / blkN;
    MTL::CommandBuffer *cmd = m->queue->commandBuffer();
    {
        MTL::ComputeCommandEncoder *e = cmd->computeCommandEncoder();
        e->setComputePipelineState(m->pipe[K_GPN_SCATTER]);
        e->setBuffer(cbuf, 0, 0); e->setBuffer(tbuf, 0, 1);
        e->setBytes(&dpc, sizeof(dpc), 2);
        e->dispatchThreadgroups(MTL::Size(n_tiles,1,1), MTL::Size(256,1,1));
        e->endEncoding();
    }
    {
        MTL::ComputeCommandEncoder *e = cmd->computeCommandEncoder();
        e->setComputePipelineState(m->pipe[K_GPN_DCT_INV_TG]);
        e->setBuffer(tbuf, 0, 0);
        e->setBytes(&tpc, sizeof(tpc), 1);
        uint32_t bpt = bpr * bpr;
        e->setBytes(&bpt, sizeof(bpt), 2);
        e->dispatchThreadgroups(MTL::Size(n_tiles * bpt,1,1), MTL::Size(blkN*blkN,1,1));
        e->endEncoding();
    }
    cmd->retain();                 /* hold across the wait call */
    g_gpn_async.cmd[slot] = cmd;
    cmd->commit();                 /* NO waitUntilCompleted — returns immediately */
}

/* Block on slot's completion and return its tiles pointer. */
extern "C" float *c2dv_metal_gpn_wait_slot(c2dv_metal *m, uint32_t slot)
{
    if (slot >= GPN_SLOTS || !g_gpn_async.cmd[slot]) return nullptr;
    g_gpn_async.cmd[slot]->waitUntilCompleted();
    g_gpn_async.cmd[slot]->release();
    g_gpn_async.cmd[slot] = nullptr;
    return (float *)g_gpn_async.tiles[slot].buf->contents();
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
    /* One thread per layer, packed 256/threadgroup for high occupancy. */
    uint32_t groups = (n_layers + 255u) / 256u;
    dispatch(m, K_RANS_DEC, bufs, 4, &pc, sizeof(pc), 4, groups, 256, 0);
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
