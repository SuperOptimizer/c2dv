/* c2dv — compress2d-video — implementation.
 *
 * Build order within this file:
 *   §0  scaffolding: panic, alloc, little-endian byte I/O, LEB128
 *   §1  interleaved rANS + frequency tables + 65-symbol coefficient mapping
 *   §2  transforms: CDF 9/7 lifting DWT, 5/3 reversible DWT, integer DCT, quant
 *   §3  color: pixel-format <-> internal YCoCg planes
 *   §4  tile coding: per-tile encode/decode for all modes, LOD layering
 *   §5  motion: estimation, compensation, reference-frame buffer
 *   §6  frame assembly: tiling, mode decision, GDR, frame header
 *   §7  rate control: leaky-bucket capped-VBR
 *   §8  in-loop deringing (CDEF-style)
 *   §9  network: packetization, reassembly, feedback / recovery
 *   §10 public API glue: encoder/decoder objects, inspection
 *
 * Numeric policy: float transforms (NOT bit-exact across platforms, by design).
 * Encoder and decoder share the reconstruction path (see c2dv_reconstruct_tile)
 * so the INTER prediction loop stays in sync within a single build.
 */

#include "c2dv.h"
#include "c2dv_gpu.h"
#include "c2dv_metal.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdio.h>

#ifdef C2DV_HAVE_ACCELERATE
#include <Accelerate/Accelerate.h>  /* cblas_sgemm -> AMX (M1-3) / SME (M4) */
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>               /* NEON intrinsics (SAD, etc.) */
#endif
#ifdef C2DV_ENTROPY_STATS
double g_es_syms=0, g_es_zeros=0, g_es_bits=0, g_es_esc=0, g_es_freqtab=0;
#endif

/* ------------------------------------------------------------------------- *
 * GPU offload dispatch.
 *
 * The CPU transform/quant/MC functions in §2/§5 are the reference. When a GPU
 * backend is active (Vulkan on NVIDIA/AMD/Intel, or Metal on Apple), the frame
 * encode/decode paths in §6 batch all tiles of a frame through the GPU kernels
 * in one dispatch instead of calling the CPU functions per tile. The selected
 * backend is held per encoder/decoder; NULL means CPU. A thin vtable lets one
 * code path drive either backend.
 * ------------------------------------------------------------------------- */

typedef struct c2dv_accel {
    /* Exactly one of these is non-NULL when accel is active. */
    c2dv_gpu   *vk;
    c2dv_metal *mtl;
    /* Hybrid mode: run the transform on the GPU but rANS entropy on the CPU.
     * Measurements show GPU rANS decode is serial-per-stream and loses to the
     * CPU (cache + ILP), while the GPU wins the matmul-DCT transform — so the
     * hybrid split is often the fastest of the three execution targets. */
    bool hybrid;
} c2dv_accel;

static bool accel_active(const c2dv_accel *a)
{
    return a && (a->vk || a->mtl);
}

/* Batched kernels over n_tiles contiguous 128x128 float tiles. */
static void accel_dwt_inverse(c2dv_accel *a, float *tiles, uint32_t n,
                              bool baseline, uint32_t apply_levels)
{
    if (a->vk)  c2dv_gpu_dwt_inverse(a->vk, tiles, n,
                    baseline ? C2DV_GPU_DWT_53 : C2DV_GPU_DWT_97, apply_levels);
    else        c2dv_metal_dwt_inverse(a->mtl, tiles, n,
                    baseline ? C2DV_METAL_DWT_53 : C2DV_METAL_DWT_97, apply_levels);
}
static void accel_dwt_forward(c2dv_accel *a, float *tiles, uint32_t n, bool baseline)
{
    /* Metal backend is decode-only; forward DWT requires Vulkan. */
    if (a->vk) c2dv_gpu_dwt_forward(a->vk, tiles, n,
                   baseline ? C2DV_GPU_DWT_53 : C2DV_GPU_DWT_97);
}
/* DCT accel: GPU transforms in place (spatial coef layout); the spatial<->
 * block-sequential reorder + dead-zone quant is done on CPU around these (see
 * dct_quantize_from_spatial / dct_dequantize_to_spatial). */
static void accel_dct_inverse(c2dv_accel *a, float *tiles, uint32_t n)
{
    if (a->vk) c2dv_gpu_dct_inverse(a->vk, tiles, n);
    else       c2dv_metal_dct_inverse(a->mtl, tiles, n);
}
static void accel_dct_forward(c2dv_accel *a, float *tiles, uint32_t n)
{
    if (a->vk) c2dv_gpu_dct_forward(a->vk, tiles, n);
}
/* GPU-native configurable matmul-DCT (block size N). Metal is wired; Vulkan
 * shader is a follow-up (falls back to CPU when only Vulkan present). */
static bool accel_can_gpn(const c2dv_accel *a) { return a && (a->mtl || a->vk); }
[[maybe_unused]] static void accel_gpn_dct_inverse(c2dv_accel *a, float *tiles, uint32_t n, int N)
{
    if (a->mtl)     c2dv_metal_gpn_dct_inverse(a->mtl, tiles, n, (uint32_t)N);
    else if (a->vk) c2dv_gpu_gpn_dct_inverse(a->vk, tiles, n, (uint32_t)N);
}
[[maybe_unused]] static void accel_gpn_dct_forward(c2dv_accel *a, float *tiles, uint32_t n, int N)
{
    if (a->mtl) c2dv_metal_gpn_dct_forward(a->mtl, tiles, n, (uint32_t)N);
}
/* Fused scatter+dequant+iDCT over n tiles of layered int32 coef -> float tiles,
 * one command buffer + persistent buffers (Metal). */
static void accel_gpn_decode_fused(c2dv_accel *a, const int32_t *coef, uint32_t n,
                                   int N, uint32_t apply_layers, float qstep, float *out)
{
    if (a->mtl) {
        c2dv_metal_gpn_decode_fused(a->mtl, coef, n, (uint32_t)N,
                                    apply_layers, qstep, out);
    } else if (a->vk) {
        /* Vulkan: scatter (coef->spatial) then cooperative inverse matmul-DCT.
         * (No single-buffer UMA fused API; two dispatches over copied buffers.) */
        c2dv_gpu_gpn_scatter(a->vk, coef, out, n, (uint32_t)N, apply_layers, qstep);
        c2dv_gpu_gpn_dct_inverse(a->vk, out, n, (uint32_t)N);
    }
}
/* Zero-copy resident path (UMA): host pointer to the resident coef buffer, and
 * an in-place fused run returning the resident tiles pointer. */
static int32_t *accel_gpn_coef_ptr(c2dv_accel *a, uint32_t n)
{
    return a->mtl ? c2dv_metal_gpn_coef_ptr(a->mtl, n) : NULL;
}
static float *accel_gpn_run_fused(c2dv_accel *a, uint32_t n, int N,
                                  uint32_t apply_layers, float qstep)
{
    return a->mtl ? c2dv_metal_gpn_run_fused(a->mtl, n, (uint32_t)N, apply_layers, qstep) : NULL;
}
[[maybe_unused]] static void accel_dequantize(c2dv_accel *a, const int32_t *coef,
                             float *tiles, uint32_t n, uint32_t layout, float qstep)
{
    if (a->vk) c2dv_gpu_dequantize(a->vk, coef, tiles, n, layout, qstep);
    else       c2dv_metal_dequantize(a->mtl, coef, tiles, n, layout, qstep);
}
[[maybe_unused]] static void accel_quantize(c2dv_accel *a, const float *tiles,
                           int32_t *coef, uint32_t n, uint32_t layout, float qstep)
{
    if (a->vk) c2dv_gpu_quantize(a->vk, tiles, coef, n, layout, qstep);
}
/* Forward-capable accel (Vulkan) — encode needs forward transforms. */
static bool accel_can_encode(const c2dv_accel *a) { return a && a->vk; }

/* Frame-level batched rANS: the only granularity at which GPU rANS pays off
 * (one dispatch for all of a frame's layers, ~690x faster than per-layer). */
static bool accel_can_batch_rans(const c2dv_accel *a) { return accel_active(a); }
[[maybe_unused]] static size_t accel_rans_encode_batch(c2dv_accel *a, const int32_t *coef,
                                      size_t coef_count, const uint32_t *idesc,
                                      uint32_t n_layers, uint8_t *out,
                                      size_t out_cap, uint32_t *body_off,
                                      uint32_t *body_len)
{
    if (a->vk)
        return c2dv_gpu_rans_encode(a->vk, coef, coef_count, idesc, n_layers,
                                    out, out_cap, body_off, body_len);
    return c2dv_metal_rans_encode(a->mtl, coef, coef_count, idesc, n_layers,
                                  out, out_cap, body_off, body_len);
}
/* CPU batched rANS decode (hybrid path); defined after decode_coef_layer. */
static void cpu_rans_decode_batch(const uint8_t *bytes, const uint32_t *desc,
                                  const uint32_t *coef_off, uint32_t n_layers,
                                  int32_t *coef);

static void accel_rans_decode_batch(c2dv_accel *a, const uint8_t *bytes,
                                    size_t bytes_len, const uint32_t *desc,
                                    const uint32_t *coef_off, uint32_t n_layers,
                                    int32_t *coef, size_t coef_count)
{
    if (a->hybrid) {  /* GPU transform, CPU entropy */
        cpu_rans_decode_batch(bytes, desc, coef_off, n_layers, coef);
        return;
    }
    if (a->vk)
        c2dv_gpu_rans_decode(a->vk, bytes, bytes_len, desc, coef_off, n_layers,
                             coef, coef_count);
    else
        c2dv_metal_rans_decode(a->mtl, bytes, bytes_len, desc, coef_off, n_layers,
                               coef, coef_count);
}

/* Initialize the best available accelerator. Vulkan (forward+inverse transforms
 * + rANS) is preferred for both encode and decode. Metal provides inverse
 * transforms + rANS (both directions) — enough for full decode, and for encode
 * it still offloads rANS (the forward DWT/DCT stay on CPU, gated separately by
 * accel_can_encode). `need_forward` is retained for API clarity but Metal is now
 * accepted for the encoder too (it accelerates the encode rANS). */
static void accel_init(c2dv_accel *a, bool need_forward)
{
    (void)need_forward;
    a->vk = NULL;
    a->mtl = NULL;
    /* GPU offload is currently per-tile-dispatched, so its kernel-launch
     * overhead dominates and it loses to the parallel CPU path until the
     * frame-level batched path lands. Keep it opt-in via C2DV_GPU=1 so the fast
     * CPU path is the default; the GPU code stays available for batched use and
     * experimentation. */
    const char *env = getenv("C2DV_GPU");
    if (!env || env[0] == '0') return;
    /* C2DV_GPU=hybrid => GPU transform + CPU entropy (see c2dv_accel.hybrid). */
    a->hybrid = (strcmp(env, "hybrid") == 0 || strcmp(env, "2") == 0);
    if (c2dv_gpu_available()) {
        a->vk = c2dv_gpu_new();
        if (a->vk) return;
    }
    if (c2dv_metal_available()) {
        a->mtl = c2dv_metal_new();
    }
}

static void accel_destroy(c2dv_accel *a)
{
    if (a->vk)  { c2dv_gpu_free(a->vk);  a->vk = NULL; }
    if (a->mtl) { c2dv_metal_free(a->mtl); a->mtl = NULL; }
}

/* ========================================================================= */
/* §0  Scaffolding                                                           */
/* ========================================================================= */

#if defined(__GNUC__) || defined(__clang__)
#  define C2DV_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define C2DV_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define C2DV_NORETURN    __attribute__((noreturn))
#else
#  define C2DV_LIKELY(x)   (x)
#  define C2DV_UNLIKELY(x) (x)
#  define C2DV_NORETURN
#endif

static c2dv_panic_fn g_panic_hook = NULL;

void c2dv_set_panic_hook(c2dv_panic_fn fn) { g_panic_hook = fn; }

C2DV_NORETURN static void c2dv_panic(const char *file, int line, const char *msg)
{
    if (g_panic_hook) g_panic_hook(file, line, msg);
    abort();
}

#define C2DV_ASSERT(cond)                                                      \
    do {                                                                       \
        if (C2DV_UNLIKELY(!(cond))) c2dv_panic(__FILE__, __LINE__, #cond);     \
    } while (0)

/* Aligned allocation (freed with c2dv_free). */
static void *c2dv_alloc(size_t n)
{
    if (n == 0) n = 1;
    size_t padded = (n + (C2DV_ALIGN - 1)) & ~((size_t)C2DV_ALIGN - 1);
#if defined(_MSC_VER)
    void *p = _aligned_malloc(padded, C2DV_ALIGN);
#else
    void *p = NULL;
    if (posix_memalign(&p, C2DV_ALIGN, padded) != 0) p = NULL;
#endif
    C2DV_ASSERT(p != NULL);
    return p;
}

static void *c2dv_calloc(size_t n)
{
    void *p = c2dv_alloc(n);
    memset(p, 0, n);
    return p;
}

static void c2dv_free(void *p)
{
    if (!p) return;
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    free(p);
#endif
}

/* ---- little-endian byte I/O ---------------------------------------------- */

typedef struct c2dv_bw { /* byte writer */
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
    bool     overflow;
} c2dv_bw;

static void bw_init(c2dv_bw *w, uint8_t *buf, size_t cap)
{
    w->buf = buf;
    w->cap = cap;
    w->pos = 0;
    w->overflow = false;
}

static void bw_u8(c2dv_bw *w, uint8_t v)
{
    if (C2DV_UNLIKELY(w->pos + 1 > w->cap)) { w->overflow = true; return; }
    w->buf[w->pos++] = v;
}

static void bw_bytes(c2dv_bw *w, const uint8_t *src, size_t n)
{
    if (C2DV_UNLIKELY(w->pos + n > w->cap)) { w->overflow = true; return; }
    memcpy(w->buf + w->pos, src, n);
    w->pos += n;
}

static void bw_u16(c2dv_bw *w, uint16_t v)
{
    bw_u8(w, (uint8_t)(v & 0xff));
    bw_u8(w, (uint8_t)(v >> 8));
}

static void bw_u32(c2dv_bw *w, uint32_t v)
{
    bw_u8(w, (uint8_t)(v & 0xff));
    bw_u8(w, (uint8_t)((v >> 8) & 0xff));
    bw_u8(w, (uint8_t)((v >> 16) & 0xff));
    bw_u8(w, (uint8_t)((v >> 24) & 0xff));
}

static void bw_f32(c2dv_bw *w, float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    bw_u32(w, u);
}

/* LEB128 unsigned varint. */
static void bw_leb(c2dv_bw *w, uint64_t v)
{
    do {
        uint8_t b = (uint8_t)(v & 0x7f);
        v >>= 7;
        if (v) b |= 0x80;
        bw_u8(w, b);
    } while (v);
}

typedef struct c2dv_br { /* byte reader */
    const uint8_t *buf;
    size_t         len;
    size_t         pos;
} c2dv_br;

static void br_init(c2dv_br *r, const uint8_t *buf, size_t len)
{
    r->buf = buf;
    r->len = len;
    r->pos = 0;
}

static uint8_t br_u8(c2dv_br *r)
{
    C2DV_ASSERT(r->pos + 1 <= r->len);
    return r->buf[r->pos++];
}

static void br_bytes(c2dv_br *r, uint8_t *dst, size_t n)
{
    C2DV_ASSERT(r->pos + n <= r->len);
    memcpy(dst, r->buf + r->pos, n);
    r->pos += n;
}

static uint16_t br_u16(c2dv_br *r)
{
    uint16_t a = br_u8(r);
    uint16_t b = br_u8(r);
    return (uint16_t)(a | (b << 8));
}

static uint32_t br_u32(c2dv_br *r)
{
    uint32_t a = br_u8(r);
    uint32_t b = br_u8(r);
    uint32_t c = br_u8(r);
    uint32_t d = br_u8(r);
    return a | (b << 8) | (c << 16) | (d << 24);
}

static float br_f32(c2dv_br *r)
{
    uint32_t u = br_u32(r);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint64_t br_leb(c2dv_br *r)
{
    uint64_t v = 0;
    int shift = 0;
    for (;;) {
        uint8_t b = br_u8(r);
        v |= (uint64_t)(b & 0x7f) << shift;
        if (!(b & 0x80)) break;
        shift += 7;
        C2DV_ASSERT(shift < 64);
    }
    return v;
}

/* ========================================================================= */
/* §1  Interleaved rANS + frequency tables                                   */
/* ========================================================================= */

/* Static byte-renormalizing rANS, ryg-style, with N interleaved states for
 * instruction-level parallelism. 12-bit probability resolution. The encoder
 * writes bytes backwards; the decoder reads them forwards. Each tile (and each
 * LOD layer within a tile) is an independent stream so decode is embarrassingly
 * parallel and a lost tile is isolated. */

#define RANS_PROB_BITS  12u
#define RANS_M          (1u << RANS_PROB_BITS) /* freq table sums to 4096     */
#define RANS_MASK       (RANS_M - 1u)
#define RANS_L          (1u << 23)             /* renormalization lower bound */
#define RANS_NSTATES    4u                     /* interleave factor           */

/* Coefficient alphabet: 64 direct zigzag symbols + 1 escape. */
#define C2DV_ALPHABET   65u
#define C2DV_ESCAPE     64u

typedef struct rans_enc {
    uint32_t state[RANS_NSTATES];
    /* Encoder emits bytes from the high end of `buf` downward into `out` at
     * finish time; we stage them in a growable scratch written backward. */
    uint8_t *out;        /* scratch buffer (owned by caller / context)        */
    size_t   cap;        /* capacity of out                                   */
    size_t   pos;        /* number of bytes written so far (from the top)     */
    bool     overflow;
} rans_enc;

typedef struct rans_dec {
    uint32_t       state[RANS_NSTATES];
    const uint8_t *ptr;  /* forward read cursor                               */
    const uint8_t *end;
} rans_dec;

/* Per-symbol encode table entry. */
typedef struct rans_sym {
    uint32_t freq; /* frequency (out of RANS_M)  */
    uint32_t cum;  /* cumulative frequency       */
} rans_sym;

/* Decode lookup: RANS_M-entry slot -> symbol, plus per-symbol freq/cum. */
typedef struct rans_dtab {
    uint8_t  slot2sym[RANS_M];
    uint32_t freq[C2DV_ALPHABET];
    uint32_t cum[C2DV_ALPHABET];
} rans_dtab;

/* Normalize a histogram of `n` symbols to frequencies summing to RANS_M.
 * Every symbol with nonzero count gets freq >= 1. */
static void rans_normalize(const uint32_t *hist, uint32_t n, uint32_t *freq)
{
    uint64_t total = 0;
    for (uint32_t i = 0; i < n; i++) total += hist[i];
    if (total == 0) {
        /* Degenerate: put all mass on symbol 0. */
        for (uint32_t i = 0; i < n; i++) freq[i] = 0;
        freq[0] = RANS_M;
        return;
    }

    uint32_t sum = 0;
    uint32_t max_i = 0;
    uint32_t max_f = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (hist[i] == 0) { freq[i] = 0; continue; }
        /* Round-half-up scaling, floor of 1 for any nonzero symbol. */
        uint64_t f = ((uint64_t)hist[i] * RANS_M + total / 2) / total;
        if (f == 0) f = 1;
        if (f > RANS_M) f = RANS_M;
        freq[i] = (uint32_t)f;
        sum += freq[i];
        if (freq[i] > max_f) { max_f = freq[i]; max_i = i; }
    }
    /* Fold the surplus/deficit into the most frequent symbol. */
    if (sum != RANS_M) {
        int32_t diff = (int32_t)RANS_M - (int32_t)sum;
        /* Ensure we never drive a frequency below 1. */
        if ((int32_t)freq[max_i] + diff < 1) {
            /* Spread across symbols if the single fix would underflow. */
            int32_t need = diff;
            for (uint32_t i = 0; i < n && need != 0; i++) {
                if (freq[i] == 0) continue;
                int32_t can = need > 0 ? need : -(int32_t)(freq[i] - 1);
                freq[i] = (uint32_t)((int32_t)freq[i] + can);
                need -= can;
            }
            C2DV_ASSERT(need == 0);
        } else {
            freq[max_i] = (uint32_t)((int32_t)freq[max_i] + diff);
        }
    }
}

/* Build cumulative table from frequencies. */
static void rans_cum_from_freq(const uint32_t *freq, uint32_t n, rans_sym *sym)
{
    uint32_t c = 0;
    for (uint32_t i = 0; i < n; i++) {
        sym[i].freq = freq[i];
        sym[i].cum  = c;
        c += freq[i];
    }
    C2DV_ASSERT(c == RANS_M);
}

/* Build the decode lookup table from frequencies. */
static void rans_build_dtab(const uint32_t *freq, uint32_t n, rans_dtab *dt)
{
    uint32_t c = 0;
    for (uint32_t s = 0; s < n; s++) {
        dt->freq[s] = freq[s];
        dt->cum[s]  = c;
        for (uint32_t j = 0; j < freq[s]; j++) dt->slot2sym[c + j] = (uint8_t)s;
        c += freq[s];
    }
    C2DV_ASSERT(c == RANS_M);
}

/* ---- encoder ------------------------------------------------------------- */

static void rans_enc_init(rans_enc *e, uint8_t *scratch, size_t cap)
{
    for (uint32_t i = 0; i < RANS_NSTATES; i++) e->state[i] = RANS_L;
    e->out = scratch;
    e->cap = cap;
    e->pos = 0;
    e->overflow = false;
}

/* Emit one byte at the front (we build the stream backward, then reverse). */
static inline void rans_emit(rans_enc *e, uint8_t b)
{
    if (C2DV_UNLIKELY(e->pos + 1 > e->cap)) { e->overflow = true; return; }
    e->out[e->pos++] = b;
}

/* Encode symbols in REVERSE order (caller iterates the symbol array backward),
 * round-robin across the interleaved states. */
static inline void rans_encode_sym(rans_enc *e, uint32_t lane, const rans_sym *s)
{
    uint32_t freq = s->freq;
    uint32_t cum  = s->cum;
    uint32_t x    = e->state[lane];
    /* Renormalize: emit low bytes while x would overflow the slot. */
    uint32_t x_max = ((RANS_L >> RANS_PROB_BITS) << 8) * freq;
    while (x >= x_max) {
        rans_emit(e, (uint8_t)(x & 0xff));
        x >>= 8;
    }
    e->state[lane] = ((x / freq) << RANS_PROB_BITS) + (x % freq) + cum;
}

/* Flush the interleaved states (write final state words) and reverse the
 * staged bytes into the destination writer. Returns the byte length. */
static size_t rans_enc_finish(rans_enc *e, c2dv_bw *w)
{
    /* Flush states in reverse lane order so decode picks them up in order. */
    for (int lane = (int)RANS_NSTATES - 1; lane >= 0; lane--) {
        uint32_t x = e->state[lane];
        rans_emit(e, (uint8_t)(x & 0xff));
        rans_emit(e, (uint8_t)((x >> 8) & 0xff));
        rans_emit(e, (uint8_t)((x >> 16) & 0xff));
        rans_emit(e, (uint8_t)((x >> 24) & 0xff));
    }
    if (e->overflow) { w->overflow = true; return 0; }
    /* The staged bytes are in emit order; the decoder reads forward starting
     * from the final-state words, so reverse the whole staged region. */
    for (size_t i = 0; i < e->pos / 2; i++) {
        uint8_t t = e->out[i];
        e->out[i] = e->out[e->pos - 1 - i];
        e->out[e->pos - 1 - i] = t;
    }
    bw_bytes(w, e->out, e->pos);
    return e->pos;
}

/* ---- decoder ------------------------------------------------------------- */

static inline uint8_t rans_read(rans_dec *d)
{
    if (C2DV_LIKELY(d->ptr < d->end)) return *d->ptr++;
    return 0;
}

static void rans_dec_init(rans_dec *d, const uint8_t *buf, size_t len)
{
    d->ptr = buf;
    d->end = buf + len;
    /* Read the final-state words (written reversed by the encoder so they come
     * first in stream order), lane 0..N-1. */
    for (uint32_t lane = 0; lane < RANS_NSTATES; lane++) {
        uint32_t x = 0;
        x |= (uint32_t)rans_read(d) << 24;
        x |= (uint32_t)rans_read(d) << 16;
        x |= (uint32_t)rans_read(d) << 8;
        x |= (uint32_t)rans_read(d);
        d->state[lane] = x;
    }
}

[[maybe_unused]] static inline uint32_t rans_dec_get(rans_dec *d, uint32_t lane)
{
    return d->state[lane] & RANS_MASK;
}

static inline uint8_t rans_dec_advance(rans_dec *d, uint32_t lane,
                                       const rans_dtab *dt)
{
    uint32_t x    = d->state[lane];
    uint32_t slot = x & RANS_MASK;
    uint8_t  sym  = dt->slot2sym[slot];
    uint32_t freq = dt->freq[sym];
    uint32_t cum  = dt->cum[sym];
    x = freq * (x >> RANS_PROB_BITS) + slot - cum;
    /* Renormalize. */
    while (x < RANS_L) x = (x << 8) | rans_read(d);
    d->state[lane] = x;
    return sym;
}

/* ---- frequency-table (de)serialization ----------------------------------- */

/* Serialize a normalized freq table: count of nonzero entries, then
 * (symbol, freq-as-u16) pairs. (Tried LEB128-delta compaction — only 1-3% at
 * real operating points and it breaks the shared GPU rANS freq-table parsers;
 * the entropy is already near-optimal per the 98%-zeros/0.094-b/coef diagnostic,
 * so the RD lever is RDOQ/quant, not freq-table bytes. Kept the simple format.) */
static void rans_write_freqs(c2dv_bw *w, const uint32_t *freq, uint32_t n)
{
    uint32_t nz = 0;
    for (uint32_t i = 0; i < n; i++) if (freq[i]) nz++;
    bw_u8(w, (uint8_t)nz);
    for (uint32_t i = 0; i < n; i++) {
        if (!freq[i]) continue;
        bw_u8(w, (uint8_t)i);
        bw_u16(w, (uint16_t)freq[i]);
    }
}

static void rans_read_freqs(c2dv_br *r, uint32_t *freq, uint32_t n)
{
    memset(freq, 0, n * sizeof(uint32_t));
    uint32_t nz = br_u8(r);
    uint32_t sum = 0;
    for (uint32_t k = 0; k < nz; k++) {
        uint32_t i = br_u8(r);
        uint32_t f = br_u16(r);
        C2DV_ASSERT(i < n);
        freq[i] = f;
        sum += f;
    }
    C2DV_ASSERT(sum == RANS_M);
}

/* ---- 65-symbol coefficient mapping --------------------------------------- */

/* Zigzag a signed coefficient to unsigned. */
static inline uint32_t zigzag(int32_t v)
{
    return ((uint32_t)v << 1) ^ (uint32_t)(v >> 31);
}
static inline int32_t unzigzag(uint32_t z)
{
    return (int32_t)(z >> 1) ^ -(int32_t)(z & 1);
}

/* Map a signed quantized coefficient to (symbol, overflow). Symbols 0..63 are
 * direct zigzag values; values >= 64 use the escape symbol and stash the
 * overflow (zigzag - 64) as a LEB128 in a side stream. */
static inline uint8_t coef_to_symbol(int32_t v, uint32_t *overflow,
                                     bool *is_escape)
{
    uint32_t z = zigzag(v);
    if (z < C2DV_ESCAPE) { *is_escape = false; return (uint8_t)z; }
    *is_escape = true;
    *overflow = z - C2DV_ESCAPE;
    return (uint8_t)C2DV_ESCAPE;
}

static inline int32_t symbol_to_coef(uint8_t sym, uint32_t overflow)
{
    if (sym < C2DV_ESCAPE) return unzigzag(sym);
    return unzigzag(C2DV_ESCAPE + overflow);
}

/* ========================================================================= */
/* §2  Transforms & quantization                                             */
/* ========================================================================= */

/* CDF 9/7 irreversible lifting coefficients (JPEG2000 Annex F). Used for INTRA
 * tiles (smooth content). */
#define DWT_A (-1.586134342f)
#define DWT_B (-0.052980118f)
#define DWT_C ( 0.882911075f)
#define DWT_D ( 0.443506852f)
#define DWT_K ( 1.230174105f)

/* In-place 1D forward CDF 9/7 lifting on `n` samples (n even), stride 1.
 * Whole-sample symmetric extension at the boundaries. After lifting, the array
 * holds interleaved even (low) / odd (high) samples; caller packs Mallat-style. */
static void dwt97_fwd_1d(float *x, int n)
{
    if (n < 2) return;
#define X(i) x[(i) < 0 ? -(i) : ((i) >= n ? 2 * n - 2 - (i) : (i))]
    /* predict 1 */
    for (int i = 1; i < n - 1; i += 2) x[i] += DWT_A * (x[i - 1] + x[i + 1]);
    x[n - 1] += (n & 1) ? 0.0f : 2.0f * DWT_A * x[n - 2];
    /* update 1 */
    for (int i = 2; i < n; i += 2) x[i] += DWT_B * (x[i - 1] + x[i + 1 < n ? i + 1 : n - 2]);
    x[0] += 2.0f * DWT_B * x[1];
    /* predict 2 */
    for (int i = 1; i < n - 1; i += 2) x[i] += DWT_C * (x[i - 1] + x[i + 1]);
    x[n - 1] += (n & 1) ? 0.0f : 2.0f * DWT_C * x[n - 2];
    /* update 2 */
    for (int i = 2; i < n; i += 2) x[i] += DWT_D * (x[i - 1] + x[i + 1 < n ? i + 1 : n - 2]);
    x[0] += 2.0f * DWT_D * x[1];
    /* scaling */
    for (int i = 0; i < n; i += 2) x[i] *= (1.0f / DWT_K);
    for (int i = 1; i < n; i += 2) x[i] *= DWT_K;
#undef X
}

/* In-place 1D inverse CDF 9/7 lifting (exact inverse of dwt97_fwd_1d). */
static void dwt97_inv_1d(float *x, int n)
{
    if (n < 2) return;
    /* undo scaling */
    for (int i = 0; i < n; i += 2) x[i] *= DWT_K;
    for (int i = 1; i < n; i += 2) x[i] *= (1.0f / DWT_K);
    /* undo update 2 */
    x[0] -= 2.0f * DWT_D * x[1];
    for (int i = 2; i < n; i += 2) x[i] -= DWT_D * (x[i - 1] + x[i + 1 < n ? i + 1 : n - 2]);
    /* undo predict 2 */
    x[n - 1] -= (n & 1) ? 0.0f : 2.0f * DWT_C * x[n - 2];
    for (int i = 1; i < n - 1; i += 2) x[i] -= DWT_C * (x[i - 1] + x[i + 1]);
    /* undo update 1 */
    x[0] -= 2.0f * DWT_B * x[1];
    for (int i = 2; i < n; i += 2) x[i] -= DWT_B * (x[i - 1] + x[i + 1 < n ? i + 1 : n - 2]);
    /* undo predict 1 */
    x[n - 1] -= (n & 1) ? 0.0f : 2.0f * DWT_A * x[n - 2];
    for (int i = 1; i < n - 1; i += 2) x[i] -= DWT_A * (x[i - 1] + x[i + 1]);
}

/* Deinterleave even/odd into low half | high half (Mallat layout) for `n`. */
static void mallat_pack(float *dst, const float *x, int n, float *tmp)
{
    int h = n / 2;
    for (int i = 0; i < h; i++) {
        tmp[i]     = x[2 * i];     /* low  */
        tmp[h + i] = x[2 * i + 1]; /* high */
    }
    memcpy(dst, tmp, (size_t)n * sizeof(float));
}

/* Re-interleave low half | high half back into even/odd for inverse. */
static void mallat_unpack(float *dst, const float *x, int n, float *tmp)
{
    int h = n / 2;
    for (int i = 0; i < h; i++) {
        tmp[2 * i]     = x[i];
        tmp[2 * i + 1] = x[h + i];
    }
    memcpy(dst, tmp, (size_t)n * sizeof(float));
}

/* Forward 2D DWT on a `side`x`side` plane, `levels` levels, in place.
 * Produces the standard Mallat subband layout. scratch must hold >= side floats
 * (row buffer) and tmp >= side floats. */
static void dwt97_fwd_2d(float *plane, int side, int levels)
{
    /* Thread-local scratch (side <= tile side) — avoids a malloc/free pair per
     * tile per DWT call (was ~512 allocs/frame). */
    static _Thread_local float row[C2DV_TILE_SIDE];
    static _Thread_local float tmp[C2DV_TILE_SIDE];
    int s = side;
    for (int lvl = 0; lvl < levels; lvl++) {
        /* rows */
        for (int y = 0; y < s; y++) {
            float *r = plane + (size_t)y * side;
            dwt97_fwd_1d(r, s);
            mallat_pack(r, r, s, tmp);
        }
        /* columns */
        for (int x = 0; x < s; x++) {
            for (int y = 0; y < s; y++) row[y] = plane[(size_t)y * side + x];
            dwt97_fwd_1d(row, s);
            mallat_pack(row, row, s, tmp);
            for (int y = 0; y < s; y++) plane[(size_t)y * side + x] = row[y];
        }
        s /= 2;
    }
}

/* Inverse 2D DWT. `apply_levels` <= `levels` inverts only the coarse levels for
 * LOD decode; the result is a (side >> (levels-apply_levels)) low-res image in
 * the top-left when apply_levels < levels. For full reconstruction pass
 * apply_levels == levels. */
static void dwt97_inv_2d(float *plane, int side, int levels, int apply_levels)
{
    static _Thread_local float row[C2DV_TILE_SIDE];
    static _Thread_local float tmp[C2DV_TILE_SIDE];
    /* Smallest subband side at full depth. */
    int s = side >> levels;
    /* Invert from the coarsest level outward. */
    for (int lvl = 0; lvl < apply_levels; lvl++) {
        int s2 = s * 2;
        /* columns */
        for (int x = 0; x < s2; x++) {
            for (int y = 0; y < s2; y++) row[y] = plane[(size_t)y * side + x];
            mallat_unpack(row, row, s2, tmp);
            dwt97_inv_1d(row, s2);
            for (int y = 0; y < s2; y++) plane[(size_t)y * side + x] = row[y];
        }
        /* rows */
        for (int y = 0; y < s2; y++) {
            float *r = plane + (size_t)y * side;
            mallat_unpack(r, r, s2, tmp);
            dwt97_inv_1d(r, s2);
        }
        s = s2;
    }
}

/* ---- 5/3 reversible integer lifting (BASELINE profile) ------------------- */

/* Operates on int32 samples held in a float array (values are integral). */
static void dwt53_fwd_1d(float *x, int n)
{
    if (n < 2) return;
    for (int i = 1; i < n - 1; i += 2)
        x[i] -= floorf((x[i - 1] + x[i + 1]) * 0.5f);
    if (!(n & 1)) x[n - 1] -= floorf((float)x[n - 2]);
    x[0] += floorf((x[1] * 2.0f + 2.0f) * 0.25f);
    for (int i = 2; i < n; i += 2)
        x[i] += floorf((x[i - 1] + x[i + 1 < n ? i + 1 : n - 2] + 2.0f) * 0.25f);
}

static void dwt53_inv_1d(float *x, int n)
{
    if (n < 2) return;
    x[0] -= floorf((x[1] * 2.0f + 2.0f) * 0.25f);
    for (int i = 2; i < n; i += 2)
        x[i] -= floorf((x[i - 1] + x[i + 1 < n ? i + 1 : n - 2] + 2.0f) * 0.25f);
    for (int i = 1; i < n - 1; i += 2)
        x[i] += floorf((x[i - 1] + x[i + 1]) * 0.5f);
    if (!(n & 1)) x[n - 1] += floorf((float)x[n - 2]);
}

static void dwt53_fwd_2d(float *plane, int side, int levels)
{
    static _Thread_local float row[C2DV_TILE_SIDE];
    static _Thread_local float tmp[C2DV_TILE_SIDE];
    int s = side;
    for (int lvl = 0; lvl < levels; lvl++) {
        for (int y = 0; y < s; y++) {
            float *r = plane + (size_t)y * side;
            dwt53_fwd_1d(r, s);
            mallat_pack(r, r, s, tmp);
        }
        for (int x = 0; x < s; x++) {
            for (int y = 0; y < s; y++) row[y] = plane[(size_t)y * side + x];
            dwt53_fwd_1d(row, s);
            mallat_pack(row, row, s, tmp);
            for (int y = 0; y < s; y++) plane[(size_t)y * side + x] = row[y];
        }
        s /= 2;
    }
}

static void dwt53_inv_2d(float *plane, int side, int levels, int apply_levels)
{
    static _Thread_local float row[C2DV_TILE_SIDE];
    static _Thread_local float tmp[C2DV_TILE_SIDE];
    int s = side >> levels;
    for (int lvl = 0; lvl < apply_levels; lvl++) {
        int s2 = s * 2;
        for (int x = 0; x < s2; x++) {
            for (int y = 0; y < s2; y++) row[y] = plane[(size_t)y * side + x];
            mallat_unpack(row, row, s2, tmp);
            dwt53_inv_1d(row, s2);
            for (int y = 0; y < s2; y++) plane[(size_t)y * side + x] = row[y];
        }
        for (int y = 0; y < s2; y++) {
            float *r = plane + (size_t)y * side;
            mallat_unpack(r, r, s2, tmp);
            dwt53_inv_1d(r, s2);
        }
        s = s2;
    }
}

/* ---- 8x8 DCT-II (separable, float) for DELTA/INTER residuals ------------- */

static float g_dct_c[C2DV_DCT_SIZE][C2DV_DCT_SIZE];
static bool  g_dct_ready = false;

static void dct_init(void)
{
    if (g_dct_ready) return;
    const int N = C2DV_DCT_SIZE;
    for (int k = 0; k < N; k++) {
        float ck = (k == 0) ? sqrtf(1.0f / N) : sqrtf(2.0f / N);
        for (int n = 0; n < N; n++)
            g_dct_c[k][n] = ck * cosf((float)M_PI * (2 * n + 1) * k / (2 * N));
    }
    g_dct_ready = true;
}

/* Forward 8x8 DCT of `blk` (row-major) into `out`. */
static void dct8_fwd(const float *blk, float *out)
{
    const int N = C2DV_DCT_SIZE;
    float tmp[C2DV_DCT_SIZE * C2DV_DCT_SIZE];
    /* rows */
    for (int y = 0; y < N; y++)
        for (int u = 0; u < N; u++) {
            float s = 0.0f;
            for (int x = 0; x < N; x++) s += blk[y * N + x] * g_dct_c[u][x];
            tmp[y * N + u] = s;
        }
    /* columns */
    for (int u = 0; u < N; u++)
        for (int v = 0; v < N; v++) {
            float s = 0.0f;
            for (int y = 0; y < N; y++) s += tmp[y * N + u] * g_dct_c[v][y];
            out[v * N + u] = s;
        }
}

static void dct8_inv(const float *coef, float *out)
{
    const int N = C2DV_DCT_SIZE;
    float tmp[C2DV_DCT_SIZE * C2DV_DCT_SIZE];
    for (int u = 0; u < N; u++)
        for (int y = 0; y < N; y++) {
            float s = 0.0f;
            for (int v = 0; v < N; v++) s += coef[v * N + u] * g_dct_c[v][y];
            tmp[y * N + u] = s;
        }
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            float s = 0.0f;
            for (int u = 0; u < N; u++) s += tmp[y * N + u] * g_dct_c[u][x];
            out[y * N + x] = s;
        }
}

/* ---- configurable matmul-DCT (GPU-native profile) ------------------------ *
 * The GPU-native profile transforms each tile as a grid of NxN DCT blocks with
 * N in {8,16,32}, expressed as two GEMMs (separable Dᵀ·X·D forward, D·C·Dᵀ
 * inverse). No serial recurrence (unlike lifting DWT), so it fills GPU ALUs and
 * CPU SIMD lanes alike. Same math as dct8_* above, generalized over N. The
 * basis matrices for all three sizes are precomputed once.                    */

#define GPN_NSIZES 3
static const int g_gpn_sizes[GPN_NSIZES] = { 8, 16, 32 };
static float g_gpn_basis[GPN_NSIZES][32 * 32];  /* row k = DCT-II basis vector k */
static float g_gpn_basisT[GPN_NSIZES][32 * 32]; /* transpose: row n = column n   */
static bool  g_gpn_ready = false;

static void gpn_dct_init(void)
{
    if (g_gpn_ready) return;
    for (int si = 0; si < GPN_NSIZES; si++) {
        int N = g_gpn_sizes[si];
        for (int k = 0; k < N; k++) {
            float ck = (k == 0) ? sqrtf(1.0f / N) : sqrtf(2.0f / N);
            for (int n = 0; n < N; n++)
                g_gpn_basis[si][k * N + n] =
                    ck * cosf((float)M_PI * (2 * n + 1) * k / (2 * N));
        }
        for (int k = 0; k < N; k++)            /* precompute Dᵀ for unit-stride FMA */
            for (int n = 0; n < N; n++)
                g_gpn_basisT[si][n * N + k] = g_gpn_basis[si][k * N + n];
    }
    g_gpn_ready = true;
}

/* Map a block-size N to its index into g_gpn_basis (N must be 8/16/32). */
static int gpn_size_index(int N)
{
    switch (N) { case 8: return 0; case 16: return 1; case 32: return 2; }
    C2DV_ASSERT(0 && "bad GPU-native DCT block size");
    return 1;
}

/* Forward NxN DCT of one row-major block `blk` into `out`: out = Dᵀ·blk·D.
 * Rowwise-FMA accumulation with the precomputed transpose so both passes are
 * unit-stride (the compiler auto-vectorizes to NEON) — ~2.3x vs the naive
 * strided matmul, and bit-identical. */
static void gpn_dct_fwd_block(const float *blk, float *out, int N, int si)
{
    const float *D = g_gpn_basis[si], *DT = g_gpn_basisT[si];
    float tmp[32 * 32];
    /* pass1: tmp[y][u] = sum_x blk[y][x]·D[u][x] = sum_x blk[y][x]·DT[x][u] */
    for (int y = 0; y < N; y++) {
        float acc[32]; for (int u = 0; u < N; u++) acc[u] = 0.0f;
        const float *br = blk + y * N;
        for (int x = 0; x < N; x++) { float b = br[x]; const float *dr = DT + x * N;
            for (int u = 0; u < N; u++) acc[u] += b * dr[u]; }
        for (int u = 0; u < N; u++) tmp[y * N + u] = acc[u];
    }
    /* pass2: out[v][u] = sum_y D[v][y]·tmp[y][u] */
    for (int v = 0; v < N; v++) {
        float acc[32]; for (int u = 0; u < N; u++) acc[u] = 0.0f;
        const float *dv = D + v * N;
        for (int y = 0; y < N; y++) { float d = dv[y]; const float *tr = tmp + y * N;
            for (int u = 0; u < N; u++) acc[u] += d * tr[u]; }
        for (int u = 0; u < N; u++) out[v * N + u] = acc[u];
    }
}

/* Inverse NxN DCT of one block `coef` into `out`. Exact inverse of the above. */
static void gpn_dct_inv_block(const float *coef, float *out, int N, int si)
{
    const float *D = g_gpn_basis[si], *DT = g_gpn_basisT[si];
    float tmp[32 * 32];
    /* pass1: tmp[y][u] = sum_v coef[v][u]·D[v][y] = sum_v DT[y][v]... accumulate
     * over v: tmp[y row built from] — do it rowwise in u via coef rows. */
    for (int y = 0; y < N; y++) {
        float acc[32]; for (int u = 0; u < N; u++) acc[u] = 0.0f;
        const float *dty = DT + y * N;      /* DT[y][v] = D[v][y] */
        for (int v = 0; v < N; v++) { float d = dty[v]; const float *cr = coef + v * N;
            for (int u = 0; u < N; u++) acc[u] += d * cr[u]; }
        for (int u = 0; u < N; u++) tmp[y * N + u] = acc[u];
    }
    /* pass2: out[y][x] = sum_u tmp[y][u]·D[u][x] */
    for (int y = 0; y < N; y++) {
        float acc[32]; for (int x = 0; x < N; x++) acc[x] = 0.0f;
        const float *tr = tmp + y * N;
        for (int u = 0; u < N; u++) { float t = tr[u]; const float *dr = D + u * N;
            for (int x = 0; x < N; x++) acc[x] += t * dr[x]; }
        for (int x = 0; x < N; x++) out[y * N + x] = acc[x];
    }
}

/* NOTE: tried a naive boundary-lifting "lapped transform" (3-step lifting
 * rotation on the 2 samples straddling each block boundary). MEASURED: it
 * roughly DOUBLED bitrate at lower PSNR (q50 gpn-N16: 1.685bpp/36.85dB ->
 * 3.561bpp/35.57dB) — a naive boundary butterfly ADDS high-frequency energy
 * rather than decorrelating it; a correct LOT/TDLT/POT needs a properly designed
 * orthogonal pre-filter matrix with >1-sample overlap, not guessed lifting
 * coefficients. Removed. The 9/7 wavelet (MAIN profile) remains the RD leader for
 * quality; gpn block-DCT is the speed/GPU profile and its blocking is inherent. */

/* Forward-transform a TILE_SIDE x TILE_SIDE plane block-by-block at size N,
 * in place. Coefficients are left in block-raster order (block row-major within
 * the tile, coefficients row-major within each block) — the layout the slotted
 * rANS and the Metal kernel both expect. */
static void gpn_dct_fwd_tile(float *plane, int N)
{
    gpn_dct_init();
    int si = gpn_size_index(N);
    const int side = (int)C2DV_TILE_SIDE;
    float blk[32 * 32], out[32 * 32];
    for (int by = 0; by < side; by += N)
        for (int bx = 0; bx < side; bx += N) {
            for (int y = 0; y < N; y++)
                for (int x = 0; x < N; x++)
                    blk[y * N + x] = plane[(by + y) * side + (bx + x)];
            gpn_dct_fwd_block(blk, out, N, si);
            for (int y = 0; y < N; y++)
                for (int x = 0; x < N; x++)
                    plane[(by + y) * side + (bx + x)] = out[y * N + x];
        }
}

static void gpn_dct_inv_tile(float *plane, int N)
{
    gpn_dct_init();
    int si = gpn_size_index(N);
    const int side = (int)C2DV_TILE_SIDE;
    float blk[32 * 32], out[32 * 32];
    for (int by = 0; by < side; by += N)
        for (int bx = 0; bx < side; bx += N) {
            for (int y = 0; y < N; y++)
                for (int x = 0; x < N; x++)
                    blk[y * N + x] = plane[(by + y) * side + (bx + x)];
            gpn_dct_inv_block(blk, out, N, si);
            for (int y = 0; y < N; y++)
                for (int x = 0; x < N; x++)
                    plane[(by + y) * side + (bx + x)] = out[y * N + x];
        }
}

#ifdef C2DV_HAVE_ACCELERATE
/* Batched matmul-DCT over n_tiles contiguous 128x128 planes via Accelerate's
 * cblas_sgemm, which dispatches to the Apple matrix coprocessor (private AMX on
 * M1-M3, SME on M4) automatically. Both separable passes run as ONE big GEMM
 * each (N x N*totalblocks) so the matrix unit is fed large matrices — measured
 * ~2.1x vs the scalar per-block transform. `inverse` selects fwd/inv.
 *
 * Per block b: inv X[b]=Dᵀ·C[b]·D ; fwd Y[b]=D·C[b]·Dᵀ. We realize each via two
 * "Dᵀ · (column-packed blocks)" GEMMs with a transpose-repack between, matching
 * gpn_dct_{inv,fwd}_block bit-for-bit (same float order). */
static void gpn_dct_batched_blas(float *tiles, int n_tiles, int N, bool inverse)
{
    gpn_dct_init();
    int si = gpn_size_index(N);
    const float *Db = g_gpn_basis[si];            /* row k = basis vector k */
    const int side = (int)C2DV_TILE_SIDE;
    int bpr = side / N;
    long tb = (long)(bpr * bpr);                  /* blocks per tile */
    long total = (long)n_tiles * tb;              /* total blocks */
    long cols = total * N;

    /* For the forward transform the two passes use D (not Dᵀ): fwd block does
     * t[y][u]=sum_x in[y][x]D[u][x] then out[v][u]=sum_y t[y][u]D[v][y]. Express
     * both as one GEMM form by choosing the transpose flag. We build column-
     * packed blocks and multiply by the basis; the exact (trans?) flags below
     * reproduce gpn_dct_{inv,fwd}_block. */
    float *A = c2dv_alloc((size_t)N * cols * sizeof(float)); /* column-packed in */
    float *B = c2dv_alloc((size_t)N * cols * sizeof(float)); /* GEMM out */

    /* ---- pass 1 (column transform) ---- */
    /* pack: A[i, blk*N+j] = block[i][j] (block coefs read from the tile plane) */
    for (int t = 0; t < n_tiles; t++) {
        const float *plane = tiles + (size_t)t * side * side;
        for (int by = 0, blk = (int)(t*tb); by < side; by += N)
            for (int bx = 0; bx < side; bx += N, blk++)
                for (int i = 0; i < N; i++)
                    for (int j = 0; j < N; j++)
                        A[(size_t)i*cols + (size_t)blk*N + j] = plane[(by+i)*side + (bx+j)];
    }
    /* inv pass1: T = Dᵀ·A ; fwd pass1: T = D·A  (CblasNoTrans on D for fwd) */
    cblas_sgemm(CblasRowMajor, inverse ? CblasTrans : CblasNoTrans, CblasNoTrans,
                N, (int)cols, N, 1.0f, Db, N, A, (int)cols, 0.0f, B, (int)cols);
    /* ---- pass 2 (row transform): repack Bᵀ-per-block then GEMM again ---- */
    for (long blk = 0; blk < total; blk++)
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                A[(size_t)i*cols + blk*N + j] = B[(size_t)j*cols + blk*N + i];
    cblas_sgemm(CblasRowMajor, inverse ? CblasTrans : CblasNoTrans, CblasNoTrans,
                N, (int)cols, N, 1.0f, Db, N, A, (int)cols, 0.0f, B, (int)cols);
    /* unpack with transpose back into the tile planes */
    for (int t = 0; t < n_tiles; t++) {
        float *plane = tiles + (size_t)t * side * side;
        for (int by = 0, blk = (int)(t*tb); by < side; by += N)
            for (int bx = 0; bx < side; bx += N, blk++)
                for (int i = 0; i < N; i++)
                    for (int j = 0; j < N; j++)
                        plane[(by+i)*side + (bx+j)] = B[(size_t)j*cols + (size_t)blk*N + i];
    }
    c2dv_free(A); c2dv_free(B);
}
#endif /* C2DV_HAVE_ACCELERATE */

/* ---- dead-zone quantization ---------------------------------------------- */

/* AV2-style exponential QStep: doubles every 24 q-index steps. */
static float qstep_from_index(int q_index)
{
    return 0.5f * powf(2.0f, (float)q_index / 24.0f);
}

/* Quantize one coefficient with a dead-zone (URQ-DZ). */
static inline int32_t quantize_one(float v, float step)
{
    float inv = 1.0f / step;
    int32_t s = (v < 0.0f) ? -1 : 1;
    int32_t m = (int32_t)(fabsf(v) * inv); /* truncation => dead zone of width step */
    return s * m;
}

/* Rate-distortion-optimized quantize of one coefficient. Plain quantize_one
 * rounds toward zero (dead-zone); RDOQ instead picks the level m in {0, mlo,
 * mlo+1} that minimizes D + lambda*R, where D is the squared reconstruction
 * error (matching dequantize_one's +0.375 centroid) and R is a cheap bit-rate
 * proxy for the symbol. Encoder-only: the decoder is unchanged. lambda scales
 * with step^2 (standard high-rate RDO relation). Returns the signed level. */
static inline int32_t quantize_one_rdoq(float v, float step, float lambda)
{
    float a = fabsf(v);
    int32_t mlo = (int32_t)(a / step);          /* round-toward-zero level */
    int32_t sgn = (v < 0.0f) ? -1 : 1;
    /* Rate proxy (bits): 0 is cheap; a nonzero level costs a significance bit
     * plus ~log2 of its magnitude (zigzag/escape grow with level). */
    float lam = lambda * step * step;
    float best_cost = 1e30f; int32_t best_m = 0;
    for (int32_t m = (mlo > 0 ? mlo - 1 : 0); m <= mlo + 1; m++) {
        float recon = (m == 0) ? 0.0f : ((float)m + 0.375f) * step;
        float d = a - recon; d = d * d;
        float r = (m == 0) ? 0.0f : (1.5f + log2f((float)m + 1.0f));
        float cost = d + lam * r;
        if (cost < best_cost) { best_cost = cost; best_m = m; }
    }
    return sgn * best_m;
}

/* Dequantize with Laplacian-centroid reconstruction bias. */
static inline float dequantize_one(int32_t q, float step)
{
    if (q == 0) return 0.0f;
    float s = (q < 0) ? -1.0f : 1.0f;
    return s * ((float)(q < 0 ? -q : q) + 0.375f) * step;
}

/* CSF-weighted per-subband quantizer multiplier for the 16-subband layout.
 * subband index: 0 = LL; then per level L (coarse->fine) HL,LH,HH. */
static float subband_weight(int subband)
{
    if (subband == 0) return 0.12f; /* LL: protect heavily */
    int idx   = subband - 1;        /* 0..14 */
    int level = 5 - (idx / 3);      /* 5..1 (coarse->fine) */
    int kind  = idx % 3;            /* 0=HL,1=LH,2=HH */
    float base = powf((float)(1 << (5 - level)), 0.9f);
    if (kind == 2) base *= 2.3f;    /* HH less perceptually important */
    return base;
}

/* ========================================================================= */
/* §3  Color: pixel format <-> internal planar YCoCg (float)                 */
/* ========================================================================= */

/* Internal representation: up to C2DV_MAX_CHANNELS float planes at full frame
 * resolution. Channel 0 = Y (or luma/gray), 1 = Co, 2 = Cg, 3 = A. Chroma is
 * carried full-res internally; 4:2:0 inputs are upsampled on ingest and the
 * encoder may choose to subsample per-tile in the transform stage. */

typedef struct c2dv_planes {
    float   *plane[C2DV_MAX_CHANNELS];
    uint32_t n_channels;
    uint32_t width, height;
} c2dv_planes;

static void planes_alloc(c2dv_planes *p, uint32_t w, uint32_t h, uint32_t nch)
{
    p->width = w;
    p->height = h;
    p->n_channels = nch;
    for (uint32_t c = 0; c < C2DV_MAX_CHANNELS; c++)
        p->plane[c] = (c < nch) ? c2dv_calloc((size_t)w * h * sizeof(float))
                                : NULL;
}

static void planes_free(c2dv_planes *p)
{
    for (uint32_t c = 0; c < C2DV_MAX_CHANNELS; c++) {
        c2dv_free(p->plane[c]);
        p->plane[c] = NULL;
    }
}

static uint32_t pixfmt_channels(c2dv_pixfmt f)
{
    switch (f) {
        case C2DV_FMT_RGBA8:  return 4;
        case C2DV_FMT_RGB8:   return 3;
        case C2DV_FMT_RGB10:  return 3;
        case C2DV_FMT_YUV420: return 3;
        case C2DV_FMT_YUV444: return 3;
        case C2DV_FMT_GRAY8:  return 1;
        default:              return 3;
    }
}

/* Reversible YCoCg-R forward (per pixel). */
static inline void rgb_to_ycocg(float r, float g, float b,
                                float *y, float *co, float *cg)
{
    float Co = r - b;
    float t  = b + 0.5f * Co;
    float Cg = g - t;
    *y  = t + 0.5f * Cg;
    *co = Co;
    *cg = Cg;
}

static inline void ycocg_to_rgb(float y, float co, float cg,
                                float *r, float *g, float *b)
{
    float t = y - 0.5f * cg;
    *g = cg + t;
    *b = t - 0.5f * co;
    *r = *b + co;
}

/* Ingest interleaved/planar pixels into float YCoCg planes. */
static void planes_from_pixels(c2dv_planes *p, const void *pixels,
                               c2dv_pixfmt fmt, uint32_t w, uint32_t h,
                               bool use_ycocg)
{
    uint32_t n = w * h;
    switch (fmt) {
        case C2DV_FMT_RGBA8:
        case C2DV_FMT_RGB8: {
            const uint8_t *px = pixels;
            uint32_t stride = (fmt == C2DV_FMT_RGBA8) ? 4 : 3;
            float *p0 = p->plane[0], *p1 = p->plane[1], *p2 = p->plane[2];
            float *p3 = (p->n_channels == 4) ? p->plane[3] : NULL;
            #if defined(C2DV_HAVE_OPENMP)
            #pragma omp parallel for schedule(static)
            #endif
            for (uint32_t i = 0; i < n; i++) {
                float r = px[i * stride + 0];
                float g = px[i * stride + 1];
                float b = px[i * stride + 2];
                if (use_ycocg) rgb_to_ycocg(r, g, b, &p0[i], &p1[i], &p2[i]);
                else { p0[i] = r; p1[i] = g; p2[i] = b; }
                if (p3) p3[i] = (stride == 4) ? px[i * stride + 3] : 255.0f;
            }
            break;
        }
        case C2DV_FMT_RGB10: {
            const uint16_t *px = pixels;
            for (uint32_t i = 0; i < n; i++) {
                float r = px[i * 3 + 0];
                float g = px[i * 3 + 1];
                float b = px[i * 3 + 2];
                if (use_ycocg)
                    rgb_to_ycocg(r, g, b, &p->plane[0][i], &p->plane[1][i],
                                 &p->plane[2][i]);
                else { p->plane[0][i] = r; p->plane[1][i] = g; p->plane[2][i] = b; }
            }
            break;
        }
        case C2DV_FMT_YUV444: {
            const uint8_t *Y = pixels;
            const uint8_t *U = Y + n;
            const uint8_t *V = U + n;
            /* Treat YUV as already-decorrelated: map directly to Y/Co/Cg slots
             * (no further color transform). */
            for (uint32_t i = 0; i < n; i++) {
                p->plane[0][i] = Y[i];
                p->plane[1][i] = (float)U[i] - 128.0f;
                p->plane[2][i] = (float)V[i] - 128.0f;
            }
            break;
        }
        case C2DV_FMT_YUV420: {
            const uint8_t *Y = pixels;
            uint32_t cw = (w + 1) / 2, ch = (h + 1) / 2;
            const uint8_t *U = Y + n;
            const uint8_t *V = U + (size_t)cw * ch;
            for (uint32_t y = 0; y < h; y++)
                for (uint32_t x = 0; x < w; x++) {
                    uint32_t i = y * w + x;
                    uint32_t ci = (y / 2) * cw + (x / 2);
                    p->plane[0][i] = Y[i];
                    p->plane[1][i] = (float)U[ci] - 128.0f;
                    p->plane[2][i] = (float)V[ci] - 128.0f;
                }
            break;
        }
        case C2DV_FMT_GRAY8: {
            const uint8_t *px = pixels;
            for (uint32_t i = 0; i < n; i++) p->plane[0][i] = px[i];
            break;
        }
        default:
            C2DV_ASSERT(false);
    }
}

static inline float clampf(float v, float lo, float hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

/* Emit reconstructed float YCoCg planes back to the requested pixel format. */
static void planes_to_pixels(const c2dv_planes *p, void *out, c2dv_pixfmt fmt,
                             uint32_t w, uint32_t h, bool use_ycocg,
                             uint8_t bit_depth)
{
    uint32_t n = w * h;
    float maxv = (float)((1u << bit_depth) - 1u);
    switch (fmt) {
        case C2DV_FMT_RGBA8:
        case C2DV_FMT_RGB8: {
            uint8_t *px = out;
            uint32_t stride = (fmt == C2DV_FMT_RGBA8) ? 4 : 3;
            const float *p0 = p->plane[0], *p1 = p->plane[1], *p2 = p->plane[2], *p3 = p->plane[3];
            #if defined(C2DV_HAVE_OPENMP)
            #pragma omp parallel for schedule(static)
            #endif
            for (uint32_t i = 0; i < n; i++) {
                float r, g, b;
                if (use_ycocg) ycocg_to_rgb(p0[i], p1[i], p2[i], &r, &g, &b);
                else { r = p0[i]; g = p1[i]; b = p2[i]; }
                px[i * stride + 0] = (uint8_t)(clampf(r, 0, maxv) + 0.5f);
                px[i * stride + 1] = (uint8_t)(clampf(g, 0, maxv) + 0.5f);
                px[i * stride + 2] = (uint8_t)(clampf(b, 0, maxv) + 0.5f);
                if (stride == 4)
                    px[i * stride + 3] = p3 ? (uint8_t)(clampf(p3[i], 0, maxv) + 0.5f) : 255;
            }
            break;
        }
        case C2DV_FMT_RGB10: {
            uint16_t *px = out;
            for (uint32_t i = 0; i < n; i++) {
                float r, g, b;
                if (use_ycocg)
                    ycocg_to_rgb(p->plane[0][i], p->plane[1][i], p->plane[2][i],
                                 &r, &g, &b);
                else { r = p->plane[0][i]; g = p->plane[1][i]; b = p->plane[2][i]; }
                px[i * 3 + 0] = (uint16_t)(clampf(r, 0, maxv) + 0.5f);
                px[i * 3 + 1] = (uint16_t)(clampf(g, 0, maxv) + 0.5f);
                px[i * 3 + 2] = (uint16_t)(clampf(b, 0, maxv) + 0.5f);
            }
            break;
        }
        case C2DV_FMT_YUV444: {
            uint8_t *Y = out, *U = Y + n, *V = U + n;
            for (uint32_t i = 0; i < n; i++) {
                Y[i] = (uint8_t)(clampf(p->plane[0][i], 0, maxv) + 0.5f);
                U[i] = (uint8_t)(clampf(p->plane[1][i] + 128.0f, 0, 255) + 0.5f);
                V[i] = (uint8_t)(clampf(p->plane[2][i] + 128.0f, 0, 255) + 0.5f);
            }
            break;
        }
        case C2DV_FMT_YUV420: {
            uint8_t *Y = out;
            uint32_t cw = (w + 1) / 2, ch = (h + 1) / 2;
            uint8_t *U = Y + n, *V = U + (size_t)cw * ch;
            for (uint32_t i = 0; i < n; i++)
                Y[i] = (uint8_t)(clampf(p->plane[0][i], 0, maxv) + 0.5f);
            for (uint32_t cy = 0; cy < ch; cy++)
                for (uint32_t cx = 0; cx < cw; cx++) {
                    uint32_t i = (cy * 2) * w + (cx * 2);
                    uint32_t ci = cy * cw + cx;
                    U[ci] = (uint8_t)(clampf(p->plane[1][i] + 128.0f, 0, 255) + 0.5f);
                    V[ci] = (uint8_t)(clampf(p->plane[2][i] + 128.0f, 0, 255) + 0.5f);
                }
            break;
        }
        case C2DV_FMT_GRAY8: {
            uint8_t *px = out;
            for (uint32_t i = 0; i < n; i++)
                px[i] = (uint8_t)(clampf(p->plane[0][i], 0, maxv) + 0.5f);
            break;
        }
        default:
            C2DV_ASSERT(false);
    }
}

/* ========================================================================= */
/* §4  Tile coding                                                           */
/* ========================================================================= */

/* A coded tile body (per channel) is a sequence of LOD layers, coarse->fine.
 * For INTRA tiles the layers correspond to wavelet subband groups; a decoder
 * stopping after layer k reconstructs at LOD (N_LODS-1-k). DELTA/INTER/RAW
 * tiles carry a single layer (residuals are not multi-resolution scalable).
 *
 * Layer assignment for the 16-subband layout (coarse->fine):
 *   layer 0: subband 0 (LL)                  -> LOD 5 (4x4)
 *   layer 1: subbands 1..3  (level-5 detail) -> LOD 4 (8x8)
 *   layer 2: subbands 4..6  (level-4 detail) -> LOD 3 (16x16)
 *   layer 3: subbands 7..9  (level-3 detail) -> LOD 2 (32x32)
 *   layer 4: subbands 10..12(level-2 detail) -> LOD 1 (64x64)
 *   layer 5: subbands 13..15(level-1 detail) -> LOD 0 (128x128)
 */

#define TILE_N ((int)C2DV_TILE_SIDE)
#define TILE_PIX C2DV_PIXELS_PER_TILE

/* Subband rectangle within a TILE_N x TILE_N Mallat-packed plane. */
typedef struct subband_rect {
    int x, y, w, h;
    int level; /* 1..5 (1 = finest) ; 0 = LL */
    int kind;  /* 0=LL,1=HL,2=LH,3=HH */
} subband_rect;

/* Enumerate the 16 subbands coarse->fine for a side-N, L-level decomposition. */
static void enumerate_subbands(subband_rect *sb, int side, int levels)
{
    int idx = 0;
    int ll = side >> levels;
    sb[idx++] = (subband_rect){ 0, 0, ll, ll, 0, 0 }; /* LL */
    for (int level = levels; level >= 1; level--) {
        int s = side >> level; /* size of the LL at this level boundary */
        /* HL (top-right), LH (bottom-left), HH (bottom-right) */
        sb[idx++] = (subband_rect){ s, 0, s, s, level, 1 };
        sb[idx++] = (subband_rect){ 0, s, s, s, level, 2 };
        sb[idx++] = (subband_rect){ s, s, s, s, level, 3 };
    }
    C2DV_ASSERT(idx == (int)C2DV_N_SUBBANDS);
}

static int subband_layer(int subband)
{
    if (subband == 0) return 0;
    return 1 + (subband - 1) / 3;
}

/* Extract a tile from a plane with edge replication into a TILE_N x TILE_N buf. */
static void tile_extract(const float *plane, uint32_t pw, uint32_t ph,
                         uint32_t tx, uint32_t ty, float *tile)
{
    for (int y = 0; y < TILE_N; y++) {
        uint32_t sy = ty * TILE_N + y;
        if (sy >= ph) sy = ph - 1;
        for (int x = 0; x < TILE_N; x++) {
            uint32_t sx = tx * TILE_N + x;
            if (sx >= pw) sx = pw - 1;
            tile[y * TILE_N + x] = plane[(size_t)sy * pw + sx];
        }
    }
}

/* Write a reconstructed tile back into a plane (clipped to frame bounds). */
static void tile_store(float *plane, uint32_t pw, uint32_t ph,
                       uint32_t tx, uint32_t ty, const float *tile)
{
    for (int y = 0; y < TILE_N; y++) {
        uint32_t sy = ty * TILE_N + y;
        if (sy >= ph) continue;
        for (int x = 0; x < TILE_N; x++) {
            uint32_t sx = tx * TILE_N + x;
            if (sx >= pw) continue;
            plane[(size_t)sy * pw + sx] = tile[y * TILE_N + x];
        }
    }
}

/* ---- coefficient stream encode/decode (shared by all transform modes) ---- */

/* Encode an array of quantized int32 coefficients as one rANS layer:
 *   - build a histogram over the 65-symbol alphabet
 *   - normalize + write freq table
 *   - rANS-encode symbols (reverse) + a forward LEB128 escape stream
 * Returns bytes written to `w`. */
static void encode_coef_layer(c2dv_bw *w, const int32_t *coef, uint32_t n,
                              uint8_t *rans_scratch, size_t rans_cap)
{
    /* Map each coefficient to (symbol, overflow) exactly once and histogram in
     * the same pass (coef_to_symbol was previously recomputed 3x per coef). */
    static _Thread_local uint8_t  syms[TILE_PIX];
    static _Thread_local uint32_t ovfl[TILE_PIX];
    uint32_t hist[C2DV_ALPHABET] = {0};
    for (uint32_t i = 0; i < n; i++) {
        uint32_t z = zigzag(coef[i]);
        if (z < C2DV_ESCAPE) { syms[i] = (uint8_t)z; ovfl[i] = 0; hist[z]++; }
        else { syms[i] = (uint8_t)C2DV_ESCAPE; ovfl[i] = z - C2DV_ESCAPE; hist[C2DV_ESCAPE]++; }
    }
    uint32_t freq[C2DV_ALPHABET];
    rans_normalize(hist, C2DV_ALPHABET, freq);
    rans_sym sym[C2DV_ALPHABET];
    rans_cum_from_freq(freq, C2DV_ALPHABET, sym);

#ifdef C2DV_ENTROPY_STATS
    /* Env-gated accounting: total syms, zeros, ideal entropy, escapes. */
    if (getenv("C2DV_ENTROPY_STATS")) {
        extern double g_es_syms, g_es_zeros, g_es_bits, g_es_esc, g_es_freqtab;
        double b = 0; for (uint32_t i=0;i<C2DV_ALPHABET;i++){ if(!hist[i])continue;
            double p=(double)hist[i]/n; b += -(double)hist[i]*log2(p); }
        g_es_syms += n; g_es_zeros += hist[0]; g_es_bits += b;
        g_es_esc += hist[C2DV_ESCAPE];
        uint32_t nz=0; for(uint32_t i=0;i<C2DV_ALPHABET;i++) if(freq[i])nz++;
        g_es_freqtab += 1 + nz*3; /* freq-table bytes per layer */
    }
#endif

    /* Freq table. */
    rans_write_freqs(w, freq, C2DV_ALPHABET);

    /* Escape stream (forward), length-prefixed. */
    c2dv_bw esc_bw;
    size_t half = rans_cap / 2;
    bw_init(&esc_bw, rans_scratch + half, rans_cap - half);
    if (hist[C2DV_ESCAPE]) {
        for (uint32_t i = 0; i < n; i++)
            if (syms[i] == C2DV_ESCAPE) bw_leb(&esc_bw, ovfl[i]);
    }

    /* rANS encode symbols in reverse order. */
    rans_enc e;
    rans_enc_init(&e, rans_scratch, half);
    for (int32_t i = (int32_t)n - 1; i >= 0; i--)
        rans_encode_sym(&e, (uint32_t)i % RANS_NSTATES, &sym[syms[i]]);
    /* Layer framing: [u32 rans_len][rans bytes][u32 esc_len][esc bytes]. */
    size_t rans_len_pos = w->pos;
    bw_u32(w, 0); /* placeholder */
    size_t rans_len = rans_enc_finish(&e, w);
    /* Patch the length. */
    if (!w->overflow) {
        w->buf[rans_len_pos + 0] = (uint8_t)(rans_len & 0xff);
        w->buf[rans_len_pos + 1] = (uint8_t)((rans_len >> 8) & 0xff);
        w->buf[rans_len_pos + 2] = (uint8_t)((rans_len >> 16) & 0xff);
        w->buf[rans_len_pos + 3] = (uint8_t)((rans_len >> 24) & 0xff);
    }
    bw_u32(w, (uint32_t)esc_bw.pos);
    bw_bytes(w, esc_bw.buf, esc_bw.pos);
}

/* Decode one coefficient layer into `coef[0..n)`. */
static void decode_coef_layer(c2dv_br *r, int32_t *coef, uint32_t n)
{
    uint32_t freq[C2DV_ALPHABET];
    rans_read_freqs(r, freq, C2DV_ALPHABET);
    /* The 4096-entry slot table is large; keep one per thread instead of
     * allocating/freeing it per layer. */
    static _Thread_local rans_dtab dt;
    rans_build_dtab(freq, C2DV_ALPHABET, &dt);

    uint32_t rans_len = br_u32(r);
    const uint8_t *rans_bytes = r->buf + r->pos;
    r->pos += rans_len;
    uint32_t esc_len = br_u32(r);
    const uint8_t *esc_bytes = r->buf + r->pos;
    r->pos += esc_len;

    c2dv_br esc_br;
    br_init(&esc_br, esc_bytes, esc_len);

    rans_dec d;
    rans_dec_init(&d, rans_bytes, rans_len);
    for (uint32_t i = 0; i < n; i++) {
        uint8_t s = rans_dec_advance(&d, i % RANS_NSTATES, &dt);
        uint32_t ov = 0;
        if (s == C2DV_ESCAPE) ov = (uint32_t)br_leb(&esc_br);
        coef[i] = symbol_to_coef(s, ov);
    }
}

/* CPU batched rANS decode for the hybrid path: each layer is independent
 * (located by its absolute byte offset in `desc`), so decode them in parallel
 * across cores — the CPU's cache + ILP make per-stream serial rANS fast, which
 * is exactly where the GPU loses. desc[2*i]=byte offset, desc[2*i+1]=symbol
 * count; coef_off[i]=output offset into coef. */
static void cpu_rans_decode_batch(const uint8_t *bytes, const uint32_t *desc,
                                  const uint32_t *coef_off, uint32_t n_layers,
                                  int32_t *coef)
{
#if defined(C2DV_HAVE_OPENMP)
    #pragma omp parallel for schedule(dynamic, 16)
#endif
    for (uint32_t l = 0; l < n_layers; l++) {
        c2dv_br r;
        /* The byte body for a layer starts at desc offset; length is bounded by
         * the layer's own internal length fields, so a large span is safe. */
        br_init(&r, bytes + desc[l*2+0], (size_t)1 << 30);
        decode_coef_layer(&r, coef + coef_off[l], desc[l*2+1]);
    }
}

/* ======================================================================== *
 * Parallel (non-rANS) entropy backends for the GPU-native profile.
 *
 * Unlike rANS (serial state recurrence), these decode every coefficient
 * INDEPENDENTLY, so a GPU can run one thread per coefficient with no cross-
 * symbol dependency. Each is a self-contained layer body so it slots into the
 * same per-layer framing as encode_coef_layer.
 * ======================================================================== */

/* ---- Backend BYPASS: fixed bits-per-coef packing ----
 * Layer body = [u8 bpc][u32 n][ceil(n*bpc/8) bytes of packed zigzag values].
 * Coefficient i occupies bits [i*bpc, i*bpc+bpc); decode is pure random access.
 * bpc is the max zigzag bit-width across the layer (1..32). */
static void encode_layer_bypass(c2dv_bw *w, const int32_t *coef, uint32_t n)
{
    uint32_t maxz = 0;
    for (uint32_t i = 0; i < n; i++) { uint32_t z = zigzag(coef[i]); if (z > maxz) maxz = z; }
    uint8_t bpc = 1;
    while (bpc < 32 && (maxz >> bpc)) bpc++;
    bw_u8(w, bpc);
    bw_u32(w, n);
    /* Pack LSB-first into a byte stream. */
    uint64_t acc = 0; int nbits = 0;
    for (uint32_t i = 0; i < n; i++) {
        acc |= (uint64_t)zigzag(coef[i]) << nbits;
        nbits += bpc;
        while (nbits >= 8) { bw_u8(w, (uint8_t)(acc & 0xff)); acc >>= 8; nbits -= 8; }
    }
    if (nbits > 0) bw_u8(w, (uint8_t)(acc & 0xff));
}

static void decode_layer_bypass(c2dv_br *r, int32_t *coef, uint32_t n_expected)
{
    uint8_t bpc = br_u8(r);
    uint32_t n = br_u32(r);
    C2DV_ASSERT(n == n_expected); /* layer count must match the gather's descriptor */
    const uint8_t *bytes = r->buf + r->pos;
    size_t packed = (size_t)(((uint64_t)n * bpc + 7) >> 3); /* layer's byte span */
    uint64_t mask = (bpc >= 32) ? 0xffffffffu : ((1u << bpc) - 1u);
    for (uint32_t i = 0; i < n; i++) {
        uint64_t bit = (uint64_t)i * bpc;
        uint32_t byte = (uint32_t)(bit >> 3), sh = (uint32_t)(bit & 7);
        /* read up to 5 bytes to cover bpc(<=32)+7 shift, clamped to the layer */
        uint64_t v = 0;
        for (int b = 0; b < 5; b++) {
            size_t idx = (size_t)byte + b;
            if (idx < packed) v |= (uint64_t)bytes[idx] << (8 * b);
        }
        uint32_t z = (uint32_t)((v >> sh) & mask);
        coef[i] = unzigzag(z);
    }
    r->pos += packed;
}

/* ---- Backend RICE: Golomb-Rice codes, byte-packed, parallel-decodable ----
 * Each zigzag value z is coded as: unary(q) + '0' + k low bits, where q = z>>k.
 * Per-layer k is chosen from the mean. Because codes are variable length, the
 * decoder needs each symbol's start bit; the GPU computes those via a prefix-sum
 * over per-symbol lengths (CPU does it inline here). Layer body =
 * [u8 k][u32 n][u32 nbits][packed bitstream]. */
static inline uint32_t rice_len(uint32_t z, uint8_t k) { return (z >> k) + 1u + k; }

static void encode_layer_rice(c2dv_bw *w, const int32_t *coef, uint32_t n)
{
    /* pick k from mean zigzag magnitude (Rice-optimal ~ floor(log2(mean))) */
    uint64_t sum = 0;
    for (uint32_t i = 0; i < n; i++) sum += zigzag(coef[i]);
    uint32_t mean = n ? (uint32_t)(sum / n) : 0;
    uint8_t k = 0; while (k < 24 && (1u << (k + 1)) <= mean + 1u) k++;
    bw_u8(w, k);
    bw_u32(w, n);
    /* compute total bits */
    uint64_t total = 0;
    for (uint32_t i = 0; i < n; i++) total += rice_len(zigzag(coef[i]), k);
    bw_u32(w, (uint32_t)total);
    uint64_t acc = 0; int nbits = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t z = zigzag(coef[i]);
        uint32_t q = z >> k;
        /* q ones then a zero (unary), then k low bits (LSB-first overall) */
        /* unary: write q 1-bits then a 0-bit */
        for (uint32_t u = 0; u < q; u++) { acc |= (uint64_t)1u << nbits; nbits++;
            while (nbits >= 8) { bw_u8(w, (uint8_t)(acc & 0xff)); acc >>= 8; nbits -= 8; } }
        nbits++; /* the terminating 0 bit */
        while (nbits >= 8) { bw_u8(w, (uint8_t)(acc & 0xff)); acc >>= 8; nbits -= 8; }
        if (k) { acc |= (uint64_t)(z & ((1u << k) - 1u)) << nbits; nbits += k;
            while (nbits >= 8) { bw_u8(w, (uint8_t)(acc & 0xff)); acc >>= 8; nbits -= 8; } }
    }
    if (nbits > 0) bw_u8(w, (uint8_t)(acc & 0xff));
}

static void decode_layer_rice(c2dv_br *r, int32_t *coef, uint32_t n_expected)
{
    uint8_t k = br_u8(r);
    uint32_t n = br_u32(r);
    uint32_t nbits = br_u32(r);
    (void)n_expected;
    const uint8_t *bytes = r->buf + r->pos;
    /* Serial bit cursor on CPU (the GPU path uses a prefix-sum; see the Metal
     * kernel). Read LSB-first matching the encoder. */
    uint64_t bit = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t q = 0;
        /* count 1-bits until a 0 */
        for (;;) {
            uint32_t byte = (uint32_t)(bit >> 3), sh = (uint32_t)(bit & 7);
            uint32_t b = (bytes[byte] >> sh) & 1u; bit++;
            if (!b) break; q++;
        }
        uint32_t low = 0;
        for (uint8_t j = 0; j < k; j++) {
            uint32_t byte = (uint32_t)(bit >> 3), sh = (uint32_t)(bit & 7);
            low |= ((bytes[byte] >> sh) & 1u) << j; bit++;
        }
        coef[i] = unzigzag((q << k) | low);
    }
    r->pos += (nbits + 7) >> 3;
}

/* Backend-dispatching layer codec for the GPU-native profile. backend 0 = rANS
 * (the shared path), 1 = bypass, 2 = Rice. */
static void encode_gpn_layer(c2dv_bw *w, const int32_t *coef, uint32_t n,
                             uint8_t backend, uint8_t *rans_scratch, size_t rans_cap)
{
    switch (backend) {
        case C2DV_ENTROPY_BYPASS: encode_layer_bypass(w, coef, n); break;
        case C2DV_ENTROPY_RICE:   encode_layer_rice(w, coef, n); break;
        default:                  encode_coef_layer(w, coef, n, rans_scratch, rans_cap); break;
    }
}
static void decode_gpn_layer(c2dv_br *r, int32_t *coef, uint32_t n, uint8_t backend)
{
    switch (backend) {
        case C2DV_ENTROPY_BYPASS: decode_layer_bypass(r, coef, n); break;
        case C2DV_ENTROPY_RICE:   decode_layer_rice(r, coef, n); break;
        default:                  decode_coef_layer(r, coef, n); break;
    }
}

/* Advance the reader past one coefficient layer without decoding it (keeps the
 * stream byte-aligned when an LOD-capped decoder skips fine layers). */
static void skip_coef_layer(c2dv_br *r)
{
    uint32_t freq[C2DV_ALPHABET];
    rans_read_freqs(r, freq, C2DV_ALPHABET); /* advances past the freq table */
    uint32_t rans_len = br_u32(r);
    r->pos += rans_len;
    uint32_t esc_len = br_u32(r);
    r->pos += esc_len;
}

/* Skip one GPU-native layer body (backend-aware) to stay byte-aligned. */
static void skip_gpn_layer(c2dv_br *r, uint8_t backend)
{
    if (backend == C2DV_ENTROPY_BYPASS) {
        uint8_t bpc = br_u8(r); uint32_t n = br_u32(r);
        r->pos += (size_t)(((uint64_t)n * bpc + 7) >> 3);
    } else if (backend == C2DV_ENTROPY_RICE) {
        (void)br_u8(r); (void)br_u32(r); uint32_t nbits = br_u32(r);
        r->pos += (nbits + 7) >> 3;
    } else {
        skip_coef_layer(r);
    }
}

#ifdef C2DV_TEST_HOOKS
/* Test-only wrappers exposing the CPU coefficient-layer codec so the GPU rANS
 * path can be checked for byte-level interchangeability with the CPU. */
size_t c2dv_test_cpu_encode_layer(const int32_t *coef, uint32_t n,
                                  uint8_t *out, size_t out_cap)
{
    uint8_t *scratch = c2dv_alloc(n * 8 + 4096);
    c2dv_bw w; bw_init(&w, out, out_cap);
    encode_coef_layer(&w, coef, n, scratch, n * 8 + 4096);
    c2dv_free(scratch);
    return w.overflow ? 0 : w.pos;
}
void c2dv_test_cpu_decode_layer(const uint8_t *in, size_t len, int32_t *coef,
                                uint32_t n)
{
    c2dv_br r; br_init(&r, in, len);
    decode_coef_layer(&r, coef, n);
}

/* GPU-native matmul-DCT: forward then inverse a full tile in place, block size
 * N (8/16/32). Used to verify the transform self-inverts within float tol. */
void c2dv_test_gpn_dct_fwd_tile(float *plane, int N) { gpn_dct_fwd_tile(plane, N); }
void c2dv_test_gpn_dct_inv_tile(float *plane, int N) { gpn_dct_inv_tile(plane, N); }
/* Batched Accelerate/BLAS transform over n tiles (0 if unavailable). */
int c2dv_test_gpn_dct_blas(float *tiles, int n_tiles, int N, int inverse) {
#ifdef C2DV_HAVE_ACCELERATE
    gpn_dct_batched_blas(tiles, n_tiles, N, inverse != 0); return 1;
#else
    (void)tiles;(void)n_tiles;(void)N;(void)inverse; return 0;
#endif
}
#endif

/* ---- INTRA tile: wavelet, quantize, layer-encode ------------------------- */

/* Quantize a Mallat-packed plane into per-subband int32 coefficients, grouped
 * by LOD layer. coef_out is TILE_PIX int32. Returns nothing; layout matches the
 * subband enumeration so the decoder can reverse it. */
/* RDOQ strength (0 = plain dead-zone, the default). Measured on the RD bench:
 * the simple D+lambda*R quantizer does NOT beat the dead-zone's RD curve (at
 * matched bpp the PSNR is the same — it only moves along the curve, because the
 * +0.375 centroid dead-zone is already near-optimal and the cheap rate proxy
 * can't model the real context-dependent rANS cost). Left off; env C2DV_RDOQ
 * can re-enable for experiments. */
static float gpn_rdoq_lambda(void)
{
    const char *e = getenv("C2DV_RDOQ");
    return e ? (float)atof(e) : 0.0f;
}

static void intra_quantize(const float *plane, float qstep, int32_t *coef_out)
{
    subband_rect sb[C2DV_N_SUBBANDS];
    enumerate_subbands(sb, TILE_N, C2DV_N_DWT_LEVELS);
    float lambda = gpn_rdoq_lambda();
    uint32_t out = 0;
    for (int b = 0; b < (int)C2DV_N_SUBBANDS; b++) {
        float step = qstep * subband_weight(b);
        for (int y = 0; y < sb[b].h; y++)
            for (int x = 0; x < sb[b].w; x++) {
                float v = plane[(size_t)(sb[b].y + y) * TILE_N + (sb[b].x + x)];
                coef_out[out++] = lambda > 0.0f ? quantize_one_rdoq(v, step, lambda)
                                                : quantize_one(v, step);
            }
    }
    C2DV_ASSERT(out == TILE_PIX);
}

static void intra_dequantize(const int32_t *coef, float qstep, float *plane)
{
    subband_rect sb[C2DV_N_SUBBANDS];
    enumerate_subbands(sb, TILE_N, C2DV_N_DWT_LEVELS);
    uint32_t in = 0;
    memset(plane, 0, TILE_PIX * sizeof(float));
    for (int b = 0; b < (int)C2DV_N_SUBBANDS; b++) {
        float step = qstep * subband_weight(b);
        for (int y = 0; y < sb[b].h; y++)
            for (int x = 0; x < sb[b].w; x++)
                plane[(size_t)(sb[b].y + y) * TILE_N + (sb[b].x + x)] =
                    dequantize_one(coef[in++], step);
    }
}

/* Count coefficients per LOD layer for the INTRA layout. */
static void intra_layer_sizes(uint32_t *sizes)
{
    subband_rect sb[C2DV_N_SUBBANDS];
    enumerate_subbands(sb, TILE_N, C2DV_N_DWT_LEVELS);
    for (uint32_t l = 0; l < C2DV_N_LODS; l++) sizes[l] = 0;
    for (int b = 0; b < (int)C2DV_N_SUBBANDS; b++)
        sizes[subband_layer(b)] += (uint32_t)(sb[b].w * sb[b].h);
}

/* ---- GPU-native INTRA: matmul-DCT quantize / dequantize / layering ------- *
 * The GPU-native profile transforms the whole tile with the configurable
 * matmul-DCT (block size N) and quantizes coefficients in block-raster order.
 * Quantization is per-position: the DC term of each block is protected (0.5q),
 * AC terms scale by frequency (Manhattan distance from DC) so high frequencies
 * are coarser — a cheap CSF stand-in that matches game content well.
 *
 * For graceful LOD + slotted parallel entropy the tile's coefficients are
 * partitioned into C2DV_N_LODS layers BY FREQUENCY BAND: layer 0 = the DC of
 * every block (coarsest, a NxN-downsampled image), then progressively higher
 * AC bands. Each layer is an independent rANS stream, so decode is one parallel
 * dispatch and a truncated prefix still reconstructs a coarse image.          */

/* INTER/DELTA residuals are near-zero and must stay sparse to fit the bitrate
 * budget; quantize them coarser than INTRA images by this factor. */
#define C2DV_GPN_RESID_QSCALE 3.0f

/* Per-position quantizer step for an NxN block coefficient at (cx,cy). */
static inline float gpn_qstep_at(float qstep, int cx, int cy)
{
    if (cx == 0 && cy == 0) return qstep * 0.5f;       /* DC protected         */
    int freq = cx + cy;                                 /* 1 .. 2(N-1)          */
    return qstep * (1.0f + 0.18f * (float)freq);        /* coarser HF           */
}

/* Map an NxN coefficient position to a LOD layer (0=coarsest..N_LODS-1=finest).
 * DC -> layer 0; the rest split by frequency into the remaining layers. */
static inline uint32_t gpn_layer_of(int cx, int cy, int N)
{
    if (cx == 0 && cy == 0) return 0;
    int freq = cx + cy;                                 /* 1..2(N-1)            */
    int maxf = 2 * (N - 1);
    /* Buckets 1..N_LODS-1 over freq in [1,maxf]. */
    uint32_t l = 1u + (uint32_t)((freq - 1) * (int)(C2DV_N_LODS - 1) / maxf);
    if (l >= C2DV_N_LODS) l = C2DV_N_LODS - 1;
    return l;
}

/* Coefficient counts per LOD layer for the GPU-native layout (block size N). */
static void gpn_layer_sizes(int N, uint32_t *sizes)
{
    for (uint32_t l = 0; l < C2DV_N_LODS; l++) sizes[l] = 0;
    int nblk = (TILE_N / N) * (TILE_N / N);
    for (int cy = 0; cy < N; cy++)
        for (int cx = 0; cx < N; cx++)
            sizes[gpn_layer_of(cx, cy, N)] += (uint32_t)nblk;
}

/* Forward matmul-DCT a tile, write quantized coefficients grouped by layer.
 * `resid_scale` > 1 coarsens quantization for INTER/DELTA residuals (which are
 * near-zero and must stay sparse to fit the bitrate budget); 1.0 for INTRA. */
/* Quantize an ALREADY-forward-transformed coefficient plane into layered coefs.
 * Used after a batched GPU forward matmul-DCT (the transform ran on-device). */
static void gpn_quantize_from_spatial(const float *coef_plane, float qstep, int N,
                                      float resid_scale, int32_t *coef_out)
{
    uint32_t sizes[C2DV_N_LODS], base[C2DV_N_LODS], cur[C2DV_N_LODS];
    gpn_layer_sizes(N, sizes);
    uint32_t acc = 0;
    for (uint32_t l = 0; l < C2DV_N_LODS; l++) { base[l] = acc; cur[l] = 0; acc += sizes[l]; }
    const int side = TILE_N;
    /* Precompute per-position reciprocal step + layer once (N*N entries) instead
     * of a divide + gpn_qstep_at + gpn_layer_of per coefficient (16384/tile). */
    float invstep[32 * 32]; uint8_t plyr[32 * 32];
    for (int cy = 0; cy < N; cy++)
        for (int cx = 0; cx < N; cx++) {
            invstep[cy*N+cx] = 1.0f / (gpn_qstep_at(qstep, cx, cy) * resid_scale);
            plyr[cy*N+cx] = (uint8_t)gpn_layer_of(cx, cy, N);
        }
    for (int by = 0; by < side; by += N)
        for (int bx = 0; bx < side; bx += N)
            for (int cy = 0; cy < N; cy++)
                for (int cx = 0; cx < N; cx++) {
                    float v = coef_plane[(size_t)(by + cy) * side + (bx + cx)];
                    float inv = invstep[cy*N+cx];
                    int32_t sgn = (v < 0.0f) ? -1 : 1;
                    int32_t m = (int32_t)(fabsf(v) * inv);
                    uint32_t l = plyr[cy*N+cx];
                    coef_out[base[l] + cur[l]++] = sgn * m;
                }
}
static void gpn_quantize_ex(float *plane, float qstep, int N, float resid_scale,
                            int32_t *coef_out)
{
    gpn_dct_fwd_tile(plane, N);                       /* CPU forward transform   */
    gpn_quantize_from_spatial(plane, qstep, N, resid_scale, coef_out);
}
static void gpn_quantize(float *plane, float qstep, int N, int32_t *coef_out)
{
    gpn_quantize_ex(plane, qstep, N, 1.0f, coef_out);
}

/* Scatter layered coefficients back to a spatial coef plane + dequantize, but
 * WITHOUT the inverse transform (so the transform can run batched on the GPU).
 * `apply_layers` < the full count leaves finer layers as zero (graceful LOD). */
static void gpn_dequantize_to_spatial_ex(const int32_t *coef, float qstep, int N,
                                         float resid_scale, uint32_t apply_layers,
                                         float *plane)
{
    uint32_t sizes[C2DV_N_LODS], base[C2DV_N_LODS], cur[C2DV_N_LODS];
    gpn_layer_sizes(N, sizes);
    uint32_t acc = 0;
    for (uint32_t l = 0; l < C2DV_N_LODS; l++) { base[l] = acc; cur[l] = 0; acc += sizes[l]; }
    const int side = TILE_N;
    memset(plane, 0, TILE_PIX * sizeof(float));
    for (int by = 0; by < side; by += N)
        for (int bx = 0; bx < side; bx += N)
            for (int cy = 0; cy < N; cy++)
                for (int cx = 0; cx < N; cx++) {
                    uint32_t l = gpn_layer_of(cx, cy, N);
                    int32_t q = coef[base[l] + cur[l]++];
                    if (l < apply_layers)
                        plane[(size_t)(by + cy) * side + (bx + cx)] =
                            dequantize_one(q, gpn_qstep_at(qstep, cx, cy) * resid_scale);
                }
}
/* Inverse of gpn_quantize: scatter+dequant then inverse matmul-DCT (CPU). */
static void gpn_dequantize_ex(const int32_t *coef, float qstep, int N,
                              float resid_scale, uint32_t apply_layers, float *plane)
{
    gpn_dequantize_to_spatial_ex(coef, qstep, N, resid_scale, apply_layers, plane);
    gpn_dct_inv_tile(plane, N);
}
static void gpn_dequantize(const int32_t *coef, float qstep, int N,
                           uint32_t apply_layers, float *plane)
{
    gpn_dequantize_ex(coef, qstep, N, 1.0f, apply_layers, plane);
}

/* ---- DELTA/INTER residual via 8x8 DCT ------------------------------------ */

/* Forward-transform a TILE_N x TILE_N residual plane block-by-block (8x8 DCT),
 * quantize to int32 (raster block order). */
static void dct_quantize(const float *resid, float qstep, int32_t *coef_out)
{
    dct_init();
    const int N = C2DV_DCT_SIZE;
    uint32_t out = 0;
    float blk[C2DV_DCT_SIZE * C2DV_DCT_SIZE];
    float dc[C2DV_DCT_SIZE * C2DV_DCT_SIZE];
    for (int by = 0; by < TILE_N; by += N)
        for (int bx = 0; bx < TILE_N; bx += N) {
            for (int y = 0; y < N; y++)
                for (int x = 0; x < N; x++)
                    blk[y * N + x] = resid[(size_t)(by + y) * TILE_N + (bx + x)];
            dct8_fwd(blk, dc);
            for (int i = 0; i < N * N; i++) {
                /* DC (i==0) protected; AC coarser. */
                float step = (i == 0) ? qstep * 0.5f : qstep;
                coef_out[out++] = quantize_one(dc[i], step);
            }
        }
    C2DV_ASSERT(out == TILE_PIX);
}

static void dct_dequantize(const int32_t *coef, float qstep, float *resid)
{
    dct_init();
    const int N = C2DV_DCT_SIZE;
    uint32_t in = 0;
    float dc[C2DV_DCT_SIZE * C2DV_DCT_SIZE];
    float blk[C2DV_DCT_SIZE * C2DV_DCT_SIZE];
    for (int by = 0; by < TILE_N; by += N)
        for (int bx = 0; bx < TILE_N; bx += N) {
            for (int i = 0; i < N * N; i++) {
                float step = (i == 0) ? qstep * 0.5f : qstep;
                dc[i] = dequantize_one(coef[in++], step);
            }
            dct8_inv(dc, blk);
            for (int y = 0; y < N; y++)
                for (int x = 0; x < N; x++)
                    resid[(size_t)(by + y) * TILE_N + (bx + x)] = blk[y * N + x];
        }
}

/* GPU DCT bridge: the GPU shader transforms in place keeping coefficients in
 * their spatial (x,y) position, whereas the rANS stream wants block-sequential
 * order with per-position dead-zone steps. These two helpers convert between a
 * spatial DCT-coefficient plane and the block-sequential quantized coef array,
 * applying the same DC=0.5q / AC=q steps as dct_quantize/dequantize. */

/* spatial coefficient plane -> block-sequential quantized coef array */
static void dct_quantize_from_spatial(const float *coef_plane, float qstep,
                                      int32_t *coef_out)
{
    const int N = C2DV_DCT_SIZE;
    uint32_t out = 0;
    for (int by = 0; by < TILE_N; by += N)
        for (int bx = 0; bx < TILE_N; bx += N)
            for (int i = 0; i < N * N; i++) {
                int y = i / N, x = i % N;
                float v = coef_plane[(size_t)(by + y) * TILE_N + (bx + x)];
                float step = (i == 0) ? qstep * 0.5f : qstep;
                coef_out[out++] = quantize_one(v, step);
            }
}

/* block-sequential quantized coef array -> spatial dequantized coef plane */
static void dct_dequantize_to_spatial(const int32_t *coef, float qstep,
                                      float *coef_plane)
{
    const int N = C2DV_DCT_SIZE;
    uint32_t in = 0;
    for (int by = 0; by < TILE_N; by += N)
        for (int bx = 0; bx < TILE_N; bx += N)
            for (int i = 0; i < N * N; i++) {
                int y = i / N, x = i % N;
                float step = (i == 0) ? qstep * 0.5f : qstep;
                coef_plane[(size_t)(by + y) * TILE_N + (bx + x)] =
                    dequantize_one(coef[in++], step);
            }
}

/* ---- per-channel tile encode --------------------------------------------- */

/* Mode-specific encode of one channel's tile. `cur` is the source tile pixels;
 * `pred` is the prediction (motion-compensated reference; NULL for INTRA).
 * Writes the coded channel body to `w`. Also fills `recon` with the channel's
 * reconstructed pixels (shared recon path) so the caller can update references.
 * `profile` selects the wavelet variant for INTRA. */
/* Resolve the GPU-native matmul-DCT block size from config. dct_block_log2 of
 * 3/4/5 => 8/16/32; 0 (or anything else) => 16. Only meaningful for the
 * GPU_NATIVE profile; returns 0 for other profiles to mean "not GPU-native". */
static int gpn_block_size(c2dv_profile profile, uint8_t dct_block_log2)
{
    if (profile != C2DV_PROFILE_GPU_NATIVE) return 0;
    switch (dct_block_log2) { case 3: return 8; case 5: return 32; default: return 16; }
}

static void encode_channel_tile(c2dv_bw *w, c2dv_tile_mode mode,
                                const float *cur, const float *pred,
                                float qstep, c2dv_profile profile,
                                uint8_t *rans_scratch, size_t rans_cap,
                                float *recon, c2dv_accel *accel, int gpn_block,
                                uint8_t entropy_backend)
{
    /* Thread-local scratch reused across all tiles/channels (one set per worker
     * thread) — avoids a malloc/free pair per channel per tile. */
    static _Thread_local int32_t coef[TILE_PIX];
    static _Thread_local float   work[TILE_PIX];
    bool use_gpu = accel_can_encode(accel);
    bool baseline = (profile == C2DV_PROFILE_BASELINE);
    /* rANS encode can run on any active backend (exact integer math, no float
     * forward transform); transform offload requires a forward-capable backend. */

    if (mode == C2DV_MODE_SKIP) {
        memcpy(recon, pred, TILE_PIX * sizeof(float));
        return;
    }

    /* GPU-native INTRA: matmul-DCT + slotted-by-frequency layers. */
    if (mode == C2DV_MODE_INTRA && gpn_block) {
        memcpy(work, cur, TILE_PIX * sizeof(float));
        gpn_quantize(work, qstep, gpn_block, coef); /* transforms work in place */
        uint32_t sizes[C2DV_N_LODS];
        gpn_layer_sizes(gpn_block, sizes);
        uint32_t off = 0;
        for (uint32_t l = 0; l < C2DV_N_LODS; l++) {
            encode_gpn_layer(w, coef + off, sizes[l], entropy_backend, rans_scratch, rans_cap);
            off += sizes[l];
        }
        gpn_dequantize(coef, qstep, gpn_block, C2DV_N_LODS, work);
        memcpy(recon, work, TILE_PIX * sizeof(float));
        return;
    }

    if (mode == C2DV_MODE_INTRA) {
        memcpy(work, cur, TILE_PIX * sizeof(float));
        if (use_gpu) {
            accel_dwt_forward(accel, work, 1, baseline);
        } else if (baseline) {
            dwt53_fwd_2d(work, TILE_N, C2DV_N_DWT_LEVELS);
        } else {
            dwt97_fwd_2d(work, TILE_N, C2DV_N_DWT_LEVELS);
        }
        intra_quantize(work, qstep, coef);

        /* Emit per-LOD-layer coefficient streams (coarse->fine). */
        uint32_t sizes[C2DV_N_LODS];
        intra_layer_sizes(sizes);
        uint32_t off = 0;
        for (uint32_t l = 0; l < C2DV_N_LODS; l++) {
            encode_coef_layer(w, coef + off, sizes[l], rans_scratch, rans_cap);
            off += sizes[l];
        }
        /* Shared reconstruction. */
        intra_dequantize(coef, qstep, work);
        if (use_gpu) {
            accel_dwt_inverse(accel, work, 1, baseline, C2DV_N_DWT_LEVELS);
        } else if (baseline) {
            dwt53_inv_2d(work, TILE_N, C2DV_N_DWT_LEVELS, C2DV_N_DWT_LEVELS);
        } else {
            dwt97_inv_2d(work, TILE_N, C2DV_N_DWT_LEVELS, C2DV_N_DWT_LEVELS);
        }
        memcpy(recon, work, TILE_PIX * sizeof(float));
    } else if (mode == C2DV_MODE_DELTA || mode == C2DV_MODE_INTER) {
        /* INTER/DELTA residuals stay on the compact 8x8-DCT + rANS path even for
         * the GPU-native profile: measured RD showed the gpn matmul-DCT + Rice/
         * bypass path blows the bitrate ~10x on sparse residuals (the bigger
         * transform spreads residual energy + parallel entropy can't exploit the
         * sparsity rANS does). gpn wins on INTRA (image) content, not residuals. */
        for (uint32_t i = 0; i < TILE_PIX; i++) work[i] = cur[i] - pred[i];
        if (use_gpu) {
            /* GPU forward DCT (spatial layout) -> reorder+quantize on CPU. */
            accel_dct_forward(accel, work, 1);
            dct_quantize_from_spatial(work, qstep, coef);
        } else {
            dct_quantize(work, qstep, coef);
        }
        encode_coef_layer(w, coef, TILE_PIX, rans_scratch, rans_cap);
        /* Reconstruction = pred + dequantized residual. */
        if (use_gpu) {
            dct_dequantize_to_spatial(coef, qstep, work);
            accel_dct_inverse(accel, work, 1);
        } else {
            dct_dequantize(coef, qstep, work);
        }
        for (uint32_t i = 0; i < TILE_PIX; i++) recon[i] = pred[i] + work[i];
    } else { /* RAW: transform-skip, quantize pixels (or residual) directly */
        bool have_pred = (pred != NULL);
        for (uint32_t i = 0; i < TILE_PIX; i++)
            work[i] = have_pred ? cur[i] - pred[i] : cur[i];
        for (uint32_t i = 0; i < TILE_PIX; i++)
            coef[i] = quantize_one(work[i], qstep);
        encode_coef_layer(w, coef, TILE_PIX, rans_scratch, rans_cap);
        for (uint32_t i = 0; i < TILE_PIX; i++) {
            float v = dequantize_one(coef[i], qstep);
            recon[i] = have_pred ? pred[i] + v : v;
        }
    }
}

/* ---- per-channel tile decode --------------------------------------------- */

/* Decode one channel's tile body. `pred` is the prediction (NULL for INTRA).
 * `max_lod` caps INTRA reconstruction resolution. Writes reconstructed pixels
 * to `recon` (full TILE_N x TILE_N; low-res LODs are upsampled to fill). */
static void decode_channel_tile(c2dv_br *r, c2dv_tile_mode mode,
                                const float *pred, float qstep,
                                c2dv_profile profile, uint8_t n_layers,
                                uint8_t max_lod, float *recon, c2dv_accel *accel,
                                int gpn_block, uint8_t entropy_backend)
{
    /* Thread-local scratch reused across tiles. coef is zeroed only on the INTRA
     * path (where LOD-skipped layers must read as zero); other modes fill it. */
    static _Thread_local int32_t coef[TILE_PIX];
    static _Thread_local float   work[TILE_PIX];
    bool use_gpu = accel_active(accel);
    bool baseline = (profile == C2DV_PROFILE_BASELINE);

    if (mode == C2DV_MODE_SKIP) {
        memcpy(recon, pred, TILE_PIX * sizeof(float));
        return;
    }

    /* GPU-native INTRA: layered matmul-DCT coefficients. max_lod drops the
     * finest frequency layers (graceful LOD: layer l ~ frequency band l). */
    if (mode == C2DV_MODE_INTRA && gpn_block) {
        memset(coef, 0, TILE_PIX * sizeof(int32_t));
        uint32_t sizes[C2DV_N_LODS];
        gpn_layer_sizes(gpn_block, sizes);
        /* Keep coarse layers, drop max_lod fine ones. */
        uint32_t want_layers = (max_lod < C2DV_N_LODS) ? C2DV_N_LODS - max_lod : 1;
        if (want_layers > n_layers) want_layers = n_layers;
        uint32_t off = 0;
        for (uint32_t l = 0; l < n_layers; l++) {
            if (l < want_layers) decode_gpn_layer(r, coef + off, sizes[l], entropy_backend);
            else                 skip_gpn_layer(r, entropy_backend);
            off += sizes[l];
        }
        gpn_dequantize(coef, qstep, gpn_block, want_layers, work);
        memcpy(recon, work, TILE_PIX * sizeof(float));
        return;
    }

    if (mode == C2DV_MODE_INTRA) {
        memset(coef, 0, TILE_PIX * sizeof(int32_t)); /* LOD-skipped layers read 0 */
        uint32_t sizes[C2DV_N_LODS];
        intra_layer_sizes(sizes);
        /* Decode only the layers we want for max_lod: layer l reconstructs LOD
         * (N_LODS-1-l). To reach target LOD `max_lod` we need layers
         * 0..(N_LODS-1-max_lod). */
        uint32_t want_layers = C2DV_N_LODS - max_lod;
        if (want_layers > n_layers) want_layers = n_layers;
        uint32_t off = 0;
        for (uint32_t l = 0; l < n_layers; l++) {
            if (l < want_layers) {
                decode_coef_layer(r, coef + off, sizes[l]);
            } else {
                /* Skip fine layers to stay byte-aligned for the next channel. */
                skip_coef_layer(r);
            }
            off += sizes[l];
        }
        /* Coefficients past the decoded layers stay zero (graceful LOD). */
        intra_dequantize(coef, qstep, work);
        int apply = (int)(C2DV_N_DWT_LEVELS) - (int)max_lod;
        if (apply < 0) apply = 0;
        if (apply > (int)C2DV_N_DWT_LEVELS) apply = C2DV_N_DWT_LEVELS;
        if (use_gpu) {
            accel_dwt_inverse(accel, work, 1, baseline, (uint32_t)apply);
        } else if (baseline) {
            dwt53_inv_2d(work, TILE_N, C2DV_N_DWT_LEVELS, apply);
        } else {
            dwt97_inv_2d(work, TILE_N, C2DV_N_DWT_LEVELS, apply);
        }
        /* When apply<levels the reconstruction is a (TILE_N>>max_lod) low-res
         * image in the top-left; upsample (nearest) to fill the tile so the
         * caller always receives TILE_N x TILE_N. */
        if (max_lod == 0) {
            memcpy(recon, work, TILE_PIX * sizeof(float));
        } else {
            /* Low-res image occupies the top-left (TILE_N>>max_lod) square of
             * `work` (row stride still TILE_N); nearest-upsample to full tile. */
            for (int y = 0; y < TILE_N; y++)
                for (int x = 0; x < TILE_N; x++)
                    recon[y * TILE_N + x] =
                        work[(size_t)(y >> max_lod) * TILE_N + (x >> max_lod)];
        }
    } else if (mode == C2DV_MODE_DELTA || mode == C2DV_MODE_INTER) {
        decode_coef_layer(r, coef, TILE_PIX);
        if (use_gpu) {
            dct_dequantize_to_spatial(coef, qstep, work);
            accel_dct_inverse(accel, work, 1);
        } else {
            dct_dequantize(coef, qstep, work);
        }
        for (uint32_t i = 0; i < TILE_PIX; i++) recon[i] = pred[i] + work[i];
    } else { /* RAW */
        decode_coef_layer(r, coef, TILE_PIX);
        bool have_pred = (pred != NULL);
        for (uint32_t i = 0; i < TILE_PIX; i++) {
            float v = dequantize_one(coef[i], qstep);
            recon[i] = have_pred ? pred[i] + v : v;
        }
    }
}

/* ========================================================================= */
/* §5  Motion estimation, compensation, reference buffer                     */
/* ========================================================================= */

#define C2DV_MAX_REFS 2u /* previous frame + one long-term reference */

typedef struct c2dv_refbuf {
    c2dv_planes ref[C2DV_MAX_REFS];
    uint32_t    frame_id[C2DV_MAX_REFS];
    bool        valid[C2DV_MAX_REFS];
} c2dv_refbuf;

static void refbuf_init(c2dv_refbuf *rb, uint32_t w, uint32_t h, uint32_t nch)
{
    for (uint32_t i = 0; i < C2DV_MAX_REFS; i++) {
        planes_alloc(&rb->ref[i], w, h, nch);
        rb->valid[i] = false;
        rb->frame_id[i] = 0;
    }
}

static void refbuf_free(c2dv_refbuf *rb)
{
    for (uint32_t i = 0; i < C2DV_MAX_REFS; i++) planes_free(&rb->ref[i]);
}

/* Motion-compensated prediction of a tile from reference plane `ref` at integer
 * offset (dx,dy). Edge-clamped. */
/* Motion compensation. dx/dy are in QUARTER-PEL units: the integer part is the
 * pixel offset, the low 2 bits select a sub-pixel phase (0,1/4,1/2,3/4)
 * interpolated bilinearly from the reference. Sub-pixel MC sharply cuts the
 * INTER residual energy of fractional motion (the standard multi-dB win).
 * Integer MVs (low bits 0) take the fast memcpy path; same routine encode+decode. */
static inline float mc_sample(const float *ref, uint32_t pw, uint32_t ph,
                              int sx, int sy)
{
    if (sx < 0) sx = 0; else if (sx >= (int)pw) sx = (int)pw - 1;
    if (sy < 0) sy = 0; else if (sy >= (int)ph) sy = (int)ph - 1;
    return ref[(size_t)sy * pw + sx];
}

static void mc_predict(const float *ref, uint32_t pw, uint32_t ph,
                       uint32_t tx, uint32_t ty, int dx, int dy, float *pred)
{
    int ix = dx >> 2, iy = dy >> 2;          /* integer-pel part (floor) */
    int px = dx & 3, py = dy & 3;            /* quarter-pel phase 0..3 */
    int ox = (int)(tx * TILE_N) + ix;
    int oy = (int)(ty * TILE_N) + iy;

    if (!px && !py) {
        /* Integer-pel: fast path (vectorizable memcpy when fully in-bounds). */
        if (ox >= 0 && oy >= 0 && ox + TILE_N <= (int)pw && oy + TILE_N <= (int)ph) {
            for (int y = 0; y < TILE_N; y++)
                memcpy(pred + (size_t)y * TILE_N,
                       ref + (size_t)(oy + y) * pw + ox, TILE_N * sizeof(float));
            return;
        }
        for (int y = 0; y < TILE_N; y++)
            for (int x = 0; x < TILE_N; x++)
                pred[y * TILE_N + x] = mc_sample(ref, pw, ph, ox + x, oy + y);
        return;
    }

    /* Sub-pel: separable bilinear. Horizontal weights (4-px,px)/4, vertical
     * (4-py,py)/4; right/down tap offset is 1 px when the phase is nonzero. */
    float wxr = px * 0.25f, wxl = 1.0f - wxr;
    float wyd = py * 0.25f, wyl = 1.0f - wyd;
    int sx1 = px ? 1 : 0, sy1 = py ? 1 : 0;
    bool inb = ox >= 0 && oy >= 0 && ox + TILE_N + 1 <= (int)pw
                                  && oy + TILE_N + 1 <= (int)ph;
    if (inb) {
        for (int y = 0; y < TILE_N; y++) {
            const float *r0 = ref + (size_t)(oy + y) * pw + ox;
            const float *r1 = r0 + (sy1 ? pw : 0);
            for (int x = 0; x < TILE_N; x++) {
                float top = wxl * r0[x] + wxr * r0[x + sx1];
                float bot = wxl * r1[x] + wxr * r1[x + sx1];
                pred[y * TILE_N + x] = wyl * top + wyd * bot;
            }
        }
        return;
    }
    for (int y = 0; y < TILE_N; y++)
        for (int x = 0; x < TILE_N; x++) {
            float a = mc_sample(ref, pw, ph, ox + x,       oy + y);
            float b = mc_sample(ref, pw, ph, ox + x + sx1, oy + y);
            float c = mc_sample(ref, pw, ph, ox + x,       oy + y + sy1);
            float d = mc_sample(ref, pw, ph, ox + x + sx1, oy + y + sy1);
            float top = wxl * a + wxr * b, bot = wxl * c + wxr * d;
            pred[y * TILE_N + x] = wyl * top + wyd * bot;
        }
}


/* SAD of cur_tile against the motion-compensated reference at (dx,dy), computed
 * directly from `ref` (no intermediate prediction buffer) with early-out: as
 * soon as the running SAD exceeds `limit` we stop and return a value > limit.
 * `row_step` subsamples rows during search (step=2 estimates on half the rows
 * and doubles; the search inner loop is the #1 encode hot spot and the estimate
 * is accurate enough to rank candidates). Use step=1 for the final SAD. */
static float mc_sad_step(const float *cur_tile, const float *ref, uint32_t pw,
                         uint32_t ph, uint32_t tx, uint32_t ty,
                         int dx, int dy, float limit, int row_step)
{
    float s = 0.0f;
    int ox = (int)(tx * TILE_N) + dx;
    int oy = (int)(ty * TILE_N) + dy;
    float scale = (float)row_step;
    float slim = limit / scale; /* compare in subsampled space */
    if (ox >= 0 && oy >= 0 && ox + TILE_N <= (int)pw && oy + TILE_N <= (int)ph) {
        for (int y = 0; y < TILE_N; y += row_step) {
            const float *rrow = ref + (size_t)(oy + y) * pw + ox;
            const float *crow = cur_tile + (size_t)y * TILE_N;
#if defined(__ARM_NEON)
            /* |c-x| per lane via vabdq, 4 accumulators for ILP (TILE_N=128). */
            float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
            for (int x = 0; x < TILE_N; x += 16) {
                a0 = vaddq_f32(a0, vabdq_f32(vld1q_f32(crow+x),    vld1q_f32(rrow+x)));
                a1 = vaddq_f32(a1, vabdq_f32(vld1q_f32(crow+x+4),  vld1q_f32(rrow+x+4)));
                a2 = vaddq_f32(a2, vabdq_f32(vld1q_f32(crow+x+8),  vld1q_f32(rrow+x+8)));
                a3 = vaddq_f32(a3, vabdq_f32(vld1q_f32(crow+x+12), vld1q_f32(rrow+x+12)));
            }
            s += vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1), vaddq_f32(a2,a3)));
#else
            for (int x = 0; x < TILE_N; x++) s += fabsf(crow[x] - rrow[x]);
#endif
            if (s >= slim) return s * scale;
        }
        return s * scale;
    }
    for (int y = 0; y < TILE_N; y += row_step) {
        int sy = oy + y;
        if (sy < 0) sy = 0; else if (sy >= (int)ph) sy = (int)ph - 1;
        const float *rrow = ref + (size_t)sy * pw;
        const float *crow = cur_tile + (size_t)y * TILE_N;
        for (int x = 0; x < TILE_N; x++) {
            int sx = ox + x;
            if (sx < 0) sx = 0; else if (sx >= (int)pw) sx = (int)pw - 1;
            s += fabsf(crow[x] - rrow[sx]);
        }
        if (s >= slim) return s * scale;
    }
    return s * scale;
}

static inline float mc_sad_at(const float *cur_tile, const float *ref, uint32_t pw,
                              uint32_t ph, uint32_t tx, uint32_t ty,
                              int dx, int dy, float limit)
{
    return mc_sad_step(cur_tile, ref, pw, ph, tx, ty, dx, dy, limit, 1);
}

/* Full SAD against a sub-pel motion-compensated prediction (qdx/qdy in
 * quarter-pel units). Used for the sub-pel refinement after integer search. */
static float mc_sad_subpel(const float *cur_tile, const float *ref, uint32_t pw,
                           uint32_t ph, uint32_t tx, uint32_t ty, int qdx, int qdy)
{
    static _Thread_local float pred[TILE_PIX];
    mc_predict(ref, pw, ph, tx, ty, qdx, qdy, pred);
    float s = 0.0f;
    for (int i = 0; i < TILE_PIX; i++) s += fabsf(cur_tile[i] - pred[i]);
    return s;
}

/* Diamond integer-pel search + half-pel + quarter-pel refinement on the luma
 * plane around a seed MV. seed_dx/dy and best_dx/dy are in QUARTER-PEL units;
 * range is in pixels. Returns the best quarter-pel MV and its full SAD. */
static void mc_search(const float *cur_tile, const float *ref, uint32_t pw,
                      uint32_t ph, uint32_t tx, uint32_t ty,
                      int seed_dx, int seed_dy, int range,
                      int *best_dx, int *best_dy, float *best_sad)
{
    /* Integer-pel diamond first (pixel units = quarter-pel >> 2). */
    int bdx = seed_dx >> 2, bdy = seed_dy >> 2;
    float bsad = mc_sad_at(cur_tile, ref, pw, ph, tx, ty, bdx, bdy, 1e30f);

    if (bsad < (float)TILE_PIX * 0.75f) {
        *best_dx = bdx * 4; *best_dy = bdy * 4; *best_sad = bsad;
        return;
    }

    float bsad_est = mc_sad_step(cur_tile, ref, pw, ph, tx, ty, bdx, bdy, 1e30f, 2);
    int step = range;
    while (step >= 1) {
        int cx = bdx, cy = bdy;
        const int dxs[4] = { step, -step, 0, 0 };
        const int dys[4] = { 0, 0, step, -step };
        for (int k = 0; k < 4; k++) {
            int ndx = cx + dxs[k], ndy = cy + dys[k];
            if (ndx < -range || ndx > range || ndy < -range || ndy > range)
                continue;
            float sad = mc_sad_step(cur_tile, ref, pw, ph, tx, ty, ndx, ndy, bsad_est, 2);
            if (sad < bsad_est) { bsad_est = sad; bdx = ndx; bdy = ndy; }
        }
        if (bdx == cx && bdy == cy) step /= 2;
    }

    /* Two-stage sub-pel refinement around the integer winner (quarter-pel units).
     * Stage 1: 8 half-pel neighbours (±2 qpel). Stage 2: 8 quarter-pel neighbours
     * (±1 qpel) around the stage-1 winner. Each tests the full SAD. */
    const int nx8[8] = { -1, 1, 0, 0, -1, 1, -1, 1 };
    const int ny8[8] = {  0, 0,-1, 1, -1,-1,  1, 1 };
    int cx = bdx * 4, cy = bdy * 4;
    float bc = mc_sad_at(cur_tile, ref, pw, ph, tx, ty, bdx, bdy, 1e30f);
    for (int s2 = 2; s2 >= 1; s2--) {        /* half-pel step then quarter-pel */
        int bx = cx, by = cy; float bb = bc;
        for (int k = 0; k < 8; k++) {
            int nx = cx + nx8[k]*s2, ny = cy + ny8[k]*s2;
            float sad = mc_sad_subpel(cur_tile, ref, pw, ph, tx, ty, nx, ny);
            if (sad < bb) { bb = sad; bx = nx; by = ny; }
        }
        cx = bx; cy = by; bc = bb;
    }
    *best_dx = cx; *best_dy = cy; *best_sad = bc;
}

/* Estimate a whole-frame global motion vector by searching the luma plane on a
 * coarse grid of sample tiles. Used when the engine supplies no global hint. */
static void estimate_global_mv(const float *cur, const float *ref,
                               uint32_t pw, uint32_t ph,
                               uint32_t tiles_x, uint32_t tiles_y,
                               int *gdx, int *gdy)
{
    /* Vote with a handful of interior tiles (independent searches). */
    int sum_dx = 0, sum_dy = 0, n = 0;
    uint32_t step_x = tiles_x > 4 ? tiles_x / 4 : 1;
    uint32_t step_y = tiles_y > 4 ? tiles_y / 4 : 1;
    uint32_t nx = (tiles_x + step_x - 1) / step_x;
    uint32_t ny = (tiles_y + step_y - 1) / step_y;
    uint32_t ns = nx * ny;
#if defined(C2DV_HAVE_OPENMP)
    #pragma omp parallel for reduction(+:sum_dx,sum_dy,n) schedule(dynamic,1)
#endif
    for (uint32_t s = 0; s < ns; s++) {
        uint32_t tx = (s % nx) * step_x, ty = (s / nx) * step_y;
        float cur_tile[TILE_PIX];
        tile_extract(cur, pw, ph, tx, ty, cur_tile);
        int dx, dy; float sad;
        mc_search(cur_tile, ref, pw, ph, tx, ty, 0, 0, 16, &dx, &dy, &sad);
        sum_dx += dx; sum_dy += dy; n++;
    }
    *gdx = n ? (int)lroundf((float)sum_dx / n) : 0;
    *gdy = n ? (int)lroundf((float)sum_dy / n) : 0;
}

/* ========================================================================= */
/* §6  Frame assembly: encoder/decoder objects, tiling, mode decision, GDR   */
/* ========================================================================= */

/* Frame header (after C2DF magic):
 *   u8  version_major, u8 version_minor
 *   u8  profile, u8 flags_low (frame flags)
 *   u32 width, u32 height
 *   u8  bit_depth, u8 n_channels, u8 frame_type, u8 gdr_band
 *   u32 frame_id
 *   f32 qstep                      (frame base quantizer step)
 *   i16 global_dx, i16 global_dy   (global motion)
 *   u32 tiles_x, u32 tiles_y
 *   --- tile directory: tiles_x*tiles_y entries ---
 *     u8  mode
 *     u8  ref_id
 *     u8  n_lod_layers
 *     u8  chroma
 *     i16 mv_dx, i16 mv_dy
 *     u32 body_offset (from start of frame), u32 body_length
 *   --- tile bodies (concatenated) ---
 *     each: per-channel coded bodies (channel count from header)
 */

/* Fixed frame-header size in bytes:
 *   magic(4) vmaj(1) vmin(1) profile(1) flags(1) w(4) h(4) bitdepth(1) nch(1)
 *   ftype(1) gdr(1) frame_id(4) qstep(4) gdx(2) gdy(2) tiles_x(4) tiles_y(4) */
#define C2DV_FRAME_HDR_BYTES 40u
/* Per-tile directory entry size: mode(1) ref(1) layers(1) chroma(1) mvx(2)
 * mvy(2) offset(4) length(4) reserved(2) = 18. */
#define C2DV_DIR_ENTRY_BYTES 18u

struct c2dv_encoder {
    c2dv_encoder_config cfg;
    uint32_t  tiles_x, tiles_y;
    uint32_t  n_channels;
    bool      use_ycocg;
    c2dv_refbuf refs;
    uint32_t  frame_counter;
    uint32_t  gdr_col;       /* next GDR column band to force-INTRA */
    bool      force_idr;
    /* rate control state */
    double    vbv_fullness;  /* leaky-bucket bits */
    double    vbv_size;
    double    bits_per_frame;
    float     cur_qstep;
    /* RC feedback: correction factor from observed vs target bytes, and the
     * last frame's target so rc_update can learn the model error. */
    double    rc_correction;  /* multiplies the model's estimated bytes */
    double    last_target_bytes;
    /* scratch */
    uint8_t  *rans_scratch;
    size_t    rans_cap;
    /* pending feedback */
    uint32_t  ltr_ack_frame;
    bool      have_ltr_ack;
    uint32_t *recover_tiles;
    uint32_t  n_recover;
    uint32_t  recover_cap;
    /* GPU offload (NULL backends = CPU path). */
    c2dv_accel accel;
};

struct c2dv_decoder {
    c2dv_decoder_config cfg;
    uint32_t   width, height;
    uint32_t   tiles_x, tiles_y;
    uint32_t   n_channels;
    bool       use_ycocg;
    c2dv_refbuf refs;
    bool       initialized;
    /* GPU offload (NULL backends = CPU path). */
    c2dv_accel accel;
};

/* Forward decl for rate control (defined in §7). */
static float rc_pick_qstep(c2dv_encoder *enc, const c2dv_planes *pl,
                           c2dv_frame_type ftype);
static void  rc_update(c2dv_encoder *enc, size_t frame_bytes);

/* Decide the coding mode for one tile given candidate predictions. Returns the
 * chosen mode and fills mv. Cheap SAD-threshold + cost heuristic (real RDO is a
 * v2 refinement). */
static c2dv_tile_mode decide_tile_mode(
    const float *cur_luma_tile, const float *ref_luma,
    uint32_t pw, uint32_t ph, uint32_t tx, uint32_t ty,
    int global_dx, int global_dy,
    const int16_t *engine_mv, bool ref_valid, bool force_intra,
    c2dv_profile profile, int *mv_dx, int *mv_dy)
{
    *mv_dx = 0; *mv_dy = 0;
    if (force_intra || !ref_valid || profile == C2DV_PROFILE_BASELINE)
        return C2DV_MODE_INTRA;

    /* SKIP test against colocated reference (zero MV). */
    float sad0 = mc_sad_at(cur_luma_tile, ref_luma, pw, ph, tx, ty, 0, 0, 1e30f);
    const float skip_thresh = (float)TILE_PIX * 1.5f; /* avg |diff| < 1.5 */
    if (sad0 < skip_thresh) return C2DV_MODE_SKIP;

    /* INTER: search around engine MV (if given) else global MV. Seeds are
     * integer-pel from the engine/global estimator; mc_search wants quarter-pel. */
    int seed_dx = global_dx * 4, seed_dy = global_dy * 4;
    if (engine_mv) { seed_dx = engine_mv[0] * 4; seed_dy = engine_mv[1] * 4; }
    int bdx, bdy; float bsad;  /* returned in quarter-pel units */
    mc_search(cur_luma_tile, ref_luma, pw, ph, tx, ty, seed_dx, seed_dy, 24,
              &bdx, &bdy, &bsad);

    /* DELTA is the special case of INTER with zero MV; pick the cheaper. */
    float delta_sad = sad0;
    /* Heuristic: a tile whose best motion residual is still large is better as
     * INTRA (residual coding would cost more than a fresh intra). */
    const float intra_pref = (float)TILE_PIX * 24.0f;
    if (bsad > intra_pref && delta_sad > intra_pref)
        return C2DV_MODE_INTRA;

    if (bsad + (float)TILE_PIX * 0.5f < delta_sad) {
        *mv_dx = bdx; *mv_dy = bdy;
        return C2DV_MODE_INTER;
    }
    return C2DV_MODE_DELTA;
}

/* Per-tile metadata gathered during encode. */
typedef struct enc_tile_meta {
    c2dv_tile_mode mode;
    uint8_t        ref_id;
    uint8_t        n_layers;
    c2dv_chroma    chroma;
    int16_t        mv_dx, mv_dy;
    uint32_t       body_off;  /* offset within the bodies blob */
    uint32_t       body_len;
} enc_tile_meta;

/* Encode one frame into `out`. Returns bytes written, 0 on overflow. */
static size_t encode_frame(c2dv_encoder *enc, const c2dv_planes *pl,
                           const c2dv_frame_sideinfo *side,
                           uint8_t *out, size_t out_cap)
{
    uint32_t TX = enc->tiles_x, TY = enc->tiles_y, NT = TX * TY;
    uint32_t pw = pl->width, ph = pl->height;
    uint32_t nch = enc->n_channels;

    /* Determine frame type. */
    bool idr = enc->force_idr || !enc->refs.valid[0]
             || (side && side->scene_cut)
             || ((enc->cfg.flags & C2DV_FLAG_GDR) == 0
                 && enc->frame_counter == 0);
    c2dv_frame_type ftype = idr ? C2DV_FRAME_IDR : C2DV_FRAME_INTER;

    struct timespec ep0, ep1;
    bool eprobe0 = getenv("C2DV_ENC_PROBE") != NULL;
    if (eprobe0) clock_gettime(CLOCK_MONOTONIC, &ep0);
    /* Rate control: pick the base quantizer for this frame. */
    float qstep = rc_pick_qstep(enc, pl, ftype);
    enc->cur_qstep = qstep;

    /* Global motion. */
    int gdx = 0, gdy = 0;
    if (!idr && enc->refs.valid[0]) {
        if (side && side->has_global) { gdx = side->global_dx; gdy = side->global_dy; }
        else estimate_global_mv(pl->plane[0], enc->refs.ref[0].plane[0],
                                pw, ph, TX, TY, &gdx, &gdy);
    }

    /* GDR: which column band is force-INTRA this frame. */
    bool gdr = (enc->cfg.flags & C2DV_FLAG_GDR) != 0;
    uint32_t gdr_band = gdr ? enc->gdr_col : 0;

    enc_tile_meta *meta = c2dv_calloc(NT * sizeof(enc_tile_meta));

    /* Reconstruction target for this frame -> next reference. */
    c2dv_planes recon_frame;
    planes_alloc(&recon_frame, pw, ph, nch);

    /* Each tile encodes into its own private body buffer so the per-tile loop
     * parallelizes cleanly; bodies are concatenated in order afterward. A tile
     * body is bounded by per-channel worst case (all INTRA + escapes). */
    size_t tile_body_cap = (size_t)TILE_PIX * nch * 8 + 4096;
    uint8_t *tile_bodies = c2dv_alloc((size_t)NT * tile_body_cap);
    /* GPU rANS shares one device context (not thread-safe); only parallelize the
     * CPU path. EXCEPTION: the GPU-native profile with a PARALLEL entropy backend
     * (bypass/Rice) does its entropy on the CPU (thread-safe) and only the
     * forward transform would touch the GPU — and we run that transform on CPU
     * here too (per-tile, but across all cores), so the loop can parallelize.
     * This avoids the serial+per-tile-dispatch worst case for GPU-native encode. */
    bool gpn_parallel_entropy = (enc->cfg.profile == C2DV_PROFILE_GPU_NATIVE)
                                && (enc->cfg.entropy_backend != C2DV_ENTROPY_RANS);
    bool serial = accel_active(&enc->accel) && !gpn_parallel_entropy;

    /* NOTE: a two-phase batched-BLAS IDR encode was implemented and measured
     * SLOWER (66ms vs 37ms): the matrix-unit GEMM saving is outweighed by the
     * serial transpose-repack in gpn_dct_batched_blas at full-frame scale, and
     * the per-tile parallel path already overlaps transform+quantize+entropy
     * across cores. Reverted — the per-tile loop wins for encode. (BLAS still
     * wins on the DECODE batched transform; see gpn_dct_batched_blas use there.) */

    bool eprobe = getenv("C2DV_ENC_PROBE") != NULL;
    struct timespec et0, et1;
    if (eprobe) { clock_gettime(CLOCK_MONOTONIC, &ep1);
        fprintf(stderr, "  [enc] prologue (rc_pick_qstep + global MV): %.2f ms\n",
                (ep1.tv_sec-ep0.tv_sec)*1e3+(ep1.tv_nsec-ep0.tv_nsec)/1e6); }
    if (eprobe) clock_gettime(CLOCK_MONOTONIC, &et0);
#if defined(C2DV_HAVE_OPENMP)
    #pragma omp parallel for schedule(dynamic, 1) if(!serial)
#endif
    for (uint32_t ti = 0; ti < NT; ti++) {
        uint32_t ty = ti / TX, tx = ti % TX;
        /* Per-thread tile scratch. */
        float cur_tile[TILE_PIX], pred_tile[TILE_PIX], recon_tile[TILE_PIX];
        /* Per-thread rANS scratch (CPU encode); GPU path uses its own. */
        static _Thread_local uint8_t *t_rans = NULL;
        static _Thread_local size_t t_rans_cap = 0;
        if (!t_rans) { t_rans_cap = (size_t)TILE_PIX * 8 + 4096; t_rans = c2dv_alloc(t_rans_cap); }

        tile_extract(pl->plane[0], pw, ph, tx, ty, cur_tile);

        bool force_intra = idr;
        if (gdr && tx == gdr_band) force_intra = true;
        for (uint32_t k = 0; k < enc->n_recover; k++)
            if (enc->recover_tiles[k] == ti) force_intra = true;

        const int16_t *emv = NULL;
        if (side && side->tile_mvs && side->n_tile_mvs == NT)
            emv = &side->tile_mvs[2 * ti];

        int mvx, mvy;
        c2dv_tile_mode mode = decide_tile_mode(
            cur_tile, enc->refs.valid[0] ? enc->refs.ref[0].plane[0] : NULL,
            pw, ph, tx, ty, gdx, gdy, emv, enc->refs.valid[0],
            force_intra, enc->cfg.profile, &mvx, &mvy);

        meta[ti].mode = mode;
        meta[ti].ref_id = 0;
        meta[ti].chroma = C2DV_CHROMA_444;
        meta[ti].mv_dx = (int16_t)mvx;
        meta[ti].mv_dy = (int16_t)mvy;
        meta[ti].n_layers = (mode == C2DV_MODE_INTRA) ? C2DV_N_LODS : 1;

        c2dv_bw tbw;
        bw_init(&tbw, tile_bodies + (size_t)ti * tile_body_cap, tile_body_cap);
        for (uint32_t c = 0; c < nch; c++) {
            tile_extract(pl->plane[c], pw, ph, tx, ty, cur_tile);
            const float *predp = NULL;
            if (mode == C2DV_MODE_SKIP || mode == C2DV_MODE_DELTA) {
                mc_predict(enc->refs.ref[0].plane[c], pw, ph, tx, ty, 0, 0, pred_tile);
                predp = pred_tile;
            } else if (mode == C2DV_MODE_INTER) {
                mc_predict(enc->refs.ref[0].plane[c], pw, ph, tx, ty, mvx, mvy, pred_tile);
                predp = pred_tile;
            }
            encode_channel_tile(&tbw, mode, cur_tile, predp, qstep,
                                enc->cfg.profile, t_rans, t_rans_cap,
                                recon_tile, &enc->accel,
                                gpn_block_size(enc->cfg.profile, enc->cfg.dct_block_log2),
                                enc->cfg.profile == C2DV_PROFILE_GPU_NATIVE
                                    ? enc->cfg.entropy_backend : 0);
            tile_store(recon_frame.plane[c], pw, ph, tx, ty, recon_tile);
        }
        meta[ti].body_len = (uint32_t)tbw.pos;
        if (tbw.overflow) meta[ti].body_len = 0xffffffffu; /* signal overflow */
    }
    if (eprobe) { clock_gettime(CLOCK_MONOTONIC, &et1);
        fprintf(stderr, "  [enc] tile loop (mode+MC+xform+quant+entropy): %.2f ms\n",
                (et1.tv_sec-et0.tv_sec)*1e3+(et1.tv_nsec-et0.tv_nsec)/1e6); et0 = et1; }

    /* Concatenate per-tile bodies in order. */
    size_t bodies_cap = out_cap;
    uint8_t *bodies = c2dv_alloc(bodies_cap);
    c2dv_bw bw_bodies;
    bw_init(&bw_bodies, bodies, bodies_cap);
    bool any_overflow = false;
    for (uint32_t ti = 0; ti < NT; ti++) {
        if (meta[ti].body_len == 0xffffffffu) { any_overflow = true; break; }
        meta[ti].body_off = (uint32_t)bw_bodies.pos;
        bw_bytes(&bw_bodies, tile_bodies + (size_t)ti * tile_body_cap, meta[ti].body_len);
    }
    c2dv_free(tile_bodies);
    if (any_overflow) {
        c2dv_free(bodies); c2dv_free(meta); planes_free(&recon_frame);
        return 0;
    }

    /* ---- assemble the frame: magic + header + directory + bodies ---- */
    c2dv_bw w;
    bw_init(&w, out, out_cap);
    bw_bytes(&w, (const uint8_t *)C2DV_MAGIC_FRAME, 4);
    bw_u8(&w, (uint8_t)C2DV_VERSION_MAJOR);
    bw_u8(&w, (uint8_t)C2DV_VERSION_MINOR);
    /* profile in bits 0-1; GPU-native entropy backend (0-2) in bits 2-4. */
    {
        uint8_t pe = (uint8_t)(enc->cfg.profile & 0x3);
        if (enc->cfg.profile == C2DV_PROFILE_GPU_NATIVE)
            pe |= (uint8_t)((enc->cfg.entropy_backend & 0x7) << 2);
        bw_u8(&w, pe);
    }
    /* flags occupy bits 0-4; pack the GPU-native DCT block-size log2 (3/4/5)
     * into bits 5-7 so the decoder can recover the block size from the header. */
    {
        uint8_t fb = (uint8_t)(enc->cfg.flags & 0x1f);
        int bs = gpn_block_size(enc->cfg.profile, enc->cfg.dct_block_log2);
        uint8_t blog = bs ? (uint8_t)(bs == 8 ? 3 : bs == 32 ? 5 : 4) : 0;
        bw_u8(&w, (uint8_t)(fb | (blog << 5)));
    }
    bw_u32(&w, pw);
    bw_u32(&w, ph);
    bw_u8(&w, enc->cfg.bit_depth);
    bw_u8(&w, (uint8_t)nch);
    bw_u8(&w, (uint8_t)ftype);
    bw_u8(&w, (uint8_t)gdr_band);
    bw_u32(&w, enc->frame_counter);
    bw_f32(&w, qstep);
    bw_u16(&w, (uint16_t)(int16_t)gdx);
    bw_u16(&w, (uint16_t)(int16_t)gdy);
    bw_u32(&w, TX);
    bw_u32(&w, TY);

    /* Directory: fixed C2DV_DIR_ENTRY_BYTES/entry. body_off is relative to the
     * START of the bodies blob; the absolute frame offset is known once the
     * header+directory size is fixed. */
    size_t dir_start = w.pos;
    C2DV_ASSERT(dir_start == C2DV_FRAME_HDR_BYTES);
    size_t dir_size = (size_t)NT * C2DV_DIR_ENTRY_BYTES;
    size_t bodies_abs = dir_start + dir_size;
    for (uint32_t ti = 0; ti < NT; ti++) {
        bw_u8(&w, (uint8_t)meta[ti].mode);
        bw_u8(&w, meta[ti].ref_id);
        bw_u8(&w, meta[ti].n_layers);
        bw_u8(&w, (uint8_t)meta[ti].chroma);
        bw_u16(&w, (uint16_t)meta[ti].mv_dx);
        bw_u16(&w, (uint16_t)meta[ti].mv_dy);
        bw_u32(&w, (uint32_t)(bodies_abs + meta[ti].body_off));
        bw_u32(&w, meta[ti].body_len);
        bw_u16(&w, 0); /* reserved */
    }
    bw_bytes(&w, bodies, bw_bodies.pos);

    size_t frame_len = w.pos;
    bool ok = !w.overflow && !bw_bodies.overflow;

    /* Advance reference buffer with the reconstruction. */
    if (ok) {
        for (uint32_t c = 0; c < nch; c++)
            memcpy(enc->refs.ref[0].plane[c], recon_frame.plane[c],
                   (size_t)pw * ph * sizeof(float));
        enc->refs.valid[0] = true;
        enc->refs.frame_id[0] = enc->frame_counter;
        /* Maintain LTR slot from acked frame. */
        if ((enc->cfg.flags & C2DV_FLAG_LTR) && enc->have_ltr_ack) {
            for (uint32_t c = 0; c < nch; c++)
                memcpy(enc->refs.ref[1].plane[c], recon_frame.plane[c],
                       (size_t)pw * ph * sizeof(float));
            enc->refs.valid[1] = true;
            enc->refs.frame_id[1] = enc->frame_counter;
            enc->have_ltr_ack = false;
        }
    }

    /* Post-frame bookkeeping. */
    enc->frame_counter++;
    enc->force_idr = false;
    enc->n_recover = 0;
    if (gdr) enc->gdr_col = (enc->gdr_col + 1) % TX;
    if (ok) rc_update(enc, frame_len);

    planes_free(&recon_frame);
    c2dv_free(bodies);
    c2dv_free(meta);
    return ok ? frame_len : 0;
}


/* ---- batched GPU frame decode -------------------------------------------- */

/* Byte length of the coefficient-layer body at r->pos (without consuming). */
static size_t coef_layer_span(const c2dv_br *r)
{
    c2dv_br t = *r; size_t s = t.pos; skip_coef_layer(&t); return t.pos - s;
}

/* Fully batched GPU decode at full resolution (max_lod == 0):
 *   1) gather every coded layer -> one rANS decode dispatch -> frame coef buffer
 *   2) dequant + inverse transform, batched per class (all INTRA tiles' DWT in
 *      one dispatch; all DELTA/INTER tiles' DCT in one dispatch)
 *   3) parallel scatter: MC + residual add into the output planes
 * Collapses the per-tile dispatch storm into ~4 dispatches. */
static void decode_frame_gpu(c2dv_decoder *dec, const uint8_t *in, size_t in_len,
                             const enc_tile_meta *meta, uint32_t NT, uint32_t TX,
                             uint32_t nch, uint32_t pw, uint32_t ph,
                             c2dv_profile profile, float qstep, bool have_ref,
                             int gpn_block, uint8_t entropy_backend,
                             c2dv_planes *out_planes)
{
    c2dv_accel *ac = &dec->accel;
    bool baseline = (profile == C2DV_PROFILE_BASELINE);
    /* INTRA layer sizes: GPU-native uses the matmul-DCT frequency-band layout,
     * the wavelet profiles use the subband-LOD layout. */
    uint32_t intra_sizes[C2DV_N_LODS];
    if (gpn_block) gpn_layer_sizes(gpn_block, intra_sizes);
    else           intra_layer_sizes(intra_sizes);
    uint32_t n_items = NT * nch;

    int   *item_class = c2dv_alloc(n_items * sizeof(int)); /* 0 skip,1 intra,2 dct,3 raw,4 gpn */
    uint32_t *item_coef = c2dv_alloc(n_items * sizeof(uint32_t));

    uint32_t max_layers = n_items * C2DV_N_LODS;
    uint32_t *desc = c2dv_alloc(max_layers * 2 * sizeof(uint32_t));
    uint32_t *coff = c2dv_alloc(max_layers * sizeof(uint32_t));
    /* Per-layer entropy backend: only GPU-native INTRA layers use the parallel
     * backend; DELTA/INTER/RAW residual layers are always rANS. */
    uint8_t *lbackend = c2dv_alloc(max_layers * sizeof(uint8_t));
    /* For the zero-copy resident path: each layer's gpn tile-slot (or -1), so
     * entropy can decode straight into the resident coef buffer at slot*TILE_PIX. */
    int *lgpn_slot = c2dv_alloc(max_layers * sizeof(int));
    int *item_gpn_slot = c2dv_alloc(n_items * sizeof(int));
    for (uint32_t i = 0; i < n_items; i++) item_gpn_slot[i] = -1;
    uint32_t n_layers = 0, coef_total = 0, gpn_count = 0;

    for (uint32_t ti = 0; ti < NT; ti++) {
        c2dv_br tr; br_init(&tr, in + meta[ti].body_off, meta[ti].body_len);
        c2dv_tile_mode mode = meta[ti].mode;
        for (uint32_t c = 0; c < nch; c++) {
            uint32_t it = ti * nch + c;
            if (mode == C2DV_MODE_SKIP) { item_class[it] = 0; continue; }
            item_coef[it] = coef_total;
            if (mode == C2DV_MODE_INTRA) {
                item_class[it] = gpn_block ? 4 : 1;
                int slot = gpn_block ? (int)gpn_count++ : -1;
                item_gpn_slot[it] = slot;
                uint32_t off = 0;
                for (uint32_t l = 0; l < meta[ti].n_layers; l++) {
                    size_t lstart = tr.pos;
                    if (gpn_block && entropy_backend != C2DV_ENTROPY_RANS)
                        skip_gpn_layer(&tr, entropy_backend);
                    else
                        tr.pos += coef_layer_span(&tr);
                    desc[n_layers*2+0] = meta[ti].body_off + (uint32_t)lstart;
                    desc[n_layers*2+1] = intra_sizes[l];
                    coff[n_layers]     = coef_total + off;
                    lbackend[n_layers] = gpn_block ? entropy_backend : C2DV_ENTROPY_RANS;
                    lgpn_slot[n_layers] = (slot >= 0) ? (int)(slot * TILE_PIX + off) : -1;
                    n_layers++;
                    off += intra_sizes[l];
                }
                coef_total += TILE_PIX;
            } else {
                item_class[it] = (mode == C2DV_MODE_RAW) ? 3 : 2;
                size_t span = coef_layer_span(&tr);
                desc[n_layers*2+0] = meta[ti].body_off + (uint32_t)tr.pos;
                desc[n_layers*2+1] = TILE_PIX;
                coff[n_layers]     = coef_total;
                lbackend[n_layers] = C2DV_ENTROPY_RANS; /* residuals always rANS */
                lgpn_slot[n_layers] = -1;
                n_layers++;
                tr.pos += span;
                coef_total += TILE_PIX;
            }
        }
    }

    int32_t *coef = c2dv_alloc((size_t)(coef_total ? coef_total : 1) * sizeof(int32_t));
    if (coef_total) memset(coef, 0, (size_t)coef_total * sizeof(int32_t));
    bool probe = getenv("C2DV_GPU_PROBE") != NULL;
    struct timespec t0, t1;

    /* ZERO-COPY resident path: with a GPU-native backend + parallel entropy, the
     * gpn INTRA coefficients are decoded DIRECTLY into the resident GPU coef
     * buffer (host-visible on UMA) at their tile-slot offsets — no host coef
     * buffer, no gather, no copy-in. Residual layers still use host `coef`. */
    /* Zero-copy resident path needs a host-visible resident coef buffer (UMA;
     * Metal). Vulkan returns NULL here and uses the copy-based fused path. */
    bool resident = accel_can_gpn(ac) && gpn_count > 0
                    && entropy_backend != C2DV_ENTROPY_RANS;
    int32_t *gpn_coef = resident ? accel_gpn_coef_ptr(ac, gpn_count) : NULL;
    resident = resident && (gpn_coef != NULL);
    if (resident)
        memset(gpn_coef, 0, (size_t)gpn_count * TILE_PIX * sizeof(int32_t));

    if (probe) clock_gettime(CLOCK_MONOTONIC, &t0);
    if (n_layers) {
        if (entropy_backend != C2DV_ENTROPY_RANS) {
            /* Mixed backends: GPU-native INTRA layers use the parallel coder,
             * residual layers stay rANS. All layers are independent, so decode
             * each in parallel on CPU. gpn layers write straight into the
             * resident buffer (zero-copy); residuals into host `coef`. */
            #if defined(C2DV_HAVE_OPENMP)
            #pragma omp parallel for schedule(dynamic, 16)
            #endif
            for (uint32_t l = 0; l < n_layers; l++) {
                c2dv_br lr; br_init(&lr, in + desc[l*2+0], (size_t)1 << 30);
                int32_t *dst = (resident && lgpn_slot[l] >= 0)
                                   ? gpn_coef + lgpn_slot[l] : coef + coff[l];
                decode_gpn_layer(&lr, dst, desc[l*2+1], lbackend[l]);
            }
        } else {
            accel_rans_decode_batch(ac, in, in_len, desc, coff, n_layers,
                                    coef, coef_total);
        }
    }
    if (probe) { clock_gettime(CLOCK_MONOTONIC, &t1);
        fprintf(stderr, "  [probe] entropy decode: %.2f ms (%u layers, backend %u)\n",
                (t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6, n_layers, entropy_backend);
        t0 = t1; }

    float *recon = c2dv_alloc((size_t)n_items * TILE_PIX * sizeof(float));
    uint32_t *wav_idx = c2dv_alloc(n_items * sizeof(uint32_t));
    uint32_t *dct_idx = c2dv_alloc(n_items * sizeof(uint32_t));
    uint32_t *gpn_idx = c2dv_alloc(n_items * sizeof(uint32_t));
    uint32_t n_wav = 0, n_dct = 0, n_gpn = 0;
    for (uint32_t it = 0; it < n_items; it++) {
        float *slot = recon + (size_t)it * TILE_PIX;
        const int32_t *ic = coef + item_coef[it];
        switch (item_class[it]) {
            case 1: intra_dequantize(ic, qstep, slot); wav_idx[n_wav++] = it; break;
            case 2: dct_dequantize_to_spatial(ic, qstep, slot); dct_idx[n_dct++] = it; break;
            case 3: for (uint32_t i = 0; i < TILE_PIX; i++) slot[i] = dequantize_one(ic[i], qstep); break;
            case 4: gpn_idx[n_gpn++] = it; break; /* fused below (no CPU scatter) */
            default: break;
        }
    }

    /* GPU-native INTRA: fused scatter+dequant+inverse-matmul-DCT over all tiles.
     * Gather the layered coefficients contiguously, run ONE fused command buffer
     * over persistent buffers (the high-AI, low-overhead GPU path), scatter the
     * spatial tiles back. CPU fallback when no GPU-native backend present. */
    if (n_gpn) {
        if (probe) clock_gettime(CLOCK_MONOTONIC, &t0);
        if (resident) {
            /* Coefficients already in the resident buffer (decoded in place).
             * Run scatter+iDCT in place; read tiles straight from the resident
             * tiles pointer — NO copy-in, NO gather. */
            float *tiles = accel_gpn_run_fused(ac, gpn_count, gpn_block,
                                               C2DV_N_LODS, qstep);
            for (uint32_t k = 0; k < n_gpn; k++) {
                int slot = item_gpn_slot[gpn_idx[k]];
                memcpy(recon + (size_t)gpn_idx[k]*TILE_PIX,
                       tiles + (size_t)slot*TILE_PIX, TILE_PIX * sizeof(float));
            }
        } else {
            /* rANS-entropy GPU-native, or no zero-copy support: gather coefs and
             * use the copy-based fused path / CPU fallback. */
            int32_t *cin = c2dv_alloc((size_t)n_gpn * TILE_PIX * sizeof(int32_t));
            float   *buf = c2dv_alloc((size_t)n_gpn * TILE_PIX * sizeof(float));
            for (uint32_t k = 0; k < n_gpn; k++)
                memcpy(cin + (size_t)k*TILE_PIX, coef + item_coef[gpn_idx[k]],
                       TILE_PIX * sizeof(int32_t));
            if (accel_can_gpn(ac)) {
                accel_gpn_decode_fused(ac, cin, n_gpn, gpn_block, C2DV_N_LODS, qstep, buf);
            } else {
#ifdef C2DV_HAVE_ACCELERATE
                /* CPU path: scatter+dequant each tile, then ONE batched matmul-
                 * DCT inverse over all tiles via Accelerate (AMX/SME, ~2.1x). */
                #if defined(C2DV_HAVE_OPENMP)
                #pragma omp parallel for schedule(static)
                #endif
                for (uint32_t k = 0; k < n_gpn; k++)
                    gpn_dequantize_to_spatial_ex(cin + (size_t)k*TILE_PIX, qstep,
                                                 gpn_block, 1.0f, C2DV_N_LODS,
                                                 buf + (size_t)k*TILE_PIX);
                gpn_dct_batched_blas(buf, (int)n_gpn, gpn_block, true);
#else
                #if defined(C2DV_HAVE_OPENMP)
                #pragma omp parallel for schedule(static)
                #endif
                for (uint32_t k = 0; k < n_gpn; k++)
                    gpn_dequantize(cin + (size_t)k*TILE_PIX, qstep, gpn_block,
                                   C2DV_N_LODS, buf + (size_t)k*TILE_PIX);
#endif
            }
            for (uint32_t k = 0; k < n_gpn; k++)
                memcpy(recon + (size_t)gpn_idx[k]*TILE_PIX, buf + (size_t)k*TILE_PIX,
                       TILE_PIX * sizeof(float));
            c2dv_free(cin); c2dv_free(buf);
        }
        if (probe) { clock_gettime(CLOCK_MONOTONIC, &t1);
            fprintf(stderr, "  [probe] fused scatter+iDCT: %.2f ms (%u tiles, resident=%d)\n",
                    (t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6, n_gpn, resident); }
    }

    if (n_wav) {
        float *buf = c2dv_alloc((size_t)n_wav * TILE_PIX * sizeof(float));
        for (uint32_t k = 0; k < n_wav; k++)
            memcpy(buf + (size_t)k*TILE_PIX, recon + (size_t)wav_idx[k]*TILE_PIX, TILE_PIX*sizeof(float));
        accel_dwt_inverse(ac, buf, n_wav, baseline, C2DV_N_DWT_LEVELS);
        for (uint32_t k = 0; k < n_wav; k++)
            memcpy(recon + (size_t)wav_idx[k]*TILE_PIX, buf + (size_t)k*TILE_PIX, TILE_PIX*sizeof(float));
        c2dv_free(buf);
    }
    if (n_dct) {
        float *buf = c2dv_alloc((size_t)n_dct * TILE_PIX * sizeof(float));
        for (uint32_t k = 0; k < n_dct; k++)
            memcpy(buf + (size_t)k*TILE_PIX, recon + (size_t)dct_idx[k]*TILE_PIX, TILE_PIX*sizeof(float));
        accel_dct_inverse(ac, buf, n_dct);
        for (uint32_t k = 0; k < n_dct; k++)
            memcpy(recon + (size_t)dct_idx[k]*TILE_PIX, buf + (size_t)k*TILE_PIX, TILE_PIX*sizeof(float));
        c2dv_free(buf);
    }

#if defined(C2DV_HAVE_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (uint32_t it = 0; it < n_items; it++) {
        uint32_t ti = it / nch, c = it % nch;
        uint32_t tx = ti % TX, ty = ti / TX;
        float *slot = recon + (size_t)it * TILE_PIX;
        float out[TILE_PIX];
        c2dv_tile_mode mode = meta[ti].mode;
        if (mode == C2DV_MODE_SKIP) {
            if (have_ref) mc_predict(dec->refs.ref[0].plane[c], pw, ph, tx, ty, 0, 0, out);
            else memset(out, 0, sizeof(out));
        } else if (mode == C2DV_MODE_INTRA) {
            memcpy(out, slot, sizeof(out));
        } else {
            if (have_ref) {
                float pred[TILE_PIX];
                int mvx = (mode == C2DV_MODE_INTER) ? meta[ti].mv_dx : 0;
                int mvy = (mode == C2DV_MODE_INTER) ? meta[ti].mv_dy : 0;
                mc_predict(dec->refs.ref[0].plane[c], pw, ph, tx, ty, mvx, mvy, pred);
                for (uint32_t i = 0; i < TILE_PIX; i++) out[i] = pred[i] + slot[i];
            } else {
                memcpy(out, slot, sizeof(out));
            }
        }
        tile_store(out_planes->plane[c], pw, ph, tx, ty, out);
    }

    c2dv_free(item_class); c2dv_free(item_coef);
    c2dv_free(desc); c2dv_free(coff); c2dv_free(coef);
    c2dv_free(recon); c2dv_free(wav_idx); c2dv_free(dct_idx); c2dv_free(gpn_idx);
    c2dv_free(lbackend); c2dv_free(lgpn_slot); c2dv_free(item_gpn_slot);
}

/* ---- frame decode -------------------------------------------------------- */

static void decode_frame(c2dv_decoder *dec, const uint8_t *in, size_t in_len,
                         c2dv_planes *out_planes)
{
    c2dv_br r;
    br_init(&r, in, in_len);
    uint8_t magic[4];
    br_bytes(&r, magic, 4);
    C2DV_ASSERT(memcmp(magic, C2DV_MAGIC_FRAME, 4) == 0);
    (void)br_u8(&r); (void)br_u8(&r);          /* version */
    uint8_t profile_byte = br_u8(&r);           /* bits 0-1 profile, 2-4 entropy */
    c2dv_profile profile = (c2dv_profile)(profile_byte & 0x3);
    uint8_t flags_byte = br_u8(&r);             /* bits 0-4 flags, 5-7 dct blog */
    uint8_t gpn_blog = (uint8_t)(flags_byte >> 5);
    int gpn_block = (profile == C2DV_PROFILE_GPU_NATIVE)
                        ? (gpn_blog == 3 ? 8 : gpn_blog == 5 ? 32 : 16) : 0;
    uint8_t entropy_backend = (profile == C2DV_PROFILE_GPU_NATIVE)
                                  ? (uint8_t)((profile_byte >> 2) & 0x7) : 0;
    uint32_t pw = br_u32(&r);
    uint32_t ph = br_u32(&r);
    (void)br_u8(&r);                            /* bit_depth */
    uint32_t nch = br_u8(&r);
    c2dv_frame_type ftype = (c2dv_frame_type)br_u8(&r);
    (void)br_u8(&r);                            /* gdr_band */
    (void)br_u32(&r);                           /* frame_id */
    float qstep = br_f32(&r);
    (void)br_u16(&r); (void)br_u16(&r);         /* global mv (per-tile carries its own) */
    uint32_t TX = br_u32(&r);
    uint32_t TY = br_u32(&r);
    uint32_t NT = TX * TY;

    /* (Re)allocate references / output if geometry changed. */
    if (!dec->initialized || dec->width != pw || dec->height != ph
        || dec->n_channels != nch) {
        if (dec->initialized) refbuf_free(&dec->refs);
        refbuf_init(&dec->refs, pw, ph, nch);
        dec->width = pw; dec->height = ph; dec->n_channels = nch;
        dec->tiles_x = TX; dec->tiles_y = TY;
        dec->initialized = true;
    }
    if (out_planes->width != pw || out_planes->height != ph
        || out_planes->n_channels != nch) {
        planes_free(out_planes);
        planes_alloc(out_planes, pw, ph, nch);
    }

    bool have_ref = dec->refs.valid[0] && ftype != C2DV_FRAME_IDR;

    /* Read directory. */
    enc_tile_meta *meta = c2dv_calloc(NT * sizeof(enc_tile_meta));
    for (uint32_t ti = 0; ti < NT; ti++) {
        meta[ti].mode     = (c2dv_tile_mode)br_u8(&r);
        meta[ti].ref_id   = br_u8(&r);
        meta[ti].n_layers = br_u8(&r);
        meta[ti].chroma   = (c2dv_chroma)br_u8(&r);
        meta[ti].mv_dx    = (int16_t)br_u16(&r);
        meta[ti].mv_dy    = (int16_t)br_u16(&r);
        meta[ti].body_off = br_u32(&r); /* absolute offset in frame */
        meta[ti].body_len = br_u32(&r);
        (void)br_u16(&r);               /* reserved */
    }

    uint8_t max_lod = dec->cfg.max_lod;
    if (max_lod > C2DV_N_DWT_LEVELS) max_lod = C2DV_N_DWT_LEVELS;

    /* Fully batched GPU decode (full-res only; LOD-capped decode varies per-tile
     * layer counts and uses the CPU path). One rANS dispatch + batched inverse
     * transforms instead of a per-tile dispatch storm. */
    /* Batched GPU decode (full-res). GPU-native tiles use the matmul-DCT batched
     * inverse; the wavelet/8x8-DCT profiles use their layouts. GPU-native only
     * takes this path when the backend implements the configurable matmul-DCT. */
    bool gpn_ok = (profile != C2DV_PROFILE_GPU_NATIVE) || accel_can_gpn(&dec->accel);
    if (accel_can_batch_rans(&dec->accel) && max_lod == 0 && gpn_ok) {
        decode_frame_gpu(dec, in, in_len, meta, NT, TX, nch, pw, ph, profile,
                         qstep, have_ref, gpn_block, entropy_backend, out_planes);
        for (uint32_t c = 0; c < nch; c++)
            memcpy(dec->refs.ref[0].plane[c], out_planes->plane[c],
                   (size_t)pw * ph * sizeof(float));
        dec->refs.valid[0] = true;
        c2dv_free(meta);
        return;
    }

    /* Tiles are independently decodable (each body located via the directory),
     * so the loop parallelizes across tiles. GPU accel shares one device context
     * (not thread-safe), so only parallelize the CPU path. */
    bool serial = accel_active(&dec->accel);
#if defined(C2DV_HAVE_OPENMP)
    #pragma omp parallel for schedule(dynamic, 1) if(!serial)
#endif
    for (uint32_t ti = 0; ti < NT; ti++) {
        uint32_t ty = ti / TX, tx = ti % TX;
        float pred_tile[TILE_PIX], recon_tile[TILE_PIX];
        c2dv_tile_mode mode = meta[ti].mode;
        c2dv_br tr;
        br_init(&tr, in + meta[ti].body_off, meta[ti].body_len);
        for (uint32_t c = 0; c < nch; c++) {
            const float *predp = NULL;
            if (have_ref && (mode == C2DV_MODE_SKIP || mode == C2DV_MODE_DELTA)) {
                mc_predict(dec->refs.ref[0].plane[c], pw, ph, tx, ty, 0, 0, pred_tile);
                predp = pred_tile;
            } else if (have_ref && mode == C2DV_MODE_INTER) {
                mc_predict(dec->refs.ref[0].plane[c], pw, ph, tx, ty,
                           meta[ti].mv_dx, meta[ti].mv_dy, pred_tile);
                predp = pred_tile;
            }
            if (!have_ref && mode != C2DV_MODE_INTRA && mode == C2DV_MODE_SKIP) {
                /* Concealment: missing reference, copy nothing. */
                memset(recon_tile, 0, sizeof(recon_tile));
                tile_store(out_planes->plane[c], pw, ph, tx, ty, recon_tile);
                continue;
            }
            decode_channel_tile(&tr, mode, predp, qstep, profile,
                                meta[ti].n_layers, max_lod, recon_tile,
                                &dec->accel, gpn_block, entropy_backend);
            tile_store(out_planes->plane[c], pw, ph, tx, ty, recon_tile);
        }
    }

    /* Update reference with the reconstruction. */
    for (uint32_t c = 0; c < nch; c++)
        memcpy(dec->refs.ref[0].plane[c], out_planes->plane[c],
               (size_t)pw * ph * sizeof(float));
    dec->refs.valid[0] = true;

    c2dv_free(meta);
}

/* ========================================================================= */
/* §7  Rate control: leaky-bucket capped-VBR                                 */
/* ========================================================================= */

/* Estimate the entropy (in bytes) of an INTRA-quantized luma plane at a given
 * qstep, without actually entropy-coding. Cheap proxy for rate control. */
static double estimate_intra_bytes(const float *plane_dwt, float qstep)
{
    /* Histogram the 65-symbol mapping over all subbands. */
    uint32_t hist[C2DV_ALPHABET] = {0};
    subband_rect sb[C2DV_N_SUBBANDS];
    enumerate_subbands(sb, TILE_N, C2DV_N_DWT_LEVELS);
    uint32_t n = 0;
    for (int b = 0; b < (int)C2DV_N_SUBBANDS; b++) {
        float step = qstep * subband_weight(b);
        for (int y = 0; y < sb[b].h; y++)
            for (int x = 0; x < sb[b].w; x++) {
                float v = plane_dwt[(size_t)(sb[b].y + y) * TILE_N + (sb[b].x + x)];
                int32_t q = quantize_one(v, step);
                uint32_t ov; bool esc;
                uint8_t s = coef_to_symbol(q, &ov, &esc);
                hist[s]++;
                n++;
            }
    }
    if (n == 0) return 0.0;
    double bits = 0.0;
    for (uint32_t i = 0; i < C2DV_ALPHABET; i++) {
        if (!hist[i]) continue;
        double p = (double)hist[i] / n;
        bits += -(double)hist[i] * log2(p);
    }
    /* Escape overhead: ~8 bits per escape symbol. */
    bits += (double)hist[C2DV_ESCAPE] * 8.0;
    return bits / 8.0;
}

/* Pick the frame base qstep. Fixed-quality if no bitrate target; otherwise
 * log-space bisection over qstep to hit the per-frame byte budget, using a
 * cheap entropy estimate on a downsampled set of luma tiles. */
static float rc_pick_qstep(c2dv_encoder *enc, const c2dv_planes *pl,
                           c2dv_frame_type ftype)
{
    if (enc->cfg.target_bitrate_bps == 0) {
        /* Fixed quality: map quality[0..100] to a q-index. */
        float q = enc->cfg.quality <= 0 ? 50.0f : enc->cfg.quality;
        int q_index = (int)((100.0f - q) * 1.5f); /* higher quality -> smaller */
        return qstep_from_index(q_index);
    }

    /* Per-frame byte budget from leaky bucket. */
    double fps = (double)enc->cfg.framerate_num /
                 (enc->cfg.framerate_den ? enc->cfg.framerate_den : 1);
    if (fps <= 0) fps = 60.0;
    double budget = enc->bits_per_frame / 8.0;
    /* Drain what the bucket allows; IDR gets a 2x allowance (absorbed later). */
    if (ftype == C2DV_FRAME_IDR) budget *= 2.0;
    /* Account for current bucket fullness (capped-VBR). */
    double headroom = (enc->vbv_size - enc->vbv_fullness) / 8.0;
    if (headroom > 0 && budget > headroom) budget = headroom;
    if (budget < 256) budget = 256;

    /* Pre-transform a coarse sample of luma tiles once, then bisect. */
    uint32_t TX = enc->tiles_x, TY = enc->tiles_y;
    uint32_t sx = TX > 4 ? TX / 4 : 1;
    uint32_t sy = TY > 4 ? TY / 4 : 1;
    uint32_t nx = (TX + sx - 1) / sx, ny = (TY + sy - 1) / sy;
    uint32_t nsamp = nx * ny;
    /* Collect DWT'd sample tiles (independent — parallel). */
    float (*samples)[TILE_PIX] = c2dv_alloc((size_t)nsamp * sizeof(*samples));
#if defined(C2DV_HAVE_OPENMP)
    #pragma omp parallel for schedule(dynamic,1)
#endif
    for (uint32_t s = 0; s < nsamp; s++) {
        uint32_t tx = (s % nx) * sx, ty = (s / nx) * sy;
        tile_extract(pl->plane[0], pl->width, pl->height, tx, ty, samples[s]);
        dwt97_fwd_2d(samples[s], TILE_N, C2DV_N_DWT_LEVELS);
    }
    double scale = (double)(TX * TY) / (nsamp ? nsamp : 1);
    /* The luma-INTRA model under-predicts whole-frame size (chroma + escape +
     * INTER residuals). rc_correction is a learned multiplier (see rc_update)
     * that folds the systematic model error back in. */
    double luma_budget = budget / (1.6 * enc->rc_correction);
    enc->last_target_bytes = budget;

    double lo = log(qstep_from_index(0));    /* finest */
    double hi = log(qstep_from_index(255));  /* coarsest */
    double best = hi;
    for (int it = 0; it < 8; it++) {
        double mid = 0.5 * (lo + hi);
        float q = (float)exp(mid);
        double est = 0.0;
        for (uint32_t i = 0; i < nsamp; i++)
            est += estimate_intra_bytes(samples[i], q);
        est *= scale;
        if (est > luma_budget) lo = mid; else { hi = mid; best = mid; }
        if (fabs(est - luma_budget) / luma_budget < 0.05) { best = mid; break; }
    }
    c2dv_free(samples);
    return (float)exp(best);
}

static void rc_update(c2dv_encoder *enc, size_t frame_bytes)
{
    if (enc->cfg.target_bitrate_bps == 0) return;
    /* Learn the model error: if the frame came out N times larger than the
     * budget we aimed at, scale future estimates by an EMA of that ratio so the
     * bisection targets a coarser q. Clamped to keep the loop stable. */
    if (enc->last_target_bytes > 0) {
        double ratio = (double)frame_bytes / enc->last_target_bytes;
        if (ratio < 0.05) ratio = 0.05;
        if (ratio > 20.0) ratio = 20.0;
        /* rc_correction tracks "actual/predicted"; grow it when we overshoot. */
        enc->rc_correction = 0.5 * enc->rc_correction + 0.5 * (enc->rc_correction * ratio);
        if (enc->rc_correction < 0.1) enc->rc_correction = 0.1;
        if (enc->rc_correction > 64.0) enc->rc_correction = 64.0;
    }
    /* Leaky bucket: add coded bits, drain one frame's worth. */
    enc->vbv_fullness += (double)frame_bytes * 8.0;
    enc->vbv_fullness -= enc->bits_per_frame;
    if (enc->vbv_fullness < 0) enc->vbv_fullness = 0;
    if (enc->vbv_fullness > enc->vbv_size) enc->vbv_fullness = enc->vbv_size;
}

/* ========================================================================= */
/* §8  In-loop deringing (CDEF-style directional filter)                     */
/* ========================================================================= */

/* A lightweight nonlinear directional smoothing pass that reduces wavelet
 * ringing while preserving edges. Applied per tile (in-loop on the reconstructed
 * plane). damping controls strength. */
static void dering_plane(float *plane, uint32_t w, uint32_t h, float strength)
{
    if (strength <= 0.0f) return;
    float *tmp = c2dv_alloc((size_t)w * h * sizeof(float));
    memcpy(tmp, plane, (size_t)w * h * sizeof(float));
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            float c = tmp[(size_t)y * w + x];
            float acc = c;
            float wsum = 1.0f;
            /* 4-neighbour bilateral-ish blend; weight by similarity to center. */
            const int ox[4] = { -1, 1, 0, 0 };
            const int oy[4] = { 0, 0, -1, 1 };
            for (int k = 0; k < 4; k++) {
                int nx = (int)x + ox[k], ny = (int)y + oy[k];
                if (nx < 0 || nx >= (int)w || ny < 0 || ny >= (int)h) continue;
                float v = tmp[(size_t)ny * w + nx];
                float d = fabsf(v - c);
                /* Only smooth small differences (ringing), preserve edges. */
                float wgt = strength * expf(-d * d * 0.01f);
                acc += wgt * v;
                wsum += wgt;
            }
            plane[(size_t)y * w + x] = acc / wsum;
        }
    }
    c2dv_free(tmp);
}

/* ========================================================================= */
/* §9  Network: packetization, reassembly, feedback                          */
/* ========================================================================= */

/* Packet wire layout (each packet is self-describing for loss detection):
 *   bytes 0..3  : "C2DP"
 *   u32 frame_id
 *   u16 seq                 (packet index within the frame)
 *   u16 n_packets           (total packets in the frame; for completeness check)
 *   u8  flags               (bit0 = marker/last, bit1 = header packet)
 *   u32 payload_offset      (offset of this fragment within the coded frame)
 *   u32 payload_len
 *   ... payload bytes ...
 *
 * The first packet (seq 0) always contains the frame header + tile directory so
 * a receiver can detect which tiles are missing from the first packet onward
 * (dependency chain). Subsequent packets carry tile bodies, MTU-aggregated.
 */

#define C2DV_PKT_HDR 19u /* magic(4)+frame_id(4)+seq(2)+n(2)+flags(1)+off(4)+len(4) - wait recount */

/* Recount: 4+4+2+2+1+4+4 = 21 */
#undef C2DV_PKT_HDR
#define C2DV_PKT_HDR 21u

static void pkt_write_hdr(uint8_t *p, uint32_t frame_id, uint16_t seq,
                          uint16_t n_pkts, uint8_t flags,
                          uint32_t off, uint32_t len)
{
    memcpy(p, "C2DP", 4);
    p[4]  = (uint8_t)(frame_id & 0xff);
    p[5]  = (uint8_t)((frame_id >> 8) & 0xff);
    p[6]  = (uint8_t)((frame_id >> 16) & 0xff);
    p[7]  = (uint8_t)((frame_id >> 24) & 0xff);
    p[8]  = (uint8_t)(seq & 0xff);
    p[9]  = (uint8_t)(seq >> 8);
    p[10] = (uint8_t)(n_pkts & 0xff);
    p[11] = (uint8_t)(n_pkts >> 8);
    p[12] = flags;
    p[13] = (uint8_t)(off & 0xff);
    p[14] = (uint8_t)((off >> 8) & 0xff);
    p[15] = (uint8_t)((off >> 16) & 0xff);
    p[16] = (uint8_t)((off >> 24) & 0xff);
    p[17] = (uint8_t)(len & 0xff);
    p[18] = (uint8_t)((len >> 8) & 0xff);
    p[19] = (uint8_t)((len >> 16) & 0xff);
    p[20] = (uint8_t)((len >> 24) & 0xff);
}

size_t c2dv_packetize(const uint8_t *frame, size_t frame_len, size_t mtu,
                      c2dv_packet *packets, size_t max_packets,
                      uint8_t *scratch, size_t scratch_cap)
{
    if (mtu <= C2DV_PKT_HDR) return 0;
    /* Read frame_id from the frame header (offset 12). */
    uint32_t frame_id = 0;
    if (frame_len >= 16) {
        const uint8_t *fp = frame + 12;
        frame_id = (uint32_t)fp[0] | ((uint32_t)fp[1] << 8) |
                   ((uint32_t)fp[2] << 16) | ((uint32_t)fp[3] << 24);
    }
    size_t payload_per = mtu - C2DV_PKT_HDR;
    size_t n_frags = (frame_len + payload_per - 1) / payload_per;
    if (n_frags == 0) n_frags = 1;
    if (n_frags > max_packets) return 0;
    size_t need = n_frags * mtu;
    if (need > scratch_cap) return 0;

    size_t off = 0;
    for (size_t i = 0; i < n_frags; i++) {
        size_t len = frame_len - off;
        if (len > payload_per) len = payload_per;
        uint8_t *p = scratch + i * mtu;
        uint8_t flags = 0;
        if (i == n_frags - 1) flags |= 1; /* marker */
        if (i == 0) flags |= 2;           /* header packet */
        pkt_write_hdr(p, frame_id, (uint16_t)i, (uint16_t)n_frags, flags,
                      (uint32_t)off, (uint32_t)len);
        memcpy(p + C2DV_PKT_HDR, frame + off, len);
        packets[i].data     = p;
        packets[i].length   = C2DV_PKT_HDR + len;
        packets[i].frame_id = frame_id;
        packets[i].seq      = (uint16_t)i;
        packets[i].marker   = (i == n_frags - 1);
        off += len;
    }
    return n_frags;
}

bool c2dv_reassemble(c2dv_decoder *dec,
                     const c2dv_packet *packets, size_t n_packets,
                     uint8_t *frame_out, size_t frame_cap, size_t *frame_len,
                     uint32_t *lost_tiles, size_t max_lost, size_t *n_lost)
{
    (void)dec;
    if (n_lost) *n_lost = 0;
    if (n_packets == 0) return false;

    /* Determine n_packets-in-frame and total span from any packet header. */
    uint16_t total = 0;
    size_t max_end = 0;
    bool *seen = NULL;
    for (size_t i = 0; i < n_packets; i++) {
        const uint8_t *p = packets[i].data;
        if (packets[i].length < C2DV_PKT_HDR || memcmp(p, "C2DP", 4) != 0)
            continue;
        uint16_t n = (uint16_t)(p[10] | (p[11] << 8));
        if (n > total) total = n;
    }
    if (total == 0) return false;
    seen = c2dv_calloc(total * sizeof(bool));

    /* Scatter fragments into frame_out. */
    bool have_header = false;
    for (size_t i = 0; i < n_packets; i++) {
        const uint8_t *p = packets[i].data;
        if (packets[i].length < C2DV_PKT_HDR || memcmp(p, "C2DP", 4) != 0)
            continue;
        uint16_t seq = (uint16_t)(p[8] | (p[9] << 8));
        uint8_t flags = p[12];
        uint32_t off = (uint32_t)p[13] | ((uint32_t)p[14] << 8) |
                       ((uint32_t)p[15] << 16) | ((uint32_t)p[16] << 24);
        uint32_t len = (uint32_t)p[17] | ((uint32_t)p[18] << 8) |
                       ((uint32_t)p[19] << 16) | ((uint32_t)p[20] << 24);
        if (seq < total) seen[seq] = true;
        if (flags & 2) have_header = true;
        if ((size_t)off + len > frame_cap) { c2dv_free(seen); return false; }
        memcpy(frame_out + off, p + C2DV_PKT_HDR, len);
        if ((size_t)off + len > max_end) max_end = off + len;
    }
    *frame_len = max_end;

    /* Loss detection: which fragments are missing. Without the header packet we
     * cannot map fragments to tiles, so we report total loss. */
    size_t missing = 0;
    for (uint16_t s = 0; s < total; s++) if (!seen[s]) missing++;
    c2dv_free(seen);

    if (missing == 0) return true; /* complete */

    /* If we at least have the header, the caller can re-INTRA affected tiles.
     * We can't precisely map fragment->tile here without parsing the directory
     * against fragment offsets; report a coarse signal so the caller issues an
     * LRR. (Precise tile mapping is a refinement.) */
    if (n_lost) *n_lost = (max_lost > 0) ? 1 : 0;
    if (lost_tiles && max_lost > 0) lost_tiles[0] = 0xffffffffu; /* "unknown" */
    /* Decodable-with-concealment iff we have the header packet. */
    return have_header;
}

/* ========================================================================= */
/* §10  Public API glue                                                      */
/* ========================================================================= */

c2dv_encoder *c2dv_encoder_new(const c2dv_encoder_config *cfg)
{
    C2DV_ASSERT(cfg != NULL);
    C2DV_ASSERT(cfg->width > 0 && cfg->height > 0);
    c2dv_encoder *enc = c2dv_calloc(sizeof(c2dv_encoder));
    enc->cfg = *cfg;
    if (enc->cfg.bit_depth == 0) enc->cfg.bit_depth = 8;
    if (enc->cfg.framerate_num == 0) { enc->cfg.framerate_num = 60; enc->cfg.framerate_den = 1; }
    if (enc->cfg.gdr_period == 0) enc->cfg.gdr_period = 0;

    enc->tiles_x = (cfg->width  + TILE_N - 1) / TILE_N;
    enc->tiles_y = (cfg->height + TILE_N - 1) / TILE_N;
    enc->n_channels = pixfmt_channels(cfg->input_fmt);
    enc->use_ycocg = (cfg->flags & C2DV_FLAG_COLOR_YCOCG) != 0
                     && (cfg->input_fmt == C2DV_FMT_RGBA8
                         || cfg->input_fmt == C2DV_FMT_RGB8
                         || cfg->input_fmt == C2DV_FMT_RGB10);
    refbuf_init(&enc->refs, cfg->width, cfg->height, enc->n_channels);

    /* Rate control bucket. */
    double fps = (double)enc->cfg.framerate_num / enc->cfg.framerate_den;
    enc->bits_per_frame = cfg->target_bitrate_bps > 0
                        ? (double)cfg->target_bitrate_bps / fps : 0.0;
    double vbv_ms = cfg->vbv_buffer_ms ? cfg->vbv_buffer_ms : 500.0;
    enc->vbv_size = cfg->target_bitrate_bps > 0
                  ? (double)cfg->target_bitrate_bps * (vbv_ms / 1000.0) : 0.0;
    enc->vbv_fullness = 0.0;
    enc->cur_qstep = 1.0f;
    enc->rc_correction = 1.0;

    enc->rans_cap = TILE_PIX * 8 + 4096;
    enc->rans_scratch = c2dv_alloc(enc->rans_cap);
    enc->recover_cap = enc->tiles_x * enc->tiles_y;
    enc->recover_tiles = c2dv_alloc(enc->recover_cap * sizeof(uint32_t));
    enc->force_idr = true; /* first frame is IDR */
    dct_init();
    accel_init(&enc->accel, /*need_forward=*/true); /* GPU encode needs fwd transforms */
    return enc;
}

void c2dv_encoder_free(c2dv_encoder *enc)
{
    if (!enc) return;
    accel_destroy(&enc->accel);
    refbuf_free(&enc->refs);
    c2dv_free(enc->rans_scratch);
    c2dv_free(enc->recover_tiles);
    c2dv_free(enc);
}

size_t c2dv_encoder_max_size(const c2dv_encoder *enc)
{
    uint32_t NT = enc->tiles_x * enc->tiles_y;
    /* header + directory + worst-case bodies (all INTRA, all escapes). */
    size_t per_tile = (size_t)TILE_PIX * enc->n_channels * 8 + 4096;
    return 64 + (size_t)NT * 20 + (size_t)NT * per_tile;
}

size_t c2dv_encoder_encode(c2dv_encoder *enc, const void *pixels,
                           const c2dv_frame_sideinfo *side,
                           uint8_t *out, size_t out_cap)
{
    c2dv_planes pl;
    planes_alloc(&pl, enc->cfg.width, enc->cfg.height, enc->n_channels);
    planes_from_pixels(&pl, pixels, enc->cfg.input_fmt, enc->cfg.width,
                       enc->cfg.height, enc->use_ycocg);
    size_t n = encode_frame(enc, &pl, side, out, out_cap);
    planes_free(&pl);
    return n;
}

void c2dv_encoder_set_bitrate(c2dv_encoder *enc, uint64_t bps)
{
    enc->cfg.target_bitrate_bps = bps;
    double fps = (double)enc->cfg.framerate_num / enc->cfg.framerate_den;
    enc->bits_per_frame = bps > 0 ? (double)bps / fps : 0.0;
    double vbv_ms = enc->cfg.vbv_buffer_ms ? enc->cfg.vbv_buffer_ms : 500.0;
    enc->vbv_size = bps > 0 ? (double)bps * (vbv_ms / 1000.0) : 0.0;
}

void c2dv_encoder_feedback(c2dv_encoder *enc, const c2dv_feedback *fb)
{
    if (!fb) return;
    switch (fb->kind) {
        case C2DV_FB_ACK:
            enc->ltr_ack_frame = fb->frame_id;
            enc->have_ltr_ack = true;
            break;
        case C2DV_FB_NACK:
        case C2DV_FB_LRR:
            /* Queue the listed tiles for forced-INTRA recovery next frame. */
            enc->n_recover = 0;
            for (uint32_t i = 0; i < fb->n_tiles && enc->n_recover < enc->recover_cap; i++) {
                if (fb->tile_indices[i] == 0xffffffffu) {
                    /* unknown -> request full IDR */
                    enc->force_idr = true;
                    enc->n_recover = 0;
                    break;
                }
                enc->recover_tiles[enc->n_recover++] = fb->tile_indices[i];
            }
            break;
    }
}

void c2dv_encoder_force_idr(c2dv_encoder *enc) { enc->force_idr = true; }

/* ---- decoder ------------------------------------------------------------- */

c2dv_decoder *c2dv_decoder_new(const c2dv_decoder_config *cfg)
{
    c2dv_decoder *dec = c2dv_calloc(sizeof(c2dv_decoder));
    if (cfg) dec->cfg = *cfg;
    if (dec->cfg.bit_depth == 0) dec->cfg.bit_depth = 8;
    dec->use_ycocg = (dec->cfg.output_fmt == C2DV_FMT_RGBA8
                      || dec->cfg.output_fmt == C2DV_FMT_RGB8
                      || dec->cfg.output_fmt == C2DV_FMT_RGB10);
    dec->initialized = false;
    dct_init();
    accel_init(&dec->accel, /*need_forward=*/false); /* decode: Vulkan or Metal */
    return dec;
}

void c2dv_decoder_free(c2dv_decoder *dec)
{
    if (!dec) return;
    accel_destroy(&dec->accel);
    if (dec->initialized) refbuf_free(&dec->refs);
    c2dv_free(dec);
}

void c2dv_decoder_decode(c2dv_decoder *dec, const uint8_t *in, size_t in_len,
                         void *out)
{
    c2dv_planes pl = {0};
    decode_frame(dec, in, in_len, &pl);
    if (dec->cfg.enable_dering) {
        float strength = 0.5f;
        for (uint32_t c = 0; c < pl.n_channels; c++)
            dering_plane(pl.plane[c], pl.width, pl.height, strength);
    }
    planes_to_pixels(&pl, out, dec->cfg.output_fmt, pl.width, pl.height,
                     dec->use_ycocg, dec->cfg.bit_depth);
    planes_free(&pl);
}

void c2dv_decoder_set_complexity(c2dv_decoder *dec, uint8_t max_lod,
                                 bool enable_dering)
{
    dec->cfg.max_lod = max_lod;
    dec->cfg.enable_dering = enable_dering;
}

/* ---- inspection ---------------------------------------------------------- */

bool c2dv_is_frame(const uint8_t *in, size_t in_len)
{
    return in_len >= 4 && memcmp(in, C2DV_MAGIC_FRAME, 4) == 0;
}

bool c2dv_frame_inspect(const uint8_t *in, size_t in_len, c2dv_frame_info *info)
{
    if (!c2dv_is_frame(in, in_len) || in_len < C2DV_FRAME_HDR_BYTES) return false;
    c2dv_br r; br_init(&r, in, in_len);
    uint8_t magic[4]; br_bytes(&r, magic, 4);
    (void)br_u8(&r); (void)br_u8(&r);
    info->profile = (c2dv_profile)br_u8(&r);
    info->flags = br_u8(&r);
    info->width = br_u32(&r);
    info->height = br_u32(&r);
    info->bit_depth = br_u8(&r);
    (void)br_u8(&r); /* nch */
    info->frame_type = (c2dv_frame_type)br_u8(&r);
    (void)br_u8(&r); /* gdr */
    info->frame_id = br_u32(&r);
    (void)br_f32(&r);
    (void)br_u16(&r); (void)br_u16(&r);
    info->tiles_x = br_u32(&r);
    info->tiles_y = br_u32(&r);
    return true;
}

uint32_t c2dv_frame_tiles(const uint8_t *in, size_t in_len,
                          c2dv_tile_info *tiles, uint32_t count)
{
    c2dv_frame_info fi;
    if (!c2dv_frame_inspect(in, in_len, &fi)) return 0;
    uint32_t NT = fi.tiles_x * fi.tiles_y;
    c2dv_br r; br_init(&r, in, in_len);
    r.pos = C2DV_FRAME_HDR_BYTES; /* start of directory */
    for (uint32_t ti = 0; ti < NT && ti < count; ti++) {
        c2dv_tile_info *t = &tiles[ti];
        t->tile_x = ti % fi.tiles_x;
        t->tile_y = ti / fi.tiles_x;
        t->mode = (c2dv_tile_mode)br_u8(&r);
        t->ref_id = br_u8(&r);
        t->n_lod_layers = br_u8(&r);
        t->chroma = (c2dv_chroma)br_u8(&r);
        t->mv_dx = (int16_t)br_u16(&r);
        t->mv_dy = (int16_t)br_u16(&r);
        (void)br_u32(&r); /* offset */
        t->byte_length = br_u32(&r);
        (void)br_u16(&r);
    }
    return NT;
}
