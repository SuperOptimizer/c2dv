/* c2dv — compress2d-video
 *
 * A from-scratch low-latency, variable-bitrate 2D video codec for cloud gaming
 * (server -> client game streaming). Pure C23, single header + implementation.
 *
 * Lineage: the 2D-image codec c2d (CDF 9/7 lifting DWT -> dead-zone quant ->
 * interleaved rANS, tiled, LOD prefix decode) extended into the temporal domain.
 *
 * Core design (see FORMAT.md for the wire format):
 *   - Per-128x128-tile coding with four/five per-tile modes:
 *       SKIP   : tile ~identical to its motion-compensated reference -> 0 coef bytes
 *       INTRA  : CDF 9/7 wavelet code the tile from scratch
 *       DELTA  : code (tile - colocated reference tile)        via integer DCT
 *       INTER  : code (tile - motion-compensated reference)    via integer DCT
 *       RAW    : transform-skip (sharp UI/text; sidesteps wavelet ringing)
 *   - Engine-fed motion vectors (server-side render => MVs are free) with a
 *     phase-correlation/small-search fallback when none are supplied.
 *   - Interleaved rANS entropy coding, per-tile independent streams (CPU SIMD,
 *     scalar, or one tile per GPU workgroup).
 *   - Decode scalability for a wide range of consumer hardware: LOD prefix decode,
 *     tile-parallel decode, a runtime decode-complexity dial, and encoder profiles.
 *   - Streaming-native bitstream: tiles are independently-decodable units that
 *     packetize to MTU-sized network packets; gradual decoder refresh instead of
 *     keyframes; long-term references + feedback for loss recovery.
 *
 * Numeric policy: transforms are float (NOT bit-exact across platforms/builds, by
 * design). Encoder and decoder share one reconstruction path so the INTER
 * prediction loop stays in sync within a single build.
 *
 * Error model: no error codes. Encode returns 0 on insufficient output capacity;
 * malformed decoder input triggers c2dv_panic() (overridable) which aborts.
 */
#ifndef C2DV_H
#define C2DV_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* Version & magic                                                           */
/* ------------------------------------------------------------------------- */

#define C2DV_VERSION_MAJOR 0u
#define C2DV_VERSION_MINOR 1u

/* Four-byte magics (little-endian wire format throughout). */
#define C2DV_MAGIC_STREAM "C2DV" /* container / sequence header */
#define C2DV_MAGIC_FRAME  "C2DF" /* per-frame header            */
#define C2DV_MAGIC_TILE   "C2DT" /* per-tile OBU                */

/* ------------------------------------------------------------------------- */
/* Geometry                                                                  */
/* ------------------------------------------------------------------------- */

#define C2DV_TILE_SIDE       128u           /* coding tile is 128x128         */
#define C2DV_PIXELS_PER_TILE (128u * 128u)
#define C2DV_N_DWT_LEVELS     5u            /* CDF 9/7 levels for INTRA tiles */
#define C2DV_N_LODS           6u            /* 128,64,32,16,8,4 (side>>lod)   */
/* 1 LL + 3*(HL,LH,HH) per level = 1 + 3*5 = 16 subbands. */
#define C2DV_N_SUBBANDS      16u
#define C2DV_DCT_SIZE         8u            /* integer DCT block for residuals*/
#define C2DV_ALIGN           32u           /* buffer alignment               */
#define C2DV_MAX_CHANNELS      4u           /* Y, Co, Cg (+ optional A)       */

/* ------------------------------------------------------------------------- */
/* Pixel input formats (converted to internal YCoCg working space)           */
/* ------------------------------------------------------------------------- */

typedef enum c2dv_pixfmt {
    C2DV_FMT_RGBA8 = 0, /* 8-bit interleaved R,G,B,A                         */
    C2DV_FMT_RGB8,      /* 8-bit interleaved R,G,B                           */
    C2DV_FMT_RGB10,     /* 10-bit-per-channel packed (in u16 lanes)         */
    C2DV_FMT_YUV420,    /* planar Y + half-res U,V (4:2:0)                   */
    C2DV_FMT_YUV444,    /* planar Y,U,V full-res (4:4:4)                     */
    C2DV_FMT_GRAY8,     /* single 8-bit luma plane                          */
    C2DV_FMT__COUNT
} c2dv_pixfmt;

/* Per-tile chroma format (the 4:4:4-UI / 4:2:0-scene differentiator). */
typedef enum c2dv_chroma {
    C2DV_CHROMA_420 = 0,
    C2DV_CHROMA_444 = 1,
} c2dv_chroma;

/* ------------------------------------------------------------------------- */
/* Encoder profiles (cap which tools may appear in the stream so constrained  */
/* decoders can guarantee they decode a given profile).                       */
/* ------------------------------------------------------------------------- */

typedef enum c2dv_profile {
    /* 5/3 reversible wavelet only, intra + skip, no motion comp. Cheapest to
     * decode; the floor every decoder must support. */
    C2DV_PROFILE_BASELINE = 0,
    /* + CDF 9/7, DCT residuals, integer motion comp, DELTA/INTER, RAW mode. */
    C2DV_PROFILE_MAIN = 1,
    /* + deringing, per-tile 4:4:4 chroma, side-info layers, all tools. */
    C2DV_PROFILE_HIGH = 2,
    /* GPU-native: separable matmul-DCT transform (8/16/32, no serial lifting
     * recurrence) + slotted parallel rANS (many independent fixed-budget
     * streams). Designed for high arithmetic intensity so it fills GPU ALUs and
     * CPU SIMD lanes alike; the whole decode runs in one fused command buffer
     * over device-resident buffers. Coexists with the wavelet profiles above;
     * those remain the reference/fallback. See dct_block_log2 below. */
    C2DV_PROFILE_GPU_NATIVE = 3,
} c2dv_profile;

/* Entropy coder for the GPU-native profile. rANS is serial-per-stream (great on
 * CPU, a bottleneck on GPU); the others are parallel-by-construction so every
 * coefficient decodes independently — the key to a 100%-GPU decode that can beat
 * the CPU. Ignored by the wavelet profiles (which always use rANS). */
typedef enum c2dv_entropy_backend {
    C2DV_ENTROPY_RANS   = 0, /* interleaved rANS (serial; CPU-optimal, A/B base)  */
    C2DV_ENTROPY_BYPASS = 1, /* fixed bits-per-coef packing (max-parallel, worst RD)*/
    C2DV_ENTROPY_RICE   = 2, /* Rice/Golomb + parallel prefix-sum offsets          */
} c2dv_entropy_backend;

/* ------------------------------------------------------------------------- */
/* Per-tile coding modes                                                     */
/* ------------------------------------------------------------------------- */

typedef enum c2dv_tile_mode {
    C2DV_MODE_SKIP  = 0, /* copy motion-compensated reference; 0 coef bytes   */
    C2DV_MODE_INTRA = 1, /* CDF 9/7 wavelet of the tile                       */
    C2DV_MODE_DELTA = 2, /* integer DCT of (tile - colocated reference)       */
    C2DV_MODE_INTER = 3, /* integer DCT of (tile - MC reference)              */
    C2DV_MODE_RAW   = 4, /* transform-skip: residual/pixels coded directly    */
} c2dv_tile_mode;

/* ------------------------------------------------------------------------- */
/* Frame types                                                               */
/* ------------------------------------------------------------------------- */

typedef enum c2dv_frame_type {
    C2DV_FRAME_IDR   = 0, /* all-intra refresh point (session start / cut)    */
    C2DV_FRAME_INTER = 1, /* predicted frame (the steady-state frame type)    */
} c2dv_frame_type;

/* ------------------------------------------------------------------------- */
/* Encode flags                                                              */
/* ------------------------------------------------------------------------- */

#define C2DV_FLAG_COLOR_YCOCG (1u << 0) /* RGB inputs -> YCoCg-R (default on)  */
#define C2DV_FLAG_GDR         (1u << 1) /* gradual decoder refresh (vs IDR)    */
#define C2DV_FLAG_DERING      (1u << 2) /* CDEF-style in-loop deringing        */
#define C2DV_FLAG_SIDEINFO_MV (1u << 3) /* emit per-tile MV side-info layer    */
#define C2DV_FLAG_LTR         (1u << 4) /* maintain a long-term reference      */

/* ------------------------------------------------------------------------- */
/* Side information supplied by the game engine (all optional).              */
/* When tile_mvs is NULL the encoder estimates motion itself.                */
/* ------------------------------------------------------------------------- */

typedef struct c2dv_frame_sideinfo {
    /* Global (whole-frame) motion in integer pixels (e.g. camera pan). */
    bool    has_global;
    int32_t global_dx, global_dy;

    /* Optional per-tile integer motion vectors, row-major over the tile grid:
     * tile_mvs[2*i] = dx, tile_mvs[2*i+1] = dy for tile i. NULL = none. */
    const int16_t *tile_mvs;
    uint32_t       n_tile_mvs; /* must equal tiles_x*tiles_y if non-NULL */

    /* Optional per-tile importance map (0..255) for ROI / foveated / temporal-
     * masking QP biasing; higher = spend more bits. NULL = uniform. */
    const uint8_t *tile_importance;

    /* Engine hint: a hard scene cut happened this frame (force IDR). */
    bool scene_cut;

    /* Reserved for future depth / G-buffer side channels. */
    const void *reserved;
} c2dv_frame_sideinfo;

/* ------------------------------------------------------------------------- */
/* Encoder configuration                                                     */
/* ------------------------------------------------------------------------- */

typedef struct c2dv_encoder_config {
    uint32_t     width, height;
    c2dv_pixfmt  input_fmt;
    c2dv_profile profile;
    uint32_t     flags;       /* C2DV_FLAG_*                                  */

    /* Rate control. If target_bitrate_bps > 0 the encoder runs leaky-bucket
     * capped-VBR at this rate; otherwise it encodes at fixed quality `quality`
     * (0..100, higher = better). framerate is used for the per-frame budget. */
    uint64_t target_bitrate_bps;
    uint32_t framerate_num, framerate_den;
    float    quality;

    /* Bound the instantaneous buffer (latency vs smoothness). 0 => default. */
    uint32_t vbv_buffer_ms;

    /* GDR period in frames (whole frame refreshed over this many frames). */
    uint32_t gdr_period;

    uint8_t bit_depth; /* 8, 10, or 12; internal pipeline runs at >= this     */

    /* GPU-native profile only: log2 of the matmul-DCT block size.
     * 3 => 8x8, 4 => 16x16 (default/balanced), 5 => 32x32. Larger blocks =
     * higher arithmetic intensity + better RD on smooth content but more
     * blocking on edges. 0 => use the default (16x16). Ignored by other
     * profiles. */
    uint8_t dct_block_log2;

    /* GPU-native profile only: which entropy coder to use (see
     * c2dv_entropy_backend). 0 = rANS (default). */
    uint8_t entropy_backend;
} c2dv_encoder_config;

/* ------------------------------------------------------------------------- */
/* Decoder configuration / runtime complexity dial                          */
/* ------------------------------------------------------------------------- */

typedef struct c2dv_decoder_config {
    /* Cap reconstruction at this LOD (0 = full res, 1 = 1/2, 2 = 1/4, ...).
     * A weak decoder raises this to trade resolution for speed, no re-encode. */
    uint8_t max_lod;

    /* Runtime complexity toggles (skip optional stages at decode time). */
    bool enable_dering;

    /* Output pixel format (converted from internal YCoCg). */
    c2dv_pixfmt output_fmt;

    uint8_t bit_depth;
} c2dv_decoder_config;

/* ------------------------------------------------------------------------- */
/* Opaque encoder / decoder objects                                          */
/* ------------------------------------------------------------------------- */

typedef struct c2dv_encoder c2dv_encoder;
typedef struct c2dv_decoder c2dv_decoder;

/* ------------------------------------------------------------------------- */
/* Inspection structs                                                        */
/* ------------------------------------------------------------------------- */

typedef struct c2dv_frame_info {
    uint32_t        width, height;
    uint32_t        tiles_x, tiles_y;
    c2dv_frame_type frame_type;
    uint32_t        frame_id;
    c2dv_profile    profile;
    uint32_t        flags;
    uint8_t         bit_depth;
} c2dv_frame_info;

typedef struct c2dv_tile_info {
    uint32_t       tile_x, tile_y;
    c2dv_tile_mode mode;
    uint8_t        ref_id;       /* which reference frame slot                */
    int16_t        mv_dx, mv_dy; /* motion vector (INTER)                     */
    uint8_t        n_lod_layers; /* LOD layers present in this tile body      */
    c2dv_chroma    chroma;
    uint32_t       byte_length;  /* coded length of the tile body             */
} c2dv_tile_info;

/* ------------------------------------------------------------------------- */
/* Network packetization                                                     */
/* ------------------------------------------------------------------------- */

typedef struct c2dv_packet {
    const uint8_t *data;
    size_t         length;
    uint32_t       frame_id;
    uint16_t       seq;        /* sequence number within the frame            */
    bool           marker;     /* last packet of the frame                    */
} c2dv_packet;

/* A receiver feedback message (driven by the transport: NACK / ACK / LRR). */
typedef enum c2dv_feedback_kind {
    C2DV_FB_ACK = 0,    /* frame_id fully received (candidate LTR)            */
    C2DV_FB_NACK = 1,   /* tile(s) lost -> request targeted recovery         */
    C2DV_FB_LRR = 2,    /* layer-refresh request: re-INTRA listed tiles      */
} c2dv_feedback_kind;

typedef struct c2dv_feedback {
    c2dv_feedback_kind kind;
    uint32_t           frame_id;
    const uint32_t    *tile_indices; /* for NACK / LRR */
    uint32_t           n_tiles;
} c2dv_feedback;

/* ------------------------------------------------------------------------- */
/* Panic hook (replaces error codes)                                         */
/* ------------------------------------------------------------------------- */

typedef void (*c2dv_panic_fn)(const char *file, int line, const char *msg);
void c2dv_set_panic_hook(c2dv_panic_fn fn);

/* ------------------------------------------------------------------------- */
/* Encoder API                                                               */
/* ------------------------------------------------------------------------- */

c2dv_encoder *c2dv_encoder_new(const c2dv_encoder_config *cfg);
void          c2dv_encoder_free(c2dv_encoder *enc);

/* Encode one frame. `pixels` is in cfg->input_fmt. `side` may be NULL.
 * Writes the coded frame to out[0..out_cap); returns bytes written, or 0 if
 * out_cap is insufficient. */
size_t c2dv_encoder_encode(c2dv_encoder *enc,
                           const void *pixels,
                           const c2dv_frame_sideinfo *side,
                           uint8_t *out, size_t out_cap);

/* Conservative upper bound on the encoded size of one frame. */
size_t c2dv_encoder_max_size(const c2dv_encoder *enc);

/* Update the target bitrate mid-stream (transport-driven congestion control). */
void c2dv_encoder_set_bitrate(c2dv_encoder *enc, uint64_t target_bitrate_bps);

/* Feed receiver feedback (ACK/NACK/LRR) so the encoder can do targeted
 * recovery (re-INTRA lost tiles, retarget references) without a full IDR. */
void c2dv_encoder_feedback(c2dv_encoder *enc, const c2dv_feedback *fb);

/* Force the next encoded frame to be an IDR. */
void c2dv_encoder_force_idr(c2dv_encoder *enc);

/* ------------------------------------------------------------------------- */
/* Packetization (map a coded frame to / from MTU-sized network packets)     */
/* ------------------------------------------------------------------------- */

/* Split a coded frame into packets no larger than `mtu`. Fills the caller's
 * `packets` array (up to max_packets) with views into `frame` (no copy where
 * possible; fragment headers are written into `scratch`). Returns packet count,
 * or 0 if max_packets is too small. */
size_t c2dv_packetize(const uint8_t *frame, size_t frame_len, size_t mtu,
                      c2dv_packet *packets, size_t max_packets,
                      uint8_t *scratch, size_t scratch_cap);

/* ------------------------------------------------------------------------- */
/* Decoder API                                                               */
/* ------------------------------------------------------------------------- */

c2dv_decoder *c2dv_decoder_new(const c2dv_decoder_config *cfg);
void          c2dv_decoder_free(c2dv_decoder *dec);

/* Decode one coded frame into `out` (in cfg->output_fmt). The decoder keeps
 * its reference-frame buffer internally across calls. */
void c2dv_decoder_decode(c2dv_decoder *dec,
                         const uint8_t *in, size_t in_len,
                         void *out);

/* Reassemble a frame from received packets (handles reorder / loss). Returns
 * true if the frame is decodable (possibly with concealed lost tiles). The
 * reassembled bytes are written to `frame_out` (cap frame_cap). On loss, fills
 * `lost_tiles` (up to max_lost) so the caller can issue a NACK/LRR. */
bool c2dv_reassemble(c2dv_decoder *dec,
                     const c2dv_packet *packets, size_t n_packets,
                     uint8_t *frame_out, size_t frame_cap, size_t *frame_len,
                     uint32_t *lost_tiles, size_t max_lost, size_t *n_lost);

/* Change the runtime complexity dial (max_lod / dering) between frames. */
void c2dv_decoder_set_complexity(c2dv_decoder *dec, uint8_t max_lod,
                                 bool enable_dering);

/* ------------------------------------------------------------------------- */
/* Inspection / validation (no decode)                                       */
/* ------------------------------------------------------------------------- */

bool c2dv_is_frame(const uint8_t *in, size_t in_len);
bool c2dv_frame_inspect(const uint8_t *in, size_t in_len, c2dv_frame_info *info);
/* Fill tiles[0..min(count, n_tiles)); returns total tile count. */
uint32_t c2dv_frame_tiles(const uint8_t *in, size_t in_len,
                          c2dv_tile_info *tiles, uint32_t count);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* C2DV_H */
