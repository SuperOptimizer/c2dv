/* c2dv_metal — native Metal decode backend for Apple platforms.
 *
 * Vulkan on macOS only runs via the MoltenVK translation layer; this provides a
 * native Metal decode path for Mac/iOS clients. Decode-side kernels only
 * (inverse DWT/DCT, dequant, motion compensation), matching the CPU reference
 * float math. The .metal source is compiled at runtime (no Xcode `metal`
 * toolchain needed at build time).
 *
 * Built only when C2DV_HAVE_METAL is defined (CMake enables it on Apple). When
 * absent, c2dv_metal_available() returns false and callers use the CPU path.
 */
#ifndef C2DV_METAL_H
#define C2DV_METAL_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct c2dv_metal c2dv_metal;

bool c2dv_metal_available(void);
c2dv_metal *c2dv_metal_new(void);
void        c2dv_metal_free(c2dv_metal *m);

typedef enum c2dv_metal_wavelet { C2DV_METAL_DWT_97 = 0, C2DV_METAL_DWT_53 = 1 } c2dv_metal_wavelet;

void c2dv_metal_dwt_inverse(c2dv_metal *m, float *tiles, uint32_t n_tiles,
                            c2dv_metal_wavelet w, uint32_t apply_levels);
void c2dv_metal_dct_inverse(c2dv_metal *m, float *tiles, uint32_t n_tiles);

/* GPU-native profile: configurable separable matmul-DCT over all tiles in place.
 * blkN in {8,16,32}. Forward on encode, inverse on decode. Output matches the
 * CPU gpn_dct_{fwd,inv}_tile within float tolerance. */
void c2dv_metal_gpn_dct_inverse(c2dv_metal *m, float *tiles, uint32_t n_tiles, uint32_t blkN);
void c2dv_metal_gpn_dct_forward(c2dv_metal *m, float *tiles, uint32_t n_tiles, uint32_t blkN);

/* Fused GPU-native INTRA decode: scatter+dequant (layered int32 coef -> spatial)
 * + inverse matmul-DCT in ONE command buffer over PERSISTENT shared buffers.
 * coef = n_tiles*16384 int32; out = n_tiles*16384 float. apply_layers caps the
 * frequency bands used (graceful LOD). Removes the per-call alloc/copy + per-
 * dispatch submit latency. */
void c2dv_metal_gpn_decode_fused(c2dv_metal *m, const int32_t *coef,
                                 uint32_t n_tiles, uint32_t blkN,
                                 uint32_t apply_layers, float qstep, float *out);

/* Zero-copy fused path (UMA): get the resident coef buffer's host pointer,
 * decode entropy straight into it, run the fused passes in place, then read the
 * returned host-visible tiles pointer directly — no host<->device memcpy. */
int32_t *c2dv_metal_gpn_coef_ptr(c2dv_metal *m, uint32_t n_tiles);
float   *c2dv_metal_gpn_run_fused(c2dv_metal *m, uint32_t n_tiles, uint32_t blkN,
                                  uint32_t apply_layers, float qstep);

/* Async double-buffered (multi-frame pipelining): coef_ptr_slot -> fill entropy
 * -> submit_slot (no wait) -> do other CPU work -> wait_slot (block + read). */
int32_t *c2dv_metal_gpn_coef_ptr_slot(c2dv_metal *m, uint32_t slot, uint32_t n_tiles);
void     c2dv_metal_gpn_submit_slot(c2dv_metal *m, uint32_t slot, uint32_t n_tiles,
                                    uint32_t blkN, uint32_t apply_layers, float qstep);
float   *c2dv_metal_gpn_wait_slot(c2dv_metal *m, uint32_t slot);
void c2dv_metal_dequantize (c2dv_metal *m, const int32_t *coef, float *tiles,
                            uint32_t n_tiles, uint32_t layout_id, float qstep);
void c2dv_metal_motion_comp(c2dv_metal *m, const float *ref_plane, uint32_t pw,
                            uint32_t ph, const int32_t *meta, uint32_t n_tiles,
                            float *pred_tiles);

/* ---- GPU rANS (batched over independent coefficient layers) ---- */

/* Decode `n_layers` rANS layer bodies in parallel. `bytes` holds all bodies
 * concatenated; desc[2*i]=byte offset of layer i within `bytes`, desc[2*i+1]=
 * symbol count; coef_off[i] = output offset into `coef`. Writes int32 coefs.
 * Byte-identical to the CPU decode_coef_layer. */
void c2dv_metal_rans_decode(c2dv_metal *m, const uint8_t *bytes, size_t bytes_len,
                            const uint32_t *desc, const uint32_t *coef_off,
                            uint32_t n_layers, int32_t *coef, size_t coef_count);

/* Encode `n_layers` coefficient layers in parallel (two GPU passes + a host
 * prefix-sum). coef holds all layers' int32 coefs; idesc[2*i]=coef offset,
 * idesc[2*i+1]=symbol count. Writes concatenated layer bodies to `out` and each
 * layer's body offset/length to body_off[i]/body_len[i]. Returns total bytes,
 * or 0 if out_cap is too small. Byte-identical to the CPU encode_coef_layer. */
size_t c2dv_metal_rans_encode(c2dv_metal *m, const int32_t *coef, size_t coef_count,
                              const uint32_t *idesc, uint32_t n_layers,
                              uint8_t *out, size_t out_cap,
                              uint32_t *body_off, uint32_t *body_len);

#ifdef __cplusplus
}
#endif

#endif /* C2DV_METAL_H */
