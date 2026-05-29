/* c2dv_gpu — optional Vulkan-compute acceleration for the transform/quant/MC
 * kernels. Cross-vendor (NVIDIA / AMD / Intel) via a single set of SPIR-V
 * compute shaders. The CPU path in c2dv.c remains the reference and fallback;
 * this layer offloads the embarrassingly-parallel per-tile math.
 *
 * Scope (v1): forward/inverse CDF 9/7 and 5/3 DWT, 8x8 DCT (fwd/inv), dead-zone
 * quant/dequant, motion compensation. rANS entropy coding stays on the CPU.
 *
 * Build: this file compiles only when Vulkan is found (C2DV_HAVE_VULKAN). When
 * absent, c2dv_gpu_available() returns false and callers use the CPU path.
 */
#ifndef C2DV_GPU_H
#define C2DV_GPU_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct c2dv_gpu c2dv_gpu;

/* True if c2dv was built with Vulkan and a compute-capable device is present. */
bool c2dv_gpu_available(void);

/* Create / destroy a GPU context. Returns NULL if unavailable. */
c2dv_gpu *c2dv_gpu_new(void);
void      c2dv_gpu_free(c2dv_gpu *g);

/* Which wavelet a batch uses. */
typedef enum c2dv_gpu_wavelet { C2DV_GPU_DWT_97 = 0, C2DV_GPU_DWT_53 = 1 } c2dv_gpu_wavelet;

/* Batch transform of `n_tiles` contiguous 128x128 float tiles (16384 floats
 * each) in `tiles`, in place. */
void c2dv_gpu_dwt_forward (c2dv_gpu *g, float *tiles, uint32_t n_tiles, c2dv_gpu_wavelet w);
void c2dv_gpu_dwt_inverse (c2dv_gpu *g, float *tiles, uint32_t n_tiles, c2dv_gpu_wavelet w,
                           uint32_t apply_levels);
void c2dv_gpu_dct_forward (c2dv_gpu *g, float *tiles, uint32_t n_tiles);
void c2dv_gpu_dct_inverse (c2dv_gpu *g, float *tiles, uint32_t n_tiles);

/* GPU-native configurable matmul-DCT inverse + scatter+dequant (correctness-
 * ready for discrete NVIDIA/AMD; mirrors the Metal gpn path). blkN in {8,16,32}. */
void c2dv_gpu_gpn_dct_inverse(c2dv_gpu *g, float *tiles, uint32_t n_tiles, uint32_t blkN);
void c2dv_gpu_gpn_scatter(c2dv_gpu *g, const int32_t *coef, float *tiles,
                          uint32_t n_tiles, uint32_t blkN, uint32_t apply_layers,
                          float qstep);

/* Dead-zone quant/dequant. layout 0 = wavelet subband, 1 = DCT block. */
void c2dv_gpu_quantize  (c2dv_gpu *g, const float *tiles, int32_t *coef,
                         uint32_t n_tiles, uint32_t layout_id, float qstep);
void c2dv_gpu_dequantize(c2dv_gpu *g, const int32_t *coef, float *tiles,
                         uint32_t n_tiles, uint32_t layout_id, float qstep);

/* Motion-compensated prediction: gather `n_tiles` 128x128 predictions from a
 * `pw`x`ph` reference plane. meta = [tx, ty, dx, dy] per tile (4 ints/tile). */
void c2dv_gpu_motion_comp(c2dv_gpu *g, const float *ref_plane, uint32_t pw,
                          uint32_t ph, const int32_t *meta, uint32_t n_tiles,
                          float *pred_tiles);

/* GPU rANS over independent coefficient layers (byte-identical to CPU).
 * See the c2dv_metal equivalents for the buffer-layout contract. */
void c2dv_gpu_rans_decode(c2dv_gpu *g, const uint8_t *bytes, size_t bytes_len,
                          const uint32_t *desc, const uint32_t *coef_off,
                          uint32_t n_layers, int32_t *coef, size_t coef_count);
size_t c2dv_gpu_rans_encode(c2dv_gpu *g, const int32_t *coef, size_t coef_count,
                            const uint32_t *idesc, uint32_t n_layers,
                            uint8_t *out, size_t out_cap,
                            uint32_t *body_off, uint32_t *body_len);

#ifdef __cplusplus
}
#endif

#endif /* C2DV_GPU_H */
