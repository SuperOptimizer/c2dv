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
void c2dv_metal_dequantize (c2dv_metal *m, const int32_t *coef, float *tiles,
                            uint32_t n_tiles, uint32_t layout_id, float qstep);
void c2dv_metal_motion_comp(c2dv_metal *m, const float *ref_plane, uint32_t pw,
                            uint32_t ph, const int32_t *meta, uint32_t n_tiles,
                            float *pred_tiles);

#ifdef __cplusplus
}
#endif

#endif /* C2DV_METAL_H */
