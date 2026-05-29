/* c2dv GPU compute — shared definitions.
 *
 * One workgroup processes one 128x128 tile. Tiles are laid out contiguously in
 * the float buffers: tile t occupies [t*16384 .. t*16384+16384).
 *
 * The math mirrors c2dv.c exactly (float CDF 9/7 lifting, 8x8 DCT-II, dead-zone
 * quant) so GPU and CPU reconstructions agree within float tolerance — the
 * CPU path stays the reference.
 */
#ifndef C2DV_COMMON_GLSL
#define C2DV_COMMON_GLSL

const int  TILE_N   = 128;
const int  TILE_PIX = 128 * 128;
const int  DCT_N    = 8;
const int  N_LEVELS = 5;

/* CDF 9/7 lifting constants (must match DWT_A..K in c2dv.c). */
const float DWT_A = -1.586134342;
const float DWT_B = -0.052980118;
const float DWT_C =  0.882911075;
const float DWT_D =  0.443506852;
const float DWT_K =  1.230174105;

/* Dead-zone quantize / dequantize (match quantize_one / dequantize_one). */
int quantize_one(float v, float step) {
    float inv = 1.0 / step;
    int s = (v < 0.0) ? -1 : 1;
    int m = int(abs(v) * inv);
    return s * m;
}
float dequantize_one(int q, float step) {
    if (q == 0) return 0.0;
    float s = (q < 0) ? -1.0 : 1.0;
    return s * (float(abs(q)) + 0.375) * step;
}

/* Per-subband CSF weight (match subband_weight). subband 0=LL, then per level
 * (coarse->fine) HL,LH,HH. */
float subband_weight(int subband) {
    if (subband == 0) return 0.12;
    int idx   = subband - 1;
    int level = 5 - (idx / 3);
    int kind  = idx % 3;
    float base = pow(float(1 << (5 - level)), 0.9);
    if (kind == 2) base *= 2.3;
    return base;
}

#endif
