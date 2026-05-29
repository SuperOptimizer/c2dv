/* c2dv Metal decode kernels (MSL). Native GPU decode for Apple platforms.
 *
 * Mirrors the CPU reference float math in c2dv.c so a Metal-decoded frame
 * matches the CPU path within float tolerance. Decode-side kernels only:
 * inverse CDF 9/7 / 5/3 DWT, inverse 8x8 DCT, dequantize, motion compensation.
 * One threadgroup per 128x128 tile (128 threads), tile in threadgroup memory.
 *
 * This source is compiled at runtime via newLibraryWithSource (no offline
 * `metal` toolchain required).
 */
#include <metal_stdlib>
using namespace metal;

constant int  TILE_N   = 128;
constant int  TILE_PIX = 128 * 128;
constant int  DCT_N    = 8;
constant int  N_LEVELS = 5;

constant float DWT_A = -1.586134342;
constant float DWT_B = -0.052980118;
constant float DWT_C =  0.882911075;
constant float DWT_D =  0.443506852;
constant float DWT_K =  1.230174105;

static inline float dequantize_one(int q, float step) {
    if (q == 0) return 0.0;
    float s = (q < 0) ? -1.0 : 1.0;
    return s * (float(abs(q)) + 0.375) * step;
}

static inline float subband_weight(int subband) {
    if (subband == 0) return 0.12;
    int idx   = subband - 1;
    int level = 5 - (idx / 3);
    int kind  = idx % 3;
    float base = pow(float(1 << (5 - level)), 0.9);
    if (kind == 2) base *= 2.3;
    return base;
}

static inline int subband_of(int x, int y) {
    int ll = TILE_N >> N_LEVELS;
    if (x < ll && y < ll) return 0;
    for (int level = N_LEVELS; level >= 1; level--) {
        int s = TILE_N >> level;
        bool right  = x >= s && x < 2*s;
        bool bottom = y >= s && y < 2*s;
        if (x < 2*s && y < 2*s) {
            if (right && !bottom) return 1 + (N_LEVELS - level) * 3 + 0;
            if (!right && bottom) return 1 + (N_LEVELS - level) * 3 + 1;
            if (right && bottom)  return 1 + (N_LEVELS - level) * 3 + 2;
        }
    }
    return 0;
}

/* ---- dequantize (int coef -> float plane) -------------------------------- */
struct QuantPush { uint n_tiles; uint layout_id; float qstep; };

kernel void dequantize(device const int   *coef   [[buffer(0)]],
                       device       float *fdata  [[buffer(1)]],
                       constant QuantPush &pc      [[buffer(2)]],
                       uint gid [[thread_position_in_grid]],
                       uint gsz [[threads_per_grid]])
{
    uint per_tile = uint(TILE_PIX);
    uint total = pc.n_tiles * per_tile;
    for (uint i = gid; i < total; i += gsz) {
        uint p = i % per_tile;
        int x = int(p % uint(TILE_N));
        int y = int(p / uint(TILE_N));
        float step;
        if (pc.layout_id == 0u) step = pc.qstep * subband_weight(subband_of(x, y));
        else {
            int inblk = (x % DCT_N) + (y % DCT_N) * DCT_N;
            step = (inblk == 0) ? pc.qstep * 0.5 : pc.qstep;
        }
        fdata[i] = dequantize_one(coef[i], step);
    }
}

/* ---- inverse CDF 9/7 DWT -------------------------------------------------- */
struct InvPush { uint n_tiles; uint apply_levels; };

static void unlift97(thread float *line, int n) {
    for (int i = 0; i < n; i += 2) line[i] *= DWT_K;
    for (int i = 1; i < n; i += 2) line[i] *= (1.0 / DWT_K);
    line[0] -= 2.0 * DWT_D * line[1];
    for (int i = 2; i < n; i += 2) line[i] -= DWT_D * (line[i-1] + line[(i+1 < n) ? i+1 : n-2]);
    if ((n & 1) == 0) line[n-1] -= 2.0 * DWT_C * line[n-2];
    for (int i = 1; i < n - 1; i += 2) line[i] -= DWT_C * (line[i-1] + line[i+1]);
    line[0] -= 2.0 * DWT_B * line[1];
    for (int i = 2; i < n; i += 2) line[i] -= DWT_B * (line[i-1] + line[(i+1 < n) ? i+1 : n-2]);
    if ((n & 1) == 0) line[n-1] -= 2.0 * DWT_A * line[n-2];
    for (int i = 1; i < n - 1; i += 2) line[i] -= DWT_A * (line[i-1] + line[i+1]);
}

kernel void dwt97_inverse(device float *data [[buffer(0)]],
                          constant InvPush &pc [[buffer(1)]],
                          uint tile [[threadgroup_position_in_grid]],
                          uint lid  [[thread_position_in_threadgroup]],
                          threadgroup float *s [[threadgroup(0)]])
{
    if (tile >= pc.n_tiles) return;
    uint base = tile * uint(TILE_PIX);
    for (int x = 0; x < TILE_N; x++)
        s[int(lid) * TILE_N + x] = data[base + lid * uint(TILE_N) + uint(x)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sz = TILE_N >> N_LEVELS;
    for (uint lvl = 0u; lvl < pc.apply_levels; lvl++) {
        int s2 = sz * 2;
        if (int(lid) < s2) {
            float line[128]; int h = s2 / 2;
            for (int i = 0; i < h; i++) {
                line[2*i]   = s[i * TILE_N + int(lid)];
                line[2*i+1] = s[(h + i) * TILE_N + int(lid)];
            }
            unlift97(line, s2);
            for (int y = 0; y < s2; y++) s[y * TILE_N + int(lid)] = line[y];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(lid) < s2) {
            float line[128]; int h = s2 / 2;
            for (int i = 0; i < h; i++) {
                line[2*i]   = s[int(lid) * TILE_N + i];
                line[2*i+1] = s[int(lid) * TILE_N + h + i];
            }
            unlift97(line, s2);
            for (int x = 0; x < s2; x++) s[int(lid) * TILE_N + x] = line[x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sz = s2;
    }
    for (int x = 0; x < TILE_N; x++)
        data[base + lid * uint(TILE_N) + uint(x)] = s[int(lid) * TILE_N + x];
}

/* ---- inverse 5/3 DWT (baseline) ------------------------------------------ */
static void unlift53(thread float *line, int n) {
    line[0] -= floor((line[1]*2.0 + 2.0) * 0.25);
    for (int i = 2; i < n; i += 2) line[i] -= floor((line[i-1] + line[(i+1<n)?i+1:n-2] + 2.0) * 0.25);
    for (int i = 1; i < n - 1; i += 2) line[i] += floor((line[i-1] + line[i+1]) * 0.5);
    if ((n & 1) == 0) line[n-1] += floor(line[n-2]);
}

kernel void dwt53_inverse(device float *data [[buffer(0)]],
                          constant InvPush &pc [[buffer(1)]],
                          uint tile [[threadgroup_position_in_grid]],
                          uint lid  [[thread_position_in_threadgroup]],
                          threadgroup float *s [[threadgroup(0)]])
{
    if (tile >= pc.n_tiles) return;
    uint base = tile * uint(TILE_PIX);
    for (int x = 0; x < TILE_N; x++)
        s[int(lid) * TILE_N + x] = data[base + lid * uint(TILE_N) + uint(x)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int sz = TILE_N >> N_LEVELS;
    for (uint lvl = 0u; lvl < pc.apply_levels; lvl++) {
        int s2 = sz * 2;
        if (int(lid) < s2) {
            float line[128]; int h = s2 / 2;
            for (int i = 0; i < h; i++) { line[2*i]=s[i*TILE_N+int(lid)]; line[2*i+1]=s[(h+i)*TILE_N+int(lid)]; }
            unlift53(line, s2);
            for (int y = 0; y < s2; y++) s[y * TILE_N + int(lid)] = line[y];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(lid) < s2) {
            float line[128]; int h = s2 / 2;
            for (int i = 0; i < h; i++) { line[2*i]=s[int(lid)*TILE_N+i]; line[2*i+1]=s[int(lid)*TILE_N+h+i]; }
            unlift53(line, s2);
            for (int x = 0; x < s2; x++) s[int(lid) * TILE_N + x] = line[x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sz = s2;
    }
    for (int x = 0; x < TILE_N; x++)
        data[base + lid * uint(TILE_N) + uint(x)] = s[int(lid) * TILE_N + x];
}

/* ---- inverse 8x8 DCT ------------------------------------------------------ */
struct DctPush { uint n_tiles; };

static inline float cbasis(int k, int n) {
    float ck = (k == 0) ? sqrt(1.0 / float(DCT_N)) : sqrt(2.0 / float(DCT_N));
    return ck * cos(3.14159265358979 * float(2*n + 1) * float(k) / float(2 * DCT_N));
}

kernel void dct8_inverse(device float *data [[buffer(0)]],
                         constant DctPush &pc [[buffer(1)]],
                         uint tile [[threadgroup_position_in_grid]],
                         uint blk  [[thread_position_in_threadgroup]])
{
    if (tile >= pc.n_tiles || blk >= 256u) return;
    uint base = tile * uint(TILE_PIX);
    int bpr = TILE_N / DCT_N;
    int bx = int(blk % uint(bpr)) * DCT_N;
    int by = int(blk / uint(bpr)) * DCT_N;
    float in_[64], t[64], out_[64];
    for (int y = 0; y < DCT_N; y++)
        for (int x = 0; x < DCT_N; x++)
            in_[y*DCT_N+x] = data[base + uint((by+y)*TILE_N + (bx+x))];
    for (int u = 0; u < DCT_N; u++)
        for (int y = 0; y < DCT_N; y++) {
            float acc = 0.0;
            for (int v = 0; v < DCT_N; v++) acc += in_[v*DCT_N+u] * cbasis(v, y);
            t[y*DCT_N+u] = acc;
        }
    for (int y = 0; y < DCT_N; y++)
        for (int x = 0; x < DCT_N; x++) {
            float acc = 0.0;
            for (int u = 0; u < DCT_N; u++) acc += t[y*DCT_N+u] * cbasis(u, x);
            out_[y*DCT_N+x] = acc;
        }
    for (int y = 0; y < DCT_N; y++)
        for (int x = 0; x < DCT_N; x++)
            data[base + uint((by+y)*TILE_N + (bx+x))] = out_[y*DCT_N + x];
}

/* ---- motion compensation -------------------------------------------------- */
struct McPush { uint n_tiles; uint pw; uint ph; };

kernel void motion_comp(device const float *ref  [[buffer(0)]],
                        device       float *pred [[buffer(1)]],
                        device const int   *meta [[buffer(2)]],
                        constant McPush &pc       [[buffer(3)]],
                        uint tile [[threadgroup_position_in_grid]],
                        uint lid  [[thread_position_in_threadgroup]])
{
    if (tile >= pc.n_tiles) return;
    int tx = meta[tile*4u + 0u], ty = meta[tile*4u + 1u];
    int dx = meta[tile*4u + 2u], dy = meta[tile*4u + 3u];
    int pw = int(pc.pw), ph = int(pc.ph);
    int y = int(lid);
    int sy = clamp(ty * TILE_N + y + dy, 0, ph - 1);
    uint obase = tile * uint(TILE_PIX) + uint(y) * uint(TILE_N);
    for (int x = 0; x < TILE_N; x++) {
        int sx = clamp(tx * TILE_N + x + dx, 0, pw - 1);
        pred[obase + uint(x)] = ref[uint(sy) * uint(pw) + uint(sx)];
    }
}
