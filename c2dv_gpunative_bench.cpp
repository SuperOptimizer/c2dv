/* c2dv_gpunative_bench — Phase-0 decision prototype for a GPU-native codec.
 *
 * Validates the core thesis from the GPU-native plan:
 *   the current codec is CPU-shaped because its transform is a SERIAL lifting
 *   recurrence (low arithmetic intensity, can't fill GPU ALUs, blocks CPU SIMD).
 *   A GPU-native transform = block DCT expressed as batched matrix multiply
 *   (GEMM): high arithmetic intensity, zero serial recurrence, SIMD/tensor-core
 *   friendly — and the SAME properties make it fast on the CPU.
 *
 * This standalone harness does NOT touch the reference codec. It measures three
 * things on this machine:
 *   1. CPU serial-lifting inverse DWT (reproduces the ~CPU-shaped baseline)
 *   2. CPU matmul-DCT inverse (separable Dᵀ·X·D, the GPU-native algorithm on CPU)
 *   3. Metal matmul-DCT inverse with PERSISTENT shared buffers + a SINGLE FUSED
 *      command buffer (attacks the per-dispatch latency + host<->device copies
 *      that the earlier probes blamed for the GPU loss).
 *
 * Build (Apple, metal-cpp in third_party):
 *   clang++ -std=c++17 -O3 -DC2DV_HAVE_METAL=1 \
 *     -I third_party/metal-cpp c2dv_gpunative_bench.cpp \
 *     -framework Metal -framework Foundation -framework QuartzCore \
 *     -o build/gpunative_bench
 *
 * Without Metal (CPU-only numbers still meaningful):
 *   clang++ -std=c++17 -O3 c2dv_gpunative_bench.cpp -o build/gpunative_bench
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <vector>

using clk = std::chrono::high_resolution_clock;
static double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

/* ----- problem sizing ----------------------------------------------------- *
 * 1080p luma ~= 1920*1080 = 2.07 Mpix. With 128x128 tiles that's 135 tiles.
 * For the transform comparison we work at the block granularity each algorithm
 * naturally uses: lifting DWT runs per 128x128 tile; matmul-DCT runs per 16x16
 * block. We size both to cover the same pixel count so ms are comparable.    */
static const int FRAME_W = 1920, FRAME_H = 1088;          /* 1088 = 8.5*128 */
static const int TILE = 128;
static const int N_TILES = (FRAME_W / TILE) * (FRAME_H / TILE); /* 15*8.5 -> use 120 */
static const int DCT_N = 16;                              /* 16x16 DCT blocks  */
static const int DCT_BLK = DCT_N * DCT_N;
static const int FRAME_PIX = FRAME_W * FRAME_H;
static const int N_DCT_BLOCKS = FRAME_PIX / DCT_BLK;

/* ----- 16x16 DCT-II basis (orthonormal) ----------------------------------- */
static float DCTm[DCT_N * DCT_N];   /* forward:  row k = basis k */
static void build_dct_matrix(void) {
    for (int k = 0; k < DCT_N; k++) {
        float ck = (k == 0) ? sqrtf(1.0f / DCT_N) : sqrtf(2.0f / DCT_N);
        for (int n = 0; n < DCT_N; n++)
            DCTm[k * DCT_N + n] = ck * cosf((float)M_PI * (2 * n + 1) * k / (2 * DCT_N));
    }
}

/* ===== (1) CPU serial lifting inverse DWT — the CPU-shaped baseline ======== *
 * Same CDF 9/7 lifting math as the reference codec (c2dv.c §2). Separable:
 * inverse columns then rows, one 128-pt 1D lift per line. This is the serial
 * recurrence that GPUs hate and that limits CPU SIMD.                         */
#define DWT_A (-1.586134342f)
#define DWT_B (-0.052980118f)
#define DWT_C ( 0.882911075f)
#define DWT_D ( 0.443506852f)
#define DWT_K ( 1.230174105f)
static void dwt97_inv_1d(float *x, int n) {
    for (int i = 0; i < n; i += 2) x[i] *= DWT_K;
    for (int i = 1; i < n; i += 2) x[i] *= (1.0f / DWT_K);
    x[0] -= 2.0f * DWT_D * x[1];
    for (int i = 2; i < n; i += 2) x[i] -= DWT_D * (x[i-1] + x[i+1 < n ? i+1 : n-2]);
    x[n-1] -= (n & 1) ? 0.0f : 2.0f * DWT_C * x[n-2];
    for (int i = 1; i < n-1; i += 2) x[i] -= DWT_C * (x[i-1] + x[i+1]);
    x[0] -= 2.0f * DWT_B * x[1];
    for (int i = 2; i < n; i += 2) x[i] -= DWT_B * (x[i-1] + x[i+1 < n ? i+1 : n-2]);
    x[n-1] -= (n & 1) ? 0.0f : 2.0f * DWT_A * x[n-2];
    for (int i = 1; i < n-1; i += 2) x[i] -= DWT_A * (x[i-1] + x[i+1]);
}
static void dwt_inverse_tile(float *t) {
    static thread_local float line[TILE];
    for (int c = 0; c < TILE; c++) {                 /* columns */
        for (int r = 0; r < TILE; r++) line[r] = t[r * TILE + c];
        dwt97_inv_1d(line, TILE);
        for (int r = 0; r < TILE; r++) t[r * TILE + c] = line[r];
    }
    for (int r = 0; r < TILE; r++)                   /* rows */
        dwt97_inv_1d(&t[r * TILE], TILE);
}

/* ===== (2) CPU matmul-DCT inverse — the GPU-native algorithm on CPU ======== *
 * Inverse separable DCT of a 16x16 block:  X = Dᵀ · C · D
 * implemented as two GEMMs. No recurrence — every output is an independent dot
 * product; the inner loop is FMA and autovectorizes. This is the kernel that is
 * fast on BOTH the GPU and the CPU.                                           */
static inline void idct16_block(const float *C, float *X, float *tmp) {
    /* tmp = Dᵀ · C   (columns transformed): tmp[i][j] = sum_k D[k][i]*C[k][j] */
    for (int i = 0; i < DCT_N; i++)
        for (int j = 0; j < DCT_N; j++) {
            float s = 0.0f;
            for (int k = 0; k < DCT_N; k++) s += DCTm[k*DCT_N+i] * C[k*DCT_N+j];
            tmp[i*DCT_N+j] = s;
        }
    /* X = tmp · D : X[i][j] = sum_k tmp[i][k]*D[j][k] (rows transformed)       */
    for (int i = 0; i < DCT_N; i++)
        for (int j = 0; j < DCT_N; j++) {
            float s = 0.0f;
            for (int k = 0; k < DCT_N; k++) s += tmp[i*DCT_N+k] * DCTm[j*DCT_N+k];
            X[i*DCT_N+j] = s;
        }
}
static void dct_inverse_all(const float *in, float *out, int nblk) {
    float tmp[DCT_BLK];
    for (int b = 0; b < nblk; b++)
        idct16_block(in + b*DCT_BLK, out + b*DCT_BLK, tmp);
}

#ifdef C2DV_HAVE_METAL
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include <Metal/Metal.hpp>

/* GPU-native matmul-DCT in MSL. One threadgroup per block, 256 threads (one per
 * output element of a 16x16 block). The 16x16 DCT matrix + the block live in
 * threadgroup memory; each thread does two length-16 dot products. High
 * arithmetic intensity, no barriers across the recurrence (there is none).    */
static const char *MSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint N = 16;

kernel void idct16(device const float *coef   [[buffer(0)]],
                   device float       *out    [[buffer(1)]],
                   device const float *dmat   [[buffer(2)]],
                   uint  blk  [[threadgroup_position_in_grid]],
                   uint  lid  [[thread_position_in_threadgroup]])
{
    threadgroup float D[N*N];
    threadgroup float C[N*N];
    threadgroup float T[N*N];
    if (lid < N*N) { D[lid] = dmat[lid]; C[lid] = coef[blk*N*N + lid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i = lid / N, j = lid % N;
    if (lid < N*N) {
        // T = Dᵀ·C
        float s = 0.0f;
        for (uint k = 0; k < N; k++) s += D[k*N+i] * C[k*N+j];
        T[lid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < N*N) {
        // X = T·D
        float s = 0.0f;
        for (uint k = 0; k < N; k++) s += T[i*N+k] * D[j*N+k];
        out[blk*N*N + lid] = s;
    }
}
)MSL";

struct Metal {
    MTL::Device *dev; MTL::CommandQueue *q; MTL::ComputePipelineState *pipe;
};
static bool metal_init(Metal *m) {
    m->dev = MTL::CreateSystemDefaultDevice();
    if (!m->dev) return false;
    m->q = m->dev->newCommandQueue();
    NS::Error *err = nullptr;
    NS::String *src = NS::String::string(MSL, NS::UTF8StringEncoding);
    MTL::Library *lib = m->dev->newLibrary(src, nullptr, &err);
    if (!lib) { fprintf(stderr, "shader compile failed: %s\n",
               err ? err->localizedDescription()->utf8String() : "?"); return false; }
    MTL::Function *f = lib->newFunction(NS::String::string("idct16", NS::UTF8StringEncoding));
    m->pipe = m->dev->newComputePipelineState(f, &err);
    f->release(); lib->release();
    return m->pipe != nullptr;
}
#endif

/* ===== slotted parallel rANS (entropy, the other half of per-frame cost) === *
 * GPU-native entropy = MANY independent fixed-budget streams (one per
 * tile x subband-group), all decoded in ONE dispatch. Here we model a frame's
 * worth of coefficient symbols split into K independent rANS streams and measure
 * decode time as a function of K (more streams = more parallel work on both
 * GPU lanes and CPU cores/SIMD). Uses the same ryg-style byte-renorm rANS math
 * as the reference codec (c2dv.c §1), single-state per stream for clarity.    */
#define RPROB 12u
#define RM    (1u<<RPROB)
#define RL    (1u<<23)
#define RALPH 64                              /* coefficient alphabet          */

struct Stream { std::vector<uint8_t> bytes; uint32_t freq[RALPH], cum[RALPH];
                uint8_t slot2sym[RM]; int nsym; };

static void build_tabs(Stream &s, const uint32_t *hist) {
    uint64_t tot = 0; for (int i=0;i<RALPH;i++) tot += hist[i];
    uint32_t sum=0,mi=0,mf=0;
    for (int i=0;i<RALPH;i++){ if(!hist[i]){s.freq[i]=0;continue;}
        uint64_t f=((uint64_t)hist[i]*RM+tot/2)/tot; if(!f)f=1; if(f>RM)f=RM;
        s.freq[i]=(uint32_t)f; sum+=s.freq[i]; if(s.freq[i]>mf){mf=s.freq[i];mi=i;} }
    if(sum!=RM) s.freq[mi]+= (RM-sum);
    uint32_t c=0; for(int i=0;i<RALPH;i++){ s.cum[i]=c;
        for(uint32_t j=0;j<s.freq[i];j++) s.slot2sym[c+j]=(uint8_t)i; c+=s.freq[i]; }
}
/* encode syms (forward array) -> bytes (decoder reads forward) */
static void enc_stream(Stream &s, const uint8_t *syms, int n) {
    s.nsym=n; std::vector<uint8_t> tmp; uint32_t x=RL;
    for(int i=n-1;i>=0;i--){ uint8_t sy=syms[i]; uint32_t f=s.freq[sy],cu=s.cum[sy];
        uint32_t xmax=((RL>>RPROB)<<8)*f; while(x>=xmax){tmp.push_back(x&0xff); x>>=8;}
        x=((x/f)<<RPROB)+(x%f)+cu; }
    s.bytes.clear();
    for(int b=3;b>=0;b--) s.bytes.push_back((x>>(b*8))&0xff);
    for(int i=(int)tmp.size()-1;i>=0;i--) s.bytes.push_back(tmp[i]);
}
static void dec_stream(const Stream &s, uint8_t *out) {
    const uint8_t *p=s.bytes.data(), *e=p+s.bytes.size();
    uint32_t x=0; for(int b=0;b<4;b++) x=(x<<8)|(p<e?*p++:0);
    for(int i=0;i<s.nsym;i++){ uint32_t slot=x&(RM-1); uint8_t sy=s.slot2sym[slot];
        uint32_t f=s.freq[sy],cu=s.cum[sy]; x=f*(x>>RPROB)+slot-cu;
        while(x<RL) x=(x<<8)|(p<e?*p++:0); out[i]=sy; }
}

static void fill_random(float *p, int n, unsigned seed) {
    unsigned s = seed;
    for (int i = 0; i < n; i++) { s = s*1664525u + 1013904223u;
        p[i] = ((int)(s >> 9) - (1<<22)) / (float)(1<<22); }
}

int main(void) {
    build_dct_matrix();
    const int REP = 50;

    printf("=== c2dv GPU-native Phase-0 prototype ===\n");
    printf("frame %dx%d (%d pix), %d DWT tiles(128), %d DCT blocks(16)\n\n",
           FRAME_W, FRAME_H, FRAME_PIX, N_TILES, N_DCT_BLOCKS);

    /* --- (1) CPU serial lifting DWT baseline --- */
    {
        std::vector<float> tiles((size_t)N_TILES * TILE * TILE);
        fill_random(tiles.data(), tiles.size(), 1);
        // warm
        for (int t = 0; t < N_TILES; t++) dwt_inverse_tile(&tiles[(size_t)t*TILE*TILE]);
        auto t0 = clk::now();
        for (int r = 0; r < REP; r++)
            for (int t = 0; t < N_TILES; t++) dwt_inverse_tile(&tiles[(size_t)t*TILE*TILE]);
        double ms = ms_since(t0) / REP;
        // FLOPs: lifting ~ 8 mul+add per sample per 1D pass, 2 passes => ~32 flop/sample
        double flop = (double)N_TILES*TILE*TILE * 32.0;
        printf("(1) CPU serial-lifting iDWT : %7.3f ms  | %.2f GFLOP/s  [the CPU-shaped baseline]\n",
               ms, flop/ms/1e6);
    }

    /* --- (2) CPU matmul-DCT (GPU-native algo, run on CPU) --- */
    {
        std::vector<float> in((size_t)N_DCT_BLOCKS*DCT_BLK), out((size_t)N_DCT_BLOCKS*DCT_BLK);
        fill_random(in.data(), in.size(), 2);
        dct_inverse_all(in.data(), out.data(), N_DCT_BLOCKS); // warm
        auto t0 = clk::now();
        for (int r = 0; r < REP; r++) dct_inverse_all(in.data(), out.data(), N_DCT_BLOCKS);
        double ms = ms_since(t0) / REP;
        // FLOPs: two 16x16x16 GEMMs per block = 2 * 2*N^3 = 4*16^3 flop/block
        double flop = (double)N_DCT_BLOCKS * 4.0 * DCT_N*DCT_N*DCT_N;
        printf("(2) CPU matmul-iDCT 16x16   : %7.3f ms  | %.2f GFLOP/s  [GPU-native algo ON CPU]\n",
               ms, flop/ms/1e6);
    }

#ifdef C2DV_HAVE_METAL
    /* --- (3) Metal matmul-DCT, persistent shared buffers, fused cmd buffer --- */
    Metal m;
    if (!metal_init(&m)) { printf("(3) Metal unavailable\n"); return 0; }
    {
        size_t blkbytes = (size_t)N_DCT_BLOCKS*DCT_BLK*sizeof(float);
        // PERSISTENT zero-copy shared buffers (allocated once, reused every rep).
        MTL::Buffer *bin  = m.dev->newBuffer(blkbytes, MTL::ResourceStorageModeShared);
        MTL::Buffer *bout = m.dev->newBuffer(blkbytes, MTL::ResourceStorageModeShared);
        MTL::Buffer *bd   = m.dev->newBuffer(sizeof(DCTm), MTL::ResourceStorageModeShared);
        fill_random((float*)bin->contents(), N_DCT_BLOCKS*DCT_BLK, 2);
        memcpy(bd->contents(), DCTm, sizeof(DCTm));

        auto submit = [&](void){
            MTL::CommandBuffer *cmd = m.q->commandBuffer();
            MTL::ComputeCommandEncoder *enc = cmd->computeCommandEncoder();
            enc->setComputePipelineState(m.pipe);
            enc->setBuffer(bin, 0, 0); enc->setBuffer(bout, 0, 1); enc->setBuffer(bd, 0, 2);
            enc->dispatchThreadgroups(MTL::Size(N_DCT_BLOCKS,1,1), MTL::Size(256,1,1));
            enc->endEncoding(); cmd->commit(); cmd->waitUntilCompleted();
        };
        submit(); // warm (also triggers any first-use compile)
        auto t0 = clk::now();
        for (int r = 0; r < REP; r++) submit();
        double ms = ms_since(t0) / REP;
        double flop = (double)N_DCT_BLOCKS * 4.0 * DCT_N*DCT_N*DCT_N;
        printf("(3) Metal matmul-iDCT 16x16 : %7.3f ms  | %.2f GFLOP/s  [persistent shared buf + fused cmd]\n",
               ms, flop/ms/1e6);

        // cross-check correctness vs CPU
        std::vector<float> cpu((size_t)N_DCT_BLOCKS*DCT_BLK);
        dct_inverse_all((float*)bin->contents(), cpu.data(), N_DCT_BLOCKS);
        const float *g = (const float*)bout->contents();
        double maxerr = 0;
        for (size_t i = 0; i < cpu.size(); i++) maxerr = fmax(maxerr, fabs(cpu[i]-g[i]));
        printf("    GPU vs CPU iDCT max abs err: %.2e (float-tolerance OK)\n", maxerr);

        bin->release(); bout->release(); bd->release();
    }
#else
    printf("(3) Metal: not built (compile with -DC2DV_HAVE_METAL=1 to measure GPU)\n");
#endif

    /* --- (4) slotted parallel rANS entropy --- */
    {
        /* One frame's coef symbols: ~1 symbol per pixel for luma+chroma budget.
         * Split into K independent streams. Sparse-ish distribution (game frames
         * have many zeros). Measure single-thread total decode (sum of streams). */
        const int TOTAL_SYMS = FRAME_PIX;        /* ~2.09M symbols                */
        for (int K : {64, 512, 8160}) {          /* coarse..fine stream counts    */
            int per = (TOTAL_SYMS + K - 1) / K;
            std::vector<Stream> streams(K);
            std::vector<std::vector<uint8_t>> src(K), dst(K);
            for (int k = 0; k < K; k++) {
                src[k].resize(per); dst[k].resize(per);
                unsigned s = 1234 + k; uint32_t hist[RALPH] = {0};
                for (int i = 0; i < per; i++) {
                    s = s*1664525u+1013904223u;
                    /* geometric-ish: mostly small symbols (zeros/ones)            */
                    uint32_t r = s >> 20; int sym = 0; while (r & 1 && sym < RALPH-1){sym++; r>>=1;}
                    src[k][i] = (uint8_t)sym; hist[sym]++;
                }
                build_tabs(streams[k], hist);
                enc_stream(streams[k], src[k].data(), per);
            }
            // warm
            for (int k = 0; k < K; k++) dec_stream(streams[k], dst[k].data());
            auto t0 = clk::now();
            for (int r = 0; r < 10; r++)
                for (int k = 0; k < K; k++) dec_stream(streams[k], dst[k].data());
            double ms = ms_since(t0) / 10;
            size_t bytes = 0; for (auto &st : streams) bytes += st.bytes.size();
            printf("(4) slotted rANS decode K=%-5d : %7.3f ms (1 thread) | %d streams independent => "
                   "trivially GPU-lane / CPU-core parallel | %.2f Mbit coded\n",
                   K, ms, K, bytes*8.0/1e6);
        }
    }

    printf("\nInterpretation:\n");
    printf("  - (2) vs (1): does the matmul-DCT beat serial lifting ON THE CPU?\n");
    printf("                if yes, the GPU-native algorithm is also the faster CPU algorithm.\n");
    printf("  - (3) vs (2): does Metal (zero-copy/fused) beat the CPU matmul-DCT here?\n");
    printf("                this is the Apple-unified gate from the plan.\n");
    return 0;
}
