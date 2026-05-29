/* c2dv_pipeline_bench — measures GPU async multi-frame pipelining.
 *
 * The GPU-native decode per frame is: CPU entropy (~1ms) + GPU transform (~9ms,
 * currently a blocking waitUntilCompleted) + CPU MC/color (~few ms). Synchronous
 * = sum. Pipelined = submit frame N's GPU transform, overlap frame N+1's CPU
 * entropy + frame N-1's CPU MC/color under it, then wait. This bench drives the
 * async slot API (submit/wait) with simulated CPU work to measure the overlap.
 *
 * Build: clang++ -std=c++17 -O3 -DC2DV_HAVE_METAL=1 -I third_party/metal-cpp \
 *   c2dv_pipeline_bench.cpp c2dv_metal.cpp -framework Metal -framework Foundation \
 *   -framework QuartzCore -I build -o build/pipeline_bench
 */
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <cmath>
#include "c2dv_metal.h"

using clk = std::chrono::high_resolution_clock;
static double ms(clk::time_point a, clk::time_point b){ return std::chrono::duration<double,std::milli>(b-a).count(); }

static const uint32_t NT = 135, BLK = 16, LODS = 6, TILEF = 128*128;

/* Simulated CPU-side per-frame work (entropy decode + MC + color) — a memory-
 * bound float loop sized to ~match the real ~3-4ms of CPU work per frame. */
static volatile float g_sink;
static void cpu_work(float *buf, size_t n){
    float s=0; for(size_t i=0;i<n;i++){ buf[i]=buf[i]*1.0001f+0.5f; s+=buf[i]; } g_sink=s;
}

int main(){
    if(!c2dv_metal_available()){ printf("no Metal\n"); return 0; }
    c2dv_metal *m = c2dv_metal_new();
    const int FRAMES = 60;
    size_t coefN = (size_t)NT*TILEF;
    /* scratch to simulate CPU work (~entropy+MC+color memory traffic) */
    size_t worklen = (size_t)NT*TILEF; float *work = (float*)malloc(worklen*sizeof(float));
    for(size_t i=0;i<worklen;i++) work[i]=(float)(i&255);

    /* fill a coef buffer once (content irrelevant for timing) */
    auto fill = [&](int32_t *c){ for(size_t i=0;i<coefN;i++) c[i]=(int32_t)(i&63)-32; };

    /* ---- (A) SYNCHRONOUS: per frame submit+wait, then CPU work ---- */
    {
        // warm
        int32_t *c = c2dv_metal_gpn_coef_ptr(m, NT); fill(c);
        c2dv_metal_gpn_run_fused(m, NT, BLK, LODS, 8.0f);
        auto t0=clk::now();
        for(int f=0;f<FRAMES;f++){
            int32_t *cc = c2dv_metal_gpn_coef_ptr(m, NT); fill(cc);   /* entropy (CPU) */
            c2dv_metal_gpn_run_fused(m, NT, BLK, LODS, 8.0f);          /* GPU + WAIT */
            cpu_work(work, worklen);                                   /* MC+color (CPU) */
        }
        printf("(A) synchronous  : %6.2f ms/frame\n", ms(t0,clk::now())/FRAMES);
    }

    /* ---- (B) PIPELINED: submit slot, do CPU work, wait prior slot ---- */
    {
        // warm both slots
        for(uint32_t s=0;s<2;s++){ int32_t*c=c2dv_metal_gpn_coef_ptr_slot(m,s,NT); fill(c);
            c2dv_metal_gpn_submit_slot(m,s,NT,BLK,LODS,8.0f); c2dv_metal_gpn_wait_slot(m,s); }
        auto t0=clk::now();
        uint32_t slot=0; bool have_prev=false; uint32_t prev=0;
        for(int f=0;f<FRAMES;f++){
            int32_t *cc = c2dv_metal_gpn_coef_ptr_slot(m, slot, NT); fill(cc); /* entropy N */
            c2dv_metal_gpn_submit_slot(m, slot, NT, BLK, LODS, 8.0f);          /* GPU N (no wait) */
            if(have_prev){ c2dv_metal_gpn_wait_slot(m, prev); cpu_work(work, worklen); } /* finish N-1 */
            prev=slot; have_prev=true; slot ^= 1u;
        }
        c2dv_metal_gpn_wait_slot(m, prev); cpu_work(work, worklen);
        printf("(B) pipelined    : %6.2f ms/frame\n", ms(t0,clk::now())/FRAMES);
    }

    /* ---- (C) CORRECTNESS: async slot output == sync output for same input ---- */
    {
        int32_t *cs = c2dv_metal_gpn_coef_ptr(m, NT); fill(cs);
        float *sync_out = c2dv_metal_gpn_run_fused(m, NT, BLK, LODS, 8.0f);
        float *snap = (float*)malloc(coefN*sizeof(float));
        memcpy(snap, sync_out, coefN*sizeof(float));
        int32_t *ca = c2dv_metal_gpn_coef_ptr_slot(m, 0, NT); fill(ca);
        c2dv_metal_gpn_submit_slot(m, 0, NT, BLK, LODS, 8.0f);
        float *async_out = c2dv_metal_gpn_wait_slot(m, 0);
        double maxe=0; for(size_t i=0;i<coefN;i++){ double e=fabs(snap[i]-async_out[i]); if(e>maxe)maxe=e; }
        printf("(C) async vs sync output max err: %.2e %s\n", maxe, maxe<1e-3?"(OK)":"(MISMATCH!)");
        free(snap);
    }

    free(work); c2dv_metal_free(m);
    printf("\n(B<A => async pipelining overlaps CPU work under the GPU transform.)\n");
    return 0;
}
