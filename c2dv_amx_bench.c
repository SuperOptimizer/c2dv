/* c2dv_amx_bench — head-to-head matmul-DCT: scalar vs Accelerate/BLAS vs SME.
 *
 * The GPU-native transform is Dᵀ·X·D (two GEMMs per NxN block). On Apple Silicon
 * the matrix coprocessor (private AMX on M1-M3, standard ARM SME on M4) is the
 * natural accelerator. This measures three CPU paths over a 1080p frame's worth
 * of 16x16 blocks:
 *   (1) scalar separable matmul-DCT (what the codec does now)
 *   (2) Accelerate cblas_sgemm (dispatches to AMX/SME internally) — official
 *   (3) batched cblas_sgemm (all blocks as one big GEMM, amortizes call cost)
 * plus a correctness cross-check. SME intrinsics are added if the toolchain and
 * chip support them (M4: FEAT_SME).
 *
 * Build: clang -O3 c2dv_amx_bench.c -framework Accelerate -o build/amx_bench
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <Accelerate/Accelerate.h>

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

#define N 16
#define NBLK (1920 * 1088 / (N * N))   /* 1080p luma worth of 16x16 blocks */

static float D[N * N];   /* DCT-II basis, row k = basis vector k */
static void build_dct(void) {
    for (int k = 0; k < N; k++) {
        float ck = (k == 0) ? sqrtf(1.0f / N) : sqrtf(2.0f / N);
        for (int n = 0; n < N; n++)
            D[k * N + n] = ck * cosf((float)M_PI * (2 * n + 1) * k / (2 * N));
    }
}

/* (1) scalar separable inverse: X = Dᵀ·C·D, two hand GEMMs (matches codec). */
static void idct_scalar(const float *C, float *X, float *tmp) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float s = 0; for (int k = 0; k < N; k++) s += D[k*N+i] * C[k*N+j];
            tmp[i*N+j] = s;
        }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float s = 0; for (int k = 0; k < N; k++) s += tmp[i*N+k] * D[j*N+k];
            X[i*N+j] = s;
        }
}

/* (1b) cache-friendly: precompute Dᵀ so BOTH passes are unit-stride dot products
 * (the column pass's D[k*N+i] strided access blocks autovectorization). */
static float DT[N*N];
static void build_dt(void){ for(int i=0;i<N;i++)for(int k=0;k<N;k++) DT[i*N+k]=D[k*N+i]; }
static void idct_scalar_dt(const float *C, float *X, float *tmp) {
    /* tmp[i][j] = sum_k DT[i][k]*C[k][j] — but C is accessed strided in k.
     * Reorder: accumulate into tmp rows. tmp[i] += DT[i][k] * C[k] (row vec). */
    for (int i = 0; i < N; i++) {
        float acc[N]; for (int j=0;j<N;j++) acc[j]=0;
        for (int k = 0; k < N; k++) { float d = DT[i*N+k]; const float *cr = C+k*N;
            for (int j=0;j<N;j++) acc[j] += d * cr[j]; }      /* unit-stride FMA */
        for (int j=0;j<N;j++) tmp[i*N+j]=acc[j];
    }
    for (int i = 0; i < N; i++) {
        float acc[N]; for (int j=0;j<N;j++) acc[j]=0;
        const float *tr = tmp+i*N;
        for (int k = 0; k < N; k++) { float t = tr[k]; const float *dr = DT+k*N;
            for (int j=0;j<N;j++) acc[j] += t * dr[j]; }       /* X[i] = tmp[i]·D = sum_k tmp[i][k]·Dᵀ[k] */
        for (int j=0;j<N;j++) X[i*N+j]=acc[j];
    }
}

/* (2) per-block BLAS: tmp = Dᵀ·C (D is NxN, so use cblas_sgemm transposed). */
static void idct_blas(const float *C, float *X, float *tmp) {
    /* tmp = Dᵀ * C : (NxN)ᵀ * (NxN). cblas: C = alpha*op(A)*op(B)+beta*C */
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, N, N, N,
                1.0f, D, N, C, N, 0.0f, tmp, N);
    /* X = tmp * D */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N,
                1.0f, tmp, N, D, N, 0.0f, X, N);
}

int main(void) {
    build_dct();
    const int REP = 50;
    printf("=== c2dv matmul-DCT: scalar vs Accelerate/SME (Apple M4) ===\n");
    printf("%d blocks of %dx%d (1080p luma), %d reps\n\n", NBLK, N, N, REP);

    size_t bytes = (size_t)NBLK * N * N * sizeof(float);
    float *in  = malloc(bytes), *out = malloc(bytes), *out2 = malloc(bytes);
    unsigned s = 1;
    for (int i = 0; i < NBLK*N*N; i++){ s=s*1664525u+1013904223u; in[i]=((int)(s>>9)-(1<<22))/(float)(1<<19); }

    /* (1) scalar */
    { float tmp[N*N];
      for (int b=0;b<NBLK;b++) idct_scalar(in+b*N*N, out+b*N*N, tmp); /* warm */
      double t0=now_ms();
      for (int r=0;r<REP;r++) for (int b=0;b<NBLK;b++) idct_scalar(in+b*N*N, out+b*N*N, tmp);
      double ms=(now_ms()-t0)/REP;
      double flop=(double)NBLK*4.0*N*N*N;
      printf("(1) scalar separable     : %7.3f ms  | %.1f GFLOP/s\n", ms, flop/ms/1e6);
    }
    /* (1b) cache-friendly rowwise-FMA scalar */
    { build_dt(); float tmp[N*N];
      for (int b=0;b<NBLK;b++) idct_scalar_dt(in+b*N*N, out2+b*N*N, tmp); /* warm */
      double t0=now_ms();
      for (int r=0;r<REP;r++) for (int b=0;b<NBLK;b++) idct_scalar_dt(in+b*N*N, out2+b*N*N, tmp);
      double ms=(now_ms()-t0)/REP;
      double flop=(double)NBLK*4.0*N*N*N;
      double maxerr=0; for(int i=0;i<NBLK*N*N;i++){double e=fabs(out[i]-out2[i]); if(e>maxerr)maxerr=e;}
      printf("(1b) rowwise-FMA scalar  : %7.3f ms  | %.1f GFLOP/s  (err %.1e)\n", ms, flop/ms/1e6, maxerr);
    }

    /* (2) per-block BLAS (AMX/SME via Accelerate) */
    { float tmp[N*N];
      for (int b=0;b<NBLK;b++) idct_blas(in+b*N*N, out2+b*N*N, tmp); /* warm */
      double t0=now_ms();
      for (int r=0;r<REP;r++) for (int b=0;b<NBLK;b++) idct_blas(in+b*N*N, out2+b*N*N, tmp);
      double ms=(now_ms()-t0)/REP;
      double flop=(double)NBLK*4.0*N*N*N;
      printf("(2) per-block cblas_sgemm: %7.3f ms  | %.1f GFLOP/s\n", ms, flop/ms/1e6);
      double maxerr=0; for(int i=0;i<NBLK*N*N;i++){double e=fabs(out[i]-out2[i]); if(e>maxerr)maxerr=e;}
      printf("    vs scalar max err: %.2e\n", maxerr);
    }
    /* (3) FULLY batched: both transforms as big GEMMs (the real AMX/SME test).
     *   col xform: T[b] = Dᵀ·C[b]  =>  Tbig(N x N·NBLK) = Dᵀ · Cbig, Cbig blocks
     *              stacked as column groups.
     *   row xform: out[b] = T[b]·D  <=>  out[b]ᵀ = Dᵀ·T[b]ᵀ. Stack T[b]ᵀ as
     *              column groups (= transpose each NxN within Tbig's block) and
     *              GEMM by Dᵀ again, then transpose back.
     * Shuffles are O(NBLK·N²) memory ops; the GEMMs are the big matrix-unit work. */
    {
        float *Cbig = malloc(bytes), *Tbig = malloc(bytes), *Obig = malloc(bytes);
        float *outb = malloc(bytes);
        double t0=now_ms();
        for (int r=0;r<REP;r++) {
            for (int b=0;b<NBLK;b++)               /* pack blocks as column groups */
                for (int i=0;i<N;i++) for (int j=0;j<N;j++)
                    Cbig[i*(N*NBLK) + b*N + j] = in[b*N*N + i*N + j];
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, N, N*NBLK, N,
                        1.0f, D, N, Cbig, N*NBLK, 0.0f, Tbig, N*NBLK);
            for (int b=0;b<NBLK;b++)               /* transpose each block in place into col groups */
                for (int i=0;i<N;i++) for (int j=0;j<N;j++)
                    Cbig[i*(N*NBLK) + b*N + j] = Tbig[j*(N*NBLK) + b*N + i];
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, N, N*NBLK, N,
                        1.0f, D, N, Cbig, N*NBLK, 0.0f, Obig, N*NBLK);
            for (int b=0;b<NBLK;b++)               /* unpack + transpose back */
                for (int i=0;i<N;i++) for (int j=0;j<N;j++)
                    outb[b*N*N + i*N + j] = Obig[j*(N*NBLK) + b*N + i];
        }
        double ms=(now_ms()-t0)/REP;
        double flop=(double)NBLK*4.0*N*N*N;
        printf("(3) fully-batched GEMM   : %7.3f ms  | %.1f GFLOP/s (both xforms big GEMMs)\n", ms, flop/ms/1e6);
        double maxerr=0; for(int i=0;i<NBLK*N*N;i++){double e=fabs(out[i]-outb[i]); if(e>maxerr)maxerr=e;}
        printf("    vs scalar max err: %.2e\n", maxerr);
        free(Cbig); free(Tbig); free(Obig); free(outb);
    }

    printf("\nInterpretation: (2)/(3) use Accelerate which dispatches to the M4's\n");
    printf("matrix unit (AMX/SME). If they beat (1), AMX/SME helps the codec's\n");
    printf("transform; batching amortizes the per-call overhead of tiny 16x16 GEMMs.\n");
    free(in); free(out); free(out2);
    return 0;
}
