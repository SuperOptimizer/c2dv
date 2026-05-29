/* c2dv_fdct_bench — fast DCT (butterfly) vs rowwise-FMA matmul-DCT.
 *
 * The matmul-DCT is O(N^2) per 1D pass. A fast DCT exploits the cosine
 * structure for O(N log N). This measures the inverse 8x8 separable DCT three
 * ways over a 1080p frame's worth of blocks:
 *   (1) rowwise-FMA matmul (the codec's current optimized path)
 *   (2) AAN/LLM-style fast 1D iDCT (separable, hand-butterfly for N=8)
 *   (3) accuracy cross-check (must match a reference matmul within tolerance)
 *
 * Build: clang -O3 -mcpu=native -ffp-contract=fast c2dv_fdct_bench.c -o build/fdct_bench
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double now_ms(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec/1e6; }

#define N 8
#define NBLK (1920*1088/(N*N))

static float D[N*N], DT[N*N];
static void build(void){
    for(int k=0;k<N;k++){ float ck=(k==0)?sqrtf(1.0f/N):sqrtf(2.0f/N);
        for(int n=0;n<N;n++) D[k*N+n]=ck*cosf((float)M_PI*(2*n+1)*k/(2*N)); }
    for(int i=0;i<N;i++)for(int k=0;k<N;k++) DT[i*N+k]=D[k*N+i];
}

/* (1) rowwise-FMA matmul inverse, separable (matches codec gpn_dct_inv_block). */
static void idct_matmul(const float *C, float *X, float *tmp){
    for(int y=0;y<N;y++){ float a[N]; for(int u=0;u<N;u++)a[u]=0;
        const float *d=DT+y*N; for(int v=0;v<N;v++){float dd=d[v]; const float*cr=C+v*N;
            for(int u=0;u<N;u++)a[u]+=dd*cr[u];} for(int u=0;u<N;u++)tmp[y*N+u]=a[u]; }
    for(int y=0;y<N;y++){ float a[N]; for(int x=0;x<N;x++)a[x]=0;
        const float *tr=tmp+y*N; for(int u=0;u<N;u++){float t=tr[u]; const float*dr=D+u*N;
            for(int x=0;x<N;x++)a[x]+=t*dr[x];} for(int x=0;x<N;x++)X[y*N+x]=a[x]; }
}

/* (2) AAN-style fast 1D inverse DCT-8 (Arai-Agui-Nakajima), scaled.
 * Classic 8-point: 5 mul + 29 add per 1D (vs 64 mul for matmul). We use the
 * standard LLM butterfly form. Operates on one length-8 vector in place. */
static const float c1=0.980785f,c2=0.923880f,c3=0.831470f,c4=0.707107f,
                   c5=0.555570f,c6=0.382683f,c7=0.195090f;
static void idct8_1d(float *v){
    /* even part (DCT-IV-ish on 0,2,4,6) + odd part (1,3,5,7) — LLM flowgraph */
    float s0=v[0],s1=v[1],s2=v[2],s3=v[3],s4=v[4],s5=v[5],s6=v[6],s7=v[7];
    /* even */
    float t0=(s0+s4)*c4, t1=(s0-s4)*c4;
    float t2=s2*c6+s6*c2, t3=s2*c2-s6*c6;
    float e0=t0+t3, e3=t0-t3, e1=t1+t2, e2=t1-t2;
    /* odd */
    float o0=s1*c1+s7*c7, o3=s1*c7-s7*c1;
    float o1=s5*c5+s3*c3, o2=s5*c3-s3*c5;
    float r0=o0+o1, r3=o0-o1, r1=o3+o2, r2=o3-o2;
    float w1=(r3-r1)*c4, w2=(r3+r1)*c4; /* rotate */
    float p0=r0, p3=r2, p1=w1, p2=w2;
    v[0]=e0+p0; v[7]=e0-p0;
    v[1]=e1+p1; v[6]=e1-p1;
    v[2]=e2+p2; v[5]=e2-p2;
    v[3]=e3+p3; v[4]=e3-p3;
}
static void idct_fast(const float *C, float *X, float *tmp){
    for(int y=0;y<N;y++){ float r[N]; for(int u=0;u<N;u++)r[u]=C[u*N+y]; /* col */
        idct8_1d(r); for(int u=0;u<N;u++)tmp[u*N+y]=r[u]; }
    for(int y=0;y<N;y++){ float r[N]; for(int x=0;x<N;x++)r[x]=tmp[y*N+x];
        idct8_1d(r); for(int x=0;x<N;x++)X[y*N+x]=r[x]; }
}

int main(void){
    build();
    const int REP=80;
    printf("=== fast-DCT(butterfly) vs rowwise-FMA matmul, iDCT-8, %d blocks, %d reps ===\n", NBLK, REP);
    size_t bytes=(size_t)NBLK*N*N*sizeof(float);
    float *in=malloc(bytes),*o1=malloc(bytes),*o2=malloc(bytes);
    unsigned s=1; for(int i=0;i<NBLK*N*N;i++){s=s*1664525u+1013904223u; in[i]=((int)(s>>9)-(1<<22))/(float)(1<<19);}

    { float tmp[N*N]; for(int b=0;b<NBLK;b++) idct_matmul(in+b*N*N,o1+b*N*N,tmp);
      double t=now_ms(); for(int r=0;r<REP;r++)for(int b=0;b<NBLK;b++) idct_matmul(in+b*N*N,o1+b*N*N,tmp);
      double ms=(now_ms()-t)/REP; printf("(1) rowwise-FMA matmul : %7.3f ms\n", ms); }
    { float tmp[N*N]; for(int b=0;b<NBLK;b++) idct_fast(in+b*N*N,o2+b*N*N,tmp);
      double t=now_ms(); for(int r=0;r<REP;r++)for(int b=0;b<NBLK;b++) idct_fast(in+b*N*N,o2+b*N*N,tmp);
      double ms=(now_ms()-t)/REP; printf("(2) fast butterfly DCT : %7.3f ms\n", ms); }
    /* accuracy: fast vs matmul (they implement the same transform up to the AAN
     * scaling/const precision). Report RMS to see if it's codec-acceptable. */
    double sse=0,maxe=0; for(int i=0;i<NBLK*N*N;i++){double e=o1[i]-o2[i]; sse+=e*e; if(fabs(e)>maxe)maxe=fabs(e);}
    printf("    fast-vs-matmul RMS=%.4f max=%.4f\n", sqrt(sse/(NBLK*N*N)), maxe);
    printf("\n(if (2) << (1) and RMS small, fast-DCT is the win; note: bitstream\n");
    printf("would change — encoder+decoder both switch, so RMS just needs to be\n");
    printf("low enough that RD/quality is unaffected, NOT bit-exact vs matmul.)\n");
    free(in);free(o1);free(o2); return 0;
}
