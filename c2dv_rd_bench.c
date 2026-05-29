/* c2dv_rd_bench — rate-distortion harness on game-like content.
 *
 * Speed is done; this measures QUALITY-PER-BIT. It generates content with the
 * features real game frames have (smooth gradients, hard UI edges, fine texture,
 * high-frequency detail, text-like patterns) — the synthetic test pattern is too
 * smooth and inflates PSNR. Sweeps quality across profiles/backends and reports
 * PSNR + bpp so we can see the real RD curves and target the worst gaps.
 *
 * Build: cc -O3 -ffast-math -mcpu=native c2dv_rd_bench.c -L build -lc2dv -lm \
 *   -framework Accelerate -framework Metal -framework Foundation -framework QuartzCore \
 *   -Xpreprocessor -fopenmp -lomp -o build/rd_bench   (or just link libc2dv.a)
 */
#include "c2dv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t rng = 0x12345678;
static uint32_t rnd(void){ rng = rng*1664525u + 1013904223u; return rng; }

/* Game-like frame with a pan offset `t` (simulates camera motion for RC tests). */
static void gen_game_t(uint8_t *px, uint32_t w, uint32_t h, int t)
{
    rng = 0x12345678 + (uint32_t)t*2654435761u;
    int pan = t * 7;
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x0 = 0; x0 < w; x0++) {
            uint32_t x = (x0 + pan) % w;
            uint32_t i = (y*w + x0)*4;
            float fr=60+120.0f*(float)y/h, fg=80+100.0f*(float)y/h, fb=160-80.0f*(float)y/h;
            float tt=30.0f*sinf(x*0.08f)*cosf(y*0.06f)+20.0f*sinf((x+y)*0.13f);
            fr+=tt; fg+=tt*0.8f; fb+=tt*0.5f;
            if (x>w/3 && x<2*w/3 && y>h/2){ int hf=((int)(rnd()>>26))-16; fr+=hf;fg+=hf;fb+=hf; }
            if (x0<w/4 && y<h/6){ fr=fg=fb=20;
                if(((x0/3)^(y/5))&1&&(x0%9)<5&&(y%7)<4) fr=fg=fb=235;
                if(x0<3||y<3||x0>w/4-4||y>h/6-4) fr=fg=fb=255; }
            int r=(int)fr,g=(int)fg,b=(int)fb;
            px[i+0]=r<0?0:r>255?255:r; px[i+1]=g<0?0:g>255?255:g;
            px[i+2]=b<0?0:b>255?255:b; px[i+3]=255;
        }
}
/* Game-like frame: smooth shaded background + textured region + hard-edged HUD
 * box with "text" + fine high-frequency detail + a little noise. */
static void gen_game(uint8_t *px, uint32_t w, uint32_t h)
{
    rng = 0x12345678;
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++) {
            uint32_t i = (y*w + x)*4;
            /* shaded gradient background (sky/ground) */
            float fr = 60 + 120.0f*(float)y/h;
            float fg = 80 + 100.0f*(float)y/h;
            float fb = 160 - 80.0f*(float)y/h;
            /* mid-frequency "terrain texture" */
            float t = 30.0f*sinf(x*0.08f)*cosf(y*0.06f) + 20.0f*sinf((x+y)*0.13f);
            fr += t; fg += t*0.8f; fb += t*0.5f;
            /* high-frequency detail patch (foliage/gravel) in a region */
            if (x > w/3 && x < 2*w/3 && y > h/2) {
                int hf = ((int)(rnd()>>26)) - 16;     /* +-16 noise */
                fr += hf; fg += hf; fb += hf;
            }
            /* hard-edged HUD panel top-left with sharp "text" bars */
            if (x < w/4 && y < h/6) {
                fr = fg = fb = 20;                    /* dark panel */
                if (((x/3) ^ (y/5)) & 1 && (x%9) < 5 && (y%7) < 4) fr = fg = fb = 235; /* text */
                if (x < 3 || y < 3 || x > w/4-4 || y > h/6-4) { fr=fg=fb=255; } /* border */
            }
            int r=(int)fr,g=(int)fg,b=(int)fb;
            px[i+0]=r<0?0:r>255?255:r; px[i+1]=g<0?0:g>255?255:g;
            px[i+2]=b<0?0:b>255?255:b; px[i+3]=255;
        }
}

static double psnr(const uint8_t *a, const uint8_t *b, uint32_t w, uint32_t h){
    double mse=0; uint32_t n=w*h;
    for(uint32_t i=0;i<n;i++) for(int c=0;c<3;c++){ double d=(double)a[i*4+c]-b[i*4+c]; mse+=d*d; }
    mse/=(n*3.0); return mse<=0?99.0:10.0*log10(255.0*255.0/mse);
}

/* Mean SSIM on luma over 8x8 windows (the standard perceptual quality metric;
 * PSNR can't see perceptual differences that SSIM captures). Returns 0..1. */
static double ssim_luma(const uint8_t *a, const uint8_t *b, uint32_t w, uint32_t h){
    const double C1=6.5025, C2=58.5225; /* (0.01*255)^2, (0.03*255)^2 */
    double total=0; long nwin=0;
    for(uint32_t by=0; by+8<=h; by+=8) for(uint32_t bx=0; bx+8<=w; bx+=8){
        double ma=0,mb=0,va=0,vb=0,cov=0;
        for(int y=0;y<8;y++)for(int x=0;x<8;x++){
            uint32_t i=((by+y)*w+(bx+x))*4;
            double la=0.299*a[i]+0.587*a[i+1]+0.114*a[i+2];
            double lb=0.299*b[i]+0.587*b[i+1]+0.114*b[i+2];
            ma+=la; mb+=lb;
        }
        ma/=64; mb/=64;
        for(int y=0;y<8;y++)for(int x=0;x<8;x++){
            uint32_t i=((by+y)*w+(bx+x))*4;
            double la=0.299*a[i]+0.587*a[i+1]+0.114*a[i+2];
            double lb=0.299*b[i]+0.587*b[i+1]+0.114*b[i+2];
            va+=(la-ma)*(la-ma); vb+=(lb-mb)*(lb-mb); cov+=(la-ma)*(lb-mb);
        }
        va/=63; vb/=63; cov/=63;
        double s=((2*ma*mb+C1)*(2*cov+C2))/((ma*ma+mb*mb+C1)*(va+vb+C2));
        total+=s; nwin++;
    }
    return nwin?total/nwin:1.0;
}

static void run(const char *label, c2dv_profile prof, uint8_t blk, uint8_t ent,
                const uint8_t *src, uint8_t *dst, uint32_t w, uint32_t h){
    printf("%-22s | %5s | %s\n", label, "bpp", " PSNR");
    for (float q = 20.0f; q <= 90.0f; q += 15.0f) {
        c2dv_encoder_config ec = {
            .width=w, .height=h, .input_fmt=C2DV_FMT_RGBA8, .profile=prof,
            .flags=C2DV_FLAG_COLOR_YCOCG, .quality=q, .framerate_num=60,
            .framerate_den=1, .bit_depth=8, .dct_block_log2=blk, .entropy_backend=ent,
        };
        c2dv_encoder *enc = c2dv_encoder_new(&ec);
        c2dv_decoder_config dc = { .output_fmt=C2DV_FMT_RGBA8, .bit_depth=8 };
        c2dv_decoder *dec = c2dv_decoder_new(&dc);
        size_t cap = c2dv_encoder_max_size(enc);
        uint8_t *bs = malloc(cap);
        size_t n = c2dv_encoder_encode(enc, src, NULL, bs, cap);
        c2dv_decoder_decode(dec, bs, n, dst);
        double p = psnr(src, dst, w, h);
        double bpp = (double)n*8.0/(w*h);
        double mbps = (double)n*8.0*60.0/1e6;
        printf("  q=%4.0f: %6.3f bpp  %6.2f dB   (%.1f Mbps@60)\n", q, bpp, p, mbps);
        free(bs); c2dv_encoder_free(enc); c2dv_decoder_free(dec);
    }
    printf("\n");
}

int main(int argc, char**argv){
    uint32_t w=1920, h=1080;
    uint8_t *src=malloc((size_t)w*h*4), *dst=malloc((size_t)w*h*4);
    /* C2DV_IMG=path,W,H loads a raw RGBA8 frame (real content) instead of the
     * synthetic generator — for honest perceptual/chroma/RDOQ measurement. */
    const char *img = getenv("C2DV_IMG");
    if (img) {
        char path[512]; uint32_t iw=0,ih=0;
        if (sscanf(img, "%511[^,],%u,%u", path, &iw, &ih) == 3 && iw && ih) {
            FILE *f = fopen(path,"rb");
            if (f) { w=iw; h=ih; free(src); free(dst);
                src=malloc((size_t)w*h*4); dst=malloc((size_t)w*h*4);
                size_t got=fread(src,1,(size_t)w*h*4,f); fclose(f);
                printf("[loaded real image %s %ux%u, %zu bytes]\n", path, w, h, got);
            }
        }
    } else gen_game(src, w, h);
    (void)argc;(void)argv;
    printf("=== c2dv RD on game-like 1080p content (budget: 25 Mbit/1080p60) ===\n\n");
    /* What quality do we actually get at the 25 Mbit/1080p60 budget? (rate ctrl) */
    printf("=== AT 25 Mbit budget (capped-VBR), MAIN profile ===\n");
    for (uint64_t mbps = 10; mbps <= 50; mbps += 15) {
        c2dv_encoder_config ec = { .width=w,.height=h,.input_fmt=C2DV_FMT_RGBA8,
            .profile=C2DV_PROFILE_MAIN, .flags=C2DV_FLAG_COLOR_YCOCG,
            .target_bitrate_bps=mbps*1000000ull, .framerate_num=60,.framerate_den=1,.bit_depth=8 };
        c2dv_encoder *enc=c2dv_encoder_new(&ec);
        c2dv_decoder_config dc={.output_fmt=C2DV_FMT_RGBA8,.bit_depth=8,
            .enable_dering = getenv("C2DV_DERING")!=NULL };
        c2dv_decoder *dec=c2dv_decoder_new(&dc);
        size_t cap=c2dv_encoder_max_size(enc); uint8_t*bs=malloc(cap);
        /* encode MOVING frames so RC sees real INTER cost; measure avg over settled frames */
        uint8_t *fr_buf=malloc((size_t)w*h*4);
        double p=0,ss=0,ach=0; size_t tot=0; int meas=0;
        for(int f=0;f<12;f++){ gen_game_t(fr_buf,w,h,f);
            size_t n=c2dv_encoder_encode(enc,fr_buf,NULL,bs,cap); c2dv_decoder_decode(dec,bs,n,dst);
            if(f>=6){ tot+=n; p+=psnr(fr_buf,dst,w,h); ss+=ssim_luma(fr_buf,dst,w,h); meas++; } }
        ach=(double)tot/meas*8*60/1e6; p/=meas; ss/=meas;
        free(fr_buf);
        printf("  target=%llu Mbps -> achieved %.1f Mbps, PSNR %.2f dB, SSIM %.4f\n",(unsigned long long)mbps,ach,p,ss);
        free(bs); c2dv_encoder_free(enc); c2dv_decoder_free(dec);
    }
    printf("\n");
    run("MAIN (9/7 wavelet)", C2DV_PROFILE_MAIN, 0, 0, src, dst, w, h);
    run("GPU-NATIVE N=8 rANS",  C2DV_PROFILE_GPU_NATIVE, 3, C2DV_ENTROPY_RANS, src, dst, w, h);
    run("GPU-NATIVE N=16 rANS", C2DV_PROFILE_GPU_NATIVE, 4, C2DV_ENTROPY_RANS, src, dst, w, h);
    run("GPU-NATIVE N=32 rANS", C2DV_PROFILE_GPU_NATIVE, 5, C2DV_ENTROPY_RANS, src, dst, w, h);
    run("BASELINE (5/3)",  C2DV_PROFILE_BASELINE, 0, 0, src, dst, w, h);
#ifdef C2DV_ENTROPY_STATS
    if (getenv("C2DV_ENTROPY_STATS")) {
        extern double g_es_syms, g_es_zeros, g_es_bits, g_es_esc, g_es_freqtab;
        printf("=== ENTROPY ACCOUNTING (cumulative across all encodes above) ===\n");
        printf("  total coefs:   %.0f\n", g_es_syms);
        printf("  zeros:         %.1f%%\n", 100.0*g_es_zeros/g_es_syms);
        printf("  escapes:       %.2f%% (each ~8b overhead beyond the esc symbol)\n", 100.0*g_es_esc/g_es_syms);
        printf("  ideal entropy: %.3f bits/coef (rANS achieves ~this)\n", g_es_bits/g_es_syms);
        printf("  freq-table overhead: %.0f bytes total\n", g_es_freqtab);
    }
#endif
    free(src); free(dst);
    return 0;
}
