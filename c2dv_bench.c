/* c2dv_bench.c — throughput benchmark for the CPU and GPU paths. */
#include "c2dv.h"
#include "c2dv_gpu.h"
#include "c2dv_metal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void gen(uint8_t *px, uint32_t w, uint32_t h, int t)
{
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++) {
            uint32_t i = (y * w + x) * 4;
            px[i+0] = (uint8_t)(128 + 100 * sinf((x + t*3) * 0.02f));
            px[i+1] = (uint8_t)(128 + 100 * cosf((y + t*3) * 0.018f));
            px[i+2] = (uint8_t)((x ^ y) & 0xff);
            px[i+3] = 255;
        }
}

int main(int argc, char **argv)
{
    uint32_t w = 1920, h = 1080;
    int frames = (argc > 1) ? atoi(argv[1]) : 30;
    if (argc > 3) { w = (uint32_t)atoi(argv[2]); h = (uint32_t)atoi(argv[3]); }

    printf("c2dv bench: %ux%u, %d frames\n", w, h, frames);
    printf("accel: Vulkan=%d Metal=%d\n",
           c2dv_gpu_available(), c2dv_metal_available());

    uint8_t *src = malloc((size_t)w * h * 4);
    uint8_t *dst = malloc((size_t)w * h * 4);

    /* C2DV_PROFILE=gpu-native selects the matmul-DCT profile; C2DV_BLOCK=8/16/32
     * picks the block size. Default = MAIN (the reference wavelet codec). */
    const char *pe = getenv("C2DV_PROFILE");
    bool gpu_native = pe && (strcmp(pe, "gpu-native") == 0 || strcmp(pe, "gpn") == 0);
    const char *be = getenv("C2DV_BLOCK");
    uint8_t blog = 4;
    if (be) { int b = atoi(be); blog = (b == 8) ? 3 : (b == 32) ? 5 : 4; }
    const char *ee = getenv("C2DV_ENTROPY");
    uint8_t ent = C2DV_ENTROPY_RANS;
    if (ee) { if (!strcmp(ee,"bypass")) ent = C2DV_ENTROPY_BYPASS;
              else if (!strcmp(ee,"rice")) ent = C2DV_ENTROPY_RICE; }
    c2dv_encoder_config ec = {
        .width = w, .height = h, .input_fmt = C2DV_FMT_RGBA8,
        .profile = gpu_native ? C2DV_PROFILE_GPU_NATIVE : C2DV_PROFILE_MAIN,
        .flags = C2DV_FLAG_COLOR_YCOCG,
        .quality = 70.0f, .framerate_num = 60, .framerate_den = 1, .bit_depth = 8,
        .dct_block_log2 = gpu_native ? blog : 0,
        .entropy_backend = gpu_native ? ent : 0,
    };
    printf("profile: %s%s entropy=%s\n", gpu_native ? "GPU-NATIVE block=" : "MAIN (reference)",
           gpu_native ? (blog == 3 ? "8" : blog == 5 ? "32" : "16") : "",
           gpu_native ? (ent==1?"bypass":ent==2?"rice":"rans") : "rans");
    c2dv_encoder *enc = c2dv_encoder_new(&ec);
    c2dv_decoder_config dc = { .output_fmt = C2DV_FMT_RGBA8, .bit_depth = 8 };
    c2dv_decoder *dec = c2dv_decoder_new(&dc);
    size_t cap = c2dv_encoder_max_size(enc);
    uint8_t *bs = malloc(cap);

    /* warm up */
    gen(src, w, h, 0);
    size_t n0 = c2dv_encoder_encode(enc, src, NULL, bs, cap);
    c2dv_decoder_decode(dec, bs, n0, dst);

    double enc_ms = 0, dec_ms = 0;
    size_t total_bytes = 0;
    double mpix = (double)w * h / 1e6;

    /* C2DV_ALL_INTRA=1 forces every frame to IDR (scene_cut) so the GPU-native
     * INTRA decode path is measured in steady state (warm pipeline), not just on
     * frame 0. */
    bool all_intra = getenv("C2DV_ALL_INTRA") != NULL;
    c2dv_frame_sideinfo si = { .scene_cut = true };
    for (int f = 0; f < frames; f++) {
        gen(src, w, h, f + 1);
        double t0 = now_ms();
        size_t n = c2dv_encoder_encode(enc, src, all_intra ? &si : NULL, bs, cap);
        double t1 = now_ms();
        c2dv_decoder_decode(dec, bs, n, dst);
        double t2 = now_ms();
        enc_ms += t1 - t0;
        dec_ms += t2 - t1;
        total_bytes += n;
    }

    double enc_avg = enc_ms / frames, dec_avg = dec_ms / frames;
    printf("encode: %.2f ms/frame  (%.1f Mpix/s, %.1f fps)\n",
           enc_avg, mpix / (enc_avg/1e3), 1e3/enc_avg);
    printf("decode: %.2f ms/frame  (%.1f Mpix/s, %.1f fps)\n",
           dec_avg, mpix / (dec_avg/1e3), 1e3/dec_avg);
    printf("avg size: %.1f KB/frame (%.2f Mbps @60fps)\n",
           (double)total_bytes/frames/1024.0,
           (double)total_bytes/frames * 8 * 60 / 1e6);

    free(src); free(dst); free(bs);
    c2dv_encoder_free(enc); c2dv_decoder_free(dec);
    return 0;
}
