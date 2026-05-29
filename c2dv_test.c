/* c2dv_test.c — round-trip, PSNR, mode, LOD, temporal, RC, packet-loss tests. */

#include "c2dv.h"
#include "c2dv_gpu.h"
#include "c2dv_metal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            printf("  FAIL: ");                                                 \
            printf(__VA_ARGS__);                                                \
            printf("  (%s:%d)\n", __FILE__, __LINE__);                          \
            g_fail++;                                                           \
        } else {                                                                \
            g_pass++;                                                           \
        }                                                                       \
    } while (0)

/* ---- synthetic frame generators ----------------------------------------- */

/* A smooth gradient + a few sharp features, RGBA8. */
static void gen_frame(uint8_t *px, uint32_t w, uint32_t h, int t)
{
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++) {
            uint32_t i = (y * w + x) * 4;
            int r = (int)(128 + 100 * sinf((x + t * 3) * 0.05f));
            int g = (int)(128 + 100 * cosf((y + t * 3) * 0.04f));
            int b = (int)((x ^ y) & 0xff);
            /* a sharp moving box */
            if (x > (uint32_t)(40 + t * 2) % w && x < (uint32_t)(80 + t * 2) % w
                && y > 30 && y < 70) { r = 255; g = 0; b = 0; }
            px[i + 0] = (uint8_t)(r < 0 ? 0 : r > 255 ? 255 : r);
            px[i + 1] = (uint8_t)(g < 0 ? 0 : g > 255 ? 255 : g);
            px[i + 2] = (uint8_t)(b < 0 ? 0 : b > 255 ? 255 : b);
            px[i + 3] = 255;
        }
}

static double psnr_rgba(const uint8_t *a, const uint8_t *b, uint32_t w, uint32_t h)
{
    double mse = 0.0;
    uint32_t n = w * h;
    for (uint32_t i = 0; i < n; i++)
        for (int c = 0; c < 3; c++) {
            double d = (double)a[i * 4 + c] - b[i * 4 + c];
            mse += d * d;
        }
    mse /= (n * 3.0);
    if (mse <= 0.0) return 99.0;
    return 10.0 * log10(255.0 * 255.0 / mse);
}

/* ---- tests --------------------------------------------------------------- */

static void test_intra_roundtrip(void)
{
    printf("test: intra round-trip + PSNR\n");
    uint32_t w = 256, h = 256;
    uint8_t *src = malloc((size_t)w * h * 4);
    uint8_t *dst = malloc((size_t)w * h * 4);
    gen_frame(src, w, h, 0);

    c2dv_encoder_config ec = {
        .width = w, .height = h, .input_fmt = C2DV_FMT_RGBA8,
        .profile = C2DV_PROFILE_MAIN, .flags = C2DV_FLAG_COLOR_YCOCG,
        .quality = 75.0f, .framerate_num = 60, .framerate_den = 1,
        .bit_depth = 8,
    };
    c2dv_encoder *enc = c2dv_encoder_new(&ec);
    size_t cap = c2dv_encoder_max_size(enc);
    uint8_t *bs = malloc(cap);
    size_t n = c2dv_encoder_encode(enc, src, NULL, bs, cap);
    CHECK(n > 0, "encode produced bytes");
    CHECK(c2dv_is_frame(bs, n), "output is a c2dv frame");

    c2dv_frame_info fi;
    CHECK(c2dv_frame_inspect(bs, n, &fi), "inspect ok");
    CHECK(fi.width == w && fi.height == h, "inspect dims %ux%u", fi.width, fi.height);
    CHECK(fi.frame_type == C2DV_FRAME_IDR, "first frame is IDR");

    c2dv_decoder_config dc = { .output_fmt = C2DV_FMT_RGBA8, .bit_depth = 8 };
    c2dv_decoder *dec = c2dv_decoder_new(&dc);
    c2dv_decoder_decode(dec, bs, n, dst);

    double p = psnr_rgba(src, dst, w, h);
    printf("  intra PSNR=%.2f dB, %zu bytes (%.2f bpp)\n", p, n,
           (double)n * 8 / (w * h));
    CHECK(p > 30.0, "intra PSNR > 30 dB (got %.2f)", p);

    free(src); free(dst); free(bs);
    c2dv_encoder_free(enc); c2dv_decoder_free(dec);
}

static void test_temporal_static(void)
{
    printf("test: temporal, static scene -> SKIP/cheap\n");
    uint32_t w = 256, h = 256;
    uint8_t *src = malloc((size_t)w * h * 4);
    uint8_t *dst = malloc((size_t)w * h * 4);
    gen_frame(src, w, h, 0);

    c2dv_encoder_config ec = {
        .width = w, .height = h, .input_fmt = C2DV_FMT_RGBA8,
        .profile = C2DV_PROFILE_MAIN, .flags = C2DV_FLAG_COLOR_YCOCG,
        .quality = 75.0f, .framerate_num = 60, .framerate_den = 1, .bit_depth = 8,
    };
    c2dv_encoder *enc = c2dv_encoder_new(&ec);
    c2dv_decoder_config dc = { .output_fmt = C2DV_FMT_RGBA8, .bit_depth = 8 };
    c2dv_decoder *dec = c2dv_decoder_new(&dc);
    size_t cap = c2dv_encoder_max_size(enc);
    uint8_t *bs = malloc(cap);

    size_t idr_bytes = 0, static_bytes = 0;
    for (int f = 0; f < 3; f++) {
        /* same frame each time (fully static) */
        size_t n = c2dv_encoder_encode(enc, src, NULL, bs, cap);
        CHECK(n > 0, "encode frame %d", f);
        c2dv_decoder_decode(dec, bs, n, dst);
        double p = psnr_rgba(src, dst, w, h);
        CHECK(p > 28.0, "frame %d PSNR>28 (%.2f)", f, p);
        if (f == 0) idr_bytes = n; else static_bytes = n;
    }
    printf("  IDR=%zu bytes, static-follow=%zu bytes\n", idr_bytes, static_bytes);
    CHECK(static_bytes < idr_bytes, "static follow-frame cheaper than IDR");

    free(src); free(dst); free(bs);
    c2dv_encoder_free(enc); c2dv_decoder_free(dec);
}

static void test_temporal_motion(void)
{
    printf("test: temporal, moving content\n");
    uint32_t w = 256, h = 256;
    uint8_t *src = malloc((size_t)w * h * 4);
    uint8_t *dst = malloc((size_t)w * h * 4);

    c2dv_encoder_config ec = {
        .width = w, .height = h, .input_fmt = C2DV_FMT_RGBA8,
        .profile = C2DV_PROFILE_MAIN, .flags = C2DV_FLAG_COLOR_YCOCG,
        .quality = 70.0f, .framerate_num = 60, .framerate_den = 1, .bit_depth = 8,
    };
    c2dv_encoder *enc = c2dv_encoder_new(&ec);
    c2dv_decoder_config dc = { .output_fmt = C2DV_FMT_RGBA8, .bit_depth = 8 };
    c2dv_decoder *dec = c2dv_decoder_new(&dc);
    size_t cap = c2dv_encoder_max_size(enc);
    uint8_t *bs = malloc(cap);

    double worst = 99.0;
    for (int f = 0; f < 5; f++) {
        gen_frame(src, w, h, f);
        size_t n = c2dv_encoder_encode(enc, src, NULL, bs, cap);
        CHECK(n > 0, "encode moving frame %d", f);
        c2dv_decoder_decode(dec, bs, n, dst);
        double p = psnr_rgba(src, dst, w, h);
        if (p < worst) worst = p;
    }
    printf("  worst PSNR across motion=%.2f dB\n", worst);
    CHECK(worst > 25.0, "moving-content PSNR stays > 25 dB (got %.2f)", worst);

    free(src); free(dst); free(bs);
    c2dv_encoder_free(enc); c2dv_decoder_free(dec);
}

static void test_lod_decode(void)
{
    printf("test: LOD prefix decode\n");
    uint32_t w = 256, h = 256;
    uint8_t *src = malloc((size_t)w * h * 4);
    uint8_t *dst = malloc((size_t)w * h * 4);
    gen_frame(src, w, h, 0);

    c2dv_encoder_config ec = {
        .width = w, .height = h, .input_fmt = C2DV_FMT_RGBA8,
        .profile = C2DV_PROFILE_MAIN, .flags = C2DV_FLAG_COLOR_YCOCG,
        .quality = 80.0f, .framerate_num = 60, .framerate_den = 1, .bit_depth = 8,
    };
    c2dv_encoder *enc = c2dv_encoder_new(&ec);
    size_t cap = c2dv_encoder_max_size(enc);
    uint8_t *bs = malloc(cap);
    size_t n = c2dv_encoder_encode(enc, src, NULL, bs, cap);

    for (uint8_t lod = 0; lod <= 3; lod++) {
        c2dv_decoder_config dc = { .output_fmt = C2DV_FMT_RGBA8, .bit_depth = 8,
                                   .max_lod = lod };
        c2dv_decoder *dec = c2dv_decoder_new(&dc);
        c2dv_decoder_decode(dec, bs, n, dst);
        double p = psnr_rgba(src, dst, w, h);
        printf("  LOD %u PSNR=%.2f dB\n", lod, p);
        CHECK(p > 12.0, "LOD %u produces a sane image (%.2f)", lod, p);
        c2dv_decoder_free(dec);
    }
    free(src); free(dst); free(bs);
    c2dv_encoder_free(enc);
}

static void test_rate_control(void)
{
    printf("test: rate control tracks target bitrate\n");
    uint32_t w = 256, h = 256;
    uint8_t *src = malloc((size_t)w * h * 4);

    uint64_t target = 4000000; /* 4 Mbps */
    c2dv_encoder_config ec = {
        .width = w, .height = h, .input_fmt = C2DV_FMT_RGBA8,
        .profile = C2DV_PROFILE_MAIN, .flags = C2DV_FLAG_COLOR_YCOCG,
        .target_bitrate_bps = target, .framerate_num = 60, .framerate_den = 1,
        .bit_depth = 8, .vbv_buffer_ms = 500,
    };
    c2dv_encoder *enc = c2dv_encoder_new(&ec);
    size_t cap = c2dv_encoder_max_size(enc);
    uint8_t *bs = malloc(cap);

    size_t total = 0;
    int frames = 30;
    for (int f = 0; f < frames; f++) {
        gen_frame(src, w, h, f);
        size_t n = c2dv_encoder_encode(enc, src, NULL, bs, cap);
        CHECK(n > 0, "rc encode frame %d", f);
        total += n;
    }
    double achieved_bps = (double)total * 8 * 60 / frames;
    printf("  target=%.2f Mbps achieved=%.2f Mbps\n", target / 1e6,
           achieved_bps / 1e6);
    /* Loose bound: within 2.5x of target (rate control is approximate v1). */
    CHECK(achieved_bps < target * 2.5, "bitrate within 2.5x of target");

    free(src); free(bs);
    c2dv_encoder_free(enc);
}

static void test_packetize(void)
{
    printf("test: packetize / reassemble round-trip\n");
    uint32_t w = 256, h = 256;
    uint8_t *src = malloc((size_t)w * h * 4);
    uint8_t *dst = malloc((size_t)w * h * 4);
    gen_frame(src, w, h, 0);

    c2dv_encoder_config ec = {
        .width = w, .height = h, .input_fmt = C2DV_FMT_RGBA8,
        .profile = C2DV_PROFILE_MAIN, .flags = C2DV_FLAG_COLOR_YCOCG,
        .quality = 75.0f, .framerate_num = 60, .framerate_den = 1, .bit_depth = 8,
    };
    c2dv_encoder *enc = c2dv_encoder_new(&ec);
    size_t cap = c2dv_encoder_max_size(enc);
    uint8_t *bs = malloc(cap);
    size_t n = c2dv_encoder_encode(enc, src, NULL, bs, cap);

    size_t mtu = 1200;
    size_t max_pkts = (n / (mtu - 21)) + 2;
    c2dv_packet *pkts = malloc(max_pkts * sizeof(c2dv_packet));
    uint8_t *scratch = malloc(max_pkts * mtu);
    size_t np = c2dv_packetize(bs, n, mtu, pkts, max_pkts, scratch, max_pkts * mtu);
    CHECK(np > 0, "packetize produced %zu packets", np);

    uint8_t *reasm = malloc(n + mtu);
    size_t rlen = 0, nlost = 0;
    uint32_t lost[64];
    c2dv_decoder_config dc = { .output_fmt = C2DV_FMT_RGBA8, .bit_depth = 8 };
    c2dv_decoder *dec = c2dv_decoder_new(&dc);
    bool ok = c2dv_reassemble(dec, pkts, np, reasm, n + mtu, &rlen, lost, 64, &nlost);
    CHECK(ok, "reassemble complete frame");
    CHECK(rlen == n, "reassembled length matches (%zu vs %zu)", rlen, n);
    CHECK(memcmp(reasm, bs, n) == 0, "reassembled bytes identical");

    /* Decode the reassembled frame. */
    c2dv_decoder_decode(dec, reasm, rlen, dst);
    double p = psnr_rgba(src, dst, w, h);
    CHECK(p > 28.0, "decode reassembled frame (%.2f dB)", p);

    /* Now drop a middle packet -> loss should be signalled, header present. */
    if (np > 3) {
        c2dv_packet kept[256];
        size_t kc = 0;
        for (size_t i = 0; i < np; i++) if (i != np / 2) kept[kc++] = pkts[i];
        nlost = 0;
        bool ok2 = c2dv_reassemble(dec, kept, kc, reasm, n + mtu, &rlen, lost, 64, &nlost);
        CHECK(nlost > 0 || !ok2, "packet loss is detected");
        printf("  dropped 1 packet: decodable=%d, lost_signalled=%zu\n", ok2, nlost);
    }

    free(src); free(dst); free(bs); free(pkts); free(scratch); free(reasm);
    c2dv_encoder_free(enc); c2dv_decoder_free(dec);
}

static void test_profiles(void)
{
    printf("test: baseline profile round-trip\n");
    uint32_t w = 256, h = 256;
    uint8_t *src = malloc((size_t)w * h * 4);
    uint8_t *dst = malloc((size_t)w * h * 4);
    gen_frame(src, w, h, 0);

    c2dv_encoder_config ec = {
        .width = w, .height = h, .input_fmt = C2DV_FMT_RGBA8,
        .profile = C2DV_PROFILE_BASELINE, .flags = C2DV_FLAG_COLOR_YCOCG,
        .quality = 80.0f, .framerate_num = 60, .framerate_den = 1, .bit_depth = 8,
    };
    c2dv_encoder *enc = c2dv_encoder_new(&ec);
    size_t cap = c2dv_encoder_max_size(enc);
    uint8_t *bs = malloc(cap);
    size_t n = c2dv_encoder_encode(enc, src, NULL, bs, cap);
    CHECK(n > 0, "baseline encode");

    c2dv_decoder_config dc = { .output_fmt = C2DV_FMT_RGBA8, .bit_depth = 8 };
    c2dv_decoder *dec = c2dv_decoder_new(&dc);
    c2dv_decoder_decode(dec, bs, n, dst);
    double p = psnr_rgba(src, dst, w, h);
    printf("  baseline (5/3 wavelet) PSNR=%.2f dB\n", p);
    CHECK(p > 30.0, "baseline PSNR > 30 dB (%.2f)", p);

    free(src); free(dst); free(bs);
    c2dv_encoder_free(enc); c2dv_decoder_free(dec);
}

static void test_gray(void)
{
    printf("test: grayscale round-trip\n");
    uint32_t w = 192, h = 192;
    uint8_t *src = malloc((size_t)w * h);
    uint8_t *dst = malloc((size_t)w * h);
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++)
            src[y * w + x] = (uint8_t)(128 + 80 * sinf(x * 0.1f) * cosf(y * 0.1f));

    c2dv_encoder_config ec = {
        .width = w, .height = h, .input_fmt = C2DV_FMT_GRAY8,
        .profile = C2DV_PROFILE_MAIN, .quality = 80.0f,
        .framerate_num = 60, .framerate_den = 1, .bit_depth = 8,
    };
    c2dv_encoder *enc = c2dv_encoder_new(&ec);
    size_t cap = c2dv_encoder_max_size(enc);
    uint8_t *bs = malloc(cap);
    size_t n = c2dv_encoder_encode(enc, src, NULL, bs, cap);
    CHECK(n > 0, "gray encode");

    c2dv_decoder_config dc = { .output_fmt = C2DV_FMT_GRAY8, .bit_depth = 8 };
    c2dv_decoder *dec = c2dv_decoder_new(&dc);
    c2dv_decoder_decode(dec, bs, n, dst);
    double mse = 0;
    for (uint32_t i = 0; i < w * h; i++) {
        double d = (double)src[i] - dst[i];
        mse += d * d;
    }
    mse /= (w * h);
    double p = mse <= 0 ? 99 : 10 * log10(255.0 * 255 / mse);
    printf("  gray PSNR=%.2f dB\n", p);
    CHECK(p > 30.0, "gray PSNR > 30 dB (%.2f)", p);

    free(src); free(dst); free(bs);
    c2dv_encoder_free(enc); c2dv_decoder_free(dec);
}

static void test_gpu(void)
{
    printf("test: GPU backend\n");
    if (!c2dv_gpu_available()) {
        printf("  (no Vulkan device present — GPU path skipped, CPU fallback used)\n");
        return;
    }
    c2dv_gpu *g = c2dv_gpu_new();
    CHECK(g != NULL, "gpu context created");
    if (!g) return;

    /* Forward then inverse DWT on one tile should round-trip to the input. */
    const uint32_t nt = 4;
    float *a = malloc(nt * 16384 * sizeof(float));
    float *b = malloc(nt * 16384 * sizeof(float));
    for (uint32_t i = 0; i < nt * 16384; i++) a[i] = (float)((i * 2654435761u) % 251) - 125.0f;
    memcpy(b, a, nt * 16384 * sizeof(float));

    c2dv_gpu_dwt_forward(g, b, nt, C2DV_GPU_DWT_97);
    c2dv_gpu_dwt_inverse(g, b, nt, C2DV_GPU_DWT_97, 5);
    double maxerr = 0;
    for (uint32_t i = 0; i < nt * 16384; i++) {
        double e = fabs((double)a[i] - b[i]);
        if (e > maxerr) maxerr = e;
    }
    printf("  GPU DWT fwd+inv round-trip max error = %.4g\n", maxerr);
    CHECK(maxerr < 0.05, "GPU DWT round-trips (err %.4g)", maxerr);

    /* DCT round-trip. */
    memcpy(b, a, nt * 16384 * sizeof(float));
    c2dv_gpu_dct_forward(g, b, nt);
    c2dv_gpu_dct_inverse(g, b, nt);
    maxerr = 0;
    for (uint32_t i = 0; i < nt * 16384; i++) {
        double e = fabs((double)a[i] - b[i]);
        if (e > maxerr) maxerr = e;
    }
    printf("  GPU DCT fwd+inv round-trip max error = %.4g\n", maxerr);
    CHECK(maxerr < 0.05, "GPU DCT round-trips (err %.4g)", maxerr);

    free(a); free(b);
    c2dv_gpu_free(g);
}

/* CPU coefficient-layer codec hooks (c2dv built with C2DV_TEST_HOOKS). */
size_t c2dv_test_cpu_encode_layer(const int32_t *coef, uint32_t n,
                                  uint8_t *out, size_t out_cap);
void   c2dv_test_cpu_decode_layer(const uint8_t *in, size_t len, int32_t *coef,
                                  uint32_t n);
void   c2dv_test_gpn_dct_fwd_tile(float *plane, int N);
void   c2dv_test_gpn_dct_inv_tile(float *plane, int N);
int    c2dv_test_gpn_dct_blas(float *tiles, int n_tiles, int N, int inverse);

/* The batched Accelerate/BLAS matmul-DCT (AMX/SME) must match the scalar
 * per-block transform within float tolerance, for fwd and inv, all block sizes. */
static void test_gpn_dct_blas(void)
{
    printf("test: matmul-DCT batched Accelerate/BLAS (AMX/SME) vs scalar\n");
    const int side = 128, pix = side * side, NT = 3;
    float *orig = malloc((size_t)NT * pix * sizeof(float));
    float *sca  = malloc((size_t)NT * pix * sizeof(float));
    float *bla  = malloc((size_t)NT * pix * sizeof(float));
    for (int i = 0; i < NT * pix; i++) {
        uint32_t r = (uint32_t)i * 2654435761u;
        orig[i] = ((int)(r >> 9) - (1 << 22)) / (float)(1 << 19);
    }
    int sizes[3] = { 8, 16, 32 };
    for (int s = 0; s < 3; s++) {
        int N = sizes[s];
        /* forward: scalar per-tile vs batched BLAS over all tiles */
        memcpy(sca, orig, (size_t)NT*pix*sizeof(float));
        for (int t = 0; t < NT; t++) c2dv_test_gpn_dct_fwd_tile(sca + t*pix, N);
        memcpy(bla, orig, (size_t)NT*pix*sizeof(float));
        int have = c2dv_test_gpn_dct_blas(bla, NT, N, 0);
        if (!have) { printf("  (Accelerate not built — BLAS path skipped)\n"); break; }
        float fe = 0; for (int i = 0; i < NT*pix; i++) fe = fmaxf(fe, fabsf(sca[i]-bla[i]));
        CHECK(fe < 1e-2f, "N=%d forward BLAS-vs-scalar max err %.2e", N, fe);
        /* inverse */
        for (int t = 0; t < NT; t++) c2dv_test_gpn_dct_inv_tile(sca + t*pix, N);
        c2dv_test_gpn_dct_blas(bla, NT, N, 1);
        float ie = 0; for (int i = 0; i < NT*pix; i++) ie = fmaxf(ie, fabsf(sca[i]-bla[i]));
        CHECK(ie < 1e-2f, "N=%d inverse BLAS-vs-scalar max err %.2e", N, ie);
    }
    free(orig); free(sca); free(bla);
}

/* GPU-native matmul-DCT must self-invert (forward then inverse == identity)
 * within float tolerance, for every supported block size. */
/* End-to-end GPU-native profile round-trip for each block size: IDR + a moving
 * sequence must decode to reasonable PSNR, and the reference codec must be
 * unaffected (checked by the other tests). */
static void test_gpu_native_profile(void)
{
    printf("test: GPU-native profile round-trip (8/16/32)\n");
    uint32_t w = 256, h = 256;
    uint8_t *src = malloc((size_t)w * h * 4);
    uint8_t *dst = malloc((size_t)w * h * 4);
    int blogs[3] = { 3, 4, 5 };
    for (int s = 0; s < 3; s++) {
        c2dv_encoder_config ec = {
            .width = w, .height = h, .input_fmt = C2DV_FMT_RGBA8,
            .profile = C2DV_PROFILE_GPU_NATIVE, .flags = C2DV_FLAG_COLOR_YCOCG,
            .quality = 75.0f, .framerate_num = 60, .framerate_den = 1,
            .bit_depth = 8, .dct_block_log2 = (uint8_t)blogs[s],
            .entropy_backend = C2DV_ENTROPY_RANS,
        };
        c2dv_encoder *enc = c2dv_encoder_new(&ec);
        c2dv_decoder_config dc = { .output_fmt = C2DV_FMT_RGBA8, .bit_depth = 8 };
        c2dv_decoder *dec = c2dv_decoder_new(&dc);
        size_t cap = c2dv_encoder_max_size(enc);
        uint8_t *bs = malloc(cap);

        double worst = 99.0; size_t idr_bytes = 0;
        for (int f = 0; f < 4; f++) {
            gen_frame(src, w, h, f);
            size_t n = c2dv_encoder_encode(enc, src, NULL, bs, cap);
            CHECK(n > 0, "N=%d encode frame %d", 1 << blogs[s], f);
            if (f == 0) idr_bytes = n;
            c2dv_decoder_decode(dec, bs, n, dst);
            double p = psnr_rgba(src, dst, w, h);
            if (p < worst) worst = p;
        }
        printf("  N=%d: worst PSNR=%.2f dB, IDR=%zu bytes (%.2f bpp)\n",
               1 << blogs[s], worst, idr_bytes, (double)idr_bytes * 8 / (w * h));
        CHECK(worst > 28.0, "N=%d GPU-native PSNR > 28 dB (got %.2f)",
              1 << blogs[s], worst);
        free(bs); c2dv_encoder_free(enc); c2dv_decoder_free(dec);
    }
    free(src); free(dst);
}

/* Each parallel entropy backend (bypass, Rice) must round-trip end-to-end and
 * stay within the RD budget; reports bytes so we can compare RD vs rANS. */
static void test_entropy_backends(void)
{
    printf("test: GPU-native entropy backends (rANS / bypass / Rice)\n");
    uint32_t w = 256, h = 256;
    uint8_t *src = malloc((size_t)w * h * 4);
    uint8_t *dst = malloc((size_t)w * h * 4);
    const char *names[3] = { "rANS", "bypass", "Rice" };
    int backends[3] = { C2DV_ENTROPY_RANS, C2DV_ENTROPY_BYPASS, C2DV_ENTROPY_RICE };
    for (int b = 0; b < 3; b++) {
        c2dv_encoder_config ec = {
            .width = w, .height = h, .input_fmt = C2DV_FMT_RGBA8,
            .profile = C2DV_PROFILE_GPU_NATIVE, .flags = C2DV_FLAG_COLOR_YCOCG,
            .quality = 75.0f, .framerate_num = 60, .framerate_den = 1,
            .bit_depth = 8, .dct_block_log2 = 4,
            .entropy_backend = (uint8_t)backends[b],
        };
        c2dv_encoder *enc = c2dv_encoder_new(&ec);
        c2dv_decoder_config dc = { .output_fmt = C2DV_FMT_RGBA8, .bit_depth = 8 };
        c2dv_decoder *dec = c2dv_decoder_new(&dc);
        size_t cap = c2dv_encoder_max_size(enc);
        uint8_t *bs = malloc(cap);
        double worst = 99.0; size_t idr_bytes = 0;
        for (int f = 0; f < 3; f++) {
            gen_frame(src, w, h, f);
            size_t n = c2dv_encoder_encode(enc, src, NULL, bs, cap);
            CHECK(n > 0, "%s encode frame %d", names[b], f);
            if (f == 0) idr_bytes = n;
            c2dv_decoder_decode(dec, bs, n, dst);
            double p = psnr_rgba(src, dst, w, h);
            if (p < worst) worst = p;
        }
        printf("  %-6s: worst PSNR=%.2f dB, IDR=%zu bytes (%.2f bpp)\n",
               names[b], worst, idr_bytes, (double)idr_bytes * 8 / (w * h));
        CHECK(worst > 28.0, "%s round-trips > 28 dB (got %.2f)", names[b], worst);
        free(bs); c2dv_encoder_free(enc); c2dv_decoder_free(dec);
    }
    free(src); free(dst);
}

static void test_gpn_dct_roundtrip(void)
{
    printf("test: GPU-native matmul-DCT self-inverts (8/16/32)\n");
    const int side = 128;
    float *orig = malloc(side * side * sizeof(float));
    float *work = malloc(side * side * sizeof(float));
    for (int i = 0; i < side * side; i++) {
        uint32_t r = (uint32_t)i * 2654435761u;
        orig[i] = ((int)(r >> 9) - (1 << 22)) / (float)(1 << 19); /* ~[-8,8] */
    }
    int sizes[3] = { 8, 16, 32 };
    for (int s = 0; s < 3; s++) {
        memcpy(work, orig, side * side * sizeof(float));
        c2dv_test_gpn_dct_fwd_tile(work, sizes[s]);
        c2dv_test_gpn_dct_inv_tile(work, sizes[s]);
        float maxerr = 0.0f;
        for (int i = 0; i < side * side; i++) {
            float e = fabsf(work[i] - orig[i]);
            if (e > maxerr) maxerr = e;
        }
        CHECK(maxerr < 1e-3f, "N=%d round-trip max err %.2e < 1e-3", sizes[s], maxerr);
    }
    free(orig); free(work);
}

/* Lockstep: the Metal matmul-DCT must match the CPU matmul-DCT within float
 * tolerance, for every block size and both directions. */
static void test_gpn_dct_metal_vs_cpu(void)
{
    printf("test: GPU-native matmul-DCT Metal vs CPU (8/16/32)\n");
    if (!c2dv_metal_available()) {
        printf("  (no Metal device — Metal matmul-DCT skipped)\n");
        return;
    }
    c2dv_metal *m = c2dv_metal_new();
    CHECK(m != NULL, "metal context for matmul-DCT");
    if (!m) return;
    const int side = 128, pix = side * side;
    float *orig = malloc(pix * sizeof(float));
    float *cpu  = malloc(pix * sizeof(float));
    float *gpu  = malloc(pix * sizeof(float));
    for (int i = 0; i < pix; i++) {
        uint32_t r = (uint32_t)i * 2654435761u;
        orig[i] = ((int)(r >> 9) - (1 << 22)) / (float)(1 << 19);
    }
    int sizes[3] = { 8, 16, 32 };
    for (int s = 0; s < 3; s++) {
        int N = sizes[s];
        /* forward */
        memcpy(cpu, orig, pix * sizeof(float));
        c2dv_test_gpn_dct_fwd_tile(cpu, N);
        memcpy(gpu, orig, pix * sizeof(float));
        c2dv_metal_gpn_dct_forward(m, gpu, 1, (uint32_t)N);
        float fe = 0; for (int i = 0; i < pix; i++) fe = fmaxf(fe, fabsf(cpu[i]-gpu[i]));
        CHECK(fe < 1e-3f, "N=%d forward Metal-vs-CPU max err %.2e", N, fe);
        /* inverse (of the forward coefficients) */
        c2dv_test_gpn_dct_inv_tile(cpu, N);
        c2dv_metal_gpn_dct_inverse(m, gpu, 1, (uint32_t)N);
        float ie = 0; for (int i = 0; i < pix; i++) ie = fmaxf(ie, fabsf(cpu[i]-gpu[i]));
        CHECK(ie < 1e-3f, "N=%d inverse Metal-vs-CPU max err %.2e", N, ie);
    }
    free(orig); free(cpu); free(gpu);
    c2dv_metal_free(m);
}

static void test_gpu_rans(void)
{
    printf("test: GPU rANS entropy (encode + decode, vs CPU)\n");
    if (!c2dv_metal_available()) {
        printf("  (no Metal device — GPU rANS skipped)\n");
        return;
    }
    c2dv_metal *m = c2dv_metal_new();
    CHECK(m != NULL, "metal context for rANS");
    if (!m) return;

    uint32_t per = 4096;
    int32_t *coef = malloc(per * sizeof(int32_t));
    for (uint32_t i = 0; i < per; i++) {
        uint32_t r = i * 2654435761u;
        int v = (r % 5 == 0) ? 0 : (int)(r % 40) - 20;
        if (r % 97 == 0) v = (int)(r % 2000) - 1000; /* force escapes */
        coef[i] = v;
    }
    size_t cap = per * 8 + 4096;
    uint8_t *cpu_bytes = malloc(cap), *gpu_bytes = malloc(cap);
    size_t cpu_len = c2dv_test_cpu_encode_layer(coef, per, cpu_bytes, cap);
    uint32_t idesc[2] = { 0, per }, boff, blen;
    size_t gpu_len = c2dv_metal_rans_encode(m, coef, per, idesc, 1, gpu_bytes,
                                            cap, &boff, &blen);
    CHECK(gpu_len > 0, "GPU rANS encode produced bytes");
    CHECK(cpu_len == gpu_len && memcmp(cpu_bytes, gpu_bytes, cpu_len) == 0,
          "GPU rANS stream byte-identical to CPU (%zu vs %zu)", gpu_len, cpu_len);

    /* CPU decodes GPU's stream. */
    int32_t *d1 = malloc(per * sizeof(int32_t));
    c2dv_test_cpu_decode_layer(gpu_bytes, gpu_len, d1, per);
    size_t mm1 = 0; for (uint32_t i = 0; i < per; i++) if (d1[i] != coef[i]) mm1++;
    CHECK(mm1 == 0, "CPU decodes GPU-encoded stream (%zu mismatches)", mm1);

    /* GPU decodes CPU's stream. */
    uint32_t ddesc[2] = { 0, per }, coff[1] = { 0 };
    int32_t *d2 = malloc(per * sizeof(int32_t));
    c2dv_metal_rans_decode(m, cpu_bytes, cpu_len, ddesc, coff, 1, d2, per);
    size_t mm2 = 0; for (uint32_t i = 0; i < per; i++) if (d2[i] != coef[i]) mm2++;
    CHECK(mm2 == 0, "GPU decodes CPU-encoded stream (%zu mismatches)", mm2);
    printf("  GPU rANS bit-exact with CPU both directions (%zu bytes)\n", gpu_len);

    free(coef); free(cpu_bytes); free(gpu_bytes); free(d1); free(d2);
    c2dv_metal_free(m);
}

static void test_metal(void)
{
    printf("test: Metal decode backend\n");
    if (!c2dv_metal_available()) {
        printf("  (no Metal device — skipped, CPU fallback used)\n");
        return;
    }
    c2dv_metal *m = c2dv_metal_new();
    CHECK(m != NULL, "metal context created (runtime shader compile)");
    if (!m) return;

    /* Dequant parity vs CPU reference (DCT block layout). */
    const uint32_t nt = 2;
    size_t n = (size_t)nt * 16384;
    int32_t *coef = malloc(n * sizeof(int32_t));
    float *gpu = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) coef[i] = (int)((i * 2654435761u) % 17) - 8;
    c2dv_metal_dequantize(m, coef, gpu, nt, 1, 4.0f);
    double maxerr = 0;
    for (size_t i = 0; i < n; i++) {
        int p = (int)(i % 16384), x = p % 128, y = p / 128;
        int inblk = (x % 8) + (y % 8) * 8;
        float step = (inblk == 0) ? 2.0f : 4.0f;
        int q = coef[i];
        float ref = q == 0 ? 0.0f : (q < 0 ? -1.0f : 1.0f) * ((float)abs(q) + 0.375f) * step;
        double e = fabs(gpu[i] - ref);
        if (e > maxerr) maxerr = e;
    }
    printf("  Metal dequant vs CPU max error = %.4g\n", maxerr);
    CHECK(maxerr < 1e-3, "Metal dequant matches CPU (err %.4g)", maxerr);

    free(coef); free(gpu);
    c2dv_metal_free(m);
}

int main(void)
{
    printf("=== c2dv test suite ===\n");
    printf("active accel: Vulkan=%d Metal=%d  (decode transforms run on GPU when present)\n",
           c2dv_gpu_available(), c2dv_metal_available());
    test_intra_roundtrip();
    test_temporal_static();
    test_temporal_motion();
    test_lod_decode();
    test_rate_control();
    test_packetize();
    test_profiles();
    test_gray();
    test_gpu();
    test_metal();
    test_gpu_rans();
    test_gpn_dct_roundtrip();
    test_gpn_dct_blas();
    test_gpn_dct_metal_vs_cpu();
    test_gpu_native_profile();
    test_entropy_backends();
    printf("=== %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
