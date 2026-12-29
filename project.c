// Blood passes bounded slices. This bridge is the only backbone GEMM ABI.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
int bw_apple(int, const unsigned char *, const float *, float *, unsigned long, unsigned long, unsigned long);

typedef struct {
    const uint16_t *src;
    uint32_t *dst;
    size_t count;
    size_t chunk;
} bf16_ctx_t;

static void bf16_worker(void *raw, size_t c) {
    const bf16_ctx_t *ctx = (const bf16_ctx_t *)raw;
    size_t s = c * ctx->chunk;
    size_t e = s + ctx->chunk;
    if (e > ctx->count) e = ctx->count;
    const uint16_t *src = ctx->src;
    uint32_t *dst = ctx->dst;
    size_t i = s;
#if defined(__aarch64__)
    for (; i + 8 <= e; i += 8) {
        uint16x8_t v = vld1q_u16(src + i);
        vst1q_u32(dst + i, vshll_n_u16(vget_low_u16(v), 16));
        vst1q_u32(dst + i + 4, vshll_n_u16(vget_high_u16(v), 16));
    }
#endif
    for (; i < e; ++i) {
        dst[i] = ((uint32_t)src[i]) << 16;
    }
}
#else
int bw_cuda(const unsigned char *, const float *, float *, unsigned long, unsigned long, unsigned long);
#if __has_include(<openblas/cblas.h>)
#include <openblas/cblas.h>
#else
#include <cblas.h>
#endif
#endif

static float *g_wbuf = NULL;
static size_t g_wcap = 0;

int bw_project(int device, const unsigned char *bf, size_t bytes,
               const float *x, size_t nx, float *y, size_t ny,
               uint64_t rows, uint64_t k, uint64_t n) {
    if (!rows || !k || !n || rows > 2048 || k > 12288 || n > 12288 ||
        bytes != k*n*2 || nx != rows*k || ny != rows*n) return 1;
#ifdef __APPLE__
    if (device == 2 || device == 3) return bw_apple(device, bf, x, y, rows, k, n);
#else
    if (device == 1) return bw_cuda(bf, x, y, rows, k, n);
#endif
    if (device != 0) return 2;
    size_t count = (size_t)k * (size_t)n;
    if (count > g_wcap) {
        float *nb = (float *)realloc(g_wbuf, count * sizeof(float));
        if (!nb) return 3;
        g_wbuf = nb;
        g_wcap = count;
    }
#ifdef __APPLE__
    if (count >= 65536) {
        const size_t chunks = 8;
        bf16_ctx_t ctx = { (const uint16_t *)bf, (uint32_t *)g_wbuf, count, (count + chunks - 1) / chunks };
        dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, bf16_worker);
    } else {
        bf16_ctx_t ctx = { (const uint16_t *)bf, (uint32_t *)g_wbuf, count, count };
        bf16_worker(&ctx, 0);
    }
#else
    const uint16_t *src = (const uint16_t *)bf;
    uint32_t *dst = (uint32_t *)g_wbuf;
    for (size_t i = 0; i < count; ++i) dst[i] = ((uint32_t)src[i]) << 16;
#endif
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, n, k,
                1.0f, x, k, g_wbuf, k, 0.0f, y, n);
    return 0;
}
