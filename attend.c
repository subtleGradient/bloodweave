// Accelerated multi-head GQA + Weave cross-segment attention using BLAS (Accelerate / OpenBLAS) + GCD on macOS.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#else
#if __has_include(<openblas/cblas.h>)
#include <openblas/cblas.h>
#else
#include <cblas.h>
#endif
#endif

static float g_inv_freq[64];
static int g_freq_init = 0;

static float *g_qh = NULL;     // 32 * t * 128 (raw q, head-major)
static float *g_qrh = NULL;    // 32 * t * 128 (rope q, head-major)
static float *g_kh = NULL;     // 8 * t * 128  (raw k, head-major)
static float *g_krh = NULL;    // 8 * t * 128  (rope k, head-major)
static float *g_vh = NULL;     // 8 * t * 128  (v, head-major)
static float *g_oh = NULL;     // 32 * t * 128 (out, head-major)
static float *g_scores = NULL; // 32 * t * t
static size_t g_cap_t = 0;

static int ensure_workspace(size_t t) {
    if (t <= g_cap_t) return 0;
    size_t cap = t < 64 ? 64 : t;
    float *qh = (float *)realloc(g_qh, 32 * cap * 128 * sizeof(float));
    float *qrh = (float *)realloc(g_qrh, 32 * cap * 128 * sizeof(float));
    float *kh = (float *)realloc(g_kh, 8 * cap * 128 * sizeof(float));
    float *krh = (float *)realloc(g_krh, 8 * cap * 128 * sizeof(float));
    float *vh = (float *)realloc(g_vh, 8 * cap * 128 * sizeof(float));
    float *oh = (float *)realloc(g_oh, 32 * cap * 128 * sizeof(float));
    float *sc = (float *)realloc(g_scores, 32 * cap * cap * sizeof(float));
    if (!qh || !qrh || !kh || !krh || !vh || !oh || !sc) return -1;
    g_qh = qh; g_qrh = qrh; g_kh = kh; g_krh = krh; g_vh = vh; g_oh = oh; g_scores = sc;
    g_cap_t = cap;
    return 0;
}

typedef struct {
    size_t t;
    size_t n;
    int cross;
    const uint64_t *segments;
    const uint64_t *counts;
    const float *loglen_by_seg;
    const float *evo;
    size_t evo_len;
    const float *recycle;
    size_t recycle_len;
    const float *gate;
    const float *null_key;
    const float *ss;
    const float *len_bias;
    const float *cnt;
    const float *nb;
} attend_ctx_t;

static void attend_head(void *raw, size_t h) {
    const attend_ctx_t *ctx = (const attend_ctx_t *)raw;
    const size_t t = ctx->t;
    const size_t n = ctx->n;
    const size_t kh = h / 4;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    const float *QR = g_qrh + h * t * 128;
    const float *KR = g_krh + kh * t * 128;
    const float *V = g_vh + kh * t * 128;
    float *S = g_scores + h * t * t;
    float *O = g_oh + h * t * 128;

    // 1. Own-segment causal Q_rot * K_rot^T
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                (int)t, (int)t, 128, scale, QR, 128, KR, 128, 0.0f, S, (int)t);

    for (size_t i = 0; i < t; ++i) {
        float *row = S + i * t;
        uint64_t si = ctx->segments[i];
        float mx = -INFINITY;
        for (size_t j = 0; j <= i; ++j) {
            uint64_t sj = ctx->segments[j];
            if (sj == 0 || sj == si) {
                if (row[j] > mx) mx = row[j];
            }
        }
        float sum = 0.0f;
        for (size_t j = 0; j <= i; ++j) {
            uint64_t sj = ctx->segments[j];
            if (sj == 0 || sj == si) {
                float p = expf(row[j] - mx);
                row[j] = p;
                sum += p;
            } else {
                row[j] = 0.0f;
            }
        }
        for (size_t j = i + 1; j < t; ++j) row[j] = 0.0f;
        float inv = 1.0f / sum;
        for (size_t j = 0; j <= i; ++j) row[j] *= inv;
    }

    // 2. O = P_own * V
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)t, 128, (int)t, 1.0f, S, (int)t, V, 128, 0.0f, O, 128);

    // 3. Cross-segment attention (raw Q * raw K^T + analytic sink + evo/recycle bias)
    if (ctx->cross && n > 0) {
        const float *Q = g_qh + h * t * 128;
        const float *K = g_kh + kh * t * 128;
        const float *nk = ctx->null_key + h * 128;
        const float ss_h = ctx->ss[h];
        const float len_h = ctx->len_bias[h];
        const float cnt_h = ctx->cnt[h];
        const float nb_h = ctx->nb[h];
        const float gate_h = tanhf(ctx->gate[h]);
        const int has_evo = ctx->evo_len > 0;
        const int has_rec = ctx->recycle_len > 0;
        const uint64_t c0 = ctx->counts[0];

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)t, (int)t, 128, scale, Q, 128, K, 128, 0.0f, S, (int)t);

        for (size_t i = 0; i < t; ++i) {
            float *row = S + i * t;
            uint64_t si = ctx->segments[i];
            if (si == 0) {
                memset(row, 0, t * sizeof(float));
                continue;
            }
            uint64_t foreign = t - c0 - ctx->counts[si];
            if (foreign == 0) {
                memset(row, 0, t * sizeof(float));
                continue;
            }
            float logt = logf((float)foreign);
            float mult = expf(1.5f * tanhf(ss_h * logt / 1.5f));
            const float *qi = Q + i * 128;
            float sink = 0.0f;
            for (size_t d = 0; d < 128; ++d) sink += qi[d] * nk[d];
            sink = sink * scale * mult + cnt_h * logt - nb_h;

            float maxc = sink;
            size_t seg_row_off = (size_t)(si - 1) * n;
            for (size_t j = 0; j < t; ++j) {
                uint64_t sj = ctx->segments[j];
                if (sj > 0 && sj != si) {
                    float sc = row[j] * mult - len_h * ctx->loglen_by_seg[sj];
                    size_t ix = seg_row_off + (size_t)(sj - 1);
                    if (has_evo) sc += ctx->evo[ix];
                    if (has_rec) sc += ctx->recycle[ix];
                    row[j] = sc;
                    if (sc > maxc) maxc = sc;
                }
            }
            float denom = expf(sink - maxc);
            for (size_t j = 0; j < t; ++j) {
                uint64_t sj = ctx->segments[j];
                if (sj > 0 && sj != si) {
                    float e = expf(row[j] - maxc);
                    row[j] = e;
                    denom += e;
                } else {
                    row[j] = 0.0f;
                }
            }
            float g = gate_h / denom;
            for (size_t j = 0; j < t; ++j) row[j] *= g;
        }

        // O += P_cross * V
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)t, 128, (int)t, 1.0f, S, (int)t, V, 128, 1.0f, O, 128);
    }
}

int bw_attend(
    const float *q, size_t nq,
    const float *k, size_t nk,
    const float *v, size_t nv,
    const uint64_t *segments, size_t nseg,
    const uint64_t *positions, size_t npos,
    const float *evo, size_t nevo,
    const float *recycle, size_t nrec,
    const float *gate, size_t ngate,
    const float *null_key, size_t nnull,
    const float *ss, size_t nss,
    const float *len_bias, size_t nlen,
    const float *cnt, size_t ncnt,
    const float *nb, size_t nnb,
    float *out, size_t nout,
    uint64_t t_u64, uint64_t n_u64, int32_t cross
) {
    size_t t = (size_t)t_u64;
    size_t n = (size_t)n_u64;
    if (t == 0 || t > 2048 || nseg != t || npos != t ||
        nq != t * 4096 || nk != t * 1024 || nv != t * 1024 || nout != t * 4096) {
        return 1;
    }
    if ((nevo != 0 && nevo != n * n) || (nrec != 0 && nrec != n * n)) return 1;
    if (cross && (ngate != 32 || nnull != 4096 || nss != 32 || nlen != 32 || ncnt != 32 || nnb != 32)) {
        return 1;
    }

    if (!g_freq_init) {
        for (int d = 0; d < 64; ++d) {
            g_inv_freq[d] = powf(1000000.0f, -((float)d) / 64.0f);
        }
        g_freq_init = 1;
    }
    if (ensure_workspace(t) != 0) return 3;

    uint64_t *counts = (uint64_t *)calloc(n + 1, sizeof(uint64_t));
    float *loglen_by_seg = (float *)calloc(n + 1, sizeof(float));
    if (!counts || !loglen_by_seg) {
        free(counts); free(loglen_by_seg);
        return 3;
    }
    for (size_t i = 0; i < t; ++i) {
        if (segments[i] > n) { free(counts); free(loglen_by_seg); return 1; }
        counts[segments[i]] += 1;
    }
    for (size_t s = 1; s <= n; ++s) {
        if (counts[s] > 0) loglen_by_seg[s] = logf((float)counts[s] / 64.0f);
    }

    // Repack q/k/v into head-major layout and apply split-half RoPE
    for (size_t i = 0; i < t; ++i) {
        float pos = (float)positions[i];
        float sn[64], cs[64];
        for (int d = 0; d < 64; ++d) {
            float angle = pos * g_inv_freq[d];
            sn[d] = sinf(angle);
            cs[d] = cosf(angle);
        }
        for (size_t h = 0; h < 32; ++h) {
            const float *qs = q + i * 4096 + h * 128;
            float *qd = g_qh + (h * t + i) * 128;
            float *qrd = g_qrh + (h * t + i) * 128;
            memcpy(qd, qs, 128 * sizeof(float));
            for (int d = 0; d < 64; ++d) {
                float a = qs[d], b = qs[d + 64];
                qrd[d] = a * cs[d] - b * sn[d];
                qrd[d + 64] = b * cs[d] + a * sn[d];
            }
        }
        for (size_t h = 0; h < 8; ++h) {
            const float *ks = k + i * 1024 + h * 128;
            const float *vs = v + i * 1024 + h * 128;
            float *kd = g_kh + (h * t + i) * 128;
            float *krd = g_krh + (h * t + i) * 128;
            float *vd = g_vh + (h * t + i) * 128;
            memcpy(kd, ks, 128 * sizeof(float));
            memcpy(vd, vs, 128 * sizeof(float));
            for (int d = 0; d < 64; ++d) {
                float a = ks[d], b = ks[d + 64];
                krd[d] = a * cs[d] - b * sn[d];
                krd[d + 64] = b * cs[d] + a * sn[d];
            }
        }
    }

    attend_ctx_t ctx = {
        .t = t, .n = n, .cross = cross,
        .segments = segments, .counts = counts, .loglen_by_seg = loglen_by_seg,
        .evo = evo, .evo_len = nevo, .recycle = recycle, .recycle_len = nrec,
        .gate = gate, .null_key = null_key, .ss = ss,
        .len_bias = len_bias, .cnt = cnt, .nb = nb,
    };

#ifdef __APPLE__
    dispatch_apply_f(32, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, attend_head);
#else
    for (size_t h = 0; h < 32; ++h) attend_head(&ctx, h);
#endif

    // Repack output from head-major [32][t][128] back to [t][4096]
    for (size_t i = 0; i < t; ++i) {
        for (size_t h = 0; h < 32; ++h) {
            memcpy(out + i * 4096 + h * 128, g_oh + (h * t + i) * 128, 128 * sizeof(float));
        }
    }

    free(counts);
    free(loglen_by_seg);

    return 0;
}
