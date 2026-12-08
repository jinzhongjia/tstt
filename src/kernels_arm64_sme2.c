/* ARMv9/Apple M4+ SME2 int8 outer-product GEMM (compiled once with -march=armv8.2-a+dotprod+fp16+sme2; NEVER
 * -march=armv9-a, which enables non-streaming SVE that Apple Silicon does not implement).
 *
 * Layout: X and W are packed on the fly (using ZA horizontal-load / vertical-store) into 16-row strips of [K/4][16][4]
 * bytes, then multiplied by 4-tile 32x32 smopa (or 16x64 when M <= 16) with the exact same fp32 FMA epilogue as
 * kernels_arm64_sdot.c, keeping results bit-identical to sdot. */
#include <stdlib.h>
#include "internal.h"

#if defined(__ARM_FEATURE_SME2) && !defined(TSTT_SCALAR)
#include <arm_sme.h>

extern void tstt_gemm_q8_sdot(const mat_t *W, const float *bias, const int8_t *X, const float *xs, int M, float *Y,
                              int n0, int n1);

__arm_locally_streaming int tstt_sme2_svlb(void) { return (int)svcntb(); }

/* Transpose 1..16 rows x K bytes (K % 16 == 0) from row-major src[rows][K] into dst[K/4][16][4] via ZA0. */
static inline void pack_rows_za(const int8_t *src, int rows, int K, int8_t *dst) __arm_streaming __arm_inout("za") {
    const int K4 = K >> 2;
    const svbool_t pg32 = svptrue_b32();
    int k4 = 0;
    for (; k4 + 16 <= K4; k4 += 16) {
        if (rows < 16) svzero_za();
        for (int r = 0; r < rows; r++)
            svld1_hor_za32(0, (uint32_t)r, pg32, src + (size_t)r * K + (size_t)k4 * 4);
        for (int c = 0; c < 16; c++)
            svst1_ver_za32(0, (uint32_t)c, pg32, dst + (size_t)(k4 + c) * 64);
    }
    if (k4 < K4) {
        const int rem = K4 - k4;
        const svbool_t p = svwhilelt_b32(0, rem);
        if (rows < 16) svzero_za();
        for (int r = 0; r < rows; r++)
            svld1_hor_za32(0, (uint32_t)r, p, src + (size_t)r * K + (size_t)k4 * 4);
        for (int c = 0; c < rem; c++)
            svst1_ver_za32(0, (uint32_t)c, pg32, dst + (size_t)(k4 + c) * 64);
    }
}

__arm_locally_streaming __arm_new("za") void tstt_pack_q8_sme2(const int8_t *X, int M, int K, int8_t *xp) {
    for (int r = 0; r < M; r += 16) {
        const int rows = M - r < 16 ? M - r : 16;
        pack_rows_za(X + (size_t)r * K, rows, K, xp + (size_t)r * K);
    }
}

#define EPILOGUE_TILE_ROW(TILE, r_, pc, wsv, bv, xsi, Y_) do {                                                         \
    const svint32_t acc_ = svread_hor_za32_s32_m(svundef_s32(), (pc), (TILE), (uint32_t)(r_));                         \
    const svfloat32_t y_ = svmla_f32_x((pc), (bv), svmul_f32_x((pc), svcvt_f32_s32_x((pc), acc_), (wsv)), (xsi));      \
    svst1_f32((pc), (Y_), y_);                                                                                         \
} while (0)

#define EPILOGUE_1(TILE, rm, pc, wsv, bv, xs_, Y_, N_) do {                                                            \
    for (int i_ = 0; i_ < (rm); i_++) {                                                                                \
        const svfloat32_t xsi_ = svdup_f32((xs_)[i_]);                                                                 \
        EPILOGUE_TILE_ROW(TILE, i_, pc, wsv, bv, xsi_, (Y_) + (size_t)i_ * (N_));                                      \
    }                                                                                                                  \
} while (0)

#define EPILOGUE_2(T0, T1, rm, pc0, pc1, wsv0, wsv1, bv0, bv1, xs_, Y_, N_) do {                                       \
    for (int i_ = 0; i_ < (rm); i_++) {                                                                                \
        const svfloat32_t xsi_ = svdup_f32((xs_)[i_]);                                                                 \
        float *yp_ = (Y_) + (size_t)i_ * (N_);                                                                         \
        EPILOGUE_TILE_ROW(T0, i_, pc0, wsv0, bv0, xsi_, yp_);                                                          \
        EPILOGUE_TILE_ROW(T1, i_, pc1, wsv1, bv1, xsi_, yp_ + 16);                                                     \
    }                                                                                                                  \
} while (0)

#define EPILOGUE_3(rm, pc0, pc1, pc2, wsv0, wsv1, wsv2, bv0, bv1, bv2, xs_, Y_, N_) do {                               \
    for (int i_ = 0; i_ < (rm); i_++) {                                                                                \
        const svfloat32_t xsi_ = svdup_f32((xs_)[i_]);                                                                 \
        float *yp_ = (Y_) + (size_t)i_ * (N_);                                                                         \
        EPILOGUE_TILE_ROW(0, i_, pc0, wsv0, bv0, xsi_, yp_);                                                           \
        EPILOGUE_TILE_ROW(1, i_, pc1, wsv1, bv1, xsi_, yp_ + 16);                                                      \
        EPILOGUE_TILE_ROW(2, i_, pc2, wsv2, bv2, xsi_, yp_ + 32);                                                      \
    }                                                                                                                  \
} while (0)

#define EPILOGUE_4(rm, pc0, pc1, pc2, pc3, wsv0, wsv1, wsv2, wsv3, bv0, bv1, bv2, bv3, xs_, Y_, N_) do {               \
    for (int i_ = 0; i_ < (rm); i_++) {                                                                                \
        const svfloat32_t xsi_ = svdup_f32((xs_)[i_]);                                                                 \
        float *yp_ = (Y_) + (size_t)i_ * (N_);                                                                         \
        EPILOGUE_TILE_ROW(0, i_, pc0, wsv0, bv0, xsi_, yp_);                                                           \
        EPILOGUE_TILE_ROW(1, i_, pc1, wsv1, bv1, xsi_, yp_ + 16);                                                      \
        EPILOGUE_TILE_ROW(2, i_, pc2, wsv2, bv2, xsi_, yp_ + 32);                                                      \
        EPILOGUE_TILE_ROW(3, i_, pc3, wsv3, bv3, xsi_, yp_ + 48);                                                      \
    }                                                                                                                  \
} while (0)

__arm_locally_streaming __arm_new("za") static void gemm_q8p_sme2_core(
    const mat_t *W, const float *bias, const int8_t *Xp, const float *xs, int M, float *Y, int n0, int n1,
    int8_t *wp, int nb_max) {
    const int N = W->N, K = W->K, K4 = K >> 2;
    const float *ws = W->s;
    const svbool_t pg8 = svptrue_b8(), pg32 = svptrue_b32();

    for (int p0 = n0; p0 < n1; p0 += nb_max) {
        const int nb = n1 - p0 < nb_max ? n1 - p0 : nb_max;
        for (int c = 0; c < nb; c += 16) {
            const int cols = nb - c < 16 ? nb - c : 16;
            pack_rows_za(W->q + (size_t)(p0 + c) * K, cols, K, wp + (size_t)c * K);
        }

        /* Small-M fast path (8..16 rows): use 3 or 4 ZA tiles across up to 64 columns in one K pass. */
        if (M <= 16 && nb > 32) {
            const int8_t *wb0 = wp, *wb1 = wp + (size_t)16 * K, *wb2 = wp + (size_t)32 * K;
            const int cb2 = nb - 32 < 16 ? nb - 32 : 16;
            const svbool_t pc2 = cb2 == 16 ? pg32 : svwhilelt_b32(0, cb2);
            const svfloat32_t wsv0 = svld1_f32(pg32, ws + p0), wsv1 = svld1_f32(pg32, ws + p0 + 16),
                              wsv2 = svld1_f32(pc2, ws + p0 + 32);
            const svfloat32_t bv0 = bias ? svld1_f32(pg32, bias + p0) : svdup_f32(0.f);
            const svfloat32_t bv1 = bias ? svld1_f32(pg32, bias + p0 + 16) : svdup_f32(0.f);
            const svfloat32_t bv2 = bias ? svld1_f32(pc2, bias + p0 + 32) : svdup_f32(0.f);
            svzero_za();
            if (nb > 48) {
                const int8_t *wb3 = wp + (size_t)48 * K;
                const int cb3 = nb - 48;
                const svbool_t pc3 = cb3 == 16 ? pg32 : svwhilelt_b32(0, cb3);
                const svfloat32_t wsv3 = svld1_f32(pc3, ws + p0 + 48);
                const svfloat32_t bv3 = bias ? svld1_f32(pc3, bias + p0 + 48) : svdup_f32(0.f);
                for (int k4 = 0; k4 < K4; k4++) {
                    const svint8_t a0 = svld1_s8(pg8, Xp + (size_t)k4 * 64);
                    const svint8_t b0 = svld1_s8(pg8, wb0 + (size_t)k4 * 64);
                    const svint8_t b1 = svld1_s8(pg8, wb1 + (size_t)k4 * 64);
                    const svint8_t b2 = svld1_s8(pg8, wb2 + (size_t)k4 * 64);
                    const svint8_t b3 = svld1_s8(pg8, wb3 + (size_t)k4 * 64);
                    svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
                    svmopa_za32_s8_m(1, pg8, pg8, a0, b1);
                    svmopa_za32_s8_m(2, pg8, pg8, a0, b2);
                    svmopa_za32_s8_m(3, pg8, pg8, a0, b3);
                }
                EPILOGUE_4(M, pg32, pg32, pg32, pc3, wsv0, wsv1, wsv2, wsv3, bv0, bv1, bv2, bv3, xs, Y + p0, N);
            } else {
                for (int k4 = 0; k4 < K4; k4++) {
                    const svint8_t a0 = svld1_s8(pg8, Xp + (size_t)k4 * 64);
                    const svint8_t b0 = svld1_s8(pg8, wb0 + (size_t)k4 * 64);
                    const svint8_t b1 = svld1_s8(pg8, wb1 + (size_t)k4 * 64);
                    const svint8_t b2 = svld1_s8(pg8, wb2 + (size_t)k4 * 64);
                    svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
                    svmopa_za32_s8_m(1, pg8, pg8, a0, b1);
                    svmopa_za32_s8_m(2, pg8, pg8, a0, b2);
                }
                EPILOGUE_3(M, pg32, pg32, pc2, wsv0, wsv1, wsv2, bv0, bv1, bv2, xs, Y + p0, N);
            }
            continue;
        }

        /* General path: sweep 32x32 tiles inside the packed W panel (xa0/xa1 reused across c=0 and c=32). */
        for (int r = 0; r < M; r += 32) {
            const int rm = M - r < 32 ? M - r : 32;
            const int rm0 = rm < 16 ? rm : 16;
            const int rm1 = rm > 16 ? rm - 16 : 0;
            const int8_t *xa0 = Xp + (size_t)r * K;
            const int8_t *xa1 = rm1 > 0 ? Xp + (size_t)(r + 16) * K : NULL;
            for (int c = 0; c < nb; c += 32) {
                const int cb = nb - c < 32 ? nb - c : 32;
                const int cb0 = cb < 16 ? cb : 16;
                const int cb1 = cb > 16 ? cb - 16 : 0;
                const int8_t *wb0 = wp + (size_t)c * K;
                const int8_t *wb1 = cb1 > 0 ? wp + (size_t)(c + 16) * K : NULL;
                const svbool_t pc0 = cb0 == 16 ? pg32 : svwhilelt_b32(0, cb0);
                const svbool_t pc1 = cb1 == 16 ? pg32 : svwhilelt_b32(0, cb1);
                const svfloat32_t wsv0 = svld1_f32(pc0, ws + p0 + c);
                const svfloat32_t bv0 = bias ? svld1_f32(pc0, bias + p0 + c) : svdup_f32(0.f);
                const svfloat32_t wsv1 = cb1 > 0 ? svld1_f32(pc1, ws + p0 + c + 16) : svdup_f32(0.f);
                const svfloat32_t bv1 = (cb1 > 0 && bias) ? svld1_f32(pc1, bias + p0 + c + 16) : svdup_f32(0.f);
                float *y0 = Y + (size_t)r * N + p0 + c;
                svzero_za();
                if (rm1 > 0 && cb1 > 0) {
                    for (int k4 = 0; k4 < K4; k4++) {
                        const svint8_t a0 = svld1_s8(pg8, xa0 + (size_t)k4 * 64);
                        const svint8_t a1 = svld1_s8(pg8, xa1 + (size_t)k4 * 64);
                        const svint8_t b0 = svld1_s8(pg8, wb0 + (size_t)k4 * 64);
                        const svint8_t b1 = svld1_s8(pg8, wb1 + (size_t)k4 * 64);
                        svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
                        svmopa_za32_s8_m(1, pg8, pg8, a0, b1);
                        svmopa_za32_s8_m(2, pg8, pg8, a1, b0);
                        svmopa_za32_s8_m(3, pg8, pg8, a1, b1);
                    }
                    EPILOGUE_2(0, 1, 16, pc0, pc1, wsv0, wsv1, bv0, bv1, xs + r, y0, N);
                    EPILOGUE_2(2, 3, rm1, pc0, pc1, wsv0, wsv1, bv0, bv1, xs + r + 16, y0 + (size_t)16 * N, N);
                } else if (cb1 > 0) {
                    for (int k4 = 0; k4 < K4; k4++) {
                        const svint8_t a0 = svld1_s8(pg8, xa0 + (size_t)k4 * 64);
                        const svint8_t b0 = svld1_s8(pg8, wb0 + (size_t)k4 * 64);
                        const svint8_t b1 = svld1_s8(pg8, wb1 + (size_t)k4 * 64);
                        svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
                        svmopa_za32_s8_m(1, pg8, pg8, a0, b1);
                    }
                    EPILOGUE_2(0, 1, rm0, pc0, pc1, wsv0, wsv1, bv0, bv1, xs + r, y0, N);
                } else if (rm1 > 0) {
                    for (int k4 = 0; k4 < K4; k4++) {
                        const svint8_t a0 = svld1_s8(pg8, xa0 + (size_t)k4 * 64);
                        const svint8_t a1 = svld1_s8(pg8, xa1 + (size_t)k4 * 64);
                        const svint8_t b0 = svld1_s8(pg8, wb0 + (size_t)k4 * 64);
                        svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
                        svmopa_za32_s8_m(2, pg8, pg8, a1, b0);
                    }
                    EPILOGUE_1(0, 16, pc0, wsv0, bv0, xs + r, y0, N);
                    EPILOGUE_1(2, rm1, pc0, wsv0, bv0, xs + r + 16, y0 + (size_t)16 * N, N);
                } else {
                    for (int k4 = 0; k4 < K4; k4++) {
                        const svint8_t a0 = svld1_s8(pg8, xa0 + (size_t)k4 * 64);
                        const svint8_t b0 = svld1_s8(pg8, wb0 + (size_t)k4 * 64);
                        svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
                    }
                    EPILOGUE_1(0, rm0, pc0, wsv0, bv0, xs + r, y0, N);
                }
            }
        }
    }
}

void tstt_gemm_q8p_sme2(const mat_t *W, const float *bias, const int8_t *Xp, const float *xs, int M, float *Y, int n0,
                        int n1) {
    if (M <= 0 || n0 >= n1) return;
    const int K = W->K;
    int8_t wstack[131072] __attribute__((aligned(64))); /* 128 KiB: holds 64*K for K<=2048, or 32*K for K<=4096 */
    int nb_max = (size_t)64 * K <= sizeof(wstack) ? 64 : 32;
    int8_t *wp = (size_t)nb_max * K <= sizeof(wstack) ? wstack : (int8_t *)malloc((size_t)32 * K);
    if (!wp) {
        nb_max = 16;
        wp = (size_t)16 * K <= sizeof(wstack) ? wstack : NULL;
        if (!wp) return;
    }
    gemm_q8p_sme2_core(W, bias, Xp, xs, M, Y, n0, n1, wp, nb_max);
    if (wp != wstack) free(wp);
}

void tstt_gemm_q8_sme2(const mat_t *W, const float *bias, const int8_t *X, const float *xs, int M, float *Y, int n0,
                       int n1) {
    if (W->G != W->K || M < 8 || (n1 - n0) < 8) {
        tstt_gemm_q8_sdot(W, bias, X, xs, M, Y, n0, n1);
        return;
    }
    const int K = W->K;
    const size_t need = (size_t)((M + 15) & ~15) * (size_t)K;
    int8_t xstack[32768] __attribute__((aligned(64)));
    int8_t *xp = need <= sizeof(xstack) ? xstack : (int8_t *)malloc(need);
    if (!xp) {
        tstt_gemm_q8_sdot(W, bias, X, xs, M, Y, n0, n1);
        return;
    }
    tstt_pack_q8_sme2(X, M, K, xp);
    tstt_gemm_q8p_sme2(W, bias, xp, xs, M, Y, n0, n1);
    if (xp != xstack) free(xp);
}
#else
typedef int tstt_arm64_sme2_unused;
#endif
