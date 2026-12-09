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
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif

extern void tstt_gemm_q8_sdot(const mat_t *W, const float *bias, const int8_t *X, const float *xs, int M, float *Y,
                              int n0, int n1);
extern void tstt_gemm_f16_neon(const mat_t *W, const float *bias, const uint16_t *Xh, int M, float *Y, int n0, int n1);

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

/* Below this many MACs the packed-W overhead outweighs what smopa gains from it: measured on the attention
 * shapes (M=32, K=64..560: sdot 2.6x faster) while the model shapes at M=32 (>= 4M MACs per task) want SME2. */
#define SME2_MIN_MACS ((int64_t)1 << 23)
int tstt_sme2_small(int M, int K, int N) { return M <= 16 || (M <= 32 && (int64_t)M * K * N < SME2_MIN_MACS); }

void tstt_gemm_q8_sme2(const mat_t *W, const float *bias, const int8_t *X, const float *xs, int M, float *Y, int n0,
                       int n1) {
    if (W->G != W->K || (n1 - n0) < 8 || tstt_sme2_small(M, W->K, n1 - n0)) {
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
/* ---- f16 GEMM: FMOPA (16-bit operands into the 32-bit ZA) ---- */
static int cpu_has_sme_f16(void) {
#if defined(__APPLE__)
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname("hw.optional.arm.SME_F16F32", &v, &n, NULL, 0) == 0 && v;
#elif defined(__linux__) && defined(AT_HWCAP2)
    return (getauxval(AT_HWCAP2) & (1UL << 27)) != 0; /* HWCAP2_SME_F16F32 */
#else
    return 0;
#endif
}

#define EPI_F16_ROW(TILE, r_, pc, bv, Y_) do {                                                                          \
    const svfloat32_t acc_ = svread_hor_za32_f32_m(svundef_f32(), (pc), (TILE), (uint32_t)(r_));                        \
    svst1_f32((pc), (Y_), svadd_f32_x((pc), acc_, (bv)));                                                              \
} while (0)

#define EPI_F16_1(TILE, rm, pc, bv, Y_, N_) do {                                                                        \
    for (int i_ = 0; i_ < (rm); i_++) EPI_F16_ROW(TILE, i_, pc, bv, (Y_) + (size_t)i_ * (N_));                          \
} while (0)

#define EPI_F16_2(T0, T1, rm, pc0, pc1, bv0, bv1, Y_, N_) do {                                                          \
    for (int i_ = 0; i_ < (rm); i_++) {                                                                                 \
        float *yp_ = (Y_) + (size_t)i_ * (N_);                                                                          \
        EPI_F16_ROW(T0, i_, pc0, bv0, yp_);                                                                             \
        EPI_F16_ROW(T1, i_, pc1, bv1, yp_ + 16);                                                                        \
    }                                                                                                                  \
} while (0)

/* The packed layouts are the int8 ones with 2 f16 per 32-bit lane: a 16-row strip is [K/2][16][2] f16, so the same
 * ZA transpose packing works on 2*K bytes. */
__arm_locally_streaming __arm_new("za") static void gemm_f16_sme2_core(
    const mat_t *W, const float *bias, const uint16_t *Xh, int M, float *Y, int n0, int n1, uint16_t *wp, int nb_max) {
    const int N = W->N, K = W->K, K2 = K >> 1, Kb = 2 * K;
    const svbool_t pg16 = svptrue_b16(), pg32 = svptrue_b32();
    for (int p0 = n0; p0 < n1; p0 += nb_max) {
        const int nb = n1 - p0 < nb_max ? n1 - p0 : nb_max;
        for (int c = 0; c < nb; c += 16) {
            const int cols = nb - c < 16 ? nb - c : 16;
            pack_rows_za((const int8_t *)(W->h + (size_t)(p0 + c) * K), cols, Kb, (int8_t *)(wp + (size_t)c * K));
        }
        for (int r = 0; r < M; r += 32) {
            const int rm = M - r < 32 ? M - r : 32;
            const int rm0 = rm < 16 ? rm : 16;
            const int rm1 = rm > 16 ? rm - 16 : 0;
            const uint16_t *xa0 = Xh + (size_t)r * K;
            const uint16_t *xa1 = rm1 > 0 ? Xh + (size_t)(r + 16) * K : NULL;
            for (int c = 0; c < nb; c += 32) {
                const int cb = nb - c < 32 ? nb - c : 32;
                const int cb0 = cb < 16 ? cb : 16;
                const int cb1 = cb > 16 ? cb - 16 : 0;
                const uint16_t *wb0 = wp + (size_t)c * K;
                const uint16_t *wb1 = cb1 > 0 ? wp + (size_t)(c + 16) * K : NULL;
                const svbool_t pc0 = cb0 == 16 ? pg32 : svwhilelt_b32(0, cb0);
                const svbool_t pc1 = cb1 == 16 ? pg32 : svwhilelt_b32(0, cb1);
                const svfloat32_t bv0 = bias ? svld1_f32(pc0, bias + p0 + c) : svdup_f32(0.f);
                const svfloat32_t bv1 = (cb1 > 0 && bias) ? svld1_f32(pc1, bias + p0 + c + 16) : svdup_f32(0.f);
                float *y0 = Y + (size_t)r * N + p0 + c;
                svzero_za();
                if (rm1 > 0 && cb1 > 0) {
                    for (int k2 = 0; k2 < K2; k2++) {
                        const svfloat16_t a0 = svld1_f16(pg16, (const float16_t *)(xa0 + (size_t)k2 * 32));
                        const svfloat16_t a1 = svld1_f16(pg16, (const float16_t *)(xa1 + (size_t)k2 * 32));
                        const svfloat16_t b0 = svld1_f16(pg16, (const float16_t *)(wb0 + (size_t)k2 * 32));
                        const svfloat16_t b1 = svld1_f16(pg16, (const float16_t *)(wb1 + (size_t)k2 * 32));
                        svmopa_za32_f16_m(0, pg16, pg16, a0, b0);
                        svmopa_za32_f16_m(1, pg16, pg16, a0, b1);
                        svmopa_za32_f16_m(2, pg16, pg16, a1, b0);
                        svmopa_za32_f16_m(3, pg16, pg16, a1, b1);
                    }
                    EPI_F16_2(0, 1, 16, pc0, pc1, bv0, bv1, y0, N);
                    EPI_F16_2(2, 3, rm1, pc0, pc1, bv0, bv1, y0 + (size_t)16 * N, N);
                } else if (cb1 > 0) {
                    for (int k2 = 0; k2 < K2; k2++) {
                        const svfloat16_t a0 = svld1_f16(pg16, (const float16_t *)(xa0 + (size_t)k2 * 32));
                        const svfloat16_t b0 = svld1_f16(pg16, (const float16_t *)(wb0 + (size_t)k2 * 32));
                        const svfloat16_t b1 = svld1_f16(pg16, (const float16_t *)(wb1 + (size_t)k2 * 32));
                        svmopa_za32_f16_m(0, pg16, pg16, a0, b0);
                        svmopa_za32_f16_m(1, pg16, pg16, a0, b1);
                    }
                    EPI_F16_2(0, 1, rm0, pc0, pc1, bv0, bv1, y0, N);
                } else if (rm1 > 0) {
                    for (int k2 = 0; k2 < K2; k2++) {
                        const svfloat16_t a0 = svld1_f16(pg16, (const float16_t *)(xa0 + (size_t)k2 * 32));
                        const svfloat16_t a1 = svld1_f16(pg16, (const float16_t *)(xa1 + (size_t)k2 * 32));
                        const svfloat16_t b0 = svld1_f16(pg16, (const float16_t *)(wb0 + (size_t)k2 * 32));
                        svmopa_za32_f16_m(0, pg16, pg16, a0, b0);
                        svmopa_za32_f16_m(2, pg16, pg16, a1, b0);
                    }
                    EPI_F16_1(0, 16, pc0, bv0, y0, N);
                    EPI_F16_1(2, rm1, pc0, bv0, y0 + (size_t)16 * N, N);
                } else {
                    for (int k2 = 0; k2 < K2; k2++) {
                        const svfloat16_t a0 = svld1_f16(pg16, (const float16_t *)(xa0 + (size_t)k2 * 32));
                        const svfloat16_t b0 = svld1_f16(pg16, (const float16_t *)(wb0 + (size_t)k2 * 32));
                        svmopa_za32_f16_m(0, pg16, pg16, a0, b0);
                    }
                    EPI_F16_1(0, rm0, pc0, bv0, y0, N);
                }
            }
        }
    }
}

void tstt_gemm_f16_sme2(const mat_t *W, const float *bias, const uint16_t *Xh, int M, float *Y, int n0, int n1) {
    if (M <= 0 || n0 >= n1) return;
    const int K = W->K;
    /* No M-based fallback to the NEON f16 GEMM (unlike int8, where sdot and SME2 are bit-identical): the NEON
     * kernel accumulates in f16 within 128-element blocks while FMOPA accumulates into f32, so the two differ in
     * the last ulps and a M-dependent switch would break the "same rows for any M / thread split" invariant that
     * tests/test_kernels.c enforces. */
    if (!cpu_has_sme_f16() || (K & 1) || K < 8) { /* no f16 matrix unit: the NEON f16 GEMM */
        tstt_gemm_f16_neon(W, bias, Xh, M, Y, n0, n1);
        return;
    }
    const size_t need = (size_t)((M + 15) & ~15) * (size_t)K * sizeof(uint16_t);
    uint16_t xstack[16384] __attribute__((aligned(64))); /* 32 KiB */
    uint16_t *xp = need <= sizeof xstack ? xstack : (uint16_t *)malloc(need);
    if (!xp) {
        tstt_gemm_f16_neon(W, bias, Xh, M, Y, n0, n1);
        return;
    }
    uint16_t wstack[32768] __attribute__((aligned(64))); /* 64 KiB: 32 columns for K <= 1024 */
    int nb_max = (size_t)32 * K <= sizeof(wstack) / sizeof(wstack[0]) ? 32 : 16;
    uint16_t *wp = (size_t)nb_max * K <= sizeof(wstack) / sizeof(wstack[0]) ? wstack : (uint16_t *)malloc((size_t)nb_max * K * sizeof(uint16_t));
    if (!wp) {
        nb_max = 8;
        wp = (size_t)nb_max * K <= sizeof(wstack) / sizeof(wstack[0]) ? wstack : NULL;
    }
    if (!wp) {
        if (xp != xstack) free(xp);
        tstt_gemm_f16_neon(W, bias, Xh, M, Y, n0, n1);
        return;
    }
    tstt_pack_q8_sme2((const int8_t *)Xh, M, 2 * K, (int8_t *)xp);
    gemm_f16_sme2_core(W, bias, xp, M, Y, n0, n1, wp, nb_max);
    if (wp != wstack) free(wp);
    if (xp != xstack) free(xp);
}

#else
typedef int tstt_arm64_sme2_unused;
#endif
