/* Attention encoder-decoder models (.tstt format version 3, tools/convert_cohere.py): Cohere Transcribe 2.0 (2B) and
 * Cohere Transcribe 2.0 Nano.
 *
 * Encoder: 128-bin log-mel (zero-padded STFT, as the Hugging Face feature extractor) -> dw_striding x8 subsampling
 * with SiLU -> macaron Conformer blocks with RMSNorm, SwiGLU feed-forwards, rotary self-attention with per-head QK
 * RMSNorm, and the usual convolution module (BatchNorm folded) -> RMSNorm -> bridge to the decoder width.
 * Decoder: pre-RMSNorm Transformer, causal grouped-query self-attention (RoPE, QK norm), cross-attention over the
 * encoder (QK norm, no RoPE), SwiGLU, tied LM head; greedy decoding.
 *
 * Speed: audio longer than 30 s is split at quiet points into chunks of at most 35 s (the reference algorithm, so the
 * transcripts match); every chunk is encoded on its own (M = up to 438 frames per GEMM), and the decoder then runs
 * up to `batch` chunks at once, so each decoder weight is read once per step for all of them instead of once per chunk
 * (the decoder is memory-bound when run one sequence at a time). The cross-attention keys and values of every chunk
 * are computed once, in one GEMM per layer, and kept as int8 "weights" (one scale per row) for the int8 attention
 * products. */
#include <math.h>
#ifndef TSTT_NO_STDIO
#include <stdio.h>
#endif
#include <stdlib.h>
#include <string.h>
#include "internal.h"
#include "model_priv.h"

#define QB 128       /* encoder attention: query rows per block */
#define MAX_LANG 64
#define NFFT 512
#define NBIN 257
#define NMEL 128
#define HOP 160
#define SUB_CH 64    /* subsampling: output frames per chunk */
#define MAX_PROMPT 8
#ifndef AED_BATCH
#define AED_BATCH 16 /* chunks decoded together */
#endif

#ifdef TSTT_PROFILE /* coarse per-stage timers, printed at exit */
#include <time.h>
#define NPROF 13
static double prof[NPROF];
static const char *prof_name[NPROF] = {"mel", "subsample", "enc-ffn", "enc-attn", "enc-conv", "enc-norm", "cross-kv",
                                        "dec-qkv", "dec-self", "dec-cross", "dec-ffn", "dec-head", "dec-other"};
static double pnow(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void prof_dump(void) {
    double s = 0;
    for (int i = 0; i < NPROF; i++) s += prof[i];
    for (int i = 0; i < NPROF; i++) fprintf(stderr, "[prof] %-10s %8.3f s %5.1f%%\n", prof_name[i], prof[i], 100 * prof[i] / s);
}
#define PB(i) double _pt##i = pnow()
#define PE(i) prof[i] += pnow() - _pt##i
#else
#define PB(i)
#define PE(i)
#endif

typedef struct {
    lin_t gu[2], down[2], q, k, v, o, pw1, pw2;
    const float *qn, *kn, *dw_w, *dw_b;
} aenc_t;
typedef struct {
    mat_t qkv, so, cq, co, gu, down, ckv; /* ckv: this layer's rows of dec.ckv.w (K rows, then V rows) */
    const float *sqn, *skn, *cqn, *ckn;
} adec_t;

struct aed_model {
    int L, d, H, hd, ff, ksz, C, DL, D, DH, DKV, dhd, DF, V;
    float eps;
    int start, soc, sot, pnc, verbatim, clean, unklang, eos, max_len, clip, boundary, ewin, n_lang;
    int lang_id[MAX_LANG];
    const char *lang[MAX_LANG];
    const float *window, *fb, *c0_w, *c0_b, *dw_w[2], *dw_b[2], *dnorm;
    lin_t pw[2], sub_out;
    aenc_t *E;
    adec_t *Dl;
    mat_t bridge, ckv, emb;
    const uint8_t **piece; /* per token id: length byte + bytes */
    int Tmax, Tpmax;       /* encoder frames of the longest chunk, padded to 16 */
    float *ecos, *esin;    /* encoder RoPE [Tmax][hd/2] */
    float *dcos, *dsin;    /* decoder RoPE [max_len][dhd/2] */
    int q8attn;            /* int8 attention products */
    int batch;             /* chunks decoded together */
};

/* per-slot cross-attention operands of one chunk: for each decoder layer and head, K [T][dhd] and V^T [dhd][Tp] */
typedef struct {
    int T, Tp;
    int8_t *kq, *vq; /* int8: [DL][DH][Tmax][dhd], [DL][DH][dhd][Tpmax] */
    float *ks, *vs;  /* their row scales [DL][DH][Tmax], [DL][DH][dhd] */
    int32_t *kws, *vws; /* their row sums [DL][DH][Tmax], [DL][DH][dhd] (AVX-VNNI u8 GEMM) */
    float *kf, *vf;  /* f32 attention: the same in f32 */
} xcache_t;

typedef struct { float *S, *A, *O; int8_t *xq; float *xs; } tscr_t; /* per-thread attention scratch */

struct aed_ws {
    int nt, B, cap; /* threads, slots, self-attention cache capacity (positions) */
    size_t bytes;   /* allocated, without the self-attention cache */
    tstt_pool *spool; /* small jobs (decoder steps, subsampling): at most 6 threads, NULL when the pool already is */
    /* encoder (one chunk at a time) */
    float *arena; /* one block for the subsampling and encoder scratch (their lifetimes do not overlap) */
    size_t arena_cap;
    float *mel, *x, *h, *q, *k, *v, *att, *big, *tmp, *zero, *mscr, *sub;
    qbuf_t ffq; /* SwiGLU output, quantized for the down GEMM (int8 weights) */
    float *hq, *hk, *hvt;     /* per head set: [T][hdm], [T][hdm], [hdm][Tp] (hdm = max(hd, dhd)) */
    int8_t *hkq, *hvq;
    float *hks, *hvs;
    int32_t *hkws, *hvws;
    int nhb;                  /* head sets: H (threads) or 1 */
    tscr_t *ts;               /* per thread */
    /* decoder */
    xcache_t *xc;             /* per slot */
    float *sk, *sv;           /* self-attention cache [cap][B][DL][DKV][dhd] */
    float *dx, *dh, *dqkv, *datt, *dtmp, *dg, *da, *logits;
    int *tok, *ntok, *done;   /* per slot: generated tokens [B][max_len], count, finished */
};

/* ------------------------------------------------------------------ names (no stdio) */
static char *nput(char *p, char *end, const char *s) {
    while (*s && p + 1 < end) *p++ = *s++;
    *p = 0;
    return p;
}
static void nm(char *dst, size_t cap, const char *a, int i, const char *b) {
    char d[12];
    int n = 0;
    unsigned v = (unsigned)i;
    char *p = nput(dst, dst + cap, a);
    do { d[n++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (n > 0 && p + 1 < dst + cap) *p++ = d[--n];
    *p = 0;
    nput(p, dst + cap, b);
}

static lin_t alin(tstt_model *m, const char *pfx, int N, int K, int bias) {
    char a[96], b[96];
    nput(nput(a, a + sizeof a, pfx), a + sizeof a, ".w");
    nput(nput(b, b + sizeof b, pfx), b + sizeof b, ".b");
    lin_t l;
    l.w = tstt_mat(m, a, N, K);
    l.b = bias ? tstt_f32(m, b, (uint64_t)N, 0) : NULL;
    return l;
}
static mat_t amat(tstt_model *m, const char *pfx, int N, int K) { return alin(m, pfx, N, K, 0).w; }

/* rows [r0, r0 + n) of W as a matrix of its own */
static mat_t rows_of(const mat_t *W, int r0, int n) {
    mat_t v = *W;
    const size_t K = (size_t)W->K;
    v.N = n;
    if (W->f) v.f = W->f + (size_t)r0 * K;
    if (W->h) v.h = W->h + (size_t)r0 * K;
    if (W->q) { v.q = W->q + (size_t)r0 * K; v.s = W->s + (size_t)r0 * (K / (size_t)W->G); }
    if (W->wsum) v.wsum = W->wsum + r0;
    return v;
}

static int rope_table(tstt_model *mm, int n, int hd, float **c, float **s) {
    const int h2 = hd / 2;
    *c = (float *)tstt_own(mm, sizeof(float) * (size_t)n * h2);
    *s = (float *)tstt_own(mm, sizeof(float) * (size_t)n * h2);
    if (!*c || !*s) return -1;
    for (int i = 0; i < h2; i++) {
        /* as torch: inv_freq = 1 / 10000^(2i/hd) in float32, angle = float(pos) * inv_freq in float32 */
        const float inv = (float)(1.0 / pow(10000.0, (double)(float)(2 * i) / (double)hd));
        for (int p = 0; p < n; p++) {
            const float ang = (float)p * inv;
            (*c)[(size_t)p * h2 + i] = cosf(ang);
            (*s)[(size_t)p * h2 + i] = sinf(ang);
        }
    }
    return 0;
}

static int sub_frames(int Tm) {
    const int T1 = (Tm - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1;
    return (T2 - 1) / 2 + 1;
}

int tstt_aed_init(tstt_model *mm, const uint32_t *hp) {
    struct aed_model *m = (struct aed_model *)tstt_own(mm, sizeof *m);
    if (!m) return -1;
    memset(m, 0, sizeof *m);
    m->L = (int)hp[0]; m->d = (int)hp[1]; m->H = (int)hp[2]; m->ff = (int)hp[3]; m->ksz = (int)hp[4];
    m->V = (int)hp[9]; m->DL = (int)hp[10]; m->C = (int)hp[11]; m->D = (int)hp[12]; m->DH = (int)hp[14]; m->DKV = (int)hp[15];
    if (hp[0] < 1 || hp[0] > 256 || hp[1] < 16 || hp[1] > 8192 || hp[1] % 16 || hp[2] < 1 || hp[1] % hp[2] || (hp[1] / hp[2]) % 16 ||
        hp[3] < 16 || hp[3] > 65536 || hp[3] % 16 || hp[4] < 1 || hp[4] > 255 || hp[4] % 2 == 0 || hp[5] != NMEL ||
        hp[6] != NFFT || hp[7] != HOP || hp[8] != 400 || hp[9] < 16 || hp[9] > 1000000 || hp[10] < 1 || hp[10] > 256 ||
        hp[11] < 16 || hp[11] > 4096 || hp[11] % 16 || hp[12] < 16 || hp[12] > 8192 || hp[12] % 16 || hp[13] != 2 ||
        hp[14] < 1 || hp[15] < 1 || hp[14] % hp[15] || hp[12] % hp[14]) {
        tstt_fail(mm, "unsupported encoder-decoder hparams");
        return -1;
    }
    m->hd = m->d / m->H;
    const tdir_t *ct = tstt_find(mm, "aed.cfg");
    if (!ct || ct->dtype != DT_BYTES || ct->nbytes < 17 * 4 || ct->nbytes % 4) { tstt_fail(mm, "missing or bad aed.cfg"); return -1; }
    const uint32_t *cf = (const uint32_t *)(mm->base + ct->offset);
    m->DF = (int)cf[0]; m->dhd = (int)cf[1];
    m->eps = (float)(cf[3] * 1e-12);
    m->start = (int)cf[4]; m->soc = (int)cf[5]; m->sot = (int)cf[6]; m->pnc = (int)cf[7]; m->verbatim = (int)cf[8];
    m->clean = (int)cf[9]; m->unklang = (int)cf[10]; m->eos = (int)cf[11]; m->max_len = (int)cf[12];
    m->clip = (int)cf[13]; m->boundary = (int)cf[14]; m->ewin = (int)cf[15]; m->n_lang = (int)cf[16];
    if (m->DF < 16 || m->DF > 65536 || m->DF % 16 || m->dhd < 16 || m->dhd % 16 || m->dhd > 512 || (int)cf[2] != m->hd ||
        m->D != m->DH * m->dhd || m->max_len < MAX_PROMPT || m->max_len > 4096 || m->clip < 16000 || m->clip > 16000 * 120 ||
        m->boundary < 0 || m->boundary >= m->clip || m->ewin < 1 || m->n_lang < 0 || m->n_lang > MAX_LANG ||
        ct->nbytes != (uint64_t)(17 + m->n_lang) * 4) {
        tstt_fail(mm, "aed.cfg: unsupported values");
        return -1;
    }
    const int ids[] = {m->start, m->soc, m->sot, m->pnc, m->verbatim, m->clean, m->unklang, m->eos};
    for (int i = 0; i < 8; i++)
        if (ids[i] < 0 || ids[i] >= m->V) { tstt_fail(mm, "aed.cfg: token id out of range"); return -1; }
    const tdir_t *lt = tstt_find(mm, "aed.langs");
    if (!lt || lt->dtype != DT_BYTES) { tstt_fail(mm, "missing aed.langs"); return -1; }
    {
        const char *s = (const char *)(mm->base + lt->offset), *end = s + lt->nbytes;
        for (int i = 0; i < m->n_lang; i++) {
            const char *z = s < end ? (const char *)memchr(s, 0, (size_t)(end - s)) : NULL;
            m->lang_id[i] = (int)cf[17 + i];
            if (!z || m->lang_id[i] < 0 || m->lang_id[i] >= m->V) { tstt_fail(mm, "aed.langs: bad entry"); return -1; }
            m->lang[i] = s;
            s = z + 1;
        }
    }
    const int d = m->d, C = m->C, D = m->D, F3 = NMEL / 8, hd = m->hd, dhd = m->dhd;
    m->window = tstt_f32(mm, "fe.window", 400, 0);
    m->fb = tstt_f32(mm, "fe.fb", (uint64_t)NMEL * NBIN, 0);
    m->c0_w = tstt_f32(mm, "sub.conv0.w", 9ull * C, 0);
    m->c0_b = tstt_f32(mm, "sub.conv0.b", (uint64_t)C, 0);
    for (int i = 0; i < 2; i++) {
        char a[32];
        nm(a, sizeof a, "sub.dw", i + 2, ".w"); m->dw_w[i] = tstt_f32(mm, a, 9ull * C, 0);
        nm(a, sizeof a, "sub.dw", i + 2, ".b"); m->dw_b[i] = tstt_f32(mm, a, (uint64_t)C, 0);
        nm(a, sizeof a, "sub.pw", i + 2, ""); m->pw[i] = alin(mm, a, C, C, 1);
    }
    m->sub_out = alin(mm, "sub.out", d, F3 * C, 1);
    m->E = (aenc_t *)tstt_own(mm, sizeof(aenc_t) * (size_t)m->L);
    m->Dl = (adec_t *)tstt_own(mm, sizeof(adec_t) * (size_t)m->DL);
    if (!m->E || !m->Dl) return -1;
    for (int i = 0; i < m->L && !mm->err; i++) {
        aenc_t *l = &m->E[i];
        char p[64], a[96];
        nm(p, sizeof p, "l", i, ".");
#define P(s) (nput(nput(a, a + sizeof a, p), a + sizeof a, s), a)
        for (int f = 0; f < 2; f++) {
            l->gu[f] = alin(mm, P(f ? "ffn2.gu" : "ffn1.gu"), 2 * m->ff, d, 1);
            l->down[f] = alin(mm, P(f ? "ffn2.down" : "ffn1.down"), d, m->ff, 1);
        }
        l->q = alin(mm, P("att.q"), d, d, 0); l->k = alin(mm, P("att.k"), d, d, 0); l->v = alin(mm, P("att.v"), d, d, 0);
        l->o = alin(mm, P("att.o"), d, d, 1);
        l->qn = tstt_f32(mm, P("att.qn"), (uint64_t)hd, 0); l->kn = tstt_f32(mm, P("att.kn"), (uint64_t)hd, 0);
        l->pw1 = alin(mm, P("conv.pw1"), 2 * d, d, 1); l->pw2 = alin(mm, P("conv.pw2"), d, d, 1);
        l->dw_w = tstt_f32(mm, P("conv.dw.w"), (uint64_t)m->ksz * d, 0); l->dw_b = tstt_f32(mm, P("conv.dw.b"), (uint64_t)d, 0);
#undef P
    }
    m->bridge = amat(mm, "dec.bridge", D, d);
    m->ckv = amat(mm, "dec.ckv", m->DL * 2 * D, D);
    m->emb = amat(mm, "dec.emb", m->V, D);
    m->dnorm = tstt_f32(mm, "dec.norm", (uint64_t)D, 0);
    const int QKV = (m->DH + 2 * m->DKV) * dhd;
    for (int i = 0; i < m->DL && !mm->err; i++) {
        adec_t *l = &m->Dl[i];
        char p[64], a[96];
        nm(p, sizeof p, "d", i, ".");
#define P(s) (nput(nput(a, a + sizeof a, p), a + sizeof a, s), a)
        l->qkv = amat(mm, P("sa.qkv"), QKV, D);
        l->so = amat(mm, P("sa.o"), D, D);
        l->cq = amat(mm, P("ca.q"), D, D);
        l->co = amat(mm, P("ca.o"), D, D);
        l->gu = amat(mm, P("ffn.gu"), 2 * m->DF, D);
        l->down = amat(mm, P("ffn.down"), D, m->DF);
        l->sqn = tstt_f32(mm, P("sa.qn"), (uint64_t)dhd, 0); l->skn = tstt_f32(mm, P("sa.kn"), (uint64_t)dhd, 0);
        l->cqn = tstt_f32(mm, P("ca.qn"), (uint64_t)dhd, 0); l->ckn = tstt_f32(mm, P("ca.kn"), (uint64_t)dhd, 0);
#undef P
        if (!mm->err) l->ckv = rows_of(&m->ckv, i * 2 * D, 2 * D);
    }
    if (mm->err) return -1;
    if (m->emb.h) { tstt_fail(mm, "dec.emb: f16 not supported (store it as int8 or f32)"); return -1; }
    /* vocabulary: per token one length byte and its bytes */
    const tdir_t *vt = tstt_find(mm, "vocab");
    if (!vt || vt->dtype != DT_BYTES) { tstt_fail(mm, "missing vocab"); return -1; }
    m->piece = (const uint8_t **)tstt_own(mm, sizeof(uint8_t *) * (size_t)m->V);
    if (!m->piece) return -1;
    {
        const uint8_t *s = mm->base + vt->offset, *end = s + vt->nbytes;
        for (int i = 0; i < m->V; i++) {
            if (s >= end || s + 1 + s[0] > end) { tstt_fail(mm, "vocab has fewer than %d entries", m->V); return -1; }
            m->piece[i] = s;
            s += 1 + s[0];
        }
    }
    m->Tmax = sub_frames(m->clip / HOP) + 1;
    m->Tpmax = (m->Tmax + 15) & ~15;
    if (rope_table(mm, m->Tmax, hd, &m->ecos, &m->esin) || rope_table(mm, m->max_len, dhd, &m->dcos, &m->dsin)) return -1;
    m->q8attn = !(mm->flags & TSTT_FLAG_F32_ATTENTION) && tstt_gemm_q8(&m->E[0].q.w);
    m->batch = AED_BATCH;
#ifndef TSTT_NO_STDIO
    {
        const char *e = getenv("TSTT_AED_BATCH");
        if (e && atoi(e) > 0) m->batch = atoi(e) > 256 ? 256 : atoi(e);
    }
#endif
    mm->aed = m;
#ifndef TSTT_NO_STDIO
    snprintf(mm->info, sizeof mm->info,
             "aed enc L=%d d=%d H=%d ff=%d k=%d | dec L=%d d=%d H=%d/%d ff=%d vocab=%d langs=%d weights=%s attention=%s kernels=%s%s",
             m->L, d, m->H, m->ff, m->ksz, m->DL, D, m->DH, m->DKV, m->DF, m->V, m->n_lang,
             mm->n_q4 ? "int4 -> int8" : mm->n_f16 ? "f16" : mm->n_i8 ? "int8 per-channel" : "f32", m->q8attn ? "int8" : "f32",
             mm->k->name, tstt_gemm_backend());
#endif
    return 0;
}

/* ------------------------------------------------------------------ options */
static int find_lang(const struct aed_model *m, const char *lang) {
    if (!lang || !lang[0] || !strcmp(lang, "auto")) return -1;
    for (int i = 0; i < m->n_lang; i++)
        if (!strcmp(m->lang[i], lang)) return i;
    return -2;
}
int tstt_state_set_language(tstt_state *st, const char *lang) {
    if (!st || !st->m->aed) return -1;
    const int i = find_lang(st->m->aed, lang);
    if (i == -2) return -1;
    st->aed_lang = i;
    return 0;
}
int tstt_set_language(tstt_model *m, const char *lang) { return m ? tstt_state_set_language(m->def, lang) : -1; }
int tstt_state_set_transcript_mode(tstt_state *st, int clean) {
    if (!st || !st->m->aed) return -1;
    st->aed_clean = clean != 0;
    return 0;
}
int tstt_set_transcript_mode(tstt_model *m, int clean) { return m ? tstt_state_set_transcript_mode(m->def, clean) : -1; }
const char *tstt_languages(const tstt_model *m, int i) {
    if (!m || !m->aed || i < 0 || i >= m->aed->n_lang) return NULL;
    return m->aed->lang[i];
}

/* ------------------------------------------------------------------ work memory */
void tstt_aed_ws_free(tstt_state *st) {
    struct aed_ws *w = st ? st->aed : NULL;
    if (!w) return;
    tstt_pool_free(w->spool);
    void *ps[] = {w->mel, w->x, w->h, w->zero, w->mscr, w->arena, w->sk, w->sv, w->dx, w->dh, w->dqkv, w->datt, w->dtmp,
                  w->dg, w->da, w->logits, w->tok, w->ntok, w->done};
    tstt_qbuf_free(&w->ffq);
    for (size_t i = 0; i < sizeof ps / sizeof ps[0]; i++) free(ps[i]);
    for (int i = 0; w->ts && i < w->nt; i++) {
        free(w->ts[i].S); free(w->ts[i].A); free(w->ts[i].O); free(w->ts[i].xq); free(w->ts[i].xs);
    }
    free(w->ts);
    for (int i = 0; w->xc && i < w->B; i++) {
        free(w->xc[i].kq); free(w->xc[i].vq); free(w->xc[i].ks); free(w->xc[i].vs); free(w->xc[i].kws); free(w->xc[i].vws);
        free(w->xc[i].kf); free(w->xc[i].vf);
    }
    free(w->xc);
    free(w);
    st->aed = NULL;
}

#define ALLOC(p, n) (w->bytes += (size_t)(n) * sizeof *(p), ((p) = calloc((size_t)(n) ? (size_t)(n) : 1, sizeof *(p))) ? 0 : 1)
/* (re)allocates the work memory for nt threads and B slots (sized for the longest chunk) */
static int ws_get(const tstt_model *mm, tstt_state *st, int B) {
    const struct aed_model *m = mm->aed;
    struct aed_ws *w = st->aed;
    if (w && w->nt == st->nthreads && w->B >= B) return 0;
    tstt_aed_ws_free(st);
    if (!(w = (struct aed_ws *)calloc(1, sizeof *w))) return -1;
    st->aed = w;
    w->nt = st->nthreads;
    w->B = B;
    const int T = m->Tmax, Tp = m->Tpmax, d = m->d, D = m->D, Tm = m->clip / HOP + 1, hdm = m->hd > m->dhd ? m->hd : m->dhd;
    const int C = m->C, F1 = (NMEL - 1) / 2 + 1, F2 = (F1 - 1) / 2 + 1, F3 = (F2 - 1) / 2 + 1;
    size_t wide = (size_t)2 * m->ff;
    if ((size_t)2 * d > wide) wide = (size_t)2 * d;
    if ((size_t)2 * D > wide) wide = (size_t)2 * D;
    /* Subsampling carries these a1/d2/p2/d3/p3 buffers; rows of an earlier stage are recomputed at chunk borders, so
     * each buffer is dead once the next stage has read it: p2 reuses a1, p3 reuses d2 (measured 26.3 -> 21.3 MiB). */
    const size_t subsz = (size_t)(4 * SUB_CH + 3) * F1 * C + (size_t)(2 * SUB_CH + 1) * F2 * C + (size_t)SUB_CH * F3 * C;
    w->nhb = w->nt > 1 ? (m->H > m->DH ? m->H : m->DH) : 1;
    const int nh = w->nhb, nt = w->nt;
    /* Encoder scratch. subsample() runs at the start of a chunk and the encoder after it, never at the same time,
     * so the subsampling buffers and these share one arena, sized for the larger of the two. */
    const size_t enc_f = (size_t)T * wide + (size_t)T * (d > D ? d : D) + (size_t)4 * T * d + (size_t)3 * nh * T * hdm +
                         (size_t)2 * nh * hdm * Tp + (size_t)nh * T + (size_t)nh * hdm;
    const size_t encsz = sizeof(float) * enc_f + (size_t)nh * T * hdm + (size_t)nh * hdm * Tp +
                         sizeof(int32_t) * ((size_t)nh * T + (size_t)nh * hdm);
    const size_t subb = subsz * sizeof(float);
    w->arena_cap = (subb > encsz ? subb : encsz) / sizeof(float) + 1;
    int fail = ALLOC(w->arena, w->arena_cap) |
               ALLOC(w->mel, (size_t)Tm * NMEL) | ALLOC(w->x, (size_t)T * d) | ALLOC(w->h, (size_t)T * d) |
               ALLOC(w->zero, Tp) | ALLOC(w->mscr, (size_t)nt * TSTT_MEL_SCRATCH_FLOATS) |
               ALLOC(w->ts, nt) | ALLOC(w->xc, B);
    if (fail) return -1;
    {
        unsigned char *p = (unsigned char *)w->arena;
#define CARVE(field, n) ((field) = (void *)p, p += (size_t)(n) * sizeof *(field))
        w->sub = (float *)p; /* subsample() carves its own layout inside the same block */
        p = (unsigned char *)w->arena;
        CARVE(w->big, (size_t)T * wide);
        CARVE(w->q, (size_t)T * (d > D ? d : D));
        CARVE(w->k, (size_t)T * d);
        CARVE(w->v, (size_t)T * d);
        CARVE(w->att, (size_t)T * d);
        CARVE(w->tmp, (size_t)T * d);
        CARVE(w->hq, (size_t)nh * T * hdm);
        CARVE(w->hk, (size_t)nh * T * hdm);
        CARVE(w->hvt, (size_t)nh * hdm * Tp);
        CARVE(w->hkq, (size_t)nh * T * hdm);
        CARVE(w->hvq, (size_t)nh * hdm * Tp);
        CARVE(w->hks, (size_t)nh * T);
        CARVE(w->hvs, (size_t)nh * hdm);
        CARVE(w->hkws, (size_t)nh * T);
        CARVE(w->hvws, (size_t)nh * hdm);
#undef CARVE
    }
    const int R = B * MAX_PROMPT, QKV = (m->DH + 2 * m->DKV) * m->dhd, rows = QB > MAX_PROMPT ? QB : MAX_PROMPT;
    const int xw = Tp > hdm ? Tp : hdm;
    for (int i = 0; i < nt && !fail; i++) {
        tscr_t *t = &w->ts[i];
        fail |= ALLOC(t->S, (size_t)rows * (Tp > m->max_len ? Tp : m->max_len)) | ALLOC(t->A, (size_t)rows * Tp) |
                ALLOC(t->O, (size_t)rows * hdm) | ALLOC(t->xq, (size_t)rows * xw) | ALLOC(t->xs, rows);
    }
    const size_t xk = (size_t)m->DL * m->DH * T * m->dhd, xv = (size_t)m->DL * m->DH * m->dhd * Tp;
    for (int b = 0; b < B && !fail; b++) {
        xcache_t *x = &w->xc[b];
        if (m->q8attn)
            fail |= ALLOC(x->kq, xk) | ALLOC(x->vq, xv) | ALLOC(x->ks, (size_t)m->DL * m->DH * T) |
                    ALLOC(x->vs, (size_t)m->DL * m->DH * m->dhd) | ALLOC(x->kws, (size_t)m->DL * m->DH * T) |
                    ALLOC(x->vws, (size_t)m->DL * m->DH * m->dhd);
        else fail |= ALLOC(x->kf, xk) | ALLOC(x->vf, xv);
    }
    fail |= ALLOC(w->dx, (size_t)R * D) | ALLOC(w->dh, (size_t)R * D) | ALLOC(w->dqkv, (size_t)R * QKV) | ALLOC(w->datt, (size_t)R * D) |
            ALLOC(w->dtmp, (size_t)R * D) | ALLOC(w->dg, (size_t)R * 2 * m->DF) | ALLOC(w->da, (size_t)R * m->DF) |
            ALLOC(w->logits, (size_t)B * m->V) | ALLOC(w->tok, (size_t)B * m->max_len) | ALLOC(w->ntok, B) | ALLOC(w->done, B);
    const int fM = T > R ? T : R, fK = m->ff > m->DF ? m->ff : m->DF;
    if (!fail && tstt_qbuf_reserve(&w->ffq, fM, fK)) fail = 1;
    w->bytes += w->ffq.cap + sizeof(float) * (size_t)(w->ffq.cap / 16 + 1);
    /* The decoder's per-token jobs are too small to pay for a barrier across clusters: run them (and the
     * subsampling chunks) on at most 6 threads, which is where t=6 was measured to be fastest on Apple Silicon. */
    if (!fail && w->nt > 6) w->spool = tstt_pool_new(6);
    return fail ? -1 : 0;
}

size_t tstt_aed_ws_bytes(const tstt_state *st) {
    const struct aed_ws *w = st ? st->aed : NULL;
    if (!w) return 0;
    return w->bytes + (size_t)2 * w->cap * w->B * st->m->aed->DL * st->m->aed->DKV * st->m->aed->dhd * sizeof(float);
}

/* self-attention cache with room for `need` positions */
static int cache_reserve(const struct aed_model *m, struct aed_ws *w, int need) {
    if (need <= w->cap) return 0;
    int cap = w->cap ? w->cap : 64;
    while (cap < need) cap *= 2;
    if (cap > m->max_len) cap = m->max_len;
    const size_t per = (size_t)w->B * m->DL * m->DKV * m->dhd;
    float *k = (float *)realloc(w->sk, sizeof(float) * per * cap);
    if (!k) return -1;
    w->sk = k;
    float *v = (float *)realloc(w->sv, sizeof(float) * per * cap);
    if (!v) return -1;
    w->sv = v;
    w->cap = cap;
    return 0;
}

/* ------------------------------------------------------------------ small pieces */
typedef struct {
    const tstt_model *mm;
    const struct aed_model *m;
    tstt_state *st;
    struct aed_ws *w;
} actx_t;

static void gemm(actx_t *c, const mat_t *W, const float *bias, const float *X, int M, float *Y) {
    if (tstt_gemm(&c->st->ctx, W, bias, X, M, Y)) c->st->err = 1;
}
static void gemm_add(actx_t *c, const mat_t *W, const float *bias, const float *X, int M, float *Y, float *acc) {
    if (tstt_gemm_ex(&c->st->ctx, W, bias, X, NULL, M, Y, acc)) c->st->err = 1;
}

/* y = x / rms(x) (* g), rows of D */
static void rms_row(const float *x, int D, float eps, const float *g, float *y) {
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    int i = 0;
    for (; i + 4 <= D; i += 4) {
        s0 += x[i] * x[i]; s1 += x[i + 1] * x[i + 1]; s2 += x[i + 2] * x[i + 2]; s3 += x[i + 3] * x[i + 3];
    }
    for (; i < D; i++) s0 += x[i] * x[i];
    const float r = 1.f / sqrtf((s0 + s1 + s2 + s3) / (float)D + eps);
    if (g) for (i = 0; i < D; i++) y[i] = g[i] * (x[i] * r);
    else for (i = 0; i < D; i++) y[i] = x[i] * r;
}
typedef struct { const float *x, *g; float *y; int D; float eps; } rmsjob_t;
static void rms_rows(void *a, int i0, int i1) {
    const rmsjob_t *j = (const rmsjob_t *)a;
    for (int i = i0; i < i1; i++) rms_row(j->x + (size_t)i * j->D, j->D, j->eps, j->g, j->y + (size_t)i * j->D);
}
static void rms(actx_t *c, const float *x, int M, int D, const float *g, float *y) {
    rmsjob_t j = {x, g, y, D, c->m->eps};
    tstt_parallel_for(c->st->ctx.pool, M, 1, 8, rms_rows, &j);
}

static void rope(float *x, int hd, const float *cs, const float *sn) {
    const int h2 = hd / 2;
    for (int i = 0; i < h2; i++) {
        const float a = x[i], b = x[i + h2];
        x[i] = a * cs[i] - b * sn[i];
        x[i + h2] = b * cs[i] + a * sn[i];
    }
}

/* SwiGLU: a[t][j] = silu(g[t][j]) * g[t][F + j] */
typedef struct { const tstt_kernels *k; float *g, *a; int F; } swjob_t;
static void swiglu_rows(void *p, int i0, int i1) {
    const swjob_t *j = (const swjob_t *)p;
    for (int t = i0; t < i1; t++) {
        float *g = j->g + (size_t)t * 2 * j->F, *a = j->a + (size_t)t * j->F;
        j->k->silu(g, j->F);
        for (int i = 0; i < j->F; i++) a[i] = g[i] * g[j->F + i];
    }
}
/* SwiGLU, quantized in the same pass: g[t][j] = silu(g[t][j]) * g[t][F + j] in place, then the row is quantized into
 * the qbuf the next GEMM reads (so the M x F float activation is never written out and read again). */
typedef struct { const tstt_kernels *k; float *g; int8_t *q; float *s; int F, u8; } swqjob_t;
static void swiglu_quant_rows(void *p, int i0, int i1) {
    const swqjob_t *j = (const swqjob_t *)p;
    for (int t = i0; t < i1; t++) {
        float *g = j->g + (size_t)t * 2 * j->F;
        j->k->silu(g, j->F);
        for (int i = 0; i < j->F; i++) g[i] *= g[j->F + i];
        (j->u8 ? j->k->quantize_rows_u8 : j->k->quantize_rows)(g, 1, j->F, j->q + (size_t)t * j->F, j->s + t);
    }
}
/* x += down(swiglu(gu h)) */
static void swiglu_ffn(actx_t *c, const mat_t *gu, const float *gub, const mat_t *down, const float *db, const float *h, int M,
                       float *G, float *tmp, float *x) {
    const int F = down->K;
    gemm(c, gu, gub, h, M, G);
    if (!tstt_gemm_q8(down)) { /* f16 / f32 weights: the activation stays float */
        swjob_t j = {c->mm->k, G, G, F}; /* in place: the SwiGLU output is G's first half */
        tstt_parallel_for(c->st->ctx.pool, M, 1, 2, swiglu_rows, &j);
        gemm_add(c, down, db, G, M, tmp, x);
        return;
    }
    const int u8 = tstt_gemm_u8(&c->st->ctx, down);
    swqjob_t q = {c->mm->k, G, c->w->ffq.xq, c->w->ffq.xs, F, u8};
    tstt_parallel_for(c->st->ctx.pool, M, 1, 2, swiglu_quant_rows, &q);
    if (tstt_gemm_ex(&c->st->ctx, down, db, NULL, &c->w->ffq, M, tmp, x)) c->st->err = 1;
}

/* Y[M][N] = X W^T for a per-head operand W (int8 per row, or f32), on the calling thread */
static void hgemm(const tstt_kernels *k, const mat_t *W, const float *X, int M, float *Y, tscr_t *s) {
    if (W->q) {
        /* with row sums (and a VNNI table) the unsigned-activation GEMM: same integer results, fewer instructions */
        if (W->wsum && W->G == W->K && k->gemm_q8u) {
            k->quantize_rows_u8(X, M, W->K, s->xq, s->xs);
            k->gemm_q8u(W, NULL, (const uint8_t *)s->xq, s->xs, M, Y, 0, W->N);
        } else {
            k->quantize_rows(X, M, W->K, s->xq, s->xs);
            k->gemm_q8(W, NULL, s->xq, s->xs, M, Y, 0, W->N);
        }
    } else k->gemm_f32(W, NULL, X, M, Y, 0, W->N);
}

/* ------------------------------------------------------------------ front end and subsampling */
typedef struct { const struct aed_model *m; const float *audio; int L, Tm, chunk; float *mel, *scr; } meljob_t;
static void mel_task(void *a, int task, int th) {
    const meljob_t *j = (const meljob_t *)a;
    const int t0 = task * j->chunk, t1 = t0 + j->chunk < j->Tm ? t0 + j->chunk : j->Tm;
    tstt_mel_range_ex(j->m->window, j->m->fb, NMEL, 1, j->audio, j->L, t0, t1, j->mel, j->scr + (size_t)th * TSTT_MEL_SCRATCH_FLOATS);
}

/* conv0 (1 -> C, 3x3, stride 2, pad 1) + SiLU for output time row t: o[f][c] */
static void conv0_row(const struct aed_model *m, const tstt_kernels *k, const float *mel, int T, int t, float *o) {
    const int C = m->C, F1 = (NMEL - 1) / 2 + 1;
    for (int f = 0; f < F1; f++) {
        float *of = o + (size_t)f * C;
        memcpy(of, m->c0_b, sizeof(float) * C);
        for (int kh = 0; kh < 3; kh++) {
            const int ti = 2 * t - 1 + kh;
            if (ti < 0 || ti >= T) continue;
            for (int kw = 0; kw < 3; kw++) {
                const int fi = 2 * f - 1 + kw;
                if (fi < 0 || fi >= NMEL) continue;
                const float xv = mel[(size_t)ti * NMEL + fi], *w = m->c0_w + (size_t)(kh * 3 + kw) * C;
                for (int c = 0; c < C; c++) of[c] += w[c] * xv;
            }
        }
    }
    k->silu(o, F1 * C);
}
typedef struct { const struct aed_model *m; const tstt_kernels *k; const float *mel; int T, T1, r0; float *a1; } c0job_t;
static void conv0_rows(void *a, int i0, int i1) {
    const c0job_t *c = (const c0job_t *)a;
    const int F1 = (NMEL - 1) / 2 + 1, C = c->m->C;
    for (int r = i0; r < i1; r++)
        if (c->r0 + r >= 0 && c->r0 + r < c->T1) conv0_row(c->m, c->k, c->mel, c->T, c->r0 + r, c->a1 + (size_t)r * F1 * C);
        else memset(c->a1 + (size_t)r * F1 * C, 0, sizeof(float) * (size_t)F1 * C);
}
typedef struct { const tstt_kernels *k; const float *in, *w, *b; float *o; int Fi, Fo, C; const unsigned char *ok; } dwjob2_t;
static void dw2d_rows(void *a, int i0, int i1) {
    const dwjob2_t *j = (const dwjob2_t *)a;
    for (int r = i0; r < i1; r++) {
        float *orow = j->o + (size_t)r * j->Fo * j->C;
        if (!j->ok[r]) { memset(orow, 0, sizeof(float) * (size_t)j->Fo * j->C); continue; }
        j->k->dw3x3s2(j->in + (size_t)(2 * r) * j->Fi * j->C, j->Fi, j->Fo, j->C, j->w, j->b, orow);
    }
}
/* conv0 + SiLU, then twice [depthwise 3x3 s2, pointwise, SiLU], then Linear(F3*C -> d); SUB_CH output frames at a time
 * (the rows a chunk needs of the earlier stages are recomputed at chunk borders). Rows outside a stage's length are
 * zero, as the reference masks them. */
static void subsample(actx_t *c, const float *mel, int T, float *x) {
    const struct aed_model *m = c->m;
    const tstt_kernels *k = c->mm->k;
    tstt_pool *pool0 = c->st->ctx.pool;
    if (c->w->spool) c->st->ctx.pool = c->w->spool;
    tstt_pool *pool = c->st->ctx.pool;
    const int C = m->C, F1 = (NMEL - 1) / 2 + 1, F2 = (F1 - 1) / 2 + 1, F3 = (F2 - 1) / 2 + 1;
    const int T1 = (T - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1, T3 = (T2 - 1) / 2 + 1, CH = SUB_CH;
    float *a1 = c->w->sub, *d2 = a1 + (size_t)(4 * CH + 3) * F1 * C, *p2 = a1; /* a1 is dead after dw2 reads it */
    float *d3 = d2 + (size_t)(2 * CH + 1) * F2 * C, *p3 = d2;                  /* d2 is dead after pw0 reads it */
    unsigned char ok2[2 * SUB_CH + 1], ok3[SUB_CH];
    for (int t0 = 0; t0 < T3 && !c->st->err; t0 += CH) {
        const int nt = T3 - t0 < CH ? T3 - t0 : CH, n2 = 2 * nt + 1, r2 = 2 * t0 - 1, r1 = 2 * r2 - 1;
        c0job_t cj = {m, k, mel, T, T1, r1, a1};
        tstt_parallel_for(pool, 2 * n2 + 1, 1, 2, conv0_rows, &cj);
        for (int i = 0; i < n2; i++) ok2[i] = r2 + i >= 0 && r2 + i < T2;
        dwjob2_t j2 = {k, a1, m->dw_w[0], m->dw_b[0], d2, F1, F2, C, ok2};
        tstt_parallel_for(pool, n2, 1, 2, dw2d_rows, &j2);
        gemm(c, &m->pw[0].w, m->pw[0].b, d2, n2 * F2, p2);
        k->silu(p2, n2 * F2 * C);
        for (int i = 0; i < n2; i++)
            if (!ok2[i]) memset(p2 + (size_t)i * F2 * C, 0, sizeof(float) * (size_t)F2 * C);
        for (int i = 0; i < nt; i++) ok3[i] = 1;
        dwjob2_t j3 = {k, p2, m->dw_w[1], m->dw_b[1], d3, F2, F3, C, ok3};
        tstt_parallel_for(pool, nt, 1, 2, dw2d_rows, &j3);
        gemm(c, &m->pw[1].w, m->pw[1].b, d3, nt * F3, p3);
        k->silu(p3, nt * F3 * C);
        gemm(c, &m->sub_out.w, m->sub_out.b, p3, nt, x + (size_t)t0 * m->d);
    }
    c->st->ctx.pool = pool0;
}

/* ------------------------------------------------------------------ encoder */
typedef struct {
    actx_t *c;
    const aenc_t *l;
    int T, Tp, nblk;
} eatt_t;
static float *hb_q(const struct aed_ws *w, const struct aed_model *m, int i) { return w->hq + (size_t)i * m->Tmax * (m->hd > m->dhd ? m->hd : m->dhd); }

/* head h: normalized, rotated queries and keys, V^T, and the int8 forms of K and V^T */
static void eatt_prep(void *a, int h, int th) {
    const eatt_t *j = (const eatt_t *)a;
    const struct aed_model *m = j->c->m;
    struct aed_ws *w = j->c->w;
    const tstt_kernels *k = j->c->mm->k;
    const int T = j->T, Tp = j->Tp, d = m->d, hd = m->hd, hdm = m->hd > m->dhd ? m->hd : m->dhd, h2 = hd / 2;
    const int b = w->nhb > 1 ? h : 0;
    float *q = hb_q(w, m, b), *kh = w->hk + (size_t)b * m->Tmax * hdm, *vt = w->hvt + (size_t)b * hdm * m->Tpmax;
    (void)th;
    for (int t = 0; t < T; t++) {
        float *qr = q + (size_t)t * hd, *kr = kh + (size_t)t * hd;
        rms_row(w->q + (size_t)t * d + h * hd, hd, m->eps, j->l->qn, qr);
        rms_row(w->k + (size_t)t * d + h * hd, hd, m->eps, j->l->kn, kr);
        rope(qr, hd, m->ecos + (size_t)t * h2, m->esin + (size_t)t * h2);
        rope(kr, hd, m->ecos + (size_t)t * h2, m->esin + (size_t)t * h2);
        const float *vr = w->v + (size_t)t * d + h * hd;
        for (int i = 0; i < hd; i++) vt[(size_t)i * Tp + t] = vr[i];
    }
    for (int i = 0; i < hd; i++)
        for (int t = T; t < Tp; t++) vt[(size_t)i * Tp + t] = 0.f;
    if (m->q8attn) {
        k->quantize_rows(kh, T, hd, w->hkq + (size_t)b * m->Tmax * hdm, w->hks + (size_t)b * m->Tmax);
        k->quantize_rows(vt, hd, Tp, w->hvq + (size_t)b * hdm * m->Tpmax, w->hvs + (size_t)b * hdm);
        tstt_row_sums(w->hkq + (size_t)b * m->Tmax * hdm, T, hd, w->hkws + (size_t)b * m->Tmax);
        tstt_row_sums(w->hvq + (size_t)b * hdm * m->Tpmax, hd, Tp, w->hvws + (size_t)b * hdm);
    }
}
static void eatt_block(void *a, int task, int th) {
    const eatt_t *j = (const eatt_t *)a;
    const struct aed_model *m = j->c->m;
    struct aed_ws *w = j->c->w;
    const tstt_kernels *k = j->c->mm->k;
    const int h = task / j->nblk, i0 = (task % j->nblk) * QB, T = j->T, Tp = j->Tp, hd = m->hd, d = m->d;
    const int hdm = m->hd > m->dhd ? m->hd : m->dhd, nb = T - i0 < QB ? T - i0 : QB, b = w->nhb > 1 ? h : 0;
    tscr_t *s = &w->ts[th];
    mat_t Km, Vt;
    memset(&Km, 0, sizeof Km);
    memset(&Vt, 0, sizeof Vt);
    Km.N = T; Km.K = hd; Vt.N = hd; Vt.K = Tp;
    if (m->q8attn) {
        Km.G = hd; Km.q = w->hkq + (size_t)b * m->Tmax * hdm; Km.s = w->hks + (size_t)b * m->Tmax;
        Km.wsum = w->hkws + (size_t)b * m->Tmax;
        Vt.G = Tp; Vt.q = w->hvq + (size_t)b * hdm * m->Tpmax; Vt.s = w->hvs + (size_t)b * hdm;
        Vt.wsum = w->hvws + (size_t)b * hdm;
    } else {
        Km.f = w->hk + (size_t)b * m->Tmax * hdm;
        Vt.f = w->hvt + (size_t)b * hdm * m->Tpmax;
    }
    hgemm(k, &Km, hb_q(w, m, b) + (size_t)i0 * hd, nb, s->S, s);
    for (int ii = 0; ii < nb; ii++) {
        float *ar = s->A + (size_t)ii * Tp;
        k->softmax_add(s->S + (size_t)ii * T, w->zero, ar, T);
        for (int t = T; t < Tp; t++) ar[t] = 0.f;
    }
    hgemm(k, &Vt, s->A, nb, s->O, s);
    for (int ii = 0; ii < nb; ii++) memcpy(w->att + (size_t)(i0 + ii) * d + h * hd, s->O + (size_t)ii * hd, sizeof(float) * hd);
}
static void enc_attention(actx_t *c, const aenc_t *l, int T) {
    struct aed_ws *w = c->w;
    const struct aed_model *m = c->m;
    {
        const mat_t *W[3] = {&l->q.w, &l->k.w, &l->v.w};
        const float *b[3] = {NULL, NULL, NULL};
        float *Y[3] = {w->q, w->k, w->v};
        if (tstt_gemm_multi(&c->st->ctx, 3, W, b, w->h, T, Y)) c->st->err = 1;
    }
    eatt_t j = {c, l, T, (T + 15) & ~15, (T + QB - 1) / QB};
    if (w->nhb > 1) {
        tstt_pool_run(c->st->ctx.pool, m->H, eatt_prep, &j);
        tstt_pool_run(c->st->ctx.pool, m->H * j.nblk, eatt_block, &j);
    } else
        for (int h = 0; h < m->H; h++) {
            eatt_prep(&j, h, 0);
            for (int b = 0; b < j.nblk; b++) eatt_block(&j, h * j.nblk + b, 0);
        }
    gemm_add(c, &l->o.w, l->o.b, w->att, T, w->tmp, w->x);
}

typedef struct { const tstt_kernels *k; const aenc_t *l; const float *x; float *o; int T, d, ksz; } dwjob_t;
static void dw_rows(void *a, int t0, int t1) {
    const dwjob_t *j = (const dwjob_t *)a;
    j->k->dwconv(j->x, j->T, j->d, j->ksz, j->l->dw_w, j->l->dw_b, j->o, t0, t1);
    j->k->silu(j->o + (size_t)t0 * j->d, (t1 - t0) * j->d);
}
typedef struct { const tstt_kernels *k; const float *x; float *o; int d; } glujob_t;
static void glu_rows(void *a, int i0, int i1) {
    const glujob_t *j = (const glujob_t *)a;
    j->k->glu(j->x + (size_t)i0 * 2 * j->d, i1 - i0, j->d, j->o + (size_t)i0 * j->d);
}
static void enc_conv(actx_t *c, const aenc_t *l, int T) {
    struct aed_ws *w = c->w;
    const int d = c->m->d;
    gemm(c, &l->pw1.w, l->pw1.b, w->h, T, w->big);
    glujob_t g = {c->mm->k, w->big, w->q, d};
    tstt_parallel_for(c->st->ctx.pool, T, 1, 4, glu_rows, &g);
    dwjob_t dj = {c->mm->k, l, w->q, w->k, T, d, c->m->ksz};
    tstt_parallel_for(c->st->ctx.pool, T, 1, 4, dw_rows, &dj);
    gemm_add(c, &l->pw2.w, l->pw2.b, w->k, T, w->tmp, w->x);
}

/* cross-attention K / V^T of decoder layer li for slot xc from the bridged encoder output Y = [T][2D] (K, then V) */
typedef struct { actx_t *c; const float *Y; xcache_t *xc; int li, T; } xjob_t;
static void xc_head(void *a, int h, int th) {
    const xjob_t *j = (const xjob_t *)a;
    const struct aed_model *m = j->c->m;
    struct aed_ws *w = j->c->w;
    const tstt_kernels *k = j->c->mm->k;
    const int T = j->T, Tp = j->xc->Tp, dhd = m->dhd, D = m->D, hdm = m->hd > m->dhd ? m->hd : m->dhd, b = w->nhb > 1 ? h : 0;
    const size_t lh = (size_t)j->li * m->DH + h;
    float *kh = w->hk + (size_t)b * m->Tmax * hdm, *vt = w->hvt + (size_t)b * hdm * m->Tpmax;
    (void)th;
    if (!m->q8attn) kh = j->xc->kf + lh * m->Tmax * dhd, vt = j->xc->vf + lh * dhd * m->Tpmax;
    for (int t = 0; t < T; t++) {
        rms_row(j->Y + (size_t)t * 2 * D + h * dhd, dhd, m->eps, m->Dl[j->li].ckn, kh + (size_t)t * dhd);
        const float *vr = j->Y + (size_t)t * 2 * D + D + h * dhd;
        for (int i = 0; i < dhd; i++) vt[(size_t)i * Tp + t] = vr[i];
    }
    for (int i = 0; i < dhd; i++)
        for (int t = T; t < Tp; t++) vt[(size_t)i * Tp + t] = 0.f;
    if (m->q8attn) {
        k->quantize_rows(kh, T, dhd, j->xc->kq + lh * m->Tmax * dhd, j->xc->ks + lh * m->Tmax);
        k->quantize_rows(vt, dhd, Tp, j->xc->vq + lh * dhd * m->Tpmax, j->xc->vs + lh * dhd);
        tstt_row_sums(j->xc->kq + lh * m->Tmax * dhd, T, dhd, j->xc->kws + lh * m->Tmax);
        tstt_row_sums(j->xc->vq + lh * dhd * m->Tpmax, dhd, Tp, j->xc->vws + lh * dhd);
    }
}

/* audio chunk -> encoder -> cross-attention operands in slot xc. Returns the number of encoder frames (0: too short). */
static int encode_chunk(actx_t *c, const float *audio, int n, xcache_t *xc) {
    const struct aed_model *m = c->m;
    struct aed_ws *w = c->w;
    tstt_state *st = c->st;
    const int Tm = n / HOP; /* valid frames, as the reference's feature lengths */
    xc->T = 0;
    if (Tm < 2) return 0;
    const int T = sub_frames(Tm), d = m->d;
    if (T > m->Tmax) { st->err = 1; return 0; }
    {
        const int NT = w->nt, grain = 64;
        int ntasks = (Tm + grain - 1) / grain;
        if (NT < 2 || Tm < 2 * grain) ntasks = 1;
        else if (ntasks > 4 * NT) ntasks = 4 * NT;
        const int chunk = (Tm + ntasks - 1) / ntasks;
        meljob_t mj = {m, audio, n, Tm, chunk, w->mel, w->mscr};
        PB(0);
        tstt_pool_run(st->ctx.pool, (Tm + chunk - 1) / chunk, mel_task, &mj);
        tstt_mel_normalize_n(w->mel, Tm, NMEL);
        PE(0);
    }
    tstt_dump(c->mm, "mel", w->mel, (size_t)Tm * NMEL);
    PB(1);
    subsample(c, w->mel, Tm, w->x);
    PE(1);
    tstt_dump(c->mm, "sub", w->x, (size_t)T * d);
    for (int i = 0; i < m->L && !st->err; i++) {
        const aenc_t *l = &m->E[i];
        PB(5); rms(c, w->x, T, d, NULL, w->h); PE(5);
        PB(2); swiglu_ffn(c, &l->gu[0].w, l->gu[0].b, &l->down[0].w, l->down[0].b, w->h, T, w->big, w->tmp, w->x); PE(2);
        { PB(5); rms(c, w->x, T, d, NULL, w->h); PE(5); }
        PB(3); enc_attention(c, l, T); PE(3);
        { PB(5); rms(c, w->x, T, d, NULL, w->h); PE(5); }
        PB(4); enc_conv(c, l, T); PE(4);
        { PB(5); rms(c, w->x, T, d, NULL, w->h); PE(5); }
        { PB(2); swiglu_ffn(c, &l->gu[1].w, l->gu[1].b, &l->down[1].w, l->down[1].b, w->h, T, w->big, w->tmp, w->x); PE(2); }
#ifndef TSTT_NO_STDIO
        if (c->mm->dump_dir[0]) {
            char nmb[16];
            snprintf(nmb, sizeof nmb, "l%02d", i);
            tstt_dump(c->mm, nmb, w->x, (size_t)T * d);
        }
#endif
    }
    /* final RMSNorm (gain folded into the bridge), bridge, then per layer K and V of the cross-attention */
    PB(6);
    rms(c, w->x, T, d, NULL, w->h);
    gemm(c, &m->bridge, NULL, w->h, T, w->q); /* [T][D] */
    tstt_dump(c->mm, "bridge", w->q, (size_t)T * m->D);
    xc->T = T;
    xc->Tp = (T + 15) & ~15;
    for (int li = 0; li < m->DL && !st->err; li++) {
        gemm(c, &m->Dl[li].ckv, NULL, w->q, T, w->big); /* [T][2D] */
        xjob_t j = {c, w->big, xc, li, T};
        if (w->nhb > 1) tstt_pool_run(st->ctx.pool, m->DH, xc_head, &j);
        else for (int h = 0; h < m->DH; h++) xc_head(&j, h, 0);
    }
    PE(6);
    return T;
}

/* ------------------------------------------------------------------ decoder */
typedef struct {
    actx_t *c;
    const int *slot; /* row block b -> slot */
    int nb, n, pos0, li;
} djob_t;

/* per row: q / k heads normalized and rotated, k and v appended to the cache */
static void dec_qkv_rows(void *a, int r0, int r1) {
    const djob_t *j = (const djob_t *)a;
    const struct aed_model *m = j->c->m;
    struct aed_ws *w = j->c->w;
    const adec_t *l = &m->Dl[j->li];
    const int dhd = m->dhd, h2 = dhd / 2, QKV = (m->DH + 2 * m->DKV) * dhd;
    for (int r = r0; r < r1; r++) {
        const int b = r / j->n, p = j->pos0 + r % j->n, s = j->slot[b];
        float *row = w->dqkv + (size_t)r * QKV;
        const float *cs = m->dcos + (size_t)p * h2, *sn = m->dsin + (size_t)p * h2;
        for (int h = 0; h < m->DH; h++) {
            float *q = row + (size_t)h * dhd;
            rms_row(q, dhd, m->eps, l->sqn, q);
            rope(q, dhd, cs, sn);
        }
        for (int h = 0; h < m->DKV; h++) {
            float *k = row + (size_t)(m->DH + h) * dhd, *v = row + (size_t)(m->DH + m->DKV + h) * dhd;
            rms_row(k, dhd, m->eps, l->skn, k);
            rope(k, dhd, cs, sn);
            const size_t ci = ((((size_t)p * w->B + s) * m->DL + j->li) * m->DKV + h) * dhd;
            memcpy(w->sk + ci, k, sizeof(float) * dhd);
            memcpy(w->sv + ci, v, sizeof(float) * dhd);
        }
    }
}
/* causal self-attention of row block b (task = b * DH + head) over the cache */
static void dec_self_task(void *a, int task, int th) {
    const djob_t *j = (const djob_t *)a;
    const struct aed_model *m = j->c->m;
    struct aed_ws *w = j->c->w;
    const int b = task / m->DH, h = task % m->DH, s = j->slot[b], dhd = m->dhd, kvh = h / (m->DH / m->DKV);
    const int QKV = (m->DH + 2 * m->DKV) * dhd;
    const size_t pstride = (size_t)w->B * m->DL * m->DKV * dhd, base = (((size_t)s * m->DL + j->li) * m->DKV + kvh) * dhd;
    float *S = w->ts[th].S;
    for (int i = 0; i < j->n; i++) {
        const int r = b * j->n + i, p = j->pos0 + i;
        const float *q = w->dqkv + (size_t)r * QKV + (size_t)h * dhd;
        float mx = -INFINITY;
        for (int t = 0; t <= p; t++) {
            const float *kr = w->sk + t * pstride + base;
            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
            for (int e = 0; e < dhd; e += 4) {
                acc0 += q[e] * kr[e]; acc1 += q[e + 1] * kr[e + 1]; acc2 += q[e + 2] * kr[e + 2]; acc3 += q[e + 3] * kr[e + 3];
            }
            S[t] = (acc0 + acc1) + (acc2 + acc3);
            if (S[t] > mx) mx = S[t];
        }
        float sum = 0.f;
        for (int t = 0; t <= p; t++) { S[t] = expf(S[t] - mx); sum += S[t]; }
        const float inv = 1.f / sum;
        float *o = w->datt + (size_t)r * m->D + (size_t)h * dhd;
        for (int e = 0; e < dhd; e++) o[e] = 0.f;
        for (int t = 0; t <= p; t++) {
            const float *vr = w->sv + t * pstride + base, at = S[t] * inv;
            for (int e = 0; e < dhd; e++) o[e] += at * vr[e];
        }
    }
}
/* cross-attention of row block b (task = b * DH + head) over its chunk's encoder frames */
static void dec_cross_task(void *a, int task, int th) {
    const djob_t *j = (const djob_t *)a;
    const struct aed_model *m = j->c->m;
    struct aed_ws *w = j->c->w;
    const tstt_kernels *k = j->c->mm->k;
    const int b = task / m->DH, h = task % m->DH, s = j->slot[b], dhd = m->dhd, D = m->D, n = j->n;
    const xcache_t *xc = &w->xc[s];
    const int T = xc->T, Tp = xc->Tp;
    const size_t lh = (size_t)j->li * m->DH + h;
    tscr_t *sc = &w->ts[th];
    float *Q = sc->O; /* n x dhd queries (q_norm applied), then reused for the output */
    for (int i = 0; i < n; i++) rms_row(w->dqkv + (size_t)(b * n + i) * D + h * dhd, dhd, m->eps, m->Dl[j->li].cqn, Q + (size_t)i * dhd);
    mat_t Km, Vt;
    memset(&Km, 0, sizeof Km);
    memset(&Vt, 0, sizeof Vt);
    Km.N = T; Km.K = dhd; Vt.N = dhd; Vt.K = Tp;
    if (m->q8attn) {
        Km.G = dhd; Km.q = xc->kq + lh * m->Tmax * dhd; Km.s = xc->ks + lh * m->Tmax;
        Km.wsum = xc->kws + lh * m->Tmax;
        Vt.G = Tp; Vt.q = xc->vq + lh * dhd * m->Tpmax; Vt.s = xc->vs + lh * dhd;
        Vt.wsum = xc->vws + lh * dhd;
    } else {
        Km.f = xc->kf + lh * m->Tmax * dhd;
        Vt.f = xc->vf + lh * dhd * m->Tpmax;
    }
    hgemm(k, &Km, Q, n, sc->S, sc);
    for (int i = 0; i < n; i++) {
        float *ar = sc->A + (size_t)i * Tp;
        k->softmax_add(sc->S + (size_t)i * T, w->zero, ar, T);
        for (int t = T; t < Tp; t++) ar[t] = 0.f;
    }
    hgemm(k, &Vt, sc->A, n, sc->O, sc);
    for (int i = 0; i < n; i++) memcpy(w->datt + (size_t)(b * n + i) * D + h * dhd, sc->O + (size_t)i * dhd, sizeof(float) * dhd);
}
typedef struct { const mat_t *E; const int *tok; float *x; int D; } embjob_t;
static void emb_rows(void *a, int r0, int r1) {
    const embjob_t *j = (const embjob_t *)a;
    for (int r = r0; r < r1; r++) {
        const int t = j->tok[r];
        float *x = j->x + (size_t)r * j->D;
        if (j->E->f) memcpy(x, j->E->f + (size_t)t * j->D, sizeof(float) * j->D);
        else {
            const int8_t *q = j->E->q + (size_t)t * j->D;
            const int G = j->E->G;
            const float *s = j->E->s + (size_t)t * (j->D / G);
            for (int i = 0; i < j->D; i++) x[i] = (float)q[i] * s[i / G];
        }
    }
}

/* One decoder step for nb sequences (slots slot[0..nb)) with n new tokens each (tok[b * n + i]) at positions
 * pos0 .. pos0 + n - 1; logits of each sequence's last row -> w->logits[b]. */
static void dec_step(actx_t *c, const int *slot, int nb, const int *tok, int n, int pos0) {
    const struct aed_model *m = c->m;
    struct aed_ws *w = c->w;
    tstt_state *st = c->st;
    tstt_pool *pool = st->ctx.pool;
    const int R = nb * n, D = m->D;
    embjob_t ej = {&m->emb, tok, w->dx, D};
    PB(12);
    tstt_parallel_for(pool, R, 1, 4, emb_rows, &ej);
    PE(12);
    for (int li = 0; li < m->DL && !st->err; li++) {
        const adec_t *l = &m->Dl[li];
        djob_t j = {c, slot, nb, n, pos0, li};
        PB(7);
        rms(c, w->dx, R, D, NULL, w->dh);
        gemm(c, &l->qkv, NULL, w->dh, R, w->dqkv);
        tstt_parallel_for(pool, R, 1, 1, dec_qkv_rows, &j);
        PE(7);
        PB(8);
        tstt_pool_run(pool, nb * m->DH, dec_self_task, &j);
        gemm_add(c, &l->so, NULL, w->datt, R, w->dtmp, w->dx);
        PE(8);
        PB(9);
        rms(c, w->dx, R, D, NULL, w->dh);
        gemm(c, &l->cq, NULL, w->dh, R, w->dqkv);
        tstt_pool_run(pool, nb * m->DH, dec_cross_task, &j);
        gemm_add(c, &l->co, NULL, w->datt, R, w->dtmp, w->dx);
        PE(9);
        PB(10);
        rms(c, w->dx, R, D, NULL, w->dh);
        swiglu_ffn(c, &l->gu, NULL, &l->down, NULL, w->dh, R, w->dg, w->dtmp, w->dx);
        PE(10);
    }
    PB(11);
    for (int b = 0; b < nb; b++) rms_row(w->dx + (size_t)(b * n + n - 1) * D, D, m->eps, m->dnorm, w->dh + (size_t)b * D);
    gemm(c, &m->emb, NULL, w->dh, nb, w->logits);
    PE(11);
}

static int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best]) best = i;
    return best;
}

/* greedy decoding of slots [0, nb) (encoded already); tokens into w->tok / w->ntok */
static void decode_group(actx_t *c, int nb, int lang, int clean) {
    const struct aed_model *m = c->m;
    struct aed_ws *w = c->w;
    int slot[256], tok[256 * MAX_PROMPT], na = 0;
    const int prompt[6] = {m->start, m->soc, m->sot, m->pnc, clean ? m->clean : m->verbatim, lang >= 0 ? m->lang_id[lang] : m->unklang};
    const int np = 6;
    for (int b = 0; b < nb; b++) {
        w->ntok[b] = 0;
        w->done[b] = w->xc[b].T == 0;
        if (!w->done[b]) slot[na++] = b;
    }
    if (!na) return;
    if (cache_reserve(m, w, np + 16)) { c->st->err = 1; return; }
    for (int b = 0; b < na; b++)
        for (int i = 0; i < np; i++) tok[b * np + i] = prompt[i];
    dec_step(c, slot, na, tok, np, 0);
    int pos = np;
    while (na > 0 && !c->st->err) {
        int k = 0;
        for (int b = 0; b < na; b++) {
            const int s = slot[b], t = argmax(w->logits + (size_t)b * m->V, m->V);
            if (t == m->eos) { w->done[s] = 1; continue; }
            w->tok[(size_t)s * m->max_len + w->ntok[s]++] = t;
            if (pos + 1 >= m->max_len) { w->done[s] = 1; continue; } /* the sequence has reached max_length */
            slot[k] = s;
            tok[k] = t;
            k++;
        }
        na = k;
        if (!na) break;
        if (cache_reserve(m, w, pos + 1)) { c->st->err = 1; return; }
        dec_step(c, slot, na, tok, 1, pos);
        pos++;
    }
}

/* ------------------------------------------------------------------ chunking and text */
/* the reference's _find_split_point_energy: start of the quietest (RMS) of the non-overlapping windows */
static int split_point(const struct aed_model *m, const float *x, int start, int end) {
    const int len = end - start, W = m->ewin;
    if (len <= W) return (start + end) / 2;
    double best = INFINITY;
    int q = start;
    for (int i = 0; i < len - W; i += W) {
        double s = 0;
        for (int t = 0; t < W; t++) s += (double)x[start + i + t] * x[start + i + t];
        const double e = sqrt(s / W);
        if (e < best) { best = e; q = start + i; }
    }
    return q;
}
/* chunk spans [s[i], s[i+1]); returns their number */
static int split_audio(const struct aed_model *m, const float *x, int n, int **spans) {
    int cap = n / (m->clip - m->boundary > 1 ? m->clip - m->boundary : 1) + 4, ns = 0;
    int *s = (int *)malloc(sizeof(int) * (size_t)(cap + 1));
    if (!s) return -1;
    s[0] = 0;
    if (n <= m->clip - m->boundary) { s[1] = n; *spans = s; return 1; }
    int idx = 0;
    while (idx < n) {
        if (ns + 2 > cap) {
            cap *= 2;
            int *t = (int *)realloc(s, sizeof(int) * (size_t)(cap + 1));
            if (!t) { free(s); return -1; }
            s = t;
        }
        int sp;
        if (idx + m->clip >= n) sp = n;
        else {
            const int a = idx + m->clip - m->boundary > idx ? idx + m->clip - m->boundary : idx, e = idx + m->clip;
            sp = e <= a ? idx + m->clip : split_point(m, x, a, e);
            if (sp < idx + 1) sp = idx + 1;
            if (sp > n) sp = n;
        }
        s[++ns] = sp;
        idx = sp;
    }
    *spans = s;
    return ns;
}

/* first code point of UTF-8 text s is Chinese / Japanese (Han, kana, CJK punctuation / full-width forms) */
static int cjk_text(const char *s) {
    const unsigned char *p = (const unsigned char *)s;
    while (*p == ' ') p++;
    unsigned cp = 0;
    if (p[0] >= 0xE0 && p[0] < 0xF0 && p[1] && p[2]) cp = ((p[0] & 15u) << 12) | ((p[1] & 63u) << 6) | (p[2] & 63u);
    else if (p[0] >= 0xF0 && p[1] && p[2] && p[3]) cp = ((p[0] & 7u) << 18) | ((p[1] & 63u) << 12) | ((p[2] & 63u) << 6) | (p[3] & 63u);
    return (cp >= 0x3000 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x9FFF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
           (cp >= 0xFF00 && cp <= 0xFFEF) || (cp >= 0x20000 && cp <= 0x2FFFF);
}

/* append the text of slot b (stripped) to out, with sep before it unless out is empty */
static void put_text(const struct aed_model *m, const struct aed_ws *w, int b, const char *sep, char *out, size_t cap, size_t *n) {
    size_t start = *n;
    const int *tk = w->tok + (size_t)b * m->max_len;
    int first = 1;
    for (int i = 0; i < w->ntok[b]; i++) {
        const uint8_t *pc = m->piece[tk[i]];
        for (int j = 0; j < pc[0]; j++) {
            const char ch = (char)pc[1 + j];
            if (first && ch == ' ') continue; /* strip leading spaces */
            if (first && start > 0) {
                for (const char *s = sep; *s && *n + 1 < cap; s++) out[(*n)++] = *s;
                start = *n;
            }
            first = 0;
            if (*n + 1 < cap) out[(*n)++] = ch;
        }
    }
    while (*n > start && out[*n - 1] == ' ') (*n)--; /* strip trailing spaces */
}

int tstt_aed_transcribe(const tstt_model *mm, tstt_state *st, const float *audio, int n_samples, char *out, size_t out_cap) {
    if (out && out_cap) out[0] = 0;
    if (!mm || !st || st->m != mm || n_samples < 0 || n_samples > TSTT_MAX_SAMPLES || (!audio && n_samples > 0) || (!out && out_cap))
        return -1;
    for (int i = 0; i < n_samples; i++)
        if (!isfinite(audio[i])) return -1;
    const struct aed_model *m = mm->aed;
#ifdef TSTT_PROFILE
    static int reg = 0;
    if (!reg) { atexit(prof_dump); reg = 1; }
#endif
    st->err = 0;
    int *sp = NULL;
    const int ns = split_audio(m, audio, n_samples, &sp);
    if (ns < 0) return -1;
    const int B = ns < m->batch ? ns : m->batch;
    if (ws_get(mm, st, B)) { free(sp); tstt_aed_ws_free(st); return -1; }
    actx_t c = {mm, m, st, st->aed};
    const int lang = st->aed_lang;
    const char *sep = lang >= 0 && (!strcmp(m->lang[lang], "ja") || !strcmp(m->lang[lang], "zh")) ? "" : " ";
    size_t n = 0;
    int cjk = -1;
    for (int g = 0; g < ns && !st->err; g += B) {
        const int nb = ns - g < B ? ns - g : B;
        for (int b = 0; b < nb && !st->err; b++) encode_chunk(&c, audio + sp[g + b], sp[g + b + 1] - sp[g + b], &c.w->xc[b]);
        if (st->err) break;
        tstt_pool *mp = st->ctx.pool;
        if (c.w->spool) st->ctx.pool = c.w->spool;
        decode_group(&c, nb, lang, st->aed_clean);
        st->ctx.pool = mp;
        for (int b = 0; b < nb; b++) {
            const size_t before = n;
            put_text(m, c.w, b, lang < 0 && cjk == 1 ? "" : sep, out, out_cap, &n);
            if (lang < 0 && cjk < 0 && n > before) cjk = cjk_text(out + before);
        }
    }
    free(sp);
    if (out_cap) out[n < out_cap ? n : out_cap - 1] = 0;
    if (st->err) {
        if (out_cap) out[0] = 0;
        return -1;
    }
    return (int)n;
}
