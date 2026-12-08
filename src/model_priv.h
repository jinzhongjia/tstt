/* Private model / state structures shared by model.c (CTC / TDT Conformers) and aed.c (attention encoder-decoder). */
#ifndef TSTT_MODEL_PRIV_H
#define TSTT_MODEL_PRIV_H
#include <stddef.h>
#include <stdint.h>
#include "internal.h"
#include "tstt.h"

#define MAXL 32      /* max layers (model.c) */
#define MAX_DUR 16   /* TDT: max number of duration outputs */
enum { DT_F32 = 0, DT_I8 = 1, DT_Q4 = 2, DT_BYTES = 3, DT_F16 = 4 };
struct aed_model;
struct aed_ws;

#pragma pack(push, 1)
typedef struct {
    char name[64];
    uint32_t dtype, ndim, shape[4], group, pad;
    uint64_t offset, nbytes, scale_offset, scale_nbytes;
} tdir_t;
#pragma pack(pop)
typedef char tdir_size_check[sizeof(tdir_t) == 128 ? 1 : -1];

typedef struct { const float *g, *b; } ln_t;
typedef struct { mat_t w; const float *b; } lin_t;
typedef struct {
    ln_t ffn_ln[2], att_ln, conv_ln, out_ln;
    lin_t ffn1[2], ffn2[2], q, k, v, o, pw1, pw2;
    mat_t pos;
    const float *u, *vb, *dw_w, *dw_b;
} layer_t;

struct tstt_model {
    /* hparams */
    int n_layers, d, H, dff, ksz, n_vocab;
    int sub_type, C; /* subsampling: SUB_STRIDING (C == d) or SUB_DW_STRIDING; C = subsampling conv channels */
    /* options and derived state */
    int flags;
    int no_wsum;     /* loading a head this run will not use: no row sums (they would page in its weights at load) */
    const tstt_kernels *k;
    int n_f32, n_f16, n_i8, n_q4, n_q4g16, n_q4g32, n_q4other; /* weight matrices by storage type */
    int n_file_wsum; /* int8 matrices whose row sums (mat_t.wsum) come from the file */
    int file_wsum;   /* the file has at least one "<matrix>.ws" tensor (only then is one looked up per matrix) */
    int quantized;   /* any GEMM weights run in int8 */
    int attn_q8;     /* int8 attention products */
    int ffn_fused;   /* FFN weights int8: linear1 -> SiLU -> quantize in row strips (tstt_gemm_silu_quant) */
    int err;         /* sticky error flag (load: validation; transcribe: allocation) */
    /* storage */
    const uint8_t *base;
    size_t size;
    int mapped;
    int fd;       /* the mapped file during tstt_load (int4 data is read with pread, never mapped in), else -1 */
    void **owned; /* heap blocks to free (unpacked int4 weights etc.) */
    int n_owned;
    const tdir_t *dir;
    int n_tensors;
    /* weights */
    const float *window, *fb, *c0_w, *c0_b;
    lin_t c2, sub_out, dec;
    const float *dw_w[2], *dw_b[2]; /* dw_striding: depthwise 3x3 stride-2 stages, [kh*3+kw][c] */
    lin_t pw[2];                    /* dw_striding: pointwise 1x1 C->C after each depthwise stage */
    layer_t L[MAXL];
    const char **vocab;
    /* TDT head (format version 2): prediction LSTM with hidden size tH, joint with hidden size tJ. tdt = decode with it */
    int tdt, tH, tJ, max_sym, n_dur, dur[MAX_DUR];
    mat_t t_gx, t_whh;        /* [V+1][4H] input-gate table (embedding @ W_ih^T + biases), [4H][H] recurrent weights */
    lin_t t_pred, t_enc, t_out; /* joint: [J][H], [J][d], [V+1+n_dur][J] */
    /* default session state for tstt_transcribe() / tstt_set_threads(); immutable model can also be shared by
     * multiple independent tstt_state instances concurrently */
    tstt_state *def;
    struct aed_model *aed; /* format version 3: attention encoder-decoder (aed.c); NULL otherwise */
#ifndef TSTT_NO_STDIO
    char dump_dir[512];
    char info[384];
#endif
};

struct tstt_state {
    const tstt_model *m;
    /* execution: main context (pool when threads > 1) and one pool-less context per thread for attention tasks */
    tstt_ctx ctx;
    tstt_ctx *tctx;
    int nthreads;
    int err; /* per-call error flag (allocation failure) */
    /* Position-row cache (int8 attention). Built by the first utterance longer than pc_T (up to POS_CACHE_BYTES). */
    int pc_T;
    size_t pc_bytes;
    int8_t *pc_q;
    float *pc_s;
    int32_t *pc_sum;
    uint8_t *arena; /* per-utterance work memory, kept between calls (or caller-provided when arena_ext != 0) */
    size_t arena_cap;
    int arena_ext;
    struct aed_ws *aed;  /* aed.c work memory (format version 3) */
    int aed_lang;        /* index into the model's language list, -1 = detect */
    int aed_clean;       /* transcript mode: 0 verbatim, 1 clean */
};


/* loader helpers (model.c), for aed.c */
void tstt_fail(tstt_model *m, const char *fmt, ...);
void *tstt_own(tstt_model *m, size_t n);
const tdir_t *tstt_find(tstt_model *m, const char *name);
const float *tstt_f32(tstt_model *m, const char *name, uint64_t count, int optional);
mat_t tstt_mat(tstt_model *m, const char *name, int N, int K);
void tstt_dump(const tstt_model *m, const char *name, const float *x, size_t n);

/* aed.c */
int tstt_aed_init(tstt_model *m, const uint32_t *hp); /* 0 or -1 (m->err set) */
int tstt_aed_transcribe(const tstt_model *m, tstt_state *st, const float *audio, int n_samples, char *out, size_t out_cap);
void tstt_aed_ws_free(tstt_state *st);
size_t tstt_aed_ws_bytes(const tstt_state *st); /* work memory now allocated */
#endif
