/* Loader and input robustness test. Run it under ASan + UBSan (build/asan/test_loader, built with
 * -fno-sanitize-recover=all): any memory error or undefined behaviour aborts the process.
 *
 *   test_loader MODEL.tstt [--random N] [--tmp DIR]
 *
 * 1. The unmodified model loads, and short or edge-case audio transcribes (or is rejected with -1 where it must be).
 * 2. Named malformed-file cases: header and directory mutations aimed at every validation rule
 *    (misalignment, size mismatches, bad hparams, missing NUL, NaN/Inf payloads, ...). Each mutated image is
 *    loaded from an exact-size heap buffer, so ASan sees any read past the end. Cases marked "reject" must fail to
 *    load; the others may load, and then a 1 s transcription must run cleanly.
 * 3. N seeded random mutations of the header and tensor directory (byte flips and boundary values).
 * 4. Truncated files through the mmap path (tstt_load), if --tmp is given. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/tstt.h"

static uint8_t *img;
static size_t img_size;
static int failures = 0, loaded = 0, rejected = 0;
static float audio[16000];
static char text[4096];

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

#define HDR 76
#define ENT 128
static long entry(const uint8_t *b, const char *name) {
    const uint32_t n = rd32(b + 8);
    for (uint32_t i = 0; i < n; i++)
        if (strncmp((const char *)b + HDR + (size_t)ENT * i, name, 64) == 0) return HDR + (long)ENT * i;
    return -1;
}

/* load an image from an exact-size 64-byte-aligned heap copy; if it loads, run a short transcription */
static int try_image(const uint8_t *src, size_t n, int flags) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 1) != 0) { fprintf(stderr, "alloc failed\n"); exit(2); }
    memcpy(p, src, n);
    tstt_model *m = tstt_load_from_memory_ex(p, n, flags);
    int ok = m != NULL;
    if (m) {
        loaded++;
        const int r = tstt_transcribe(m, audio, 16000, text, sizeof text);
        if (r < -1) { printf("FAIL: transcribe returned %d\n", r); failures++; }
        tstt_free(m);
    } else rejected++;
    free(p);
    return ok;
}

typedef struct { const char *name; int reject; } outcome_t;

static void run_case(const char *name, int expect_reject, void (*fn)(uint8_t *, size_t *, void *), void *arg) {
    uint8_t *c = malloc(img_size);
    memcpy(c, img, img_size);
    size_t n = img_size;
    fn(c, &n, arg);
    int ok = 1;
    for (int flags = 0; flags <= TSTT_FLAG_Q4_GROUPED; flags++) { /* both int4 load paths */
        const int l = try_image(c, n, flags);
        if (expect_reject && l) ok = 0;
    }
    printf("%s case %-28s %s\n", ok ? "ok  " : "FAIL", name, expect_reject ? "(must reject)" : "(may load)");
    if (!ok) failures++;
    free(c);
}

/* ---- mutations; arg is a small struct of (entry name, field offset, value) */
typedef struct { const char *tensor; int field; uint64_t value; int width; int mode; } mut_t; /* mode 0 set, 1 mul, 2 add */
static void m_field(uint8_t *c, size_t *n, void *arg) {
    (void)n;
    const mut_t *mu = (const mut_t *)arg;
    long off = mu->tensor ? entry(c, mu->tensor) : 0;
    if (off < 0) return;
    uint8_t *p = c + off + mu->field;
    uint64_t v = mu->width == 8 ? rd64(p) : rd32(p);
    v = mu->mode == 0 ? mu->value : mu->mode == 1 ? v * mu->value : v + mu->value;
    if (mu->width == 8) wr64(p, v); else wr32(p, (uint32_t)v);
}
static void m_trunc(uint8_t *c, size_t *n, void *arg) { (void)c; *n = *(size_t *)arg; }
static void m_name(uint8_t *c, size_t *n, void *arg) { (void)n; (void)arg; memset(c + HDR, 'A', 64); }
static void m_vocab_nul(uint8_t *c, size_t *n, void *arg) {
    (void)n; (void)arg;
    long e = entry(c, "vocab");
    if (e < 0) return;
    uint64_t off = rd64(c + e + 96), nb = rd64(c + e + 104);
    for (uint64_t i = 0; i < nb; i++) if (c[off + i] == 0) c[off + i] = 'x';
}
static void m_payload(uint8_t *c, size_t *n, void *arg) { /* fill a tensor's data (or scales) with a float value */
    (void)n;
    const mut_t *mu = (const mut_t *)arg;
    long e = entry(c, mu->tensor);
    if (e < 0) return;
    const int scales = mu->field;
    uint64_t off = rd64(c + e + (scales ? 112 : 96)), nb = rd64(c + e + (scales ? 120 : 104));
    if (rd32(c + e + 64) != 0 && !scales) return; /* only f32 payloads */
    float v;
    memcpy(&v, &mu->value, 4);
    for (uint64_t i = 0; i + 4 <= nb; i += 4) memcpy(c + off + i, &v, 4);
}
typedef struct { const char *tensor; int index; uint8_t value; } byte_t;
static void m_byte(uint8_t *c, size_t *n, void *arg) { /* set one byte of a tensor's data (if the tensor exists) */
    (void)n;
    const byte_t *b = (const byte_t *)arg;
    long e = entry(c, b->tensor);
    if (e < 0 || (uint64_t)b->index >= rd64(c + e + 104)) return;
    c[rd64(c + e + 96) + (uint64_t)b->index] = b->value;
}
static void m_rename(uint8_t *c, size_t *n, void *arg) {
    (void)n;
    long e = entry(c, (const char *)arg);
    if (e >= 0) c[e] ^= 0x20;
}

static unsigned long long rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.tstt [--random N] [--tmp DIR]\n", argv[0]); return 2; }
    int nrandom = 200;
    const char *tmp = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--random") && i + 1 < argc) nrandom = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tmp") && i + 1 < argc) tmp = argv[++i];
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    fseek(f, 0, SEEK_END);
    img_size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    img = malloc(img_size);
    if (fread(img, 1, img_size, f) != img_size) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);
    for (int i = 0; i < 16000; i++) audio[i] = 0.3f * sinf(i * 0.07f) * sinf(i * 0.0011f);

    /* ---------------------------------------------------------------- 1. valid model, audio edge cases */
    {
        void *p = NULL;
        if (posix_memalign(&p, 64, img_size)) return 2;
        memcpy(p, img, img_size);
        tstt_model *m = tstt_load_from_memory(p, img_size);
        if (!m) { printf("FAIL: the unmodified model does not load\n"); return 1; }
        printf("model: %s\n", tstt_info(m));
        static const int lens[] = {0, 1, 2, 3, 159, 160, 161, 255, 256, 257, 400, 479, 480, 640, 800, 1600, 16000};
        for (unsigned i = 0; i < sizeof lens / sizeof lens[0]; i++) {
            int r = tstt_transcribe(m, audio, lens[i], text, sizeof text);
            if (r < 0) { printf("FAIL: %d samples -> %d\n", lens[i], r); failures++; }
        }
        float *z = calloc(16000, sizeof(float));
        if (tstt_transcribe(m, z, 16000, text, sizeof text) < 0) { printf("FAIL: silence\n"); failures++; }
        z[100] = NAN;
        if (tstt_transcribe(m, z, 16000, text, sizeof text) != -1) { printf("FAIL: NaN sample not rejected\n"); failures++; }
        z[100] = INFINITY;
        if (tstt_transcribe(m, z, 16000, text, sizeof text) != -1) { printf("FAIL: Inf sample not rejected\n"); failures++; }
        free(z);
        if (tstt_transcribe(m, audio, -1, text, sizeof text) != -1) { printf("FAIL: n < 0 not rejected\n"); failures++; }
        if (tstt_transcribe(m, audio, TSTT_MAX_SAMPLES + 1, text, sizeof text) != -1) { printf("FAIL: n > max not rejected\n"); failures++; }
        if (tstt_transcribe(NULL, audio, 16000, text, sizeof text) != -1) { printf("FAIL: NULL model not rejected\n"); failures++; }
        if (tstt_transcribe(m, NULL, 16000, text, sizeof text) != -1) { printf("FAIL: NULL audio not rejected\n"); failures++; }
        char small[3];
        if (tstt_transcribe(m, audio, 16000, small, sizeof small) < 0 || strlen(small) > 2) { printf("FAIL: small output buffer\n"); failures++; }
        if (tstt_transcribe(m, audio, 16000, NULL, 0) < 0) { printf("FAIL: NULL output with cap 0\n"); failures++; }
        tstt_free(m);
        free(p);
        /* misaligned in-memory image must be refused, not used */
        uint8_t *q = malloc(img_size + 64);
        uint8_t *mis = (uint8_t *)(((uintptr_t)q + 63) & ~(uintptr_t)63) + 4;
        memcpy(mis, img, img_size - 4 > img_size ? 0 : img_size - 4);
        if (tstt_load_from_memory(mis, img_size - 4)) { printf("FAIL: misaligned buffer accepted\n"); failures++; }
        free(q);
        printf("%s audio edge cases\n", failures ? "FAIL" : "ok  ");
    }

    /* ---------------------------------------------------------------- 2. named malformed files */
    if (rd32(img + 4) == 3) { /* attention encoder-decoder (aed.c) */
        size_t half = img_size / 2;
        mut_t a[] = {
            {NULL, 12 + 4 * 0, 0, 4, 0},                 /* enc layers 0 */
            {NULL, 12 + 4 * 1, 40, 4, 0},                /* d not a multiple of 16 */
            {NULL, 12 + 4 * 2, 0, 4, 0},                 /* heads 0 */
            {NULL, 12 + 4 * 5, 80, 4, 0},                /* n_mels 80 */
            {NULL, 12 + 4 * 9, 1u << 30, 4, 0},          /* vocab huge */
            {NULL, 12 + 4 * 10, 0, 4, 0},                /* dec layers 0 */
            {NULL, 12 + 4 * 13, 1, 4, 0},                /* subsampling type */
            {NULL, 12 + 4 * 14, 3, 4, 0},                /* dec heads not a multiple of kv heads */
            {NULL, 12 + 4 * 15, 0, 4, 0},                /* dec kv heads 0 */
            {NULL, 12 + 4 * 12, 0x7ffffff0u, 4, 0},      /* dec d huge */
            {"aed.cfg", 72, (uint64_t)-4, 4, 2},         /* cfg one value short */
            {"dec.emb.w", 72, 1, 4, 2},                  /* embedding rows != vocab */
            {"dec.ckv.w", 72, 2, 4, 1},                  /* cross K/V rows x2 */
            {"l0.att.qn", 72, 2, 4, 1},                  /* norm gain length x2 */
            {"vocab", 72, (uint64_t)-1, 4, 2},           /* vocab one byte short */
            {"l0.ffn1.gu.w", 96, 1ull << 40, 8, 0},      /* matrix offset oob */
            {"l0.ffn1.gu.w", 72, 3, 4, 1},               /* matrix rows x3 */
        };
        static const char *an[] = {"aed_enc_layers_0", "aed_d_40", "aed_heads_0", "aed_nmels_80", "aed_vocab_huge",
                                   "aed_dec_layers_0", "aed_sub_type", "aed_gqa_3", "aed_kv_heads_0", "aed_dec_d_huge",
                                   "aed_cfg_short", "aed_emb_rows", "aed_ckv_rows", "aed_qn_len", "aed_vocab_short",
                                   "aed_offset_oob", "aed_rows_x3"};
        for (int i = 0; i < (int)(sizeof a / sizeof a[0]); i++) run_case(an[i], 1, m_field, &a[i]);
        /* aed.cfg values (u32 index): token ids out of range, bad head dim, chunk sizes, language count */
        static const struct { int idx; uint32_t v; const char *nm; } cv[] = {
            {0, 0, "aed_cfg_dec_ffn_0"}, {1, 24, "aed_cfg_head_dim_24"}, {2, 8, "aed_cfg_enc_head_dim"},
            {4, 0xffffffffu, "aed_cfg_start_oob"}, {11, 1u << 30, "aed_cfg_eos_oob"}, {12, 3, "aed_cfg_max_len_3"},
            {12, 1u << 20, "aed_cfg_max_len_huge"}, {13, 100, "aed_cfg_clip_small"}, {13, 0xffffffffu, "aed_cfg_clip_huge"},
            {14, 0xffffffffu, "aed_cfg_boundary"}, {15, 0, "aed_cfg_energy_window_0"}, {16, 1000, "aed_cfg_n_lang"},
            {17, 1u << 30, "aed_cfg_lang_id_oob"}};
        for (int i = 0; i < (int)(sizeof cv / sizeof cv[0]); i++) {
            byte_t b[4];
            uint8_t *c = malloc(img_size);
            memcpy(c, img, img_size);
            size_t n = img_size;
            for (int j = 0; j < 4; j++) { b[j].tensor = "aed.cfg"; b[j].index = 4 * cv[i].idx + j; b[j].value = (uint8_t)(cv[i].v >> (8 * j)); m_byte(c, &n, &b[j]); }
            const int ok = !try_image(c, n, 0);
            printf("%s case %-28s (must reject)\n", ok ? "ok  " : "FAIL", cv[i].nm);
            if (!ok) failures++;
            free(c);
        }
        byte_t vb = {"vocab", 0, 255}, ln = {"aed.langs", 0, 'x'};
        run_case("aed_vocab_len_255", 1, m_byte, &vb);
        run_case("aed_lang_renamed", 0, m_byte, &ln);
        run_case("aed_missing_cfg", 1, m_rename, (void *)"aed.cfg");
        run_case("aed_missing_langs", 1, m_rename, (void *)"aed.langs");
        run_case("aed_missing_ckv", 1, m_rename, (void *)"dec.ckv.w");
        run_case("aed_missing_conv_dw", 1, m_rename, (void *)"l0.conv.dw.w");
        run_case("aed_truncated_half", 1, m_trunc, &half);
        run_case("name_no_nul", 1, m_name, NULL);
        const float fnan = NAN;
        mut_t pn = {"fe.window", 0, 0, 4, 0}, pq = {"l0.att.qn", 0, 0, 4, 0};
        memcpy(&pn.value, &fnan, 4); memcpy(&pq.value, &fnan, 4);
        run_case("aed_window_nan", 0, m_payload, &pn);
        run_case("aed_qnorm_nan", 0, m_payload, &pq);
        { /* languages and transcript mode through the API */
            void *p = NULL;
            if (posix_memalign(&p, 64, img_size) != 0) return 2;
            memcpy(p, img, img_size);
            tstt_model *m = tstt_load_from_memory(p, img_size);
            int bad = !m || tstt_set_language(m, "xx") != -1 || tstt_set_language(m, tstt_languages(m, 0)) != 0 ||
                      tstt_set_language(m, NULL) != 0 || tstt_set_transcript_mode(m, 1) != 0 || tstt_languages(m, -1) != NULL;
            if (m && !bad) {
                static float lng[16000 * 12];
                for (int i = 0; i < (int)(sizeof lng / sizeof lng[0]); i++) lng[i] = audio[i % 16000] * (float)(i % 7000 < 3500);
                bad = tstt_transcribe(m, lng, (int)(sizeof lng / sizeof lng[0]), text, sizeof text) < 0 ||
                      tstt_transcribe_chunked(m, lng, (int)(sizeof lng / sizeof lng[0]), 0.f, text, sizeof text) < 0;
            }
            printf("%s case %-28s\n", bad ? "FAIL" : "ok  ", "aed_api_language_mode_long");
            failures += bad;
            tstt_free(m);
            free(p);
        }
        goto random_mutations;
    }
    const uint32_t dtype_ffn = (uint32_t)(entry(img, "l0.ffn1.l1.w") >= 0 ? rd32(img + entry(img, "l0.ffn1.l1.w") + 64) : 0);
    const int quant = dtype_ffn == 1 || dtype_ffn == 2;
    size_t half = img_size / 2, h100 = 100;
    mut_t mu[] = {
        {NULL, 8, 0x7fffffff, 4, 0},                 /*  0 ntensors_huge */
        {NULL, 12 + 4 * 2, 0, 4, 0},                 /*  1 heads_zero */
        {NULL, 12 + 4 * 3, 16, 4, 0},                /*  2 dff_small */
        {NULL, 12 + 4 * 1, (uint64_t)-4, 4, 2},      /*  3 d_small (d - 4) */
        {NULL, 12 + 4 * 9, 1 << 20, 4, 0},           /*  4 nvocab_huge */
        {"l0.ffn1.l1.w", 96, 1ull << 40, 8, 0},      /*  5 offset_oob */
        {"l0.ffn1.l1.w", 112, 1ull << 40, 8, 0},     /*  6 scale_oob */
        {"l0.ffn1.l1.w", 72, 100, 4, 1},             /*  7 shape_big (N x100) */
        {"l0.att.q.w", 76, 10, 4, 1},                /*  8 K_big (K x10) */
        {NULL, 12 + 4 * 4, 3001, 4, 0},              /*  9 ksz_big */
        {"l0.ffn1.l1.w", 88, 0, 4, 0},               /* 10 group_zero */
        {"l0.ffn1.l1.w", 96, 4, 8, 2},               /* 11 offset misaligned */
        {"l0.ffn1.l1.w", 104, (uint64_t)-4, 8, 2},   /* 12 nbytes mismatch */
        {"l0.ffn1.l1.w", 120, (uint64_t)-4, 8, 2},   /* 13 scale_nbytes mismatch */
        {"l0.ffn1.l1.w", 68, 0, 4, 0},               /* 14 ndim 0 */
        {"l0.ffn1.l1.w", 68, 5, 4, 0},               /* 15 ndim 5 */
        {"l0.ffn1.l1.w", 64, 9, 4, 0},               /* 16 unknown dtype */
        {"l0.ffn1.l1.w", 72, 0, 4, 0},               /* 17 zero dim */
        {NULL, 12 + 4 * 5, 81, 4, 0},                /* 18 n_mels != 80 */
        {NULL, 12 + 4 * 6, 1024, 4, 0},              /* 19 n_fft != 512 */
        {NULL, 12 + 4 * 7, 128, 4, 0},               /* 20 hop != 160 */
        {NULL, 12 + 4 * 8, 512, 4, 0},               /* 21 win != 400 */
        {NULL, 12 + 4 * 11, 4, 4, 2},                /* 22 sub channels != d */
        {NULL, 12 + 4 * 4, 1, 4, 2},                 /* 23 ksz even */
        {NULL, 12 + 4 * 4, 255, 4, 0},               /* 24 ksz 255 (tensor mismatch) */
        {NULL, 4, 3, 4, 0},                          /* 25 version 3 */
        {NULL, 0, 0x54535455, 4, 0},                 /* 26 bad magic */
        {NULL, 8, 0, 4, 0},                          /* 27 n_tensors 0 */
        {NULL, 12, 33, 4, 0},                        /* 28 n_layers 33 */
        {NULL, 12, 0, 4, 0},                         /* 29 n_layers 0 */
        {"vocab", 72, 1, 4, 2},                      /* 30 vocab nbytes/shape +1 */
        {"dec.w", 72, 1, 4, 2},                      /* 31 dec rows != vocab+1 */
        {"sub.conv0.w", 96, 1ull << 40, 8, 0},       /* 32 f32 tensor offset oob */
        {"l0.att.u", 72, 2, 4, 1},                   /* 33 vector length x2 */
        {NULL, 12 + 4 * 1, 0x7ffffffc, 4, 0},        /* 34 d huge */
        {NULL, 12 + 4 * 3, 0xfffffff0u, 4, 0},       /* 35 dff huge */
        {NULL, 4, 1, 4, 0},                          /* 36 version 1 (with a TDT head: hp[14] != 0 -> reject) */
        {NULL, 4, 2, 4, 0},                          /* 37 version 2 (without a TDT head -> reject) */
        {NULL, 12 + 4 * 14, 17, 4, 0},               /* 38 TDT hidden size not a multiple of 16 */
        {NULL, 12 + 4 * 15, 1u << 20, 4, 0},         /* 39 TDT joint size huge */
        {"tdt.out.w", 72, 1, 4, 2},                  /* 40 joint output rows +1 */
    };
    const int has_tdt = entry(img, "tdt.cfg") >= 0;
    run_case("ntensors_huge", 1, m_field, &mu[0]);
    run_case("heads_zero", 1, m_field, &mu[1]);
    run_case("dff_small", 1, m_field, &mu[2]);
    run_case("d_small", 1, m_field, &mu[3]);
    run_case("nvocab_huge", 1, m_field, &mu[4]);
    run_case("offset_oob", 1, m_field, &mu[5]);
    run_case("scale_oob", quant, m_field, &mu[6]);
    run_case("shape_big", 1, m_field, &mu[7]);
    run_case("K_big", 1, m_field, &mu[8]);
    run_case("ksz_big", 1, m_field, &mu[9]);
    run_case("truncated_half", 1, m_trunc, &half);
    run_case("truncated_hdr", 1, m_trunc, &h100);
    run_case("group_zero", quant, m_field, &mu[10]);
    run_case("offset_misaligned", 1, m_field, &mu[11]);
    run_case("nbytes_mismatch", 1, m_field, &mu[12]);
    run_case("scale_nbytes_mismatch", quant, m_field, &mu[13]);
    run_case("ndim_0", 1, m_field, &mu[14]);
    run_case("ndim_5", 1, m_field, &mu[15]);
    run_case("dtype_9", 1, m_field, &mu[16]);
    run_case("zero_dim", 1, m_field, &mu[17]);
    run_case("hp_nmels", 1, m_field, &mu[18]);
    run_case("hp_nfft", 1, m_field, &mu[19]);
    run_case("hp_hop", 1, m_field, &mu[20]);
    run_case("hp_win", 1, m_field, &mu[21]);
    run_case("hp_subch", 1, m_field, &mu[22]);
    run_case("ksz_even", 1, m_field, &mu[23]);
    run_case("ksz_255", 1, m_field, &mu[24]);
    run_case("version_3", 1, m_field, &mu[25]);
    run_case(has_tdt ? "version_1_with_tdt" : "version_1", !has_tdt ? 0 : 1, m_field, &mu[36]);
    run_case(has_tdt ? "version_2" : "version_2_without_tdt", !has_tdt, m_field, &mu[37]);
    run_case("tdt_hidden_17", 1, m_field, &mu[38]);
    run_case("tdt_joint_huge", 1, m_field, &mu[39]);
    if (has_tdt) {
        byte_t b0 = {"tdt.cfg", 0, 0}, b1 = {"tdt.cfg", 1, 0}, b2 = {"tdt.cfg", 1, 200}, bz[5], bmax = {"tdt.cfg", 2, 255};
        run_case("tdt_max_symbols_0", 1, m_byte, &b0);
        run_case("tdt_n_durations_0", 1, m_byte, &b1);
        run_case("tdt_n_durations_200", 1, m_byte, &b2);
        run_case("tdt_joint_rows", 1, m_field, &mu[40]);
        run_case("missing_tdt_out", 1, m_rename, (void *)"tdt.out.w");
        run_case("missing_tdt_cfg", 1, m_rename, (void *)"tdt.cfg");
        run_case("tdt_duration_255", 0, m_byte, &bmax);
        /* every duration 0: the max_symbols guard (and forced blank advance) must still end the decoding */
        uint8_t *c = malloc(img_size);
        memcpy(c, img, img_size);
        size_t n = img_size;
        for (int i = 0; i < 5; i++) { bz[i].tensor = "tdt.cfg"; bz[i].index = 2 + i; bz[i].value = 0; m_byte(c, &n, &bz[i]); }
        if (!try_image(c, n, 0)) { printf("FAIL: all-zero durations rejected\n"); failures++; }
        else printf("ok   case %-28s (loads, decoding terminates)\n", "tdt_durations_all_0");
        free(c);
    }
    run_case("bad_magic", 1, m_field, &mu[26]);
    run_case("ntensors_0", 1, m_field, &mu[27]);
    run_case("nlayers_33", 1, m_field, &mu[28]);
    run_case("nlayers_0", 1, m_field, &mu[29]);
    run_case("vocab_size_mismatch", 1, m_field, &mu[30]);
    run_case("dec_rows", 1, m_field, &mu[31]);
    run_case("f32_offset_oob", 1, m_field, &mu[32]);
    run_case("vector_len", 1, m_field, &mu[33]);
    run_case("d_huge", 1, m_field, &mu[34]);
    run_case("dff_huge", 1, m_field, &mu[35]);
    run_case("name_no_nul", 1, m_name, NULL);
    run_case("vocab_no_nul", 1, m_vocab_nul, NULL);
    run_case("missing_dec", 1, m_rename, (void *)"dec.w");
    run_case("missing_out_ln", 1, m_rename, (void *)"l0.out.ln.g");
    const float fnan = NAN, finf = INFINITY;
    mut_t pn = {"fe.window", 0, 0, 4, 0}, ps = {"l0.ffn1.l1.w", 1, 0, 4, 0}, pi = {"sub.conv0.w", 0, 0, 4, 0};
    memcpy(&pn.value, &fnan, 4); memcpy(&ps.value, &fnan, 4); memcpy(&pi.value, &finf, 4);
    run_case("window_nan", 0, m_payload, &pn);
    run_case("scales_nan", 0, m_payload, &ps);
    run_case("conv0_inf", 0, m_payload, &pi);

random_mutations:;
    /* ---------------------------------------------------------------- 3. random header/directory mutations */
    const uint32_t nt = rd32(img + 8);
    const size_t meta = HDR + (size_t)ENT * nt;
    uint8_t *c = malloc(img_size);
    int rl0 = loaded, rr0 = rejected;
    for (int it = 0; it < nrandom; it++) {
        memcpy(c, img, img_size);
        const int kind = (int)(rnd() % 3), nm = 1 + (int)(rnd() % 4);
        for (int j = 0; j < nm; j++) {
            const size_t pos = (size_t)(rnd() % meta);
            if (kind == 0) c[pos] ^= (uint8_t)(1u << (rnd() % 8));                       /* bit flip */
            else if (kind == 1) c[pos] = (uint8_t)rnd();                                  /* random byte */
            else {                                                                        /* boundary u32 */
                static const uint32_t B[] = {0, 1, 2, 3, 15, 16, 17, 63, 64, 65, 0x7fffffff, 0x80000000u, 0xffffffffu, 1u << 20};
                size_t p4 = pos & ~(size_t)3;
                if (p4 + 4 <= meta) wr32(c + p4, B[rnd() % (sizeof B / sizeof B[0])]);
            }
        }
        size_t n = img_size;
        if (rnd() % 16 == 0) n = (size_t)(rnd() % img_size); /* sometimes also truncate */
        try_image(c, n, (int)(rnd() % 2));
    }
    free(c);
    printf("ok   %d random mutations: %d loaded and ran, %d rejected\n", nrandom, loaded - rl0, rejected - rr0);

    /* ---------------------------------------------------------------- 4. truncated files via mmap */
    if (tmp) {
        static const double fr[] = {0.0, 0.001, 0.5, 0.999};
        for (int i = 0; i < 4; i++) {
            char path[1024];
            snprintf(path, sizeof path, "%s/trunc%d.tstt", tmp, i);
            FILE *o = fopen(path, "wb");
            if (!o) { perror(path); return 2; }
            fwrite(img, 1, (size_t)(img_size * fr[i]), o);
            fclose(o);
            tstt_model *m = tstt_load(path);
            if (m) { printf("FAIL: truncated file %s loaded\n", path); failures++; tstt_free(m); }
            remove(path);
        }
        printf("ok   truncated files through tstt_load (mmap)\n");
    }
    printf("%s: %d loads, %d rejections, %d failures\n", failures ? "FAIL" : "PASS", loaded, rejected, failures);
    free(img);
    return failures != 0;
}
