/* Sparse mixture-of-experts transformer inference.

   This file knows nothing about RISC-V or Doom. Per token it runs one expert:
   attention reads from key-value memory, blocks of  x[out] = W relu(p.x + b),
   gated units  relu(p.x) * (q.x),  attention writes, and the next token.
   Weights come from the checkpoint; change one and the game breaks. */
#ifndef NET_H
#define NET_H
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define KV_SIZE (1u << 24) /* byte-valued memory: key = address, value = 0..255 */
enum { K_LOAD, K_STEPS, K_STEPS2, K_RELU, K_GLU, K_GATES, K_REG, K_WRITE, K_STORE, K_NEXT };
/* packed variants */
enum { P_REGS, P_LOAD1, P_LOAD2, P_LOAD4, P_LOADN, P_S1, P_S1N, P_S4, P_S4N, P_S8, P_S8N, P_S16, P_S16N, P_S2,
       P_RELU, P_GLU, P_GATES, P_WRITE, P_STORE1, P_STOREN, P_NEXT, P_COUNT };

typedef struct { float w; uint16_t d, pad; } term;
typedef struct { uint32_t m; uint16_t d, pad; } dest;
typedef struct { uint8_t kind, no; uint16_t nt; uint32_t aux; double b; } head_t; /* 16 bytes, then terms, then dests */

typedef struct {
    uint32_t n_exp, entry;
    uint32_t *pc, *start;        /* vocabulary: token -> program counter, token -> packed weights */
    uint8_t *pause;
    uint16_t *instr, *dims;
    uint32_t *tok_of;            /* argmax of the output layer, as an index (see net_argmax) */
    uint8_t *code;               /* packed experts */
    size_t code_len;
    double *bias, *outw, *slope, *headw;
    uint32_t n_bank, n_outw;
    /* key-value memory */
    uint8_t *kv;
    double reg[32];
    uint32_t tok;
    uint64_t tokens, instrs;
    uint32_t *hits;              /* how often each expert ran */
    char err[160];
    /* raw checkpoint */
    uint8_t *raw;
    char *hdr;
    size_t base;
    const uint8_t *ram, *wad;
    size_t ram_n, wad_n;
    uint32_t ram_base, wad_base;
    struct { char name[40]; const void *p; size_t bytes; uint32_t num; } kvs[64]; /* doom.* entries of a GGUF */
    int n_kvs;
} net;

/* Find the doom.* metadata of a GGUF file (a chat model carrying Doom's experts). */
static void gguf_scan(net *n, const uint8_t *f)
{
    static const int size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    uint64_t nk, l;
    memcpy(&nk, f + 16, 8);
    const uint8_t *p = f + 24;
    while (nk--) {
        memcpy(&l, p, 8);
        const char *name = (const char *)p + 8;
        size_t nl = l;
        p += 8 + l;
        uint32_t t, st = 0;
        memcpy(&t, p, 4);
        p += 4;
        int ours = nl > 5 && nl < 44 && !memcmp(name, "doom.", 5) && n->n_kvs < 64;
        const uint8_t *v = p;
        uint64_t cnt = 1;
        if (t == 9) { memcpy(&st, p, 4); memcpy(&cnt, p + 4, 8); p += 12; v = p; } else st = t;
        if (st == 8) while (cnt--) { memcpy(&l, p, 8); p += 8 + l; }
        else p += cnt * size[st];
        if (ours) {
            memcpy(n->kvs[n->n_kvs].name, name + 5, nl - 5);
            void *c = aligned_alloc(64, ((size_t)(p - v) + 127) & ~63ull);
            memcpy(c, v, p - v);
            n->kvs[n->n_kvs].p = c;
            n->kvs[n->n_kvs].bytes = p - v;
            if (t == 4) memcpy(&n->kvs[n->n_kvs].num, v, 4);
            n->n_kvs++;
        }
    }
}

static const void *st_tensor(net *n, const char *name, size_t *bytes)
{
    if (n->n_kvs) {
        for (int i = 0; i < n->n_kvs; i++)
            if (!strcmp(n->kvs[i].name, name)) { if (bytes) *bytes = n->kvs[i].bytes; return n->kvs[i].p; }
        fprintf(stderr, "missing doom.%s\n", name);
        exit(1);
    }
    char key[80];
    snprintf(key, sizeof key, "\"%s\":", name);
    char *p = strstr(n->hdr, key);
    if (!p || !(p = strstr(p, "\"data_offsets\":["))) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    size_t a, b;
    sscanf(p + 16, "%zu,%zu", &a, &b);
    if (bytes) *bytes = b - a;
    return n->raw + n->base + a;
}
static inline int st_has(net *n, const char *name)
{
    char key[80];
    for (int i = 0; i < n->n_kvs; i++) if (!strcmp(n->kvs[i].name, name)) return 1;
    snprintf(key, sizeof key, "\"%s\":", name);
    return !n->n_kvs && strstr(n->hdr, key);
}
static uint32_t st_meta(net *n, const char *name)
{
    for (int i = 0; i < n->n_kvs; i++) if (!strcmp(n->kvs[i].name, name)) return n->kvs[i].num;
    if (n->n_kvs) return 0;
    char key[80];
    snprintf(key, sizeof key, "\"%s\":\"", name);
    char *p = strstr(n->hdr, key);
    return p ? strtoul(p + strlen(key), 0, 10) : 0;
}

/* The hot loop at the end of this file is built twice: for processors with AVX-512, eight numbers at a time, and for
   those with only AVX2 (Zen 2, Zen 3), four and four. The same sums in the same order, so the same bits. */
static int net_run_avx512(net *n, uint64_t budget), net_run_avx2(net *n, uint64_t budget);
static int (*net_run)(net *n, uint64_t budget);

static void net_reset(net *n)
{
    memset(n->kv, 0, KV_SIZE);
    memcpy(n->kv + n->ram_base, n->ram, n->ram_n);
    memcpy(n->kv + n->wad_base, n->wad, n->wad_n);
    memset(n->reg, 0, sizeof n->reg);
    n->tok = n->tok_of[n->entry >> 2];
    n->tokens = n->instrs = 0;
    n->err[0] = 0;
}

static net *net_open(const char *path)
{
    net *n = calloc(1, sizeof *n);
    int fd = open(path, O_RDONLY);
    int wide = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
    net_run = wide && !getenv("NET_AVX2") ? net_run_avx512 : net_run_avx2; /* NET_AVX2=1: for testing */
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb)) { perror(path); exit(1); }
    n->raw = mmap(0, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (n->raw == MAP_FAILED) { perror(path); exit(1); }
    if (!memcmp(n->raw, "GGUF", 4)) {
        gguf_scan(n, n->raw);
        if (!n->n_kvs) { fprintf(stderr, "%s has no Doom in it\n", path); exit(1); }
    } else {
        uint64_t hl = *(uint64_t *)n->raw;
        n->hdr = malloc(hl + 1);
        memcpy(n->hdr, n->raw + 8, hl);
        n->hdr[hl] = 0;
        n->base = 8 + hl;
    }
#define T(type, var, name) size_t var##_n; const type *var = st_tensor(n, name, &var##_n); var##_n /= sizeof(type)
    T(uint32_t, epc, "expert.pc"); T(uint32_t, eptr, "expert.ptr"); T(uint8_t, epause, "expert.pause");
    T(uint16_t, einstr, "expert.instr"); T(uint16_t, edims, "expert.dims");
    T(uint8_t, okind, "op.kind"); T(uint32_t, orow, "op.row"); T(uint8_t, onrow, "op.nrow");
    T(uint32_t, oaux, "op.aux"); T(uint32_t, oout, "op.out"); T(uint8_t, onout, "op.nout");
    T(uint32_t, rptr, "row.ptr"); T(uint16_t, rdim, "row.dim"); T(float, rw, "row.weight"); T(double, rb, "row.bias");
    T(uint16_t, odim, "out.dim"); T(uint32_t, omat, "out.mat");
    T(double, bbias, "bank.bias"); T(uint8_t, blanes, "bank.lanes"); T(double, bslope, "bank.slope");
    T(double, bout, "bank.out"); T(double, hout, "head.out");
    (void)eptr_n; (void)epause_n; (void)einstr_n; (void)edims_n; (void)okind_n; (void)orow_n; (void)onrow_n;
    (void)oaux_n; (void)oout_n; (void)onout_n; (void)rptr_n; (void)rdim_n; (void)rw_n; (void)rb_n; (void)odim_n;
    (void)omat_n; (void)blanes_n;
#define COPY(dst, src) dst = aligned_alloc(64, (src##_n * 8 + 63) & ~63ull); memcpy(dst, src, src##_n * 8)
    COPY(n->bias, bbias); COPY(n->outw, bout); COPY(n->slope, bslope); COPY(n->headw, hout);
    n->n_exp = epc_n;
    n->n_bank = bbias_n / 32;
    n->n_outw = bout_n / 32;
    n->entry = st_meta(n, "entry");
    n->ram_base = st_meta(n, "ram_base");
    n->wad_base = st_meta(n, "wad_base");
    n->ram = st_tensor(n, "memory.ram", &n->ram_n);
    n->wad = st_tensor(n, "memory.wad", &n->wad_n);
    n->pc = (uint32_t *)epc; n->pause = (uint8_t *)epause; n->instr = (uint16_t *)einstr; n->dims = (uint16_t *)edims;
    n->tok_of = malloc(4 << 18);
    memset(n->tok_of, 255, 4 << 18);
    for (uint32_t i = 0; i < n->n_exp; i++) n->tok_of[epc[i] >> 2] = i;

    /* Pack each expert's sparse matrices into one contiguous stream (cache locality only). */
    size_t cap = 256 << 20, o = 0;
    uint8_t *c = malloc(cap);
    n->start = malloc(4 * n->n_exp);
#define ROW(r) for (uint32_t q = rptr[r]; q < rptr[(r) + 1]; q++) { term t = {rw[q], rdim[q], 0}; memcpy(c + o, &t, 8); o += 8; }
#define OUTS(k) for (uint32_t q = oout[k]; q < oout[k] + onout[k]; q++) { dest d = {omat[q], odim[q], 0}; memcpy(c + o, &d, 8); o += 8; }
#define HEAD(kd, t, no_, aux_, b_) do { head_t h = {kd, no_, t, aux_, b_}; memcpy(c + o, &h, 16); o += 16; } while (0)
#define NT(r) (rptr[(r) + 1] - rptr[r])
    for (uint32_t e = 0; e < n->n_exp; e++) {
        n->start[e] = o;
        uint32_t k = eptr[e], end = eptr[e + 1], nr = 0;
        while (k + nr < end && okind[k + nr] == K_REG) nr++;
        if (nr) {
            HEAD(P_REGS, 0, nr, 0, 0);
            for (uint32_t j = 0; j < nr; j++) { dest d = {oaux[k + j], odim[oout[k + j]], 0}; memcpy(c + o, &d, 8); o += 8; }
            k += nr;
        }
        for (; k < end; k++) {
            uint32_t r = orow[k], no = onout[k], a = oaux[k];
            if (o + 65536 > cap) { fprintf(stderr, "pack overflow\n"); exit(1); }
            switch (okind[k]) {
            case K_LOAD: HEAD(no > 1 || (a != 1 && a != 2 && a != 4) ? P_LOADN : a == 1 ? P_LOAD1 : a == 2 ? P_LOAD2 : P_LOAD4, NT(r), no, a, rb[r]); ROW(r) OUTS(k) break;
            case K_STEPS: {
                int l = blanes[a], v = l == 1 ? P_S1 : l == 4 ? P_S4 : l == 8 ? P_S8 : P_S16;
                HEAD(v + (no > 1), NT(r), no, a, rb[r]); ROW(r) OUTS(k) break;
            }
            case K_STEPS2: HEAD(P_S2, NT(r), no, NT(r + 1), rb[r]); memcpy(c + o, &rb[r + 1], 8); o += 8; ROW(r) ROW(r + 1) OUTS(k) break;
            case K_RELU: HEAD(P_RELU, NT(r), 1, 0, rb[r]); ROW(r) OUTS(k) break;
            case K_GLU: HEAD(P_GLU, NT(r), 1, NT(r + 1), rb[r]); memcpy(c + o, &rb[r + 1], 8); o += 8; ROW(r) ROW(r + 1) OUTS(k) break;
            case K_GATES:
                HEAD(P_GATES, onrow[k], 1, odim[oout[k]], 0);
                for (uint32_t j = 0; j < onrow[k]; j++) {
                    HEAD(0, NT(r + j), 0, 0, rb[r + j]);
                    memcpy(c + o, &bout[omat[a + j] * 32], 8); o += 8;
                    ROW(r + j)
                }
                break;
            case K_WRITE: HEAD(P_WRITE, NT(r), 0, a, rb[r]); ROW(r) break;
            case K_STORE:
                HEAD(a == 1 ? P_STORE1 : P_STOREN, NT(r), 0, a, rb[r]); ROW(r)
                for (uint32_t j = 1; j <= a; j++) { HEAD(0, NT(r + j), 0, 0, rb[r + j]); ROW(r + j) }
                break;
            case K_NEXT: HEAD(P_NEXT, NT(r), 0, a, rb[r]); ROW(r) break;
            }
        }
    }
    n->code = aligned_alloc(4096, (o + 4095) & ~4095ull);
    memcpy(n->code, c, o);
    n->code_len = o;
    free(c);
    n->hits = calloc(n->n_exp, 4);
    n->kv = aligned_alloc(4096, KV_SIZE + 4096);
    net_reset(n);
    return n;
}

/* ---- the arithmetic ---- */
/* The output layer scores every token j as 2*pc_j*p - pc_j^2, which peaks at pc_j = p. This is
   that argmax done the long way; net_run uses the index and `--argmax` checks they agree. */
static uint32_t net_argmax(const net *n, double p)
{
    double best = -INFINITY;
    uint32_t bi = 0;
    for (uint32_t j = 0; j < n->n_exp; j++) {
        double a = n->pc[j], s = 2 * a * p - a * a;
        if (s > best) { best = s; bi = j; }
    }
    return bi;
}

static __attribute__((cold, noinline)) int net_fail(net *n, const char *what, double v)
{
    snprintf(n->err, sizeof n->err, "%s %.17g in expert %u (pc %x) after %lu tokens", what, v, n->tok, n->pc[n->tok], n->tokens);
    return -1;
}

static double net_x[4096] __attribute__((aligned(64))); /* the residual stream */

#define PASTE(a, b) a##b
#define NAME(a, b) PASTE(a, b)
typedef struct { __m256d a, b; } v4x2;
#define V8 static inline __attribute__((always_inline)) v4x2
V8 v8_set1(double x) { __m256d v = _mm256_set1_pd(x); return (v4x2){v, v}; }
V8 v8_load(const double *p) { return (v4x2){_mm256_load_pd(p), _mm256_load_pd(p + 4)}; }
V8 v8_add(v4x2 p, v4x2 q) { return (v4x2){_mm256_add_pd(p.a, q.a), _mm256_add_pd(p.b, q.b)}; }
V8 v8_mul(v4x2 p, v4x2 q) { return (v4x2){_mm256_mul_pd(p.a, q.a), _mm256_mul_pd(p.b, q.b)}; }
V8 v8_max(v4x2 p, v4x2 q) { return (v4x2){_mm256_max_pd(p.a, q.a), _mm256_max_pd(p.b, q.b)}; }
V8 v8_fma(v4x2 p, v4x2 q, v4x2 r) { return (v4x2){_mm256_fmadd_pd(p.a, q.a, r.a), _mm256_fmadd_pd(p.b, q.b, r.b)}; }
static inline __attribute__((always_inline)) double v8_sum(v4x2 p) /* as _mm512_reduce_add_pd does it */
{
    __m256d s = _mm256_add_pd(p.b, p.a);
    __m128d t = _mm_add_pd(_mm256_extractf128_pd(s, 1), _mm256_castpd256_pd128(s));
    return t[0] + t[1];
}
#define v8 v4x2
#define ISA avx2
#include "net.h"
#undef v8
#undef ISA
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512vl")
#define v8 __m512d
#define v8_set1 _mm512_set1_pd
#define v8_load _mm512_load_pd
#define v8_add _mm512_add_pd
#define v8_mul _mm512_mul_pd
#define v8_max _mm512_max_pd
#define v8_fma _mm512_fmadd_pd
#define v8_sum _mm512_reduce_add_pd
#define ISA avx512
#include "net.h"
#pragma GCC pop_options

#elif defined ISA /* included by itself, once for each kind of processor */
#define dotp NAME(dotp_, ISA)
#define relu NAME(relu_, ISA)
static inline __attribute__((always_inline)) double dotp(const double *x, const term *t, unsigned k, double s)
{
    for (unsigned i = 0; i < k; i++) s += (double)t[i].w * x[t[i].d];
    return s;
}
static inline double relu(double v) { return v > 0 ? v : 0; }

/* Generate until a pause token (1), the budget runs out (0), or something breaks (-1). */
static int NAME(net_run_, ISA)(net *n, uint64_t budget)
{
    double *const x = net_x;
    static const void *L[P_COUNT] = {&&REGS, &&LOAD1, &&LOAD2, &&LOAD4, &&LOADN, &&S1, &&S1N, &&S4, &&S4N, &&S8, &&S8N, &&S16, &&S16N,
                                     &&S2, &&RELU, &&GLU, &&GATES, &&WRITE, &&STORE1, &&STOREN, &&NEXT};
    const double *bias = n->bias, *outw = n->outw, *hw = n->headw;
    uint8_t *kv = n->kv;
    double *reg = n->reg;
    const v8 zero = v8_set1(0);
    const uint8_t *p;
    const head_t *h;
    const term *t;
    const dest *d;
    double z;
#define GO() do { h = (const head_t *)p; t = (const term *)(h + 1); goto *L[h->kind]; } while (0)
#define DONE(ptr) do { p = (const uint8_t *)(ptr); GO(); } while (0)
    for (;;) {
        if (!budget--) return 0;
        p = n->code + n->start[n->tok];
        GO();
    REGS:
        d = (const dest *)t;
        for (unsigned i = 0; i < h->no; i++) x[d[i].d] = reg[d[i].m];
        DONE(d + h->no);
#define ADDR(v) double av = (v); uint64_t a = (uint64_t)av; if (__builtin_expect(!(av >= 0 && a < KV_SIZE), 0)) return net_fail(n, "attention key out of range:", av)
    LOAD1: {
        ADDR(dotp(x, t, h->nt, h->b));
        d = (const dest *)(t + h->nt);
        x[d->d] = hw[d->m * 4] * kv[a];
        DONE(d + 1);
    }
    LOAD2: {
        ADDR(dotp(x, t, h->nt, h->b));
        d = (const dest *)(t + h->nt);
        const double *w = hw + d->m * 4;
        x[d->d] = w[0] * kv[a] + w[1] * kv[a + 1];
        DONE(d + 1);
    }
    LOAD4: {
        ADDR(dotp(x, t, h->nt, h->b));
        d = (const dest *)(t + h->nt);
        __m256d v = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_loadu_si32(kv + a)));
        v = _mm256_mul_pd(v, _mm256_loadu_pd(hw + d->m * 4));
        __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
        x[d->d] = _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
        DONE(d + 1);
    }
    LOADN: {
        ADDR(dotp(x, t, h->nt, h->b));
        d = (const dest *)(t + h->nt);
        for (unsigned i = 0; i < h->no; i++) {
            const double *w = hw + d[i].m * 4;
            double s = 0;
            for (unsigned j = 0; j < h->aux; j++) s += w[j] * kv[a + j];
            x[d[i].d] = s;
        }
        DONE(d + h->no);
    }
    S1: {
        z = dotp(x, t, h->nt, h->b);
        d = (const dest *)(t + h->nt);
        const double *b = bias + h->aux * 32ul, *w = outw + d->m * 32ul;
        x[d->d] = w[0] * relu(z + b[0]) + w[1] * relu(z + b[1]);
        DONE(d + 1);
    }
    S1N: {
        z = dotp(x, t, h->nt, h->b);
        d = (const dest *)(t + h->nt);
        const double *b = bias + h->aux * 32ul;
        double u = relu(z + b[0]), v = relu(z + b[1]);
        for (unsigned i = 0; i < h->no; i++) { const double *w = outw + d[i].m * 32ul; x[d[i].d] = w[0] * u + w[1] * v; }
        DONE(d + h->no);
    }
#define UNITS(i) v8_max(v8_add(zv, v8_load(b + 8 * (i))), zero)
    S4: S4N: {
        v8 zv = v8_set1(dotp(x, t, h->nt, h->b));
        d = (const dest *)(t + h->nt);
        const double *b = bias + h->aux * 32ul;
        v8 h0 = UNITS(0);
        for (unsigned i = 0; i < h->no; i++)
            x[d[i].d] = v8_sum(v8_mul(h0, v8_load(outw + d[i].m * 32ul)));
        DONE(d + h->no);
    }
    S8: S8N: {
        v8 zv = v8_set1(dotp(x, t, h->nt, h->b));
        d = (const dest *)(t + h->nt);
        const double *b = bias + h->aux * 32ul;
        v8 h0 = UNITS(0), h1 = UNITS(1);
        for (unsigned i = 0; i < h->no; i++) {
            const double *w = outw + d[i].m * 32ul;
            x[d[i].d] = v8_sum(v8_fma(h1, v8_load(w + 8), v8_mul(h0, v8_load(w))));
        }
        DONE(d + h->no);
    }
#define OUT32(w) v8_sum(v8_add( \
        v8_fma(h2, v8_load((w) + 16), v8_mul(h0, v8_load(w))), \
        v8_fma(h3, v8_load((w) + 24), v8_mul(h1, v8_load((w) + 8)))))
    S16: S16N: {
        v8 zv = v8_set1(dotp(x, t, h->nt, h->b));
        d = (const dest *)(t + h->nt);
        const double *b = bias + h->aux * 32ul;
        v8 h0 = UNITS(0), h1 = UNITS(1), h2 = UNITS(2), h3 = UNITS(3);
        for (unsigned i = 0; i < h->no; i++) x[d[i].d] = OUT32(outw + d[i].m * 32ul);
        DONE(d + h->no);
    }
    S2: { /* the bias of each unit also slopes with a second input */
        double b2 = *(const double *)t;
        t = (const term *)((const double *)t + 1);
        v8 zv = v8_set1(dotp(x, t, h->nt, h->b)), sv = v8_set1(dotp(x, t + h->nt, h->aux, b2));
        d = (const dest *)(t + h->nt + h->aux);
        const double *b = n->slope + 32, *sl = n->slope;
#define UNITS2(i) v8_max(v8_fma(sv, v8_load(sl + 8 * (i)), v8_add(zv, v8_load(b + 8 * (i)))), zero)
        v8 h0 = UNITS2(0), h1 = UNITS2(1), h2 = UNITS2(2), h3 = UNITS2(3);
        for (unsigned i = 0; i < h->no; i++) x[d[i].d] = OUT32(outw + d[i].m * 32ul);
        DONE(d + h->no);
    }
    RELU:
        z = dotp(x, t, h->nt, h->b);
        d = (const dest *)(t + h->nt);
        x[d->d] = relu(z);
        DONE(d + 1);
    GLU: {
        double b2 = *(const double *)t;
        t = (const term *)((const double *)t + 1);
        z = relu(dotp(x, t, h->nt, h->b)) * dotp(x, t + h->nt, h->aux, b2);
        d = (const dest *)(t + h->nt + h->aux);
        x[d->d] = z;
        DONE(d + 1);
    }
    GATES: {
        unsigned k = h->nt, to = h->aux;
        double s = 0;
        const uint8_t *q = (const uint8_t *)t;
        while (k--) {
            const head_t *g = (const head_t *)q;
            double w = *(const double *)(g + 1);
            t = (const term *)((const double *)(g + 1) + 1);
            s += w * relu(dotp(x, t, g->nt, g->b));
            q = (const uint8_t *)(t + g->nt);
        }
        x[to] = s;
        DONE(q);
    }
    WRITE:
        reg[h->aux] = dotp(x, t, h->nt, h->b);
        DONE(t + h->nt);
    STORE1: {
        ADDR(dotp(x, t, h->nt, h->b));
        const head_t *g = (const head_t *)(t + h->nt);
        t = (const term *)(g + 1);
        kv[a] = (uint8_t)(int)dotp(x, t, g->nt, g->b);
        DONE(t + g->nt);
    }
    STOREN: {
        ADDR(dotp(x, t, h->nt, h->b));
        unsigned k = h->aux;
        const uint8_t *q = (const uint8_t *)(t + h->nt);
        while (k--) {
            const head_t *g = (const head_t *)q;
            t = (const term *)(g + 1);
            kv[a++] = (uint8_t)(int)dotp(x, t, g->nt, g->b);
            q = (const uint8_t *)(t + g->nt);
        }
        DONE(q);
    }
    NEXT: {
        z = dotp(x, t, h->nt, h->b);
        uint32_t i = (uint32_t)z >> 2, k = z >= 0 && i < 1u << 18 ? n->tok_of[i] : ~0u;
        n->tokens++;
        n->hits[n->tok]++;
        n->instrs += n->instr[n->tok];
        if (__builtin_expect(k == ~0u, 0)) return net_fail(n, "no token for", z);
        int pause = h->aux;
        n->tok = k;
        if (pause) return 1;
    }
    }
}
#endif
