/* Shared library: the network plus Doom's host side (clock, keys, screen, console), for Python. */
#define NATIVE
#include "host.h"
#undef MAILBOX
#undef WAD_BASE
#include "../guest/guest.h"
#include <pthread.h>
#include <stddef.h>
#include "net.h"
#include <time.h>
#include <unistd.h>

typedef struct {
    net *n;
    double t0;            /* wall clock at boot */
    int realtime;         /* 1: clock follows the wall; 0: each frame is one 35 Hz tic */
    uint32_t frac, frames;
    uint32_t fb, pal;
    char con[1 << 16];
    int con_len;
    struct { uint32_t how, at, len; } snd[64]; /* sounds Doom asked for: channel | volume << 8 | side << 16 */
    int nsnd;
} doom;

static struct { const float *w[3], *b[3]; uint32_t tic, again; uint8_t act[5]; int held[256], loaded; float p[23]; } rx; /* the reflex net */

/* Keys and goals may come from any thread. They wait here, and go into Doom's memory between two pictures. */
static struct { pthread_mutex_t mu; struct { int key, down; } k[64]; int nk, goal[3], new_goal; } in = {PTHREAD_MUTEX_INITIALIZER};

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint32_t *clk(doom *d) { return (uint32_t *)(d->n->kv + MAILBOX); }

doom *doom_open(const char *ckpt)
{
    doom *d = calloc(1, sizeof *d);
    d->n = net_open(ckpt);
    return d;
}
void doom_boot(doom *d, const char *cmdline, int realtime)
{
    net_reset(d->n);
    snprintf((char *)d->n->kv + MAILBOX + 136, 256, "%s", cmdline);
    *clk(d) = 1;
    d->t0 = now();
    d->realtime = realtime;
    d->frac = d->frames = d->con_len = d->nsnd = 0;
    memset(rx.held, 0, sizeof rx.held);
    memcpy(rx.act, "\6\1\1\0\0", 5);
    rx.tic = rx.again = 0;
    in.nk = in.new_goal = 0;
}
void doom_key(doom *d, int pressed, int key)
{
    pthread_mutex_lock(&in.mu);
    if (in.nk < 64) { in.k[in.nk].key = key; in.k[in.nk++].down = pressed; }
    pthread_mutex_unlock(&in.mu);
}
/* A key event is written into key-value memory, where Doom's own attention reads find it. */
static void deliver(doom *d)
{
    uint8_t *mb = d->n->kv + MAILBOX;
    uint32_t h = *(uint32_t *)(mb + 4);
    pthread_mutex_lock(&in.mu);
    for (int i = 0; i < in.nk; i++, h++) {
        mb[8 + (h & 63) * 2] = in.k[i].down;
        mb[9 + (h & 63) * 2] = in.k[i].key;
    }
    *(uint32_t *)(mb + 4) = h;
    in.nk = 0;
    if (in.new_goal) { memcpy(mb + 420, in.goal, 12); ++*(uint32_t *)(mb + 416); in.new_goal = 0; }
    pthread_mutex_unlock(&in.mu);
}
/* Switch between wall-clock time and one tic per frame without a jump. */
void doom_realtime(doom *d, int on) { d->realtime = on; d->t0 = now() - *clk(d) / 1000.0; }
void doom_ask(doom *d) { ++*(uint32_t *)(d->n->kv + MAILBOX + 392); }
/* Generate tokens until Doom finishes a frame. 1 = frame, 0 = exited, -1 = error. */
int doom_frame(doom *d)
{
    net *n = d->n;
    for (;;) {
        deliver(d);
        if (d->realtime) *clk(d) = 1 + (uint32_t)((now() - d->t0) * 1000);
        if (net_run(n, ~0ull) < 0) return -1;
        uint32_t a0 = n->reg[10], a1 = n->reg[11];
        switch ((int)n->reg[17]) {
        case 0: return 0;
        case 1:
            for (uint32_t i = 0; i < a1; i++) if (d->con_len < (int)sizeof d->con - 1) d->con[d->con_len++] = n->kv[a0 + i];
            break;
        case 2:
            d->fb = a0; d->pal = a1; d->frames++;
            if (!d->realtime) { d->frac += 200; *clk(d) += 28 + d->frac / 350; d->frac %= 350; }
            return 1;
        case 4:
            if (d->nsnd < 64) { d->snd[d->nsnd].how = a0; d->snd[d->nsnd].at = a1; d->snd[d->nsnd++].len = (uint32_t)n->reg[12]; }
            break;
        case 3:
            if (d->realtime) usleep(1000); else *clk(d) += a0 ? a0 : 1;
            break;
        }
    }
}
/* ---- the reflex net: a small trained network in the same file. It reads her senses out of the
   game's memory and writes key presses and head turns back into it. ---- */
#define NIN (NSENSE + 5)
static const float TURN[13] = {-60, -30, -12, -5, -2, -.7f, 0, .7f, 2, 5, 12, 30, 60};
static int32_t *mbox(doom *d, int off) { return (int32_t *)(d->n->kv + MAILBOX + off); }

int doom_reflex_load(doom *d, const char *path) /* from the model file itself, or a separate file while training */
{
    net *n = d->n, other = {0};
    if (path) {
        int fd = open(path, O_RDONLY);
        struct stat sb;
        if (fd < 0 || fstat(fd, &sb)) return 0;
        other.raw = mmap(0, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        uint64_t hl = *(uint64_t *)other.raw;
        other.hdr = calloc(1, hl + 1);
        memcpy(other.hdr, other.raw + 8, hl);
        other.base = 8 + hl;
        n = &other;
    } else if (!st_has(n, "reflex.w0")) return 0;
    char k[16];
    for (int i = 0; i < 3; i++) {
        snprintf(k, 16, "reflex.w%d", i); rx.w[i] = st_tensor(n, k, 0);
        snprintf(k, 16, "reflex.b%d", i); rx.b[i] = st_tensor(n, k, 0);
    }
    return rx.loaded = 1;
}
static void layer(const float *w, const float *b, const float *x, int ni, int no, float *y, int act)
{
    for (int o = 0; o < no; o++) {
        const float *v = w + o * ni;
        __m256 s = _mm256_setzero_ps(), s2 = s; /* sixteen sums, added up the way AVX-512 does it: to the same bit */
        int i = 0;
        for (; i + 16 <= ni; i += 16) {
            s = _mm256_fmadd_ps(_mm256_loadu_ps(v + i), _mm256_loadu_ps(x + i), s);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(v + i + 8), _mm256_loadu_ps(x + i + 8), s2);
        }
        s = _mm256_add_ps(s2, s);
        __m128 q = _mm_add_ps(_mm256_extractf128_ps(s, 1), _mm256_castps256_ps128(s));
        q = _mm_add_ps(q, _mm_movehl_ps(q, q));
        float t = q[0] + q[1] + b[o];
        for (; i < ni; i++) t = fmaf(v[i], x[i], t);
        y[o] = act && t < 0 ? 0 : t;
    }
}
void doom_key(doom *d, int pressed, int key);
static void hold(doom *d, int k, int down) { if (rx.held[k] != down) { rx.held[k] = down; doom_key(d, down, k); } }

void doom_mind(doom *d, int on) { *mbox(d, 412) = on; }
void doom_goal(doom *d, int kind, int arg, int stance)
{
    pthread_mutex_lock(&in.mu);
    in.goal[0] = kind; in.goal[1] = arg; in.goal[2] = stance; in.new_goal = 1;
    pthread_mutex_unlock(&in.mu);
}
void doom_mouse(doom *d, int dx) { *mbox(d, 404) += dx; }
void doom_reflex_off(doom *d) { for (int k = 0; k < 256; k++) hold(d, k, 0); }
/* One decision every two tics, exactly as in practice. Returns 1 if it acted. */
int doom_reflex(doom *d)
{
    uint32_t tic = *mbox(d, 432);
    if (!rx.loaded || (tic - rx.tic < 2 && tic >= rx.tic)) return 0;
    if (*mbox(d, 436) == 5) { doom_reflex_off(d); return 0; } /* dead, or between levels: hands off */
    rx.tic = tic;
    float x[NIN], h1[256], h2[256];
    const int16_t *s = (const int16_t *)mbox(d, 448);
    for (int i = 0; i < NSENSE; i++) x[i] = s[i] / 256.f;
    float *mine = x + NSENSE; /* her own last move */
    mine[0] = TURN[rx.act[0]] / 30; mine[1] = rx.act[1] - 1.f; mine[2] = rx.act[2] - 1.f; mine[3] = rx.act[3]; mine[4] = rx.act[4];
    layer(rx.w[0], rx.b[0], x, NIN, 256, h1, 1);
    layer(rx.w[1], rx.b[1], h1, 256, 256, h2, 1);
    layer(rx.w[2], rx.b[2], h2, 256, 23, rx.p, 0);
    static const int size[5] = {13, 3, 3, 2, 2};
    float *q = rx.p;
    for (int i = 0; i < 5; q += size[i++]) {
        int b = 0;
        float m = q[0], t = 0;
        for (int j = 1; j < size[i]; j++) if (q[j] > m) m = q[j], b = j;
        for (int j = 0; j < size[i]; j++) t += q[j] = expf(q[j] - m);
        for (int j = 0; j < size[i]; j++) q[j] /= t;
        rx.act[i] = b;
    }
    if (*mbox(d, 428) == 2) rx.act[3] = 0; /* told not to shoot: finger off the trigger, no exceptions */
    float a = TURN[rx.act[0]];
    *mbox(d, 404) = -(int)(a * 22.7556f + (a > 0 ? .5f : -.5f));
    hold(d, 0xb6, 1);
    hold(d, 0xad, rx.act[1] == 2); hold(d, 0xaf, rx.act[1] == 0);
    hold(d, 0xa0, rx.act[2] == 0); hold(d, 0xa1, rx.act[2] == 2);
    hold(d, 0xa3, rx.act[3]); hold(d, 0xa2, rx.act[4]);
    if (tic - rx.again > 9) { /* Doom lets go of every key when a level starts, and tells nobody: say again what is being held */
        rx.again = tic;
        for (int k = 0; k < 256; k++) if (rx.held[k]) doom_key(d, 1, k);
    }
    return 1;
}
int doom_reflex_size(void) { return NIN * 256 + 256 + 256 * 256 + 256 + 256 * 23 + 23; }
void doom_reflex_view(doom *d, float *p, int *act, int *st, int16_t *way)
{
    memcpy(p, rx.p, sizeof rx.p);
    for (int i = 0; i < 5; i++) act[i] = rx.act[i];
    st[0] = *mbox(d, 436); st[1] = *mbox(d, 444); st[2] = *mbox(d, 396); st[3] = *mbox(d, 400); st[4] = *mbox(d, 420); st[5] = *mbox(d, 432);
    memcpy(way, mbox(d, offsetof(struct mailbox, way)), 96);
}
void doom_rgb(doom *d, uint8_t *out)
{
    const uint8_t *f = d->n->kv + d->fb, *p = d->n->kv + d->pal;
    for (int i = 0; i < 64000; i++) memcpy(out + 3 * i, p + 3 * f[i], 3);
}
int doom_console(doom *d, char *out, int cap)
{
    int k = d->con_len < cap - 1 ? d->con_len : cap - 1;
    memcpy(out, d->con, k);
    out[k] = 0;
    d->con_len = 0;
    return k;
}
/* Hand over the sounds Doom started since the last call: four numbers each (how, bytes, then a copy of the samples follows). */
int doom_sounds(doom *d, uint32_t *how, uint8_t *data, int cap)
{
    int k = 0, p = 0;
    for (; k < d->nsnd; k++) {
        uint32_t l = d->snd[k].len;
        if (p + (int)l > cap || d->snd[k].at + l > KV_SIZE) break;
        how[2 * k] = d->snd[k].how; how[2 * k + 1] = l;
        memcpy(data + p, d->n->kv + d->snd[k].at, l);
        p += l;
    }
    d->nsnd = 0;
    return k;
}
/* Anything else that lives in the model file, by name; NULL if it is not there. */
const void *doom_tensor(doom *d, const char *name, size_t *bytes) { return st_has(d->n, name) ? st_tensor(d->n, name, bytes) : NULL; }
uint32_t doom_peek(doom *d, uint32_t addr) { uint32_t v; memcpy(&v, d->n->kv + (addr & (KV_SIZE - 1)), 4); return v; }
uint8_t *doom_memory(doom *d) { return d->n->kv; }
uint64_t doom_tokens(doom *d) { return d->n->tokens; }
uint64_t doom_instrs(doom *d) { return d->n->instrs; }
const char *doom_error(doom *d) { return d->n->err; }
uint32_t doom_vocab(doom *d) { return d->n->n_exp; }
int doom_names(doom *d, char *out, int cap)
{
    size_t l;
    const void *t = st_tensor(d->n, "vocab.text", &l);
    if ((int)l < cap) memcpy(out, t, l);
    return l;
}
/* Copy out and clear the per-expert counters. */
void doom_hits(doom *d, uint32_t *out) { memcpy(out, d->n->hits, 4ul * d->n->n_exp); memset(d->n->hits, 0, 4ul * d->n->n_exp); }
/* Nudge one output weight, to show the game lives in the weights. */
double doom_break(doom *d, uint32_t i, double v) { double o = d->n->outw[i]; d->n->outw[i] = v; return o; }
