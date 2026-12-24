/* Many practice games at once: loads copies of libarena.so and steps them on a thread pool. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NEV 12
#define NOBS 141 /* NSENSE + 5 */
typedef struct {
    void (*init)(const char *, uint32_t);
    void (*reset)(int, int, int);
    int (*step)(const uint8_t *, float *);
    void (*sense)(float *, const uint8_t *);
    void (*info)(int *);
    int (*nav)(int *);
    void (*goal)(int, int, int);
    uint8_t last[5];
    int map, skill, eval;
} game;

static game *G;
static int N, T, maps[16], nmaps, skill_lo, skill_hi, eval_mode, auto_reset = 1;
static const uint8_t *acts;
static float *obs, *evs;
static uint8_t *dones;
static volatile int next, left;
static volatile unsigned gen;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t go = PTHREAD_COND_INITIALIZER, fin = PTHREAD_COND_INITIALIZER;

static unsigned prnd(void) { static __thread unsigned s; if (!s) s = (unsigned)(uintptr_t)&s ^ 0x9e3779b9u; s = s * 1664525u + 1013904223u; return s >> 8; }

static void fresh(game *g)
{
    g->map = maps[prnd() % nmaps];
    g->skill = skill_lo + prnd() % (skill_hi - skill_lo + 1);
    g->eval = eval_mode;
    g->reset(g->map, g->skill, g->eval);
    memcpy(g->last, "\6\1\1\0\0", 5);
}
static void one(int i)
{
    game *g = &G[i];
    if (acts) {
        memcpy(g->last, acts + 5 * i, 5);
        dones[i] = g->step(g->last, evs + NEV * i);
        if (dones[i] && auto_reset) fresh(g);
    } else fresh(g);
    g->sense(obs + NOBS * i, g->last);
}
static void *work(void *arg)
{
    (void)arg;
    unsigned mine = 0;
    for (;;) {
        pthread_mutex_lock(&mu);
        while (gen == mine) pthread_cond_wait(&go, &mu);
        mine = gen;
        pthread_mutex_unlock(&mu);
        for (int i; (i = __sync_fetch_and_add(&next, 4)) < N;)
            for (int j = i; j < i + 4 && j < N; j++) one(j);
        pthread_mutex_lock(&mu);
        if (--left == 0) pthread_cond_signal(&fin);
        pthread_mutex_unlock(&mu);
    }
    return 0;
}
static void all(void)
{
    pthread_mutex_lock(&mu);
    next = 0; left = T; gen++;
    pthread_cond_broadcast(&go);
    while (left) pthread_cond_wait(&fin, &mu);
    pthread_mutex_unlock(&mu);
}
int pool_open(const char *lib, const char *wad, int n, int threads, const char *tmp)
{
    N = n; T = threads;
    G = calloc(n, sizeof *G);
    for (int i = 0; i < n; i++) {
        char p[300], cmd[700];
        snprintf(p, sizeof p, "%s/arena%d_%d.so", tmp, getpid(), i);
        snprintf(cmd, sizeof cmd, "cp %s %s", lib, p);
        if (system(cmd)) return 0;
        void *h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
        unlink(p);
        if (!h) { fprintf(stderr, "%s\n", dlerror()); return 0; }
#define S(f) *(void **)&G[i].f = dlsym(h, "arena_" #f)
        S(init); S(reset); S(step); S(sense); S(info); S(nav); S(goal);
        G[i].init(wad, i + 1);
    }
    for (int t = 0; t < threads; t++) { pthread_t th; pthread_create(&th, 0, work, 0); }
    return 1;
}
void pool_config(const int *m, int nm, int lo, int hi, int eval, int autor) { memcpy(maps, m, nm * 4); nmaps = nm; skill_lo = lo; skill_hi = hi; eval_mode = eval; auto_reset = autor; }
void pool_reset(float *o) { acts = 0; obs = o; all(); }
void pool_step(const uint8_t *a, float *o, float *e, uint8_t *d) { acts = a; obs = o; evs = e; dones = d; all(); }
void pool_info(int i, int *o) { G[i].info(o); }
int pool_nav(int i, int *o) { return G[i].nav(o); }
void pool_goal(int i, int k, int a, int s) { G[i].goal(k, a, s); }
