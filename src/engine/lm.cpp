// Thin C interface to llama.cpp for the language half of the model: feed tokens, get the next one.
#include "llama.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#define ROWS 48 // as many tokens as one of her lines may have
#define SIDES 9 // lines she can think of side by side, and the one before them
struct lm {
    llama_model *m; llama_context *c; const llama_vocab *v; llama_sampler *s; int past;
    std::vector<std::vector<char>> watch;   // layers whose state is worth keeping, by name
    std::vector<std::vector<float>> state;  // and that state, for the last few tokens read, one row each
    int n_state, rows;                      // how wide it is, and how many of them
};
// While she reads, keep what one of her layers holds at the last token. It is there anyway; only the copy costs something.
static bool peek(ggml_tensor *t, bool ask, void *u)
{
    lm *l = (lm *)u;
    for (size_t i = 0; i < l->watch.size(); i++) {
        if (strcmp(t->name, l->watch[i].data())) continue;
        if (ask) return true;
        l->n_state = t->ne[0];
        l->rows = t->ne[1] < ROWS ? t->ne[1] : ROWS;
        l->state[i].resize(l->n_state * l->rows);
        ggml_backend_tensor_get(t, l->state[i].data(), (t->ne[1] - l->rows) * t->nb[1], l->state[i].size() * sizeof(float));
        return true;
    }
    return !ask;
}

static volatile float loaded;

extern "C" {
float lm_progress() { return loaded; }
// The graphics card she thinks on, by name; "" if there is none.
const char *lm_card()
{
    auto d = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!d) d = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    return d ? ggml_backend_dev_description(d) : "";
}
lm *lm_open(const char *path, int n_ctx, int ngl, float temp, float top_p, unsigned seed, const char *watch)
{
    llama_log_set([](ggml_log_level l, const char *t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    setenv("GPU_MAX_HW_QUEUES", "1", 0); // ROCm: with four of them, a Radeon with old firmware stays at full clock when it has nothing to do (amd/README.md)
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    mp.progress_callback = [](float p, void *) { loaded = p; return true; };
    if (ngl && !*lm_card()) fputs("llama.cpp finds no graphics card: her language half runs on the processor.\n", stderr);
    lm *l = new lm();
    if (!(l->m = llama_model_load_from_file(path, mp))) { delete l; return nullptr; }
    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 512;
    if (const char *b = getenv("LM_UBATCH")) cp.n_ubatch = atoi(b); // smaller steps keep each job on the graphics card short
    cp.n_threads = cp.n_threads_batch = 4;
    cp.n_seq_max = SIDES;
    cp.kv_unified = true; // one memory for all of them: what came before is shared, not copied
    for (const char *p = watch; p && *p;) { // "l_out-16 l_out-20"
        const char *e = strchr(p, ' ');
        size_t n = e ? e - p : strlen(p);
        l->watch.emplace_back(p, p + n);
        l->watch.back().push_back(0);
        p += n + (e != nullptr);
    }
    l->state.resize(l->watch.size());
    if (!l->watch.empty()) { cp.cb_eval = peek; cp.cb_eval_user_data = l; }
    if (!(l->c = llama_init_from_model(l->m, cp))) { llama_model_free(l->m); delete l; return nullptr; } // no room for it now, maybe later
    l->v = llama_model_get_vocab(l->m);
    l->s = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temp > 0) {
        llama_sampler_chain_add(l->s, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(l->s, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(l->s, llama_sampler_init_dist(seed));
    } else llama_sampler_chain_add(l->s, llama_sampler_init_greedy());
    return l;
}
int lm_width(lm *l) { return l->n_state; }
int lm_rows(lm *l, int i, float *out, int cap) // the state of layer i for the tokens just read (the last 48 at most); how many rows
{
    if (i >= (int)l->state.size() || (int)l->state[i].size() > cap) return 0;
    memcpy(out, l->state[i].data(), l->state[i].size() * sizeof(float));
    return l->rows;
}
// Several lines at once: n of them start here, each with its own next token.
void lm_fork(lm *l, int n, int *next)
{
    auto mem = llama_get_memory(l->c);
    for (int k = 1; k <= n; k++) {
        llama_memory_seq_rm(mem, k, -1, -1);
        llama_memory_seq_cp(mem, 0, k, -1, -1);
        next[k - 1] = llama_sampler_sample(l->s, l->c, -1);
    }
}
// One more token for each line in `which` (1..n), all in one go; `at` tokens after the fork. next: what follows.
int lm_side(lm *l, int n, const int *which, const int *tok, int at, int *next)
{
    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; i++) { b.token[i] = tok[i]; b.pos[i] = l->past + at; b.n_seq_id[i] = 1; b.seq_id[i][0] = which[i]; b.logits[i] = 1; }
    int r = llama_decode(l->c, b);
    llama_batch_free(b);
    if (r) return -1;
    for (int i = 0; i < n; i++) next[i] = llama_sampler_sample(l->s, l->c, i);
    return 0;
}
void lm_join(lm *l) { for (int k = 1; k < SIDES; k++) llama_memory_seq_rm(llama_get_memory(l->c), k, -1, -1); } // forget them
int lm_vocab(lm *l) { return llama_vocab_n_tokens(l->v); }
int lm_bos(lm *l) { return llama_vocab_bos(l->v); }
int lm_add_bos(lm *l) { return llama_vocab_get_add_bos(l->v); }
int lm_past(lm *l) { return l->past; }
void lm_rewind(lm *l, int to) { llama_memory_seq_rm(llama_get_memory(l->c), 0, to, -1); l->past = to; }
int lm_tokenize(lm *l, const char *t, int *out, int cap, int special) { return llama_tokenize(l->v, t, strlen(t), out, cap, false, special); }
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
int lm_feed(lm *l, const int *t, int n)
{
    std::vector<llama_token> v(t, t + n);
    for (int i = 0; i < n; i += 512) {
        int k = n - i < 512 ? n - i : 512;
        if (llama_decode(l->c, llama_batch_get_one(v.data() + i, k))) return -1;
        l->past += k;
    }
    return l->past;
}
int lm_next(lm *l) { return llama_sampler_sample(l->s, l->c, -1); }
// Which of these few tokens comes next? By their scores alone; u in 0..1 decides, temp 0 takes the best.
int lm_pick(lm *l, const int *ids, int n, float temp, float u)
{
    const float *lg = llama_get_logits_ith(l->c, -1);
    int best = 0;
    for (int i = 1; i < n; i++) if (lg[ids[i]] > lg[ids[best]]) best = i;
    if (temp <= 0) return best;
    double s = 0;
    for (int i = 0; i < n; i++) s += exp((lg[ids[i]] - lg[ids[best]]) / temp);
    s *= u;
    for (int i = 0; i < n; i++) if ((s -= exp((lg[ids[i]] - lg[ids[best]]) / temp)) <= 0) return i;
    return best;
}
int lm_stop(lm *l, int t) { return llama_vocab_is_eog(l->v, t); }
int lm_piece(lm *l, int t, char *out, int cap) { return llama_token_to_piece(l->v, t, out, cap, 0, true); }
}
