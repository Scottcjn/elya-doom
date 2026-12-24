/* Run Doom inside the network:
     netrun doom.safetensors frames "cmdline" [--out DIR EVERY] [--verify doom.elf] [--argmax] [--quiet]
   --verify steps the reference machine alongside and compares every register the
   network writes, every byte it stores, and every token, after every single token. */
#include "host.h"
#include "net.h"
#include "rvref.h"
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* Compare one token's effects with the reference. The list of what the expert wrote is read back from its weights. */
static int check(net *n, rvref *s, uint32_t tok, uint64_t *regs, uint64_t *bytes)
{
    s->nst = 0;
    for (int i = 0; i < n->instr[tok]; i++)
        if (rv_step(s) == 2) { printf("reference: illegal instruction at %x\n", s->pc); return 0; }
    if (n->pc[n->tok] != s->pc) { printf("token: network pc %x, reference %x\n", n->pc[n->tok], s->pc); return 0; }
    for (uint32_t i = 0; i < s->nst; i++) {
        uint32_t a = s->st_addr[i];
        if (memcmp(n->kv + a, s->mem + a, s->st_len[i])) { printf("memory at %x differs: network %08x reference %08x (%u bytes)\n", a, *(uint32_t *)(n->kv + a), *(uint32_t *)(s->mem + a), s->st_len[i]); return 0; }
        *bytes += s->st_len[i];
    }
    const uint8_t *p = n->code + n->start[tok];
    for (;;) { /* walk to the writes */
        const head_t *h = (const head_t *)p;
        const uint8_t *q = p + 16;
        switch (h->kind) {
        case P_S2: case P_GLU: q += 8 + 8 * (h->nt + h->aux + h->no); break;
        case P_GATES: for (int k = h->nt; k--;) q += 24 + 8 * ((const head_t *)q)->nt; break;
        case P_WRITE:
            if (n->reg[h->aux] != s->x[h->aux]) { printf("x%u: network %.17g, reference %u\n", h->aux, n->reg[h->aux], s->x[h->aux]); return 0; }
            (*regs)++;
            q += 8 * h->nt;
            break;
        case P_STORE1: case P_STOREN:
            q += 8 * h->nt;
            for (int k = h->aux; k--;) q += 16 + 8 * ((const head_t *)q)->nt;
            break;
        case P_NEXT: return 1;
        default: q += 8 * (h->nt + h->no);
        }
        p = q;
    }
}

/* Save the full state, then K tokens and the state after them, for the PyTorch check. */
static void dump(net *n, const char *path, uint32_t k)
{
    FILE *f = fopen(path, "wb");
    uint32_t *seq = malloc(4 * (k + 1));
    fwrite(&k, 4, 1, f);
    fwrite(n->reg, 8, 32, f);
    fwrite(n->kv, 1, KV_SIZE, f);
    seq[0] = n->tok;
    double *regs = malloc(256ul * k);
    for (uint32_t i = 1; i <= k; i++) { if (net_run(n, 1) < 0) host_die(n->err); seq[i] = n->tok; memcpy(regs + 32 * (i - 1), n->reg, 256); }
    fwrite(seq, 4, k + 1, f);
    fwrite(regs, 256, k, f);
    free(regs);
    fwrite(n->kv, 1, KV_SIZE, f);
    fclose(f);
    free(seq);
}

int main(int c, char **v)
{
    if (c < 4) host_die("usage: netrun ckpt frames cmdline [--out DIR EVERY] [--verify elf] [--argmax] [--quiet] [--dump FILE TOKEN COUNT] [--keys SEED]");
    const char *out = 0, *elf = 0, *dpath = 0;
    uint64_t dat = 0;
    uint32_t dk = 0, seed = 0;
    int we = -1, wd = 0, mind = 0;
    uint64_t runs = 0, nonzero = 0;
    int every = 1, argmax = 0, quiet = 0, frames = atoi(v[2]), f = 0;
    for (int i = 4; i < c; i++) {
        if (!strcmp(v[i], "--out")) out = v[++i], every = atoi(v[++i]);
        else if (!strcmp(v[i], "--verify")) elf = v[++i];
        else if (!strcmp(v[i], "--argmax")) argmax = 1;
        else if (!strcmp(v[i], "--mind")) mind = 1;
        else if (!strcmp(v[i], "--keys")) seed = atoi(v[++i]);
        else if (!strcmp(v[i], "--watch")) we = atoi(v[++i]), wd = atoi(v[++i]);
        else if (!strcmp(v[i], "--dump")) dpath = v[++i], dat = strtoull(v[++i], 0, 10), dk = atoi(v[++i]);
        else if (!strcmp(v[i], "--quiet")) quiet = 1;
    }
    double t0 = now();
    net *n = net_open(v[1]);
    fprintf(stderr, "%u experts, %.1f MB packed, loaded in %.2fs, using %s\n", n->n_exp, n->code_len / 1e6, now() - t0, net_run == net_run_avx512 ? "AVX-512" : "AVX2");
    strcpy((char *)n->kv + MAILBOX + 136, v[3]);
    uint32_t *clk = (uint32_t *)(n->kv + MAILBOX);
    *clk = 1;
    rvref s = {0};
    if (elf) {
        s.mem = calloc(1, RV_MEM + 16);
        s.pc = host_load_elf(elf, s.mem);
        memcpy(s.mem + n->wad_base, n->wad, n->wad_n);
        memcpy(s.mem + MAILBOX, n->kv + MAILBOX, 512);
    }
    uint32_t frac = 0;
    uint64_t regs = 0, bytes = 0, li = 0, lt = 0;
    t0 = now();
    double tf = t0;
    while (f < frames) {
        int r;
        if (elf || argmax) {
            uint32_t tok = n->tok;
            r = net_run(n, 1);
            /* A budget of one token returns 0; a pause is the expert's own flag. */
            if (r >= 0 && argmax && net_argmax(n, n->pc[n->tok]) != n->tok) { printf("argmax mismatch\n"); return 1; }
            if (r >= 0 && elf && !check(n, &s, tok, &regs, &bytes)) {
                printf("MISMATCH after %lu tokens in expert %u (pc %x)\n", n->tokens, tok, n->pc[tok]);
                return 1;
            }
        } else if (we >= 0) {
            uint32_t tok = n->tok;
            r = net_run(n, 1);
            if ((int)tok == we) { runs++; nonzero += net_x[wd] != 0; }
        } else r = net_run(n, dpath ? dat - n->tokens : ~0ull);
        if (dpath && n->tokens >= dat) { dump(n, dpath, dk); return 0; }
        if (r < 0) { printf("network error: %s\n", n->err); return 1; }
        if (!r) continue;
        uint32_t a0 = n->reg[10], a1 = n->reg[11];
        switch ((int)n->reg[17]) {
        case 0: printf("exit %d after %lu tokens\n", a0, n->tokens); f = frames; break;
        case 1: if (!quiet) { fwrite(n->kv + a0, 1, a1, stdout); fflush(stdout); } break;
        case 2: {
            f++;
            double t = now();
            if (!quiet) printf("[frame %d: %lu instr, hash %016lx] %lu tokens %.1f ms\n", f, n->instrs - li, host_hash(n->kv + a0, 64000), n->tokens - lt, 1e3 * (t - tf));
            li = n->instrs; lt = n->tokens;
            if (elf && memcmp(n->kv + 0x100000, s.mem + 0x100000, KV_SIZE - 0x100000)) { printf("MEMORY MISMATCH at frame %d\n", f); return 1; }
            if (out && f % every == 0) { char p[300]; snprintf(p, 300, "%s/net%05d.ppm", out, f); host_ppm(p, n->kv + a0, n->kv + a1); }
            frac += 200; *clk += 28 + frac / 350; frac %= 350;
            tf = now();
            break;
        }
        case 3: *clk += a0 ? a0 : 1; break;
        }
        if (seed && f && (int)n->reg[17] == 2 && f % 3 == 0) { /* mash keys: move, shoot, open, switch guns, menus, ask */
            static const uint8_t keys[] = {0xad, 0xad, 0xad, 0xac, 0xae, 0xaf, 0xa0, 0xa1, 0xa2, 0xa2, 0xa3, 0xa3, 0xa3, 0xb6, '1', '2', '3', '4', 9, 0xbf, 27, 13};
            static uint8_t down[256];
            uint8_t *mb = n->kv + MAILBOX;
            seed = seed * 1103515245 + 12345;
            uint32_t q = seed >> 16, hd = *(uint32_t *)(mb + 4);
            uint8_t k = keys[q % (q & 4096 ? sizeof keys : 14)];
            down[k] = !down[k];
            mb[8 + (hd & 63) * 2] = down[k];
            mb[9 + (hd & 63) * 2] = k;
            *(uint32_t *)(mb + 4) = hd + 1;
            if (q % 50 == 0) ++*(uint32_t *)(mb + 392);
            if (mind) { /* and send her after random goals, head turning */
                *(uint32_t *)(mb + 412) = 1;
                *(int32_t *)(mb + 404) = (int)(q % 401) - 200;
                if (q % 14 == 0) { *(uint32_t *)(mb + 420) = 1 + q % 5; *(uint32_t *)(mb + 424) = (q >> 4) % 11; *(uint32_t *)(mb + 428) = (q >> 8) % 3; ++*(uint32_t *)(mb + 416); }
            }
        }
        if (elf) memcpy(s.mem + MAILBOX, n->kv + MAILBOX, 512);
    }
    double dt = now() - t0;
    if (we >= 0) printf("nonzero in %lu of %lu runs\n", nonzero, runs);
    fprintf(stderr, "%d frames, %lu tokens, %lu instructions in %.2fs: %.2fM tokens/s, %.1fM instr/s\n", f, n->tokens, n->instrs, dt, n->tokens / dt / 1e6, n->instrs / dt / 1e6);
    if (elf) fprintf(stderr, "VERIFIED: %lu tokens, %lu register writes, %lu stored bytes, all memory at %d frames: 0 mismatches\n", n->tokens, regs, bytes, f);
    return 0;
}
