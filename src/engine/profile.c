/* Instructions per tic by function, on the reference machine, with the mind switched on. */
#include "host.h"
#include "rvref.h"
int main(int c, char **v)
{
    rvref s = {0};
    s.mem = calloc(1, RV_MEM + 16);
    s.pc = host_load_elf(v[1], s.mem);
    host_load_wad(v[2], s.mem);
    strcpy((char *)s.mem + MAILBOX + 136, v[3]);
    uint32_t *mb = (uint32_t *)(s.mem + MAILBOX), *cnt = calloc(1 << 18, 4);
    int n = 0, warm = atoi(v[4]), frames = atoi(v[5]), kind = atoi(v[6]);
    uint32_t frac = 0;
    uint64_t start = 0, last = 0, worst = 0;
    mb[0] = 1;
    mb[103] = kind > 0; mb[105] = kind; mb[104] = 1; /* mind_on, goal_kind, goal_seq */
    while (n < warm + frames) {
        if (n >= warm) cnt[s.pc >> 2]++;
        int r = rv_step(&s);
        if (r == 2) return fprintf(stderr, "illegal at %x\n", s.pc);
        if (r == 1 && s.x[17] == 2) {
            if (n >= warm && s.count - last > worst) worst = s.count - last;
            if (++n == warm) start = s.count;
            last = s.count;
            frac += 200; mb[0] += 28 + frac / 350; frac %= 350;
            if (kind && n % 40 == 0) mb[104]++; /* a new order now and then */
        } else if (r == 1 && s.x[17] == 3) mb[0] += s.x[10] ? s.x[10] : 1;
    }
    printf("%d frames: %.0fk instructions per frame, worst %.0fk\n", frames, (s.count - start) / 1e3 / frames, worst / 1e3);
    for (int i = 0; i < 1 << 18; i++) if (cnt[i]) printf("%x %u\n", i * 4, cnt[i]);
}
