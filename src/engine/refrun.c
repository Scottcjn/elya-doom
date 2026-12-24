/* Run Doom on the reference machine: ./refrun doom.elf doom1.wad frames "cmdline" [outdir] [every] */
#include "host.h"
#include "rvref.h"
#include <time.h>

int main(int c, char **v)
{
    if (c < 5) host_die("usage: refrun elf wad frames cmdline [outdir] [every]");
    rvref s = {0};
    s.mem = calloc(1, RV_MEM + 16);
    s.pc = host_load_elf(v[1], s.mem);
    host_load_wad(v[2], s.mem);
    int frames = atoi(v[3]), every = c > 6 ? atoi(v[6]) : 1, n = 0;
    strcpy((char *)s.mem + MAILBOX + 136, v[4]);
    uint32_t *t = (uint32_t *)(s.mem + MAILBOX);
    *t = 1;
    uint32_t frac = 0;
    uint64_t last = 0;
    clock_t t0 = clock();
    while (n < frames) {
        int r = rv_step(&s);
        if (r == 2) { fprintf(stderr, "illegal %08x at %x\n", rv_ld32(s.mem, s.pc), s.pc); return 1; }
        if (r == 1) switch (s.x[17]) {
            case 0: printf("exit %d after %lu\n", s.x[10], s.count); return 0;
            case 1: fwrite(s.mem + s.x[10], 1, s.x[11], stdout); fflush(stdout); break;
            case 2:
                n++;
                printf("[frame %d: %lu instr, hash %016lx]\n", n, s.count - last, host_hash(s.mem + s.x[10], 64000));
                last = s.count;
                if (c > 5 && n % every == 0) { char p[300]; snprintf(p, 300, "%s/ref%05d.ppm", v[5], n); host_ppm(p, s.mem + s.x[10], s.mem + s.x[11]); }
                frac += 200; *t += 28 + frac / 350; frac %= 350; /* one 35 Hz tic */
                break;
            case 3: *t += s.x[10] ? s.x[10] : 1; break;
            }
    }
    fprintf(stderr, "%lu instructions, %.2fs\n", s.count, (double)(clock() - t0) / CLOCKS_PER_SEC);
    return 0;
}
