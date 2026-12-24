#include <stdio.h>
#include <time.h>
#include "doomgeneric.h"
extern int singletics, gametic;
int main(void)
{
    char *av[] = {"doom", "-iwad", "build/doom1.wad", "-warp", "1", "1", "-skill", "4", "-nogui", 0};
    doomgeneric_Create(9, av);
    singletics = 1;
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    int t0 = gametic;
    for (int i = 0; i < 200000; i++) doomgeneric_Tick();
    clock_gettime(CLOCK_MONOTONIC, &b);
    double s = b.tv_sec - a.tv_sec + (b.tv_nsec - a.tv_nsec) * 1e-9;
    fprintf(stderr, "%d tics in %.2f s: %.0f tics/s per core\n", gametic - t0, s, (gametic - t0) / s);
}
