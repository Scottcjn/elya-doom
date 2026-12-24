/* An impartial witness: Doom's source code as it is published (doomgeneric, not a line changed), built by a normal compiler for
   this PC. Only the few functions that every port has to bring along are ours. It prints a fingerprint of every picture. */
#include <stdint.h>
#include <stdio.h>
#include "doomgeneric.h"

extern unsigned char *I_VideoBuffer; /* 320 x 200, one byte per pixel: what Doom has drawn */
static uint32_t ms = 1, frac, n;

void DG_Init(void) {}
void DG_SetWindowTitle(const char *t) { (void)t; }
int DG_GetKey(int *pressed, unsigned char *key) { (void)pressed; (void)key; return 0; }
uint32_t DG_GetTicksMs(void) { return ms; }
void DG_SleepMs(uint32_t t) { ms += t ? t : 1; }
void DG_DrawFrame(void)
{
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < 64000; i++) h = (h ^ I_VideoBuffer[i]) * 1099511628211ull;
    printf("[frame %u: hash %016lx]\n", ++n, h);
    frac += 200; ms += 28 + frac / 350; frac %= 350; /* one 35 Hz tic, as in netrun.c */
}
#ifdef MAPPED
/* Now and then Doom reads a pixel or two past the end of a texture; what it finds there depends on what lies next to it in memory.
   Built with MAPPED (instead of w_file_stdc.c), the data file lies in memory as one piece, as it does in the network. */
#include <stdlib.h>
#include <string.h>
#include "w_file.h"
extern wad_file_class_t stdc_wad_file;
static wad_file_t *map(char *path)
{
    static wad_file_t w;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); w.length = ftell(f); rewind(f);
    w.mapped = calloc(1, w.length + 65536);
    if (fread(w.mapped, 1, w.length, f) != w.length) return NULL;
    fclose(f);
    w.file_class = &stdc_wad_file;
    return &w;
}
static void shut(wad_file_t *w) { (void)w; }
static size_t get(wad_file_t *w, unsigned int at, void *to, size_t n)
{
    n = at >= w->length ? 0 : n > w->length - at ? w->length - at : n;
    memcpy(to, w->mapped + at, n);
    return n;
}
wad_file_class_t stdc_wad_file = {map, shut, get};
#endif
int main(int c, char **v)
{
    static char *a[32]; /* -nogui: or it reports "timed 5026 gametics" in an error window */
    for (int i = 0; i < c; i++) a[i] = v[i];
    a[c++] = "-nogui";
    doomgeneric_Create(c, a);
    for (;;) doomgeneric_Tick();
}
