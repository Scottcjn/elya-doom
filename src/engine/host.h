/* Host side shared by the reference runner and the network runner. */
#ifndef HOST_H
#define HOST_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WAD_BASE 0x00A00000u
#define MAILBOX 0x00F00000u

static inline void host_die(const char *m) { fprintf(stderr, "%s\n", m); exit(1); }

static inline uint8_t *host_read(const char *p, size_t *n)
{
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); *n = ftell(f); rewind(f);
    uint8_t *b = malloc(*n + 1);
    if (fread(b, 1, *n, f) != *n) host_die("short read");
    fclose(f);
    return b;
}

/* Load ELF segments into a flat 16 MiB image; returns the entry point. */
static inline uint32_t host_load_elf(const char *path, uint8_t *mem)
{
    size_t n; uint8_t *e = host_read(path, &n);
    uint32_t entry = *(uint32_t *)(e + 24), phoff = *(uint32_t *)(e + 28);
    int phn = *(uint16_t *)(e + 44);
    for (int i = 0; i < phn; i++) {
        uint32_t *p = (uint32_t *)(e + phoff + i * 32);
        if (p[0] == 1) memcpy(mem + p[2], e + p[1], p[4]);
    }
    free(e);
    return entry;
}
static inline void host_load_wad(const char *path, uint8_t *mem)
{
    size_t n; uint8_t *w = host_read(path, &n);
    memcpy(mem + WAD_BASE, w, n);
    free(w);
}

static inline uint64_t host_hash(const uint8_t *p, size_t n)
{
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static inline void host_ppm(const char *path, const uint8_t *fb, const uint8_t *pal)
{
    FILE *f = fopen(path, "wb");
    fprintf(f, "P6\n320 200\n255\n");
    for (int i = 0; i < 64000; i++) fwrite(pal + 3 * fb[i], 1, 3, f);
    fclose(f);
}
#endif
