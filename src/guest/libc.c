/* Tiny freestanding libc for the Doom guest. Compiled without LTO so that
   compiler-generated memcpy/memset calls always find it. */
#include "mlibc.h"
#include "guest.h"

int errno;
struct mfile { int kind; long pos; };
static FILE f_in = {0, 0}, f_out = {1, 0}, f_err = {2, 0}, f_wad = {3, 0};
FILE *stdin = &f_in, *stdout = &f_out, *stderr = &f_err;

/* ---- memory ---- */
extern char _heap_start[], _heap_end[];
static char *brk_ptr;

void *malloc(size_t n)
{
    if (!brk_ptr)
        brk_ptr = _heap_start;
    n = (n + 15) & ~15u;
    if (n > (size_t)(_heap_end - brk_ptr))
        return NULL;
    char *p = brk_ptr;
    brk_ptr += n;
    return p;
}
void free(void *p) { (void)p; }
void *calloc(size_t a, size_t b)
{
    void *p = malloc(a * b);
    if (p) memset(p, 0, a * b);
    return p;
}
void *realloc(void *old, size_t n)
{
    char *p = malloc(n);
    if (p && old) memcpy(p, old, n);
    return p;
}

void *memcpy(void *d, const void *s, size_t n)
{
    unsigned char *dp = d;
    const unsigned char *sp = s;
    while (n >= 32) {
        uint32_t a = ((const uint32_t *)sp)[0], b = ((const uint32_t *)sp)[1];
        uint32_t c = ((const uint32_t *)sp)[2], e = ((const uint32_t *)sp)[3];
        uint32_t f = ((const uint32_t *)sp)[4], g = ((const uint32_t *)sp)[5];
        uint32_t h = ((const uint32_t *)sp)[6], i = ((const uint32_t *)sp)[7];
        ((uint32_t *)dp)[0] = a; ((uint32_t *)dp)[1] = b;
        ((uint32_t *)dp)[2] = c; ((uint32_t *)dp)[3] = e;
        ((uint32_t *)dp)[4] = f; ((uint32_t *)dp)[5] = g;
        ((uint32_t *)dp)[6] = h; ((uint32_t *)dp)[7] = i;
        dp += 32; sp += 32; n -= 32;
    }
    while (n >= 4) { *(uint32_t *)dp = *(const uint32_t *)sp; dp += 4; sp += 4; n -= 4; }
    while (n) { *dp++ = *sp++; n--; }
    return d;
}
void *memmove(void *d, const void *s, size_t n)
{
    unsigned char *dp = d;
    const unsigned char *sp = s;
    if (dp <= sp || dp >= sp + n)
        return memcpy(d, s, n);
    while (n) { n--; dp[n] = sp[n]; }
    return d;
}
void *memset(void *d, int c, size_t n)
{
    unsigned char *p = d;
    uint32_t w = (c & 255) * 0x01010101u;
    while (n >= 32) {
        uint32_t *q = (uint32_t *)p;
        q[0] = w; q[1] = w; q[2] = w; q[3] = w; q[4] = w; q[5] = w; q[6] = w; q[7] = w;
        p += 32; n -= 32;
    }
    while (n) { *p++ = c; n--; }
    return d;
}
int memcmp(const void *a, const void *b, size_t n)
{
    const unsigned char *x = a, *y = b;
    for (; n; n--, x++, y++)
        if (*x != *y) return *x - *y;
    return 0;
}

/* ---- strings ---- */
size_t strlen(const char *s) { const char *p = s; while (*p) p++; return p - s; }
int strcmp(const char *a, const char *b)
{
    while (*a && *a == *b) { a++; b++; }
    return (unsigned char)*a - (unsigned char)*b;
}
int strncmp(const char *a, const char *b, size_t n)
{
    for (; n; n--, a++, b++) {
        if (*a != *b) return (unsigned char)*a - (unsigned char)*b;
        if (!*a) return 0;
    }
    return 0;
}
int toupper(int c) { return c >= 'a' && c <= 'z' ? c - 32 : c; }
int tolower(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
int isspace(int c) { return c == ' ' || (c >= 9 && c <= 13); }
int isprint(int c) { return c >= 32 && c < 127; }
int isdigit(int c) { return c >= '0' && c <= '9'; }
int isupper(int c) { return c >= 'A' && c <= 'Z'; }
int isalpha(int c) { return isupper(c) || (c >= 'a' && c <= 'z'); }
int strcasecmp(const char *a, const char *b)
{
    while (*a && tolower(*a) == tolower(*b)) { a++; b++; }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}
int strncasecmp(const char *a, const char *b, size_t n)
{
    for (; n; n--, a++, b++) {
        int x = tolower((unsigned char)*a), y = tolower((unsigned char)*b);
        if (x != y) return x - y;
        if (!x) return 0;
    }
    return 0;
}
char *strcpy(char *d, const char *s) { char *r = d; while ((*d++ = *s++)) ; return r; }
char *strncpy(char *d, const char *s, size_t n)
{
    size_t i = 0;
    for (; i < n && s[i]; i++) d[i] = s[i];
    for (; i < n; i++) d[i] = 0;
    return d;
}
char *strcat(char *d, const char *s) { strcpy(d + strlen(d), s); return d; }
char *strchr(const char *s, int c)
{
    for (;; s++) {
        if (*s == (char)c) return (char *)s;
        if (!*s) return NULL;
    }
}
char *strrchr(const char *s, int c)
{
    const char *r = NULL;
    for (;; s++) {
        if (*s == (char)c) r = s;
        if (!*s) return (char *)r;
    }
}
char *strstr(const char *h, const char *n)
{
    size_t l = strlen(n);
    for (; *h; h++)
        if (!strncmp(h, n, l)) return (char *)h;
    return l ? NULL : (char *)h;
}
char *strdup(const char *s) { char *p = malloc(strlen(s) + 1); return p ? strcpy(p, s) : p; }
int abs(int x) { return x < 0 ? -x : x; }
long strtol(const char *s, char **end, int base)
{
    long v = 0;
    int neg = 0;
    while (isspace(*s)) s++;
    if (*s == '-') { neg = 1; s++; } else if (*s == '+') s++;
    if ((base == 0 || base == 16) && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) { base = 16; s += 2; }
    if (base == 0) base = 10;
    for (;; s++) {
        int d = isdigit(*s) ? *s - '0' : isalpha(*s) ? tolower(*s) - 'a' + 10 : 99;
        if (d >= base) break;
        v = v * base + d;
    }
    if (end) *end = (char *)s;
    return neg ? -v : v;
}
int atoi(const char *s) { return strtol(s, NULL, 10); }

/* ---- formatted output ---- */
struct out { char *buf; size_t cap, len; int console; };
static char conbuf[256];
static int conlen;
static void con_flush(void) { if (conlen) { guest_write(conbuf, conlen); conlen = 0; } }
static void con_put(char c)
{
    conbuf[conlen++] = c;
    if (c == '\n' || conlen == (int)sizeof conbuf) con_flush();
}
static void emit(struct out *o, char c)
{
    if (o->console) con_put(c);
    else if (o->len + 1 < o->cap) o->buf[o->len] = c;
    o->len++;
}
static int vfmt(struct out *o, const char *f, va_list ap)
{
    for (; *f; f++) {
        if (*f != '%') { emit(o, *f); continue; }
        int left = 0, zero = 0, plus = 0, width = 0, prec = -1;
        for (f++;; f++) {
            if (*f == '-') left = 1;
            else if (*f == '0') zero = 1;
            else if (*f == '+') plus = 1;
            else if (*f != ' ' && *f != '#') break;
        }
        if (*f == '*') { width = va_arg(ap, int); f++; }
        else while (isdigit(*f)) width = width * 10 + *f++ - '0';
        if (*f == '.') {
            prec = 0; f++;
            if (*f == '*') { prec = va_arg(ap, int); f++; }
            else while (isdigit(*f)) prec = prec * 10 + *f++ - '0';
        }
        while (*f == 'l' || *f == 'h' || *f == 'z') f++;
        char tmp[16];
        const char *s = tmp;
        int n = 0, neg = 0;
        switch (*f) {
        case 'd': case 'i': case 'u': case 'x': case 'X': case 'p': {
            uint32_t v = va_arg(ap, uint32_t);
            int base = (*f == 'x' || *f == 'X' || *f == 'p') ? 16 : 10;
            if ((*f == 'd' || *f == 'i') && (int32_t)v < 0) { neg = 1; v = -v; }
            char *e = tmp + sizeof tmp, *p = e;
            while (v) {
                int d = v % base;
                v /= base;
                *--p = d < 10 ? '0' + d : (*f == 'X' ? 'A' : 'a') + d - 10;
            }
            n = e - p;
            s = p;
            int digits = prec >= 0 ? prec : 1;
            int sign = neg || plus;
            if (zero && !left && prec < 0 && width - sign > digits) digits = width - sign;
            int total = (n > digits ? n : digits) + sign;
            if (!left) for (int i = total; i < width; i++) emit(o, ' ');
            if (neg) emit(o, '-'); else if (plus) emit(o, '+');
            for (int i = n; i < digits; i++) emit(o, '0');
            for (int i = 0; i < n; i++) emit(o, s[i]);
            if (left) for (int i = total; i < width; i++) emit(o, ' ');
            continue;
        }
        case 'f': (void)va_arg(ap, double); s = "?"; n = 1; break;
        case 'c': tmp[0] = va_arg(ap, int); n = 1; break;
        case 's':
            s = va_arg(ap, const char *);
            if (!s) s = "(null)";
            while ((prec < 0 || n < prec) && s[n]) n++;
            break;
        case '%': emit(o, '%'); continue;
        default: continue;
        }
        if (!left) for (int i = n; i < width; i++) emit(o, ' ');
        for (int i = 0; i < n; i++) emit(o, s[i]);
        if (left) for (int i = n; i < width; i++) emit(o, ' ');
    }
    return o->len;
}
int vsnprintf(char *b, size_t cap, const char *f, va_list ap)
{
    struct out o = {b, cap, 0, 0};
    int n = vfmt(&o, f, ap);
    if (cap) b[(size_t)n < cap ? (size_t)n : cap - 1] = 0;
    return n;
}
int snprintf(char *b, size_t cap, const char *f, ...)
{
    va_list ap; va_start(ap, f);
    int n = vsnprintf(b, cap, f, ap);
    va_end(ap); return n;
}
int sprintf(char *b, const char *f, ...)
{
    va_list ap; va_start(ap, f);
    int n = vsnprintf(b, 1u << 20, f, ap);
    va_end(ap); return n;
}
int vfprintf(FILE *fp, const char *f, va_list ap)
{
    struct out o = {0, 0, 0, 1};
    if (fp->kind != 1 && fp->kind != 2) return 0;
    return vfmt(&o, f, ap);
}
int vprintf(const char *f, va_list ap) { return vfprintf(stdout, f, ap); }
int printf(const char *f, ...)
{
    va_list ap; va_start(ap, f);
    int n = vfprintf(stdout, f, ap);
    va_end(ap); return n;
}
int fprintf(FILE *fp, const char *f, ...)
{
    va_list ap; va_start(ap, f);
    int n = vfprintf(fp, f, ap);
    va_end(ap); return n;
}
int puts(const char *s) { while (*s) con_put(*s++); con_put('\n'); return 0; }
int putchar(int c) { con_put(c); return c; }
int fflush(FILE *f) { (void)f; con_flush(); return 0; }

/* ---- files: only the WAD exists, and it is memory mapped ---- */
static int is_wad(const char *n)
{
    size_t l = strlen(n);
    return l >= 9 && !strcasecmp(n + l - 9, "doom1.wad");
}
FILE *fopen(const char *n, const char *mode)
{
    if (mode[0] == 'r' && is_wad(n)) { f_wad.pos = 0; return &f_wad; }
    errno = ENOENT;
    return NULL;
}
int fclose(FILE *f) { (void)f; return 0; }
size_t fread(void *b, size_t s, size_t n, FILE *f)
{
    if (f->kind != 3 || !s) return 0;
    size_t want = s * n, have = WAD_SIZE - f->pos;
    if (want > have) want = have;
    memcpy(b, (const char *)WAD_BASE + f->pos, want);
    f->pos += want;
    return want / s;
}
size_t fwrite(const void *b, size_t s, size_t n, FILE *f)
{
    if (f->kind == 1 || f->kind == 2)
        for (size_t i = 0; i < s * n; i++) con_put(((const char *)b)[i]);
    return n;
}
int fseek(FILE *f, long o, int w)
{
    f->pos = w == SEEK_SET ? o : w == SEEK_CUR ? f->pos + o : (long)WAD_SIZE + o;
    return 0;
}
long ftell(FILE *f) { return f->pos; }
int feof(FILE *f) { return f->kind != 3 || f->pos >= (long)WAD_SIZE; }
int fileno(FILE *f) { return f->kind; }
int isatty(int fd) { (void)fd; return 0; }
int remove(const char *n) { (void)n; return -1; }
int rename(const char *a, const char *b) { (void)a; (void)b; return -1; }
int mkdir(const char *n, mode_t m) { (void)n; (void)m; return -1; }
int system(const char *c) { (void)c; return -1; }
char *getenv(const char *n) { (void)n; return NULL; }
int sscanf(const char *s, const char *f, ...) { (void)s; (void)f; return 0; }
int fscanf(FILE *s, const char *f, ...) { (void)s; (void)f; return -1; }
void exit(int code) { con_flush(); guest_exit(code); }
void abort(void) { exit(134); }

/* Doom only touches floating point for config text and the timedemo fps line,
   never for gameplay or drawing, so these are stubs, not soft-float. */
double atof(const char *s) { (void)s; return 0; }
double sin(double x) { return x; }
double tan(double x) { return x; }
double atan(double x) { return x; }
uint64_t __extendsfdf2(uint32_t a) { (void)a; return 0; }
uint32_t __truncdfsf2(uint64_t a) { (void)a; return 0; }
uint32_t __floatsisf(int a) { (void)a; return 0; }
uint32_t __mulsf3(uint32_t a, uint32_t b) { (void)a; (void)b; return 0; }
uint32_t __divsf3(uint32_t a, uint32_t b) { (void)a; (void)b; return 0; }
double fabs(double x) { return x; }
uint32_t __subsf3(uint32_t a, uint32_t b) { (void)a; (void)b; return 0; }
uint32_t __addsf3(uint32_t a, uint32_t b) { (void)a; (void)b; return 0; }
int __ltdf2(uint64_t a, uint64_t b) { (void)a; (void)b; return 0; }
