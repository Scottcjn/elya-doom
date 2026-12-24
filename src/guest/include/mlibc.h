/* Tiny freestanding libc for the Doom guest. */
#ifndef MLIBC_H
#define MLIBC_H
#include <stddef.h>
#include <stdarg.h>
#include <stdint.h>
typedef int ssize_t;
typedef long off_t;
typedef int mode_t;
typedef struct mfile FILE;
extern FILE *stdin, *stdout, *stderr;
#define EOF (-1)
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
#define EXIT_SUCCESS 0
#define EXIT_FAILURE 1
#define RAND_MAX 32767
FILE *fopen(const char *, const char *);
int fclose(FILE *);
size_t fread(void *, size_t, size_t, FILE *);
size_t fwrite(const void *, size_t, size_t, FILE *);
int fseek(FILE *, long, int);
long ftell(FILE *);
int feof(FILE *);
int fflush(FILE *);
int fileno(FILE *);
int isatty(int);
int fprintf(FILE *, const char *, ...);
int vfprintf(FILE *, const char *, va_list);
int printf(const char *, ...);
int vprintf(const char *, va_list);
int sprintf(char *, const char *, ...);
int snprintf(char *, size_t, const char *, ...);
int vsnprintf(char *, size_t, const char *, va_list);
int sscanf(const char *, const char *, ...);
int fscanf(FILE *, const char *, ...);
int puts(const char *);
int putchar(int);
int remove(const char *);
int rename(const char *, const char *);
int mkdir(const char *, mode_t);
int system(const char *);
char *getenv(const char *);
void exit(int) __attribute__((noreturn));
void abort(void) __attribute__((noreturn));
void *malloc(size_t);
void *calloc(size_t, size_t);
void *realloc(void *, size_t);
void free(void *);
int atoi(const char *);
double atof(const char *);
long strtol(const char *, char **, int);
int abs(int);
void *memcpy(void *, const void *, size_t);
void *memmove(void *, const void *, size_t);
void *memset(void *, int, size_t);
int memcmp(const void *, const void *, size_t);
size_t strlen(const char *);
int strcmp(const char *, const char *);
int strncmp(const char *, const char *, size_t);
int strcasecmp(const char *, const char *);
int strncasecmp(const char *, const char *, size_t);
char *strcpy(char *, const char *);
char *strncpy(char *, const char *, size_t);
char *strcat(char *, const char *);
char *strchr(const char *, int);
char *strrchr(const char *, int);
char *strstr(const char *, const char *);
char *strdup(const char *);
int toupper(int);
int tolower(int);
int isspace(int);
int isprint(int);
int isdigit(int);
int isalpha(int);
int isupper(int);
double sin(double);
double tan(double);
double atan(double);
double fabs(double);
#define assert(x) ((void)0)
extern int errno;
#define ENOENT 2
#define EISDIR 21
#define PRIi64 "lld"
#endif
