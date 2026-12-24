/* What the Doom guest and the host agree on. */
#ifndef GUEST_H
#define GUEST_H
#include <stdint.h>

#define WAD_BASE 0x00A00000u
#define WAD_SIZE (((uint32_t *)WAD_BASE)[2] + 16 * ((uint32_t *)WAD_BASE)[1]) /* its directory comes last */

/* The host writes here: the clock, key events, and the boot command line. */
#define MAILBOX 0x00F00000u
#define NSENSE 136
struct mailbox {
    volatile uint32_t time_ms;
    volatile uint32_t key_head;
    volatile uint8_t key_ring[128]; /* 64 events of (pressed, key) */
    char cmdline[256];
    volatile uint32_t ask; /* bump it and Doom describes the scene */
    volatile int32_t px, py; /* where the player stands, map units */
    /* the reflex net's side: the host sets a goal and turns the head, the game reports back */
    volatile int32_t mouse_dx;
    volatile uint32_t mouse_btn, mind_on, goal_seq, goal_kind, goal_arg, stance; /* host writes */
    volatile uint32_t tic, status, plan_seq, path_left;                          /* game writes */
    volatile int16_t sense[NSENSE];
    volatile int16_t way[24][2];
};
#ifdef NATIVE
extern struct mailbox guest_mailbox;
#define MB (&guest_mailbox)
#else
#define MB ((struct mailbox *)MAILBOX)
#endif

#ifndef NATIVE
enum { SYS_EXIT = 0, SYS_WRITE = 1, SYS_FRAME = 2, SYS_SLEEP = 3, SYS_SOUND = 4 };

static inline uint32_t guest_call(uint32_t n, uint32_t a, uint32_t b, uint32_t c)
{
    register uint32_t a7 __asm__("a7") = n;
    register uint32_t a0 __asm__("a0") = a;
    register uint32_t a1 __asm__("a1") = b;
    register uint32_t a2 __asm__("a2") = c;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a7), "r"(a1), "r"(a2) : "memory");
    return a0;
}
static inline void guest_write(const char *p, int n) { guest_call(SYS_WRITE, (uint32_t)p, n, 0); }
static inline void __attribute__((noreturn)) guest_exit(int code)
{
    for (;;) guest_call(SYS_EXIT, code, 0, 0);
}

/* Two custom instructions for Doom's 16.16 fixed point. */
static inline int32_t fxmul(int32_t a, int32_t b)
{
    int32_t r;
    __asm__(".insn r 0x0b, 0, 0, %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r; /* (int64)a * b >> 16 */
}
static inline uint32_t fxdivu(uint32_t a, uint32_t b)
{
    uint32_t r;
    __asm__(".insn r 0x0b, 1, 0, %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r; /* ((uint64)a << 16) / b */
}
#endif /* NATIVE */
#endif
