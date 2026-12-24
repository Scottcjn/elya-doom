/* Reference machine: an ordinary RV32IM+Zba/Zbb/Zbs interpreter with Doom's two
   fixed-point instructions. It is the answer key; the network never uses it. */
#ifndef RVREF_H
#define RVREF_H
#include <stdint.h>
#include <string.h>

typedef struct {
    uint32_t x[32], pc;
    uint8_t *mem; /* 16 MiB */
    uint64_t count;
    int trap;     /* 1 = ecall, 2 = illegal */
    uint32_t st_addr[512], st_len[512], nst; /* stores since the caller last cleared nst */
} rvref;

#define RV_MEM (1u << 24)

static inline uint32_t rv_ld32(const uint8_t *m, uint32_t a) { uint32_t v; memcpy(&v, m + (a & (RV_MEM - 1)), 4); return v; }

static int rv_step(rvref *s)
{
    uint32_t in = rv_ld32(s->mem, s->pc), pc = s->pc, npc = pc + 4;
    uint32_t op = in & 0x7f, rd = in >> 7 & 31, f3 = in >> 12 & 7, rs1 = in >> 15 & 31, rs2 = in >> 20 & 31, f7 = in >> 25;
    uint32_t a = s->x[rs1], b = s->x[rs2], r = 0;
    int32_t imm = (int32_t)in >> 20;
    int wr = 1;
    s->trap = 0;
    switch (op) {
    case 0x37: r = in & 0xfffff000; break;
    case 0x17: r = pc + (in & 0xfffff000); break;
    case 0x6f: {
        int32_t o = ((int32_t)(in & 0x80000000) >> 11) | (in & 0xff000) | (in >> 9 & 0x800) | (in >> 20 & 0x7fe);
        r = pc + 4; npc = pc + o; break;
    }
    case 0x67: r = pc + 4; npc = (a + imm) & ~1u; break;
    case 0x63: {
        int32_t o = ((int32_t)(in & 0x80000000) >> 19) | (in << 4 & 0x800) | (in >> 20 & 0x7e0) | (in >> 7 & 0x1e);
        int t;
        switch (f3) {
        case 0: t = a == b; break;
        case 1: t = a != b; break;
        case 4: t = (int32_t)a < (int32_t)b; break;
        case 5: t = (int32_t)a >= (int32_t)b; break;
        case 6: t = a < b; break;
        case 7: t = a >= b; break;
        default: goto illegal;
        }
        if (t) npc = pc + o;
        wr = 0; break;
    }
    case 0x03: {
        uint32_t ad = (a + imm) & (RV_MEM - 1);
        const uint8_t *m = s->mem + ad;
        switch (f3) {
        case 0: r = (int8_t)m[0]; break;
        case 1: r = (int16_t)(m[0] | m[1] << 8); break;
        case 2: memcpy(&r, m, 4); break;
        case 4: r = m[0]; break;
        case 5: r = m[0] | m[1] << 8; break;
        default: goto illegal;
        }
        break;
    }
    case 0x23: {
        uint32_t ad = (a + (((int32_t)in >> 25 << 5) | rd)) & (RV_MEM - 1);
        memcpy(s->mem + ad, &b, f3 == 0 ? 1 : f3 == 1 ? 2 : 4);
        if (f3 > 2) goto illegal;
        if (s->nst < 512) { s->st_addr[s->nst] = ad; s->st_len[s->nst++] = 1u << f3; }
        wr = 0; break;
    }
    case 0x13: {
        uint32_t sh = rs2;
        switch (f3) {
        case 0: r = a + imm; break;
        case 2: r = (int32_t)a < imm; break;
        case 3: r = a < (uint32_t)imm; break;
        case 4: r = a ^ imm; break;
        case 6: r = a | imm; break;
        case 7: r = a & imm; break;
        case 1:
            if (f7 == 0) r = a << sh;
            else if (f7 == 0x14) r = a | 1u << sh;
            else if (f7 == 0x24) r = a & ~(1u << sh);
            else if (f7 == 0x34) r = a ^ 1u << sh;
            else if (f7 == 0x30 && sh == 0) r = a ? __builtin_clz(a) : 32;
            else if (f7 == 0x30 && sh == 1) r = a ? __builtin_ctz(a) : 32;
            else if (f7 == 0x30 && sh == 2) r = __builtin_popcount(a);
            else if (f7 == 0x30 && sh == 4) r = (int8_t)a;
            else if (f7 == 0x30 && sh == 5) r = (int16_t)a;
            else goto illegal;
            break;
        case 5:
            if (f7 == 0) r = a >> sh;
            else if (f7 == 0x20) r = (int32_t)a >> sh;
            else if (f7 == 0x24) r = a >> sh & 1;
            else if (f7 == 0x30) r = sh ? a >> sh | a << (32 - sh) : a;
            else if (f7 == 0x34 && sh == 0x18) r = __builtin_bswap32(a);
            else if (f7 == 0x14 && sh == 7) {
                for (int i = 0; i < 4; i++) if (a >> i * 8 & 255) r |= 255u << i * 8;
            } else goto illegal;
            break;
        }
        break;
    }
    case 0x33: {
        uint32_t sh = b & 31;
        switch (f7 << 3 | f3) {
        case 0x000: r = a + b; break;
        case 0x100: r = a - b; break;
        case 0x001: r = a << sh; break;
        case 0x002: r = (int32_t)a < (int32_t)b; break;
        case 0x003: r = a < b; break;
        case 0x004: r = a ^ b; break;
        case 0x005: r = a >> sh; break;
        case 0x105: r = (int32_t)a >> sh; break;
        case 0x006: r = a | b; break;
        case 0x007: r = a & b; break;
        case 0x008: r = a * b; break;
        case 0x009: r = (uint64_t)((int64_t)(int32_t)a * (int32_t)b) >> 32; break;
        case 0x00a: r = (uint64_t)((int64_t)(int32_t)a * (uint64_t)b) >> 32; break;
        case 0x00b: r = (uint64_t)a * b >> 32; break;
        case 0x00c: r = !b ? ~0u : (a == 0x80000000 && b == ~0u) ? a : (uint32_t)((int32_t)a / (int32_t)b); break;
        case 0x00d: r = !b ? ~0u : a / b; break;
        case 0x00e: r = !b ? a : (a == 0x80000000 && b == ~0u) ? 0 : (uint32_t)((int32_t)a % (int32_t)b); break;
        case 0x00f: r = !b ? a : a % b; break;
        case 0x082: r = b + (a << 1); break;
        case 0x084: r = b + (a << 2); break;
        case 0x086: r = b + (a << 3); break;
        case 0x107: r = a & ~b; break;
        case 0x106: r = a | ~b; break;
        case 0x104: r = ~(a ^ b); break;
        case 0x02c: r = (int32_t)a < (int32_t)b ? a : b; break;
        case 0x02d: r = a < b ? a : b; break;
        case 0x02e: r = (int32_t)a > (int32_t)b ? a : b; break;
        case 0x02f: r = a > b ? a : b; break;
        case 0x024: r = a & 0xffff; break;
        case 0x181: r = sh ? a << sh | a >> (32 - sh) : a; break;
        case 0x185: r = sh ? a >> sh | a << (32 - sh) : a; break;
        case 0x0a1: r = a | 1u << sh; break;
        case 0x121: r = a & ~(1u << sh); break;
        case 0x1a1: r = a ^ 1u << sh; break;
        case 0x125: r = a >> sh & 1; break;
        default: goto illegal;
        }
        break;
    }
    case 0x0b:
        if (f7) goto illegal;
        if (f3 == 0) r = (uint64_t)((int64_t)(int32_t)a * (int32_t)b) >> 16;
        else if (f3 == 1) r = b ? (uint32_t)(((uint64_t)a << 16) / b) : ~0u;
        else goto illegal;
        break;
    case 0x73:
        if (in != 0x73) goto illegal;
        s->trap = 1; wr = 0; break;
    case 0x0f: wr = 0; break;
    default:
    illegal:
        s->trap = 2;
        return 2;
    }
    if (wr && rd) s->x[rd] = r;
    s->pc = npc;
    s->count++;
    return s->trap;
}
#endif
