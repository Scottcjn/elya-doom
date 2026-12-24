"""ELF reading, RISC-V decoding and liveness for the Doom guest."""
import bisect
import collections
import struct

ALL = 0xFFFFFFFE


class Elf:
    def __init__(self, path):
        d = open(path, "rb").read()
        self.entry = struct.unpack_from("<I", d, 24)[0]
        shoff = struct.unpack_from("<I", d, 32)[0]
        shn, shstr = struct.unpack_from("<HH", d, 48)
        sh = [struct.unpack_from("<10I", d, shoff + i * 40) for i in range(shn)]
        name = lambda tab, o: d[sh[tab][4] + o: d.index(b"\0", sh[tab][4] + o)].decode()
        self.sec = {}
        symtab = None
        for s in sh:
            n = name(shstr, s[0])
            self.sec[n] = (s[3], d[s[4]:s[4] + s[5]] if s[1] != 8 else b"\0" * s[5])
            if s[1] == 2:
                symtab = s
        self.text_base, self.text = self.sec[".text"]
        self.syms, syms = {}, []
        for i in range(symtab[5] // 16):
            nm, val, size, info, _, shndx = struct.unpack_from("<IIIBBH", d, symtab[4] + i * 16)
            s = name(symtab[6], nm)
            syms.append(val)
            if info & 15 == 2:
                self.syms[val] = s
        lo, hi = self.text_base, self.text_base + len(self.text)
        # Code addresses that data or code can hold: jump tables, function pointers.
        self.taken = set()
        for s in sh:
            if s[1] != 4:
                continue
            for i in range(s[5] // 12):
                _, info, add = struct.unpack_from("<IIi", d, s[4] + i * 12)
                t = syms[info >> 8] + add
                if info & 255 in (1, 26, 23, 20) and lo <= t < hi:
                    self.taken.add(t)

    def image(self):
        """Initial RAM: rodata + data (bss is zero)."""
        base = self.sec[".rodata"][0]
        end = self.sec[".data"][0] + len(self.sec[".data"][1])
        ram = bytearray(end - base)
        for n in (".rodata", ".data"):
            a, b = self.sec[n]
            ram[a - base:a - base + len(b)] = b
        return base, bytes(ram)


BR = {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}
LD = {0: "lb", 1: "lh", 2: "lw", 4: "lbu", 5: "lhu"}
OPI = {0: "add", 2: "slt", 3: "sltu", 4: "xor", 6: "or", 7: "and"}
OPR = {
    0x000: "add", 0x100: "sub", 0x001: "sll", 0x002: "slt", 0x003: "sltu", 0x004: "xor", 0x005: "srl", 0x105: "sra",
    0x006: "or", 0x007: "and", 0x008: "mul", 0x009: "mulh", 0x00A: "mulhsu", 0x00B: "mulhu", 0x00C: "div",
    0x00D: "divu", 0x00E: "rem", 0x00F: "remu", 0x082: "sh1add", 0x084: "sh2add", 0x086: "sh3add", 0x107: "andn",
    0x106: "orn", 0x104: "xnor", 0x02C: "min", 0x02D: "minu", 0x02E: "max", 0x02F: "maxu", 0x024: "zext.h",
    0x181: "rol", 0x185: "ror", 0x0A1: "bset", 0x121: "bclr", 0x1A1: "binv", 0x125: "bext",
}


def sx(v, n):
    return v - (1 << n) if v >> (n - 1) & 1 else v


def decode(w, pc):
    """-> (op, rd, rs1, rs2, imm). Immediate forms get an 'i' suffix and rs2 = -1."""
    op, rd, f3, rs1, rs2, f7 = w & 127, w >> 7 & 31, w >> 12 & 7, w >> 15 & 31, w >> 20 & 31, w >> 25
    imm = sx(w >> 20, 12)
    if op == 0x37:
        return "li", rd, 0, 0, w & 0xFFFFF000
    if op == 0x17:
        return "li", rd, 0, 0, (pc + (w & 0xFFFFF000)) & 0xFFFFFFFF
    if op == 0x6F:
        o = sx((w >> 31) << 20 | (w >> 12 & 255) << 12 | (w >> 20 & 1) << 11 | (w >> 21 & 1023) << 1, 21)
        return "jal", rd, 0, 0, pc + o
    if op == 0x67:
        return "jalr", rd, rs1, 0, imm
    if op == 0x63:
        o = sx((w >> 31) << 12 | (w >> 7 & 1) << 11 | (w >> 25 & 63) << 5 | (w >> 8 & 15) << 1, 13)
        return BR[f3], 0, rs1, rs2, pc + o
    if op == 0x03:
        return LD[f3], rd, rs1, 0, imm
    if op == 0x23:
        return ("sb", "sh", "sw")[f3], 0, rs1, rs2, sx(f7 << 5 | rd, 12)
    if op == 0x13:
        if f3 in OPI:
            return OPI[f3] + "i", rd, rs1, -1, imm
        if f3 == 1:
            if f7 == 0x30:
                return {0: "clz", 1: "ctz", 2: "cpop", 4: "sext.b", 5: "sext.h"}[rs2], rd, rs1, 0, 0
            return {0: "slli", 0x14: "bseti", 0x24: "bclri", 0x34: "binvi"}[f7], rd, rs1, -1, rs2
        if f7 == 0x34:
            return "rev8", rd, rs1, 0, 0
        if f7 == 0x14:
            return "orc.b", rd, rs1, 0, 0
        return {0: "srli", 0x20: "srai", 0x24: "bexti", 0x30: "rori"}[f7], rd, rs1, -1, rs2
    if op == 0x33:
        return OPR[f7 << 3 | f3], rd, rs1, rs2, 0
    if op == 0x0B:
        return ("fxmul", "fxdivu")[f3], rd, rs1, rs2, 0
    if w == 0x73:
        return "ecall", 0, 0, 0, 0
    if op == 0x0F:
        return "nop", 0, 0, 0, 0
    raise ValueError(f"cannot decode {w:08x} at {pc:x}")


BRANCH = set(BR.values())
STORE = {"sb": 1, "sh": 2, "sw": 4}
LOAD = {"lb": 1, "lh": 2, "lw": 4, "lbu": 1, "lhu": 2}


def uses(i):
    op, rd, a, b, _ = i
    if op in ("li", "jal", "nop"):
        return 0
    if op == "ecall":
        return 1 << 17 | 1 << 10 | 1 << 11 | 1 << 12
    m = 1 << a
    if b > 0 and op not in LOAD and op != "jalr":
        m |= 1 << b
    return m & ALL


def liveness(elf, code):
    """Which registers can still matter, before each instruction and after each jump.

    Whole-program: a call flows into the callee, a return flows to every place its
    function is called from. No calling-convention assumptions, so even leftover
    values that varargs functions spill to the stack come out identical.
    """
    base, n = elf.text_base, len(code)
    starts = sorted(elf.syms)
    func = lambda k: starts[bisect.bisect_right(starts, base + 4 * k) - 1]
    entries = {t for t in elf.taken if t in elf.syms}
    tgt, sites, tails, icalls = {}, collections.defaultdict(set), collections.defaultdict(set), set()
    for k, (op, rd, a, _, imm) in enumerate(code):
        if op == "jal":
            t = imm
        elif op == "jalr":
            pi = code[k - 1]
            t = pi[4] + imm if pi[0] == "li" and pi[1] == a else None  # auipc/lui + jalr pair
        else:
            continue
        tgt[k] = t
        if rd:
            (sites[t] if t is not None else icalls).add(k + 1)
        elif t in elf.syms:
            tails[t].add(func(k))
        elif t is None and a != 1:
            for e in entries:
                tails[e].add(func(k))
    for e in entries:
        sites[e] |= icalls
    back = collections.defaultdict(set)  # function -> return points, through tail calls
    for f in starts:
        seen, todo = set(), [f]
        while todo:
            g = todo.pop()
            if g not in seen:
                seen.add(g)
                back[f] |= sites[g]
                todo += tails[g]
    local = collections.defaultdict(list)
    for t in elf.taken:
        if t not in entries:
            local[func((t - base) >> 2)].append((t - base) >> 2)
    ent = [(e - base) >> 2 for e in entries]
    live, out = [0] * (n + 1), [0] * (n + 1)
    fk = [func(k) if code[k][0] == "jalr" else 0 for k in range(n)]
    changed = True
    while changed:
        changed = False
        for k in range(n - 1, -1, -1):
            i = code[k]
            op, rd, a, _, imm = i
            if op in BRANCH:
                o = live[k + 1] | live[(imm - base) >> 2]
            elif op == "jal" or op == "jalr" and tgt[k] is not None:
                o = live[(tgt[k] - base) >> 2]
            elif op == "jalr":
                o = 0
                if rd or a != 1:
                    for e in ent:
                        o |= live[e]
                    if not rd:
                        for t in local[fk[k]]:
                            o |= live[t]
                else:
                    for t in back[fk[k]]:
                        o |= live[t]
            else:
                o = live[k + 1]
            out[k] = o
            v = (o & ~(1 << rd) | uses(i)) & ALL
            if v != live[k]:
                live[k] = v
                changed = True
    return live, out


def load(path):
    e = Elf(path)
    words = struct.unpack(f"<{len(e.text) // 4}I", e.text)
    code = [decode(w, e.text_base + 4 * k) for k, w in enumerate(words)]
    return e, code


if __name__ == "__main__":
    import sys, time
    t = time.time()
    e, code = load(sys.argv[1])
    print(len(code), "instructions;", len(e.taken), "addresses taken;", hex(e.entry))
    print(collections.Counter(c[0] for c in code).most_common())
    lv, _ = liveness(e, code)
    print("avg live regs", sum(bin(x).count("1") for x in lv) / len(lv), f"{time.time() - t:.1f}s")
