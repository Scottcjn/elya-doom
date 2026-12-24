"""Every operation against plain Python arithmetic, on random and nasty operands."""
import random
import sys

from evaluate import evaluate
from trace import Program, Trace

M, H = 1 << 32, 1 << 31
s = lambda v: v - M if v >= H else v
tr = lambda a, b: int(a / b) if abs(a) < 1 << 50 and abs(b) < 1 << 50 and False else (abs(a) // abs(b)) * (1 if (a < 0) == (b < 0) else -1)
rot = lambda a, k: (a >> k | a << (32 - k)) % M

GOLD = {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "sll": lambda a, b: a << (b & 31),
    "slt": lambda a, b: s(a) < s(b), "sltu": lambda a, b: a < b, "xor": lambda a, b: a ^ b,
    "srl": lambda a, b: a >> (b & 31), "sra": lambda a, b: s(a) >> (b & 31), "or": lambda a, b: a | b,
    "and": lambda a, b: a & b, "mul": lambda a, b: a * b, "mulh": lambda a, b: s(a) * s(b) >> 32,
    "mulhu": lambda a, b: a * b >> 32, "mulhsu": lambda a, b: s(a) * b >> 32,
    "div": lambda a, b: tr(s(a), s(b)) if b else -1, "divu": lambda a, b: a // b if b else -1,
    "rem": lambda a, b: s(a) - tr(s(a), s(b)) * s(b) if b else a, "remu": lambda a, b: a % b if b else a,
    "sh1add": lambda a, b: a * 2 + b, "sh2add": lambda a, b: a * 4 + b, "sh3add": lambda a, b: a * 8 + b,
    "andn": lambda a, b: a & ~b, "orn": lambda a, b: a | ~b, "xnor": lambda a, b: ~(a ^ b),
    "min": lambda a, b: min(s(a), s(b)), "max": lambda a, b: max(s(a), s(b)), "minu": min, "maxu": max,
    "zext.h": lambda a, b: a & 65535, "sext.h": lambda a, b: (a & 65535) - (65536 if a & 32768 else 0),
    "sext.b": lambda a, b: (a & 255) - (256 if a & 128 else 0), "bset": lambda a, b: a | 1 << (b & 31),
    "bclr": lambda a, b: a & ~(1 << (b & 31)), "binv": lambda a, b: a ^ 1 << (b & 31),
    "bext": lambda a, b: a >> (b & 31) & 1, "rev8": lambda a, b: int.from_bytes(a.to_bytes(4, "little"), "big"),
    "clz": lambda a, b: 32 - a.bit_length(), "cpop": lambda a, b: bin(a).count("1"),
    "fxmul": lambda a, b: s(a) * s(b) >> 16, "fxdivu": lambda a, b: (a << 16) // b if b else -1,
}
IMM = {"addi": "add", "slti": "slt", "sltui": "sltu", "xori": "xor", "ori": "or", "andi": "and"}
SHI = {"slli": "sll", "srli": "srl", "srai": "sra", "bexti": "bext", "bseti": "bset", "bclri": "bclr", "binvi": "binv"}
BRG = {"beq": lambda a, b: a == b, "bne": lambda a, b: a != b, "blt": lambda a, b: s(a) < s(b),
       "bge": lambda a, b: s(a) >= s(b), "bltu": lambda a, b: a < b, "bgeu": lambda a, b: a >= b}


class Fake:
    text_base = 0x1000


def prog(ins):
    code = ins + [("ecall", 0, 0, 0, 0)]
    return Program(Fake, code, [0xFFFFFFFE] * 5000)


NASTY = [0, 1, 2, 3, 15, 16, 127, 128, 255, 256, 32767, 32768, 65535, 65536, 65537, H - 1, H, H + 1, M - 1, M - 2,
         M - 65536, 0x00FF00FF, 0x12345678, 0xDEADBEEF, 0x80008000, 0x7FFF8000]


def rnd():
    return random.choice(NASTY) if random.random() < .5 else random.getrandbits(random.choice([4, 8, 16, 24, 32]))


def run(ins, n, regs=(5, 6), mem=None):
    t = Trace(prog(ins), 0x1000, limit=200, max_level=10**6, max_dims=10**6)
    for _ in range(n):
        R = [0] * 32
        for r in regs:
            R[r] = rnd()
        yield t, R, evaluate(t, R, mem)


def check(name, ins, gold, n=300):
    for t, R, (wr, _, _) in run(ins, n):
        want = int(gold(R[5], R[6])) % M
        if wr.get(7) != want:
            sys.exit(f"FAIL {name}: a={R[5]:x} b={R[6]:x} got {wr.get(7)} want {want}")


def machine(ins, R):
    R = list(R)
    for op, rd, a, b, imm in ins:
        if op in GOLD:
            R[rd] = int(GOLD[op](R[a], R[b])) % M
        elif op in IMM:
            R[rd] = int(GOLD[IMM[op]](R[a], imm % M)) % M
        elif op in SHI:
            R[rd] = int(GOLD[SHI[op]](R[a], imm)) % M
        elif op == "rori":
            R[rd] = rot(R[a], imm)
        elif op == "li":
            R[rd] = imm % M
    return R


if __name__ == "__main__":
    random.seed(1)
    for op, g in GOLD.items():
        check(op, [(op, 7, 5, 6, 0)], g)
        check(op + " same", [(op, 7, 5, 5, 0)], lambda a, b, g=g: g(a, a), 60)
    for op, g in IMM.items():
        for imm in (0, 1, -1, 7, 8, 255, 256, 2047, -2048, -16, 100):
            check(op, [(op, 7, 5, -1, imm)], lambda a, b, g=g, i=imm: GOLD[g](a, i % M), 80)
    for op, g in SHI.items():
        for k in (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 25, 31):
            check(op, [(op, 7, 5, -1, k)], lambda a, b, g=g, k=k: GOLD[g](a, k), 60)
    for k in range(1, 32):
        check("rori", [("rori", 7, 5, -1, k)], lambda a, b, k=k: rot(a, k), 40)
    for op, g in BRG.items():
        for t, R, (_, _, nx) in run([(op, 0, 5, 6, 0x2000)], 400):
            assert nx == (0x2000 if g(R[5], R[6]) else 0x1004), (op, R[5], R[6], nx)
    # const operands go through different code: li a side, then operate
    for op, g in GOLD.items():
        for c in NASTY:
            check(op + " const", [("li", 6, 0, 0, c), (op, 7, 5, 6, 0)], lambda a, b, g=g, c=c: g(a, c), 12)
            check(op + " const", [("li", 5, 0, 0, c), (op, 7, 5, 6, 0)], lambda a, b, g=g, c=c: g(c, b), 12)
    # random programs, comparing every register
    ops = [o for o in GOLD if o not in ("clz", "cpop")]
    for trial in range(4000):
        ins = []
        for _ in range(random.randint(2, 9)):
            o = random.choice(ops + list(IMM) * 2 + list(SHI) * 2 + ["rori", "li"])
            rd, a, b = random.randint(5, 9), random.randint(5, 9), random.randint(5, 9)
            if o in GOLD:
                ins.append((o, rd, a, b, 0))
            elif o in IMM:
                ins.append((o, rd, a, -1, random.randint(-2048, 2047)))
            elif o == "li":
                ins.append((o, rd, 0, 0, rnd()))
            else:
                ins.append((o, rd, a, -1, random.randint(o == "rori", 31)))
        for t, R, (wr, _, _) in run(ins, 6, (5, 6, 7, 8, 9)):
            G = machine(ins, R)
            for r, v in wr.items():
                assert v == G[r], (trial, ins, [hex(x) for x in R[5:10]], r, v, G[r])
    # loads, stores and forwarding
    mem = [random.randrange(256) for _ in range(4096)]
    for op, n, sg in (("lb", 1, 1), ("lh", 2, 1), ("lw", 4, 0), ("lbu", 1, 0), ("lhu", 2, 0)):
        for off in range(9):
            t = Trace(prog([(op, 7, 5, 0, off), ("srli", 8, 7, -1, 3), ("sw", 0, 6, 7, 4), ("sh", 0, 6, 8, 8)]), 0x1000)
            for base in (100, 777, 2001):
                R = [0] * 32
                R[5], R[6] = base, 3000
                wr, st, _ = evaluate(t, R, mem)
                v = int.from_bytes(bytes(mem[base + off:base + off + n]), "little", signed=bool(sg)) % M
                assert wr[7] == v and wr[8] == v >> 3
                assert [st[3004 + i] for i in range(4)] == list(v.to_bytes(4, "little"))
                assert [st[3008 + i] for i in range(2)] == list((v >> 3 & 65535).to_bytes(2, "little"))
    print("all operations exact")
