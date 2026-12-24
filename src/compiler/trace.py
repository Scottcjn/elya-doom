"""Turn a run of Doom's instructions into one expert."""
from neurons import H, K, M, Expert, Lin, Load, Src, Steps, Val
from rv import BRANCH, LOAD, STORE, uses

SP = 2


class Trace:
    """expert, register writes, byte stores, and the next token as a linear form."""

    def __init__(self, prog, pc0, limit=40, max_level=70, max_dims=900):
        self.p, self.pc0 = prog, pc0
        self.e = Expert()
        self.regs, self.init, self.stores, self.memo = {}, {}, [], {}
        self.succ, self.n, self.yields = [], 0, False
        self.run(limit, max_level, max_dims)

    def R(self, r):
        if r == 0:
            return K(0)
        if r not in self.regs:
            self.regs[r] = self.init[r] = self.e.reg(r)
        return self.regs[r]

    def addr(self, v, imm):
        """Address as a linear form. A valid address is below 2^24, so small overshoot cannot wrap."""
        lin, lo, hi = self.e.lazy(v)
        if lo + imm <= -(M - (1 << 24)) or hi + imm >= M + 0x100000 or len(lin.t) > 7:
            lin = self.e.canon(v)
        return lin.plus(imm)

    def clash(self, key, off, n):
        """Look back through this trace's own stores: a value to forward, False, or None = must cut."""
        sp = frozenset({(self.e.reads[SP], 1)}) if SP in self.e.reads else None
        for skey, soff, sn, val, _ in reversed(self.stores):
            if skey == key:
                if off + n <= soff or soff + sn <= off:
                    continue
                return val if off == soff and n == sn else None
            if {skey, key} == {frozenset(), sp}:  # a global is never on the stack
                continue
            return None
        return False

    def load(self, op, a, imm):
        e, n = self.e, LOAD[op]
        lin = self.addr(self.R(a), imm)
        key = lin.key()
        hit = self.clash(key, lin.c, n)
        if hit is None:
            return None
        if hit is not False:
            w = hit
        else:
            k = ("l", key, lin.c, n)
            w = self.memo.get(k)
            if w is None:
                ld = Load(e, lin, n)
                e.ops.append(ld)
                src = [None] * n

                def byte(i):
                    if src[i] is None:
                        src[i] = Src(e, ld.row(tuple(int(j == i) for j in range(n))), 255)
                    return src[i]
                w = Val(bf=lambda: [(byte(i >> 3), i & 7, 0) if i < 8 * n else 0 for i in range(32)])
                w.lin, w.lo, w.hi = ld.row(tuple(256 ** i for i in range(n))), 0, 256 ** n - 1
                self.memo[k] = w
        if op in ("lb", "lh"):
            m = 8 * n
            return e.remap(w, lambda b: b[:m] + [b[m - 1]] * (32 - m))
        if hit is not False and n < 4:
            m = 8 * n
            return e.remap(w, lambda b: b[:m] + [0] * (32 - m))
        return w

    def run(self, limit, max_level, max_dims):
        p, e, R = self.p, self.e, self.R
        pc, live = self.pc0, None
        while True:
            if self.n and (self.n >= limit or len(e.lvl) > max_dims or max(e.lvl) > max_level):
                self.end(Lin(None, pc), p.live_at(pc), [pc])
                return
            i = p.at(pc)
            op, rd, a, b, imm = i
            nxt = pc + 4
            if op in LOAD:
                v = self.load(op, a, imm)
                if v is None:  # may read what this trace just wrote: let the next token do it
                    self.end(Lin(None, pc), p.live_at(pc), [pc])
                    return
            elif op in STORE:
                lin = self.addr(R(a), imm)
                self.stores.append((lin.key(), lin.c, STORE[op], R(b), lin))
                self.n += 1
                pc = nxt
                continue
            elif op == "jal":
                if rd:
                    self.regs[rd] = K(nxt)
                    self.succ.append(nxt)
                self.n += 1
                pc = imm
                continue
            elif op == "jalr":
                w = p.at(pc - 4)
                if w[0] == "li" and w[1] == a:  # auipc + jalr is one direct call, even if a trace starts between
                    t = K(w[4] + imm)
                else:
                    t = e.add(R(a), K(imm))
                if rd:
                    self.regs[rd] = K(nxt)
                    self.succ.append(nxt)
                self.n += 1
                if t.const is not None:
                    pc = t.const & ~1
                    continue
                self.end(self.addr(t, 0), p.live_out(pc), [])
                return
            elif op in BRANCH:
                c = self.branch(op, R(a), R(b))
                self.n += 1
                if not c.t:
                    pc = imm if c.c else nxt
                    continue
                self.end(c.scale(imm - nxt).plus(nxt), p.live_at(nxt) | p.live_at(imm), [nxt, imm])
                return
            elif op == "ecall":
                self.n += 1
                self.yields = True
                self.end(Lin(None, nxt), p.live_at(nxt) | uses(i), [nxt])
                return
            elif op == "nop":
                v = None
                rd = 0
            else:
                v = self.alu(op, R(a), None if b < 0 else R(b), imm)
            if rd:
                self.regs[rd] = v
            self.n += 1
            pc = nxt

    def branch(self, op, a, b):
        e = self.e
        if op in ("beq", "bne"):
            c = e.eq(a, b)
            return c if op == "beq" else c.scale(-1).plus(1)
        c = e.lts(a, b) if op in ("blt", "bge") else e.ltu(a, b)
        return c if op in ("blt", "bltu") else c.scale(-1).plus(1)

    def alu(self, op, a, b, imm):
        e = self.e
        if b is None and op.endswith("i") and op != "li":
            op, b = op[:-1], K(imm)
        if op == "li":
            return K(imm)
        if op == "add":
            if a.const is not None and b.const is not None:
                return K(a.const + b.const)
            if b.const == 0:
                return a
            if a.const == 0:
                return b
            return e.add(a, b)
        if op == "sub":
            if a.const is not None and b.const is not None:
                return K(a.const - b.const)
            return e.add(a, b, 1, -1)
        if op in ("sh1add", "sh2add", "sh3add"):
            k = int(op[2])
            if a.const is not None and b.const is not None:
                return K((a.const << k) + b.const)
            return e.add(a, b, 1 << k, 1)
        if op in ("and", "or", "xor"):
            if op == "xor" and b.const == M - 1:
                return e.add(K(-1), a, 1, -1)
            return e.bitop(op, a, b)
        if op in ("andn", "orn"):
            return e.bitop(op[:-1], a, e.bitop("xor", b, K(-1)))
        if op == "xnor":
            return e.bitop("xor", e.bitop("xor", a, b), K(-1))
        if op == "slt":
            return e.b2v(e.lts(a, b))
        if op == "sltu":
            if a.const == 0:
                return e.b2v(e.eq(b, K(0)).scale(-1).plus(1))
            if b.const == 1:
                return e.b2v(e.eq(a, K(0)))
            return e.b2v(e.ltu(a, b))
        if op == "sll":
            return e.sll(a, b)
        if op == "srl":
            return e.srl(a, b)
        if op == "sra":
            return e.sra(a, b)
        if op == "ror":
            k = b.const & 31
            return e.remap(a, lambda x: x[k:] + x[:k])
        if op == "bext":
            return e.bitop("and", e.srl(a, b), K(1))
        if op in ("bset", "bclr", "binv"):
            m = e.sll(K(1), b)
            if op == "bclr":
                return e.bitop("and", a, e.bitop("xor", m, K(-1)))
            return e.bitop("or" if op == "bset" else "xor", a, m)
        if op in ("min", "max", "minu", "maxu"):
            sgn = op[-1] != "u"
            c = e.lts(a, b) if sgn else e.ltu(a, b)
            if sgn:
                (x, xl, xh), (y, yl, yh) = e.signed(a), e.signed(b)
            else:
                x, y = e.canon(a), e.canon(b)
                xl, xh, yl, yh = 0, a._ch, 0, b._ch
            if op.startswith("min"):  # b + [a<b](a-b)
                return Val(y.add(e.glu(c, x.add(y, -1), 1, M)), min(xl, yl), min(xh, yh))
            return Val(x.add(e.glu(c, y.add(x, -1), 1, M)), max(xl, yl), max(xh, yh))
        if op == "mul":
            if a.const is not None and b.const is not None:
                return K(a.const * b.const)
            return e.mul(a, b, self.memo)
        if op in ("mulh", "mulhu", "mulhsu"):
            return e.mulh(a, b, op != "mulhu", op == "mulh", self.memo)
        if op == "fxmul":
            return e.fxmul(a, b, self.memo)
        if op in ("divu", "remu", "fxdivu"):
            k = (op == "fxdivu", id(a), id(b))
            if k not in self.memo:
                q, r = e.divu(a, b, k[0])
                self.memo[k] = Val(q, 0, M - 1), Val(r, 0, M - 1), a, b
            return self.memo[k][op == "remu"]
        if op in ("div", "rem"):
            k = ("d", id(a), id(b))
            if k not in self.memo:
                self.memo[k] = e.div(a, b) + (a, b)
            return self.memo[k][op == "rem"]
        if op in ("sext.b", "sext.h", "zext.h"):
            m = 8 if op == "sext.b" else 16
            return e.remap(a, lambda x: x[:m] + [x[m - 1] if op[0] == "s" else 0] * (32 - m))
        if op == "rev8":
            return e.remap(a, lambda x: x[24:] + x[16:24] + x[8:16] + x[:8])
        if op in ("cpop", "clz", "ctz"):
            if op == "cpop":
                return Val(e.weigh(e.bits(a), [1] * 32), 0, 32)
            if op == "clz":
                c = e.canon(a)
                r = Lin(None, 32)
                for k in (0, 16):
                    r = r.add(e.steps(c, 0, a._ch, [(1 << i, 1) for i in range(k, k + 16)]), -1)
                return Val(r, 0, 32)
        raise NotImplementedError(op)

    def end(self, nxt, live, succ):
        e = self.e
        self.succ += succ
        self.writes = []
        for r, v in sorted(self.regs.items()):
            if v is not self.init.get(r) and live >> r & 1:
                self.writes.append((r, e.canon(v)))
        out = []
        for _, _, n, v, lin in self.stores:
            if v.const is not None:
                by = [Lin(None, v.const >> 8 * i & 255) for i in range(n)]
            else:
                b = e.bits(v) if (v.lin is None or v.lo < 0 or v.hi > 255) else None
                if b is None:
                    by = [v.lin] + [Lin()] * (n - 1)
                else:
                    by = [e.weigh(b[8 * i:8 * i + 8], [1 << j for j in range(8)]) for i in range(n)]
            out.append((lin, by))
        self.stores = out
        self.next = nxt
        for f in [f for _, f in self.writes] + [f for a, by in out for f in [a] + by] + [nxt]:
            e.bound(f)
        for op in e.ops:  # every neuron's input must be exact too, thresholds included
            if isinstance(op, Load):
                e.bound(op.addr)
            elif isinstance(op, Steps):
                b = e.bound(op.z) + (len(op.th) * e.bound(op.slope) if op.slope else max(map(abs, op.th)))
                top = max(op.hi - min(op.th), 0) + 1  # no unit in this bank can exceed this
                for w in op.rows:
                    assert b < 1 << 53 and sum(map(abs, w)) * top < 1 << 53, "row could round"
            elif op[0] == "gates":
                for x, y, _ in op[1]:
                    e.bound(x), e.bound(y)
        self.memo = None


class Program:
    def __init__(self, elf, code, live, out=None):
        self.elf, self.code, self.live, self.out, self.base = elf, code, live, out, elf.text_base

    def at(self, pc):
        return self.code[(pc - self.base) >> 2]

    def live_at(self, pc):
        return self.live[(pc - self.base) >> 2]

    def live_out(self, pc):
        return self.out[(pc - self.base) >> 2]
