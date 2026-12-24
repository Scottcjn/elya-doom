"""Exact integer arithmetic built from ReLU units.

One `Expert` holds the neurons for one basic block. Values live in the residual
stream as whole numbers. Everything nonlinear is one of three FFN pieces:

  steps   sum_j w_j * [z >= t_j]   where [z >= t] = relu(z-t+1) - relu(z-t)
  glu     w * relu(p) * q          (a gated unit, as in ReGLU)
  gates   sum_u w_u * relu(x_u + y_u - 1)

and memory/register reads are attention heads. All weights are integers and all
sums stay below 2^53, so float64 evaluation is exact in any summation order.
"""
from math import gcd

M = 1 << 32
H = 1 << 31


class Lin:
    """Integer linear form over residual dimensions."""
    __slots__ = ("t", "c")

    def __init__(self, t=None, c=0):
        self.t = t or {}
        self.c = c

    def add(self, o, k=1):
        t = dict(self.t)
        for d, w in o.t.items():
            n = t.pop(d, 0) + k * w  # pop: the newest use goes last
            if n:
                t[d] = n
        return Lin(t, self.c + k * o.c)

    def scale(self, k):
        return Lin({d: w * k for d, w in self.t.items()}, self.c * k) if k else Lin()

    def plus(self, c):
        return Lin(self.t, self.c + c)

    def key(self):
        return frozenset(self.t.items())


class Src:
    """A canonical value in [0, hi] whose bits can be pulled out, top digit first."""
    __slots__ = ("e", "_lin", "hi", "st", "dg", "gate")

    def __init__(self, e, lin, hi, gate=None):
        self.e, self._lin, self.hi, self.st, self.dg, self.gate = e, lin, hi, {}, {}, gate

    @property
    def lin(self):
        if self._lin is None:
            op, x, y = self.gate
            a, b = self.e.bitlin(x), self.e.bitlin(y)
            g = self.e.gates([(a, b, 1)])
            self._lin = g if op == "and" else a.add(b).add(g, -1 if op == "or" else -2)
        return self._lin

    def stage(self, k):
        s = self.st.get(k)
        if s is None:
            top = (self.hi.bit_length() - 1) >> 2
            if top > 0 and not self.st and len(self.lin.t) > 2:
                self._lin = self.e.squash(self.lin, self.hi)
            z = self.lin
            for i in range(top, k, -1):
                z = z.add(self.digit(i), -(1 << 4 * i))
            hi = self.hi if k == top else (16 << 4 * k) - 1
            s = self.st[k] = self.e.new_steps(z, hi, [j << 4 * k for j in range(1, (hi >> 4 * k) + 1)])
        return s

    def digit(self, k):
        d = self.dg.get(k)
        if d is None:
            if k == 0:
                d = self.lin
                for i in range((self.hi.bit_length() - 1) >> 2, 0, -1):
                    d = d.add(self.digit(i), -(1 << 4 * i))
            else:
                s = self.stage(k)
                d = s.row((1,) * len(s.th))
            self.dg[k] = d
        return d

    def fn(self, k, g):
        """g[d] for the k-th hex digit d; g[0] must be 0."""
        top = (self.hi.bit_length() - 1) >> 2
        n = self.hi >> 4 * k if k == top else 15
        w = tuple(g[j] - g[j - 1] for j in range(1, n + 1))
        if not any(w):
            return Lin()
        if len(set(w)) == 1:
            d = self.digit(k)
            if k == 0 and abs(w[0]) * self.hi >> 46:
                d = self.e.squash(d, 15)
            return d.scale(w[0])
        return self.stage(k).row(w)

    def affine(self, w):
        """sum_b w[b] * bit_b for a list of 32 integer weights."""
        nb = self.hi.bit_length()
        if not nb:
            return Lin()
        s0 = 0
        while s0 < nb and w[s0] == w[0] << s0:
            s0 += 1
        if s0 == nb:
            return self.lin.scale(w[0])
        w0 = w[0] if s0 >= 4 else 0
        r = self.lin.scale(w0) if w0 else Lin()
        if w0 * self.hi >> 46:
            r = self.lin
            for k in range((nb - 1) >> 2, (s0 >> 2) - 1, -1):
                r = r.add(self.digit(k), -(1 << 4 * k))
            r = self.e.squash(r, (1 << (s0 & ~3)) - 1).scale(w0)
            w = [0] * (s0 & ~3) + w[s0 & ~3:]
            w0 = 0
        for k in range((s0 >> 2) if w0 else 0, (nb + 3) >> 2):
            u = [w[4 * k + i] - (w0 << 4 * k + i) for i in range(4)]
            nz = [abs(x) for x in u if x]
            if not nz:
                continue
            if max(nz) // gcd(*nz) > 4096:  # keep sums exact: split wide rows
                parts = [[x if i == j else 0 for j in range(4)] for i, x in enumerate(u) if x]
            else:
                parts = [u]
            for p in parts:
                r = r.add(self.fn(k, [sum(p[i] for i in range(4) if d >> i & 1) for d in range(16)]))
        return r


class Steps:
    __slots__ = ("e", "z", "hi", "th", "lv", "rows", "slope")

    def __init__(self, e, z, hi, th, slope=None):
        self.e, self.z, self.hi, self.th, self.slope, self.rows = e, z, hi, th, slope, {}
        self.lv = 1 + max(e.level(z), e.level(slope) if slope else 0)

    def row(self, w):
        g = gcd(*w)
        if next(x for x in w if x) < 0:
            g = -g
        k = tuple(x // g for x in w)
        d = self.rows.get(k)
        if d is None:
            p = m = 0
            for x in k:
                p += x
                m = max(m, abs(p))
            d = self.rows[k] = self.e.dim(self.lv, m)
        return Lin({d: g})


class Load:
    __slots__ = ("e", "addr", "n", "lv", "rows")

    def __init__(self, e, addr, n):
        self.e, self.addr, self.n, self.rows = e, addr, n, {}
        self.lv = 1 + e.level(addr)

    def row(self, w):
        d = self.rows.get(w)
        if d is None:
            d = self.rows[w] = self.e.dim(self.lv, 255 * sum(w))
        return Lin({d: 1})


class Val:
    """A 32-bit word: `lin` is congruent to it mod 2^32 with range [lo, hi]; `bf` gives its bits."""
    __slots__ = ("lin", "lo", "hi", "bf", "_bits", "_c", "_ch", "_s")

    def __init__(self, lin=None, lo=0, hi=0, bf=None):
        self.lin, self.lo, self.hi, self.bf = lin, lo, hi, bf
        self._bits = self._c = self._s = None

    @property
    def const(self):
        return self.lin.c % M if self.lin is not None and not self.lin.t else None


def K(c):
    c = c % M
    s = c - M if c >= H else c
    return Val(Lin(None, s), s, s)


class Expert:
    def __init__(self):
        self.lvl, self.mx = [0], [0]  # layer and largest magnitude of each dimension
        self.ops, self.reads = [], {}

    # ---- plumbing ----
    def dim(self, lv, mx):
        self.lvl.append(lv)
        self.mx.append(mx)
        return len(self.lvl) - 1

    def bound(self, lin):
        """Largest possible sum of |terms|: below 2^53 means float64 cannot round it."""
        b = abs(lin.c) + sum(abs(w) * self.mx[d] for d, w in lin.t.items())
        assert b < 1 << 53, ("could round", b.bit_length())
        return b

    def level(self, lin):
        return max((self.lvl[d] for d in lin.t), default=0)

    def new_steps(self, z, hi, th, slope=None):
        s = Steps(self, z, hi, th, slope)
        self.ops.append(s)
        return s

    def reg(self, r):
        if r not in self.reads:
            self.reads[r] = self.dim(0, M - 1)
        if r == 2:  # the stack pointer always points into the stack
            return Val(Lin({self.reads[r]: 1}), 0x9E0000, 0xA00000)
        return Val(Lin({self.reads[r]: 1}), 0, M - 1)

    def squash(self, lin, hi=None):
        """Copy a nonnegative linear form (at most hi) into one dimension: relu(x) = x."""
        if len(lin.t) <= 1 and not lin.c and all(w == 1 for w in lin.t.values()):
            return lin
        if not lin.t:
            return lin
        b = self.bound(lin)
        d = self.dim(1 + self.level(lin), b if hi is None else min(b, hi))
        self.ops.append(("relu", lin, 1, d))
        return Lin({d: 1})

    def glu(self, p, q, ph=None, qh=None):
        """relu(p) * q, for 0 <= p <= ph and |q| <= qh."""
        if not p.t:
            return q.scale(p.c)
        if not q.t:
            return p.scale(q.c)
        bp, bq = self.bound(p), self.bound(q)
        b = (bp if ph is None else min(bp, ph)) * (bq if qh is None else min(bq, qh))
        assert b < 1 << 53, "product could round"
        d = self.dim(1 + max(self.level(p), self.level(q)), b)
        self.ops.append(("glu", p, q, d))
        return Lin({d: 1})

    def gates(self, units):
        """sum w * (x AND y) over single-bit linear forms."""
        d = self.dim(1 + max(max(self.level(x), self.level(y)) for x, y, _ in units), sum(abs(w) for _, _, w in units))
        self.ops.append(("gates", units, d))
        return Lin({d: 1})

    def steps(self, z, lo, hi, tw):
        """sum w * [z >= t], dropping steps the range already decides."""
        c, live = 0, []
        for t, w in tw:
            if lo >= t:
                c += w
            elif hi >= t and w:
                live.append((t, w))
        if not live:
            return Lin(None, c)
        if len(live) == 1 and lo >= live[0][0] - 1 and hi <= live[0][0]:
            t, w = live[0]
            return z.plus(1 - t).scale(w).plus(c)
        live.sort()
        return self.new_steps(z, hi, [t for t, _ in live]).row(tuple(w for _, w in live)).plus(c)

    # ---- views of a word ----
    def lazy(self, v):
        if v.lin is None:
            self.mat(v)
        return v.lin, v.lo, v.hi

    def canon(self, v):
        """The word as a number in [0, 2^32)."""
        if v._c is None:
            if v.lin is None:
                self.mat(v)
                if v._c is not None:
                    return v._c
            lo, hi, z = v.lo, v.hi, v.lin
            ql = lo >> 32
            n = (hi >> 32) - ql
            z = z.plus(-ql * M)
            hi -= ql * M
            if n > 15 and v.bf:
                w = Val(bf=v.bf)
                self.canon(w)
                v._c, v._ch = w._c, w._ch
                return v._c
            u = M
            while hi // u > 15:
                u <<= 4
            while n and u >= M:
                q = self.steps(z, 0, hi, [(j * u, 1) for j in range(1, hi // u + 1)])
                z = z.add(q, -u)
                hi = min(hi, u - 1)
                u >>= 4
            if len(z.t) > 7:
                z = self.squash(z, hi)
            v._c, v._ch = z, min(hi, M - 1)
        return v._c

    def bits(self, v):
        if v._bits is None:
            if v.const is not None:
                v._bits = [v.const >> i & 1 for i in range(32)]
            elif v.bf:
                v._bits = v.bf()
            else:
                s = Src(self, self.canon(v), v._ch)
                v._bits = [(s, i, 0) if v._ch >> i else 0 for i in range(32)]
        return v._bits

    def weigh(self, bits, w):
        """sum w[i] * bits[i] as a linear form."""
        c, by = 0, {}
        gated = {}
        for x, k in zip(bits, w):
            if x == 0 or k == 0:
                continue
            if x == 1:
                c += k
                continue
            s, b, inv = x
            if inv:
                c += k
                k = -k
            if s.gate and s._lin is None:
                gated[s] = gated.get(s, 0) + k
            else:
                by.setdefault(s, [0] * 32)[b] += k
        r = Lin(None, c)
        if len(gated) == 1:
            s, k = gated.popitem()
            r = r.add(s.lin, k)
        elif gated:  # many AND/OR/XOR bits at once: one shared output neuron
            units, xs, xw = [], [], []
            for s, k in gated.items():
                op, x, y = s.gate
                f = {"and": k, "or": -k, "xor": -2 * k}[op]
                units.append((self.bitlin(x), self.bitlin(y), f))
                if op != "and":
                    xs += [x, y]
                    xw += [k, k]
            r = r.add(self.gates(units))
            if xs:
                r = r.add(self.weigh(xs, xw))
        for s, ws in by.items():
            r = r.add(s.affine(ws))
        return r

    def bitlin(self, x):
        if x in (0, 1):
            return Lin(None, x)
        s, b, inv = x
        w = [0] * 32
        w[b] = 1
        r = s.affine(w)
        return r.scale(-1).plus(1) if inv else r

    def mat(self, v):
        """Turn a bit description into numbers."""
        b = self.bits(v)
        t, s = b[31], 32
        while s > 1 and b[s - 1] == t:
            s -= 1
        if t in (0, 1) or s > 30:
            s = 32
            lin = self.weigh(b, [1 << i for i in range(32)])
            lo = sum(1 << i for i in range(32) if b[i] == 1)
            hi = sum(1 << i for i in range(32) if b[i] != 0)
            if len(lin.t) > 7:
                lin = self.squash(lin, hi)
            v._c, v._ch = lin, hi
        else:  # sign extended: bits s..31 all copy bit s
            lin = self.weigh(b[:s] + [t], [1 << i for i in range(s)] + [-(1 << s)])
            lo, hi = -(1 << s), (1 << s) - 1
            v._c, v._ch = lin.add(self.bitlin(t), M), M - 1
        v.lin, v.lo, v.hi = lin, lo, hi

    def signed(self, v):
        """The word as a number in [-2^31, 2^31)."""
        if v._s is None:
            lin, lo, hi = self.lazy(v)
            if lo >= -H and hi < H:
                v._s = lin, lo, hi
            else:
                c = self.canon(v)
                if v._ch < H:
                    v._s = c, 0, v._ch
                else:
                    sg = self.bitlin(self.bits(v)[31]) if v.bf else self.steps(c, 0, v._ch, [(H, 1)])
                    v._s = c.add(sg, -M), -H, H - 1
        return v._s

    def sign(self, v):
        lin, lo, hi = self.lazy(v)
        if lo >= -H and hi < H:
            return self.steps(lin, lo, hi, [(0, -1)]).plus(1)
        return self.bitlin(self.bits(v)[31])

    # ---- word operations ----
    def add(self, a, b, ka=1, kb=1):
        x, xl, xh = self.lazy(a)
        y, yl, yh = self.lazy(b)
        if max(abs(xl), abs(xh)) * abs(ka) > 1 << 44:
            x, xl, xh = self.canon(a), 0, a._ch
        if max(abs(yl), abs(yh)) * abs(kb) > 1 << 44:
            y, yl, yh = self.canon(b), 0, b._ch
        r = (x.scale(ka) if ka != 1 else x).add(y, kb)
        lo = min(xl * ka, xh * ka) + min(yl * kb, yh * kb)
        hi = max(xl * ka, xh * ka) + max(yl * kb, yh * kb)
        v = Val(r, lo, hi)
        if len(r.t) > 6 and lo >= 0:
            v.lin = self.squash(r, hi)
        return v

    def bitop(self, op, a, b):
        ca, cb = a.const, b.const
        if ca is not None and cb is not None:
            return K({"and": ca & cb, "or": ca | cb, "xor": ca ^ cb}[op])

        def f():
            out = []
            for x, y in zip(self.bits(a), self.bits(b)):
                if x in (0, 1):
                    x, y = y, x
                if y in (0, 1):
                    if op == "and":
                        r = x if y else 0
                    elif op == "or":
                        r = 1 if y else x
                    else:
                        r = (1 - x if x in (0, 1) else (x[0], x[1], 1 - x[2])) if y else x
                elif x == y:
                    r = 0 if op == "xor" else x
                else:
                    r = (Src(self, None, 1, (op, x, y)), 0, 0)
                out.append(r)
            return out
        return Val(bf=f)

    def remap(self, a, f):
        if a.const is not None:
            b = f(self.bits(a))
            return K(sum(x << i for i, x in enumerate(b)))
        return Val(bf=lambda: f(self.bits(a)))

    def shl(self, a, k):
        if a.const is not None:
            return K(a.const << k)
        v = Val(bf=lambda: [0] * k + self.bits(a)[:32 - k])
        lin, lo, hi = self.lazy(a) if a.lin is not None or k <= 4 else (None, 0, 0)
        if lin is not None and max(abs(lo), abs(hi)) << k < 1 << 40:
            v.lin, v.lo, v.hi = lin.scale(1 << k), lo << k, hi << k
        return v

    def b2v(self, lin):
        return Val(lin, 0, 1) if lin.t else K(lin.c)

    def ltu(self, a, b):
        x, y = self.canon(a), self.canon(b)
        if b.const is not None:
            return self.steps(x, 0, a._ch, [(b.const, -1)]).plus(1)
        return self.steps(y.add(x, -1), -a._ch, b._ch, [(1, 1)])

    def lts(self, a, b):
        ka, kb = a.const, b.const
        if kb is not None or ka is not None:
            v, k = (a, kb) if kb is not None else (b, (ka + 1) % M)
            if kb is None and ka == H - 1:
                return Lin(None, 0)
            lin, lo, hi = self.lazy(v)
            ks = k - M if k >= H else k
            if lo >= -H and hi < H:
                r = self.steps(lin, lo, hi, [(ks, -1)]).plus(1)
            else:
                c = self.canon(v)
                if ks > 0:
                    r = self.steps(c, 0, v._ch, [(ks, -1), (H, 1)]).plus(1)
                elif ks == 0:
                    r = self.sign(v)
                else:
                    r = self.steps(c, 0, v._ch, [(H, 1), (k, -1)])
            return r if kb is not None else r.scale(-1).plus(1)
        x, xl, xh = self.signed(a)
        y, yl, yh = self.signed(b)
        return self.steps(y.add(x, -1), yl - xh, yh - xl, [(1, 1)])

    def eq(self, a, b):
        x, xl, xh = self.lazy(a)
        y, yl, yh = self.lazy(b)
        if xl - yh <= -M or xh - yl >= M:
            x, xl, xh = self.canon(a), 0, a._ch
            y, yl, yh = self.canon(b), 0, b._ch
        lo, hi = xl - yh, xh - yl
        return self.steps(x.add(y, -1), lo, hi, [(0, 1), (1, -1)])

    def halves(self, v):
        c = self.canon(v)
        if v._ch < 1 << 16:
            return Lin(), 0, self.squash(c, v._ch), v._ch
        s = self.bits(v)
        hi = self.squash(self.weigh(s[16:], [1 << i for i in range(16)]), v._ch >> 16)
        lo = self.squash(self.weigh(s[:16], [1 << i for i in range(16)]), 65535)
        return hi, v._ch >> 16, lo, 0xFFFF

    def floor(self, z, hi, k):
        """floor(z / 2^k) for 0 <= z <= hi, k a multiple of 4. Returns (lin, hi, rest)."""
        q, u = Lin(), 1 << k
        while hi // u > 15:
            u <<= 4
        while u >= 1 << k:
            d = self.steps(z, 0, hi, [(j * u, 1) for j in range(1, hi // u + 1)])
            q = q.add(d, u >> k)
            z = z.add(d, -u)
            hi = min(hi, u - 1)
            u >>= 4
        return q, z

    def product(self, a, b, memo):
        """Unsigned 64-bit product as (high word, low word, floor(P/2^16) parts)."""
        k = ("p", id(a), id(b))
        if k not in memo:
            ah, ahh, al, alh = self.halves(a)
            bh, bhh, bl, blh = self.halves(b)
            ll, lh, hl, hh = self.glu(al, bl), self.glu(al, bh), self.glu(ah, bl), self.glu(ah, bh)
            t = ll.add(lh, 1 << 16).add(hl, 1 << 16)
            q, low = self.floor(t, alh * blh + (alh * bhh + ahh * blh << 16), 32)
            memo[k] = (hh.add(q), low, ll, alh * blh, lh.add(hl), hh, a, b)
        return memo[k]

    def mul(self, a, b, memo):
        for x, y in ((a, b), (b, a)):
            if y.const is not None:
                s = y.const - M if y.const >= H else y.const
                if abs(s) < 1 << 12:
                    lin, lo, hi = self.lazy(x)
                    if max(abs(lo), abs(hi)) > M:
                        lin, lo, hi = self.canon(x), 0, x._ch
                    return Val(lin.scale(s), min(lo * s, hi * s), max(lo * s, hi * s))
        self.canon(a), self.canon(b)
        if a._ch * b._ch < 1 << 48:
            return Val(self.glu(self.squash(a._c, a._ch), self.squash(b._c, b._ch)), 0, a._ch * b._ch)
        return Val(self.product(a, b, memo)[1], 0, M - 1)

    def mulh(self, a, b, sa, sb, memo):
        hi = self.product(a, b, memo)[0]
        lo = 0
        if sa:
            hi = hi.add(self.glu(self.sign(a), self.canon(b), 1, M), -1)
            lo -= M
        if sb:
            hi = hi.add(self.glu(self.sign(b), self.canon(a), 1, M), -1)
            lo -= M
        return Val(hi, lo, M - 1)

    def fxmul(self, a, b, memo):
        """(int64)a * b >> 16"""
        _, _, ll, llh, mid, hh, _, _ = self.product(a, b, memo) if ("p", id(a), id(b)) in memo else self.parts(a, b, memo)
        l1, _ = self.floor(ll, llh, 16)
        v = hh.scale(1 << 16).add(mid).add(l1)
        sa = self.glu(self.sign(a), self.canon(b), 1, M)
        sb = self.glu(self.sign(b), self.canon(a), 1, M)
        return Val(v.add(sa, -65536).add(sb, -65536), -(1 << 49), (1 << 48) + (1 << 34))

    def parts(self, a, b, memo):
        ah, _, al, alh = self.halves(a)
        bh, _, bl, blh = self.halves(b)
        mid = self.glu(al, bh).add(self.glu(ah, bl))
        return None, None, self.glu(al, bl), alh * blh, mid, self.glu(ah, bh), a, b

    def udiv(self, digits, b, keep=8):
        """Schoolbook hex long division. b = 0 gives all ones, like RISC-V."""
        q, r = Lin(), Lin()
        b = self.squash(b, M - 1)
        for i, d in enumerate(digits):
            top = max(16 * M, 16 << 4 * i)  # r < 16b, or a prefix of the dividend when b = 0
            r = self.squash(r.scale(16).add(d), top)
            if b.t:
                s = Steps(self, r, top, [0] * 15, b)
                self.ops.append(s)
                qi = s.row((1,) * 15)
            else:
                qi = self.steps(r, 0, 16 * b.c - 1, [(j * b.c, 1) for j in range(1, 16)]) if b.c else Lin(None, 15)
            k = len(digits) - 1 - i
            if k < keep:
                q = q.add(qi, 1 << 4 * k)
            r = r.add(self.glu(qi, b, 15, M), -1)
        return q, r

    def digits(self, v):
        c = self.canon(v)
        s = self.bits(v)
        if len({x[0] for x in s if x not in (0, 1)}) != 1:
            v = Val(self.squash(c, v._ch), 0, v._ch)
            s = self.bits(v)
        return [self.weigh(s[4 * i:4 * i + 4], [1, 2, 4, 8]) for i in range(7, -1, -1)]

    def divu(self, a, b, fx=False):
        return self.udiv(self.digits(a) + ([Lin()] * 4 if fx else []), self.canon(b))

    def div(self, a, b):
        """Signed division -> (quotient, remainder) words."""
        sa, sb = self.sign(a), self.sign(b)

        def mag(v, s):
            c = self.canon(v)
            return Val(self.squash(c.add(self.glu(s, c.scale(-2).plus(M), 1, M)), H), 0, H)
        q, r = self.divu(mag(a, sa), mag(b, sb))
        nz = self.steps(self.canon(b), 0, b._ch, [(1, 1)])
        both = self.gates([(sa, sb, 1)]) if sa.t and sb.t else sb.scale(sa.c) if not sa.t else sa.scale(sb.c)
        neg = sa.add(sb).add(both, -2)
        if nz.t and neg.t:
            neg = self.gates([(neg, nz, 1)])
        else:
            neg = nz.scale(neg.c) if not neg.t else neg.scale(nz.c)
        q, r = self.squash(q, M - 1), self.squash(r, M - 1)
        return (Val(q.add(self.glu(neg, q, 1), -2), -M, M - 1), Val(r.add(self.glu(sa, r, 1), -2), -M, M - 1))

    def pow2(self, s, up):
        """2^(s mod 16) if up else 2^(15 - s mod 16), and bit 4 of s."""
        b = self.bits(s)
        g = [(1 << d) - 1 if up else (1 << 15 - d) - (1 << 15) for d in range(16)]
        srcs = {x[0] for x in b[:4] if x not in (0, 1)}
        if len(srcs) != 1 or any(x in (0, 1) or x[1] != i or x[2] for i, x in enumerate(b[:4])):
            n = Src(self, self.squash(self.weigh(b[:4], [1, 2, 4, 8]), 15), 15)
        else:
            n = srcs.pop()
        return n.fn(0, g).plus(1 if up else 1 << 15), self.bitlin(b[4])

    def sll(self, a, s):
        if s.const is not None:
            return self.shl(a, s.const & 31)
        p, s4 = self.pow2(s, True)
        x = self.canon(a)
        _, _, xl, _ = self.halves(a)
        y = self.squash(x.add(self.glu(s4, xl.scale(65536).add(x, -1), 1, M)), M - 1)
        return Val(self.glu(p, y, 1 << 15), 0, (M - 1) << 15)

    def srl(self, a, s):
        if s.const is not None:
            k = s.const & 31
            return self.remap(a, lambda b: b[k:] + [0] * k)
        p, s4 = self.pow2(s, False)
        x = self.canon(a)
        xh, _, _, _ = self.halves(a)
        y = self.squash(x.add(self.glu(s4, xh.add(x, -1), 1, M)), M - 1)
        t = self.glu(p, y, 1 << 15).scale(2)  # y * 2^(16 - s mod 16)
        q, _ = self.floor(self.squash(t), (M - 1) << 16, 16)
        return Val(self.squash(q, M - 1), 0, M - 1)

    def sra(self, a, s):
        if s.const is not None:
            k = s.const & 31
            return self.remap(a, lambda b: b[k:] + [b[31]] * k)
        flip = self.bitop("xor", a, K(H))
        q = self.srl(flip, s).lin
        p, s4 = self.pow2(s, False)
        p = self.squash(p, 1 << 15)
        return Val(q.add(p, -65536).add(self.glu(s4, p, 1), 65535), -H, H - 1)
