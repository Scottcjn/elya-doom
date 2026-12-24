"""Run one expert with exact Python integers and check no sum can exceed 2^53."""
from neurons import Load, Steps

LIM = 1 << 53


def lin(x, f):
    s = b = abs(f.c)
    s = f.c
    for d, w in f.t.items():
        s += w * x[d]
        b += abs(w * x[d])
    assert b < LIM, ("inexact", b.bit_length())
    return s


def evaluate(tr, regs, mem):
    """regs: 32 ints; mem: dict or bytes. Returns ({reg: value}, {addr: byte}, next pc)."""
    e = tr.e
    x = [0] * len(e.lvl)
    for r, d in e.reads.items():
        x[d] = regs[r]
    relu = lambda v: v if v > 0 else 0
    for op in e.ops:
        if isinstance(op, Load):
            a = lin(x, op.addr)
            v = [mem[a + i] for i in range(op.n)]
            for w, d in op.rows.items():
                x[d] = sum(p * q for p, q in zip(w, v))
        elif isinstance(op, Steps):
            z = lin(x, op.z)
            assert z <= op.hi, ("range is wrong", z, op.hi)
            if op.slope:
                b = lin(x, op.slope)
                ts = [(j + 1) * b for j in range(len(op.th))]
            else:
                ts = op.th
            up = [relu(z - t + 1) for t in ts]
            dn = [relu(z - t) for t in ts]
            for w, d in op.rows.items():
                assert sum(abs(p) * q for p, q in zip(w, up)) < LIM
                x[d] = sum(p * (q - r) for p, q, r in zip(w, up, dn))
        elif op[0] == "relu":
            v = lin(x, op[1])
            assert v >= 0, "relu used as copy of a negative number"
            x[op[3]] = op[2] * relu(v)
        elif op[0] == "glu":
            p, q = lin(x, op[1]), lin(x, op[2])
            assert p >= 0 and abs(p * q) < LIM
            x[op[3]] = relu(p) * q
        else:
            x[op[2]] = sum(w * relu(lin(x, a) + lin(x, b) - 1) for a, b, w in op[1])
    for d, v in enumerate(x):
        assert abs(v) <= e.mx[d], ("bound is wrong", d, v, e.mx[d])
    wr = {r: lin(x, f) for r, f in tr.writes}
    st = {}
    for a, by in tr.stores:
        p = lin(x, a)
        for i, f in enumerate(by):
            st[p + i] = lin(x, f)
    return wr, st, lin(x, tr.next)
