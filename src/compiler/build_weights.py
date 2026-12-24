"""Compile Doom into a sparse mixture-of-experts checkpoint (safetensors).

Tensors (E experts, one per basic block; every weight matrix is stored sparse):
  expert.pc / ptr / dims / layers / instr   one row per expert (= one vocabulary token)
  op.kind, op.layer, op.row, op.nrow, op.aux, op.out, op.nout
                                            the attention heads and FFN blocks of each expert
  row.ptr, row.dim, row.weight, row.bias    sparse input projections (queries, FFN inputs, writes)
  out.dim, out.mat                          where each output goes, and through which shared row
  bank.bias, bank.slope, bank.out, head.out shared (tied) biases and output rows
  memory.*                                  initial key-value memory: Doom's data and the WAD
"""
import bisect
import json
import os
import sys
import time

import numpy as np
from safetensors.numpy import save_file

import rv
from neurons import Load, Steps
from trace import Program, Trace

LOAD, STEPS, STEPS2, RELU, GLU, GATES, REG, WRITE, STORE, NEXT = range(10)
LANES = 32


class Tables:
    def __init__(self):
        self.kind, self.layer, self.row0, self.nrow, self.aux, self.out0, self.nout = ([] for _ in range(7))
        self.rptr, self.rdim, self.rw, self.rb = [0], [], [], []
        self.odim, self.omat = [], []
        self.bias, self.outw, self.head = {}, {}, {}

    def row(self, f, shift=0):
        for d, w in f.t.items():
            while w:  # weights are stored in fp32; one that needs more bits is stored as a sum
                p = int(np.float32(w))
                self.rdim.append(d)
                self.rw.append(p)
                w -= p
        self.rptr.append(len(self.rdim))
        self.rb.append(f.c + shift)
        return len(self.rb) - 1

    def op(self, kind, layer, rows, aux, outs):
        self.kind.append(kind)
        self.layer.append(layer)
        self.row0.append(rows[0] if rows else 0)
        self.nrow.append(len(rows))
        self.aux.append(aux)
        self.out0.append(len(self.odim))
        self.nout.append(len(outs))
        for d, m in outs:
            self.odim.append(d)
            self.omat.append(m)

    def intern(self, table, key):
        return table.setdefault(key, len(table))

    def expert(self, t):
        e = t.e
        lv = e.lvl
        for r, d in e.reads.items():
            self.op(REG, 0, [], r, [(d, 0)])
        for op in e.ops:
            if isinstance(op, Load):
                outs = [(d, self.intern(self.head, tuple(w) + (0,) * (4 - op.n))) for w, d in op.rows.items()]
                if outs:
                    self.op(LOAD, op.lv, [self.row(op.addr)], op.n, outs)
            elif isinstance(op, Steps):
                if not op.rows:
                    continue
                if op.slope:
                    outs = [(d, self.outrow(w, range(15))) for w, d in op.rows.items()]
                    self.op(STEPS2, op.lv, [self.row(op.z), self.row(op.slope)], 16, outs)
                    continue
                keep = [j for j in range(len(op.th)) if any(w[j] for w in op.rows)]
                t0 = op.th[keep[0]]
                th = tuple(op.th[j] - t0 for j in keep)
                b = self.intern(self.bias, th)
                outs = [(d, self.outrow(w, keep)) for w, d in op.rows.items()]
                self.op(STEPS, op.lv, [self.row(op.z, -t0)], b, outs)
            elif op[0] == "relu":
                self.op(RELU, lv[op[3]], [self.row(op[1])], 0, [(op[3], 0)])
            elif op[0] == "glu":
                self.op(GLU, lv[op[3]], [self.row(op[1]), self.row(op[2])], 0, [(op[3], 0)])
            else:
                rows = [self.row(a.add(b).plus(-1)) for a, b, _ in op[1]]
                outs = [(op[2], 0)]
                self.op(GATES, lv[op[2]], rows, len(self.odim) + 1, outs)
                for _, _, w in op[1]:  # output weights, stored as (weight) in the bias table order
                    self.odim.append(op[2])
                    self.omat.append(self.intern(self.outw, ("gate", w)))
        top = max(lv) + 1
        for r, f in t.writes:
            self.op(WRITE, top, [self.row(f)], r, [])
        for a, by in t.stores:
            self.op(STORE, top, [self.row(a)] + [self.row(f) for f in by], len(by), [])
        self.op(NEXT, top, [self.row(t.next)], int(t.yields), [])
        return top

    def outrow(self, w, keep):
        return self.intern(self.outw, tuple(w[j] for j in keep))


def lanes(n):
    """Half the unit count: thresholds sit in the first and second half of a bank."""
    return 1 if n == 1 else 4 if n <= 4 else 8 if n <= 8 else 16


def main(elf_path, wad_path, out_path, reflex=None, limit=40):
    t0 = time.time()
    elf, code = rv.load(elf_path)
    prog = Program(elf, code, *rv.liveness(elf, code))
    todo, done, T = [elf.entry] + sorted(elf.taken), {}, Tables()
    pcs, ptr, dims, layers, instr, yields = [], [0], [], [], [], []
    while todo:
        pc = todo.pop()
        if pc in done:
            continue
        t = Trace(prog, pc, limit=limit)
        done[pc] = len(pcs)
        pcs.append(pc)
        layers.append(T.expert(t))
        ptr.append(len(T.kind))
        dims.append(len(t.e.lvl))
        instr.append(t.n)
        yields.append(t.yields)
        todo += [s for s in t.succ if s not in done]
        if len(pcs) % 4000 == 0:
            print(f"  {len(pcs)} experts, {time.time() - t0:.0f}s", flush=True)

    nb = np.full((len(T.bias), LANES), -1e15)
    for th, i in T.bias.items():
        n = lanes(len(th))
        nb[i, :len(th)] = [1 - x for x in th]
        nb[i, n:n + len(th)] = [-x for x in th]
    bl = np.array([lanes(len(th)) for th in T.bias], np.uint8)
    # Output rows are laid out per bank width, so one row may be needed at several widths.
    want = {}
    omat = np.array(T.omat, np.uint32)
    outkeys = list(T.outw)
    for k in range(len(T.kind)):
        kd = T.kind[k]
        if kd in (STEPS, STEPS2):
            n = int(bl[T.aux[k]]) if kd == STEPS else 16
            for o in range(T.out0[k], T.out0[k] + T.nout[k]):
                omat[o] = want.setdefault((outkeys[omat[o]], n), len(want))
        elif kd == GATES:
            o = T.aux[k]
            for j in range(o, o + T.nrow[k]):
                omat[j] = want.setdefault((outkeys[omat[j]], 0), len(want))
    ow = np.zeros((len(want), LANES))
    for (w, n), i in want.items():
        if n == 0:
            ow[i, 0] = w[1]
        else:
            ow[i, :len(w)] = w
            ow[i, n:n + len(w)] = [-x for x in w]
    slope = np.zeros((2, LANES))
    slope[0, :15] = slope[0, 16:31] = [-(j + 1) for j in range(15)]
    slope[1, :15], slope[1, 16:31], slope[1, 15], slope[1, 31] = 1, 0, -1e15, -1e15  # its biases
    head = np.zeros((len(T.head), 4))
    for w, i in T.head.items():
        head[i] = w

    starts = sorted(elf.syms)
    names = []
    for pc in pcs:  # what each token "says": the function it belongs to
        f = starts[bisect.bisect_right(starts, pc) - 1]
        names.append(elf.syms[f] + (f"+{pc - f:x}" if pc > f else ""))
    text = "\n".join(names).encode()
    base, ram = elf.image()
    wad = open(wad_path, "rb").read()
    ten = {
        "expert.pc": np.array(pcs, np.uint32), "expert.ptr": np.array(ptr, np.uint32),
        "expert.dims": np.array(dims, np.uint16), "expert.layers": np.array(layers, np.uint16),
        "expert.instr": np.array(instr, np.uint16), "expert.pause": np.array(yields, np.uint8),
        "op.kind": np.array(T.kind, np.uint8), "op.layer": np.array(T.layer, np.uint16),
        "op.row": np.array(T.row0, np.uint32), "op.nrow": np.array(T.nrow, np.uint8),
        "op.aux": np.array(T.aux, np.uint32), "op.out": np.array(T.out0, np.uint32),
        "op.nout": np.array(T.nout, np.uint8),
        "row.ptr": np.array(T.rptr, np.uint32), "row.dim": np.array(T.rdim, np.uint16),
        "row.weight": np.array(T.rw, np.float32), "row.bias": np.array(T.rb, np.float64),
        "out.dim": np.array(T.odim, np.uint16), "out.mat": omat,
        "bank.bias": nb, "bank.lanes": bl, "bank.slope": slope, "bank.out": ow, "head.out": head,
        "vocab.text": np.frombuffer(text, np.uint8),
        "memory.ram": np.frombuffer(ram, np.uint8), "memory.wad": np.frombuffer(wad, np.uint8),
    }
    if reflex:  # the small trained net that plays, stored beside Doom
        z = np.load(reflex)
        for i, k in enumerate((0, 2, 4)):
            ten[f"reflex.w{i}"], ten[f"reflex.b{i}"] = z[f"pi{k}.weight"].astype(np.float32), z[f"pi{k}.bias"].astype(np.float32)
    ear = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "heed", "heed.npz")
    if os.path.exists(ear):  # and the small trained layer that hears what people want, on top of her language layers
        z = np.load(ear)
        ten["heed.w"], ten["heed.b"] = z["w"].astype(np.float32), z["b"].astype(np.float32)
        ten["heed.text"] = np.frombuffer((" ".join(z["layers"]) + "|" + " ".join(z["labels"])).encode(), np.uint8)
    tongue = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "taste", "taste.npz")
    if os.path.exists(tongue):  # and the one that feels whether a sentence is hers
        z = np.load(tongue)
        for k in ("w", "b", "last", "limits"):
            ten["taste." + k] = z[k].astype(np.float32)
        ten["taste.text"] = np.frombuffer(" ".join(z["layers"]).encode(), np.uint8)
    meta = {"entry": str(elf.entry), "ram_base": str(base), "wad_base": str(0xA00000), "format": "pt"}
    save_file({k: np.ascontiguousarray(v) for k, v in ten.items()}, out_path, meta)

    # How big is it? Count every unit's weights as an ordinary sparse FFN would.
    k = np.array(T.kind)
    rl = np.diff(ten["row.ptr"])
    units = np.zeros(len(k), np.int64)
    st = k == STEPS
    cnt = np.array([len(t) * 2 for t in T.bias])
    units[st] = cnt[np.array(T.aux)[st]]
    units[k == STEPS2] = 30
    units[(k == RELU) | (k == GLU)] = 1
    units[k == GATES] = np.array(T.nrow)[k == GATES]
    r0, no = np.array(T.row0), np.array(T.nout)
    nn = int((units * (rl[np.minimum(r0, len(rl) - 1)] + 1 + no)).sum())
    print(json.dumps({
        "experts (vocabulary)": len(pcs), "instructions covered": int(sum(instr)),
        "avg instr per token": round(sum(instr) / len(instr), 2), "max layers": max(layers), "max width": max(dims),
        "hidden units": int(units.sum()), "nonzero FFN weights": nn, "stored rows": len(T.rb),
        "ops": {n: int((k == i).sum()) for i, n in enumerate("load steps steps2 relu glu gates reg write store next".split())},
        "tied banks": len(T.bias), "tied output rows": len(want), "seconds": round(time.time() - t0, 1)}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
