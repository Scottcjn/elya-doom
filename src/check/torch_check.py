"""Second opinion in plain PyTorch: dense matrices, relu, and real softmax attention.

Shares no code with the C engine. For each token it builds the expert's dense
weight matrices from the checkpoint and computes, layer by layer,
    x = x + W_O softmax(beta * scores) V          (over all 2^24 memory keys)
    x = x + W_out (relu(W_in x + b) * (W_g x + g))
then takes the argmax over the whole vocabulary. Run: torch_check.py ckpt dump
"""
import struct
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file

LOAD, STEPS, STEPS2, RELU, GLU, GATES, REG, WRITE, STORE, NEXT = range(10)
BETA = 1024.0  # neighbours get exp(-1024) = 0 exactly, so softmax returns the matching value exactly.
# At 40 they leak ~1e-15, which the digit-extraction layers amplify until the program derails.
PAD = -1e15  # bias of an unused lane; its output weights are zero
D64 = torch.float64
dev = "cuda" if torch.cuda.is_available() else "cpu"


class Net:
    def __init__(self, path):
        self.t = {k: v for k, v in load_file(path).items()}
        t = self.t
        self.np = {k: v.numpy() for k, v in t.items() if not k.startswith("memory")}
        self.pc = t["expert.pc"].to(torch.int64).to(dev).to(D64)
        k = torch.arange(1 << 24, device=dev, dtype=D64)
        self.key = torch.stack([2 * k, -k * k])  # score(q, k) = [q, 1] . [2k, -k^2] = q^2 - (q - k)^2
        r = torch.arange(32, device=dev, dtype=D64)
        self.rkey = torch.stack([2 * r, -r * r])
        self.cache = {}

    def row(self, r, D):
        n = self.np
        a, b = n["row.ptr"][r], n["row.ptr"][r + 1]
        w = torch.zeros(D, dtype=D64)
        w.index_add_(0, torch.from_numpy(n["row.dim"][a:b].astype(np.int64)), torch.from_numpy(n["row.weight"][a:b].astype(np.float64)))
        return w, float(n["row.bias"][r])

    def expert(self, e):
        """Dense matrices for every layer of expert e."""
        if e in self.cache:
            return self.cache[e]
        n = self.np
        D = int(n["expert.dims"][e])
        layers = {}
        for k in range(n["expert.ptr"][e], n["expert.ptr"][e + 1]):
            kind, r, aux = n["op.kind"][k], int(n["op.row"][k]), int(n["op.aux"][k])
            o = [(int(n["out.dim"][q]), int(n["out.mat"][q])) for q in range(n["op.out"][k], n["op.out"][k] + n["op.nout"][k])]
            L = layers.setdefault(int(n["op.layer"][k]), {"units": [], "heads": [], "regs": [], "writes": [], "stores": [], "next": None})
            if kind == REG:
                L["regs"].append((aux, o[0][0]))
            elif kind == LOAD:
                w, b = self.row(r, D)
                L["heads"].append((w, b, aux, [(d, n["head.out"][m]) for d, m in o]))
            elif kind == STEPS:
                w, b = self.row(r, D)
                for j, bj in enumerate(n["bank.bias"][aux]):
                    if bj != PAD:
                        L["units"].append((w, b + bj, None, 1.0, [(d, n["bank.out"][m][j]) for d, m in o]))
            elif kind == STEPS2:
                (w, b), (v, c) = self.row(r, D), self.row(r + 1, D)
                for j in range(32):
                    s, bj = n["bank.slope"][0, j], n["bank.slope"][1, j]
                    if bj != PAD:
                        L["units"].append((w + s * v, b + s * c + bj, None, 1.0, [(d, n["bank.out"][m][j]) for d, m in o]))
            elif kind == RELU:
                w, b = self.row(r, D)
                L["units"].append((w, b, None, 1.0, [(o[0][0], 1.0)]))
            elif kind == GLU:
                (w, b), (v, c) = self.row(r, D), self.row(r + 1, D)
                L["units"].append((w, b, v, c, [(o[0][0], 1.0)]))
            elif kind == GATES:
                for j in range(n["op.nrow"][k]):
                    w, b = self.row(r + j, D)
                    L["units"].append((w, b, None, 1.0, [(o[0][0], n["bank.out"][n["out.mat"][aux + j]][0])]))
            elif kind == WRITE:
                L["writes"].append((aux, *self.row(r, D)))
            elif kind == STORE:
                L["stores"].append((self.row(r, D), [self.row(r + 1 + j, D) for j in range(aux)]))
            else:
                L["next"] = self.row(r, D)
        out = []
        for l in sorted(layers):
            L = layers[l]
            U = L["units"]
            if U:
                Wo = torch.zeros(D, len(U), dtype=D64)
                for i, u in enumerate(U):
                    for d, w in u[4]:
                        Wo[d, i] += w
                L["ffn"] = [m.to(dev) for m in (
                    torch.stack([u[0] for u in U]), torch.tensor([u[1] for u in U], dtype=D64),
                    torch.stack([u[2] if u[2] is not None else torch.zeros(D, dtype=D64) for u in U]),
                    torch.tensor([u[3] for u in U], dtype=D64), Wo)]
                self.units = getattr(self, "units", 0)
            if L["heads"]:
                Wq = torch.stack([w for w, _, n_, _ in L["heads"] for _ in range(n_)]).to(dev)
                bq = torch.tensor([b + i for _, b, n_, _ in L["heads"] for i in range(n_)], dtype=D64, device=dev)
                WO = torch.zeros(D, len(bq), dtype=D64)
                c = 0
                for _, _, n_, os in L["heads"]:
                    for d, w in os:
                        for i in range(n_):
                            WO[d, c + i] += float(w[i])
                    c += n_
                L["attn"] = (Wq, bq, WO.to(dev))
            mv = lambda rb: (rb[0].to(dev), rb[1])
            L["writes"] = [(r, w.to(dev), b) for r, w, b in L["writes"]]
            L["stores"] = [(mv(a), [mv(x) for x in v]) for a, v in L["stores"]]
            if L["next"]:
                L["next"] = mv(L["next"])
            out.append(L)
        self.cache[e] = (D, out)
        return self.cache[e]

    def attend(self, q, key, val):
        """Plain softmax attention, a few heads at a time to fit in memory."""
        out = []
        for i in range(0, len(q), 6):
            s = torch.stack([q[i:i + 6], torch.ones_like(q[i:i + 6])], 1) @ key
            out.append(torch.softmax(BETA * s, -1) @ val)
        return torch.cat(out)

    @torch.no_grad()
    def step(self, e, reg, mem):
        D, layers = self.expert(e)
        x = torch.zeros(D, dtype=D64, device=dev)
        nxt, wr, st, heads, units = None, [], [], 0, 0
        for L in layers:
            dx = torch.zeros_like(x)
            if L["regs"]:
                q = torch.tensor([float(r) for r, _ in L["regs"]], dtype=D64, device=dev)
                v = self.attend(q, self.rkey, reg)
                dx.index_add_(0, torch.tensor([d for _, d in L["regs"]], device=dev), v)
            if L["heads"]:
                Wq, bq, WO = L["attn"]
                dx += WO @ self.attend(Wq @ x + bq, self.key, mem)
                heads += len(bq)
            if L["units"]:
                Wi, b, Wg, g, Wo = L["ffn"]
                dx += Wo @ (torch.relu(Wi @ x + b) * (Wg @ x + g))
                units += len(b)
            wr += [(r, w @ x + b) for r, w, b in L["writes"]]
            for (w, b), vals in L["stores"]:
                a = int(torch.round(w @ x + b))
                st += [(a + i, v @ x + c) for i, (v, c) in enumerate(vals)]
            if L["next"]:
                nxt = L["next"][0] @ x + L["next"][1]
            x = x + dx
        for r, v in wr:
            reg[r] = v
        for a, v in st:
            mem[a] = v
        logits = 2 * self.pc * nxt - self.pc ** 2
        return int(logits.argmax()), heads, units


def main(ckpt, *dumps):
    net = Net(ckpt)
    print("device", dev, "| vocabulary", len(net.pc))
    for p in dumps:
        f = open(p, "rb")
        k, = struct.unpack("<I", f.read(4))
        rd = lambda: (torch.from_numpy(np.frombuffer(f.read(256), np.float64).copy()).to(dev),
                      torch.from_numpy(np.frombuffer(f.read(1 << 24), np.uint8).copy()).to(dev).to(D64))
        reg, mem = rd()
        seq = struct.unpack(f"<{k + 1}I", f.read(4 * k + 4))
        regs = torch.from_numpy(np.frombuffer(f.read(256 * k), np.float64).reshape(k, 32).copy()).to(dev)
        mem1 = torch.from_numpy(np.frombuffer(f.read(1 << 24), np.uint8).copy()).to(dev).to(D64)
        t0, tok, heads, units, big = time.time(), seq[0], 0, 0, 0
        for i in range(k):
            tok, h, u = net.step(tok, reg, mem)
            heads, units = heads + h, units + u
            assert tok == seq[i + 1], f"token {i}: torch says {tok}, engine says {seq[i + 1]}"
            if not torch.equal(reg, regs[i]):
                bad = [(j, reg[j].item(), regs[i][j].item()) for j in range(32) if reg[j] != regs[i][j]]
                sys.exit(f"registers differ after token {i} (expert {seq[i]}): {bad}")
        bad = (mem != mem1).nonzero().flatten().tolist()
        assert not bad, [(hex(a), mem[a].item(), mem1[a].item()) for a in bad[:4]]
        print(f"{p.split('/')[-1]}: {k} tokens agree, all 32 registers after each one and all 2^24 memory cells identical; "
              f"{heads} softmax heads over 16.8M keys, {units} dense units, "
              f"{len(set(seq))} different experts, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(*sys.argv[1:])
