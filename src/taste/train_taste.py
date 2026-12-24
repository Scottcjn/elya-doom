"""Teach her taste: a small layer on her own state that feels, at the end of a sentence, whether it is one of hers, and whether it shines.

She thinks of several lines at once and says the best (elya_doom.py); this is how she knows which one that is.
train_taste.py MODEL.gguf OUT.npz DIR [DIR ...]     each DIR: lines.tsv from collect.py or blind.py, verdicts*.txt from the judges (JUDGING.txt)
"""
import glob
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
from manners import dashboard, fit as decent, so

LAYERS = ["l_out-12", "l_out-16", "l_out-18", "l_out-20", "l_out-22", "l_out-26"]
FIRST = r"(.+?(?<!\bMr)(?<!\bMrs)(?<!\bDr)(?<!\bSt)[.!?])\s+\S"


def read(model, d):
    """Let her read each line again, and keep what she had in mind: at the end and on average, after the first sentence and after all of it."""
    import elya_doom as E
    from lm import LM
    rows = [l.rstrip("\n").split("\t") for l in open(d + "/lines.tsv")]
    m = LM(model, watch=LAYERS)
    base, t0, out = E.lesson(m, "play", 0), time.time(), None
    for k, x in enumerate(rows):
        text = x[5].replace(" / ", "\n")
        m.prompt(base + m.encode(f"<|im_start|>user\n{E.aloud(text)}<|im_end|>\n<|im_start|>assistant\n{x[1]} |"))
        t = m.encode(" " + x[4])[:48]
        m.feed(t)
        r, first, cut = m.rows(), re.match(FIRST, x[4]), len(t)
        if first:
            s = ""
            for cut, tok in enumerate(t, 1):
                s += m.piece(tok).decode("utf8", "ignore")
                if len(s.strip()) >= len(first[1]):
                    break
        if out is None:
            out = np.lib.format.open_memmap(d + "/felt.npy", "w+", np.float16, (len(rows), 2, 2, len(LAYERS), r.shape[2]))
        for j, c in enumerate((cut, len(t))):
            out[k, j, 0], out[k, j, 1] = r[:, c - 1], r[:, :c].mean(1)
        if k % 1000 == 999:
            print(f"  read {k + 1} of {len(rows)} in {time.time() - t0:.0f}s", flush=True)
    out.flush()
    sys.stdout.flush()
    os._exit(0)


def load(d):
    lines = [l.rstrip("\n").split("\t") for l in open(d + "/lines.tsv")]
    votes = [[] for _ in lines]
    for f in sorted(glob.glob(d + "/verdicts*.txt")):
        code = {int(p[0]): p[1] for p in map(str.split, open(f)) if len(p) == 2 and p[0].isdigit()}
        first, last = map(int, open(f.replace("verdicts", "judged")).read().split())
        for i in {*range(first, last + 1), *range(40)}:  # the first forty went to all of them, to see how well they agree
            votes[i].append(code.get(i, "-"))
    most = [max(sorted(set(v)), key=v.count) if v else None for v in votes]
    many = [v for v in votes if len(v) > 2]
    if many:
        pairs = [(a[0] == "N") == (b[0] == "N") for v in many for i, a in enumerate(v) for b in v[:i]]
        print(f"two judges agree on whether a line is a no in {np.mean(pairs):.0%} of cases ({len(many)} lines seen by all)")
    # Lines that the plain rules stop anyway (manners.py) teach nothing here, nor do right numbers a judge could not check, or a "mon coeur".
    rules = lambda x: not decent(x[4]) or not so(x[4], x[5].replace(" / ", "\n")) or (not x[3] and dashboard(x[4]))
    unsure = lambda x, v: v and v[0] == "N" and ("steps" in x[4] or "mon coeur" in x[4].lower())
    judged = np.array([v is not None and not rules(x) and not unsure(x, v) for x, v in zip(lines, most)])
    share = lambda ok: np.array([np.mean([ok(x) for x in v]) if v else 0. for v in votes])  # how many of the judges say so
    return lines, judged, share(lambda x: x == "N1"), share(lambda x: x[0] == "N"), share(lambda x: x == "G")


def fit(X, y, decay=3e-2, steps=900):
    import torch
    d = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A, b = torch.tensor((X - mu) / sd, device=d), torch.tensor(y.astype(np.float32), device=d)
    W, B = torch.zeros(X.shape[1], device=d, requires_grad=True), torch.zeros(1, device=d, requires_grad=True)
    opt, up = torch.optim.Adam([W, B], 1e-3), torch.tensor(float((len(y) - y.sum()) / max(1, y.sum())) ** .5, device=d)
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (1 - s / steps) + 1e-5
        i = torch.randint(0, len(b), (1024,), device=d)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(A[i] @ W + B, b[i], pos_weight=up) + decay * (W ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    W, B = W.detach().cpu().numpy(), B.detach().cpu().numpy()
    return (W / sd).astype(np.float32), (B - mu / sd @ W).astype(np.float32)


def auc(s, y):
    r, y = np.argsort(np.argsort(s)) + 1, y >= .5
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / max(1, y.sum() * (~y).sum())


def small(F, y, steps=4000):
    """A handful of numbers -> how likely. Plain logistic regression."""
    mu, sd = F.mean(0), F.std(0) + 1e-9
    A, w, b = (F - mu) / sd, np.zeros(F.shape[1]), 0.
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(A @ w + b)))
        w -= .3 * (A.T @ (p - y) / len(y) + 1e-3 * w)
        b -= .3 * (p - y).mean()
    return np.append(w / sd, b - (mu / sd * w).sum())


def traits(wrong, shine, words, asked):
    """What decides in the end: how it feels, how long it is (short is safe but dull), and whether somebody is waiting."""
    n = np.asarray(words, float)
    return np.stack([wrong, shine, np.log(n), n / 10, np.asarray(asked, float), shine * np.log(n)], -1)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if a[0] == "read":
        return read(a[1], a[2])
    model, out, dirs = a[0], a[1], a[2:]
    X, no, gold, group, words, asked = [], [], [], [], [], []
    for d in dirs:
        if not os.path.exists(d + "/felt.npy") or os.path.getmtime(d + "/felt.npy") < os.path.getmtime(d + "/lines.tsv"):  # in a process of its own: torch and llama.cpp each bring their own CUDA
            subprocess.run([sys.executable, os.path.abspath(__file__), "read", model, d], check=True)
        lines, judged, _, n2, g = load(d)
        F, i = np.load(d + "/felt.npy", mmap_mode="r"), np.nonzero(judged)[0]
        k = len(group) and max(group) + 1
        X, no, gold, group = X + [F[i, 1]], no + [n2[i]], gold + [g[i]], group + [*(k + i)]
        words, asked = words + [len(lines[j][4].split()) for j in i], asked + [bool(lines[j][3]) for j in i]
        print(f"{d}: {len(i)} lines, {n2[i].mean():.0%} not hers, {g[i].mean():.0%} gold")
    X, no, gold, group, words, asked = np.concatenate(X), np.concatenate(no), np.concatenate(gold), np.array(group), np.array(words), np.array(asked)
    W, B, S = [], [], []
    for what, y in (("not hers", no), ("gold", gold)):
        s, w, b = np.zeros(len(y)), [], []
        for kind in range(2):
            for l in range(len(LAYERS)):
                x, one = X[:, kind, l].astype(np.float32), np.zeros(len(y))
                for f in range(5):  # judged on lines it has not learned from
                    te = group % 5 == f
                    ww, bb = fit(x[~te], y[~te])
                    one[te] = x[te] @ ww + bb
                ww, bb = fit(x, y)
                m, sd = one.mean(), one.std()
                s += (one - m) / sd
                w, b = w + [ww / sd], b + [(bb[0] - m) / sd]
        n = len(w)
        W, B, S = W + [np.stack(w) / n], B + [np.array(b) / n], S + [s / n]
        print(f"{what:9} tells them apart {auc(S[-1], y):.3f} (0.5 is guessing, 1 is always)", flush=True)
    T, last = traits(S[0], S[1], words, asked), []
    P = np.zeros((2, len(no)))
    for k, y in enumerate((no, gold)):
        for f in range(5):
            te = group % 5 == f
            c = small(T[~te], y[~te])
            P[k, te] = 1 / (1 + np.exp(-(T[te] @ c[:-1] + c[-1])))
        last.append(small(T, y))
        print(f"   with length and all: {auc(P[k], y):.3f}")
    worth = P[1] - .6 * P[0]
    r, limits = np.random.default_rng(0), []
    for who, m in (("by herself", ~asked), ("asked", asked)):
        j = np.nonzero(m)[0]
        print(f"{who}: one line {no[j].mean():.0%} not hers, {gold[j].mean():.0%} gold")
        q = j[r.integers(0, len(j), (40000, 4))]
        c = q[np.arange(len(q)), worth[q].argmax(1)]
        for keep in (1, .8, .6, .4):
            lim = np.quantile(worth[c], 1 - keep)
            ok = worth[c] >= lim
            print(f"     best of four, said {keep:.0%} of the time (worth {lim:.3f}): {no[c][ok].mean():.0%} not hers, {gold[c][ok].mean():.0%} gold, {np.mean(words[c][ok]):.1f} words")
            if keep == (.6 if who == "by herself" else .8):
                limits.append(lim)
        if who == "by herself":
            limits.append(np.quantile(worth[c], .75))
    np.savez_compressed(out, w=np.stack(W).astype(np.float32), b=np.stack(B).astype(np.float32), last=np.stack(last).astype(np.float32), limits=np.array([limits[0], limits[2], limits[1]], np.float32), layers=LAYERS)
    print("worth saying: by herself, when asked, and what shines:", np.round([limits[0], limits[2], limits[1]], 3), "| saved", out)


if __name__ == "__main__":
    main()
