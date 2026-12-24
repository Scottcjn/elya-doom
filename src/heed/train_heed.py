"""Teach her what people want of her, in whatever words they say it.

While she reads what somebody said, her middle layers already hold what it means. This trains a small layer on top of each of
four of them, that reads it off there: one of the wishes in LABELS.txt. Together they vote. It costs no extra time, because she reads the sentence anyway.

train_heed.py MODEL.gguf OUT.npz [--layers l_out-12 l_out-16 ...]   learns from orders_*.tsv, and is tested on ../check/orders_unseen.json
"""
import argparse
import glob
import json
import os
import random
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
from elya_doom import PLACE

SIDE = ["ahead", "left", "right", "behind"]
TALK = [f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n" for q, a in (("hey elya", "Evening, cher. Doom's in my weights, and the kettle's on."), ("how does it work", "Each piece of Doom's code became a small expert of exact neurons. I write its tokens, and that is Doom running."),
        ("good evening", "Good evening. Come in, mind the puppies."), ("nice dress", "Thank you, sha. It survives explosions."))]


CHAT = "hi"  # the writers whose sentences are read in the chat as well


def labels():
    return [l.split()[0] for l in open(os.path.join(HERE, "LABELS.txt")) if re.match(r"[A-Z_]+ {2,}", l)]


def scene(r):
    """Any situation she may be in when somebody speaks."""
    side = lambda: r.choice(SIDE)
    gun = r.choice(["pistol", "pistol", "shotgun", "shotgun", "fists", "chaingun"])
    L = [f"health {r.randint(5, 110)} armor {r.choice([0, 0, 12, 76, 101])}, holding {gun}" + (f" ({r.randint(1, 90)})" if gun != "fists" else r.choice(["", ", no ammo left"])) + (f", has shotgun ({r.randint(0, 20)})" if gun != "shotgun" and r.random() < .4 else "")
         + f", kills {r.randint(0, 20)} of {r.randint(21, 54)}" + (", " + r.choice(list(PLACE.values())) if r.random() < .85 else "")]
    foes = [r.choice(["skynet robot", "smiling skynet robot", "Boris"]) for _ in range(r.choice([0, 1, 1, 2, 3, 4]))]
    if foes:
        L.append("enemies: " + "; ".join(f"E{i + 1} {f} {side()}, {r.randint(2, 40)} steps" for i, f in enumerate(foes)))
    things = r.sample(["shells", "bullets", "medkit", "small medkit", "green armor", "armor bonus", "health bonus", "shotgun", "red key", "chaingun"], r.choice([0, 1, 2, 3, 4]))
    if things:
        L.append("items: " + "; ".join(f"I{i + 1} {f} {side()}, {r.randint(3, 25)} steps" for i, f in enumerate(things)))
    if r.random() < .5:
        L.append(f"exploding toasters: B1 toaster {side()}, {r.randint(3, 20)} steps")
    if r.random() < .15:
        L.append(r.choice(["floor: wet with Pine-Sol, slippery", "just stepped on a little agent's toy bot", "Boris has commandeered 2 things here, switch him off to get them back", "standing in the pond, it burns"]))
    if r.random() < .25:
        L.append(f"friend: the janitor {side()}, {r.choice(['on his rounds', 'mopping up', 'waiting politely'])}, {r.randint(2, 9)} puppies following him")
    L.append("now: " + r.choice(["EXIT", "EXIT", "EXPLORE", "E1", "I1", "B1", "HOLD", "BACK"]) + f", {r.randint(1, 150)} steps to go")
    if r.random() < .15:
        L.append("the way out is shut: look around for a key, a door or a switch")
    if r.random() < .4:
        L.append("just now: " + r.choice(["took out one", "took out 2", "lost 11 health", "healed 25", "now holding shotgun", "took out one, lost 6 health"]))
    return "\n".join(L)


def spoken(t, r):
    """The same sentence as typed, shouted, or written down by a speech recognizer."""
    x = r.random()
    if x < .3:
        t = re.sub(r"[^\w' ]", "", t.lower())
    elif x < .4:
        t = t[:1].upper() + t[1:] + ("" if t[-1:] in ".!?" else ".")
    elif x < .43:
        t = t.upper()
    if r.random() < .12:
        t = r.choice(["elya ", "Elya, ", "hey elya ", "ok elya ", "girl "]) + t
    elif r.random() < .1:
        t = t.rstrip(".") + r.choice([" cher", " sha", " elya", " please", "!!"])
    return t


def states(model, sentences, layers, r):
    """What she holds in mind right after each sentence, layer by layer."""
    import elya_doom as E
    from lm import LM
    m = LM(model, watch=layers)
    base = {k: E.lesson(m, k, 16831) for k in ("chat", "play")}
    out, t0 = np.empty((len(layers), len(sentences), 0), np.float16), time.time()
    for n, k in enumerate(sorted(range(len(sentences)), key=lambda k: sentences[k][3])):  # first everything in the game, then the chat: going back and forth takes time
        text, where = sentences[k][1], sentences[k][3]
        who = r.choice(["FRIEND"] * 6 + ["NORA", "EMMA", "SOPHIA", "ROSIE"])
        said = f"{E.aloud(scene(r))}\n{who} SAYS: {text}" if where == 0 else text
        before = r.choice(["", "", *TALK]) if where else ""
        m.prompt(base["chat" if where else "play"] + m.encode(f"{before}<|im_start|>user\n{said}<|im_end|>\n<|im_start|>assistant\n"))
        s = m.rows()[:, -1]
        if not out.shape[2]:
            out = np.empty((len(layers), len(sentences), s.shape[1]), np.float16)
        out[:, k] = s
        if n % 1000 == 999:
            print(f"  read {n + 1} of {len(sentences)} in {time.time() - t0:.0f}s", flush=True)
    return out


def fit(X, y, n, decay, steps=600):
    """One linear layer: softmax regression with weight decay, on standardized states."""
    import torch
    d = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A, b = torch.tensor((X - mu) / sd, device=d), torch.tensor(y, device=d)
    W = torch.zeros((X.shape[1], n), device=d, requires_grad=True)
    B = torch.zeros(n, device=d, requires_grad=True)
    opt = torch.optim.Adam([W, B], 2e-3)
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = 2e-3 * (1 - s / steps) + 1e-5
        i = torch.randint(0, len(b), (1024,), device=d)
        loss = torch.nn.functional.cross_entropy(A[i] @ W + B, b[i], label_smoothing=.05) + decay * (W ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    W, B = W.detach().cpu().numpy(), B.detach().cpu().numpy()
    return (W / sd[:, None]).astype(np.float32), (B - mu / sd @ W).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--layers", nargs="+", default=["l_out-16", "l_out-18", "l_out-20", "l_out-22"])
    ap.add_argument("--times", type=int, default=2)
    ap.add_argument("--decay", type=float, default=1e-3)
    ap.add_argument("--keep", default=os.path.join(HERE, "..", "..", "build", "heed_states.npy"), help="where the states wait between the two halves of the work")
    ap.add_argument("--again", action="store_true", help="only train; the states are there already")
    ap.add_argument("--read", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    r, L = random.Random(5), labels()
    data = []
    for f in sorted(glob.glob(os.path.join(HERE, "orders_*.tsv"))):
        for l in open(f):
            k, t = l.rstrip("\n").split("\t")
            data += [(k, spoken(t, r) if j else t, f[-5], 0) for j in range(a.times)]
            data += [(k, spoken(t, r), f[-5], 1)] * (f[-5] in CHAT)  # what is said before the game starts, she reads in another frame of mind
    exam = [(x["label"], x["text"], f) for f in ("orders_unseen.json", "orders_unseen2.json") for x in json.load(open(os.path.join(HERE, "..", "check", f))) for _ in range(3)]
    exam += [("REMARK", x["text"], "plain_exam.json") for x in json.load(open(os.path.join(HERE, "..", "check", "plain_exam.json"))) for _ in range(3)]
    exam += [("REMARK" if x["side"] == "-" else "POLITICS", x["text"], f"{f}, {dict(L='from the left', R='from the right').get(x['side'], 'only sounds like it')}") for f in ("politics_exam.json", "politics_exam2.json") if os.path.exists(os.path.join(HERE, "..", "check", f)) for x in json.load(open(os.path.join(HERE, "..", "check", f))) for _ in range(3)]
    exam = [(*x, 0) for x in exam] + [(k, t, f"in the chat, {f}", 1) for k, t, f in exam if k in ("POLITICS", "REMARK")]
    if a.read:
        np.save(a.keep, states(a.model, data + exam, a.layers, r))
        sys.stdout.flush()
        os._exit(0)
    print(f"{len({x[1] for x in data})} sentences by {len({x[2] for x in data})} writers, {len(L)} wishes", flush=True)
    if not a.again:  # in a process of its own: torch and llama.cpp each bring their own CUDA
        subprocess.run([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--read"], check=True)
    S = np.load(a.keep)
    y, who = np.array([L.index(x[0]) for x in data]), np.array([x[2] for x in data])
    ye = np.array([L.index(x[0]) for x in exam])
    sure = lambda q: np.exp(q - q.max(1, keepdims=True)) / np.exp(q - q.max(1, keepdims=True)).sum(1, keepdims=True)
    new, p, Ws, Bs = np.zeros((len(y), len(L))), np.zeros((len(ye), len(L))), [], []
    for i, layer in enumerate(a.layers):  # each layer votes with how sure it is
        X, one = S[i, :len(data)].astype(np.float32), np.zeros((len(y), len(L)))
        for w in sorted(set(who)):  # how well does it understand somebody it has never heard?
            W, B = fit(X[who != w], y[who != w], len(L), a.decay)
            one[who == w] = sure(X[who == w] @ W + B)
        W, B = fit(X, y, len(L), a.decay, 1500)
        Ws, Bs, new, p = Ws + [W], Bs + [B], new + one, p + sure(S[i, len(data):].astype(np.float32) @ W + B) / len(a.layers)
        print(f"{layer:10} understands a new speaker {100 * (one.argmax(1) == y).mean():.1f}% of the time; all so far together {100 * (new.argmax(1) == y).mean():.1f}%", flush=True)
    g = p.argmax(1)
    for f in sorted({x[2] for x in exam}):
        m = np.array([x[2] == f for x in exam])
        print(f"{f}: {100 * (g == ye)[m].mean():.1f}% of {m.sum() // 3} sentences, each in 3 situations")
    for k in range(0, len(exam), 3):
        if (g[k:k + 3] != ye[k:k + 3]).any():
            print(f"   {exam[k][0]:9} heard as {', '.join(f'{L[j]} {p[k + n, j]:.2f}' for n, j in enumerate(g[k:k + 3]))}: {exam[k][1]}")
    np.savez_compressed(a.out, w=np.stack(Ws).astype(np.float16), b=np.stack(Bs), layers=a.layers, labels=L)
    print("saved", a.out)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
