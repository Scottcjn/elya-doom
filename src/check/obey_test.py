"""Do the reflexes do what they are told? Each kind of order, many times, in the practice arena.

obey_test.py reflex.npz
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reflex"))
from pool import EV, HEADS, Pool

z = np.load(sys.argv[1])
W = [(z[f"pi{k}.weight"], z[f"pi{k}.bias"]) for k in (0, 2, 4)]


def act(o):
    h = np.maximum(o @ W[0][0].T + W[0][1], 0)
    h = np.maximum(h @ W[1][0].T + W[1][1], 0)
    q = h @ W[2][0].T + W[2][1]
    out, i = [], 0
    for n in HEADS:
        out.append(q[:, i:i + n].argmax(1))
        i += n
    return np.stack(out, 1).astype(np.uint8)


N = 192
P = Pool(N, 10)
P.config((1,), 3, 4, 0, 1)
o = P.reset().copy()
E = {n: i for i, n in enumerate(EV)}
KIND = ["kill that one", "get that item", "hold", "exit", "explore / go back"]
tot, ok, tm, t = {}, {}, {}, np.zeros(N)
peace = shots = waste = fire = hold_in = hold_n = 0
for step in range(3000):
    g = np.where(o[:, 22] > 0, 0, np.where(o[:, 23] > 0, 1, np.where(o[:, 24] > 0, 2, np.where(o[:, 25] > 0, 3, 4))))
    a = act(o)
    pc = o[:, 33] > 0
    peace, shots, fire = peace + pc.sum(), shots + (pc & (a[:, 3] > 0)).sum(), fire + (a[:, 3] > 0).sum()
    hold_n, hold_in = hold_n + (g == 2).sum(), hold_in + ((g == 2) & (o[:, 18] < .25)).sum()
    o, e, d = P.step(a)
    o = o.copy()
    g2 = np.where(o[:, 22] > 0, 0, np.where(o[:, 23] > 0, 1, np.where(o[:, 24] > 0, 2, np.where(o[:, 25] > 0, 3, 4))))
    waste += e[:, E["wasted"]].sum()
    t += 1
    reached = e[:, E["reached"]] > 0
    for i in np.nonzero(reached | (d > 0) | (g2 != g))[0]:
        k = KIND[g[i]]
        done = reached[i] or (g[i] == 3 and e[i, E["exited"]] > 0)
        tot[k] = tot.get(k, 0) + 1
        ok[k] = ok.get(k, 0) + done
        if done:
            tm.setdefault(k, []).append(t[i] * 2 / 35)
        t[i] = 0
for k in KIND:
    if k != "hold" and k in tot:
        print(f"{k:18} done {100 * ok[k] / tot[k]:3.0f}% of the time ({tot[k]} orders), typically in {np.median(tm.get(k, [0])):.0f}s")
print(f"hold               within 2 steps of the spot {100 * hold_in / max(hold_n, 1):.0f}% of the time")
print(f"don't shoot        trigger pulled in {100 * shots / max(peace, 1):.2f}% of decisions")
print(f"shots at nothing   {100 * waste / max(fire, 1):.0f} per 100 trigger pulls")
sys.stdout.flush()
os._exit(0)
