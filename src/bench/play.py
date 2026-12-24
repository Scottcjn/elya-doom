"""How well does the small net play? Every game starts where the level starts, with its real gear, and ends at the exit, with her death, or after three minutes.
Runs on Doom built for this PC, hundreds of games at once; the network that holds Doom computes the same, bit for bit (demos.sh).

play.py REFLEX.npz GAME.wad GAMES SKILLS LEVEL [LEVEL ...]        e.g.  play.py build/reflex.npz build/doom1.wad 192 1,3,4 1 2 3
First, once:  bash src/reflex/build_native.sh src/reflex/arena.c src/guest/mind.c       (needs third_party/doomgeneric-src, see demos.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reflex"))
from pool import EV, HEADS, Pool


def main():
    z = np.load(sys.argv[1])
    W = [(z[f"pi{k}.weight"], z[f"pi{k}.bias"]) for k in (0, 2, 4)]
    n, skills = int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")]
    r, cut = np.random.default_rng(0), np.cumsum((0,) + HEADS)

    def act(x):  # as in the game: one roll of the dice for each part of a move
        for k, (w, b) in enumerate(W):
            x = x @ w.T + b
            x = np.maximum(x, 0) if k < 2 else x
        out = np.empty((len(x), len(HEADS)), np.uint8)
        for h in range(len(HEADS)):
            out[:, h] = (x[:, cut[h]:cut[h + 1]] - np.log(-np.log(r.random((len(x), HEADS[h]))))).argmax(1)
        return out
    P = Pool(n, 8, sys.argv[2])
    for level in map(int, sys.argv[5:]):
        for skill in skills:
            P.config((level,), skill, skill, 1, 0)
            o, over = P.reset().copy(), np.zeros(n, bool)
            left, died, late, kills, secs = 0, 0, 0, np.zeros(n), []
            foes = P.info(0)[2]
            for t in range(3151):  # three minutes, two tics each
                a = act(o)
                a[over] = (6, 1, 1, 0, 0)
                o, e, d = P.step(a)
                o = o.copy()
                live = ~over
                kills += e[:, EV.index("kills")] * live
                for i in np.nonzero(live & (d > 0))[0]:
                    if e[i, EV.index("exited")]:
                        left += 1
                        secs.append(P.info(i)[11] / 35)
                    elif e[i, EV.index("died")]:
                        died += 1
                    else:
                        late += 1
                over |= d > 0
                if over.all():
                    break
            late += int((~over).sum())
            p = left / n
            half = 1.96 * (p * (1 - p) / n + 1.96 ** 2 / 4 / n ** 2) ** .5 / (1 + 1.96 ** 2 / n)
            mid = (p + 1.96 ** 2 / 2 / n) / (1 + 1.96 ** 2 / n)
            print(f"E1M{level} skill {skill}: {foes:3} enemies; reached the exit {left:3} of {n} ({p:.0%}, 95% sure it is {max(0, mid - half):.0%} to {min(1, mid + half):.0%}), died {died}, out of time {late}; typical time {np.median(secs) if secs else 0:.0f} s, kills {kills.mean():.1f}", flush=True)
    sys.stdout.flush()
    os._exit(0)


main()
