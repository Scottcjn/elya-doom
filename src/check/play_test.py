"""The practice exam again, but with Doom running in the weights: does what she learned carry over?

play_test.py doom-file [reflex-file] skill games
"""
import multiprocessing as mp
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
from doomnet import Doom


def game(a):
    path, reflex, skill, seed = a
    d = Doom(path)
    assert d.L.doom_reflex_load(d.d, reflex.encode() if reflex else None)
    d.boot(f"-warp 1 1 -skill {skill}", realtime=False)
    for _ in range(45 + random.Random(seed).randrange(40)):  # the melt, then a random wait so no two games are alike
        d.frame()
    d.L.doom_mind(d.d, 1)
    d.L.doom_goal(d.d, 1, 0, 0)
    for t in range(35 * 180):
        d.frame()
        d.L.doom_reflex(d.d)
        if t % 10 == 9:
            d.ask()
            d.frame()
            d.L.doom_reflex(d.d)
            r = d.console()
            if "no level" in r or "@E1M2" in r:
                return "exit", t / 35, hp, kills
            if "you are dead" in r:
                return "died", t / 35, 0, kills
            if m := re.search(r"health (\d+).*kills (\d+) of (\d+)", r):
                hp, kills = int(m[1]), int(m[2]) / int(m[3])
    return "stuck", 180, hp, kills


if __name__ == "__main__":
    path, reflex = sys.argv[1], sys.argv[2] if len(sys.argv) > 4 else None
    skill, n = int(sys.argv[-2]), int(sys.argv[-1])
    with mp.Pool(6) as p:
        rs = p.map(game, [(path, reflex, skill, s) for s in range(n)], 1)
    ex = [r for r in rs if r[0] == "exit"]
    print(f"in the weights, skill {skill}: exit {len(ex)}/{n}, died {sum(r[0] == 'died' for r in rs)}, stuck {sum(r[0] == 'stuck' for r in rs)}"
          + (f"; typical time {sorted(r[1] for r in ex)[len(ex) // 2]:.0f}s, health {sum(r[2] for r in ex) / len(ex):.0f}" if ex else "") + f", kills {100 * sum(r[3] for r in rs) / n:.0f}%")
