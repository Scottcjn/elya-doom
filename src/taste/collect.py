"""Let her talk, thousands of times, in all kinds of situations, and keep what she says together with what she had in mind at the end
of each sentence. Judges then say which lines are truly hers (see JUDGING.txt), and train_taste.py teaches a small layer to tell.

collect.py MODEL.gguf OUTDIR [how many] [seed]      -> OUTDIR/lines.tsv, OUTDIR/states.npy
"""
import glob
import json
import os
import random
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
sys.path.insert(0, os.path.join(HERE, "..", "heed"))
import elya_doom as E
from lm import LM
from train_heed import scene, spoken

LAYERS = ["l_out-16", "l_out-18", "l_out-20", "l_out-22"]
MACHINES = ["Ryzen 7 8845HS (8 cores, 16 threads) for Doom, RTX 4070 (8 GB) for thinking and talking, 90 GB of memory", "Ryzen 9 7900X (12 cores, 24 threads) for Doom, Radeon RX 9060 XT (16 GB) for thinking and talking, 30 GB of memory"]


def main():
    model, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2400
    r = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 21)
    random.seed(r.random())
    os.makedirs(out, exist_ok=True)
    said = [l.rstrip("\n").split("\t") for f in sorted(glob.glob(os.path.join(HERE, "..", "heed", "orders_*.tsv"))) for l in open(f)]
    remarks, orders = [t for k, t in said if k == "REMARK"], [t for k, t in said if k != "REMARK"]
    m = LM(model, watch=LAYERS, seed=r.randrange(1 << 30))
    heed, base = E.Heed(), E.lesson(m, "play", 0)
    lines, states, t0 = [], [], time.time()
    while len(lines) < n:
        text, order, who = scene(r), None, None
        if r.random() < .42:
            order = spoken(r.choice(remarks if r.random() < .7 else orders), r)
            who = r.choice(["FRIEND"] * 4 + ["NORA", "EMMA", "SOPHIA", "ROSIE"])
            if E.MACHINE.search(order):
                text += "\nyou run on: " + r.choice(MACHINES)
            text += f"\n{who} SAYS: {order}"
        m.prompt(base + m.encode(f"<|im_start|>user\n{E.aloud(text)}<|im_end|>\n<|im_start|>assistant\n"))
        may = E.moves(text.split("\nnow:")[0], bool(order), False)
        if order:
            may = heed.moves(m.rows()[:, -1], may, text, "EXIT")[1]
        as_ = {E.words_for(x, text) + " |": x for x in may}
        line, due = m.choose(list(as_), 0 if order else .5)
        m.feed(due)
        whole, ends = "", []
        for s in m.reply(34, ("\n",), ("-", "--", "\u2013", "\u2014") if order else ()):
            whole += s
            if re.search(r"[.!?]\s*$", whole):
                ends.append((len(whole.strip()), np.concatenate([m.state(i) for i in range(len(LAYERS))]).astype(np.float16)))
        t = whole.split("\n")[0].strip().strip('"').strip()
        if len(t) < 4 or not ends:
            continue
        first = re.match(r"(.+?(?<!\bMr)(?<!\bMrs)(?<!\bDr)(?<!\bSt)[.!?])\s+\S", t)
        a = next((x for k, x in ends if first and k >= len(first[1])), None)
        states.append(np.stack([a if a is not None else ends[-1][1], ends[-1][1]]))  # after her first sentence, and after the last
        lines.append((line[:-2], who or "", order or "", t, text.replace("\n", " / ")))
        if len(lines) % 400 == 0:
            print(f"{len(lines)} lines in {time.time() - t0:.0f}s", flush=True)
    with open(out + "/lines.tsv", "w") as f:
        for i, x in enumerate(lines):
            f.write("\t".join([str(i), *x]) + "\n")
    np.save(out + "/states.npy", np.stack(states))
    print("saved", len(lines), "lines")
    sys.stdout.flush()
    os._exit(0)


main()
