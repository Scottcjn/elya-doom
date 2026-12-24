"""An honest look at what the taste layer is worth: lines the way she speaks now, shuffled among lines from before, for a judge who does not know which is which.

blind.py MODEL.gguf OLDDIR OUTDIR [how many of each] [seed]      -> OUTDIR/blind.txt for the judges, OUTDIR/key.json for afterwards
Judge number k writes OUTDIR/verdictsk.txt (JUDGING.txt); with "0 599" in OUTDIR/judgedk.txt, the numbers of the first and last line, OUTDIR is also the
next lesson for train_taste.py: nothing teaches as well as the lines that got through.
"""
import glob
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
sys.path.insert(0, os.path.join(HERE, "..", "heed"))
import elya_doom as E
from manners import call_right, dashboard, proper
from train_heed import scene, spoken


def short(text):
    p = text.split("\n")
    a, names = p[0].replace("holding ", "").replace(", kills ", ", beaten "), []
    for q in p[1:]:
        if q.startswith(("enemies", "items", "exploding")):
            names += [re.sub(r"^\s*[EIB]\d ", "", x) for x in q.split(": ", 1)[1].split(";")]
        elif " SAYS: " not in q and not q.startswith("now:"):
            names.append(q)
    return a + (" | " + ", ".join(names) if names else "")


def main():
    model, old, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 300
    r, rows = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 77), []
    os.makedirs(out, exist_ok=True)
    lines = [l.rstrip("\n").split("\t") for l in open(old + "/lines.tsv")]
    r.shuffle(lines)
    for x in lines:  # before: one line, stopped only by the plain rules
        text = x[5].replace(" / ", "\n")
        if proper(x[4], text) and (x[3] or not dashboard(x[4])):
            rows.append(("before", x[1], x[2], x[3], x[4], text))
        if len(rows) == n:
            break
    said = [l.rstrip("\n").split("\t") for f in sorted(glob.glob(os.path.join(HERE, "..", "heed", "orders_[a-g].tsv"))) for l in open(f)]
    remarks, orders = [t for k, t in said if k == "REMARK"], [t for k, t in said if k != "REMARK"]
    m = E.Mind(model, 0)
    m.start()
    m.ready.wait()
    asked = sum(bool(x[3]) for x in rows)
    quiet, took, want = 0, [], {True: asked, False: n - asked}
    while want[True] or want[False]:
        order = who = None
        text = scene(r)
        if want[True] and (not want[False] or r.random() < .42):
            order, who = spoken(r.choice(remarks if r.random() < .7 else orders), r), r.choice(["FRIEND"] * 4 + ["NORA", "EMMA", "SOPHIA", "ROSIE"])
        t0, first = time.time(), None
        m.jobs.put(("play", text + (f"\n{who} SAYS: {order}" if order else ""), bool(order), t0, E.moves(text.split("\nnow:")[0], bool(order), False)))
        words, line = [], ""
        while True:
            e = m.out.get()
            if e[0] == "act":
                line = e[4]
            elif e[0] == "words":
                first = first or time.time() - t0
                words.append(e[1])
            elif e[0] in ("diary", "aside"):
                break
        t = " ".join(words).strip()
        if not t:
            quiet += not order
            continue
        if order:
            took.append(first)
            t = call_right(t, who.capitalize())
        m.recent = (m.recent + [t.lower()])[-10:]
        rows.append(("now", line, who or "", order or "", t, text))
        want[bool(order)] -= 1
    r.shuffle(rows)
    with open(out + "/blind.txt", "w") as f:
        for i, (_, move, who, order, t, text) in enumerate(rows):
            f.write(f"{i}\t[{re.sub(r' [EIB]\d', '', move)}]\t{who + ': ' + order if order else ''}\t>> {t}\t({short(text)})\n")
    with open(out + "/lines.tsv", "w") as f:
        for i, (_, move, who, order, t, text) in enumerate(rows):
            f.write("\t".join((str(i), move, who, order, t, text.replace("\n", " / ") + (f" / {who} SAYS: {order}" if order and " SAYS: " not in text else ""))) + "\n")
    json.dump([x[0] for x in rows], open(out + "/key.json", "w"))
    took.sort()
    print(f"{len(rows)} lines; by herself she kept quiet {quiet} of {quiet + n - asked} times; first sentence of an answer after {1000 * took[len(took) // 2]:.0f} ms typical, {1000 * took[int(len(took) * .9)]:.0f} ms slow")
    sys.stdout.flush()
    os._exit(0)


main()
