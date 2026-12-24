"""Does the game live in the weights? Change one random weight in a busy expert and run Doom again.

Each change is run twice: once to compare pictures, once in lockstep with the reference machine, which
notices the first wrong register, byte or token. A change with no effect at all should be one that
multiplies a neuron that is always zero here (say, the carry of a sum that never overflows); the test checks
that too, by looking at the neuron's value every time the expert runs."""
import os
import random
import re
import subprocess
import sys
import tempfile

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
from doomnet import ROOT, Doom

CK, FR, CMD = os.path.join(ROOT, "build", "doom.safetensors"), 60, "-warp 1 1 -skill 3"


def run(path):
    r = subprocess.run([os.path.join(ROOT, "build", "netrun"), path, str(FR), CMD], capture_output=True, text=True, errors="replace", timeout=60)
    return [l.split("hash ")[1][:16] for l in r.stdout.splitlines() if l.startswith("[frame")], r


def main(trials):
    t, meta = load_file(CK), safe_open(CK, "np").metadata()
    good, _ = run(CK)
    d = Doom(CK)
    d.boot(CMD, realtime=False)
    for _ in range(FR):
        d.frame()
    hits = np.frombuffer(d.hits(), np.uint32)
    busy = np.nonzero(hits > 100)[0]
    print(f"{len(busy)} experts ran more than 100 times in {FR} frames")
    random.seed(4)
    out = {}
    for i in range(trials):
        e = int(random.choice(busy))
        ops = range(t["expert.ptr"][e], t["expert.ptr"][e + 1])
        rows = [r for k in ops for r in range(t["op.row"][k], t["op.row"][k] + t["op.nrow"][k])]
        ws = [w for r in rows for w in range(t["row.ptr"][r], t["row.ptr"][r + 1])]
        if not ws:
            continue
        w = random.choice(ws)
        old = t["row.weight"][w]
        t["row.weight"][w] = old * 1.5
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            save_file(t, f.name, meta)
            try:
                h, r = run(f.name)
                if r.returncode:
                    what = "crashed after %d frames" % len(h)
                else:
                    bad = next((j for j, (a, b) in enumerate(zip(good, h)) if a != b), None)
                    what = "picture wrong from frame %d" % (bad + 1) if bad is not None else "no visible change"
            except subprocess.TimeoutExpired:
                what = "hung"
            v = subprocess.run([os.path.join(ROOT, "build", "netrun"), f.name, str(FR), CMD, "--quiet", "--verify", os.path.join(ROOT, "build", "doom.elf")],
                               capture_output=True, text=True, errors="replace", timeout=120)
            m = re.search(r"after (\d+) tokens", v.stdout)
            lock = "identical run" if "VERIFIED" in v.stderr else f"wrong at token {int(m[1]):,}" if m else "wrong"
            if lock == "identical run":
                a = subprocess.run([os.path.join(ROOT, "build", "netrun"), CK, str(FR), CMD, "--quiet", "--watch", str(e), str(int(t["row.dim"][w]))],
                                   capture_output=True, text=True, errors="replace", timeout=120).stdout
                lock += ", neuron: " + a.strip().splitlines()[-1]
        t["row.weight"][w] = old
        k = "execution changed" if "identical" not in lock else "no effect"
        out[k] = out.get(k, 0) + 1
        print(f"  {d.names[e]:24} weight {old:12g} x 1.5: {what:28} | {lock}")
    print(out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
