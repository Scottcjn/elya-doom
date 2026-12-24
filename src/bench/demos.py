"""Is it really Doom, and how fast? id Software's own three demo recordings, played in the network and by an impartial witness.

demos.py path/to/doom1.wad [--fast]        needs a finished build (amd/setup.sh or build.sh), gcc and git; about 15 minutes, with --fast about 4

  exact   every token of the network is compared with a reference processor: each register it writes, each byte it stores, the next token.
          Then every picture with Doom's published source code, built for this PC by gcc (witness.c).
  fast    the same demos without any checking, on one processor core. This is Doom's classic -timedemo.
--fast leaves out the first comparison.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DG, COMMIT = "https://github.com/ozkl/doomgeneric", "e257a09527062bfb986b6e5e0780839b6cbd5b71"
TICS = {1: 5026, 2: 3836, 3: 2134}  # as every Doom reports them for the shareware game, version 1.9
FRAME = re.compile(r"^\[frame (\d+):.*?hash ([0-9a-f]{16})", re.M)
QUIET = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}


def run(cmd, **k):
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=QUIET, **k)
    return r.stdout, r.stderr


def witness(tmp):
    src = os.path.join(ROOT, "third_party", "doomgeneric-src")
    if not os.path.isdir(os.path.join(src, "doomgeneric")):
        subprocess.run(["git", "clone", "-q", DG, src], check=True)
        subprocess.run(["git", "-C", src, "checkout", "-q", COMMIT], check=True)
    dg = os.path.join(src, "doomgeneric")
    names = re.search(r"^SRC_DOOM = (.*)$", open(os.path.join(dg, "Makefile")).read(), re.M)[1].replace(".o", "").split()
    flags = ["-O2", "-w", "-DNORMALUNIX", "-DLINUX", "-DSNDSERV", "-D_DEFAULT_SOURCE", "-DDOOMGENERIC_RESX=320", "-DDOOMGENERIC_RESY=200", "-I" + dg]
    files = [os.path.join(dg, n + ".c") for n in names if n != "doomgeneric_xlib"]
    here = os.path.join(ROOT, "src", "bench", "witness.c")
    out = []
    for name, extra, fs in (("doom", [], files), ("doom_mapped", ["-DMAPPED"], [f for f in files if not f.endswith("w_file_stdc.c")])):
        out.append(os.path.join(tmp, name))
        subprocess.run(["gcc", *flags, *extra, here, *fs, "-lm", "-o", out[-1]], check=True)
    return out


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if not a:
        sys.exit(__doc__)
    wad, tmp = os.path.abspath(a[0]), tempfile.mkdtemp()
    if hashlib.md5(open(wad, "rb").read()).hexdigest() != "f0cefca49926d00903cf57551d901abe":
        print("Careful: this is not the shareware doom1.wad, version 1.9. The demos may differ.")
    net, elf, plain = (os.path.join(ROOT, "build", x) for x in ("netrun", "doom.elf", "plain.safetensors"))
    if not os.path.exists(plain) or os.path.getmtime(plain) < os.path.getmtime(elf):  # id's own data: no levels, pictures or story of ours
        subprocess.run([sys.executable, os.path.join(ROOT, "src", "compiler", "build_weights.py"), elf, wad, plain], check=True, stdout=subprocess.DEVNULL)
    published, mapped = witness(tmp)
    core = ["taskset", "-c", str(sorted(os.sched_getaffinity(0))[-1])] if shutil.which("taskset") else []
    print(f"{'':8}{'game steps':>11}{'pictures':>10}{'tokens':>14}{'instructions':>15}  {'against the reference':24}{'pictures unlike gcc-Doom':26}{'one core':>10}")
    T = [0] * 4
    for d, tics in TICS.items():
        cmd = ["-timedemo demo%d" % d]
        if "--fast" in sys.argv:
            out, err = run([net, plain, "9999", *cmd])
            same = "not compared"
        else:
            out, err = run([net, plain, "9999", *cmd, "--verify", elf])
            m = re.search(r"VERIFIED: .* (\d+) mismatches", err)
            same = f"{m[1]} errors" if m else "DIFFERENT: " + (re.findall(r"MISMATCH.*", out) or ["?"])[0]
        assert f"timed {tics} gametics" in out + err, "the demo did not run to its end"
        ours = dict(FRAME.findall(out))
        n, tok, ins = (int(x) for x in re.search(r"(\d+) frames, (\d+) tokens, (\d+) instr", err).groups())
        a, b = (dict(FRAME.findall(run([w, "-iwad", wad, *cmd[0].split()])[0])) for w in (published, mapped))
        assert len(ours) == len(a) == len(b)
        far = f"{sum(ours[k] != b[k] for k in ours)} (as published {sum(ours[k] != a[k] for k in ours)})"
        secs = min(float(re.search(r"instructions in ([\d.]+)s", run([*core, net, plain, "9999", *cmd, "--quiet"])[1])[1]) for _ in range(2))
        print(f"demo{d:<4}{tics:11,}{len(ours):10,}{tok:14,}{ins:15,}  {same:24}{far:26}{len(ours) / secs:6.1f} pictures/s, {tok / secs / 1e6:.2f}M tokens/s, {secs:.1f} s", flush=True)
        T = [x + y for x, y in zip(T, (tics, len(ours), tok, ins))]
    print(f"{'all':8}{T[0]:11,}{T[1]:10,}{T[2]:14,}{T[3]:15,}")
    shutil.rmtree(tmp)


main()
