"""A small band that plays a standard MIDI file: render(midi_bytes, rate) -> (stereo int16, loop start sample).

Everything is made here from numbers, no samples or soundfonts: distorted guitars double-tracked left and right
(short notes are palm-muted), bass, drums, harpsichord, a small pipe organ, a string quartet, a music box and a
parlour piano, in a small room, levelled like a finished record (-16 LUFS, peaks under -1 dB).
The song plays to its end and then again from the loop start, for ever, without a seam: the loop's first seconds are
rendered once more after its end, so that every tail carries over. A MIDI marker "loop" says where the loop starts;
without one the whole song loops. The result is kept in build/band-<hash>.npy, so the next start is instant.
  python3 band.py IN.mid OUT.wav
"""
import bisect
import glob
import hashlib
import os
import struct
import sys
import wave

import numpy as np
from scipy import ndimage, signal

HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "build")
HEAD, LUFS, CEIL = 4.0, -16.0, -1.4
PM_SHORT = .075  # a distorted-guitar note shorter than this is palm-muted
GAIN = dict(guitar=1.4, lead=2.1, bass=1.4, drums=1.4, harpsichord=1.6, organ=.72, strings=.55, box=1.1, piano=2.4, clean=.5)


def render(midi, rate=24000):
    """MIDI bytes -> (int16 array (n, 2), loop start): play it all once, then from the loop start for ever."""
    song = read(midi)
    loop = round(song[1] * rate) + round(HEAD * rate)
    key = hashlib.sha1(midi + struct.pack("<I", rate) + open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
    path = os.path.join(KEEP, f"band-{key}.npy")
    try:
        return np.load(path), loop
    except (OSError, ValueError):
        pass
    mix, _ = play(*song, rate)
    a = master(mix, rate)
    try:
        os.makedirs(KEEP, exist_ok=True)
        tmp = f"{path}.{os.getpid()}-{id(a)}.tmp"
        with open(tmp, "wb") as f:
            np.save(f, a)
        os.replace(tmp, path)
        for p in sorted(glob.glob(os.path.join(KEEP, "band-*.npy")), key=os.path.getmtime)[:-2]:  # keep the newest two
            os.remove(p)
    except OSError:
        pass
    return a, loop


# ---- reading ----

def vlq(b, i):
    x = 0
    while True:
        c = b[i]
        x, i = x << 7 | c & 127, i + 1
        if c < 128:
            return x, i


def read(b):
    """MIDI bytes -> (notes, loop start s, end s, seconds a beat). A note is a dict: t0, t1, ch, key, vel, prog, gain, pan, mod, rev, id."""
    if b[:4] != b"MThd":
        raise ValueError("not a standard MIDI file")
    ntr, div = struct.unpack(">HH", b[10:14])
    pos, ev = 8 + struct.unpack(">I", b[4:8])[0], []
    for tn in range(ntr):
        if b[pos:pos + 4] != b"MTrk":
            break
        tr = b[pos + 8:pos + 8 + struct.unpack(">I", b[pos + 4:pos + 8])[0]]
        pos += 8 + len(tr)
        i = t = run = 0
        while i < len(tr):
            d, i = vlq(tr, i)
            t += d
            s = tr[i]
            if s == 0xFF:
                n, j = vlq(tr, i + 2)
                ev.append((t, tn, len(ev), 0xFF, tr[i + 1], tr[j:j + n]))
                i = j + n
            elif s in (0xF0, 0xF7):
                n, j = vlq(tr, i + 1)
                i = j + n
            else:
                if s & 128:
                    run, i = s, i + 1
                k = 1 if run & 0xE0 == 0xC0 else 2
                ev.append((t, tn, len(ev), run, tr[i], tr[i + 1] if k == 2 else 0))
                i += k
    ev.sort(key=lambda e: e[:3])
    marks = [(0, 0., 500000)]
    for e in ev:
        if e[3] == 0xFF and e[4] == 0x51 and len(e[5]) == 3:
            t0, s0, u0 = marks[-1]
            marks.append((e[0], s0 + (e[0] - t0) * u0 / 1e6 / div, int.from_bytes(e[5], "big")))

    def sec(t):
        if div & 0x8000:
            return t / ((256 - (div >> 8)) * (div & 255))
        t0, s0, u0 = marks[bisect.bisect_right(marks, (t, float("inf"))) - 1]
        return s0 + (t - t0) * u0 / 1e6 / div

    state = [dict(prog=0, vol=100, pan=64, expr=127, mod=0, rev=40) for _ in range(16)]
    on, notes, mods, loop, end = {}, [], [[] for _ in range(16)], None, 0
    for e in ev:
        t, st = e[0], e[3]
        end = max(end, t)
        if st == 0xFF:
            if e[4] in (1, 6) and loop is None and e[5].strip().lower().replace(b"_", b"").replace(b" ", b"") in (b"loop", b"loopstart"):
                loop = t
            continue
        c, kind = st & 15, st & 0xF0
        if kind == 0x90 and e[5]:
            on.setdefault((c, e[4]), []).append((t, e[5], dict(state[c])))
        elif kind in (0x80, 0x90):
            if on.get((c, e[4])):
                notes.append((c, e[4]) + on[(c, e[4])].pop(0) + (t,))
        elif kind == 0xB0:
            cc = {7: "vol", 10: "pan", 11: "expr", 1: "mod", 91: "rev"}.get(e[4])
            if cc:
                state[c][cc] = e[5]
            if e[4] == 1:
                mods[c].append((t, e[5]))
            if e[4] == 121:
                state[c].update(expr=127, mod=0)
        elif kind == 0xC0:
            state[c]["prog"] = e[4]
    notes += [k + v + (end,) for k, vs in on.items() for v in vs]
    out = []
    for c, key, t0, vel, s, t1 in notes:
        ms = mods[c]
        mod = max([s["mod"]] + [v for t, v in ms[bisect.bisect_right(ms, (t0, 999)):bisect.bisect_left(ms, (t1, -1))]])
        out.append(dict(t0=sec(t0), t1=sec(max(t1, t0 + 1)), ch=c, key=key, vel=vel, prog=s["prog"], gain=(s["vol"] / 127) ** 2 * (s["expr"] / 127) ** 2,
                        pan=max(-1, (s["pan"] - 64) / 63), mod=mod, rev=s["rev"] / 127, id=(t0 * 2654435761 + key * 97 + c * 7) & 0xFFFFFFF))
    return out, sec(loop if loop is not None and loop < end else 0), sec(end), marks[1][2] / 1e6 if len(marks) > 1 and marks[1][0] == 0 else .5


def voice(ch, prog):
    """General MIDI channel and program -> who in the band plays it."""
    if ch == 9:
        return "drums"
    for top, name in ((5, "piano"), (6, "harpsichord"), (7, "piano"), (15, "box"), (23, "organ"), (28, "clean"), (29, "lead"), (31, "guitar"),
                      (39, "bass"), (44, "strings"), (46, "clean"), (63, "strings"), (79, "organ"), (87, "lead"), (95, "strings")):
        if prog <= top:
            return name
    return "clean"


# ---- the band ----

def play(notes, loop, end, beat, R, stems=False):
    """-> (stereo mix before levelling, {channel: its track} if stems). The loop's first HEAD seconds come again after the end."""
    L, E, H = round(loop * R), round(end * R), round(HEAD * R)
    for x in notes:
        x["shift"] = 0
    notes = notes + [dict(x, shift=E - L) for x in notes if loop <= x["t0"] < loop + HEAD]
    n = E + H
    N = n + R
    for x in notes:
        x["i0"], x["i1"] = round(x["t0"] * R) + x["shift"], max(round(x["t1"] * R) + x["shift"], round(x["t0"] * R) + x["shift"] + 1)
    by = {}
    for x in sorted(notes, key=lambda x: x["i0"]):
        by.setdefault((x["ch"], x["key"]), []).append(x)
    for xs in by.values():
        for a, b in zip(xs, xs[1:] + [None]):
            a["stop"] = b["i0"] if b else 10 ** 12
    groups = {}
    for x in notes:
        groups.setdefault((x["ch"], voice(x["ch"], x["prog"])), []).append(x)
    mix, send, tracks = np.zeros((N, 2)), np.zeros((N, 2)), {}
    for (ch, v), ns in sorted(groups.items()):
        ns.sort(key=lambda x: (x["i0"], x["key"]))
        y = VOICES[v](ns, R, N, beat) * GAIN[v] * ns[0]["gain"]
        if stems:
            tracks[ch] = tracks.get(ch, 0) + y[:n]
        mix += y
        send += y * ns[0]["rev"]
    mix += room(send, R)
    return mix[:n], tracks


def sos(R, *bands):
    """Biquads from the audio EQ cookbook: ("lp"|"hp", f, q) or ("peak"|"low"|"high", f, q, dB)."""
    out = []
    for kind, f, q, *db in bands:
        w = 2 * np.pi * min(f, .49 * R) / R
        c, s, A = np.cos(w), np.sin(w), 10 ** ((db[0] if db else 0) / 40)
        a = s / (2 * q)
        if kind == "lp":
            b, d = [(1 - c) / 2, 1 - c, (1 - c) / 2], [1 + a, -2 * c, 1 - a]
        elif kind == "hp":
            b, d = [(1 + c) / 2, -1 - c, (1 + c) / 2], [1 + a, -2 * c, 1 - a]
        elif kind == "peak":
            b, d = [1 + a * A, -2 * c, 1 - a * A], [1 + a / A, -2 * c, 1 - a / A]
        else:
            k, r = 2 * np.sqrt(A) * a, 1 if kind == "low" else -1
            b = [A * (A + 1 - r * (A - 1) * c + k), 2 * r * A * (A - 1 - r * (A + 1) * c), A * (A + 1 - r * (A - 1) * c - k)]
            d = [A + 1 + r * (A - 1) * c + k, -2 * r * (A - 1 + r * (A + 1) * c), A + 1 + r * (A - 1) * c - k]
        out.append(np.r_[b, d] / d[0])
    return np.array(out)


def filt(x, R, *bands):
    return signal.sosfilt(sos(R, *bands), x, axis=0)


def band(x, R, lo, hi):
    return signal.sosfilt(signal.butter(2, [lo, min(hi, .45 * R)], "band", fs=R, output="sos"), x)


def place(buf, i, a):
    if i < len(buf) and i + len(a) > 0:
        a = a[max(0, -i):len(buf) - i]
        i = max(i, 0)
        buf[i:i + len(a)] += a


def pan2(y, p):
    """Mono -> stereo, constant power, full level in the middle."""
    p = (np.clip(p, -1, 1) + 1) * np.pi / 4
    return np.stack([y * np.cos(p), y * np.sin(p)], -1) * np.sqrt(2)


def hz(key, cents=0.):
    return 440 * 2 ** ((key - 69) / 12 + cents / 1200)


def vel(x, k=1.8):
    return (x["vel"] / 127) ** k


def rng(*seed):
    return np.random.default_rng([int(s) & 0xFFFFFFFF for s in seed])


def fade(a, R, tail=.004):
    k = min(len(a), max(1, int(tail * R)))
    a[-k:] *= np.linspace(1, 0, k)
    return a


def string(f0, n, R, exc, t60, t60hf):
    """A plucked string: the pluck goes round a delay line one period long, through a one-pole low-pass (so that it
    dies away in t60 seconds at its own pitch and in t60hf at 5 kHz) and an all-pass that tunes it exactly."""
    w, wh = 2 * np.pi * f0 / R, 2 * np.pi * min(max(5000, 2.5 * f0), .45 * R) / R
    r2 = 10 ** (-6 / f0 * (1 / t60hf - 1 / t60))
    A, B = 1 - r2, np.cos(w) - r2 * np.cos(wh)
    p = (B - np.sqrt(max(B * B - A * A, 0))) / A if r2 < 1 else 0.
    H = (1 - p) / (1 - p * np.exp(-1j * w))
    P = R / f0 + np.angle(H) / w
    M = max(2, int(P - .5))
    d = P - M
    a = np.sin(w * (1 - d) / 2) / np.sin(w * (1 + d) / 2)
    b, den = min(.99999, 10 ** (-3 / (t60 * f0)) / abs(H)) * (1 - p) * np.array([a, 1.]), np.convolve([1, -p], [1, a])
    y, zi = np.zeros(M + n), np.zeros(2)
    y[M:M + min(n, len(exc))] = exc[:n]
    for i in range(M, M + n, M):
        j = min(i + M, M + n)
        v, zi = signal.lfilter(b, den, y[i - M:j - M], zi=zi)
        y[i:j] += v
    return y[M:]


def pick(R, f0, g, beta=.13, dark=.3, scrape=.3):
    """One period of a pluck: the string pulled into a triangle at the pick, with a little scrape; no step at either end."""
    m = max(4, int(R / f0))
    x = np.arange(m) / m
    e = np.where(x < beta, x / beta, (1 - x) / (1 - beta)) + scrape * g.standard_normal(m)
    e = signal.lfilter([1 - dark], [1, -dark], e - e.mean())
    e *= np.sin(np.pi * np.minimum(1, np.minimum(x, 1 - x) / .08) / 2) ** 2
    return (e - e.mean()) / np.abs(e).max()


def soft(a, R):
    """A millisecond's fade-in, so that no note starts with a step."""
    k = min(len(a), int(.001 * R))
    a[:k] *= np.linspace(0, 1, k)
    return a


def ring(f, tau, n, R, amp=1.):
    """A decaying sine, as a two-pole resonator's answer to one click."""
    r, w = np.exp(-1 / (tau * R)), 2 * np.pi * f / R
    x = np.zeros(n)
    x[0] = 1
    return signal.lfilter([0, amp * r * np.sin(w)], [1, -2 * r * np.cos(w), r * r], x)


def table(harm, f, R, size=2048):
    """One period of a tone from its harmonics, those above the top of hearing at this rate left out."""
    k = np.arange(1, len(harm) + 1)
    a = np.asarray(harm, float) * (k * f < .45 * R)
    k, a = k[a != 0], a[a != 0]
    tab = (a[:, None] * np.sin(2 * np.pi * k[:, None] * np.arange(size) / size)).sum(0)  # no BLAS: it would wake every core
    return np.r_[tab, tab[0]]


def osc(tab, f, n, R, cents=0.):
    ph = np.cumsum(np.broadcast_to(f / R * 2 ** (np.asarray(cents) / 1200), (n,))) % 1 * (len(tab) - 1)
    i = ph.astype(int)
    return tab[i] + (ph - i) * (tab[i + 1] - tab[i])


RIG = {False: dict(pre=(("hp", 120, .7), ("peak", 750, .8, 6), ("lp", 4800, .7)), drive=(30, .15, 1.8),
                   post=(("hp", 75, .7), ("hp", 85, .7), ("peak", 115, 1.1, 5), ("peak", 450, 1, -3), ("peak", 1900, .7, -6), ("peak", 3600, 1.4, 4),
                         ("lp", 5000, .54), ("lp", 5000, 1.31), ("lp", 7500, .7))),
       True: dict(pre=(("hp", 220, .7), ("peak", 900, .7, 8), ("lp", 3200, .7)), drive=(14, .1, 1.4),
                  post=(("hp", 120, .7), ("peak", 600, .9, 2), ("peak", 2000, .7, -7), ("lp", 3800, .54), ("lp", 3800, 1.31)))}


def amp(x, R, up, lead):
    """Tube-ish preamp in two stages, at a higher rate so that the distortion does not fold back, then the cabinet."""
    G, r = R * up, RIG[lead]
    k, bias, k2 = r["drive"]
    x = np.tanh(k * signal.sosfilt(sos(G, *r["pre"]), x) + bias) - np.tanh(bias)
    x = np.tanh(k2 * signal.sosfilt(sos(G, ("hp", 25, .7), ("lp", 6500, .7)), x))
    return signal.sosfilt(sos(R, *r["post"]), signal.resample_poly(x, 1, up) if up > 1 else x)


def guitar(ns, R, N, beat, lead=False):
    """Plucked strings through distortion and a 4x12 cabinet, played twice, once each side; short notes palm-muted."""
    up = 2 if R < 40000 else 1
    G, out = R * up, np.zeros((N, 2))
    strum, g0 = [], -10 ** 9
    for x in ns:
        r = strum[-1][0] + 1 if x["i0"] - g0 < .006 * R and strum else 0
        g0 = x["i0"] if r == 0 else g0
        strum.append((r, r * .0035))
        x["pm"] = not lead and x["t1"] - x["t0"] < PM_SHORT
    if lead:
        for a, b in zip(ns, ns[1:] + [None]):
            nxt = b["i0"] if b else 10 ** 12
            if nxt - a["i1"] < .08 * R:
                a["i1"] = nxt
            a["stop"] = min(a["stop"], nxt + int(.012 * R))
    sides = (0,) if lead else (0, 1)
    need = {}
    for x in ns:
        ln = .32 if x["pm"] else min(4., (x["i1"] - x["i0"]) / R * 1.06 + .12)
        for side in sides:
            k = (x["key"], x["pm"], 2 * (x["id"] % 2) + side)
            need[k] = max(need.get(k, 0), ln)
    pool = {}
    for (key, pm, rr), ln in need.items():
        f0 = hz(key, ((-2, 2, -1, 1) if lead else (-3, 2.5, -1.5, 3.5))[rr])
        g = rng(key, rr, pm, lead)
        if pm:
            pool[key, pm, rr] = string(f0, int(ln * G), G, pick(G, f0, g, .13, .55, .2), .2, .03)
        else:
            pool[key, pm, rr] = string(f0, int(ln * G), G, pick(G, f0, g, .17 if lead else .13, .2, .3), (6. if lead else 3.2) * (110 / f0) ** .35, 1. if lead else .5)
    lo = max(0, min(x["i0"] for x in ns) - R // 2) * up
    hi = min(N, max(min(x["i1"] + R // 2, x["stop"]) for x in ns) + R) * up
    for side in sides:
        di, act = np.zeros(hi - lo), np.zeros((hi - lo) // up + 1)
        for x, (_, st) in zip(ns, strum):
            g = rng(x["id"], side, 7)
            jit = st + float(np.clip(g.normal(0, .002 if lead else .004), -.01, .01))
            s = pool[x["key"], x["pm"], 2 * (x["id"] % 2) + side]
            i0 = (x["i0"] + round(jit * R)) * up - lo
            held = (x["i1"] - x["i0"]) * up
            m = min(len(s), (x["stop"] - x["i0"]) * up) if x["pm"] else min(len(s), held + int(.06 * G), (x["stop"] - x["i0"]) * up)
            if m <= 0:
                continue
            if lead:
                t = np.arange(m) / G
                c = 45 * x["mod"] / 127 * np.sin(2 * np.pi * g.uniform(5.3, 5.9) * t + g.uniform(0, 6.3)) * np.clip((t - .15) / .3, 0, 1)
                c -= 35 * np.exp(-t / .03) * (held > .2 * G)
                seg = np.interp(np.cumsum(2 ** (c / 1200)) - 1, np.arange(len(s)), s, right=0)
            else:
                seg = s[:m].copy()
            if lead:
                seg[:int(.004 * G)] *= np.linspace(0, 1, int(.004 * G))[:m]
            soft(seg, G)
            if not x["pm"] and held < m:
                seg[held:] *= np.exp(-np.arange(m - held) / (.012 * G))
            place(di, i0, fade(seg, G, .012 if lead else .003) * vel(x, 1.5))
            act[max(0, i0 // up):max(0, (i0 + m) // up + int((.08 if lead else .02) * R))] = 1
        y = amp(di, R, up, lead)
        w = int(.004 * R)
        y *= ndimage.uniform_filter1d(ndimage.uniform_filter1d(act, w), w)[:len(y)]
        tr = np.zeros(N)
        tr[lo // up:lo // up + len(y)] = y[:N - lo // up]
        out += pan2(tr, ns[0]["pan"] + (0 if lead else -.92 if side == 0 else .92))
    if lead:
        m = filt(out.mean(1), R, ("hp", 300, .7), ("lp", 3000, .7))
        d = int(.75 * beat * R)
        for k, gk in enumerate((.3, .2, .13, .08), 1):
            for side, late in ((0, 0), (1, int(.017 * R))):
                out[k * d + late:, side] += .7 * gk * m[:len(m) - k * d - late]
    return out * .18


def lead(ns, R, N, beat):
    return guitar(ns, R, N, beat, True)


def bass(ns, R, N, beat):
    """A picked bass, a little driven."""
    need = {}
    for x in ns:
        k = (x["key"], x["id"] % 2)
        need[k] = max(need.get(k, 0), min(4., (x["i1"] - x["i0"]) / R + .1))
    pool = {}
    for (key, rr), ln in need.items():
        f0 = hz(key, (-1, 1)[rr])
        pool[key, rr] = string(f0, int(ln * R), R, pick(R, f0, rng(key, rr, 3), .1, .15, .2), 2.4 * (41 / f0) ** .3, .25)
    y = np.zeros(N)
    for x in ns:
        s = pool[x["key"], x["id"] % 2]
        held = x["i1"] - x["i0"]
        m = min(len(s), held + int(.05 * R), x["stop"] - x["i0"])
        if m > 0:
            seg = soft(s[:m].copy(), R)
            if held < m:
                seg[held:] *= np.exp(-np.arange(m - held) / (.015 * R))
            place(y, x["i0"] + round(float(np.clip(rng(x["id"], 9).normal(0, .002), -.005, .005)) * R), fade(seg, R) * vel(x, 1.5))
    y = np.tanh(2.2 * filt(y, R, ("hp", 35, .7), ("peak", 90, 1, 2)))
    return pan2(filt(y, R, ("low", 100, .7, 3), ("peak", 750, 1.2, 3), ("peak", 2000, .8, -4), ("lp", 2600, .7)), ns[0]["pan"]) * .5


KIT = {35: ("kick", 0, 1.4), 36: ("kick", 0, 1.4), 38: ("snare", .02, .85), 40: ("snare", .02, .85), 42: ("hat", -.3, .22), 44: ("pedal", -.3, .2),
       46: ("open", -.3, .22), 41: ("tom5", .45, .75), 43: ("tom4", .3, .75), 45: ("tom3", .15, .75), 47: ("tom2", -.05, .75), 48: ("tom1", -.22, .75),
       50: ("tom0", -.38, .75), 49: ("crash", -.55, .45), 57: ("crash2", .55, .45), 51: ("ride", .3, .25), 59: ("ride", .3, .25),
       53: ("bell", .3, .3), 52: ("china", .45, .35), 55: ("splash", -.3, .35)}


def piece(kind, hard, rr, R):
    """One hit of one drum or cymbal."""
    g = rng(sum(map(ord, kind)), hard, rr, 11)
    t = lambda d: np.arange(int(d * R)) / R
    nz = lambda n: g.standard_normal(n)
    if kind == "kick":
        tt = t(.42)
        f = 47 + 85 * np.exp(-tt / .03) + 150 * np.exp(-tt / .004)
        y = np.sin(2 * np.pi * np.cumsum(f) / R) * (np.exp(-tt / .13) + .15 * np.exp(-tt / .3)) + .3 * np.sin(2 * np.pi * 300 * tt) * np.exp(-tt / .012)
        y += (.5 if hard else .25) * band(nz(len(tt)), R, 2500, 7500) * np.exp(-tt / .003)
    elif kind == "snare":
        tt = t(.55)
        f1, f2 = 185 * (1 + .2 * np.exp(-tt / .01)), 330 * (1 + .12 * np.exp(-tt / .008))
        y = (.9 if hard else .6) * (np.sin(2 * np.pi * np.cumsum(f1) / R) * np.exp(-tt / .055) + .5 * np.sin(2 * np.pi * np.cumsum(f2) / R) * np.exp(-tt / .035))
        y += (1.1 if hard else .7) * band(nz(len(tt)), R, 1500, 9500 if hard else 6000) * np.exp(-tt / (.15 if hard else .1))
        y += (.6 if hard else .15) * filt(nz(len(tt)), R, ("hp", 3000, .7)) * np.exp(-tt / .003)
    elif kind in ("hat", "pedal", "open"):
        d = {"hat": .035, "pedal": .018, "open": .3}[kind]
        tt = t(min(1.4, d * 6 + .03))
        metal = sum(np.sin(2 * np.pi * f * tt + g.uniform(0, 6.3)) for f in g.uniform(3500, .44 * R, 20)) / 4
        y = filt(metal + 1.2 * nz(len(tt)), R, ("hp", 6000, .7), ("hp", 6000, .7)) * np.exp(-tt / d)
        if kind == "pedal":
            y += .25 * band(nz(len(tt)), R, 400, 1200) * np.exp(-tt / .01)
    elif kind.startswith("tom"):
        f0 = (210, 175, 148, 122, 100, 82)[int(kind[3])]
        tt = t(.9)
        f = f0 * (1 + .5 * np.exp(-tt / .03))
        y = np.sin(2 * np.pi * np.cumsum(f) / R) * np.exp(-tt / (.3 * (100 / f0) ** .4)) + .25 * np.sin(2 * np.pi * np.cumsum(1.58 * f) / R) * np.exp(-tt / .07)
        y += (.4 if hard else .2) * filt(nz(len(tt)), R, ("lp", 5000, .7)) * np.exp(-tt / .004)
    else:
        dur, tau, wash, mid, lo, hi, parts = {"crash": (3.5, 1.1, .6, .35, 500, 9000, 30), "crash2": (3.5, 1.2, .6, .3, 450, 9500, 30),
                                              "splash": (1.2, .35, .6, .3, 700, 9000, 20), "china": (2.2, .55, .6, .7, 800, 5000, 30),
                                              "ride": (3., 1.6, .3, .12, 600, 6000, 14), "bell": (2.5, .9, .1, .1, 700, 2600, 8)}[kind]
        tt = t(dur)
        n = len(tt)
        y = wash * band(nz(n), R, 4000, 11000) * np.exp(-tt / tau) + mid * band(nz(n), R, 1500, 4000) * np.exp(-tt / (tau * .5))
        y += .2 * band(nz(n), R, 400, 1500) * np.exp(-tt / (tau * .25))
        for f in g.uniform(lo, hi, parts):
            y += ring(f, tau * g.uniform(.3, 1.) * (.4 if kind in ("ride", "bell") else 1), n, R, (.25 if kind in ("ride", "bell") else .05) * g.uniform(.4, 1))
        y = y * (1 - np.exp(-tt / .002)) + .6 * filt(nz(n), R, ("hp", 5000, .7)) * np.exp(-tt / .004)
    y = y * np.minimum(1, tt / .0005)
    return fade(y / np.abs(y).max(), R, .02)


def drums(ns, R, N, beat):
    """A kit in a small room: every hit a little different."""
    out, pool = np.zeros((N, 2)), {}
    hats = sorted(x["i0"] for x in ns if x["key"] in (42, 44))
    for x in ns:
        if x["key"] not in KIT:
            continue
        kind, p, gk = KIT[x["key"]]
        hard, rr = x["vel"] >= 80, x["id"] % (4 if kind in ("kick", "snare", "hat") else 2)
        if (kind, hard, rr) not in pool:
            pool[kind, hard, rr] = piece(kind, hard, rr, R)
        s = pool[kind, hard, rr]
        if kind == "open":
            j = bisect.bisect_right(hats, x["i0"])
            if j < len(hats):
                s = fade(s[:max(1, hats[j] - x["i0"])].copy(), R, .015)
        place(out, x["i0"], pan2(s * gk * vel(x, 1.4), p))
    er = np.zeros((int(.045 * R), 2))
    for d, gl, gr in ((.009, .35, .22), (.014, .2, .3), (.021, .22, .14), (.029, .12, .17), (.037, .1, .08)):
        er[int(d * R)] = gl, gr
    out = out + np.stack([signal.oaconvolve(out[:, 0] + .4 * out[:, 1], er[:, 0])[:N], signal.oaconvolve(out[:, 1] + .4 * out[:, 0], er[:, 1])[:N]], 1)
    return filt(out, R, ("hp", 30, .7), ("peak", 2200, .8, -2), ("high", 7000, .7, -3)) * .5


def harpsichord(ns, R, N, beat):
    """Two choirs of strings, plucked by quills near the end: bright, and damped when the key comes up."""
    need = {}
    for x in ns:
        need[x["key"]] = max(need.get(x["key"], 0), min(5., (x["i1"] - x["i0"]) / R + .25))
    pool = {}
    for key, ln in need.items():
        n = int(ln * R)
        s = string(hz(key), n, R, pick(R, hz(key), rng(key, 6), .07, .05, .15), np.interp(key, [40, 64, 88], [6, 3.5, 1.4]), .6)
        pool[key] = s + .8 * np.interp(np.arange(n) * 2 ** (2.5 / 1200), np.arange(n), s, right=0)  # the second choir, a hair sharp
    out = np.zeros((N, 2))
    for x in ns:
        s, held = pool[x["key"]], x["i1"] - x["i0"]
        m = min(len(s), held + int(.2 * R), x["stop"] - x["i0"])
        if m <= 0:
            continue
        seg = soft(s[:m].copy(), R)
        g = rng(x["id"], 5)
        k = min(int(.004 * R), m)
        seg[:k] += .12 * filt(g.standard_normal(k), R, ("hp", 2500, .7)) * np.exp(-np.arange(k) / (.001 * R))
        if held < m:
            seg[held:] *= np.exp(-np.arange(m - held) / (.035 * R))
            k = min(int(.03 * R), m - held)
            seg[held:held + k] += .04 * filt(g.standard_normal(k), R, ("lp", 900, .7)) * np.exp(-np.arange(k) / (.008 * R))
        place(out, x["i0"], pan2(fade(seg, R) * vel(x), x["pan"] + (x["key"] - 64) / 120))
    return filt(out, R, ("hp", 90, .7), ("peak", 250, .8, 2), ("peak", 2200, .8, -3), ("high", 6000, .7, 2)) * .35


RANKS = ((1, (1, .03, .22, .02, .08, .01, .03), 1.), (2, (1, .4, .22, .12, .08, .05, .03, .02), .5), (4, (1, .3, .1, .05), .28))


def organ(ns, R, N, beat):
    """A small chamber organ: stopped diapason 8', principal 4', fifteenth 2', each pipe speaking with a little chiff."""
    out, tabs = np.zeros((N, 2)), {}
    for x in ns:
        held = x["i1"] - x["i0"]
        m = min(held + int(.12 * R), x["stop"] - x["i0"])
        if m <= 0:
            continue
        t, g, f0 = np.arange(m) / R, rng(x["id"], 4), hz(x["key"])
        y = np.zeros(m)
        for mult, harm, a in RANKS:
            k = (x["key"], mult)
            if k not in tabs:
                tabs[k] = table(harm, f0 * mult, R)
            wob = .8 * np.sin(2 * np.pi * .3 * t + g.uniform(0, 6.3)) + .5 * np.sin(2 * np.pi * .71 * t + g.uniform(0, 6.3)) + g.uniform(-1.5, 1.5)
            y += a * osc(tabs[k], f0 * mult, m, R, wob)
        y *= 1 - np.exp(-t / np.interp(f0, [60, 1000], [.035, .012]))
        y += .12 * band(g.standard_normal(m), R, 1.6 * f0, 2.6 * f0) * np.exp(-t / .03)
        if held < m:
            y[held:] *= np.exp(-np.arange(m - held) / (.06 * R))
        place(out, x["i0"], pan2(fade(y, R) * vel(x, 1.2), x["pan"] + (.25 if x["key"] % 2 else -.25)))
    return filt(out, R, ("hp", 50, .7), ("peak", 2200, .7, -3), ("lp", 9000, .7)) * .3


def strings(ns, R, N, beat):
    """Bowed strings, two players to a part, each with a vibrato of their own."""
    out, tabs = np.zeros((N, 2)), {}
    for x in ns:
        held = x["i1"] - x["i0"]
        m = min(held + int(.25 * R), x["stop"] - x["i0"])
        if m <= 0:
            continue
        f0, g, t = hz(x["key"]), rng(x["id"], 3), np.arange(m) / R
        if x["key"] not in tabs:
            k = np.arange(1, 80)
            tabs[x["key"]] = table(1 / k / (1 + (k * f0 / 3000) ** 2), f0, R)
        y = np.zeros(m)
        for dc, rate, delay in ((-5, 5.3, 0), (6, 5.9, .012)):
            c = dc + 13 * np.sin(2 * np.pi * rate * t + g.uniform(0, 6.3)) * np.minimum(1, t / .4) + 3 * np.sin(2 * np.pi * .4 * t + g.uniform(0, 6.3))
            v = osc(tabs[x["key"]], f0, m, R, c) * (1 - np.exp(-np.maximum(0, t - delay) / .09))
            y += v
        y += .02 * filt(g.standard_normal(m), R, ("hp", 2000, .7)) * (1 - np.exp(-t / .09))
        if held < m:
            y[held:] *= np.exp(-np.arange(m - held) / (.15 * R))
        place(out, x["i0"], pan2(fade(y, R) * vel(x, 1.2), x["pan"] + np.interp(x["key"], [40, 84], [.35, -.35])))
    return filt(out, R, ("hp", 60, .7), ("peak", 280, .8, 3), ("peak", 2300, .8, -4), ("lp", 8500, .7)) * .25


def box(ns, R, N, beat):
    """A music box: little steel teeth, plucked by pins, ringing with their own out-of-tune overtones."""
    out = np.zeros((N, 2))
    for x in ns:
        m = min(int(3 * R), x["stop"] - x["i0"])
        if m <= 0:
            continue
        f, g, t, v = hz(x["key"]), rng(x["id"], 2), np.arange(m) / R, vel(x, 1)
        tau = np.interp(f, [250, 2500], [1.7, .45])
        y = np.sin(2 * np.pi * f * t) * np.exp(-t / tau) + .3 * np.sin(2 * np.pi * f * 1.0011 * t + g.uniform(0, 6.3)) * np.exp(-t / (.8 * tau))
        for ratio, a, d in ((5.95, .4, .13), (13.7, .15, .05)):
            if f * ratio < .45 * R:
                y += a * v * np.sin(2 * np.pi * f * ratio * g.uniform(.99, 1.01) * t) * np.exp(-t / (d * tau))
        y *= np.minimum(1, t / .001)
        k = min(m, int(.004 * R))
        y[:k] += .25 * filt(g.standard_normal(k), R, ("hp", 3000, .7)) * np.exp(-np.arange(k) / (.0012 * R))
        place(out, x["i0"], pan2(fade(y, R, .03) * v, x["pan"] + (x["key"] - 76) / 100))
    return filt(out, R, ("hp", 280, .7), ("peak", 700, .8, 2)) * .3


def piano(ns, R, N, beat):
    """An upright in a parlour: stretched overtones, two strings a note, not tuned since the last century."""
    need = {}
    for x in ns:
        k = (x["key"], 2 if x["vel"] >= 90 else 1 if x["vel"] >= 60 else 0)
        need[k] = max(need.get(k, 0), min(3.5, (x["i1"] - x["i0"]) / R + .4))
    pool = {}
    for (key, layer), ln in need.items():
        f0, n, v = hz(key), int(ln * R), (.45, .7, 1.)[layer]
        b, y = .0004 * 2 ** ((key - 60) / 18), np.zeros(n)
        for k in range(1, int(min(28, .45 * R / f0)) + 1):
            fk = k * f0 * np.sqrt(1 + b * k * k)
            if fk > .45 * R:
                break
            ak = k ** -.85 * abs(np.sin(np.pi * k * .12)) * np.exp(-(k - 1) * f0 / (900 + 3500 * v * v))
            tau = 1.1 * (262 / f0) ** .55 / (1 + fk / 3000)
            y += ring(fk * 2 ** (-1.6 / 1200), tau, n, R, .55 * ak) + ring(fk * 2 ** (1.6 / 1200), 3 * tau, n, R, .45 * ak)
        t = np.arange(n) / R
        y += .15 * v * filt(rng(key, layer).standard_normal(n), R, ("lp", 1500, .7)) * np.exp(-t / .005)
        y *= np.sin(np.pi / 2 * np.minimum(1, t / .0015)) ** 2
        pool[key, layer] = y / max(1e-9, np.abs(y).max())
    out = np.zeros((N, 2))
    for x in ns:
        s = pool[x["key"], 2 if x["vel"] >= 90 else 1 if x["vel"] >= 60 else 0]
        held = x["i1"] - x["i0"]
        m = min(len(s), held + int(.3 * R), x["stop"] - x["i0"])
        if m > 0:
            seg = s[:m].copy()
            if held < m:
                seg[held:] *= np.exp(-np.arange(m - held) / ((.07 + .1 * (x["key"] < 48)) * R))
            place(out, x["i0"], pan2(fade(seg, R) * vel(x), x["pan"] + (x["key"] - 60) / 150))
    return filt(out, R, ("hp", 45, .7), ("peak", 2500, .8, -2.5), ("high", 7000, .7, -2)) * .5


def clean(ns, R, N, beat):
    """Anything else: a plucked string."""
    out = np.zeros((N, 2))
    for x in ns:
        held = x["i1"] - x["i0"]
        m = min(held + int(.15 * R), x["stop"] - x["i0"], int(4 * R))
        if m > 0:
            f0 = hz(x["key"])
            y = soft(string(f0, m, R, pick(R, f0, rng(x["id"], 1), .2, .3, .2), 2.5 * (110 / f0) ** .3, .3), R)
            if held < m:
                y[held:] *= np.exp(-np.arange(m - held) / (.03 * R))
            place(out, x["i0"], pan2(fade(y, R) * vel(x), x["pan"]))
    return out * .4


VOICES = dict(guitar=guitar, lead=lead, bass=bass, drums=drums, harpsichord=harpsichord, organ=organ, strings=strings, box=box, piano=piano, clean=clean)


# ---- the room and the record ----

def room(send, R, t60=.55):
    """A small room: early reflections, then a tail that darkens as it dies. Most of it is the same on both sides and
    only a part differs, so that a held tone, which adds to its own echo, does not lean to one side."""
    n = int(R * t60 * 1.3)
    t = np.arange(n) / R
    ir = rng(1892).standard_normal((n, 2))
    low = filt(ir, R, ("lp", 2500, .7))
    ir = low * np.exp(-6.9 * t / t60)[:, None] + (ir - low) * np.exp(-6.9 * t / (.45 * t60))[:, None]
    ir[:int(.007 * R)] = 0
    for d, a in ((.011, .5), (.017, -.38), (.023, .3), (.031, -.24), (.041, .18)):
        ir[int(d * R), 0] += a
        ir[int(d * 1.13 * R), 1] += a
    ir = np.stack([ir[:, 0] + .4 * ir[:, 1], ir[:, 0] - .4 * ir[:, 1]], 1)
    ir /= np.sqrt((ir ** 2).sum(0))
    return np.stack([signal.oaconvolve(send[:, 0] + .3 * send[:, 1], ir[:, 0])[:len(send)],
                     signal.oaconvolve(send[:, 1] + .3 * send[:, 0], ir[:, 1])[:len(send)]], 1)


def lufs(x, R):
    """Integrated loudness, ITU-R BS.1770 (K-weighting from its analogue prototype, so at any rate; gated)."""
    K = np.tan(np.pi * 1681.974450955533 / R)
    Vh, Q = 10 ** (3.999843853973347 / 20), .7071752369554196
    Vb, a0 = Vh ** .4996667741545416, 1 + K / Q + K * K
    y = signal.lfilter([(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0], [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0], x, axis=0)
    K, Q = np.tan(np.pi * 38.13547087602444 / R), .5003270373238773
    a0 = 1 + K / Q + K * K
    y = signal.lfilter([1, -2, 1], [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0], y, axis=0)
    hop = int(.1 * R)
    p = np.r_[0, np.cumsum((y ** 2).sum(1))]
    z = (p[4 * hop::hop] - p[:len(p) - 4 * hop:hop]) / (4 * hop)
    z = z[z > 10 ** ((-70 + .691) / 10)]
    if not len(z):
        return -99.
    z = z[z > z.mean() / 10]
    return -.691 + 10 * np.log10(z.mean())


def peak(x, R):
    """True peak in dB, four times oversampled."""
    return 20 * np.log10(np.abs(signal.resample_poly(x, 4, 1, axis=0)).max() + 1e-12)


def limit(x, R, ceil):
    """Brick-wall limiter, 4 ms each way: the gain is already down when a peak arrives."""
    w = int(.004 * R)
    g = np.minimum(1, ceil / np.maximum(np.abs(x).max(1), 1e-9))
    return x * ndimage.uniform_filter1d(ndimage.minimum_filter1d(g, 2 * w + 1), 2 * w + 1)[:, None]


def master(x, R):
    """Room for voices between 1 and 3 kHz, no rumble, -16 LUFS, peaks under -1 dB."""
    x = filt(x, R, ("hp", 28, .7), ("peak", 1900, .55, -2.5), ("high", 8000, .7, -3))
    ceil = 10 ** (CEIL / 20)
    for _ in range(4):
        x = limit(x * 10 ** ((LUFS - lufs(x, R)) / 20), R, ceil)
        loud, top = lufs(x, R), peak(x, R)
        if abs(loud - LUFS) < .15 and top < -1:
            break
        if top >= -1:
            ceil *= 10 ** ((-1.1 - top) / 20)
    return np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)


def write_wav(path, a, rate, loop):
    """16-bit stereo, with a 'smpl' chunk that tells players where the loop starts."""
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(a.astype("<i2").tobytes())
    smpl = struct.pack("<9I", 0, 0, round(1e9 / rate), 60, 0, 0, 0, 1, 0) + struct.pack("<6I", 0, 0, loop, len(a) - 1, 0, 0)
    with open(path, "r+b") as f:
        f.seek(0, 2)
        f.write(b"smpl" + struct.pack("<I", len(smpl)) + smpl)
        size = f.tell()
        f.seek(4)
        f.write(struct.pack("<I", size - 8))


if __name__ == "__main__":
    import time
    t = time.time()
    a, loop = render(open(sys.argv[1], "rb").read())
    write_wav(sys.argv[2], a, 24000, loop)
    print(f"{sys.argv[2]}: {len(a) / 24000:.2f} s, loops from {loop / 24000:.3f} s, {time.time() - t:.1f} s to make")
