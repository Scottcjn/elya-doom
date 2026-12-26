"""Elya, with Doom inside. One model file: her language layers, a trained reflex net, and Doom itself.

  elya-doom                 open the window and ask her to run Doom; she plays, you call out ideas
  elya-doom --elya          skip the asking: she starts playing right away
  elya-doom --play          you play
  add --fast to wake her sooner: her language layers are then read from the chat model that Doom was added to (the very same bytes;
  ELYA_GGUF says where it is), if that is on a faster drive

While she plays, call out ideas: hold F8 and talk, or type and press Enter.
"grab that shotgun", "punch Boris", "don't shoot anybody", "shoot the toaster", "run!"
F12 swaps who has the controls.   You: arrows/WASD, mouse or Ctrl to fire, Space/E to open, 1-7 guns, T to talk.
F11 switches her thinking off and on, to see what the reflexes do alone.
Others on this computer (a guest on a call, another AI) can give her orders too: src/link/DOOR.txt
"""
import argparse
import collections
import json
import os
import queue
import random
import re
import signal
import struct
import sys
import threading
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame

from doomnet import K, ROOT, Doom
from door import PORT, Door
from ears import Ears
from gauge import Gauge
from lm import LM, progress
from manners import POLITICAL, aside, call_right, dashboard, fit, instead, proper, refuses
from onair import OnAir
from prompts import PLAY, PLAY_SEED, SEED, SYSTEM
from voice import RATE, Voice

W, H, PANEL, CHAT = 960, 600, 320, 130
BG, FG, DIM, RED, GREEN, GOLD = (14, 12, 16), (225, 220, 210), (130, 124, 118), (205, 60, 45), (120, 190, 110), (222, 178, 80)
GOAL = {"EXIT": 1, "EXPLORE": 2, "HOLD": 4, "BACK": 5, "DROP": 6}  # DROP: forget that thing, then EXIT
STANCE = {"FIGHT": 0, "EVADE": 1, "PEACE": 2}
GUNS = {"FISTS": "1", "PISTOL": "2", "SHOTGUN": "3", "CHAINGUN": "4"}
THING = r"\b([EIB]\d) ([A-Za-z ]+?) (ahead|left|right|behind), (\d+) steps"
OVER = ["Truce is over. I was very good about it.", "That was my whole supply of patience, cher. Back to work.", "Manners observed. Shotgun resumed.", "I have been polite for a whole half minute. Write that down."]
BROKEN = ["I kept my word. They did not keep theirs.", "I was being nice. They were not. Truce is over.", "One of us was polite, cher, and it was not the robots."]
OUCH = ["Well. That went poorly.", "I'd like to speak to whoever designed that.", "I meant to do that.", "Fine. Once more, with manners.", "Mark that one down as research.",
        "Nobody saw that.", "Give me a minute. And a hairbrush.", "My curls will never recover.", "Outnumbered, never outclassed.", "Tell the puppies I fought well.", "That was my good dress."]

KEYS = {pygame.K_UP: "up", pygame.K_w: "up", pygame.K_DOWN: "down", pygame.K_s: "down", pygame.K_LEFT: "left",
        pygame.K_RIGHT: "right", pygame.K_a: "strafel", pygame.K_d: "strafer", pygame.K_SPACE: "use", pygame.K_e: "use",
        pygame.K_LCTRL: "fire", pygame.K_RCTRL: "fire", pygame.K_LSHIFT: "shift", pygame.K_RSHIFT: "shift",
        pygame.K_ESCAPE: "esc", pygame.K_RETURN: "enter", pygame.K_TAB: "tab", pygame.K_y: "y", pygame.K_n: "n",
        pygame.K_MINUS: "-", pygame.K_EQUALS: "=", pygame.K_BACKSPACE: "backspace", pygame.K_F1: "f1", pygame.K_F5: "f5",
        pygame.K_F10: "f10"}


def clean(text, n=200):
    """Words from outside are words and nothing else: no control characters, none of the model's own marks."""
    return " ".join(re.sub(r"<\|.*?\|>|<\||\|>|[\x00-\x1f\x7f]", " ", str(text)).split())[:n]


def lesson(lm, mode, n):
    """What she has read before anything happens: who she is, what she can do, and examples."""
    sys_, seed = (SYSTEM.format(n=n), SEED) if mode == "chat" else (PLAY, [(aloud(q), words_for(r, q) + " |" + r.split("|", 1)[1]) for q, r in PLAY_SEED])
    start = [lm.bos] if lm.add_bos else []
    return start + lm.encode(f"<|im_start|>system\n{sys_}<|im_end|>\n" + "".join(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{r}<|im_end|>\n" for q, r in seed))


class Taste:
    """Which of the lines she is thinking of is most worth saying? A small trained layer feels it on her own state, before anybody hears it (src/taste)."""

    def __init__(self, doom=None):
        """From the model file, if it has one; otherwise from where the training left it."""
        self.watch, self.limits, text = (), (-9, -9, -9), doom and doom.tensor("taste.text")
        path = os.path.join(ROOT, "src", "taste", "taste.npz")
        if text:
            self.watch = text.decode().split()
            n = 2 * len(self.watch)
            self.w, self.b, self.last = (np.frombuffer(doom.tensor("taste." + k), np.float32).reshape(2, *d) for k, d in (("w", (n, -1)), ("b", (n,)), ("last", (-1,))))
            self.limits = np.frombuffer(doom.tensor("taste.limits"), np.float32).tolist()
        elif not doom and os.path.exists(path):
            z = np.load(path)
            self.watch, self.w, self.b, self.last, self.limits = [str(x) for x in z["layers"]], z["w"], z["b"], z["last"], z["limits"].tolist()

    def __call__(self, end, mean, words, asked):
        """What she has in mind at the end of a line, and on average along the way -> how much it is worth: how golden, less how wrong"""
        if not len(self.watch):
            return 0.
        x = np.concatenate([end, mean])
        wrong, shine = (float((x * w).sum() + b.sum()) for w, b in zip(self.w, self.b))
        t = np.array([wrong, shine, np.log(words), words / 10, asked, shine * np.log(words)])  # as in train_taste.py
        wrong, shine = (1 / (1 + np.exp(-(t @ c[:-1] + c[-1]))) for c in self.last)
        return float(shine - .6 * wrong)


class Line:
    """One of the lines she is thinking of."""

    def __init__(self):
        self.text, self.sum, self.n, self.end, self.over = "", 0, 0, None, False

    def grow(self, new, state):
        self.text, self.sum, self.n, self.end = self.text + new, self.sum + state, self.n + 1, state


class Mind(threading.Thread):
    """Her language half. Runs beside the game and never stops it.
    Jobs: ("chat", text, report) and ("play", text, order, t0, moves); moves None: only read, to be ready."""

    def __init__(self, path, n_experts, doom=None):
        super().__init__(daemon=True)
        self.heed, self.taste, self.target = Heed(doom), Taste(doom), "EXIT"  # target: what she is busy with
        self.path, self.n = path, n_experts
        self.jobs, self.out, self.recent = queue.Queue(), queue.Queue(), []  # recent: what she has said lately
        self.ready, self.stuck = threading.Event(), ""  # stuck: why she does not wake up
        self.busy, self.hush, self.mute = False, False, False  # mute: moves only, for tests
        self.ways, self.doing_it = 6, False  # how many lines she thinks of at once; is she doing what somebody has just asked for?

    def run(self):
        watch = list(dict.fromkeys([*self.taste.watch, *self.heed.watch]))
        self.at = [[watch.index(l) for l in x] for x in (self.heed.watch, self.taste.watch)]  # which rows are for whom
        while True:
            try:
                self.lm = LM(self.path, n_ctx=8192, seed=int(time.time()), watch=watch)
                break
            except RuntimeError:
                if not self.stuck:
                    self.stuck = "Her language half does not fit on the graphics card: it needs about 6 GB for itself. Close what else is using it, and she wakes up."
                    print(self.stuck, file=sys.stderr, flush=True)
                    self.out.put(("say", self.stuck))
                time.sleep(4)
        self.stuck = ""
        self.turns, self.base = [], {m: lesson(self.lm, m, self.n) for m in ("chat", "play")}
        self.lm.prompt(self.base["play"])
        self.ready.set()
        while True:
            job = self.jobs.get()
            self.busy = True
            try:
                self.chat(*job[1:]) if job[0] == "chat" else self.play(*job[1:])
            except Exception as e:
                self.out.put(("say", f"[language half: {e}]"))
            self.busy = False

    def order(self, job):
        """An order goes first: what she was going to think about by herself can wait."""
        self.hush = True
        while not self.jobs.empty():
            self.jobs.get()
        self.jobs.put(job)

    def chat(self, text, report):
        self.turns = self.turns[-10:]
        q = "<|im_start|>user\n" + (f"<doom>{report}</doom>\n" if report else "") + f"{text}<|im_end|>\n<|im_start|>assistant\n"
        self.lm.prompt(self.base["chat"] + self.lm.encode("".join(self.turns) + q))
        r = held = ""
        if POLITICAL.search(text) or self.heed.labels and self.heed.politics(self.lm.rows()[self.at[0], -1]):
            r = aside()  # the same few answers for everybody, as in the game
            self.out.put(("part", r))
        else:
            for s in self.lm.reply(160):
                held += s
                code = (r + held).lstrip().startswith(("<", "{"))  # starting Doom is a line of code, not something she says
                cut = max((m.end() for m in re.finditer(r"[.!?][\"')]*\s", held)), default=0)
                if cut and not code:  # sentence by sentence, and only what is fit to be heard
                    if not fit(held[:cut]):
                        held = ""
                        break
                    self.out.put(("part", held[:cut]))
                    r, held = r + held[:cut], held[cut:]
            if held and ((r + held).lstrip().startswith(("<", "{")) or fit(held)):
                self.out.put(("part", held))
                r += held
            if not r.strip():
                r = "I'd rather talk about toasters, cher."
                self.out.put(("part", r))
        self.turns.append(f"{q}{r}<|im_end|>\n")
        self.out.put(("end", r))
        if re.search(r"""["']name["']\s*:\s*["']doom["']""", r):
            e, k = re.search(r"E(\d)M(\d)", r), re.search(r"skill\W+(\d)", r)
            self.out.put(("start", int(e[1]) if e else 1, int(e[2]) if e else 1, min(5, max(1, int(k[1]))) if k else 3))

    def fits(self, t, report, order):
        """The plain rules: decent, true, no dashboard, and nothing she has just said."""
        low = t.lower()
        start = " ".join(low.split()[:2])
        return proper(t, report) and (order or not dashboard(t)) and not (self.doing_it and refuses(t)) and not any(low in b or not order and b.startswith(start) for b in self.recent)

    def think(self, order, report):
        """Several lines at once, each to its end -> (how much the best one is worth, that line), or None if none of them will do."""
        lines, steps, can = [Line() for _ in range(self.ways)], 0, []
        for step in self.lm.side_by_side(len(lines), 32):
            for k, new, state in step:
                if new is None:
                    lines[k].over = True
                else:
                    lines[k].grow(new, state[self.at[1]])
            steps += 1
            if self.hush and not order or order and sum(x.over for x in lines) > (3 if steps < 21 else 1):  # somebody is waiting: enough to choose from
                break
        self.lm.L.lm_join(self.lm.h)
        for x in lines:
            t = x.text.split("\n")[0].strip().strip('"').strip()
            if x.over and len(t) > 3 and t[-1] in ".!?\"')" and self.fits(t, report, order):
                can.append((self.taste(x.end, x.sum / x.n, len(t.split()), bool(order)), t))
        return max(can, default=None)

    def play(self, text, order, t0, moves):
        if order:
            self.hush = False
        self.lm.prompt(self.base["play"] + self.lm.encode(f"<|im_start|>user\n{aloud(text)}" + ("<|im_end|>\n<|im_start|>assistant\n" if moves else "")))
        if not moves:
            return
        wish, self.doing_it = None, False
        if order and self.heed.labels:
            all_, (wish, moves) = moves, self.heed.moves(self.lm.rows()[self.at[0], -1], moves, text, self.target)
            self.doing_it = wish not in ("REMARK", "POLITICS") and bool(grants(wish, all_, text, self.target))
        said_as = {words_for(m, text) + " |": m for m in moves}
        line, due = self.lm.choose(list(said_as), 0 if order else .5)
        move = said_as[line]
        self.out.put(("act", move, order, time.time() - t0, line[:-2], wish, text))  # she moves now; what she says about it comes after
        if self.mute:
            return
        if order and (wish == "POLITICS" or POLITICAL.search(text.rsplit(" SAYS: ", 1)[-1])):
            # Whoever asks, from whichever side, hears the same few answers. None of them comes out of the language model.
            return self.out.put(("aside",))
        self.lm.feed(due)
        facts = "\nyou run on: " in text  # asked about her machine: a plain answer will do, nobody has to wait for a better joke
        at, best = self.lm.past, self.think(order, text)
        if order and (not best or best[0] < (-.3 if facts else self.taste.limits[1])):  # not good enough for somebody who asked: think again
            last = self.lm.have[at - 1]
            self.lm.rewind(at - 1)
            self.lm.feed([last])
            best = max([x for x in (best, self.think(order, text)) if x], default=None)
        if best and best[0] < (-.3 if order else self.taste.limits[0]):
            best = None  # she keeps it to herself
        whole = best[1] if best else ""
        for k, t in enumerate(re.split(r"(?<!\bMr)(?<!\bMrs)(?<!\bDr)(?<!\bSt)(?<=[.!?])\s+(?=\S)", whole) if best or order else ()):
            self.out.put(("words", t, k == 0, order, text, best[0] if best else 0))
        self.out.put(("diary", text, move, whole.strip(), order))


THINGS = {"TOASTER": ("B", ""), "BORIS": ("E", "Boris"), "SMILING": ("E", "smiling"), "ENEMY": ("E", ""), "SHOTGUN": ("I", "^shotgun"), "MEDKIT": ("I", "medkit", "health"), "ARMOR": ("I", "armor"),
          "AMMO": ("I", "bullets|shells"), "KEY": ("I", "key")}  # which kind of thing, and what it is called; the first name that is in sight counts


def grants(wish, options, report, target="EXIT"):
    """The moves that give them what they want. An empty list: not possible right now."""
    name = {m[0]: m[1] for m in re.findall(THING, report)}
    if wish in THINGS:
        kind, *words = THINGS[wish]
        want = next((w for w in words if any(t[0] == kind and re.search(w, n) for t, n in name.items())), "-")
    out, still = [], re.search(r" SAYS: .*\b(stay|still|wait|freeze|stand|sit)\b", report, re.I)
    for o in options:
        t, s, g = o.split()
        if wish in THINGS:
            ok = t in name and t[0] == kind and bool(re.search(want, name[t])) and s != "PEACE" and g == "SAME"
        else:
            ok = {"EXIT": t == "EXIT" and s != "PEACE", "EXPLORE": t == "EXPLORE" and s != "PEACE", "HOLD": t == "HOLD" and s != "PEACE", "BACK": t == "BACK" and s != "PEACE", "PUNCH": g == "FISTS", "PEACE": s == "PEACE" and t != "BACK" and (t != "EXIT" or target == "EXIT") and (t != "HOLD" or still),
                  "SWITCH": g not in ("SAME", "FISTS"), "NOT_EXIT": t != "EXIT" and (t != "SAME" or target != "EXIT") and s == "FIGHT" and g == "SAME", "STUCK": t in ("EXIT", "EXPLORE", "BACK") and s == "FIGHT",
                  "REMARK": o == "SAME FIGHT SAME", "POLITICS": o == "SAME FIGHT SAME"}[wish]
        if ok:
            out.append(o)
    return out


class Heed:
    """What does somebody want of her? A small trained layer reads it off her own state while she listens (src/heed)."""

    def __init__(self, doom=None):
        """From the model file, if it has one; otherwise from where the training left it."""
        self.watch, self.labels, text = (), [], doom and doom.tensor("heed.text")
        if text:
            self.watch, self.labels = (x.split() for x in text.decode().split("|"))
            self.w, self.b = (np.frombuffer(doom.tensor(n), np.float32).reshape(len(self.watch), -1, len(self.labels)) for n in ("heed.w", "heed.b"))
        elif not doom and os.path.exists(os.path.join(ROOT, "src", "heed", "heed.npz")):
            z = np.load(os.path.join(ROOT, "src", "heed", "heed.npz"))
            self.w, self.b, self.watch, self.labels = z["w"].astype(np.float32), z["b"][:, None], [str(x) for x in z["layers"]], [str(x) for x in z["labels"]]

    def __call__(self, state):
        """layers x width -> [(probability, wish)], the likeliest first: every watched layer votes with how sure it is"""
        q = np.stack([x @ w + b[0] for x, w, b in zip(state, self.w, self.b)])
        q = np.exp(q - q.max(1, keepdims=True))
        return sorted(zip((q / q.sum(1, keepdims=True)).mean(0).tolist(), self.labels), reverse=True)

    def politics(self, state):
        """Does somebody want her on a side? Better once too often than once too few."""
        return dict((w, p) for p, w in self(state)).get("POLITICS", 0) > .2

    def moves(self, state, options, report, target):
        """-> the wish, and the moves that fit it"""
        ps = self(state)
        if self.politics(state):
            return "POLITICS", grants("POLITICS", options, report)
        likely = [w for p, w in ps[:3] if p > .2] or [ps[0][1]]
        if ps[0][0] > .5:
            likely = likely[:1]
        out = list(dict.fromkeys(o for w in likely for o in grants(w, options, report, target)))
        if not out:  # not in sight, or no such gun: say so, and keep an eye out
            out = [o for o in options if o in ("EXPLORE FIGHT SAME", "SAME FIGHT SAME")]
        return likely[0], out


WORDS = {"EXIT FIGHT": "go to the exit", "EXIT EVADE": "run to the exit", "EXIT PEACE": "go to the exit, not shooting", "EXPLORE FIGHT": "look around", "EXPLORE EVADE": "run and look around", "EXPLORE PEACE": "look around, not shooting",
         "HOLD FIGHT": "stay here", "HOLD PEACE": "stay here, not shooting", "BACK FIGHT": "go back", "BACK EVADE": "run back", "BACK PEACE": "go back, not shooting", "SAME FIGHT": "carry on", "SAME PEACE": "stop shooting"}
PLACE = {"E1M1": "in the house", "E1M2": "in the gardens and the stables", "E1M3": "down in the cellars", "E1M4": "at the docks and on the paddle steamer Evangeline"}
MACHINE = re.compile(r"running on|run(s|ning)? (this|you|it|her) on|hardware|\bspecs?\b|\bgpu|graphics card|video card|\bcpu|processor|\bv?ram\b|memory|what (kind of )?(computer|machine|laptop|pc|rig|box)|which (computer|machine|laptop|pc)|(computer|laptop|pc|rig) (is|are|do) ", re.I)
DOING = {"EXIT": "going to the exit", "EXPLORE": "looking around", "HOLD": "staying here", "BACK": "going back"}


def words_for(move, report):
    """A move in plain words. She chooses between these: a language model knows what "punch Boris" means, and what "E2 FIGHT FISTS" means it has to guess."""
    t, s, g = move.split()[:3]
    if g not in ("SAME", "FISTS"):
        return f"take out the {g.lower()}"
    if f"{t} {s}" in WORDS:
        return WORDS[f"{t} {s}"]
    name = next((m[1] for m in re.findall(THING, report) if m[0] == t), "thing")
    name = (name if "Boris" in name else "the " + name) + " " + t
    if t[0] == "I":
        return ("run and get " if s == "EVADE" else "get ") + name + (", not shooting" if s == "PEACE" else "")
    return ("punch " if g == "FISTS" else "shoot ") + name


def aloud(report):
    """The report as she reads it, with the codes for what she is doing spelled out."""
    return re.sub(r"^now: (EXIT|EXPLORE|HOLD|BACK)\b", lambda m: "now: " + DOING[m[1]], report, flags=re.M)


def wanted(tag, name, me):
    """After a while on a level she stops for what she needs, not for every trinket and toaster."""
    hp, ammo = int((re.search(r"health (\d+)", me) or [0, 100])[1]), re.search(r"holding [a-z ]+ \((\d+)\)", me)
    dry = "no ammo" in me or ammo and int(ammo[1]) < 12
    return tag == "E" or "key" in name or "medkit" in name and hp < 60 or dry and any(x in name for x in ("bullets", "shells", "gun"))


def moves(report, ordered, shut, fists=False, late=False, early=False):
    """What she may choose right now: only things the report names, only guns she has.
    Standing still, going back, bare fists and holding fire are for when somebody has just asked for it."""
    me = report.split("\n")[0]
    ids = [m[0] for m in re.findall(THING, report) if not late or wanted(m[0][0], m[1], me)]
    guns = [g for g in ("PISTOL", "SHOTGUN", "CHAINGUN") if f"holding {g.lower()}" not in me and (g == "PISTOL" or f"has {g.lower()}" in me)]
    where = ids + ["EXPLORE", "SAME"] + ["EXIT"] * (not shut and (ordered or not early)) + ["HOLD", "BACK"] * ordered
    out = [f"{t} FIGHT SAME" for t in where] + [f"{t} FIGHT FISTS" for t in ids if t[0] == "E" and (ordered or fists)]
    out += [f"{t} EVADE SAME" for t in where if t[0] == "I" or f"{t} EVADE" in WORDS] + [f"{t} PEACE SAME" for t in where if ordered and (t[0] == "I" or f"{t} PEACE" in WORDS)]
    return out + [f"SAME FIGHT {g}" for g in guns]


class Game(threading.Thread):
    """Doom, on its own thread: the network makes the next picture while this one is being shown."""

    def __init__(self, app):
        super().__init__(daemon=True)
        self.app, self.d = app, app.doom
        self.go, self.quit = threading.Event(), False
        self.pic, self.n, self.err = None, 0, None
        self.lock = threading.Lock()
        self.text, self.sounds = [], queue.Queue()

    def run(self):
        while not self.quit:
            if not self.go.wait(.1):
                continue
            with self.lock:
                try:
                    if not self.d.frame():
                        self.go.clear()
                        self.err = (self.d.console().strip().split("\n") or [""])[-1] or "it ended"
                except RuntimeError as e:
                    self.err = str(e)
                    self.go.clear()
                    continue
                if self.app.who == "elya":
                    self.d.L.doom_reflex(self.d.d)
                self.pic = self.d.rgb()
                t = self.d.console()
                if t:
                    self.text.append(t)
                for s in self.d.sounds():
                    self.sounds.put(s)
                self.n += 1
            time.sleep(0)


def wad_map(b, ep, mp):
    """The level's lines, for the little map."""
    n, off = struct.unpack_from("<ii", b, 4)
    d = [struct.unpack_from("<ii8s", b, off + 16 * i) for i in range(n)]
    at = next(i for i, x in enumerate(d) if x[2].rstrip(b"\0") == f"E{ep}M{mp}".encode())
    ln, vx = d[at + 2], d[at + 4]
    v = np.frombuffer(b, "<i2", vx[1] // 2, vx[0]).reshape(-1, 2)
    l = np.frombuffer(b, "<u2", ln[1] // 2, ln[0]).reshape(-1, 7)
    return [(tuple(v[a]), tuple(v[c]), f & 4, sp) for a, c, f, sp in l[:, :4].tolist()]


def radio(a):
    """Through the helmet: for when her bigger self is on the air with the same voice."""
    n = len(a)
    f = np.fft.rfftfreq(n, 1 / RATE)
    x = np.fft.irfft(np.fft.rfft(a.astype(np.float32)) * (1 / (1 + np.exp(-(f - 380) / 45)) / (1 + np.exp((f - 3300) / 250))), n)
    return (np.tanh(x / 32768 * 3.2) * 17000).astype(np.int16)


class App:
    def __init__(self, a):
        self.a = a
        self.doom = Doom(a.doom or a.model)
        if not self.doom.L.doom_reflex_load(self.doom.d, a.reflex.encode() if a.reflex else None):
            print("This model file has no reflex net in it, so she can't play. You still can.")
        self.on, self.who, self.think = False, "elya", True
        self.report, self.report_t, self.want = "", 0, None
        self.now, self.down = {}, set()
        self.chat = collections.deque(maxlen=80)
        self.typing, self.live = "", ""
        self.sub, self.sub_t = "", 0
        fn = [n.split("+")[0] for n in self.doom.names]
        self.fn_names = sorted(set(fn))
        ix = {f: i for i, f in enumerate(self.fn_names)}
        self.fn_of = np.array([ix[f] for f in fn])
        self.stats = dict(tps=0, fps=0)
        self.t_stat, self.tok0, self.f0, self.top = time.time(), 0, 0, []
        self.goal_t, self.cmd = 0, dict(line="", t=0, took=0, target="EXIT", stance="FIGHT")
        self.took = collections.deque(maxlen=40)
        self.order, self.order_who, self.order_t, self.order_id = "", "", 0, 0
        self.fresh, self.locked, self.order_goal, self.told_t = False, 0, "", 0  # told_t: when the words were over
        self.stands = None  # (who, words) of the last order that was more than a remark, until it is done
        self.quick, self.quicks, self.wish, self.sighted, self.vowed, self.bare, self.cocked = None, collections.deque(maxlen=20), None, [], 100, 0, 0
        self.heard, self.heard_t, self.early = "", 0, ("", 0)
        self.inbox, self.asked_t, self.spoke_t = queue.Queue(), 0, 0
        self.said, self.said_who, self.line, self.speaking = "", "", 0, False
        self.prev, self.shut, self.guns = {}, 0, []
        self.stood, self.nudge, self.mourned, self.let_go, self.pressed = (0, 0, 0), 0, False, 0, 0
        self.noted, self.noted_new, self.newsy, self.last_move = None, None, True, "SAME"
        self.brain = os.path.expanduser(os.environ.get("ELYA_GGUF", "~/sophianet/training/output/sophiacore-7b-q4_K_M.gguf")) if a.fast else a.model
        if a.fast and not os.path.exists(self.brain):
            sys.exit("--fast reads her language layers from the chat model itself. Say where it is: ELYA_GGUF=path/to/chat-model.gguf ./elya-doom --elya --fast")
        self.mind = None if a.mute else Mind(self.brain, len(fn), self.doom)
        if self.mind:
            self.mind.start()
        self.voice = None if a.mute or a.quiet else Voice()
        self.ears = None
        if self.mind:
            def later():  # her language half comes first on the graphics card; her ears take what is left, or the processor
                self.mind.ready.wait()
                self.ears = Ears()
            threading.Thread(target=later, daemon=True).start()
        self.gauge = Gauge(lambda: [os.getpid()] + [x.p.pid for x in (self.voice, self.ears) if x and getattr(x, "p", None)])
        pygame.mixer.pre_init(RATE, -16, 2, 512)
        pygame.init()
        try:
            pygame.mixer.init(RATE, -16, 2, 512)
            pygame.mixer.set_num_channels(12)
            self.mouth = pygame.mixer.Channel(0)
        except pygame.error:
            self.mouth = None  # no speakers: subtitles only
        self.lines, self.air, self.sfx, self.air_line = collections.deque(), None, {}, None
        self.screen = pygame.display.set_mode((W + PANEL, H + CHAT))
        pygame.display.set_caption("Elya, with Doom inside")
        pygame.key.set_repeat(350, 40)
        self.font = pygame.font.SysFont("dejavusansmono,monospace", 14)
        self.big = pygame.font.SysFont("dejavusansmono,monospace", 20, bold=True)
        self.subf = pygame.font.SysFont("dejavusans,sans", 26, bold=True)
        self.cache = {}
        self.wad = self.doom.wad()
        self.ours = b"ELYAN\0\0\0" in self.wad[-4096 * 16:]  # the lab's own edition, not plain Doom
        self.door, self.watched, self.shot, self.shot_t = None, 0, None, 0
        if a.port:
            try:
                self.door = Door(self, a.port)
            except OSError:
                self.log("sys", f"The door on port {a.port} is taken: nobody but you can give her orders.")
        self.game = Game(self)
        self.game.start()
        self.log("elya", "Evening. Doom's compiled into my weights. Say the word and I'll run it." if self.mind else "")

    def log(self, who, text):
        if text:
            self.chat.append([who, text])
            if self.a.verbose:
                print(f"{time.time() % 1000:7.2f} {who}: {text}", flush=True)

    def event(self, kind, **what):
        if self.door:
            self.door.event(kind, **what)

    # ---- the game ----
    def boot(self, ep=1, mp=1, skill=3, cmd=None):
        with self.game.lock:
            self.doom.boot(cmd if cmd is not None else f"-warp {ep} {mp} -skill {skill}", realtime=True)
            self.doom.L.doom_mind(self.doom.d, 1)
            self.on, self.report, self.want, self.prev, self.skill = True, "", None, {}, skill
            self.down.clear()
            self.load_map(ep, mp)
            self.set_goal(self.onward(), "FIGHT")
            self.cmd.update(line="", took=0)
        self.booted = time.time()
        self.game.go.set()

    def load_map(self, ep, mp):
        self.map_id, self.shut, self.level_t, self.toured = (ep, mp), 0, time.time(), False
        try:
            ls = wad_map(self.wad, ep, mp)
        except StopIteration:
            self.mapimg = None
            return
        xs, ys = [p[0] for l in ls for p in l[:2]], [p[1] for l in ls for p in l[:2]]
        self.mapimg = pygame.Surface((296, 180))
        self.mapimg.fill((22, 18, 22))
        k = min(284 / (max(xs) - min(xs)), 168 / (max(ys) - min(ys)))
        ox, oy = 148 - k * (max(xs) + min(xs)) / 2, 90 + k * (max(ys) + min(ys)) / 2
        self.to_map = lambda x, y: (int(ox + k * x), int(oy - k * y))
        for a, b, two, sp in ls:
            c = (90, 170, 90) if sp in (11, 51, 52) else (120, 100, 60) if sp in (1, 26, 27, 28, 31, 32, 33, 34, 117, 118) else (62, 52, 56) if two else (130, 110, 110)
            pygame.draw.line(self.mapimg, c, self.to_map(*a), self.to_map(*b))

    def press(self, name, dn):
        if (name in self.down) != dn:
            (self.down.add if dn else self.down.discard)(name)
            self.doom.key(K[name] if name in K else ord(name), dn)

    def status(self):
        """How it is going with her goal (mind.c: 1 on the way, 2 there, 3 no way, 4 gone). A new goal takes a picture or two to arrive."""
        return self.view[2]["status"] if self.view and self.cmd["target"] != "HOLD" and time.time() - self.goal_t > .15 else 1

    def touring(self):
        """A lady shows her guests around before she shows them out: until about a minute has passed, or she has seen it all."""
        n = self.now
        return self.ours and not self.toured and time.time() - self.level_t < self.a.linger and n.get("health", 100) >= 25

    def onward(self):
        """Where to when there is nothing else to do."""
        return "EXPLORE" if self.shut > time.time() or self.touring() else "EXIT"

    def set_goal(self, target, stance):
        t = target
        kind, arg = (3, {"E": 0, "I": 5, "B": 9}[t[0]] + int(t[1]) - 1) if t[1:].isdigit() else (GOAL[t], 0)
        self.doom.L.doom_goal(self.doom.d, kind, arg, STANCE[stance])
        self.goal_t = time.time()
        self.cmd.update(target="EXIT" if target == "DROP" else target, stance=stance, t=time.time())

    def swap(self):
        self.who = "you" if self.who == "elya" else "elya"
        with self.game.lock:
            self.doom.L.doom_reflex_off(self.doom.d)
            for k in list(self.down):
                self.press(k, False)
        self.typing = None if self.who == "you" and self.on else ""
        self.log("sys", "You have the controls. T to talk." if self.who == "you" else "Elya has the controls. Call out ideas.")

    # ---- thinking, beside the game ----
    def read_report(self):
        if not self.game.text:
            return
        with self.game.lock:
            t, self.game.text = "".join(self.game.text), []
        if "@" not in t:
            return
        self.report, self.report_t = t[t.rindex("@") + 1:].strip(), time.time()
        self.notice()
        if self.want:
            f, self.want = self.want, None
            f()

    def ask(self, then):
        self.want, self.asked_t = then, time.time()
        self.doom.ask()

    def notice(self):
        """Keep the numbers of the report, and tell the door what changed."""
        ls = self.report.split("\n")
        m = re.match(r"E(\d)M(\d) health (\d+) armor (\d+), holding ([a-z ]+?)(?: \((\d+)\))?,.*kills (\d+) of (\d+)", ls[0])
        if not m:
            return
        p, lists = self.now, {k: next((l.split(": ", 1)[1].split("; ") for l in ls if l.startswith(k)), []) for k in ("enemies", "items", "exploding toasters", "barrels")}
        n = self.now = dict(level=f"E{m[1]}M{m[2]}", health=int(m[3]), armor=int(m[4]), gun=m[5], ammo=int(m[6] or 0), kills=int(m[7]), of=int(m[8]),
                            enemies=[x[3:] for x in lists["enemies"]], items=[x[3:] for x in lists["items"]], toasters=[x[3:] for x in lists["exploding toasters"] + lists["barrels"]],
                            janitor=next((l.split(": ", 1)[1] for l in ls if l.startswith("friend: ")), None))
        if "you are dead" in self.report:
            n["health"] = 0
        if p and p["level"] == n["level"]:
            if n["kills"] > p["kills"]:
                self.event("killed", n=n["kills"] - p["kills"], kills=n["kills"], of=n["of"])
            if n["health"] < p["health"]:
                self.event("hurt", by=p["health"] - n["health"], health=n["health"])
            elif n["health"] > p["health"] + 5 and p["health"]:
                self.event("healed", by=n["health"] - p["health"], health=n["health"])
        elif p:
            self.event("level", level=n["level"])

    def brief(self, ordered):
        """What she gets to read: the game's own report, how her last decision is going, and who said what to her."""
        ls = self.report.split("\n")
        st = dict(zip(("status", "left"), ls[-1].lstrip("#").split(","))) if ls[-1].startswith("#") else {}
        ls = [l for l in ls if not l.startswith("#")]
        n, p, news = self.now, self.prev, []
        if n and p:
            if n["level"] != p["level"]:
                news.append("finished the level, this is the next one")
            else:
                if n["kills"] > p["kills"]:
                    news.append(f"took out {'one' if n['kills'] - p['kills'] == 1 else n['kills'] - p['kills']}")
                if n["health"] < p["health"]:
                    news.append(f"lost {p['health'] - n['health']} health")
                if n["health"] > p["health"] + 5:
                    news.append(f"healed {n['health'] - p['health']}")
            if n["gun"] != p["gun"]:
                news.append(f"now holding {n['gun']}")
        if n and n["level"] != f"E{self.map_id[0]}M{self.map_id[1]}":
            again = int(n["level"][3]) < self.map_id[1]  # once round the house: Doom starts the tour again, harder
            self.skill = min(4, self.skill + again)
            self.load_map(int(n["level"][1]), int(n["level"][3]))
            self.log("sys", f"She finished the level. Now on {n['level']}" + (f", skill {self.skill}." if again else "."))
            self.set_goal(self.onward(), "FIGHT")
            if self.stands and not self.fresh:
                if self.wish == "EXIT":
                    self.event("done", who=self.stands[0], text=self.stands[1])
                self.stands, self.locked, self.wish = None, 0, None
        self.prev = n
        ls[0] = re.sub(r"^E\dM\d ", "", ls[0]) + (f", {PLACE[n['level']]}" if self.ours and n and n["level"] in PLACE else "")
        if not ordered:  # by herself she does not stoop for trinkets
            ls = [re.sub(r"(; )?I\d (?:health|armor) bonus \w+, \d+ steps", "", l).replace("items: ;", "items:") for l in ls]
            ls = [l for l in ls if l.strip() != "items:"]
        t, s = self.cmd["target"], int(st.get("status", 0) or 0)
        if t == "HOLD" and s == 2 or s == 4 and not t[1:].isdigit():
            s = 1  # standing guard is not something you finish, and a place does not run away
        gone = "is done for" if t[0] == "E" else "is gone"
        what = "HOLD, standing guard" if t == "HOLD" else {2: f"{t}, got there", 3: f"{t}, no way to get there", 4: f"{t} {gone}" if t[0] != "I" else f"{t}, picked it up"}.get(s, f"{t}, {st.get('left', 0)} steps to go")
        ls.append(f"now: {what}")
        if self.shut > time.time():
            ls.append("the way out is shut: look around for a key, a door or a switch")
        if news:
            ls.append("just now: " + ", ".join(news))
        if self.wish == "PUNCH" and not self.fresh and s == 4 and t == self.order_goal and n.get("gun") != "fists":
            self.order_goal = None  # he fell before her fists were up: then the next one gets it
        if self.stands and not self.fresh and s in (2, 4) and t == self.order_goal and t != "EXIT" and self.wish != "PEACE" and time.time() < self.locked:  # a truce lasts
            ls.append(f"done: that was what {self.stands[0]} asked for ({self.stands[1]})")
            self.event("done", who=self.stands[0], text=self.stands[1])
            self.stands, self.locked, self.wish = None, 0, None
        return "\n".join(ls)

    def alive(self):
        return self.report and "no level" not in self.report and "you are dead" not in self.report

    def listening(self):
        return bool(self.ears and self.ears.rec)

    def decide(self):
        """One decision. An order that just came in goes ahead of everything."""
        if not self.alive():
            return self.again()
        self.mourned = False
        fresh = self.fresh
        standing = fresh or time.time() < self.locked
        text = self.brief(standing)
        if fresh:
            g = self.gauge.now
            if g and MACHINE.search(self.order):  # she looks it up instead of guessing
                text += f"\nyou run on: {g['cpu']} ({g['cores_all']} cores, {g['threads']} threads) for Doom" + (f", {g['gpu']} ({g['gpu_total']:.0f} GB) for thinking and talking" if "gpu" in g else "") + f", {g['ram_total']:.0f} GB of memory"
            text += f"\n{self.order_who} SAYS: {self.order}"
        self.fresh = False
        n = self.now
        self.noted_new = (n.get("level"), n.get("kills"), n.get("health", 0) // 20, n.get("gun"), {re.split(r" (?:ahead|left|right|behind)", x)[0] for x in n.get("enemies", [])},
                          "janitor" in text, "commandeered" in text, "stepped on" in text, "slippery" in text, "pond" in text, " key " in text)
        self.newsy = self.noted_new != self.noted  # has anything happened that is worth a word?
        keep = standing and (self.cmd["target"] in ("HOLD", "BACK") or self.cmd["stance"] == "PEACE")
        report = text.split("\nnow:")[0]
        options = moves(report, fresh or keep, self.shut > time.time(), standing, not standing and time.time() - self.level_t > 150, not standing and self.touring())
        self.sighted = []
        if standing and not fresh and self.stands and not self.order_goal:  # has what they asked for come into sight?
            self.sighted = grants(self.wish, options, report)
            options = self.sighted or options
        if standing and not fresh and self.wish == "PEACE":  # she has given her word
            options = [o for o in options if " PEACE " in o and not o.startswith(("HOLD", "BACK") + ("EXIT",) * self.touring())] or options
        self.mind.target = self.cmd["target"]
        job = ("play", text, fresh, time.time(), options)
        self.mind.order(job) if fresh else self.mind.jobs.put(job)

    def warm(self):
        """Somebody is talking: read everything but the last words already."""
        if self.alive() and not self.mind.busy:
            self.mind.jobs.put(("play", self.brief(True) + "\nFRIEND SAYS:" + (" " + self.heard if self.heard else ""), False, 0, None))

    def again(self):
        """Dead, or between levels: press on. The key stays down for a few pictures, or Doom would miss it on a busy day,
        and then up for as long, or Doom would not see a new press."""
        if self.let_go or time.time() - self.pressed < .6:
            return
        self.pressed = time.time()
        with self.game.lock:
            self.doom.L.doom_reflex_off(self.doom.d)
            self.press("use", True)
            self.let_go = self.game.n + 5, time.time() + .15
        if "dead" in self.report and not self.mourned:
            self.mourned = True
            self.speak(random.choice([x for x in OUCH if x != self.sub]), True)
            self.event("died")
            self.set_goal("EXIT", "FIGHT")
        self.prev = {}
        if not self.fresh:
            self.stands, self.locked, self.wish = None, 0, None
        self.cmd["t"] = time.time()

    def roll_up_sleeves(self):
        """Asked for her fists, she does not fire a shot before they are up: a gun takes its time to go down."""
        if self.now.get("gun") == "fists" or time.time() - self.cocked > 2.5 or self.cmd["stance"] != "PEACE":
            self.cocked = 0
            if self.cmd["stance"] == "PEACE":
                self.set_goal(self.cmd["target"], "FIGHT")
        elif not self.want and time.time() - self.asked_t > .15:
            self.ask(lambda: None)

    def ponder(self):
        """When to think. An order: at once. Something happened: soon. Otherwise every second or two."""
        if not (self.on and self.who == "elya" and self.mind and self.think and self.mind.ready.is_set()):
            return
        t = time.time()
        if self.cocked and self.alive():
            self.roll_up_sleeves()
        if self.fresh and self.alive() and t - self.report_t < .8:
            return self.decide()
        if self.want and t - self.asked_t > 1.5:  # the report got lost (menu, melt): ask again
            self.want = None
        if self.want or t - self.booted < 2.2:
            return
        if self.listening() and not self.fresh:
            if t - self.asked_t > .4:
                self.mind.hush = True
                self.ask(self.warm)
            return
        if self.mind.busy and not self.fresh or not self.mind.jobs.empty():
            return
        st = self.status()
        x, y = self.view[2]["x"], self.view[2]["y"]
        if abs(x - self.stood[0]) + abs(y - self.stood[1]) > 150 or self.now.get("enemies") or self.cmd["target"] == "HOLD":
            self.stood = x, y, t
        elif t - self.stood[2] > 9 and t > self.nudge:  # standing about: go somewhere else for a moment
            self.nudge, self.stood = t + 3.5, (x, y, t)
            self.set_goal("EXPLORE" if self.cmd["target"] != "EXPLORE" else "BACK", "PEACE" if self.cmd["stance"] == "PEACE" else "FIGHT")
            return
        if t < self.nudge and not self.fresh:
            return
        if st == 3 and self.cmd["target"] == "EXIT":  # the way out is shut: go looking
            self.shut = t + 40
            self.set_goal("EXPLORE", self.cmd["stance"])
            return
        if st == 3 and self.cmd["target"][1:].isdigit():  # no way to that thing: the game will not name it again for a while
            if self.order_goal == self.cmd["target"]:
                self.order_goal = None  # maybe there is another one
            self.set_goal(self.onward(), self.cmd["stance"])
            return
        if st == 3 and self.cmd["target"] == "EXPLORE":  # nothing left that she has not seen
            self.toured = True
        if self.bare and t > self.bare and not self.fresh and self.alive() and (self.wish != "PUNCH" or t > self.locked):  # the fists were a favor
            me = self.report.split("\n")[0]
            if self.now.get("gun") != "fists":  # they are not up yet, or away already
                self.bare = self.bare if t < self.bare + 3 else 0
            elif "no ammo" not in me:
                self.take_out("SHOTGUN" if re.search(r"shotgun \([1-9]", me) else "CHAINGUN" if "chaingun" in me else "PISTOL")
                self.bare = t + 1.5  # and once more if need be: while a gun changes, and between two levels, Doom does not listen
        if self.wish == "PEACE" and self.stands and not self.fresh:
            hurt = self.now.get("health", 100) < min(40, self.vowed - 10)
            if hurt or t > self.locked:
                self.speak(random.choice(BROKEN if hurt else OVER))
                self.event("done", who=self.stands[0], text=self.stands[1])
                self.stands, self.locked, self.wish = None, 0, None
                self.set_goal(self.onward(), "FIGHT")
        if t > self.locked and (self.cmd["target"] in ("HOLD", "BACK") or self.cmd["stance"] == "PEACE"):
            self.set_goal(self.onward(), "FIGHT")
        if t > self.locked and self.cmd["target"] == "EXPLORE" and self.onward() == "EXIT":  # she has shown them around
            self.set_goal("EXIT", self.cmd["stance"])
        wait = 0 if self.fresh else .2 if st in (2, 3, 4) else 1.4
        if t - self.cmd["t"] < wait or t - self.asked_t < .12:
            return
        self.mind.hush = self.mind.hush and self.fresh
        self.ask(self.decide)

    def act(self, move, ordered, took, line, wish, seen):
        self.took.append(took)
        self.last_move = move
        target, stance, gun = move.split()[:3]
        t = time.time()
        if self.a.verbose:
            print(f"        <- {seen!r}\n        -> {line!r} in {took:.2f}s" + (f", heard: {wish}" if wish else ""), flush=True)
        st = self.status()
        before = self.cmd["target"]
        named = target if target != "SAME" else self.cmd["target"] if st == 1 else self.onward()
        if wish in ("REMARK", "POLITICS"):  # a remark changes nothing
            stance = self.cmd["stance"]
        elif ordered:
            self.wish, self.stands = wish, (self.order_who, self.order)
            if wish == "STUCK" and before[1:].isdigit():
                self.set_goal("DROP", "FIGHT")
            self.locked = t + (30 if wish == "PEACE" else 45)  # an order stands until it is done, replaced, or 45 seconds old
            self.order_goal = named if wish not in THINGS and wish != "PUNCH" or grants(wish, [move], seen) else None  # None: what they want is not in sight yet
            self.vowed = self.now.get("health", 100)
        if ordered:
            if self.told_t:
                self.quick = t - self.told_t
                self.quicks.append(self.quick)
                if self.a.verbose:
                    print(f"        order to move: {self.quick:.3f}s", flush=True)
        if not ordered and t < self.locked and move in self.sighted:
            self.order_goal = target
        elif not ordered and t < self.locked and st in (0, 1):
            named, stance, gun = self.cmd["target"], self.cmd["stance"], "SAME"
        if named != self.cmd["target"] or stance != self.cmd["stance"] or st in (2, 3, 4) or (ordered and target != "SAME"):
            self.set_goal(named, stance)
        if target != "SAME" or gun != "SAME" or not self.cmd["line"] or named != before:
            line = line if target != "SAME" or gun != "SAME" else WORDS.get(f"{named} {stance}", line)
            self.cmd["line"] = re.sub(r" [EIB]\d\b", "", line)
        self.cmd.update(took=took, t=t)
        if ordered:
            self.event("act", doing=self.cmd["line"], took=round(took, 3))
        if gun != "SAME":
            if gun == "FISTS" and self.now.get("gun") != "fists":
                self.set_goal(self.cmd["target"], "PEACE")
                self.cocked = t
            self.take_out(gun)

    def take_out(self, gun):
        self.bare = time.time() if gun == "FISTS" else 0
        self.guns.append((GUNS[gun], time.time()))
        self.doom.key(ord(GUNS[gun]), True)

    def words(self, text, first, ordered, seen, gold=9):
        """What she says about it, sentence by sentence. Unasked she speaks only when something has happened, and never twice the same way."""
        text = text.replace("|", " ").strip(' "-')
        if ordered and self.order_who != "FRIEND":
            text = call_right(text, self.order_who.capitalize())
        ok = bool(text) and proper(text, seen)
        if not ok and self.a.verbose and text:
            print(f"        (kept to herself: {text})", flush=True)
        if first:
            quiet_for = time.time() - self.spoke_t
            self.speaking = ordered or ok and quiet_for > (25 if not self.newsy else 3.2 if gold > self.mind.taste.limits[2] else 7) and not self.listening()
            if ordered and not ok:
                text, ok = instead(self.last_move, text, seen), True
            if self.speaking:
                self.noted = self.noted_new
        if self.speaking and ok:
            self.speak(text, first)
        elif not ok:
            self.speaking = False

    def speak(self, text, first=True):
        if first:
            self.line += 1
            self.log("elya", text)
            self.sub = text
        else:
            self.sub += " " + text
            if self.chat and self.chat[-1][0] == "elya":
                self.chat[-1][1] += " " + text
            if self.a.verbose:
                print(f"{time.time() % 1000:7.2f}       {text}", flush=True)
        if self.mind:
            self.mind.recent = [c[1].lower() for c in list(self.chat)[-14:] if c[0] == "elya"]
        self.spoke_t = time.time()
        self.sub_t = time.time() + 1.5 + .07 * len(self.sub)
        self.event("said", text=text)
        if self.voice and self.voice.ok:
            self.voice.say(re.sub(r"[*_#|]", "", text), self.line)

    def quiet(self):
        """She stops talking, mid-word if need be."""
        self.lines.clear()
        if self.mouth:
            self.mouth.stop()
        self.mouth_free = 0  # or her answer waits until the sentence she broke off would have ended
        if self.air and self.air_line:
            self.air.hush(self.air_line)

    # ---- others ----
    def tell(self, text, who="you", over=None):
        """Somebody tells her something. From the door this comes on another thread: it only drops a note in the box.
        -> the order's number, or why not"""
        text, who = clean(text), re.sub(r"[^A-Za-z ]", "", who)[:16].strip() or "a guest"
        if not text:
            return "nothing said"
        if threading.current_thread() is not threading.main_thread():
            if not self.on or not self.mind or not self.mind.ready.is_set():
                return "she is not playing yet"
            if self.who != "elya" or not self.think:
                return "she does not have the controls"
            self.order_id += 1
            self.inbox.put((text, "a guest" if who.lower() in ("you", "friend", "elya") else who, time.time()))
            return self.order_id
        self.log("you" if who == "you" else who, text)
        self.said, self.said_who = text, "YOU" if who == "you" else who.upper()
        if self.on and self.who == "elya" and self.think and self.mind:
            self.order, self.order_who, self.order_t, self.fresh = text, "FRIEND" if who == "you" else who.upper(), time.time(), True
            self.told_t = over if over is not None else time.time()
            self.mind.hush = True
            self.quiet()
            self.event("order", who=self.order_who, text=text)
            self.ponder()
        elif self.on:
            self.ask(lambda: self.mind.jobs.put(("chat", text, re.sub(r"\n#.*", "", self.report))))
        elif self.mind:
            self.mind.jobs.put(("chat", text, ""))
        return self.order_id

    def state(self):
        o = (self.order_who, self.order) if self.fresh else self.stands
        return dict(playing=bool(self.on and self.who == "elya"), skill=getattr(self, "skill", None), **self.now, doing=self.cmd["line"], said=self.sub,
                    order=o and dict(who=o[0], text=o[1], state="new" if self.fresh else "doing" if time.time() < self.locked else "dropped"))

    def picture(self):
        """For the door. After a pause the last picture kept is an old one: wait for the next."""
        t, self.watched = time.time(), time.time()
        while self.shot_t < t - .5 and time.time() < t + .5:
            time.sleep(.01)
        return self.shot

    def hear(self):
        """Everything that came in since the last picture: thoughts, words, orders, sounds."""
        while self.mind and not self.mind.out.empty():
            m = self.mind.out.get()
            if m[0] == "part":
                self.live += m[1]
            elif m[0] == "end":
                t = re.sub(r"</?[A-Za-z_]+>", "", self.live).strip()
                self.live = ""
                if t.startswith("{"):
                    self.log("elya", t)
                elif t:
                    self.speak(t)
            elif m[0] == "say":
                self.log("sys", m[1])
            elif m[0] == "start":
                self.log("sys", f"Doom starting inside her: E{m[1]}M{m[2]}, skill {m[3]}." + (" She plays. Call out ideas, F12 to take over." if self.who == "elya" else ""))
                self.boot(*m[1:])
            elif m[0] == "diary":
                if self.a.diary:
                    with open(self.a.diary, "a") as f:
                        f.write(json.dumps(dict(t=round(time.time()), read=m[1], move=m[2], said=m[3], ordered=m[4], health=self.now.get("health"), kills=self.now.get("kills"))) + "\n")
            elif m[0] == "aside":
                self.speak(aside(None if self.order_who == "FRIEND" else self.order_who.capitalize()))
            elif self.who == "elya" and self.on:
                self.act(*m[1:]) if m[0] == "act" else self.words(*m[1:])
        if self.let_go and self.game.n >= self.let_go[0] and time.time() >= self.let_go[1]:
            self.press("use", False)
            self.let_go = 0
        for k, t in list(self.guns):  # let go of weapon keys
            if time.time() - t > .12:
                self.doom.key(ord(k), False)
                self.guns.remove((k, t))
        while not self.inbox.empty():
            t, who, at = self.inbox.get()
            self.tell(t, who, at)
        for e in self.ears.poll() if self.ears else ():
            text, same = clean(e["text"]), re.sub(r"\W+", " ", e["text"]).strip().lower()
            if e["kind"] == "partial":
                if same and same == re.sub(r"\W+", " ", self.heard).strip().lower():
                    if e["t"] - self.heard_t > .22 and same != self.early[0] and len(same.split()) > 1:  # that was all of it
                        self.early = same, time.time()
                        self.tell(text, over=None)
                else:
                    self.heard, self.heard_t = text, e["t"]
            else:
                self.heard = ""
                if same and same == self.early[0]:
                    self.quick = self.early[1] - e["t_release"]
                elif text:
                    self.tell(text, over=e["t_release"])
                self.early = "", 0
        self.play_sounds()

    # ---- what one hears ----
    def play_sounds(self):
        v = self.voice.take() if self.voice else None
        if v and v[1] == self.line:
            a = radio(v[2]) if self.a.radio else v[2]
            self.lines.append(np.repeat(a[:, None], 2, 1))
        if self.lines and not self.listening() and time.time() > getattr(self, "mouth_free", 0):
            a = self.lines.popleft()
            self.mouth_free = time.time() + len(a) / RATE
            self.sub_t = max(self.sub_t, self.mouth_free + .6)
            if self.mouth:
                self.mouth.play(pygame.mixer.Sound(buffer=a.tobytes()))
            if self.air:
                self.air_line = self.air.play(a)
        while not self.game.sounds.empty():
            ch, vol, sep, data, kind = self.game.sounds.get()
            if kind:
                self.play_song(data if kind < 4 else b"")
                continue
            if len(data) < 48:
                continue
            key = hash(data)
            if key not in self.sfx:
                rate = struct.unpack_from("<H", data, 2)[0]
                x = np.frombuffer(data[24:-16], np.uint8).astype(np.float32) * 256 - 32768
                self.sfx[key] = np.interp(np.arange(0, len(x) - 1, rate / RATE), np.arange(len(x)), x).astype(np.float32)
            k = vol / 127 * (.08 if self.listening() else .35 if time.time() < getattr(self, "mouth_free", 0) else .75) * self.a.volume  # hush: the microphone hears it too
            s = np.stack([self.sfx[key] * k * min(1, (254 - sep) / 127), self.sfx[key] * k * min(1, sep / 127)], 1).astype(np.int16)
            if self.mouth:
                pygame.mixer.Channel(1 + ch % 8).play(pygame.mixer.Sound(buffer=s.tobytes()))
            if self.air:
                self.air.play(s)

        self.keep_playing()

    def play_song(self, data):
        """Doom asks for a song. The band needs a moment the first time; the game does not wait for it."""
        self.song_id = getattr(self, "song_id", 0) + 1
        self.song, me = None, self.song_id
        if self.mouth:
            pygame.mixer.Channel(10).fadeout(400)
        if self.air:
            self.air.music(None, 0)
        if not data.startswith(b"MThd") or not self.a.music:
            return

        def rehearse():
            try:
                from band import render
                a, loop = render(data, RATE)
            except Exception as e:
                return self.log("sys", f"[the band: {e}]")
            if me == self.song_id:
                self.song_new = a, loop
        threading.Thread(target=rehearse, daemon=True).start()

    def keep_playing(self):
        new, self.song_new = getattr(self, "song_new", None), None
        if new:
            a, loop = new
            self.song = [pygame.mixer.Sound(buffer=a[i:].tobytes()) for i in ((0, loop) if loop else (0, 0))] if self.mouth else [None, None]
            if self.mouth:
                pygame.mixer.Channel(10).play(self.song[0])
            if self.air:
                self.air.music(a, loop)
        if not getattr(self, "song", None):
            return
        want = self.a.music * (.12 if self.listening() else .45 if time.time() < getattr(self, "mouth_free", 0) else 1.)  # the band plays quieter while somebody speaks
        self.level = getattr(self, "level", 0) + (.3 if self.listening() else .06) * (want - getattr(self, "level", 0))
        if self.air:
            self.air.bed_gain = self.level
        if self.mouth:
            c = pygame.mixer.Channel(10)
            c.set_volume(self.level)
            if c.get_queue() is None and c.get_busy():
                c.queue(self.song[1])

    # ---- keys ----
    def handle(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return False
            if e.type in (pygame.KEYDOWN, pygame.KEYUP) and e.key == pygame.K_F8 and self.ears:
                if e.type == pygame.KEYDOWN and not self.ears.rec:
                    self.ears.open()
                    self.quiet()  # she hushes while you talk
                    self.heard, self.early = "", ("", 0)
                    if self.mind:
                        self.mind.hush = True
                elif e.type == pygame.KEYUP:
                    self.ears.close()
                continue
            if e.type == pygame.KEYDOWN and e.key == pygame.K_F12:
                self.swap()
                continue
            if e.type == pygame.KEYDOWN and e.key == pygame.K_F11 and self.mind:
                self.think = not self.think
                if not self.think:
                    self.set_goal("EXIT", "FIGHT")
                self.log("sys", "Her thinking is " + ("back on." if self.think else "off: just reflexes, told to reach the exit."))
                continue
            if self.typing is not None:
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        self.typing = "" if self.who == "elya" or not self.on else None
                    elif e.key == pygame.K_BACKSPACE:
                        self.typing = self.typing[:-1]
                    elif e.key == pygame.K_RETURN:
                        t, self.typing = self.typing.strip(), "" if self.who == "elya" or not self.on else None
                        if t and self.mind:
                            self.tell(t)
                    elif e.unicode and e.unicode.isprintable():
                        self.typing += e.unicode
                continue
            if e.type == pygame.KEYDOWN and e.key == pygame.K_t and self.mind:
                self.typing = ""
                for k in list(self.down):
                    self.press(k, False)
            elif self.on and self.who == "you":
                if e.type in (pygame.KEYDOWN, pygame.KEYUP):
                    k = KEYS.get(e.key) or (chr(e.key) if pygame.K_1 <= e.key <= pygame.K_7 else None)
                    if k:
                        self.press(k, e.type == pygame.KEYDOWN)
                elif e.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) and e.button == 1:
                    self.press("fire", e.type == pygame.MOUSEBUTTONDOWN)
        return True

    # ---- drawing ----
    def text(self, s, x, y, c=FG, f=None):
        k = (s, c, f)
        i = self.cache.get(k)
        if i is None:
            if len(self.cache) > 600:
                self.cache.clear()
            i = self.cache[k] = (f or self.font).render(s, True, c)
        self.screen.blit(i, (x, y))
        return i.get_width()

    def wrap(self, s, n):
        out, line = [], ""
        for w in s.replace("\n", " ").split(" "):
            if len(line) + len(w) + 1 > n and line:
                out.append(line)
                line = w
            else:
                line = f"{line} {w}" if line else w
        return out + [line]

    def rows(self, s):
        """Lines of a caption that fit over the game's picture."""
        out = [""]
        for w in s.replace("\n", " ").split():
            if self.subf.size(f"{out[-1]} {w}")[0] > W - 60 and out[-1]:
                out.append(w)
            else:
                out[-1] = f"{out[-1]} {w}".strip()
        return out

    def measure(self):
        t = time.time()
        if t - self.t_stat < .5 or not self.on:
            return
        with self.game.lock:
            h = np.frombuffer(self.doom.hits(), np.uint32).astype(np.int64)
            tok = self.doom.tokens
        f = max(1, self.game.n - self.f0)
        by = np.bincount(self.fn_of, weights=h, minlength=len(self.fn_names))
        self.top = [(self.fn_names[i], by[i] / f) for i in np.argsort(-by)[:4] if by[i]]
        self.stats = dict(tps=(tok - self.tok0) / (t - self.t_stat), fps=f / (t - self.t_stat))
        self.t_stat, self.tok0, self.f0 = t, tok, self.game.n

    def panel(self):
        s, x = self.screen, W + 12
        self.text("ONE MODEL" if self.a.fast else "ONE MODEL, ONE FILE", x, 8, GOLD, self.big)
        self.text("thinks   7 billion weights", x, 34, DIM)
        self.text(f"reflexes {self.doom.L.doom_reflex_size():,} weights, trained", x, 51, DIM)
        self.text(f"Doom     {len(self.doom.names):,} compiled experts", x, 68, DIM)
        g = self.gauge.now
        if g:
            y = H + 6
            self.text("RUNNING ON", x, y, GOLD)
            self.text(f"{g['cpu'][:20]:20} {g['cores']:4.1f} of {g['threads']}", x, y + 20)
            self.text(f"{'memory':20} {g['ram_gb']:4.1f} of {g['ram_total']:.0f} GB", x, y + 37)
            if "gpu" in g:
                self.text(f"{g['gpu'][:20]:20} {g['gpu_busy']:3.0f}% busy", x, y + 54)
                self.text(f"{'graphics memory':20} {g['gpu_gb']:4.1f} of {g['gpu_total']:.0f} GB", x, y + 71)
        if not self.on or not self.view:
            return
        st, (p, act, info, way) = self.stats, self.view
        self.text(f"{st['fps']:3.0f} fps   {st['tps'] / 1e6:.1f}M Doom tokens/s", x, 90)
        if self.mapimg:
            s.blit(self.mapimg, (x, 112))
            pts = [self.to_map(*q) for q in way if q != (0, 0)]
            pts = [(a + x, b + 112) for a, b in pts]
            if len(pts) > 1 and self.who == "elya":
                pygame.draw.lines(s, GOLD, False, pts, 2)
            me = self.to_map(info["x"], info["y"])
            pygame.draw.circle(s, GREEN, (me[0] + x, me[1] + 112), 4)
        y = 300
        self.text("REFLEXES  17 decisions/s", x, y, GOLD)
        if self.who == "elya":
            for i in range(13):
                h = int(34 * p[12 - i])
                pygame.draw.rect(s, GREEN if act[0] == 12 - i else (70, 60, 60), (x + i * 12, y + 58 - h, 10, h + 1))
            self.text("turn", x + 58, y + 62, DIM)
            for n, (lbl, on, bx) in enumerate((("fwd", act[1] == 2, 170), ("back", act[1] == 0, 170), ("left", act[2] == 0, 208), ("right", act[2] == 2, 208), ("FIRE", act[3], 254), ("use", act[4], 254))):
                self.text(lbl, x + bx, y + 22 + 20 * (n % 2), RED if on and lbl == "FIRE" else GREEN if on else (70, 64, 62))
        y = 388
        self.text("THINKING  in parallel" if self.think else "THINKING  switched off (F11)", x, y, GOLD)
        if self.who == "elya" and self.cmd["line"]:
            self.text(self.cmd["line"], x, y + 20 + 4 * (len(self.cmd["line"]) > 24), FG, self.big if len(self.cmd["line"]) <= 24 else self.font)
            avg = sum(self.took) / len(self.took) if self.took else 0
            self.text(f"decided in {self.cmd['took']:.2f}s (avg {avg:.2f}s)", x, y + 46, DIM)
            if self.quick is not None:
                self.text(f"last order: moved after {self.quick:.2f}s" if self.quick >= 0 else f"last order: moved {-self.quick:.1f}s before you let go", x, y + 63, GREEN)
        y = 476
        self.text("DOOM  tokens per picture", x, y, GOLD)
        m = max((v for _, v in self.top), default=1)
        for i, (n, v) in enumerate(self.top):
            pygame.draw.rect(s, (70, 30, 28), (x, y + 21 + i * 20, int(296 * (v / m) ** .5), 17))
            self.text(f"{n[:24]:24} {v:7,.0f}", x + 4, y + 21 + i * 20)

    def outlined(self, l, x, y, c):
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            self.text(l, x + dx, y + dy, (0, 0, 0), self.subf)
        self.text(l, x, y, c, self.subf)

    def draw(self):
        s, t = self.screen, time.time()
        s.fill(BG)
        if self.on and self.game.pic:
            s.blit(pygame.transform.scale(pygame.image.frombuffer(self.game.pic, (320, 200), "RGB"), (W, H)), (0, 0))
            if self.listening():
                for i, l in enumerate(self.rows("YOU: " + (self.heard or "..."))[-2:]):
                    self.outlined(l, 15, 11 + 32 * i, (255, 214, 120))
            elif self.order_t and t - self.order_t < 3.5 and self.said:
                for i, l in enumerate(self.rows(f"{self.said_who}: {self.said}")[:3]):
                    self.outlined(l, 15, 11 + 32 * i, (255, 255, 255))
            if self.sub and t < self.sub_t:
                ls = self.rows(self.sub)[-2:]
                for i, l in enumerate(ls):
                    self.outlined(l, (W - self.subf.size(l)[0]) // 2, 468 - 32 * len(ls) + i * 32, (255, 244, 214))
        elif not self.on:
            self.text("ELYA, WITH DOOM INSIDE", 330, 240, RED, self.big)
            self.text("ask her to run it" if self.mind else "", 400, 280, DIM)
            if self.mind and not self.mind.ready.is_set():
                self.text("the graphics card is full, see below" if self.mind.stuck else f"waking up her language layers... {100 * progress(self.brain):.0f}%", 330, 310, DIM)
        self.panel()
        pygame.draw.line(s, (60, 50, 50), (0, H), (W + PANEL, H))
        lines = []
        for who, x in list(self.chat)[-7:] + ([["elya", self.live]] if self.live and not self.live.lstrip().startswith(("<", "{")) else []):
            c = {"you": FG, "elya": GREEN, "sys": DIM}.get(who, GOLD)
            for i, l in enumerate(self.wrap(x, 100)):
                lines.append((({"you": "you: ", "elya": "Elya: ", "sys": "* "}.get(who, who + ": ") if i == 0 else "      ") + l, c))
        for i, (l, c) in enumerate(lines[-5:]):
            self.text(l, 12, H + 6 + i * 18, c)
        if self.listening():
            self.text("listening... let go of F8 when you're done", 12, H + 104, RED)
        elif self.typing is not None:
            self.text("> " + self.typing + ("_" if t % 1 < .5 else " "), 12, H + 104, GOLD)
        self.text(("hold F8 and talk, or type" if self.ears and self.ears.ok else "type, and press Enter    ") + "   F12 you play   F11 thinking" if self.who == "elya" else "F12 give her the controls  T talk", W - 474, H + 106, DIM)
        pygame.display.flip()
        if self.air or t - self.watched < 3:
            self.shot, self.shot_t = ((W + PANEL, H + CHAT), pygame.image.tobytes(s, "RGB")), t
            if self.air:
                self.air.pic = self.shot[1]

    def run(self):
        a, clock = self.a, pygame.time.Clock()
        signal.signal(signal.SIGTERM, lambda *_: pygame.event.post(pygame.event.Event(pygame.QUIT)))  # closed from outside: the recording is finished first
        self.view, self.map_id, self.mapimg, self.booted, self.level_t, self.toured = None, (1, 1), None, 0, 0, False
        if a.play:
            self.who, self.typing = "you", None
        if (a.record or a.say) and self.mind:
            while not self.mind.ready.wait(.1):
                if not self.handle():
                    os._exit(0)
                self.hear()
                self.draw()
            t = time.time()
            while self.voice and self.voice.ok and not self.voice.ready and time.time() - t < 40:
                time.sleep(.1)
        if a.record:
            self.air = OnAir(a.record, (W + PANEL, H + CHAT), RATE)
            print(f"on air since {self.air.t0:.3f}", flush=True)
        if a.play or a.elya or a.cmd is not None:
            self.boot(*a.map, a.skill, a.cmd)
        script = [(int(m[1] or 0), float(m[2]), m[4], m[3] or "you") if (m := re.match(r"@(?:E1M(\d)\+)?([\d.]+)(?:/(\w+))? (.*)", s)) else (0, 0, s, "you") for s in a.say or []]
        t0, shown = time.time(), 0
        while self.handle():
            if self.game.err:
                self.log("sys", "Doom stopped: " + self.game.err)
                self.game.err, self.on = None, False
                if self.who == "elya" and time.time() - self.booted > 20:  # the show goes on
                    self.boot(*self.map_id, getattr(self, "skill", 3))
            self.hear()
            if self.on:
                self.view = self.doom.view()
                self.read_report()
                self.ponder()
            self.measure()
            for x in script if self.mind and self.mind.ready.is_set() else ():
                if time.time() - t0 > x[1] if not x[0] else self.alive() and self.map_id[1] == x[0] and time.time() - self.level_t > x[1]:
                    self.tell(x[2], x[3])
                    script.remove(x)
                    break
            if self.game.n != shown or not self.on or time.time() % .1 < .02:
                shown = self.game.n
                self.draw()
            clock.tick(120)
            if a.seconds and time.time() - t0 > a.seconds:
                break
        self.game.quit = True
        self.game.go.set()
        if self.air:
            self.air.stop()
        if a.shot:
            pygame.image.save(self.screen, a.shot)
        if a.verbose:
            g, w = self.gauge, self.gauge.worst
            q = sorted(self.quicks)
            print(f"machine: {g.now}\nhighest: {w}, processor on average {g.sum / max(1, g.n):.2f} threads\norders to moves: {[round(x, 3) for x in q]}", flush=True)
        if self.voice:
            self.voice.close()
        if self.ears:
            self.ears.stop()
        os._exit(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.path.join(ROOT, "build", "elya-doom.gguf"))
    p.add_argument("--doom", help="take Doom from this file instead of the model file (testing)")
    p.add_argument("--reflex", help="use this reflex net instead of the one in the model file")
    p.add_argument("--play", action="store_true", help="you play, starting right away")
    p.add_argument("--elya", action="store_true", help="she plays, starting right away")
    p.add_argument("--fast", action="store_true", help="read her language layers from the chat model itself (ELYA_GGUF=path)")
    p.add_argument("--map", nargs=2, type=int, default=(1, 1), metavar=("E", "M"))
    p.add_argument("--linger", type=float, default=60, help="how many seconds she shows you around a level of her own before she makes for the exit; 0: straight on")
    p.add_argument("--skill", type=int, default=3, help="1 easiest to 5 nightmare; 3 is normal, 4 is hard")
    p.add_argument("--cmd", help="raw Doom command line, e.g. '-timedemo demo1'")
    p.add_argument("--mute", action="store_true", help="no language layers")
    p.add_argument("--quiet", action="store_true", help="no voice, subtitles only")
    p.add_argument("--volume", type=float, default=1., help="how loud Doom is, 0 to 1")
    p.add_argument("--music", type=float, default=.5, help="how loud the band is, 0 to 1")
    p.add_argument("--radio", action="store_true", help="her voice through a helmet radio (when her bigger self is on the air too)")
    p.add_argument("--port", type=int, default=PORT, help="where others on this computer can give her orders; 0: nowhere")
    p.add_argument("--say", action="append", help="say this to her; '@12 text' says it after 12 seconds, '@12/Nora text' as Nora, '@E1M4+12/Nora text' 12 seconds into the fourth level")
    p.add_argument("--record", help="save the window with all its sound, in real time, to this file (or send it to rtmp://...)")
    p.add_argument("--diary", help="keep what she read, chose and said in this file, one JSON line each, for training a model of our own; nothing is kept without it")
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument("--verbose", action="store_true", help="print the conversation")
    p.add_argument("--shot", help="save the last window image")
    App(p.parse_args()).run()
