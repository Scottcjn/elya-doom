"""The lab's own cast as Doom sprites, made from their full-body pictures.

Totally Not Skynet, red-eyed (zombieman) and in Friendly Mode (shotgun guy): fires toast; bursts into fluff and a puppy.
Boris (imp): throws newspapers; switches off like an old newsreel and leaves a film can.
The big toaster (barrel). AutomatedJanitor and his wet-floor sign (two sprite slots the shareware game never uses).
"""
import numpy as np
from PIL import Image, ImageDraw

from common import picture, shrink
from wad import patch, read_patch, to_palette, to_rgba

GLYPH = {"T": ("###", ".#.", ".#.", ".#.", ".#."), "N": ("#..#", "##.#", "#.##", "#..#", "#..#"), "S": ("###", "#..", "###", "..#", "###"),
         "W": ("#...#", "#...#", "#.#.#", "#.#.#", ".#.#."), "E": ("###", "#..", "##.", "#..", "###"), "O": ("###", "#.#", "#.#", "#.#", "###"),
         "U": ("#.#", "#.#", "#.#", "#.#", "###"), "R": ("##.", "#.#", "##.", "#.#", "#.#")}
PUPPY = """
....bbb.........
...bbbbbb....b..
..bbBwwwbb...bb.
..bBwwwwwb....bb
.bbBkwwkwbb...bb
.bb.wwwww.b..bb.
.b..wwkww....bb.
....wwrww.wwbbb.
.....wrw.wwwbbb.
....rrrrrwwwwbb.
...wwwywwwwwwwb.
...wwwwwwwwwwww.
...ww.wwwwww.ww.
...ww.ww..ww.ww.
..www.ww.www.ww.
"""
PUPCOL = {"b": 69, "B": 64, "w": 82, "k": 0, "r": 176, "y": 231}


def art(text, colours):
    r = [l for l in text.strip("\n").split("\n")]
    a = np.full((len(r), max(map(len, r))), -1)
    for y, l in enumerate(r):
        for x, c in enumerate(l):
            if c in colours:
                a[y, x] = colours[c]
    return a


def blit(a, b, x, y):
    """Lay picture b over a, cut off at the edges."""
    for j in range(b.shape[0]):
        for i in range(b.shape[1]):
            if b[j, i] >= 0 and 0 <= y + j < a.shape[0] and 0 <= x + i < a.shape[1]:
                a[y + j, x + i] = b[j, i]
    return a


def word(s, colour):
    a, at = np.full((5, sum(len(GLYPH[c][0]) + 1 for c in s) - 1), -1), 0
    for c in s:
        for y, l in enumerate(GLYPH[c]):
            for x, k in enumerate(l):
                if k == "#":
                    a[y, at + x] = colour
        at += len(GLYPH[c][0]) + 1
    return a


def outline(a, colour=0):
    """A dark rim, so that a small figure reads against any wall."""
    o = a.copy()
    s = a >= 0
    n = np.zeros_like(s)
    n[1:] |= s[:-1]
    n[:-1] |= s[1:]
    n[:, 1:] |= s[:, :-1]
    n[:, :-1] |= s[:, 1:]
    o[n & ~s] = colour
    return o


def pad(a, l, r, t=0, b=0):
    return np.pad(a, ((t, b), (l, r)), constant_values=-1)


def trim(a, left, top):
    ys, xs = np.nonzero(a >= 0)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return a[y0:y1, x0:x1], left - x0, top - y0


def lean(a, deg):
    """Tilt a figure about its feet."""
    h, w = a.shape
    o = np.full_like(a, -1)
    for y in range(h):
        s = int(round((h - y) * np.tan(np.radians(deg))))
        for x in range(w):
            if 0 <= x - s < w:
                o[y, x] = a[y, x - s]
    return o


def march(a, side, lift=3, legs=15):
    """Waddle: one leg up, the other down."""
    h, w = a.shape
    o = a.copy()
    m = w // 2
    cols = slice(0, m) if side < 0 else slice(m, w)
    o[h - legs:, cols] = -1
    o[h - legs - lift + 2:h - lift, cols] = a[h - legs + 2:h, cols]
    return o


TOASTER = art("""
...tt..tt....
..tTTttTTt...
..tTTttTTt...
.ooooooooooo.
oGGGGGGGGGGgo
oGrrGGGrrGGgk
oGrrGGGrrGGgo
oGGGGGGGGGGgo
ogggggggggggo
.o.o.....o.o.
""", {"t": 67, "T": 56, "o": 0, "G": 86, "g": 94, "r": 176, "k": 176})


class Cast:
    def __init__(self, wad):
        self.pal, self.wad = wad.pal, wad
        self.rng = np.random.default_rng(7)

    def ix(self, im):
        return to_palette(im, self.pal, skip=range(250, 256))

    # ---- Totally Not Skynet ----
    def tnsn(self, friendly):
        im = picture("tnsn")
        w, h = im.size
        cut = int(h * .150)
        head = im.crop((0, 0, w, cut))
        head = head.crop(head.getbbox())
        body = im.crop((0, int(h * .135), w, h))
        body = body.crop(body.getbbox())
        grey = lambda i: Image.merge("RGBA", [i.convert("L")] * 3 + [i.getchannel("A")])
        B = shrink(grey(body), 26, 36, 40, 1.0, 1.9)
        H = shrink(grey(head), 22, 24, 45, 1.0, 1.75)
        out = {}
        for rot, th in ((1, 0), (2, 45), (3, 90), (4, 135), (5, 180)):
            th = np.radians(th)
            k = .62 + .38 * abs(np.cos(th))
            b, hd = (self.ix(i.resize((max(8, int(i.width * k)), i.height), Image.LANCZOS)) for i in (B, H))
            a = np.full((60, 46), -1)
            cx = 23
            blit(a, b, cx - b.shape[1] // 2, 24)
            tag = np.full((11, 20), 4)
            tag[:3] = 201 if friendly else 176
            tag[1, 4:16:2] = 4
            if rot == 1:
                blit(tag, word("TNSN", 0), 1, 4)
            else:
                tag[5, 3:17:3], tag[7, 2:18:2] = 0, 0
            if np.cos(th) > .1:
                kt = max(.35, np.cos(th))
                t = tag[:, np.linspace(0, 19, int(20 * kt)).astype(int)]
                blit(a, t, int(cx - 6 * np.sin(th) - t.shape[1] / 2), 27)
            if np.cos(th) < -.1:  # the back of his head: plates and cables
                y, x = np.mgrid[0:hd.shape[0], 0:hd.shape[1]]
                hd = np.where(hd >= 0, np.where(x % 5 == 2, 109, np.where(y % 6 == 3, 107, 98 + (x + y) % 3)), -1)
            blit(a, hd, cx - hd.shape[1] // 2, 2)
            R = hd.shape[1] / 2 - 1.5
            for s_ in (-1, 1):  # eyes, further round as he turns
                q = th + s_ * .5
                if np.cos(q) > .08:
                    n = 4 if np.cos(q) > .6 else 3
                    x = int(round(cx - R * np.sin(q) - n / 2 + (.5 if n == 4 else 0)))
                    a[12:17, max(0, x - 1):x + n + 1] = np.where(a[12:17, max(0, x - 1):x + n + 1] >= 0, 106, -1)
                    if friendly:  # ^ ^
                        a[13, x + 1:x + n - 1], a[14, x:x + n], a[15, x], a[15, x + n - 1] = 193, 194, 194, 194
                    else:
                        a[13:16, x:x + n], a[14, x + 1:x + n - 1] = 176, 231
            if np.cos(th) > .5:
                m = int(round(cx - 8 * np.sin(th)))
                if friendly:  # and a smile
                    a[20, m - 4], a[21, m - 3], a[22, m - 2:m + 3], a[21, m + 3], a[20, m + 4] = 194, 194, 194, 194, 194
                else:
                    a[21, m - 3:m + 4] = 106
                    a[21, m - 2:m + 3:2] = 84
                a[4:6, m - 4:m + 5], a[6:10, m - 4:m + 5] = 201 if friendly else 176, 4  # his forehead says so too
                a[7, m - 2:m + 3:2], a[8, m - 3:m + 4:3] = 0, 0
            if friendly:
                fl = art("""
..yy..
.yyyy.
yyooyy
yyooyy
.yyyy.
..yy..
""", {"y": 231, "o": 216})
                blit(a, fl, int(cx + 5 - 5 * np.sin(th)), 0)
            out[rot] = a, th
        self.figure = out
        F = {}
        for rot, (a, th) in out.items():
            name = {1: "1", 2: "28", 3: "37", 4: "46", 5: "5"}[rot]
            def full(f, base, t_y, toast=None, flash=False):
                g = base.copy()
                if np.cos(th) > -.1:
                    tx = int(23 - 9 * np.sin(th) - 6)
                    blit(g, TOASTER, tx, t_y)
                    if flash:
                        for dx, dy, c in ((-1, 0, 231), (0, -1, 160), (1, 0, 231), (0, 1, 216), (0, 0, 4), (-2, 1, 216), (2, -1, 216)):
                            blit(g, np.full((3, 3), c), tx + 5 + 3 * dx, t_y - 3 + 3 * dy)
                        blit(g, TOASTER[:3, 2:10], tx + 3, t_y - 12)
                self.add(F, f, name, outline(pad(g, 1, 1, 1, 1)), 24, 57)
            full("A", march(a, -1), 38)
            full("B", lean(a, 3), 39)
            full("C", march(a, 1), 38)
            full("D", lean(a, -3), 39)
            full("E", a, 33)
            full("F", a, 33, flash=True)
            g = a.copy()
            if rot == 1:  # ow
                for x in (15, 24):
                    g[12:17, x:x + 6] = 106
                    blit(g, art("k.k\n.k.\nk.k", {"k": 231}), x + 2, 13)
            g = lean(g, 9)
            self.add(F, "G", name, outline(pad(g, 1, 1, 1, 1)), 24, 57)
        front = out[1][0]
        flash = np.where(front >= 0, 4, -1)
        self.add(F, "H", "0", outline(pad(flash, 1, 1, 1, 1), 231), 24, 57)
        for f, r, sink in (("I", 15, 8), ("J", 21, 14), ("K", 17, 30)):
            a = np.full((60, 60), -1)
            if f != "K":
                blit(a, front[:, :], 7, sink)
                a[60 - 3:] = -1
            self.fluff(a, 30, 34 if f != "K" else 46, r, 30 if f != "J" else 46)
            if f == "K":
                blit(a, art(PUPPY, PUPCOL), 22, 36)
            self.add(F, f, "0", a, 30, 57)
        a = np.full((22, 52), -1)
        self.fluff(a, 26, 17, 17, 26, flat=.28)
        blit(a, art(PUPPY, PUPCOL), 19, 1)
        self.add(F, "L", "0", a, 26, 18)
        n = "MNOPQRSTU"
        for i, f in enumerate(n):  # blown up: the same, with toast
            src = "HIJJKKKLL"[i]
            q, l, t = read_patch(F[src + "0"])
            q = pad(q, 6, 6, 8, 0)
            if 0 < i < 7:
                for _ in range(5):
                    blit(q, TOASTER[:3, 2:6], int(self.rng.integers(0, q.shape[1] - 4)), int(self.rng.integers(0, max(1, q.shape[0] - 6))))
            self.add(F, f, "0", q, l + 6, t + 8)
        return F

    def add(self, F, frame, rots, a, left, top):
        key = frame + rots[0] + (frame + rots[1] if len(rots) > 1 else "")
        F[key] = patch(*trim(a, left, top))

    def fluff(self, a, cx, cy, r, n, flat=1.):
        """A cloud of stuffing."""
        h, w = a.shape
        for _ in range(n):
            t, d = self.rng.uniform(0, 2 * np.pi), r * self.rng.uniform(0, 1) ** .6
            x, y, q = cx + d * np.cos(t), cy + d * np.sin(t) * flat, self.rng.uniform(2.2, 5.2)
            for j in range(int(y - q), int(y + q) + 1):
                for i in range(int(x - q), int(x + q) + 1):
                    e = ((i - x) ** 2 + (j - y) ** 2) / q ** 2
                    if 0 <= j < h and 0 <= i < w and e < 1:
                        lit = (i - x) * .5 + (j - y) * .9
                        a[j, i] = 4 if lit < -q * .2 else 81 if lit < q * .35 else 86 if lit < q * .7 else 90

    # ---- Boris ----
    def boris(self):
        im = picture("boris")
        w, h = im.size
        cut = int(h * .185)
        head = im.crop((0, 0, w, cut))
        head = head.crop(head.getbbox())
        body = im.crop((0, int(h * .172), w, h))
        body = body.crop(body.getbbox())
        B, H = shrink(body, 24, 36, 130, 1.25, 1.5), shrink(head, 22, 25, 130, 1.25, 1.12)
        F, paper = {}, self.paper()
        front = None
        for rot, th in ((1, 0), (2, 45), (3, 90), (4, 135), (5, 180)):
            th = np.radians(th)
            k = .7 + .3 * abs(np.cos(th))
            g_ = lambda i: to_palette(i.resize((max(8, int(i.width * k)), i.height), Image.LANCZOS), self.pal, skip=[i for i in range(256) if not (80 <= i < 112 or i in (0, 4, 3, 5, 6, 7, 8))])
            b, hd = g_(B), g_(H)
            if np.cos(th) < 0:  # from behind: fur
                hd[8:19] = np.where(hd[8:19] >= 0, 96 + self.rng.integers(0, 6, hd[8:19].shape), -1)
            elif rot > 1:  # turning: the face slides round
                s = int(6 * np.sin(th))
                hd[7:20] = np.where(hd[7:20] >= 0, np.roll(hd, -s, 1)[7:20], -1)
                hd[7:20][(hd[7:20] < 0) & (g_(H)[7:20] >= 0)] = 98
            a = np.full((60, 46), -1)
            blit(a, b, 23 - b.shape[1] // 2, 24)
            blit(a, hd, 23 - hd.shape[1] // 2, 1)
            name = {1: "1", 2: "28", 3: "37", 4: "46", 5: "5"}[rot]
            fin = lambda g: outline(pad(g, 1, 1, 1, 1))
            for f, g in (("A", march(a, -1, 2, 9)), ("B", lean(a, 3)), ("C", march(a, 1, 2, 9)), ("D", lean(a, -3))):
                self.add(F, f, name, fin(g), 24, 57)
            for f, dx, dy, lean_ in (("E", 9, 14, -4), ("F", 12, 2, -8), ("G", -14, 20, 7)):
                g = lean(a, lean_)
                blit(g, paper[0], 23 + dx - 7, dy)
                self.add(F, f, name, fin(g), 24, 57)
            self.add(F, "H", name, fin(lean(a, 10)), 24, 57)
            if rot == 1:
                front = a
        # switched off: brighter, flatter, a line, a dot; what is left is a film can
        white = np.where(front >= 0, np.maximum(front - 12, 80), -1)
        self.add(F, "I", "0", white, 23, 56)
        for f, hh, c in (("J", 26, 81), ("K", 7, 4), ("L", 2, 4)):
            ys = np.linspace(0, 59, hh).astype(int)
            q = np.where(front[ys] >= 0, c if hh < 20 else np.maximum(front[ys] - 20, 80), -1)
            if hh < 10:
                q = np.where(np.arange(46)[None] % 1 == 0, np.where((abs(np.arange(46) - 23) < (22 if hh > 3 else 9))[None], 4, -1), -1).repeat(hh, 0)
            self.add(F, f, "0", q, 23, 30 + hh // 2)
        reel = Image.new("RGBA", (30, 13))
        d = ImageDraw.Draw(reel)
        d.ellipse((0, 1, 29, 12), fill=(70, 70, 70, 255), outline=(0, 0, 0, 255))
        d.ellipse((1, 0, 28, 10), fill=(170, 170, 170, 255), outline=(40, 40, 40, 255))
        for x, y in ((6, 3), (19, 3), (12, 1), (12, 6)):
            d.ellipse((x, y, x + 5, y + 2), fill=(30, 30, 30, 255))
        r = np.pad(self.ix(reel), ((0, 0), (0, 14)), constant_values=-1)
        for x in range(28, 44):  # a tail of film
            y = int(8 + 3 * np.sin(x / 2.6))
            r[y:y + 3, x] = 5
            r[y + 1, x] = 85 if x % 3 else 5
        self.add(F, "M", "0", r, 20, 10)
        for i, f in enumerate("NOPQRSTU"):
            F[f + "0"] = F["IJJKKLLM"[i] + "0"]
        return F

    def paper(self):
        """THE NEWS, rolled up."""
        im = Image.new("RGBA", (15, 6))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 14, 5), fill=(226, 220, 205, 255), outline=(60, 55, 50, 255))
        d.line((2, 2, 12, 2), fill=(90, 85, 80, 255))
        d.line((3, 3, 11, 3), fill=(150, 145, 135, 255))
        d.rectangle((6, 0, 8, 5), fill=(190, 40, 35, 255))
        b = im.resize((60, 24), 0)
        return [self.ix(b.rotate(t, expand=True, resample=0).resize((s, s2), Image.BOX)) for t, s, s2 in ((0, 15, 6), (45, 14, 14), (90, 6, 15), (135, 14, 14))]

    def paper_flying(self):
        p = self.paper()
        F = {}
        for f, q in (("A", p[1]), ("B", p[3])):
            F[f + "0"] = patch(q, q.shape[1] // 2, q.shape[0] // 2)
        for f, r, n in (("C", 8, 14), ("D", 15, 20), ("E", 21, 16)):  # pages everywhere
            a = np.full((48, 48), -1)
            for _ in range(n):
                t, d = self.rng.uniform(0, 6.28), r * self.rng.uniform(.2, 1)
                w, h = int(self.rng.integers(3, 8)), int(self.rng.integers(3, 7))
                pg = np.full((h, w), 81 + int(self.rng.integers(0, 5)))
                pg[1::2, 1:-1] = 93
                blit(a, pg, int(24 + d * np.cos(t) - w / 2), int(24 + d * np.sin(t) - h / 2))
            F[f + "0"] = patch(*trim(a, 24, 24))
        return F

    # ---- the toaster that goes off, sparks, the janitor ----
    def toaster(self):
        def big(pop, hot=0):
            im = Image.new("RGBA", (31, 36))
            d = ImageDraw.Draw(im)
            for x in (6, 17):
                d.rounded_rectangle((x, 9 - pop, x + 9, 22), 3, fill=(200, 140, 75, 255), outline=(110, 65, 25, 255))
                d.rectangle((x + 2, 12 - pop, x + 7, 18), fill=(232, 184, 120, 255))
            c = [(190, 195, 200), (235, 150, 90), (255, 110, 50)][hot]
            d.rounded_rectangle((1, 14, 29, 33), 5, fill=c + (255,), outline=(20, 20, 20, 255))
            d.rectangle((3, 18, 5, 29), fill=tuple(min(255, v + 45) for v in c) + (255,))
            d.rectangle((25, 18, 27, 29), fill=tuple(v * 2 // 3 for v in c) + (255,))
            for x in (8, 19):
                d.ellipse((x, 19, x + 4, 23), fill=(220, 0, 0, 255), outline=(60, 0, 0, 255))
            d.line((11, 28, 14, 29, 17, 29, 20, 28), fill=(20, 20, 20, 255))
            d.rectangle((4, 33, 8, 35), fill=(20, 20, 20, 255))
            d.rectangle((22, 33, 26, 35), fill=(20, 20, 20, 255))
            return self.ix(im)
        a, b = big(0), big(3)
        F = {"A0": patch(a, 15, 32), "B0": patch(b, 15, 32)}
        X = {"A0": patch(big(5, 1), 15, 32), "B0": patch(big(8, 2), 15, 32)}
        for f in "CDE":  # id's own fireball, with breakfast in it
            q, l, t = read_patch(self.wad["BEXP" + f + "0"])
            q = q.copy()
            for _ in range(7):
                s = self.rng.integers(0, 2)
                blit(q, TOASTER[:3, 2:6], int(self.rng.integers(0, q.shape[1] - 4)), int(self.rng.integers(0, q.shape[0] - 4)))
            X[f + "0"] = patch(q, l, t)
        return F, X

    def sparks(self):
        F = {}
        for f, n, r in (("A", 6, 2), ("B", 9, 4), ("C", 12, 6)):
            a = np.full((14, 14), -1)
            for _ in range(n):
                t, d = self.rng.uniform(0, 6.28), r * self.rng.uniform(.3, 1)
                x, y = int(7 + d * np.cos(t)), int(7 + d * np.sin(t))
                a[y, x] = [4, 231, 160, 81][int(self.rng.integers(0, 4))]
            F[f + "0"] = patch(*trim(a, 7, 7))
        return F

    def janitor(self):
        im = picture("janitor")
        q = np.asarray(shrink(im, 36, 54, 55, 1.05, 1.25)).astype(int)
        blue = (q[..., 2] > q[..., 0] + 6) & (q[..., 3] > 128) & (np.arange(54)[:, None] > 15) & (np.arange(54)[:, None] < 38)
        a = self.ix(q.astype(np.uint8))
        navy = np.array([204, 205, 206, 207, 240, 241, 242, 243, 244])
        a[blue] = navy[np.clip((95 - q[..., :3].mean(-1)) / 9, 0, 8).astype(int)][blue]
        a = pad(a, 8, 8, 2, 0)
        h, w = a.shape
        F = {}

        def mop(g, dx, dust):
            """Only the broom's foot swings; the rest of him is steady."""
            o = g.copy()
            y0, x0 = h - 17, 8 + 20
            part = o[y0:, x0:].copy()
            straw = np.isin(part, list(range(160, 168)) + list(range(208, 224)) + list(range(232, 236)) + [56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 248, 249]) & (np.arange(part.shape[1])[None] > 4)
            o[y0:, x0:][straw] = -1
            for j, i in zip(*np.nonzero(straw)):
                k = x0 + i + int(round(dx * (j + 3) / 17))
                if 0 <= k < w:
                    o[y0 + j, k] = part[j, i]
            if dust:
                for _ in range(9):
                    o[h - 1 - int(self.rng.integers(0, 5)), min(w - 1, x0 + 12 + dx + int(self.rng.integers(-3, 6)))] = 88 + int(self.rng.integers(0, 6))
            return o
        eyes = [(j, i) for j in range(6, 22) for i in range(w) if a[j, i] in (224, 225, 226, 227, 228, 160, 4, 168, 208, 249, 161, 80, 209)]
        for f, g in (("A", march(a, -1, 2, 12)), ("B", lean(a, 2)), ("C", march(a, 1, 2, 12)), ("D", lean(a, -2)), ("E", mop(a, -8, 1)), ("F", mop(a, -2, 0)), ("G", mop(a, 4, 1))):
            q = outline(pad(g, 1, 1, 1, 1))
            F[f + "0"] = patch(*trim(q, 9 + 18, h - 1))
        return F

    def sign(self):
        im = Image.new("RGBA", (19, 24))
        d = ImageDraw.Draw(im)
        d.polygon(((4, 0), (14, 0), (18, 23), (0, 23)), fill=(250, 210, 30, 255), outline=(40, 30, 0, 255))
        d.line((2, 23, 5, 18, 13, 18, 16, 23), fill=(40, 30, 0, 255))
        a = self.ix(im)
        blit(a, word("WET", 0), 3, 4)
        blit(a, art("..k..\nk.kk.\n.kkkk\n.k..k", {"k": 176}), 7, 12)
        sit = outline(pad(art(PUPPY, PUPCOL), 1, 1, 1, 1))
        wag = PUPPY.strip("\n").split("\n")
        wag = "\n".join([l[:12].ljust(12) + l[12:].ljust(4)[::-1] if 1 <= i <= 5 else l for i, l in enumerate(wag)])
        run = art(PUPPY, PUPCOL)
        r1, r2 = run.copy(), run.copy()
        r1[-3:], r2[-3:] = -1, -1
        for a_, legs in ((r1, (2, 7, 10, 14)), (r2, (4, 5, 12, 12))):
            for x in legs:
                a_[-3:-1, x:x + 2] = 82
        F = {"A0": patch(a, 9, 21)}
        for f, q in (("B", sit), ("C", outline(pad(art(wag, PUPCOL), 1, 1, 1, 1))), ("D", outline(pad(r1, 1, 1, 0, 2))), ("E", outline(pad(r2, 1, 1, 2, 0)))):
            F[f + "0"] = patch(q, q.shape[1] // 2, q.shape[0] - 1)
        return F


    # ---- Boris's sign, the little agents' toys, a mopped floor ----
    def lab_things(self):
        im = Image.new("RGBA", (24, 34))
        d = ImageDraw.Draw(im)
        d.rectangle((11, 12, 12, 33), fill=(120, 85, 45, 255), outline=(60, 40, 20, 255))
        d.rectangle((0, 1, 23, 12), fill=(245, 240, 225, 255), outline=(60, 40, 20, 255))
        ours = blit(self.ix(im), word("OURS", 178), 4, 4)
        unicorn = art("""
........y..
.......y...
..pp.www...
.pbpwwkw...
.pbbwwwwww.
...pbwwwrw.
wwwwpwww...
wwwwwwww...
wwwwwwww...
ww.ww.ww...
pp.pp.pp...
""", {"y": 231, "w": 81, "p": 171, "b": 196, "k": 0, "r": 173})
        bot = art("""
....r....
....k....
.ccccccc.
.cyycyyc.
.cyycyyc.
.ccccccc.
..kkkkk..
r.ccccc.r
rrcrgcccr
..ccccc..
..c...c..
.kk...kk.
""", {"r": 176, "k": 0, "c": 196, "y": 231, "g": 112})
        blocks = art("""
....rrrrr...
....r444r...
....rr4rr...
....r444r...
....rrrrr...
bbbbb.yyyyyy
b4bbb.y44yyy
b444b.y4y4yy
b4b4b.y44yyy
bbbbb.yyyyyy
""", {"r": 178, "4": 4, "b": 200, "y": 231})
        im = Image.new("RGBA", (84, 17))
        d = ImageDraw.Draw(im)
        d.ellipse((0, 2, 83, 16), fill=(214, 176, 60, 255))
        d.ellipse((8, 3, 60, 11), fill=(236, 206, 110, 255))
        d.arc((12, 3, 50, 10), 180, 290, fill=(255, 252, 225, 255), width=2)
        for x, y in ((66, 7), (72, 10), (30, 13), (52, 12)):
            d.ellipse((x, y, x + 3, y + 2), outline=(255, 252, 225, 255))
        pool = self.ix(im)
        F = {"A0": patch(ours, 12, 32), "E0": patch(pool, 42, 11)}
        for f, q in (("B", unicorn), ("C", bot), ("D", blocks)):
            q = outline(pad(q, 1, 1, 1, 1))
            F[f + "0"] = patch(q, q.shape[1] // 2, q.shape[0] - 1)
        return F

    # ---- what lies about: spills for the janitor instead of bodies ----
    def spills(self):
        def puddle(d, box, c, light):
            d.ellipse(box, fill=c)
            x0, y0, x1, y1 = box
            d.arc((x0 + 4, y0 + 1, x1 - 6, y1 - 2), 190, 300, fill=light)
        im = Image.new("RGBA", (50, 20))
        d = ImageDraw.Draw(im)
        puddle(d, (14, 9, 49, 19), (40, 90, 200, 255), (170, 200, 255, 255))
        d.polygon(((3, 4), (17, 7), (17, 16), (3, 19)), fill=(240, 200, 30, 255), outline=(50, 40, 0, 255))
        d.ellipse((13, 6, 20, 17), fill=(120, 95, 10, 255), outline=(50, 40, 0, 255))
        d.arc((0, 5, 12, 19), 90, 270, fill=(90, 90, 90, 255))
        bucket = self.ix(im)
        im = Image.new("RGBA", (44, 13))
        d = ImageDraw.Draw(im)
        puddle(d, (0, 2, 43, 12), (200, 150, 40, 255), (255, 230, 140, 255))
        pine = blit(self.ix(im), art("""
..www..
..ggg..
.gyyyg.
.gyyyg.
.gwwwg.
.gyyyg.
.ggggg.
""", {"w": 4, "g": 117, "y": 162}), 18, 1)
        return bucket, pine

    def hands(self, prefix, sleeve):
        """Her hands on the guns, and her blue sleeves."""
        F = {}
        for name, l in self.wad.lumps:
            if not name.startswith(prefix) or name in ("S_START",):
                continue
            a, lo, to = read_patch(l)
            o = a.copy()
            skin = ((a >= 48) & (a < 80)) | ((a >= 128) & (a < 144)) | ((a >= 16) & (a < 48)) | ((a >= 236) & (a < 240)) | (a == 1) | (a == 2) | ((a >= 144) & (a < 152))
            k = np.full(256, -1)
            k[48:80] = [48, 48, 48, 49, 49, 50, 50, 51, 51, 52, 52, 53, 53, 54, 55, 55, 56, 57, 58, 58, 59, 60, 61, 61, 62, 63, 64, 65, 67, 69, 71, 74]
            m = (a >= 48) & (a < 80)
            o[m] = k[a[m]]
            if sleeve:
                h = a.shape[0]
                y = np.arange(h)[:, None] + np.zeros_like(a)
                navy = np.array([203, 204, 205, 206, 207, 240, 241, 242])
                s = m & (y > h - sleeve)
                o[s] = navy[np.clip((a[s] - 56) // 3, 0, 7)]
                cuff = m & (y <= h - sleeve) & (y > h - sleeve - 3)
                o[cuff] = np.where(a[cuff] > 68, 88, 81)
            F[name[4:]] = patch(o, lo, to)
        return F


def soften(wad, by=.5):
    """The red flash when she is hit, and the yellow one for things picked up: half as strong."""
    p = np.frombuffer(wad["PLAYPAL"], np.uint8).reshape(-1, 256, 3).astype(float)
    q = p[0] + (p - p[0]) * np.where(np.arange(len(p)) < 13, by, 1)[:, None, None]
    wad.put("PLAYPAL", np.clip(np.round(q), 0, 255).astype(np.uint8).tobytes())


def install(wad):
    c = Cast(wad)
    bucket, pine = c.spills()
    for n, l in list(wad.lumps):  # the bodies id left lying around, and what spills from them
        if n in ("PLAYN0", "PLAYW0", "POL5A0"):
            q = bucket if n == "PLAYN0" else pine
            wad.put(n, patch(q, q.shape[1] // 2, q.shape[0] - 4))
    for prefix, sleeve in (("PISG", 0), ("PUNG", 0)):
        wad.sprites(prefix, c.hands(prefix, sleeve))
    soften(wad)
    wad.sprites("POSS", c.tnsn(False))
    wad.sprites("SPOS", c.tnsn(True))
    wad.sprites("TROO", c.boris())
    wad.sprites("BAL1", c.paper_flying())
    a, x = c.toaster()
    wad.sprites("BAR1", a)
    wad.sprites("BEXP", x)
    wad.sprites("BLUD", c.sparks())
    wad.sprites("KEEN", c.janitor())
    wad.sprites("SSWV", c.sign())
    wad.sprites("VILE", c.lab_things())
