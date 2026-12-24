"""Elya's face for the status bar, in place of Doom guy's: 42 small pictures.

No blood. The worse her health, the worse her hair: from composed to blown up like a cartoon, soot and all.
"""
import numpy as np
from PIL import Image

from common import picture, shrink
from wad import patch

W, H = 33, 31
SKIN = [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 69, 71, 73, 75]
HAIR = [216, 217, 218, 220, 222, 232, 232, 233, 233, 234, 234, 235, 167, 235, 71, 73, 75, 76, 77, 78, 79, 239, 1, 2]
DARK, LASH, BROW, WHITE, IRIS, SHINE = 2, 1, 74, 81, 123, 4
LIP, LIP2, MOUTH, TOOTH = 25, 21, 44, 80


class Face:
    def __init__(self):
        s = np.asarray(shrink(picture("elya_face").crop((107, 42, 388, 306)), W, H, 60, 1.0, .95)).astype(float)
        r, g, b, al = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
        lum = .3 * r + .59 * g + .11 * b
        y, x = np.mgrid[0:H, 0:W]
        # the face: an egg from the hairline to the chin, and the neck under it
        egg = ((x - 15.6) / 7.9) ** 2 + ((y - 17.2) / np.where(y < 17, 11.2, 12.4)) ** 2 < 1
        neck = (y > 27) & (abs(x - 15.6) < 5)
        self.skin = (egg | neck) & ~((y < 8) & (lum < 120))
        a = np.full((H, W), -1)
        k = np.clip((235 - lum) / 135, 0, .999) ** .85 * 19
        a[self.skin] = np.array(SKIN)[k.astype(int)][self.skin]
        hl = np.clip(lum * 1.15 + 22, 0, 235)
        k = np.clip((205 - hl) / 185, 0, .999) ** .8 * len(HAIR)
        hair = ~self.skin & (al > 110) & (g < r + 8)
        a[hair] = np.array(HAIR)[k.astype(int)][hair]
        dress = ~self.skin & (al > 110) & (g >= r + 8)
        a[dress] = 243
        # take her own features off, so that they can be drawn for every mood
        for (x0, x1, y0, y1) in ((8, 13, 13, 18), (17, 23, 13, 18), (11, 20, 24, 27)):
            for yy in range(y0, y1):
                for xx in range(x0, x1):
                    if self.skin[yy, xx]:
                        a[yy, xx] = SKIN[4 if xx > 13 else 7]
        a[27, 13:18] = SKIN[9]
        self.base, self.hair = a, hair

    def eyes(self, a, look=0, open_=2, glow=False, by=0):
        if by:  # head turned: both eyes move over, the far one is mostly behind the nose
            near, far = (17 + by, 10 + by) if by < 0 else (10 + by, 18 + by)
            for x0, n in ((near, 4), (far, 3)):
                a[15, x0:x0 + n] = LASH
                a[16:18, x0:x0 + n] = WHITE
                i = x0 if by < 0 else x0 + n - 2
                a[16:18, i:i + 2], a[16, i], a[17, i + 1] = IRIS, 101, DARK
                a[18, x0:x0 + n] = SKIN[11]
            return
        for x0 in (9, 18):
            a[15, x0:x0 + 4] = LASH if open_ else SKIN[8]
            if open_ == 0:  # shut: only the lashes
                a[17, x0:x0 + 4] = LASH
                continue
            rows = {1: [16], 2: [16, 17], 3: [15, 16, 17]}[open_]
            if open_ == 3:
                a[14, x0:x0 + 4] = LASH
            for y in rows:
                a[y, x0:x0 + 4] = 160 if glow else WHITE
                i = x0 + 1 + look
                a[y, i:i + 2] = 161 if glow else IRIS
            if not glow:
                a[rows[0], x0 + 1 + look] = 101
                a[rows[-1], x0 + 2 + look] = DARK
            else:
                a[rows[0], x0 + 1:x0 + 3] = SHINE
            a[rows[-1] + 1, x0:x0 + 4] = SKIN[11]

    def brows(self, a, kind, by=0):
        L = {"calm": ((8, 14), (9, 13), (10, 13), (11, 13), (12, 13)), "up": ((8, 13), (9, 12), (10, 11), (11, 11), (12, 12)),
             "stern": ((8, 12), (9, 13), (10, 13), (11, 14), (12, 14)), "worry": ((8, 14), (9, 14), (10, 13), (11, 12), (12, 12))}
        R = {k: [(31 - x, y) for x, y in v] for k, v in L.items()}
        l, r = ("calm", "up") if kind == "cheeky" else (kind, kind)
        for x, y in list(L[l]) + list(R[r]):
            if self.skin[y, x + by]:
                a[y, x + by] = BROW

    def mouth(self, a, kind, by=0):
        if by:
            b = np.full_like(a, -1)
            self.mouth(b, kind)
            b = np.roll(b, by, 1)
            a[b >= 0] = b[b >= 0]
            return
        if kind == "calm":
            a[25, 13:19], a[26, 14:18] = LIP, LIP2
            a[25, 13], a[25, 18] = 66, 66
        elif kind == "smile":
            a[25, 13:19], a[26, 14:18] = LIP, LIP2
            a[24, 12], a[24, 19] = 66, 66
        elif kind == "grin":
            a[24, 11:21], a[25, 12:20], a[26, 13:19] = LIP, TOOTH, LIP
            a[23, 11], a[23, 20] = 66, 66
            a[25, 12], a[25, 19] = LIP, LIP
        elif kind == "oh":
            a[24, 14:18], a[25, 13:19], a[26, 13:19], a[27, 14:18] = LIP, MOUTH, MOUTH, LIP2
            a[25:27, 13], a[25:27, 18] = LIP, LIP
        elif kind == "grit":
            a[24, 13:19], a[25, 13:19], a[26, 13:19] = LIP, TOOTH, LIP
            a[25, [12, 19]] = 66
            a[25, [14, 16]] = 88
        elif kind == "wobble":
            a[25, [13, 15, 17]] = LIP
            a[26, [14, 16, 18]] = LIP
        elif kind == "sleep":
            a[25, 14:18] = 66

    def turn(self, a, by):
        """The head turned a little: what is in the middle of the face moves, its edge stays."""
        o = a.copy()
        for y in range(6, H):
            xs = np.nonzero(self.skin[y])[0]
            if len(xs) < 4:
                continue
            l, r = xs[0], xs[-1]
            m, h = (l + r) / 2, (r - l) / 2 + .01
            for x in range(l, r + 1):
                src = x - by * (1 - ((x - m) / h) ** 2)
                o[y, x] = a[y, int(np.clip(round(src), l, r))]
        return o

    def wear(self, a, stage, seed=5):
        """What the day has done to her hair. 0 = nothing, 4 = everything."""
        rng = np.random.default_rng(seed)
        top = {x: min([y for y in range(H) if self.base[y, x] >= 0] or [H]) for x in range(W)}
        def strand(x, y, dx, dy, n, bend=0.):
            c = HAIR[int(rng.integers(2, 11))]
            for i in range(n):
                xi, yi = int(round(x)), int(round(y))
                if 0 <= xi < W and 0 <= yi < H:
                    a[yi, xi] = c
                x, y, dx = x + dx, y + dy, dx + bend
        if stage >= 1:  # one lock has come loose
            strand(13, 5, -.25, 1, 7, -.03)
        if stage >= 2:
            strand(19, 5, .3, 1, 10, -.02)
            strand(12, 5, -.35, 1, 10, .02)
            for x, d in ((8, -.7), (24, .6), (14, -.2)):
                strand(x, top[x], d, -1, 3)
        if stage >= 3:
            for x in range(5, 29, 2):
                strand(x, top[x] + 1, np.clip((x - 15.6) / 11 + rng.uniform(-.2, .2), -1, 1), -1, int(rng.integers(3, 5)))
            for y in range(11, 29, 3):
                strand(4, y, -1, rng.uniform(-.7, .2), 3)
                strand(28, y, 1, rng.uniform(-.7, .2), 3)
        if stage >= 4:
            for x in range(4, 30):
                strand(x, top[x] + 1, np.clip((x - 15.6) / 12, -1, 1), -1, int(rng.integers(3, 9)), rng.uniform(-.05, .05))
            for y in range(9, 30, 2):
                strand(4, y, -1, (y - 26) / 20, 5)
                strand(28, y, 1, (y - 26) / 20, 5)
            strand(16, 5, .2, 1, 12, -.03)
        if stage >= 2:  # soot
            spots = {2: [(20, 21, 3)], 3: [(20, 21, 4), (10, 22, 3), (14, 9, 3)], 4: [(20, 21, 5), (10, 21, 5), (14, 9, 6), (15, 28, 4)]}[stage]
            for sx, sy, n in spots:
                for y in range(sy - 3, sy + 4):
                    for x in range(sx - 4, sx + 5):
                        if 0 <= y < H and 0 <= x < W and self.skin[y, x] and (x - sx) ** 2 + (1.3 * (y - sy)) ** 2 < n * 1.6 + rng.uniform(-1.5, 1.5) and a[y, x] in SKIN:
                            a[y, x] = SKIN[min(len(SKIN) - 1, SKIN.index(a[y, x]) + (11 if stage == 4 else 7))]
        return a

    def make(self, mood, stage=0):
        a = self.base.copy()
        look, brows, eyes, mouth, by = {
            "left": (-1, "calm", 2, "calm", 0), "ahead": (0, "calm", 2, "calm", 0), "right": (1, "calm", 2, "calm", 0),
            "turn right": (1, "stern", 2, "grit", 2), "turn left": (-1, "stern", 2, "grit", -2), "ouch": (0, "up", 3, "oh", 0),
            "grin": (0, "cheeky", 2, "grin", 0), "stern": (0, "stern", 1, "grit", 0), "god": (0, "calm", 2, "smile", 0), "out": (0, "calm", 0, "sleep", 0)}[mood]
        if mood in ("left", "ahead", "right") and stage >= 3:
            brows, mouth = "worry", "wobble"
        if by:
            a = self.turn(a, by * 1.5)
        self.eyes(a, look, eyes, mood == "god", by)
        self.brows(a, brows, by)
        self.mouth(a, mouth, by)
        return self.wear(a, stage)

    def all(self):
        out = {}
        for s in range(5):
            for i, m in enumerate(("right", "ahead", "left")):
                out[f"STFST{s}{i}"] = self.make(m, s)
            out[f"STFTR{s}0"], out[f"STFTL{s}0"] = self.make("turn right", s), self.make("turn left", s)
            out[f"STFOUCH{s}"], out[f"STFEVL{s}"], out[f"STFKILL{s}"] = self.make("ouch", s), self.make("grin", s), self.make("stern", s)
        out["STFGOD0"], out["STFDEAD0"] = self.make("god"), self.make("out", 4)
        return out


def install(wad):
    for k, a in Face().all().items():
        assert wad.put(k, patch(a, -1, -1)), k
