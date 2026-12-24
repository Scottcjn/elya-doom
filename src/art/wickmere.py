"""Wickmere, a Victorian mansion in Louisiana, as four Doom levels: the house, the grounds, the cellars, and the boathouse with its steamer.

A level is a floor plan on whole units, x to the east, y to the north: areas painted one over the other,
pictures hung on their walls, things put on their floors. Plan.lumps() makes of it what Doom wants.

Elya finds her way on a grid of 32 that starts at the plan's lower left corner. All plans reach 16 further than their walls
there: so every wall runs through the middle of a cell, and in no corner does she take the void outside for the nearest floor.
"""
import struct

import numpy as np

LUMPS = "THINGS LINEDEFS SIDEDEFS VERTEXES SEGS SSECTORS NODES SECTORS REJECT BLOCKMAP".split()
OURS = set("""PAPER1 PAPER2 PAPER3 PANEL WINDOW PORTRT BRICK HEDGE STALL DOOR2 STONE BOOKS HEARTH KITCHN SIDING STABLE GATE DOOR1 DOOR3 TRIM STEP SIGN
              RACK VAULT CELLAR BOILER FURN COAL HULL DECK WHEEL SALOON PIER BAYOU RAIL NET
              PARQ CARPET MARBLE TILE GRASS GRAVEL HAY PLANK CEIL COFFER DIRT""".split())  # made for these levels; other names are id's, re-dressed
WIDTH = {"WKTRIM": 16, "SW1EXIT": 32} | dict.fromkeys("WKHULL WPHULL WKBAYOU PIPE2 COMP2 PLANET1".split(), 256) | dict.fromkeys("""WKBOOKS WKHEARTH WKKITCHN WKSIDING WKSTABLE
              WKGATE WKDOOR1 WKDOOR3 WKRACK WKVAULT WKCELLAR WKBOILER WKDECK WKWHEEL WKSALOON COMPUTE1 COMPSTA1 COMPSTA2 TEKWALL1 PLAT1 BROWNPIP""".split(), 128)  # else 64
SMALL = "WKSTEP", "STEP4", "STEP5", "WKSIGN", "SW1EXIT", "WKPIER"  # not 128 high, so they cannot be repeated or shifted
KIND = dict(start=1, bot=3004, smile=9, boris=3001, toaster=2035, shotgun=2001, clip=2007, bullets=2048, shells=2008, shellbox=2049,
            stim=2011, medkit=2012, tonic=2014, armlet=2015, armor=2018, lamp=2028, candelabra=35, candle=34)


def box(x0, y0, x1, y1, cut=0):
    """A rectangle, with its corners cut off if asked."""
    x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    if not cut:
        return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
    return [(x0, y0 + cut), (x0, y1 - cut), (x0 + cut, y1), (x1 - cut, y1), (x1, y1 - cut), (x1, y0 + cut), (x1 - cut, y0), (x0 + cut, y0)]


def ring(x0, y0, x1, y1, d):
    """The strip along the inside of a rectangle."""
    return [box(x0, y0, x1, y0 + d), box(x0, y1 - d, x1, y1), box(x0, y0, x0 + d, y1), box(x1 - d, y0, x1, y1)]


def wk(name):
    """Our own pictures go without their WK in here. An = in front: id's name, although we have one like it."""
    return "WK" + name if name in OURS else name.lstrip("=")


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class Plan:
    def __init__(self):
        self.shapes, self.pics, self.rails, self.things = [], [], [], []

    # ---- drawing ----
    def area(self, shape, floor, ceil, flats, light, wall, **more):
        """flats: floor and ceiling. face: its side where it stands above a neighbour (up to 16 high: riser).
        lintel: what hangs down where its ceiling is lower than the neighbour's (else the neighbour's wall goes on).
        crown: here such pieces are papered from the ceiling down, not from the floor up (2: even over a sill). hush: noise stops at its edges.
        fence: nobody climbs over its edges, but one can see and shoot across. secret: the map shows it as plain wall."""
        f, c = map(wk, flats.split())
        a = dict(floor=floor, ceil=ceil, flat=f, top=c, light=light, wall=wall, face=None, riser="STEP", lintel=None, crown=0, special=0, door=0, hush=0, fence=0, secret=0, solid=0, end=0) | more
        self.shapes.append((shape, a, None))
        return a

    def more(self, a, shape):
        """Another piece of an area."""
        self.shapes.append((shape, a, None))

    def shore(self, shape, high, pic, base=0):
        """The end of the world: a wall from base up to high with nothing but sky over it and nothing behind it.
        (Closed, and of another light than all in front of it: so Doom paints the sky down to its top, and has nothing to look for behind it.)"""
        self.area(shape, base + high, base + high, "PLANK F_SKY1", 0, pic, face=pic, end=1)

    def solid(self, shape, skin=None):
        """Nothing to walk in: a pillar, a thick wall. skin: what it looks like, else like the walls around it."""
        self.shapes.append((shape, dict(solid=1, wall=skin), None))

    def veil(self, *shapes, **new):
        """Change only this and that of what is painted there already: a rug, a skylight, a patch of light (glow=+16)."""
        new = {k: wk(v) if k in ("flat", "top") else v for k, v in new.items()}
        self.shapes += [(s, None, new) for s in shapes]

    def door(self, x0, y0, x1, y1, pic, floor=0, light=176, tall=128, secret=0):
        """A door in a frame, filling a hole through a wall. One walks through the short way. A secret one lies flush in the wall."""
        if secret:
            self.area(box(x0, y0, x1, y1), floor, floor, "PLANK PLANK", light, "TRIM", lintel=pic, door=1, secret=1)
            return
        self.area(box(x0, y0, x1, y1), floor, floor + tall, "PLANK PLANK", light, "TRIM")
        a, b = ((x1 - x0) // 4, 0) if x1 - x0 < y1 - y0 else (0, (y1 - y0) // 4)
        self.area(box(x0 + a, y0 + b, x1 - a, y1 - b), floor, floor, "PLANK PLANK", light, "TRIM", lintel=pic, door=1)

    def cabin(self, x0, y0, x1, y1, floor, tall, *look, skin, free="nesw", **more):
        """A room with walls 16 thick set down on open ground. skin: what one sees of them on their free sides, up to tall and no higher."""
        w, s, e, n = (8 * (c in free) for c in "wsen")
        self.veil(box(x0 - w, y0 - s, x1 + e, y1 + n), ceil=floor + tall, wall=skin)
        self.solid(box(x0, y0, x1, y1))
        return self.area(box(x0 + 16, y0 + 16, x1 - 16, y1 - 16), floor, floor + tall, *look, **more)

    def stairs(self, x0, y0, x1, y1, low, high, up, rails, *look, rise=16, **more):
        """Steps 32 deep and at most rise high, climbing n, e, s or w, with banisters on some sides; the last riser is the edge of what they lead to."""
        n = (high - low - 1) // rise
        for k in range(n):
            i = k if up in "ne" else n - 1 - k
            b = (x0, y0 + 32 * i, x1, y0 + 32 * i + 32) if up in "ns" else (x0 + 32 * i, y0, x0 + 32 * i + 32, y1)
            floor = low + rise * (k + 1)
            self.area(box(*b), floor, *look, **more)
            for r in rails:
                side, c = "wsen".index(r), list(b)
                c[side ^ 2] = b[side] + (16 if r in "ws" else -16)
                self.area(box(*c), floor + 28, *look, **more, fence=1)

    def hang(self, pic, x, y, special=0):
        """A picture on the wall that runs through this point, whole and centred."""
        self.pics.append((wk(pic), x, y, special))

    def rail(self, *points, pic="BRNSMALC", sink=24, stop=1):
        """An iron railing from point to point: one sees and shoots through it, but does not climb it. sink: how much of its 64 to hide in the floor.
        With stop=0 it hangs from the ceiling, sink below it, and one walks through: a net. Without a picture it is an edge that nobody walks over."""
        self.rails += [(wk(pic), a, b, sink, stop) for a, b in zip(points, points[1:])]

    def lamp(self, x, y, r=96, glow=48, kind="lamp"):
        """A lamp in its pool of light. (Its slanting edges may not run through the middle of a cell of Elya's grid: she would take them for walls.)"""
        self.put(kind, x, y)
        cut = next(c for c in (r // 2 + 8, r // 2, r // 2 - 8) if (x - y - 2 * r + c) % 32 and (x - y + 2 * r - c) % 32)
        self.veil(box(x - r, y - r, x + r, y + r, cut), glow=glow)

    def put(self, kind, x, y, look=0, when="enh"):
        """look: degrees, 0 = east, 90 = north. when: easy, normal, hard; d = deaf, waits until it sees somebody."""
        self.things.append((KIND[kind], x, y, look, sum(b for c, b in zip("enhd", (1, 2, 4, 8)) if c in when)))

    # ---- from shapes to lines ----
    def cut(self):
        """All outlines, cut where they meet: pieces [x0 y0 x1 y1], and which picture hangs on each, which railing runs along it."""
        E = np.array(sorted({(min(p, q), max(p, q)) for s in [s for s, *_ in self.shapes] + [r[1:3] for r in self.rails] for p, q in zip(s, s[1:] + s[:1])}))
        spans = []
        for n, (pic, x, y, _) in enumerate(self.pics):
            c = np.array((x, y))
            on = E[(cross(E[:, 1] - E[:, 0], c - E[:, 0]) == 0) & (((E[:, 0] - c) * (E[:, 1] - c)).sum(1) <= 0)]
            if not len(on):
                raise ValueError(f"no wall for {pic} at {x},{y}")
            d = (on[0, 1] - on[0, 0]) / np.hypot(*(on[0, 1] - on[0, 0])) * WIDTH.get(pic, 64) / 2
            spans.append((np.rint(c - d).astype(int), np.rint(c + d).astype(int)))
        p, r = E[:, 0], E[:, 1] - E[:, 0]
        den, w = cross(r[:, None], r[None]).astype(float), p[None] - p[:, None]
        with np.errstate(all="ignore"):
            t, u = cross(w, r[None]) / den, cross(w, r[:, None]) / den
        i, j = np.nonzero((den != 0) & (t > 0) & (t < 1) & (u > 0) & (u < 1))
        X = p[i] + t[i, j][:, None] * r[i]
        if len(X) and abs(X - np.rint(X)).max() > 1e-6:
            raise ValueError(f"lines cross off the grid at {X[abs(X - np.rint(X)).max(1).argmax()]}")
        P = np.unique(np.concatenate([E.reshape(-1, 2), np.rint(X).astype(int), np.array(spans, int).reshape(-1, 2)]), axis=0)
        out = set()
        for a, b in E:
            k = ((P - a) * (b - a)).sum(1)
            on = np.nonzero((cross(b - a, P - a) == 0) & (k >= 0) & (k <= ((b - a) ** 2).sum()))[0]
            on = on[np.argsort(k[on])]
            out |= {(*P[m], *P[n]) for m, n in zip(on, on[1:])}
        L = np.array(sorted(out))
        marks = np.full((2, len(L)), -1)
        for mark, them in zip(marks, (spans, [r[1:3] for r in self.rails])):
            for n, (a, b) in enumerate(np.array(them, int).reshape(-1, 2, 2)):
                d = b - a
                mark[np.all([(cross(d, v) == 0) & (v @ d >= 0) & (v @ d <= d @ d) for v in (L[:, :2] - a, L[:, 2:] - a)], 0)] = n
        return L, *marks

    def owner(self, S):
        """What lies at these points? Indices into self.sectors, below zero for solid ground."""
        base, veils = np.full(len(S), -1), [()] * len(S)
        for n, (shape, a, new) in enumerate(self.shapes):
            v = np.array(shape, float)
            a0, a1 = v, np.roll(v, -1, 0)
            y = S[:, 1, None]
            hit = (a0[:, 1] > y) != (a1[:, 1] > y)
            with np.errstate(all="ignore"):
                hit &= S[:, 0, None] < (a1[:, 0] - a0[:, 0]) * (y - a0[:, 1]) / (a1[:, 1] - a0[:, 1]) + a0[:, 0]
            for i in np.nonzero(hit.sum(1) % 2)[0]:
                base[i], veils[i] = (n, ()) if new is None else (base[i], veils[i] + (n,) * all(self.shapes[m][2] is not new for m in veils[i]))
        out = []
        for b, vs in zip(base, veils):
            a = self.shapes[b][1] if b >= 0 else None
            if a is None or a["solid"]:
                out.append(-1 if a is None or not a["wall"] else -2 - self.skins.setdefault(a["wall"], len(self.skins)))
                continue
            key = (id(a), *(id(self.shapes[n][2]) for n in vs))
            if key not in self.index:
                self.index[key] = len(self.sectors)
                a = dict(a)
                for n in vs:
                    a |= self.shapes[n][2]
                    a["light"] = min(255, a["light"] + a.pop("glow", 0))
                self.sectors.append(a)
            out.append(self.index[key])
        return np.array(out)

    def lines(self):
        """[x0 y0 x1 y1 right left picture railing]: right and left are sectors, the right one always is one."""
        self.sectors, self.index, self.skins = [], {}, {}
        L, pic, rail = self.cut()
        d = (L[:, 2:] - L[:, :2]).astype(float)
        n = np.stack([d[:, 1], -d[:, 0]], 1) / np.hypot(*d.T)[:, None] / 4
        m = (L[:, :2] + L[:, 2:]) / 2
        out, S = [], self.owner(np.concatenate([m + n, m - n])).reshape(2, -1).T
        for (x0, y0, x1, y1), (r, l), k, i in zip(L.tolist(), S.tolist(), pic.tolist(), rail.tolist()):
            if r == l and i < 0 or max(r, l) < 0 or min(r, l) < 0 and self.sectors[max(r, l)]["end"]:
                continue
            if r < 0 or (l >= 0 and self.sectors[r]["door"]):
                x0, y0, x1, y1, r, l = x1, y1, x0, y0, l, r
            out.append([x0, y0, x1, y1, r, l, k, i])
        at = {}
        for l in out:
            for v in ((l[0], l[1]), (l[2], l[3])):
                at.setdefault(v, []).append(l)
        for v, ls in at.items():  # a needless joint in a straight wall
            if len(ls) == 2 and ls[0][4:] == ls[1][4:]:
                a, b = ls if (ls[0][2], ls[0][3]) == v else ls[::-1]
                if (a[2], a[3]) == v == (b[0], b[1]) and (a[2] - a[0]) * (b[3] - b[1]) == (a[3] - a[1]) * (b[2] - b[0]):
                    a[2:4] = b[2:4]
                    far = at[b[2], b[3]]
                    far[[x is b for x in far].index(True)] = a
                    b[4] = -1
        return [l for l in out if l[4] >= 0]

    # ---- wallpapering ----
    def side(self, me, you, pic, skin):
        """One side of a line -> upper, lower, middle picture and how far to pull them down so that they stand on the floor."""
        a = self.sectors[me]
        if you < 0:
            return "-", "-", pic or wk(skin or a["wall"]), 0
        b, up, low, dy = self.sectors[you], "-", "-", 0
        if b["ceil"] < a["ceil"] and not a["top"] == b["top"] == "F_SKY1":
            up = pic or wk(b["lintel"] or a["wall"])
            dy = 0 if b["door"] or a["crown"] or up in SMALL else (a["floor"] - a["ceil"]) % 128
        if b["floor"] > a["floor"]:
            h = b["floor"] - a["floor"]
            low = pic or wk(b["riser"] if h <= 16 else b["face"] or a["wall"])
            if a["crown"] < 2 or up == "-":
                dy = -h % 128 if low not in SMALL + ("WKHEDGE",) else 0
        return up, low, "-", dy

    def dress(self, L):
        """Both sides of all lines -> sidedefs [dx, dy, upper, lower, middle, sector], patterns running on around corners."""
        skins, S, start = list(self.skins), [], {}
        for n, (x0, y0, x1, y1, r, l, k, i) in enumerate(L):
            pic, long = self.pics[k][0] if k >= 0 else None, round(float(np.hypot(x1 - x0, y1 - y0)))
            for back, (me, you, v, w) in enumerate(((r, l, (x0, y0), (x1, y1)), (l, r, (x1, y1), (x0, y0)))):
                if me < 0:
                    continue
                up, low, mid, dy = self.side(me, you, pic, skins[-2 - you] if you < -1 else None)
                s = dict(line=n, back=back, dx=None, dy=dy, tex=(up, low, mid), me=me, end=w, long=long, fixed=None)
                if i >= 0 and self.rails[i][0]:
                    iron, a, b, sink, _ = self.rails[i]
                    along = np.dot(np.subtract(b, a), np.subtract(w, v)) > 0
                    s |= dict(tex=(up, low, iron), dy=-sink, fixed=round(np.hypot(*np.subtract(v, a if along else b))))
                elif you >= 0 and self.sectors[you]["door"] > self.sectors[you]["secret"]:
                    s["fixed"] = 0
                elif pic:
                    a = np.array((x0 + x1, y0 + y1)) / 2 - self.pics[k][1:3]
                    s["fixed"] = round(WIDTH.get(pic, 64) / 2 - long / 2 + float(a @ (np.array(w) - v)) / long)
                S.append(s)
                start.setdefault((me, v), []).append(s)
        for s in sorted(S, key=lambda s: -s["long"]):
            x = 0
            while s and s["dx"] is None:
                s["dx"] = x if s["fixed"] is None else s["fixed"]
                x = (x + s["long"]) % 256
                s = next((t for t in start.get((s["me"], s["end"]), []) if t["dx"] is None), None)
        return S

    # ---- the lumps ----
    def lumps(self):
        L = self.lines()
        S = self.dress(L)
        num = {(s["line"], s["back"]): i for i, s in enumerate(S)}
        V, at = [], {}
        for l in L:
            for v in ((l[0], l[1]), (l[2], l[3])):
                if v not in at:
                    at[v] = len(V)
                    V.append(v)
        ld = b""
        for n, (x0, y0, x1, y1, r, l, k, i) in enumerate(L):
            a, b = self.sectors[r], self.sectors[l] if l >= 0 else None
            special = self.pics[k][3] if k >= 0 else 1 if b and b["door"] else 0
            f = 1 | 16 if not b else 4 | 8 * (not b["door"]) | 64 * (a["hush"] != b["hush"]) | (a["fence"] | b["fence"] | a["end"] | b["end"]) | 32 * (a["secret"] | b["secret"])
            if i >= 0 and self.rails[i][4]:
                f |= 1 | 16 * (self.rails[i][0] != "")
            ld += struct.pack("<7H", at[x0, y0], at[x1, y1], f, special, 0, num[n, 0], num.get((n, 1), 0xffff))
        name = lambda s: s.encode().ljust(8, b"\0")
        sd = b"".join(struct.pack("<2h8s8s8sH", s["dx"], s["dy"], *map(name, s["tex"]), s["me"]) for s in S)
        sec = b"".join(struct.pack("<2h8s8s3h", a["floor"], a["ceil"], name(a["flat"]), name(a["top"]), a["light"], a["special"], 0) for a in self.sectors)
        segs, subs, nodes = grow(L, V, at)
        th = b"".join(struct.pack("<5h", x, y, look, kind, when) for kind, x, y, look, when in self.things)
        return dict(THINGS=th, LINEDEFS=ld, SIDEDEFS=sd, VERTEXES=np.array(V, "<i2").tobytes(), SEGS=segs, SSECTORS=subs, NODES=nodes,
                    SECTORS=sec, REJECT=bytes((len(self.sectors) ** 2 + 7) // 8), BLOCKMAP=blockmap(L))


def grow(L, V, at):
    """The node tree: cut the plan in two along one of its lines, and the halves again, until every piece is convex."""
    segs, subs, nodes = [], [], []
    line = np.array([l[:4] for l in L])
    S = np.array([(*l[:4], n, 0) for n, l in enumerate(L)] + [(*l[2:4], *l[:2], n, 1) for n, l in enumerate(L) if l[5] >= 0])

    def vertex(x, y):
        if (x, y) not in at:
            at[x, y] = len(V)
            V.append((x, y))
        return at[x, y]

    def leaf(S):
        subs.append(struct.pack("<2H", len(S), len(segs)))
        for x0, y0, x1, y1, n, back in S.tolist():
            a = line[n, 2 * back:2 * back + 2]
            d = (line[n, 2:] - line[n, :2]) * (1 - 2 * back)
            segs.append(struct.pack("<6H", vertex(x0, y0), vertex(x1, y1), int(round(np.arctan2(d[1], d[0]) / np.pi * 32768)) & 0xffff, n, back,
                                    int(round(np.hypot(x0 - a[0], y0 - a[1])))))
        return 0x8000 | len(subs) - 1

    def split(S):
        d = (line[S[:, 4], 2:] - line[S[:, 4], :2]) * (1 - 2 * S[:, 5:])
        o, long = line[S[:, 4], :2], np.hypot(*d.T)[:, None]
        a, b = (cross(d[:, None], S[None, :, k:k + 2] - o[:, None]) / long for k in (0, 2))  # how far left of line i seg j begins and ends
        a, b = np.where(abs(a) < .6, 0, a), np.where(abs(b) < .6, 0, b)
        flat = (a == 0) & (b == 0)
        back = np.where(flat, (d @ d.T) < 0, (a >= 0) & (b >= 0))
        cuts = (a * b < 0)
        front = ~back & ~cuts
        use = back.any(1) | cuts.any(1)
        if not use.any():
            return leaf(S)
        cost = 24 * cuts.sum(1) + abs(back.sum(1) - front.sum(1)) + 3 * (d != 0).all(1) + 1e9 * ~use
        i = int(cost.argmin())
        c = np.nonzero(cuts[i])[0]
        t = (a[i, c] / (a[i, c] - b[i, c]))[:, None]
        X = np.rint(S[c, :2] + t * (S[c, 2:4] - S[c, :2])).astype(int)
        one, two = S[c].copy(), S[c].copy()
        one[:, 2:4], two[:, :2] = X, X
        left = (a[i, c] > 0)[:, None]
        F = np.concatenate([S[front[i]], np.where(left, two, one)])
        B = np.concatenate([S[back[i]], np.where(left, one, two)])
        kids = split(F), split(B)
        bb = [f(q[:, [k, k + 2]]) for q in (F, B) for k, f in ((1, np.max), (1, np.min), (0, np.min), (0, np.max))]
        nodes.append(struct.pack("<12h2H", *o[i], *d[i], *bb, *kids))
        return len(nodes) - 1

    split(S)
    return b"".join(segs), b"".join(subs), b"".join(nodes)


def blockmap(L):
    """Which lines touch each 128-unit square."""
    P = np.array([l[:4] for l in L])
    x0, y0 = P[:, [0, 2]].min() - 8, P[:, [1, 3]].min() - 8
    w, h = (P[:, [0, 2]].max() - x0) // 128 + 1, (P[:, [1, 3]].max() - y0) // 128 + 1
    d, out, lists = P[:, 2:] - P[:, :2], [], []
    for j in range(h):
        for i in range(w):
            c = np.array([(x0 + 128 * (i + a), y0 + 128 * (j + b)) for a in (0, 1) for b in (0, 1)])
            s = np.sign(cross(d[:, None], c[None] - P[:, None, :2]))
            near = (P[:, [0, 2]].max(1) >= c[0, 0]) & (P[:, [0, 2]].min(1) <= c[3, 0]) & (P[:, [1, 3]].max(1) >= c[0, 1]) & (P[:, [1, 3]].min(1) <= c[3, 1])
            lists.append([0, *np.nonzero(near & ~((s > 0).all(1) | (s < 0).all(1)))[0], 0xffff])
    n = 4 + w * h
    for l in lists:
        out.append(n)
        n += len(l)
    return struct.pack("<4h", x0, y0, w, h) + np.array(out + sum(lists, []), "<u2").tobytes()


# ---- the house ----
def house():
    """Start in the front hall; the way out is up the grand stairs, through library, conservatory and kitchen to the back door.
    The parlour (a drop from the library) and the dining room (stairs to the gallery) make it more than one way round."""
    p = Plan()

    # front hall: grand stairs, and a low gallery around them
    HALL = dict(crown=1, face="PANEL")
    p.area(box(-384, 0, 384, 608), 0, 224, "MARBLE COFFER", 208, "PAPER1", **HALL)
    p.veil(box(-376, 0, -384, 256), box(376, 0, 384, 256), box(-384, 0, 384, 8), ceil=128, top="PLANK", wall="PANEL")
    p.area(box(-64, -48, 64, 0), 0, 128, "MARBLE PLANK", 192, "TRIM")
    p.hang("DOOR1", 0, -48)
    p.stairs(-128, 448, 128, 608, 0, 96, "n", "we", 224, "PARQ COFFER", 208, "PAPER1", **HALL)
    up = p.area(box(-384, 608, 384, 832), 96, 224, "PARQ COFFER", 208, "PAPER1", **HALL)
    for s in (-1, 1):
        p.veil(box(s * 128, 448, s * 256, 608), glow=-32)
        p.more(up, box(s * 256, 256, s * 384, 832))
        p.solid(box(s * 256, 256, s * 288, 288), "TRIM")
        p.solid(box(s * 256, 608, s * 288, 640), "TRIM")
        p.rail((s * 264, 288), (s * 264, 608))
        p.rail((s * 256, 616), (s * 128, 616))
        p.rail((s * 288, 264), (s * 384, 264))
        p.area(box(s * 104, 416, s * 136, 448), 56, 224, "PLANK COFFER", 208, "PAPER1", crown=1, face="TRIM")
        p.put("candelabra", s * 120, 432)
        p.put("candelabra", s * 144, 808)
        p.hang("PORTRT", s * 208, 832)
        p.hang("PORTRT", s * 384, 448)
        p.hang("WINDOW", s * 224, 0)
        p.door(s * 384, 64, s * 416, 192, "DOOR1")
        p.door(s * 384, 640, s * 416, 768, "DOOR1", 96)
    p.veil(box(-64, 0, 64, 832), flat="CARPET", riser="STEP5")
    p.veil(box(-128, 416, 128, 672, 64), ceil=256, top="F_SKY1", glow=32)
    for x in (-80, 0, 80):
        p.hang("WINDOW", x, 832)
    p.put("start", 0, 48, 90)
    p.put("bot", -40, 752, 90)
    p.put("bot", 88, 768, 90, "h")
    p.put("bot", 192, 552, 90, "h")
    p.put("smile", -336, 440, 90, "h")
    p.put("boris", 336, 432, 90, "h")
    p.put("shotgun", -192, 536, 0, "h")
    p.put("shells", -192, 576, 0, "h")
    p.put("shellbox", 336, 320, 0, "h")
    p.put("clip", 336, 320, 0, "en")
    p.put("clip", 192, 512)
    p.put("lamp", -352, 296)
    p.put("lamp", 352, 800)
    p.put("tonic", -300, 700)
    p.put("tonic", -340, 700)

    # library: from the gallery down its own stairs, then between the shelves
    LIB = dict(face="BOOKS")
    p.area(box(-1056, 512, -416, 1216), 0, 224, "PARQ COFFER", 176, "BOOKS")
    p.stairs(-704, 512, -544, 640, 0, 96, "e", "n", 224, "PARQ COFFER", 176, "BOOKS", **LIB)
    p.area(box(-544, 512, -416, 832), 96, 224, "PARQ COFFER", 192, "BOOKS", **LIB)
    p.rail((-536, 640), (-536, 824), (-416, 824))
    for x, y in ((-960, 736), (-832, 896), (-960, 1056)):
        p.area(box(x, y, x + 256, y + 32), 128, 224, "PLANK COFFER", 176, "BOOKS", **LIB)
    p.solid(box(-1056, 800, -1024, 928), "PANEL")
    p.veil(box(-1024, 800, -1016, 928), ceil=128, top="PLANK", wall="PANEL")
    p.hang("HEARTH", -1024, 864)
    p.veil(box(-1024, 800, -960, 928), glow=48, special=8)
    p.area(box(-896, 576, -832, 640), 32, 224, "CONS1_1 COFFER", 192, "BOOKS", face="PANEL")
    p.door(-416, 1088, -384, 1216, "DOOR1")
    p.door(-928, 1216, -800, 1232, "BOOKS", secret=1)
    p.area(box(-1024, 1232, -768, 1424), 0, 128, "FLOOR5_4 TLITE6_4", 176, "TEKWALL1", special=9, hush=1)
    p.put("medkit", -992, 1392)
    p.put("shellbox", -800, 1392)
    for x in (-960, -928, -896, -864, -832):
        p.put("tonic", x, 1392)
    p.put("bot", -488, 760, 270, "nh")
    p.put("armor", -448, 784)
    p.put("stim", -448, 552)
    p.put("lamp", -992, 688)
    p.put("smile", -840, 832, 0, "h")
    p.put("boris", -960, 864, 0)
    p.put("bullets", -984, 976)
    p.put("bot", -720, 992, 270, "h")
    p.put("bot", -608, 1144, 270, "nh")
    p.put("shotgun", -976, 1160, 0, "en")
    p.put("shells", -1008, 1120)
    p.put("candelabra", -1024, 1184)
    p.put("medkit", -448, 1056)
    p.put("tonic", -896, 1152)
    p.put("tonic", -832, 1152)

    # conservatory: windows all around, open to the sky, a fountain and flower beds
    CON = 128, "FLOOR5_2 F_SKY1", 208, "WINDOW"
    p.area(box(-384, 864, 384, 1376), 0, *CON)
    p.veil(box(-384, 864, 384, 872), ceil=224, wall="BROWNGRN")
    p.area(box(-96, 1024, 96, 1216, 48), 28, 128, "FLOOR5_1 F_SKY1", 208, "WINDOW", face="STONE")
    p.area(box(-80, 1040, 80, 1200, 40), 16, 128, "FWATER1 F_SKY1", 208, "WINDOW", face="STONE")
    p.area(box(-16, 1104, 16, 1136, 8), 64, 128, "FLOOR5_1 F_SKY1", 208, "WINDOW", face="STONE")
    for s in (-1, 1):
        for y in (928, 1248):
            p.area(box(s * 128, y, s * 288, y + 64), 28, 128, "DIRT F_SKY1", 208, "WINDOW", face="STONE")
            p.area(box(s * 144, y + 16, s * 272, y + 48), 80, 128, "GRASS F_SKY1", 208, "WINDOW", face="HEDGE")
    p.door(384, 992, 416, 1120, "DOOR1")
    p.put("medkit", -352, 1344)
    p.put("boris", -208, 890, 0, "h")
    p.put("bot", 160, 1120, 180, "nh")
    p.put("smile", 320, 976, 180, "h")
    p.put("boris", 208, 1344, 225, "h")
    p.put("toaster", -80, 1344)
    p.put("toaster", 328, 904, 0, "nh")
    p.put("shells", 208, 884)
    p.put("clip", 336, 1328)

    # kitchen and pantry
    p.area(box(416, 864, 1056, 1376), 0, 128, "TILE CEIL", 200, "KITCHN")
    p.area(box(736, 1056, 864, 1184), 36, 128, "PLANK TLITE6_5", 200, "KITCHN", face="PANEL")
    p.solid(box(416, 1216, 672, 1376), "PANEL")
    p.area(box(416, 1248, 640, 1376), 0, 112, "PLANK PLANK", 128, "STONE", hush=1)
    p.door(480, 1216, 544, 1248, "DOOR2", tall=112)
    p.door(800, 1376, 928, 1408, "DOOR1")
    p.put("medkit", 480, 1056)
    p.put("bot", 576, 928, 90, "h")
    p.put("smile", 984, 1136, 180, "nh")
    p.put("bot", 736, 1312, 270, "eh")
    p.put("toaster", 1016, 1328)
    p.put("toaster", 1016, 896, 0, "nh")
    p.put("stim", 800, 1232)
    p.put("boris", 592, 1328, 225, "nh")
    p.put("shellbox", 448, 1336, 0, "nh")
    p.put("bullets", 488, 1344)
    p.put("tonic", 448, 1296)
    p.put("tonic", 480, 1296)

    # servants' passage and the back door
    p.area(box(-416, 1408, 1056, 1568), 0, 128, "PLANK CEIL", 160, "PANEL")
    for x in (720, 400, 80, -240):
        p.area(box(x, 1408, x + 32, 1568), 0, 104, "PLANK PLANK", 144, "TRIM", lintel="PANEL")
        p.solid(box(x, 1408, x + 32, 1432), "TRIM")
        p.solid(box(x, 1544, x + 32, 1568), "TRIM")
        p.hang("WINDOW", x - 144, 1568)
        p.veil(box(x - 192, 1408, x - 96, 1568), glow=32)
    p.hang("WINDOW", 864, 1568)
    p.hang("COMPUTE1", 256, 1408)
    p.area(box(592, 1408, 688, 1448), 56, 128, "PLANK CEIL", 160, "PANEL", face="BROWN96")
    p.area(box(-64, 1408, 32, 1448), 56, 128, "PLANK CEIL", 160, "PANEL", face="BROWN96")
    p.area(box(-736, 1312, -416, 1568), 0, 128, "TILE CEIL", 192, "PANEL")
    p.hang("DOOR1", -736, 1488)
    p.area(box(-744, 1328, -736, 1424), 0, 72, "TILE CEIL", 208, "PANEL")  # wide and shallow: the lever can be reached from any side
    p.hang("SW1EXIT", -744, 1376, 11)
    p.put("bot", 560, 1432, 0, "h")
    p.put("smile", -96, 1480, 0, "h")
    p.put("shells", 1016, 1528)
    p.put("medkit", 304, 1528)
    p.put("boris", -640, 1376, 45, "h")
    p.put("bot", -560, 1520, 0)
    p.put("lamp", -704, 1536)
    p.put("stim", -512, 1344)

    # parlour, three steps down
    PAR = 80, "PARQ CEIL", 192, "PAPER2"
    p.area(box(-1056, 0, -416, 480), -48, *PAR)
    p.stairs(-480, 64, -416, 192, -48, 0, "e", "", *PAR, face="PANEL")
    p.solid(box(-1056, 176, -1024, 304), "PAPER1")
    p.hang("HEARTH", -1024, 240)
    p.veil(box(-960, 128, -640, 352), flat="CARPET")
    p.veil(box(-1024, 176, -960, 304), glow=40, special=8)
    for y in (88, 344):
        p.area(box(-896, y, -704, y + 48), -18, 80, "FLOOR7_1 CEIL", 192, "PAPER2", face="REDWALL1")
    p.area(box(-832, 208, -768, 272, 16), -20, *PAR, face="TRIM")
    for x in (-960, -800, -640):
        p.hang("WINDOW", x, 0)
    p.area(box(-1072, 352, -1056, 480), -48, *PAR)
    p.hang("COMPUTE1", -1072, 416)
    p.hang("COMPSTA1", -416, 336)
    p.hang("COMPSTA2", -624, 480)
    p.area(box(-1024, 480, -832, 512), 0, 80, "PARQ PLANK", 176, "TRIM", face="PANEL", hush=1)
    p.put("bot", -872, 176, 0, "h")
    p.put("smile", -992, 416, 315, "h")
    p.put("candle", -800, 240)
    p.put("lamp", -448, 448)
    p.put("clip", -656, 424)
    p.put("armlet", -944, 112)
    p.put("armlet", -672, 112)

    # dining room under its own little gallery
    DIN = 224, "PARQ COFFER", 192, "PAPER3"
    p.area(box(416, 0, 1056, 832), 0, *DIN, crown=1)
    p.veil(*ring(416, 0, 1056, 832, 8), ceil=128, top="PLANK")
    p.stairs(416, 416, 544, 576, 0, 96, "n", "e", *DIN, face="PANEL", crown=1)
    p.area(box(416, 576, 544, 832), 96, *DIN, face="PANEL", crown=1)
    p.rail((536, 832), (536, 576))
    p.veil(box(672, 160, 928, 672), flat="CARPET")
    p.area(box(736, 224, 864, 608), 32, 224, "CEIL COFFER", 208, "PAPER3", face="PANEL", crown=1)
    p.solid(box(1024, 352, 1056, 480), "PAPER1")
    p.veil(box(1016, 352, 1024, 480), ceil=128, top="PLANK")
    p.hang("HEARTH", 1024, 416)
    p.veil(box(960, 352, 1024, 480), glow=40, special=8)
    for x in (640, 800, 960):
        p.hang("WINDOW", x, 0)
    for y in (128, 256, 576, 704):
        p.hang("WINDOW", 1056, y)
    p.area(box(672, 832, 800, 864), 40, 88, "PLANK PLANK", 176, "TRIM", face="PANEL", lintel="PANEL", hush=1)
    p.put("bot", 640, 672, 270, "h")
    p.put("boris", 960, 592, 180, "h")
    p.put("bot", 928, 224, 90, "en")
    for y in (264, 416, 568):
        p.put("candle", 800, y)
    p.put("candelabra", 800, 340)
    p.put("candelabra", 800, 492)
    p.put("shellbox", 1000, 768, 0, "h")
    p.put("stim", 1000, 64)
    p.put("medkit", 472, 800, 0, "h")
    return p


# ---- the grounds ----
MAZE = """
######....######################
#..............................#
#..............................#
#..............................#
#..............................#
#....#########....#########....#
#.........#..........#.........#
#.........#..........#.........#
#.........#..........#.........#
#.........#..........#.........#
######....#..........#....######
#.........#..........#.........#
#.........#..........#.........#
#.........#..........#.........#
#.........#..........#.........#
#....######################....#
#..............................#
#..............................#
#..............................#
#..............................#
##############....##############
""".split()


def grounds():
    """From the terrace through the garden and the maze (or past the pond) to the drive, the yard, the stables and the hay barn."""
    p = Plan()
    GRASS, GRAVEL, PAVING, PLANKS, WATER, DIRT, POND = (f + " F_SKY1" for f in "GRASS GRAVEL FLOOR5_1 PLANK FWATER1 DIRT NUKAGE1".split())
    OUT = 208  # one light for all that lies under the open sky, or Doom cuts off what stands behind

    # the back of the house and its terrace; a flower bed runs along the west wing
    p.area(box(-1408, 0, -512, 1472), 0, 128, GRASS, OUT, "HEDGE", face="STONE")
    p.area(box(-1408, 0, -512, 16), 48, 304, GRASS, OUT, "SIDING", face="STONE")
    p.area(box(-512, 0, 512, 256), 48, 304, PAVING, OUT, "SIDING", face="STONE")
    p.stairs(-208, 256, 208, 320, 0, 48, "s", "we", 304, PAVING, OUT, "SIDING", face="STONE", riser="STEP4")
    for s in (-1, 1):
        p.solid(box(s * 64, 0, s * 128, 16), "STONE")
        p.rail((s * 512, 248), (s * 192, 248))
        p.put("lamp", s * 232, 208)
    p.area(box(-64, -16, 64, 16), 48, 176, "FLOOR5_1 PLANK", 208, "TRIM", lintel="STONE")
    p.hang("DOOR1", 0, -16)
    p.rail((-504, 0), (-504, 248))
    p.put("start", 0, 112, 90)
    p.put("clip", 400, 64)
    p.put("armlet", -400, 64)
    p.put("armlet", -440, 64)

    # formal garden: a gravel court, a fountain, four clipped beds, an ivy wall with lion heads
    p.area(box(-512, 320, 512, 832), 0, 128, GRAVEL, OUT, "HEDGE", face="STONE")
    p.area(box(-512, 256, -208, 320), 0, 128, GRAVEL, OUT, "HEDGE", face="STONE")
    p.area(box(512, 256, 208, 320), 0, 128, GRAVEL, OUT, "HEDGE", face="STONE")
    p.veil(box(504, 256, 512, 832), wall="NUKEDGE1")
    for x in (-288, 288):
        for y in (432, 720):
            p.area(box(x - 128, y - 48, x + 128, y + 48), 32, 128, GRASS, OUT, "HEDGE", face="HEDGE")
            p.area(box(x - 24, y - 24, x + 24, y + 24), 88, 128, GRASS, OUT, "HEDGE", face="HEDGE")
    p.area(box(-96, 480, 96, 672, 48), 28, 128, PAVING, OUT, "HEDGE", face="STONE")
    p.area(box(-80, 496, 80, 656, 40), 16, 128, WATER, OUT, "HEDGE", face="STONE")
    p.area(box(-16, 560, 16, 592), 72, 128, PAVING, OUT, "HEDGE", face="STONE")
    p.put("candelabra", 0, 576)
    p.area(box(-512, 256, -496, 512), 32, 128, GRASS, OUT, "HEDGE", face="HEDGE")
    p.solid(box(-512, 640, -480, 832))
    for y in (480, 672):
        p.hang("SLADRIP1", 512, y)
    p.put("bot", -112, 784, 90)
    p.put("bot", 112, 784, 90, "h")
    p.put("smile", 416, 576, 90, "h")
    p.put("shotgun", -192, 576, 0, "h")
    p.put("shells", 192, 576)
    p.put("stim", 448, 784)

    # greenhouse
    p.area(box(544, 448, 768, 704), 0, 128, "FLOOR5_2 MFLR8_1", 208, "WINDOW")
    p.area(box(640, 512, 688, 640), 40, 128, "DIRT MFLR8_1", 208, "WINDOW", face="BROWN96")
    p.door(512, 544, 544, 608, "DOOR2", light=192)

    # pond with a bridge, and a summerhouse on the far side
    p.area(box(-1216, 448, -704, 1088, 160), -24, 128, POND, OUT, "HEDGE", face="SLADWALL")
    p.area(box(-1232, 720, -688, 816), 8, 128, PLANKS, OUT, "HEDGE", face="BROWN96")
    p.area(box(-1120, 720, -800, 816), 20, 128, PLANKS, OUT, "HEDGE", face="BROWN96")
    p.area(box(-1424, 688, -1264, 848), 8, 112, "PLANK PLANK", 192, "GRAY4")
    p.hang("STONPOIS", -1424, 768)
    for y in (688, 832):
        p.solid(box(-1280, y, -1264, y + 16), "TRIM")
    p.area(box(-648, 600, -632, 664), 72, 128, PAVING, OUT, "HEDGE", face="SLADWALL")
    p.hang("SLADPOIS", -648, 632)
    p.hang("SLADPOIS", -632, 632)

    # the maze: two ways around a court with a lion fountain
    p.area(box(-512, 832, 512, 1504), 0, 128, GRAVEL, OUT, "HEDGE")
    for j, row in enumerate(MAZE):
        for i in range(32):
            if row[i] == "#" and (i == 0 or row[i - 1] != "#"):
                n = (row[i:] + ".").index(".")
                p.solid(box(-512 + 32 * i, 1504 - 32 * j, -512 + 32 * (i + n), 1472 - 32 * j))
    p.hang("SLADRIP1", 0, 1024)
    p.area(box(-48, 1024, 48, 1072), 16, 128, WATER, OUT, "HEDGE", face="STONE", riser="STEP4")
    p.area(box(-64, 832, 64, 864), 0, 128, GRAVEL, OUT, "HEDGE", hush=1)
    p.area(box(-320, 1472, -192, 1504), 0, 128, GRAVEL, OUT, "HEDGE", hush=1)
    p.put("bot", -400, 912, 0, "h")
    p.put("medkit", -448, 960)
    p.put("boris", -240, 1232, 180, "nh")
    p.put("smile", -400, 1376, 270, "h")
    p.put("bot", 80, 1392, 180, "h")
    p.put("bot", 400, 1040, 180, "h")
    p.put("shells", 416, 912)
    p.put("stim", 416, 1408)
    p.put("boris", 0, 1120, 90, "h")
    p.put("armor", 0, 1184)
    p.put("tonic", -112, 1104)
    p.put("tonic", 112, 1104)
    p.put("tonic", -112, 1264)
    p.put("tonic", 112, 1264)

    # the drive: the gate to the road stands shut, the one to the yard opens
    p.area(box(-1152, 1504, 1088, 1824), 0, 128, GRAVEL, OUT, "HEDGE")
    p.area(box(-1088, 1472, -960, 1504), 0, 128, GRAVEL, OUT, "HEDGE")
    p.veil(box(-1152, 1816, 1088, 1824), box(1080, 1504, 1088, 1816), wall="BRICK")
    p.veil(box(192, 1808, 448, 1824), ceil=160, wall="BRICK")
    p.hang("GATE", 1088, 1664)
    p.door(256, 1824, 384, 1856, "DOOR3", light=192)
    p.hang("SIGN", 320, 1824)
    for x in (-864, -480, -96, 512, 768):
        p.hang("LITE2", x, 1824)
    p.area(box(-160, 1632, 0, 1696), 64, 128, "FLOOR7_1 F_SKY1", OUT, "BRICK", face="PANEL")
    p.put("bot", -480, 1712, 0)
    p.put("smile", 64, 1744, 180, "h")
    p.put("bot", 640, 1568, 180, "h")
    p.put("boris", 976, 1664, 180, "h")
    p.put("medkit", -80, 1600)
    p.put("shellbox", 1008, 1552, 0, "nh")
    p.put("bullets", 1008, 1776)
    p.put("toaster", -224, 1760)
    for x in (-896, -480, 480, 896):
        p.put("lamp", x, 1536)

    # stable yard
    p.area(box(-64, 1856, 1088, 2304), 0, 128, DIRT, OUT, "BROWNGRN")
    p.veil(box(-64, 2288, 1088, 2304), ceil=256, wall="STABLE")
    p.area(box(96, 1984, 224, 2112, 32), 36, 128, PAVING, OUT, "BRICK", face="STONE")
    p.area(box(112, 2000, 208, 2096, 24), 8, 128, WATER, OUT, "BRICK", face="STONE")
    p.area(box(512, 2112, 640, 2176), 48, 128, "HAY F_SKY1", OUT, "BRICK", face="BROWN96")
    p.door(944, 2304, 1072, 2336, "DOOR3")
    p.put("smile", 736, 1984, 270, "nh")
    p.put("bot", 160, 2192, 270, "h")
    p.put("boris", 768, 2208, 225, "h")
    p.put("toaster", 1040, 2016)
    p.put("toaster", 480, 2240, 0, "nh")
    p.put("clip", 0, 2240)
    p.put("medkit", 1040, 1904)
    p.put("lamp", 896, 2272)
    p.put("lamp", 560, 2272)

    # stables: an aisle, open stalls with hay, shut ones with a horse looking out; the last on the right is the way in
    p.area(box(352, 2336, 1088, 2912), 0, 128, "PLANK PLANK", 192, "BROWN96")
    for x in (512, 704, 896):
        for y in (2336, 2720):
            p.solid(box(x, y, x + 32, y + 192), "BROWN96")
    for x, y, edge in ((352, 2336, 2528), (736, 2336, 2528), (544, 2720, 2720), (928, 2720, 2720)):
        p.solid(box(x, y, x + 160, y + 192), "TRIM")
        p.hang("STALL", x + 48, edge)
        p.hang("STALL", x + 112, edge)
    for x, y in ((544, 2336), (352, 2720), (736, 2720)):
        p.veil(box(x, y, x + 160, y + 192), flat="HAY", glow=-16)
    p.area(box(320, 2560, 352, 2688), 0, 120, "PLANK PLANK", 160, "TRIM", hush=1)
    p.put("bot", 624, 2624, 0, "h")
    p.put("boris", 624, 2400, 90)
    p.put("smile", 816, 2832, 270, "h")
    p.put("bot", 432, 2816, 270, "nh")
    p.put("shells", 576, 2368)
    p.put("bullets", 672, 2368, 0, "nh")
    p.put("stim", 768, 2872)
    p.put("medkit", 392, 2872)
    p.put("lamp", 1056, 2688)

    # hay barn with a loft
    BARN = 256, "HAY PLANK", 192, "STABLE"
    p.area(box(-480, 2336, 320, 2912), 0, *BARN)
    p.area(box(-480, 2752, 320, 2912), 96, *BARN, face="BROWN96")
    p.stairs(-480, 2592, -352, 2752, 0, 96, "n", "e", 256, "PLANK PLANK", 192, "STABLE", face="BROWN96")
    p.veil(box(192, 2560, 320, 2688), flat="PLANK")
    for x, y, h in ((-32, 2432, 64), (-256, 2560, 40), (96, 2608, 32), (-160, 2832, 136), (160, 2832, 124)):  # hay, stacked behind boards
        p.area(box(x - 64, y - 48, x + 64, y + 48), h, *BARN, face="BROWN96")
    for x in (-224, 96):
        for y in (2464, 2736):
            p.solid(box(x - 16, y - 16, x + 16, y + 16), "TRIM")
    p.veil(box(-192, 2400, 64, 2656, 64), ceil=288, top="F_SKY1", glow=40)
    p.area(box(-488, 2416, -480, 2512), 0, 72, "HAY PLANK", 208, "BROWN96")
    p.hang("SW1EXIT", -488, 2464, 11)
    p.put("bot", 216, 2432, 0, "h")
    p.put("bot", -64, 2672, 0)
    p.put("smile", -336, 2464, 0, "h")
    p.put("boris", -288, 2800, 270, "h")
    p.put("toaster", 272, 2400)
    p.put("toaster", -288, 2656, 0, "nh")
    p.put("medkit", -440, 2832)
    p.put("shells", -376, 2848)
    p.put("shellbox", -288, 2872, 0, "h")

    # who sits by the pond, and what is in the greenhouse
    p.put("boris", -624, 720, 180, "h")
    p.put("bot", -896, 1216, 135, "nh")
    p.put("boris", -1328, 768, 90, "h")
    p.put("medkit", -1360, 720)
    p.put("shellbox", -1360, 816)
    p.put("clip", -1344, 1408)
    p.put("tonic", -960, 768)
    for y in (480, 528, 624, 672):
        p.put("armlet", 720, y)
    p.put("shotgun", 720, 576, 0, "en")
    p.put("toaster", 592, 480)
    return p


# ---- the cellars ----
def cellars():
    """In from the stables between the wine racks, past the furnace, through root cellar and clockwork to the gallery over the big vault; around
    that and down, over the canal and along it to the cistern, and up to the landing by the water. A passage leads from the gallery back to the wine."""
    p = Plan()
    DARK, COB = 160, "WFCOBBLE FLAT5"

    # wine cellar; the stairs behind her come from the stables
    WINE = 128, "WFCOBBLE PLANK", DARK, "CELLAR"
    p.area(box(-368, 32, 352, 640), 0, *WINE)
    p.stairs(-64, -64, 64, 32, 0, 64, "s", "", 176, *WINE[1:], riser="STEP4")
    p.area(box(-64, -112, 64, -64), 64, 192, *WINE[1:])
    p.hang("DOOR3", 0, -112)
    for s in (-1, 1):
        for y in (128, 352):
            p.solid(box(s * 112, y, s * 144, y + 128), "RACK")
        p.lamp(s * 160, 584)
    for y in (128, 288, 448):
        p.hang("RACK", -368, y)
    p.hang("RACK", 352, 160)
    p.hang("RACK", 352, 320)
    for y in (288, 512):
        p.veil(box(-368, y, 352, y + 16), ceil=112, lintel="TRIM")
    p.put("start", 0, 64, 90)
    p.put("shotgun", 0, 384)
    p.put("shells", 272, 160)
    p.put("smile", -272, 496, 90, "h")
    p.put("bot", 272, 432, 90, "nh")
    p.put("clip", -240, 160)
    p.put("stim", -304, 592)

    # boiler room and coal
    p.area(box(-96, 640, 96, 672), 0, 112, *WINE[1:], hush=1)
    p.area(box(-352, 672, 352, 1120), 0, 128, "FLOOR5_4 FLAT5", DARK, "BROWNPIP")
    p.solid(box(-160, 1056, 160, 1120), "CELLAR")
    p.hang("BOILER", -96, 1056)
    p.hang("FURN", 0, 1056)
    p.hang("BOILER", 96, 1056)
    p.solid(box(-352, 864, -256, 1056), "WPHEAP")
    p.hang("COAL", -256, 960)
    p.veil(box(-160, 896, 160, 1056, 72), glow=72, special=17)
    p.put("bot", -40, 960, 90)
    p.put("bot", 72, 944, 90, "h")
    p.put("boris", -224, 768, 0, "h")
    p.put("smile", 272, 1008, 180, "h")
    p.put("shellbox", -304, 736)
    p.put("medkit", 304, 1072)
    p.put("toaster", -272, 816)

    # root cellar
    p.area(box(384, 768, 736, 1024), 0, 112, "DIRT PLANK", DARK, "METAL1")
    p.door(352, 832, 384, 960, "DOOR3", tall=112)
    p.lamp(560, 896)
    p.put("bot", 656, 832)
    p.put("medkit", 448, 800)
    p.put("armor", 704, 792, 0, "en")
    for x in (560, 592, 624):
        p.put("tonic", x, 992)

    # the clockwork that keeps the house running
    p.area(box(768, 672, 1216, 1056), 0, 128, "PLANK COFFER", 176, "TEKWALL1")
    p.door(736, 832, 768, 960, "DOOR1", tall=112)
    p.area(box(928, 800, 1056, 928), 64, 128, "PLANK COFFER", 176, "TEKWALL1", face="TEKWALL1")
    p.door(832, 640, 960, 672, "DOOR1")
    p.put("smile", 1136, 976, 270, "nh")
    p.put("boris", 832, 992, 0, "h")
    p.put("shellbox", 1088, 1016)
    p.put("bullets", 816, 720)

    # vaulted passage: steps at the gallery end, but over the wine cellar it ends in the air
    PASS = COB, DARK, "VAULT"
    p.area(box(384, 320, 736, 512), 48, 160, *PASS)
    p.veil(box(384, 352, 736, 480), ceil=184)
    p.area(box(352, 352, 384, 480), 48, 128, COB, DARK, "CELLAR", hush=1)
    p.stairs(736, 352, 800, 480, 0, 48, "w", "", 128, *PASS, riser="STEP4")
    p.lamp(576, 344)
    p.put("bot", 432, 416, 180, "h")

    # the big vault: gallery west and north, stairs down in the east, a canal from the lion heads to the south
    VAULT = 128, COB, DARK, "VAULT"
    p.area(box(800, 0, 1632, 640), -128, *VAULT)
    p.area(box(1152, 0, 1344, 512), -152, 128, "FWATER1 FLAT5", DARK, "VAULT", face="STONE")
    p.area(box(1152, 192, 1344, 288), -120, *VAULT, face="STONE")
    g = p.area(box(800, 256, 928, 640), 0, *VAULT, face="VAULT")
    p.more(g, box(800, 512, 1632, 640))
    p.stairs(1504, 288, 1632, 512, -128, 0, "n", "w", *VAULT, face="STONE", riser="STEP4")
    p.rail((920, 264), (920, 520), (1496, 520), (1496, 512))
    p.rail((800, 264), (920, 264))
    for x in (1056, 1344):
        p.solid(box(x - 16, 512, x + 16, 544), "STONE")
    p.hang("SLADRIP1", 1200, 512)
    p.hang("SLADRIP1", 1296, 512)
    p.lamp(1056, 616)
    p.lamp(1376, 616)
    p.lamp(1040, 128)
    p.lamp(1424, 96)
    p.put("smile", 880, 480, 90, "h")
    p.put("medkit", 832, 304)
    p.put("bot", 1264, 576, 0)
    p.put("boris", 1584, 592, 180, "h")
    p.put("bot", 992, 96, 90, "h")
    p.put("boris", 1440, 176, 135)
    p.put("medkit", 1568, 208)
    p.put("shells", 1584, 64)
    p.put("stim", 1200, 592)
    p.put("smile", 1248, 240, 90, "h")
    p.put("bot", 1568, 104, 90, "h")
    p.put("toaster", 976, 448)

    # behind the loose bricks: coffee
    p.door(784, 64, 800, 192, "VAULT", floor=-128, secret=1)
    p.area(box(544, 32, 784, 224), -128, 0, "WFCARPT COFFER", 192, "SALOON", special=9, hush=1)
    p.put("shellbox", 576, 192)
    p.put("medkit", 576, 64)
    p.put("candelabra", 752, 208)
    for x in (640, 672, 704):
        p.put("armlet", x, 192)

    # along the canal
    p.area(box(1024, -480, 1344, 0), -128, -24, COB, DARK, "STONE3", hush=1)
    p.area(box(1152, -480, 1344, 0), -152, -24, "FWATER1 FLAT5", DARK, "STONE3", face="STONE")
    p.lamp(1048, -136, 80)
    p.lamp(1048, -360, 80)
    p.put("bot", 1088, -256, 270, "h")
    p.put("smile", 1072, -416, 270, "h")

    # around the cistern
    CIS = 0, COB, DARK, "STONE3"
    x, y = 1184, -800
    p.area(box(x - 320, y - 320, x + 320, y + 320), -128, *CIS)
    p.area(box(x - 208, y - 208, x + 208, y + 208, 48), -100, *CIS, face="STONE")
    p.area(box(x - 192, y - 192, x + 192, y + 192, 40), -144, 0, "FWATER1 FLAT5", DARK, "STONE3", face="STONE")
    for i in (-96, 96):
        for j in (-96, 96):
            p.solid(box(x + i - 16, y + j - 16, x + i + 16, y + j + 16), "STONE")
    for i, j in ((-280, -280), (280, 280)):
        p.lamp(x + i, y + j)
    p.hang("SLADRIP1", x, y - 320)
    p.put("medkit", x + 256, y + 192)
    p.put("tonic", x - 288, y + 280)
    p.put("tonic", x - 288, y + 240)
    p.put("bot", x - 272, y, 90, "nh")
    p.put("smile", x + 264, y, 90, "nh")
    p.put("smile", x + 176, y + 264, 180, "h")
    p.put("boris", x, y - 264, 0, "h")
    p.put("bot", x + 224, y - 272, 180, "h")
    p.put("shells", x - 96, y - 288)

    # stairs up to the landing by the water
    p.stairs(1504, -1088, 1664, -960, -128, -32, "e", "", 64, COB, 176, "STONE3", riser="STEP4")
    p.area(box(1664, -1200, 1984, -736), -32, 72, "FLOOR5_1 F_SKY1", 192, "BRICK")
    p.area(box(1984, -1200, 2112, -736), -56, 72, "FWATER1 F_SKY1", 192, "BAYOU", face="STONE")
    p.area(box(1776, -736, 1872, -728), -32, 40, "FLOOR5_1 PLANK", 208, "BRICK")
    p.hang("SW1EXIT", 1824, -728, 11)
    p.area(box(1792, -992, 1888, -928), 16, 72, "WFDOCK F_SKY1", 192, "BRICK", face="BROWN96")
    p.put("bot", 1936, -896, 0)
    p.put("boris", 1712, -800, 270, "h")
    p.put("smile", 1920, -1120, 90, "h")
    p.put("bot", 1744, -1152, 90, "h")
    p.put("medkit", 1696, -1056)
    return p


# ---- the boathouse and the steamer ----
def boathouse():
    """Boardwalks over the bayou: through the boathouse to the pier where the Evangeline lies, up the gangway, through the saloon and up its
    stairs to the pilot house. The fishing cabin lies on a second way to the boathouse. She runs too fast for planks, so on her way nobody can
    step off them; anglers can, by the cabin, and wade around the boat and back to the steps by the landing."""
    p = Plan()
    SKY = 448  # above both decks by multiples of 128: so a railing along their edge does not shift the wall below it
    WET, DRY, DECK = ((SKY, f"{flat} F_SKY1", 176, "BAYOU") for flat in ("FWATER1", "WFDOCK", "WFDECKB"))

    # the bayou, along the garden's embankment in the south; the steps from the cellars
    for b in ring(-1136, -688, 1408, 1568, 32):
        p.shore(b, 128, "BAYOU", -64)
    p.area(box(-1104, -656, 1376, 1536), -64, *WET)
    p.shore(box(-1136, -688, -448, -384), 128, "SLADWALL", -64)
    p.shore(box(-448, -688, 1376, -656), 128, "SLADWALL", -64)
    p.shore(box(-64, -688, 256, -656), 128, "BRICK")
    p.area(box(-64, -656, 256, -480), 0, SKY, "FLOOR5_1 F_SKY1", 176, "BRICK", face="SLADWALL", hush=1)
    p.hang("DOOR3", 96, -656)
    p.put("start", 96, -560, 90)
    p.put("lamp", 224, -512)

    # boardwalks, the pier along the hull, steps into the water, the gangway
    PIER = dict(face="PIER", hush=1)
    dock = p.area(box(32, -480, 160, -256), 0, *DRY, **PIER)
    for x0, y0, x1, y1 in ((-832, -256, 672, -128), (544, 64, 672, 288), (-384, 160, 672, 288), (456, -128, 760, 104), (-872, -128, -384, 384)):
        p.more(dock, box(x0, y0, x1, y1))
    pier = p.area(box(-704, 512, 1088, 704), 0, *DRY, **PIER)
    p.more(pier, box(-544, 384, -416, 512))
    p.stairs(256, -656, 320, -512, -64, 0, "w", "", *DRY, face="SLADWALL", rise=24)
    p.stairs(864, 704, 992, 768, 0, 64, "n", "", *DRY, face="BROWN96", rise=24, hush=1)
    for edge in (((-64, -656), (-64, -480), (32, -480), (32, -256), (-832, -256), (-832, -128), (-872, -128)), ((256, -480), (160, -480), (160, -256), (672, -256)),
                 ((-384, -128), (456, -128), (456, 104), (544, 104), (544, 160), (-384, 160)), ((-384, 288), (672, 288)),
                 ((-544, 384), (-544, 512), (-704, 512), (-704, 704), (864, 704), (864, 768)), ((-416, 384), (-416, 512), (1088, 512), (1088, 704), (992, 704), (992, 768))):
        p.rail(*edge, pic="")
    p.put("shotgun", 96, -320)
    p.put("lamp", 144, -144)
    p.put("bot", -320, -192, 180)
    p.put("smile", -592, -216, 180, "h")
    p.put("stim", -800, -224)
    p.put("bot", 352, -176, 45, "h")
    p.put("shells", 624, -224)
    p.put("boris", 480, 224, 90, "h")

    # fishing cabin
    p.cabin(464, -112, 752, 96, 0, 112, "PLANK PLANK", 160, "BROWN96", skin="BROWN96", hush=1)
    for y in (-112, 80):
        p.area(box(560, y, 656, y + 16), 0, 96, "PLANK PLANK", 160, "TRIM", hush=1)
    p.hang("FURN", 736, -16)
    p.area(box(480, -32, 520, 64), 20, 112, "CARPET PLANK", 160, "BROWN96", face="TRIM")
    p.put("medkit", 500, 0)
    p.put("shellbox", 704, 56)
    p.put("bot", 688, -64, 90, "nh")

    # boathouse with its slip, a skiff in it
    IN = "WFDOCK PLANK", 144, "BROWN96"
    p.cabin(-864, -112, -384, 384, 0, 144, *IN, skin="BROWN96")
    p.area(box(-704, 64, -544, 368), -64, 144, "FWATER1 PLANK", *IN[1:])
    p.area(box(-704, 368, -544, 384), -64, 112, "FWATER1 PLANK", *IN[1:], hush=1)
    p.area([(-684, 352), (-684, 232), (-660, 184), (-636, 232), (-636, 352)], -48, 144, "PLANK PLANK", *IN[1:])
    p.door(-816, -112, -688, -96, "DOOR3")
    p.area(box(-400, 160, -384, 288), 0, 112, *IN[:2], "TRIM", hush=1)
    p.area(box(-528, 368, -416, 384), 0, 112, *IN[:2], "TRIM", hush=1)
    p.rail((-704, 368), (-704, 64), (-544, 64), (-544, 368), pic="")
    p.rail((-848, 288), (-720, 288), pic="NET", sink=0, stop=0)
    p.hang("BRNPOIS2", -624, -112)
    p.hang("STABLE", -384, 32)
    p.put("lamp", -432, -64)
    p.put("bot", -480, 32, 90)
    p.put("bot", -768, 208, 90, "h")
    p.put("smile", -464, 288, 90, "h")
    p.put("armor", -624, -64)
    p.put("medkit", -432, 336)
    p.put("shells", -816, 256)

    # the Evangeline: hull and main deck
    p.area([(-640, 768), (-640, 1312), (1024, 1312), (1280, 1040), (1024, 768)], 64, *DECK, face="WPHULL", hush=1)
    p.hang("HULL", -512, 768)
    p.hang("HULL", 256, 768)
    p.rail((-640, 768), (864, 768), pic="RAIL", sink=0)
    p.rail((992, 768), (1024, 768), (1280, 1040), (1024, 1312), (-640, 1312), (-640, 768), pic="RAIL", sink=0)
    p.area(box(-768, 976, -640, 1104), 64, SKY, "PLANK F_SKY1", 176, "BAYOU", face="WHEEL")
    p.area(box(1040, 1088, 1104, 1184), 104, SKY, "PLANK F_SKY1", 176, "BAYOU", face="BROWN96")
    p.put("bot", -208, 624, 90)
    p.put("smile", 144, 640, 0, "h")
    p.put("stim", 352, 576)
    p.put("bot", 480, 608, 0, "nh")
    p.put("boris", 1040, 648, 0, "h")
    p.put("toaster", 1064, 568)
    p.put("shells", 736, 672)
    for x in (-288, 192, 672):
        p.put("lamp", x, 536)
    p.put("bot", -80, 832, 90, "h")
    p.put("smile", 560, 832, 90, "nh")
    p.put("boris", 1088, 1008, 90)
    p.put("smile", 976, 1104, 90, "h")
    p.put("bot", 928, 1216, 90, "h")
    p.put("toaster", 1072, 1216)
    p.put("medkit", 976, 1264)

    # engine room, saloon
    p.cabin(-608, 896, -352, 1184, 64, 128, "FLOOR5_4 COFFER", 144, "BROWNPIP", skin="DECK", free="nsw")
    p.hang("WHEEL", -592, 1040)
    p.hang("BOILER", -368, 1072)
    p.hang("FURN", -368, 976)
    p.veil(box(-432, 944, -368, 1008, 24), glow=64, special=17)
    for y in (896, 1168):
        p.area(box(-544, y, -416, y + 16), 64, 176, "PLANK COFFER", 160, "TRIM")
    p.put("bot", -480, 1088, 90, "nh")
    p.put("smile", -528, 976, 90, "h")
    p.put("shellbox", -400, 1136)
    p.put("bullets", -560, 1136)
    p.cabin(288, 896, 800, 1184, 64, 128, "WFCARPT COFFER", 208, "SALOON", skin="DECK", free="nse")
    p.area(box(352, 1072, 736, 1096), 100, 192, "PLANK COFFER", 208, "SALOON", face="PANEL")
    p.area(box(784, 976, 800, 1104), 64, 176, "WFCARPT COFFER", 208, "TRIM")
    for x in (448, 624):
        p.area(box(x - 24, 936, x + 24, 984), 88, 192, "PLANK COFFER", 208, "SALOON", face="TRIM")
        p.put("tonic", x, 960)
    for x in (512, 576, 640):
        p.put("stim", x, 1032)
    p.put("boris", 560, 1128, 270, "h")
    p.put("bot", 400, 1040, 180, "nh")
    p.put("smile", 336, 944, 90, "h")
    p.put("shells", 736, 944)

    # upper deck, the stairs to it, the funnels
    UP, ROOF = 192, 320
    p.area(box(-352, 896, 32, 1184), UP, ROOF, "WFDECKB F_SKY1", 176, "DECK", face="DECK", crown=2, hush=1)
    p.veil(box(-352, 896, -344, 1184), ceil=UP + 40, wall="WPCLAP")
    p.solid(box(-352, 1120, 32, 1184), "DECK")
    p.rail((-352, 896), (32, 896), pic="RAIL", sink=0)
    HALL = "WFCARPT COFFER", 192, "PAPER2"
    p.cabin(32, 896, 288, 1184, 64, ROOF - 64, *HALL, skin="DECK", free="ns")
    p.stairs(48, 912, 272, 1168, 64, UP, "w", "", UP + 112, *HALL, riser="STEP5")
    p.area(box(272, 976, 304, 1104), 64, 176, *HALL[:2], "TRIM")
    p.area(box(32, 976, 48, 1104), UP, UP + 96, *HALL[:2], "TRIM", riser="STEP5")
    for y in (928, 1152):
        p.solid(box(816, y - 16, 848, y + 16, 8), "REDWALL1")
    p.put("medkit", 0, 1088, 0, "en")
    p.put("bot", -32, 928, 180, "h")
    p.put("bot", -96, 1000, 180, "h")
    p.put("boris", -128, 1072, 180, "nh")
    p.put("smile", -160, 928, 180, "h")

    # pilot house
    p.solid(box(-352, 960, -192, 1120), "WPCLAP")
    HOUSE = "PLANK COFFER", 208, "PANEL"
    p.area(box(-336, 976, -208, 1104), UP, UP + 112, *HOUSE)
    p.area(box(-320, 960, -224, 976), UP, UP + 96, *HOUSE)
    p.area(box(-208, 992, -192, 1088), UP + 32, UP + 96, *HOUSE)
    p.area(box(-344, 992, -336, 1088), UP, UP + 72, *HOUSE)
    p.hang("SW1EXIT", -344, 1040, 11)
    p.area(box(-232, 992, -208, 1088), UP + 24, UP + 112, "CONS1_5 COFFER", 208, "PANEL", face="PANEL")
    p.put("boris", -264, 1056, 45, "enhd")

    # cypresses, a raft with somebody's savings
    for x, y in ((-160, 32), (320, 416), (1216, 416)):
        for r, up in (104, 288), (72, 224):
            p.veil([(x - r, y + 16), (x - 16, y + r), (x + r, y - 16), (x + 16, y - r)], ceil=up, top="GRASS", lintel="BROWNHUG")
        p.solid([(x - 32, y + 8), (x - 8, y + 32), (x + 32, y - 8), (x + 8, y - 32)], "BROWN96")
    p.area(box(1184, -224, 1280, -160), -48, *DRY, riser="PIER", special=9)
    p.put("armlet", 1200, -192)
    p.put("shellbox", 1232, -192)
    p.put("medkit", 1264, -192)
    return p


def water(t):
    """Pond water, picture t of 4 that follow each other; it fits together on all sides."""
    y, x = np.mgrid[:64, :64] * np.pi / 32
    t = t * np.pi / 2
    v = np.sin(x + 2 * y + t) + np.sin(3 * x - y - t + np.sin(2 * y)) + np.sin(2 * x + 4 * y + np.sin(3 * x + t)) + .6 * np.sin(5 * y - 2 * x - t)
    blue = np.array([243, 242, 241, 240, 240, 207, 207, 206, 206, 205, 204, 203, 199, 195], np.uint8)  # night to ripples, in Doom's palette
    return blue[np.clip((v + 3.4) / 6.8 * len(blue), 0, len(blue) - 1).astype(int)].tobytes()


def install(wad):
    """Our levels come first; id's own first one moves behind them, as a yardstick."""
    if "FWATER1" not in wad:  # Doom knows this name and makes the four pictures flow
        i = wad.index("F1_END")
        wad.lumps[i:i] = [[f"FWATER{t + 1}", water(t)] for t in range(4)]
    i = wad.index("E1M1")
    first = [l[1] for l in wad.lumps[i + 1:i + 11]]
    for n, new in enumerate([*(list(plan().lumps().values()) for plan in (house, grounds, cellars, boathouse)), first]):
        i = wad.index(f"E1M{n + 1}")
        wad.lumps[i + 1:i + 11] = [[n, l] for n, l in zip(LUMPS, new)]
