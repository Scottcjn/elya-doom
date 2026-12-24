"""Elya's own hands for the fist, the pistol, the shotgun and the chainsaw, in place of Doom guy's burly arm.

A slender hand with a small gold ring, a white lace cuff and a navy sleeve with pearl buttons, made the way id made
theirs, from a small model: smoothly joined capsules and balls (distance functions), ray-marched with numpy from her
eye, lit softly from the upper left, drawn at twice the size, shrunk, and given Doom's colours by material.
On the guns id's gun stays, pump and all; only his hands go.
"""
import numpy as np
from PIL import Image, ImageDraw

from wad import patch, read_patch

SKIN, NAIL, GOLD, LACE, NAVY, PEARL, GRIP = range(7)
RAMP = {SKIN: [49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70],
        NAIL: [48, 48, 49, 50, 51, 52, 53, 55, 57, 59, 61, 63],
        GOLD: [231, 160, 161, 162, 163, 164, 165, 166, 167],
        LACE: [4, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96],
        NAVY: [200, 202, 203, 204, 204, 205, 205, 206, 206, 207, 207, 241, 242, 243, 244, 245],
        PEARL: [4, 4, 80, 81, 83, 85, 87, 89, 91, 93],
        GRIP: [100, 102, 104, 106, 108, 110, 111, 5, 6, 7, 0]}
TONE = {SKIN: (1.1, .05, .85), NAIL: (1.1, .1, 1), GOLD: (1.1, .2, 1), LACE: (1.02, .05, 1.25), NAVY: (1.2, 0, .7), PEARL: (1.25, .2, 1), GRIP: (1.2, .1, 1)}
LIGHT = np.array([-.55, .7, -.45]) / np.linalg.norm([-.55, .7, -.45])
F = np.float32  # the ray-marching runs in single precision: twice as fast, and close enough


def rot(axis, deg):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def chain(d, k):
    """Smooth union of the rows of d."""
    o = d[0]
    for r in d[1:]:
        o = smin(o, r, k)
    return o


def capsules(P, C):
    """Distances from points P (3, n) to capsules C (m, 8: a, b, r1, r2) whose radius goes from r1 to r2 -> (m, n)."""
    x, y, z = P
    c = C[:, :, None].astype(F)
    bx, by, bz = c[:, 3] - c[:, 0], c[:, 4] - c[:, 1], c[:, 5] - c[:, 2]
    px, py, pz = x - c[:, 0], y - c[:, 1], z - c[:, 2]
    h = np.clip((px * bx + py * by + pz * bz) / (bx * bx + by * by + bz * bz), 0, 1)
    px, py, pz = px - bx * h, py - by * h, pz - bz * h
    return np.sqrt(px * px + py * py + pz * pz) - (c[:, 6] + (c[:, 7] - c[:, 6]) * h)


def ellipsoid(P, c, R, r):
    """Distance, near enough, to an ellipsoid: centre c, axes the columns of R, radii r."""
    q = (R.T / r[:, None]).astype(F) @ (P - c[:, None].astype(F))
    k0 = np.sqrt((q * q).sum(0))
    k1 = np.sqrt(((q / r[:, None].astype(F)) ** 2).sum(0))
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


class Arm:
    """Hand, cuff and sleeve in the arm's frame, in cm: x along the forearm towards the hand (the wrist at 0),
    z out of the back of the hand, y towards the thumb. Seen by a camera with x right, y up, z away it is a left hand."""

    FINGERS = (  # knuckle, lengths of the three bones, radii at knuckle, middle joints and tip
        ((8.0, 2.3, .25), (3.9, 2.2, 1.7), (.78, .68, .6, .5)),
        ((8.3, .75, .3), (4.3, 2.6, 1.8), (.8, .7, .62, .52)),
        ((8.0, -.8, .22), (4.0, 2.4, 1.75), (.75, .66, .58, .49)),
        ((7.3, -2.3, .05), (3.2, 1.8, 1.6), (.66, .57, .51, .44)))

    def __init__(self, curl=((86, 105, 70),) * 4, thumb="fist", flex=0, dev=0, sleeve=-1.7, seam=0, lace=1., grip=None, spread=(5, 0, -4, -9)):
        self.R = rot((0, 0, 1), dev) @ rot((0, 1, 0), flex)  # hand frame -> arm frame
        self.sleeve, self.seam, self.lace = sleeve, np.radians(seam), lace
        self.grip = grip and (self.R @ np.array(grip[0], float), self.R @ rot((0, 0, 1), grip[2]), np.array(grip[1], float))
        H = lambda p: self.R @ np.asarray(p, float)
        base = ((1.5, 1.2, 0, .6, .76), (1.6, .4, .1, .6, .78), (1.5, -.5, 0, .58, .74), (1.4, -1.2, -.1, .55, .68))
        palm = [[*H(b[:3]), *H(f[0]), *b[3:]] for b, f in zip(base, self.FINGERS)]
        palm += [[-4.5, s * .7, -.1, *H((.4, s * .62, 0)), 1.5, 1.4] for s in (1, -1)]  # the wrist
        self.caps, self.ells, self.nails, self.joints = {"palm": palm}, [], [], []
        for c, r, R in (((4.5, .1, -.5), (3.2, 2.75, .9), np.eye(3)), ((3.4, 2.3, -1.5), (2.5, 1.15, 1.15), rot((0, 0, 1), 22) @ rot((0, 1, 0), 25)),
                        ((3.6, -1.9, -.55), (2.6, .8, .75), np.eye(3)), ((5.3, 2.5, -1.3), (1.9, .75, 1.0), rot((0, 1, 0), 20))):
            self.ells.append((H(c), self.R @ R, np.array(r, float)))
        for i, ((k, L, rad), cu, sp) in enumerate(zip(self.FINGERS, curl, spread)):
            d0 = rot((0, 0, 1), sp) @ np.array([1., 0, 0])
            ax = np.cross([0, 0, 1], d0)
            J, ang, bones = [np.array(k, float)], 0, []
            for n in range(3):
                ang += cu[n]
                J.append(J[-1] + L[n] * (rot(ax, ang) @ d0))
                bones.append([*H(J[n]), *H(J[n + 1]), rad[n] * (.97 if n else 1), rad[n + 1]])
            self.caps[f"f{i}"] = bones
            self.joints.append([H(j) for j in J])
            up = rot(ax, ang) @ np.array([0, 0, 1.])
            self.nail(H(J[2] + .64 * (J[3] - J[2]) + up * rad[3] * .78), self.R @ rot(ax, ang) @ d0, self.R @ up, rad[3])
        j = self.joints[2]
        self.ring = (j[0] + .27 * (j[1] - j[0]), (j[1] - j[0]) / np.linalg.norm(j[1] - j[0]), .73)
        T, up = self.thumb(thumb)
        rt = (1.0, .84, .74, .6)
        self.caps["th"] = [[*T[n], *T[n + 1], rt[n], rt[n + 1]] for n in range(3)]
        d = (T[3] - T[2]) / np.linalg.norm(T[3] - T[2])
        up = up - np.dot(up, d) * d
        up /= np.linalg.norm(up)
        self.nail(T[2] + .64 * (T[3] - T[2]) + up * rt[3] * .8, d, up, rt[3])
        self.groups = [(n, np.array(c, F)) for n, c in self.caps.items()]
        allc = np.concatenate([g for _, g in self.groups])
        pts = np.concatenate([allc[:, :3], allc[:, 3:6]])
        if self.grip:
            c, R, h = self.grip
            pts = np.concatenate([pts, [c + R @ (h * np.array(s)) for s in np.ndindex(2, 2, 2) for s in [np.array(s) * 2 - 1]]])
        self.hc = (pts.min(0) + pts.max(0)) / 2
        self.hr = np.linalg.norm(pts - self.hc, axis=1).max() + 1.3

    def nail(self, c, d, up, r):
        self.nails.append((c, np.stack([d, np.cross(up, d), up], 1), np.array([.5, r * .78, .14])))

    def thumb(self, kind):
        """The thumb's four joints in the arm frame, and the way its nail faces."""
        if kind == "fist":  # against the side of the first finger, the tip across the middle bones of the first two
            return [self.R @ np.array(p) for p in ((2.2, 1.9, -1.4), (5.2, 3.15, -3.0), (7.2, 2.6, -4.85), (7.1, .5, -5.0))], self.R @ np.array([.3, 0, -1])
        return [self.R @ np.asarray(p, float) for p in kind[:4]], self.R @ np.asarray(kind[4], float)

    def skin(self, P):
        d = {n: capsules(P, c) for n, c in self.groups}
        palm = chain(np.concatenate([d["palm"]] + [ellipsoid(P, *e)[None] for e in self.ells]), .65)
        own = np.stack([chain(d[n], .2) for n, _ in self.groups if n != "palm"])
        parts = np.stack([smin(palm, f, .5 if i < 4 else .7) for i, f in enumerate(own)])
        s, i = parts.min(0), parts.argmin(0)
        return s, np.where(np.take_along_axis(own, i[None], 0)[0] < s + .1, i + 1, 0)

    def jewels(self, P):
        c, a, R = self.ring
        q = P - c[:, None].astype(F)
        h = (q * a[:, None].astype(F)).sum(0)
        rad = np.sqrt(np.maximum((q * q).sum(0) - h * h, 0))
        ring = np.sqrt((rad - R) ** 2 + h * h) - .17
        nail = np.min([ellipsoid(P, *n) for n in self.nails], 0)
        return nail, ring

    def cloth(self, P):
        x, y, z = P
        th = np.arctan2(z, y)
        r = np.sqrt(y * y + (z / .86) ** 2)
        e = self.sleeve
        u = np.maximum(e - x, 0)
        R = 2.72 + .065 * u + np.where(u < 3.2, .1, .1 + (.3 * np.sin(4 * th + .35 * x) + .2 * np.sin(1.5 * x) * np.exp(-(u - 6) ** 2 / 12)) * np.clip((u - 3.2) / 1.5, 0, 1))
        navy = np.maximum(np.maximum((r - R) * .75, x - e), -27 - x)
        x0 = e - .5
        L = 2.1 * self.lace + .3 * np.cos(9 * (th - self.seam))
        k = np.clip((x - x0) / L, 0, 1)
        Rr = 2.42 + 1.1 * k ** 1.3 + .25 * np.sin(10 * th + 2 * x) * k
        lace = np.maximum(np.maximum((np.abs(r - Rr) - .1) * .55, x0 - x), x - x0 - L)
        bx = (e - .7 - .95 * np.arange(3)).astype(F)[:, None]
        by, bz = F(2.84 * np.cos(self.seam)), F(2.44 * np.sin(self.seam))
        pearl = np.sqrt((x - bx) ** 2 + (y - by) ** 2 + (z - bz) ** 2).min(0) - .25
        return navy, lace, pearl

    def held(self, P):
        """The grip of whatever she holds: a rounded box."""
        c, R, h = self.grip
        q = np.abs((R.T @ (P - c[:, None])).astype(F)) - (h[:, None] - .5)
        return np.sqrt((np.maximum(q, 0) ** 2).sum(0)) + np.minimum(q.max(0), 0) - .5

    def bound(self, P):
        """A cheap lower bound of the distance: a ball round the hand, a fat tube round the sleeve."""
        x, y, z = P
        hand = np.sqrt(((P - self.hc[:, None].astype(F)) ** 2).sum(0)) - self.hr
        xs = np.clip(x, -27, self.sleeve + 2.6)
        return np.minimum(hand, np.sqrt((x - xs) ** 2 + y * y + z * z) - 6.5)

    def sdf(self, P, full=False):
        n = P.shape[1]
        hb = np.sqrt(((P - self.hc[:, None].astype(F)) ** 2).sum(0)) - self.hr
        near = np.ones(n, bool) if full else hb < .3
        m = np.empty((7, n), F)
        m[:3] = hb
        part = np.zeros(n, int)
        if near.any():
            Q = P[:, near]
            s, pt = self.skin(Q)
            m[0, near], (m[1, near], m[2, near]), part[near] = s, self.jewels(Q), pt
        x, y, z = P
        cb = np.maximum(np.maximum(x - self.sleeve - 2.6, -28 - x), np.sqrt(y * y + z * z) - 6.2)
        m[3:] = cb
        near = np.ones(n, bool) if full else cb < .3
        if near.any():
            m[4, near], m[3, near], m[5, near] = self.cloth(P[:, near])
        m[6] = self.held(P) if self.grip else 1e3
        return (m.min(0), m.argmin(0), part) if full else m.min(0)


FOCAL = 240  # pixels; the eye sits at the origin looking along z, the middle of the screen is (160, 100)


def look(fwd, up=(0, 1, 0), roll=0):
    """The arm frame in eye space: x along fwd, z (back of the hand) towards up, turned by roll about fwd."""
    x = np.asarray(fwd, float) / np.linalg.norm(fwd)
    z = np.asarray(up, float) - np.dot(up, x) * x
    z = rot(x, roll) @ (z / np.linalg.norm(z))
    return np.stack([x, np.cross(z, x), z], 1)


def render(arm, view, wrist, box=(0, 0, 320, 200), ss=2):
    """Ray-march the arm from the eye. view: arm frame -> eye space (x right, y up, z ahead); wrist: where the wrist
    is, in cm. -> per screen pixel in box: cover, material, part, brightness, depth."""
    x0, y0, x1, y1 = box
    W, H = (x1 - x0) * ss, (y1 - y0) * ss
    U, V = np.meshgrid((np.arange(W) + .5) / ss + x0 - 160, (np.arange(H) + .5) / ss + y0 - 100)
    D = np.stack([U.ravel() / FOCAL, -V.ravel() / FOCAL, np.ones(U.size)])
    D /= np.linalg.norm(D, axis=0)
    Ra = view.T  # eye -> arm
    o, d = (Ra @ -np.asarray(wrist, float)).astype(F), (Ra @ D).astype(F)
    far = np.linalg.norm(wrist) + 40
    t = np.full(U.size, 1., F)
    live = np.arange(U.size)
    for _ in range(40):  # first to the bounding shapes, cheaply
        dist = arm.bound(o[:, None] + d[:, live] * t[live])
        t[live] += dist
        live = live[(dist > .05) & (t[live] < far)]
    hit = np.zeros(U.size, bool)
    live = np.nonzero((arm.bound(o[:, None] + d * t) < .1) & (t < far))[0]
    for _ in range(70):
        dist = arm.sdf(o[:, None] + d[:, live] * t[live])
        t[live] += dist * .9
        h = dist < .012
        hit[live[h]] = True
        live = live[~h & (t[live] < far)]
        if not live.size:
            break
    ix = np.nonzero(hit)[0]
    for _ in range(3):
        t[ix] += arm.sdf(o[:, None] + d[:, ix] * t[ix])
    p = o[:, None] + d[:, ix] * t[ix]
    _, mat, part = arm.sdf(p, True)
    n = np.zeros_like(p)
    for k in ((1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1)):
        k = np.array(k, F)[:, None]
        n += k * arm.sdf(p + k * .015)
    n /= np.maximum(np.linalg.norm(n, axis=0), 1e-6)
    nw = view @ n
    ao = np.ones(ix.size, F)
    for hh, w in ((.25, .45), (.6, .3), (1.1, .18)):
        ao -= w * np.clip(hh - arm.sdf(p + n * hh), 0, None) / hh
    ao = np.clip(ao, 0, 1)
    wrap = np.choose(mat, [.35, .2, .1, .55, .15, .3, .1])
    dif = np.clip(((nw.T @ LIGHT) + wrap) / (1 + wrap), 0, 1) * (.4 + .6 * ao)
    hv = LIGHT + np.array([0, 0, -1.])
    hv /= np.linalg.norm(hv)
    spec = np.clip(nw.T @ hv, 0, 1) ** np.choose(mat, [18, 30, 40, 10, 8, 40, 20]) * np.choose(mat, [.15, .35, .9, .1, .15, .9, .4]) * ao
    amb = (.28 + .12 * nw[1]) * ao
    b = np.clip(amb + .78 * dif + spec, 0, 1.2)
    buf = np.full((5, U.size), np.nan)
    buf[0, ix], buf[1, ix], buf[2, ix], buf[3, ix], buf[4, ix] = 1, mat, part, b, t[ix]
    buf = buf.reshape(5, y1 - y0, ss, x1 - x0, ss).transpose(0, 1, 3, 2, 4).reshape(5, y1 - y0, x1 - x0, ss * ss)
    mats = np.nan_to_num(buf[1], nan=-1).astype(int)
    out = {"cov": np.nan_to_num(buf[0]).mean(-1), "mat": np.stack([(mats == m).sum(-1) for m in range(7)]).argmax(0)}
    sel = mats == out["mat"][..., None]
    out["b"] = np.where(sel, np.nan_to_num(buf[3]), 0).sum(-1) / np.maximum(sel.sum(-1), 1)
    parts = np.nan_to_num(buf[2], nan=-1).astype(int)
    out["part"] = np.stack([(parts == m).sum(-1) for m in range(7)]).argmax(0)
    hi, lo = np.where(parts > 0, parts, -1).max(-1), np.where(parts > 0, parts, 99).min(-1)
    out["mix"] = (hi > 0) & (lo != hi)
    out["z"] = np.where(np.isnan(buf[4]), np.inf, buf[4]).min(-1)
    return out


def paint(r, cut=.45):
    """Rendered buffers -> palette indices (-1 = see-through), with crease lines between fingers and a dark rim."""
    on = r["cov"] >= cut
    mat, b, z = r["mat"], r["b"], r["z"]
    lv = np.zeros(on.shape)
    for m, ramp in RAMP.items():
        k = mat == m
        hi, lo, g = TONE[m]
        lv[k] = np.clip((hi - b[k]) / (hi - lo), 0, 1) ** g * (len(ramp) - 1)
    crease = on & r["mix"] & (mat == SKIN)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        sh = lambda q: np.roll(np.roll(q, -dy, 0), -dx, 1)
        crease |= on & sh(on) & (mat == SKIN) & (sh(mat) == SKIN) & (z > sh(z) + .6)
    lv = np.where(crease, lv + 4, lv)
    edge = on & ~(np.roll(on, 1, 0) & np.roll(on, -1, 0) & np.roll(on, 1, 1) & np.roll(on, -1, 1))
    lv = np.where(edge, lv + 3, lv)
    y, x = np.indices(on.shape)
    lv += (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])[y % 4, x % 4] / 16 - .47) * np.where(mat == NAVY, .9, .5)
    a = np.full(on.shape, -1)
    for m, ramp in RAMP.items():
        k = on & (mat == m)
        a[k] = np.array(ramp)[np.clip(np.round(lv[k]).astype(int), 0, len(ramp) - 1)]
    return a


def at(sx, sy, z):
    """The point z cm ahead of the eye that shows at (sx, sy) on the 320x200 screen."""
    return np.array([(sx - 160) * z / FOCAL, -(sy - 100) * z / FOCAL, z])


def screen_box(arm, view, wrist):
    """Where on the screen the arm can show, a little wider than the screen: the weapon bobs 16 pixels each way."""
    th = np.linspace(0, 2 * np.pi, 24)
    pts = [arm.hc + arm.hr * np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)]) for a in th for b in np.linspace(-1.5, 1.5, 9)]
    pts += [np.array([x, 6.5 * np.cos(a), 6.5 * np.sin(a)]) for x in np.linspace(-27, arm.sleeve + 2.6, 30) for a in th]
    P = (view @ np.array(pts).T).T + wrist
    P = P[P[:, 2] > 2]
    u, v = 160 + FOCAL * P[:, 0] / P[:, 2], 100 - FOCAL * P[:, 1] / P[:, 2]
    return max(-24, int(u.min()) - 1), max(0, int(v.min()) - 1), min(344, int(u.max()) + 2), min(200, int(v.max()) + 2)


def place(arm, hand, point, where):
    """Turn the hand to hand (hand frame -> eye space) and put a point of it (hand frame) at where (eye space)."""
    return hand @ arm.R.T, where - hand @ np.asarray(point, float)


def shoot(arm, view, wrist, ss=2):
    """-> palette picture of the arm on the screen, with 24 pixels spare at each side."""
    x0, y0, x1, y1 = screen_box(arm, view, wrist)
    a = np.full((200, 368), -1)
    a[y0:y1, x0 + 24:x1 + 24] = paint(render(arm, view, wrist, (x0, y0, x1, y1), ss))
    return a


def sprite(a):
    """A picture on the screen (24 pixels spare at each side) -> weapon patch; a weapon's own place is x 1, y 32."""
    ys, xs = np.nonzero(a >= 0)
    x0, y0 = xs.min(), ys.min()
    return patch(a[y0:ys.max() + 1, x0:xs.max() + 1], 1 - (x0 - 24), 32 - y0)


PUNCH = {  # the way the forearm points, its turn about itself, where the middle of the fist is
    "A": ((.45, .6, .66), 20, at(180, 158, 36)),
    "B": ((.45, .55, .7), 10, at(100, 168, 33)),
    "C": ((.7, .3, .65), 345, at(140, 146, 37)),
    "D": ((.78, .18, .6), 330, at(172, 124, 40))}


def fist():
    arm = Arm()
    return {f + "0": sprite(shoot(arm, *place(arm, look(fwd, (0, 1, 0), roll), (5.5, 0, -1.5), c))) for f, (fwd, roll, c) in PUNCH.items()}


def gun(a):
    """id's gun in one of their pictures: what is not skin and hangs together with the topmost of it."""
    m = (a >= 0) & ((a < 48) | (a > 79))
    g = np.zeros_like(m)
    todo = [tuple(np.argwhere(m)[0])]
    while todo:
        y, x = todo.pop()
        if 0 <= y < m.shape[0] and 0 <= x < m.shape[1] and m[y, x] and not g[y, x]:
            g[y, x] = True
            todo += [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    return g


PISTOL = dict(curl=((52, 78, 48), (55, 80, 46), (58, 80, 44), (62, 80, 42)), flex=-12, dev=-34, lace=.75, grip=((6.8, -1.5, -2.9), (2.3, 5.0, 1.4), 15),
              thumb=((2.2, 1.9, -1.4), (5.0, 2.9, -3.2), (7.4, 3.0, -4.6), (9.4, 3.0, -5.1), (0, .5, -1)))


def held(wad, name, arm, hand, point, z):
    """id's gun from one of their pictures, in her hand instead of his: the hand's point goes under the gun's middle."""
    a, lo, to = read_patch(wad[name])
    g = gun(a)
    ys, xs = np.nonzero(g)
    sx, sy = 1 - lo + (xs.min() + xs.max()) / 2, 32 - to + ys.max()
    out = shoot(arm, *place(arm, hand, point, at(sx, sy, z)))
    for y, x in zip(ys, xs):
        out[32 - to + y, 1 - lo + x + 24] = a[y, x]
    return out


def pistol(wad):
    arm = Arm(**PISTOL)
    hand = look((0, .1, 1), (0, 1, 0), 75)
    return {f + "0": sprite(held(wad, "PISG" + f + "0", arm, hand, (6.8, 3.4, -2.9), z)) for f, z in zip("ABCDE", (30, 27, 28, 28, 25))}


def frame(x, y, mirror=False):
    """A hand frame in eye space from the fingers' way and the thumb's way; mirrored, it is a right hand."""
    x = np.asarray(x, float) / np.linalg.norm(x)
    y = np.asarray(y, float) - np.dot(y, x) * x
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y) * (-1 if mirror else 1)], 1)


def poly(shape, *ps):
    """Polygons drawn by hand on one of id's pictures -> a mask of that size."""
    im = Image.new("1", shape[::-1])
    for p in ps:
        ImageDraw.Draw(im).polygon(p, fill=1)
    return np.asarray(im)


def near(m, n):
    """The mask and n pixels round it."""
    for _ in range(n):
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    return m


PUMP = dict(curl=((18, 85, 55), (14, 88, 55), (14, 88, 52), (16, 85, 50)), flex=-40, dev=35, lace=.8, spread=(1, 0, -1, -3),
            thumb=((2.2, 1.9, -1.4), (4.8, 2.6, -3.0), (7.0, 2.0, -4.2), (8.8, 1.2, -4.6), (0, .3, -1)))
STOCK = dict(PISTOL, grip=None)
SHOTGUN = {  # his hands and the pump, which stays (polygons on his picture); her hands, behind the gun (0) or in front (1):
    # pose, right hand?, fingers' way, thumb's way, a point of the hand, where it goes on his picture, how far (cm), layer
    "A": ([[(14, 19), (29, 19), (29, 27), (23, 40), (17, 60), (0, 60), (0, 40), (6, 26)],
           [(54, 19), (59, 19), (66, 32), (71, 50), (71, 60), (64, 60), (60, 44), (56, 30)]], (),
          [(STOCK, False, (0, .1, 1), (0, 1, 0), (6.8, 3.4, -2.9), (42, 36), 20, 0)]),
    "B": ([[(14, 121), (15, 98), (21, 72), (24, 58), (36, 54), (52, 55), (55, 62), (51, 121)],
           [(73, 42), (84, 35), (101, 38), (111, 48), (118, 62), (118, 76), (110, 91), (95, 101), (80, 101), (74, 80)]],
          [[(67, 21), (78, 21), (81, 40), (78, 60), (70, 60), (67, 40)]],
          [(STOCK, False, (0, .35, 1), (0, 1, -.2), (6.8, 3.4, -2.9), (50, 70), 22, 0),
           (PUMP, True, (-1, .15, .3), (.05, -1, -.45), (12.5, .75, -.6), (80, 62), 30, 1)]),
    "C": ([[(37, 33), (60, 32), (78, 40), (88, 55), (88, 129), (67, 129), (58, 106), (40, 100), (38, 72)]],
          [[(29, 27), (39, 27), (39, 44), (29, 44)], [(35, 70), (44, 68), (48, 96), (37, 96)]],
          [(PUMP, True, (-1, .15, .25), (.05, -1, -.45), (12.5, .75, -.6), (45, 57), 26, 1)]),
    "D": ([[(40, 32), (62, 32), (86, 44), (108, 58), (114, 70), (114, 119), (90, 119), (78, 101), (58, 96), (48, 90), (44, 66)]],
          [[(29, 29), (42, 29), (44, 46), (31, 46)], [(46, 71), (58, 71), (62, 98), (48, 98)]],
          [(PUMP, True, (-1, .3, .25), (.25, -1, -.45), (12.5, .75, -.6), (52, 56), 22, 1)])}
BAR = dict(PUMP, flex=-38, dev=32)
SAW = {f: ([[(0, 55), (0, 40), (12, 30), (28, 18), (48, 16), (66, 19), (79, 26), (78, 42), (50, 46), (32, 55)],
            [(100, 55), (100, 38), (110, 34), (124, 37), (140, 40), (140, 55)]], (),
           [(BAR, False, (1, .25, .35), (0, -1, 0), (12.5, .75, -.6), (60, 31), 58, 1),
            (STOCK, True, (0, .2, 1), (0, 1, 0), (6.8, 3.4, -2.9), (118, 44), 58, 0)]) for f in "AB"}
SAW.update({f: ([[(0, 89), (0, 75), (15, 66), (35, 56), (55, 56), (68, 62), (72, 72), (70, 82), (55, 89)],
                 [(105, 89), (106, 77), (118, 74), (135, 76), (150, 80), (150, 89)]], (),
                [(BAR, False, (1, .25, .35), (0, -1, 0), (12.5, .75, -.6), (62, 71), 46, 1),
                 (STOCK, True, (0, .2, 1), (0, 1, 0), (6.8, 3.4, -2.9), (125, 82), 46, 0)]) for f in "CD"})


def swap(wad, prefix, table):
    """id's pictures with his hands taken out and hers put in."""
    out = {}
    for f, (hand, pump, hers) in table.items():
        a, lo, to = read_patch(wad[prefix + f + "0"])
        x0, y0 = 1 - lo + 24, 32 - to
        kept = poly(a.shape, *pump) if pump else np.zeros(a.shape, bool)
        his = poly(a.shape, *hand) & (a >= 0) & ~kept
        if prefix + f == "SHTGA":  # left of the gun his hand only shows beside it: what is grey or black there is gun
            his &= ~(poly(a.shape, hand[0]) & np.isin(a, [0, 3, 5, 6, 7, 8] + list(range(80, 112))))
        g = np.where(his, -1, a)
        layers = [np.full((200, 368), -1) for _ in range(2)]
        for pose, mirror, x, y, point, (sx, sy), z, front in hers:
            arm = Arm(**pose)
            pic = shoot(arm, *place(arm, frame(x, y, mirror), point, at(sx + x0 - 24, sy + y0, z)))
            layers[front][pic >= 0] = pic[pic >= 0]
        grow = g.copy()
        for _ in range(3):  # where his hand was and hers is not, the gun round it grows in a little
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nb = np.roll(np.roll(grow, dy, 0), dx, 1)
                grow = np.where((grow < 0) & his & (nb >= 0), nb, grow)
        o, ok = layers[0].copy(), np.ones((200, 368), bool)
        sub = o[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]
        sub[g >= 0] = g[g >= 0]
        ok[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = his | kept | ((g < 0) & (np.arange(a.shape[1]) >= np.argmax(his.any(0))))  # not past the gun
        ok &= layers[1] >= 0
        o[ok] = layers[1][ok]
        fill = his & (sub < 0) & (grow >= 0)
        sub[fill] = grow[fill]
        mine = (layers[0] >= 0) | (layers[1] >= 0)  # narrow gaps between her hand and the gun: shadow
        sub[his & (sub < 0) & near(mine, 2)[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] & near(g >= 0, 3)] = 0
        out[f + "0"] = sprite(o)
    return out


def install(wad):
    wad.sprites("PUNG", fist())
    wad.sprites("PISG", pistol(wad))
    wad.sprites("SHTG", swap(wad, "SHTG", SHOTGUN))
    wad.sprites("SAWG", swap(wad, "SAWG", SAW))
