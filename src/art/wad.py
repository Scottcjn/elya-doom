"""Read and write Doom WAD files, pictures and sounds."""
import struct

import numpy as np


class Wad:
    def __init__(self, path):
        b = open(path, "rb").read()
        n, off = struct.unpack_from("<ii", b, 4)
        self.lumps = []
        for i in range(n):
            p, l, name = struct.unpack_from("<ii8s", b, off + 16 * i)
            self.lumps.append([name.rstrip(b"\0").decode("latin1"), b[p:p + l]])
        self.pal = np.frombuffer(self["PLAYPAL"][:768], np.uint8).reshape(256, 3).astype(int)

    def index(self, name):
        return next(i for i, l in enumerate(self.lumps) if l[0] == name)

    def __getitem__(self, name):
        return self.lumps[self.index(name)][1]

    def __contains__(self, name):
        return any(l[0] == name for l in self.lumps)

    def put(self, name, data):
        """Replace a lump, or return False if there is none of that name."""
        for l in self.lumps:
            if l[0] == name:
                l[1] = data
                return True
        return False

    def sprites(self, prefix, new):
        """Swap every picture of one sprite for new ones: {frame+rotation(s): patch}."""
        a, b = self.index("S_START"), self.index("S_END")
        keep = [l for l in self.lumps[a + 1:b] if not l[0].startswith(prefix)]
        self.lumps[a + 1:b] = keep + [[prefix + k, v] for k, v in new.items()]

    def save(self, path):
        data, d, pos, seen = [], [], 12, {}
        for name, l in self.lumps:
            if len(l) > 64 and l in seen:  # the same thing under another name: once is enough
                d.append(struct.pack("<ii8s", seen[l], len(l), name.encode()))
                continue
            seen[l] = pos
            d.append(struct.pack("<ii8s", pos, len(l), name.encode()))
            pad = -len(l) & 3
            data.append(l + b"\0" * pad)
            pos += len(l) + pad
        with open(path, "wb") as f:
            f.write(struct.pack("<4sii", b"IWAD", len(self.lumps), pos))
            f.write(b"".join(data) + b"".join(d))
        return pos + 16 * len(d)


def read_patch(b):
    """-> palette indices (-1 = see-through), left offset, top offset"""
    w, h, lo, to = struct.unpack_from("<hhhh", b)
    a = np.full((h, w), -1, int)
    for x, p in enumerate(struct.unpack_from(f"<{w}i", b, 8)):
        while b[p] != 255:
            top, n = b[p], b[p + 1]
            a[top:top + n, x] = list(b[p + 3:p + 3 + n])
            p += n + 4
    return a, lo, to


def patch(a, left, top):
    """Palette indices (-1 = see-through) -> a Doom picture."""
    h, w = a.shape
    cols = []
    for x in range(w):
        c, y = b"", 0
        while y < h:
            if a[y, x] < 0:
                y += 1
                continue
            e = y
            while e < h and a[e, x] >= 0 and e - y < 128:
                e += 1
            run = bytes(int(v) for v in a[y:e, x])
            c += bytes([y, len(run), run[0]]) + run + bytes([run[-1]])
            y = e
        cols.append(c + b"\xff")
    ptr, p = [], 8 + 4 * w
    for c in cols:
        ptr.append(p)
        p += len(c)
    return struct.pack("<hhhh", w, h, left, top) + struct.pack(f"<{w}i", *ptr) + b"".join(cols)


def to_palette(rgba, pal, skip=()):
    """An RGBA picture in Doom's 256 colours, nearest match by eye (weighted RGB)."""
    a = np.asarray(rgba).astype(int)
    p = pal.copy()
    if skip:
        p[list(skip)] = 10 ** 5
    d = a[..., None, :3] - p[None, None]
    rm = (a[..., None, 0] + p[None, None, :, 0]) / 2
    e = (2 + rm / 256) * d[..., 0] ** 2 + 4 * d[..., 1] ** 2 + (2 + (255 - rm) / 256) * d[..., 2] ** 2
    i = e.argmin(-1)
    i[a[..., 3] < 128] = -1
    return i


def to_rgba(ix, pal):
    a = np.zeros(ix.shape + (4,), np.uint8)
    a[..., :3] = pal[np.maximum(ix, 0)]
    a[..., 3] = np.where(ix < 0, 0, 255)
    return a


def sound(samples, rate=11025):
    """Mono samples in -1..1 -> a Doom sound."""
    u = (np.clip(samples, -1, 1) * 127 + 128).astype(np.uint8)
    u = np.concatenate([np.full(16, u[0]), u, np.full(16, u[-1])]).astype(np.uint8)
    return struct.pack("<HHI", 3, rate, len(u)) + u.tobytes()
