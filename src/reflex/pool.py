"""Practice arena: n copies of Doom stepped in parallel."""
import ctypes as C
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NOBS, NEV = 141, 12  # 136 senses and her own last move
EV = "progress kills dealt taken items reached died exited wasted use_bad dawdled focus".split()
HEADS = (13, 3, 3, 2, 2)


class Pool:
    def __init__(self, n, threads=12, wad=None):
        self.L = C.CDLL(os.path.join(ROOT, "build/native/libpool.so"))
        self.n = n
        self.obs = np.zeros((n, NOBS), np.float32)
        self.ev = np.zeros((n, NEV), np.float32)
        self.done = np.zeros(n, np.uint8)
        keep = os.dup(1)  # Doom's startup chatter, n times over
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        ok = self.L.pool_open(os.path.join(ROOT, "build/native/libarena.so").encode(), (wad or os.environ.get("DOOM_WAD") or os.path.join(ROOT, "build/doom1.wad")).encode(), n, threads, b"/dev/shm")
        C.CDLL(None).fflush(None)
        os.dup2(keep, 1)
        assert ok

    def config(self, maps=(1,), lo=3, hi=4, evaluate=0, auto=1):
        self.L.pool_config((C.c_int * len(maps))(*maps), len(maps), lo, hi, evaluate, auto)

    def reset(self):
        self.L.pool_reset(self.obs.ctypes.data_as(C.c_void_p))
        return self.obs

    def step(self, a):
        a = np.ascontiguousarray(a, np.uint8)
        self.L.pool_step(a.ctypes.data_as(C.c_void_p), self.obs.ctypes.data_as(C.c_void_p), self.ev.ctypes.data_as(C.c_void_p), self.done.ctypes.data_as(C.c_void_p))
        return self.obs, self.ev, self.done

    def info(self, i):
        o = (C.c_int * 12)()
        self.L.pool_info(int(i), o)
        return list(o)

    def nav(self, i):
        o = (C.c_int * 4)()
        return self.L.pool_nav(int(i), o), list(o)

    def goal(self, i, kind, arg=0, stance=0):
        self.L.pool_goal(int(i), kind, arg, stance)
