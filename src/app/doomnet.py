"""Python handle on Doom-in-the-weights (build/libdoom.so)."""
import ctypes as C
import os
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Doom's own key codes
K = {"right": 0xAE, "left": 0xAC, "up": 0xAD, "down": 0xAF, "strafel": 0xA0, "strafer": 0xA1, "use": 0xA2,
     "fire": 0xA3, "esc": 27, "enter": 13, "tab": 9, "shift": 0x80 + 0x36, "alt": 0x80 + 0x38, "backspace": 0x7F,
     "f1": 0x80 + 0x3B, "f5": 0x80 + 0x3F, "f6": 0x80 + 0x40, "f9": 0x80 + 0x43, "f10": 0x80 + 0x44, "f11": 0x80 + 0x57,
     "-": ord("-"), "=": ord("="), "y": ord("y"), "n": ord("n"), "space": ord(" ")}


class Doom:
    def __init__(self, ckpt=None):
        L = self.L = C.CDLL(os.path.join(ROOT, "build", "libdoom.so"))
        L.doom_open.restype = C.c_void_p
        for f, r in (("doom_tokens", C.c_uint64), ("doom_instrs", C.c_uint64), ("doom_error", C.c_char_p),
                     ("doom_break", C.c_double), ("doom_peek", C.c_uint32), ("doom_vocab", C.c_uint32), ("doom_memory", C.c_void_p)):
            getattr(L, f).restype = r
        L.doom_boot.argtypes = [C.c_void_p, C.c_char_p, C.c_int]
        L.doom_key.argtypes = [C.c_void_p, C.c_int, C.c_int]
        L.doom_rgb.argtypes = [C.c_void_p, C.c_char_p]
        L.doom_console.argtypes = [C.c_void_p, C.c_char_p, C.c_int]
        L.doom_break.argtypes = [C.c_void_p, C.c_uint32, C.c_double]
        L.doom_peek.argtypes = [C.c_void_p, C.c_uint32]
        L.doom_ask.argtypes = [C.c_void_p]
        L.doom_realtime.argtypes = [C.c_void_p, C.c_int]
        L.doom_goal.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
        L.doom_reflex_load.argtypes = [C.c_void_p, C.c_char_p]
        L.doom_reflex_view.argtypes = [C.c_void_p] * 5
        L.doom_mouse.argtypes = L.doom_mind.argtypes = [C.c_void_p, C.c_int]
        L.doom_reflex.argtypes = L.doom_reflex_off.argtypes = [C.c_void_p]
        L.doom_sounds.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int]
        for f in ("doom_memory", "doom_frame", "doom_tokens", "doom_instrs", "doom_error", "doom_vocab"):
            getattr(L, f).argtypes = [C.c_void_p]
        self.d = L.doom_open((ckpt or os.path.join(ROOT, "build", "doom.safetensors")).encode())
        n = L.doom_names(C.c_void_p(self.d), None, 0)
        b = C.create_string_buffer(n + 1)
        L.doom_names(C.c_void_p(self.d), b, n + 1)
        self.names = b.raw[:n].decode().split("\n")
        self._hits = (C.c_uint32 * len(self.names))()
        self._rgb = C.create_string_buffer(320 * 200 * 3)
        self._txt = C.create_string_buffer(1 << 16)
        self._how, self._snd = (C.c_uint32 * 128)(), C.create_string_buffer(1 << 18)

    def tensor(self, name):
        """The bytes of something in the model file, or None."""
        n, f = C.c_size_t(), self.L.doom_tensor
        f.restype, f.argtypes = C.c_void_p, [C.c_void_p, C.c_char_p, C.POINTER(C.c_size_t)]
        p = f(self.d, name.encode(), C.byref(n))
        return C.string_at(p, n.value) if p else None

    def boot(self, cmdline="", realtime=True):
        self.L.doom_boot(self.d, cmdline.encode(), int(realtime))

    def key(self, code, pressed):
        self.L.doom_key(self.d, int(pressed), code)

    def ask(self):
        self.L.doom_ask(self.d)

    def frame(self):
        """Generate one frame's tokens. False when Doom exits."""
        r = self.L.doom_frame(self.d)
        if r < 0:
            raise RuntimeError(self.L.doom_error(self.d).decode())
        return r == 1

    def rgb(self):
        self.L.doom_rgb(self.d, self._rgb)
        return self._rgb.raw

    def console(self):
        n = self.L.doom_console(self.d, self._txt, len(self._txt))
        return self._txt.raw[:n].decode("latin1")

    def view(self):
        """The reflex net's last choice and where the game says she is going."""
        p, act, st, way = (C.c_float * 23)(), (C.c_int * 5)(), (C.c_int * 6)(), (C.c_int16 * 48)()
        self.L.doom_reflex_view(self.d, p, act, st, way)
        return list(p), list(act), dict(status=st[0], left=st[1], x=st[2], y=st[3], goal=st[4], tic=st[5]), [(way[i], way[i + 1]) for i in range(0, 48, 2)]

    def wad(self):
        """Doom's data as it sits in the network's memory."""
        head = C.string_at(self.L.doom_memory(self.d) + 0xA00000, 12)
        n, off = struct.unpack_from("<ii", head, 4)
        return C.string_at(self.L.doom_memory(self.d) + 0xA00000, off + 16 * n)

    def sounds(self):
        """What Doom started to play since the last call: [(channel, volume 0-127, side 0-254, its data, kind)];
        kind 0 a sound, 1 a song, 3 a song for ever, 4 silence."""
        n, at, out = self.L.doom_sounds(self.d, self._how, self._snd, len(self._snd)), 0, []
        for i in range(n):
            h, l = self._how[2 * i], self._how[2 * i + 1]
            out.append((h & 255, h >> 8 & 255, h >> 16 & 255, self._snd.raw[at:at + l] if at + l < 1 << 18 else b"", h >> 24))
            at += l
        return out

    def player_xy(self):
        """Where the player stands, as Doom last wrote it into memory."""
        return tuple(C.c_int32(self.L.doom_peek(self.d, 0xF00000 + o)).value for o in (396, 400))

    def hits(self):
        """How often each expert ran since the last call."""
        self.L.doom_hits(C.c_void_p(self.d), self._hits)
        return self._hits

    tokens = property(lambda s: s.L.doom_tokens(s.d))
    instrs = property(lambda s: s.L.doom_instrs(s.d))
    vocab = property(lambda s: s.L.doom_vocab(s.d))
