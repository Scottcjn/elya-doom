"""The language half of the model, through build/liblm.so (llama.cpp)."""
import ctypes as C
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def progress(path):
    """How much of the language half has loaded, 0 to 1. llama.cpp reads the whole file before it
    reports anything, so count the bytes this process has read from disk as well."""
    f = C.CDLL(os.path.join(ROOT, "build", "liblm.so")).lm_progress
    f.restype = C.c_float
    with open("/proc/self/io") as io:
        read = int(io.read().split("read_bytes: ")[1].split()[0])
    return max(f(), min(.99, read / os.path.getsize(path)))


class LM:
    def __init__(self, path, n_ctx=8192, ngl=99, temp=0.6, top_p=0.9, seed=1, watch=()):
        """watch: layers whose state to keep while reading, like "l_out-16"; see state()."""
        L = self.L = C.CDLL(os.path.join(ROOT, "build", "liblm.so"))
        L.lm_open.restype = C.c_void_p
        L.lm_open.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_float, C.c_float, C.c_uint, C.c_char_p]
        for f, a in (("lm_vocab", []), ("lm_bos", []), ("lm_add_bos", []), ("lm_past", []), ("lm_rewind", [C.c_int]), ("lm_next", []), ("lm_stop", [C.c_int]),
                     ("lm_tokenize", [C.c_char_p, C.c_void_p, C.c_int, C.c_int]), ("lm_feed", [C.c_void_p, C.c_int]),
                     ("lm_piece", [C.c_int, C.c_char_p, C.c_int]), ("lm_pick", [C.c_void_p, C.c_int, C.c_float, C.c_float]),
                     ("lm_width", []), ("lm_rows", [C.c_int, C.c_void_p, C.c_int]),
                     ("lm_fork", [C.c_int, C.c_void_p]), ("lm_side", [C.c_int, C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]), ("lm_join", [])):
            getattr(L, f).argtypes = [C.c_void_p] + a
        self.h = L.lm_open(path.encode(), n_ctx, ngl, temp, top_p, seed, " ".join(watch).encode())
        if not self.h:
            raise RuntimeError("cannot load " + path)
        self.bos, self.add_bos = self.L.lm_bos(self.h), bool(self.L.lm_add_bos(self.h))
        self.n_ctx, self.have, self.watch = n_ctx, [], tuple(watch)
        self._b = C.create_string_buffer(256)

    vocab = property(lambda s: s.L.lm_vocab(s.h))
    past = property(lambda s: s.L.lm_past(s.h))

    def rows(self):
        """What the watched layers held at each of the tokens she has just read (the last 48 at most): layers x tokens x width"""
        w = self.L.lm_width(self.h)
        b, out = np.empty(48 * w, np.float32), []
        for i in range(len(self.watch)):
            n = self.L.lm_rows(self.h, i, b.ctypes.data, len(b))
            out.append(b[:n * w].reshape(n, w).copy())
        return np.stack(out)

    def state(self, i=0):
        """What the i-th watched layer held at the last token she read."""
        return self.rows()[i, -1]

    def side_by_side(self, n, max_tokens=34):
        """Think of n ways to go on, at once. Each step yields the lines still being written, as (number, new text, layers x width);
        send() the numbers of those to go on with, or nothing to go on with all. A line ends with new text None."""
        nxt, raw = (C.c_int * n)(), [b""] * n
        self.L.lm_fork(self.h, n, nxt)
        live, tok, sent = list(range(n)), list(nxt), [0] * n
        for at in range(max_tokens):
            ends = [k for k in live if self.stop(tok[k]) or b"\n" in self.piece(tok[k])]
            live = [k for k in live if k not in ends]
            keep = None
            if ends:
                keep = yield [(k, None, None) for k in ends]
            if keep is not None:
                live = [k for k in live if k in keep]
            if not live:
                break
            m = len(live)
            out = (C.c_int * m)()
            if self.L.lm_side(self.h, m, (C.c_int * m)(*[k + 1 for k in live]), (C.c_int * m)(*[tok[k] for k in live]), at, out) < 0:
                break
            r, step = self.rows(), []
            for i, k in enumerate(live):
                raw[k] += self.piece(tok[k])
                t = raw[k].decode("utf8", "ignore")
                step.append((k, t[sent[k]:], r[:, i]))
                sent[k], tok[k] = len(t), out[i]
            keep = yield step
            if keep is not None:
                live = [k for k in live if k in keep]
        self.L.lm_join(self.h)

    def encode(self, text):
        t = text.encode()
        buf = (C.c_int * (len(t) + 8))()
        n = self.L.lm_tokenize(self.h, t, buf, len(buf), 1)
        return list(buf[:n])

    def feed(self, toks):
        if not toks:
            return
        a = (C.c_int * len(toks))(*toks)
        if self.L.lm_feed(self.h, a, len(toks)) < 0:
            raise RuntimeError("context full")
        self.have += toks

    def say(self, text):
        self.feed(self.encode(text))

    def rewind(self, n):
        self.L.lm_rewind(self.h, n)
        self.have = self.have[:n]

    def prompt(self, toks):
        """Get ready to answer to exactly these tokens; whatever is already in memory is not read again."""
        n = 0
        for a, b in zip(self.have, toks):
            if a != b:
                break
            n += 1
        n = min(n, len(toks) - 1)  # the last one has to be read, to know what follows it
        self.rewind(n)
        self.feed(toks[n:])
        return len(toks) - n

    def choose(self, options, temp=.3):
        """Pick one of these texts, token by token, reading only where there is a choice.
        -> (the text, tokens still to be fed before going on)"""
        seqs, live, at, due = [self.encode(o) for o in options], list(range(len(options))), 0, []
        while len(live) > 1:
            nxt = sorted({seqs[i][at] for i in live})
            t = nxt[0]
            if len(nxt) > 1:
                self.feed(due)
                due = []
                t = nxt[self.L.lm_pick(self.h, (C.c_int * len(nxt))(*nxt), len(nxt), temp, random.random())]
            live = [i for i in live if seqs[i][at] == t]
            due.append(t)
            at += 1
        return options[live[0]], due + seqs[live[0]][at:]

    def next(self):
        return self.L.lm_next(self.h)

    def stop(self, t):
        return bool(self.L.lm_stop(self.h, t))

    def piece(self, t):
        n = self.L.lm_piece(self.h, t, self._b, 256)
        return self._b.raw[:max(n, 0)]

    def reply(self, max_tokens=200, until=(), not_first=()):
        """Generate one reply; yields text as it comes."""
        raw, sent = b"", 0
        for i in range(max_tokens):
            t = self.next()
            for _ in range(20):  # never answer with silence: resample a stop (or a dash) as the first token
                if i or not self.stop(t) and self.piece(t).decode("utf8", "ignore").strip() not in not_first:
                    break
                t = self.next()
            if self.stop(t):
                break
            self.feed([t])
            raw += self.piece(t)
            s = raw.decode("utf8", "ignore")
            yield s[sent:]
            sent = len(s)
            if any(u in s for u in until):
                break
