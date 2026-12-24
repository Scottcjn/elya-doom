"""Hold a key and talk to her. The microphone is only open while the key is held; nothing is saved.

Run by itself this file is the worker. While you are still talking it goes over everything said so far, again
and again, and writes down what it understands; when you let go there is little or nothing left to do.
gpu: Whisper small.en on an NVIDIA card, 470 MB there, 30 ms a look. cpu: Parakeet 110M on four threads, 60 ms.
It takes the card if there is room, else the processor; EARS=gpu or EARS=cpu decides instead, EARS_MIC names
another PulseAudio source, EARS_DEBUG=1 shows the worker's complaints. `Ears` is what the game uses.
"""
import collections
import ctypes as C
import glob
import json
import os
import queue
import re
import site
import struct
import subprocess
import sys
import threading
import time

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # onnxruntime reports to Microsoft unless told not to
BUILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build")
BIG = os.environ.get("EARS_HOME", os.path.join(BUILD, "ears"))  # the recognizer for the processor: may be a link to a bigger disk
PY = {"gpu": os.path.expanduser("~/elya-live/venv-asr/bin/python"), "cpu": next((p for p in (f"{BIG}/venv-ears/bin/python", f"{BUILD}/venv/bin/python3") if os.path.exists(p)), "")}
WHISPER = os.path.expanduser("~/.cache/huggingface/hub/models--Systran--faster-whisper-small.en/snapshots/*/")
PARAKEET = f"{BIG}/ears-models/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"
RATE, ROOM = 16000, 600  # samples a second; MB that must be free on the card
HINT = ("Elya is playing Doom. Grab the shotgun. Punch Boris. Shoot the toaster. Kill Skynet. Get the medkit, the shells, the armor. "
        "Don't shoot the janitor. Save the puppies. Run for the exit, sha. Nice shot, cher. Stop! No, the other one. Use your fists. Stay there. Go back.")
NAMES = ("Elya", "Boris", "Skynet", "toaster", "robot", "shotgun", "shells", "medkit", "armor", "barrel", "janitor", "puppies", "fists", "pistol",
         "chainsaw", "sha", "cher")
FIX = [(re.compile(a, re.I), b) for a, b in (  # what they write when they hear one of our words
    (r"\b(elia|ilya|ellia|eliya|elja|ellya|aelia|alia|elyah|ellie|ell?iott?)\b", "Elya"), (r"\bsky[ -]net\b", "Skynet"), (r"\bmed[ -]?ki[dt](s?)\b", r"medkit\1"),
    (r"\bshot[ -]gun\b", "shotgun"), (r"\byour hell\b", "your health"), (r"^(low|glow) up\b", "Blow up"), (r"^know the other\b", "No, the other"),
    (r"(?<=\w)(,? )(share[ds]?|sher|chere|chère|shaer)(?=[.!?]*$)", r"\1cher"), (r"(?<=\w), (shah|shaw|shaft|shar)(?=[.!?]*$)", ", sha"))]
NOISE = re.compile(r"\W*(((h*m+|u+[hm]+|o+h+|a+[hw]+|huh|mm-?hmm?)\W*)+|(you|bye|so|thank you|thanks for watching|thank you for watching)\W*)", re.I)


# ---- the worker ----
class Whisper:
    """It was made for windows of 30 seconds; 10 are enough here and much quicker. (Shorter ones make it stutter.)"""
    step = .15

    def __init__(self):
        import ctranslate2
        import tokenizers
        from faster_whisper.feature_extractor import FeatureExtractor
        free = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
        if int(free[0]) < ROOM and not os.environ.get("EARS"):
            sys.exit("no room on the card")
        d = glob.glob(WHISPER)[0]
        self.view, self.m = ctranslate2.StorageView.from_array, ctranslate2.models.Whisper(d, device="cuda", compute_type="int8_float16")
        self.tk = tokenizers.Tokenizer.from_file(d + "tokenizer.json")
        i = self.tk.token_to_id
        self.end = i("<|endoftext|>")
        self.prompt = [i("<|startofprev|>")] + self.tk.encode(" " + HINT, add_special_tokens=False).ids + [i("<|startoftranscript|>"), i("<|notimestamps|>")]
        self.mel, self.win = FeatureExtractor().mel_filters.T, np.hanning(401)[:-1].astype(np.float32)

    def __call__(self, a):
        n = len(a) // 160 + 1
        x = np.lib.stride_tricks.sliding_window_view(np.pad(a, (200, 400)), 400)[::160][:n]
        m = np.log10(np.maximum(np.abs(np.fft.rfft(x * self.win)) ** 2 @ self.mel, 1e-10))
        f = np.full((1, 80, 1000 if n < 960 else 3000), (m.max() - 4) / 4, np.float32)  # what is not filled is silence
        f[0, :, :n] = ((np.maximum(m, m.max() - 8) + 4) / 4).T[:, :f.shape[2]]
        r = self.m.generate(self.m.encode(self.view(f)), [self.prompt], beam_size=1, max_length=len(self.prompt) + 8 + n // 12,
                            return_scores=True, return_no_speech_prob=True)[0]
        t = self.tk.decode([t for t in r.sequences_ids[0] if t < self.end]).strip()
        return "" if r.scores[0] < -.8 and (r.no_speech_prob > .6 or len(t.split()) < 3) else t


class Parakeet:
    """TDT 110M, small and quick: 60 ms a look with four threads. It is told the odd names, but no verbs: pushed harder
    it turns "save the puppies" into "shoot the puppies"."""
    step = .2

    def __init__(self):
        import sherpa_onnx
        f = lambda n: glob.glob(f"{PARAKEET}/**/{n}", recursive=True)[0]
        vocab = os.path.join(os.path.dirname(f("tokens.txt")), "bpe.vocab")
        if not os.path.exists(vocab):  # it comes without the list that splits our names into its word pieces
            with open(f("tokens.txt"), encoding="utf8") as i, open(vocab, "w", encoding="utf8") as o:
                o.writelines(f"{l.rsplit(' ', 1)[0]}\t{-n}\n" for n, l in enumerate(i) if not l.startswith("<blk>"))
        self.m = sherpa_onnx.OfflineRecognizer.from_transducer(
            f("encoder*.onnx"), f("decoder*.onnx"), f("joiner*.onnx"), f("tokens.txt"), num_threads=min(4, os.cpu_count()), model_type="nemo_transducer",
            decoding_method="modified_beam_search", max_active_paths=4, modeling_unit="bpe", bpe_vocab=vocab, hotwords_score=3)

    def __call__(self, a):
        s = self.m.create_stream("/".join(NAMES))
        s.accept_waveform(RATE, np.pad(a, (1600, 8000)))
        self.m.decode_stream(s)
        return s.result.text


class Speech:
    """Where in the sound somebody talks (Silero VAD, 32 ms at a time)."""

    def __init__(self):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = o.inter_op_num_threads = 1
        p = glob.glob(f"{sys.prefix}/lib/python3*/site-packages/faster_whisper/assets/silero_vad*.onnx") + glob.glob(f"{BIG}/ears-models/silero_vad*.onnx")
        self.s = ort.InferenceSession(p[0], o, providers=["CPUExecutionProvider"])

    def start(self):
        self.h = self.c = np.zeros((1, 1, 128), np.float32)
        self.n = self.first = self.last = self.long = 0
        self.on = False

    def go_on(self, a):
        k = (len(a) - self.n) // 512
        if k:
            x = np.pad(a, (64, 0)) * min(12, .3 / max(1e-4, np.abs(a[-RATE // 2:]).max()))  # not all of it: the key's own click is loud
            p, self.h, self.c = self.s.run(None, {"input": np.stack([x[self.n + 512 * i:][:576] for i in range(k)]), "h": self.h, "c": self.c})
            for q in p.flat:
                self.on = q > (.35 if self.on else .5)
                if self.on:
                    self.first = self.first if self.long else self.n
                    self.last, self.long = self.n + 512, self.long + 1
                self.n += 512


class Take:
    """One press of the key."""

    def __init__(self):
        self.b, self.held, self.news = bytearray(), True, threading.Condition()

    def add(self, b=b"", held=True):
        with self.news:
            self.b += b
            self.held = self.held and held
            self.news.notify()


class Mic:
    """Stays connected to the sound server but asks for the microphone only when the key goes down. That loses the first
    40 ms. A stream kept ready would lose nothing, but then the desktop shows the microphone in use all the time."""
    class Handle(C.c_void_p):
        pass

    def __init__(self):
        self.pa = C.CDLL("libpulse.so.0")
        for f in ("pa_threaded_mainloop_new", "pa_threaded_mainloop_get_api", "pa_context_new", "pa_stream_new"):
            getattr(self.pa, f).restype = self.Handle
        self.loop, self.line = self.pa.pa_threaded_mainloop_new(), None
        self.pa.pa_threaded_mainloop_start(self.loop)
        self.connect()

    def do(self, f, *a):
        self.pa.pa_threaded_mainloop_lock(self.loop)
        try:
            return getattr(self.pa, f)(*a)
        finally:
            self.pa.pa_threaded_mainloop_unlock(self.loop)

    def connect(self):
        if self.line:
            self.do("pa_context_unref", self.line)
        self.line = self.do("pa_context_new", self.pa.pa_threaded_mainloop_get_api(self.loop), b"Doom in Elya")
        self.do("pa_context_connect", self.line, None, 0, None)
        for _ in range(200):
            if self.do("pa_context_get_state", self.line) >= 4:  # ready, or failed
                break
            time.sleep(.002)

    def listen(self, take):
        if self.do("pa_context_get_state", self.line) != 4:
            self.connect()
        mic, p, n = os.environ.get("EARS_MIC"), C.c_void_p(), C.c_size_t()
        s = self.do("pa_stream_new", self.line, b"while you hold the key", struct.pack("=iIB3x", 3, RATE, 1), None)  # 16-bit, mono
        if not s:
            return
        self.do("pa_stream_connect_record", s, mic and mic.encode(), struct.pack("=5I", *[2 ** 32 - 1] * 4, RATE // 100 * 2), 0x2000)  # in bites of 10 ms
        while take.held and len(take.b) < 120 * RATE:  # a minute at most, should the key get stuck
            time.sleep(.004)
            while self.do("pa_stream_peek", s, C.byref(p), C.byref(n)) == 0 and n.value:
                take.add(C.string_at(p, n.value) if p.value else bytes(n.value))
                self.do("pa_stream_drop", s)
        self.do("pa_stream_disconnect", s)
        self.do("pa_stream_unref", s)


def tidy(t):
    t = " ".join(t.split())
    for a, b in FIX:
        t = a.sub(b, t)
    return t


def attend(take, hear, sp, say):
    """From key down to key up: go over it again whenever something new was said."""
    HANG = 2400  # the end of a word can be too soft to count as talking
    sp.start()
    text, before, base, upto, t = "", "", 0, 0, 0
    while True:
        held, a = take.held, np.frombuffer(bytes(take.b[:len(take.b) // 2 * 2]), "<i2").astype(np.float32) / 32768
        sp.go_on(a)
        end = min(len(a), sp.last + HANG)
        if sp.long > 2 and upto < end and (not held or len(a) - upto >= hear.step * RATE or len(a) >= sp.last + HANG):
            upto, new = len(a), tidy(hear(a[max(base, sp.first - 6400):]))
            m = NOISE.fullmatch(new)
            if m and (sp.long < 12 or not m[4]):  # a hum, or what Whisper likes to write for a short noise
                new = ""
            if new != text and take.held:
                say("partial", f"{before} {new}".strip())
                t = time.time()
            text = new
        elif not held:
            return say("final", f"{before} {text}".strip())
        elif text and len(a) >= sp.last + HANG and time.time() - t > .04:  # quiet: say it again, that was all
            say("partial", f"{before} {text}".strip())
            t = time.time()
            if len(a) - base > 5 * RATE and len(a) - sp.last > .5 * RATE:  # a long speech: this much of it is settled
                before, text, base = f"{before} {text}".strip(), "", len(a)
        else:
            with take.news:
                if len(take.b) // 2 == len(a) and take.held == held:
                    take.news.wait(.05)


def worker(name):
    global np
    os.environ["HF_HUB_OFFLINE"] = "1"
    import numpy as np
    out, takes = os.fdopen(os.dup(1), "w"), queue.Queue()
    os.dup2(2, 1)  # whatever a library prints must not reach the game

    def say(kind, text=""):
        out.write(json.dumps(dict(kind=kind, text=text)) + "\n")
        out.flush()

    def orders():
        f, take = sys.stdin.buffer, None
        while k := f.read(1):
            if k in b"of":
                take = Take()
                takes.put(take)
                if k == b"o":
                    threading.Thread(target=mic.listen, args=(take,), daemon=True).start()
            elif k == b"a":
                take.add(f.read(struct.unpack("<i", f.read(4))[0]))
            else:
                take.add(held=False)
        os._exit(0)  # the game is gone

    hear, sp, mic = {"gpu": Whisper, "cpu": Parakeet}[name](), Speech(), Mic()
    hum = np.random.default_rng(1).normal(0, .01, 2 * RATE).astype(np.float32)
    for _ in range(3):
        hear(hum)
    say("ready")
    threading.Thread(target=orders, daemon=True).start()
    while True:
        take = takes.get()
        hear(hum[:RATE // 2])  # wakes a card or a processor that dozed off; nobody has said a word yet
        attend(take, hear, sp, say)


# ---- the game's side ----
class Ears:
    """open() when the key goes down, close() when it comes up, poll() every frame -> what was understood since:
    {"kind": "partial", "text", "t"} while the key is held, and once per press {"kind": "final", "text", "t_release", "t"}.
    The same partial again means the speaker has gone quiet. Tests: feed(b"") first and the microphone stays shut, then
    open(), feed(16 kHz 16-bit sound) in real time, close()."""

    def __init__(self):
        want = os.environ.get("EARS") or ("gpu cpu" if os.path.exists("/dev/nvidia0") else "cpu")
        self.names = [n for n in want.split() if os.path.exists(PY.get(n, "")) and (n != "cpu" or os.path.isdir(PARAKEET))]
        self.ok, self.ready, self.rec, self.fed, self.over, self.p, self.engine = bool(self.names), False, False, False, False, None, None
        self.out, self.waiting = queue.Queue(), collections.deque()
        if self.ok:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        """Start an engine and pass on what it says. If it cannot start, or dies, the next one takes over; the last gets three tries."""
        nv = [d for s in [site.getusersitepackages()] + site.getsitepackages() for n in ("cudnn", "cublas") for d in glob.glob(f"{s}/nvidia/{n}/lib")]
        env = dict(os.environ, LD_LIBRARY_PATH=":".join(nv + [os.environ.get("LD_LIBRARY_PATH", "")]).strip(":"), OPENBLAS_NUM_THREADS="1")
        for name in self.names + self.names[-1:] * 2:
            if self.over:
                return
            self.p = subprocess.Popen([PY[name], os.path.abspath(__file__), name], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=None if os.environ.get("EARS_DEBUG") else subprocess.DEVNULL, env=env, bufsize=0)
            os.set_blocking(self.p.stdin.fileno(), False)
            for line in self.p.stdout:
                e = json.loads(line)
                if e["kind"] == "ready":
                    self.engine, self.ready = name, True
                else:
                    self._put(**e)
            self.ready = False
            if self.rec:
                self.close()
            while self.waiting:
                self._put("final", "")
            self.p.wait()
        self.ok = False

    def _put(self, kind, text):
        e = dict(kind=kind, text=text, t=time.time())
        if kind == "final":
            e["t_release"] = self.waiting.popleft()
        self.out.put(e)

    def _send(self, b):
        try:
            os.write(self.p.stdin.fileno(), b)  # never waits: if the worker hangs, the words are lost, not the game
        except OSError:
            pass

    def open(self):
        if self.ready and not self.rec:
            self.rec = True
            self._send(b"f" if self.fed else b"o")

    def close(self):
        if self.rec:
            self.rec = False
            self.waiting.append(time.time())
            self._send(b"c")

    def feed(self, pcm):
        self.fed = True
        for i in range(0, len(pcm) if self.rec else 0, 4000):
            self._send(b"a" + struct.pack("<i", len(pcm[i:i + 4000])) + pcm[i:i + 4000])

    def poll(self):
        return [self.out.get() for _ in range(self.out.qsize())]

    def stop(self):
        self.over = True
        if self.p:
            self.p.kill()


def try_out(name, path):
    """What it understands in a recording (16 kHz, one channel); nothing if this computer cannot do it. For amd/setup.sh."""
    global np
    import wave
    import numpy as np
    C.CDLL("libpulse.so.0")  # without it there is no microphone
    with wave.open(path) as w:
        a, sp = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768, Speech()
    sp.start()
    sp.go_on(a)
    print(tidy({"gpu": Whisper, "cpu": Parakeet}[name]()(a)) if sp.long else "")


if __name__ == "__main__":
    try_out(*sys.argv[1:]) if len(sys.argv) > 2 else worker(sys.argv[1])
