"""Her voice: Kokoro (af_heart), the same one she speaks with on calls.

Run by itself this file is the worker: it lives in the Python environment that has Kokoro, reads one
line of text at a time and writes back 16-bit 24 kHz audio. `Voice` is what the game uses.
"""
import importlib.util
import os
import queue
import signal
import struct
import subprocess
import sys
import threading

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # onnxruntime reports to Microsoft unless told not to
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable if importlib.util.find_spec("kokoro_onnx") else os.path.expanduser("~/elya-live/venv-core/bin/python")
MODEL = next((d for d in (os.path.join(ROOT, "build", "kokoro"), os.path.expanduser("~/kokoro")) if os.path.exists(d + "/kokoro-v1.0.onnx")), "")
RATE = 24000


def worker():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())  # an orderly end: killed, she leaves a copy of her speech library in /tmp every time
    import numpy as np
    import onnxruntime as ort
    from kokoro_onnx import Kokoro
    o = ort.SessionOptions()
    o.intra_op_num_threads = 4
    k = Kokoro.from_session(ort.InferenceSession(f"{MODEL}/kokoro-v1.0.onnx", o, providers=["CPUExecutionProvider"]), f"{MODEL}/voices-v1.0.bin")
    out = sys.stdout.buffer
    k.create("Ready.", voice="af_heart", speed=1.15, lang="en-us")
    out.write(struct.pack("<i", 0))
    out.flush()
    for line in sys.stdin:
        a, _ = k.create(line.strip(), voice="af_heart", speed=1.15, lang="en-us")
        loud = np.nonzero(np.abs(a) > .008)[0]  # the model breathes in before it speaks; she has no time for that
        if len(loud):
            a = a[max(0, loud[0] - RATE // 50):loud[-1] + RATE // 12]
        b = (np.clip(a, -1, 1) * 32000).astype("<i2").tobytes()
        out.write(struct.pack("<i", len(b)) + b)
        out.flush()


class Voice(threading.Thread):
    """say(text, line) queues speech; take() returns (text, line, mono int16 audio) when some is ready.
    A line may come in pieces, sentence by sentence; a newer line pushes an older one aside."""

    def __init__(self):
        super().__init__(daemon=True)
        self.q, self.out = queue.Queue(), queue.Queue()
        self.ok = bool(MODEL) and os.path.exists(PY)
        self.ready, self.newest = False, 0
        if self.ok:
            self.p = subprocess.Popen(["nice", "-n", "2", PY, os.path.abspath(__file__)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.start()

    def run(self):
        import numpy as np
        try:
            self._read()
            self.ready = True
            while True:
                t, line = self.q.get()
                if line < self.newest:
                    continue
                self.p.stdin.write((t.replace("\n", " ") + "\n").encode())
                self.p.stdin.flush()
                a = np.frombuffer(self._read(), np.int16)
                if line >= self.newest:
                    self.out.put((t, line, a))
        except (OSError, struct.error, ValueError):
            self.ok = self.ready = False

    def _read(self):
        n, = struct.unpack("<i", self.p.stdout.read(4))
        return self.p.stdout.read(n)

    def say(self, text, line=0):
        if self.ok and text:
            self.newest = max(self.newest, line)
            self.q.put((text, line))

    def take(self):
        return None if self.out.empty() else self.out.get()

    def close(self):
        if self.ok:
            self.p.terminate()
            try:
                self.p.wait(2)
            except subprocess.TimeoutExpired:
                self.p.kill()


if __name__ == "__main__":
    worker()
