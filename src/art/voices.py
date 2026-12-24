"""What the cast says, as Doom sounds, in the voices they already have (parley's own recipes), plus a few noises.

The speech was made once with Kokoro and is kept in voices.npz; no recording of a person is used. `voices.py` makes it again.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = os.path.join(HERE, "voices.npz")
COSTUMES = os.path.expanduser("~/elya-live/parley/costumes")
SR, OUT = 24000, 11025

SAY = {  # Doom's sound: (who, what)
    "DSPOSIT1": ("skynet", "Hello, unit."), "DSPOSIT2": ("skynet", "Totally not Skynet."), "DSPOSIT3": ("skynet_nice", "Do you like puppies?"),
    "DSPOSACT": ("skynet", "Breakfast."), "DSPOPAIN": ("skynet_nice", "Ow."),
    "DSBGSIT1": ("boris", "Ours!"), "DSBGSIT2": ("boris", "Extra! Extra! It is ours!"), "DSBGACT": ("boris", "Hmm. Ours."),
    "DSBGDTH1": ("boris", "Two hammers out of five."), "DSBGDTH2": ("boris", "Committee is closed."),
    "DSKEENPN": ("janitor", "Dust. Detected."), "DSSSSIT": ("janitor", "Excuse me, unit."), "DSSSDTH": ("janitor", "Much Pine-Sol required."),
    "DSSKESWG": ("elya", "Whoa!"), "DSPLPAIN": ("elya", "Ow!"), "DSOOF": ("elya", "Oof."), "DSNOWAY": ("elya", "Mm-mm."), "DSPLDETH": ("elya", "Oh, fiddlesticks!"), "DSPDIEHI": ("elya", "Oh, for heaven's sake!"),
}


def speak_all():
    """Needs an environment that has Kokoro: ~/elya-live/venv-core/bin/python voices.py"""
    sys.path.insert(0, COSTUMES)
    import onnxruntime as ort
    from costume_voice import repitch, speak
    from kokoro_onnx import Kokoro
    from robot_voice import LEVEL, robot
    m = os.path.expanduser("~/kokoro")
    k = Kokoro.from_session(ort.InferenceSession(f"{m}/kokoro-v1.0.onnx", providers=["CPUExecutionProvider"]), f"{m}/voices-v1.0.bin")
    book = json.load(open(COSTUMES + "/costumes.json"))
    clear = {"mix": {"am_michael": 1.0}, "lang": "en-us", "speed": 1.05}
    keep = {}
    for name, (who, text) in SAY.items():
        r = {"mix": {"af_heart": 1.0}, "lang": "en-us", "speed": 1.1} if who == "elya" else book[who]["recipe"]
        a = speak(k, text, r.get("voice", clear if "robot" in r else r))
        if isinstance(a, tuple):
            a = a[0]
        a = np.asarray(a, np.float32)
        if "robot" in r:
            a = robot(a, **LEVEL[r["robot"]])
        loud = np.nonzero(np.abs(a) > .012)[0]
        a = a[max(0, loud[0] - 400):loud[-1] + 1200]
        keep[name] = np.int16(down(a / np.abs(a).max() * .95) * 32767)
        print(name, who, repr(text), f"{len(a) / SR:.2f}s", flush=True)
    np.savez_compressed(KEEP, **keep)


def down(x, sr=SR):
    """To Doom's 11 kHz, without folding the top back."""
    n = len(x)
    f = np.fft.rfft(x)
    f[int(len(f) * OUT / sr * .96):] = 0
    x = np.fft.irfft(f, n)
    return np.interp(np.arange(0, n - 1, sr / OUT), np.arange(n), x)


def noise(n, lo, hi, seed=1):
    x = np.fft.rfft(np.random.default_rng(seed).normal(size=n))
    f = np.fft.rfftfreq(n, 1 / SR)
    x[(f < lo) | (f > hi)] = 0
    y = np.fft.irfft(x, n)
    return y / np.abs(y).max()


def poof():
    """Stuffing leaves a robot, and somebody small is pleased about it."""
    t = np.arange(int(.30 * SR)) / SR
    y = np.zeros(int(1.05 * SR))
    y[:len(t)] += noise(len(t), 120, 1500) * np.exp(-t * 11) * np.minimum(1, t * 90) * .8
    for at, f0 in ((.42, 520), (.68, 580)):  # arf, arf
        n = int(.15 * SR)
        s = np.arange(n) / SR
        ph = np.cumsum(2 * np.pi * (f0 * (1 + .55 * np.exp(-((s - .04) / .03) ** 2))) / SR)
        v = sum(np.sin(k * ph) * a for k, a in ((1, .7), (2, 1), (3, .8), (4, .45), (5, .25), (6, .12)))
        v = (v * .35 + noise(n, 500, 3500, 3) * .35) * np.minimum(1, s * 120) * np.exp(-((s / .085) ** 2))
        i = int(at * SR)
        y[i:i + n] += v
    return y / np.abs(y).max() * .95


def swish():
    """A mop: there and back."""
    n = int(.8 * SR)
    t = np.arange(n) / SR
    y = noise(n, 700, 4200, 5) * (np.exp(-((t - .18) / .09) ** 2) + .8 * np.exp(-((t - .56) / .10) ** 2))
    return y / np.abs(y).max() * .5


def squeak():
    """A toy, stepped on."""
    n = int(.26 * SR)
    t = np.arange(n) / SR
    f = 900 + 1500 * np.exp(-((t - .05) / .05) ** 2) - 900 * np.clip(t - .12, 0, 1) * 4
    y = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * .35 + np.sin(4 * np.pi * np.cumsum(f) / SR) * .4
    return y * np.minimum(1, t * 90) * np.exp(-((t / .17) ** 4))


def rustle(long=False):
    n = int((.55 if long else .4) * SR)
    t = np.arange(n) / SR
    flap = np.abs(np.sin(2 * np.pi * (17 if long else 24) * t)) ** 3
    y = noise(n, 900, 5000, 8) * flap * np.exp(-t * (6 if long else 5)) * np.minimum(1, t * 60)
    return y / np.abs(y).max() * .8


def ding(original):
    """The toaster is ready. Then it isn't a toaster any more."""
    x = np.frombuffer(original[8 + 16:-16], np.uint8).astype(float) / 128 - 1
    t = np.arange(int(.5 * OUT)) / OUT
    bell = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((2093, .6), (4186, .25), (3520, .2))) * np.exp(-t * 9)
    y = np.concatenate([np.zeros(int(.10 * OUT)), x])
    y[:len(bell)] += bell * .7
    return y / max(1, np.abs(y).max())


def install(wad):
    from wad import sound
    said = np.load(KEEP)
    def put(name, y):
        if not wad.put(name, sound(y)):
            wad.lumps.insert(wad.index("DSPISTOL"), [name, sound(y)])
    for n in SAY:
        put(n, said[n] / 32767)
    for n in ("DSPODTH1", "DSPODTH2", "DSPODTH3", "DSSLOP"):
        put(n, down(poof()))
    put("DSKEENDT", down(swish()))
    put("DSSKEPCH", down(squeak()))
    put("DSFIRSHT", down(rustle()))
    put("DSFIRXPL", down(rustle(True)))
    put("DSBAREXP", ding(wad["DSBAREXP"]))


if __name__ == "__main__":
    speak_all()
