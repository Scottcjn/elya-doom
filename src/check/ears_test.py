"""How fast and how well does she hear? Orders in the game's own words, spoken by Kokoro, fed in real time.

ears_test.py [old] [gpu] [cpu] [--orders N] [--show]    no microphone, no loudspeaker, about 7 minutes per engine; cpu is what amd/setup.sh installs
"""
import argparse
import collections
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
CACHE = os.path.join(HERE, "..", "..", "build", "ears", "ears-test", "speech.npz")
have = lambda *a: next((p for p in map(os.path.expanduser, a) if os.path.exists(p)), a[-1])
KOKORO = have("~/elya-live/venv-core/bin/python", os.path.join(HERE, "..", "..", "build", "venv", "bin", "python3"))
OLD = "7374417:src/app/ears.py"  # the version before this one, for comparison
SINK = "ears_test"
# what is said | the words that must come through (a/b: either)
ORDERS = [tuple(x.strip() for x in l.split("|")) for l in """
Grab that shotgun. | grab shotgun
Punch Boris. | punch boris
Shoot the toaster. | shoot toaster
Finish the level. | finish level
Don't shoot anybody. | don't shoot anybody
Stay right there. | stay there
Go back to the start. | back start
What's your health? | health
Get the medkit. | medkit
Grab the shells. | shells
Pick up the armor. | armor
Shoot the barrel. | shoot barrel
Run for the exit! | run exit
Leave the janitor alone. | leave janitor alone
Do you like puppies? | puppies
Elya, grab the shotgun. | elya shotgun
Hey Elya, what's your health? | elya health
Punch Boris in the face, sha. | punch boris face sha/cher
Nice shot, cher. | nice shot sha/cher
Shoot the robot. | shoot robot
Kill Skynet. | kill skynet
Get away from that toaster. | away toaster
Use the shotgun on Boris. | shotgun boris
Switch to your fists. | fists
Use the pistol. | pistol
Go left. | left
Turn around, he's behind you! | around behind
Don't hurt the janitor. | don't hurt janitor
Stop shooting! | stop shooting
Go explore a little bit. | explore
Open that door. | open door
Look for secrets. | secrets
Save the puppies. | save puppies
How many shells do you have left? | shells left
Is that a toaster or a robot? | toaster robot
Blow up the barrel next to Boris. | blow barrel boris
Go get the green armor, then finish the level. | green armor finish level
Stay right there and don't move. | stay don't move
Run past Skynet and head for the exit. | run past skynet exit
Grab that medkit before you die, cher. | medkit die sha/cher
Punch him. | punch him
Shotgun! | shotgun
Exit. | exit
Stop. | stop
No, the other one. | no other
Yes, do that. | yes that
Get the chainsaw. | chainsaw
Elya, stop, don't shoot the janitor, he's just mopping. | elya stop don't shoot janitor mopping
Go punch that robot in the nose. | punch robot
Pick up those shells over there. | shells
Leave Boris alone, he's harmless. | leave boris alone
Is there a medkit around here? | medkit
Take the shotgun, cher. | shotgun sha/cher
Follow the puppies. | follow puppies
Head back to where you started. | back started
You're almost at the exit, keep going. | exit keep going
Blast that toaster before it blows up. | toaster
Don't touch the barrel. | don't barrel
Let the janitor do his job. | janitor
Elya, look behind you. | elya behind
What did Skynet just say? | skynet
Quit shooting at the puppies! | quit shooting puppies
I need you to find the armor first. | armor first
Run away from Boris. | run away boris
Hold still for a second. | hold still
How much health have you got? | health
Go through the door on the left. | door left
Put the gun down. | gun down
Hit him with your fists. | hit fists
Get out of there, sha! | out sha/cher
Where is the exit? | where exit
Shoot the other robot first. | shoot other robot
""".strip().splitlines()]
VOICES = ["am_michael", "am_adam", "am_onyx", "af_bella", "am_fenrir", "am_eric", "af_heart", "am_liam", "bf_emma", "am_puck", "bm_george", "bf_isabella"]
SPEEDS = [1.0, 1.2, .9, 1.35, 1.1, .8]
HOME = {"Elya": "ˈɛljə", "sha": "ʃˈæ", "cher": "ʃˈæ"}  # how it is said in Louisiana; every other voice says it by the book
# noise below the voice in dB, loudest sample, does the room echo
KINDS = {"clean": (99, .5, 0), "loud": (30, .95, 1), "room": (20, .3, 1), "quiet": (20, .03, 1), "noisy": (10, .3, 1), "very noisy": (5, .3, 1)}


# ---- making the sound ----
def speak(path):
    """Runs in the environment that has Kokoro."""
    import onnxruntime as ort
    from kokoro_onnx import Kokoro
    m, o = have("~/kokoro", os.path.join(HERE, "..", "..", "build", "kokoro")), ort.SessionOptions()
    o.intra_op_num_threads = 4
    k = Kokoro.from_session(ort.InferenceSession(f"{m}/kokoro-v1.0.onnx", o, providers=["CPUExecutionProvider"]), f"{m}/voices-v1.0.bin")
    n, w, out = np.arange(-48, 49), np.hanning(99)[1:-1], {}
    for i, (text, _) in enumerate(ORDERS):
        for j in (0, 1):  # every order twice, by two people
            v = VOICES[(5 * i + 6 * j) % 12]
            lang = "en-gb" if v[0] == "b" else "en-us"
            ph = k.tokenizer.phonemize(text, lang)
            for word, p in HOME.items() if (i + j) % 2 else ():
                if re.search(rf"\b{word}\b", text):
                    ph = ph.replace(k.tokenizer.phonemize(word, lang).strip(), p)
            a = k.create(ph, voice=v, speed=SPEEDS[(i + 3 * j) % 6], lang=lang, is_phonemes=True)[0]
            y, m3 = np.convolve(a, np.sinc(n * .625) * .625 * w, "same"), len(a) // 3 * 3  # 24 to 16 kHz
            a = np.stack([y[:m3:3], np.convolve(y, np.sinc(n + .5) * w, "same")[1:m3:3]], 1).ravel()
            e = np.sqrt(np.convolve(a * a, np.ones(160) / 160, "same"))
            on = np.flatnonzero(e > e.max() * 10 ** (-32 / 20))
            a = a[max(0, on[0] - 160):on[-1] + 800]
            out[f"{i}_{j}"] = (a / np.abs(a).max()).astype(np.float32)
            out[f"{i}_{j}_end"] = on[-1] - max(0, on[0] - 160)
        print(f"\rspeaking: {i + 1} of {len(ORDERS)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **out)


def hiss(rng, n):
    """A room and the laptop's fans."""
    f = np.fft.rfftfreq(n, 1 / 16000)
    x = np.fft.irfft(np.exp(2j * np.pi * rng.random(len(f))) / np.maximum(f, 60) ** .5, n)
    x = x / x.std() + sum(.5 / (k + 1) * np.sin(2 * np.pi * h * np.arange(n) / 16000 + k) for k, h in enumerate((118, 236, 472, 1180)))
    return x / x.std()


def click(rng):
    return rng.normal(0, 1, 480) * np.exp(-np.arange(480) / 60)


def heard_by_mic(voice, end, kind, rng, tail):
    """-> what the laptop's microphone would give, and where in it the speech ends."""
    snr, peak, echo = KINDS[kind]
    lead = int(16000 * rng.uniform(.12, .4))
    x = np.zeros(lead + end + int(16000 * tail))
    m = min(len(voice), len(x) - lead)
    x[lead:lead + m] = voice[:m]
    if echo:
        h = rng.normal(0, 1, 4800) * 10 ** (-3 * np.arange(4800) / 4800)
        h[:40] = 0
        h *= .35 / np.sqrt((h * h).sum())
        h[0] = 1
        x = np.convolve(x, h)[:len(x)]
    x *= peak / np.abs(x).max()
    x += hiss(rng, len(x)) * np.sqrt((x[lead:lead + end] ** 2).mean()) * 10 ** (-snr / 20)
    x[160:640] += click(rng) * min(.2, peak * .4)  # the key itself
    return x.clip(-1, 1), lead + end


def words(t):
    t = re.sub(r"[^a-z' ]", " ", t.lower().replace("’", "'"))
    for a, b in ((r"\bshot ?guns?\b", "shotgun"), (r"\bmed ?kits?\b", "medkit"), (r"\bsky net\b", "skynet"), (r"\bdo not\b|\bdont\b", "don't"), (r"\bchain saw\b", "chainsaw"), (r"\barmour\b", "armor"), (r"\bwhere's\b", "where is")):
        t = re.sub(a, b, t)
    return t.split()


def missing(text, i):
    w = words(text)
    return [k for k in ORDERS[i][1].split() if not any(x in w for x in k.split("/"))]


# ---- listening ----
class Old:
    """The ears from before: they get everything at once, when the key comes up."""

    def __init__(self):
        src = subprocess.run(["git", "show", OLD], cwd=HERE, capture_output=True, text=True, check=True).stdout
        self.dir = f"/dev/shm/ears_old_{os.getpid()}.py"
        with open(self.dir, "w") as f:
            f.write(src)
        m = types.ModuleType("ears_old")
        m.__file__ = self.dir
        exec(compile(src, self.dir, "exec"), m.__dict__)
        self.e = m.Ears()
        self.ok, self.p, self.b, self.engine = self.e.ok, self.e.p, b"", "old"

    ready = property(lambda s: s.e.ready)

    def feed(self, b):
        self.b += b

    def open(self):
        self.b = b""

    def close(self):
        self.t = time.time()
        self.e.jobs.put(self.b)

    def poll(self):
        if self.e.out.empty():
            return [dict(kind="final", text="", t=time.time(), t_release=self.t, lost=1)] if hasattr(self, "t") and time.time() - self.t > 15 else []
        return [dict(kind="final", text=self.e.out.get(), t=time.time(), t_release=self.t)]

    def stop(self):
        self.e.stop()
        os.unlink(self.dir)


def press(e, x):
    """Hold the key while x plays, 20 ms at a time, each piece when a microphone would have it. -> when it began, events"""
    b, ev, t0 = (x * 32767).astype("<i2").tobytes(), [], time.time()
    e.poll()
    e.open()
    for i in range(0, len(b), 640):
        while (left := t0 + min(len(b), i + 640) / 32000 - time.time()) > 0:
            time.sleep(min(left, .002))
            ev += e.poll()
        e.feed(b[i:i + 640])
    e.close()
    while not ev or ev[-1]["kind"] != "final":
        time.sleep(.0005)
        ev += e.poll()
    return t0, ev


def acted(ev):
    """When the game stops waiting for the key: the same words for more than 0.22 s. -> time, words"""
    heard, since = "", 0
    for v in ev[:-1]:
        t = words(v["text"])
        if t != heard:
            heard, since = t, v["t"]
        elif v["t"] - since > .22 and len(t) > 1:
            return v["t"], t


def noise(rng, k):
    """Nobody says anything: a tap on the key, coughs, claps, typing, beeps, humming."""
    x = hiss(rng, int(16000 * (.1 if k % 6 == 0 else rng.uniform(1, 2.5)))) * [.002, .006, .02][k % 3]
    n = int(rng.uniform(3000, 9000))
    t = np.arange(n) / 16000
    b = [np.zeros(1), np.convolve(rng.normal(0, 1, n), np.ones(5) / 5, "same") * np.exp(-t * 14), rng.normal(0, 1, n) * np.exp(-t * 90), np.tile(click(rng), 20)[:n],
         np.sign(np.sin(2 * np.pi * 330 * (1 + (t * 8).astype(int) % 4 / 4) * t)), sum(np.sin(2 * np.pi * 140 * h * t) / h for h in range(1, 8)) * np.hanning(n)][k % 6]
    x[-len(b) - 1600 if len(x) > n + 1600 else 0:][:len(b)] += b / max(1e-9, np.abs(b).max()) * rng.uniform(.1, .6)
    x[160:640] += click(rng) * .1
    return x.clip(-1, 1)


def used(pid):
    """-> processor seconds so far, MB of memory, MB on the card"""
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    rss = int(open(f"/proc/{pid}/status").read().split("VmRSS:")[1].split()[0]) / 1024
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    except OSError:
        out = ""
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK"), rss, sum(int(l.split(",")[1]) for l in out.splitlines() if l.split(",")[0] == str(pid))


def engine(name, sound, n, show):
    t = time.time()
    if name == "old":
        e = Old()
    else:
        os.environ["EARS"] = name
        from ears import Ears
        e = Ears()
    e.feed(b"")
    while e.ok and not e.ready:
        time.sleep(.02)
    if not e.ok:
        print(f"{name}: cannot run here")
        return None
    r = dict(load=time.time() - t, at_once=[], later=[], first=[], early=[], hasty=0, good=0, words=[0, 0], kinds=collections.Counter(), held=0, wrong=[], noise=0)
    cpu = used(e.p.pid)[0]
    for k in range(2 * n):
        i, j = k // 2 * len(ORDERS) // n, k % 2
        late = j * (.6 if i % 2 else .25)  # let go right at the end of the last word, or a little later as people do
        voice, kind = VOICES[(5 * i + 6 * j) % 12], list(KINDS)[(i + i // 6 + 3 * j) % 6]
        x, end = heard_by_mic(sound[f"{i}_{j}"], int(sound[f"{i}_{j}_end"]), kind, np.random.default_rng([7, i, j]), late)
        t0, ev = press(e, x)
        text, bad, t_end = ev[-1]["text"], missing(ev[-1]["text"], i), t0 + end / 16000
        if not ev[-1].get("lost"):
            r["later" if late else "at_once"].append(ev[-1]["t"] - (ev[-1]["t_release"] if late else t_end))
        r["first"] += [v["t"] - t_end for v in ev if not missing(v["text"], i)][:1]
        a = acted(ev)
        if a:
            r["early"].append(a[0] - t_end)
            r["hasty"] += a[1] != words(text)
        r["good"] += not bad
        r["kinds"][kind, not bad] += 1
        r["words"] = [r["words"][0] + len(ORDERS[i][1].split()) - len(bad), r["words"][1] + len(ORDERS[i][1].split())]
        r["held"] += len(x) / 16000
        if bad:
            r["wrong"].append(f"{kind:10} {voice:11} {ORDERS[i][0]!r} -> {text!r}")
        if a and a[1] != words(text):
            r["wrong"].append(f"{kind:10} {voice:11} acted too soon on {' '.join(a[1])!r}, it became {text!r}")
        if show:
            print(f"{name} {kind:10} {voice:11} {'X ' if bad else '  '}{ORDERS[i][0]!r}")
            for v in ev:
                print(f"      {v['t'] - t_end:+.3f} {v['kind']:7} {v['text']!r}")
        time.sleep(.15)
    cpu, r["mb"], r["card"] = used(e.p.pid)[0] - cpu, *used(e.p.pid)[1:]
    r["load_cores"], r["n"] = cpu / r["held"], 2 * n
    for k in range(24):
        text = press(e, noise(np.random.default_rng([9, k]), k))[1][-1]["text"]
        r["noise"] += bool(text)
        if text:
            r["wrong"].append(f"nothing was said -> {text!r}")
    e.stop()
    return r


def ms(L):
    return " / ".join(f"{1000 * v:.0f}" for v in (np.median(L), np.quantile(L, .9), max(L))) if L else "-"


# ---- how much is lost before the microphone is open ----
def start_of_sound():
    """A recorder that is open all along against one that opens at 'key down', both on a silent, invisible loudspeaker of our own."""
    os.environ["EARS_MIC"] = f"{SINK}.monitor"
    import ears
    run = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
    was = run("pactl", "get-default-sink"), run("pactl", "get-default-source")
    mod, play, lost = run("pactl", "load-module", "module-null-sink", f"sink_name={SINK}", "sink_properties=priority.session=1 priority.driver=1"), None, {}

    def parec():
        p = subprocess.Popen(["parec", "--format=s16le", "--rate=16000", "--channels=1", "--latency-msec=30", "-d", f"{SINK}.monitor"], stdout=subprocess.PIPE)
        time.sleep(.5)
        p.terminate()
        return p.stdout.read()

    class Clocked(ears.Take):
        def add(self, b=b"", held=True):
            super().add(b, held)
            self.began = min(getattr(self, "began", 1e18), time.time() - len(self.b) / 32000)  # when its first sample was in the air

    def new(long=.5):
        t = Clocked()
        threading.Thread(target=mic.listen, args=(t,), daemon=True).start()
        if not long:
            return t
        time.sleep(long)
        t.add(held=False)
        return bytes(t.b)
    try:
        play = subprocess.Popen(["paplay", "--raw", "--format=s16le", "--rate=48000", "--channels=1", "-d", SINK], stdin=subprocess.PIPE)
        noise = np.random.default_rng(1).normal(0, 6000, 48000 * 30).clip(-32000, 32000).astype("<i2").tobytes()

        def pump():
            try:
                play.stdin.write(noise)
            except OSError:
                pass
        threading.Thread(target=pump, daemon=True).start()
        time.sleep(1)
        mic = ears.Mic()
        ref, marks = new(0), []
        time.sleep(1)
        for k in range(16):
            at = int((time.time() - ref.began) * 16000)
            marks.append((k % 2, at, np.frombuffer([parec, new][k % 2](), "<i2").astype(float)))
            time.sleep(.2)
        ref.add(held=False)
        y = np.frombuffer(bytes(ref.b), "<i2").astype(float)
        for k, at, x in marks:
            if len(x) > 2000:
                c = np.correlate(y[max(0, at - 800):at + 9000], x[400:1600], "valid")
                lost.setdefault(k, []).append((max(0, at - 800) + int(np.argmax(c)) - 400 - at) / 16000)
    finally:
        if play:
            play.kill()
        if mod.isdigit():
            run("pactl", "unload-module", mod)
        del os.environ["EARS_MIC"]
    if was != (run("pactl", "get-default-sink"), run("pactl", "get-default-source")):
        print("careful: the default sound devices changed during the test")
    return lost


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engines", nargs="*", default=["cpu"])
    p.add_argument("--orders", type=int, default=len(ORDERS), help="only that many of the %d orders" % len(ORDERS))
    p.add_argument("--show", action="store_true", help="every event")
    p.add_argument("--speak", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.speak:
        return speak(a.speak)
    if not os.path.exists(CACHE):
        subprocess.run([KOKORO, os.path.abspath(__file__), "--speak", CACHE], check=True)
    sound, res = np.load(CACHE), {}
    for name in a.engines:
        r = engine(name, sound, a.orders, a.show)
        if r:
            res[name] = r
            print(f"\n{name}: what went wrong")
            for l in r["wrong"]:
                print("   ", l)
    rows = [("end of speech to final text, let go at once: middle / 90% / worst, ms", lambda r: ms(r["at_once"])),
            ("let go to final text, key held 0.25 or 0.6 s longer, ms", lambda r: ms(r["later"])),
            ("first text with every word that matters, against the end of speech, ms", lambda r: f"{1000 * np.median(r['first']):+.0f}"),
            ("key still down: the game acts (same words for 0.22 s) after, ms", lambda r: ms(r["early"])),
            ("   and that was not the whole order", lambda r: f"{r['hasty']} of {len(r['early'])}"),
            ("orders with every word that matters", lambda r: f"{100 * r['good'] / r['n']:.0f}% of {r['n']}"),
            ("words that matter", lambda r: f"{100 * r['words'][0] / r['words'][1]:.0f}%")]
    rows += [(f"   orders right, {k}", lambda r, k=k: f"{100 * r['kinds'][k, True] / max(1, r['kinds'][k, True] + r['kinds'][k, False]):.0f}%") for k in KINDS]
    rows += [("words made up out of 24 noises", lambda r: r["noise"]), ("start-up, s", lambda r: f"{r['load']:.1f}"),
             ("memory / on the card, MB", lambda r: f"{r['mb']:.0f} / {r['card']}"), ("processor cores while the key is held", lambda r: f"{r['load_cores']:.2f}")]
    print("\n" + " " * 74 + "".join(f"{n:>20}" for n in res))
    for label, f in rows:
        print(f"{label:74}" + "".join(f"{str(f(r)):>20}" for r in res.values()))
    lost = start_of_sound() if shutil.which("pactl") and shutil.which("parec") else {}
    print("lost when the key goes down, ms: " + ", ".join(f"{('parec, as before', 'now')[k]} {1000 * np.median(v):.0f} (worst {1000 * max(v):.0f})" for k, v in sorted(lost.items())))


if __name__ == "__main__":
    main()
