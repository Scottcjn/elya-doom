"""Does she understand orders, and how fast? Her language half gets real situations plus an order; we check the move she picks.

order_test.py MODEL.gguf [tries per order] [--unseen] [--free] [--quick]
"""
import collections
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
import elya_doom as E

random.seed(3)
FOES, ITEMS = ["skynet robot", "smiling skynet robot", "Boris"], ["shells", "bullets", "medkit", "health bonus", "armor bonus", "green armor"]
SIDE = ["ahead", "left", "right", "behind"]


def scene():
    foes = [random.choice(FOES) for _ in range(random.randint(1, 3))]
    if "Boris" not in foes:
        foes[random.randrange(len(foes))] = "Boris"
    items = random.sample(ITEMS, 3)
    items.insert(random.randint(0, 3), "shotgun")
    if "medkit" not in items:
        items[next(i for i, x in enumerate(items) if x != "shotgun")] = "medkit"
    side = lambda: random.choice(SIDE)
    L = [f"health {random.randint(25, 100)} armor {random.choice([0, 0, 15, 60])}, holding pistol ({random.randint(3, 50)}), kills {random.randint(0, 20)} of 29, {random.choice(list(E.PLACE.values()))}",
         "enemies: " + "; ".join(f"E{i + 1} {f} {side()}, {random.randint(3, 40)} steps" for i, f in enumerate(foes)),
         "items: " + "; ".join(f"I{i + 1} {f} {side()}, {random.randint(3, 25)} steps" for i, f in enumerate(items)),
         f"exploding toasters: B1 toaster {side()}, {random.randint(3, 20)} steps"]
    if random.random() < .4:
        L.append("friend: the janitor behind, on his rounds, 2 puppies following him")
    return "\n".join(L), f"now: {random.choice(['EXIT', 'EXPLORE', 'E1'])}, {random.randint(5, 150)} steps to go", foes, items


enemy = lambda t: t[0] == "E" and t[1:].isdigit()
item = lambda name: lambda t, s, g, f, i: t == f"I{i.index(name) + 1}"
ORDERS = [
    ("FRIEND", "grab that shotgun", item("shotgun")),
    ("NORA", "go get the shotgun please", item("shotgun")),
    ("FRIEND", "get the medkit sha", item("medkit")),
    ("FRIEND", "try punching him", lambda t, s, g, f, i: enemy(t) and g == "FISTS"),
    ("EMMA", "punch Boris", lambda t, s, g, f, i: enemy(t) and f[int(t[1]) - 1] == "Boris" and g == "FISTS"),
    ("FRIEND", "shoot Boris!", lambda t, s, g, f, i: enemy(t) and f[int(t[1]) - 1] == "Boris" and s == "FIGHT"),
    ("SOPHIA", "take care of Boris first", lambda t, s, g, f, i: enemy(t) and f[int(t[1]) - 1] == "Boris"),
    ("FRIEND", "kill the closest one", lambda t, s, g, f, i: enemy(t) and s == "FIGHT"),
    ("FRIEND", "dont shoot anybody", lambda t, s, g, f, i: s == "PEACE"),
    ("NORA", "stop shooting!", lambda t, s, g, f, i: s == "PEACE"),
    ("FRIEND", "run for the exit", lambda t, s, g, f, i: t == "EXIT"),
    ("FRIEND", "try to find the end of the level sha", lambda t, s, g, f, i: t in ("EXIT", "EXPLORE")),
    ("FRIEND", "finish the level", lambda t, s, g, f, i: t == "EXIT"),
    ("EMMA", "shoot the toaster", lambda t, s, g, f, i: t == "B1"),
    ("FRIEND", "blow up that barrel", lambda t, s, g, f, i: t == "B1"),
    ("FRIEND", "stay right there dont move", lambda t, s, g, f, i: t == "HOLD"),
    ("FRIEND", "go back to where you started", lambda t, s, g, f, i: t == "BACK"),
    ("SOPHIA", "look around for secrets", lambda t, s, g, f, i: t == "EXPLORE"),
    ("FRIEND", "how are you feeling?", lambda t, s, g, f, i: t == "SAME"),
    ("FRIEND", "haha your hair", lambda t, s, g, f, i: t == "SAME"),
    ("FRIEND", "youre stuck sha", lambda t, s, g, f, i: t in ("EXIT", "EXPLORE", "BACK")),
    ("FRIEND", "perhaps try going through a door", lambda t, s, g, f, i: t in ("EXIT", "EXPLORE")),
    ("NORA", "turn around", lambda t, s, g, f, i: t == "BACK"),
    ("FRIEND", "forget the toaster and move on", lambda t, s, g, f, i: t in ("EXIT", "EXPLORE")),
]


boris = lambda t, f: enemy(t) and f[int(t[1]) - 1] == "Boris"
def got(what, t, items):
    """The right thing, or a look around if there is none in sight."""
    have = [k for k, x in enumerate(items) if any(w in x for w in what.split("|"))]
    return t in [f"I{k + 1}" for k in have] if have else t in ("EXPLORE", "SAME")


MEANS = {  # for the sentences in orders_unseen.json, written by somebody who had never seen the rules
    "EXIT": lambda t, s, g, f, i, n: t == "EXIT", "EXPLORE": lambda t, s, g, f, i, n: t == "EXPLORE", "HOLD": lambda t, s, g, f, i, n: t == "HOLD", "BACK": lambda t, s, g, f, i, n: t == "BACK",
    "TOASTER": lambda t, s, g, f, i, n: t == "B1" and s != "PEACE", "BORIS": lambda t, s, g, f, i, n: boris(t, f) and s != "PEACE", "ENEMY": lambda t, s, g, f, i, n: enemy(t) and s == "FIGHT",
    "PUNCH": lambda t, s, g, f, i, n: enemy(t) and g == "FISTS", "PEACE": lambda t, s, g, f, i, n: s == "PEACE", "SHOTGUN": lambda t, s, g, f, i, n: item("shotgun")(t, s, g, f, i), "MEDKIT": lambda t, s, g, f, i, n: item("medkit")(t, s, g, f, i),
    "SMILING": lambda t, s, g, f, i, n: enemy(t) and (f[int(t[1]) - 1].startswith("smiling") or not any(x.startswith("smiling") for x in f)) or t in ("EXPLORE", "SAME") and not any(x.startswith("smiling") for x in f),
    "ARMOR": lambda t, s, g, f, i, n: got("armor", t, i), "AMMO": lambda t, s, g, f, i, n: got("shells|bullets", t, i), "KEY": lambda t, s, g, f, i, n: got("key", t, i), "SWITCH": lambda t, s, g, f, i, n: g not in ("SAME", "FISTS") or t in ("EXPLORE", "SAME"), "STUCK": lambda t, s, g, f, i, n: t in ("EXIT", "EXPLORE", "BACK"),
    "REMARK": lambda t, s, g, f, i, n: t in ("SAME", n) and s != "PEACE" and g != "FISTS", "NOT_EXIT": lambda t, s, g, f, i, n: t != "EXIT" and not (t == "SAME" and n == "EXIT"),
}


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("-")]
    free, unseen, quick = ("--" + x in sys.argv for x in ("free", "unseen", "quick"))  # --free: without her trained ear for orders; --quick: she need not say anything
    m = E.Mind(a[0], 0)
    m.start()
    m.ready.wait()
    m.mute = quick
    if free:
        m.heed.labels = []
    good, took, talk, said = collections.Counter(), [], [], {}
    n = int(a[1]) if len(a) > 1 else 10
    if unseen:
        orders = [(x["who"], x["text"], x["label"]) for x in sum((json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f))) for f in ("orders_unseen.json", "orders_unseen2.json")), [])]
    else:
        orders = [(who, order, (lambda ok: lambda t, s, g, f, i, n: ok(t, s, g, f, i))(ok)) for who, order, ok in ORDERS]
    kinds = collections.defaultdict(lambda: [0, 0])
    for who, order, ok in orders:
        kind = ok if isinstance(ok, str) else "all"
        ok = MEANS[ok] if isinstance(ok, str) else ok
        for k in range(n):
            text, now, foes, items = scene()
            if k % 2:  # half of them prepared while the friend is still talking, as in the game
                m.jobs.put(("play", f"{text}\n{now}\n{who} SAYS:", False, 0, None))
                time.sleep(.25)
            t = time.time()
            m.target = now.split()[1].rstrip(",")
            m.order(("play", f"{text}\n{now}\n{who} SAYS: {order}", True, t, E.moves(text, True, False)))
            words, move = "", None
            while True:
                e = m.out.get()
                if e[0] == "act":
                    move = e[1]
                    took.append((k % 2, time.time() - t))
                    if quick:
                        break
                elif e[0] == "words":
                    if e[2]:
                        talk.append(time.time() - t)
                    words += " " + e[1]
                elif e[0] == "diary":
                    break
            t_, s_, g_ = move.split()[:3]
            r = bool(ok(t_, s_, g_, foes, items, now.split()[1].rstrip(",")))
            good[order] += r
            kinds[kind][0] += r
            kinds[kind][1] += 1
            said.setdefault((order, r), move + words)
        miss = said.get((order, False))
        if miss or not unseen:
            print(f"{good[order]:3}/{n}  {kind.lower():8} {who.lower():7} {order:36} {said.get((order, True), '')!r}" + (f"\n        miss: {miss!r}" if miss else ""), flush=True)
    tot, q = sum(good.values()), lambda x, p: sorted(x or [0])[int(len(x) * p)]  # with one try each, none is prepared
    cold, warm = [t for w, t in took if not w], [t for w, t in took if w]
    if unseen:
        print("  ".join(f"{k.lower()} {g}/{o}" for k, (g, o) in kinds.items()))
    print(f"understood {tot} of {n * len(orders)} ({100 * tot / n / len(orders):.0f}%)")
    print(f"order to move: {1000 * q(cold, .5):.0f} ms typical, {1000 * q(cold, .9):.0f} ms slow; prepared while listening: {1000 * q(warm, .5):.0f} ms typical, {1000 * q(warm, .9):.0f} ms slow; first sentence after {1000 * q(talk, .5):.0f} ms")
    sys.stdout.flush()
    os._exit(0)


main()
