"""Teach the reflex net: copy a scripted teacher for a few minutes, then practise past it with PPO.

train.py OUT.npz --minutes 20
Everything it learns from comes out of Doom itself (mind.c); every exam starts at the real level start.
"""
import argparse
import copy
import os
import threading
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pool as pl
from pool import EV, HEADS, NEV, NOBS, Pool

TURN = np.array([-60, -30, -12, -5, -2, -.7, 0, .7, 2, 5, 12, 30, 60], np.float32)
E = {n: i for i, n in enumerate(EV)}
SPLIT = list(HEADS)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def net(out, gain, w=256):
    ls = [nn.Linear(NOBS, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, out)]
    for l in ls[::2]:
        nn.init.orthogonal_(l.weight, 2 ** .5)
        nn.init.zeros_(l.bias)
    nn.init.orthogonal_(ls[-1].weight, gain)
    return nn.Sequential(*ls)


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi, self.v = net(sum(HEADS), .01), net(1, 1., 512)

    def logp(self, x):
        return [F.log_softmax(l, -1) for l in self.pi(x).split(SPLIT, -1)]


def teacher(o):
    """A plain rule book: face the enemy and shoot while walking the path, dodge, open doors."""
    n = len(o)
    deg = lambda c, s: np.degrees(np.arctan2(o[:, s], o[:, c]))
    fight, peace, path, hold = o[:, 31] > 0, o[:, 33] > 0, o[:, 14] > 0, o[:, 24] > 0
    foe, foc = o[:, 50] > 0, o[:, 26] > 0
    aim = np.where(foc, deg(27, 28), deg(51, 52))
    dist = np.where(foc, o[:, 30], o[:, 54]) * 1024
    way = deg(15, 16)
    snack = (o[:, 94] > 0) & ~foe & (o[:, 97] < .7) & ~hold & (o[:, 25] < 1)
    way = np.where(snack, deg(95, 96), way)
    path = path | snack
    tgt = (foe | foc) & fight
    fist = (o[:, 3] > 0) & tgt
    want = np.where(tgt, aim, np.where(path, way, np.where(foe, deg(51, 52), 0)))
    turn = np.abs(want[:, None] - TURN[None]).argmin(1)
    off = np.abs(want - TURN[turn])
    fire = tgt & (off < np.maximum(1.6, np.degrees(np.arctan2(18, np.maximum(dist, 20))))) & (~fist | (dist < 90))
    move = np.where(fist, aim, way) - TURN[turn]
    c, s = np.cos(np.radians(move)), np.sin(np.radians(move))
    go = path | fist
    there = (o[:, 18] < .1) & hold
    close = tgt & ~fist & (o[:, 22] > 0) & (dist < 220)  # near enough: circle, don't hug
    fwd = np.where(go & ~there & ~close, np.where(c > .38, 2, np.where(c < -.38, 0, 1)), 1)
    side = np.where(go & ~there & ~close, np.where(s > .38, 0, np.where(s < -.38, 2, 1)), 1)
    roomier = np.where(o[:, 38] > o[:, 46], 0, 2)
    side = np.where((close | (tgt & there)) & (dist < 700), roomier, side)
    melee = tgt & ~fist & (o[:, 56] < 1) & (dist < 140)
    fwd = np.where(melee, 0, fwd)
    dodge = (o[:, 82] > 0) & (o[:, 87] > 0) & (np.abs(o[:, 86]) < .2) & (o[:, 85] < .7)
    side = np.where(dodge, np.where(o[:, 86] > 0, 2, 0), side)
    use = (o[:, 11] > 0) & (o[:, -1] < .5) & ~(tgt & fire) & (np.abs(way) < 50)
    return np.stack([turn, fwd, side, fire & ~peace, use], 1).astype(np.uint8)


def reward(o, a, e, death=12, hurt=.03):
    """o: what she saw before acting. Doing what she was told pays; the stance changes what counts."""
    fight, evade, peace, hold, ex = o[:, 31], o[:, 32], o[:, 33], o[:, 24], o[:, 25]
    r = .064 * e[:, E["progress"]].clip(-4, 4) * (1 - hold)
    r += fight * (1.5 * e[:, E["kills"]] + .012 * e[:, E["dealt"]]) + .015 * e[:, E["focus"]]
    r -= (hurt + .02 * evade) * e[:, E["taken"]]
    r += .012 * e[:, E["items"]].clip(0, 40) + 3 * e[:, E["reached"]] * (1 - hold)
    r += e[:, E["exited"]] * (13 * ex - 3) - death * e[:, E["died"]]
    r -= .06 * e[:, E["wasted"]] + .004 * e[:, E["use_bad"]] + peace * .2 * a[:, 3] + .003 + 8 * e[:, E["dawdled"]]
    r += hold * (.006 * (o[:, 18] < .2) + .003)
    return r


def careful(o, o2, e, d, gamma, care, cover):
    """Two nudges towards staying in one piece. Health is worth more the less of it is left (counted as a potential, so it
    changes what she learns first, not what is best); and being in plain view of a crowd costs a little at once, not only when it hits."""
    worth = lambda q: care * np.sqrt(np.clip(q[:, 0], 0, 1))
    after = np.where(e[:, E["died"]] > 0, 0, np.where(d > 0, worth(o), worth(o2)))
    seen = sum(o2[:, 50 + 8 * i] * o2[:, 57 + 8 * i] * np.clip(1.1 - o2[:, 54 + 8 * i] * 1.14, .1, 1) * (.6 + .4 * o2[:, 56 + 8 * i]) for i in range(4))
    return gamma * after - worth(o) - cover * seen * (d == 0)


def second_pool(n, threads):
    """The C pool keeps its state in the library, so a second pool needs its own copy of it."""
    src = os.path.join(pl.ROOT, "build/native/libpool.so")
    dst = f"/dev/shm/pool_eval_{os.getpid()}.so"
    shutil.copy(src, dst)
    import ctypes
    keep = ctypes.CDLL
    ctypes.CDLL = lambda p=None, *a, **k: keep(dst if p == src else p, *a, **k)
    try:
        return Pool(n, threads)
    finally:
        ctypes.CDLL = keep
        os.unlink(dst)


def exam(P, act, skill, levels=(1,)):
    """Level start, order "reach the exit, fight what you meet". Three minutes per game at most."""
    P.config(levels, skill, skill, 1, 0)
    o = P.reset().copy()
    n = P.n
    over, res = np.zeros(n, bool), np.zeros((n, 5))
    for t in range(3151):
        a = act(o)
        a[over] = (6, 1, 1, 0, 0)
        live = ~over
        o, e, d = P.step(a)
        o = o.copy()
        for i in np.nonzero(live & (d > 0))[0]:
            inf = P.info(i)
            res[i] = e[i, E["exited"]], e[i, E["died"]], inf[11] / 35, max(inf[0], 0), inf[1] / max(inf[2], 1)
        over |= d > 0
        if over.all():
            break
    w = res[:, 0] > 0
    return dict(exit=w.mean(), died=res[:, 1].mean(), secs=float(np.median(res[w, 2])) if w.any() else 0, health=float(res[w, 3].mean()) if w.any() else 0, kills=res[:, 4].mean())


def show(tag, r):
    print(f"  {tag:18} exit {r['exit'] * 100:3.0f}%  died {r['died'] * 100:3.0f}%  {r['secs']:4.0f}s  health {r['health']:3.0f}  kills {r['kills'] * 100:3.0f}%", flush=True)


def save(ag, path, **meta):
    sd = {f"pi{i}.{k}": getattr(l, k).detach().cpu().numpy() for i, l in enumerate(ag.pi) if isinstance(l, nn.Linear) for k in ("weight", "bias")}
    np.savez(path, **sd, **{f"v.{k}": v.cpu().numpy() for k, v in ag.v.state_dict().items()}, **{k: np.array(v) for k, v in meta.items()})


def policy(ag):
    """The current policy as a plain function on the processor: senses in, one move out (sampled if rng is given)."""
    pi = copy.deepcopy(ag.pi).cpu()

    def f(o, rng=None):
        with torch.inference_mode():
            q = pi(torch.from_numpy(o))
            act, lp, rows = np.empty((len(o), len(HEADS)), np.uint8), 0, torch.arange(len(o))
            for k, x in enumerate(q.split(SPLIT, -1)):
                x = F.log_softmax(x, -1)
                b = (x if rng is None else x - torch.empty_like(x).exponential_().log()).argmax(1)
                act[:, k] = b.numpy()
                lp = lp + x[rows, b]
        return act, lp.numpy()
    return f


def load(ag, path):
    """Pick up an earlier net. New senses start with weight zero, so at first it plays exactly as before."""
    z = np.load(path)
    old = z["pi0.weight"].shape[1]
    for i, l in enumerate(ag.pi):
        if isinstance(l, nn.Linear):
            w = z[f"pi{i}.weight"]
            if i == 0 and old != NOBS:
                x = np.zeros((w.shape[0], NOBS), np.float32)
                x[:, :old - 5], x[:, -5:] = w[:, :old - 5], w[:, -5:]
                w = x
            l.weight.data, l.bias.data = torch.from_numpy(w).to(dev), torch.from_numpy(z[f"pi{i}.bias"]).to(dev)
    v = {k[2:]: torch.from_numpy(z[k]).to(dev) for k in z.files if k.startswith("v.")}
    if all(v[k].shape == t.shape for k, t in ag.v.state_dict().items()):
        ag.v.load_state_dict(v)
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--maps", type=int, nargs="+", default=[1, 1, 1, 1, 1, 1, 5, 7])
    ap.add_argument("--resume")
    ap.add_argument("--skills", type=int, nargs=2, default=(2, 4))
    ap.add_argument("--death", type=float, default=12)
    ap.add_argument("--hurt", type=float, default=.01)
    ap.add_argument("--care", type=float, default=4)
    ap.add_argument("--cover", type=float, default=.006)
    ap.add_argument("--ent", type=float, default=.008)
    ap.add_argument("--test-maps", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--gamma", type=float, default=.998)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=64)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    t0 = time.time()
    P, X = Pool(a.envs, a.threads), second_pool(192, a.threads)
    ag = Agent().to(dev)
    P.config(a.maps, *a.skills, 0, 1)
    o = P.reset().copy()
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    print(f"arena open: {a.envs} games, {time.time() - t0:.1f}s", flush=True)
    frames = 0
    critic_ready = False
    if a.resume:
        critic_ready = load(ag, a.resume)
    else:  # copy the teacher; more and more often the student steers and the teacher only corrects
        for s in (3, 4):
            show(f"teacher, skill {s}", exam(X, lambda q: teacher(q), s))
        opt = torch.optim.Adam(ag.pi.parameters(), 1e-3)
        N = 1_500_000 // a.envs * a.envs
        bo, ba, fill, rng = torch.zeros((N, NOBS), device=dev), torch.zeros((N, 5), dtype=torch.long, device=dev), 0, np.random.default_rng(1)
        for rnd in range(10):
            mine = policy(ag)
            for _ in range(N // 10 // a.envs):
                lab = teacher(o)
                act = np.where((rng.random(a.envs) < rnd / 9)[:, None], mine(o, rng)[0], lab)
                k = slice(fill, fill + a.envs)
                bo[k], ba[k] = T(o), T(lab.astype(np.int64))
                fill += a.envs
                o = P.step(act)[0].copy()
                frames += a.envs
            for _ in range(500):
                i = torch.randint(0, fill, (4096,), device=dev)
                loss = sum(F.nll_loss(lp, ba[i, h]) for h, lp in enumerate(ag.logp(bo[i])))
                opt.zero_grad()
                loss.backward()
                opt.step()
        print(f"[{time.time() - t0:4.0f}s] copied the teacher, loss {loss.item():.2f}", flush=True)
        for s in (3, 4):
            show(f"copy, skill {s}", exam(X, lambda q: policy(ag)(q)[0], s))
        del bo, ba

    H, n = a.steps, a.envs
    opt = torch.optim.Adam(ag.parameters(), a.lr, eps=1e-5)
    rng, rsum, rets, box = np.random.default_rng(0), np.zeros(n), [], {}

    def play(act_fn, start):
        """One round of practice on the processor."""
        q = start
        O, A = np.empty((H, n, NOBS), np.float32), np.empty((H, n, 5), np.uint8)
        LP, R, D = np.empty((H, n), np.float32), np.empty((H, n), np.float32), np.empty((H, n), np.uint8)
        for t in range(H):
            act, lp = act_fn(q, rng)
            q2, e, d = P.step(act)
            r = reward(q, act, e, a.death, a.hurt) + careful(q, q2, e, d, a.gamma, a.care, a.cover)
            O[t], A[t], LP[t], R[t], D[t] = q, act, lp, r, d
            rsum[:] += r
            for i in np.nonzero(d)[0]:
                rets.append(rsum[i])
                rsum[i] = 0
            q = q2.copy()
        box["round"] = O, A, LP, R, D, q

    play(policy(ag), o)
    best, it, tp, ret_std, last_exam = -1, 0, time.time(), 10., time.time()
    budget = a.minutes * 60
    while time.time() - t0 < budget:
        x = min(1, (time.time() - tp) / (budget - (tp - t0)))
        for g in opt.param_groups:
            g["lr"] = a.lr * (1 - x) + a.lr / 10 * x
        O, A, LP, R, D, nxt = box["round"]
        th = threading.Thread(target=play, args=(policy(ag), nxt))
        th.start()  # the next round is played while this one is learned from
        warm = it < 25 and not critic_ready  # let the critic learn before it may steer
        if len(rets) > 50:
            ret_std = .98 * ret_std + .02 * max(1., float(np.std(rets[-2000:])))
        fo, fa, fl = T(O).reshape(-1, NOBS), T(A.astype(np.int64)).reshape(-1, 5), T(LP).reshape(-1)
        with torch.no_grad():
            V = torch.cat([ag.v(c)[:, 0] for c in fo.split(65536)]).reshape(H, n)
            v1, adv, g = ag.v(T(nxt))[:, 0], torch.zeros_like(V), 0
            rr, over = T(R) / ret_std, T((D > 0).astype(np.float32))
            for t in reversed(range(H)):  # after a game comes the next one: finishing is never the end of all rewards, so there is no point in putting it off
                nv = v1 if t == H - 1 else V[t + 1]
                g = rr[t] + a.gamma * nv - V[t] + a.gamma * .95 * (1 - over[t]) * g
                adv[t] = g
            fd, fr = adv.reshape(-1), (adv + V).reshape(-1)
        ent, kls = a.ent * (1 - x) + .001 * x, []
        for ep in range(3):
            for i in torch.randperm(H * n, device=dev).split(8192):
                lps = ag.logp(fo[i])
                lp = sum(l.gather(-1, fa[i, h:h + 1])[:, 0] for h, l in enumerate(lps))
                ad = (fd[i] - fd[i].mean()) / (fd[i].std() + 1e-6)
                lr_ = lp - fl[i]
                ratio = lr_.exp()
                loss = .5 * F.mse_loss(ag.v(fo[i])[:, 0], fr[i])
                H_ = -sum((l.exp() * l).sum(-1).mean() for l in lps)
                if not warm:
                    loss = loss - torch.min(ad * ratio, ad * ratio.clamp(.8, 1.2)).mean() - ent * H_
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ag.parameters(), .5)
                opt.step()
                kls.append((ratio - 1 - lr_).mean().detach())
            if torch.stack(kls[-4:]).mean() > .03:
                break
        th.join()
        frames += H * n
        it += 1
        if time.time() - last_exam > 120 or time.time() - t0 >= budget:
            f = policy(ag)
            r3, r4 = (exam(X, lambda q: f(q)[0], s, a.test_maps) for s in (3, 4))
            var = 1 - ((fr - V.reshape(-1)) ** 2).mean() / fr.var()
            print(f"[{time.time() - t0:4.0f}s] {frames / 1e6:.0f}M decisions = {frames * 2 / 35 / 86400:.0f} days of play, {H * n * it / (time.time() - tp) / 1e3:.0f}k/s, "
                  f"return {np.mean(rets[-2000:]):.1f}, entropy {H_.item():.2f}, kl {torch.stack(kls).mean().item():.3f}, critic {var.item():.2f}", flush=True)
            show("exam, skill 3", r3)
            show("exam, skill 4", r4)
            score = r3["exit"] + 2 * r4["exit"] + .5 * r4["kills"] + .001 * r4["health"]
            if score > best:
                best = score
                save(ag, a.out, frames=frames, exit3=r3["exit"], exit4=r4["exit"])
                print("  saved", flush=True)
            save(ag, a.out.replace(".npz", "-last.npz"), frames=frames)
            last_exam = time.time()


if __name__ == "__main__":
    main()
