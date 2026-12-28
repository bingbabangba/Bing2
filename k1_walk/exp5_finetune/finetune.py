"""PPO fine-tuning of Booster's k1_walk.pt (Apache-2.0) on CPU.

Actor starts from the official weights and is softly anchored to them; the critic is new,
sees privileged state, and is warmed up first while the actor is frozen.
Usage: python finetune.py --minutes 30 --run main -> runs/<run>/{policy.pt,log.csv,model_last.pt}
policy.pt has the same structure as k1_walk.pt.
"""
from __future__ import annotations

import argparse, csv, os, time
import numpy as np
import torch
import torch.nn as nn

from ft_env import FTEnv, NAP, ROOT

OFFICIAL = os.path.join(ROOT, "ext/booster_deploy/tasks/locomotion/robots/k1/models/k1_walk.pt")
HERE = os.path.dirname(os.path.abspath(__file__))


def official_actor():
    sd = torch.jit.load(OFFICIAL, map_location="cpu").actor.state_dict()
    net = nn.Sequential(nn.Linear(690, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                        nn.Linear(128, 20))
    net.load_state_dict(sd)
    return net


def export(actor, path):
    m = torch.jit.load(OFFICIAL, map_location="cpu")
    with torch.no_grad():
        for k, p in m.actor.state_dict().items():
            p.copy_(actor.state_dict()[k])
    m.save(path)


def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    run = os.path.join(HERE, "runs", a.run)
    os.makedirs(run, exist_ok=True)
    env = FTEnv(a.envs, a.threads, a.seed)
    T, N = a.horizon, env.N
    actor, ref = official_actor(), official_actor().requires_grad_(False)
    np_ = env.privileged().shape[1]
    critic = nn.Sequential(nn.Linear(np_, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(),
                           nn.Linear(128, 1))
    log_std = nn.Parameter(torch.full((NAP,), float(np.log(a.std))))
    mean, var, cnt = torch.zeros(np_), torch.ones(np_), 1e-4
    if a.resume:
        c = torch.load(a.resume, weights_only=True)
        actor.load_state_dict(c["actor"]); critic.load_state_dict(c["critic"])
        log_std.data, mean, var, cnt = c["log_std"], c["mean"], c["var"], c["cnt"]
    oa = torch.optim.Adam([*actor.parameters(), log_std], lr=a.lr)
    oc = torch.optim.Adam(critic.parameters(), lr=1e-3)
    lr, gamma, lam, ret_sc = a.lr, .99, .95, 20.
    norm = lambda x: ((x - mean) / (var + 1e-5).sqrt()).clamp(-5, 5)
    obs, prv = torch.from_numpy(env.observe()), torch.from_numpy(env.privileged())
    lens, falls, log, t0, it = [], [], None, time.time(), 0
    f = open(os.path.join(run, "log.csv"), "w", newline="")
    while time.time() - t0 < a.minutes * 60:
        it += 1
        B = [[] for _ in range(7)]
        acc, nfall = {}, 0
        with torch.no_grad():
            std = log_std.exp()
            for _ in range(T):
                bm, bv = prv.mean(0), prv.var(0, unbiased=False)
                d_, tot = bm - mean, cnt + N
                mean, var, cnt = mean + d_ * N / tot, (var * cnt + bv * N + d_ ** 2 * cnt * N / tot) / tot, tot
                mu = actor(obs)
                act = mu + std * torch.randn_like(mu)
                val = critic(norm(prv)).squeeze(-1) * ret_sc
                o2, r, d, info = env.step(act.numpy())
                r = torch.from_numpy(r) + gamma * val * torch.from_numpy(info["timeout"]).float()
                for b, x in zip(B, (obs, prv, act, mu, val, r, torch.from_numpy(d.astype(np.float32)))):
                    b.append(x)
                lens += list(info["ep_len"])
                nfall += int((d & ~info["timeout"]).sum())
                for k, v in info["terms"].items():
                    acc[k] = acc.get(k, 0) + v / T
                obs, prv = torch.from_numpy(o2), torch.from_numpy(env.privileged())
            O, P, A, MU, VAL, R, D = map(torch.stack, B)
            nxt, gae, adv = critic(norm(prv)).squeeze(-1) * ret_sc, torch.zeros(N), torch.zeros(T, N)
            for t in reversed(range(T)):
                nd = 1 - D[t]
                gae = R[t] + gamma * nxt * nd - VAL[t] + gamma * lam * nd * gae
                adv[t], nxt = gae, VAL[t]
            RET = (adv + VAL).reshape(-1) / ret_sc
            O, P, A, MU, ADV = O.reshape(-1, 690), norm(P.reshape(-1, np_)), A.reshape(-1, NAP), MU.reshape(-1, NAP), adv.reshape(-1)
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
            LP = torch.distributions.Normal(MU, std).log_prob(A).sum(-1)
            REF = ref(O)
        M, kls = O.shape[0], []
        warm = it <= a.warmup and not a.resume
        for ep in range(a.epochs):
            for idx in torch.randperm(M).chunk(a.minibatches):
                vl = ((critic(P[idx]).squeeze(-1) - RET[idx]) ** 2).mean()
                oc.zero_grad(); vl.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 1.); oc.step()
                if warm:
                    continue
                mu, s = actor(O[idx]), log_std.exp()
                ratio = (torch.distributions.Normal(mu, s).log_prob(A[idx]).sum(-1) - LP[idx]).exp()
                pl = -torch.min(ratio * ADV[idx], ratio.clamp(.8, 1.2) * ADV[idx]).mean()
                loss = pl + a.anchor * ((mu - REF[idx]) ** 2).mean() - a.ent * torch.log(s).sum()
                oa.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 1.); oa.step()
                with torch.no_grad():
                    log_std.clamp_(np.log(.05), np.log(.4))
                    kl = (torch.log(s / std) + (std ** 2 + (MU[idx] - mu) ** 2) / (2 * s ** 2) - .5).sum(-1).mean().item()
                kls.append(kl)
                lr = max(2e-5, lr / 1.5) if kl > .02 else min(1e-3, lr * 1.5) if kl < .005 else lr
                oa.param_groups[0]["lr"] = lr
        lens = lens[-1000:]
        falls = (falls + [nfall])[-20:]
        with torch.no_grad():
            dev = (actor(O[:2048]) - REF[:2048]).pow(2).mean().sqrt().item()
        row = dict(it=it, steps=it * T * N, wall=round(time.time() - t0, 1), falls_per_min=round(np.mean(falls) / (T * N * .02 / 60), 3),
                   ep_len=round(float(np.mean(lens or [0])), 1), rew=round(sum(acc.values()), 3), vl=round(vl.item(), 4),
                   kl=round(float(np.mean(kls or [0])), 4), lr=f"{lr:.1e}", std=round(log_std.exp().mean().item(), 3), dev=round(dev, 3),
                   **{k: round(v, 4) for k, v in acc.items()})
        if log is None:
            log = csv.DictWriter(f, list(row)); log.writeheader()
        log.writerow(row); f.flush()
        if it % 10 == 0:
            print(row, flush=True)
        if it % 25 == 0 or time.time() - t0 >= a.minutes * 60:
            export(actor, os.path.join(run, "policy.pt"))
            torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), log_std=log_std.data, mean=mean, var=var, cnt=cnt),
                       os.path.join(run, "model_last.pt"))
    print("done", it * T * N, "steps")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k, v in dict(minutes=30., envs=1024, threads=4, horizon=24, epochs=3, minibatches=4, lr=1e-4, std=.15, anchor=.1,
                     ent=0., warmup=15, seed=0, run="main", resume="").items():
        p.add_argument(f"--{k}", type=type(v), default=v)
    main(p.parse_args())
