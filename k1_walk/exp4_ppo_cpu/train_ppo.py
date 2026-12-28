"""Exp4: PPO from scratch for K1 walking on CPU only (rsl_rl-style PPO).

Usage: python train_ppo.py --minutes 120 --envs 1024 --run myrun
Fine-tune a released policy (model_*.pt checkpoints are not in git) with 0-60 ms latency:
  python train_ppo.py --warm runs/main/policy.pt --max-delay 60 --ramp 100 --run delay60
Outputs: runs/<run>/{model_XXXX.pt, policy.pt (TorchScript), log.csv}
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn

from k1_vec_env import K1VecEnv, NA



class RunningNorm(nn.Module):
    def __init__(self, dim, eps=1e-5, clip=5.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip, self.eps = clip, eps
        self.frozen = False

    def update(self, x):
        if self.frozen:
            return
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + self.eps), -self.clip, self.clip)


def mlp(i, o, h=(256, 128, 128)):
    layers, d = [], i
    for k in h:
        layers += [nn.Linear(d, k), nn.ELU()]
        d = k
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, init_std=0.8):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, act_dim)
        self.critic = mlp(obs_dim, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))

    def dist(self, obs_n):
        mu = self.actor(obs_n)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))


def load_exported(ac, path, std):
    """Actor and observation scaling from an exported policy.pt. The critic is not in that
    file, so it starts untrained: use --critic-warmup."""
    pol = torch.jit.load(path)
    ac.actor.load_state_dict({k[len("actor."):]: v for k, v in pol.state_dict().items() if k.startswith("actor.")})
    # tracing froze (mean, std) into the graph as constants c0, c1: (obs - c0) / c1
    const = pol.code_with_constants[1].const_mapping
    with torch.no_grad():
        ac.norm.mean.copy_(const["c0"])
        ac.norm.var.copy_(const["c1"] ** 2 - ac.norm.eps)
        ac.norm.count.fill_(1e7)
        ac.log_std.fill_(float(np.log(std)))
        x = ac.norm.mean + torch.randn(64, ac.norm.mean.numel()) * ac.norm.var.sqrt()
        assert torch.allclose(DeployPolicy(ac)(x), pol(x), atol=1e-4), "exported policy not reproduced"


def load_checkpoint(ac, path):
    """Load model_*.pt. If this policy also sees older actions, the new inputs start with zero
    weight, so the behaviour is unchanged at first."""
    sd = torch.load(path, weights_only=True)["ac"]
    extra = ac.norm.mean.numel() - sd["norm.mean"].numel()
    if extra:
        rep = extra // NA
        for k in ("norm.mean", "norm.var"):   # last-action slots are 33:45
            sd[k] = torch.cat([sd[k], sd[k][33:33 + NA].repeat(rep)])
        for k in ("actor.0.weight", "critic.0.weight"):
            sd[k] = torch.cat([sd[k], torch.zeros(sd[k].shape[0], extra)], 1)
    ac.load_state_dict(sd)


class DeployPolicy(nn.Module):
    """obs -> action, with normalization baked in (for TorchScript export)."""

    def __init__(self, ac: ActorCritic):
        super().__init__()
        self.mean = ac.norm.mean.clone()
        self.std = torch.sqrt(ac.norm.var + ac.norm.eps).clone()
        self.actor = ac.actor

    def forward(self, obs):
        return self.actor(torch.clamp((obs - self.mean) / self.std, -5.0, 5.0))


def train(args):
    run_dir = os.path.join(os.path.dirname(__file__), "runs", args.run)
    os.makedirs(run_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    env = K1VecEnv(num_envs=args.envs, nthread=args.threads, seed=args.seed, max_delay_ms=args.max_delay,
                   act_hist=args.act_hist)
    lag0 = min(4, env.max_lag)  # the ramp starts at 20 ms, what the first policy was trained on
    ac = ActorCritic(env.obs_dim, NA)
    if args.resume:
        load_checkpoint(ac, args.resume)
        with torch.no_grad():
            ac.log_std.clamp_(max=float(np.log(args.resume_std)))
    if args.warm:
        load_exported(ac, args.warm, args.resume_std)
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)
    T, N = args.horizon, env.N
    gamma, lam, clip = 0.99, 0.95, 0.2
    obs = torch.from_numpy(env.observe())
    ep_ret = np.zeros(N)
    ep_returns, ep_lens = [], []
    logf = open(os.path.join(run_dir, "log.csv"), "w", newline="")
    logger = None
    t_start = time.time()
    it = 0
    lr = args.lr
    total_steps = 0
    best = -1e9
    while time.time() - t_start < args.minutes * 60:
        it += 1
        if args.ramp:
            env.lag_cap = round(lag0 + (env.max_lag - lag0) * min(1.0, max(0, it - args.critic_warmup) / args.ramp))
        b_obs = torch.zeros(T, N, env.obs_dim)
        b_act = torch.zeros(T, N, NA)
        b_logp = torch.zeros(T, N)
        b_mu = torch.zeros(T, N, NA)
        b_val = torch.zeros(T + 1, N)
        b_rew = torch.zeros(T, N)
        b_done = torch.zeros(T, N)
        terms_acc = {}
        t0 = time.time()
        torch.set_num_threads(max(1, args.torch_threads // 2))  # the simulation threads need the cores here
        with torch.no_grad():
            for t in range(T):
                ac.norm.update(obs)
                on = ac.norm(obs)
                dist = ac.dist(on)
                a = dist.sample()
                b_obs[t], b_act[t] = obs, a
                b_logp[t] = dist.log_prob(a).sum(-1)
                b_mu[t] = dist.mean
                b_val[t] = ac.critic(on).squeeze(-1)
                o2, r, d, info = env.step(a.numpy().astype(np.float64))
                r_t = torch.from_numpy(r)
                # bootstrap on timeouts
                if info["timeout"].any():
                    to = torch.from_numpy(info["timeout"])
                    r_t = r_t + gamma * b_val[t] * to.float()
                b_rew[t] = r_t
                b_done[t] = torch.from_numpy(d.astype(np.float32))
                ep_ret += r
                for i in info["done_idx"]:
                    ep_returns.append(ep_ret[i])
                ep_lens += list(info["ep_len"])
                ep_ret[info["done_idx"]] = 0
                for k, v in info["terms"].items():
                    terms_acc[k] = terms_acc.get(k, 0) + v / T
                obs = torch.from_numpy(o2)
            b_val[T] = ac.critic(ac.norm(obs)).squeeze(-1)
            adv = torch.zeros(T, N)
            gae = torch.zeros(N)
            for t in reversed(range(T)):
                nd = 1.0 - b_done[t]
                delta = b_rew[t] + gamma * b_val[t + 1] * nd - b_val[t]
                gae = delta + gamma * lam * nd * gae
                adv[t] = gae
            ret = adv + b_val[:T]
        t_collect = time.time() - t0
        # ---- update
        torch.set_num_threads(args.torch_threads)
        fo = b_obs.reshape(-1, env.obs_dim)
        fa = b_act.reshape(-1, NA)
        flp = b_logp.reshape(-1)
        fmu = b_mu.reshape(-1, NA)
        old_std = ac.log_std.detach().exp().clone()
        fadv = adv.reshape(-1)
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)
        fret = ret.reshape(-1)
        fval = b_val[:T].reshape(-1)
        M = fo.shape[0]
        mb = M // args.minibatches
        with torch.no_grad():
            fon = ac.norm(fo)
        kl_mean = 0
        for ep in range(args.epochs):
            perm = torch.randperm(M)
            for j in range(args.minibatches):
                idx = perm[j * mb:(j + 1) * mb]
                dist = ac.dist(fon[idx])
                logp = dist.log_prob(fa[idx]).sum(-1)
                ratio = torch.exp(logp - flp[idx])
                s1 = ratio * fadv[idx]
                s2 = torch.clamp(ratio, 1 - clip, 1 + clip) * fadv[idx]
                pl = -torch.min(s1, s2).mean()
                v = ac.critic(fon[idx]).squeeze(-1)
                vc = fval[idx] + torch.clamp(v - fval[idx], -clip, clip)
                vl = torch.max((v - fret[idx]) ** 2, (vc - fret[idx]) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = vl if it <= args.critic_warmup else pl + 1.0 * vl - args.ent * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    # analytic Gaussian KL(old || new), as in rsl_rl
                    std = dist.stddev
                    kl = (torch.log(std / old_std) + (old_std ** 2 + (fmu[idx] - dist.mean) ** 2)
                          / (2 * std ** 2) - 0.5).sum(-1).mean().item()
                    kl_mean += kl / (args.epochs * args.minibatches)
                    # adaptive LR (rsl_rl style)
                    if it <= args.critic_warmup:
                        pass
                    elif kl > 0.02:
                        lr = max(1e-4, lr / 1.5)
                    elif kl < 0.005:
                        lr = min(2e-3, lr * 1.5)
                    for g in opt.param_groups:
                        g["lr"] = lr
        with torch.no_grad():
            ac.log_std.clamp_(np.log(0.05), np.log(1.5))
        total_steps += T * N
        mean_ret = float(np.mean(ep_returns[-200:])) if ep_returns else 0.0
        mean_len = float(np.mean(ep_lens[-200:])) if ep_lens else 0.0
        row = dict(it=it, steps=total_steps, wall=round(time.time() - t_start, 1),
                   fps=int(T * N / (time.time() - t0)), collect_s=round(t_collect, 2),
                   ret=round(mean_ret, 3), ep_len=round(mean_len, 1), lr=f"{lr:.2e}", kl=round(kl_mean, 4),
                   std=round(ac.log_std.exp().mean().item(), 3), delay_cap_ms=env.lag_cap * 5,
                   **{k: round(v, 4) for k, v in terms_acc.items()})
        if logger is None:
            logger = csv.DictWriter(logf, fieldnames=list(row.keys()))
            logger.writeheader()
        logger.writerow(row)
        logf.flush()
        if it % 10 == 0:
            print(row, flush=True)
        # "best" only counts once the full delay range is in use
        if it % 100 == 0 or (mean_len > 0 and mean_ret > best and it % 20 == 0 and env.lag_cap == env.max_lag):
            torch.save(dict(ac=ac.state_dict(), it=it, steps=total_steps), os.path.join(run_dir, "model_last.pt"))
            if mean_ret > best and env.lag_cap == env.max_lag:
                best = mean_ret
                torch.save(dict(ac=ac.state_dict(), it=it, steps=total_steps), os.path.join(run_dir, "model_best.pt"))
            export(ac, run_dir)
        ep_returns = ep_returns[-1000:]
        ep_lens = ep_lens[-1000:]
    torch.save(dict(ac=ac.state_dict(), it=it, steps=total_steps), os.path.join(run_dir, "model_last.pt"))
    export(ac, run_dir)
    print("done", total_steps, "steps")


def export(ac, run_dir):
    pol = DeployPolicy(ac)
    pol.eval()
    sm = torch.jit.trace(pol, torch.zeros(1, ac.norm.mean.numel()))
    sm.save(os.path.join(run_dir, "policy.pt"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ent", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="checkpoint (model_*.pt) to continue from")
    ap.add_argument("--resume-std", type=float, default=0.4)
    ap.add_argument("--warm", default=None, help="exported policy.pt to start the actor from")
    ap.add_argument("--critic-warmup", type=int, default=0, help="iterations that train only the critic")
    ap.add_argument("--max-delay", type=float, default=60, help="action latency range 0..X ms")
    ap.add_argument("--act-hist", type=int, default=0, help="number of older actions in the observation")
    ap.add_argument("--ramp", type=int, default=0, help="iterations to ramp the latency range from 20 ms to X")
    ap.add_argument("--run", default="k1_ppo")
    train(ap.parse_args())
