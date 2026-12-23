"""ARS(Augmented Random Search)로 선형 보행 정책을 CPU에서 학습한다.

목적은 "지연 조건을 바꿔 학습·평가하는 파이프라인"이 돌아가는지 확인하는 것이다.
휴머노이드 계단 보행 같은 본 실험은 데스크톱 GPU의 Isaac Lab(PPO)에서 한다
(isaaclab/README.md 참고). 여기서 나온 정책은 기준선·디버깅용이다.

예시
    # 동작 확인 (1분 이내)
    python train.py --iters 2 --directions 4 --max-steps 50 --out runs/smoke

    # 지연 무작위화 학습: 매 롤아웃마다 0~100 ms, 10/30/50 Hz 중 하나
    python train.py --terrain stairs --train-latency-ms 0 100 --train-hz 10 30 50 --iters 200
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from latlo import TERRAIN_TYPES, EnvConfig, G1TerrainEnv, TerrainConfig
from latlo.policy import LinearPolicy, RunningStat
from latlo.rollout import make_pool, rollout


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--terrain", choices=TERRAIN_TYPES, default="stairs")
    p.add_argument("--step-height", type=float, default=0.10)
    p.add_argument("--train-latency-ms", type=float, nargs=2, default=[0.0, 0.0], metavar=("MIN", "MAX"),
                   help="학습 중 지연을 이 범위에서 균등 샘플")
    p.add_argument("--train-hz", type=float, nargs="+", default=[50.0], help="학습 중 인식 주기 후보")
    p.add_argument("--jitter-ms", type=float, default=0.0)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--directions", type=int, default=16, help="ARS 탐색 방향 수 N")
    p.add_argument("--top", type=int, default=None, help="상위 b개 방향만 사용 (기본 N/2)")
    p.add_argument("--step-size", type=float, default=0.02)
    p.add_argument("--noise", type=float, default=0.03)
    p.add_argument("--max-steps", type=int, default=500, help="롤아웃 최대 정책 스텝 (50 Hz면 10초)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--out", default="runs/ars")
    return p.parse_args()


def main() -> None:
    args = parse()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env_cfg = EnvConfig(terrain=TerrainConfig(kind=args.terrain, step_height=args.step_height, seed=args.seed))
    probe = G1TerrainEnv(env_cfg)
    obs_dim, act_dim = probe.observation_space.shape[0], probe.action_space.shape[0]
    probe.close()

    policy = LinearPolicy(obs_dim, act_dim)
    stat = RunningStat(obs_dim)
    top = args.top or max(1, args.directions // 2)
    meta = {
        "algo": "ARS-V2t",
        "env": env_cfg.to_dict(),
        "train_latency_ms": args.train_latency_ms,
        "train_hz": args.train_hz,
        "jitter_ms": args.jitter_ms,
        "args": vars(args),
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    def sample_latency() -> dict:
        return {
            "latency_ms": float(rng.uniform(*args.train_latency_ms)),
            "perception_hz": float(rng.choice(args.train_hz)),
            "jitter_ms": args.jitter_ms,
        }

    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["iter", "mean_return", "best_return", "mean_steps", "success_rate", "elapsed_s"])

    t0 = time.time()
    with make_pool(env_cfg, args.workers) as pool:
        for it in range(1, args.iters + 1):
            deltas = rng.standard_normal((args.directions, act_dim, obs_dim))
            tasks = []
            for d in deltas:
                lat = sample_latency()  # +/- 쌍은 같은 조건·같은 시드로 비교
                seed = int(rng.integers(1 << 30))
                for sign in (1.0, -1.0):
                    tasks.append((policy.W + sign * args.noise * d, policy.mean, policy.std, lat, seed, args.max_steps))
            results = pool.map(rollout, tasks)

            r = np.array([res.ret for res in results]).reshape(args.directions, 2)
            order = np.argsort(-r.max(axis=1))[:top]
            sigma = r[order].std() + 1e-8
            step = sum((r[k, 0] - r[k, 1]) * deltas[k] for k in order)
            policy.W = policy.W + args.step_size / (top * sigma) * step

            for res in results:
                stat.push_batch(res.obs_n, res.obs_mean, res.obs_m2)
            policy.mean, policy.std = stat.mean.copy(), stat.std.copy()

            steps = np.mean([res.steps for res in results])
            succ = np.mean([res.success for res in results])
            elapsed = time.time() - t0
            log.writerow([it, r.mean(), r.max(), steps, succ, round(elapsed, 1)])
            log_f.flush()
            print(f"[{it:4d}/{args.iters}] 평균 보상 {r.mean():8.2f}  최고 {r.max():8.2f}  "
                  f"평균 길이 {steps:6.1f}  성공률 {succ:.2f}  {elapsed:6.1f}s", flush=True)

            if it % args.save_every == 0 or it == args.iters:
                policy.save(out / "policy.npz", meta | {"iter": it})
    log_f.close()
    print(f"저장: {out / 'policy.npz'}")


if __name__ == "__main__":
    main()
