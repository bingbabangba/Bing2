"""지연·인식 주기·지형을 바꿔 가며 보행 성공률을 평가한다.

모든 조건에서 같은 시드 목록을 써서 조건끼리 짝지어 비교할 수 있게 했다.

예시
    # 학습한 정책을 지연 0/50/100/200 ms × 10/30/50 Hz 로 평가
    python evaluate.py --policy runs/ars/policy.npz \
        --latency-ms 0 50 100 200 --perception-hz 10 30 50 --episodes 20

    # 정책 없이(기본 자세 유지) 파이프라인만 확인
    python evaluate.py --policy zero --terrain flat stairs --latency-ms 0 100 --episodes 2 --max-steps 50
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from latlo import TERRAIN_TYPES, EnvConfig, G1TerrainEnv
from latlo.policy import LinearPolicy
from latlo.rollout import make_pool, rollout


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", required=True, help="policy.npz 경로, 또는 'zero'(행동 0 = 기본 자세 유지)")
    p.add_argument("--terrain", nargs="+", choices=TERRAIN_TYPES, default=None,
                   help="기본값: 정책을 학습한 지형 (zero 정책이면 stairs)")
    p.add_argument("--step-height", type=float, default=None, help="계단 높이 덮어쓰기 [m]")
    p.add_argument("--latency-ms", type=float, nargs="+", default=[0, 50, 100, 200])
    p.add_argument("--perception-hz", type=float, nargs="+", default=[50])
    p.add_argument("--jitter-ms", type=float, default=0.0)
    p.add_argument("--drop-prob", type=float, default=0.0)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="results/eval.csv")
    return p.parse_args()


def main() -> None:
    args = parse()

    if args.policy == "zero":
        base_cfg = EnvConfig()
        policy = None
        policy_name = "zero"
    else:
        policy, meta = LinearPolicy.load(args.policy)
        base_cfg = EnvConfig.from_dict(meta["env"])
        policy_name = str(args.policy)

    terrains = args.terrain or [base_cfg.terrain.kind]
    seeds = np.random.default_rng(args.seed).integers(1 << 30, size=args.episodes)
    rows = []

    for terrain in terrains:
        cfg = EnvConfig.from_dict(base_cfg.to_dict())
        cfg.terrain.kind = terrain
        if args.step_height is not None:
            cfg.terrain.step_height = args.step_height
        probe = G1TerrainEnv(cfg)
        obs_dim, act_dim = probe.observation_space.shape[0], probe.action_space.shape[0]
        probe.close()
        if policy is None:
            W, mean, std = np.zeros((act_dim, obs_dim)), np.zeros(obs_dim), np.ones(obs_dim)
        else:
            if policy.W.shape != (act_dim, obs_dim):
                raise ValueError(f"정책 크기 {policy.W.shape} 와 환경 {(act_dim, obs_dim)} 가 다릅니다.")
            W, mean, std = policy.W, policy.mean, policy.std

        with make_pool(cfg, args.workers) as pool:
            for lat_ms, hz in itertools.product(args.latency_ms, args.perception_hz):
                lat = {"latency_ms": lat_ms, "perception_hz": hz,
                       "jitter_ms": args.jitter_ms, "drop_prob": args.drop_prob}
                tasks = [(W, mean, std, lat, int(s), args.max_steps) for s in seeds]
                res = pool.map(rollout, tasks)
                row = {
                    "policy": policy_name,
                    "terrain": terrain,
                    "step_height": cfg.terrain.step_height if terrain == "stairs" else "",
                    "latency_ms": lat_ms,
                    "perception_hz": hz,
                    "jitter_ms": args.jitter_ms,
                    "drop_prob": args.drop_prob,
                    "episodes": len(res),
                    "success_rate": float(np.mean([r.success for r in res])),
                    "fall_rate": float(np.mean([r.fell for r in res])),
                    "mean_progress": float(np.mean([r.progress for r in res])),
                    "mean_return": float(np.mean([r.ret for r in res])),
                    "mean_steps": float(np.mean([r.steps for r in res])),
                    "mean_perception_age_ms": 1000 * float(np.mean([r.mean_age_s for r in res])),
                }
                rows.append(row)
                print(f"{terrain:9s} 지연 {lat_ms:6.1f} ms  {hz:5.1f} Hz | 성공 {row['success_rate']:.2f}  "
                      f"넘어짐 {row['fall_rate']:.2f}  진행 {row['mean_progress']:.2f}  "
                      f"평균 인식 나이 {row['mean_perception_age_ms']:6.1f} ms", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    out.with_suffix(".json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
