"""정지 공 킥 동작을 무작위 탐색으로 고른다.

목표: 여러 트리거 시각(서 있는 동안 몸이 흔들리는 상태가 다름)에서 모두
넘어지지 않고 골을 넣는 동작 중, 공 속도가 가장 빠른 것.
결과는 results/kick_params.json 에 저장되고 evaluate.py 가 읽는다.

    python tune_kick.py --samples 600 --workers 4
"""
import argparse
import dataclasses
import functools
from multiprocessing import Pool
import numpy as np
from k1sim.kick import KickParams
from k1sim.episode import run_episode, EpisodeCfg, calibrate_t_hit

TRIGGERS = [0.9, 1.2, 1.5, 1.8, 2.1]


def sample(rng):
    return KickParams(
        lean_roll=rng.uniform(-0.24, -0.15), swing_hip=rng.uniform(-1.3, -0.5),
        swing_knee=rng.uniform(0.0, 0.8), t_swing=rng.uniform(0.08, 0.22),
        t_return=rng.uniform(0.3, 1.0), support_pitch=rng.uniform(-0.1, 0.1),
        t_lean=rng.uniform(0.5, 0.9), t_lift=rng.uniform(0.2, 0.4),
        bal_pitch_p=rng.uniform(-1.5, 1.5), bal_pitch_d=rng.uniform(-0.15, 0.15),
        bal_roll_p=rng.uniform(-1.5, 1.5), bal_roll_d=rng.uniform(-0.15, 0.15))


def score(kp, assist=True):
    goals, speeds = 0, []
    for tt in TRIGGERS:
        r = run_episode(EpisodeCfg(t_ball_start=tt, t_max=tt + 2.5, assist=assist), None, kp, static_ball=True)
        goals += r["goal"]
        speeds.append(r["ball_speed_out"] if r["goal"] else 0.0)
    return kp, goals, float(np.min(speeds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=600)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--free", action="store_true", help="균형 보조 없이 (넘어지기 쉬움)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cands = [KickParams()] + [sample(rng) for _ in range(a.samples)]
    with Pool(a.workers) as pool:
        res = pool.map(functools.partial(score, assist=not a.free), cands, chunksize=4)
    res.sort(key=lambda x: (x[1], x[2]), reverse=True)
    for kp, g, v in res[:5]:
        print(f"goals {g}/{len(TRIGGERS)}  min speed {v:.2f}  {dataclasses.asdict(kp)}")
    best = res[0][0]
    best.save()
    th, _ = calibrate_t_hit(best, assist=not a.free)
    print("saved results/kick_params.json, t_hit =", th)


if __name__ == "__main__":
    main()
