"""공 인식 지연 x 공 속도 x 보정 방식 별 킥 성공률을 잰다.

    python evaluate.py                      # 기본 실험 (약 2~3분, CPU 4코어)
    python evaluate.py --seeds 5 --quick    # 빠른 확인
    python evaluate.py --free               # 균형 보조 없이

결과: results/episodes.csv (에피소드별), results/summary.csv, results/goal_rate.png
"""
import argparse
import csv
import functools
import itertools
import pathlib
from multiprocessing import Pool
import numpy as np
from k1sim.kick import KickParams
from k1sim.episode import run_episode, EpisodeCfg, calibrate_t_hit, measure_ball_decel
from k1sim.perception import PerceptionCfg

OUT = pathlib.Path(__file__).resolve().parent / "results"


def one(job, kp, t_hit, assist, hz, noise, jitter, decel):
    lat, speed, mode, est_scale, seed = job
    pc = PerceptionCfg(hz=hz, latency=lat, jitter=jitter, noise=noise, mode=mode, decel=decel,
                       latency_est=None if mode == "naive" else lat * est_scale)
    r = run_episode(EpisodeCfg(ball_speed=speed, t_hit=t_hit, assist=assist), pc, kp, seed=seed)
    return dict(latency_ms=round(lat * 1000), speed=speed, mode=mode, est_scale=est_scale, seed=seed,
                touched=int(r["touched"]), goal=int(r["goal"]), upright=int(r["upright"]),
                contact_dy=r["contact_dy"], ball_speed_out=round(r["ball_speed_out"], 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--free", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    kp = KickParams.load()
    t_hit, _ = calibrate_t_hit(kp, assist=not a.free)
    decel = measure_ball_decel()
    print(f"t_hit = {t_hit:.3f} s, ball decel = {decel:.3f} m/s^2")
    lats = [0, 0.05, 0.1, 0.2] if a.quick else [0, 0.033, 0.067, 0.1, 0.133, 0.167, 0.2, 0.25, 0.3]
    speeds = [1.0] if a.quick else [0.5, 1.0, 1.5, 2.0]
    modes = [("naive", 1.0), ("comp", 1.0), ("comp", 0.5)]
    jobs = [(l, s, m, e, k) for l, s, (m, e), k in itertools.product(lats, speeds, modes, range(a.seeds))]
    fn = functools.partial(one, kp=kp, t_hit=t_hit, assist=not a.free, hz=a.hz, noise=a.noise, jitter=a.jitter, decel=decel)
    with Pool(a.workers) as pool:
        rows = pool.map(fn, jobs, chunksize=8)

    OUT.mkdir(exist_ok=True)
    tag = f"_{a.tag}" if a.tag else ""
    with open(OUT / f"episodes{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summ = []
    for (l, s, (m, e)) in itertools.product(lats, speeds, modes):
        g = [r for r in rows if r["latency_ms"] == round(l * 1000) and r["speed"] == s
             and r["mode"] == m and r["est_scale"] == e]
        dys = [abs(r["contact_dy"]) for r in g if r["contact_dy"] is not None]
        summ.append(dict(latency_ms=round(l * 1000), speed=s, mode=m if m == "naive" else f"comp_x{e}",
                         n=len(g), goal_rate=np.mean([r["goal"] for r in g]),
                         touch_rate=np.mean([r["touched"] for r in g]),
                         fall_rate=1 - np.mean([r["upright"] for r in g]),
                         mean_abs_contact_dy=np.mean(dys) if dys else float("nan")))
    with open(OUT / f"summary{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        for r in summ:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    print(f"{'lat':>5} {'speed':>5} " + " ".join(f"{m:>11}" for m in ["naive", "comp_x1.0", "comp_x0.5"]))
    for l, s in itertools.product(lats, speeds):
        vals = [next(r["goal_rate"] for r in summ if r["latency_ms"] == round(l * 1000)
                     and r["speed"] == s and r["mode"] == m) for m in ["naive", "comp_x1.0", "comp_x0.5"]]
        print(f"{round(l*1000):>5} {s:>5} " + " ".join(f"{v:>11.2f}" for v in vals))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(speeds), figsize=(3.6 * len(speeds), 3.4), sharey=True, squeeze=False)
    styles = {"naive": ("#d1495b", "지연 무시"), "comp_x1.0": ("#00798c", "지연 보정"),
              "comp_x0.5": ("#edae49", "보정(지연을 절반으로 앎)")}
    for ax, s in zip(axes[0], speeds):
        for m, (c, _lbl) in styles.items():
            ys = [next(r["goal_rate"] for r in summ if r["latency_ms"] == round(l * 1000)
                       and r["speed"] == s and r["mode"] == m) for l in lats]
            ax.plot([l * 1000 for l in lats], ys, "-o", color=c, ms=3, label=m)
        ax.set_title(f"ball {s} m/s")
        ax.set_xlabel("perception latency (ms)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("goal rate")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"goal_rate{tag}.png", dpi=150)
    print("saved", OUT / f"summary{tag}.csv", OUT / f"goal_rate{tag}.png")


if __name__ == "__main__":
    main()
