"""보행 흔들림(모션 블러) 강도별 객체 탐지 성능 측정 실험.

예)
  python run_experiment.py                       # COCO128 전체 128장, 기본 레벨
  python run_experiment.py --limit 32            # 빠른 동작 확인
  python run_experiment.py --images DIR --labels DIR   # 다른 YOLO 형식 데이터 (예: Isaac Sim 출력)

출력: runs/<name>/results.csv, results.md, map_vs_blur.png, samples.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from shake import GaitParams, HeadMotion, apply_motion_blur  # noqa: E402

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def ensure_coco128(data_dir: Path) -> tuple[Path, Path]:
    root = data_dir / "coco128"
    img_dir, lbl_dir = root / "images" / "train2017", root / "labels" / "train2017"
    if not img_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        zpath = data_dir / "coco128.zip"
        print(f"[data] COCO128 다운로드: {COCO128_URL}")
        urllib.request.urlretrieve(COCO128_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(data_dir)
        zpath.unlink()
    return img_dir, lbl_dir


def make_level_dataset(level: dict, images: list[Path], lbl_dir: Path, out: Path,
                       t_mids: np.ndarray, gait_kw: dict, hfov: float, seed: int) -> float:
    """레벨 하나의 블러 영상 + 라벨 복사. 평균 블러 길이(px) 반환."""
    img_out, lbl_out = out / "images" / "val", out / "labels" / "val"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    motion = HeadMotion(GaitParams(**gait_kw, severity=level.get("severity", 1.0)), seed=seed)
    lengths = []
    for p, t_mid in zip(images, t_mids):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        blurred, length = apply_motion_blur(img, motion, float(t_mid),
                                            level["exposure_ms"] / 1000.0, hfov_deg=hfov)
        lengths.append(length)
        cv2.imwrite(str(img_out / (p.stem + ".jpg")), blurred, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lbl = lbl_dir / (p.stem + ".txt")
        if lbl.exists():
            shutil.copy(lbl, lbl_out / lbl.name)
        else:
            (lbl_out / lbl.name).write_text("")  # 배경 이미지
    return float(np.mean(lengths))


def evaluate(model, level_dir: Path, names: dict, imgsz: int, run_dir: Path) -> dict:
    data_yaml = level_dir / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({"path": str(level_dir), "train": "images/val",
                                         "val": "images/val", "names": names}, allow_unicode=True))
    m = model.val(data=str(data_yaml), imgsz=imgsz, batch=8, device="cpu", plots=False,
                  verbose=False, workers=0, project=str(run_dir / "val"), name=level_dir.name,
                  exist_ok=True)
    return {"precision": float(m.box.mp), "recall": float(m.box.mr),
            "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}


def save_samples(run_dir: Path, levels: list[dict], stem: str, out: Path) -> None:
    tiles = []
    for lv in levels:
        im = cv2.imread(str(run_dir / "levels" / lv["name"] / "images" / "val" / f"{stem}.jpg"))
        if im is None:
            return
        h, w = im.shape[:2]
        im = cv2.resize(im, (320, int(320 * h / w)))
        cv2.putText(im, lv["name"], (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(im, lv["name"], (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(im)
    hmin = min(t.shape[0] for t in tiles)
    tiles = [t[:hmin] for t in tiles]
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def plot(rows: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [r["blur_px"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    series = [("mAP50", "mAP@0.5", "#257de0"), ("mAP50_95", "mAP@0.5:0.95", "#f47230")]
    for key, label, color in series:
        y = [r[key] for r in rows]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=label)
        ax.annotate(label, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#191919")
    last_x = -1e9
    for r in rows:  # 겹치지 않게 일부 레벨만 라벨
        if r["blur_px"] - last_x < 3:
            continue
        last_x = r["blur_px"]
        ax.annotate(r["level"], (r["blur_px"], r["mAP50"]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=7, color="#666666")
    ax.set_xlabel("평균 블러 길이 (px)" if _has_korean_font() else "mean blur length (px)",
                  color="#191919")
    ax.set_ylabel("mAP", color="#191919")
    ax.set_ylim(0, 1)
    ax.grid(True, color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, loc="lower left")
    ax.set_xlim(left=min(x) - 1, right=max(x) * 1.18 + 1)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(HERE))
    except ValueError:
        return str(p)


def _has_korean_font() -> bool:
    from matplotlib import font_manager
    return any("Nanum" in f.name or "Noto Sans CJK" in f.name for f in font_manager.fontManager.ttflist)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "configs" / "default.yaml"))
    ap.add_argument("--images", help="YOLO 형식 이미지 폴더 (기본: COCO128 자동 다운로드)")
    ap.add_argument("--labels", help="YOLO 형식 라벨 폴더")
    ap.add_argument("--names", help="클래스 이름 YAML/JSON (기본: 모델의 클래스 이름)")
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 N장만 사용 (0 = 전체)")
    ap.add_argument("--model", help="config 의 model 덮어쓰기")
    ap.add_argument("--name", default="default", help="runs/<name> 출력 폴더 이름")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = int(cfg.get("seed", 0))
    gait_kw = cfg.get("gait", {}) or {}
    levels = cfg["levels"]

    if args.images:
        img_dir, lbl_dir = Path(args.images), Path(args.labels)
    else:
        img_dir, lbl_dir = ensure_coco128(HERE / "data")
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    if args.limit:
        images = images[: args.limit]

    run_dir = HERE / "runs" / args.name
    if (run_dir / "levels").exists():
        shutil.rmtree(run_dir / "levels")
    run_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    model = YOLO(args.model or cfg.get("model", "yolo11n.pt"))
    if args.names:
        names = yaml.safe_load(Path(args.names).read_text())
    else:
        names = dict(model.names)

    # 이미지마다 보행 주기 안의 임의 시각 하나 (모든 레벨에서 동일)
    rng = np.random.default_rng(seed)
    stride_T = 2.0 / gait_kw.get("step_freq_hz", GaitParams().step_freq_hz)
    t_mids = rng.uniform(1.0, 1.0 + 4 * stride_T, size=len(images))

    rows = []
    for lv in levels:
        t0 = time.time()
        level_dir = run_dir / "levels" / lv["name"]
        blur_px = make_level_dataset(lv, images, lbl_dir, level_dir, t_mids, gait_kw,
                                     float(cfg.get("hfov_deg", 90.0)), seed)
        metrics = evaluate(model, level_dir, names, int(cfg.get("imgsz", 640)), run_dir)
        row = {"level": lv["name"], "exposure_ms": lv["exposure_ms"],
               "severity": lv.get("severity", 1.0), "blur_px": round(blur_px, 2),
               **{k: round(v, 4) for k, v in metrics.items()}}
        rows.append(row)
        print(f"[{lv['name']}] blur={blur_px:.1f}px  mAP50={metrics['mAP50']:.3f}  "
              f"mAP50-95={metrics['mAP50_95']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    base = rows[0]
    for r in rows:
        r["mAP50_95_rel"] = round(r["mAP50_95"] / base["mAP50_95"], 3) if base["mAP50_95"] else None

    with open(run_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    hdr = ("| 레벨 | 노출(ms) | 흔들림 배율 | 평균 블러(px) | Precision | Recall | mAP50 | mAP50-95 | 기준 대비 |\n"
           "|---|---|---|---|---|---|---|---|---|\n")
    body = "".join(
        f"| {r['level']} | {r['exposure_ms']} | {r['severity']} | {r['blur_px']} | {r['precision']:.3f} | "
        f"{r['recall']:.3f} | {r['mAP50']:.3f} | {r['mAP50_95']:.3f} | {r['mAP50_95_rel']:.0%} |\n"
        for r in rows)
    meta = {"images": len(images), "source": _rel(img_dir), "model": args.model or cfg.get("model"),
            "gait": asdict(GaitParams(**gait_kw)), "hfov_deg": cfg.get("hfov_deg", 90.0), "seed": seed}
    (run_dir / "results.md").write_text(hdr + body + "\n```json\n" + json.dumps(meta, indent=2) + "\n```\n")
    plot(rows, run_dir / "map_vs_blur.png")
    save_samples(run_dir, levels, images[0].stem, run_dir / "samples.jpg")
    print("\n" + hdr + body)
    print(f"결과: {run_dir}")


if __name__ == "__main__":
    main()
