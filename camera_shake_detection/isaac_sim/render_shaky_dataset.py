"""[데스크톱 GPU 전용 / 클라우드에서 미검증] Isaac Sim 으로 보행 흔들림 합성 데이터 만들기.

이 스크립트는 Isaac Sim 의 python.sh(Windows: python.bat)로 실행한다. 일반 파이썬에서는 동작하지 않는다.
작성 기준: Isaac Sim 5.x~6.x 의 `isaacsim.SimulationApp` + `omni.replicator.core` API.
버전에 따라 import 경로나 annotator 출력 형식이 다를 수 있으니, 첫 실행에서 오류가 나면
해당 버전 문서의 Replicator 예제와 비교해 고쳐야 한다.

하는 일
  1. 사용자가 준비한 USD 장면을 연다 (물체에 semantic class 라벨이 붙어 있어야 함).
  2. 머리 카메라를 기준 자세에 놓고, shake/gait_motion.py 의 HeadMotion 으로 매 샘플마다
     노출 시간 동안의 회전을 n_sub 개 서브프레임으로 렌더링한다.
  3. 서브프레임을 평균해 '렌더링된' 모션 블러 영상을 만들고, 노출 중간 시점의 2D tight bbox 를
     YOLO 라벨로 저장한다. 블러 없는 영상(sharp)도 함께 저장한다.
  4. 출력 폴더 구조는 run_experiment.py 의 --images / --labels 로 바로 넣을 수 있다.

예)
  ~/isaacsim/python.sh isaac_sim/render_shaky_dataset.py \
      --usd /path/to/scene.usd --out data/isaac_run1 \
      --classes person,chair,bottle --class-ids 0,56,39 --num 200 --exposure-ms 33 --severity 2
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True, help="semantic 라벨이 있는 USD 장면 경로")
ap.add_argument("--out", required=True)
ap.add_argument("--classes", required=True, help="쉼표 구분 클래스 이름. 순서가 YOLO class id")
ap.add_argument("--class-ids", default="",
                help="쉼표 구분 YOLO class id (classes 와 같은 순서). COCO 사전학습 모델로 평가하려면 "
                     "COCO id 를 넣는다 (예: person=0, bottle=39, chair=56). 비우면 0,1,2,...")
ap.add_argument("--num", type=int, default=100, help="샘플(이미지) 수")
ap.add_argument("--exposure-ms", type=float, default=33.0)
ap.add_argument("--severity", type=float, default=1.0)
ap.add_argument("--n-sub", type=int, default=16, help="노출 구간 서브프레임 수")
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--hfov-deg", type=float, default=90.0)
ap.add_argument("--cam-pos", default="0,0,1.5", help="머리 카메라 기준 위치 (m, 월드 좌표)")
ap.add_argument("--cam-rpy-deg", default="0,0,0", help="머리 카메라 기준 자세 (roll,pitch,yaw deg)")
ap.add_argument("--walk-speed", type=float, default=0.0,
                help="m/s. 0 이 아니면 카메라를 +x 방향으로 전진시킨다 (샘플마다 다른 시점 확보)")
ap.add_argument("--headless", action="store_true")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless, "width": args.width, "height": args.height})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

from shake import GaitParams, HeadMotion  # noqa: E402

out = Path(args.out)
for sub in ("sharp/images", "sharp/labels", "blur/images", "blur/labels"):
    (out / sub).mkdir(parents=True, exist_ok=True)
classes = [c.strip() for c in args.classes.split(",")]
class_ids = ([int(v) for v in args.class_ids.split(",")] if args.class_ids
             else list(range(len(classes))))
assert len(class_ids) == len(classes), "--class-ids 개수가 --classes 와 달라요"

omni.usd.get_context().open_stage(args.usd)
app.update()
stage = omni.usd.get_context().get_stage()

# 카메라 생성: 화각은 focal length / horizontal aperture 로 지정
cam_path = "/World/HeadCamera"
cam = UsdGeom.Camera.Define(stage, cam_path)
h_ap = 20.955
cam.GetHorizontalApertureAttr().Set(h_ap)
cam.GetVerticalApertureAttr().Set(h_ap * args.height / args.width)
cam.GetFocalLengthAttr().Set(h_ap / (2 * math.tan(math.radians(args.hfov_deg) / 2)))
xf = UsdGeom.XformCommonAPI(cam.GetPrim())

base_pos = np.array([float(v) for v in args.cam_pos.split(",")])
base_rpy = np.array([float(v) for v in args.cam_rpy_deg.split(",")])


def set_cam(pos, rpy_deg):
    # 주의: USD 카메라는 -Z 를 바라보고 +Y 가 위. 장면에 맞게 base_rpy 로 맞춘다.
    # roll/pitch/yaw 를 USD 의 X/Y/Z 회전에 어떻게 대응시킬지는 장면 축 설정에 따라 확인 필요 (가정).
    r, p, y = rpy_deg
    xf.SetTranslate(Gf.Vec3d(*pos))
    xf.SetRotate(Gf.Vec3f(float(p), float(r), float(y)), UsdGeom.XformCommonAPI.RotationOrderXYZ)


rp = rep.create.render_product(cam_path, (args.width, args.height))
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
bbox_annot = rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight")
rgb_annot.attach(rp)
bbox_annot.attach(rp)

motion = HeadMotion(GaitParams(severity=args.severity), seed=0)
rng = np.random.default_rng(0)
exp_s = args.exposure_ms / 1000.0


def render():
    rep.orchestrator.step(rt_subframes=4)  # 경로추적 잔상 줄이기용. 필요시 조정
    return np.asarray(rgb_annot.get_data())[..., :3].astype(np.float32)


def yolo_lines(bb_data):
    """bounding_box_2d_tight 출력 -> YOLO 라벨 줄 목록. 데이터 형식은 버전별로 확인 필요."""
    data = bb_data["data"]
    id2labels = bb_data["info"]["idToLabels"]
    lines = []
    for row in data:
        label = id2labels.get(str(row["semanticId"]), {})
        name = label.get("class") if isinstance(label, dict) else label
        if name not in classes:
            continue
        x0, y0, x1, y1 = row["x_min"], row["y_min"], row["x_max"], row["y_max"]
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        cx, cy = (x0 + x1) / 2 / args.width, (y0 + y1) / 2 / args.height
        lines.append(f"{class_ids[classes.index(name)]} {cx:.6f} {cy:.6f} "
                     f"{(x1 - x0) / args.width:.6f} {(y1 - y0) / args.height:.6f}")
    return lines


for i in range(args.num):
    t_mid = float(rng.uniform(1.0, 30.0))
    pos = base_pos + np.array([args.walk_speed * t_mid, 0.0, 0.0])
    mid_rpy = base_rpy + np.rad2deg(motion.angles(t_mid)[0])

    # 1) 노출 중간 자세: sharp 영상 + bbox
    set_cam(pos, mid_rpy)
    sharp = render()
    lines = yolo_lines(bbox_annot.get_data())
    stem = f"{i:06d}"
    Image.fromarray(sharp.astype(np.uint8)).save(out / "sharp/images" / f"{stem}.png")
    for d in ("sharp", "blur"):
        (out / d / "labels" / f"{stem}.txt").write_text("\n".join(lines))

    # 2) 노출 구간 서브프레임 평균 -> 렌더링 모션 블러
    rel = np.rad2deg(motion.exposure_samples(t_mid, exp_s, args.n_sub))
    acc = np.zeros_like(sharp)
    for d_rpy in rel:
        set_cam(pos, mid_rpy + d_rpy)
        acc += render()
    Image.fromarray(np.clip(acc / len(rel), 0, 255).astype(np.uint8)).save(
        out / "blur/images" / f"{stem}.png")
    print(f"[{i + 1}/{args.num}] boxes={len(lines)}", flush=True)

app.close()
