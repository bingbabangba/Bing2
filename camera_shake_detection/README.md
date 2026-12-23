# 보행 흔들림에 따른 탐지 성능 저하 실험 (v0.1)

휴머노이드가 걸을 때 머리 카메라가 흔들리면서 생기는 **모션 블러**가 YOLO 같은 객체 탐지 모델의
성능(mAP)을 얼마나 떨어뜨리는지 측정한다.

```
보행 머리 회전 궤적 생성  →  노출 시간 동안의 회전으로 블러 합성  →  YOLO 평가  →  블러 강도별 mAP
 (shake/gait_motion.py)        (shake/blur.py)                     (run_experiment.py)
```

## 1. 첫 결과 (CPU, COCO128, YOLO11n)

`python run_experiment.py --name coco128` 실행 결과 (클라우드 CPU에서 약 1분 20초):

| 레벨 | 노출(ms) | 흔들림 배율 | 평균 블러(px) | mAP50 | mAP50-95 | 기준 대비 (mAP50-95) |
|---|---|---|---|---|---|---|
| sharp | 0 | 1.0 | 0.0 | 0.671 | 0.503 | 100% |
| exp4ms | 4 | 1.0 | 0.5 | 0.676 | 0.507 | 101% |
| exp10ms | 10 | 1.0 | 1.3 | 0.673 | 0.511 | 102% |
| exp20ms | 20 | 1.0 | 2.5 | 0.665 | 0.499 | 99% |
| exp33ms | 33 | 1.0 | 4.2 | 0.613 | 0.456 | 90% |
| exp33ms_x2 | 33 | 2.0 | 8.4 | 0.503 | 0.369 | 73% |
| exp33ms_x3 | 33 | 3.0 | 12.6 | 0.412 | 0.297 | 59% |
| exp33ms_x5 | 33 | 5.0 | 20.9 | 0.280 | 0.203 | 40% |

![mAP vs blur](results/coco128/map_vs_blur.png)
![samples](results/coco128/samples.jpg)

읽는 법: 블러가 약 3 px 이하면 차이가 거의 없고(±2%는 128장 규모의 잡음 수준),
4 px 부터 떨어지기 시작해 8 px 에서 약 27%, 21 px 에서 약 60% 감소한다.
전체 표(Precision/Recall 포함)는 [results/coco128/results.md](results/coco128/results.md).

> ⚠️ 이 수치는 **파이프라인 동작 확인용**이다. COCO128 은 COCO train2017 의 일부라서 YOLO11n 이
> 학습 때 본 이미지다. 절대 mAP 는 과대평가되어 있고, 상대적 감소 경향만 참고할 것.
> 논문용 수치는 COCO val2017 이나 Isaac Sim 합성 데이터(아래 4절)로 다시 측정해야 한다.

## 2. 설치와 실행 (CPU 가능)

```bash
cd camera_shake_detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q tests                 # 블러 모듈 단위 테스트 (1초 이내)
python run_experiment.py --limit 16 --name quick   # 빠른 동작 확인 (16장)
python run_experiment.py --name coco128            # COCO128 전체 (128장)
```

- 첫 실행 때 COCO128(약 7 MB)과 `yolo11n.pt`(약 5.6 MB)를 자동으로 내려받는다.
- 결과는 `runs/<name>/` 에 생긴다: `results.csv`, `results.md`, `map_vs_blur.png`, `samples.jpg`,
  그리고 레벨별 블러 영상(`levels/<레벨>/images/val`).
- 다른 모델: `--model yolo11s.pt`, 다른 레벨 구성: `--config configs/내설정.yaml`.
- 다른 데이터(YOLO 형식): `--images 이미지폴더 --labels 라벨폴더 [--names names.yaml]`.

### 레벨 정의 (`configs/default.yaml`)

각 레벨은 `exposure_ms`(노출 시간)와 `severity`(흔들림 배율)로 정한다.
같은 이미지는 모든 레벨에서 같은 보행 시각을 써서, 레벨 간 비교가 짝지어진(paired) 비교가 된다.
`blur_px` 는 노출 동안 영상의 5×5 격자점이 움직인 궤적 길이의 평균이고, 레벨을 가로로 비교하는 공통 축이다.

## 3. 모델과 가정

**머리 움직임** (`shake/gait_motion.py`, `GaitParams`)

| 성분 | 기본값 | 근거/가정 |
|---|---|---|
| 걸음 주파수 | 1.8 Hz | 사람 보통 걸음(약 1 m/s) 수준 |
| pitch | ±2.0°, 걸음 주파수 | 한 걸음마다 머리가 한 번 끄덕임 |
| roll / yaw | ±2.0° / ±1.5°, stride 주파수(0.9 Hz) | 좌우 발 교대 |
| 착지 충격 | 0.6°, 12 Hz 감쇠진동(τ=40 ms) | 휴머노이드는 사람보다 큼 → `severity` 로 키움 |
| 저주파 노이즈 | 0.2° | 목/몸통 제어 오차 |

기본값(severity 1)에서 최대 각속도는 약 77°/s 이다. **휴머노이드 실측값이 아니라 가정치**이므로,
실제 로봇(IMU 로그)이나 Isaac Sim 보행 정책에서 머리 각속도를 측정해 `GaitParams` 를 맞추는 것이 다음 단계다.

**블러 합성** (`shake/blur.py`)
- 노출 구간을 n 개 시점으로 나눠 순수 회전 호모그래피 `H = K Rᵀ K⁻¹` 로 와핑한 뒤 평균.
  roll 이 있으면 가장자리일수록 블러가 긴, 공간적으로 변하는 블러가 된다.
- 핀홀 카메라, 수평 화각 90°, 글로벌 셔터, 렌즈 왜곡 없음.
- 카메라 **병진은 무시**(먼 물체 기준). 가까운 물체(1 m 이내)에서는 과소평가될 수 있다.
- 노출 **중간 시점**을 기준 자세로 둬서 GT 박스를 그대로 쓴다.
- 아직 없는 것: 롤링 셔터 왜곡, 센서 노이즈/노출 부족 노이즈, 연속 프레임 간 위치 흔들림(트래킹 영향).

## 4. Isaac Sim 합성 데이터 단계 (데스크톱 GPU에서 실행)

`isaac_sim/render_shaky_dataset.py` 는 **클라우드에 GPU가 없어 실행해 보지 못했다.**
Isaac Sim 5.x~6.x 의 Replicator API 를 기준으로 썼으므로 첫 실행에서 버전별 수정이 필요할 수 있다.

1. 탐지할 물체에 semantic `class` 라벨을 붙인 USD 장면을 준비한다.
2. Isaac Sim 의 파이썬으로 실행한다:
   ```bash
   ~/isaacsim/python.sh isaac_sim/render_shaky_dataset.py \
       --usd /경로/scene.usd --out data/isaac_run1 \
       --classes person,chair,bottle --class-ids 0,56,39 \
       --num 200 --exposure-ms 33 --severity 2 --headless
   ```
   - `--class-ids` 는 COCO 사전학습 모델로 평가할 때 COCO 클래스 번호를 맞추기 위한 것이다.
   - 출력: `sharp/`(노출 중간 자세 영상)와 `blur/`(노출 구간 16개 서브프레임을 평균한 **렌더링 블러**),
     둘 다 YOLO 형식 라벨 포함.
3. 평가 (여기부터는 CPU/GPU 어디서나):
   ```bash
   # (a) sharp 영상에 이 저장소의 합성 블러 레벨들을 적용
   python run_experiment.py --images data/isaac_run1/sharp/images --labels data/isaac_run1/sharp/labels --name isaac_synth
   # (b) Isaac Sim 이 렌더링한 블러 영상 그대로 평가
   python run_experiment.py --images data/isaac_run1/blur/images --labels data/isaac_run1/blur/labels \
       --config configs/rendered_blur_eval.yaml --name isaac_rendered
   ```
   (a)와 (b)를 같은 노출·배율에서 비교하면 2D 호모그래피 블러 근사가 렌더링 블러와 얼마나 맞는지 검증할 수 있다.

확인이 필요한 부분(스크립트 주석에도 표시): 카메라 축(roll/pitch/yaw ↔ USD X/Y/Z) 대응,
`bounding_box_2d_tight` 출력 형식, `rt_subframes` 값.

## 5. 폴더 구조

```
camera_shake_detection/
├── shake/               # 머리 움직임 생성 + 블러 합성 (Isaac Sim 과 공유)
├── run_experiment.py    # 블러 레벨별 데이터 생성 + YOLO 평가 + 표/그래프
├── configs/             # 레벨 구성
├── isaac_sim/           # GPU 데스크톱용 합성 데이터 스크립트 (미검증)
├── results/coco128/     # 첫 실행 결과 (커밋됨)
└── tests/
```

## 6. 다음 단계 제안

- COCO val2017 일부(예: 500장)로 다시 측정해 학습 데이터 누수 제거.
- 롤링 셔터, 노출 시간에 따른 노이즈(짧은 노출 = 어두움/노이즈) 추가 → "노출 시간의 최적점" 분석.
- 디블러링·IMU 기반 보정·블러 증강 학습 같은 대응 기법 비교.
