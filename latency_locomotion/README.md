# 인식 지연 보행 시뮬레이션 (latency_locomotion)

휴머노이드가 카메라로 지형을 보고 걸을 때 **인식 지연(ms)** 과 **인식 처리 주기(Hz)** 가
계단·장애물 보행 성공률에 어떤 영향을 주는지 실험하기 위한 기본 틀입니다.

- 로봇: Unitree G1 (29자유도, [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) 공개 모델, BSD-3)
- 지형: 평지(`flat`), 계단(`stairs`), 낮은 턱 장애물(`obstacles`)
- 두 갈래
  1. **MuJoCo CPU** (이 폴더 루트): 지연 모델 검증, 소규모 실험, 평가 파이프라인. 노트북·클라우드에서도 돎.
  2. **Isaac Lab GPU** (`isaaclab/`): 본 학습(PPO, 수천 개 병렬 환경)용. **미검증 초안.**
     현재 데스크톱(RTX 3050 6GB)은 Isaac Sim 최소 사양에 못 미쳐서, Jetson Thor나 클라우드 GPU에서 돌리는 것을 전제로 합니다. 아래 "실행 장비" 참고.

## 연구 질문과 지연 모델

> 높이맵이 얼마나 늦게, 얼마나 드물게 들어와도 계단을 오를 수 있는가?
> 지연을 학습 때 무작위로 주면(지연 무작위화) 얼마나 버티는가?

인식 파이프라인을 이렇게 모델링합니다.

```
카메라 촬영 ──(처리 지연 latency_ms + 지터)──▶ 높이맵 사용 가능 ──▶ 정책(50 Hz)이 가장 최근 것 사용
   ▲ perception_hz 주기로 촬영 (2 ms 해상도, 에피소드마다 위상 무작위)
```

| 변수 | 의미 | 위치 |
|---|---|---|
| `latency_ms` | 촬영부터 사용 가능까지 시간 | `LatencyConfig` |
| `perception_hz` | 촬영 주기 | `LatencyConfig` |
| `jitter_ms` | 지연에 더하는 0~jitter 균등 잡음 | `LatencyConfig` |
| `drop_prob` | 프레임이 사라질 확률 | `LatencyConfig` |

정책이 실제로 보는 높이맵의 "나이"는 평균적으로 **지연 + 주기/2** 입니다.
예를 들어 지연 100 ms, 10 Hz면 평균 약 150 ms 묵은 지형을 보고 걷습니다.
평가 결과의 `mean_perception_age_ms` 열이 이 값을 기록하므로, 지연과 주기를 하나의 축으로 묶어 분석할 수도 있습니다.

고유감각(관절 각도·속도, IMU)은 지연 없이 들어가고, **높이 스캔(로봇 앞 11×7 격자, 0.15 m × 0.1 m 간격)만** 지연됩니다.

## 폴더 구조

```
latency_locomotion/
├── latlo/
│   ├── env.py          G1 지형 보행 gymnasium 환경 (관측 = 고유감각 + 높이 스캔)
│   ├── terrain.py      계단·장애물 코스 생성
│   ├── latency.py      지연 주입 래퍼 (PerceptionLatencyWrapper)
│   ├── policy.py       선형 정책 + 관측 정규화
│   └── rollout.py      병렬 롤아웃
├── train.py            ARS로 CPU 학습 (지연 무작위화 옵션)
├── evaluate.py         지연 × Hz × 지형 스윕 평가 → CSV
├── tests/test_latency.py   지연 래퍼 정확성 시험
├── scripts/
│   ├── fetch_assets.py G1 모델 내려받기 (커밋 고정)
│   └── smoke_test.sh   전체 파이프라인 1분 점검
└── isaaclab/           Isaac Lab용 지연 관측 항목·작업 설정 (미검증 초안)
```

모델 파일(`assets/`)과 결과(`runs/`, `results/`)는 git에 올리지 않습니다.

## 설치 (MuJoCo, CPU)

Python 3.10 이상이면 됩니다. 클라우드에서는 Python 3.13 + MuJoCo 4.2.0으로 확인했습니다.

```bash
cd latency_locomotion
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/fetch_assets.py     # G1 모델 약 35MB, git 필요
bash scripts/smoke_test.sh         # 시험 + 짧은 학습 + 짧은 평가
```

`스모크 테스트 완료`가 나오면 설치가 끝난 것입니다. (4코어 CPU에서 약 15초)

Windows(PowerShell)에서는 `bash`가 없을 수 있으니 `scripts/smoke_test.sh` 안의 `python ...` 다섯 줄을 차례로 실행하면 됩니다. `fetch_assets.py`에는 [Git for Windows](https://git-scm.com/download/win)가 필요합니다.

## 사용법

### 학습 (CPU, ARS)

```bash
# 지연 없이
python train.py --terrain stairs --iters 200 --out runs/lat0

# 지연 무작위화: 롤아웃마다 0~150 ms, 인식 주기 10/30/50 Hz 중 하나
python train.py --terrain stairs --train-latency-ms 0 150 --train-hz 10 30 50 --iters 200 --out runs/latrand
```

ARS 선형 정책은 휴머노이드 계단 보행을 해낼 만큼 강하지 않습니다. 이 학습기는
파이프라인 점검과 기준선용이고, 실제 성공률 곡선은 Isaac Lab PPO 정책으로 얻는 것을 전제로 합니다.

### 평가 (지연 값을 바꿔 가며)

```bash
python evaluate.py --policy runs/latrand/policy.npz \
    --terrain stairs obstacles --latency-ms 0 50 100 200 300 --perception-hz 5 10 30 50 \
    --episodes 50 --out results/latrand.csv
```

조건마다 같은 시드 목록을 쓰므로 조건끼리 짝지어 비교할 수 있습니다.
CSV 열: `success_rate`, `fall_rate`, `mean_progress`(목표까지 진행 비율), `mean_return`, `mean_perception_age_ms` 등.
정책 없이 파이프라인만 보려면 `--policy zero`.

### 코드에서 직접 쓰기

```python
from latlo import make_env, EnvConfig, TerrainConfig, LatencyConfig

env = make_env(
    EnvConfig(terrain=TerrainConfig(kind="stairs", step_height=0.12)),
    LatencyConfig(latency_ms=80, perception_hz=15, jitter_ms=10),
)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["perception_age_s"], info["success"], info["fell"])
```

## 실행 장비

| 장비 | 사양 (2026-12-23 확인) | 이 폴더에서 할 일 |
|---|---|---|
| 데스크톱 (Windows) | RTX 3050 VRAM 6GB, RAM 16GB | MuJoCo CPU 실험·평가 (지금 바로 가능) |
| Jetson Thor | JetPack 7.2.1, CUDA 13.2, 통합 메모리 122GB | GPU 본 학습 후보 (경로는 별도 조사 중) |

**데스크톱에서 Isaac Lab을 권하지 않는 이유.** Isaac Sim 공식 최소 사양은 RTX 4080, VRAM 16GB, RAM 32GB입니다
([Isaac Sim 요구 사양](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)).
NVIDIA 포럼에서도 VRAM 6GB GPU는 Isaac Sim 5.x가 시작 단계에서 GPU 메모리 할당에 실패한 사례가 있습니다
([포럼 글](https://forums.developer.nvidia.com/t/isaac-sim-5-x-and-4-5-wont-run-on-quadro-rtx-3000-6-gb-vram-recommended-path-for-internship/372141)).
RTX 3050 6GB와 RAM 16GB는 둘 다 최소 사양 아래라, 병렬 환경 수를 줄여도 렌더러가 뜨지 않을 가능성이 높습니다.

**데스크톱에서 할 수 있는 것**
- MuJoCo CPU 쪽 전체 (학습·평가·지연 스윕). RAM 16GB면 `--workers 4` 그대로 충분합니다.
- (선택, 미검증) GPU 학습을 데스크톱에서 꼭 해야 한다면 [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp 기반, Isaac Lab과 비슷한 설정 방식)이 후보입니다.
  공식 문서는 Linux를 권장하므로 Windows에서는 WSL2 Ubuntu가 필요하고, VRAM 6GB에 맞는 병렬 환경 수는 직접 재 봐야 합니다(`--env.scene.num-envs 256`부터 늘려 보기).
  지연 관측 항목(`isaaclab/latency_tasks/delayed_height_scan.py`)은 설정 방식이 비슷해 옮길 수 있지만 아직 옮기지 않았습니다.

## GPU 본 학습 (Isaac Lab, Thor 또는 클라우드 GPU)

> ⚠ `isaaclab/` 코드는 GPU가 없는 클라우드에서 작성해 **아직 한 번도 실행하지 않았습니다.**
> 지연 인덱스 계산은 numpy로 따로 대조해 확인했지만, Isaac Lab API와 맞물리는 부분은 첫 실행에서 오류가 날 수 있습니다. 오류 메시지를 공유해 주시면 고치겠습니다.

**가정한 값**

| 항목 | 가정 | 비고 |
|---|---|---|
| 장비 | Jetson Thor 또는 VRAM 16GB 이상 클라우드 GPU | Thor에서 Isaac Lab을 돌리는 방법은 별도 작업에서 조사 중 |
| 병렬 환경 수 | 4096 (아래 명령 예시) | 메모리가 부족하면 `--num_envs 2048` 또는 `1024`로 줄이기 |
| Isaac Lab | 2.x 계열 (모듈 이름 `isaaclab`, `isaaclab_tasks`) | 3.0 이상이면 경로가 바뀌었을 수 있음 |

1. Isaac Sim과 Isaac Lab은 [공식 설치 문서](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)를 따라 설치합니다. 버전 조합이 자주 바뀌므로 문서의 표를 기준으로 하세요.
2. 설치 확인: Isaac Lab 기본 G1 험지 작업이 도는지 먼저 봅니다.
   ```bash
   python <IsaacLab>/scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Rough-G1-v0 --headless --num_envs 512 --max_iterations 10
   ```
3. 지연 작업 학습 (Isaac Lab 파이썬 환경에서, 이 저장소의 `latency_locomotion/` 안에서):
   ```bash
   # 지연 없는 기준선
   LATENCY_MS=0 PERCEPTION_HZ=50 python isaaclab/run_isaaclab.py \
       <IsaacLab>/scripts/reinforcement_learning/rsl_rl/train.py \
       --task Latency-Velocity-Rough-G1-v0 --headless --num_envs 4096

   # 지연 무작위화 학습
   LATENCY_MS=0,150 PERCEPTION_HZ=10,30,50 python isaaclab/run_isaaclab.py \
       <IsaacLab>/scripts/reinforcement_learning/rsl_rl/train.py \
       --task Latency-Velocity-Rough-G1-v0 --headless --num_envs 4096
   ```
4. 눈으로 확인: 같은 방식으로 `play.py`와 `--task Latency-Velocity-Rough-G1-Play-v0 --checkpoint <model.pt>`를 실행합니다.

Isaac Lab 쪽 지연은 정책 스텝(기본 20 ms) 해상도로 들어갑니다(MuJoCo 쪽은 2 ms).
지연 조건별 성공률을 집계하는 Isaac Lab 평가 스크립트는 다음 단계에서 붙일 예정입니다.

## 다음 단계 제안

1. Thor(또는 클라우드 GPU)에서 Isaac Lab 기준선 + 지연 작업 첫 실행. 데스크톱 GPU로 학습하려면 지연 관측 항목을 mjlab으로 옮기기
2. Isaac Lab 정책을 지연 조건별로 평가해 성공률을 집계하는 스크립트
3. 학습된 정책을 MuJoCo로 옮겨 교차 검증 (sim-to-sim)
4. 지연 보상 기법 비교: 지연 무작위화, 지연 값 관측 추가, 상태 예측기

## 알려진 한계

- 높이 스캔은 광선 투사로 얻은 "완벽한" 높이맵입니다. 깊이 카메라 잡음, 시야 가림은 아직 없습니다.
- MuJoCo 코스는 환경을 만들 때 한 번 정해집니다(장애물 배치는 `TerrainConfig.seed`). 에피소드마다 바꾸려면 환경을 다시 만들어야 합니다.
- MuJoCo의 G1 액추에이터는 Menagerie 기본 위치 제어(kp=500)이고, Isaac Lab G1 설정과 게인이 다릅니다.
