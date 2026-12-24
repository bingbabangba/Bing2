# Booster K1 자율 보행: 방식 비교와 권장안

> 모든 결과는 **시뮬레이션(MuJoCo, CPU)** 입니다. 실물 K1에서는 아무것도 실행하지 않았습니다.

## 결론

**Booster가 공개한 RL 보행 정책(`k1_walk.pt`)을 CUSTOM 모드에서 우리 스크립트로 구동하는 것이 가장 좋습니다.**
리모컨도, 펌웨어 내장 보행 모드(WALKING)도 쓰지 않습니다. 네 방식 중 가장 강건했고 1.4 m/s까지 모터 한계 안에서 걸었습니다.

@@CONCLUSION@@

## 결과

![네 방식 비교 (옆에서 80 N으로 민 직후)](results/compare.png)

영상: [results/compare.mp4](results/compare.mp4)

<!-- TABLES -->
<!-- /TABLES -->

모든 방식은 같은 로봇 모델, 같은 토크 제한, 같은 물리 설정으로 시험했습니다(`common/bench.py`).
시드마다 초기 관절 각도와 미는 시점이 다릅니다. CPG와 ZMP는 고정 속도 한 가지로만 설계해서 속도 추종 표에는 없습니다.

## 방식별 정리

| 방식 | 원리 | 준비 비용 | 판단 |
|---|---|---|---|
| 공식 RL | Booster가 학습해 공개한 신경망 | 없음 | **권장** |
| 자체 PPO | 이 저장소에서 CPU 4코어로 처음부터 학습 | @@PPOTIME@@ | 직접 개선할 때의 출발점 |
| CPG + CMA-ES | 사인파 관절 궤적의 변수 14개를 자동 탐색 | 수 분 | 단순하고 지연에 강하지만 밀면 약함 |
| ZMP 예측 제어 | 무게중심 궤적 계산 + 역기구학 | 조합 탐색 필요 | 현재 구현은 비추천 |

- **ZMP는 처음에 성공처럼 보였습니다.** 가장 좋은 조합 하나만 보면 40걸음을 걸었지만, 초기 자세를 조금씩 바꾸면 성공률이 60%였습니다. 실제 발 위치와 무게중심을 되먹임하는 제어가 빠져 있기 때문으로 보입니다. ZMP 방식 자체의 한계라는 뜻은 아닙니다.
- **공식 RL은 지연 100 ms에서 무너집니다.** 60 ms까지는 문제가 없습니다. 정책은 로봇 본체에서 돌리고 무선 네트워크를 제어 루프에 넣지 마세요.

## 실물에서 걷게 하는 순서

`deploy/autowalk.py`가 다음을 자동으로 합니다: PREPARE(제자리 서기) → CUSTOM(관절 직접 제어) → 정책 시작 → 정해진 속도 스케줄 → 정지 → 종료.

**안전 조건**
- 첫 실행은 로봇 전체 무게를 버티는 하네스에 매달고, 주변에 사람이 없는 상태로 하세요.
- 종료 모드 `damping`은 모든 관절의 힘을 뺍니다. 하네스가 없으면 **주저앉습니다**(시뮬레이션에서 확인). `prepare`는 선 자세를 유지합니다.
- PREPARE는 펌웨어의 서기 자세입니다. 보행 프로그램은 아니지만, 이것도 쓰지 않으려면 `--no-prepare`를 주세요.
- 비상 정지 수단은 따로 준비하세요. `Ctrl+C`는 우리 프로그램이 살아 있을 때만 동작합니다.

1. 로봇에 `booster_deploy`를 설치합니다. Booster 문서 기준으로 펌웨어 v1.7.2 이상이 필요합니다.
2. `autowalk.py`를 `booster_deploy` 폴더에 복사하고, SSH로 접속해 `tmux` 안에서 실행합니다.

```bash
source .venv/bin/activate && source /opt/booster/BoosterRos2Interface/install/setup.bash
```

먼저 제자리 서기만 확인합니다.

```bash
python autowalk.py --task k1_walk --exit prepare --i-have-a-harness --schedule "0:0,0,0;5:end"
```

그다음 0.3 m/s로 5초 걷습니다.

```bash
python autowalk.py --task k1_walk --exit prepare --i-have-a-harness --schedule "0:0,0,0;3:0.3,0,0;8:0,0,0;10:end"
```

속도 단위는 m/s, rad/s입니다. 정책 한계(전진 1.6, 후진 0.3, 옆 0.3 m/s, 회전 1.8 rad/s)를 넘으면 실행을 거부합니다.

**검증한 것:** 실제 `booster_deploy` 코드와 `autowalk.py`를 그대로 두고 ROS 2와 펌웨어만 흉내 낸 `deploy/fake_robot.py`로 전 과정을 실시간 시험했습니다.
**검증하지 못한 것:** 실제 펌웨어의 RPC 응답, 모드 전환 시 충격, 부팅 직후 상태, 실제 통신 지연, 실물 보행.

## 작업 중 발견해 고친 문제

- **시뮬레이션 떨림:** 기본 적분기에서 팔꿈치가 가만히 있어도 7~14 rad/s로 떨려 자이로 값과 보상이 오염됐습니다. `implicitfast` 적분기로 고치고, 그 전에 얻은 PPO와 공식 정책 결과는 모두 버리고 다시 측정했습니다(`common/check_chatter.py`로 재현).
- **속도 단위:** `booster_deploy`는 리모컨 값을 -1~1로 받아 최대속도를 곱합니다. m/s를 그대로 넘기면 전진 속도가 1.6배가 됩니다. `autowalk.py`에서 변환합니다.

## 한계

- 평지만 시험했습니다. 경사, 계단, 카펫, 케이블은 시험하지 않았습니다.
- 발목 병렬 구조와 백래시는 모델에 없습니다. 모터의 토크·속도 곡선은 결과를 사후 점검하는 데만 썼습니다.
- K1 공식 매뉴얼과 관련 논문의 원문은 이 환경의 네트워크 제한으로 읽지 못했습니다. 모드 규칙은 SDK 헤더, `booster_deploy` 코드, 검색 결과 요약을 근거로 했습니다.

## 재현

```bash
./setup.sh && source .venv/bin/activate
```

```bash
python common/bench.py --method official
```

`--method`에는 `official`, `ppo`, `cpg`, `zmp`를 쓸 수 있습니다. 가짜 로봇 시험은 다음과 같습니다.

```bash
python deploy/fake_robot.py --task k1_walk --exit prepare --custom-delay 1 --rl-delay 1
```

자체 PPO 정책을 로봇이나 가짜 로봇에서 쓰려면 `deploy/k1_ppo_cpu_task.py` 맨 위의 설치 방법을 따르세요.

## 출처

- [booster_deploy](https://github.com/BoosterRobotics/booster_deploy): 공식 K1 정책과 배포 코드
- [booster_train](https://github.com/BoosterRobotics/booster_train): K1 모터 한계값, Isaac Lab 학습 코드
- [booster_assets](https://github.com/BoosterRobotics/booster_assets): K1 모델
- [booster_robotics_sdk](https://github.com/BoosterRobotics/booster_robotics_sdk): 로봇 모드 정의
- [Booster Gym 논문](https://arxiv.org/abs/2506.15132) (검색 요약만 확인)
- [K1 설정 가이드, 제3자](https://www.roboticscenter.ai/en/hardware/booster-k1/setup) (검색 요약만 확인)
