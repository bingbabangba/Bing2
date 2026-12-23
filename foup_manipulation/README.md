# 휴머노이드 FOUP 운반 (loco-manipulation) 시뮬레이션 틀

Unitree G1 휴머노이드가 300 mm 웨이퍼 운반 용기(FOUP)를 받침대에서 집어 들고, 몸을 돌려 걸어가서,
다른 받침대에 정해진 자세로 내려놓는 작업의 시뮬레이션 기본 틀입니다.

| 부분 | 상태 |
|---|---|
| MuJoCo 장면 (G1 + FOUP + 받침대 2개) | CPU 에서 실행 확인 |
| FOUP 모델 (치수·질량·손잡이·상단 플랜지) | 실행 확인. 일부 값은 가정 (아래 표) |
| 성공·실패 조건 | MuJoCo 에서 7개 시나리오로 확인 |
| Isaac Lab 태스크 `Isaac-FOUP-Carry-G1-v0` | **미실행 초안** (GPU 가 없어 한 번도 돌려 보지 않음) |
| 보행·조작 제어기 / 학습된 정책 | 없음 (다음 단계) |

![장면 전체](docs/scene_overview.png)
![용기 근접](docs/foup_closeup.png)

## 1. 빠른 시작 (CPU, MuJoCo)

```bash
cd foup_manipulation
pip install -r requirements.txt
./scripts/fetch_assets.sh            # Unitree G1 모델(MuJoCo Menagerie, 고정 커밋)을 third_party/ 로 받기
python scripts/check_scene.py        # 장면 검증 (약 3초)
MUJOCO_GL=egl python scripts/check_scene.py --render   # docs/ 에 스냅샷도 저장 (EGL 또는 osmesa 필요)
python -m pytest -q tests            # 단위 테스트 8개
```

직접 보고 싶으면 (화면 있는 PC):

```python
import mujoco.viewer
from foup_sim import build_scene
s = build_scene()
mujoco.viewer.launch(s.model, s.data)
```

`check_scene.py` 실행 결과 (2026-12-23, MuJoCo 4.2.0, CPU):

```
[통과] 정지 상태 3초 (발산·미끄러짐 없음): 용기 이동 0.04 mm, 골반 높이 0.792 m, 판정 running
[통과] 정확히 운반 후 내려놓기: 판정 success
[통과] 위치 1 cm 벗어나게 놓기 (허용오차 안): 판정 success
[통과] 위치 4 cm 벗어나게 놓기: 판정 running (성공 아님)
[통과] yaw 10도 틀어서 놓기: 판정 running (성공 아님)
[통과] 받침대 옆(바닥)에 떨어뜨리기: 판정 fail_dropped
[통과] 운반 중 30도 기울이기: 판정 fail_tilted
7/7 통과
```

아직 로봇 제어기가 없으므로 운반 시나리오에서는 보이지 않는 mocap 몸체가 weld 구속으로 용기를
대신 옮깁니다. 로봇은 Menagerie 기본 PD 게인으로 서 있는 자세만 유지합니다. 즉 이 검증은
**장면·접촉·성공 판정이 맞게 동작하는지**를 본 것이지, 로봇이 이 작업을 할 수 있다는 뜻이 아닙니다.

## 2. 폴더 구조

```
foup_manipulation/
├── foup_sim/
│   ├── config.py      # 모든 수치 (치수, 질량, 배치, 허용오차) + 출처/가정 표시
│   ├── scene.py       # MjSpec 으로 G1 + FOUP + 받침대 장면 생성
│   └── success.py     # 성공·실패 판정 (시뮬레이터 무관 numpy 로직 + MuJoCo 어댑터)
├── isaaclab_task/     # Isaac Lab v3.1.0 용 태스크 초안 (미실행)
│   ├── foup_carry_env_cfg.py
│   └── mdp/foup_terms.py   # success.py 를 torch 로 옮긴 관측·보상·종료 항목
├── scripts/
│   ├── fetch_assets.sh     # G1 모델 받기
│   └── check_scene.py      # MuJoCo 검증 시나리오
├── tests/test_foup_task.py
└── docs/                   # 스냅샷 이미지
```

수치는 전부 `foup_sim/config.py` 한 곳에 있고, MuJoCo 장면과 Isaac Lab 태스크가 같은 값을 읽습니다.

## 3. 로봇 모델

- **Unitree G1 (29자유도 + 손가락 3개 손)**: [MuJoCo Menagerie `unitree_g1/g1_with_hands.xml`](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1),
  커밋 `0b8773a` 고정. Unitree 의 공개 MJCF 에서 파생된 모델이고 라이선스는 BSD-3-Clause 입니다. 메시가 35 MB 라 저장소에는 넣지 않고 스크립트로 받습니다.
- Isaac Lab 쪽은 Isaac Lab 이 제공하는 `G1_CFG` (Isaac Nucleus USD) 를 씁니다. 관절 이름과 개수가 Menagerie 모델과 다르니 정책을 두 시뮬레이터 사이에서 그대로 옮길 수는 없습니다.

### G1 을 고른 이유와 주의점

[Unitree G1 공개 사양](https://www.unitree.com/g1)의 팔 최대 하중은 약 2 kg (EDU 약 3 kg) 입니다.
웨이퍼를 채운 FOUP (7.3 kg) 을 양팔로 들면 팔마다 약 36 N 이 걸려 사양(약 20~29 N)을 넘고,
빈 FOUP (4.2 kg) 도 팔당 약 21 N 으로 경계에 있습니다. Menagerie 모델의 손목 피치·요 액추에이터 힘 한계도 5 N·m 입니다.

그래서 이 틀은 G1 로 시작하되 **"G1 이 이 무게를 들 수 있는가"를 연구 질문으로 남겨 둡니다.**
`FoupSpec(use_loaded_mass=False)` 로 빈 용기 질량으로 바꿀 수 있습니다.
[H1-2](https://unitree.com/h1) 는 팔 정격 하중이 약 7 kg 이라 웨이퍼를 채운 FOUP 에 더 맞지만,
Menagerie 에는 H1(팔 4자유도, 손 없음)만 있어서 이번에는 넣지 않았습니다.

또 받침대 높이 0.90 m 는 키 1.32 m 인 G1 에게 가슴 높이라 집기 어려운 편입니다. `StandSpec(top_height=...)` 로 바꿀 수 있습니다.

## 4. FOUP 모델과 수치 출처

| 항목 | 값 | 근거 |
|---|---|---|
| 외형 (깊이 x 폭 x 높이) | 333 x 416 x 335 mm | [출처] [Entegris Spectra FOUP 데이터시트](https://www.entegris.com/content/dam/product-assets/spectrafoups/datasheet-spectrafoups.pdf) |
| 질량 (빈 용기 / 웨이퍼 포함) | 4.2 kg / 7.3 kg | [출처] 같은 데이터시트. "웨이퍼 포함"의 매수는 적혀 있지 않음. 300 mm 웨이퍼 1장 약 0.128 kg (두께 775 µm 실리콘으로 계산) x 25장 = 3.2 kg 이라 4.2 + 3.2 = 7.4 kg 으로 거의 일치 |
| 상단 로봇 플랜지 | 200 x 200 x 12 mm 판 + 목 | [가정] 규격 SEMI E47.1 은 유료 문서라 확인 못 함 |
| 측면 손잡이 | 길이 150 mm, 지름 25 mm, 옆면에서 40 mm, 바닥에서 200 mm | [가정] 데이터시트에 액세서리로만 언급 |
| 질량 중심 | 바닥에서 140 mm, 가로 중앙 | [가정] |
| 관성 | 몸체 상자를 균일 고체로 계산 | [가정] |
| 마찰 계수 | 0.6 | [가정] |
| 받침대 윗면 높이 | 0.90 m | [출처] 로드 포트를 바닥에서 약 900 mm 로 설명한 특허 [US7445415](https://patents.google.com/patent/US7445415) (SEMI E15.1 준수 장비). 규격 원문은 확인 못 함 |
| 배치 | 출발 받침대 로봇 앞 0.62 m, 목표 받침대 그 오른쪽 2 m | [가정] 집기 → 돌아서 걷기 → 내려놓기가 되도록 |

용기 원점은 **바닥면 중심**이고, 앞뒤 방향이 +x 입니다. 바닥의 키네마틱 커플링 홈과 앞문은 모델에 없습니다.

## 5. 성공·실패 조건

`foup_sim/config.py` 의 `SuccessSpec`. **값은 전부 가정**이고 연구하면서 조정할 대상입니다.

**성공**: 아래 6가지를 0.5 초 동안 연속으로 만족

1. 용기 중심이 목표 중심에서 수평으로 15 mm 이내
2. yaw 오차 5° 이내 (FOUP 은 앞문 방향이 있어 180° 돌려 놓으면 실패)
3. 기울기 3° 이내
4. 용기 바닥이 목표 받침대 윗면에 얹혀 있음 (높이 오차 5 mm 이내)
5. 정지 상태 (선속도 0.02 m/s, 각속도 0.1 rad/s 이하)
6. 로봇이 용기에서 손을 뗌

15 mm 는 로드 포트의 키네마틱 커플링 핀이 용기를 끌어 맞춰 줄 수 있다고 보고 잡은 값입니다. 실제 포착 범위는 SEMI E57 로 확인해야 합니다.

**실패** (하나라도 생기면 즉시 종료)

- 용기가 바닥에 닿음 (떨어뜨림)
- 운반 중 기울기 20° 초과 (웨이퍼가 슬롯에서 미끄러질 우려)
- 로봇 골반 높이 0.45 m 미만 (넘어짐)
- 60 초 초과

## 6. Isaac Lab 태스크 (미실행 초안)

`isaaclab_task/` 는 Isaac Lab **v3.1.0** 소스의 `core/lift`, `core/velocity` 태스크를 보고 API 를 맞췄지만,
**GPU 가 없는 환경에서 작성해 한 번도 실행하지 않았습니다.** 문법 검사(`py_compile`)만 통과했습니다.

- 관측: 로봇 고유 감각 + 로봇 기준 용기 자세 + 목표 위치 + 용기→목표 오차 (용기·목표 위치는 특권 정보)
- 행동: 전 관절 위치 목표 (기본 자세 기준, 배율 0.5)
- 보상: 생존, 접근, 들어 올림, 목표 거리, 놓기 성공, 용기 기울기 벌점 등 (가중치는 조정 안 됨)
- 종료: 위 성공·실패 조건을 torch 로 옮김

### Isaac Lab 처음 실행할 때 확인할 것

1. Isaac Lab 버전: v3.1.0 기준. 3.x 는 쿼터니언이 **xyzw** 순서이고 `asset.data.*` 는 `.torch` 로 꺼냅니다. 2.x 에서는 둘 다 다릅니다.
2. `mdp.reset_root_state_uniform` 에 빈 `velocity_range` 를 줘도 되는지
3. FOUP 접촉 센서 (`foup_contact`) 의 필터 경로 `{ENV_REGEX_NS}/Robot/.*` 가 로봇 링크를 잡는지, `force_matrix_w` 모양
4. `G1_CFG` 기본 자세에서 로봇이 출발 받침대와 겹치지 않는지
5. 용기는 손잡이·플랜지 없이 상자 하나로 단순화되어 있음. MuJoCo 쪽과 같게 하려면 MJCF→USD 변환이 필요
6. "떨어뜨림"은 바닥 접촉 대신 높이로 판정 (받침대 윗면보다 0.15 m 아래)

등록과 실행 예:

```bash
# Isaac Lab 설치 환경에서, 이 저장소 루트를 PYTHONPATH 에 추가한 뒤
python -c "import foup_manipulation.isaaclab_task"   # gym 등록 확인
./isaaclab.sh -p scripts/environments/random_agent.py --task Isaac-FOUP-Carry-G1-v0 --num_envs 16
```

## 7. 다음 단계 제안

1. GPU 환경에서 Isaac Lab 태스크를 한 번 실행해 위 체크리스트를 정리
2. 보행 정책(예: Isaac Lab `Isaac-Velocity-Flat-G1`) 위에 팔 조작을 얹는 계층 구조 vs 전신 단일 정책 비교
3. 용기 질량(빈 용기 4.2 kg ↔ 가득 7.3 kg)과 받침대 높이를 바꿔 가며 성공률 곡선 그리기
4. 특권 관측(용기 위치)을 인식 모듈 출력으로 바꾸고 인식 지연·오차의 영향 보기
