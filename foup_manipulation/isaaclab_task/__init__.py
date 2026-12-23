"""Isaac Lab 태스크: Unitree G1 이 FOUP 을 들고 옮겨 목표 받침대에 내려놓기.

!!! 미실행 초안 !!!
이 폴더 코드는 GPU 가 없는 클라우드에서 작성했기 때문에 Isaac Lab 에서 한 번도
실행해 보지 않았다. 문법 검사(py_compile)만 했다. Isaac Lab v3.1.0 소스의 API
(core/lift, core/velocity 태스크)를 보고 맞췄지만, 처음 돌릴 때 이름·경로 오류가
날 수 있다. 확인할 목록은 ../README.md 의 "Isaac Lab 처음 실행할 때 확인할 것" 참고.

사용 예 (Isaac Lab 설치 환경):
    import foup_manipulation.isaaclab_task  # gym 등록
    python scripts/environments/random_agent.py --task Isaac-FOUP-Carry-G1-v0 --num_envs 16
"""

import sys
from pathlib import Path

import gymnasium as gym

# foup_sim.config(MuJoCo 쪽과 같은 수치)를 가져오기 위해 상위 폴더를 경로에 추가
_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

gym.register(
    id="Isaac-FOUP-Carry-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.foup_carry_env_cfg:FoupCarryG1EnvCfg"},
)
