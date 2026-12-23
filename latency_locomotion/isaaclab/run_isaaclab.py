"""우리 작업(latency_tasks)을 등록한 뒤 Isaac Lab의 공식 스크립트를 그대로 실행한다.

⚠ 미검증 초안.

사용법 (Isaac Lab 파이썬 환경에서):
    python isaaclab/run_isaaclab.py <IsaacLab>/scripts/reinforcement_learning/rsl_rl/train.py \
        --task Latency-Velocity-Rough-G1-v0 --headless --num_envs 4096

등록은 gymnasium 문자열 entry point만 쓰므로 시뮬레이터가 켜지기 전에 해도 안전하다.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latency_tasks  # noqa: E402,F401  (작업 등록)

if len(sys.argv) < 2:
    sys.exit(__doc__)
script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
