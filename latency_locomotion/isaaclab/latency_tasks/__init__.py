"""Isaac Lab 작업 등록. 여기서는 gymnasium만 import한다.

isaaclab 모듈은 시뮬레이터(AppLauncher)가 켜진 뒤에만 import할 수 있으므로,
설정 클래스는 문자열 entry point로만 가리키고 실제 import는 Isaac Lab이 나중에 한다.
"""

import gymnasium as gym

gym.register(
    id="Latency-Velocity-Rough-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_latency_env_cfg:G1LatencyRoughEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg"
        ),
    },
)

gym.register(
    id="Latency-Velocity-Rough-G1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_latency_env_cfg:G1LatencyRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1RoughPPORunnerCfg"
        ),
    },
)
