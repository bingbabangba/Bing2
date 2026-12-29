#!/usr/bin/env bash
# External Booster repos + Python venv for all simulation experiments (CPU only, Linux).
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT/ext"
for r in booster_assets booster_deploy booster_train; do
  [ -d "$ROOT/ext/$r" ] || git clone --depth 1 "https://github.com/BoosterRobotics/$r.git" "$ROOT/ext/$r"
done
python3 -m venv "$ROOT/.venv"
# torch is pinned: torch 2.16 no longer has torch.jit.script, which booster_deploy needs
"$ROOT/.venv/bin/pip" install -q "mujoco==4.2.0" numpy scipy pyyaml onnxruntime "torch==2.8.0" cma pillow imageio-ffmpeg opencv-python-headless
"$ROOT/.venv/bin/pip" install -q -e "$ROOT/ext/booster_assets"
echo "Done. Next: source $ROOT/.venv/bin/activate"
