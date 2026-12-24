#!/usr/bin/env bash
# Sets up external Booster repos + Python venv for all experiments (CPU only).
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
EXT="${EXT:-$ROOT/ext}"
VENV="${VENV:-$ROOT/.venv}"
mkdir -p "$EXT"
for r in booster_assets booster_deploy booster_gym booster_train booster_robotics_sdk; do
  [ -d "$EXT/$r" ] || git clone --depth 1 "https://github.com/BoosterRobotics/$r.git" "$EXT/$r"
done
python3 -m venv "$VENV"
"$VENV/bin/pip" install -q mujoco numpy scipy pyyaml onnxruntime "torch==2.8.0" cma
"$VENV/bin/pip" install -q -e "$EXT/booster_assets"
echo "export K1_EXT=$EXT; source $VENV/bin/activate"
