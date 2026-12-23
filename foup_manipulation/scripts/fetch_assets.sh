#!/usr/bin/env bash
# Unitree G1 공개 모델(MuJoCo Menagerie)을 고정 커밋으로 내려받는다.
# 메시 파일이 35MB 정도라 저장소에는 넣지 않고 third_party/ 에 받는다.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HERE/third_party/mujoco_menagerie"
COMMIT="0b8773ab17a2472e819ac366cd9f73d4df352435"   # 2026-12-23 기준 main

if [ -f "$DEST/unitree_g1/g1_with_hands.xml" ]; then
  echo "이미 있음: $DEST"; exit 0
fi
mkdir -p "$HERE/third_party"
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie "$DEST"
cd "$DEST"
git sparse-checkout set unitree_g1
git checkout "$COMMIT"
echo "완료: $DEST/unitree_g1"
