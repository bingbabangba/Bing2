#!/usr/bin/env bash
# 전체 파이프라인이 오류 없이 도는지 1분 안에 확인한다 (CPU).
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/fetch_assets.py
python tests/test_latency.py
python train.py --iters 2 --directions 4 --max-steps 50 --train-latency-ms 0 100 --train-hz 10 30 50 --out runs/smoke
python evaluate.py --policy runs/smoke/policy.npz --terrain flat stairs obstacles \
  --latency-ms 0 100 200 --perception-hz 10 50 --episodes 2 --max-steps 50 --out results/smoke.csv
echo "스모크 테스트 완료"
