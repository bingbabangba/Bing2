#!/usr/bin/env bash
# Thor나 PC에서 실행: K1에 배포 파일을 복사하고 설치한 뒤 상태만 읽어 점검한다.
# 로봇을 움직이는 명령은 보내지 않는다.
#
#   ./deploy/robot_setup.sh all       복사 + 설치 + 점검
#   ./deploy/robot_setup.sh copy      파일만 복사
#   ./deploy/robot_setup.sh install   로봇에 가상환경과 패키지 설치 (로봇에 인터넷 필요)
#   ./deploy/robot_setup.sh check     상태 점검, 결과는 deploy/robot_reports/ 로 가져온다
#   ./deploy/robot_setup.sh watch     손으로 관절을 움직이며 순서와 부호 확인
#
# 바꿀 수 있는 값: ROBOT(기본 booster@192.168.10.102) SSH_PORT REMOTE_DIR ROS_SETUP
set -euo pipefail

STEP="${1:-}"
ROBOT="${ROBOT:-booster@192.168.10.102}"
SSH_PORT="${SSH_PORT:-22}"
REMOTE_DIR="${REMOTE_DIR:-k1_walk_deploy}"      # 로봇 홈 폴더 기준. 기존 booster_deploy 폴더는 건드리지 않는다
ROS_SETUP="${ROS_SETUP:-/opt/booster/BoosterRos2Interface/install/setup.bash}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/ext/booster_deploy"
FT="$ROOT/exp5_finetune/runs/main/policy.pt"

die() { echo "오류: $*" >&2; exit 1; }
case "$STEP" in all|copy|install|check|watch) ;; *) sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 2 ;; esac
[[ "$REMOTE_DIR" =~ ^[A-Za-z0-9._/-]+$ && "$ROS_SETUP" =~ ^[A-Za-z0-9._/-]+$ ]] || die "REMOTE_DIR과 ROS_SETUP에는 영문, 숫자, . _ / - 만 쓸 수 있습니다"

TMP="$(mktemp -d)"
SSH=(ssh -p "$SSH_PORT" -o ConnectTimeout=8 -o ControlMaster=auto -o "ControlPath=$TMP/s" -o ControlPersist=120)
cleanup() { "${SSH[@]}" -O exit "$ROBOT" 2>/dev/null || true; rm -rf "$TMP"; }
trap cleanup EXIT

echo "== 연결: $ROBOT (비밀번호는 한 번만 묻습니다)"
"${SSH[@]}" "$ROBOT" true || die "접속하지 못했습니다. 비밀번호, 랜선, 이 컴퓨터의 유선 주소(192.168.10.10/24), 로봇 전원을 확인하세요. 부팅에는 1분쯤 걸립니다"

copy() {
  [ -d "$SRC" ] || die "$SRC 가 없습니다. 먼저 ./setup.sh 를 실행하세요"
  [ -f "$FT" ] || die "$FT 가 없습니다"
  local st="$TMP/stage"
  mkdir -p "$st"
  tar -C "$SRC" --exclude=.git --exclude=.venv --exclude=docs --exclude=__pycache__ -cf - . | tar -C "$st" -xf -
  mkdir -p "$st/tasks/k1_walk_ft"
  cp "$ROOT/deploy/k1_walk_ft_task.py" "$st/tasks/k1_walk_ft/__init__.py"
  cp "$FT" "$st/tasks/k1_walk_ft/policy.pt"
  cp "$ROOT/deploy/autowalk.py" "$ROOT/deploy/check_robot.py" "$st/"
  git -C "$ROOT" describe --always --dirty > "$st/BING2_VERSION" 2>/dev/null || echo unknown > "$st/BING2_VERSION"
  # shellcheck disable=SC2094
  (cd "$st" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
  echo "== 복사: $(wc -l < "$st/MANIFEST.sha256")개 파일, $(du -sh "$st" | cut -f1) -> $ROBOT:$REMOTE_DIR"
  # shellcheck disable=SC2029
  tar -C "$st" -czf - . | "${SSH[@]}" "$ROBOT" "mkdir -p '$REMOTE_DIR' && tar -xzf - -C '$REMOTE_DIR' && cd '$REMOTE_DIR' && sha256sum --quiet -c MANIFEST.sha256" \
    || die "복사에 실패했거나 파일이 손상됐습니다"
  echo "   파일 해시가 모두 일치합니다"
}

install() {
  echo "== 설치: 로봇의 $REMOTE_DIR/.venv (처음에는 몇 분 걸립니다)"
  "${SSH[@]}" "$ROBOT" bash -s -- "$REMOTE_DIR" <<'REMOTE' || die "설치하지 못했습니다. 로봇이 인터넷(Wi-Fi)에 연결됐는지, python3-venv가 있는지 확인하세요"
set -e
cd "$1"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python 3.10 이상이 필요합니다")'
[ -x .venv/bin/python ] || python3 -m venv .venv
# torch는 고정: 새 버전에는 booster_deploy가 쓰는 torch.jit.script가 없다. mujoco는 로봇에서 필요 없다
.venv/bin/python -m pip install -q --disable-pip-version-check "torch==2.8.0" numpy scipy pyyaml onnxruntime
# evdev는 로봇에서 컴파일한다
.venv/bin/python -m pip install -q --disable-pip-version-check evdev || { echo "evdev를 컴파일하지 못했습니다. 로봇에서 실행하세요: sudo apt install gcc python3-dev"; exit 1; }
.venv/bin/python -c 'import torch, numpy, scipy, evdev, yaml, onnxruntime; print("   torch", torch.__version__, "/ numpy", numpy.__version__)'
REMOTE
}

# shellcheck disable=SC2029
on_robot() {   # 가상환경을 먼저, ROS 2를 나중에 불러온다 (booster_deploy README 순서)
  "${SSH[@]}" -t "$ROBOT" "cd '$REMOTE_DIR' && [ -f check_robot.py ] && [ -f .venv/bin/activate ] || { echo '먼저 copy와 install을 실행하세요'; exit 3; }; . .venv/bin/activate; [ -f '$ROS_SETUP' ] && . '$ROS_SETUP'; export PYTHONUTF8=1; exec python check_robot.py $*"
}

check() {
  echo "== 점검: 상태만 읽습니다"
  local rc=0 out="$ROOT/deploy/robot_reports"
  on_robot || rc=$?
  mkdir -p "$out"
  # shellcheck disable=SC2029
  if "${SSH[@]}" "$ROBOT" "cd '$REMOTE_DIR' && [ -d reports ] && tar -czf - reports" > "$TMP/r.tgz" 2>/dev/null; then
    tar -xzf "$TMP/r.tgz" -C "$out" --strip-components=1
    echo "   결과를 $out 에 저장했습니다"
  fi
  return "$rc"
}

case "$STEP" in
  all) copy; install; check ;;
  watch) on_robot --watch ;;
  *) "$STEP" ;;
esac
