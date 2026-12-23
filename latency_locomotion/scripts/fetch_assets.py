"""MuJoCo Menagerie에서 Unitree G1 모델을 내려받는다.

모델 파일(약 35MB)은 저장소에 넣지 않고 latency_locomotion/assets/ 아래에 받는다.
재현성을 위해 Menagerie 커밋을 고정해 두었다.

사용법:
    python scripts/fetch_assets.py
    python scripts/fetch_assets.py --commit <다른 커밋>
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
# 2026-12-23 기준 main. 바꾸면 결과 비교가 어려워지니 기록해 둘 것.
DEFAULT_COMMIT = "0b8773ab17a2472e819ac366cd9f73d4df352435"
ROBOT_DIR = "unitree_g1"

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


def run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", default=DEFAULT_COMMIT)
    parser.add_argument("--force", action="store_true", help="이미 있어도 다시 받기")
    args = parser.parse_args()

    target = ASSETS / ROBOT_DIR
    if (target / "g1.xml").exists() and not args.force:
        print(f"이미 있음: {target} (다시 받으려면 --force)")
        return 0

    if shutil.which("git") is None:
        print("git이 필요합니다.", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        run(["git", "init", "-q"], tmp_path)
        run(["git", "remote", "add", "origin", MENAGERIE_URL], tmp_path)
        run(["git", "sparse-checkout", "set", ROBOT_DIR], tmp_path)
        run(["git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", args.commit], tmp_path)
        run(["git", "checkout", "-q", "FETCH_HEAD"], tmp_path)

        if target.exists():
            shutil.rmtree(target)
        ASSETS.mkdir(parents=True, exist_ok=True)
        shutil.copytree(tmp_path / ROBOT_DIR, target)

    (target / "MENAGERIE_COMMIT").write_text(args.commit + "\n")
    print(f"완료: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
