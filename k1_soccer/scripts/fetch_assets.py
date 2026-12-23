"""Booster 공식 K1 MJCF를 고정 커밋으로 받아 k1_soccer/assets/booster_assets 에 둔다.

출처: https://github.com/BoosterRobotics/booster_assets (BSD-3-Clause)
"""
import pathlib
import subprocess

REPO = "https://github.com/BoosterRobotics/booster_assets.git"
COMMIT = "12a97516f57469078707afb587a5f84c1cb110d1"
DEST = pathlib.Path(__file__).resolve().parents[1] / "assets" / "booster_assets"


def run(*args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True)


def main():
    if (DEST / "robots" / "K1" / "K1_22dof.xml").exists():
        print("already present:", DEST)
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    run("git", "clone", "--filter=blob:none", "--no-checkout", REPO, str(DEST))
    run("git", "sparse-checkout", "set", "robots/K1", cwd=DEST)
    run("git", "checkout", COMMIT, cwd=DEST)
    print("ok:", DEST / "robots" / "K1" / "K1_22dof.xml")


if __name__ == "__main__":
    main()
