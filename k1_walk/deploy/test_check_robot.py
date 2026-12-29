"""check_robot.py가 정상 상태는 통과시키고 고장은 잡아내는지, 명령을 보내지 않는지 시험한다 (로봇 없이).

  python deploy/test_check_robot.py
"""
import json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
BD = os.path.join(HERE, "..", "ext", "booster_deploy")
# 고장 -> (걸려야 하는 항목, 수준)
CASES = {"": None, "slow": ("상태 수신", "FAIL"), "silent": ("상태 수신", "FAIL"), "cut": ("상태 수신", "FAIL"), "joints": ("상태 수신", "FAIL"), "nan": ("센서값", "FAIL"),
         "zero_offset": ("관절 각도", "FAIL"), "imu_flip": ("IMU 방향", "FAIL"), "hot": ("모터 온도", "WARN"), "lost": ("모터 통신", "WARN"),
         "other_publisher": ("관절 명령", "WARN"), "old_firmware": ("펌웨어 버전", "FAIL"), "no_rpc": ("펌웨어 응답", "FAIL")}


def run(fault):
    with tempfile.TemporaryDirectory() as out:
        path = [os.path.join(HERE, "fake_ros")]
        try:
            import evdev  # noqa: F401
        except ImportError:                 # setup.sh의 가상환경에는 없다
            open(os.path.join(out, "evdev.py"), "w").write("ecodes = type('E', (), {'__getattr__': lambda s, k: 0})()\nInputDevice = object\nlist_devices = list\n")
            path.append(out)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(path), "FAKE_FAULT": fault, "BOOSTER_DEPLOY": BD, "OMP_NUM_THREADS": "1", "PYTHONUTF8": "1"}
        tasks = ["k1_walk"] if not fault else []
        p = subprocess.run([sys.executable, os.path.join(HERE, "check_robot.py"), "--seconds", "2", "--out", out, "--tasks", *tasks],
                           env=env, capture_output=True, text=True, timeout=90)
        text = p.stdout + p.stderr
        assert "FORBIDDEN" not in text, text
        js = [f for f in os.listdir(out) if f.endswith(".json")]
        assert js, text
        raw = open(os.path.join(out, js[0]), encoding="utf-8").read()
        assert "SECRET" not in raw, "일련번호가 저장됨"
        return p.returncode, {r["name"]: r["level"] for r in json.loads(raw)["rows"]}, text


if __name__ == "__main__":
    bad = 0
    with ThreadPoolExecutor(3) as ex:
        for (fault, want), (rc, lv, text) in zip(CASES.items(), ex.map(run, CASES)):
            fails = [k for k, v in lv.items() if v == "FAIL"]
            ok = (rc == 0 and not fails and "그림자 k1_walk" in lv) if want is None else \
                lv.get(want[0]) == want[1] and rc == (want[1] == "FAIL") and set(fails) <= {want[0]}
            bad += not ok
            print("통과" if ok else "실패", fault or "정상", {k: v for k, v in lv.items() if v in ("FAIL", "WARN")}, flush=True)
            if not ok:
                print(text)
    sys.exit(bool(bad))
