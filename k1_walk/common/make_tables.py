"""Fill the <!-- TABLES --> section of REPORT.md from results/*.json."""
import json, os, re
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
M = [("official", "공식 RL"), ("finetuned", "추가 학습"), ("ppo", "자체 PPO"), ("cpg", "CPG"), ("zmp", "ZMP")]
B = {k: json.load(open(f"{R}/results/bench_{k}.json")) for k, _ in M if os.path.exists(f"{R}/results/bench_{k}.json")}
M = [(k, n) for k, n in M if k in B]
L = json.load(open(f"{R}/results/motor_load.json"))
pct = lambda x: f"{100 * x:.0f}%"
o = ["**표 1. 강건성: 12초 동안 넘어지지 않은 비율 (시드 10개)**", "",
     "| 조건 | " + " | ".join(n for _, n in M) + " |", "|---|" + "---|" * len(M)]
o.append("| 명령/설계 속도 | " + " | ".join(f"{B[k]['walk_cmd'][0]} m/s" for k, _ in M) + " |")
o.append("| 실제 평균 속도 | " + " | ".join(f"{B[k]['robustness']['nominal']['vx']:.2f} m/s" for k, _ in M) + " |")
N = dict(nominal="기본", friction_0p5="마찰 0.5", friction_0p25="마찰 0.25", payload_3kg="몸통 +3 kg", gain_x0p8="관절 강성 -20%",
         gain_x1p2="관절 강성 +20%", latency_20ms="지연 20 ms", latency_40ms="지연 40 ms", latency_60ms="지연 60 ms",
         latency_100ms="지연 100 ms", sensor_noise="센서 노이즈")
for c, n in N.items():
    o.append(f"| {n} | " + " | ".join(pct(B[k]["robustness"][c]["success"]) for k, _ in M) + " |")
for c, n in dict(forward="앞으로", backward="뒤로", lateral="옆으로").items():
    o.append(f"| {n} 밀기 한계 (0.1초, 80% 이상 생존) | " + " | ".join(
        (f"{B[k]['push'][c]['max_N_80pct']} N" if B[k]["push"][c]["max_N_80pct"] else "20 N 미만") for k, _ in M) + " |")
o += ["", "**표 2. 속도 명령 추종 (명령 → 실제 평균, 시드 10개)**", "", "| 명령 (vx, vy, 회전) | " +
      " | ".join(n for k, n in M if B[k]["tracking"]) + " |", "|---|" + "---|" * sum(bool(B[k]["tracking"]) for k, _ in M)]
for c in B["official"]["tracking"]:
    row = []
    for k, _ in M:
        if B[k]["tracking"]:
            r = B[k]["tracking"][c]
            row.append(f"{r['vx']:+.2f}, {r['vy']:+.2f}, {r['wz']:+.2f}" + ("" if r["success"] == 1 else f" (생존 {pct(r['success'])})"))
    o.append(f"| {c} | " + " | ".join(row) + " |")
o += ["", "**표 3. 모터 부하 (무릎 한계: 112 Nm, 12.57 rad/s)**", "", "| 방식 | 무릎 최대 토크 | 무릎 최대 속도 | 토크·속도 한계를 넘은 시간 (가장 나쁜 관절) |", "|---|---|---|---|"]
for k, r in L.items():
    o.append(f"| {k} m/s | {r['knee_pitch']['peak_Nm']} Nm | {r['knee_pitch']['peak_rad_s']} rad/s | {max(j['over_envelope_pct'] for j in r.values()):.1f}% |")
S = {k: json.load(open(f"{R}/results/stability_{k}.json")) for k in ("causes", "matched")}
f = lambda r: "넘어짐" if r["sway"] is None else f"{r['sway']:.2f}°" + (f" (생존 {pct(r['min_success'])})" if r["min_success"] < 1 else "")
t = ["**표 4. 같은 실제 속도(0.4 m/s)로 걸을 때의 몸통 흔들림 (실물 오차 포함, 시드 10개)**", "",
     "| 제어 지연 | 공식 정책 | 추가 학습 정책 | 변화 |", "|---|---|---|---|"]
for ms in (0, 20, 40, 60, 80, 100):
    x, y = (S["matched"][n][f"at_0.4mps {ms}ms"] for n in ("official", "finetuned"))
    t.append(f"| {ms} ms | {f(x)} | {f(y)} | " + (f"{100 * (y['sway'] / x['sway'] - 1):+.0f}% |" if x["sway"] else "- |"))
N2 = {**N, "nominal": "기본", "latency_80ms": "지연 80 ms", "zero_err_1deg": "관절 영점 오차 1°", "zero_err_3deg": "관절 영점 오차 3°",
      "imu_tilt_2deg": "IMU 기울기 오차 2°", "weak_joints_0p7": "관절 강성 -30%", "slippery_0p25": "미끄러운 바닥 (마찰 0.25)",
      "soft_floor": "푹신한 바닥", "uneven_1cm": "울퉁불퉁 1 cm (학습에 없음)", "uneven_2cm": "울퉁불퉁 2 cm (학습에 없음)",
      "downhill_4deg": "내리막 4° (학습에 없음)", "uphill_4deg": "오르막 4° (학습에 없음)", "realistic": "실물 오차 종합 (지연 30 ms 포함)"}
t += ["", "**표 5. 조건별 몸통 흔들림 (명령 0.5 m/s, 공식·추가 학습 시드 20개, 나머지 10개)**", "",
      "| 조건 | 공식 정책 | 추가 학습 정책 | 자체 PPO | CPG |", "|---|---|---|---|---|"]
for c in S["causes"]["official"]:
    g = lambda r: "넘어짐" if not r["success"] else f"{r['sway']:.2f}°" + (f" (생존 {pct(r['success'])})" if r["success"] < 1 else "")
    t.append(f"| {N2[c]} | " + " | ".join(g(S["causes"][n][c]) for n in ("official", "finetuned", "ppo", "cpg")) + " |")
p = f"{R}/REPORT.md"
s = open(p).read()
s = re.sub(r"(<!-- STAB -->).*(<!-- /STAB -->)", lambda m: m[1] + "\n" + "\n".join(t) + "\n" + m[2], s, flags=re.S)
s = re.sub(r"(<!-- TABLES -->).*(<!-- /TABLES -->)", lambda m: m[1] + "\n" + "\n".join(o) + "\n" + m[2], s, flags=re.S)
open(p, "w").write(s)
print("\n".join(o + t))
