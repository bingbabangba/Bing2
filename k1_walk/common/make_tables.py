"""Fill the <!-- TABLES --> section of REPORT.md from results/*.json."""
import json, os, re
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
M = [("official", "공식 RL"), ("ppo", "자체 PPO"), ("cpg", "CPG"), ("zmp", "ZMP")]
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
p = f"{R}/REPORT.md"
s = open(p).read()
s = re.sub(r"(<!-- TABLES -->).*(<!-- /TABLES -->)", lambda m: m[1] + "\n" + "\n".join(o) + "\n" + m[2], s, flags=re.S)
open(p, "w").write(s)
print("\n".join(o))
