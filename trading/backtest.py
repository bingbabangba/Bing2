"""일봉 CSV로 전략을 백테스트한다.

  python backtest.py 069500.csv [229200.csv ...]

CSV 형식: date,open,high,low,close (오래된 날짜부터, 헤더 포함)
데이터는 증권사 HTS/MTS 내보내기나 KIS API로 받아 저장하세요.
종목마다 독립적으로 테스트하며, 위험 자본은 config.toml(없으면 기본 100만 원)을 따른다.
"""
import csv
import sys
import tomllib
from pathlib import Path

from bot import Bar, position_size, signal

HERE = Path(__file__).parent
FEE = 0.00015 + 0.0002  # 왕복 수수료·슬리피지 근사 (편도 비율)


def load_cfg() -> dict:
    p = HERE / "config.toml"
    cfg = tomllib.loads((p if p.exists() else HERE / "config.example.toml").read_text(encoding="utf-8"))
    if cfg["risk"]["risk_capital_krw"] <= 0:
        cfg["risk"]["risk_capital_krw"] = 1_000_000
    return cfg


def run(path: str, cfg: dict) -> dict:
    with open(path, encoding="utf-8") as f:
        bars = [Bar(r["date"], float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])) for r in csv.DictReader(f)]
    pos, trades, equity, peak, mdd = None, [], 0.0, 0.0, 0.0
    mult = cfg["strategy"]["stop_atr_mult"]
    for i in range(cfg["strategy"]["slow_ma"] + 1, len(bars) + 1):
        sig = signal(bars[:i], cfg)
        if sig is None:
            continue
        px = sig["close"]
        if pos:
            pos["stop"] = max(pos["stop"], px - sig["atr"] * mult)
            if px <= pos["stop"] or sig["trend_broken"]:
                pnl = (px * (1 - FEE) - pos["entry"] * (1 + FEE)) * pos["qty"]
                trades.append(pnl)
                equity += pnl
                pos = None
        elif sig["entry"]:
            qty = position_size(px, sig["atr"], cfg, cfg["risk"]["risk_capital_krw"])
            if qty > 0:
                pos = {"entry": px, "qty": qty, "stop": px - sig["atr"] * mult}
        peak = max(peak, equity)
        mdd = max(mdd, peak - equity)
    wins = [t for t in trades if t > 0]
    return {
        "file": path, "trades": len(trades), "win_rate": len(wins) / len(trades) if trades else 0,
        "total_pnl": equity, "avg_pnl": equity / len(trades) if trades else 0, "max_drawdown": mdd,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cfg = load_cfg()
    cap = cfg["risk"]["risk_capital_krw"]
    total_trades = 0
    for p in sys.argv[1:]:
        r = run(p, cfg)
        total_trades += r["trades"]
        print(f"{r['file']}: 거래 {r['trades']}회, 승률 {r['win_rate']:.0%}, 총손익 {r['total_pnl']:+,.0f}원 "
              f"({r['total_pnl']/cap:+.1%}), 거래당 평균 {r['avg_pnl']:+,.0f}원, 최대 낙폭 {r['max_drawdown']:,.0f}원")
    print(f"\n총 거래 {total_trades}회 — 30회 미만이면 판단 보류. 거래당 평균이 +이고 최대 낙폭이 위험 자본의 30% 미만일 때만 mock 단계로.")
