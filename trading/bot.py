"""규칙 기반 ETF 추세추종 봇 (한국투자증권 Open API).

하루 한 번, 장 마감 전(예: 15:00 KST)에 실행하는 것을 전제로 한다.
  python bot.py            # config.toml 의 mode 로 1회 실행
  python bot.py --selftest # 네트워크 없이 전략·리스크 로직만 점검

외부 패키지 없이 파이썬 3.11+ 표준 라이브러리만 사용한다.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import sys
import tomllib
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
KST = dt.timezone(dt.timedelta(hours=9))
BASE_URL = {
    "live": "https://openapi.koreainvestment.com:9443",
    "mock": "https://openapivts.koreainvestment.com:29443",
}


# ───────────────────────── 설정 ─────────────────────────
def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def load_config() -> dict:
    path = HERE / "config.toml"
    if not path.exists():
        sys.exit("config.toml 이 없습니다. config.example.toml 을 복사해 만드세요.")
    return tomllib.loads(path.read_text(encoding="utf-8"))


# ───────────────────────── 지표·전략 ─────────────────────────
@dataclass
class Bar:
    date: str
    open: float
    high: float
    low: float
    close: float


def sma(values: list[float], n: int) -> float | None:
    return sum(values[-n:]) / n if len(values) >= n else None


def atr(bars: list[Bar], n: int) -> float | None:
    if len(bars) < n + 1:
        return None
    trs = [
        max(b.high - b.low, abs(b.high - p.close), abs(b.low - p.close))
        for p, b in zip(bars[-n - 1:-1], bars[-n:])
    ]
    return sum(trs) / n


def signal(bars: list[Bar], cfg: dict) -> dict | None:
    """오래된 → 최신 순서의 일봉으로 신호 계산."""
    s = cfg["strategy"]
    closes = [b.close for b in bars]
    fast, slow, a = sma(closes, s["fast_ma"]), sma(closes, s["slow_ma"]), atr(bars, s["atr_period"])
    if fast is None or slow is None or a is None:
        return None
    close = closes[-1]
    return {
        "close": close,
        "fast": fast,
        "slow": slow,
        "atr": a,
        "entry": close > fast > slow,   # 상승 추세 정렬
        "trend_broken": fast < slow,    # 추세 이탈
    }


def position_size(price: float, atr_val: float, cfg: dict, budget_left: float) -> int:
    r = cfg["risk"]
    risk_amt = r["risk_capital_krw"] * r["max_loss_per_trade_pct"] / 100
    stop_dist = atr_val * cfg["strategy"]["stop_atr_mult"]
    if stop_dist <= 0 or price <= 0:
        return 0
    per_slot = r["risk_capital_krw"] / r["max_positions"]
    by_risk = math.floor(risk_amt / stop_dist)
    by_cash = math.floor(min(per_slot, budget_left) / price)
    return max(0, min(by_risk, by_cash))


# ───────────────────────── 상태·기록 ─────────────────────────
def load_state() -> dict:
    p = HERE / "state.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"positions": {}, "realized_pnl": 0.0, "daily": {}}


def save_state(st: dict) -> None:
    (HERE / "state.json").write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def journal(row: dict) -> None:
    p = HERE / "journal.csv"
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["time", "mode", "action", "symbol", "qty", "price", "stop", "pnl", "note"])
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in w.fieldnames})


# ───────────────────────── 한국투자증권 API ─────────────────────────
class KIS:
    def __init__(self, cfg: dict, server: str):
        self.cfg, self.server = cfg, server
        self.base = BASE_URL[server]
        self.key = os.environ.get("KIS_APP_KEY", "")
        self.secret = os.environ.get("KIS_APP_SECRET", "")
        if not self.key or not self.secret:
            sys.exit(".env 에 KIS_APP_KEY / KIS_APP_SECRET 을 넣으세요.")
        self.token = self._token()

    def _req(self, method: str, path: str, headers: dict | None = None, params: dict | None = None, body: dict | None = None) -> dict:
        url = self.base + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        data = json.dumps(body).encode() if body is not None else None
        h = {"content-type": "application/json; charset=utf-8", **(headers or {})}
        req = urllib.request.Request(url, data=data, headers=h, method=method)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode())

    def _token(self) -> str:
        cache = HERE / "token.json"
        if cache.exists():
            c = json.loads(cache.read_text())
            if c.get("server") == self.server and c["expires"] > dt.datetime.now(KST).timestamp() + 600:
                return c["token"]
        r = self._req("POST", "/oauth2/tokenP", body={"grant_type": "client_credentials", "appkey": self.key, "appsecret": self.secret})
        cache.write_text(json.dumps({"server": self.server, "token": r["access_token"], "expires": dt.datetime.now(KST).timestamp() + int(r.get("expires_in", 86400))}))
        return r["access_token"]

    def _h(self, tr_id: str) -> dict:
        return {"authorization": f"Bearer {self.token}", "appkey": self.key, "appsecret": self.secret, "tr_id": tr_id, "custtype": "P"}

    def daily_bars(self, symbol: str, days: int = 150) -> list[Bar]:
        end = dt.datetime.now(KST).date()
        start = end - dt.timedelta(days=days)
        r = self._req("GET", "/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice", self._h("FHKST03010100"), {
            "FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol,
            "FID_INPUT_DATE_1": start.strftime("%Y%m%d"), "FID_INPUT_DATE_2": end.strftime("%Y%m%d"),
            "FID_PERIOD_DIV_CODE": "D", "FID_ORG_ADJ_PRC": "0",
        })
        rows = [x for x in r.get("output2", []) if x.get("stck_bsop_date")]
        bars = [Bar(x["stck_bsop_date"], float(x["stck_oprc"]), float(x["stck_hgpr"]), float(x["stck_lwpr"]), float(x["stck_clpr"])) for x in rows]
        return sorted(bars, key=lambda b: b.date)

    def order(self, side: str, symbol: str, qty: int) -> dict:
        k = self.cfg["kis"]
        tr = k[f"tr_{side}_{self.server}"]
        body = {"CANO": k["account_no"], "ACNT_PRDT_CD": k["account_prod"], "PDNO": symbol,
                "ORD_DVSN": "01", "ORD_QTY": str(qty), "ORD_UNPR": "0"}  # 01 = 시장가
        r = self._req("POST", "/uapi/domestic-stock/v1/trading/order-cash", self._h(tr), body=body)
        if r.get("rt_cd") != "0":
            raise RuntimeError(f"주문 실패: {r.get('msg_cd')} {r.get('msg1')}")
        return r


# ───────────────────────── 1회 실행 ─────────────────────────
def run(cfg: dict, get_bars, place_order, mode: str, today: str) -> list[str]:
    """get_bars(symbol) -> list[Bar], place_order(side, symbol, qty). 로그 문자열 목록 반환."""
    log: list[str] = []
    r = cfg["risk"]
    if (HERE / "kill.flag").exists():
        return ["kill.flag 존재: 봇 정지 상태. 회고 후 운영자가 직접 삭제해야 재개."]
    st = load_state()
    day = st["daily"].setdefault(today, {"realized": 0.0})
    cap = r["risk_capital_krw"]

    # 1) 보유 포지션 관리
    unrealized = 0.0
    for sym, pos in list(st["positions"].items()):
        sig = signal(get_bars(sym), cfg)
        if sig is None:
            log.append(f"{sym}: 데이터 부족, 유지")
            continue
        price = sig["close"]
        pos["stop"] = max(pos["stop"], price - sig["atr"] * cfg["strategy"]["stop_atr_mult"])
        if price <= pos["stop"] or sig["trend_broken"]:
            place_order("sell", sym, pos["qty"])
            pnl = (price - pos["entry"]) * pos["qty"]
            st["realized_pnl"] += pnl
            day["realized"] += pnl
            del st["positions"][sym]
            reason = "손절/트레일링" if price <= pos["stop"] else "추세 이탈"
            journal({"time": today, "mode": mode, "action": "SELL", "symbol": sym, "qty": pos["qty"], "price": price, "pnl": round(pnl), "note": reason})
            log.append(f"{sym}: 매도 {pos['qty']}주 @{price:,.0f} ({reason}, 손익 {pnl:+,.0f})")
        else:
            unrealized += (price - pos["entry"]) * pos["qty"]
            log.append(f"{sym}: 보유 유지, 손절가 {pos['stop']:,.0f}")

    # 2) 손실 한도
    total = st["realized_pnl"] + unrealized
    if cap > 0 and -total >= cap * r["kill_switch_drawdown_pct"] / 100:
        (HERE / "kill.flag").write_text(f"{today} 누적손익 {total:,.0f}")
        save_state(st)
        return log + [f"⛔ 누적 손실 {total:,.0f}원: kill switch 작동. 신규 매매 중단."]
    if cap > 0 and -day["realized"] >= cap * r["max_daily_loss_pct"] / 100:
        save_state(st)
        return log + ["오늘 손실 한도 도달: 신규 매수 없음."]

    # 3) 신규 진입
    invested = sum(p["entry"] * p["qty"] for p in st["positions"].values())
    budget_left = cap + min(0.0, st["realized_pnl"]) - invested   # 손실은 차감, 이익은 재투입 안 함
    for sym in cfg["strategy"]["universe"]:
        if sym in st["positions"] or len(st["positions"]) >= r["max_positions"] or cap <= 0:
            continue
        sig = signal(get_bars(sym), cfg)
        if not sig or not sig["entry"]:
            continue
        qty = position_size(sig["close"], sig["atr"], cfg, budget_left)
        if qty <= 0:
            log.append(f"{sym}: 진입 신호지만 수량 0 (예산 부족)")
            continue
        place_order("buy", sym, qty)
        stop = sig["close"] - sig["atr"] * cfg["strategy"]["stop_atr_mult"]
        st["positions"][sym] = {"qty": qty, "entry": sig["close"], "stop": stop, "opened": today}
        budget_left -= qty * sig["close"]
        journal({"time": today, "mode": mode, "action": "BUY", "symbol": sym, "qty": qty, "price": sig["close"], "stop": round(stop), "note": "추세 진입"})
        log.append(f"{sym}: 매수 {qty}주 @{sig['close']:,.0f}, 손절가 {stop:,.0f}")

    save_state(st)
    log.append(f"누적 실현손익 {st['realized_pnl']:+,.0f} / 평가손익 {unrealized:+,.0f} / 남은 예산 {budget_left:,.0f}")
    return log


def selftest() -> None:
    import random
    import tempfile

    global HERE
    HERE = Path(tempfile.mkdtemp())
    random.seed(1)
    cfg = {
        "risk": {"risk_capital_krw": 1_000_000, "max_loss_per_trade_pct": 2.0, "max_daily_loss_pct": 5.0, "kill_switch_drawdown_pct": 30, "max_positions": 3},
        "strategy": {"universe": ["UP", "DOWN"], "fast_ma": 20, "slow_ma": 60, "atr_period": 14, "stop_atr_mult": 2.0},
    }

    def series(drift: float, n: int = 120) -> list[Bar]:
        p, out = 10_000.0, []
        for i in range(n):
            o = p
            p = max(100.0, p * (1 + drift + random.uniform(-0.01, 0.01)))
            out.append(Bar(f"d{i:03d}", o, max(o, p) * 1.003, min(o, p) * 0.997, p))
        return out

    data = {"UP": series(0.004), "DOWN": series(-0.004)}
    orders = []
    out = run(cfg, lambda s: data[s], lambda side, s, q: orders.append((side, s, q)), "dry", "day1")
    assert orders and orders[0][0] == "buy" and orders[0][1] == "UP", orders
    assert all(s != "DOWN" for _, s, _ in orders), "하락 종목은 매수하면 안 됨"
    qty = orders[0][2]
    sig = signal(data["UP"], cfg)
    assert qty * sig["atr"] * 2 <= 20_000 + 1, "1회 손실 한도 초과"
    assert qty * sig["close"] <= 1_000_000 / 3 + 1, "슬롯 예산 초과"
    # 급락 → 손절 매도
    crash = data["UP"] + [Bar("crash", 1, 1, 1, data["UP"][-1].close * 0.85)]
    data["UP"] = crash
    out2 = run(cfg, lambda s: data[s], lambda side, s, q: orders.append((side, s, q)), "dry", "day2")
    assert orders[-1][0] == "sell", out2
    print("selftest OK")
    print("\n".join(out + out2))


def main() -> None:
    if "--selftest" in sys.argv:
        return selftest()
    load_env(HERE / ".env")
    cfg = load_config()
    mode = cfg["mode"]["run"]
    if mode not in ("dry", "mock", "live"):
        sys.exit("mode.run 은 dry / mock / live 중 하나여야 합니다.")
    server = "live" if mode == "live" else "mock"
    kis = KIS(cfg, server)

    def place(side: str, sym: str, qty: int) -> None:
        if mode == "dry":
            return
        kis.order(side, sym, qty)

    today = dt.datetime.now(KST).strftime("%Y-%m-%d")
    for line in run(cfg, kis.daily_bars, place, mode, today):
        print(f"[{mode}] {line}")


if __name__ == "__main__":
    main()
