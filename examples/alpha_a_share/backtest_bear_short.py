"""
熊市短线三套近似回测（只用日线，不做基本面和题材识别）。

5 超跌反弹
  5 日或 10 日跌幅 ≤ -20%，RSI14 < 20，且当日出现缩量止跌 / 长下影 / 放量反包
  收盘买入，单笔 ≤ 总资金 10%，最多 3 笔
  止损：信号日最低价；目标：收盘回到 MA20 或前 20 日高点；最多拿 10 日

6 龙头首阴反包（近似）
  近 10 日有过涨停；当日首次大跌（≤ -7% 或跌停），当天不买
  次日收阳且收盘高于首阴开盘价，收盘买入，单笔 ≤ 10%
  止损：反包日最低价；最多拿 5 日；若仍在 MA20 下则回到 MA20 兑现

8 强势抱团（近似）
  收盘 > MA20 > MA60，收盘创 20 日新高，成交量 > 20 日均量
  按 20 日涨幅取最多 5 只，等权
  收盘跌破 MA20 卖出；当日 20 日涨幅第一的股票跌幅 ≤ -5%，全部卖出

用法：
  .venv/bin/python examples/alpha_a_share/backtest_bear_short.py
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np
import polars as pl

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

from stock_universe import STOCK_LIST

DAILY_DIR = os.path.join(PROJECT_DIR, "alpha_data", "daily")
CAPITAL = 200_000.0
BUY_FEE = 0.0003
SELL_FEE = 0.0008
MAX_POS_5 = 3
POS_FRAC = 0.10
END = "2026-12-21"


def limit_pct(code: str) -> float:
    if code.startswith(("300", "301", "688")):
        return 0.195
    if code.startswith(("8", "4", "920")):
        return 0.295
    return 0.095


def rsi14(close: np.ndarray) -> np.ndarray:
    out = np.full(len(close), np.nan)
    if len(close) < 15:
        return out
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    ag = gain[:14].mean()
    al = loss[:14].mean()
    out[14] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    for i in range(14, len(delta)):
        ag = (ag * 13 + gain[i]) / 14
        al = (al * 13 + loss[i]) / 14
        out[i + 1] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return out


def ma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    c = np.cumsum(x, dtype=float)
    out[n - 1 :] = (c[n - 1 :] - np.concatenate(([0.0], c[:-n]))) / n
    return out


@dataclass
class Book:
    cash: float = CAPITAL
    pos: dict = field(default_factory=dict)  # vt -> dict
    trades: list = field(default_factory=list)
    equity: list = field(default_factory=list)

    def value(self, px: dict[str, float]) -> float:
        v = self.cash
        for vt, p in self.pos.items():
            v += p["shares"] * px.get(vt, p["cost"])
        return v


def load_universe() -> dict[str, dict]:
    out = {}
    for code, exch, name in STOCK_LIST:
        vt = f"{code}.{exch}"
        path = os.path.join(DAILY_DIR, f"{vt}.parquet")
        if not os.path.exists(path):
            continue
        df = pl.read_parquet(path).sort("datetime")
        if df.height < 40:
            continue
        dates = [str(x)[:10] for x in df["datetime"].to_list()]
        o = np.array(df["open"].to_list(), float)
        h = np.array(df["high"].to_list(), float)
        l = np.array(df["low"].to_list(), float)
        c = np.array(df["close"].to_list(), float)
        v = np.array(df["volume"].to_list(), float)
        out[vt] = {
            "name": name,
            "code": code,
            "dates": dates,
            "idx": {d: i for i, d in enumerate(dates)},
            "o": o,
            "h": h,
            "l": l,
            "c": c,
            "v": v,
            "ma20": ma(c, 20),
            "ma60": ma(c, 60),
            "vma20": ma(v, 20),
            "rsi": rsi14(c),
            "lim": limit_pct(code),
        }
    return out


def calendar(uni: dict, start: str, end: str) -> list[str]:
    days = set()
    for s in uni.values():
        for d in s["dates"]:
            if start <= d <= end:
                days.add(d)
    return sorted(days)


def px_on(s: dict, day: str) -> float | None:
    i = s["idx"].get(day)
    if i is None:
        return None
    return float(s["c"][i])


def mark_prices(uni: dict, day: str, book: Book) -> dict[str, float]:
    px = {}
    for vt, p in book.pos.items():
        s = uni[vt]
        i = s["idx"].get(day)
        if i is None:
            # 用不超过当日的最后收盘
            prev = [d for d in s["dates"] if d <= day]
            px[vt] = float(s["c"][s["idx"][prev[-1]]]) if prev else p["cost"]
        else:
            px[vt] = float(s["c"][i])
    return px


def sell(book: Book, vt: str, price: float, day: str, reason: str) -> None:
    p = book.pos.pop(vt)
    proceeds = p["shares"] * price * (1 - SELL_FEE)
    book.cash += proceeds
    book.trades.append(
        {
            "day": day,
            "vt": vt,
            "side": "卖",
            "price": price,
            "shares": p["shares"],
            "reason": reason,
            "pnl": proceeds - p["cost_cash"],
        }
    )


def try_buy(book: Book, vt: str, price: float, day: str, reason: str, stop: float, extra: dict) -> bool:
    if vt in book.pos or price <= 0:
        return False
    equity = book.cash + sum(p["shares"] * p["cost"] for p in book.pos.values())
    budget = min(equity * POS_FRAC, book.cash)
    if budget < 1000:
        return False
    shares = int(budget / price / 100) * 100
    if shares < 100:
        return False
    cost_cash = shares * price * (1 + BUY_FEE)
    if cost_cash > book.cash:
        return False
    book.cash -= cost_cash
    book.pos[vt] = {
        "shares": shares,
        "cost": price,
        "cost_cash": cost_cash,
        "stop": stop,
        "entry": day,
        "hold": 0,
        **extra,
    }
    book.trades.append(
        {"day": day, "vt": vt, "side": "买", "price": price, "shares": shares, "reason": reason, "pnl": 0.0}
    )
    return True


def manage_stops(book: Book, uni: dict, day: str, max_hold: int, target_fn) -> None:
    for vt in list(book.pos):
        s = uni[vt]
        i = s["idx"].get(day)
        if i is None:
            continue
        p = book.pos[vt]
        if p["entry"] == day:
            continue  # T+1
        p["hold"] += 1
        o, h, l, c = s["o"][i], s["h"][i], s["l"][i], s["c"][i]
        if l <= p["stop"]:
            fill = o if o < p["stop"] else p["stop"]
            sell(book, vt, float(fill), day, "止损")
            continue
        why = target_fn(s, i, p, c)
        if why:
            sell(book, vt, float(c), day, why)
            continue
        if p["hold"] >= max_hold:
            sell(book, vt, float(c), day, f"满{max_hold}日")


def signal_5(s: dict, i: int) -> str | None:
    if i < 20 or np.isnan(s["rsi"][i]) or np.isnan(s["vma20"][i]):
        return None
    c, o, h, l, v = s["c"], s["o"], s["h"], s["l"], s["v"]
    r5 = c[i] / c[i - 5] - 1 if c[i - 5] > 0 else 0
    r10 = c[i] / c[i - 10] - 1 if i >= 10 and c[i - 10] > 0 else 0
    if not (r5 <= -0.20 or r10 <= -0.20):
        return None
    if s["rsi"][i] >= 20:
        return None
    body = abs(c[i] - o[i])
    lower = min(o[i], c[i]) - l[i]
    rng = h[i] - l[i]
    shrink = v[i] < 0.7 * s["vma20"][i] and c[i] >= c[i - 1]
    long_shadow = rng > 0 and lower >= 2 * max(body, 1e-9) and lower >= 0.5 * rng
    engulf = (
        v[i] > s["vma20"][i]
        and c[i] > o[i]
        and c[i] > c[i - 1]
        and c[i] >= o[i - 1]
        and c[i - 1] < o[i - 1]
    )
    if shrink:
        return "缩量止跌"
    if long_shadow:
        return "长下影"
    if engulf:
        return "放量反包"
    return None


def target_5(s, i, p, c) -> str | None:
    ma20 = s["ma20"][i]
    if not np.isnan(ma20) and c >= ma20:
        return "回到MA20"
    # 前 20 日高点（不含信号日之后，用入场前平台：入场日之前 20 日最高收盘）
    if c >= p["platform"]:
        return "回到前平台"
    return None


def run_5(uni: dict, start: str, end: str) -> Book:
    book = Book()
    pending_watch = {}  # unused
    days = calendar(uni, start, end)
    for day in days:
        manage_stops(book, uni, day, 10, target_5)
        if len(book.pos) < MAX_POS_5:
            cands = []
            for vt, s in uni.items():
                i = s["idx"].get(day)
                if i is None or vt in book.pos:
                    continue
                why = signal_5(s, i)
                if why:
                    # 平台：信号日前 20 日最高收盘
                    plat = float(np.max(s["c"][i - 20 : i]))
                    cands.append((s["rsi"][i], vt, why, float(s["c"][i]), float(s["l"][i]), plat))
            cands.sort()
            for _, vt, why, price, stop, plat in cands:
                if len(book.pos) >= MAX_POS_5:
                    break
                try_buy(book, vt, price, day, why, stop, {"platform": plat})
        book.equity.append(book.value(mark_prices(uni, day, book)))
    # 期末平仓，便于统计
    if days:
        last = days[-1]
        for vt in list(book.pos):
            px = mark_prices(uni, last, book)[vt]
            sell(book, vt, px, last, "期末平仓")
        book.equity[-1] = book.cash
    return book


def run_6(uni: dict, start: str, end: str) -> Book:
    book = Book()
    watch: dict[str, dict] = {}  # vt -> first yin info, valid next session only
    days = calendar(uni, start, end)
    for day in days:
        def target_6(s, i, p, c):
            ma20 = s["ma20"][i]
            if not np.isnan(ma20) and p.get("below_ma") and c >= ma20:
                return "回到MA20"
            return None

        manage_stops(book, uni, day, 5, target_6)

        # 先处理昨日首阴的次日确认
        for vt, info in list(watch.items()):
            s = uni[vt]
            i = s["idx"].get(day)
            if i is None:
                continue
            # 必须是首阴的下一根K线
            if i != info["i"] + 1:
                watch.pop(vt, None)
                continue
            c, o = s["c"][i], s["o"][i]
            if c > o and c > info["open"] and vt not in book.pos and len(book.pos) < MAX_POS_5:
                ma20 = s["ma20"][i]
                try_buy(
                    book,
                    vt,
                    float(c),
                    day,
                    "首阴次日反包",
                    float(s["l"][i]),
                    {"below_ma": bool(not np.isnan(ma20) and c < ma20)},
                )
            watch.pop(vt, None)

        # 再识别今日首阴，留给下一交易日
        for vt, s in uni.items():
            i = s["idx"].get(day)
            if i is None or i < 11:
                continue
            lim = s["lim"]
            ret = s["c"][i] / s["c"][i - 1] - 1
            big_down = ret <= -0.07 or ret <= -(lim - 0.005)
            if not big_down:
                continue
            # 近 10 日（不含今日）有涨停
            had_limit = False
            for k in range(i - 10, i):
                if s["c"][k - 1] > 0 and s["c"][k] / s["c"][k - 1] - 1 >= lim - 0.005:
                    had_limit = True
                    break
            if not had_limit:
                continue
            # 首次：这 10 日里今日之前没有同类大跌
            prior_big = False
            for k in range(i - 10, i):
                rk = s["c"][k] / s["c"][k - 1] - 1
                if rk <= -0.07 or rk <= -(lim - 0.005):
                    prior_big = True
                    break
            if prior_big:
                continue
            watch[vt] = {"i": i, "open": float(s["o"][i])}

        book.equity.append(book.value(mark_prices(uni, day, book)))

    if days:
        last = days[-1]
        for vt in list(book.pos):
            sell(book, vt, mark_prices(uni, last, book)[vt], last, "期末平仓")
        book.equity[-1] = book.cash
    return book


def run_8(uni: dict, start: str, end: str) -> Book:
    book = Book()
    days = calendar(uni, start, end)
    for day in days:
        # 先卖
        snapshot = []
        for vt, s in uni.items():
            i = s["idx"].get(day)
            if i is None or i < 60 or np.isnan(s["ma60"][i]) or np.isnan(s["vma20"][i]):
                continue
            ret20 = s["c"][i] / s["c"][i - 20] - 1 if s["c"][i - 20] > 0 else -9
            day_ret = s["c"][i] / s["c"][i - 1] - 1 if s["c"][i - 1] > 0 else 0
            snapshot.append((ret20, vt, i, day_ret))
        snapshot.sort(reverse=True)
        leader_dump = bool(snapshot) and snapshot[0][3] <= -0.05

        for vt in list(book.pos):
            s = uni[vt]
            i = s["idx"].get(day)
            if i is None:
                continue
            if book.pos[vt]["entry"] == day:
                continue
            if leader_dump:
                sell(book, vt, float(s["c"][i]), day, "领涨股大跌清仓")
            elif s["c"][i] < s["ma20"][i]:
                sell(book, vt, float(s["c"][i]), day, "跌破MA20")

        if not leader_dump:
            held = set(book.pos)
            for ret20, vt, i, day_ret in snapshot:
                if len(book.pos) >= 5:
                    break
                if vt in held:
                    continue
                s = uni[vt]
                c = s["c"][i]
                if not (c > s["ma20"][i] > s["ma60"][i]):
                    continue
                if c < np.max(s["c"][i - 19 : i + 1]) - 1e-12:
                    continue
                if s["v"][i] <= s["vma20"][i]:
                    continue
                # 等权：剩余名额分剩余现金，但单票不超过... 这里按总权益/5
                equity = book.value(mark_prices(uni, day, book))
                budget = min(equity / 5, book.cash)
                price = float(c)
                shares = int(budget / price / 100) * 100
                if shares < 100:
                    continue
                cost_cash = shares * price * (1 + BUY_FEE)
                if cost_cash > book.cash:
                    continue
                book.cash -= cost_cash
                book.pos[vt] = {
                    "shares": shares,
                    "cost": price,
                    "cost_cash": cost_cash,
                    "stop": 0.0,
                    "entry": day,
                    "hold": 0,
                }
                book.trades.append(
                    {
                        "day": day,
                        "vt": vt,
                        "side": "买",
                        "price": price,
                        "shares": shares,
                        "reason": "多头放量新高",
                        "pnl": 0.0,
                    }
                )
        book.equity.append(book.value(mark_prices(uni, day, book)))

    if days:
        last = days[-1]
        for vt in list(book.pos):
            sell(book, vt, mark_prices(uni, last, book)[vt], last, "期末平仓")
        book.equity[-1] = book.cash
    return book


def summarize(name: str, book: Book, uni: dict) -> None:
    buys = [t for t in book.trades if t["side"] == "买"]
    sells = [t for t in book.trades if t["side"] == "卖"]
    pnls = [t["pnl"] for t in sells]
    wins = sum(1 for x in pnls if x > 0)
    eq = book.equity or [CAPITAL]
    peak = eq[0]
    dd = 0.0
    for v in eq:
        peak = max(peak, v)
        dd = min(dd, v / peak - 1 if peak else 0)
    ret = eq[-1] / CAPITAL - 1
    print(
        f"  {name}  收益 {ret*100:.2f}%  回撤 {dd*100:.2f}%  "
        f"买 {len(buys)} 卖 {len(sells)}  胜 {wins}/{len(sells)}  "
        f"期末 {eq[-1]:,.0f}"
    )
    # 卖出原因
    reasons: dict[str, int] = {}
    for t in sells:
        reasons[t["reason"]] = reasons.get(t["reason"], 0) + 1
    if reasons:
        txt = "  ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1]))
        print(f"    卖出: {txt}")
    # 列出全部成交，短区间看得完；长区间只列前几笔
    show = book.trades if len(book.trades) <= 24 else book.trades[:8]
    for t in show:
        nm = uni.get(t["vt"], {}).get("name", t["vt"])
        extra = f"  盈亏 {t['pnl']:,.0f}" if t["side"] == "卖" else ""
        print(
            f"    {t['day']} {t['side']} {nm} {t['vt']} {t['shares']}股 @{t['price']:.2f} {t['reason']}{extra}"
        )
    if len(book.trades) > 24:
        print(f"    … 其余 {len(book.trades) - 8} 笔省略")


def main() -> None:
    print("加载日线 …")
    uni = load_universe()
    print(f"  股票 {len(uni)} 只")
    windows = [
        ("本轮空头排列", "2026-09-16", END),
        ("2023-07 以来", "2023-07-01", END),
    ]
    runners = [("5 超跌反弹", run_5), ("6 首阴反包", run_6), ("8 强势抱团", run_8)]
    for label, start, end in windows:
        print("=" * 72)
        print(f"{label}  {start} ~ {end}")
        for name, fn in runners:
            book = fn(uni, start, end)
            summarize(name, book, uni)


if __name__ == "__main__":
    main()
