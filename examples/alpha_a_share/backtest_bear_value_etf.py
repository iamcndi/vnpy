"""
第 10 套近似回测：估值低分位时分批买宽基 / 行业 ETF。

规则（与现有基金定投同一估值口径）：
  指数滚动市盈率的近 5 年分位 ≤ 20% 时，该 ETF 进入可买区
  半导体没有稳定行业 PE，改用自身收盘价近 5 年分位，结果里标明 price
  每只 ETF 平分资金，最多分 4 批；首次进入低分位买第 1 批，之后每个月末若仍 ≤ 20% 再买 1 批
  分位回到 20% 以上只暂停加仓，不卖出；拿到区间结束
  单边费用 0.05%，ETF 按 100 份一手

用法：
  .venv/bin/python examples/alpha_a_share/backtest_bear_value_etf.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date, datetime

import numpy as np
import polars as pl

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

ALPHA_LAB_PATH = os.path.join(PROJECT_DIR, "alpha_data")
DAILY_DIR = os.path.join(ALPHA_LAB_PATH, "daily")
VALUATION_DIR = os.path.join(ALPHA_LAB_PATH, "fund_dca", "valuation")
RESULT_PATH = os.path.join(ALPHA_LAB_PATH, "evaluation", "bear_value_etf_result.json")

CAPITAL = 200_000.0
FEE = 0.0005
CHEAP = 0.20
BATCHES = 4
LOT = 100
PE_WINDOW_MONTHS = 60
PRICE_WINDOW = 250 * 5
END = "2026-12-21"

# vt, 名称, 估值类型, 估值名称, 分位来源
BASKETS: list[tuple[str, str, str, str, str]] = [
    ("510300.SSE", "沪深300", "index", "沪深300", "pe"),
    ("510500.SSE", "中证500", "index", "中证500", "pe"),
    ("159915.SZSE", "创业板", "market", "创业板", "pe"),
    ("512100.SSE", "中证1000", "index", "中证1000", "pe"),
    ("588000.SSE", "科创50", "market", "科创版", "pe"),
    ("512480.SSE", "半导体", "", "", "price"),
]


def _pct(x: float) -> str:
    if x != x:
        return "nan"
    return f"{x * 100:.2f}%"


def max_dd(equity: list[float]) -> float:
    peak = equity[0]
    dd = 0.0
    for v in equity:
        peak = max(peak, v)
        if peak > 0:
            dd = min(dd, v / peak - 1.0)
    return dd


def ann_return(total: float, days: int) -> float:
    if days <= 1:
        return float("nan")
    return total / days * 250


def load_etf(vt: str) -> pl.DataFrame:
    path = os.path.join(DAILY_DIR, f"{vt}.parquet")
    df = pl.read_parquet(path).sort("datetime")
    return df.select(
        pl.col("datetime").dt.strftime("%Y-%m-%d").alias("date"),
        pl.col("close").cast(pl.Float64),
    )


def _cache_path(kind: str, symbol: str) -> str:
    return os.path.join(VALUATION_DIR, f"{kind}_{symbol}.parquet")


def _fetch_pe(kind: str, symbol: str) -> pl.DataFrame:
    import akshare as ak
    import pandas as pd

    if kind == "index":
        raw = ak.stock_index_pe_lg(symbol=symbol)
        pe_col = "滚动市盈率" if "滚动市盈率" in raw.columns else None
        if pe_col is None:
            for c in raw.columns:
                if "滚动" in str(c) and "盈" in str(c):
                    pe_col = c
                    break
        date_col = "日期" if "日期" in raw.columns else raw.columns[0]
    else:
        raw = ak.stock_market_pe_lg(symbol=symbol)
        date_col = "日期" if "日期" in raw.columns else raw.columns[0]
        pe_col = "平均市盈率" if "平均市盈率" in raw.columns else (
            "市盈率" if "市盈率" in raw.columns else None
        )
    if pe_col is None:
        raise RuntimeError(f"估值列缺失 {kind}/{symbol}: {list(raw.columns)}")
    dates = pd.to_datetime(raw[date_col], errors="coerce")
    pe = pd.to_numeric(raw[pe_col], errors="coerce")
    mask = dates.notna() & pe.notna()
    out = pl.DataFrame(
        {
            "date": [d.date() for d in dates[mask]],
            "pe": pe[mask].astype(float).tolist(),
        }
    ).sort("date")
    if out.height == 0:
        raise RuntimeError(f"估值序列为空 {kind}/{symbol}")
    return out


def load_pe(kind: str, symbol: str) -> pl.DataFrame:
    """读取估值缓存；缺失或末日早于 2026-12-15 时按日期合并刷新。"""
    os.makedirs(VALUATION_DIR, exist_ok=True)
    path = _cache_path(kind, symbol)
    cached: pl.DataFrame | None = None
    if os.path.exists(path):
        cached = pl.read_parquet(path).sort("date")
        last = cached["date"][-1]
        last_s = last.isoformat() if isinstance(last, date) else str(last)[:10]
        if last_s >= "2026-12-15":
            return cached
    fresh = _fetch_pe(kind, symbol)
    if cached is None:
        merged = fresh
    else:
        merged = (
            pl.concat([cached.select("date", "pe"), fresh.select("date", "pe")])
            .unique(subset=["date"], keep="last")
            .sort("date")
        )
    merged.write_parquet(path)
    return merged


def rolling_percentile(values: np.ndarray, window: int, min_n: int = 20) -> np.ndarray:
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        hist = values[start : i + 1]
        hist = hist[~np.isnan(hist)]
        if len(hist) < min_n or np.isnan(values[i]):
            continue
        out[i] = float(np.mean(hist <= values[i]))
    return out


def pe_window(pe_df: pl.DataFrame) -> int:
    """月度 PE 用 60 个观测；日度 PE（如科创板）用约 5 年交易日。"""
    dates = pe_df["date"].to_list()
    if len(dates) < 3:
        return PE_WINDOW_MONTHS
    gaps = [(dates[i] - dates[i - 1]).days for i in range(1, len(dates))]
    median_gap = sorted(gaps)[len(gaps) // 2]
    return PRICE_WINDOW if median_gap <= 5 else PE_WINDOW_MONTHS


def pe_percentile_on_dates(pe_df: pl.DataFrame, dates: list[str]) -> dict[str, float]:
    """每个交易日只用该日及以前已公布的估值，避免用到月末尚未出来的 PE。"""
    pe_dates = [
        d.isoformat() if isinstance(d, date) else str(d)[:10]
        for d in pe_df["date"].to_list()
    ]
    pe_vals = np.array(pe_df["pe"].to_list(), dtype=float)
    pe_pct = rolling_percentile(pe_vals, pe_window(pe_df))
    out: dict[str, float] = {}
    j = -1
    for day in dates:
        while j + 1 < len(pe_dates) and pe_dates[j + 1] <= day:
            j += 1
        out[day] = float(pe_pct[j]) if j >= 0 else float("nan")
    return out


def price_percentile_on_dates(etf: pl.DataFrame) -> dict[str, float]:
    dates = etf["date"].to_list()
    close = np.array(etf["close"].to_list(), dtype=float)
    pct = rolling_percentile(close, PRICE_WINDOW)
    return {d: float(pct[i]) for i, d in enumerate(dates)}


def month_ends(dates: list[str]) -> set[str]:
    out = set()
    for i, day in enumerate(dates):
        if i == len(dates) - 1 or day[:7] != dates[i + 1][:7]:
            out.add(day)
    return out


def run_window(
    frames: dict[str, pl.DataFrame],
    pct_maps: dict[str, dict[str, float]],
    start: str,
    end: str,
) -> dict:
    names = {vt: name for vt, name, *_ in BASKETS}
    sources = {vt: src for vt, _, _, _, src in BASKETS}
    sleeve = CAPITAL / len(BASKETS)
    batch_cash = sleeve / BATCHES

    # 各 ETF 在窗口内的交易日；组合日历取并集，缺行情的日子不交易该 ETF
    calendars = {
        vt: [d for d in df["date"].to_list() if start <= d <= end]
        for vt, df in frames.items()
    }
    all_days = sorted({d for days in calendars.values() for d in days})
    close_maps = {
        vt: dict(zip(df["date"].to_list(), df["close"].to_list()))
        for vt, df in frames.items()
    }
    month_end_maps = {vt: month_ends(days) for vt, days in calendars.items()}

    cash = CAPITAL
    shares = {vt: 0 for vt, *_ in BASKETS}
    batches = {vt: 0 for vt, *_ in BASKETS}
    entered = {vt: False for vt, *_ in BASKETS}
    cheap_days = {vt: 0 for vt, *_ in BASKETS}
    trades: list[dict] = []
    equity: list[float] = []
    eq_dates: list[str] = []

    for day in all_days:
        for vt, *_ in BASKETS:
            px = close_maps[vt].get(day)
            pct = pct_maps[vt].get(day, float("nan"))
            if px is None or px <= 0 or pct != pct:
                continue
            cheap = pct <= CHEAP
            if cheap:
                cheap_days[vt] += 1
            buy_now = False
            if cheap and batches[vt] < BATCHES:
                if not entered[vt]:
                    buy_now = True
                elif day in month_end_maps[vt]:
                    buy_now = True
            if not buy_now:
                continue
            budget = min(batch_cash, cash / (1.0 + FEE))
            qty = int(budget / px / LOT) * LOT
            if qty < LOT:
                continue
            cost = qty * px
            fee = cost * FEE
            if cost + fee > cash:
                continue
            cash -= cost + fee
            shares[vt] += qty
            batches[vt] += 1
            entered[vt] = True
            trades.append(
                {
                    "day": day,
                    "vt": vt,
                    "name": names[vt],
                    "shares": qty,
                    "price": round(float(px), 4),
                    "pct": round(float(pct), 4),
                    "source": sources[vt],
                    "batch": batches[vt],
                }
            )

        value = cash
        for vt, *_ in BASKETS:
            px = close_maps[vt].get(day)
            if px is None:
                # 停牌或尚未上市：用最近收盘
                prev = [d for d in frames[vt]["date"].to_list() if d <= day]
                px = close_maps[vt][prev[-1]] if prev else 0.0
            value += shares[vt] * float(px)
        equity.append(value)
        eq_dates.append(day)

    # 等权买入持有：窗口首日把全部资金按可交易 ETF 等权买入
    bh_cash = CAPITAL
    bh_shares = {vt: 0 for vt, *_ in BASKETS}
    first_day = all_days[0]
    tradable = [vt for vt, *_ in BASKETS if first_day in close_maps[vt]]
    each = CAPITAL / len(tradable)
    for vt in tradable:
        px = float(close_maps[vt][first_day])
        qty = int((each / (1.0 + FEE)) / px / LOT) * LOT
        cost = qty * px
        fee = cost * FEE
        bh_cash -= cost + fee
        bh_shares[vt] = qty
    bh_equity = []
    for day in all_days:
        value = bh_cash
        for vt, *_ in BASKETS:
            px = close_maps[vt].get(day)
            if px is None:
                prev = [d for d in frames[vt]["date"].to_list() if d <= day]
                px = close_maps[vt][prev[-1]] if prev else 0.0
            value += bh_shares[vt] * float(px)
        bh_equity.append(value)

    hs = frames["510300.SSE"]
    hs_days = [d for d in hs["date"].to_list() if start <= d <= end]
    hs_close = dict(zip(hs["date"].to_list(), hs["close"].to_list()))
    hs_qty = int((CAPITAL / (1.0 + FEE)) / float(hs_close[hs_days[0]]) / LOT) * LOT
    hs_cash = CAPITAL - hs_qty * float(hs_close[hs_days[0]]) * (1.0 + FEE)
    hs_equity = [hs_cash + hs_qty * float(hs_close[d]) for d in hs_days]

    n = len(equity)
    total = equity[-1] / CAPITAL - 1.0
    bh_total = bh_equity[-1] / CAPITAL - 1.0
    hs_total = hs_equity[-1] / CAPITAL - 1.0
    deployed = CAPITAL - cash
    return {
        "start": eq_dates[0],
        "end": eq_dates[-1],
        "days": n,
        "end_balance": equity[-1],
        "total_return": total,
        "annual": ann_return(total, n),
        "max_dd": max_dd(equity),
        "cash": cash,
        "deployed": deployed,
        "buys": len(trades),
        "bh_return": bh_total,
        "bh_dd": max_dd(bh_equity),
        "bh_end": bh_equity[-1],
        "hs300_return": hs_total,
        "hs300_dd": max_dd(hs_equity),
        "cheap_days": cheap_days,
        "batches": batches,
        "shares": shares,
        "trades": trades,
        "names": names,
        "sources": sources,
    }


def main() -> None:
    print("加载 ETF 与估值 …")
    frames = {vt: load_etf(vt) for vt, *_ in BASKETS}
    pct_maps: dict[str, dict[str, float]] = {}
    notes: dict[str, str] = {}
    for vt, name, kind, symbol, source in BASKETS:
        dates = frames[vt]["date"].to_list()
        if source == "pe":
            pe_df = load_pe(kind, symbol)
            pct_maps[vt] = pe_percentile_on_dates(pe_df, dates)
            last_pe_date = pe_df["date"][-1]
            last_pe = float(pe_df["pe"][-1])
            last_day = dates[-1] if dates[-1] <= END else END
            notes[vt] = (
                f"pe:{kind}:{symbol} 末日 {last_pe_date} PE {last_pe:.2f} "
                f"分位 {pct_maps[vt].get(last_day, float('nan')):.1%}"
            )
        else:
            pct_maps[vt] = price_percentile_on_dates(frames[vt])
            last_day = dates[-1] if dates[-1] <= END else END
            notes[vt] = f"price 分位 {pct_maps[vt].get(last_day, float('nan')):.1%}"
        print(f"  {name:6s} {vt}  {notes[vt]}")

    windows = [
        ("本轮空头排列", "2026-09-16", END),
        ("2023-07 以来", "2023-07-01", END),
    ]
    results = {"capital": CAPITAL, "cheap": CHEAP, "batches": BATCHES, "notes": notes, "windows": {}}
    for label, start, end in windows:
        r = run_window(frames, pct_maps, start, end)
        results["windows"][label] = {
            k: v for k, v in r.items() if k not in {"names", "sources"}
        }
        print("=" * 72)
        print(f"{label}  {r['start']} ~ {r['end']}  {r['days']} 日")
        print(
            f"  策略 收益 {_pct(r['total_return'])}  年化 {_pct(r['annual'])}  "
            f"回撤 {_pct(r['max_dd'])}  期末 {r['end_balance']:,.0f}"
        )
        print(
            f"  买入 {r['buys']} 笔  投入 {r['deployed']:,.0f}  剩余现金 {r['cash']:,.0f}"
        )
        print(
            f"  对照 等权持有 {_pct(r['bh_return'])} 回撤 {_pct(r['bh_dd'])}  "
            f"沪深300持有 {_pct(r['hs300_return'])} 回撤 {_pct(r['hs300_dd'])}"
        )
        for vt, name, *_rest, source in BASKETS:
            print(
                f"    {name:6s} {source:5s}  低分位 {r['cheap_days'][vt]:3d} 日  "
                f"批次 {r['batches'][vt]}/{BATCHES}  持仓 {r['shares'][vt]}"
            )
        show = r["trades"] if len(r["trades"]) <= 24 else r["trades"][:12]
        for t in show:
            print(
                f"    {t['day']} 买 {t['name']} {t['shares']}份 @{t['price']:.3f}  "
                f"分位 {t['pct']:.1%} 第{t['batch']}批"
            )
        if len(r["trades"]) > 24:
            print(f"    … 其余 {len(r['trades']) - 12} 笔省略")

    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已写 {RESULT_PATH}")


if __name__ == "__main__":
    main()
