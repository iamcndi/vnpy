"""
熊市防御三套可回测规则（第 3 套对冲缺期货/期权数据，不做）。

1) 轻仓/空仓：沪深300
   收盘 < MA250 且 MA20 < MA60 < MA250 → 仓位 30%
   同时近 5 日跌幅 ≤ -5% → 空仓
   减仓后，直到「放量站上 MA20 且 MA20 高于 5 日前」才回到满仓
2) 红利对照：中证红利 ETF 515080 买入持有，对比沪深300 ETF
4) 宽基定投 + 网格：510300 / 510500 / 515080
   定投按月，相对 250 日高点回撤越大买得越多，并预留 6 个月子弹
   网格 5% 一格，跌一格买一份、涨一格卖一份

用法：
  .venv/bin/python examples/alpha_a_share/backtest_bear_defense.py
"""

from __future__ import annotations

import os
import sys
from datetime import datetime

import numpy as np
import polars as pl

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

from vnpy.alpha import AlphaLab

from datafeed import download_daily_data

ALPHA_LAB_PATH = os.path.join(PROJECT_DIR, "alpha_data")
DAILY_DIR = os.path.join(ALPHA_LAB_PATH, "daily")

ETF_LIST = [
    ("510300", "SSE", "沪深300"),
    ("510500", "SSE", "中证500"),
    ("515080", "SSE", "中证红利"),
]
ETF_VT = [f"{c}.{e}" for c, e, _ in ETF_LIST]
ETF_NAME = {f"{c}.{e}": n for c, e, n in ETF_LIST}

CAPITAL = 200_000.0
DCA_CAPITAL = 500_000.0
DCA_BASE = 2_000.0  # 每只 ETF 每月基准
RESERVE_MONTHS = 6
GRID_CAPITAL = 100_000.0
GRID_STEP = 0.05
GRID_UNITS = 10
FEE = 0.0005  # 单边，指数/ETF 近似


def _ma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    c = np.cumsum(x, dtype=float)
    out[n - 1 :] = (c[n - 1 :] - np.concatenate(([0.0], c[:-n]))) / n
    return out


def load_hs300() -> pl.DataFrame:
    import akshare as ak
    import pandas as pd

    raw = ak.stock_zh_index_daily(symbol="sh000300")
    df = pl.DataFrame(
        {
            "date": [str(d)[:10] for d in pd.to_datetime(raw["date"])],
            "close": pd.to_numeric(raw["close"], errors="coerce").astype(float).tolist(),
            "volume": pd.to_numeric(raw["volume"], errors="coerce").astype(float).tolist(),
        }
    ).drop_nulls().sort("date")
    return df


def load_etf(vt: str) -> pl.DataFrame:
    path = os.path.join(DAILY_DIR, f"{vt}.parquet")
    df = pl.read_parquet(path).sort("datetime")
    return df.select(
        pl.col("datetime").dt.strftime("%Y-%m-%d").alias("date"),
        pl.col("close").cast(pl.Float64),
        pl.col("volume").cast(pl.Float64),
    )


def max_dd(equity: list[float]) -> float:
    peak = equity[0]
    dd = 0.0
    for v in equity:
        peak = max(peak, v)
        if peak > 0:
            dd = min(dd, v / peak - 1.0)
    return dd


def ann_return(equity: list[float], days: int) -> float:
    if days <= 1 or equity[0] <= 0:
        return float("nan")
    total = equity[-1] / equity[0] - 1.0
    return total / days * 250


def run_timing(df: pl.DataFrame, start: str, end: str) -> dict:
    dates = df["date"].to_list()
    close = np.array(df["close"].to_list(), dtype=float)
    volume = np.array(df["volume"].to_list(), dtype=float)
    ma20 = _ma(close, 20)
    ma60 = _ma(close, 60)
    ma250 = _ma(close, 250)
    vma20 = _ma(volume, 20)

    cash = CAPITAL
    shares = 0.0
    state = "full"  # full / light / cash
    equity: list[float] = []
    eq_dates: list[str] = []
    days_in = {"full": 0, "light": 0, "cash": 0}
    switches = 0

    for i, day in enumerate(dates):
        if day < start or day > end or np.isnan(ma250[i]) or np.isnan(vma20[i]):
            continue
        px = close[i]
        # 先按昨收后的目标，用今日收盘调仓（收盘信号、收盘成交）
        bear = close[i] < ma250[i] and ma20[i] < ma60[i] < ma250[i]
        ret5 = close[i] / close[i - 5] - 1.0 if i >= 5 else 0.0
        accel = bear and ret5 <= -0.05
        right = (
            volume[i] > vma20[i]
            and close[i] > ma20[i]
            and i >= 5
            and ma20[i] > ma20[i - 5]
        )
        prev = state
        if state == "full":
            if accel:
                state = "cash"
            elif bear:
                state = "light"
        elif right:
            state = "full"
        elif accel:
            state = "cash"
        if state != prev:
            switches += 1

        target = {"full": 1.0, "light": 0.30, "cash": 0.0}[state]
        equity_now = cash + shares * px
        target_value = equity_now * target
        delta = target_value - shares * px
        if abs(delta) > 1.0 and px > 0:
            cost = abs(delta) * FEE
            if delta > 0:
                buy_val = min(delta, max(cash - cost, 0.0))
                shares += buy_val / px
                cash -= buy_val + buy_val * FEE
            else:
                sell_val = min(-delta, shares * px)
                shares -= sell_val / px
                cash += sell_val - sell_val * FEE
        days_in[state] += 1
        equity.append(cash + shares * px)
        eq_dates.append(day)

    # 买入持有对照
    bh = []
    started = False
    bh_shares = 0.0
    for i, day in enumerate(dates):
        if day < start or day > end or np.isnan(ma250[i]):
            continue
        if not started:
            bh_shares = CAPITAL * (1 - FEE) / close[i]
            started = True
        bh.append(bh_shares * close[i])

    n = len(equity)
    return {
        "start": eq_dates[0],
        "end": eq_dates[-1],
        "days": n,
        "end_balance": equity[-1],
        "total_return": equity[-1] / CAPITAL - 1.0,
        "annual": ann_return([CAPITAL, equity[-1]], n) if n else float("nan"),
        "max_dd": max_dd(equity),
        "bh_end": bh[-1],
        "bh_return": bh[-1] / CAPITAL - 1.0,
        "bh_annual": ann_return([CAPITAL, bh[-1]], n),
        "bh_dd": max_dd(bh),
        "days_full": days_in["full"],
        "days_light": days_in["light"],
        "days_cash": days_in["cash"],
        "switches": switches,
    }


def buy_hold(df: pl.DataFrame, start: str, end: str, capital: float) -> dict:
    sub = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
    dates = sub["date"].to_list()
    close = sub["close"].to_list()
    shares = capital * (1 - FEE) / close[0]
    equity = [shares * px for px in close]
    return {
        "start": dates[0],
        "end": dates[-1],
        "days": len(dates),
        "end_balance": equity[-1],
        "total_return": equity[-1] / capital - 1.0,
        "annual": ann_return([capital, equity[-1]], len(equity)),
        "max_dd": max_dd(equity),
    }


def regime_slice_return(index_df: pl.DataFrame, etf_df: pl.DataFrame, start: str, end: str) -> dict:
    """只统计沪深300处于空头排列的交易日，红利 ETF 与沪深300 的累计涨跌。"""
    dates = index_df["date"].to_list()
    close = np.array(index_df["close"].to_list(), dtype=float)
    ma20, ma60, ma250 = _ma(close, 20), _ma(close, 60), _ma(close, 250)
    bear_days = set()
    for i, day in enumerate(dates):
        if day < start or day > end or np.isnan(ma250[i]):
            continue
        if close[i] < ma250[i] and ma20[i] < ma60[i] < ma250[i]:
            bear_days.add(day)

    def _cum(df: pl.DataFrame) -> tuple[float, int]:
        sub = df.filter((pl.col("date") >= start) & (pl.col("date") <= end)).sort("date")
        d = sub["date"].to_list()
        c = sub["close"].to_list()
        acc = 1.0
        n = 0
        for i in range(1, len(d)):
            if d[i] in bear_days and c[i - 1] > 0:
                acc *= c[i] / c[i - 1]
                n += 1
        return acc - 1.0, n

    etf_ret, n = _cum(etf_df)
    idx_ret, _ = _cum(index_df)
    return {"bear_days": n, "etf_return": etf_ret, "index_return": idx_ret}


def month_ends(dates: list[str]) -> set[str]:
    out = set()
    for i, d in enumerate(dates):
        if i == len(dates) - 1 or d[:7] != dates[i + 1][:7]:
            out.add(d)
    return out


def run_dca(frames: dict[str, pl.DataFrame], start: str, end: str) -> dict:
    # 对齐交易日：取三只都有的日期
    common = None
    for vt, df in frames.items():
        s = set(df.filter((pl.col("date") >= start) & (pl.col("date") <= end))["date"].to_list())
        common = s if common is None else (common & s)
    dates = sorted(common or [])
    px = {
        vt: dict(zip(df["date"].to_list(), df["close"].to_list()))
        for vt, df in frames.items()
    }
    # 250 日高点用各自完整序列
    high250 = {}
    for vt, df in frames.items():
        d = df["date"].to_list()
        c = np.array(df["close"].to_list(), dtype=float)
        h = np.full(len(c), np.nan)
        for i in range(len(c)):
            lo = max(0, i - 249)
            h[i] = np.max(c[lo : i + 1])
        high250[vt] = dict(zip(d, h.tolist()))

    ends = month_ends(dates)
    cash = DCA_CAPITAL
    shares = {vt: 0.0 for vt in frames}
    reserve = RESERVE_MONTHS * DCA_BASE * len(frames)
    buys = 0
    spent = 0.0
    equity = []
    for day in dates:
        if day in ends:
            for vt in frames:
                price = px[vt][day]
                hi = high250[vt].get(day) or price
                dd = 1.0 - price / hi if hi > 0 else 0.0
                if dd >= 0.20:
                    mult = 2.0
                elif dd >= 0.10:
                    mult = 1.5
                else:
                    mult = 1.0
                budget = DCA_BASE * mult
                free = cash - reserve
                if free < 100 or price <= 0:
                    continue
                use = min(budget, free)
                shares[vt] += use * (1 - FEE) / price
                cash -= use
                spent += use
                buys += 1
        equity.append(cash + sum(shares[vt] * px[vt][day] for vt in frames))

    # 对照：期初把「总资金 - 预留」等权买入三只，其余现金不动
    bh_cash = DCA_CAPITAL
    bh_shares = {vt: 0.0 for vt in frames}
    deploy = DCA_CAPITAL - reserve
    first = dates[0]
    for vt in frames:
        bh_shares[vt] = (deploy / len(frames)) * (1 - FEE) / px[vt][first]
        bh_cash -= deploy / len(frames)
    bh_eq = [
        bh_cash + sum(bh_shares[vt] * px[vt][day] for vt in frames) for day in dates
    ]
    return {
        "start": dates[0],
        "end": dates[-1],
        "days": len(dates),
        "buys": buys,
        "spent": spent,
        "cash": cash,
        "end_balance": equity[-1],
        "total_return": equity[-1] / DCA_CAPITAL - 1.0,
        "annual": ann_return([DCA_CAPITAL, equity[-1]], len(equity)),
        "max_dd": max_dd(equity),
        "bh_end": bh_eq[-1],
        "bh_return": bh_eq[-1] / DCA_CAPITAL - 1.0,
        "bh_dd": max_dd(bh_eq),
        "reserve": reserve,
    }


def run_grid(df: pl.DataFrame, start: str, end: str) -> dict:
    sub = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
    dates = sub["date"].to_list()
    close = sub["close"].to_list()
    unit = GRID_CAPITAL / GRID_UNITS
    cash = GRID_CAPITAL
    lots: list[float] = []  # 每份股数
    anchor = close[0]
    buys = sells = 0
    equity = []
    for px in close:
        # 一天内价格可能跨多格
        while px <= anchor * (1 - GRID_STEP) and cash >= unit and px > 0:
            lots.append(unit * (1 - FEE) / px)
            cash -= unit
            anchor *= 1 - GRID_STEP
            buys += 1
        while px >= anchor * (1 + GRID_STEP) and lots:
            sh = lots.pop()
            cash += sh * px * (1 - FEE)
            anchor *= 1 + GRID_STEP
            sells += 1
        equity.append(cash + sum(lots) * px)
    bh = buy_hold(df, start, end, GRID_CAPITAL)
    return {
        "buys": buys,
        "sells": sells,
        "end_balance": equity[-1],
        "total_return": equity[-1] / GRID_CAPITAL - 1.0,
        "annual": ann_return([GRID_CAPITAL, equity[-1]], len(equity)),
        "max_dd": max_dd(equity),
        "bh_return": bh["total_return"],
        "bh_dd": bh["max_dd"],
        "shares_left": sum(lots),
    }


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def main() -> None:
    print("=" * 78)
    print("  熊市防御回测")
    print("  1 轻仓/空仓：收盘<MA250 且 MA20<MA60<MA250 → 30%；近5日再跌≥5% → 空仓")
    print("    减仓后，放量(>20日均量)且收盘>MA20且MA20高于5日前，才回到满仓")
    print("  2 红利对照：515080 买入持有 vs 沪深300")
    print("  4 定投：每月每只基准 2000，回撤10%/20% 时 1.5x/2x，预留 6 个月子弹")
    print("    网格：5% 一格，每格 1/10 资金；单边费用 0.05%")
    print("=" * 78)

    lab = AlphaLab(ALPHA_LAB_PATH)
    print("\n[数据] 更新宽基 ETF …")
    download_daily_data(lab, ETF_LIST, "2020-01-01")

    hs = load_hs300()
    end = min(hs["date"].max(), "2026-12-21")
    print(f"  沪深300 {hs['date'].min()} ~ {hs['date'].max()}  回测截止 {end}")

    print("\n-------- 1 轻仓/空仓（沪深300）--------")
    for label, start in (("2015-01-01 起", "2015-01-01"), ("2023-07-01 起", "2023-07-01")):
        r = run_timing(hs, start, end)
        print(
            f"  {label} {r['start']}~{r['end']}  "
            f"策略 {_pct(r['total_return'])} 年化 {_pct(r['annual'])} 回撤 {_pct(r['max_dd'])}  "
            f"持有 {_pct(r['bh_return'])} 年化 {_pct(r['bh_annual'])} 回撤 {_pct(r['bh_dd'])}"
        )
        print(
            f"    满仓 {r['days_full']} 日  三成 {r['days_light']} 日  空仓 {r['days_cash']} 日  "
            f"切换 {r['switches']} 次  期末 {r['end_balance']:,.0f}"
        )

    print("\n-------- 2 红利 ETF 对照 --------")
    etfs = {vt: load_etf(vt) for vt in ETF_VT}
    start2 = "2020-01-02"
    for vt in ETF_VT:
        bh = buy_hold(etfs[vt], start2, end, CAPITAL)
        print(
            f"  {ETF_NAME[vt]:6s} {vt}  {bh['start']}~{bh['end']}  "
            f"持有 {_pct(bh['total_return'])} 年化 {_pct(bh['annual'])} 回撤 {_pct(bh['max_dd'])}"
        )
    sl = regime_slice_return(hs, etfs["515080.SSE"], start2, end)
    print(
        f"  空头排列日 {sl['bear_days']} 天：红利ETF {_pct(sl['etf_return'])}  "
        f"沪深300 {_pct(sl['index_return'])}"
    )

    print("\n-------- 4 宽基定投 + 网格 --------")
    dca = run_dca(etfs, start2, end)
    print(
        f"  定投 {dca['start']}~{dca['end']}  买入 {dca['buys']} 笔  投入 {dca['spent']:,.0f}  "
        f"剩余现金 {dca['cash']:,.0f}（预留 {dca['reserve']:,.0f}）"
    )
    print(
        f"    定投 {_pct(dca['total_return'])} 年化 {_pct(dca['annual'])} 回撤 {_pct(dca['max_dd'])}  "
        f"期末 {dca['end_balance']:,.0f}"
    )
    print(
        f"    期初一次性买入(留预留) {_pct(dca['bh_return'])} 回撤 {_pct(dca['bh_dd'])}  "
        f"期末 {dca['bh_end']:,.0f}"
    )
    for vt in ETF_VT:
        g = run_grid(etfs[vt], start2, end)
        print(
            f"  网格 {ETF_NAME[vt]:6s}  买{g['buys']} 卖{g['sells']}  "
            f"收益 {_pct(g['total_return'])} 年化 {_pct(g['annual'])} 回撤 {_pct(g['max_dd'])}  "
            f"持有 {_pct(g['bh_return'])} 回撤 {_pct(g['bh_dd'])}"
        )


if __name__ == "__main__":
    main()
