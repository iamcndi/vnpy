"""沪深300 牛熊判断（与 backtest_regime_entry 一致）。"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
import polars as pl

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALPHA_LAB_PATH = os.path.join(PROJECT_DIR, "alpha_data")
REGIME_CACHE = os.path.join(ALPHA_LAB_PATH, "fund_dca", "hs300_regime.parquet")


def _ensure_hs300_cache() -> pl.DataFrame:
    os.makedirs(os.path.dirname(REGIME_CACHE), exist_ok=True)
    if os.path.exists(REGIME_CACHE):
        try:
            cached = pl.read_parquet(REGIME_CACHE)
            if len(cached) > 0:
                last = str(cached["date"][-1])[:10]
                # 缓存落后不超过 3 天则复用
                if last >= (datetime.now() - timedelta(days=3)).strftime("%Y-%m-%d"):
                    return cached
        except Exception:
            pass

    import akshare as ak
    import pandas as pd

    raw = ak.stock_zh_index_daily(symbol="sh000300")
    dates = pd.to_datetime(raw["date"], errors="coerce")
    closes = pd.to_numeric(raw["close"], errors="coerce")
    mask = dates.notna() & closes.notna()
    df = pl.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in dates[mask]],
        "close": closes[mask].astype(float).tolist(),
    }).sort("date")

    c = np.array(df["close"].to_list(), dtype=float)
    n = len(c)
    ma20 = np.full(n, np.nan)
    ma60 = np.full(n, np.nan)
    for i in range(n):
        if i >= 19:
            ma20[i] = c[i - 19 : i + 1].mean()
        if i >= 59:
            ma60[i] = c[i - 59 : i + 1].mean()
    bull = (c > ma60) & (ma20 > ma60) & ~np.isnan(ma60)
    out = pl.DataFrame({
        "date": df["date"].to_list(),
        "close": c.tolist(),
        "ma20": ma20.tolist(),
        "ma60": ma60.tolist(),
        "is_bull": [bool(x) for x in bull],
    })
    out.write_parquet(REGIME_CACHE)
    return out


def is_hs300_bull(as_of: str | datetime | None = None) -> tuple[bool, str]:
    """
    返回 (是否牛市, 说明)。
    牛：收盘 > MA60 且 MA20 > MA60；取 as_of 当日或之前最近交易日。
    """
    if as_of is None:
        day = datetime.now().strftime("%Y-%m-%d")
    elif isinstance(as_of, datetime):
        day = as_of.strftime("%Y-%m-%d")
    else:
        day = str(as_of)[:10]

    df = _ensure_hs300_cache()
    rows = df.filter(pl.col("date") <= day)
    if rows.is_empty():
        return False, f"沪深300无≤{day}数据，按熊/震荡处理"
    last = rows.tail(1).row(0, named=True)
    d = last["date"]
    ma60 = last["ma60"]
    if ma60 is None or (isinstance(ma60, float) and np.isnan(ma60)):
        return False, f"沪深300 {d} MA60未就绪，按熊/震荡处理"
    bull = bool(last["is_bull"])
    tone = "牛市" if bull else "熊/震荡"
    return bull, (
        f"沪深300 {d} 收盘={last['close']:.1f} MA20={last['ma20']:.1f} "
        f"MA60={last['ma60']:.1f} → {tone}"
    )
