"""
分篮子 ETF 智能定投回测：周频 + 可买卖，对比 Z/A/B/C/D。

用法：
  cd /Users/chendi/project/vnpy
  .venv/bin/python examples/alpha_a_share/backtest_fund_dca.py
  .venv/bin/python examples/alpha_a_share/backtest_fund_dca.py --start 2023-01-01 --end 2026-11-28
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable

import numpy as np
import polars as pl

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

from vnpy.alpha import AlphaLab, AlphaStrategy, BacktestingEngine
from vnpy.trader.constant import Direction, Interval
from vnpy.trader.object import BarData, TradeData

from datafeed import data_end_date, download_daily_data


ALPHA_LAB_PATH = os.path.join(PROJECT_DIR, "alpha_data")
RESULT_PATH = os.path.join(ALPHA_LAB_PATH, "fund_dca_result.json")
VALUATION_DIR = os.path.join(ALPHA_LAB_PATH, "fund_dca", "valuation")

ETF_LIST: list[tuple[str, str, str]] = [
    ("588000", "SSE", "科创50"),
    ("159915", "SZSE", "创业板ETF"),
    ("512100", "SSE", "中证1000"),
    ("515080", "SSE", "中证红利"),
    ("512480", "SSE", "半导体"),
    ("518880", "SSE", "黄金"),
    ("513100", "SSE", "纳指"),
    ("159603", "SZSE", "北证50"),
    ("513180", "SSE", "恒生科技"),
]

BASKET_ORDER: list[str] = [f"{c}.{e}" for c, e, _ in ETF_LIST]
BASKET_NAME: dict[str, str] = {f"{c}.{e}": n for c, e, n in ETF_LIST}

# 估值优先用指数 PE；否则价格分位
# 中证红利指数 PE 接口不可用：暂用「上证红利」PE 作近缘代理（结果里会标注）
PE_SOURCE: dict[str, tuple[str, str]] = {
    "512100.SSE": ("index", "中证1000"),
    "159915.SZSE": ("market", "创业板"),
    "588000.SSE": ("market", "科创版"),
    "515080.SSE": ("index", "上证红利"),
}
PRICE_PROXY_SYMBOLS = {
    "512480.SSE",
    "518880.SSE",
    "513100.SSE",
    "159603.SZSE",  # 北证：无稳定 PE，用价格分位
    "513180.SSE",  # 恒科：同纳指，用价格分位
}
# 规则 D：宽基/红利/半导体/北证用 A+B；黄金+纳指+恒科用 B+C
HYBRID_AB = {
    "588000.SSE",
    "159915.SZSE",
    "512100.SSE",
    "515080.SSE",
    "512480.SSE",
    "159603.SZSE",
}
HYBRID_BC = {"518880.SSE", "513100.SSE", "513180.SSE"}

INITIAL_CAPITAL = 500_000.0
WEEKLY_BUDGET = 2_000.0
MIN_LOT = 100
ANNUAL_TRADING_DAYS = 250
PRICE_ADD_PCT = 0.0

COMMISSION_RATE = 0.0002
STAMP_TAX_RATE = 0.0005
TRANSFER_FEE_RATE = 0.00001
COMMISSION_RATE_BUY = COMMISSION_RATE + TRANSFER_FEE_RATE
COMMISSION_RATE_SELL = COMMISSION_RATE + STAMP_TAX_RATE + TRANSFER_FEE_RATE

BUY_MULTS = (0.0, 0.5, 1.0, 1.5, 2.0)
SELL_NONE, SELL_HALF, SELL_FLAT = "none", "half", "flat"
SELL_RANK = {SELL_NONE: 0, SELL_HALF: 1, SELL_FLAT: 2}

DATA_WARMUP_START = "2020-01-01"


@dataclass(frozen=True)
class RowSignal:
    buy_mult: float
    sell_action: str


@dataclass
class IndicatorRow:
    close: float
    ma20: float
    ma60: float
    high60: float
    low20: float
    mom20: float
    dd60: float
    rsi14: float
    vol20: float
    vol_high: bool
    pe_pct: float  # 估值或价格分位，越低越便宜
    valuation_proxy: str  # pe | price


RuleFn = Callable[[IndicatorRow], RowSignal]


def round_lot(shares: float | int, lot: int = MIN_LOT) -> int:
    s = int(shares)
    if s < lot:
        return 0
    return s // lot * lot


def snap_mult(x: float) -> float:
    return min(BUY_MULTS, key=lambda m: abs(m - x))


def stronger_sell(a: str, b: str) -> str:
    return a if SELL_RANK[a] >= SELL_RANK[b] else b


def _rsi(closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    out = np.full(n, np.nan)
    if n < period + 1:
        return out
    delta = np.diff(closes, prepend=np.nan)
    gain = np.where(np.isnan(delta), np.nan, np.maximum(delta, 0.0))
    loss = np.where(np.isnan(delta), np.nan, np.maximum(-delta, 0.0))
    avg_gain = np.nanmean(gain[1 : period + 1])
    avg_loss = np.nanmean(loss[1 : period + 1])
    if avg_loss == 0:
        out[period] = 100.0
    else:
        out[period] = 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
    for i in range(period + 1, n):
        g = gain[i] if not np.isnan(gain[i]) else 0.0
        l = loss[i] if not np.isnan(loss[i]) else 0.0
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
        if avg_loss == 0:
            out[i] = 100.0
        else:
            out[i] = 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
    return out


def _rolling_percentile(values: np.ndarray, window: int) -> np.ndarray:
    """当前值在过去 window 个观测中的分位（含自身）；样本不足则用已有样本。"""
    n = len(values)
    out = np.full(n, np.nan)
    for i in range(n):
        start = max(0, i - window + 1)
        hist = values[start : i + 1]
        hist = hist[~np.isnan(hist)]
        if len(hist) < 20:
            continue
        v = values[i]
        if np.isnan(v):
            continue
        out[i] = float(np.mean(hist <= v))
    return out


def rule_z(_row: IndicatorRow) -> RowSignal:
    return RowSignal(1.0, SELL_NONE)


def rule_a(row: IndicatorRow) -> RowSignal:
    p = row.pe_pct
    if np.isnan(p):
        return RowSignal(1.0, SELL_NONE)
    if p > 0.90:
        return RowSignal(0.0, SELL_FLAT)
    if p > 0.80:
        return RowSignal(0.0, SELL_HALF)
    if p <= 0.20:
        return RowSignal(2.0, SELL_NONE)
    if p <= 0.40:
        return RowSignal(1.5, SELL_NONE)
    if p <= 0.60:
        return RowSignal(1.0, SELL_NONE)
    return RowSignal(0.5, SELL_NONE)


def rule_b(row: IndicatorRow) -> RowSignal:
    c, ma20, ma60 = row.close, row.ma20, row.ma60
    if any(np.isnan(x) for x in (c, ma20, ma60, row.mom20, row.dd60, row.low20)):
        return RowSignal(0.0, SELL_NONE)

    sell = SELL_NONE
    if c < ma60 and c < row.low20:
        sell = SELL_FLAT
    elif c < ma60 and row.mom20 < 0:
        sell = SELL_HALF

    buy = 0.0
    if c > ma60:
        if row.dd60 >= 0.20:
            buy = 2.0
        elif row.dd60 >= 0.10:
            buy = 1.5
        elif c > ma20 > ma60 and row.mom20 > 0:
            buy = 1.0
        else:
            buy = 0.5

    if sell != SELL_NONE:
        return RowSignal(0.0, sell)
    return RowSignal(buy, SELL_NONE)


def rule_c(row: IndicatorRow) -> RowSignal:
    r = row.rsi14
    if np.isnan(r):
        return RowSignal(1.0, SELL_NONE)
    if r > 80:
        return RowSignal(0.0, SELL_FLAT)
    if r > 70:
        return RowSignal(0.0, SELL_HALF)
    if r <= 30:
        buy = 2.0
    elif r <= 40:
        buy = 1.5
    elif r <= 60:
        buy = 1.0
    else:
        buy = 0.5
    if row.vol_high:
        buy = min(buy, 1.0)
    return RowSignal(buy, SELL_NONE)


def _avg_mult_signal(a: RowSignal, b: RowSignal) -> RowSignal:
    sell = stronger_sell(a.sell_action, b.sell_action)
    if sell != SELL_NONE:
        return RowSignal(0.0, sell)
    return RowSignal(snap_mult(0.5 * (a.buy_mult + b.buy_mult)), SELL_NONE)


def make_rule_d(vt_symbol: str) -> RuleFn:
    def _rule(row: IndicatorRow) -> RowSignal:
        if vt_symbol in HYBRID_BC:
            return _avg_mult_signal(rule_b(row), rule_c(row))
        return _avg_mult_signal(rule_a(row), rule_b(row))

    return _rule


RULE_BUILDERS: dict[str, Callable[[str], RuleFn]] = {
    "Z": lambda _s: rule_z,
    "A": lambda _s: rule_a,
    "B": lambda _s: rule_b,
    "C": lambda _s: rule_c,
    "D": make_rule_d,
}

RULE_LABELS = {
    "Z": "固定周定投",
    "A": "估值分位",
    "B": "趋势均线/回撤",
    "C": "RSI/波动",
    "D": "分篮子混合",
}


def setup_contracts(lab: AlphaLab) -> None:
    for code, exchange_str, _name in ETF_LIST:
        lab.add_contract_setting(
            f"{code}.{exchange_str}",
            long_rate=COMMISSION_RATE_BUY,
            short_rate=COMMISSION_RATE_SELL,
            size=1,
            pricetick=0.01,
        )


def _load_pe_series(kind: str, symbol: str) -> pl.DataFrame | None:
    """返回列 date(datetime), pe(float)。失败返回 None。"""
    os.makedirs(VALUATION_DIR, exist_ok=True)
    cache = os.path.join(VALUATION_DIR, f"{kind}_{symbol}.parquet")
    if os.path.exists(cache):
        try:
            return pl.read_parquet(cache)
        except Exception:
            pass
    try:
        import akshare as ak
        import pandas as pd

        if kind == "index":
            df = ak.stock_index_pe_lg(symbol=symbol)
            pe_col = "滚动市盈率" if "滚动市盈率" in df.columns else None
            if pe_col is None:
                for c in df.columns:
                    if "滚动" in str(c) and "盈" in str(c):
                        pe_col = c
                        break
            date_col = "日期" if "日期" in df.columns else df.columns[0]
        else:
            df = ak.stock_market_pe_lg(symbol=symbol)
            date_col = "日期" if "日期" in df.columns else df.columns[0]
            pe_col = "平均市盈率" if "平均市盈率" in df.columns else (
                "市盈率" if "市盈率" in df.columns else None
            )
        if pe_col is None:
            return None
        # 经 pandas/numpy 中转，避免 pandas Int64 → polars 缺 pyarrow
        dates = pd.to_datetime(df[date_col], errors="coerce")
        pe = pd.to_numeric(df[pe_col], errors="coerce")
        mask = dates.notna() & pe.notna()
        out = pl.DataFrame({
            "date": [d.date() for d in dates[mask]],
            "pe": pe[mask].astype(float).tolist(),
        }).sort("date")
        if len(out) == 0:
            return None
        out.write_parquet(cache)
        return out
    except Exception as exc:
        print(f"  估值拉取失败 {kind}/{symbol}: {exc}")
        return None


def build_indicator_map(
    lab: AlphaLab,
    vt_symbols: list[str],
    data_start: str,
    backtest_end: str,
) -> tuple[dict[tuple[str, str], IndicatorRow], dict[str, str]]:
    """key=(YYYY-MM-DD, vt_symbol) → IndicatorRow；另返回各篮估值来源标注。"""
    start_dt = datetime.strptime(data_start, "%Y-%m-%d")
    end_dt = datetime.strptime(backtest_end, "%Y-%m-%d")
    pe_cache: dict[str, pl.DataFrame] = {}
    notes: dict[str, str] = {}

    for vt, (kind, name) in PE_SOURCE.items():
        pe_df = _load_pe_series(kind, name)
        if pe_df is not None and len(pe_df) > 0:
            pe_cache[vt] = pe_df
            notes[vt] = f"pe:{kind}:{name}"
        else:
            notes[vt] = "price_proxy"
    for vt in PRICE_PROXY_SYMBOLS:
        notes[vt] = "price_proxy"
    for vt in vt_symbols:
        notes.setdefault(vt, "price_proxy")

    ind: dict[tuple[str, str], IndicatorRow] = {}
    for vt_symbol in vt_symbols:
        bars = lab.load_bar_data(vt_symbol, Interval.DAILY, start_dt, end_dt)
        if not bars:
            print(f"  警告: 无日线 {vt_symbol}")
            continue
        closes = np.array([b.close_price for b in bars], dtype=float)
        highs = np.array([b.high_price for b in bars], dtype=float)
        lows = np.array([b.low_price for b in bars], dtype=float)
        dates = [b.datetime.strftime("%Y-%m-%d") for b in bars]

        ma20 = _rolling_mean(closes, 20)
        ma60 = _rolling_mean(closes, 60)
        high60 = _rolling_max(highs, 60)
        # 近 20 日低不含当日，便于「跌破」判断
        low20 = np.full_like(closes, np.nan, dtype=float)
        for i in range(20, len(lows)):
            low20[i] = float(np.nanmin(lows[i - 20 : i]))
        mom20 = np.full_like(closes, np.nan)
        mom20[20:] = closes[20:] / closes[:-20] - 1.0
        dd60 = np.where(high60 > 0, 1.0 - closes / high60, np.nan)
        rsi14 = _rsi(closes, 14)
        rets = np.full_like(closes, np.nan)
        rets[1:] = closes[1:] / closes[:-1] - 1.0
        vol20 = _rolling_std(rets, 20)
        vol_pct = _rolling_percentile(vol20, 250)
        px_pct = _rolling_percentile(closes, 250 * 5)  # ~5y

        pe_pct = px_pct.copy()
        proxy = "price"
        if vt_symbol in pe_cache:
            pe_df = pe_cache[vt_symbol]
            pe_map: dict[str, float] = {}
            for d, v in zip(pe_df["date"].to_list(), pe_df["pe"].to_list()):
                if hasattr(d, "strftime"):
                    key = d.strftime("%Y-%m-%d")
                else:
                    key = str(d)[:10]
                try:
                    pe_map[key] = float(v)
                except (TypeError, ValueError):
                    continue
            pe_vals = np.array([pe_map.get(d, np.nan) for d in dates], dtype=float)
            last = np.nan
            filled = pe_vals.copy()
            for i in range(len(filled)):
                if np.isnan(filled[i]):
                    filled[i] = last
                else:
                    last = filled[i]
            pe_pct_series = _rolling_percentile(filled, 250 * 5)
            if int((~np.isnan(pe_pct_series)).sum()) >= 20:
                pe_pct = pe_pct_series
                proxy = "pe"
                notes[vt_symbol] = notes.get(vt_symbol, f"pe:{vt_symbol}")
            else:
                notes[vt_symbol] = "price_proxy"
                proxy = "price"
        else:
            notes[vt_symbol] = "price_proxy"

        for i, d in enumerate(dates):
            ind[(d, vt_symbol)] = IndicatorRow(
                close=float(closes[i]),
                ma20=float(ma20[i]) if not np.isnan(ma20[i]) else np.nan,
                ma60=float(ma60[i]) if not np.isnan(ma60[i]) else np.nan,
                high60=float(high60[i]) if not np.isnan(high60[i]) else np.nan,
                low20=float(low20[i]) if not np.isnan(low20[i]) else np.nan,
                mom20=float(mom20[i]) if not np.isnan(mom20[i]) else np.nan,
                dd60=float(dd60[i]) if not np.isnan(dd60[i]) else np.nan,
                rsi14=float(rsi14[i]) if not np.isnan(rsi14[i]) else np.nan,
                vol20=float(vol20[i]) if not np.isnan(vol20[i]) else np.nan,
                vol_high=bool(not np.isnan(vol_pct[i]) and vol_pct[i] >= 0.90),
                pe_pct=float(pe_pct[i]) if not np.isnan(pe_pct[i]) else np.nan,
                valuation_proxy=proxy,
            )
    return ind, notes


def _rolling_mean(a: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    c = np.cumsum(np.where(np.isnan(a), 0.0, a))
    c = np.insert(c, 0, 0.0)
    for i in range(w - 1, len(a)):
        out[i] = (c[i + 1] - c[i + 1 - w]) / w
    return out


def _rolling_max(a: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    for i in range(w - 1, len(a)):
        out[i] = np.nanmax(a[i - w + 1 : i + 1])
    return out


def _rolling_min(a: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    for i in range(w - 1, len(a)):
        out[i] = np.nanmin(a[i - w + 1 : i + 1])
    return out


def _rolling_std(a: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    for i in range(w - 1, len(a)):
        window = a[i - w + 1 : i + 1]
        window = window[~np.isnan(window)]
        if len(window) >= max(5, w // 2):
            out[i] = float(np.std(window, ddof=1))
    return out


def build_decision_dates(lab: AlphaLab, vt_symbols: list[str], start: str, end: str) -> set[str]:
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    date_set: set[str] = set()
    for vt in vt_symbols:
        bars = lab.load_bar_data(vt, Interval.DAILY, start_dt, end_dt)
        for b in bars:
            date_set.add(b.datetime.strftime("%Y-%m-%d"))
    dates = sorted(date_set)
    by_week: dict[tuple[int, int], str] = {}
    for d in dates:
        dt = datetime.strptime(d, "%Y-%m-%d")
        key = (dt.isocalendar().year, dt.isocalendar().week)
        # 每周取最后一个交易日
        if key not in by_week or d > by_week[key]:
            by_week[key] = d
    return set(by_week.values())


def build_dummy_signal_df(
    lab: AlphaLab,
    vt_symbols: list[str],
    start: str,
    end: str,
) -> pl.DataFrame:
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    rows: list[dict] = []
    for vt in vt_symbols:
        bars = lab.load_bar_data(vt, Interval.DAILY, start_dt, end_dt)
        for b in bars:
            rows.append({
                "datetime": b.datetime,
                "vt_symbol": vt,
                "signal": 0.0,
            })
    if not rows:
        return pl.DataFrame({"datetime": [], "vt_symbol": [], "signal": []})
    return pl.DataFrame(rows).sort(["datetime", "vt_symbol"])


class FundDcaStrategy(AlphaStrategy):
    """周频分篮子定投：规则包决定买倍率 / 减仓。"""

    rule_name: str = "Z"
    weekly_budget: float = WEEKLY_BUDGET
    price_add_pct: float = PRICE_ADD_PCT
    min_lot: int = MIN_LOT
    # 由 setting 注入（须为类属性，AlphaStrategy.__init__ 才会 setattr）
    indicator_map: object = None
    decision_dates: object = None
    rule_fns: object = None
    basket_order: object = None

    def on_init(self) -> None:
        if self.indicator_map is None:
            self.indicator_map = {}
        if self.decision_dates is None:
            self.decision_dates = set()
        if self.rule_fns is None:
            self.rule_fns = {}
        if self.basket_order is None:
            self.basket_order = list(BASKET_ORDER)
        self.buy_count = 0
        self.sell_count = 0
        self.write_log(f"FundDCA init rule={self.rule_name}")

    def on_trade(self, trade: TradeData) -> None:
        if trade.direction == Direction.LONG:
            self.buy_count += 1
        else:
            self.sell_count += 1

    def on_bars(self, bars: dict[str, BarData]) -> None:
        if not bars:
            return
        # 取当日日期（各标的同一交易日）
        any_bar = next(iter(bars.values()))
        day = any_bar.datetime.strftime("%Y-%m-%d")
        if day not in self.decision_dates:
            return

        cash = self.get_cash_available()

        # 1) 卖出
        for vt in self.basket_order:
            bar = bars.get(vt)
            if not bar:
                continue
            pos = self.get_pos(vt)
            row = self.indicator_map.get((day, vt))
            if row is None:
                self.set_target(vt, pos)
                continue
            fn = self.rule_fns.get(vt) or rule_z
            sig = fn(row)
            if sig.sell_action == SELL_FLAT and pos > 0:
                self.set_target(vt, 0)
                turnover = bar.close_price * pos
                cost = turnover * COMMISSION_RATE_SELL
                cash += turnover - cost
            elif sig.sell_action == SELL_HALF and pos > 0:
                target = round_lot(pos / 2, self.min_lot)
                # 若减半后仍等于原仓（不足两手），则清掉一手或全清
                if target >= pos:
                    target = max(0, pos - self.min_lot)
                    target = round_lot(target, self.min_lot)
                sell_vol = pos - target
                self.set_target(vt, target)
                turnover = bar.close_price * sell_vol
                cost = turnover * COMMISSION_RATE_SELL
                cash += turnover - cost
            else:
                self.set_target(vt, pos)

        # 2) 买入（固定顺序，共用现金）
        for vt in self.basket_order:
            bar = bars.get(vt)
            if not bar or bar.close_price <= 0:
                continue
            row = self.indicator_map.get((day, vt))
            if row is None:
                continue
            fn = self.rule_fns.get(vt) or rule_z
            sig = fn(row)
            if sig.sell_action != SELL_NONE:
                continue
            mult = sig.buy_mult
            if mult <= 0:
                continue
            budget = min(self.weekly_budget * mult, cash)
            if budget < bar.close_price * self.min_lot:
                continue
            add = round_lot(budget / bar.close_price, self.min_lot)
            if add <= 0:
                continue
            pos = self.get_target(vt)  # 卖出后目标
            self.set_target(vt, pos + add)
            turnover = bar.close_price * add
            cost = turnover * COMMISSION_RATE_BUY
            cash -= turnover + cost

        self.execute_trading(bars, price_add=self.price_add_pct)


def run_one(
    lab: AlphaLab,
    vt_symbols: list[str],
    signal_df: pl.DataFrame,
    setting: dict,
    start: str,
    end: str,
) -> tuple[dict, FundDcaStrategy]:
    engine = BacktestingEngine(lab)
    engine.set_parameters(
        vt_symbols=vt_symbols,
        interval=Interval.DAILY,
        start=datetime.strptime(start, "%Y-%m-%d"),
        end=datetime.strptime(end, "%Y-%m-%d"),
        capital=INITIAL_CAPITAL,
        risk_free=0.0,
        annual_days=ANNUAL_TRADING_DAYS,
    )
    engine.add_strategy(FundDcaStrategy, setting, signal_df)
    engine.load_data()
    engine.run_backtesting()
    engine.calculate_result()
    try:
        stats = engine.calculate_statistics()
    except AttributeError:
        stats = {}
    strategy = engine.strategy
    assert isinstance(strategy, FundDcaStrategy)
    return stats, strategy


def pick_stats(stats: dict, strategy: FundDcaStrategy) -> dict:
    keys = [
        "annual_return", "total_return", "sharpe_ratio", "max_ddpercent",
        "return_drawdown_ratio", "end_balance", "total_trade_count",
    ]
    out = {k: stats.get(k, float("nan")) for k in keys}
    out["buy_count"] = strategy.buy_count
    out["sell_count"] = strategy.sell_count
    return out


def print_table(rows: list[tuple[str, dict]]) -> None:
    headers = [
        "规则", "年化%", "总收益%", "夏普", "最大回撤%", "收益回撤比",
        "结束资金", "成交", "买次", "卖次",
    ]
    print("\n" + " | ".join(headers))
    print("-" * 110)
    for name, s in rows:
        label = f"{name}:{RULE_LABELS.get(name, '')}"
        print(
            f"{label:16s} | "
            f"{_fmt(s.get('annual_return')):>7} | "
            f"{_fmt(s.get('total_return')):>8} | "
            f"{_fmt(s.get('sharpe_ratio')):>5} | "
            f"{_fmt(s.get('max_ddpercent')):>8} | "
            f"{_fmt(s.get('return_drawdown_ratio')):>8} | "
            f"{_fmt(s.get('end_balance'), 0):>10} | "
            f"{_fmt(s.get('total_trade_count'), 0):>4} | "
            f"{s.get('buy_count', 0):>4} | "
            f"{s.get('sell_count', 0):>4}"
        )


def _fmt(v: object, nd: int = 2) -> str:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "nan"
    if nd == 0:
        return f"{x:,.0f}"
    return f"{x:.2f}"


def main() -> None:
    today = data_end_date()
    default_start = (datetime.strptime(today, "%Y-%m-%d") - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
    ap = argparse.ArgumentParser(description="分篮子 ETF 智能定投回测")
    ap.add_argument("--start", default=default_start, help="回测开始日")
    ap.add_argument("--end", default=today, help="回测结束日")
    ap.add_argument(
        "--rules",
        default="Z,A,B,C,D",
        help="逗号分隔规则组，默认 Z,A,B,C,D",
    )
    args = ap.parse_args()
    start, end = args.start, args.end
    rule_names = [x.strip().upper() for x in args.rules.split(",") if x.strip()]

    lab = AlphaLab(ALPHA_LAB_PATH)
    setup_contracts(lab)
    vt_symbols = list(BASKET_ORDER)

    print(f"[1/4] 下载 ETF 日线 ({DATA_WARMUP_START} → {end}) …")
    download_daily_data(lab, ETF_LIST, DATA_WARMUP_START)

    print(f"[2/4] 预计算指标 + 决策日 [{start} ~ {end}] …")
    indicator_map, val_notes = build_indicator_map(lab, vt_symbols, DATA_WARMUP_START, end)
    decision_dates = build_decision_dates(lab, vt_symbols, start, end)
    signal_df = build_dummy_signal_df(lab, vt_symbols, start, end)
    print(
        f"  指标点: {len(indicator_map)}  决策周数: {len(decision_dates)}  "
        f"信号行: {len(signal_df)}"
    )
    print(f"  估值来源: {val_notes}")

    print("[3/4] 回测各规则组 …")
    results: list[tuple[str, dict]] = []
    raw: dict[str, dict] = {}
    for name in rule_names:
        if name not in RULE_BUILDERS:
            print(f"  跳过未知规则 {name}")
            continue
        builder = RULE_BUILDERS[name]
        rule_fns = {vt: builder(vt) for vt in vt_symbols}
        setting = {
            "rule_name": name,
            "weekly_budget": WEEKLY_BUDGET,
            "price_add_pct": PRICE_ADD_PCT,
            "min_lot": MIN_LOT,
            "indicator_map": indicator_map,
            "decision_dates": decision_dates,
            "rule_fns": rule_fns,
            "basket_order": list(BASKET_ORDER),
        }
        print(f"  → {name} {RULE_LABELS.get(name, '')}")
        stats, strategy = run_one(lab, vt_symbols, signal_df, setting, start, end)
        picked = pick_stats(stats, strategy)
        results.append((name, picked))
        raw[name] = picked

    print("[4/4] 对比")
    print_table(results)

    payload = {
        "start": start,
        "end": end,
        "capital": INITIAL_CAPITAL,
        "weekly_budget": WEEKLY_BUDGET,
        "etfs": [{"vt_symbol": f"{c}.{e}", "name": n} for c, e, n in ETF_LIST],
        "valuation_notes": val_notes,
        "decision_weeks": len(decision_dates),
        "rules": raw,
    }
    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已写入 {RESULT_PATH}")


if __name__ == "__main__":
    main()
