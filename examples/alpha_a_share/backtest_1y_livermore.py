"""
利弗莫尔趋势管仓一年回测（20万 + 最多5只 + 单次买入≥1万）

同区间强制对比：
  基准 A: ML 等权 Top5
  基准 B: ML 等权 Top5 + 移动止盈（A=15% / B=8%，止损 7%）
  本策略: ML Top5 候选 + 利弗莫尔管仓（加仓间距 X 网格）

用法：
  cd /Users/chendi/project/vnpy
  .venv/bin/python examples/alpha_a_share/backtest_1y_livermore.py
  # Qlib 信号（同规则对比，需已导出 qlib_pred_*）：
  .venv/bin/python examples/alpha_a_share/backtest_1y_livermore.py --signal-source qlib
  # 读已有 lgb_pred_*（不重训）：
  .venv/bin/python examples/alpha_a_share/backtest_1y_livermore.py --signal-source file
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta

import polars as pl

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

from vnpy.alpha import AlphaLab, AlphaStrategy, BacktestingEngine
from vnpy.alpha.dataset import Segment
from vnpy.alpha.dataset.datasets.alpha_158 import Alpha158
from vnpy.alpha.model.lgb_model import LGBAlphaModel
from vnpy.trader.constant import Direction, Interval
from vnpy.trader.object import BarData, TradeData

from backtest_replay_store import save_engine_replay
from backtest_sizing import (
    DEFAULT_SIZING_MODE,
    EQUITY15_FRAC,
    EQUITY20_FRAC,
    EQUITY_ADD_MODES,
    FIXED10K_MAX_NOTIONAL,
    FIXED10K_TARGET_NOTIONAL,
    FIXED15K_MAX_NOTIONAL,
    FIXED15K_TARGET_NOTIONAL,
    SIZING_EQUITY15,
    SIZING_EQUITY20,
    SIZING_FIXED10K,
    SIZING_FIXED15K,
    SIZING_LEGACY,
    SIZING_LEGACY_MIN0,
    VALID_SIZING_MODES,
    is_add_enabled,
    plan_add_buy,
    plan_entry_buy,
    summarize_exposure,
    summarize_round_trips,
    zero_trade_stats,
)
from datafeed import download_daily_data
from livermore_rules import (
    ADD_NOTIONAL_FRAC,
    ADD_SPACING_GRID,
    ADD_SPACING_PCT,
    BREAKOUT_WINDOW,
    BUY_NOTIONAL_MIN,
    EARLY_ZONE_ARM_PCT,
    EARLY_ZONE_GIVEBACK_PCT,
    EARLY_ZONE_GIVEBACK_WHEN_ON,
    INITIAL_CAPITAL,
    MAX_HOLDINGS,
    MAX_PYRAMID_STAGE,
    MIN_LOT,
    PYRAMID_FRACTIONS,
    STOP_LOSS_PCT,
    TRAIL_ACTIVATE_PCT,
    TRAIL_PULLBACK_PCT,
    TRAIL_RESET_HIGH_ON_HALF,
    LIVERMORE_TOP_N as TOP_N,
    early_zone_off_setting,
    early_zone_on_setting,
    format_early_zone_recommendation,
    official_livermore_setting,
    recommend_early_zone,
    rules_summary,
)
from signal_source import load_signal_parquet, resolve_prefix
from stock_universe import STOCK_LIST


ALPHA_LAB_PATH = os.path.join(PROJECT_DIR, "alpha_data")

BACKTEST_START = "2025-06-29"
BACKTEST_END = "2026-06-29"
TRAIN_START = "2023-01-01"
TRAIN_END = "2025-06-28"

LOOKBACK_DAYS = 90
ANNUAL_TRADING_DAYS = 250

# 现行 A 股常见口径：佣金万2（买卖）、印花税万5（仅卖）、过户费十万分之一（买卖）；不免最低5元
COMMISSION_RATE = 0.0002
STAMP_TAX_RATE = 0.0005
TRANSFER_FEE_RATE = 0.00001


def buy_fee_rate(
    commission: float = COMMISSION_RATE,
    transfer: float = TRANSFER_FEE_RATE,
) -> float:
    return commission + transfer


def sell_fee_rate(
    commission: float = COMMISSION_RATE,
    stamp: float = STAMP_TAX_RATE,
    transfer: float = TRANSFER_FEE_RATE,
) -> float:
    return commission + stamp + transfer


COMMISSION_RATE_BUY = buy_fee_rate()
COMMISSION_RATE_SELL = sell_fee_rate()

# 早期区回撤网格 / 固定锁利线：仅实验脚本使用
EARLY_ZONE_MAX_PCT = TRAIL_ACTIVATE_PCT
EARLY_ZONE_PULLBACK_GRID = [0.02, 0.03, 0.05, 0.08, 0.10]
PROFIT_LOCK_ARM_PCT = 0.03
PROFIT_LOCK_EXIT_PCT = 0.01


def round_lot(shares: float | int, lot: int = MIN_LOT) -> int:
    """向下取整到整手；不足一手则为 0"""
    s = int(shares)
    if s < lot:
        return 0
    return s // lot * lot


def buy_shares_for_notional(notional: float, price: float) -> int:
    """按名义金额换算整手股数；不足 BUY_NOTIONAL_MIN 则不下单。"""
    if price <= 0 or notional < BUY_NOTIONAL_MIN:
        return 0
    return round_lot(notional / price)


def select_top_n_ordered(signal: pl.DataFrame, n: int = TOP_N) -> tuple[list[str], int]:
    if signal.is_empty():
        return [], 1
    signal = signal.sort("signal", descending=True)
    n_long = max(1, min(n, len(signal)))
    return signal.head(n_long)["vt_symbol"].to_list(), n_long


def select_top_n(signal: pl.DataFrame, n: int = TOP_N) -> tuple[set[str], int]:
    ordered, n_long = select_top_n_ordered(signal, n)
    return set(ordered), n_long


def build_dataset_df(lab, vt_symbols, start, end, lookback_days):
    start_dt = datetime.strptime(start, "%Y-%m-%d") - timedelta(days=lookback_days)
    end_dt = datetime.strptime(end, "%Y-%m-%d")

    records = []
    for vt_symbol in vt_symbols:
        bars = lab.load_bar_data(vt_symbol, Interval.DAILY, start_dt, end_dt)
        if not bars:
            continue
        for bar in bars:
            records.append({
                "datetime": bar.datetime,
                "vt_symbol": vt_symbol,
                "open": bar.open_price,
                "high": bar.high_price,
                "low": bar.low_price,
                "close": bar.close_price,
                "volume": bar.volume,
                "turnover": bar.turnover,
                "open_interest": bar.open_interest or 0.0,
            })

    df = pl.DataFrame(records).sort(["datetime", "vt_symbol"])
    first_close = df.group_by("vt_symbol").agg(pl.col("close").first().alias("close_0"))
    df = df.join(first_close, on="vt_symbol")
    for col in ("open", "high", "low", "close"):
        df = df.with_columns((pl.col(col) / pl.col("close_0")).alias(col))
    df = df.with_columns(
        ((pl.col("turnover") / (pl.col("volume") + 1e-12)) / pl.col("close_0")).alias("vwap")
    )
    df = df.drop("close_0")
    numeric_cols = [c for c in df.columns if c not in ("datetime", "vt_symbol")]
    mask = df.select(pl.sum_horizontal(pl.col(c) for c in numeric_cols)) == 0
    df = df.with_columns(
        [pl.when(mask.to_series()).then(float("nan")).otherwise(pl.col(c)).alias(c)
         for c in numeric_cols]
    )
    return df


def setup_contracts(
    lab: AlphaLab,
    *,
    long_rate: float | None = None,
    short_rate: float | None = None,
) -> None:
    buy = COMMISSION_RATE_BUY if long_rate is None else long_rate
    sell = COMMISSION_RATE_SELL if short_rate is None else short_rate
    for code, exchange_str, _name in STOCK_LIST:
        lab.add_contract_setting(
            f"{code}.{exchange_str}",
            long_rate=buy,
            short_rate=sell,
            size=1,
            pricetick=0.01,
        )


def update_cost_and_high(strategy, trade: TradeData) -> None:
    vt_symbol = trade.vt_symbol
    if trade.direction == Direction.LONG:
        old_pos = strategy.get_pos(vt_symbol) - trade.volume
        old_cost = strategy.cost_basis.get(vt_symbol, 0.0)
        if old_pos <= 0:
            strategy.cost_basis[vt_symbol] = trade.price
            strategy.high_price[vt_symbol] = trade.price
        else:
            total = old_pos * old_cost + trade.volume * trade.price
            strategy.cost_basis[vt_symbol] = total / (old_pos + trade.volume)
            strategy.high_price[vt_symbol] = max(
                strategy.high_price.get(vt_symbol, trade.price), trade.price
            )
        if hasattr(strategy, "last_buy_price"):
            strategy.last_buy_price[vt_symbol] = trade.price
    elif trade.direction == Direction.SHORT:
        if strategy.get_pos(vt_symbol) <= 0:
            strategy.cost_basis.pop(vt_symbol, None)
            strategy.high_price.pop(vt_symbol, None)
            for attr in (
                "last_buy_price",
                "first_notional",
                "pyramid_stage",
                "trail_armed",
                "halved",
                "profit_lock_armed",
            ):
                mapping = getattr(strategy, attr, None)
                if isinstance(mapping, dict):
                    mapping.pop(vt_symbol, None)


class EqualWeightStrategy(AlphaStrategy):
    """基准 A：ML 等权 TopN + 整手"""

    price_add_pct = 0.003

    def on_init(self) -> None:
        self.write_log(f"基准A 等权策略初始化 Top{TOP_N} 整手{MIN_LOT}")

    def on_bars(self, bars: dict[str, BarData]) -> None:
        signal = self.get_signal()
        if signal.is_empty():
            return
        long_set, n_long = select_top_n(signal)
        capital_per_stock = self.get_portfolio_value() / n_long
        for vt_symbol, bar in bars.items():
            if vt_symbol in long_set and bar.close_price > 0:
                self.set_target(vt_symbol, round_lot(capital_per_stock / bar.close_price))
            else:
                self.set_target(vt_symbol, 0)
        self.execute_trading(bars, price_add=self.price_add_pct)

    def on_trade(self, trade: TradeData) -> None:
        pass


class TrailEqualWeightStrategy(AlphaStrategy):
    """基准 B：ML 等权 TopN + 移动止盈全清（无减半）+ 整手"""

    price_add_pct = 0.003
    stop_loss_pct = STOP_LOSS_PCT
    trail_activate_pct = TRAIL_ACTIVATE_PCT
    trail_pullback_pct = TRAIL_PULLBACK_PCT

    def on_init(self) -> None:
        self.cost_basis: dict[str, float] = {}
        self.high_price: dict[str, float] = {}
        self.last_buy_price: dict[str, float] = {}
        self.trail_armed: dict[str, bool] = {}
        self.write_log(
            f"基准B 移动止盈初始化 Top{TOP_N} SL={self.stop_loss_pct:.0%} "
            f"A={self.trail_activate_pct:.0%} B={self.trail_pullback_pct:.0%}"
        )

    def on_bars(self, bars: dict[str, BarData]) -> None:
        sell_set: set[str] = set()
        for vt_symbol, bar in bars.items():
            pos = self.get_pos(vt_symbol)
            if pos <= 0:
                self.cost_basis.pop(vt_symbol, None)
                self.high_price.pop(vt_symbol, None)
                self.trail_armed.pop(vt_symbol, None)
                continue
            cost = self.cost_basis.get(vt_symbol, 0.0)
            if cost <= 0:
                continue
            peak = max(self.high_price.get(vt_symbol, bar.high_price), bar.high_price)
            self.high_price[vt_symbol] = peak
            pnl = (bar.close_price - cost) / cost
            if pnl <= -self.stop_loss_pct:
                sell_set.add(vt_symbol)
                continue
            if (peak - cost) / cost >= self.trail_activate_pct:
                self.trail_armed[vt_symbol] = True
            if self.trail_armed.get(vt_symbol) and peak > 0:
                if (peak - bar.close_price) / peak >= self.trail_pullback_pct:
                    sell_set.add(vt_symbol)

        signal = self.get_signal()
        long_set, n_long = select_top_n(signal)
        effective = long_set - sell_set
        n_eff = max(1, len(effective)) if effective else n_long
        capital_per_stock = self.get_portfolio_value() / n_eff
        for vt_symbol, bar in bars.items():
            if vt_symbol in sell_set:
                self.set_target(vt_symbol, 0)
            elif vt_symbol in effective and bar.close_price > 0:
                self.set_target(vt_symbol, round_lot(capital_per_stock / bar.close_price))
            else:
                self.set_target(vt_symbol, 0)
        self.execute_trading(bars, price_add=self.price_add_pct)

    def on_trade(self, trade: TradeData) -> None:
        update_cost_and_high(self, trade)


class LivermoreStrategy(AlphaStrategy):
    """ML 候选 + 利弗莫尔：突破建仓、金字塔加仓、止损清仓、回撤先减半再清"""

    price_add_pct = 0.003
    breakout_window = BREAKOUT_WINDOW
    add_spacing_pct = 0.08
    stop_loss_pct = STOP_LOSS_PCT
    trail_activate_pct = TRAIL_ACTIVATE_PCT
    trail_pullback_pct = TRAIL_PULLBACK_PCT
    pyramid_fractions = PYRAMID_FRACTIONS
    profit_lock_arm_pct = 0.0   # >0 启用：峰值浮盈达此比例后武装
    profit_lock_exit_pct = 0.0  # 武装后浮盈回落至此比例 → 清仓（固定线模式）
    early_zone_pullback_pct = 0.0  # >0 启用：+arm~+trail 区间从高点回撤此比例 → 清仓
    early_zone_giveback_pct = 0.0  # >0 启用：早期区吐回峰值利润的此比例 → 清仓
    trail_giveback_pct = 0.0       # >0 启用：+15% 后吐回峰值利润的此比例 → 减半/清
    # True：减半当日把持仓高点收到减半价，剩仓再从新高点回撤 trail_pullback 才清
    trail_reset_high_on_half = TRAIL_RESET_HIGH_ON_HALF
    # True：减半后仍允许按原加仓逻辑加仓（stage<MAX 且相对 last_buy 涨满间距）；官方默认 False
    allow_add_after_half = False
    # True（方案1）：减半时 last_buy←减半价、stage←1，且减半后仍可按间距加仓；官方默认 False
    reset_add_anchor_on_half = False
    # True（方案4）：减半后清 halved，高点/加仓锚点收到减半价、stage←1，剩仓当新仓再走加仓→减半
    restart_cycle_on_half = False
    # 回测仓位模式：fixed10k（默认）或 legacy
    sizing_mode: str = DEFAULT_SIZING_MODE
    fixed_target_notional: float = FIXED10K_TARGET_NOTIONAL
    fixed_max_notional: float = FIXED10K_MAX_NOTIONAL

    def on_init(self) -> None:
        if self.sizing_mode not in VALID_SIZING_MODES:
            raise ValueError(
                f"不支持的 sizing_mode={self.sizing_mode!r}，可选: {VALID_SIZING_MODES}"
            )
        self.cost_basis: dict[str, float] = {}
        self.high_price: dict[str, float] = {}
        self.last_buy_price: dict[str, float] = {}
        self.first_notional: dict[str, float] = {}
        self.pyramid_stage: dict[str, int] = {}
        self.trail_armed: dict[str, bool] = {}
        self.halved: dict[str, bool] = {}
        self.profit_lock_armed: dict[str, bool] = {}
        self.close_history: dict[str, list[float]] = defaultdict(list)
        self.entry_count = 0
        self.add_count = 0
        self.add_skip_insufficient_cash_count = 0
        self.add_skip_max_notional_count = 0
        self.entry_skip_insufficient_cash_count = 0
        self.entry_skip_max_notional_count = 0
        self.half_count = 0
        self.stop_count = 0
        self.trail_clear_count = 0
        self.profit_lock_count = 0
        self.early_zone_exit_count = 0
        self.daily_pos_ratios: list[float] = []
        self.daily_cash_ratios: list[float] = []
        self.daily_holding_counts: list[int] = []
        self.min_cash: float = float("inf")
        self._bar_reason: dict[str, str] = {}
        self.trade_reason_by_id: dict[str, str] = {}
        self.pending_exit_trigger: dict[str, dict] = {}
        self.exit_trigger_by_tradeid: dict[str, dict] = {}
        lock_msg = ""
        if self.early_zone_giveback_pct > 0:
            lock_msg = (
                f" 早期区={self.profit_lock_arm_pct:.0%}~{self.trail_activate_pct:.0%}"
                f" 吐回利润{self.early_zone_giveback_pct:.0%}清"
            )
        elif self.early_zone_pullback_pct > 0:
            lock_msg = (
                f" 早期区={self.profit_lock_arm_pct:.0%}~{self.trail_activate_pct:.0%}"
                f" 回撤{self.early_zone_pullback_pct:.0%}清"
            )
        elif self.profit_lock_arm_pct > 0 and self.profit_lock_exit_pct > 0:
            lock_msg = (
                f" 盈利锁利={self.profit_lock_arm_pct:.0%}→{self.profit_lock_exit_pct:.0%}"
            )
        trail_msg = (
            f" 移动吐回{self.trail_giveback_pct:.0%}"
            if self.trail_giveback_pct > 0
            else f" 移动A/B={self.trail_activate_pct:.0%}/{self.trail_pullback_pct:.0%}"
        )
        if self.trail_reset_high_on_half:
            trail_msg += " 减半后高点重算"
        if self.sizing_mode == SIZING_FIXED10K:
            sizing_msg = f" 仓位={SIZING_FIXED10K}(目标{self.fixed_target_notional:.0f}/上限{self.fixed_max_notional:.0f})"
        elif self.sizing_mode == SIZING_FIXED15K:
            sizing_msg = f" 仓位={SIZING_FIXED15K}(目标{FIXED15K_TARGET_NOTIONAL:.0f}/上限{FIXED15K_MAX_NOTIONAL:.0f})"
        elif self.sizing_mode in EQUITY_ADD_MODES:
            eq_frac, add_mult = EQUITY_ADD_MODES[self.sizing_mode]
            sizing_msg = f" 仓位={self.sizing_mode}(权益{eq_frac:.0%}/加仓{add_mult:.1f}x/上限1.2x)"
        elif self.sizing_mode == SIZING_LEGACY_MIN0:
            sizing_msg = f" 仓位={SIZING_LEGACY_MIN0}(现金÷空槽/加仓{ADD_NOTIONAL_FRAC:.0%}/无最低额)"
        else:
            sizing_msg = f" 仓位={SIZING_LEGACY}(现金÷空槽/加仓{ADD_NOTIONAL_FRAC:.0%})"
        self.write_log(
            f"利弗莫尔策略初始化 N={self.breakout_window} X={self.add_spacing_pct:.0%} "
            f"金字塔={self.pyramid_fractions} SL={self.stop_loss_pct:.0%}"
            f"{trail_msg}{lock_msg}{sizing_msg}"
        )

    def _reset_symbol(self, vt_symbol: str) -> None:
        self.cost_basis.pop(vt_symbol, None)
        self.high_price.pop(vt_symbol, None)
        self.last_buy_price.pop(vt_symbol, None)
        self.first_notional.pop(vt_symbol, None)
        self.pyramid_stage.pop(vt_symbol, None)
        self.trail_armed.pop(vt_symbol, None)
        self.halved.pop(vt_symbol, None)
        self.profit_lock_armed.pop(vt_symbol, None)
        self.pending_exit_trigger.pop(vt_symbol, None)

    def _record_exit_trigger(self, vt_symbol: str, bar: BarData, cost: float, reason: str) -> None:
        cur_day = bar.datetime.strftime("%Y-%m-%d") if hasattr(bar.datetime, "strftime") else str(bar.datetime)[:10]
        if vt_symbol not in self.pending_exit_trigger:
            self.pending_exit_trigger[vt_symbol] = {
                "first_trigger_date": cur_day,
                "trigger_close": float(bar.close_price),
                "trigger_cost": float(cost),
                "exit_reason": reason,
                "trigger_days": 1,
            }
        else:
            self.pending_exit_trigger[vt_symbol]["trigger_days"] += 1

    def _get_buy_rate(self, vt_symbol: str) -> float:
        engine = getattr(self, "strategy_engine", None)
        rates = getattr(engine, "long_rates", None) or {}
        return float(rates.get(vt_symbol, COMMISSION_RATE_BUY))

    def _get_pricetick(self, vt_symbol: str) -> float:
        engine = getattr(self, "strategy_engine", None)
        ticks = getattr(engine, "priceticks", None) or {}
        return float(ticks.get(vt_symbol, 0.01))

    def _record_daily_exposure(self, bars: dict[str, BarData]) -> None:
        cash = float(self.get_cash_available())
        holding = float(self.get_holding_value())
        equity = cash + holding
        self.min_cash = min(self.min_cash, cash)
        if equity > 0:
            self.daily_pos_ratios.append(holding / equity)
            self.daily_cash_ratios.append(cash / equity)
        self.daily_holding_counts.append(
            sum(1 for vt in bars if self.get_pos(vt) > 0)
        )

    def _try_plan_entry(
        self,
        vt_symbol: str,
        price: float,
        remaining_cash: float,
        open_budget_legacy: float,
        *,
        scale: float = 1.0,
        equity: float | None = None,
    ) -> tuple[int, float]:
        eq = float(self.get_portfolio_value()) if equity is None else float(equity)
        sh, cash_used, skip_reason = plan_entry_buy(
            sizing_mode=self.sizing_mode,
            price=price,
            remaining_cash=remaining_cash,
            open_budget_legacy=open_budget_legacy,
            price_add_pct=self.price_add_pct,
            buy_rate=self._get_buy_rate(vt_symbol),
            pricetick=self._get_pricetick(vt_symbol),
            min_lot=MIN_LOT,
            target_notional=self.fixed_target_notional,
            max_notional=self.fixed_max_notional,
            legacy_min_notional=BUY_NOTIONAL_MIN,
            scale=scale,
            equity=eq,
        )
        if sh >= MIN_LOT:
            return sh, max(0.0, remaining_cash - cash_used)
        if skip_reason == "insufficient_cash":
            self.entry_skip_insufficient_cash_count += 1
        elif skip_reason == "max_notional":
            self.entry_skip_max_notional_count += 1
        return 0, remaining_cash

    def _manage_held_positions(
        self,
        bars: dict[str, BarData],
        targets: dict[str, int],
        reasons: dict[str, str],
        remaining_cash: float,
        add_budget_legacy: float,
        *,
        include_early_zone: bool = True,
        include_extended_half_modes: bool = True,
    ) -> float:
        add_candidates: list[tuple[float, str, float, float, bool]] = []
        equity = float(self.get_portfolio_value())
        add_enabled = is_add_enabled(
            self.sizing_mode,
            fixed_target_notional=self.fixed_target_notional,
            legacy_add_frac=ADD_NOTIONAL_FRAC,
        )

        for vt_symbol, bar in bars.items():
            pos = self.get_pos(vt_symbol)
            price = bar.close_price
            if pos <= 0 or price <= 0:
                continue

            cost = self.cost_basis.get(vt_symbol, 0.0)
            if cost <= 0:
                targets[vt_symbol] = round_lot(pos)
                continue

            peak = max(self.high_price.get(vt_symbol, bar.high_price), bar.high_price)
            self.high_price[vt_symbol] = peak

            pnl = (price - cost) / cost
            if pnl <= -self.stop_loss_pct:
                targets[vt_symbol] = 0
                reasons[vt_symbol] = f"止损{self.stop_loss_pct:.0%}清仓"
                self._record_exit_trigger(vt_symbol, bar, cost, reasons[vt_symbol])
                self.stop_count += 1
                continue

            peak_pnl = (peak - cost) / cost
            if include_early_zone:
                in_early_zone = (
                    self.profit_lock_arm_pct <= peak_pnl < self.trail_activate_pct
                )
                if in_early_zone and peak > cost:
                    if self.early_zone_giveback_pct > 0:
                        if (peak - price) >= (peak - cost) * self.early_zone_giveback_pct:
                            targets[vt_symbol] = 0
                            reasons[vt_symbol] = (
                                f"早期区吐回峰值利润{self.early_zone_giveback_pct:.0%}清仓"
                            )
                            self._record_exit_trigger(vt_symbol, bar, cost, reasons[vt_symbol])
                            self.early_zone_exit_count += 1
                            continue
                    elif self.early_zone_pullback_pct > 0 and peak > 0:
                        pullback = (peak - price) / peak
                        if pullback >= self.early_zone_pullback_pct:
                            targets[vt_symbol] = 0
                            reasons[vt_symbol] = (
                                f"早期区从高点回撤{self.early_zone_pullback_pct:.0%}清仓"
                            )
                            self._record_exit_trigger(vt_symbol, bar, cost, reasons[vt_symbol])
                            self.early_zone_exit_count += 1
                            continue

                if (
                    self.profit_lock_arm_pct > 0
                    and self.profit_lock_exit_pct > 0
                    and self.early_zone_pullback_pct <= 0
                    and self.early_zone_giveback_pct <= 0
                ):
                    if peak_pnl >= self.profit_lock_arm_pct:
                        self.profit_lock_armed[vt_symbol] = True
                    if self.profit_lock_armed.get(vt_symbol) and pnl <= self.profit_lock_exit_pct:
                        targets[vt_symbol] = 0
                        reasons[vt_symbol] = (
                            f"盈利锁利回落至{self.profit_lock_exit_pct:.0%}清仓"
                        )
                        self._record_exit_trigger(vt_symbol, bar, cost, reasons[vt_symbol])
                        self.profit_lock_count += 1
                        continue

            if peak_pnl >= self.trail_activate_pct:
                self.trail_armed[vt_symbol] = True

            if self.trail_armed.get(vt_symbol) and peak > cost:
                if include_extended_half_modes and self.trail_giveback_pct > 0:
                    hit = (peak - price) >= (peak - cost) * self.trail_giveback_pct
                    trail_desc = f"移动止盈吐回峰值利润{self.trail_giveback_pct:.0%}"
                else:
                    hit = peak > 0 and (peak - price) / peak >= self.trail_pullback_pct
                    trail_desc = (
                        f"移动止盈激活{self.trail_activate_pct:.0%}"
                        f"后回撤{self.trail_pullback_pct:.0%}"
                    )
                if hit:
                    if include_extended_half_modes and self.restart_cycle_on_half:
                        half = round_lot(pos // 2)
                        targets[vt_symbol] = half
                        self.half_count += 1
                        if half <= 0:
                            reasons[vt_symbol] = f"{trail_desc}清仓"
                            self._record_exit_trigger(vt_symbol, bar, cost, reasons[vt_symbol])
                            self.trail_clear_count += 1
                        else:
                            self.halved[vt_symbol] = False
                            self.high_price[vt_symbol] = price
                            self.last_buy_price[vt_symbol] = price
                            self.pyramid_stage[vt_symbol] = 1
                            reasons[vt_symbol] = f"{trail_desc}减半并开新周期"
                        continue

                    if not self.halved.get(vt_symbol, False):
                        half = round_lot(pos // 2)
                        targets[vt_symbol] = half
                        self.halved[vt_symbol] = True
                        self.half_count += 1
                        if half <= 0:
                            reasons[vt_symbol] = f"{trail_desc}清仓"
                            self._record_exit_trigger(vt_symbol, bar, cost, reasons[vt_symbol])
                            self.trail_clear_count += 1
                        else:
                            note = f"{trail_desc}减半"
                            if self.trail_reset_high_on_half:
                                self.high_price[vt_symbol] = price
                                note += "并重算高点"
                            if include_extended_half_modes and self.reset_add_anchor_on_half:
                                self.last_buy_price[vt_symbol] = price
                                self.pyramid_stage[vt_symbol] = 1
                                note += "并重置加仓锚点"
                            reasons[vt_symbol] = note
                    else:
                        targets[vt_symbol] = 0
                        reasons[vt_symbol] = f"{trail_desc}减半后再清仓"
                        self._record_exit_trigger(vt_symbol, bar, cost, reasons[vt_symbol])
                        self.trail_clear_count += 1
                    continue

            targets[vt_symbol] = round_lot(pos)

            stage = self.pyramid_stage.get(vt_symbol, 1)
            halved = self.halved.get(vt_symbol, False)
            can_add = (
                (not halved)
                or (
                    include_extended_half_modes
                    and (self.allow_add_after_half or self.reset_add_anchor_on_half)
                )
            )
            if add_enabled and can_add and stage < MAX_PYRAMID_STAGE:
                last_buy = self.last_buy_price.get(vt_symbol, cost)
                if last_buy > 0 and price >= last_buy * (1.0 + self.add_spacing_pct):
                    gain_ratio = price / last_buy
                    add_candidates.append((gain_ratio, vt_symbol, price, pos, halved))

        # 按相对上次买入涨幅降序、代码升序规划加仓，并扣减占用现金
        add_candidates.sort(key=lambda item: (-item[0], item[1]))
        for _gain_ratio, vt_symbol, price, pos, halved in add_candidates:
            first_notional = self.first_notional.get(vt_symbol, 0.0)
            if first_notional <= 0:
                first_notional = float(self.cost_basis.get(vt_symbol, 0.0)) * float(pos)
            add_sh, cash_used, skip_reason = plan_add_buy(
                sizing_mode=self.sizing_mode,
                price=price,
                remaining_cash=remaining_cash,
                first_notional=first_notional,
                add_budget_legacy=add_budget_legacy,
                price_add_pct=self.price_add_pct,
                buy_rate=self._get_buy_rate(vt_symbol),
                pricetick=self._get_pricetick(vt_symbol),
                min_lot=MIN_LOT,
                default_target_notional=self.fixed_target_notional,
                max_notional=self.fixed_max_notional,
                legacy_min_notional=BUY_NOTIONAL_MIN,
                equity=equity,
            )
            if add_sh >= MIN_LOT:
                remaining_cash = max(0.0, remaining_cash - cash_used)
                targets[vt_symbol] = round_lot(pos) + add_sh
                tag = "（减半后再加）" if halved else ""
                reasons[vt_symbol] = (
                    f"相对上次买入涨满{self.add_spacing_pct:.0%}加仓{tag}"
                )
            elif skip_reason == "insufficient_cash":
                self.add_skip_insufficient_cash_count += 1
            elif skip_reason == "max_notional":
                self.add_skip_max_notional_count += 1

        return remaining_cash

    def _is_breakout(self, vt_symbol: str, close: float) -> bool:
        hist = self.close_history[vt_symbol]
        window = hist[-self.breakout_window:]
        if len(window) < self.breakout_window:
            return False
        return close >= max(window) - 1e-12

    def on_bars(self, bars: dict[str, BarData]) -> None:
        self._record_daily_exposure(bars)
        for vt_symbol, bar in bars.items():
            if bar.close_price > 0:
                self.close_history[vt_symbol].append(bar.close_price)
                if len(self.close_history[vt_symbol]) > self.breakout_window + 5:
                    self.close_history[vt_symbol] = self.close_history[vt_symbol][
                        -(self.breakout_window + 5):
                    ]

        signal = self.get_signal()
        ordered_candidates, _n_slots = select_top_n_ordered(signal)

        n_held = sum(1 for vt in bars if self.get_pos(vt) > 0)
        slots_left = MAX_HOLDINGS - n_held
        remaining_cash = max(0.0, float(self.get_cash_available()))
        cash_usable = remaining_cash * 0.99  # legacy 略留手续费余量
        open_budget_legacy = (cash_usable / slots_left) if slots_left > 0 else 0.0
        add_budget_legacy = (
            cash_usable * ADD_NOTIONAL_FRAC
            if ADD_NOTIONAL_FRAC > 0
            else 0.0
        )

        targets: dict[str, int] = {vt: 0 for vt in bars}
        reasons: dict[str, str] = {}

        for vt_symbol, bar in bars.items():
            if self.get_pos(vt_symbol) <= 0:
                self._reset_symbol(vt_symbol)

        # 1) 先处理持仓（止损/止盈/加仓），加仓占用现金优先扣减
        remaining_cash = self._manage_held_positions(
            bars,
            targets,
            reasons,
            remaining_cash,
            add_budget_legacy,
        )

        # 2) 再按信号排序处理空仓突破建仓，扣减占用现金
        equity = float(self.get_portfolio_value())
        n_opening = 0
        for vt_symbol in ordered_candidates:
            if n_opening >= slots_left:
                break
            bar = bars.get(vt_symbol)
            if not bar or bar.close_price <= 0 or self.get_pos(vt_symbol) > 0:
                continue
            price = bar.close_price
            if self._is_breakout(vt_symbol, price):
                sh, remaining_cash = self._try_plan_entry(
                    vt_symbol,
                    price,
                    remaining_cash,
                    open_budget_legacy,
                    equity=equity,
                )
                if sh >= MIN_LOT:
                    self.pyramid_stage[vt_symbol] = 1
                    targets[vt_symbol] = sh
                    reasons[vt_symbol] = (
                        f"ML Top{TOP_N}+{self.breakout_window}日突破建仓"
                    )
                    n_opening += 1

        self._bar_reason = reasons
        for vt_symbol, bar in bars.items():
            self.set_target(vt_symbol, targets.get(vt_symbol, 0))
        self.execute_trading(bars, price_add=self.price_add_pct)

    def on_trade(self, trade: TradeData) -> None:
        vt_symbol = trade.vt_symbol
        reason = self._bar_reason.get(vt_symbol, "")
        if trade.direction == Direction.LONG:
            old_pos = self.get_pos(vt_symbol) - trade.volume
            if old_pos <= 0:
                self.entry_count += 1
                self.first_notional[vt_symbol] = float(trade.price) * float(trade.volume)
                self.pyramid_stage[vt_symbol] = 1
                self.trail_armed[vt_symbol] = False
                self.halved[vt_symbol] = False
                self.profit_lock_armed[vt_symbol] = False
                if not reason:
                    reason = f"ML Top{TOP_N}+{self.breakout_window}日突破建仓"
            else:
                self.add_count += 1
                self.pyramid_stage[vt_symbol] = MAX_PYRAMID_STAGE
                if not reason:
                    tag = "（减半后再加）" if self.halved.get(vt_symbol, False) else ""
                    reason = f"相对上次买入涨满{self.add_spacing_pct:.0%}加仓{tag}"
        elif trade.direction == Direction.SHORT:
            if not reason:
                reason = "策略卖出"
            if self.get_pos(vt_symbol) <= 0:
                trig = self.pending_exit_trigger.pop(vt_symbol, None)
                if trig and trade.tradeid:
                    self.exit_trigger_by_tradeid[str(trade.tradeid)] = trig
                    if getattr(trade, "vt_tradeid", None):
                        self.exit_trigger_by_tradeid[str(trade.vt_tradeid)] = trig
        elif not reason:
            reason = "策略卖出"
        if trade.tradeid:
            self.trade_reason_by_id[str(trade.tradeid)] = reason
            if getattr(trade, "vt_tradeid", None):
                self.trade_reason_by_id[str(trade.vt_tradeid)] = reason
        update_cost_and_high(self, trade)


def run_one(
    lab,
    vt_symbols,
    signal_df,
    strategy_class,
    setting: dict | None = None,
    *,
    capital: float | None = None,
    start: str | None = None,
    end: str | None = None,
):
    cap = float(INITIAL_CAPITAL if capital is None else capital)
    bt_start = BACKTEST_START if start is None else start
    bt_end = BACKTEST_END if end is None else end
    engine = BacktestingEngine(lab)
    engine.set_parameters(
        vt_symbols=vt_symbols,
        interval=Interval.DAILY,
        start=datetime.strptime(bt_start, "%Y-%m-%d"),
        end=datetime.strptime(bt_end, "%Y-%m-%d"),
        capital=cap,
        risk_free=0.0,
        annual_days=ANNUAL_TRADING_DAYS,
    )
    engine.add_strategy(strategy_class, setting or {}, signal_df)
    engine.load_data()
    engine.run_backtesting()
    engine.calculate_result()
    if not engine.trades:
        stats = zero_trade_stats(cap)
    else:
        try:
            stats = engine.calculate_statistics()
        except AttributeError:
            stats = zero_trade_stats(cap)
    return stats, engine


def pick_stats(stats: dict) -> dict:
    keys = [
        "annual_return", "total_return", "sharpe_ratio", "max_ddpercent",
        "return_drawdown_ratio", "end_balance", "total_trade_count",
    ]
    out: dict = {}
    for k in keys:
        val = stats.get(k, float("nan"))
        if k == "total_trade_count":
            try:
                out[k] = int(round(float(val)))
            except (TypeError, ValueError):
                out[k] = 0
        else:
            try:
                out[k] = float(val)
            except (TypeError, ValueError):
                out[k] = float("nan")
    return out


def _build_signal_df(lab, vt_symbols: list[str], signal_source: str) -> tuple[pl.DataFrame, str]:
    """
    返回 (signal_df, source_label)。
    vnpy=现场训练（默认）；qlib/file=读 parquet，不训练。
    """
    source = (signal_source or "vnpy").strip().lower()
    if source in ("qlib", "file"):
        prefix = resolve_prefix(source)
        signal_dir = os.path.join(ALPHA_LAB_PATH, "signal")
        print(f"\n[2/4] 加载信号 parquet: {prefix}_*  [{BACKTEST_START} ~ {BACKTEST_END}]")
        signal_df = load_signal_parquet(signal_dir, prefix, BACKTEST_START, BACKTEST_END)
        print(
            f"  信号记录数: {len(signal_df)}  "
            f"日期: {signal_df['datetime'].min()} ~ {signal_df['datetime'].max()}  "
            f"股票数: {signal_df['vt_symbol'].n_unique()}"
        )
        return signal_df, source

    print("\n[2/4] 构建因子 + 训练 LightGBM（默认 vnpy）...")
    df = build_dataset_df(lab, vt_symbols, TRAIN_START, BACKTEST_END, LOOKBACK_DAYS)
    print(f"  数据范围: {df['datetime'].min()} ~ {df['datetime'].max()}")
    print(f"  行数: {len(df)}, 股票数: {df['vt_symbol'].n_unique()}")

    dataset = Alpha158(
        df=df,
        train_period=(TRAIN_START, TRAIN_END),
        valid_period=(BACKTEST_START, BACKTEST_END),
        test_period=(BACKTEST_START, BACKTEST_END),
    )
    dataset.prepare_data(max_workers=4)

    model = LGBAlphaModel()
    model.fit(dataset)
    preds = model.predict(dataset, Segment.TEST)
    test_raw = dataset.fetch_raw(Segment.TEST)
    signal_df = test_raw.select(["datetime", "vt_symbol"]).with_columns(
        pl.Series("signal", preds)
    )
    print(f"  信号记录数: {len(signal_df)}")
    return signal_df, "vnpy"


def main() -> None:
    ap = argparse.ArgumentParser(description="利弗莫尔一年回测（可选 Qlib 信号）")
    ap.add_argument(
        "--signal-source",
        choices=["vnpy", "qlib", "file"],
        default="vnpy",
        help="vnpy=现场训 LGB（默认）；qlib=读 qlib_pred_*；file=读 lgb_pred_*",
    )
    ap.add_argument(
        "--save-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="落盘最优 X 的逐日成交/权益供 Gradio 回放（默认开；--no-save-replay 关闭）",
    )
    ap.add_argument(
        "--commission-rate",
        type=float,
        default=COMMISSION_RATE,
        help="券商佣金费率（买卖，默认万2=0.0002；不免最低5元）",
    )
    ap.add_argument(
        "--stamp-tax",
        type=float,
        default=STAMP_TAX_RATE,
        help="印花税（仅卖出，默认万5=0.0005）",
    )
    ap.add_argument(
        "--transfer-fee",
        type=float,
        default=TRANSFER_FEE_RATE,
        help="过户费（买卖，默认十万分之一=0.00001）",
    )
    ap.add_argument(
        "--sizing-mode",
        choices=list(VALID_SIZING_MODES),
        default=DEFAULT_SIZING_MODE,
        help="仓位规则：fixed10k（默认）或 legacy",
    )
    ap.add_argument(
        "--capital",
        type=float,
        default=INITIAL_CAPITAL,
        help=f"初始资金（默认 {INITIAL_CAPITAL:,}）",
    )
    ap.add_argument(
        "--skip-download",
        action="store_true",
        help="跳过联网下载，直接使用本地日线数据",
    )
    ap.add_argument(
        "--output",
        default=None,
        help="结果 JSON 路径（默认写入带 sizing_mode 的新文件，不覆盖旧结果）",
    )
    args = ap.parse_args()

    cap = float(args.capital)
    sizing_mode = args.sizing_mode
    long_rate = buy_fee_rate(args.commission_rate, args.transfer_fee)
    short_rate = sell_fee_rate(args.commission_rate, args.stamp_tax, args.transfer_fee)

    print("=" * 78)
    print(f"  利弗莫尔趋势管仓一年回测（sizing_mode={sizing_mode} / 资金={cap:,.0f}）")
    print(f"  回测期: {BACKTEST_START} ~ {BACKTEST_END}")
    print(f"  信号源: {args.signal_source}")
    print(
        f"  资金={cap:,.0f}  最多持仓={MAX_HOLDINGS}  TopN={TOP_N}  整手={MIN_LOT}  "
        f"单次买入≥{BUY_NOTIONAL_MIN:,}  加仓比例={ADD_NOTIONAL_FRAC:.0%}"
    )
    print(f"  突破N={BREAKOUT_WINDOW}  金字塔={PYRAMID_FRACTIONS}")
    print(f"  止损={STOP_LOSS_PCT:.0%}  移动A/B={TRAIL_ACTIVATE_PCT:.0%}/{TRAIL_PULLBACK_PCT:.0%}")
    print(f"  加仓间距网格 X={ADD_SPACING_GRID}")
    print(
        f"  费率: 佣金={args.commission_rate:.5f}  印花税(卖)={args.stamp_tax:.5f}  "
        f"过户费={args.transfer_fee:.5f}  → 买={long_rate:.5f} 卖={short_rate:.5f}（不免5）"
    )
    print("=" * 78)

    lab = AlphaLab(ALPHA_LAB_PATH)
    vt_symbols = [f"{code}.{exch}" for code, exch, _ in STOCK_LIST]
    setup_contracts(lab, long_rate=long_rate, short_rate=short_rate)

    print("\n[1/4] 检查/下载日线...")
    if args.skip_download:
        print("  跳过下载")
    else:
        download_daily_data(lab, STOCK_LIST, TRAIN_START)

    signal_df, source_label = _build_signal_df(lab, vt_symbols, args.signal_source)

    print("\n[3/4] 基准 A/B 回测...")
    stats_a, _ = run_one(lab, vt_symbols, signal_df, EqualWeightStrategy, capital=cap)
    print(
        f"  基准A 等权: 年化={stats_a.get('annual_return', float('nan')):.2f}%  "
        f"夏普={stats_a.get('sharpe_ratio', float('nan')):.2f}  "
        f"回撤={stats_a.get('max_ddpercent', float('nan')):.2f}%"
    )
    stats_b, _ = run_one(lab, vt_symbols, signal_df, TrailEqualWeightStrategy, capital=cap)
    print(
        f"  基准B 移动止盈: 年化={stats_b.get('annual_return', float('nan')):.2f}%  "
        f"夏普={stats_b.get('sharpe_ratio', float('nan')):.2f}  "
        f"回撤={stats_b.get('max_ddpercent', float('nan')):.2f}%"
    )

    print("\n[4/4] 利弗莫尔网格回测（官方规则 + X 网格）...")
    print(f"  官方: {rules_summary()}")
    liver_rows = []
    for i, x in enumerate(ADD_SPACING_GRID, 1):
        print(f"  ({i}/{len(ADD_SPACING_GRID)}) X={x:.0%} ...", flush=True)
        setting = {**official_livermore_setting(x), "sizing_mode": sizing_mode}
        stats, engine = run_one(
            lab, vt_symbols, signal_df, LivermoreStrategy,
            setting,
            capital=cap,
        )
        st = engine.strategy
        row = {
            "X": x,
            "sizing_mode": sizing_mode,
            **pick_stats(stats),
            "entry_count": getattr(st, "entry_count", 0),
            "add_count": getattr(st, "add_count", 0),
            "add_skip_insufficient_cash_count": getattr(st, "add_skip_insufficient_cash_count", 0),
            "add_skip_max_notional_count": getattr(st, "add_skip_max_notional_count", 0),
            "entry_skip_insufficient_cash_count": getattr(st, "entry_skip_insufficient_cash_count", 0),
            "entry_skip_max_notional_count": getattr(st, "entry_skip_max_notional_count", 0),
            "half_count": getattr(st, "half_count", 0),
            "stop_count": getattr(st, "stop_count", 0),
            "trail_clear_count": getattr(st, "trail_clear_count", 0),
            **summarize_exposure(st),
            **summarize_round_trips(engine),
            "delta_annual_vs_B": stats.get("annual_return", 0) - stats_b.get("annual_return", 0),
            "delta_sharpe_vs_B": stats.get("sharpe_ratio", 0) - stats_b.get("sharpe_ratio", 0),
            "delta_dd_vs_B": stats.get("max_ddpercent", 0) - stats_b.get("max_ddpercent", 0),
        }
        liver_rows.append(row)
        print(
            f"      年化={row['annual_return']:.2f}%  夏普={row['sharpe_ratio']:.2f}  "
            f"回撤={row['max_ddpercent']:.2f}%  "
            f"建仓={row['entry_count']} 加仓={row['add_count']} "
            f"加跳过={row['add_skip_insufficient_cash_count']} "
            f"减半={row['half_count']} 止损={row['stop_count']}"
        )

    liver_rows.sort(
        key=lambda r: r["sharpe_ratio"] if r["sharpe_ratio"] == r["sharpe_ratio"] else -999,
        reverse=True,
    )
    best = liver_rows[0]

    print("\n" + "=" * 98)
    print("  同区间对比（回测期相同）")
    print("=" * 98)
    print(
        f"  {'策略':22s}  {'年化%':>10s}  {'总收益%':>10s}  {'夏普':>8s}  "
        f"{'最大回撤%':>10s}  {'收益回撤比':>10s}  {'成交':>8s}"
    )
    print(f"  {'-'*22}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*8}")

    def _line(name: str, s: dict) -> None:
        print(
            f"  {name:22s}  {s.get('annual_return', float('nan')):>10.2f}  "
            f"{s.get('total_return', float('nan')):>10.2f}  "
            f"{s.get('sharpe_ratio', float('nan')):>8.2f}  "
            f"{s.get('max_ddpercent', float('nan')):>10.2f}  "
            f"{s.get('return_drawdown_ratio', float('nan')):>10.2f}  "
            f"{s.get('total_trade_count', 0):>8}"
        )

    _line("基准A ML等权", stats_a)
    _line("基准B ML+移动止盈", stats_b)
    for r in liver_rows:
        _line(f"利弗莫尔 X={r['X']:.0%}", r)

    print("\n  利弗莫尔相对基准B（按夏普最优）:")
    print(
        f"  最优 X={best['X']:.0%}  "
        f"Δ年化={best['delta_annual_vs_B']:+.2f}%  "
        f"Δ夏普={best['delta_sharpe_vs_B']:+.2f}  "
        f"Δ回撤={best['delta_dd_vs_B']:+.2f}%"
    )
    print(
        f"  事件: 建仓={best['entry_count']} 加仓={best['add_count']} "
        f"减半={best['half_count']} 止损清仓={best['stop_count']} "
        f"回撤清仓={best['trail_clear_count']}"
    )

    best_x = best["X"]
    print(f"\n[5/5] 早期区开关对照 + 官方落盘 (X={best_x:.0%})...")
    base_setting = {**official_livermore_setting(best_x), "sizing_mode": sizing_mode}
    off_setting = {**early_zone_off_setting(best_x), "sizing_mode": sizing_mode}
    on_setting = {**early_zone_on_setting(best_x), "sizing_mode": sizing_mode}
    stats_lm_base, eng_base = run_one(
        lab, vt_symbols, signal_df, LivermoreStrategy, base_setting, capital=cap
    )
    official_on = abs(base_setting.get("early_zone_giveback_pct", 0) or 0) > 1e-12
    if official_on:
        stats_on, eng_on = stats_lm_base, eng_base
        stats_off, eng_off = run_one(
            lab, vt_symbols, signal_df, LivermoreStrategy, off_setting, capital=cap
        )
    else:
        stats_off, eng_off = stats_lm_base, eng_base
        stats_on, eng_on = run_one(
            lab, vt_symbols, signal_df, LivermoreStrategy, on_setting, capital=cap
        )

    print("\n" + "=" * 98)
    print(f"  早期区 关 vs 开 (吐回{EARLY_ZONE_GIVEBACK_WHEN_ON:.0%})  X={best_x:.0%}")
    print("=" * 98)
    _line("早期区=关", stats_off)
    _line(f"早期区吐回{EARLY_ZONE_GIVEBACK_WHEN_ON:.0%}", stats_on)
    st_off, st_on = eng_off.strategy, eng_on.strategy
    print(
        f"  关: 止损={getattr(st_off, 'stop_count', 0)} 减半={getattr(st_off, 'half_count', 0)} "
        f"回撤清={getattr(st_off, 'trail_clear_count', 0)} 早期清={getattr(st_off, 'early_zone_exit_count', 0)}"
    )
    print(
        f"  开: 止损={getattr(st_on, 'stop_count', 0)} 减半={getattr(st_on, 'half_count', 0)} "
        f"回撤清={getattr(st_on, 'trail_clear_count', 0)} 早期清={getattr(st_on, 'early_zone_exit_count', 0)}"
    )
    early_rec = recommend_early_zone(
        sharpe_off=float(stats_off.get("sharpe_ratio") or float("nan")),
        sharpe_on=float(stats_on.get("sharpe_ratio") or float("nan")),
        annual_off=float(stats_off.get("annual_return") or float("nan")),
        annual_on=float(stats_on.get("annual_return") or float("nan")),
    )
    print()
    print(format_early_zone_recommendation(early_rec))

    early_zone_compare = {
        "X": best_x,
        "giveback_when_on": EARLY_ZONE_GIVEBACK_WHEN_ON,
        "off": {
            **pick_stats(stats_off),
            "stop_count": getattr(st_off, "stop_count", 0),
            "half_count": getattr(st_off, "half_count", 0),
            "trail_clear_count": getattr(st_off, "trail_clear_count", 0),
            "early_zone_exit_count": getattr(st_off, "early_zone_exit_count", 0),
        },
        "on": {
            **pick_stats(stats_on),
            "stop_count": getattr(st_on, "stop_count", 0),
            "half_count": getattr(st_on, "half_count", 0),
            "trail_clear_count": getattr(st_on, "trail_clear_count", 0),
            "early_zone_exit_count": getattr(st_on, "early_zone_exit_count", 0),
        },
        "recommendation": early_rec,
    }

    # 保留固定锁利线实验对照（相对官方）
    lock_setting = {
        **early_zone_off_setting(best_x),
        "profit_lock_arm_pct": PROFIT_LOCK_ARM_PCT,
        "profit_lock_exit_pct": PROFIT_LOCK_EXIT_PCT,
        "sizing_mode": sizing_mode,
    }
    stats_lm_lock, eng_lock = run_one(
        lab, vt_symbols, signal_df, LivermoreStrategy, lock_setting, capital=cap
    )
    st_lock = eng_lock.strategy
    profit_lock_compare = {
        "X": best_x,
        "profit_lock_arm": PROFIT_LOCK_ARM_PCT,
        "profit_lock_exit": PROFIT_LOCK_EXIT_PCT,
        "official": pick_stats(stats_lm_base),
        "with_profit_lock": {
            **pick_stats(stats_lm_lock),
            "profit_lock_count": getattr(st_lock, "profit_lock_count", 0),
        },
    }

    replay_dir = None
    if args.save_replay:
        print(f"\n[6/6] 落盘回放数据（最优 X={best_x:.0%}，官方规则）...")
        try:
            replay_dir = save_engine_replay(
                eng_base,
                ALPHA_LAB_PATH,
                strategy_name="livermore",
                signal_source=source_label,
                add_spacing_pct=best_x,
                stats=pick_stats(stats_lm_base),
                extra_meta={
                    "period": {"train": [TRAIN_START, TRAIN_END], "backtest": [BACKTEST_START, BACKTEST_END]},
                    "rules": rules_summary(),
                    "early_zone_giveback": EARLY_ZONE_GIVEBACK_PCT,
                    "top_n": TOP_N,
                    "max_holdings": MAX_HOLDINGS,
                    "buy_notional_min": BUY_NOTIONAL_MIN,
                    "add_notional_frac": ADD_NOTIONAL_FRAC,
                    "initial_capital": cap,
                    "sizing_mode": sizing_mode,
                    "commission_rate": args.commission_rate,
                    "stamp_tax": args.stamp_tax,
                    "transfer_fee": args.transfer_fee,
                    "long_rate": long_rate,
                    "short_rate": short_rate,
                    "min_commission": 0,
                },
            )
            print(f"  回放目录: {replay_dir}")
            print("  查看: .venv/bin/python examples/alpha_a_share/app_backtest_replay.py")
        except Exception as e:
            print(f"  ⚠ 回放落盘失败: {e}")

    suffix = "" if source_label == "vnpy" else f"_{source_label}"
    cap_tag = f"{int(round(cap / 1000))}k"
    result_path = args.output or os.path.join(
        ALPHA_LAB_PATH, f"livermore_result_{sizing_mode}_{cap_tag}{suffix}.json"
    )
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "signal_source": source_label,
                "period": {"train": [TRAIN_START, TRAIN_END], "backtest": [BACKTEST_START, BACKTEST_END]},
                "params": {
                    "initial_capital": cap,
                    "sizing_mode": sizing_mode,
                    "fixed_target_notional": FIXED10K_TARGET_NOTIONAL,
                    "fixed_max_notional": FIXED10K_MAX_NOTIONAL,
                    "top_n": TOP_N,
                    "max_holdings": MAX_HOLDINGS,
                    "buy_notional_min": BUY_NOTIONAL_MIN,
                    "add_notional_frac": ADD_NOTIONAL_FRAC,
                    "min_lot": MIN_LOT,
                    "breakout_window": BREAKOUT_WINDOW,
                    "pyramid": list(PYRAMID_FRACTIONS),
                    "stop_loss": STOP_LOSS_PCT,
                    "trail_activate": TRAIL_ACTIVATE_PCT,
                    "trail_pullback": TRAIL_PULLBACK_PCT,
                    "add_spacing_grid": ADD_SPACING_GRID,
                    "rules": rules_summary(),
                    "early_zone_giveback": EARLY_ZONE_GIVEBACK_PCT,
                    "early_zone_giveback_when_on": EARLY_ZONE_GIVEBACK_WHEN_ON,
                    "profit_lock_arm": PROFIT_LOCK_ARM_PCT,
                    "profit_lock_exit": PROFIT_LOCK_EXIT_PCT,
                    "commission_rate": args.commission_rate,
                    "stamp_tax": args.stamp_tax,
                    "transfer_fee": args.transfer_fee,
                    "long_rate": long_rate,
                    "short_rate": short_rate,
                    "min_commission": 0,
                },
                "baseline_A_equal_weight": pick_stats(stats_a),
                "baseline_B_trail": pick_stats(stats_b),
                "livermore_grid": liver_rows,
                "best_by_sharpe": best,
                "early_zone_compare": early_zone_compare,
                "profit_lock_compare": profit_lock_compare,
                "replay_dir": str(replay_dir) if replay_dir else None,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"\n  结果已保存: {result_path}")
    print("\n✓ 回测完成!")


if __name__ == "__main__":
    main()
