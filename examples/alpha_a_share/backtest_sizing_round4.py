"""
第四轮验证脚本（不影响实盘买入建议与共享规则，不修改 vnpy 核心引擎）：
1. 参数邻域与止损平滑性：legacy_min0 / eq20_add50 及邻域(eq18_add50, eq22_add50, eq20_add40, eq20_add60)
   × 止损(5.5%, 6.0%, 6.5%, 7.0%) × 4资金(45k, 62k, 100k, 200k)
2. 分段稳健性：
   - 固定信号(训练2022-01-01~2023-06-30)三段回测 + 全区间牛/熊日收益贡献拆分
   - 滚动训练样本外(Walk-Forward OOS)独立章节（不与固定信号混合）
3. 执行与费用敏感性（主候选 legacy_min0 & eq20_add50 @ 6.0%止损）：
   - 基准(close*0.997, min_comm=0)
   - 最低佣金5元(min_comm=5)
   - 止损/卖出滑点扩大(close*0.99, close*0.98)
   - 市价化次日开盘卖出(market_open_sell)
   - 日线盘中止损保守近似(intraday_stop_approx，无分钟数据，保留T+1与一字跌停不可成交)

运行：
  HOME=/tmp .venv/bin/python examples/alpha_a_share/backtest_sizing_round4.py \
    --output alpha_data/regime_entry_sizing_round4.json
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

from vnpy.alpha import AlphaLab, BacktestingEngine
from vnpy.alpha.dataset import Segment
from vnpy.alpha.dataset.datasets.alpha_158 import Alpha158
from vnpy.alpha.model.lgb_model import LGBAlphaModel
from vnpy.trader.constant import Direction, Interval, Offset, Status
from vnpy.trader.object import BarData, OrderData, TradeData
from vnpy.trader.utility import round_to

from backtest_1y_livermore import (
    ALPHA_LAB_PATH,
    ANNUAL_TRADING_DAYS,
    COMMISSION_RATE,
    COMMISSION_RATE_BUY,
    COMMISSION_RATE_SELL,
    LOOKBACK_DAYS,
    STAMP_TAX_RATE,
    TRANSFER_FEE_RATE,
    build_dataset_df,
    pick_stats,
    setup_contracts,
)
from backtest_breakout_pullback import INVALIDATE_PCT, TRAIN_START, build_signal
from backtest_regime_entry import BEAR_PULLBACK_PCT, RegimeEntryStrategy, fetch_hs300_regime
from backtest_sizing import (
    ROUND4_NEIGHBOR_MODES,
    SIZING_EQ20_ADD50,
    SIZING_LEGACY_MIN0,
    summarize_exposure,
    summarize_round_trips,
    zero_trade_stats,
)
from livermore_rules import ADD_SPACING_PCT, official_livermore_setting, rules_summary
from stock_universe import STOCK_LIST

FULL_START = "2023-07-01"
FULL_END = "2026-12-29"
DEFAULT_CAPITALS = [45_000.0, 62_000.0, 100_000.0, 200_000.0]
STOP_LOSS_GRID = [0.055, 0.060, 0.065, 0.070]
SUB_PERIODS = [
    ("2023-07-01", "2024-06-30"),
    ("2024-07-01", "2025-06-30"),
    ("2025-07-01", "2026-12-29"),
]
DEFAULT_OUTPUT = os.path.join(ALPHA_LAB_PATH, "regime_entry_sizing_round4.json")


def build_signal_by_dt(signal_df: pl.DataFrame) -> dict[datetime, pl.DataFrame]:
    """将 signal_df 按 datetime 预切片为 dict，加速多轮回测 get_signal()。"""
    if signal_df.is_empty():
        return {}
    return {
        dt_key[0] if isinstance(dt_key, tuple) else dt_key: sub
        for dt_key, sub in signal_df.partition_by("datetime", as_dict=True).items()
    }


def preload_history_data(lab: AlphaLab, vt_symbols: list[str], start: str, end: str) -> tuple[dict, list]:
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    history_data: dict = {}
    dts_set: set = set()
    for vt_symbol in vt_symbols:
        bars = lab.load_bar_data(vt_symbol, Interval.DAILY, start_dt, end_dt)
        for bar in bars:
            dts_set.add(bar.datetime)
            history_data[(bar.datetime, vt_symbol)] = bar
    sorted_dts = sorted(dts_set)
    print(f"  已预加载日线: 股票={len(vt_symbols)} 交易日={len(sorted_dts)} bar数={len(history_data)}")
    return history_data, sorted_dts


def slice_history_data(history_data: dict, sorted_dts: list, start: str, end: str) -> tuple[dict, list]:
    s_dt = datetime.strptime(start, "%Y-%m-%d")
    e_dt = datetime.strptime(end, "%Y-%m-%d")
    dts = [dt for dt in sorted_dts if s_dt <= dt <= e_dt]
    dt_set = set(dts)
    sub_hist = {k: v for k, v in history_data.items() if k[0] in dt_set}
    return sub_hist, dts


class Round4RegimeStrategy(RegimeEntryStrategy):
    """支持卖出滑点/市价化次日开盘卖出/最低佣金预留的回测专用策略。"""

    sell_price_sub_pct: float = 0.003
    market_open_sell: bool = False
    min_commission: float = 0.0

    def get_cash_available(self) -> float:
        raw = super().get_cash_available()
        if self.min_commission and self.min_commission > 0:
            # 保守预留两笔最低佣金余量，避免同日多笔买入后现金因¥5最低佣金转负
            return max(0.0, raw - float(self.min_commission) * 2.0)
        return raw

    def _record_daily_exposure(self, bars: dict[str, BarData]) -> None:
        cash = float(self.strategy_engine.get_cash_available())
        holding = float(self.get_holding_value())
        equity = cash + holding
        self.min_cash = min(self.min_cash, cash)
        if equity > 0:
            self.daily_pos_ratios.append(holding / equity)
            self.daily_cash_ratios.append(cash / equity)
        self.daily_holding_counts.append(sum(1 for vt in bars if self.get_pos(vt) > 0))

    def execute_trading(self, bars: dict[str, BarData], price_add: float) -> None:
        self.cancel_all()
        for vt_symbol, bar in bars.items():
            target: float = self.get_target(vt_symbol)
            pos: float = self.get_pos(vt_symbol)
            diff: float = target - pos
            if diff > 0:
                order_price: float = bar.close_price * (1.0 + price_add)
                cover_volume = min(diff, abs(pos)) if pos < 0 else 0.0
                buy_volume = diff - cover_volume
                if cover_volume:
                    self.cover(vt_symbol, order_price, cover_volume)
                if buy_volume:
                    self.buy(vt_symbol, order_price, buy_volume)
            elif diff < 0:
                if self.market_open_sell:
                    order_price = 0.01
                else:
                    order_price = max(0.01, bar.close_price * (1.0 - float(self.sell_price_sub_pct)))
                sell_volume = min(abs(diff), pos) if pos > 0 else 0.0
                short_volume = abs(diff) - sell_volume
                if sell_volume:
                    self.sell(vt_symbol, order_price, sell_volume)
                if short_volume:
                    self.short(vt_symbol, order_price, short_volume)


class Round4BacktestingEngine(BacktestingEngine):
    """回测专用引擎扩展：支持 O(1) 信号查表、最低佣金5元、日线盘中止损保守近似。"""

    def __init__(
        self,
        lab: AlphaLab,
        *,
        signal_by_dt: dict[datetime, pl.DataFrame] | None = None,
        min_commission: float = 0.0,
        commission_rate: float = COMMISSION_RATE,
        stamp_tax_rate: float = STAMP_TAX_RATE,
        transfer_fee_rate: float = TRANSFER_FEE_RATE,
        intraday_stop_approx: bool = False,
        intraday_stop_slip_pct: float = 0.003,
    ) -> None:
        super().__init__(lab)
        self.signal_by_dt = signal_by_dt
        self.min_commission = float(min_commission)
        self.commission_rate = float(commission_rate)
        self.stamp_tax_rate = float(stamp_tax_rate)
        self.transfer_fee_rate = float(transfer_fee_rate)
        self.intraday_stop_approx = bool(intraday_stop_approx)
        self.intraday_stop_slip_pct = float(intraday_stop_slip_pct)
        self.intraday_stop_fill_count = 0

    def _calc_fee(self, direction: Direction, turnover: float, vt_symbol: str) -> float:
        if self.min_commission > 0:
            comm = max(self.min_commission, turnover * self.commission_rate)
            transfer = turnover * self.transfer_fee_rate
            if direction == Direction.LONG:
                return comm + transfer
            return comm + transfer + turnover * self.stamp_tax_rate
        if direction == Direction.LONG:
            return turnover * self.long_rates[vt_symbol]
        return turnover * self.short_rates[vt_symbol]

    def get_signal(self) -> pl.DataFrame:
        if not self.datetime:
            return pl.DataFrame()
        if self.signal_by_dt is not None:
            dt: datetime = self.datetime.replace(tzinfo=None)
            return self.signal_by_dt.get(dt, pl.DataFrame())
        return super().get_signal()

    def cross_order(self) -> None:
        order: OrderData
        for order in list(self.active_limit_orders.values()):
            bar: BarData = self.bars[order.vt_symbol]

            long_cross_price: float = bar.low_price
            short_cross_price: float = bar.high_price
            long_best_price: float = bar.open_price
            short_best_price: float = bar.open_price

            if order.status == Status.SUBMITTING:
                order.status = Status.NOTTRADED
                self.strategy.update_order(order)

            pricetick: float = self.priceticks[order.vt_symbol]
            pre_close: float = self.pre_closes.get(order.vt_symbol, 0)

            limit_up: float = round_to(pre_close * 1.1, pricetick)
            limit_down: float = round_to(pre_close * 0.9, pricetick)

            long_cross: bool = (
                order.direction == Direction.LONG
                and order.price >= long_cross_price
                and long_cross_price > 0
                and bar.low_price < limit_up
            )
            short_cross: bool = (
                order.direction == Direction.SHORT
                and order.price <= short_cross_price
                and short_cross_price > 0
                and bar.high_price > limit_down
            )
            if not long_cross and not short_cross:
                continue

            order.traded = order.volume
            order.status = Status.ALLTRADED
            self.strategy.update_order(order)
            if order.vt_orderid in self.active_limit_orders:
                self.active_limit_orders.pop(order.vt_orderid)

            self.trade_count += 1
            if self.fill_price == "vwap":
                trade_price = self.get_bar_vwap(bar)
            elif long_cross:
                trade_price = min(order.price, long_best_price)
            else:
                trade_price = max(order.price, short_best_price)

            trade: TradeData = TradeData(
                symbol=order.symbol,
                exchange=order.exchange,
                orderid=order.orderid,
                tradeid=str(self.trade_count),
                direction=order.direction,
                offset=order.offset,
                price=trade_price,
                volume=order.volume,
                datetime=self.datetime,
                gateway_name=self.gateway_name,
            )

            size: float = self.sizes[trade.vt_symbol]
            trade_turnover: float = trade.price * trade.volume * size
            trade_commission: float = self._calc_fee(trade.direction, trade_turnover, trade.vt_symbol)
            if trade.direction == Direction.LONG:
                self.cash -= trade_turnover
            else:
                self.cash += trade_turnover
            self.cash -= trade_commission

            self.strategy.update_trade(trade)
            self.trades[trade.vt_tradeid] = trade

    def _run_intraday_stop_approx(self, bars: dict[str, BarData], sellable_pos: dict[str, float], dt: datetime) -> None:
        """
        日线盘中止损保守近似（无分钟数据时使用）：
        - 严格保留 T+1：仅允许卖出 cross_order 之前已持有的仓位（sellable_pos）
        - 严格保留一字跌停不可成交（bar.high_price <= limit_down）
        - 开盘已跌破止损价：按 bar.open_price 成交
        - 盘中下穿止损价：按 max(bar.low_price, limit_down, round_to(stop_price*(1-slip), tick)) 成交
        """
        day_str = dt.strftime("%Y-%m-%d")
        sl_pct = float(getattr(self.strategy, "stop_loss_pct", 0.06))
        for vt_symbol, bar in bars.items():
            prev_pos = sellable_pos.get(vt_symbol, 0.0)
            cur_pos = float(self.strategy.pos_data.get(vt_symbol, 0.0))
            if prev_pos <= 0 or cur_pos <= 0 or bar.close_price <= 0:
                continue
            cost = float(self.strategy.cost_basis.get(vt_symbol, 0.0))
            if cost <= 0:
                continue
            tick = float(self.priceticks.get(vt_symbol, 0.01))
            stop_price = round_to(cost * (1.0 - sl_pct), tick)
            pre_close = float(self.pre_closes.get(vt_symbol, 0.0))
            limit_down = round_to(pre_close * 0.9, tick) if pre_close > 0 else 0.0

            if bar.low_price > stop_price + 1e-9:
                continue
            # 一字跌停不可成交
            if limit_down > 0 and bar.high_price <= limit_down + 1e-9:
                continue

            if bar.open_price <= stop_price:
                fill_px = float(bar.open_price)
            else:
                fill_px = max(
                    float(bar.low_price),
                    limit_down if limit_down > 0 else 0.0,
                    round_to(stop_price * (1.0 - self.intraday_stop_slip_pct), tick),
                )
            vol = min(prev_pos, cur_pos)
            if vol <= 0:
                continue

            # 若该票有未成交的挂单（例如之前的减半/止损单），撤销以免重复卖出
            for oid, active_ord in list(self.active_limit_orders.items()):
                if active_ord.vt_symbol == vt_symbol:
                    self.cancel_order(self.strategy, oid)

            self.trade_count += 1
            reason = f"盘中止损{sl_pct:.1%}近似清仓"
            self.strategy._bar_reason[vt_symbol] = reason
            self.strategy.pending_exit_trigger[vt_symbol] = {
                "first_trigger_date": day_str,
                "trigger_close": float(stop_price),
                "trigger_cost": float(cost),
                "exit_reason": reason,
                "trigger_days": 1,
            }
            trade = TradeData(
                symbol=bar.symbol,
                exchange=bar.exchange,
                orderid=f"intraday_sl_{self.trade_count}",
                tradeid=str(self.trade_count),
                direction=Direction.SHORT,
                offset=Offset.CLOSE,
                price=fill_px,
                volume=vol,
                datetime=dt,
                gateway_name=self.gateway_name,
            )
            size = float(self.sizes[vt_symbol])
            turnover = fill_px * vol * size
            fee = self._calc_fee(Direction.SHORT, turnover, vt_symbol)
            self.cash += turnover - fee
            self.strategy.stop_count += 1
            self.intraday_stop_fill_count += 1
            self.strategy.update_trade(trade)
            self.trades[trade.vt_tradeid] = trade

    def new_bars(self, dt: datetime) -> None:
        if not self.intraday_stop_approx:
            return super().new_bars(dt)

        self.datetime = dt
        bars: dict[str, BarData] = {}
        for vt_symbol in self.vt_symbols:
            last_bar = self.bars.get(vt_symbol, None)
            if last_bar and last_bar.close_price:
                self.pre_closes[vt_symbol] = last_bar.close_price

            bar = self.history_data.get((dt, vt_symbol), None)
            if bar:
                self.bars[vt_symbol] = bar
                bars[vt_symbol] = bar
            elif vt_symbol in self.bars:
                old_bar = self.bars[vt_symbol]
                self.bars[vt_symbol] = BarData(
                    symbol=old_bar.symbol,
                    exchange=old_bar.exchange,
                    datetime=dt,
                    open_price=old_bar.close_price,
                    high_price=old_bar.close_price,
                    low_price=old_bar.close_price,
                    close_price=old_bar.close_price,
                    gateway_name=old_bar.gateway_name,
                )

        # T+1 快照：当日开盘撮合前已持有的仓位才可盘中卖出（读 pos_data.get 避免 defaultdict 污染）
        sellable_pos = {
            vt: float(self.strategy.pos_data.get(vt, 0.0))
            for vt in list(self.strategy.pos_data.keys())
            if self.strategy.pos_data.get(vt, 0.0) > 0
        }
        self.cross_order()
        self._run_intraday_stop_approx(bars, sellable_pos, dt)
        self.strategy.on_bars(bars)
        self.update_daily_close(self.bars, dt)

    def calculate_result(self) -> pl.DataFrame | None:
        df = super().calculate_result()
        if df is None or self.min_commission <= 0:
            return df

        results: dict = defaultdict(list)
        for dr in self.daily_results.values():
            extra_comm = 0.0
            for cr in dr.contract_results.values():
                if not cr.trades:
                    continue
                old_c = cr.commission
                new_c = 0.0
                for tr in cr.trades:
                    turn = tr.volume * self.sizes[tr.vt_symbol] * tr.price
                    new_c += self._calc_fee(tr.direction, turn, tr.vt_symbol)
                delta = new_c - old_c
                cr.commission = new_c
                cr.net_pnl -= delta
                extra_comm += delta
            dr.commission += extra_comm
            dr.net_pnl -= extra_comm
            for key in ("date", "trade_count", "turnover", "commission", "trading_pnl", "holding_pnl", "total_pnl", "net_pnl"):
                results[key].append(getattr(dr, key))

        self.daily_df = pl.DataFrame([
            pl.Series("date", results["date"], dtype=pl.Date),
            pl.Series("trade_count", results["trade_count"], dtype=pl.Int64),
            pl.Series("turnover", results["turnover"], dtype=pl.Float64),
            pl.Series("commission", results["commission"], dtype=pl.Float64),
            pl.Series("trading_pnl", results["trading_pnl"], dtype=pl.Float64),
            pl.Series("holding_pnl", results["holding_pnl"], dtype=pl.Float64),
            pl.Series("total_pnl", results["total_pnl"], dtype=pl.Float64),
            pl.Series("net_pnl", results["net_pnl"], dtype=pl.Float64),
        ])
        return self.daily_df


def summarize_regime_contribution(engine: BacktestingEngine, regime: dict[str, bool]) -> dict:
    """拆分回测逐日盈亏在牛市日 vs 熊/震荡日的贡献。"""
    df = getattr(engine, "daily_df", None)
    if df is None or len(df) == 0 or "net_pnl" not in df.columns or "return" not in df.columns:
        return {
            "bull_days": 0,
            "bear_days": 0,
            "bull_net_pnl": 0.0,
            "bear_net_pnl": 0.0,
            "bull_compound_return_pct": 0.0,
            "bear_compound_return_pct": 0.0,
            "bull_win_day_rate_pct": 0.0,
            "bear_win_day_rate_pct": 0.0,
        }
    bull_pnls, bear_pnls = [], []
    bull_rets, bear_rets = [], []
    for row in df.iter_rows(named=True):
        d = row["date"].strftime("%Y-%m-%d") if hasattr(row["date"], "strftime") else str(row["date"])[:10]
        is_bull = bool(regime.get(d, False))
        pnl = float(row["net_pnl"])
        ret = float(row["return"])
        if is_bull:
            bull_pnls.append(pnl)
            bull_rets.append(ret)
        else:
            bear_pnls.append(pnl)
            bear_rets.append(ret)

    def _compound(rets: list[float]) -> float:
        eq = 1.0
        for r in rets:
            eq *= (1.0 + r)
        return (eq - 1.0) * 100.0

    return {
        "bull_days": len(bull_pnls),
        "bear_days": len(bear_pnls),
        "bull_net_pnl": sum(bull_pnls),
        "bear_net_pnl": sum(bear_pnls),
        "bull_compound_return_pct": _compound(bull_rets),
        "bear_compound_return_pct": _compound(bear_rets),
        "bull_win_day_rate_pct": (sum(1 for x in bull_pnls if x > 0) / len(bull_pnls) * 100.0) if bull_pnls else 0.0,
        "bear_win_day_rate_pct": (sum(1 for x in bear_pnls if x > 0) / len(bear_pnls) * 100.0) if bear_pnls else 0.0,
    }


def run_one_round4(
    lab: AlphaLab,
    vt_symbols: list[str],
    history_data: dict,
    sorted_dts: list,
    signal_df: pl.DataFrame,
    signal_by_dt: dict[datetime, pl.DataFrame],
    regime: dict[str, bool],
    *,
    bt_start: str,
    bt_end: str,
    capital: float,
    sizing_mode: str,
    stop_loss_pct: float,
    exec_mode: str = "baseline",
    signal_tag: str = "fixed",
) -> dict:
    cap = float(capital)
    min_comm = 5.0 if exec_mode == "min_comm5" else 0.0
    sell_sub = 0.003
    market_open_sell = False
    intraday_sl = False
    if exec_mode == "sell_slip_1pct":
        sell_sub = 0.01
    elif exec_mode == "sell_slip_2pct":
        sell_sub = 0.02
    elif exec_mode == "market_open_sell":
        market_open_sell = True
    elif exec_mode == "intraday_stop_approx":
        intraday_sl = True

    engine = Round4BacktestingEngine(
        lab,
        signal_by_dt=signal_by_dt,
        min_commission=min_comm,
        commission_rate=COMMISSION_RATE,
        stamp_tax_rate=STAMP_TAX_RATE,
        transfer_fee_rate=TRANSFER_FEE_RATE,
        intraday_stop_approx=intraday_sl,
        intraday_stop_slip_pct=0.003,
    )
    engine.set_parameters(
        vt_symbols=vt_symbols,
        interval=Interval.DAILY,
        start=datetime.strptime(bt_start, "%Y-%m-%d"),
        end=datetime.strptime(bt_end, "%Y-%m-%d"),
        capital=cap,
        risk_free=0.0,
        annual_days=ANNUAL_TRADING_DAYS,
        fill_price="open",
    )
    setting = {
        **official_livermore_setting(ADD_SPACING_PCT),
        "entry_pullback_pct": BEAR_PULLBACK_PCT,
        "entry_invalidate_pct": INVALIDATE_PCT,
        "add_spacing_pct": ADD_SPACING_PCT,
        "bear_pullback_pct": BEAR_PULLBACK_PCT,
        "invert_regime": False,
        "regime_bull": regime,
        "sizing_mode": sizing_mode,
        "stop_loss_pct": float(stop_loss_pct),
        "sell_price_sub_pct": sell_sub,
        "market_open_sell": market_open_sell,
        "min_commission": min_comm,
    }
    engine.add_strategy(Round4RegimeStrategy, setting, signal_df)
    engine.history_data = history_data
    engine.dts = set(sorted_dts)
    engine.run_backtesting()
    engine.calculate_result()
    if not engine.trades:
        stats = zero_trade_stats(cap)
        total_comm = 0.0
    else:
        try:
            stats = engine.calculate_statistics()
            total_comm = float(stats.get("total_commission", 0.0))
        except AttributeError:
            stats = zero_trade_stats(cap)
            total_comm = 0.0

    st = engine.strategy
    exposure = summarize_exposure(st)
    rt_stats = summarize_round_trips(
        engine,
        st,
        min_commission=min_comm,
        commission_rate=COMMISSION_RATE,
        stamp_tax_rate=STAMP_TAX_RATE,
        transfer_fee_rate=TRANSFER_FEE_RATE,
    )
    regime_contrib = summarize_regime_contribution(engine, regime)

    row = {
        "signal_tag": signal_tag,
        "bt_start": bt_start,
        "bt_end": bt_end,
        "capital": cap,
        "sizing_mode": sizing_mode,
        "stop_loss_pct": float(stop_loss_pct),
        "exec_mode": exec_mode,
        **pick_stats(stats),
        "total_commission": total_comm,
        "entry_count": int(getattr(st, "entry_count", 0)),
        "add_count": int(getattr(st, "add_count", 0)),
        "entry_skip_insufficient_cash_attempts": int(getattr(st, "entry_skip_insufficient_cash_count", 0)),
        "add_skip_insufficient_cash_attempts": int(getattr(st, "add_skip_insufficient_cash_count", 0)),
        "stop_count": int(getattr(st, "stop_count", 0)),
        "intraday_stop_fill_count": int(getattr(engine, "intraday_stop_fill_count", 0)),
        "half_count": int(getattr(st, "half_count", 0)),
        "trail_clear_count": int(getattr(st, "trail_clear_count", 0)),
        **exposure,
        **rt_stats,
        **regime_contrib,
    }
    assert row["min_cash"] is None or row["min_cash"] >= -1e-6, f"Negative cash detected: {row}"
    return row


def train_fold_signal(
    full_dataset_df: pl.DataFrame,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
) -> pl.DataFrame:
    """用共享因子底座训练单折 LightGBM 并返回测试区间信号。"""
    dataset = Alpha158(
        df=full_dataset_df,
        train_period=(train_start, train_end),
        valid_period=(test_start, test_end),
        test_period=(test_start, test_end),
    )
    dataset.prepare_data(max_workers=4)
    model = LGBAlphaModel()
    model.fit(dataset)
    preds = model.predict(dataset, Segment.TEST)
    test_raw = dataset.fetch_raw(Segment.TEST)
    return test_raw.select(["datetime", "vt_symbol"]).with_columns(pl.Series("signal", preds))


def main() -> None:
    ap = argparse.ArgumentParser(description="第四轮：参数邻域、分段/样本外稳健性与执行敏感性验证")
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    args = ap.parse_args()

    capitals = list(DEFAULT_CAPITALS)
    candidate_modes = [SIZING_LEGACY_MIN0, SIZING_EQ20_ADD50]

    print("=" * 88)
    print("  第四轮稳健性与执行验证")
    print(f"  全区间: {FULL_START} ~ {FULL_END}  资金: {[int(c) for c in capitals]}")
    print(f"  邻域模式: {list(ROUND4_NEIGHBOR_MODES)}  止损网格: {[f'{x:.1%}' for x in STOP_LOSS_GRID]}")
    print(f"  基准规则: {rules_summary()}")
    print("=" * 88)

    lab = AlphaLab(ALPHA_LAB_PATH)
    vt_symbols = [f"{c}.{e}" for c, e, _ in STOCK_LIST]
    setup_contracts(lab, long_rate=COMMISSION_RATE_BUY, short_rate=COMMISSION_RATE_SELL)

    print("\n[1/5] 预加载日线与沪深300制度 …")
    full_hist, full_dts = preload_history_data(lab, vt_symbols, FULL_START, FULL_END)
    regime = fetch_hs300_regime(FULL_START, FULL_END, use_cache=True)

    print("\n[2/5] 构建固定信号 (train 2022-01-01 ~ 2023-06-30) …")
    full_df = build_dataset_df(lab, vt_symbols, TRAIN_START, FULL_END, LOOKBACK_DAYS)
    fixed_signal_df = train_fold_signal(full_df, TRAIN_START, "2023-06-30", FULL_START, FULL_END)
    fixed_sig_by_dt = build_signal_by_dt(fixed_signal_df)
    print(f"  固定信号记录数: {len(fixed_signal_df)}")

    # —— Section 1: 邻域 × 止损平滑性 ——
    print("\n[3/5] Section 1: 邻域(6模式) × 止损(5.5/6.0/6.5/7.0%) × 4资金 = 96 组 …")
    neighborhood_rows: list[dict] = []
    baseline_cache: dict[tuple[float, str, float], dict] = {}
    for cap in capitals:
        for mode in ROUND4_NEIGHBOR_MODES:
            for sl in STOP_LOSS_GRID:
                row = run_one_round4(
                    lab, vt_symbols, full_hist, full_dts, fixed_signal_df, fixed_sig_by_dt, regime,
                    bt_start=FULL_START, bt_end=FULL_END, capital=cap, sizing_mode=mode,
                    stop_loss_pct=sl, exec_mode="baseline", signal_tag="fixed",
                )
                neighborhood_rows.append(row)
                baseline_cache[(cap, mode, sl)] = row
            print(f"  完成 [{cap:>7,.0f} | {mode:11s}] 4档止损", flush=True)

    # —— Section 2A: 固定信号分段稳健性 ——
    print("\n[4/5] Section 2A: 固定信号三段回测 + Section 2B: 滚动训练样本外(OOS) …")
    fixed_subperiod_rows: list[dict] = []
    for sp_start, sp_end in SUB_PERIODS:
        sub_hist, sub_dts = slice_history_data(full_hist, full_dts, sp_start, sp_end)
        for cap in capitals:
            for mode in candidate_modes:
                for sl in (0.06, 0.07):
                    row = run_one_round4(
                        lab, vt_symbols, sub_hist, sub_dts, fixed_signal_df, fixed_sig_by_dt, regime,
                        bt_start=sp_start, bt_end=sp_end, capital=cap, sizing_mode=mode,
                        stop_loss_pct=sl, exec_mode="baseline", signal_tag="fixed_subperiod",
                    )
                    fixed_subperiod_rows.append(row)
        print(f"  完成固定信号分段 {sp_start} ~ {sp_end}", flush=True)

    # —— Section 2B: 滚动训练样本外(Walk-Forward OOS) ——
    # Fold 1 直接复用 fixed_signal_df 在 2023-07-01 ~ 2024-06-30 的预测（同训练集 2022-01~2023-06）
    oos_f1 = fixed_signal_df.filter(
        (pl.col("datetime") >= datetime(2023, 7, 1))
        & (pl.col("datetime") <= datetime(2024, 6, 30))
    )
    print("  训练 Walk-Forward Fold 2 (train 2022-01~2024-06 → test 2024-07~2025-06) …", flush=True)
    oos_f2 = train_fold_signal(full_df, TRAIN_START, "2024-06-30", "2024-07-01", "2025-06-30")
    print("  训练 Walk-Forward Fold 3 (train 2022-01~2025-06 → test 2025-07~2026-12) …", flush=True)
    oos_f3 = train_fold_signal(full_df, TRAIN_START, "2025-06-30", "2025-07-01", FULL_END)

    oos_stitched = pl.concat([oos_f1, oos_f2, oos_f3]).sort(["datetime", "vt_symbol"])
    oos_sig_by_dt = build_signal_by_dt(oos_stitched)

    walk_forward_full_rows: list[dict] = []
    for cap in capitals:
        for mode in candidate_modes:
            for sl in (0.06, 0.07):
                row = run_one_round4(
                    lab, vt_symbols, full_hist, full_dts, oos_stitched, oos_sig_by_dt, regime,
                    bt_start=FULL_START, bt_end=FULL_END, capital=cap, sizing_mode=mode,
                    stop_loss_pct=sl, exec_mode="baseline", signal_tag="walk_forward_oos_full",
                )
                walk_forward_full_rows.append(row)

    walk_forward_fold_rows: list[dict] = []
    for sp_start, sp_end in SUB_PERIODS:
        sub_hist, sub_dts = slice_history_data(full_hist, full_dts, sp_start, sp_end)
        for cap in capitals:
            for mode in candidate_modes:
                for sl in (0.06, 0.07):
                    row = run_one_round4(
                        lab, vt_symbols, sub_hist, sub_dts, oos_stitched, oos_sig_by_dt, regime,
                        bt_start=sp_start, bt_end=sp_end, capital=cap, sizing_mode=mode,
                        stop_loss_pct=sl, exec_mode="baseline", signal_tag="walk_forward_oos_fold",
                    )
                    walk_forward_fold_rows.append(row)

    # —— Section 3: 执行与费用敏感性 ——
    print("\n[5/5] Section 3: 执行与费用敏感性 (legacy_min0 & eq20_add50 @ 6%止损) …")
    exec_modes = [
        "baseline",
        "min_comm5",
        "sell_slip_1pct",
        "sell_slip_2pct",
        "market_open_sell",
        "intraday_stop_approx",
    ]
    execution_rows: list[dict] = []
    for cap in capitals:
        for mode in candidate_modes:
            for em in exec_modes:
                if em == "baseline":
                    execution_rows.append(dict(baseline_cache[(cap, mode, 0.06)]))
                else:
                    row = run_one_round4(
                        lab, vt_symbols, full_hist, full_dts, fixed_signal_df, fixed_sig_by_dt, regime,
                        bt_start=FULL_START, bt_end=FULL_END, capital=cap, sizing_mode=mode,
                        stop_loss_pct=0.06, exec_mode=em, signal_tag="fixed",
                    )
                    execution_rows.append(row)
            print(f"  完成执行敏感性 [{cap:>7,.0f} | {mode:11s}]", flush=True)

    payload = {
        "full_period": {"start": FULL_START, "end": FULL_END},
        "fixed_signal_train": {"start": TRAIN_START, "end": "2023-06-30", "effective_data_start": "2023-01-03"},
        "walk_forward_folds": [
            {"fold": 1, "train": [TRAIN_START, "2023-06-30"], "test": ["2023-07-01", "2024-06-30"]},
            {"fold": 2, "train": [TRAIN_START, "2024-06-30"], "test": ["2024-07-01", "2025-06-30"]},
            {"fold": 3, "train": [TRAIN_START, "2025-06-30"], "test": ["2025-07-01", FULL_END]},
        ],
        "minute_data_available": False,
        "intraday_stop_approx_note": "本地 alpha_data/minute/ 为空，盘中止损使用日线保守近似：严格保留T+1（仅卖开盘前已持仓）与一字跌停不可成交；开盘跌破止损价按开盘价成交，盘中下穿止损价按 max(low, limit_down, round_to(stop_price*(1-0.003), tick)) 成交。",
        "capitals": capitals,
        "rules_base": rules_summary(),
        "neighborhood_modes": list(ROUND4_NEIGHBOR_MODES),
        "stop_loss_grid": STOP_LOSS_GRID,
        "execution_modes": exec_modes,
        "neighborhood_rows": neighborhood_rows,
        "fixed_subperiod_rows": fixed_subperiod_rows,
        "walk_forward_full_rows": walk_forward_full_rows,
        "walk_forward_fold_rows": walk_forward_fold_rows,
        "execution_rows": execution_rows,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已写入 {args.output}")


if __name__ == "__main__":
    main()
