"""
突破后回调建仓 vs 现行「突破即买」——近两年对比。

规则（默认）：
  1) ML Top5 + 20 日收盘新高 → 武装等待（或 0% 时当日即买）
  2) 自突破后最高价 H 回撤 ≥ p% → 当日收盘建仓
  3) 失效：自 H 回撤 ≥15%，或收盘跌破突破前 20 日高点；掉出 Top5 也取消等待
  4) 加仓/止损/移动止盈与官方利弗莫尔一致

用法：
  cd /Users/chendi/project/vnpy
  .venv/bin/python examples/alpha_a_share/backtest_breakout_pullback.py
  .venv/bin/python examples/alpha_a_share/backtest_breakout_pullback.py --signal-source file
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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
from vnpy.trader.constant import Direction, Interval
from vnpy.trader.object import BarData, TradeData

from backtest_1y_livermore import (
    ALPHA_LAB_PATH,
    ANNUAL_TRADING_DAYS,
    COMMISSION_RATE_BUY,
    COMMISSION_RATE_SELL,
    LOOKBACK_DAYS,
    LivermoreStrategy,
    build_dataset_df,
    buy_shares_for_notional,
    pick_stats,
    round_lot,
    select_top_n,
    setup_contracts,
    update_cost_and_high,
)
from datafeed import data_end_date, download_daily_data
from livermore_rules import (
    ADD_NOTIONAL_FRAC,
    ADD_SPACING_PCT,
    BREAKOUT_WINDOW,
    BUY_NOTIONAL_MIN,
    INITIAL_CAPITAL,
    LIVERMORE_TOP_N as TOP_N,
    MAX_HOLDINGS,
    MAX_PYRAMID_STAGE,
    MIN_LOT,
    official_livermore_setting,
    rules_summary,
)
from signal_source import load_signal_parquet, resolve_prefix
from stock_universe import STOCK_LIST

# 近两年
BACKTEST_END = data_end_date()
BACKTEST_START = "2024-12-04"
TRAIN_START = "2022-01-01"
TRAIN_END = "2024-12-03"

# 0% = 现行突破即买；其余为回调建仓
PULLBACK_GRID = [0.0, 0.03, 0.05, 0.08, 0.10]
INVALIDATE_PCT = 0.15

RESULT_PATH = os.path.join(ALPHA_LAB_PATH, "breakout_pullback_result.json")


class LivermorePullbackEntryStrategy(LivermoreStrategy):
    """利弗莫尔管仓 + 突破后回调建仓。"""

    entry_pullback_pct: float = 0.0
    entry_invalidate_pct: float = INVALIDATE_PCT

    def on_init(self) -> None:
        super().on_init()
        # vt -> {peak, floor}
        self.pending_entry: dict[str, dict[str, float]] = {}
        self.pullback_entry_count = 0
        self.pending_cancel_count = 0
        self.write_log(
            f"回调建仓 p={self.entry_pullback_pct:.0%} "
            f"失效={self.entry_invalidate_pct:.0%}"
        )

    def _clear_pending(self, vt_symbol: str, *, count_cancel: bool = False) -> None:
        if vt_symbol in self.pending_entry:
            self.pending_entry.pop(vt_symbol, None)
            if count_cancel:
                self.pending_cancel_count += 1

    def _prior_n_high(self, vt_symbol: str) -> float | None:
        """突破当日之前的近 N 日收盘最高（不含当日）。"""
        hist = self.close_history.get(vt_symbol, [])
        if len(hist) < self.breakout_window + 1:
            return None
        prior = hist[-(self.breakout_window + 1) : -1]
        return max(prior) if prior else None

    def on_bars(self, bars: dict[str, BarData]) -> None:
        for vt_symbol, bar in bars.items():
            if bar.close_price > 0:
                self.close_history[vt_symbol].append(bar.close_price)
                if len(self.close_history[vt_symbol]) > self.breakout_window + 5:
                    self.close_history[vt_symbol] = self.close_history[vt_symbol][
                        -(self.breakout_window + 5) :
                    ]

        signal = self.get_signal()
        candidates, _ = select_top_n(signal)

        n_held = sum(1 for vt in bars if self.get_pos(vt) > 0)
        slots_left = MAX_HOLDINGS - n_held
        cash_usable = self.get_cash_available() * 0.99
        open_budget = (cash_usable / slots_left) if slots_left > 0 else 0.0
        add_budget = cash_usable * ADD_NOTIONAL_FRAC if ADD_NOTIONAL_FRAC > 0 else 0.0

        targets: dict[str, int] = {vt: 0 for vt in bars}
        reasons: dict[str, str] = {}
        n_opening = 0

        for vt_symbol, bar in bars.items():
            pos = self.get_pos(vt_symbol)
            price = bar.close_price
            if price <= 0:
                continue

            # —— 空仓：突破武装 / 回调建仓 ——
            if pos <= 0:
                self._reset_symbol(vt_symbol)

                if vt_symbol not in candidates:
                    self._clear_pending(vt_symbol, count_cancel=True)
                    continue

                pending = self.pending_entry.get(vt_symbol)
                is_bo = self._is_breakout(vt_symbol, price)

                # 现行：突破即买
                if self.entry_pullback_pct <= 1e-12:
                    self._clear_pending(vt_symbol)
                    if is_bo and n_opening < slots_left:
                        sh = buy_shares_for_notional(open_budget, price)
                        if sh >= MIN_LOT:
                            self.pyramid_stage[vt_symbol] = 1
                            targets[vt_symbol] = sh
                            reasons[vt_symbol] = (
                                f"ML Top{TOP_N}+{self.breakout_window}日突破即买"
                            )
                            n_opening += 1
                    continue

                # 新突破 → 武装等待（刷新峰值/底板）
                if is_bo:
                    floor = self._prior_n_high(vt_symbol)
                    if floor is None:
                        floor = price
                    peak = max(float(bar.high_price or price), price)
                    self.pending_entry[vt_symbol] = {"peak": peak, "floor": float(floor)}
                    pending = self.pending_entry[vt_symbol]

                if not pending:
                    continue

                peak = max(float(pending["peak"]), float(bar.high_price or price), price)
                pending["peak"] = peak
                floor = float(pending["floor"])
                dd = (peak - price) / peak if peak > 0 else 0.0

                # 失效
                if price < floor - 1e-12 or dd >= self.entry_invalidate_pct:
                    self._clear_pending(vt_symbol, count_cancel=True)
                    continue

                # 回调到位 → 建仓
                if dd >= self.entry_pullback_pct and n_opening < slots_left:
                    sh = buy_shares_for_notional(open_budget, price)
                    if sh >= MIN_LOT:
                        self.pyramid_stage[vt_symbol] = 1
                        targets[vt_symbol] = sh
                        reasons[vt_symbol] = (
                            f"突破后自高点回撤{dd:.1%}≥{self.entry_pullback_pct:.0%}建仓"
                        )
                        self.pullback_entry_count += 1
                        n_opening += 1
                        self._clear_pending(vt_symbol)
                continue

            # —— 以下持仓管仓：与官方 LivermoreStrategy 一致 ——
            self._clear_pending(vt_symbol)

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
                self.stop_count += 1
                continue

            peak_pnl = (peak - cost) / cost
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
                        self.early_zone_exit_count += 1
                        continue
                elif self.early_zone_pullback_pct > 0 and peak > 0:
                    pullback = (peak - price) / peak
                    if pullback >= self.early_zone_pullback_pct:
                        targets[vt_symbol] = 0
                        reasons[vt_symbol] = (
                            f"早期区从高点回撤{self.early_zone_pullback_pct:.0%}清仓"
                        )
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
                    self.profit_lock_count += 1
                    continue

            if peak_pnl >= self.trail_activate_pct:
                self.trail_armed[vt_symbol] = True

            if self.trail_armed.get(vt_symbol) and peak > cost:
                if self.trail_giveback_pct > 0:
                    hit = (peak - price) >= (peak - cost) * self.trail_giveback_pct
                    trail_desc = f"移动止盈吐回峰值利润{self.trail_giveback_pct:.0%}"
                else:
                    hit = peak > 0 and (peak - price) / peak >= self.trail_pullback_pct
                    trail_desc = (
                        f"移动止盈激活{self.trail_activate_pct:.0%}"
                        f"后回撤{self.trail_pullback_pct:.0%}"
                    )
                if hit:
                    if self.restart_cycle_on_half:
                        half = round_lot(pos // 2)
                        targets[vt_symbol] = half
                        self.half_count += 1
                        if half <= 0:
                            reasons[vt_symbol] = f"{trail_desc}清仓"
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
                            self.trail_clear_count += 1
                        else:
                            note = f"{trail_desc}减半"
                            if self.trail_reset_high_on_half:
                                self.high_price[vt_symbol] = price
                                note += "并重算高点"
                            if self.reset_add_anchor_on_half:
                                self.last_buy_price[vt_symbol] = price
                                self.pyramid_stage[vt_symbol] = 1
                                note += "并重置加仓锚点"
                            reasons[vt_symbol] = note
                    else:
                        targets[vt_symbol] = 0
                        reasons[vt_symbol] = f"{trail_desc}减半后再清仓"
                        self.trail_clear_count += 1
                    continue

            stage = self.pyramid_stage.get(vt_symbol, 1)
            halved = self.halved.get(vt_symbol, False)
            can_add = (
                (not halved)
                or self.allow_add_after_half
                or self.reset_add_anchor_on_half
            )
            if ADD_NOTIONAL_FRAC > 0 and can_add and stage < MAX_PYRAMID_STAGE:
                last_buy = self.last_buy_price.get(vt_symbol, cost)
                if last_buy > 0 and price >= last_buy * (1.0 + self.add_spacing_pct):
                    add_sh = buy_shares_for_notional(add_budget, price)
                    if add_sh >= MIN_LOT:
                        self.pyramid_stage[vt_symbol] = MAX_PYRAMID_STAGE
                        targets[vt_symbol] = round_lot(pos) + add_sh
                        tag = "（减半后再加）" if halved else ""
                        reasons[vt_symbol] = (
                            f"相对上次买入涨满{self.add_spacing_pct:.0%}加仓{tag}"
                        )
                        continue

            targets[vt_symbol] = round_lot(pos)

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
                self.pyramid_stage[vt_symbol] = max(
                    self.pyramid_stage.get(vt_symbol, 1), 1
                )
                self.trail_armed[vt_symbol] = False
                self.halved[vt_symbol] = False
                self.profit_lock_armed[vt_symbol] = False
                if not reason:
                    if self.entry_pullback_pct <= 1e-12:
                        reason = f"ML Top{TOP_N}+{self.breakout_window}日突破即买"
                    else:
                        reason = f"突破后回调{self.entry_pullback_pct:.0%}建仓"
            else:
                self.add_count += 1
                if not reason:
                    reason = f"相对上次买入涨满{self.add_spacing_pct:.0%}加仓"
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
    setting: dict,
    *,
    start: str,
    end: str,
):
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
    engine.add_strategy(LivermorePullbackEntryStrategy, setting, signal_df)
    engine.load_data()
    engine.run_backtesting()
    engine.calculate_result()
    try:
        stats = engine.calculate_statistics()
    except AttributeError:
        stats = {}
    return stats, engine


def build_signal(
    lab,
    vt_symbols,
    signal_source: str,
    *,
    start: str,
    end: str,
    train_start: str,
    train_end: str,
) -> tuple[pl.DataFrame, str]:
    source = (signal_source or "vnpy").strip().lower()
    if source in ("qlib", "file"):
        prefix = resolve_prefix(source)
        signal_dir = os.path.join(ALPHA_LAB_PATH, "signal")
        print(f"  加载信号 {prefix}_* [{start} ~ {end}]")
        df = load_signal_parquet(signal_dir, prefix, start, end)
        print(
            f"  信号行={len(df)}  "
            f"{df['datetime'].min()} ~ {df['datetime'].max()}  "
            f"票={df['vt_symbol'].n_unique()}"
        )
        return df, source

    print("  构建因子 + 训练 LightGBM …")
    df = build_dataset_df(lab, vt_symbols, train_start, end, LOOKBACK_DAYS)
    print(f"  数据 {df['datetime'].min()} ~ {df['datetime'].max()}  行={len(df)}")
    dataset = Alpha158(
        df=df,
        train_period=(train_start, train_end),
        valid_period=(start, end),
        test_period=(start, end),
    )
    dataset.prepare_data(max_workers=4)
    model = LGBAlphaModel()
    model.fit(dataset)
    preds = model.predict(dataset, Segment.TEST)
    test_raw = dataset.fetch_raw(Segment.TEST)
    signal_df = test_raw.select(["datetime", "vt_symbol"]).with_columns(
        pl.Series("signal", preds)
    )
    print(f"  信号行={len(signal_df)}")
    return signal_df, "vnpy"


def main() -> None:
    ap = argparse.ArgumentParser(description="突破后回调建仓近两年对比")
    ap.add_argument(
        "--signal-source",
        choices=["vnpy", "qlib", "file"],
        default="vnpy",
        help="默认现场训 LGB（近两年覆盖）；file/qlib 需信号文件覆盖区间",
    )
    ap.add_argument("--start", default=BACKTEST_START)
    ap.add_argument("--end", default=BACKTEST_END)
    args = ap.parse_args()

    bt_start = args.start
    bt_end = args.end
    train_end = (
        datetime.strptime(bt_start, "%Y-%m-%d") - timedelta(days=1)
    ).strftime("%Y-%m-%d")

    print("=" * 78)
    print("  突破后回调建仓 vs 突破即买（近两年）")
    print(f"  回测: {bt_start} ~ {bt_end}")
    print(f"  训练: {TRAIN_START} ~ {train_end}")
    print(f"  官方管仓: {rules_summary()}")
    print(
        f"  回调网格 p={', '.join(f'{x:.0%}' for x in PULLBACK_GRID)}  "
        f"失效={INVALIDATE_PCT:.0%}"
    )
    print(f"  资金={INITIAL_CAPITAL:,}  TopN={TOP_N}  单次买入≥{BUY_NOTIONAL_MIN:,}")
    print("=" * 78)

    lab = AlphaLab(ALPHA_LAB_PATH)
    vt_symbols = [f"{c}.{e}" for c, e, _ in STOCK_LIST]
    setup_contracts(
        lab,
        long_rate=COMMISSION_RATE_BUY,
        short_rate=COMMISSION_RATE_SELL,
    )

    print("\n[1/3] 日线 …")
    download_daily_data(lab, STOCK_LIST, TRAIN_START)

    print("\n[2/3] 信号 …")
    signal_df, source_label = build_signal(
        lab,
        vt_symbols,
        args.signal_source,
        start=bt_start,
        end=bt_end,
        train_start=TRAIN_START,
        train_end=train_end,
    )

    print("\n[3/3] 回测网格 …")
    rows: list[dict] = []
    base_stats: dict | None = None

    for i, p in enumerate(PULLBACK_GRID, 1):
        label = "突破即买(现行)" if p <= 1e-12 else f"回调≥{p:.0%}再建仓"
        print(f"  ({i}/{len(PULLBACK_GRID)}) {label} …", flush=True)
        setting = official_livermore_setting(ADD_SPACING_PCT)
        setting["entry_pullback_pct"] = p
        setting["entry_invalidate_pct"] = INVALIDATE_PCT
        setting["add_spacing_pct"] = ADD_SPACING_PCT
        stats, engine = run_one(
            lab, vt_symbols, signal_df, setting, start=bt_start, end=bt_end
        )
        st = engine.strategy
        row = {
            "pullback_pct": p,
            "label": label,
            **pick_stats(stats),
            "entry_count": getattr(st, "entry_count", 0),
            "pullback_entry_count": getattr(st, "pullback_entry_count", 0),
            "pending_cancel_count": getattr(st, "pending_cancel_count", 0),
            "add_count": getattr(st, "add_count", 0),
            "half_count": getattr(st, "half_count", 0),
            "stop_count": getattr(st, "stop_count", 0),
            "trail_clear_count": getattr(st, "trail_clear_count", 0),
        }
        if p <= 1e-12:
            base_stats = row
        else:
            row["delta_annual_vs_0"] = row["annual_return"] - (
                base_stats or {}
            ).get("annual_return", 0)
            row["delta_sharpe_vs_0"] = row["sharpe_ratio"] - (
                base_stats or {}
            ).get("sharpe_ratio", 0)
            row["delta_dd_vs_0"] = row["max_ddpercent"] - (
                base_stats or {}
            ).get("max_ddpercent", 0)
        rows.append(row)
        print(
            f"      年化={row['annual_return']:.2f}%  夏普={row['sharpe_ratio']:.2f}  "
            f"回撤={row['max_ddpercent']:.2f}%  建仓={row['entry_count']}  "
            f"回调建仓={row['pullback_entry_count']}  取消等待={row['pending_cancel_count']}"
        )

    print("\n" + "=" * 110)
    print("  同区间对比")
    print("=" * 110)
    print(
        f"  {'模式':18s}  {'年化%':>8s}  {'总收益%':>8s}  {'夏普':>6s}  "
        f"{'最大回撤%':>8s}  {'建仓':>5s}  {'取消等待':>8s}  {'Δ年化':>8s}  {'Δ夏普':>6s}"
    )
    print(f"  {'-'*18}  {'-'*8}  {'-'*8}  {'-'*6}  {'-'*8}  {'-'*5}  {'-'*8}  {'-'*8}  {'-'*6}")
    for r in rows:
        d_ann = r.get("delta_annual_vs_0", 0.0) if r["pullback_pct"] > 0 else 0.0
        d_sh = r.get("delta_sharpe_vs_0", 0.0) if r["pullback_pct"] > 0 else 0.0
        print(
            f"  {r['label']:18s}  {r['annual_return']:8.2f}  {r['total_return']:8.2f}  "
            f"{r['sharpe_ratio']:6.2f}  {r['max_ddpercent']:8.2f}  "
            f"{r['entry_count']:5d}  {r['pending_cancel_count']:8d}  "
            f"{d_ann:+8.2f}  {d_sh:+6.2f}"
        )

    print("\n-------- 回调建仓说明 --------")
    print(
        "1) 触发：收盘价创近 20 日新高，且当日在 ML Top5 → 记突破前 20 日高点为「底板」，\n"
        "   并以当日高点起算峰值 H（之后只升不降）。\n"
        "2) 建仓：现价相对 H 回撤 ≥ p% 的当日收盘买入（整百股，预算=现金÷剩余空槽）。\n"
        "3) 失效（取消本次等待）：回撤 ≥15%，或收盘跌破底板；掉出 Top5 同样取消。\n"
        "4) p=0% 即现行「突破当日收盘即买」，作为对照。\n"
        "5) 建仓后的加仓(涨10%)、止损7%、移动止盈15%/8% 与官方利弗莫尔相同。"
    )

    payload = {
        "backtest_start": bt_start,
        "backtest_end": bt_end,
        "train_start": TRAIN_START,
        "train_end": train_end,
        "signal_source": source_label,
        "invalidate_pct": INVALIDATE_PCT,
        "pullback_grid": PULLBACK_GRID,
        "rules": rules_summary(),
        "rows": rows,
    }
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已写入 {RESULT_PATH}")


if __name__ == "__main__":
    main()
