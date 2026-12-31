"""
大盘牛熊切换建仓：牛市突破即买，熊市等回调再建仓。

默认：
  大盘 = 沪深300（sh000300）
  牛 = 收盘 > MA60 且 MA20 > MA60 → 突破即买
  熊 = 否则 → 回调 ≥3% 建仓（失效 15%）
  对照：全程突破即买 / 全程回调3% / 按大盘切换

用法：
  cd /Users/chendi/project/vnpy
  .venv/bin/python examples/alpha_a_share/backtest_regime_entry.py
  .venv/bin/python examples/alpha_a_share/backtest_regime_entry.py --start 2023-07-01 --end 2026-12-04
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import polars as pl

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

from vnpy.alpha import AlphaLab, BacktestingEngine
from vnpy.trader.constant import Interval
from vnpy.trader.object import BarData

from backtest_1y_livermore import (
    ALPHA_LAB_PATH,
    ANNUAL_TRADING_DAYS,
    COMMISSION_RATE,
    COMMISSION_RATE_BUY,
    COMMISSION_RATE_SELL,
    STAMP_TAX_RATE,
    TRANSFER_FEE_RATE,
    buy_shares_for_notional,
    pick_stats,
    round_lot,
    select_top_n,
    select_top_n_ordered,
    setup_contracts,
)
from backtest_breakout_pullback import (
    INVALIDATE_PCT,
    LivermorePullbackEntryStrategy,
    TRAIN_START,
    build_signal,
)
from backtest_sizing import (
    DEFAULT_SIZING_MODE,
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
    summarize_exposure,
    summarize_round_trips,
    zero_trade_stats,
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
    MIN_LOT,
    official_livermore_setting,
    rules_summary,
)
from stock_universe import STOCK_LIST

BEAR_PULLBACK_PCT = 0.03
RESULT_PATH = os.path.join(ALPHA_LAB_PATH, "regime_entry_result.json")
REGIME_CACHE = os.path.join(ALPHA_LAB_PATH, "fund_dca", "hs300_regime.parquet")


def _load_regime_from_df(out_df: pl.DataFrame, start: str, end: str) -> dict[str, bool]:
    regime: dict[str, bool] = {}
    last_bull = False
    for row in out_df.iter_rows(named=True):
        d = str(row["date"])[:10]
        ma60_val = row["ma60"]
        if ma60_val is None or ma60_val != ma60_val:  # None or NaN
            regime[d] = last_bull
        else:
            last_bull = bool(row["is_bull"])
            regime[d] = last_bull
    keys = [d for d in regime if start <= d <= end]
    n_bull = sum(1 for d in keys if regime[d])
    print(
        f"  沪深300 制度: {start}~{end} 交易日≈{len(keys)}  "
        f"牛市日={n_bull} ({(n_bull / max(len(keys), 1)):.0%})  "
        f"熊/震荡日={len(keys) - n_bull}"
    )
    return regime


def fetch_hs300_regime(start: str, end: str, *, use_cache: bool = False) -> dict[str, bool]:
    """返回 date_str -> is_bull。牛：close>MA60 且 MA20>MA60。"""
    os.makedirs(os.path.dirname(REGIME_CACHE), exist_ok=True)
    if use_cache and os.path.exists(REGIME_CACHE):
        print(f"  使用本地沪深300制度缓存: {REGIME_CACHE}")
        out_df = pl.read_parquet(REGIME_CACHE)
        return _load_regime_from_df(out_df, start, end)

    try:
        import akshare as ak
        import pandas as pd

        raw = ak.stock_zh_index_daily(symbol="sh000300")
        dates = pd.to_datetime(raw["date"], errors="coerce")
        closes = pd.to_numeric(raw["close"], errors="coerce")
        df = pl.DataFrame({
            "date": [d.date() for d in dates if pd.notna(d)],
            "close": closes[dates.notna()].astype(float).tolist(),
        }).drop_nulls().sort("date")
    except Exception as exc:
        if os.path.exists(REGIME_CACHE):
            print(f"  ⚠ 拉取沪深300失败 ({exc})，回退使用本地缓存: {REGIME_CACHE}")
            out_df = pl.read_parquet(REGIME_CACHE)
            return _load_regime_from_df(out_df, start, end)
        raise RuntimeError(f"拉取沪深300失败: {exc}") from exc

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
    dates_s = [d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10]
               for d in df["date"].to_list()]
    out_df = pl.DataFrame({
        "date": dates_s,
        "close": c.tolist(),
        "ma20": ma20.tolist(),
        "ma60": ma60.tolist(),
        "is_bull": bull.tolist(),
    })
    out_df.write_parquet(REGIME_CACHE)
    return _load_regime_from_df(out_df, start, end)


class RegimeEntryStrategy(LivermorePullbackEntryStrategy):
    """
    默认：牛突破即买 / 熊回调再建仓。
    invert_regime=True：反过来——熊突破即买 / 牛回调再建仓。
    """

    regime_bull: object = None  # dict[str,bool]
    bear_pullback_pct: float = BEAR_PULLBACK_PCT  # 等待侧回调比例（不论牛或熊等待）
    invert_regime: bool = False
    # 方案1：底板再往下这个比例才取消。0=现行（收盘跌破突破前高点即取消）
    floor_buffer_pct: float = 0.0
    # 方案2：先高出突破前高点 extend_pct 才开始等，再回到前高上方 0～extend_pct 才买
    extend_retest: bool = False
    extend_pct: float = 0.03
    # 方案3：等待侧改为突破即买，建仓预算乘这个比例。0=仍等回调
    bear_immediate_frac: float = 0.0
    bull_days = 0
    bear_days = 0
    entries_in_bull = 0
    entries_in_bear = 0

    def on_init(self) -> None:
        super().on_init()
        if self.regime_bull is None:
            self.regime_bull = {}
        self.bull_days = 0
        self.bear_days = 0
        self.entries_in_bull = 0
        self.entries_in_bear = 0
        mode = (
            "熊即买/牛回调" if self.invert_regime else "牛即买/熊回调"
        )
        if self.extend_retest:
            wait = f"先高{self.extend_pct:.0%}再回踩突破位"
        elif self.bear_immediate_frac > 1e-12:
            wait = f"突破即买·{self.bear_immediate_frac:.0%}仓"
        elif self.floor_buffer_pct > 1e-12:
            wait = (
                f"回调≥{self.bear_pullback_pct:.0%} "
                f"底板再破{self.floor_buffer_pct:.0%}才取消"
            )
        else:
            wait = f"回调≥{self.bear_pullback_pct:.0%} 跌破底板即取消"
        self.write_log(
            f"大盘切换建仓[{mode}] {wait} 失效={self.entry_invalidate_pct:.0%}"
        )

    def _is_bull(self, day: str) -> bool:
        m: dict = self.regime_bull or {}
        if day in m:
            return bool(m[day])
        # 向前找最近已知日
        keys = [k for k in m if k <= day]
        if not keys:
            return False
        return bool(m[max(keys)])

    def on_bars(self, bars: dict[str, BarData]) -> None:
        if not bars:
            return
        any_bar = next(iter(bars.values()))
        day = any_bar.datetime.strftime("%Y-%m-%d")
        bull = self._is_bull(day)
        if bull:
            self.bull_days += 1
        else:
            self.bear_days += 1
        self._on_bars_regime(bars, bull, day)

    def _on_bars_regime(self, bars: dict[str, BarData], bull: bool, day: str) -> None:
        self._record_daily_exposure(bars)
        for vt_symbol, bar in bars.items():
            if bar.close_price > 0:
                self.close_history[vt_symbol].append(bar.close_price)
                if len(self.close_history[vt_symbol]) > self.breakout_window + 5:
                    self.close_history[vt_symbol] = self.close_history[vt_symbol][
                        -(self.breakout_window + 5) :
                    ]

        signal = self.get_signal()
        ordered_candidates, _ = select_top_n_ordered(signal)
        candidate_set = set(ordered_candidates)

        n_held = sum(1 for vt in bars if self.get_pos(vt) > 0)
        slots_left = MAX_HOLDINGS - n_held
        remaining_cash = max(0.0, float(self.get_cash_available()))
        cash_usable = remaining_cash * 0.99
        open_budget_legacy = (cash_usable / slots_left) if slots_left > 0 else 0.0
        add_budget_legacy = (
            cash_usable * ADD_NOTIONAL_FRAC if ADD_NOTIONAL_FRAC > 0 else 0.0
        )

        targets: dict[str, int] = {vt: 0 for vt in bars}
        reasons: dict[str, str] = {}
        n_opening = 0
        p_bear = float(self.bear_pullback_pct)

        for vt_symbol, bar in bars.items():
            if bar.close_price <= 0:
                continue
            if self.get_pos(vt_symbol) > 0:
                self._clear_pending(vt_symbol)
            else:
                self._reset_symbol(vt_symbol)
                if vt_symbol not in candidate_set:
                    self._clear_pending(vt_symbol, count_cancel=True)

        # 1) 先处理持仓（止损/止盈/加仓），加仓占用现金优先扣减
        remaining_cash = self._manage_held_positions(
            bars,
            targets,
            reasons,
            remaining_cash,
            add_budget_legacy,
            include_early_zone=True,
            include_extended_half_modes=False,
        )

        # 2) 再按信号排序处理空仓大盘切换建仓，扣减占用现金
        equity = float(self.get_portfolio_value())
        for vt_symbol in ordered_candidates:
            bar = bars.get(vt_symbol)
            if not bar or bar.close_price <= 0 or self.get_pos(vt_symbol) > 0:
                continue
            price = bar.close_price

            pending = self.pending_entry.get(vt_symbol)
            is_bo = self._is_breakout(vt_symbol, price)
            # 默认：牛=即买；invert：熊=即买
            use_immediate = (bull and not self.invert_regime) or (
                (not bull) and self.invert_regime
            )
            regime_cn = "牛市" if bull else "熊市"

            # 方案3：等待侧不回调，突破按 bear_immediate_frac 仓直接买
            bear_half = (
                (not use_immediate)
                and float(self.bear_immediate_frac) > 1e-12
            )
            # —— 即买侧：突破即买；等待侧转来也可兑现 pending ——
            if use_immediate or bear_half:
                if bear_half:
                    can_buy = is_bo
                    scale = float(self.bear_immediate_frac)
                    tag = f"突破即买·{self.bear_immediate_frac:.0%}仓"
                else:
                    can_buy = is_bo or (pending is not None)
                    scale = 1.0
                    tag = "突破即买" if is_bo else "切换兑现pending"
                self._clear_pending(vt_symbol)
                if can_buy and n_opening < slots_left:
                    sh, remaining_cash = self._try_plan_entry(
                        vt_symbol,
                        price,
                        remaining_cash,
                        open_budget_legacy,
                        scale=scale,
                        equity=equity,
                    )
                    if sh >= MIN_LOT:
                        self.pyramid_stage[vt_symbol] = 1
                        targets[vt_symbol] = sh
                        reasons[vt_symbol] = (
                            f"{regime_cn}·ML Top{TOP_N}+{self.breakout_window}日{tag}"
                        )
                        n_opening += 1
                        if bull:
                            self.entries_in_bull += 1
                        else:
                            self.entries_in_bear += 1
                continue

            # —— 等待回调侧 ——
            if self.extend_retest:
                if is_bo:
                    floor_now = self._prior_n_high(vt_symbol)
                    if floor_now is None:
                        floor_now = price
                    if price >= float(floor_now) * (1.0 + self.extend_pct) - 1e-12:
                        peak = max(float(bar.high_price or price), price)
                        if pending is None:
                            self.pending_entry[vt_symbol] = {
                                "peak": peak,
                                "floor": float(floor_now),
                                "since": day,
                            }
                        else:
                            pending["peak"] = max(float(pending["peak"]), peak)
                        pending = self.pending_entry[vt_symbol]
            elif is_bo:
                floor = self._prior_n_high(vt_symbol)
                if floor is None:
                    floor = price
                peak = max(float(bar.high_price or price), price)
                self.pending_entry[vt_symbol] = {
                    "peak": peak,
                    "floor": float(floor),
                    "since": day,
                }
                pending = self.pending_entry[vt_symbol]

            if not pending:
                continue

            peak = max(float(pending["peak"]), float(bar.high_price or price), price)
            pending["peak"] = peak
            floor = float(pending["floor"])
            dd = (peak - price) / peak if peak > 0 else 0.0
            floor_line = floor * (1.0 - float(self.floor_buffer_pct))

            if price < floor_line - 1e-12 or dd >= self.entry_invalidate_pct:
                self._clear_pending(vt_symbol, count_cancel=True)
                continue

            if self.extend_retest:
                upper = floor * (1.0 + self.extend_pct)
                buy_now = (
                    pending.get("since") != day
                    and floor - 1e-12 <= price < upper - 1e-12
                )
                reason = (
                    f"{regime_cn}·高出前高{self.extend_pct:.0%}后"
                    f"回踩至前高上方{(price / floor - 1):.1%}建仓"
                )
            else:
                buy_now = dd >= p_bear
                reason = f"{regime_cn}·突破后回撤{dd:.1%}≥{p_bear:.0%}建仓"

            if buy_now and n_opening < slots_left:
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
                    reasons[vt_symbol] = reason
                    self.pullback_entry_count += 1
                    if bull:
                        self.entries_in_bull += 1
                    else:
                        self.entries_in_bear += 1
                    n_opening += 1
                    self._clear_pending(vt_symbol)

        self._bar_reason = reasons
        for vt_symbol in bars:
            self.set_target(vt_symbol, targets.get(vt_symbol, 0))
        self.execute_trading(bars, price_add=self.price_add_pct)


def main() -> None:
    ap = argparse.ArgumentParser(description="大盘牛熊切换建仓回测")
    ap.add_argument("--start", default="2023-07-01")
    ap.add_argument("--end", default=data_end_date())
    ap.add_argument("--signal-source", choices=["vnpy", "qlib", "file"], default="vnpy")
    ap.add_argument(
        "--bear-pullback",
        type=float,
        default=None,
        help="仅测单一熊市回调比例；默认跑网格",
    )
    ap.add_argument(
        "--bear-grid",
        default="0.03,0.05,0.08,0.10",
        help="熊市回调比例网格，逗号分隔（默认 3%%,5%%,8%%,10%%）",
    )
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument(
        "--invert",
        action="store_true",
        help="反转：熊市突破即买、牛市等回调（默认是牛即买/熊回调）",
    )
    ap.add_argument(
        "--sizing-mode",
        choices=[*VALID_SIZING_MODES, "both", "all"],
        default=DEFAULT_SIZING_MODE,
        help="仓位规则：单一模式、both(fixed10k+legacy) 或 all(全部6种)",
    )
    ap.add_argument(
        "--sizing-modes",
        default=None,
        help="逗号分隔的仓位模式列表（覆盖 --sizing-mode），如 fixed10k,fixed15k,equity20,equity15,legacy_min0,legacy",
    )
    ap.add_argument(
        "--capitals",
        default=str(INITIAL_CAPITAL),
        help="初始资金情景，逗号分隔（如 45000,50000,62000,100000,200000）",
    )
    ap.add_argument(
        "--official-only",
        action="store_true",
        help="仅跑大盘切换策略（不跑全程突破/全程回调对照）",
    )
    ap.add_argument(
        "--output",
        default=None,
        help="结果 JSON 路径（默认写入带 sizing_mode 的新文件，不覆盖旧结果）",
    )
    args = ap.parse_args()

    bt_start, bt_end = args.start, args.end
    train_end = (
        datetime.strptime(bt_start, "%Y-%m-%d") - timedelta(days=1)
    ).strftime("%Y-%m-%d")
    if args.bear_pullback is not None:
        bear_grid = [float(args.bear_pullback)]
    else:
        bear_grid = [float(x.strip()) for x in args.bear_grid.split(",") if x.strip()]
    capitals = [float(x.strip()) for x in str(args.capitals).split(",") if x.strip()]
    if args.sizing_modes:
        sizing_modes = [x.strip() for x in str(args.sizing_modes).split(",") if x.strip()]
        invalid = [m for m in sizing_modes if m not in VALID_SIZING_MODES]
        if invalid:
            raise ValueError(f"不支持的 sizing mode: {invalid}，可选: {VALID_SIZING_MODES}")
    elif args.sizing_mode == "both":
        sizing_modes = [SIZING_FIXED10K, SIZING_LEGACY]
    elif args.sizing_mode == "all":
        sizing_modes = list(VALID_SIZING_MODES)
    else:
        sizing_modes = [args.sizing_mode]
    invert = bool(args.invert)
    switch_label = "熊即买/牛回调" if invert else "牛即买/熊回调"
    wait_side = "牛市" if invert else "熊市"

    print("=" * 78)
    print(f"  大盘牛熊切换建仓回测（{switch_label}）")
    print(f"  回测: {bt_start} ~ {bt_end}")
    print(f"  训练: {TRAIN_START} ~ {train_end}")
    print(f"  官方管仓: {rules_summary()}")
    print(
        f"  制度: 沪深300 收盘>MA60且MA20>MA60=牛；"
        f"{switch_label}；{wait_side}回调网格={[f'{p:.0%}' for p in bear_grid]} "
        f"（失效{INVALIDATE_PCT:.0%}）"
    )
    print(f"  仓位模式: {sizing_modes}  资金情景: {[int(c) for c in capitals]}  TopN={TOP_N}")
    print("=" * 78)

    lab = AlphaLab(ALPHA_LAB_PATH)
    vt_symbols = [f"{c}.{e}" for c, e, _ in STOCK_LIST]
    setup_contracts(lab, long_rate=COMMISSION_RATE_BUY, short_rate=COMMISSION_RATE_SELL)

    print("\n[1/4] 日线 …")
    if args.skip_download:
        print("  跳过下载")
    else:
        download_daily_data(lab, STOCK_LIST, TRAIN_START)

    print("\n[2/4] 沪深300 牛熊 …")
    regime = fetch_hs300_regime(bt_start, bt_end, use_cache=args.skip_download)

    print("\n[3/4] 信号 …")
    signal_df, source_label = build_signal(
        lab,
        vt_symbols,
        args.signal_source,
        start=bt_start,
        end=bt_end,
        train_start=TRAIN_START,
        train_end=train_end,
    )

    print("\n[4/4] 对照回测 …")
    rows = []

    def run_custom(cls, setting: dict, capital: float):
        cap = float(capital)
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
        engine.add_strategy(cls, setting, signal_df)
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

    configs: list[tuple[str, type, dict]] = []
    if not args.official_only:
        configs.append((
            "全程突破即买",
            LivermorePullbackEntryStrategy,
            {**official_livermore_setting(ADD_SPACING_PCT),
             "entry_pullback_pct": 0.0,
             "entry_invalidate_pct": INVALIDATE_PCT,
             "add_spacing_pct": ADD_SPACING_PCT},
        ))
    for p in bear_grid:
        if not args.official_only:
            configs.append((
                f"全程回调≥{p:.0%}",
                LivermorePullbackEntryStrategy,
                {**official_livermore_setting(ADD_SPACING_PCT),
                 "entry_pullback_pct": p,
                 "entry_invalidate_pct": INVALIDATE_PCT,
                 "add_spacing_pct": ADD_SPACING_PCT},
            ))
        configs.append((
            f"大盘切换·{wait_side}回调≥{p:.0%}",
            RegimeEntryStrategy,
            {**official_livermore_setting(ADD_SPACING_PCT),
             "entry_pullback_pct": p,
             "entry_invalidate_pct": INVALIDATE_PCT,
             "add_spacing_pct": ADD_SPACING_PCT,
             "bear_pullback_pct": p,
             "invert_regime": invert,
             "regime_bull": regime},
        ))

    for cap in capitals:
        for sizing_mode in sizing_modes:
            base = None
            for name, cls, base_setting in configs:
                setting = {**base_setting, "sizing_mode": sizing_mode}
                print(f"  → [资金={cap:,.0f} | {sizing_mode}] {name} …", flush=True)
                stats, engine = run_custom(cls, setting, cap)
                st = engine.strategy
                exposure = summarize_exposure(st)
                rt_stats = summarize_round_trips(engine)
                entry_skip_cash = int(getattr(st, "entry_skip_insufficient_cash_count", 0))
                add_skip_cash = int(getattr(st, "add_skip_insufficient_cash_count", 0))
                row = {
                    "capital": cap,
                    "sizing_mode": sizing_mode,
                    "name": name,
                    **pick_stats(stats),
                    "entry_count": getattr(st, "entry_count", 0),
                    "add_count": getattr(st, "add_count", 0),
                    "add_skip_insufficient_cash_count": add_skip_cash,
                    "add_skip_insufficient_cash_attempts": add_skip_cash,
                    "add_skip_max_notional_count": getattr(st, "add_skip_max_notional_count", 0),
                    "entry_skip_insufficient_cash_count": entry_skip_cash,
                    "entry_skip_insufficient_cash_attempts": entry_skip_cash,
                    "entry_skip_max_notional_count": getattr(st, "entry_skip_max_notional_count", 0),
                    "stop_count": getattr(st, "stop_count", 0),
                    "half_count": getattr(st, "half_count", 0),
                    "trail_clear_count": getattr(st, "trail_clear_count", 0),
                    "early_zone_exit_count": getattr(st, "early_zone_exit_count", 0),
                    "pullback_entry_count": getattr(st, "pullback_entry_count", 0),
                    "pending_cancel_count": getattr(st, "pending_cancel_count", 0),
                    "bull_days": getattr(st, "bull_days", None),
                    "bear_days": getattr(st, "bear_days", None),
                    "entries_in_bull": getattr(st, "entries_in_bull", None),
                    "entries_in_bear": getattr(st, "entries_in_bear", None),
                    **exposure,
                    **rt_stats,
                }
                if base is None:
                    base = row
                    row["delta_annual_vs_breakout"] = 0.0
                    row["delta_sharpe_vs_breakout"] = 0.0
                else:
                    row["delta_annual_vs_breakout"] = row["annual_return"] - base["annual_return"]
                    row["delta_sharpe_vs_breakout"] = row["sharpe_ratio"] - base["sharpe_ratio"]
                rows.append(row)
                min_cash_str = f"{row['min_cash']:,.2f}" if row["min_cash"] is not None else "n/a"
                print(
                    f"      年化={row['annual_return']:.2f}%  总={row['total_return']:.2f}%  "
                    f"夏普={row['sharpe_ratio']:.2f}  回撤={row['max_ddpercent']:.2f}%  "
                    f"收/回={row['return_drawdown_ratio']:.2f}  期末={row['end_balance']:,.0f}  "
                    f"建={row['entry_count']}  加={row['add_count']}  "
                    f"建跳尝试={entry_skip_cash}  加跳尝试={add_skip_cash}  "
                    f"止={row['stop_count']}  半={row['half_count']}  清={row['trail_clear_count']}  "
                    f"均仓={row['avg_position_ratio_pct']:.1f}%  均现={row['avg_cash_ratio_pct']:.1f}%  "
                    f"最低现={min_cash_str}  最差单笔={row['worst_trade_loss_pct']:.2f}%  "
                    f"亏>10%={row['loss_gt_10pct_count']}({row['loss_gt_10pct_ratio_pct']:.1f}%)  "
                    f"最大盈利={row['best_trade_gain_pct']:.2f}%"
                )

    print("\n" + "=" * 150)
    print("  同区间对比（绩效 / 事件 / 仓位）")
    print("=" * 150)
    print(
        f"  {'资金':>8s}  {'模式':11s}  {'年化%':>6s}  {'总收%':>6s}  {'夏普':>5s}  "
        f"{'回撤%':>6s}  {'收/回':>5s}  {'期末资金':>9s}  {'建':>3s}  {'加':>3s}  "
        f"{'建跳':>4s}  {'加跳':>4s}  {'止':>3s}  {'半':>3s}  {'清':>3s}  {'均仓%':>5s}  {'均现%':>5s}  {'持股':>4s}"
    )
    print(
        f"  {'-'*8}  {'-'*11}  {'-'*6}  {'-'*6}  {'-'*5}  {'-'*6}  {'-'*5}  "
        f"{'-'*9}  {'-'*3}  {'-'*3}  {'-'*4}  {'-'*4}  {'-'*3}  {'-'*3}  {'-'*3}  {'-'*5}  {'-'*5}  {'-'*4}"
    )
    for r in rows:
        print(
            f"  {r['capital']:>8,.0f}  {r['sizing_mode']:11s}  "
            f"{r['annual_return']:6.2f}  {r['total_return']:6.2f}  "
            f"{r['sharpe_ratio']:5.2f}  {r['max_ddpercent']:6.2f}  {r['return_drawdown_ratio']:5.2f}  "
            f"{r['end_balance']:>9,.0f}  {r['entry_count']:3d}  {r['add_count']:3d}  "
            f"{r['entry_skip_insufficient_cash_count']:4d}  {r['add_skip_insufficient_cash_count']:4d}  "
            f"{r['stop_count']:3d}  {r['half_count']:3d}  {r['trail_clear_count']:3d}  "
            f"{r['avg_position_ratio_pct']:5.1f}  {r['avg_cash_ratio_pct']:5.1f}  {r['avg_holdings']:4.2f}"
        )

    print("\n" + "=" * 124)
    print("  同区间对比（单笔完整交易分布与投入金额；已平仓周期净收益口径）")
    print("=" * 124)
    print(
        f"  {'资金':>8s}  {'模式':11s}  {'平仓笔':>5s}  {'最差%':>7s}  {'亏>10%':>11s}  "
        f"{'最大盈%':>7s}  {'均首仓':>9s}  {'均加仓':>9s}  {'均完整投入':>10s}  {'最低现金':>10s}"
    )
    print(
        f"  {'-'*8}  {'-'*11}  {'-'*5}  {'-'*7}  {'-'*11}  {'-'*7}  {'-'*9}  {'-'*9}  {'-'*10}  {'-'*10}"
    )
    for r in rows:
        loss10_str = f"{r['loss_gt_10pct_count']}({r['loss_gt_10pct_ratio_pct']:.1f}%)"
        min_c = f"{r['min_cash']:,.0f}" if r["min_cash"] is not None else "n/a"
        print(
            f"  {r['capital']:>8,.0f}  {r['sizing_mode']:11s}  "
            f"{r['closed_round_trip_count']:5d}  {r['worst_trade_loss_pct']:7.2f}  "
            f"{loss10_str:>11s}  {r['best_trade_gain_pct']:7.2f}  "
            f"{r['avg_first_notional']:>9,.0f}  {r['avg_add_notional']:>9,.0f}  "
            f"{r['avg_round_trip_notional']:>10,.0f}  {min_c:>10s}"
        )

    print("\n-------- 规则说明 --------")
    if invert:
        print(
            "1) 大盘：沪深300；牛 = 收盘>MA60 且 MA20>MA60，否则熊/震荡。\n"
            "2) 【反转】熊市：Top5+20日突破即买；牛市等待中转熊可收盘兑现。\n"
            f"3) 【反转】牛市：突破后自高点回撤≥p 再建仓；失效={INVALIDATE_PCT:.0%}。"
            f"本轮 p∈{[f'{x:.0%}' for x in bear_grid]}。\n"
            "4) 建仓后管仓与官方利弗莫尔相同；仓位规则见 sizing_mode。"
        )
    else:
        print(
            "1) 大盘：沪深300；牛 = 收盘>MA60 且 MA20>MA60，否则熊/震荡。\n"
            "2) 牛市：Top5+20日突破即买；熊市等待中转牛可收盘兑现。\n"
            f"3) 熊市：突破后自高点回撤≥p 再建仓；失效={INVALIDATE_PCT:.0%}。"
            f"本轮 p∈{[f'{x:.0%}' for x in bear_grid]}。\n"
            "4) 建仓后管仓与官方利弗莫尔相同；仓位规则见 sizing_mode。"
        )

    default_name = (
        f"regime_entry_invert_{args.sizing_mode}_result.json"
        if invert
        else f"regime_entry_{args.sizing_mode}_result.json"
    )
    out_path = args.output or os.path.join(ALPHA_LAB_PATH, default_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "backtest_start": bt_start,
                "backtest_end": bt_end,
                "train_start": TRAIN_START,
                "train_end": train_end,
                "signal_source": source_label,
                "fill_price": "open",
                "price_add_pct": float(RegimeEntryStrategy.price_add_pct),
                "fee_rates": {
                    "commission_rate": COMMISSION_RATE,
                    "stamp_tax_rate": STAMP_TAX_RATE,
                    "transfer_fee_rate": TRANSFER_FEE_RATE,
                    "buy_rate": COMMISSION_RATE_BUY,
                    "sell_rate": COMMISSION_RATE_SELL,
                    "min_commission": 0,
                },
                "sizing_modes": sizing_modes,
                "fixed_target_notional": FIXED10K_TARGET_NOTIONAL,
                "fixed_max_notional": FIXED10K_MAX_NOTIONAL,
                "fixed15k_target_notional": FIXED15K_TARGET_NOTIONAL,
                "fixed15k_max_notional": FIXED15K_MAX_NOTIONAL,
                "skip_count_definition": "按交易日统计的触发但因现金不足被跳过的尝试次数（同一标的连续多日触发会累计计次，非唯一交易数）",
                "round_trip_definition": "按标的完整持仓周期（建仓→可选加仓→完全平仓）统计；单笔收益率=已平仓周期净盈亏(扣买卖费)/累计买入成交金额",
                "capitals": capitals,
                "invert_regime": invert,
                "switch_mode": switch_label,
                "bear_grid": bear_grid,
                "official_only": bool(args.official_only),
                "rules": rules_summary(),
                "rows": rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    print(f"\n结果已写入 {out_path}")


if __name__ == "__main__":
    main()
