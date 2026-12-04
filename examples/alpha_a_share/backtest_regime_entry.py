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
    COMMISSION_RATE_BUY,
    COMMISSION_RATE_SELL,
    buy_shares_for_notional,
    pick_stats,
    round_lot,
    select_top_n,
    setup_contracts,
)
from backtest_breakout_pullback import (
    INVALIDATE_PCT,
    LivermorePullbackEntryStrategy,
    TRAIN_START,
    build_signal,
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


def fetch_hs300_regime(start: str, end: str) -> dict[str, bool]:
    """返回 date_str -> is_bull。牛：close>MA60 且 MA20>MA60。"""
    os.makedirs(os.path.dirname(REGIME_CACHE), exist_ok=True)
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

    start_d, end_d = start, end
    regime: dict[str, bool] = {}
    last_bull = False
    for row in out_df.iter_rows(named=True):
        d = row["date"]
        if row["ma60"] != row["ma60"]:  # nan
            regime[d] = last_bull
        else:
            last_bull = bool(row["is_bull"])
            regime[d] = last_bull
    # 裁剪提示用
    keys = [d for d in regime if start_d <= d <= end_d]
    n_bull = sum(1 for d in keys if regime[d])
    print(
        f"  沪深300 制度: {start_d}~{end_d} 交易日≈{len(keys)}  "
        f"牛市日={n_bull} ({(n_bull / max(len(keys), 1)):.0%})  "
        f"熊/震荡日={len(keys) - n_bull}"
    )
    return regime


class RegimeEntryStrategy(LivermorePullbackEntryStrategy):
    """
    默认：牛突破即买 / 熊回调再建仓。
    invert_regime=True：反过来——熊突破即买 / 牛回调再建仓。
    """

    regime_bull: object = None  # dict[str,bool]
    bear_pullback_pct: float = BEAR_PULLBACK_PCT  # 等待侧回调比例（不论牛或熊等待）
    invert_regime: bool = False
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
        self.write_log(
            f"大盘切换建仓[{mode}] 回调={self.bear_pullback_pct:.0%} "
            f"失效={self.entry_invalidate_pct:.0%}"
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
        self._on_bars_regime(bars, bull)

    def _on_bars_regime(self, bars: dict[str, BarData], bull: bool) -> None:
        from livermore_rules import MAX_PYRAMID_STAGE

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
        p_bear = float(self.bear_pullback_pct)

        for vt_symbol, bar in bars.items():
            pos = self.get_pos(vt_symbol)
            price = bar.close_price
            if price <= 0:
                continue

            if pos <= 0:
                self._reset_symbol(vt_symbol)
                if vt_symbol not in candidates:
                    self._clear_pending(vt_symbol, count_cancel=True)
                    continue

                pending = self.pending_entry.get(vt_symbol)
                is_bo = self._is_breakout(vt_symbol, price)
                # 默认：牛=即买；invert：熊=即买
                use_immediate = (bull and not self.invert_regime) or (
                    (not bull) and self.invert_regime
                )
                regime_cn = "牛市" if bull else "熊市"

                # —— 即买侧：突破即买；等待侧转来也可兑现 pending ——
                if use_immediate:
                    can_buy = is_bo or (pending is not None)
                    self._clear_pending(vt_symbol)
                    if can_buy and n_opening < slots_left:
                        sh = buy_shares_for_notional(open_budget, price)
                        if sh >= MIN_LOT:
                            self.pyramid_stage[vt_symbol] = 1
                            targets[vt_symbol] = sh
                            tag = "突破即买" if is_bo else "切换兑现pending"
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

                if price < floor - 1e-12 or dd >= self.entry_invalidate_pct:
                    self._clear_pending(vt_symbol, count_cancel=True)
                    continue

                if dd >= p_bear and n_opening < slots_left:
                    sh = buy_shares_for_notional(open_budget, price)
                    if sh >= MIN_LOT:
                        self.pyramid_stage[vt_symbol] = 1
                        targets[vt_symbol] = sh
                        reasons[vt_symbol] = (
                            f"{regime_cn}·突破后回撤{dd:.1%}≥{p_bear:.0%}建仓"
                        )
                        self.pullback_entry_count += 1
                        if bull:
                            self.entries_in_bull += 1
                        else:
                            self.entries_in_bear += 1
                        n_opening += 1
                        self._clear_pending(vt_symbol)
                continue

            # —— 持仓管仓：与父类一致（调用父类后半较难，这里委托 execute 前复用父类方法）——
            self._clear_pending(vt_symbol)
            # 把持仓管理交给一次「假」调用太重；内联调用父类逻辑片段：
            # 最简：set targets via parent by temporarily using a copy of parent on_bars held path
            # → 直接调用 LivermorePullbackEntryStrategy.on_bars 会重复更新 history。
            # 采用：对本票走父类 LivermoreStrategy 同款持仓代码（从 breakout_pullback 复制的 held 段）。

        # 对已赋值的空仓 targets 保留；持仓票用父类完整 on_bars 会双倍 history——
        # 改为：第二次只处理持仓：手动跑 held 逻辑。
        self._manage_held(bars, targets, reasons, add_budget)

        self._bar_reason = reasons
        for vt_symbol in bars:
            self.set_target(vt_symbol, targets.get(vt_symbol, 0))
        self.execute_trading(bars, price_add=self.price_add_pct)

    def _manage_held(
        self,
        bars: dict[str, BarData],
        targets: dict[str, int],
        reasons: dict[str, str],
        add_budget: float,
    ) -> None:
        from livermore_rules import MAX_PYRAMID_STAGE

        for vt_symbol, bar in bars.items():
            if targets.get(vt_symbol, 0) > 0 and self.get_pos(vt_symbol) <= 0:
                continue  # 今日新建仓已设
            pos = self.get_pos(vt_symbol)
            price = bar.close_price
            if price <= 0 or pos <= 0:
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
                self.stop_count += 1
                continue

            peak_pnl = (peak - cost) / cost
            if peak_pnl >= self.trail_activate_pct:
                self.trail_armed[vt_symbol] = True

            if self.trail_armed.get(vt_symbol) and peak > cost:
                hit = peak > 0 and (peak - price) / peak >= self.trail_pullback_pct
                trail_desc = (
                    f"移动止盈激活{self.trail_activate_pct:.0%}"
                    f"后回撤{self.trail_pullback_pct:.0%}"
                )
                if hit:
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
                            reasons[vt_symbol] = note
                    else:
                        targets[vt_symbol] = 0
                        reasons[vt_symbol] = f"{trail_desc}减半后再清仓"
                        self.trail_clear_count += 1
                    continue

            stage = self.pyramid_stage.get(vt_symbol, 1)
            halved = self.halved.get(vt_symbol, False)
            if ADD_NOTIONAL_FRAC > 0 and (not halved) and stage < MAX_PYRAMID_STAGE:
                last_buy = self.last_buy_price.get(vt_symbol, cost)
                if last_buy > 0 and price >= last_buy * (1.0 + self.add_spacing_pct):
                    add_sh = buy_shares_for_notional(add_budget, price)
                    if add_sh >= MIN_LOT:
                        self.pyramid_stage[vt_symbol] = MAX_PYRAMID_STAGE
                        targets[vt_symbol] = round_lot(pos) + add_sh
                        reasons[vt_symbol] = (
                            f"相对上次买入涨满{self.add_spacing_pct:.0%}加仓"
                        )
                        continue

            targets[vt_symbol] = round_lot(pos)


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
    args = ap.parse_args()

    bt_start, bt_end = args.start, args.end
    train_end = (
        datetime.strptime(bt_start, "%Y-%m-%d") - timedelta(days=1)
    ).strftime("%Y-%m-%d")
    if args.bear_pullback is not None:
        bear_grid = [float(args.bear_pullback)]
    else:
        bear_grid = [float(x.strip()) for x in args.bear_grid.split(",") if x.strip()]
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
    print(f"  资金={INITIAL_CAPITAL:,}  TopN={TOP_N}  单次买入≥{BUY_NOTIONAL_MIN:,}")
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
    regime = fetch_hs300_regime(bt_start, bt_end)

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

    def run_custom(cls, setting: dict):
        engine = BacktestingEngine(lab)
        engine.set_parameters(
            vt_symbols=vt_symbols,
            interval=Interval.DAILY,
            start=datetime.strptime(bt_start, "%Y-%m-%d"),
            end=datetime.strptime(bt_end, "%Y-%m-%d"),
            capital=INITIAL_CAPITAL,
            risk_free=0.0,
            annual_days=ANNUAL_TRADING_DAYS,
        )
        engine.add_strategy(cls, setting, signal_df)
        engine.load_data()
        engine.run_backtesting()
        engine.calculate_result()
        try:
            stats = engine.calculate_statistics()
        except AttributeError:
            stats = {}
        return stats, engine

    configs: list[tuple[str, type, dict]] = [
        (
            "全程突破即买",
            LivermorePullbackEntryStrategy,
            {**official_livermore_setting(ADD_SPACING_PCT),
             "entry_pullback_pct": 0.0,
             "entry_invalidate_pct": INVALIDATE_PCT,
             "add_spacing_pct": ADD_SPACING_PCT},
        ),
    ]
    for p in bear_grid:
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

    base = None
    for name, cls, setting in configs:
        print(f"  → {name} …", flush=True)
        stats, engine = run_custom(cls, setting)
        st = engine.strategy
        row = {
            "name": name,
            **pick_stats(stats),
            "entry_count": getattr(st, "entry_count", 0),
            "pullback_entry_count": getattr(st, "pullback_entry_count", 0),
            "pending_cancel_count": getattr(st, "pending_cancel_count", 0),
            "bull_days": getattr(st, "bull_days", None),
            "bear_days": getattr(st, "bear_days", None),
            "entries_in_bull": getattr(st, "entries_in_bull", None),
            "entries_in_bear": getattr(st, "entries_in_bear", None),
        }
        if base is None:
            base = row
            row["delta_annual_vs_breakout"] = 0.0
            row["delta_sharpe_vs_breakout"] = 0.0
        else:
            row["delta_annual_vs_breakout"] = row["annual_return"] - base["annual_return"]
            row["delta_sharpe_vs_breakout"] = row["sharpe_ratio"] - base["sharpe_ratio"]
        rows.append(row)
        extra = ""
        if row.get("entries_in_bull") is not None:
            extra = (
                f"  牛建仓={row['entries_in_bull']} 熊建仓={row['entries_in_bear']}"
            )
        print(
            f"      年化={row['annual_return']:.2f}%  夏普={row['sharpe_ratio']:.2f}  "
            f"回撤={row['max_ddpercent']:.2f}%  建仓={row['entry_count']}{extra}"
        )

    print("\n" + "=" * 108)
    print("  同区间对比")
    print("=" * 108)
    print(
        f"  {'模式':24s}  {'年化%':>8s}  {'总收益%':>8s}  {'夏普':>6s}  "
        f"{'最大回撤%':>8s}  {'建仓':>5s}  {'Δ年化':>8s}  {'Δ夏普':>6s}"
    )
    print(f"  {'-'*24}  {'-'*8}  {'-'*8}  {'-'*6}  {'-'*8}  {'-'*5}  {'-'*8}  {'-'*6}")
    for r in rows:
        print(
            f"  {r['name']:24s}  {r['annual_return']:8.2f}  {r['total_return']:8.2f}  "
            f"{r['sharpe_ratio']:6.2f}  {r['max_ddpercent']:8.2f}  "
            f"{r['entry_count']:5d}  {r['delta_annual_vs_breakout']:+8.2f}  "
            f"{r['delta_sharpe_vs_breakout']:+6.2f}"
        )

    print("\n-------- 规则说明 --------")
    if invert:
        print(
            "1) 大盘：沪深300；牛 = 收盘>MA60 且 MA20>MA60，否则熊/震荡。\n"
            "2) 【反转】熊市：Top5+20日突破即买；牛市等待中转熊可收盘兑现。\n"
            f"3) 【反转】牛市：突破后自高点回撤≥p 再建仓；失效={INVALIDATE_PCT:.0%}。"
            f"本轮 p∈{[f'{x:.0%}' for x in bear_grid]}。\n"
            "4) 建仓后管仓与官方利弗莫尔相同。"
        )
    else:
        print(
            "1) 大盘：沪深300；牛 = 收盘>MA60 且 MA20>MA60，否则熊/震荡。\n"
            "2) 牛市：Top5+20日突破即买；熊市等待中转牛可收盘兑现。\n"
            f"3) 熊市：突破后自高点回撤≥p 再建仓；失效={INVALIDATE_PCT:.0%}。"
            f"本轮 p∈{[f'{x:.0%}' for x in bear_grid]}。\n"
            "4) 建仓后管仓与官方利弗莫尔相同。"
        )

    out_path = RESULT_PATH
    if invert:
        out_path = RESULT_PATH.replace(
            "regime_entry_result.json", "regime_entry_invert_result.json"
        )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "backtest_start": bt_start,
                "backtest_end": bt_end,
                "signal_source": source_label,
                "invert_regime": invert,
                "switch_mode": switch_label,
                "bear_grid": bear_grid,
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
