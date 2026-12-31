"""
第三轮回测专用脚本（不影响实盘买入建议与共享规则）：
- A组：分离首仓比例（权益15%/20%）与加仓比例（0/0.5/0.6/1.0倍）+ legacy_min0 参照（4资金×9模式=36组）
- B组：单笔净亏损 >10% 完整交易归因（A组稳健Top2 + legacy_min0）
- C组：名义止损 5% / 6% / 7% 对比（A组稳健Top2 + legacy_min0）

运行：
  HOME=/tmp .venv/bin/python examples/alpha_a_share/backtest_sizing_round3.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

from vnpy.alpha import AlphaLab, BacktestingEngine
from vnpy.trader.constant import Interval

from backtest_1y_livermore import (
    ALPHA_LAB_PATH,
    ANNUAL_TRADING_DAYS,
    COMMISSION_RATE,
    COMMISSION_RATE_BUY,
    COMMISSION_RATE_SELL,
    STAMP_TAX_RATE,
    TRANSFER_FEE_RATE,
    pick_stats,
    setup_contracts,
)
from backtest_breakout_pullback import INVALIDATE_PCT, TRAIN_START, build_signal
from backtest_regime_entry import BEAR_PULLBACK_PCT, RegimeEntryStrategy, fetch_hs300_regime
from backtest_sizing import (
    GROUP_A_EQ_MODES,
    SIZING_LEGACY_MIN0,
    extract_round_trips,
    summarize_exposure,
    summarize_loss_gt_10_attribution,
    summarize_round_trips,
    zero_trade_stats,
)
from livermore_rules import ADD_SPACING_PCT, official_livermore_setting, rules_summary
from stock_universe import STOCK_LIST

DEFAULT_START = "2023-07-01"
DEFAULT_END = "2026-12-29"
DEFAULT_CAPITALS = [45_000.0, 62_000.0, 100_000.0, 200_000.0]
DEFAULT_OUTPUT = os.path.join(ALPHA_LAB_PATH, "regime_entry_sizing_round3.json")


def preload_history_data(lab: AlphaLab, vt_symbols: list[str], start: str, end: str) -> tuple[dict, list]:
    """只加载一次历史日线，供全部回测复用。"""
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


def run_regime_once(
    lab: AlphaLab,
    vt_symbols: list[str],
    history_data: dict,
    sorted_dts: list,
    signal_df,
    regime: dict[str, bool],
    *,
    bt_start: str,
    bt_end: str,
    capital: float,
    sizing_mode: str,
    stop_loss_pct: float = 0.07,
) -> tuple[dict, list[dict]]:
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
    }
    engine.add_strategy(RegimeEntryStrategy, setting, signal_df)
    engine.history_data = history_data
    engine.dts = set(sorted_dts)
    engine.run_backtesting()
    engine.calculate_result()
    if not engine.trades:
        stats = zero_trade_stats(cap)
    else:
        try:
            stats = engine.calculate_statistics()
        except AttributeError:
            stats = zero_trade_stats(cap)

    st = engine.strategy
    exposure = summarize_exposure(st)
    rt_stats = summarize_round_trips(engine, st)
    closed_trips, _, _, _ = extract_round_trips(engine, st)
    entry_skip_cash = int(getattr(st, "entry_skip_insufficient_cash_count", 0))
    add_skip_cash = int(getattr(st, "add_skip_insufficient_cash_count", 0))

    row = {
        "capital": cap,
        "sizing_mode": sizing_mode,
        "stop_loss_pct": float(stop_loss_pct),
        **pick_stats(stats),
        "entry_count": int(getattr(st, "entry_count", 0)),
        "add_count": int(getattr(st, "add_count", 0)),
        "entry_skip_insufficient_cash_attempts": entry_skip_cash,
        "add_skip_insufficient_cash_attempts": add_skip_cash,
        "entry_skip_max_notional_count": int(getattr(st, "entry_skip_max_notional_count", 0)),
        "add_skip_max_notional_count": int(getattr(st, "add_skip_max_notional_count", 0)),
        "stop_count": int(getattr(st, "stop_count", 0)),
        "half_count": int(getattr(st, "half_count", 0)),
        "trail_clear_count": int(getattr(st, "trail_clear_count", 0)),
        "early_zone_exit_count": int(getattr(st, "early_zone_exit_count", 0)),
        "pullback_entry_count": int(getattr(st, "pullback_entry_count", 0)),
        "pending_cancel_count": int(getattr(st, "pending_cancel_count", 0)),
        **exposure,
        **rt_stats,
    }
    return row, closed_trips


def pick_robust_top2(group_a_rows: list[dict], capitals: list[float]) -> tuple[list[str], list[dict]]:
    """按 4 档资金平均夏普（次级：平均收益回撤比，再次级：最低夏普）选出 A 组稳健 Top2 eq 模式。"""
    summaries = []
    for mode in GROUP_A_EQ_MODES:
        sub = [r for r in group_a_rows if r["sizing_mode"] == mode]
        n = len(sub)
        if n == 0:
            continue
        summaries.append({
            "sizing_mode": mode,
            "avg_annual_return": sum(r["annual_return"] for r in sub) / n,
            "avg_sharpe": sum(r["sharpe_ratio"] for r in sub) / n,
            "min_sharpe": min(r["sharpe_ratio"] for r in sub),
            "avg_max_ddpercent": sum(r["max_ddpercent"] for r in sub) / n,
            "avg_return_drawdown_ratio": sum(r["return_drawdown_ratio"] for r in sub) / n,
            "avg_position_ratio_pct": sum(r["avg_position_ratio_pct"] for r in sub) / n,
            "avg_add_to_first_ratio": sum(r["add_to_first_ratio"] for r in sub) / n,
            "avg_loss_gt_10_ratio_pct": sum(r["loss_gt_10pct_ratio_pct"] for r in sub) / n,
        })
    summaries.sort(
        key=lambda s: (s["avg_sharpe"], s["avg_return_drawdown_ratio"], s["min_sharpe"]),
        reverse=True,
    )
    top2 = [s["sizing_mode"] for s in summaries[:2]]
    return top2, summaries


def main() -> None:
    ap = argparse.ArgumentParser(description="第三轮：首仓/加仓分离 + 超10%亏损归因 + 止损变体")
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--end", default=DEFAULT_END)
    ap.add_argument("--capitals", default="45000,62000,100000,200000")
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    args = ap.parse_args()

    bt_start, bt_end = args.start, args.end
    train_end = (datetime.strptime(bt_start, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
    capitals = [float(x.strip()) for x in str(args.capitals).split(",") if x.strip()]

    print("=" * 84)
    print("  第三轮回测：A组(首仓×加仓分离) / B组(净亏>10%归因) / C组(止损5%/6%/7%)")
    print(f"  回测区间: {bt_start} ~ {bt_end}  训练区间: {TRAIN_START} ~ {train_end}")
    print(f"  资金情景: {[int(c) for c in capitals]}")
    print(f"  官方规则基准: {rules_summary()}")
    print("=" * 84)

    lab = AlphaLab(ALPHA_LAB_PATH)
    vt_symbols = [f"{c}.{e}" for c, e, _ in STOCK_LIST]
    setup_contracts(lab, long_rate=COMMISSION_RATE_BUY, short_rate=COMMISSION_RATE_SELL)

    print("\n[1/5] 预加载本地日线 …")
    history_data, sorted_dts = preload_history_data(lab, vt_symbols, bt_start, bt_end)

    print("\n[2/5] 加载沪深300制度缓存 …")
    regime = fetch_hs300_regime(bt_start, bt_end, use_cache=True)

    print("\n[3/5] 训练 LightGBM 信号 (vnpy) …")
    signal_df, source_label = build_signal(
        lab,
        vt_symbols,
        "vnpy",
        start=bt_start,
        end=bt_end,
        train_start=TRAIN_START,
        train_end=train_end,
    )

    # —— A组 ——
    print("\n[4/5] A组：分离首仓比例(15%/20%) × 加仓比例(0/0.5/0.6/1.0) + legacy_min0 …")
    group_a_modes = [*GROUP_A_EQ_MODES, SIZING_LEGACY_MIN0]
    group_a_rows: list[dict] = []
    trips_cache: dict[tuple[float, str], list[dict]] = {}
    row_cache: dict[tuple[float, str], dict] = {}

    for cap in capitals:
        for mode in group_a_modes:
            row, trips = run_regime_once(
                lab,
                vt_symbols,
                history_data,
                sorted_dts,
                signal_df,
                regime,
                bt_start=bt_start,
                bt_end=bt_end,
                capital=cap,
                sizing_mode=mode,
                stop_loss_pct=0.07,
            )
            assert row["min_cash"] is None or row["min_cash"] >= -1e-6, f"Negative cash: {row}"
            group_a_rows.append(row)
            trips_cache[(cap, mode)] = trips
            row_cache[(cap, mode)] = row
            print(
                f"  [{cap:>7,.0f} | {mode:11s}] 年化={row['annual_return']:6.2f}% "
                f"夏普={row['sharpe_ratio']:4.2f} 回撤={row['max_ddpercent']:6.2f}% "
                f"胜率={row['win_rate_pct']:4.1f}% 盈亏比={row['profit_loss_ratio']:.2f} "
                f"亏>10%={row['loss_gt_10pct_count']:2d}({row['loss_gt_10pct_ratio_pct']:4.1f}%) "
                f"加/首={row['add_to_first_ratio']:.2f} 均仓={row['avg_position_ratio_pct']:4.1f}%",
                flush=True,
            )

    robust_top2, mode_ranking = pick_robust_top2(group_a_rows, capitals)
    focus_modes = [*robust_top2, SIZING_LEGACY_MIN0]
    print(f"\n  → A组稳健 Top2 模式: {robust_top2}  (B/C组关注: {focus_modes})")

    # —— B组：亏损 >10% 归因 ——
    print("\n[5/5] B组：净亏损>10%完整交易归因 & C组：止损5%/6%/7%对比 …")
    group_b_by_slice: list[dict] = []
    all_focus_trips: list[dict] = []
    for cap in capitals:
        for mode in focus_modes:
            trips = trips_cache[(cap, mode)]
            attr = summarize_loss_gt_10_attribution(trips)
            group_b_by_slice.append({
                "capital": cap,
                "sizing_mode": mode,
                **attr,
            })
            for t in trips:
                all_focus_trips.append({"capital": cap, "sizing_mode": mode, **t})

    group_b_overall = summarize_loss_gt_10_attribution(all_focus_trips)
    # 单独剔除 trades 列表避免 JSON 冗余（每个 slice 已保留完整 trades）
    group_b_overall_summary = {k: v for k, v in group_b_overall.items() if k != "trades"}
    # 按模式汇总 B 组
    group_b_by_mode = {}
    for mode in focus_modes:
        m_trips = [t for t in all_focus_trips if t["sizing_mode"] == mode]
        ms = summarize_loss_gt_10_attribution(m_trips)
        group_b_by_mode[mode] = {k: v for k, v in ms.items() if k != "trades"}

    print("  B组总体原因占比:")
    for cause, info in group_b_overall_summary["cause_breakdown"].items():
        print(
            f"    - {cause}: {info['count']}笔 ({info['ratio_pct']:.1f}%) "
            f"均净亏={info['avg_net_ret_pct']:.2f}% 均超10%={info['avg_excess_loss_over_10_pct']:.2f}pp"
        )

    # —— C组：止损变体 5% / 6% / 7% ——
    group_c_rows: list[dict] = []
    for cap in capitals:
        for mode in focus_modes:
            # 7% 直接复用 A 组基准结果
            group_c_rows.append(dict(row_cache[(cap, mode)]))
            for sl in (0.06, 0.05):
                row, _ = run_regime_once(
                    lab,
                    vt_symbols,
                    history_data,
                    sorted_dts,
                    signal_df,
                    regime,
                    bt_start=bt_start,
                    bt_end=bt_end,
                    capital=cap,
                    sizing_mode=mode,
                    stop_loss_pct=sl,
                )
                assert row["min_cash"] is None or row["min_cash"] >= -1e-6, f"Negative cash: {row}"
                group_c_rows.append(row)
                print(
                    f"  [C | {cap:>7,.0f} | {mode:11s} | SL={sl:.0%}] "
                    f"年化={row['annual_return']:6.2f}% 夏普={row['sharpe_ratio']:4.2f} "
                    f"回撤={row['max_ddpercent']:6.2f}% 最差={row['worst_trade_loss_pct']:6.2f}% "
                    f"亏>10%={row['loss_gt_10pct_count']:2d}({row['loss_gt_10pct_ratio_pct']:4.1f}%) "
                    f"止损={row['stop_count']:2d}",
                    flush=True,
                )

    group_c_rows.sort(key=lambda r: (r["capital"], r["sizing_mode"], r["stop_loss_pct"]))

    payload = {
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
        "capitals": capitals,
        "rules_base": rules_summary(),
        "skip_count_definition": "按交易日统计的触发但因现金不足被跳过的尝试次数（同一标的连续多日触发会累计计次，非唯一交易数）",
        "round_trip_definition": "按标的完整持仓周期（建仓→可选加仓→完全平仓）统计；单笔净收益率=(卖出总额-卖费-买入总额-买费)/累计买入总额",
        "group_a": {
            "modes": group_a_modes,
            "mode_ranking": mode_ranking,
            "robust_top2": robust_top2,
            "rows": group_a_rows,
        },
        "group_b": {
            "focus_modes": focus_modes,
            "overall_summary": group_b_overall_summary,
            "by_mode_summary": group_b_by_mode,
            "by_slice": group_b_by_slice,
        },
        "group_c": {
            "focus_modes": focus_modes,
            "stop_loss_grid": [0.05, 0.06, 0.07],
            "rows": group_c_rows,
        },
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已写入 {args.output}")


if __name__ == "__main__":
    main()
