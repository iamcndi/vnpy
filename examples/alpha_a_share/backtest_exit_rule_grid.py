"""
退出规则一维网格（官方利弗莫尔基础上，每次只改一个退出参数）

  - 止损：5% / 7% / 9%
  - 移动止盈回撤：5% / 8% / 10%（激活线固定 15%）
  - 早期区吐回：关 / 50% / 70%

用法：
  .venv/bin/python examples/alpha_a_share/backtest_exit_rule_grid.py
  .venv/bin/python examples/alpha_a_share/backtest_exit_rule_grid.py --signal-source qlib
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

from vnpy.alpha import AlphaLab

from backtest_1y_livermore import (
    ALPHA_LAB_PATH,
    BACKTEST_END,
    BACKTEST_START,
    LivermoreStrategy,
    _build_signal_df,
    pick_stats,
    run_one,
    setup_contracts,
)
from datafeed import download_daily_data
from livermore_rules import (
    ADD_SPACING_PCT,
    EARLY_ZONE_ARM_PCT,
    EARLY_ZONE_GIVEBACK_GRID,
    EARLY_ZONE_GIVEBACK_PCT,
    EARLY_ZONE_GIVEBACK_WHEN_ON,
    STOP_LOSS_GRID,
    STOP_LOSS_PCT,
    TRAIL_ACTIVATE_PCT,
    TRAIL_PULLBACK_GRID,
    TRAIL_PULLBACK_PCT,
    format_early_zone_recommendation,
    official_livermore_setting,
    recommend_early_zone,
    rules_summary,
)
from stock_universe import STOCK_LIST


def _row(label: str, setting: dict, stats, st) -> dict:
    return {
        "label": label,
        "setting": {k: setting.get(k) for k in (
            "add_spacing_pct", "stop_loss_pct", "trail_activate_pct",
            "trail_pullback_pct", "profit_lock_arm_pct", "early_zone_giveback_pct",
        )},
        **pick_stats(stats),
        "entry_count": getattr(st, "entry_count", 0),
        "add_count": getattr(st, "add_count", 0),
        "stop_count": getattr(st, "stop_count", 0),
        "half_count": getattr(st, "half_count", 0),
        "trail_clear_count": getattr(st, "trail_clear_count", 0),
        "early_zone_exit_count": getattr(st, "early_zone_exit_count", 0),
    }


def _print_rows(title: str, rows: list[dict]) -> None:
    print(f"\n{'=' * 100}")
    print(f"  {title}")
    print(f"{'=' * 100}")
    print(
        f"  {'方案':28s}  {'年化%':>8s}  {'夏普':>7s}  {'回撤%':>8s}  "
        f"{'止损':>5s}  {'减半':>5s}  {'回撤清':>6s}  {'早期清':>6s}"
    )
    for r in rows:
        print(
            f"  {r['label']:28s}  {r['annual_return']:8.2f}  {r['sharpe_ratio']:7.2f}  "
            f"{r['max_ddpercent']:8.2f}  {r['stop_count']:5d}  {r['half_count']:5d}  "
            f"{r['trail_clear_count']:6d}  {r['early_zone_exit_count']:6d}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="退出规则一维网格")
    ap.add_argument(
        "--signal-source",
        default="vnpy",
        choices=["vnpy", "qlib", "file"],
    )
    args = ap.parse_args()

    print("=" * 78)
    print("  退出规则一维网格（官方利弗莫尔基线）")
    print(f"  {rules_summary()}")
    print(f"  区间 {BACKTEST_START} ~ {BACKTEST_END}  信号={args.signal_source}")
    print("=" * 78)

    lab = AlphaLab(ALPHA_LAB_PATH)
    vt_symbols = [f"{code}.{exch}" for code, exch, _ in STOCK_LIST]
    setup_contracts(lab)
    print("\n[1/3] 检查/下载日线...")
    download_daily_data(lab, STOCK_LIST, "2023-01-01")
    signal_df, source_label = _build_signal_df(lab, vt_symbols, args.signal_source)
    if not signal_df.is_empty():
        d0, d1 = signal_df["datetime"].min(), signal_df["datetime"].max()
        print(f"  信号覆盖: {d0} ~ {d1}  行数={len(signal_df)}")
        if str(d0)[:10] > BACKTEST_START:
            print(
                f"  ⚠ 信号起点晚于回测起点 {BACKTEST_START}，"
                f"网格结论可能失真；建议 --signal-source vnpy"
            )

    baseline = official_livermore_setting(ADD_SPACING_PCT)
    print("\n[2/3] 官方基线...")
    stats0, eng0 = run_one(lab, vt_symbols, signal_df, LivermoreStrategy, baseline)
    base_row = _row(f"官方基线 X={ADD_SPACING_PCT:.0%}", baseline, stats0, eng0.strategy)
    _print_rows("基线", [base_row])

    all_rows: list[dict] = [base_row]

    print("\n[3/3] 一维网格...")
    stop_rows = []
    for sl in STOP_LOSS_GRID:
        stg = {**baseline, "stop_loss_pct": sl}
        label = f"止损={sl:.0%}" + (" ★官方" if abs(sl - STOP_LOSS_PCT) < 1e-12 else "")
        stats, eng = run_one(lab, vt_symbols, signal_df, LivermoreStrategy, stg)
        row = _row(label, stg, stats, eng.strategy)
        stop_rows.append(row)
        all_rows.append(row)
    _print_rows("止损网格（其余官方）", stop_rows)

    trail_rows = []
    for pb in TRAIL_PULLBACK_GRID:
        stg = {**baseline, "trail_pullback_pct": pb}
        label = (
            f"移动回撤={pb:.0%}(激{TRAIL_ACTIVATE_PCT:.0%})"
            + (" ★官方" if abs(pb - TRAIL_PULLBACK_PCT) < 1e-12 else "")
        )
        stats, eng = run_one(lab, vt_symbols, signal_df, LivermoreStrategy, stg)
        row = _row(label, stg, stats, eng.strategy)
        trail_rows.append(row)
        all_rows.append(row)
    _print_rows("移动止盈回撤网格（其余官方）", trail_rows)

    early_rows = []
    for gb in EARLY_ZONE_GIVEBACK_GRID:
        stg = {
            **baseline,
            "early_zone_giveback_pct": gb,
            "profit_lock_arm_pct": EARLY_ZONE_ARM_PCT if gb > 0 else 0.0,
        }
        if gb <= 0:
            label = "早期区=关"
        else:
            label = f"早期吐回={gb:.0%}" + (
                " ★官方" if abs(gb - EARLY_ZONE_GIVEBACK_PCT) < 1e-12 else ""
            )
        stats, eng = run_one(lab, vt_symbols, signal_df, LivermoreStrategy, stg)
        row = _row(label, stg, stats, eng.strategy)
        early_rows.append(row)
        all_rows.append(row)
    _print_rows("早期区吐回网格（其余官方）", early_rows)

    row_off = next((r for r in early_rows if abs(r["setting"]["early_zone_giveback_pct"] or 0) < 1e-12), None)
    row_on = next(
        (
            r for r in early_rows
            if abs((r["setting"]["early_zone_giveback_pct"] or 0) - EARLY_ZONE_GIVEBACK_WHEN_ON) < 1e-12
        ),
        None,
    )
    early_rec = None
    if row_off and row_on:
        early_rec = recommend_early_zone(
            sharpe_off=float(row_off["sharpe_ratio"]),
            sharpe_on=float(row_on["sharpe_ratio"]),
            annual_off=float(row_off["annual_return"]),
            annual_on=float(row_on["annual_return"]),
        )
        print()
        print(format_early_zone_recommendation(early_rec))

    out = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "signal_source": source_label,
        "period": [BACKTEST_START, BACKTEST_END],
        "baseline_rules": rules_summary(),
        "baseline": base_row,
        "stop_loss_grid": stop_rows,
        "trail_pullback_grid": trail_rows,
        "early_zone_giveback_grid": early_rows,
        "early_zone_recommendation": early_rec,
    }
    out_path = os.path.join(ALPHA_LAB_PATH, "livermore_exit_rule_grid.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  已写入 {out_path}")


if __name__ == "__main__":
    main()
