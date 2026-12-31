"""
对照：减半后再加仓变体

  官方（默认）：halved 后不加仓；第二次回撤清剩仓
  试验A：allow_add_after_half=True（沿用原 last_buy）
  试验B/方案1：reset_add_anchor_on_half=True（减半价→last_buy、stage←1，halved 仍为 True）
  试验C/方案4：restart_cycle_on_half=True（减半后清 halved，当新仓再走加仓→减半）

用法:
  cd /Users/chendi/project/vnpy
  .venv/bin/python examples/alpha_a_share/backtest_allow_add_after_half.py --skip-download
  .venv/bin/python examples/alpha_a_share/backtest_allow_add_after_half.py --years 2 --skip-download
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

import polars as pl  # noqa: E402
from vnpy.alpha import AlphaLab  # noqa: E402
from vnpy.alpha.dataset import Segment  # noqa: E402
from vnpy.alpha.dataset.datasets.alpha_158 import Alpha158  # noqa: E402
from vnpy.alpha.model.lgb_model import LGBAlphaModel  # noqa: E402

import backtest_1y_livermore as bm  # noqa: E402
from backtest_1y_livermore import (  # noqa: E402
    ADD_SPACING_PCT,
    ALPHA_LAB_PATH,
    INITIAL_CAPITAL,
    LivermoreStrategy,
    build_dataset_df,
    download_daily_data,
    official_livermore_setting,
    pick_stats,
    run_one,
    setup_contracts,
)
from stock_universe import STOCK_LIST  # noqa: E402

LOOKBACK_DAYS = 90
DEFAULT_TRAIN_START = "2023-01-01"
BEST_X = ADD_SPACING_PCT


def _line(name: str, s: dict) -> None:
    print(
        f"  {name:28s}  {s.get('annual_return', float('nan')):>10.2f}  "
        f"{s.get('total_return', float('nan')):>10.2f}  "
        f"{s.get('sharpe_ratio', float('nan')):>8.2f}  "
        f"{s.get('max_ddpercent', float('nan')):>10.2f}  "
        f"{s.get('total_trade_count', 0):>8}  "
        f"建{s.get('entry_count', 0)} 加{s.get('add_count', 0)} "
        f"半{s.get('half_count', 0)} 清{s.get('trail_clear_count', 0)}"
    )


def _run(lab, vt_symbols, signal_df, setting: dict):
    stats, engine = run_one(lab, vt_symbols, signal_df, LivermoreStrategy, setting)
    st = engine.strategy
    return {
        **pick_stats(stats),
        "stop_count": st.stop_count,
        "half_count": st.half_count,
        "trail_clear_count": st.trail_clear_count,
        "entry_count": st.entry_count,
        "add_count": st.add_count,
    }


def _resolve_periods(years: float | None, asof: str) -> tuple[str, str, str, str]:
    end = datetime.strptime(asof, "%Y-%m-%d").date() if asof else date.today()
    if years is None:
        return DEFAULT_TRAIN_START, "2025-06-28", bm.BACKTEST_START, bm.BACKTEST_END

    try:
        start = end.replace(year=end.year - int(years))
        if years != int(years):
            start = end - timedelta(days=int(round(365.25 * years)))
    except ValueError:
        start = end - timedelta(days=int(round(365.25 * years)))

    backtest_start = start.isoformat()
    backtest_end = end.isoformat()
    train_end = (start - timedelta(days=1)).isoformat()
    train_start = DEFAULT_TRAIN_START
    if train_start >= train_end:
        train_start = (start - timedelta(days=365)).isoformat()
    return train_start, train_end, backtest_start, backtest_end


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--years", type=float, default=None)
    parser.add_argument("--asof", default="")
    args = parser.parse_args()

    train_start, train_end, backtest_start, backtest_end = _resolve_periods(
        args.years, args.asof
    )
    bm.BACKTEST_START = backtest_start
    bm.BACKTEST_END = backtest_end

    tag = f"{args.years:g}y" if args.years is not None else "1y_default"
    out_name = f"livermore_allow_add_after_half_{tag}.json"

    print("=" * 100)
    print("  减半后是否仍按原加仓逻辑（对照）")
    print(f"  训练: {train_start} ~ {train_end}")
    print(
        f"  回测: {backtest_start} ~ {backtest_end}  资金={INITIAL_CAPITAL:,}  X={BEST_X:.0%}"
    )
    print("  官方 | A原锚点再加 | B方案1重置锚点 | C方案4减半开新周期")
    print("=" * 100)

    lab = AlphaLab(ALPHA_LAB_PATH)
    vt_symbols = [f"{code}.{exch}" for code, exch, _ in STOCK_LIST]
    setup_contracts(lab)

    if not args.skip_download:
        print("\n[1/3] 增量下载日线...")
        download_daily_data(lab, STOCK_LIST, train_start)
    else:
        print("\n[1/3] 跳过下载 (--skip-download)")

    print("\n[2/3] 训练 LightGBM...")
    df = build_dataset_df(lab, vt_symbols, train_start, backtest_end, LOOKBACK_DAYS)
    dataset = Alpha158(
        df=df,
        train_period=(train_start, train_end),
        valid_period=(backtest_start, backtest_end),
        test_period=(backtest_start, backtest_end),
    )
    dataset.prepare_data(max_workers=4)
    model = LGBAlphaModel()
    model.fit(dataset)
    preds = model.predict(dataset, Segment.TEST)
    test_raw = dataset.fetch_raw(Segment.TEST)
    signal_df = test_raw.select(["datetime", "vt_symbol"]).with_columns(
        pl.Series("signal", preds)
    )

    print("\n[3/3] 回测对比...")
    official = official_livermore_setting(BEST_X)
    trial_a = {**official, "allow_add_after_half": True}
    trial_b = {**official, "reset_add_anchor_on_half": True}
    trial_c = {**official, "restart_cycle_on_half": True}

    row_off = _run(lab, vt_symbols, signal_df, official)
    row_a = _run(lab, vt_symbols, signal_df, trial_a)
    row_b = _run(lab, vt_symbols, signal_df, trial_b)
    row_c = _run(lab, vt_symbols, signal_df, trial_c)

    result = {
        "X": BEST_X,
        "period": {
            "train": [train_start, train_end],
            "backtest": [backtest_start, backtest_end],
            "tag": tag,
        },
        "official_no_add_after_half": row_off,
        "allow_add_after_half": row_a,
        "reset_add_anchor_on_half": row_b,
        "restart_cycle_on_half": row_c,
    }

    print("\n" + "=" * 100)
    print(
        f"  {'策略':28s}  {'年化%':>10s}  {'总收益%':>10s}  {'夏普':>8s}  "
        f"{'最大回撤%':>10s}  {'成交':>8s}"
    )
    print(f"  {'-' * 28}  {'-' * 10}  {'-' * 10}  {'-' * 8}  {'-' * 10}  {'-' * 8}")
    _line("官方：减半后不加仓", row_off)
    _line("A：减半后仍原锚点加", row_a)
    _line("B：方案1重置加仓锚点", row_b)
    _line("C：方案4减半开新周期", row_c)
    for name, row in (("A", row_a), ("B方案1", row_b), ("C方案4", row_c)):
        print(
            f"  vs官方 {name}: "
            f"Δ年化={row['annual_return'] - row_off['annual_return']:+.2f}%  "
            f"Δ夏普={row['sharpe_ratio'] - row_off['sharpe_ratio']:+.2f}  "
            f"Δ回撤={row['max_ddpercent'] - row_off['max_ddpercent']:+.2f}%  "
            f"Δ加仓={row['add_count'] - row_off['add_count']:+d}  "
            f"Δ减半={row['half_count'] - row_off['half_count']:+d}"
        )

    out_path = os.path.join(ALPHA_LAB_PATH, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  结果: {out_path}")
    print("\n✓ 对比完成!")


if __name__ == "__main__":
    main()
