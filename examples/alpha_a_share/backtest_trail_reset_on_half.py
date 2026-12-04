"""
移动止盈：减半后高点重算 vs 旧同线清（对照）

  官方（默认）：减半当日把 high 收到减半价，剩仓再从新高点回撤 8% 才清
  旧规则：减半后仍相对原高点回撤 8% → 清剩仓

用法:
  cd /Users/chendi/project/vnpy
  .venv/bin/python examples/alpha_a_share/backtest_trail_reset_on_half.py
  .venv/bin/python examples/alpha_a_share/backtest_trail_reset_on_half.py --years 2
  .venv/bin/python examples/alpha_a_share/backtest_trail_reset_on_half.py --years 2 --skip-download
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
    TRAIL_ACTIVATE_PCT,
    TRAIL_PULLBACK_PCT,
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


def _line(name: str, s: dict, extra: str = "") -> None:
    print(
        f"  {name:36s}  {s.get('annual_return', float('nan')):>10.2f}  "
        f"{s.get('total_return', float('nan')):>10.2f}  "
        f"{s.get('sharpe_ratio', float('nan')):>8.2f}  "
        f"{s.get('max_ddpercent', float('nan')):>10.2f}  "
        f"{s.get('total_trade_count', 0):>8}{extra}"
    )


def _run(lab, vt_symbols, signal_df, setting: dict):
    stats, engine = run_one(lab, vt_symbols, signal_df, LivermoreStrategy, setting)
    st = engine.strategy
    row = {
        **pick_stats(stats),
        "stop_count": st.stop_count,
        "half_count": st.half_count,
        "trail_clear_count": st.trail_clear_count,
        "entry_count": st.entry_count,
        "add_count": st.add_count,
    }
    return row, st


def _resolve_periods(years: float | None, asof: str) -> tuple[str, str, str, str]:
    """返回 train_start, train_end, backtest_start, backtest_end。"""
    end = datetime.strptime(asof, "%Y-%m-%d").date() if asof else date.today()
    if years is None:
        return DEFAULT_TRAIN_START, "2025-06-28", bm.BACKTEST_START, bm.BACKTEST_END

    # 近似按日历年回退（与「当天往前退 N 年」一致）
    try:
        start = end.replace(year=end.year - int(years))
        # 处理非整年（如 1.5）：按天数
        if years != int(years):
            start = end - timedelta(days=int(round(365.25 * years)))
    except ValueError:
        # 2/29 等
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
    parser.add_argument(
        "--years",
        type=float,
        default=None,
        help="回测窗口长度（年），截止日默认今天；例 --years 2",
    )
    parser.add_argument(
        "--asof",
        default="",
        help="回测截止日 YYYY-MM-DD（默认今天）",
    )
    args = parser.parse_args()

    train_start, train_end, backtest_start, backtest_end = _resolve_periods(
        args.years, args.asof
    )
    bm.BACKTEST_START = backtest_start
    bm.BACKTEST_END = backtest_end

    tag = f"{args.years:g}y" if args.years is not None else "1y_default"
    out_name = f"livermore_trail_reset_on_half_{tag}.json"

    print("=" * 100)
    print("  移动止盈：减半后高点是否重算（对照）")
    print(f"  训练: {train_start} ~ {train_end}")
    print(
        f"  回测: {backtest_start} ~ {backtest_end}  资金={INITIAL_CAPITAL:,}  X={BEST_X:.0%}"
    )
    print(
        f"  移动止盈 +{TRAIL_ACTIVATE_PCT:.0%} 后回撤 {TRAIL_PULLBACK_PCT:.0%} | "
        f"官方=减半后高点重算 | 对照=减半后同线清"
    )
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
    official_setting = official_livermore_setting(BEST_X)
    old_setting = {**official_setting, "trail_reset_high_on_half": False}

    row_official, _ = _run(lab, vt_symbols, signal_df, official_setting)
    row_old, _ = _run(lab, vt_symbols, signal_df, old_setting)

    result = {
        "X": BEST_X,
        "trail_activate_pct": TRAIL_ACTIVATE_PCT,
        "trail_pullback_pct": TRAIL_PULLBACK_PCT,
        "period": {
            "train": [train_start, train_end],
            "backtest": [backtest_start, backtest_end],
            "tag": tag,
        },
        "official_reset_high_on_half": row_official,
        "legacy_same_line": row_old,
    }

    print("\n" + "=" * 100)
    print(
        f"  {'策略':36s}  {'年化%':>10s}  {'总收益%':>10s}  {'夏普':>8s}  "
        f"{'最大回撤%':>10s}  {'成交':>8s}"
    )
    print(f"  {'-' * 36}  {'-' * 10}  {'-' * 10}  {'-' * 8}  {'-' * 10}  {'-' * 8}")
    _line("官方：减半后高点重算再回撤", row_official)
    _line("旧规则：减半后同线清剩仓", row_old)

    print("\n  退出事件:")
    print(
        f"    官方: 止损={row_official['stop_count']} 减半={row_official['half_count']} "
        f"回撤清={row_official['trail_clear_count']} 建仓={row_official['entry_count']} "
        f"加仓={row_official['add_count']}"
    )
    print(
        f"    旧规则: 止损={row_old['stop_count']} 减半={row_old['half_count']} "
        f"回撤清={row_old['trail_clear_count']} 建仓={row_old['entry_count']} "
        f"加仓={row_old['add_count']}"
    )
    print(
        f"\n  官方相对旧规则: "
        f"Δ年化={row_official['annual_return'] - row_old['annual_return']:+.2f}%  "
        f"Δ夏普={row_official['sharpe_ratio'] - row_old['sharpe_ratio']:+.2f}  "
        f"Δ回撤={row_official['max_ddpercent'] - row_old['max_ddpercent']:+.2f}%  "
        f"Δ回撤清={row_official['trail_clear_count'] - row_old['trail_clear_count']:+d}"
    )

    out_path = os.path.join(ALPHA_LAB_PATH, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  结果: {out_path}")
    print("\n✓ 对比完成!")


if __name__ == "__main__":
    main()
