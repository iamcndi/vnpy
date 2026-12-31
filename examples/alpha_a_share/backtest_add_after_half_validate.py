"""
减半后再加：滚动窗口 + 交易级诊断（官方 vs 方案1）

  1) 滚动：多个截止日各跑 1 年，统计官方 / 方案1 胜率
  2) 诊断：在最长窗上拆「减半后再加」买单的后续去向与盈亏

用法:
  cd /Users/chendi/project/vnpy
  .venv/bin/python examples/alpha_a_share/backtest_add_after_half_validate.py --skip-download
  .venv/bin/python examples/alpha_a_share/backtest_add_after_half_validate.py --skip-download --months 12
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from statistics import mean, median

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

import polars as pl  # noqa: E402
from vnpy.alpha import AlphaLab  # noqa: E402
from vnpy.alpha.dataset import Segment  # noqa: E402
from vnpy.alpha.dataset.datasets.alpha_158 import Alpha158  # noqa: E402
from vnpy.alpha.model.lgb_model import LGBAlphaModel  # noqa: E402
from vnpy.trader.constant import Direction  # noqa: E402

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
POST_HALF_TAG = "减半后再加"


def _month_ends(end: date, months: int) -> list[date]:
    """含 end 所在月往前共 months 个自然月月末（若 end 非月末则用 end 本身代替当月）。"""
    out: list[date] = []
    y, m = end.year, end.month
    for _ in range(months):
        if len(out) == 0 and end.day < 28:
            # 首个截止用 asof 当天，便于对齐「今天」
            out.append(end)
        else:
            # 该月最后一天
            if m == 12:
                last = date(y, 12, 31)
            else:
                last = date(y, m + 1, 1) - timedelta(days=1)
            out.append(last)
        m -= 1
        if m <= 0:
            m = 12
            y -= 1
    out.reverse()
    # 去重保序
    seen: set[date] = set()
    uniq: list[date] = []
    for d in out:
        if d not in seen:
            seen.add(d)
            uniq.append(d)
    return uniq


def _slice_signal(signal_df: pl.DataFrame, start: str, end: str) -> pl.DataFrame:
    return signal_df.filter(
        (pl.col("datetime") >= datetime.strptime(start, "%Y-%m-%d"))
        & (pl.col("datetime") <= datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1))
    )


def _run(lab, vt_symbols, signal_df, setting: dict) -> tuple[dict, object]:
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
    return row, engine


def _diagnose_post_half_adds(engine) -> dict:
    """FIFO：标记「减半后再加」买入手数，直到卖出平掉，统计每笔回合盈亏。"""
    st = engine.strategy
    reasons = st.trade_reason_by_id
    trades = sorted(
        engine.get_all_trades(),
        key=lambda t: (t.datetime or datetime.min, t.vt_symbol, str(t.vt_tradeid)),
    )

    # per symbol: list of lots [{shares, price, kind}]
    lots: dict[str, list[dict]] = defaultdict(list)
    rounds: list[dict] = []

    # 策略里按 trade.tradeid 存；引擎侧常见 vt_tradeid=gateway.tradeid，两边都试
    tagged_reasons = sum(1 for r in reasons.values() if POST_HALF_TAG in (r or ""))

    for t in trades:
        vt = t.vt_symbol
        tid = str(getattr(t, "tradeid", "") or "")
        vtid = str(getattr(t, "vt_tradeid", "") or "")
        reason = reasons.get(tid, "") or reasons.get(vtid, "") or ""
        px = float(t.price)
        sh = int(t.volume)
        if sh <= 0 or px <= 0:
            continue

        if t.direction == Direction.LONG:
            kind = "post_half_add" if POST_HALF_TAG in reason else "other"
            lots[vt].append({"shares": sh, "price": px, "kind": kind, "dt": t.datetime})
            continue

        # SELL: FIFO consume
        remain = sh
        while remain > 0 and lots[vt]:
            lot = lots[vt][0]
            take = min(remain, lot["shares"])
            if lot["kind"] == "post_half_add":
                pnl_pct = (px - lot["price"]) / lot["price"]
                hold_days = None
                if t.datetime and lot["dt"]:
                    hold_days = (t.datetime.date() - lot["dt"].date()).days
                rounds.append(
                    {
                        "vt_symbol": vt,
                        "buy_dt": str(lot["dt"])[:19] if lot["dt"] else "",
                        "sell_dt": str(t.datetime)[:19] if t.datetime else "",
                        "buy_px": lot["price"],
                        "sell_px": px,
                        "shares": take,
                        "pnl_pct": round(pnl_pct * 100, 3),
                        "hold_days": hold_days,
                        "sell_reason": reason,
                    }
                )
            lot["shares"] -= take
            remain -= take
            if lot["shares"] <= 0:
                lots[vt].pop(0)

    if not rounds:
        return {
            "n": 0,
            "tagged_reason_count": tagged_reasons,
            "win_rate": None,
            "avg_pnl_pct": None,
            "med_pnl_pct": None,
            "avg_hold_days": None,
            "by_sell_reason": {},
            "rounds": [],
        }

    pnls = [r["pnl_pct"] for r in rounds]
    wins = sum(1 for x in pnls if x > 0)
    holds = [r["hold_days"] for r in rounds if r["hold_days"] is not None]
    by_reason: dict[str, dict] = {}
    for r in rounds:
        key = r["sell_reason"] or "(空)"
        bucket = by_reason.setdefault(key, {"n": 0, "pnls": []})
        bucket["n"] += 1
        bucket["pnls"].append(r["pnl_pct"])
    by_reason_sum = {
        k: {
            "n": v["n"],
            "avg_pnl_pct": round(mean(v["pnls"]), 3),
            "win_rate": round(sum(1 for x in v["pnls"] if x > 0) / v["n"], 3),
        }
        for k, v in sorted(by_reason.items(), key=lambda kv: -kv[1]["n"])
    }
    return {
        "n": len(rounds),
        "tagged_reason_count": tagged_reasons,
        "win_rate": round(wins / len(rounds), 3),
        "avg_pnl_pct": round(mean(pnls), 3),
        "med_pnl_pct": round(median(pnls), 3),
        "avg_hold_days": round(mean(holds), 1) if holds else None,
        "by_sell_reason": by_reason_sum,
        "rounds": rounds,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--months", type=int, default=12, help="滚动截止月数（各跑1年）")
    parser.add_argument("--asof", default="", help="最后一个截止日 YYYY-MM-DD，默认今天")
    args = parser.parse_args()

    asof = datetime.strptime(args.asof, "%Y-%m-%d").date() if args.asof else date.today()
    ends = _month_ends(asof, args.months)
    windows = []
    for e in ends:
        s = e - timedelta(days=365)
        windows.append((s.isoformat(), e.isoformat()))

    global_start = windows[0][0]
    global_end = windows[-1][1]
    train_end = (datetime.strptime(global_start, "%Y-%m-%d").date() - timedelta(days=1)).isoformat()
    train_start = DEFAULT_TRAIN_START
    if train_start >= train_end:
        train_start = (
            datetime.strptime(global_start, "%Y-%m-%d").date() - timedelta(days=400)
        ).isoformat()

    print("=" * 100)
    print("  减半后再加验证：滚动1年窗（官方 vs 方案1）+ 交易级诊断")
    print(f"  训练: {train_start} ~ {train_end}")
    print(f"  信号覆盖: {global_start} ~ {global_end}  窗数={len(windows)}  资金={INITIAL_CAPITAL:,}")
    print("=" * 100)

    lab = AlphaLab(ALPHA_LAB_PATH)
    vt_symbols = [f"{code}.{exch}" for code, exch, _ in STOCK_LIST]
    setup_contracts(lab)

    if not args.skip_download:
        print("\n[1/4] 增量下载日线...")
        download_daily_data(lab, STOCK_LIST, train_start)
    else:
        print("\n[1/4] 跳过下载 (--skip-download)")

    print("\n[2/4] 训练 LightGBM（一次，供全部窗口切片）...")
    bm.BACKTEST_START = global_start
    bm.BACKTEST_END = global_end
    df = build_dataset_df(lab, vt_symbols, train_start, global_end, LOOKBACK_DAYS)
    dataset = Alpha158(
        df=df,
        train_period=(train_start, train_end),
        valid_period=(global_start, global_end),
        test_period=(global_start, global_end),
    )
    dataset.prepare_data(max_workers=4)
    model = LGBAlphaModel()
    model.fit(dataset)
    preds = model.predict(dataset, Segment.TEST)
    test_raw = dataset.fetch_raw(Segment.TEST)
    signal_all = test_raw.select(["datetime", "vt_symbol"]).with_columns(
        pl.Series("signal", preds)
    )

    official = official_livermore_setting(BEST_X)
    scheme_b = {**official, "reset_add_anchor_on_half": True}

    print("\n[3/4] 滚动回测...")
    rows = []
    for i, (w_start, w_end) in enumerate(windows, 1):
        bm.BACKTEST_START = w_start
        bm.BACKTEST_END = w_end
        sig = _slice_signal(signal_all, w_start, w_end)
        if len(sig) < 100:
            print(f"  [{i}/{len(windows)}] {w_start}~{w_end} 信号过少，跳过")
            continue
        row_off, _ = _run(lab, vt_symbols, sig, official)
        row_b, _ = _run(lab, vt_symbols, sig, scheme_b)
        rec = {
            "start": w_start,
            "end": w_end,
            "official": row_off,
            "scheme1": row_b,
            "d_annual": row_b["annual_return"] - row_off["annual_return"],
            "d_sharpe": row_b["sharpe_ratio"] - row_off["sharpe_ratio"],
            "d_dd": row_b["max_ddpercent"] - row_off["max_ddpercent"],
            "b_wins_annual": row_b["annual_return"] > row_off["annual_return"],
            "b_wins_sharpe": row_b["sharpe_ratio"] > row_off["sharpe_ratio"],
        }
        rows.append(rec)
        print(
            f"  [{i}/{len(windows)}] {w_start}~{w_end}  "
            f"官方年化{row_off['annual_return']:7.2f}/夏普{row_off['sharpe_ratio']:5.2f}  "
            f"方案1 {row_b['annual_return']:7.2f}/{row_b['sharpe_ratio']:5.2f}  "
            f"Δ年化{rec['d_annual']:+6.2f} Δ夏普{rec['d_sharpe']:+5.2f}"
        )

    n = len(rows) or 1
    win_a = sum(1 for r in rows if r["b_wins_annual"])
    win_s = sum(1 for r in rows if r["b_wins_sharpe"])
    avg_da = mean([r["d_annual"] for r in rows]) if rows else float("nan")
    avg_ds = mean([r["d_sharpe"] for r in rows]) if rows else float("nan")

    print("\n" + "=" * 100)
    print("  滚动汇总（方案1 vs 官方）")
    print(
        f"  窗数={len(rows)}  年化胜率={win_a}/{len(rows)} ({win_a/n:.0%})  "
        f"夏普胜率={win_s}/{len(rows)} ({win_s/n:.0%})  "
        f"平均Δ年化={avg_da:+.2f}%  平均Δ夏普={avg_ds:+.2f}"
    )

    print("\n[4/4] 交易级诊断（最长窗=末窗，方案1）...")
    last = windows[-1]
    bm.BACKTEST_START, bm.BACKTEST_END = last
    # 用全覆盖期做诊断，样本更多
    bm.BACKTEST_START = global_start
    bm.BACKTEST_END = global_end
    sig_full = _slice_signal(signal_all, global_start, global_end)
    row_b_full, eng_b = _run(lab, vt_symbols, sig_full, scheme_b)
    row_off_full, _ = _run(lab, vt_symbols, sig_full, official)
    diag = _diagnose_post_half_adds(eng_b)

    print(
        f"  全期 {global_start}~{global_end}  "
        f"官方年化{row_off_full['annual_return']:.2f}/夏普{row_off_full['sharpe_ratio']:.2f}  "
        f"方案1 {row_b_full['annual_return']:.2f}/{row_b_full['sharpe_ratio']:.2f}"
    )
    print(
        f"  「减半后再加」回合数={diag['n']}  胜率={diag['win_rate']}  "
        f"均盈亏%={diag['avg_pnl_pct']}  中位%={diag['med_pnl_pct']}  "
        f"均持有天={diag['avg_hold_days']}"
    )
    if diag["by_sell_reason"]:
        print("  按卖出原因:")
        for reason, info in list(diag["by_sell_reason"].items())[:8]:
            print(
                f"    n={info['n']:3d}  胜率={info['win_rate']:.0%}  "
                f"均盈亏={info['avg_pnl_pct']:+.2f}%  | {reason[:60]}"
            )

    out = {
        "train": [train_start, train_end],
        "signal_span": [global_start, global_end],
        "rolling": {
            "windows": [
                {
                    "start": r["start"],
                    "end": r["end"],
                    "d_annual": r["d_annual"],
                    "d_sharpe": r["d_sharpe"],
                    "d_dd": r["d_dd"],
                    "official_annual": r["official"]["annual_return"],
                    "scheme1_annual": r["scheme1"]["annual_return"],
                    "official_sharpe": r["official"]["sharpe_ratio"],
                    "scheme1_sharpe": r["scheme1"]["sharpe_ratio"],
                }
                for r in rows
            ],
            "scheme1_annual_win_rate": win_a / n,
            "scheme1_sharpe_win_rate": win_s / n,
            "avg_d_annual": avg_da,
            "avg_d_sharpe": avg_ds,
        },
        "full_span": {
            "official": row_off_full,
            "scheme1": row_b_full,
        },
        "post_half_add_diagnosis": {
            k: v for k, v in diag.items() if k != "rounds"
        },
        "post_half_add_rounds": diag["rounds"],
    }
    out_path = os.path.join(ALPHA_LAB_PATH, "livermore_add_after_half_validate.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  结果: {out_path}")
    print("\n✓ 验证完成!")


if __name__ == "__main__":
    main()
