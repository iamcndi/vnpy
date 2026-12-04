"""
日频自动流水线：更新日线 → 算信号 → 写入「模拟_自动」

  与「模拟_练习*」手动训练仓分开；默认只打专用自动仓。
  利弗莫尔：先卖（止损/减半/清仓）→ 加仓 → 突破建仓；成交价=交易日收盘。
  默认只预览，加 --execute 才写入账本。

用法:
  cd /Users/chendi/project/vnpy
  .venv/bin/python examples/alpha_a_share/sim_auto_daily.py
  .venv/bin/python examples/alpha_a_share/sim_auto_daily.py --execute
  .venv/bin/python examples/alpha_a_share/sim_auto_daily.py --execute --force
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

from vnpy.alpha import AlphaLab  # noqa: E402

from a_share_limits import is_a_share_limit_up  # noqa: E402
from datafeed import download_daily_data  # noqa: E402
from livermore_positions_store import (  # noqa: E402
    list_history,
    load_positions,
    resolve_paths,
    save_positions,
)
from livermore_rules import (  # noqa: E402
    BREAKOUT_WINDOW,
    LIVERMORE_TOP_N,
    MAX_HOLDINGS,
    MIN_LOT,
    TRAIL_RESET_HIGH_ON_HALF,
)
from paper_trade import (  # noqa: E402
    AUTO_SIM_ACCOUNT,
    COMMISSION_RATE_BUY,
    ensure_auto_sim_account,
    ensure_sim_account_name,
    execute_order,
    list_sim_accounts,
)
from horizons import FORECAST_HORIZONS, PRIMARY_HORIZON  # noqa: E402
from predict_daily import (  # noqa: E402
    ALPHA_LAB_PATH,
    _fmt_ret,
    _stock_name,
    compute_daily_signals,
    evaluate_held_action,
    is_n_day_breakout,
    load_latest_bar_prices,
    load_optimized_config,
    load_recent_closes,
    print_retrain_warning,
    round_lot,
    suggest_target_shares,
)
from stock_universe import STOCK_LIST  # noqa: E402

SOURCE = "sim_auto_daily"


@dataclass
class PlannedOrder:
    side: str  # buy / sell
    vt: str
    shares: int
    reason: str
    kind: str  # exit_clear | exit_half | add | entry
    hint: dict | None = None


def _already_ran(account: str, trade_date: str) -> bool:
    _, hist = resolve_paths(account)
    for row in reversed(list_history(path=hist)):
        if row.get("source") != SOURCE:
            continue
        note = str(row.get("note") or "")
        if trade_date in note or row.get("updated") == trade_date:
            return True
    return False


def _affordable_buy(cash: float, price: float, want: int) -> int:
    if price <= 0 or want < MIN_LOT or cash <= 0:
        return 0
    max_sh = int(cash / (price * (1.0 + COMMISSION_RATE_BUY) + 1e-12))
    max_sh = round_lot(max_sh)
    return min(want, max_sh)


def _held_map(book: dict) -> dict[str, dict]:
    return {
        vt: dict(p)
        for vt, p in (book.get("positions") or {}).items()
        if int((p or {}).get("shares", 0) or 0) > 0
    }


def _equity(book: dict, price_cache: dict[str, tuple[float | None, float | None]]) -> float:
    eq = float(book.get("cash", 0) or 0)
    for vt, pos in _held_map(book).items():
        px, _ = price_cache.get(vt, (None, None))
        if px:
            eq += int(pos.get("shares", 0) or 0) * px
    return eq


def _patch_after_half(account: str, vt: str, px: float) -> None:
    book = load_positions(account=account)
    pos = (book.get("positions") or {}).get(vt)
    if not isinstance(pos, dict):
        return
    pos["halved"] = True
    if TRAIL_RESET_HIGH_ON_HALF and px > 0:
        pos["high"] = float(px)
    save_positions(
        book,
        note=f"sim_auto_daily 减半后标记 halved"
        + (f" high→{px:.2f}" if TRAIL_RESET_HIGH_ON_HALF else ""),
        source=SOURCE,
        account=account,
        force_history=True,
    )


def _patch_after_add(account: str, vt: str) -> None:
    book = load_positions(account=account)
    pos = (book.get("positions") or {}).get(vt)
    if not isinstance(pos, dict):
        return
    pos["stage"] = 2
    save_positions(
        book,
        note=f"sim_auto_daily 加仓后 stage→2 {vt}",
        source=SOURCE,
        account=account,
        force_history=True,
    )


def _refresh_highs(
    account: str,
    price_cache: dict[str, tuple[float | None, float | None]],
) -> None:
    book = load_positions(account=account)
    changed: list[str] = []
    for vt, pos in _held_map(book).items():
        close, bar_high = price_cache.get(vt, (None, None))
        peak = max(float(pos.get("high") or 0), close or 0, bar_high or 0)
        old = float(pos.get("high") or 0)
        if peak > old + 1e-12:
            pos["high"] = peak
            changed.append(f"{vt} {old:.2f}→{peak:.2f}")
    if changed:
        save_positions(
            book,
            note=f"sim_auto_daily 刷新 high: {'、'.join(changed)}",
            source=SOURCE,
            account=account,
        )


def plan_orders(
    lab: AlphaLab,
    account: str,
    latest_date: datetime,
    top_candidates,
    candidate_set: set[str],
) -> tuple[list[PlannedOrder], dict]:
    book = load_positions(account=account)
    held = _held_map(book)

    symbols = set(candidate_set) | set(held)
    price_cache: dict[str, tuple[float | None, float | None]] = {
        vt: load_latest_bar_prices(lab, vt, latest_date) for vt in symbols
    }

    plans: list[PlannedOrder] = []

    # 1) 持仓退出 / 减半
    for vt, pos in list(held.items()):
        close, bar_high = price_cache.get(vt, (None, None))
        if close is None or close <= 0:
            continue
        action, note, hint = evaluate_held_action(
            pos, close, bar_high, vt in candidate_set
        )
        shares = int(pos.get("shares", 0) or 0)
        if action in ("止损清仓", "清仓"):
            plans.append(
                PlannedOrder("sell", vt, shares, note, "exit_clear", hint)
            )
        elif action == "减半":
            half = int(hint.get("shares") or round_lot(shares // 2))
            sell_sh = shares - half
            if sell_sh >= MIN_LOT:
                plans.append(
                    PlannedOrder("sell", vt, sell_sh, note, "exit_half", hint)
                )

    # 2) 加仓（按当前账本意图；执行时卖出后再评估现金）
    for vt, pos in list(held.items()):
        if any(p.vt == vt and p.kind.startswith("exit") for p in plans):
            continue
        close, bar_high = price_cache.get(vt, (None, None))
        if close is None or close <= 0:
            continue
        action, note, hint = evaluate_held_action(
            pos, close, bar_high, vt in candidate_set
        )
        if action != "加仓":
            continue
        equity = _equity(book, price_cache)
        budget = equity / LIVERMORE_TOP_N if equity > 0 else 0.0
        tgt = suggest_target_shares(budget, int(hint.get("stage", 2)), close)
        add_sh = max(0, tgt - int(pos.get("shares", 0) or 0))
        add_sh = round_lot(add_sh)
        if add_sh >= MIN_LOT:
            plans.append(PlannedOrder("buy", vt, add_sh, note, "add", hint))

    # 3) 突破建仓（空槽）
    entry_rows: list[dict] = []
    for row in top_candidates.iter_rows(named=True):
        vt = row["vt_symbol"]
        if vt in held:
            continue
        closes_ext = load_recent_closes(lab, vt, latest_date, BREAKOUT_WINDOW + 1)
        closes = (
            closes_ext[-BREAKOUT_WINDOW:]
            if len(closes_ext) >= BREAKOUT_WINDOW
            else closes_ext
        )
        if not is_n_day_breakout(closes, BREAKOUT_WINDOW):
            continue
        close = closes[-1] if closes else None
        pre_close = closes_ext[-2] if len(closes_ext) >= 2 else None
        if close is None:
            continue
        if (
            pre_close is not None
            and is_a_share_limit_up(vt, close, pre_close)
        ):
            continue
        entry_rows.append({"vt_symbol": vt, "close": close})

    slots_after_exit = MAX_HOLDINGS - (
        len(held) - sum(1 for p in plans if p.kind == "exit_clear")
    )
    equity = _equity(book, price_cache)
    budget = equity / LIVERMORE_TOP_N if equity > 0 else 0.0
    for row in entry_rows:
        if slots_after_exit <= 0:
            break
        vt = row["vt_symbol"]
        close = float(row["close"])
        tgt = suggest_target_shares(budget, 1, close)
        if tgt < MIN_LOT:
            continue
        plans.append(
            PlannedOrder(
                "buy",
                vt,
                tgt,
                f"Top{LIVERMORE_TOP_N}+{BREAKOUT_WINDOW}日突破建仓",
                "entry",
            )
        )
        slots_after_exit -= 1

    meta = {
        "book": book,
        "price_cache": price_cache,
        "equity": equity,
        "budget": budget,
        "held": len(held),
    }
    return plans, meta


def execute_plans(
    account: str,
    trade_date: str,
    plans: list[PlannedOrder],
    price_cache: dict[str, tuple[float | None, float | None]],
) -> list[str]:
    logs: list[str] = []
    for plan in plans:
        close, _ = price_cache.get(plan.vt, (None, None))
        if close is None or close <= 0:
            logs.append(f"跳过 {plan.vt}: 无收盘价")
            continue

        shares = plan.shares
        if plan.side == "buy":
            book = load_positions(account=account)
            cash = float(book.get("cash") or 0)
            shares = _affordable_buy(cash, close, shares)
            if shares < MIN_LOT:
                logs.append(
                    f"跳过买入 {plan.vt}: 现金不足或不足一手 "
                    f"(want={plan.shares}, cash={cash:.2f})"
                )
                continue

        code = plan.vt.split(".", 1)[0]
        result = execute_order(
            account,
            plan.side,
            code,
            shares,
            trade_date,
            price=close,
        )
        tag = "OK" if result.ok else "FAIL"
        logs.append(f"[{tag}] {plan.kind} {plan.side} {plan.vt} {shares}股 @ {close:.2f} | {plan.reason}")
        logs.append(f"       {result.message}")
        if not result.ok:
            continue
        if plan.kind == "exit_half":
            _patch_after_half(account, plan.vt, close)
        elif plan.kind == "add":
            _patch_after_add(account, plan.vt)

    _refresh_highs(account, price_cache)
    save_positions(
        load_positions(account=account),
        note=f"sim_auto_daily 日频自动 交易日={trade_date} 指令={len(plans)}",
        source=SOURCE,
        account=account,
        force_history=True,
    )
    return logs


def _print_top_candidates(lab: AlphaLab, latest_date: datetime, top_candidates) -> None:
    print(f"\n  —— Top{LIVERMORE_TOP_N} 候选（排序={PRIMARY_HORIZON}日预期）——")
    for i, row in enumerate(top_candidates.iter_rows(named=True), 1):
        vt = row["vt_symbol"]
        closes_ext = load_recent_closes(lab, vt, latest_date, BREAKOUT_WINDOW + 1)
        closes = (
            closes_ext[-BREAKOUT_WINDOW:]
            if len(closes_ext) >= BREAKOUT_WINDOW
            else closes_ext
        )
        breakout = is_n_day_breakout(closes, BREAKOUT_WINDOW)
        close = closes[-1] if closes else None
        pre_close = closes_ext[-2] if len(closes_ext) >= 2 else None
        limit_up = bool(
            close is not None
            and pre_close is not None
            and is_a_share_limit_up(vt, close, pre_close)
        )
        if breakout and limit_up:
            tag = "涨停观望"
        elif breakout:
            tag = "可建仓"
        else:
            tag = "观望"
        detail = " / ".join(
            f"{d}日 {_fmt_ret(row.get(f'ret_{d}d')).strip()}"
            for d in FORECAST_HORIZONS
        )
        close_s = f"{close:.2f}" if close is not None else "n/a"
        print(
            f"  {i}. {vt} ({_stock_name(vt)})  收盘={close_s}  [{tag}]  →  {detail}"
        )


def _save_signal(lab: AlphaLab, latest_date: datetime, result) -> None:
    save_cols = ["datetime", "vt_symbol", "predicted_return", "signal"]
    for days in FORECAST_HORIZONS:
        col = f"ret_{days}d"
        if col in result.columns:
            save_cols.append(col)
    lab.save_signal(
        f"lgb_pred_{latest_date.strftime('%Y%m%d')}",
        result.select(save_cols),
    )
    print(f"  信号已保存: lgb_pred_{latest_date.strftime('%Y%m%d')}")


def run_daily_auto_pipeline(
    *,
    account: str = "",
    execute: bool = False,
    force: bool = False,
    skip_download: bool = False,
) -> int:
    """
    日频自动流水线。返回进程码：0 成功，1 失败。
    execute=False 时只预览不写仓。
    """
    if account.strip():
        try:
            acc = ensure_sim_account_name(account)
        except ValueError as e:
            print(f"✗ {e}")
            return 1
    else:
        acc = ensure_auto_sim_account()

    if acc == AUTO_SIM_ACCOUNT:
        ensure_auto_sim_account()
    elif acc not in list_sim_accounts():
        print(f"✗ 模拟账户不存在: {acc}")
        print(f"  自动仓: {AUTO_SIM_ACCOUNT}；练习仓请在模拟操盘 Web 创建")
        return 1
    else:
        print(f"  ⚠ 当前账户不是专用自动仓 {AUTO_SIM_ACCOUNT}（手动练习仓请慎用自动下单）")

    mode = "执行" if execute else "预览(加 --execute 才成交)"
    print("=" * 72)
    print("  日频自动流水线：更新日线 → 信号 → 模拟_自动")
    print(f"  账户: {acc}  模式: {mode}")
    if acc == AUTO_SIM_ACCOUNT:
        print("  （专用自动仓；手动训练请用 模拟_练习* + 模拟操盘 Web）")
    print("=" * 72)

    lab = AlphaLab(ALPHA_LAB_PATH)
    vt_symbols = [f"{code}.{exch}" for code, exch, _ in STOCK_LIST]
    opt_config = load_optimized_config()

    if not skip_download:
        print("\n[1/4] 增量下载日线...")
        download_daily_data(lab, STOCK_LIST)
    else:
        print("\n[1/4] 跳过下载")

    print("\n[2/4] 计算日频信号...")
    computed = compute_daily_signals(lab, vt_symbols, opt_config)
    if computed is None:
        return 1
    latest_date, result, top_candidates, candidate_set = computed
    trade_date = latest_date.strftime("%Y-%m-%d")
    print(f"  交易日: {trade_date}  Top{LIVERMORE_TOP_N}候选={len(candidate_set)}")
    _print_top_candidates(lab, latest_date, top_candidates)
    _save_signal(lab, latest_date, result)
    print_retrain_warning(opt_config)

    if execute and _already_ran(acc, trade_date) and not force:
        print(f"\n✗ 本账户交易日 {trade_date} 已跑过流水线；加 --force 可重跑")
        return 1

    print("\n[3/4] 生成自动仓指令...")
    plans, meta = plan_orders(
        lab, acc, latest_date, top_candidates, candidate_set
    )
    book = meta["book"]
    print(
        f"  cash={book.get('cash')}  持仓={meta['held']}  "
        f"权益约={meta['equity']:,.0f}  单股预算约={meta['budget']:,.0f}"
    )
    if not plans:
        print("  （今日无买卖指令）")
    else:
        for i, p in enumerate(plans, 1):
            print(
                f"  {i}. [{p.kind}] {p.side.upper()} {_stock_name(p.vt)} {p.vt} "
                f"{p.shares}股  — {p.reason}"
            )

    print("\n[4/4] 写入账本..." if execute else "\n[4/4] 预览结束（未写入）")
    if not execute:
        print("  确认后加 --execute 写入「模拟_自动」。")
        return 0

    if not plans:
        _refresh_highs(acc, meta["price_cache"])
        save_positions(
            load_positions(account=acc),
            note=f"sim_auto_daily 日频流水线 交易日={trade_date} 无指令",
            source=SOURCE,
            account=acc,
            force_history=True,
        )
        print("✓ 无成交，已记流水")
        return 0

    print("  执行中...")
    for line in execute_plans(acc, trade_date, plans, meta["price_cache"]):
        print(f"  {line}")

    book2 = load_positions(account=acc)
    print(f"\n✓ 流水线完成  cash={book2.get('cash')}  持仓数={len(_held_map(book2))}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"日频自动流水线 →「{AUTO_SIM_ACCOUNT}」（更新日线/信号/自动下单）"
    )
    parser.add_argument(
        "--account",
        default="",
        help=f"模拟账户（默认 {AUTO_SIM_ACCOUNT}；改到练习仓需显式指定）",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="真正下单写账本（默认只预览）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="同一交易日已跑过仍再执行",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="跳过日线增量下载",
    )
    args = parser.parse_args()
    raise SystemExit(
        run_daily_auto_pipeline(
            account=args.account,
            execute=args.execute,
            force=args.force,
            skip_download=args.skip_download,
        )
    )


if __name__ == "__main__":
    main()
