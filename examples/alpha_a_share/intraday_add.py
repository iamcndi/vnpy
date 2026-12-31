"""
盘中开仓 / 加仓扫描（无分钟线，默认用最新日线收盘价）。

开仓（Top5 未持仓）:
  - 触发：现价 ≥ 近 20 日收盘高点（不含最新一根时的前高）
  - 委托：限价 [触发价, 触发价×101%]，首仓约 60% 单股预算

加仓（已持仓 stage=1）:
  - 触发：现价 ≥ last_buy × 110% 且仍在 Top5
  - 委托：限价 [触发价, 触发价×101%]，加至第 2 档约 40%

用法：
  .venv/bin/python examples/alpha_a_share/intraday_add.py
  .venv/bin/python examples/alpha_a_share/intraday_add.py --price 600487:61.20
  .venv/bin/python examples/alpha_a_share/intraday_add.py --account 本人 --price 300274:88.5

说明：无实时/分钟行情；盘中请用 --price 传入券商最新价。
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

from vnpy.alpha import AlphaLab
from vnpy.trader.constant import Interval

from check_trend import normalize_vt_symbol, stock_name
from datafeed import download_daily_data
from livermore_positions_store import all_prediction_accounts, load_positions
from livermore_rules import (
    ADD_NOTIONAL_FRAC,
    ADD_SPACING_PCT,
    BEAR_PULLBACK_PCT,
    BUY_NOTIONAL_MIN,
    DEFAULT_LIVE_RULE_MODE,
    ENTRY_INVALIDATE_PCT,
    LIVE_RULE_MODE_EQ20_ADD50,
    LIVE_RULE_MODE_LEGACY,
    LIVE_RULE_MODE_SHADOW,
    MAX_HOLDINGS,
    MAX_PYRAMID_STAGE,
    REGIME_ENTRY_ENABLED,
    SHADOW_ADD_FIRST_FRAC,
    SHADOW_ENTRY_EQUITY_FRAC,
    SHADOW_INTRADAY_STOP_SLIP_PCT,
    SHADOW_NOTIONAL_MAX_MULT,
    SHADOW_STOP_LOSS_PCT,
    VALID_LIVE_RULE_MODES,
    classify_existing_position_sizing,
    evaluate_shadow_held_action,
    format_intraday_stop_advice,
    plan_shadow_add,
    plan_shadow_entry,
    shadow_rules_summary,
)
from market_regime import is_hs300_bull
from predict_daily import (
    BREAKOUT_WINDOW,
    INTRADAY_MAX_CHASE_PCT,
    LIVERMORE_TOP_N,
    MIN_LOT,
    PYRAMID_FRACTIONS,
    STOP_LOSS_PCT,
    _account_label,
    breakout_trigger_price,
    evaluate_held_action,
    is_a_share_limit_up,
    is_n_day_breakout,
    load_latest_bar_prices,
    load_recent_closes,
    round_lot,
    suggest_target_shares,
)
from stock_universe import STOCK_LIST

ALPHA_LAB_PATH = os.path.join(PROJECT_DIR, "alpha_data")

# 距触发价 2% 以内视为「临近」
NEAR_TRIGGER_PCT = 0.02


def parse_price_spec(spec: str) -> tuple[str, float]:
    """解析 600487:61.2 / 600487.SSE=61.2 / 600487 61.2"""
    raw = spec.strip()
    for sep in (":", "=", "@"):
        if sep in raw:
            sym, px = raw.split(sep, 1)
            return normalize_vt_symbol(sym.strip()), float(px.strip())
    parts = raw.split()
    if len(parts) == 2:
        return normalize_vt_symbol(parts[0]), float(parts[1])
    raise ValueError(f"无法解析价格参数: {spec!r}（示例 600487:61.20）")


def load_top5_context(lab: AlphaLab) -> dict:
    """最新 ML Top5 与信号日期。"""
    signal_dir = Path(ALPHA_LAB_PATH) / "signal"
    files = sorted(signal_dir.glob("lgb_pred_*.parquet"))
    if not files:
        return {"available": False, "reason": "无预测信号，请先运行 predict_daily.py"}
    latest = files[-1]
    df = pl.read_parquet(latest).sort("predicted_return", descending=True)
    top5_df = df.head(LIVERMORE_TOP_N)
    top5_list = top5_df["vt_symbol"].to_list()
    return {
        "available": True,
        "signal_file": latest.name,
        "signal_date": latest.stem.replace("lgb_pred_", ""),
        "top5": set(top5_list),
        "top5_list": top5_list,
        "rank_map": {
            row["vt_symbol"]: i
            for i, row in enumerate(df.iter_rows(named=True), 1)
        },
    }


def estimate_equity(
    book: dict,
    vt_prices: dict[str, float],
    *,
    default_price: float | None = None,
    focus_vt: str | None = None,
) -> float:
    equity = float(book.get("cash", 0) or 0)
    for vt, pos in (book.get("positions") or {}).items():
        shares = int(pos.get("shares", 0) or 0)
        if shares <= 0:
            continue
        px = vt_prices.get(vt)
        if px is None and vt == focus_vt and default_price is not None:
            px = default_price
        if px is None:
            px = float(pos.get("cost", 0) or 0)
        equity += shares * px
    return equity


def classify_add_status(
    *,
    price: float,
    trigger: float,
    in_top5: bool,
    eligible: bool,
    stop_px: float,
) -> str:
    # 加仓不要求仍在 Top5（in_top5 保留参数兼容调用方）
    _ = in_top5
    if not eligible:
        return "不可加"
    if price <= stop_px:
        return "止损区"
    if price >= trigger:
        return "可加仓"
    gap = (trigger - price) / trigger if trigger > 0 else 1.0
    if gap <= NEAR_TRIGGER_PCT:
        return "临近触发"
    return "等待触发"


def scan_position(
    *,
    vt: str,
    pos: dict,
    book: dict,
    top5: set[str],
    rank_map: dict[str, int],
    price: float | None,
    bar_high: float | None,
    lab: AlphaLab,
    end_dt: datetime,
    manual_prices: set[str],
) -> dict | None:
    shares = int(pos.get("shares", 0) or 0)
    if shares <= 0:
        return None

    cost = float(pos.get("cost", 0) or 0)
    last_buy = float(pos.get("last_buy", cost) or cost)
    stage = int(pos.get("stage", 1) or 1)
    halved = bool(pos.get("halved", False))

    if price is None:
        price, bar_high = load_latest_bar_prices(lab, vt, end_dt)
    if price is None or price <= 0 or cost <= 0 or last_buy <= 0:
        return None

    in_top5 = vt in top5
    eligible = not halved and stage < MAX_PYRAMID_STAGE
    trigger = last_buy * (1.0 + ADD_SPACING_PCT)
    max_chase = trigger * (1.0 + INTRADAY_MAX_CHASE_PCT)
    stop_px = cost * (1.0 - STOP_LOSS_PCT)

    equity = estimate_equity(book, {vt: price}, default_price=price, focus_vt=vt)
    stock_budget = equity / LIVERMORE_TOP_N if equity > 0 else 0.0
    cash = float(book.get("cash", 0) or 0)
    add_notional = cash * ADD_NOTIONAL_FRAC
    if eligible and price > 0 and add_notional >= BUY_NOTIONAL_MIN:
        add_shares = round_lot(add_notional / price)
    else:
        add_shares = 0
    tgt_shares = shares + add_shares if eligible else shares

    action, note, hint = evaluate_held_action(pos, price, bar_high, in_top5)
    status = classify_add_status(
        price=price,
        trigger=trigger,
        in_top5=in_top5,
        eligible=eligible,
        stop_px=stop_px,
    )

    gap_pct = (trigger - price) / trigger * 100 if trigger > 0 else 0.0
    if price >= trigger:
        gap_pct = 0.0

    return {
        "vt_symbol": vt,
        "name": stock_name(vt),
        "shares": shares,
        "cost": cost,
        "last_buy": last_buy,
        "stage": stage,
        "halved": halved,
        "price": price,
        "price_source": "手动" if vt in manual_prices else "日线收盘",
        "trigger": trigger,
        "max_chase": max_chase,
        "stop_px": stop_px,
        "in_top5": in_top5,
        "rank": rank_map.get(vt),
        "eligible": eligible,
        "status": status,
        "gap_pct": gap_pct,
        "add_shares": add_shares,
        "tgt_shares": tgt_shares,
        "stock_budget": stock_budget,
        "held_action": action,
        "held_note": note,
        "add_now": status == "可加仓" and add_shares >= MIN_LOT,
    }


def scan_accounts(
    lab: AlphaLab,
    accounts: list[str | None],
    price_overrides: dict[str, float],
    *,
    end_dt: datetime | None = None,
) -> list[dict]:
    end_dt = end_dt or datetime.now()
    ml = load_top5_context(lab)
    if not ml.get("available"):
        raise RuntimeError(ml.get("reason", "缺少 ML 信号"))

    top5 = ml["top5"]
    rank_map = ml["rank_map"]
    manual = set(price_overrides)

    rows: list[dict] = []
    for acc in accounts:
        book = load_positions(account=acc)
        for vt, pos in (book.get("positions") or {}).items():
            px = price_overrides.get(vt)
            bar_high = None
            if px is not None:
                _, bar_high = load_latest_bar_prices(lab, vt, end_dt)
            item = scan_position(
                vt=vt,
                pos=pos,
                book=book,
                top5=top5,
                rank_map=rank_map,
                price=px,
                bar_high=bar_high,
                lab=lab,
                end_dt=end_dt,
                manual_prices=manual,
            )
            if item is None:
                continue
            item["account"] = acc
            item["account_label"] = _account_label(acc)
            rows.append(item)

    rows.sort(
        key=lambda r: (
            {"可加仓": 0, "临近触发": 1, "等待触发": 2, "掉出Top5": 3, "止损区": 4, "不可加": 5}.get(
                r["status"], 9
            ),
            r.get("rank") or 999,
            r["vt_symbol"],
        )
    )
    return rows


def classify_entry_status(*, price: float, trigger: float) -> str:
    if price >= trigger - 1e-9:
        return "可开仓"
    gap = (trigger - price) / trigger if trigger > 0 else 1.0
    if gap <= NEAR_TRIGGER_PCT:
        return "临近触发"
    return "等待突破"


def scan_entry_accounts(
    lab: AlphaLab,
    accounts: list[str | None],
    price_overrides: dict[str, float],
    ml: dict,
    *,
    end_dt: datetime | None = None,
) -> list[dict]:
    """Top5 未持仓且未收盘突破 → 盘中开仓扫描。"""
    end_dt = end_dt or datetime.now()
    top5_list: list[str] = list(ml.get("top5_list") or [])
    rank_map: dict[str, int] = ml.get("rank_map") or {}
    manual = set(price_overrides)

    rows: list[dict] = []
    for acc in accounts:
        book = load_positions(account=acc)
        held = {
            vt
            for vt, p in (book.get("positions") or {}).items()
            if int((p or {}).get("shares", 0) or 0) > 0
        }
        px_map: dict[str, float] = dict(price_overrides)
        for vt in held:
            if vt not in px_map:
                px, _ = load_latest_bar_prices(lab, vt, end_dt)
                if px:
                    px_map[vt] = px
        equity = estimate_equity(book, px_map)
        stock_budget = equity / LIVERMORE_TOP_N if equity > 0 else 0.0

        for vt in top5_list:
            if vt in held:
                continue
            # 多取 1 根用于昨收判定涨停；已收盘突破仍给出盘中确认价
            closes_ext = load_recent_closes(lab, vt, end_dt, BREAKOUT_WINDOW + 1)
            closes = (
                closes_ext[-BREAKOUT_WINDOW:]
                if len(closes_ext) >= BREAKOUT_WINDOW
                else closes_ext
            )
            if len(closes) < 2:
                continue
            already = is_n_day_breakout(closes, BREAKOUT_WINDOW)
            trigger = breakout_trigger_price(closes, BREAKOUT_WINDOW)
            if trigger is None:
                continue
            price = price_overrides.get(vt)
            if price is None:
                price, _ = load_latest_bar_prices(lab, vt, end_dt)
            if price is None or price <= 0:
                continue

            pre_close = closes_ext[-2] if len(closes_ext) >= 2 else None
            # 手填盘中价时，昨收取最新一根日线收盘（closes_ext[-1]）
            if vt in manual and closes_ext:
                pre_close = closes_ext[-1]
            at_limit = bool(
                pre_close is not None and is_a_share_limit_up(vt, price, pre_close)
            )

            max_chase = trigger * (1.0 + INTRADAY_MAX_CHASE_PCT)
            limit_lo = trigger
            ref_px = trigger
            if price >= trigger - 1e-9:
                # 已触达/已突破：限价跟现价，避免挂单上限低于市价
                limit_lo = price
                ref_px = price
                max_chase = price * (1.0 + INTRADAY_MAX_CHASE_PCT)
            tgt = suggest_target_shares(stock_budget, 1, ref_px)
            if at_limit:
                status = "涨停暂不可买"
            elif already:
                status = "已收盘突破"
            else:
                status = classify_entry_status(price=price, trigger=trigger)
            gap_pct = max(0.0, (trigger - price) / trigger * 100) if trigger > 0 else 0.0
            if price >= trigger - 1e-9:
                gap_pct = 0.0

            # 大盘熊市：突破后等回调，不把「已收盘突破」当即买
            note_extra = ""
            if REGIME_ENTRY_ENABLED:
                bull, _ = is_hs300_bull(end_dt)
                if not bull:
                    pend = (book.get("entry_pending") or {}).get(vt) or {}
                    peak = float(pend.get("peak") or price)
                    buy_line = peak * (1.0 - BEAR_PULLBACK_PCT)
                    floor = float(pend.get("floor") or trigger)
                    if price < floor - 1e-12 or (
                        peak > 0 and (peak - price) / peak >= ENTRY_INVALIDATE_PCT
                    ):
                        status = "熊市取消等待"
                        note_extra = "回撤过大或破底板"
                        tgt = 0
                    elif pend and price <= buy_line + 1e-9:
                        status = "熊市回调可买"
                        limit_lo = price
                        ref_px = price
                        max_chase = price * (1.0 + INTRADAY_MAX_CHASE_PCT)
                        tgt = suggest_target_shares(stock_budget, 1, ref_px)
                        note_extra = f"高点{peak:.2f} 买点≤{buy_line:.2f}"
                    elif already or pend:
                        status = "熊市等待回调"
                        note_extra = f"买点≤{buy_line:.2f}（高点回撤{BEAR_PULLBACK_PCT:.0%}）"
                        tgt = 0
                    elif status in ("可开仓", "已收盘突破"):
                        status = "熊市等待突破后回调"
                        tgt = 0

            rows.append(
                {
                    "account": acc,
                    "account_label": _account_label(acc),
                    "vt_symbol": vt,
                    "name": stock_name(vt),
                    "rank": rank_map.get(vt),
                    "price": price,
                    "price_source": "手动" if vt in manual else "日线收盘",
                    "trigger": trigger,
                    "limit_lo": limit_lo,
                    "max_chase": max_chase,
                    "tgt_shares": tgt,
                    "status": status,
                    "gap_pct": gap_pct,
                    "limit_up": at_limit,
                    "note_extra": note_extra,
                    "entry_now": status in ("可开仓", "已收盘突破", "熊市回调可买")
                    and tgt >= MIN_LOT,
                }
            )

    rows.sort(
        key=lambda r: (
            {
                "可开仓": 0,
                "已收盘突破": 1,
                "熊市回调可买": 1,
                "临近触发": 2,
                "等待突破": 3,
                "熊市等待回调": 3,
                "熊市等待突破后回调": 4,
                "熊市取消等待": 5,
                "涨停暂不可买": 6,
            }.get(r["status"], 9),
            r.get("rank") or 999,
            r["account_label"],
            r["vt_symbol"],
        )
    )
    return rows


def print_entry_report(rows: list[dict], ml: dict) -> None:
    print("=" * 88)
    print("  盘中开仓扫描（Top5 + 20日突破 / 大盘切换建仓）")
    print("=" * 88)
    print(
        f"  ML 信号: {ml.get('signal_file', '—')}  "
        f"Top{LIVERMORE_TOP_N}: {', '.join(ml.get('top5_list') or [])}"
    )
    if REGIME_ENTRY_ENABLED:
        bull, note = is_hs300_bull()
        print(f"  大盘: {note}")
        if not bull:
            print(
                f"  熊市规则: 突破后等高点回撤≥{BEAR_PULLBACK_PCT:.0%}再买；"
                f"≥{ENTRY_INVALIDATE_PCT:.0%}或破底板取消"
            )
    print(
        f"  规则: 现价≥近{BREAKOUT_WINDOW}日收盘高点开仓 | "
        f"限价 [触发, 触发×{1 + INTRADAY_MAX_CHASE_PCT:.0%}] | 首仓 {PYRAMID_FRACTIONS[0]:.0%} 预算"
    )
    print(
        "  价格说明: 无分钟/小时线；现价默认=最新日线收盘"
        "（盘前多为昨收，收盘后更新则为当日收盘）。盘中请 --price 传券商现价。"
    )
    print()

    if not rows:
        print("  （Top5 均已持仓，或无足够日线）")
        print("=" * 88)
        return

    buckets: dict[str, list] = {
        "可开仓": [],
        "已收盘突破": [],
        "熊市回调可买": [],
        "临近触发": [],
        "等待突破": [],
        "熊市等待回调": [],
        "熊市等待突破后回调": [],
        "熊市取消等待": [],
        "涨停暂不可买": [],
    }
    for r in rows:
        buckets.setdefault(r["status"], []).append(r)

    for title, key in (
        ("★ 可立即开仓（现价已触达）", "可开仓"),
        ("★ 已收盘突破（可按突破建仓）", "已收盘突破"),
        ("★ 熊市回调可买", "熊市回调可买"),
        ("◆ 临近触发（距触发价 ≤2%）", "临近触发"),
        ("○ 等待突破", "等待突破"),
        ("○ 熊市等待回调", "熊市等待回调"),
        ("○ 熊市等待突破后回调", "熊市等待突破后回调"),
        ("× 熊市取消等待", "熊市取消等待"),
        ("△ 涨停观望 / 暂不可买", "涨停暂不可买"),
    ):
        bucket = buckets.get(key) or []
        if not bucket:
            continue
        print(f"  —— {title} ({len(bucket)} 只) ——")
        for r in bucket:
            rank_s = f"#{r['rank']}" if r.get("rank") else "—"
            line = (
                f"    [{r['account_label']}] {r['vt_symbol']} ({r['name']})  "
                f"现价={r['price']:.2f}({r['price_source']})  "
                f"开仓≥{r['trigger']:.2f}  限价{r.get('limit_lo', r['trigger']):.2f}~{r['max_chase']:.2f}  "
                f"Top5={rank_s}"
            )
            if r.get("note_extra"):
                line += f"  | {r['note_extra']}"
            if r["status"] == "涨停暂不可买":
                line += "  → 涨停难成交，不建议追板"
            elif (
                r["status"] in ("可开仓", "已收盘突破", "临近触发", "熊市回调可买")
                and r["tgt_shares"] >= MIN_LOT
            ):
                line += f"  → 建议约 {r['tgt_shares']} 股"
            elif r["status"] == "等待突破":
                line += f"  → 还差 {r['gap_pct']:.1f}%"
            print(line)
        print()

    entry_now = [r for r in rows if r.get("entry_now")]
    if entry_now:
        print("  —— 盘中开仓委托清单 ——")
        for r in entry_now:
            print(
                f"    {r['vt_symbol']}  限价 {r.get('limit_lo', r['trigger']):.2f}~{r['max_chase']:.2f}  "
                f"数量约 {r['tgt_shares']} 股  账户={r['account_label']}"
            )
        print("  成交后: 写入 JSON → stage=1, cost/last_buy/high=成交价")
        print("          运行 snapshot_positions.py --account <名> --note \"盘中开仓\"")
    else:
        print("  （当前无「可开仓」；可挂触发价限价单，或 --price 传入现价再查）")

    print("=" * 88)


def print_report(rows: list[dict], ml: dict) -> None:
    print("=" * 88)
    print("  盘中加仓扫描（利弗莫尔金字塔第 2 档 / 40%）")
    print("=" * 88)
    print(
        f"  ML 信号: {ml.get('signal_file', '—')}  "
        f"Top{LIVERMORE_TOP_N}: {', '.join(ml.get('top5_list') or [])}"
    )
    print(
        f"  规则: 涨 {ADD_SPACING_PCT:.0%} 加仓 | "
        f"限价 [触发价, 触发价×{1 + INTRADAY_MAX_CHASE_PCT:.0%}] | 止损 -{STOP_LOSS_PCT:.0%}"
    )
    print(
        "  委托建议: 10:00 后挂单；价格触及触发价且仍在 Top5 时买至第 2 档；"
        "掉出 Top5 或进入止损区不加仓"
    )
    print()

    eligible_rows = [r for r in rows if r["eligible"]]
    skipped = [r for r in rows if not r["eligible"]]
    if not rows:
        print("  （无持仓）")
        print("=" * 88)
        return
    if not eligible_rows:
        print("  （持仓均已加满 stage=2 或已减半，无加仓档）")
        for r in skipped:
            print(
                f"    [{r['account_label']}] {r['vt_symbol']}  "
                f"stage={r['stage']} halved={r['halved']}  {r['shares']}股"
            )
        print("=" * 88)
        return

    buckets = {
        "可加仓": [],
        "临近触发": [],
        "等待触发": [],
        "掉出Top5": [],
        "止损区": [],
        "不可加": [],
    }
    for r in eligible_rows:
        buckets.setdefault(r["status"], []).append(r)

    for title, bucket in (
        ("★ 可立即加仓", buckets["可加仓"]),
        ("◆ 临近触发（距触发价 ≤2%）", buckets["临近触发"]),
        ("○ 等待触发", buckets["等待触发"]),
        ("× 掉出 Top5（不加仓）", buckets["掉出Top5"]),
        ("! 止损区（禁止加仓）", buckets["止损区"]),
    ):
        if not bucket:
            continue
        print(f"  —— {title} ({len(bucket)} 只) ——")
        for r in bucket:
            rank_s = f"#{r['rank']}" if r.get("rank") else "—"
            px_src = r["price_source"]
            line = (
                f"    [{r['account_label']}] {r['vt_symbol']} ({r['name']})  "
                f"{r['shares']}股 stage={r['stage']}  "
                f"现价={r['price']:.2f}({px_src})  触发≥{r['trigger']:.2f}  "
                f"限价≤{r['max_chase']:.2f}  Top5={rank_s}"
            )
            if r["status"] in ("可加仓", "临近触发") and r["add_shares"] >= MIN_LOT:
                line += f"  → 建议加 {r['add_shares']} 股至约 {r['tgt_shares']} 股"
            elif r["status"] == "等待触发":
                line += f"  → 还差 {r['gap_pct']:.1f}%"
            elif r["status"] == "掉出Top5":
                line += "  → 策略不加仓，持有管仓"
            print(line)
            if r["held_action"] in ("止损清仓", "清仓", "减半"):
                print(f"           └ 管仓: {r['held_action']} | {r['held_note']}")
        print()

    add_now = [r for r in rows if r.get("add_now")]
    if add_now:
        print("  —— 盘中委托清单 ——")
        for r in add_now:
            print(
                f"    {r['vt_symbol']}  限价 {r['trigger']:.2f}~{r['max_chase']:.2f}  "
                f"数量 {r['add_shares']} 股  账户={r['account_label']}"
            )
        print("  成交后: 更新 JSON → stage=2, last_buy=成交价, high=max(high,成交价)")
        print("          运行 snapshot_positions.py --account <名> --note \"盘中加仓\"")
    else:
        print("  （当前无「可加仓」标的；可挂触发价限价单等待，或用 --price 传入最新价再查）")

    if skipped:
        print(f"\n  —— 已满档 / 已减半 ({len(skipped)} 只，不加仓) ——")
        for r in skipped:
            print(
                f"    [{r['account_label']}] {r['vt_symbol']} ({r['name']})  "
                f"stage={r['stage']} halved={r['halved']}  {r['shares']}股"
            )

    print("=" * 88)


def scan_shadow_accounts(
    lab: AlphaLab,
    accounts: list[str | None],
    price_overrides: dict[str, float],
    ml: dict,
    *,
    end_dt: datetime | None = None,
) -> list[dict]:
    """
    影子模式（eq20_add50 + 6%名义止损）：逐账户独立扫描权益、现金、剩余名额、持仓与 Top5 建仓候选。
    两个账户互不挪用现金；同日多笔计划按顺序扣减该账户剩余可用现金。
    """
    end_dt = end_dt or datetime.now()
    today_str = end_dt.strftime("%Y-%m-%d")
    top5_list: list[str] = list(ml.get("top5_list") or [])
    top5_set = set(top5_list)
    rank_map: dict[str, int] = ml.get("rank_map") or {}
    manual = set(price_overrides)
    bull, regime_note = is_hs300_bull(end_dt) if REGIME_ENTRY_ENABLED else (True, "未启用大盘切换")

    results: list[dict] = []
    for acc in accounts:
        book = load_positions(account=acc)
        held_map = {
            vt: dict(p)
            for vt, p in (book.get("positions") or {}).items()
            if int((p or {}).get("shares", 0) or 0) > 0
        }
        px_map: dict[str, tuple[float | None, float | None]] = {}
        for vt in set(held_map) | top5_set:
            if vt in price_overrides:
                _, bar_high = load_latest_bar_prices(lab, vt, end_dt)
                px_map[vt] = (price_overrides[vt], bar_high)
            else:
                px_map[vt] = load_latest_bar_prices(lab, vt, end_dt)

        start_cash = float(book.get("cash", 0) or 0)
        equity = start_cash
        for vt, pos in held_map.items():
            px, _ = px_map.get(vt, (None, None))
            if px is None or px <= 0:
                px = float(pos.get("cost", 0) or 0)
            equity += int(pos.get("shares", 0) or 0) * px

        remaining_cash = start_cash
        planned_cash_used = 0.0
        slots_left = max(0, MAX_HOLDINGS - len(held_map))

        held_items: list[dict] = []
        for vt, pos in held_map.items():
            px, bar_high = px_map.get(vt, (None, None))
            if px is None or px <= 0:
                continue
            cost = float(pos.get("cost", 0) or 0)
            action, note, _ = evaluate_shadow_held_action(pos, px, bar_high, vt in top5_set)
            sz_label, sz_note = classify_existing_position_sizing(pos, px, equity)
            stop_advice = format_intraday_stop_advice(
                cost,
                stop_loss_pct=SHADOW_STOP_LOSS_PCT,
                slip_pct=SHADOW_INTRADAY_STOP_SLIP_PCT,
                last_buy_date=str(pos.get("last_buy_date") or ""),
                today_str=today_str,
            )
            add_plan = plan_shadow_add(
                pos=pos,
                equity=equity,
                remaining_cash=remaining_cash,
                price=px,
                consume_cash=True,
            )
            if add_plan["triggered"] and not add_plan["skipped"] and not add_plan["missing_first_notional"]:
                planned_cash_used += add_plan["est_cash"]
                remaining_cash = add_plan["new_remaining_cash"]
            held_items.append({
                "vt_symbol": vt,
                "name": stock_name(vt),
                "shares": int(pos.get("shares", 0) or 0),
                "stage": int(pos.get("stage", 1) or 1),
                "cost": cost,
                "price": px,
                "price_source": "手动" if vt in manual else "日线收盘",
                "action": action,
                "note": note,
                "sizing_label": sz_label,
                "sizing_note": sz_note,
                "stop_advice": stop_advice,
                "add_plan": add_plan,
            })

        entry_items: list[dict] = []
        for vt in top5_list:
            if vt in held_map:
                continue
            closes_ext = load_recent_closes(lab, vt, end_dt, BREAKOUT_WINDOW + 1)
            closes = closes_ext[-BREAKOUT_WINDOW:] if len(closes_ext) >= BREAKOUT_WINDOW else closes_ext
            if len(closes) < 2:
                continue
            already = is_n_day_breakout(closes, BREAKOUT_WINDOW)
            trigger = breakout_trigger_price(closes, BREAKOUT_WINDOW)
            if trigger is None:
                continue
            px, _ = px_map.get(vt, (None, None))
            if px is None or px <= 0:
                continue
            pre_close = closes_ext[-1] if (vt in manual and closes_ext) else (closes_ext[-2] if len(closes_ext) >= 2 else None)
            at_limit = bool(pre_close is not None and is_a_share_limit_up(vt, px, pre_close))

            actionable = False
            status = classify_entry_status(price=px, trigger=trigger)
            ref_px = px if px >= trigger - 1e-9 else trigger
            note_extra = ""
            if at_limit:
                status = "涨停暂不可买"
            elif already:
                status = "已收盘突破"
                actionable = True
            elif status == "可开仓":
                actionable = True

            if REGIME_ENTRY_ENABLED and not bull and not at_limit:
                pend = (book.get("entry_pending") or {}).get(vt) or {}
                peak = float(pend.get("peak") or px)
                buy_line = peak * (1.0 - BEAR_PULLBACK_PCT)
                floor = float(pend.get("floor") or trigger)
                if px < floor - 1e-12 or (peak > 0 and (peak - px) / peak >= ENTRY_INVALIDATE_PCT):
                    status = "熊市取消等待"
                    actionable = False
                    note_extra = "回撤过大或破底板"
                elif pend and px <= buy_line + 1e-9:
                    status = "熊市回调可买"
                    actionable = True
                    ref_px = px
                    note_extra = f"高点{peak:.2f} 买点≤{buy_line:.2f}"
                elif already or pend:
                    status = "熊市等待回调"
                    actionable = False
                    ref_px = buy_line
                    note_extra = f"买点≤{buy_line:.2f}"
                elif status in ("可开仓", "已收盘突破"):
                    status = "熊市等待突破后回调"
                    actionable = False

            plan = plan_shadow_entry(
                equity=equity,
                remaining_cash=remaining_cash,
                price=ref_px,
                slots_left=slots_left if actionable else max(slots_left, 1),
                consume_cash=actionable,
            )
            if actionable and not plan["skipped"]:
                planned_cash_used += plan["est_cash"]
                remaining_cash = plan["new_remaining_cash"]
                slots_left = max(0, slots_left - 1)

            entry_items.append({
                "vt_symbol": vt,
                "name": stock_name(vt),
                "rank": rank_map.get(vt),
                "price": px,
                "price_source": "手动" if vt in manual else "日线收盘",
                "trigger": trigger,
                "ref_px": ref_px,
                "status": status,
                "actionable": actionable,
                "note_extra": note_extra,
                "plan": plan,
            })

        results.append({
            "account": acc,
            "account_label": _account_label(acc),
            "regime_note": regime_note,
            "equity": equity,
            "start_cash": start_cash,
            "planned_cash_used": planned_cash_used,
            "remaining_cash": remaining_cash,
            "held_count": len(held_map),
            "slots_left": slots_left,
            "held_items": held_items,
            "entry_items": entry_items,
        })
    return results


def print_shadow_report(shadow_accounts: list[dict], ml: dict) -> None:
    print("\n" + "=" * 96)
    print("  [新规则影子模式 eq20_add50 + 6%名义止损] 盘中开仓 / 加仓 / 止损扫描")
    print("=" * 96)
    print(f"  规则: {shadow_rules_summary()}")
    print(
        f"  ML 信号: {ml.get('signal_file', '—')}  "
        f"Top{LIVERMORE_TOP_N}: {', '.join(ml.get('top5_list') or [])}"
    )
    print("  风险提示: 仅建议，不自动下单；不接触券商账号密码；6%为名义止损，不保证收益或单笔亏损≤10%")
    for acc_info in shadow_accounts:
        eq = acc_info["equity"]
        first_t = eq * SHADOW_ENTRY_EQUITY_FRAC
        cap_t = first_t * SHADOW_NOTIONAL_MAX_MULT
        add_r = first_t * SHADOW_ADD_FIRST_FRAC
        print(f"\n  ╔═ 账户: {acc_info['account_label']}  | 大盘: {acc_info['regime_note']}")
        print(
            f"  ║ 权益≈¥{eq:,.0f} | 期初现金=¥{acc_info['start_cash']:,.2f} | "
            f"持仓={acc_info['held_count']}/{MAX_HOLDINGS} | 首仓目标≈¥{first_t:,.0f}(上限¥{cap_t:,.0f}) | "
            f"标准加仓参考≈¥{add_r:,.0f}"
        )
        print(f"  ║ —— 持仓评估 / 盘中止损 / 加仓 ({len(acc_info['held_items'])} 只) ——")
        if acc_info["held_items"]:
            for it in acc_info["held_items"]:
                print(
                    f"  ║   {it['action']}  {it['vt_symbol']} ({it['name']})  {it['shares']}股 "
                    f"stage={it['stage']} 成本={it['cost']:.2f} 现价={it['price']:.2f}({it['price_source']}) | {it['note']}"
                )
                print(f"  ║       └ [{it['sizing_label']}] {it['sizing_note']}")
                print(f"  ║       └ 止损提示: {it['stop_advice']}")
                ap = it["add_plan"]
                if ap["missing_first_notional"]:
                    ce = ap["conservative_estimates"]
                    print(
                        f"  ║       └ 加仓状态: {ap['status']}（触发≥{ap['add_trigger_price']:.2f}）；"
                        f"保守估算参考: 权益10%=¥{ce['equity_10pct']:,.0f} / "
                        f"min(成本市值,标准首仓)×50%=¥{ce['cost_cap_50pct']:,.0f}"
                    )
                elif not ap["eligible"]:
                    print(f"  ║       └ 加仓状态: {ap['status']}（{ap['skip_reason']}）")
                else:
                    rs = f"（{ap['skip_reason']}）" if ap["skip_reason"] else ""
                    print(
                        f"  ║       └ 加仓状态: {ap['status']} | 触发≥{ap['add_trigger_price']:.2f} "
                        f"| 目标¥{ap['target_notional']:,.0f} | 建议{ap['shares']}股 "
                        f"| 预计占现¥{ap['est_cash']:,.0f}{rs}"
                    )
        else:
            print("  ║   （无持仓）")

        print(f"  ║ —— Top{LIVERMORE_TOP_N} 新建仓候选 ({len(acc_info['entry_items'])} 只，独立扣现金) ——")
        if acc_info["entry_items"]:
            for it in acc_info["entry_items"]:
                p = it["plan"]
                extra = f" | {it['note_extra']}" if it["note_extra"] else ""
                if p["shares"] > 0:
                    qty_txt = (
                        f"目标¥{p['target_notional']:,.0f} | 建议{p['shares']}股(≈¥{p['est_notional']:,.0f}) | "
                        f"占现¥{p['est_cash']:,.0f} | 6%止损={p['stop_price']:.2f} | "
                        f"加仓触发={p['add_trigger_price']:.2f}(预计¥{p['est_add_target']:,.0f})"
                    )
                else:
                    qty_txt = f"目标¥{p['target_notional']:,.0f} | [{p['status']}] {p['skip_reason']}"
                print(
                    f"  ║   #{it['rank']} {it['vt_symbol']} ({it['name']}) [{it['status']}] "
                    f"现价={it['price']:.2f} 触发={it['trigger']:.2f}{extra}"
                )
                print(f"  ║       └ {qty_txt}")
        else:
            print("  ║   （无空仓 Top5 候选）")
        print(
            f"  ╚═ 现金台账: 期初¥{acc_info['start_cash']:,.2f} - 计划占用¥{acc_info['planned_cash_used']:,.2f} "
            f"= 预计剩余¥{acc_info['remaining_cash']:,.2f}"
        )
    print("=" * 96)


def main() -> None:
    parser = argparse.ArgumentParser(description="盘中开仓/加仓扫描（全账户 / 单账户）")
    parser.add_argument("--account", default=None, help="仅扫描指定账户（默认全部）")
    parser.add_argument(
        "--price",
        action="append",
        default=[],
        metavar="CODE:PX",
        help="盘中价，如 600487:61.20（可多次指定）",
    )
    parser.add_argument("--update", action="store_true", help="扫描前更新日线")
    parser.add_argument(
        "--rule-mode",
        choices=list(VALID_LIVE_RULE_MODES),
        default=DEFAULT_LIVE_RULE_MODE,
        help="规则模式：shadow=新旧双轨同出(默认) | legacy=仅旧规则 | eq20_add50=仅新规则",
    )
    args = parser.parse_args()

    price_overrides: dict[str, float] = {}
    for spec in args.price:
        try:
            vt, px = parse_price_spec(spec)
            price_overrides[vt] = px
        except (ValueError, TypeError) as e:
            print(f"价格参数错误: {e}")
            raise SystemExit(1) from e

    accounts = [args.account] if args.account else all_prediction_accounts()
    lab = AlphaLab(ALPHA_LAB_PATH)

    if args.update:
        print("更新日线...")
        download_daily_data(lab, STOCK_LIST)

    ml = load_top5_context(lab)
    if not ml.get("available"):
        print(f"✗ {ml.get('reason', '缺少 ML 信号')}")
        raise SystemExit(1)

    acct_label = _account_label(args.account) if args.account else f"全部({len(accounts)}个)"
    print(f"\n  扫描账户: {acct_label}  | 规则模式: {args.rule_mode}")
    if price_overrides:
        print(f"  手动现价: {', '.join(f'{k}={v:.2f}' for k, v in price_overrides.items())}")
    else:
        print("  现价来源: 最新日线收盘（无分钟线；盘中请加 --price）")
    print()

    try:
        if args.rule_mode in (LIVE_RULE_MODE_SHADOW, LIVE_RULE_MODE_LEGACY):
            entry_rows = scan_entry_accounts(lab, accounts, price_overrides, ml)
            add_rows = scan_accounts(lab, accounts, price_overrides)
            print_entry_report(entry_rows, ml)
            print()
            print_report(add_rows, ml)
        if args.rule_mode in (LIVE_RULE_MODE_SHADOW, LIVE_RULE_MODE_EQ20_ADD50):
            shadow_accounts = scan_shadow_accounts(lab, accounts, price_overrides, ml)
            print_shadow_report(shadow_accounts, ml)
    except RuntimeError as e:
        print(f"✗ {e}")
        raise SystemExit(1) from e


if __name__ == "__main__":
    main()
