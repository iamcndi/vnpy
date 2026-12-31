"""
每日 ETF 定投计划（规则 A：估值/价格分位）。

每天手动跑一次：列出全部篮子（含北证50、恒生科技）的当前建议，自行挑选当天要操作的项。

用法：
  cd /Users/chendi/project/vnpy
  .venv/bin/python examples/alpha_a_share/fund_dca_daily.py
  .venv/bin/python examples/alpha_a_share/fund_dca_daily.py --skip-download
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

from backtest_fund_dca import (
    ALPHA_LAB_PATH,
    BASKET_NAME,
    BASKET_ORDER,
    DATA_WARMUP_START,
    ETF_LIST,
    IndicatorRow,
    RowSignal,
    SELL_FLAT,
    SELL_HALF,
    SELL_NONE,
    WEEKLY_BUDGET,
    build_indicator_map,
    rule_a,
    setup_contracts,
)
from datafeed import data_end_date, download_daily_data

PLAN_DIR = os.path.join(ALPHA_LAB_PATH, "fund_dca", "daily_plans")

SELL_CN = {
    SELL_NONE: "不卖",
    SELL_HALF: "减半",
    SELL_FLAT: "清仓",
}

WEEKDAY_CN = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

# 与 rule_a 档位一致，便于文案对照
RULE_A_BANDS = (
    (0.20, "≤20%", "历史极低/很便宜", 2.0, SELL_NONE),
    (0.40, "20%～40%", "偏低/偏便宜", 1.5, SELL_NONE),
    (0.60, "40%～60%", "中性区间", 1.0, SELL_NONE),
    (0.80, "60%～80%", "偏高/偏贵", 0.5, SELL_NONE),
    (0.90, "80%～90%", "昂贵", 0.0, SELL_HALF),
    (1.01, ">90%", "极贵", 0.0, SELL_FLAT),
)


def _band_for(pct: float) -> tuple[str, str, float, str]:
    """返回 (档位区间, 贵贱描述, 倍率, 卖出动作)。"""
    if pct != pct:  # NaN
        return ("无分位", "数据不足，按定额兜底", 1.0, SELL_NONE)
    for upper, label, tone, mult, sell in RULE_A_BANDS:
        if pct <= upper:
            return (label, tone, mult, sell)
    return (">90%", "极贵", 0.0, SELL_FLAT)


def _metric_desc(row: IndicatorRow, val_note: str) -> str:
    if row.valuation_proxy == "pe":
        return (
            f"指数 PE 近约 5 年历史分位（来源 {val_note}）；"
            "分位越低表示相对历史越便宜"
        )
    return (
        f"ETF 收盘价近约 5 年历史分位（价格代理，来源 {val_note}）；"
        "无稳定 PE 时用价格分位近似贵贱，越低越相对便宜"
    )


def _action_summary(sig: RowSignal, budget: float) -> str:
    if sig.sell_action == SELL_FLAT:
        return "清仓，不买"
    if sig.sell_action == SELL_HALF:
        return "持仓减半，不买"
    amt = budget * sig.buy_mult
    if sig.buy_mult <= 0:
        return "不买"
    if sig.buy_mult == 1.0:
        return f"定额买入约 {amt:.0f} 元"
    if sig.buy_mult > 1.0:
        return f"加码 {sig.buy_mult:.1f}x，约 {amt:.0f} 元"
    return f"减码 {sig.buy_mult:.1f}x，约 {amt:.0f} 元"


def _detailed_reason(
    *,
    basket: str,
    vt: str,
    data_date: str,
    row: IndicatorRow,
    sig: RowSignal,
    budget: float,
    val_note: str,
) -> str:
    pct = row.pe_pct
    band, tone, _mult, _sell = _band_for(pct)
    pct_s = "n/a" if pct != pct else f"{pct * 100:.1f}%"
    metric = _metric_desc(row, val_note)
    summary = _action_summary(sig, budget)

    lines = [
        f"【{basket} {vt}】数据日 {data_date}",
        f"  指标: {metric}",
        f"  当前分位: {pct_s} → 落入规则档「{band}」（{tone}）",
        f"  规则 A 映射: 该档对应买倍率 {_mult if pct == pct else 1.0}x、"
        f"卖出「{SELL_CN.get(_sell, _sell)}」",
        f"  今日建议: {summary}",
    ]
    if sig.sell_action == SELL_FLAT:
        lines.append(
            "  原因: 分位超过 90%，视为极贵区间，优先兑现风险，本篮暂停定投。"
        )
    elif sig.sell_action == SELL_HALF:
        lines.append(
            "  原因: 分位处于 80%～90% 昂贵区，先减半降仓，本篮暂不定投买入。"
        )
    elif pct != pct:
        lines.append(
            "  原因: 分位缺失，无法判断贵贱，按基准定额 1.0x 保守处理。"
        )
    elif sig.buy_mult >= 2.0:
        lines.append(
            "  原因: 分位处于历史极低区（≤20%），加大定投力度摊低成本。"
        )
    elif sig.buy_mult >= 1.5:
        lines.append(
            "  原因: 分位偏低（20%～40%），略高于定额加码买入。"
        )
    elif sig.buy_mult >= 1.0:
        lines.append(
            "  原因: 分位中性（40%～60%），维持基准定额定投。"
        )
    else:
        lines.append(
            "  原因: 分位偏高（60%～80%），仍可定投但减半金额，避免追高。"
        )
    lines.append(
        f"  参考价: 收盘 {row.close:.3f}"
        + (f"，MA20 {row.ma20:.3f}" if row.ma20 == row.ma20 else "")
        + (f"，MA60 {row.ma60:.3f}" if row.ma60 == row.ma60 else "")
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="每日 ETF 定投计划（规则 A）")
    ap.add_argument("--skip-download", action="store_true", help="跳过日线下载")
    ap.add_argument(
        "--budget",
        type=float,
        default=WEEKLY_BUDGET,
        help=f"每篮单次基准预算（默认 {WEEKLY_BUDGET:.0f}，与回测周预算同口径）",
    )
    ap.add_argument(
        "--as-of",
        default="",
        help="锚定日期 YYYY-MM-DD（默认今天；指标用该日及之前最新收盘）",
    )
    args = ap.parse_args()

    today = datetime.strptime(args.as_of, "%Y-%m-%d") if args.as_of else datetime.now()
    as_of_str = today.strftime("%Y-%m-%d")
    weekday = WEEKDAY_CN[today.weekday()]
    end = data_end_date()

    lab = AlphaLab(ALPHA_LAB_PATH)
    setup_contracts(lab)

    if not args.skip_download:
        print(f"[1/3] 更新 ETF 日线 → {end}")
        download_daily_data(lab, ETF_LIST, DATA_WARMUP_START)
    else:
        print("[1/3] 跳过下载，使用本地日线")

    print("[2/3] 计算估值/价格分位 …")
    ind_map, val_notes = build_indicator_map(
        lab, list(BASKET_ORDER), DATA_WARMUP_START, end
    )

    latest_data_dates: list[str] = []

    print("[3/3] 当日计划（全部篮子，自行挑选当天操作项）\n")
    print(f"  日期: {as_of_str}（{weekday}）")
    print(f"  规则: A 估值/价格分位 | 每篮基准预算: {args.budget:.0f} 元")
    print(
        f"  说明: 共 {len(BASKET_ORDER)} 只篮子；先看汇总表，再看下方详细原因；"
        "自行选当天要做的几只\n"
    )

    header = (
        f"{'篮子':8s} {'代码':14s} {'数据日':10s} {'分位':>6s} {'来源':6s} "
        f"{'倍率':>5s} {'建议金额':>8s} {'卖出':4s}  摘要"
    )
    print(header)
    print("-" * 100)

    plans: list[dict] = []
    reasons: list[str] = []
    total_buy = 0.0

    for vt in BASKET_ORDER:
        candidates = [
            d for (d, s) in ind_map.keys() if s == vt and d <= as_of_str
        ]
        if not candidates:
            print(f"{BASKET_NAME.get(vt, vt):8s} {vt:14s}  （无数据）")
            continue
        day = max(candidates)
        latest_data_dates.append(day)
        row = ind_map[(day, vt)]
        sig = rule_a(row)
        pct = row.pe_pct
        pct_s = f"{pct * 100:.1f}%" if pct == pct else "n/a"
        amount = 0.0 if sig.sell_action != SELL_NONE else args.budget * sig.buy_mult
        total_buy += amount
        val_note = val_notes.get(vt, row.valuation_proxy)
        summary = _action_summary(sig, args.budget)
        reason = _detailed_reason(
            basket=BASKET_NAME.get(vt, vt),
            vt=vt,
            data_date=day,
            row=row,
            sig=sig,
            budget=args.budget,
            val_note=val_note,
        )
        reasons.append(reason)
        band, tone, _, _ = _band_for(pct)
        proxy = "PE" if row.valuation_proxy == "pe" else "价格"
        print(
            f"{BASKET_NAME.get(vt, ''):8s} {vt:14s} {day:10s} {pct_s:>6s} {proxy:6s} "
            f"{sig.buy_mult:5.1f}x {amount:8.0f} {SELL_CN.get(sig.sell_action, sig.sell_action):4s}  {summary}"
        )
        plans.append({
            "basket": BASKET_NAME.get(vt, vt),
            "vt_symbol": vt,
            "data_date": day,
            "percentile": None if pct != pct else round(float(pct), 4),
            "percentile_pct": None if pct != pct else round(float(pct) * 100, 2),
            "band": band,
            "band_tone": tone,
            "valuation_source": val_note,
            "buy_mult": sig.buy_mult,
            "suggested_amount": round(amount, 2),
            "sell_action": sig.sell_action,
            "sell_cn": SELL_CN.get(sig.sell_action, sig.sell_action),
            "action_summary": summary,
            "reason": reason,
            "close": row.close,
        })

    data_basis = max(latest_data_dates) if latest_data_dates else ""
    print("-" * 100)
    print(f"  若全部 {len(plans)} 项全做，合计建议买入约 {total_buy:.0f} 元（未计卖出回笼）")
    print(f"  指标数据截至: {data_basis}")

    print("\n======== 详细原因 ========")
    for reason in reasons:
        print()
        print(reason)

    os.makedirs(PLAN_DIR, exist_ok=True)
    out_path = os.path.join(PLAN_DIR, f"{as_of_str}.json")
    payload = {
        "plan_date": as_of_str,
        "weekday": weekday,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data_basis": data_basis,
        "rule": "A",
        "budget_per_basket": args.budget,
        "total_suggested_buy": round(total_buy, 2),
        "valuation_notes": val_notes,
        "plans": plans,
        "note": "列出全部篮子；自行挑选当天操作项",
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {out_path}")


if __name__ == "__main__":
    main()
