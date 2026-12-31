"""
利弗莫尔官方规则集（实盘 / 回测共用）

改参数只改本文件；predict_daily / backtest / check_trend / intraday_add 从此导入。
"""

from __future__ import annotations

# —— 选股 / 名额 ——
LIVERMORE_TOP_N = 5
MAX_HOLDINGS = 5
BREAKOUT_WINDOW = 20

# —— 大盘切换建仓（回测最优：熊市回调 3%）——
# 牛：沪深300 收盘>MA60 且 MA20>MA60 → 突破即买
# 熊：突破后自高点回撤 ≥ BEAR_PULLBACK 再建仓；≥ INVALIDATE 或破底板/掉出 Top5 取消
REGIME_ENTRY_ENABLED = True
BEAR_PULLBACK_PCT = 0.03
ENTRY_INVALIDATE_PCT = 0.15

# —— 仓位 ——
# 建仓：现金 / 剩余空槽（回测）；日频建议用 equity/TopN 作单票预算
# 加仓：不要求仍在 Top5；最多再加 1 次；金额≈可用现金×比例且≥下限
ADD_SPACING_PCT = 0.10
MAX_PYRAMID_STAGE = 2  # 1=仅建仓，2=已加仓一次
ADD_NOTIONAL_FRAC = 0.25
BUY_NOTIONAL_MIN = 10_000
MIN_LOT = 100
# 兼容旧展示字段：首仓满预算；第二段仅表示「可再加一次」，不再按 60/40 缩仓
PYRAMID_FRACTIONS = (1.0, 1.0)

# —— 退出 ——
STOP_LOSS_PCT = 0.07
TRAIL_ACTIVATE_PCT = 0.15
TRAIL_PULLBACK_PCT = 0.08
# True（官方）：减半当日把持仓高点收到减半价，剩仓再从新高点回撤 TRAIL_PULLBACK 才清
# False：减半后仍相对原高点回撤 → 清剩仓（旧同线）
TRAIL_RESET_HIGH_ON_HALF = True
# 早期盈利区：峰值浮盈 ∈ [arm, trail) 时，吐回峰值利润 giveback → 清仓
# giveback=0 表示关闭；打开时用 EARLY_ZONE_GIVEBACK_WHEN_ON（勿把 0 当成「吐回 0% 即卖」）
EARLY_ZONE_ARM_PCT = 0.03
EARLY_ZONE_GIVEBACK_WHEN_ON = 0.70
EARLY_ZONE_GIVEBACK_PCT = 0.0  # 当前官方：关闭

# —— 回测资金（仅回测使用）——
INITIAL_CAPITAL = 200_000

# —— 研究网格（非官方默认；脚本可选）——
ADD_SPACING_GRID = [0.05, 0.08, 0.10]
STOP_LOSS_GRID = [0.05, 0.07, 0.09]
TRAIL_PULLBACK_GRID = [0.05, 0.08, 0.10]
EARLY_ZONE_GIVEBACK_GRID = [0.0, 0.50, 0.70]


def early_zone_enabled() -> bool:
    return EARLY_ZONE_GIVEBACK_PCT > 1e-12


def official_livermore_setting(add_spacing_pct: float | None = None) -> dict:
    """回测 LivermoreStrategy 的官方 setting（与实盘一致）。"""
    on = early_zone_enabled()
    return {
        "add_spacing_pct": ADD_SPACING_PCT if add_spacing_pct is None else add_spacing_pct,
        "stop_loss_pct": STOP_LOSS_PCT,
        "trail_activate_pct": TRAIL_ACTIVATE_PCT,
        "trail_pullback_pct": TRAIL_PULLBACK_PCT,
        "trail_reset_high_on_half": TRAIL_RESET_HIGH_ON_HALF,
        "profit_lock_arm_pct": EARLY_ZONE_ARM_PCT if on else 0.0,
        "early_zone_giveback_pct": EARLY_ZONE_GIVEBACK_PCT if on else 0.0,
        "early_zone_pullback_pct": 0.0,
        "profit_lock_exit_pct": 0.0,
        "trail_giveback_pct": 0.0,
    }


def early_zone_on_setting(add_spacing_pct: float | None = None) -> dict:
    """对照：强制打开早期区（吐回 WHEN_ON），用于回测提示。"""
    x = ADD_SPACING_PCT if add_spacing_pct is None else add_spacing_pct
    st = official_livermore_setting(x)
    st["profit_lock_arm_pct"] = EARLY_ZONE_ARM_PCT
    st["early_zone_giveback_pct"] = EARLY_ZONE_GIVEBACK_WHEN_ON
    return st


def early_zone_off_setting(add_spacing_pct: float | None = None) -> dict:
    """对照：强制关闭早期区。"""
    x = ADD_SPACING_PCT if add_spacing_pct is None else add_spacing_pct
    st = official_livermore_setting(x)
    st["profit_lock_arm_pct"] = 0.0
    st["early_zone_giveback_pct"] = 0.0
    return st


def rules_summary() -> str:
    early = (
        f"早期区{EARLY_ZONE_ARM_PCT:.0%}~{TRAIL_ACTIVATE_PCT:.0%}"
        f"吐回{EARLY_ZONE_GIVEBACK_PCT:.0%}"
        if early_zone_enabled()
        else "早期区=关"
    )
    half_trail = "减半后高点重算" if TRAIL_RESET_HIGH_ON_HALF else "减半后同线清"
    regime = (
        f"大盘切换熊回调{BEAR_PULLBACK_PCT:.0%}/失效{ENTRY_INVALIDATE_PCT:.0%}"
        if REGIME_ENTRY_ENABLED
        else "建仓=突破即买"
    )
    return (
        f"Top{LIVERMORE_TOP_N}/最多{MAX_HOLDINGS} N={BREAKOUT_WINDOW} "
        f"X={ADD_SPACING_PCT:.0%} 加仓现金{ADD_NOTIONAL_FRAC:.0%} "
        f"止损{STOP_LOSS_PCT:.0%} 移动{TRAIL_ACTIVATE_PCT:.0%}/{TRAIL_PULLBACK_PCT:.0%} "
        f"{half_trail} {early} {regime}"
    )


def recommend_early_zone(
    *,
    sharpe_off: float,
    sharpe_on: float,
    annual_off: float,
    annual_on: float,
    currently_on: bool | None = None,
) -> dict:
    """
    根据关/开早期区的回测夏普（辅以年化）给出建议。
    返回 dict: action=打开|关闭|保持, reason=说明, prefer_on=bool
    """
    if currently_on is None:
        currently_on = early_zone_enabled()

    def _finite(x: float) -> float:
        return x if x == x else float("-inf")

    s_off, s_on = _finite(sharpe_off), _finite(sharpe_on)
    a_off, a_on = _finite(annual_off), _finite(annual_on)

    # 夏普优先；夏普接近（差 <0.05）时看年化
    if abs(s_on - s_off) < 0.05:
        prefer_on = a_on > a_off
        metric = "年化"
    else:
        prefer_on = s_on > s_off
        metric = "夏普"

    if prefer_on == currently_on:
        action = "保持"
        tip = "打开" if currently_on else "关闭"
        reason = (
            f"当前早期区已{tip}；对照回测中"
            f"{'打开' if prefer_on else '关闭'}更优（按{metric}），无需改 livermore_rules.py"
        )
    elif prefer_on:
        action = "打开"
        reason = (
            f"建议打开早期区：开={annual_on:.1f}%/{sharpe_on:.2f} "
            f"vs 关={annual_off:.1f}%/{sharpe_off:.2f}（按{metric}）；"
            f"将 EARLY_ZONE_GIVEBACK_PCT 改为 {EARLY_ZONE_GIVEBACK_WHEN_ON:.2f}"
        )
    else:
        action = "关闭"
        reason = (
            f"建议关闭早期区：关={annual_off:.1f}%/{sharpe_off:.2f} "
            f"vs 开={annual_on:.1f}%/{sharpe_on:.2f}（按{metric}）；"
            f"将 EARLY_ZONE_GIVEBACK_PCT 改为 0.0"
        )

    return {
        "action": action,
        "prefer_on": prefer_on,
        "metric": metric,
        "reason": reason,
        "currently_on": currently_on,
        "annual_off": annual_off,
        "annual_on": annual_on,
        "sharpe_off": sharpe_off,
        "sharpe_on": sharpe_on,
    }


def format_early_zone_recommendation(rec: dict) -> str:
    cur = "开" if rec.get("currently_on") else "关"
    return (
        f"【早期区提示】当前官方={cur} → 建议「{rec['action']}」\n"
        f"  {rec['reason']}"
    )


# ============================================================================
# 实盘影子模式候选规则：eq20_add50 + 6%名义止损（仅给建议，不自动下单）
# 保留上方旧规则常量不变，供 legacy / 回测对比 / 影子双轨对照使用。
# ============================================================================
LIVE_RULE_MODE_SHADOW = "shadow"
LIVE_RULE_MODE_LEGACY = "legacy"
LIVE_RULE_MODE_EQ20_ADD50 = "eq20_add50"
VALID_LIVE_RULE_MODES = (
    LIVE_RULE_MODE_SHADOW,
    LIVE_RULE_MODE_LEGACY,
    LIVE_RULE_MODE_EQ20_ADD50,
)
DEFAULT_LIVE_RULE_MODE = LIVE_RULE_MODE_SHADOW

SHADOW_ENTRY_EQUITY_FRAC = 0.20
SHADOW_ADD_FIRST_FRAC = 0.50
SHADOW_NOTIONAL_MAX_MULT = 1.20
SHADOW_STOP_LOSS_PCT = 0.06
SHADOW_MAX_ACCEPTABLE_LOSS_PCT = 0.10
SHADOW_INTRADAY_STOP_SLIP_PCT = 0.003
SHADOW_COMMISSION_RATE = 0.0002
SHADOW_TRANSFER_FEE_RATE = 0.00001
SHADOW_MIN_COMMISSION = 5.0


def shadow_rules_summary() -> str:
    early = (
        f"早期区{EARLY_ZONE_ARM_PCT:.0%}~{TRAIL_ACTIVATE_PCT:.0%}"
        f"吐回{EARLY_ZONE_GIVEBACK_PCT:.0%}"
        if early_zone_enabled()
        else "早期区=关"
    )
    half_trail = "减半后高点重算" if TRAIL_RESET_HIGH_ON_HALF else "减半后同线清"
    regime = (
        f"大盘切换熊回调{BEAR_PULLBACK_PCT:.0%}/失效{ENTRY_INVALIDATE_PCT:.0%}"
        if REGIME_ENTRY_ENABLED
        else "建仓=突破即买"
    )
    return (
        f"eq20_add50(影子候选) Top{LIVERMORE_TOP_N}/最多{MAX_HOLDINGS} N={BREAKOUT_WINDOW} "
        f"首仓=权益{SHADOW_ENTRY_EQUITY_FRAC:.0%} 加仓=首仓实际{SHADOW_ADD_FIRST_FRAC:.0%} "
        f"整手上限{SHADOW_NOTIONAL_MAX_MULT:.1f}x X={ADD_SPACING_PCT:.0%} "
        f"名义止损{SHADOW_STOP_LOSS_PCT:.0%}(盘中条件单/非保证) "
        f"移动{TRAIL_ACTIVATE_PCT:.0%}/{TRAIL_PULLBACK_PCT:.0%} "
        f"{half_trail} {early} {regime}"
    )


def choose_shadow_lot_shares(
    price: float,
    target_notional: float,
    *,
    max_mult: float = SHADOW_NOTIONAL_MAX_MULT,
    lot: int = MIN_LOT,
) -> tuple[int, float, str]:
    """
    按整手选择不超过 target_notional * max_mult 且最接近 target_notional 的股数。
    一手超过上限则跳过并返回明确提示；距离完全相等时取较小手数。
    返回 (shares, notional, reason)。
    """
    if price <= 0 or target_notional <= 0 or max_mult <= 0 or lot <= 0:
        return 0, 0.0, "价格或目标金额无效，跳过"
    max_notional = float(target_notional) * float(max_mult)
    lot_cost = float(price) * int(lot)
    if lot_cost > max_notional + 1e-9:
        return (
            0,
            0.0,
            f"一手约¥{lot_cost:,.0f}超过上限¥{max_notional:,.0f}（目标×{max_mult:.1f}），跳过",
        )
    max_lots = max(1, int((max_notional + 1e-9) // lot_cost))
    k_floor = max(1, min(max_lots, int(float(target_notional) // lot_cost)))
    k_ceil = min(max_lots, k_floor + 1)

    d_floor = abs(k_floor * lot_cost - float(target_notional))
    d_ceil = abs(k_ceil * lot_cost - float(target_notional))
    if k_ceil != k_floor and d_ceil < d_floor - 1e-9:
        best_lots = k_ceil
    else:
        best_lots = k_floor
    shares = int(best_lots * int(lot))
    return shares, float(shares) * float(price), ""


def estimate_buy_cash_required(
    shares: int,
    price: float,
    *,
    commission_rate: float = SHADOW_COMMISSION_RATE,
    transfer_fee_rate: float = SHADOW_TRANSFER_FEE_RATE,
    min_commission: float = SHADOW_MIN_COMMISSION,
) -> float:
    """估算买入预计占用现金（含最低佣金与过户费）。"""
    if shares <= 0 or price <= 0:
        return 0.0
    notional = float(shares) * float(price)
    comm = max(float(min_commission), notional * float(commission_rate))
    transfer = notional * float(transfer_fee_rate)
    return notional + comm + transfer


def classify_existing_position_sizing(
    pos: dict,
    price: float,
    equity: float,
) -> tuple[str, str]:
    """
    评估现有持仓相对新规则（eq20_add50）的仓位状态。
    不会因超配自动建议卖出，仅作标签与说明。
    """
    shares = int(pos.get("shares", 0) or 0)
    stage = int(pos.get("stage", 1) or 1)
    if shares <= 0 or price <= 0 or equity <= 0:
        return "存量仓位待确认", "缺少价格或权益数据，暂无法评估"
    mv = float(shares) * float(price)
    base_target = float(equity) * SHADOW_ENTRY_EQUITY_FRAC
    if stage >= MAX_PYRAMID_STAGE:
        ref_target = base_target * (1.0 + SHADOW_ADD_FIRST_FRAC)
    else:
        ref_target = base_target
    lo = ref_target * 0.80
    hi = ref_target * SHADOW_NOTIONAL_MAX_MULT
    pct_eq = mv / float(equity) * 100.0
    ref_pct = ref_target / float(equity) * 100.0
    if mv > hi + 1e-6:
        return (
            "存量仓位超配",
            f"当前市值约¥{mv:,.0f}({pct_eq:.1f}%权益) > 新规则参考上限¥{hi:,.0f}（参考目标{ref_pct:.0f}%）；不因超配自动建议卖出",
        )
    if mv < lo - 1e-6:
        return (
            "存量仓位低于新规则",
            f"当前市值约¥{mv:,.0f}({pct_eq:.1f}%权益) < 新规则参考下限¥{lo:,.0f}（参考目标{ref_pct:.0f}%）；按管仓规则持有/加仓",
        )
    return (
        "存量仓位符合新规则",
        f"当前市值约¥{mv:,.0f}({pct_eq:.1f}%权益) 在参考区间[¥{lo:,.0f}, ¥{hi:,.0f}]内",
    )


def format_intraday_stop_advice(
    cost: float,
    *,
    stop_loss_pct: float = SHADOW_STOP_LOSS_PCT,
    slip_pct: float = SHADOW_INTRADAY_STOP_SLIP_PCT,
    last_buy_date: str = "",
    today_str: str = "",
) -> str:
    """生成盘中止损执行提示（仅建议，不自动下单）。"""
    if cost <= 0:
        return "缺少加权成本，需人工确认止损价（仅建议，不自动下单）"
    stop_px = float(cost) * (1.0 - float(stop_loss_pct))
    slip_lim = stop_px * (1.0 - float(slip_pct))
    t1_warn = "T+1：当日买入不可卖"
    if last_buy_date and today_str and str(last_buy_date)[:10] == str(today_str)[:10]:
        t1_warn = f"⚠T+1限制：{last_buy_date}当日买入仓位今日不可卖，最早次一交易日卖出"
    return (
        f"盘中止损触发价={stop_px:.2f}(加权成本×{1.0 - stop_loss_pct:.2f}，"
        f"名义止损{stop_loss_pct:.0%}非保证/最多接受亏{SHADOW_MAX_ACCEPTABLE_LOSS_PCT:.0%})；"
        f"建议方式=盘中条件单宽限价(参考≥{slip_lim:.2f})或市价卖出，允许滑点{slip_pct:.1%}；"
        f"{t1_warn}；一字跌停不可成交，开板后重新评估；仅建议不自动下单"
    )


def evaluate_shadow_held_action(
    pos: dict,
    price: float,
    bar_high: float | None,
    in_candidates: bool,
) -> tuple[str, str, dict]:
    """影子模式持仓评估：仅将名义止损改为 6%（其余退出规则与官方一致）。"""
    shares = int(pos.get("shares", 0) or 0)
    cost = float(pos.get("cost", 0) or 0)
    high = float(pos.get("high", 0) or 0)
    first_px = float(pos.get("first_entry_price") or pos.get("last_buy") or cost or 0)
    stage = int(pos.get("stage", 1) or 1)
    halved = bool(pos.get("halved", False))

    if shares <= 0 or cost <= 0 or price <= 0:
        return "跳过", "持仓字段不完整", {}

    peak = max(high, price, bar_high or 0.0)
    hint = {"high": peak}

    pnl = (price - cost) / cost
    if pnl <= -SHADOW_STOP_LOSS_PCT + 1e-12:
        return (
            "止损清仓",
            f"相对加权成本 {pnl * 100:+.1f}% ≤ -{SHADOW_STOP_LOSS_PCT * 100:.0f}%（名义止损，非保证）",
            {"shares": 0, "halved": False, "stage": 0},
        )

    peak_pnl = (peak - cost) / cost
    if (
        early_zone_enabled()
        and EARLY_ZONE_ARM_PCT <= peak_pnl < TRAIL_ACTIVATE_PCT
        and peak > cost
    ):
        given = (peak - price) / (peak - cost)
        if given >= EARLY_ZONE_GIVEBACK_PCT:
            return (
                "清仓",
                f"早期盈利区：峰值浮盈 {peak_pnl * 100:+.1f}%，吐回利润 {given * 100:.1f}%",
                {"shares": 0, "halved": False, "high": peak},
            )

    trail_armed = peak_pnl >= TRAIL_ACTIVATE_PCT or halved
    if trail_armed and peak > 0:
        pullback = (peak - price) / peak
        if pullback >= TRAIL_PULLBACK_PCT:
            if not halved:
                half = (shares // 2) // MIN_LOT * MIN_LOT
                if half <= 0:
                    return (
                        "清仓",
                        f"移动止盈回撤 {pullback * 100:.1f}% 且不足一手，直接清",
                        {"shares": 0, "halved": True},
                    )
                new_high = price if TRAIL_RESET_HIGH_ON_HALF else peak
                note = (
                    f"已激活移动止盈，从高点回撤 {pullback * 100:.1f}% "
                    f"≥ {TRAIL_PULLBACK_PCT * 100:.0f}%"
                )
                if TRAIL_RESET_HIGH_ON_HALF:
                    note += "；减半后高点重算"
                return (
                    "减半",
                    note,
                    {"shares": half, "halved": True, "high": new_high},
                )
            return (
                "清仓",
                f"已减半后仍回撤 {pullback * 100:.1f}%",
                {"shares": 0, "halved": True},
            )

    if (
        not halved
        and stage < MAX_PYRAMID_STAGE
        and first_px > 0
        and price >= first_px * (1.0 + ADD_SPACING_PCT)
    ):
        note_top = (
            f"仍在 Top{LIVERMORE_TOP_N}"
            if in_candidates
            else f"已掉出 Top{LIVERMORE_TOP_N}（仍可加仓）"
        )
        return (
            "加仓触发",
            f"相对首仓参考价 {first_px:.2f} 涨满 {ADD_SPACING_PCT * 100:.0f}% | {note_top}",
            {"stage": MAX_PYRAMID_STAGE, "last_buy": price, "high": peak},
        )

    note = f"成本盈亏 {pnl * 100:+.1f}% | 档位={stage} | 减半={halved}"
    if not in_candidates:
        note += " | 已掉出Top5(不强制卖)"
    return "持有", note, hint


def plan_shadow_entry(
    *,
    equity: float,
    remaining_cash: float,
    price: float,
    slots_left: int,
    lot: int = MIN_LOT,
    min_commission: float = SHADOW_MIN_COMMISSION,
    consume_cash: bool = True,
) -> dict:
    """
    影子模式新建仓规划：首仓目标 = 账户总权益 × 20%，整手上限 = 目标 × 1.2。
    consume_cash=True 且可执行时扣减 remaining_cash。
    """
    target_notional = max(0.0, float(equity) * SHADOW_ENTRY_EQUITY_FRAC)
    max_notional = target_notional * SHADOW_NOTIONAL_MAX_MULT
    stop_price = float(price) * (1.0 - SHADOW_STOP_LOSS_PCT) if price > 0 else 0.0
    add_trigger_price = float(price) * (1.0 + ADD_SPACING_PCT) if price > 0 else 0.0

    if slots_left <= 0:
        return {
            "status": "无空槽跳过",
            "skipped": True,
            "skip_reason": f"已满仓（最多{MAX_HOLDINGS}只），无空余名额",
            "target_notional": target_notional,
            "max_notional": max_notional,
            "shares": 0,
            "est_notional": 0.0,
            "est_cash": 0.0,
            "new_remaining_cash": float(remaining_cash),
            "stop_price": stop_price,
            "add_trigger_price": add_trigger_price,
            "est_add_target": target_notional * SHADOW_ADD_FIRST_FRAC,
        }

    shares, est_notional, lot_reason = choose_shadow_lot_shares(
        price, target_notional, max_mult=SHADOW_NOTIONAL_MAX_MULT, lot=lot
    )
    if shares < lot:
        return {
            "status": "一手超上限跳过",
            "skipped": True,
            "skip_reason": lot_reason,
            "target_notional": target_notional,
            "max_notional": max_notional,
            "shares": 0,
            "est_notional": 0.0,
            "est_cash": 0.0,
            "new_remaining_cash": float(remaining_cash),
            "stop_price": stop_price,
            "add_trigger_price": add_trigger_price,
            "est_add_target": target_notional * SHADOW_ADD_FIRST_FRAC,
        }

    est_cash = estimate_buy_cash_required(shares, price, min_commission=min_commission)
    est_add_target = est_notional * SHADOW_ADD_FIRST_FRAC
    if float(remaining_cash) + 1e-9 < est_cash:
        return {
            "status": "现金不足跳过",
            "skipped": True,
            "skip_reason": f"预计占用¥{est_cash:,.0f} > 剩余可用现金¥{remaining_cash:,.0f}",
            "target_notional": target_notional,
            "max_notional": max_notional,
            "shares": 0,
            "est_notional": est_notional,
            "est_cash": est_cash,
            "new_remaining_cash": float(remaining_cash),
            "stop_price": stop_price,
            "add_trigger_price": add_trigger_price,
            "est_add_target": est_add_target,
        }

    new_cash = float(remaining_cash) - est_cash if consume_cash else float(remaining_cash)
    return {
        "status": "可执行" if consume_cash else "参考",
        "skipped": False,
        "skip_reason": "",
        "target_notional": target_notional,
        "max_notional": max_notional,
        "shares": shares,
        "est_notional": est_notional,
        "est_cash": est_cash,
        "new_remaining_cash": max(0.0, new_cash),
        "stop_price": stop_price,
        "add_trigger_price": add_trigger_price,
        "est_add_target": est_add_target,
    }


def plan_shadow_add(
    *,
    pos: dict,
    equity: float,
    remaining_cash: float,
    price: float,
    lot: int = MIN_LOT,
    min_commission: float = SHADOW_MIN_COMMISSION,
    consume_cash: bool = True,
) -> dict:
    """
    影子模式加仓规划：
    - 相对首仓成交价涨 10% 后只加仓一次（stage=1 且未减半）。
    - 加仓目标 = 首仓实际成交金额 first_notional × 50%（整手上限 1.2×）。
    - 若缺少 first_notional：绝不猜测，返回「缺首仓金额，需人工确认」并附保守估算参考口径。
    - 现金不足跳过且 stage 保持 1，后续仍满足触发且现金足够时可重试。
    """
    shares_held = int(pos.get("shares", 0) or 0)
    cost = float(pos.get("cost", 0) or 0)
    stage = int(pos.get("stage", 1) or 1)
    halved = bool(pos.get("halved", False))
    first_px = float(pos.get("first_entry_price") or pos.get("last_buy") or cost or 0)
    add_trigger_price = first_px * (1.0 + ADD_SPACING_PCT) if first_px > 0 else 0.0
    raw_first_notional = pos.get("first_notional")
    first_notional = float(raw_first_notional) if raw_first_notional is not None else 0.0

    if halved or stage >= MAX_PYRAMID_STAGE:
        return {
            "eligible": False,
            "triggered": False,
            "missing_first_notional": False,
            "status": "已加满或已减半，不可再加",
            "skipped": True,
            "skip_reason": f"stage={stage}, halved={halved}",
            "add_trigger_price": add_trigger_price,
            "target_notional": 0.0,
            "max_notional": 0.0,
            "shares": 0,
            "est_notional": 0.0,
            "est_cash": 0.0,
            "new_remaining_cash": float(remaining_cash),
            "next_stage": stage,
            "projected_cost": cost,
            "projected_stop_price": cost * (1.0 - SHADOW_STOP_LOSS_PCT) if cost > 0 else 0.0,
            "conservative_estimates": {},
        }

    triggered = first_px > 0 and price >= add_trigger_price - 1e-9

    if first_notional <= 0:
        eq_base = float(equity) * SHADOW_ENTRY_EQUITY_FRAC
        est_eq10 = eq_base * SHADOW_ADD_FIRST_FRAC
        cost_mv = float(shares_held) * cost
        est_cost_cap = min(cost_mv, eq_base) * SHADOW_ADD_FIRST_FRAC if cost_mv > 0 else 0.0
        return {
            "eligible": True,
            "triggered": triggered,
            "missing_first_notional": True,
            "status": "缺首仓金额，需人工确认",
            "skipped": True,
            "skip_reason": "历史持仓缺少 first_notional，不自动猜测加仓金额",
            "add_trigger_price": add_trigger_price,
            "target_notional": 0.0,
            "max_notional": 0.0,
            "shares": 0,
            "est_notional": 0.0,
            "est_cash": 0.0,
            "new_remaining_cash": float(remaining_cash),
            "next_stage": stage,
            "projected_cost": cost,
            "projected_stop_price": cost * (1.0 - SHADOW_STOP_LOSS_PCT) if cost > 0 else 0.0,
            "conservative_estimates": {
                "equity_10pct": round(est_eq10, 2),
                "cost_cap_50pct": round(est_cost_cap, 2),
            },
        }

    target_notional = first_notional * SHADOW_ADD_FIRST_FRAC
    max_notional = target_notional * SHADOW_NOTIONAL_MAX_MULT
    shares, est_notional, lot_reason = choose_shadow_lot_shares(
        price, target_notional, max_mult=SHADOW_NOTIONAL_MAX_MULT, lot=lot
    )
    if shares < lot:
        return {
            "eligible": True,
            "triggered": triggered,
            "missing_first_notional": False,
            "status": "一手超上限跳过",
            "skipped": True,
            "skip_reason": lot_reason,
            "add_trigger_price": add_trigger_price,
            "target_notional": target_notional,
            "max_notional": max_notional,
            "shares": 0,
            "est_notional": 0.0,
            "est_cash": 0.0,
            "new_remaining_cash": float(remaining_cash),
            "next_stage": 1,
            "projected_cost": cost,
            "projected_stop_price": cost * (1.0 - SHADOW_STOP_LOSS_PCT) if cost > 0 else 0.0,
            "conservative_estimates": {},
        }

    est_cash = estimate_buy_cash_required(shares, price, min_commission=min_commission)
    if not triggered:
        return {
            "eligible": True,
            "triggered": False,
            "missing_first_notional": False,
            "status": "未触发加仓",
            "skipped": False,
            "skip_reason": "",
            "add_trigger_price": add_trigger_price,
            "target_notional": target_notional,
            "max_notional": max_notional,
            "shares": shares,
            "est_notional": est_notional,
            "est_cash": est_cash,
            "new_remaining_cash": float(remaining_cash),
            "next_stage": 1,
            "projected_cost": cost,
            "projected_stop_price": cost * (1.0 - SHADOW_STOP_LOSS_PCT) if cost > 0 else 0.0,
            "conservative_estimates": {},
        }

    if float(remaining_cash) + 1e-9 < est_cash:
        return {
            "eligible": True,
            "triggered": True,
            "missing_first_notional": False,
            "status": "现金不足跳过加仓（stage保持1，后续可重试）",
            "skipped": True,
            "skip_reason": f"预计加仓占用¥{est_cash:,.0f} > 剩余可用现金¥{remaining_cash:,.0f}",
            "add_trigger_price": add_trigger_price,
            "target_notional": target_notional,
            "max_notional": max_notional,
            "shares": 0,
            "est_notional": est_notional,
            "est_cash": est_cash,
            "new_remaining_cash": float(remaining_cash),
            "next_stage": 1,
            "projected_cost": cost,
            "projected_stop_price": cost * (1.0 - SHADOW_STOP_LOSS_PCT) if cost > 0 else 0.0,
            "conservative_estimates": {},
        }

    new_shares = shares_held + shares
    proj_cost = ((shares_held * cost) + est_notional) / new_shares if new_shares > 0 else cost
    new_cash = float(remaining_cash) - est_cash if consume_cash else float(remaining_cash)
    return {
        "eligible": True,
        "triggered": True,
        "missing_first_notional": False,
        "status": "可加仓",
        "skipped": False,
        "skip_reason": "",
        "add_trigger_price": add_trigger_price,
        "target_notional": target_notional,
        "max_notional": max_notional,
        "shares": shares,
        "est_notional": est_notional,
        "est_cash": est_cash,
        "new_remaining_cash": max(0.0, new_cash),
        "next_stage": MAX_PYRAMID_STAGE,
        "projected_cost": proj_cost,
        "projected_stop_price": proj_cost * (1.0 - SHADOW_STOP_LOSS_PCT),
        "conservative_estimates": {},
    }
