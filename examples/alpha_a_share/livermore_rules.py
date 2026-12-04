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
