"""
回测专用仓位计算与归因模块（不影响实盘买入建议）。

支持模式：
- fixed10k（回测默认）：首仓目标约¥10,000（整手上限1.2倍即¥12,000），加仓目标=first_notional（上限¥12,000）。
- fixed15k：首仓目标约¥15,000（整手上限¥18,000），加仓目标=first_notional（上限¥18,000）。
- equity20 / equity15：首仓目标=权益×20% / 15%（整手上限1.2倍），加仓目标=first_notional（上限1.2倍）。
- eq15_add0 / eq15_add50 / eq15_add60 / eq15_add100：首仓=权益×15%，加仓=首仓实际金额×0/0.5/0.6/1.0。
- eq20_add0 / eq20_add50 / eq20_add60 / eq20_add100：首仓=权益×20%，加仓=首仓实际金额×0/0.5/0.6/1.0。
- legacy_min0：旧算法取消¥10,000最低买入额限制；首仓=现金×0.99÷剩余名额，加仓=现金×0.99×ADD_NOTIONAL_FRAC。
- legacy：旧算法保留¥10,000最低买入额限制。

所有模式：不预留加仓现金；现金不足则跳过（后续仍满足触发可重试）；同一交易日计划买入按含费用最大占用扣减可用现金。
"""

from __future__ import annotations

import statistics

from vnpy.trader.constant import Direction
from vnpy.trader.utility import round_to

SIZING_FIXED10K = "fixed10k"
SIZING_FIXED15K = "fixed15k"
SIZING_EQUITY20 = "equity20"
SIZING_EQUITY15 = "equity15"
SIZING_EQ15_ADD0 = "eq15_add0"
SIZING_EQ15_ADD50 = "eq15_add50"
SIZING_EQ15_ADD60 = "eq15_add60"
SIZING_EQ15_ADD100 = "eq15_add100"
SIZING_EQ18_ADD50 = "eq18_add50"
SIZING_EQ22_ADD50 = "eq22_add50"
SIZING_EQ20_ADD0 = "eq20_add0"
SIZING_EQ20_ADD40 = "eq20_add40"
SIZING_EQ20_ADD50 = "eq20_add50"
SIZING_EQ20_ADD60 = "eq20_add60"
SIZING_EQ20_ADD100 = "eq20_add100"
SIZING_LEGACY_MIN0 = "legacy_min0"
SIZING_LEGACY = "legacy"

EQUITY_ADD_MODES: dict[str, tuple[float, float]] = {
    SIZING_EQUITY15: (0.15, 1.00),
    SIZING_EQUITY20: (0.20, 1.00),
    SIZING_EQ15_ADD0: (0.15, 0.00),
    SIZING_EQ15_ADD50: (0.15, 0.50),
    SIZING_EQ15_ADD60: (0.15, 0.60),
    SIZING_EQ15_ADD100: (0.15, 1.00),
    SIZING_EQ18_ADD50: (0.18, 0.50),
    SIZING_EQ22_ADD50: (0.22, 0.50),
    SIZING_EQ20_ADD0: (0.20, 0.00),
    SIZING_EQ20_ADD40: (0.20, 0.40),
    SIZING_EQ20_ADD50: (0.20, 0.50),
    SIZING_EQ20_ADD60: (0.20, 0.60),
    SIZING_EQ20_ADD100: (0.20, 1.00),
}

GROUP_A_EQ_MODES = (
    SIZING_EQ15_ADD0,
    SIZING_EQ15_ADD50,
    SIZING_EQ15_ADD60,
    SIZING_EQ15_ADD100,
    SIZING_EQ20_ADD0,
    SIZING_EQ20_ADD50,
    SIZING_EQ20_ADD60,
    SIZING_EQ20_ADD100,
)

ROUND4_NEIGHBOR_MODES = (
    SIZING_LEGACY_MIN0,
    SIZING_EQ20_ADD50,
    SIZING_EQ18_ADD50,
    SIZING_EQ22_ADD50,
    SIZING_EQ20_ADD40,
    SIZING_EQ20_ADD60,
)

VALID_SIZING_MODES = (
    SIZING_FIXED10K,
    SIZING_FIXED15K,
    SIZING_EQUITY20,
    SIZING_EQUITY15,
    *GROUP_A_EQ_MODES,
    SIZING_EQ18_ADD50,
    SIZING_EQ22_ADD50,
    SIZING_EQ20_ADD40,
    SIZING_LEGACY_MIN0,
    SIZING_LEGACY,
)
DEFAULT_SIZING_MODE = SIZING_FIXED10K

FIXED10K_TARGET_NOTIONAL = 10_000.0
FIXED10K_MAX_NOTIONAL = 12_000.0
FIXED15K_TARGET_NOTIONAL = 15_000.0
FIXED15K_MAX_NOTIONAL = 18_000.0
EQUITY20_FRAC = 0.20
EQUITY15_FRAC = 0.15
TARGET_MAX_MULT = 1.2


def is_add_enabled(
    sizing_mode: str,
    *,
    fixed_target_notional: float = FIXED10K_TARGET_NOTIONAL,
    legacy_add_frac: float = 0.25,
) -> bool:
    """判断当前仓位模式是否允许加仓。"""
    if sizing_mode in EQUITY_ADD_MODES:
        return EQUITY_ADD_MODES[sizing_mode][1] > 0
    if sizing_mode in (SIZING_LEGACY, SIZING_LEGACY_MIN0):
        return float(legacy_add_frac) > 0
    return float(fixed_target_notional) > 0


def choose_fixed_notional_shares(
    price: float,
    target_notional: float = FIXED10K_TARGET_NOTIONAL,
    max_notional: float = FIXED10K_MAX_NOTIONAL,
    lot: int = 100,
) -> int:
    """
    按整手选择不超过 max_notional 且最接近 target_notional 的股数。
    一手金额超过 max_notional 则返回 0（跳过）；距离完全相等时选较小手数。
    """
    if price <= 0 or target_notional <= 0 or max_notional <= 0 or lot <= 0:
        return 0
    lot_cost = float(price) * int(lot)
    if lot_cost > float(max_notional) + 1e-9:
        return 0
    max_lots = max(1, int((float(max_notional) + 1e-9) // lot_cost))
    k_floor = max(1, min(max_lots, int(float(target_notional) // lot_cost)))
    k_ceil = min(max_lots, k_floor + 1)

    d_floor = abs(k_floor * lot_cost - float(target_notional))
    d_ceil = abs(k_ceil * lot_cost - float(target_notional))
    if k_ceil != k_floor and d_ceil < d_floor - 1e-9:
        best_lots = k_ceil
    else:
        best_lots = k_floor
    return int(best_lots * int(lot))


def calc_buy_cash_needed(
    shares: int,
    close_price: float,
    price_add_pct: float,
    buy_rate: float,
    pricetick: float = 0.01,
    min_commission: float = 0.0,
) -> float:
    """
    计算限价买单最大可能占用现金（按 execute_trading + send_order 规则取委托价并计入买入手续费）。
    BacktestingEngine.cross_order 买单成交价 min(order.price, open_price) <= order.price，
    按该值校验与扣减可确保成交后现金不为负。
    """
    if shares <= 0 or close_price <= 0:
        return 0.0
    tick = pricetick if pricetick and pricetick > 0 else 0.01
    order_price = round_to(float(close_price) * (1.0 + float(price_add_pct)), tick)
    notional = float(shares) * float(order_price)
    fee = notional * float(buy_rate)
    if min_commission and float(min_commission) > 0:
        fee += float(min_commission)
    return notional + fee


def plan_entry_buy(
    *,
    sizing_mode: str,
    price: float,
    remaining_cash: float,
    open_budget_legacy: float,
    price_add_pct: float,
    buy_rate: float,
    pricetick: float = 0.01,
    min_lot: int = 100,
    target_notional: float = FIXED10K_TARGET_NOTIONAL,
    max_notional: float = FIXED10K_MAX_NOTIONAL,
    legacy_min_notional: float = 10_000.0,
    scale: float = 1.0,
    equity: float = 0.0,
    min_commission: float = 0.0,
) -> tuple[int, float, str]:
    """
    规划首仓买入。返回 (shares, cash_used, skip_reason)。
    skip_reason ∈ {"", "max_notional", "insufficient_cash"}。
    """
    if price <= 0 or min_lot <= 0 or scale <= 0:
        return 0, 0.0, "insufficient_cash"

    if sizing_mode in (SIZING_FIXED10K, SIZING_FIXED15K) or sizing_mode in EQUITY_ADD_MODES:
        if sizing_mode == SIZING_FIXED10K:
            target = float(target_notional) * float(scale)
            max_n = float(max_notional) * float(scale)
        elif sizing_mode == SIZING_FIXED15K:
            target = FIXED15K_TARGET_NOTIONAL * float(scale)
            max_n = FIXED15K_MAX_NOTIONAL * float(scale)
        else:
            eq_frac, _ = EQUITY_ADD_MODES[sizing_mode]
            target = float(equity) * eq_frac * float(scale)
            max_n = target * TARGET_MAX_MULT

        if target <= 0 or max_n <= 0:
            return 0, 0.0, "insufficient_cash"
        sh = choose_fixed_notional_shares(
            price,
            target_notional=target,
            max_notional=max_n,
            lot=min_lot,
        )
        if sh < min_lot:
            return 0, 0.0, "max_notional"
        need = calc_buy_cash_needed(sh, price, price_add_pct, buy_rate, pricetick, min_commission=min_commission)
        if float(remaining_cash) + 1e-9 < need:
            return 0, 0.0, "insufficient_cash"
        return sh, need, ""

    if sizing_mode in (SIZING_LEGACY, SIZING_LEGACY_MIN0):
        budget = float(open_budget_legacy) * float(scale)
        if sizing_mode == SIZING_LEGACY:
            if budget < float(legacy_min_notional):
                return 0, 0.0, "insufficient_cash"
        elif budget <= 0:
            return 0, 0.0, "insufficient_cash"
        raw_shares = int(budget / float(price))
        sh = (raw_shares // int(min_lot)) * int(min_lot) if raw_shares >= int(min_lot) else 0
        if sh < min_lot:
            return 0, 0.0, "insufficient_cash"
        need = calc_buy_cash_needed(sh, price, price_add_pct, buy_rate, pricetick, min_commission=min_commission)
        if float(remaining_cash) + 1e-9 < need:
            return 0, 0.0, "insufficient_cash"
        return sh, need, ""

    raise ValueError(f"不支持的 sizing_mode: {sizing_mode!r}")


def plan_add_buy(
    *,
    sizing_mode: str,
    price: float,
    remaining_cash: float,
    first_notional: float,
    add_budget_legacy: float,
    price_add_pct: float,
    buy_rate: float,
    pricetick: float = 0.01,
    min_lot: int = 100,
    default_target_notional: float = FIXED10K_TARGET_NOTIONAL,
    max_notional: float = FIXED10K_MAX_NOTIONAL,
    legacy_min_notional: float = 10_000.0,
    equity: float = 0.0,
    min_commission: float = 0.0,
) -> tuple[int, float, str]:
    """
    规划加仓买入。返回 (shares, cash_used, skip_reason)。
    skip_reason ∈ {"", "max_notional", "insufficient_cash"}。
    """
    if price <= 0 or min_lot <= 0:
        return 0, 0.0, "insufficient_cash"

    if sizing_mode in (SIZING_FIXED10K, SIZING_FIXED15K) or sizing_mode in EQUITY_ADD_MODES:
        if sizing_mode == SIZING_FIXED10K:
            target = float(first_notional) if float(first_notional) > 0 else float(default_target_notional)
            max_n = float(max_notional)
        elif sizing_mode == SIZING_FIXED15K:
            target = float(first_notional) if float(first_notional) > 0 else FIXED15K_TARGET_NOTIONAL
            max_n = FIXED15K_MAX_NOTIONAL
        else:
            eq_frac, add_mult = EQUITY_ADD_MODES[sizing_mode]
            if add_mult <= 0:
                return 0, 0.0, ""
            base = float(first_notional) if float(first_notional) > 0 else float(equity) * eq_frac
            target = base * add_mult
            max_n = target * TARGET_MAX_MULT

        if target <= 0 or max_n <= 0:
            return 0, 0.0, "insufficient_cash"
        sh = choose_fixed_notional_shares(
            price,
            target_notional=target,
            max_notional=max_n,
            lot=min_lot,
        )
        if sh < min_lot:
            return 0, 0.0, "max_notional"
        need = calc_buy_cash_needed(sh, price, price_add_pct, buy_rate, pricetick, min_commission=min_commission)
        if float(remaining_cash) + 1e-9 < need:
            return 0, 0.0, "insufficient_cash"
        return sh, need, ""

    if sizing_mode in (SIZING_LEGACY, SIZING_LEGACY_MIN0):
        budget = float(add_budget_legacy)
        if sizing_mode == SIZING_LEGACY:
            if budget < float(legacy_min_notional):
                return 0, 0.0, "insufficient_cash"
        elif budget <= 0:
            return 0, 0.0, "insufficient_cash"
        raw_shares = int(budget / float(price))
        sh = (raw_shares // int(min_lot)) * int(min_lot) if raw_shares >= int(min_lot) else 0
        if sh < min_lot:
            return 0, 0.0, "insufficient_cash"
        need = calc_buy_cash_needed(sh, price, price_add_pct, buy_rate, pricetick, min_commission=min_commission)
        if float(remaining_cash) + 1e-9 < need:
            return 0, 0.0, "insufficient_cash"
        return sh, need, ""

    raise ValueError(f"不支持的 sizing_mode: {sizing_mode!r}")


def summarize_exposure(strategy) -> dict:
    """汇总策略逐日仓位/现金占比与最低现金。"""
    pos_ratios = list(getattr(strategy, "daily_pos_ratios", []) or [])
    cash_ratios = list(getattr(strategy, "daily_cash_ratios", []) or [])
    holding_counts = list(getattr(strategy, "daily_holding_counts", []) or [])
    min_cash = getattr(strategy, "min_cash", float("inf"))
    if min_cash == float("inf"):
        min_cash = None
    return {
        "avg_position_ratio_pct": (sum(pos_ratios) / len(pos_ratios) * 100.0) if pos_ratios else 0.0,
        "avg_cash_ratio_pct": (sum(cash_ratios) / len(cash_ratios) * 100.0) if cash_ratios else 100.0,
        "avg_holdings": (sum(holding_counts) / len(holding_counts)) if holding_counts else 0.0,
        "min_cash": float(min_cash) if min_cash is not None else None,
    }


def _classify_exit_type(reason: str, had_half: bool) -> str:
    r = str(reason or "")
    if "止损" in r:
        return "止损"
    if "减半后再清仓" in r or (had_half and "移动止盈" in r):
        return "减半后清仓"
    if "移动止盈" in r or "早期区" in r or "盈利锁利" in r:
        return "移动止盈清仓"
    return "其他"


def _fmt_date(dt) -> str | None:
    if dt is None:
        return None
    if hasattr(dt, "strftime"):
        return dt.strftime("%Y-%m-%d")
    return str(dt)[:10]


def _calc_trade_fee(
    direction: Direction,
    notional: float,
    sym: str,
    long_rates: dict,
    short_rates: dict,
    *,
    min_commission: float = 0.0,
    commission_rate: float = 0.0002,
    stamp_tax_rate: float = 0.0005,
    transfer_fee_rate: float = 0.00001,
) -> float:
    if min_commission and float(min_commission) > 0:
        comm = max(float(min_commission), notional * float(commission_rate))
        transfer = notional * float(transfer_fee_rate)
        if direction == Direction.LONG:
            return comm + transfer
        return comm + transfer + notional * float(stamp_tax_rate)
    if direction == Direction.LONG:
        return notional * float(long_rates.get(sym, 0.0))
    return notional * float(short_rates.get(sym, 0.0))


def extract_round_trips(
    engine,
    strategy=None,
    *,
    min_commission: float = 0.0,
    commission_rate: float = 0.0002,
    stamp_tax_rate: float = 0.0005,
    transfer_fee_rate: float = 0.00001,
) -> tuple[list[dict], list[float], list[float], int]:
    """
    从 BacktestingEngine 的全部成交重建完整持仓周期（建仓→可选加仓→完全平仓），并关联退出触发/跳空/跌停信息。
    返回 (closed_trips, first_notionals, add_notionals, open_positions_at_end)。
    """
    trades = list(engine.get_all_trades()) if hasattr(engine, "get_all_trades") else []
    long_rates = getattr(engine, "long_rates", None) or {}
    short_rates = getattr(engine, "short_rates", None) or {}
    sizes = getattr(engine, "sizes", None) or {}
    priceticks = getattr(engine, "priceticks", None) or {}
    history_data = getattr(engine, "history_data", None) or {}
    raw_dts = getattr(engine, "dts", None) or set()
    sorted_dts = sorted(raw_dts)
    dt_to_idx = {dt: i for i, dt in enumerate(sorted_dts)}
    date_to_idx = {_fmt_date(dt): i for i, dt in enumerate(sorted_dts)}

    if strategy is None:
        strategy = getattr(engine, "strategy", None)
    reason_map = getattr(strategy, "trade_reason_by_id", None) or {}
    trig_map = getattr(strategy, "exit_trigger_by_tradeid", None) or {}

    def _sort_key(t):
        tid = str(getattr(t, "tradeid", "") or "")
        tid_num = int(tid) if tid.isdigit() else 0
        return (getattr(t, "datetime", None) or 0, tid_num)

    trades.sort(key=_sort_key)

    open_lots: dict[str, dict] = {}
    closed_trips: list[dict] = []
    first_notionals: list[float] = []
    add_notionals: list[float] = []

    for t in trades:
        sym = t.vt_symbol
        size = float(sizes.get(sym, 1.0))
        notional = float(t.price) * float(t.volume) * size
        if t.direction == Direction.LONG:
            fee = _calc_trade_fee(
                Direction.LONG,
                notional,
                sym,
                long_rates,
                short_rates,
                min_commission=min_commission,
                commission_rate=commission_rate,
                stamp_tax_rate=stamp_tax_rate,
                transfer_fee_rate=transfer_fee_rate,
            )
            lot = open_lots.get(sym)
            if lot is None or lot["pos"] <= 1e-9:
                first_notionals.append(notional)
                open_lots[sym] = {
                    "pos": float(t.volume),
                    "entry_date": _fmt_date(t.datetime),
                    "add_date": None,
                    "first_notional": notional,
                    "add_notional": 0.0,
                    "buy_notional": notional,
                    "buy_shares": float(t.volume),
                    "buy_fee": fee,
                    "sell_notional": 0.0,
                    "sell_shares": 0.0,
                    "sell_fee": 0.0,
                    "sell_count": 0,
                }
            else:
                add_notionals.append(notional)
                lot["pos"] += float(t.volume)
                lot["add_date"] = _fmt_date(t.datetime)
                lot["add_notional"] += notional
                lot["buy_notional"] += notional
                lot["buy_shares"] += float(t.volume)
                lot["buy_fee"] += fee
        elif t.direction == Direction.SHORT:
            lot = open_lots.get(sym)
            if lot is None:
                continue
            fee = _calc_trade_fee(
                Direction.SHORT,
                notional,
                sym,
                long_rates,
                short_rates,
                min_commission=min_commission,
                commission_rate=commission_rate,
                stamp_tax_rate=stamp_tax_rate,
                transfer_fee_rate=transfer_fee_rate,
            )
            lot["pos"] -= float(t.volume)
            lot["sell_notional"] += notional
            lot["sell_shares"] += float(t.volume)
            lot["sell_fee"] += fee
            lot["sell_count"] += 1
            if lot["pos"] <= 1e-9:
                buy_n = lot["buy_notional"]
                sell_n = lot["sell_notional"]
                buy_sh = lot["buy_shares"]
                sell_sh = lot["sell_shares"]
                weighted_cost = (buy_n / buy_sh) if buy_sh > 0 else 0.0
                avg_exit_price = (sell_n / sell_sh) if sell_sh > 0 else 0.0
                final_exit_price = float(t.price)
                gross_ret = ((sell_n - buy_n) / buy_n * 100.0) if buy_n > 0 else 0.0
                net_pnl = sell_n - lot["sell_fee"] - buy_n - lot["buy_fee"]
                net_ret = (net_pnl / buy_n * 100.0) if buy_n > 0 else 0.0
                had_add = lot["add_notional"] > 0
                had_half = lot["sell_count"] > 1

                tid = str(getattr(t, "tradeid", "") or "")
                vtid = str(getattr(t, "vt_tradeid", "") or "")
                trig = trig_map.get(tid) or trig_map.get(vtid) or {}
                reason = trig.get("exit_reason") or reason_map.get(tid) or reason_map.get(vtid) or ""
                exit_type = _classify_exit_type(reason, had_half)

                trigger_date = trig.get("first_trigger_date")
                trigger_close = trig.get("trigger_close")
                exit_date = _fmt_date(t.datetime)

                trigger_close_vs_cost_pct = None
                trigger_to_fill_gap_pct = None
                fill_price_vs_cost_pct = None
                delay_trading_days = 0
                hit_limit_down = False
                unfillable_bar = False

                if weighted_cost > 0:
                    fill_price_vs_cost_pct = (final_exit_price - weighted_cost) / weighted_cost * 100.0
                if trigger_close is not None and trigger_close > 0:
                    if weighted_cost > 0:
                        trigger_close_vs_cost_pct = (float(trigger_close) - weighted_cost) / weighted_cost * 100.0
                    trigger_to_fill_gap_pct = (final_exit_price - float(trigger_close)) / float(trigger_close) * 100.0

                if trigger_date and sorted_dts:
                    t_idx = date_to_idx.get(trigger_date)
                    e_idx = dt_to_idx.get(t.datetime, date_to_idx.get(exit_date))
                    if t_idx is not None and e_idx is not None:
                        delay_trading_days = max(0, e_idx - t_idx - 1)
                        if delay_trading_days > 0:
                            unfillable_bar = True
                            tick = float(priceticks.get(sym, 0.01))
                            for k in range(t_idx + 1, e_idx):
                                dt_k = sorted_dts[k]
                                bar_k = history_data.get((dt_k, sym))
                                if bar_k is None:
                                    continue
                                prev_bar = None
                                if k > 0:
                                    prev_bar = history_data.get((sorted_dts[k - 1], sym))
                                if prev_bar is not None and prev_bar.close_price > 0:
                                    limit_down = round_to(prev_bar.close_price * 0.9, tick)
                                    if bar_k.high_price <= limit_down + 1e-9:
                                        hit_limit_down = True
                                        break

                if net_ret < -10.0:
                    if exit_type != "止损":
                        primary_cause = "减半/移动止盈口径"
                    elif hit_limit_down or delay_trading_days > 0:
                        primary_cause = "跌停/不可成交延迟"
                    elif trigger_close_vs_cost_pct is not None and trigger_close_vs_cost_pct <= -10.0:
                        primary_cause = "触发日收盘已跌破-10%"
                    elif trigger_close_vs_cost_pct is not None and trigger_close_vs_cost_pct > -10.0:
                        primary_cause = "触发日-7%~-10%+次日跳空"
                    else:
                        primary_cause = "其他"
                else:
                    primary_cause = ""

                closed_trips.append(
                    {
                        "vt_symbol": sym,
                        "entry_date": lot["entry_date"],
                        "add_date": lot["add_date"],
                        "exit_date": exit_date,
                        "had_add": had_add,
                        "had_half": had_half,
                        "first_notional": lot["first_notional"],
                        "add_notional": lot["add_notional"],
                        "buy_notional": buy_n,
                        "sell_notional": sell_n,
                        "weighted_cost": weighted_cost,
                        "avg_exit_price": avg_exit_price,
                        "final_exit_price": final_exit_price,
                        "gross_ret_pct": gross_ret,
                        "net_ret_pct": net_ret,
                        "exit_type": exit_type,
                        "exit_reason": reason,
                        "trigger_date": trigger_date,
                        "trigger_close": float(trigger_close) if trigger_close is not None else None,
                        "trigger_close_vs_cost_pct": trigger_close_vs_cost_pct,
                        "fill_price_vs_cost_pct": fill_price_vs_cost_pct,
                        "trigger_to_fill_gap_pct": trigger_to_fill_gap_pct,
                        "delay_trading_days": delay_trading_days,
                        "hit_limit_down": hit_limit_down,
                        "unfillable_bar": unfillable_bar,
                        "primary_cause": primary_cause,
                        "excess_loss_over_10_pct": max(0.0, abs(net_ret) - 10.0) if net_ret < -10.0 else 0.0,
                    }
                )
                open_lots.pop(sym, None)

    return closed_trips, first_notionals, add_notionals, len(open_lots)


def summarize_round_trips(
    engine,
    strategy=None,
    *,
    min_commission: float = 0.0,
    commission_rate: float = 0.0002,
    stamp_tax_rate: float = 0.0005,
    transfer_fee_rate: float = 0.00001,
) -> dict:
    """
    汇总已平仓完整持仓周期的收益分布、尾部亏损占比及投入金额统计。
    """
    closed_trips, first_notionals, add_notionals, n_open = extract_round_trips(
        engine,
        strategy,
        min_commission=min_commission,
        commission_rate=commission_rate,
        stamp_tax_rate=stamp_tax_rate,
        transfer_fee_rate=transfer_fee_rate,
    )
    n_closed = len(closed_trips)
    net_rets = [r["net_ret_pct"] for r in closed_trips]
    wins = [x for x in net_rets if x > 0]
    losses = [x for x in net_rets if x < 0]

    loss_gt_7_net = sum(1 for x in net_rets if x < -7.0)
    loss_gt_10_net = sum(1 for x in net_rets if x < -10.0)
    loss_gt_15_net = sum(1 for x in net_rets if x < -15.0)
    loss_gt_10_gross = sum(1 for r in closed_trips if r["gross_ret_pct"] < -10.0)

    avg_win = (sum(wins) / len(wins)) if wins else 0.0
    avg_loss = (sum(losses) / len(losses)) if losses else 0.0  # negative
    profit_loss_ratio = (avg_win / abs(avg_loss)) if avg_loss < 0 else 0.0

    avg_first = (sum(first_notionals) / len(first_notionals)) if first_notionals else 0.0
    avg_add = (sum(add_notionals) / len(add_notionals)) if add_notionals else 0.0
    add_to_first = (avg_add / avg_first) if avg_first > 0 else 0.0

    return {
        "closed_round_trip_count": n_closed,
        "open_positions_at_end": n_open,
        "mean_trade_net_ret_pct": (sum(net_rets) / n_closed) if n_closed > 0 else 0.0,
        "median_trade_net_ret_pct": statistics.median(net_rets) if n_closed > 0 else 0.0,
        "win_count": len(wins),
        "win_rate_pct": (len(wins) / n_closed * 100.0) if n_closed > 0 else 0.0,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "profit_loss_ratio": profit_loss_ratio,
        "worst_trade_loss_pct": min(net_rets, default=0.0),
        "worst_trade_loss_gross_pct": min((r["gross_ret_pct"] for r in closed_trips), default=0.0),
        "loss_gt_7pct_count": loss_gt_7_net,
        "loss_gt_7pct_ratio_pct": (loss_gt_7_net / n_closed * 100.0) if n_closed > 0 else 0.0,
        "loss_gt_10pct_count": loss_gt_10_net,
        "loss_gt_10pct_ratio_pct": (loss_gt_10_net / n_closed * 100.0) if n_closed > 0 else 0.0,
        "loss_gt_15pct_count": loss_gt_15_net,
        "loss_gt_15pct_ratio_pct": (loss_gt_15_net / n_closed * 100.0) if n_closed > 0 else 0.0,
        "loss_gt_10pct_gross_count": loss_gt_10_gross,
        "best_trade_gain_pct": max(net_rets, default=0.0),
        "best_trade_gain_gross_pct": max((r["gross_ret_pct"] for r in closed_trips), default=0.0),
        "avg_first_notional": avg_first,
        "avg_add_notional": avg_add,
        "add_to_first_ratio": add_to_first,
        "avg_round_trip_notional": (sum(r["buy_notional"] for r in closed_trips) / n_closed) if n_closed > 0 else 0.0,
    }


def summarize_loss_gt_10_attribution(trips: list[dict]) -> dict:
    """汇总净亏损超过 10% 的完整交易归因。"""
    bad = [r for r in trips if r.get("net_ret_pct", 0.0) < -10.0]
    n_bad = len(bad)
    n_all = len(trips)
    if n_bad == 0:
        return {
            "total_closed_trades": n_all,
            "loss_gt_10_count": 0,
            "loss_gt_10_ratio_pct": 0.0,
            "avg_net_ret_pct": 0.0,
            "avg_excess_loss_over_10_pct": 0.0,
            "had_add_count": 0,
            "had_add_ratio_pct": 0.0,
            "hit_limit_down_count": 0,
            "delayed_fill_count": 0,
            "avg_trigger_to_fill_gap_pct": 0.0,
            "exit_type_breakdown": {},
            "cause_breakdown": {},
            "trades": [],
        }

    causes: dict[str, list[dict]] = {}
    exit_types: dict[str, int] = {}
    for r in bad:
        c = r.get("primary_cause") or "其他"
        causes.setdefault(c, []).append(r)
        et = r.get("exit_type") or "其他"
        exit_types[et] = exit_types.get(et, 0) + 1

    cause_breakdown = {}
    for c, items in sorted(causes.items(), key=lambda kv: -len(kv[1])):
        cause_breakdown[c] = {
            "count": len(items),
            "ratio_pct": len(items) / n_bad * 100.0,
            "avg_net_ret_pct": sum(x["net_ret_pct"] for x in items) / len(items),
            "avg_excess_loss_over_10_pct": sum(x["excess_loss_over_10_pct"] for x in items) / len(items),
        }

    gaps = [r["trigger_to_fill_gap_pct"] for r in bad if r.get("trigger_to_fill_gap_pct") is not None]
    had_add_cnt = sum(1 for r in bad if r.get("had_add"))
    limit_down_cnt = sum(1 for r in bad if r.get("hit_limit_down"))
    delayed_cnt = sum(1 for r in bad if (r.get("delay_trading_days") or 0) > 0)

    return {
        "total_closed_trades": n_all,
        "loss_gt_10_count": n_bad,
        "loss_gt_10_ratio_pct": n_bad / n_all * 100.0 if n_all > 0 else 0.0,
        "avg_net_ret_pct": sum(r["net_ret_pct"] for r in bad) / n_bad,
        "avg_excess_loss_over_10_pct": sum(r["excess_loss_over_10_pct"] for r in bad) / n_bad,
        "had_add_count": had_add_cnt,
        "had_add_ratio_pct": had_add_cnt / n_bad * 100.0,
        "hit_limit_down_count": limit_down_cnt,
        "delayed_fill_count": delayed_cnt,
        "avg_trigger_to_fill_gap_pct": (sum(gaps) / len(gaps)) if gaps else 0.0,
        "exit_type_breakdown": exit_types,
        "cause_breakdown": cause_breakdown,
        "trades": sorted(bad, key=lambda r: r["net_ret_pct"]),
    }


def zero_trade_stats(capital: float) -> dict:
    """零成交回测的统一统计输出。"""
    return {
        "annual_return": 0.0,
        "total_return": 0.0,
        "sharpe_ratio": 0.0,
        "max_ddpercent": 0.0,
        "return_drawdown_ratio": 0.0,
        "end_balance": float(capital),
        "total_trade_count": 0,
    }
