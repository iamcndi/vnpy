"""
每日预测：加载 1/3/5 日持有期 LightGBM 模型 → 获取最新数据 → 输出多持有期选股信号

用法：每天收盘后执行：
  cd /Users/chendi/project/vnpy
  .venv/bin/python examples/alpha_a_share/predict_daily.py

输出：控制台打印 Top5/Bottom5（含 1日/3日/5日预期）
      + 利弗莫尔建仓 / 管仓动作（读 alpha_data/livermore_positions.json）
      alpha_data/signal/ 下保存预测信号

持仓：
  - 当前快照：alpha_data/livermore_positions.json（每日预测读取）
  - 历史流水：alpha_data/livermore_positions_history.jsonl（复盘用，只追加不覆盖）
  更新后运行 snapshot_positions.py 记入历史；参考 livermore_positions.example.json
"""

import os
import sys
import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, EXAMPLE_DIR)

from vnpy.alpha import AlphaLab
from vnpy.alpha.dataset.datasets.alpha_158 import Alpha158
from vnpy.alpha.dataset import Segment
from vnpy.trader.constant import Interval

from a_share_limits import a_share_daily_limit_up_pct, is_a_share_limit_up
from datafeed import download_daily_data
from stock_universe import STOCK_LIST
from livermore_positions_store import (
    all_prediction_accounts,
    load_positions,
    resolve_paths,
    save_positions,
)
from horizons import (
    FORECAST_HORIZONS,
    PRIMARY_HORIZON,
    model_name,
    LEGACY_MODEL_NAME,
)
from livermore_rules import (
    ADD_SPACING_PCT,
    BEAR_PULLBACK_PCT,
    BREAKOUT_WINDOW,
    DEFAULT_LIVE_RULE_MODE,
    EARLY_ZONE_ARM_PCT,
    EARLY_ZONE_GIVEBACK_PCT,
    ENTRY_INVALIDATE_PCT,
    LIVE_RULE_MODE_EQ20_ADD50,
    LIVE_RULE_MODE_LEGACY,
    LIVE_RULE_MODE_SHADOW,
    LIVERMORE_TOP_N,
    MAX_HOLDINGS,
    MAX_PYRAMID_STAGE,
    MIN_LOT,
    PYRAMID_FRACTIONS,
    REGIME_ENTRY_ENABLED,
    SHADOW_ADD_FIRST_FRAC,
    SHADOW_ENTRY_EQUITY_FRAC,
    SHADOW_INTRADAY_STOP_SLIP_PCT,
    SHADOW_NOTIONAL_MAX_MULT,
    SHADOW_STOP_LOSS_PCT,
    STOP_LOSS_PCT,
    TRAIL_ACTIVATE_PCT,
    TRAIL_PULLBACK_PCT,
    TRAIL_RESET_HIGH_ON_HALF,
    VALID_LIVE_RULE_MODES,
    classify_existing_position_sizing,
    early_zone_enabled,
    evaluate_shadow_held_action,
    format_intraday_stop_advice,
    plan_shadow_add,
    plan_shadow_entry,
    rules_summary,
    shadow_rules_summary,
)
from market_regime import is_hs300_bull

ALPHA_LAB_PATH = os.path.join(PROJECT_DIR, "alpha_data")
LOOKBACK_DAYS = 90
BASE_LONG_TOP_N_RATIO = 1.0 / 3.0
OPTIMIZED_CONFIG_PATH = os.path.join(ALPHA_LAB_PATH, "optimized_config.json")

PREDICTION_WINDOW_DAYS = 30
DISPLAY_TOP_N = 5
DISPLAY_BOTTOM_N = 5

# 盘中追高上限：触发价之上最多追 1%（开仓 / 加仓共用）
INTRADAY_MAX_CHASE_PCT = 0.01


def _stock_name(vt_symbol: str) -> str:
    for code, exch, name in STOCK_LIST:
        if f"{code}.{exch}" == vt_symbol:
            return name
    return ""


def _fmt_ret(value: float | None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "   n/a"
    return f"{value * 100:>+6.2f}%"


def is_n_day_breakout(closes: list[float], n: int = BREAKOUT_WINDOW) -> bool:
    """最新收盘是否创近 n 日（含当日）新高；与利弗莫尔回测一致。"""
    if len(closes) < n:
        return False
    window = closes[-n:]
    return window[-1] >= max(window) - 1e-12


def breakout_trigger_price(closes: list[float], n: int = BREAKOUT_WINDOW) -> float | None:
    """
    盘中开仓触发价：现价需 ≥ 该价，才使「以现价替换最新一根收盘」后创近 n 日新高。
    无分钟线时仍用日线序列；现价由日线收盘或盘中 --price 提供。
    """
    if len(closes) < 2:
        return None
    if len(closes) < n:
        return max(closes[:-1])
    return max(closes[-n:-1])


def prior_breakout_floor(closes: list[float], n: int = BREAKOUT_WINDOW) -> float | None:
    """突破前近 n 日收盘最高（不含当日），作熊市等待「底板」。"""
    if len(closes) < 2:
        return None
    prior = closes[:-1]
    window = prior[-n:] if len(prior) >= n else prior
    return max(window) if window else None


def load_recent_closes(
    lab: AlphaLab,
    vt_symbol: str,
    end_dt: datetime,
    n: int = BREAKOUT_WINDOW,
) -> list[float]:
    """加载截止 end_dt 的最近 n 根日线收盘价（原始价）。"""
    start_dt = end_dt - timedelta(days=n * 3 + 30)
    bars = lab.load_bar_data(vt_symbol, Interval.DAILY, start_dt, end_dt)
    closes = [b.close_price for b in bars if b.close_price and b.close_price > 0]
    return closes[-n:] if len(closes) >= n else closes


def load_latest_bar_prices(
    lab: AlphaLab, vt_symbol: str, end_dt: datetime
) -> tuple[float | None, float | None]:
    """返回 (close, high)；无数据则为 (None, None)。"""
    start_dt = end_dt - timedelta(days=10)
    bars = lab.load_bar_data(vt_symbol, Interval.DAILY, start_dt, end_dt)
    if not bars:
        return None, None
    bar = bars[-1]
    close = bar.close_price if bar.close_price and bar.close_price > 0 else None
    high = bar.high_price if bar.high_price and bar.high_price > 0 else close
    return close, high


def load_latest_quote(
    lab: AlphaLab, vt_symbol: str
) -> tuple[datetime | None, float | None, datetime | None]:
    """本地日线最后一根: (K线日期, 收盘价, parquet 文件更新时间)。"""
    path = lab.daily_path / f"{vt_symbol}.parquet"
    if not path.exists():
        return None, None, None
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    df = pl.read_parquet(path, columns=["datetime", "close"])
    if df.is_empty():
        return None, None, mtime
    last = df.tail(1).row(0, named=True)
    close = last["close"]
    if close is None or (isinstance(close, float) and (close <= 0 or np.isnan(close))):
        close = None
    return last["datetime"], close, mtime


def _fmt_quote(
    bar_dt: datetime | None, close: float | None, mtime: datetime | None
) -> tuple[str, str]:
    px = f"{close:.2f}" if close is not None else "n/a"
    if bar_dt is None and mtime is None:
        return px, "n/a"
    if bar_dt is None:
        return px, mtime.strftime("%Y-%m-%d %H:%M")
    bar_d = bar_dt.strftime("%Y-%m-%d")
    if mtime is None:
        return px, bar_d
    if mtime.date() == bar_dt.date():
        return px, f"{bar_d} {mtime.strftime('%H:%M')}"
    return px, f"{bar_d} (拉取 {mtime.strftime('%m-%d %H:%M')})"


def round_lot(shares: float | int, lot: int = MIN_LOT) -> int:
    s = int(shares)
    return s - (s % lot) if s >= lot else 0


def suggest_target_shares(stock_budget: float, stage: int, price: float) -> int:
    """建仓建议=单票满预算（与回测空槽满仓一致）；加仓手数由 intraday_add 另算。"""
    if stage <= 0 or price <= 0 or stock_budget <= 0:
        return 0
    return round_lot(stock_budget / price)


def evaluate_held_action(
    pos: dict,
    price: float,
    bar_high: float | None,
    in_candidates: bool,
) -> tuple[str, str, dict]:
    """根据单票持仓与今日价给出管仓动作。返回 (动作, 说明, 建议更新字段)。"""
    shares = int(pos.get("shares", 0) or 0)
    cost = float(pos.get("cost", 0) or 0)
    high = float(pos.get("high", 0) or 0)
    last_buy = float(pos.get("last_buy", cost) or cost)
    stage = int(pos.get("stage", 1) or 1)
    halved = bool(pos.get("halved", False))

    if shares <= 0 or cost <= 0 or price <= 0:
        return "跳过", "持仓字段不完整", {}

    peak = max(high, price, bar_high or 0.0)
    hint = {"high": peak}

    pnl = (price - cost) / cost
    if pnl <= -STOP_LOSS_PCT:
        return (
            "止损清仓",
            f"相对成本 {pnl * 100:+.1f}% ≤ -{STOP_LOSS_PCT * 100:.0f}%",
            {"shares": 0, "halved": False, "stage": 0},
        )

    peak_pnl = (peak - cost) / cost
    # 早期盈利区：仅当 EARLY_ZONE_GIVEBACK_PCT>0 启用（=0 表示关闭，不能当「吐回0%即卖」）
    if (
        early_zone_enabled()
        and EARLY_ZONE_ARM_PCT <= peak_pnl < TRAIL_ACTIVATE_PCT
        and peak > cost
    ):
        given = (peak - price) / (peak - cost)
        if given >= EARLY_ZONE_GIVEBACK_PCT:
            return (
                "清仓",
                f"早期盈利区：峰值浮盈 {peak_pnl * 100:+.1f}% "
                f"∈ [{EARLY_ZONE_ARM_PCT * 100:.0f}%, {TRAIL_ACTIVATE_PCT * 100:.0f}%)，"
                f"吐回利润 {given * 100:.1f}% ≥ {EARLY_ZONE_GIVEBACK_PCT:.0%}",
                {"shares": 0, "halved": False, "high": peak},
            )

    # halved 后仍按移动止盈管仓（高点可能已重算，峰值浮盈或已 < 激活线）
    trail_armed = peak_pnl >= TRAIL_ACTIVATE_PCT or halved
    if trail_armed and peak > 0:
        pullback = (peak - price) / peak
        if pullback >= TRAIL_PULLBACK_PCT:
            if not halved:
                half = round_lot(shares // 2)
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
        and last_buy > 0
        and price >= last_buy * (1.0 + ADD_SPACING_PCT)
    ):
        note_top = (
            f"仍在 Top{LIVERMORE_TOP_N}"
            if in_candidates
            else f"已掉出 Top{LIVERMORE_TOP_N}（仍可加仓）"
        )
        return (
            "加仓",
            f"相对上次买入再涨 ≥{ADD_SPACING_PCT * 100:.0f}% | {note_top}",
            {"stage": stage + 1, "last_buy": price, "high": peak},
        )

    note = f"成本盈亏 {pnl * 100:+.1f}% | 档位={stage} | 减半={halved}"
    if not in_candidates:
        note += " | 已掉出Top5(不强制卖)"
    return "持有", note, hint


def compute_price_levels(
    pos: dict,
    price: float,
    *,
    in_candidates: bool,
) -> list[tuple[str, float, str]]:
    """
    管仓关键价位：(动作, 触发价, 说明)。
    顺序：止损 → 加仓 → 减仓（早期区 / 移动止盈）。
    """
    shares = int(pos.get("shares", 0) or 0)
    cost = float(pos.get("cost", 0) or 0)
    high = float(pos.get("high", 0) or 0)
    last_buy = float(pos.get("last_buy", cost) or cost)
    stage = int(pos.get("stage", 1) or 1)
    halved = bool(pos.get("halved", False))

    if shares <= 0 or cost <= 0 or price <= 0:
        return []

    peak = max(high, price)
    peak_pnl = (peak - cost) / cost
    levels: list[tuple[str, float, str]] = []

    stop_px = cost * (1.0 - STOP_LOSS_PCT)
    levels.append(("止损", stop_px, f"收盘≤{stop_px:.2f} 清仓"))

    if not halved and stage < MAX_PYRAMID_STAGE and last_buy > 0:
        add_px = last_buy * (1.0 + ADD_SPACING_PCT)
        top5 = (
            f"仍在Top{LIVERMORE_TOP_N}"
            if in_candidates
            else f"已掉出Top{LIVERMORE_TOP_N}亦可加"
        )
        levels.append(("加仓", add_px, f"收盘≥{add_px:.2f} {top5}"))

    early_arm = cost * (1.0 + EARLY_ZONE_ARM_PCT)
    trail_arm = cost * (1.0 + TRAIL_ACTIVATE_PCT)
    if peak > 0:
        if peak_pnl >= TRAIL_ACTIVATE_PCT or halved:
            reduce_px = peak * (1.0 - TRAIL_PULLBACK_PCT)
            action = "清仓" if halved else "减半"
            half_note = ""
            if not halved and TRAIL_RESET_HIGH_ON_HALF:
                half_note = "（减半后高点重算）"
            levels.append(
                (
                    action,
                    reduce_px,
                    f"移动止盈：高点{peak:.2f} 回撤{TRAIL_PULLBACK_PCT:.0%}"
                    f"→收盘≤{reduce_px:.2f}{half_note}",
                )
            )
        elif early_zone_enabled() and peak_pnl >= EARLY_ZONE_ARM_PCT and peak > cost:
            reduce_px = peak - (peak - cost) * EARLY_ZONE_GIVEBACK_PCT
            levels.append(
                (
                    "清仓",
                    reduce_px,
                    f"早期区：峰值{peak_pnl * 100:+.1f}% 吐回利润{EARLY_ZONE_GIVEBACK_PCT:.0%}"
                    f"→收盘≤{reduce_px:.2f}",
                )
            )
        else:
            if early_zone_enabled():
                levels.append(("参考", early_arm, f"峰值≥{early_arm:.2f} 进入早期区监控"))
            levels.append(("参考", trail_arm, f"峰值≥{trail_arm:.2f} 激活移动止盈"))

    return levels


def format_price_levels(
    levels: list[tuple[str, float, str]],
    price: float,
) -> str:
    """格式化价位一行；已达/已触发的项前加 *。"""
    if not levels:
        return ""
    parts: list[str] = []
    for action, px, note in levels:
        triggered = False
        if action == "加仓" and price >= px - 1e-9:
            triggered = True
        elif action in ("止损", "减半", "清仓") and price <= px + 1e-9:
            triggered = True
        mark = "*" if triggered else ""
        parts.append(f"{mark}{action} {note}")
    return "  价位: " + " | ".join(parts)


def build_df(lab: AlphaLab, vt_symbols: list[str]) -> pl.DataFrame:
    """构建归一化的因子数据集"""
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=LOOKBACK_DAYS + 365)

    records: list[dict] = []
    for vt_symbol in vt_symbols:
        bars = lab.load_bar_data(vt_symbol, Interval.DAILY, start_dt, end_dt)
        for bar in bars:
            records.append({
                "datetime": bar.datetime,
                "vt_symbol": vt_symbol,
                "open": bar.open_price, "high": bar.high_price,
                "low": bar.low_price, "close": bar.close_price,
                "volume": bar.volume, "turnover": bar.turnover,
                "open_interest": bar.open_interest or 0.0,
            })

    df = pl.DataFrame(records).sort(["datetime", "vt_symbol"])

    first_close = df.group_by("vt_symbol").agg(pl.col("close").first().alias("close_0"))
    df = df.join(first_close, on="vt_symbol")
    for col in ("open", "high", "low", "close"):
        df = df.with_columns((pl.col(col) / pl.col("close_0")).alias(col))
    df = df.with_columns(
        ((pl.col("turnover") / (pl.col("volume") + 1e-12)) / pl.col("close_0")).alias("vwap")
    )
    df = df.drop("close_0")

    numeric_cols = [c for c in df.columns if c not in ("datetime", "vt_symbol")]
    mask = df.select(pl.sum_horizontal(pl.col(c) for c in numeric_cols)) == 0
    df = df.with_columns(
        [pl.when(mask.to_series()).then(float("nan")).otherwise(pl.col(c)).alias(c)
         for c in numeric_cols]
    )
    return df


def load_optimized_config() -> dict:
    """加载优化配置（如果存在），否则返回默认值"""
    default = {
        "optimized_params": {
            "long_top_n_ratio": BASE_LONG_TOP_N_RATIO,
            "min_signal_threshold": 0.0,
            "confidence_scale": 1.0,
        },
        "model_status": {
            "retrain_needed": False,
        },
    }

    config_path = Path(OPTIMIZED_CONFIG_PATH)
    if not config_path.exists():
        return default

    try:
        with open(config_path) as f:
            config = json.load(f)
            for key in default:
                if key not in config:
                    config[key] = default[key]
            for key in default["optimized_params"]:
                if key not in config.get("optimized_params", {}):
                    config.setdefault("optimized_params", {})[key] = default["optimized_params"][key]

        print(f"  ✓ 加载优化配置 (选股比率={config['optimized_params']['long_top_n_ratio']:.2f}, "
              f"置信度={config['optimized_params']['confidence_scale']:.2f}x)")

        return config
    except Exception as e:
        print(f"  ⚠ 加载优化配置失败: {e}，使用默认参数")
        return default


def should_warn_retrain(config: dict) -> bool:
    """仅在优化配置判定需要重训、且并非刚训练当天时提示。"""
    if not config.get("model_status", {}).get("retrain_needed", False):
        return False
    days = (config.get("retraining_schedule") or {}).get("days_since_last_train")
    if days is not None and int(days) <= 0:
        return False
    return True


def print_retrain_warning(config: dict) -> None:
    if not should_warn_retrain(config):
        return
    schedule = config.get("retraining_schedule") or {}
    reason = schedule.get("retrain_reason") or "评估指标建议重训"
    days = schedule.get("days_since_last_train")
    print("\n" + "=" * 60)
    print("  ⚠ 模型建议重训练")
    if days is not None:
        print(f"  距上次训练: {days} 天")
    print(f"  原因: {reason}")
    print("  请运行: 菜单 2→1  或  examples/alpha_a_share/run_ml.py")
    print("=" * 60)


def load_horizon_models(lab: AlphaLab) -> dict[int, object]:
    """加载各持有期模型；若多持有期文件缺失则回退旧单模型作为 3 日"""
    models: dict[int, object] = {}

    for days in FORECAST_HORIZONS:
        model = lab.load_model(model_name(days))
        if model is not None and getattr(model, "model", None) is not None:
            models[days] = model
            print(f"  ✓ 加载模型 {model_name(days)}")

    if PRIMARY_HORIZON not in models:
        legacy = lab.load_model(LEGACY_MODEL_NAME)
        if legacy is not None and getattr(legacy, "model", None) is not None:
            models[PRIMARY_HORIZON] = legacy
            print(f"  ✓ 回退加载旧模型 {LEGACY_MODEL_NAME} → {PRIMARY_HORIZON}日")

    if PRIMARY_HORIZON not in models:
        print("✗ 未找到主持有期模型，请先运行 run_ml.py 训练")
        sys.exit(1)

    missing = [d for d in FORECAST_HORIZONS if d not in models]
    if missing:
        print(f"  ⚠ 缺少持有期模型 {missing} 日，对应列将显示 n/a；请运行 run_ml.py 完整训练")

    return models


def _print_rank_row(
    rank: int,
    row: dict,
    n_long: int,
    n_total: int,
    horizons: list[int],
    quote_cache: dict[str, tuple[datetime | None, float | None, datetime | None]],
) -> None:
    vt = row["vt_symbol"]
    sig = row["signal"]
    if rank <= n_long:
        action = "BUY  "
    elif rank > n_total - n_long:
        action = "SELL "
    else:
        action = "HOLD "

    cols = "  ".join(_fmt_ret(row.get(f"ret_{d}d")) for d in horizons)
    px, ts = _fmt_quote(*quote_cache.get(vt, (None, None, None)))
    print(
        f"  {rank:>4d}  {vt:>12s}  {_stock_name(vt):>8s}  {cols}  {sig:>6.3f}  {action}"
        f"  {px:>7s}  {ts}"
    )


def _account_label(account: str | None) -> str:
    return account or "默认"


def _print_shadow_livermore_for_account(
    *,
    account: str | None,
    book: dict,
    held: dict[str, dict],
    latest_date: datetime,
    is_bull: bool,
    regime_note: str,
    entry_rows: list[dict],
    wait_rows: list[dict],
    limit_up_rows: list[dict],
    watch_only: list[dict],
    candidate_set: set[str],
    price_cache: dict[str, tuple[float | None, float | None]],
) -> None:
    """影子模式新规则建议（eq20_add50 + 6%名义止损）：单账户独立计算，仅给建议不自动下单。"""
    acct = _account_label(account)
    today_str = latest_date.strftime("%Y-%m-%d")
    start_cash = float(book.get("cash", 0) or 0)
    remaining_cash = start_cash
    slots_left = max(0, MAX_HOLDINGS - len(held))

    equity = start_cash
    for vt, pos in held.items():
        px, _ = price_cache.get(vt, (None, None))
        if px is None or px <= 0:
            px = float(pos.get("cost", 0) or 0)
        equity += int(pos.get("shares", 0) or 0) * px

    first_target = equity * SHADOW_ENTRY_EQUITY_FRAC
    first_cap = first_target * SHADOW_NOTIONAL_MAX_MULT
    add_ref = first_target * SHADOW_ADD_FIRST_FRAC

    print(f"\n  ╔═ [新规则影子模式 eq20_add50+6%止损] — 账户: {acct}")
    print(f"  ║ 规则: {shadow_rules_summary()}")
    print(f"  ║ 大盘: {regime_note}")
    print(
        f"  ║ 账户权益≈¥{equity:,.0f} | 可用现金=¥{start_cash:,.2f} | 持仓={len(held)}/{MAX_HOLDINGS} "
        f"| 剩余名额={slots_left} | 首仓目标≈¥{first_target:,.0f}(上限¥{first_cap:,.0f}) | 标准加仓参考≈¥{add_ref:,.0f}"
    )

    planned_cash_used = 0.0
    print(f"  ║ —— 存量持仓新口径评估 ({len(held)} 只，不因超配自动建议卖出) ——")
    if held:
        for vt, pos in held.items():
            close, bar_high = price_cache.get(vt, (None, None))
            if close is None or close <= 0:
                print(f"  ║   跳过 {vt} ({_stock_name(vt)}) 无最新行情")
                continue
            shares = int(pos.get("shares", 0) or 0)
            cost = float(pos.get("cost", 0) or 0)
            stage = int(pos.get("stage", 1) or 1)
            action, note, _ = evaluate_shadow_held_action(
                pos, close, bar_high, vt in candidate_set
            )
            sz_label, sz_note = classify_existing_position_sizing(pos, close, equity)
            stop_line = format_intraday_stop_advice(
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
                price=close,
                consume_cash=True,
            )
            if add_plan["triggered"] and not add_plan["skipped"] and not add_plan["missing_first_notional"]:
                planned_cash_used += add_plan["est_cash"]
                remaining_cash = add_plan["new_remaining_cash"]

            print(
                f"  ║   {action}  {vt} ({_stock_name(vt)})  {shares}股 stage={stage} 成本={cost:.2f} 现价={close:.2f}  | {note}"
            )
            print(f"  ║       └ [{sz_label}] {sz_note}")
            print(f"  ║       └ 止损提示: {stop_line}")
            if add_plan["missing_first_notional"]:
                ce = add_plan["conservative_estimates"]
                trig_s = f"≥{add_plan['add_trigger_price']:.2f}" if add_plan["add_trigger_price"] > 0 else "n/a"
                print(
                    f"  ║       └ 加仓状态: {add_plan['status']}（触发价{trig_s}）；"
                    f"保守估算参考: 权益10%=¥{ce['equity_10pct']:,.0f} / "
                    f"min(成本市值,标准首仓)×50%=¥{ce['cost_cap_50pct']:,.0f}"
                )
            elif not add_plan["eligible"]:
                print(f"  ║       └ 加仓状态: {add_plan['status']}（{add_plan['skip_reason']}）")
            elif add_plan["triggered"] and not add_plan["skipped"]:
                print(
                    f"  ║       └ 加仓计划: 触发≥{add_plan['add_trigger_price']:.2f} | "
                    f"目标¥{add_plan['target_notional']:,.0f} | 建议加{add_plan['shares']}股 | "
                    f"预计占现¥{add_plan['est_cash']:,.0f} | 加后均价≈{add_plan['projected_cost']:.2f} "
                    f"新止损≈{add_plan['projected_stop_price']:.2f}"
                )
            else:
                reason_s = f"（{add_plan['skip_reason']}）" if add_plan["skip_reason"] else ""
                print(
                    f"  ║       └ 加仓状态: {add_plan['status']} | 触发≥{add_plan['add_trigger_price']:.2f} "
                    f"| 目标¥{add_plan['target_notional']:,.0f} | 参考{add_plan['shares']}股{reason_s}"
                )
    else:
        print("  ║   （无持仓）")

    print(f"  ║ —— 新建仓建议 ({len(entry_rows)} 只，按同日扣减现金与空槽) ——")
    if entry_rows:
        for row in entry_rows:
            vt = row["vt_symbol"]
            px = row.get("close")
            if not px or px <= 0:
                print(f"  ║   跳过 {vt} 无有效价格")
                continue
            plan = plan_shadow_entry(
                equity=equity,
                remaining_cash=remaining_cash,
                price=px,
                slots_left=slots_left,
                consume_cash=True,
            )
            if not plan["skipped"]:
                planned_cash_used += plan["est_cash"]
                remaining_cash = plan["new_remaining_cash"]
                slots_left -= 1
                print(
                    f"  ║   建仓  {vt} ({_stock_name(vt)})  触发/收盘={px:.2f} | "
                    f"目标¥{plan['target_notional']:,.0f} | 建议{plan['shares']}股(≈¥{plan['est_notional']:,.0f}) | "
                    f"占现¥{plan['est_cash']:,.0f} | 6%止损={plan['stop_price']:.2f} | "
                    f"加仓触发={plan['add_trigger_price']:.2f}(预计¥{plan['est_add_target']:,.0f}) | "
                    f"剩余现金≈¥{remaining_cash:,.0f}"
                )
            else:
                print(
                    f"  ║   跳过  {vt} ({_stock_name(vt)})  触发/收盘={px:.2f} | "
                    f"目标¥{plan['target_notional']:,.0f} | [{plan['status']}] {plan['skip_reason']}"
                )
    else:
        print("  ║   （今日无新建仓建议）")

    ref_rows = list(wait_rows) + list(limit_up_rows) + list(watch_only)
    if ref_rows:
        print(f"  ║ —— 等待 / 观望 / 涨停候选参考 ({len(ref_rows)} 只，不预扣现金) ——")
        for row in ref_rows:
            vt = row["vt_symbol"]
            trig = row.get("buy_line") or row.get("entry_trigger") or row.get("close")
            if not trig or trig <= 0:
                continue
            plan = plan_shadow_entry(
                equity=equity,
                remaining_cash=remaining_cash,
                price=float(trig),
                slots_left=max(slots_left, 1),
                consume_cash=False,
            )
            tag = row.get("entry_tag") or "观望参考"
            if plan["shares"] > 0:
                sz_txt = (
                    f"参考{plan['shares']}股 占现≈¥{plan['est_cash']:,.0f} "
                    f"止损={plan['stop_price']:.2f} 加仓触发={plan['add_trigger_price']:.2f}(≈¥{plan['est_add_target']:,.0f})"
                )
            else:
                sz_txt = f"[{plan['status']}] {plan['skip_reason']}"
            print(
                f"  ║   参考  {vt} ({_stock_name(vt)}) [{tag}]  触发参考={float(trig):.2f} | "
                f"目标¥{plan['target_notional']:,.0f} | {sz_txt}"
            )

    print(
        f"  ║ 现金台账: 期初¥{start_cash:,.2f} - 计划占用¥{planned_cash_used:,.2f} = 预计剩余¥{remaining_cash:,.2f}"
    )
    print("  ╚═ 风险提示: 仅建议，不自动下单；不接触券商账号密码；6%为名义止损，不保证收益或单笔亏损≤10%")


def _print_livermore_for_account(
    *,
    account: str | None,
    book: dict,
    lab: AlphaLab,
    latest_date: datetime,
    top_candidates: pl.DataFrame,
    candidate_set: set[str],
    price_cache: dict[str, tuple[float | None, float | None]],
    rule_mode: str = DEFAULT_LIVE_RULE_MODE,
    dry_run: bool = False,
) -> None:
    """单账户利弗莫尔建仓 / 管仓输出（默认 shadow 同时输出旧规则与新规则建议）。"""
    positions_path, history_path = resolve_paths(account)
    held: dict[str, dict] = {
        vt: dict(p)
        for vt, p in (book.get("positions") or {}).items()
        if int((p or {}).get("shares", 0) or 0) > 0
    }

    is_bull, regime_note = (False, "未启用大盘切换")
    if REGIME_ENTRY_ENABLED:
        is_bull, regime_note = is_hs300_bull(latest_date)

    pending: dict = dict(book.get("entry_pending") or {})
    pending_dirty = False
    # 持仓中的票清掉 pending
    for vt in list(pending.keys()):
        if vt in held:
            pending.pop(vt, None)
            pending_dirty = True

    entry_rows: list[dict] = []
    wait_rows: list[dict] = []
    cancel_rows: list[dict] = []
    limit_up_rows: list[dict] = []
    watch_rows: list[dict] = []

    for row in top_candidates.iter_rows(named=True):
        vt = row["vt_symbol"]
        closes_ext = load_recent_closes(lab, vt, latest_date, BREAKOUT_WINDOW + 1)
        closes = (
            closes_ext[-BREAKOUT_WINDOW:]
            if len(closes_ext) >= BREAKOUT_WINDOW
            else closes_ext
        )
        breakout = is_n_day_breakout(closes, BREAKOUT_WINDOW)
        trigger = breakout_trigger_price(closes, BREAKOUT_WINDOW)
        close = closes[-1] if closes else None
        _, bar_high = price_cache.get(vt, (None, None))
        if bar_high is None and close is not None:
            bar_high = close
        pre_close = closes_ext[-2] if len(closes_ext) >= 2 else None
        at_limit = bool(
            close is not None
            and pre_close is not None
            and is_a_share_limit_up(vt, close, pre_close)
        )
        enriched = {
            **row,
            "close": close,
            "high": bar_high,
            "breakout": breakout,
            "closes_n": len(closes),
            "entry_trigger": trigger,
            "limit_up": at_limit,
        }
        if vt in held:
            watch_rows.append({**enriched, "held": True})
            continue

        # —— 未启用大盘切换：保持原「突破即买」——
        if not REGIME_ENTRY_ENABLED:
            if breakout and at_limit:
                limit_up_rows.append(enriched)
            elif breakout:
                entry_rows.append({**enriched, "entry_tag": "突破即买"})
            else:
                watch_rows.append(enriched)
            continue

        pend = pending.get(vt)

        # 牛市：突破即买；有 pending 也可兑现
        if is_bull:
            if (breakout or pend) and at_limit:
                limit_up_rows.append(enriched)
                if pend:
                    pending.pop(vt, None)
                    pending_dirty = True
            elif breakout or pend:
                tag = "牛市突破即买" if breakout else "熊转牛兑现等待"
                entry_rows.append({**enriched, "entry_tag": tag})
                if pend:
                    pending.pop(vt, None)
                    pending_dirty = True
            else:
                watch_rows.append(enriched)
            continue

        # 熊/震荡：突破后等回调
        if breakout and not pend:
            floor = prior_breakout_floor(closes_ext, BREAKOUT_WINDOW)
            if floor is None:
                floor = close
            peak = max(float(bar_high or close or 0), float(close or 0))
            pending[vt] = {
                "peak": peak,
                "floor": float(floor),
                "since": latest_date.strftime("%Y-%m-%d"),
            }
            pending_dirty = True
            pend = pending[vt]
            if at_limit:
                limit_up_rows.append({**enriched, "entry_tag": "熊市等待中(涨停)"})
            else:
                wait_rows.append({
                    **enriched,
                    "entry_tag": "熊市刚突破·等待回调",
                    "peak": peak,
                    "floor": float(floor),
                    "dd": 0.0,
                    "buy_line": peak * (1.0 - BEAR_PULLBACK_PCT),
                })
            continue

        if pend and close is not None and close > 0:
            peak = max(float(pend.get("peak") or 0), float(bar_high or 0), close)
            floor = float(pend.get("floor") or 0)
            pend["peak"] = peak
            pending[vt] = pend
            pending_dirty = True
            dd = (peak - close) / peak if peak > 0 else 0.0
            buy_line = peak * (1.0 - BEAR_PULLBACK_PCT)

            if close < floor - 1e-12 or dd >= ENTRY_INVALIDATE_PCT:
                why = (
                    f"回撤{dd:.1%}≥{ENTRY_INVALIDATE_PCT:.0%}"
                    if dd >= ENTRY_INVALIDATE_PCT
                    else f"跌破底板{floor:.2f}"
                )
                cancel_rows.append({**enriched, "entry_tag": f"取消等待·{why}"})
                pending.pop(vt, None)
                pending_dirty = True
            elif dd >= BEAR_PULLBACK_PCT:
                if at_limit:
                    limit_up_rows.append({
                        **enriched,
                        "entry_tag": f"回调{dd:.1%}到位但涨停",
                    })
                else:
                    entry_rows.append({
                        **enriched,
                        "entry_tag": f"熊市回调{dd:.1%}≥{BEAR_PULLBACK_PCT:.0%}建仓",
                        "peak": peak,
                        "dd": dd,
                    })
                    pending.pop(vt, None)
                    pending_dirty = True
            else:
                wait_rows.append({
                    **enriched,
                    "entry_tag": "熊市等待回调",
                    "peak": peak,
                    "floor": floor,
                    "dd": dd,
                    "buy_line": buy_line,
                })
            continue

        # 曾 pending 但已不在 Top5：上面循环只扫 top_candidates；
        # 掉出 Top5 的 pending 在循环外清理
        watch_rows.append(enriched)

    # 掉出 Top5 的等待单取消
    cand_set = set(top_candidates["vt_symbol"].to_list()) if len(top_candidates) else set()
    for vt in list(pending.keys()):
        if vt not in cand_set and vt not in held:
            cancel_rows.append({
                "vt_symbol": vt,
                "close": None,
                "entry_tag": f"取消等待·掉出Top{LIVERMORE_TOP_N}",
            })
            pending.pop(vt, None)
            pending_dirty = True

    if pending_dirty and not dry_run:
        book["entry_pending"] = pending
        save_positions(
            book,
            note="predict_daily 更新 entry_pending（大盘切换建仓等待）",
            account=account,
        )

    equity = float(book.get("cash", 0) or 0)
    for vt, pos in held.items():
        px, _ = price_cache.get(vt, (None, None))
        if px:
            equity += int(pos.get("shares", 0) or 0) * px
    stock_budget = equity / LIVERMORE_TOP_N if equity > 0 else 0.0
    watch_only = [r for r in watch_rows if not r.get("held")]

    if rule_mode in (LIVE_RULE_MODE_SHADOW, LIVE_RULE_MODE_LEGACY):
        acct = _account_label(account)
        print(
            f"  利弗莫尔 [旧规则 legacy]（{rules_summary()}）— 账户: {acct}"
        )
        print(f"  大盘: {regime_note}")
        print(
            f"  持仓文件: {positions_path}"
            f"  | cash={book.get('cash', 0)}  持仓数={len(held)}  "
            f"权益约={equity:,.0f}  单股预算约={stock_budget:,.0f}"
        )
        print(f"  历史流水: {history_path}  （复盘用，见 snapshot_positions.py --list）")
        if not book.get("updated") and not held:
            print("  提示: 空仓模板已就绪，成交后按 example 填写 positions")

        print(f"  —— 建议建仓 ({len(entry_rows)} 只) ——")
        if entry_rows:
            for row in entry_rows:
                detail = " / ".join(
                    f"{d}日 {_fmt_ret(row.get(f'ret_{d}d')).strip()}"
                    for d in FORECAST_HORIZONS
                )
                close = row.get("close")
                close_s = f"{close:.2f}" if close is not None else "n/a"
                tgt = suggest_target_shares(stock_budget, 1, close) if close else 0
                tag = row.get("entry_tag", "建仓")
                print(
                    f"    建仓  {row['vt_symbol']} ({_stock_name(row['vt_symbol'])})  "
                    f"收盘={close_s}  建议约{tgt}股  [{tag}]  →  {detail}"
                )
        else:
            print("    （今日无建仓建议）")

        if REGIME_ENTRY_ENABLED:
            print(
                f"  —— 熊市等待回调 ({len(wait_rows)} 只) "
                f"（回撤≥{BEAR_PULLBACK_PCT:.0%}买 / ≥{ENTRY_INVALIDATE_PCT:.0%}或破底板取消）——"
            )
            if wait_rows:
                for row in wait_rows:
                    close = row.get("close")
                    peak = row.get("peak")
                    buy_line = row.get("buy_line")
                    dd = row.get("dd", 0.0)
                    close_s = f"{close:.2f}" if close is not None else "n/a"
                    print(
                        f"    等待  {row['vt_symbol']} ({_stock_name(row['vt_symbol'])})  "
                        f"收盘={close_s}  高点={peak:.2f}  已回撤{dd:.1%}  "
                        f"买点≤{buy_line:.2f}  底板={row.get('floor', 0):.2f}  "
                        f"| {row.get('entry_tag', '')}"
                    )
            else:
                print("    （无）")

            print(f"  —— 取消等待 ({len(cancel_rows)} 只) ——")
            if cancel_rows:
                for row in cancel_rows:
                    print(
                        f"    取消  {row['vt_symbol']} ({_stock_name(row.get('vt_symbol', ''))})  "
                        f"| {row.get('entry_tag', '')}"
                    )
            else:
                print("    （无）")

        print(f"  —— 涨停观望 / 暂不可买 ({len(limit_up_rows)} 只) ——")
        if limit_up_rows:
            print("     信号有效，但收盘涨停难成交，不建议追板；开板后再评估")
            for row in limit_up_rows:
                detail = " / ".join(
                    f"{d}日 {_fmt_ret(row.get(f'ret_{d}d')).strip()}"
                    for d in FORECAST_HORIZONS
                )
                close = row.get("close")
                close_s = f"{close:.2f}" if close is not None else "n/a"
                print(
                    f"    涨停  {row['vt_symbol']} ({_stock_name(row['vt_symbol'])})  "
                    f"收盘={close_s}  →  {detail}"
                )
        else:
            print("    （无）")

        print(f"  —— 候选观望 ({len(watch_only)} 只) ——")
        if REGIME_ENTRY_ENABLED and not is_bull:
            print(
                f"     熊市: 先等收盘突破再进入「等待回调」；"
                f"买点=突破后高点×{1 - BEAR_PULLBACK_PCT:.0%}"
            )
        else:
            print(
                f"     盘中开仓: 现价≥20日高点触发；限价 [触发, 触发×{1 + INTRADAY_MAX_CHASE_PCT:.0%}]；"
                f"无分钟线时现价=最新日线收盘"
            )
        for row in watch_only:
            detail = " / ".join(
                f"{d}日 {_fmt_ret(row.get(f'ret_{d}d')).strip()}"
                for d in FORECAST_HORIZONS
            )
            close = row.get("close")
            trigger = row.get("entry_trigger")
            print(f"    观望  {row['vt_symbol']} ({_stock_name(row['vt_symbol'])})  →  {detail}")
            if trigger is None or close is None or close <= 0:
                continue
            if REGIME_ENTRY_ENABLED and not is_bull:
                print(f"           └待突破后登记等待；触发参考≥{trigger:.2f}")
                continue
            max_chase = trigger * (1.0 + INTRADAY_MAX_CHASE_PCT)
            tgt = suggest_target_shares(stock_budget, 1, trigger) if stock_budget > 0 else 0
            gap_pct = max(0.0, (trigger - close) / trigger * 100) if trigger > 0 else 0.0
            if close >= trigger - 1e-9:
                dist = "现价已触达，可按突破建仓"
            else:
                dist = f"现价={close:.2f} 还差{gap_pct:.1f}%"
            print(
                f"           └盘中开仓: ≥{trigger:.2f}  限价≤{max_chase:.2f}  "
                f"建议约{tgt}股  {dist}"
            )

        print(f"  —— 持仓管仓 ({len(held)} 只) ——")
        high_updates: list[tuple[str, float, float]] = []
        if held:
            for vt, pos in held.items():
                close, bar_high = price_cache.get(vt, (None, None))
                if close is None:
                    print(f"    跳过  {vt} ({_stock_name(vt)})  无最新行情")
                    continue
                action, note, hint = evaluate_held_action(
                    pos, close, bar_high, vt in candidate_set
                )
                shares = int(pos.get("shares", 0) or 0)
                cost = float(pos.get("cost", 0) or 0)
                extra = ""
                if action == "加仓":
                    tgt = suggest_target_shares(stock_budget, int(hint.get("stage", 2)), close)
                    add_lots = max(0, tgt - shares)
                    extra = f"  建议加约{add_lots}股至约{tgt}股"
                elif action == "减半":
                    extra = f"  目标剩约{hint.get('shares', 0)}股"
                elif action in ("止损清仓", "清仓"):
                    extra = "  目标0股"
                new_high = float(hint.get("high") or 0)
                old_high = float(pos.get("high", 0) or 0)
                high_raised = new_high > old_high + 1e-12
                half_reset = (
                    action == "减半"
                    and TRAIL_RESET_HIGH_ON_HALF
                    and new_high > 0
                    and abs(new_high - old_high) > 1e-12
                )
                if high_raised or half_reset:
                    pos["high"] = new_high
                    stored = (book.get("positions") or {}).get(vt)
                    if isinstance(stored, dict):
                        stored["high"] = new_high
                    high_updates.append((vt, old_high, new_high))
                print(
                    f"    {action}  {vt} ({_stock_name(vt)})  "
                    f"{shares}股 成本={cost:.2f} 收盘={close:.2f}  | {note}{extra}"
                )
                price_line = format_price_levels(
                    compute_price_levels(pos, close, in_candidates=vt in candidate_set),
                    close,
                )
                if price_line:
                    print(f"           └{price_line.lstrip()}")
                if high_raised or half_reset:
                    print(
                        f"           └ 已更新 {vt} high 记录 {old_high:.2f} → {new_high:.2f}"
                    )
            if high_updates and not dry_run:
                names = "、".join(
                    f"{vt} {old:.2f}→{new:.2f}" for vt, old, new in high_updates
                )
                save_positions(
                    book,
                    note=f"predict_daily 刷新 high: {names}",
                    source="predict_daily",
                    path=positions_path,
                )
        else:
            print("    （无持仓；有仓后写入 livermore_positions.json）")

    if rule_mode in (LIVE_RULE_MODE_SHADOW, LIVE_RULE_MODE_EQ20_ADD50):
        _print_shadow_livermore_for_account(
            account=account,
            book=book,
            held=held,
            latest_date=latest_date,
            is_bull=is_bull,
            regime_note=regime_note,
            entry_rows=entry_rows,
            wait_rows=wait_rows,
            limit_up_rows=limit_up_rows,
            watch_only=watch_only,
            candidate_set=candidate_set,
            price_cache=price_cache,
        )


def compute_daily_signals(
    lab: AlphaLab,
    vt_symbols: list[str],
    opt_config: dict,
) -> tuple[datetime, pl.DataFrame, pl.DataFrame, set[str]] | None:
    """
    计算最新交易日全市场信号与利弗莫尔 TopN 候选。
    返回 (latest_date, result_sorted, top_candidates, candidate_set)；失败返回 None。
    """
    print("构建最新因子数据集...")
    df = build_df(lab, vt_symbols)
    print(f"  数据行数: {len(df)}, 日期: {df['datetime'].min()} ~ {df['datetime'].max()}")

    latest_date = df["datetime"].max()
    pred_start = (latest_date - timedelta(days=PREDICTION_WINDOW_DAYS)).strftime("%Y-%m-%d")
    pred_end = latest_date.strftime("%Y-%m-%d")

    print("计算因子特征...")
    dataset = Alpha158(
        df=df,
        train_period=(pred_start, pred_end),
        valid_period=(pred_start, pred_end),
        test_period=(pred_start, pred_end),
    )
    dataset.prepare_data(max_workers=4)

    models = load_horizon_models(lab)
    feat_df = dataset.fetch_raw(Segment.TRAIN)

    latest_feat = feat_df.filter(pl.col("datetime") == latest_date)
    if latest_feat.is_empty():
        print(f"✗ 最新日期 {latest_date} 没有因子数据")
        return None

    result = latest_feat.select(["datetime", "vt_symbol"])

    for days, model_obj in models.items():
        feature_cols = model_obj.feature_cols
        missing_cols = [c for c in feature_cols if c not in latest_feat.columns]
        if missing_cols:
            print(f"  ⚠ {days}日模型缺少特征列 {len(missing_cols)} 个，跳过")
            continue
        X = latest_feat.select(feature_cols).to_numpy()
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        preds = model_obj.model.predict(X)
        result = result.with_columns(pl.Series(f"ret_{days}d", preds))

    primary_col = f"ret_{PRIMARY_HORIZON}d"
    if primary_col not in result.columns:
        print(f"✗ 缺少主持有期列 {primary_col}")
        return None

    result = result.with_columns(pl.col(primary_col).alias("predicted_return"))

    optim = opt_config["optimized_params"]
    min_signal_threshold = optim.get("min_signal_threshold", 0.0)

    pred_min = result["predicted_return"].min()
    pred_max = result["predicted_return"].max()
    signal_range = pred_max - pred_min + 1e-12

    result = result.with_columns(
        ((pl.col("predicted_return") - pred_min) / signal_range).alias("signal")
    ).sort("predicted_return", descending=True)

    top_candidates = result.head(LIVERMORE_TOP_N)
    if min_signal_threshold > 0:
        filtered = top_candidates.filter(pl.col("signal") >= min_signal_threshold)
        if len(filtered) >= 1:
            top_candidates = filtered.head(LIVERMORE_TOP_N)
            print(
                f"  信号阈值过滤利弗莫尔候选: → {len(top_candidates)} 只 "
                f"(阈值={min_signal_threshold:.2f})"
            )

    candidate_set = {row["vt_symbol"] for row in top_candidates.iter_rows(named=True)}
    return latest_date, result, top_candidates, candidate_set


def predict(
    lab: AlphaLab,
    vt_symbols: list[str],
    opt_config: dict,
    *,
    account: str | None = None,
    rule_mode: str = DEFAULT_LIVE_RULE_MODE,
    dry_run: bool = False,
) -> None:
    """预测并输出多持有期选股信号"""
    computed = compute_daily_signals(lab, vt_symbols, opt_config)
    if computed is None:
        return
    latest_date, result, top_candidates, candidate_set = computed

    optim = opt_config["optimized_params"]
    long_top_n_ratio = optim["long_top_n_ratio"]
    n_total = len(result)
    n_long = max(DISPLAY_TOP_N, int(n_total * long_top_n_ratio))
    n_long = min(n_long, max(1, n_total // 2))

    sell_list = result.tail(DISPLAY_BOTTOM_N).sort(
        "predicted_return", descending=False
    )

    accounts = [account] if account is not None else all_prediction_accounts()

    books: dict[str | None, dict] = {}
    symbols_for_prices = set(candidate_set)
    for acc in accounts:
        pos_path, _ = resolve_paths(acc)
        book = load_positions(path=pos_path)
        books[acc] = book
        for vt, p in (book.get("positions") or {}).items():
            if int((p or {}).get("shares", 0) or 0) > 0:
                symbols_for_prices.add(vt)

    price_cache: dict[str, tuple[float | None, float | None]] = {}
    for vt in symbols_for_prices:
        price_cache[vt] = load_latest_bar_prices(lab, vt, latest_date)

    rows = list(result.iter_rows(named=True))
    show_all = n_total <= DISPLAY_TOP_N + DISPLAY_BOTTOM_N
    display_rows = rows if show_all else rows[:DISPLAY_TOP_N] + rows[-DISPLAY_BOTTOM_N:]
    quote_symbols = {row["vt_symbol"] for row in display_rows}
    quote_symbols.update(row["vt_symbol"] for row in sell_list.iter_rows(named=True))
    quote_cache: dict[str, tuple[datetime | None, float | None, datetime | None]] = {}
    for vt in quote_symbols:
        quote_cache[vt] = load_latest_quote(lab, vt)

    horizon_headers = "  ".join(f"{d}日预期" for d in FORECAST_HORIZONS)
    print(f"\n{'='*108}")
    print(f"  多持有期选股信号 — {latest_date.strftime('%Y-%m-%d')}  (共 {n_total} 只)")
    print(f"  排序依据: {PRIMARY_HORIZON}日预期 | 标签=今日收盘→未来N日收盘累计收益")
    print("  最新价=本地日线最后收盘；更新时间=K线日期 + parquet 拉取时刻")
    print(f"{'='*108}")
    print(
        f"  {'排名':>4s}  {'股票':>12s}  {'名称':>8s}  {horizon_headers}  "
        f"{'信号':>6s}  {'操作':>6s}  {'最新价':>7s}  更新时间"
    )
    print(
        f"  {'-'*4}  {'-'*12}  {'-'*8}  {'  '.join(['-'*7]*len(FORECAST_HORIZONS))}  "
        f"{'-'*6}  {'-'*6}  {'-'*7}  {'-'*16}"
    )

    if show_all:
        for rank, row in enumerate(rows, 1):
            _print_rank_row(rank, row, n_long, n_total, FORECAST_HORIZONS, quote_cache)
    else:
        print(f"  —— 预测最高 Top {DISPLAY_TOP_N} ({PRIMARY_HORIZON}日) ——")
        for rank, row in enumerate(rows[:DISPLAY_TOP_N], 1):
            _print_rank_row(rank, row, n_long, n_total, FORECAST_HORIZONS, quote_cache)

        skipped = n_total - DISPLAY_TOP_N - DISPLAY_BOTTOM_N
        if skipped > 0:
            print(f"  ... ({skipped} 只中间排名省略) ...")

        print(f"  —— 预测最低 Bottom {DISPLAY_BOTTOM_N} ({PRIMARY_HORIZON}日) ——")
        for rank, row in enumerate(rows[-DISPLAY_BOTTOM_N:], n_total - DISPLAY_BOTTOM_N + 1):
            _print_rank_row(rank, row, n_long, n_total, FORECAST_HORIZONS, quote_cache)

    print(f"{'='*108}")
    if len(accounts) > 1:
        labels = "、".join(_account_label(a) for a in accounts)
        print(f"  管仓账户 ({len(accounts)} 个): {labels}")
        print(f"{'='*88}")

    for acc in accounts:
        if len(accounts) > 1:
            print(f"\n{'─'*88}")
            print(f"  【{_account_label(acc)}】")
            print(f"{'─'*88}")
        _print_livermore_for_account(
            account=acc,
            book=books[acc],
            lab=lab,
            latest_date=latest_date,
            top_candidates=top_candidates,
            candidate_set=candidate_set,
            price_cache=price_cache,
            rule_mode=rule_mode,
            dry_run=dry_run,
        )

    print(f"\n  建议回避 Bottom{DISPLAY_BOTTOM_N}（非利弗莫尔强制卖出）:")
    for row in sell_list.iter_rows(named=True):
        detail = " / ".join(
            f"{d}日 {_fmt_ret(row.get(f'ret_{d}d')).strip()}"
            for d in FORECAST_HORIZONS
        )
        px, ts = _fmt_quote(*quote_cache.get(row["vt_symbol"], (None, None, None)))
        print(
            f"    {row['vt_symbol']} ({_stock_name(row['vt_symbol'])})  "
            f"最新价={px}  {ts}  →  {detail}"
        )

    save_cols = ["datetime", "vt_symbol", "predicted_return", "signal"]
    for days in FORECAST_HORIZONS:
        col = f"ret_{days}d"
        if col in result.columns:
            save_cols.append(col)

    if not dry_run:
        signal_save = result.select(save_cols)
        lab.save_signal(f"lgb_pred_{latest_date.strftime('%Y%m%d')}", signal_save)
        print("\n  信号已保存至 AlphaLab")
    else:
        print("\n  [dry-run] 未写入信号文件与持仓快照")
    print("\n  下单后更新持仓并记入历史：")
    for acc in accounts:
        acct_hint = f" --account {acc}" if acc else ""
        label = _account_label(acc)
        print(
            f"    [{label}] .venv/bin/python examples/alpha_a_share/snapshot_positions.py"
            f"{acct_hint} --note \"说明\""
        )
    print(f"{'='*88}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="LightGBM 每日选股预测 + 利弗莫尔管仓")
    parser.add_argument(
        "--account",
        default=None,
        help="仅输出指定账户管仓（默认：全部账户统一列出）",
    )
    parser.add_argument(
        "--rule-mode",
        choices=list(VALID_LIVE_RULE_MODES),
        default=DEFAULT_LIVE_RULE_MODE,
        help="规则模式：shadow=新旧双轨同出(默认) | legacy=仅旧规则 | eq20_add50=仅新规则",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="跳过联网更新日线，直接使用本地数据",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览输出，不写入信号文件或更新持仓快照",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  LightGBM 每日选股预测 (多持有期 + 利弗莫尔管仓)")
    print(f"  规则模式: {args.rule_mode}" + ("  [dry-run]" if args.dry_run else ""))
    if args.account:
        print(f"  账户: {args.account}")
    else:
        print("  账户: 全部")
    print("=" * 60)

    opt_config = load_optimized_config()

    lab = AlphaLab(ALPHA_LAB_PATH)
    vt_symbols = [f"{code}.{exch}" for code, exch, _ in STOCK_LIST]

    if args.skip_download:
        print("跳过联网下载，使用本地日线数据...")
    else:
        print("检查并更新最新行情数据...")
        download_daily_data(lab, STOCK_LIST)

    predict(
        lab,
        vt_symbols,
        opt_config,
        account=args.account,
        rule_mode=args.rule_mode,
        dry_run=args.dry_run,
    )
    print_retrain_warning(opt_config)


if __name__ == "__main__":
    main()
