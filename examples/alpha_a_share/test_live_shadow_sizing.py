"""单元测试：实盘影子模式 eq20_add50 + 6%止损 规则。"""

from __future__ import annotations

import os
import sys
import unittest

EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(EXAMPLE_DIR))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
if EXAMPLE_DIR not in sys.path:
    sys.path.insert(0, EXAMPLE_DIR)

from livermore_rules import (  # noqa: E402
    choose_shadow_lot_shares,
    classify_existing_position_sizing,
    estimate_buy_cash_required,
    evaluate_shadow_held_action,
    format_intraday_stop_advice,
    plan_shadow_add,
    plan_shadow_entry,
)


class TestLiveShadowSizing(unittest.TestCase):
    def test_lot_rounding_and_cap(self) -> None:
        # 6700 示例权益 ¥45,499 -> 首仓目标 ¥9,099.8，上限 ¥10,919.76
        sh, notional, reason = choose_shadow_lot_shares(10.0, 45499 * 0.20)
        self.assertEqual(sh, 900)
        self.assertAlmostEqual(notional, 9000.0)
        self.assertEqual(reason, "")

        # 8149 示例权益 ¥61,938 -> 首仓目标 ¥12,387.6，上限 ¥14,865.12
        sh8149, _, reason8149 = choose_shadow_lot_shares(10.0, 61938 * 0.20)
        self.assertEqual(sh8149, 1200)
        self.assertEqual(reason8149, "")

        # 等距取较小手数：target=10000, price=40 -> 200(8000) vs 300(12000)
        sh_tie, _, _ = choose_shadow_lot_shares(40.0, 10000.0)
        self.assertEqual(sh_tie, 200)

        # 最接近且不超 1.2x：target=10000, price=35 -> 300(10500) vs 200(7000)
        sh_close, _, _ = choose_shadow_lot_shares(35.0, 10000.0)
        self.assertEqual(sh_close, 300)

        # 一手超 1.2x 上限 -> 跳过并明确提示
        sh_over, _, msg = choose_shadow_lot_shares(150.0, 10000.0)
        self.assertEqual(sh_over, 0)
        self.assertIn("超过上限", msg)
        self.assertIn("跳过", msg)

    def test_add_skip_on_insufficient_cash_and_retry(self) -> None:
        pos = {
            "shares": 1000,
            "cost": 10.0,
            "high": 11.2,
            "last_buy": 10.0,
            "first_entry_price": 10.0,
            "first_notional": 10000.0,
            "stage": 1,
            "halved": False,
        }
        # 现金不足 -> 跳过，stage 保持 1
        p_skip = plan_shadow_add(pos=pos, equity=50000.0, remaining_cash=2000.0, price=11.0)
        self.assertTrue(p_skip["triggered"])
        self.assertTrue(p_skip["skipped"])
        self.assertEqual(p_skip["next_stage"], 1)
        self.assertIn("stage保持1", p_skip["status"])

        # 后续现金足够且仍满足触发 -> 重试加仓成功，stage=2
        p_ok = plan_shadow_add(pos=pos, equity=50000.0, remaining_cash=10000.0, price=11.0)
        self.assertTrue(p_ok["triggered"])
        self.assertFalse(p_ok["skipped"])
        self.assertEqual(p_ok["shares"], 500)  # target=5000, 500*11=5500 <= 6000
        self.assertEqual(p_ok["next_stage"], 2)
        self.assertAlmostEqual(
            p_ok["new_remaining_cash"],
            10000.0 - estimate_buy_cash_required(500, 11.0),
            places=2,
        )

    def test_same_day_multiple_plans_deduct_cash(self) -> None:
        equity = 50000.0
        cash = 15000.0
        p1 = plan_shadow_entry(equity=equity, remaining_cash=cash, price=10.0, slots_left=3)
        self.assertFalse(p1["skipped"])
        self.assertEqual(p1["shares"], 1000)

        p2 = plan_shadow_entry(
            equity=equity,
            remaining_cash=p1["new_remaining_cash"],
            price=10.0,
            slots_left=2,
        )
        self.assertTrue(p2["skipped"])
        self.assertEqual(p2["status"], "现金不足跳过")
        self.assertLessEqual(p1["est_cash"] + p2["shares"] * 10.0, cash)

    def test_weighted_cost_stop_loss_and_overweight_no_auto_sell(self) -> None:
        pos = {
            "shares": 1000,
            "cost": 20.0,
            "high": 20.5,
            "last_buy": 20.0,
            "last_buy_date": "2026-12-30",
            "first_entry_price": 20.0,
            "first_notional": 20000.0,
            "stage": 1,
            "halved": False,
        }
        # 超配但未触发止损 -> 标注超配，不自动建议卖出
        sz_label, sz_note = classify_existing_position_sizing(pos, 20.0, 50000.0)
        self.assertEqual(sz_label, "存量仓位超配")
        self.assertIn("不因超配自动建议卖出", sz_note)
        action, _, _ = evaluate_shadow_held_action(pos, 19.5, 20.5, True)
        self.assertEqual(action, "持有")

        # 触发 6% 止损（18.80）
        action_sl, _, _ = evaluate_shadow_held_action(pos, 18.80, 20.5, True)
        self.assertEqual(action_sl, "止损清仓")

        stop_msg = format_intraday_stop_advice(20.0, last_buy_date="2026-12-30", today_str="2026-12-30")
        self.assertIn("18.80", stop_msg)
        self.assertIn("T+1", stop_msg)
        self.assertIn("跌停", stop_msg)
        self.assertIn("滑点", stop_msg)
        self.assertIn("不自动下单", stop_msg)

    def test_stage_add_only_once(self) -> None:
        pos_stage2 = {
            "shares": 1500,
            "cost": 10.33,
            "high": 12.5,
            "last_buy": 11.0,
            "first_entry_price": 10.0,
            "first_notional": 10000.0,
            "stage": 2,
            "halved": False,
        }
        p2 = plan_shadow_add(pos=pos_stage2, equity=60000.0, remaining_cash=20000.0, price=13.0)
        self.assertFalse(p2["eligible"])
        self.assertTrue(p2["skipped"])

        pos_halved = {**pos_stage2, "stage": 1, "halved": True}
        ph = plan_shadow_add(pos=pos_halved, equity=60000.0, remaining_cash=20000.0, price=13.0)
        self.assertFalse(ph["eligible"])
        self.assertTrue(ph["skipped"])

    def test_missing_first_notional_not_guessed(self) -> None:
        pos = {
            "shares": 400,
            "cost": 52.144,
            "high": 59.74,
            "last_buy": 51.05,
            "stage": 1,
            "halved": False,
        }
        p = plan_shadow_add(pos=pos, equity=45499.0, remaining_cash=11331.29, price=58.0)
        self.assertTrue(p["missing_first_notional"])
        self.assertEqual(p["shares"], 0)
        self.assertEqual(p["status"], "缺首仓金额，需人工确认")
        self.assertIn("equity_10pct", p["conservative_estimates"])
        self.assertIn("cost_cap_50pct", p["conservative_estimates"])

    def test_two_accounts_isolated_cash(self) -> None:
        acc_6700_cash = 11331.29
        acc_8149_cash = 14922.24
        p_6700 = plan_shadow_entry(equity=45499.0, remaining_cash=acc_6700_cash, price=10.0, slots_left=3)
        p_8149 = plan_shadow_entry(equity=61938.0, remaining_cash=acc_8149_cash, price=10.0, slots_left=2)
        self.assertEqual(p_6700["shares"], 900)
        self.assertEqual(p_8149["shares"], 1200)
        self.assertAlmostEqual(
            p_6700["new_remaining_cash"],
            acc_6700_cash - estimate_buy_cash_required(900, 10.0),
            places=2,
        )
        self.assertAlmostEqual(
            p_8149["new_remaining_cash"],
            acc_8149_cash - estimate_buy_cash_required(1200, 10.0),
            places=2,
        )
        # 6700 扣除后不影响 8149 现金
        self.assertGreater(p_8149["new_remaining_cash"], p_6700["new_remaining_cash"])


if __name__ == "__main__":
    unittest.main()
