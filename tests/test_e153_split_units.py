"""実験153（株式分割の単位の直しで +10% の lgbm が変わるか）の部品。"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "exp"))

import e153_split_units as X  # noqa: E402
import features as F  # noqa: E402


class TestSetup(unittest.TestCase):
    def test_columns_are_the_420_of_the_weekly(self):
        self.assertEqual(X.columns(), F.columns(F.EDINET_PRESET))       # 回した時点の420列（2026-12-19 から本番は428列。§133-1）
        self.assertEqual(len(X.columns()), 420)

    def test_params_keep_experiment_152(self):
        a, c = X.params("A"), X.params("C")
        self.assertEqual(a["n_estimators"], 200)
        self.assertEqual(c["n_estimators"], 500)
        self.assertEqual(a["num_leaves"], 67)
        self.assertEqual(c["num_leaves"], 117)
        self.assertAlmostEqual(c["learning_rate"], 0.01377)
        self.assertNotIn("_cv", a)

    def test_arms_and_judge_are_fixed_before_running(self):
        self.assertEqual(X.ARMS, ("A", "C"))
        self.assertEqual(X.VARIANTS, ("off", "on"))
        self.assertEqual(X.SEEDS, (42, 7, 123))
        self.assertEqual(X.SHIFTS, (0, 2, 4))
        self.assertFalse(X.FROM_START["A"])
        self.assertTrue(X.FROM_START["C"])


class TestExpectedChange(unittest.TestCase):
    def test_columns_built_from_shares_or_per_share_values(self):
        for c in ("log_market_cap", "log_market_cap_r", "earnings_yield", "book_yield", "div_yield", "eps_growth_q0",
                  "eps_growth_sym_chg_3q_r", "tv_book_yield", "missing_tv_ri", "bps_yoy", "shares_yoy_p1",
                  "ed_buyback_yield", "ed_fcf_yield", "xh_net_mc", "peg"):
            self.assertTrue(X.expected_change(c), c)

    def test_other_columns_must_not_change(self):
        for c in ("tx_rsi_14", "inv_foreign", "ed_revenue_yoy1", "sales_growth_q0", "ROE_q0", "r_high", "label",
                  "short_ratio", "lvs_ratio", "ret_20d"):
            self.assertFalse(X.expected_change(c), c)

    def test_change_report_stops_on_an_unexpected_column(self):
        d = pd.DataFrame({"Date": pd.to_datetime(["2015-01-05", "2020-01-06"]), "book_yield": [1.0, 2.0],
                          "tx_rsi_14": [50.0, 60.0]})
        on = d.copy()
        on.loc[1, "book_yield"] = 1.0
        rows = X.change_report(d, on, ["book_yield", "tx_rsi_14"], pd.Timestamp("2018-04-03"))
        self.assertEqual(rows, {"book_yield": {"old": 0, "recent": 1}})
        on.loc[0, "tx_rsi_14"] = 51.0
        with self.assertRaises(SystemExit):
            X.change_report(d, on, ["book_yield", "tx_rsi_14"], pd.Timestamp("2018-04-03"))


class TestHelpers(unittest.TestCase):
    def test_same_values_counts_missing_as_same(self):
        out = X.same_values(pd.Series([1.0, np.nan, 2.0, np.nan]), pd.Series([1.0, np.nan, 2.5, 0.0]))
        self.assertEqual(out.tolist(), [True, True, False, False])

    def test_split_ratio_off(self):
        out = X.split_ratio_off(np.array([2.0, 0.5, 1.01, 100.5, 3.03, 1.5, np.nan]))
        self.assertEqual(out.tolist(), [True, True, False, True, True, False, False])

    def test_verdict(self):
        self.assertEqual(X.verdict(np.r_[np.full(20, 0.01), np.full(13, -0.005)])["verdict"], "上がる")
        self.assertEqual(X.verdict(-np.r_[np.full(20, 0.01), np.full(13, -0.005)])["verdict"], "下がる")
        self.assertEqual(X.verdict(np.r_[np.full(16, 0.01), np.full(17, -0.001)])["verdict"], "変わらない")
        self.assertEqual(X.verdict(np.zeros(33))["verdict"], "変わらない")


if __name__ == "__main__":
    unittest.main()
