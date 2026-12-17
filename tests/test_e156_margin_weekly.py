"""実験156（週次の信用残の8列で +10% の lgbm が変わるか。腕 C だけ）の部品。"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "exp"))

import build_dataset as B  # noqa: E402
import e156_margin_weekly as X  # noqa: E402
import features as F  # noqa: E402
import margin_weekly as MW  # noqa: E402


class TestSetup(unittest.TestCase):
    def test_columns_off_is_the_420_and_on_adds_the_8(self):
        self.assertEqual(X.columns("off"), F.columns(F.DEFAULT_PRESET))
        self.assertEqual(len(X.columns("off")), 420)
        self.assertEqual(X.columns("on"), X.columns("off") + list(MW.COLUMNS))
        self.assertEqual(len(X.columns("on")), 428)
        self.assertFalse(set(MW.COLUMNS) & set(X.columns("off")))

    def test_only_arm_c_with_experiment_152_params(self):
        self.assertEqual(X.ARMS, ("C",))
        self.assertTrue(X.FROM_START["C"])
        c = X.params("C")
        self.assertEqual(c["n_estimators"], 500)
        self.assertEqual(c["num_leaves"], 117)
        self.assertAlmostEqual(c["learning_rate"], 0.01377)
        self.assertNotIn("_cv", c)

    def test_windows_and_seeds_are_fixed_before_running(self):
        self.assertEqual(X.VARIANTS, ("off", "on"))
        self.assertEqual(X.SEEDS, (42, 7, 123))
        self.assertEqual(X.SHIFTS, (0, 2, 4))
        self.assertEqual(X.NEW_COLS, list(MW.COLUMNS))


class TestBuildEnv(unittest.TestCase):
    def test_only_the_weekly_flag_differs(self):
        base = {"SWEEP_MARGIN_PL": "turnover", "SWEEP_MARGIN_WEEKLY": "1", "PATH": "/x"}
        on, off = X.build_env(True, base), X.build_env(False, base)
        self.assertEqual(on["SWEEP_MARGIN_WEEKLY"], "1")
        self.assertEqual(off["SWEEP_MARGIN_WEEKLY"], "")
        for e in (on, off):
            self.assertEqual(e["SWEEP_SPLIT_UNITS"], "1")
            self.assertEqual(e["SWEEP_MARGIN_PL"], "")
            self.assertEqual(e["PATH"], "/x")
        self.assertEqual({k for k in on if on[k] != off[k]}, {"SWEEP_MARGIN_WEEKLY"})
        self.assertEqual(base["SWEEP_MARGIN_PL"], "turnover")   # 元の環境は変えない

    def test_build_dataset_reads_the_flags_as_intended(self):
        self.assertTrue(B._flag(X.build_env(True, {})["SWEEP_MARGIN_WEEKLY"]))
        self.assertTrue(B._flag(X.build_env(False, {})["SWEEP_SPLIT_UNITS"]))
        old = os.environ.get("SWEEP_MARGIN_WEEKLY")
        try:
            os.environ["SWEEP_MARGIN_WEEKLY"] = X.build_env(False, {})["SWEEP_MARGIN_WEEKLY"]
            self.assertFalse(B._sweep_override("MARGIN_WEEKLY", False, B._flag))
        finally:
            if old is None:
                os.environ.pop("SWEEP_MARGIN_WEEKLY", None)
            else:
                os.environ["SWEEP_MARGIN_WEEKLY"] = old


def _frame(n=6):
    d = pd.DataFrame({"Code": ["99991", "99992", "99993"] * (n // 3),
                      "Date": pd.to_datetime(["2010-01-05", "2013-01-07", "2019-01-07"] * (n // 3))})
    for c in MW.COLUMNS:
        d[c] = 0.1
    return d


class TestValidity(unittest.TestCase):
    def test_clean_frame_passes_and_counts(self):
        d = _frame()
        d.loc[0, "mrgw_long_mcap"] = 1.5
        d.loc[1, "mrgw_long_chg_1w"] = -1.0          # 全部返済（−100%）はありうる
        d.loc[2, "mrgw_ratio_chg_1w"] = -3.0         # 比の対数は負もありうる
        d.loc[3, "mrgw_short_days"] = np.nan
        r = X.validity(d)
        self.assertEqual(r["mrgw_long_mcap"]["above_1"], 1)
        self.assertEqual(r["mrgw_long_mcap"]["above_1_codes"], 1)
        self.assertEqual(r["mrgw_short_days"]["present"], 5)
        self.assertEqual(r["mrgw_long_chg_1w"]["below_minus_1"], 0)

    def test_stops_on_inf(self):
        d = _frame()
        d.loc[0, "mrgw_short_chg_4w"] = np.inf
        with self.assertRaises(SystemExit):
            X.validity(d)

    def test_stops_on_negative_ratio_of_shares(self):
        for c in X.NONNEG_COLS:
            d = _frame()
            d.loc[2, c] = -0.01
            with self.assertRaises(SystemExit, msg=c):
                X.validity(d)

    def test_stops_below_minus_100_percent(self):
        for c in X.CHANGE_COLS:
            d = _frame()
            d.loc[4, c] = -1.01
            with self.assertRaises(SystemExit, msg=c):
                X.validity(d)


class TestCoverage(unittest.TestCase):
    def test_periods_and_years(self):
        d = _frame()
        d.loc[d["Date"] < X.MARGIN_FROM, list(MW.COLUMNS)] = np.nan
        d.loc[5, "mrgw_long_chg_4w"] = np.nan
        out = X.coverage(d, pd.Timestamp("2018-04-03"))
        before, old, new = (out[k] for k in ("信用残の始まり（2012-02）より前", "昔（2012-02 から A の始まりより前）",
                                             "今（A の始まりから）"))
        self.assertEqual((before["rows"], old["rows"], new["rows"]), (2, 2, 2))
        self.assertEqual(before["mrgw_long_days"], 0.0)
        self.assertEqual(old["mrgw_long_days"], 100.0)
        self.assertEqual(new["mrgw_long_chg_4w"], 50.0)
        self.assertEqual(sorted(out["by_year"]), [2010, 2013, 2019])
        self.assertEqual(out["by_year"][2010]["mrgw_ratio_chg_1w"], 0.0)


class TestDecision(unittest.TestCase):
    def test_pre_registered_reading(self):
        self.assertIn("次の実験を提案", X.decision("上がる"))
        self.assertIn("入れない", X.decision("下がる"))
        self.assertIn("記録だけ", X.decision("変わらない"))


if __name__ == "__main__":
    unittest.main()
