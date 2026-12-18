"""実験158（週次の信用残の8列・第2版。+10% の木3本を §7 で判定。xgb・cat は420列で探索し直す）の部品。値と銘柄は作り物（9999x）。"""
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "exp"))

import build_dataset as B  # noqa: E402
import e150_edinet_rest as E150  # noqa: E402
import e158_margin_weekly_v2 as X  # noqa: E402
import features as F  # noqa: E402
import label_specs as LS  # noqa: E402
import margin_weekly as MW  # noqa: E402
import tune_budget as TB  # noqa: E402
import tuning_multi as TM  # noqa: E402


class TestSetup(unittest.TestCase):
    def test_columns_are_the_420_and_the_8_of_version_2(self):
        self.assertEqual(X.columns("off"), F.columns(F.EDINET_PRESET))   # 回した時点の420列
        self.assertEqual(X.columns("on"), F.columns(F.DEFAULT_PRESET))   # 列有りは 2026-12-19 の週次からの本番の428列と同じ並び
        self.assertEqual(len(X.columns("off")), 420)
        self.assertEqual(X.columns("on"), X.columns("off") + list(MW.COLUMNS_V2))
        self.assertEqual(X.columns("perm"), X.columns("on"))
        self.assertEqual(X.NEW_COLS, list(MW.COLUMNS_V2))
        self.assertEqual(set(X.LEVEL_COLS) | set(X.SYM_COLS) | set(X.SHARE_COLS), set(X.NEW_COLS))

    def test_design_is_fixed_before_running(self):
        self.assertEqual(X.MODELS, ("lgbm", "xgb", "cat"))
        self.assertEqual(X.ARM, {"lgbm": "C", "xgb": "A", "cat": "A"})
        self.assertEqual(X.TUNE_MODELS, ("xgb", "cat"))
        self.assertEqual(X.VARIANTS, ("off", "on", "perm"))
        self.assertEqual((X.SEEDS, X.SHIFTS), ((42, 7, 123), (0, 2, 4)))
        self.assertEqual(X.VERSION, 2)
        c = X.lgbm_params()
        self.assertEqual((c["n_estimators"], c["num_leaves"]), (500, 117))
        self.assertNotIn("_cv", c)

    def test_build_env_differs_only_in_the_weekly_flag_and_reads_as_version_2(self):
        base = {"SWEEP_MARGIN_PL": "turnover", "SWEEP_MARGIN_WEEKLY": "1", "PATH": "/x"}
        on, off = X.build_env(True, base), X.build_env(False, base)
        self.assertEqual((on["SWEEP_MARGIN_WEEKLY"], off["SWEEP_MARGIN_WEEKLY"]), ("2", "0"))   # 本番の既定が 2 なので 0 を明示
        self.assertEqual({k for k in on if on[k] != off[k]}, {"SWEEP_MARGIN_WEEKLY"})
        self.assertEqual((on["SWEEP_SPLIT_UNITS"], on["SWEEP_MARGIN_PL"]), ("1", ""))
        self.assertEqual(B._margin_weekly(on["SWEEP_MARGIN_WEEKLY"]), 2)
        self.assertEqual(B._margin_weekly(off["SWEEP_MARGIN_WEEKLY"]), 0)
        self.assertEqual(base["SWEEP_MARGIN_WEEKLY"], "1")                 # 元の環境は変えない


def _frame():
    d = pd.DataFrame({"Code": ["99991", "99992", "99993"] * 2,
                      "Date": pd.to_datetime(["2010-01-05", "2013-01-07", "2019-01-07"] * 2)})
    for c in MW.COLUMNS_V2:
        d[c] = 0.1
    return d


class TestValidity(unittest.TestCase):
    def test_clean_frame_passes_and_counts_edges(self):
        d = _frame()
        d.loc[0, "mrgw_short_sym_1w"] = 2.0
        d.loc[1, "mrgw_short_sym_1w"] = -2.0
        d.loc[2, "mrgw_sshare_chg_1w"] = 0.0
        d.loc[3, "mrgw_long_mcap"] = 1.5
        with mock.patch("sys.stdout"):
            v = X.validity(d)
        self.assertEqual((v["mrgw_short_sym_1w"]["plus_edge"], v["mrgw_short_sym_1w"]["minus_edge"]), (1, 1))
        self.assertEqual(v["mrgw_sshare_chg_1w"]["zero"], 1)
        self.assertEqual(v["mrgw_long_mcap"]["above_1"], 1)               # 時価総額を超える行は止めずに数える

    def test_stops_on_inf_negative_level_and_out_of_range(self):
        for col, val in (("mrgw_long_sym_1w", np.inf), ("mrgw_short_days", -0.1), ("mrgw_long_sym_4w", 2.5),
                         ("mrgw_short_sym_4w", -2.01), ("mrgw_sshare_chg_1w", 1.2)):
            d = _frame()
            d.loc[0, col] = val
            with mock.patch("sys.stdout"), self.assertRaises(SystemExit):
                X.validity(d)


class TestCoverage(unittest.TestCase):
    def test_periods_and_years(self):
        d = _frame()
        d.loc[d["Date"] < X.MARGIN_FROM, list(MW.COLUMNS_V2)] = np.nan
        with mock.patch("sys.stdout"):
            cov = X.coverage(d, pd.Timestamp("2018-04-02"))
        self.assertEqual(cov["信用残の始まり（2012-02）より前"]["rows"], 2)
        self.assertEqual(cov["信用残の始まり（2012-02）より前"]["mrgw_long_sym_1w"], 0.0)
        self.assertEqual(cov["今（A の始まりから）"]["mrgw_sshare_chg_1w"], 100.0)
        self.assertEqual(sorted(cov["by_year"]), [2010, 2013, 2019])


class TestTuning(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cache = mock.patch.object(X, "CACHE", self.tmp)
        self.cache.start()
        self.db = TM.STUDY_DB

    def tearDown(self):
        self.cache.stop()
        TM.STUDY_DB = self.db
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tune_frame_is_a_period_before_the_holdout_with_labels(self):
        days = pd.bdate_range("2016-01-04", "2026-12-31")
        fr = pd.DataFrame({"Date": days, "label": 1.0})
        fr.loc[5, "label"] = np.nan
        sub = X.tune_frame(fr, pd.Timestamp("2018-04-02"))
        self.assertEqual(sub["Date"].min(), pd.Timestamp("2018-04-02"))
        self.assertLess(sub["Date"].max(), pd.Timestamp("2025-12-31"))   # 12か月のホールドアウトと 20日の空けより手前
        self.assertTrue(sub["label"].notna().all())

    def _rec(self, m):
        cols = X.columns("off")
        return {"params": {"max_depth": 3}, "_cv": {"features_sig": F.signature(cols), "n_features": len(cols),
                                                   "n_estimators": TM.N_ESTIMATORS, "label_spec": LS.for_model(m),
                                                   "mean_pr_auc": 0.3, "std": 0.01, "n_trials": TB.FULL_TRIALS,
                                                   "train_rows": 10, "train_to": "2099-01-01"}}

    def test_tunes_on_the_420_with_100_trials_and_resumes(self):
        days = pd.bdate_range("2016-01-04", "2026-12-31")
        fr = pd.DataFrame({"Date": days, "label": 1.0})
        calls = []

        def fake(m, df, cols, n_trials, label_spec, warm):
            calls.append((m, len(cols), n_trials, warm, TM.STUDY_DB))
            return self._rec(m)

        with mock.patch.object(TM, "tune", side_effect=fake), mock.patch("sys.stdout"):
            got = X.tune(fr, pd.Timestamp("2018-04-02"), 270.0, lambda: 0.0)
            again = X.tune(fr, pd.Timestamp("2018-04-02"), 270.0, lambda: 0.0)
        self.assertEqual([c[0] for c in calls], ["xgb", "cat"])            # 2回目は置いた結果を読むだけ
        self.assertTrue(all(c[1] == 420 and c[2] == TB.FULL_TRIALS and c[3] is None for c in calls))
        self.assertTrue(all(c[4].startswith(self.tmp) for c in calls))     # 探索の記録は実験の置き場（本番の DB を触らない）
        self.assertEqual(got, again)
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "params_xgb.json")))

    def test_does_not_start_a_search_that_cannot_finish(self):
        fr = pd.DataFrame({"Date": pd.bdate_range("2016-01-04", "2026-12-31"), "label": 1.0})
        with mock.patch.object(TM, "tune") as t, mock.patch("sys.stdout"):
            self.assertIsNone(X.tune(fr, pd.Timestamp("2018-04-02"), 270.0, lambda: 270.0 - X.TUNE_EST_MIN["xgb"] + 1))
        t.assert_not_called()

    def test_model_params_check_the_420_tuning(self):
        self.assertEqual(X.model_params("lgbm", {}), X.lgbm_params())
        self.assertEqual(X.model_params("xgb", {"xgb": self._rec("xgb")}), {"max_depth": 3})
        bad = self._rec("cat")
        bad["_cv"]["features_sig"] = "other"
        with self.assertRaises(SystemExit):
            X.model_params("cat", {"cat": bad})


class TestPermutedControl(unittest.TestCase):
    def test_only_the_8_move_within_each_day_and_other_changes_stop(self):
        rng = np.random.default_rng(0)
        rows = [{"Code": f"9999{i}", "Date": d, "label": int(rng.integers(0, 2))}
                for d in pd.date_range("2099-01-05", periods=6, freq="B") for i in range(5)]
        fr = pd.DataFrame(rows)
        for c in MW.COLUMNS_V2:
            fr[c] = rng.normal(size=len(fr))
        fr["keep_a"] = np.arange(len(fr), dtype=float)
        pf = X.perm_frame(fr)
        chk = X.check_perm(fr, pf, ["keep_a"])
        self.assertGreater(chk["moved_rows"], 0)
        self.assertTrue(fr[["Code", "Date", "label", "keep_a"]].equals(pf[["Code", "Date", "label", "keep_a"]]))
        bad = pf.copy()
        bad.loc[0, "keep_a"] = -1.0
        with self.assertRaises(SystemExit):
            X.check_perm(fr, bad, ["keep_a"])
        moved = pf.copy()
        moved.loc[0, MW.COLUMNS_V2[3]] = 123.0
        with self.assertRaises(SystemExit):
            X.check_perm(fr, moved, ["keep_a"])


class TestDecision(unittest.TestCase):
    def test_section7_two_of_three(self):
        self.assertIs(X.E150.judge7, E150.judge7)
        self.assertIn("本番の案を出す", X.decision(2))
        self.assertIn("本番の案を出す", X.decision(3))
        self.assertIn("入れない", X.decision(1))
        self.assertIn("入れない", X.decision(0))

    def test_oof_unit_reads_cached_and_does_not_compute_when_told(self):
        tmp = tempfile.mkdtemp()
        try:
            with mock.patch.object(X, "CACHE", tmp):
                self.assertIsNone(X.oof_unit("xgb", "on", pd.DataFrame({"Date": []}), {"a": 1}, 0, 42, None, "2099-01-01",
                                             compute=False))
                f = os.path.join(tmp, f"oof_xgb_A_on_{X.E146.sha({'a': 1})}_sh0_s42.parquet")
                pd.DataFrame({"Code": ["99990"], "Date": [pd.Timestamp("2099-01-05")], "label": [1], "score": [0.5],
                              "fold": [0]}).to_parquet(f, index=False)
                got = X.oof_unit("xgb", "on", None, {"a": 1}, 0, 42, None, "2099-01-01", compute=False)
            self.assertEqual(len(got), 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
