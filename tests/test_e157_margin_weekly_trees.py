"""実験157（週次の信用残の8列を +10% の木3本で §7 の判定。xgb・cat は本番の形、3本とも対照 P）の部品。値と銘柄は作り物。"""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "exp"))

import e150_edinet_rest as E150  # noqa: E402
import e156_margin_weekly as E156  # noqa: E402
import e157_margin_weekly_trees as X  # noqa: E402
import features as F  # noqa: E402
import label_specs as LS  # noqa: E402
import margin_weekly as MW  # noqa: E402
import tuning_multi as TM  # noqa: E402


def store_for(cols, model="xgb", n_estimators=None, label=True):
    """本番の multi_params.json の形の作り物（探索の記録）。"""
    cv = {"features_sig": F.signature(cols), "n_features": len(cols),
          "n_estimators": TM.N_ESTIMATORS if n_estimators is None else n_estimators,
          "n_trials": 100, "train_to": "2099-01-01", "mean_pr_auc": 0.3}
    if label:
        cv["label_spec"] = LS.for_model(model)
    return {model: {"params": {"max_depth": 4, "learning_rate": 0.05}, "_cv": cv}}


def fake_frame(n_days=6, per_day=5, seed=0):
    """8列と、入れ替えない列2つの作り物の表（銘柄は 9999x）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2099-01-05", periods=n_days, freq="B"):
        for i in range(per_day):
            rows.append({"Code": f"9999{i}", "Date": d, "label": int(rng.integers(0, 2))})
    fr = pd.DataFrame(rows)
    for c in MW.COLUMNS:
        v = rng.normal(size=len(fr))
        v[rng.random(len(fr)) < 0.2] = np.nan
        fr[c] = v
    return fr


class TestSetup(unittest.TestCase):
    def test_models_arms_and_variants_are_fixed_before_running(self):
        self.assertEqual(X.MODELS, ("lgbm", "xgb", "cat"))
        self.assertEqual(X.ARM, {"lgbm": "C", "xgb": "A", "cat": "A"})
        self.assertEqual(X.VARIANTS, ("off", "on", "perm"))
        self.assertEqual(X.NEW_COLS, list(MW.COLUMNS))
        self.assertEqual(X.columns("off"), E156.columns("off"))
        self.assertEqual(len(X.columns("off")), 420)
        self.assertEqual(X.columns("on"), E156.columns("on"))
        self.assertEqual(X.columns("perm"), X.columns("on"))       # 対照は列有りと同じ428列

    def test_lgbm_keeps_experiment_156_params(self):
        self.assertEqual(X.model_params("lgbm"), E156.params("C"))

    def test_production_params_must_be_tuned_on_the_420(self):
        for m in ("xgb", "cat"):
            ok = store_for(X.columns("off"), m)
            self.assertEqual(X.model_params(m, ok), {"max_depth": 4, "learning_rate": 0.05})
        old = store_for(X.columns("off")[:373], "xgb")              # 12/19 の週次の前（373列で探索）なら止める
        with self.assertRaises(SystemExit) as cm:
            X.model_params("xgb", old)
        self.assertIn("12/19 の週次", str(cm.exception))
        with self.assertRaises(SystemExit):
            X.model_params("cat", store_for(X.columns("off"), "cat", n_estimators=200))   # 本番（12/19 から 500本）と違う本数
        with self.assertRaises(SystemExit):
            X.model_params("cat", store_for(X.columns("off"), "cat", label=False))
        with self.assertRaises(SystemExit):
            X.model_params("xgb", {})
        note = X.params_note("xgb", store_for(X.columns("off"), "xgb"))
        self.assertIn("列 420", note)
        self.assertIn("試行 100", note)


class TestPermutedControl(unittest.TestCase):
    def test_only_the_8_move_within_each_day(self):
        fr = fake_frame()
        fr["keep_a"] = np.arange(len(fr), dtype=float)
        pf = X.perm_frame(fr)
        self.assertTrue(fr[["Code", "Date", "label", "keep_a"]].equals(pf[["Code", "Date", "label", "keep_a"]]))
        for c in MW.COLUMNS:
            for d, g in fr.groupby("Date"):
                a = sorted(g[c].dropna().tolist())
                b = sorted(pf.loc[pf["Date"] == d, c].dropna().tolist())
                self.assertEqual(a, b)
        self.assertFalse(fr[list(MW.COLUMNS)].equals(pf[list(MW.COLUMNS)]))

    def test_check_counts_moved_rows_and_stops_on_other_changes(self):
        fr = fake_frame()
        fr["keep_a"] = np.arange(len(fr), dtype=float)
        fr["keep_b"] = np.nan                                           # 欠測どうしは同じと数える
        base = ["keep_a", "keep_b"]
        pf = X.perm_frame(fr)
        chk = X.check_perm(fr, pf, base)
        self.assertEqual(chk["rows"], len(fr))
        self.assertGreater(chk["moved_rows"], 0)
        self.assertLessEqual(chk["moved_rows"], len(fr))
        self.assertEqual(X.check_perm(fr, fr.copy(), base)["moved_rows"], 0)
        bad = pf.copy()
        bad.loc[0, "keep_a"] = -1.0                                     # 入れ替えない列が変わった
        with self.assertRaises(SystemExit):
            X.check_perm(fr, bad, base)
        moved = pf.copy()
        moved.loc[0, MW.COLUMNS[0]] = 123.0                             # 入れ替え以外で8列の値が変わった
        with self.assertRaises(SystemExit):
            X.check_perm(fr, moved, base)
        rows = pf.copy()
        rows.loc[0, "label"] = 1 - rows.loc[0, "label"]                 # 行（ラベル）が違う
        with self.assertRaises(SystemExit):
            X.check_perm(fr, rows, base)


class TestDecision(unittest.TestCase):
    def test_section7_per_model_is_the_experiment_150_rule(self):
        self.assertIs(X.E150.judge7, E150.judge7)
        d_on = np.array([0.01] * 17 + [-0.001] * 16)
        self.assertTrue(E150.judge7(d_on, np.zeros(33))["pass"])
        self.assertFalse(E150.judge7(d_on, np.full(33, 0.01))["pass"])   # 対照の方が上がるなら満たさない
        self.assertFalse(E150.judge7(np.array([0.01] * 16 + [-0.001] * 17), np.zeros(33))["pass"])  # 過半でない

    def test_two_of_three_trees(self):
        self.assertIn("本番の案を出す", X.decision(3))
        self.assertIn("本番の案を出す", X.decision(2))
        self.assertIn("入れない", X.decision(1))
        self.assertIn("入れない", X.decision(0))


class TestHook(unittest.TestCase):
    def test_e156_main_with_e157_runs_experiment_157_on_the_same_table(self):
        frame = pd.DataFrame({"Code": ["99990"], "Date": [pd.Timestamp("2099-01-05")], "label": [0]})
        stamp = {"a_start": "2099-01-05"}
        with mock.patch.object(E156, "prepare", return_value=(frame, stamp)) as prep, \
                mock.patch.object(X, "run", return_value=0) as run:
            with redirect_stdout(io.StringIO()) as out:
                rc = E156.main(["--e157", "--shifts", "0", "--seeds", "42", "--budget", "5"])
        self.assertEqual(rc, 0)
        prep.assert_called_once_with(False)
        args = run.call_args[0]
        self.assertIs(args[0], frame)
        self.assertEqual((list(args[2]), list(args[3]), args[4]), ([0], [42], 5.0))
        self.assertIn("実験157", out.getvalue())
        self.assertNotIn("実験156 週次", out.getvalue())

    def test_lgbm_off_and_on_reuse_experiment_156_units(self):
        with mock.patch.object(E156, "oof_unit", return_value="e156") as u:
            got = X.oof_unit("lgbm", "on", "frame", {"x": 1}, 2, 7, "plan", "2099-01-05", compute=False)
        self.assertEqual(got, "e156")
        u.assert_called_once_with("C", "on", "frame", {"x": 1}, 2, 7, "plan", "2099-01-05", compute=False)


if __name__ == "__main__":
    unittest.main()
