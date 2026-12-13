#!/usr/bin/env python3
"""
実験145（research/exp/e145_lvs_same_day.py）のテスト。重い計算は回さない。

- 選び方を変えてデータセットを作ったあと、本番の既定（extra_features.LVS_SAME_DAY）が元に戻ること
- 腕 A がいまの本番になるよう、既定が asis でなければ作らないこと（本番は 2026-12-14 から max_ratio なので、
  この台本はもう準備で止まる。§118）
- 先に決めた判定（木3モデルのうち2つ以上で、窓の PR-AUC の C−A の z > −2）
- 値の比較（欠測どうしは同じ）・差の集計・保存済みが無いときに計算しないこと

  python3 tests/test_e145_lvs_same_day.py
"""
import os
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import e145_lvs_same_day as E  # noqa: E402
import extra_features as EX  # noqa: E402

warnings.filterwarnings("ignore")
D = pd.Timestamp


class Rule(unittest.TestCase):
    def test_build_with_rule_sets_and_restores(self):
        seen = []
        keep = E.B.build
        before = EX.LVS_SAME_DAY

        def fake(data_dir, out_path):
            seen.append(EX.LVS_SAME_DAY)
            return pd.DataFrame()

        E.B.build = fake
        try:
            E.build_with_rule("max_ratio", "x.parquet")
            E.build_with_rule("asis", "x.parquet")
        finally:
            E.B.build = keep
        self.assertEqual(seen, ["max_ratio", "asis"])
        self.assertEqual(EX.LVS_SAME_DAY, before)

    def test_build_with_rule_restores_on_error(self):
        keep = E.B.build
        before = EX.LVS_SAME_DAY

        def boom(data_dir, out_path):
            raise RuntimeError("x")

        E.B.build = boom
        try:
            with self.assertRaises(RuntimeError):
                E.build_with_rule("asis", "x.parquet")
        finally:
            E.B.build = keep
        self.assertEqual(EX.LVS_SAME_DAY, before)

    def test_unknown_rule_is_rejected(self):
        with self.assertRaises(ValueError):
            E.build_with_rule("latest", "x.parquet")

    def test_prepare_refuses_when_production_is_not_asis(self):
        old_dir, keep = E.OOF_DIR, EX.LVS_SAME_DAY
        with tempfile.TemporaryDirectory() as d:
            E.OOF_DIR = d
            EX.LVS_SAME_DAY = "max_ratio"
            try:
                with self.assertRaises(SystemExit):
                    E.prepare()
            finally:
                E.OOF_DIR, EX.LVS_SAME_DAY = old_dir, keep
            self.assertEqual(os.listdir(d), [])


class Judge(unittest.TestCase):
    @staticmethod
    def stats(**z):
        """z を与えて SE 0.001 の集計を作る（平均 = z × SE）。"""
        return {f"{a}_pr_C-A": {"n": 32, "mean_diff": v * 0.001, "se": 0.001, "wins": 16, "ties": 0}
                for a, v in z.items()}

    def test_two_of_three_trees_above_the_floor_is_not_worse(self):
        v = E.judge(self.stats(lgbm=-0.5, xgb=-2.5, cat=1.0, logit=-5.0), E.ALGOS)
        self.assertTrue(v["complete"])
        self.assertEqual(v["n_ok"], 2)
        self.assertTrue(v["not_worse"])
        self.assertFalse(v["per_model"]["logit"]["ok"])     # 参考。数には入れない

    def test_one_of_three_is_not_enough(self):
        v = E.judge(self.stats(lgbm=-2.1, xgb=-2.5, cat=0.3), E.ALGOS)
        self.assertEqual(v["n_ok"], 1)
        self.assertFalse(v["not_worse"])

    def test_exactly_the_floor_does_not_pass(self):
        v = E.judge(self.stats(lgbm=-2.0, xgb=-2.0, cat=-2.0), E.ALGOS)
        self.assertEqual(v["n_ok"], 0)

    def test_incomplete_is_not_judged(self):
        v = E.judge(self.stats(lgbm=1.0, logit=1.0), ("lgbm", "logit"))
        self.assertFalse(v["complete"])
        self.assertFalse(v["not_worse"])
        self.assertEqual(v["judged"], ["lgbm"])

    def test_zero_se_uses_the_sign(self):
        st = {"lgbm_pr_C-A": {"n": 32, "mean_diff": 0.0, "se": 0.0, "wins": 0, "ties": 32},
              "xgb_pr_C-A": {"n": 32, "mean_diff": -0.001, "se": 0.0, "wins": 0, "ties": 0},
              "cat_pr_C-A": {"n": 32, "mean_diff": 0.0, "se": float("nan"), "wins": 0, "ties": 32}}
        v = E.judge(st, E.ALGOS)
        self.assertEqual([v["per_model"][a]["ok"] for a in ("lgbm", "xgb", "cat")], [True, False, True])
        self.assertTrue(v["not_worse"])


class Helpers(unittest.TestCase):
    def test_same_treats_nan_as_equal(self):
        a = pd.Series([1.0, np.nan, 2.0, np.nan])
        b = pd.Series([1.0, np.nan, 2.5, 3.0])
        self.assertEqual(E.same(a, b).tolist(), [True, True, False, False])
        s = pd.Series(["x", None, "y"])
        t = pd.Series(["x", None, "z"])
        self.assertEqual(E.same(s, t).tolist(), [True, True, False])

    def test_pair_counts_wins_and_ties(self):
        line, st = E.pair("x", np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.2, 0.1]))
        self.assertEqual((st["wins"], st["ties"], st["n"]), (1, 1, 3))
        self.assertAlmostEqual(st["mean_diff"], (0.1 + 0.0 - 0.2) / 3)
        self.assertIn("1/3", line)

    def test_nothing_is_computed_when_not_asked(self):
        old = E.OOF_DIR
        with tempfile.TemporaryDirectory() as d:
            E.OOF_DIR = d
            try:
                fr = pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=10), "label": 0.0})
                stamp = {"built_utc": "x"}
                self.assertIsNone(E.tune("logit", "A", fr, ["a"], D("2020-01-10"), 50, stamp, compute=False))
                self.assertIsNone(E.oof("logit", "A", fr, ["a"], {"C": 1.0}, 0, (42,), compute=False))
                self.assertIsNone(E.run("logit", {"A": fr, "B": fr}, ["a"], D("2020-01-10"), 50, stamp,
                                        [0], compute=False))
                self.assertEqual(os.listdir(d), [])
            finally:
                E.OOF_DIR = old

    def test_short_drops_fixed_keys(self):
        s = E.short({"objective": "binary", "learning_rate": 0.0234567, "num_leaves": 31, "n_jobs": -1})
        self.assertEqual(s, "{learning_rate 0.02346, num_leaves 31}")

    def test_only_lvs_columns_may_change(self):
        self.assertEqual(set(E.LVS_COLS), {"lvs_ratio", "lvs_ratio_chg"})
        self.assertTrue(set(E.LVS_SAME).isdisjoint(E.LVS_COLS))


if __name__ == "__main__":
    unittest.main(verbosity=2)
