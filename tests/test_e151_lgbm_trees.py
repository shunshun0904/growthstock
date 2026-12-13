"""実験151 の台本（research/exp/e151_lgbm_trees.py）の設定・探索の呼び方・判定のテスト。値は合成。重い探索は回さない。"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import e151_lgbm_trees as E  # noqa: E402


def T(s):
    return pd.Timestamp(s)


class 決めた条件(unittest.TestCase):
    def test_本数_試行数_学習率(self):
        # 運用者の選択（2026-12-13）: 500本・100試行・学習率 0.002〜0.12。A は今の週次と同じ（200本・50試行・0.01〜0.2）
        self.assertEqual(E.TREES, {"A": 200, "B": 500})
        self.assertEqual(E.TRIALS, {"A": 50, "B": 100})
        self.assertEqual(E.lr_bounds("A"), (0.01, 0.2))
        self.assertEqual(E.lr_bounds("B"), (0.002, 0.12))
        self.assertEqual(E.E150.ED_LAG_DAYS, 125)

    def test_保存の鍵は条件で変わる(self):
        stamp = {"built_utc": "2026-12-14 00:00 UTC", "features_sig": "abc"}
        ka, kb = E.tune_key("A", T("2025-10-14"), stamp), E.tune_key("B", T("2025-10-14"), stamp)
        self.assertNotEqual(ka, kb)
        self.assertEqual(kb["trees"], 500)
        self.assertEqual(kb["lr"], [0.002, 0.12])


class 探索の呼び方(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.keep = (E.CACHE, E.tuning.tune, E.tuning.LAST_CV)
        E.CACHE = self.dir
        self.calls = []

        def fake(df, cols, **kw):
            self.calls.append(kw)
            E.tuning.LAST_CV = {"mean_pr_auc": 0.3, "std": 0.01, "mean_roc_auc": 0.6}
            return {"objective": "binary", "n_estimators": kw["n_estimators"], "learning_rate": 0.01,
                    "num_leaves": 31}

        E.tuning.tune = fake
        d = pd.bdate_range("2018-01-01", periods=60)
        self.frame = pd.DataFrame({"Date": d, "Code": "A", "label": np.arange(60) % 2, "f1": 0.0})
        self.stamp = {"built_utc": "2026-12-14 00:00 UTC", "features_sig": "abc"}

    def tearDown(self):
        E.CACHE, E.tuning.tune, E.tuning.LAST_CV = self.keep
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_本数と学習率の範囲を渡して保存し_同じ条件なら読み直す(self):
        rec = E.tune_arm("B", self.frame, ["f1"], T("2018-02-15"), self.stamp)
        kw = self.calls[-1]
        self.assertEqual((kw["n_estimators"], kw["n_trials"], kw["lr_bounds"]), (500, 100, (0.002, 0.12)))
        self.assertEqual(kw["scheme"], E.tuning.PRODUCTION_CV)
        self.assertEqual(rec["params"]["n_estimators"], 500)
        with open(os.path.join(self.dir, "params_B.json"), encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["_key"]["trials"], 100)
        E.tune_arm("B", self.frame, ["f1"], T("2018-02-15"), self.stamp)
        self.assertEqual(len(self.calls), 1)                 # 同じ条件なら探索し直さない
        E.TRIALS["B"] = 99
        try:
            self.assertIsNone(E.tune_arm("B", self.frame, ["f1"], T("2018-02-15"), self.stamp, compute=False))
        finally:
            E.TRIALS["B"] = 100

    def test_探索に使う行はホールドアウトより前でラベルのある行(self):
        f = self.frame.copy()
        f.loc[3, "label"] = np.nan
        seen = {}
        keep = E.tuning.tune

        def spy(df, cols, **kw):
            seen["n"] = len(df)
            seen["max"] = df["Date"].max()
            return keep(df, cols, **kw)

        E.tuning.tune = spy
        try:
            E.tune_arm("A", f, ["f1"], T("2018-01-31"), self.stamp)
        finally:
            E.tuning.tune = keep
        self.assertLessEqual(seen["max"], T("2018-01-31"))
        self.assertEqual(seen["n"], int(((f["Date"] <= T("2018-01-31")) & f["label"].notna()).sum()))

    def test_本数が違う結果は止める(self):
        def bad(df, cols, **kw):
            E.tuning.LAST_CV = {"mean_pr_auc": 0.3, "std": 0.01, "mean_roc_auc": 0.6}
            return {"n_estimators": 200}

        E.tuning.tune = bad
        with self.assertRaises(SystemExit):
            E.tune_arm("B", self.frame, ["f1"], T("2018-02-15"), self.stamp)


class 判定(unittest.TestCase):
    def test_平均が正で過半なら上がる(self):
        j = E.judge_up(np.array([0.002, 0.001, -0.001, 0.003, 0.0005]))
        self.assertTrue(j["positive"] and j["majority"] and j["up"])
        self.assertEqual((j["wins"], j["need"]), (4, 3))

    def test_平均が正でも過半でなければ上がらない(self):
        j = E.judge_up(np.array([0.01, -0.001, -0.001, -0.001, 0.0]))
        self.assertTrue(j["positive"])
        self.assertFalse(j["majority"] or j["up"])
        self.assertEqual(j["ties"], 1)

    def test_平均が負なら上がらない(self):
        j = E.judge_up(np.array([0.001, 0.001, 0.001, -0.01]))
        self.assertTrue(j["majority"])
        self.assertFalse(j["positive"] or j["up"])


class 表(unittest.TestCase):
    def test_47列を125日遅らせて足す_行は変えない(self):
        rows = []
        for fy, sub in ((2022, "2022-06-24 15:00"), (2023, "2023-06-23 15:00")):
            rows.append({"jq_code": "10000", "edinet_code": "E10000", "fiscal_year": fy, "doc_id": f"S{fy}",
                         "revenue": 100.0 + fy - 2022, "operating_income": 10.0, "net_income": 5.0, "adjusted_eps": 1.0,
                         "total_assets": 1000.0, "total_liabilities": 400.0, "net_assets": 600.0, "cash": 100.0,
                         "num_employees": 50, "accounting_standard": "JP", "basis": "consolidated", "submit_date": sub})
        base = pd.DataFrame({"Date": pd.to_datetime(["2023-07-01", "2023-11-01"]), "Code": "10000", "market_cap": 100.0,
                             "label": [0, 1]})
        out, cols, info = E.build_frame(base, pd.DataFrame(rows))
        self.assertEqual(len(cols), len(E.E146.columns()) + 47)
        self.assertEqual(cols[-47:], E.E150.ed_columns())
        self.assertTrue(out[["Date", "Code", "label"]].equals(base[["Date", "Code", "label"]]))
        self.assertEqual((info["covered"], info["lag_days"]), (2, 125))
        # 2023-07-01 は前の年度（2022）、2023-11-01 は新しい年度（2023）の売上の伸び（提出から125日後）
        y = out["ed_revenue_yoy1"].to_numpy()
        self.assertTrue(np.isnan(y[0]) or y[0] != y[1])


class 窓(unittest.TestCase):
    def setUp(self):
        self.keep = E.E146.MIN_WINDOW_ROWS
        E.E146.MIN_WINDOW_ROWS = 1

    def tearDown(self):
        E.E146.MIN_WINDOW_ROWS = self.keep

    @staticmethod
    def oof(shift, n=40):
        rng = np.random.default_rng(1)
        y = np.tile([0, 1], n // 2)
        return pd.DataFrame({"Date": pd.to_datetime(["2024-01-04"] * n), "Code": [f"C{i}" for i in range(n)],
                             "fold": np.repeat([1, 2], n // 2), "label": y,
                             "score": y * 0.5 + rng.normal(scale=0.5, size=n) + shift})

    def test_腕ごとの窓と_行が違えば止める(self):
        o = {(arm, sh): [self.oof(0.0), self.oof(0.0)] for arm in E.ARMS for sh in (0, 2)}
        w = E.window_table(o, (0, 2))
        self.assertEqual(len(w), 4)
        self.assertTrue((w["A"] == w["B"]).all())
        bad = self.oof(0.0)
        bad.loc[0, "Code"] = "X"
        o[("B", 2)] = [bad]
        with self.assertRaises(SystemExit):
            E.window_table(o, (0, 2))


if __name__ == "__main__":
    unittest.main()
