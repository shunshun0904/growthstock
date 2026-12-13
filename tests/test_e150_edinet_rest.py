"""実験150 の台本（research/exp/e150_edinet_rest.py）の確かめと判定のテスト。値は合成。重い学習は回さない。"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import e150_edinet_rest as E  # noqa: E402
from e44_shortsale import permuted  # noqa: E402


def T(s):
    return pd.Timestamp(s)


class 足す列(unittest.TestCase):
    def test_core_と_mcap_の47列(self):
        cols = E.ed_columns()
        self.assertEqual(len(cols), 47)
        self.assertEqual(len(set(cols)), 47)
        self.assertTrue(all(c.startswith("ed_") for c in cols))
        self.assertEqual(cols, list(E.EDF.columns("core")) + list(E.EDF.columns("mcap")))

    def test_腕ごとの列(self):
        self.assertEqual(E.arm_cols("A", ["f1"], ["ed_x"]), ["f1"])
        self.assertEqual(E.arm_cols("C", ["f1"], ["ed_x"]), ["f1", "ed_x"])
        self.assertEqual(E.arm_cols("P", ["f1"], ["ed_x"]), ["f1", "ed_x"])


class 腕の確かめ(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        d = np.repeat(pd.bdate_range("2024-01-01", periods=5).to_numpy(), 6)
        n = len(d)
        self.a = pd.DataFrame({"Date": pd.to_datetime(d), "Code": [f"C{i % 6}" for i in range(n)],
                               "label": rng.integers(0, 2, n), "f1": rng.normal(size=n), "f2": rng.normal(size=n)})
        self.a.loc[3, "f2"] = np.nan
        self.c = self.a.copy()
        self.c["ed_x"] = rng.normal(size=n)
        self.c["ed_y"] = rng.normal(size=n)
        self.c.loc[[0, 7, 8], "ed_y"] = np.nan
        self.p = permuted(self.c, ["ed_x", "ed_y"], seed=1)
        self.base, self.ed = ["f1", "f2"], ["ed_x", "ed_y"]

    def test_通る(self):
        r = E.check_arms(self.a, self.c, self.p, self.base, self.ed)
        self.assertEqual((r["rows"], r["base_cols"], r["ed_cols"]), (30, 2, 2))
        self.assertEqual(r["p_cols_moved"], 2)
        self.assertGreater(r["p_rows_moved"], 0)

    def test_373列の値が違えば止める(self):
        c = self.c.copy()
        c.loc[5, "f1"] = 99.0
        with self.assertRaises(SystemExit):
            E.check_arms(self.a, c, self.p, self.base, self.ed)

    def test_ラベルが違えば止める(self):
        p = self.p.copy()
        p.loc[2, "label"] = 1 - p.loc[2, "label"]
        with self.assertRaises(SystemExit):
            E.check_arms(self.a, self.c, p, self.base, self.ed)

    def test_行の順番が違えば止める(self):
        c = self.c.iloc[::-1].reset_index(drop=True)
        with self.assertRaises(SystemExit):
            E.check_arms(self.a, c, self.p, self.base, self.ed)

    def test_日付をまたいで入れ替えたら止める(self):
        p = self.p.copy()
        p["ed_x"] = np.roll(p["ed_x"].to_numpy(), 6)       # 隣の日付の値
        with self.assertRaises(SystemExit):
            E.check_arms(self.a, self.c, p, self.base, self.ed)

    def test_欠測の数が日付ごとに違えば止める(self):
        p = self.p.copy()
        p.loc[1, "ed_y"] = np.nan
        with self.assertRaises(SystemExit):
            E.check_arms(self.a, self.c, p, self.base, self.ed)

    def test_Aに足す列があれば止める(self):
        a = self.a.copy()
        a["ed_x"] = 0.0
        with self.assertRaises(SystemExit):
            E.check_arms(a, self.c, self.p, self.base, self.ed)

    def test_日付と銘柄が重なれば止める(self):
        a = pd.concat([self.a, self.a.iloc[:1]], ignore_index=True)
        with self.assertRaises(SystemExit):
            E.check_arms(a, self.c, self.p, self.base, self.ed)

    def test_付き方は件数だけ(self):
        cov = np.zeros(len(self.c), dtype=bool)
        cov[:12] = True
        r = E.coverage(self.c, self.ed, cov)
        self.assertEqual((r["rows"], r["covered"], r["covered_pct"]), (30, 12, 40.0))
        self.assertEqual(r["by_year"], {"2024": [30, 12]})
        self.assertEqual(r["filled_in_covered"]["max"], 100.0)    # ed_x は全部ある
        self.assertLess(r["filled_in_covered"]["min"], 100.0)     # ed_y は付いた行の中に欠測がある


class 先に決めた線(unittest.TestCase):
    def test_zが線より上なら下がらない(self):
        d = np.array([-0.001, 0.0005, -0.002, 0.001, -0.0005, 0.0])
        j = E.judge_not_worse(d)
        self.assertAlmostEqual(j["z"], d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
        self.assertTrue(j["ok"])

    def test_はっきり下がれば満たさない(self):
        j = E.judge_not_worse(np.array([-0.003, -0.004, -0.0035, -0.0028, -0.0041]))
        self.assertLess(j["z"], -2)
        self.assertFalse(j["ok"])

    def test_差がすべて同じとき(self):
        self.assertTrue(E.judge_not_worse(np.zeros(5))["ok"])
        self.assertTrue(E.judge_not_worse(np.full(5, 0.001))["ok"])
        self.assertFalse(E.judge_not_worse(np.full(5, -0.001))["ok"])

    def test_窓が足りなければ判定しない(self):
        self.assertFalse(E.judge_not_worse(np.array([0.01]))["ok"])
        self.assertFalse(E.judge_not_worse(np.array([]))["ok"])

    def test_全体の判定(self):
        ok = {"lgbm": True, "xgb": True, "cat": False, "lgbm_k15": True, "xgb_k15": False, "cat_k15": True,
              "ltr": True, "ltr5": True}
        v = E.verdict(ok)
        self.assertTrue(v["complete"] and v["k10"] and v["k15"] and v["not_worse"])
        self.assertEqual((v["k10_ok"], v["k15_ok"]), (2, 2))
        v = E.verdict({**ok, "cat_k15": False})
        self.assertFalse(v["k15"] or v["not_worse"])
        v = E.verdict({**ok, "xgb": False})
        self.assertFalse(v["k10"] or v["not_worse"])
        self.assertTrue(v["k15"])
        v = E.verdict({**ok, "ltr5": False})
        self.assertTrue(v["k10"] and v["k15"])
        self.assertFalse(v["not_worse"])
        v = E.verdict({k: x for k, x in ok.items() if k != "lgbm"})
        self.assertFalse(v["complete"] or v["not_worse"])

    def test_8本と遅らせ方(self):
        self.assertEqual(E.MODELS, ("lgbm", "xgb", "cat", "lgbm_k15", "xgb_k15", "cat_k15", "ltr", "ltr5"))
        self.assertEqual(set(E.MODELS), set(E.E146.MODELS))
        self.assertEqual(E.ED_LAG_DAYS, 125)
        self.assertEqual(E.EDF.AVAIL_LAG_DAYS, 1)       # 作りの既定（本番の既定）は変えない

    def test_参考の_s7(self):
        j = E.judge7(np.array([0.002, 0.001, -0.001]), np.array([0.0, 0.0005, 0.0]))
        self.assertTrue(j["positive"] and j["beats_placebo"] and j["majority"] and j["pass"])
        j = E.judge7(np.array([0.002, 0.001, -0.001]), np.array([0.003, 0.002, 0.001]))
        self.assertFalse(j["beats_placebo"] or j["pass"])


class 遅らせた作りとの比べ(unittest.TestCase):
    @staticmethod
    def fin():
        rows = []
        for fy, sub in ((2022, "2022-06-24 15:00"), (2023, "2023-06-23 15:00")):
            rows.append({"jq_code": "10000", "edinet_code": "E10000", "fiscal_year": fy, "doc_id": f"S{fy}",
                         "revenue": 100.0 + fy - 2022, "operating_income": 10.0, "net_income": 5.0, "adjusted_eps": 1.0,
                         "total_assets": 1000.0, "total_liabilities": 400.0, "net_assets": 600.0, "cash": 100.0,
                         "num_employees": 50, "accounting_standard": "JP", "basis": "consolidated", "submit_date": sub})
        return pd.DataFrame(rows)

    def test_前の年度になる行を数える(self):
        fin = self.fin()
        a = pd.DataFrame({"Date": pd.to_datetime(["2022-07-01", "2023-07-01", "2023-11-01"]), "Code": "10000",
                          "market_cap": 100.0})
        lag = E.EDF.attach(a, E.EDF.feature_frame(E.EDF.annual_panel(fin, lag_days=E.ED_LAG_DAYS)))
        r = E.lag_compare(a, fin, lag["ed_fiscal_year"])
        # 2022-07-01: 翌日からなら 2022年度・遅らせると何も付かない / 2023-07-01: 2023 → 2022 / 2023-11-01: どちらも 2023
        self.assertEqual(r, {"older": 1, "newer": 0, "lost": 1, "gained": 0})


class 付いた行の印(unittest.TestCase):
    def test_ltr5は候補の日で見る(self):
        keys = pd.DataFrame({"Date": [T("2024-01-04")], "Code": ["A"]})
        pool = pd.DataFrame({"Date": [T("2024-01-08"), T("2024-01-08")], "cand_date": [T("2024-01-04"), T("2024-01-05")],
                             "Code": ["A", "A"]})
        # 同じ (銘柄, 判断日) は組の中で1行（ここでは別の判断日として作る）
        pool.loc[1, "Date"] = T("2024-01-09")
        out = E.mark_covered(pool, keys, "ltr5")
        self.assertEqual(out[E.COV].tolist(), [True, False])

    def test_ほかは日付で見る_行の順番は変えない(self):
        keys = pd.DataFrame({"Date": [T("2024-01-05")], "Code": ["B"]})
        fr = pd.DataFrame({"Date": [T("2024-01-05"), T("2024-01-04"), T("2024-01-05")], "Code": ["A", "B", "B"]})
        out = E.mark_covered(fr, keys, "lgbm_k15")
        self.assertEqual(out[E.COV].tolist(), [False, False, True])
        self.assertEqual(out["Code"].tolist(), ["A", "B", "B"])


class 窓と採点(unittest.TestCase):
    def setUp(self):
        self.keep = E.E146.MIN_WINDOW_ROWS
        E.E146.MIN_WINDOW_ROWS = 1

    def tearDown(self):
        E.E146.MIN_WINDOW_ROWS = self.keep

    @staticmethod
    def oof(score_shift, n=40):
        rng = np.random.default_rng(3)
        y = np.tile([0, 1], n // 2)
        return pd.DataFrame({"Date": pd.to_datetime(["2024-01-04"] * n), "Code": [f"C{i}" for i in range(n)],
                             "fold": np.repeat([1, 2], n // 2), "label": y,
                             "score": y * 0.5 + rng.normal(scale=0.5, size=n) + score_shift,
                             E.COV: np.arange(n) % 2 == 0})

    def test_腕ごとの窓と付いた行だけの採点(self):
        o = {(arm, sh): [self.oof(0.0)] for arm in E.ARMS for sh in E.SHIFTS}
        w = E.window_table("lgbm_k15", o)
        self.assertEqual(len(w), 2 * len(E.SHIFTS))
        self.assertTrue((w["C"] == w["A"]).all() and (w["P"] == w["A"]).all())
        self.assertTrue((w["n_A"] == 20).all())
        wc = E.window_table("lgbm_k15", o, covered_only=True)
        # 付いた行は偶数番目だけ（label はすべて 0）→ PR-AUC が決まらない窓は出ない
        self.assertEqual(len(wc), 0)

    def test_採点した行が腕で違えば止める(self):
        o = {(arm, sh): [self.oof(0.0)] for arm in E.ARMS for sh in E.SHIFTS}
        bad = self.oof(0.0)
        bad.loc[0, "Code"] = "X"
        o[("P", 0)] = [bad]
        with self.assertRaises(SystemExit):
            E.window_table("lgbm_k15", o)


class 窓の作り(unittest.TestCase):
    @staticmethod
    def dates():
        # 1日2銘柄（6か月のテストで約250行・36か月の学習で約1,500行。下限 200・1,000 を超える）
        return pd.Series(np.repeat(pd.bdate_range("2018-04-03", "2024-12-30").to_numpy(), 2))

    def test_Aの日付で作る(self):
        d = self.dates()
        frames = {arm: pd.DataFrame({"Date": d}) for arm in E.ARMS}
        p = E.plan_model("lgbm_k15", frames, T("2018-04-03"), (0,))
        self.assertTrue(len(p) > 0)
        self.assertTrue(p["use"].any())
        self.assertTrue(((p["n_test"] >= E.MIN_TEST_ROWS) & (p["n_train"] >= E.MIN_TRAIN_ROWS) >= p["use"]).all())

    def test_付いた行の印を残して採点する(self):
        d = self.dates()
        fr = pd.DataFrame({"Date": d, "Code": np.tile(["A", "B"], len(d) // 2), "label": np.arange(len(d)) % 2,
                           "f1": 0.0, E.COV: True})
        p = E.plan_model("lgbm_k15", {arm: fr for arm in E.ARMS}, T("2018-04-03"), (0,))
        keep = E.E146.fit_score
        E.E146.fit_score = lambda model, frame, cols, params, seed, tr, te: np.zeros(int(te.sum()))
        try:
            o = E.run_unit("lgbm_k15", 0, 42, fr, ["f1"], {}, p, T("2018-04-03"))
        finally:
            E.E146.fit_score = keep
        self.assertIn(E.COV, o.columns)
        self.assertEqual(sorted(o["fold"].unique().tolist()), sorted(p.loc[p["use"], "fold"].astype(int).tolist()))


if __name__ == "__main__":
    unittest.main()
