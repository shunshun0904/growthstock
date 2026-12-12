"""
research/exp/e146_old_data.py（実験146: 保管した昔のデータを学習に足すと良くなるか）のテスト。値はすべて作り物。
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))
import e146_old_data as E  # noqa: E402
import ltr  # noqa: E402


def good_report():
    cols = {"O": {"same": 100, "fmt": 0, "both_na": 5, "one_na": 0, "diff": 0},
            "AdjFactor": {"same": 90, "fmt": 0, "both_na": 0, "one_na": 15, "diff": 0}}
    kinds = {}
    for k in E.JC.KINDS:
        kinds[k] = {"compare": {"raw": 1000, "both": 1000, "bulk_only": 0, "raw_only": 0,
                                "cols": cols if k == "bars" else {"x": cols["O"]}}}
    kinds["bars"]["older_years"] = [{"year": 2009, "ohlc_bad": 0, "price_nonpos": 0, "vo_neg": 0}]
    kinds["bars"]["boundary"] = {"boundary": {"jump": 0}}
    return {"calendar": {"overlap_days": 10, "overlap_same": 10}, "kinds": kinds}


class ConversionGate(unittest.TestCase):
    def test_good_report_passes_and_adjfactor_blank_is_allowed(self):
        self.assertEqual(E.conversion_problems(good_report()), [])

    def test_row_and_value_tolerances(self):
        rep = good_report()
        rep["kinds"]["margin"]["compare"]["raw_only"] = 2           # 0.2% > 0.1%
        rep["kinds"]["fins"]["compare"]["cols"] = {"Sales": {"same": 990, "fmt": 0, "both_na": 0, "one_na": 5,
                                                             "diff": 6}}
        probs = E.conversion_problems(rep)
        self.assertTrue(any(p.startswith("margin:") for p in probs))
        self.assertTrue(any(p.startswith("fins.Sales") for p in probs))

    def test_rowkeyless_kinds_use_unique_rows(self):
        rep = good_report()
        c = rep["kinds"]["marginalert"]["compare"]
        c.update({"raw_only": 5, "uniq_raw": 990, "uniq_bulk": 990, "uniq_raw_only": 0, "uniq_bulk_only": 0})
        self.assertEqual(E.conversion_problems(rep), [])                     # 二重の行だけなら通る
        c["uniq_raw_only"] = 3
        self.assertTrue(any(p.startswith("marginalert:") for p in E.conversion_problems(rep)))

    def test_adjfactor_value_difference_is_not_allowed(self):
        rep = good_report()
        rep["kinds"]["bars"]["compare"]["cols"]["AdjFactor"]["diff"] = 5
        self.assertTrue(any("AdjFactor" in p for p in E.conversion_problems(rep)))

    def test_bad_prices_missing_kind_and_calendar(self):
        rep = good_report()
        rep["kinds"]["bars"]["older_years"][0]["ohlc_bad"] = 1
        rep["kinds"]["bars"]["boundary"]["boundary"]["jump"] = 3
        del rep["kinds"]["topix"]
        rep["calendar"]["overlap_same"] = 9
        probs = E.conversion_problems(rep)
        self.assertEqual(len(probs), 4)


def frame(start, end, per_day=3, seed=0):
    days = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    rows = [{"Date": d, "Code": f"{1000 + i}0"} for d in days for i in range(per_day)]
    df = pd.DataFrame(rows)
    df["label"] = rng.integers(0, 2, len(df)).astype(float)
    df[ltr.R20] = rng.normal(0, 0.1, len(df))
    df["x"] = rng.normal(size=len(df))
    return df


class Windows(unittest.TestCase):
    def setUp(self):
        self.a = pd.Timestamp("2018-04-03")
        self.ext = frame("2014-01-01", "2023-12-29")
        self.base = self.ext[self.ext["Date"] >= self.a].reset_index(drop=True)

    def test_arms_share_test_rows_and_nest_training(self):
        folds = E.folds_for(self.ext["Date"], self.a, 0)
        self.assertTrue(folds)
        f = folds[0]
        # 窓は A の日付で作る: 最初のテストは A の始まりから36か月より後
        self.assertGreaterEqual(pd.Timestamp(f.test_start), self.a + pd.DateOffset(months=36))
        a = E.train_rows(self.ext["Date"], f.train_end, "A", self.a)
        b = E.train_rows(self.ext["Date"], f.train_end, "B", self.a)
        self.assertTrue((a <= b).all())
        self.assertGreater(b.sum(), a.sum())
        self.assertEqual(pd.to_datetime(self.ext.loc[a, "Date"]).min(), self.a)
        self.assertLessEqual(pd.to_datetime(self.ext.loc[b, "Date"]).max(), pd.Timestamp(f.train_end))
        te = E.test_rows(self.ext["Date"], f)
        self.assertFalse((te & b).any())

    def test_shift_moves_windows(self):
        f0 = E.folds_for(self.ext["Date"], self.a, 0)[0]
        f2 = E.folds_for(self.ext["Date"], self.a, 2)[0]
        self.assertGreater(pd.Timestamp(f2.test_start), pd.Timestamp(f0.test_start))

    def test_plan_marks_small_windows(self):
        p = E.plan_model("lgbm", self.ext, self.base, self.a, (0,))
        self.assertTrue(len(p))
        self.assertTrue((p["n_B"] >= p["n_A"]).all())
        self.assertTrue((p["n_A0"] == p["n_A"]).all())         # 足す前は A の始まりから
        self.assertTrue((p["use"] == ((p["n_test"] >= E.MIN_TEST_ROWS) & (p["n_A"] >= E.MIN_TRAIN_ROWS))).all())


class Metrics(unittest.TestCase):
    def test_classifier_pr_auc(self):
        from sklearn.metrics import average_precision_score

        rng = np.random.default_rng(1)
        o = pd.DataFrame({"fold": [0] * 150 + [1] * 50, "label": rng.integers(0, 2, 200),
                          "score": rng.random(200), "Date": pd.Timestamp("2021-01-04")})
        w = E.window_metric("lgbm", o)
        self.assertEqual(w["fold"].tolist(), [0])              # 100行に満たない窓は使わない
        g = o[o["fold"] == 0]
        self.assertAlmostEqual(w["metric"].iloc[0], average_precision_score(g["label"], g["score"]))

    def test_ranker_ndcg_uses_production_gains(self):
        rng = np.random.default_rng(2)
        d = np.repeat(pd.bdate_range("2021-01-04", periods=20), 6)
        o = pd.DataFrame({"fold": 0, "Date": d, ltr.R20: rng.normal(size=len(d)), "score": rng.random(len(d))})
        for model, grades in (("ltr", ltr.N_GRADES), ("ltr5", E.ltr5.N_GRADES)):
            w = E.window_metric(model, o)
            want = ltr.ndcg_at_k(o["Date"], o["score"], ltr.grades(o["Date"], o[ltr.R20].to_numpy(), grades), 5, 5)
            self.assertAlmostEqual(w["metric"].iloc[0], want)

    def test_group_verdict(self):
        self.assertTrue(E.group_verdict({"a": True, "b": True, "c": False}, ("a", "b", "c"))["better"])
        self.assertFalse(E.group_verdict({"a": True, "b": False, "c": False}, ("a", "b", "c"))["better"])
        self.assertFalse(E.group_verdict({"a": True, "b": True}, ("a", "b", "c"))["better"])   # そろっていない

    def test_judge_is_the_experiment_133_rule(self):
        j = E.judge_strict([0.02, 0.03, 0.01, 0.02, -0.01])
        self.assertTrue(j["positive"] and j["majority"])
        self.assertEqual(j["need"], 3)


class FitScore(unittest.TestCase):
    def test_lgbm_learns_only_from_training_rows(self):
        df = frame("2020-01-01", "2020-12-31", per_day=8, seed=3)
        df["label"] = (df["x"] > 0).astype(float)
        tr = (df["Date"] <= "2020-09-30").to_numpy()
        te = (df["Date"] >= "2020-11-02").to_numpy()
        params = {"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 5,
                  "verbose": -1, "n_jobs": 1}
        sc = E.fit_score("lgbm", df, ["x"], params, 42, tr, te)
        self.assertEqual(len(sc), int(te.sum()))
        y = df.loc[te, "label"].to_numpy()
        self.assertGreater(sc[y == 1].mean(), sc[y == 0].mean())

    def test_ltr_ranks_within_dates(self):
        df = frame("2020-01-01", "2020-12-31", per_day=8, seed=4)
        df[ltr.R20] = df["x"] * 0.1
        tr = (df["Date"] <= "2020-09-30").to_numpy()
        te = (df["Date"] >= "2020-11-02").to_numpy()
        params = {"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 5}
        sc = E.fit_score("ltr", df, ["x"], params, 42, tr, te)
        self.assertGreater(np.corrcoef(sc, df.loc[te, "x"])[0, 1], 0.5)


class Checks(unittest.TestCase):
    def test_dataset_checks(self):
        a = pd.Timestamp("2018-04-03")
        ext = frame("2015-01-01", "2020-12-31", per_day=2, seed=5)
        for c in ("future_rise", "end_level", "uptrend_end", "entry_price"):
            ext[c] = 1.0
        ext["late"] = np.where(ext["Date"] >= "2017-01-01", 1.0, np.nan)       # 昔だけ欠ける列
        ext["hist"] = 1.0
        base = ext[ext["Date"] >= a].copy()
        base.loc[base.index[:5], "hist"] = 2.0                                   # 履歴の長さで変わる列（作り物）
        chk = E.dataset_checks(ext, base, ["x", "late", "hist"], a)
        self.assertEqual(chk["dup_keys"], 0)
        self.assertEqual(chk["old_only_missing"], {"2017": ["late"]})
        self.assertEqual(chk["vs_base_cols"], {"hist": 5})
        self.assertEqual(chk["vs_base_rows"]["ext_only"], 0)
        self.assertEqual(sorted(chk["years"]), list(range(2015, 2021)))


class ModelFrame(unittest.TestCase):
    def test_frames_from_cache(self):
        with tempfile.TemporaryDirectory() as td:
            old = E.CACHE
            E.CACHE = td
            try:
                ds = frame("2020-01-01", "2020-03-31", per_day=2, seed=6)
                ds["future_rise"] = np.where(ds["x"] > 0, 0.2, 0.0)
                ds["end_level"] = 0.1
                ds["uptrend_end"] = 1.0
                ds["entry_price"] = 100.0
                ds.drop(columns=[ltr.R20]).to_parquet(os.path.join(td, "dataset_ext.parquet"), index=False)
                r = ds[["Code", "Date", ltr.R20]].copy()
                r.loc[r.index[:3], ltr.R20] = np.nan
                r.to_parquet(os.path.join(td, "r20_ext.parquet"), index=False)
                f = E.model_frame("ltr", "ext")
                self.assertEqual(len(f), len(ds) - 3)
                k = E.model_frame("lgbm_k15", "ext")
                self.assertEqual(sorted(k["label"].unique().tolist()), [0.0, 1.0])
            finally:
                E.CACHE = old


class TrainFlow(unittest.TestCase):
    """作り物のキャッシュで、学習の回を最初から最後まで通す（lgbm と ltr。種1つ。木は少なく）。"""

    def test_train_writes_judgements_and_resumes(self):
        import argparse
        import json

        with tempfile.TemporaryDirectory() as td:
            old_cache, old_cols = E.CACHE, E.columns
            E.CACHE = td
            E.columns = lambda: ["x"]
            try:
                ds = frame("2015-01-01", "2023-12-29", per_day=6, seed=7)       # NDCG@5 は5件以上の日だけ
                rng = np.random.default_rng(8)
                ds["future_rise"] = np.where(ds["x"] + rng.normal(0, 1, len(ds)) > 0.5, 0.2, 0.0)
                ds["end_level"] = 0.1
                ds["uptrend_end"] = 1.0
                ds["entry_price"] = 100.0
                ds["label"] = (ds["future_rise"] >= 0.1).astype(float)
                ds[ltr.R20] = ds["x"] * 0.05 + rng.normal(0, 0.05, len(ds))
                a = pd.Timestamp("2018-04-03")
                for src, d in (("ext", ds), ("base", ds[ds["Date"] >= a])):
                    d.drop(columns=[ltr.R20]).to_parquet(os.path.join(td, f"dataset_{src}.parquet"), index=False)
                    d[["Code", "Date", ltr.R20]].to_parquet(os.path.join(td, f"r20_{src}.parquet"), index=False)
                small = {"n_estimators": 5, "learning_rate": 0.1, "num_leaves": 4, "min_child_samples": 5,
                         "verbose": -1, "n_jobs": 1}
                with open(os.path.join(td, "params.json"), "w") as fh:
                    json.dump({"lgbm": small, "ltr": small}, fh)
                with open(os.path.join(td, "prep.json"), "w") as fh:
                    json.dump({"a_start": "2018-04-03", "features_sig": E.F.signature(["x"]), "cols": 1,
                               "ext": {"rows": len(ds), "from": "2015-01-01"}, "base": {"rows": 1, "from": "2018-04-03"}},
                              fh)
                args = argparse.Namespace(models="lgbm,ltr", seeds="42", budget=1e9, dry=False)
                self.assertEqual(E.train(args), 0)
                with open(os.path.join(td, "summary.json")) as fh:
                    out = json.load(fh)
                for m in ("lgbm", "ltr"):
                    r = out["models"][m]
                    self.assertTrue(r["complete"] and r["diag_complete"], m)
                    self.assertEqual(r["judge"]["n"], r["windows"])
                    self.assertIn("pass", r["judge"])
                    self.assertGreater(r["train_rows_mean"]["B"], r["train_rows_mean"]["A"])
                self.assertTrue(out["complete"])
                n_files = len([f for f in os.listdir(td) if f.startswith("oof_")])
                self.assertEqual(n_files, 2 * 3 * 3)              # 2モデル × 3腕 × ずらし3通り（種1つ）
                # 2回目は置いてある out-of-fold を読むだけ（計算しない = 時間の上限 0 でもそろう）
                args2 = argparse.Namespace(models="lgbm,ltr", seeds="42", budget=0.0, dry=False)
                self.assertEqual(E.train(args2), 0)
                with open(os.path.join(td, "summary.json")) as fh:
                    self.assertTrue(json.load(fh)["complete"])
            finally:
                E.CACHE, E.columns = old_cache, old_cols

    def test_budget_stops_new_units(self):
        import argparse
        import json

        with tempfile.TemporaryDirectory() as td:
            old_cache, old_cols = E.CACHE, E.columns
            E.CACHE = td
            E.columns = lambda: ["x"]
            try:
                ds = frame("2015-01-01", "2023-12-29", per_day=4, seed=9)
                for c, v in (("future_rise", 0.2), ("end_level", 0.1), ("uptrend_end", 1.0), ("entry_price", 100.0)):
                    ds[c] = v
                ds.loc[ds.index[::2], "future_rise"] = 0.0
                ds["label"] = (ds["future_rise"] >= 0.1).astype(float)
                for src in ("ext", "base"):
                    ds.drop(columns=[ltr.R20]).to_parquet(os.path.join(td, f"dataset_{src}.parquet"), index=False)
                with open(os.path.join(td, "params.json"), "w") as fh:
                    json.dump({"lgbm": {"n_estimators": 3, "verbose": -1}}, fh)
                with open(os.path.join(td, "prep.json"), "w") as fh:
                    json.dump({"a_start": "2018-04-03", "features_sig": E.F.signature(["x"]), "cols": 1,
                               "ext": {"rows": 1, "from": "2015-01-01"}, "base": {"rows": 1, "from": "2015-01-01"}}, fh)
                args = argparse.Namespace(models="lgbm", seeds="42", budget=0.0, dry=False)
                self.assertEqual(E.train(args), 0)
                with open(os.path.join(td, "summary.json")) as fh:
                    out = json.load(fh)
                self.assertFalse(out["complete"])
                self.assertFalse(out["models"]["lgbm"]["complete"])
                self.assertEqual([f for f in os.listdir(td) if f.startswith("oof_")], [])
            finally:
                E.CACHE, E.columns = old_cache, old_cols


class PrivateOut(unittest.TestCase):
    def test_copies_only_known_files_with_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            cache = os.path.join(td, "cache")
            out = os.path.join(td, "out")
            os.makedirs(cache)
            for name in ("dataset_ext.parquet", "prep.json", "oof_lgbm_A_sh0_s42_x.parquet"):
                open(os.path.join(cache, name), "w").close()
            self.assertEqual(E.write_private_out(cache, out), 2)
            self.assertEqual(sorted(os.listdir(out)), ["e146_dataset_ext.parquet", "e146_prep.json"])


if __name__ == "__main__":
    unittest.main()
