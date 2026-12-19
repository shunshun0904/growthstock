"""
実験152 の台本（research/exp/e152_old_data_trees.py）の設定・探索の続きから・窓・判定のテスト。値は合成。

- 決めた条件: 腕 A（2018-04-03〜・200本・50試行）・B（2009年〜・200本・50試行）・C（2009年〜・500本・100試行・学習率
  0.002〜0.12）、列は420列（名前で固定）、判定は B−A と C−A（運用者の選択 2026-12-13）
- 探索の記録を SQLite に残す差し替え（resumable_study）: 止めずに回すと tuning.tune と同じ結果。時間の上限で止めて、次の回で
  続きから試行数がそろう。そろった後は試行を足さない
- 探索に使う行（A は A の始まりから）・窓（同じテストの行で、B・C は昔の行も学習に足す）・3つの腕の窓の表
"""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import e152_old_data_trees as E  # noqa: E402
import features as F  # noqa: E402
import tuning  # noqa: E402


def T(s):
    return pd.Timestamp(s)


def tiny(n_dates=30, n=150, seed=0):
    """tuning.tune が回せる小さな合成の表（tests/test_tree_count.frame と同じ作り）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2018-01-31", periods=n_dates, freq="ME"):
        x1 = rng.normal(0, 1, n)
        p = 1 / (1 + np.exp(-(1.5 * x1 - 1.0)))
        rows.append(pd.DataFrame({"Date": d, "x1": x1, "x2": rng.normal(0, 1, n),
                                  "label": (rng.random(n) < p).astype(int)}))
    return pd.concat(rows, ignore_index=True)


class 決めた条件(unittest.TestCase):
    def test_腕と探索の条件(self):
        self.assertEqual(E.ARMS, ("A", "B", "C"))
        self.assertEqual(E.FROM_START, {"A": False, "B": True, "C": True})
        self.assertEqual(E.TREES, {"A": 200, "B": 200, "C": 500})
        self.assertEqual(E.TRIALS, {"A": 50, "B": 50, "C": 100})
        self.assertEqual(E.lr_bounds("A"), (0.01, 0.2))
        self.assertEqual(E.lr_bounds("B"), (0.01, 0.2))
        self.assertEqual(E.lr_bounds("C"), (0.002, 0.12))
        self.assertEqual(E.JUDGED, (("B", "A"), ("C", "A")))
        self.assertEqual(E.A_START_EXPECTED, T("2018-04-03"))

    def test_列は420列を名前で固定(self):
        # 回した時点の既定（420列）。2026-12-19 の週次から本番の既定は週次の信用残8列を足した428列（§133-1）
        self.assertEqual(E.BASE_PRESET, F.EDINET_PRESET)
        self.assertEqual(len(F.columns(E.BASE_PRESET)), 420)

    def test_保存の鍵は腕で変わる(self):
        stamp = {"built_utc": "2026-12-14 00:00 UTC", "features_sig": "abc"}
        ka, kb, kc = (E.tune_key(a, T("2025-10-14"), stamp) for a in ("A", "B", "C"))
        self.assertNotEqual(ka, kb)                                          # 本数・試行は同じでも学ぶ行が違う
        self.assertEqual((ka["from_start"], kb["from_start"]), (False, True))
        self.assertEqual((kc["trees"], kc["trials"], kc["lr"]), (500, 100, [0.002, 0.12]))


class 探索に使う行(unittest.TestCase):
    def test_Aは始まりから_BとCは最初から_どれもホールドアウトより前でラベルのある行(self):
        d = pd.bdate_range("2015-01-01", "2020-12-31")
        f = pd.DataFrame({"Date": d, "Code": "A", "label": 1.0})
        f.loc[f.index[-300], "label"] = np.nan
        a = E.tune_rows(f, "A", T("2020-06-30"), "2018-04-03")
        b = E.tune_rows(f, "B", T("2020-06-30"), "2018-04-03")
        c = E.tune_rows(f, "C", T("2020-06-30"), "2018-04-03")
        self.assertEqual(a["Date"].min(), T("2018-04-03"))
        self.assertEqual(b["Date"].min(), T("2015-01-01"))
        self.assertTrue(b.equals(c))
        for x in (a, b):
            self.assertLessEqual(x["Date"].max(), T("2020-06-30"))
            self.assertTrue(x["label"].notna().all())


class 続きから探索する(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.db = os.path.join(self.dir, "study.db")
        self.df = tiny()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def tune(self, n):
        return tuning.tune(self.df, ["x1", "x2"], n_trials=n, verbose=False, n_splits=3)

    def test_止めずに回すと本番の探索と同じ結果(self):
        plain = self.tune(4)
        cv_plain = dict(tuning.LAST_CV)
        with E.resumable_study(self.db, "s", 4, time.time() + 3600):
            got = self.tune(4)
        self.assertEqual(got, plain)
        self.assertEqual(tuning.LAST_CV["mean_pr_auc"], cv_plain["mean_pr_auc"])
        self.assertEqual(E.trials_done(self.db, "s"), 4)

    def test_時間の上限で止めて次の回で続きからそろう(self):
        with E.resumable_study(self.db, "s", 4, time.time() - 1):      # 上限を過ぎている: 1試行で止まる
            self.tune(4)
        self.assertEqual(E.trials_done(self.db, "s"), 1)
        with E.resumable_study(self.db, "s", 4, time.time() + 3600):
            got = self.tune(4)
        self.assertEqual(E.trials_done(self.db, "s"), 4)
        self.assertEqual(got["n_estimators"], tuning.SEARCH_N_ESTIMATORS)  # 本数を渡さない探索は本番の本数（12/19 から 500）
        with E.resumable_study(self.db, "s", 4, time.time() + 3600):  # そろった後は試行を足さない
            again = self.tune(4)
        self.assertEqual(E.trials_done(self.db, "s"), 4)
        self.assertEqual(again, got)

    def test_記録が無ければ0(self):
        self.assertEqual(E.trials_done(self.db, "nothing"), 0)
        open(self.db, "wb").close()
        self.assertEqual(E.trials_done(os.path.join(self.dir, "none.db"), "s"), 0)

    def test_差し替えは抜けると元に戻る(self):
        import optuna

        real = optuna.create_study
        with E.resumable_study(self.db, "s", 1, time.time() + 60):
            self.assertIsNot(optuna.create_study, real)
        self.assertIs(optuna.create_study, real)


class 腕の探索(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.keep = (E.CACHE, dict(E.TRIALS), E.tuning.PRODUCTION_CV)
        E.CACHE = self.dir
        E.TRIALS.update({"A": 3, "B": 3, "C": 3})
        E.tuning.PRODUCTION_CV = "year"                     # 合成の表で回せる分割（本番は year_cap_date）
        self.df = tiny()
        self.df["Code"] = "A"
        self.stamp = {"built_utc": "2026-12-14 00:00 UTC", "features_sig": "abc", "a_start": "2018-01-31"}

    def tearDown(self):
        E.CACHE = self.keep[0]
        E.TRIALS.clear()
        E.TRIALS.update(self.keep[1])
        E.tuning.PRODUCTION_CV = self.keep[2]
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_そろえば保存し_同じ条件なら読み直す(self):
        cutoff = T("2020-06-30")
        rec = E.tune_arm("C", self.df, ["x1", "x2"], cutoff, self.stamp, time.time() + 3600)
        self.assertEqual(rec["params"]["n_estimators"], 500)
        self.assertEqual(rec["_trials"], 3)
        with open(os.path.join(self.dir, "params_C.json"), encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["_key"]["lr"], [0.002, 0.12])
        again = E.tune_arm("C", self.df, ["x1", "x2"], cutoff, self.stamp, time.time() - 1)
        self.assertEqual(again["params"], rec["params"])                  # 上限を過ぎていても、保存済みは読む

    def test_上限を過ぎていれば始めない(self):
        self.assertIsNone(E.tune_arm("A", self.df, ["x1", "x2"], T("2020-06-30"), self.stamp, time.time() - 1))
        self.assertFalse(os.path.exists(os.path.join(self.dir, "study_A.db")))
        self.assertIsNone(E.tune_arm("A", self.df, ["x1", "x2"], T("2020-06-30"), self.stamp, time.time() + 3600,
                                     compute=False))


class 窓(unittest.TestCase):
    def setUp(self):
        self.keep = (E.CACHE, E.E146.fit_score)
        self.dir = tempfile.mkdtemp()
        E.CACHE = self.dir
        self.seen = []

        def fake(model, frame, cols, params, seed, tr, te):
            self.seen.append((frame.loc[tr, "Date"].min(), frame.loc[tr, "Date"].max(), int(te.sum())))
            return np.linspace(0, 1, int(te.sum()))

        E.E146.fit_score = fake
        d = pd.bdate_range("2012-01-02", "2024-12-31")
        self.frame = pd.DataFrame({"Date": np.repeat(d, 2), "Code": np.tile(["A", "B"], len(d)),
                                   "label": np.tile([0, 1], len(d)).astype(float), "x1": 0.0})

    def tearDown(self):
        E.CACHE, E.E146.fit_score = self.keep
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_同じテストの行で_Aは始まりから_BとCは昔の行も学ぶ(self):
        a_start = T("2018-04-03")
        p = E.plan(self.frame, a_start, [0])
        self.assertTrue(p["use"].any())
        self.assertTrue((p["n_B"] >= p["n_A"]).all())
        self.assertTrue((p["n_B"] == p["n_C"]).all())
        oa = E.oof_unit("A", self.frame, ["x1"], {"a": 1}, 0, 42, p, a_start)
        n_a = len(self.seen)
        ob = E.oof_unit("B", self.frame, ["x1"], {"b": 1}, 0, 42, p, a_start)
        self.assertTrue(oa[["Date", "Code", "fold"]].equals(ob[["Date", "Code", "fold"]]))
        self.assertTrue(all(s[0] >= a_start for s in self.seen[:n_a]))     # A の学習は始まりから
        self.assertTrue(all(s[0] == T("2012-01-02") for s in self.seen[n_a:]))  # B は最初の行から
        again = E.oof_unit("B", self.frame, ["x1"], {"b": 1}, 0, 42, p, a_start, compute=False)
        self.assertTrue(again.equals(ob))                                    # 置いた結果を読む

    def test_3つの腕の窓の表と_行が違えば止める(self):
        o = pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=400), "Code": "A",
                          "label": np.tile([0, 1], 200), "score": np.linspace(0, 1, 400), "fold": 1})
        oofs = {(arm, 0): [o.copy()] for arm in ("A", "B", "C")}
        w = E.window_table(oofs, [0])
        self.assertTrue(set(w.columns) >= {"fold", "shift", "A", "B", "C"})
        self.assertEqual(len(w), 1)
        bad = o.copy()
        bad.loc[0, "Code"] = "Z"
        oofs[("C", 0)] = [bad]
        with self.assertRaises(SystemExit):
            E.window_table(oofs, [0])
        two = E.window_table({("A", 0): [o], ("B", 0): [o]}, [0], arms=("A", "B"))
        self.assertEqual(len(two), 1)


class 書き出し(unittest.TestCase):
    def test_置いた表と記録を_e152_を付けて写す_計算はしない(self):
        keep = (E.CACHE, E.PRIVATE_OUT)
        d = tempfile.mkdtemp()
        try:
            E.CACHE, E.PRIVATE_OUT = os.path.join(d, "cache"), os.path.join(d, "out")
            with self.assertRaises(SystemExit):                              # 表が無ければ止める
                E.main(["--export"])
            os.makedirs(E.CACHE)
            for name in E.PRIVATE_FILES:
                with open(os.path.join(E.CACHE, name), "w", encoding="utf-8") as fh:
                    fh.write(name)
            self.assertEqual(E.main(["--export"]), 0)
            self.assertEqual(sorted(os.listdir(E.PRIVATE_OUT)), ["e152_frame.parquet", "e152_stamp.json"])
            self.assertFalse(os.path.exists(os.path.join(E.CACHE, "summary.json")))  # 計算していない
        finally:
            E.CACHE, E.PRIVATE_OUT = keep
            shutil.rmtree(d, ignore_errors=True)


class 準備(unittest.TestCase):
    def test_表も保管も無ければ止める(self):
        keep = (E.CACHE, E.ARCHIVE)
        d = tempfile.mkdtemp()
        try:
            E.CACHE, E.ARCHIVE = os.path.join(d, "cache"), os.path.join(d, "none")
            with self.assertRaises(SystemExit):
                E.prepare()
        finally:
            E.CACHE, E.ARCHIVE = keep
            shutil.rmtree(d, ignore_errors=True)

    def test_置いた表があれば読む(self):
        keep = E.CACHE
        d = tempfile.mkdtemp()
        try:
            E.CACHE = d
            f = pd.DataFrame({"Code": ["A", "B"], "Date": pd.to_datetime(["2010-01-04", "2019-01-04"]), "label": [0, 1],
                              "x1": [0.0, 1.0]})
            f.to_parquet(os.path.join(d, "frame.parquet"), index=False)
            stamp = {"built_utc": "t", "rows": 2, "date_min": "2010-01-04", "date_max": "2019-01-04",
                     "a_start": "2018-04-03", "columns": ["x1"], "features_sig": "s"}
            with open(os.path.join(d, "stamp.json"), "w", encoding="utf-8") as fh:
                json.dump(stamp, fh)
            frame, cols, st = E.prepare()
            self.assertEqual(cols, ["x1"])
            self.assertEqual(len(frame), 2)
        finally:
            E.CACHE = keep
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
