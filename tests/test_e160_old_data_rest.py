"""
実験160 の台本（research/exp/e160_old_data_rest.py と、モデルごとの入口 e160_<モデル>.py）の設定・探索の差し替え・続きから・
窓のテスト。値は合成。

- 決めた条件: 7本（+10% の lgbm 以外）、腕 A（2018-04-03〜・200本・100試行・本番の学習率）と C（2009年〜・500本・100試行・
  学習率 0.002〜0.12。実験152 の C と同じ）、列は428列（名前で固定）、表は分割の直しと週次の信用残の第2版を明示して作る
  （運用者の選択 2026-12-18: 形「cでお願いします」・判定「上がる（平均が正・過半）」・時期「今すぐ」）
- 差し替え: 分類（tuning_multi）の木の本数と C の学習率の範囲、ランキング（ltr.search_space）の木の本数と学習率の範囲。抜けると
  元に戻る
- 探索の続きから: 時間の上限で止めて次の回で試行数がそろう（分類は tuning_multi の SQLite、ランキングはこの台本の SQLite）
- 窓: 同じテストの行で、A は始まりから・C は昔の行も学習に足す。分類の学習器は腕の本数で組む
"""
import contextlib
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import e160_old_data_rest as E  # noqa: E402
import features as F  # noqa: E402
import ltr  # noqa: E402
import tuning  # noqa: E402
import tuning_multi as TM  # noqa: E402


def T(s):
    return pd.Timestamp(s)


def tiny(n_dates=30, n=80, seed=0, start="2016-01-31"):
    """探索が回せる小さな合成の表（月末の日付・1日 n 行）。R20 はランキングの探索用。"""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range(start, periods=n_dates, freq="ME"):
        x1 = rng.normal(0, 1, n)
        p = 1 / (1 + np.exp(-(1.5 * x1 - 1.0)))
        rows.append(pd.DataFrame({"Date": d, "Code": [f"9999{i % 10}{i // 10:02d}" for i in range(n)], "x1": x1,
                                  "x2": rng.normal(0, 1, n), "label": (rng.random(n) < p).astype(float),
                                  ltr.R20: 0.05 * x1 + rng.normal(0, 0.05, n)}))
    return pd.concat(rows, ignore_index=True)


class FakeTrial:
    """探索空間の関数が引く範囲を控える。"""

    def __init__(self):
        self.floats = {}

    def suggest_float(self, name, low, high, *a, **k):
        self.floats[name] = (low, high)
        return low

    def suggest_int(self, name, low, high, *a, **k):
        return low

    def suggest_categorical(self, name, choices):
        return choices[0]


@contextlib.contextmanager
def model(name, cache):
    keep = (E.MODEL, E.TAG, E.CACHE, E.EXT_RAW)
    E.configure(name)
    E.CACHE = cache
    try:
        yield
    finally:
        E.MODEL, E.TAG, E.CACHE, E.EXT_RAW = keep


class 決めた条件(unittest.TestCase):
    def test_8本と腕と探索の条件(self):
        self.assertEqual(E.MODELS, ("xgb", "cat", "lgbm_k15", "xgb_k15", "cat_k15", "ltr", "ltr5", "lgbm"))
        self.assertEqual(E.BASE, ("lgbm",))                                   # +10% の lgbm は運用者の依頼（12/19）で足した
        self.assertEqual(E.ARMS, ("A", "C"))
        self.assertEqual(E.FROM_START, {"A": False, "C": True})
        self.assertEqual(E.TREES, {"A": 200, "C": 500})
        self.assertEqual(E.TRIALS, {"A": 100, "C": 100})
        self.assertEqual(E.LR, {"A": None, "C": (0.002, 0.12)})
        self.assertEqual(E.A_START_EXPECTED, T("2018-04-03"))
        self.assertEqual(E.BUILD_ENV, {"SWEEP_SPLIT_UNITS": "1", "SWEEP_MARGIN_WEEKLY": "2"})
        self.assertEqual(E.BUDGET_MIN, 270.0)

    def test_列は428列を名前で固定(self):
        self.assertEqual(E.BASE_PRESET, F.DEFAULT_PRESET)
        self.assertEqual(len(F.columns(E.BASE_PRESET)), 428)

    def test_モデルごとの入口のファイルがあり_自分のモデルで回す(self):
        exp = os.path.join(ROOT, "research", "exp")
        for m in E.MODELS:
            path = os.path.join(exp, f"e160_{m}.py")
            self.assertTrue(os.path.exists(path), path)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            self.assertIn(f'MODEL = "{m}"', src)
            self.assertIn('E.main(["--model", MODEL] + sys.argv[1:])', src)

    def test_置き場はモデルごと_知らないモデルは止める(self):
        keep = (E.MODEL, E.TAG, E.CACHE, E.EXT_RAW)
        try:
            E.configure("xgb")
            a = E.CACHE
            E.configure("ltr5")
            self.assertNotEqual(a, E.CACHE)
            self.assertTrue(E.CACHE.endswith(os.path.join("oof", "e160_ltr5")))
            E.configure("lgbm")
            self.assertTrue(E.CACHE.endswith(os.path.join("oof", "e160_lgbm")))
            with self.assertRaises(SystemExit):
                E.configure("logit")
        finally:
            E.MODEL, E.TAG, E.CACHE, E.EXT_RAW = keep

    def test_保存の鍵は腕で変わる(self):
        stamp = {"built_utc": "2026-12-18 00:00 UTC", "features_sig": "abc", "cutoff": "2025-10-20"}
        keep = E.MODEL
        try:
            E.MODEL = "xgb"
            ka, kc = E.tune_key("A", stamp), E.tune_key("C", stamp)
        finally:
            E.MODEL = keep
        self.assertNotEqual(ka, kc)
        self.assertEqual((ka["trees"], ka["lr"], ka["from_start"]), (200, None, False))
        self.assertEqual((kc["trees"], kc["trials"], kc["lr"], kc["from_start"]), (500, 100, [0.002, 0.12], True))
        self.assertEqual(ka["model"], "xgb")

    def test_表を作る設定は抜けると元に戻る(self):
        os.environ.pop("SWEEP_SPLIT_UNITS", None)
        os.environ["SWEEP_MARGIN_WEEKLY"] = "0"
        try:
            with E.build_env():
                self.assertEqual(os.environ["SWEEP_SPLIT_UNITS"], "1")
                self.assertEqual(os.environ["SWEEP_MARGIN_WEEKLY"], "2")
            self.assertNotIn("SWEEP_SPLIT_UNITS", os.environ)
            self.assertEqual(os.environ["SWEEP_MARGIN_WEEKLY"], "0")
        finally:
            os.environ.pop("SWEEP_MARGIN_WEEKLY", None)


class 差し替え(unittest.TestCase):
    def test_学習率だけ差し替える試行の包み(self):
        ft = FakeTrial()
        t = E.LRTrial(ft, 0.002, 0.12)
        t.suggest_float("learning_rate", 0.01, 0.2, log=True)
        t.suggest_float("subsample", 0.5, 1.0)
        self.assertEqual(ft.floats, {"learning_rate": (0.002, 0.12), "subsample": (0.5, 1.0)})

    def test_分類の木の本数と学習率_Aは本番のまま(self):
        for algo in ("xgb", "cat", "lgbm_k15"):
            base = TM.base_algo(algo)
            with E.tm_space(algo, "C"):
                self.assertEqual(TM.N_ESTIMATORS, 500)
                ft = FakeTrial()
                TM.SPACES[base](ft)
                self.assertEqual(ft.floats["learning_rate"], (0.002, 0.12))
            self.assertEqual(TM.N_ESTIMATORS, tuning.SEARCH_N_ESTIMATORS)     # 抜けると元に戻る（2026-12-19 から本番も 500）
            ft = FakeTrial()
            TM.SPACES[base](ft)
            self.assertEqual(ft.floats["learning_rate"], tuning.lr_range(tuning.SEARCH_N_ESTIMATORS))
            with E.tm_space(algo, "A"):
                self.assertEqual(TM.N_ESTIMATORS, 200)
                ft = FakeTrial()
                TM.SPACES[base](ft)
                self.assertEqual(ft.floats["learning_rate"], (0.01, 0.2))   # A は本番の範囲

    def test_ランキングの木の本数と学習率_Aは本番のまま(self):
        orig = ltr.search_space
        with E.ranker_space("C"):
            ft = FakeTrial()
            p = ltr.search_space(ft)
            self.assertEqual(p["n_estimators"], 500)
            self.assertEqual(ft.floats["learning_rate"], (0.002, 0.12))
        self.assertIs(ltr.search_space, orig)
        with E.ranker_space("A"):                                             # 本番の本数によらず A は 200本・0.01〜0.2
            ft = FakeTrial()
            p = ltr.search_space(ft)
            self.assertEqual((p["n_estimators"], ft.floats["learning_rate"]), (200, (0.01, 0.2)))

    def test_分類の学習器は腕の本数で組む(self):
        y = np.array([0, 1] * 10)
        with E.trees("C"):
            self.assertEqual(TM.build("xgb", {}, y).get_params()["n_estimators"], 500)
            self.assertEqual(TM.build("cat_k15", {}, y).get_params()["iterations"], 500)
        with E.trees("A"):
            self.assertEqual(TM.build("xgb", {}, y).get_params()["n_estimators"], 200)
        self.assertEqual(TM.build("xgb", {}, y).get_params()["n_estimators"], tuning.SEARCH_N_ESTIMATORS)


class 探索に使う行(unittest.TestCase):
    def test_Aは始まりから_Cは最初から_どれもホールドアウトより前でラベルのある行(self):
        d = pd.bdate_range("2015-01-01", "2020-12-31")
        f = pd.DataFrame({"Date": d, "Code": "99990", "label": 1.0})
        f.loc[f.index[-300], "label"] = np.nan
        a = E.tune_rows("xgb", f, "A", T("2020-06-30"), "2018-04-03")
        c = E.tune_rows("xgb", f, "C", T("2020-06-30"), "2018-04-03")
        self.assertEqual(a["Date"].min(), T("2018-04-03"))
        self.assertEqual(c["Date"].min(), T("2015-01-01"))
        for x in (a, c):
            self.assertLessEqual(x["Date"].max(), T("2020-06-30"))
            self.assertTrue(x["label"].notna().all())

    def test_ltr_はR20とラベルのある行(self):
        f = tiny(n_dates=60, n=10)
        f.loc[f.index[5], ltr.R20] = np.nan
        a_start = T("2018-04-30")
        a = E.tune_rows("ltr", f, "A", T("2020-06-30"), a_start)
        c = E.tune_rows("ltr", f, "C", T("2020-06-30"), a_start)
        self.assertEqual(a["Date"].min(), a_start)
        self.assertEqual(c["Date"].min(), T("2016-01-31"))
        self.assertTrue(c[ltr.R20].notna().all() and c["label"].notna().all())
        self.assertEqual(len(c), int(((f["Date"] <= T("2020-06-30")) & f[ltr.R20].notna()).sum()))


class 続きから探索する(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.db = os.path.join(self.dir, "s.db")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def search(self, n):
        """記録を残さない探索（ltr.tune と同じ形: create_study して optimize）。"""
        import optuna

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        study.optimize(lambda t: t.suggest_float("a", 0.0, 1.0), n_trials=n)
        return study

    def test_記録を残し_上限で止めて_次の回で続きからそろう(self):
        holder = {}
        with E.guarded_study(time.time() - 1, holder, db=self.db, name="s", target=4):   # 上限を過ぎている: 1試行で止まる
            self.search(4)
        self.assertEqual(E.trials_done(self.db, "s"), 1)
        with E.guarded_study(time.time() + 3600, holder, db=self.db, name="s", target=4):
            self.search(4)
        self.assertEqual(E.trials_done(self.db, "s"), 4)
        with E.guarded_study(time.time() + 3600, holder, db=self.db, name="s", target=4):  # そろった後は足さない
            self.search(4)
        self.assertEqual(E.trials_done(self.db, "s"), 4)
        self.assertEqual(E.completed(holder["study"]), 4)

    def test_終わっていない試行を外して_終わった試行だけで続ける(self):
        import optuna

        storage = f"sqlite:///{self.db}"
        study = optuna.create_study(study_name="s", storage=storage, direction="maximize")
        study.optimize(lambda t: t.suggest_float("a", 0.0, 1.0), n_trials=2)
        done = sorted((t.params["a"], t.value) for t in study.trials)
        study.ask()                                                          # 途中で止められた試行（RUNNING のまま）
        failed = study.ask()
        study.tell(failed, state=optuna.trial.TrialState.FAIL)
        self.assertEqual(E.clean_study(self.db, "s"), 2)
        again = optuna.load_study(study_name="s", storage=storage)
        self.assertEqual(len(again.trials), 2)
        self.assertEqual(sorted((t.params["a"], t.value) for t in again.trials), done)
        self.assertEqual(again.direction, optuna.study.StudyDirection.MAXIMIZE)
        self.assertEqual([round(float(t.value), 4) for t in again.trials], [round(v, 4) for _, v in sorted(
            ((t.number, t.value) for t in again.trials))])                   # ltr.tune と同じく全部の値を読める
        self.assertEqual(E.clean_study(self.db, "s"), 0)                     # 外すものが無ければ何もしない
        self.assertEqual(E.clean_study(os.path.join(self.dir, "none.db"), "s"), 0)

    def test_記録が無ければ0_差し替えは抜けると元に戻る(self):
        import optuna

        self.assertEqual(E.trials_done(self.db, "none"), 0)
        real = optuna.create_study
        with E.guarded_study(time.time() + 60, {}):
            self.assertIsNot(optuna.create_study, real)
        self.assertIs(optuna.create_study, real)


class 腕の探索(unittest.TestCase):
    """本番の探索の関数（tuning_multi.tune・ltr.tune）を合成の表で回す。"""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.keep = (dict(E.TRIALS), TM.STUDY_DB)
        E.TRIALS.update({"A": 3, "C": 3})
        self.df = tiny()
        self.stamp = {"built_utc": "2026-12-18 00:00 UTC", "features_sig": "abc", "a_start": "2017-06-30",
                      "cutoff": "2018-03-31"}

    def tearDown(self):
        E.TRIALS.clear()
        E.TRIALS.update(self.keep[0])
        TM.STUDY_DB = self.keep[1]
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_分類_Cは500本で探索し_そろえば保存し_同じ条件なら読み直す(self):
        with model("xgb", self.dir):
            rec = E.tune_arm("C", self.df, ["x1", "x2"], self.stamp, time.time() + 3600)
            self.assertEqual(rec["_cv"]["n_estimators"], 500)
            self.assertEqual(rec["_trials"], 3)
            self.assertTrue(0.002 <= rec["params"]["learning_rate"] <= 0.12)
            self.assertEqual(TM.N_ESTIMATORS, tuning.SEARCH_N_ESTIMATORS)     # 探索の後は元の本数
            with open(os.path.join(self.dir, "params_C.json"), encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["_key"]["lr"], [0.002, 0.12])
            again = E.tune_arm("C", self.df, ["x1", "x2"], self.stamp, time.time() - 1)
            self.assertEqual(again["params"], rec["params"])                  # 上限を過ぎていても保存済みは読む

    def test_分類_上限で止めて次の回で続きから(self):
        with model("cat", self.dir):
            self.assertIsNone(E.tune_arm("A", self.df, ["x1", "x2"], self.stamp, time.time() - 1))
            self.assertFalse(os.path.exists(os.path.join(self.dir, "optuna_A.db")))  # 始めない
            start = time.time() + 3600
            E.TRIALS["A"] = 2
            first = E.tune_arm("A", self.df, ["x1", "x2"], self.stamp, start)
            self.assertEqual(first["_cv"]["n_estimators"], 200)
            self.assertTrue(0.01 <= first["params"]["learning_rate"] <= 0.2)

    def test_分類_上限で止めた探索は保存せず_次の回で続きからそろう(self):
        with model("xgb", self.dir):
            TM.STUDY_DB = os.path.join(self.dir, "optuna_C.db")              # tune_arm と同じ記録の置き場
            holder = {}
            sub = E.tune_rows("xgb", self.df, "C", T(self.stamp["cutoff"]), self.stamp["a_start"])
            with E.guarded_study(time.time() - 1, holder), E.tm_space("xgb", "C"):   # 上限を過ぎている: 1試行で止まる
                TM.tune("xgb", sub, ["x1", "x2"], n_trials=3, label_spec=E.LS.for_model("xgb"), warm=None, verbose=False)
            self.assertEqual(E.completed(holder["study"]), 1)
            self.assertFalse(os.path.exists(os.path.join(self.dir, "params_C.json")))
            rec = E.tune_arm("C", self.df, ["x1", "x2"], self.stamp, time.time() + 3600)
            self.assertEqual(rec["_trials"], 3)                               # 続きから2試行足してそろう
            self.assertEqual(rec["_cv"]["n_estimators"], 500)

    def test_lgbm_本番と同じtuning_tuneで_Cは500本_Aは本番の範囲(self):
        with model("lgbm", self.dir):
            rec = E.tune_arm("C", self.df, ["x1", "x2"], self.stamp, time.time() + 3600)
            self.assertEqual(rec["_cv"]["n_estimators"], 500)
            self.assertEqual(rec["_cv"]["objective"], "pr_auc")
            self.assertEqual(rec["_cv"]["lr_range"], [0.002, 0.12])
            self.assertEqual(rec["params"]["n_estimators"], 500)
            self.assertTrue(0.002 <= rec["params"]["learning_rate"] <= 0.12)
            self.assertEqual(rec["_trials"], 3)
            self.assertTrue(os.path.exists(os.path.join(self.dir, "study_C.db")))   # この台本の記録
            a = E.tune_arm("A", self.df, ["x1", "x2"], self.stamp, time.time() + 3600)
            self.assertEqual(a["params"]["n_estimators"], 200)
            self.assertEqual(a["_cv"]["lr_range"], [0.01, 0.2])                    # 本番の範囲（200本）
            self.assertTrue(0.01 <= a["params"]["learning_rate"] <= 0.2)
            again = E.tune_arm("C", self.df, ["x1", "x2"], self.stamp, time.time() - 1)
            self.assertEqual(again["params"], rec["params"])                    # 上限を過ぎていても保存済みは読む

    def test_lgbm_上限で止めた探索は保存せず_次の回で続きからそろう(self):
        with model("lgbm", self.dir):
            key = E.tune_key("C", self.stamp)
            db, name = os.path.join(self.dir, "study_C.db"), f"{E.TAG}_C_{E.E146.sha(key)}"
            holder = {}
            sub = E.tune_rows("lgbm", self.df, "C", T(self.stamp["cutoff"]), self.stamp["a_start"])
            with E.guarded_study(time.time() - 1, holder, db=db, name=name, target=3):   # 上限を過ぎている: 1試行で止まる
                E.tuning.tune(sub, ["x1", "x2"], n_trials=3, n_splits=5, embargo_days=E.T.EMBARGO_DAYS,
                              scheme=E.tuning.PRODUCTION_CV, n_estimators=500, lr_bounds=(0.002, 0.12), verbose=False)
            self.assertEqual(E.trials_done(db, name), 1)
            self.assertFalse(os.path.exists(os.path.join(self.dir, "params_C.json")))
            rec = E.tune_arm("C", self.df, ["x1", "x2"], self.stamp, time.time() + 3600)
            self.assertEqual(rec["_trials"], 3)                               # 続きから2試行足してそろう
            self.assertEqual(rec["params"]["n_estimators"], 500)

    def test_ltr_Cの記録は500本(self):
        with model("ltr", self.dir):
            rec = E.tune_arm("C", self.df, ["x1", "x2"], self.stamp, time.time() + 3600)
            self.assertEqual(rec["params"]["n_estimators"], 500)
            self.assertTrue(0.002 <= rec["params"]["learning_rate"] <= 0.12)
            self.assertEqual(rec["_trials"], 3)
            self.assertIn("ndcg", rec["_cv"])
            self.assertIs(ltr.search_space, E.ltr.search_space)


class 窓(unittest.TestCase):
    def setUp(self):
        self.keep = (E.MODEL, E.TAG, E.CACHE, E.EXT_RAW, E.E146.fit_score)
        self.dir = tempfile.mkdtemp()
        E.configure("xgb")
        E.CACHE = self.dir
        self.seen = []

        def fake(model, frame, cols, params, seed, tr, te):
            self.seen.append((frame.loc[tr, "Date"].min(), int(te.sum()), TM.N_ESTIMATORS))
            return np.linspace(0, 1, int(te.sum()))

        E.E146.fit_score = fake
        d = pd.bdate_range("2012-01-02", "2024-12-31")
        self.frame = pd.DataFrame({"Date": np.repeat(d, 2), "Code": np.tile(["99990", "99991"], len(d)),
                                   "label": np.tile([0, 1], len(d)).astype(float), "x1": 0.0})

    def tearDown(self):
        E.MODEL, E.TAG, E.CACHE, E.EXT_RAW, E.E146.fit_score = self.keep
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_同じテストの行で_Aは始まりから_Cは昔の行も学び_木は腕の本数(self):
        a_start = T("2018-04-03")
        p = E.plan(self.frame, a_start, [0])
        self.assertTrue(p["use"].any())
        self.assertTrue((p["n_C"] >= p["n_A"]).all())
        oa = E.oof_unit("A", self.frame, ["x1"], {"a": 1}, 0, 42, p, a_start)
        n_a = len(self.seen)
        oc = E.oof_unit("C", self.frame, ["x1"], {"c": 1}, 0, 42, p, a_start)
        self.assertTrue(oa[["Date", "Code", "fold"]].equals(oc[["Date", "Code", "fold"]]))
        self.assertTrue(all(s[0] >= a_start and s[2] == 200 for s in self.seen[:n_a]))
        self.assertTrue(all(s[0] == T("2012-01-02") and s[2] == 500 for s in self.seen[n_a:]))
        again = E.oof_unit("C", self.frame, ["x1"], {"c": 1}, 0, 42, p, a_start, compute=False)
        self.assertTrue(again.equals(oc))                                    # 置いた結果を読む
        self.assertIsNone(E.oof_unit("C", self.frame, ["x1"], {"other": 1}, 0, 42, p, a_start, compute=False))

    def test_窓の表と_行が違えば止める(self):
        o = pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=400), "Code": "99990",
                          "label": np.tile([0, 1], 200), "score": np.linspace(0, 1, 400), "fold": 1})
        w = E.window_table({("A", 0): [o.copy()], ("C", 0): [o.copy()]}, [0])
        self.assertTrue(set(w.columns) >= {"fold", "shift", "A", "C"})
        self.assertEqual(len(w), 1)
        bad = o.copy()
        bad.loc[0, "Code"] = "99991"
        with self.assertRaises(SystemExit):
            E.window_table({("A", 0): [o], ("C", 0): [bad]}, [0])
        self.assertEqual(len(E.window_table({("A", 0): [o]}, [0])), 0)       # 片方だけなら表にしない


class 準備と入口(unittest.TestCase):
    def test_保管もデータの置き場も無ければ止める(self):
        keep = (E.ARCHIVE,)
        d = tempfile.mkdtemp()
        try:
            E.ARCHIVE = os.path.join(d, "none")
            with model("xgb", os.path.join(d, "cache")):
                with self.assertRaises(SystemExit):
                    E.prepare()
        finally:
            (E.ARCHIVE,) = keep
            shutil.rmtree(d, ignore_errors=True)

    def test_置いた表があれば読む(self):
        d = tempfile.mkdtemp()
        try:
            with model("cat", d):
                pd.DataFrame({"Code": ["99990"], "Date": [T("2019-01-04")], "label": [1.0]}).to_parquet(
                    os.path.join(d, "dataset_ext.parquet"), index=False)
                stamp = {"built_utc": "t", "rows": 1, "date_min": "2010-01-04", "date_max": "2019-01-04",
                         "a_start": "2018-04-03", "cutoff": "2018-01-01", "columns": ["x1"], "features_sig": "s"}
                with open(os.path.join(d, "stamp.json"), "w", encoding="utf-8") as fh:
                    json.dump(stamp, fh)
                self.assertEqual(E.prepare()["columns"], ["x1"])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_手元の置き場の指定はActionsでは止める(self):
        keep = os.environ.get("GITHUB_ACTIONS")
        os.environ["GITHUB_ACTIONS"] = "true"
        try:
            with self.assertRaises(SystemExit):
                E.main(["--model", "xgb", "--raw-dir", "/tmp/none", "--dry"])
        finally:
            if keep is None:
                os.environ.pop("GITHUB_ACTIONS", None)
            else:
                os.environ["GITHUB_ACTIONS"] = keep

    def test_探索の結果を丸めずに出して終わる(self):
        import io
        from contextlib import redirect_stdout

        d = tempfile.mkdtemp()
        try:
            with model("xgb", d):
                rec = {"params": {"learning_rate": 0.012345678901234567, "max_depth": 7, "n_estimators": 500},
                       "_cv": {"mean_pr_auc": 0.3595, "n_estimators": 500}, "_key": {"trees": 500}, "_trials": 100,
                       "_seconds": 37140, "_runs": 3}
                with open(os.path.join(d, "params_C.json"), "w", encoding="utf-8") as fh:
                    json.dump(rec, fh)
                buf = io.StringIO()
                keep = E.configure
                E.configure = lambda m: None                                   # 置き場は model() で決めたまま
                try:
                    with redirect_stdout(buf):
                        self.assertEqual(E.main(["--model", "xgb", "--export-params"]), 0)
                finally:
                    E.configure = keep
                lines = [x for x in buf.getvalue().splitlines() if x.startswith("[params] {")]
                self.assertEqual(len(lines), 1)                                # A は置き場に無い
                out = json.loads(lines[0][len("[params] "):])
                self.assertEqual(out["arm"], "C")
                self.assertEqual(out["params"]["learning_rate"], 0.012345678901234567)   # 丸めない
                self.assertEqual(out["params"]["n_estimators"], 500)
                self.assertEqual((out["trials"], out["runs"]), (100, 3))
                self.assertIn("A: 置き場に無い", buf.getvalue())
                os.remove(os.path.join(d, "params_C.json"))
                E.configure = lambda m: None
                try:
                    with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                        E.main(["--model", "xgb", "--export-params"])           # どちらも無ければ止める
                finally:
                    E.configure = keep
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_知らないモデルは止める(self):
        with self.assertRaises(SystemExit):
            E.main(["--model", "logit", "--dry"])


class 確かめ_今の本番対新しい本番(unittest.TestCase):
    """--verify-base（運用者の選択 2026-12-19「今の本番 対 新しい本番（推奨）」）。値は合成。"""

    def setUp(self):
        self.keep = (E.MODEL, E.TAG, E.CACHE, E.EXT_RAW, E.E146.fit_score)
        self.dir = tempfile.mkdtemp()
        E.configure("lgbm")
        E.CACHE = self.dir
        self.seen = []

        def fake(model, frame, cols, params, seed, tr, te):
            self.seen.append({"frame": id(frame), "tr_min": frame.loc[tr, "Date"].min(),
                              "tr_max": frame.loc[tr, "Date"].max(), "n_te": int(te.sum()), "trees": TM.N_ESTIMATORS,
                              "te_min": frame.loc[te, "Date"].min(), "te_max": frame.loc[te, "Date"].max()})
            return np.linspace(0, 1, int(te.sum()))

        E.E146.fit_score = fake
        d = pd.bdate_range("2012-01-02", "2024-12-31")
        self.ext = pd.DataFrame({"Date": np.repeat(d, 2), "Code": np.tile(["99990", "99991"], len(d)),
                                 "label": np.tile([0, 1], len(d)).astype(float), "x1": 0.0})
        # data-raw だけの表: A の始まりから。1銘柄だけ多い日がある（data-raw にだけある行）
        b = self.ext[self.ext["Date"] >= T("2018-04-03")]
        extra = b.iloc[:3].assign(Code="99992")
        self.base = pd.concat([b, extra], ignore_index=True).sort_values(["Date", "Code"]).reset_index(drop=True)

    def tearDown(self):
        E.MODEL, E.TAG, E.CACHE, E.EXT_RAW, E.E146.fit_score = self.keep
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_A0は実験160と同じ窓で_dataRawだけの行で学習と採点(self):
        a_start = T("2018-04-03")
        p = E.plan(self.ext, a_start, [0])
        oc = E.oof_unit("C", self.ext, ["x1"], {"c": 1}, 0, 42, p, a_start)
        n_c = len(self.seen)
        o0 = E.oof_unit_base(self.base, self.ext, ["x1"], {"a": 1}, 0, 42, p, a_start)
        a0 = self.seen[n_c:]
        self.assertEqual(set(o0["fold"]), set(oc["fold"]))                    # 同じ窓
        self.assertTrue(all(s["frame"] == id(self.base) for s in a0))          # data-raw だけの表で学習・採点
        self.assertTrue(all(s["tr_min"] >= a_start and s["trees"] == 200 for s in a0))
        for f, g in oc.groupby("fold"):                                       # 窓の中の日付は同じ範囲
            h = o0[o0["fold"] == f]
            self.assertEqual((h["Date"].min(), h["Date"].max()), (g["Date"].min(), g["Date"].max()))
        again = E.oof_unit_base(self.base, self.ext, ["x1"], {"a": 1}, 0, 42, p, a_start, compute=False)
        self.assertTrue(again.equals(o0))                                    # 置いた結果を読む
        self.assertIsNone(E.oof_unit_base(self.base, self.ext, ["x1"], {"b": 2}, 0, 42, p, a_start, compute=False))

    def test_同じ行にそろえて窓ごとに比べ_ラベルが食い違えば止める(self):
        rng = np.random.default_rng(0)
        n = 400
        o = pd.DataFrame({"Date": pd.bdate_range("2021-01-04", periods=n), "Code": "99990",
                          "label": np.tile([0, 1], n // 2), "fold": 1})
        c = o.assign(score=rng.random(n))
        a = o.assign(score=rng.random(n))
        a0 = pd.concat([o.assign(score=rng.random(n)),
                        pd.DataFrame({"Date": [T("2021-01-04")], "Code": ["99992"], "label": [1], "fold": [1],
                                      "score": [0.5]})], ignore_index=True)
        w, cnt = E.verify_windows({"A0": a0, "C": c, "A": a}, 0)
        self.assertEqual((cnt["A0"], cnt["C"], cnt["common"], cnt["label_mismatch"]), (n + 1, n, n, 0))
        self.assertTrue(set(w.columns) >= {"fold", "shift", "A0", "C", "A"})
        from sklearn.metrics import average_precision_score
        self.assertAlmostEqual(float(w["C"].iloc[0]), average_precision_score(c["label"], c["score"]))
        bad = c.copy()
        bad.loc[0, "label"] = 1 - bad.loc[0, "label"]
        with self.assertRaises(SystemExit):
            E.verify_windows({"A0": a0, "C": bad}, 0)

    def test_入口からつながり_ランキングは止める(self):
        seen = {}
        keep = E.verify_base
        E.verify_base = lambda shifts, seeds, budget: seen.update(shifts=shifts, seeds=seeds) or 0
        try:
            self.assertEqual(E.main(["--model", "lgbm", "--verify-base"]), 0)
        finally:
            E.verify_base = keep
            E.configure("lgbm")
            E.CACHE = self.dir
        self.assertEqual((seen["shifts"], seen["seeds"]), ([0, 2, 4], [42, 7, 123]))
        with model("ltr", self.dir), self.assertRaises(SystemExit):
            E.verify_base([0], [42], 10.0)

    def test_値の作りの違いを列ごと年ごとに数える(self):
        import io
        from contextlib import redirect_stdout

        d = pd.bdate_range("2018-04-02", "2024-12-31")
        b = pd.DataFrame({"Date": d, "Code": "99990", "same": 1.0, "old": 2.0, "new": 3.0})
        e = b.copy()
        e.loc[e["Date"] < T("2019-01-01"), "old"] = 9.0                       # 昔の行だけ違う
        e.loc[e["Date"] >= T("2024-06-03"), "new"] = 9.0                      # 直近も違う
        b.loc[b["Date"] >= T("2024-12-02"), "new"] = np.nan                   # 今の作りは欠測
        e.loc[e.index[:5], "same"] = 1.0 + 1e-9                               # 一致チェックの許容の中
        out, n = E.value_diffs(e, b, ["same", "old", "new"], T("2018-04-03"))
        self.assertEqual(n["rows"], int((d >= T("2018-04-03")).sum()))
        self.assertEqual(list(out["column"]), ["new", "old"])                 # 直近に違いのある列が先
        r = out.set_index("column")
        self.assertGreater(r.loc["new", "recent"], 0)
        self.assertEqual(r.loc["old", "recent"], 0)
        self.assertEqual(r.loc["new", "base_nan_ext_value"], int((d >= T("2024-12-02")).sum()))
        self.assertEqual(r.loc["old", "y2018"], int(((d >= T("2018-04-03")) & (d < T("2019-01-01"))).sum()))
        buf = io.StringIO()
        with redirect_stdout(buf):
            E.print_value_diffs(out, n)
        self.assertIn("直近400日にも違う行がある列 1本", buf.getvalue())

    def test_確かめの回は探索の値も丸めずに出す(self):
        calls = []
        with mock.patch.object(E, "export_params", side_effect=lambda: calls.append("export") or 0), \
                mock.patch.object(E, "prepare", side_effect=SystemExit("stop")):
            with self.assertRaises(SystemExit):
                E.verify_base([0], [42], 10.0)
        self.assertEqual(calls, ["export"])

    def test_dataRawだけの学習データが無ければ止める(self):
        keep = E.BASE_DATASET
        E.BASE_DATASET = os.path.join(self.dir, "none.parquet")
        try:
            with self.assertRaises(SystemExit):
                E.base_frame("lgbm")
        finally:
            E.BASE_DATASET = keep


if __name__ == "__main__":
    unittest.main()
