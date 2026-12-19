#!/usr/bin/env python3
"""
週次の探索の試行回数と、前回の最良から始める作り（research/tune_budget.py。運用者の依頼 2026-12-14「初回のみ optuna の
試行回数を 100 にして、以降はそれを初期値として、optuna の試行回数を 30 にしてほしい」。選択: 8本すべて・初回は 12/19 の
週次・初期値は「前回の最良を最初に測る」・100 に戻すのは「列やラベルが変わった週」）。

- 前の探索が無い・列／目的変数／木の本数／分割／目的関数が違う・前回の最良が今の範囲の外・手で指定 → 100試行・前回の最良は使わない
- それ以外 → 25試行・1試行目に前回の最良（探索する名前だけ）を、その週のデータで測る
- 4つの探索の道筋（+10% の lgbm・追加モデル5本・ランキング学習2本）が、この決め方で回数と1試行目を決める

値はどれも作りもの。

  python3 tests/test_tune_budget.py
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import features as F  # noqa: E402
import label_specs as LS  # noqa: E402
import ltr  # noqa: E402
import tune_budget as TB  # noqa: E402
import tuning  # noqa: E402
import tuning_multi as TM  # noqa: E402


def lgbm_dists():
    lo, hi = tuning.lr_range(tuning.SEARCH_N_ESTIMATORS)
    return TB.space_of(lambda t: tuning.lgbm_space(t, lo, hi))


GOOD = {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 50, "subsample": 0.8,
        "colsample_bytree": 0.5, "reg_alpha": 0.01, "reg_lambda": 0.1}


def frame(start="2018-04-02", end="2023-08-31", per_day=3, seed=0):
    """探索に通せる作りものの表（2列・正例率 約18%）。"""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    n = len(days) * per_day
    x = rng.normal(size=n)
    return pd.DataFrame({"Date": np.repeat(days, per_day),
                         "Code": [f"{i % 50:04d}0" for i in range(n)],
                         "label": ((x + rng.normal(size=n)) > 1.0).astype(int),
                         "market_cap": rng.lognormal(5, 1, n), "x": x})


class TestPlan(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((TB.FULL_TRIALS, TB.WARM_TRIALS, TB.FORCE_ENV), (100, 25, "TUNE_FULL"))

    def test_full_when_no_previous(self):
        p = TB.plan(None, [], lgbm_dists(), env={})
        self.assertEqual((p.n_trials, p.warm, p.mode), (100, None, "full"))
        self.assertIn("初回", p.reason)
        self.assertEqual(p.record(), {"trial_mode": "full", "trial_reason": p.reason})

    def test_warm_with_previous_best_only_searched_names(self):
        prev = {**GOOD, "boosting_type": "gbdt", "n_estimators": 200, "subsample_freq": 1, "verbose": -1}
        p = TB.plan(prev, [("列", "s", "s")], lgbm_dists(), env={})
        self.assertEqual((p.n_trials, p.mode), (25, "warm"))
        self.assertEqual(p.warm, GOOD)                               # 固定の名前は入れない
        self.assertEqual(p.record()["trial_mode"], "warm")

    def test_full_when_columns_or_label_change(self):
        p = TB.plan(GOOD, [("列", "old", "new")], lgbm_dists(), env={})
        self.assertEqual((p.n_trials, p.warm), (100, None))
        self.assertIn("列", p.reason)
        p = TB.plan(GOOD, [("列", "s", "s"), ("目的変数の定義", {"k": 10}, {"k": 15})], lgbm_dists(), env={})
        self.assertEqual(p.n_trials, 100)
        self.assertIn("目的変数", p.reason)

    def test_json_round_trip_is_the_same(self):
        """記録は JSON に書いて読み戻す（タプルは list になる）。それで「違う」と言わない。"""
        spec = {"name": "x", "horizon": (1, 20)}
        back = json.loads(json.dumps(spec))
        p = TB.plan(GOOD, [("目的変数の定義", back, spec)], lgbm_dists(), env={})
        self.assertEqual(p.mode, "warm")

    def test_full_when_previous_best_is_outside_the_space(self):
        p = TB.plan({**GOOD, "num_leaves": 500}, [], lgbm_dists(), env={})
        self.assertEqual(p.n_trials, 100)
        self.assertIn("num_leaves", p.reason)
        p = TB.plan({k: v for k, v in GOOD.items() if k != "reg_alpha"}, [], lgbm_dists(), env={})
        self.assertIn("reg_alpha", p.reason)

    def test_forced_full(self):
        p = TB.plan(GOOD, [], lgbm_dists(), env={"TUNE_FULL": "1"})
        self.assertEqual((p.n_trials, p.warm), (100, None))
        self.assertIn("手で", p.reason)
        for v in ("", "0", "no"):
            self.assertFalse(TB.forced({"TUNE_FULL": v}))
        self.assertTrue(TB.forced({"TUNE_FULL": "yes"}))

    def test_explicit(self):
        p = TB.explicit(7)
        self.assertEqual((p.n_trials, p.warm, p.mode), (7, None, "full"))

    def test_space_names(self):
        self.assertEqual(sorted(lgbm_dists()), sorted(GOOD))
        self.assertEqual(sorted(TB.space_of(ltr.search_space)), sorted(GOOD))
        for algo in ("xgb", "cat", "lgbm"):
            self.assertTrue(TB.space_of(TM.SPACES[algo]))


class TestEnqueue(unittest.TestCase):
    def test_first_trial_is_the_previous_best(self):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        warm = {"x": 0.3}
        TB.enqueue(study, warm)
        study.optimize(lambda t: -(t.suggest_float("x", 0, 1) - 0.3) ** 2, n_trials=4)
        self.assertEqual(study.trials[0].params, warm)
        r = TB.warm_result(study.trials, warm, study.best_trial.number)
        self.assertEqual(r, {"warm_value": 0.0, "best_is_warm": True})
        self.assertEqual(TB.warm_result(study.trials, None, 0), {})
        TB.enqueue(study, None)                                         # full なら何もしない
        self.assertEqual(len(study.get_trials(states=(optuna.trial.TrialState.WAITING,))), 0)


class TestLgbmTune(unittest.TestCase):
    def test_warm_start_records_the_previous_best(self):
        df = frame()
        tuning.tune(df, ["x"], n_trials=2, scheme="year_cap_date", verbose=False, warm=GOOD, n_splits=3)
        cv = tuning.LAST_CV
        self.assertEqual((cv["n_trials"], cv["warm_start"]), (2, True))
        self.assertIsNotNone(cv["warm_value"])
        self.assertIsInstance(cv["best_is_warm"], bool)
        tuning.tune(df, ["x"], n_trials=1, scheme="year_cap_date", verbose=False, n_splits=3)
        self.assertFalse(tuning.LAST_CV["warm_start"])
        self.assertNotIn("warm_value", tuning.LAST_CV)

    def test_plan_for_production_preset(self):
        import run_tuning as R
        cols = ["x", "market_cap"]
        spec = LS.for_model("lgbm")
        prev = {**GOOD, "boosting_type": "gbdt", "n_estimators": tuning.SEARCH_N_ESTIMATORS,
                "_features_sig": F.signature(cols),
                "_cv": {"label_spec": json.loads(json.dumps(spec)), "n_estimators": tuning.SEARCH_N_ESTIMATORS,
                        "scheme": tuning.PRODUCTION_CV, "objective": tuning.PRODUCTION_OBJECTIVE}}
        p = R.plan_for(prev, cols, spec, tuning.PRODUCTION_CV, tuning.PRODUCTION_OBJECTIVE, "classifier")
        self.assertEqual((p.n_trials, p.warm), (25, GOOD))
        # 列が変わった週（12/19 の 373列 -> 420列 のような）は 100
        p = R.plan_for(prev, cols + ["y"], spec, tuning.PRODUCTION_CV, tuning.PRODUCTION_OBJECTIVE, "classifier")
        self.assertEqual((p.n_trials, p.warm), (100, None))
        # 前の記録が無い鍵（新しい列のプリセット）は 100
        self.assertEqual(R.plan_for(None, cols, spec, tuning.PRODUCTION_CV, tuning.PRODUCTION_OBJECTIVE,
                                    "classifier").n_trials, 100)
        # 木の本数が違う探索も 100
        prev2 = json.loads(json.dumps(prev))
        prev2["_cv"]["n_estimators"] = 200                          # 2026-12-19 の週次までの本数（今は 500）
        self.assertEqual(R.plan_for(prev2, cols, spec, tuning.PRODUCTION_CV, tuning.PRODUCTION_OBJECTIVE,
                                    "classifier").n_trials, 100)


class TestMultiTune(unittest.TestCase):
    def test_plan_for_extra_models(self):
        import e15_tune_all as E
        sig = "sig1"
        for algo in ("xgb", "cat_k15"):
            dists = TB.space_of(TM.SPACES[TM.base_algo(algo)])
            best = {}
            for k, d in dists.items():
                lo = getattr(d, "low", None)
                best[k] = d.choices[0] if hasattr(d, "choices") else lo
            prev = {"params": best,
                    "_cv": {"features_sig": sig, "label_spec": json.loads(json.dumps(LS.for_model(algo))),
                            "n_estimators": TM.N_ESTIMATORS, "scheme": TM.tuning.PRODUCTION_CV,
                            "objective": TM.tuning.PRODUCTION_OBJECTIVE}}
            p = E.plan_for(algo, prev, sig)
            self.assertEqual((p.n_trials, p.mode), (25, "warm"), algo)
            self.assertEqual(p.warm, best)
            self.assertEqual(E.plan_for(algo, prev, "sig2").n_trials, 100)        # 列が変わった
            self.assertEqual(E.plan_for(algo, {}, sig).n_trials, 100)              # 前の探索が無い
            with mock.patch.dict(os.environ, {"TUNE_FULL": "1"}):
                self.assertEqual(E.plan_for(algo, prev, sig).n_trials, 100)        # 手で指定

    def test_warm_start_and_same_week_resume(self):
        """新しい study だけ前回の最良を入れる。同じ週のやり直し（完了済みの試行を引き継ぐ）では入れ直さない。"""
        df = frame()
        warm = {"learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 40, "subsample": 0.9,
                "colsample_bytree": 0.7, "reg_alpha": 0.001, "reg_lambda": 0.01}
        self.assertEqual(sorted(warm), sorted(TB.space_of(TM.SPACES["lgbm"])))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(TM, "STUDY_DB", os.path.join(tmp, "s.db")):
            out = TM.tune("lgbm", df, ["x"], n_trials=2, n_splits=3, verbose=False, warm=warm)
            cv = out["_cv"]
            self.assertEqual((cv["n_trials"], cv["warm_start"]), (2, True))
            self.assertIsNotNone(cv["warm_value"])
            out2 = TM.tune("lgbm", df, ["x"], n_trials=3, n_splits=3, verbose=False, warm=warm)
            import optuna
            st = optuna.load_study(study_name=TM.study_name("lgbm", 3, str(df["Date"].max().date()), ["x"],
                                                            TM.tuning.PRODUCTION_CV, TM.tuning.PRODUCTION_OBJECTIVE),
                                   storage=f"sqlite:///{os.path.join(tmp, 's.db')}")
            same = [t for t in st.trials if all(t.params.get(k) == v for k, v in warm.items())]
            self.assertEqual(len(same), 1)                    # 前回の最良は1回だけ測る
            self.assertEqual(len(st.trials), 3)
            self.assertEqual(out2["_cv"]["warm_value"], cv["warm_value"])


class TestWorkflow(unittest.TestCase):
    def setUp(self):
        import yaml
        with open(os.path.join(ROOT, ".github", "workflows", "retrain-weekly.yml"), encoding="utf-8") as fh:
            self.text = fh.read()
            self.wf = yaml.safe_load(self.text)

    def test_input_and_env(self):
        inp = self.wf[True]["workflow_dispatch"]["inputs"] if True in self.wf else self.wf["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(inp["full_tune"]["default"], "no")
        self.assertEqual(inp["full_tune"]["options"], ["no", "yes"])
        job = self.wf["jobs"]["retrain"]
        self.assertEqual(job["env"]["TUNE_FULL"], "${{ inputs.full_tune == 'yes' && '1' || '' }}")
        self.assertEqual(job["timeout-minutes"], 355)

    def test_no_fixed_trial_count(self):
        """基準モデルの探索は試行回数を渡さない（週次の決め方に任せる）。ほかの探索も回数を渡さない。"""
        steps = {s.get("name"): s for s in self.wf["jobs"]["retrain"]["steps"]}
        self.assertNotIn("--n-trials", steps["Tune"]["run"])
        self.assertIn("python3 research/run_tuning.py --cv year_cap_date", steps["Tune"]["run"])
        self.assertNotIn("--trials", steps["Tune ranking model"]["run"])
        self.assertNotIn("--trials", steps["Tune 5-day ranking model"]["run"])
        self.assertEqual(steps["Tune extra models (opt-in)"]["timeout-minutes"], 300)


if __name__ == "__main__":
    unittest.main()
