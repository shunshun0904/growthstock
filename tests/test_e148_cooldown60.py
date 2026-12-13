#!/usr/bin/env python3
"""
実験148（research/exp/e148_cooldown60.py）の部品。データには触らない（作りものの表で確かめる）。

- 決めたこと: LightGBM だけ・探索は本番の週次と同じ（50試行・5分割・year_cap_date・PR-AUC）・ずらし 0/2/4・種3つ・
  判定は実験90 と同じ（§7 / 規則の B−A / 軽い代わり）・土台は回した時点の既定 373列（名前で固定）・本番の間隔は 20 のまま
- 母集団: D60 = D20 のうち base_length が 60 を超えるか欠測。build_dataset の関数で間隔を 60 にした新規ブレイクと一致する
- 対照 P: 暦月ごとに D60 と同じ件数を無作為に（種を固定）
- 差の区間: 点推定は直接の計算と一致し、区間はそれを含む
- 判定: (ii) は平均が正・過半・月あたりの件数が半分以上、(iii) は B の SE の範囲
- 一通り: 作りものの表で、探索（差し替え）→ 腕ごとの out-of-fold → 規則の成績 → 報告が最後まで通る。学習の行は腕どおり。
  2回目は保存した探索・out-of-fold を読む。上限を過ぎたら新しい計算を始めない

  python3 -m unittest tests.test_e148_cooldown60
"""
import contextlib
import io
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
sys.path.insert(0, os.path.join(ROOT, "tests"))

import e148_cooldown60 as E  # noqa: E402
import build_dataset as B  # noqa: E402
import features as F  # noqa: E402
import tuning  # noqa: E402


class TestDecided(unittest.TestCase):
    def test_decided_before_running(self):
        self.assertEqual(E.ALGO, "lgbm")                                        # 運用者「lgbmのみでいい」
        self.assertEqual((E.N_TRIALS, E.N_SPLITS), (50, 5))                     # 本番の週次と同じ探索
        self.assertEqual(E.CV_SCHEME, tuning.PRODUCTION_CV)
        self.assertEqual(E.CV_SCHEME, "year_cap_date")
        self.assertEqual(E.CV_OBJECTIVE, "pr_auc")
        self.assertEqual(E.SHIFTS, (0, 2, 4))
        self.assertEqual(E.SEEDS, (42, 7, 123))
        self.assertEqual(E.PROD_SEED, 42)
        self.assertEqual((E.NOW_GAP, E.NEW_GAP), (20, 60))
        self.assertEqual(E.ARMS, ("A", "B", "C", "P"))
        self.assertEqual(E.POP_OF, {"A": "D20", "B": "D60", "C": "D60", "P": "D20"})
        self.assertEqual(E.PARAMS_OF, {"A": "A", "B": "B", "C": "A", "P": "A"})
        self.assertEqual(E.SUBSET_SEED, 20261208)
        self.assertEqual((E.RULE_LINE, E.TP, E.EQUIV_SE), (95.0, 10.0, 1.0))
        # 回した時点の既定（373列）。2026-12-19 の週次から本番の既定は有報47列を含む420列（§124）。この実験は373列のまま
        self.assertEqual(E.BASE_PRESET, F.FINANCIAL_PRESET)
        self.assertEqual(len(F.columns(E.BASE_PRESET)), 373)

    def test_production_default_is_untouched(self):
        self.assertEqual(B.BREAKOUT_COOLDOWN, 20)                               # 本番は変えない


class TestPopulation(unittest.TestCase):
    def test_gap_mask(self):
        df = pd.DataFrame({"base_length": [21, 60, 61, np.nan, 368, 40]})
        np.testing.assert_array_equal(E.gap_mask(df), [False, False, True, True, True, False])
        np.testing.assert_array_equal(E.gap_mask(df, 20), [True, True, True, True, True, True])

    def test_check_population(self):
        ok = pd.DataFrame({"base_length": [21, 61, np.nan, 400]})
        with contextlib.redirect_stdout(io.StringIO()):
            out = E.check_population(ok)
        self.assertEqual((out["rows"], out["base_le_gap"], out["base_missing"], out["d60"]), (4, 0, 1, 3))
        bad = pd.DataFrame({"base_length": [20, 61]})                          # 間隔20 の表に 20 以下は無いはず
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            E.check_population(bad)
        with mock.patch.object(E.B, "BREAKOUT_COOLDOWN", 60), self.assertRaises(SystemExit):
            E.check_population(ok)                                             # 間隔60 で作った表からは導かない

    def test_derived_population_matches_a_60_day_build(self):
        """build_dataset の関数で、間隔60 の新規ブレイク = 間隔20 の新規ブレイクのうち base_length > 60 か欠測。"""
        from build_dataset import LabelConfig, add_breakout_context, mark_new_highs, price_panel
        from test_dataset import make_bars

        rng = np.random.default_rng(0)
        bars = pd.concat([make_bars(list(100 * np.cumprod(1 + rng.normal(0.0008, 0.02, 700))), code=c)
                          for c in ("10010", "10020", "10030")], ignore_index=True)
        panel = price_panel(bars, LabelConfig(high_window=20))
        p20 = mark_new_highs(panel.copy(), cooldown=20, on_high=True)
        p60 = mark_new_highs(panel.copy(), cooldown=60, on_high=True)
        ctx = add_breakout_context(p20.copy())
        f20 = p20["is_fresh_break"].to_numpy(dtype=bool)
        f60 = p60["is_fresh_break"].to_numpy(dtype=bool)
        self.assertGreater(int((f20 & ~f60).sum()), 0)                          # 外れる行がある（自明でない）
        self.assertGreater(int(f60.sum()), 0)
        np.testing.assert_array_equal(f20 & E.gap_mask(ctx), f60)
        with contextlib.redirect_stdout(io.StringIO()):
            E.check_population(ctx[f20])                                        # 間隔20 の行は base_length > 20 か欠測

    def test_placebo_mask_matches_monthly_counts_and_is_seeded(self):
        rng = np.random.default_rng(1)
        d = pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 365, 2000), unit="D")
        df = pd.DataFrame({"Date": d})
        m60 = rng.random(2000) < np.where(d.month < 6, 0.75, 0.5)              # 月で割合が違う
        mp = E.placebo_mask(df, m60)
        self.assertEqual(int(mp.sum()), int(m60.sum()))
        ym = df["Date"].dt.to_period("M")
        pd.testing.assert_series_equal(pd.Series(mp).groupby(ym.to_numpy()).sum(),
                                       pd.Series(m60).groupby(ym.to_numpy()).sum())
        np.testing.assert_array_equal(mp, E.placebo_mask(df, m60))
        self.assertFalse(np.array_equal(mp, E.placebo_mask(df, m60, seed=1)))
        self.assertFalse(np.array_equal(mp, m60))


class TestBlockDiff(unittest.TestCase):
    def test_point_estimates_and_interval(self):
        rng = np.random.default_rng(2)
        n = 3000
        blocks = rng.integers(0, 120, n)
        keep = rng.random(n) < 0.6
        v = rng.normal(0, 1, n) + keep * 0.3
        v[::50] = np.nan                                                       # 欠測は数えない
        r = E.block_diff(v, keep, blocks, n=300)
        ok = np.isfinite(v)
        self.assertAlmostEqual(r["keep_minus_drop"], v[keep & ok].mean() - v[~keep & ok].mean(), places=10)
        self.assertAlmostEqual(r["keep_minus_all"], v[keep & ok].mean() - v[ok].mean(), places=10)
        self.assertEqual(r["blocks"], 120)
        self.assertLess(r["ci_drop"][0], r["keep_minus_drop"])
        self.assertGreater(r["ci_drop"][1], r["keep_minus_drop"])
        self.assertGreater(r["ci_drop"][0], 0)                                 # 本当に差があれば 0 を含まない
        r0 = E.block_diff(rng.normal(size=n), keep, blocks, n=300)
        self.assertLess(r0["ci_drop"][0], 0)
        self.assertGreater(r0["ci_drop"][1], 0)


def label_frame(seed=3, n=1500):
    """■1 に要る列を持つ作りものの表（ラベルは label_specs で引ける形）。"""
    rng = np.random.default_rng(seed)
    d = pd.to_datetime("2019-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D")
    rise = rng.normal(0.05, 0.08, n)
    df = pd.DataFrame({"Code": [f"{1000 + i % 30}0" for i in range(n)], "Date": d,
                       "future_rise": rise, "end_level": rise * 0.6 + rng.normal(0, 0.02, n),
                       "uptrend_end": rng.random(n) < 0.7, "entry_price": 100.0,
                       "base_length": np.where(rng.random(n) < 0.15, np.nan, rng.integers(21, 500, n)),
                       "ret_o1_20": rng.normal(0.004, 0.1, n), "ret_o1_40": rng.normal(0.009, 0.14, n),
                       "ret_o1_60": rng.normal(0.017, 0.17, n), "tp10c": rng.normal(0.4, 8, n),
                       "sales_growth_sym_q0": rng.normal(5, 20, n), "eps_growth_sym_q0": rng.normal(5, 40, n),
                       "days_since_disc": rng.integers(0, 90, n).astype(float)})
    df["label"] = E.LS.labels(df, "lgbm")
    return df.sort_values(["Date", "Code"]).reset_index(drop=True)


class TestLabelTables(unittest.TestCase):
    def test_prints_every_part(self):
        df = label_frame()
        m60 = E.gap_mask(df)
        days = pd.bdate_range(df["Date"].min(), df["Date"].max())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = E.label_tables(df, m60, days, boot=100)
        text = buf.getvalue()
        for s in ("■ 1. ラベルの比率", "差の95%区間", "年別", "base_length", "実収益", "1日あたりの候補数", "業績・決算の形"):
            self.assertIn(s, text)
        g = out["groups"]
        self.assertEqual(g["D20"]["rows"], len(df))
        self.assertEqual(g["D60"]["rows"] + g["only20"]["rows"], len(df))
        self.assertAlmostEqual(g["D20"]["pos10"], df["label"].mean() * 100)
        self.assertEqual(sum(b["rows"] for b in out["bands"].values()), len(df))
        self.assertEqual(out["bands"][E.NO_BASE]["rows"], int(df["base_length"].isna().sum()))
        self.assertEqual(sum(y["rows20"] for y in out["by_year"].values()), len(df))
        self.assertIn("+10%指値", out["returns"])
        self.assertNotIn("1001", text)                                         # 銘柄は出さない

    def test_skips_earnings_when_columns_are_missing(self):
        df = label_frame().drop(columns=["days_since_disc"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = E.label_tables(df, E.gap_mask(df), pd.bdate_range("2019-01-01", "2021-12-31"), boot=50)
        self.assertIn("列が無いので飛ばす", buf.getvalue())
        self.assertEqual(out["earnings"], {})


class TestJudge(unittest.TestCase):
    def test_rule(self):
        d = {"n": 9, "mean": 0.8, "se": 0.4, "wins": 5}
        self.assertTrue(E.judge_rule(d, 10.0, 6.0)["pass"])
        self.assertFalse(E.judge_rule({**d, "wins": 4}, 10.0, 6.0)["pass"])     # 過半（5）に届かない
        self.assertFalse(E.judge_rule({**d, "mean": -0.1}, 10.0, 6.0)["pass"])
        j = E.judge_rule(d, 10.0, 4.9)                                          # 件数が A の半分に届かない
        self.assertTrue(j["ret_ok"])
        self.assertFalse(j["count_ok"] or j["pass"])
        self.assertFalse(E.judge_rule({"n": 0}, 10.0, 6.0)["pass"])

    def test_verdict_follows_the_decided_reading(self):
        self.assertIn("間隔を 60営業日にする案", E.verdict_message(True, True, False))
        self.assertIn("間隔を 60営業日にする案", E.verdict_message(True, True, True))
        for i, ii in ((True, False), (False, True), (False, False)):
            self.assertIn("規則に「直前60営業日に更新なし」を足す案だけ", E.verdict_message(i, ii, True))
            self.assertIn("本番は変えない", E.verdict_message(i, ii, False))

    def test_filter(self):
        b = {"mean": 2.0, "se": 0.5}
        self.assertTrue(E.judge_filter({"mean": 1.6}, b))                      # 2.0 − 1 × 0.5 = 1.5 以上
        self.assertFalse(E.judge_filter({"mean": 1.4}, b))
        self.assertFalse(E.judge_filter({"mean": float("nan")}, b))


def make_frame(seed=0, per_day=4):
    """2015〜2023年の作りものの表（窓が本番と同じ作りで切れる長さ）。base_length は 15% 欠測。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-05", "2023-12-29")
    n = len(dates) * per_day
    df = pd.DataFrame({"Code": [f"{1000 + i % per_day}0" for i in range(n)], "Date": np.repeat(dates, per_day)})
    for j in range(4):
        df[f"b{j}"] = rng.normal(size=n)
    df["label"] = (df["b1"] + rng.normal(0, 1.0, n) > 1.0).astype(float)
    df["base_length"] = np.where(rng.random(n) < 0.15, np.nan, rng.integers(21, 400, n).astype(float))
    df["ret_o1_20"] = rng.normal(0.01, 0.1, n)
    df["ret_o1_40"] = rng.normal(0.01, 0.15, n)
    df["hit10"] = (rng.random(n) < 0.3).astype(float)
    df["tp10c"] = np.where(df["hit10"] > 0, 10.0, rng.normal(-1, 8, n))
    df["Date"] = df["Date"].astype("datetime64[ns]")
    return df


SMALL = {"objective": "binary", "n_estimators": 8, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 20,
         "verbose": -1, "n_jobs": 1, "random_state": 0}
COLS = ["b0", "b1", "b2", "b3"]


def fake_tune(sub, cols, **kw):
    tuning.LAST_CV = {"mean_pr_auc": 0.3, "std": 0.02, "mean_roc_auc": 0.6, "fold_scores": [0.3] * 5}
    return dict(SMALL)


class TestRunAndReport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.df = make_frame(1)
        self.m60 = E.gap_mask(self.df)
        self.mp = E.placebo_mask(self.df, self.m60)
        self.stamp = {"rows": len(self.df), "key": E.data_key(self.df)}
        self.cutoff = pd.Timestamp("2022-12-31")
        self.patches = [mock.patch.object(E, "OOF_DIR", self.tmp), mock.patch.object(E, "TAG", "t148"),
                        mock.patch.object(E, "DEADLINE", None), mock.patch.object(E, "TIMED_OUT", False)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_once(self):
        with mock.patch.object(E.tuning, "tune", side_effect=fake_tune):
            return E.run(self.df, COLS, self.m60, self.mp, self.cutoff, 2, [0, 2], [42], self.stamp)

    def test_end_to_end(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = self.run_once()
            k60 = E.keys_of(self.df[self.m60])
            s = E.report(res, [0, 2], [42], self.stamp, {}, k60, None, None, dict(SMALL))
        out = buf.getvalue()
        self.assertTrue(res["complete"])
        self.assertIn("テストの行が腕どうしで同じ → 同じ", out)
        for sec in ("■ 2. 探索の CV", "■ 3. 本番と同じ作り", "■ 4. 窓ごとの差", "■ 5. §7", "■ 7. 判定のまとめ",
                    "■ 8. 窓ごとの値"):
            self.assertIn(sec, out)
        self.assertIn("本番の lgbm_params.json と A: 同じ", out)
        self.assertEqual(set(res["recs"]), {"A", "B"})
        self.assertEqual(res["recs"]["B"]["_rows"],
                         int((self.m60 & (self.df["Date"] <= self.cutoff).to_numpy()).sum()))   # B は D60 の行で探索
        self.assertIn("pass", s["judge7"])
        self.assertGreater(len(s["per_window"]), 0)
        # 評価は D60 の行だけ
        k60 = E.keys_of(self.df[self.m60])
        self.assertTrue(E.keys_of(E.on_rows(res["prod"]["A"], k60)).isin(k60).all())
        with open(os.path.join(self.tmp, "t148_summary.json"), encoding="utf-8") as fh:
            self.assertIn("verdict", json.load(fh))
        # 2回目は保存した探索・out-of-fold を読む（探索も学習もしない）
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(E.tuning, "tune", side_effect=RuntimeError("tuned again")), \
                mock.patch.object(E.E41, "oof_folds", side_effect=RuntimeError("trained again")):
            res2 = E.run(self.df, COLS, self.m60, self.mp, self.cutoff, 2, [0, 2], [42], self.stamp)
        for k in res["oofs"]:
            np.testing.assert_allclose(res["oofs"][k]["score"].to_numpy(), res2["oofs"][k]["score"].to_numpy())

    def test_training_rows_follow_the_arm(self):
        seen = []
        real = E.E41.oof_folds

        def spy(algo, d, c, params, seed, folds, train_mask=None):
            seen.append(None if train_mask is None else np.asarray(train_mask, dtype=bool).copy())
            return real(algo, d, c, params, seed, folds, train_mask=train_mask)

        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(E.E41, "oof_folds", side_effect=spy):
            self.run_once()
        # 本番と同じ作り（ずらし0・種42）の4腕 → ずらし0 はそれを読む → ずらし2 の4腕
        self.assertEqual(len(seen), 8)
        for k, arm in enumerate(E.ARMS * 2):
            want = E.masks_of(self.m60, self.mp)[arm]
            if want is None:
                self.assertIsNone(seen[k])
            else:
                np.testing.assert_array_equal(seen[k], want)

    def test_tuning_uses_only_rows_up_to_the_cutoff(self):
        subs = []

        def grab(sub, cols, **kw):
            subs.append(sub)
            return fake_tune(sub, cols, **kw)

        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(E.tuning, "tune", side_effect=grab):
            E.run(self.df, COLS, self.m60, self.mp, self.cutoff, 2, [0], [42], self.stamp)
        self.assertEqual(len(subs), 2)
        a, b = subs
        self.assertLessEqual(a["Date"].max(), self.cutoff)
        self.assertLessEqual(b["Date"].max(), self.cutoff)
        self.assertTrue(E.gap_mask(b).all())                                   # B は D60 の行だけ
        self.assertGreater(len(a), len(b))

    def test_nothing_new_after_the_deadline(self):
        with mock.patch.object(E, "DEADLINE", time.time() - 1), \
                mock.patch.object(E.tuning, "tune", side_effect=RuntimeError("tuned")), \
                mock.patch.object(E.E41, "oof_folds", side_effect=RuntimeError("trained")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = E.run(self.df, COLS, self.m60, self.mp, self.cutoff, 2, [0], [42], self.stamp)
                E.report(res, [0], [42], self.stamp, {}, E.keys_of(self.df[self.m60]), None, None, None)
        self.assertFalse(res["complete"])
        self.assertEqual(res["prod"], {})
        self.assertIn("まだそろっていない", buf.getvalue())


def synthetic_oof(seed, n_folds=4, per_day=5, days=40, first_fold=1):
    """
    fold ごとに日付が分かれた合成の out-of-fold。後の窓ほどスコアが高い（前向きの百分位が 95 を超える行が出る）。
    D60 の行（5銘柄のうち4銘柄）だけでも、窓3 の前の窓に百分位の下限（200行）が残る長さにする。
    """
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.bdate_range("2021-06-01", periods=n_folds * days)
    for f in range(n_folds):
        for d in dates[f * days:(f + 1) * days]:
            for c in range(per_day):
                y = int(rng.random() < 0.25)
                rows.append({"Code": f"{1000 + c}0", "Date": d, "label": y, "fold": f + first_fold,
                             "score": f + y * 0.4 + rng.random(), "ret_o1_20": rng.normal(0.01 + 0.03 * y, 0.05),
                             "ret_o1_40": rng.normal(0.01 + 0.04 * y, 0.07)})
    return pd.DataFrame(rows)


def synthetic_bars(codes, start="2021-05-01", periods=240, seed=3):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=periods)
    parts = []
    for i, c in enumerate(codes):
        px = 1000 * (1 + 0.1 * i) * np.cumprod(1 + rng.normal(0.0005, 0.02, periods))
        parts.append(pd.DataFrame({"Date": days, "Code": c, "AdjO": px * (1 + rng.normal(0, 0.003, periods)),
                                   "AdjH": px * (1 + np.abs(rng.normal(0.01, 0.01, periods))), "AdjC": px}))
    return pd.concat(parts, ignore_index=True)


class TestStrategy(unittest.TestCase):
    def setUp(self):
        base = synthetic_oof(7)
        self.codes = sorted(base["Code"].unique())
        self.bars = synthetic_bars(self.codes)
        self.bar_days = list(pd.to_datetime(np.sort(self.bars["Date"].unique())))
        self.prod = {}
        for i, arm in enumerate(E.ARMS):
            o = base.copy()
            o["score"] = o["score"] + np.random.default_rng(i).random(len(o)) * 0.1
            self.prod[arm] = o
        d60 = base[base["Code"] != self.codes[0]]                               # 1銘柄は D20 だけ
        self.k60 = E.keys_of(d60)
        self.frames = {"D20": base[["Code", "Date"]], "D60": d60[["Code", "Date"]]}

    def test_each_arm_on_its_own_population(self):
        with contextlib.redirect_stdout(io.StringIO()):
            st = E.strategy(self.prod, self.frames, self.k60, self.bars, self.bar_days)
        for arm in E.ARMS:
            self.assertIn("rule", st[arm])
            self.assertGreater(st[arm]["rule"]["n"], 0)
            self.assertEqual(st[arm]["windows"], [3, 4])                       # 前の窓が2つ以上ある窓だけ
        # B・C は D60 の行だけ、A は D20 の全行（D60 の行 + D20 だけの行）
        self.assertLess(st["B"]["rows"], st["A"]["rows"])
        self.assertEqual(st["A"]["rule_common"]["n"] + st["A"]["rule_other"]["n"], st["A"]["rule"]["n"])
        self.assertIn("trade_common", st["A"])
        for key in ("C-A", "P-A", "C-P", "B-A", "B-C", "A60-A", "B-A60"):
            self.assertIn(key, st["pairs"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            j = E.strategy_report(st, None)
        self.assertIn("■ 6. 規則の成績", buf.getvalue())
        self.assertEqual(set(j), {"rule", "filter_equiv"})

    def test_reference_over_shifts(self):
        oofs = {(sh, arm): o for sh in (0, 2) for arm, o in self.prod.items()}
        with contextlib.redirect_stdout(io.StringIO()):
            ref = E.strategy_shifts(oofs, [0, 2], self.frames, self.k60, self.bars)
        self.assertEqual(set(ref["pairs"]), {"B-A", "C-A", "P-A", "A60-A", "B-C"})
        self.assertEqual(ref["pairs"]["B-A"]["n"], 4)                          # 2通りのずらし × 2窓


if __name__ == "__main__":
    unittest.main()
