import contextlib
import io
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
sys.path.insert(0, os.path.join(ROOT, "tests"))

import e138_rule_gap60 as E  # noqa: E402
import e41_stop_loss as E41  # noqa: E402
import e90_close_breakout as E90  # noqa: E402
import live_track as LT  # noqa: E402
from test_e137_cooldown60 import synthetic_bars  # noqa: E402


class TestDecided(unittest.TestCase):
    def test_decided_before_running(self):
        self.assertEqual(E.MODELS, ("lgbm", "xgb", "cat"))
        self.assertEqual(E.MODELS, tuple(LT.RULE_MODELS))
        self.assertEqual((E.RULE_LINE, E.TP, E.NEW_GAP, E.MIN_GROUP), (95.0, 10.0, 60, 5))
        self.assertEqual((LT.TOP_K, LT.SLOTS), (2, 3))
        self.assertEqual(E.BANDS[0], (95.0, None))
        self.assertEqual(E.SEED, 20261208)


class TestAssignFolds(unittest.TestCase):
    def test_rows_get_the_production_window(self):
        dates = pd.Series(pd.bdate_range("2018-04-02", "2024-12-30"))
        folds = E41.folds_for(dates, 0)
        o = pd.DataFrame({"Date": dates})
        w = E.assign_folds(o, folds)
        for f in folds:
            m = (dates >= pd.Timestamp(f.test_start)) & (dates <= pd.Timestamp(f.test_end))
            self.assertTrue((w[m.to_numpy()] == f.index).all())
        # 最初の窓の学習の期間（どのテストにも入らない）は 0
        self.assertTrue((w[(dates < pd.Timestamp(folds[0].test_start)).to_numpy()] == 0).all())


def rec_of(pairs_mean, wins, n, t_mean, t60_mean, cap, cap60, tn=10, t60n=8):
    return {"pairs": {"A60-A": {"n": n, "mean": pairs_mean, "se": 0.5, "wins": wins}},
            "trade": {"n": tn, "mean": t_mean, "capital_pm": cap},
            "trade60": {"n": t60n, "mean": t60_mean, "capital_pm": cap60}}


class TestJudge(unittest.TestCase):
    def test_both_parts(self):
        v = E.judge(rec_of(+0.8, 3, 4, 1.0, 1.5, 0.5, 0.6))
        self.assertEqual((v["one"], v["two"], v["pass"]), (True, True, True))
        self.assertIn("足す案を運用者に出す", E.verdict_message(v))

    def test_part_one_needs_a_positive_mean_and_a_majority(self):
        self.assertFalse(E.judge(rec_of(-0.1, 3, 4, 1.0, 1.5, 0.5, 0.6))["one"])
        self.assertFalse(E.judge(rec_of(+0.8, 2, 4, 1.0, 1.5, 0.5, 0.6))["one"])    # 4窓なら3つ要る
        self.assertTrue(E.judge(rec_of(+0.8, 3, 5, 1.0, 1.5, 0.5, 0.6))["one"])
        self.assertFalse(E.judge(rec_of(float("nan"), 0, 0, 1.0, 1.5, 0.5, 0.6))["one"])

    def test_part_two_needs_both_the_trade_and_the_month_not_lower(self):
        self.assertTrue(E.judge(rec_of(+0.8, 3, 4, 1.0, 1.0, 0.5, 0.5))["two"])     # 同じなら下がっていない
        self.assertFalse(E.judge(rec_of(+0.8, 3, 4, 1.0, 1.5, 0.5, 0.4))["two"])
        self.assertFalse(E.judge(rec_of(+0.8, 3, 4, 1.0, 0.9, 0.5, 0.6))["two"])
        v = E.judge(rec_of(+0.8, 3, 4, 1.0, 1.5, 0.5, 0.6, t60n=0))
        self.assertFalse(v["two"])
        self.assertIn("足す案は出さない", E.verdict_message(v))


def synthetic_prods(seed=0, n_folds=5, per_day=6, days=40):
    """3本の合成の out-of-fold。後の窓ほどスコアが高い（前向きの百分位が 95 を超える行が出る）。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-06-01", periods=n_folds * days)
    rows = []
    for f in range(n_folds):
        for d in dates[f * days:(f + 1) * days]:
            for c in range(per_day):
                y = int(rng.random() < 0.25)
                rows.append({"Code": f"{1000 + c}0", "Date": d, "label": y, "fold": f + 1,
                             "ret_o1_20": rng.normal(0.01 + 0.03 * y, 0.05), "base": f + y * 0.4})
    base = pd.DataFrame(rows)
    prods = {}
    for k, a in enumerate(E.MODELS):
        o = base[["Code", "Date", "label", "fold", "ret_o1_20"]].copy()
        o["score"] = base["base"] + rng.random(len(base)) * (0.8 + 0.1 * k)
        prods[a] = o
    return prods


class TestMeasure(unittest.TestCase):
    def setUp(self):
        self.prods = synthetic_prods()
        codes = sorted(self.prods["lgbm"]["Code"].unique())
        self.bars = synthetic_bars(codes, periods=260)
        self.bar_days = list(pd.to_datetime(np.sort(self.bars["Date"].unique())))
        lg = self.prods["lgbm"]
        self.pop = lg[["Code", "Date"]]
        # 6銘柄のうち4銘柄を D60 にする
        self.k60 = pd.MultiIndex.from_frame(lg.loc[lg["Code"].isin(codes[:4]), ["Code", "Date"]])

    def test_rule_rows_split_and_trade_form_uses_only_d60_rows(self):
        ft = E90.rule_frame(self.prods, self.pop, self.bars, self.k60)
        rec = E.measure(ft, self.bar_days, n_perm=200)
        self.assertGreater(rec["rule"]["n"], 0)
        self.assertEqual(rec["rule60"]["n"] + rec["rule20"]["n"], rec["rule"]["n"])
        self.assertLessEqual(rec["trade60"]["n"], rec["rule60"]["n"])
        self.assertEqual(rec["months"], ft["Date"].dt.to_period("M").nunique())
        # D60 に絞った取引の形は、D60 の行だけの表で回した形と同じ
        same = E90.trade_form(ft[ft["common"]], self.bar_days, rec["months"])
        self.assertEqual(rec["trade60"]["n"], same["n"])
        self.assertAlmostEqual(rec["trade60"]["mean"], same["mean"])
        # 帯の件数は帯の行と同じ
        mk = ft["min_K15"].to_numpy(dtype=float)
        self.assertEqual(rec["bands"][0]["n"], int(((mk >= 95) & ft["tp10c"].notna().to_numpy()).sum()))
        # 並べ替え検定の差は D60 − D20だけ
        rule = ft[mk >= 95]
        r = rule["tp10c"].to_numpy(dtype=float)
        c = rule["common"].to_numpy(dtype=bool)
        ok = np.isfinite(r)
        self.assertAlmostEqual(rec["perm"]["diff"], r[c & ok].mean() - r[~c & ok].mean())

    def test_all_rows_in_d60_gives_the_same_trades(self):
        allk = pd.MultiIndex.from_frame(self.pop)
        ft = E90.rule_frame(self.prods, self.pop, self.bars, allk)
        rec = E.measure(ft, self.bar_days, n_perm=50)
        self.assertEqual(rec["trade60"]["n"], rec["trade"]["n"])
        self.assertAlmostEqual(rec["trade60"]["mean"], rec["trade"]["mean"])
        self.assertEqual(rec["rule20"]["n"], 0)

    def test_screen_frame_uses_the_whole_oof_percentile(self):
        sf = E.screen_frame(self.prods, self.pop, self.bars, self.k60)
        self.assertEqual(len(sf), len(self.prods["lgbm"]))
        self.assertEqual(sorted(sf["window"].unique()), [1, 2, 3, 4, 5])
        for a in E.MODELS:
            s = self.prods[a].sort_values(["Date", "Code"], kind="mergesort")["score"].to_numpy(dtype=float)
            want = LT.pct_of(s, s)
            got = sf[f"pct_{a}"].to_numpy(dtype=float)
            np.testing.assert_allclose(got, want)
        np.testing.assert_allclose(sf["min_K15"], sf[[f"pct_{a}" for a in E.MODELS]].min(axis=1))
        self.assertEqual(int(sf["common"].sum()), len(self.k60))


class TestLoadProd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.paths = {}
        for a in E.MODELS:
            p = os.path.join(self.tmp.name, f"{a}.parquet")
            pd.DataFrame({"Code": [11110, 22220], "Date": ["2024-01-04", "2024-01-05"], "label": [0, 1],
                          "ret_o1_20": [0.01, 0.02], "score": [0.1, 0.2], "ref_end": [0.0, 0.0]}).to_parquet(p)
            self.paths[a] = p

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_the_checked_files(self):
        with mock.patch.object(E.LT, "find_oof", side_effect=lambda a, d, m: self.paths[a]):
            prods, info = E.load_prod("x", "y")
        self.assertEqual(sorted(prods), sorted(E.MODELS))
        self.assertEqual(prods["xgb"]["Code"].tolist(), ["11110", "22220"])
        self.assertTrue(str(prods["cat"]["Date"].dtype).startswith("datetime64"))
        self.assertEqual(info["lgbm"]["rows"], 2)
        self.assertEqual(len(info["lgbm"]["sha"]), 12)

    def test_stops_when_the_meta_does_not_match_or_a_column_is_missing(self):
        def bad(a, d, m):
            raise ValueError("lgbm: active OOF is missing or inconsistent")
        with mock.patch.object(E.LT, "find_oof", side_effect=bad):
            with self.assertRaises(SystemExit):
                E.load_prod("x", "y")
        pd.read_parquet(self.paths["cat"]).drop(columns=["label"]).to_parquet(self.paths["cat"])
        with mock.patch.object(E.LT, "find_oof", side_effect=lambda a, d, m: self.paths[a]):
            with self.assertRaises(SystemExit):
                E.load_prod("x", "y")
        with mock.patch.object(E.LT, "find_oof", return_value=None):
            with self.assertRaises(SystemExit):
                E.load_prod("x", "y")


class TestMain(unittest.TestCase):
    def test_end_to_end_prints_every_part_without_codes(self):
        prods = synthetic_prods(seed=4)
        codes = sorted(prods["lgbm"]["Code"].unique())
        bars = synthetic_bars(codes, periods=260)
        lg = prods["lgbm"]
        fr = lg[["Code", "Date"]].copy()
        k60 = pd.MultiIndex.from_frame(lg.loc[lg["Code"].isin(codes[:3]), ["Code", "Date"]])
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(E, "prepare", return_value=(fr, prods, k60, bars, {"ok": True})), \
                mock.patch.object(E, "OOF_DIR", tmp):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                E.main(["--perm", "100"])
            out = buf.getvalue()
            with open(os.path.join(tmp, "e138_summary.json"), encoding="utf-8") as fh:
                summary = json.load(fh)
        for part in ("■ 1.", "■ 2.", "■ 3.", "■ 4.", "■ 5.", "(a)", "(b)", "(c)", "(d)", "A60 − A"):
            self.assertIn(part, out)
        self.assertTrue("足す案を運用者に出す" in out or "足す案は出さない" in out)
        for c in codes:
            self.assertNotIn(c, out)
        self.assertIn(summary["verdict"]["pass"], (True, False))
        self.assertEqual(summary["verdict"]["pass"], summary["verdict"]["one"] and summary["verdict"]["two"])


if __name__ == "__main__":
    unittest.main()
