#!/usr/bin/env python3
"""
実験134（research/exp/e134_cluster_candidates.py）の部品。データには触らない（作りものの表で確かめる）。

- 決めたこと: 大きな負け −10%以下・購入条件 95・惜しい帯 85・+10% の指値・20営業日・半年の期間・2SE・画面と同じ値
- 前向きの期間: 過去 = 期間の最初の営業日より前に売買の結果が出ている行。百分位は過去の分布で付ける
- 印: 過去の行だけで決める（全体より 2SE を超えて大きな負けが多いクラスタ。件数の下限つき）
- 差と SE: 平均の差と、月でまとめた頑健な標準誤差（手で計算した値と合う）
- 判定（厳しめ）: ① 差が正 ② 半分を超える期間で同じ向き ③ 差が 2SE を超える ④ 同じ日の中で成績を入れ替えた回の差の
  上位 2.5% に入る。4つともで「使える」。銘柄の違いは ④ を通り、日の違い（地合い）だけの差は ①②③ がそろっても ④ で落ちる
- 組: 選定日の差が 19営業日以内・別の銘柄。早いほうが先
- 売買の成績: +10% に届けば +10%、届かなければ 20営業日目の終値。結果が出ていない行は数えない
- 全営業日の表: かたまりごとに置き、日付が同じなら読むだけ。差し替えた関数は元に戻る
- 一通り: 作りものの候補で、仕込んだ差を「使える」と判定し、報告が最後まで通る

  python3 -m unittest tests.test_e134_cluster_candidates
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import cluster_map as CM  # noqa: E402
import e134_cluster_candidates as E  # noqa: E402
import label_specs as LS  # noqa: E402
import live_track as LT  # noqa: E402
import model_artifacts as MA  # noqa: E402


def bdays(start, end):
    return np.array(pd.bdate_range(start, end)).astype("datetime64[ns]")


def candidates(days, per_day=6, seed=0, k=CM.K):
    """作りものの候補: 営業日ごとに per_day 件。スコア6本・クラスタ3種類・成績（done・ret・hit・loss）。"""
    rng = np.random.default_rng(seed)
    n = len(days) * per_day
    df = pd.DataFrame({"Code": [f"{1000 + i % per_day}0" for i in range(n)], "Date": np.repeat(days, per_day)})
    for a in E.SIX:
        df[f"score_{a}"] = rng.random(n)
    for m in CM.MODES:
        df[f"cl_{m}"] = rng.integers(0, k, n).astype(float)
    df["done"] = True
    df["ret"] = rng.normal(0.5, 8.0, n)
    df["hit"] = df["ret"] >= 10.0
    df.loc[df["hit"], "ret"] = 10.0
    df["loss"] = df["ret"] <= E.LOSS
    return df


class TestDecided(unittest.TestCase):
    def test_same_as_the_screen_and_the_tracker(self):
        self.assertEqual(E.RULE, tuple(LT.RULE_MODELS))
        self.assertEqual(E.SIX, tuple(LS.BASE_MODELS) + tuple(LS.STRICT_MODELS))
        self.assertEqual(E.LINE, LT.AGREE_PCT)
        self.assertEqual(E.TARGET, LT.TAKE_PROFIT)
        self.assertEqual(E.HOLD, LT.HOLD)
        with open(os.path.join(ROOT, "src", "lib", "strategy.js"), encoding="utf-8") as fh:
            js = fh.read()
        for key, want in (("agreePct", E.LINE), ("nearLo", E.NEAR), ("takeProfit", E.TARGET), ("holdDays", E.HOLD)):
            m = re.search(rf"\b{key}:\s*([0-9.]+)", js)
            self.assertIsNotNone(m, key)
            self.assertEqual(float(m.group(1)), float(want), key)

    def test_constants(self):
        self.assertEqual(E.LOSS, -10.0)
        self.assertEqual(E.NEAR, 85.0)
        self.assertEqual(E.Z, 2.0)
        self.assertEqual(E.PERIOD_MONTHS, 6)
        self.assertEqual(E.PAIR_WINDOW, E.HOLD - 1)
        self.assertEqual((E.FLAG_MIN_N, E.SKIP_MIN_N, E.MIN_TRAIN_ROWS), (100, 30, 3000))
        self.assertEqual((E.PERIOD_MIN_N, E.PERIOD_MIN_PAIRS), (5, 30))

    def test_daily_table_keeps_the_map_columns(self):
        for c in CM.COLS:
            self.assertIn(c, E.KEEP)
        for h in CM.FWD_HORIZONS:
            self.assertIn(f"ret_o1_{h}", E.KEEP)
        self.assertNotIn("CoName", E.KEEP)                  # 名前の列は持たない
        self.assertEqual(len(E.KEEP), len(set(E.KEEP)))


class TestPeriods(unittest.TestCase):
    def test_names(self):
        self.assertEqual(E.period_of("2023-06-30"), "2023H1")
        self.assertEqual(E.period_of("2023-07-01"), "2023H2")
        self.assertEqual(E.period_start("2023H1"), pd.Timestamp("2023-01-01"))
        self.assertEqual(E.period_start("2023H2"), pd.Timestamp("2023-07-01"))

    def test_pct_within_does_not_count_ties(self):
        ref = np.array([1.0, 2.0, 2.0, 3.0])
        np.testing.assert_allclose(E.pct_within(ref, np.array([0.5, 2.0, 2.5, 9.0])), [0.0, 25.0, 75.0, 100.0])
        self.assertTrue(np.isnan(E.pct_within(np.zeros(0), np.array([1.0]))).all())

    def test_day_numbers(self):
        days = bdays("2024-01-01", "2024-01-31")
        np.testing.assert_array_equal(E.day_numbers(["2024-01-01", "2024-01-03"], days), [0, 2])
        with self.assertRaises(ValueError):
            E.day_numbers(["2024-01-06"], days)              # 土曜
        with self.assertRaises(ValueError):
            E.day_numbers(["2024-02-01"], days)              # 並びの外

    def test_past_rows_have_their_results_before_the_period(self):
        days = bdays("2022-01-03", "2023-12-29")
        df = candidates(days, per_day=4)
        splits = E.forward_split(df, days, min_train=400)
        t = E.day_numbers(df["Date"], days)
        self.assertEqual([s["period"] for s in splits], ["2022H2", "2023H1", "2023H2"])
        for s in splits:
            first = int(np.searchsorted(days, np.datetime64(E.period_start(s["period"]), "ns")))
            self.assertTrue((t[s["tr"]] + E.HOLD < first).all())
            # 期間の直前 HOLD 営業日の行は、結果がまだ出ていないので過去に入らない
            self.assertEqual(len(s["tr"]), 4 * (first - E.HOLD))
            self.assertTrue((df["Date"].iloc[s["te"]].map(E.period_of) == s["period"]).all())
            self.assertEqual(len(s["min_tr"]), len(s["tr"]))
            self.assertEqual(len(s["min_te"]), len(s["te"]))

    def test_short_history_is_skipped(self):
        days = bdays("2022-01-03", "2023-12-29")
        df = candidates(days, per_day=4)
        self.assertEqual([s["period"] for s in E.forward_split(df, days, min_train=1200)], ["2023H2"])
        self.assertEqual(E.forward_split(df, days, min_train=10 ** 6), [])

    def test_percentiles_use_the_past_distribution(self):
        days = bdays("2022-01-03", "2022-12-30")
        df = candidates(days, per_day=4, seed=1)
        s = E.forward_split(df, days, min_train=100)[0]
        i = int(s["te"][7])
        want = min((df[f"score_{a}"].to_numpy()[s["tr"]] < df[f"score_{a}"].iloc[i]).mean() * 100 for a in E.RULE)
        self.assertAlmostEqual(s["min_te"][7], want)
        j = int(s["tr"][5])
        want = min((df[f"score_{a}"].to_numpy()[s["tr"]] < df[f"score_{a}"].iloc[j]).mean() * 100 for a in E.RULE)
        self.assertAlmostEqual(s["min_tr"][5], want)

    def test_forward_rows(self):
        splits = [{"period": "2023H1", "te": np.array([2, 3]), "min_te": np.array([96.0, 10.0])}]
        period, fmin = E.forward_rows(5, splits)
        self.assertEqual(list(period), ["", "", "2023H1", "2023H1", ""])
        np.testing.assert_array_equal(np.isnan(fmin), [True, True, False, False, True])
        self.assertEqual(fmin[2], 96.0)


class TestMarks(unittest.TestCase):
    def test_worse_clusters(self):
        # 全体 20%。クラスタ0 は 200件で 40%（SE = sqrt(.2*.8/200) = 2.8pt → 差 20pt）。クラスタ1 は 200件で 22%（差 2pt は 2SE に届かない）
        cl = np.r_[np.zeros(200), np.ones(200), np.full(600, 2)].astype(int)
        loss = np.r_[np.arange(200) < 80, np.arange(200) < 44, np.arange(600) < 76]
        self.assertAlmostEqual(loss.mean(), 0.2)
        self.assertEqual(E.worse_clusters(loss, cl, 3, min_n=100), [0])
        self.assertEqual(E.worse_clusters(loss, cl, 3, min_n=201), [])       # 件数が足りないクラスタには付けない
        self.assertEqual(E.worse_clusters(np.zeros(0, dtype=bool), np.zeros(0, dtype=int), 3, 1), [])

    def test_threshold_is_two_standard_errors(self):
        n = 400
        cl = np.r_[np.zeros(n), np.ones(9 * n)].astype(int)
        for extra, want in ((0, []), (20, [0])):
            # 全体をほぼ 10% に保ったまま、クラスタ0 の負けを 10% + extra 件にする（SE = sqrt(.1*.9/400) = 1.5pt）
            loss = np.r_[np.arange(n) < 40 + extra, np.arange(9 * n) < 360 - extra]
            self.assertEqual(E.worse_clusters(loss, cl, 2, min_n=100), want, extra)

    def test_marks_come_from_the_past_only(self):
        n_tr, n_te = 600, 60
        df = pd.DataFrame({"done": True, "loss": False, "cl_x": 0.0}, index=range(n_tr + n_te))
        df.loc[:299, "cl_x"] = 1.0
        df.loc[:119, "loss"] = True                         # 過去: クラスタ1 は 300件中 120件、クラスタ0 は 300件中 0件
        df.loc[n_tr:, "loss"] = True                        # テスト: 全部負け（過去の決め方には影響しない）
        df.loc[n_tr:n_tr + 19, "cl_x"] = 1.0
        df.loc[n_tr + 50:, "cl_x"] = np.nan                 # 地図に無い行
        splits = [{"period": "2024H1", "tr": np.arange(n_tr), "te": np.arange(n_tr, n_tr + n_te),
                   "min_tr": np.full(n_tr, 50.0), "min_te": np.full(n_te, 99.0)}]
        mark, picked = E.forward_marks(df, splits, "cl_x", "all", k=2)
        self.assertEqual(picked, {"2024H1": [1]})
        self.assertTrue(np.isnan(mark[:n_tr]).all())        # テストでない行は測らない
        self.assertEqual(mark[n_tr:n_tr + 20].tolist(), [1.0] * 20)
        self.assertEqual(mark[n_tr + 20:n_tr + 50].tolist(), [0.0] * 30)
        self.assertTrue(np.isnan(mark[n_tr + 50:]).all())

    def test_near_basis_uses_only_the_upper_band(self):
        n_tr = 400
        df = pd.DataFrame({"done": True, "loss": False, "cl_x": 0.0}, index=range(n_tr + 10))
        df.loc[:199, "cl_x"] = 1.0
        df.loc[:99, "loss"] = True                          # クラスタ1 の負けは、百分位の低い行にだけある
        min_tr = np.r_[np.full(100, 10.0), np.full(300, 90.0)]
        splits = [{"period": "2024H1", "tr": np.arange(n_tr), "te": np.arange(n_tr, n_tr + 10),
                   "min_tr": min_tr, "min_te": np.full(10, 99.0)}]
        self.assertEqual(E.forward_marks(df, splits, "cl_x", "all", k=2)[1], {"2024H1": [1]})
        self.assertEqual(E.forward_marks(df, splits, "cl_x", "near", k=2)[1], {"2024H1": []})
        with self.assertRaises(ValueError):
            E.forward_marks(df, splits, "cl_x", "pass", k=2)

    def test_rows_without_a_result_do_not_count(self):
        n_tr = 300
        df = pd.DataFrame({"done": True, "loss": False, "cl_x": 0.0}, index=range(n_tr + 5))
        df.loc[:149, "cl_x"] = 1.0
        df.loc[:99, "loss"] = True
        df.loc[:99, "done"] = False                         # 負けの行は結果が出ていない扱い → 数えない
        splits = [{"period": "2024H1", "tr": np.arange(n_tr), "te": np.arange(n_tr, n_tr + 5),
                   "min_tr": np.full(n_tr, 99.0), "min_te": np.full(5, 99.0)}]
        self.assertEqual(E.forward_marks(df, splits, "cl_x", "all", k=2)[1], {"2024H1": []})


class TestDiff(unittest.TestCase):
    def test_difference_and_clustered_se(self):
        y = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
        x = np.array([1, 1, 1, 0, 0, 0, 1, 0], dtype=bool)
        g = np.array(["a", "a", "b", "b", "c", "c", "c", "a"])
        r = E.diff_clustered(y, x, g)
        self.assertEqual((r["n1"], r["n0"]), (4, 4))
        self.assertAlmostEqual(r["diff"], 0.75 - 0.25)
        xc = x - x.mean()
        u = y - np.where(x, 0.75, 0.25)
        tot = sum((xc[g == k] * u[g == k]).sum() ** 2 for k in "abc")
        self.assertAlmostEqual(r["se"], np.sqrt(tot) / (xc ** 2).sum())

    def test_one_group_per_row_is_the_plain_robust_se(self):
        rng = np.random.default_rng(0)
        y = rng.normal(size=200)
        x = rng.random(200) < 0.3
        r = E.diff_clustered(y, x, np.arange(200))
        xc = x - x.mean()
        u = y - np.where(x, y[x].mean(), y[~x].mean())
        self.assertAlmostEqual(r["se"], np.sqrt((xc ** 2 * u ** 2).sum()) / (xc ** 2).sum())

    def test_rows_moving_together_widen_the_se(self):
        # 月ごとに全行が同じ向きに動くと、月でまとめた SE は行ごとの SE より大きい
        rng = np.random.default_rng(1)
        month = np.repeat(np.arange(40), 25)
        x = np.repeat(rng.random(40) < 0.5, 25)
        y = np.repeat(rng.normal(size=40), 25) + rng.normal(scale=0.1, size=1000)
        self.assertGreater(E.diff_clustered(y, x, month)["se"], 3 * E.diff_clustered(y, x, np.arange(1000))["se"])

    def test_empty_side(self):
        r = E.diff_clustered([1.0, 2.0], [True, True], [0, 1])
        self.assertTrue(np.isnan(r["diff"]) and np.isnan(r["se"]) and np.isnan(r["m0"]))
        self.assertEqual((r["n1"], r["n0"]), (2, 0))

    def test_compare_marks_counts_periods(self):
        # 期間 P1: 印あり 5件（全部 100）・印なし 5件（全部 0）→ 数える・上。P2: 印あり 4件 → 数えない。P3: 印ありが下
        y = np.r_[np.full(5, 100.0), np.zeros(5), np.full(4, 100.0), np.zeros(6), np.zeros(5), np.full(5, 100.0)]
        mark = np.r_[np.ones(5), np.zeros(5), np.ones(4), np.zeros(6), np.ones(5), np.zeros(5)]
        period = np.array(["P1"] * 10 + ["P2"] * 10 + ["P3"] * 10, dtype=object)
        month = np.repeat(np.arange(6), 5)
        r = E.compare_marks(y, mark, np.ones(30, dtype=bool), period, month)
        self.assertEqual((r["periods"], r["ups"]), (2, 1))
        self.assertEqual((r["n1"], r["n0"]), (14, 16))
        # 印の無い行・成績の無い行・対象でない行は入れない
        mark2, y2, rows = mark.copy(), y.copy(), np.ones(30, dtype=bool)
        mark2[0], y2[1], rows[2] = np.nan, np.nan, False
        r2 = E.compare_marks(y2, mark2, rows, period, month)
        self.assertEqual((r2["n1"], r2["n0"]), (11, 16))
        self.assertEqual(r2["periods"], 1)                  # P1 の印ありが 2件になったので数えない

    def test_judge(self):
        self.assertEqual(E.judge(2.1, 1.0, 5, 8), {"direction": True, "majority": True, "beyond": True, "ok": True})
        self.assertFalse(E.judge(2.0, 1.0, 5, 8)["ok"])          # ちょうど 2SE は「超える」でない
        self.assertFalse(E.judge(2.1, 1.0, 4, 8)["majority"])    # 半分ちょうどは過半でない
        self.assertTrue(E.judge(2.1, 1.0, 4, 7)["majority"])
        self.assertFalse(E.judge(-3.0, 1.0, 8, 8)["ok"])         # 向きが逆
        self.assertFalse(E.judge(np.nan, np.nan, 0, 0)["ok"])
        self.assertFalse(E.judge(3.0, np.nan, 1, 1)["ok"])


class TestPairs(unittest.TestCase):
    def test_same_as_brute_force(self):
        rng = np.random.default_rng(3)
        t = rng.integers(0, 60, 80)
        code = rng.integers(0, 15, 80).astype(str).astype(object)
        i, j = E.make_pairs(t, code)
        got = {(int(a), int(b)) for a, b in zip(i, j)}
        self.assertEqual(len(got), len(i))                  # 重なりなし
        want = set()
        for a in range(80):
            for b in range(80):
                if a != b and code[a] != code[b] and 0 <= t[b] - t[a] <= E.PAIR_WINDOW and (t[a] < t[b] or a < b):
                    want.add((a, b))
        self.assertEqual(got, want)
        self.assertTrue((t[i] <= t[j]).all())               # 早いほうが先

    def test_window_and_same_stock(self):
        t = np.array([0, 19, 20, 0])
        code = np.array(["a", "b", "c", "a"], dtype=object)
        i, j = E.make_pairs(t, code)
        self.assertEqual(sorted(zip(i.tolist(), j.tolist())), [(0, 1), (1, 2), (3, 1)])   # 0→20 は窓の外、0 と 3 は同じ銘柄
        self.assertEqual(len(E.make_pairs(np.array([5]), np.array(["a"], dtype=object))[0]), 0)

    def test_pairs_in_the_same_group_lose_together(self):
        # 同じ日に、グループ0 の2件は一緒に負け、グループ1 の2件は負けない。日によって負ける側が入れ替わる
        days_n = 60
        t = np.repeat(np.arange(days_n) * 30, 4)            # 日が 30営業日ずつ離れているので、組は同じ日の中だけ
        group = np.tile([0.0, 0.0, 1.0, 1.0], days_n)
        code = np.tile(np.array(["a", "b", "c", "d"], dtype=object), days_n)
        flip = np.repeat(np.arange(days_n) % 2 == 0, 4)
        loss = (group == 0) == flip
        ret = np.where(loss, -15.0, 5.0)
        month = np.repeat(np.arange(days_n), 4)
        period = np.repeat(np.array(["P1", "P2"], dtype=object), days_n * 2)
        r = E.pair_compare(loss, ret, group, t, code, month, period, np.ones(len(t), dtype=bool))
        self.assertEqual((r["rows"], r["pairs"], r["n1"], r["n0"]), (240, 360, 120, 240))
        self.assertAlmostEqual(r["m1"], 50.0)               # 同じグループの組は、半分の日で2件とも負け
        self.assertAlmostEqual(r["m0"], 0.0)                # 違うグループの組は、片方しか負けない
        self.assertAlmostEqual(r["corr_same"], 1.0)
        self.assertAlmostEqual(r["corr_diff"], -1.0)
        self.assertEqual((r["periods"], r["ups"]), (2, 2))
        self.assertTrue(E.judge(r["diff"], r["se"], r["ups"], r["periods"])["ok"])

    def test_rows_outside_the_set_make_no_pairs(self):
        t = np.zeros(4, dtype=int)
        code = np.array(list("abcd"), dtype=object)
        z = np.zeros(4)
        r = E.pair_compare(np.zeros(4, dtype=bool), z, z, t, code, t, np.array(["P"] * 4, dtype=object),
                           np.array([True, True, False, False]))
        self.assertEqual((r["rows"], r["pairs"]), (2, 1))


class TestOutcomes(unittest.TestCase):
    def bars(self, highs, closes, code="10000"):
        days = bdays("2024-01-01", "2024-03-29")[:len(closes)]
        return pd.DataFrame({"Date": days, "Code": code, "AdjO": 100.0, "AdjH": highs, "AdjC": closes})

    def test_hit_close_and_big_loss(self):
        n = 40
        hit = self.bars([100.0] * 5 + [110.0] + [100.0] * (n - 6), [100.0] * n, "10000")
        lose = self.bars([100.0] * n, [100.0] * 20 + [85.0] + [100.0] * (n - 21), "20000")
        flat = self.bars([105.0] * n, [100.0] * 20 + [97.0] + [100.0] * (n - 21), "30000")
        bars = pd.concat([hit, lose, flat], ignore_index=True)
        day0 = pd.Timestamp(bars["Date"].min())
        late = pd.Timestamp(np.sort(bars["Date"].unique())[n - 10])     # あと 9営業日しか無い → 結果が出ていない
        df = pd.DataFrame({"Code": ["10000", "20000", "30000", "10000"], "Date": [day0, day0, day0, late]})
        out = E.attach_outcomes(df, bars)
        self.assertEqual(out["done"].tolist(), [True, True, True, False])
        self.assertEqual(out["hit"].tolist(), [True, False, False, False])
        self.assertEqual(out["loss"].tolist(), [False, True, False, False])
        self.assertAlmostEqual(out["ret"].iloc[0], E.TARGET)
        self.assertAlmostEqual(out["ret"].iloc[1], -15.0)
        self.assertAlmostEqual(out["ret"].iloc[2], -3.0)
        self.assertTrue(np.isnan(out["ret"].iloc[3]))

    def test_no_close_on_the_exit_day_is_not_a_result(self):
        n = 40
        closes = [100.0] * 20 + [np.nan] + [100.0] * (n - 21)       # 20営業日目に値が付かなかった
        bars = self.bars([100.0] * n, closes)
        day0 = pd.Timestamp(bars["Date"].min())
        out = E.attach_outcomes(pd.DataFrame({"Code": ["10000"], "Date": [day0]}), bars)
        self.assertEqual(out[["done", "hit", "loss"]].iloc[0].tolist(), [False, False, False])
        self.assertTrue(np.isnan(out["ret"].iloc[0]))

    def test_shuffle_keeps_each_days_results(self):
        days = bdays("2024-01-01", "2024-02-29")
        df = candidates(days, per_day=7, seed=5)
        a, b, c = E.shuffle_outcomes(df, 0), E.shuffle_outcomes(df, 0), E.shuffle_outcomes(df, 1)
        pd.testing.assert_frame_equal(a, b)                 # 同じ乱数なら同じ
        self.assertFalse(a["ret"].equals(c["ret"]))
        self.assertFalse(a["ret"].equals(df["ret"]))
        for col in ("ret", "loss", "hit", "done"):
            want = df.groupby("Date")[col].apply(lambda s: sorted(s.tolist()))
            got = a.groupby("Date")[col].apply(lambda s: sorted(s.tolist()))
            self.assertTrue((want == got).all(), col)
        # 行の中では、成績の4列が一緒に動く
        self.assertTrue(((a["ret"] <= E.LOSS) == a["loss"]).all())
        pd.testing.assert_frame_equal(a[["Code", "Date", "cl_both"]], df[["Code", "Date", "cl_both"]])


class TestLoad(unittest.TestCase):
    def test_six_models_inner_join(self):
        with tempfile.TemporaryDirectory() as d:
            base = pd.DataFrame({"Code": ["10000", "20000", "30000", "10000"],
                                 "Date": pd.to_datetime(["2024-01-05", "2024-01-05", "2024-01-04", "2024-01-04"]),
                                 "score": [0.1, 0.2, 0.3, 0.4]})
            for n, a in enumerate(E.SIX):
                o = base.copy()
                o["score"] = o["score"] + n
                if a == E.SIX[1]:
                    o = o.iloc[:3]                          # 1本に無い行は落ちる
                if a == E.SIX[2]:
                    o.loc[1, "score"] = np.nan              # スコアが欠測の行も落ちる
                o.to_parquet(os.path.join(d, MA.filename(a, "oof")), index=False)
            df = E.load_candidates(d)
            self.assertEqual(df[["Code", "Date"]].astype(str).values.tolist(),
                             [["30000", "2024-01-04"], ["10000", "2024-01-05"]])
            self.assertEqual([c for c in df.columns if c.startswith("score_")], [f"score_{a}" for a in E.SIX])
            self.assertAlmostEqual(df["score_" + E.SIX[3]].iloc[0], 3.3)
            self.assertEqual(E.candidate_dates(d), [pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05")])

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                E.load_candidates(d)
            with self.assertRaises(SystemExit):
                E.candidate_dates(d)


class TestSharedParts(unittest.TestCase):
    def setUp(self):
        days = bdays("2024-01-01", "2024-01-10")
        self.days = days
        codes = ["10000", "20000"]
        self.panel = pd.DataFrame({"Code": np.repeat(codes, len(days)), "Date": np.tile(days, 2),
                                   "close_raw": 1.0, "close": 1.0, "high52w": 1.0})
        self.panel.loc[0, "high52w"] = np.nan
        self.bars = pd.DataFrame({"Date": self.panel["Date"], "Code": self.panel["Code"], "AdjO": 1.0, "AdjC": 1.0})
        self.q = pd.DataFrame({"Code": codes, "x": [1.0, 2.0]})
        self.fins = pd.DataFrame({"Code": codes, "DiscDate": pd.to_datetime(["2024-01-02", "2024-01-05"])})
        self.q_calls = []

        def quarterize_panel(fins, data_dir=None, adj=None):
            # 元の関数の代わり: 全部の決算なら self.q、一部（その日までの決算）ならその行数ぶんの別の表
            self.q_calls.append((len(fins), None if adj is None else len(adj)))
            return self.q if fins is self.fins else pd.DataFrame({"Code": fins["Code"].to_numpy(), "x": -1.0})
        self.rr = pd.DataFrame({"Code": self.panel["Code"], "Date": self.panel["Date"],
                                **{f"ret_o1_{h}": 0.01 * h for h in CM.FWD_HORIZONS}, "other": 0.0})
        self.tx_calls = []

        def technicals_at(panel, keys, cols=None, codes_per_chunk=None):
            self.tx_calls.append(len(keys))
            return pd.DataFrame({c: np.arange(len(keys), dtype=float) for c in cols})

        self.fakes = {
            "build_panel": mock.patch.object(E.CM, "build_panel", side_effect=lambda d, log=None: (self.bars, self.panel)),
            "technicals_at": mock.patch.object(E.CM, "technicals_at", side_effect=technicals_at),
            "snapshot_days": mock.patch.object(E.CM, "snapshot_days", side_effect=lambda *a: ["orig"]),
            "load_parts": mock.patch.object(E.B, "load_parts", side_effect=lambda name, d: (
                self.fins if name == "fins" else pd.DataFrame({"n": [name]}))),
            "quarterize_panel": mock.patch.object(E.B, "quarterize_panel", side_effect=quarterize_panel),
            "repair_reissued": mock.patch.object(E.B, "repair_reissued",
                                                 side_effect=lambda s, q, f, d=None, adj=None: (s, {"adj": adj})),
            "realized_returns": mock.patch.object(E.lab, "realized_returns", side_effect=lambda b: self.rr),
        }

    def test_parts_are_built_once_and_restored(self):
        want = self.days[2:6]
        with contextlib.ExitStack() as stack:
            mocks = {k: stack.enter_context(p) for k, p in self.fakes.items()}
            before = (E.CM.build_panel, E.CM.technicals_at, E.CM.snapshot_days, E.B.load_parts, E.B.quarterize_panel,
                      E.B.repair_reissued, E.lab.realized_returns)
            with E.shared_parts("dir", want) as state:
                self.assertEqual(self.tx_calls, [8])        # テクニカル指標は1回だけ（候補のある日 4日 × 2銘柄）
                bars, panel = E.CM.build_panel("dir")
                self.assertEqual(len(bars), 0)              # 日足は手放している
                self.assertEqual(sorted(panel["Date"].unique()), sorted(want))
                with self.assertRaises(RuntimeError):
                    E.CM.snapshot_days(None, 1, 1)          # 日付を入れる前
                state["days"] = [want[0], want[2]]
                self.assertEqual(E.CM.snapshot_days(None, 1, 2), [pd.Timestamp(want[2]), pd.Timestamp(want[0])])
                keys = panel[["Code", "Date"]].iloc[[3, 0]]
                cols = [c for c in CM.COLS if c.startswith("tx_")][:2]
                got = E.CM.technicals_at(panel, keys, cols)
                self.assertEqual(list(got.columns), cols)
                self.assertEqual(got[cols[0]].tolist(), [3.0, 0.0])
                self.assertEqual(self.tx_calls, [8])        # 引くだけで、計算し直さない
                with self.assertRaises(RuntimeError):
                    E.CM.technicals_at(panel, pd.DataFrame({"Code": ["99990"], "Date": [want[0]]}), cols)
                fins = E.B.load_parts("fins", "dir")
                self.assertIs(fins, E.B.load_parts("fins", "dir"))     # 決算の表は読み直さない
                self.assertEqual(E.B.load_parts("bars", "dir")["n"].tolist(), ["bars"])   # ほかの表は元の関数で読む
                self.assertEqual(self.q_calls, [(2, len(self.panel))])   # 四半期表は全期間の株価で1回だけ作ってある
                q = E.B.quarterize_panel(fins, "dir", adj="reduced")
                pd.testing.assert_frame_equal(q, self.q)
                self.assertIsNot(q, self.q)                 # 写しを返す
                self.assertEqual(len(self.q_calls), 1)      # 全部の決算での呼び出しは使い回す（作り直さない）
                # その日までの決算だけの呼び出し（出し直しの付け直しが名前付きの引数で呼ぶ）は、元の関数に回す
                part = E.B.quarterize_panel(fins[fins["DiscDate"] <= pd.Timestamp("2024-01-03")], data_dir="dir", adj=None)
                self.assertEqual(part["x"].tolist(), [-1.0])
                self.assertEqual(self.q_calls[-1], (1, None))
                rr = E.lab.realized_returns(None)
                self.assertEqual(sorted(rr["Date"].unique()), sorted(want))
                self.assertEqual(list(rr.columns), ["Code", "Date"] + [f"ret_o1_{h}" for h in CM.FWD_HORIZONS])
                _, info = E.B.repair_reissued("s", "q", "f", "dir", adj="reduced")
                self.assertEqual(len(info["adj"]), len(self.panel))   # 出し直しの付け直しには全期間の株価を渡す
            after = (E.CM.build_panel, E.CM.technicals_at, E.CM.snapshot_days, E.B.load_parts, E.B.quarterize_panel,
                     E.B.repair_reissued, E.lab.realized_returns)
            self.assertEqual([a is b for a, b in zip(before, after)], [True] * 7)
            self.assertEqual(mocks["build_panel"].call_count, 1)
            self.assertEqual(mocks["quarterize_panel"].call_count, 2)   # 全部の決算で1回 + その日までの決算で1回

    def test_restored_after_an_error(self):
        with contextlib.ExitStack() as stack:
            for p in self.fakes.values():
                stack.enter_context(p)
            before = (E.CM.build_panel, E.CM.technicals_at, E.CM.snapshot_days, E.B.load_parts, E.B.quarterize_panel,
                      E.B.repair_reissued, E.lab.realized_returns)
            with self.assertRaises(KeyError):
                with E.shared_parts("dir", self.days[:3]):
                    raise KeyError("x")
            after = (E.CM.build_panel, E.CM.technicals_at, E.CM.snapshot_days, E.B.load_parts, E.B.quarterize_panel,
                     E.B.repair_reissued, E.lab.realized_returns)
            self.assertEqual([a is b for a, b in zip(before, after)], [True] * 7)


class TestUniverseDays(unittest.TestCase):
    def setUp(self):
        self.calls = []

        @contextlib.contextmanager
        def parts(data_dir, dates, note=None):
            self.calls.append(("parts", len(list(dates))))
            self.state = {"days": None}
            yield self.state

        def assemble(data_dir, step=1, count=1, log=None):
            days = self.state["days"]
            self.calls.append(("assemble", len(days)))
            out = pd.DataFrame({"Code": ["10000"] * len(days), "Date": days, "CoName": "x"})
            for c in E.KEEP[2:]:
                out[c] = 1.0
            return out

        self.patches = [mock.patch.object(E, "shared_parts", parts), mock.patch.object(E.CM, "assemble", assemble)]

    def test_chunks(self):
        days = pd.bdate_range("2024-01-01", periods=7)
        ch = E.chunk_days(list(days[::-1]) + [days[0]], 3)   # 並びが逆でも、重なっていても
        self.assertEqual([len(c) for c in ch], [3, 3, 1])
        self.assertEqual(ch[0][0], days[0])
        self.assertEqual(ch[-1][-1], days[-1])

    def test_builds_then_reads(self):
        days = list(pd.bdate_range("2024-01-01", periods=7))
        with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
            for p in self.patches:
                stack.enter_context(p)
            out = E.universe_days("dir", days, d, size=3, log_fn=lambda m: None)
            self.assertEqual(list(out.columns), E.KEEP)     # 名前の列は残さない
            self.assertEqual(len(out), 7)
            self.assertEqual(self.calls, [("parts", 7), ("assemble", 3), ("assemble", 3), ("assemble", 1)])
            self.assertEqual(sorted(os.listdir(d)), ["daily_00.parquet", "daily_01.parquet", "daily_02.parquet", "manifest.json"])
            self.calls.clear()
            again = E.universe_days("dir", days, d, size=3, log_fn=lambda m: None)
            self.assertEqual(self.calls, [])                # 2回目は読むだけ
            pd.testing.assert_frame_equal(out, again)
            os.remove(os.path.join(d, "daily_01.parquet"))  # 欠けたかたまりだけ作り直す
            E.universe_days("dir", days, d, size=3, log_fn=lambda m: None)
            self.assertEqual(self.calls, [("parts", 7), ("assemble", 3)])
            self.calls.clear()
            E.universe_days("dir", days[:5], d, size=3, log_fn=lambda m: None)    # 日付が変わったら全部作り直す
            self.assertEqual(self.calls, [("parts", 5), ("assemble", 3), ("assemble", 2)])
            self.assertEqual(sorted(os.listdir(d)), ["daily_00.parquet", "daily_01.parquet", "manifest.json"])

    def test_wrong_days_stop(self):
        days = list(pd.bdate_range("2024-01-01", periods=3))

        def assemble(data_dir, step=1, count=1, log=None):
            return pd.DataFrame({"Code": ["10000"], "Date": [days[0]], **{c: 1.0 for c in E.KEEP[2:]}})

        with tempfile.TemporaryDirectory() as d, self.patches[0], mock.patch.object(E.CM, "assemble", assemble):
            with self.assertRaises(SystemExit):
                E.universe_days("dir", days, d, size=3, log_fn=lambda m: None)
            self.assertEqual(sorted(os.listdir(d)), ["manifest.json"])   # 合わないかたまりは置かない


def universe(dates, n_codes=120, seed=0):
    """作りものの全銘柄の表（地図の30列。少し欠測を混ぜる）。"""
    rng = np.random.default_rng(seed)
    n = len(dates) * n_codes
    df = pd.DataFrame({"Code": np.tile([f"{1000 + i}0" for i in range(n_codes)], len(dates)),
                       "Date": np.repeat(np.array(dates).astype("datetime64[ns]"), n_codes)})
    shape = rng.integers(0, 4, n_codes)                     # 銘柄ごとの型（クラスタが見つかるように）
    for j, c in enumerate(CM.COLS):
        df[c] = np.tile(shape * ((j % 4) - 1.5), len(dates)) + rng.normal(size=n)
    df.loc[rng.random(n) < 0.03, CM.COLS[0]] = np.nan
    df["nh_days"] = 3.0
    return df


class TestMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dates = list(pd.bdate_range("2024-01-01", periods=6))
        cls.snap = universe(cls.dates)
        cls.fit = E.fit_map(cls.snap)

    def test_fit(self):
        self.assertEqual(sorted(self.fit), sorted(CM.MODES))
        for mode in CM.MODES:
            f = self.fit[mode]
            self.assertEqual(len(f["labels"]), len(f["keys"]))
            self.assertEqual(sorted(set(f["labels"])), list(range(CM.K)))
            self.assertEqual(sorted(f["table"]), list(range(CM.K)))     # 番号の付け直しの表

    def test_assigned_labels_match_the_fit_on_the_same_rows(self):
        labels, dropped = E.assign_clusters(self.snap, {"cl": self.fit})
        self.assertEqual(dropped["kept"], len(labels))
        self.assertEqual(list(labels.columns), ["Code", "Date"] + [f"cl_{m}" for m in CM.MODES])
        for mode in CM.MODES:
            keys = self.fit[mode]["keys"].copy()
            keys["fit"] = self.fit[mode]["labels"]
            m = labels.merge(keys, on=["Code", "Date"])
            self.assertEqual(len(m), len(labels))
            self.assertTrue((m[f"cl_{mode}"] == m["fit"]).all())

    def test_past_only_fit(self):
        past = E.fit_map(self.snap, before=self.dates[3])
        self.assertEqual(sorted(pd.to_datetime(past["both"]["keys"]["Date"]).unique()), self.dates[:3])
        labels, _ = E.assign_clusters(self.snap, {"cl": self.fit, "past": past})
        self.assertIn("past_tech", labels.columns)
        self.assertEqual(sorted(set(labels["past_fund"])), list(range(CM.K)))

    def test_rows_with_few_values_are_dropped(self):
        rows = self.snap.copy()
        rows.loc[:9, CM.TECH_COLS] = np.nan
        labels, dropped = E.assign_clusters(rows, {"cl": self.fit})
        self.assertEqual(dropped["few_tech"], 10)
        self.assertEqual(len(labels), len(rows) - 10)

    def test_same_values(self):
        a = self.snap[["Code", "Date"] + CM.COLS[:3]]
        r = E.same_values(a, a.copy(), CM.COLS[:3])
        self.assertEqual((r["rows"], r["only_a"], r["only_b"], r["n_diff"], r["n_nan"]), (len(a), 0, 0, 0, 0))
        self.assertEqual(r["dates"], 6)
        b = a.copy().reset_index(drop=True)
        ok = np.flatnonzero(b[CM.COLS[1]].notna().to_numpy())
        b.loc[ok[0], CM.COLS[1]] += 1.0                     # 値が違う
        b.loc[ok[1], CM.COLS[1]] = np.nan                   # 欠測が食い違う
        b = b.iloc[:-2]                                     # 行が無い
        r = E.same_values(a, b, CM.COLS[:3])
        self.assertEqual((r["only_a"], r["only_b"], r["n_diff"], r["n_nan"]), (2, 0, 1, 1))
        self.assertGreater(r["max_rel"], 0.1)

    def test_stay_share(self):
        days = np.array(self.dates).astype("datetime64[ns]")
        labels = pd.DataFrame({"Code": ["a"] * 6 + ["b"] * 6, "Date": list(self.dates) * 2,
                               "cl_both": [0] * 6 + [0, 1, 0, 1, 0, 1], "cl_tech": 1,
                               "cl_fund": [0, 0, 0, 1, 1, 1] * 2})
        r = E.stay_share(labels, days, lag=2)
        self.assertEqual(r["both"], {"rows": 8, "stay": 100.0})          # b は2日ごとに同じ番号へ戻る
        self.assertEqual(r["tech"]["stay"], 100.0)
        self.assertEqual(r["fund"]["stay"], 50.0)                        # 4組のうち 0→0・0→1・0→1・1→1
        r1 = E.stay_share(labels, days, lag=1)
        self.assertEqual(r1["both"]["stay"], 50.0)                       # a は居つき、b は毎日入れ替わる


class TestSectors(unittest.TestCase):
    def test_last_known_sector(self):
        with tempfile.TemporaryDirectory() as d:
            pd.DataFrame({"Date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-01-01"]),
                          "Code": ["10000", "10000", "20000"], "S17": ["1", "2", "9"]}
                         ).to_parquet(os.path.join(d, "master_hist_2024.parquet"), index=False)
            keys = pd.DataFrame({"Code": ["20000", "10000", "10000", "30000", "10000"],
                                 "Date": pd.to_datetime(["2024-03-01", "2024-01-15", "2024-02-01", "2024-03-01", "2023-12-01"])})
            self.assertEqual(E.sectors_at(keys, d).tolist(), ["9", "1", "2", "", ""])
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(E.sectors_at(keys, d).tolist(), [""] * 5)


class TestRun(unittest.TestCase):
    def setUp(self):
        self.days = bdays("2021-01-04", "2023-12-29")
        self.df = candidates(self.days, per_day=10, seed=7)

    def run_quiet(self, df):
        buf = io.StringIO()
        sector = np.array([str(int(c) % 5) for c in df["cl_fund"]], dtype=object)
        with redirect_stdout(buf):
            res = E.run(df, self.days, sector)
        return res, buf.getvalue()

    def test_report_runs_and_prints_no_stock(self):
        res, text = self.run_quiet(self.df)
        # 1日10件。過去の行が 3,000件（MIN_TRAIN_ROWS）に届くのは 2022年7月から
        self.assertEqual(res["periods"], ["2022H2", "2023H1", "2023H2"])
        self.assertEqual(res["train_rows"]["2022H2"], 10 * (int(np.searchsorted(self.days, np.datetime64("2022-07-01"))) - E.HOLD))
        for part in ("A", "B", "C"):
            self.assertEqual(sorted(k for k in res[part] if k != "sector"), sorted(CM.MODES))
        self.assertEqual(sorted(res["verdict"]["both"]), ["A_all", "A_pass", "B_pass", "C_pass"])
        self.assertEqual(len(res["tables"]["tech"]["all"]), CM.K)
        self.assertIn("①②③ がそろったか", text)
        self.assertNotIn("使える", text)                    # 判定は ④ を足してから出す（run だけでは出さない）
        for code in self.df["Code"].unique():
            self.assertNotIn(code, text)                    # 銘柄は出さない
        json.dumps(E._plain(res))                           # 集計は json に書ける

    def test_planted_cluster_is_found_and_noise_is_not(self):
        df = self.df.copy()
        bad = df["cl_tech"] == 2                            # テクニカルの地図の C3 だけ、3割を大きな負けにする
        rng = np.random.default_rng(11)
        hurt = bad & (rng.random(len(df)) < 0.3)
        df.loc[hurt, "ret"] = -20.0
        df.loc[hurt, "hit"] = False
        df["loss"] = df["ret"] <= E.LOSS
        res, text = self.run_quiet(df)
        self.assertTrue(res["verdict"]["tech"]["A_all"])
        self.assertTrue(all(v == [3] for v in res["A"]["tech"]["picked"].values()))
        a = res["A"]["tech"]["候補の全部"]["loss"]
        self.assertGreater(a["diff"], 15.0)
        self.assertEqual(a["ups"], a["periods"])
        self.assertFalse(res["verdict"]["both"]["A_all"])   # 仕込んでいない地図では印が付かない
        self.assertIn("C3", text)

    def test_unknown_rows_are_left_out(self):
        df = self.df.copy()
        df.loc[df.index[::3], "cl_both"] = np.nan           # 地図に無い行
        df.loc[df.index[::7], "done"] = False
        df.loc[~df["done"], ["ret"]] = np.nan
        df.loc[~df["done"], ["hit", "loss"]] = False
        res, _ = self.run_quiet(df)
        n_done = int(df["done"].sum())
        self.assertEqual(res["base"]["all"], n_done)
        rates = res["rates"]["all"]                         # 結果が出ている行だけの件数と成績
        self.assertEqual(rates["n"], n_done)
        self.assertAlmostEqual(rates["loss"], float(df.loc[df["done"], "loss"].mean() * 100.0))
        self.assertAlmostEqual(rates["ret"], float(df.loc[df["done"], "ret"].mean()))
        self.assertEqual(E.base_stats(df, np.zeros(len(df), dtype=bool))["n"], 0)
        tab = res["tables"]["both"]["all"]
        self.assertEqual(sum(r["n"] for r in tab), int((df["done"] & df["cl_both"].notna()).sum()))


class TestShuffleTest(unittest.TestCase):
    """判定の ④: 同じ日の中で成績を入れ替えた回の差と比べる。"""

    def setUp(self):
        self.days = bdays("2021-01-04", "2023-06-30")
        self.df = candidates(self.days, per_day=10, seed=3)
        self.sector = np.array([str(int(c) % 5) for c in self.df["cl_fund"]], dtype=object)

    def quiet(self, fn, *args, **kw):
        buf = io.StringIO()
        with redirect_stdout(buf):
            out = fn(*args, **kw)
        return out, buf.getvalue()

    def test_permutation_p(self):
        self.assertAlmostEqual(E.permutation_p(5.0, [1.0, 2.0, 3.0]), 1 / 4)        # どの回よりも大きい
        self.assertAlmostEqual(E.permutation_p(2.0, [1.0, 2.0, 3.0, float("nan"), None]), 3 / 6)   # 同じ値は「以上」。欠測は数えない
        self.assertAlmostEqual(E.permutation_p(0.5, [1.0, 2.0]), 1.0)
        self.assertTrue(np.isnan(E.permutation_p(float("nan"), [1.0, 2.0])))        # 実際のデータで比べられない
        self.assertTrue(np.isnan(E.permutation_p(None, [1.0, 2.0])))

    def test_cells(self):
        res, _ = self.quiet(E.run, self.df, self.days, self.sector)
        cells = E.judged_cells(res)
        want = ([f"A/{m}/{n}" for m in CM.MODES for n in ("候補の全部", "惜しい帯以上", "通った行")]
                + [f"B/{m}/{n}" for m in CM.MODES for n in ("通った行", "惜しい帯以上")]
                + [f"C/{m}/{n}" for m in list(CM.MODES) + ["sector"] for n in ("候補の全部", "惜しい帯以上", "通った行")])
        self.assertEqual(sorted(cells), sorted(want))
        for part, name in E.VERDICT_CELLS.values():        # 判定する枠は、比べた枠の中にある
            for m in CM.MODES:
                self.assertIn(f"{part}/{m}/{name}", cells)

    def test_stock_level_difference_passes(self):
        # 同じ日の中で、テクニカルの地図の C3 の銘柄だけが大きな負けになりやすい（銘柄の違い）
        df = self.df.copy()
        rng = np.random.default_rng(11)
        hurt = (df["cl_tech"] == 2) & (rng.random(len(df)) < 0.3)
        df.loc[hurt, "ret"] = -20.0
        df.loc[hurt, "hit"] = False
        df["loss"] = df["ret"] <= E.LOSS
        res, _ = self.quiet(E.run, df, self.days, self.sector)
        self.assertTrue(res["verdict"]["tech"]["A_all"])
        perm = E.shuffle_test(df, self.days, self.sector, res, n=40, workers=2)
        self.assertEqual(E._SHARED, {})                     # 使い終わったら持たない
        cell = perm["A/tech/候補の全部"]
        self.assertEqual(cell["shuffles"], 40)
        self.assertAlmostEqual(cell["p"], 1 / 41)           # 入れ替えた 40回のどれよりも大きい
        # 入れ替えた回にも差の一部は残る（C3 の多い日は負けが多い日になる）が、実際の差には届かない
        self.assertLess(cell["null_q975"], cell["diff"])
        self.assertLess(cell["null_mean"], 0.5 * cell["diff"])
        final = E.final_verdict(res, perm)
        self.assertEqual(final["tech"]["A_all"], {"three": True, "p": cell["p"], "beyond_day": True, "ok": True})
        self.assertFalse(final["both"]["A_all"]["ok"])      # 仕込んでいない地図
        _, text = self.quiet(E.report_shuffles, res, perm, final)
        self.assertIn("テクニカルだけ: A 注意の印 候補の全部 使える", text)
        self.assertIn("テクニカル＋ファンダ: A 注意の印 候補の全部 裏付けなし", text)
        for code in df["Code"].unique():
            self.assertNotIn(code, text)
        json.dumps(E._plain({"shuffle": perm, "final": final}))
        one = E.shuffle_test(df, self.days, self.sector, res, n=3, workers=1)    # 並べずに回しても同じ
        again = E.shuffle_test(df, self.days, self.sector, res, n=3, workers=2)
        self.assertEqual(json.dumps(E._plain(one), sort_keys=True), json.dumps(E._plain(again), sort_keys=True))

    def test_day_level_difference_does_not_pass(self):
        # 「悪い日」は候補の多くがテクニカルの地図の C3 に居て、その日はどの候補も大きな負けになりやすい。
        # 同じ日の中ではクラスタと成績は無関係（日の違いだけ）。①②③ はそろうが、④ で落ちる
        df = self.df.copy()
        rng = np.random.default_rng(5)
        day_id = pd.factorize(df["Date"])[0]
        bad = (rng.random(day_id.max() + 1) < 0.3)[day_id]
        other = df["cl_tech"].where(df["cl_tech"] != 2, 3.0)
        df["cl_tech"] = np.where(rng.random(len(df)) < np.where(bad, 0.8, 0.1), 2.0, other)
        hurt = bad & (rng.random(len(df)) < 0.4)
        df.loc[hurt, "ret"] = -20.0
        df.loc[hurt, "hit"] = False
        df["loss"] = df["ret"] <= E.LOSS
        res, _ = self.quiet(E.run, df, self.days, self.sector)
        self.assertTrue(res["verdict"]["tech"]["A_all"])    # 日の違いだけでも ①②③ はそろう
        perm = E.shuffle_test(df, self.days, self.sector, res, n=40, workers=2)
        cell = perm["A/tech/候補の全部"]
        self.assertGreater(cell["p"], 0.1)
        self.assertGreater(cell["null_ok"], 30)             # 入れ替えた回でも ①②③ がそろう（物差しが日の違いを拾う）
        self.assertGreater(cell["null_mean"], 0.7 * cell["diff"])
        final = E.final_verdict(res, perm)
        self.assertTrue(final["tech"]["A_all"]["three"])
        self.assertFalse(final["tech"]["A_all"]["beyond_day"])
        self.assertFalse(final["tech"]["A_all"]["ok"])
        _, text = self.quiet(E.report_shuffles, res, perm, final)
        self.assertIn("テクニカルだけ: A 注意の印 候補の全部 裏付けなし", text)
        self.assertIn("その日の地合いで説明できる差と区別できない", text)

    def test_nothing_to_compare(self):
        # 実際のデータで印が付かない枠は p が欠測で、④ は通らない
        res, _ = self.quiet(E.run, self.df, self.days, self.sector)
        perm = E.shuffle_test(self.df, self.days, self.sector, res, n=3)
        final = E.final_verdict(res, perm)
        for m in CM.MODES:
            for k, (part, name) in E.VERDICT_CELLS.items():
                cell = perm[f"{part}/{m}/{name}"]
                if not np.isfinite(cell["diff"]):
                    self.assertTrue(np.isnan(cell["p"]))
                    self.assertFalse(final[m][k]["beyond_day"])
                self.assertEqual(final[m][k]["ok"], final[m][k]["three"] and final[m][k]["beyond_day"])
        _, text = self.quiet(E.report_shuffles, res, perm, final)
        self.assertIn("判定（厳しめ", text)


if __name__ == "__main__":
    unittest.main()
