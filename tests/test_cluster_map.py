#!/usr/bin/env python3
"""
銘柄の地図（research/cluster_map.py）の確かめ。データには触らない（作りものの表で確かめる）。

- 列: テクニカル15・ファンダ15。どれも本番の特徴量にある列で、画面の名前がそろう
- 時点: 最後の営業日から決まった間隔で取る。新高値からの日数は銘柄をまたがない
- テクニカル指標: 行の探し方を変えただけで、値は technicals.compute_at と同じ
- 順位と重み: 同じ日の中の順位（0〜1）、欠測は 0.5。かたまりの重みは列の数が違っても同じ
- 集計: 新高値の割合と倍率、リターンの中央値と全体との差、時点をまたいだ続き方
- 書き出し: 画面に渡す JSON は1行に1レコード。HTML に埋めても壊れない。集計のファイルに銘柄ごとの値が入らない

  python3 tests/test_cluster_map.py
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))

import cluster_map as CM  # noqa: E402
import features as F  # noqa: E402
import technicals as TX  # noqa: E402

#: 本番が作りを変えた列の一覧（読み込んだときの中身。CompareWithLive は試験のあいだ空にするので、ここに控える）
REDEFINED_AT_IMPORT = dict(F.REDEFINED)


def single_thread():
    """
    小さな表の計算はスレッド1本で行う。何本も立てると、同じ機械でほかの仕事が動いているときに
    待ち合わせだけで何十倍も遅くなる（90銘柄の t-SNE が 1秒 -> 200秒）。
    並列のライブラリは scikit-learn を読み込んだときに入るので、先に読み込んでから本数を決める。
    """
    import sklearn.cluster  # noqa: F401
    import sklearn.decomposition  # noqa: F401
    import sklearn.manifold  # noqa: F401
    import sklearn.metrics  # noqa: F401
    return threadpool_limits(limits=1)


def make_bars(n=300, seed=0, code="10010", start="2022-01-03"):
    rng = np.random.default_rng(seed)
    close = 1000 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, n)))
    o = close * np.exp(rng.normal(0, 0.01, n))
    h = np.maximum(o, close) * (1 + np.abs(rng.normal(0, 0.01, n)))
    lo = np.minimum(o, close) * (1 - np.abs(rng.normal(0, 0.01, n)))
    v = rng.integers(1_000, 200_000, n).astype(float)
    return pd.DataFrame({"Code": code, "Date": pd.bdate_range(start, periods=n), "open": o, "high": h, "low": lo,
                         "close": close, "vol": v})


def make_snapshot(n_dates=3, per_date=90, seed=0):
    """
    時点の表の作りもの。銘柄は3つの組（順位にしたあとも離れたままの組）に分かれている。
    いちばん新しい日は「その後のリターン」が無い（まだ先の値動きが無いので）。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-05", periods=(n_dates - 1) * CM.SNAP_STEP + 1)[::CM.SNAP_STEP]
    rows = []
    for di, d in enumerate(dates):
        for i in range(per_date):
            g = i % 3
            row = {"Code": f"{1000 + i}0", "Date": d, "CoName": f"会社{i}", "S17Nm": ["食品", "機械", "銀行"][g],
                   "S33Nm": "x", "MktNm": ["プライム", "スタンダード", "グロース"][g],
                   "is_new_high": g == 2 and i % 2 == 0,
                   "nh_days": [np.nan, 30.0, float(i % 7)][g],
                   "market_cap": 100.0 + i, "tv_ma20": 1.0 + g, "per": 10.0 + g, "pbr": 1.0 + g,
                   "tx_roc_120": 10.0 * (g - 1) + rng.normal(0, 1)}
            for c in CM.COLS:
                row[c] = 10.0 * (g - 1) + rng.normal(0, 1)
            for h in CM.FWD_HORIZONS:
                last = di == len(dates) - 1
                row[f"ret_o1_{h}"] = np.nan if last else 0.01 * (g - 1) + rng.normal(0, 0.002)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.loc[df.index[::11], "div_yield"] = np.nan          # 欠測も混ぜる
    return df.sort_values(["Date", "Code"]).reset_index(drop=True)


class Columns(unittest.TestCase):
    def test_fifteen_each_and_all_are_production_features(self):
        self.assertEqual(len(CM.TECH_COLS), 15)
        self.assertEqual(len(CM.FUND_COLS), 15)
        self.assertEqual(len(set(CM.COLS)), 30)
        known = set(F.all_columns())
        self.assertEqual([c for c in CM.COLS if c not in known], [])
        self.assertEqual([c for c in CM.COLS if c.startswith("tx_") and c not in TX.COLUMNS], [])
        self.assertEqual([c for c in CM.TRAIL_COLS.values() if c not in known], [])

    def test_technical_block_holds_price_columns_only(self):
        fund_groups = set()
        for g in ("fund_level", "fund_trend", "valuation", "dividend", "guidance", "progress", "progress_seasonal"):
            fund_groups.update(F.GROUPS.get(g, []))
        self.assertEqual([c for c in CM.TECH_COLS if c in fund_groups], [])

    def test_names_are_filled_and_unique(self):
        long_names = [f[3] for f in CM.FEATURES]
        short_names = [f[6] for f in CM.FEATURES]
        self.assertTrue(all(long_names) and all(short_names))
        self.assertEqual(len(set(long_names)), 30)
        self.assertEqual(len(set(short_names)), 30)
        self.assertEqual({f[1] for f in CM.FEATURES}, {"tech", "fund"})

    def test_mode_columns(self):
        self.assertEqual(CM.mode_columns("both"), CM.TECH_COLS + CM.FUND_COLS)
        self.assertEqual(CM.mode_columns("tech"), CM.TECH_COLS)
        self.assertEqual(CM.mode_columns("fund"), CM.FUND_COLS)

    def test_view_offsets_are_on_the_snapshot_grid(self):
        self.assertTrue(all(o % CM.SNAP_STEP == 0 for o in CM.VIEW_OFFSETS))
        self.assertEqual(CM.VIEW_OFFSETS[0], 0)


class SnapshotDays(unittest.TestCase):
    def test_every_step_from_the_last_day(self):
        days = pd.bdate_range("2026-01-05", periods=100)
        got = CM.snapshot_days(days, 20, 3)
        self.assertEqual(got, [days[-1], days[-21], days[-41]])

    def test_short_history_gives_fewer(self):
        days = pd.bdate_range("2026-01-05", periods=30)
        self.assertEqual(CM.snapshot_days(days, 20, 5), [days[-1], days[-21]])

    def test_unsorted_and_repeated_days(self):
        days = pd.bdate_range("2026-01-05", periods=50)
        mixed = list(days[::-1]) + list(days[:5])
        self.assertEqual(CM.snapshot_days(mixed, 20, 2), [days[-1], days[-21]])


class NewHighDays(unittest.TestCase):
    def test_counts_rows_since_last_new_high_within_each_code(self):
        panel = pd.DataFrame({"Code": ["A"] * 6 + ["B"] * 4,
                              "is_new_high": [False, True, False, False, True, False, False, False, True, False]})
        got = CM.days_since_new_high(panel)
        want = [np.nan, 0, 1, 2, 0, 1, np.nan, np.nan, 0, 1]
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        np.testing.assert_array_equal(got[~np.isnan(got)], np.array(want)[~np.isnan(want)])

    def test_does_not_carry_over_from_the_previous_code(self):
        panel = pd.DataFrame({"Code": ["A", "A", "B", "B"], "is_new_high": [True, False, False, False]})
        got = CM.days_since_new_high(panel)
        self.assertEqual(got[1], 1)
        self.assertTrue(np.isnan(got[2]) and np.isnan(got[3]))

    def test_missing_flag_counts_as_not_a_new_high(self):
        panel = pd.DataFrame({"Code": ["A", "A", "A"], "is_new_high": [True, None, False]})
        np.testing.assert_array_equal(CM.days_since_new_high(panel), [0, 1, 2])

    def test_empty(self):
        panel = pd.DataFrame({"Code": pd.Series(dtype=str), "is_new_high": pd.Series(dtype=bool)})
        self.assertEqual(len(CM.days_since_new_high(panel)), 0)

    def test_classes(self):
        got = CM.nh_class(np.array([0, 1, 4, 5, 19, 20, 300, np.nan]))
        np.testing.assert_array_equal(got, [0, 1, 1, 2, 2, 3, 3, 3])


class Technicals(unittest.TestCase):
    def setUp(self):
        self.panel = pd.concat([make_bars(seed=i, code=f"{1001 + i}0") for i in range(5)], ignore_index=True)
        self.panel["trading_value"] = self.panel["close"] * self.panel["vol"] / 1e8
        days = self.panel["Date"].unique()
        self.keys = pd.DataFrame({"Code": ["10010", "10030", "10050", "10030", "99990"],
                                  "Date": [days[-1], days[-1], days[250], days[120], days[-1]]})
        self.cols = [c for c in CM.COLS + CM.EXTRA_COLS if c.startswith("tx_")]

    def test_same_values_as_compute_at(self):
        got = CM.technicals_at(self.panel, self.keys, self.cols, codes_per_chunk=2)
        need = [c for c in ["Code", "Date", "open", "high", "low", "close", "vol", "trading_value"]]
        want = TX.compute_at(self.panel[need], self.keys)[self.cols]
        pd.testing.assert_frame_equal(got, want.reset_index(drop=True), check_exact=True)

    def test_row_order_follows_keys_and_unknown_rows_are_missing(self):
        got = CM.technicals_at(self.panel, self.keys, self.cols)
        self.assertEqual(len(got), len(self.keys))
        self.assertTrue(got.iloc[-1].isna().all())           # 日足に無い銘柄
        self.assertTrue(got.iloc[0].notna().any())

    def test_chunk_size_does_not_change_values(self):
        a = CM.technicals_at(self.panel, self.keys, self.cols, codes_per_chunk=1)
        b = CM.technicals_at(self.panel, self.keys, self.cols, codes_per_chunk=50)
        pd.testing.assert_frame_equal(a, b, check_exact=True)

    def test_unsorted_panel_is_refused(self):
        mixed = pd.concat([self.panel.iloc[:300], self.panel.iloc[600:900], self.panel.iloc[300:600]], ignore_index=True)
        mixed = pd.concat([mixed, self.panel.iloc[:10]], ignore_index=True)       # 同じ銘柄がもう一度出てくる
        with self.assertRaises(ValueError):
            CM.technicals_at(mixed, self.keys, self.cols)


class Ranks(unittest.TestCase):
    def test_rank_is_within_each_date(self):
        df = pd.DataFrame({"Date": ["a"] * 4 + ["b"] * 2, "x": [10.0, 20.0, 30.0, 40.0, 5.0, 1.0]})
        got = CM.rank_frame(df, ["x"])["x"].tolist()
        self.assertEqual(got, [0.125, 0.375, 0.625, 0.875, 0.75, 0.25])

    def test_ties_share_the_average_and_missing_is_the_middle(self):
        df = pd.DataFrame({"Date": ["a"] * 5, "x": [1.0, 1.0, 3.0, np.nan, 4.0]})
        got = CM.rank_frame(df, ["x"])["x"].tolist()
        self.assertEqual(got, [0.25, 0.25, 0.625, 0.5, 0.875])

    def test_all_missing_column_is_all_middle(self):
        df = pd.DataFrame({"Date": ["a"] * 3, "x": [np.nan] * 3, "y": [1.0, 2.0, 3.0]})
        got = CM.rank_frame(df, ["x", "y"])
        self.assertEqual(got["x"].tolist(), [0.5, 0.5, 0.5])
        self.assertAlmostEqual(float(got["y"].mean()), 0.5)

    def test_rank_ignores_the_scale_of_the_values(self):
        rng = np.random.default_rng(1)
        v = rng.normal(size=50)
        a = CM.rank_frame(pd.DataFrame({"Date": "a", "x": v}), ["x"])["x"]
        b = CM.rank_frame(pd.DataFrame({"Date": "a", "x": np.exp(3 * v)}), ["x"])["x"]
        np.testing.assert_allclose(a, b)

    def test_blocks_weigh_the_same_whatever_their_column_counts(self):
        ranks = pd.DataFrame(1.0, index=range(4), columns=CM.COLS)        # どの列も真ん中から 0.5 離れている
        with mock.patch.dict(CM.BLOCK_COLS, {"tech": CM.TECH_COLS[:5], "fund": CM.FUND_COLS}):
            X = CM.design(ranks, "both")
            self.assertEqual(X.shape, (4, 5 + 15))
            tech, fund = X[:, :5], X[:, 5:]
            np.testing.assert_allclose((tech ** 2).sum(axis=1), 0.25)
            np.testing.assert_allclose((fund ** 2).sum(axis=1), 0.25)

    def test_design_shapes(self):
        ranks = pd.DataFrame(0.5, index=range(3), columns=CM.COLS)
        self.assertEqual(CM.design(ranks, "both").shape, (3, 30))
        self.assertEqual(CM.design(ranks, "tech").shape, (3, 15))
        self.assertEqual(CM.design(ranks, "fund").shape, (3, 15))
        self.assertTrue((CM.design(ranks, "both") == 0).all())


class Universe(unittest.TestCase):
    def test_rows_with_few_values_are_dropped(self):
        df = make_snapshot(1, 12)
        df.loc[0, CM.FUND_COLS[:8]] = np.nan          # ファンダ 15列のうち 7列しか無い -> 落とす
        df.loc[1, CM.FUND_COLS[:7]] = np.nan          # 8列ある -> 残す
        df.loc[2, CM.TECH_COLS] = np.nan              # テクニカルが無い -> 落とす
        out, info = CM.select_universe(df)
        self.assertEqual(info, {"rows": 12, "kept": 10, "few_tech": 1, "few_fund": 1})
        self.assertEqual(len(out), 10)
        self.assertNotIn(df.loc[0, "Code"], set(out["Code"]))
        self.assertIn(df.loc[1, "Code"], set(out["Code"]))


class Clusters(unittest.TestCase):
    def test_relabel_orders_clusters_along_the_score(self):
        labels = np.array([2, 2, 0, 0, 1, 1])
        score = np.array([-5.0, -4.0, 3.0, 4.0, 0.0, 0.5])
        got, table = CM.relabel_by_axis(labels, score)
        np.testing.assert_array_equal(got, [0, 0, 2, 2, 1, 1])
        np.testing.assert_array_equal(table, [2, 1, 0])

    def test_profile_and_description(self):
        n = 40
        ranks = pd.DataFrame(0.5, index=range(n), columns=CM.COLS)
        labels = np.array([0] * 20 + [1] * 20)
        ranks.loc[:19, "ret_20d"] = 0.9
        ranks.loc[:19, "div_yield"] = 0.1
        ranks.loc[:19, "ROE_q0"] = 0.55                       # 離れ方が小さい列は出さない
        prof = CM.profile_table(ranks, labels, 2)
        self.assertEqual(prof.shape, (2, 30))
        d = CM.describe_profile(prof[0], CM.COLS)
        self.assertEqual(d, {"high": ["ret_20d"], "low": ["div_yield"]})
        self.assertEqual(CM.describe_profile(prof[1], CM.COLS), {"high": [], "low": []})
        # その地図に使っていない列は特徴に出さない
        self.assertEqual(CM.describe_profile(prof[0], CM.TECH_COLS), {"high": ["ret_20d"], "low": []})

    def test_axes_name_the_columns_with_large_loadings(self):
        cols = ["a", "b", "c", "d", "e"]
        comp = np.array([[0.7, 0.5, 0.1, -0.2, -0.45], [0.05, 0.1, -0.1, 0.0, 0.99]])
        got = CM.describe_axes(comp, cols, top=2)
        self.assertEqual(got[0], {"pos": ["a", "b"], "neg": ["e", "d"]})
        self.assertEqual(got[1], {"pos": ["e"], "neg": []})              # 係数の小さい列は出さない

    def test_unit_scale(self):
        Y = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 8.0]])
        Z = CM.unit_scale(Y)
        self.assertAlmostEqual(float(np.max(np.abs(Z))), 1.0)
        np.testing.assert_allclose(np.median(Z, axis=0), 0.0)
        np.testing.assert_allclose(Z[2] - Z[0], np.array([4.0, 8.0]) / 8.0)      # 軸どうしの比は変えない

    def test_tsne_on_tiny_input_falls_back_to_the_start(self):
        init = np.arange(12, dtype=float).reshape(4, 3)
        np.testing.assert_array_equal(CM.tsne_embed(np.zeros((4, 5)), init, 2), init[:, :2])

    def test_seed_agreement_is_one_for_groups_that_are_far_apart(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(c, 0.1, (40, 4)) for c in (-5.0, 0.0, 5.0)])
        with single_thread():
            got = CM.seed_agreement(X, 3, seeds=(0, 1, 2), n_init=3)
        self.assertEqual((got["k"], got["seeds"]), (3, 3))
        self.assertAlmostEqual(got["ari_min"], 1.0)
        self.assertAlmostEqual(got["ari_mean"], 1.0)
        self.assertAlmostEqual(got["inertia_spread"], 0.0, places=9)

    def test_seed_agreement_drops_when_there_is_nothing_to_split(self):
        # 切れ目の無い一様な点を多めの数に分けると、乱数しだいで分け方が変わる（一致度が 1 を割る）
        X = np.random.default_rng(1).uniform(-1, 1, (400, 2))
        with single_thread():
            got = CM.seed_agreement(X, 7, seeds=(0, 1, 2), n_init=1)
        self.assertLess(got["ari_min"], 0.999)
        self.assertGreaterEqual(got["ari_mean"], got["ari_min"])

    def test_seed_agreement_needs_two_seeds(self):
        with self.assertRaises(ValueError):
            CM.seed_agreement(np.zeros((10, 2)), 2, seeds=(0,))

    def test_seed_check_measures_every_map(self):
        lines = []
        with single_thread(), mock.patch.object(CM, "N_INIT", 2):
            got = CM.seed_check(make_snapshot(n_dates=2, per_date=60), [3], log=lines.append)
        self.assertEqual(sorted(got), sorted(CM.MODES))
        for mode in CM.MODES:
            self.assertEqual([r["k"] for r in got[mode]], [3])
            self.assertAlmostEqual(got[mode][0]["ari_min"], 1.0)       # 3つの組は乱数を変えても同じに分かれる
        self.assertEqual(len(lines), 3)
        self.assertTrue(all(x.startswith("[seed] ") for x in lines))


class Stats(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({
            "nh_days": [0, 3, 10, 50, np.nan, 2, 100, 100],
            "ret_20d": [10.0, 20.0, 30.0, 40.0, -10.0, -20.0, -30.0, -40.0],
            "tx_roc_60": [1.0] * 8, "tx_roc_120": [np.nan] * 8,
            "ret_o1_20": [0.10, 0.20, 0.30, 0.40, -0.10, -0.20, -0.30, -0.40],
            "ret_o1_60": [np.nan] * 8, "ret_o1_120": [np.nan] * 8})

    def test_cluster_stats(self):
        st = CM.cluster_stats(self.frame(), np.array([0, 0, 0, 0, 1, 1, 1, 1]), 2)
        a, b = st
        self.assertEqual((a["n"], b["n"]), (4, 4))
        self.assertEqual(a["share"], 0.5)
        # 新高値: 当日 1/8、直近5営業日 3/8、直近20営業日 4/8（全体）
        self.assertAlmostEqual(a["nh1"], 0.25)
        self.assertAlmostEqual(a["nh5"], 0.5)
        self.assertAlmostEqual(a["nh20"], 0.75)
        self.assertAlmostEqual(a["nh20_lift"], 0.75 / 0.5)
        self.assertAlmostEqual(b["nh20"], 0.25)
        self.assertAlmostEqual(b["nh20_lift"], 0.25 / 0.5)
        self.assertAlmostEqual(a["trail20"], 25.0)
        self.assertAlmostEqual(b["trail20"], -25.0)
        self.assertAlmostEqual(a["trail20_ex"], 25.0 - 0.0)
        self.assertIsNone(a["trail120"])
        # その後のリターンは % にそろえる。全体の中央値は 0
        self.assertAlmostEqual(a["fwd20"], 25.0)
        self.assertAlmostEqual(a["fwd20_ex"], 25.0)
        self.assertAlmostEqual(b["fwd20_ex"], -25.0)
        self.assertIsNone(a["fwd60"])
        self.assertIsNone(a["fwd60_ex"])
        # 平均の差（全体の平均は 0）と、全体の上位1割・下位1割に入った割合（8銘柄なので線引きは ±33%）
        self.assertAlmostEqual(a["fwd20_avg_ex"], 25.0)
        self.assertAlmostEqual(b["fwd20_avg_ex"], -25.0)
        self.assertEqual((a["fwd20_top"], a["fwd20_bot"]), (0.25, 0.0))
        self.assertEqual((b["fwd20_top"], b["fwd20_bot"]), (0.0, 0.25))
        self.assertIsNone(a["fwd60_avg_ex"])
        self.assertIsNone(a["fwd60_top"])

    def test_median_and_mean_tell_apart_a_cluster_with_a_few_big_winners(self):
        # クラスタ0: 8銘柄が少し負けて、2銘柄だけ大きく勝つ。クラスタ1: 10銘柄とも少し勝つ
        r = np.r_[[-0.02] * 8, [0.80, 1.00], np.arange(1, 11) / 1000.0]
        df = pd.DataFrame({"nh_days": np.nan, "ret_20d": 0.0, "tx_roc_60": 0.0, "tx_roc_120": 0.0, "ret_o1_20": r})
        a, b = CM.cluster_stats(df, np.array([0] * 10 + [1] * 10), 2)
        self.assertAlmostEqual(a["fwd20_ex"], -2.0 - 0.25)                 # 中央値では全体より下
        self.assertAlmostEqual(a["fwd20_avg_ex"], 16.4 - 8.475)            # 平均では上
        self.assertEqual((a["fwd20_top"], b["fwd20_top"]), (0.2, 0.0))     # 大きく上がった銘柄はクラスタ0 にだけいる
        self.assertEqual((a["fwd20_bot"], b["fwd20_bot"]), (0.8, 0.0))
        self.assertGreater(b["fwd20_ex"], 0)
        self.assertLess(b["fwd20_avg_ex"], 0)

    def test_empty_cluster(self):
        st = CM.cluster_stats(self.frame(), np.zeros(8, dtype=int), 2)
        self.assertEqual(st[1]["n"], 0)
        self.assertIsNone(st[1]["fwd20"])
        self.assertIsNone(st[1]["fwd20_avg_ex"])
        self.assertIsNone(st[1]["fwd20_top"])
        self.assertIsNone(st[1]["nh20_lift"])

    def test_universe_stats(self):
        u = CM.universe_stats(self.frame())
        self.assertIsNone(u["cluster"])
        self.assertEqual(u["n"], 8)
        self.assertAlmostEqual(u["nh20"], 0.5)
        self.assertAlmostEqual(u["nh20_lift"], 1.0)

    def test_stability(self):
        def row(ex20, ex60, lift, share=0.5, avg20=None, top20=None):
            return {"fwd20_ex": ex20, "fwd60_ex": ex60, "fwd120_ex": None, "nh20_lift": lift, "share": share,
                    "fwd20_avg_ex": avg20, "fwd20_top": top20, "fwd20_bot": None}
        per_date = {"2026-01-01": [row(1.0, 2.0, 2.0, avg20=-1.0, top20=0.2), row(-1.0, None, 0.5)],
                    "2026-02-01": [row(3.0, -2.0, 4.0, avg20=2.0, top20=0.1), row(1.0, None, 1.5)],
                    "2026-03-01": [row(2.0, 6.0, 3.0, avg20=5.0, top20=0.3), row(-3.0, None, 1.0)],
                    # 最新の時点。その後は数えない
                    "2026-04-01": [row(99.0, 99.0, 9.0, avg20=99.0, top20=0.9), row(99.0, None, 9.0)]}
        st = CM.stability(per_date, 2, "2026-04-01")
        a, b = st
        self.assertEqual(a["fwd20_n"], 3)
        self.assertAlmostEqual(a["fwd20_mean"], 2.0)
        self.assertAlmostEqual(a["fwd20_pos"], 1.0)
        self.assertAlmostEqual(a["fwd20_t"], 2.0 / (1.0 / np.sqrt(3)))
        self.assertAlmostEqual(a["fwd60_mean"], 2.0)
        self.assertAlmostEqual(a["fwd60_pos"], 2 / 3)
        self.assertNotIn("fwd60_t", a)                       # 期間が重なる営業日数では t を出さない
        self.assertNotIn("fwd60_avg_t", a)
        # 平均の差・上位1割に入った割合も、時点の平均
        self.assertAlmostEqual(a["fwd20_avg"], 2.0)
        self.assertAlmostEqual(a["fwd20_avg_pos"], 2 / 3)
        self.assertAlmostEqual(a["fwd20_avg_t"], 2.0 / (3.0 / np.sqrt(3)))
        self.assertAlmostEqual(a["fwd20_top"], 0.2)
        self.assertIsNone(a["fwd20_bot"])
        self.assertIsNone(b["fwd20_avg"])
        self.assertIsNone(b["fwd20_avg_t"])
        self.assertEqual(a["fwd120_n"], 0)
        self.assertIsNone(a["fwd120_mean"])
        self.assertAlmostEqual(b["fwd20_mean"], -1.0)
        self.assertAlmostEqual(b["fwd20_pos"], 1 / 3)
        self.assertEqual(b["fwd60_n"], 0)
        # 新高値の倍率は最新の時点も数える
        self.assertEqual(a["lift_n"], 4)
        self.assertAlmostEqual(a["lift_mean"], (2 + 4 + 3 + 9) / 4)
        self.assertEqual((a["lift_min"], a["lift_max"]), (2.0, 9.0))


class Analyse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snap = make_snapshot(3, 90)
        with single_thread():
            cls.res = CM.analyse(cls.snap, view_offsets=(0, 20), k=3, with_tsne=True, with_quality=True,
                                 tsne_iter=250, log=lambda m: None)
        cls.payload = CM.build_payload(cls.res)

    def test_views_and_dates(self):
        res = self.res
        self.assertEqual(len(res["dates"]), 3)
        self.assertEqual(res["dates"], sorted(res["dates"], reverse=True))
        self.assertEqual([v["offset"] for v in res["views"]], [0, 20])
        self.assertEqual(res["views"][0]["date"], res["dates"][0])
        self.assertEqual(res["views"][0]["fwd"], [])                       # 最新の時点に「その後」は無い
        self.assertEqual(res["views"][1]["fwd"], list(CM.FWD_HORIZONS))
        self.assertEqual(res["views"][0]["n"], 90)

    def test_frame_holds_only_the_view_dates(self):
        fr = self.res["frame"]
        self.assertEqual(sorted(fr["Date"].dt.strftime("%Y-%m-%d").unique(), reverse=True),
                         [v["date"] for v in self.res["views"]])
        self.assertEqual(len(fr), 180)

    def test_three_groups_become_three_clusters_in_every_mode(self):
        fr = self.res["frame"]
        group = fr["Code"].str[:4].astype(int) % 3
        for mode in CM.MODES:
            lab = fr[f"cl_{mode}"]
            self.assertEqual(sorted(lab.unique()), [0, 1, 2])
            self.assertEqual(pd.crosstab(group, lab).gt(0).sum(axis=1).tolist(), [1, 1, 1])   # 組とクラスタが1対1
            # 番号は第1主成分の小さい順
            means = fr.groupby(f"cl_{mode}")[f"pca_{mode}_x"].mean()
            self.assertTrue(means.is_monotonic_increasing)

    def test_coordinates_are_finite_and_scaled(self):
        fr = self.res["frame"]
        cols = [c for c in fr.columns if c.startswith(("pca_", "ts2_", "ts3_"))]
        self.assertEqual(len(cols), 3 * 3 + 3 * 2 + 3 * 3)
        vals = fr[cols].to_numpy(dtype=float)
        self.assertTrue(np.isfinite(vals).all())
        self.assertLessEqual(float(np.abs(vals).max()), 1.0 + 1e-9)

    def test_stats_cover_every_date_and_stability_skips_the_latest(self):
        m = self.res["modes"]["both"]
        self.assertEqual(sorted(m["stats"]), sorted(self.res["dates"]))
        self.assertEqual(len(m["clusters"]), 3)
        self.assertEqual(m["stability"][0]["fwd20_n"], 2)
        self.assertEqual(len(m["pca_var"]), 3)
        self.assertTrue(all(q["k"] < 90 * 3 for q in m["quality"]))
        # 組ごとに「その後」が違うので、全体との差の符号もクラスタで分かれる
        ex = [s["fwd20_mean"] for s in m["stability"]]
        self.assertLess(min(ex), 0)
        self.assertGreater(max(ex), 0)

    def test_payload_is_strict_json_with_one_row_per_stock(self):
        p = self.payload
        text = json.dumps(p, allow_nan=False)
        self.assertNotIn("NaN", text)
        fields = p["meta"]["fields"]
        self.assertEqual(fields, CM.point_fields(True))
        self.assertEqual(len(p["points"]), 180)
        self.assertTrue(all(len(r) == len(fields) for r in p["points"]))
        i = fields.index("fw20")
        latest = [r for r in p["points"] if r[0] == 0]
        self.assertEqual(len(latest), 90)
        self.assertTrue(all(r[i] is None for r in latest))                  # 最新の時点の「その後」は空
        older = [r for r in p["points"] if r[0] == 1]
        self.assertTrue(all(r[i] is not None for r in older))
        self.assertEqual(len(p["meta"]["features"]), 30)
        self.assertEqual([m["key"] for m in p["meta"]["modes"]], list(CM.MODES))

    def test_payload_keeps_per_date_stats_for_the_view_dates_only(self):
        by_mode = self.payload["meta"]["by_mode"]
        views = [v["date"] for v in self.res["views"]]
        for mode in CM.MODES:
            self.assertEqual(sorted(by_mode[mode]["stats"]), sorted(views))
            self.assertEqual(len(by_mode[mode]["axes"]), 3)
            self.assertNotIn("pca_loadings", by_mode[mode])
            # 組は全部の列で同じ向きに離れているので、第1主成分はどの列もプラス側
            self.assertTrue(by_mode[mode]["axes"][0]["pos"])
            self.assertEqual(by_mode[mode]["axes"][0]["neg"], [])
        self.assertEqual(len(self.res["modes"]["both"]["stats"]), 3)      # 手元の集計は全時点

    def test_missing_feature_stays_missing_in_the_payload(self):
        p = self.payload
        j = p["meta"]["fields"].index("f_div_yield")
        self.assertTrue(any(r[j] is None for r in p["points"]))
        self.assertTrue(any(r[j] is not None for r in p["points"]))

    def test_data_file_is_one_array_with_a_record_per_line(self):
        text = CM.dumps_lines(self.payload)
        lines = text.strip().split("\n")
        self.assertEqual(lines[0], "[")
        self.assertEqual(lines[-1], "]")
        self.assertEqual(len(lines), 2 + 1 + 180)
        arr = json.loads(text)
        self.assertEqual(arr[0]["k"], 3)
        self.assertEqual(arr[1:], self.payload["points"])

    def test_render_keeps_the_page_intact(self):
        payload = json.loads(json.dumps(self.payload))
        payload["points"][0][2] = "</script><b>社名"
        with tempfile.TemporaryDirectory() as d:
            tpl = os.path.join(d, "t.html")
            with open(tpl, "w", encoding="utf-8") as fh:
                fh.write('<!DOCTYPE html><script id="payload" type="application/json">__DATA__</script>')
            html = CM.render(payload, tpl, inline=True)
            body = html.split('type="application/json">', 1)[1].rsplit("</script>", 1)[0]
            self.assertNotIn("<", body)
            self.assertEqual(json.loads(body)[1][2], "</script><b>社名")
            ext = CM.render(payload, tpl, inline=False)
            self.assertIn(">null</script>", ext)
            with open(tpl, "w", encoding="utf-8") as fh:
                fh.write("<!DOCTYPE html>")
            with self.assertRaises(SystemExit):
                CM.render(payload, tpl)

    def test_summary_holds_no_per_stock_values(self):
        text = json.dumps(CM.summary(self.res), ensure_ascii=False, allow_nan=False)
        fr = self.res["frame"]
        for code in fr["Code"].unique():
            self.assertNotIn(f'"{code}"', text)
        for name in fr["CoName"].unique():
            self.assertNotIn(name + '"', text)
        self.assertNotIn("frame", text)
        self.assertIn("stability", text)

    def test_outputs_are_written(self):
        with tempfile.TemporaryDirectory() as d:
            tpl = os.path.join(d, "t.html")
            with open(tpl, "w", encoding="utf-8") as fh:
                fh.write('<!DOCTYPE html><script id="payload" type="application/json">__DATA__</script>')
            paths = CM.write_outputs(self.res, os.path.join(d, "out"), tpl, log=lambda m: None)
            self.assertEqual(sorted(paths), ["data", "html", "index", "summary"])
            for p in paths.values():
                self.assertTrue(os.path.getsize(p) > 0)
            with open(paths["data"], encoding="utf-8") as fh:
                arr = json.load(fh)
            self.assertEqual(len(arr), 181)
            with open(paths["index"], encoding="utf-8") as fh:
                self.assertIn(">null</script>", fh.read())
            with open(paths["summary"], encoding="utf-8") as fh:
                self.assertIn("modes", json.load(fh))

    def test_without_tsne(self):
        with single_thread():
            res = CM.analyse(self.snap, view_offsets=(0,), k=3, with_tsne=False, with_quality=False,
                             log=lambda m: None)
        self.assertFalse(any(c.startswith("ts") for c in res["frame"].columns))
        p = CM.build_payload(res)
        self.assertFalse(p["meta"]["has_tsne"])
        self.assertEqual(p["meta"]["fields"], CM.point_fields(False))
        self.assertEqual(res["modes"]["both"]["quality"], [])


class CompareWithLive(unittest.TestCase):
    def setUp(self):
        # 作りものの日付（2026-01〜）は、本番が作りを変えた日（features.REDEFINED）より前。ここでは全部の行を比べさせる
        p = mock.patch.dict(CM.F.REDEFINED, {}, clear=True)
        p.start()
        self.addCleanup(p.stop)

    def test_same_rows_have_no_difference(self):
        snap = make_snapshot(1, 12)
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(CM.compare_with_live(snap, d, log=lambda m: None))
            live = snap.iloc[:5][["Code", "Date"] + CM.COLS].copy()
            live.loc[live.index[0], "ret_20d"] = np.nan               # 本番の側だけ欠測の値は比べない
            live.to_parquet(os.path.join(d, "live_features.parquet"), index=False)
            res = CM.compare_with_live(snap, d, log=lambda m: None)
            self.assertEqual(res["rows"], 5)
            self.assertEqual(res["max_rel_diff"], 0.0)
            self.assertEqual(res["missing_only_here"], 0)
            self.assertEqual(res["compared"], int(live[CM.COLS].notna().to_numpy().sum()
                                                  - live["div_yield"].isna().sum() * 0
                                                  - (snap.iloc[:5][CM.COLS].isna() & live[CM.COLS].notna()).to_numpy().sum()))

    def test_difference_and_missing_are_reported(self):
        snap = make_snapshot(1, 12)
        with tempfile.TemporaryDirectory() as d:
            live = snap.iloc[:4][["Code", "Date"] + CM.COLS].copy()
            live.loc[live.index[1], "ROE_q0"] = live.loc[live.index[1], "ROE_q0"] + 5.0
            snap2 = snap.copy()
            snap2.loc[snap2.index[2], "tx_rsi_14"] = np.nan
            live.to_parquet(os.path.join(d, "live_features.parquet"), index=False)
            res = CM.compare_with_live(snap2, d, log=lambda m: None)
            self.assertGreater(res["max_rel_diff"], 0.1)
            self.assertEqual(res["missing_only_here"], 1)
            self.assertEqual(res["skipped_redefined"], 0)

    def test_redefined_column_is_compared_from_its_date_on(self):
        snap = make_snapshot(2, 6)                                    # 2026-01-05 と 2026-02-02
        first, second = sorted(snap["Date"].unique())
        with tempfile.TemporaryDirectory() as d:
            live = snap[["Code", "Date"] + CM.COLS].copy()
            old_rows = live.index[live["Date"] == first]
            new_rows = live.index[live["Date"] == second]
            live.loc[old_rows[0], "ROE_q0"] += 5.0                    # 作りを変える前に控えた値: 違っていても数えない
            live.to_parquet(os.path.join(d, "live_features.parquet"), index=False)
            with mock.patch.dict(CM.F.REDEFINED, {"ROE_q0": str(pd.Timestamp(second).date())}, clear=True):
                msgs = []
                res = CM.compare_with_live(snap, d, log=msgs.append)
                self.assertEqual(res["max_rel_diff"], 0.0)
                self.assertEqual(res["skipped_redefined"], len(old_rows))
                self.assertIn(f"{len(old_rows)}個は比べていない", msgs[-1])
                live.loc[new_rows[0], "ROE_q0"] += 5.0                # 変えた日以降の行は比べる
                live.to_parquet(os.path.join(d, "live_features.parquet"), index=False)
                self.assertGreater(CM.compare_with_live(snap, d, log=lambda m: None)["max_rel_diff"], 0.1)
            # 一覧に無ければ、前の日付の行も比べる
            self.assertGreater(CM.compare_with_live(snap, d, log=lambda m: None)["max_rel_diff"], 0.1)

    def test_production_lists_a_date_for_the_progress_rank(self):
        # 進捗の順位は 2026-10-02 に作りが変わった（それより前に控えた値とは合わない）。本番の一覧から消えたら気付けるように
        self.assertIn("progress_pct", REDEFINED_AT_IMPORT)


class Template(unittest.TestCase):
    def setUp(self):
        with open(CM.TEMPLATE, encoding="utf-8") as fh:
            self.html = fh.read()

    def test_is_a_complete_page_with_one_data_slot(self):
        self.assertTrue(self.html.startswith("<!DOCTYPE html>"))
        self.assertEqual(self.html.count("__DATA__"), 1)
        self.assertIn("<title>", self.html)
        self.assertIn('<meta name="claude:search"', self.html)

    def test_loads_nothing_from_other_hosts(self):
        self.assertNotIn("http://", self.html)
        self.assertNotIn("https://", self.html)
        self.assertNotIn("innerHTML", self.html)                 # 社名などは文字として入れる（HTML として解釈させない）

    def test_light_and_dark_define_the_same_tokens(self):
        import re
        root = self.html.split(":root {", 1)[1].split("}", 1)[0]
        dark = self.html.split(':root[data-theme="dark"] {', 1)[1].split("}", 1)[0]
        names = lambda block: set(re.findall(r"(--[a-z0-9-]+)\s*:", block))  # noqa: E731
        self.assertEqual(names(root) - {"--font"}, names(dark))


if __name__ == "__main__":
    unittest.main()
