#!/usr/bin/env python3
"""
実験141（research/exp/e141_big_loss_risk.py。買った後の日足で更新する型の「大負けの確率」は、簡単な目安より、大負けになる取引の
日を見分けられるか）の部品。データには触らない（手で作った取引の表と、型の分かっている作りものの世界で確かめる）。

- 決めたこと: 大負けの線（−10% 以下。参考に −5%・−15%）・判定の対象と場面・点の並びと判定の相手・警告の数・判定の線・乱数の数
- 場面: プラスの場面と含み損の場面で「まだ指値に届いていない日」を分ける。0% ちょうどは含み損。含み益の帯は下の端を含む
- 大負け: 今の売り方の最終損益が線以下（ちょうども入る）。指値に届いた取引は入らない
- 型の予測: 届く確率・待つ損益・損で終わる確率・下がる分は実験138 の simulate_wait・run_models と同じ数。大負けの確率は
  「届かず、最後の終値が線以下」。−15% 以下 ≤ −10% 以下 ≤ −5% 以下 ≤ 損で終わる ≤ 1 − 届く確率。型ごとに乱数の対の数を変えられる
- 点: 式の点（距離 ÷ 荒さ）・頻度の表（マス → 含み益の帯 → 全体の順に下がる。その期間の結果は使わない）が、手の計算と合う
- 順位の当たり具合: 総当たりの数え方と同じ（同じ点は半分）。帯をそろえた数え方・月でまとめた標準誤差・月のブロックの引き直しが、
  手の計算・月を重ねて作り直した表と合う
- 警告: 同じ点の組が線をまたぐときは按分する。「捕まえた割合」が手の例・月を重ねて作り直した表と合う
- 判定: 2つの目安の両方に 2倍を超えて勝てば「当たる」、どちらかに 2倍を超えて負ければ「負ける」、ちょうど 2倍は超えたと数えない、
  大負けの取引が 30件に満たなければ「判定できない」
- 一通り: 予測の印は、その後の結果を変えても変わらず、値動きを変えると変わる。予測の読み書き。型の予測の姿は結果を持たない。
  報告と集計に銘柄コードが出ない。物差しの確かめと部品の確かめが回る
- 本番の入口: 作りものの世界に差し替えて、件数だけ → 型の予測の姿まで（予測を書く。集計は書かない）→ 本番（書いた予測を読む）
  の順に通る。決めごとを変えると、書いた予測は読まない

  python3 -m unittest tests.test_e141_big_loss_risk
"""
import functools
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import e134_cluster_candidates as E134  # noqa: E402
import e135_cluster_exit as E135  # noqa: E402
import e136_bayes_after_reach as E  # noqa: E402
import e138_exit_before_reach as E8  # noqa: E402
import e140_exit_plus_line as E140  # noqa: E402
import e141_big_loss_risk as M  # noqa: E402

HOLD = M.HOLD
MAIN, NOUP = E8.arm_key(M.MAIN), E8.arm_key(M.NOUP)
MAIN_ALL, NOUP_ALL = E8.arm_key(M.MAIN_ALL), E8.arm_key(M.NOUP_ALL)
#: テスト用の粗い格子（速さのため）
LAM = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.05), 6)
ETA = np.round(np.arange(-1.6, 2.0 + 1e-9, 0.15), 6)
KW = dict(nus=(4.0,), lam=LAM, eta=ETA, seed=5, min_set=60)
NEAR_SET, PASS_SET, ALL_SET = E135.SET_NEAR, E135.SET_PASS, E135.SET_ALL
WORLD_KW = dict(near=0.3, passed=0.08, min_past=300, start="2023-01-02", end="2024-12-31")


def table(n, at, fill=0.0):
    """(行, HOLD − 1) の表。at = {行: {日: 値}}。ほかは fill。"""
    g = np.full((n, HOLD - 1), fill, dtype=float)
    for i, days in at.items():
        for k, v in days.items():
            g[i, k - 1] = v
    return g


def trades(gain, hit_day=None, wait=None, month=None, period="P", s=0.02):
    """手で作る取引の表。gain = (行, HOLD − 1) の終値の含み益（%）。買値は 100。wait = 今の売り方の最終損益（無ければ 0）。"""
    gain = np.asarray(gain, dtype=float)
    n = len(gain)
    C = np.column_stack([np.full(n, 100.0), 100.0 * (1.0 + gain / 100.0), 100.0 * (1.0 + gain[:, -1] / 100.0)])
    R = np.zeros((n, HOLD))
    if wait is not None:
        R[:, 0] = wait
    return E8.Trades(C=C, H=C[:, 1:].copy(), entry=np.full(n, 100.0),
                     s=np.full(n, s) if np.isscalar(s) else np.asarray(s, dtype=float), R=R,
                     hit_day=np.full(n, HOLD + 1, dtype=np.int64) if hit_day is None else np.asarray(hit_day, dtype=np.int64),
                     month=np.arange(n) if month is None else np.asarray(month),
                     period=np.full(n, period, dtype=object) if isinstance(period, str) else np.asarray(period, dtype=object))


def brute_auc(s, y):
    """総当たり: 大負けの場面とそうでない場面の全部の組で、大負けの場面の点が高い割合（同じ点は半分）。"""
    s, y = np.asarray(s, dtype=float), np.asarray(y, dtype=bool)
    a, b = s[y][:, None], s[~y][None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())


@functools.lru_cache(maxsize=None)
def world(seed=3, n=2500):
    """小さい作りものの世界（選定日は 2年ぶん。前向きの期間は 3つ。惜しい帯以上は 3割・通った行は 8%）。"""
    return E8.synth_world(n, seed, **WORLD_KW)


@functools.lru_cache(maxsize=None)
def models(seed=3):
    T, plan, sets = world(seed)
    return M.predict(T, plan, sets, pairs=400, pairs_all=200, **KW)


@functools.lru_cache(maxsize=None)
def result():
    T, plan, sets = world()
    return M.run(T, plan, sets, models(), reps=60, reps_ref=30)


class TestDecided(unittest.TestCase):
    def test_event_and_scene(self):
        self.assertEqual(M.LOSS, -10.0)
        self.assertEqual(M.EVENTS, (("big", -10.0), ("big5", -5.0), ("big15", -15.0)))
        self.assertEqual(M.QUANT, ("p", "e", "loss", "dn", "se", "big", "big5", "big15"))
        self.assertEqual(M.QUANT[:len(E8.QUANT)], tuple(E8.QUANT))
        self.assertEqual((M.HOLD, M.LIMIT), (20, 10.0))
        self.assertEqual(M.JUDGED, NEAR_SET)
        for (name, v), (name2, c) in zip(M.EVENTS, M.LOG_CUTS):
            self.assertEqual(name, name2)
            self.assertAlmostEqual(c, np.log(1.0 + v / 100.0))

    def test_scores_and_lines(self):
        self.assertEqual([k for k, _ in M.SCORES], ["model", "gain", "rough", "noup", "dist", "table", "days"])
        self.assertEqual(M.RIVALS, ("gain", "rough"))
        self.assertEqual(M.READS, ("noup", "dist", "table", "days"))
        self.assertEqual(M.WARN_SCORES, ("model", "gain", "rough", "noup", "dist"))
        self.assertEqual(M.SHARES, (0.10, 0.25, 0.50))
        self.assertEqual((M.Z, M.Z_CELL, M.TOL, M.MIN_EVENTS), (2.0, 4.0, 0.02, 30))
        self.assertEqual((M.N_BOOT, M.N_BOOT_REF, M.BOOT_SEED), (2000, 500, 141))
        self.assertEqual(M.LEVELS, (0.05, 0.10, 0.20, 0.30))

    def test_model_is_the_main_model_of_e138(self):
        self.assertEqual((M.MAIN, M.NOUP), (("t", "upd", "mix"), ("t", "noup", "mix")))
        self.assertEqual((M.MAIN_ALL, M.NOUP_ALL), (("t", "upd", "all"), ("t", "noup", "all")))
        self.assertEqual((M.N_PAIRS, M.SIM_SEED), (E8.N_PAIRS, E8.SIM_SEED))
        self.assertEqual((M.N_PAIRS, M.PAIRS_ALL, M.SIM_SEED), (20_000, 5000, 138))

    def test_bands(self):
        self.assertEqual(M.PLUS_BANDS, E140.GAIN_BANDS)
        self.assertEqual(M.MINUS_EDGES, (-8.0, -5.0, -3.0, -1.0))
        self.assertEqual((M.N_MINUS, M.N_BANDS), (5, 10))
        self.assertEqual([M.band_name(b) for b in range(M.N_BANDS)],
                         ["−8% 未満", "−8〜−5%", "−5〜−3%", "−3〜−1%", "−1〜0%", "+0〜1%", "+1〜3%", "+3〜5%", "+5〜8%", "+8〜10%"])
        self.assertEqual(M.DAY_BANDS, ((1, 5), (6, 10), (11, 15), (16, 19)))

    def test_ruler_lines(self):
        self.assertEqual((M.RULER_SE_RATIO, M.RULER_FALSE), (0.9, 10.0))
        self.assertEqual(M.RULER_WORLD, {"n": E140.WORLD_N, "near": E140.WORLD_NEAR, "passed": E140.WORLD_PASSED})


class TestScenes(unittest.TestCase):
    def test_plus_minus_split_open_days(self):
        # 行 0: 3日目に指値に届く。行 1: 届かない。行 2: 1日目に届く（場面なし）
        g = table(3, {0: {1: 2.0, 2: -1.0, 3: 9.0}, 1: {1: 0.0, 2: 0.5, 3: -4.0, 19: 7.0}})
        T = trades(g, hit_day=[3, HOLD + 1, 1])
        every, plus, minus = M.open_table(T), M.plus_table(T), M.minus_table(T)
        self.assertEqual(every[0].tolist(), [True, True] + [False] * 17)
        self.assertTrue(every[1].all())
        self.assertFalse(every[2].any())
        np.testing.assert_array_equal(plus | minus, every)
        self.assertFalse((plus & minus).any())
        self.assertEqual(np.flatnonzero(plus[0]).tolist(), [0])
        self.assertEqual(np.flatnonzero(minus[0]).tolist(), [1])
        # 0% ちょうどは含み損の場面（プラスは「0% 超」）
        self.assertEqual(np.flatnonzero(plus[1]).tolist(), [1, 18])
        self.assertTrue(minus[1, 0] and minus[1, 2])
        np.testing.assert_array_equal(plus, E140.plus_table(T))

    def test_later_days_do_not_change_earlier_scenes(self):
        g = table(2, {0: {1: 2.0, 2: 3.0, 3: 4.0}, 1: {1: -2.0, 2: 1.0}})
        a = trades(g)
        g2 = g.copy()
        g2[:, 5:] = -7.0
        b = trades(g2)
        for f in (M.open_table, M.plus_table, M.minus_table):
            np.testing.assert_array_equal(f(a)[:, :5], f(b)[:, :5])

    def test_gain_band(self):
        g = np.array([-20.0, -8.0001, -8.0, -5.0, -3.0, -1.0, -0.5, 0.0, 0.01, 1.0, 2.99, 3.0, 5.0, 8.0, 9.99, 10.0, 12.0, np.nan])
        want = [0, 0, 1, 2, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 9, -1, -1, -1]
        self.assertEqual(M.gain_band(g).tolist(), want)
        # プラスの帯は実験140 の帯の番号 + 含み損の帯の数
        plus = np.array([0.5, 2.0, 4.0, 6.0, 9.0])
        np.testing.assert_array_equal(M.gain_band(plus), E140.gain_band(plus) + M.N_MINUS)

    def test_event_of(self):
        T = trades(table(5, {}), wait=[-10.0, -9.99, 10.0, -15.0, -5.0], hit_day=[21, 21, 4, 21, 21])
        self.assertEqual(M.event_of(T).tolist(), [True, False, False, True, False])
        self.assertEqual(M.event_of(T, -5.0).tolist(), [True, True, False, True, True])
        self.assertEqual(M.event_of(T, -15.0).tolist(), [False, False, False, True, False])


class TestSimulate(unittest.TestCase):
    def setUp(self):
        self.lam_g, self.eta_g = E.grid_axes(LAM, ETA)
        self.draws = E8.Draws(300, 7)
        rng = np.random.default_rng(0)
        self.post = rng.random(len(self.lam_g))
        self.shape = np.linspace(1.3, 0.8, HOLD + 1)

    def test_shared_numbers_same_as_e138(self):
        for k, x0 in ((1, 0.03), (7, -0.04), (15, 0.08), (19, -0.12)):
            args = (self.post, self.lam_g, self.eta_g, 0.03, x0, self.shape[k:HOLD], 4.0, 0.8, self.draws)
            mine, theirs = M.simulate_risk(*args), E8.simulate_wait(*args)
            for q in E8.QUANT:
                self.assertEqual(mine[q], theirs[q], (k, q))
            self.assertEqual(set(mine), set(M.QUANT))

    def test_nested_probabilities(self):
        for k, x0 in ((1, 0.03), (7, -0.04), (15, 0.08)):
            r = M.simulate_risk(self.post, self.lam_g, self.eta_g, 0.03, x0, self.shape[k:HOLD], 4.0, 0.8, self.draws)
            self.assertTrue(0.0 <= r["big15"] <= r["big"] <= r["big5"] <= r["loss"] <= 1.0 - r["p"] + 1e-12, r)

    def test_far_below_and_far_above(self):
        point = np.zeros(len(self.lam_g))
        point[np.argmin(np.abs(self.lam_g) + np.abs(self.eta_g + 1.6))] = 1.0      # 向き 0・幅が一番狭い点
        tail = self.shape[18:HOLD]
        low = M.simulate_risk(point, self.lam_g, self.eta_g, 0.001, np.log(0.80), tail, 4.0, 0.8, self.draws)
        high = M.simulate_risk(point, self.lam_g, self.eta_g, 0.001, np.log(1.05), tail, 4.0, 0.8, self.draws)
        self.assertEqual((low["big"], low["big5"], low["big15"], low["loss"]), (1.0, 1.0, 1.0, 1.0))
        self.assertEqual((high["big"], high["big5"], high["big15"], high["loss"]), (0.0, 0.0, 0.0, 0.0))

    def test_no_days_left(self):
        # 残りの日が無ければ、今の終値がそのまま最後の終値（線ちょうどは「以下」に入る）
        r = M.simulate_risk(self.post, self.lam_g, self.eta_g, 0.03, M.LOG_CUTS[0][1], np.zeros(0), 4.0, 0.8, self.draws)
        self.assertEqual((r["p"], r["big"], r["big5"], r["big15"]), (0.0, 1.0, 1.0, 0.0))
        self.assertAlmostEqual(r["e"], -10.0)
        up = M.simulate_risk(self.post, self.lam_g, self.eta_g, 0.03, 0.01, np.zeros(0), 4.0, 0.8, self.draws)
        self.assertEqual((up["big"], up["big5"], up["loss"]), (0.0, 0.0, 0.0))

    def test_custom_cuts(self):
        args = (self.post, self.lam_g, self.eta_g, 0.03, 0.02, self.shape[5:HOLD], 4.0, 0.8, self.draws)
        r = M.simulate_risk(*args, cuts=(("zero", 0.0), ("all", 50.0)))
        base = E8.simulate_wait(*args)
        self.assertAlmostEqual(r["all"], 1.0 - base["p"])                # 線が高ければ「届かなかった」全部
        self.assertGreaterEqual(r["zero"], base["loss"])                 # 「0 以下」は「0 未満」以上
        self.assertNotIn("big", r)


class TestScores(unittest.TestCase):
    def test_dist_score_by_hand(self):
        g = table(2, {0: {1: 5.0, 19: -2.0}, 1: {1: 5.0}})
        T = trades(g, s=[0.02, 0.04])
        d = M.dist_score(T)
        cut = np.log(0.9)
        self.assertAlmostEqual(d[0, 0], -(np.log(1.05) - cut) / (0.02 * np.sqrt(19.0)))
        self.assertAlmostEqual(d[0, 18], -(np.log(0.98) - cut) / (0.02 * np.sqrt(1.0)))
        self.assertGreater(d[1, 0], d[0, 0])                  # 荒いほど高い
        self.assertGreater(d[0, 1], d[0, 0])                  # 含み益が小さいほど高い（2日目は 0%）
        g2 = table(1, {0: {1: 5.0, 10: 5.0}})
        d2 = M.dist_score(trades(g2))
        self.assertGreater(d2[0, 0], d2[0, 9])                # 残りの日数が多いほど高い

    def test_risk_table_falls_back_cell_band_all(self):
        # 過去の取引 4件（行 0〜3）: 1日目だけ場面（ほかの日は指値に届いた後）。測る取引 2件（行 4・5）
        g = table(6, {0: {1: 0.5}, 1: {1: 0.5}, 2: {1: 0.5}, 3: {1: 4.0}, 4: {1: 0.5, 2: 4.0, 6: 0.5}, 5: {1: 6.0}})
        T = trades(g, hit_day=[2, 2, 2, 2, HOLD + 1, 2], wait=[-12.0, -12.0, 3.0, -12.0, 0.0, -30.0])
        plan = [{"period": "P", "past": np.arange(4), "eval": np.array([4, 5])}]
        scene = M.open_table(T)
        tb = M.risk_table(T, plan, scene, min_n=3)
        # +0〜1% × 1〜5日目 のマスは 3場面（2/3 が大負け）。+3〜5% は 1場面でマスも帯も足りず、全体（3/4）
        self.assertAlmostEqual(tb[4, 0], 2.0 / 3.0)
        self.assertAlmostEqual(tb[4, 1], 0.75)
        # +0〜1% × 6〜10日目 はマスに場面が無いので、同じ含み益の帯（3場面）
        self.assertAlmostEqual(tb[4, 5], 2.0 / 3.0)
        self.assertAlmostEqual(tb[5, 0], 0.75)                # +5〜8% は過去に無いので全体
        self.assertTrue(np.isnan(tb[5, 1:]).all())            # 場面でない日は NaN
        self.assertTrue(np.isnan(tb[:4]).all())               # 過去の取引（測らない）は NaN
        # min_n を 5 にすると、どのマスも帯も足りず、全部が全体の割合
        tb5 = M.risk_table(T, plan, scene, min_n=5)
        self.assertTrue(np.allclose(tb5[4][scene[4]], 0.75))
        # 大負けの線を変える
        tb15 = M.risk_table(T, plan, scene, loss=-15.0, min_n=3)
        self.assertAlmostEqual(tb15[4, 0], 0.0)

    def test_risk_table_does_not_use_eval_outcomes(self):
        T, plan, sets = world()
        scene = M.open_table(T)
        a = M.risk_table(T, plan, scene, "past_set")
        last = plan[-1]["eval"]
        R = T.R.copy()
        R[last, 0] = -50.0
        T2 = E8.Trades(C=T.C, H=T.H, entry=T.entry, s=T.s, R=R, hit_day=T.hit_day, month=T.month, period=T.period)
        b = M.risk_table(T2, plan, scene, "past_set")
        np.testing.assert_array_equal(a[last], b[last])
        ev = np.concatenate([sp["eval"] for sp in plan])
        self.assertTrue(np.isfinite(a[ev][scene[ev]]).all())
        self.assertTrue(((a[ev][scene[ev]] >= 0) & (a[ev][scene[ev]] <= 1)).all())
        # past_set（過去の同じ対象の取引）と past（過去の取引の全部）は別の表
        self.assertFalse(np.array_equal(a[ev], M.risk_table(T, plan, scene, "past")[ev], equal_nan=True))

    def test_score_tables(self):
        g = table(2, {0: {1: 5.0}, 1: {1: 1.0}})
        T = trades(g, s=[0.02, 0.04])
        m, n, t = np.full(g.shape, 0.1), np.full(g.shape, 0.2), np.full(g.shape, 0.3)
        sc = M.score_tables(T, m, n, t)
        self.assertEqual(list(sc), [k for k, _ in M.SCORES])
        self.assertGreater(sc["gain"][1, 0], sc["gain"][0, 0])            # 含み益が小さいほど高い
        self.assertTrue((sc["rough"][1] == 0.04).all() and (sc["rough"][0] == 0.02).all())
        np.testing.assert_array_equal(sc["dist"], M.dist_score(T))
        self.assertTrue((sc["model"] == 0.1).all() and (sc["noup"] == 0.2).all() and (sc["table"] == 0.3).all())
        # 残りの日数: 1日目は 19、19日目は 1（どの取引も同じ）
        self.assertEqual(sc["days"][0].tolist(), list(range(19, 0, -1)))
        np.testing.assert_array_equal(sc["days"][0], sc["days"][1])


class TestAuc(unittest.TestCase):
    def test_by_hand(self):
        s = np.array([3.0, 1.0, 2.0, 2.0, 0.0])
        y = np.array([True, True, False, False, False])
        # 組: (3 > 2, 3 > 2, 3 > 0) = 3、(1 < 2, 1 < 2, 1 > 0) = 1 → 4/6
        a, inf = M.auc_infl(s, y)
        self.assertAlmostEqual(a, 4.0 / 6.0)
        self.assertAlmostEqual(inf.sum(), 0.0)
        # 寄与: 大負けの場面は（勝った相手の割合 − 当たり具合）÷ 大負けの場面の数
        np.testing.assert_allclose(inf[:2], [(1.0 - a) / 2.0, (1.0 / 3.0 - a) / 2.0])
        np.testing.assert_allclose(inf[2:], [(0.5 - a) / 3.0, (0.5 - a) / 3.0, (1.0 - a) / 3.0])

    def test_ties_perfect_reverse(self):
        y = np.array([True, False, True, False])
        self.assertAlmostEqual(M.auc_infl(np.array([1.0, 1.0, 1.0, 1.0]), y)[0], 0.5)
        self.assertAlmostEqual(M.auc_infl(np.array([2.0, 1.0, 3.0, 0.0]), y)[0], 1.0)
        self.assertAlmostEqual(M.auc_infl(np.array([0.0, 1.0, 0.5, 2.0]), y)[0], 0.0)
        self.assertAlmostEqual(M.auc_infl(np.array([1.0, 1.0, 2.0, 0.0]), y)[0], (0.5 + 1.0 + 1.0 + 1.0) / 4.0)

    def test_same_as_brute_force(self):
        rng = np.random.default_rng(1)
        y = rng.random(400) < 0.15
        s = np.round(rng.standard_normal(400) + 0.8 * y, 1)          # 丸めて同じ点を作る
        a, inf = M.auc_infl(s, y)
        self.assertAlmostEqual(a, brute_auc(s, y))
        self.assertAlmostEqual(M.auc_infl(-s, y)[0], 1.0 - a)
        self.assertAlmostEqual(inf.sum(), 0.0)

    def test_one_class_is_nan(self):
        a, inf = M.auc_infl(np.array([1.0, 2.0]), np.array([True, True]))
        self.assertTrue(np.isnan(a))
        self.assertTrue((inf == 0).all())
        with self.assertRaises(ValueError):
            M.auc_infl(np.array([1.0, np.nan]), np.array([True, False]))

    def test_within_strata(self):
        rng = np.random.default_rng(2)
        y = rng.random(300) < 0.2
        st = rng.integers(0, 4, 300)
        s = rng.standard_normal(300) + 0.7 * y + 5.0 * st            # 帯の違いが大きい点
        a, inf = M.auc_infl(s, y, st)
        num = den = 0.0
        for b in range(4):
            m = st == b
            P, N = int((m & y).sum()), int((m & ~y).sum())
            num += brute_auc(s[m], y[m]) * P * N
            den += P * N
        self.assertAlmostEqual(a, num / den)
        self.assertAlmostEqual(inf.sum(), 0.0)
        # 帯の番号そのものを点にすると、帯の中では全部が同じ点 → 50%
        self.assertAlmostEqual(M.auc_infl(st.astype(float), y, st)[0], 0.5)
        # 片方しか無い帯は数えない
        y2, st2 = np.array([True, False, True, True]), np.array([0, 0, 1, 1])
        a2, inf2 = M.auc_infl(np.array([2.0, 1.0, 5.0, 6.0]), y2, st2)
        self.assertAlmostEqual(a2, 1.0)
        self.assertTrue((inf2[2:] == 0).all())

    def test_cluster_se(self):
        inf = np.array([0.1, -0.3, 0.2, 0.05, -0.05])
        month = np.array(["a", "a", "b", "b", "c"])
        self.assertAlmostEqual(M.cluster_se(inf, month), np.sqrt(0.2 ** 2 + 0.25 ** 2 + 0.05 ** 2))
        self.assertTrue(np.isnan(M.cluster_se(inf, np.array(["a"] * 5))))

    def test_boot_matrix_matches_rebuilt_sample(self):
        rng = np.random.default_rng(3)
        n, months = 300, 6
        month = rng.integers(0, months, n)
        y = rng.random(n) < 0.2
        s = np.round(rng.standard_normal(n) + 0.6 * y, 1)
        mi, Mn = M.month_index(month)
        self.assertEqual(Mn, months)
        U = M.auc_matrix(s, y, mi, Mn)
        pos_m = np.bincount(mi[y], minlength=Mn).astype(float)
        neg_m = np.bincount(mi[~y], minlength=Mn).astype(float)
        self.assertAlmostEqual(U.sum(), brute_auc(s, y) * y.sum() * (~y).sum())
        self.assertAlmostEqual(M.auc_boot(U, pos_m, neg_m, np.ones((1, Mn)))[0], M.auc_infl(s, y)[0])
        # 月を重ねて（重みの回数だけ）表を作り直して数えた数と同じ
        W = M.boot_weights(Mn, 5, 11)
        got = M.auc_boot(U, pos_m, neg_m, W)
        for r in range(len(W)):
            idx = np.concatenate([np.flatnonzero(mi == m) for m in range(Mn) for _ in range(int(W[r, m]))])
            self.assertAlmostEqual(got[r], brute_auc(s[idx], y[idx]))

    def test_boot_weights(self):
        W = M.boot_weights(12, 50, 141)
        self.assertEqual(W.shape, (50, 12))
        self.assertTrue((W.sum(axis=1) == 12).all())
        np.testing.assert_array_equal(W, M.boot_weights(12, 50, 141))
        self.assertFalse(np.array_equal(W, M.boot_weights(12, 50, 142)))
        self.assertEqual(M.boot_weights(12, 0, 141).shape, (0, 12))
        # 大負けの場面の無い引き直しは NaN
        U = np.array([[0.0, 1.0], [0.0, 0.0]])
        out = M.auc_boot(U, np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([[0.0, 2.0], [1.0, 1.0]]))
        self.assertTrue(np.isnan(out[0]))
        self.assertAlmostEqual(out[1], 1.0)


class TestCapture(unittest.TestCase):
    def test_flags_by_hand(self):
        s = np.array([5.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        # 3割 = 3場面: 一番上の 1場面と、同じ点の 3場面に 2/3 ずつ
        f = M.flags_top(s, 0.3)
        np.testing.assert_allclose(f, [1.0, 2 / 3, 2 / 3, 2 / 3, 0, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(f.sum(), 3.0)
        np.testing.assert_allclose(M.flags_top(s, 0.4), [1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(M.flags_top(s, 0.6), [1, 1, 1, 1, 1, 0.2, 0.2, 0.2, 0.2, 0.2])
        np.testing.assert_allclose(M.flags_top(s, 1.0), np.ones(10))
        np.testing.assert_allclose(M.flags_top(s, 0.0), np.zeros(10))
        # 並びを変えても、場面ごとの警告は同じ
        p = np.random.default_rng(0).permutation(10)
        np.testing.assert_allclose(M.flags_top(s[p], 0.3), f[p])
        self.assertEqual(len(M.flags_top(np.zeros(0), 0.3)), 0)
        with self.assertRaises(ValueError):
            M.flags_top(np.array([1.0, np.nan]), 0.5)

    def test_capture_by_hand(self):
        s = np.array([5.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        y = np.array([True, True, False, False, True, False, False, False, False, True])
        mi = np.zeros(10, dtype=np.int64)
        cap = M.capture_boot(s, y, mi, 1, (0.3, 0.4, 0.6, 1.0), np.ones((1, 1)))[0]
        # 3割: 1 + 2/3（同じ点の組の大負け 1場面の按分）= 5/3 ÷ 大負け 4場面
        np.testing.assert_allclose(cap, [(1 + 2 / 3) / 4, 2 / 4, (3 + 0.2) / 4, 1.0])

    def test_capture_matches_flags_and_rebuilt_sample(self):
        rng = np.random.default_rng(4)
        n, months = 400, 5
        month = rng.integers(0, months, n)
        y = rng.random(n) < 0.15
        s = np.round(rng.standard_normal(n) + 0.9 * y, 1)
        mi, Mn = M.month_index(month)
        shares = (0.1, 0.25, 0.5)
        one = M.capture_boot(s, y, mi, Mn, shares, np.ones((1, Mn)))[0]
        for si, share in enumerate(shares):
            f = M.flags_top(s, share)
            self.assertAlmostEqual(one[si], (f * y).sum() / y.sum())
        W = M.boot_weights(Mn, 6, 5)
        got = M.capture_boot(s, y, mi, Mn, shares, W, chunk=4)
        for r in range(len(W)):
            idx = np.concatenate([np.flatnonzero(mi == m) for m in range(Mn) for _ in range(int(W[r, m]))])
            for si, share in enumerate(shares):
                f = M.flags_top(s[idx], share)
                self.assertAlmostEqual(got[r, si], (f * y[idx]).sum() / y[idx].sum(), places=9)

    def test_average_capture_is_the_ranking_number(self):
        # 警告の数（場面の 0〜100%）でならした「捕まえた割合」= 大負けの場面の割合 ÷ 2 +（1 − 大負けの場面の割合）× 順位の当たり具合
        rng = np.random.default_rng(6)
        n = 500
        y = rng.random(n) < 0.12
        mi = np.zeros(n, dtype=np.int64)
        grid = (np.arange(4000) + 0.5) / 4000.0
        area = {}
        for name, lift in (("good", 1.2), ("weak", 0.2)):
            s = np.round(rng.standard_normal(n) + lift * y, 1)
            area[name] = (float(M.capture_boot(s, y, mi, 1, grid, np.ones((1, 1)))[0].mean()), M.auc_infl(s, y)[0])
            self.assertAlmostEqual(area[name][0], y.mean() / 2.0 + (1.0 - y.mean()) * area[name][1], places=3)
        self.assertAlmostEqual(area["good"][0] - area["weak"][0], (1.0 - y.mean()) * (area["good"][1] - area["weak"][1]), places=3)

    def test_perfect_and_empty(self):
        y = np.array([True] * 2 + [False] * 8)
        mi = np.zeros(10, dtype=np.int64)
        cap = M.capture_boot(y.astype(float), y, mi, 1, (0.1, 0.2, 0.5), np.ones((1, 1)))[0]
        np.testing.assert_allclose(cap, [0.5, 1.0, 1.0])
        none = M.capture_boot(np.arange(10.0), np.zeros(10, dtype=bool), mi, 1, (0.5,), np.ones((1, 1)))
        self.assertTrue(np.isnan(none).all())
        self.assertEqual(M.capture_boot(np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64), 1, (0.5,),
                                        np.ones((1, 1))).shape, (1, 1))


def block_inputs(seed=5, n=600, months=12):
    rng = np.random.default_rng(seed)
    trade = np.repeat(np.arange(n // 3), 3)
    month = np.repeat(rng.integers(0, months, n // 3), 3)
    y = np.repeat(rng.random(n // 3) < 0.2, 3)
    good = rng.standard_normal(n) + 1.2 * y
    weak = rng.standard_normal(n) + 0.3 * y
    gb = rng.integers(5, 10, n)
    db = rng.integers(0, 4, n)
    reach = ~y & (rng.random(n) < 0.5)
    wait = np.where(y, -15.0, np.where(reach, 10.0, rng.normal(0, 4, n)))
    return {"model": good, "gain": weak, "rough": rng.standard_normal(n)}, y, month, trade, reach, wait, gb, db


class TestBlocks(unittest.TestCase):
    def test_risk_block_numbers(self):
        sc, y, month, trade, reach, wait, gb, db = block_inputs()
        b = M.risk_block(sc, y, month, trade, reach, wait, gb, db, reps=80, seed=3)
        self.assertEqual((b["n"], b["trades"], b["events"]), (600, 200, int(y.sum())))
        self.assertEqual(b["event_trades"], int(y.sum()) // 3)
        self.assertAlmostEqual(b["rate"], y.mean() * 100.0)
        for name in sc:
            self.assertAlmostEqual(b["auc"][name]["auc"], brute_auc(sc[name], y))
            self.assertAlmostEqual(b["auc"][name]["se"], M.cluster_se(M.auc_infl(sc[name], y)[1], month))
            self.assertGreater(b["auc"][name]["se_boot"], 0.0)
        self.assertEqual(set(b["diff"]), {"gain", "rough"})
        for r in ("gain", "rough"):
            d = b["diff"][r]
            self.assertAlmostEqual(d["diff"], b["auc"]["model"]["auc"] - b["auc"][r]["auc"])
            lin = M.cluster_se(M.auc_infl(sc["model"], y)[1] - M.auc_infl(sc[r], y)[1], month)
            self.assertAlmostEqual(d["se_lin"], lin)
            self.assertAlmostEqual(d["se"], max(d["se_lin"], d["se_boot"]))
            self.assertAlmostEqual(d["z"], d["diff"] / d["se"])
            # 2つの標準誤差は同じ大きさ（作りが違うので、ぴったりは合わない）
            self.assertLess(abs(np.log(d["se_boot"] / d["se_lin"])), 0.5)
        self.assertGreater(b["diff"]["rough"]["z"], 2.0)
        # 月の数・大負けの場面のある月・多い 3つの月が占める割合
        ev = np.array([y[month == m].sum() for m in np.unique(month)])
        self.assertEqual((b["months"], b["event_months"]), (len(ev), int((ev > 0).sum())))
        self.assertAlmostEqual(b["top3"], np.sort(ev)[::-1][:3].sum() / ev.sum() * 100.0)
        self.assertNotIn("periods", b)

    def test_risk_block_curve(self):
        # 警告の数を 5% きざみで動かした並び（図に使う参考の数）。例に並べる 1割・4件に1件・半分の数と同じ
        sc, y, month, trade, reach, wait, gb, db = block_inputs()
        b = M.risk_block(sc, y, month, trade, reach, wait, gb, db, reps=10, seed=3)
        cv = b["curve"]
        self.assertEqual(cv["shares"], list(M.CURVE_SHARES))
        self.assertEqual((len(M.CURVE_SHARES), M.CURVE_SHARES[0], M.CURVE_SHARES[-1]), (20, 0.05, 1.0))
        self.assertEqual(set(cv), {"shares"} | set(sc))
        for name in sc:
            c = cv[name]
            self.assertEqual([len(c[k]) for k in ("capture", "hit_rate", "reach")], [20, 20, 20])
            self.assertTrue(all(b2 >= a2 - 1e-9 for a2, b2 in zip(c["capture"], c["capture"][1:])))
            self.assertAlmostEqual(c["capture"][-1], 100.0)
            self.assertAlmostEqual(c["hit_rate"][-1], y.mean() * 100.0)
            self.assertAlmostEqual(c["reach"][-1], reach.mean() * 100.0)
            for share in M.SHARES:
                k = M.CURVE_SHARES.index(share)
                ref = b["cap"][f"{share:g}"][name]
                self.assertAlmostEqual(c["capture"][k], ref["capture"])
                self.assertAlmostEqual(c["hit_rate"][k], ref["hit_rate"])
                self.assertAlmostEqual(c["reach"][k], ref["reach"])
            f = M.flags_top(sc[name], 0.35)
            k = M.CURVE_SHARES.index(0.35)
            self.assertAlmostEqual(c["capture"][k], (f * y).sum() / y.sum() * 100.0)

    def test_risk_block_periods(self):
        sc, y, month, trade, reach, wait, gb, db = block_inputs()
        period = np.where(month < 6, "A", np.where(month < 11, "B", "C")).astype(object)
        y2 = y & (period != "C")                                # C の期間には大負けが無い
        b = M.risk_block(sc, y2, month, trade, reach, wait, gb, db, reps=10, seed=3, period=period)
        self.assertEqual([r["period"] for r in b["periods"]], ["A", "B", "C"])
        self.assertEqual(sum(r["n"] for r in b["periods"]), 600)
        self.assertEqual(sum(r["events"] for r in b["periods"]), int(y2.sum()))
        for r in b["periods"][:2]:
            m = period == r["period"]
            for name in sc:
                self.assertAlmostEqual(r["auc"][name], brute_auc(sc[name][m], y2[m]))
            self.assertEqual(r["event_trades"], len(np.unique(trade[m & y2])))
        self.assertEqual(b["periods"][2]["auc"], {})          # 比べられない期間
        for name in ("gain", "rough"):
            ups = sum(r["auc"]["model"] > r["auc"][name] for r in b["periods"][:2])
            self.assertEqual(b["period_ups"][name], [ups, 2])

    def test_risk_block_capture(self):
        sc, y, month, trade, reach, wait, gb, db = block_inputs()
        b = M.risk_block(sc, y, month, trade, reach, wait, gb, db, reps=80, seed=3)
        self.assertEqual(list(b["cap"]), ["0.1", "0.25", "0.5"])
        for key, share in (("0.1", 0.1), ("0.25", 0.25), ("0.5", 0.5)):
            for name in sc:
                f = M.flags_top(sc[name], share)
                c = b["cap"][key][name]
                self.assertAlmostEqual(c["flagged"], share * 600)
                self.assertAlmostEqual(c["capture"], (f * y).sum() / y.sum() * 100.0)
                self.assertAlmostEqual(c["hit_rate"], (f * y).sum() / f.sum() * 100.0)
                self.assertAlmostEqual(c["reach"], (f * reach).sum() / f.sum() * 100.0)
                self.assertAlmostEqual(c["lose"], (f * (wait < 0)).sum() / f.sum() * 100.0)
                self.assertEqual(c["trades"], len(np.unique(trade[f > 0])))
                self.assertGreater(c["se"], 0.0)
            for r in ("gain", "rough"):
                cd = b["cap_diff"][key][r]
                self.assertAlmostEqual(cd["diff"], b["cap"][key]["model"]["capture"] - b["cap"][key][r]["capture"])
                self.assertAlmostEqual(cd["z"], cd["diff"] / cd["se"])
        # 同じ種なら同じ数、種を変えると引き直しの標準誤差だけ変わる
        again = M.risk_block(sc, y, month, trade, reach, wait, gb, db, reps=80, seed=3)
        self.assertEqual(json.dumps(E134._plain(b), sort_keys=True), json.dumps(E134._plain(again), sort_keys=True))
        other = M.risk_block(sc, y, month, trade, reach, wait, gb, db, reps=80, seed=4)
        self.assertEqual(other["diff"]["gain"]["se_lin"], b["diff"]["gain"]["se_lin"])
        self.assertNotEqual(other["diff"]["gain"]["se_boot"], b["diff"]["gain"]["se_boot"])

    def test_risk_block_within(self):
        sc, y, month, trade, reach, wait, gb, db = block_inputs()
        sc = dict(sc, band=gb.astype(float))
        b = M.risk_block(sc, y, month, trade, reach, wait, gb, db, reps=20, seed=3)
        for kind, st in (("gain", gb), ("cell", gb * 100 + db)):
            for name in sc:
                self.assertAlmostEqual(b["within"][kind][name]["auc"], M.auc_infl(sc[name], y, st)[0])
            d = b["within_diff"][kind]["gain"]
            self.assertAlmostEqual(d["diff"], b["within"][kind]["model"]["auc"] - b["within"][kind]["gain"]["auc"])
        # 含み益の帯そのものを点にすると、帯をそろえた順位の当たり具合は 50%
        self.assertAlmostEqual(b["within"]["gain"]["band"]["auc"], 0.5)
        self.assertAlmostEqual(b["within"]["cell"]["band"]["auc"], 0.5)

    def test_risk_block_without_both_classes(self):
        sc, y, month, trade, reach, wait, gb, db = block_inputs()
        none = M.risk_block(sc, np.zeros_like(y), month, trade, reach, wait, gb, db, reps=10)
        self.assertEqual((none["events"], none["auc"], none["diff"], none["cap"]), (0, {}, {}, {}))
        self.assertEqual(M.judge(none)["text"], "判定できない（大負けで終わった取引が 30件に満たない）")
        empty = M.risk_block({k: v[:0] for k, v in sc.items()}, y[:0], month[:0], trade[:0], reach[:0], wait[:0], gb[:0], db[:0])
        self.assertEqual((empty["n"], empty["events"]), (0, 0))

    def test_scene_and_trade_blocks(self):
        # 4取引。行 0: 1・2日目がプラス（大負け）。行 1: 2日目がプラス。行 2: 1日目がプラス（3日目に届く）。行 3: プラスの日なし
        g = table(4, {0: {1: 1.0, 2: 2.0}, 1: {1: -1.0, 2: 6.0}, 2: {1: 4.0, 2: 9.0}, 3: {}}, fill=-2.0)
        T = trades(g, hit_day=[HOLD + 1, HOLD + 1, 3, HOLD + 1], wait=[-12.0, 1.0, 10.0, -20.0], month=[0, 0, 1, 1])
        plus = M.plus_table(T)
        rows = np.array([True, True, True, True])
        score = table(4, {0: {1: 0.9, 2: 0.1}, 1: {2: 0.5}, 2: {1: 0.3, 2: 0.2}})
        sc = {"model": score, "gain": -T.gain}
        b = M.scene_block(T, rows, plus, sc, reps=0)
        # プラスの場面: 行 0 の 1・2日目、行 1 の 2日目、行 2 の 1・2日目 = 5場面（行 3 は無い）
        self.assertEqual((b["n"], b["trades"], b["events"], b["event_trades"]), (5, 3, 2, 1))
        # 型の点: 大負けの場面 (0.9, 0.1) と、そうでない (0.5, 0.3, 0.2) → 3 + 0 = 3/6
        self.assertAlmostEqual(b["auc"]["model"]["auc"], 0.5)
        # 含み益が小さい順: 大負け (1%, 2%) は、そうでない (6%, 4%, 9%) の全部より小さい → 100%
        self.assertAlmostEqual(b["auc"]["gain"]["auc"], 1.0)
        self.assertAlmostEqual(b["diff"]["gain"]["diff"], -0.5)
        t = M.trade_block(T, rows, plus, sc, reps=0)
        # 取引の単位: プラスで引けた最初の日（行 0 は 1日目 0.9、行 1 は 2日目 0.5、行 2 は 1日目 0.3）
        self.assertEqual((t["n"], t["trades"], t["events"]), (3, 3, 1))
        self.assertAlmostEqual(t["auc"]["model"]["auc"], 1.0)
        # 対象を絞る
        b2 = M.scene_block(T, np.array([True, False, True, True]), plus, sc, reps=0)
        self.assertEqual((b2["n"], b2["trades"]), (4, 2))
        # 大負けの線を −15% にすると、プラスの場面のある取引に大負けは無い
        self.assertEqual(M.scene_block(T, rows, plus, sc, loss=-15.0, reps=0)["events"], 0)


class TestCountsAndCalib(unittest.TestCase):
    def setUp(self):
        g = table(5, {0: {1: 1.0, 2: 2.0}, 1: {1: -1.0, 2: 6.0}, 2: {1: 4.0, 2: 9.0}, 3: {}, 4: {5: 0.5}}, fill=-2.0)
        self.T = trades(g, hit_day=[HOLD + 1, HOLD + 1, 3, HOLD + 1, HOLD + 1], wait=[-12.0, 1.0, 10.0, -20.0, -11.0],
                        month=[0, 0, 1, 1, 2])
        self.plus = M.plus_table(self.T)
        self.rows = np.ones(5, dtype=bool)

    def test_event_counts(self):
        e = M.event_counts(self.T, self.rows, self.plus)
        self.assertEqual(e, {"rows": 5, "with_plus": 4, "events": 3, "events_with_plus": 2, "events_without_plus": 1, "reach": 1})
        e2 = M.event_counts(self.T, np.array([True, True, False, False, False]), self.plus)
        self.assertEqual((e2["rows"], e2["events"], e2["reach"]), (2, 1, 0))

    def test_warn_counts(self):
        # プラスの場面は 6つ: (0,1) (0,2) (1,2) (2,1) (2,2) (4,5)。点の高い順に半分 = 3場面に警告
        score = table(5, {0: {1: 0.9, 2: 0.1}, 1: {2: 0.8}, 2: {1: 0.7, 2: 0.2}, 4: {5: 0.05}})
        w = M.warn_counts(self.T, self.rows, self.plus, score, 0.5)
        # 警告: (0,1)・(1,2)・(2,1) → 取引 0・1・2。大負けは行 0 と行 4（行 3 はプラスの場面なし）
        self.assertEqual((w["trades"], w["warned"], w["events"], w["caught"]), (4, 3, 2, 1))
        self.assertEqual((w["reach"], w["reach_warned"], w["other_warned"]), (1, 1, 1))
        self.assertEqual(w["first_day"], [1, 0, 0, 0])
        self.assertEqual(sum(w["first_gain"]), 1)
        self.assertEqual(w["first_gain"][M.N_MINUS + 1], 1)                 # +1〜3% の帯（1% は下の端）
        # 全部に警告を出せば、プラスの場面のある大負けの取引は全部捕まる
        full = M.warn_counts(self.T, self.rows, self.plus, score, 1.0)
        self.assertEqual((full["warned"], full["caught"], full["reach_warned"]), (4, 2, 1))
        self.assertEqual(full["first_day"], [2, 0, 0, 0])
        zero = M.warn_counts(self.T, self.rows, self.plus, score, 0.0)
        self.assertEqual((zero["warned"], zero["caught"], zero["first_day"]), (0, 0, [0, 0, 0, 0]))

    def test_calib_tables(self):
        prob = table(5, {0: {1: 0.5, 2: 0.5}, 1: {2: 0.1}, 2: {1: 0.1, 2: 0.1}, 4: {5: 0.3}})
        base = np.full(prob.shape, 0.5)
        c = M.calib_tables(self.T, self.rows, self.plus, prob, base, levels=(0.2, 0.9))
        self.assertEqual(c["n"], 6)
        whole = c["cells"][0]
        self.assertEqual(whole["name"], "全体")
        self.assertAlmostEqual(whole["pred"], (0.5 + 0.5 + 0.1 + 0.1 + 0.1 + 0.3) / 6)
        self.assertAlmostEqual(whole["real"], 3.0 / 6.0)                     # 行 0 の 2場面と行 4 の 1場面
        self.assertEqual(sum(x["n"] for x in c["gain"]), 6)
        self.assertEqual([x["name"] for x in c["day"]], ["1〜5日目"])
        self.assertEqual(c["cells_n"], len(c["cells"]) + len(c["gain"]) + len(c["day"]))
        y = np.array([1, 1, 0, 0, 0, 1.0])
        p = np.array([0.5, 0.5, 0.1, 0.1, 0.1, 0.3])
        self.assertAlmostEqual(c["brier"]["model"], ((p - y) ** 2).mean())
        self.assertAlmostEqual(c["brier"]["table"], 0.25)
        self.assertAlmostEqual(c["brier"]["diff"], ((p - y) ** 2).mean() - 0.25)
        lv = c["levels"]
        self.assertEqual([x["n"] for x in lv], [3, 0])
        self.assertAlmostEqual(lv[0]["real"], 100.0)
        self.assertEqual(lv[0]["trades"], 2)
        self.assertTrue(np.isnan(lv[1]["real"]))
        # その高さ以上の日が1日でもあった取引: 0.2 以上は行 0 と行 4（どちらも大負け）。0.9 以上は無い
        self.assertEqual((lv[0]["trade_events"], lv[0]["trade_reach"]), (2, 0))
        self.assertEqual((lv[1]["trades"], lv[1]["trade_events"], lv[1]["trade_reach"]), (0, 0, 0))
        # 0.05 以上は場面の全部: 取引は行 0・1・2・4。大負け 2件（行 0・4）・待てば届いた 1件（行 2）
        low = M.calib_tables(self.T, self.rows, self.plus, prob, base, levels=(0.05,))["levels"][0]
        self.assertEqual((low["n"], low["trades"], low["trade_events"], low["trade_reach"]), (6, 4, 2, 1))


class TestJudge(unittest.TestCase):
    @staticmethod
    def block(zg, zr, events=40):
        return {"event_trades": events, "diff": {"gain": {"z": zg}, "rough": {"z": zr}, "noup": {"z": 9.0}}}

    def test_wins_need_both(self):
        v = M.judge(self.block(2.5, 3.0))
        self.assertEqual((v["text"], v["ok"], v["enough"]), ("簡単な目安より当たる", True, True))
        self.assertEqual(v["wins"], {"gain": True, "rough": True})
        v = M.judge(self.block(2.5, 1.0))
        self.assertEqual((v["text"], v["ok"]), ("簡単な目安より当たるとは言えない", False))
        self.assertEqual(v["wins"], {"gain": True, "rough": False})

    def test_loses_if_either(self):
        v = M.judge(self.block(3.0, -2.5))
        self.assertEqual((v["text"], v["ok"]), ("簡単な目安に負ける", False))
        self.assertEqual(v["loses"], {"gain": False, "rough": True})
        self.assertEqual(M.judge(self.block(-0.5, -1.9))["text"], "簡単な目安より当たるとは言えない")

    def test_exactly_two_is_not_beyond(self):
        self.assertEqual(M.judge(self.block(2.0, 5.0))["text"], "簡単な目安より当たるとは言えない")
        self.assertEqual(M.judge(self.block(-2.0, 5.0))["text"], "簡単な目安より当たるとは言えない")
        self.assertEqual(M.judge(self.block(2.0001, 2.0001))["text"], "簡単な目安より当たる")

    def test_too_few_events(self):
        v = M.judge(self.block(9.0, 9.0, events=29))
        self.assertEqual((v["ok"], v["enough"]), (False, False))
        self.assertTrue(v["text"].startswith("判定できない"))
        self.assertTrue(M.judge(self.block(9.0, 9.0, events=30))["ok"])
        self.assertFalse(M.judge(self.block(float("nan"), 9.0))["ok"])
        # 読みの相手（更新なしの型など）は判定に入らない
        self.assertEqual(set(M.judge(self.block(3.0, 3.0))["z"]), {"gain", "rough"})


class TestModels(unittest.TestCase):
    def test_plus_scenes_same_as_e138(self):
        T, plan, sets = world()
        J = sets[NEAR_SET] & np.isfinite(T.s)
        m = M.plus_table(T) & J[:, None]
        mine = models()
        theirs = E8.run_models(T, plan, {M.MAIN: m, M.NOUP: m}, pairs=400, **KW)
        ev = np.zeros(len(T), dtype=bool)
        for sp in plan:
            ev[sp["eval"]] = True
        m = m & ev[:, None]
        self.assertGreater(int(m.sum()), 300)
        for a in (MAIN, NOUP):
            for q in E8.QUANT:
                np.testing.assert_array_equal(mine["pred"][a][q][m], theirs["pred"][a][q][m])
        np.testing.assert_array_equal(mine["post_wide"][m], theirs["post_wide"][m])
        self.assertEqual(list(mine["fit"]), [sp["period"] for sp in plan])

    def test_all_arms_use_their_own_pairs(self):
        T, plan, sets = world()
        ok = np.isfinite(T.s)
        ev = np.zeros(len(T), dtype=bool)
        for sp in plan:
            ev[sp["eval"]] = True
        A = sets[ALL_SET] & ok & ev
        J = sets[NEAR_SET] & ok & ev
        ma = M.plus_table(T) & A[:, None]
        mine = models()
        ref = E8.run_models(T, plan, {M.MAIN_ALL: ma, M.NOUP_ALL: ma}, pairs=200, **KW)
        for a in (MAIN_ALL, NOUP_ALL):
            for q in E8.QUANT:
                np.testing.assert_array_equal(mine["pred"][a][q][ma], ref["pred"][a][q][ma])
            self.assertTrue(np.isnan(mine["pred"][a]["big"][~ma]).all())          # 候補の全部はプラスの場面だけ
        every = M.open_table(T) & J[:, None]
        for a in (MAIN, NOUP):
            self.assertTrue(np.isfinite(mine["pred"][a]["big"][every]).all())     # 惜しい帯以上は全部の場面
            self.assertTrue(np.isnan(mine["pred"][a]["big"][~every]).all())
        # 更新なしの型は、事後分布の幅を出さない（更新ありの型のものだけ）
        self.assertTrue(np.isfinite(mine["post_wide"][every]).all())

    def test_probabilities_are_nested(self):
        T, plan, sets = world()
        mine = models()
        for a in (MAIN, NOUP, MAIN_ALL):
            pr = mine["pred"][a]
            m = np.isfinite(pr["big"])
            self.assertTrue((pr["big15"][m] <= pr["big"][m] + 1e-12).all())
            self.assertTrue((pr["big"][m] <= pr["big5"][m] + 1e-12).all())
            self.assertTrue((pr["big5"][m] <= pr["loss"][m] + 1e-12).all())
            self.assertTrue((pr["loss"][m] <= 1.0 - pr["p"][m] + 1e-12).all())
        # 含み損の場面は、プラスの場面より大負けの確率が高い（平均）
        J = sets[NEAR_SET] & np.isfinite(T.s)
        big = mine["pred"][MAIN]["big"]
        self.assertGreater(np.nanmean(big[M.minus_table(T) & J[:, None]]), np.nanmean(big[M.plus_table(T) & J[:, None]]))

    def test_plus_only_and_parallel(self):
        T, plan, sets = world()
        full = models()
        part = M.predict(T, plan, sets, pairs=400, all_sets=False, plus_only=True, workers=2, **KW)
        self.assertEqual(set(part["pred"]), {MAIN, NOUP})
        m = np.isfinite(part["pred"][MAIN]["big"])
        J = sets[NEAR_SET] & np.isfinite(T.s)
        ev = np.zeros(len(T), dtype=bool)
        for sp in plan:
            ev[sp["eval"]] = True
        np.testing.assert_array_equal(m, M.plus_table(T) & (J & ev)[:, None])
        for a in (MAIN, NOUP):
            for q in M.QUANT:
                np.testing.assert_array_equal(part["pred"][a][q][m], full["pred"][a][q][m])

    def test_only_t_arms(self):
        T, plan, sets = world()
        need = {("normal", "upd", "mix"): M.plus_table(T)}
        with self.assertRaises(ValueError):
            M.run_models(T, plan[:1], need, {("normal", "upd", "mix"): 50}, **KW)

    def test_fingerprint_and_files(self):
        T, plan, sets = world()
        kw = dict(pairs=400, seed=5, nus=(4.0,), lam=LAM)
        a = M.fingerprint(T, plan, sets, **kw)
        self.assertEqual(a, M.fingerprint(T, plan, sets, **kw))
        self.assertEqual(len(a), 64)
        # その後の結果（損益の表）を変えても同じ印。値動き・対象・決めごとを変えると違う印
        R = T.R.copy()
        R[:, 0] = -99.0
        T2 = E8.Trades(C=T.C, H=T.H, entry=T.entry, s=T.s, R=R, hit_day=T.hit_day, month=T.month, period=T.period)
        self.assertEqual(a, M.fingerprint(T2, plan, sets, **kw))
        C = T.C.copy()
        C[0, 3] *= 1.01
        T3 = E8.Trades(C=C, H=T.H, entry=T.entry, s=T.s, R=T.R, hit_day=T.hit_day, month=T.month, period=T.period)
        self.assertNotEqual(a, M.fingerprint(T3, plan, sets, **kw))
        self.assertNotEqual(a, M.fingerprint(T, plan, sets, **dict(kw, pairs=401)))
        self.assertNotEqual(a, M.fingerprint(T, plan[:-1], sets, **kw))
        sets2 = dict(sets)
        flip = sets[NEAR_SET].copy()
        flip[0] = ~flip[0]
        sets2[NEAR_SET] = flip
        self.assertNotEqual(a, M.fingerprint(T, plan, sets2, **kw))
        # 本番の入口（main）が渡す形: 数の並び（格子・自由度・線）と、名前の並び（型の出す数）。名前が変われば違う印
        full = dict(pairs=M.N_PAIRS, pairs_all=M.PAIRS_ALL, seed=M.SIM_SEED, nus=E8.NUS, lam=E8.LAM, eta=E8.ETA,
                    min_set=E8.MIN_PAST_SET, quant=list(M.QUANT), cuts=[c for _, c in M.LOG_CUTS])
        b = M.fingerprint(T, plan, sets, **full)
        self.assertEqual(b, M.fingerprint(T, plan, sets, **full))
        self.assertNotEqual(b, M.fingerprint(T, plan, sets, **dict(full, quant=list(M.QUANT[:-1]))))
        self.assertNotEqual(b, M.fingerprint(T, plan, sets, **dict(full, cuts=[c - 0.01 for _, c in M.LOG_CUTS])))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pred.npz")
            self.assertIsNone(M.load_pred(path, a))
            M.save_pred(path, models(), a)
            self.assertIsNone(M.load_pred(path, "x" * 64))
            back = M.load_pred(path, a)
            mine = models()
            self.assertEqual(set(back["pred"]), set(mine["pred"]))
            for arm, by in mine["pred"].items():
                for q, v in by.items():
                    np.testing.assert_array_equal(back["pred"][arm][q], v)
            np.testing.assert_array_equal(back["post_wide"], mine["post_wide"])
            self.assertEqual(json.dumps(back["fit"], sort_keys=True), json.dumps(E134._plain(mine["fit"]), sort_keys=True))


class TestSameAsE140(unittest.TestCase):
    def test_compare_prediction_side_only(self):
        shape = {NEAR_SET: {"plus": {"scenes": 10, "trades": 4, "p_mean": 0.4, "e_mean": 3.0, "loss_mean": 30.0}}}
        e140 = {"model": {NEAR_SET: {"all": {"n": 10, "trades": 4, "prob": {"pred": 0.4, "real": 0.9}, "value": {"pred": 3.0, "real": -5.0},
                                               "loss_pred": 30.0, "loss_real": 99.0}}}}
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(M.same_as_e140(shape, d))
            path = os.path.join(d, "e140.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(e140, fh)
            out = M.same_as_e140(shape, d)
            self.assertTrue(out["same"])
            self.assertEqual(set(out["pairs"]), {"scenes", "trades", "p", "e", "loss"})
            self.assertEqual(out["pairs"]["p"], [0.4, 0.4])
            # 実際の側の数（real）は読まない。予測の側が違えば「違う」
            e140["model"][NEAR_SET]["all"]["prob"]["pred"] = 0.41
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(e140, fh)
            self.assertFalse(M.same_as_e140(shape, d)["same"])
            e140["model"][NEAR_SET]["all"]["prob"]["pred"] = 0.4
            e140["model"][NEAR_SET]["all"]["n"] = 11
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(e140, fh)
            self.assertFalse(M.same_as_e140(shape, d)["same"])


class TestRunAndReport(unittest.TestCase):
    def test_structure(self):
        res = result()
        d = res["decided"]
        self.assertEqual((d["judged"], d["loss"], d["rivals"], d["reads"]),
                         (M.JUDGED, -10.0, ["gain", "rough"], ["noup", "dist", "table", "days"]))
        self.assertEqual(d["shares"], [0.1, 0.25, 0.5])
        self.assertEqual(len(res["periods"]), 3)
        for key in ("scene", "trade", "calib", "warn", "events"):
            self.assertEqual(set(res[key]), {PASS_SET, NEAR_SET, ALL_SET}, key)
        for name in (PASS_SET, NEAR_SET):
            self.assertEqual(set(res["scene"][name]), {"plus", "minus", "open"})
            self.assertEqual(set(res["calib"][name]), {"plus", "minus"})
            b = res["scene"][name]
            self.assertEqual(b["open"]["n"], b["plus"]["n"] + b["minus"]["n"])
            self.assertEqual(b["open"]["events"], b["plus"]["events"] + b["minus"]["events"])
        self.assertEqual(set(res["scene"][ALL_SET]), {"plus"})
        self.assertEqual(set(res["others"]), {"big5", "big15"})
        blk = res["scene"][NEAR_SET]["plus"]
        self.assertEqual(set(blk["auc"]), {k for k, _ in M.SCORES})
        self.assertEqual(set(blk["diff"]), {"gain", "rough", "noup", "dist", "table", "days"})
        self.assertEqual(set(res["warn"][NEAR_SET]["0.25"]), set(M.WARN_SCORES))
        c = res["counts"]["sets"][NEAR_SET]
        self.assertEqual(c["plus"]["scenes"], blk["n"])
        self.assertEqual(c["plus"]["trades"], blk["trades"])
        e = res["events"][NEAR_SET]
        self.assertEqual(e["events_with_plus"], blk["event_trades"])
        self.assertEqual(e["events"], e["events_with_plus"] + e["events_without_plus"])
        self.assertEqual([r["period"] for r in blk["periods"]], res["periods"])
        self.assertEqual(sum(r["events"] for r in blk["periods"]), blk["events"])
        self.assertEqual(set(blk["period_ups"]), {"gain", "rough", "noup", "dist", "table", "days"})
        self.assertEqual(res["trade"][NEAR_SET]["n"], blk["trades"])
        self.assertEqual(res["trade"][NEAR_SET]["events"], blk["event_trades"])
        # 大負けの線を緩めるほど、大負けの場面は多い
        self.assertGreaterEqual(res["others"]["big5"]["scene"]["events"], blk["events"])
        self.assertGreaterEqual(blk["events"], res["others"]["big15"]["scene"]["events"])

    def test_verdict(self):
        res = result()
        v = res["verdict"]
        blk = res["scene"][M.JUDGED]["plus"]
        self.assertEqual(v["text"], M.judge(blk)["text"])
        self.assertTrue(v["text"] in {"簡単な目安より当たる", "簡単な目安に負ける", "簡単な目安より当たるとは言えない"}
                        or v["text"].startswith("判定できない"))
        self.assertEqual(set(v["reads"]), {"noup", "dist", "table", "days"})
        self.assertEqual(set(v["top"]), {"gain", "rough"})
        for r in M.READS:
            self.assertEqual(v["reads"][r], bool(blk["diff"][r]["z"] > M.Z))
        for r in M.RIVALS:
            self.assertEqual(v["top"][r], bool(blk["cap_diff"]["0.1"][r]["diff"] > 0 and blk["cap_diff"]["0.25"][r]["diff"] > 0))
        self.assertEqual(v["calib_bad"], res["calib"][M.JUDGED]["plus"]["bad"])
        self.assertEqual(set(v["within"]), {"gain", "cell"})
        for kind in ("gain", "cell"):
            self.assertEqual(v["within"][kind], bool(blk["within"][kind]["model"]["z"] > M.Z))

    def test_model_world_scores(self):
        # 型のとおりの作りものの世界では、型の点は「でたらめ」より上で、警告は大負けを多めに捕まえる
        blk = result()["scene"][NEAR_SET]["plus"]
        self.assertGreater(blk["auc"]["model"]["auc"], 0.55)
        self.assertGreater(blk["cap"]["0.25"]["model"]["capture"], 25.0)
        for name, a in blk["auc"].items():
            self.assertTrue(0.0 <= a["auc"] <= 1.0, name)

    def test_shape_has_no_outcomes(self):
        T, plan, sets = world()
        shape = M.model_shape(T, plan, sets, models())
        self.assertEqual(set(shape), {PASS_SET, NEAR_SET, ALL_SET})
        self.assertEqual(set(shape[NEAR_SET]), {"plus", "minus", "open"})
        self.assertEqual(set(shape[ALL_SET]), {"plus"})
        res = result()
        self.assertEqual(shape[NEAR_SET]["plus"]["scenes"], res["scene"][NEAR_SET]["plus"]["n"])
        # その後の結果を書き換えても、型の予測の姿は変わらない
        R = T.R.copy()
        R[:, 0] = -99.0
        T2 = E8.Trades(C=T.C, H=T.H, entry=T.entry, s=T.s, R=R, hit_day=T.hit_day, month=T.month, period=T.period)
        self.assertEqual(json.dumps(E134._plain(shape), sort_keys=True),
                         json.dumps(E134._plain(M.model_shape(T2, plan, sets, models())), sort_keys=True))
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report_shape(shape)
        text = buf.getvalue()
        self.assertIn("型の予測の姿", text)
        for word in ("大負けで終わった", "捕まえた", "順位の当たり具合", "実際"):
            self.assertNotIn(word, text)

    def test_report_has_no_codes(self):
        res = result()
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report(res)
        text = buf.getvalue()
        for word in ("■ 1. 大負けで終わった取引の数", "■ 2. 判定", "■ 3. 警告の出た取引の数え上げ", "■ 4. 確率の当たり具合", "■ 5. 参考の対象・場面",
                     "■ 6. 取引の単位の読み", "■ 7. 大負けの線を変えたとき", "■ 8. 期間ごとに決めた数", "【判定】", "判定: 「",
                     "含み益の帯 × 日の帯をそろえた、型の順位の当たり具合", "期間ごとの順位の当たり具合", "型が相手を上回った期間",
                     "大負けの場面のある月", "その高さ以上の日が1日でもあった取引"):
            self.assertIn(word, text)
        dump = json.dumps(E134._plain(res), ensure_ascii=False)
        for blob in (text, dump):
            self.assertIsNone(re.search(r"S\d{4}", blob))
            self.assertNotIn("Code", blob)
            self.assertNotIn("nan%", blob)

    def test_brief(self):
        b = M.brief(result())
        for k in ("text", "ok", "n", "events", "event_trades", "rate", "auc_model", "auc_gain", "auc_rough", "d_gain", "se_gain", "z_gain",
                  "d_rough", "z_rough", "d_noup", "d_dist", "d_table", "d_days", "cap_gain", "capture_model", "calib_bad"):
            self.assertIn(k, b)


class TestMainPath(unittest.TestCase):
    """本番の入口（main）を、作りものの世界と粗い格子に差し替えて通す: --check-only → --check-model → 本番（書いた予測を読む）。"""

    def test_check_only_check_model_then_run(self):
        T, plan, sets = world()
        info = {"paths": {"rows": len(T) + 3, "ok": len(T)}, "same_as_live_track": len(T),
                "no_scale": int((~np.isfinite(T.s)).sum()), "first": "2023-01-02", "last": "2024-12-31"}
        calls = []
        real_predict = M.predict

        def small_predict(T, plan, sets, workers=1, pairs=M.N_PAIRS, note=E._quiet):
            calls.append(pairs)
            return real_predict(T, plan, sets, workers=1, pairs=pairs, pairs_all=100, note=note, **KW)

        def call(*args):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = M.main(list(args))
            return code, buf.getvalue()

        with tempfile.TemporaryDirectory() as d, mock.patch.object(M, "load_real", lambda data_dir: (T, plan, sets, info)), \
                mock.patch.object(M, "predict", small_predict):
            out = os.path.join(d, "e141.json")
            base = ("--data-dir", d, "--pairs", "200", "--boot", "40", "--out", out)
            # 件数だけ: 型は回さない。何も書かない
            code, text = call(*base, "--check-only")
            self.assertEqual(code, 0)
            self.assertIn("確かめだけ。型は回していない", text)
            self.assertEqual((calls, os.listdir(d)), ([], []))
            # 型の予測の姿まで: 予測を書く。集計（その後の結果）は書かない
            code, text = call(*base, "--check-model")
            self.assertEqual(code, 0)
            self.assertEqual(calls, [200])
            self.assertIn("型の予測の姿", text)
            self.assertIn("型の予測の姿まで。その後の結果は出していない", text)
            for word in ("■ 1.", "■ 2.", "判定: 「", "捕まえた割合", "大負けで終わった"):
                self.assertNotIn(word, text)
            self.assertEqual(sorted(os.listdir(d)), ["e141_model.json", "e141_pred.npz"])
            with open(os.path.join(d, "e141_model.json"), encoding="utf-8") as fh:
                model = json.load(fh)
            self.assertEqual(set(model), {"shape", "fit", "counts", "mark", "same_as_e140"})
            self.assertIsNone(model["same_as_e140"])          # 実験140 の集計が無い置き場
            self.assertEqual(len(model["mark"]), 64)
            # 本番: 書いておいた予測を読む（型は回し直さない）。集計を書く
            code, text = call(*base)
            self.assertEqual(code, 0)
            self.assertEqual(calls, [200])
            self.assertIn("書いておいた型の予測を読んだ", text)
            for word in ("■ 1. 大負けで終わった取引の数", "■ 2. 判定", "■ 8. 期間ごとに決めた数", "判定: 「"):
                self.assertIn(word, text)
            with open(out, encoding="utf-8") as fh:
                res = json.load(fh)
            for key in ("decided", "verdict", "scene", "trade", "calib", "warn", "others", "shape", "same_as_e140", "population"):
                self.assertIn(key, res)
            self.assertEqual(res["decided"]["boot"], 40)
            self.assertEqual(res["shape"], model["shape"])
            self.assertIn(f"判定: 「{res['verdict']['text']}」", text)
            # 同じ予測から、じかに回した集計と同じ判定・同じ数
            direct = M.run(T, plan, sets, M.load_pred(os.path.join(d, "e141_pred.npz"), model["mark"]), reps=40)
            self.assertEqual(res["verdict"]["text"], direct["verdict"]["text"])
            blk, ref = res["scene"][NEAR_SET]["plus"], direct["scene"][NEAR_SET]["plus"]
            self.assertEqual((blk["n"], blk["events"]), (ref["n"], ref["events"]))
            for r in M.RIVALS:
                self.assertAlmostEqual(blk["diff"][r]["diff"], ref["diff"][r]["diff"], places=12)
                self.assertAlmostEqual(blk["diff"][r]["se"], ref["diff"][r]["se"], places=12)
            # 決めごと（乱数の対の数）を変えると、書いておいた予測は読まない（回し直す）
            code, text = call("--data-dir", d, "--pairs", "150", "--boot", "40", "--out", out)
            self.assertEqual(code, 0)
            self.assertEqual(calls, [200, 150])
            self.assertIn("型の予測を出して書いた", text)


class TestRulerAndSelfcheck(unittest.TestCase):
    def test_ruler_small(self):
        kw = dict(pairs=200, reps=30, seed=7, which=(0,), world_kw=dict(n=2500, **WORLD_KW),
                  model_kw=dict(nus=(4.0,), lam=LAM, eta=ETA, min_set=60))
        out = M.ruler(2, 1, **kw)
        self.assertEqual(list(out["worlds"]), ["0"])
        self.assertEqual((out["n"], out["trades"]), (2, 2500))
        w = out["worlds"]["0"]
        self.assertEqual(set(w["parts"]), {"gain", "rough", "noup", "dist", "table", "days", "twin"})
        self.assertEqual(set(w["caps"]), set(w["parts"]))
        self.assertEqual(sum(w["texts"].values()), 2)
        for p in w["parts"].values():
            self.assertGreater(p["se"], 0.0)
            self.assertTrue(np.isfinite(p["truth"]))
        self.assertGreater(w["shape"]["events"], 0)
        self.assertIsInstance(out["pass_se"], bool)
        self.assertIsInstance(out["pass_false"], bool)
        again = M.ruler(2, 1, **kw)
        self.assertEqual(json.dumps(E134._plain(out), sort_keys=True), json.dumps(E134._plain(again), sort_keys=True))
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report_ruler(out)
        self.assertIn("物差しの確かめ", buf.getvalue())
        self.assertIn("同じ良さの点どうし", buf.getvalue())

    def test_selfcheck(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = M.main(["--selfcheck"])
        text = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("全部そろった", text)
        self.assertFalse(any(x.strip().startswith("×") for x in text.splitlines()))


if __name__ == "__main__":
    unittest.main()
