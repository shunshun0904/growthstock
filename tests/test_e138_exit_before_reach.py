#!/usr/bin/env python3
"""
実験138（research/exp/e138_exit_before_reach.py。買った後、+10% の指値に届く前に含み益が +5〜8% になった場面で、待つか・
翌朝売るかを、買ってからの日足のベイズ更新で見分けられるか）の部品。データには触らない（手で作った値動きと、型の分かっている
作りものの取引で確かめる）。

- 決めたこと: 取引の約束（実験131・135 と同じ）・場面の帯・判定の対象・型の種類（事前分布の決め方を含む）・判定の線・乱数の対の数
- ŝ: 選定日までの 60本の日足の四分位の幅 ÷ 2。選定日より後の値は使わない。足が足りない取引は欠測。下限
- 場面: まだ指値に届いておらず、終値の含み益が帯の中（下の端を含み、上の端を含まない）。k日目の値は k日目までの値だけで決まる
- 期間: 過去 = 期間の最初の日より前に 20日目が済んだ取引。過去が足りない期間は入れない
- 高値の伸びの倍率 κ: 型のとおりに作った高値から、決めた倍率を取り戻す（2つの測り方とも）
- 先の値動き: 事後分布が1点・正規・κ = 1 なら、連続に見張った拡散の式と同じ届く確率。値段が上にも下にも偏らないなら、
  待つ損益 = 今の含み益。残りの日が無ければ今の含み益。同じ場面は何度呼んでも同じ数。事後分布が2点なら、1点ずつの数の重みつきの平均。
  t 分布でも、別に引いた乱数で数えた届く確率・待つ損益・下がる分と合う。下落期待値 = 下がる分 − 上がる分
- 「まだ指値に届いていない」確率: 型のとおりに引いた（その日の荒さ・終値・高値）で数えた割合と合う。正規は式どおりで、向きに
  依らない。日ごとの確率の積。格子の並びは実験136 と同じ。前日の終値が指値より上にある日は数えない。幅が2通りの世界で、
  場面になった取引の「幅が広い」の事後確率の平均は、この確率を掛けたときだけ、実際に広かった割合と合う
- 幅の事前分布: 向きを置いたまま幅の3つだけを決める EM は、向きを全部の取引の数に置けば実験137 の EM と同じ所に落ち着く。
  幅の広い取引だけに当てれば、広いぶんを取り戻す。向きの2つは渡した数のまま
- 前向き: 場面の予測は、手で組み立てた事前分布・事後分布から出した数と同じ（事前分布の決め方ごとに）。型ごとに、求めた場面だけを
  数える。後の日の値・後の期間の取引を変えても、それより前の場面の予測は変わらない。「向きは固定」の事前分布は向きが1点。
  過去の同じ対象の取引が足りない期間は、過去の取引の全部から決めた数を使う
- 判定: マスの数が手の計算と合う。判定1 は全部のマス（届く確率・待つ損益・下がる分）と Brier がそろったときだけ。下がる分を
  どの場面も同じと言えば全体の平均は合い、半分に言えば外れる。判定2 は差 ÷ SE で決まる。判定3 は、
  先を知っている合図なら「使える」、全部売れば「でたらめより良い」を必ず外す、売らなければ「判定できない」、件数が足りなければ
  「判定できない」、平均が正でもでたらめと同じなら「早く売ること自体の効き目」。でたらめは場面の単位と取引の単位の両方
- 参考の数: 型を使わない表・順位の読み・見分けの読み（高い組 − 低い組）・頻度の表の規則が、手の計算と合う。頻度の表は
  過去の取引だけで決まる
- 作りものの世界: 決めたとおりの高値・寄り・対象。対象の取引は幅が広い。上がった後は下がりやすい世界では、待つ損益が下がる
- 一通り: 型のとおりの世界で、届く確率と待つ損益が線に収まり、幅の事前分布が対象の広さを取り戻す。下がる分の予測が高い組ほど
  実際の下がる分も大きい。線を変えたときの外れの数は、判定の線では判定1 と同じ。取引ごとの向きの違いが
  大きい世界では、日足の更新が効く。対象の取引だけ向きが違う世界では、主の型は待つ損益を外し、同じ対象から決めた型は外さない。
  報告と集計に銘柄コードが出ない

  python3 -m unittest tests.test_e138_exit_before_reach
"""
import io
import json
import math
import os
import re
import sys
import unittest
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import e131_exit_rl as E131  # noqa: E402
import e134_cluster_candidates as E134  # noqa: E402
import e135_cluster_exit as E135  # noqa: E402
import e136_bayes_after_reach as E  # noqa: E402
import e137_shape_after_reach as E7  # noqa: E402
import e138_exit_before_reach as M  # noqa: E402

#: テスト用の粗い格子（速さのため。本番の格子は E.LAM・E.ETA）
LAM = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.05), 6)
ETA = np.round(np.arange(-1.6, 2.0 + 1e-9, 0.15), 6)
INF = float("inf")
PRE, HOLD = E131.PRE, E131.HOLD
W = PRE + 1 + HOLD


def paths_from(C, H=None, O=None):
    """終値の表 C（(行, W)）から Paths を作る。寄りは前日の終値、高値・安値は寄りと終値の外側 0.1%。"""
    C = np.asarray(C, dtype=float)
    n = len(C)
    O = np.column_stack([C[:, 0], C[:, :-1]]) if O is None else np.asarray(O, dtype=float)
    H = np.maximum(O, C) * 1.001 if H is None else np.asarray(H, dtype=float)
    L = np.minimum(O, C) * 0.999
    dates = pd.to_datetime(np.full(n, np.datetime64("2022-01-04")))
    keys = pd.DataFrame({"Code": [f"{10000 + i}" for i in range(n)], "Date": dates, "_row": np.arange(n)})
    return E131.Paths(keys, O, H, L, C, np.full((n, W), 1000.0), np.ones((n, HOLD + 1)), np.full(n, 1000.0),
                      np.full(n, 2.0), dates + pd.Timedelta(days=30))


def closes(gains, base=100.0):
    """買値を base として、1〜20日目の終値の含み益（%）から終値の表（(1, W)）を作る。足りない日は最後の値のまま。"""
    g = list(gains) + [gains[-1]] * (HOLD - len(gains))
    return np.array([[base] * (PRE + 1) + [base * (1.0 + v / 100.0) for v in g]])


def trades_of(C, H=None, s=0.02, period="2024H1", month=None):
    P = paths_from(C, H)
    n = len(P)
    return M.trades_from_paths(P, np.full(n, s), np.arange(n) if month is None else np.asarray(month),
                               np.full(n, period, dtype=object))


def small_world(seed=1, n=2500, near=0.3, **kw):
    """小さい作りものの世界（選定日は 2年ぶん。前向きの期間は 3つ。対象の取引は 3割）。"""
    return M.synth_world(n, seed, min_past=300, start="2023-01-02", end="2024-12-31", near=near, **kw)


#: 小さい世界で「過去の同じ対象の取引」から幅の事前分布を決めるのに要る件数
MIN_SET = 60


class SettingsTest(unittest.TestCase):
    def test_decided_values(self):
        self.assertEqual((M.HOLD, M.LIMIT, M.PRE), (E131.HOLD, E131.LIMIT, E131.PRE))
        self.assertEqual((M.HOLD, M.LIMIT), (E135.HOLD, E135.TARGET))
        self.assertAlmostEqual(M.LOG_LIMIT, np.log(1.10))
        self.assertEqual(M.ZONE, (5.0, 8.0))
        self.assertEqual(M.NEIGHBORS, ((3.0, 5.0), (8.0, 10.0)))
        self.assertEqual(M.JUDGED, "惜しい帯以上")
        self.assertEqual(M.SETS, ("通った行", "惜しい帯以上", "候補の全部"))
        self.assertEqual(M.MAIN, ("t", "upd", "mix"))
        self.assertEqual(M.NOUP, ("t", "noup", "mix"))
        self.assertEqual(M.ARMS, (("t", "upd", "mix"), ("t", "fix", "mix"), ("t", "noup", "mix"), ("normal", "upd", "mix"),
                                  ("t", "upd", "all"), ("t", "upd", "set")))
        self.assertEqual(M.ARMS_ALL, (("t", "upd", "all"), ("t", "noup", "all")))
        self.assertEqual(M.QUANT, ("p", "e", "loss", "dn", "se"))
        self.assertEqual((M.MIN_PAST, M.MIN_PAST_SET), (E134.MIN_TRAIN_ROWS, 200))
        self.assertEqual(M.arm_key(M.MAIN), "t:upd:mix")
        self.assertEqual(len({M.arm_name(a) for a in M.ARMS + M.ARMS_ALL}), len(set(M.ARMS + M.ARMS_ALL)))
        self.assertEqual((M.Z, M.Z_GROUP, M.TOL, M.GROUPS), (2.0, 3.0, 0.02, 3))
        self.assertEqual((M.MIN_SOLD, M.N_PERM, M.PERM_P), (30, 10_000, 0.025))
        self.assertEqual((M.N_PAIRS, M.SIM_SEED), (20_000, 138))
        self.assertEqual(M.BANDS, ((1, 5), (6, 10), (11, 15), (16, 19)))
        self.assertEqual(M.LOSS, E134.LOSS)
        self.assertEqual(M.LINES, (2.5, 3.0, 3.5, 4.0))
        self.assertIn(M.Z_GROUP, M.LINES)
        self.assertEqual((M.RULER_N, M.RULER_NEAR), (9000, 0.22))
        self.assertEqual(M.POWER_NOISE, (8.0, 4.0, 3.0, 2.0, 1.0))

    def test_same_grid_and_scale_as_e136(self):
        self.assertIs(M.LAM, E.LAM)
        self.assertIs(M.ETA, E.ETA)
        self.assertEqual(M.NUS, E.NUS)
        self.assertEqual((M.SCALE_BARS, M.SCALE_MIN, M.SCALE_FLOOR), (E.SCALE_BARS, E.SCALE_MIN, E.SCALE_FLOOR))


class ScaleTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.dates = pd.bdate_range("2021-01-04", periods=120)
        r = rng.normal(0, 0.02, size=120)
        self.close = 100.0 * np.exp(np.cumsum(r))
        self.bars = pd.DataFrame({"Code": "1111", "Date": self.dates, "AdjC": self.close})
        self.keys = pd.DataFrame({"Code": ["1111"], "Date": [self.dates[80]]})

    def test_matches_hand_value(self):
        s, floored = M.scale_at(self.keys, self.bars)
        lr = np.diff(np.log(self.close[20:81]))
        self.assertEqual(len(lr), 60)
        q75, q25 = np.percentile(lr, [75, 25])
        self.assertAlmostEqual(s[0], (q75 - q25) / 2.0, places=12)
        self.assertFalse(floored[0])

    def test_later_bars_are_not_used(self):
        b = self.bars.copy()
        b.loc[b["Date"] > self.dates[80], "AdjC"] *= 3.0
        self.assertEqual(M.scale_at(self.keys, b)[0][0], M.scale_at(self.keys, self.bars)[0][0])

    def test_thin_or_missing_is_nan(self):
        early = pd.DataFrame({"Code": ["1111", "1111", "2222"], "Date": [self.dates[30], pd.Timestamp("2020-01-06"), self.dates[80]]})
        s, _ = M.scale_at(early, self.bars)
        self.assertTrue(np.isnan(s).all())                      # 足が 30本しか無い・選定日の日足が無い・銘柄が無い
        ok, _ = M.scale_at(pd.DataFrame({"Code": ["1111"], "Date": [self.dates[40]]}), self.bars)
        self.assertTrue(np.isfinite(ok[0]))                     # ちょうど 40本

    def test_missing_closes_are_skipped(self):
        b = self.bars.copy()
        b.loc[b["Date"] == self.dates[50], "AdjC"] = np.nan
        s, _ = M.scale_at(self.keys, b)
        lr = np.diff(np.log(b["AdjC"].to_numpy()[20:81]))
        lr = lr[np.isfinite(lr)]
        self.assertEqual(len(lr), 58)
        q75, q25 = np.percentile(lr, [75, 25])
        self.assertAlmostEqual(s[0], (q75 - q25) / 2.0, places=12)

    def test_floor(self):
        b = self.bars.copy()
        b["AdjC"] = 100.0 + np.arange(120) * 1e-4
        s, floored = M.scale_at(self.keys, b)
        self.assertEqual(s[0], M.SCALE_FLOOR)
        self.assertTrue(floored[0])


class SceneTest(unittest.TestCase):
    def test_zone_and_not_hit(self):
        g = [3.0, 6.0, 7.9, 8.0, 4.0, 5.0, 7.0, 6.0]
        C = closes(g)
        P = paths_from(C)
        H = P.H.copy()
        H[0, PRE + 7] = 111.0                                   # 7日目の高値が指値に届く
        T = trades_of(C, H)
        self.assertEqual(int(T.hit_day[0]), 7)
        sc = M.scene_table(T)
        self.assertEqual(sc.shape, (1, HOLD - 1))
        self.assertEqual(list(np.flatnonzero(sc[0]) + 1), [2, 3, 6])     # 8.0% は帯の外・5.0% は帯の中・7日目からは売れている
        self.assertEqual(list(np.flatnonzero(M.scene_table(T, (3.0, 5.0))[0]) + 1), [1, 5])
        self.assertEqual(list(np.flatnonzero(M.scene_table(T, (8.0, 10.0))[0]) + 1), [4])

    def test_day_k_uses_only_values_up_to_k(self):
        rng = np.random.default_rng(3)
        C = 100.0 * np.exp(np.cumsum(rng.normal(0.004, 0.02, size=(200, W)), axis=1))
        C[:, :PRE + 1] = C[:, [PRE]]
        a = M.scene_table(trades_of(C))
        C2 = C.copy()
        C2[:, PRE + 11:] *= rng.uniform(0.8, 1.3, size=(200, HOLD - 10))
        b = M.scene_table(trades_of(C2))
        np.testing.assert_array_equal(a[:, :10], b[:, :10])
        self.assertTrue((a[:, 10:] != b[:, 10:]).any())

    def test_first_day(self):
        t = np.zeros((3, HOLD - 1), dtype=bool)
        t[0, [4, 9]] = True
        t[2, 0] = True
        np.testing.assert_array_equal(M.first_day(t), [5, 0, 1])

    def test_gain_and_x(self):
        T = trades_of(closes([3.0, 6.0]))
        np.testing.assert_allclose(T.gain[0, :2], [3.0, 6.0])
        np.testing.assert_allclose(T.x[0, :2], np.log([1.03, 1.06]))
        np.testing.assert_allclose(T.u[0, :2], np.diff(np.log([1.0, 1.03, 1.06])) / 0.02)
        self.assertEqual(T.u.shape, (1, HOLD))


class PlanTest(unittest.TestCase):
    def test_past_is_finished_before_the_period(self):
        date = np.array(["2023-03-01", "2023-06-20", "2023-08-01", "2024-02-01"], dtype="datetime64[ns]")
        end = np.array(["2023-03-30", "2023-07-19", "2023-08-30", "2024-03-01"], dtype="datetime64[ns]")
        plan, period = M.plan_from_dates(date, end, min_past=1)
        self.assertEqual([p["period"] for p in plan], ["2023H2", "2024H1"])
        np.testing.assert_array_equal(plan[0]["past"], [0])              # 2023-06-20 の取引は 7月に入ってから済むので過去でない
        np.testing.assert_array_equal(plan[0]["eval"], [2])
        np.testing.assert_array_equal(plan[1]["past"], [0, 1, 2])
        self.assertEqual(list(period), ["", "", "2023H2", "2024H1"])

    def test_min_past(self):
        date = np.array(["2023-03-01", "2023-08-01"], dtype="datetime64[ns]")
        end = np.array(["2023-03-30", "2023-08-30"], dtype="datetime64[ns]")
        plan, period = M.plan_from_dates(date, end, min_past=2)
        self.assertEqual(plan, [])
        self.assertEqual(list(period), ["", ""])


class ExcursionTest(unittest.TestCase):
    def world(self, kappa, nu):
        rng = np.random.default_rng(5)
        n = 40000
        w = np.ones((n, HOLD)) if np.isinf(nu) else rng.chisquare(nu, size=(n, HOLD)) / nu
        sd = 0.02 / np.sqrt(w)
        r = 0.0005 + sd * rng.standard_normal((n, HOLD))
        x = np.concatenate([np.zeros((n, 1)), np.cumsum(r, axis=1)], axis=1)
        y = rng.exponential(1.0, size=(n, HOLD)) * kappa * sd ** 2 / 2.0
        high = (x[:, :-1] + x[:, 1:] + np.sqrt((x[:, 1:] - x[:, :-1]) ** 2 + 4.0 * y)) / 2.0
        return np.exp(x), np.exp(high)

    def test_recovers_kappa(self):
        for kappa, nu in ((1.0, INF), (0.6, 4.0), (1.5, 4.0)):
            C, H = self.world(kappa, nu)
            k = M.excursion_ratio(C, H)
            self.assertAlmostEqual(k["kappa"], kappa, delta=0.03 * kappa)
            self.assertAlmostEqual(k["moment"], kappa, delta=0.12 * kappa)
            self.assertEqual(k["days"], 40000 * HOLD)

    def test_high_below_previous_close_counts_as_zero(self):
        C = np.array([[100.0, 90.0, 95.0]])
        H = np.array([[95.0, 96.0]])                            # 1日目の高値は前日の終値に届いていない
        k = M.excursion_ratio(C, H)
        y2 = np.log(96 / 90) * np.log(96 / 95)
        r2 = [np.log(0.9) ** 2, np.log(95 / 90) ** 2]
        self.assertAlmostEqual(k["raw"], np.median([0.0, y2 / r2[1]]) / 0.75, places=12)
        self.assertAlmostEqual(k["moment"], 2.0 * y2 / sum(r2), places=12)

    def test_clipped(self):
        C = np.array([[100.0, 101.0, 102.0]])
        H = np.array([[101.0, 102.0]])                          # 高値 = 終値: 伸びは 0
        k = M.excursion_ratio(C, H)
        self.assertEqual(k["raw"], 0.0)
        self.assertEqual(k["kappa"], M.KAPPA_RANGE[0])


class SimulateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = M.Draws(100_000, 7)
        cls.lam = np.array([-0.3, 0.0, 0.2])
        cls.eta = np.array([0.0, 0.5])
        cls.lam_g, cls.eta_g = E.grid_axes(cls.lam, cls.eta)
        cls.s = 0.02

    def one(self, gi):
        p = np.zeros(len(self.lam_g))
        p[gi] = 1.0
        return p

    def test_matches_continuous_barrier_formula(self):
        x0 = np.log(1.06)
        a = M.LOG_LIMIT - x0
        for gi, m in ((2, 1), (2, 5), (5, 10), (0, 19)):
            mu, sg = self.lam_g[gi] * self.s, np.exp(self.eta_g[gi]) * self.s
            want = ndtr((mu * m - a) / (sg * np.sqrt(m))) + np.exp(2 * mu * a / sg ** 2) * ndtr((-a - mu * m) / (sg * np.sqrt(m)))
            r = M.simulate_wait(self.one(gi), self.lam_g, self.eta_g, self.s, x0, np.ones(m), INF, 1.0, self.d)
            self.assertAlmostEqual(r["p"], want, delta=0.004)

    def test_martingale_keeps_the_gain(self):
        sg = np.exp(0.5) * self.s
        lam_g, eta_g = np.array([-0.5 * sg ** 2 / self.s]), np.array([0.5])
        for m in (1, 5, 19):
            r = M.simulate_wait(np.ones(1), lam_g, eta_g, self.s, np.log(1.06), np.ones(m), INF, 1.0, self.d)
            self.assertAlmostEqual(r["e"], 6.0, delta=max(4 * r["se"], 0.01))

    def test_no_days_left(self):
        r = M.simulate_wait(self.one(0), self.lam_g, self.eta_g, self.s, np.log(1.06), np.ones(0), 4.0, 0.8, self.d)
        self.assertAlmostEqual(r["e"], 6.0, places=9)
        self.assertEqual((r["p"], r["loss"], r["dn"], r["se"]), (0.0, 0.0, 0.0, 0.0))

    def test_same_scene_same_numbers(self):
        post = np.random.default_rng(1).random(len(self.lam_g))
        a = M.simulate_wait(post, self.lam_g, self.eta_g, self.s, np.log(1.06), np.ones(8), 4.0, 0.8, self.d)
        b = M.simulate_wait(post * 3.0, self.lam_g, self.eta_g, self.s, np.log(1.06), np.ones(8), 4.0, 0.8, self.d)
        self.assertEqual(a, b)                                  # 重みの和は 1 でなくてよい
        c = M.simulate_wait(post, self.lam_g, self.eta_g, self.s, np.log(1.06), np.ones(8), 4.0, 0.8, M.Draws(100_000, 7))
        self.assertEqual(a, c)

    def test_mixture_is_weighted_average(self):
        x0, tail = np.log(1.06), np.ones(8)
        r1 = M.simulate_wait(self.one(0), self.lam_g, self.eta_g, self.s, x0, tail, INF, 0.8, self.d)
        r2 = M.simulate_wait(self.one(5), self.lam_g, self.eta_g, self.s, x0, tail, INF, 0.8, self.d)
        mix = 0.3 * self.one(0) + 0.7 * self.one(5)
        r = M.simulate_wait(mix, self.lam_g, self.eta_g, self.s, x0, tail, INF, 0.8, self.d)
        self.assertAlmostEqual(r["p"], 0.3 * r1["p"] + 0.7 * r2["p"], delta=0.006)
        self.assertAlmostEqual(r["e"], 0.3 * r1["e"] + 0.7 * r2["e"], delta=0.08)
        self.assertAlmostEqual(r["loss"], 0.3 * r1["loss"] + 0.7 * r2["loss"], delta=0.006)
        self.assertAlmostEqual(r["dn"], 0.3 * r1["dn"] + 0.7 * r2["dn"], delta=0.08)

    def test_more_excursion_more_reach(self):
        x0, tail = np.log(1.06), np.ones(6)
        ps = [M.simulate_wait(self.one(3), self.lam_g, self.eta_g, self.s, x0, tail, 4.0, k, self.d)["p"] for k in (0.3, 0.8, 2.0)]
        self.assertLess(ps[0], ps[1])
        self.assertLess(ps[1], ps[2])

    def test_t_family_matches_independent_draws(self):
        nu, kappa, m, x0 = 4.0, 0.8, 7, np.log(1.065)
        shape = np.array([1.3, 1.2, 1.1, 1.0, 0.95, 0.9, 0.9])
        lam, wide = self.lam_g[4], np.exp(self.eta_g[4])
        rng = np.random.default_rng(99)
        n = 400_000
        w = rng.chisquare(nu, size=(n, m)) / nu
        sd = self.s * wide * shape[None, :] / np.sqrt(w)
        r = self.s * lam + sd * rng.standard_normal((n, m))
        x = x0 + np.concatenate([np.zeros((n, 1)), np.cumsum(r, axis=1)], axis=1)
        y = rng.exponential(1.0, size=(n, m)) * kappa * sd ** 2 / 2.0
        high = (x[:, :-1] + x[:, 1:] + np.sqrt((x[:, 1:] - x[:, :-1]) ** 2 + 4.0 * y)) / 2.0
        hit = (high >= M.LOG_LIMIT).any(axis=1)
        pay = np.where(hit, M.LIMIT, np.expm1(x[:, -1]) * 100.0)
        got = M.simulate_wait(self.one(4), self.lam_g, self.eta_g, self.s, x0, shape, nu, kappa, self.d)
        self.assertAlmostEqual(got["p"], hit.mean(), delta=0.005)
        self.assertAlmostEqual(got["e"], pay.mean(), delta=0.06)
        self.assertAlmostEqual(got["loss"], (~hit & (x[:, -1] < 0)).mean(), delta=0.004)
        g = np.expm1(x0) * 100.0
        self.assertAlmostEqual(got["dn"], np.maximum(g - pay, 0.0).mean(), delta=0.05)
        up = got["dn"] - (g - got["e"])                         # 下落期待値 = 下がる分 − 上がる分
        self.assertAlmostEqual(up, np.maximum(pay - g, 0.0).mean(), delta=0.05)
        self.assertGreater(up, 0.0)
        self.assertLessEqual(up, M.LIMIT - g + 1e-9)            # 上がる分は、指値までの残りより大きくならない

    def test_draws_are_shared_per_process(self):
        self.assertIs(M.draws_for(1000, 3), M.draws_for(1000, 3))
        self.assertIsNot(M.draws_for(1000, 3), M.draws_for(1000, 4))
        d = M.Draws(1000, 3)
        np.testing.assert_array_equal(d.rw(INF), np.ones((1000, HOLD - 1)))
        self.assertIs(d.rw(4.0), d.rw(4.0))


class NoHitTest(unittest.TestCase):
    """「まだ指値に届いていない」確率（事後分布に掛ける）。"""

    def test_one_day_matches_brute_force(self):
        # 型のとおりに（その日の荒さの倍率 w・終値・高値）を引き、終値が狙いの近くに来た日だけを見て、届かなかった割合を数える
        nu, kappa, s, lam, wide, d = 4.0, 0.8, 0.02, -0.2, np.exp(0.4), 1.2
        x0 = np.log(1.05)
        sig = s * wide * d
        rng = np.random.default_rng(11)
        n = 4_000_000
        w = rng.chisquare(nu, n) / nu
        r = s * lam + sig / np.sqrt(w) * rng.standard_normal(n)
        y = rng.exponential(1.0, n) * kappa * sig ** 2 / w / 2.0
        high = (2.0 * x0 + r + np.sqrt(r ** 2 + 4.0 * y)) / 2.0
        for target in (-0.03, 0.0, 0.025):
            m = np.abs(r - target) < 0.001
            self.assertGreater(m.sum(), 20_000)
            want = (high[m] < M.LOG_LIMIT).mean()
            got = np.exp(M.no_hit_log(np.array([target]), np.array([x0 + target]), s, np.array([d]), nu, kappa,
                                      np.array([lam]), np.array([0.4])))[0]
            self.assertAlmostEqual(got, want, delta=0.012)
            self.assertTrue(0.0 < got < 1.0)

    def test_normal_family_and_large_nu(self):
        s, x = 0.02, np.log(np.array([1.03, 1.06]))
        r = np.array([0.01, x[1] - x[0]])
        shape = np.array([1.1, 0.9])
        lam, eta = np.array([-0.5, 0.0, 0.5]), np.array([0.0, 0.5, 1.0])
        got = M.no_hit_log(r, x, s, shape, INF, 0.8, lam, eta).reshape(3, 3)
        sig = s * np.exp(eta)[None, :] * shape[:, None]
        c = 2.0 * (M.LOG_LIMIT - (x - r))[:, None] * (M.LOG_LIMIT - x)[:, None] / (0.8 * sig ** 2)
        want = np.log(1.0 - np.exp(-c)).sum(axis=0)
        np.testing.assert_allclose(got, np.tile(want, (3, 1)), rtol=1e-12)     # 正規は向き λ に依らない
        near = M.no_hit_log(r, x, s, shape, 1e7, 0.8, lam, eta).reshape(3, 3)
        np.testing.assert_allclose(near, got, atol=1e-4)                        # 自由度が大きければ正規と同じ
        t4 = M.no_hit_log(r, x, s, shape, 4.0, 0.8, lam, eta).reshape(3, 3)
        self.assertFalse(np.allclose(t4[0], t4[2]))                             # t 分布は向きにも依る
        self.assertTrue((np.diff(got, axis=1) < 0).all())                       # 幅が広いほど、届かずにいる確率は低い
        self.assertTrue((np.diff(t4, axis=1) < 0).all())
        self.assertTrue((got <= 0).all() and (t4 <= 0).all())

    def test_layout_and_days(self):
        s, shape = 0.02, np.ones(3)
        x = np.log(np.array([1.02, 1.05, 1.07]))
        r = np.diff(np.concatenate([[0.0], x]))
        lam_g, eta_g = E.grid_axes(LAM, ETA)
        got = M.no_hit_log(r, x, s, shape, 4.0, 0.8, LAM, ETA)
        self.assertEqual(got.shape, lam_g.shape)
        for gi in (0, 7, len(lam_g) - 1):                                       # 格子の並びは E.grid_axes と同じ（λ が外側）
            one = M.no_hit_log(r, x, s, shape, 4.0, 0.8, np.array([lam_g[gi]]), np.array([eta_g[gi]]))[0]
            self.assertAlmostEqual(got[gi], one, places=12)
        parts = sum(M.no_hit_log(r[j:j + 1], x[j:j + 1], s, shape[j:j + 1], 4.0, 0.8, LAM, ETA) for j in range(3))
        np.testing.assert_allclose(got, parts, rtol=1e-12)                      # 日ごとの確率の積
        np.testing.assert_array_equal(M.no_hit_log(r[:0], x[:0], s, shape[:0], 4.0, 0.8, LAM, ETA), np.zeros(len(lam_g)))

    def test_day_that_starts_above_the_limit_is_skipped(self):
        # 1日目の寄り（買値）が前日の終値より 12% 安い: 前日の終値は指値より上にあり、型の式が当てはまらないので数えない
        s, shape = 0.02, np.ones(2)
        x = np.array([np.log(1.01), np.log(1.04)])
        r = np.array([np.log(1.01) - np.log(1.12), x[1] - x[0]])
        both = M.no_hit_log(r, x, s, shape, 4.0, 0.8, LAM, ETA)
        second = M.no_hit_log(r[1:], x[1:], s, shape[1:], 4.0, 0.8, LAM, ETA)
        np.testing.assert_array_equal(both, second)
        self.assertTrue(np.isfinite(both).all())

    def test_posterior_is_calibrated_only_with_the_factor(self):
        # 幅が2通り（半々）の世界。5日目に場面になった取引（まだ届いていない・含み益 +5〜8%）で、「幅が広い」の事後確率の平均は、
        # 実際に幅が広かった割合と合うはず。「まだ届いていない」確率を掛けないと、広いほうに寄る
        nu, kappa, s, k = 4.0, 0.8, 0.02, 5
        eta = np.array([0.0, 0.7])
        rng = np.random.default_rng(21)
        n = 400_000
        wide = rng.random(n) < 0.5
        sig = s * np.exp(eta[wide.astype(int)])[:, None] / np.sqrt(rng.chisquare(nu, (n, k)) / nu)
        r = sig * rng.standard_normal((n, k))
        x = np.cumsum(r, axis=1)
        prev = x - r
        y = rng.exponential(1.0, (n, k)) * kappa * sig ** 2 / 2.0
        high = (prev + x + np.sqrt(r ** 2 + 4.0 * y)) / 2.0
        gain = np.expm1(x[:, -1]) * 100.0
        scene = (high < M.LOG_LIMIT).all(axis=1) & (gain >= M.ZONE[0]) & (gain < M.ZONE[1])
        idx = np.flatnonzero(scene)[:4000]
        self.assertEqual(len(idx), 4000)
        lam = np.array([0.0])
        post, plain = np.empty(len(idx)), np.empty(len(idx))
        for a, i in enumerate(idx):
            z = r[i][:, None] / (s * np.exp(eta))[None, :]
            ll = (-(nu + 1.0) / 2.0 * np.log1p(z ** 2 / nu)).sum(axis=0) - k * eta          # t 分布の尤度（η に依る部分だけ）
            full = ll + M.no_hit_log(r[i], x[i], s, np.ones(k), nu, kappa, lam, eta)
            post[a] = 1.0 / (1.0 + np.exp(full[0] - full[1]))
            plain[a] = 1.0 / (1.0 + np.exp(ll[0] - ll[1]))
        real = wide[idx].mean()
        self.assertAlmostEqual(post.mean(), real, delta=0.02)
        self.assertGreater(plain.mean(), real + 0.03)
        self.assertLess(post.mean(), plain.mean())


class WidthPriorTest(unittest.TestCase):
    """向きの事前分布を置いたまま、幅の3つの数だけを決める EM。"""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(8)
        n = 3000
        cls.x = rng.normal(0, 0.5, n)
        cls.wide = rng.random(n) < 0.3                            # 幅の広い取引（η に 0.3 を足す）
        eta_i = 0.5 - 0.3 * cls.x + 0.4 * rng.standard_normal(n) + 0.3 * cls.wide
        lam_i = -0.05 + 0.1 * rng.standard_normal(n)
        u = lam_i[:, None] + np.exp(eta_i)[:, None] * rng.standard_normal((n, HOLD))
        cls.ll = E7.loglik_shaped(u, INF, np.ones(HOLD), LAM, ETA, counts=(HOLD,))[HOLD]
        cls.full, cls.marg, _ = E7.fit_prior_x(cls.ll, cls.x, True, None, LAM, ETA)

    def test_same_fixed_point_as_e137_when_direction_is_given(self):
        th, marg, it = M.fit_width_prior(self.ll, self.x, self.full[0], self.full[1], LAM, ETA)
        np.testing.assert_allclose(th, self.full, atol=2e-3)
        self.assertAlmostEqual(marg, self.marg, places=4)
        self.assertGreater(it, 1)

    def test_direction_is_kept_and_width_follows_the_rows(self):
        m = self.wide
        th, _, _ = M.fit_width_prior(self.ll[m], self.x[m], self.full[0], self.full[1], LAM, ETA, init=self.full)
        self.assertEqual((th[0], th[1]), (self.full[0], self.full[1]))
        self.assertAlmostEqual(th[2], 0.8, delta=0.05)            # 0.5 + 0.3
        self.assertAlmostEqual(th[3], -0.3, delta=0.08)
        self.assertAlmostEqual(th[4], 0.4, delta=0.05)
        rest, _, _ = M.fit_width_prior(self.ll[~m], self.x[~m], self.full[0], self.full[1], LAM, ETA, init=self.full)
        self.assertAlmostEqual(rest[2], 0.5, delta=0.04)
        self.assertGreater(th[2], self.full[2])                   # 全部の取引で決めた幅は、2つの組のあいだ
        self.assertLess(rest[2], self.full[2])

    def test_marginal_likelihood_is_not_below_the_start(self):
        m = self.wide
        th, marg, _ = M.fit_width_prior(self.ll[m], self.x[m], self.full[0], self.full[1], LAM, ETA, init=self.full)
        w = E7.prior_rows(self.full, self.x[m], False, LAM, ETA)
        ll = self.ll[m].astype(np.float64)
        top = ll.max(axis=1)
        start = float((np.log((np.exp(ll - top[:, None]) * w).sum(axis=1)) + top).mean())
        self.assertGreater(marg, start)


class PriorTest(unittest.TestCase):
    """事前分布の5つの数: 幅は EM、向きは周辺尤度を直接最大にする（実験137 の EM は σλ を大きく決める）。"""

    @staticmethod
    def world(sd_lam, n=3000, seed=21):
        rng = np.random.default_rng(seed)
        x = rng.normal(0, 0.5, n)
        eta_i = 0.5 - 0.3 * x + 0.4 * rng.standard_normal(n)
        lam_i = -0.05 + sd_lam * rng.standard_normal(n)
        u = lam_i[:, None] + np.exp(eta_i)[:, None] * rng.standard_normal((n, HOLD))
        return E7.loglik_shaped(u, INF, np.ones(HOLD), LAM, ETA, counts=(HOLD,))[HOLD], x

    @staticmethod
    def marginal(ll, x, theta):
        """周辺尤度（1取引あたりの対数）を、行ごとの事前の重みから直に出す。"""
        w = E7.prior_rows(np.asarray(theta, dtype=float), x, False, LAM, ETA)
        a = ll.astype(np.float64)
        top = a.max(axis=1)
        return float((np.log((np.exp(a - top[:, None]) * w).sum(axis=1)) + top).mean())

    @classmethod
    def setUpClass(cls):
        cls.ll, cls.x = cls.world(0.25)
        cls.th, cls.marg, cls.rounds = M.fit_prior(cls.ll, cls.x, LAM, ETA)
        cls.ll0, cls.x0 = cls.world(0.0, seed=22)
        cls.th0, cls.marg0, _ = M.fit_prior(cls.ll0, cls.x0, LAM, ETA)

    def test_direction_parts_give_the_marginal_likelihood(self):
        theta = np.array([-0.1, 0.2, 0.4, -0.2, 0.5])
        B, flat, top = M.direction_parts(self.ll, self.x, theta, LAM, ETA)
        self.assertEqual(B.shape, (len(self.x), len(LAM)))
        core = B @ E.cell_weights(LAM, theta[0], theta[1])
        got = float((np.log((1.0 - E.PRIOR_EPS) * core + E.PRIOR_EPS * flat) + top).mean())
        self.assertAlmostEqual(got, self.marginal(self.ll, self.x, theta), places=5)

    def test_fit_direction_is_at_the_top(self):
        B, flat, top = M.direction_parts(self.ll, self.x, self.th, LAM, ETA)
        mu, sd, m = M.fit_direction(B, flat, LAM, 0.3)                       # 始める場所が遠くても同じ山に着く
        self.assertAlmostEqual(mu, self.th[0], delta=2e-3)
        self.assertAlmostEqual(sd, self.th[1], delta=2e-3)

        def value(a, b):
            return float(np.log((1.0 - E.PRIOR_EPS) * (B @ E.cell_weights(LAM, a, b)) + E.PRIOR_EPS * flat).mean())

        self.assertAlmostEqual(m, value(mu, sd), places=12)
        for dm, dsd in ((0.01, 0.0), (-0.01, 0.0), (0.0, 0.01), (0.0, -0.01), (0.02, 0.02)):
            self.assertGreaterEqual(m, value(mu + dm, sd + dsd))

    def test_recovers_the_five_numbers(self):
        np.testing.assert_allclose(self.th, [-0.05, 0.25, 0.5, -0.3, 0.4], atol=0.04)
        self.assertAlmostEqual(self.marg, self.marginal(self.ll, self.x, self.th), places=5)   # 重みは単精度で掛けている
        self.assertLessEqual(self.rounds, M.PRIOR_ROUNDS)
        again, marg, _ = M.fit_prior(self.ll, self.x, LAM, ETA, init=self.th)   # 着いた所から始めても動かない
        np.testing.assert_allclose(again, self.th, atol=5e-4)
        self.assertAlmostEqual(marg, self.marg, places=5)

    def test_not_below_the_em_of_e137(self):
        for ll, x, th, marg in ((self.ll, self.x, self.th, self.marg), (self.ll0, self.x0, self.th0, self.marg0)):
            em, em_marg, _ = E7.fit_prior_x(ll, x, True, None, LAM, ETA)
            self.assertGreaterEqual(marg, em_marg - 1e-9)
            np.testing.assert_allclose(th[2:], em[2:], atol=0.01)            # 幅の3つは EM と同じ所
            self.assertAlmostEqual(th[0], em[0], delta=0.01)

    def test_no_direction_spread_is_read_as_none(self):
        em, em_marg, _ = E7.fit_prior_x(self.ll0, self.x0, True, None, LAM, ETA)
        self.assertLess(self.th0[1], 0.04)                                   # 本当の σλ は 0
        self.assertGreater(em[1], self.th0[1] + 0.03)                        # EM は格子に丸めた分だけ大きく決める
        self.assertGreater(self.marg0, em_marg)
        for sd in (0.08, 0.12):                                              # 周辺尤度は、大きな σλ のほうが低い
            th = self.th0.copy()
            th[1] = sd
            self.assertGreater(self.marg0, self.marginal(self.ll0, self.x0, th))


class ForwardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T, cls.plan, cls.sets = small_world(seed=11, sd_lam=0.2)
        cls.scene = M.scene_table(cls.T)
        fwd = (cls.T.period != "")[:, None]
        near = cls.sets[E135.SET_NEAR][:, None]
        cls.need = {a: cls.scene & near for a in M.ARMS}
        cls.need[M.ARMS_ALL[0]] = cls.scene & fwd                       # 「過去の取引の全部から」の型は、候補の全部の場面で
        cls.need[M.ARMS_ALL[1]] = cls.scene & fwd
        cls.kw = dict(nus=(4.0, INF), lam=LAM, eta=ETA, workers=1, pairs=1500, seed=5, min_set=MIN_SET)
        cls.res = M.run_models(cls.T, cls.plan, cls.need, **cls.kw)

    def test_predictions_only_where_needed(self):
        self.assertEqual(sorted(self.res["pred"]), sorted(M.arm_key(a) for a in self.need))
        for arm, need in self.need.items():
            for q in M.QUANT:
                got = np.isfinite(self.res["pred"][M.arm_key(arm)][q])
                np.testing.assert_array_equal(got, need)
        self.assertEqual(sorted(self.res["fit"]), [p["period"] for p in self.plan])
        self.assertEqual(sum(f["scenes"] for f in self.res["fit"].values()), int(self.need[M.ARMS_ALL[0]].sum()))

    def test_priors_come_from_the_right_trades(self):
        T, sp = self.T, self.plan[-1]
        f = self.res["fit"][sp["period"]]
        past, own = sp["past"], sp["past_set"]
        self.assertTrue(f["use_set"])
        self.assertEqual((f["n_past"], f["n_past_set"]), (len(past), len(own)))
        x0 = float(np.log(T.s[past]).mean())
        shape = np.array(f["shape"])
        np.testing.assert_allclose(shape, E7.forward_shape(T.u[past])["smooth"])       # 形は過去の取引の全部から
        self.assertAlmostEqual(f["kappa"], M.excursion_ratio(T.C[past], T.H[past])["kappa"], places=12)
        th_all = np.array(f["theta_all"])
        ll = E7.loglik_shaped(T.u[past], f["nu"], shape, LAM, ETA, counts=(HOLD,))[HOLD]
        want_all, _, _ = M.fit_prior(ll, np.log(T.s[past]) - x0, LAM, ETA)                 # 5つとも周辺尤度の最大化で
        np.testing.assert_allclose(th_all, want_all, atol=2e-3)
        np.testing.assert_allclose(f["thetas"]["t:all"], th_all)
        ll_own = E7.loglik_shaped(T.u[own], f["nu"], shape, LAM, ETA, counts=(HOLD,))[HOLD]
        x_own = np.log(T.s[own]) - x0                                                   # x の基準は過去の取引の全部の平均
        mix, _, _ = M.fit_width_prior(ll_own, x_own, th_all[0], th_all[1], LAM, ETA, init=th_all)
        np.testing.assert_allclose(f["thetas"]["t:mix"], mix, atol=1e-9)
        self.assertEqual(f["thetas"]["t:mix"][:2], list(th_all[:2]))                    # 向きの2つは過去の取引の全部の数のまま
        self.assertGreater(f["thetas"]["t:mix"][2], th_all[2] + 0.1)                    # 対象の取引は幅が広い
        both, _, _ = M.fit_prior(ll_own, x_own, LAM, ETA, init=th_all)
        np.testing.assert_allclose(f["thetas"]["t:set"], both, atol=1e-9)

    def test_scene_prediction_matches_hand_built_posterior(self):
        T, sp = self.T, self.plan[-1]
        f = self.res["fit"][sp["period"]]
        x0 = float(np.log(T.s[sp["past"]]).mean())
        shape = np.array(f["shape"])
        lam_g, eta_g = E.grid_axes(LAM, ETA)
        d = M.draws_for(1500, 5)
        rows = np.flatnonzero(self.need[M.MAIN][sp["eval"]].any(axis=1))[:3]
        self.assertEqual(len(rows), 3)
        for r in sp["eval"][rows]:
            k = int(np.flatnonzero(self.need[M.MAIN][r])[0]) + 1
            x_now = np.array([np.log(T.s[r]) - x0])
            ll = E7.loglik_shaped(T.u[[r]], f["nu"], shape, LAM, ETA, counts=(k,))[k][0].astype(np.float64)
            ll = ll + M.no_hit_log(T.u[r, :k] * T.s[r], T.x[r, :k], float(T.s[r]), shape, f["nu"], f["kappa"], LAM, ETA)
            like = np.exp(ll - ll.max())                        # 日足の尤度 × 「まだ指値に届いていない」確率
            w = {pr: E7.prior_rows(np.array(f["thetas"][f"t:{pr}"]), x_now, False, LAM, ETA)[0] for pr in ("mix", "all", "set")}
            w_fix = E7.prior_rows(np.array(f["fixes"]["t:mix"]), x_now, True, LAM, ETA)[0]
            posts = {"t:upd:mix": like * w["mix"], "t:noup:mix": w["mix"], "t:fix:mix": like * w_fix,
                     "t:upd:all": like * w["all"], "t:noup:all": w["all"], "t:upd:set": like * w["set"]}
            for key, post in posts.items():
                want = M.simulate_wait(post, lam_g, eta_g, float(T.s[r]), float(T.x[r, k - 1]), shape[k:], f["nu"], f["kappa"], d)
                for q in M.QUANT:
                    self.assertAlmostEqual(self.res["pred"][key][q][r, k - 1], want[q], places=10)
            p = like * w["mix"] / (like * w["mix"]).sum()
            self.assertAlmostEqual(self.res["post_lam"][r, k - 1], float(p @ lam_g), places=10)
            self.assertAlmostEqual(self.res["post_wide"][r, k - 1], float(p @ np.exp(eta_g)), places=10)

    def test_fixed_direction_prior_is_one_point(self):
        for f in self.res["fit"].values():
            self.assertEqual(sorted(f["fixes"]), ["t:mix"])                # 「向きは固定」は主の事前分布の t 分布だけ
            self.assertEqual(f["fixes"]["t:mix"][1], 0.0)
            self.assertAlmostEqual(f["fixes"]["t:mix"][0], f["thetas"]["t:mix"][0], places=12)

    def test_too_few_set_trades_fall_back_to_all(self):
        b = M.run_models(self.T, self.plan, self.need, **{**self.kw, "min_set": 10 ** 6})
        for f in b["fit"].values():
            self.assertFalse(f["use_set"])
            self.assertEqual(f["thetas"]["t:mix"], f["theta_all"])
            self.assertEqual(f["thetas"]["t:set"], f["theta_all"])
        near = self.need[M.MAIN]
        np.testing.assert_array_equal(b["pred"]["t:upd:mix"]["e"][near], b["pred"]["t:upd:all"]["e"][near])
        np.testing.assert_array_equal(b["pred"]["t:upd:all"]["e"], self.res["pred"]["t:upd:all"]["e"])
        self.assertFalse(np.array_equal(b["pred"]["t:upd:mix"]["e"][near], self.res["pred"]["t:upd:mix"]["e"][near]))

    def test_plan_without_past_set_uses_all_past(self):
        plan = [{k: v for k, v in sp.items() if k != "past_set"} for sp in self.plan]
        need = {M.MAIN: self.need[M.MAIN], M.ARMS_ALL[0]: self.need[M.MAIN]}
        b = M.run_models(self.T, plan, need, **self.kw)
        for sp in plan:
            self.assertEqual(b["fit"][sp["period"]]["n_past_set"], len(sp["past"]))
        np.testing.assert_allclose(b["pred"]["t:upd:mix"]["e"][need[M.MAIN]], b["pred"]["t:upd:all"]["e"][need[M.MAIN]],
                                   atol=0.05)                               # 同じ取引から決めるので、ほぼ同じ数になる

    def test_later_days_do_not_change_earlier_scenes(self):
        T, sp = self.T, self.plan[-1]
        rng = np.random.default_rng(0)
        C, H = T.C.copy(), T.H.copy()
        ev = sp["eval"]
        C[np.ix_(ev, np.arange(11, HOLD + 1))] *= rng.uniform(0.9, 1.1, size=(len(ev), HOLD - 10))   # 11日目から後を変える
        H[np.ix_(ev, np.arange(10, HOLD))] = np.maximum(C[np.ix_(ev, np.arange(11, HOLD + 1))], H[np.ix_(ev, np.arange(10, HOLD))])
        T2 = M.Trades(C=C, H=H, entry=T.entry, s=T.s, R=T.R, hit_day=T.hit_day, month=T.month, period=T.period)
        need = {a: m.copy() for a, m in self.need.items()}
        for m in need.values():
            m[:, 10:] = False                                   # 10日目までの場面だけ
        a = M.run_models(T, self.plan, need, **self.kw)
        b = M.run_models(T2, self.plan, need, **self.kw)
        for arm in need:
            for q in M.QUANT:
                np.testing.assert_array_equal(a["pred"][M.arm_key(arm)][q], b["pred"][M.arm_key(arm)][q])
        for arm, m in need.items():                             # 場面を減らしても、残した場面の数は同じ
            got, full = a["pred"][M.arm_key(arm)]["e"], self.res["pred"][M.arm_key(arm)]["e"]
            np.testing.assert_array_equal(got[m], full[m])

    def test_later_periods_do_not_change_earlier_periods(self):
        T, last = self.T, self.plan[-1]
        rng = np.random.default_rng(1)
        C = T.C.copy()
        C[last["eval"], 1:] *= rng.uniform(0.8, 1.2, size=(len(last["eval"]), HOLD))
        H = np.maximum(T.H, C[:, 1:])
        T2 = M.Trades(C=C, H=H, entry=T.entry, s=T.s, R=T.R, hit_day=T.hit_day, month=T.month, period=T.period)
        b = M.run_models(T2, self.plan, self.need, **self.kw)
        early = np.zeros(len(T), dtype=bool)
        for sp in self.plan[:-1]:
            early[sp["eval"]] = True
        for arm in self.need:
            np.testing.assert_array_equal(self.res["pred"][M.arm_key(arm)]["e"][early], b["pred"][M.arm_key(arm)]["e"][early])
        for sp in self.plan[:-1]:
            self.assertEqual(self.res["fit"][sp["period"]]["thetas"], b["fit"][sp["period"]]["thetas"])

    def test_trades_without_scale_are_left_out(self):
        s = self.T.s.copy()
        gone = self.plan[-1]["eval"][:40]
        s[gone] = np.nan
        T2 = M.Trades(C=self.T.C, H=self.T.H, entry=self.T.entry, s=s, R=self.T.R, hit_day=self.T.hit_day,
                      month=self.T.month, period=self.T.period)
        b = M.run_models(T2, self.plan, self.need, **self.kw)
        self.assertFalse(np.isfinite(b["pred"]["t:upd:all"]["e"][gone]).any())
        keep = np.setdiff1d(self.plan[-1]["eval"], gone)
        for key in ("t:upd:all", "t:upd:mix"):
            np.testing.assert_array_equal(b["pred"][key]["e"][keep], self.res["pred"][key]["e"][keep])

    def test_parallel_gives_same_numbers(self):
        b = M.run_models(self.T, self.plan, self.need, **{**self.kw, "workers": 2})
        for arm in self.need:
            np.testing.assert_array_equal(self.res["pred"][M.arm_key(arm)]["e"], b["pred"][M.arm_key(arm)]["e"])


class CellsTest(unittest.TestCase):
    def test_gap_cell(self):
        pred = np.array([0.6, 0.6, 0.4, 0.4])
        real = np.array([1.0, 0.0, 1.0, 0.0])
        month = np.array([1, 1, 2, 2])
        c = M.gap_cell("x", pred, real, month, z=3.0, tol=0.02)
        self.assertAlmostEqual(c["gap"], 0.0)
        self.assertAlmostEqual(c["se"], np.sqrt(0.2 ** 2 + 0.2 ** 2) / 4)
        self.assertAlmostEqual(c["line"], 3.0 * c["se"])
        self.assertTrue(c["ok"])
        self.assertEqual((c["n"], c["pred"], c["real"]), (4, 0.5, 0.5))
        one = M.gap_cell("x", pred, real, np.ones(4), z=3.0, tol=0.02)
        self.assertFalse(one["ok"])                             # 月が1つだけなら、まとめた誤差を出せないので通さない

    def test_tolerance_floor(self):
        pred = np.full(6, 0.515)
        real = np.full(6, 0.5)
        c = M.gap_cell("x", pred, real, np.array([1, 1, 2, 2, 3, 3]), z=3.0, tol=0.02)
        self.assertEqual(c["se"], 0.0)
        self.assertEqual(c["line"], 0.02)
        self.assertTrue(c["ok"])
        self.assertFalse(M.gap_cell("x", pred + 0.01, real, np.array([1, 1, 2, 2, 3, 3]), z=3.0, tol=0.02)["ok"])

    def test_fit_cells_split_by_score(self):
        by = np.arange(9.0)
        pred = np.arange(9.0)
        real = np.arange(9.0) + np.repeat([0.0, 1.0, 2.0], 3)
        cells = M.fit_cells(pred, real, by, np.arange(9) % 3)
        self.assertEqual([c["name"] for c in cells], ["全体", "組1", "組2", "組3"])
        self.assertEqual([c["n"] for c in cells], [9, 3, 3, 3])
        np.testing.assert_allclose([c["gap"] for c in cells], [-1.0, 0.0, -1.0, -2.0])

    def test_judge_fit(self):
        rng = np.random.default_rng(2)
        n = 6000
        month = rng.integers(0, 40, n)
        p = rng.uniform(0.2, 0.9, n)
        y = (rng.random(n) < p).astype(float)
        gain = rng.uniform(5, 8, n)
        e = gain + rng.normal(0, 0.3, n)
        sd = rng.uniform(2.0, 10.0, n)                                  # 場面ごとの、待った損益の散らばり
        wait = e + sd * rng.standard_normal(n)
        # 下がる分の本当の期待値: 待った損益 ~ 正規(e, sd²) のとき E[max(gain − 待った損益, 0)]
        t = (gain - e) / sd
        pdf = np.exp(-0.5 * t * t) / np.sqrt(2.0 * np.pi)
        cdf = 0.5 * (1.0 + np.vectorize(math.erf)(t / np.sqrt(2.0)))
        dn = sd * (pdf + t * cdf)
        base = np.full(n, y.mean())
        ok = M.judge_fit(p, y, e, wait, gain, base, month, dn)
        self.assertTrue(ok["ok"], ok)
        self.assertEqual(ok["bad"], 0)
        self.assertEqual((len(ok["prob"]), len(ok["value"]), len(ok["down"])), (4, 4, 4))
        self.assertLess(ok["down"][1]["real"], ok["down"][3]["real"])   # 下がる分の予測が高い組ほど、実際にも大きい
        np.testing.assert_allclose(ok["down"][0]["real"], np.maximum(gain - wait, 0.0).mean())
        self.assertLess(ok["dbrier"], 0)
        off = M.judge_fit(np.clip(p + 0.08, 0, 1), y, e, wait, gain, base, month, dn)    # 届く確率を 8pt 大きく言う
        self.assertFalse(off["ok"])
        self.assertTrue(all(c["ok"] for c in off["value"] + off["down"]))
        low = M.judge_fit(p, y, e - 1.5, wait, gain, base, month, dn)                    # 待つ損益を 1.5pt 小さく言う
        self.assertFalse(low["ok"])
        self.assertTrue(all(c["ok"] for c in low["prob"] + low["down"]))
        flat = M.judge_fit(np.where(p > 0.55, 0.05, 0.95), y, e, wait, gain, base, month, dn)   # 逆を言う: Brier が基準より悪い
        self.assertFalse(flat["ok_brier"])
        same = M.judge_fit(p, y, e, wait, gain, base, month, np.full(n, dn.mean()))     # 下がる分を、どの場面も同じと言う
        self.assertTrue(same["down"][0]["ok"])                          # 全体の平均は合う
        self.assertTrue(all(c["ok"] for c in same["prob"] + same["value"]))
        half = M.judge_fit(p, y, e, wait, gain, base, month, dn * 0.5)                   # 下がる分を半分に言う
        self.assertFalse(half["ok"])
        self.assertFalse(half["down"][0]["ok"])
        self.assertEqual(half["bad"], sum(not c["ok"] for c in half["down"]))

    def test_spread_reading(self):
        rng = np.random.default_rng(6)
        n = 3000
        month = rng.integers(0, 30, n)
        by = rng.random(n)
        real = 2.0 * by + rng.normal(0, 1.0, n)
        r = M.spread_reading(real, by, month)
        self.assertAlmostEqual(r["diff"], r["high"] - r["low"], places=10)
        self.assertAlmostEqual(r["diff"], 2.0 * (5.0 / 6.0 - 1.0 / 6.0), delta=0.2)     # 組の真ん中の差 × 傾き
        self.assertGreater(r["z"], 5)
        back = M.spread_reading(real, -by, month)
        self.assertAlmostEqual(back["diff"], -r["diff"], delta=0.05)
        none = M.spread_reading(rng.normal(0, 1.0, n), by, month)
        self.assertLess(abs(none["z"]), 3.5)
        self.assertTrue(np.isnan(M.spread_reading(real[:2], by[:2], month[:2])["diff"]))
        self.assertTrue(np.isnan(M.spread_reading(real, np.zeros(n), month)["diff"]))   # 予測が全部同じなら、組に分けられない

    def test_judge_update(self):
        rng = np.random.default_rng(4)
        n = 4000
        month = rng.integers(0, 40, n)
        p = rng.uniform(0.2, 0.9, n)
        y = (rng.random(n) < p).astype(float)
        good = M.judge_update(p, np.full(n, 0.55), y, month)
        self.assertTrue(good["better"])
        self.assertEqual(M.update_text(good), "効く")
        bad = M.judge_update(np.full(n, 0.55), p, y, month)
        self.assertTrue(bad["worse"])
        self.assertEqual(M.update_text(bad), "悪くなる")
        same = M.judge_update(p, p, y, month)
        self.assertEqual(M.update_text(same), "どちらとも言えない")


class UseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T, cls.plan, cls.sets = small_world(seed=21, n=6000)
        cls.scene = M.scene_table(cls.T)
        cls.rows = cls.sets[E135.SET_ALL]
        cls.idx = np.flatnonzero(cls.rows & cls.scene.any(axis=1))
        cls.k1 = M.first_day(cls.scene[cls.idx])
        cls.d1 = cls.T.R[cls.idx, cls.k1] - cls.T.R[cls.idx, 0]

    def sell_at_first(self, pick):
        sell = np.zeros(self.scene.shape, dtype=bool)
        sell[self.idx[pick], self.k1[pick] - 1] = True
        return sell

    def test_oracle_signal_is_usable(self):
        u = M.judge_use(self.T, self.rows, self.scene, self.sell_at_first(self.d1 > 0), n_perm=300, seed=1)
        self.assertEqual(u["sold"], int((self.d1 > 0).sum()))
        self.assertAlmostEqual(u["mean"], self.d1[self.d1 > 0].mean(), places=10)
        self.assertTrue(u["enough"] and u["beyond"] and u["random"] and u["ok"])
        self.assertEqual(u["text"], "使える")
        self.assertAlmostEqual(u["p_scene"], 1.0 / 301.0)
        self.assertAlmostEqual(u["p_trade"], 1.0 / 301.0)
        self.assertEqual(u["flagged"], int((self.d1 > 0).sum()))
        self.assertAlmostEqual(u["all_mean"], self.d1.mean(), places=10)
        self.assertAlmostEqual(u["null_trade"], self.d1.mean(), delta=0.5)      # でたらめに選んだ取引を最初の場面で売った平均

    def test_selling_everything_is_not_better_than_random(self):
        u = M.judge_use(self.T, self.rows, self.scene, self.scene, n_perm=300, seed=1)
        self.assertEqual(u["sold"], len(self.idx))
        self.assertAlmostEqual(u["mean"], self.d1.mean(), places=10)
        self.assertFalse(u["random"])
        self.assertFalse(u["ok"])
        self.assertEqual((u["p_scene"], u["p_trade"]), (1.0, 1.0))             # でたらめに選んでも同じ売り方になる
        self.assertEqual(u["flagged"], int(self.scene[self.idx].sum()))
        self.assertAlmostEqual(u["null_scene"], u["mean"], places=10)

    def test_no_sell_cannot_be_judged(self):
        u = M.judge_use(self.T, self.rows, self.scene, np.zeros(self.scene.shape, dtype=bool), n_perm=50)
        self.assertEqual(u["sold"], 0)
        self.assertEqual(u["text"], "判定できない（型は「売る」を出さなかった）")
        self.assertFalse(u["ok"])
        none = M.judge_use(self.T, np.zeros(len(self.T), dtype=bool), self.scene, self.scene, n_perm=50)
        self.assertEqual(none["trades"], 0)
        self.assertFalse(none["ok"])

    def test_too_few_sold(self):
        best = np.argsort(-self.d1)[:M.MIN_SOLD - 1]
        u = M.judge_use(self.T, self.rows, self.scene, self.sell_at_first(best), n_perm=200, seed=1)
        self.assertEqual(u["sold"], M.MIN_SOLD - 1)
        self.assertFalse(u["enough"])
        self.assertEqual(u["text"], f"判定できない（売った取引が {M.MIN_SOLD}件に満たない）")

    def test_sell_outside_scene_is_ignored_and_first_sell_day_is_used(self):
        many = np.flatnonzero(self.scene[self.idx].sum(axis=1) >= 2)[:50]
        sell = np.zeros(self.scene.shape, dtype=bool)
        want = []
        for j in many:
            days = np.flatnonzero(self.scene[self.idx[j]]) + 1
            sell[self.idx[j], days[1] - 1] = True                       # 2つ目の場面で「売る」
            sell[self.idx[j], :days[0] - 1] = True                      # 場面でない日の「売る」は効かない
            want.append(self.T.R[self.idx[j], days[1]] - self.T.R[self.idx[j], 0])
        u = M.judge_use(self.T, self.rows, self.scene, sell, n_perm=50, seed=1)
        self.assertEqual(u["sold"], 50)
        self.assertAlmostEqual(u["mean"], float(np.mean(want)), places=10)

    def test_shift_without_selection_reads_as_early_selling(self):
        T = self.T
        R = T.R.copy()
        R[:, 0] -= 3.0                                                  # 待つ損益を一律に 3pt 下げる（売るほうがいつも良い）
        T2 = M.Trades(C=T.C, H=T.H, entry=T.entry, s=T.s, R=R, hit_day=T.hit_day, month=T.month, period=T.period)
        pick = np.random.default_rng(0).random(len(self.idx)) < 0.5
        u = M.judge_use(T2, self.rows, self.scene, self.sell_at_first(pick), n_perm=300, seed=1)
        self.assertTrue(u["beyond"])
        self.assertFalse(u["random"])
        self.assertEqual(u["text"], "早く売ること自体の効き目で、型の見分けではない")

    def test_random_scene_flags_are_not_better_than_random(self):
        rng = np.random.default_rng(12)
        ps = []
        for _ in range(6):
            sell = self.scene & (rng.random(self.scene.shape) < 0.5)
            u = M.judge_use(self.T, self.rows, self.scene, sell, n_perm=200, seed=2)
            ps.append((u["p_scene"], u["p_trade"]))
            self.assertFalse(u["ok"])
        self.assertGreater(np.mean([p[0] for p in ps]), 0.15)                   # 場面の単位の p は偏らない

    def test_scene_null_sells_at_first_chosen_scene(self):
        # 取引が2つ・場面が3つ。「売る」は取引 0 の2つ目の場面だけ → でたらめは3つの場面から1つを選ぶ
        C = np.vstack([closes([6.0, 7.0, 2.0]), closes([6.5, 1.0, 1.0])])
        T = trades_of(C, month=[1, 2])
        scene = M.scene_table(T)
        self.assertEqual(int(scene.sum()), 3)
        sell = np.zeros(scene.shape, dtype=bool)
        sell[0, 1] = True
        u = M.judge_use(T, np.ones(2, dtype=bool), scene, sell, n_perm=3000, seed=0)
        d = {(0, 1): T.R[0, 1] - T.R[0, 0], (0, 2): T.R[0, 2] - T.R[0, 0], (1, 1): T.R[1, 1] - T.R[1, 0]}
        self.assertAlmostEqual(u["mean"], d[(0, 2)], places=10)
        self.assertAlmostEqual(u["null_scene"], np.mean(list(d.values())), delta=0.15)
        self.assertAlmostEqual(u["null_trade"], (d[(0, 1)] + d[(1, 1)]) / 2.0, delta=0.15)   # 取引の単位は最初の場面で売る
        self.assertEqual((u["flagged"], u["sold"], u["trades"], u["scenes"]), (1, 1, 2, 3))

    def test_same_seed_same_p(self):
        pick = self.d1 + np.random.default_rng(3).normal(0, 3 * self.d1.std(), len(self.d1)) > 0
        a = M.judge_use(self.T, self.rows, self.scene, self.sell_at_first(pick), n_perm=200, seed=4)
        b = M.judge_use(self.T, self.rows, self.scene, self.sell_at_first(pick), n_perm=200, seed=4)
        self.assertEqual(a, b)

    def test_rank_reading(self):
        score = np.zeros(self.scene.shape)
        score[self.idx, self.k1 - 1] = self.d1                          # 売ったほうが良い取引ほど、下落期待値が高い
        r = M.rank_reading(self.T, self.rows, self.scene, score)
        self.assertEqual([c["tier"] for c in r["cells"]], [1, 2, 3])
        self.assertEqual(sum(c["n"] for c in r["cells"]), len(self.idx))
        self.assertLess(r["cells"][0]["mean"], r["cells"][1]["mean"])
        self.assertLess(r["cells"][1]["mean"], r["cells"][2]["mean"])
        self.assertAlmostEqual(r["diff"], r["cells"][2]["mean"] - r["cells"][0]["mean"], places=10)   # 高い組 − 低い組
        self.assertGreater(r["z"], 5)
        back = M.rank_reading(self.T, self.rows, self.scene, -score)
        self.assertAlmostEqual(back["diff"], -r["diff"], places=10)

    def test_zone_table(self):
        t = M.zone_table(self.T, self.rows, self.scene)
        self.assertEqual(t["trades"], len(self.idx))
        self.assertEqual(t["scenes"], int(self.scene[self.idx].sum()))
        self.assertAlmostEqual(t["d"], self.d1.mean(), places=10)
        self.assertAlmostEqual(t["sell"] - t["wait"], t["d"], places=10)
        self.assertAlmostEqual(t["hit"], (self.T.hit_day[self.idx] <= HOLD).mean() * 100.0, places=10)
        self.assertAlmostEqual(t["overnight"], 0.0, places=9)           # この世界は寄り = 前日の終値
        self.assertEqual(sum(b["n"] for b in t["bands"]), len(self.idx))
        self.assertEqual(sum(p["n"] for p in t["periods"]), len(self.idx))
        self.assertEqual(M.zone_table(self.T, np.zeros(len(self.T), dtype=bool), self.scene), {"trades": 0, "scenes": 0})

    def test_band_of(self):
        np.testing.assert_array_equal(M.band_of(np.array([1, 5, 6, 10, 11, 15, 16, 19])), [0, 0, 1, 1, 2, 2, 3, 3])

    def test_freq_rule_uses_past_only(self):
        T = self.T
        R = T.R.copy()
        late = np.zeros(len(T), dtype=bool)
        late[self.plan[-1]["eval"]] = True
        R[late, 0] -= 30.0                                              # 最後の期間の取引だけ、待つ損益を大きく下げる
        T2 = M.Trades(C=T.C, H=T.H, entry=T.entry, s=T.s, R=R, hit_day=T.hit_day, month=T.month, period=T.period)
        a, ta = M.freq_rule(T, self.plan, self.scene)
        b, tb = M.freq_rule(T2, self.plan, self.scene)
        np.testing.assert_array_equal(a, b)                             # 最後の期間の成績は、どの期間の規則にも入らない
        self.assertEqual(ta, tb)
        R3 = T.R.copy()
        R3[:, 0] -= 30.0                                                # 全部の取引で、売ったほうが大きく良い
        T3 = M.Trades(C=T.C, H=T.H, entry=T.entry, s=T.s, R=R3, hit_day=T.hit_day, month=T.month, period=T.period)
        c, tc = M.freq_rule(T3, self.plan, self.scene)
        last = self.plan[-1]
        big = [x for x in tc[last["period"]] if x["n"] >= M.FREQ_MIN_N]
        self.assertTrue(big and all(x["picked"] for x in big))
        self.assertFalse(any(x["picked"] for x in tc[last["period"]] if x["n"] < M.FREQ_MIN_N))
        self.assertTrue(c[last["eval"]].any())
        self.assertFalse((c & ~self.scene).any())

    def test_base_rate(self):
        base = M.base_rate(self.T, self.plan, self.scene)
        sp = self.plan[2]
        i, _ = np.nonzero(self.scene[sp["past"]])
        want = (self.T.hit_day[sp["past"]][i] <= HOLD).mean()
        np.testing.assert_allclose(base[sp["eval"]], want)
        self.assertTrue(np.isnan(base[self.T.period == ""]).all())
        own = M.base_rate(self.T, self.plan, self.scene, "past_set")            # 過去の同じ対象の取引の場面から
        i, _ = np.nonzero(self.scene[sp["past_set"]])
        np.testing.assert_allclose(own[sp["eval"]], (self.T.hit_day[sp["past_set"]][i] <= HOLD).mean())
        self.assertNotAlmostEqual(float(own[sp["eval"]][0]), float(base[sp["eval"]][0]), places=6)
        empty = [{**q, "past_set": q["past"][:0]} for q in self.plan]           # 同じ対象に場面が無ければ、過去の取引の全部から
        np.testing.assert_allclose(M.base_rate(self.T, empty, self.scene, "past_set")[sp["eval"]], want)


class WorldTest(unittest.TestCase):
    def test_shapes_sets_and_prices(self):
        T, plan, sets = small_world(seed=3)
        n = len(T)
        self.assertEqual((T.C.shape, T.H.shape, T.R.shape), ((n, HOLD + 1), (n, HOLD), (n, HOLD)))
        self.assertTrue((T.H >= T.C[:, 1:] * (1 - 1e-12)).all())
        self.assertTrue((T.H >= T.C[:, :-1] * (1 - 1e-12)).all())      # 寄り = 前日の終値なので、高値は前日の終値より上
        np.testing.assert_allclose(T.entry, T.C[:, 0])
        fwd = T.period != ""
        np.testing.assert_array_equal(sets[E135.SET_ALL], fwd)
        self.assertTrue((sets[E135.SET_NEAR] <= sets[E135.SET_ALL]).all())
        self.assertTrue((sets[E135.SET_PASS] <= sets[E135.SET_NEAR]).all())
        self.assertAlmostEqual(sets[E135.SET_NEAR][fwd].mean(), 0.3, delta=0.04)
        self.assertEqual(len(plan), 3)
        for sp in plan:
            self.assertGreaterEqual(len(sp["past"]), 300)
            self.assertTrue((T.period[sp["eval"]] == sp["period"]).all())
            self.assertTrue(np.isin(sp["past_set"], sp["past"]).all())          # 過去の同じ対象の取引は、過去の取引の一部
            self.assertAlmostEqual(len(sp["past_set"]) / len(sp["past"]), 0.3, delta=0.06)
        later = plan[-1]
        mine = sets[E135.SET_NEAR][plan[0]["eval"]]
        self.assertTrue(np.isin(plan[0]["eval"][mine], later["past_set"]).mean() > 0.9)   # 前の期間の対象は、後の期間の「同じ対象」
        k = M.excursion_ratio(T.C, T.H)
        self.assertAlmostEqual(k["kappa"], M.WORLD_KAPPA, delta=0.04)

    def test_outcome_table_is_e135(self):
        T, _, _ = small_world(seed=3)
        hit = (T.H >= T.entry[:, None] * 1.10 * (1 - 1e-9))
        want = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, HOLD + 1)
        np.testing.assert_array_equal(T.hit_day, want)
        cur = np.where(hit.any(axis=1), 10.0, (T.C[:, HOLD] / T.entry - 1.0) * 100.0)
        np.testing.assert_allclose(T.R[:, 0], cur)
        k = 7
        sell = np.minimum((T.C[:, k] / T.entry - 1.0) * 100.0, 10.0)   # 寄り = 前日の終値
        np.testing.assert_allclose(T.R[:, k], np.where(T.hit_day <= k, cur, sell))

    def test_set_trades_are_wider(self):
        T, plan, sets = small_world(seed=3, n=6000)
        a = np.abs(T.u[sets[E135.SET_NEAR]])
        b = np.abs(T.u[sets[E135.SET_ALL] & ~sets[E135.SET_NEAR]])
        self.assertAlmostEqual(np.log(np.median(a) / np.median(b)), M.WORLD_NEAR_ETA, delta=0.06)
        flat, _, s2 = small_world(seed=3, n=6000, near_eta=0.0)
        a = np.abs(flat.u[s2[E135.SET_NEAR]])
        b = np.abs(flat.u[s2[E135.SET_ALL] & ~s2[E135.SET_NEAR]])
        self.assertAlmostEqual(np.log(np.median(a) / np.median(b)), 0.0, delta=0.06)
        up, _, s3 = small_world(seed=3, n=6000, near_lam=0.3)
        self.assertAlmostEqual(up.u[s3[E135.SET_NEAR]].mean() - up.u[s3[E135.SET_ALL] & ~s3[E135.SET_NEAR]].mean(), 0.3,
                               delta=0.08)

    def test_gap_moves_the_open(self):
        T0, _, _ = small_world(seed=3)
        T1, _, _ = small_world(seed=3, gap=0.4)
        np.testing.assert_allclose(T0.C, T1.C)
        self.assertFalse(np.allclose(T0.entry, T1.entry))
        np.testing.assert_allclose(np.log(T1.entry / T1.C[:, 0]), 0.4 * np.log(T1.C[:, 1] / T1.C[:, 0]))

    def test_revert_lowers_waiting(self):
        a, _, _ = small_world(seed=3, n=6000)
        b, _, _ = small_world(seed=3, n=6000, revert=0.3)
        def wait_minus_sell(T):
            sc = M.scene_table(T)
            idx = np.flatnonzero(sc.any(axis=1))
            k1 = M.first_day(sc[idx])
            return float((T.R[idx, 0] - T.R[idx, k1]).mean())
        self.assertLess(wait_minus_sell(b), wait_minus_sell(a) - 0.5)


class EndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kw = dict(nus=(4.0, INF), lam=LAM, eta=ETA, workers=1, pairs=2000, n_perm=200, min_set=MIN_SET)
        T, plan, sets = small_world(seed=31, n=6000)
        cls.plain = M.run(T, plan, sets, **cls.kw)
        T, plan, sets = small_world(seed=32, n=6000, sd_lam=0.30, mu_lam=-0.10)
        cls.wide = M.run(T, plan, sets, **cls.kw)

    def test_true_world_is_within_lines(self):
        a = self.plain["model"][E135.SET_ALL]["t:upd:all"]
        self.assertTrue(a["fit"]["ok"], a["fit"])
        j = self.plain["model"][M.JUDGED]["t:upd:mix"]
        self.assertTrue(j["fit"]["ok"], j["fit"])
        f = self.plain["fit"][self.plain["periods"][-1]]
        self.assertEqual(f["nu"], 4.0)
        self.assertAlmostEqual(f["theta_all"][3], E7.WORLD_BETA, delta=0.12)
        self.assertAlmostEqual(f["kappa"], M.WORLD_KAPPA, delta=0.05)
        self.assertAlmostEqual(f["thetas"]["t:mix"][2], M.WORLD["mu_eta"] + M.WORLD_NEAR_ETA, delta=0.08)   # 対象の幅を取り戻す
        self.assertEqual(sorted(self.plain["model"]), sorted(M.SETS))
        self.assertEqual(sorted(self.plain["model"][M.JUDGED]), sorted(M.arm_key(x) for x in M.ARMS))
        self.assertEqual(sorted(self.plain["model"][E135.SET_ALL]), sorted(M.arm_key(x) for x in M.ARMS_ALL))
        self.assertEqual(sorted(self.plain["model"][E135.SET_PASS]), sorted(M.arm_key(x) for x in (M.MAIN, M.NOUP)))

    def test_down_cells_and_spread(self):
        a = self.plain["model"][E135.SET_ALL]["t:upd:all"]
        cells = a["fit"]["down"]
        self.assertEqual([c["name"] for c in cells], ["全体", "組1", "組2", "組3"])
        self.assertEqual(cells[0], {**a["parts"]["dn"], "name": "全体"})                 # 全体のマスは、内訳の「下がる分」と同じ
        self.assertLess(cells[1]["pred"], cells[3]["pred"])
        self.assertLess(cells[1]["real"], cells[3]["real"])             # 幅の広い場面ほど、実際の下がる分も大きい
        sp = a["spread"]
        self.assertEqual(sorted(sp), ["down", "net_by_down", "prob", "up_by_down"])
        self.assertAlmostEqual(sp["down"]["diff"], cells[3]["real"] - cells[1]["real"], places=9)
        self.assertGreater(sp["down"]["z"], 2.0)
        self.assertAlmostEqual(sp["net_by_down"]["diff"], sp["down"]["diff"] - sp["up_by_down"]["diff"], places=9)
        self.assertGreater(sp["prob"]["diff"], 0)

    def test_down_is_gain_minus_wait_and_sell_is_positive_down(self):
        a = self.plain["model"][M.JUDGED]["t:upd:mix"]
        v = a["fit"]["value"][0]
        self.assertAlmostEqual(a["down_real"] - a["down_mean"], v["gap"], places=9)      # 含み益は予測と実際で同じ
        parts = a["parts"]
        self.assertAlmostEqual(parts["dn"]["pred"] - parts["up"]["pred"], a["down_mean"], places=9)
        self.assertAlmostEqual(parts["dn"]["real"] - parts["up"]["real"], a["down_real"], places=9)
        self.assertTrue(0.0 <= a["sell_share"] <= 100.0)
        noup = self.plain["model"][M.JUDGED]["t:noup:mix"]
        self.assertGreater(noup["sell_share"], 99.0)                    # 向きの平均が下向きなら、事前分布のままでは全部「売る」
        self.assertEqual(noup["use"]["p_scene"], 1.0)

    def test_wide_direction_world_update_helps(self):
        a = self.wide["model"][E135.SET_ALL]["t:upd:all"]
        self.assertTrue(a["update"]["better"], a["update"])
        self.assertLess(a["update_value"]["diff"], 0)
        self.assertGreater(a["down_sd"], self.plain["model"][E135.SET_ALL]["t:upd:all"]["down_sd"])
        self.assertGreater(self.wide["fit"][self.wide["periods"][-1]]["theta_all"][1], 0.2)
        r = a["rank"]
        self.assertGreater(r["diff"], 0)                                # 下落期待値の高い組ほど、売ったほうが良い

    def test_update_is_judged_for_the_main_arm_only(self):
        arms = self.plain["model"][M.JUDGED]
        self.assertIsNone(arms["t:noup:mix"]["update"])
        self.assertIsNone(arms["t:upd:all"]["update"])
        self.assertIsNotNone(arms["t:upd:mix"]["update"])
        self.assertIsNotNone(self.plain["model"][E135.SET_ALL]["t:upd:all"]["update"])
        self.assertEqual(self.plain["verdict"]["update"], M.update_text(arms["t:upd:mix"]["update"]))
        self.assertEqual(self.plain["verdict"]["use"], arms["t:upd:mix"]["use"]["text"])
        self.assertEqual(self.plain["verdict"]["fit"], arms["t:upd:mix"]["fit"]["ok"])

    def test_judged_only_run_matches(self):
        T, plan, sets = small_world(seed=31, n=6000)
        res = M.run(T, plan, sets, all_sets=False, arms=(M.MAIN, M.NOUP), zones=(M.ZONE,), **self.kw)
        self.assertEqual(sorted(res["model"]), sorted([M.JUDGED, E135.SET_PASS]))
        self.assertEqual(sorted(res["model"][M.JUDGED]), sorted(M.arm_key(x) for x in (M.MAIN, M.NOUP)))
        self.assertEqual(res["model"][M.JUDGED]["t:upd:mix"]["fit"], self.plain["model"][M.JUDGED]["t:upd:mix"]["fit"])
        self.assertEqual(res["verdict"], self.plain["verdict"])
        self.assertEqual(res["neighbors"], {})
        with self.assertRaises(ValueError):
            M.run(T, plan, sets, arms=(M.MAIN,), **self.kw)

    def test_set_with_its_own_direction(self):
        T, plan, sets = small_world(seed=33, n=6000, near_lam=0.4)
        res = M.run(T, plan, sets, all_sets=False, arms=(M.MAIN, M.NOUP, ("t", "upd", "set")), zones=(M.ZONE,), **self.kw)
        main, own = res["model"][M.JUDGED]["t:upd:mix"], res["model"][M.JUDGED]["t:upd:set"]
        gm, go = main["fit"]["value"][0], own["fit"]["value"][0]
        self.assertLess(gm["gap"], -3.0 * gm["se"])                     # 主の型は、対象の向きを知らないので待つ損益を低く言う
        self.assertFalse(main["fit"]["ok"])
        self.assertLess(abs(go["gap"]), abs(gm["gap"]) / 2.0)           # 同じ対象から向きも決めた型は、ずれが小さい
        f = res["fit"][res["periods"][-1]]
        self.assertGreater(f["thetas"]["t:set"][0], f["theta_all"][0] + 0.2)
        self.assertLess(own["sell_share"], main["sell_share"])

    def test_report_and_json_have_no_codes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report(self.plain)
        text = buf.getvalue()
        self.assertIn("判定3 使えるか", text)
        self.assertIn("下落期待値（今の含み益 − 待つ損益の期待値）", text)
        self.assertIn("下がる分: 全体 予測", text)
        self.assertIn("見分けの読み", text)
        self.assertIsNone(re.search(r"S\d{4}", text))
        blob = json.dumps(E134._plain(self.plain), ensure_ascii=False)
        self.assertIsNone(re.search(r"S\d{4}", blob))
        self.assertNotIn("NaN", blob)

    def test_brief(self):
        b = M.brief(self.plain)
        f = self.plain["model"][M.JUDGED]["t:upd:mix"]["fit"]
        self.assertEqual(b["fit"], f["ok"])
        self.assertEqual(set(b["bad_at"]), {"2.5", "3", "3.5", "4"})
        self.assertLessEqual(b["bad_at"]["4"], b["bad_at"]["2.5"])
        self.assertEqual(b["bad_at"][f"{M.Z_GROUP:g}"], f["bad"])      # 判定の線での外れの数は、判定1 と同じ（Brier を含む）
        self.assertAlmostEqual(b["z_down"], f["down"][0]["gap"] / f["down"][0]["se"], places=9)
        self.assertAlmostEqual(b["z_brier"], f["dbrier"] / f["dbrier_se"], places=9)
        self.assertAlmostEqual(b["line_value"], f["value"][0]["line"], places=12)
        other = M.brief(self.plain, E135.SET_ALL, M.ARMS_ALL[0])
        self.assertEqual(other["trades"], self.plain["model"][E135.SET_ALL]["t:upd:all"]["use"]["trades"])
        self.assertIn(other["update"], ("効く", "どちらとも言えない", "悪くなる"))


if __name__ == "__main__":
    unittest.main()
