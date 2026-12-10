#!/usr/bin/env python3
"""
実験137（research/exp/e137_shape_after_reach.py。実験136 の型を、形・荒さ・向きの3つの直しで直すと、+10% 到達後の
下落確率が前向きに当たるか）の部品。データには触らない（型の分かっている作りものの事象で確かめる）。

- 決めたこと: 事象・決める時点・マス・格子・判定1〜3 の線は実験136 と同じ。直しの組み合わせ（判定する型は ①・①＋②・①＋②＋③
  の3段 × t 分布・正規）、判定4 の組の数と線
- 形: 過去の事象の足から決めた形が、作りものの世界の形を取り戻す。形の無い世界ではほぼ平ら。平均は 1
- 尤度: 形が全部 1 なら実験136 の対数尤度と同じ数。形つきは手で足した値と合い、c 本ぶんの値は c + 1 本目より後の足にも形にも
  依らない
- 事前分布・事後分布: 行ごとの重みの和が 1。荒さの傾きが 0 なら実験136 の事前分布と同じ。向きを固定すると位置は1点。
  EM は、傾きなしなら実験136 と同じ数、傾きのある世界では傾きを取り戻し、傾きの無い世界では 0 に近い
- 和の分布: コーシー・正規は式。重みが全部 1 なら実験136 の表。乱数の表は式と合う・左右対称・同じ種なら同じ表
- 下落確率: 重みが1点なら式と同じ。線が 0% なら ŝ に依らない。重みが全部 1 なら実験136 と同じ。重みの無い格子の点を
  足さなくても、違いは決めた大きさに収まる
- 前向き: 「実験136 の型」は実験136 の計算と同じ数。後の期間の事象・決める時点より後の足を変えても、その時点までの予測・形は
  変わらない。更新なしの確率は、事前分布と、その先の足の形で出す。t 分布の型は直しごと・期間ごとに自由度を選ぶ
- 物差しと判定: 組ごとの数が手の計算と合う。判定4 は全部の組がそろったときだけ。27マスでは見えない「開きすぎ」を組で見つける
- 先に決めた読み方: 段ごと（t 分布・正規の両方が当たるときだけ「当たる」）・判定3 の全体（5本後と 10本後の両方で a と b が
  そろったときだけ「材料になる」）・開きの傾きが 1 から決めた線を超えて離れた時点。期間ごとの表は、件数で平均すると判定1 のマスに戻る
- 作りものの世界: 形・荒さの傾き・向きが逆に出る・月ごとのぶれ が、決めたとおりに入る
- 一通り: 形のある世界では実験136 の型が外れて ① が通る。荒さの傾きのある世界では ① が組で外れて ①＋② が通る。向きが逆に出る
  世界では、向きを学ぶ型が「安い」のマスで外れ、③ はそこを外さない。直しの要らない世界では、どの型も実験136 の型と同じように通る。
  報告に銘柄コードが出ない

  python3 -m unittest tests.test_e137_shape_after_reach
"""
import io
import json
import os
import re
import sys
import unittest
from contextlib import redirect_stdout

import numpy as np
from scipy import stats
from scipy.special import ndtr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import e134_cluster_candidates as E134  # noqa: E402
import e136_bayes_after_reach as E  # noqa: E402
import e137_shape_after_reach as M  # noqa: E402

#: テスト用の粗い格子（速さのため。本番の格子は E.LAM・E.ETA）
LAM = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.05), 6)
ETA = np.round(np.arange(-1.6, 2.0 + 1e-9, 0.15), 6)
INF = float("inf")
L, G = len(LAM), len(ETA)


def swapped(ev, **fields):
    return E.Events(**{**{f: getattr(ev, f) for f in ev.__dataclass_fields__}, **fields})


class SettingsTest(unittest.TestCase):
    def test_decided_values(self):
        self.assertEqual((M.STEPS, M.AHEAD, M.DROPS, M.POST), (E.STEPS, E.AHEAD, E.DROPS, E.POST))
        self.assertEqual((M.Z, M.Z_CELLS, M.TOL, M.KEY, M.MIN_PAST), (2.0, 3.5, 0.02, (10, 0.05), 500))
        self.assertIs(M.NUS, E.NUS)
        self.assertIs(M.LAM, E.LAM)
        self.assertIs(M.ETA, E.ETA)
        self.assertEqual([v.key for v in M.VARIANTS], ["flat", "shape", "shape_s", "shape_s_fix", "s", "fix", "bybar"])
        self.assertEqual(M.JUDGED, ("shape", "shape_s", "shape_s_fix"))            # ①・①＋②・①＋②＋③ の3段
        self.assertEqual(M.FAMILIES, ("t", "normal"))
        self.assertEqual([(v.shape, v.slope, v.fix) for v in M.VARIANTS if v.judged],
                         [("smooth", False, False), ("smooth", True, False), ("smooth", True, True)])
        self.assertEqual((M.VARIANT["flat"].shape, M.VARIANT["flat"].slope, M.VARIANT["flat"].fix), ("flat", False, False))
        self.assertEqual([v.key for v in M.VARIANTS if v.normal_only], ["bybar"])
        self.assertEqual(M.FIX_SOURCE, {"shape_s_fix": "shape_s", "fix": "flat"})
        self.assertEqual(M.GROUPS, 3)
        self.assertEqual(M.GROUP_LINES, (2.5, 3.0, 3.5, 4.0))
        self.assertIn(M.Z_GROUP, M.GROUP_LINES)                                    # 線は、確かめで並べた候補の中から決めた
        self.assertIn(M.Z_SPREAD, M.GROUP_LINES)
        self.assertEqual(M.HOLD_ARM, ("t", "shape_s_fix"))
        self.assertEqual((M.SHAPE_RANGE, M.BETA), ((0.2, 5.0), (-1.5, 1.5)))
        self.assertEqual(M.THETA0, (0.0, 0.10, 0.0, 0.0, 0.50))
        self.assertEqual(M.THETA0[:3] + M.THETA0[4:], E.THETA0)
        self.assertLessEqual(len(E.LAM) * len(E.ETA) * M.WEIGHT_FLOOR, 4e-6)


class ShapeTest(unittest.TestCase):
    def test_clip_shape(self):
        d, hit = M.clip_shape(np.array([0.5, 1.0, 1.5]))
        np.testing.assert_allclose(d, [0.5, 1.0, 1.5])
        self.assertFalse(hit)
        d, hit = M.clip_shape(np.array([0.01, 1.0, 9.0, np.nan]))
        self.assertTrue(hit)
        self.assertTrue(np.isfinite(d).all() and (d > 0).all())
        self.assertAlmostEqual(float(d.mean()), 1.0)
        self.assertAlmostEqual(float(d[2] / d[0]), M.SHAPE_RANGE[1] / M.SHAPE_RANGE[0])

    def test_forward_shape_recovers_the_world(self):
        truth = M.world_shape()
        self.assertAlmostEqual(float(truth.mean()), 1.0)
        self.assertGreater(truth[0], 1.15)
        self.assertLess(truth[-1], 0.97)
        fs = M.forward_shape(M.synth_events(4000, nu=INF, seed=2, shape=truth).u)
        np.testing.assert_allclose(fs["smooth"], truth, atol=0.03)
        np.testing.assert_allclose(fs["bybar"], truth, atol=0.09)
        self.assertAlmostEqual(float(fs["smooth"].mean()), 1.0)
        self.assertAlmostEqual(float(fs["bybar"].mean()), 1.0)
        np.testing.assert_array_equal(fs["flat"], np.ones(E.POST))
        self.assertFalse(fs["clipped"])
        self.assertEqual(sorted(fs["coef"]), ["a", "b", "c"])
        flat = M.forward_shape(M.synth_events(4000, nu=INF, seed=3).u)       # 形の無い世界では、ほぼ平ら
        self.assertLess(float(np.abs(flat["smooth"] - 1.0).max()), 0.05)

    def test_loglik_shaped_equals_e136_without_a_shape(self):
        u = M.synth_events(40, nu=4.0, seed=1).u
        for nu in (1.0, 4.0, INF):
            a = E.loglik(u, nu, LAM, ETA)
            b = M.loglik_shaped(u, nu, np.ones(E.POST), LAM, ETA)
            self.assertEqual(sorted(a), sorted(b))
            for c in a:
                np.testing.assert_array_equal(a[c], b[c])

    def test_loglik_shaped_matches_a_hand_sum_and_ignores_later_bars(self):
        u = M.synth_events(6, nu=4.0, seed=1).u.astype(np.float64)
        shape = M.world_shape(coef=(0.8, 1.2, 3.0))
        lam_g, eta_g = E.grid_axes(LAM, ETA)
        for nu in (4.0, INF):
            ll = M.loglik_shaped(u, nu, shape, LAM, ETA, counts=(5, E.POST))
            for c in (5, E.POST):
                ref = np.zeros((len(u), L * G))
                for k in range(c):
                    scale = np.exp(eta_g)[None, :] * shape[k]
                    ref += (stats.norm.logpdf(u[:, k, None], lam_g[None, :], scale) if np.isinf(nu)
                            else stats.t.logpdf(u[:, k, None], nu, lam_g[None, :], scale))
                np.testing.assert_allclose(ll[c], ref, atol=2e-3, rtol=1e-5)
        # 5本ぶんの値は、6本目より後の足にも、6本目より後の形にも依らない
        base = M.loglik_shaped(u, 4.0, shape, LAM, ETA, counts=(5,))[5]
        u2, shape2 = u.copy(), shape.copy()
        u2[:, 5:] += 3.0
        shape2[5:] *= 2.0
        np.testing.assert_array_equal(base, M.loglik_shaped(u2, 4.0, shape2, LAM, ETA, counts=(5,))[5])
        self.assertFalse(np.array_equal(base, M.loglik_shaped(u, 4.0, shape * 1.1, LAM, ETA, counts=(5,))[5]))
        with self.assertRaises(ValueError):
            M.loglik_shaped(u, 4.0, shape[:10], LAM, ETA, counts=(E.POST,))


class PriorTest(unittest.TestCase):
    def test_eta_weights_rows(self):
        mean = np.array([-0.3, 0.5, 1.1])
        w = M.eta_weights(ETA, mean, 0.4)
        self.assertEqual(w.shape, (3, G))
        np.testing.assert_allclose(w.sum(axis=1), 1.0)
        for i, m in enumerate(mean):
            np.testing.assert_allclose(w[i], E.cell_weights(ETA, m, 0.4), atol=1e-15)

    def test_point_weights(self):
        w = M.point_weights(LAM, -0.0375)
        self.assertAlmostEqual(float(w.sum()), 1.0)
        self.assertEqual(int((w > 0).sum()), 2)
        self.assertAlmostEqual(float(w @ LAM), -0.0375)
        on = M.point_weights(LAM, 0.25)                                     # 格子の点の上なら1点
        self.assertAlmostEqual(float(on @ LAM), 0.25)
        self.assertEqual(int((on > 1e-9).sum()), 1)
        self.assertEqual(float(M.point_weights(LAM, -9.0)[0]), 1.0)          # 格子の外は端の点
        self.assertEqual(float(M.point_weights(LAM, 9.0)[-1]), 1.0)

    def test_prior_rows(self):
        th = (-0.04, 0.08, 0.5, -0.4, 0.45)
        x = np.array([-1.0, 0.0, 1.0])
        w = M.prior_rows(th, x, False, LAM, ETA)
        self.assertEqual(w.shape, (3, L * G))
        np.testing.assert_allclose(w.sum(axis=1), 1.0)
        self.assertGreater(float(w.min()), 0.0)                             # どの点の重みも 0 にはしない
        w3 = w.reshape(3, L, G)
        np.testing.assert_allclose(w3.sum(axis=1) @ ETA, 0.5 - 0.4 * x, atol=0.01)   # 荒い銘柄ほど、幅の対数の平均が低い
        lam_marg = (1.0 - E.PRIOR_EPS) * E.cell_weights(LAM, -0.04, 0.08) + E.PRIOR_EPS / L
        for i in range(3):
            np.testing.assert_allclose(w3[i].sum(axis=1), lam_marg, atol=1e-12)
        # 傾きが 0 なら、実験136 の事前分布と同じ
        flat = M.prior_rows((-0.04, 0.08, 0.5, 0.0, 0.45), x, False, LAM, ETA)
        np.testing.assert_allclose(flat, np.tile(E.prior_weights((-0.04, 0.08, 0.5, 0.45), LAM, ETA), (3, 1)), atol=1e-15)
        # 向きを固定すると、位置は1点（格子の2点に、平均が合うように置く）
        fix = M.prior_rows(th, x, True, LAM, ETA).reshape(3, L, G).sum(axis=2)
        np.testing.assert_allclose(fix[1], (1.0 - E.PRIOR_EPS) * M.point_weights(LAM, -0.04) + E.PRIOR_EPS / L, atol=1e-12)
        self.assertAlmostEqual(float(fix[1] @ LAM), -0.04, places=5)
        # 平均は、格子からはみ出さない範囲に収める
        far = M.prior_rows(th, np.array([10.0]), False, LAM, ETA).reshape(L, G).sum(axis=0)
        np.testing.assert_allclose(M.eta_mean(th, np.array([10.0, -10.0])), E.MU_ETA)
        self.assertAlmostEqual(float(far @ ETA), E.MU_ETA[0], delta=0.03)

    def test_posterior_rows(self):
        rng = np.random.default_rng(0)
        w = rng.dirichlet(np.ones(L * G), size=2)
        ll = rng.normal(0.0, 3.0, size=(2, L * G)).astype(np.float32)
        post = M.posterior_rows(w, ll)
        ref = w * np.exp(ll.astype(np.float64))
        np.testing.assert_allclose(post, ref / ref.sum(axis=1, keepdims=True), rtol=1e-6)
        np.testing.assert_allclose(post.sum(axis=1), 1.0)
        same = M.posterior_rows(np.tile(w[0], (2, 1)), ll)                   # 行で同じ事前分布なら、実験136 の posterior と同じ
        np.testing.assert_allclose(same, E.posterior(w[0], ll), rtol=1e-12)

    def test_fit_prior_x_matches_e136_without_a_slope(self):
        ev = E.synth_events(600, nu=INF, seed=2, mu_lam=-0.05, sd_lam=0.1, mu_eta=0.3, sd_eta=0.4)
        ll = E.loglik(ev.u, INF, LAM, ETA, counts=(E.POST,))[E.POST]
        th0, m0, it0 = E.fit_prior(ll, LAM, ETA)
        th1, m1, it1 = M.fit_prior_x(ll, np.zeros(len(ev)), False, None, LAM, ETA)
        np.testing.assert_allclose(th1[[0, 1, 2, 4]], th0, atol=2e-5)
        self.assertEqual(float(th1[3]), 0.0)
        self.assertAlmostEqual(m1, m0, places=6)
        self.assertLessEqual(abs(it1 - it0), 2)
        # x を渡しても、傾きを使わなければ同じ
        x = np.log(ev.s) - np.log(ev.s).mean()
        th2, m2, _ = M.fit_prior_x(ll, x, False, None, LAM, ETA)
        np.testing.assert_allclose(th2, th1, atol=1e-12)
        self.assertAlmostEqual(m2, m1, places=12)

    def test_fit_prior_x_recovers_the_slope(self):
        ev = M.synth_events(1500, nu=INF, seed=5, beta=-0.6)
        x = np.log(ev.s) - np.log(ev.s).mean()
        ll = E.loglik(ev.u, INF, LAM, ETA, counts=(E.POST,))[E.POST]
        th, m, _ = M.fit_prior_x(ll, x, True, None, LAM, ETA)
        self.assertAlmostEqual(float(th[3]), -0.6, delta=0.08)
        self.assertAlmostEqual(float(th[2]), M.WORLD["mu_eta"], delta=0.05)
        self.assertAlmostEqual(float(th[4]), M.WORLD["sd_eta"], delta=0.05)
        self.assertAlmostEqual(float(th[0]), M.WORLD["mu_lam"], delta=0.03)
        th_n, m_n, _ = M.fit_prior_x(ll, x, False, None, LAM, ETA)
        self.assertGreater(m, m_n + 0.01)                                   # 傾きを入れたほうが、過去の事象に合う
        self.assertGreater(float(th_n[4]), float(th[4]) + 0.03)             # 傾きが無いと、そのぶんを散らばりが受ける
        # 傾きの無い世界では 0 に近い
        ev0 = M.synth_events(1500, nu=INF, seed=6)
        ll0 = E.loglik(ev0.u, INF, LAM, ETA, counts=(E.POST,))[E.POST]
        th0, m0, _ = M.fit_prior_x(ll0, np.log(ev0.s) - np.log(ev0.s).mean(), True, None, LAM, ETA)
        self.assertAlmostEqual(float(th0[3]), 0.0, delta=0.08)

    def test_fit_prior_x_with_a_fixed_position(self):
        ev = M.synth_events(800, nu=INF, seed=7, beta=-0.35)
        x = np.log(ev.s) - np.log(ev.s).mean()
        ll = E.loglik(ev.u, INF, LAM, ETA, counts=(E.POST,))[E.POST]
        free, m_free, _ = M.fit_prior_x(ll, x, True, None, LAM, ETA)
        th, m, it = M.fit_prior_x(ll, x, True, -0.03, LAM, ETA)
        self.assertEqual((float(th[0]), float(th[1])), (-0.03, 0.0))        # 位置は渡した1点のまま
        self.assertTrue(np.isfinite(th).all() and np.isfinite(m))
        np.testing.assert_allclose(th[2:], free[2:], atol=0.03)             # 幅の側の数は、位置を学ぶ型とほとんど同じ
        self.assertGreater(it, 0)
        w = M.prior_rows(th, x[:4], True, LAM, ETA).reshape(4, L, G).sum(axis=2)
        np.testing.assert_allclose(w @ LAM, -0.03, atol=1e-5)


class SumTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cdf = M.ShapedSum(draws=200_000)
        cls.w = np.array([1.3, 1.0, 0.7, 1.1, 0.9])
        cls.z = np.linspace(-25.0, 25.0, 41)

    def test_closed_forms_with_weights(self):
        np.testing.assert_allclose(self.cdf(self.z, 1.0, self.w), stats.cauchy.cdf(self.z, scale=self.w.sum()), atol=1e-12)
        np.testing.assert_allclose(self.cdf(self.z, INF, self.w), ndtr(self.z / np.sqrt((self.w ** 2).sum())), atol=1e-12)

    def test_flat_weights_use_the_e136_table(self):
        np.testing.assert_array_equal(self.cdf(self.z, 4.0, np.ones(10)), E.SumCdf(draws=200_000)(self.z, 4.0, 10))

    def test_table_agrees_with_the_closed_forms(self):
        q, p = self.cdf.table(1.0, self.w)                                  # コーシーの表（式を使わずに乱数で足したもの）
        np.testing.assert_allclose(np.interp(self.z, q, p), stats.cauchy.cdf(self.z, scale=self.w.sum()), atol=0.004)
        q, p = self.cdf.table(1e6, self.w)                                  # 自由度がとても大きい = 正規
        np.testing.assert_allclose(np.interp(self.z, q, p), ndtr(self.z / np.sqrt((self.w ** 2).sum())), atol=0.004)
        # 重みが全部 1 に近ければ、実験136 の表（別の乱数）とも乱数の誤差の中で合う
        near = self.cdf(self.z, 4.0, np.ones(10) * (1.0 + 1e-9))
        np.testing.assert_allclose(near, self.cdf(self.z, 4.0, np.ones(10)), atol=0.004)

    def test_table_is_symmetric_monotone_and_repeatable(self):
        q, p = self.cdf.table(4.0, self.w)
        np.testing.assert_allclose(q + q[::-1], 0.0, atol=1e-9)
        self.assertTrue((np.diff(q) >= 0).all())
        self.assertEqual((float(p[0]), float(p[-1]), len(p)), (0.0, 1.0, E.MC_POINTS + 1))
        f = self.cdf(self.z, 4.0, self.w)
        np.testing.assert_array_equal(M.ShapedSum(draws=200_000)(self.z, 4.0, self.w), f)
        self.assertFalse(np.array_equal(M.ShapedSum(draws=200_000, seed=1)(self.z, 4.0, self.w), f))
        self.assertTrue(((f >= 0) & (f <= 1)).all() and (np.diff(f) >= 0).all())
        with self.assertRaises(ValueError):
            self.cdf.table(4.0, np.ones(max(E.AHEAD) + 1))

    def test_weights_scale_the_table(self):
        q1, _ = self.cdf.table(4.0, self.w)
        q2, _ = self.cdf.table(4.0, 2.0 * self.w)
        np.testing.assert_allclose(q2, 2.0 * q1, rtol=1e-4, atol=1e-6)
        wide, _ = self.cdf.table(4.0, np.array([2.0, 2.0, 2.0, 2.0, 2.0]))
        self.assertGreater(float(wide[-2000] - wide[2000]), float(q1[-2000] - q1[2000]))


class PredictTest(unittest.TestCase):
    def setUp(self):
        self.cdf = M.ShapedSum(draws=200_000)
        self.lam_g, eta_g = E.grid_axes(LAM, ETA)
        self.scale_g = np.exp(eta_g)
        self.s = np.array([0.006, 0.012, 0.03])

    def test_point_mass_gives_the_closed_form(self):
        w = np.array([1.3, 1.1, 1.0, 0.9, 0.9])
        at = [100, 500, 900]
        post = np.zeros((3, L * G))
        post[np.arange(3), at] = 1.0
        z = (np.log1p(-0.05) / self.s - len(w) * self.lam_g[at]) / self.scale_g[at]
        np.testing.assert_allclose(M.predict_w(post, self.s, INF, w, 0.05, self.cdf, self.lam_g, self.scale_g),
                                   ndtr(z / np.sqrt((w ** 2).sum())), atol=1e-12)
        np.testing.assert_allclose(M.predict_w(post, self.s, 1.0, w, 0.05, self.cdf, self.lam_g, self.scale_g),
                                   0.5 + np.arctan(z / w.sum()) / np.pi, atol=1e-12)
        # 形の大きい足が先に続くほうが、同じ本数でも下落確率は高い
        big = M.predict_w(post, self.s, INF, 1.5 * w, 0.05, self.cdf, self.lam_g, self.scale_g)
        self.assertTrue((big > M.predict_w(post, self.s, INF, w, 0.05, self.cdf, self.lam_g, self.scale_g)).all())

    def test_zero_line_does_not_depend_on_the_roughness(self):
        rng = np.random.default_rng(1)
        post = rng.dirichlet(np.ones(L * G), size=3)
        w = M.world_shape()[5:15]
        p = M.predict_w(post, self.s, 4.0, w, 0.0, self.cdf, self.lam_g, self.scale_g)
        np.testing.assert_array_equal(p, M.predict_w(post, self.s[::-1] * 3.0, 4.0, w, 0.0, self.cdf, self.lam_g, self.scale_g))
        np.testing.assert_allclose(p, post @ self.cdf(-len(w) * self.lam_g / self.scale_g, 4.0, w), atol=1e-12)

    def test_agrees_with_e136_for_flat_weights(self):
        rng = np.random.default_rng(2)
        post = rng.dirichlet(np.full(L * G, 0.05), size=3)
        for nu in (4.0, INF):
            for a, drop in ((5, 0.0), (10, 0.05), (20, 0.10)):
                ref = E.predict(post, self.s, nu, a, drop, self.cdf.flat, self.lam_g, self.scale_g)
                np.testing.assert_allclose(M.predict_w(post, self.s, nu, np.ones(a), drop, self.cdf, self.lam_g, self.scale_g),
                                           ref, atol=L * G * M.WEIGHT_FLOOR)

    def test_light_grid_points_are_dropped_within_the_floor(self):
        rng = np.random.default_rng(3)
        post = rng.dirichlet(np.full(L * G, 0.01), size=3)                  # ほとんどの点の重みが 0 に近い
        self.assertLess(int((post.max(axis=0) > M.WEIGHT_FLOOR).sum()), L * G)
        w = M.world_shape()[:10]
        full = M.predict_w(post, self.s, INF, w, 0.05, self.cdf, self.lam_g, self.scale_g, floor=-1.0)
        cut = M.predict_w(post, self.s, INF, w, 0.05, self.cdf, self.lam_g, self.scale_g)
        self.assertLessEqual(float(np.abs(full - cut).max()), L * G * M.WEIGHT_FLOOR)


class ForwardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = M.synth_events(700, nu=INF, seed=4, shape=M.world_shape(), beta=-0.35)
        cls.plan = E.forward_plan(cls.ev, min_past=150)
        cls.kw = dict(nus=(1.0, INF), lam=LAM, eta=ETA, draws=20_000)
        cls.keys = ("shape", "shape_s", "shape_s_fix", "bybar")
        cls.models = M.run_models(cls.ev, cls.plan, variants=cls.keys, **cls.kw)

    def test_flat_variant_reproduces_e136(self):
        a = E.run_models(self.ev, self.plan, **self.kw)
        b = M.run_models(self.ev, self.plan, variants=("flat",), **self.kw)
        np.testing.assert_array_equal(a["pred"], b["pred"]["flat"])
        np.testing.assert_array_equal(a["marg"], b["marg"]["flat"])
        np.testing.assert_array_equal(a["theta"], b["theta"]["flat"][:, :, [0, 1, 2, 4]])
        self.assertTrue((b["theta"]["flat"][:, :, 3] == 0.0).all())
        for ji in (1, 2):                                                   # 形が無ければ、更新なしの確率は到達日のものと同じ
            np.testing.assert_array_equal(b["noup"]["flat"][:, ji], b["pred"]["flat"][:, 0])
        np.testing.assert_array_equal(b["noup"]["flat"][:, 0], b["pred"]["flat"][:, 0])

    def test_layout(self):
        m = self.models
        self.assertGreater(len(self.plan), 4)
        self.assertEqual(m["nu_of"]["shape"], [1.0, INF])
        self.assertEqual(m["nu_of"]["bybar"], [INF])                        # 本数ごとの値のままの形は、正規の型だけ
        self.assertEqual(m["pred"]["shape"].shape, (2, len(E.STEPS), len(E.CELLS), len(self.ev)))
        self.assertEqual(m["theta"]["shape_s"].shape, (2, len(self.plan), 5))
        rows = np.concatenate([sp["eval"] for sp in self.plan])
        for k in self.keys:
            self.assertTrue(np.isfinite(m["pred"][k][:, :, :, rows]).all(), k)
            self.assertTrue(np.isfinite(m["noup"][k][:, :, :, rows]).all(), k)
            self.assertTrue(((m["pred"][k][:, :, :, rows] >= 0) & (m["pred"][k][:, :, :, rows] <= 1)).all(), k)
        self.assertTrue((m["theta"]["shape"][:, :, 3] == 0.0).all())        # ① は荒さの傾きを持たない
        self.assertTrue((np.abs(m["theta"]["shape_s"][:, :, 3]) > 0).all())
        self.assertTrue((m["theta"]["shape_s_fix"][:, :, 1] == 0.0).all())  # ③ は位置を1点に置く
        np.testing.assert_array_equal(m["theta"]["shape_s_fix"][:, :, 0], m["theta"]["shape_s"][:, :, 0])   # ①＋② から借りる
        with self.assertRaises(ValueError):
            M.run_models(self.ev, self.plan, variants=("shape_s_fix",), **self.kw)

    def test_shape_and_prior_come_from_the_past(self):
        u = self.ev.u
        for pi, sp in enumerate(self.plan):
            fs = M.forward_shape(u[sp["past"]])
            np.testing.assert_array_equal(self.models["shapes"][pi]["smooth"], fs["smooth"])
            np.testing.assert_array_equal(self.models["shapes"][pi]["bybar"], fs["bybar"])

    def test_predictions_use_nothing_from_later(self):
        ev, plan = self.ev, self.plan
        a = self.models
        mid = len(plan) // 2
        early = np.concatenate([sp["eval"] for sp in plan[:mid]])
        cut = np.datetime64(E134.period_start(plan[mid]["period"]), "ns")

        # (1) 後の期間に届いた事象の値動きを全部変えても、前の期間の予測・形・事前分布は同じ
        later = ev.tau >= cut
        path = ev.path.copy()
        path[later] = path[later][:, ::-1] / path[later][:, -1:]
        b = M.run_models(swapped(ev, path=path), plan, variants=self.keys, **self.kw)
        for k in self.keys:
            for name in ("pred", "noup"):
                np.testing.assert_array_equal(a[name][k][:, :, :, early], b[name][k][:, :, :, early])
            np.testing.assert_array_equal(a["theta"][k][:, :mid], b["theta"][k][:, :mid])
            self.assertFalse(np.array_equal(a["pred"][k][:, :, :, plan[-1]["eval"]], b["pred"][k][:, :, :, plan[-1]["eval"]]))
        for pi in range(mid):
            np.testing.assert_array_equal(a["shapes"][pi]["smooth"], b["shapes"][pi]["smooth"])

        # (2) 測る事象の 6本目より後の足を変えても、その事象の到達日・5本後の予測は同じ（10本後の予測は変わる）
        rows = plan[mid]["eval"]
        path = ev.path.copy()
        path[rows, 6:] *= np.linspace(1.0, 1.4, path.shape[1] - 6)[None, :]
        c = M.run_models(swapped(ev, path=path), plan, variants=self.keys, **self.kw)
        for k in self.keys:
            np.testing.assert_array_equal(a["pred"][k][:, :2, :, rows], c["pred"][k][:, :2, :, rows])
            np.testing.assert_array_equal(a["noup"][k][:, :, :, rows], c["noup"][k][:, :, :, rows])   # 更新なしは足を読まない
            self.assertFalse(np.array_equal(a["pred"][k][:, 2, :, rows], c["pred"][k][:, 2, :, rows]))

    def test_no_update_uses_the_prior_and_the_shape_of_the_bars_ahead(self):
        ev, plan, m = self.ev, self.plan, self.models
        pi = len(plan) - 1
        past, rows = plan[pi]["past"], plan[pi]["eval"]
        form = m["shapes"][pi]["smooth"]
        x = np.log(ev.s[rows]) - np.log(ev.s[past]).mean()                  # 荒さは、過去の事象の平均から測る
        cdf = M.ShapedSum(draws=20_000)
        lam_g, eta_g = E.grid_axes(LAM, ETA)
        ci = E.CELLS.index(E.KEY)
        for k, fix in (("shape_s", False), ("shape_s_fix", True)):
            w = M.prior_rows(m["theta"][k][1, pi], x, fix, LAM, ETA)        # 正規（自由度の2つ目）
            p0 = M.predict_w(w, ev.s[rows], INF, form[0:10], 0.05, cdf, lam_g, np.exp(eta_g))
            np.testing.assert_allclose(m["pred"][k][1, 0, ci, rows], p0, atol=1e-6)
            np.testing.assert_array_equal(m["noup"][k][1, 0, ci, rows], m["pred"][k][1, 0, ci, rows])
            n5 = M.predict_w(w, ev.s[rows], INF, form[5:15], 0.05, cdf, lam_g, np.exp(eta_g))
            np.testing.assert_allclose(m["noup"][k][1, 1, ci, rows], n5, atol=1e-6)
            self.assertTrue((n5 < p0).all())                                # 先の足ほど小さい形なので、同じ事前分布でも確率は下がる
            ll = M.loglik_shaped(ev.u[rows], INF, form, LAM, ETA, counts=(5,))[5]
            p5 = M.predict_w(M.posterior_rows(w, ll), ev.s[rows], INF, form[5:15], 0.05, cdf, lam_g, np.exp(eta_g))
            np.testing.assert_allclose(m["pred"][k][1, 1, ci, rows], p5, atol=1e-6)

    def test_arms_pick_the_freedom_per_period_and_variant(self):
        plan = [{"period": "a", "past": np.array([0]), "eval": np.array([1, 2])},
                {"period": "b", "past": np.array([0, 1, 2]), "eval": np.array([3])}]
        pred = np.arange(2 * 1 * 1 * 4, dtype=np.float32).reshape(2, 1, 1, 4)
        models = {"nu_of": {"shape": [4.0, INF], "bybar": [INF]},
                  "pred": {"shape": pred, "bybar": pred[1:] + 100}, "noup": {"shape": pred + 0.5, "bybar": pred[1:] + 200},
                  "marg": {"shape": np.array([[-1.0, -3.0], [-2.0, -2.5]]), "bybar": np.array([[-1.0, -1.0]])}}
        arms, picked = M.arm_preds(models, plan)
        self.assertEqual(picked, {"shape": [4.0, INF]})
        self.assertEqual(sorted(arms), [("normal", "bybar"), ("normal", "shape"), ("t", "shape")])
        np.testing.assert_array_equal(arms[("normal", "shape")]["pred"], pred[1])
        t = arms[("t", "shape")]
        np.testing.assert_array_equal(t["pred"][0, 0, [1, 2, 3]], [pred[0, 0, 0, 1], pred[0, 0, 0, 2], pred[1, 0, 0, 3]])
        np.testing.assert_array_equal(t["noup"][0, 0, [1, 2, 3]], t["pred"][0, 0, [1, 2, 3]] + 0.5)
        self.assertTrue(np.isnan(t["pred"][0, 0, 0]))


class JudgeTest(unittest.TestCase):
    def test_group_cells_by_hand(self):
        p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        y = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
        month = np.array([0, 0, 1, 1, 2, 2])
        cells = M.group_cells(p, y, month)
        self.assertEqual([c["tier"] for c in cells], [0, 1, 2])
        self.assertEqual([c["n"] for c in cells], [2, 2, 2])
        np.testing.assert_allclose([c["pred"] for c in cells], [0.15, 0.35, 0.55])
        np.testing.assert_allclose([c["freq"] for c in cells], [0.0, 0.5, 1.0])
        np.testing.assert_allclose([c["gap"] for c in cells], [0.15, -0.15, -0.45])
        for c, rows in zip(cells, ([0, 1], [2, 3], [4, 5])):
            gap, se = E.clustered_mean(p[rows] - y[rows], month[rows])
            self.assertAlmostEqual(c["gap_se"], se)
        self.assertEqual(len(M.group_cells(p, y, month, groups=2)), 2)

    def test_judge_groups_rule(self):
        z = M.Z_GROUP
        ok = [{"gap": 0.019, "gap_se": 0.0001},                             # 2pt 以内なら、SE が小さくても外れに数えない
              {"gap": -(z - 0.1) * 0.02, "gap_se": 0.02},
              {"gap": 0.0, "gap_se": 0.01}]
        j = M.judge_groups(ok)
        self.assertEqual((j["ok"], j["bad"], j["n_cells"]), (True, 0, 3))
        self.assertAlmostEqual(ok[0]["tol"], M.TOL)
        self.assertAlmostEqual(ok[1]["tol"], z * 0.02)
        bad = [dict(c) for c in ok] + [{"gap": (z + 0.1) * 0.02, "gap_se": 0.02}]
        j = M.judge_groups(bad)
        self.assertEqual((j["ok"], j["bad"]), (False, 1))                   # 1つでも外れたら「組ごとには当たらない」
        self.assertFalse(bad[-1]["ok"])
        self.assertEqual(j["bad_at"][f"{z:g}"], j["bad"])                   # 参考の数え方は、判定の線では判定4 と同じ
        counts = list(j["bad_at"].values())
        self.assertEqual(counts, sorted(counts, reverse=True))              # 線を広げるほど、外れる組は減る
        self.assertEqual(list(j["bad_at"]), [f"{v:g}" for v in M.GROUP_LINES])
        self.assertAlmostEqual(j["worst_gap"], (z + 0.1) * 0.02)

    def test_calib_slope(self):
        rng = np.random.default_rng(0)
        q = rng.normal(-1.0, 1.0, size=20_000)
        y = (rng.random(len(q)) < 1.0 / (1.0 + np.exp(-q))).astype(float)
        month = np.arange(len(q)) % 80
        good = M.calib_slope(1.0 / (1.0 + np.exp(-q)), y, month)
        self.assertAlmostEqual(good["slope"], 1.0, delta=0.08)
        self.assertGreater(good["se"], 0.0)
        wide = M.calib_slope(1.0 / (1.0 + np.exp(-(-1.0 + 2.0 * (q + 1.0)))), y, month)   # 予測の開きが2倍
        self.assertAlmostEqual(wide["slope"], 0.5, delta=0.05)
        self.assertGreater(abs(wide["slope"] - 1.0) / wide["se"], 5.0)

    def test_groups_catch_what_the_27_cells_miss(self):
        rng = np.random.default_rng(1)
        n = 6000
        v = rng.random(n)
        truth = np.empty((len(E.STEPS), len(E.CELLS), n))
        for ji in range(len(E.STEPS)):
            for ci, (a, x) in enumerate(E.CELLS):
                truth[ji, ci] = np.clip(0.45 - 2.0 * x + 0.004 * a + 0.3 * (v - 0.5), 0.02, 0.98)
        Y = (rng.random(truth.shape) < truth).astype(float)
        R = 0.05 * rng.standard_normal((len(E.STEPS), len(E.AHEAD), n))
        base = np.broadcast_to(truth.mean(axis=2, keepdims=True), truth.shape).copy()
        rows, mo = np.arange(n), np.arange(n) % 60
        good = M.judge_arm(truth.astype(np.float32), base.astype(np.float32), Y, R, base, rows, mo)
        self.assertTrue(good["fit"]["ok"], good["fit"])
        self.assertTrue(good["group"]["ok"], good["group"])
        self.assertTrue(good["hit"])
        self.assertEqual(good["update"]["reading"], "効く")                 # 事象ごとの違いを言い当てる確率は、事前のままより当たる
        self.assertEqual((len(good["fit"]["cells"]), len(good["group"]["cells"])), (27, 9))
        self.assertEqual(sorted(good["hold"]), [0, 5, 10])
        self.assertAlmostEqual(good["slope"][0]["slope"], 1.0, delta=0.15)
        # 平均は合うが、開きが2倍の予測: 27マスでは見えず、組で外れる
        wide = base + 2.0 * (truth - base)
        w = M.judge_arm(wide.astype(np.float32), base.astype(np.float32), Y, R, base, rows, mo)
        self.assertEqual(w["fit"]["bad_gap"], 0)
        self.assertFalse(w["group"]["ok"])
        self.assertFalse(w["hit"])
        self.assertLess(w["slope"][0]["slope"], 0.65)
        low = [c for c in w["group"]["cells"] if c["tier"] == 0]
        high = [c for c in w["group"]["cells"] if c["tier"] == 2]
        self.assertTrue(all(c["gap"] < -0.04 for c in low))                 # 低い組は低く言いすぎ、高い組は高く言いすぎ
        self.assertTrue(all(c["gap"] > 0.04 for c in high))
        # 全部のマスで 6pt 高い予測: 27マスで外れる
        up = M.judge_arm((truth + 0.06).astype(np.float32), base.astype(np.float32), Y, R, base, rows, mo)
        self.assertFalse(up["fit"]["ok"])
        self.assertFalse(up["hit"])


class ReadingTest(unittest.TestCase):
    def test_level_reading(self):
        self.assertEqual(M.level_reading(True, True), "当たる")
        self.assertEqual(M.level_reading(True, False), "片方の族だけ（線の近く）")
        self.assertEqual(M.level_reading(False, True), "片方の族だけ（線の近く）")
        self.assertEqual(M.level_reading(False, False), "当たらない")

    def test_hold_reading_needs_both_updated_steps(self):
        yes, a_only, b_only = {"a": True, "b": True}, {"a": True, "b": False}, {"a": False, "b": True}
        self.assertEqual(M.hold_reading({0: a_only, 5: yes, 10: yes}), "材料になる")
        self.assertEqual(M.hold_reading({0: yes, 5: yes, 10: a_only}), "片方の時点だけ（3回見ているので、偶然の見込みがある）")
        self.assertEqual(M.hold_reading({0: yes, 5: a_only, 10: yes}), "片方の時点だけ（3回見ているので、偶然の見込みがある）")
        self.assertEqual(M.hold_reading({0: yes, 5: a_only, 10: a_only}), "材料にならない")     # 到達日だけでは数えない
        self.assertEqual(M.hold_reading({0: yes, 5: b_only, 10: a_only}), "材料にならない")     # a と b は同じ時点でそろうこと
        self.assertEqual(M.hold_reading({0: yes}), "材料にならない")
        self.assertEqual(M.hold_reading({"0": a_only, "5": yes, "10": yes}), "材料になる")      # JSON に書いた後（鍵が文字）でも同じ

    def test_spread_off(self):
        z = M.Z_SPREAD
        slopes = {0: {"slope": 1.0 - (z + 0.5) * 0.1, "se": 0.1},           # 開きすぎ（傾きが小さい）
                  5: {"slope": 1.0 - (z - 0.5) * 0.1, "se": 0.1},           # 線の内側
                  10: {"slope": 1.0 + (z + 0.5) * 0.1, "se": 0.1}}          # 開き足りない（傾きが大きい）
        self.assertEqual(M.spread_off(slopes), [0, 10])                     # 1 から Z_SPREAD × SE を超えて離れた時点だけ
        self.assertEqual(M.spread_off({0: {"slope": 0.5, "se": float("nan")}}), [])
        self.assertEqual(M.spread_off({"5": {"slope": 1.0 + (z + 0.5) * 0.1, "se": 0.1}}), [5])   # 鍵が文字でも同じ

    def test_period_cells(self):
        plan = [{"period": "A", "eval": np.array([0, 1])}, {"period": "B", "eval": np.array([2, 3, 4])}]
        p = np.array([0.1, 0.3, 0.2, 0.4, 0.6])
        y = np.array([0.0, 1.0, 0.0, 0.0, 1.0])
        b = np.array([0.25, 0.25, 0.3, 0.3, 0.3])
        cells = M.period_cells(p, y, b, plan)
        self.assertEqual([(c["period"], c["n"]) for c in cells], [("A", 2), ("B", 3)])
        np.testing.assert_allclose([c["pred"] for c in cells], [0.2, 0.4])
        np.testing.assert_allclose([c["freq"] for c in cells], [0.5, 1.0 / 3.0])
        np.testing.assert_allclose([c["base"] for c in cells], [0.25, 0.3])


class WorldTest(unittest.TestCase):
    def test_default_world_has_no_shape_slope_or_shocks(self):
        ev = M.synth_events(3000, nu=INF, seed=1)
        self.assertEqual(ev.path.shape, (3000, E.POST + 1))
        u = ev.u
        self.assertAlmostEqual(float(np.median(ev.s)), M.WORLD["s_median"], delta=0.001)
        self.assertAlmostEqual(float(np.log(ev.s).std()), M.WORLD["sd_log_s"], delta=0.03)
        width = np.log(np.array([E.half_iqr(r) for r in u]))
        x = np.log(ev.s) - np.log(ev.s).mean()
        self.assertAlmostEqual(float(np.polyfit(x, width, 1)[0]), 0.0, delta=0.05)
        same = M.synth_events(3000, nu=INF, seed=1, month_lam=0.0, month_eta=0.0)
        np.testing.assert_array_equal(ev.path, same.path)

    def test_slope_world(self):
        ev = M.synth_events(3000, nu=INF, seed=1, beta=-0.6)
        width = np.log(np.array([E.half_iqr(r) for r in ev.u]))
        x = np.log(ev.s) - np.log(ev.s).mean()
        self.assertAlmostEqual(float(np.polyfit(x, width, 1)[0]), -0.6, delta=0.05)   # 荒い銘柄ほど、ŝ の割に幅が小さい

    def test_reverting_world(self):
        def block_corr(**kw):
            u = M.synth_events(6000, nu=INF, seed=2, **kw).u
            means = u.reshape(len(u), E.POST // 5, 5).mean(axis=2)
            return float(np.corrcoef(means[:, :-1].ravel(), means[:, 1:].ravel())[0, 1])
        self.assertAlmostEqual(block_corr(block=5), 0.0, delta=0.03)        # 引き直すだけなら、前のかたまりと無関係
        self.assertLess(block_corr(block=5, revert=0.3), -0.2)              # 逆に出る
        self.assertLess(block_corr(block=5, revert=0.3), block_corr(block=5, revert=0.1))

    def test_month_shocks_move_the_same_month_together(self):
        calm = M.synth_events(4000, nu=INF, seed=3)
        moved = M.synth_events(4000, nu=INF, seed=3, month_lam=0.25, month_eta=0.25)
        np.testing.assert_array_equal(calm.tau, moved.tau)                  # 月ごとのぶれは、到達日と ŝ を変えない
        np.testing.assert_array_equal(calm.s, moved.s)

        def month_sd(ev):
            mo = E.months(ev.tau)
            m = ev.u.mean(axis=1)
            return float(np.std([m[mo == k].mean() for k in np.unique(mo)]))
        self.assertGreater(month_sd(moved), 2.0 * month_sd(calm))

    def test_worlds_are_well_formed(self):
        names = [name for name, _ in M.WORLDS]
        self.assertEqual(len(set(names)), len(names))
        for _, kw in M.WORLDS + M.RULER_WORLDS:
            ev = M.synth_events(50, nu=4.0, seed=0, **M._world(kw))
            self.assertEqual(len(ev), 50)
            self.assertTrue(np.isfinite(ev.path).all())
        np.testing.assert_array_equal(M._world({"shape": True})["shape"], M.world_shape())
        self.assertEqual(M.RULER_ARMS, ("shape_s", "shape"))


class EndToEndTest(unittest.TestCase):
    """型の分かっている世界で一通り回す（粗い格子・正規の世界。本番の格子・実データに近い大きさでの確かめは --selfcheck）。"""

    @classmethod
    def setUpClass(cls):
        big = M.world_shape(coef=(0.8, 1.6, 3.0))                           # 到達直後の足がはっきり大きい形（1本目 ≒ 2倍）
        cls.big = big
        worlds = {
            "shape": dict(n=2000, nus=(INF,), kw={"nu": INF, "shape": big}),
            "slope": dict(n=3000, nus=(INF,), kw={"nu": INF, "shape": M.world_shape(), "beta": -0.9}),
            "revert": dict(n=2000, nus=(INF,), kw={"nu": INF, "block": 5, "revert": 0.5}),
            "plain": dict(n=2000, nus=(4.0, INF), kw={"nu": 4.0}),
        }
        cls.res, cls.ev = {}, {}
        for name, w in worlds.items():
            ev = M.synth_events(w["n"], seed=1, **w["kw"])
            cls.ev[name] = ev
            cls.res[name] = M.run(ev, E.forward_plan(ev, min_past=400), nus=w["nus"], lam=LAM, eta=ETA, draws=200_000)

    def test_shape_world(self):
        r = self.res["shape"]
        flat, one = r["arms"]["normal:flat"], r["arms"]["normal:shape"]
        self.assertFalse(flat["fit"]["ok"], flat["fit"])                    # 実験136 の型は、更新後に大きく出しすぎて外れる
        self.assertGreater(flat["by_step"][5]["mean"], 0.03)
        self.assertGreater(flat["by_step"][10]["mean"], 0.02)
        self.assertLess(flat["by_step"][0]["mean"], -0.02)                  # 到達日は、直後の足が大きいことを知らないので小さく出す
        self.assertTrue(one["fit"]["ok"], one["fit"])                       # ① 形を入れると通る
        self.assertTrue(one["hit"], one["group"])
        for j in E.STEPS:
            self.assertLess(abs(one["by_step"][j]["mean"]), 0.02)
        self.assertTrue(r["arms"]["normal:shape_s"]["hit"])
        self.assertTrue(r["arms"]["normal:bybar"]["fit"]["ok"])
        self.assertLess(max(abs(b) for b in r["theta"]["normal:shape_s"]["beta"]), 0.12)   # 荒さの傾きは 0 に近い
        last = r["shape"][-1]
        self.assertAlmostEqual(last["at"]["1"], self.big[0], delta=0.12)
        self.assertAlmostEqual(last["at"]["30"], self.big[-1], delta=0.05)
        self.assertFalse(last["clipped"])
        self.assertEqual(one["judged"], True)
        self.assertEqual(flat["judged"], False)

    def test_slope_world(self):
        r = self.res["slope"]
        one, two = r["arms"]["normal:shape"], r["arms"]["normal:shape_s"]
        beta = r["theta"]["normal:shape_s"]["beta"]
        self.assertAlmostEqual(beta[-1], -0.9, delta=0.1)
        self.assertTrue(all(b < -0.6 for b in beta))
        self.assertFalse(one["group"]["ok"], one["group"])                  # 荒さの傾きを欠く ① は、組で外れる
        self.assertFalse(one["hit"])
        day = {c["tier"]: c for c in one["group"]["cells"] if c["step"] == 0}
        self.assertLess(day[0]["gap"], -0.04)                               # 到達日: 低い組を低く言いすぎ、高い組を高く言いすぎ
        self.assertGreater(day[2]["gap"], 0.02)
        self.assertLess(one["slope"][0]["slope"], 0.8)                      # 開きの傾き（参考）でも、予測の開きすぎが見える
        self.assertGreater(abs(one["slope"][0]["slope"] - 1.0), 5.0 * one["slope"][0]["se"])
        self.assertTrue(two["group"]["ok"], two["group"])                   # ①＋② は通る
        self.assertTrue(two["fit"]["ok"], two["fit"])
        self.assertTrue(two["hit"])
        self.assertLess(abs(two["slope"][0]["slope"] - 1.0), 3.0 * two["slope"][0]["se"])
        self.assertLess(two["group"]["worst_gap"], one["group"]["worst_gap"])
        self.assertEqual(r["arms"]["normal:s"]["judged"], False)

    def test_reverting_world(self):
        r = self.res["revert"]
        learn, fixed = r["arms"]["normal:shape_s"], r["arms"]["normal:shape_s_fix"]

        def lower(arm, step):                                               # 「安い」のマス（下落の線 0%）で、5本先
            return [c for c in arm["fit"]["cells"] if c["step"] == step and c["drop"] == 0.0 and c["ahead"] == 5][0]
        for step in (5, 10):
            a, b = lower(learn, step), lower(fixed, step)
            self.assertLess(a["auc"], 0.47)                                 # 向きを学ぶ型は、逆の向きを言う
            self.assertGreater(a["dbrier"], a["dbrier_se"])                 # そのぶん、過去の頻度をそのまま言うより悪い
            self.assertGreater(b["auc"], a["auc"] + 0.02)                   # ③ は向きを言わない
            self.assertTrue(b["ok_brier"], b)
            self.assertLess(b["dbrier"], 0.0)
            self.assertLess(b["dbrier"], a["dbrier"])
        self.assertEqual(r["theta"]["normal:shape_s_fix"]["last"][1], 0.0)
        ref = r["arms"]["normal:flat"]                                      # 実験136 の型も、向きを学ぶので同じように外す
        self.assertLess(lower(ref, 5)["auc"], 0.47)
        self.assertGreater(lower(r["arms"]["normal:fix"], 5)["auc"], lower(ref, 5)["auc"] + 0.02)

    def test_plain_world(self):
        r = self.res["plain"]
        self.assertEqual(sorted(r["picked_nu"]), sorted(k for k in M.VARIANT if not M.VARIANT[k].normal_only))
        for k, nus in r["picked_nu"].items():
            self.assertEqual(set(nus), {4.0}, k)                            # どの直しでも、t 分布の型は本当の自由度を選ぶ
        for k in M.JUDGED + ("flat",):
            arm = r["arms"][f"t:{k}"]
            self.assertTrue(arm["hit"], (k, arm["fit"]["bad"], arm["group"]))   # 直しを入れても、要らない世界で外れない
            eff = arm["update"]["effects"]
            self.assertEqual(sorted(eff), [5, 10])
            self.assertLess(eff[5]["diff"], 0.0, k)                         # 事象ごとに幅が違う世界 → 足で幅を学ぶと当たる
            self.assertLess(eff[10]["diff"], -E.Z * eff[10]["se"], k)
            self.assertEqual(arm["fit"]["bad_at"][f"{E.Z_CELLS:g}"], arm["fit"]["bad"])
        self.assertLess(abs(r["shape"][-1]["at"]["1"] - 1.0), 0.08)         # 形はほぼ平ら
        self.assertLess(max(abs(b) for b in r["theta"]["t:shape_s"]["beta"]), 0.12)
        self.assertEqual(r["n_eval"], sum(p["eval"] for p in r["plan"]))
        self.assertEqual(len(r["arms"]), 2 * 6 + 1)                         # 6つの直し × 2つの族 ＋ 正規だけの「本数ごとの形」
        self.assertEqual(sorted(r["theta"]), sorted(r["arms"]))
        for name, th in r["theta"].items():                                 # EM の回数（その型が使う自由度のぶん）は、上限まで
            self.assertTrue(1 <= th["em_max"] <= E.EM_MAX, (name, th["em_max"]))
            self.assertEqual((len(th["beta"]), len(th["mu_lam"]), len(th["last"])), (len(r["plan"]), len(r["plan"]), 5))

    def test_readings_and_period_tables(self):
        for name in ("plain", "slope"):
            r = self.res[name]
            self.assertEqual(list(r["levels"]), list(M.JUDGED))
            for k, lv in r["levels"].items():
                self.assertEqual((lv["t"], lv["normal"]), (r["arms"][f"t:{k}"]["hit"], r["arms"][f"normal:{k}"]["hit"]))
                self.assertEqual(lv["reading"], M.level_reading(lv["t"], lv["normal"]))
            self.assertEqual(r["hold"]["arm"], "t:shape_s_fix")
            self.assertEqual(r["hold"]["reading"], M.hold_reading(r["arms"]["t:shape_s_fix"]["hold"]))
        r = self.res["slope"]
        self.assertEqual(r["levels"]["shape"]["reading"], "当たらない")       # 荒さの傾きを欠く段は外れ、入れた段は当たる
        self.assertEqual(r["levels"]["shape_s"]["reading"], "当たる")
        r = self.res["plain"]
        for key in ("t:shape", "normal:flat"):
            arm = r["arms"][key]
            self.assertEqual(sorted(arm["by_period"]), [0, 5, 10])
            for j in E.STEPS:
                cells = arm["by_period"][j]
                self.assertEqual([(c["period"], c["n"]) for c in cells], [(p["period"], p["eval"]) for p in r["plan"]])
                cell = [c for c in arm["fit"]["cells"] if (c["step"], c["ahead"], c["drop"]) == (j,) + M.KEY][0]
                n = np.array([c["n"] for c in cells], dtype=float)
                for name in ("pred", "freq", "base"):                       # 件数で平均すると、判定1 のそのマスの数に戻る
                    self.assertAlmostEqual(float((n * [c[name] for c in cells]).sum() / n.sum()), cell[name], places=6)

    def test_flat_arm_is_experiment_136(self):
        ev = self.ev["plain"]
        ref = E.run(ev, E.forward_plan(ev, min_past=400), nus=(1.0, 4.0, INF), lam=LAM, eta=ETA, draws=200_000)
        for family in ("t", "normal"):
            mine = self.res["plain"]["arms"][f"{family}:flat"]["fit"]
            self.assertEqual(mine["bad"], ref["fit"][family]["bad"])
            for a, b in zip(mine["cells"], ref["fit"][family]["cells"]):
                self.assertEqual((a["pred"], a["freq"], a["gap"], a["brier"]), (b["pred"], b["freq"], b["gap"], b["brier"]))
            eff_a = self.res["plain"]["arms"][f"{family}:flat"]["update"]["effects"]
            for j, e in ref["update"][family]["effects"].items():
                self.assertEqual((eff_a[j]["diff"], eff_a[j]["se"]), (e["diff"], e["se"]))

    def test_report_has_no_stock_codes_and_json_is_plain(self):
        for name in ("plain", "slope"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                M.report(self.res[name])
            out = buf.getvalue()
            self.assertIsNone(re.search(r"S\d{4}", out))
            for word in ("判定1", "判定4", "判定2", "判定3", "当たる", "① 形", "①＋② 形・荒さ", "①＋②＋③ 形・荒さ・向き",
                         "実験136 の型", "正規", "荒さの傾き", "開きの合い方", "段ごとの読み方", "全体の読み方", "期間ごとの",
                         "予測の確率で5つに分けた", "自由度ごとの周辺対数尤度", "線を変えたときの外れたマスの数"):
                self.assertIn(word, out, word)
            text = json.dumps(E134._plain(self.res[name]), ensure_ascii=False)
            self.assertIsNone(re.search(r"S\d{4}", text))
        self.assertIn("t 分布", json.dumps(E134._plain(self.res["plain"]), ensure_ascii=False))

    def test_ruler_counts_misses_per_line(self):
        one = M._ruler_one((INF, 5, 600, 150, M._world(M.RULER_WORLDS[0][1]), M.RULER_ARMS, 20_000))
        self.assertEqual(set(one), {"n_eval"} | set(M.RULER_ARMS))
        self.assertGreater(one["n_eval"], 100)
        for k in M.RULER_ARMS:
            st = one[k]
            self.assertTrue(np.isfinite([st["z_gap"], st["z_brier"], st["max_gap"], st["g3"], st["g5"], st["g3avg"], st["slope"]]).all())
            self.assertEqual(np.array(st["tiers"]).shape, (len(E.STEPS), M.GROUPS, 4))
            if st["max_gap"] <= E.TOL:
                self.assertEqual(st["z_gap"], 0.0)                          # ずれが 2pt 以内のマスは、SE が小さくても数えない
        buf = io.StringIO()
        with redirect_stdout(buf):
            out = M.ruler(2, workers=1, n=600, min_past=150, seed=5, draws=20_000, nu=INF)
        self.assertEqual(list(out), [name for name, _ in M.RULER_WORLDS])
        for world in out.values():
            self.assertEqual(world["reps"], 2)
            for k in M.RULER_ARMS:
                o = world["arms"][k]
                for name, _ in M.RULER_STATS:
                    self.assertEqual(list(o[name]), [f"{z:g}" for z in M.GROUP_LINES])
                    f = list(o[name].values())
                    self.assertEqual(f, sorted(f, reverse=True))            # 線を広げるほど、外れる回数は減る
                    both = list(o[name + "_both"].values())
                    self.assertTrue(all(b >= a for a, b in zip(f, both)))   # 判定1 と合わせた数は、組だけの数より減らない
                self.assertEqual(list(o["fit"]), [f"{z:g}" for z in E.RULER_LINES])
        self.assertIsNone(re.search(r"S\d{4}", buf.getvalue()))


if __name__ == "__main__":
    unittest.main()
