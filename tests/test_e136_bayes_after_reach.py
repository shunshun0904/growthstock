#!/usr/bin/env python3
"""
実験136（research/exp/e136_bayes_after_reach.py。+10% に届いた後の下落確率を、日足ごとに更新するベイズ推定で当てられるか）の
部品。データには触らない（作りものの日足と、型の分かっている作りものの事象で確かめる）。

- 決めたこと: 到達の線 +10%・20営業日（本番のラベルと同じ）、決める時点 0・5・10本、N = 5・10・20、X = 0・5・10%、
  到達後 30本、ŝ = 60本の四分位の幅 ÷ 2（40本以上・下限 0.25%）、自由度の候補、判定の線（3.5SE と 2pt・2SE）
- 事象: 買値は翌営業日の寄り。到達日は終値が初めて買値の +10% 以上になった行（許す誤差は本番と同じ・値の付かない日は飛ばす・
  21本目は数えない）。到達後の行が足りない・値の付かない日がある・到達前の値動きが足りない行は外して数える。
  ほかの銘柄の行は読まない。到達日より後の値は、到達日・ŝ・それまでの足に効かない
- 下落の定義: 「5%以上安い」はちょうど −5% を含む。「安い」は同じ値を含まない
- 型: 対数密度が scipy と合う。対数尤度は手で足した値と合い、c 本ぶんの値は c + 1 本目より後に依らない
- 事前分布・事後分布: 重みの和が 1、事後 ∝ 事前 × 尤度、足が多ければ本当の値に寄る。EM は作りものの世界の4つの数を取り戻す。
  事後分布の標準偏差（狭まり方）: 足が増えるほど幅の事後分布は狭まり、位置（向き）は 10本ではほとんど狭まらない
- 和の分布: コーシー・正規は式、乱数の表は式と合う・左右対称・同じ種なら同じ表
- 下落確率: 重みが1点なら式と同じ。X = 0 は ŝ に依らない
- 前向き: 過去 = 期間の最初の日より前に到達後の値動きが出そろった事象。後の期間の事象・決める時点より後の足を変えても、
  その時点までの予測は変わらない。基準・区切りは過去だけで決まる
- 物差しと判定: 月でまとめた標準誤差が手の計算と合う。判定1 は全部のマスがそろったときだけ、判定2・3 の読み方。
  線を変えたときの外れたマスの数（参考）は、判定の線では判定1 と同じ数になる
- 一通り: コーシーの世界ではコーシーの型が通って正規の型が落ちる。t の世界ではコーシーの型が落ち、t の型が自由度を
  取り戻して通る。事象ごとの違いが無い世界では「更新が効く」にならない。荒い銘柄ほど伸びが低い世界では「材料になる」。
  報告に銘柄コードが出ない
- 線の確かめ（--ruler）: 合っている型で回した1回ぶんの「ずれ ÷ SE」は、ずれが 2pt を超えるマスだけを数える。
  外れた回数は、線を広げるほど減る

  python3 -m unittest tests.test_e136_bayes_after_reach
"""
import io
import json
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import e134_cluster_candidates as E134  # noqa: E402
import e136_bayes_after_reach as E  # noqa: E402
import label_specs as LS  # noqa: E402
import model_artifacts as MA  # noqa: E402

PRE = 70                                   # 候補の日より前の行の数
#: テスト用の粗い格子（速さのため。本番の格子は E.LAM・E.ETA）
LAM = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.05), 6)
ETA = np.round(np.arange(-1.6, 2.0 + 1e-9, 0.15), 6)
INF = float("inf")


def stock(run=(101.0, 104.0, 109.0, 111.0), post=None, entry=100.0, pre=PRE, seed=0, flat=False):
    """
    1銘柄の (寄り, 終値)。行 0〜pre が候補の日まで（行 pre が候補の日）、次の行の寄りが買値 entry、その後 run の終値、
    その後 post の終値（省くと到達後 POST 本ぶん、最後の値のまま）。
    """
    rng = np.random.default_rng(seed)
    before = np.full(pre + 1, 90.0) if flat else 90.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(pre + 1)))
    post = np.full(E.POST, run[-1]) if post is None else np.asarray(post, dtype=float)
    close = np.concatenate([before, np.asarray(run, dtype=float), post])
    op = close.copy()
    op[pre + 1] = entry
    return op, close


def panel_of(stocks, start="2024-01-04"):
    """銘柄ごとの (寄り, 終値) から、日足の表（銘柄・日付の順）と、銘柄ごとの最初の行の位置。"""
    frames, first, at = [], {}, 0
    for code in sorted(stocks):
        op, cl = stocks[code]
        frames.append(pd.DataFrame({"Code": code, "Date": pd.bdate_range(start, periods=len(cl)), "open": op, "close": cl}))
        first[code] = at
        at += len(cl)
    return pd.concat(frames, ignore_index=True), first


def events_of(stocks, rows=None, y=None):
    panel, first = panel_of(stocks)
    rows = {c: PRE for c in stocks} if rows is None else rows
    cands = pd.DataFrame({"row": [first[c] + rows[c] for c in sorted(rows)],
                          "y": [1.0 if y is None else y[c] for c in sorted(rows)]})
    ev, counts = E.build_events(panel, cands)
    return ev, counts, panel


class SettingsTest(unittest.TestCase):
    def test_decided_values(self):
        self.assertEqual(E.REACH, 0.10)
        self.assertEqual(E.HORIZON, 20)
        self.assertEqual(E.REACH, LS.for_model("lgbm")["threshold"])
        self.assertEqual(E.STEPS, (0, 5, 10))
        self.assertEqual(E.AHEAD, (5, 10, 20))
        self.assertEqual(E.DROPS, (0.0, 0.05, 0.10))
        self.assertEqual(len(E.CELLS), 9)
        self.assertEqual(E.POST, 30)
        self.assertEqual((E.SCALE_BARS, E.SCALE_MIN, E.SCALE_FLOOR), (60, 40, 0.0025))
        self.assertEqual(E.NUS[0], 1.0)
        self.assertTrue(np.isinf(E.NUS[-1]))
        self.assertEqual(len(E.NUS), 10)
        self.assertEqual((len(E.LAM), len(E.ETA)), (81, 49))
        self.assertEqual((E.Z, E.Z_CELLS, E.TOL), (2.0, 3.5, 0.02))
        self.assertIn(E.Z_CELLS, E.RULER_LINES)                            # 線は、確かめで並べた候補の中から決めた
        self.assertEqual(E.KEY, (10, 0.05))
        self.assertEqual(E.MIN_PAST, 500)
        self.assertEqual(E.ARMS, ("cauchy", "t", "normal"))


class EventTest(unittest.TestCase):
    def test_reach_day_is_first_close_at_plus_10(self):
        ev, counts, panel = events_of({"1000": stock()})
        self.assertEqual(counts["reached"], 1)
        self.assertEqual(len(ev), 1)
        self.assertEqual(int(ev.k[0]), 4)                                   # 101・104・109 は届かず、111 で届く
        self.assertEqual(pd.Timestamp(ev.tau[0]), panel["Date"][PRE + 4])
        self.assertEqual(pd.Timestamp(ev.base[0]), panel["Date"][PRE])
        self.assertEqual(pd.Timestamp(ev.done[0]), panel["Date"][PRE + 4 + E.POST])
        self.assertAlmostEqual(float(ev.over[0]), 0.11)
        self.assertEqual(ev.path.shape, (1, E.POST + 1))
        self.assertEqual(float(ev.path[0, 0]), 1.0)

    def test_entry_is_next_open_not_the_candidate_close(self):
        # 買値が 105 なら 111 は +5.7% で届かない。116 で届く（候補の日の終値 ≒ 90 を基準にしていない）
        ev, _, _ = events_of({"1000": stock(run=(101.0, 104.0, 109.0, 111.0, 116.0), entry=105.0)})
        self.assertEqual(int(ev.k[0]), 5)
        self.assertAlmostEqual(float(ev.over[0]), 116.0 / 105.0 - 1.0)

    def test_tolerance_matches_the_production_label(self):
        # 109.99999999999999 ÷ 100 − 1 は 0.1 にわずかに足りないが、本番のラベルと同じ許す誤差で「届いた」と数える
        ev, _, _ = events_of({"1000": stock(run=(109.99999999999999,))})
        self.assertEqual(int(ev.k[0]), 1)
        _, counts, _ = events_of({"1000": stock(run=(109.99,))})
        self.assertEqual(counts["reached"], 0)

    def test_reach_on_bar_21_does_not_count(self):
        run = tuple([105.0] * E.HORIZON) + (120.0,)
        _, counts, _ = events_of({"1000": stock(run=run)})
        self.assertEqual(counts["reached"], 0)
        ev, counts, _ = events_of({"1000": stock(run=tuple([105.0] * (E.HORIZON - 1)) + (120.0,))})
        self.assertEqual(counts["reached"], 1)
        self.assertEqual(int(ev.k[0]), E.HORIZON)

    def test_days_without_a_price_are_skipped_when_looking_for_the_reach(self):
        ev, _, _ = events_of({"1000": stock(run=(np.nan, 104.0, 111.0))})
        self.assertEqual(int(ev.k[0]), 3)

    def test_rows_dropped_and_counted(self):
        post = np.full(E.POST, 111.0)
        post[7] = np.nan
        _, counts, _ = events_of({"1000": stock(post=post)})
        self.assertEqual((counts["reached"], counts["gap"], counts["events"]), (1, 1, 0))
        _, counts, _ = events_of({"1000": stock(post=np.full(E.POST - 1, 111.0))})
        self.assertEqual((counts["reached"], counts["short"], counts["events"]), (1, 1, 0))
        op, cl = stock(pre=30)
        panel, _ = panel_of({"1000": (op, cl)})
        _, counts = E.build_events(panel, pd.DataFrame({"row": [30], "y": [1.0]}))
        self.assertEqual((counts["reached"], counts["thin"], counts["events"]), (1, 1, 0))

    def test_scale_is_half_the_iqr_of_the_last_60_moves(self):
        ev, _, panel = events_of({"1000": stock()})
        cl = panel["close"].to_numpy()
        tau = PRE + 4
        lr = np.diff(np.log(cl[tau - E.SCALE_BARS: tau + 1]))
        self.assertEqual(len(lr), E.SCALE_BARS)
        q75, q25 = np.percentile(lr, [75, 25])
        self.assertAlmostEqual(float(ev.s[0]), (q75 - q25) / 2.0)
        self.assertFalse(bool(ev.floored[0]))
        u = np.diff(np.log(cl[tau: tau + E.POST + 1])) / ev.s[0]
        np.testing.assert_allclose(ev.u[0], u, atol=1e-12)

    def test_scale_floor(self):
        ev, counts, _ = events_of({"1000": stock(flat=True)})
        self.assertEqual(float(ev.s[0]), E.SCALE_FLOOR)
        self.assertTrue(bool(ev.floored[0]))
        self.assertEqual(counts["floored"], 1)

    def test_later_prices_do_not_move_the_reach_day_or_the_scale(self):
        a, _, _ = events_of({"1000": stock()})
        post = 111.0 * np.exp(np.cumsum(0.03 * np.random.default_rng(5).standard_normal(E.POST)))
        b, _, _ = events_of({"1000": stock(post=post)})
        self.assertEqual(int(a.k[0]), int(b.k[0]))
        self.assertEqual(a.tau[0], b.tau[0])
        self.assertEqual(float(a.s[0]), float(b.s[0]))
        # 到達後 5本目より後だけを変えると、5本目までの足は同じ
        post2 = post.copy()
        post2[5:] *= 1.5
        c, _, _ = events_of({"1000": stock(post=post2)})
        np.testing.assert_array_equal(b.u[0, :5], c.u[0, :5])
        self.assertFalse(np.allclose(b.u[0, 5:], c.u[0, 5:]))

    def test_windows_do_not_read_another_stock(self):
        # 1000 は到達後の行が足りない（次の銘柄の行を読めば足りてしまう）。2000 は到達前の行が足りない
        # （前の銘柄の行を読めば足りてしまう）
        short = stock(post=np.full(5, 111.0))
        thin = stock(pre=30, seed=2)
        full = stock(seed=3)
        panel, first = panel_of({"1000": short, "2000": thin, "3000": full})
        cands = pd.DataFrame({"row": [first["1000"] + PRE, first["2000"] + 30, first["3000"] + PRE], "y": [1.0, 0.0, 1.0]})
        ev, counts = E.build_events(panel, cands)
        self.assertEqual((counts["reached"], counts["short"], counts["thin"], counts["events"]), (3, 1, 1, 1))
        self.assertEqual(list(ev.code), ["3000"])

    def test_events_sorted_by_reach_day_and_labels_kept(self):
        stocks = {"1000": stock(run=(101.0, 102.0, 103.0, 104.0, 105.0, 111.0), seed=1), "2000": stock(seed=2)}
        ev, counts, _ = events_of(stocks, y={"1000": 0.0, "2000": 1.0})
        self.assertEqual(list(ev.code), ["2000", "1000"])                  # 2000 は 4本目、1000 は 6本目に届く
        self.assertEqual(list(ev.y), [1.0, 0.0])
        self.assertEqual((counts["candidates"], counts["positives"], counts["positives_reached"]), (2, 1, 1))
        self.assertTrue((np.diff(ev.tau.astype("int64")) >= 0).all())

    def test_overlap_count(self):
        ev = E.synth_events(6, nu=INF, seed=0)
        ev.code[:] = np.array(["A", "A", "A", "B", "B", "C"])
        ev.pos[:] = np.array([0, 20, 200, 0, 31, 5])
        self.assertEqual(E.overlap_count(ev), 2)                           # A の 0 と 20 だけが重なる（B は 31本離れている）


class OutcomeTest(unittest.TestCase):
    def test_dropped_boundaries(self):
        r = np.array([-0.05, -0.0499, 0.0, -1e-13, -0.001, 0.02])
        np.testing.assert_array_equal(E.dropped(r, 0.05), [True, False, False, False, False, False])
        np.testing.assert_array_equal(E.dropped(r, 0.0), [True, True, False, False, True, False])
        np.testing.assert_array_equal(E.dropped(np.array([-0.1, -0.0999999]), 0.10), [True, False])

    def test_outcomes_measure_from_the_decision_bar(self):
        post = 111.0 * np.exp(np.cumsum(0.03 * np.random.default_rng(7).standard_normal(E.POST)))
        ev, _, _ = events_of({"1000": stock(post=post)})
        Y, R = E.outcomes(ev)
        self.assertEqual(Y.shape, (3, 9, 1))
        self.assertEqual(R.shape, (3, 3, 1))
        px = np.concatenate([[111.0], post])
        for ji, j in enumerate(E.STEPS):
            for ni, a in enumerate(E.AHEAD):
                want = px[j + a] / px[j] - 1.0
                self.assertAlmostEqual(float(R[ji, ni, 0]), want, places=12)
                for xi, x in enumerate(E.DROPS):
                    self.assertEqual(bool(Y[ji, ni * 3 + xi, 0]), bool(want < 0 if x == 0 else want <= -x))

    def test_same_price_is_not_a_decline(self):
        ev, _, _ = events_of({"1000": stock()})                            # 到達後はずっと同じ値
        Y, R = E.outcomes(ev)
        self.assertFalse(Y.any())
        self.assertTrue((R == 0).all())


class DensityTest(unittest.TestCase):
    def test_log_pdf_matches_scipy(self):
        z = np.linspace(-30, 30, 601)
        np.testing.assert_allclose(E.log_pdf(z, 1.0), stats.cauchy.logpdf(z), atol=1e-10)
        np.testing.assert_allclose(E.log_pdf(z, 4.0), stats.t.logpdf(z, 4.0), atol=1e-10)
        np.testing.assert_allclose(E.log_pdf(z, INF), stats.norm.logpdf(z), atol=1e-10)
        self.assertEqual(E.log_pdf(z.astype(np.float32), 4.0).dtype, np.float32)
        self.assertEqual(E.log_pdf(z.astype(np.float32), INF).dtype, np.float32)

    def test_loglik_matches_a_hand_sum_and_ignores_later_bars(self):
        rng = np.random.default_rng(0)
        u = rng.standard_normal((4, 6)) * 2.0
        lam, eta = np.array([-0.5, 0.0, 0.5]), np.array([-0.3, 0.4])
        lam_g, eta_g = E.grid_axes(lam, eta)
        self.assertEqual(list(lam_g), [-0.5, -0.5, 0.0, 0.0, 0.5, 0.5])
        self.assertEqual(list(eta_g), [-0.3, 0.4] * 3)
        for nu, dist in ((1.0, stats.cauchy), (4.0, stats.t(4.0)), (INF, stats.norm)):
            ll = E.loglik(u, nu, lam, eta, counts=(2, 6), chunk=3)
            self.assertEqual(sorted(ll), [2, 6])
            for c in (2, 6):
                want = np.zeros((4, 6))
                for g in range(6):
                    want[:, g] = (dist.logpdf((u[:, :c] - lam_g[g]) / np.exp(eta_g[g])) - eta_g[g]).sum(axis=1)
                np.testing.assert_allclose(ll[c], want, rtol=2e-5, atol=2e-5)
            u2 = u.copy()
            u2[:, 2:] += 5.0
            np.testing.assert_array_equal(E.loglik(u2, nu, lam, eta, counts=(2,))[2], ll[2])
        with self.assertRaises(ValueError):
            E.loglik(u, 1.0, lam, eta, counts=(7,))


class PriorTest(unittest.TestCase):
    def test_cell_weights(self):
        grid = np.linspace(-1, 1, 201)
        w = E.cell_weights(grid, 0.2, 0.15)
        self.assertAlmostEqual(float(w.sum()), 1.0)
        self.assertAlmostEqual(float(w @ grid), 0.2, places=3)
        self.assertAlmostEqual(float(np.sqrt(w @ (grid - 0.2) ** 2)), 0.15, places=3)
        tight = E.cell_weights(np.array([-0.1, 0.0, 0.1]), 0.0, 1e-4)        # 格子の刻みよりずっと狭い → 真ん中の点に全部
        np.testing.assert_allclose(tight, [0.0, 1.0, 0.0], atol=1e-12)
        edge = E.cell_weights(np.array([-0.1, 0.0, 0.1]), 5.0, 0.1)          # 格子の外 → 端の点が受ける
        np.testing.assert_allclose(edge, [0.0, 0.0, 1.0], atol=1e-12)

    def test_prior_weights_sum_to_one_and_never_vanish(self):
        w = E.prior_weights((0.0, 0.01, 0.0, 0.02))
        self.assertEqual(w.shape, (len(E.LAM) * len(E.ETA),))
        self.assertAlmostEqual(float(w.sum()), 1.0)
        self.assertGreaterEqual(float(w.min()), E.PRIOR_EPS / w.size * 0.999)

    def test_posterior_is_prior_times_likelihood(self):
        rng = np.random.default_rng(1)
        u = rng.standard_normal((5, 8))
        w = E.prior_weights((0.1, 0.2, 0.0, 0.4), LAM, ETA)
        ll = E.loglik(u, 4.0, LAM, ETA, counts=(8,))[8]
        post = E.posterior(w, ll)
        np.testing.assert_allclose(post.sum(axis=1), 1.0, atol=1e-12)
        raw = w[None, :] * np.exp(ll.astype(float))
        np.testing.assert_allclose(post, raw / raw.sum(axis=1, keepdims=True), rtol=1e-4, atol=1e-12)

    def test_grid_sd(self):
        w = E.prior_weights((0.1, 0.2, 0.3, 0.5))
        sl, se = E.grid_sd(w)
        self.assertAlmostEqual(sl, 0.2, delta=0.01)                        # 事前分布の標準偏差がそのまま出る
        self.assertAlmostEqual(se, 0.5, delta=0.01)
        point = np.zeros(len(E.LAM) * len(E.ETA))
        point[5 * len(E.ETA) + 7] = 1.0
        self.assertEqual(E.grid_sd(point), (0.0, 0.0))                     # 1点に集まれば 0
        both = E.grid_sd(np.stack([w, point]))                             # 行ごとの事後分布なら、行の平均
        self.assertAlmostEqual(both[0], sl / 2.0)
        self.assertAlmostEqual(both[1], se / 2.0)

    def test_bars_teach_the_width_more_than_the_direction(self):
        rng = np.random.default_rng(11)
        u = 0.02 + 1.3 * rng.standard_normal((200, 10))
        w = E.prior_weights((0.0, 0.10, 0.0, 0.50), LAM, ETA)
        ll = E.loglik(u, INF, LAM, ETA, counts=(5, 10))
        prior = np.array(E.grid_sd(w, LAM, ETA))
        five = np.array(E.grid_sd(E.posterior(w, ll[5]), LAM, ETA)) / prior
        ten = np.array(E.grid_sd(E.posterior(w, ll[10]), LAM, ETA)) / prior
        self.assertLess(ten[1], five[1])                                   # 足が増えるほど、幅の事後分布は狭まる
        self.assertLess(five[1], 0.8)
        self.assertGreater(ten[0], 0.9)                                    # 位置（向き）は 10本ではほとんど狭まらない
        self.assertLess(ten[1], ten[0])

    def test_posterior_closes_in_on_the_truth(self):
        rng = np.random.default_rng(2)
        lam_g, eta_g = E.grid_axes(LAM, ETA)
        w = E.prior_weights((0.0, 0.3, 0.0, 0.6), LAM, ETA)
        for nu in (1.0, 4.0, INF):
            noise = rng.standard_normal((1, 400)) if np.isinf(nu) else rng.standard_t(nu, size=(1, 400))
            u = 0.3 + np.exp(0.45) * noise
            ll = E.loglik(u, nu, LAM, ETA, counts=(10, 400))
            few, many = E.posterior(w, ll[10])[0], E.posterior(w, ll[400])[0]
            self.assertAlmostEqual(float(many @ lam_g), 0.3, delta=0.15)
            self.assertAlmostEqual(float(many @ eta_g), 0.45, delta=0.15)
            sd = lambda p, g: float(np.sqrt(p @ (g - p @ g) ** 2))        # noqa: E731
            self.assertLess(sd(many, eta_g), sd(few, eta_g))               # 足が増えるほど幅の見立てが絞られる
            self.assertLess(sd(few, eta_g), float(np.sqrt(w @ (eta_g - w @ eta_g) ** 2)))

    def test_fit_prior_recovers_the_world(self):
        rng = np.random.default_rng(3)
        n = 1500
        lam_i = 0.10 + 0.15 * rng.standard_normal(n)
        eta_i = 0.20 + 0.30 * rng.standard_normal(n)
        u = lam_i[:, None] + np.exp(eta_i)[:, None] * rng.standard_normal((n, E.POST))
        ll = E.loglik(u, INF, LAM, ETA, counts=(E.POST,))[E.POST]
        theta, marg, it = E.fit_prior(ll, LAM, ETA)
        self.assertAlmostEqual(theta[0], 0.10, delta=0.03)
        self.assertAlmostEqual(theta[1], 0.15, delta=0.05)
        self.assertAlmostEqual(theta[2], 0.20, delta=0.05)
        self.assertAlmostEqual(theta[3], 0.30, delta=0.06)
        self.assertLess(it, E.EM_MAX)
        start = E.fit_prior(ll, LAM, ETA, max_iter=1)[1]
        self.assertGreater(marg, start)                                    # 回すほど周辺尤度が上がる
        again = E.fit_prior(ll, LAM, ETA, init=theta)
        np.testing.assert_allclose(again[0], theta, atol=1e-3)             # 決まった値から出発しても同じ所に居る


class SumCdfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cdf = E.SumCdf(draws=200_000)

    def test_closed_forms(self):
        z = np.linspace(-40, 40, 81)
        np.testing.assert_allclose(self.cdf(z, 1.0, 5), stats.cauchy.cdf(z, scale=5), atol=1e-12)
        np.testing.assert_allclose(self.cdf(z, INF, 10), stats.norm.cdf(z, scale=np.sqrt(10)), atol=1e-12)
        self.assertEqual(self.cdf._tab, {})                                # 式で書ける型は表を作らない

    def test_table_agrees_with_the_closed_forms(self):
        z = np.linspace(-30, 30, 121)
        q, p = self.cdf.table(1.0, 5)                                      # コーシーを乱数で足した表 → 式（幅が 5倍）と合う
        self.assertLess(np.abs(np.interp(z, q, p) - stats.cauchy.cdf(z, scale=5)).max(), 0.004)
        got = self.cdf(z, 300.0, 10)                                       # 自由度が大きければ正規とほぼ同じ
        self.assertLess(np.abs(got - stats.norm.cdf(z, scale=np.sqrt(10 * 300.0 / 298.0))).max(), 0.004)

    def test_table_is_symmetric_monotone_and_repeatable(self):
        self.assertAlmostEqual(float(self.cdf(0.0, 4.0, 5)), 0.5, places=6)
        z = np.linspace(-60, 60, 400)
        f = self.cdf(z, 4.0, 20)
        self.assertTrue((np.diff(f) >= 0).all())
        self.assertTrue((f >= 0).all() and (f <= 1).all())
        np.testing.assert_allclose(f + self.cdf(-z, 4.0, 20), 1.0, atol=2e-4)
        other = E.SumCdf(draws=200_000)
        np.testing.assert_array_equal(other(z, 4.0, 20), f)
        self.assertFalse(np.array_equal(E.SumCdf(draws=200_000, seed=1)(z, 4.0, 20), f))


class PredictTest(unittest.TestCase):
    def setUp(self):
        self.cdf = E.SumCdf(draws=50_000)
        self.lam_g, eta_g = E.grid_axes(LAM, ETA)
        self.eta_g = eta_g
        self.scale_g = np.exp(eta_g)

    def test_point_mass_gives_the_closed_form(self):
        at = int(np.flatnonzero((self.lam_g == 0.1) & (self.eta_g == 0.2))[0])
        post = np.zeros(len(self.lam_g))
        post[at] = 1.0
        s = np.array([0.01, 0.02])
        for a in E.AHEAD:
            for x in E.DROPS:
                c = np.log1p(-x)
                got = E.predict(post, s, 1.0, a, x, self.cdf, self.lam_g, self.scale_g)
                # コーシーの和: 位置 a × λ・幅 a × e^η
                np.testing.assert_allclose(got, stats.cauchy.cdf(c / s, loc=a * 0.1, scale=a * np.exp(0.2)), atol=1e-12)
                got = E.predict(post, s, INF, a, x, self.cdf, self.lam_g, self.scale_g)
                # 正規の和: 位置 a × λ・幅 √a × e^η
                np.testing.assert_allclose(got, stats.norm.cdf(c / s, loc=a * 0.1, scale=np.sqrt(a) * np.exp(0.2)), atol=1e-12)

    def test_prior_only_and_row_posteriors(self):
        w = E.prior_weights((0.0, 0.1, 0.0, 0.4), LAM, ETA)
        s = np.array([0.006, 0.012, 0.024])
        flat = E.predict(w, s, 4.0, 10, 0.0, self.cdf, self.lam_g, self.scale_g)
        np.testing.assert_allclose(flat, flat[0], atol=1e-12)              # X = 0 は ŝ に依らない
        deep = E.predict(w, s, 4.0, 10, 0.05, self.cdf, self.lam_g, self.scale_g)
        self.assertTrue((np.diff(deep) > 0).all())                         # 荒いほど「5%以上安い」は起きやすい
        self.assertTrue((deep < flat).all())
        low = E.prior_weights((-0.3, 0.1, 0.0, 0.4), LAM, ETA)             # 位置が低い事後分布 → 下落確率は高い
        both = E.predict(np.vstack([w, low, w]), s, 4.0, 10, 0.05, self.cdf, self.lam_g, self.scale_g)
        np.testing.assert_allclose(both[[0, 2]], deep[[0, 2]], atol=1e-12)
        self.assertGreater(both[1], deep[1])


def tiny_events(tau, done, n_bars=E.POST):
    """到達日と出そろう日だけを決めた事象（値動きは小さな乱数）。"""
    n = len(tau)
    rng = np.random.default_rng(0)
    path = np.exp(np.concatenate([np.zeros((n, 1)), np.cumsum(0.01 * rng.standard_normal((n, n_bars)), axis=1)], axis=1))
    d = lambda v: np.array(v, dtype="datetime64[ns]")                      # noqa: E731
    return E.Events(code=np.array([f"S{i:04d}" for i in range(n)]), base=d(tau), tau=d(tau), done=d(done),
                    pos=np.arange(n) * 100, k=np.ones(n, dtype=int), s=np.linspace(0.005, 0.03, n), path=path,
                    over=np.full(n, 0.1), y=np.ones(n), floored=np.zeros(n, dtype=bool))


class ForwardTest(unittest.TestCase):
    def test_past_is_what_was_complete_before_the_period(self):
        ev = tiny_events(tau=["2023-03-01", "2023-05-20", "2023-06-10", "2023-08-01", "2023-12-20", "2024-02-01"],
                         done=["2023-04-12", "2023-06-30", "2023-07-24", "2023-09-12", "2024-02-05", "2024-03-14"])
        plan = E.forward_plan(ev, min_past=1)
        self.assertEqual([sp["period"] for sp in plan], ["2023H2", "2024H1"])
        # 2023H2（7月1日〜）: 6月30日に出そろった行までが過去。6月10日に届いた行は 7月24日まで出そろわないので過去に入らない
        self.assertEqual(list(plan[0]["past"]), [0, 1])
        self.assertEqual(list(plan[0]["eval"]), [3, 4])
        # 2024H1（1月1日〜）: 12月20日に届いた行は 2月5日まで出そろわないので過去に入らない
        self.assertEqual(list(plan[1]["past"]), [0, 1, 2, 3])
        self.assertEqual(list(plan[1]["eval"]), [5])
        self.assertEqual([sp["period"] for sp in E.forward_plan(ev, min_past=3)], ["2024H1"])
        self.assertEqual(E.forward_plan(ev, min_past=5), [])

    def test_predictions_use_nothing_from_later(self):
        ev = E.synth_events(700, nu=INF, seed=4)
        plan = E.forward_plan(ev, min_past=150)
        self.assertGreater(len(plan), 4)
        kw = dict(nus=(1.0, INF), lam=LAM, eta=ETA, draws=20_000)
        a = E.run_models(ev, plan, **kw)["pred"]
        mid = len(plan) // 2
        early = np.concatenate([sp["eval"] for sp in plan[:mid]])
        cut = np.datetime64(E134.period_start(plan[mid]["period"]), "ns")

        # (1) 後の期間に届いた事象の値動きを全部変えても、前の期間の予測は同じ
        later = ev.tau >= cut
        path = ev.path.copy()
        path[later] = path[later][:, ::-1] / path[later][:, -1:]
        b = E.run_models(E.Events(**{**ev.__dict__, "path": path}), plan, **kw)["pred"]
        np.testing.assert_array_equal(a[:, :, :, early], b[:, :, :, early])
        self.assertFalse(np.array_equal(a[:, :, :, plan[-1]["eval"]], b[:, :, :, plan[-1]["eval"]]))

        # (2) 測る事象の 6本目より後の足を変えても、その事象の到達日・5本後の予測は同じ（10本後の予測は変わる）
        rows = plan[mid]["eval"]
        path = ev.path.copy()
        path[rows, 6:] *= np.linspace(1.0, 1.4, path.shape[1] - 6)[None, :]
        c = E.run_models(E.Events(**{**ev.__dict__, "path": path}), plan, **kw)["pred"]
        np.testing.assert_array_equal(a[:, :2, :, rows], c[:, :2, :, rows])
        self.assertFalse(np.array_equal(a[:, 2, :, rows], c[:, 2, :, rows]))

    def test_base_rates_and_tiers_come_from_the_past(self):
        ev = E.synth_events(400, nu=INF, seed=5)
        plan = E.forward_plan(ev, min_past=100)
        Y, _ = E.outcomes(ev)
        base = E.base_rates(Y, plan)
        tier = E.hold_tiers(ev.s, plan)
        seen = np.zeros(len(ev), dtype=bool)
        for sp in plan:
            np.testing.assert_allclose(base[:, :, sp["eval"][0]], Y[:, :, sp["past"]].mean(axis=2))
            lo, hi = np.quantile(ev.s[sp["past"]], [1 / 3, 2 / 3])
            s = ev.s[sp["eval"]]
            np.testing.assert_array_equal(tier[sp["eval"]], np.where(s <= lo, 0, np.where(s > hi, 2, 1)))
            seen[sp["eval"]] = True
        self.assertTrue(np.isnan(base[:, :, ~seen]).all())
        self.assertTrue((tier[~seen] == -1).all())

    def test_t_arm_takes_the_best_freedom_per_period(self):
        plan = [{"period": "a", "past": np.array([0]), "eval": np.array([1, 2])},
                {"period": "b", "past": np.array([0, 1, 2]), "eval": np.array([3])}]
        pred = np.arange(3 * 1 * 1 * 4, dtype=np.float32).reshape(3, 1, 1, 4)
        models = {"nus": [1.0, 4.0, INF], "pred": pred, "marg": np.array([[-5.0, -1.0], [-2.0, -3.0], [-9.0, -9.0]])}
        arms, picked = E.arm_preds(models, plan)
        self.assertEqual(picked, [4.0, 1.0])
        np.testing.assert_array_equal(arms["cauchy"], pred[0])
        np.testing.assert_array_equal(arms["normal"], pred[2])
        np.testing.assert_array_equal(arms["t"][0, 0, [1, 2, 3]], [pred[1, 0, 0, 1], pred[1, 0, 0, 2], pred[0, 0, 0, 3]])
        self.assertTrue(np.isnan(arms["t"][0, 0, 0]))
        with self.assertRaises(ValueError):
            E.arm_preds({**models, "nus": [2.0, 4.0, INF]}, plan)


class DirectFitTest(unittest.TestCase):
    def test_fit_loc_scale(self):
        rng = np.random.default_rng(6)
        y = 0.5 + 2.0 * rng.standard_t(4.0, size=20000)
        loc, sc, ll4 = E.fit_loc_scale(y, 4.0)
        self.assertAlmostEqual(loc, 0.5, delta=0.06)
        self.assertAlmostEqual(sc, 2.0, delta=0.08)
        self.assertGreater(ll4, E.fit_loc_scale(y, 1.0)[2])                # 本当の自由度のほうが尤度が高い
        self.assertGreater(ll4, E.fit_loc_scale(y, INF)[2])
        loc, sc, _ = E.fit_loc_scale(y, INF)
        self.assertAlmostEqual(loc, float(y.mean()))
        self.assertAlmostEqual(sc, float(y.std()))
        c = 3.0 + 0.7 * rng.standard_cauchy(20000)
        loc, sc, _ = E.fit_loc_scale(c, 1.0)
        self.assertAlmostEqual(loc, 3.0, delta=0.03)
        self.assertAlmostEqual(sc, 0.7, delta=0.03)

    def test_t_cdf(self):
        z = np.linspace(-5, 5, 21)
        np.testing.assert_allclose(E.t_cdf(z, 1.0), stats.cauchy.cdf(z), atol=1e-12)
        np.testing.assert_allclose(E.t_cdf(z, 4.0), stats.t.cdf(z, 4.0), atol=1e-12)
        np.testing.assert_allclose(E.t_cdf(z, INF), ndtr(z), atol=1e-12)


class JudgeTest(unittest.TestCase):
    def test_clustered_mean_by_hand(self):
        m, se = E.clustered_mean([1.0, 2.0, 3.0, 4.0], ["a", "a", "b", "b"])
        self.assertAlmostEqual(m, 2.5)
        self.assertAlmostEqual(se, np.sqrt(8.0) / 4.0)                     # 月ごとの和 −2・+2 → √(4 + 4) ÷ 4
        m, se = E.clustered_mean([1.0, 2.0, 3.0, 4.0], ["a", "b", "c", "d"])
        self.assertAlmostEqual(se, np.sqrt(5.0) / 4.0)                     # 1件ずつなら、ふつうの標準誤差（母分散の形）
        self.assertTrue(np.isnan(E.clustered_mean([], [])[0]))

    def test_auc(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(E.auc(np.array([0.1, 0.2, 0.3, 0.4]), y), 1.0)
        self.assertEqual(E.auc(np.array([0.4, 0.3, 0.2, 0.1]), y), 0.0)
        self.assertEqual(E.auc(np.full(4, 0.3), y), 0.5)
        self.assertTrue(np.isnan(E.auc(np.full(4, 0.3), np.zeros(4))))

    def cell(self, p, freq, n=4000, months=40, base=None):
        y = (np.arange(n) % 1000 < freq * 1000).astype(float)
        month = np.arange(n) % months
        b = np.full(n, y.mean() if base is None else base)
        return E.cell_stats(np.full(n, p), y, b, month)

    def test_cell_gap_rule(self):
        c = self.cell(0.265, 0.25)                                         # ずれ 1.5pt。SE は小さいが 2pt 以内なので通る
        self.assertAlmostEqual(c["gap"], 0.015)
        self.assertLess(E.Z_CELLS * c["gap_se"], E.TOL)
        self.assertTrue(c["ok_gap"])
        self.assertAlmostEqual(c["tol"], E.TOL)
        self.assertFalse(self.cell(0.30, 0.25)["ok_gap"])                  # ずれ 5pt は外れる
        # 件数が少なく SE が大きければ、3.5SE まで許す
        rng = np.random.default_rng(0)
        y = (rng.random(60) < 0.3).astype(float)
        c = E.cell_stats(np.full(60, y.mean() + 0.08), y, np.full(60, y.mean()), np.arange(60))
        self.assertGreater(c["tol"], 0.08)
        self.assertTrue(c["ok_gap"])

    def test_cell_brier_rule(self):
        same = self.cell(0.25, 0.25)
        self.assertAlmostEqual(same["dbrier"], 0.0)
        self.assertTrue(same["ok_brier"])                                  # 基準と同じなら「悪くない」
        rng = np.random.default_rng(1)
        n = 4000
        y = (rng.random(n) < 0.25).astype(float)
        month = np.arange(n) % 40
        base = np.full(n, y.mean())
        good = E.cell_stats(np.where(y == 1, 0.6, 0.15), y, base, month)   # 結果を言い当てる予測
        self.assertLess(good["dbrier"], 0)
        self.assertTrue(good["ok_brier"])
        bad = E.cell_stats(np.where(y == 1, 0.05, 0.4), y, base, month)    # 逆を言う予測
        self.assertGreater(bad["dbrier"], E.Z_CELLS * bad["dbrier_se"])
        self.assertFalse(bad["ok_brier"])

    def test_judge_fit_needs_every_cell(self):
        ok = {"ok_gap": True, "ok_brier": True, "gap": 0.01, "dbrier": -0.001}
        self.assertTrue(E.judge_fit([ok] * 27)["ok"])
        j = E.judge_fit([ok] * 25 + [{**ok, "ok_gap": False, "gap": -0.09}, {**ok, "ok_brier": False}])
        self.assertFalse(j["ok"])
        self.assertEqual((j["n_cells"], j["bad"], j["bad_gap"], j["bad_brier"]), (27, 2, 1, 1))
        self.assertAlmostEqual(j["worst_gap"], 0.09)

    def test_bad_at_counts_cells_per_line(self):
        rng = np.random.default_rng(4)
        n = 600
        month = np.arange(n) % 30
        cells = []
        for shift in (0.0, 0.035, 0.045, 0.06, 0.12):                      # 予測を少しずつ上にずらす
            y = (rng.random(n) < 0.3).astype(float)
            cells.append(E.cell_stats(np.full(n, y.mean() + shift), y, np.full(n, y.mean()), month))
        self.assertEqual(E.bad_at(cells, E.Z_CELLS), E.judge_fit(cells)["bad"])   # 判定の線なら、判定1 の数と同じ
        by = E.bad_by_line(cells)
        self.assertEqual(list(by), [f"{z:g}" for z in E.RULER_LINES])
        counts = list(by.values())
        self.assertEqual(counts, sorted(counts, reverse=True))             # 線を広げるほど、外れるマスは減る
        self.assertEqual(E.bad_at(cells, 0.0), 4)                          # 線が 0 でも、ずれが 2pt 以内のマスは外れない
        self.assertEqual(E.bad_at(cells, 1e9), 0)

    def test_update_rule(self):
        rng = np.random.default_rng(2)
        n = 3000
        y = (rng.random((9, n)) < 0.3)
        month = np.arange(n) % 30
        prior = np.full((9, n), 0.3)
        sharp = np.where(y, 0.5, 0.25)                                     # 更新で結果に近づく
        e = E.update_effect(sharp, prior, y, month)
        self.assertLess(e["diff"], -E.Z * e["se"])
        self.assertEqual(E.judge_update({5: e, 10: e})["reading"], "効く")
        none = E.update_effect(prior, prior, y, month)
        self.assertEqual(none["diff"], 0.0)
        self.assertEqual(E.judge_update({5: e, 10: none})["reading"], "変わらない")   # 片方の時点だけでは「効く」と言わない
        worse = E.update_effect(np.where(y, 0.1, 0.45), prior, y, month)
        self.assertEqual(E.judge_update({5: e, 10: worse})["reading"], "悪くなる")
        self.assertEqual(E.judge_update({})["reading"], "変わらない")

    def hold(self, top_freq, top_mean, bottom_freq=0.10, bottom_mean=0.0, n=1500):
        rng = np.random.default_rng(3)
        tier = np.repeat([0, 1, 2], n)
        month = np.tile(np.arange(30), n // 10)
        y = np.concatenate([rng.random(n) < bottom_freq, rng.random(n) < 0.15, rng.random(n) < top_freq])
        r = np.concatenate([bottom_mean + 0.05 * rng.standard_normal(n), 0.05 * rng.standard_normal(n),
                            top_mean + 0.05 * rng.standard_normal(n)])
        return E.judge_hold(tier, y, r, month)

    def test_hold_readings(self):
        h = self.hold(top_freq=0.25, top_mean=-0.02)
        self.assertEqual((h["a"], h["b"], h["reading"]), (True, True, "材料になる"))
        self.assertEqual((h["freq"]["n1"], h["freq"]["n0"]), (1500, 1500))    # 真ん中の組は比べない
        h = self.hold(top_freq=0.25, top_mean=0.0)
        self.assertEqual((h["a"], h["b"]), (True, False))
        self.assertEqual(h["reading"], "下落の起きやすさは見分けられるが、平均の伸びには差が無い")
        h = self.hold(top_freq=0.25, top_mean=0.02)
        self.assertEqual((h["a"], h["b"], h["b_rev"]), (True, False, True))
        self.assertIn("材料にならない", h["reading"])
        h = self.hold(top_freq=0.10, top_mean=-0.02)                       # 平均が低くても、下落の頻度に差が無ければ
        self.assertEqual((h["a"], h["reading"]), (False, "材料にならない"))

    def test_drift_reading(self):
        self.assertEqual(E.drift_reading(0.01, 0.004), "平均では伸びる")
        self.assertEqual(E.drift_reading(-0.01, 0.004), "平均では下がる")
        self.assertEqual(E.drift_reading(0.005, 0.004), "0 と区別できない")
        self.assertEqual(E.drift_reading(float("inf"), float("nan")), "0 と区別できない")

    def test_hold_table_and_reliability(self):
        r = np.array([[-0.10, -0.05, 0.0, 0.05, 0.10, 0.20]] * 3)
        t = E.hold_table(r, np.arange(6))
        self.assertEqual([row["ahead"] for row in t], list(E.AHEAD))
        self.assertAlmostEqual(t[0]["mean"], r[0].mean())
        self.assertAlmostEqual(t[0]["median"], 0.025)
        self.assertAlmostEqual(t[0]["up5"], 3 / 6)
        self.assertAlmostEqual(t[0]["up10"], 2 / 6)
        self.assertAlmostEqual(t[0]["d0"], 2 / 6)
        self.assertAlmostEqual(t[0]["d5"], 2 / 6)
        self.assertAlmostEqual(t[0]["d10"], 1 / 6)
        self.assertEqual(E.hold_table(np.zeros((3, 0)), np.zeros(0))[0]["n"], 0)
        p = np.linspace(0.01, 0.99, 100)
        bins = E.reliability(p, (p > 0.5).astype(float))
        self.assertEqual([b["n"] for b in bins], [20] * 5)
        self.assertEqual([b["freq"] for b in bins], [0.0, 0.0, 0.5, 1.0, 1.0])

    def test_spread_growth_tells_the_two_worlds_apart(self):
        normal = E.spread_growth(E.synth_events(4000, nu=INF, seed=7, sd_lam=0.0, sd_eta=0.0))
        cauchy = E.spread_growth(E.synth_events(4000, nu=1.0, seed=8, sd_lam=0.0, sd_eta=0.0))
        self.assertAlmostEqual(normal["slope"], 0.5, delta=0.05)           # 分散が有限で独立 → 本数の 0.5乗
        self.assertAlmostEqual(cauchy["slope"], 1.0, delta=0.07)           # 独立なコーシーの和 → 本数の 1乗


class OofMatchTest(unittest.TestCase):
    def test_counts_rows_and_labels(self):
        d = pd.to_datetime(["2024-01-10", "2024-01-11", "2024-01-12", "2024-02-01"])
        cands = pd.DataFrame({"Code": ["1", "2", "3", "4"], "Date": d, "row": [0, 1, 2, 3], "y": [1.0, 0.0, 1.0, 0.0]})
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(E.oof_match(cands, tmp))
            oof = pd.DataFrame({"Code": ["1", "2", "9"], "Date": d[[0, 1, 2]], "score": 0.5, "label": [1.0, 1.0, 0.0]})
            oof.to_parquet(os.path.join(tmp, MA.filename(LS.BASE_MODELS[0], "oof")), index=False)
            m = E.oof_match(cands, tmp)
        # 期間（1月10〜12日）の中で比べる。2月の候補は数えない
        self.assertEqual((m["oof"], m["mine"], m["both"], m["oof_only"], m["mine_only"], m["label_same"]), (3, 3, 2, 1, 1, 1))

    def test_label_day_table_starts_at_bar_20(self):
        post = 111.0 * (1.0 + 0.01 * np.arange(1, 61))
        op, cl = stock(run=(111.0,), post=post)
        panel, _ = panel_of({"1000": (op, cl)})
        t = E.label_day_table(panel, pd.DataFrame({"row": [PRE], "y": [1.0]}))
        px = np.concatenate([[111.0], post])                               # px[m] = 候補の日から 1 + m 本目の終値
        for row, a in zip(t, E.AHEAD):
            self.assertEqual(row["n"], 1)
            self.assertAlmostEqual(row["mean"], px[E.HORIZON - 1 + a] / px[E.HORIZON - 1] - 1.0)
        none = E.label_day_table(panel, pd.DataFrame({"row": [PRE], "y": [0.0]}))
        self.assertEqual(none[0]["n"], 0)                                  # 正例でなければ数えない


class EndToEndTest(unittest.TestCase):
    """型の分かっている世界で一通り回す（粗い格子・自由度 3つ。本番の格子での確かめは --selfcheck）。"""

    @classmethod
    def setUpClass(cls):
        cls.res = {}
        for name, n, kw in (("cauchy", 1500, {"nu": 1.0}), ("t4", 1500, {"nu": 4.0}),
                            ("same", 1500, {"nu": INF, "sd_lam": 0.0, "sd_eta": 0.0}),
                            ("tilt", 3000, {"nu": INF, "tilt": -0.15})):
            ev = E.synth_events(n, seed=1, **kw)
            plan = E.forward_plan(ev, min_past=300)
            cls.res[name] = E.run(ev, plan, nus=(1.0, 4.0, INF), lam=LAM, eta=ETA, draws=200_000)

    def test_cauchy_world(self):
        r = self.res["cauchy"]
        self.assertTrue(r["fit"]["cauchy"]["ok"], r["fit"]["cauchy"])
        self.assertFalse(r["fit"]["normal"]["ok"])
        self.assertEqual(set(r["picked_nu"]), {1.0})
        self.assertTrue(r["fit"]["t"]["ok"])                               # t の型はコーシーを選ぶので、同じ結果
        self.assertAlmostEqual(r["spread"]["slope"], 1.0, delta=0.12)

    def test_t_world(self):
        r = self.res["t4"]
        self.assertFalse(r["fit"]["cauchy"]["ok"])
        self.assertGreater(r["fit"]["cauchy"]["bad_gap"], 9)
        self.assertEqual(set(r["picked_nu"]), {4.0})
        self.assertTrue(r["fit"]["t"]["ok"], r["fit"]["t"])
        self.assertEqual(r["update"]["t"]["reading"], "効く")              # 事象ごとに幅が違う世界 → 足で幅を学ぶと当たる
        for arm in E.ARMS:
            f = r["fit"][arm]
            self.assertEqual(f["bad_at"][f"{E.Z_CELLS:g}"], f["bad"], arm)   # 参考の数え方は、判定の線では判定1 と同じ
        nw = r["narrow"]["t"]
        self.assertEqual(sorted(nw), [5, 10])
        self.assertLess(nw[10]["eta"], nw[5]["eta"])                       # 幅の事後分布は足が増えるほど狭まる
        self.assertLess(nw[5]["eta"], 0.9)
        self.assertGreater(nw[10]["lam"], nw[10]["eta"])                   # 位置（向き）は幅ほどには分からない
        self.assertEqual(len(r["fit"]["t"]["cells"]), 27)
        self.assertEqual(r["n_eval"], sum(p["eval"] for p in r["plan"]))

    def test_world_without_differences_between_events(self):
        r = self.res["same"]
        self.assertTrue(r["fit"]["normal"]["ok"])
        for arm in E.ARMS:
            self.assertNotEqual(r["update"][arm]["reading"], "効く", arm)   # 学ぶものが無ければ、更新は効かない
        self.assertEqual(sorted(r["narrow"]), sorted(E.ARMS))

    def test_world_where_wild_stocks_drift_down(self):
        h = self.res["tilt"]["hold"]
        self.assertEqual((h["a"], h["b"], h["reading"]), (True, True, "材料になる"))
        flat = self.res["same"]["hold"]
        self.assertTrue(flat["a"])                                         # 荒い銘柄ほど下落は起きやすい（当たり前）
        self.assertFalse(flat["b"])                                        # が、平均の伸びは同じ

    def test_report_has_no_stock_codes_and_json_is_plain(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            E.report(self.res["t4"])
        out = buf.getvalue()
        self.assertIsNone(re.search(r"S\d{4}", out))
        for word in ("判定1", "判定2", "判定3", "まとめ", "コーシー", "t 分布", "正規", "事後分布の狭まり方",
                     "線を変えたときの外れたマスの数"):
            self.assertIn(word, out)
        text = json.dumps(E134._plain(self.res["t4"]), ensure_ascii=False)
        self.assertIsNone(re.search(r"S\d{4}", text))
        buf = io.StringIO()
        with redirect_stdout(buf):
            E.report(self.res["cauchy"])                                   # 平均が溢れる世界でも、表示は止まらない
        self.assertIn("まとめ", buf.getvalue())

    def test_ruler_counts_chance_misses_per_line(self):
        one = E._ruler_one((INF, 5, 600, 150))
        self.assertEqual(set(one), {"n_eval", "z_gap", "z_brier", "max_gap"})
        self.assertGreater(one["n_eval"], 100)
        self.assertTrue(np.isfinite([one["z_gap"], one["z_brier"], one["max_gap"]]).all())
        if one["max_gap"] <= E.TOL:
            self.assertEqual(one["z_gap"], 0.0)                            # ずれが 2pt 以内のマスは、SE が小さくても数えない
        worlds = E.RULER_WORLDS
        E.RULER_WORLDS = tuple(w for w in worlds if w[1] in (1.0, INF))     # 式で書ける2つの世界だけ（速さのため）
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                out = E.ruler(2, workers=1, sizes=((600, 150),), seed=5)
        finally:
            E.RULER_WORLDS = worlds
        self.assertEqual(len(out), 2)
        for row in out.values():
            self.assertEqual(row["reps"], 2)
            self.assertEqual(list(row["fails"]), [f"{z:g}" for z in E.RULER_LINES])
            f = list(row["fails"].values())
            self.assertEqual(f, sorted(f, reverse=True))                   # 線を広げるほど、外れる回数は減る
            self.assertLessEqual(f[0], 2)
        self.assertIsNone(re.search(r"S\d{4}", buf.getvalue()))

    def test_population_report(self):
        ev = E.synth_events(300, nu=INF, seed=9)
        counts = {"candidates": 1000, "reached": 320, "positives": 200, "positives_reached": 200, "short": 5, "gap": 10,
                  "thin": 5, "events": 300, "floored": 0}
        buf = io.StringIO()
        with redirect_stdout(buf):
            E.report_population(None, None, counts, ev, E.forward_plan(ev, min_past=100))
        out = buf.getvalue()
        self.assertIsNone(re.search(r"S\d{4}", out))
        self.assertIn("測る事象: 300件", out)
        self.assertIn("前向きの期間", out)


def reshaped(ev, shape):
    """到達後 k 本目の足を shape[k] 倍にした事象（作りものの世界に「到達直後の足が大きい」形を入れる）。"""
    u = ev.u * np.asarray(shape, dtype=float)[None, :]
    path = np.exp(np.concatenate([np.zeros((len(ev), 1)), np.cumsum(u * ev.s[:, None], axis=1)], axis=1))
    fields = {f: getattr(ev, f) for f in ev.__dataclass_fields__}
    fields["path"] = path
    return E.Events(**fields)


class AfterTest(unittest.TestCase):
    """結果を見た後に足した集計（--after。判定に使わない）。"""

    SHAPE = 0.9 + 0.5 * np.exp(-np.arange(1, E.POST + 1) / 4.0)            # 1本目 1.29 → 30本目 0.90

    def test_half_iqr(self):
        self.assertAlmostEqual(E.half_iqr(np.array([0.0, 1.0, 2.0, 3.0, 4.0])), 1.0)
        self.assertAlmostEqual(E.half_iqr(np.random.default_rng(0).standard_normal(200_000)), 0.6745, delta=0.01)

    def test_width_by_bar_follows_the_shape(self):
        ev = E.synth_events(4000, nu=INF, seed=3, sd_lam=0.0, sd_eta=0.0)
        flat = E.width_by_bar(ev)
        self.assertEqual([(r["first"], r["last"]) for r in flat], list(E.AFTER_BANDS))
        self.assertEqual((flat[0]["first"], flat[-1]["last"]), (1, E.POST))
        covered = [k for a, b in E.AFTER_BANDS for k in range(a, b + 1)]
        self.assertEqual(covered, list(range(1, E.POST + 1)))              # 帯は 1〜30本目を重なりなく覆う
        for r in flat:
            self.assertAlmostEqual(r["over_s"], 0.6745, delta=0.05)        # 同じ分布の世界では、どの帯も同じ大きさ
            self.assertLess(r["pct"], r["over_s"] * 0.03)                  # 値動きそのもの = ŝ（1% 前後）を掛けた大きさ
        bent = E.width_by_bar(reshaped(ev, self.SHAPE))
        self.assertAlmostEqual(bent[0]["over_s"] / flat[0]["over_s"], self.SHAPE[0], places=6)
        self.assertGreater(bent[0]["over_s"], bent[-1]["over_s"] * 1.3)

    def test_width_by_tier(self):
        ev = E.synth_events(3000, nu=INF, seed=4, sd_lam=0.0, sd_eta=0.0)
        t = E.width_by_tier(ev)
        self.assertEqual([r["tier"] for r in t], [0, 1, 2])
        self.assertEqual(sum(r["n"] for r in t), len(ev))
        self.assertLess(t[0]["s_median"], t[1]["s_median"])
        self.assertLess(t[1]["s_median"], t[2]["s_median"])
        for r in t:
            self.assertEqual([(b["first"], b["last"]) for b in r["bands"]], list(E.AFTER_TIER_BANDS))
            for b in r["bands"]:
                self.assertAlmostEqual(b["over_s"], 0.6745, delta=0.06)    # 幅が ŝ に比例する世界では、倍率は3つとも同じ
        self.assertGreater(t[2]["bands"][0]["pct"], t[0]["bands"][0]["pct"] * 1.5)   # 値動きそのものは荒い銘柄のほうが大きい

    def test_direction_after(self):
        d = E.direction_after(E.synth_events(6000, nu=INF, seed=5, sd_lam=0.0, sd_eta=0.0))
        self.assertEqual(d["n_down"] + d["n_up"], 6000)
        self.assertEqual([s["ahead"] for s in d["spans"]], [5, 20])
        for s in d["spans"]:                                               # 足が互いに無関係なら、前の向きは次の向きを教えない
            self.assertAlmostEqual(s["fall_after_down"], s["fall_after_up"], delta=0.05)
        self.assertAlmostEqual(d["rank_corr"], 0.0, delta=0.05)
        pers = E.direction_after(E.synth_events(6000, nu=INF, seed=5, sd_lam=1.0, sd_eta=0.0))
        self.assertGreater(pers["spans"][0]["fall_after_down"], pers["spans"][0]["fall_after_up"] + 0.2)   # 事象ごとに向きが違えば続く
        self.assertGreater(pers["rank_corr"], 0.3)
        ev, _, _ = events_of({"1000": stock(post=111.0 * np.cumprod(np.r_[np.full(5, 0.99), np.full(25, 1.01)]))})
        self.assertEqual(len(ev), 1)
        one = E.direction_after(ev)                                        # 手で: 5本下げて、その後は上げ続ける
        self.assertEqual((one["n_down"], one["n_up"]), (1, 0))
        self.assertEqual(one["spans"][0]["fall_after_down"], 0.0)
        self.assertAlmostEqual(one["spans"][0]["mean_after_down"], 1.01 ** 5 - 1.0)
        self.assertAlmostEqual(one["spans"][1]["mean_after_down"], 1.01 ** 20 - 1.0)
        self.assertTrue(np.isnan(one["spans"][0]["mean_after_up"]))

    def test_hold_by_prob(self):
        """下落確率の3等分は、決める時点ごとに「その時点の確率」と「その時点からの値動き」で比べる。"""
        ev = E.synth_events(1500, nu=INF, seed=13, mu_eta=0.8)
        plan = E.forward_plan(ev, min_past=300)
        h = E.hold_by_prob(ev, plan, LAM, ETA)
        self.assertEqual(sorted(h), list(E.STEPS))
        rows = np.sort(np.concatenate([sp["eval"] for sp in plan]))
        pred = E.run_models(ev, plan, nus=(INF,), lam=LAM, eta=ETA)["pred"][0]
        Y, R = E.outcomes(ev)
        ki, ni = E.CELLS.index(E.KEY), E.AHEAD.index(E.KEY[0])
        for ji, j in enumerate(E.STEPS):
            p = pred[ji, ki, rows].astype(float)
            lo, hi = np.quantile(p, [1 / 3, 2 / 3])
            top, low = p > hi, p <= lo
            self.assertEqual((h[j]["freq"]["n1"], h[j]["freq"]["n0"]), (int(top.sum()), int(low.sum())))
            self.assertAlmostEqual(h[j]["freq"]["m1"], Y[ji, ki, rows][top].mean())
            self.assertAlmostEqual(h[j]["mean"]["m0"], R[ji, ni, rows][low].mean())
            self.assertAlmostEqual(h[j]["pred"][2], p[top].mean())
            self.assertLess(h[j]["pred"][0], h[j]["pred"][1])
            self.assertLess(h[j]["pred"][1], h[j]["pred"][2])
            self.assertEqual([len(t) for t in h[j]["tiers"]], [len(E.AHEAD)] * 3)
            self.assertEqual(sum(t[0]["n"] for t in h[j]["tiers"]), len(rows))
            self.assertTrue(h[j]["a"], j)                                  # 確率が高い組のほうが、実際に下落が多い
            self.assertFalse(h[j]["b"], j)                                 # 伸びに差を仕込んでいない世界なので、平均は同じ

    def test_by_year(self):
        ev = E.synth_events(2000, nu=INF, seed=6)
        rows = E.by_year(ev)
        self.assertEqual(sum(r["n"] for r in rows), len(ev))
        self.assertEqual([r["year"] for r in rows], sorted(r["year"] for r in rows))
        self.assertEqual(rows[0]["year"], 2018)
        Y, R = E.outcomes(ev)
        w = np.array([r["n"] for r in rows], dtype=float)
        self.assertAlmostEqual(np.average([r["freq"] for r in rows], weights=w), Y[0, E.CELLS.index(E.KEY)].mean())
        self.assertAlmostEqual(np.average([r["mean"] for r in rows], weights=w), R[0, E.AHEAD.index(E.KEY[0])].mean())

    def test_base_gap_by_hand(self):
        ev = E.synth_events(1500, nu=INF, seed=7)
        plan = E.forward_plan(ev, min_past=300)
        g = E.base_gap(ev, plan)
        self.assertEqual(len(g["cells"]), 27)
        self.assertEqual([(c["step"], c["ahead"], c["drop"]) for c in g["cells"][:4]],
                         [(0, 5, 0.0), (0, 5, 0.05), (0, 5, 0.10), (0, 10, 0.0)])
        Y, _ = E.outcomes(ev)
        base = E.base_rates(Y, plan)
        rows = np.concatenate([sp["eval"] for sp in plan])
        self.assertAlmostEqual(g["cells"][0]["gap"], (base[0, 0, rows] - Y[0, 0, rows]).mean())
        self.assertAlmostEqual(g["cells"][-1]["gap"], (base[2, 8, rows] - Y[2, 8, rows]).mean())
        self.assertEqual(g["bad"], sum(abs(c["gap"]) > max(E.Z_CELLS * c["gap_se"], E.TOL) for c in g["cells"]))
        self.assertEqual(g["periods"], len(plan))
        ki = E.CELLS.index(E.KEY)
        for ji, j in enumerate(E.STEPS):
            d = [base[ji, ki, sp["eval"]].mean() - Y[ji, ki, sp["eval"]].mean() for sp in plan]
            self.assertEqual(g["higher"][j], sum(v > 0 for v in d))
            self.assertAlmostEqual(g["period_gap"][j][0], min(d))
            self.assertAlmostEqual(g["period_gap"][j][1], max(d))

    def test_width_shape_and_smooth(self):
        ev = reshaped(E.synth_events(6000, nu=INF, seed=8, sd_lam=0.0, sd_eta=0.0), self.SHAPE)
        want = self.SHAPE / self.SHAPE.mean()
        shape = E.width_shape(ev.u)
        self.assertAlmostEqual(shape.mean(), 1.0)
        np.testing.assert_allclose(shape, want, atol=0.08)
        smooth, coef = E.smooth_shape(shape)
        self.assertAlmostEqual(smooth.mean(), 1.0)
        np.testing.assert_allclose(smooth, want, atol=0.03)
        self.assertEqual(sorted(coef), ["a", "b", "c"])
        self.assertAlmostEqual(coef["c"], 4.0, delta=1.0)
        exact, coef = E.smooth_shape(want)                                 # 形そのものを渡せば、そのまま戻る
        np.testing.assert_allclose(exact, want, atol=1e-9)
        self.assertEqual(coef["c"], 4.0)

    def test_loglik_shaped(self):
        u = np.random.default_rng(9).standard_normal((40, E.POST)) * 2.0
        a = E.loglik(u, INF, LAM, ETA)
        b = E.loglik_shaped(u, np.ones(E.POST), LAM, ETA)
        self.assertEqual(sorted(b), [5, 10, E.POST])
        for c in b:                                                        # 形が全部 1 なら、正規の型の対数尤度と同じ
            np.testing.assert_allclose(b[c], a[c], rtol=2e-5, atol=2e-4)
        lam, eta = np.array([-0.5, 0.0, 0.5]), np.array([-0.3, 0.4])
        lam_g, eta_g = E.grid_axes(lam, eta)
        ll = E.loglik_shaped(u[:4], self.SHAPE, lam, eta, counts=(2, 6), chunk=3)
        for c in (2, 6):                                                   # 手で: k 本目の幅は e^η × 形
            want = np.zeros((4, 6))
            for g in range(6):
                want[:, g] = stats.norm.logpdf(u[:4, :c], loc=lam_g[g], scale=np.exp(eta_g[g]) * self.SHAPE[:c]).sum(axis=1)
            np.testing.assert_allclose(ll[c], want, rtol=2e-5, atol=2e-5)
        with self.assertRaises(ValueError):
            E.loglik_shaped(u, np.ones(4), lam, eta, counts=(5,))

    def test_same_events_sees_the_shape(self):
        """到達直後の足が大きい世界では、形を入れない型は更新後に出しすぎ、形を入れると消える（109-1 の読み方の確かめ）。"""
        ev = reshaped(E.synth_events(3000, nu=INF, seed=10, mu_eta=0.8), self.SHAPE)
        flat = E.same_events(ev, INF, None, LAM, ETA)
        bent = E.same_events(ev, INF, E.width_shape(ev.u), LAM, ETA)
        self.assertEqual((flat["shaped"], bent["shaped"], flat["n"]), (False, True, 3000))
        self.assertEqual(len(flat["cells"]), 27)
        f, b = E.gap_summary(flat["cells"]), E.gap_summary(bent["cells"])
        self.assertEqual(sorted(f), list(E.STEPS))
        self.assertLess(f[0]["mean"], -0.007)        # 到達日: 事前分布の幅は 30本の平均なので、大きい最初の足を小さく見る
        self.assertGreater(f[5]["mean"], 0.012)      # 5本後: 大きい最初の足で幅を学ぶので、おさまった後の足を大きく見る
        self.assertGreater(f[10]["mean"], 0.012)
        for j in E.STEPS:
            self.assertLess(abs(b[j]["mean"]), 0.012, j)
            self.assertLess(abs(b[j]["mean"]), abs(f[j]["mean"]), j)
        self.assertGreater(bent["marg"], flat["marg"])
        cells = [{"step": 0, "drop": 0.0, "gap": 9.0}, {"step": 0, "drop": 0.05, "gap": 0.01}, {"step": 0, "drop": 0.1, "gap": 0.03},
                 {"step": 5, "drop": 0.05, "gap": -0.02}]
        s = E.gap_summary(cells)                                           # 下落の線が 0 のマスは入れない
        self.assertEqual((s[0]["min"], s[0]["max"], s[5]["mean"]), (0.01, 0.03, -0.02))
        self.assertAlmostEqual(s[0]["mean"], 0.02)
        with self.assertRaises(ValueError):
            E.same_events(ev, 4.0, np.ones(E.POST), LAM, ETA)

    def test_same_events_without_a_shape_matches_the_forward_machinery(self):
        ev = E.synth_events(600, nu=INF, seed=12, mu_eta=0.8)
        r = E.same_events(ev, INF, None, LAM, ETA)
        ll = E.loglik(ev.u, INF, LAM, ETA)
        theta, marg, _ = E.fit_prior(ll[E.POST], LAM, ETA)
        np.testing.assert_allclose(r["theta"], theta)
        self.assertAlmostEqual(r["marg"], marg)
        lam_g, eta_g = E.grid_axes(LAM, ETA)
        post = E.posterior(E.prior_weights(theta, LAM, ETA), ll[5])
        p = E.predict(post, ev.s, INF, 10, 0.05, E.SumCdf(), lam_g, np.exp(eta_g))
        Y, _ = E.outcomes(ev)
        cell = [c for c in r["cells"] if (c["step"], c["ahead"], c["drop"]) == (5, 10, 0.05)][0]
        self.assertAlmostEqual(cell["pred"], p.mean())
        self.assertAlmostEqual(cell["gap"], p.mean() - Y[1, E.CELLS.index((10, 0.05))].mean())

    def test_after_runs_and_reports_only_aggregates(self):
        ev = E.synth_events(1200, nu=INF, seed=11, mu_eta=0.8)
        res = E.after(ev, E.forward_plan(ev, min_past=300), lam=LAM, eta=ETA, draws=100_000, nus=(INF,))
        self.assertEqual([(r["form"], r["shaped"]) for r in res["same_events"]],
                         [("flat", False), ("by_bar", True), ("smooth", True)])
        self.assertEqual(len(res["shape"]["by_bar"]), E.POST)
        self.assertEqual(sorted(res["hold_by_prob"]), list(E.STEPS))
        buf = io.StringIO()
        with redirect_stdout(buf):
            E.report_after(res)
        out = buf.getvalue()
        self.assertIsNone(re.search(r"S\d{4}", out))
        for word in ("結果を見た後に足した集計", "到達後の日足の大きさ", "ŝ の3等分ごと", "向き", "到達日の年ごと", "基準（過去の頻度）",
                     "同じ事象で事前分布を決めて", "形を入れる（なめらかな形）", "下落確率（正規の型・前向き"):
            self.assertIn(word, out)
        text = json.dumps(E134._plain(res), ensure_ascii=False)
        self.assertIsNone(re.search(r"S\d{4}", text))
        json.loads(text)


if __name__ == "__main__":
    unittest.main()
