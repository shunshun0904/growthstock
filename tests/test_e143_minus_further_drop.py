#!/usr/bin/env python3
"""
実験143（research/exp/e143_minus_further_drop.py。含み損で引けた日に、日足で更新した荒さ（ベイズ推定）は、買う前の荒さより、
この先さらに 10% 以上下げる日を見分けるか）の部品。データには触らない（手で作った取引の表・日足と、作りものの世界で確かめる）。

- 決めたこと: この先さらに下げる線・判定の対象（候補の全部）・点の並び（更新した荒さが判定する点、買う前の荒さが判定の相手、
  四分位の荒さ・含み損の深さ・残りの日数が読み、買ってからだけの荒さ・重さ 20本の更新が参考）・判定の線・引き直しの数と種・
  物差しの確かめの世界と線
- 買う前の 2乗の平均: ŝ と同じ窓・同じ日足。手の計算と合う・選定日より後の値は使わない・実データの入口で ŝ と同じ日足から測る
- 点: 更新した荒さ・買う前の荒さ・参考の点が手の計算と合う。k日目の点は k日目の引けまでの値だけで決まる
- 答え: この先さらに下げた（売る日の値 ÷ k日目の終値 ≤ 0.9）・その日の終値より上で終わった・まだ一度も含み益で引けていない
- 対象・期間: 候補の全部 = 前の期間 ∪ 後の期間。惜しい帯以上は、前の期間は実験142、後の期間は実験141 と同じ
- 判定: 更新した荒さ − 買う前の荒さ が 2倍を超えて正なら「当たる」、負なら「負ける」、ちょうど 2倍は超えたと数えない、
  30件に満たなければ「判定できない」
- 集計: 順位の当たり具合が総当たりの数え方と合う・差は 更新した荒さ − 相手・取引の単位は含み損で引けた最初の日・警告の出た
  取引の数え上げ
- 作りものの世界: 同じ乱数で同じ世界・買う前の 60本から測った ŝ が本当の幅に近い・期間の名前
- 一通り・本番の入口: 件数だけでは何も書かない。本番は集計を書き、2回目は回さない（実データの成績は 1回だけ）
- 物差しの確かめと部品の確かめが回る

  python3 -m unittest tests.test_e143_minus_further_drop
"""
import functools
import io
import json
import os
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

import e134_cluster_candidates as E134  # noqa: E402
import e135_cluster_exit as E135  # noqa: E402
import e138_exit_before_reach as E8  # noqa: E402
import e141_big_loss_risk as E1  # noqa: E402
import e142_formula_early as E2  # noqa: E402
import e143_minus_further_drop as M  # noqa: E402

HOLD = M.HOLD
ALL_SET, NEAR_SET = E135.SET_ALL, E135.SET_NEAR
SYNTH_KW = dict(near=0.3, passed=0.08, min_past=300, start="2023-01-02", end="2024-12-31")


def trades(gain, hit_day=None, wait=None, month=None, period="", s=0.02, c0=100.0):
    """
    手で作る取引の表。gain = (行, HOLD − 1) の終値の含み益（%）。買値は 100、選定日の終値は c0。20日目の終値は 19日目と同じ。
    wait = 今の売り方の最終損益（無ければ 0）。
    """
    gain = np.asarray(gain, dtype=float)
    n = len(gain)
    C = np.column_stack([np.full(n, c0), 100.0 * (1.0 + gain / 100.0), 100.0 * (1.0 + gain[:, -1] / 100.0)])
    R = np.zeros((n, HOLD))
    if wait is not None:
        R[:, 0] = wait
    return E8.Trades(C=C, H=C[:, 1:].copy(), entry=np.full(n, 100.0),
                     s=np.full(n, s) if np.isscalar(s) else np.asarray(s, dtype=float), R=R,
                     hit_day=np.full(n, HOLD + 1, dtype=np.int64) if hit_day is None else np.asarray(hit_day, dtype=np.int64),
                     month=np.full(n, 24257) if month is None else np.asarray(month),
                     period=np.full(n, period, dtype=object) if isinstance(period, str) else np.asarray(period, dtype=object))


def brute_auc(s, y):
    s, y = np.asarray(s, dtype=float), np.asarray(y, dtype=bool)
    a, b = s[y][:, None], s[~y][None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())


@functools.lru_cache(maxsize=None)
def world(seed=3, n=1500, which=1):
    return M.world(n, seed, **M.RULER_WORLDS[which][1])


@functools.lru_cache(maxsize=None)
def result():
    T, sets, per, rms, npre = world()
    return M.run(T, sets, per, rms, npre, reps=40)


class TestDecided(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(M.DROP, -10.0)
        self.assertEqual(M.DROPS, (("drop10", -10.0), ("drop5", -5.0), ("drop15", -15.0)))
        self.assertEqual((M.HOLD, M.LIMIT), (20, 10.0))
        self.assertEqual(M.JUDGED, ALL_SET)
        self.assertEqual(M.PERIODS, ("前の期間", "後の期間"))
        self.assertEqual((M.MAIN, M.RIVAL, M.READS, M.REFS), ("upd", "pre", ("rough", "depth", "days"), ("post", "upd20")))
        self.assertEqual([k for k, _ in M.SCORES], ["upd", "pre", "rough", "depth", "days", "post", "upd20"])
        self.assertEqual((M.Z, M.MIN_EVENTS, M.N_BOOT, M.BOOT_SEED), (2.0, 30, 2000, 143))
        self.assertEqual(M.SHARES, (0.10, 0.25, 0.50))
        self.assertEqual(M.WARN_SHARES, (0.10, 0.25))
        self.assertEqual(M.WARN_SCORES, ("upd", "pre", "depth"))
        self.assertEqual(M.PRIOR_REF, 20)
        self.assertEqual((M.SCALE_BARS, M.SCALE_MIN, M.SCALE_FLOOR), (60, 40, 0.0025))
        self.assertEqual(set(M.TEXTS.values()), {"買う前の荒さより当たる", "買う前の荒さに負ける", "買う前の荒さより当たるとは言えない"})

    def test_ruler_decided(self):
        self.assertEqual((M.WORLD_N, M.WORLD_START, M.WORLD_END, M.WORLD_SPLIT), (16607, "2021-05-06", "2026-10-30", "2023-07"))
        self.assertEqual(M.RULER_WORLDS, E2.RULER_WORLDS)          # 値動きの作りは実験142 の物差しの世界と同じ
        self.assertEqual(M.RULER_LINE_WORLDS, (0, 1))
        self.assertEqual((M.RULER_SE_RATIO, M.RULER_FALSE, M.RULER_BOOT, M.RULER_SEED), (0.9, 10.0, 400, 1_430_000))
        self.assertEqual(M.RULER_SCORES, ("upd", "pre", "rough", "depth", "days"))


class TestRms(unittest.TestCase):
    def test_by_hand(self):
        days = pd.bdate_range("2024-01-04", periods=70)
        close = 100.0 * np.exp(np.cumsum(np.r_[0.0, 0.01 * np.sin(np.arange(1, 70))]))
        bars = pd.DataFrame({"Code": "A", "Date": days, "AdjC": close})
        keys = pd.DataFrame({"Code": ["A", "A", "A", "B"], "Date": [days[65], days[30], days[50], days[65]]})
        rms, cnt = M.rms_at(keys, bars)
        lr = np.diff(np.log(close))
        self.assertAlmostEqual(rms[0], np.sqrt(np.mean(lr[5:65] ** 2)))      # 選定日までの 60本
        self.assertEqual(cnt[0], 60)
        self.assertTrue(np.isnan(rms[1]))                                    # 30本しかない
        self.assertEqual(cnt[1], 0)
        self.assertAlmostEqual(rms[2], np.sqrt(np.mean(lr[:50] ** 2)))      # 50本（40本以上）
        self.assertEqual(cnt[2], 50)
        self.assertTrue(np.isnan(rms[3]))                                    # 日足の無い銘柄
        s, _ = E8.scale_at(keys, bars)
        self.assertTrue(np.array_equal(np.isfinite(rms), np.isfinite(s)))

    def test_floor_and_future(self):
        days = pd.bdate_range("2024-01-04", periods=80)
        bars = pd.DataFrame({"Code": "A", "Date": days, "AdjC": 100.0 + 1e-6 * np.arange(80)})
        keys = pd.DataFrame({"Code": ["A"], "Date": [days[70]]})
        self.assertEqual(M.rms_at(keys, bars)[0][0], M.SCALE_FLOOR)
        bars2 = bars.copy()
        bars2.loc[bars2["Date"] > days[70], "AdjC"] = 1.0
        self.assertEqual(M.rms_at(keys, bars2)[0][0], M.rms_at(keys, bars)[0][0])

    def test_load_real_measures_from_the_same_bars(self):
        bars, keys = M.toy_bars()
        orig = E8.scale_at

        def fake(data_dir):
            s, _ = E8.scale_at(keys, bars)
            return trades(np.zeros((len(keys), HOLD - 1)), s=s), [], {}, {"x": 1}

        with mock.patch.object(E8, "load_real", fake):
            T, plan, sets, info, rms, npre = M.load_real("unused")
        want, cnt = M.rms_at(keys, bars)
        self.assertTrue(np.array_equal(rms, want, equal_nan=True))
        self.assertTrue(np.array_equal(npre, cnt))
        self.assertTrue(np.array_equal(T.s, orig(keys, bars)[0], equal_nan=True))     # ŝ の測り方は変えない
        self.assertIs(E8.scale_at, orig)

        def broken(data_dir):
            E8.scale_at(keys, bars)
            raise RuntimeError("x")

        with mock.patch.object(E8, "load_real", broken):
            with self.assertRaises(RuntimeError):
                M.load_real("unused")
        self.assertIs(E8.scale_at, orig)


class TestScores(unittest.TestCase):
    def test_by_hand(self):
        g = np.zeros((2, HOLD - 1))
        g[0, :3] = [-5.0, -3.0, 2.0]
        g[1, :2] = [1.0, -4.0]
        T = trades(g, s=np.array([0.02, 0.03]), c0=98.0)
        rms, npre = np.array([0.025, 0.01]), np.array([60, 45])
        sc = M.score_tables(T, rms, npre)
        r = np.diff(np.log(T.C), axis=1)
        self.assertAlmostEqual(r[0, 0], np.log(95.0 / 98.0))                 # 1日目は選定日の終値から
        k = 2
        sq = r[0, 0] ** 2 + r[0, 1] ** 2
        left = np.sqrt(HOLD - k)
        self.assertAlmostEqual(sc["upd"][0, k - 1], np.sqrt((60 * 0.025 ** 2 + sq) / (60 + k)) * left)
        self.assertAlmostEqual(sc["pre"][0, k - 1], 0.025 * left)
        self.assertAlmostEqual(sc["rough"][0, k - 1], 0.02 * left)
        self.assertAlmostEqual(sc["depth"][0, k - 1], 3.0)
        self.assertAlmostEqual(sc["days"][0, k - 1], HOLD - k)
        self.assertAlmostEqual(sc["post"][0, k - 1], np.sqrt(sq / k) * left)
        self.assertAlmostEqual(sc["upd20"][0, k - 1], np.sqrt((20 * 0.025 ** 2 + sq) / (20 + k)) * left)
        # 事前の重さは取引ごとの本数（2行目は 45本）
        sq1 = r[1, 0] ** 2 + r[1, 1] ** 2
        self.assertAlmostEqual(sc["upd"][1, k - 1], np.sqrt((45 * 0.01 ** 2 + sq1) / (45 + k)) * left)
        self.assertEqual(sc["days"][0].tolist(), [float(HOLD - j) for j in range(1, HOLD)])
        for name in ("upd", "pre", "rough", "depth", "days", "post", "upd20"):
            self.assertEqual(sc[name].shape, (2, HOLD - 1))

    def test_updated_moves_toward_the_days(self):
        rms = np.array([0.02])
        sq = np.cumsum(np.full((1, HOLD - 1), 0.06 ** 2), axis=1)           # 買ってから毎日 6% ずつ動く
        u = M.updated(rms, np.array([60]), sq)[0]
        self.assertTrue((np.diff(u) > 0).all())                               # 日を追うごとに、買ってからの荒さに寄る
        self.assertTrue((u > 0.02).all() and (u < 0.06).all())
        self.assertAlmostEqual(M.updated(rms, np.array([60]), np.zeros((1, HOLD - 1)))[0, 0], 0.02 * np.sqrt(60 / 61))
        self.assertTrue(np.allclose(M.updated(rms, np.array([60]), sq, 60), u))

    def test_only_up_to_day_k(self):
        T, _, _, rms, npre = world()
        sc = M.score_tables(T, rms, npre)
        C2 = T.C.copy()
        C2[:, 12:] *= 1.7
        T2 = E8.Trades(C=C2, H=T.H, entry=T.entry, s=T.s, R=T.R, hit_day=T.hit_day, month=T.month, period=T.period)
        sc2 = M.score_tables(T2, rms, npre)
        for name in sc:
            self.assertTrue(np.allclose(sc[name][:, :11], sc2[name][:, :11]), name)


class TestTargets(unittest.TestCase):
    def setUp(self):
        g = np.full((4, HOLD - 1), -5.0)
        g[2] = -2.0
        g[3, 0], g[3, 1:] = 2.0, -4.0
        self.T = trades(g, hit_day=[HOLD + 1, HOLD + 1, 12, HOLD + 1], wait=[-20.0, -12.0, 10.0, -1.0])

    def test_drop(self):
        T = self.T
        y = M.drop_of(T)
        self.assertTrue(y[0].all())                         # 0.80 ÷ 0.95 = 0.842 ≤ 0.9
        self.assertFalse(y[1].any())                        # 0.88 ÷ 0.95 = 0.926
        self.assertFalse(y[2].any())                        # 指値に届いた
        self.assertTrue(M.drop_of(T, -5.0)[1].all())        # 0.926 ≤ 0.95
        self.assertTrue(M.drop_of(T, -15.0)[0].all())       # 0.842 ≤ 0.85
        self.assertFalse(M.drop_of(T, -20.0)[0].any())      # 0.842 > 0.80
        self.assertAlmostEqual(M.end_move(T)[0, 3], np.log(0.80 / 0.95))

    def test_recover(self):
        rec = M.recover_of(self.T)
        self.assertFalse(rec[0].any() or rec[1].any())
        self.assertTrue(rec[2].all())
        self.assertTrue(rec[3, 1:].all())                    # 0.99 ÷ 0.96
        self.assertFalse(rec[3, 0])                          # 0.99 ÷ 1.02

    def test_never_plus(self):
        T = self.T
        minus, never = E1.minus_table(T), M.never_plus_table(T)
        self.assertTrue(never[0].all() and never[1].all())
        self.assertEqual(int(minus[2].sum()), 11)             # 12日目に届いた（11日目までが場面）
        self.assertTrue(np.array_equal(never[2], minus[2]))
        self.assertTrue(minus[3, 1:].all())
        self.assertFalse(never[3].any())                      # 1日目に含み益で引けた


class TestSets(unittest.TestCase):
    def test_by_hand(self):
        T = trades(np.ones((7, HOLD - 1)), month=[24257, 24258, 24259, 24283, 24284, 24285, 24286],
                   period=["", "", "", "P1", "P1", "P2", ""])
        plan = [{"period": "P1", "past": np.array([0, 1, 2]), "eval": np.array([3, 4]), "past_set": np.array([0, 2])},
                {"period": "P2", "past": np.array([0, 1, 2, 3, 4]), "eval": np.array([5]), "past_set": np.array([2, 3])}]
        ctx_sets = {ALL_SET: np.array([0, 0, 0, 1, 1, 1, 0], dtype=bool), NEAR_SET: np.array([0, 1, 0, 1, 0, 0, 1], dtype=bool)}
        S, per, split = M.all_sets(T, plan, ctx_sets)
        self.assertEqual(S[ALL_SET].tolist(), [True, True, True, True, True, True, False])
        self.assertEqual(S[NEAR_SET].tolist(), [True, False, True, True, False, False, False])
        self.assertEqual(per.tolist(), ["前の期間"] * 3 + ["後の期間"] * 3 + [""])
        self.assertEqual((split["early"], split["forward"], split["later"], split["later_period"]), (3, 3, 1, 3))
        self.assertTrue(split["later_is_forward"])
        bad = [dict(plan[0], eval=np.array([1, 3]))]
        with self.assertRaises(ValueError):
            M.all_sets(T, bad, ctx_sets)

    def test_synth_world(self):
        T, plan, sets = E8.synth_world(2500, 3, **SYNTH_KW)
        S, per, split = M.all_sets(T, plan, sets)
        early, _ = E2.early_split(T)
        fwd = np.asarray(T.period) != ""
        self.assertTrue(np.array_equal(S[ALL_SET], early | fwd))
        self.assertTrue(split["later_is_forward"])
        es = E2.early_sets(T, plan)
        self.assertTrue(np.array_equal(S[NEAR_SET], es[NEAR_SET] | (sets[NEAR_SET] & fwd)))
        self.assertFalse((S[NEAR_SET] & ~S[ALL_SET]).any())


class TestJudge(unittest.TestCase):
    @staticmethod
    def blk(z, ev=40):
        return {"event_trades": ev, "diff": {"pre": {"z": z}, "depth": {"z": -9.0}, "rough": {"z": 9.0}}}

    def test_lines(self):
        self.assertEqual(M.judge(self.blk(2.01))["text"], "買う前の荒さより当たる")
        self.assertTrue(M.judge(self.blk(2.01))["ok"])
        self.assertEqual(M.judge(self.blk(-2.01))["text"], "買う前の荒さに負ける")
        self.assertTrue(M.judge(self.blk(-2.01))["lose"])
        self.assertEqual(M.judge(self.blk(2.0))["text"], "買う前の荒さより当たるとは言えない")
        self.assertEqual(M.judge(self.blk(-2.0))["text"], "買う前の荒さより当たるとは言えない")
        self.assertEqual(M.judge(self.blk(float("nan")))["text"], "買う前の荒さより当たるとは言えない")
        # 読みの相手との比べは判定に入らない
        self.assertEqual(M.judge(self.blk(1.0))["text"], "買う前の荒さより当たるとは言えない")

    def test_too_few(self):
        v = M.judge(self.blk(9.0, ev=29))
        self.assertTrue(v["text"].startswith("判定できない"))
        self.assertFalse(v["ok"] or v["enough"])
        self.assertTrue(M.judge({"event_trades": 50, "diff": {}})["text"].startswith("判定できない"))


class TestBlocks(unittest.TestCase):
    def test_scene_block_by_hand(self):
        rng = np.random.default_rng(4)
        n = 80
        g = rng.uniform(-12, 4, size=(n, HOLD - 1))
        wait = rng.uniform(-30, 5, size=n)
        month = np.repeat(np.array([24257, 24258, 24263, 24264, 24270, 24271, 24283, 24290]), 10)
        T = trades(g, wait=wait, month=month, s=rng.uniform(0.01, 0.04, n))
        sc = M.score_tables(T, rng.uniform(0.01, 0.05, n), np.full(n, 60))
        minus = E1.minus_table(T)
        b = M.scene_block(T, np.ones(n, dtype=bool), minus, sc, reps=30)
        i, j = np.nonzero(minus)
        y = M.drop_of(T)[i, j]
        self.assertGreater(y.sum(), 0)
        for name in sc:
            self.assertAlmostEqual(b["auc"][name]["auc"], brute_auc(sc[name][i, j], y), places=12)
        self.assertAlmostEqual(b["diff"]["pre"]["diff"], b["auc"]["upd"]["auc"] - b["auc"]["pre"]["auc"], places=12)
        self.assertEqual(set(b["diff"]), {"pre", "rough", "depth", "days", "post", "upd20"})
        self.assertEqual([r["period"] for r in b["periods"]], ["2021H1", "2021H2", "2022H1", "2022H2", "2023H2", "2024H1"])
        self.assertGreaterEqual(b["diff"]["pre"]["se"], b["diff"]["pre"]["se_lin"])
        self.assertAlmostEqual(b["base"]["recover"], M.recover_of(T)[i, j].mean() * 100.0)
        f = E1.flags_top(sc["upd"][i, j], 0.25)
        self.assertAlmostEqual(b["cap"]["0.25"]["upd"]["recover"], (f * M.recover_of(T)[i, j]).sum() / f.sum() * 100.0)

    def test_trade_block_uses_first_minus_day(self):
        g = np.full((4, HOLD - 1), 1.0)
        g[0, 2:] = -4.0        # 最初の含み損の日は 3日目
        g[1, 0:] = -1.0
        g[2, 7:] = -6.0
        g[3, 1:] = -0.5
        T = trades(g, wait=[-25.0, 2.0, -20.0, 3.0], month=[24257, 24258, 24259, 24260], s=[0.02, 0.03, 0.04, 0.01])
        sc = M.score_tables(T, np.array([0.02, 0.03, 0.04, 0.01]), np.full(4, 60))
        b = M.trade_block(T, np.ones(4, dtype=bool), E1.minus_table(T), sc, reps=20)
        k1 = np.array([3, 1, 8, 2])
        y = M.drop_of(T)[np.arange(4), k1 - 1]
        self.assertEqual(y.tolist(), [True, False, True, False])
        self.assertEqual((b["n"], b["events"]), (4, 2))
        self.assertAlmostEqual(b["auc"]["upd"]["auc"], brute_auc(sc["upd"][np.arange(4), k1 - 1], y))
        self.assertIn("base", b)

    def test_warn_trades_by_hand(self):
        g = np.full((3, HOLD - 1), -1.0)
        T = trades(g, wait=[-20.0, -5.0, 0.5])
        score = np.repeat(np.array([[3.0], [2.0], [1.0]]), HOLD - 1, axis=1)
        minus = E1.minus_table(T)
        one = M.warn_trades(T, np.ones(3, dtype=bool), minus, score, 1 / 3)
        self.assertEqual((one["trades"], one["warned"], one["events"], one["caught"]), (3, 1, 1, 1))
        self.assertEqual((one["first_drop"], one["first_reach"], one["first_recover"], one["first_other"]), (1, 0, 0, 0))
        self.assertEqual((one["big"], one["big_warned"]), (1, 1))
        self.assertEqual(one["first_day"], [1, 0, 0, 0])
        two = M.warn_trades(T, np.ones(3, dtype=bool), minus, score, 2 / 3)
        self.assertEqual((two["warned"], two["first_drop"], two["first_other"], two["first_recover"]), (2, 1, 1, 0))
        every = M.warn_trades(T, np.ones(3, dtype=bool), minus, score, 1.0)
        self.assertEqual((every["warned"], every["first_recover"]), (3, 1))
        self.assertEqual(every["first_drop"] + every["first_reach"] + every["first_recover"] + every["first_other"], 3)

    def test_event_counts(self):
        g = np.full((4, HOLD - 1), -1.0)
        g[2, 0] = 3.0
        T = trades(g, hit_day=[HOLD + 1, HOLD + 1, HOLD + 1, 5], wait=[-20.0, -5.0, -15.0, 10.0])
        e = M.event_counts(T, np.ones(4, dtype=bool))
        # さらに下げた: 0.80 ÷ 0.99・0.85 ÷ 0.99（2行目は 0.95 ÷ 0.99 で下げていない）
        self.assertEqual((e["rows"], e["with_minus"], e["events"], e["big"], e["reach"]), (4, 4, 2, 2, 1))
        self.assertEqual((e["big_with_plus"], e["big_without_plus"]), (1, 1))
        self.assertEqual(e["minus_scenes"], 3 * (HOLD - 1) - 1 + 4)
        self.assertEqual(e["event_scenes"], 2 * (HOLD - 1) - 1)


class TestWorld(unittest.TestCase):
    def test_shape(self):
        T, sets, per, rms, npre = world()
        self.assertEqual(len(T), 1500)
        self.assertTrue(sets[ALL_SET].all())
        self.assertTrue(np.isfinite(T.s).all() and np.isfinite(rms).all())
        self.assertTrue((npre == M.SCALE_BARS).all())
        self.assertTrue(((per == "前の期間") == (T.month < 2023 * 12 + 7)).all())
        self.assertTrue(set(per.tolist()) == {"前の期間", "後の期間"})
        self.assertGreaterEqual(int(T.month.min()), 2021 * 12 + 5)
        self.assertLessEqual(int(T.month.max()), 2026 * 12 + 10)

    def test_scale_from_pre_days(self):
        T, _, _, rms, _ = world()
        true, _ = E2.early_world(1500, 3, **M.RULER_WORLDS[1][1], start=M.WORLD_START, end=M.WORLD_END, near=M.WORLD_NEAR)
        self.assertTrue(np.array_equal(T.C, true.C))                      # 買ってからの値動きは実験142 の世界と同じ
        ratio = np.median(T.s / true.s)
        self.assertLess(abs(ratio - 1.0), 0.08)                            # 60本から測った ŝ は本当の幅に近い
        self.assertTrue((rms > T.s).mean() > 0.9)                          # 裾の重い値動きでは、2乗の平均の平方根のほうが大きい

    def test_same_seed_same_world(self):
        a = M.world(400, 11, **M.RULER_WORLDS[1][1])
        b = M.world(400, 11, **M.RULER_WORLDS[1][1])
        c = M.world(400, 12, **M.RULER_WORLDS[1][1])
        self.assertTrue(np.array_equal(a[0].C, b[0].C) and np.array_equal(a[3], b[3]) and np.array_equal(a[0].s, b[0].s))
        self.assertFalse(np.array_equal(a[3], c[3]))

    def test_t_half_iqr(self):
        self.assertAlmostEqual(M.t_half_iqr(float("inf")), 0.6744897501960817)
        self.assertAlmostEqual(M.t_half_iqr(4.0), 0.7406968, places=6)


class TestRunAndReport(unittest.TestCase):
    def test_structure(self):
        res = result()
        for key in ("decided", "counts", "events", "scene", "trade", "warn", "judge", "periods", "others", "verdict"):
            self.assertIn(key, res)
        self.assertEqual(set(res["scene"]), {ALL_SET, NEAR_SET})
        self.assertEqual(set(res["scene"][ALL_SET]), {"minus", "never"})
        self.assertEqual(set(res["periods"]), set(M.PERIODS))
        self.assertEqual(set(res["others"]), {"drop5", "drop15"})
        self.assertEqual(set(res["warn"][ALL_SET]), {"0.1", "0.25"})
        self.assertEqual(set(res["warn"][ALL_SET]["0.25"]), set(M.WARN_SCORES))
        self.assertEqual((res["decided"]["boot"], res["decided"]["boot_seed"]), (40, 143))
        c = res["counts"][ALL_SET]
        self.assertEqual(c["used"], 1500)
        self.assertEqual(sum(h["trades"] for h in c["half"]), c["used"])
        self.assertEqual(sum(h["minus_scenes"] for h in c["half"]), c["minus"]["scenes"])
        self.assertEqual(sum(h["minus_scenes"] for h in c["periods"]), c["minus"]["scenes"])
        self.assertEqual(sum(c["minus"]["bands"][:E1.N_MINUS]), c["minus"]["scenes"])
        n_minus = res["scene"][ALL_SET]["minus"]["n"]
        self.assertEqual(n_minus, sum(res["periods"][p]["n"] for p in M.PERIODS))

    def test_verdict(self):
        res = result()
        v = res["verdict"]
        blk = res["scene"][ALL_SET]["minus"]
        self.assertEqual(v["text"], M.judge(blk)["text"])
        self.assertEqual(set(v["reads"]), set(M.READS))
        self.assertIsInstance(v["top"], bool)
        self.assertEqual(set(v["within"]), {"gain", "cell"})
        self.assertIn(v["trade_same_sign"], (True, False))
        self.assertIn(v["periods_same_sign"], (True, False))
        self.assertEqual(len(v["half_years"]), 2)
        self.assertEqual(res["judge"][NEAR_SET]["text"], M.judge(res["scene"][NEAR_SET]["minus"])["text"])

    def test_unmeasured_trades_are_left_out(self):
        T, sets, per, rms, npre = world()
        rms2 = rms.copy()
        rms2[:7] = np.nan
        s = T.s.copy()
        s[7:10] = np.nan
        T2 = E8.Trades(C=T.C, H=T.H, entry=T.entry, s=s, R=T.R, hit_day=T.hit_day, month=T.month, period=T.period)
        res = M.run(T2, sets, per, rms2, npre, reps=20)
        self.assertEqual(res["counts"][ALL_SET]["no_scale"], 10)
        self.assertEqual(res["events"][ALL_SET]["rows"], 1490)

    def test_report_has_no_codes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report(result())
        text = buf.getvalue()
        self.assertIn("判定: 「", text)
        for word in ("■ 1. 取引の数え上げ", "■ 2. 判定", "■ 3. 警告の出た取引の数え上げ", "■ 4. 期間ごと", "■ 7. この先さらに下げる線"):
            self.assertIn(word, text)
        self.assertNotRegex(text, r"S\d{4}")


class TestMainPath(unittest.TestCase):
    """本番の入口（main）を、作りものの世界に差し替えて通す: --check-only → 本番 → 2回目は回さない。"""

    def test_check_only_then_run_once(self):
        T, plan, sets = E8.synth_world(2500, 3, **SYNTH_KW)
        rms = np.where(np.isfinite(T.s), T.s * 1.3, np.nan)
        npre = np.where(np.isfinite(T.s), 60, 0)
        info = {"paths": {"rows": len(T) + 3, "ok": len(T)}, "same_as_live_track": len(T),
                "no_scale": int((~np.isfinite(T.s)).sum()), "first": "2023-01-02", "last": "2024-12-31"}

        def call(*args):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = M.main(list(args))
            return code, buf.getvalue()

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(M, "load_real", lambda data_dir: (T, plan, sets, info, rms, npre)):
            out = os.path.join(d, "e143.json")
            base = ("--data-dir", d, "--boot", "30", "--out", out)
            code, text = call(*base, "--check-only")
            self.assertEqual(code, 0)
            self.assertIn("確かめだけ。その後の結果は出していない", text)
            self.assertIn("前の期間の取引", text)
            for word in ("■ 1.", "■ 2.", "判定: 「", "捕まえた割合", "順位の当たり具合（50%", "場面全体:"):
                self.assertNotIn(word, text)
            self.assertEqual(os.listdir(d), [])
            code, text = call(*base)
            self.assertEqual(code, 0)
            for word in ("■ 1. 取引の数え上げ", "■ 2. 判定", "判定: 「"):
                self.assertIn(word, text)
            with open(out, encoding="utf-8") as fh:
                res = json.load(fh)
            for key in ("decided", "verdict", "scene", "trade", "warn", "periods", "others", "population"):
                self.assertIn(key, res)
            self.assertEqual(res["decided"]["boot"], 30)
            S, _, _ = M.all_sets(T, plan, sets)
            self.assertEqual(res["counts"][ALL_SET]["rows"], int(S[ALL_SET].sum()))
            self.assertIn(f"判定: 「{res['verdict']['text']}」", text)
            # 2回目は回さない（実データの成績を出すのは 1回だけ）
            code, text = call(*base)
            self.assertEqual(code, 1)
            self.assertIn("1回だけ", text)
            self.assertNotIn("■ 2. 判定", text)


class TestRulerAndSelfcheck(unittest.TestCase):
    def test_ruler_small(self):
        kw = dict(reps=30, seed=7, which=(0, 1, 2), trades=1500)
        out = M.ruler(2, 1, **kw)
        self.assertEqual(list(out["worlds"]), ["0", "1", "2"])
        self.assertEqual((out["n"], out["trades"], out["line"]), (2, 1500, [0, 1]))
        self.assertEqual([w["line"] for w in out["worlds"].values()], [True, True, False])
        w = out["worlds"]["1"]
        self.assertEqual(set(w["parts"]), {"pre", "rough", "depth", "days", "twin"})
        self.assertEqual(set(w["caps"]), set(w["parts"]))
        self.assertEqual(sum(w["texts"].values()), 2)
        for p in w["parts"].values():
            self.assertGreater(p["se"], 0.0)
            self.assertTrue(np.isfinite(p["truth"]))
        self.assertIsInstance(out["pass_se"], bool)
        self.assertIsInstance(out["pass_false"], bool)
        again = M.ruler(2, 1, **kw)
        self.assertEqual(json.dumps(E134._plain(out), sort_keys=True), json.dumps(E134._plain(again), sort_keys=True))
        only = M.ruler(2, 1, reps=30, seed=7, which=(2,), trades=1500)
        self.assertTrue(np.isnan(only["min_ratio"]))      # 線を当てる世界が無い
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report_ruler(out)
        text = buf.getvalue()
        self.assertIn("物差しの確かめ", text)
        self.assertIn("同じ良さの点どうし（本当の差は 0）", text)
        self.assertIn("（参考。線には入れない）", text)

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
