#!/usr/bin/env python3
"""
実験142（research/exp/e142_formula_early.py。式（距離 ÷ 荒さ）は、点の成績を出していない期間でも、買う前の値動きが荒い順より、
大負けになる取引の日を見分けられるか）の部品。データには触らない（手で作った取引の表と、作りものの世界で確かめる）。

- 決めたこと: 大負けの線・判定の対象（候補の全部）・点の並び（式が判定する点、荒さが判定の相手、含み益・残りの日数が読み）・
  判定の線・引き直しの数と種・実験141 の前向きの期間の数・物差しの確かめの世界と線
- 期間: 前向きの期間の最初の月より前で、どの期間にも入らない取引。惜しい帯以上（参考）は、最初の期間の過去の同じ対象の取引
- 点: 式は実験141 の dist_score と同じ（−10% の線）。線を変えると、その線までの距離になる。手の計算と合う
- 判定: 式 − 荒さ が 2倍を超えて正なら「当たる」、負なら「負ける」、ちょうど 2倍は超えたと数えない、30件に満たなければ
  「判定できない」
- 集計: 順位の当たり具合が総当たりの数え方と合う・差は 式 − 相手・期間は半年ごと・取引の単位は最初のプラスの場面
- 作りものの世界: 選定日の範囲・同じ乱数で同じ世界・市場の動きは同じ日の取引に同じだけ入る・月ごとのぶれ
- 一通り・本番の入口: 件数だけでは何も書かない。本番は集計を書き、2回目は回さない（実データの成績は 1回だけ）
- 物差しの確かめと部品の確かめが回る

  python3 -m unittest tests.test_e142_formula_early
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
import e142_formula_early as M  # noqa: E402

HOLD = M.HOLD
ALL_SET, NEAR_SET = E135.SET_ALL, E135.SET_NEAR
SYNTH_KW = dict(near=0.3, passed=0.08, min_past=300, start="2023-01-02", end="2024-12-31")


def trades(gain, hit_day=None, wait=None, month=None, period="", s=0.02):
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
                     month=np.full(n, 24257) if month is None else np.asarray(month),
                     period=np.full(n, period, dtype=object) if isinstance(period, str) else np.asarray(period, dtype=object))


def brute_auc(s, y):
    s, y = np.asarray(s, dtype=float), np.asarray(y, dtype=bool)
    a, b = s[y][:, None], s[~y][None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())


@functools.lru_cache(maxsize=None)
def world(seed=3, n=1500, market=True):
    kw = M.RULER_WORLDS[1][1] if market else M.RULER_WORLDS[0][1]
    return M.early_world(n, seed, **kw)


@functools.lru_cache(maxsize=None)
def result():
    T, sets = world()
    return M.run(T, sets, reps=40)


class TestDecided(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(M.LOSS, -10.0)
        self.assertEqual(M.EVENTS, (("big", -10.0), ("big5", -5.0), ("big15", -15.0)))
        self.assertEqual((M.HOLD, M.LIMIT), (20, 10.0))
        self.assertEqual(M.JUDGED, ALL_SET)
        self.assertEqual((M.MAIN, M.RIVAL, M.READS), ("dist", "rough", ("gain", "days")))
        self.assertEqual([k for k, _ in M.SCORES], ["dist", "rough", "gain", "days"])
        self.assertEqual((M.Z, M.MIN_EVENTS, M.N_BOOT, M.BOOT_SEED), (2.0, 30, 2000, 142))
        self.assertEqual(M.SHARES, (0.10, 0.25, 0.50))
        self.assertEqual(M.WARN_SCORES, ("dist", "rough", "gain"))
        self.assertEqual(set(M.TEXTS.values()), {"荒さの目安より当たる", "荒さの目安に負ける", "荒さの目安より当たるとは言えない"})

    def test_forward_numbers_from_e141(self):
        f = M.FORWARD_141
        self.assertEqual(f["候補の全部・プラスの場面"], {"dist": 81.5, "rough": 72.7, "gain": 61.0, "days": 73.1})
        self.assertEqual(f["惜しい帯以上・プラスの場面"], {"dist": 80.0, "rough": 72.2, "gain": 59.6, "days": 70.7})
        self.assertEqual(f["候補の全部・取引の単位"], {"dist": 70.3, "rough": 68.9, "gain": 48.0, "days": 53.7})
        self.assertEqual(f["惜しい帯以上・取引の単位"], {"dist": 68.8, "rough": 66.0, "gain": 54.1, "days": 54.2})

    def test_ruler_decided(self):
        self.assertEqual((M.WORLD_N, M.WORLD_START, M.WORLD_END), (4863, "2021-05-06", "2023-06-30"))
        self.assertEqual(len(M.RULER_WORLDS), 3)
        self.assertEqual(M.RULER_WORLDS[0][1], {"mu_lam": 0.04, "mu_eta": 0.15})
        self.assertEqual(M.RULER_WORLDS[1][1], {"market_sd": 0.01, "month_lam": 0.15, "month_eta": 0.2, "mu_lam": 0.10,
                                                "mu_eta": -0.15})
        self.assertEqual(M.RULER_LINE_WORLDS, (0, 1))
        self.assertEqual((M.RULER_SE_RATIO, M.RULER_FALSE, M.RULER_BOOT, M.RULER_SEED), (0.9, 10.0, 400, 1_420_000))


class TestPeriods(unittest.TestCase):
    def test_half_year_and_month_name(self):
        m = np.array([24253, 24258, 24259, 24264, 24265, 24282, 24283])
        self.assertEqual(M.half_year(m).tolist(), ["2021H1", "2021H1", "2021H2", "2021H2", "2022H1", "2023H1", "2023H2"])
        self.assertEqual([M.month_name(x) for x in (24253, 24257, 24264, 24283)], ["2021-01", "2021-05", "2021-12", "2023-07"])
        # 実験134 の period_of と同じ付け方
        for x in (24257, 24262, 24263, 24276, 24277):
            y = (x - 1) // 12
            self.assertEqual(M.half_year(np.array([x]))[0], E134.period_of(pd.Timestamp(y, x - 12 * y, 15)))

    def test_early_split(self):
        T = trades(np.ones((5, HOLD - 1)), month=[24257, 24258, 24260, 24261, 24262], period=["", "", "P1", "P1", ""])
        early, info = M.early_split(T)
        self.assertEqual(early.tolist(), [True, True, False, False, False])
        self.assertEqual(info, {"first_forward": 24260, "forward": 2, "early": 2, "later": 1})
        with self.assertRaises(ValueError):
            M.early_split(trades(np.ones((2, HOLD - 1)), period=""))

    def test_early_sets(self):
        T = trades(np.ones((6, HOLD - 1)), month=[24257, 24258, 24259, 24260, 24261, 24262], period=["", "", "", "B", "B", "B"])
        plan = [{"period": "B", "past": np.array([0, 1, 2]), "eval": np.array([3, 4, 5]), "past_set": np.array([0, 2])},
                {"period": "C", "past": np.array([0, 1, 2, 3]), "eval": np.array([]), "past_set": np.array([2, 3])}]
        sets = M.early_sets(T, plan)
        self.assertEqual(sets[ALL_SET].tolist(), [True, True, True, False, False, False])
        self.assertEqual(sets[NEAR_SET].tolist(), [True, False, True, False, False, False])     # 名前の早い期間（B）の past_set
        bad = [{"period": "A", "past": np.array([0, 3]), "eval": np.array([4]), "past_set": np.array([3])}]
        with self.assertRaises(ValueError):
            M.early_sets(T, bad)

    def test_synth_world_plan(self):
        T, plan, _ = E8.synth_world(2500, 3, **SYNTH_KW)
        sets = M.early_sets(T, plan)
        early, info = M.early_split(T)
        self.assertTrue(early.any())
        self.assertTrue((np.asarray(T.period)[early] == "").all())
        self.assertEqual(int(sets[NEAR_SET].sum()), len(min(plan, key=lambda sp: sp["period"])["past_set"]))
        self.assertFalse((sets[NEAR_SET] & ~early).any())
        self.assertEqual(info["early"] + info["forward"] + info["later"], len(T))


class TestScores(unittest.TestCase):
    def test_by_hand(self):
        g = np.zeros((3, HOLD - 1))
        g[0, 0], g[1, 4], g[2, 0] = 5.0, -3.0, 2.0
        T = trades(g, s=np.array([0.02, 0.03, np.nan]))
        sc = M.score_tables(T)
        self.assertAlmostEqual(sc["dist"][0, 0], -(np.log(1.05) - np.log(0.9)) / (0.02 * np.sqrt(19)))
        self.assertAlmostEqual(sc["dist"][1, 4], -(np.log(0.97) - np.log(0.9)) / (0.03 * np.sqrt(15)))
        self.assertTrue(np.isnan(sc["dist"][2]).all())
        self.assertEqual(sc["rough"][1].tolist(), [0.03] * (HOLD - 1))
        self.assertAlmostEqual(sc["gain"][0, 0], -5.0)
        self.assertEqual(sc["days"][0].tolist(), [float(HOLD - k) for k in range(1, HOLD)])
        five = M.score_tables(T, -5.0)
        self.assertAlmostEqual(five["dist"][0, 0], -(np.log(1.05) - np.log(0.95)) / (0.02 * np.sqrt(19)))
        self.assertEqual(five["rough"].tolist()[:2], sc["rough"].tolist()[:2])

    def test_same_as_e141(self):
        T, _ = world()
        self.assertTrue(np.array_equal(M.score_tables(T)["dist"], E1.dist_score(T), equal_nan=True))


class TestJudge(unittest.TestCase):
    @staticmethod
    def blk(z, ev=40):
        return {"event_trades": ev, "diff": {"rough": {"z": z}, "gain": {"z": -9.0}}}

    def test_lines(self):
        self.assertEqual(M.judge(self.blk(2.01))["text"], "荒さの目安より当たる")
        self.assertTrue(M.judge(self.blk(2.01))["ok"])
        self.assertEqual(M.judge(self.blk(-2.01))["text"], "荒さの目安に負ける")
        self.assertEqual(M.judge(self.blk(2.0))["text"], "荒さの目安より当たるとは言えない")
        self.assertEqual(M.judge(self.blk(-2.0))["text"], "荒さの目安より当たるとは言えない")
        self.assertEqual(M.judge(self.blk(float("nan")))["text"], "荒さの目安より当たるとは言えない")
        # 含み益との比べは判定に入らない
        self.assertEqual(M.judge(self.blk(3.0))["text"], "荒さの目安より当たる")

    def test_too_few(self):
        v = M.judge(self.blk(9.0, ev=29))
        self.assertTrue(v["text"].startswith("判定できない"))
        self.assertFalse(v["ok"] or v["enough"])
        self.assertTrue(M.judge({"event_trades": 50, "diff": {}})["text"].startswith("判定できない"))


class TestBlocks(unittest.TestCase):
    def test_scene_block_by_hand(self):
        rng = np.random.default_rng(4)
        n = 60
        g = rng.uniform(-6, 9, size=(n, HOLD - 1))
        wait = np.where(rng.random(n) < 0.3, -12.0, 1.0)
        month = np.repeat(np.array([24257, 24258, 24263, 24264, 24270, 24271]), 10)
        T = trades(g, wait=wait, month=month, s=rng.uniform(0.01, 0.04, n))
        sc = M.score_tables(T)
        rows = np.ones(n, dtype=bool)
        plus = E1.plus_table(T)
        b = M.scene_block(T, rows, plus, sc, reps=30)
        i, j = np.nonzero(plus)
        y = wait[i] <= -10.0
        for name in ("dist", "rough", "gain", "days"):
            self.assertAlmostEqual(b["auc"][name]["auc"], brute_auc(sc[name][i, j], y), places=12)
        self.assertAlmostEqual(b["diff"]["rough"]["diff"], b["auc"]["dist"]["auc"] - b["auc"]["rough"]["auc"], places=12)
        self.assertEqual(set(b["diff"]), {"rough", "gain", "days"})
        self.assertEqual([r["period"] for r in b["periods"]], ["2021H1", "2021H2", "2022H1", "2022H2"])
        self.assertEqual(set(b["period_ups"]), {"rough", "gain", "days"})
        self.assertGreaterEqual(b["diff"]["rough"]["se"], b["diff"]["rough"]["se_lin"])

    def test_trade_block_uses_first_plus_day(self):
        g = np.full((4, HOLD - 1), -1.0)
        g[0, 2], g[0, 5] = 4.0, 1.0       # 最初のプラスの日は 3日目
        g[1, 0] = 2.0
        g[2, 7] = 6.0
        g[3, 1] = 0.5
        T = trades(g, wait=[-11.0, 2.0, -15.0, 3.0], month=[24257, 24258, 24259, 24260], s=[0.02, 0.03, 0.04, 0.01])
        sc = M.score_tables(T)
        b = M.trade_block(T, np.ones(4, dtype=bool), E1.plus_table(T), sc, reps=20)
        self.assertEqual((b["n"], b["events"]), (4, 2))
        k1 = np.array([3, 1, 8, 2])
        self.assertAlmostEqual(b["auc"]["dist"]["auc"], brute_auc(sc["dist"][np.arange(4), k1 - 1], [True, False, True, False]))


class TestWorld(unittest.TestCase):
    def test_shape_and_range(self):
        T, sets = world()
        self.assertEqual(len(T), 1500)
        self.assertTrue((np.asarray(T.period) == "").all())
        self.assertGreaterEqual(int(T.month.min()), 2021 * 12 + 5)
        self.assertLessEqual(int(T.month.max()), 2023 * 12 + 6)
        self.assertTrue(sets[ALL_SET].all())
        self.assertLess(abs(sets[NEAR_SET].mean() - M.WORLD_NEAR), 0.03)
        self.assertTrue(np.isfinite(T.s).all())
        y = E1.event_of(T)
        self.assertFalse((y & (T.hit_day <= HOLD)).any())

    def test_same_seed_same_world(self):
        a, _ = M.early_world(400, 11, **M.RULER_WORLDS[1][1])
        b, _ = M.early_world(400, 11, **M.RULER_WORLDS[1][1])
        c, _ = M.early_world(400, 12, **M.RULER_WORLDS[1][1])
        self.assertTrue(np.array_equal(a.C, b.C) and np.array_equal(a.R, b.R))
        self.assertFalse(np.array_equal(a.C, c.C))

    def test_world_days(self):
        T, _ = M.early_world(300, 5)
        day = M.world_days(300, 5)
        d = pd.bdate_range(M.WORLD_START, M.WORLD_END)[day]
        self.assertEqual((d.year * 12 + d.month).tolist(), T.month.tolist())

    def test_market_moves_same_day_trades_together(self):
        loud, _ = M.early_world(1500, 7, market_sd=0.2)
        flat, _ = M.early_world(1500, 7)
        day = M.world_days(1500, 7)
        self.assertGreater(M.same_day_corr(day, np.log(loud.C[:, 1] / loud.C[:, 0])), 0.5)
        self.assertLess(abs(M.same_day_corr(day, np.log(flat.C[:, 1] / flat.C[:, 0]))), 0.1)
        # 選定日が 1日違いの取引も、19日ぶんの市場の動きを分け合う（20日目の終値）
        r20 = np.log(loud.C[:, HOLD] / loud.C[:, 0])
        nxt = M.same_day_corr(day // 2, r20)
        self.assertGreater(nxt, 0.5)

    def test_month_shocks(self):
        def spread(T):
            fin = np.log(T.C[:, HOLD] / T.C[:, 0])
            mo = pd.Series(fin).groupby(T.month).mean()
            return float(mo.std())
        calm, _ = M.early_world(3000, 9)
        moody, _ = M.early_world(3000, 9, month_lam=0.6)
        self.assertGreater(spread(moody), 2.0 * spread(calm))

    def test_same_day_corr_by_hand(self):
        day = np.array([0, 0, 1, 1, 2])
        r = np.array([1.0, 1.0, -1.0, -1.0, 0.0])
        self.assertAlmostEqual(M.same_day_corr(day, r), 1.0 / 0.8)


class TestRunAndReport(unittest.TestCase):
    def test_structure(self):
        res = result()
        for key in ("decided", "counts", "events", "scene", "trade", "warn", "judge", "others", "verdict"):
            self.assertIn(key, res)
        self.assertEqual(set(res["scene"]), {ALL_SET, NEAR_SET})
        self.assertEqual(set(res["scene"][ALL_SET]), {"plus", "minus", "open"})
        self.assertEqual(set(res["others"]), {"big5", "big15"})
        self.assertEqual(set(res["warn"][ALL_SET]), {"0.1", "0.25", "0.5"})
        self.assertEqual(set(res["warn"][ALL_SET]["0.25"]), set(M.WARN_SCORES))
        self.assertEqual(res["decided"]["boot"], 40)
        self.assertEqual(res["decided"]["boot_seed"], 142)
        c = res["counts"][ALL_SET]
        self.assertEqual(c["used"], 1500)
        self.assertEqual(sum(h["trades"] for h in c["half"]), c["used"])
        self.assertEqual(sum(h["plus_scenes"] for h in c["half"]), c["plus"]["scenes"])

    def test_verdict(self):
        res = result()
        v = res["verdict"]
        blk = res["scene"][ALL_SET]["plus"]
        self.assertEqual(v["text"], M.judge(blk)["text"])
        self.assertEqual(set(v["reads"]), set(M.READS))
        self.assertIsInstance(v["top"], bool)
        self.assertEqual(set(v["within"]), {"gain", "cell"})
        self.assertIn(v["trade_same_sign"], (True, False))
        self.assertEqual(len(v["periods"]), 2)
        self.assertEqual(res["judge"][NEAR_SET]["text"], M.judge(res["scene"][NEAR_SET]["plus"])["text"])

    def test_scale_unknown_trades_are_left_out(self):
        T, sets = world()
        s = T.s.copy()
        s[:10] = np.nan
        T2 = E8.Trades(C=T.C, H=T.H, entry=T.entry, s=s, R=T.R, hit_day=T.hit_day, month=T.month, period=T.period)
        res = M.run(T2, sets, reps=20)
        self.assertEqual(res["counts"][ALL_SET]["no_scale"], 10)
        self.assertEqual(res["events"][ALL_SET]["rows"], 1490)

    def test_report_has_no_codes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report(result())
        text = buf.getvalue()
        self.assertIn("判定: 「", text)
        self.assertIn("■ 7. 実験141 の前向きの期間", text)
        self.assertNotRegex(text, r"S\d{4}")


class TestMainPath(unittest.TestCase):
    """本番の入口（main）を、作りものの世界に差し替えて通す: --check-only → 本番 → 2回目は回さない。"""

    def test_check_only_then_run_once(self):
        T, plan, sets = E8.synth_world(2500, 3, **SYNTH_KW)
        info = {"paths": {"rows": len(T) + 3, "ok": len(T)}, "same_as_live_track": len(T),
                "no_scale": int((~np.isfinite(T.s)).sum()), "first": "2023-01-02", "last": "2024-12-31"}

        def call(*args):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = M.main(list(args))
            return code, buf.getvalue()

        with tempfile.TemporaryDirectory() as d, mock.patch.object(M, "load_real", lambda data_dir: (T, plan, sets, info)):
            out = os.path.join(d, "e142.json")
            base = ("--data-dir", d, "--boot", "30", "--out", out)
            code, text = call(*base, "--check-only")
            self.assertEqual(code, 0)
            self.assertIn("確かめだけ。その後の結果は出していない", text)
            self.assertIn("前向きの期間の最初の月", text)
            for word in ("■ 1.", "■ 2.", "判定: 「", "捕まえた割合", "大負けで終わった"):
                self.assertNotIn(word, text)
            self.assertEqual(os.listdir(d), [])
            code, text = call(*base)
            self.assertEqual(code, 0)
            for word in ("■ 1. 大負けで終わった取引の数", "■ 2. 判定", "判定: 「"):
                self.assertIn(word, text)
            with open(out, encoding="utf-8") as fh:
                res = json.load(fh)
            for key in ("decided", "verdict", "scene", "trade", "warn", "others", "population"):
                self.assertIn(key, res)
            self.assertEqual(res["decided"]["boot"], 30)
            early, _ = M.early_split(T)
            self.assertEqual(res["counts"][ALL_SET]["rows"], int(early.sum()))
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
        self.assertEqual(set(w["parts"]), {"rough", "gain", "days", "twin"})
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
