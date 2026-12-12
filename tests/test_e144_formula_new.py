#!/usr/bin/env python3
"""
実験144（research/exp/e144_formula_new.py。式（距離 ÷ 荒さ）は、新しいデータ（選定日 2026年11月以降。どの実験でも成績を
出していない取引）でも、買う前の値動きが荒い順より、大負けになる取引の日を見分けられるか）の部品。データには触らない
（手で作った取引の表と、作りものの世界で確かめる）。

- 決めたこと: 新しいデータの最初の選定日・大負けの取引の下限（60件）・判定の線・引き直しの数と種・標準誤差の単位（月と週）・
  画面の案の線・実験141 と実験142 の数・物差しの確かめの世界と線
- 単位: 週は月曜はじまり・新しいデータは 2026-11-01 以降
- 標準誤差: 月（式・引き直し）と週（式・引き直し）の 4つのいちばん大きいもの。順位の当たり具合と差は単位で変わらない
- 集計: 順位の当たり具合が総当たりの数え方と合う・期間は月ごと・取引の単位は最初のプラスの場面
- 画面の案の線: 余裕（−式）が線以下の場面を、手の計算と同じに数える
- 件数: 大負けで終わった取引（プラスの場面のあるもの）を数える。点の当たり具合は使わない
- 作りものの世界: 大負けの取引が 60件に届いた日で切る・同じ乱数で同じ世界・選定日の月が取引の表と合う
- 一通り・本番の入口: 件数だけでは何も書かない。60件に満たなければ回さない。本番は集計を書き、2回目は回さない
- 物差しの確かめと部品の確かめが回る

  python3 -m unittest tests.test_e144_formula_new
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
import e144_formula_new as M  # noqa: E402

HOLD = M.HOLD
ALL_SET, NEAR_SET, PASS_SET = E135.SET_ALL, E135.SET_NEAR, E135.SET_PASS


def trades(gain, hit_day=None, wait=None, month=None, s=0.02):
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
                     month=np.full(n, 2026 * 12 + 11) if month is None else np.asarray(month),
                     period=np.full(n, "", dtype=object))


def brute_auc(s, y):
    s, y = np.asarray(s, dtype=float), np.asarray(y, dtype=bool)
    a, b = s[y][:, None], s[~y][None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())


def days(n, seed=0, start="2026-11-02", end="2027-04-30"):
    """start 〜 end の営業日から n 個（並べた選定日）。"""
    sel = pd.bdate_range(start, end)
    return np.sort(sel.values[np.random.default_rng(seed).integers(0, len(sel), size=n)])


@functools.lru_cache(maxsize=None)
def world(seed=3, n=1500, which=1):
    return M.new_world(n, seed, **M.RULER_WORLDS[which][1])


def three_sets(T, sets, rows):
    return {ALL_SET: rows.copy(), NEAR_SET: rows & sets[NEAR_SET],
            PASS_SET: rows & sets[NEAR_SET] & (np.arange(len(T)) % 3 == 0)}


@functools.lru_cache(maxsize=None)
def result():
    T, sets, dates, rows = world()
    return M.run(T, three_sets(T, sets, rows), dates, reps=40)


class TestDecided(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(M.NEW_START, "2026-11-01")
        self.assertEqual((M.MIN_EVENTS, M.N_BOOT, M.BOOT_SEED, M.Z), (60, 2000, 144, 2.0))
        self.assertEqual(M.LOSS, -10.0)
        self.assertEqual(M.EVENTS, (("big", -10.0), ("big5", -5.0), ("big15", -15.0)))
        self.assertEqual((M.HOLD, M.LIMIT), (20, 10.0))
        self.assertEqual(M.JUDGED, ALL_SET)
        self.assertEqual((M.MAIN, M.RIVAL, M.READS), ("dist", "rough", ("gain", "days")))
        self.assertEqual([k for k, _ in M.SCORES], ["dist", "rough", "gain", "days"])
        self.assertEqual(M.SHARES, (0.10, 0.25, 0.50))
        self.assertEqual(M.WARN_SCORES, ("dist", "rough", "gain"))
        self.assertEqual(M.TEXTS, E2.TEXTS)
        self.assertEqual([u for u, _ in M.UNITS], ["month", "week"])
        self.assertEqual(M.MARK_LINES, (("star", 1.61), ("tri", 2.31)))

    def test_numbers_from_e141_and_e142(self):
        self.assertEqual(M.FORWARD_141, E2.FORWARD_141)
        e = M.EARLY_142
        self.assertEqual(e["候補の全部・プラスの場面"], {"dist": 83.6, "rough": 76.7, "gain": 60.1, "days": 73.3})
        self.assertEqual(e["惜しい帯以上・プラスの場面"], {"dist": 70.7, "rough": 61.6, "gain": 65.5, "days": 63.8})
        self.assertEqual(e["候補の全部・取引の単位"], {"dist": 74.1, "rough": 72.3, "gain": 46.7, "days": 55.4})
        self.assertEqual(e["惜しい帯以上・取引の単位"], {"dist": 63.3, "rough": 54.7, "gain": 59.7, "days": 55.0})
        self.assertEqual(set(e), set(M.FORWARD_141))

    def test_ruler_decided(self):
        self.assertEqual((M.WORLD_N, M.WORLD_START, M.WORLD_END), (3000, "2026-11-02", "2027-10-29"))
        self.assertEqual(M.RULER_WORLDS, E2.RULER_WORLDS)
        self.assertEqual(M.RULER_LINE_WORLDS, (0, 1))
        self.assertEqual((M.RULER_SE_RATIO, M.RULER_FALSE, M.RULER_BOOT, M.RULER_SEED), (0.9, 10.0, 400, 1_440_000))
        self.assertEqual(M.RULER_ASSUME_PT, 7.0)


class TestUnits(unittest.TestCase):
    def test_week_starts_on_monday(self):
        self.assertEqual(M.week_of(np.array(["1970-01-05", "1970-01-11", "1970-01-12"], dtype="datetime64[D]")).tolist(), [0, 0, 1])
        w = M.week_of(np.array(["2026-11-01", "2026-11-02", "2026-11-06", "2026-11-08", "2026-11-09"], dtype="datetime64[D]"))
        self.assertEqual((w - w[0]).tolist(), [0, 1, 1, 1, 2])
        self.assertEqual(pd.Timestamp("2026-11-02").dayofweek, 0)        # 月曜
        # datetime64[ns] でも同じ
        self.assertEqual(M.week_of(pd.to_datetime(["2026-11-02"]).values).tolist(), [w[1]])

    def test_month_and_new(self):
        d = np.array(["2026-10-30", "2026-10-31", "2026-11-01", "2026-11-02", "2027-01-31"], dtype="datetime64[D]")
        self.assertEqual(M.month_of(d).tolist(), [2026 * 12 + 10, 2026 * 12 + 10, 2026 * 12 + 11, 2026 * 12 + 11, 2027 * 12 + 1])
        self.assertEqual(M.new_mask(d).tolist(), [False, False, True, True, True])
        self.assertEqual(M.month_name(2026 * 12 + 11), "2026-11")


class TestMerge(unittest.TestCase):
    @staticmethod
    def blocks(seed=4, n=80):
        rng = np.random.default_rng(seed)
        d = days(n, seed)
        y = rng.random(n) < 0.3
        sc = {"dist": y * 1.0 + rng.standard_normal(n), "rough": y * 0.4 + rng.standard_normal(n),
              "gain": rng.standard_normal(n), "days": rng.standard_normal(n)}
        args = (sc, y)
        rest = (np.arange(n), rng.random(n) < 0.3, np.where(y, -12.0, 1.0), rng.integers(4, 8, n), rng.integers(0, 3, n),
                (0.1, 0.25), 60, 5)
        bm = E1.risk_block(*args, M.month_of(d), *rest, main="dist", period=M.month_of(d))
        bw = E1.risk_block(*args, M.week_of(d), *rest, main="dist")
        return bm, bw

    def test_max_of_four(self):
        bm, bw = self.blocks()
        keep = json.dumps(E134._plain(bm), sort_keys=True)
        b = M.merge_blocks(bm, bw)
        self.assertEqual(json.dumps(E134._plain(bm), sort_keys=True), keep)       # 元の集計は変えない
        for r, x in b["diff"].items():
            self.assertEqual(x["diff"], bm["diff"][r]["diff"])
            four = [bm["diff"][r]["se_lin"], bm["diff"][r]["se_boot"], bw["diff"][r]["se_lin"], bw["diff"][r]["se_boot"]]
            self.assertAlmostEqual(x["se"], max(four))
            self.assertAlmostEqual(x["se_month"], max(four[:2]))
            self.assertAlmostEqual(x["se_week"], max(four[2:]))
            self.assertAlmostEqual(x["z"], x["diff"] / x["se"])
        for s, a in b["auc"].items():
            self.assertEqual(a["auc"], bm["auc"][s]["auc"])
            self.assertAlmostEqual(a["se"], max(bm["auc"][s]["se"], bm["auc"][s]["se_boot"], bw["auc"][s]["se"], bw["auc"][s]["se_boot"]))
        for key in b["cap_diff"]:
            for r, c in b["cap_diff"][key].items():
                self.assertAlmostEqual(c["se"], max(bm["cap_diff"][key][r]["se"], bw["cap_diff"][key][r]["se"]))
        for kind in ("gain", "cell"):
            for s, a in b["within"][kind].items():
                self.assertAlmostEqual(a["se"], np.nanmax([bm["within"][kind][s]["se"], bw["within"][kind][s]["se"]]))
        self.assertEqual((b["months"], b["weeks"]), (bm["months"], bw["months"]))
        self.assertEqual([p["period"] for p in b["periods"]], sorted(set(p["period"] for p in bm["periods"])))

    def test_nan_and_empty(self):
        self.assertEqual(M._mx(float("nan"), 0.02), 0.02)
        self.assertTrue(np.isnan(M._mx(float("nan"), float("nan"))))
        empty = E1.risk_block({"dist": np.zeros(3), "rough": np.zeros(3)}, np.zeros(3, dtype=bool), np.zeros(3), np.arange(3),
                              np.zeros(3, dtype=bool), np.zeros(3), np.zeros(3, dtype=int), np.zeros(3, dtype=int), main="dist")
        b = M.merge_blocks(empty, empty)
        self.assertEqual(b["auc"], {})
        self.assertIsNone(b["weeks"])


class TestBlocks(unittest.TestCase):
    def test_scene_block_by_hand(self):
        rng = np.random.default_rng(4)
        n = 70
        d = days(n, 4)
        g = rng.uniform(-6, 9, size=(n, HOLD - 1))
        wait = np.where(rng.random(n) < 0.3, -12.0, 1.0)
        T = trades(g, wait=wait, month=M.month_of(d), s=rng.uniform(0.01, 0.04, n))
        sc = E2.score_tables(T)
        rows = np.ones(n, dtype=bool)
        plus = E1.plus_table(T)
        b = M.scene_block(T, rows, plus, sc, M.week_of(d), reps=30)
        i, j = np.nonzero(plus)
        y = wait[i] <= -10.0
        for name in ("dist", "rough", "gain", "days"):
            self.assertAlmostEqual(b["auc"][name]["auc"], brute_auc(sc[name][i, j], y), places=12)
        x = b["diff"]["rough"]
        self.assertAlmostEqual(x["diff"], b["auc"]["dist"]["auc"] - b["auc"]["rough"]["auc"], places=12)
        self.assertAlmostEqual(x["se"], max(x["se_lin_month"], x["se_boot_month"], x["se_lin_week"], x["se_boot_week"]))
        self.assertEqual([r["period"] for r in b["periods"]], sorted(set(M.month_of(d).tolist())))
        self.assertEqual(set(b["period_ups"]), {"rough", "gain", "days"})
        self.assertEqual(b["weeks"], len(np.unique(M.week_of(d)[i])))
        # 月の標準誤差は実験142 の集計と同じ（月でまとめる）
        b2 = E2.scene_block(T, rows, plus, sc, reps=30, seed=M.BOOT_SEED)
        self.assertAlmostEqual(x["se_lin_month"], b2["diff"]["rough"]["se_lin"], places=12)
        self.assertAlmostEqual(x["se_boot_month"], b2["diff"]["rough"]["se_boot"], places=12)

    def test_trade_block_uses_first_plus_day(self):
        g = np.full((4, HOLD - 1), -1.0)
        g[0, 2], g[0, 5] = 4.0, 1.0       # 最初のプラスの日は 3日目
        g[1, 0] = 2.0
        g[2, 7] = 6.0
        g[3, 1] = 0.5
        d = np.array(["2026-11-02", "2026-11-20", "2026-12-07", "2027-01-11"], dtype="datetime64[D]")
        T = trades(g, wait=[-11.0, 2.0, -15.0, 3.0], month=M.month_of(d), s=[0.02, 0.03, 0.04, 0.01])
        sc = E2.score_tables(T)
        b = M.trade_block(T, np.ones(4, dtype=bool), E1.plus_table(T), sc, M.week_of(d), reps=20)
        self.assertEqual((b["n"], b["events"]), (4, 2))
        k1 = np.array([3, 1, 8, 2])
        self.assertAlmostEqual(b["auc"]["dist"]["auc"], brute_auc(sc["dist"][np.arange(4), k1 - 1], [True, False, True, False]))


class TestJudge(unittest.TestCase):
    @staticmethod
    def blk(z, ev=60):
        return {"event_trades": ev, "diff": {"rough": {"z": z}, "gain": {"z": -9.0}}}

    def test_lines(self):
        self.assertEqual(M.judge(self.blk(2.01))["text"], "荒さの目安より当たる")
        self.assertEqual(M.judge(self.blk(-2.01))["text"], "荒さの目安に負ける")
        self.assertEqual(M.judge(self.blk(2.0))["text"], "荒さの目安より当たるとは言えない")
        self.assertEqual(M.judge(self.blk(float("nan")))["text"], "荒さの目安より当たるとは言えない")

    def test_sixty(self):
        self.assertTrue(M.judge(self.blk(9.0, ev=59))["text"].startswith("判定できない（大負けで終わった取引が 60件に満たない）"))
        self.assertTrue(M.judge(self.blk(9.0, ev=60))["ok"])


class TestMarks(unittest.TestCase):
    def test_by_hand(self):
        # 1取引 1場面（ほかの日は含み損）。余裕 = (log(終値/買値) − log 0.9) / (ŝ × √残りの日数)
        g = np.full((5, HOLD - 1), -1.0)
        g[0, 4] = 1.0       # ŝ 0.02・5日目・+1% → 1.49（★・△）
        g[1, 4] = 1.0       # ŝ 0.01・5日目・+1% → 2.98（どちらでもない）
        g[2, 14] = 1.0      # ŝ 0.02・15日目・+1% → 2.58（どちらでもない）
        g[3, 4] = 5.0       # ŝ 0.02・5日目・+5% → 1.99（△ だけ）
        g[4, 9] = 8.0       # ŝ 0.02・10日目・+8% → 2.88（どちらでもない）
        T = trades(g, wait=[-12.0, 1.0, -11.0, 3.0, 2.0], hit_day=[21, 21, 21, 21, 21], s=[0.02, 0.01, 0.02, 0.02, 0.02])
        sc = E2.score_tables(T)
        plus = E1.plus_table(T)
        self.assertEqual(int(plus.sum()), 5)
        margin = -sc["dist"][plus]
        self.assertTrue(np.allclose(np.round(margin, 2), [1.49, 2.98, 2.58, 1.99, 2.88]))
        mk = M.mark_reads(T, np.ones(5, dtype=bool), plus, sc["dist"])
        self.assertEqual((mk["all"]["scenes"], mk["all"]["trades"], mk["all"]["event_trades"]), (5, 5, 2))
        self.assertAlmostEqual(mk["all"]["event_rate"], 40.0)
        star, tri = mk["lines"]["star"], mk["lines"]["tri"]
        self.assertEqual((star["scenes"], star["trades"], star["event_trades"]), (1, 1, 1))
        self.assertAlmostEqual(star["event_rate"], 100.0)
        self.assertAlmostEqual(star["share"], 20.0)
        self.assertEqual((tri["scenes"], tri["trades"], tri["event_trades"]), (2, 2, 1))
        self.assertAlmostEqual(tri["event_rate"], 50.0)
        self.assertAlmostEqual(tri["reach_rate"], 0.0)
        none = M.mark_reads(T, np.zeros(5, dtype=bool), plus, sc["dist"])
        self.assertEqual(none["all"]["scenes"], 0)
        self.assertTrue(np.isnan(none["lines"]["star"]["event_rate"]))


class TestCounts(unittest.TestCase):
    def test_by_hand(self):
        g = np.full((6, HOLD - 1), -1.0)
        g[0, 0] = g[1, 3] = g[3, 2] = g[5, 1] = 2.0         # 取引 2・4 はプラスの場面なし
        d = np.array(["2026-11-02", "2026-11-03", "2026-11-10", "2026-12-01", "2026-12-02", "2027-01-05"], dtype="datetime64[D]")
        T = trades(g, wait=[-12.0, 1.0, -15.0, -10.0, 2.0, -20.0], month=M.month_of(d), s=[0.02, 0.02, 0.02, 0.02, np.nan, 0.02])
        sets = {ALL_SET: np.ones(6, dtype=bool), NEAR_SET: np.array([True, True, False, False, False, False])}
        c = M.count_new(T, sets, d)
        a = c[ALL_SET]
        self.assertEqual((a["rows"], a["no_scale"], a["used"]), (6, 1, 5))
        self.assertEqual((a["plus_trades"], a["event_trades"], a["events_all"]), (4, 3, 4))     # 大負け: 0・2・3・5（2 はプラスの場面なし）
        self.assertEqual((a["months"], a["weeks"], a["first"], a["last"]), (3, 4, "2026-11-02", "2027-01-05"))
        self.assertEqual([(r["month"], r["trades"], r["event_trades"]) for r in a["by_month"]],
                         [("2026-11", 3, 1), ("2026-12", 1, 1), ("2027-01", 1, 1)])
        self.assertEqual((c[NEAR_SET]["used"], c[NEAR_SET]["event_trades"]), (2, 1))
        empty = M.count_new(T, {ALL_SET: np.zeros(6, dtype=bool)}, d)[ALL_SET]
        self.assertEqual((empty["used"], empty["first"], empty["by_month"]), (0, "", []))


class TestWorld(unittest.TestCase):
    def test_cut_at_sixty(self):
        T, sets, dates, rows = world()
        self.assertEqual(len(T), 1500)
        self.assertTrue(M.new_mask(dates).all())
        self.assertEqual(M.month_of(dates).tolist(), np.asarray(T.month).tolist())
        ev_tr = E1.plus_table(T).any(axis=1) & E1.event_of(T) & np.isfinite(T.s)
        cut = dates[rows].max()
        self.assertGreaterEqual(int((ev_tr & rows).sum()), M.MIN_EVENTS)
        self.assertLess(int((ev_tr & (dates < cut)).sum()), M.MIN_EVENTS)
        self.assertTrue(np.array_equal(rows, np.isfinite(T.s) & (dates <= cut)))
        self.assertTrue(sets[ALL_SET].all())

    def test_same_as_e142_world(self):
        T, _, dates, _ = world()
        T2, _ = E2.early_world(1500, 3, start=M.WORLD_START, end=M.WORLD_END, **M.RULER_WORLDS[1][1])
        self.assertTrue(np.array_equal(T.C, T2.C) and np.array_equal(T.R, T2.R))
        self.assertGreaterEqual(pd.Timestamp(dates.min()), pd.Timestamp(M.WORLD_START))
        self.assertLessEqual(pd.Timestamp(dates.max()), pd.Timestamp(M.WORLD_END))

    def test_too_small_world(self):
        self.assertIsNone(M.new_world(100, 5, **M.RULER_WORLDS[0][1]))


class TestRunAndReport(unittest.TestCase):
    def test_structure(self):
        res = result()
        for key in ("decided", "counts", "events", "scene", "trade", "warn", "judge", "marks", "others", "verdict"):
            self.assertIn(key, res)
        self.assertEqual(set(res["scene"]), {ALL_SET, NEAR_SET, PASS_SET})
        self.assertEqual(set(res["scene"][ALL_SET]), {"plus", "minus", "open"})
        self.assertEqual(set(res["others"]), {"big5", "big15"})
        self.assertEqual(set(res["marks"][ALL_SET]["lines"]), {"star", "tri"})
        self.assertEqual((res["decided"]["boot"], res["decided"]["boot_seed"], res["decided"]["min_events"]), (40, 144, 60))
        self.assertEqual(res["decided"]["new_start"], "2026-11-01")
        blk = res["scene"][ALL_SET]["plus"]
        self.assertEqual(res["counts"][ALL_SET]["event_trades"], blk["event_trades"])
        self.assertGreaterEqual(blk["event_trades"], 60)
        x = blk["diff"]["rough"]
        self.assertAlmostEqual(x["se"], max(x["se_month"], x["se_week"]))

    def test_verdict(self):
        res = result()
        v = res["verdict"]
        blk = res["scene"][ALL_SET]["plus"]
        self.assertEqual(v["text"], M.judge(blk)["text"])
        self.assertEqual(set(v["reads"]), set(M.READS))
        self.assertEqual(set(v["within"]), {"gain", "cell"})
        self.assertIn(v["trade_same_sign"], (True, False))
        self.assertEqual(v["periods"][1], len([p for p in blk["periods"] if p["auc"]]))

    def test_scale_unknown_trades_are_left_out(self):
        T, sets, dates, rows = world()
        s = T.s.copy()
        s[:10] = np.nan
        T2 = E8.Trades(C=T.C, H=T.H, entry=T.entry, s=s, R=T.R, hit_day=T.hit_day, month=T.month, period=T.period)
        res = M.run(T2, {ALL_SET: rows}, dates, reps=20)
        self.assertEqual(res["counts"][ALL_SET]["no_scale"], int(rows[:10].sum()))
        self.assertEqual(res["events"][ALL_SET]["rows"], int(rows.sum() - rows[:10].sum()))

    def test_report_has_no_codes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report(result())
        text = buf.getvalue()
        for word in ("判定: 「", "■ 4. 画面の案の線", "■ 8. 実験141 の前向きの期間", "月の式", "週の引き直し", "★（余裕 1.61 以下）"):
            self.assertIn(word, text)
        self.assertNotRegex(text, r"S\d{4}")


class TestMainPath(unittest.TestCase):
    """本番の入口（main）を、作りものの世界に差し替えて通す: --check-only → 60件に満たなければ回さない → 本番 → 2回目は回さない。"""

    def test_check_only_then_run_once(self):
        T, sets, dates, rows = world()
        S = three_sets(T, sets, rows)
        info = {"paths": {"rows": len(T) + 3, "ok": len(T)}, "first": "2026-11-02", "last": "2027-10-29", "new": int(rows.sum()),
                "new_candidates": int(rows.sum()) + 3, "new_in_forward": int(rows.sum())}
        early = rows & (dates < np.sort(dates[rows])[len(dates[rows]) // 3])
        S_few = {k: v & early for k, v in S.items()}

        def call(load, *args):
            buf = io.StringIO()
            with redirect_stdout(buf), mock.patch.object(M, "load_real", load):
                code = M.main(list(args))
            return code, buf.getvalue()

        full = lambda data_dir: (T, S, dates, info)          # noqa: E731
        few = lambda data_dir: (T, S_few, dates, info)       # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "e144.json")
            base = ("--data-dir", d, "--boot", "30", "--out", out)
            code, text = call(full, *base, "--check-only")
            self.assertEqual(code, 0)
            self.assertIn("確かめだけ。点の当たり具合は出していない", text)
            self.assertIn("判定 a: 候補の全部", text)
            self.assertIn("本番を回せる", text)
            for word in ("■ 1.", "■ 2.", "判定: 「", "順位の当たり具合（50%", "捕まえた割合"):
                self.assertNotIn(word, text)
            self.assertEqual(os.listdir(d), [])
            # 60件に満たなければ回さない（集計は書かない）
            code, text = call(few, *base)
            self.assertEqual(code, 1)
            self.assertIn("本番は回さない", text)
            self.assertNotIn("■ 2. 判定", text)
            self.assertEqual(os.listdir(d), [])
            code, text = call(full, *base)
            self.assertEqual(code, 0)
            for word in ("■ 1. 大負けで終わった取引の数", "■ 2. 判定", "判定: 「"):
                self.assertIn(word, text)
            with open(out, encoding="utf-8") as fh:
                res = json.load(fh)
            for key in ("decided", "verdict", "scene", "trade", "warn", "marks", "others", "population"):
                self.assertIn(key, res)
            self.assertEqual(res["decided"]["boot"], 30)
            self.assertEqual(res["counts"][ALL_SET]["used"], int(rows.sum()))
            self.assertIn(f"判定: 「{res['verdict']['text']}」", text)
            # 2回目は回さない（実データの成績を出すのは 1回だけ）
            code, text = call(full, *base)
            self.assertEqual(code, 1)
            self.assertIn("1回だけ", text)
            self.assertNotIn("■ 2. 判定", text)


class TestRulerAndSelfcheck(unittest.TestCase):
    def test_ruler_small(self):
        kw = dict(reps=30, seed=7, which=(0, 1, 2), trades=1500)
        out = M.ruler(2, 1, **kw)
        self.assertEqual(list(out["worlds"]), ["0", "1", "2"])
        self.assertEqual((out["n"], out["trades"], out["line"], out["need"]), (2, 1500, [0, 1], 60))
        self.assertEqual([w["line"] for w in out["worlds"].values()], [True, True, False])
        for w in out["worlds"].values():
            self.assertEqual(w["runs"] + w["short"], 2)
        w = out["worlds"]["1"]
        self.assertEqual(w["runs"], 2)
        self.assertEqual(set(w["parts"]), {"rough", "gain", "days", "twin"})
        self.assertEqual(set(w["caps"]), set(w["parts"]))
        self.assertEqual(sum(w["texts"].values()), 2)
        for p in w["parts"].values():
            self.assertGreater(p["se"], 0.0)
            self.assertGreaterEqual(p["se"] + 1e-12, max(p["se_month"], p["se_week"]) - 1e-9)
            self.assertTrue(np.isfinite(p["truth"]))
        self.assertTrue(0.0 <= w["assume_power"] <= 100.0)
        self.assertIsInstance(out["pass_se"], bool)
        self.assertIsInstance(out["pass_false"], bool)
        again = M.ruler(2, 1, **kw)
        self.assertEqual(json.dumps(E134._plain(out), sort_keys=True), json.dumps(E134._plain(again), sort_keys=True))
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report_ruler(out)
        text = buf.getvalue()
        for word in ("物差しの確かめ", "同じ良さの点どうし（本当の差は 0）", "（参考。線には入れない）", "60件に届いた回", "正規で近似"):
            self.assertIn(word, text)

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
