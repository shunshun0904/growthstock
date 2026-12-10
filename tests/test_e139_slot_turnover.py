#!/usr/bin/env python3
"""
実験139（research/exp/e139_slot_turnover.py。買った後、+10% の指値に届く前に含み益が +5〜8% で引けたら翌朝売る売り方を、
同時に3銘柄までの枠の模擬で、資金の回転まで入れて今の売り方と比べる）の部品。データには触らない（手で作った候補の表と、
型の分かっている作りものの候補の表で確かめる）。

- 決めたこと: 枠の数・その日の上位の件数・買いの規則の線・場面の帯・買い方の形と売り方の並び・判定の線
- 売り方: 今の売り方は、指値に届いた日の翌営業日から枠が空く（届かなければ 21日目から）。早く売る売り方は、最初の場面の日の
  翌朝に売り、その翌営業日から枠が空く（売った朝に次を買える約束なら、その朝から）。帯は下の端を含み、上の端を含まない。
  指値に届いた日より後の日は場面にならない。後の日の値を変えても、それより前の場面の日は変わらない。早く売っても、枠が空くのは
  今の売り方より遅くならない
- 買う順: 選定日・百分位の最小の高い順・スコアの高い順。その日の上位だけ。線に届かない行・模擬に入れない行は入らない
- 枠の模擬: 手で数えた例と合う（先着・空きが無ければ見送り・月の上限）。research/live_track.py の simulate と同じ取引を買う
- 差の内訳: 合計 = 取引ごとの分 + 回転の分。手で数えた例と合う。回転の分の見積もり = 件数 × 候補の平均
- 誤差: 月を単位にした標準誤差が手の計算と合う。月の引き直しは、種が同じなら同じ数・月をそのまま並べれば じかの数と同じ・
  枠が十分にあって取引どうしが絡まないときは、月を単位にした標準誤差とほぼ同じ
- 判定と読み方: 標準誤差の 2倍を超えたときだけ「上がる」「下がる」。見積もりの読み方は線の手前だけ「あっても小さい」
- 目安（枠がいつも埋まるとき）と、複利で回した資産: 手の計算と合う
- 作りものの世界: 買う日の並びは決めたとおり（日の順・その日の中の順位）。候補の表は決めたとおりの形で、種が同じなら同じ。
  買ってすぐが伸びる世界では、指値に届く割合が上がる
- 一通り: 全部の買い方の形 × 売り方が回り、判定の言葉が決めた中にある。報告と集計に銘柄コードが出ない。物差しの確かめと
  部品の確かめが回る

  python3 -m unittest tests.test_e139_slot_turnover
"""
import io
import json
import os
import re
import sys
import unittest
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import e134_cluster_candidates as E134  # noqa: E402
import e139_slot_turnover as M  # noqa: E402
import live_track as LT  # noqa: E402

HOLD = M.HOLD


def book(day, hit_day, base_ret, early_ret=None, gain=None, pmin=None, score=None, live=None, months=2, month_days=21):
    """手で作る候補の表。早く売ったときの損益は、どの日に売っても early_ret（渡さなければ今の売り方と同じ）。"""
    day = np.asarray(day, dtype=np.int64)
    n = len(day)
    R = np.repeat(np.asarray(base_ret, dtype=float)[:, None], HOLD, axis=1)
    if early_ret is not None:
        R[:, 1:] = np.asarray(early_ret, dtype=float)[:, None]
    return M.Book(day=day, pmin=np.full(n, 99.0) if pmin is None else np.asarray(pmin, dtype=float),
                  score=np.zeros(n) if score is None else np.asarray(score, dtype=float),
                  live=np.ones(n, dtype=bool) if live is None else np.asarray(live, dtype=bool), R=R,
                  hit_day=np.asarray(hit_day, dtype=np.int64),
                  gain=np.zeros((n, HOLD - 1)) if gain is None else np.asarray(gain, dtype=float),
                  month_of_day=np.arange(months * month_days) // month_days,
                  period_of_month=np.array([f"P{m // 6 + 1}" for m in range(months)], dtype=object))


def gains(n, at):
    """含み益の表。at = {行: {日: 含み益}}。"""
    g = np.zeros((n, HOLD - 1))
    for i, days in at.items():
        for k, v in days.items():
            g[i, k - 1] = v
    return g


class TestDecided(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((M.SLOTS, M.TOP_K, M.HOLD, M.MONTH_DAYS), (3, 2, 20, 21))
        self.assertEqual((M.LINE, M.NEAR, M.LIMIT), (95.0, 85.0, 10.0))
        self.assertEqual(M.ZONE, (5.0, 8.0))
        self.assertEqual(M.NEIGHBORS, ((3.0, 5.0), (8.0, 10.0)))
        self.assertEqual(M.Z, 2.0)
        self.assertEqual(len({M.FULL, M.TAKEN, M.CAPPED}), 3)

    def test_forms_and_exits(self):
        self.assertEqual([f.key for f in M.FORMS], ["live", "cap2", "slot1", "slot2", "near", "all"])
        live = M.FORMS[0]
        self.assertEqual((live.line, live.top_k, live.slots, live.cap), (LT.AGREE_PCT, LT.TOP_K, LT.SLOTS, 0))
        by = {f.key: f for f in M.FORMS}
        self.assertEqual((by["cap2"].cap, by["slot1"].slots, by["slot2"].slots, by["near"].line), (2, 1, 2, 85.0))
        self.assertTrue(np.isneginf(by["all"].line))
        self.assertEqual([e.key for e in M.EXITS], ["z58", "z35", "z810", "z58m"])
        self.assertEqual(M.MAIN_EXIT, "z58")
        ex = {e.key: e for e in M.EXITS}
        self.assertEqual((ex["z58"].zone, ex["z58"].same_morning, ex["z58m"].zone, ex["z58m"].same_morning),
                         (M.ZONE, False, M.ZONE, True))
        self.assertIn(M.JUDGED_FORM, by)


class TestPlans(unittest.TestCase):
    def setUp(self):
        # 行0: 3日目に +6% → 早く売る。行1: 2日目に指値に届く（場面なし）。行2: 届かず場面もなし。
        # 行3: 4日目に指値に届き、5日目に +6%（届いた後なので場面にならない）。行4: ちょうど +5%（入る）と +8%（入らない）
        g = gains(5, {0: {3: 6.0, 7: 7.0}, 3: {5: 6.0}, 4: {2: 8.0, 6: 5.0}})
        self.B = book(day=[0, 0, 1, 2, 3], hit_day=[9, 2, 21, 4, 21], base_ret=[10.0, 10.0, -3.0, 10.0, 1.0],
                      early_ret=[6.5, 10.0, -3.0, 10.0, 5.5], gain=g)

    def test_plan_base(self):
        p = M.plan_base(self.B)
        self.assertEqual(p.cycle.tolist(), [9, 2, 20, 4, 20])
        self.assertEqual(p.ret.tolist(), [10.0, 10.0, -3.0, 10.0, 1.0])
        self.assertFalse(p.early.any())

    def test_scene_days(self):
        self.assertEqual(M.scene_days(self.B, M.ZONE).tolist(), [3, 0, 0, 0, 6])
        self.assertEqual(M.scene_days(self.B, (8.0, 10.0)).tolist(), [0, 0, 0, 0, 2])

    def test_scene_uses_only_past_days(self):
        g = self.B.gain.copy()
        g[:, 10:] = 6.0
        B2 = book(day=self.B.day, hit_day=self.B.hit_day, base_ret=self.B.R[:, 0], gain=g)
        k1, k2 = M.scene_days(self.B, M.ZONE), M.scene_days(B2, M.ZONE)
        early = (k1 >= 1) & (k1 <= 10)
        self.assertEqual(k1[early].tolist(), k2[early].tolist())
        self.assertTrue((k2[~early] == 0).all() or (k2[~early][k2[~early] > 0] > 10).all())

    def test_plan_exit(self):
        ex = M.EXITS[0]
        p = M.plan_exit(self.B, ex)
        self.assertEqual(p.early.tolist(), [True, False, False, False, True])
        self.assertEqual(p.ret.tolist(), [6.5, 10.0, -3.0, 10.0, 5.5])
        self.assertEqual(p.cycle.tolist(), [4, 2, 20, 4, 7])          # 場面の日 + 1。場面が無ければ今の売り方のまま
        m = M.plan_exit(self.B, M.EXITS[3])
        self.assertEqual(m.cycle.tolist(), [3, 2, 20, 4, 6])          # 売った朝に次を買える約束
        self.assertEqual(m.ret.tolist(), p.ret.tolist())

    def test_early_never_frees_later(self):
        for seed in (1, 2):
            B = M.synth_book(seed)
            base = M.plan_base(B)
            for ex in M.EXITS:
                p = M.plan_exit(B, ex)
                self.assertTrue((p.cycle <= base.cycle).all())
                self.assertTrue((p.ret[~p.early] == base.ret[~p.early]).all())
                self.assertTrue((B.hit_day[p.early] > M.scene_days(B, ex.zone)[p.early]).all())


class TestPickOrder(unittest.TestCase):
    def test_order_and_top_k(self):
        B = book(day=[2, 0, 0, 0, 2, 1, 0, 3], hit_day=[21] * 8, base_ret=[0.0] * 8,
                 pmin=[96, 97, 99, 97, 98, 90, 96, np.nan], score=[0, 1, 0, 2, 0, 0, 9, 0],
                 live=[True, True, True, True, True, True, True, True])
        form = M.Form("t", "", 95.0, 2, 3)
        self.assertEqual(M.pick_order(B, form).tolist(), [2, 3, 4, 0])     # 0日目: 99 → 97（スコア 2）。2日目: 98 → 96
        self.assertEqual(M.pick_order(B, M.Form("t", "", 95.0, 3, 3)).tolist(), [2, 3, 1, 4, 0])
        self.assertEqual(M.pick_order(B, M.Form("t", "", 85.0, 1, 3)).tolist(), [2, 5, 4])
        self.assertEqual(M.pick_order(B, M.Form("t", "", 99.5, 2, 3)).tolist(), [])

    def test_live_only(self):
        B = book(day=[0, 0, -1], hit_day=[21] * 3, base_ret=[0.0] * 3, pmin=[99, 98, 99.9], live=[True, True, False])
        self.assertEqual(M.pick_order(B, M.FORMS[0]).tolist(), [0, 1])
        self.assertEqual(B.month.tolist(), [0, 0, -1])

    def test_same_as_live_track_decide_order(self):
        rng = np.random.default_rng(0)
        n = 60
        day = rng.integers(0, 12, n)
        pmin = rng.choice([95.0, 96.0, 97.0, 98.0], n)
        score = rng.random(n)
        B = book(day=day, hit_day=[21] * n, base_ret=[0.0] * n, pmin=pmin, score=score)
        o = M.pick_order(B, M.FORMS[0])
        df = pd.DataFrame({"i": np.arange(n), "Date": day, "p_min": pmin, "s": score})
        want = (df.sort_values(["Date", "p_min", "s"], ascending=[True, False, False]).groupby("Date").head(M.TOP_K)["i"].tolist())
        self.assertEqual(o.tolist(), want)


class TestSlotRun(unittest.TestCase):
    def test_one_slot_by_hand(self):
        # 0日目の候補を 1日目に買い、枠は 1 + 3 = 4日目から空く。1・2日目の候補（2・3日目に買う）は見送り、3日目の候補は買える
        s = M.slot_run(np.array([0, 1, 2, 3]), np.array([3, 5, 5, 5]), 1)
        self.assertEqual(s.tolist(), [M.TAKEN, M.FULL, M.FULL, M.TAKEN])

    def test_three_slots_first_come(self):
        s = M.slot_run(np.array([0, 0, 0, 0, 1, 2]), np.array([20, 20, 1, 20, 20, 20]), 3)
        self.assertEqual(s.tolist(), [M.TAKEN, M.TAKEN, M.TAKEN, M.FULL, M.TAKEN, M.FULL])

    def test_month_cap(self):
        day = np.array([0, 1, 2, 3, 25, 26])
        month = np.array([0, 0, 0, 0, 1, 1])
        s = M.slot_run(day, np.full(6, 1), 3, month, 2)
        self.assertEqual(s.tolist(), [M.TAKEN, M.TAKEN, M.CAPPED, M.CAPPED, M.TAKEN, M.TAKEN])
        # 枠が満杯で見送った候補は、月の上限に数えない
        s = M.slot_run(np.array([0, 0, 1, 2]), np.array([20, 20, 20, 20]), 1, np.zeros(4, dtype=int), 2)
        self.assertEqual(s.tolist(), [M.TAKEN, M.FULL, M.FULL, M.FULL])

    def test_same_as_live_track_simulate(self):
        t0 = pd.Timestamp("2000-01-03")
        for seed in (11, 12):
            B = M.synth_book(seed)
            days = [t0 + pd.Timedelta(days=i) for i in range(B.n_days + HOLD + 2)]
            dates = np.array(days, dtype="datetime64[ns]")[B.day]
            for f in (M.FORMS[0], M.Form("a", "", M.LINE, 2, 1), M.Form("b", "", M.LINE, 1, 2)):
                same, n = M.same_as_simulate(B, f, dates, days)
                self.assertGreater(n, 50)
                self.assertEqual(same, n)


class TestSplit(unittest.TestCase):
    def setUp(self):
        # 枠は1つ。X（0日目。今の売り方は 20日ふさぐ・+10%。早く売れば 3日目の場面で売って +6%）、Y（5日目・−4%）、Z（25日目・+2%）
        g = gains(3, {0: {3: 6.0}})
        self.B = book(day=[0, 5, 25], hit_day=[21, 21, 21], base_ret=[10.0, -4.0, 2.0], early_ret=[6.0, -4.0, 2.0], gain=g)
        self.form = M.Form("one", "", M.LINE, 2, 1)

    def test_by_hand(self):
        B, form = self.B, self.form
        o = M.pick_order(B, form)
        base, alt = M.plan_base(B), M.plan_exit(B, M.EXITS[0])
        sa = M.slot_run(B.day[o], base.cycle[o], 1)
        sb = M.slot_run(B.day[o], alt.cycle[o], 1)
        self.assertEqual(sa.tolist(), [M.TAKEN, M.FULL, M.TAKEN])      # 今の売り方: Y は見送り
        self.assertEqual(sb.tolist(), [M.TAKEN, M.TAKEN, M.TAKEN])     # 早く売る: X の枠が 5日目から空くので Y も買える
        d = M.split_diff(base, alt, o, sa, sb, B.month[o], 1, B.n_months)
        self.assertEqual(d["trade"].tolist(), [-4.0, 0.0])             # X を +6% で売った分（+10% を逃した）
        self.assertEqual(d["turn"].tolist(), [-4.0, 0.0])              # Y の損益
        self.assertEqual(d["total"].tolist(), [-8.0, 0.0])
        trade, turn, est = M.split_sums(base.ret[o], alt.ret[o], sa == M.TAKEN, sb == M.TAKEN)
        self.assertEqual((trade, turn), (-4.0, -4.0))
        self.assertAlmostEqual(est, -4.0)                               # 1件 × 今の売り方では買えなかった候補（Y だけ）の平均

    def test_run_form_matches(self):
        r = M.run_form(self.B, self.form, M.EXITS[:1], 0)
        e = r["exits"]["z58"]
        self.assertEqual((r["picks"], r["base"]["n"], r["base"]["full"], e["alt"]["n"]), (3, 2, 1, 3))
        self.assertEqual((e["both"], e["only_alt"], e["only_base"], e["changed"]), (2, 1, 0, 1))
        self.assertAlmostEqual(e["parts"]["total"]["mean"], -8.0 / 2)   # 月は 2つ
        self.assertAlmostEqual(e["parts"]["trade"]["mean"], -2.0)
        self.assertAlmostEqual(e["parts"]["turn"]["mean"], -2.0)
        self.assertAlmostEqual(e["changed_mean"], -4.0)
        self.assertAlmostEqual(e["changed_days"], 20.0 - 4.0)
        self.assertAlmostEqual(e["only_alt_mean"], -4.0)
        self.assertAlmostEqual(e["est_turn"]["mean"], -4.0 / 1 / 2)
        self.assertEqual(e["est_turn"]["skip_n"], 1)
        self.assertAlmostEqual(e["est_turn"]["skip_mean_alt"], -4.0)
        self.assertAlmostEqual(e["est_turn"]["pick_mean_alt"], 4.0 / 3.0)
        self.assertAlmostEqual(r["base"]["monthly"], (10.0 + 2.0) / 1 / 2)
        self.assertAlmostEqual(e["alt"]["monthly"], (6.0 - 4.0 + 2.0) / 1 / 2)
        self.assertAlmostEqual(e["alt"]["monthly"] - r["base"]["monthly"], e["parts"]["total"]["mean"])
        # 手数料・すべり: 余分に買えた 1件 × 1往復 0.5% ÷ 枠 ÷ 月
        self.assertAlmostEqual(e["costs"]["0.5"], -4.0 - 0.5 * 1 / 1 / 2)

    def test_identity_on_synth(self):
        for seed in (3, 4):
            B = M.synth_book(seed)
            for form in (M.FORMS[0], M.FORMS[1], M.FORMS[2]):
                o = M.pick_order(B, form)
                base = M.plan_base(B)
                month = B.month[o]
                sa = M.slot_run(B.day[o], base.cycle[o], form.slots, month, form.cap)
                r = M.run_form(B, form, M.EXITS, 0)
                for ex in M.EXITS:
                    p = M.plan_exit(B, ex)
                    sb = M.slot_run(B.day[o], p.cycle[o], form.slots, month, form.cap)
                    d = M.split_diff(base, p, o, sa, sb, month, form.slots, B.n_months)
                    np.testing.assert_allclose(d["total"], d["trade"] + d["turn"], atol=1e-12)
                    e = r["exits"][ex.key]
                    self.assertAlmostEqual(d["total"].mean(), e["alt"]["monthly"] - r["base"]["monthly"], places=10)
                    self.assertEqual(e["both"] + e["only_base"], r["base"]["n"])
                    self.assertEqual(e["both"] + e["only_alt"], e["alt"]["n"])

    def test_same_plan_gives_zero(self):
        B = M.synth_book(5)
        e = M.run_form(B, M.FORMS[0], (M.Exit("never", "", (1e6, 2e6)),), 30, 1)["exits"]["never"]
        self.assertEqual((e["changed"], e["only_alt"], e["only_base"]), (0, 0, 0))
        for k in ("total", "trade", "turn"):
            self.assertEqual(e["parts"][k]["mean"], 0.0)
            self.assertEqual(e["parts"][k]["se_boot"], 0.0)
        self.assertEqual(e["est_turn"]["mean"], 0.0)


class TestEstimate(unittest.TestCase):
    def test_split_sums_by_hand(self):
        # 候補 6件。a は 0・1・2 を買い、b は 0・1・3・4 を買う（2 は a だけ、3・4 は b だけ、5 はどちらも買えない）
        ra = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        rb = np.array([1.5, 2.0, 9.0, 0.0, 8.0, -2.0])
        ta = np.array([True, True, True, False, False, False])
        tb = np.array([True, True, False, True, True, False])
        trade, turn, est = M.split_sums(ra, rb, ta, tb)
        self.assertAlmostEqual(trade, 0.5)
        self.assertAlmostEqual(turn, (0.0 + 8.0) - 3.0)
        # 2件 × a では買えなかった候補（3・4・5）の b の平均 − 1件 × b では買えなかった候補（2・5）の a の平均
        self.assertAlmostEqual(est, 2 * (0.0 + 8.0 - 2.0) / 3 - 1 * (3.0 + 6.0) / 2)

    def test_no_swap_is_zero(self):
        ra = np.array([1.0, 2.0, 3.0])
        t = np.array([True, False, True])
        self.assertEqual(M.split_sums(ra, ra + 1.0, t, t), (2.0, 0.0, 0.0))
        e = np.zeros(0)
        self.assertEqual(M.split_sums(e, e, e.astype(bool), e.astype(bool)), (0.0, 0.0, 0.0))

    def test_unbiased_without_selection(self):
        # どの候補を買えるかが損益と無関係なら、見積もりの平均は、じかの回転の分の平均と合う（散らばりはずっと小さい）
        rng = np.random.default_rng(0)
        direct, est = [], []
        for _ in range(4000):
            ra = rng.normal(1.0, 10.0, 60)
            rb = ra + rng.normal(0.5, 3.0, 60)
            ta = rng.random(60) < 0.4
            tb = ta.copy()
            flip = rng.random(60) < 0.15
            tb[flip] = ~tb[flip]
            _, turn, e = M.split_sums(ra, rb, ta, tb)
            direct.append(turn)
            est.append(e)
        direct, est = np.array(direct), np.array(est)
        self.assertAlmostEqual(direct.mean(), est.mean(), delta=4 * direct.std() / np.sqrt(len(direct)))
        self.assertLess(est.std(), 0.6 * direct.std())


class TestErrors(unittest.TestCase):
    def test_mean_se(self):
        m, se = M.mean_se(np.array([1.0, 2.0, 3.0, 6.0]))
        self.assertAlmostEqual(m, 3.0)
        self.assertAlmostEqual(se, np.std([1.0, 2.0, 3.0, 6.0], ddof=1) / 2.0)
        self.assertTrue(np.isnan(M.mean_se(np.array([1.0]))[1]))

    def test_part_stats_takes_larger_se(self):
        x = np.array([1.0, -1.0, 2.0, 0.0, 3.0, 1.0, -2.0, 0.0, 1.0, 1.0, 0.0, 2.0])
        per = np.array(["P1"] * 6 + ["P2"] * 6, dtype=object)
        _, se_month = M.mean_se(x)
        small = M.part_stats(x, np.array([0.0, 0.01, -0.01]), per)
        self.assertAlmostEqual(small["se"], se_month)
        big = M.part_stats(x, np.array([-5.0, 5.0, 0.0]), per)
        self.assertAlmostEqual(big["se"], 5.0)
        self.assertEqual((big["ups"], big["n_periods"]), (2, 2))
        self.assertAlmostEqual(big["periods"]["P1"], 1.0)
        self.assertAlmostEqual(big["z"], x.mean() / 5.0)
        none = M.part_stats(x, None, per)
        self.assertAlmostEqual(none["se"], se_month)

    def test_boot_deterministic_and_identity(self):
        B = M.synth_book(6)
        form = M.FORMS[0]
        o = M.pick_order(B, form)
        base = M.plan_base(B)
        plans = [M.plan_exit(B, ex) for ex in M.EXITS[:2]]
        a = M.boot_months(B.day[o], B.month[o], base, plans, o, form.slots, 0, B.month_len, 40, 7)
        b = M.boot_months(B.day[o], B.month[o], base, plans, o, form.slots, 0, B.month_len, 40, 7)
        c = M.boot_months(B.day[o], B.month[o], base, plans, o, form.slots, 0, B.month_len, 40, 8)
        self.assertEqual(a.shape, (40, 2, 4))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        np.testing.assert_allclose(a[:, :, 0], a[:, :, 1] + a[:, :, 2], atol=1e-12)
        same = M.boot_months(B.day[o], B.month[o], base, plans, o, form.slots, 0, B.month_len,
                             seqs=np.arange(B.n_months)[None, :])[0]
        r = M.run_form(B, form, M.EXITS[:2], 0)
        for j, ex in enumerate(M.EXITS[:2]):
            e = r["exits"][ex.key]
            want = [e["parts"]["total"]["mean"], e["parts"]["trade"]["mean"], e["parts"]["turn"]["mean"], e["est_turn"]["mean"]]
            np.testing.assert_allclose(same[j], want, atol=1e-12)

    def test_boot_matches_month_se_without_slot_interaction(self):
        # 枠が十分にあれば、月ごとの差は月の並びに依らない → 引き直しの標準誤差 ≒ 月を単位にした標準誤差 × √((M−1)/M)
        B = M.synth_book(7)
        r = M.run_form(B, M.Form("wide", "", M.LINE, M.TOP_K, 60), M.EXITS[:1], 1500, 3)
        p = r["exits"]["z58"]["parts"]["total"]
        self.assertEqual(r["base"]["n"], r["picks"])
        m = B.n_months
        self.assertAlmostEqual(p["se_boot"] / p["se_month"], np.sqrt((m - 1) / m), delta=0.08)
        self.assertEqual(r["exits"]["z58"]["parts"]["turn"]["mean"], 0.0)

    def test_judge(self):
        self.assertEqual(M.judge(1.01, 0.5), "上がる")
        self.assertEqual(M.judge(1.0, 0.5), "どちらとも言えない")
        self.assertEqual(M.judge(-1.01, 0.5), "下がる")
        self.assertEqual(M.judge(0.3, 0.5), "どちらとも言えない")
        self.assertEqual(M.judge(1.0, float("nan")), "判定できない")
        self.assertEqual(M.judge(1.0, 0.0), "判定できない")

    def test_read_small(self):
        self.assertEqual(M.read_small(0.0, 0.05, small=0.3), "回転の効き目は、あっても小さい")
        self.assertEqual(M.read_small(0.2, 0.05, small=0.3), "回転の効き目が小さいとは言えない")
        self.assertEqual(M.read_small(-0.5, 0.5, small=0.3), "回転の効き目が小さいとは言えない")
        self.assertEqual(M.read_small(float("nan"), 0.1), "読めない")


class TestFullRateAndEquity(unittest.TestCase):
    def test_full_rate_by_hand(self):
        B = book(day=[0, 1, 25], hit_day=[4, 21, 21], base_ret=[10.0, -2.0, 1.0], early_ret=[10.0, 6.0, 1.0],
                 gain=gains(3, {1: {2: 6.0}}))
        base, alt = M.plan_base(B), M.plan_exit(B, M.EXITS[0])
        f = M.full_rate(np.arange(3), B.month, base, alt, B.n_months, 200, 1)
        self.assertEqual((f["n"], f["early"]), (3, 1))
        self.assertAlmostEqual(f["base"], (10.0 - 2.0 + 1.0) / (4 + 20 + 20) * 21)
        self.assertAlmostEqual(f["alt"], (10.0 + 6.0 + 1.0) / (4 + 3 + 20) * 21)
        self.assertAlmostEqual(f["diff"], f["alt"] - f["base"])
        self.assertGreaterEqual(f["se"], 0.0)
        same = M.full_rate(np.arange(3), B.month, base, base, B.n_months, 200, 1)
        self.assertAlmostEqual(same["diff"], 0.0)
        self.assertAlmostEqual(same["se"], 0.0)
        self.assertEqual(M.full_rate(np.zeros(0, dtype=int), B.month, base, alt, B.n_months, 10, 1)["n"], 0)

    def test_equity(self):
        one = np.array([True])
        self.assertAlmostEqual(M.equity_end(np.array([0]), np.array([5]), np.array([30.0]), one, 3), 1.1)
        two = np.array([True, True])
        # 枠1つで続けて 2回 +10% → 複利で 1.21。同じ日に 2枠なら、それぞれ資産の半分 → 1.10
        self.assertAlmostEqual(M.equity_end(np.array([0, 10]), np.array([5, 5]), np.array([10.0, 10.0]), two, 1), 1.21)
        self.assertAlmostEqual(M.equity_end(np.array([0, 0]), np.array([5, 5]), np.array([10.0, 10.0]), two, 2), 1.10)
        self.assertAlmostEqual(M.equity_end(np.array([0, 10]), np.array([5, 5]), np.array([0.0, 0.0]), two, 3), 1.0)
        self.assertAlmostEqual(M.equity_end(np.array([0, 10]), np.array([5, 5]), np.array([10.0, 10.0]),
                                            np.array([True, False]), 1), 1.10)


class TestSynth(unittest.TestCase):
    def test_stream(self):
        rng = np.random.default_rng(0)
        day, rank = M.synth_stream(rng, 840, **M.STREAM)
        self.assertTrue((np.diff(day) >= 0).all())
        self.assertTrue(set(rank.tolist()) <= {1, 2})
        first = np.r_[True, day[1:] != day[:-1]]
        self.assertTrue((rank[first] == 1).all())
        self.assertTrue((rank[~first] == 2).all())
        self.assertTrue((np.bincount(day).max()) <= 2)
        n = [len(M.synth_stream(np.random.default_rng(s), 840, **M.STREAM)[0]) for s in range(30)]
        m = [len(M.synth_stream(np.random.default_rng(s), 840, **M.STREAM_NEAR)[0]) for s in range(30)]
        self.assertTrue(110 < np.mean(n) < 240)
        self.assertTrue(450 < np.mean(m) < 800)

    def test_book_shape(self):
        B = M.synth_book(1)
        n = len(B)
        self.assertEqual(B.R.shape, (n, HOLD))
        self.assertEqual(B.gain.shape, (n, HOLD - 1))
        self.assertEqual((B.n_days, B.n_months), (40 * 21, 40))
        self.assertTrue(((B.hit_day >= 1) & (B.hit_day <= HOLD + 1)).all())
        self.assertTrue((B.R[B.hit_day <= HOLD, 0] == M.LIMIT).all())
        self.assertTrue((B.R[B.hit_day > HOLD, 0] < M.LIMIT + 1e-9).all())
        self.assertTrue(B.live.all())
        self.assertEqual(B.month_len.tolist(), [21] * 40)
        self.assertTrue((B.month == B.day // 21).all())
        self.assertEqual(len(B.period_of_month), 40)
        B2 = M.synth_book(1)
        np.testing.assert_array_equal(B.R, B2.R)
        np.testing.assert_array_equal(B.day, B2.day)
        self.assertFalse(np.array_equal(B.R[:20], M.synth_book(2).R[:20]))

    def test_early_world_hits_more(self):
        hit = lambda kw: np.mean([(M.synth_book(s, **kw).hit_day <= HOLD).mean() for s in range(40, 52)])   # noqa: E731
        self.assertGreater(hit({"early": 1.0}), hit({}) + 0.05)

    def test_worlds(self):
        keys = [k for k, _, _ in M.WORLDS]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertIn("null", keys)
        for _, _, kw in M.WORLDS:
            self.assertGreater(len(M.synth_book(9, **kw)), 20)


class TestRunAndReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.B = M.synth_book(21)
        cls.res = M.run(cls.B, reps=30, seed=2)

    def test_structure(self):
        res = self.res
        self.assertEqual(list(res["forms"]), [f.key for f in M.FORMS])
        for r in res["forms"].values():
            self.assertEqual(list(r["exits"]), [e.key for e in M.EXITS])
            self.assertEqual(r["base"]["n"] + r["base"]["full"] + r["base"]["capped"], r["picks"])
        self.assertEqual(set(res["verdict"]), {"total", "turn", "trade", "est_turn"})
        words = {"上がる", "下がる", "どちらとも言えない", "判定できない"}
        self.assertTrue({res["verdict"][k] for k in ("total", "turn", "trade")} <= words)
        self.assertEqual(res["decided"]["judged_form"], M.JUDGED_FORM)
        self.assertEqual((res["decided"]["n_days"], res["decided"]["n_months"]), (840, 40))
        for by_exit in res["full"].values():
            self.assertEqual(list(by_exit), [e.key for e in M.EXITS])

    def test_slots_and_cap_reduce_trades(self):
        f = self.res["forms"]
        self.assertLessEqual(f["slot1"]["base"]["n"], f["slot2"]["base"]["n"])
        self.assertLessEqual(f["slot2"]["base"]["n"], f["live"]["base"]["n"])
        self.assertLessEqual(f["cap2"]["base"]["n"], 2 * 40)
        self.assertEqual(f["live"]["base"]["capped"], 0)

    def test_same_morning_never_buys_less_room(self):
        # 売った朝に次を買える約束のほうが、枠をふさぐ日数は短い
        e = self.res["forms"]["live"]["exits"]
        self.assertLessEqual(e["z58m"]["alt"]["cycle"], e["z58"]["alt"]["cycle"] + 1e-9)

    def test_workers_same(self):
        two = M.run(self.B, forms=M.FORMS[:2], exits=M.EXITS[:1], reps=10, seed=2, workers=2)
        one = M.run(self.B, forms=M.FORMS[:2], exits=M.EXITS[:1], reps=10, seed=2, workers=1)
        self.assertEqual(json.dumps(E134._plain(two), sort_keys=True), json.dumps(E134._plain(one), sort_keys=True))

    def test_report_has_no_codes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report(self.res)
            M.report_form(M.run_form(self.B, M.FORMS[0], a_only=True), a_only=True)
        text = buf.getvalue()
        self.assertIn("【判定】", text)
        self.assertIn("■ 判定", text)
        self.assertIn("回転の分", text)
        dump = json.dumps(E134._plain(self.res), ensure_ascii=False)
        for blob in (text, dump):
            self.assertIsNone(re.search(r"S\d{4}", blob))
            self.assertNotIn("Code", blob)
            self.assertNotIn("2000-01", blob)

    def test_a_only_has_no_alt_side(self):
        r = M.run_form(self.B, M.FORMS[0], a_only=True)
        self.assertEqual(r["exits"], {})
        self.assertGreater(r["base"]["n"], 0)

    def test_brief(self):
        b = M.brief(self.res)
        for k in ("picks", "n_base", "n_alt", "total_mean", "total_se_month", "total_se_boot", "turn_mean", "trade_mean",
                  "est_mean", "est_se"):
            self.assertIn(k, b)
        self.assertAlmostEqual(b["total_mean"], b["trade_mean"] + b["turn_mean"])


class TestRulerAndSelfcheck(unittest.TestCase):
    def test_ruler_small(self):
        out = M.ruler(6, 1, reps=20, seed=5, worlds=M.WORLDS[:2])
        self.assertEqual(list(out["worlds"]), ["null", "real"])
        for w in out["worlds"].values():
            self.assertEqual(set(w["parts"]), {"total", "trade", "turn"})
            for p in w["parts"].values():
                self.assertTrue(0.0 <= p["up"] <= 100.0 and 0.0 <= p["down"] <= 100.0)
                self.assertGreater(p["se"], 0.0)
            self.assertAlmostEqual(w["parts"]["total"]["truth"], w["parts"]["trade"]["truth"] + w["parts"]["turn"]["truth"])
        self.assertIsInstance(out["pass_se"], bool)
        self.assertIsInstance(out["pass_false_up"], bool)
        again = M.ruler(6, 1, reps=20, seed=5, worlds=M.WORLDS[:2])
        self.assertEqual(json.dumps(E134._plain(out), sort_keys=True), json.dumps(E134._plain(again), sort_keys=True))
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report_ruler(out)
        self.assertIn("物差しの確かめ", buf.getvalue())

    def test_rates(self):
        m = np.array([3.0, -3.0, 0.5, 0.0])
        self.assertEqual(M._rates(m, np.ones(4), 2.0), (25.0, 25.0))

    def test_selfcheck(self):
        lines = []
        self.assertTrue(M.selfcheck(seeds=(8,), note=lines.append))
        self.assertTrue(any("全部そろった" in x for x in lines))
        self.assertFalse(any(x.strip().startswith("×") for x in lines))


if __name__ == "__main__":
    unittest.main()
