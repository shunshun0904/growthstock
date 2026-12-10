#!/usr/bin/env python3
"""
実験140（research/exp/e140_exit_plus_line.py。買った後、含み益がプラスで引けた日の全部で、型の下落期待値が「売る線」を超えたら
翌朝売る売り方を、今の売り方と比べる）の部品。データには触らない（手で作った取引の表と、型の分かっている作りものの世界で確かめる）。

- 決めたこと: 含み益の帯・日の帯・判定の対象と買い方の形・売る線の高さ（4件に1件が主）・規則の並び・判定の線・乱数の数
- 場面: まだ指値に届いておらず、終値の含み益が 0% を超え +10% 未満。0% ちょうどは入れない。+3〜10% の帯は実験138 の場面と
  同じ。後の日の値を変えても、それより前の日の場面は変わらない
- 売る線: 取引ごとのいちばん高い点の、大きいほうから ⌈割合 × 件数⌉ 番目（場面の無い取引も件数に入れる）。場面のある取引が
  足りなければ「場面があれば売る」、過去の取引が足りなければ「売らない」。手で数えた例と合う。線は過去の取引だけで決まり、
  その期間の取引の値を変えても変わらない
- 規則: どの規則も、対象の取引の場面でだけ売る。線は「以上」で売る・「正なら売る」は 0 ちょうどでは売らない・予測の無い場面は
  売らない・期間ごとの線を使う。規則の姿・1取引あたりの数・上乗せの読みが、手で数えた例と合う
- 参考の数: 型を使わない地図・基準の確率（マス → 含み益の帯 → 全体の順に下がる）・帯をそろえた見分けの読みが、手の計算と合う
- 枠の模擬: 「売る」の表から作った売り方が手の例・実験139 の帯の売り方と合う。売り方をじかに受ける枠の模擬が実験139 と同じ数
- 型の予測: 測る取引の場面は実験138 の run_models と同じ数。線を決める過去の取引の予測は、その取引を測る取引に置いて回した
  数と同じ。並べて回しても同じ
- 作りものの世界: 取引の表と候補の表は同じ行の並び。対象は百分位の線と同じ
- 一通り: 売る線までの回し方は成績を持たない。規則の入れ子（線が高いほど売る取引が少ない）・一律の規則は型を使わない表と同じ数・
  判定の言葉が決めた中にある・報告と集計に銘柄コードが出ない。物差しの確かめと部品の確かめが回る

  python3 -m unittest tests.test_e140_exit_plus_line
"""
import functools
import io
import json
import os
import re
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import e134_cluster_candidates as E134  # noqa: E402
import e135_cluster_exit as E135  # noqa: E402
import e138_exit_before_reach as E8  # noqa: E402
import e139_slot_turnover as E9  # noqa: E402
import e140_exit_plus_line as M  # noqa: E402

HOLD = M.HOLD
MAIN, NOUP = E8.arm_key(M.MAIN), E8.arm_key(M.NOUP)
#: テスト用の粗い格子（速さのため）
LAM = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.05), 6)
ETA = np.round(np.arange(-1.6, 2.0 + 1e-9, 0.15), 6)
KW = dict(nus=(4.0,), lam=LAM, eta=ETA, pairs=400, seed=5, min_set=60)
NEAR_SET, PASS_SET, ALL_SET = E135.SET_NEAR, E135.SET_PASS, E135.SET_ALL


def table(n, at, fill=0.0):
    """(行, HOLD − 1) の表。at = {行: {日: 値}}。ほかは fill。"""
    g = np.full((n, HOLD - 1), fill, dtype=float)
    for i, days in at.items():
        for k, v in days.items():
            g[i, k - 1] = v
    return g


def trades(gain, hit_day=None, R=None, month=None, period="P", s=0.02):
    """手で作る取引の表。gain = (行, HOLD − 1) の終値の含み益（%）。買値は 100。R を渡さなければ全部 0。"""
    gain = np.asarray(gain, dtype=float)
    n = len(gain)
    C = np.column_stack([np.full(n, 100.0), 100.0 * (1.0 + gain / 100.0), 100.0 * (1.0 + gain[:, -1] / 100.0)])
    return E8.Trades(C=C, H=C[:, 1:].copy(), entry=np.full(n, 100.0),
                     s=np.full(n, s) if np.isscalar(s) else np.asarray(s, dtype=float),
                     R=np.zeros((n, HOLD)) if R is None else np.asarray(R, dtype=float),
                     hit_day=np.full(n, HOLD + 1, dtype=np.int64) if hit_day is None else np.asarray(hit_day, dtype=np.int64),
                     month=np.arange(n) if month is None else np.asarray(month),
                     period=np.full(n, period, dtype=object) if isinstance(period, str) else np.asarray(period, dtype=object))


def returns(n, wait, at):
    """損益の表。列 0 = 待った損益 wait、at = {行: {日: その日に売ると決めた損益}}。ほかの日は 0。"""
    R = np.zeros((n, HOLD))
    R[:, 0] = wait
    for i, days in at.items():
        for k, v in days.items():
            R[i, k] = v
    return R


def book(R, hit_day, gain, day=None, months=2, month_days=21):
    """手で作る候補の表（全部の行が規則を通る）。"""
    n = len(R)
    return E9.Book(day=np.arange(n, dtype=np.int64) if day is None else np.asarray(day, dtype=np.int64), pmin=np.full(n, 99.0),
                   score=np.zeros(n), live=np.ones(n, dtype=bool), R=np.asarray(R, dtype=float),
                   hit_day=np.asarray(hit_day, dtype=np.int64), gain=np.asarray(gain, dtype=float),
                   month_of_day=np.arange(months * month_days) // month_days,
                   period_of_month=np.array([f"P{m // 6 + 1}" for m in range(months)], dtype=object))


@functools.lru_cache(maxsize=None)
def world(seed=3, n=2500):
    """小さい作りものの世界（選定日は 2年ぶん。前向きの期間は 3つ。惜しい帯以上は 3割・通った行は 8%）。"""
    return M.synth_pair(n, seed, near=0.3, passed=0.08, min_past=300, start="2023-01-02", end="2024-12-31")


@functools.lru_cache(maxsize=None)
def models(seed=3):
    T, plan, sets, _ = world(seed)
    J = sets[NEAR_SET] & np.isfinite(T.s)
    return M.run_models(T, plan, M.plus_table(T), J, **KW)


@functools.lru_cache(maxsize=None)
def result(lines_only=False):
    T, plan, sets, B = world()
    return M.run(T, plan, sets, B, min_line_set=50, n_perm=100, n_perm_ref=50, reps=30, lines_only=lines_only, **KW)


class TestDecided(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(M.GAIN_BANDS, ((0.0, 1.0), (1.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 10.0)))
        self.assertEqual(M.DAY_BANDS, ((1, 5), (6, 10), (11, 15), (16, 19)))
        self.assertEqual((M.HOLD, M.LIMIT, M.LINE, M.NEAR), (20, 10.0, 95.0, 85.0))
        self.assertEqual((M.JUDGED, M.JUDGED_FORM), ("惜しい帯以上", "live"))
        self.assertEqual((M.MAIN, M.NOUP), (("t", "upd", "mix"), ("t", "noup", "mix")))
        self.assertEqual((M.SHARE, M.SHARES, M.MIN_LINE_SET, M.SHARE_TOL), (0.25, (0.10, 0.25, 0.50), 100, 10.0))
        self.assertIn(M.SHARE, M.SHARES)
        self.assertEqual((M.Z, M.Z_CELL, M.MIN_SOLD, M.PERM_P), (2.0, 4.0, 30, 0.025))
        self.assertEqual((M.N_PERM, M.N_PERM_REF, M.N_BOOT, M.BOOT_SEED), (10_000, 2000, 2000, 140))
        self.assertEqual((M.N_PAIRS, M.SIM_SEED), (E8.N_PAIRS, E8.SIM_SEED))
        self.assertEqual((M.N_PAIRS, M.SIM_SEED), (20_000, 138))
        self.assertEqual(M.CELL_MIN_N, 30)

    def test_rules(self):
        self.assertEqual([r.key for r in M.RULES], ["m25", "m10", "m50", "m0", "all", "g25", "g10", "g50", "n25", "n10", "n50"])
        self.assertEqual(M.MAIN_RULE, "m25")
        self.assertEqual((M.RULES[0].kind, M.RULES[0].share), ("model", M.SHARE))
        kinds = {r.key: (r.kind, r.share) for r in M.RULES if r.kind in ("model", "gain", "noup")}
        self.assertEqual(kinds, {"m25": ("model", 0.25), "m10": ("model", 0.10), "m50": ("model", 0.50), "g25": ("gain", 0.25),
                                 "g10": ("gain", 0.10), "g50": ("gain", 0.50), "n25": ("noup", 0.25), "n10": ("noup", 0.10),
                                 "n50": ("noup", 0.50)})
        self.assertEqual((M.RULE_BY_KEY["m0"].kind, M.RULE_BY_KEY["all"].kind), ("zero", "all"))
        self.assertEqual(len({r.ja for r in M.RULES}), len(M.RULES))
        self.assertEqual(M.SLOT_RULES[0], M.MAIN_RULE)
        self.assertTrue(set(M.SLOT_RULES) <= set(M.RULE_BY_KEY))
        self.assertEqual(M.GAPS[:2], (("m25", "g25"), ("m25", "n25")))
        for a, b in M.GAPS:
            self.assertIn(a, M.RULE_BY_KEY)
            self.assertIn(b, M.RULE_BY_KEY)
            if M.RULE_BY_KEY[b].kind in ("gain", "noup"):          # 同じ高さどうしを比べる
                self.assertEqual(M.RULE_BY_KEY[a].share, M.RULE_BY_KEY[b].share)

    def test_forms(self):
        self.assertEqual([f.key for f in M.FORMS], ["live", "cap2", "slot1", "slot2", "near"])
        self.assertEqual(M.FORMS[0].key, M.JUDGED_FORM)
        self.assertTrue(all(f.line >= M.NEAR for f in M.FORMS))       # 型の予測のある取引（惜しい帯以上）からだけ買う

    def test_names(self):
        self.assertEqual(M.line_key("model", 0.25), "model:0.25")
        self.assertEqual(M.line_key("gain", 0.10), "gain:0.1")
        self.assertEqual([M.band_name(i) for i in range(5)], ["+0〜1%", "+1〜3%", "+3〜5%", "+5〜8%", "+8〜10%"])
        self.assertEqual(M.day_name(0), "1〜5日目")
        self.assertEqual(M._share_ja(0.25), "4件に1件")


class TestScenes(unittest.TestCase):
    def test_plus_table_by_hand(self):
        g = table(4, {0: {1: 0.0, 2: 0.01, 3: 9.99, 4: 10.0, 5: -2.0}, 1: {1: 3.0, 2: 4.0, 3: 5.0}, 2: {19: 1.0}, 3: {1: 6.0}})
        X = SimpleNamespace(gain=g, hit_day=np.array([HOLD + 1, 2, HOLD + 1, 1]))
        want = table(4, {0: {2: 1, 3: 1}, 1: {1: 1}, 2: {19: 1}}).astype(bool)
        # 0% ちょうど・+10% ちょうど・マイナスは場面にならない。指値に届いた日（行1 は 2日目・行3 は 1日目）から後は場面にならない
        np.testing.assert_array_equal(M.plus_table(X), want)

    def test_same_scenes_as_e138_above_three(self):
        T, _, _, B = world()
        scene = M.plus_table(T)
        np.testing.assert_array_equal(scene, M.plus_table(B))
        np.testing.assert_array_equal(scene, E8.scene_table(T, (0.0, M.LIMIT)) & (T.gain > 0))
        band = M.gain_band(T.gain)
        self.assertTrue((band[scene] >= 0).all())
        for bi in (2, 3, 4):                                           # +3〜5%・+5〜8%・+8〜10% は実験138 の場面と同じ
            np.testing.assert_array_equal(scene & (band == bi), E8.scene_table(T, M.GAIN_BANDS[bi]))
        self.assertEqual(int(scene.sum()), sum(int((scene & (band == bi)).sum()) for bi in range(len(M.GAIN_BANDS))))

    def test_gain_band_edges(self):
        g = np.array([-1.0, 0.0, 1e-9, 0.999, 1.0, 2.999, 3.0, 4.999, 5.0, 7.999, 8.0, 9.999, 10.0, 12.0, np.nan])
        np.testing.assert_array_equal(M.gain_band(g), [-1, -1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, -1, -1, -1])
        self.assertEqual(M.gain_band(np.zeros((2, 3))).shape, (2, 3))

    def test_later_days_do_not_change_earlier_scenes(self):
        T, _, _, _ = world()
        g = T.gain.copy()
        g[:, 10:] = 5.0
        X = SimpleNamespace(gain=g, hit_day=T.hit_day)
        np.testing.assert_array_equal(M.plus_table(X)[:, :10], M.plus_table(T)[:, :10])


class TestLines(unittest.TestCase):
    def test_peak_of(self):
        score = np.array([[1.0, 5.0, np.nan], [2.0, 9.0, 3.0], [np.nan, np.nan, np.nan]])
        scene = np.array([[True, True, False], [True, False, True], [False, False, False]])
        np.testing.assert_array_equal(M.peak_of(score, scene), [5.0, 3.0, -np.inf])
        with self.assertRaises(ValueError):
            M.peak_of(score, np.array([[True, True, True], [False] * 3, [False] * 3]))
        self.assertEqual(len(M.peak_of(np.zeros((0, 3)), np.zeros((0, 3), dtype=bool))), 0)

    def test_line_at_by_hand(self):
        peak = np.array([5.0, 3.0, 9.0, 1.0, -np.inf, -np.inf, -np.inf, -np.inf])
        self.assertEqual(M.line_at(peak, 8, 0.25, 0), 5.0)             # ⌈0.25 × 8⌉ = 2番目
        self.assertEqual(M.line_at(peak, 8, 0.10, 0), 9.0)             # ⌈0.8⌉ = 1番目
        self.assertEqual(M.line_at(peak, 8, 0.50, 0), 1.0)             # 4番目
        self.assertEqual(M.line_at(peak[:4], 8, 0.50, 0), 1.0)         # 場面の無い取引は、渡さなくても同じ
        self.assertEqual(M.line_at(peak, 20, 0.25, 0), float("-inf"))  # 5番目は無い → 場面があれば売る
        self.assertEqual(M.line_at(peak, 8, 0.25, 9), float("inf"))    # 過去の取引が足りない → 売らない
        self.assertEqual(M.line_at(peak, 8, 0.0, 0), float("inf"))
        self.assertEqual(M.line_at(np.zeros(0), 0, 0.25, 0), float("inf"))

    def test_line_at_counts_exactly(self):
        rng = np.random.default_rng(0)
        for n_all, with_scene in ((30, 30), (40, 25), (339, 250), (1206, 900)):
            peak = rng.normal(size=with_scene)
            for share in M.SHARES:
                k = int(np.ceil(share * n_all - 1e-9))
                line = M.line_at(peak, n_all, share, 0)
                self.assertEqual(int((peak >= line).sum()), min(k, with_scene))
        # 0.1 × 30 は浮動小数で 3 をわずかに超える。3番目を取る（4番目ではない）
        peak = np.arange(30, dtype=float)
        self.assertEqual(M.line_at(peak, 30, 0.10, 0), 27.0)
        self.assertEqual(M.line_at(peak, 28, 0.25, 0), 23.0)           # ちょうど 7番目

    def setUp(self):
        # 過去の同じ対象の取引 8件（行 0〜7）。行 4・7 はプラスの日が無い。行 5 は 1日目に指値に届いた（場面にならない）
        gain = table(10, {0: {1: 2.0, 2: 6.0}, 1: {3: 4.0}, 2: {1: 9.0}, 3: {2: 1.0, 5: 3.0}, 5: {1: 7.0}, 6: {4: 0.5},
                          8: {1: 9.5}, 9: {2: 9.5}}, fill=-1.0)
        hit = np.full(10, HOLD + 1)
        hit[5] = 1
        self.T = trades(gain, hit_day=hit)
        self.scene = M.plus_table(self.T)
        self.rows = np.array([0, 1, 2, 3, 6])
        e = table(5, {0: {1: 1.5, 2: 6.5}, 1: {3: 2.0}, 2: {1: 9.2}, 3: {2: 0.0, 5: 2.5}, 4: {4: 0.2}}, fill=np.nan)
        self.past = {"P": {"rows": self.rows, "n": 8, MAIN: e, NOUP: np.where(np.isnan(e), np.nan, 0.0)}}
        self.plan = [{"period": "P", "past": np.arange(8), "past_set": np.arange(8), "eval": np.array([8, 9])}]

    def test_lines_for_by_hand(self):
        np.testing.assert_array_equal(np.flatnonzero(self.scene[:8].any(axis=1)), self.rows)
        out = M.lines_for(self.T, self.plan, self.scene, self.past, M.SHARES, min_set=5)["P"]
        self.assertEqual((out["n"], out["with_scene"]), (8, 5))
        L, S = out["lines"], out["sold"]
        # 含み益だけ: 取引ごとのいちばん高い含み益 = 6・4・9・3・0.5
        for share, want, sold in ((0.25, 6.0, 2), (0.10, 9.0, 1), (0.50, 3.0, 4)):
            self.assertAlmostEqual(L[M.line_key("gain", share)], want, places=9)
            self.assertEqual(S[M.line_key("gain", share)], sold)
        # 型: 下落期待値 = 含み益 − 待つ損益の期待値。取引ごとのいちばん高い値 = 0.5・2・−0.2・1・0.3
        for share, want, sold in ((0.25, 1.0, 2), (0.10, 2.0, 1), (0.50, 0.3, 4)):
            self.assertAlmostEqual(L[M.line_key("model", share)], want, places=9)
            self.assertEqual(S[M.line_key("model", share)], sold)
        self.assertEqual(S["zero"], 4)
        # 更新なしの型は、待つ損益の期待値を 0 と置いたので、含み益だけの線と同じ
        for share in M.SHARES:
            self.assertAlmostEqual(L[M.line_key("noup", share)], L[M.line_key("gain", share)], places=9)

    def test_lines_for_edges(self):
        short = M.lines_for(self.T, self.plan, self.scene, self.past, M.SHARES, min_set=9)["P"]
        self.assertTrue(all(v == float("inf") for v in short["lines"].values()))
        self.assertTrue(all(short["sold"][k] == 0 for k in short["lines"]))
        many = {"P": dict(self.past["P"], n=30)}
        out = M.lines_for(self.T, self.plan, self.scene, many, M.SHARES, min_set=5)["P"]
        self.assertEqual(out["lines"][M.line_key("gain", 0.50)], float("-inf"))      # ⌈15⌉番目は無い（場面のある取引は 5件）
        self.assertEqual(out["sold"][M.line_key("gain", 0.50)], 5)
        only_gain = {"P": {"rows": self.rows, "n": 8}}
        out = M.lines_for(self.T, self.plan, self.scene, only_gain, M.SHARES, min_set=5)["P"]
        self.assertEqual(set(out["lines"]), {M.line_key("gain", s) for s in M.SHARES})
        self.assertNotIn("zero", out["sold"])

    def test_lines_use_only_the_past(self):
        a = M.lines_for(self.T, self.plan, self.scene, self.past, M.SHARES, min_set=5)
        gain = self.T.gain.copy()
        gain[8:] = 1.0                                                  # その期間の取引（行 8・9）の値を変える
        T2 = trades(gain, hit_day=self.T.hit_day)
        b = M.lines_for(T2, self.plan, M.plus_table(T2), self.past, M.SHARES, min_set=5)
        self.assertEqual(json.dumps(E134._plain(a), sort_keys=True), json.dumps(E134._plain(b), sort_keys=True))


class TestRules(unittest.TestCase):
    def setUp(self):
        # 期間 A = 行 0〜2、期間 B = 行 3〜5、行 6 はどの期間にも入らない。対象は行 0・1・3・4・6
        gain = table(7, {0: {1: 2.0, 3: 6.0}, 1: {2: 4.0}, 2: {1: 5.0}, 3: {1: 3.0}, 4: {4: 1.25}, 5: {2: 6.0}, 6: {1: 5.0}},
                     fill=-1.0)
        self.T = trades(gain, period=["A", "A", "A", "B", "B", "B", ""])
        self.scene = M.plus_table(self.T)
        self.rows = np.array([True, True, False, True, True, False, True])
        self.plan = [{"period": "A", "past": np.zeros(0, dtype=np.int64), "eval": np.array([0, 1, 2])},
                     {"period": "B", "past": np.zeros(0, dtype=np.int64), "eval": np.array([3, 4, 5])}]
        g = self.T.gain
        e = table(7, {}, fill=np.nan)
        # 下落期待値: 行0 の 1日目 = 1.0・3日目 = 3.0、行1 = 0（ちょうど）、行2 = 5、行3 = 予測なし、行4 = 1.0、行5 = 6、行6 = 5
        for (i, k), d in {(0, 1): 1.0, (0, 3): 3.0, (1, 2): 0.0, (2, 1): 5.0, (4, 4): 1.0, (5, 2): 6.0, (6, 1): 5.0}.items():
            e[i, k - 1] = g[i, k - 1] - d
        self.e = e
        self.d = {(0, 1): g[0, 0] - e[0, 0], (4, 4): g[4, 3] - e[4, 3]}
        self.pred = {MAIN: {"e": e}, NOUP: {"e": e + 0.5}}
        line = lambda m25, m10, m50, g25: {"lines": {"model:0.25": m25, "model:0.1": m10, "model:0.5": m50, "gain:0.25": g25,
                                                     "gain:0.1": 9.0, "gain:0.5": 0.5, "noup:0.25": m25, "noup:0.1": m10,
                                                     "noup:0.5": m50}}                      # noqa: E731
        self.lines = {"A": line(self.d[(0, 1)], 2.5, 0.0, 5.0), "B": line(1.5, 2.5, self.d[(4, 4)], 2.5)}

    def sold(self, t):
        return sorted((int(i), int(j) + 1) for i, j in zip(*np.nonzero(t)))

    def test_rule_tables_by_hand(self):
        tables, score = M.rule_tables(self.T, self.plan, self.scene, self.rows, self.pred, self.lines)
        self.assertEqual(list(tables), [r.key for r in M.RULES])
        # 一律: 対象の取引（期間のある取引）の場面の全部。行 2・5（対象の外）と行 6（期間の外）は売らない
        self.assertEqual(self.sold(tables["all"]), [(0, 1), (0, 3), (1, 2), (3, 1), (4, 4)])
        # 型の線（4件に1件）: 期間 A の線 = 行0 の 1日目の点ちょうど → 「以上」なので売る。期間 B の線 1.5 > 行4 の点 1.0
        self.assertEqual(self.sold(tables["m25"]), [(0, 1), (0, 3)])
        self.assertEqual(self.sold(tables["m10"]), [(0, 3)])
        # 型の線（半分）: 期間 A の線 0 → 行1 の点 0 ちょうども売る。期間 B の線 = 行4 の点ちょうど
        self.assertEqual(self.sold(tables["m50"]), [(0, 1), (0, 3), (1, 2), (4, 4)])
        # 正なら売る: 0 ちょうど（行1）は売らない。予測の無い場面（行3）は売らない
        self.assertEqual(self.sold(tables["m0"]), [(0, 1), (0, 3), (4, 4)])
        # 含み益だけの線: 期間 A は 5% 以上・期間 B は 2.5% 以上
        self.assertEqual(self.sold(tables["g25"]), [(0, 3), (3, 1)])
        self.assertEqual(self.sold(tables["g10"]), [])
        self.assertEqual(self.sold(tables["g50"]), [(0, 1), (0, 3), (1, 2), (3, 1), (4, 4)])
        # 更新なしの型: 点は 0.5 ずつ低い（行0 の 1日目 = 0.5・3日目 = 2.5、行1 = −0.5、行4 = 0.5）
        self.assertEqual(self.sold(tables["n25"]), [(0, 3)])
        self.assertEqual(self.sold(tables["n50"]), [(0, 1), (0, 3)])
        np.testing.assert_allclose(score["model"][0, [0, 2]], [1.0, 3.0])
        np.testing.assert_allclose((score["model"] - score["noup"])[~np.isnan(self.e)], 0.5)
        np.testing.assert_array_equal(score["gain"], self.T.gain)
        for t in tables.values():
            self.assertFalse((t & ~self.scene).any())
            self.assertFalse(t[[2, 5, 6]].any())

    def test_rule_tables_infinite_lines(self):
        never = {p: {"lines": {k: float("inf") for k in v["lines"]}} for p, v in self.lines.items()}
        tables, _ = M.rule_tables(self.T, self.plan, self.scene, self.rows, self.pred, never)
        for key in ("m25", "m10", "m50", "g25", "g10", "g50", "n25", "n10", "n50"):
            self.assertFalse(tables[key].any())
        always = {p: {"lines": {k: float("-inf") for k in v["lines"]}} for p, v in self.lines.items()}
        tables, _ = M.rule_tables(self.T, self.plan, self.scene, self.rows, self.pred, always)
        np.testing.assert_array_equal(tables["g25"], tables["all"])
        self.assertEqual(self.sold(tables["m25"]), [(0, 1), (0, 3), (1, 2), (4, 4)])       # 予測の無い場面（行3）は売らない

    def test_rule_tables_without_models(self):
        tables, score = M.rule_tables(self.T, self.plan, self.scene, self.rows, {}, self.lines,
                                      rules=[M.RULE_BY_KEY["g25"], M.RULE_BY_KEY["all"]])
        self.assertEqual(list(tables), ["g25", "all"])
        self.assertEqual(list(score), ["gain"])

    def test_rule_shape_by_hand(self):
        tables, score = M.rule_tables(self.T, self.plan, self.scene, self.rows, self.pred, self.lines)
        rows = self.rows & (self.T.period != "")
        s = M.rule_shape(self.T, rows, self.scene, tables["m25"], score["model"])
        self.assertEqual((s["rows"], s["with_scene"], s["scenes"], s["flagged"], s["sold"]), (4, 4, 5, 2, 1))
        self.assertAlmostEqual(s["share"], 25.0)
        self.assertAlmostEqual(s["day"], 1.0)
        self.assertAlmostEqual(s["gain"], 2.0, places=9)
        self.assertAlmostEqual(s["pred"], 1.0, places=9)                # 売る場面（行0 の 1日目）の下落期待値
        self.assertTrue(np.isnan(M.rule_shape(self.T, rows, self.scene, tables["m25"])["pred"]))
        half = M.rule_shape(self.T, rows, self.scene, tables["m50"], score["model"])
        self.assertAlmostEqual(half["pred"], (1.0 + 0.0 + 1.0) / 3, places=9)   # 行0 の 1日目・行1・行4
        self.assertEqual(s["bands"], [0, 1, 0, 0, 0])
        self.assertEqual(s["days"], [1, 0, 0, 0])
        self.assertEqual(s["periods"], {"A": {"rows": 2, "sold": 1}, "B": {"rows": 2, "sold": 0}})
        s = M.rule_shape(self.T, rows, self.scene, tables["g25"], score["model"])
        self.assertEqual((s["sold"], s["flagged"]), (2, 2))
        self.assertAlmostEqual(s["pred"], 3.0, places=9)                # 行3 の場面には型の予測が無いので、行0 の 3日目だけ
        self.assertAlmostEqual(s["day"], 2.0)                           # 行0 は 3日目・行3 は 1日目
        self.assertEqual(s["bands"], [0, 0, 1, 1, 0])                   # +3〜5%（行3 の 3%）と +5〜8%（行0 の 6%）
        none = M.rule_shape(self.T, rows, self.scene, np.zeros_like(self.scene))
        self.assertEqual((none["sold"], none["bands"], none["days"]), (0, [0] * 5, [0] * 4))
        self.assertTrue(np.isnan(none["day"]))


class TestUse(unittest.TestCase):
    def setUp(self):
        gain = table(4, {0: {1: 2.0, 3: 6.0}, 1: {2: 4.0}, 2: {5: 8.5}}, fill=-1.0)
        R = returns(4, [10.0, -3.0, 1.0, -5.0], {0: {1: 2.5, 3: 5.5}, 1: {2: 4.25}, 2: {5: 9.0}})
        self.T = trades(gain, hit_day=[6, HOLD + 1, HOLD + 1, HOLD + 1], R=R)
        self.scene = M.plus_table(self.T)
        self.rows = np.ones(4, dtype=bool)
        self.a = table(4, {0: {3: 1}, 1: {2: 1}}).astype(bool)          # 行0 を 3日目・行1 を 2日目の翌朝に売る
        self.b = table(4, {0: {1: 1}, 2: {5: 1}}).astype(bool)          # 行0 を 1日目・行2 を 5日目の翌朝に売る

    def test_rule_use_by_hand(self):
        u = M.rule_use(self.T, self.rows, self.scene, self.a, n_perm=20, seed=0)
        self.assertEqual((u["trades"], u["scenes"], u["flagged"], u["sold"], u["rows"]), (3, 4, 2, 2, 4))
        self.assertAlmostEqual(u["mean"], (5.5 - 10.0 + 4.25 + 3.0) / 2)
        self.assertAlmostEqual(u["sell_mean"], (5.5 + 4.25) / 2)
        self.assertAlmostEqual(u["wait_mean"], (10.0 - 3.0) / 2)
        self.assertAlmostEqual(u["hit"], 50.0)
        self.assertAlmostEqual(u["gain"], 5.0, places=9)
        self.assertAlmostEqual(u["overnight"], ((5.5 - 6.0) + (4.25 - 4.0)) / 2, places=9)
        self.assertAlmostEqual(u["share_rows"], 50.0)
        self.assertAlmostEqual(u["share"], 200.0 / 3)
        self.assertAlmostEqual(u["row_cur"], (10.0 - 3.0 + 1.0 - 5.0) / 4)
        self.assertAlmostEqual(u["row_new"], (5.5 + 4.25 + 1.0 - 5.0) / 4)
        self.assertAlmostEqual(u["row_mean"], u["row_new"] - u["row_cur"])
        self.assertAlmostEqual(u["spread_mean"], (5.5 - 10.0 + 4.25 + 3.0) / 3)
        # 最初の場面の翌朝に一律に売る: 行0 は 1日目・行1 は 2日目・行2 は 5日目
        self.assertAlmostEqual(u["all_mean"], ((2.5 - 10.0) + (4.25 + 3.0) + (9.0 - 1.0)) / 3)
        cells = {c["band"]: c for c in u["by_band"]}
        self.assertEqual([c["n"] for c in u["by_band"]], [0, 0, 1, 1, 0])
        self.assertAlmostEqual(cells["+3〜5%"]["mean"], 4.25 + 3.0)
        self.assertAlmostEqual(cells["+5〜8%"]["mean"], 5.5 - 10.0)
        self.assertEqual((cells["+3〜5%"]["hit"], cells["+5〜8%"]["hit"]), (0.0, 100.0))
        self.assertAlmostEqual(cells["+5〜8%"]["sell"], 5.5)
        self.assertAlmostEqual(cells["+5〜8%"]["wait"], 10.0)
        self.assertTrue(np.isnan(cells["+0〜1%"]["mean"]))
        self.assertEqual(u["text"], f"判定できない（売った取引が {M.MIN_SOLD}件に満たない）")

    def test_rule_use_same_as_judge_use(self):
        u = M.rule_use(self.T, self.rows, self.scene, self.a, n_perm=20, seed=0)
        j = E8.judge_use(self.T, self.rows, self.scene, self.a, 20, 0)
        for k, v in j.items():
            self.assertEqual(json.dumps(E134._plain(u[k])), json.dumps(E134._plain(v)), k)

    def test_rule_use_no_sale(self):
        u = M.rule_use(self.T, self.rows, self.scene, np.zeros_like(self.scene), n_perm=5)
        self.assertEqual(u["sold"], 0)
        self.assertTrue(np.isnan(u["sell_mean"]) and np.isnan(u["overnight"]))
        self.assertAlmostEqual(u["row_mean"], 0.0)
        self.assertEqual([c["n"] for c in u["by_band"]], [0] * 5)

    def test_rule_gap_by_hand(self):
        g = M.rule_gap(self.T, self.rows, self.scene, self.a, self.b)
        self.assertEqual((g["trades"], g["sold_a"], g["sold_b"], g["both"], g["differ"]), (3, 2, 2, 1, 3))
        self.assertAlmostEqual(g["mean"], ((5.5 - 2.5) + (4.25 + 3.0) + (1.0 - 9.0)) / 3)
        self.assertAlmostEqual(g["z"], g["mean"] / g["se"])
        same = M.rule_gap(self.T, self.rows, self.scene, self.a, self.a)
        self.assertEqual((same["mean"], same["differ"], same["both"]), (0.0, 0, 2))
        # 売らない規則との差 = 場面のある取引でならした「規則 − 今の売り方」
        never = M.rule_gap(self.T, self.rows, self.scene, self.a, np.zeros_like(self.scene))
        u = M.rule_use(self.T, self.rows, self.scene, self.a, n_perm=5)
        self.assertAlmostEqual(never["mean"], u["spread_mean"])
        self.assertAlmostEqual(never["se"], u["spread_se"])
        back = M.rule_gap(self.T, self.rows, self.scene, self.b, self.a)
        self.assertAlmostEqual(back["mean"], -g["mean"])


class TestReference(unittest.TestCase):
    def test_scene_map_by_hand(self):
        gain = table(4, {0: {1: 2.0, 3: 6.0}, 1: {2: 4.0}, 2: {7: 8.5}}, fill=-1.0)
        R = returns(4, [10.0, -3.0, 1.0, -5.0], {0: {1: 2.5, 3: 5.5}, 1: {2: 4.25}, 2: {7: 9.0}})
        T = trades(gain, hit_day=[6, HOLD + 1, HOLD + 1, HOLD + 1], R=R)
        scene = M.plus_table(T)
        down = table(4, {0: {1: 0.5, 3: 1.5}, 1: {2: 1.0}, 2: {7: 3.0}}, fill=np.nan)
        m = M.scene_map(T, np.ones(4, dtype=bool), scene, down)
        a = m["all"]
        self.assertEqual((a["n"], a["trades"]), (4, 3))
        self.assertAlmostEqual(a["gain"], (2.0 + 6.0 + 4.0 + 8.5) / 4, places=9)
        self.assertAlmostEqual(a["sell"], (2.5 + 5.5 + 4.25 + 9.0) / 4)
        self.assertAlmostEqual(a["wait"], (10.0 + 10.0 - 3.0 + 1.0) / 4)
        self.assertAlmostEqual(a["d"], a["sell"] - a["wait"])
        self.assertAlmostEqual(a["drop"], a["gain"] - a["wait"], places=9)
        self.assertAlmostEqual(a["hit"], 50.0)
        self.assertAlmostEqual(a["lose"], 25.0)
        self.assertAlmostEqual(a["pred"], (0.5 + 1.5 + 1.0 + 3.0) / 4)
        self.assertEqual([c["n"] for c in m["gain"]], [0, 1, 1, 1, 1])
        self.assertEqual([c["band"] for c in m["gain"]], [M.band_name(i) for i in range(5)])
        self.assertEqual([c["n"] for c in m["day"]], [3, 1, 0, 0])
        self.assertEqual([[c["n"] for c in row] for row in m["grid"]],
                         [[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]])
        self.assertAlmostEqual(m["grid"][4][1]["d"], 9.0 - 1.0)
        self.assertAlmostEqual(m["gain"][3]["d"], 5.5 - 10.0)
        self.assertNotIn("pred", M.scene_map(T, np.ones(4, dtype=bool), scene)["all"])
        part = M.scene_map(T, np.array([False, True, True, False]), scene)
        self.assertEqual((part["all"]["n"], part["all"]["trades"]), (2, 2))

    def test_base_table_by_hand(self):
        # 過去の同じ対象 = 行 0〜5。行 6・7 を測る。行 8 は、過去に場面の無い期間の取引
        gain = table(9, {0: {1: 2.0}, 1: {1: 2.5}, 2: {2: 1.5}, 3: {7: 2.0}, 4: {3: 6.0}, 6: {1: 2.0, 8: 1.25}, 7: {2: 7.0, 3: 0.5},
                         8: {1: 2.0}}, fill=-1.0)
        hit = np.full(9, HOLD + 1)
        hit[[0, 2, 4]] = 12                                             # 行 0・2・4 は後で指値に届いた
        T = trades(gain, hit_day=hit)
        scene = M.plus_table(T)
        plan = [{"period": "P", "past": np.arange(6), "past_set": np.arange(6), "eval": np.array([6, 7])},
                {"period": "Q", "past": np.array([5]), "past_set": np.array([5]), "eval": np.array([8])}]
        out = M.base_table(T, plan, scene, min_n=2)
        # 全体 3/5。+1〜3% の帯 2/4。そのうち 1〜5日目のマス 2/3（3個）。6〜10日目のマスは 1個しか無いので帯の 2/4
        self.assertAlmostEqual(out[6, 0], 2 / 3)
        self.assertAlmostEqual(out[6, 7], 0.5)
        self.assertAlmostEqual(out[7, 1], 0.6)                          # +5〜8% の帯は 1個しか無いので全体
        self.assertAlmostEqual(out[7, 2], 0.6)                          # +0〜1% の帯は過去に無いので全体
        self.assertEqual(int(np.isfinite(out).sum()), 4)                # 場面でない所・過去に場面の無い期間は欠測
        self.assertTrue(np.isnan(out[8]).all())
        big = M.base_table(T, plan, scene, min_n=30)                    # マスも帯も足りなければ全体
        np.testing.assert_allclose(big[[6, 6, 7, 7], [0, 7, 1, 2]], 0.6)
        # その期間の取引の値を変えても、過去の頻度は変わらない
        hit2 = hit.copy()
        hit2[[6, 7]] = 15
        np.testing.assert_allclose(M.base_table(trades(gain, hit_day=hit2), plan, scene, min_n=2), out, equal_nan=True)

    def test_within_reading_by_hand(self):
        band = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        score = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0])
        real = np.array([0.0, 0.0, 2.0, 4.0, 10.0, 10.0, 10.0, 14.0])
        w = M.within_reading(real, score, band, np.arange(8))
        # 帯ごとの平均（1.5 と 11）を引いてから、予測の高い半分 − 低い半分
        self.assertAlmostEqual(w["diff"], np.mean([0.5, 2.5, -1.0, 3.0]) - np.mean([-1.5, -1.5, -1.0, -1.0]))
        self.assertEqual((w["high"], w["low"]), (4, 4))
        self.assertAlmostEqual(w["z"], w["diff"] / w["se"])
        # 帯の平均が違うだけなら、差は 0（含み益の大きさだけで説明できることは数えない）
        flat = M.within_reading(np.array([1.0] * 4 + [9.0] * 4), score, band, np.arange(8))
        self.assertAlmostEqual(flat["diff"], 0.0)
        const = M.within_reading(real, np.ones(8), band, np.arange(8))
        self.assertTrue(np.isnan(const["diff"]))


class TestSlots(unittest.TestCase):
    def test_plan_from_sell_by_hand(self):
        R = np.arange(3 * HOLD, dtype=float).reshape(3, HOLD)
        B = book(R, hit_day=[HOLD + 1, 7, HOLD + 1], gain=np.zeros((3, HOLD - 1)))
        sell = table(3, {0: {3: 1}, 2: {2: 1, 5: 1}}).astype(bool)
        p = M.plan_from_sell(B, sell)
        np.testing.assert_array_equal(p.ret, [R[0, 3], R[1, 0], R[2, 2]])
        np.testing.assert_array_equal(p.cycle, [4, 7, 3])               # 売った日 k の翌朝に売り、k+2 日目から枠が空く
        np.testing.assert_array_equal(p.early, [True, False, True])
        base = E9.plan_base(B)
        none = M.plan_from_sell(B, np.zeros_like(sell))
        np.testing.assert_array_equal(none.ret, base.ret)
        np.testing.assert_array_equal(none.cycle, base.cycle)
        self.assertFalse(none.early.any())

    def test_plan_from_sell_same_as_e139_band(self):
        B = E9.synth_book(11)
        for ex in E9.EXITS:
            if ex.same_morning:
                continue
            k = np.arange(1, HOLD)
            scene = (B.hit_day[:, None] > k[None, :]) & (B.gain >= ex.zone[0]) & (B.gain < ex.zone[1])
            a, b = M.plan_from_sell(B, scene), E9.plan_exit(B, ex)
            np.testing.assert_array_equal(a.ret, b.ret)
            np.testing.assert_array_equal(a.cycle, b.cycle)
            np.testing.assert_array_equal(a.early, b.early)

    def test_early_sale_never_frees_later(self):
        B = E9.synth_book(12)
        p, base = M.plan_from_sell(B, M.plus_table(B)), E9.plan_base(B)
        self.assertTrue((p.cycle <= base.cycle).all())
        self.assertTrue((p.cycle[p.early] >= 2).all())

    def test_run_form_plans_same_as_e139(self):
        B = E9.synth_book(13)
        for form in (E9.FORMS[0], E9.FORMS[1]):
            a = M.run_form_plans(B, form, [(ex.key, ex.ja, E9.plan_exit(B, ex)) for ex in E9.EXITS], 20, 3)
            b = E9.run_form(B, form, E9.EXITS, 20, 3)
            self.assertEqual(json.dumps(E134._plain(a), sort_keys=True), json.dumps(E134._plain(b), sort_keys=True))

    def test_never_sell_changes_nothing(self):
        B = E9.synth_book(14)
        never = M.plan_from_sell(B, np.zeros((len(B), HOLD - 1), dtype=bool))
        e = M.run_form_plans(B, E9.FORMS[0], [("never", "", never)], 10, 1)["exits"]["never"]
        self.assertEqual((e["changed"], e["only_alt"], e["only_base"], e["pick_early"]), (0, 0, 0, 0))
        for part in e["parts"].values():
            self.assertEqual(part["mean"], 0.0)

    def test_run_slots_workers_same(self):
        B = E9.synth_book(15)
        plans = [("g", "含み益の線", M.plan_from_sell(B, M.plus_table(B) & (B.gain >= 6.0)))]
        one = M.run_slots(B, plans, M.FORMS[:2], 10, 1, workers=1)
        two = M.run_slots(B, plans, M.FORMS[:2], 10, 1, workers=2)
        self.assertEqual(list(one), [f.key for f in M.FORMS[:2]])
        self.assertEqual(json.dumps(E134._plain(one), sort_keys=True), json.dumps(E134._plain(two), sort_keys=True))


class TestSynthPair(unittest.TestCase):
    def test_same_rows_and_sets(self):
        T, plan, sets, B = world()
        M.check_pair(T, B)
        live = T.period != ""
        with np.errstate(invalid="ignore"):
            np.testing.assert_array_equal(sets[NEAR_SET], B.live & (B.pmin >= M.NEAR))
            np.testing.assert_array_equal(sets[PASS_SET], B.live & (B.pmin >= M.LINE))
        np.testing.assert_array_equal(B.live, live)
        self.assertEqual(len(plan), 3)
        self.assertTrue((B.day[B.live] >= 0).all() and (B.day[B.live] < B.n_days).all())
        self.assertTrue((B.day[~B.live] == -1).all())
        self.assertEqual(int(B.day[B.live].min()), 0)
        self.assertEqual(int(B.day[B.live].max()), B.n_days - 1)
        self.assertTrue(0.25 < sets[NEAR_SET][live].mean() < 0.35)
        self.assertTrue(0.05 < sets[PASS_SET][live].mean() < 0.11)
        o = E9.pick_order(B, M.FORMS[0])
        self.assertTrue(sets[PASS_SET][o].all())                        # 本番の買い方は、通った行からだけ買う

    def test_same_seed_same_world(self):
        a = M.synth_pair(600, 9, near=0.3, passed=0.08, min_past=100, start="2023-01-02", end="2024-12-31")
        b = M.synth_pair(600, 9, near=0.3, passed=0.08, min_past=100, start="2023-01-02", end="2024-12-31")
        np.testing.assert_array_equal(a[0].R, b[0].R)
        np.testing.assert_array_equal(a[3].day, b[3].day)

    def test_pmin_from_pick(self):
        pick = np.array([0.0, 0.039, 0.04, 0.1, 0.2199, 0.22, 0.6, 0.999])
        pmin = M._pmin_from_pick(pick, 0.22, 0.04)
        np.testing.assert_array_equal(pmin >= M.LINE, pick < 0.04)
        np.testing.assert_array_equal(pmin >= M.NEAR, pick < 0.22)
        self.assertTrue((np.diff(pmin) < 0).all())                      # 印が小さいほど百分位が高い
        self.assertTrue((pmin <= 100.0).all() and (pmin >= 0.0).all())

    def test_check_pair_stops_on_mismatch(self):
        T, _, _, B = world()
        R = B.R.copy()
        R[0, 0] += 1.0
        with self.assertRaises(ValueError):
            M.check_pair(T, replace(B, R=R))
        with self.assertRaises(ValueError):
            M.check_pair(T, replace(B, live=~B.live))
        with self.assertRaises(ValueError):
            M.check_pair(replace(T, entry=T.entry[:-1]), B)


class TestModels(unittest.TestCase):
    def test_eval_scenes_same_as_e138(self):
        T, plan, sets, _ = world()
        J = sets[NEAR_SET] & np.isfinite(T.s)
        scene = M.plus_table(T)
        mine = models()
        theirs = E8.run_models(T, plan, {a: scene & J[:, None] for a in (M.MAIN, M.NOUP)}, **KW)
        for a in (MAIN, NOUP):
            for q in E8.QUANT:
                np.testing.assert_array_equal(mine["pred"][a][q], theirs["pred"][a][q])
            self.assertTrue(np.isfinite(mine["pred"][a]["e"][scene & J[:, None]]).all())
            self.assertTrue(np.isnan(mine["pred"][a]["e"][~(scene & J[:, None])]).all())
        np.testing.assert_array_equal(mine["post_lam"], theirs["post_lam"])
        self.assertEqual(list(mine["fit"]), [sp["period"] for sp in plan])

    def test_past_rows_same_as_placing_them_as_eval(self):
        T, plan, _, _ = world()
        scene = M.plus_table(T)
        mine = models()
        ok = np.isfinite(T.s)
        for sp in (plan[0], plan[-1]):
            pa = mine["past"][sp["period"]]
            pset = sp["past_set"][ok[sp["past_set"]]]
            self.assertEqual(pa["n"], len(pset))
            np.testing.assert_array_equal(pa["rows"], pset[scene[pset].any(axis=1)])
            alt = [{"period": sp["period"], "past": sp["past"], "eval": sp["past_set"], "past_set": sp["past_set"]}]
            ref = E8.run_models(T, alt, {a: scene for a in (M.MAIN, M.NOUP)}, **KW)
            for a in (MAIN, NOUP):
                np.testing.assert_array_equal(pa[a], ref["pred"][a]["e"][pa["rows"]])
                self.assertTrue(np.isfinite(pa[a][scene[pa["rows"]]]).all())
            f = mine["fit"][sp["period"]]
            self.assertEqual((f["line_trades"], f["line_set"], f["line_scenes"]),
                             (len(pa["rows"]), len(pset), int(scene[pa["rows"]].sum())))

    def test_workers_same(self):
        T, plan, sets, _ = world()
        J = sets[NEAR_SET] & np.isfinite(T.s)
        two = M.run_models(T, plan, M.plus_table(T), J, workers=2, **KW)
        one = models()
        for a in (MAIN, NOUP):
            np.testing.assert_array_equal(two["pred"][a]["e"], one["pred"][a]["e"])
            for p in one["past"]:
                np.testing.assert_array_equal(two["past"][p][a], one["past"][p][a])

    def test_lines_do_not_use_the_period_itself(self):
        T, plan, sets, _ = world()
        J = sets[NEAR_SET] & np.isfinite(T.s)
        last = plan[-1]
        C = T.C.copy()
        C[last["eval"], 1:] *= np.linspace(1.0, 1.08, HOLD)[None, :]    # 最後の期間の取引の、買った後の値動きを変える
        T2 = replace(T, C=C, H=np.maximum(T.H, C[:, 1:]))
        scene2 = M.plus_table(T2)
        self.assertFalse(np.array_equal(scene2, M.plus_table(T)))
        other = M.run_models(T2, plan, scene2, J, **KW)
        mine = models()
        for a in (MAIN, NOUP):
            np.testing.assert_array_equal(other["past"][last["period"]][a], mine["past"][last["period"]][a])
        a = M.lines_for(T, plan, M.plus_table(T), mine["past"], M.SHARES, 50)[last["period"]]
        b = M.lines_for(T2, plan, scene2, other["past"], M.SHARES, 50)[last["period"]]
        self.assertEqual(json.dumps(E134._plain(a), sort_keys=True), json.dumps(E134._plain(b), sort_keys=True))

    def test_lines_sell_the_decided_share_of_past_trades(self):
        T, plan, _, _ = world()
        lines = M.lines_for(T, plan, M.plus_table(T), models()["past"], M.SHARES, 50)
        for e in lines.values():
            self.assertGreaterEqual(e["n"], 50)
            for kind in ("model", "noup", "gain"):
                for share in M.SHARES:
                    want = int(np.ceil(share * e["n"] - 1e-9))
                    self.assertEqual(e["sold"][M.line_key(kind, share)], min(want, e["with_scene"]))
                self.assertGreaterEqual(e["lines"][M.line_key(kind, 0.10)], e["lines"][M.line_key(kind, 0.25)])
                self.assertGreaterEqual(e["lines"][M.line_key(kind, 0.25)], e["lines"][M.line_key(kind, 0.50)])
            self.assertTrue(0.0 < e["lines"]["gain:0.25"] < M.LIMIT)


class TestRunAndReport(unittest.TestCase):
    def test_lines_only_has_no_outcomes(self):
        lines, res = result(True), result(False)
        self.assertEqual(set(lines), {"decided", "periods", "fit", "counts", "lines", "shape", "shape_picks"})
        for k in ("base", "map", "model", "rank", "posterior", "rules", "gaps", "slots", "full", "verdict"):
            self.assertNotIn(k, lines)
            self.assertIn(k, res)
        for k in ("lines", "shape", "shape_picks", "counts", "fit"):
            self.assertEqual(json.dumps(E134._plain(lines[k]), sort_keys=True), json.dumps(E134._plain(res[k]), sort_keys=True))
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report_lines(lines)
        text = buf.getvalue()
        self.assertIn("売る線", text)
        self.assertIn("型の下落期待値の平均", text)
        self.assertNotIn("売った損益", text)
        self.assertNotIn("待った損益", text)

    def test_structure(self):
        res = result()
        d = res["decided"]
        self.assertEqual((d["judged"], d["judged_form"], d["main_rule"], d["share"]), (M.JUDGED, M.JUDGED_FORM, M.MAIN_RULE, M.SHARE))
        self.assertEqual(list(d["rules"]), [r.key for r in M.RULES])
        self.assertEqual(len(res["periods"]), 3)
        self.assertEqual(list(res["lines"]), res["periods"])
        # 型の予測は、惜しい帯以上と、その一部（通った行）にだけ出す
        self.assertEqual(set(res["counts"]["sets"]), {PASS_SET, NEAR_SET, ALL_SET})
        for key in ("shape", "model", "rules", "gaps"):
            self.assertEqual(set(res[key]), {PASS_SET, NEAR_SET})
        self.assertEqual(set(res["map"]), {PASS_SET, NEAR_SET, ALL_SET})
        self.assertNotIn("pred", res["map"][ALL_SET]["all"])
        self.assertIn("pred", res["map"][NEAR_SET]["all"])
        for name in (PASS_SET, NEAR_SET):
            self.assertEqual(list(res["rules"][name]), [r.key for r in M.RULES])
            self.assertEqual(list(res["gaps"][name]), [f"{a}-{b}" for a, b in M.GAPS])
        self.assertEqual(list(res["slots"]), [f.key for f in M.FORMS])
        for r in res["slots"].values():
            self.assertEqual(list(r["exits"]), list(M.SLOT_RULES))
            for e in r["exits"].values():
                p = e["parts"]
                self.assertAlmostEqual(p["total"]["mean"], p["trade"]["mean"] + p["turn"]["mean"])
        self.assertEqual(set(res["full"]), {PASS_SET, NEAR_SET})
        for by in res["full"].values():
            self.assertEqual(list(by), list(M.SLOT_RULES))
        json.dumps(E134._plain(res))

    def test_counts_agree(self):
        res = result()
        T, plan, sets, B = world()
        scene = M.plus_table(T)
        for name in (PASS_SET, NEAR_SET, ALL_SET):
            c = res["counts"]["sets"][name]
            self.assertEqual(c["rows"], int(sets[name].sum()))
            self.assertEqual(c["scenes"], int(scene[sets[name]].sum()))
            self.assertEqual(res["map"][name]["all"]["n"], c["scenes"])
            self.assertEqual(sum(x["n"] for x in res["map"][name]["gain"]), c["scenes"])
            self.assertEqual(sum(x["n"] for x in res["map"][name]["day"]), c["scenes"])
            self.assertEqual(sum(x["n"] for row in res["map"][name]["grid"] for x in row), c["scenes"])
            self.assertEqual(res["base"][name]["plus"]["trades"], c["with_scene"])
        for name in (PASS_SET, NEAR_SET):
            c = res["counts"]["sets"][name]
            self.assertEqual(res["model"][name]["scenes"], c["scenes"])
            self.assertEqual(res["model"][name]["trades"], c["with_scene"])
            self.assertEqual(sum(x["n"] for x in res["model"][name]["gain"]), c["scenes"])
            for u in res["rules"][name].values():
                self.assertEqual((u["rows"], u["trades"], u["scenes"]), (c["rows"], c["with_scene"], c["scenes"]))

    def test_rules_are_nested_and_consistent(self):
        res = result()
        for name in (PASS_SET, NEAR_SET):
            u, sh = res["rules"][name], res["shape"][name]
            for k in "mgn":
                self.assertLessEqual(u[f"{k}10"]["sold"], u[f"{k}25"]["sold"])
                self.assertLessEqual(u[f"{k}25"]["sold"], u[f"{k}50"]["sold"])
            self.assertEqual(u["all"]["sold"], u["all"]["trades"])           # 一律は、場面のある取引を全部売る
            self.assertLessEqual(u["m0"]["sold"], u["all"]["sold"])
            for key, x in u.items():
                self.assertEqual((sh[key]["sold"], sh[key]["flagged"]), (x["sold"], x["flagged"]))
                self.assertAlmostEqual(x["row_new"] - x["row_cur"], x["row_mean"])
                self.assertEqual(sum(c["n"] for c in x["by_band"]), x["sold"])
                self.assertEqual([c["n"] for c in x["by_band"]], sh[key]["bands"])
            # 一律の規則は、型を使わない表（最初の場面の翌朝に売る − 待つ）と同じ数
            self.assertAlmostEqual(u["all"]["mean"], res["base"][name]["plus"]["d"])
            self.assertAlmostEqual(u["all"]["mean"], u["m25"]["all_mean"])
            g = res["gaps"][name]
            self.assertEqual((g["m25-g25"]["sold_a"], g["m25-g25"]["sold_b"]), (u["m25"]["sold"], u["g25"]["sold"]))
            self.assertEqual(g["m25-all"]["both"], u["m25"]["sold"])
            self.assertAlmostEqual(g["m25-g25"]["mean"], u["m25"]["spread_mean"] - u["g25"]["spread_mean"])

    def test_same_bands_as_e138_zone_tables(self):
        res = result()
        T, plan, sets, _ = world()
        for name in (PASS_SET, NEAR_SET, ALL_SET):
            for bi in (2, 3, 4):
                want = E8.zone_table(T, sets[name], E8.scene_table(T, M.GAIN_BANDS[bi]))
                got = res["base"][name][M.band_name(bi)]
                self.assertEqual(got["trades"], want["trades"])
                if want["trades"]:
                    self.assertAlmostEqual(got["d"], want["d"])

    def test_slots_use_the_same_sales(self):
        res = result()
        T, plan, sets, B = world()
        live = res["slots"][M.JUDGED_FORM]
        for key in M.SLOT_RULES:
            self.assertEqual(live["exits"][key]["pick_early"], res["shape_picks"][key]["sold"])
        # 目安（枠がいつも埋まるとき）の「早く売った」件数は、1取引あたりの「売った取引」と同じ
        for name in (PASS_SET, NEAR_SET):
            for key in M.SLOT_RULES:
                self.assertEqual(res["full"][name][key]["early"], res["rules"][name][key]["sold"])
                self.assertEqual(res["full"][name][key]["n"], res["rules"][name][key]["rows"])

    def test_verdict(self):
        res = result()
        v = res["verdict"]
        self.assertEqual(set(v), {"A", "A_ok", "share", "share_ok", "extra_gain", "extra_update", "B", "B_trade", "B_turn"})
        self.assertTrue(v["A"] in {"使える", "使えない", "早く売ること自体の効き目で、型の見分けではない"}
                        or v["A"].startswith("判定できない"))
        self.assertTrue({v["B"], v["B_trade"], v["B_turn"]} <= {"上がる", "下がる", "どちらとも言えない", "判定できない"})
        a = res["rules"][M.JUDGED][M.MAIN_RULE]
        self.assertEqual((v["A"], v["A_ok"]), (a["text"], a["ok"]))
        self.assertEqual(v["A_ok"], a["enough"] and a["beyond"] and a["random"])
        self.assertAlmostEqual(v["share"], res["shape"][M.JUDGED][M.MAIN_RULE]["share"])
        self.assertEqual(v["share_ok"], abs(v["share"] - 25.0) <= M.SHARE_TOL)
        p = res["slots"][M.JUDGED_FORM]["exits"][M.MAIN_RULE]["parts"]["total"]
        self.assertEqual(v["B"], E9.judge(p["mean"], p["se"]))
        g = res["gaps"][M.JUDGED]
        self.assertEqual(v["extra_gain"], bool(g["m25-g25"]["z"] > M.Z))
        self.assertEqual(v["extra_update"], bool(g["m25-n25"]["z"] > M.Z))

    def test_forward_share_is_near_the_decided_share(self):
        # 時期で変わらない作りものの世界では、過去の取引で決めた線が、前向きの期間でもおよそ同じ割合を売る
        sh = result()["shape"][M.JUDGED]
        for key, share in (("m25", 25.0), ("g25", 25.0), ("n25", 25.0), ("m50", 50.0), ("g50", 50.0), ("g10", 10.0)):
            self.assertLess(abs(sh[key]["share"] - share), M.SHARE_TOL, key)

    def test_report_has_no_codes(self):
        res = result()
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report(res)
        text = buf.getvalue()
        for word in ("■ 1. 場面と売る線", "■ 2. 型を使わない数", "■ 3. 型の予測と実際", "■ 4. 規則ごとの 1取引あたり", "■ 5. 枠の模擬",
                     "■ 判定", "判定A", "判定B", "【主】", "上乗せの読み", "型が見込む"):
            self.assertIn(word, text)
        dump = json.dumps(E134._plain(res), ensure_ascii=False)
        for blob in (text, dump):
            self.assertIsNone(re.search(r"S\d{4}", blob))
            self.assertNotIn("Code", blob)
            self.assertNotIn("nan%", blob)

    def test_brief(self):
        b = M.brief(result())
        for k in ("A", "B", "sold", "share", "mean", "se", "z", "p_scene", "p_trade", "pred", "day", "gain", "gap_gain", "gap_gain_z", "gap_noup",
                  "gap_noup_z", "all_mean", "fit_bad", "net_pred", "net_real", "band_bad", "within_z", "update", "B_mean", "B_se"):
            self.assertIn(k, b)


class TestRulerAndSelfcheck(unittest.TestCase):
    def test_ruler_small(self):
        out = M.ruler(4, 1, reps=20, seed=5, names=("null", "real"))
        self.assertEqual(list(out["worlds"]), ["null", "real"])
        for w in out["worlds"].values():
            self.assertEqual(set(w["parts"]), {"total", "trade", "turn"})
            self.assertAlmostEqual(w["parts"]["total"]["truth"], w["parts"]["trade"]["truth"] + w["parts"]["turn"]["truth"])
            self.assertTrue(0.0 < w["shape"]["line"] < M.LIMIT)
            # その世界の候補の 4件に1件を売る線（⌈0.25 × 件数⌉ 件なので、25% よりわずかに多い）
            self.assertTrue(25.0 <= w["shape"]["sold_share"] < 26.0)
            for p in w["parts"].values():
                self.assertGreater(p["se"], 0.0)
        self.assertIsInstance(out["pass_se"], bool)
        self.assertIsInstance(out["pass_false_up"], bool)
        again = M.ruler(4, 1, reps=20, seed=5, names=("null", "real"))
        self.assertEqual(json.dumps(E134._plain(out), sort_keys=True), json.dumps(E134._plain(again), sort_keys=True))
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.report_ruler(out)
        self.assertIn("物差しの確かめ", buf.getvalue())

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
