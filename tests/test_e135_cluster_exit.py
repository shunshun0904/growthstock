#!/usr/bin/env python3
"""
実験135（research/exp/e135_cluster_exit.py。保有中の地図の位置を売りの合図に使えるか）の部品。データには触らない
（作りものの値動きと、作りものの地図の動きで確かめる）。

- 決めたこと: 実験134 と同じ線（大きな負け −10%以下・購入条件 95・惜しい帯 85・+10% の指値・20営業日・2SE）、合図のクラスタは
  過去に 100件以上、④a・④c 200回・④b 2,000回・p ≤ 0.025、参考の損切り −8%・10日目の見切り（実験131 と同じ値）
- 保有中の日付: その銘柄の日足の並びで数える（live_track.forward と同じ）。候補のない営業日と最後の選定日の後の日を足す
- 地図の動き: 取引 × 0〜19日目のクラスタ。地図に載らない日は −1。表の Code・Date が重なっていたら止める
- 損益の表: e131_exit_rl.simulate（指値を残す版）と同じ損益。指値はその日の合図より先に効く。寄りで +10% を超えても +10%。
  k日目に売ると決めたときの損益は、k+1 日目の寄りまでの値だけで決まる
- 最初に合図の出る日: 選定日（列 0）は見ない。後の日の合図を変えても、それより前の合図の日は変わらない
- 合図のクラスタ: 過去の取引だけで決める（件数の下限・2SE）。月でまとめた標準誤差は手で計算した値と合う
- 比べ方と判定: 同じ行での差。① 減る ② 過半の期間 ③ 2SE ⑤ 平均が下がらない。④a・④b・④c を足して7つともで「使える」
- ④b: 入れ替えは同じ期間の中だけで、売る日の数え上げは変わらない。先を当てる合図は通り、でたらめな合図・全部を同じ日に
  売る合図は通らない
- ④a: 入れ替えは同じ選定日の中だけ。「その頃は早く売るほうが良かった」だけの世界では、合図は付いても ④a・④b・④c で落ちる
- ④c: 入れ替えは同じ選定日で、買ったときのクラスタも同じ行の中だけ（買ったときのクラスタは変わらない）。悪い取引が
  「買ったときの場所」だけで決まる世界では、①②③④a④b⑤ がそろっても ④c で落ちる
- 一通り: 悪い取引が保有中に決まったクラスタに移る作りものの世界で「使える」になり、報告に銘柄コードが出ない
- 物差しの確かめ: 入れ替えた回では通らず、先を知っている合図は強いほど通る
- 先読みの確かめ: 後の年の表を置かないデータ置き場・控えから日を選んで読む・値とクラスタの比べ方
- クラスタの表の控え: 全銘柄の表がそろっているかの見分け

  python3 -m unittest tests.test_e135_cluster_exit
"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import cluster_map as CM  # noqa: E402
import e131_exit_rl as E131  # noqa: E402
import e134_cluster_candidates as E134  # noqa: E402
import e135_cluster_exit as E  # noqa: E402
import live_track as LT  # noqa: E402

PRE = E131.PRE
W = PRE + 1 + E.HOLD                      # 値動きの列の数（列 j = j − PRE 日目）
BAD = 3                                   # 作りものの世界で、悪い取引が移るクラスタ


def bdays(start, periods):
    return np.array(pd.bdate_range(start, periods=periods)).astype("datetime64[ns]")


def paths_from(C, dates=None, codes=None, O=None, H=None, L=None):
    """終値の表 C（(行, W)）から Paths を作る。寄りは前日の終値、高値・安値は寄りと終値の外側 0.1%。"""
    C = np.asarray(C, dtype=float)
    n = len(C)
    O = np.column_stack([C[:, 0], C[:, :-1]]) if O is None else np.asarray(O, dtype=float)
    H = np.maximum(O, C) * 1.001 if H is None else np.asarray(H, dtype=float)
    L = np.minimum(O, C) * 0.999 if L is None else np.asarray(L, dtype=float)
    dates = pd.to_datetime(np.full(n, np.datetime64("2022-01-04"))) if dates is None else pd.to_datetime(dates)
    codes = [f"{10000 + i}" for i in range(n)] if codes is None else codes
    keys = pd.DataFrame({"Code": codes, "Date": dates, "_row": np.arange(n)})
    V = np.full((n, W), 1000.0)
    T = np.ones((n, E.HOLD + 1))
    return E131.Paths(keys, O, H, L, C, V, T, np.full(n, 1000.0), np.full(n, 2.0), dates + pd.Timedelta(days=30))


def flat_then(changes):
    """1,000 円で横ばいの終値に、(日, 終値) の並びで値を入れた1取引の終値の列（その日から後はその値のまま）。"""
    c = np.full(W, 1000.0)
    for day, v in changes:
        c[PRE + day:] = v
    return c


def random_paths(n=400, seed=0, vol=0.03):
    rng = np.random.default_rng(seed)
    C = 1000 * np.exp(np.cumsum(rng.normal(0.0, vol, (n, W)), axis=1))
    O = np.column_stack([C[:, 0], C[:, :-1]]) * np.exp(rng.normal(0, vol / 2, (n, W)))
    H = np.maximum(O, C) * (1 + rng.uniform(0, vol, (n, W)))
    L = np.minimum(O, C) * (1 - rng.uniform(0, vol, (n, W)))
    return paths_from(C, O=O, H=H, L=L)


def world(n_days=380, per_day=16, seed=0, bad_share=0.10, drift=0.005, bad_drift=-0.02, noise=0.012, planted=True,
          start_only=False):
    """
    作りものの世界。営業日ごとに per_day 件の取引。ふつうの取引は少しずつ上げる。planted なら、悪い取引（bad_share の割合）は
    d0 日目の引けからクラスタ BAD に居て、d0+1 日目から下げ続ける（ほかの取引・ほかの日は BAD に居ない）。買ったとき（列 0）の
    クラスタは、BAD でない2つのどちらか（悪い取引かどうかに依らない）。
    start_only なら、悪い取引は買ったとき（列 0）からずっと BAD に居て、3日目から下げ続ける（悪いかどうかが買ったときの
    場所だけで決まる世界）。
    planted でなければ、どの取引も drift のままで、クラスタは 0〜K−1 のでたらめ。
    返すのは (Paths, 候補の表 df, 営業日, 地図の動き (行, HOLD), 悪い取引か)。
    """
    rng = np.random.default_rng(seed)
    days = bdays("2022-01-03", n_days + 40)
    n = n_days * per_day
    date = np.repeat(days[:n_days], per_day)
    bad = (rng.random(n) < bad_share) if planted else np.zeros(n, dtype=bool)
    d0 = rng.integers(2, 9, n)
    if start_only:
        d0[:] = 2
    r = rng.normal(drift, noise, (n, W))
    day = np.arange(W) - PRE
    fall = bad[:, None] & (day[None, :] > d0[:, None])
    r[fall] = rng.normal(bad_drift, noise / 2, int(fall.sum()))
    C = 1000 * np.exp(np.cumsum(r, axis=1))
    P = paths_from(C, dates=date, codes=[f"{1000 + i % per_day}0" for i in range(n)])
    P.end_date = (pd.to_datetime(date) + pd.offsets.BDay(E.HOLD)).to_numpy()
    if planted:
        others = np.array([c for c in range(CM.K) if c != BAD])
        traj = others[rng.integers(0, len(others), (n, E.HOLD))].astype(np.int8)
        k = np.arange(E.HOLD)
        traj[bad[:, None] & (k[None, :] >= d0[:, None])] = BAD
        traj[:, 0] = others[np.random.default_rng(seed + 7).integers(0, 2, n)]
        if start_only:
            traj[bad] = BAD
    else:
        traj = rng.integers(0, CM.K, (n, E.HOLD)).astype(np.int8)
    df = pd.DataFrame({"Code": P.keys["Code"].to_numpy(), "Date": date})
    score = rng.random(n)
    for a in E134.SIX:
        df[f"score_{a}"] = score                      # 3本とも同じ値（通った行が 5% 前後になる）
    return P, df, days, traj, bad


def trajs_of(traj):
    """run に渡す形（3つの地図・2つの当てはめに同じ動きを入れる）。"""
    return {f"{f}_{m}": traj for f in E.FITS for m in CM.MODES}


class Decided(unittest.TestCase):
    def test_values(self):
        self.assertEqual((E.LOSS, E.LINE, E.NEAR, E.TARGET, E.HOLD, E.Z, E.PERIOD_MIN_N), (-10.0, 95.0, 85.0, 10.0, 20, 2.0, 5))
        self.assertEqual((E.SIGNAL_MIN_N, E.SHUFFLES, E.N_PERM, E.PERM_P), (100, 200, 2000, 0.025))
        self.assertEqual((E.STOP_REF, E.HOLD10), (-8.0, 10))
        self.assertEqual(E.POWER_FRACS, (0.1, 0.2, 0.3, 0.5))
        self.assertEqual((E.PLACEBO_KINDS, E.PIT_DAYS), (("day", "start"), 10))
        self.assertEqual(E.PIT_FAMILIES, {"bars": "Date", "fins": "DiscDate", "valuation": "Date", "master_hist": "Date"})
        self.assertGreaterEqual(E.PLACEBO_SEED, E.SHUFFLES)             # ④a・④c の乱数と重ならない

    def test_same_lines_as_134_and_131(self):
        self.assertEqual((E.LOSS, E.LINE, E.NEAR, E.TARGET, E.HOLD, E.Z), (E134.LOSS, E134.LINE, E134.NEAR, E134.TARGET, E134.HOLD, E134.Z))
        self.assertEqual((E.TARGET, E.HOLD, E.STOP_REF, E.HOLD10), (E131.LIMIT, E131.HOLD, E131.STOP_REF, E131.HOLD10))
        self.assertEqual((E.TARGET, E.HOLD), (LT.TAKE_PROFIT, LT.HOLD))


class Dates(unittest.TestCase):
    def test_hold_days_are_days_without_candidates(self):
        days = bdays("2024-01-04", 10)
        cand = [days[1], days[3], days[4]]
        got = E.hold_days(cand, days)
        self.assertEqual(got, [pd.Timestamp(d) for d in (days[2], days[5], days[6], days[7], days[8], days[9])])
        self.assertEqual(E.hold_days([], days), [])

    def test_bar_dates_follow_the_stocks_own_bars(self):
        days = bdays("2024-01-04", 30)
        a = pd.DataFrame({"Code": "11110", "Date": days})
        b = pd.DataFrame({"Code": "22220", "Date": np.delete(days, 3)})        # 4日目の日足が無い銘柄
        bars = pd.concat([a, b], ignore_index=True)
        keys = pd.DataFrame({"Code": ["11110", "22220", "22220", "33330"], "Date": [days[1], days[1], days[3], days[1]]})
        got = E.bar_dates(keys, bars, upto=5)
        self.assertEqual(got.shape, (4, 6))
        np.testing.assert_array_equal(got[0], days[1:7])
        np.testing.assert_array_equal(got[1], np.delete(days, 3)[1:7])           # 自分の日足の並びで数える
        self.assertTrue(np.isnat(got[2]).all())                                # 選定日の日足が無い
        self.assertTrue(np.isnat(got[3]).all())                                # 銘柄の日足が無い

    def test_bar_dates_short_tail_is_nat(self):
        days = bdays("2024-01-04", 6)
        bars = pd.DataFrame({"Code": "11110", "Date": days})
        got = E.bar_dates(pd.DataFrame({"Code": ["11110"], "Date": [days[3]]}), bars, upto=5)
        np.testing.assert_array_equal(got[0, :3], days[3:])
        self.assertTrue(np.isnat(got[0, 3:]).all())

    def test_market_days_reads_only_dates(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for year, start in ((2021, "2021-12-28"), (2022, "2022-01-04")):
                pd.DataFrame({"Date": np.repeat(bdays(start, 3), 2), "Code": ["1", "2"] * 3}).to_parquet(
                    os.path.join(d, f"bars_{year}.parquet"), index=False)
            got = E.market_days(d, pd.Timestamp("2022-03-01"))
            np.testing.assert_array_equal(got, bdays("2022-01-04", 3))
            self.assertEqual(len(E.market_days(d, pd.Timestamp("2021-06-01"))), 6)


class Trajectories(unittest.TestCase):
    def test_labels_are_joined_by_code_and_date(self):
        days = bdays("2024-01-04", 6)
        dates = np.array([days[:4], days[1:5]])
        labels = pd.DataFrame({"Code": ["A"] * 4 + ["B"] * 3, "Date": list(days[:4]) + list(days[1:4]),
                               "cl_tech": [0, 1, 2, 3, 7, 7, 5], "cl_fund": [4] * 7})
        got = E.trajectories(["A", "B"], dates, labels, ["cl_tech", "cl_fund"])
        np.testing.assert_array_equal(got["cl_tech"], [[0, 1, 2, 3], [7, 7, 5, -1]])   # 表に無い日は −1
        np.testing.assert_array_equal(got["cl_fund"], [[4, 4, 4, 4], [4, 4, 4, -1]])
        self.assertEqual(got["cl_tech"].dtype, np.int8)

    def test_duplicated_labels_stop(self):
        days = bdays("2024-01-04", 2)
        labels = pd.DataFrame({"Code": ["A", "A"], "Date": [days[0], days[0]], "cl_tech": [0, 1]})
        with self.assertRaises(ValueError):
            E.trajectories(["A"], np.array([days]), labels, ["cl_tech"])


class Outcomes(unittest.TestCase):
    def test_table_equals_simulate_for_any_schedule(self):
        P = random_paths(600, seed=1)
        T = E.outcome_table(P)
        np.testing.assert_allclose(T["cur"], E131.simulate(P, E131.always_hold, "L")["ret"].to_numpy(), atol=1e-12)
        np.testing.assert_array_equal(T["R"][:, 0], T["cur"])
        rng = np.random.default_rng(2)
        for _ in range(5):
            ks = rng.integers(0, E.HOLD, len(P))
            sim = E131.simulate(P, E.schedule_hold_fn(ks), "L")
            np.testing.assert_allclose(E.apply_schedule(T["R"], ks), sim["ret"].to_numpy(), atol=1e-12)
            np.testing.assert_array_equal(E.sold_by_signal(T["hit_day"], ks), sim["how"].to_numpy() == "agent")

    def test_limit_comes_before_the_signal_and_gap_is_capped(self):
        up = flat_then([(3, 1120.0)])                 # 3日目に +12%（高値が指値に届く）
        gap = flat_then([(5, 1150.0)])                # 5日目の終値 +15% → 6日目の寄りが +15%
        down = flat_then([(4, 850.0)])                # 4日目の終値 −15% → 5日目の寄りが −15%
        P = paths_from(np.array([up, gap, down]))
        T = E.outcome_table(P)
        np.testing.assert_array_equal(T["hit_day"], [3, 5, E.HOLD + 1])
        self.assertEqual(T["R"][0, 2], 0.0)           # 2日目に売ると決める → 3日目の寄り（前日の終値）で 0%
        self.assertEqual(T["R"][0, 3], 10.0)          # 3日目は指値が先に効く
        self.assertEqual(T["R"][0, 10], 10.0)
        self.assertEqual(T["R"][1, 4], 0.0)           # 4日目に売ると決める → 5日目の寄りは前日の終値 = 0%
        self.assertEqual(T["R"][1, 5], 10.0)          # 5日目は指値で売れている
        self.assertAlmostEqual(T["R"][2, 3], 0.0)     # 3日目に売ると決める → 4日目の寄りは 0%
        self.assertAlmostEqual(T["R"][2, 4], -15.0)   # 4日目に売ると決める → 5日目の寄りは −15%
        self.assertAlmostEqual(T["cur"][2], -15.0)
        O = np.column_stack([P.C[:, 0], P.C[:, :-1]])
        O[1, PRE + 5] = 1130.0                        # 5日目の寄りが +13%（前の日に売ると決めていた）→ +10% で頭打ち
        self.assertEqual(E.outcome_table(paths_from(P.C, O=O))["R"][1, 4], 10.0)

    def test_sale_on_day_k_uses_prices_up_to_the_next_open(self):
        P = random_paths(300, seed=3)
        base = E.outcome_table(P)
        k = 7
        C, O, H, L = P.C.copy(), P.O.copy(), P.H.copy(), P.L.copy()
        later = slice(PRE + k + 2, None)              # k+2 日目から後
        C[:, later] *= 1.5
        O[:, later] *= 1.5
        H[:, later] *= 1.5
        L[:, later] *= 1.5
        C[:, PRE + k + 1] *= 0.5                      # k+1 日目は寄りだけ残し、高値・安値・終値を変える
        H[:, PRE + k + 1] *= 1.5
        L[:, PRE + k + 1] *= 0.5
        new = E.outcome_table(paths_from(C, O=O, H=H, L=L))
        alive = base["hit_day"] > k
        self.assertGreater(int(alive.sum()), 50)
        np.testing.assert_array_equal(new["R"][alive, k], base["R"][alive, k])
        np.testing.assert_array_equal(new["R"][~alive, k], 10.0)

    def test_reference_rules_match_e131(self):
        P = random_paths(500, seed=4)
        T = E.outcome_table(P)
        st = {k: E131.state_at(P, k)["ret_now"].to_numpy() for k in range(1, E.HOLD)}
        stop = E131.simulate(P, lambda k, rows: st[k][rows] * 100.0 > E131.STOP_REF, "L")["ret"].to_numpy()
        cut = E131.simulate(P, lambda k, rows: np.full(len(rows), k < E131.HOLD10), "L")["ret"].to_numpy()
        np.testing.assert_allclose(E.apply_schedule(T["R"], E.stop_schedule(P)), stop, atol=1e-12)
        np.testing.assert_allclose(E.apply_schedule(T["R"], E.cut_schedule(len(P))), cut, atol=1e-12)
        ctx = {"R": T["R"]}
        worst = E.check_schedules(P, ctx, {"損切り": E.stop_schedule(P), "見切り": E.cut_schedule(len(P))})
        self.assertLess(max(worst.values()), 1e-12)


class Signals(unittest.TestCase):
    def test_first_signal_ignores_day_zero(self):
        sig = np.zeros((4, E.HOLD), dtype=bool)
        sig[0, 0] = True                              # 選定日だけ → 合図なし
        sig[1, [0, 5, 9]] = True
        sig[2, 19] = True
        np.testing.assert_array_equal(E.first_signal(sig), [0, 5, 19, 0])
        self.assertTrue(sig[0, 0])                    # 渡した表は書き換えない

    def test_later_days_do_not_change_earlier_signals(self):
        rng = np.random.default_rng(0)
        sig = rng.random((200, E.HOLD)) < 0.08
        first = E.first_signal(sig)
        for k in (3, 8, 15):
            other = sig.copy()
            other[:, k + 1:] = rng.random((200, E.HOLD - k - 1)) < 0.5
            got = E.first_signal(other)
            early = (first >= 1) & (first <= k)
            np.testing.assert_array_equal(got[early], first[early])
            self.assertTrue(((got[~early] == 0) | (got[~early] > k)).all())

    def test_moved_schedule(self):
        t = np.full((4, E.HOLD), 2, dtype=np.int8)
        t[1, 6:] = 5                                  # 6日目から別のクラスタ
        t[2, 0] = -1                                  # 買ったときに地図に載らない → 合図なし
        t[2, 4:] = 1
        t[3, 3] = -1                                  # 途中で地図に載らない日は合図にしない
        t[3, 9] = 7
        np.testing.assert_array_equal(E.moved_schedule(t), [0, 6, 0, 9])

    def test_stop_and_cut_schedules(self):
        P = paths_from(np.array([flat_then([(4, 915.0)]), flat_then([(4, 925.0), (9, 900.0)]), flat_then([])]))
        np.testing.assert_array_equal(E.stop_schedule(P), [4, 9, 0])      # −8.5% は 4日目、−7.5% は合図なし → −10% の 9日目
        np.testing.assert_array_equal(E.cut_schedule(3), [10, 10, 10])


class Learning(unittest.TestCase):
    def test_mean_clustered_by_hand(self):
        d = np.array([1.0, 3.0, -2.0, 0.0, 4.0, 6.0])
        g = np.array([1, 1, 2, 2, 3, 3])
        m, se = E.mean_clustered(d, g)
        self.assertAlmostEqual(m, 2.0)
        sums = np.array([(1 - 2) + (3 - 2), (-2 - 2) + (0 - 2), (4 - 2) + (6 - 2)], dtype=float)
        self.assertAlmostEqual(se, np.sqrt((sums ** 2).sum()) / 6)
        self.assertTrue(np.isnan(E.mean_clustered(d, np.ones(6))[1]))        # 組が1つなら SE は出せない
        self.assertTrue(all(np.isnan(v) for v in E.mean_clustered([], [])))

    def test_mean_clustered_integer_groups_take_the_same_value(self):
        """月の番号（小さい整数）の速い数え方が、並べ替えて数える道と同じ値になる。空いた番号は組に数えない。"""
        rng = np.random.default_rng(3)
        d = rng.normal(0.0, 2.0, 400)
        g = rng.choice(np.array([24270, 24271, 24275, 24290]), 400)          # 年 × 12 + 月。途中の番号は空いている
        fast = E.mean_clustered(d, g)
        slow = E.mean_clustered(d, g.astype(float))
        self.assertAlmostEqual(fast[0], slow[0])
        self.assertAlmostEqual(fast[1], slow[1])
        self.assertTrue(np.isnan(E.mean_clustered(d, np.full(400, 24270))[1]))   # 組が1つ

    def test_mean_clustered_matches_e134_style(self):
        """印あり・印なしの差の SE（実験134 の diff_clustered）で、片方を 0 に固定した形と同じまとめ方になる。"""
        rng = np.random.default_rng(0)
        d = rng.normal(0.3, 1.0, 500)
        g = rng.integers(0, 12, 500)
        m, se = E.mean_clustered(d, g)
        s = pd.Series(d - d.mean()).groupby(g).sum().to_numpy()
        self.assertAlmostEqual(se, float(np.sqrt((s ** 2).sum()) / 500))
        self.assertAlmostEqual(m, float(d.mean()))

    def test_cluster_gains_first_visit(self):
        base = flat_then([(8, 800.0)])                 # 8日目に −20%（そのまま 20日目まで）
        P = paths_from(np.array([base, base, flat_then([(2, 1120.0)])]))
        T = E.outcome_table(P)
        traj = np.zeros((3, E.HOLD), dtype=np.int8)
        traj[0, 5:] = 1                                # 5日目からクラスタ 1 → 6日目の寄り（0%）で売れる
        traj[1, 12:] = 1                               # 12日目から → もう −20%
        traj[2, 4:] = 1                                # 2日目に指値で売れているので、合図は効かない
        gain, touched = E.cluster_gains(traj, T["R"], T["hit_day"], k=3)
        np.testing.assert_allclose(gain[:, 1], [20.0, 0.0, 0.0])
        np.testing.assert_array_equal(touched[:, 1], [True, True, False])
        np.testing.assert_array_equal(touched[:, 0], [True, True, True])     # クラスタ 0 には 1日目から居る
        np.testing.assert_allclose(gain[:, 0], [20.0, 20.0, -10.0])           # 1日目に売ると決める → 2日目の寄りで 0%
        self.assertFalse(touched[:, 2].any())

    def test_signal_clusters_need_n_and_two_se(self):
        rng = np.random.default_rng(0)
        n = 600
        month = np.repeat(np.arange(12), n // 12)
        gain = np.zeros((n, 3))
        gain[:, 0] = rng.normal(1.0, 3.0, n)           # はっきり正
        gain[:, 1] = rng.normal(0.05, 3.0, n)          # 正だが 2SE に届かない
        gain[:, 2] = rng.normal(5.0, 1.0, n)           # 正だが件数が足りない
        touched = np.ones((n, 3), dtype=bool)
        touched[60:, 2] = False
        picked, table = E.signal_clusters(gain, touched, np.arange(n), month)
        self.assertEqual(picked, [0])
        self.assertEqual([t["n"] for t in table], [600, 600, 60])
        self.assertEqual([t["picked"] for t in table], [True, False, False])
        self.assertEqual(E.signal_clusters(gain, touched, np.arange(n), month, min_n=50)[0], [0, 2])
        self.assertEqual(E.signal_clusters(-gain, touched, np.arange(n), month)[0], [])       # 負の側は合図にしない

    def test_signal_clusters_use_only_the_given_rows(self):
        rng = np.random.default_rng(1)
        n = 800
        month = np.repeat(np.arange(16), n // 16)
        gain = rng.normal(0.0, 3.0, (n, 2))
        gain[:400, 0] += 2.0                           # 前半（過去）だけクラスタ 0 が良い
        touched = np.ones((n, 2), dtype=bool)
        past = np.arange(400)
        base = E.signal_clusters(gain, touched, past, month)
        other = gain.copy()
        other[400:] = rng.normal(-50.0, 1.0, (400, 2))  # 過去でない行を変えても変わらない
        self.assertEqual(E.signal_clusters(other, touched, past, month), base)
        self.assertEqual(base[0], [0])

    def test_forward_schedule_uses_each_periods_own_past(self):
        n = 900
        month = np.repeat(np.arange(18), n // 18)
        gain = np.zeros((n, 2))
        touched = np.ones((n, 2), dtype=bool)
        rng = np.random.default_rng(0)
        gain[:300, 0] = rng.normal(2.0, 1.0, 300)      # 最初の過去ではクラスタ 0 が良い
        gain[300:600, 0] = rng.normal(-6.0, 1.0, 300)  # 次の期間が終わると、過去の全体では良くない
        traj = np.zeros((n, E.HOLD), dtype=np.int8)
        traj[:, 4:] = 1
        traj[::2, 2] = 0
        traj[::2, 0] = 1
        traj[::2, 1] = 1
        splits = [{"period": "A", "tr": np.arange(300), "te": np.arange(300, 600)},
                  {"period": "B", "tr": np.arange(600), "te": np.arange(600, 900)}]
        kstar, picked, tables = E.forward_schedule(traj, gain, touched, splits, month)
        self.assertEqual(picked, {"A": [0], "B": []})
        self.assertTrue((kstar[:300] == 0).all())                       # 過去だけの行には合図を入れない
        np.testing.assert_array_equal(kstar[300:600:2], 2)              # 偶数の行は 2日目にクラスタ 0
        np.testing.assert_array_equal(kstar[301:600:2], 1)              # 奇数の行は 1日目からクラスタ 0
        self.assertTrue((kstar[600:] == 0).all())                       # 期間 B は合図のクラスタなし
        self.assertEqual(sorted(tables), ["A", "B"])


class Compare(unittest.TestCase):
    def test_by_hand(self):
        cur = np.array([-20.0, -12.0, 10.0, 3.0, -15.0, 10.0, -11.0, 2.0, 10.0, -30.0, 5.0, 1.0])
        new = np.array([-5.0, -12.0, 10.0, 3.0, -2.0, 4.0, -11.0, 2.0, 10.0, -30.0, 5.0, 1.0])
        rows = np.ones(12, dtype=bool)
        rows[11] = False
        period = np.array(["A"] * 6 + ["B"] * 6, dtype=object)
        month = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
        sold = np.zeros(12, dtype=bool)
        sold[[0, 4, 5]] = True
        ks = np.zeros(12, dtype=int)
        ks[[0, 4, 5]] = [3, 5, 7]
        c = E.compare_rule(new, cur, rows, period, month, sold, ks)
        self.assertEqual(c["n"], 11)
        self.assertAlmostEqual(c["loss_cur"], 5 / 11 * 100)
        self.assertAlmostEqual(c["loss_new"], 3 / 11 * 100)
        self.assertAlmostEqual(c["d_loss"], -2 / 11 * 100)
        self.assertAlmostEqual(c["hit_cur"], 3 / 11 * 100)
        self.assertAlmostEqual(c["hit_new"], 2 / 11 * 100)
        self.assertAlmostEqual(c["d_mean"], (15.0 + 13.0 - 6.0) / 11)
        self.assertAlmostEqual(c["mean_new"] - c["mean_cur"], c["d_mean"])
        self.assertEqual((c["periods"], c["ups"]), (2, 1))                # A は減った。B は変わらない（減ったと数えない）
        self.assertEqual((c["sold"], round(c["sold_share"], 6)), (3, round(3 / 11 * 100, 6)))
        self.assertAlmostEqual(c["sold_day"], 5.0)
        d = (new[rows] <= -10) * 100.0 - (cur[rows] <= -10) * 100.0
        self.assertAlmostEqual(c["se_loss"], E.mean_clustered(d, month[rows])[1])

    def test_small_periods_are_not_counted(self):
        cur = np.array([-20.0] * 4 + [-20.0] * 6)
        new = np.array([0.0] * 4 + [0.0] * 6)
        period = np.array(["A"] * 4 + ["B"] * 6, dtype=object)
        c = E.compare_rule(new, cur, np.ones(10, dtype=bool), period, np.arange(10))
        self.assertEqual((c["periods"], c["ups"]), (1, 1))                # A は 5件未満
        self.assertEqual(E.compare_rule(new, cur, np.zeros(10, dtype=bool), period, np.arange(10))["n"], 0)

    def test_judge(self):
        base = {"d_loss": -6.0, "se_loss": 2.0, "periods": 5, "ups": 3, "d_mean": 0.0}
        self.assertTrue(E.judge(base)["ok"])
        self.assertFalse(E.judge({**base, "d_loss": 1.0})["direction"])
        self.assertFalse(E.judge({**base, "ups": 2})["majority"])                 # 5期間なら 3 以上
        self.assertFalse(E.judge({**base, "periods": 0, "ups": 0})["majority"])
        self.assertFalse(E.judge({**base, "se_loss": 3.0})["beyond"])             # ちょうど 2SE は超えていない
        self.assertFalse(E.judge({**base, "se_loss": float("nan")})["beyond"])
        self.assertFalse(E.judge({**base, "d_mean": -0.01})["mean_kept"])
        self.assertFalse(E.judge({**base, "d_mean": -0.01})["ok"])

    def test_lower_tail_p(self):
        null = np.array([-5.0, -3.0, -1.0, 0.0, 0.0, 2.0, 4.0, 6.0, 8.0])
        self.assertAlmostEqual(E.lower_tail_p(-4.0, null), 2 / 10)
        self.assertAlmostEqual(E.lower_tail_p(-9.0, null), 1 / 10)
        self.assertAlmostEqual(E.lower_tail_p(0.0, null), 6 / 10)                 # 同じ値は「実際以下」に数える
        self.assertTrue(np.isnan(E.lower_tail_p(float("nan"), null)))

    def test_final_verdict_needs_all_seven(self):
        cell = {"d_loss": -6.0, "se_loss": 2.0, "periods": 5, "ups": 4, "d_mean": 0.2}
        ev = {"cells": {E.SET_PASS: cell}, "any": True}
        ok = E.final_verdict(ev, {"p": 0.02}, {"p": 0.005}, {"p": 0.01})
        self.assertTrue(ok["ok"])
        self.assertIn("使える", E.verdict_text(ok))
        for mark in ("①", "②", "③", "④a", "④b", "④c", "⑤"):
            self.assertIn(mark, E.verdict_text(ok))
        self.assertFalse(E.final_verdict(ev, {"p": 0.03}, {"p": 0.005}, {"p": 0.01})["ok"])
        self.assertFalse(E.final_verdict(ev, {"p": 0.02}, {"p": 0.03}, {"p": 0.01})["ok"])
        no_c = E.final_verdict(ev, {"p": 0.02}, {"p": 0.005}, {"p": 0.03})
        self.assertFalse(no_c["ok"])
        self.assertEqual((no_c["beyond_era"], no_c["beyond_random"], no_c["beyond_start"]), (True, True, False))
        self.assertIn("裏付けなし", E.verdict_text(no_c))
        self.assertFalse(E.final_verdict(ev, {"p": 0.02}, {"p": 0.005}, {"p": float("nan")})["ok"])
        self.assertTrue(E.final_verdict(ev, {"p": 0.025}, {"p": 0.025}, {"p": 0.025})["ok"])   # 線はちょうどを含む
        self.assertFalse(E.final_verdict({"cells": {E.SET_PASS: {**cell, "d_mean": -0.1}}, "any": True},
                                         {"p": 0.02}, {"p": 0.005}, {"p": 0.01})["ok"])
        nan = {"p": float("nan")}
        none = E.final_verdict({"cells": {E.SET_PASS: {**cell, "d_loss": 0.0}}, "any": False}, nan, nan, nan)
        self.assertFalse(none["ok"])
        self.assertFalse(none["measurable"])
        self.assertIn("合図が付かず", E.verdict_text(none))


class SchedulePermutation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n = 240
        self.period = np.repeat(np.array(["A", "B", "C"], dtype=object), n // 3)
        big = rng.random(n) < 0.25
        cur = np.where(big, -20.0, rng.choice([10.0, 3.0, -4.0], n))
        R = np.repeat(cur[:, None], E.HOLD, axis=1)
        R[:, 1:] = np.where(cur[:, None] >= 10.0, 10.0, -1.0)            # 早く売れば −1%（指値に届く取引は +10% のまま）
        self.R, self.big, self.n = R, big, n
        self.rows = np.ones(n, dtype=bool)

    def test_permutation_keeps_the_schedule_counts_within_period(self):
        ks = np.zeros(self.n, dtype=int)
        ks[:30] = 5                                                      # 期間 A だけ合図
        null = E.schedule_permutation(self.R, ks, self.rows, self.period, 50, 0)
        self.assertEqual(len(null["d_loss"]), 50)
        b = self.big[80:]
        base = E.schedule_permutation(self.R[80:], ks[80:], self.rows[80:], self.period[80:], 20, 0)
        np.testing.assert_allclose(base["d_loss"], 0.0)                  # 合図の無い期間は入れ替えても変わらない
        self.assertTrue(b.any())
        self.assertTrue((null["d_loss"] <= 0).all())                     # 売れば大きな負けは増えない

    def test_informed_schedule_passes_and_random_one_does_not(self):
        ks = np.where(self.big, 4, 0)                                    # 大きな負けになる取引だけを売る
        real = E.compare_rule(E.apply_schedule(self.R, ks), self.R[:, 0], self.rows, self.period, np.arange(self.n) // 10)
        null = E.schedule_permutation(self.R, ks, self.rows, self.period, 400, 1)
        self.assertLess(real["d_loss"], -20.0)
        self.assertLessEqual(E.lower_tail_p(real["d_loss"], null["d_loss"]), E.PERM_P)
        self.assertGreater(null["d_loss"].mean(), real["d_loss"] + 10.0)   # でたらめに売ると、減り方はずっと小さい
        rng = np.random.default_rng(5)
        ps = []
        for _ in range(40):
            rnd = np.where(rng.random(self.n) < 0.25, 4, 0)             # 同じ割合を、でたらめに売る
            r = E.compare_rule(E.apply_schedule(self.R, rnd), self.R[:, 0], self.rows, self.period, np.arange(self.n) // 10)
            ps.append(E.lower_tail_p(r["d_loss"], E.schedule_permutation(self.R, rnd, self.rows, self.period, 200, 2)["d_loss"]))
        self.assertLess(np.mean(np.array(ps) <= E.PERM_P), 0.2)
        self.assertGreater(np.mean(ps), 0.3)

    def test_selling_everything_on_the_same_day_cannot_pass(self):
        ks = np.full(self.n, 1)
        real = E.compare_rule(E.apply_schedule(self.R, ks), self.R[:, 0], self.rows, self.period, np.arange(self.n) // 10)
        self.assertLess(real["d_loss"], -20.0)                           # 大きな負けは無くなる
        null = E.schedule_permutation(self.R, ks, self.rows, self.period, 100, 0)
        self.assertEqual(E.lower_tail_p(real["d_loss"], null["d_loss"]), 1.0)

    def test_only_rows_are_permuted(self):
        ks = np.where(self.big, 4, 0)
        rows = self.rows.copy()
        rows[::3] = False
        a = E.schedule_permutation(self.R, ks, rows, self.period, 30, 3)
        ks2 = ks.copy()
        ks2[::3] = 9                                                     # 対象でない行の合図を変えても変わらない
        b = E.schedule_permutation(self.R, ks2, rows, self.period, 30, 3)
        np.testing.assert_array_equal(a["d_loss"], b["d_loss"])
        np.testing.assert_array_equal(a["d_mean"], b["d_mean"])


class SameDay(unittest.TestCase):
    def test_permutation_stays_within_the_day(self):
        day = np.array([0, 0, 0, 1, 2, 2, 2, 2, 3, 3])
        seen = set()
        for seed in range(30):
            perm = E.same_day_perm(day, seed)
            np.testing.assert_array_equal(day[perm], day)                # 受け取るのは同じ日の行
            self.assertEqual(sorted(perm.tolist()), list(range(10)))     # 並べ替え（重なりなし）
            self.assertEqual(perm[3], 3)                                 # 1件だけの日は動かない
            seen.add(tuple(perm.tolist()))
        self.assertGreater(len(seen), 10)
        np.testing.assert_array_equal(E.same_day_perm(day, 7), E.same_day_perm(day, 7))

    def test_unsorted_days(self):
        day = np.array([2, 0, 1, 0, 2, 1, 0])
        for seed in range(10):
            np.testing.assert_array_equal(day[E.same_day_perm(day, seed)], day)

    def test_start_strata_split_the_day_by_the_starting_cluster(self):
        day = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        start = np.array([7, 7, -1, 0, 7, -1, -1, 0])
        ids = E.start_strata(day, start)
        self.assertEqual(len(set(ids.tolist())), 6)                      # (0,7) (0,−1) (0,0) (1,7) (1,−1) (1,0)
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(ids[5], ids[6])
        self.assertNotEqual(ids[0], ids[4])                              # 同じクラスタでも日が違えば別の組
        self.assertNotEqual(ids[2], ids[3])                              # 地図に載らない（−1）も1つの組
        full = E.start_strata(np.repeat(np.arange(50), 9), np.tile(np.arange(-1, 8), 50))
        self.assertEqual(len(set(full.tolist())), 450)                   # 日 × クラスタ（−1〜7）で重ならない

    def test_start_shuffle_keeps_the_starting_cluster(self):
        rng = np.random.default_rng(0)
        n = 600
        day = np.repeat(np.arange(30), 20)
        traj = rng.integers(-1, CM.K, (n, E.HOLD)).astype(np.int8)
        moved = 0
        for seed in range(5):
            perm = E.same_day_perm(E.start_strata(day, traj[:, 0]), seed)
            np.testing.assert_array_equal(day[perm], day)
            np.testing.assert_array_equal(traj[perm][:, 0], traj[:, 0])   # 買ったときのクラスタは変わらない
            moved += int((perm != np.arange(n)).sum())
        self.assertGreater(moved, n)                                     # 動く行はある

    def test_alone_share(self):
        ids = np.array([0, 0, 1, 2, 2, 2, 3])
        rows = np.array([True, False, True, True, False, False, True])
        self.assertAlmostEqual(E.alone_share(ids, rows), 50.0)           # 見る4行のうち、組に自分だけなのは 2行
        self.assertTrue(np.isnan(E.alone_share(ids, np.zeros(7, dtype=bool))))


class World(unittest.TestCase):
    """作りものの世界で一通り。"""

    @classmethod
    def setUpClass(cls):
        cls.P, cls.df, cls.days, cls.traj, cls.bad = world()
        cls.ctx = E.make_context(cls.P, cls.df, cls.days, min_train=500)

    def test_context(self):
        ctx = self.ctx
        self.assertEqual(ctx["periods"], ["2022H2", "2023H1"])
        first = np.datetime64("2022-07-01")
        d = self.P.keys["Date"].to_numpy().astype("datetime64[ns]")
        for s in ctx["splits"]:
            start = np.datetime64(E134.period_start(s["period"]), "ns")
            self.assertTrue((self.P.end_date[s["tr"]].astype("datetime64[ns]") < start).all())   # 過去は結果が出ている取引だけ
            self.assertTrue((np.array([E134.period_of(x) for x in d[s["te"]]]) == s["period"]).all())
        self.assertFalse(ctx["sets"][E.SET_ALL][d < first].any())
        self.assertTrue((ctx["sets"][E.SET_PASS] <= ctx["sets"][E.SET_NEAR]).all())
        share = ctx["sets"][E.SET_PASS].sum() / ctx["sets"][E.SET_ALL].sum()
        self.assertTrue(0.02 < share < 0.09)
        np.testing.assert_array_equal(ctx["cur"], E.outcome_table(self.P)["cur"])
        self.assertEqual(len(np.unique(ctx["day_id"])), len(np.unique(d)))

    def test_planted_cluster_is_found_and_used(self):
        ev = E.evaluate(self.traj, self.ctx)
        self.assertEqual(ev["picked"], {"2022H2": [BAD], "2023H1": [BAD]})
        c = ev["cells"][E.SET_PASS]
        self.assertLess(c["d_loss"], -5.0)
        self.assertLess(c["loss_new"], 2.0)
        self.assertGreater(c["d_mean"], 1.0)
        self.assertTrue(E.judge(c)["ok"])
        rows = self.ctx["sets"][E.SET_PASS]
        sold = E.sold_by_signal(self.ctx["hit_day"], ev["kstar"])
        self.assertTrue((sold[rows] <= self.bad[rows]).all())            # 売るのは悪い取引だけ
        self.assertEqual(c["sold"], int(sold[rows].sum()))

    def test_signals_use_only_the_past(self):
        """前向きの期間の取引の値動きを変えても、合図のクラスタは変わらない（決めるのは過去の取引だけ）。"""
        ev = E.evaluate(self.traj, self.ctx)
        ctx = dict(self.ctx)
        R = self.ctx["R"].copy()
        te = np.concatenate([s["te"] for s in self.ctx["splits"][-1:]])
        R[te] = -50.0
        ctx["R"] = R
        self.assertEqual(E.evaluate(self.traj, ctx)["picked"], ev["picked"])

    def test_run_says_usable_and_prints_no_codes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = E.run(self.P, self.ctx, trajs_of(self.traj), shuffles=39, n_perm=200)
        out = buf.getvalue()
        for m in CM.MODES:
            v = res["verdict"][m]
            self.assertTrue(v["ok"], out)
            self.assertAlmostEqual(v["p_a"], 1 / 40)                      # 入れ替えた回は合図が付かない（差 0）
            self.assertLessEqual(v["p_b"], E.PERM_P)
            self.assertLessEqual(v["p_c"], E.PERM_P)                      # 買ったときのクラスタをそろえて入れ替えても、実際が下
            self.assertEqual(res["maps"][m]["p_c"]["n"], 39)
            self.assertTrue(res["verdict_past"][m]["ok"])
            self.assertEqual(res["maps"][m]["picked"], {"2022H2": [BAD + 1], "2023H1": [BAD + 1]})
            self.assertEqual(res["maps"][m]["p_a"]["any"], 0)
        self.assertIn("**使える**", out)
        self.assertIn("損切り -8%", out)
        self.assertIn("10日目の引けで見切り", out)
        self.assertIn("買ったときのクラスタと違うクラスタ", out)
        for code in set(self.df["Code"]):
            self.assertNotIn(code, out)
        self.assertLess(max(res["check_schedules"].values()), 1e-9)
        import json
        text = json.dumps(E134._plain(res), ensure_ascii=False)
        for code in set(self.df["Code"]):
            self.assertNotIn(f'"{code}"', text)
        self.assertNotIn("kstar", text)                                  # 行ごとの値は集計に入れない

    def test_placebo_does_not_pass(self):
        zero = {"runs": 3, "any": 0, "five": 0, "a": 0, "b": 0, "c": 0, "all": 0}
        counts = E.placebo_counts({m: self.traj for m in ("tech",)}, self.ctx, 3, "day", shuffles=9, n_perm=50)
        self.assertEqual(counts["tech"], zero)                           # 入れ替えると、合図のクラスタは付かない
        counts = E.placebo_counts({m: self.traj for m in ("tech",)}, self.ctx, 3, "start", shuffles=9, n_perm=50)
        self.assertEqual(counts["tech"]["all"], 0)
        with self.assertRaises(ValueError):
            E.placebo_counts({"tech": self.traj}, self.ctx, 1, "other")
        self.assertEqual(E._PLACEBO, {})                                 # 回し終わったら、渡したものは残さない

    def test_placebo_counts_do_not_depend_on_the_workers(self):
        P, df, days, traj, _ = world(n_days=300, per_day=12, seed=3, drift=-0.006, planted=False)
        ctx = E.make_context(P, df, days, min_train=500)
        one = E.placebo_counts({"tech": traj}, ctx, 3, "day", shuffles=9, n_perm=50, workers=1)
        two = E.placebo_counts({"tech": traj}, ctx, 3, "day", shuffles=9, n_perm=50, workers=2)
        self.assertEqual(one, two)
        self.assertEqual(one["tech"]["any"], 3)                          # どの取引も下げる世界では、入れ替えても合図は付く
        self.assertEqual(one["tech"]["all"], 0)                          # それでも「使える」にはならない

    def test_shuffle_test_with_and_without_the_start(self):
        real = {"tech": E.evaluate(self.traj, self.ctx)}
        a = E.shuffle_test({"tech": self.traj}, real, self.ctx, 7)
        c = E.shuffle_test({"tech": self.traj}, real, self.ctx, 7, within_start=True)
        for q in (a, c):
            self.assertEqual(q["tech"]["n"], 7)
            self.assertAlmostEqual(q["tech"]["p"], 1 / 8)
        again = E.shuffle_test({"tech": self.traj}, real, self.ctx, 7, within_start=True)
        self.assertEqual(c, again)                                       # 同じ乱数なら同じ結果

    def test_power_grows_with_the_strength_of_the_signal(self):
        rates = E.power_rates(self.ctx, 12, fracs=(0.0, 0.5, 1.0), n_perm=200)
        self.assertEqual([r["frac"] for r in rates], [0.0, 0.5, 1.0])
        self.assertEqual(rates[0]["five"], 0)                            # 合図が無ければ通らない
        self.assertGreaterEqual(rates[2]["all"], rates[1]["all"])
        self.assertGreaterEqual(rates[2]["all"], 10)
        self.assertLess(rates[2]["d_loss"], rates[1]["d_loss"])

    def test_planted_schedule_signals_before_the_big_loss(self):
        rng = np.random.default_rng(0)
        ks = E.planted_schedule(self.ctx, 1.0, rng)
        rows = np.flatnonzero(self.ctx["sets"][E.SET_PASS])
        big = self.ctx["cur"][rows] <= E.LOSS
        new = E.apply_schedule(self.ctx["R"], ks)[rows]
        self.assertTrue((new[big & (ks[rows] > 0)] > E.LOSS).all())      # 合図の出た大きな負けは、売れば大きな負けにならない
        self.assertEqual(int((ks[rows][~big] > 0).sum()), int(min(big.sum(), (~big).sum())))
        self.assertTrue((ks[~self.ctx["sets"][E.SET_PASS]] == 0).all())   # 通った行にだけ仕込む


class EraOnly(unittest.TestCase):
    """どの取引も下げ続ける世界（「その頃は早く売るほうが良かった」だけ）。地図の動きはでたらめ。"""

    @classmethod
    def setUpClass(cls):
        cls.P, cls.df, cls.days, cls.traj, _ = world(n_days=300, per_day=12, seed=3, drift=-0.006, planted=False)
        cls.ctx = E.make_context(cls.P, cls.df, cls.days, min_train=500)

    def test_signals_appear_but_the_verdict_is_no(self):
        ev = E.evaluate(self.traj, self.ctx)
        self.assertTrue(ev["any"])
        c = ev["cells"][E.SET_PASS]
        self.assertTrue(E.judge(c)["ok"])                                # ①②③⑤ はそろってしまう
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = E.run(self.P, self.ctx, trajs_of(self.traj), shuffles=39, n_perm=200)
        v = res["verdict"]["tech"]
        self.assertFalse(v["ok"])
        self.assertGreater(v["p_a"], 0.5)                                # 入れ替えても同じように付いて同じように減る
        self.assertGreater(v["p_b"], 0.5)                                # でたらめに売っても同じだけ減る
        self.assertGreater(v["p_c"], 0.5)
        self.assertIn("裏付けなし", buf.getvalue())
        self.assertNotIn("**使える**", buf.getvalue())


class StartOnly(unittest.TestCase):
    """悪い取引が「買ったときの場所」だけで決まる世界（買ったときからずっと BAD に居て、3日目から下げる）。"""

    @classmethod
    def setUpClass(cls):
        cls.P, cls.df, cls.days, cls.traj, cls.bad = world(start_only=True)
        cls.ctx = E.make_context(cls.P, cls.df, cls.days, min_train=500)

    def test_everything_but_the_start_check_passes(self):
        ev = E.evaluate(self.traj, self.ctx)
        self.assertEqual(ev["picked"], {"2022H2": [BAD], "2023H1": [BAD]})
        self.assertTrue(E.judge(ev["cells"][E.SET_PASS])["ok"])           # ①②③⑤ はそろう（買った翌朝に売れば避けられる）
        rows = self.ctx["sets"][E.SET_PASS]
        np.testing.assert_array_equal(ev["kstar"][rows & self.bad], 1)    # 合図は1日目 = 買ったときの場所そのもの
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = E.run(self.P, self.ctx, trajs_of(self.traj), shuffles=39, n_perm=200)
        v = res["verdict"]["tech"]
        self.assertTrue(v["beyond_era"])                                 # ④a は通ってしまう
        self.assertTrue(v["beyond_random"])                              # ④b も通る
        self.assertFalse(v["beyond_start"])                              # ④c で落ちる
        self.assertEqual(v["p_c"], 1.0)                                  # 同じ場所から始まった候補と入れ替えても、まったく同じ
        self.assertFalse(v["ok"])
        self.assertNotIn("**使える**", buf.getvalue())
        self.assertIn("④c ×", buf.getvalue())


class LookAhead(unittest.TestCase):
    """先読みの確かめの部品。"""

    def test_truncated_dir_drops_later_years(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, "src"), os.path.join(d, "out")
            os.makedirs(os.path.join(src, "cluster_map"))
            for year in (2023, 2024, 2025):
                pd.DataFrame({"Date": bdays(f"{year}-12-20", 3), "Code": "1"}).to_parquet(os.path.join(src, f"bars_{year}.parquet"))
                pd.DataFrame({"DiscDate": bdays(f"{year}-11-10", 2), "Code": "1"}).to_parquet(os.path.join(src, f"fins_{year}.parquet"))
                pd.DataFrame({"PubDate": bdays(f"{year + 1}-01-10", 2)}).to_parquet(os.path.join(src, f"earndate_{year}.parquet"))
            pd.DataFrame({"Code": ["1"]}).to_parquet(os.path.join(src, "master.parquet"))
            got = E.truncated_data_dir(src, out, 2024)
            self.assertEqual(got, {"kept": 7, "dropped": 3})
            names = sorted(os.listdir(out))
            self.assertEqual(names, ["bars_2023.parquet", "bars_2024.parquet", "earndate_2023.parquet", "earndate_2024.parquet",
                                     "fins_2023.parquet", "fins_2024.parquet", "master.parquet"])
            self.assertTrue(all(os.path.islink(os.path.join(out, x)) for x in names))      # 元の表は写さない（リンク）
            self.assertEqual(len(pd.read_parquet(os.path.join(out, "bars_2024.parquet"))), 3)
            self.assertEqual(E.truncated_data_dir(src, out, 2023), {"kept": 4, "dropped": 6})    # 作り直すと前のリンクは消える
            self.assertNotIn("bars_2024.parquet", os.listdir(out))

    def test_truncated_dir_stops_on_a_later_date_in_a_kept_table(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, "src"), os.path.join(d, "out")
            os.makedirs(src)
            pd.DataFrame({"Date": bdays("2024-12-30", 3), "Code": "1"}).to_parquet(os.path.join(src, "bars_2024.parquet"))
            with self.assertRaises(SystemExit):
                E.truncated_data_dir(src, out, 2024)                     # 2025年の日付が 2024年の表に入っている

    def test_read_days_picks_the_days_from_the_cache(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a"), os.path.join(d, "b")
            days = bdays("2024-01-04", 5)
            for path, ds in ((a, days[:4]), (b, days[4:])):
                os.makedirs(path)
                chunks = [ds[i:i + 2] for i in range(0, len(ds), 2)]
                with open(os.path.join(path, "manifest.json"), "w") as fh:
                    json.dump({"dates": [str(pd.Timestamp(x).date()) for x in ds], "size": 2, "cols": ["Code", "Date"]}, fh)
                for j, ch in enumerate(chunks):
                    pd.DataFrame({"Code": ["1", "2"] * len(ch), "Date": np.repeat(ch, 2), "v": float(j)}).to_parquet(
                        os.path.join(path, f"daily_{j:02d}.parquet"), index=False)
            got = E.read_days([days[1], days[4]], a, b)
            self.assertEqual(sorted(got["Date"].unique()), [pd.Timestamp(days[1]), pd.Timestamp(days[4])])
            self.assertEqual(len(got), 4)
            with self.assertRaises(SystemExit):
                E.read_days([pd.Timestamp("2024-03-01")], a, b)          # 控えに無い日

    def test_compare_tables(self):
        rng = np.random.default_rng(0)
        days = bdays("2024-01-04", 3)
        n = 240
        base = pd.DataFrame({"Code": np.tile([f"{1000 + i}" for i in range(n)], 3), "Date": np.repeat(days, n)})
        for c in CM.COLS:
            base[c] = rng.normal(0.0, 1.0, len(base))
        fit = E134.fit_map(base)
        same = E.compare_tables(base, base.copy(), fit)
        self.assertEqual(same["values"]["n_diff"], 0)
        self.assertEqual((same["rows"], same["only_full"], same["only_cut"]), (len(base), 0, 0))
        self.assertEqual(set(same["agree"]), set(CM.MODES))
        self.assertTrue(all(v == 100.0 for v in same["agree"].values()))
        other = base.copy()
        hit = rng.random(len(other)) < 0.3
        for c in CM.COLS:
            other.loc[hit, c] = rng.normal(0.0, 1.0, int(hit.sum()))     # 3割の行の値が、後のデータで変わっていたら
        diff = E.compare_tables(base, other, fit)
        self.assertGreater(diff["values"]["n_diff"], 1000)
        self.assertTrue(all(v < 95.0 for v in diff["agree"].values()))    # クラスタの食い違いとして出る
        fewer = E.compare_tables(base, base.iloc[:-10].copy(), fit)
        self.assertEqual(fewer["only_full"], 10)


class LabelCache(unittest.TestCase):
    def test_tables_ready(self):
        with tempfile.TemporaryDirectory() as d:
            days = [pd.Timestamp(x) for x in bdays("2024-01-04", 5)]
            self.assertFalse(E.tables_ready(days, d, size=2))             # 控えが無い
            with open(os.path.join(d, "manifest.json"), "w") as fh:
                json.dump({"dates": [str(x.date()) for x in days], "size": 2, "cols": E134.KEEP}, fh)
            for j in range(2):
                pd.DataFrame({"Code": ["1"]}).to_parquet(os.path.join(d, f"daily_{j:02d}.parquet"))
            self.assertFalse(E.tables_ready(days, d, size=2))             # かたまりが1つ足りない
            pd.DataFrame({"Code": ["1"]}).to_parquet(os.path.join(d, "daily_02.parquet"))
            self.assertTrue(E.tables_ready(days, d, size=2))
            self.assertFalse(E.tables_ready(days[:-1], d, size=2))        # 日付の並びが違う

    def test_labels_key_changes_with_the_tables(self):
        with tempfile.TemporaryDirectory() as d:
            days = [pd.Timestamp(x) for x in bdays("2024-01-04", 5)]
            snap = os.path.join(d, "snapshot.parquet")
            pd.DataFrame({"Code": ["1"]}).to_parquet(snap)
            a = E.labels_key(days[:3], days[3:], days[2], snap, d, d)
            self.assertEqual(a, E.labels_key(days[:3], days[3:], days[2], snap, d, d))
            self.assertNotEqual(a, E.labels_key(days[:3], days[3:], days[1], snap, d, d))     # 当てはめ直しの境目
            self.assertNotEqual(a, E.labels_key(days[:2], days[3:], days[2], snap, d, d))     # 候補の日
            pd.DataFrame({"Code": ["1"]}).to_parquet(os.path.join(d, "daily_00.parquet"))
            os.utime(os.path.join(d, "daily_00.parquet"), (2_000_000_000, 2_000_000_000))
            self.assertNotEqual(a, E.labels_key(days[:3], days[3:], days[2], snap, d, d))     # 全銘柄の表が作り直された
            self.assertEqual(json.loads(json.dumps(E134._plain(a))), E134._plain(a))          # json に書いても同じ鍵


class NoSignal(unittest.TestCase):
    def test_nothing_picked_means_not_measurable(self):
        P, df, days, traj, _ = world(n_days=300, per_day=12, seed=5, planted=False)
        ctx = E.make_context(P, df, days, min_train=500)
        ev = E.evaluate(traj, ctx)
        self.assertFalse(ev["any"])                                      # 上げる世界では、早く売って良いクラスタは無い
        c = ev["cells"][E.SET_PASS]
        self.assertEqual((c["d_loss"], c["d_mean"], c["sold"]), (0.0, 0.0, 0))
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = E.run(P, ctx, trajs_of(traj), shuffles=5, n_perm=50)
        for m in CM.MODES:
            self.assertFalse(res["verdict"][m]["measurable"])
            self.assertFalse(res["verdict"][m]["ok"])
        self.assertIn("合図が付かず、比べられない", buf.getvalue())
        self.assertIn("合図が付かなかったので比べない", buf.getvalue())


class Text(unittest.TestCase):
    def test_small_cells_hide_rates(self):
        c = {"n": 7, "loss_cur": 50.0, "loss_new": 0.0, "d_loss": -50.0, "se_loss": 1.0, "ups": 1, "periods": 1,
             "hit_cur": 0.0, "hit_new": 0.0, "mean_cur": -9.0, "mean_new": 1.0, "d_mean": 10.0, "se_mean": 1.0,
             "sold": 3, "sold_share": 42.9, "sold_day": 4.0}
        line = E.cell_line("通った行", c)
        self.assertIn("7件", line)
        self.assertNotIn("%", line.replace("10件未満なので割合は出さない", ""))
        self.assertIn("50.0%", E.cell_line("通った行", {**c, "n": 70}))

    def test_learning_table_hides_small_clusters(self):
        t = [{"cluster": 1, "n": 4, "mean": 9.9, "se": 0.1, "picked": False},
             {"cluster": 2, "n": 240, "mean": 1.25, "se": 0.4, "picked": True}]
        s = E.learning_table(t)
        self.assertNotIn("9.9", s)
        self.assertIn("C2 240件 +1.25pt（SE 0.40）★", s)

    def test_script_mentions_what_was_decided(self):
        doc = E.__doc__
        for word in ("保有中の位置を合図にする", "大きな負け", "④a", "④b", "④c", "⑤", "損切り −8%", "10日目の見切り", "判定に使わない",
                     "--check-only", "--pit-check", "--placebo", "--power", "7つともそろったときだけ"):
            self.assertIn(word, doc)


if __name__ == "__main__":
    unittest.main()
