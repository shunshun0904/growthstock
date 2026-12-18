#!/usr/bin/env python3
"""
実験159（research/exp/e159_credit_jump_drop.py）のテスト。値と銘柄はすべて作り物（9999x）。
出来事の判定（3営業日の倍率と終値・売り残の下限・売買代金）、比べる相手、重なりの除き方、公表日の翌営業日の寄りから測ること、
売買内訳の窓が t−2〜t と t−22〜t−3 であること、日付の固定効果と日付でまとめた検定、Actions では止めることを確かめる。

  python3 tests/test_e159_credit_jump_drop.py
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))
import e159_credit_jump_drop as E  # noqa: E402

EV, CT, FL, LQ, MK = "99990", "99991", "99992", "99993", "99994"
N = 80
I0 = 50          # 出来事の基準日（行の番号）


def make_files(d):
    """営業日 80日・5銘柄の作り物。I0 で 3日 −12%。EV は売り残が半分（倍率2倍）、CT は倍率1.05倍、
    FL は起点の売り残が出来高の0.05日分（下限に掛かる）、LQ は売買代金が小さい、MK は信用残なし（市場の平均だけ）。"""
    cal_days = pd.date_range("2026-07-27", periods=130, freq="D")
    cal = pd.DataFrame({"Date": cal_days, "HolDiv": np.where(cal_days.dayofweek < 5, "1", "0")})
    days = pd.DatetimeIndex(cal_days[cal_days.dayofweek < 5][:N])
    rows = []
    for code in (EV, CT, FL, LQ, MK):
        close = np.full(N, 1000.0)
        if code != MK:
            close[I0 - 2:I0 + 1] = [960.0, 920.0, 880.0]
            close[I0 + 1:] = 880.0 + 4.0 * np.arange(1, N - I0)       # その後は少しずつ上がる
        else:
            close = 1000.0 + np.arange(N)
        opn = close * 1.01
        va = np.full(N, 1e6 if code == LQ else 1e8)
        for i, dd in enumerate(days):
            rows.append({"Date": dd, "Code": code, "Vo": 100000.0, "Va": va[i], "AdjO": opn[i], "AdjC": close[i],
                         "AdjVo": 100000.0, "AdjFactor": 1.0})
    bars = pd.DataFrame(rows)
    md = []
    for i in range(30, N - 1):
        for code in (EV, CT, FL, LQ):
            L, S = 50000.0, 40000.0
            if code == FL:
                S = 5000.0
            if i >= I0:
                S = {EV: 20000.0, CT: 38000.0, FL: 2000.0, LQ: 20000.0}[code]
            md.append({"PubDate": days[i + 1], "Date": days[i], "Code": code, "LongVol": L, "ShrtVol": S})
    paths = {k: os.path.join(d, f"{k}.parquet") for k in ("md", "bars", "cal")}
    pd.DataFrame(md).to_parquet(paths["md"], index=False)
    bars.to_parquet(paths["bars"], index=False)
    cal.to_parquet(paths["cal"], index=False)
    return paths, days


class Events(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.paths, cls.days = make_files(cls.tmp.name)
        cls.md, cls.bars, days, cls.pos, cls.mkt, cls.val = E.load_panel(cls.paths["md"], cls.paths["bars"],
                                                                           cls.paths["cal"])
        cls.x = E.attach_rows(cls.md, cls.bars, days)
        cls.ev, cls.ctl, cls.ev_raw = E.build_sets(cls.x, 3, 1.3, -0.10)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_event_and_control(self):
        t = self.days[I0]
        self.assertEqual(list(zip(self.ev["Code"], self.ev["Date"])), [(EV, t)])
        self.assertEqual(list(zip(self.ctl["Code"], self.ctl["Date"])), [(CT, t)])
        r = self.ev.iloc[0]
        self.assertAlmostEqual(r["rr3"], 2.0)
        self.assertAlmostEqual(r["pc3"], 880.0 / 1000.0 - 1.0)

    def test_exclusions(self):
        # FL は起点の売り残が 0.05日分（< 0.1日分）、LQ は売買代金が小さいので、どちらにも入らない
        got = set(self.ev_raw["Code"]) | set(self.ctl["Code"])
        self.assertNotIn(FL, got)
        self.assertNotIn(LQ, got)
        fl = self.x[(self.x["Code"] == FL) & (self.x["Date"] == self.days[I0])].iloc[0]
        self.assertGreaterEqual(fl["rr3"], 1.3)
        self.assertFalse(bool(fl["elig3"]))

    def test_outcome_starts_next_open_after_pubdate(self):
        r = self.ev.iloc[0]
        p = I0 + 1                                     # 公表日 = 基準日の翌営業日
        self.assertEqual(r["PubDate"], self.days[p])
        self.assertEqual(r["entry_date"], self.days[p + 1])
        b = self.bars[self.bars["Code"] == EV].reset_index(drop=True)
        for h in E.HORIZONS:
            want = b.loc[p + h, "AdjC"] / b.loc[p + 1, "AdjO"] - 1.0
            self.assertAlmostEqual(r[f"ret{h}"], want, places=12)
        # 超過 = 同じ公表日の全銘柄平均を引く
        m = self.bars[self.bars["Date"] == self.days[p]]["ret5"].mean()
        self.assertAlmostEqual(float(E.excess(self.ev, self.mkt, 5).iloc[0]), r["ret5"] - m, places=12)

    def test_label_matches_definition(self):
        r = self.ev.iloc[0]
        c = self.bars[self.bars["Code"] == EV]["AdjC"].to_numpy()
        o = self.bars[self.bars["Code"] == EV]["AdjO"].to_numpy()
        p = I0 + 1
        entry = o[p + 1]
        hit = c[p + 1:p + 21].max() / entry - 1 >= 0.10
        end = c[p + 16:p + 21].mean() / entry - 1 >= 0.05
        up = c[p + 16:p + 21].mean() >= c[p + 1:p + 21].mean()
        self.assertEqual(r["label10"], float(hit and end and up))

    def test_validation_counts(self):
        self.assertEqual(self.val["md_dup"], 0)
        self.assertEqual(self.val["md_nontrading"], 0)
        self.assertEqual(self.val["md_pub_lag_tradingdays"], {"1": len(self.md)})


class Parts(unittest.TestCase):
    def test_dedup_keeps_first_within_gap(self):
        rows = pd.DataFrame({"Code": [EV] * 4 + [CT], "k": [10, 15, 21, 22, 12]})
        got = E.dedup(rows, gap=10)
        self.assertEqual(sorted(zip(got["Code"], got["k"])), [(EV, 10), (EV, 21), (CT, 12)])

    def test_drop_near_removes_same_stock_episode(self):
        # 前後10営業日（ちょうど10日離れた行も外す）。11日離れた行と別の銘柄は残す
        ctl = pd.DataFrame({"Code": [EV, EV, EV, EV, CT], "k": [5, 15, 30, 31, 15]})
        ev_raw = pd.DataFrame({"Code": [EV], "k": [20]})
        got = E.drop_near(ctl, ev_raw, gap=10)
        self.assertEqual(sorted(zip(got["Code"], got["k"])), [(EV, 5), (EV, 31), (CT, 15)])

    def test_fe_cluster_recovers_beta(self):
        rng = np.random.default_rng(0)
        rows = []
        for d in range(6):
            base = rng.normal()
            for x, n in ((1.0, 2), (0.0, 3)):
                e = rng.normal(size=n)
                e = e - e.mean()                       # 同じ日・同じ x の中で和が0 → β はちょうど 0.05
                for v in e:
                    rows.append((f"d{d}", x, base + 0.05 * x + v))
        rows.append(("only0", 0.0, 9.0))               # x の揺れが無い日付は使わない
        g, x, y = zip(*rows)
        r = E.fe_cluster(y, x, g)
        self.assertAlmostEqual(r["beta"], 0.05, places=12)
        self.assertEqual(r["dates"], 6)
        self.assertEqual(r["n_x1"], 12)
        self.assertGreater(r["se"], 0)
        few = E.fe_cluster([1.0, 2.0, 3.0, 4.0], [1, 0, 1, 0], ["a", "a", "b", "b"])
        self.assertIsNone(few["beta"])

    def test_cluster_mean(self):
        r = E.cluster_mean([0.1, 0.3, -0.1, 0.5], ["a", "b", "c", "c"])
        self.assertAlmostEqual(r["mean"], 0.2)
        self.assertEqual(r["dates"], 3)

    def test_breakdown_windows(self):
        days = pd.bdate_range("2026-08-03", periods=40)
        pos = pd.Series(np.arange(len(days)), index=days)
        t = 30
        rows = []
        for i, dd in enumerate(days):
            if t - 2 <= i <= t:
                v = dict(LongBuyVa=60, MrgnBuyNewVa=30, MrgnBuyCloseVa=10, LongSellVa=70, ShrtNoMrgnVa=5,
                         MrgnSellNewVa=5, MrgnSellCloseVa=20)
            elif t - 22 <= i <= t - 3:
                v = dict(LongBuyVa=90, MrgnBuyNewVa=10, MrgnBuyCloseVa=0, LongSellVa=50, ShrtNoMrgnVa=10,
                         MrgnSellNewVa=20, MrgnSellCloseVa=20)
            else:                                       # 窓の外（t+1 や t−23）は混ざってはいけない
                v = dict(LongBuyVa=0, MrgnBuyNewVa=1000, MrgnBuyCloseVa=0, LongSellVa=1000, ShrtNoMrgnVa=0,
                         MrgnSellNewVa=0, MrgnSellCloseVa=0)
            rows.append({"Date": dd, "Code": EV, **{k: float(a) for k, a in v.items()}})
        bd = pd.DataFrame(rows)
        mats, cidx, k0, k1 = E.breakdown_grid(bd, pos, {EV})
        got = E.bd_shares(pd.DataFrame({"Code": [EV], "k": [t]}), mats, cidx, k0, k1).iloc[0]
        self.assertAlmostEqual(got["win_margin_new_buy_of_buys"], 0.30)
        self.assertAlmostEqual(got["win_short_cover_buy_of_buys"], 0.10)
        self.assertAlmostEqual(got["win_cash_sell_of_sells"], 0.70)
        self.assertAlmostEqual(got["win_short_sell_of_sells"], 0.10)
        self.assertAlmostEqual(got["base_margin_new_buy_of_buys"], 0.10)
        self.assertAlmostEqual(got["base_cash_sell_of_sells"], 0.50)
        self.assertAlmostEqual(got["base_short_sell_of_sells"], 0.30)
        self.assertAlmostEqual(got["win_newbuy_per_cashsell"], 30.0 / 70.0)
        # 窓が範囲の外に出る行は欠測
        far = E.bd_shares(pd.DataFrame({"Code": [EV], "k": [5]}), mats, cidx, k0, k1).iloc[0]
        self.assertTrue(np.isnan(far["base_margin_new_buy_of_buys"]))

    def test_stops_on_actions(self):
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            rc = E.main(["--md", "x", "--bars", "x", "--cal", "x", "--bd-dir", "x", "--jsf-dir", "x", "--out", "x"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
