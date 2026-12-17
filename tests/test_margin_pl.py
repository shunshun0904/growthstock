#!/usr/bin/env python3
"""
信用評価損益率（research/margin_pl.py・build_dataset.attach_margin_pl・research/breakdown_archive.py）のテスト。

運用者の依頼（2026-12-16）「信用評価損益率の特徴量を作ってほしいです」（docs/MODEL_ADOPTION_RULES.md §129）。銘柄の番号は
作り物（9999x）。値はすべて作り物で、実際の銘柄の値は使わない。

  python3 tests/test_margin_pl.py
"""
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))

import margin_pl as MPL  # noqa: E402

A, B, ETF, PREF = "99990", "99980", "99970", "99995"


def weekdays(start, end):
    return pd.bdate_range(start, end)


def bars_for(code, days, price, vol=1000.0, factor=None, va=True):
    """日足の作り物。price は日付 -> 値段（関数か数）。値段は素の値段、AdjC は後の倍率で直したもの。"""
    days = pd.DatetimeIndex(days)
    p = np.array([price(d) if callable(price) else price for d in days], dtype=float)
    f = np.array([factor(d) if callable(factor) else 1.0 for d in days], dtype=float) if factor else np.ones(len(days))
    after = np.array([np.prod(f[i + 1:]) for i in range(len(days))])
    df = pd.DataFrame({"Date": days, "Code": code, "C": p, "Vo": vol, "AdjFactor": f, "AdjC": p * after})
    if va:
        df["Va"] = p * vol
    return df


def margin_rows(code, rows):
    return pd.DataFrame([{"Date": pd.Timestamp(d), "Code": code, "LongVol": float(v), "ShrtVol": 0.0} for d, v in rows])


class PriceFrame(unittest.TestCase):
    def test_split_scale_and_adjusted_volume(self):
        days = weekdays("2020-01-06", "2020-01-09")          # 月〜木。水曜が権利落ち（0.5）
        b = bars_for(A, days, lambda d: 100.0 if d < pd.Timestamp("2020-01-08") else 50.0,
                     factor=lambda d: 0.5 if d == pd.Timestamp("2020-01-08") else 1.0)
        pf = MPL.price_frame(b)
        self.assertEqual(pf["G"].round(12).tolist(), [0.5, 0.5, 1.0, 1.0])
        # 今の単位の終値は分割をまたいでも同じ（50）
        self.assertEqual(pf["close"].tolist(), [50.0, 50.0, 50.0, 50.0])
        # 今の単位の出来高 = 素の出来高 ÷ G。売買代金は円のまま
        self.assertEqual(pf["cum_vo"].tolist(), [2000.0, 4000.0, 5000.0, 6000.0])
        self.assertEqual(pf["cum_tv"].tolist(), [100000.0, 200000.0, 250000.0, 300000.0])

    def test_missing_turnover_uses_close_times_volume(self):
        b = bars_for(A, weekdays("2020-01-06", "2020-01-07"), 10.0, vol=5.0, va=False)
        pf = MPL.price_frame(b)
        self.assertEqual(pf["cum_tv"].tolist(), [50.0, 100.0])

    def test_breakdown_netting_by_day(self):
        days = weekdays("2020-01-06", "2020-01-08")
        b = bars_for(A, days, 100.0)
        bd = pd.DataFrame({"Date": days, "Code": A, "MrgnBuyNewVa": [1000.0, 3300.0, 0.0],
                           "MrgnBuyNewVo": [10.0, 30.0, 0.0], "MrgnSellCloseVo": [10.0, 10.0, 5.0]})
        pf = MPL.price_frame(b, bd)
        self.assertEqual(pf["cum_nvo"].tolist(), [10.0, 40.0, 40.0])
        # 日ごとに相殺: 1日目は 10 と 10 で残り無し、2日目は新規 20 残り（代金は 3300 × 20/30）、3日目は返済 5 残り
        self.assertEqual(pf["cum_bn"].tolist(), [0.0, 20.0, 20.0])
        self.assertAlmostEqual(pf["cum_vn"].iloc[-1], 2200.0)
        self.assertEqual(pf["cum_sn"].tolist(), [0.0, 0.0, 5.0])
        self.assertTrue(pf.attrs["bd_close"])
        self.assertEqual(pf.attrs["bd_first"], days[0])

    def test_duplicate_rows_stop(self):
        b = bars_for(A, weekdays("2020-01-06", "2020-01-06"), 1.0)
        with self.assertRaises(ValueError):
            MPL.price_frame(pd.concat([b, b]))


def weekly_setup(prices_by_week, start="2019-01-07", weeks=None, code=A, extra_bars=None):
    """週ごとに値段が一定の日足（その週の平均約定値 = その値段）。prices_by_week: 週の金曜 -> 値段。"""
    fridays = sorted(prices_by_week)
    end = fridays[-1]
    days = weekdays(start, end)

    def price(d):
        for fr in fridays:
            if d <= fr:
                return prices_by_week[fr]
        return prices_by_week[fridays[-1]]
    b = bars_for(code, days, price)
    if extra_bars is not None:
        b = pd.concat([b, extra_bars], ignore_index=True)
    return b


class WeeklyCostVwap(unittest.TestCase):
    def setUp(self):
        self.fr = [pd.Timestamp(x) for x in ("2020-01-10", "2020-01-17", "2020-01-24", "2020-01-31", "2020-02-07",
                                              "2020-02-14")]
        prices = dict(zip(self.fr, [100.0, 100.0, 120.0, 90.0, 80.0, 90.0]))
        prices[pd.Timestamp("2019-12-27")] = 100.0
        self.bars = weekly_setup(prices, start="2019-12-23")
        self.m = margin_rows(A, [(self.fr[0], 0), (self.fr[1], 100), (self.fr[2], 150), (self.fr[3], 75),
                                 (self.fr[4], 0), (self.fr[5], 10)])

    def test_moving_average_steps(self):
        w = MPL.weekly_cost(self.m, self.bars, method="vwap")
        self.assertEqual(w["cost"].round(6).tolist(), [0.0, 10000.0, 16000.0, 8000.0, 0.0, 900.0])
        self.assertEqual(w["valid"].tolist(), [False, True, True, True, False, True])
        self.assertEqual(w["kind"].tolist()[1:4], [MPL.KIND_FRESH] * 3)
        # 減った週は平均取得単価を変えない
        self.assertAlmostEqual(w["avg"].iloc[2], w["avg"].iloc[3])
        self.assertTrue(np.isnan(w["avg"].iloc[4]))

    def test_unknown_method_stops(self):
        with self.assertRaises(ValueError):
            MPL.weekly_cost(self.m, self.bars, method="x")

    def test_breakdown_method_needs_breakdown(self):
        with self.assertRaises(ValueError):
            MPL.weekly_cost(self.m, self.bars, method="breakdown")


class WeeklyCostStarts(unittest.TestCase):
    def test_initial_position_burns_in_for_26_weeks(self):
        days = weekdays("2019-01-07", "2020-03-27")
        b = bars_for(A, days, 100.0)
        fridays = [d for d in days if d.weekday() == 4 and d >= pd.Timestamp("2019-07-05")]
        m = margin_rows(A, [(d, 500) for d in fridays])
        w = MPL.weekly_cost(m, b, method="vwap")
        self.assertEqual(w["kind"].iloc[0], MPL.KIND_INIT)
        self.assertAlmostEqual(w["cost"].iloc[0], 500 * 100.0)
        first_ok = w.loc[w["valid"], "Date"].min()
        self.assertEqual((first_ok - w["Date"].iloc[0]).days, 182)
        self.assertFalse(w.loc[w["Date"] < w["Date"].iloc[0] + pd.Timedelta(days=182), "valid"].any())

    def test_new_listing_is_not_burned_in(self):
        old = bars_for(B, weekdays("2019-01-07", "2020-03-27"), 50.0)      # 日足の始まりを決める別の銘柄
        days = weekdays("2019-10-07", "2020-03-27")
        b = pd.concat([old, bars_for(A, days, lambda d: 100.0 if d < pd.Timestamp("2019-11-01") else 200.0)])
        fridays = [d for d in days if d.weekday() == 4 and d >= pd.Timestamp("2019-11-15")]
        m = margin_rows(A, [(d, 100) for d in fridays])
        w = MPL.weekly_cost(m, b, method="vwap")
        self.assertEqual(w["kind"].iloc[0], MPL.KIND_LISTING)
        self.assertTrue(w["valid"].iloc[0])
        # 上場からの平均の約定値（100 が 19日・200 が 11日。出来高は同じ）
        self.assertAlmostEqual(w["avg"].iloc[0], (100.0 * 19 + 200.0 * 11) / 30)

    def test_long_gap_restarts_with_burn_in(self):
        days = weekdays("2019-01-07", "2020-12-25")
        b = bars_for(A, days, 100.0)
        fr = [d for d in days if d.weekday() == 4]
        rows = [(d, 0) for d in fr if d < pd.Timestamp("2019-03-01")]
        rows += [(d, 100) for d in fr if pd.Timestamp("2019-03-01") <= d < pd.Timestamp("2019-06-01")]
        rows += [(d, 100) for d in fr if d >= pd.Timestamp("2019-08-02")]          # 2か月途切れる
        w = MPL.weekly_cost(margin_rows(A, rows), b, method="vwap")
        k = w.set_index("Date")["kind"]
        self.assertEqual(k[pd.Timestamp("2019-03-01")], MPL.KIND_FRESH)
        self.assertEqual(k[pd.Timestamp("2019-08-02")], MPL.KIND_RESET)
        v = w.set_index("Date")["valid"]
        self.assertFalse(v[pd.Timestamp("2019-08-02")])
        self.assertTrue(v[pd.Timestamp("2020-02-07")])

    def test_split_does_not_count_as_new_buying(self):
        # 2020-01-15（水）に 1→2 の分割。素の買い残は 100 → 200 株（中身は同じ）、値段は 100 → 50
        days = weekdays("2019-12-02", "2020-02-28")
        ex = pd.Timestamp("2020-01-15")
        b = bars_for(A, days, lambda d: 100.0 if d < ex else 50.0, factor=lambda d: 0.5 if d == ex else 1.0)
        fr = [d for d in days if d.weekday() == 4]
        m = margin_rows(A, [(d, 0) for d in fr[:1]] + [(d, 100 if d < ex else 200) for d in fr[1:]])
        w = MPL.weekly_cost(m, b, method="vwap")
        self.assertEqual(w["N"].round(9).iloc[1:].nunique(), 1)          # 今の単位の買い残は変わらない
        self.assertEqual(w["cost"].round(6).iloc[1:].nunique(), 1)       # 取得金額も変わらない
        attached = MPL.attach(pd.DataFrame({"Code": [A, A], "Date": [pd.Timestamp("2020-01-14"),
                                                                       pd.Timestamp("2020-01-28")],
                                            "close": [50.0, 50.0]}), w, MPL.price_frame(b), None)
        self.assertEqual(attached["credit_pl"].round(9).tolist(), [0.0, 0.0])


class BreakdownAndTurnover(unittest.TestCase):
    def setUp(self):
        self.days = weekdays("2020-01-06", "2020-01-24")
        self.bars = bars_for(A, self.days, 100.0)
        fr = [pd.Timestamp("2020-01-10"), pd.Timestamp("2020-01-17"), pd.Timestamp("2020-01-24")]
        self.m = margin_rows(A, [(fr[0], 0), (fr[1], 100), (fr[2], 100)])
        bd = pd.DataFrame({"Date": self.days, "Code": A, "MrgnBuyNewVa": 0.0, "MrgnBuyNewVo": 0.0,
                           "MrgnSellCloseVo": 0.0})
        # 2週目: 信用新規買い 100株を 110円で（日足の平均は 100）
        bd.loc[bd["Date"] == pd.Timestamp("2020-01-14"), ["MrgnBuyNewVa", "MrgnBuyNewVo"]] = [11000.0, 100.0]
        # 3週目: 月曜に返済売り 50株、水曜に新規買い 50株を 130円で（買い残は 100 のまま）
        bd.loc[bd["Date"] == pd.Timestamp("2020-01-20"), "MrgnSellCloseVo"] = 50.0
        bd.loc[bd["Date"] == pd.Timestamp("2020-01-22"), ["MrgnBuyNewVa", "MrgnBuyNewVo"]] = [6500.0, 50.0]
        self.bd = bd

    def test_breakdown_uses_margin_buy_price(self):
        pf = MPL.price_frame(self.bars, self.bd)
        w_v = MPL.weekly_cost(self.m, prices=pf, method="vwap")
        w_b = MPL.weekly_cost(self.m, prices=pf, method="breakdown")
        self.assertAlmostEqual(w_v["cost"].iloc[1], 10000.0)
        self.assertAlmostEqual(w_b["cost"].iloc[1], 11000.0)
        # 増減の差だけを見る作りでは、買い残が同じ週は取得金額も同じ
        self.assertAlmostEqual(w_b["cost"].iloc[2], 11000.0)

    def test_turnover_replaces_closed_positions(self):
        pf = MPL.price_frame(self.bars, self.bd)
        w = MPL.weekly_cost(self.m, prices=pf, method="turnover")
        # 返済 50 を平均 110 で外し（5,500）、新規 50 を 6,500 で足す: 11,000 − 5,500 + 6,500 = 12,000
        self.assertAlmostEqual(w["cost"].iloc[2], 12000.0)
        self.assertEqual(w.attrs["turnover_weeks"], 2)

    def test_same_day_round_trips_do_not_replace_cost(self):
        bd = self.bd.copy()
        bd["MrgnSellCloseVo"] = 0.0
        bd.loc[bd["Date"] == pd.Timestamp("2020-01-22"), ["MrgnBuyNewVa", "MrgnBuyNewVo", "MrgnSellCloseVo"]] = \
            [6500.0, 50.0, 50.0]
        pf = MPL.price_frame(self.bars, bd)
        w = MPL.weekly_cost(self.m, prices=pf, method="turnover")
        self.assertAlmostEqual(w["cost"].iloc[2], 11000.0)

    def test_unexplained_decrease_is_closed_at_average_cost(self):
        m = self.m.copy()
        m.loc[2, "LongVol"] = 80.0      # 売買内訳に出ない返済（現引きなど）が 20
        pf = MPL.price_frame(self.bars, self.bd)
        w = MPL.weekly_cost(m, prices=pf, method="turnover")
        self.assertAlmostEqual(w["cost"].iloc[2], 12000.0 * 80 / 100)

    def test_weeks_without_breakdown_fall_back_to_vwap(self):
        pf = MPL.price_frame(self.bars, self.bd[self.bd["Date"] >= pd.Timestamp("2020-01-20")])
        w = MPL.weekly_cost(self.m, prices=pf, method="breakdown")
        self.assertAlmostEqual(w["cost"].iloc[1], 10000.0)

    def test_turnover_needs_closing_sells(self):
        pf = MPL.price_frame(self.bars, self.bd.drop(columns=["MrgnSellCloseVo"]))
        with self.assertRaises(ValueError):
            MPL.weekly_cost(self.m, prices=pf, method="turnover")


class Truth(unittest.TestCase):
    def test_real_amounts_from_the_switch_date(self):
        days = weekdays("2026-09-07", "2026-10-09")
        b = bars_for(A, days, 100.0)
        fr = [d for d in days if d.weekday() == 4]
        m = margin_rows(A, [(fr[0], 0)] + [(d, 100) for d in fr[1:]])
        truth = pd.DataFrame({"Date": [pd.Timestamp("2026-09-25"), pd.Timestamp("2026-10-02"),
                                       pd.Timestamp("2026-10-09")], "Code": A, "LongVol": 100.0,
                              "LongVal": [9000.0, 9100.0, 0.0]})
        w = MPL.weekly_cost(m, b, method="vwap", truth=truth).set_index("Date")
        self.assertAlmostEqual(w.loc["2026-09-18", "cost"], 10000.0)
        self.assertAlmostEqual(w.loc["2026-09-25", "cost"], 9000.0)
        self.assertAlmostEqual(w.loc["2026-09-25", "cost_est"], 10000.0)
        self.assertEqual(w.loc["2026-09-25", "kind"], MPL.KIND_TRUTH)
        self.assertFalse(w.loc["2026-10-09", "valid"])       # 金額 0 は使わない
        self.assertTrue(w.loc["2026-10-09", "valid_est"])


class Attach(unittest.TestCase):
    def setUp(self):
        days = weekdays("2020-02-03", "2020-04-30")
        self.bars = pd.concat([bars_for(A, days, 100.0), bars_for(B, days, 200.0), bars_for(ETF, days, 10.0),
                               bars_for(PREF, days, 5.0)], ignore_index=True)
        self.pf = MPL.price_frame(self.bars)
        fr = [d for d in days if d.weekday() == 4]
        rows = []
        for code, n in ((A, 100), (B, 50), (ETF, 1000), (PREF, 10)):
            rows.append(margin_rows(code, [(fr[0], 0)] + [(d, n) for d in fr[1:]]))
        self.m = pd.concat(rows, ignore_index=True)
        mh = pd.DataFrame({"Date": pd.Timestamp("2020-01-31"), "Code": [A, B, ETF, PREF],
                           "Mkt": ["0111", "0112", "0109", "0111"]})
        self.w = MPL.weekly_cost(self.m, prices=self.pf, master_hist=mh, method="vwap")

    def test_used_only_from_the_publication_day(self):
        # 買い残が初めて付く 2020-02-14（金）の週は、翌週の第2営業日 = 2020-02-18（火）から使う
        s = pd.DataFrame({"Code": [A, A], "Date": [pd.Timestamp("2020-02-17"), pd.Timestamp("2020-02-18")],
                          "close": [110.0, 110.0]})
        out = MPL.attach(s, self.w, self.pf, None)
        self.assertTrue(np.isnan(out["credit_pl"].iloc[0]))     # 2/17 に使える週は 2/7（買い残 0）
        self.assertAlmostEqual(out["credit_pl"].iloc[1], 10.0)

    def test_stale_values_are_not_used(self):
        w = self.w[self.w["Date"] <= pd.Timestamp("2020-02-14")]
        s = pd.DataFrame({"Code": [A, A], "Date": [pd.Timestamp("2020-03-09"), pd.Timestamp("2020-03-12")],
                          "close": [100.0, 100.0]})
        out = MPL.attach(s, w, self.pf, None)
        # 2/14 の週は 2/18 から使える。21日後（3/10）まで
        self.assertAlmostEqual(out["credit_pl"].iloc[0], 0.0)
        self.assertTrue(np.isnan(out["credit_pl"].iloc[1]))

    def test_latest_invalid_week_does_not_fall_back(self):
        w = self.w.copy()
        last = w["Date"] == pd.Timestamp("2020-03-06")
        w.loc[last & (w["Code"] == A), "valid"] = False
        s = pd.DataFrame({"Code": [A], "Date": [pd.Timestamp("2020-03-10")], "close": [120.0]})
        out = MPL.attach(s, w, self.pf, None)
        self.assertTrue(np.isnan(out["credit_pl"].iloc[0]))

    def test_rows_and_other_columns_are_kept(self):
        s = pd.DataFrame({"Code": [B, A, B], "Date": pd.to_datetime(["2020-03-20", "2020-03-02", "2020-04-01"]),
                          "close": [210.0, 90.0, 200.0], "other": [1, 2, 3]}, index=[7, 3, 5])
        out = MPL.attach(s, self.w, self.pf, None)
        self.assertEqual(out.index.tolist(), [7, 3, 5])
        self.assertEqual(out["other"].tolist(), [1, 2, 3])
        self.assertEqual(out.columns.tolist(), ["Code", "Date", "close", "other", *MPL.COLUMNS])
        self.assertEqual(out["credit_pl"].round(9).tolist(), [5.0, -10.0, 0.0])

    def test_market_counts_common_stocks_only(self):
        s = pd.DataFrame({"Code": [A], "Date": [pd.Timestamp("2020-03-10")], "close": [100.0]})
        out = MPL.attach(s, self.w, self.pf, None, min_stocks=1)
        # 普通株は A（100株・取得 10,000）と B（50株・取得 10,000）。ETF と末尾が 0 でない番号は入れない。値段は同じ → 0%
        self.assertAlmostEqual(out["credit_pl_mkt"].iloc[0], 0.0)
        mk = MPL.market_series(self.w, self.pf.assign(close=np.where(self.pf["Code"] == A, 120.0, self.pf["close"])),
                               None, dates=[pd.Timestamp("2020-03-10")], min_stocks=1)
        self.assertEqual(int(mk["n"].iloc[0]), 2)
        self.assertAlmostEqual(mk["credit_pl_mkt"].iloc[0], (120 * 100 + 200 * 50) / 20000 * 100 - 100)

    def test_market_equals_cost_weighted_average_of_stocks(self):
        pf = self.pf.assign(close=np.where(self.pf["Code"] == A, 130.0, np.where(self.pf["Code"] == B, 150.0,
                                                                                  self.pf["close"])))
        s = pd.DataFrame({"Code": [A, B], "Date": [pd.Timestamp("2020-03-10")] * 2, "close": [130.0, 150.0]})
        out = MPL.attach(s, self.w, pf, None, min_stocks=1)
        r = out["credit_pl"].to_numpy()
        weighted = (r[0] * 10000 + r[1] * 10000) / 20000
        self.assertAlmostEqual(out["credit_pl_mkt"].iloc[0], weighted)

    def test_market_can_come_from_another_method(self):
        s = pd.DataFrame({"Code": [A], "Date": [pd.Timestamp("2020-03-10")], "close": [100.0]})
        w2 = self.w.assign(cost=self.w["cost"] * 2)
        out = MPL.attach(s, self.w, self.pf, None, weekly_mkt=w2, min_stocks=1)
        self.assertAlmostEqual(out["credit_pl"].iloc[0], 0.0)
        self.assertAlmostEqual(out["credit_pl_mkt"].iloc[0], -50.0)


class MarketMinimumAndDeferredStart(unittest.TestCase):
    def test_market_needs_enough_stocks(self):
        days = weekdays("2020-02-03", "2020-03-31")
        b = pd.concat([bars_for(A, days, 100.0), bars_for(B, days, 100.0)], ignore_index=True)
        fr = [d for d in days if d.weekday() == 4]
        m = pd.concat([margin_rows(c, [(fr[0], 0)] + [(d, 10) for d in fr[1:]]) for c in (A, B)], ignore_index=True)
        pf = MPL.price_frame(b)
        w = MPL.weekly_cost(m, prices=pf, method="vwap")
        s = pd.DataFrame({"Code": [A], "Date": [pd.Timestamp("2020-03-10")], "close": [100.0]})
        self.assertTrue(np.isnan(MPL.attach(s, w, pf, None)["credit_pl_mkt"].iloc[0]))       # 2銘柄 < 1,000
        self.assertAlmostEqual(MPL.attach(s, w, pf, None, min_stocks=2)["credit_pl_mkt"].iloc[0], 0.0)

    def test_start_without_a_price_waits_for_one(self):
        days = weekdays("2019-01-07", "2020-03-27")
        b = bars_for(A, days, 100.0)
        b.loc[b["Date"] < pd.Timestamp("2019-01-12"), ["C", "AdjC"]] = np.nan       # 最初の週は約定が無い
        b.loc[b["Date"] < pd.Timestamp("2019-01-12"), ["Vo", "Va"]] = 0.0
        fr = [d for d in days if d.weekday() == 4]
        w = MPL.weekly_cost(margin_rows(A, [(d, 50) for d in fr]), b, method="vwap")
        self.assertTrue(np.isnan(w["cost"].iloc[0]))
        self.assertAlmostEqual(w["cost"].iloc[1], 5000.0)
        self.assertEqual(w["kind"].iloc[1], MPL.KIND_INIT)
        self.assertEqual((w.loc[w["valid"], "Date"].min() - fr[1]).days, 182)


class BuildIntegration(unittest.TestCase):
    def setUp(self):
        import build_dataset as B_
        self.B = B_

    def test_off_in_production(self):
        if os.environ.get("SWEEP_MARGIN_PL"):
            self.skipTest("SWEEP_MARGIN_PL が入っている")
        self.assertEqual(self.B.MARGIN_PL, "")

    def test_config_parsing(self):
        f = self.B._margin_pl_method
        self.assertEqual(f(""), "")
        self.assertEqual(f("off"), "")
        self.assertEqual(f("turnover"), "turnover")
        self.assertEqual(MPL.CONFIGS["turnover"], ("turnover", "turnover"))
        with self.assertRaises(SystemExit):
            f("mixed")
        with self.assertRaises(SystemExit):
            f("bogus")

    def _write(self, d, truth=True, breakdown=True):
        days = weekdays("2020-02-03", "2020-04-30")
        if truth:
            pd.DataFrame({"Date": ["2026-09-25"], "Code": [A], "LongVol": [1.0], "LongVal": [1.0]}).to_parquet(
                os.path.join(d, "margindaily_2026.parquet"), index=False)
        if breakdown:
            pd.DataFrame({"Date": days.strftime("%Y-%m-%d"), "Code": A, "MrgnBuyNewVa": 0.0, "MrgnBuyNewVo": 0.0,
                          "MrgnSellCloseVo": 0.0}).to_parquet(os.path.join(d, "breakdown_2020.parquet"), index=False)
        return days

    def test_adds_only_two_columns(self):
        with tempfile.TemporaryDirectory() as d:
            days = self._write(d)
            bars = bars_for(A, days, 100.0)
            fr = [x for x in days if x.weekday() == 4]
            m = margin_rows(A, [(fr[0], 0)] + [(x, 100) for x in fr[1:]])
            s = pd.DataFrame({"Code": [A, A], "Date": pd.to_datetime(["2020-03-10", "2020-04-07"]),
                              "close": [100.0, 110.0], "x": [1.5, 2.5]}, index=[4, 9])
            with mock.patch.object(self.B.trading_calendar, "load", return_value=mock.Mock(days=list(days.date))):
                out = self.B.attach_margin_pl(s, m, bars, None, d, "turnover")
            pd.testing.assert_frame_equal(out[s.columns], s)
            self.assertEqual(out.columns.tolist(), list(s.columns) + list(MPL.COLUMNS))
            self.assertAlmostEqual(out["credit_pl"].iloc[1], 10.0)

    def test_written_columns_follow_the_flag(self):
        """
        2026-12-17: 実験154 の2回目は、作った2列が表から落ちて止まった（build() の書き出しが features.all_columns() の
        列だけで、features.py に載せていない列は捨てられていた）。MARGIN_PL のときだけ2列を書き出しに足す。本番は足さない。
        """
        import features as F
        self.assertFalse(set(MPL.COLUMNS) & set(F.all_columns()))   # features の一覧には入れていない（だから口が要る）
        with mock.patch.object(self.B, "MARGIN_PL", ""):
            self.assertEqual(self.B.extra_output_columns(), [])
        with mock.patch.object(self.B, "MARGIN_PL", "turnover"):
            self.assertEqual(self.B.extra_output_columns(), list(MPL.COLUMNS))
        import inspect
        src = inspect.getsource(self.B.build)
        self.assertIn("extra_output_columns()", src)
        self.assertIn("samples[meta_cols + feature_cols + extra_cols]", src)

    def test_stops_without_real_amounts_or_breakdown(self):
        with tempfile.TemporaryDirectory() as d:
            days = self._write(d, truth=False)
            with self.assertRaises(SystemExit):
                self.B.attach_margin_pl(pd.DataFrame(columns=["Code", "Date", "close"]),
                                        margin_rows(A, []), bars_for(A, days, 1.0), None, d, "vwap")
        with tempfile.TemporaryDirectory() as d:
            days = self._write(d, breakdown=False)
            with self.assertRaises(SystemExit):
                self.B.attach_margin_pl(pd.DataFrame(columns=["Code", "Date", "close"]),
                                        margin_rows(A, []), bars_for(A, days, 1.0), None, d, "turnover")


def make_tar(path, members, tamper=False):
    recs, blobs = [], []
    for name, text in members:
        gz = gzip.compress(text.encode("utf-8"), mtime=0)
        rows = max(len([ln for ln in text.splitlines() if ln.strip()]) - 1, 0)
        recs.append({"arcname": name, "sha256": "0" * 64 if tamper else hashlib.sha256(gz).hexdigest(), "rows": rows})
        blobs.append((name, gz))
    man = json.dumps({"members": recs}).encode("utf-8")
    with tarfile.open(path, "w") as tf:
        ti = tarfile.TarInfo("MANIFEST.json")
        ti.size = len(man)
        tf.addfile(ti, io.BytesIO(man))
        for name, gz in blobs:
            ti = tarfile.TarInfo(name)
            ti.size = len(gz)
            tf.addfile(ti, io.BytesIO(gz))


class BreakdownArchive(unittest.TestCase):
    HEADER = ("Date,Code,LongSellVa,ShrtNoMrgnVa,MrgnSellNewVa,MrgnSellCloseVa,LongBuyVa,MrgnBuyNewVa,MrgnBuyCloseVa,"
              "LongSellVo,ShrtNoMrgnVo,MrgnSellNewVo,MrgnSellCloseVo,LongBuyVo,MrgnBuyNewVo,MrgnBuyCloseVo")

    def _csv(self, rows):
        return self.HEADER + "\n" + "\n".join(f"{d},{c},1,1,1,{sc_va},1,{nva},1,1,1,1,{sc_vo},1,{nvo},1"
                                              for d, c, nva, nvo, sc_va, sc_vo in rows) + "\n"

    def test_reads_checks_and_writes_years(self):
        import breakdown_archive as BA
        with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as out:
            make_tar(os.path.join(t, "markets_breakdown__historical__201504-201505.tar"),
                     [("m/2015-04.csv.gz", self._csv([("2015-04-01", A, "1000", "10", "500", "5"),
                                                       ("2015-04-04", A, "1", "1", "1", "1")]))])
            make_tar(os.path.join(t, "markets_breakdown__live__20160104-20160105.tar"),
                     [("m/20160104.csv.gz", self._csv([("2016-01-04", A, "2000", "20", "0", "0")]))])
            cal = pd.DataFrame({"Date": ["2015-04-01", "2015-04-02", "2015-04-03", "2015-04-04"],
                                "HolDiv": ["1", "1", "1", "0"]})
            bd, st = BA.read(t, cal)
            self.assertEqual(st["non_trading_rows"], 1)          # 暦の中の休日（4/4）は外す
            self.assertEqual(st["outside_calendar_rows"], 1)     # 暦の外（2016）は外さない
            self.assertEqual(bd["MrgnBuyNewVa"].tolist(), [1000.0, 2000.0])
            self.assertEqual(bd["MrgnSellCloseVo"].tolist(), [5.0, 0.0])
            years = BA.write_years(bd, out)
            self.assertEqual(years, {2015: 1, 2016: 1})
            back = pd.read_parquet(os.path.join(out, "breakdown_2015.parquet"))
            self.assertEqual(back["Date"].tolist(), ["2015-04-01"])

    def test_reads_all_value_columns_from_a_date(self):
        """実験155: 約定代金の7列を、指定した日から後だけ読む。"""
        import breakdown_archive as BA
        with tempfile.TemporaryDirectory() as t:
            make_tar(os.path.join(t, "markets_breakdown__historical__201504-201505.tar"),
                     [("m/2015-04.csv.gz", self._csv([("2015-04-01", A, "1000", "10", "500", "5"),
                                                       ("2015-04-02", A, "3000", "30", "700", "7")]))])
            bd, st = BA.read(t, value_cols=BA.ALL_VALUE_COLS, since="2015-04-02")
            self.assertEqual(bd.columns.tolist(), ["Date", "Code"] + list(BA.ALL_VALUE_COLS))
            self.assertEqual(bd["MrgnBuyNewVa"].tolist(), [3000.0])
            self.assertEqual(bd["MrgnSellCloseVa"].tolist(), [700.0])
            self.assertNotIn("zero_new_buy_rows", st)          # 株数の列を読まないときは数えない

    def test_tampered_tar_stops(self):
        import breakdown_archive as BA
        import jq_archive_convert as JC
        with tempfile.TemporaryDirectory() as t:
            make_tar(os.path.join(t, "markets_breakdown__historical__201504-201504.tar"),
                     [("m/2015-04.csv.gz", self._csv([("2015-04-01", A, "1", "1", "1", "1")]))], tamper=True)
            with self.assertRaises(JC.ConvertError):
                BA.read(t)

    def test_missing_tar_stops(self):
        import breakdown_archive as BA
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(SystemExit):
                BA.read(t)


if __name__ == "__main__":
    unittest.main()
