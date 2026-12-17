#!/usr/bin/env python3
"""信用取引タブの表示用データ（scripts/credit_view.py）のテスト。値と銘柄はすべて作り物。

  python3 tests/test_credit_view.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import credit_view as CV  # noqa: E402


def bars(prices, start_day=24, factors=None):
    """2026-09-{start_day} から平日ではなく連番の日付で作る（暦は関係ない）。prices の None は約定なし。"""
    out = []
    for i, p in enumerate(prices):
        day = f"2026-{9 + (start_day + i - 1) // 30:02}-{(start_day + i - 1) % 30 + 1:02}"
        out.append({"Date": day, "Code": "99990", "C": p, "AdjFactor": (factors or {}).get(day, 1.0)})
    return out


def margin(day, long_vol, long_val, short_vol=0, short_val=0, pub=None):
    return {"Date": day, "PubDate": pub or day, "Code": "99990", "LongVol": long_vol, "LongVal": long_val,
            "ShrtVol": short_vol, "ShrtVal": short_val}


def as_dicts(view):
    return [dict(zip(view["columns"], r)) for r in view["rows"]]


class CreditView(unittest.TestCase):
    def test_pnl_and_ratio_from_amounts(self):
        q = bars([100.0, 110.0, 120.0])                     # 09-24・09-25・09-26
        m = [margin("2026-09-25", 1000, 100_000, 500, 60_000, pub="2026-09-26")]
        v = CV.build_credit_view(q, m)
        self.assertEqual(v["status"], "ok")
        r = as_dicts(v)[0]
        self.assertEqual(r["date"], "2026-09-25")
        self.assertEqual(r["publishedOn"], "2026-09-26")
        self.assertIsNone(r["priceDate"])                    # その日の終値を使った
        self.assertAlmostEqual(r["longPnl"], 110 / 100 - 1)  # 平均建値 100 円
        self.assertAlmostEqual(r["shortPnl"], 1 - 110 / 120, places=6)  # 平均建値 120 円（損益率は小数6桁に丸める）
        self.assertAlmostEqual(r["creditRatio"], 2.0)
        self.assertEqual((r["longShares"], r["longValue"], r["shortShares"], r["shortValue"]), (1000, 100_000, 500, 60_000))
        self.assertEqual(v["asOf"], "2026-09-25")
        self.assertEqual(v["shareBasisDate"], "2026-09-26")

    def test_weekly_rows_before_the_start_are_not_used(self):
        q = bars([100.0, 110.0, 120.0], start_day=17)
        v = CV.build_credit_view(q, [margin("2026-09-18", 1000, 100_000)])
        self.assertEqual(v["status"], "missing_balance")
        self.assertEqual(v["rows"], [])

    def test_no_short_positions_gives_no_ratio_and_no_short_pnl(self):
        v = CV.build_credit_view(bars([100.0, 110.0]), [margin("2026-09-25", 1000, 100_000, 0, 0)])
        r = as_dicts(v)[0]
        self.assertIsNone(r["creditRatio"])
        self.assertIsNone(r["shortPnl"])
        self.assertEqual(r["shortShares"], 0)
        self.assertAlmostEqual(r["longPnl"], 0.10)

    def test_no_long_positions_gives_no_long_pnl(self):
        r = as_dicts(CV.build_credit_view(bars([100.0, 110.0]), [margin("2026-09-25", 0, 0, 100, 10_000)]))[0]
        self.assertIsNone(r["longPnl"])
        self.assertEqual(r["creditRatio"], 0.0)

    def test_day_without_a_trade_uses_the_last_close(self):
        q = bars([100.0, 105.0, None, 120.0])               # 09-26 は約定なし
        r = as_dicts(CV.build_credit_view(q, [margin("2026-09-26", 1000, 100_000)]))[0]
        self.assertEqual(r["priceDate"], "2026-09-25")
        self.assertAlmostEqual(r["longPnl"], 0.05)

    def test_split_puts_shares_and_price_on_the_latest_basis(self):
        # 09-27 に 1:2 の分割（AdjFactor 0.5）。分割の前の日の株数は2倍・終値は半分にそろう。損益率は変わらない
        q = bars([100.0, 110.0, 120.0, 61.0, 62.0], factors={"2026-09-27": 0.5})
        m = [margin("2026-09-25", 1000, 100_000), margin("2026-09-27", 2000, 100_000)]
        rows = as_dicts(CV.build_credit_view(q, m))
        before, after = rows
        self.assertEqual(before["longShares"], 2000)
        self.assertAlmostEqual(before["close"], 55.0)
        self.assertAlmostEqual(before["longPnl"], 110 / 100 - 1)
        self.assertEqual(after["longShares"], 2000)
        self.assertAlmostEqual(after["close"], 61.0)
        self.assertAlmostEqual(after["longPnl"], 61 / 50 - 1)

    def test_last_close_before_a_split_is_put_on_the_same_basis(self):
        # 分割の日（09-27）に約定が無く、直前の終値（09-26・分割前の単位）を使う。単位をそろえれば損益率はずれない
        q = bars([100.0, 110.0, 120.0, None, 62.0], factors={"2026-09-27": 0.5})
        r = as_dicts(CV.build_credit_view(q, [margin("2026-09-27", 2000, 100_000)]))[0]
        self.assertEqual(r["priceDate"], "2026-09-26")
        self.assertAlmostEqual(r["close"], 60.0)
        self.assertAlmostEqual(r["longPnl"], 60 / 50 - 1)

    def test_rows_after_the_last_bar_are_not_used_and_duplicates_keep_the_latest_publication(self):
        q = bars([100.0, 110.0])                            # 09-24・09-25
        m = [margin("2026-09-25", 1000, 100_000, pub="2026-09-26"), margin("2026-09-25", 1000, 90_000, pub="2026-09-29"),
             margin("2026-09-26", 1000, 100_000)]
        v = CV.build_credit_view(q, m)
        self.assertEqual(len(v["rows"]), 1)
        r = as_dicts(v)[0]
        self.assertEqual(r["publishedOn"], "2026-09-29")
        self.assertAlmostEqual(r["longPnl"], 110 / 90 - 1, places=6)

    def test_bad_values_are_not_used(self):
        m = [margin("2026-09-25", -5, 100_000, "x", None)]
        r = as_dicts(CV.build_credit_view(bars([100.0, 110.0]), m))[0]
        self.assertIsNone(r["longShares"])
        self.assertIsNone(r["longPnl"])
        self.assertIsNone(r["shortShares"])
        self.assertIsNone(r["creditRatio"])

    def test_without_prices(self):
        self.assertEqual(CV.build_credit_view([], [margin("2026-09-25", 1, 1)])["status"], "missing_price")
        self.assertEqual(CV.build_credit_view(bars([None, None]), [margin("2026-09-25", 1, 1)])["status"],
                         "missing_price")

    def test_rows_are_in_date_order_with_the_declared_columns(self):
        q = bars([100.0, 110.0, 120.0, 130.0])
        m = [margin("2026-09-27", 1000, 100_000), margin("2026-09-25", 1000, 100_000)]
        v = CV.build_credit_view(q, m)
        self.assertEqual([r[0] for r in v["rows"]], ["2026-09-25", "2026-09-27"])
        self.assertTrue(all(len(r) == len(CV.COLUMNS) for r in v["rows"]))
        self.assertEqual(v["columns"], list(CV.COLUMNS))


def daily_bars(start, end, price=lambda i: 100.0 + i, factors=None, skip=()):
    """平日の日足（O・H・L・C）。skip の日は約定なし（値段が無い）。"""
    import datetime as dt
    out, cur, i = [], dt.date.fromisoformat(start), 0
    while cur <= dt.date.fromisoformat(end):
        if cur.weekday() < 5:
            day = cur.isoformat()
            p = None if day in skip else price(i)
            out.append({"Date": day, "Code": "99990", "O": p and p - 1, "H": p and p + 2, "L": p and p - 3, "C": p,
                        "AdjFactor": (factors or {}).get(day, 1.0)})
            i += 1
        cur += dt.timedelta(days=1)
    return out


class WindowAndPrices(unittest.TestCase):
    """運用者の依頼（2026-12-17 の続き）: 日次の株価も載せる・データは直近2ヶ月だけ。"""

    def test_months_before_keeps_the_day_or_uses_the_month_end(self):
        self.assertEqual(CV.months_before("2026-12-17", 2), "2026-10-17")
        self.assertEqual(CV.months_before("2026-12-31", 2), "2026-10-31")
        self.assertEqual(CV.months_before("2027-04-30", 2), "2027-02-28")
        self.assertEqual(CV.months_before("2026-01-15", 2), "2025-11-15")

    def test_only_the_last_two_months_are_kept(self):
        q = daily_bars("2026-09-25", "2026-12-17")
        m = [margin(r["Date"], 1000, 100_000) for r in q[:-1]]          # 最新の日の信用残はまだ公表されていない
        v = CV.build_credit_view(q, m)
        self.assertEqual(v["windowAfter"], "2026-10-17")
        days = [r[0] for r in v["rows"]]
        self.assertEqual(days[0], "2026-10-19")                         # 10/17 は土曜・より後の最初の平日
        self.assertEqual(days[-1], "2026-12-16")
        prices = [dict(zip(v["priceColumns"], r)) for r in v["prices"]]
        self.assertEqual(prices[0]["date"], "2026-10-19")
        self.assertEqual(prices[-1]["date"], "2026-12-17")
        self.assertEqual(v["priceAsOf"], "2026-12-17")
        self.assertEqual(v["asOf"], "2026-12-16")
        self.assertTrue(all(d > "2026-10-17" for d in days))

    def test_boundary_day_is_excluded(self):
        q = daily_bars("2026-10-15", "2026-12-16")                     # 2か月前の同じ日 = 10/16（金）
        v = CV.build_credit_view(q, [margin("2026-10-16", 1, 100), margin("2026-10-19", 1, 100)])
        self.assertEqual(v["windowAfter"], "2026-10-16")
        self.assertEqual([r[0] for r in v["rows"]], ["2026-10-19"])
        self.assertEqual(v["prices"][0][0], "2026-10-19")

    def test_prices_are_on_the_latest_basis_and_match_the_close_used_for_pnl(self):
        q = daily_bars("2026-11-02", "2026-11-13", factors={"2026-11-09": 0.5})
        m = [margin("2026-11-04", 1000, 100_000), margin("2026-11-10", 2000, 100_000)]
        v = CV.build_credit_view(q, m)
        prices = {r[0]: dict(zip(v["priceColumns"], r)) for r in v["prices"]}
        rows = {r["date"]: r for r in as_dicts(v)}
        raw = {r["Date"]: r for r in q}
        p = prices["2026-11-04"]                                       # 分割の前の日は値段 × 0.5
        self.assertAlmostEqual(p["close"], raw["2026-11-04"]["C"] * 0.5)
        self.assertAlmostEqual(p["high"], raw["2026-11-04"]["H"] * 0.5)
        self.assertAlmostEqual(prices["2026-11-10"]["close"], raw["2026-11-10"]["C"])
        for day in ("2026-11-04", "2026-11-10"):
            self.assertAlmostEqual(prices[day]["close"], rows[day]["close"])
        for r in prices.values():
            self.assertLessEqual(r["low"], min(r["open"], r["close"]))
            self.assertGreaterEqual(r["high"], max(r["open"], r["close"]))

    def test_days_without_a_trade_have_no_candle(self):
        q = daily_bars("2026-11-02", "2026-11-06", skip={"2026-11-04"})
        v = CV.build_credit_view(q, [margin("2026-11-04", 1000, 100_000)])
        self.assertNotIn("2026-11-04", [r[0] for r in v["prices"]])
        self.assertEqual(as_dicts(v)[0]["priceDate"], "2026-11-03")

    def test_prices_are_kept_even_without_balances(self):
        v = CV.build_credit_view(daily_bars("2026-11-02", "2026-11-06"), [])
        self.assertEqual(v["status"], "missing_balance")
        self.assertEqual(len(v["prices"]), 5)


class FetcherIntegration(unittest.TestCase):
    """日次の取り込み（scripts/jquants_data_fetcher.build_stock）が、API の呼び出しを増やさずに stocks[].credit を作る。"""

    class Client:
        def __init__(self, margins):
            self.calls, self.margins = [], margins

        def equities_master(self, code):
            self.calls.append("master")
            return {"CoName": "合成テスト株式会社"}

        def daily_bars(self, *args):
            self.calls.append("bars")
            return [dict(r, O=r["C"], H=r["C"], L=r["C"], Vo=100, Va=100 * r["C"], AdjC=r["C"], AdjVo=100)
                    for r in bars([100.0, 110.0, 120.0])]

        def fin_summary(self, code):
            self.calls.append("fins")
            return []

        def margin_interest(self, *args):
            self.calls.append("margin")
            return self.margins

    def test_build_stock_adds_the_credit_view_with_the_same_api_calls(self):
        from jquants_data_fetcher import build_stock
        client = self.Client([margin("2026-09-25", 1000, 100_000, 500, 60_000)])
        stock = build_stock(client, "99990")
        self.assertEqual(client.calls, ["master", "bars", "fins", "margin"])
        self.assertEqual(stock["credit"]["status"], "ok")
        self.assertAlmostEqual(as_dicts(stock["credit"])[0]["longPnl"], 0.10)

    def test_a_failure_here_does_not_stop_the_daily_update(self):
        import jquants_data_fetcher as F
        from unittest import mock
        with mock.patch.object(F, "build_credit_view", side_effect=ValueError("boom")):
            stock = F.build_stock(self.Client([]), "99990")
        self.assertEqual(stock["credit"]["status"], "error")
        self.assertIn("supplyDemand", stock)


if __name__ == "__main__":
    unittest.main()
