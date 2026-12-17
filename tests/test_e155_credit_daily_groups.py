#!/usr/bin/env python3
"""
実験155（research/exp/e155_credit_daily_groups.py）のテスト。値と銘柄はすべて作り物（9999x）。
日々の信用残は公表日が候補日以前の行だけを使うこと、分割をまたいだ株数の単位、売買内訳の窓が候補日を含まないこと、
検定の部品（AUC・偽発見率・同じ日の中の順位・ロジスティック回帰）を確かめる。

  python3 tests/test_e155_credit_daily_groups.py
"""
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))
import e155_credit_daily_groups as E  # noqa: E402

A = "99990"


def days(start, n):
    return pd.bdate_range(start, periods=n)


def bars(code, ds, closes, vols=None, factors=None):
    return pd.DataFrame({"Code": code, "Date": ds, "C": closes, "Vo": vols if vols is not None else [1000.0] * len(ds),
                         "AdjFactor": [(factors or {}).get(str(d.date()), 1.0) for d in ds]})


def margin(code, rows):
    """rows: (基準日, 公表日, 買い残, 買い金額, 売り残, 売り金額)"""
    return pd.DataFrame([{"Code": code, "Date": d, "PubDate": p, "LongVol": lv, "LongVal": lval, "ShrtVol": sv,
                          "ShrtVal": sval} for d, p, lv, lval, sv, sval in rows])


class Features(unittest.TestCase):
    def setUp(self):
        # 2026-09-21（月）〜。10/1 に 1:2 の分割（AdjFactor 0.5）
        self.ds = days("2026-09-21", 30)
        closes = [100.0] * 8 + [50.0] * 22
        self.b = E.with_factor(bars(A, self.ds, closes, factors={"2026-10-01": 0.5}))

    def test_factor_puts_everything_on_the_latest_basis(self):
        g = self.b.set_index("Date")["G"]
        self.assertAlmostEqual(g[pd.Timestamp("2026-09-30")], 0.5)
        self.assertAlmostEqual(g[pd.Timestamp("2026-10-01")], 1.0)
        ca = self.b.set_index("Date")["close_adj"]
        self.assertAlmostEqual(ca[pd.Timestamp("2026-09-30")], 50.0)       # 分割の前の終値 100 × 0.5
        va = self.b.set_index("Date")["vol_adj"]
        self.assertAlmostEqual(va[pd.Timestamp("2026-09-30")], 2000.0)     # 出来高 1000 ÷ 0.5
        self.assertTrue(np.isnan(self.b["vol20"].iloc[18]))
        self.assertAlmostEqual(self.b["vol20"].iloc[19], (8 * 2000 + 12 * 1000) / 20)

    def test_uses_only_balances_published_by_the_candidate_day(self):
        m = E.margin_table(margin(A, [
            ("2026-09-25", "2026-09-28", 1000, 100_000, 500, 60_000),
            ("2026-09-28", "2026-09-30", 3000, 330_000, 500, 60_000),     # 9/29 にはまだ公表されていない
        ]), self.b)
        s = pd.DataFrame({"Code": [A, A], "Date": pd.to_datetime(["2026-09-29", "2026-09-30"]), "market_cap": [1.0, 1.0]})
        out = E.attach_margin(s, m, self.b)
        self.assertEqual(str(out["bal_date"].iloc[0].date()), "2026-09-25")
        self.assertEqual(str(out["bal_date"].iloc[1].date()), "2026-09-28")
        self.assertTrue((out["pub_date"] <= s["Date"]).all())
        # 買い方の評価損益率は候補日の終値（最新の単位）÷ 平均建値（最新の単位）
        # 9/29: 平均建値 = 100,000 ÷ (1000 ÷ 0.5) = 50、終値 100 × 0.5 = 50 → 0
        self.assertAlmostEqual(out["long_pnl"].iloc[0], 0.0)
        self.assertAlmostEqual(out["short_pnl"].iloc[0], 1 - 50 / (60_000 / (500 / 0.5)))
        self.assertAlmostEqual(out["credit_ratio"].iloc[0], 2.0)
        self.assertTrue(out["has_margin"].all())

    def test_changes_are_in_the_same_units_across_a_split(self):
        # 分割の前の日 1000株（分割後の単位で 2000株）→ 分割の日 2000株は同じ建玉（増減 0）
        m = E.margin_table(margin(A, [
            ("2026-09-30", "2026-10-01", 1000, 100_000, 0, 0),
            ("2026-10-01", "2026-10-02", 2000, 100_000, 0, 0),
        ]), self.b)
        row = m[m["Date"] == pd.Timestamp("2026-10-01")].iloc[0]
        self.assertAlmostEqual(row["long_chg_1"], 0.0)
        self.assertTrue(np.isnan(row["credit_ratio"]))                   # 売り残 0 株は欠測

    def test_no_balance_before_publication_means_missing(self):
        m = E.margin_table(margin(A, [("2026-09-25", "2026-09-28", 1000, 100_000, 0, 0)]), self.b)
        s = pd.DataFrame({"Code": [A], "Date": pd.to_datetime(["2026-09-25"]), "market_cap": [1.0]})
        out = E.attach_margin(s, m, self.b)
        self.assertFalse(bool(out["has_margin"].iloc[0]))
        self.assertTrue(np.isnan(out["long_pnl"].iloc[0]))


class Breakdown(unittest.TestCase):
    def test_window_ends_the_day_before_the_candidate(self):
        td = days("2026-11-02", 10)
        rows = []
        for i, d in enumerate(td):
            rows.append({"Code": A, "Date": d, "LongBuyVa": 80.0, "MrgnBuyNewVa": 10.0 + (100 if i == 7 else 0),
                         "MrgnBuyCloseVa": 10.0, "LongSellVa": 70.0, "ShrtNoMrgnVa": 5.0, "MrgnSellNewVa": 5.0,
                         "MrgnSellCloseVa": 20.0 + (100 if i == 7 else 0)})
        bd = pd.DataFrame(rows)
        s = pd.DataFrame({"Code": [A, A], "Date": [td[7], td[8]]})
        out = E.breakdown_features(s, bd, td)
        # 1行目（候補日 = 8日目）の窓は 3〜7日目で、その日の大きな値を含まない
        self.assertAlmostEqual(out["bd_newbuy_5"].iloc[0], 0.1)
        self.assertAlmostEqual(out["bd_closesell_5"].iloc[0], 0.2)
        self.assertAlmostEqual(out["bd_short_5"].iloc[0], 0.1)
        self.assertAlmostEqual(out["bd_netmargin_5"].iloc[0], -0.1)
        self.assertAlmostEqual(out["bd_cover_5"].iloc[0], 0.1)
        self.assertGreater(out["bd_newbuy_5"].iloc[1], 0.1)              # 次の日の窓には入る
        self.assertTrue(np.isnan(out["bd_newbuy_20"].iloc[0]))           # 20営業日たまっていない

    def test_missing_when_the_data_ends_before_the_window(self):
        td = days("2026-11-02", 10)
        bd = pd.DataFrame([{"Code": A, "Date": d, **{c: 1.0 for c in E.BUY_COLS + E.SELL_COLS}} for d in td[:5]])
        out = E.breakdown_features(pd.DataFrame({"Code": [A], "Date": [td[8]]}), bd, td)
        self.assertTrue(np.isnan(out["bd_newbuy_5"].iloc[0]))


class Stats(unittest.TestCase):
    def test_auc_is_the_pairwise_probability(self):
        pos, neg = np.array([3.0, 5.0, 7.0]), np.array([1.0, 5.0, 2.0, 4.0])
        auc, p = E.auc_test(pos, neg)
        pairs = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
        self.assertAlmostEqual(auc, pairs)
        self.assertTrue(0 < p <= 1)

    def test_bh(self):
        q = E.bh([0.01, 0.04, 0.03, np.nan, 0.5])
        np.testing.assert_allclose(q[[0, 1, 2, 4]], [0.04, 0.0533333, 0.0533333, 0.5], rtol=1e-5)
        self.assertTrue(np.isnan(q[3]))

    def test_within_date_ranks_skip_single_sample_days(self):
        df = pd.DataFrame({"Date": pd.to_datetime(["2026-10-01", "2026-10-01", "2026-10-02"]), "x": [1.0, 3.0, 9.0]})
        r = E.within_date_ranks(df, "x")
        self.assertEqual(r.iloc[:2].tolist(), [0.25, 0.75])
        self.assertTrue(np.isnan(r.iloc[2]))

    def test_logit_wald_finds_the_direction(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=2000)
        c = rng.normal(size=2000)
        y = (rng.random(2000) < 1 / (1 + np.exp(-(0.8 * x)))).astype(float)
        coef, se, p = E.logit_wald(y, np.column_stack([x, c]))
        self.assertGreater(coef[0], 0.5)
        self.assertLess(p[0], 1e-6)
        self.assertGreater(p[1], 0.001)

    def test_analyze_is_local_only(self):
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            with self.assertRaises(SystemExit):
                E.analyze("x.parquet")

    def test_analyze_end_to_end_on_fake_rows(self):
        import tempfile
        rng = np.random.default_rng(1)
        n = 300
        d = pd.to_datetime(rng.choice(pd.bdate_range("2026-10-01", periods=20), n))
        y = (rng.random(n) < 0.25).astype(float)
        df = pd.DataFrame({"Code": [f"9999{i % 10}" for i in range(n)], "Date": d, "label": y,
                           "ret_20d": rng.normal(size=n), "has_margin": True})
        for f, _ in E.FEATURES:
            df[f] = rng.normal(size=n)
        df["long_pnl"] = df["long_pnl"] + 1.5 * y                        # 正例ほど大きい項目を1つだけ作る
        with tempfile.TemporaryDirectory() as t:
            path = os.path.join(t, "s.parquet")
            df.to_parquet(path, index=False)
            # analyze は Actions では止まる作り（公開のログに値の分布を出さない）。この行は作り物なので、CI でも回す
            with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": ""}):
                res = E.analyze(path)
        rows = {r["feature"]: r for r in res["rows"]}
        self.assertTrue(rows["long_pnl"]["significant"] and rows["long_pnl"]["robust"])
        self.assertGreater(rows["long_pnl"]["auc"], 0.7)
        self.assertEqual(len(res["rows"]), len(E.FEATURES) + 1)


if __name__ == "__main__":
    unittest.main()
