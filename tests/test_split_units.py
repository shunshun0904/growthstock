"""
株式分割の前後で決算の株数・1株の値を株価と同じ単位にそろえる（research/split_units.py、build_dataset.SPLIT_UNITS）。

分割の権利落ち日から未調整の終値は分割後の単位になるが、決算の株数・1株の値は次の決算までその決算の単位のまま。
決算ごとに単位を決め、分割をまたいで比べる・足す・株価と組む所だけ直す。分割をまたがない値は1ビットも変えない。
"""
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research"))

import build_dataset as B  # noqa: E402
import split_units as SU  # noqa: E402

W = SU.business_days(())          # 平日（テストはカレンダーを使わない）
L2 = np.log(2.0)


def day(x):
    return str(x)[:10]


class TestCutoff(unittest.TestCase):
    """日 B に効力が出ている分割の、権利落ち日の上限。"""

    def test_t3_era_is_three_business_days_before(self):
        # 2013-09-30（月）が基準日の分割は 9/26（木）が権利落ち、効力は 10/1。9/30 の時点では効力が無い
        self.assertEqual(day(SU.cutoff(["2013-09-30"], W)[0]), "2013-09-25")

    def test_t2_era_is_two_business_days_before(self):
        # 2024-09-30（月）が基準日なら 9/27（金）が権利落ち（T+2）。9/26 以前の権利落ちは 9/30 に効力がある
        self.assertEqual(day(SU.cutoff(["2024-09-30"], W)[0]), "2024-09-26")

    def test_weekend_counts_from_last_business_day(self):
        self.assertEqual(day(SU.cutoff(["2018-09-30"], W)[0]), "2018-09-25")

    def test_missing_date(self):
        self.assertTrue(np.isnat(SU.cutoff([None], W)[0]))


class TestSplitsIndex(unittest.TestCase):
    def setUp(self):
        self.sp = SU.Splits(pd.DataFrame({
            "Code": ["A", "A", "A", "B", "C"],
            "Date": ["2020-01-06", "2021-03-29", "2022-01-04", "2020-01-06", "2020-01-06"],
            "AdjFactor": [1.0, 0.5, 0.01, 10.0, 0.9999]}))

    def test_index_adds_log_ratio_from_the_ex_date(self):
        u = self.sp.index(["A", "A", "A", "A"], ["2021-03-26", "2021-03-29", "2022-06-01", None])
        self.assertEqual(u[0], 0.0)
        self.assertAlmostEqual(u[1], L2)
        self.assertAlmostEqual(u[2], L2 + np.log(100.0))
        self.assertTrue(np.isnan(u[3]))

    def test_reverse_split_and_tiny_factor(self):
        u = self.sp.index(["B", "C", "Z"], ["2023-01-01"] * 3)
        self.assertAlmostEqual(u[0], -np.log(10.0))     # 10株を1株（併合）
        self.assertEqual(u[1], 0.0)                     # 1% 未満は分割と見ない
        self.assertEqual(u[2], 0.0)                     # 分割の無い銘柄

    def test_first_after(self):
        e, u = self.sp.first_after(["A", "A"], ["2021-01-04", "2020-06-01"], 120)
        self.assertEqual(day(e[0]), "2021-03-29")
        self.assertAlmostEqual(u[0], L2)
        self.assertTrue(np.isnat(e[1]))                 # 120日より先


class TestConvert(unittest.TestCase):
    def test_same_units_are_untouched_bitwise(self):
        v = np.array([1 / 3, 2.5e7, np.nan])
        out = SU.convert(v, [0.7, 0.7, 0.7], [0.7, 0.7, 0.7], per_share=True)
        self.assertEqual(out.tobytes(), v.tobytes())
        out = SU.convert(v, [np.nan, 0.0, 0.0], [L2, 0.0, 0.0], per_share=False)
        self.assertEqual(out.tobytes(), v.tobytes())

    def test_shares_and_per_share_go_opposite_ways(self):
        self.assertAlmostEqual(SU.convert([100.0], [0.0], [L2], per_share=True)[0], 50.0)
        self.assertAlmostEqual(SU.convert([100.0], [0.0], [L2], per_share=False)[0], 200.0)
        self.assertAlmostEqual(SU.convert([50.0], [L2], [0.0], per_share=True)[0], 100.0)


def fin(disc, pe, so, *, code="00020", tr=0.0, eps=np.nan, np_=np.nan, bps=np.nan, sheq=np.nan,
        fdiv=np.nan, div=np.nan, kind="2Q"):
    return {"Code": code, "DiscDate": disc, "DiscTime": "15:00", "CurPerEn": pe, "CurPerType": kind,
            "ShOutFY": so, "TrShFY": tr, "EPS": eps, "NP": np_, "BPS": bps, "ShEq": sheq,
            "FDivAnn": fdiv, "DivAnn": div}


#: 1株を2株にする分割。基準日 2024-09-30（期末）、権利落ち 9/27（T+2）、効力 10/1
SPLIT_2024 = pd.DataFrame({"Code": ["00020"], "Date": ["2024-09-27"], "AdjFactor": [0.5]})


class TestDisclosureUnits(unittest.TestCase):
    def units(self, rows, adj=SPLIT_2024):
        return SU.disclosure_units(pd.DataFrame(rows), SU.Splits(adj), W)

    def test_no_split_everything_in_the_same_units(self):
        u = self.units([fin("2024-08-09", "2024-06-30", 1e6), fin("2024-11-08", "2024-09-30", 1e6)],
                       adj=pd.DataFrame({"Code": [], "Date": [], "AdjFactor": []}))
        for c in ("_u_sh", "_u_ps", "_u_fc", "_u_pe", "_u_dd"):
            self.assertTrue((u[c] == 0.0).all(), c)
        self.assertTrue(u["_c_post"].isna().all())

    def test_share_count_restated_to_disclosure_date(self):
        # 期末 9/30 の株数を、分割の効力（10/1）の後の開示で分割後（200万株）と書いた（実測で大半）
        u = self.units([fin("2024-08-09", "2024-06-30", 1e6), fin("2024-11-08", "2024-09-30", 2e6)])
        self.assertEqual(u["_u_sh"].iloc[0], 0.0)
        self.assertAlmostEqual(u["_u_sh"].iloc[1], L2)
        self.assertEqual(u["_u_pe"].iloc[1], 0.0)        # 期末の単位では分割前

    def test_share_count_kept_at_period_end(self):
        # 期末の株数を分割前のまま書いた（実測で少数。2010・2014年の例）
        u = self.units([fin("2024-08-09", "2024-06-30", 1e6), fin("2024-11-08", "2024-09-30", 1e6)])
        self.assertEqual(u["_u_sh"].iloc[1], 0.0)

    def test_per_share_restated_while_count_is_not(self):
        # 株数は分割前、1株純資産は分割後（純資産 10億 ÷ 200万株 = 500円）。合計に合う単位で読む
        rows = [fin("2024-08-09", "2024-06-30", 1e6, bps=1000.0, sheq=1e9),
                fin("2024-11-08", "2024-09-30", 1e6, bps=500.0, sheq=1e9)]
        u = self.units(rows)
        self.assertEqual(u["_u_sh"].iloc[1], 0.0)
        self.assertAlmostEqual(u["_u_ps"].iloc[1], L2)

    def test_per_share_follows_shares_when_consistent(self):
        rows = [fin("2024-08-09", "2024-06-30", 1e6, eps=10.0, np_=1e7),
                fin("2024-11-08", "2024-09-30", 2e6, eps=10.0, np_=2e7)]
        u = self.units(rows)
        self.assertAlmostEqual(u["_u_ps"].iloc[1], u["_u_sh"].iloc[1])

    def test_forecast_written_after_the_coming_split(self):
        # 8/9 の開示の予想配当 25円は、9/27 の分割を見越した単位（前の予想は 50円）
        rows = [fin("2024-05-10", "2024-03-31", 1e6, fdiv=50.0, kind="FY"),
                fin("2024-08-09", "2024-06-30", 1e6, fdiv=25.0, kind="1Q")]
        u = self.units(rows)
        self.assertEqual(day(u["_c_post"].iloc[1]), "2024-09-27")
        self.assertAlmostEqual(u["_u_post"].iloc[1], L2)
        self.assertEqual(u["_u_fc"].iloc[1], 0.0)        # 開示日の時点の単位は分割前のまま

    def test_forecast_on_the_current_units(self):
        rows = [fin("2024-05-10", "2024-03-31", 1e6, fdiv=50.0, kind="FY"),
                fin("2024-08-09", "2024-06-30", 1e6, fdiv=52.0, kind="1Q")]
        self.assertTrue(self.units(rows)["_c_post"].isna().all())

    def test_only_earlier_disclosures_decide(self):
        rows = [fin("2024-08-09", "2024-06-30", 1e6), fin("2024-11-08", "2024-09-30", 2e6),
                fin("2025-02-07", "2024-12-31", 2e6)]
        a = self.units(rows)
        b = SU.disclosure_units(pd.DataFrame(rows).iloc[::-1], SU.Splits(SPLIT_2024), W).sort_index()
        pd.testing.assert_frame_equal(a, b)
        # 後の決算を足しても、前の決算の単位は変わらない
        c = self.units(rows[:2])
        pd.testing.assert_frame_equal(a.iloc[:2], c)


class TestQuarterizeWithSplitUnits(unittest.TestCase):
    """
    1株を2株にする分割（基準日 2025-09-30、権利落ち 9/29、効力 10/1）。1四半期の利益は 1,000万円で一定、株数は
    100万株 -> 200万株。2Q（9/30 期末）の開示は分割の後なので、株数・1株の値・予想配当を分割後の単位で書く。
    """

    @staticmethod
    def fins():
        rows = []
        plan = [("2024-04-01", "1Q", "2024-06-30", "2024-08-05", 1), ("2024-04-01", "2Q", "2024-09-30", "2024-11-05", 2),
                ("2024-04-01", "3Q", "2024-12-31", "2025-02-05", 3), ("2024-04-01", "FY", "2025-03-31", "2025-05-12", 4),
                ("2025-04-01", "1Q", "2025-06-30", "2025-08-05", 1), ("2025-04-01", "2Q", "2025-09-30", "2025-11-05", 2)]
        for fy, kind, pe, disc, k in plan:
            post = disc >= "2025-10-01"
            sh = 2e6 if post else 1e6
            rows.append({"Code": "00030", "DiscDate": disc, "DiscTime": "15:00", "CurPerType": kind,
                         "CurFYSt": fy, "CurPerEn": pe, "Sales": 100.0 * k, "OP": 20.0 * k, "NP": 1e7 * k,
                         "EPS": 1e7 * k / sh, "Eq": 1e9, "TA": 2e9, "ShEq": 1e9, "ROE": 4.0, "FOP": 80.0,
                         "FSales": None, "FNP": None, "FEPS": None, "ShOutFY": sh, "TrShFY": 0.0,
                         "FDivAnn": (25.0 if post else 50.0) if kind != "FY" else np.nan,
                         "DivAnn": 50.0 if kind == "FY" else np.nan, "DocType": "x"})
        return pd.DataFrame(rows)

    @staticmethod
    def adj(code="00030"):
        d = pd.bdate_range("2024-01-04", "2026-01-30")
        raw = np.where(d < pd.Timestamp("2025-09-29"), 2000.0, 1000.0)
        return pd.DataFrame({"Code": code, "Date": d, "close_raw": raw, "close": np.full(len(d), 1000.0),
                             "AdjFactor": np.where(d == pd.Timestamp("2025-09-29"), 0.5, 1.0)})

    def q(self, on, fins=None, adj=None):
        with mock.patch.object(B, "SPLIT_UNITS", on):
            out = B.quarterize_panel(self.fins() if fins is None else fins, data_dir="/nonexistent",
                                     adj=self.adj() if adj is None else adj)
        return out.sort_values("DiscDate").reset_index(drop=True)

    def test_quarterly_eps_and_growth_across_the_split(self):
        off, on = self.q(False).iloc[-1], self.q(True).iloc[-1]
        # 2Q の単期の1株利益: 累計 10円（分割後）− 1Q 累計 10円（分割前）。分割後の単位では 10 − 5 = 5円
        self.assertAlmostEqual(off["eps_growth_q0"], -100.0)          # 今の作り: 0円と読み、前年 10円から −100%
        self.assertAlmostEqual(on["eps_growth_q0"], 0.0)               # 前年の 10円も分割後の単位では 5円
        self.assertAlmostEqual(on["eps_ttm"], 20.0)                    # 5円 × 4期（分割後の単位）
        self.assertAlmostEqual(off["eps_ttm"], 30.0)

    def test_dividend_and_book_value_growth_across_the_split(self):
        on = self.q(True).iloc[-1]
        self.assertAlmostEqual(on["div_growth_sym"], 0.0)              # 予想 25円（分割後）と前年 50円（分割前）
        self.assertAlmostEqual(on["bps_yoy"], 0.0)                     # 500円（分割後）と前年 1,000円（分割前）
        self.assertAlmostEqual(on["shares_yoy"], 0.0)
        self.assertAlmostEqual(self.q(False).iloc[-1]["div_growth_sym"], -100 / 3)  # 今の作り: 25 対 50

    def test_unit_columns_are_kept_only_when_on(self):
        self.assertFalse(any(c in self.q(False).columns for c in B.SPLIT_UNIT_COLS))
        on = self.q(True)
        self.assertAlmostEqual(on["_u_sh"].iloc[-1], L2)
        self.assertEqual(on["_u_sh"].iloc[0], 0.0)

    def test_later_windows_are_bitwise_equal(self):
        # 分割の後の決算だけでできた4期の窓は、今の作りと1ビットも違わない（rolling の和は前の値を足し引きして進むので、
        # 分割の近くの1期を直しても後の窓の最後の桁が動かないようにしてある）
        rows = []
        quarters = [("1Q", "06-30"), ("2Q", "09-30"), ("3Q", "12-31"), ("FY", "03-31")]
        for fy in (2024, 2025, 2026, 2027):
            for k, (kind, md) in enumerate(quarters, start=1):
                pe = f"{fy + (1 if kind == 'FY' else 0)}-{md}"
                disc = (pd.Timestamp(pe) + pd.Timedelta(days=40)).strftime("%Y-%m-%d")
                post = disc >= "2025-10-01"
                sh = 2e6 if post else 1e6
                npc = 1e7 * k * (1 + fy / 7e3) / 3       # 割り切れない値（足し方で最後の桁が動く）
                rows.append({"Code": "00030", "DiscDate": disc, "DiscTime": "15:00", "CurPerType": kind,
                             "CurFYSt": f"{fy}-04-01", "CurPerEn": pe, "Sales": 100.0 * k, "OP": 20.0 * k, "NP": npc,
                             "EPS": npc / sh, "Eq": 1e9, "TA": 2e9, "ShEq": 1e9, "ROE": 4.0, "FOP": 80.0,
                             "FSales": None, "FNP": None, "FEPS": None, "ShOutFY": sh, "TrShFY": 0.0,
                             "FDivAnn": np.nan, "DivAnn": np.nan, "DocType": "x"})
        fins = pd.DataFrame(rows)
        off, on = self.q(False, fins), self.q(True, fins)
        late = off["DiscDate"] >= "2026-11-01"         # 4期とも分割の効力の後の期（2026年度2Q以降）
        self.assertGreater(int(late.sum()), 3)
        self.assertEqual(off.loc[late, "eps_ttm"].to_numpy().tobytes(), on.loc[late, "eps_ttm"].to_numpy().tobytes())
        self.assertFalse(np.allclose(off["eps_ttm"].to_numpy(), on["eps_ttm"].to_numpy(), equal_nan=True))

    def test_no_split_leaves_every_value_bitwise_equal(self):
        fins = self.fins()
        fins["ShOutFY"] = 1e6
        fins["EPS"] = fins["NP"] / 1e6
        fins["FDivAnn"] = fins["FDivAnn"].where(fins["FDivAnn"].isna(), 50.0)
        adj = self.adj().assign(AdjFactor=1.0, close_raw=1000.0)
        off = self.q(False, fins, adj)
        on = self.q(True, fins, adj).drop(columns=[c for c in B.SPLIT_UNIT_COLS], errors="ignore")
        self.assertEqual(list(off.columns), list(on.columns))
        for c in off.columns:
            a, b = off[c].to_numpy(), on[c].to_numpy()
            if a.dtype.kind == "f":
                self.assertEqual(a.tobytes(), b.tobytes(), c)
            else:
                self.assertTrue((pd.Series(a).astype(str) == pd.Series(b).astype(str)).all(), c)



class TestSwitchDate(unittest.TestCase):
    """本番の既定（運用者の選択 2026-12-14「12/19 の週次から入れる（推奨）」）: JST の 12/19 から入る。"""

    def test_switch_on_the_weekly_retrain_day(self):
        import datetime as dt
        self.assertFalse(B.split_units_on(dt.date(2026, 12, 18)))    # 金曜の夜の連鎖までは今の作り
        self.assertTrue(B.split_units_on(dt.date(2026, 12, 19)))     # 土曜 00:00 JST の学習から
        self.assertTrue(B.split_units_on(dt.date(2027, 1, 4)))
        self.assertEqual(B.SPLIT_UNITS_FROM, dt.date(2026, 12, 19))

    def test_jst_day_boundary(self):
        """土曜 00:00 JST は金曜 15:00 UTC。ランナーの時計（UTC）ではなく JST の日付で決める。"""
        import datetime as dt
        fake = dt.datetime(2026, 12, 18, 15, 0, tzinfo=dt.timezone.utc)

        class _DT(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return fake.astimezone(tz) if tz else fake.replace(tzinfo=None)
        with mock.patch.object(B.dt, "datetime", _DT):
            self.assertEqual(B._jst_today(), dt.date(2026, 12, 19))
            self.assertTrue(B.split_units_on(B._jst_today()))


if __name__ == "__main__":
    unittest.main()
