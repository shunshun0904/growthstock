#!/usr/bin/env python3
"""
週次の信用残の8列（research/margin_weekly.py。実験156。docs/MODEL_ADOPTION_RULES.md §131）のテスト。値と銘柄はすべて作り物（9999x）。
分割をまたいだ株数の単位、20営業日の平均出来高、分母 0 と週の抜け、4週前比、使ってよい日（翌週の第2営業日・21日まで）、
買い残の時価 ÷ 時価総額、信用倍率の変化、本番（フラグが偽）は1列も足さないことを確かめる。

  python3 tests/test_margin_weekly.py
"""
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
import margin_weekly as MW  # noqa: E402

A = "99990"
DAYS = pd.bdate_range("2026-01-05", periods=70)          # 月曜から。祝日なし


def bars(split_on=None, vol=1000.0, close=100.0):
    """毎日 出来高 vol・終値 close。split_on の日に 1:2 の分割（AdjFactor 0.5。その日から素の株数・出来高は2倍、値段は半分）。"""
    rows = []
    after = False
    for d in DAYS:
        if split_on is not None and d == pd.Timestamp(split_on):
            after = True
        f = 0.5 if (split_on is not None and d == pd.Timestamp(split_on)) else 1.0
        rows.append({"Code": A, "Date": d, "C": close / 2 if after else close, "Vo": vol * 2 if after else vol, "AdjFactor": f})
    return pd.DataFrame(rows)


def margin(rows):
    """rows: (基準日, 買い残, 売り残)。素の株数（その日の単位）"""
    return pd.DataFrame([{"Code": A, "Date": pd.Timestamp(d), "LongVol": lv, "ShrtVol": sv} for d, lv, sv in rows])


FRI = [d for d in DAYS if d.weekday() == 4]


class Table(unittest.TestCase):
    def test_units_are_the_same_across_a_split(self):
        # 3週目の水曜に分割。信用残の株数はその日から分割後の単位（素の値が2倍）→ 今の単位では変わらない
        split = FRI[2] - pd.Timedelta(days=2)
        b = bars(split_on=split)
        m = margin([(FRI[0], 1000, 500), (FRI[1], 1000, 500), (FRI[2], 2000, 1000), (FRI[3], 2000, 1000)])
        t = MW.weekly_table(m, MW.price_frame(b))
        self.assertTrue(np.allclose(t["L"], 2000.0))
        self.assertAlmostEqual(t["mrgw_long_chg_1w"].iloc[2], 0.0)       # 分割の週に +100% と出さない
        self.assertAlmostEqual(t["mrgw_short_chg_1w"].iloc[2], 0.0)
        self.assertAlmostEqual(t["mrgw_ratio_chg_1w"].iloc[2], 0.0)

    def test_days_use_the_20_day_average_volume_up_to_the_balance_date(self):
        b = bars()
        b.loc[b["Date"] == FRI[5], "Vo"] = 21000.0                        # 基準日その日の出来高も平均に入る
        m = margin([(FRI[5], 4000, 2000)])
        t = MW.weekly_table(m, MW.price_frame(b))
        avg = (19 * 1000.0 + 21000.0) / 20
        self.assertAlmostEqual(t["mrgw_long_days"].iloc[0], 4000 / avg)
        self.assertAlmostEqual(t["mrgw_short_days"].iloc[0], 2000 / avg)
        early = MW.weekly_table(margin([(FRI[2], 4000, 2000)]), MW.price_frame(b))   # 20営業日たまっていない
        self.assertTrue(np.isnan(early["mrgw_long_days"].iloc[0]))

    def test_zero_denominators_and_missing_weeks_are_missing(self):
        m = margin([(FRI[0], 0, 0), (FRI[1], 1000, 0), (FRI[3], 1200, 300), (FRI[4], 1500, 600)])
        t = MW.weekly_table(m, MW.price_frame(bars()))
        self.assertTrue(np.isnan(t["mrgw_long_chg_1w"].iloc[1]))           # 前の週が 0 株
        self.assertTrue(np.isnan(t["mrgw_short_chg_1w"].iloc[1]))
        self.assertTrue(np.isnan(t["mrgw_ratio_chg_1w"].iloc[1]))          # 売り残 0 株は倍率が無い
        self.assertTrue(np.isnan(t["mrgw_long_chg_1w"].iloc[2]))           # 1週抜けて 14日（10日より前）は1週と数えない
        self.assertAlmostEqual(t["mrgw_long_chg_1w"].iloc[3], 0.25)
        self.assertAlmostEqual(t["mrgw_ratio_chg_1w"].iloc[3], math.log((1500 / 600) / (1200 / 300)))
        self.assertFalse(np.isinf(t[list(c for c in MW.COLUMNS if c != "mrgw_long_mcap")].to_numpy(float)).any())

    def test_four_week_change_needs_the_fourth_row_within_32_days(self):
        m = margin([(FRI[i], 1000 + 100 * i, 500) for i in range(6)])
        t = MW.weekly_table(m, MW.price_frame(bars()))
        self.assertTrue(np.isnan(t["mrgw_long_chg_4w"].iloc[3]))
        self.assertAlmostEqual(t["mrgw_long_chg_4w"].iloc[4], 1400 / 1000 - 1)
        gap = margin([(FRI[i], 1000 + 100 * i, 500) for i in (0, 2, 3, 4, 5)])   # 間の週が抜けて 4つ前が 35日前
        tg = MW.weekly_table(gap, MW.price_frame(bars()))
        self.assertTrue(np.isnan(tg["mrgw_long_chg_4w"].iloc[4]))

    def test_holiday_shifted_weeks_still_count_as_one_week(self):
        # 連休で週の最後の営業日が木曜にずれても（6日・8日）1週と数える
        thu = FRI[2] - pd.Timedelta(days=1)
        t = MW.weekly_table(margin([(FRI[1], 1000, 500), (thu, 1100, 500), (FRI[3], 1210, 500)]), MW.price_frame(bars()))
        self.assertAlmostEqual(t["mrgw_long_chg_1w"].iloc[1], 0.1)
        self.assertAlmostEqual(t["mrgw_long_chg_1w"].iloc[2], 0.1)

    def test_duplicate_weeks_stop(self):
        with self.assertRaises(ValueError):
            MW.weekly_table(margin([(FRI[0], 1, 1), (FRI[0], 2, 2)]), MW.price_frame(bars()))


class Attach(unittest.TestCase):
    def setUp(self):
        self.b = bars()
        self.pf = MW.price_frame(self.b)
        self.t = MW.weekly_table(margin([(FRI[4], 1000, 500), (FRI[5], 2000, 500)]), self.pf)

    def test_a_week_is_used_from_the_second_business_day_of_the_next_week(self):
        mon, tue = FRI[5] + pd.Timedelta(days=3), FRI[5] + pd.Timedelta(days=4)
        s = pd.DataFrame({"Code": [A, A, A], "Date": [FRI[5], mon, tue], "market_cap": [10.0] * 3})
        out = MW.attach(s, self.t, self.pf, list(DAYS))
        self.assertAlmostEqual(out["mrgw_long_chg_1w"].iloc[2], 1.0)       # 火曜から新しい週
        self.assertTrue(np.isnan(out["mrgw_long_chg_1w"].iloc[1]))         # 月曜は前の週（その週の 1週前比は無い）
        self.assertTrue(np.isnan(out["mrgw_long_chg_1w"].iloc[0]))         # 基準日その日には使わない
        self.assertAlmostEqual(out["mrgw_long_mcap"].iloc[1], 1000 * 100.0 / 10e8)   # 月曜は前の週の買い残

    def test_values_older_than_21_days_are_not_used(self):
        avail = FRI[5] + pd.Timedelta(days=4)
        s = pd.DataFrame({"Code": [A, A], "Date": [avail + pd.Timedelta(days=21), avail + pd.Timedelta(days=22)],
                          "market_cap": [10.0, 10.0]})
        out = MW.attach(s, self.t, self.pf, list(DAYS))
        self.assertAlmostEqual(out["mrgw_long_chg_1w"].iloc[0], 1.0)
        self.assertTrue(out[list(MW.COLUMNS)].iloc[1].isna().all())

    def test_long_mcap_is_the_yen_value_over_market_cap(self):
        tue = FRI[5] + pd.Timedelta(days=4)
        s = pd.DataFrame({"Code": [A, A], "Date": [tue, tue], "market_cap": [10.0, np.nan], "x": [1, 2]})
        out = MW.attach(s, self.t, self.pf, list(DAYS))
        self.assertAlmostEqual(out["mrgw_long_mcap"].iloc[0], 2000 * 100.0 / 10e8)
        self.assertTrue(np.isnan(out["mrgw_long_mcap"].iloc[1]))           # 時価総額が無ければ欠測
        self.assertEqual(list(out["x"]), [1, 2])                           # ほかの列・並びは変えない


class BuildFlag(unittest.TestCase):
    def test_production_adds_no_extra_columns(self):
        """第2版（2026-12-19 の週次から本番）は features.py の列なので、実験の列（extra）には入れない。第1版だけ実験の列。"""
        import build_dataset as BD
        for v in (False, 0, 2):
            with mock.patch.object(BD, "MARGIN_WEEKLY", v), mock.patch.object(BD, "MARGIN_PL", ""):
                self.assertEqual(BD.extra_output_columns(), [], v)
        for v in (True, 1):
            with mock.patch.object(BD, "MARGIN_WEEKLY", v), mock.patch.object(BD, "MARGIN_PL", ""):
                self.assertEqual(BD.extra_output_columns(), list(MW.COLUMNS), v)

    def test_default_is_version_2_without_the_sweep_variable(self):
        """運用者（2026-12-18）「今晩の更新から428特徴量で」。2026-12-19 の週次から本番は第2版の8列を作る。"""
        import build_dataset as BD
        if os.environ.get("SWEEP_MARGIN_WEEKLY"):
            self.skipTest("SWEEP_MARGIN_WEEKLY が入っている")
        self.assertEqual(BD.MARGIN_WEEKLY, 2)

    def test_version_2_columns_are_the_production_columns(self):
        import features as F
        self.assertEqual(F.GROUPS["margin_weekly"], list(MW.COLUMNS_V2))
        cols = F.columns(F.DEFAULT_PRESET)
        self.assertEqual(len(cols), 428)
        self.assertEqual(cols[-8:], list(MW.COLUMNS_V2))                  # 420列の後ろに8列（実験158 の列有りと同じ並び）
        self.assertEqual(cols[:-8], F.columns(F.EDINET_PRESET))
        self.assertEqual(len(F.columns(F.EDINET_PRESET)), 420)
        self.assertFalse(set(MW.COLUMNS) - set(MW.COLUMNS_V2) & set(cols))  # 第1版だけの5列は本番に無い

    def test_build_drops_the_8_columns_only_when_not_version_2(self):
        """SWEEP_MARGIN_WEEKLY=0・1 は終わった実験の表を作り直すときだけ。そのときは本番の8列を特徴量の一覧から外す。"""
        import inspect
        import build_dataset as BD
        src = inspect.getsource(BD.build)
        self.assertIn("if MARGIN_WEEKLY != 2:", src)
        self.assertIn('features.GROUPS["margin_weekly"]', src)
        self.assertIn("if MARGIN_WEEKLY:", src)                           # 2 なら attach_margin_weekly を通る

    def test_version_flag_parsing(self):
        import build_dataset as BD
        for raw, want in (("1", 1), ("true", 1), ("on", 1), ("yes", 1), ("2", 2), (" 2 ", 2), ("0", 0), ("off", 0)):
            self.assertEqual(BD._margin_weekly(raw), want, raw)
        for raw in ("3", "v2", "x"):
            with self.assertRaises(SystemExit):                            # 黙って別の列で学習しない
                BD._margin_weekly(raw)
        with mock.patch.object(BD, "MARGIN_WEEKLY", 2), mock.patch.object(BD, "MARGIN_PL", ""):
            self.assertEqual(BD.extra_output_columns(), [])                 # 第2版は本番の列（features.py）なので実験の列にしない
        with mock.patch.object(BD, "MARGIN_WEEKLY", 0), mock.patch.object(BD, "MARGIN_PL", ""):
            self.assertEqual(BD.extra_output_columns(), [])


class Version2(unittest.TestCase):
    """
    第2版（実験158。運用者の選択 2026-12-18「前週比と4週前比」「対称な増減率」「売りの割合の差」「残して変化率も使う」）。
    0 の株数でも無限大・欠測にしない（0→正は +2、正→0 は −2、0→0 は 0。売りの割合は売り残 0 でも作れる）。
    """

    def test_columns_keep_the_three_levels_and_replace_the_five_changes(self):
        self.assertEqual(MW.columns(1), MW.COLUMNS)
        self.assertEqual(MW.columns(2)[:3], MW.COLUMNS[:3])
        self.assertEqual(MW.columns(2)[3:], ("mrgw_long_sym_1w", "mrgw_long_sym_4w", "mrgw_short_sym_1w", "mrgw_short_sym_4w",
                                             "mrgw_sshare_chg_1w"))
        self.assertFalse(set(MW.columns(2)[3:]) & set(MW.COLUMNS))      # 第1版と同じ名前で中身を変えない
        with self.assertRaises(ValueError):
            MW.columns(3)

    def test_symmetric_change_handles_zero(self):
        near = np.array([True] * 7 + [False])
        cur = np.array([5.0, 0.0, 0.0, 110.0, 90.0, np.nan, -1.0, 5.0])
        prev = np.array([0.0, 5.0, 0.0, 100.0, 100.0, 1.0, 1.0, 1.0])
        got = MW.sym_change(cur, prev, near)
        self.assertEqual(got[0], 2.0)                                     # 0 → 正
        self.assertEqual(got[1], -2.0)                                    # 正 → 0
        self.assertEqual(got[2], 0.0)                                     # 0 → 0 は変化なし
        self.assertAlmostEqual(got[3], 10 / 105)
        self.assertAlmostEqual(got[4], -10 / 95)
        self.assertTrue(np.isnan(got[5:]).all())                          # 欠測・負の株数・前の週が無い
        self.assertFalse(np.isinf(got).any())
        r = 110 / 100 - 1                                                 # 単純な増減率 r があるときは 2r/(r+2)
        self.assertAlmostEqual(got[3], 2 * r / (r + 2))

    def test_short_share_difference_works_with_zero_short(self):
        near = np.array([True, True, True, False])
        got = MW.share_diff(np.array([100.0, 100.0, 0.0, 1.0]), np.array([100.0, 0.0, 0.0, 1.0]),
                            np.array([100.0, 100.0, 10.0, 1.0]), np.array([0.0, 100.0, 0.0, 1.0]), near)
        self.assertAlmostEqual(got[0], 0.5)                               # 売り残 0 → 100（倍率では作れない組）
        self.assertAlmostEqual(got[1], -0.5)
        self.assertTrue(np.isnan(got[2]))                                 # 今週は買い残も売り残も 0
        self.assertTrue(np.isnan(got[3]))                                 # 前の週が近くに無い

    def test_weekly_table_version_2(self):
        m = margin([(FRI[0], 1000, 0), (FRI[1], 1000, 0), (FRI[2], 1200, 300), (FRI[3], 1200, 0), (FRI[5], 1500, 600)])
        t = MW.weekly_table(m, MW.price_frame(bars()), 2)
        self.assertEqual(list(t.columns), ["Date", "Code", "L", "S"] + [c for c in MW.COLUMNS_V2 if c != "mrgw_long_mcap"])
        self.assertTrue(np.isnan(t["mrgw_short_sym_1w"].iloc[0]))         # 前の週が無い
        self.assertEqual(t["mrgw_short_sym_1w"].iloc[1], 0.0)             # 0 → 0
        self.assertEqual(t["mrgw_short_sym_1w"].iloc[2], 2.0)             # 0 → 300
        self.assertEqual(t["mrgw_short_sym_1w"].iloc[3], -2.0)            # 300 → 0
        self.assertTrue(np.isnan(t["mrgw_short_sym_1w"].iloc[4]))         # 1週抜けて 14日
        self.assertAlmostEqual(t["mrgw_long_sym_1w"].iloc[2], 200 / 1100)
        self.assertEqual(t["mrgw_sshare_chg_1w"].iloc[1], 0.0)            # 売り残 0 が続く週は割合も 0 のまま
        self.assertAlmostEqual(t["mrgw_sshare_chg_1w"].iloc[2], 300 / 1500)
        self.assertAlmostEqual(t["mrgw_sshare_chg_1w"].iloc[3], -300 / 1500)
        self.assertFalse(np.isinf(t[[c for c in MW.COLUMNS_V2 if c != "mrgw_long_mcap"]].to_numpy(float)).any())
        t1 = MW.weekly_table(m, MW.price_frame(bars()), 1)
        for c in ("L", "S", "mrgw_long_days", "mrgw_short_days"):         # 生の値は第1版と同じ
            self.assertTrue(t1[c].equals(t[c]), c)

    def test_version_2_is_the_same_across_a_split(self):
        split = FRI[2] - pd.Timedelta(days=2)
        m = margin([(FRI[0], 1000, 500), (FRI[1], 1000, 500), (FRI[2], 2000, 1000), (FRI[3], 2000, 1000), (FRI[4], 2000, 1000)])
        t = MW.weekly_table(m, MW.price_frame(bars(split_on=split)), 2)
        self.assertAlmostEqual(t["mrgw_long_sym_1w"].iloc[2], 0.0)
        self.assertAlmostEqual(t["mrgw_short_sym_1w"].iloc[2], 0.0)
        self.assertAlmostEqual(t["mrgw_sshare_chg_1w"].iloc[2], 0.0)
        self.assertAlmostEqual(t["mrgw_long_sym_4w"].iloc[4], 0.0)

    def test_attach_version_2_and_mismatch_stops(self):
        pf = MW.price_frame(bars())
        t2 = MW.weekly_table(margin([(FRI[4], 1000, 0), (FRI[5], 2000, 500)]), pf, 2)
        tue = FRI[5] + pd.Timedelta(days=4)
        s = pd.DataFrame({"Code": [A], "Date": [tue], "market_cap": [10.0]})
        out = MW.attach(s, t2, pf, list(DAYS), version=2)
        self.assertEqual(out["mrgw_short_sym_1w"].iloc[0], 2.0)
        self.assertAlmostEqual(out["mrgw_long_sym_1w"].iloc[0], 1000 / 1500)
        self.assertAlmostEqual(out["mrgw_sshare_chg_1w"].iloc[0], 500 / 2500)
        self.assertAlmostEqual(out["mrgw_long_mcap"].iloc[0], 2000 * 100.0 / 10e8)
        self.assertFalse(any(c in out.columns for c in MW.COLUMNS if c not in MW.COLUMNS_V2))
        with self.assertRaises(ValueError):                               # 第1版の表を第2版として付けない
            MW.attach(s, MW.weekly_table(margin([(FRI[5], 2000, 500)]), pf, 1), pf, list(DAYS), version=2)


if __name__ == "__main__":
    unittest.main()
