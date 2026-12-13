"""
学習データの4つの直し（実験147 の候補。docs/MODEL_ADOPTION_RULES.md §120-2・§121）のテスト。

運用者の選択（2026-12-12）「4点まとめて1回で（推奨）」。2026-12-13 の運用者の選択「①③⑤を今日入れる（推奨）」で、①③⑤は本番の既定（2026-12-14 の予測から）。② は切ったまま。
  ① 大量保有報告の件数を、元データの始まりより前と、窓がそれより前にかかる行で欠測にする（LVS_COUNT_COVERAGE）
  ② 直前20営業日の高値の更新が全部判定できる日だけを新規のブレイクにする（COOLDOWN_NEEDS_HISTORY）
  ③ 「TOPIX Small 1」が出てくる前の記録の「TOPIX Small 2」を欠測にする（SCALECAT_SMALL_SPLIT）
  ⑤ 株価が長く途切れて再開する銘柄を、再開した日から別の銘柄として数える（SPLIT_CODE_GAP_DAYS）
"""
import datetime as dt
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))

import build_dataset as B  # noqa: E402
import extra_features as EF  # noqa: E402


def D(s):
    return pd.Timestamp(s)


def bars_for(closes, code="13010", start="2020-01-01"):
    """1銘柄ぶんの日次バー（High=Close、暦日の連番を営業日とみなす）。"""
    n = len(closes)
    d0 = dt.date.fromisoformat(start)
    vols = [100000] * n
    return pd.DataFrame({
        "Date": [(d0 + dt.timedelta(days=i)).isoformat() for i in range(n)],
        "Code": [code] * n,
        "O": closes, "H": closes, "L": closes, "C": closes,
        "Vo": vols, "Va": [c * v for c, v in zip(closes, vols)],
        "AdjO": closes, "AdjH": closes, "AdjL": closes, "AdjC": closes, "AdjVo": vols,
    })


class 本番の既定(unittest.TestCase):
    def test_一三五は入れて二は切ったまま(self):
        # 実験147 §121-4。運用者の選択（2026-12-13）「①③⑤を今日入れる（推奨）」。② は cat を下げた（§121-3）
        self.assertTrue(B.LVS_COUNT_COVERAGE)
        self.assertFalse(B.COOLDOWN_NEEDS_HISTORY)
        self.assertTrue(B.SCALECAT_SMALL_SPLIT)
        self.assertEqual(B.SPLIT_CODE_GAP_DAYS, 120)
        # extra_features の既定は直接呼んだときの前の作り。学習データと予測は build_dataset が attach の間だけ写す
        self.assertFalse(EF.LVS_COUNT_FROM_COVERAGE)

    def test_前の作りに環境変数で戻せる(self):
        import unittest.mock as um
        with um.patch.dict(os.environ, {"SWEEP_LVS_COUNT_COVERAGE": "0", "SWEEP_SPLIT_CODE_GAP_DAYS": "0"}):
            keep = dict(B.SWEEP_OVERRIDES)
            try:
                self.assertFalse(B._sweep_override("LVS_COUNT_COVERAGE", True, B._flag))
                self.assertEqual(B._sweep_override("SPLIT_CODE_GAP_DAYS", 120, int), 0)
            finally:
                B.SWEEP_OVERRIDES.clear()
                B.SWEEP_OVERRIDES.update(keep)

    def test_作り終えたら_extra_features_の設定を戻す(self):
        # build() は attach の間だけ LVS_COUNT_FROM_COVERAGE を写し、終わったら戻す（同じプロセスの後の呼び出しに残さない）
        import inspect
        src = inspect.getsource(B.build)
        i = src.index("extra_features.LVS_COUNT_FROM_COVERAGE = bool(LVS_COUNT_COVERAGE)")
        j = src.index("extra = extra_features.attach(samples, data_dir)")
        k = src.index("extra_features.LVS_COUNT_FROM_COVERAGE = _keep_cov")
        self.assertTrue(i < j < k)
        self.assertIn("finally:", src[j:k])


class 新規のブレイクは直前の判定がそろってから(unittest.TestCase):
    """② 判定できない日（high52w_prior が無い）を「更新なし」と数えない。"""

    @staticmethod
    def panel(highs, prior):
        n = len(highs)
        return pd.DataFrame({"Code": ["13010"] * n, "Date": pd.date_range("2020-01-01", periods=n),
                             "high": highs, "close": highs, "high52w_prior": prior})

    def test_判定できるようになった直後は今の作りだと新規に数える(self):
        # 最初の5日は判定できない（その間も上がり続けている）。6日目からも毎日更新
        highs = [100.0 + i for i in range(40)]
        prior = [np.nan] * 5 + [h - 0.5 for h in highs[5:]]
        now = B.mark_new_highs(self.panel(highs, prior), cooldown=20, on_high=True, needs_history=False)
        self.assertTrue(bool(now["is_fresh_break"].iloc[5]))      # 直前が見えないので新規に数えていた
        fixed = B.mark_new_highs(self.panel(highs, prior), cooldown=20, on_high=True, needs_history=True)
        self.assertFalse(fixed["is_fresh_break"].any())            # 毎日更新しているので、どこも新規ではない

    def test_直前20日がそろって更新が無ければ新規(self):
        highs = [100.0] * 40 + [120.0] + [100.0] * 5
        prior = [np.nan] * 5 + [100.0] * 35 + [100.0] + [120.0] * 5
        fixed = B.mark_new_highs(self.panel(highs, prior), cooldown=20, on_high=True, needs_history=True)
        self.assertEqual(fixed.index[fixed["is_fresh_break"]].tolist(), [40])
        now = B.mark_new_highs(self.panel(highs, prior), cooldown=20, on_high=True, needs_history=False)
        self.assertEqual(now.index[now["is_fresh_break"]].tolist(), [40])

    def test_直前の窓に判定できない日が1日でもあれば新規にしない(self):
        # 判定できるようになってから19日目の更新は、窓（直前20日）に判定できない日が入る
        highs = [100.0] * 24 + [130.0] + [100.0] * 3
        prior = [np.nan] * 5 + [100.0] * 23
        fixed = B.mark_new_highs(self.panel(highs, prior), cooldown=20, on_high=True, needs_history=True)
        self.assertFalse(fixed["is_fresh_break"].any())
        # 判定できるようになってから20日たった日なら新規
        highs2 = [100.0] * 25 + [130.0] + [100.0] * 3
        prior2 = [np.nan] * 5 + [100.0] * 24
        fixed2 = B.mark_new_highs(self.panel(highs2, prior2), cooldown=20, on_high=True, needs_history=True)
        self.assertEqual(fixed2.index[fixed2["is_fresh_break"]].tolist(), [25])

    def test_銘柄ごとに数える(self):
        a = self.panel([100.0] * 30 + [120.0], [np.nan] * 5 + [100.0] * 26)
        b = a.assign(Code="13020", high=[100.0] * 31, close=[100.0] * 31)
        out = B.mark_new_highs(pd.concat([a, b], ignore_index=True), cooldown=20, on_high=True, needs_history=True)
        self.assertEqual(out.index[out["is_fresh_break"]].tolist(), [30])


class 大量保有の件数は元データの始まりから数える(unittest.TestCase):
    """① 元データ（最初の提出日）より前・窓がそれより前にかかる行は欠測。窓は (Date - w日, Date]。"""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        pd.DataFrame({
            "DocId": ["S1", "S2", "S3"],
            "Code": ["13010", "13010", "13020"],
            "SubDate": [D("2021-07-01"), D("2021-07-15"), D("2021-08-01")],
            "SubTime": ["10:00:00"] * 3,
            "TotalShsRatio": [0.06, 0.07, 0.05],
            "TotalShsRatioLast": [np.nan, 0.06, np.nan]}).to_parquet(os.path.join(self.dir, "lvshld.parquet"),
                                                                    index=False)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    @staticmethod
    def rows(dates, code="13010"):
        return pd.DataFrame({"Code": [code] * len(dates), "Date": pd.to_datetime(dates)})

    def test_今の作りは0で入る(self):
        out = EF.large_volume(self.rows(["2021-06-15"]), self.dir, from_coverage=False)
        self.assertEqual(out["lvs_n_20"].iloc[0], 0)
        self.assertEqual(out["lvs_n_250"].iloc[0], 0)

    def test_窓が始まりより前にかかる行は欠測(self):
        s = self.rows(["2021-06-15", "2021-07-19", "2021-07-20", "2021-08-29", "2021-08-30", "2022-03-07",
                       "2022-03-08"])
        out = EF.large_volume(s, self.dir, from_coverage=True)
        # 20日の窓: 2021-07-20 の窓は (06-30, 07-20] で 07-01 から → 数えきれている。07-19 は 06-30 を含む → 欠測
        self.assertEqual(out["lvs_n_20"].isna().tolist(), [True, True, False, False, False, False, False])
        self.assertEqual(out["lvs_n_20"].iloc[2], 2)            # 07-01 と 07-15
        # 60日の窓: 08-29 の窓は (06-30, 08-29] → 数えきれている
        self.assertEqual(out["lvs_n_60"].isna().tolist(), [True, True, True, False, False, False, False])
        # 250日の窓: 2022-03-07 の窓は (2021-06-30, 2022-03-07] → 数えきれている
        self.assertEqual(out["lvs_n_250"].isna().tolist(), [True, True, True, True, True, False, False])
        self.assertEqual(out["lvs_n_250"].iloc[5], 2)

    def test_件数のほかの列は変えない(self):
        s = self.rows(["2021-06-15", "2021-07-20"])
        a = EF.large_volume(s, self.dir, from_coverage=False)
        b = EF.large_volume(s, self.dir, from_coverage=True)
        for c in ("lvs_days", "lvs_ratio", "lvs_ratio_chg"):
            pd.testing.assert_series_equal(a[c], b[c])

    def test_既定はモジュールの設定に従う(self):
        s = self.rows(["2021-06-15"])
        old = EF.LVS_COUNT_FROM_COVERAGE
        try:
            EF.LVS_COUNT_FROM_COVERAGE = True
            self.assertTrue(np.isnan(EF.large_volume(s, self.dir)["lvs_n_20"].iloc[0]))
            EF.LVS_COUNT_FROM_COVERAGE = False
            self.assertEqual(EF.large_volume(s, self.dir)["lvs_n_20"].iloc[0], 0)
        finally:
            EF.LVS_COUNT_FROM_COVERAGE = old


class 規模区分のSmall1が出てくる前(unittest.TestCase):
    """③ 「TOPIX Small 1」が出てくる前の記録の「TOPIX Small 2」は欠測。ほかはそのまま。"""

    def test_Small1の始まり(self):
        mh = pd.DataFrame({"Date": pd.to_datetime(["2018-08-31", "2018-09-28", "2018-10-31"]),
                           "ScaleCat": ["TOPIX Small 2", "TOPIX Small 1", "TOPIX Small 2"]})
        self.assertEqual(B.small1_start(mh), D("2018-09-28"))
        self.assertIsNone(B.small1_start(mh.assign(ScaleCat="TOPIX Small 2")))
        self.assertIsNone(B.small1_start(mh.drop(columns=["ScaleCat"])))

    def test_始まりより前の記録のSmall2だけ欠測(self):
        cat = pd.Series(["TOPIX Small 2", "TOPIX Mid400", "TOPIX Small 2", "TOPIX Small 1", None])
        rec = pd.Series(pd.to_datetime(["2018-08-31", "2018-08-31", "2018-09-28", "2018-09-28", "2018-08-31"]))
        out = B.blank_unsplit_small(cat, rec, D("2018-09-28"))
        self.assertEqual(out.isna().tolist(), [True, False, False, False, True])
        self.assertEqual(out.iloc[1], "TOPIX Mid400")
        self.assertEqual(out.iloc[2], "TOPIX Small 2")

    def test_始まりが無ければ変えない(self):
        cat = pd.Series(["TOPIX Small 2"])
        pd.testing.assert_series_equal(B.blank_unsplit_small(cat, pd.Series([D("2010-01-29")]), None), cat)


class 長く途切れたら別の銘柄(unittest.TestCase):
    """⑤ 株価が gap_days 暦日より長く途切れて再開したら、再開した日から別の銘柄として数える。"""

    @staticmethod
    def two_segments(gap_days, code="13010"):
        old = bars_for([1000.0] * 30, code=code, start="2015-01-01")
        last = D("2015-01-01") + pd.Timedelta(days=29)
        new = bars_for([2000.0] * 10, code=code, start=(last + pd.Timedelta(days=gap_days)).date().isoformat())
        return pd.concat([old, new], ignore_index=True)

    def test_途切れた所で古い区間を別の名前にする(self):
        bars = pd.concat([self.two_segments(200), bars_for([500.0] * 20, code="13020")], ignore_index=True)
        out, tab = B.code_segments(bars, 120)
        self.assertEqual(len(out), len(bars))
        self.assertEqual(out.loc[:29, "Code"].unique().tolist(), ["13010#s0"])
        self.assertEqual(out.loc[30:39, "Code"].unique().tolist(), ["13010"])
        self.assertEqual(out.loc[40:, "Code"].unique().tolist(), ["13020"])
        t = tab.set_index("seg_code")
        self.assertEqual(t.loc["13010#s0", "Code"], "13010")
        self.assertTrue(bool(t.loc["13010#s0", "split"]))
        self.assertTrue(bool(t.loc["13010", "split"]))
        self.assertFalse(bool(t.loc["13020", "split"]))
        self.assertEqual(t.loc["13010", "seg_start"], pd.to_datetime(out.loc[30, "Date"]))
        # 日付などほかの列は変えない
        pd.testing.assert_frame_equal(out.drop(columns=["Code"]), bars.drop(columns=["Code"]))

    def test_しきい値ちょうどは分けない(self):
        out, tab = B.code_segments(self.two_segments(120), 120)
        self.assertEqual(out["Code"].unique().tolist(), ["13010"])
        self.assertFalse(tab["split"].any())
        out2, _ = B.code_segments(self.two_segments(121), 120)
        self.assertEqual(sorted(out2["Code"].unique().tolist()), ["13010", "13010#s0"])

    def test_0なら分けない(self):
        bars = self.two_segments(500)
        out, tab = B.code_segments(bars, 0)
        pd.testing.assert_frame_equal(out, bars.assign(Code=bars["Code"].astype(str)))
        self.assertEqual(tab["seg_code"].tolist(), ["13010"])

    def test_3つに分かれる(self):
        a = self.two_segments(200)
        c = bars_for([3000.0] * 5, code="13010", start="2017-01-01")
        out, tab = B.code_segments(pd.concat([a, c], ignore_index=True), 120)
        self.assertEqual(sorted(out["Code"].unique().tolist()), ["13010", "13010#s0", "13010#s1"])
        self.assertEqual(int(tab["split"].sum()), 3)

    def test_元の番号に戻して区間を残す(self):
        bars = self.two_segments(200)
        out, tab = B.code_segments(bars, 120)
        rows = out.iloc[[5, 35]][["Code", "Date"]].reset_index(drop=True)
        back = B.restore_codes(rows, tab)
        self.assertEqual(back["Code"].tolist(), ["13010", "13010"])
        self.assertEqual(back["_seg_code"].tolist(), ["13010#s0", "13010"])
        self.assertEqual(back["_seg_split"].tolist(), [True, True])
        self.assertEqual(pd.Timestamp(back["_seg_start"].iloc[1]), pd.to_datetime(out.loc[30, "Date"]))

    def test_再開した直後は昔の高値と比べない(self):
        # 古い区間は 1000 で横ばい（400日）、200日途切れて 2000 で再開。分けないと再開した日が「新規のブレイク」になる
        old = bars_for([1000.0] * 400, start="2015-01-01")
        new = bars_for([2000.0] * 30, start="2016-08-13")
        bars = pd.concat([old, new], ignore_index=True)
        cfg = B.LabelConfig(sustain_days=0)
        now = B.mark_new_highs(B.price_panel(bars, cfg), cooldown=20, on_high=True, needs_history=False)
        self.assertTrue(bool(now["is_fresh_break"].iloc[400]))
        split, _ = B.code_segments(bars, 120)
        fixed = B.mark_new_highs(B.price_panel(split, cfg), cooldown=20, on_high=True, needs_history=False)
        self.assertFalse(fixed["is_fresh_break"].any())
        # 再開した区間の78週の高値は、区間の中で368本そろうまで無い
        self.assertTrue(fixed.loc[fixed["Code"] == "13010", "high52w"].isna().all())


if __name__ == "__main__":
    unittest.main()
