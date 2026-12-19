#!/usr/bin/env python3
"""
学習と予測の食い違いの検出（research/check_train_serve.py）と、予測時の特徴量の
控え（predict_daily.save_live_features）の単体テスト。

固定すること
  - 控えは日付ごとに最初の予測で凍結する（予測の記録と同じ）
  - 後から作り直した値が違えば、その列を割合つきで報告する
  - 今日の行は比べない（同じ入力から作ったばかりなので必ず一致する）
  - 許容を超えた列があれば exit 1
  - モデルの列が変わっても（例: 2026-09-27 の週次の再学習で151列 -> 206列）、前の行に無い列を
    「予測時は欠測」の食い違いに数えない（行ごとに控えた列の組 _features で比べる）

  python3 tests/test_train_serve.py
"""
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import check_train_serve as CTS  # noqa: E402
import predict_daily as PD  # noqa: E402

T = pd.Timestamp


def cand(date, codes, credit):
    return pd.DataFrame({"Code": [f"{c}0" for c in codes], "Date": T(date),
                         "credit_ratio": credit, "vol_20d": [2.0] * len(codes)})


class LiveFeatures(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.cols = ["credit_ratio", "vol_20d"]

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def saved(self):
        return pd.read_parquet(os.path.join(self.dir, PD.LIVE_FEATURES))

    def test_saves_only_the_latest_date(self):
        c = pd.concat([cand("2026-09-17", ["1111"], [3.0]), cand("2026-09-18", ["2222"], [5.0])])
        PD.save_live_features(c, self.cols, [T("2026-09-17"), T("2026-09-18")], self.dir)
        s = self.saved()
        self.assertEqual(list(s["Code"]), ["22220"])
        self.assertEqual(float(s["credit_ratio"].iloc[0]), 5.0)

    def test_first_prediction_is_frozen(self):
        days = [T("2026-09-18")]
        PD.save_live_features(cand("2026-09-18", ["1111"], [3.0]), self.cols, days, self.dir)
        PD.save_live_features(cand("2026-09-18", ["1111"], [9.0]), self.cols, days, self.dir)
        self.assertEqual(float(self.saved()["credit_ratio"].iloc[0]), 3.0)

    def test_appends_new_dates(self):
        PD.save_live_features(cand("2026-09-17", ["1111"], [3.0]), self.cols,
                              [T("2026-09-17")], self.dir)
        PD.save_live_features(cand("2026-09-18", ["2222"], [5.0]), self.cols,
                              [T("2026-09-18")], self.dir)
        self.assertEqual(self.saved()["Date"].nunique(), 2)

    def test_records_the_saved_columns(self):
        PD.save_live_features(cand("2026-09-18", ["1111"], [3.0]), self.cols,
                              [T("2026-09-18")], self.dir)
        self.assertEqual(list(self.saved()["_features"]), ["credit_ratio,vol_20d"])

    def test_snapshot_from_before_the_column_sets_gets_its_own_columns(self):
        """_features を残す前の控え（1列のモデル）に、2列のモデルの行を足す。"""
        legacy = cand("2026-09-17", ["1111"], [3.0])[["Code", "Date", "credit_ratio"]]
        legacy["_saved_at"] = "2026-09-17T12:00:00+00:00"
        legacy["_trained_at"] = "2026-09-13"
        legacy.to_parquet(os.path.join(self.dir, PD.LIVE_FEATURES), index=False)
        PD.save_live_features(cand("2026-09-18", ["2222"], [5.0]), self.cols,
                              [T("2026-09-18")], self.dir)
        s = self.saved().set_index("Code")["_features"]
        self.assertEqual(s["11110"], "credit_ratio")
        self.assertEqual(s["22220"], "credit_ratio,vol_20d")


class Compare(unittest.TestCase):
    def test_detects_a_value_that_changed_after_the_fact(self):
        """金曜の行の信用倍率が、翌週の公表後に作り直すと変わる（先読みの典型）。"""
        live = cand("2026-09-11", ["1111", "2222"], [2.0, 4.0])
        rebuilt = pd.concat([cand("2026-09-11", ["1111", "2222"], [9.0, 4.0]),
                             cand("2026-09-15", ["3333"], [1.0])])
        res = CTS.compare(live, rebuilt, ["credit_ratio", "vol_20d"], before=T("2026-09-15"))
        r = res.set_index("column")
        self.assertEqual(r.at["credit_ratio", "diff"], 1)
        self.assertAlmostEqual(r.at["credit_ratio", "rate"], 0.5)
        self.assertEqual(r.at["vol_20d", "diff"], 0)

    def test_redefined_column_is_compared_only_from_its_date(self):
        """
        値の定義を変えた列（features.REDEFINED）は、その日より前に控えた行では比べない。
        2026-10-02 に progress_pct の順位の母集団を変えたので、それより前の控え（旧定義）と
        作り直した値（新定義）は一致しないのが当たり前で、食い違いの検出にならない。
        """
        def frame(values):
            return pd.DataFrame({"Code": ["11110", "22220"],
                                 "Date": [T("2026-09-28"), T("2026-10-02")],
                                 "progress_pct": values, "credit_ratio": [2.0, 3.0]})
        live = frame([40.0, 60.0])
        rebuilt = frame([40.3, 60.0])              # 旧定義の行だけが（少し）違う
        r = CTS.compare(live, rebuilt, ["progress_pct", "credit_ratio"],
                        redefined={"progress_pct": "2026-10-02"}).set_index("column")
        self.assertEqual(r.at["progress_pct", "n"], 1)        # 10/2 の行だけ
        self.assertEqual(r.at["progress_pct", "diff"], 0)
        self.assertEqual(r.at["credit_ratio", "n"], 2)        # ほかの列はこれまでどおり
        # 渡さなければ比べる（既定の挙動は変えない）
        r2 = CTS.compare(live, rebuilt, ["progress_pct"]).set_index("column")
        self.assertEqual(r2.at["progress_pct", "diff"], 1)
        # 本番の表に progress_pct が入っていること（main が使う）。2026-10-02 に順位の母集団を変え、2026-12-19 から 2009年からの
        # データで作る（research/ext_data.py。母集団に 2016-10 より前の開示も入る）ので、12/18 の分の予測から比べる
        import features as F
        self.assertEqual(F.REDEFINED.get("progress_pct"), "2026-12-18")
        for c in F.EXT_DATA_REDEFINED:
            self.assertEqual(F.REDEFINED.get(c), "2026-12-18", c)
            self.assertIn(c, F.columns(F.DEFAULT_PRESET), c)              # 本番の列だけ
        # 実験160 の確かめ（--verify-base）で、控えを残す400日の中にも data-raw だけの値と違う行があった12列そのもの
        self.assertEqual(sorted(F.EXT_DATA_REDEFINED), sorted([
            "progress_pct", "days_since_divrev",
            "alert_days", "alert_slratio", "alert_shrtoutratio", "alert_longoutratio",
            "days_since_rev", "rev_up", "rev_pct",
            "base_length", "base_depth", "prev_nh_ratio"]))
        # 昔の行だけ違う列（直近の値は同じ）は今までどおり全部の控えと比べる
        for c in ("vol_20d", "vol_rel_long", "listing_years", "tx_ulcer_14"):
            self.assertNotIn(c, F.REDEFINED, c)
        # 10/16 夜の調整後終値の付け直しで、分割をならす倍率が変わった BPS・株数の前年同期比は直した日足の予測（10/19）から
        # 比べていたが、株式分割の単位の直し（build_dataset.SPLIT_UNITS。12/19 の週次から）でもう一度変わるので 12/18 から
        for c in ("bps_yoy", "bps_yoy_p1", "shares_yoy", "shares_yoy_p1"):
            self.assertEqual(F.REDEFINED.get(c), "2026-12-18")
        # 同じ日の大量保有報告書の選び方を max_ratio にした（実験145。12/14 の予測から）。件数・日数の列は変わらない
        for c in ("lvs_ratio", "lvs_ratio_chg"):
            self.assertEqual(F.REDEFINED.get(c), "2026-12-14")
        for c in ("lvs_days", "lvs_n_20", "lvs_n_60", "lvs_n_250"):
            self.assertNotIn(c, F.REDEFINED)

    def test_split_units_columns_are_compared_from_the_switch(self):
        """
        株式分割の単位の直し（build_dataset.SPLIT_UNITS。運用者の選択 2026-12-14「12/19 の週次から入れる（推奨）」）で値が
        変わる64列（実験153 で変わった列。docs/MODEL_ADOPTION_RULES.md §127）は、直した作りで予測する最初の日
        （12/18 の分。土曜 12/19 の 12:00 に予測する）からの行だけ比べる。分割をまたがない列は入れない。
        """
        import features as F
        import build_dataset as B
        cols = set(F.columns(F.DEFAULT_PRESET))
        t = F.SPLIT_UNITS_REDEFINED
        self.assertEqual((len(t), len(set(t))), (64, 64))
        self.assertTrue(set(t) <= cols)
        for c in t:
            self.assertEqual(F.REDEFINED[c], "2026-12-18", c)
        # 切り替えの日（JST）の前日の分から比べる（金曜 12/18 の分は、土曜 12/19 に直した作りで予測する）
        self.assertEqual(B.SPLIT_UNITS_FROM.isoformat(), "2026-12-19")
        # 分割に関わらない列・ほかの日付の列は変えない
        for c in ("close_vs_high", "vol_20d", "credit_ratio", "tv_rf", "tv_beta", "fund_complete"):
            self.assertNotIn(c, t)
        self.assertEqual(F.REDEFINED["progress_pct"], "2026-12-18")         # 2026-10-02 -> 2009年からのデータ（EXT_DATA_REDEFINED）
        self.assertEqual(F.REDEFINED["nk225_ret_20"], "2026-10-19")
        self.assertEqual(F.REDEFINED["lvs_ratio"], "2026-12-14")

    def test_early_run_day_is_not_compared(self):
        """
        予測がその日の公表より前に走った日（EARLY_RUN_DAYS）の行は、どの列でも比べない。
        2026-10-06 は取り込みを 16:10 JST に起動し、その日の空売り比率（16:30 ごろ）が
        予測に間に合わなかった。後から作り直した学習の行には入るので、違って当然。
        """
        live = pd.concat([cand("2026-10-05", ["1111"], [2.0]),
                          cand("2026-10-06", ["2222", "3333"], [4.0, 5.0])])
        rebuilt = pd.concat([cand("2026-10-05", ["1111"], [2.0]),
                             cand("2026-10-06", ["2222", "3333"], [9.0, 9.0])])
        r = CTS.compare(live, rebuilt, ["credit_ratio", "vol_20d"],
                        skip_dates=["2026-10-06"]).set_index("column")
        self.assertEqual(r.at["credit_ratio", "n"], 1)          # 10/5 の行だけ
        self.assertEqual(r.at["credit_ratio", "diff"], 0)
        self.assertEqual(r.at["vol_20d", "n"], 1)               # どの列でも外す
        # 渡さなければ比べる（既定の挙動は変えない）
        r2 = CTS.compare(live, rebuilt, ["credit_ratio"]).set_index("column")
        self.assertEqual(r2.at["credit_ratio", "diff"], 2)
        # 本番の表（main が使う）。16:10 JST に起動していた2日
        self.assertEqual(sorted(CTS.EARLY_RUN_DAYS), ["2026-10-06", "2026-10-07"])

    def test_nan_on_both_sides_is_a_match(self):
        live = cand("2026-09-11", ["1111"], [np.nan])
        rebuilt = cand("2026-09-11", ["1111"], [np.nan])
        res = CTS.compare(live, rebuilt, ["credit_ratio"])
        self.assertEqual(int(res["diff"].iloc[0]), 0)

    def test_value_that_appears_later_is_counted(self):
        # 予測時は欠測だったが、後から値が入った（遅れて届いたデータ）
        live = cand("2026-09-11", ["1111"], [np.nan])
        rebuilt = cand("2026-09-11", ["1111"], [2.0])
        r = CTS.compare(live, rebuilt, ["credit_ratio"]).iloc[0]
        self.assertEqual(int(r["diff"]), 1)
        self.assertEqual(int(r["live_nan_rebuilt_value"]), 1)

    def test_today_is_not_compared(self):
        live = cand("2026-09-15", ["1111"], [2.0])
        rebuilt = cand("2026-09-15", ["1111"], [9.0])
        res = CTS.compare(live, rebuilt, ["credit_ratio"], before=T("2026-09-15"))
        self.assertEqual(int(res["n"].iloc[0]), 0)

    def test_column_added_by_a_new_model_is_not_compared_on_older_rows(self):
        """
        前のモデルは credit_ratio だけ、新しいモデルは vol_20d も控えた。
        前の行の vol_20d はファイルの上では欠測だが、控えていないだけなので数えない。
        """
        old = cand("2026-09-11", ["1111"], [2.0]).assign(vol_20d=np.nan,
                                                         _features="credit_ratio")
        new = cand("2026-09-14", ["2222"], [4.0]).assign(_features="credit_ratio,vol_20d")
        live = pd.concat([old, new], ignore_index=True)
        rebuilt = pd.concat([cand("2026-09-11", ["1111"], [2.0]),
                             cand("2026-09-14", ["2222"], [4.0]),
                             cand("2026-09-15", ["3333"], [1.0])])
        r = CTS.compare(live, rebuilt, ["credit_ratio", "vol_20d"],
                        before=T("2026-09-15")).set_index("column")
        self.assertEqual(int(r.at["vol_20d", "diff"]), 0)
        self.assertEqual(int(r.at["vol_20d", "n"]), 1)
        self.assertEqual(int(r.at["credit_ratio", "n"]), 2)

    def test_saved_column_that_was_missing_is_still_counted(self):
        """控えた列が予測時に欠測で、後から値が入った（遅れて届いたデータ）は数える。"""
        live = cand("2026-09-11", ["1111"], [np.nan]).assign(_features="credit_ratio,vol_20d")
        rebuilt = cand("2026-09-11", ["1111"], [2.0])
        r = CTS.compare(live, rebuilt, ["credit_ratio", "vol_20d"]).set_index("column")
        self.assertEqual(int(r.at["credit_ratio", "diff"]), 1)
        self.assertEqual(int(r.at["credit_ratio", "live_nan_rebuilt_value"]), 1)


class Main(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_main(self, live, rebuilt, **kw):
        lp, rp = os.path.join(self.dir, "live.parquet"), os.path.join(self.dir, "re.parquet")
        live.to_parquet(lp)
        rebuilt.to_parquet(rp)
        args = ["--live", lp, "--rebuilt", rp, "--min-rows", "1"]
        for k, v in kw.items():
            args += [f"--{k.replace('_', '-')}", str(v)]
        return CTS.main(args)

    def test_fails_when_a_column_exceeds_the_limit(self):
        live = cand("2026-09-11", ["1111", "2222"], [2.0, 4.0])
        rebuilt = pd.concat([cand("2026-09-11", ["1111", "2222"], [9.0, 4.0]),
                             cand("2026-09-15", ["3333"], [1.0])])
        self.assertEqual(self.run_main(live, rebuilt, max_rate=0.1), 1)

    def test_passes_when_everything_matches(self):
        live = cand("2026-09-11", ["1111"], [2.0])
        rebuilt = pd.concat([cand("2026-09-11", ["1111"], [2.0]),
                             cand("2026-09-15", ["3333"], [1.0])])
        self.assertEqual(self.run_main(live, rebuilt), 0)

    def test_switching_models_is_not_an_error(self):
        """控えた列が増えたモデルの切り替えの翌日。食い違いは無いので exit 0。"""
        old = cand("2026-09-11", ["1111"], [2.0]).assign(vol_20d=np.nan,
                                                         _features="credit_ratio")
        new = cand("2026-09-14", ["2222"], [4.0]).assign(_features="credit_ratio,vol_20d")
        rebuilt = pd.concat([cand("2026-09-11", ["1111"], [2.0]),
                             cand("2026-09-14", ["2222"], [4.0]),
                             cand("2026-09-15", ["3333"], [1.0])])
        self.assertEqual(self.run_main(pd.concat([old, new], ignore_index=True), rebuilt,
                                       max_rate=0.1), 0)

    def test_early_run_days_do_not_fail_the_check(self):
        """
        2026-10-06・07（16:10 JST 起動）の行の食い違いでは落ちない。18:40 起動に移した
        後の日の行が違えば、これまでどおり落ちる。
        """
        live = pd.concat([cand("2026-10-06", ["1111"], [2.0]),
                          cand("2026-10-07", ["2222"], [3.0]),
                          cand("2026-10-08", ["3333"], [4.0])], ignore_index=True)
        rebuilt = pd.concat([cand("2026-10-06", ["1111"], [9.0]),
                             cand("2026-10-07", ["2222"], [9.0]),
                             cand("2026-10-08", ["3333"], [4.0]),
                             cand("2026-10-09", ["4444"], [1.0])], ignore_index=True)
        self.assertEqual(self.run_main(live, rebuilt, max_rate=0.1), 0)
        rebuilt.loc[rebuilt["Date"] == T("2026-10-08"), "credit_ratio"] = 9.0
        self.assertEqual(self.run_main(live, rebuilt, max_rate=0.1), 1)

    def test_no_snapshot_yet_is_not_an_error(self):
        self.assertEqual(CTS.main(["--live", os.path.join(self.dir, "無い.parquet")]), 0)


class ReleaseUploads(unittest.TestCase):
    """
    控え（live_features.parquet）を Release に上げるのは日次予測だけ。

    ほかのワークフローも Release をまるごと落として research/_data/*.parquet を
    上げ直すので、除外を書き忘れると、予測が足した日を古い版で潰す。
    """

    def test_bulk_uploads_skip_live_features(self):
        wf = os.path.join(ROOT, ".github", "workflows")
        for name in sorted(os.listdir(wf)):
            if not name.endswith((".yml", ".yaml")) or name == "predict.yml":
                continue
            with open(os.path.join(wf, name), encoding="utf-8") as f:
                text = f.read()
            if "files=(research/_data/*.parquet" in text:
                self.assertIn(f'= "{PD.LIVE_FEATURES}" ] && continue', text,
                              f"{name} が {PD.LIVE_FEATURES} を上げ直しうる")


if __name__ == "__main__":
    unittest.main(verbosity=2)
