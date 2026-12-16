"""
research/jq_archive_convert.py（保管の一括ファイルを data-raw の形に直して古い年を足す。実験146）のテスト。

値はすべて作り物（実在の銘柄・値ではない）。一括の tar は jq_archive と同じ形（先頭に MANIFEST.json、中身は .csv.gz）で作る。
"""
import gzip
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research"))
import jq_archive_convert as C  # noqa: E402


def make_tar(path, members, tamper_sha=False, rows_delta=0):
    """members: [(中の名前, CSV の文字列)]。MANIFEST.json（SHA-256・行数）を先頭に置いた無圧縮の tar を作る。"""
    blobs = []
    recs = []
    for name, text in members:
        gz = gzip.compress(text.encode("utf-8"), mtime=0)
        rows = max(len([ln for ln in text.splitlines() if ln.strip()]) - 1, 0)
        sha = hashlib.sha256(gz).hexdigest()
        recs.append({"arcname": name, "sha256": ("0" * 64 if tamper_sha else sha), "rows": rows + rows_delta,
                     "bytes": len(gz)})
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


def csv_text(header, rows):
    out = io.StringIO()
    out.write(",".join(header) + "\n")
    for r in rows:
        out.write(",".join(r) + "\n")
    return out.getvalue()


#: 2016-09-26（月）〜 10-07（金）。10-05（水）だけ休場にする（作り物）
DAYS = ["2016-09-26", "2016-09-27", "2016-09-28", "2016-09-29", "2016-09-30",
        "2016-10-03", "2016-10-04", "2016-10-06", "2016-10-07"]
ALL_DAYS = pd.date_range("2016-09-24", "2016-10-09").strftime("%Y-%m-%d").tolist()


def write_calendar(tars, raw):
    rows = [[d, "1" if d in DAYS else "0"] for d in ALL_DAYS]
    make_tar(os.path.join(tars, "markets_calendar__whole__20260327.tar"),
             [("markets/calendar/live/markets_calendar.csv.gz", csv_text(["Date", "HolDiv"], rows))])
    raw_rows = [r for r in rows if r[0] >= "2016-10-01"]
    pd.DataFrame(raw_rows, columns=["Date", "HolDiv"]).astype(object).to_parquet(
        os.path.join(raw, "calendar.parquet"), index=False)


def trade_days():
    import datetime as dt
    return [dt.date.fromisoformat(d) for d in DAYS]


BAR_HEADER = ["Date", "Code", "O", "H", "L", "C", "UL", "LL", "Vo", "Va", "AdjFactor", "MktCap"]


def bar_row(d, code, c, vo, factor):
    return [d, code, str(c), str(c), str(c), str(c), "0", "0", str(vo), str(vo * c), str(factor), ""]


def raw_bars(rows):
    """data-raw の株価（BAR_COLS・同じ型）。rows: (日付, コード, 終値, 出来高, 係数, 調整後の終値, 調整後の出来高)。"""
    recs = []
    for d, code, c, vo, f, adjc, adjvo in rows:
        recs.append({"Date": pd.Timestamp(d), "Code": code, "O": float(c), "H": float(c), "L": float(c), "C": float(c),
                     "Vo": float(vo), "Va": float(vo * c), "AdjO": float(adjc), "AdjH": float(adjc),
                     "AdjL": float(adjc), "AdjC": float(adjc), "AdjVo": float(adjvo), "AdjFactor": float(f)})
    df = pd.DataFrame(recs)
    df["Code"] = df["Code"].astype(object)
    return df


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        root = self._td.name
        self.tars = os.path.join(root, "tars")
        self.raw = os.path.join(root, "raw")
        self.out = os.path.join(root, "out")
        os.makedirs(self.tars)
        os.makedirs(self.raw)
        write_calendar(self.tars, self.raw)

    def tearDown(self):
        self._td.cleanup()


class TarReading(Base):
    def test_tar_paths_match_the_name_exactly(self):
        for name in ("indices_bars_daily__historical__200805-202611.tar",
                     "indices_bars_daily_topix__historical__200805-202611.tar",
                     "indices_bars_daily__live__20261201-20261211__r2.tar",
                     "indices_bars_daily__notes.tar"):
            make_tar(os.path.join(self.tars, name), [])
        got = [os.path.basename(p) for p in C.tar_paths(self.tars, "indices_bars_daily")]
        self.assertEqual(got, ["indices_bars_daily__historical__200805-202611.tar",
                               "indices_bars_daily__live__20261201-20261211__r2.tar"])

    def test_sha_mismatch_stops(self):
        p = os.path.join(self.tars, "x__historical__201609-201609.tar")
        make_tar(p, [("a.csv.gz", "Date,C\n2016-09-30,1\n")], tamper_sha=True)
        with self.assertRaises(C.ConvertError):
            list(C.iter_csv([p]))

    def test_row_count_mismatch_stops(self):
        p = os.path.join(self.tars, "x__historical__201609-201609.tar")
        make_tar(p, [("a.csv.gz", "Date,C\n2016-09-30,1\n")], rows_delta=1)
        with self.assertRaises(C.ConvertError):
            list(C.iter_csv([p]))

    def test_values_stay_text(self):
        p = os.path.join(self.tars, "x__historical__201609-201609.tar")
        make_tar(p, [("a.csv.gz", "Code,S33\n00010,0050\n")])
        (_, df), = list(C.iter_csv([p]))
        self.assertEqual(df.loc[0, "Code"], "00010")
        self.assertEqual(df.loc[0, "S33"], "0050")


class Bars(Base):
    """調整後の値: その日より後の係数の積。data-raw の最初の日からは data-raw の係数につなぐ。"""

    def write_bulk(self, extra_split_in_bulk=True):
        rows = [bar_row("2016-09-28", "11110", 100, 10, 1.0),
                bar_row("2016-09-29", "11110", 51, 20, 0.5),     # 1:2 の分割（作り物）
                bar_row("2016-09-30", "11110", 52, 20, 1.0),
                bar_row("2016-10-01", "11110", 52, 20, 1.0),     # 休場の日の行（入れない）
                bar_row("2016-10-03", "11110", 53, 20, 1.0),
                bar_row("2016-10-04", "11110", 27, 40, 0.5 if extra_split_in_bulk else 1.0)]
        make_tar(os.path.join(self.tars, "equities_bars_daily__historical__201609-201610.tar"),
                 [("equities/bars/daily/historical/2016/equities_bars_daily_201609.csv.gz",
                   csv_text(BAR_HEADER, rows[:3])),
                  ("equities/bars/daily/historical/2016/equities_bars_daily_201610.csv.gz",
                   csv_text(BAR_HEADER, rows[3:]))])

    def test_adjusted_values_and_overlap_match(self):
        self.write_bulk()
        raw = raw_bars([("2016-10-03", "11110", 53, 20, 1.0, 26.5, 40.0),
                        ("2016-10-04", "11110", 27, 40, 0.5, 27.0, 40.0)])
        raw.to_parquet(os.path.join(self.raw, "bars_2016.parquet"), index=False)
        os.makedirs(self.out)
        rec = C.convert_kind("bars", self.tars, self.raw, trade_days(), self.out)
        self.assertEqual(rec["read"]["営業日以外の日付（入れない）"], 1)
        cmp = rec["compare"]
        self.assertEqual((cmp["both"], cmp["bulk_only"], cmp["raw_only"]), (2, 0, 0))
        for col, v in cmp["cols"].items():
            self.assertEqual(v["diff"] + v["one_na"], 0, col)
        out = pd.read_parquet(os.path.join(self.out, "bars_2016.parquet"))
        self.assertEqual(out["Date"].dt.strftime("%m-%d").tolist(), ["09-28", "09-29", "09-30", "10-03", "10-04"])
        got = dict(zip(out["Date"].dt.strftime("%m-%d"), out["AdjC"]))
        self.assertAlmostEqual(got["09-28"], 100 * 0.5 * 0.5)
        self.assertAlmostEqual(got["09-29"], 51 * 0.5)
        self.assertAlmostEqual(got["09-30"], 52 * 0.5)
        vo = dict(zip(out["Date"].dt.strftime("%m-%d"), out["AdjVo"]))
        self.assertAlmostEqual(vo["09-28"], 10 / 0.25)
        # data-raw の行はそのまま
        pd.testing.assert_frame_equal(out[out["Date"] >= "2016-10-03"].reset_index(drop=True), raw)
        self.assertEqual({c: str(t) for c, t in out.dtypes.items()}, {c: str(t) for c, t in raw.dtypes.items()})
        b = rec["boundary"]["boundary"]
        self.assertEqual((b["last_old"], b["first_raw"], b["codes"], b["jump"]), ("2016-09-30", "2016-10-03", 1, 0))

    def test_newer_factors_come_from_raw(self):
        # 一括には 10-04 の分割が無く、data-raw にはある（data-raw の取り込みが一括より新しい、を作り物で再現）
        self.write_bulk(extra_split_in_bulk=False)
        raw = raw_bars([("2016-10-03", "11110", 53, 20, 1.0, 26.5, 40.0),
                        ("2016-10-04", "11110", 27, 40, 0.5, 27.0, 40.0)])
        raw.to_parquet(os.path.join(self.raw, "bars_2016.parquet"), index=False)
        os.makedirs(self.out)
        rec = C.convert_kind("bars", self.tars, self.raw, trade_days(), self.out)
        out = pd.read_parquet(os.path.join(self.out, "bars_2016.parquet"))
        got = dict(zip(out["Date"].dt.strftime("%m-%d"), out["AdjC"]))
        self.assertAlmostEqual(got["09-30"], 52 * 0.5)        # data-raw の係数につないだ
        self.assertEqual(rec["boundary"]["vs_bulk_factors"]["AdjC"]["diff"], 3)
        # 重なる期間では一括の係数と data-raw の係数が違うので、AdjFactor と 10-03 の調整後の値が食い違う（数える）
        self.assertGreater(rec["compare"]["cols"]["AdjFactor"]["diff"], 0)


class Fins(Base):
    def test_numify_like_the_ingest_and_trading_days_only(self):
        header = ["DiscDate", "DiscTime", "Code", "DiscNo", "DocType", "CurFYEn", "Sales", "MatChgSub"]
        rows = [["2016-09-30", "15:00:00", "11110", "20160930400001", "FYFinancialStatements_Consolidated_JP",
                 "2017-03-31", "1000", ""],
                ["2016-10-01", "15:00:00", "22220", "20161001400002", "X", "2017-03-31", "5", ""],  # 土曜（入れない）
                ["2016-10-03", "15:00:00", "33330", "20161003400003", "X", "2017-03-31", "7", "true"]]
        make_tar(os.path.join(self.tars, "fins_summary__historical__201609-201610.tar"),
                 [("fins/summary/historical/2016/fins_summary_2016.csv.gz", csv_text(header, rows))])
        raw = pd.DataFrame({"DiscDate": [pd.Timestamp("2016-10-03")], "DiscTime": ["15:00:00"], "Code": ["33330"],
                            "DiscNo": [20161003400003], "DocType": ["X"], "CurFYEn": [np.nan], "Sales": [7.0],
                            "MatChgSub": [np.nan]})
        raw = raw.astype({"DiscTime": object, "Code": object, "DocType": object})
        raw.to_parquet(os.path.join(self.raw, "fins_2016.parquet"), index=False)
        os.makedirs(self.out)
        rec = C.convert_kind("fins", self.tars, self.raw, trade_days(), self.out)
        self.assertEqual(rec["read"]["営業日以外の日付（入れない）"], 1)
        self.assertEqual(rec["compare"]["both"], 1)
        for col, v in rec["compare"]["cols"].items():
            self.assertEqual(v["diff"] + v["one_na"], 0, col)
        out = pd.read_parquet(os.path.join(self.out, "fins_2016.parquet"))
        old = out[out["DiscDate"] < "2016-10-01"].iloc[0]
        self.assertTrue(math.isnan(old["CurFYEn"]))            # テキスト列の名前が合わない列は数にして欠測（取り込みと同じ）
        self.assertEqual(old["Sales"], 1000.0)
        self.assertEqual(str(out["DiscNo"].dtype), "int64")
        self.assertEqual(old["DiscTime"], "15:00:00")


class Master(Base):
    def test_month_end_only_strings_kept_extra_column_dropped(self):
        header = ["Date", "Code", "CoName", "S33", "Mkt", "MktNm", "ProdCat"]
        rows = [[d, "11110", "A", "0050", "0111", "プライム", "011"] for d in ("2016-09-29", "2016-09-30", "2016-10-31")]
        make_tar(os.path.join(self.tars, "equities_master__historical__201609-201610.tar"),
                 [("equities/master/historical/2016/equities_master_2016.csv.gz", csv_text(header, rows))])
        raw = pd.DataFrame({"Date": [pd.Timestamp("2016-10-31")], "Code": ["11110"], "CoName": ["A"], "S33": ["0050"],
                            "Mkt": ["0111"], "MktNm": ["プライム"]}).astype(
            {"Code": object, "CoName": object, "S33": object, "Mkt": object, "MktNm": object})
        raw.to_parquet(os.path.join(self.raw, "master_hist_2016.parquet"), index=False)
        os.makedirs(self.out)
        # 10-31 は作り物の暦の外なので、月末は 09-30 と 10-07（作り物の暦の10月の最終営業日）
        rec = C.convert_kind("master_hist", self.tars, self.raw, trade_days(), self.out)
        self.assertEqual(rec["read"]["data-raw に無い列（落とす）:ProdCat"], 2)
        self.assertEqual(rec["compare"]["both"], 1)
        out = pd.read_parquet(os.path.join(self.out, "master_hist_2016.parquet"))
        self.assertEqual(out["Date"].dt.strftime("%m-%d").tolist(), ["09-30", "10-31"])
        self.assertEqual(out["S33"].tolist(), ["0050", "0050"])
        self.assertNotIn("ProdCat", out.columns)


class Margin(Base):
    def test_last_trading_day_of_each_week(self):
        header = ["PubDate", "Date", "Code", "IssType", "ShrtVol", "LongVol"]
        rows = [["", "2016-09-29", "11110", "2", "1", "2"],     # 木曜（週の最終営業日ではない）
                ["", "2016-09-30", "11110", "2", "3", "4"],     # 金曜
                ["", "2016-10-07", "11110", "2", "5", "6"]]
        make_tar(os.path.join(self.tars, "markets_margin-interest__historical__201609-201610.tar"),
                 [("m/2016.csv.gz", csv_text(header, rows))])
        raw = pd.DataFrame({"Date": [pd.Timestamp("2016-10-07")], "Code": ["11110"], "LongVol": [6.0],
                            "ShrtVol": [5.0]}).astype({"Code": object})
        raw.to_parquet(os.path.join(self.raw, "margin_2016.parquet"), index=False)
        os.makedirs(self.out)
        rec = C.convert_kind("margin", self.tars, self.raw, trade_days(), self.out)
        self.assertEqual(rec["compare"]["both"], 1)
        out = pd.read_parquet(os.path.join(self.out, "margin_2016.parquet"))
        self.assertEqual(out["Date"].dt.strftime("%m-%d").tolist(), ["09-30", "10-07"])
        self.assertEqual(out["LongVol"].tolist(), [4.0, 6.0])
        self.assertEqual(list(out.columns), ["Date", "Code", "LongVol", "ShrtVol"])


class IndexCodes(Base):
    def test_codes_that_appear_after_the_bulk_are_not_added(self):
        # 2026-12-14 の分から、日々の取り込みに載る指数のコードが増えた（実験154 の1回目が変換の突き合わせで止まった）。
        # 一括の最後の日（期間の名前 201609-201610 → 2016-10-31）より後に data-raw に出てきたコードは足さない
        header = ["Date", "Code", "O", "H", "L", "C"]
        rows = [[d, c, "1", "1", "1", "100"] for c in ("0040", "0500") for d in ("2016-09-30", "2016-10-03", "2016-10-04")]
        make_tar(os.path.join(self.tars, "indices_bars_daily__historical__201609-201610.tar"),
                 [("i/2016.csv.gz", csv_text(header, rows))])
        raw = pd.DataFrame({"Date": pd.to_datetime(["2016-10-03", "2016-10-04", "2016-11-01"]),
                            "Code": ["0040", "0040", "0500"], "O": 1.0, "H": 1.0, "L": 1.0, "C": 100.0})
        raw = raw.astype({"Code": object})
        raw.to_parquet(os.path.join(self.raw, "indices_2016.parquet"), index=False)
        self.assertEqual(C.tars_last_date(self.tars, "indices_bars_daily"), pd.Timestamp("2016-10-31"))
        os.makedirs(self.out)
        rec = C.convert_kind("indices", self.tars, self.raw, trade_days(), self.out)
        self.assertEqual(rec["compare"]["both"], 2)
        self.assertEqual(rec["compare"]["bulk_only"], 0)
        self.assertEqual(rec["compare"]["raw_only"], 0)
        out = pd.read_parquet(os.path.join(self.out, "indices_2016.parquet"))
        older = out[out["Date"] < pd.Timestamp("2016-10-03")]
        self.assertEqual(older["Code"].tolist(), ["0040"])

    def test_last_date_from_live_and_historical_names(self):
        for name in ("indices_bars_daily__historical__200805-202611.tar",
                     "indices_bars_daily__live__20261201-20261211__r2.tar"):
            open(os.path.join(self.tars, name), "wb").close()
        self.assertEqual(C.tars_last_date(self.tars, "indices_bars_daily"), pd.Timestamp("2026-12-11"))
        self.assertIsNone(C.tars_last_date(self.tars, "no_such_slug"))


class MarginAlert(Base):
    def test_sanitize_and_nested_reason(self):
        header = ["PubDate", "Code", "AppDate", "PubReason", "ShrtOutRatio", "ShrtOutChg", "TSEMrgnRegCls"]
        reason = "\"{'Restricted': '0', 'DailyPublication': '1'}\""
        rows = [["2016-09-30", "11110", "2016-10-03", reason, "*", "-", "-"],
                ["2016-09-30", "11110", "2016-10-03", reason, "*", "-", "-"],   # まったく同じ行（1行にする）
                ["2016-10-03", "22220", "2016-10-04", reason, "12.30", "5", "1"]]
        make_tar(os.path.join(self.tars, "markets_margin-alert__historical__201609-201610.tar"),
                 [("a/2016.csv.gz", csv_text(header, rows))])
        raw = pd.DataFrame({"PubDate": [pd.Timestamp("2016-10-03")], "Code": ["22220"], "AppDate": ["2016-10-04"],
                            "PubReason": [{"DailyPublication": "1", "Restricted": "0"}], "ShrtOutRatio": ["12.3"],
                            "ShrtOutChg": [5.0], "TSEMrgnRegCls": [1.0]})
        raw = raw.astype({"Code": "string", "AppDate": "string", "ShrtOutRatio": "string"})
        raw.to_parquet(os.path.join(self.raw, "marginalert_2016.parquet"), index=False)
        os.makedirs(self.out)
        rec = C.convert_kind("marginalert", self.tars, self.raw, trade_days(), self.out)
        self.assertEqual(rec["read"]["まったく同じ行（1行にした）"], 1)
        # 行まるごとで突き合わせる（"12.30" と "12.3" は数として同じなので同じ行）
        self.assertEqual((rec["compare"]["both"], rec["compare"]["bulk_only"], rec["compare"]["raw_only"]), (1, 0, 0))
        self.assertEqual((rec["compare"]["uniq_bulk_only"], rec["compare"]["uniq_raw_only"]), (0, 0))
        out = pd.read_parquet(os.path.join(self.out, "marginalert_2016.parquet"))
        old = out[out["PubDate"] < "2016-10-01"].iloc[0]
        self.assertEqual(dict(old["PubReason"]), {"Restricted": "0", "DailyPublication": "1"})
        self.assertEqual(old["ShrtOutRatio"], "*")
        self.assertTrue(math.isnan(old["ShrtOutChg"]))
        self.assertEqual(str(out["Code"].dtype), "string")


class Calendar(Base):
    def test_older_days_are_prepended(self):
        os.makedirs(self.out)
        rec, days = C.convert_calendar(self.tars, self.raw, self.out)
        self.assertEqual(rec["overlap_same"], rec["overlap_days"])
        out = pd.read_parquet(os.path.join(self.out, "calendar.parquet"))
        self.assertEqual(out["Date"].tolist(), ALL_DAYS)
        self.assertEqual(str(out["Date"].dtype), "object")
        self.assertEqual([d.isoformat() for d in days], DAYS)


class Compare(unittest.TestCase):
    def test_numeric(self):
        a = pd.Series([1.0, 2.0, np.nan, np.nan, 5.0])
        b = pd.Series([1.0, 2.5, np.nan, 4.0, 5.0 * (1 + 1e-12)])
        r = C.compare_col(a, b)
        self.assertEqual((r["same"], r["diff"], r["both_na"], r["one_na"]), (2, 1, 1, 1))
        self.assertAlmostEqual(r["max_rel"], 0.2)

    def test_rows_counts_duplicates_separately(self):
        b = pd.DataFrame({"a": ["x", "y"], "n": [1.0, 2.0]})
        r = pd.DataFrame({"a": ["x", "y", "y"], "n": [1.0, 2.0, 2.0]})    # data-raw に同じ行が二重
        res = C.compare_rows(b, r, ["a", "n"])
        self.assertEqual((res["both"], res["raw_only"], res["uniq_raw_only"], res["uniq_bulk_only"]), (2, 1, 0, 0))

    def test_text(self):
        a = pd.Series(["12.30", "x", "", None, "y"], dtype=object)
        b = pd.Series(["12.3", "x", None, None, "z"], dtype=object)
        r = C.compare_col(a, b)
        self.assertEqual((r["same"], r["fmt"], r["diff"], r["both_na"], r["one_na"], r["empty_vs_na"]),
                         (1, 1, 1, 1, 1, 1))


class Main(Base):
    def test_out_must_be_empty(self):
        os.makedirs(self.out)
        open(os.path.join(self.out, "x"), "w").close()
        with self.assertRaises(C.ConvertError):
            C.copy_raw(self.raw, self.out)

    def test_needs_out_or_check_only(self):
        with self.assertRaises(SystemExit):
            C.main(["--tars", self.tars, "--raw", self.raw])

    def test_list_sources_for_the_workflow(self):
        names = C.source_names()
        self.assertIn("equities_bars_daily", names)
        self.assertIn("indices_bars_daily_topix", names)
        self.assertIn("markets_calendar", names)
        # 変換はしないが実験154 が読む売買内訳も一緒に取り出す
        self.assertIn("markets_breakdown", names)
        self.assertEqual(len(names), len(C.SOURCES) + 1 + len(C.EXTRA_SOURCES))
        self.assertEqual(C.main(["--list-sources"]), 0)

    def test_check_only_writes_nothing(self):
        header = ["Date", "O", "H", "L", "C"]
        make_tar(os.path.join(self.tars, "indices_bars_daily_topix__historical__201609-201610.tar"),
                 [("t/2016.csv.gz", csv_text(header, [["2016-09-30", "1", "1", "1", "100.5"],
                                                      ["2016-10-03", "1", "1", "1", "101.5"]]))])
        pd.DataFrame({"Date": [pd.Timestamp("2016-10-03")], "topix": [101.5]}).to_parquet(
            os.path.join(self.raw, "topix_2016.parquet"), index=False)
        before = sorted(os.listdir(self.raw))
        self.assertEqual(C.main(["--tars", self.tars, "--raw", self.raw, "--check-only", "--kinds", "topix"]), 0)
        self.assertEqual(sorted(os.listdir(self.raw)), before)
        self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
