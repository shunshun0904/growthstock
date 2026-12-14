"""research/probe_td.py（適時開示と日経225オプションが引けるか・量を数える。保存しない）のテスト。

値はどれも作りもの（実在の銘柄・会社・開示ではない）。ログに URL・開示番号・銘柄コード・
会社名・表題が出ないことを確かめる。
"""
import contextlib
import csv
import datetime as dt
import gzip
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import probe_td as P  # noqa: E402

HEADER = ["DiscNo", "Code", "Name", "DiscDate", "DiscTime", "Title", "DiscStatus", "RevNo", "DiscItems", "Docs"]
FILE_HOST = "https://files.example.invalid/"
KEY = "test-key-0123456789"


def index_rows():
    """作りものの一覧。開示番号は 14 桁の 9 始まり、銘柄は 9999x、会社名・表題は「テスト」。"""
    rows = []
    n = 0
    for year, k in ((2022, 3), (2023, 4), (2024, 2)):
        for i in range(k):
            n += 1
            rows.append({
                "DiscNo": f"9{n:013d}", "Code": f"9999{i % 2}", "Name": "テスト社",
                "DiscDate": f"{year}-0{i + 1}-1{i}", "DiscTime": "15:00", "Title": "テストの開示",
                "DiscStatus": "1", "RevNo": str(i % 4), "DiscItems": "['11101', '11102']" if i % 2 else "11201",
                "Docs": ["g,s,x", "gs", "", "pdf;xbrl"][i % 4],
            })
    return rows


def write_index(path, rows, bom=True):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=HEADER, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    with gzip.open(path, "wb") as fh:
        fh.write(((("﻿" if bom else "") + buf.getvalue())).encode("utf-8"))


class FakeRes:
    def __init__(self, body: bytes, ctype: str = "application/json"):
        self._buf = io.BytesIO(body)
        self.headers = {"Content-Type": ctype}

    def read(self, n=-1):
        return self._buf.read() if n is None or n < 0 else self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeNet:
    """J-Quants（API_BASE）と署名付き URL（FILE_HOST）の両方を真似る。鍵が J-Quants 以外に行かないかも見る。"""

    def __init__(self, index_gz: bytes, routes: dict):
        self.index_gz = index_gz
        self.routes = routes            # path -> callable(params) -> (status, obj)
        self.calls = []
        self.key_leaks = 0

    def __call__(self, req, timeout=None):
        url = req.full_url
        hdrs = {k.lower(): v for k, v in req.header_items()}
        if url.startswith(FILE_HOST):
            if "x-api-key" in hdrs:
                self.key_leaks += 1
            name = url[len(FILE_HOST):]
            if name.startswith("index"):
                return FakeRes(self.index_gz, "application/gzip")
            if name.startswith("pdf"):
                return FakeRes(b"%PDF" + b"0" * 2044, "application/pdf")
            if name.startswith("sum"):
                return FakeRes(b"%PDF" + b"0" * 1020, "application/pdf")
            if name.startswith("xbrl"):
                return FakeRes(b"PK\x03\x04" + b"0" * 508, "application/zip")
            raise urllib.error.HTTPError(url, 404, "nf", {}, io.BytesIO(b""))
        assert url.startswith(P.API_BASE), url
        assert hdrs.get("x-api-key") == KEY
        parsed = urllib.parse.urlparse(url)
        path = parsed.path[len(urllib.parse.urlparse(P.API_BASE).path):]
        params = dict(urllib.parse.parse_qsl(parsed.query))
        self.calls.append((path, params))
        if path not in self.routes:
            raise urllib.error.HTTPError(url, 403, "x", {}, io.BytesIO(
                b'{"message": "The requested endpoint does not exist."}'))
        status, obj = self.routes[path](params)
        if status != 200:
            raise urllib.error.HTTPError(url, status, "x", {}, io.BytesIO(json.dumps(obj).encode()))
        return FakeRes(json.dumps(obj).encode())


def make_routes(rows):
    def td_bulk(_):
        return 200, {"lastUpdated": "2026-12-11T20:00:00+09:00", "url": FILE_HOST + "index.csv.gz"}

    def td_list(p):
        d = p.get("date", "")
        return 200, {"data": [{k: v for k, v in r.items()} for r in rows if r["DiscDate"] == d]}

    def td_files(p):
        no = p["discNo"]
        i = int(no[-2:])
        files = {"pdf": FILE_HOST + f"pdf/{no}.pdf"}
        if i % 2:
            files["summaryPdf"] = FILE_HOST + f"sum/{no}.pdf"
        if i % 3 == 0:
            files["xbrl"] = FILE_HOST + f"xbrl/{no}.zip"
        return 200, {"discNo": no, "files": files}

    def opt(p, only225=False):
        if p.get("date") != "2026-12-11":
            return 200, {"data": []}
        base = [{"Code": f"99{i:06d}", "ProdCat": "TESTOPT" if i < 3 else "OTHER", "Date": "2026-12-11",
                 "C": 10.0 + i, "IV": 0.5} for i in range(5)]
        if only225:
            out = [dict(r) for r in base if r["ProdCat"] == "TESTOPT"]
            out[0]["C"] = 99.0                      # 1行だけ値を変えて「違う列」を数えさせる
            return 200, {"data": out}
        return 200, {"data": base}

    def ecal(_):
        return 200, {"data": [{"Date": "2026-12-15", "Code": "99990", "CoName": "テスト社"}]}

    def am(_):
        return 200, {"data": [{"Code": "99990", "Date": "2026-12-14", "MO": 100.0, "MC": 101, "MVo": 5},
                              {"Code": "99991", "Date": "2026-12-14", "MO": None, "MC": None, "MVo": 0}]}

    def daily(p):
        if p.get("date") != "2026-12-14":
            return 200, {"data": []}
        return 200, {"data": [{"Code": "99990", "Date": "2026-12-14", "O": 1, "MO": 100, "MC": 102, "MVo": 5},
                              {"Code": "99991", "Date": "2026-12-14", "O": 2, "MO": None, "MC": None, "MVo": 0},
                              {"Code": "99992", "Date": "2026-12-14", "O": 3, "MO": 7, "MC": 7, "MVo": 1}]}

    return {
        P.TD_BULK: td_bulk, P.TD_LIST: td_list, P.TD_FILES: td_files,
        P.OPT: lambda p: opt(p), P.OPT225: lambda p: opt(p, True), P.ECAL: ecal, P.AM: am, P.DAILY: daily,
    }


class TestParse(unittest.TestCase):
    def test_split_and_letters(self):
        self.assertEqual(P.split_tokens("['11101', '11102']"), ["11101", "11102"])
        self.assertEqual(P.split_tokens("a,b;c"), ["a", "b", "c"])
        self.assertEqual(P.split_tokens(["x", " "]), ["x"])
        self.assertEqual(P.doc_letters("g,s,x"), "gsx")
        self.assertEqual(P.doc_letters("xg"), "gx")
        self.assertEqual(P.doc_letters("pdf;xbrl"), "gx")
        self.assertEqual(P.doc_letters(["summaryPdf"]), "s")
        self.assertEqual(P.doc_letters(""), "")
        self.assertEqual(P.doc_letters("zz"), "")

    def test_norm_date(self):
        self.assertEqual(P.norm_date("20241015"), "2024-10-15")
        self.assertEqual(P.norm_date("2024-10-15T00:00:00"), "2024-10-15")
        self.assertEqual(P.norm_date("2024/1/5 15:00"), "2024-01-05")
        self.assertEqual(P.norm_date(""), "")

    def test_resolve_columns_and_other_header(self):
        col = P.resolve_columns(["disc_no", "CODE", "disc_date", "docs", "Title"])
        self.assertEqual((col["no"], col["code"], col["date"], col["docs"]), ("disc_no", "CODE", "disc_date", "docs"))
        self.assertIsNone(col["items"])
        rows = [{"disc_no": "90000000000001", "CODE": "99990", "disc_date": "2024/03/01", "docs": "g"},
                {"disc_no": "90000000000002", "CODE": "99991", "disc_date": "bad", "docs": ""}]
        s, keep = P.summarize_index(rows, ["disc_no", "CODE", "disc_date", "docs"])
        self.assertEqual((s["rows"], s["codes"], s["badDate"], s["byYear"]), (2, 2, 1, {"2024": 1}))
        self.assertEqual(keep, [("90000000000001", "2024-03-01", "g")])   # 日付の読めない行は選ばない

    def test_read_index_cp932(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "i.csv.gz")
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=HEADER, lineterminator="\n")
            w.writeheader()
            w.writerows(index_rows())
            with gzip.open(p, "wb") as fh:
                fh.write(buf.getvalue().encode("cp932"))
            s, _ = P.read_index(p)
            self.assertEqual((s["rows"], s["encoding"]), (9, "cp932"))

    def test_summarize_index(self):
        rows = index_rows()
        s, keep = P.summarize_index(rows, HEADER)
        self.assertEqual(s["rows"], 9)
        self.assertEqual(s["byYear"], {"2022": 3, "2023": 4, "2024": 2})
        self.assertEqual((s["dateMin"], s["dateMax"]), ("2022-01-10", "2024-02-11"))
        self.assertEqual(s["codes"], 2)
        self.assertEqual(s["discNos"], 9)
        self.assertEqual(s["dupDiscNos"], 0)
        self.assertEqual(s["revNo"], {"0": 3, "1": 3, "2": 2, "3+": 1})
        self.assertEqual(s["docs"]["gsx"], 3)
        self.assertEqual(s["docs"]["(無し)"], 2)
        self.assertEqual(s["docLetters"], {"g": 7, "s": 6, "x": 4})
        self.assertEqual(dict(s["topItems"]), {"11201": 5, "11101": 4, "11102": 4})
        self.assertEqual(s["itemsPerRow"], {"1": 5, "2": 4})
        self.assertEqual(len(keep), 9)
        # 集計に会社名・表題・銘柄コード・開示番号が入らない
        dump = json.dumps(s, ensure_ascii=False)
        for bad in ("テスト社", "テストの開示", "99990", "99991", "9000000000000"):
            self.assertNotIn(bad, dump)

    def test_read_index_with_bom(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "i.csv.gz")
            write_index(p, index_rows(), bom=True)
            s, _ = P.read_index(p)
            self.assertEqual(s["header"][0], "DiscNo")
            self.assertEqual(s["rows"], 9)

    def test_sample_by_year(self):
        _, keep = P.summarize_index(index_rows(), HEADER)
        a = P.sample_by_year(keep, 2, seed=1)
        b = P.sample_by_year(keep, 2, seed=1)
        self.assertEqual(a, b)
        years = [r[1][:4] for r in a]
        self.assertEqual(years.count("2022"), 2)
        self.assertEqual(years.count("2023"), 2)
        self.assertEqual(years.count("2024"), 2)
        self.assertEqual(len(P.sample_by_year(keep, 10)), 9)

    def test_file_entries_forms(self):
        u = FILE_HOST + "pdf/x"
        self.assertEqual(P.file_entries({"files": {"pdf": u, "xbrl": None}}), [("pdf", u)])
        self.assertEqual(P.file_entries({"data": {"files": {"pdf": {"url": u}}}}), [("pdf", u)])
        self.assertEqual(P.file_entries({"files": [{"type": "xbrl", "url": u}, {"type": "pdf"}]}), [("xbrl", u)])
        self.assertEqual(P.file_entries({"files": {"pdf": [u, u]}}), [("pdf", u), ("pdf", u)])
        self.assertEqual(P.file_entries({"files": {"2024x.pdf": u}}), [("?", u)])
        self.assertEqual(P.file_entries({"files": {"pdf": "not-a-url"}}), [])
        self.assertEqual(P.file_entries({"data": [{"discNo": "9", "files": {"xbrl": u}}, {"files": {"pdf": u}}]}),
                         [("xbrl", u), ("pdf", u)])

    def test_shape_hides_values(self):
        s = P.shape_of({"discNo": "90000000000001", "files": {"pdf": FILE_HOST + "a", "9x": 1},
                        "data": [{"Code": "99990"}]})
        self.assertNotIn("http", s)
        self.assertNotIn("9000", s)
        self.assertNotIn("99990", s)
        self.assertIn("files:{pdf, <key>}", s)
        self.assertIn("data:[1×{Code}]", s)

    def test_safe_names(self):
        self.assertEqual(P.safe_names(["DiscNo", "Code"]), ["DiscNo", "Code"])
        masked = P.safe_names(["90000000000001", "99990", "テスト社"])   # 見出しの無い CSV の1行目のような
        self.assertEqual(masked, ["<伏せた列名 3個>"])
        s, _ = P.summarize_index([{"90000000000001": "x"}], ["90000000000001", "テスト社"])
        self.assertNotIn("9000", json.dumps(s, ensure_ascii=False))
        self.assertNotIn("テスト社", json.dumps(s, ensure_ascii=False))

    def test_magic(self):
        self.assertEqual(P.magic(b"%PDF"), "pdf")
        self.assertEqual(P.magic(b"PK\x03\x04"), "zip")
        self.assertEqual(P.magic(b"\x1f\x8b\x08\x00"), "gzip")
        self.assertEqual(P.magic(b"<?xm"), "xml")
        self.assertEqual(P.magic(b""), "empty")

    def test_stats_and_estimate(self):
        st = P.size_stats([1, 2, 3, 4, 100])
        self.assertEqual((st["n"], st["total"], st["median"], st["max"]), (5, 110, 3, 100))
        self.assertEqual(st["p90"], 100)
        self.assertEqual(P.size_stats([]), {"n": 0})
        est = P.estimate_total(1000, 10, {"pdf": [100] * 10, "xbrl": [50] * 4})
        self.assertAlmostEqual(est["pdf"]["estBytes"], 1000 * 100)
        self.assertAlmostEqual(est["xbrl"]["share"], 0.4)
        self.assertAlmostEqual(est["xbrl"]["estBytes"], 400 * 50)
        self.assertEqual(P.fmt_bytes(1536), "1.5KB")
        self.assertEqual(P.fmt_bytes(3 * (1 << 30)), "3.0GB")

    def test_compare_options(self):
        a = [{"Code": "1", "ProdCat": "T", "C": 1.0, "IV": 0.1}, {"Code": "2", "ProdCat": "T", "C": 2, "IV": 0.2},
             {"Code": "9", "ProdCat": "T", "C": 2}]
        b = [{"Code": "1", "ProdCat": "T", "C": 1, "IV": 0.1, "X": 0}, {"Code": "2", "ProdCat": "T", "C": 3, "IV": 0.2},
             {"Code": "3", "ProdCat": "U", "C": 3}]
        c = P.compare_options(a, b)
        self.assertEqual((c["rows225"], c["rowsAll"], c["found"]), (3, 3, 2))
        self.assertEqual(c["mismatch"], {"C": 1})          # 1.0 と 1 は同じ扱い。2 と 3 は違う
        self.assertEqual(c["colsOnlyAll"], ["X"])
        self.assertEqual(c["colsOnly225"], [])
        self.assertEqual(c["rowsAllSameProdCat"], 2)

    def test_weekdays_back(self):
        days = P.weekdays_back(dt.date(2026, 12, 14), 3)       # 月曜
        self.assertEqual(days, [dt.date(2026, 12, 11), dt.date(2026, 12, 10), dt.date(2026, 12, 9)])


class TestClient(unittest.TestCase):
    def test_retry_429_and_no_params_in_log(self):
        calls = {"n": 0}

        def urlopen(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "x", {}, io.BytesIO(b"{}"))
            return FakeRes(b'{"data": []}')

        c = P.Client(KEY, pause=0, sleep=lambda s: None, urlopen=urlopen)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            st, data, why = c.get(P.TD_FILES, {"discNo": "90000000000001"})
        self.assertEqual((st, data, why), (200, {"data": []}, ""))
        self.assertIn("[429] /td/files", out.getvalue())
        self.assertNotIn("90000000000001", out.getvalue())

    def test_reason_masks(self):
        c = P.Client(KEY, pause=0, sleep=lambda s: None)
        r = c.reason(json.dumps({"message": f"bad {KEY} https://x.example/a?sig=1 no 90000000000001"}))
        self.assertNotIn(KEY, r)
        self.assertNotIn("https://", r)
        self.assertNotIn("90000000000001", r)

    def test_plan_error_status(self):
        def urlopen(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 403, "x", {}, io.BytesIO(
                b'{"message": "This API is not available on your subscription"}'))

        c = P.Client(KEY, pause=0, sleep=lambda s: None, urlopen=urlopen)
        st, rows, keys, why = c.pages(P.TD_LIST, {"date": "2026-12-11"})
        self.assertEqual((st, rows), (403, []))
        self.assertIn("not available", why)


class TestMain(unittest.TestCase):
    def run_main(self, routes, rows):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "i.csv.gz")
            write_index(p, rows)
            with open(p, "rb") as fh:
                gz = fh.read()
            net = FakeNet(gz, routes)
            client = P.Client(KEY, pause=0, sleep=lambda s: None, urlopen=net)
            out = io.StringIO()
            js = os.path.join(d, "s.json")
            with contextlib.redirect_stdout(out):
                code = P.main(["--per-year", "2", "--workdir", os.path.join(d, "w"), "--summary-json", js],
                              client=client, today=dt.date(2026, 12, 14))
            with open(js, encoding="utf-8") as fh:
                summary = json.load(fh)
            left = os.listdir(os.path.join(d, "w"))
        return code, out.getvalue(), summary, net, left

    def test_end_to_end_no_leaks(self):
        rows = index_rows()
        code, log, s, net, left = self.run_main(make_routes(rows), rows)
        self.assertEqual(code, 0)
        self.assertEqual(net.key_leaks, 0)                  # 署名付き URL に鍵を送らない
        self.assertEqual(left, [])                          # 落とした一覧は消す
        for bad in ("http", "テスト社", "テストの開示", "99990", "99991", "90000000000"):
            self.assertNotIn(bad, log, bad)
            self.assertNotIn(bad, json.dumps(s, ensure_ascii=False), bad)
        self.assertEqual(s["tdBulk"]["index"]["rows"], 9)
        self.assertEqual(s["tdFiles"]["sampled"], 6)
        self.assertEqual(s["tdFiles"]["statuses"], {"200": 6})
        self.assertEqual(s["tdFiles"]["perFile"]["pdf"]["n"], 6)
        self.assertEqual(s["tdFiles"]["perFile"]["pdf"]["max"], 2048)
        self.assertIn("pdf", s["estimate"])
        self.assertAlmostEqual(s["estimate"]["pdf"]["estBytes"], 9 * 2048)
        last = s["tdList"]["days"]["2024-02-11"]
        self.assertEqual((last["status"], last["rows"], last["indexRows"]), (200, 1, 1))
        o = s["opt225"]
        self.assertEqual(o["day"], "2026-12-11")
        self.assertEqual(o["compare"]["found"], 3)
        self.assertEqual(o["compare"]["mismatch"], {"C": 1})
        self.assertEqual(o["compare"]["rowsAllSameProdCat"], 3)
        self.assertEqual(s["earningsCalendar"]["dates"]["Date"]["min"], "2026-12-15")
        a = s["am"]
        self.assertEqual((a["day"], a["compare"]["found"], a["compare"]["rowsB"]), ("2026-12-14", 2, 3))
        self.assertEqual(a["compare"]["compared"], ["MO", "MC", "MVo"])
        self.assertEqual(a["compare"]["mismatch"], {"MC": 1})       # 100.0 と 100、None どうしは同じ扱い
        self.assertIn("[td-files] pdf: 6ファイル", log)
        # /td/files には開示番号だけを渡す（銘柄では引かない）
        self.assertTrue(all(set(p) == {"discNo"} for path, p in net.calls if path == P.TD_FILES))

    def test_bulk_url_under_data(self):
        rows = index_rows()
        routes = make_routes(rows)
        routes[P.TD_BULK] = lambda p: (200, {"data": {"lastUpdated": "2026-12-11", "url": FILE_HOST + "index.csv.gz"}})
        code, log, s, net, left = self.run_main(routes, rows)
        self.assertEqual(s["tdBulk"]["index"]["rows"], 9)
        self.assertEqual(s["tdBulk"]["lastUpdated"], "2026-12-11")
        self.assertNotIn("http", log)

    def test_old_disclosures_files(self):
        rows = index_rows()
        routes = make_routes(rows)
        base = routes[P.TD_LIST]
        old_rows = [{"DiscNo": "90000000000097", "Code": "99990", "DiscDate": "2016-06-15", "Title": "テストの開示"},
                    {"DiscNo": "90000000000098", "Code": "99991", "DiscDate": "2016-06-15", "Title": "テストの開示"}]
        routes[P.TD_LIST] = lambda p: (200, {"data": old_rows}) if p.get("date") == "2016-06-15" else base(p)
        code, log, s, net, left = self.run_main(routes, rows)
        o = s["tdFilesOld"]["2016-06-15"]
        self.assertEqual((o["tried"], o["statuses"], o["files"]), (2, {"200": 2}, 3))   # 97: pdf+サマリー / 98: pdf
        self.assertEqual(o["bytes"], 2048 * 2 + 1024)
        self.assertEqual(s["tdList"]["days"]["2016-06-15"]["rows"], 2)
        for bad in ("9000000000009", "テストの開示", "99990", "http"):
            self.assertNotIn(bad, log)
            self.assertNotIn(bad, json.dumps(s, ensure_ascii=False))

    def test_one_probe_failing_does_not_stop_the_rest(self):
        rows = index_rows()
        routes = make_routes(rows)

        def broken(p):
            raise KeyError("99990")                         # 例外の文（値）を出さず、型だけを出す
        routes[P.OPT225] = broken
        code, log, s, net, left = self.run_main(routes, rows)
        self.assertEqual(code, 0)
        self.assertEqual(s["problems"], ["opt225: KeyError"])
        self.assertIn("[problem] opt225: KeyError", log)
        self.assertNotIn("99990", log)
        self.assertEqual(s["am"]["day"], "2026-12-14")      # 後ろの調べは続く

    def test_td_unavailable(self):
        rows = index_rows()
        routes = make_routes(rows)
        for k in (P.TD_BULK, P.TD_LIST, P.TD_FILES):
            routes[k] = lambda p: (403, {"message": "This API is not available on your subscription"})
        code, log, s, net, left = self.run_main(routes, rows)
        self.assertEqual(code, 0)
        self.assertEqual(s["tdBulk"]["status"], 403)
        self.assertIn("[td-bulk] 引けない（HTTP 403", log)
        self.assertEqual(s["tdFiles"]["statusNoArgs"], 403)
        self.assertEqual(s["estimate"], {})
        self.assertEqual(s["opt225"]["day"], "2026-12-11")


class TestWorkflow(unittest.TestCase):
    """保管のワークフローの probe-td モード。公開の Actions に値を残さない作りか。"""

    def setUp(self):
        with open(os.path.join(ROOT, ".github", "workflows", "archive-jquants.yml"), encoding="utf-8") as fh:
            self.text = fh.read()

    def test_mode_routes_to_probe_td(self):
        self.assertIn("options: ['bulk', 'api', 'verify', 'probe', 'probe-td']", self.text)
        self.assertIn("^(bulk|api|verify|probe|probe-td)$", self.text)
        self.assertIn("python3 -u research/probe_td.py --workdir \"$RUNNER_TEMP/probe_td\"", self.text)
        i = self.text.index('if [ "$MODE" = "probe-td" ]; then')
        self.assertIn('exit "${PIPESTATUS[0]}"', self.text[i:i + 400])

    def test_no_artifact_upload(self):
        self.assertNotIn("upload-artifact", self.text)       # 集計の JSON も上げない


if __name__ == "__main__":
    unittest.main()
