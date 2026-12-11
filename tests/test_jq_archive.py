"""research/jq_archive.py（J-Quants のデータを手を加えずに下書きの Release に保管する）のテスト。

値はどれも作りもの（実在の銘柄・株価ではない）。
"""
import contextlib
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import jq_archive as A  # noqa: E402
from jquants_data_fetcher import JQuantsError  # noqa: E402


def csv_gz(rows, header=("Date", "Code", "V"), encoding="utf-8"):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow(r)
    return gzip.compress(buf.getvalue().encode(encoding), mtime=0)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def month_rows(ym, codes=("11110", "22220")):
    y, m = int(ym[:4]), int(ym[4:])
    return [(f"{y:04d}-{m:02d}-{d:02d}", c, str(d * 10)) for d in (1, 15) for c in codes]


class FakeApi:
    """MB.list_bulk・MB.download_bulk・api の日ごとの取得が使う分だけの J-Quants の代わり。"""

    def __init__(self, listing=None, blobs=None, api_rows=None, floor="2008-05-07"):
        self.listing = listing or {}
        self.blobs = blobs or {}
        self.api_rows = api_rows or {}
        self.floor = floor
        self.requests = 0
        self.pause = 0
        self._urls = {}
        self.got_keys = []

    def redact(self, text):
        return text

    def sleep(self, s):
        pass

    def get(self, path, params=None):
        self.requests += 1
        params = params or {}
        if path == "/bulk/get":
            url = f"https://signed.invalid/{len(self._urls)}"
            self._urls[url] = params["key"]
            self.got_keys.append(params["key"])
            return {"url": url}
        d = params.get("date")
        if d and self.floor and d < self.floor:
            raise JQuantsError(f"HTTP 400 {path} date={d}: {{\"message\": \"Your subscription covers the "
                               f"following dates: {self.floor} ~ . If you want more data\"}}")
        return {"data": self.api_rows.get((path, d), [])}

    def pages(self, path, params):
        if path == "/bulk/list":
            ep = params["endpoint"]
            yield {"data": list(self.listing.get(ep, []))}
            return
        yield self.get(path, params)

    def urlopen(self, req, timeout=None):
        return io.BytesIO(self.blobs[self._urls[req.full_url]])


class FakeStore:
    """下書きの Release の代わり。消す操作は持たない（本物と同じ）。"""

    def __init__(self, tag="jq-archive", draft=True, exists=True):
        self.tag, self.draft, self.exists = tag, draft, exists
        self.files = {}
        self.state = {}
        self.ids = {}
        self.uploads = []
        self.fail_next = 0
        self.truncate_next = 0
        self.created = False

    def ensure_draft(self):
        if not self.exists:
            self.exists, self.draft, self.created = True, True, True
        elif not self.draft:
            raise A.PublishedError("published")

    def release(self):
        return {"id": 1, "draft": self.draft} if self.exists else None

    def is_draft(self):
        return self.exists and self.draft

    def assets(self):
        return {n: {"id": self.ids[n], "name": n, "size": len(b), "state": self.state[n],
                    "digest": "sha256:" + sha(b)} for n, b in self.files.items()}

    def _put(self, name, data, state="uploaded"):
        self.files[name] = data
        self.state[name] = state
        self.ids[name] = len(self.ids) + 1

    def upload(self, path):
        name = os.path.basename(path)
        if name in self.files:
            return False, "asset under the same name already exists"
        with open(path, "rb") as fh:
            data = fh.read()
        self.uploads.append(name)
        if self.truncate_next:
            self.truncate_next -= 1
            self._put(name, data[: len(data) // 2], state="starter")
            return False, "HTTP 502"
        if self.fail_next:
            self.fail_next -= 1
            return False, "HTTP 502"
        self._put(name, data)
        return True, ""

    def download(self, asset, dest):
        with open(dest, "wb") as fh:
            fh.write(self.files[asset["name"]])


def tar_members(data):
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        for ti in tf:
            out[ti.name] = tf.extractfile(ti).read()
    return out


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="jqa_test_")
        self.logs = []
        self._sleep = A.time.sleep
        A.time.sleep = lambda s: None

    def tearDown(self):
        A.time.sleep = self._sleep
        shutil.rmtree(self.tmp, ignore_errors=True)

    def log(self, msg):
        self.logs.append(msg)

    def workdir(self):
        d = tempfile.mkdtemp(dir=self.tmp)
        return d

    def bulk_world(self, months=("200805", "200806", "200901"), live=("20261201", "20261202"), ep="/x/bars"):
        base = ep.strip("/").replace("/", "_")
        listing, blobs = [], {}
        for ym in months:
            key = f"{ep.strip('/')}/historical/{ym[:4]}/{base}_{ym}.csv.gz"
            blobs[key] = csv_gz(month_rows(ym))
            listing.append({"Key": key, "LastModified": "2026-12-01T00:00:00Z", "Size": len(blobs[key])})
        for d in live:
            key = f"{ep.strip('/')}/live/{base}_{d}.csv.gz"
            blobs[key] = csv_gz([(f"{d[:4]}-{d[4:6]}-{d[6:]}", "11110", "1")])
            listing.append({"Key": key, "LastModified": "2026-12-11T00:00:00Z", "Size": len(blobs[key])})
        return {ep: listing}, blobs

    def run_bulk(self, api, store, eps=("/x/bars",), dry=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return A.run_bulk(api, store, list(eps), self.workdir(), deadline=float("inf"), dry_run=dry, log=self.log)


class Names(unittest.TestCase):
    def test_slug_and_kind_and_label(self):
        self.assertEqual(A.slug("/equities/bars/daily"), "equities_bars_daily")
        self.assertEqual(A.slug("/equities/investor-types"), "equities_investor-types")
        with self.assertRaises(ValueError):
            A.slug("/../etc")
        self.assertEqual(A.entry_kind("a/b/premium/historical/2008/a_b_200805.csv.gz"), "historical")
        self.assertEqual(A.entry_kind("a/live/a_20261201.csv.gz"), "live")
        self.assertEqual(A.entry_kind("markets/calendar/x.csv.gz"), "whole")
        self.assertEqual(A.period_label("a/historical/2008/a_200805.csv.gz"), "200805")
        self.assertEqual(A.period_label("a/live/a_20261201.csv.gz"), "20261201")
        self.assertIsNone(A.period_label("markets/calendar/live/markets_calendar.csv.gz"))

    def test_unique_name_never_reuses(self):
        self.assertEqual(A.unique_name("a.tar", set()), "a.tar")
        self.assertEqual(A.unique_name("a.tar", {"a.tar"}), "a__r2.tar")
        self.assertEqual(A.unique_name("a.tar", {"a.tar", "a__r2.tar"}), "a__r3.tar")
        self.assertEqual(A.unique_name("m.json", {"m.json"}), "m__r2.json")

    def test_safe_key(self):
        self.assertTrue(A.safe_key("equities/bars/daily/premium/historical/2008/x_200805.csv.gz"))
        for bad in ("/abs/x.gz", "a/../b.gz", "a//b.gz", "a b.gz", ""):
            self.assertFalse(A.safe_key(bad), bad)


class Inspect(Base):
    def write(self, data):
        p = os.path.join(self.tmp, "f.csv.gz")
        with open(p, "wb") as fh:
            fh.write(data)
        return p

    def test_counts_rows_period_codes(self):
        rows = month_rows("200805") + [("2008-06-02", "33330", "1")]
        p = self.write(csv_gz(rows))
        got = A.inspect_csv_gz(p, (dt.date(2008, 5, 1), dt.date(2008, 5, 31)))
        self.assertTrue(got["gzipOk"])
        self.assertEqual(got["rows"], 5)
        self.assertEqual(got["header"], ["Date", "Code", "V"])
        self.assertEqual(got["dateCol"], "Date")
        self.assertEqual((got["dateMin"], got["dateMax"]), ("2008-05-01", "2008-06-02"))
        self.assertEqual(got["outOfPeriod"], 1)
        self.assertEqual(got["codes"], 3)
        self.assertEqual(got["days"], 3)
        self.assertEqual(got["badWidth"], 0)

    def test_truncated_gzip_is_not_ok(self):
        data = csv_gz(month_rows("200805") * 50)
        p = self.write(data[: len(data) - 12])
        self.assertFalse(A.inspect_csv_gz(p, None)["gzipOk"])

    def test_not_gzip(self):
        p = self.write(b"Date,Code\n2008-05-01,11110\n")
        got = A.inspect_csv_gz(p, None)
        self.assertFalse(got["gzipOk"])

    def test_undecodable_text_is_kept_with_note(self):
        """UTF-8 でなくても gzip が無傷なら保管する（数えられなかったことだけ記録）。"""
        p = self.write(gzip.compress("Date,Code,名\n2008-05-01,11110,株式会社\n".encode("cp932")))
        got = A.inspect_csv_gz(p, None)
        self.assertTrue(got["gzipOk"])
        self.assertEqual(got.get("inspectError"), "UnicodeDecodeError")

    def test_huge_field_is_readable(self):
        p = self.write(csv_gz([("2009-01-05", "11110", "x" * 300_000)], header=("DiscDate", "Code", "FS")))
        got = A.inspect_csv_gz(p, None)
        self.assertNotIn("inspectError", got)
        self.assertEqual(got["rows"], 1)
        self.assertEqual(got["dateCol"], "DiscDate")

    def test_ragged_rows_counted(self):
        p = self.write(gzip.compress(b"Date,Code,V\n2008-05-01,1,2\n2008-05-02,1\n"))
        self.assertEqual(A.inspect_csv_gz(p, None)["badWidth"], 1)


class Plan(unittest.TestCase):
    def entries(self):
        out = []
        for ym in ("200805", "200806", "200901", "201001"):
            out.append({"key": f"x/historical/{ym[:4]}/x_{ym}.csv.gz", "lastModified": "L", "size": 100})
        out.append({"key": "x/live/x_20261201.csv.gz", "lastModified": "L", "size": 10})
        out.append({"key": "x/live/x_20261202.csv.gz", "lastModified": "L", "size": 10})
        out.append({"key": "x/live/whole.csv.gz", "lastModified": "2026-12-11T01:02:03Z", "size": 5})
        return out

    def test_groups_by_kind_in_period_order(self):
        batches, skipped = A.plan_batches("/x", self.entries(), set())
        self.assertEqual(skipped, 0)
        names = [b["name"] for b in batches]
        self.assertEqual(names, ["x__historical__200805-201001.tar", "x__live__20261201-20261202.tar",
                                 "x__whole__20261211.tar"])
        self.assertEqual(sum(len(b["entries"]) for b in batches), 7)

    def test_size_cap_splits(self):
        batches, _ = A.plan_batches("/x", self.entries(), set(), max_bytes=250)
        hist = [b["name"] for b in batches if b["kind"] == "historical"]
        self.assertEqual(hist, ["x__historical__200805-200806.tar", "x__historical__200901-201001.tar"])

    def test_done_entries_are_skipped(self):
        es = self.entries()
        done = {A.meta_key(es[0]["key"], "L", 100), A.meta_key(es[4]["key"], "L", 10)}
        batches, skipped = A.plan_batches("/x", es, done)
        self.assertEqual(skipped, 2)
        keys = [e["key"] for b in batches for e in b["entries"]]
        self.assertNotIn(es[0]["key"], keys)
        self.assertNotIn(es[4]["key"], keys)
        # 更新日時が変われば保管済みとみなさない
        batches, skipped = A.plan_batches("/x", [dict(es[0], lastModified="L2")], done)
        self.assertEqual((skipped, len(batches)), (0, 1))


class Tar(Base):
    def test_roundtrip_and_tamper(self):
        a = os.path.join(self.tmp, "a.gz")
        b = os.path.join(self.tmp, "b.gz")
        for p, payload in ((a, b"AAA"), (b, b"BBBB")):
            with open(p, "wb") as fh:
                fh.write(gzip.compress(payload))
        members = [{"arcname": "x/historical/2008/x_200805.csv.gz", "bytes": os.path.getsize(a), "sha256": A.sha256_file(a)},
                   {"arcname": "x/historical/2008/x_200806.csv.gz", "bytes": os.path.getsize(b), "sha256": A.sha256_file(b)}]
        t = os.path.join(self.tmp, "t.tar")
        A.build_tar(t, [(members[0]["arcname"], a), (members[1]["arcname"], b)], {"members": members}, 0)
        self.assertEqual(A.check_tar(t, members, gzip_check=True), [])
        manifest, files, broken = A.read_tar(t)
        self.assertEqual(manifest["members"], members)
        self.assertEqual(broken, [])
        bad = [dict(members[0], sha256="0" * 64), members[1]]
        self.assertTrue(A.check_tar(t, bad))
        self.assertTrue(A.check_tar(t, members[:1]))

    def test_refuses_unsafe_member_names(self):
        a = os.path.join(self.tmp, "a.gz")
        with open(a, "wb") as fh:
            fh.write(b"x")
        with self.assertRaises(A.ArchiveError):
            A.build_tar(os.path.join(self.tmp, "t.tar"), [("../evil", a)], {}, 0)


class Bulk(Base):
    def test_first_run_archives_exact_bytes(self):
        listing, blobs = self.bulk_world()
        api, store = FakeApi(listing, blobs), FakeStore(exists=False)
        run = self.run_bulk(api, store)
        self.assertTrue(store.created)
        self.assertEqual(run["problems"], [])
        tars = sorted(n for n in store.files if n.endswith(".tar"))
        self.assertEqual(tars, ["x_bars__historical__200805-200901.tar", "x_bars__live__20261201-20261202.tar"])
        manifests = [n for n in store.files if n.startswith("manifest__")]
        self.assertEqual(len(manifests), 1)
        stored = {}
        for n in tars:
            stored.update(tar_members(store.files[n]))
        inner = json.loads(stored.pop("MANIFEST.json"))
        self.assertEqual(inner["endpoint"], "/x/bars")
        # J-Quants が配ったバイト列のまま入っている
        self.assertEqual(stored, blobs)
        m = json.loads(store.files[manifests[0]])
        self.assertEqual(m["counts"]["files"], 5)
        self.assertEqual(len(m["listing"]["/x/bars"]["entries"]), 5)
        for t in m["tars"]:
            self.assertEqual(t["sha256"], sha(store.files[t["name"]]))
            self.assertIn("SHA-256", t["verify"])

    def test_second_run_does_nothing(self):
        listing, blobs = self.bulk_world()
        api, store = FakeApi(listing, blobs), FakeStore()
        self.run_bulk(api, store)
        before = dict(store.files)
        api2 = FakeApi(listing, blobs)
        run = self.run_bulk(api2, store)
        self.assertEqual(store.files, before)
        self.assertEqual(run["counts"]["tars"], 0)
        self.assertEqual(api2.got_keys, [])          # 保管済みは落としもしない

    def test_new_last_modified_same_bytes_is_not_stored_twice(self):
        listing, blobs = self.bulk_world()
        store = FakeStore()
        self.run_bulk(FakeApi(listing, blobs), store)
        n_before = len(store.files)
        listing2 = {k: [dict(e, LastModified="2026-12-20T00:00:00Z") for e in v] for k, v in listing.items()}
        run = self.run_bulk(FakeApi(listing2, blobs), store)
        self.assertEqual(run["counts"]["tars"], 0)
        self.assertEqual(run["counts"]["unchanged"], 5)
        self.assertEqual(len(store.files), n_before + 1)      # 記録だけ増える
        api3 = FakeApi(listing2, blobs)
        self.run_bulk(api3, store)
        self.assertEqual(api3.got_keys, [])                   # 次からは落とさない

    def test_changed_file_is_added_and_old_kept(self):
        listing, blobs = self.bulk_world()
        store = FakeStore()
        self.run_bulk(FakeApi(listing, blobs), store)
        old = dict(store.files)
        key = listing["/x/bars"][0]["Key"]
        blobs2 = dict(blobs)
        blobs2[key] = csv_gz(month_rows("200805") + [("2008-05-30", "44440", "9")])
        listing2 = {"/x/bars": [dict(e, LastModified="2026-12-20T00:00:00Z", Size=len(blobs2[key]))
                                if e["Key"] == key else e for e in listing["/x/bars"]]}
        run = self.run_bulk(FakeApi(listing2, blobs2), store)
        for name, data in old.items():                        # 前のものは1バイトも変わらない
            self.assertEqual(store.files[name], data)
        self.assertEqual([t["name"] for t in run["tars"]], ["x_bars__historical__200805-200805.tar"])
        self.assertEqual(tar_members(store.files["x_bars__historical__200805-200805.tar"])[key], blobs2[key])

    def test_name_collision_is_shifted_not_overwritten(self):
        listing, blobs = self.bulk_world(live=())
        store = FakeStore()
        store._put("x_bars__historical__200805-200901.tar", b"someone else's bytes")
        run = self.run_bulk(FakeApi(listing, blobs), store)
        self.assertEqual(store.files["x_bars__historical__200805-200901.tar"], b"someone else's bytes")
        self.assertEqual(run["tars"][0]["name"], "x_bars__historical__200805-200901__r2.tar")
        self.assertEqual(run["counts"]["adopted"], 0)
        self.assertTrue(any("記録の無い tar を読めない" in p["what"] for p in run["problems"]))

    def test_broken_upload_is_left_and_retried_under_new_name(self):
        listing, blobs = self.bulk_world(live=())
        store = FakeStore()
        store.truncate_next = 1
        run = self.run_bulk(FakeApi(listing, blobs), store)
        rec = run["tars"][0]
        self.assertEqual(rec["name"], "x_bars__historical__200805-200901__r2.tar")
        self.assertEqual(rec["broken"][0]["name"], "x_bars__historical__200805-200901.tar")
        self.assertIn("x_bars__historical__200805-200901.tar", store.files)   # 消さない
        self.assertEqual(sha(store.files[rec["name"]]), rec["sha256"])

    def test_transient_upload_failure_retries_same_name(self):
        listing, blobs = self.bulk_world(live=())
        store = FakeStore()
        store.fail_next = 1
        run = self.run_bulk(FakeApi(listing, blobs), store)
        self.assertEqual(run["tars"][0]["name"], "x_bars__historical__200805-200901.tar")
        self.assertEqual(run["tars"][0]["broken"], [])

    def test_corrupt_download_is_excluded_and_reported(self):
        listing, blobs = self.bulk_world(live=())
        key = listing["/x/bars"][1]["Key"]
        blobs[key] = blobs[key][:-10]
        listing["/x/bars"][1]["Size"] = len(blobs[key])
        store = FakeStore()
        run = self.run_bulk(FakeApi(listing, blobs), store)
        self.assertEqual(run["counts"]["files"], 2)
        self.assertTrue(any(p.get("key") == key for p in run["problems"]))
        # 壊れたものは記録に無いので、次の実行でまた取りに行く
        api2 = FakeApi(listing, blobs)
        self.run_bulk(api2, store)
        self.assertEqual(api2.got_keys, [key] * A.DOWNLOAD_TRIES)

    def test_published_release_uploads_nothing(self):
        listing, blobs = self.bulk_world()
        store = FakeStore(draft=False)
        with self.assertRaises(A.PublishedError):
            self.run_bulk(FakeApi(listing, blobs), store)
        self.assertEqual(store.uploads, [])
        with contextlib.redirect_stdout(io.StringIO()):
            code = A.main(["bulk", "--endpoints", "/x/bars", "--workdir", self.workdir()],
                          api=FakeApi(listing, blobs), store=store)
        self.assertEqual(code, 3)
        self.assertEqual(store.uploads, [])

    def test_published_between_uploads_stops(self):
        listing, blobs = self.bulk_world()
        store = FakeStore()
        orig = store.upload

        def upload_then_publish(path):
            r = orig(path)
            store.draft = False
            return r
        store.upload = upload_then_publish
        with self.assertRaises(A.PublishedError):
            self.run_bulk(FakeApi(listing, blobs), store)
        self.assertEqual(len(store.uploads), 1)

    def test_dry_run_touches_nothing(self):
        listing, blobs = self.bulk_world()
        api, store = FakeApi(listing, blobs), FakeStore(exists=False)
        run = self.run_bulk(api, store, dry=True)
        self.assertFalse(store.created)
        self.assertEqual(store.files, {})
        self.assertEqual(api.got_keys, [])
        self.assertTrue(any("[plan] x_bars__historical__200805-200901.tar" in x for x in self.logs))
        self.assertEqual(run["counts"]["tars"], 0)

    def test_orphan_tar_is_adopted_not_refetched(self):
        listing, blobs = self.bulk_world()
        store = FakeStore()
        self.run_bulk(FakeApi(listing, blobs), store)
        for n in [n for n in store.files if n.startswith("manifest__")]:
            del store.files[n]                                # 記録を上げる前に止まった、を作る
        api2 = FakeApi(listing, blobs)
        run = self.run_bulk(api2, store)
        self.assertEqual(api2.got_keys, [])
        self.assertEqual(run["counts"]["adopted"], 2)
        self.assertEqual(run["counts"]["tars"], 0)

    def test_logs_have_no_values(self):
        listing, blobs = self.bulk_world()
        self.run_bulk(FakeApi(listing, blobs), FakeStore())
        text = "\n".join(self.logs)
        for code in ("11110", "22220"):
            self.assertNotIn(code, text)


class Api(Base):
    EP = "/edinet/large-volume-shareholders"

    def world(self):
        rows = {}
        for d in ("2026-11-02", "2026-11-03", "2026-11-04"):
            rows[(self.EP, d)] = [{"SubDate": d, "Code": "11110", "TotalShsRatio": 5.1},
                                  {"SubDate": d, "Code": "22220", "TotalShsRatio": 6.2}]
        rows[(self.EP, "2026-11-05")] = [{"SubDate": "2026-11-04", "Code": "33330"}]
        return rows

    def run_api(self, api, store, start, end, eps=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return A.run_api(api, store, eps or [self.EP], start, end, self.workdir(), float("inf"), False,
                             log=self.log)

    def test_floor_from_covers_message(self):
        api = FakeApi(floor="2006-12-12")
        floor, how = A.find_floor(api, self.EP, "date")
        self.assertEqual(floor, dt.date(2006, 12, 12))          # 2008 などで切らない
        self.assertIn("covers", how)
        floor, how = A.find_floor(FakeApi(floor=None), self.EP, "date")
        self.assertEqual(floor, A.API_FLOOR_PROBE)
        self.assertIn("200", how)

    def test_other_400_is_raised(self):
        class Bad(FakeApi):
            def get(self, path, params=None):
                raise JQuantsError("HTTP 400 x: {\"message\": \"bad parameter\"}")
        with self.assertRaises(JQuantsError):
            A.find_floor(Bad(), self.EP, "date")

    def test_archives_each_weekday_as_is(self):
        api, store = FakeApi(api_rows=self.world()), FakeStore(tag="jq-archive-api", exists=False)
        run = self.run_api(api, store, dt.date(2026, 10, 31), dt.date(2026, 11, 8))
        self.assertEqual(run["problems"], [])
        self.assertEqual(run["counts"]["files"], 5)          # 11/2〜11/6 の平日
        tars = [n for n in store.files if n.endswith(".tar")]
        self.assertEqual(tars, ["edinet_large-volume-shareholders__api__20261102-20261106.tar"])
        got = tar_members(store.files[tars[0]])
        doc = json.loads(gzip.decompress(got["api/edinet_large-volume-shareholders/2026/"
                                             "edinet_large-volume-shareholders_20261102.json.gz"]))
        self.assertEqual(doc["data"], self.world()[(self.EP, "2026-11-02")])
        self.assertEqual(doc["params"], {"date": "2026-11-02"})
        m = json.loads(store.files[[n for n in store.files if n.startswith("manifest__")][0]])
        days = {x["day"]: x for x in m["tars"][0]["members"]}
        self.assertEqual(days["2026-11-05"]["otherDateRows"], 1)
        self.assertEqual(days["2026-11-06"]["rows"], 0)

    def test_second_run_fetches_only_new_days(self):
        api, store = FakeApi(api_rows=self.world()), FakeStore(tag="jq-archive-api")
        self.run_api(api, store, dt.date(2026, 11, 2), dt.date(2026, 11, 4))
        api2 = FakeApi(api_rows=self.world())
        run = self.run_api(api2, store, dt.date(2026, 11, 2), dt.date(2026, 11, 6))
        self.assertEqual(run["counts"]["files"], 2)
        self.assertEqual([t["first"] for t in run["tars"]], ["2026-11-05"])

    def test_splits_by_days_per_tar(self):
        old = A.API_DAYS_PER_TAR
        A.API_DAYS_PER_TAR = 2
        try:
            run = self.run_api(FakeApi(api_rows=self.world()), FakeStore(tag="jq-archive-api"),
                               dt.date(2026, 11, 2), dt.date(2026, 11, 6))
        finally:
            A.API_DAYS_PER_TAR = old
        self.assertEqual([(t["first"], t["last"]) for t in run["tars"]],
                         [("2026-11-02", "2026-11-03"), ("2026-11-04", "2026-11-05"), ("2026-11-06", "2026-11-06")])

    def test_start_before_floor_is_clamped(self):
        run = self.run_api(FakeApi(api_rows=self.world(), floor="2026-11-04"), FakeStore(tag="jq-archive-api"),
                           dt.date(2026, 11, 2), dt.date(2026, 11, 6))
        self.assertEqual(run["listing"][self.EP]["from"], "2026-11-04")
        self.assertEqual(run["counts"]["files"], 3)


class Verify(Base):
    def test_verify_passes_and_detects_tamper_and_missing(self):
        listing, blobs = self.bulk_world()
        store = FakeStore()
        self.run_bulk(FakeApi(listing, blobs), store)
        with contextlib.redirect_stdout(io.StringIO()):
            out = A.run_verify(store, self.workdir(), log=self.log, api=FakeApi(listing, blobs), endpoints=["/x/bars"])
        self.assertEqual((out["tarsOk"], out["tarsBad"]), (2, 0))
        self.assertEqual(out["problems"], [])
        cov = out["coverage"]["/x/bars"]
        self.assertEqual((cov["historicalFirst"], cov["historicalLast"]), ("200805", "200901"))
        self.assertEqual(len(cov["monthGaps"]), 6)               # 200807〜200812 は一覧にも無い
        self.assertEqual(cov["liveDays"], 2)
        self.assertEqual(out["missing"]["/x/bars"]["missing"], 0)
        # 一覧に新しいファイルが出たら、保管に無いものとして数える
        listing2 = {"/x/bars": listing["/x/bars"] + [{"Key": "x/bars/historical/2009/x_bars_200902.csv.gz",
                                                       "LastModified": "L", "Size": 1}]}
        with contextlib.redirect_stdout(io.StringIO()):
            out = A.run_verify(store, self.workdir(), log=self.log, api=FakeApi(listing2, blobs), endpoints=["/x/bars"])
        self.assertEqual(out["missing"]["/x/bars"]["missing"], 1)
        # 置き場の tar が1バイトでも変われば NG
        name = "x_bars__live__20261201-20261202.tar"
        data = bytearray(store.files[name])
        data[-1] ^= 1
        store.files[name] = bytes(data)
        with contextlib.redirect_stdout(io.StringIO()):
            out = A.run_verify(store, self.workdir(), log=self.log)
        self.assertEqual((out["tarsOk"], out["tarsBad"]), (1, 1))


class GhStoreCommands(unittest.TestCase):
    """本物の置き場の操作が、上書き・削除の命令を出さないこと。"""

    def setUp(self):
        self.calls = []

    def fake_run(self, outputs):
        def run(args, **kw):
            self.calls.append(list(args))
            key = args[1] if args[0] == "gh" else "bash"
            rc, out = outputs.get(key, (0, ""))
            if "stdout" in kw and kw["stdout"] is not None and not isinstance(kw["stdout"], int):
                kw["stdout"].write(b"data")
                return types.SimpleNamespace(returncode=rc, stdout=None, stderr=b"")
            return types.SimpleNamespace(returncode=rc, stdout=out, stderr="")
        return run

    def test_upload_has_no_clobber_and_nothing_deletes(self):
        rel = json.dumps({"id": 7, "draft": True})
        asset = json.dumps({"id": 9, "name": "a.tar", "size": 4, "state": "uploaded", "digest": None})
        outputs = {"api": (0, rel + "\n"), "release": (0, "")}
        st = A.GhStore("o/r", "jq-archive", run=self.fake_run(outputs))
        self.assertTrue(st.is_draft())
        st.upload("/tmp/a.tar")
        outputs["api"] = (0, asset + "\n")
        self.assertEqual(st.assets()["a.tar"]["id"], 9)
        tmp = tempfile.mkdtemp()
        try:
            st.download({"id": 9, "name": "a.tar"}, os.path.join(tmp, "a.tar"))
        finally:
            shutil.rmtree(tmp)
        flat = [" ".join(c) for c in self.calls]
        self.assertIn("gh release upload jq-archive /tmp/a.tar", flat)
        for c in flat:
            self.assertNotIn("--clobber", c)
            self.assertNotIn("delete", c.lower())
            self.assertNotIn("-X DELETE", c)

    def test_ensure_draft_exit_3_is_published(self):
        st = A.GhStore("o/r", "jq-archive", run=self.fake_run({"bash": (3, "")}))
        with self.assertRaises(A.PublishedError):
            st.ensure_draft()

    def test_two_releases_with_same_tag_stop(self):
        rel = json.dumps({"id": 7, "draft": True})
        st = A.GhStore("o/r", "jq-archive", run=self.fake_run({"api": (0, rel + "\n" + rel + "\n")}))
        with self.assertRaises(A.ArchiveError):
            st.release()

    def test_source_has_no_delete_operations(self):
        with open(os.path.join(ROOT, "research", "jq_archive.py"), encoding="utf-8") as fh:
            src = fh.read()
        for bad in ("delete-asset", "release delete", '"DELETE"', "-X DELETE", "os.unlink(store", "--clobber\""):
            self.assertNotIn(bad, src)

    def test_verify_asset(self):
        self.assertEqual(A.verify_asset(None, 1, "a")[0], False)
        self.assertEqual(A.verify_asset({"state": "starter", "size": 1}, 1, "a")[0], False)
        self.assertEqual(A.verify_asset({"state": "uploaded", "size": 2}, 1, "a")[0], False)
        self.assertEqual(A.verify_asset({"state": "uploaded", "size": 1, "digest": "sha256:b"}, 1, "a")[0], False)
        self.assertEqual(A.verify_asset({"state": "uploaded", "size": 1, "digest": "sha256:a"}, 1, "a")[0], True)
        self.assertEqual(A.verify_asset({"state": "uploaded", "size": 1, "digest": None}, 1, "a")[0], True)


class Cli(unittest.TestCase):
    def test_api_rejects_unknown_endpoint(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            A.main(["api", "--endpoints", "/markets/calendar"], api=FakeApi(), store=FakeStore())

    def test_bulk_rejects_odd_endpoint(self):
        with self.assertRaises(ValueError):
            A.main(["bulk", "--endpoints", "/x/../y"], api=FakeApi(), store=FakeStore())


class Probe(Base):
    def test_probe_dates_quarterly_before_bulk(self):
        got = A.probe_dates("200805", dt.date(2006, 12, 12))
        self.assertEqual(got, [dt.date(2006, 12, 15), dt.date(2007, 3, 15), dt.date(2007, 6, 15),
                               dt.date(2007, 9, 17), dt.date(2007, 12, 17), dt.date(2008, 3, 17),
                               dt.date(2008, 4, 15)])
        for d in got:
            self.assertLess(d.weekday(), 5)
        self.assertEqual(A.probe_dates("200701", dt.date(2006, 12, 12)), [dt.date(2006, 12, 15)])
        self.assertEqual(A.probe_dates("200612", dt.date(2006, 12, 12)), [])

    def test_run_probe_counts_rows_before_bulk(self):
        class Dated(FakeApi):
            def get(self, path, params=None):
                d = (params or {}).get("date")
                if path == "/x/dated" and d:
                    return {"data": [{"Date": d}] * (3 if d >= "2007-06-01" else 0)}
                return super().get(path, params)

            def pages(self, path, params):
                if path == "/x/undated":
                    yield {"data": [{"PubDate": "2007-01-05"}, {"PubDate": "2008-01-11"}, {"PubDate": "2009-02-06"}]}
                    return
                yield from super().pages(path, params)

        listing = {"/x/dated": [{"Key": "x/dated/historical/2008/x_200805.csv.gz", "LastModified": "L", "Size": 1}],
                   "/x/undated": [{"Key": "x/undated/historical/2008/x_200801.csv.gz", "LastModified": "L", "Size": 1}]}
        old_d, old_u = dict(A.API_DATED_BULK), dict(A.API_UNDATED_BULK)
        A.API_DATED_BULK["/x/dated"] = ("date", "Date")
        A.API_UNDATED_BULK["/x/undated"] = "PubDate"
        try:
            out = A.run_probe(Dated(listing=listing), ["/x/dated", "/x/undated", "/x/other"],
                              dt.date(2006, 12, 12), log=self.log)
        finally:
            A.API_DATED_BULK.clear()
            A.API_DATED_BULK.update(old_d)
            A.API_UNDATED_BULK.clear()
            A.API_UNDATED_BULK.update(old_u)
        d = out["endpoints"]["/x/dated"]
        self.assertEqual(d["bulkFirst"], "200805")
        self.assertEqual(d["probed"], 7)
        self.assertEqual(d["withRows"], 5)                    # 2007-06-15 以降の5日
        self.assertEqual(d["firstWithRows"], "2007-06-15")
        self.assertEqual(d["control"], {"date": "2008-05-15", "rows": 3})
        u = out["endpoints"]["/x/undated"]
        self.assertEqual((u["rows"], u["beforeBulk"], u["beforeFirst"]), (3, 1, "2007-01-05"))
        self.assertIn("skipped", out["endpoints"]["/x/other"])
        self.assertFalse(any("2007-01-05" in x and "Date" in x for x in self.logs))

    def test_api_mode_accepts_dated_bulk_endpoints(self):
        api = FakeApi(api_rows={("/equities/bars/daily", "2007-06-15"): [{"Date": "2007-06-15", "Code": "11110"}]},
                      floor="2006-12-12")
        store = FakeStore(tag="jq-archive-api")
        with contextlib.redirect_stdout(io.StringIO()):
            run = A.run_api(api, store, ["/equities/bars/daily"], dt.date(2007, 6, 14), dt.date(2007, 6, 15),
                            self.workdir(), float("inf"), False, log=self.log)
        self.assertEqual(run["counts"]["files"], 2)
        self.assertEqual(run["tars"][0]["name"], "equities_bars_daily__api__20070614-20070615.tar")
        days = {m["day"]: m for m in run["tars"][0]["members"]}
        self.assertEqual((days["2007-06-14"]["rows"], days["2007-06-15"]["rows"]), (0, 1))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                A.main(["api", "--endpoints", "/equities/investor-types"], api=FakeApi(), store=FakeStore())


class BeforeBulk(Base):
    def test_api_before_bulk_stops_at_bulk_start_per_endpoint(self):
        listing = {"/equities/master": [{"Key": "equities/master/historical/2007/equities_master_200701.csv.gz",
                                         "LastModified": "L", "Size": 1}],
                   "/fins/details": []}
        rows = {("/equities/master", "2006-12-29"): [{"Date": "2006-12-29", "Code": "11110"}]}
        api = FakeApi(listing=listing, api_rows=rows, floor="2006-12-12")
        store = FakeStore(tag="jq-archive-api")
        with contextlib.redirect_stdout(io.StringIO()):
            run = A.run_api(api, store, ["/equities/master", "/fins/details"], None, dt.date(2026, 12, 10),
                            self.workdir(), float("inf"), False, log=self.log, before_bulk=True)
        lst = run["listing"]["/equities/master"]
        self.assertEqual((lst["from"], lst["to"], lst["beforeBulk"]), ("2006-12-12", "2006-12-31", True))
        self.assertEqual(run["counts"]["files"], 14)          # 2006-12-12〜12-29 の平日
        self.assertEqual(run["tars"][0]["name"], "equities_master__api__20061212-20061229.tar")
        self.assertTrue(any(p.get("endpoint") == "/fins/details" for p in run["problems"]))

    def test_main_passes_before_bulk(self):
        listing = {"/equities/master": [{"Key": "equities/master/historical/2007/equities_master_200701.csv.gz",
                                         "LastModified": "L", "Size": 1}]}
        store = FakeStore(tag="jq-archive-api")
        with contextlib.redirect_stdout(io.StringIO()):
            code = A.main(["api", "--endpoints", "/equities/master", "--end", "before-bulk",
                           "--workdir", self.workdir()], api=FakeApi(listing=listing, floor="2006-12-12"), store=store)
        self.assertEqual(code, 0)
        names = [n for n in store.files if n.endswith(".tar")]
        self.assertEqual(names, ["equities_master__api__20061212-20061229.tar"])


if __name__ == "__main__":
    unittest.main()
