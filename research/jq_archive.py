#!/usr/bin/env python3
"""
J-Quants のデータを**手を加えずに**、このリポジトリの下書きの Release に保管する。

運用者の依頼（2026-12-11）: J-Quants をプレミアムに上げたので、遡れる全期間を取得して保存する。
「絶対に消えたり、上書かれないようにお願いします」。

  python3 research/jq_archive.py bulk   [--endpoints "/equities/bars/daily ..."] [--dry-run]
  python3 research/jq_archive.py api    [--endpoints ...] [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--dry-run]
  python3 research/jq_archive.py verify [--verify-target bulk|api] [--against-listing]

何を保管するか
------------
bulk    一括ファイル（/bulk/list → /bulk/get。月ごとの historical と今月の日ごとの live の CSV.gz）を、
        **J-Quants が配ったバイト列のまま**保管する。2026-12-11 の実測（Probe Bulk Files run 48818208610）で
        18種類・計約3.9GB、古いものは 2008年から
api     一括ファイルの無い種別（EDINET 由来の3本）を、平日ごとに API で引き、応答の data を JSON（gzip）に
        そのまま書いて保管する
verify  保管した tar を全部落とし、記録の SHA-256・中のファイルの SHA-256・gzip の完全性を照合する。
        --against-listing なら、いまの一括ファイルの一覧と突き合わせて取りこぼしを数える

置き場と決まりごと
----------------
- 下書きの Release（既定 jq-archive / jq-archive-api）。公開になっていたら何も上げずに止める
  （J-Quants のデータは第三者に配信できない。下書きは書き込み権限のある人にしか見えない）
- **上書きしない・消さない。** `gh release upload` に --clobber を付けない。同じ名前が既にあれば
  `__r2` `__r3` … とずらした名前で上げる。アセットや Release を消す処理はこのファイルに無い
- 種類ごとに、月ごと（historical）・日ごと（live）を期間の順に 1GB までの無圧縮の tar に束ねる
  （中の .csv.gz はそのまま）。アセットの数を 1 Release 1,000 個の上限に、GitHub の API の回数を
  Actions の鍵の上限（リポジトリ全体で1時間1,000回）に十分収めるため
- 落としたファイルは gzip の CRC・一覧の大きさ・見出し・列の数・行数・日付の範囲・銘柄数を確かめ、SHA-256 を取る。
  tar は上げる前に読み戻して中身の SHA-256 を照合し、上げた後は Release のアセット一覧で大きさ
  （GitHub が digest を返せば SHA-256 も）を照合する
- 記録は tar の中の MANIFEST.json と、実行ごとの manifest__*.json（Release に上げる）。次の実行は記録を読み、
  保管済みのファイル（Key・更新日時・大きさが同じもの）を飛ばす。更新日時だけ変わって中身が同じものも飛ばす

ログは公開なので、値は出さない（件数・期間・大きさ・名前だけ）。経緯と使い方は docs/JQ_ARCHIVE.md。
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)

import minute_bars as MB  # noqa: E402
from jquants_data_fetcher import JQuantsError, resolve_api_key  # noqa: E402

TOOL = "jq_archive/1"
JST = dt.timezone(dt.timedelta(hours=9))

DEFAULT_TAGS = {"bulk": "jq-archive", "api": "jq-archive-api"}
RELEASE_TITLES = {
    "bulk": "J-Quants 一括ファイルの保管（下書きのまま。公開しない・消さない）",
    "api": "J-Quants API の日ごとの応答の保管（下書きのまま。公開しない・消さない）",
}
RELEASE_NOTES = {
    "bulk": ("J-Quants API V2 の一括ファイル（/bulk/list → /bulk/get の CSV.gz）を手を加えずに保管する。"
             "種類 × 年の tar（中に MANIFEST.json）と、実行ごとの記録 manifest__*.json。"
             "J-Quants のデータは第三者に配信できないので下書きのまま使う（公開しない）。上書きも削除もしない。"
             "growthstock の Archive J-Quants Data が書く（docs/JQ_ARCHIVE.md）。"),
    "api": ("J-Quants API V2 の、一括ファイルの無い種別（EDINET 由来）を平日ごとに引いた応答を手を加えずに保管する。"
            "種類 × 年の tar（中に MANIFEST.json）と、実行ごとの記録 manifest__*.json。"
            "J-Quants のデータは第三者に配信できないので下書きのまま使う（公開しない）。上書きも削除もしない。"
            "growthstock の Archive J-Quants Data が書く（docs/JQ_ARCHIVE.md）。"),
}

#: 一括ファイルで保管する種別（2026-12-11 の実測で一覧が取れた18本。分足はアドオンで2年分のまま
#: プレミアムでも変わらず、data-minute に保管済みなので入れない）
BULK_ENDPOINTS = (
    "/equities/bars/daily",
    "/equities/master",
    "/equities/valuation",
    "/equities/investor-types",
    "/fins/summary",
    "/fins/details",
    "/fins/dividend",
    "/fins/earnings-date",
    "/indices/bars/daily",
    "/indices/bars/daily/topix",
    "/markets/calendar",
    "/markets/margin-interest",
    "/markets/margin-alert",
    "/markets/short-ratio",
    "/markets/short-sale-report",
    "/markets/breakdown",
    "/derivatives/bars/daily/futures",
    "/derivatives/bars/daily/options",
)

#: 一括ファイルの無い種別 -> (日付の引数名, 行の日付列)。/bulk/list が
#: "This endpoint is not available for csv download" を返した（2026-12-11）。日付列は jq_bulk.DAILY_KINDS と同じ
API_ENDPOINTS: Dict[str, Tuple[str, str]] = {
    "/edinet/large-volume-shareholders": ("date", "SubDate"),
    "/edinet/major-shareholders": ("date", "SubDate"),
    "/edinet/cross-shareholdings": ("date", "SubDate"),
}
#: 一括ファイルのある種別を、API で日付を指定して引くときの (引数名, 行の日付列)。
#: 一括ファイルより前の期間が API にあるかを probe で確かめ、あれば api で保管する（既定の対象ではない。
#: --endpoints と --end で明示する）。引数名は 2026-12-11 の Probe Endpoints の応答（必要な引数）と jq_bulk の取得に合わせた
API_DATED_BULK: Dict[str, Tuple[str, str]] = {
    "/equities/bars/daily": ("date", "Date"),
    "/equities/master": ("date", "Date"),
    "/equities/valuation": ("date", "Date"),
    "/fins/summary": ("date", "DiscDate"),
    "/fins/details": ("date", "DiscDate"),
    "/fins/dividend": ("date", "PubDate"),
    "/fins/earnings-date": ("date", "PubDate"),
    "/indices/bars/daily": ("date", "Date"),
    "/markets/margin-interest": ("date", "Date"),
    "/markets/margin-alert": ("date", "PubDate"),
    "/markets/short-ratio": ("date", "Date"),
    "/markets/short-sale-report": ("disc_date", "DiscDate"),
    "/markets/breakdown": ("date", "Date"),
    "/derivatives/bars/daily/futures": ("date", "Date"),
    "/derivatives/bars/daily/options": ("date", "Date"),
}
#: 引数なしで全期間を返す種別 -> 行の日付列（probe で一括ファイルより前の行を数える）
API_UNDATED_BULK: Dict[str, str] = {
    "/equities/investor-types": "PubDate",
    "/indices/bars/daily/topix": "Date",
}
#: api で扱える種別（既定は EDINET の3本だけ）
API_SPECS: Dict[str, Tuple[str, str]] = {**API_ENDPOINTS, **API_DATED_BULK}
#: 契約の範囲の最古の日を応答に言わせるために叩く日（範囲の外なら HTTP 400 covers the following dates）。
#: 範囲の内なら（200）、この日から引く。データの無い日は空の応答のまま保管する（取りこぼしより無駄打ちを選ぶ）
API_FLOOR_PROBE = dt.date(2000, 1, 4)
#: api の tar 1個に入れる日数の上限（途中で止まっても失うのはこの日数まで。約1年）
API_DAYS_PER_TAR = 260
#: api の1種別で、日ごとの失敗がこの数を超えたらその種別を打ち切る
API_MAX_DAY_ERRORS = 20

#: tar 1個の大きさの上限（GitHub のアセットの上限 2GiB より十分小さく。上げ損ねたときの上げ直しを軽くする）。
#: 束を小さくしすぎない理由: Actions の鍵（GITHUB_TOKEN）の API は**リポジトリ全体で1時間1,000回**まで。
#: 1回の上げで数回叩くので、束の数を数十に抑える（ほかのワークフローの分を食わない）
MAX_TAR_BYTES = 1_000_000_000
#: 1 Release のアセットの上限は 1,000個。手前で止める
MAX_ASSETS = 950
UPLOAD_TRIES = 3
DOWNLOAD_TRIES = 3
#: 日付の範囲を確かめる列（見出しにある最初のもの）
DATE_COLS = ("Date", "DiscDate", "PubDate", "SubDate", "AppDate", "CalcDate")
MANIFEST_PREFIX = "manifest__"
CHUNK = 1 << 20

_COVERS = re.compile(r"covers the following dates:\s*(\d{4}-\d{2}-\d{2})")
# 財務諸表の明細（/fins/details の FS 列）は1つの欄が既定の上限 131,072 字を超えうる
csv.field_size_limit(2 ** 31 - 1)
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_KEY = re.compile(r"^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$")
_ENDPOINT = re.compile(r"^/[a-z0-9_-]+(/[a-z0-9_-]+)*$")


class ArchiveError(RuntimeError):
    """続けると記録と中身が食い違うので止める。"""


class PublishedError(ArchiveError):
    """置き場の Release が下書きでない（誰でもダウンロードできる）。"""


# --------------------------------------------------------------------------- #
# 名前
# --------------------------------------------------------------------------- #

def slug(endpoint: str) -> str:
    """/equities/bars/daily -> equities_bars_daily。アセットの名前の頭に使う。"""
    if not _ENDPOINT.match(endpoint):
        raise ValueError(f"エンドポイントの書き方が想定外: {endpoint!r}")
    return endpoint.strip("/").replace("/", "_")


def entry_kind(key: str) -> str:
    """Key の種類: historical（月ごと）/ live（今月の日ごと）/ whole（期間の無い1ファイル）。"""
    parts = str(key).split("/")
    if "historical" in parts:
        return "historical"
    if "live" in parts:
        return "live"
    return "whole"


def period_label(key: str) -> Optional[str]:
    """ファイル名の年月（6桁）か年月日（8桁）。無ければ None。"""
    base = str(key).rsplit("/", 1)[-1]
    found = MB._PERIOD.findall(base)
    return found[-1] if found else None


def stamp_of(last_modified: object) -> str:
    digits = re.sub(r"\D", "", str(last_modified or ""))
    if len(digits) >= 8:
        return digits[:8]
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")


def unique_name(name: str, taken: Set[str]) -> str:
    """name が既にあれば __r2, __r3 … とずらす。**既にある名前は決して使わない**（上書きしない）。"""
    if name not in taken:
        return name
    root, ext = os.path.splitext(name)
    for i in range(2, 10000):
        cand = f"{root}__r{i}{ext}"
        if cand not in taken:
            return cand
    raise ArchiveError(f"{name} の空いた名前が見つからない")


def meta_key(key: str, last_modified: object, size: object) -> Tuple[str, str, int]:
    """保管済みかを見る鍵（Key・一覧の更新日時・一覧の大きさ）。"""
    return (str(key), "" if last_modified is None else str(last_modified),
            -1 if size is None else int(size))


def safe_key(key: str) -> bool:
    """tar の中の名前に使ってよいか（../ や絶対パスを入れない）。"""
    return bool(_SAFE_KEY.match(str(key))) and ".." not in str(key).split("/")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _norm_date(v: object) -> str:
    s = str(v or "").strip()[:10]
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return s


# --------------------------------------------------------------------------- #
# 中身の確かめ（値は返さない。件数・範囲・形だけ）
# --------------------------------------------------------------------------- #

def inspect_csv_gz(path: str, period: Optional[Tuple[dt.date, dt.date]]) -> dict:
    """
    一括の CSV.gz を最後まで読み、壊れていないかと形を数える。

    gzipOk     gzip の終わり（CRC・長さ）まで読めた
    header     見出し（列名は仕様で公開されている）
    rows       行数（見出しを除く）
    badWidth   列の数が見出しと違う行の数
    dateCol    範囲を確かめた日付の列（DATE_COLS のうち見出しにある最初のもの）
    dateMin/Max その列の最小・最大
    outOfPeriod ファイル名の期間から外れた行の数（落とさない。数えるだけ）
    codes      銘柄コードの種類の数 / days 日付の種類の数
    """
    out: dict = {"gzipOk": False, "rows": 0, "header": [], "badWidth": 0, "dateCol": None,
                 "dateMin": None, "dateMax": None, "outOfPeriod": 0, "codes": None, "days": None}
    # 1. 壊れていないか（これが通らないものは保管しない。落とし直す）
    try:
        if not MB._is_gzip(path):
            out["error"] = "gzip でない"
            return out
        MB.check_gzip(path)
    except (OSError, EOFError, ValueError) as exc:
        out["error"] = type(exc).__name__
        return out
    out["gzipOk"] = True
    # 2. 形を数える（読めなくても保管はする。配られたバイト列のまま残すのが目的なので）
    try:
        with gzip.open(path, "rb") as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8-sig", errors="strict", newline="")
            reader = csv.reader(text)
            header = next(reader, None) or []
            di = next((header.index(c) for c in DATE_COLS if c in header), None)
            ci = header.index("Code") if "Code" in header else None
            lo = period[0].isoformat() if period else None
            hi = period[1].isoformat() if period else None
            width = len(header)
            rows = bad = oop = 0
            dmin: Optional[str] = None
            dmax: Optional[str] = None
            codes: Set[str] = set()
            days: Set[str] = set()
            for row in reader:
                rows += 1
                if len(row) != width:
                    bad += 1
                if di is not None and di < len(row):
                    d = _norm_date(row[di])
                    if d:
                        days.add(d)
                        if dmin is None or d < dmin:
                            dmin = d
                        if dmax is None or d > dmax:
                            dmax = d
                        if lo is not None and (d < lo or d > hi):
                            oop += 1
                if ci is not None and ci < len(row):
                    codes.add(row[ci])
        out.update(header=header, rows=rows, badWidth=bad,
                   dateCol=header[di] if di is not None else None, dateMin=dmin, dateMax=dmax,
                   outOfPeriod=oop, codes=len(codes) if ci is not None else None,
                   days=len(days) if di is not None else None)
    except (OSError, EOFError, UnicodeDecodeError, csv.Error, ValueError) as exc:
        out["inspectError"] = type(exc).__name__
    return out


# --------------------------------------------------------------------------- #
# tar
# --------------------------------------------------------------------------- #

def build_tar(tar_path: str, members: Sequence[Tuple[str, str]], manifest: dict, mtime: int) -> None:
    """無圧縮の tar を作る。先頭に MANIFEST.json、続けて (中の名前, 手元のファイル) をそのまま入れる。"""
    data = json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True).encode("utf-8")
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as tf:
        ti = tarfile.TarInfo("MANIFEST.json")
        ti.size, ti.mtime, ti.mode = len(data), mtime, 0o644
        tf.addfile(ti, io.BytesIO(data))
        for arcname, path in members:
            if not safe_key(arcname) or arcname == "MANIFEST.json":
                raise ArchiveError(f"tar の中の名前に使えない: {arcname!r}")
            ti = tarfile.TarInfo(arcname)
            ti.size, ti.mtime, ti.mode = os.path.getsize(path), mtime, 0o644
            with open(path, "rb") as fh:
                tf.addfile(ti, fh)


def read_tar(tar_path: str, gzip_check: bool = False) -> Tuple[Optional[dict], Dict[str, Tuple[int, str]], List[str]]:
    """
    tar を読み戻す。(MANIFEST.json, {中の名前: (バイト数, SHA-256)}, 壊れている中身の名前)。
    gzip_check なら、.gz の中身を gzip の終わりまで読んで確かめる。
    """
    manifest: Optional[dict] = None
    files: Dict[str, Tuple[int, str]] = {}
    broken: List[str] = []
    with tarfile.open(tar_path, "r:") as tf:
        for ti in tf:
            if not ti.isfile():
                raise ArchiveError(f"tar にファイル以外が入っている: {ti.name!r}")
            fh = tf.extractfile(ti)
            if fh is None:
                raise ArchiveError(f"tar の中身を読めない: {ti.name!r}")
            if ti.name == "MANIFEST.json":
                manifest = json.loads(fh.read().decode("utf-8"))
                continue
            if ti.name in files:
                raise ArchiveError(f"tar に同じ名前が2つある: {ti.name!r}")
            h = hashlib.sha256()
            n = 0
            if gzip_check and ti.name.endswith(".gz"):
                buf = fh.read()
                h.update(buf)
                n = len(buf)
                try:
                    with gzip.GzipFile(fileobj=io.BytesIO(buf)) as gz:
                        while gz.read(CHUNK):
                            pass
                except (OSError, EOFError):
                    broken.append(ti.name)
            else:
                while True:
                    b = fh.read(CHUNK)
                    if not b:
                        break
                    h.update(b)
                    n += len(b)
            files[ti.name] = (n, h.hexdigest())
    return manifest, files, broken


def check_tar(tar_path: str, members: Sequence[dict], gzip_check: bool = False) -> List[str]:
    """tar の中身が記録（members の arcname・bytes・sha256）と一致するか。食い違いの説明の一覧（空なら一致）。"""
    problems: List[str] = []
    manifest, files, broken = read_tar(tar_path, gzip_check=gzip_check)
    if manifest is None:
        problems.append("MANIFEST.json が無い")
    expect = {m["arcname"]: (int(m["bytes"]), str(m["sha256"])) for m in members}
    if set(files) != set(expect):
        problems.append(f"中身の名前が記録と違う（tar {len(files)}件 / 記録 {len(expect)}件）")
    for name, want in expect.items():
        got = files.get(name)
        if got is not None and got != want:
            problems.append(f"{name}: 大きさか SHA-256 が記録と違う")
    for name in broken:
        problems.append(f"{name}: gzip が壊れている")
    return problems


# --------------------------------------------------------------------------- #
# 置き場（下書きの Release）
# --------------------------------------------------------------------------- #

class GhStore:
    """
    下書きの Release を gh で扱う。**上げる・読む・数えるだけ。消す・置き換える操作は持たない。**

    gh release upload に --clobber を付けないので、同じ名前のアセットがあれば GitHub が断る
    （上書きされない）。呼び出し側は unique_name で空いた名前を選んでから上げる。
    """

    def __init__(self, repo: str, tag: str, run: Callable = subprocess.run) -> None:
        if not repo or "/" not in repo:
            raise ArchiveError("置き場のリポジトリ（GH_REPO=owner/name）が分からない")
        if not _SAFE_NAME.match(tag):
            raise ArchiveError(f"タグの書き方が想定外: {tag!r}")
        self.repo, self.tag, self.run = repo, tag, run
        self._rid: Optional[int] = None

    def _gh(self, args: Sequence[str]) -> subprocess.CompletedProcess:
        return self.run(["gh", *args], capture_output=True, text=True)

    def ensure_draft(self) -> None:
        mode = "api" if self.tag.endswith("-api") else "bulk"
        env = dict(os.environ, GH_ENSURE_DRAFT="1", GH_REPO=self.repo)
        p = self.run(["bash", os.path.join(ROOT, "scripts", "gh_release_ensure.sh"), self.tag,
                      RELEASE_TITLES[mode], RELEASE_NOTES[mode]], capture_output=True, text=True, env=env)
        for line in (p.stdout or "").splitlines():
            print(line, flush=True)
        if p.returncode == 3:
            raise PublishedError(f"{self.tag} が下書きでない。何も上げずに止める")
        if p.returncode != 0:
            raise ArchiveError(f"{self.tag} を用意できなかった（exit {p.returncode}）: {(p.stderr or '')[-200:]}")

    def release(self) -> Optional[dict]:
        """{id, draft}。無ければ None。同じタグが2つあれば止める。"""
        p = self._gh(["api", f"repos/{self.repo}/releases?per_page=100", "--paginate", "--jq",
                      f'.[] | select(.tag_name == "{self.tag}") | {{id: .id, draft: .draft}}'])
        if p.returncode != 0:
            raise ArchiveError(f"Release の一覧を引けなかった: {(p.stderr or '')[-200:]}")
        rows = [json.loads(x) for x in (p.stdout or "").splitlines() if x.strip()]
        if len(rows) > 1:
            raise ArchiveError(f"{self.tag} の Release が {len(rows)}個ある。手で確かめる")
        if not rows:
            return None
        self._rid = int(rows[0]["id"])
        return rows[0]

    def is_draft(self) -> bool:
        rel = self.release()
        return bool(rel) and rel.get("draft") is True

    def assets(self) -> Dict[str, dict]:
        """アセットの一覧 {名前: {id, name, size, state, digest}}。Release が無ければ空。"""
        if self._rid is None and self.release() is None:
            return {}
        p = self._gh(["api", f"repos/{self.repo}/releases/{self._rid}/assets?per_page=100", "--paginate",
                      "--jq", ".[] | {id: .id, name: .name, size: .size, state: .state, digest: .digest}"])
        if p.returncode != 0:
            raise ArchiveError(f"アセットの一覧を引けなかった: {(p.stderr or '')[-200:]}")
        out: Dict[str, dict] = {}
        for line in (p.stdout or "").splitlines():
            if line.strip():
                a = json.loads(line)
                out[a["name"]] = a
        return out

    def upload(self, path: str) -> Tuple[bool, str]:
        # --clobber は付けない（同じ名前があれば GitHub が断る。上書きしない）
        p = self._gh(["release", "upload", self.tag, path])
        return p.returncode == 0, (p.stderr or "")[-300:]

    def download(self, asset: dict, dest: str) -> None:
        part = dest + ".part"
        with open(part, "wb") as fh:
            p = self.run(["gh", "api", "-H", "Accept: application/octet-stream",
                          f"repos/{self.repo}/releases/assets/{int(asset['id'])}"],
                         stdout=fh, stderr=subprocess.PIPE)
        if p.returncode != 0:
            os.remove(part)
            err = p.stderr.decode("utf-8", "replace") if isinstance(p.stderr, bytes) else str(p.stderr or "")
            raise ArchiveError(f"{asset.get('name')} を落とせなかった: {err[-200:]}")
        os.replace(part, dest)


def verify_asset(asset: Optional[dict], nbytes: int, sha: str) -> Tuple[bool, str]:
    """上げたアセットが手元と同じか。(一致したか, 説明)。"""
    if asset is None:
        return False, "一覧に無い"
    if asset.get("state") != "uploaded":
        return False, f"state={asset.get('state')}"
    if int(asset.get("size") if asset.get("size") is not None else -1) != int(nbytes):
        return False, "大きさが違う"
    dg = asset.get("digest")
    if dg:
        if str(dg).lower() != f"sha256:{sha}":
            return False, "digest（SHA-256）が違う"
        return True, "大きさ・SHA-256 一致"
    return True, "大きさ一致（GitHub が digest を返さない）"


def put(store, local_path: str, sha: str, taken: Set[str], log: Callable[[str], None],
        sleep: Optional[Callable[[float], None]] = None) -> dict:
    """
    local_path を上げて、一覧で照合する。名前は local_path のファイル名（空いていなければずらす）。
    上げ損ねて名前だけ埋まった（途中で切れた等）アセットは**消さずに**残し、別の名前で上げ直す。

    taken は置き場にある名前（実行の始めに一覧から作り、上げるたびに足す）。同じタグへ同時に書く
    実行は無い（ワークフローの concurrency）ので、上げる前に一覧を引き直さない（API の回数を節約する）。
    """
    nbytes = os.path.getsize(local_path)
    base = os.path.basename(local_path)
    folder = os.path.dirname(local_path)
    broken: List[dict] = []
    name = unique_name(base, taken)
    path = os.path.join(folder, name)
    if path != local_path:
        os.replace(local_path, path)
    note = ""
    for attempt in range(1, UPLOAD_TRIES + 1):
        if not store.is_draft():
            raise PublishedError(f"{store.tag} が下書きでない。上げずに止める")
        ok, err = store.upload(path)
        current = store.assets()
        taken.update(current)
        good, note = verify_asset(current.get(name), nbytes, sha)
        if good:
            taken.add(name)
            return {"name": name, "assetId": current[name].get("id"), "verify": note, "broken": broken}
        gh_err = err.strip().splitlines()[-1][:120] if (not ok and err.strip()) else ""
        log(f"  [upload] {name}: 照合できない（{attempt}/{UPLOAD_TRIES}）: {note}"
            f"{' / gh: ' + gh_err if gh_err else ''}")
        if name in current:
            # 名前は埋まったが中身が合わない。消さずに残し、別の名前で上げ直す
            broken.append({"name": name, "why": note})
            taken.add(name)
            new = unique_name(base, taken)
            new_path = os.path.join(folder, new)
            os.replace(path, new_path)
            name, path = new, new_path
        if attempt < UPLOAD_TRIES:
            (sleep or time.sleep)(10 * attempt)
    raise ArchiveError(f"{base} を {UPLOAD_TRIES}回上げても照合できなかった: {note}")


# --------------------------------------------------------------------------- #
# 記録
# --------------------------------------------------------------------------- #

def load_records(store, workdir: str, log: Callable[[str], None]) -> dict:
    """
    Release にある manifest__*.json を全部読む。
    {"tars": [tar の記録], "unchanged": [...], "referenced": {tar の名前}, "manifests": 件数}
    """
    tars: List[dict] = []
    unchanged: List[dict] = []
    referenced: Set[str] = set()
    n = 0
    for name, a in sorted(store.assets().items()):
        if not (name.startswith(MANIFEST_PREFIX) and name.endswith(".json")):
            continue
        if a.get("state") != "uploaded":
            log(f"[記録] {name} は上げ終わっていない（state={a.get('state')}）。読まない")
            continue
        path = os.path.join(workdir, name)
        store.download(a, path)
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh)
        os.remove(path)
        n += 1
        for t in list(m.get("tars") or []) + list(m.get("adopted") or []):
            tars.append(t)
            referenced.add(t["name"])
        unchanged.extend(m.get("unchanged") or [])
    return {"tars": tars, "unchanged": unchanged, "referenced": referenced, "manifests": n}


def done_sets(records: dict) -> Tuple[Set[Tuple[str, str, int]], Set[Tuple[str, str]]]:
    """(Key・更新日時・大きさ の集合, Key・SHA-256 の集合)。"""
    meta: Set[Tuple[str, str, int]] = set()
    sha: Set[Tuple[str, str]] = set()
    for t in records["tars"]:
        for m in t.get("members") or []:
            meta.add(meta_key(m["key"], m.get("lastModified"), m.get("listedSize")))
            sha.add((str(m["key"]), str(m["sha256"])))
    for u in records["unchanged"]:
        meta.add(meta_key(u["key"], u.get("lastModified"), u.get("listedSize")))
        sha.add((str(u["key"]), str(u["sha256"])))
    return meta, sha


def adopt_orphans(store, records: dict, workdir: str, log: Callable[[str], None]) -> Tuple[List[dict], List[dict]]:
    """
    記録（manifest__*.json）に載っていない tar（前の実行が記録を上げる前に止まった）を落として、
    中の MANIFEST.json から記録を作り直す。(作り直した記録, 問題)。何も消さない。
    """
    adopted: List[dict] = []
    problems: List[dict] = []
    for name, a in sorted(store.assets().items()):
        if not name.endswith(".tar") or name in records["referenced"]:
            continue
        if a.get("state") != "uploaded":
            problems.append({"asset": name, "what": f"上げ終わっていない tar（state={a.get('state')}）。使わない"})
            continue
        path = os.path.join(workdir, name)
        try:
            store.download(a, path)
            manifest, files, _ = read_tar(path)
            if manifest is None:
                raise ArchiveError("MANIFEST.json が無い")
            members = list(manifest.get("members") or [])
            bad = [m["arcname"] for m in members
                   if files.get(m["arcname"]) != (int(m["bytes"]), str(m["sha256"]))]
            if bad or set(files) != {m["arcname"] for m in members}:
                raise ArchiveError(f"中身が MANIFEST.json と合わない（{len(bad)}件）")
            rec = {k: manifest.get(k) for k in ("endpoint", "kind", "first", "last")}
            rec.update(name=name, bytes=os.path.getsize(path), sha256=sha256_file(path),
                       members=members, verify="記録の無い tar を読み戻して採用", broken=[])
            adopted.append(rec)
            log(f"[採用] {name}: 記録に無かった tar を読み戻した（中 {len(members)}件）")
        except (ArchiveError, OSError, tarfile.TarError, ValueError, KeyError) as exc:
            problems.append({"asset": name, "what": f"記録の無い tar を読めない: {type(exc).__name__}: {str(exc)[:200]}"})
        finally:
            if os.path.exists(path):
                os.remove(path)
    return adopted, problems


def upload_run_manifest(store, run: dict, workdir: str, taken: Set[str], log: Callable[[str], None]) -> str:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{MANIFEST_PREFIX}{stamp}__run{run.get('runId') or 'local'}-{run.get('attempt') or 1}.json"
    path = os.path.join(workdir, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(run, fh, ensure_ascii=False, indent=1, sort_keys=True)
    up = put(store, path, sha256_file(path), taken, log)
    if os.path.exists(os.path.join(workdir, up["name"])):
        os.remove(os.path.join(workdir, up["name"]))
    return up["name"]


# --------------------------------------------------------------------------- #
# bulk: 一括ファイル
# --------------------------------------------------------------------------- #

def group_key(entry: dict) -> str:
    """束ねる単位: historical（月ごと）/ live（日ごと）/ whole（期間の無いもの）。"""
    kind = entry_kind(entry["key"])
    if kind in ("historical", "live") and period_label(entry["key"]):
        return kind
    return "whole"


def batch_name(endpoint: str, kind: str, entries: Sequence[dict]) -> str:
    s = slug(endpoint)
    labels = sorted(x for x in (period_label(e["key"]) for e in entries) if x)
    if kind == "whole" or not labels:
        return f"{s}__whole__{stamp_of(entries[0].get('lastModified'))}.tar"
    return f"{s}__{kind}__{labels[0]}-{labels[-1]}.tar"


def plan_batches(endpoint: str, entries: Sequence[dict], done_meta: Set[Tuple[str, str, int]],
                 max_bytes: int = MAX_TAR_BYTES) -> Tuple[List[dict], int]:
    """
    まだ保管していない一括ファイルを tar の束に分ける。(束の一覧, 保管済みで飛ばした件数)。
    historical・live・期間の無いもの、それぞれを期間の古い順に並べ、max_bytes を超えるところで切る。
    """
    todo: List[dict] = []
    skipped = 0
    for e in entries:
        if meta_key(e["key"], e.get("lastModified"), e.get("size")) in done_meta:
            skipped += 1
            continue
        todo.append(e)
    groups: Dict[str, List[dict]] = {}
    for e in todo:
        groups.setdefault(group_key(e), []).append(e)
    batches: List[dict] = []
    for kind in sorted(groups):
        items = sorted(groups[kind], key=lambda e: (period_label(e["key"]) or "", e["key"]))
        cur: List[dict] = []
        size = 0
        for e in items:
            n = int(e.get("size") or 0)
            if cur and size + n > max_bytes:
                batches.append({"endpoint": endpoint, "kind": kind, "entries": cur})
                cur, size = [], 0
            cur.append(e)
            size += n
        if cur:
            batches.append({"endpoint": endpoint, "kind": kind, "entries": cur})
    for b in batches:
        b["name"] = batch_name(endpoint, b["kind"], b["entries"])
        b["bytes"] = int(sum(int(e.get("size") or 0) for e in b["entries"]))
    return batches, skipped


def archive_bulk_batch(api, store, batch: dict, done_sha: Set[Tuple[str, str]], taken: Set[str],
                       workdir: str, run: dict, log: Callable[[str], None]) -> Tuple[Optional[dict], List[dict], List[dict]]:
    """1つの束を落として確かめ、tar にして上げる。(tar の記録 or None, 中身が同じだったもの, 問題)。"""
    folder = tempfile.mkdtemp(prefix="batch_", dir=workdir)
    members: List[Tuple[dict, str]] = []
    unchanged: List[dict] = []
    problems: List[dict] = []
    ep = batch["endpoint"]
    try:
        for i, e in enumerate(batch["entries"]):
            key = e["key"]
            if not safe_key(key):
                problems.append({"endpoint": ep, "key": key, "what": "Key に使えない文字がある。保管しない"})
                continue
            local = os.path.join(folder, f"{i:04d}.csv.gz")
            info: dict = {}
            n = 0
            for attempt in range(1, DOWNLOAD_TRIES + 1):
                n = MB.download_bulk(api, key, local, e.get("size"))
                info = inspect_csv_gz(local, MB.bulk_period(key))
                if info["gzipOk"]:
                    break
                log(f"  [check] {key}: 読めない（{info.get('error')}。{attempt}/{DOWNLOAD_TRIES}）。落とし直す")
            if not info.get("gzipOk"):
                problems.append({"endpoint": ep, "key": key, "what": f"{DOWNLOAD_TRIES}回落としても壊れている: {info.get('error')}"})
                os.remove(local)
                continue
            sha = sha256_file(local)
            if (key, sha) in done_sha:
                unchanged.append({"key": key, "lastModified": e.get("lastModified"),
                                  "listedSize": e.get("size"), "sha256": sha})
                os.remove(local)
                continue
            m = {"key": key, "arcname": key, "lastModified": e.get("lastModified"),
                 "listedSize": e.get("size"), "bytes": n, "sha256": sha,
                 "sizeMatchesListing": e.get("size") is None or int(e["size"]) == n}
            m.update(info)
            members.append((m, local))
        if not members:
            return None, unchanged, problems
        name = unique_name(batch_name(ep, batch["kind"], [m for m, _ in members]), taken)
        tar_path = os.path.join(folder, name)
        labels = sorted(x for x in (period_label(m["key"]) for m, _ in members) if x)
        manifest = {"tool": TOOL, "endpoint": ep, "kind": batch["kind"],
                    "first": labels[0] if labels else None, "last": labels[-1] if labels else None,
                    "createdUtc": run["createdUtc"], "runId": run.get("runId"),
                    "members": [m for m, _ in members]}
        build_tar(tar_path, [(m["arcname"], p) for m, p in members], manifest, run["mtime"])
        for _, p in members:
            os.remove(p)
        bad = check_tar(tar_path, [m for m, _ in members])
        if bad:
            raise ArchiveError(f"{name}: 作った tar を読み戻すと記録と合わない: {bad[:3]}")
        sha_tar = sha256_file(tar_path)
        nbytes = os.path.getsize(tar_path)
        up = put(store, tar_path, sha_tar, taken, log)
        rec = {"name": up["name"], "bytes": nbytes, "sha256": sha_tar, "endpoint": ep,
               "kind": batch["kind"], "first": manifest["first"], "last": manifest["last"],
               "members": [m for m, _ in members], "verify": up["verify"], "broken": up["broken"]}
        for m, _ in members:
            done_sha.add((m["key"], m["sha256"]))
        return rec, unchanged, problems
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def describe_members(members: Sequence[dict]) -> str:
    rows = sum(int(m.get("rows") or 0) for m in members)
    oop = sum(int(m.get("outOfPeriod") or 0) for m in members)
    badw = sum(int(m.get("badWidth") or 0) for m in members)
    sizes = sum(1 for m in members if m.get("sizeMatchesListing") is False)
    heads = len({tuple(m.get("header") or []) for m in members})
    return (f"{len(members)}件 / 行 {rows:,} / 見出し {heads}種 / 列数の違う行 {badw:,} / "
            f"期間外の行 {oop:,} / 一覧と大きさが違う {sizes}件")


# --------------------------------------------------------------------------- #
# api: 一括ファイルの無い種別
# --------------------------------------------------------------------------- #

def find_floor(api, path: str, param: str) -> Tuple[dt.date, str]:
    """
    (引き始める最古の日, 根拠)。API_FLOOR_PROBE を叩き、契約の範囲の外なら HTTP 400 の
    covers the following dates が言う日、範囲の内なら API_FLOOR_PROBE そのもの。
    """
    try:
        data = api.get(path, {param: API_FLOOR_PROBE.isoformat()})
    except JQuantsError as exc:
        m = _COVERS.search(str(exc))
        if m:
            return dt.date.fromisoformat(m.group(1)), "契約の範囲の外（HTTP 400 covers）"
        raise
    n = len((data or {}).get("data") or [])
    return API_FLOOR_PROBE, f"{API_FLOOR_PROBE} も範囲の内（HTTP 200・{n}行）"


def weekdays(start: dt.date, end: dt.date) -> List[dt.date]:
    out = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def api_arcname(endpoint: str, day: dt.date) -> str:
    s = slug(endpoint)
    return f"api/{s}/{day:%Y}/{s}_{day:%Y%m%d}.json.gz"


def fetch_api_day(api, path: str, param: str, date_col: str, day: dt.date) -> Tuple[bytes, dict]:
    """その日の全ページを引き、data をそのまま gzip の JSON にする。(バイト列, 数えたもの)。"""
    rows: List[dict] = []
    pages = 0
    for page in api.pages(path, {param: day.isoformat()}):
        pages += 1
        rows.extend(page.get("data") or [])
    doc = {"endpoint": path, "params": {param: day.isoformat()}, "pages": pages,
           "rows": len(rows), "data": rows}
    raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    info = {"rows": len(rows), "pages": pages, "dateCol": date_col,
            "otherDateRows": sum(1 for r in rows if _norm_date(r.get(date_col)) != day.isoformat()),
            "codes": len({str(r.get("Code")) for r in rows if r.get("Code") is not None})}
    return gzip.compress(raw, compresslevel=9, mtime=0), info


def flush_api_tar(store, endpoint: str, members: List[Tuple[dict, str]], folder: str, taken: Set[str],
                  run: dict, log: Callable[[str], None]) -> dict:
    """folder（この束だけの作業場所）にある日ごとのファイルを tar にして上げる。folder は最後に消す。"""
    days = sorted(m["day"] for m, _ in members)
    name = unique_name(f"{slug(endpoint)}__api__{days[0].replace('-', '')}-{days[-1].replace('-', '')}.tar", taken)
    tar_path = os.path.join(folder, name)
    manifest = {"tool": TOOL, "endpoint": endpoint, "kind": "api", "first": days[0], "last": days[-1],
                "createdUtc": run["createdUtc"], "runId": run.get("runId"),
                "members": [m for m, _ in members]}
    try:
        build_tar(tar_path, [(m["arcname"], p) for m, p in members], manifest, run["mtime"])
        bad = check_tar(tar_path, [m for m, _ in members], gzip_check=True)
        if bad:
            raise ArchiveError(f"{name}: 作った tar を読み戻すと記録と合わない: {bad[:3]}")
        sha_tar = sha256_file(tar_path)
        nbytes = os.path.getsize(tar_path)
        up = put(store, tar_path, sha_tar, taken, log)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    rows = sum(int(m["rows"]) for m, _ in members)
    other = sum(int(m["otherDateRows"]) for m, _ in members)
    log(f"  [tar] {up['name']}: {len(members)}日 / 行 {rows:,} / 日付が引いた日と違う行 {other:,} / "
        f"{nbytes / 1e6:.1f}MB / {up['verify']}")
    return {"name": up["name"], "bytes": nbytes, "sha256": sha_tar, "endpoint": endpoint, "kind": "api",
            "first": days[0], "last": days[-1], "members": [m for m, _ in members],
            "verify": up["verify"], "broken": up["broken"]}


# --------------------------------------------------------------------------- #
# 実行
# --------------------------------------------------------------------------- #

def _log(msg: str) -> None:
    print(msg, flush=True)


def new_run(mode: str, tag: str, dry_run: bool) -> dict:
    now = dt.datetime.now(dt.timezone.utc)
    return {"tool": TOOL, "mode": mode, "tag": tag, "dryRun": dry_run,
            "createdUtc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "mtime": int(now.timestamp()),
            "runId": os.environ.get("GITHUB_RUN_ID") or None,
            "attempt": os.environ.get("GITHUB_RUN_ATTEMPT") or None,
            "tars": [], "unchanged": [], "adopted": [], "problems": [], "listing": {}, "stopped": None}


def prepare(store, run: dict, workdir: str, dry_run: bool, log: Callable[[str], None]) -> Tuple[dict, Set[str]]:
    """置き場を用意し（dry_run なら作らない）、記録を読み、記録の無い tar を採用する。(記録, 使用中の名前)。"""
    if dry_run:
        if store.release() is None:
            log(f"[置き場] {store.tag} はまだ無い（dry run なので作らない）")
            return {"tars": [], "unchanged": [], "referenced": set(), "manifests": 0}, set()
        if not store.is_draft():
            raise PublishedError(f"{store.tag} が下書きでない")
    else:
        store.ensure_draft()
    records = load_records(store, workdir, log)
    assets = store.assets()
    log(f"[置き場] {store.tag}（下書き）: アセット {len(assets)}個 / 記録 {records['manifests']}件 / "
        f"記録にある tar {len(records['referenced'])}個")
    if not dry_run:
        adopted, probs = adopt_orphans(store, records, workdir, log)
        run["adopted"].extend(adopted)
        run["problems"].extend(probs)
        records["tars"].extend(adopted)
        records["referenced"].update(a["name"] for a in adopted)
    return records, set(assets)


def run_bulk(api, store, endpoints: Sequence[str], workdir: str, deadline: float, dry_run: bool,
             log: Callable[[str], None] = _log, clock: Callable[[], float] = time.monotonic) -> dict:
    run = new_run("bulk", store.tag, dry_run)
    records, taken = prepare(store, run, workdir, dry_run, log)
    done_meta, done_sha = done_sets(records)
    try:
        _bulk_loop(api, store, endpoints, workdir, deadline, dry_run, log, clock, run, taken, done_meta, done_sha)
    except PublishedError:
        raise
    except ArchiveError as exc:
        # 上げ終えた分の記録は残す（finish が上げる）。続きは次の実行で
        run["problems"].append({"what": f"止めた: {str(exc)[:300]}"})
        run["stopped"] = f"止めた: {str(exc)[:200]}"
        log(f"[stop] {str(exc)[:300]}")
    return finish(store, run, workdir, taken, dry_run, log)


def _bulk_loop(api, store, endpoints, workdir, deadline, dry_run, log, clock, run, taken, done_meta, done_sha) -> None:
    failures = 0
    for ep in endpoints:
        if run["stopped"]:
            break
        try:
            entries = MB.list_bulk(api, ep)
        except JQuantsError as exc:
            run["problems"].append({"endpoint": ep, "what": f"一覧を引けない: {api.redact(str(exc))[:200]}"})
            log(f"[{ep}] 一覧を引けない: {type(exc).__name__}")
            continue
        labels = sorted(x for x in (period_label(e["key"]) for e in entries) if x)
        run["listing"][ep] = {"files": len(entries), "bytes": int(sum(int(e.get("size") or 0) for e in entries)),
                              "first": labels[0] if labels else None, "last": labels[-1] if labels else None,
                              "noPeriod": sum(1 for e in entries if period_label(e["key"]) is None),
                              # そのとき J-Quants が配っていた一覧そのもの（Key・更新日時・大きさ）
                              "entries": [{"key": e["key"], "lastModified": e.get("lastModified"),
                                           "size": e.get("size")} for e in entries]}
        batches, skipped = plan_batches(ep, entries, done_meta)
        log(f"[{ep}] 一覧 {len(entries)}件（{run['listing'][ep]['first']}〜{run['listing'][ep]['last']}、"
            f"{run['listing'][ep]['bytes'] / 1e6:.1f}MB）/ 保管済み {skipped}件 / これから {len(batches)}束")
        for b in batches:
            if dry_run:
                log(f"  [plan] {b['name']}: {len(b['entries'])}件 {b['bytes'] / 1e6:.1f}MB")
                continue
            if clock() > deadline:
                run["stopped"] = "時間切れ。続きは次の実行で（保管済みは飛ばす）"
                break
            if len(taken) + 2 > MAX_ASSETS:
                run["stopped"] = f"アセットが {len(taken)}個で上限 {MAX_ASSETS} に近い。別のタグに分ける"
                break
            try:
                rec, unchanged, probs = archive_bulk_batch(api, store, b, done_sha, taken, workdir, run, log)
            except JQuantsError as exc:
                failures += 1
                run["problems"].append({"endpoint": ep, "batch": b["name"],
                                        "what": f"落とせない: {api.redact(str(exc))[:200]}"})
                log(f"  [problem] {b['name']}: 落とせない（{type(exc).__name__}）。この束は次の実行で")
                if failures >= 3:
                    run["stopped"] = "J-Quants から落とせない束が続いた"
                    break
                continue
            failures = 0
            run["unchanged"].extend(unchanged)
            run["problems"].extend(probs)
            if rec is not None:
                run["tars"].append(rec)
                log(f"  [tar] {rec['name']}: {describe_members(rec['members'])} / "
                    f"{rec['bytes'] / 1e6:.1f}MB / {rec['verify']}")
            if unchanged:
                log(f"  [same] {b['name']}: 更新日時だけ変わり中身が保管済みと同じ {len(unchanged)}件（入れない）")
            for p in probs:
                log(f"  [problem] {p.get('key')}: {p['what']}")


def run_api(api, store, endpoints: Sequence[str], start: Optional[dt.date], end: Optional[dt.date],
            workdir: str, deadline: float, dry_run: bool, log: Callable[[str], None] = _log,
            clock: Callable[[], float] = time.monotonic, today: Optional[dt.date] = None,
            before_bulk: bool = False) -> dict:
    """
    平日ごとに API を引いて保管する。before_bulk なら、種別ごとに「一括ファイルの最初の月の前日」で
    打ち切る（一括ファイルより前の期間だけを保管する。end は使わない）。
    """
    run = new_run("api", store.tag, dry_run)
    records, taken = prepare(store, run, workdir, dry_run, log)
    done_meta, _ = done_sets(records)
    done_keys = {k for k, _, _ in done_meta}
    last = end or ((today or dt.datetime.now(JST).date()) - dt.timedelta(days=1))
    try:
        _api_loop(api, store, endpoints, start, last, workdir, deadline, dry_run, log, clock, run, taken,
                  done_keys, before_bulk)
    except PublishedError:
        raise
    except ArchiveError as exc:
        run["problems"].append({"what": f"止めた: {str(exc)[:300]}"})
        run["stopped"] = f"止めた: {str(exc)[:200]}"
        log(f"[stop] {str(exc)[:300]}")
    return finish(store, run, workdir, taken, dry_run, log)


def bulk_first_day(api, endpoint: str) -> Optional[dt.date]:
    """一括ファイルの最初の月の1日。一括ファイルが無ければ None。"""
    labels = sorted(x for x in (period_label(e["key"]) for e in MB.list_bulk(api, endpoint)) if x)
    return dt.date(int(labels[0][:4]), int(labels[0][4:6]), 1) if labels else None


def _api_loop(api, store, endpoints, start, last, workdir, deadline, dry_run, log, clock, run, taken, done_keys,
              before_bulk: bool = False) -> None:
    for ep in endpoints:
        if run["stopped"]:
            break
        param, date_col = API_SPECS[ep]
        try:
            floor, how = find_floor(api, ep, param)
            ep_last = last
            if before_bulk:
                b = bulk_first_day(api, ep)
                if b is None:
                    run["problems"].append({"endpoint": ep, "what": "一括ファイルが無いので「一括より前」を決められない"})
                    log(f"[{ep}] 一括ファイルが無いので飛ばす（before-bulk）")
                    continue
                ep_last = b - dt.timedelta(days=1)
        except JQuantsError as exc:
            run["problems"].append({"endpoint": ep, "what": f"範囲を確かめられない: {api.redact(str(exc))[:200]}"})
            log(f"[{ep}] 範囲を確かめられない: {type(exc).__name__}")
            continue
        first = max(floor, start) if start else floor
        days = weekdays(first, ep_last)
        todo = [d for d in days if api_arcname(ep, d) not in done_keys]
        run["listing"][ep] = {"floor": floor.isoformat(), "floorHow": how, "from": first.isoformat(),
                              "to": ep_last.isoformat(), "beforeBulk": before_bulk,
                              "weekdays": len(days), "done": len(days) - len(todo)}
        log(f"[{ep}] 最古 {floor}（{how}）/ 対象 {first}〜{ep_last}{'（一括より前）' if before_bulk else ''} の平日 {len(days)}日 / "
            f"保管済み {len(days) - len(todo)}日 / これから {len(todo)}日")
        if dry_run:
            continue
        members: List[Tuple[dict, str]] = []
        folder: Optional[str] = None
        errors = 0
        for d in todo:
            if members and len(members) >= API_DAYS_PER_TAR:
                run["tars"].append(flush_api_tar(store, ep, members, folder, taken, run, log))
                members, folder = [], None
            if clock() > deadline:
                run["stopped"] = "時間切れ。続きは次の実行で（保管済みの日は飛ばす）"
                break
            if len(taken) + 2 > MAX_ASSETS:
                run["stopped"] = f"アセットが {len(taken)}個で上限 {MAX_ASSETS} に近い。別のタグに分ける"
                break
            try:
                gz, info = fetch_api_day(api, ep, param, date_col, d)
            except JQuantsError as exc:
                errors += 1
                run["problems"].append({"endpoint": ep, "day": d.isoformat(),
                                        "what": f"引けない: {api.redact(str(exc))[:160]}"})
                log(f"  [problem] {d}: 引けない（{type(exc).__name__}。{errors}/{API_MAX_DAY_ERRORS}）")
                if errors > API_MAX_DAY_ERRORS:
                    log(f"[{ep}] 失敗が多いので打ち切る")
                    break
                continue
            arc = api_arcname(ep, d)
            if folder is None:
                folder = tempfile.mkdtemp(prefix="api_", dir=workdir)
            local = os.path.join(folder, f"{len(members):04d}.json.gz")
            with open(local, "wb") as fh:
                fh.write(gz)
            m = {"key": arc, "arcname": arc, "lastModified": None, "listedSize": None, "day": d.isoformat(),
                 "bytes": len(gz), "sha256": hashlib.sha256(gz).hexdigest()}
            m.update(info)
            members.append((m, local))
        if members:
            run["tars"].append(flush_api_tar(store, ep, members, folder, taken, run, log))
        elif folder is not None:
            shutil.rmtree(folder, ignore_errors=True)


def finish(store, run: dict, workdir: str, taken: Set[str], dry_run: bool, log: Callable[[str], None]) -> dict:
    """実行の記録を上げる（何か保管したときだけ）。"""
    run["counts"] = {"tars": len(run["tars"]),
                     "files": sum(len(t["members"]) for t in run["tars"]),
                     "bytes": sum(int(t["bytes"]) for t in run["tars"]),
                     "unchanged": len(run["unchanged"]), "adopted": len(run["adopted"]),
                     "problems": len(run["problems"])}
    if not dry_run and (run["tars"] or run["unchanged"] or run["adopted"]):
        run["manifestAsset"] = upload_run_manifest(store, run, workdir, taken, log)
        log(f"[記録] {run['manifestAsset']} を上げた")
    c = run["counts"]
    log(f"[done] tar {c['tars']}個 / ファイル {c['files']}件 / {c['bytes'] / 1e9:.2f}GB / "
        f"中身が同じで飛ばした {c['unchanged']}件 / 採用 {c['adopted']}個 / 問題 {c['problems']}件"
        f"{' / 止めた理由: ' + run['stopped'] if run['stopped'] else ''}")
    return run


def run_verify(store, workdir: str, log: Callable[[str], None] = _log, api=None,
               endpoints: Sequence[str] = ()) -> dict:
    """保管した tar を全部落として照合する。api と endpoints があれば一覧とも突き合わせる。"""
    out: dict = {"tool": TOOL, "mode": "verify", "tag": store.tag, "tarsOk": 0, "tarsBad": 0,
                 "files": 0, "bytes": 0, "problems": [], "coverage": {}, "missing": {}}
    if store.release() is None:
        out["problems"].append({"what": f"{store.tag} が無い"})
        log(f"[verify] {store.tag} が無い")
        return out
    if not store.is_draft():
        raise PublishedError(f"{store.tag} が下書きでない")
    records = load_records(store, workdir, log)
    assets = store.assets()
    tars = records["tars"]
    orphans = [n for n in assets if n.endswith(".tar") and n not in records["referenced"]]
    if orphans:
        out["problems"].append({"what": f"記録に無い tar が {len(orphans)}個（次の保管の実行で採用される）"})
    for t in tars:
        a = assets.get(t["name"])
        if a is None or a.get("state") != "uploaded":
            out["tarsBad"] += 1
            out["problems"].append({"asset": t["name"], "what": "記録にあるのに置き場に無い（か上げ終わっていない）"})
            continue
        path = os.path.join(workdir, t["name"])
        try:
            store.download(a, path)
            bad: List[str] = []
            if os.path.getsize(path) != int(t["bytes"]) or sha256_file(path) != t["sha256"]:
                bad.append("tar の大きさか SHA-256 が記録と違う")
            bad += check_tar(path, t["members"], gzip_check=True)
        except (ArchiveError, OSError, tarfile.TarError, ValueError) as exc:
            bad = [f"読めない: {type(exc).__name__}"]
        finally:
            if os.path.exists(path):
                os.remove(path)
        if bad:
            out["tarsBad"] += 1
            out["problems"].append({"asset": t["name"], "what": "; ".join(bad[:5])})
            log(f"  [NG] {t['name']}: {bad[0]}")
            continue
        out["tarsOk"] += 1
        out["files"] += len(t["members"])
        out["bytes"] += int(t["bytes"])
        cov = out["coverage"].setdefault(t["endpoint"], {"historical": set(), "live": set(), "api": set(), "whole": 0})
        for m in t["members"]:
            kind = t.get("kind") or "whole"
            lab = m.get("day") if kind == "api" else period_label(m["key"])
            if kind in ("historical", "live", "api") and lab:
                cov[kind].add(lab)
            else:
                cov["whole"] += 1
    for ep, cov in sorted(out["coverage"].items()):
        hist = sorted(cov["historical"])
        gaps = []
        if hist:
            y, mth = int(hist[0][:4]), int(hist[0][4:6])
            while f"{y:04d}{mth:02d}" <= hist[-1]:
                if f"{y:04d}{mth:02d}" not in cov["historical"]:
                    gaps.append(f"{y:04d}{mth:02d}")
                y, mth = (y + 1, 1) if mth == 12 else (y, mth + 1)
        api_days = sorted(cov["api"])
        out["coverage"][ep] = {"historicalFirst": hist[0] if hist else None, "historicalLast": hist[-1] if hist else None,
                               "historicalMonths": len(hist), "monthGaps": gaps, "liveDays": len(cov["live"]),
                               "apiFirst": api_days[0] if api_days else None,
                               "apiLast": api_days[-1] if api_days else None, "apiDays": len(api_days),
                               "whole": cov["whole"]}
        c = out["coverage"][ep]
        log(f"[{ep}] 月ごと {c['historicalMonths']}か月（{c['historicalFirst']}〜{c['historicalLast']}、"
            f"抜け {len(gaps)}か月）/ 日ごと {c['liveDays']}日 / API {c['apiDays']}日 / 期間なし {c['whole']}件")
    if api is not None:
        done_meta, done_sha = done_sets(records)
        done_key_size = {(k, s) for k, _, s in done_meta}
        for ep in endpoints:
            try:
                entries = MB.list_bulk(api, ep)
            except JQuantsError as exc:
                out["problems"].append({"endpoint": ep, "what": f"一覧を引けない: {api.redact(str(exc))[:200]}"})
                continue
            miss = [e["key"] for e in entries
                    if meta_key(e["key"], e.get("lastModified"), e.get("size")) not in done_meta
                    and (e["key"], -1 if e.get("size") is None else int(e["size"])) not in done_key_size]
            out["missing"][ep] = {"listed": len(entries), "missing": len(miss), "examples": miss[:3]}
            log(f"[{ep}] 一覧 {len(entries)}件のうち、保管に無いもの {len(miss)}件")
    log(f"[verify] tar 照合 OK {out['tarsOk']}個 / NG {out['tarsBad']}個 / ファイル {out['files']}件 / "
        f"{out['bytes'] / 1e9:.2f}GB / 問題 {len(out['problems'])}件")
    return out


def probe_dates(first_label: Optional[str], floor: dt.date) -> List[dt.date]:
    """
    一括ファイルの最初の月より前を、四半期ごと（3・6・9・12月の15日の前後の平日）と直前の月で拾う。
    一括ファイルが無ければ floor から1年ぶん。
    """
    end = (dt.date(int(first_label[:4]), int(first_label[4:6]), 1) - dt.timedelta(days=1)
           if first_label else floor + dt.timedelta(days=365))
    out: List[dt.date] = []
    y, m = floor.year, floor.month
    while dt.date(y, m, 1) <= end:
        d = dt.date(y, m, 15)
        while d.weekday() >= 5:
            d += dt.timedelta(days=1)
        if floor <= d <= end and (m % 3 == 0 or (y, m) == (end.year, end.month)):
            out.append(d)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def run_probe(api, endpoints: Sequence[str], floor: dt.date, log: Callable[[str], None] = _log) -> dict:
    """
    一括ファイルより前の期間が API にあるかを数える（何も保存しない。行数だけ）。
    対照として、一括ファイルの最初の月の15日前後も引く（そこで 0行なら引き方が違うので結果を信じない）。
    """
    out: dict = {"tool": TOOL, "mode": "probe", "floor": floor.isoformat(), "endpoints": {}}
    for ep in endpoints:
        rec: dict = {}
        out["endpoints"][ep] = rec
        try:
            entries = MB.list_bulk(api, ep)
        except JQuantsError as exc:
            entries = []
            rec["listError"] = type(exc).__name__
        labels = sorted(x for x in (period_label(e["key"]) for e in entries) if x)
        first = labels[0] if labels else None
        rec["bulkFirst"] = first
        if ep in API_UNDATED_BULK:
            col = API_UNDATED_BULK[ep]
            try:
                rows = [r for page in api.pages(ep, {}) for r in (page.get("data") or [])]
                cut = f"{first[:4]}-{first[4:6]}-01" if first else None
                before = [r for r in rows if cut and _norm_date(r.get(col)) < cut]
                dates = sorted(_norm_date(r.get(col)) for r in before)
                rec.update(rows=len(rows), beforeBulk=len(before), beforeFirst=dates[0] if dates else None,
                           earliest=min((_norm_date(r.get(col)) for r in rows), default=None))
            except JQuantsError as exc:
                rec["error"] = f"{type(exc).__name__}: {api.redact(str(exc))[:160]}"
            log(f"[{ep}] 一括の最初 {first} / 引数なしで {rec.get('rows')}行（最古 {rec.get('earliest')}）/ "
                f"一括より前の行 {rec.get('beforeBulk')}{' / ' + rec['error'] if 'error' in rec else ''}")
            continue
        if ep not in API_DATED_BULK:
            rec["skipped"] = "日付で引く形を知らない"
            log(f"[{ep}] 飛ばす（日付で引く形を知らない）")
            continue
        param, _ = API_DATED_BULK[ep]
        days = probe_dates(first, floor)
        control = None
        if first:
            control = dt.date(int(first[:4]), int(first[4:6]), 15)
            while control.weekday() >= 5:
                control += dt.timedelta(days=1)
        hits: List[str] = []
        counts: Dict[str, object] = {}
        for d in days + ([control] if control else []):
            try:
                data = api.get(ep, {param: d.isoformat()})
                n = len(data.get("data") or [])
                counts[d.isoformat()] = n if not data.get("pagination_key") else f"{n}+"
                if n and d != control:
                    hits.append(d.isoformat())
            except JQuantsError as exc:
                counts[d.isoformat()] = f"error {type(exc).__name__}"
        rec.update(probed=len(days), withRows=len(hits), firstWithRows=hits[0] if hits else None,
                   control=None if control is None else {"date": control.isoformat(),
                                                         "rows": counts.get(control.isoformat())},
                   counts=counts)
        log(f"[{ep}] 一括の最初 {first} / それより前 {len(days)}日を引いて行のあった日 {len(hits)}"
            f"{'（最初 ' + hits[0] + '）' if hits else ''} / 対照 {control} {rec['control']['rows'] if control else '-'}行")
    return out


def parse_date(s: str) -> Optional[dt.date]:
    return dt.date.fromisoformat(s) if s else None


def main(argv: Optional[List[str]] = None, api=None, store=None) -> int:
    ap = argparse.ArgumentParser(description="J-Quants のデータを手を加えずに下書きの Release に保管する")
    ap.add_argument("mode", choices=["bulk", "api", "verify", "probe"])
    ap.add_argument("--endpoints", default="", help="対象（スペース区切り）。空なら既定の一覧")
    ap.add_argument("--tag", default="", help="置き場のタグ（既定 jq-archive / jq-archive-api）")
    ap.add_argument("--verify-target", choices=["bulk", "api"], default="bulk")
    ap.add_argument("--start", default="", help="api: 引き始める日（既定は契約の範囲の最古）")
    ap.add_argument("--end", default="", help="api: 引き終える日（既定は昨日）。before-bulk なら種別ごとに一括ファイルの最初の月の前日")
    ap.add_argument("--max-minutes", type=float, default=300.0, help="新しい束を始めるのをやめる分数")
    ap.add_argument("--dry-run", action="store_true", help="何を保管するかを数えるだけ（落とさない・上げない）")
    ap.add_argument("--against-listing", action="store_true", help="verify: いまの一括ファイルの一覧と突き合わせる")
    ap.add_argument("--workdir", default="")
    ap.add_argument("--summary-json", default="")
    ap.add_argument("--repo", default=os.environ.get("GH_REPO", ""))
    args = ap.parse_args(argv)

    if args.mode == "probe":
        eps = args.endpoints.split() or [e for e in BULK_ENDPOINTS if e in API_DATED_BULK or e in API_UNDATED_BULK]
        for ep in eps:
            slug(ep)
        api = api or MB.Api(resolve_api_key())
        floor, how = find_floor(api, "/equities/bars/daily", "date")
        print(f"[probe] 契約の範囲の最古 {floor}（{how}）", flush=True)
        out = run_probe(api, eps, floor)
        if args.summary_json:
            with open(args.summary_json, "w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, indent=1)
        return 0
    target = args.verify_target if args.mode == "verify" else args.mode
    tag = args.tag or DEFAULT_TAGS[target]
    if target == "bulk":
        endpoints = args.endpoints.split() or list(BULK_ENDPOINTS)
        for ep in endpoints:
            slug(ep)
    else:
        endpoints = args.endpoints.split() or list(API_ENDPOINTS)
        unknown = [ep for ep in endpoints if ep not in API_SPECS]
        if unknown:
            ap.error(f"api で扱えない種別: {unknown}（扱えるのは {sorted(API_SPECS)}）")
    workdir = args.workdir or tempfile.mkdtemp(prefix="jq_archive_")
    os.makedirs(workdir, exist_ok=True)
    deadline = time.monotonic() + args.max_minutes * 60
    store = store or GhStore(args.repo, tag)
    try:
        if args.mode == "verify":
            if args.against_listing and target == "bulk":
                api = api or MB.Api(resolve_api_key())
            out = run_verify(store, workdir, api=api if args.against_listing else None,
                             endpoints=endpoints if args.against_listing and target == "bulk" else ())
            code = 1 if (out["tarsBad"] or out["problems"]
                         or any(v["missing"] for v in out["missing"].values())) else 0
        else:
            api = api or MB.Api(resolve_api_key())
            if args.mode == "bulk":
                out = run_bulk(api, store, endpoints, workdir, deadline, args.dry_run)
            else:
                before = args.end == "before-bulk"
                out = run_api(api, store, endpoints, parse_date(args.start), None if before else parse_date(args.end),
                              workdir, deadline, args.dry_run, before_bulk=before)
            code = 1 if out["problems"] else 0
    except PublishedError as exc:
        print(f"::error title=置き場が公開になっている::{exc}", flush=True)
        return 3
    except ArchiveError as exc:
        print(f"::error title=保管を止めた::{str(exc)[:300]}", flush=True)
        return 1
    if args.summary_json:
        with open(args.summary_json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1, default=sorted)
    return code


if __name__ == "__main__":
    sys.exit(main())
