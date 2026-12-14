#!/usr/bin/env python3
"""
J-Quants の適時開示（TDnet）の3本と日経225オプションが、いまの契約で引けるか・どれくらいの量かを数える。

なぜ要るか
--------
運用者の依頼（2026-12-14）「このモデルに使う使わないに関係なく、すべてのエンドポイントで
取得できるデータは保存したい」。保管（docs/JQ_ARCHIVE.md）は
一括ファイル18種類・EDINET 由来の3本・分足まで済んでいる。ところが公式クライアント（v2）には、
まだ一度も叩いていない次の4本がある（research/probe_endpoints.py の拾い方では拾えなかった）。

  /td/bulk                              過去5年の適時開示の一覧（CSV.gz）の署名付き URL
  /td/list                              日付か銘柄で引く適時開示の一覧
  /td/files                             開示番号ごとの PDF・サマリーの PDF・XBRL の署名付き URL
  /derivatives/bars/daily/options/225   日経225オプションの四本値（v1 の /option/index_option）

保存する範囲（一覧だけか、PDF・XBRL まで落とすか）を運用者が決める材料を集める。

やること（何も保存しない）
----------------------
1. /td/bulk の一覧を落として、行数・期間・年ごとの件数・区分の数を数える
2. /td/list を一覧の最後の日と、5年より前の日で引き、行数を数える
3. 一覧から年ごとに数件を選んで /td/files を引き、ファイルを落として大きさを測る（測ったら消す）。
   その平均から、全部を落としたときの大きさを見積もる
4. 日経225オプションと、保管済みのオプション全体（/derivatives/bars/daily/options）を同じ日で引き、
   225 の行が全体にそろっているか（同じ値か）を数える。古い日も引けるか試す
5. 決算発表の予定（/equities/earnings-calendar）が先の予定だけを返すのかを見る
6. 前場の四本値（/equities/bars/daily/am。その日の分だけを返す）が、保管済みの日足の前場の列
   （MO〜MVa）と同じかを、同じ日で突き合わせる

秘密と公開の扱い
--------------
リポジトリは公開で、Actions のログも公開される。**件数・期間・大きさ・列名・区分の数だけを出す。**
署名付き URL・開示番号・銘柄コード・会社名・表題は出さない（引数も例外の文も出さない）。
鍵は J-Quants にだけ送る（署名付き URL の先には送らない）。

  python3 research/probe_td.py [--per-year N] [--summary-json PATH]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import http.client
import json
import os
import random
import re
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

from jquants_data_fetcher import API_BASE, USER_AGENT, resolve_api_key  # noqa: E402

TD_BULK = "/td/bulk"
TD_LIST = "/td/list"
TD_FILES = "/td/files"
OPT = "/derivatives/bars/daily/options"
OPT225 = "/derivatives/bars/daily/options/225"
ECAL = "/equities/earnings-calendar"
AM = "/equities/bars/daily/am"
DAILY = "/equities/bars/daily"
#: 前場の四本値の列（/equities/bars/daily/am と日足の一括ファイルの両方にある名前）
AM_COLS = ("MO", "MH", "ML", "MC", "MVo", "MVa")

#: 一覧の列（公式クライアント v2 の TD_LIST_COLUMNS_V2）。名前と表題は数えるだけで出さない
DATE_COL, CODE_COL, NO_COL = "DiscDate", "Code", "DiscNo"
STATUS_COL, REV_COL, ITEMS_COL, DOCS_COL = "DiscStatus", "RevNo", "DiscItems", "Docs"
#: /td/files の docs の文字（公式クライアントの説明: g/s/x → pdf/summaryPdf/xbrl）
DOC_LETTERS = "gsx"

PAUSE = 0.6
WAITS_429 = (65, 125, 185)
WAITS_5XX = (5, 15, 45)
CHUNK = 1 << 20
MAX_PAGES = 400
#: 大きさを測るために /td/files を引く開示の数（年ごと）
PER_YEAR = 12
#: 区分（公開項目コード）の上位をいくつ出すか
TOP_ITEMS = 25
#: 日経225オプションの古い日（一括ファイルの最初の月 2008-05 と、それより前）
OPT225_OLD_DAYS = ("2008-05-15", "2007-06-15", "2005-06-15")


# --------------------------------------------------------------------------- #
# HTTP（引数はログに出さない）
# --------------------------------------------------------------------------- #

class Client:
    """
    J-Quants の GET。出すのは path と HTTP の状態だけ（開示番号などの引数は出さない）。
    429 と 5xx・通信の失敗は待って取り直す。
    """

    def __init__(self, key: str, pause: float = PAUSE, sleep: Callable[[float], None] = time.sleep,
                 urlopen: Callable = urllib.request.urlopen) -> None:
        self._key = key
        self.pause = pause
        self.sleep = sleep
        self.urlopen = urlopen
        self.requests = 0

    def redact(self, text: str) -> str:
        if self._key and len(self._key) >= 8:
            text = text.replace(self._key, "[REDACTED]")
        return text

    def get(self, path: str, params: Optional[dict] = None) -> Tuple[int, dict, str]:
        """(HTTP の状態, JSON, 失敗の短い理由)。成功は (200, data, '')。通信の失敗は状態 0。"""
        url = API_BASE + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        rate = server = 0
        while True:
            self.sleep(self.pause)
            self.requests += 1
            req = urllib.request.Request(url, headers={
                "x-api-key": self._key, "User-Agent": USER_AGENT, "Accept": "application/json"})
            try:
                with self.urlopen(req, timeout=120) as res:
                    raw = res.read().decode("utf-8")
                return 200, (json.loads(raw) if raw else {}), ""
            except urllib.error.HTTPError as exc:
                try:
                    body = exc.read().decode("utf-8", "replace")[:400]
                except Exception:                            # noqa: BLE001
                    body = ""
                if exc.code == 429 and rate < len(WAITS_429):
                    w = WAITS_429[rate]
                    rate += 1
                    print(f"  [429] {path}: {w}秒待って取り直す", flush=True)
                    self.sleep(w)
                    continue
                if 500 <= exc.code < 600 and server < len(WAITS_5XX):
                    w = WAITS_5XX[server]
                    server += 1
                    print(f"  [{exc.code}] {path}: {w}秒待って取り直す", flush=True)
                    self.sleep(w)
                    continue
                return exc.code, {}, self.reason(body)
            except (urllib.error.URLError, OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
                if server < len(WAITS_5XX):
                    w = WAITS_5XX[server]
                    server += 1
                    print(f"  [{type(exc).__name__}] {path}: {w}秒待って取り直す", flush=True)
                    self.sleep(w)
                    continue
                return 0, {}, type(exc).__name__

    def reason(self, body: str) -> str:
        """エラー本文の message だけを短く（鍵は消す。URL らしきものは伏せる）。"""
        msg = body
        try:
            obj = json.loads(body)
            if isinstance(obj, dict):
                msg = str(obj.get("message") or obj.get("Message") or obj.get("error") or body)
        except (json.JSONDecodeError, ValueError):
            pass
        msg = re.sub(r"https?://\S+", "<url>", self.redact(msg))
        return re.sub(r"\d{6,}", "<num>", msg)[:160]

    def pages(self, path: str, params: dict) -> Tuple[int, List[dict], List[str], str]:
        """
        pagination_key を最後まで辿って data をつなげる。
        (状態, 行, 応答の項目名（data 以外）, 理由)。途中で失敗したらそこまでの行と状態。
        """
        rows: List[dict] = []
        keys: set = set()
        key: Optional[str] = None
        seen: set = set()
        for _ in range(MAX_PAGES):
            p = dict(params)
            if key:
                p["pagination_key"] = key
            status, data, why = self.get(path, p)
            if status != 200:
                return status, rows, sorted(keys), why
            keys |= {k for k in data if k != "data"}
            rows.extend(r for r in (data.get("data") or []) if isinstance(r, dict))
            key = data.get("pagination_key")
            if not key:
                return 200, rows, sorted(keys), ""
            if key in seen:
                return 200, rows, sorted(keys), "pagination_key が繰り返した"
            seen.add(key)
        return 200, rows, sorted(keys), f"{MAX_PAGES}ページで打ち切った"


def fetch_url(urlopen: Callable, url: str, dest: Optional[str] = None,
              timeout: int = 300) -> Tuple[int, str, bytes, str]:
    """
    署名付き URL を落とす。**鍵は付けない**（J-Quants 以外のホストに送らない）。
    (バイト数, Content-Type, 先頭4バイト, 失敗の型)。URL は返さない・出さない。
    dest が無ければ数えて捨てる。
    """
    n = 0
    head = b""
    ctype = ""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urlopen(req, timeout=timeout) as res:
            ctype = (res.headers.get("Content-Type") or "") if getattr(res, "headers", None) else ""
            fh = open(dest, "wb") if dest else None
            try:
                while True:
                    chunk = res.read(CHUNK)
                    if not chunk:
                        break
                    if len(head) < 4:
                        head = (head + chunk)[:4]
                    n += len(chunk)
                    if fh:
                        fh.write(chunk)
            finally:
                if fh:
                    fh.close()
    except urllib.error.HTTPError as exc:
        return n, ctype, head, f"HTTPError {exc.code}"
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
        return n, ctype, head, type(exc).__name__
    return n, ctype.split(";")[0].strip(), head, ""


def magic(head: bytes) -> str:
    """先頭のバイトからファイルの形（pdf / zip / gzip / xml / html / その他）。"""
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"PK\x03\x04"):
        return "zip"
    if head.startswith(b"\x1f\x8b"):
        return "gzip"
    if head.startswith(b"<?xm") or head.startswith(b"<xbr"):
        return "xml"
    if head[:4].lower() in (b"<htm", b"<!do"):
        return "html"
    return "other" if head else "empty"


# --------------------------------------------------------------------------- #
# 形・数え方（値は出さない）
# --------------------------------------------------------------------------- #

_IDENT = re.compile(r"^[A-Za-z_]{1,24}$")
_COLNAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,39}$")


def safe_names(names: Iterable[object]) -> List[str]:
    """
    列名を出してよい形か確かめてから返す。識別子らしくない名前が混じっていたら（見出しの無い CSV で
    1行目の値を列名と取り違えたときなど）、名前は出さずに伏せる。
    """
    names = [str(x) for x in names]
    if all(_COLNAME.match(x) for x in names):
        return names
    return [f"<伏せた列名 {len(names)}個>"]


def shape_of(obj: object, depth: int = 0) -> str:
    """JSON の形を項目名だけで（値は出さない。項目名が識別子らしくなければ伏せる）。"""
    if depth > 3:
        return "…"
    if isinstance(obj, dict):
        parts = []
        for k, v in obj.items():
            name = k if _IDENT.match(str(k)) else "<key>"
            sub = shape_of(v, depth + 1)
            parts.append(name if sub in ("str", "int", "float", "bool", "null") else f"{name}:{sub}")
        return "{" + ", ".join(parts[:20]) + (", …" if len(parts) > 20 else "") + "}"
    if isinstance(obj, list):
        return f"[{len(obj)}×{shape_of(obj[0], depth + 1)}]" if obj else "[]"
    if obj is None:
        return "null"
    return type(obj).__name__


def split_tokens(v: object) -> List[str]:
    """'a,b' / 'a;b' / "['a', 'b']" / ['a','b'] のどれでも要素に分ける。"""
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    s = str(v or "").strip().strip("[]")
    out = []
    for t in re.split(r"[,;|\s]+", s):
        t = t.strip().strip("'\"")
        if t:
            out.append(t)
    return out


def doc_letters(v: object) -> str:
    """Docs の値から、在るファイルの種類の文字（g/s/x）を並べ替えて返す。'gsx' のような続き書きも分ける。"""
    toks = split_tokens(v)
    letters = set()
    for t in toks:
        low = t.lower()
        if low in ("pdf", "g"):
            letters.add("g")
        elif low in ("summarypdf", "summary", "s"):
            letters.add("s")
        elif low in ("xbrl", "x"):
            letters.add("x")
        elif set(low) <= set(DOC_LETTERS):
            letters |= set(low)
    return "".join(sorted(letters))


def norm_date(v: object) -> str:
    """YYYYMMDD・YYYY/MM/DD・YYYY-M-D（後ろに時刻があってもよい）を YYYY-MM-DD に。読めなければ元の先頭10文字。"""
    s = str(v or "").strip()
    if re.fullmatch(r"\d{8}", s):
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    m = re.match(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    return s[:10]


#: 一覧の列の呼び名の候補（大文字・小文字・_ の違いは区別しない）
COLUMN_ALIASES = {
    "no": ("discno", "disclosureno", "disclosurenumber"),
    "date": ("discdate", "disclosuredate", "date"),
    "code": ("code", "localcode"),
    "status": ("discstatus", "status"),
    "rev": ("revno", "revision"),
    "items": ("discitems", "items"),
    "docs": ("docs", "documents"),
}


def resolve_columns(header: Sequence[str]) -> Dict[str, Optional[str]]:
    """見出しから、開示番号・開示日などに当たる列名を探す（無ければ None）。"""
    flat = {re.sub(r"[_\s]", "", h or "").lower(): h for h in header}
    return {k: next((flat[a] for a in names if a in flat), None) for k, names in COLUMN_ALIASES.items()}


def summarize_index(rows: Iterable[Dict[str, str]], header: Sequence[str]) -> Tuple[dict, List[Tuple[str, str, str]]]:
    """
    適時開示の一覧を数える。返すのは (集計, [(開示番号, 開示日, 在るファイルの文字)])。
    集計には件数・期間・区分の数だけを入れる（銘柄・会社名・表題は入れない）。
    """
    n = 0
    years: Counter = Counter()
    days: Counter = Counter()
    codes: set = set()
    nos: Counter = Counter()
    status: Counter = Counter()
    rev: Counter = Counter()
    docs: Counter = Counter()
    letters: Counter = Counter()
    items: Counter = Counter()
    n_items: Counter = Counter()
    bad_date = 0
    keep: List[Tuple[str, str, str]] = []
    col = resolve_columns(header)
    c_no, c_date, c_code = col["no"] or NO_COL, col["date"] or DATE_COL, col["code"] or CODE_COL
    c_status, c_rev = col["status"] or STATUS_COL, col["rev"] or REV_COL
    c_items, c_docs = col["items"] or ITEMS_COL, col["docs"] or DOCS_COL
    for r in rows:
        n += 1
        d = norm_date(r.get(c_date))
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            years[d[:4]] += 1
            days[d] += 1
        else:
            bad_date += 1
        c = (r.get(c_code) or "").strip()
        if c:
            codes.add(c)
        no = (r.get(c_no) or "").strip()
        if no:
            nos[no] += 1
        status[(r.get(c_status) or "").strip() or "(空)"] += 1
        rv = (r.get(c_rev) or "").strip()
        rev[rv if rv in ("", "0", "1", "2") else "3+"] += 1
        lt = doc_letters(r.get(c_docs))
        docs[lt or "(無し)"] += 1
        for ch in lt:
            letters[ch] += 1
        its = split_tokens(r.get(c_items))
        n_items[min(len(its), 4)] += 1
        for it in its:
            items[it] += 1
        if no and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            keep.append((no, d, lt))
    per_day = sorted(days.values())
    summary = {
        "header": safe_names(header),
        "columns": {k: (safe_names([v])[0] if v else None) for k, v in col.items()},
        "rows": n,
        "dateMin": min(days) if days else None,
        "dateMax": max(days) if days else None,
        "days": len(days),
        "perDayMedian": statistics.median(per_day) if per_day else None,
        "perDayMax": per_day[-1] if per_day else None,
        "byYear": dict(sorted(years.items())),
        "badDate": bad_date,
        "codes": len(codes),
        "discNos": len(nos),
        "dupDiscNos": sum(1 for v in nos.values() if v > 1),
        "status": dict(status.most_common()),
        "revNo": dict(sorted(rev.items())),
        "docs": dict(docs.most_common()),
        "docLetters": dict(sorted(letters.items())),
        "itemsPerRow": {str(k) if k < 4 else "4+": v for k, v in sorted(n_items.items())},
        "itemKinds": len(items),
        "topItems": items.most_common(TOP_ITEMS),
    }
    return summary, keep


def read_index(path: str) -> Tuple[dict, List[Tuple[str, str, str]]]:
    """CSV.gz を読んで summarize_index にかける。文字コードは UTF-8（BOM 可）、だめなら cp932。"""
    last: Optional[Exception] = None
    for enc in ("utf-8-sig", "cp932"):
        try:
            with gzip.open(path, "rt", encoding=enc, newline="") as fh:
                reader = csv.DictReader(fh)
                summary, keep = summarize_index(reader, reader.fieldnames or [])
            summary["encoding"] = enc
            return summary, keep
        except UnicodeDecodeError as exc:
            last = exc
    raise last  # type: ignore[misc]


def sample_by_year(rows: Sequence[Tuple[str, str, str]], per_year: int, seed: int = 0) -> List[Tuple[str, str, str]]:
    """年ごとに per_year 件ずつ無作為に選ぶ（種を決めて毎回同じ選び方にする）。"""
    by: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    for r in rows:
        by[r[1][:4]].append(r)
    rnd = random.Random(seed)
    out: List[Tuple[str, str, str]] = []
    for y in sorted(by):
        pool = sorted(by[y])
        out.extend(rnd.sample(pool, min(per_year, len(pool))))
    return out


def file_entries(resp: dict) -> List[Tuple[str, str]]:
    """/td/files の応答から (種類, URL) を取り出す。files が dict でも list でも、data の下でも。"""
    files = resp.get("files", resp.get("Files")) if isinstance(resp, dict) else None
    data = resp.get("data") if isinstance(resp, dict) else None
    if files is None and isinstance(data, dict):
        files = data.get("files", data.get("Files"))
    if files is None and isinstance(data, list):
        if any(isinstance(x, dict) and ("files" in x or "Files" in x) for x in data):
            return [e for x in data if isinstance(x, dict) for e in file_entries(x)]
        files = data
    out: List[Tuple[str, str]] = []

    def url_of(v: object) -> Optional[str]:
        if isinstance(v, str) and v.startswith(("http://", "https://")):
            return v
        if isinstance(v, dict):
            u = v.get("url") or v.get("URL") or v.get("Url")
            return u if isinstance(u, str) and u.startswith(("http://", "https://")) else None
        return None

    if isinstance(files, dict):
        for k, v in files.items():
            kind = str(k) if _IDENT.match(str(k)) else "?"
            if isinstance(v, list):
                out.extend((kind, u) for u in (url_of(x) for x in v) if u)
            else:
                u = url_of(v)
                if u:
                    out.append((kind, u))
    elif isinstance(files, list):
        for f in files:
            if not isinstance(f, dict):
                continue
            kind = str(f.get("type") or f.get("docType") or f.get("kind") or f.get("doc") or "?")
            kind = kind if _IDENT.match(kind) else "?"
            u = url_of(f)
            if u:
                out.append((kind, u))
    return out


def size_stats(sizes: Sequence[int]) -> dict:
    if not sizes:
        return {"n": 0}
    s = sorted(sizes)
    p90 = s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))]
    return {"n": len(s), "total": sum(s), "mean": sum(s) / len(s), "median": statistics.median(s),
            "p90": p90, "max": s[-1]}


def fmt_bytes(n: Optional[float]) -> str:
    if n is None:
        return "-"
    n = float(n)
    for unit, k in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= k:
            return f"{n / k:,.1f}{unit}"
    return f"{int(n)}B"


def estimate_total(total_rows: int, sampled: int, per_kind: Dict[str, List[int]]) -> Dict[str, dict]:
    """
    種類ごとに「サンプルのうちその種類が在った割合 × 一覧の行数 × 1件あたりの平均」で全体を見積もる。
    per_kind は種類ごとの「開示1件あたりのバイト数（同じ種類が複数あれば合計）」の並び。
    """
    out: Dict[str, dict] = {}
    for kind, sizes in sorted(per_kind.items()):
        if not sizes or not sampled:
            continue
        share = len(sizes) / sampled
        mean = sum(sizes) / len(sizes)
        out[kind] = {"share": share, "estCount": share * total_rows, "meanBytes": mean,
                     "estBytes": share * total_rows * mean}
    return out


def _norm_val(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def compare_by_code(rows_a: Sequence[dict], rows_b: Sequence[dict], cols: Optional[Sequence[str]] = None) -> dict:
    """
    a の各行が b に同じ Code の行として在るか、在れば列（既定は共通の列すべて）の値が同じかを数える。
    値は出さない（列名と件数だけ）。
    """
    by_code = {str(r.get("Code")): r for r in rows_b}
    cols_a = set().union(*(r.keys() for r in rows_a)) if rows_a else set()
    cols_b = set().union(*(r.keys() for r in rows_b)) if rows_b else set()
    common = sorted(cols_a & cols_b) if cols is None else [c for c in cols if c in cols_a and c in cols_b]
    found = 0
    mism: Counter = Counter()
    for r in rows_a:
        o = by_code.get(str(r.get("Code")))
        if o is None:
            continue
        found += 1
        for c in common:
            if _norm_val(r.get(c)) != _norm_val(o.get(c)):
                mism[c] += 1
    return {"rowsA": len(rows_a), "rowsB": len(rows_b), "found": found, "compared": safe_names(common),
            "colsOnlyA": safe_names(sorted(cols_a - cols_b)), "colsOnlyB": safe_names(sorted(cols_b - cols_a)),
            "mismatch": (dict(sorted(mism.items())) if all(_COLNAME.match(str(k)) for k in mism)
                         else {"<伏せた列>": sum(mism.values())})}


def compare_options(rows225: Sequence[dict], rows_all: Sequence[dict]) -> dict:
    """日経225オプションの各行が、オプション全体の同じ Code の行として在るか・同じ値かを数える。"""
    c = compare_by_code(rows225, rows_all)
    cats225 = Counter(str(r.get("ProdCat")) for r in rows225)
    same_cat = sum(1 for r in rows_all if str(r.get("ProdCat")) in cats225)
    return {"rows225": c["rowsA"], "rowsAll": c["rowsB"], "found": c["found"],
            "colsOnly225": c["colsOnlyA"], "colsOnlyAll": c["colsOnlyB"], "mismatch": c["mismatch"],
            "prodCat225": (dict(cats225.most_common()) if all(_COLNAME.match(k) for k in cats225)
                           else {"<伏せた区分>": len(rows225)}),
            "rowsAllSameProdCat": same_cat}


def weekdays_back(today: dt.date, n: int) -> List[dt.date]:
    """今日より前の平日を新しい順に n 日。"""
    out: List[dt.date] = []
    d = today
    while len(out) < n:
        d -= dt.timedelta(days=1)
        if d.weekday() < 5:
            out.append(d)
    return out


# --------------------------------------------------------------------------- #
# 調べ
# --------------------------------------------------------------------------- #

def probe_bulk(client: Client, workdir: str, log: Callable[[str], None]) -> Tuple[dict, List[Tuple[str, str, str]]]:
    status, data, why = client.get(TD_BULK)
    rec: dict = {"status": status}
    if status != 200:
        rec["reason"] = why
        log(f"[td-bulk] 引けない（HTTP {status}: {why}）")
        return rec, []
    rec["shape"] = shape_of({k: v for k, v in data.items() if not str(v).startswith("http")})
    rec["lastUpdated"] = str(data.get("lastUpdated") or data.get("LastUpdated") or "")[:32]
    inner = data.get("data") if isinstance(data.get("data"), dict) else {}
    url = (data.get("url") or data.get("URL") or data.get("Url")
           or inner.get("url") or inner.get("URL") or inner.get("Url"))
    rec["lastUpdated"] = rec["lastUpdated"] or str(inner.get("lastUpdated") or "")[:32]
    log(f"[td-bulk] 応答の形 {shape_of(data)} / 最終更新 {rec['lastUpdated'] or '-'}")
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        rec["reason"] = "url が無い"
        log("[td-bulk] url が無い")
        return rec, []
    path = os.path.join(workdir, "td_bulk.csv.gz")
    n, ctype, head, err = fetch_url(client.urlopen, url, path)
    rec.update(bytes=n, contentType=ctype, magic=magic(head))
    if err:
        rec["reason"] = err
        log(f"[td-bulk] 一覧を落とせない（{err}）")
        return rec, []
    log(f"[td-bulk] 一覧を落とした: {fmt_bytes(n)}（{ctype or '-'}・{magic(head)}）")
    try:
        summary, keep = read_index(path)
    except (OSError, EOFError, UnicodeDecodeError, csv.Error) as exc:
        rec["reason"] = f"読めない: {type(exc).__name__}"
        log(f"[td-bulk] 一覧を読めない（{type(exc).__name__}）")
        return rec, []
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    rec["index"] = summary
    s = summary
    log(f"[td-bulk] 列 {s['header']}（文字コード {s.get('encoding')}・使った列 {s['columns']}）")
    log(f"[td-bulk] {s['rows']:,}行 / 開示日 {s['dateMin']}〜{s['dateMax']}（{s['days']:,}日、1日の中央値 "
        f"{s['perDayMedian']}・最大 {s['perDayMax']}）/ 日付の読めない行 {s['badDate']}")
    log(f"[td-bulk] 年ごと {s['byYear']}")
    log(f"[td-bulk] 銘柄 {s['codes']:,} / 開示番号 {s['discNos']:,}（2行以上ある番号 {s['dupDiscNos']:,}）")
    log(f"[td-bulk] DiscStatus {s['status']} / RevNo {s['revNo']}")
    log(f"[td-bulk] Docs の組み合わせ {s['docs']} / 文字ごと {s['docLetters']}")
    log(f"[td-bulk] DiscItems の数/行 {s['itemsPerRow']} / 区分 {s['itemKinds']}種類。多い順 {s['topItems']}")
    return rec, keep


def probe_list(client: Client, index_rows: Sequence[Tuple[str, str, str]], today: dt.date,
               log: Callable[[str], None]) -> Tuple[dict, Dict[str, List[str]]]:
    """
    一覧の最後の日と、5年より前の日（3日）を日付で引いて行数を数える。
    返すのは (集計, {5年より前の日: その日の開示番号})。開示番号は /td/files を試すためだけに使い、出さない。
    """
    counts = Counter(d for _, d, _ in index_rows)
    try:
        last_d = dt.date.fromisoformat(max(counts))
    except ValueError:
        last_d = weekdays_back(today, 1)[0]
    old = [dt.date(last_d.year - 5, last_d.month, min(last_d.day, 28)) - dt.timedelta(days=60),
           dt.date(2016, 6, 15), dt.date(2010, 6, 15)]
    for i, d in enumerate(old):
        while d.weekday() >= 5:                    # 古い日は平日に寄せる（一覧の最後の日はそのまま）
            d -= dt.timedelta(days=1)
        old[i] = d
    rec: dict = {"days": {}}
    old_nos: Dict[str, List[str]] = {}
    for d in [last_d] + old:
        status, rows, keys, why = client.pages(TD_LIST, {"date": d.isoformat()})
        keys = safe_names(keys) if keys else []
        cols = safe_names(sorted(set().union(*(r.keys() for r in rows)))) if rows else []
        if d in old and rows:
            no_col = resolve_columns(list(rows[0].keys()))["no"] or NO_COL
            old_nos[d.isoformat()] = sorted({str(r.get(no_col)) for r in rows if r.get(no_col)})
        rec["days"][d.isoformat()] = {"status": status, "rows": len(rows), "indexRows": counts.get(d.isoformat(), 0),
                                      "keys": keys, "reason": why}
        if "cols" not in rec and cols:
            rec["cols"] = cols
        log(f"[td-list] {d}: HTTP {status} / {len(rows):,}行（一覧の同じ日 {counts.get(d.isoformat(), 0):,}行）"
            f"{' / 応答の項目 ' + str(keys) if keys else ''}{' / ' + why if why else ''}")
    if rec.get("cols"):
        log(f"[td-list] 列 {rec['cols']}")
    return rec, old_nos


def probe_files_old(client: Client, old_nos: Dict[str, List[str]], seed: int, log: Callable[[str], None],
                    per_day: int = 3) -> dict:
    """5年より前の開示（/td/list で引けた日の分）でも /td/files でファイルを取れるかを数件ずつ試す。"""
    rnd = random.Random(seed)
    out: Dict[str, dict] = {}
    for day in sorted(old_nos):
        nos = old_nos[day]
        pick = rnd.sample(nos, min(per_day, len(nos)))
        statuses: Counter = Counter()
        files = 0
        total = 0
        fails: Counter = Counter()
        for no in pick:
            status, data, _ = client.get(TD_FILES, {"discNo": no})
            statuses[status] += 1
            if status != 200:
                continue
            for kind, url in file_entries(data):
                n, _, _, err = fetch_url(client.urlopen, url)
                if err:
                    fails[f"{kind}: {err}"] += 1
                    continue
                files += 1
                total += n
        out[day] = {"tried": len(pick), "statuses": {str(k): v for k, v in statuses.items()}, "files": files,
                    "bytes": total, "fails": dict(fails)}
        log(f"[td-files-old] {day}: {len(pick)}件を引いた: HTTP {dict(statuses)} / ファイル {files}個 "
            f"{fmt_bytes(total)}{' / 失敗 ' + str(dict(fails)) if fails else ''}")
    return out


def probe_files(client: Client, index_rows: Sequence[Tuple[str, str, str]], per_year: int, seed: int,
                log: Callable[[str], None]) -> dict:
    sample = sample_by_year(index_rows, per_year, seed)
    rec: dict = {"sampled": len(sample)}
    if not sample:
        status, _, why = client.get(TD_FILES)
        rec.update(statusNoArgs=status, reason=why)
        log(f"[td-files] 一覧が無いので引数なしで叩いた: HTTP {status}（{why}）")
        return rec
    statuses: Counter = Counter()
    by_year_ok: Counter = Counter()
    by_year_n: Counter = Counter()
    per_kind: Dict[str, List[int]] = defaultdict(list)
    per_file: Dict[str, List[int]] = defaultdict(list)
    fails: Counter = Counter()
    forms: Counter = Counter()
    ctypes: Counter = Counter()
    letters_vs_files: Counter = Counter()
    shown_shape = False
    for no, d, lt in sample:
        by_year_n[d[:4]] += 1
        status, data, why = client.get(TD_FILES, {"discNo": no})
        statuses[status] += 1
        if status != 200:
            fails[f"HTTP {status}"] += 1
            continue
        if not shown_shape:
            log(f"[td-files] 応答の形 {shape_of(data)}")
            rec["shape"] = shape_of(data)
            shown_shape = True
        entries = file_entries(data)
        kinds_here: Dict[str, int] = defaultdict(int)
        ok_any = False
        for kind, url in entries:
            n, ctype, head, err = fetch_url(client.urlopen, url)
            if err:
                fails[f"{kind}: {err}"] += 1
                continue
            ok_any = True
            kinds_here[kind] += n
            per_file[kind].append(n)
            forms[f"{kind}:{magic(head)}"] += 1
            ctypes[f"{kind}:{ctype or '-'}"] += 1
        for kind, n in kinds_here.items():
            per_kind[kind].append(n)
        letters_vs_files[f"Docs={lt or '無し'} → {'+'.join(sorted(kinds_here)) or '無し'}"] += 1
        if ok_any or not entries:
            by_year_ok[d[:4]] += 1
    rec.update(statuses={str(k): v for k, v in statuses.items()}, fails=dict(fails), forms=dict(forms),
               contentTypes=dict(ctypes), docsVsFiles=dict(letters_vs_files),
               byYear={y: f"{by_year_ok[y]}/{by_year_n[y]}" for y in sorted(by_year_n)},
               perFile={k: size_stats(v) for k, v in per_file.items()},
               perDisclosure={k: size_stats(v) for k, v in per_kind.items()})
    log(f"[td-files] {len(sample)}件を引いた（年ごと {per_year}件まで）: HTTP {dict(statuses)} / "
        f"ファイルの取れた件数（年ごと）{rec['byYear']}")
    log(f"[td-files] Docs と実際に在ったファイル {dict(letters_vs_files)}")
    log(f"[td-files] ファイルの形 {dict(forms)} / Content-Type {dict(ctypes)}")
    if fails:
        log(f"[td-files] 失敗 {dict(fails)}")
    for kind, st in sorted(rec["perFile"].items()):
        log(f"[td-files] {kind}: {st['n']}ファイル / 平均 {fmt_bytes(st.get('mean'))}・中央値 "
            f"{fmt_bytes(st.get('median'))}・上位10% {fmt_bytes(st.get('p90'))}・最大 {fmt_bytes(st.get('max'))}")
    rec["per_kind_raw"] = {k: list(v) for k, v in per_kind.items()}
    return rec


def probe_opt225(client: Client, today: dt.date, log: Callable[[str], None]) -> dict:
    rec: dict = {}
    day = None
    rows225: List[dict] = []
    for d in weekdays_back(today, 7):
        status, rows, keys, why = client.pages(OPT225, {"date": d.isoformat()})
        if status != 200:
            rec.update(status=status, reason=why)
            log(f"[opt225] 引けない（HTTP {status}: {why}）")
            return rec
        if rows:
            day, rows225 = d, rows
            break
    rec["status"] = 200
    if day is None:
        log("[opt225] 直近7平日に行が無い")
        return rec
    status, rows_all, _, why = client.pages(OPT, {"date": day.isoformat()})
    cmp = compare_options(rows225, rows_all if status == 200 else [])
    rec.update(day=day.isoformat(), allStatus=status, compare=cmp)
    log(f"[opt225] {day}: 225 {cmp['rows225']:,}行 / 全体 {cmp['rowsAll']:,}行（HTTP {status}）/ "
        f"225 の行のうち全体に同じ Code が在る {cmp['found']:,}行")
    log(f"[opt225] 列: 225 にだけ {cmp['colsOnly225']} / 全体にだけ {cmp['colsOnlyAll']} / "
        f"値の違う列 {cmp['mismatch'] or 'なし'}")
    log(f"[opt225] 225 の商品区分 {cmp['prodCat225']} / 全体のうち同じ商品区分の行 {cmp['rowsAllSameProdCat']:,}")
    old: Dict[str, dict] = {}
    for s in OPT225_OLD_DAYS:
        st, rows, _, why = client.pages(OPT225, {"date": s})
        st_all, rows_a, _, why_a = client.pages(OPT, {"date": s})
        old[s] = {"status225": st, "rows225": len(rows), "statusAll": st_all, "rowsAll": len(rows_a)}
        log(f"[opt225] {s}: 225 HTTP {st} {len(rows):,}行{' (' + why + ')' if why else ''} / "
            f"全体 HTTP {st_all} {len(rows_a):,}行{' (' + why_a + ')' if why_a else ''}")
    rec["old"] = old
    return rec


def probe_ecal(client: Client, log: Callable[[str], None]) -> dict:
    status, rows, keys, why = client.pages(ECAL, {})
    rec: dict = {"status": status, "rows": len(rows), "keys": safe_names(keys) if keys else [], "reason": why}
    cols = sorted(set().union(*(r.keys() for r in rows))) if rows else []
    rec["cols"] = safe_names(cols)
    dates: Dict[str, dict] = {}
    for c in cols:
        if "date" in c.lower() and _COLNAME.match(c):
            vals = sorted(v for v in {norm_date(r.get(c)) for r in rows if r.get(c)}
                          if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v))
            dates[c] = {"distinct": len(vals), "min": vals[0] if vals else None, "max": vals[-1] if vals else None}
    rec["dates"] = dates
    log(f"[ecal] HTTP {status} / {len(rows):,}行 / 列 {rec['cols']} / 日付の列 {dates}{' / ' + why if why else ''}")
    return rec


def probe_am(client: Client, log: Callable[[str], None]) -> dict:
    """前場の四本値（その日の分だけ）を、同じ日の日足の前場の列と突き合わせる。"""
    status, rows_am, _, why = client.pages(AM, {})
    rec: dict = {"status": status, "rows": len(rows_am)}
    if status != 200 or not rows_am:
        rec["reason"] = why
        log(f"[am] HTTP {status} / {len(rows_am):,}行{' / ' + why if why else ''}")
        return rec
    days = Counter(norm_date(r.get("Date")) for r in rows_am)
    day = days.most_common(1)[0][0]
    rec["days"] = {k: v for k, v in days.items() if re.fullmatch(r"\d{4}-\d{2}-\d{2}", k)}
    status_d, rows_d, _, why_d = client.pages(DAILY, {"date": day})
    cmp = compare_by_code(rows_am, rows_d if status_d == 200 else [], AM_COLS)
    rec.update(day=day, dailyStatus=status_d, compare=cmp)
    log(f"[am] {day}: 前場 {cmp['rowsA']:,}行 / 同じ日の日足 {cmp['rowsB']:,}行（HTTP {status_d}"
        f"{'・' + why_d if why_d else ''}）/ 日足に同じ銘柄が在る {cmp['found']:,}行 / 比べた列 {cmp['compared']} / "
        f"値の違う列 {cmp['mismatch'] or 'なし'} / 前場にだけある列 {cmp['colsOnlyA']}")
    return rec


def main(argv: Optional[List[str]] = None, client: Optional[Client] = None,
         today: Optional[dt.date] = None) -> int:
    ap = argparse.ArgumentParser(description="適時開示（TDnet）・日経225オプション・前場の四本値が引けるか・量を数える（保存しない）")
    ap.add_argument("--per-year", type=int, default=PER_YEAR, help="大きさを測る開示の数（年ごと）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workdir", default="")
    ap.add_argument("--summary-json", default="")
    args = ap.parse_args(argv)

    def log(msg: str) -> None:
        print(msg, flush=True)

    client = client or Client(resolve_api_key())
    today = today or dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date()
    workdir = args.workdir or tempfile.mkdtemp(prefix="probe_td_")
    os.makedirs(workdir, exist_ok=True)
    out: dict = {"today": today.isoformat(), "problems": []}

    def guard(name: str, fn: Callable, default):
        """1つの調べが例外で止まっても残りは続ける（例外の文は値を含みうるので、型だけを出す）。"""
        try:
            return fn()
        except Exception as exc:                             # noqa: BLE001
            out["problems"].append(f"{name}: {type(exc).__name__}")
            log(f"[problem] {name}: {type(exc).__name__}")
            return default

    out["tdBulk"], index_rows = guard("td-bulk", lambda: probe_bulk(client, workdir, log), ({}, []))
    out["tdList"], old_nos = guard("td-list", lambda: probe_list(client, index_rows, today, log), ({}, {}))
    out["tdFiles"] = guard("td-files", lambda: probe_files(client, index_rows, args.per_year, args.seed, log), {})
    raw = out["tdFiles"].pop("per_kind_raw", {})
    total = out["tdBulk"].get("index", {}).get("rows", 0)
    est = estimate_total(total, out["tdFiles"].get("sampled", 0), raw)
    out["estimate"] = est
    for kind, e in est.items():
        log(f"[estimate] {kind}: 在る割合 {e['share']:.0%} → 約 {e['estCount']:,.0f}件 × 平均 "
            f"{fmt_bytes(e['meanBytes'])} ≒ {fmt_bytes(e['estBytes'])}")
    if est:
        log(f"[estimate] 合計 ≒ {fmt_bytes(sum(e['estBytes'] for e in est.values()))}"
            f"（一覧 {total:,}行・サンプル {out['tdFiles'].get('sampled', 0)}件から。幅は大きい）")
    out["tdFilesOld"] = guard("td-files-old", lambda: probe_files_old(client, old_nos, args.seed, log), {})
    out["opt225"] = guard("opt225", lambda: probe_opt225(client, today, log), {})
    out["earningsCalendar"] = guard("ecal", lambda: probe_ecal(client, log), {})
    out["am"] = guard("am", lambda: probe_am(client, log), {})
    log(f"[done] API を {client.requests}回叩いた / 例外で止まった調べ {len(out['problems'])}")
    if args.summary_json:
        with open(args.summary_json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
