#!/usr/bin/env python3
"""
保管（jq-archive）の一括ファイルを、取り込み（data-raw）と同じ形の年別 parquet に直して、古い年として足す。
実験146（docs/MODEL_ADOPTION_RULES.md §120）の第1段。**検証用。本番のデータ（data-raw）は書き換えない。**

  python3 research/jq_archive_convert.py --tars DIR --raw DIR --out DIR     # 突き合わせて、足した写しを DIR に作る
  python3 research/jq_archive_convert.py --tars DIR --raw DIR --check-only  # 突き合わせだけ（何も書かない）

--tars は jq-archive（docs/JQ_ARCHIVE.md）の一括の tar（<名前>__historical__*.tar・__live__*.tar・__whole__*.tar）を置いた場所、
--raw は取り込み済みの data-raw（年別 parquet と calendar.parquet）。--out には data-raw の写しに古い年を足したものを作る
（build_dataset.py --data-dir にそのまま渡せる）。--out は空の場所にする（既にファイルがあれば止める）。

直し方
------
取り込み（research/jq_bulk.py）が API の応答にしていることを、一括の CSV（値はすべて文字列）に同じようにする。
列と型は data-raw の同じ種別のファイル（足す先の年）にそろえる（種別の中では年ごとの型がそろっている。2026-12-12 に全年で確かめた）。

  種別         一括のファイル                取り込みとの対応
  bars         equities_bars_daily           BAR_COLS の列・_numify。調整後の値（AdjO〜AdjVo）は一括に無いので、分割・併合の係数
                                             （AdjFactor）の「その日より後の積」から data_store.readjust_bars で作る。data-raw の最初の
                                             日以降の係数は data-raw の値を使う（足した行と data-raw の行が同じ物差しになる）
  fins         fins_summary                  全列。テキスト列（FIN_TEXT_COLS）以外を _numify
  topix        indices_bars_daily_topix      C を topix に（fetch_topix）
  indices      indices_bars_daily            Date・Code・O・H・L・C・_numify。data-raw に無い指数のコードは入れない（取り込みが
                                             列挙する指数だけ。一括にはそれより多くの指数がある）
  margin       markets_margin-interest       MARGIN_COLS・_numify。各週の最終営業日の行だけ（margin_candidates）
  master_hist  equities_master               各月の最終営業日の行だけ（fetch_master_history）。値は文字列のまま
  valuation・marginalert・shortratio・earndate・shortsale
                                             _sanitize と同じ（欠測の記号は欠測に、識別子は文字列に）。信用規制の理由（PubReason）は
                                             一括では文字列なので辞書に戻す
  calendar     markets_calendar              Date・HolDiv（文字列のまま）

日付で1日ずつ叩いて取る種別（株価・決算・指標・信用規制・業種別の空売り比率・決算予定日・空売り残高）は、取り込みが営業日しか
叩かないので、営業日以外の日付の行は入れない（数は出す）。EDINET（lvshld・mjrshld・xhold）と投資部門別（investor）は足さない
（§120 の計画に入れていない。投資部門別は 2026-12-11 の取り込みで 2008-01 からそろっている）。

確かめ（値はログに出さない。件数・日付・割合だけ）
------------------------------------------------
- tar の中身が MANIFEST.json の SHA-256 と行数に合うか（合わなければ止める）
- 一括と data-raw が重なる期間（data-raw の最初の日以降）で、行の鍵（data_store.ROW_KEYS。鍵の無い種別は行まるごと）ごとに
  両方にある行・片方だけの行を数え、列ごとに 一致・表記だけ違う（数として同じ）・両方欠測・片方だけ欠測・違う を数える。
  株価は、一括の全期間の係数から作った調整後の値が data-raw と一致するかも数える
- 足す行（data-raw の最初の日より前）の年ごとの行数・銘柄数・前年との共通・四本値の大小関係・欠測率など
- 境目（足した最後の日 → data-raw の最初の日）と足した期間の中で、調整後の終値の日々の比が飛んでいないか
"""
from __future__ import annotations

import argparse
import ast
import collections
import datetime as dt
import gc
import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tarfile
import time
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_store  # noqa: E402
import jq_bulk as JB  # noqa: E402
import trading_calendar  # noqa: E402

#: 種別 -> (一括のファイルの名前の頭, 日付の列)
SOURCES: Dict[str, Tuple[str, str]] = {
    "bars": ("equities_bars_daily", "Date"),
    "valuation": ("equities_valuation", "Date"),
    "fins": ("fins_summary", "DiscDate"),
    "topix": ("indices_bars_daily_topix", "Date"),
    "indices": ("indices_bars_daily", "Date"),
    "margin": ("markets_margin-interest", "Date"),
    "master_hist": ("equities_master", "Date"),
    "marginalert": ("markets_margin-alert", "PubDate"),
    "shortratio": ("markets_short-ratio", "Date"),
    "earndate": ("fins_earnings-date", "PubDate"),
    "shortsale": ("markets_short-sale-report", "DiscDate"),
}
KINDS = tuple(SOURCES)
CALENDAR_SOURCE = "markets_calendar"
CALENDAR_FILE = trading_calendar.FILENAME
#: 取り込みが営業日ごとに日付で叩いて取る種別。営業日以外の日付の行は data-raw に入らない
BY_TRADING_DAY = ("bars", "valuation", "fins", "marginalert", "shortratio", "earndate", "shortsale")
#: _sanitize で直す種別（jq_bulk.DAILY_KINDS のうち、ここで足すもの）
SANITIZED = ("valuation", "marginalert", "shortratio", "earndate", "shortsale")
#: 一括から読む列（None は全列）
READ_COLS: Dict[str, Optional[List[str]]] = {
    "bars": ["Date", "Code", "O", "H", "L", "C", "Vo", "Va", "AdjFactor"],
    "margin": list(JB.MARGIN_COLS),
    "indices": ["Date", "Code", "O", "H", "L", "C"],
    "topix": ["Date", "C"],
}
#: 一括に無く、ここで作る列（bars の調整後の値）
COMPUTED = {"bars": tuple(data_store.ADJ_PRICE) + tuple(data_store.ADJ_VOLUME)}
NUMERIC = ("float64", "int64", "float32", "int32")
#: 数の比べ方（相対差）。一括と data-raw はどちらも同じ10進の表記から読むので、本来は完全に一致する
TOL = 1e-9
#: 調整後の終値の日々の比がこれを超えたら「飛び」（2倍・半分）
JUMP = math.log(2.0)


class ConvertError(RuntimeError):
    """一括の中身が記録と合わない・形が想定と違う。先へ進まない。"""


def log(msg: str) -> None:
    print(f"[convert {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# 一括の tar を読む
# --------------------------------------------------------------------------- #
_TAR_NAME = re.compile(r"^(?P<slug>.+?)__(?P<scope>historical|live|whole)__(?P<period>[0-9-]+)(?:__r\d+)?\.tar$")


def tar_paths(tars_dir: str, slug: str) -> List[str]:
    """その種別の tar（historical・live・whole）。名前は <slug>__<区分>__<期間>[__rN].tar（jq_archive の名付け）。"""
    out = []
    for p in sorted(glob.glob(os.path.join(tars_dir, "*.tar"))):
        m = _TAR_NAME.match(os.path.basename(p))
        if m and m.group("slug") == slug:
            out.append(p)
    return out


def tars_last_date(tars_dir: str, slug: str) -> Optional[pd.Timestamp]:
    """
    その種別の tar の名前の期間（<区分>__YYYYMM-YYYYMM・YYYYMMDD-YYYYMMDD）から、一括のいちばん最後の日。月だけの期間は月末。
    名前から読めなければ None。
    """
    last = None
    for p in tar_paths(tars_dir, slug):
        m = _TAR_NAME.match(os.path.basename(p))
        end = m.group("period").split("-")[-1] if m else ""
        if len(end) == 8:
            d = pd.Timestamp(f"{end[:4]}-{end[4:6]}-{end[6:]}")
        elif len(end) == 6:
            d = pd.Timestamp(f"{end[:4]}-{end[4:6]}-01") + pd.offsets.MonthEnd(0)
        else:
            continue
        last = d if last is None or d > last else last
    return last


def iter_csv(paths: Sequence[str], usecols: Optional[Sequence[str]] = None) -> Iterator[Tuple[str, pd.DataFrame]]:
    """
    tar の中の CSV（.csv.gz）を1つずつ、値を文字列のまま読む（空は ""）。(中の名前, 表)。
    中身ごとに MANIFEST.json の SHA-256 と行数で確かめ、合わなければ止める。
    """
    want = set(usecols) if usecols else None
    for p in paths:
        expect: Optional[Dict[str, dict]] = None
        with tarfile.open(p, "r:") as tf:
            for ti in tf:
                if not ti.isfile():
                    raise ConvertError(f"{os.path.basename(p)}: ファイル以外が入っている（{ti.name!r}）")
                fh = tf.extractfile(ti)
                if fh is None:
                    raise ConvertError(f"{os.path.basename(p)}: {ti.name!r} を読めない")
                data = fh.read()
                if ti.name == "MANIFEST.json":
                    man = json.loads(data.decode("utf-8"))
                    expect = {m["arcname"]: m for m in man.get("members", [])}
                    continue
                if not ti.name.endswith(".csv.gz"):
                    continue
                if expect is None:
                    raise ConvertError(f"{os.path.basename(p)}: MANIFEST.json が先頭に無い")
                rec = expect.get(ti.name)
                if rec is None or hashlib.sha256(data).hexdigest() != rec.get("sha256"):
                    raise ConvertError(f"{os.path.basename(p)}: {ti.name} の SHA-256 が MANIFEST.json と合わない")
                df = pd.read_csv(io.BytesIO(data), compression="gzip", dtype=str, keep_default_na=False,
                                 na_filter=False, usecols=(lambda c: c in want) if want else None)
                if want and set(df.columns) != want:
                    raise ConvertError(f"{os.path.basename(p)}: {ti.name} に列が無い {sorted(want - set(df.columns))}")
                if rec.get("rows") is not None and int(rec["rows"]) != len(df):
                    raise ConvertError(f"{os.path.basename(p)}: {ti.name} の行数 {len(df)} が MANIFEST.json の "
                                       f"{rec['rows']} と合わない")
                yield ti.name, df


def load_calendar(tars_dir: str) -> pd.DataFrame:
    """一括の営業日カレンダー（Date・HolDiv。文字列のまま）。"""
    paths = tar_paths(tars_dir, CALENDAR_SOURCE)
    if not paths:
        raise ConvertError(f"カレンダーの tar が無い（{CALENDAR_SOURCE}__*.tar）")
    parts = [df[["Date", "HolDiv"]] for _, df in iter_csv(paths)]
    cal = pd.concat(parts, ignore_index=True).drop_duplicates("Date", keep="last")
    return cal.sort_values("Date").reset_index(drop=True)


def month_ends(days: Sequence[dt.date]) -> List[dt.date]:
    """各月の最終営業日（jq_bulk.fetch_master_history と同じ決め方: その月の days の最大）。"""
    last: Dict[Tuple[int, int], dt.date] = {}
    for d in days:
        k = (d.year, d.month)
        if k not in last or d > last[k]:
            last[k] = d
    return sorted(last.values())


# --------------------------------------------------------------------------- #
# 列と型を data-raw にそろえる
# --------------------------------------------------------------------------- #
class Template:
    """data-raw の種別のファイル（足す先の年）の列と型。入れ子（辞書・配列）の列も覚える。"""

    def __init__(self, kind: str, df: pd.DataFrame, date_col: str):
        self.kind = kind
        self.date_col = date_col
        self.columns = list(df.columns)
        self.dtypes = {c: str(t) for c, t in df.dtypes.items()}
        self.nested: Set[str] = set()
        for c in self.columns:
            if self.dtypes[c] == "object":
                vals = df[c].dropna().head(5000).tolist()
                if any(isinstance(v, (dict, list, tuple, np.ndarray)) for v in vals):
                    self.nested.add(c)

    @classmethod
    def from_raw(cls, kind: str, raw_dir: str, date_col: str) -> Tuple["Template", int]:
        """data-raw の最初の年のファイルを手本にする。(手本, その年)。"""
        years = raw_years(raw_dir, kind)
        if not years:
            raise ConvertError(f"{kind}: data-raw に年別ファイルが無い")
        y = years[0]
        return cls(kind, pd.read_parquet(data_store.year_path(raw_dir, kind, y)), date_col), y


def raw_years(raw_dir: str, kind: str) -> List[int]:
    out = []
    for p in glob.glob(os.path.join(raw_dir, f"{kind}_[0-9][0-9][0-9][0-9].parquet")):
        out.append(int(os.path.basename(p)[len(kind) + 1:len(kind) + 5]))
    return sorted(out)


def _blank(s: pd.Series, sanitize: bool) -> pd.Series:
    """欠測の位置。_sanitize の種別は欠測の記号（"-" など）も欠測。ほかは空文字だけ。"""
    if sanitize:
        return s.str.strip().isin(JB.NULL_MARKERS)
    return s == ""


def parse_nested(v):
    """一括の CSV で文字列になった入れ子（例: 信用規制の理由）を辞書・配列に戻す。空・欠測の記号は None。"""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = str(v).strip()
    if s in JB.NULL_MARKERS:
        return None
    try:
        x = json.loads(s)
    except ValueError:
        x = ast.literal_eval(s)
    if not isinstance(x, (dict, list)):
        raise ValueError("入れ子ではない")
    return x


def conform_part(kind: str, df: pd.DataFrame, tmpl: Template, stats: collections.Counter) -> pd.DataFrame:
    """
    一括の1ファイルぶん（値は文字列）を、data-raw の列と型にする。

    - 日付の列 -> datetime64（data_store.merge_into_years と同じ）
    - 数の列 -> pd.to_numeric（_numify・_sanitize と同じ。_sanitize の種別は欠測の記号を先に欠測にする）。数にならない
      文字（欠測の記号以外）は数えて出す
    - "string" の列 -> 欠測の記号を欠測にして string（_sanitize と同じ）
    - 入れ子の列 -> 辞書・配列に戻す
    - そのほか（object）-> 文字列のまま（取り込みも API の文字列をそのまま持つ）
    data-raw に無い列は落とし（数を出す）、一括に無い列は欠測で作る（ここで作る列を除き、数を出す）。
    """
    sanitize = kind in SANITIZED
    n = len(df)
    out: Dict[str, pd.Series] = {}
    computed = set(COMPUTED.get(kind, ()))
    for c in tmpl.columns:
        t = tmpl.dtypes[c]
        if c not in df.columns:
            if c not in computed:
                stats[f"一括に無い列:{c}"] += n
            out[c] = pd.Series(np.nan if t in NUMERIC else None, index=df.index,
                               dtype="float64" if t in NUMERIC else object)
            continue
        s = df[c]
        if t.startswith("datetime64"):
            v = pd.to_datetime(s.where(s != ""), format="%Y-%m-%d", errors="coerce")
            stats[f"日付にならない:{c}"] += int(((s != "") & v.isna()).sum())
            out[c] = v
        elif c in tmpl.nested:
            bad = 0
            vals = []
            for x in s.tolist():
                try:
                    vals.append(parse_nested(x))
                except (ValueError, SyntaxError):
                    bad += 1
                    vals.append(None)
            stats[f"入れ子に戻せない:{c}"] += bad
            out[c] = pd.Series(vals, index=df.index, dtype=object)
        elif t in NUMERIC:
            blank = _blank(s, sanitize)
            num = pd.to_numeric(s.where(~blank), errors="coerce")
            stats[f"数にならない文字:{c}"] += int((~blank & num.isna()).sum())
            out[c] = num
        elif t == "string":
            blank = _blank(s, sanitize)
            out[c] = s.where(~blank).astype("string")
        else:
            out[c] = s.astype(object)
    for c in df.columns:
        if c not in tmpl.dtypes:
            stats[f"data-raw に無い列（落とす）:{c}"] += n
    return pd.DataFrame(out, index=df.index)


def finish_types(df: pd.DataFrame, tmpl: Template, stats: collections.Counter) -> pd.DataFrame:
    """int64 の列を int64 に戻す（to_numeric は欠測があると float64 になる）。戻せなければ数を出して float64 のまま。"""
    for c, t in tmpl.dtypes.items():
        if t == "int64" and c in df.columns and str(df[c].dtype) != "int64":
            if df[c].isna().any():
                stats[f"int64 にできない（欠測あり）:{c}"] += int(df[c].isna().sum())
            else:
                df[c] = df[c].astype("int64")
    return df


def dedup_sort(kind: str, df: pd.DataFrame, date_col: str, stats: collections.Counter) -> pd.DataFrame:
    """
    data_store.merge_into_years と同じ: まったく同じ行は1行に、鍵（ROW_KEYS）の重なりは後を残し、(日付, Code) の順に並べる。
    鍵が重なって中身が違う行の数は出す（取り込みはこれを1回の取得の中では保存しない。後から来た訂正は後勝ち）。
    """
    if not len(df):
        return df
    key = data_store.row_key(kind, df)
    kd = df.duplicated(subset=key, keep=False) if data_store.ROW_KEYS.get(kind) is not None else None
    if kd is None or kd.any():
        cmp = data_store._comparable(df if kd is None else df[kd])
        same = cmp.duplicated()
        stats["まったく同じ行（1行にした）"] += int(same.sum())
        drop = same[same].index
        df = df.drop(index=drop)
        if kd is not None:
            cmp = cmp.drop(index=drop)
            clash = cmp.duplicated(subset=key, keep="last")
            stats["鍵が重なり中身が違う行（後を残した）"] += int(clash.sum())
            df = df.drop(index=clash[clash].index)
    order = [c for c in (date_col, "Code") if c in df.columns]
    return df.sort_values(order, kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 種別ごとに読む
# --------------------------------------------------------------------------- #
def read_kind(kind: str, tars_dir: str, tmpl: Template, trade_days: Set[str],
              keep: Optional[Callable[[pd.DataFrame], pd.Series]] = None) -> Tuple[pd.DataFrame, collections.Counter]:
    """
    一括の全期間を data-raw の形で読む。keep は中身ごとに残す行を決める（月末だけ・週末だけなど）。
    戻り値の表は鍵の重なりを除き、(日付, Code) の順。
    """
    slug, date_col = SOURCES[kind]
    paths = tar_paths(tars_dir, slug)
    if not paths:
        raise ConvertError(f"{kind}: 一括の tar が無い（{slug}__*.tar）")
    stats: collections.Counter = collections.Counter()
    stats["tar"] = len(paths)
    parts = []
    for _, df in iter_csv(paths, READ_COLS.get(kind)):
        stats["中身"] += 1
        stats["読んだ行"] += len(df)
        if kind == "topix":
            df = df.rename(columns={"C": "topix"})
        if keep is not None:
            m = keep(df)
            stats["選ばなかった行（月末・週末・指数など）"] += int((~m).sum())
            df = df[m]
        if kind in BY_TRADING_DAY:
            ok = df[date_col].isin(trade_days)
            stats["営業日以外の日付（入れない）"] += int((~ok).sum())
            df = df[ok]
        parts.append(conform_part(kind, df, tmpl, stats))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=tmpl.columns)
    if kind == "topix":
        before = len(out)
        out = out.dropna()
        stats["欠測で落とした行（fetch_topix と同じ）"] += before - len(out)
    out = finish_types(out, tmpl, stats)
    return dedup_sort(kind, out, date_col, stats), stats


# --------------------------------------------------------------------------- #
# 突き合わせ
# --------------------------------------------------------------------------- #
def _norm_text(s: pd.Series) -> pd.Series:
    """比べるための文字列（欠測は None、入れ子は並べ替えた JSON）。"""
    def f(v):
        if isinstance(v, np.ndarray):
            v = v.tolist()
        if isinstance(v, (dict, list, tuple)):
            return json.dumps(v, sort_keys=True, ensure_ascii=False, default=str)
        if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
            return None
        if isinstance(v, (pd.Timestamp, dt.datetime)):
            return pd.Timestamp(v).strftime("%Y-%m-%d")
        return str(v)
    return s.astype(object).map(f)


def _isna(s: pd.Series) -> np.ndarray:
    if s.dtype == object:
        return s.map(lambda v: v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v))).to_numpy(bool)
    return s.isna().to_numpy(bool)


def compare_col(a: pd.Series, b: pd.Series) -> dict:
    """
    同じ鍵の行どうしで列の値を比べる。数は相対差 TOL まで同じとみなす。
    戻り値: same（一致）・fmt（表記だけ違い、数として同じ）・both_na・one_na（片方だけ欠測。うち empty_vs_na は空文字と欠測）・
    diff（違う）・max_rel（違う行の相対差の最大。数の列だけ）。
    """
    na_a, na_b = _isna(a), _isna(b)
    both_na = na_a & na_b
    one_na = na_a ^ na_b
    res = {"same": 0, "fmt": 0, "both_na": int(both_na.sum()), "one_na": int(one_na.sum()),
           "empty_vs_na": 0, "diff": 0, "max_rel": 0.0}
    present = ~na_a & ~na_b
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) \
            and not pd.api.types.is_bool_dtype(a) and not pd.api.types.is_bool_dtype(b):
        x = a.to_numpy(dtype=float)
        y = b.to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            scale = np.maximum(np.abs(x), np.abs(y))
            eq = (x == y) | (np.abs(x - y) <= TOL * scale)
            rel = np.where(scale > 0, np.abs(x - y) / scale, 0.0)
        eq &= present
        d = present & ~eq
        res["same"] = int(eq.sum())
        res["diff"] = int(d.sum())
        res["max_rel"] = float(rel[d].max()) if d.any() else 0.0
        return res
    sa, sb = _norm_text(a), _norm_text(b)
    va, vb = sa.to_numpy(object), sb.to_numpy(object)
    eq = present & (va == vb)
    res["same"] = int(eq.sum())
    rest = present & ~eq
    if rest.any():
        fa = pd.to_numeric(pd.Series(va[rest]), errors="coerce").to_numpy(float)
        fb = pd.to_numeric(pd.Series(vb[rest]), errors="coerce").to_numpy(float)
        with np.errstate(invalid="ignore"):
            same_num = ~np.isnan(fa) & ~np.isnan(fb) & (np.abs(fa - fb) <= TOL * np.maximum(np.abs(fa), np.abs(fb)))
        res["fmt"] = int(same_num.sum())
        res["diff"] = int(rest.sum() - same_num.sum())
    empty_a = np.array([v == "" for v in va], dtype=bool)
    empty_b = np.array([v == "" for v in vb], dtype=bool)
    res["empty_vs_na"] = int(((empty_a & na_b) | (empty_b & na_a)).sum())
    return res


def compare_keyed(bulk: pd.DataFrame, raw: pd.DataFrame, key: List[str], cols: Sequence[str]) -> dict:
    """行の鍵で突き合わせる。両方にある行・片方だけの行と、列ごとの比べた結果。"""
    def norm_keys(df):
        df = df.copy()
        for k in key:
            if k == "Code" or k.endswith("Code"):
                df[k] = df[k].astype(str)
            elif pd.api.types.is_datetime64_any_dtype(df[k]):
                df[k] = pd.to_datetime(df[k])
        return df
    b = norm_keys(bulk[key + [c for c in cols if c not in key]])
    r = norm_keys(raw[key + [c for c in cols if c not in key]])
    m = b.merge(r, on=key, how="outer", suffixes=("__b", "__r"), indicator=True)
    both = m[m["_merge"] == "both"]
    res = {"bulk": int(len(b)), "raw": int(len(r)), "both": int(len(both)),
           "bulk_only": int((m["_merge"] == "left_only").sum()),
           "raw_only": int((m["_merge"] == "right_only").sum()), "cols": {}}
    for c in cols:
        if c in key:
            continue
        res["cols"][c] = compare_col(both[c + "__b"], both[c + "__r"])
    return res


def _row_strings(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    """行まるごとの比べる文字列。数に読める文字は数にそろえる（表記の違いでずらさない）。"""
    parts = []
    for c in cols:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            v = s.dt.strftime("%Y-%m-%d").fillna("")
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = s.map(lambda x: "" if pd.isna(x) else repr(float(x)))
        else:
            def f(x):
                if x is None:
                    return ""
                try:
                    return repr(float(x))
                except (TypeError, ValueError):
                    return x
            v = _norm_text(s).map(f)
        parts.append(v.astype(str).reset_index(drop=True))
    out = parts[0]
    for p in parts[1:]:
        out = out + "\x1f" + p
    return out


def compare_rows(bulk: pd.DataFrame, raw: pd.DataFrame, cols: Sequence[str]) -> dict:
    """
    鍵の無い種別（行まるごとが鍵）: 行の多重集合で突き合わせる。あわせて、まったく同じ行の重なりを除いた「行の種類」でも数える
    （uniq_*。data-raw には同じ行が二重に入った日がある。2026-12-11 の信用規制。docs/MODEL_ADOPTION_RULES.md §120-1）。
    """
    cb = collections.Counter(_row_strings(bulk, cols))
    cr = collections.Counter(_row_strings(raw, cols))
    both = sum(min(n, cr[k]) for k, n in cb.items())
    ub, ur = set(cb), set(cr)
    return {"bulk": int(sum(cb.values())), "raw": int(sum(cr.values())), "both": int(both),
            "bulk_only": int(sum(cb.values()) - both), "raw_only": int(sum(cr.values()) - both),
            "uniq_bulk": len(ub), "uniq_raw": len(ur), "uniq_bulk_only": len(ub - ur), "uniq_raw_only": len(ur - ub),
            "cols": {}}


def load_raw(raw_dir: str, kind: str, years: Optional[Sequence[int]] = None,
             columns: Optional[List[str]] = None) -> pd.DataFrame:
    ys = raw_years(raw_dir, kind) if years is None else years
    parts = []
    for y in ys:
        p = data_store.year_path(raw_dir, kind, y)
        if os.path.exists(p):
            parts.append(pd.read_parquet(p, columns=columns))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _raw_edge(raw_dir: str, kind: str, date_col: str, last: bool) -> pd.Timestamp:
    """
    data-raw のその種別の最初の日（last=False。足すのはこれより前の行）か最後の日（last=True）。端の2年ぶんのファイルを見る
    （決算予定日の 2027年のファイルは 2026-09 の行だけを持つので、端の1ファイルだけでは決まらない）。
    """
    years = raw_years(raw_dir, kind)
    edge = None
    for y in (years[-2:] if last else years[:2]):
        d = pd.to_datetime(pd.read_parquet(data_store.year_path(raw_dir, kind, y), columns=[date_col])[date_col],
                           errors="coerce")
        d = d.max() if last else d.min()
        if pd.notna(d) and (edge is None or (d > edge if last else d < edge)):
            edge = d
    if edge is None:
        raise ConvertError(f"{kind}: data-raw の{'最後' if last else '最初'}の日が分からない")
    return pd.Timestamp(edge)


def raw_first_date(raw_dir: str, kind: str, date_col: str) -> pd.Timestamp:
    return _raw_edge(raw_dir, kind, date_col, last=False)


def raw_last_date(raw_dir: str, kind: str, date_col: str) -> pd.Timestamp:
    return _raw_edge(raw_dir, kind, date_col, last=True)


# --------------------------------------------------------------------------- #
# 足す行の確かめ（年ごと）
# --------------------------------------------------------------------------- #
def year_checks(kind: str, df: pd.DataFrame, date_col: str) -> List[dict]:
    """年ごとの行数・銘柄数・前年との共通・列ごとの欠測率（と株価の大小関係など）。値は出さない。"""
    rows: List[dict] = []
    if not len(df):
        return rows
    y = pd.to_datetime(df[date_col]).dt.year
    prev: Optional[set] = None
    for year, g in df.groupby(y):
        r: dict = {"year": int(year), "rows": int(len(g)), "days": int(pd.to_datetime(g[date_col]).nunique())}
        if "Code" in g.columns:
            codes = set(g["Code"].astype(str))
            r["codes"] = len(codes)
            if prev is not None:
                r["common_prev"] = len(codes & prev)
            prev = codes
        miss = {}
        for c in g.columns:
            if c in (date_col, "Code"):
                continue
            m = float(np.mean(_isna(g[c]))) if g[c].dtype == object else float(g[c].isna().mean())
            miss[c] = round(m, 4)
        r["missing"] = miss
        if kind == "bars":
            o, h, lo, c = (g[k].to_numpy(float) for k in ("O", "H", "L", "C"))
            ok = ~np.isnan(o) & ~np.isnan(h) & ~np.isnan(lo) & ~np.isnan(c)
            with np.errstate(invalid="ignore"):
                bad = ok & ((h < np.maximum(o, c)) | (lo > np.minimum(o, c)) | (lo > h))
                r["ohlc_bad"] = int(bad.sum())
                r["price_nonpos"] = int((ok & ((o <= 0) | (h <= 0) | (lo <= 0) | (c <= 0))).sum())
                r["vo_neg"] = int((g["Vo"].to_numpy(float) < 0).sum())
            f = g["AdjFactor"].to_numpy(float)
            r["factor_not1"] = int((~np.isnan(f) & (f != 1.0)).sum())
        if kind == "master_hist":
            r["snapshots"] = int(g[date_col].nunique())
            if "Mkt" in g.columns:
                r["mkt"] = {str(k): int(v) for k, v in g["Mkt"].value_counts().sort_index().items()}
        rows.append(r)
    return rows


def adj_jumps(df: pd.DataFrame) -> Dict[int, dict]:
    """
    銘柄ごとに前の行からの調整後の終値の比が2倍以上・半分以下になった行を年ごとに数える（素の終値の比も並べる）。
    分割・併合の係数の抜けがあれば、調整後だけが飛ぶ。
    """
    x = df[["Code", "Date", "C", "AdjC"]].sort_values(["Code", "Date"], kind="stable")
    same = x["Code"].eq(x["Code"].shift())
    with np.errstate(invalid="ignore", divide="ignore"):
        la = np.log(x["AdjC"] / x["AdjC"].shift())
        lr = np.log(x["C"] / x["C"].shift())
    y = pd.to_datetime(x["Date"]).dt.year
    out: Dict[int, dict] = {}
    for year in sorted(y.unique()):
        m = (y == year) & same
        out[int(year)] = {"pairs": int((m & la.notna()).sum()),
                          "adj_jump": int((m & (la.abs() > JUMP)).sum()),
                          "raw_jump": int((m & (lr.abs() > JUMP)).sum())}
    return out


# --------------------------------------------------------------------------- #
# 種別ごとの変換
# --------------------------------------------------------------------------- #
def convert_kind(kind: str, tars_dir: str, raw_dir: str, trade_days: Sequence[dt.date],
                 out_dir: Optional[str]) -> dict:
    """1種別ぶん: 読む・突き合わせる・足す行を確かめる・（out_dir があれば）書く。件数の記録を返す。"""
    slug, date_col = SOURCES[kind]
    tmpl, tmpl_year = Template.from_raw(kind, raw_dir, date_col)
    cutoff = raw_first_date(raw_dir, kind, date_col)
    day_str = {d.isoformat() for d in trade_days}
    keep: Optional[Callable[[pd.DataFrame], pd.Series]] = None
    if kind == "master_hist":
        # 月末（取り込みの選び方）に加えて、data-raw にある日（2026年は月末より多い）も読んで突き合わせる
        raw_dates = set(pd.to_datetime(load_raw(raw_dir, kind, columns=[date_col])[date_col]).dt.strftime("%Y-%m-%d"))
        want = {d.isoformat() for d in month_ends(trade_days)} | raw_dates
        keep = lambda df: df["Date"].isin(want)  # noqa: E731
    elif kind == "margin":
        want = {d.isoformat() for d in JB.margin_candidates(list(trade_days))}
        keep = lambda df: df["Date"].isin(want)  # noqa: E731
    elif kind == "indices":
        # 取り込みが追ってきた指数のコードだけを足す。数えるのは一括の最後の日までに data-raw にあったコード（2026-12-14 の分から
        # 日々の取り込みに載る指数が 79 → 152 に増えた。プレミアムで API が返す指数が増えたためとみられる。増えたコードまで残すと、
        # 一括にしか無い昔の行が重なる期間に大量に出て、突き合わせが止まる。実験154 の1回目 run 49890144599）
        raw_codes = load_raw(raw_dir, kind, columns=["Code", "Date"])
        end = tars_last_date(tars_dir, slug)
        recent = set()
        if end is not None and len(raw_codes):
            after = pd.to_datetime(raw_codes["Date"]) > end
            recent = set(raw_codes.loc[after, "Code"].astype(str)) - set(raw_codes.loc[~after, "Code"].astype(str))
            raw_codes = raw_codes[~after]
        codes = set(raw_codes["Code"].astype(str))
        if recent:
            log(f"indices: 一括の最後の日（{end.date()}）より後に data-raw に出てきた指数のコード {len(recent)}本は足さない")
        keep = lambda df: df["Code"].isin(codes)  # noqa: E731
    log(f"{kind}: 一括を読む（{slug}）。data-raw の最初の日 {cutoff.date()}")
    bulk, stats = read_kind(kind, tars_dir, tmpl, day_str, keep)
    rec: dict = {"kind": kind, "cutoff": str(cutoff.date()), "template_year": tmpl_year, "read": dict(stats)}
    d = pd.to_datetime(bulk[date_col])
    rec["bulk_first"] = str(d.min().date()) if len(bulk) else None
    rec["bulk_last"] = str(d.max().date()) if len(bulk) else None

    # --- 株価: 調整後の値を作る（突き合わせ用 = 一括の全期間の係数 / 足す行 = data-raw の係数につなぐ） --- #
    if kind == "bars":
        full, info = data_store.readjust_bars(bulk)
        rec["readjust_bulk"] = {k: v for k, v in info.items() if k != "max_rel_diff"}
        bulk = full
        del full

    # --- 重なる期間の突き合わせ --- #
    last = min(d.max(), raw_last_date(raw_dir, kind, date_col))
    rec["overlap"] = [str(cutoff.date()), str(pd.Timestamp(last).date())]
    key = data_store.ROW_KEYS.get(kind)
    cols = [c for c in tmpl.columns]
    years = [y for y in raw_years(raw_dir, kind) if cutoff.year <= y <= pd.Timestamp(last).year]
    agg: dict = {"bulk": 0, "raw": 0, "both": 0, "bulk_only": 0, "raw_only": 0, "cols": {}, "by_year": {}}
    if key is None:
        agg.update({"uniq_bulk": 0, "uniq_raw": 0, "uniq_bulk_only": 0, "uniq_raw_only": 0})
    for y in years:
        r = pd.read_parquet(data_store.year_path(raw_dir, kind, y))
        r = r[[c for c in r.columns if c in tmpl.dtypes]]
        rd = pd.to_datetime(r[date_col], errors="coerce")
        r = r[(rd >= cutoff) & (rd <= last)]
        b = bulk[(d.dt.year == y) & (d >= cutoff) & (d <= last)]
        if kind == "master_hist":
            b = b[b[date_col].isin(set(pd.to_datetime(r[date_col])))]
        res = compare_keyed(b, r, list(key), cols) if key is not None else compare_rows(b, r, cols)
        agg["by_year"][str(y)] = {k: res[k] for k in ("bulk", "raw", "both", "bulk_only", "raw_only")}
        for k in ("bulk", "raw", "both", "bulk_only", "raw_only", "uniq_bulk", "uniq_raw", "uniq_bulk_only",
                  "uniq_raw_only"):
            if k in res and k in agg:
                agg[k] += res[k]
        for c, v in res["cols"].items():
            acc = agg["cols"].setdefault(c, {"same": 0, "fmt": 0, "both_na": 0, "one_na": 0, "empty_vs_na": 0,
                                             "diff": 0, "max_rel": 0.0})
            for k2 in ("same", "fmt", "both_na", "one_na", "empty_vs_na", "diff"):
                acc[k2] += v[k2]
            acc["max_rel"] = max(acc["max_rel"], v["max_rel"])
    rec["compare"] = agg

    # --- 足す行（data-raw の最初の日より前） --- #
    older = bulk[d < cutoff].copy()
    del bulk, d
    gc.collect()
    if kind == "bars":
        older, rec["boundary"] = bars_older(older, raw_dir, tmpl, cutoff)
        rec["adj_jumps_older"] = adj_jumps(older)
    older = older[tmpl.columns]
    rec["older_rows"] = int(len(older))
    rec["older_years"] = year_checks(kind, older, date_col)
    if out_dir is not None:
        rec["written"] = write_older(kind, older, raw_dir, out_dir, tmpl, date_col)
    return rec


def bars_older(older: pd.DataFrame, raw_dir: str, tmpl: Template, cutoff: pd.Timestamp) -> Tuple[pd.DataFrame, dict]:
    """
    足す株価の調整後の値を、data-raw の係数につないで作り直す（足した行と data-raw の行を同じ物差しにする）。
    一括の全期間の係数で作った値（突き合わせ用）との違いと、境目（足した最後の日 -> data-raw の最初の日）の比も数える。
    """
    cols = ["Date", "Code", "O", "H", "L", "C", "Vo", "Va", "AdjFactor"]
    raw = load_raw(raw_dir, "bars", columns=cols + ["AdjC"])
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw[raw["Date"] >= cutoff]
    panel = pd.concat([older[cols].assign(_old=True), raw[cols].assign(_old=False)], ignore_index=True)
    fixed, _ = data_store.readjust_bars(panel)
    del panel
    fixed = fixed[fixed["_old"]].drop(columns=["_old"])
    gc.collect()
    info: dict = {}
    adj = list(data_store.ADJ_PRICE) + list(data_store.ADJ_VOLUME)
    a = older.set_index(["Date", "Code"])[adj]
    b = fixed.set_index(["Date", "Code"])[adj].reindex(a.index)
    info["vs_bulk_factors"] = {c: compare_col(a[c].reset_index(drop=True), b[c].reset_index(drop=True))
                               for c in adj}
    out = older.drop(columns=adj).merge(fixed[["Date", "Code"] + adj], on=["Date", "Code"], how="left")
    # 境目: 足した最後の日と data-raw の最初の日の両方に値がある銘柄の、調整後の終値の比
    last_old = out["Date"].max()
    first_raw = raw["Date"].min()
    x = out[out["Date"] == last_old][["Code", "AdjC"]].merge(
        raw[raw["Date"] == first_raw][["Code", "AdjC"]], on="Code", suffixes=("_old", "_raw"))
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.log(x["AdjC_raw"] / x["AdjC_old"])
    info["boundary"] = {"last_old": str(last_old.date()), "first_raw": str(first_raw.date()),
                        "codes": int(lr.notna().sum()), "jump": int((lr.abs() > JUMP).sum()),
                        "abs_log_median": float(lr.abs().median()) if lr.notna().any() else None,
                        "abs_log_p99": float(lr.abs().quantile(0.99)) if lr.notna().any() else None}
    return out, info


def write_older(kind: str, older: pd.DataFrame, raw_dir: str, out_dir: str, tmpl: Template,
                date_col: str) -> List[dict]:
    """
    足す行を年別ファイルにする。data-raw の最初の年（足す行と data-raw の行が同じ年にある）は、data-raw の行の前に足して
    (日付, Code) の順に並べ直す。data-raw の行には手を入れない。型は data-raw にそろっていることを確かめてから書く。
    """
    written = []
    if not len(older):
        return written
    years = pd.to_datetime(older[date_col]).dt.year
    for year, part in older.groupby(years):
        p_out = data_store.year_path(out_dir, kind, int(year))
        p_raw = data_store.year_path(raw_dir, kind, int(year))
        n_raw = 0
        if os.path.exists(p_raw):
            raw = pd.read_parquet(p_raw)
            n_raw = len(raw)
            part = part[[c for c in raw.columns]]
            part = pd.concat([part, raw], ignore_index=True)
            order = [c for c in (date_col, "Code") if c in part.columns]
            part = part.sort_values(order, kind="stable").reset_index(drop=True)
            want = {c: str(t) for c, t in raw.dtypes.items()}
        else:
            want = tmpl.dtypes
        got = {c: str(t) for c, t in part.dtypes.items()}
        if got != want:
            bad = {c: (got.get(c), want.get(c)) for c in set(got) | set(want) if got.get(c) != want.get(c)}
            raise ConvertError(f"{kind}_{year}: 列の型が data-raw と違う {bad}")
        part.to_parquet(p_out, index=False, compression="zstd")
        written.append({"year": int(year), "rows": int(len(part)), "raw_rows": int(n_raw)})
    return written


def convert_calendar(tars_dir: str, raw_dir: str, out_dir: Optional[str]) -> Tuple[dict, List[dt.date]]:
    """カレンダー: 重なる日の区分の一致を数え、data-raw より前の日を足す。(記録, 一括の営業日)。"""
    cal = load_calendar(tars_dir)
    raw = pd.read_parquet(os.path.join(raw_dir, CALENDAR_FILE))
    raw_d = raw["Date"].astype(str).str.slice(0, 10)
    m = cal.merge(raw.assign(Date=raw_d)[["Date", "HolDiv"]], on="Date", how="inner", suffixes=("_b", "_r"))
    first = raw_d.min()
    older = cal[cal["Date"] < first]
    rec = {"bulk": [cal["Date"].min(), cal["Date"].max(), int(len(cal))],
           "raw": [first, raw_d.max(), int(len(raw))],
           "overlap_days": int(len(m)), "overlap_same": int((m["HolDiv_b"].astype(str) == m["HolDiv_r"].astype(str)).sum()),
           "older_days": int(len(older)),
           "older_by_year": {str(y): {"days": int(len(g)), "trading": int(g["HolDiv"].isin(trading_calendar.TRADING_DIV).sum())}
                             for y, g in older.groupby(older["Date"].str.slice(0, 4))}}
    days = trading_calendar.parse_rows(cal.to_dict("records"))
    if out_dir is not None:
        ext = pd.concat([older[["Date", "HolDiv"]].astype(object), raw[["Date", "HolDiv"]]], ignore_index=True)
        ext = ext.sort_values("Date", kind="stable").reset_index(drop=True)
        if list(ext.columns) != list(raw.columns):
            raise ConvertError(f"calendar の列が data-raw と違う {list(raw.columns)}")
        ext.to_parquet(os.path.join(out_dir, CALENDAR_FILE), index=False, compression="zstd")
        rec["written_days"] = int(len(ext))
    return rec, days


def copy_raw(raw_dir: str, out_dir: str) -> int:
    """data-raw の写しを作る（ファイルだけ。書き換えるのは写しの側）。"""
    os.makedirs(out_dir, exist_ok=True)
    if os.listdir(out_dir):
        raise ConvertError(f"--out が空ではない: {out_dir}")
    n = 0
    for name in sorted(os.listdir(raw_dir)):
        p = os.path.join(raw_dir, name)
        if os.path.isfile(p):
            shutil.copy2(p, os.path.join(out_dir, name))
            n += 1
    return n


# --------------------------------------------------------------------------- #
# 表示
# --------------------------------------------------------------------------- #
def print_record(rec: dict) -> None:
    k = rec["kind"]
    print(f"\n== {k}（data-raw の最初の日 {rec['cutoff']}・一括 {rec['bulk_first']}〜{rec['bulk_last']}）")
    rd = rec["read"]
    print("  読んだ: " + " / ".join(f"{a} {b:,}" for a, b in rd.items()))
    c = rec["compare"]
    print(f"  重なる期間 {rec['overlap'][0]}〜{rec['overlap'][1]}: 一括 {c['bulk']:,}行 / data-raw {c['raw']:,}行 / "
          f"両方 {c['both']:,} / 一括だけ {c['bulk_only']:,} / data-raw だけ {c['raw_only']:,}")
    if "uniq_raw" in c:
        print(f"  まったく同じ行の重なりを除くと: 一括 {c['uniq_bulk']:,}種 / data-raw {c['uniq_raw']:,}種 / 一括だけ "
              f"{c['uniq_bulk_only']:,} / data-raw だけ {c['uniq_raw_only']:,}")
    odd = {y: v for y, v in c["by_year"].items() if v["bulk_only"] or v["raw_only"]}
    if odd:
        print("  片方だけの行がある年: " + " ".join(f"{y}(一括だけ {v['bulk_only']:,}・data-raw だけ {v['raw_only']:,})"
                                          for y, v in odd.items()))
    for col, v in c["cols"].items():
        flag = "" if (v["diff"] == 0 and v["one_na"] == 0) else "  <-"
        mr = f" 相対差の最大 {v['max_rel']:.2e}" if v["diff"] and v["max_rel"] else ""
        print(f"    {col:<18} 一致 {v['same']:,} / 表記だけ {v['fmt']:,} / 両方欠測 {v['both_na']:,} / "
              f"片方だけ欠測 {v['one_na']:,}（空文字と欠測 {v['empty_vs_na']:,}） / 違う {v['diff']:,}{mr}{flag}")
    if "boundary" in rec:
        b = rec["boundary"]
        bd = b["boundary"]
        print(f"  境目 {bd['last_old']} -> {bd['first_raw']}: 銘柄 {bd['codes']:,} / 調整後の終値の比が2倍・半分を超える "
              f"{bd['jump']:,} / |log比| の中央値 {bd['abs_log_median']:.4f}・99% {bd['abs_log_p99']:.4f}")
        for col, v in b["vs_bulk_factors"].items():
            print(f"    足す行の {col}: data-raw の係数につないだ値と一括の係数だけの値 一致 {v['same']:,} / "
                  f"違う {v['diff']:,} / 片方だけ欠測 {v['one_na']:,}")
    if "adj_jumps_older" in rec:
        print("  足す期間の日々の比（調整後の終値が2倍・半分を超える行 / 素の終値で同じ） " + " ".join(
            f"{y}:{v['adj_jump']}/{v['raw_jump']}" for y, v in rec["adj_jumps_older"].items()))
    print(f"  足す行 {rec['older_rows']:,}")
    for r in rec["older_years"]:
        top = sorted(r["missing"].items(), key=lambda kv: -kv[1])[:3]
        extra = ""
        if "codes" in r:
            extra += f" 銘柄 {r['codes']:,}" + (f"（前年と共通 {r['common_prev']:,}）" if "common_prev" in r else "")
        if k == "bars":
            extra += (f" 四本値の大小の矛盾 {r['ohlc_bad']} / 0以下 {r['price_nonpos']} / 出来高が負 {r['vo_neg']} / "
                      f"係数≠1 {r['factor_not1']}")
        if k == "master_hist":
            extra += f" 時点 {r['snapshots']} / 市場区分 {r.get('mkt')}"
        print(f"    {r['year']}: {r['rows']:,}行 {r['days']}日{extra} / 欠測の多い列 "
              + ", ".join(f"{a} {b * 100:.1f}%" for a, b in top))
    if rec.get("written"):
        print("  書いた: " + " ".join(f"{w['year']}({w['rows']:,}行・うち data-raw {w['raw_rows']:,})" for w in rec["written"]))


#: 変換はしないが、実験が保管から読む一括（Run Experiment が一緒に取り出す）。売買内訳は実験154 の信用評価損益率の推定
#: （research/breakdown_archive.py が年別の breakdown_* にする。docs/MODEL_ADOPTION_RULES.md §129）
EXTRA_SOURCES = ("markets_breakdown",)


def source_names() -> List[str]:
    """変換が読む一括のファイルの名前の頭（tar の <slug>__*.tar）。Run Experiment が保管から取り出すものを決めるのに使う。"""
    return sorted({slug for slug, _ in SOURCES.values()} | {CALENDAR_SOURCE} | set(EXTRA_SOURCES))


def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if list(argv) == ["--list-sources"]:
        print("\n".join(source_names()))
        return 0
    ap = argparse.ArgumentParser(description="保管の一括ファイルを data-raw の形に直して古い年を足す（実験146）。"
                                             "--list-sources だけを渡すと、読む tar の名前の頭を1行ずつ出す")
    ap.add_argument("--tars", required=True, help="jq-archive の一括の tar を置いた場所")
    ap.add_argument("--raw", required=True, help="取り込み済みの data-raw（年別 parquet）")
    ap.add_argument("--out", default=None, help="data-raw の写しに古い年を足して書く場所（空であること）")
    ap.add_argument("--check-only", action="store_true", help="突き合わせだけ（何も書かない）")
    ap.add_argument("--kinds", default=",".join(KINDS), help="種別（カンマ区切り。既定は全部）")
    ap.add_argument("--report", default=None, help="件数の記録（JSON）を書く先")
    args = ap.parse_args(argv)
    kinds = [k for k in args.kinds.split(",") if k]
    unknown = [k for k in kinds if k not in SOURCES]
    if unknown:
        raise SystemExit(f"知らない種別: {unknown}")
    if not args.check_only and not args.out:
        raise SystemExit("--out か --check-only のどちらかが要る")
    out_dir = None if args.check_only else args.out
    t0 = time.time()
    if out_dir is not None:
        log(f"data-raw の写しを作る: {copy_raw(args.raw, out_dir)}ファイル")
    report: dict = {"tool": "jq_archive_convert/1", "kinds": {}}
    cal_rec, days = convert_calendar(args.tars, args.raw, out_dir)
    report["calendar"] = cal_rec
    print(f"\n== calendar 一括 {cal_rec['bulk'][0]}〜{cal_rec['bulk'][1]}（{cal_rec['bulk'][2]:,}日）/ data-raw "
          f"{cal_rec['raw'][0]}〜{cal_rec['raw'][1]}（{cal_rec['raw'][2]:,}日）/ 重なる {cal_rec['overlap_days']:,}日のうち区分が一致 "
          f"{cal_rec['overlap_same']:,} / 足す {cal_rec['older_days']:,}日")
    for kind in kinds:
        rec = convert_kind(kind, args.tars, args.raw, days, out_dir)
        report["kinds"][kind] = rec
        print_record(rec)
    report["seconds"] = round(time.time() - t0, 1)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1, default=str)
    log(f"終わり（{report['seconds']:.0f}秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
