#!/usr/bin/env python3
"""
学習と毎日の予測の特徴量を、2009年からのデータで作るための置き場（2026-12-19 から。docs/MODEL_ADOPTION_RULES.md §135-2）。

保管した J-Quants の一括（Release jq-archive の tar）を data-raw の形に直し（research/jq_archive_convert.py。実験146・152・160 と
同じ変換）、data-raw の写しに古い年を足した置き場 RAW_DIR（research/_data_ext/raw）を作る。build_dataset.py --data-dir に
この置き場を渡すと、2009年からの行と、昔の履歴まで見た値（進捗率の順位・増配からの日数・注意喚起からの日数など）の
学習データになる。実験160 の C の形（2009年〜の行・木500本）はこの値で学習・評価した。

運用者の選択（2026-12-19）:
  学習の形「7本とも C」（+10% の lgbm も）。学習データの値「予測も2009年〜で作る」: data-raw（2016-10〜）だけで作ると、履歴の
  長さで値が変わる列（進捗率の順位は 2024〜2026年の行の約3分の2、増配からの日数は約4分の1の行で値が違う）が、学習と予測で
  ずれる。学習（Retrain Weekly）と毎日の予測（Predict）の両方でこの置き場から特徴量を作り、そろえる

  python3 research/ext_data.py convert
      保管の tar（ARCHIVE_DIR）を直して RAW_DIR を作り直す。重なる期間の突き合わせが許せる範囲を外れたら止める
  python3 research/ext_data.py check --base research/_data/dataset.parquet [--replace]
      週次: 2009年〜の学習データ（EXT_DATASET）を確かめる。--replace なら、通ったときに research/_data/dataset.parquet と
      置き換える（そのあとの探索・学習はすべて 2009年〜の学習データを読む）

置き場は research/_data の外（research/_data_ext）に置く。Retrain Weekly・Predict が data-raw に上げるファイル
（research/_data/*.parquet）に、古い年が混ざらないようにするため。ログには件数・割合・日付だけを出す（銘柄・値は出さない）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DATA_DIR = os.path.join(HERE, "_data")
#: 保管の tar を置く所（Retrain Weekly・Predict の Download archive が取り出す。変換が読む種別だけ）
ARCHIVE_DIR = os.path.join(DATA_DIR, "jq_archive")
#: 置き場の根。research/_data の外
EXT_ROOT = os.path.join(HERE, "_data_ext")
#: data-raw の写しに古い年を足した置き場（build_dataset.py --data-dir に渡す）
RAW_DIR = os.path.join(EXT_ROOT, "raw")
#: 週次の 2009年〜の学習データ（build_dataset.py --data-dir RAW_DIR --out EXT_DATASET）
EXT_DATASET = os.path.join(EXT_ROOT, "dataset.parquet")
#: 変換の記録（件数だけ）
REPORT = os.path.join(EXT_ROOT, "convert.json")
#: 置き換える前の data-raw だけの学習データの控え（check --replace が置く）
BASE_COPY = os.path.join(EXT_ROOT, "dataset_base.parquet")

#: 変換の突き合わせの許せる範囲（実験146 の e146_old_data.ROW_TOL・VALUE_TOL と同じ）。重なる期間で、片方だけの行の割合と、
#: 列ごとの食い違い（違う・片方だけ欠測）の割合
ROW_TOL = 0.001
VALUE_TOL = 0.001

#: data-raw だけの学習データの最初の日（今までの本番の trainFrom）。これより後の行を data-raw だけの学習データと突き合わせる。
#: out-of-fold の窓の起点（train_production.OOF_FROM）と同じ日
BASE_START = "2018-04-03"
#: 2009年〜の学習データの最初の日の遅いほうの限り（2009-11-05 から始まる。これより遅ければ古い年が足されていない）
EXT_FIRST_BY = "2010-12-31"
#: BASE_START より前の行の数の下限（実験160 の表で 18,387行）。古い年が足りなければ止める
MIN_OLD_ROWS = 15000
#: BASE_START 以降で data-raw だけの学習データにだけある行の割合の上限（実験160 で 129行・0.58%。2018年の、足した株価で見ると
#: 直前に高値の更新があった行。docs/MODEL_ADOPTION_RULES.md §120-2）と、2009年〜の側にだけある行の割合の上限（実験160 で 0行）
MAX_BASE_ONLY = 0.01
MAX_EXT_ONLY = 0.001


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# 変換
# --------------------------------------------------------------------------- #
def conversion_problems(rep: dict) -> List[str]:
    """
    変換の記録（jq_archive_convert の --report）が許せる範囲か。外れた点の説明の一覧（空なら通る）。実験146 の
    e146_old_data.conversion_problems と同じ規則:
    - 重なる期間で、片方だけの行の割合が ROW_TOL 以下・列ごとの食い違い（違う・片方だけ欠測）の割合が VALUE_TOL 以下
      （株価の係数 AdjFactor は data-raw の 2016-10 が空なので「違う」だけを見る。空は 1 と同じ扱い）
    - 足す株価に、四本値の大小の矛盾・0以下の値・負の出来高が無い。境目で調整後の終値が2倍・半分を超える銘柄が2以下
    """
    import jq_archive_convert as JC

    out = []
    cal = rep.get("calendar") or {}
    if cal.get("overlap_same") != cal.get("overlap_days"):
        out.append("calendar: 重なる日の区分が違う")
    kinds = rep.get("kinds") or {}
    for kind in JC.KINDS:
        if kind not in kinds:
            out.append(f"{kind}: 変換の記録が無い")
    for kind, r in kinds.items():
        c = r.get("compare") or {}
        raw = int(c.get("raw") or 0)
        if raw == 0:
            out.append(f"{kind}: 重なる期間に data-raw の行が無い")
            continue
        if "uniq_raw" in c:
            rows_bad = (int(c.get("uniq_bulk_only", 0)) + int(c.get("uniq_raw_only", 0))) / max(1, int(c.get("uniq_raw", 0)))
        else:
            rows_bad = (int(c.get("bulk_only", 0)) + int(c.get("raw_only", 0))) / raw
        if rows_bad > ROW_TOL:
            out.append(f"{kind}: 片方だけの行が {rows_bad * 100:.3f}%")
        for col, v in (c.get("cols") or {}).items():
            n = sum(int(v.get(k, 0)) for k in ("same", "fmt", "both_na", "one_na", "diff"))
            bad = int(v.get("diff", 0)) + (0 if (kind == "bars" and col == "AdjFactor") else int(v.get("one_na", 0)))
            if n and bad / n > VALUE_TOL:
                out.append(f"{kind}.{col}: 食い違い {bad / n * 100:.3f}%")
        if kind == "bars":
            for y in r.get("older_years") or []:
                if y.get("ohlc_bad") or y.get("price_nonpos") or y.get("vo_neg"):
                    out.append(f"bars {y['year']}: 四本値の矛盾 {y.get('ohlc_bad')}・0以下 {y.get('price_nonpos')}・"
                               f"負の出来高 {y.get('vo_neg')}")
            b = ((r.get("boundary") or {}).get("boundary")) or {}
            if int(b.get("jump", 0)) > 2:
                out.append(f"bars: 境目で調整後の終値が2倍・半分を超える銘柄 {b.get('jump')}")
    return out


def convert(tars: str = ARCHIVE_DIR, raw: str = DATA_DIR, out: str = RAW_DIR, report: str = REPORT) -> dict:
    """保管の tar を直して out を作り直す（別のプロセスで回す。終われば使ったメモリが返る）。突き合わせが外れたら止める。"""
    if not os.path.isdir(tars) or not os.listdir(tars):
        raise SystemExit(f"保管の tar が無い: {tars}（Download archive の後で回す）")
    if not os.path.isdir(raw) or not any(n.startswith("bars_") for n in os.listdir(raw)):
        raise SystemExit(f"data-raw の株価が無い: {raw}（Download raw data の後で回す）")
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.dirname(report), exist_ok=True)
    t0 = time.time()
    rc = subprocess.run([sys.executable, os.path.join(HERE, "jq_archive_convert.py"), "--tars", tars, "--raw", raw,
                         "--out", out, "--report", report]).returncode
    if rc != 0:
        raise SystemExit(f"変換が失敗した（終了コード {rc}）")
    with open(report, encoding="utf-8") as fh:
        rep = json.load(fh)
    probs = conversion_problems(rep)
    older = {k: int(v.get("older_rows") or 0) for k, v in (rep.get("kinds") or {}).items()}
    log(f"変換が済んだ（{(time.time() - t0) / 60:.1f}分）/ 足した日 {int((rep.get('calendar') or {}).get('older_days') or 0):,}日 / "
        "足した行 " + " / ".join(f"{k} {n:,}" for k, n in older.items()))
    if probs:
        print("  変換の突き合わせが許せる範囲を外れた: " + " / ".join(probs))
        raise SystemExit("変換の突き合わせが許せる範囲を外れた（2009年〜の置き場は使わない）")
    print(f"  変換の突き合わせ: 許せる範囲（片方だけの行 ≤ {ROW_TOL * 100:g}%・列の食い違い ≤ {VALUE_TOL * 100:g}%）")
    return {"older_rows": older, "minutes": round((time.time() - t0) / 60, 1)}


# --------------------------------------------------------------------------- #
# 週次の学習データの確かめ
# --------------------------------------------------------------------------- #
def load(path: str) -> pd.DataFrame:
    ds = pd.read_parquet(path)
    ds["Date"] = pd.to_datetime(ds["Date"]).astype("datetime64[ns]")
    ds["Code"] = ds["Code"].astype(str)
    return ds.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)


def check(ext: pd.DataFrame, base: pd.DataFrame, cols: List[str], start: str = BASE_START) -> dict:
    """
    2009年〜の学習データ（ext）の確かめ。値は返さない（件数・割合・日付だけ）。problems が空なら通る。
      行: 同じ（銘柄・日）の重なりが無い。最初の日が EXT_FIRST_BY 以前で、start より前の行が MIN_OLD_ROWS 以上
      列: 学習する列（cols）がそろっている
      ラベル: label が本番の +10% の定義（label_specs）と全行一致
      data-raw だけの学習データ（base）と start 以降で突き合わせる: 片方だけの行の割合（MAX_BASE_ONLY・MAX_EXT_ONLY 以下）、
        同じ行のラベルが一致。列ごとの値の違う行は数えて出すだけ（履歴の長さで値が変わる列は違ってよい）
    """
    import label_specs as LS

    probs: List[str] = []
    s = pd.Timestamp(start)
    out: Dict = {"rows": int(len(ext)), "from": str(ext["Date"].min().date()), "to": str(ext["Date"].max().date())}
    out["dup_keys"] = int(ext.duplicated(["Code", "Date"]).sum())
    if out["dup_keys"]:
        probs.append(f"同じ（銘柄・日）の行が {out['dup_keys']}行")
    missing = [c for c in cols if c not in ext.columns]
    out["missing_cols"] = len(missing)
    if missing:
        probs.append(f"学習する列が {len(missing)}本無い（{', '.join(missing[:5])}）")
    have = pd.to_numeric(ext["label"], errors="coerce") if "label" in ext.columns else pd.Series(np.nan, index=ext.index)
    try:
        want = LS.labels(ext, "lgbm")
    except ValueError as exc:
        want = None
        probs.append(f"ラベルを確かめられない（{exc}）")
    if want is not None:
        same = (want.isna() & have.isna()) | (want.notna() & have.eq(want))
        out["label_mismatch"] = int((~same).sum())
        if out["label_mismatch"]:
            probs.append(f"label が本番の +10% の定義と合わない行が {out['label_mismatch']}行")
    else:
        out["label_mismatch"] = -1
    out["label_na"] = int(have.isna().sum())
    if out["label_na"]:
        probs.append(f"ラベルの無い行が {out['label_na']}行（学習用の学習データにラベル未確定の行は入れない）")
    old = int((ext["Date"] < s).sum())
    out["rows_before_start"] = old
    if ext["Date"].min() > pd.Timestamp(EXT_FIRST_BY):
        probs.append(f"最初の日が {out['from']}（古い年が足されていない）")
    if old < MIN_OLD_ROWS:
        probs.append(f"{start} より前の行が {old:,}行（{MIN_OLD_ROWS:,}行に足りない）")
    y = ext["Date"].dt.year
    out["years"] = {int(k): int(v) for k, v in y.value_counts().sort_index().items()}
    e = ext[ext["Date"] >= s]
    b = base[base["Date"] >= s]
    m = e[["Code", "Date", "label"]].merge(b[["Code", "Date", "label"]], on=["Code", "Date"], how="outer",
                                           suffixes=("_e", "_b"), indicator=True)
    both = m[m["_merge"] == "both"]
    out["vs_base"] = {"both": int(len(both)), "ext_only": int((m["_merge"] == "left_only").sum()),
                      "base_only": int((m["_merge"] == "right_only").sum()), "base_rows": int(len(b))}
    vb = out["vs_base"]
    if vb["base_rows"] == 0:
        probs.append(f"data-raw だけの学習データに {start} 以降の行が無い")
    else:
        if vb["base_only"] / vb["base_rows"] > MAX_BASE_ONLY:
            probs.append(f"data-raw だけの学習データにだけある行が {vb['base_only']:,}行（{vb['base_only'] / vb['base_rows'] * 100:.2f}%）")
        if vb["ext_only"] / vb["base_rows"] > MAX_EXT_ONLY:
            probs.append(f"2009年〜の側にだけある行が {vb['ext_only']:,}行（{vb['ext_only'] / vb['base_rows'] * 100:.2f}%）")
    lab_bad = int((pd.to_numeric(both["label_e"], errors="coerce") != pd.to_numeric(both["label_b"], errors="coerce")).sum())
    out["vs_base"]["label_mismatch"] = lab_bad
    if lab_bad:
        probs.append(f"同じ行でラベルが data-raw だけの学習データと違う行が {lab_bad}行")
    use = [c for c in cols if c in e.columns and c in b.columns]
    mm = e[["Code", "Date"] + use].merge(b[["Code", "Date"] + use], on=["Code", "Date"], how="inner", suffixes=("__e", "__b"))
    diffs = {}
    for c in use:
        x = pd.to_numeric(mm[c + "__e"], errors="coerce").to_numpy(dtype=float)
        z = pd.to_numeric(mm[c + "__b"], errors="coerce").to_numpy(dtype=float)
        n_bad = int((~np.isclose(x, z, rtol=1e-6, atol=1e-9, equal_nan=True)).sum())
        if n_bad:
            diffs[c] = n_bad
    out["vs_base"]["cols_same"] = int(len(use) - len(diffs))
    out["vs_base"]["cols_diff"] = dict(sorted(diffs.items(), key=lambda kv: -kv[1]))
    out["problems"] = probs
    return out


def print_check(chk: dict, top: int = 25) -> None:
    print(f"\n■ 2009年〜の学習データの確かめ: {chk['rows']:,}行（{chk['from']}〜{chk['to']}）/ {BASE_START} より前 "
          f"{chk['rows_before_start']:,}行 / 同じ（銘柄・日）の重なり {chk['dup_keys']} / 無い列 {chk['missing_cols']} / "
          f"本番の +10% の定義と合わないラベル {chk['label_mismatch']}・ラベルの無い行 {chk['label_na']}")
    print("  年ごとの行: " + " ".join(f"{y}:{n:,}" for y, n in chk["years"].items()))
    v = chk["vs_base"]
    print(f"  {BASE_START} 以降を data-raw だけの学習データと比べる: 両方 {v['both']:,} / 2009年〜の側だけ {v['ext_only']:,} / "
          f"data-raw の側だけ {v['base_only']:,} / 同じ行のラベルの違い {v['label_mismatch']} / 値がすべての行で同じ列 "
          f"{v['cols_same']}本・違う行のある列 {len(v['cols_diff'])}本（履歴の長さで値が変わる列。違ってよい）")
    for c, n in list(v["cols_diff"].items())[:top]:
        print(f"    {c:<32} 違う行 {n:,}")
    print("  判定: " + ("通る" if not chk["problems"] else "止める（" + " / ".join(chk["problems"]) + "）"))


def replace(ext_path: str = EXT_DATASET, dest: str = os.path.join(DATA_DIR, "dataset.parquet"),
            base_copy: str = BASE_COPY) -> None:
    """dest（data-raw だけの学習データ）を base_copy に控え、ext_path を dest に置く（_meta.json も）。"""
    meta = lambda p: os.path.splitext(p)[0] + "_meta.json"  # noqa: E731
    if os.path.exists(dest):
        shutil.copy2(dest, base_copy)
    os.replace(ext_path, dest)
    if os.path.exists(meta(ext_path)):
        os.replace(meta(ext_path), meta(dest))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="学習と予測の特徴量を 2009年からのデータで作るための置き場（research/_data_ext）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="保管の tar を直して research/_data_ext/raw を作り直す")
    c.add_argument("--tars", default=ARCHIVE_DIR)
    c.add_argument("--raw", default=DATA_DIR)
    c.add_argument("--out", default=RAW_DIR)
    c.add_argument("--report", default=REPORT)
    k = sub.add_parser("check", help="週次: 2009年〜の学習データを確かめる（--replace なら通ったときに置き換える）")
    k.add_argument("--ext", default=EXT_DATASET)
    k.add_argument("--base", default=os.path.join(DATA_DIR, "dataset.parquet"))
    k.add_argument("--features", default=None, help="学習する列のプリセット（既定は features.DEFAULT_PRESET）")
    k.add_argument("--replace", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "convert":
        convert(args.tars, args.raw, args.out, args.report)
        return 0
    import features as F

    cols = F.columns(args.features or F.DEFAULT_PRESET)
    for p in (args.ext, args.base):
        if not os.path.exists(p):
            raise SystemExit(f"学習データが無い: {p}")
    chk = check(load(args.ext), load(args.base), cols)
    print_check(chk)
    if chk["problems"]:
        raise SystemExit("2009年〜の学習データの確かめが通らない（置き換えない）")
    if args.replace:
        replace(args.ext, args.base)
        log(f"{os.path.relpath(args.base, os.path.dirname(HERE))} を 2009年〜の学習データに置き換えた（前のものは "
            f"{os.path.relpath(BASE_COPY, os.path.dirname(HERE))}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
