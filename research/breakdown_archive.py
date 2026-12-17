#!/usr/bin/env python3
"""
保管（jq-archive）の売買内訳（/markets/breakdown）の一括から、信用評価損益率の推定に使う列だけを年別の parquet にする
（実験154。docs/MODEL_ADOPTION_RULES.md §129・research/margin_pl.py の method="breakdown"）。検証用。本番では使わない。

売買内訳はプレミアム専用（前の契約では 403）で、日々の取り込み（data-raw）には無い。保管の一括は 2015-04 から
（docs/JQ_ARCHIVE.md）。中身は銘柄ごと・日ごとに、売買を現物・空売り・信用新規・信用返済に分けた約定代金と株数。
買いの合計（現物買い＋信用新規買い＋信用返済買い）は日足の売買代金・出来高と全行一致する（2026-12-01〜11 の 37,859行。
2026-12-16 に確かめた）。ここでは信用新規買い（MrgnBuyNewVa・MrgnBuyNewVo）と信用返済売り（MrgnSellCloseVa・MrgnSellCloseVo）
の約定代金と株数だけを残す。

  python3 research/breakdown_archive.py --tars DIR --out DIR [--calendar PATH]

tar の中身は MANIFEST.json の SHA-256 と行数で確かめる（jq_archive_convert.iter_csv。合わなければ止める）。
ログには件数・日付・割合だけを出す（値は出さない）。
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jq_archive_convert as JC  # noqa: E402

SLUG = "markets_breakdown"
VALUE_COLS = ("MrgnBuyNewVa", "MrgnBuyNewVo", "MrgnSellCloseVa", "MrgnSellCloseVo")
COLS = ("Date", "Code") + VALUE_COLS
PREFIX = "breakdown"


#: 売買内訳の約定代金の7列（現物売り・空売り（信用以外）・信用新規売り・信用返済売り・現物買い・信用新規買い・信用返済買い）。
#: 買いの3列の合計と売りの4列の合計は、どちらもその日の売買代金（実験155 が使う）
ALL_VALUE_COLS = ("LongSellVa", "ShrtNoMrgnVa", "MrgnSellNewVa", "MrgnSellCloseVa", "LongBuyVa", "MrgnBuyNewVa",
                  "MrgnBuyCloseVa")


def read(tars_dir: str, calendar: Optional[pd.DataFrame] = None, value_cols=VALUE_COLS, since: str = "") -> tuple:
    """
    保管の売買内訳を読み、(表, 集計) を返す。表の列は Date（Timestamp）・Code（文字列）・value_cols（既定は信用新規買い・
    信用返済売りの約定代金と株数）。since（YYYY-MM-DD）を渡すと、その日より前の行は読んだそばから捨てる（実験155）。
    calendar（Date・HolDiv）を渡すと、暦の範囲の中で営業日でない日付の行を外す（範囲の外の行は外さずに数える）。
    """
    value_cols = tuple(value_cols)
    cols = ("Date", "Code") + value_cols
    paths = JC.tar_paths(tars_dir, SLUG)
    if not paths:
        raise SystemExit(f"売買内訳の tar（{SLUG}__*.tar）が {tars_dir} に無い")
    parts, files = [], 0
    for _, df in JC.iter_csv(paths, usecols=list(cols)):
        if since:
            df = df[df["Date"].astype(str).str.strip().str[:10] >= since]
        parts.append(df)
        files += 1
    bd = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(cols))
    stats = {"tars": len(paths), "files": files, "read_rows": int(len(bd))}
    bd["Code"] = bd["Code"].astype(str).str.strip()
    bd["Date"] = pd.to_datetime(bd["Date"], errors="coerce")
    stats["bad_date"] = int(bd["Date"].isna().sum())
    bd = bd.dropna(subset=["Date"])
    for c in value_cols:
        s = bd[c].astype(str).str.strip()
        v = pd.to_numeric(s.where(s != "", np.nan), errors="coerce")
        stats[f"nonnumeric_{c}"] = int((v.isna() & (s != "")).sum())
        stats[f"empty_{c}"] = int((s == "").sum())
        stats[f"negative_{c}"] = int((v < 0).sum())
        bd[c] = v
    # historical と live の重なり（同じ銘柄・日付）は後に読んだ方を使う（数を出す）
    before = len(bd)
    bd = bd.drop_duplicates(["Code", "Date"], keep="last")
    stats["duplicates"] = int(before - len(bd))
    if calendar is not None and len(calendar):
        key = [k for k in ("HolDiv", "HolidayDivision", "HolidayDiv") if k in calendar.columns][0]
        cd = pd.to_datetime(calendar["Date"])
        td = pd.DatetimeIndex(cd[calendar[key].astype(str).isin(["1", "2"])])
        inside = bd["Date"].between(cd.min(), cd.max())
        off = inside & ~bd["Date"].isin(td)
        stats["non_trading_rows"] = int(off.sum())
        stats["outside_calendar_rows"] = int((~inside).sum())
        bd = bd[~off]
    bd = bd.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)
    stats["rows"] = int(len(bd))
    stats["days"] = int(bd["Date"].nunique())
    stats["first"] = str(bd["Date"].min().date()) if len(bd) else None
    stats["last"] = str(bd["Date"].max().date()) if len(bd) else None
    stats["codes"] = int(bd["Code"].nunique())
    if "MrgnBuyNewVo" in bd.columns:
        stats["zero_new_buy_rows"] = int((bd["MrgnBuyNewVo"].fillna(0) <= 0).sum())
    return bd[list(cols)], stats


def write_years(bd: pd.DataFrame, out_dir: str) -> dict:
    """年別の breakdown_YYYY.parquet を書く（Date は data-raw と同じ YYYY-MM-DD の文字列）。年ごとの行数を返す。"""
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for y, part in bd.groupby(bd["Date"].dt.year):
        p = part.copy()
        p["Date"] = p["Date"].dt.strftime("%Y-%m-%d")
        p.to_parquet(os.path.join(out_dir, f"{PREFIX}_{int(y)}.parquet"), index=False, compression="zstd")
        out[int(y)] = int(len(p))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="保管の売買内訳を年別の parquet にする（実験154）")
    ap.add_argument("--tars", required=True, help="jq-archive の tar を置いた場所")
    ap.add_argument("--out", required=True, help="breakdown_YYYY.parquet を書く場所（学習データを作る data_dir）")
    ap.add_argument("--calendar", default="", help="calendar.parquet（営業日以外の日付の行を外す。省略可）")
    args = ap.parse_args(argv)
    cal = pd.read_parquet(args.calendar) if args.calendar else None
    bd, st = read(args.tars, cal)
    years = write_years(bd, args.out)
    print(f"[breakdown] tar {st['tars']}・中身 {st['files']:,} / 読んだ {st['read_rows']:,}行 / 重なり {st['duplicates']:,} / "
          f"営業日以外 {st.get('non_trading_rows', 0):,} / 暦の範囲の外 {st.get('outside_calendar_rows', 0):,} / "
          f"日付が読めない {st['bad_date']:,}")
    print(f"[breakdown] {st['first']}〜{st['last']} / {st['days']:,}日 / {st['codes']:,}銘柄 / {st['rows']:,}行 / "
          f"信用新規買い 0株の行 {st['zero_new_buy_rows'] / max(st['rows'], 1) * 100:.1f}%")
    print("[breakdown] 数でない値: " + " / ".join(f"{c} {st[f'nonnumeric_{c}']:,}（空 {st[f'empty_{c}']:,}・負 "
                                               f"{st[f'negative_{c}']:,}）" for c in VALUE_COLS))
    print("[breakdown] 年ごとの行: " + " ".join(f"{y}:{n:,}" for y, n in years.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
