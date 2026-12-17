#!/usr/bin/env python3
"""
週次の信用残から作る8列（実験156。docs/MODEL_ADOPTION_RULES.md §131）。build_dataset.MARGIN_WEEKLY（既定は空で本番は作らない）。

経緯（2026-12-17）: 実験155（§130）の15項目のうち、週次の信用残で過去の分も作れて、今の420列に無い8項目を足すと +10% の lgbm が
良くなるかを確かめる。運用者の依頼「週次の8項目を足すA/B実験を設計してください」→ 選択「C」（2009年〜の腕だけ）・「+10% の lgbm だけ」・
「実験152 のまま」。

列（週次の信用残の行ごとに作り、credit_ratio と同じく基準日の翌週の第2営業日から使う。21日より古い値は使わない）
  mrgw_long_days     買い残 ÷ 基準日までの20営業日の平均出来高
  mrgw_short_days    売り残 ÷ 同じ平均出来高
  mrgw_long_mcap     買い残 × 候補日の終値 ÷ 時価総額（候補日。実験155 の long_mcap と同じ式）
  mrgw_long_chg_1w   買い残の1つ前の基準日からの増減率（1つ前が 10日より前なら欠測。週が抜けた 14日を1週と数えない）
  mrgw_long_chg_4w   買い残の4つ前の基準日からの増減率（4つ前が 32日より前なら欠測。週が抜けると 35日になる）
  mrgw_short_chg_1w  売り残の同じ増減率
  mrgw_short_chg_4w  売り残の同じ増減率
  mrgw_ratio_chg_1w  信用倍率（買い残 ÷ 売り残）の1つ前の基準日からの変化（対数。10日まで）

単位: 株数・出来高・終値は日足の調整倍率で今の単位にそろえる（margin_pl.price_frame の G。信用残の株数は権利落ち日に分割後の単位に
なる。§129）。分母が 0 株のときは欠測（0 や無限大で埋めない）。
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

import availability as AV
import margin_pl as MPL

COLUMNS = ("mrgw_long_days", "mrgw_short_days", "mrgw_long_mcap", "mrgw_long_chg_1w", "mrgw_long_chg_4w",
           "mrgw_short_chg_1w", "mrgw_short_chg_4w", "mrgw_ratio_chg_1w")
#: credit_ratio と同じ。公表から21日を超えて古い週の値は使わない
TOLERANCE_DAYS = 21
#: 1つ前の基準日が離れすぎていたら（週が抜けている）1週の比を出さない。ふつうは 7日、年末年始や連休で週の最後の営業日が
#: ずれても 10日まで。週が1つ抜けると 13日以上になる
GAP_1W_DAYS = 10
#: 4つ前の基準日が離れすぎていたら4週の比を出さない。ふつうは 28日（連休で ±3日）。間の週が1つ抜けると 35日になる
GAP_4W_DAYS = 32
#: 平均出来高の日数（基準日を含む、その銘柄の直近の営業日）
VOL_DAYS = 20


def _ns(x) -> pd.Series:
    return pd.to_datetime(x).astype("datetime64[ns]")


def weekly_table(margin: pd.DataFrame, pf: pd.DataFrame) -> pd.DataFrame:
    """
    週次の信用残の行ごとに、今の単位の株数と、候補日によらない7列を作る（mrgw_long_mcap は候補日の値が要るので attach で作る）。
    pf は margin_pl.price_frame の形（Code, Date, close, G, cum_vo）。基準日の G と出来高は、基準日以前で最後の日足の値を使う。
    返す表: Date, Code, L, S（今の単位の株数）と7列。行は銘柄・基準日の順。
    """
    need = {"Date", "Code", "LongVol", "ShrtVol"}
    miss = need - set(margin.columns)
    if miss:
        raise ValueError(f"信用残に {sorted(miss)} が無い")
    m = margin[["Date", "Code", "LongVol", "ShrtVol"]].copy()
    m["Code"] = m["Code"].astype(str)
    m["Date"] = _ns(m["Date"])
    if m.duplicated(["Code", "Date"]).any():
        raise ValueError("信用残に同じ銘柄・基準日の行が2つ以上ある")
    m = m.sort_values(["Code", "Date"], kind="mergesort").reset_index(drop=True)
    p = pf[["Code", "Date", "G", "cum_vo"]].copy()
    p["Code"] = p["Code"].astype(str)
    p["Date"] = _ns(p["Date"])
    p = p.sort_values(["Code", "Date"], kind="mergesort").reset_index(drop=True)
    # 20営業日前（その銘柄の日足で20本前）の出来高の累計。差を20で割ると、基準日までの20本の平均（今の単位）
    p["cum_vo_lag"] = p.groupby("Code", sort=False)["cum_vo"].shift(VOL_DAYS)
    p["vol20"] = (p["cum_vo"] - p["cum_vo_lag"]) / VOL_DAYS
    j = pd.merge_asof(m.sort_values("Date", kind="mergesort"), p[["Code", "Date", "G", "vol20"]].sort_values("Date", kind="mergesort"),
                      on="Date", by="Code", direction="backward")
    j = j.sort_values(["Code", "Date"], kind="mergesort").reset_index(drop=True)
    G = j["G"].to_numpy(float)
    lv = pd.to_numeric(j["LongVol"], errors="coerce").to_numpy(float)
    sv = pd.to_numeric(j["ShrtVol"], errors="coerce").to_numpy(float)
    ok_g = np.isfinite(G) & (G > 0)
    j["L"] = np.where(ok_g & np.isfinite(lv) & (lv >= 0), lv / np.where(ok_g, G, 1.0), np.nan)
    j["S"] = np.where(ok_g & np.isfinite(sv) & (sv >= 0), sv / np.where(ok_g, G, 1.0), np.nan)
    v20 = j["vol20"].to_numpy(float)
    ok_v = np.isfinite(v20) & (v20 > 0)
    j["mrgw_long_days"] = np.where(ok_v, j["L"].to_numpy(float) / np.where(ok_v, v20, 1.0), np.nan)
    j["mrgw_short_days"] = np.where(ok_v, j["S"].to_numpy(float) / np.where(ok_v, v20, 1.0), np.nan)
    g = j.groupby("Code", sort=False)
    d = j["Date"]

    def change(col: str, k: int, gap: int) -> np.ndarray:
        cur = j[col].to_numpy(float)
        prev = g[col].shift(k).to_numpy(float)
        pd_ = g["Date"].shift(k)
        near = ((d - pd_).dt.days <= gap).to_numpy()
        ok = near & np.isfinite(cur) & np.isfinite(prev) & (prev > 0)
        return np.where(ok, cur / np.where(ok, prev, 1.0) - 1.0, np.nan)

    j["mrgw_long_chg_1w"] = change("L", 1, GAP_1W_DAYS)
    j["mrgw_long_chg_4w"] = change("L", 4, GAP_4W_DAYS)
    j["mrgw_short_chg_1w"] = change("S", 1, GAP_1W_DAYS)
    j["mrgw_short_chg_4w"] = change("S", 4, GAP_4W_DAYS)
    L, S = j["L"].to_numpy(float), j["S"].to_numpy(float)
    ok_r = np.isfinite(L) & np.isfinite(S) & (L > 0) & (S > 0)
    j["_ratio"] = np.where(ok_r, L / np.where(ok_r, S, 1.0), np.nan)
    r = j["_ratio"].to_numpy(float)
    r1 = g["_ratio"].shift(1).to_numpy(float)
    near1 = ((d - g["Date"].shift(1)).dt.days <= GAP_1W_DAYS).to_numpy()
    ok_rc = near1 & np.isfinite(r) & np.isfinite(r1) & (r > 0) & (r1 > 0)
    j["mrgw_ratio_chg_1w"] = np.where(ok_rc, np.log(np.where(ok_rc, r, 1.0) / np.where(ok_rc, r1, 1.0)), np.nan)
    keep = ["Date", "Code", "L", "S"] + [c for c in COLUMNS if c != "mrgw_long_mcap"]
    return j[keep]


def attach(samples: pd.DataFrame, table: pd.DataFrame, pf: pd.DataFrame, days: Optional[Sequence]) -> pd.DataFrame:
    """
    学習データの行（Code, Date, market_cap）に8列を付ける。行の並びとほかの列は変えない。
    週の行は AV.margin_available（基準日の翌週の第2営業日）から使い、21日より古い週は使わない（credit_ratio と同じ）。
    mrgw_long_mcap = 今の単位の買い残 × 候補日の今の単位の終値 ÷（時価総額 × 1e8）。積は単位によらず、その日の円の金額になる。
    """
    out = samples.copy()
    for c in COLUMNS:
        out[c] = np.nan
    if not len(table) or not len(out):
        return out
    t = table.copy()
    t["_avail"] = AV.margin_available(t, days)
    t = t.dropna(subset=["_avail"])
    t["_avail"] = _ns(t["_avail"])
    left = pd.DataFrame({"_i": np.arange(len(out)), "Code": out["Code"].astype(str).to_numpy(), "Date": _ns(out["Date"]).to_numpy()})
    cols = ["L"] + [c for c in COLUMNS if c != "mrgw_long_mcap"]
    j = pd.merge_asof(left.sort_values("Date", kind="mergesort"),
                      t[["_avail", "Code", *cols]].sort_values("_avail", kind="mergesort"),
                      left_on="Date", right_on="_avail", by="Code", direction="backward", allow_exact_matches=True,
                      tolerance=pd.Timedelta(days=TOLERANCE_DAYS))
    j = j.sort_values("_i", kind="mergesort")
    for c in cols:
        if c != "L":
            out[c] = j[c].to_numpy(float)
    px = pf[["Code", "Date", "close"]].copy()
    px["Code"] = px["Code"].astype(str)
    px["Date"] = _ns(px["Date"])
    k = pd.merge_asof(left.sort_values("Date", kind="mergesort"), px.sort_values("Date", kind="mergesort"), on="Date", by="Code",
                      direction="backward").sort_values("_i", kind="mergesort")
    close = k["close"].to_numpy(float)
    L = j["L"].to_numpy(float)
    cap = pd.to_numeric(out["market_cap"], errors="coerce").to_numpy(float) if "market_cap" in out.columns else np.full(len(out), np.nan)
    ok = np.isfinite(L) & np.isfinite(close) & np.isfinite(cap) & (cap > 0) & (close > 0)
    out["mrgw_long_mcap"] = np.where(ok, L * close / np.where(ok, cap * 1e8, 1.0), np.nan)
    return out


def price_frame(bars: pd.DataFrame) -> pd.DataFrame:
    """margin_pl.price_frame（売買内訳なし）。今の単位の終値・G・出来高の累計だけを使う。"""
    return MPL.price_frame(bars, None)
