#!/usr/bin/env python3
"""
週次の信用残から作る8列（実験156。docs/MODEL_ADOPTION_RULES.md §131）。build_dataset.MARGIN_WEEKLY が版を選ぶ。
2026-12-19（土）の週次から、第2版（COLUMNS_V2。実験158・§133-1）が本番の列（features.GROUPS["margin_weekly"]）。
運用者（2026-12-18）「すいません、今晩の更新から428特徴量でお願いします。」。第1版は終わった実験の作り直しだけに残す。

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

第2版（version=2。実験158・docs/MODEL_ADOPTION_RULES.md §133）: 運用者の依頼（2026-12-18）「信用取引系の特徴量9列ですが、その生の値
よりかは前日との変化率のほうが大事かと思います。…0や無限大（算出不可）のようなことも起きえるので確認とそれを受けて、各列における
変化率の定義を決めましょう」。週次の信用残の前の週が 0 株の組が、売り残で週の組の 34.9%（候補の行で約2割）あり、今の式（今÷前−1・
倍率の対数の差）ではそこが欠測になる（買い残は 0.9%）。選択（AskUserQuestion）: 間隔「前週比と4週前比」・残の式「対称な増減率」・
倍率の変化「売りの割合の差」・生の値「残して変化率も使う」。生の値の3列（日数2・時価総額比）は第1版と同じで、変化の5列を置き換える
  mrgw_long_sym_1w   買い残の対称な増減率 (今−前)÷((今+前)÷2)。−2〜+2。0→正は +2、正→0 は −2、0→0 は 0（変化なし）。
                     1つ前の基準日が10日より前（週が抜けた）なら欠測
  mrgw_long_sym_4w   同じ式の4つ前の基準日との比（32日まで）
  mrgw_short_sym_1w  売り残の同じ式（1つ前）
  mrgw_short_sym_4w  売り残の同じ式（4つ前）
  mrgw_sshare_chg_1w 売りの割合 売り残÷(買い残+売り残) の1つ前の基準日との差（−1〜+1。10日まで）。売り残が 0 株でも作れ、どちらかの
                     週で買い残と売り残がともに 0 株なら欠測
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

import availability as AV
import margin_pl as MPL

COLUMNS = ("mrgw_long_days", "mrgw_short_days", "mrgw_long_mcap", "mrgw_long_chg_1w", "mrgw_long_chg_4w",
           "mrgw_short_chg_1w", "mrgw_short_chg_4w", "mrgw_ratio_chg_1w")
#: 第2版（実験158）。生の値の3列は同じで、変化の5列を対称な増減率と売りの割合の差に置き換える
COLUMNS_V2 = ("mrgw_long_days", "mrgw_short_days", "mrgw_long_mcap", "mrgw_long_sym_1w", "mrgw_long_sym_4w",
              "mrgw_short_sym_1w", "mrgw_short_sym_4w", "mrgw_sshare_chg_1w")
VERSIONS = (1, 2)


def columns(version: int = 1) -> tuple:
    """版ごとの8列。1 = 実験156 の作り、2 = 実験158 の作り。"""
    if version not in VERSIONS:
        raise ValueError(f"週次の信用残の列の版は {VERSIONS} のどれか: {version!r}")
    return COLUMNS if version == 1 else COLUMNS_V2


def sym_change(cur: np.ndarray, prev: np.ndarray, near: np.ndarray) -> np.ndarray:
    """
    対称な増減率 (今−前)÷((今+前)÷2)。−2〜+2。0→正は +2、正→0 は −2、0→0 は 0（変化なし）。
    前の週が近くに無い（near が偽）・どちらかが欠測・負の株数は欠測。無限大は出ない。
    """
    cur, prev = np.asarray(cur, dtype=float), np.asarray(prev, dtype=float)
    ok = np.asarray(near, dtype=bool) & np.isfinite(cur) & np.isfinite(prev) & (cur >= 0) & (prev >= 0)
    tot = np.where(ok, cur + prev, 0.0)
    pos = ok & (tot > 0)
    out = np.where(pos, (cur - prev) / np.where(pos, tot / 2.0, 1.0), np.nan)
    return np.where(ok & (tot == 0), 0.0, out)


def share_diff(lc: np.ndarray, sc: np.ndarray, lp: np.ndarray, sp: np.ndarray, near: np.ndarray) -> np.ndarray:
    """
    売りの割合 売り残÷(買い残+売り残) の差（今 − 前）。−1〜+1。売り残が 0 株でも作れる。どちらかの週で買い残と売り残がともに 0 株・
    前の週が近くに無い・欠測・負の株数は欠測。
    """
    lc, sc, lp, sp = (np.asarray(x, dtype=float) for x in (lc, sc, lp, sp))
    ok = (np.asarray(near, dtype=bool) & np.isfinite(lc) & np.isfinite(sc) & np.isfinite(lp) & np.isfinite(sp)
          & (lc >= 0) & (sc >= 0) & (lp >= 0) & (sp >= 0))
    tc, tp = np.where(ok, lc + sc, 0.0), np.where(ok, lp + sp, 0.0)
    ok &= (tc > 0) & (tp > 0)
    return np.where(ok, sc / np.where(ok, tc, 1.0) - sp / np.where(ok, tp, 1.0), np.nan)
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


def weekly_table(margin: pd.DataFrame, pf: pd.DataFrame, version: int = 1) -> pd.DataFrame:
    """
    週次の信用残の行ごとに、今の単位の株数と、候補日によらない7列を作る（mrgw_long_mcap は候補日の値が要るので attach で作る）。
    pf は margin_pl.price_frame の形（Code, Date, close, G, cum_vo）。基準日の G と出来高は、基準日以前で最後の日足の値を使う。
    返す表: Date, Code, L, S（今の単位の株数）と7列。行は銘柄・基準日の順。version は列の版（columns()。1 = 実験156・2 = 実験158）。
    """
    cols = columns(version)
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

    def near_k(k: int, gap: int) -> np.ndarray:
        """k つ前の基準日が gap 日以内（週が抜けていない）。前の行が無ければ偽"""
        return ((d - g["Date"].shift(k)).dt.days <= gap).to_numpy()

    if version == 2:
        for col, name in (("L", "long"), ("S", "short")):
            cur = j[col].to_numpy(float)
            for k, gap in ((1, GAP_1W_DAYS), (4, GAP_4W_DAYS)):
                j[f"mrgw_{name}_sym_{k}w"] = sym_change(cur, g[col].shift(k).to_numpy(float), near_k(k, gap))
        j["mrgw_sshare_chg_1w"] = share_diff(j["L"].to_numpy(float), j["S"].to_numpy(float), g["L"].shift(1).to_numpy(float),
                                             g["S"].shift(1).to_numpy(float), near_k(1, GAP_1W_DAYS))
        return j[["Date", "Code", "L", "S"] + [c for c in cols if c != "mrgw_long_mcap"]]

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


def attach(samples: pd.DataFrame, table: pd.DataFrame, pf: pd.DataFrame, days: Optional[Sequence],
           version: int = 1) -> pd.DataFrame:
    """
    学習データの行（Code, Date, market_cap）に8列を付ける。行の並びとほかの列は変えない。
    週の行は AV.margin_available（基準日の翌週の第2営業日）から使い、21日より古い週は使わない（credit_ratio と同じ）。
    mrgw_long_mcap = 今の単位の買い残 × 候補日の今の単位の終値 ÷（時価総額 × 1e8）。積は単位によらず、その日の円の金額になる。
    version は table を作った版（weekly_table と同じ値を渡す）。
    """
    names = columns(version)
    out = samples.copy()
    for c in names:
        out[c] = np.nan
    if not len(table) or not len(out):
        return out
    absent = [c for c in names if c != "mrgw_long_mcap" and c not in table.columns]
    if absent:
        raise ValueError(f"週の表に第{version}版の列が無い（作った版と違う）: {absent}")
    t = table.copy()
    t["_avail"] = AV.margin_available(t, days)
    t = t.dropna(subset=["_avail"])
    t["_avail"] = _ns(t["_avail"])
    left = pd.DataFrame({"_i": np.arange(len(out)), "Code": out["Code"].astype(str).to_numpy(), "Date": _ns(out["Date"]).to_numpy()})
    cols = ["L"] + [c for c in names if c != "mrgw_long_mcap"]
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
