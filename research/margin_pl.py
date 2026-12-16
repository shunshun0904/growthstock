#!/usr/bin/env python3
"""
信用評価損益率（信用の買い方の含み損益の率）を、週次の信用残から推定する。

運用者の依頼（2026-12-16）「信用評価損益率の特徴量を作ってほしいです」と、その選択（AskUserQuestion）:
作り方「推定で全期間に作る（推奨）」・列「銘柄ごと＋市場全体（推奨）」・確かめ方「+10% の lgbm だけで先に見る」。
続く問い「過去分の評価損益率の算出は、プレミアムプランで取得可能なデータから算出できないですか？」への選択:
推定の材料「両方作って本物に近い方（推奨）」・9/25 以降「本物の金額に切り替える（推奨）」。本物との比べ（下）を見ての選択:
推定の作り「列ごとに使い分ける（推奨）」→ 極端な値の比べ（下）を見て、銘柄ごとも「建て替えを数える作りにする（推奨）」
（docs/MODEL_ADOPTION_RULES.md §129・docs/DATA_FIELDS.md の信用残の節）。
検証だけ。本番は変えない（build_dataset.MARGIN_PL の既定は空で、この列は作らない）。

材料
  - 週次の信用残（/markets/margin-interest。data-raw の margin_*）: 週の基準日の買い残の株数（LongVol）。金額の列があるのは
    2026-09-25 の分からだけ（プレミアムの一括ファイルでも同じ）。J-Quants の仕様書（検索結果の要約で読んだ。この環境からは
    開けない）では、2026-09-28 に日次・公表日と金額つきの仕様に切り替え、金額は 9/25 申込分から・約定代金（日々の値洗いはしない）
  - 日足（data-raw の bars_*）: 売買代金（Va）・出来高（Vo）・調整倍率（AdjFactor）
  - 売買内訳（/markets/breakdown。プレミアム専用で、保管した一括ファイルは 2015-04 から。research/breakdown_archive.py）:
    銘柄ごと・日ごとの信用新規買い（MrgnBuyNewVa・MrgnBuyNewVo）と信用返済売り（MrgnSellCloseVo）の約定代金と株数。
    買いの合計（現物買い＋信用新規買い＋信用返済買い）は日足の売買代金・出来高と全行一致した（2026-12-01〜11 の 37,859行）
  - 本物の金額（日次の信用残。data-raw の margindaily_*。2026-09-25 から）: 買い残の金額（LongVal）

推定のしかた（移動平均法。銘柄ごとに週を古い順にたどる）
  - 株数と単価は、日足の調整倍率で「今の単位」にそろえる（分割・併合をまたいでも足し引きできるように）。信用残の株数も、株価と
    同じく権利落ち日から分割後の単位になる（2026-12-16 に確かめた。9/25 以降の日次の信用残で、分割13件すべてが権利落ち日の
    当日に変わった。週次でも、権利落ち日以降の最初の週で変わったのが、変わり目を見分けられた 2,029件のうち 2,000件）。
    比（終値 ÷ 平均取得単価）は単位をどうそろえても同じなので、後の分割の倍率を使っても先読みにはならない
  - その週（前の週の基準日の翌日〜その週の基準日）に新しく建てた分の値段 P:
      vwap        その週の売買代金の合計 ÷ 出来高の合計（売買代金が無い日は 終値 × 出来高）
      breakdown   その週の信用新規買いの約定代金の合計 ÷ 株数の合計
      turnover    breakdown と同じ値段で、週の増減の差ではなく建て替えを数える（下）
    売買内訳の無い週（2015-04 より前・最後の日より後）と信用新規買いが 0株の週は vwap の値段。約定の無い週は最後の終値
  - vwap・breakdown（増減の差）: 買い残が増えた週は、増えた株数を P で買ったとみなし取得金額（円）に足す。減った週は、
    減った割合だけ取得金額を減らす（平均取得単価は変えない）
  - turnover（建て替え）: 日ごとに、信用新規買いと信用返済売りの株数を相殺する（同じ日の日計りで古い建玉が入れ替わったことに
    しないため）。週の返済の残りを平均取得単価で外し、新規の残りを約定代金で足す。そうして出した株数と週の買い残の差は、
    多すぎれば平均取得単価で外し（現引きなど売買内訳に出ない返済）、足りなければ P で足す
  - どれも、0 になった週は取得金額も 0。次に増えた週から、その週の P で数え直す（前の分は残らないので、そこからは確か）
  - 最初の週（または 35日を超えて途切れた後）にすでに買い残があるときは、それまでの取得単価が分からない。その日までの
    26週（上場が後なら上場から）の P で置き、26週は慣らし（欠測）にする。日足の始まりより後に上場し、上場から 26週以内に
    信用残が始まる銘柄は、上場からの約定を全部見ているので慣らさない。始まりの週に値段が無い（約定も終値も無い）ときは、
    値段の付いた週から同じように数え始める（2016-10 からの data-raw では18銘柄）
  - 2026-09-25（TRUTH_FROM）以降の週は、推定をやめて本物の金額（LongVal）を取得金額にする（慣らしも無い）。推定は答え合わせの
    ために続けて計算し、cost_est に残す
  - 平均取得単価 = 取得金額 ÷ 買い残（今の単位）

本物（9/25〜12/11 の週の基準日・普通株・約3,660銘柄 × 12週）との比べ（2026-12-16。2016-10 からの data-raw と売買内訳で推定）:
  銘柄ごとの損益率の順位相関（週ごとのスピアマンの平均）vwap 0.862・breakdown 0.863・turnover 0.825、誤差の中央値（pt）
  4.06・4.05・3.38、市場全体の差の大きさの平均（pt）breakdown 4.09・turnover 2.19（日計りまで数える作りは順位相関 0.663・
  市場全体 8.52 で使わない）。運用者の選択「列ごとに使い分ける（推奨）」で、いったん銘柄ごとは breakdown（先に決めた順位相関の
  決め方）・市場全体は turnover（1日1つの値なので本物との差で選ぶ）とした。
  ところが、推定の値の大きい行ほど本物との差が大きく、breakdown（増減の差）は極端な値を大きく出しすぎる。推定が +50% を超える
  行は breakdown 504行・turnover 129行で、本物との差の中央値は breakdown 45.9pt（推定が大きい向き）・turnover 37.2pt。推定が
  −50% を下回る行は 1,273行・416行で、11.6pt・5.7pt。買い残が入れ替わらない限り、古い建玉の値段を持ち続けるため。本番では 9/25
  以降が本物になるので、学習の値とのずれになる。運用者の選択「建て替えを数える作りにする（推奨）」で、銘柄ごとも turnover
  （CONFIGS["turnover"]）

列（値は %）
  credit_pl      銘柄ごと: (その日の終値 ÷ 平均取得単価 − 1) × 100
  credit_pl_mkt  市場全体: (Σ その日の終値 × 買い残 ÷ Σ 取得金額 − 1) × 100。普通株だけで合計する（その時点の市場区分が
                 「その他」= ETF・ETN・REIT・インフラファンドと、番号の末尾が 0 でない銘柄を除く。市場区分が分からない銘柄は
                 含める。build_dataset.drop_excluded_markets と同じ扱い）。日付ごとに全銘柄で同じ値。合計に入った銘柄が
                 MKT_MIN_STOCKS（1,000）未満の日は欠測（データの始まりの慣らしの間）

公表日: 週次の信用残は基準日の翌週の第2営業日に公表される（availability.MARGIN_PUBLISH_BD）。その日から使う。公表日から
21日を超えて古いものは使わない（信用倍率 credit_ratio と同じ）。いちばん新しく公表された週が欠測（買い残 0・慣らし）なら、
古い週には戻らず欠測にする。9/25 以降の本物の金額も同じ週の基準日・公表日で使う（日次の公表日の翌営業日ではなく）。
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

import availability as AV

#: 最初の買い残の取得単価を置く窓（日）。制度信用の期日（6か月）に合わせて26週
INIT_DAYS = 182
#: 取得単価が分からないところから始めた推定を使わない期間（日）
BURN_IN_DAYS = 182
#: これを超えて週の行が途切れたら、数え直す（日）
GAP_RESET_DAYS = 35
#: 公表日からこれを超えて古い値は使わない（日。credit_ratio と同じ）
TOLERANCE_DAYS = 21
#: 日足の始まりからこの日数以内に最初の足がある銘柄は、上場がもっと前かもしれない（上場から見ているとはみなさない）
LISTING_SLACK_DAYS = 7
#: 本物の金額に切り替える日（信用残に金額の列が付いた最初の基準日）
TRUTH_FROM = pd.Timestamp("2026-09-25")
#: 市場全体から外す市場区分（build_dataset.EXCLUDE_MKT_CODES と同じ。109 = その他）
EXCLUDE_MKT_DEFAULT = (109,)
#: 市場全体の値を出す、合計に入った銘柄数の下限（ふだんは約3,600。データの始まりの慣らしの間は数十しか無い日がある）
MKT_MIN_STOCKS = 1000
COLUMNS = ("credit_pl", "credit_pl_mkt")
#: 推定のしかた（weekly_cost の method）
METHODS = ("vwap", "breakdown", "turnover")
#: 列ごとの推定のしかた（build_dataset.MARGIN_PL の値 -> (銘柄ごと, 市場全体)）。turnover が運用者の選択（2026-12-16）
CONFIGS = {"vwap": ("vwap", "vwap"), "breakdown": ("breakdown", "breakdown"), "turnover": ("turnover", "turnover")}
#: 売買内訳を要る推定
NEEDS_BREAKDOWN = ("breakdown", "turnover")
#: 売買内訳の列（信用新規買いの約定代金・株数、信用返済売りの株数）
BD_VALUE, BD_VOLUME, BD_CLOSE = "MrgnBuyNewVa", "MrgnBuyNewVo", "MrgnSellCloseVo"

#: weekly_cost が付ける、値の出どころ（確かめの集計に使う）
KIND_FRESH = "fresh"      # 買い残 0 から増えた（取得単価が確か）
KIND_INIT = "init"        # 最初の週にすでに買い残がある（慣らす）
KIND_LISTING = "listing"  # 上場から26週以内に始まった（慣らさない）
KIND_RESET = "reset"      # 長く途切れた後にすでに買い残がある（慣らす）
KIND_TRUTH = "truth"      # 9/25 以降の本物の金額

#: 累計の列（price_frame が作り、weekly_cost が窓の差で使う）
ACC = ("cum_tv", "cum_vo", "cum_nva", "cum_nvo", "cum_bn", "cum_vn", "cum_sn")


def _ns(x) -> pd.Series:
    """日付をナノ秒の datetime64 にそろえる（秒の単位が混ざると merge_asof が止まる）。"""
    return pd.to_datetime(x).astype("datetime64[ns]")


def price_frame(bars: pd.DataFrame, breakdown: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    日足を、推定に使う形にする。銘柄・日付の順に並べ、次の列を持つ:
      close   今の単位の終値（close か AdjC。無ければ C × G）
      G       その日より後の調整倍率の積（素の株数 ÷ G = 今の単位の株数。素の価格 × G = 今の単位の価格）
      f       その日の調整倍率
      cum_tv  売買代金の累計（円。無い日は C × Vo）
      cum_vo  今の単位の出来高の累計（Vo ÷ G）
      cum_nva・cum_nvo  信用新規買いの約定代金（円）・今の単位の株数の累計（売買内訳が無い日は 0）
      cum_bn・cum_vn・cum_sn  日ごとに信用新規買いと信用返済売りの株数を相殺した残り（新規の株数・その代金・返済の株数）の累計
    attrs["bd_first"]・attrs["bd_last"] に売買内訳の最初・最後の日（無ければ NaT）、attrs["bd_close"] に返済の列があったか。
    """
    need = {"Code", "Date", "C", "Vo"}
    miss = need - set(bars.columns)
    if miss:
        raise ValueError(f"日足に {sorted(miss)} が無い")
    keep = [c for c in ("Code", "Date", "C", "Vo", "Va", "AdjFactor", "AdjC", "close") if c in bars.columns]
    b = bars[keep].copy()
    b["Code"] = b["Code"].astype(str)
    b["Date"] = _ns(b["Date"])
    b = b.sort_values(["Code", "Date"], kind="mergesort").reset_index(drop=True)
    if b.duplicated(["Code", "Date"]).any():
        raise ValueError("日足に同じ銘柄・日付の行が2つ以上ある")
    f = pd.to_numeric(b["AdjFactor"], errors="coerce") if "AdjFactor" in b.columns else pd.Series(1.0, index=b.index)
    f = f.where(np.isfinite(f) & (f > 0), 1.0).astype(float)
    codes = b["Code"].to_numpy()
    lf = pd.Series(np.log(f.to_numpy()), index=b.index)
    g = lf.groupby(codes, sort=False)
    # その日より後（その日を含まない）の倍率の積 = 銘柄の合計 − その日までの累計
    b["G"] = np.exp(g.transform("sum").to_numpy() - g.cumsum().to_numpy())
    G = b["G"].to_numpy()
    c = pd.to_numeric(b["C"], errors="coerce").astype(float)
    vo = pd.to_numeric(b["Vo"], errors="coerce").astype(float).fillna(0.0)
    if "close" in b.columns:
        close = pd.to_numeric(b["close"], errors="coerce").astype(float)
    elif "AdjC" in b.columns:
        close = pd.to_numeric(b["AdjC"], errors="coerce").astype(float)
    else:
        close = c * b["G"]
    b["close"] = close.where(close.notna(), c * b["G"])
    va = pd.to_numeric(b["Va"], errors="coerce").astype(float) if "Va" in b.columns else pd.Series(np.nan, index=b.index)
    tv = va.where(va.notna(), c * vo).fillna(0.0).where(vo > 0, 0.0)
    avo = (vo / b["G"]).where(vo > 0, 0.0)
    b["f"] = f.to_numpy()
    zero = np.zeros(len(b))
    nva, nvo, bn, vn, sn = zero, zero, zero, zero, zero
    bd_first = bd_last = pd.NaT
    has_close = False
    if breakdown is not None and len(breakdown):
        has_close = BD_CLOSE in breakdown.columns
        cols = ["Date", "Code", BD_VALUE, BD_VOLUME] + ([BD_CLOSE] if has_close else [])
        bd = breakdown[cols].copy()
        bd["Code"] = bd["Code"].astype(str)
        bd["Date"] = _ns(bd["Date"])
        if bd.duplicated(["Code", "Date"]).any():
            raise ValueError("売買内訳に同じ銘柄・日付の行が2つ以上ある")
        bd_first, bd_last = bd["Date"].min(), bd["Date"].max()
        j = b[["Code", "Date"]].merge(bd, on=["Code", "Date"], how="left")
        v_ = pd.to_numeric(j[BD_VALUE], errors="coerce").astype(float).to_numpy()
        n_ = pd.to_numeric(j[BD_VOLUME], errors="coerce").astype(float).to_numpy()
        ok = np.isfinite(v_) & np.isfinite(n_) & (n_ > 0) & (v_ > 0)
        nva = np.where(ok, v_, 0.0)
        nvo = np.where(ok, n_ / G, 0.0)
        if has_close:
            s_ = pd.to_numeric(j[BD_CLOSE], errors="coerce").astype(float).to_numpy()
            s_ = np.where(np.isfinite(s_) & (s_ > 0), s_ / G, 0.0)
            bn = np.maximum(nvo - s_, 0.0)
            sn = np.maximum(s_ - nvo, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                vn = np.where(nvo > 0, nva * bn / np.where(nvo > 0, nvo, 1.0), 0.0)
    for name, arr in (("cum_tv", tv.to_numpy()), ("cum_vo", avo.to_numpy()), ("cum_nva", nva), ("cum_nvo", nvo),
                      ("cum_bn", bn), ("cum_vn", vn), ("cum_sn", sn)):
        b[name] = pd.Series(arr, index=b.index).groupby(codes, sort=False).cumsum().to_numpy()
    out = b[["Code", "Date", "close", "G", "f", *ACC]]
    out.attrs["bd_first"], out.attrs["bd_last"], out.attrs["bd_close"] = bd_first, bd_last, has_close
    return out


def _asof(left: pd.DataFrame, right: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """left の各行（Code, Date）に、その日以前で最後の日足の cols を付ける（行の並びは left のまま）。"""
    l2 = pd.DataFrame({"Code": left["Code"].astype(str).to_numpy(), "Date": _ns(left["Date"]).to_numpy(),
                       "_i": np.arange(len(left))}).sort_values("Date", kind="mergesort")
    r = right[["Code", "Date", *cols]].assign(Date=lambda x: _ns(x["Date"])).sort_values("Date", kind="mergesort")
    m = pd.merge_asof(l2, r, on="Date", by="Code", direction="backward", allow_exact_matches=True)
    return m.sort_values("_i", kind="mergesort").reset_index(drop=True)[list(cols)]


def common_flags(codes: pd.Series, dates: pd.Series, master_hist: Optional[pd.DataFrame],
                 exclude_mkt: Iterable[int] = EXCLUDE_MKT_DEFAULT) -> np.ndarray:
    """
    市場全体の合計に入れる行（普通株）。その時点の市場区分が除く区分なら False、5桁の番号の末尾が 0 でなければ False。
    市場区分が分からない行は True（build_dataset.drop_excluded_markets と同じく残す）。
    """
    code = codes.astype(str).to_numpy()
    ok = np.array([not (len(c) == 5 and not c.endswith("0")) for c in code], dtype=bool)
    excl = {int(x) for x in exclude_mkt}
    if master_hist is None or not len(master_hist) or "Mkt" not in master_hist.columns or not excl:
        return ok
    mh = master_hist[["Date", "Code", "Mkt"]].copy()
    mh["Date"] = _ns(mh["Date"])
    mh["Code"] = mh["Code"].astype(str)
    mh["_mkt"] = pd.to_numeric(mh["Mkt"], errors="coerce")
    mh = mh.dropna(subset=["Date"]).sort_values("Date", kind="mergesort").drop_duplicates(["Date", "Code"], keep="last")
    left = pd.DataFrame({"Code": code, "Date": _ns(pd.Series(dates)).to_numpy(), "_i": np.arange(len(code))})
    m = pd.merge_asof(left.sort_values("Date", kind="mergesort"), mh[["Date", "Code", "_mkt"]],
                      on="Date", by="Code", direction="backward")
    mkt = m.sort_values("_i", kind="mergesort")["_mkt"].to_numpy(dtype=float)
    return ok & ~(np.isfinite(mkt) & np.isin(mkt, list(excl)))


def _window_price(tv, vo, nva, nvo, use_bd: np.ndarray, fallback) -> np.ndarray:
    """窓の売買代金・出来高（と信用新規買い）の差から、新しく建てた分の値段。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        p_vwap = np.where(vo > 0, tv / vo, fallback)
        p_bd = np.where(nvo > 0, nva / nvo, np.nan)
    return np.where(use_bd & np.isfinite(p_bd) & (p_bd > 0), p_bd, p_vwap)


def weekly_cost(margin: pd.DataFrame, bars: Optional[pd.DataFrame] = None, master_hist: Optional[pd.DataFrame] = None,
                exclude_mkt: Iterable[int] = EXCLUDE_MKT_DEFAULT, prices: Optional[pd.DataFrame] = None,
                method: str = "vwap", truth: Optional[pd.DataFrame] = None,
                truth_from: Optional[pd.Timestamp] = TRUTH_FROM) -> pd.DataFrame:
    """
    週次の信用残の各行（銘柄・基準日）に、買い方の取得金額を付ける。

    返す列: Code, Date, N（今の単位の買い残）, cost（取得金額・円。truth_from 以降は本物）, cost_est（推定だけで続けた取得金額）,
    avg（平均取得単価・今の単位）, P（その週に新しく建てた分の値段）, valid（使える値か）, valid_est（推定として使える値か）,
    kind（値の出どころ）, common（市場全体に入れる行か）。
    prices に price_frame の結果を渡すと作り直さない（売買内訳を使うなら prices に入れておく）。truth は日次の信用残
    （Date, Code, LongVol, LongVal）。
    """
    if method not in METHODS:
        raise ValueError(f"method は {METHODS} のどれか: {method}")
    cols = ["Code", "Date", "N", "cost", "cost_est", "avg", "P", "valid", "valid_est", "kind", "common"]
    if margin is None or not len(margin):
        return pd.DataFrame(columns=cols)
    pf = price_frame(bars) if prices is None else prices
    bd_first, bd_last = pf.attrs.get("bd_first", pd.NaT), pf.attrs.get("bd_last", pd.NaT)
    if method in NEEDS_BREAKDOWN and pd.isna(bd_first):
        raise ValueError(f"{method} には売買内訳が要る（price_frame に breakdown を渡す）")
    if method == "turnover" and not pf.attrs.get("bd_close", False):
        raise ValueError(f"turnover には売買内訳の {BD_CLOSE}（信用返済売りの株数）が要る")
    m = margin[["Date", "Code", "LongVol"]].copy()
    m["Code"] = m["Code"].astype(str)
    m["Date"] = _ns(m["Date"])
    m["LongVol"] = pd.to_numeric(m["LongVol"], errors="coerce")
    m = (m.dropna(subset=["Date", "LongVol"])
         .sort_values(["Code", "Date"], kind="mergesort")
         .drop_duplicates(["Code", "Date"], keep="last")
         .reset_index(drop=True))
    if not len(m):
        return pd.DataFrame(columns=cols)
    at = _asof(m, pf, ["G", *ACC, "close"])
    first = pf.groupby("Code", sort=False).agg(first_bar=("Date", "min"), g0=("G", "first"), f0=("f", "first"))
    G = at["G"].to_numpy(dtype=float)
    no_bar = ~np.isfinite(G)
    if no_bar.any():
        # 銘柄の最初の日足より前の基準日: その銘柄の全部の倍率の積（最初の日の G × 最初の日の倍率）で今の単位に直す
        g_all = (m["Code"].map(first["g0"]) * m["Code"].map(first["f0"])).to_numpy(dtype=float)
        G = np.where(no_bar, g_all, G)
    cum = {k: np.nan_to_num(at[k].to_numpy(dtype=float), nan=0.0) for k in ACC}
    last_close = at["close"].to_numpy(dtype=float)
    # 初めの窓（基準日の INIT_DAYS 日前より後）の累計: 基準日の累計 − INIT_DAYS 日前の累計
    d0 = m["Date"] - pd.Timedelta(days=INIT_DAYS)
    at0 = _asof(pd.DataFrame({"Code": m["Code"], "Date": d0}), pf, list(ACC))
    cum0 = {k: np.nan_to_num(at0[k].to_numpy(dtype=float), nan=0.0) for k in ACC}
    bars_start = pf["Date"].min() if len(pf) else pd.NaT

    code = m["Code"].to_numpy()
    date = m["Date"].to_numpy(dtype="datetime64[ns]")
    raw = m["LongVol"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        N = np.where(np.isfinite(G) & (G > 0), raw / G, np.nan)
    fbv = m["Code"].map(first["first_bar"]).to_numpy(dtype="datetime64[ns]")
    n = len(m)
    same = np.r_[False, code[1:] == code[:-1]]
    prev_date = np.r_[np.datetime64("NaT", "ns"), date[:-1]]
    gap_days = np.where(same, (date - prev_date) / np.timedelta64(1, "D"), np.nan)
    start = ~same | (gap_days > GAP_RESET_DAYS)
    bs = np.datetime64(bars_start, "ns") if pd.notna(bars_start) else None
    init_win = np.timedelta64(INIT_DAYS, "D")
    # 区間の始まりの窓: 上場から（上場から INIT_DAYS 以内に始まる銘柄）か、INIT_DAYS の窓
    listing = (~same) & (bs is not None) & ~np.isnat(fbv)
    if bs is not None:
        listing &= (fbv > bs + np.timedelta64(LISTING_SLACK_DAYS, "D")) & (fbv >= date - init_win)
    w_lo = np.where(listing, fbv, date - init_win)       # 窓の始まり（売買内訳がこの日から全部あるか）
    win = {k: np.where(listing, cum[k], cum[k] - cum0[k]) for k in ACC}
    # 週の窓: 前の行の基準日の翌日〜この行の基準日
    wk = {k: cum[k] - np.r_[0.0, cum[k][:-1]] for k in ACC}
    use_bd_start = np.zeros(n, dtype=bool)
    use_bd_week = np.zeros(n, dtype=bool)
    if method in NEEDS_BREAKDOWN:
        bdf, bdl = np.datetime64(bd_first, "ns"), np.datetime64(bd_last, "ns")
        use_bd_start = (w_lo >= bdf) & (date <= bdl)
        use_bd_week = same & (prev_date >= bdf) & (date <= bdl)
    P_start = _window_price(win["cum_tv"], win["cum_vo"], win["cum_nva"], win["cum_nvo"], use_bd_start, last_close)
    P_week = _window_price(wk["cum_tv"], wk["cum_vo"], wk["cum_nva"], wk["cum_nvo"], use_bd_week, last_close)
    P = np.where(start, P_start, P_week)
    turnover = (method == "turnover") & use_bd_week          # 建て替えを数える週（売買内訳のある週だけ）

    cost = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    kind = np.empty(n, dtype=object)
    burn = np.timedelta64(BURN_IN_DAYS, "D")
    Nl, Pl, st, ls, gp = N.tolist(), P.tolist(), start.tolist(), listing.tolist(), (~np.isnan(gap_days)).tolist()
    tvl, Bl, Vl, Sl = turnover.tolist(), wk["cum_bn"].tolist(), wk["cum_vn"].tolist(), wk["cum_sn"].tolist()
    c_prev = 0.0
    n_prev = 0.0
    burn_until = None
    cur_kind = None
    for i in range(n):
        ni, p, di = Nl[i], Pl[i], date[i]
        p_ok = p == p and p > 0
        n_ok = ni == ni
        if st[i]:
            if n_ok and ni > 0 and p_ok:
                c_cur = ni * p
                if ls[i]:
                    cur_kind, burn_until = KIND_LISTING, di
                else:
                    cur_kind, burn_until = (KIND_RESET if gp[i] else KIND_INIT), di + burn
            else:
                c_cur = 0.0 if (n_ok and ni <= 0) else np.nan
                cur_kind, burn_until = None, di
        elif not n_ok:
            c_cur = np.nan
        elif ni <= 0:
            c_cur = 0.0
        elif n_prev == n_prev and n_prev <= 0:
            # 0 から増えた: その週に建てた分だけ。取得単価は確か（慣らしも終わり）
            if p_ok:
                c_cur = ni * p
                cur_kind, burn_until = KIND_FRESH, di
            else:
                c_cur = np.nan
        elif not (c_prev == c_prev) or not (n_prev == n_prev):
            # 取得金額が分からないまま（始まりの週に値段が無かった）: 値段の付いた週から数え始め、26週は慣らす
            if p_ok:
                c_cur = ni * p
                cur_kind, burn_until = KIND_INIT, di + burn
            else:
                c_cur = np.nan
        elif tvl[i]:
            # 建て替え: 日ごとに相殺した返済の残りを平均取得単価で外し、新規の残りを約定代金で足す。週の買い残との差を合わせる
            s = min(Sl[i], n_prev)
            nm = n_prev - s + Bl[i]
            c2 = c_prev * (1.0 - s / n_prev) + Vl[i]
            pn = p if p_ok else c_prev / n_prev
            if nm <= 0:
                c_cur = ni * pn
            elif ni <= nm:
                c_cur = c2 * ni / nm
            else:
                c_cur = c2 + (ni - nm) * pn
        elif ni >= n_prev:
            c_cur = c_prev + (ni - n_prev) * (p if p_ok else c_prev / n_prev)
        else:
            c_cur = c_prev * ni / n_prev
        cost[i] = c_cur
        kind[i] = cur_kind
        valid[i] = bool(n_ok and ni > 0 and c_cur == c_cur and c_cur > 0
                        and burn_until is not None and di >= burn_until)
        c_prev, n_prev = c_cur, ni

    out = pd.DataFrame({"Code": code, "Date": m["Date"].to_numpy(), "N": N, "cost": cost, "cost_est": cost.copy()})
    out["P"] = P
    out["valid"] = valid
    out["valid_est"] = valid.copy()
    out["kind"] = kind
    out.attrs["method"] = method
    out.attrs["no_bar_rows"] = int(no_bar.sum())
    out.attrs["turnover_weeks"] = int(turnover.sum())
    out.attrs["truth_rows"] = 0
    out.attrs["truth_missing_rows"] = 0
    if truth is not None and truth_from is not None and len(truth):
        t = truth[["Date", "Code", "LongVol", "LongVal"]].copy()
        t["Code"] = t["Code"].astype(str)
        t["Date"] = _ns(t["Date"])
        t = t[t["Date"] >= pd.Timestamp(truth_from)].drop_duplicates(["Code", "Date"], keep="last")
        j = out[["Code", "Date"]].merge(t, on=["Code", "Date"], how="left")
        after = (out["Date"] >= pd.Timestamp(truth_from)).to_numpy()
        val = pd.to_numeric(j["LongVal"], errors="coerce").to_numpy(dtype=float)
        vol = pd.to_numeric(j["LongVol"], errors="coerce").to_numpy(dtype=float)
        have = after & np.isfinite(val) & np.isfinite(vol)
        out.loc[have, "cost"] = val[have]
        out.loc[have, "valid"] = (vol[have] > 0) & (val[have] > 0) & (out.loc[have, "N"].to_numpy() > 0)
        out.loc[have, "kind"] = KIND_TRUTH
        out.attrs["truth_rows"] = int(have.sum())
        out.attrs["truth_missing_rows"] = int((after & ~have).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        out["avg"] = np.where(out["N"] > 0, out["cost"] / out["N"], np.nan)
    out["common"] = common_flags(out["Code"], out["Date"], master_hist, exclude_mkt)
    return out[cols]


def _with_avail(weekly: pd.DataFrame, days) -> pd.DataFrame:
    w = weekly.copy()
    w["_avail"] = _ns(AV.margin_available(w[["Date"]].assign(Date=_ns(w["Date"])), days))
    return w.dropna(subset=["_avail"]).sort_values("_avail", kind="mergesort")


def market_series(weekly: pd.DataFrame, prices: pd.DataFrame, days, dates: Optional[Iterable] = None,
                  min_stocks: int = MKT_MIN_STOCKS) -> pd.DataFrame:
    """
    市場全体の信用評価損益率（%）を日付ごとに。prices は price_frame の結果（今の単位の終値）。
    dates を渡すとその日だけ計算する。返す列: Date, credit_pl_mkt（合計に入った銘柄が min_stocks 未満の日は欠測）, n（銘柄数）
    """
    empty = pd.DataFrame(columns=["Date", "credit_pl_mkt", "n"])
    if weekly is None or not len(weekly):
        return empty
    px = prices[["Code", "Date", "close"]].assign(Date=lambda x: _ns(x["Date"]))
    if dates is not None:
        want = pd.DatetimeIndex(_ns(pd.Series(list(dates)))).unique()
        px = px[px["Date"].isin(want)]
    # その日に使える最新の週（公表日 ≤ その日、21日以内）を、使えない週も含めた全部の週から選ぶ。使える週だけで
    # 結合すると、最新の週が使えない（買い残 0・慣らし）銘柄で、古い週の値を拾ってしまう
    wall = _with_avail(weekly, days)[["_avail", "Code", "N", "cost", "valid", "common"]]
    if not len(wall) or not len(px):
        return empty
    mm = pd.merge_asof(px.sort_values("Date", kind="mergesort"), wall, left_on="Date", right_on="_avail", by="Code",
                       direction="backward", allow_exact_matches=True, tolerance=pd.Timedelta(days=TOLERANCE_DAYS))
    ok = (mm["valid"].eq(True) & mm["common"].eq(True)
          & (mm["N"] > 0) & (mm["cost"] > 0) & mm["close"].notna())
    mm = mm[ok]
    if not len(mm):
        return empty
    mv = (mm["close"] * mm["N"]).groupby(mm["Date"]).sum()
    cs = mm["cost"].groupby(mm["Date"]).sum()
    cnt = mm.groupby("Date").size().reindex(mv.index)
    val = np.where(cnt.to_numpy() >= min_stocks, (mv / cs - 1.0).to_numpy() * 100.0, np.nan)
    return pd.DataFrame({"Date": mv.index, "credit_pl_mkt": val, "n": cnt.to_numpy()}).reset_index(drop=True)


def attach(samples: pd.DataFrame, weekly: pd.DataFrame, prices: pd.DataFrame, days,
           weekly_mkt: Optional[pd.DataFrame] = None, min_stocks: int = MKT_MIN_STOCKS) -> pd.DataFrame:
    """
    samples（Code, Date, close）に credit_pl・credit_pl_mkt を足して返す（行の並び・index はそのまま。ほかの列は変えない）。
    close は今の単位の終値（build_dataset の close = AdjC）。prices は price_frame の結果。credit_pl は weekly から、
    credit_pl_mkt は weekly_mkt（省略すると weekly）から作る。
    """
    out = samples.drop(columns=[c for c in COLUMNS if c in samples.columns]).copy()
    for c in COLUMNS:
        out[c] = np.nan
    if not len(out) or weekly is None or not len(weekly):
        return out
    left = pd.DataFrame({"Code": out["Code"].astype(str).to_numpy(),
                         "Date": _ns(out["Date"]).to_numpy(),
                         "close": pd.to_numeric(out["close"], errors="coerce").to_numpy(dtype=float),
                         "_i": np.arange(len(out))})
    w = _with_avail(weekly, days)[["_avail", "Code", "N", "cost", "valid"]]
    if len(w):
        mm = pd.merge_asof(left.sort_values("Date", kind="mergesort"), w, left_on="Date", right_on="_avail", by="Code",
                           direction="backward", allow_exact_matches=True,
                           tolerance=pd.Timedelta(days=TOLERANCE_DAYS)).sort_values("_i", kind="mergesort")
        ok = (mm["valid"].eq(True) & (mm["N"] > 0) & (mm["cost"] > 0)
              & np.isfinite(mm["close"])).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            v = (mm["close"].to_numpy(dtype=float) * mm["N"].to_numpy(dtype=float)
                 / mm["cost"].to_numpy(dtype=float) - 1.0) * 100.0
        out["credit_pl"] = np.where(ok, v, np.nan)
    mk = market_series(weekly if weekly_mkt is None else weekly_mkt, prices, days, dates=left["Date"].unique(),
                       min_stocks=min_stocks)
    if len(mk):
        out["credit_pl_mkt"] = _ns(out["Date"]).map(mk.set_index("Date")["credit_pl_mkt"]).to_numpy(dtype=float)
    return out
