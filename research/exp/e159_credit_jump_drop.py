#!/usr/bin/env python3
"""
実験159: 信用倍率の3日の急上昇 × 株価の3日の急落（運用者の依頼 2026-12-18。傾向分析。検証だけ）。
docs/MODEL_ADOPTION_RULES.md §134。本番（予測・学習・画面）は変えない。

依頼: 「信用倍率が大きく二三日程度で上昇し、株価が大きく下落しているときがあります。…おそらく、現物での売りを信用買いが
吸収してるのかなと思ってます。これは、まず原因分析として、新規の信用買いが入ったかどうかの集計と、…その後の株価上昇の
シグナルとして役に立つか調査してほしいです。」

手元だけで回す（Actions では止める）。日証金のデータは私的利用だけ、日々の信用残・売買内訳・日足の値の分布は公開の場所に
出さないため。結果（件数・割合・平均・p 値）は手元の JSON に書き、非公開の場で見せる。docs には件数・p 値・向き・判定だけ。

決めたこと（AskUserQuestion 2026-12-18。結果を見る前に固定）
  データ     画面と同じ J-Quants の日次の信用残（margindaily。2026-09-25〜）。信用倍率 = 買い残株数 ÷ 売り残株数
  出来事     基準日 t の信用倍率が 3営業日前の 1.3倍以上 かつ 終値（調整後）が 3営業日前から −10% 以下
  除外       売り残 0 の日（t・t−3）、t−3 の売り残 < t−3 までの20日平均出来高 × 0.1、t までの20日平均売買代金 < 1,000万円
  重なり     同じ銘柄で10営業日以内に続いた出来事は最初の1回だけ
  比べる相手 同じ t に同じ除外を通り −10% 以下に下げたが倍率 1.3倍未満の銘柄（同じく10営業日で重なりを除く。
             同じ銘柄の出来事の前後10営業日の行は相手から外す）。参考に 1.0倍以下だけ
  測り始め   公表日 P（PubDate。大引け後の16時ごろ公表）の次の営業日の寄り。h = 5・10・20 営業日後の終値まで
             （本番の +10% のラベルと同じ: P の行の翌行の寄りから、P+1〜P+h 行の終値）
  物差し     超過 = 同じ P の全銘柄平均を引いた値上がり。+10% のラベル（本番の定義そのまま）
  判定       20営業日の超過の差（日付の固定効果・日付でまとめた標準誤差・自由度 = 日付の数 − 1）で p < 0.05、
             かつ出来事の日付の前半・後半で差が同じ向き → 正なら「上昇のシグナル」、負なら「逆のシグナル」。
             ほかは「判断できない」
  原因       売買内訳（3日の窓 t−2〜t、約定代金の割合）と日証金（融資・貸株の新規・返済）を、その銘柄の直前20営業日
             （t−22〜t−3）と、比べる相手と比べる。倍率の上昇を買い残の増加と売り残の減少に分ける
  参考の表   倍率 1.2/1.3/1.5 × 株価 −5/−10/−15% × 2・3営業日（判定には使わない）

  python3 research/exp/e159_credit_jump_drop.py --md margindaily_2026.parquet --bars bars_2026.parquet \\
      --cal calendar.parquet --bd-dir <保管の売買内訳の tar の置き場> --jsf-dir <jsf_*.parquet の置き場> --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as SS

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import breakdown_archive as BA  # noqa: E402
import build_dataset as BDS  # noqa: E402
import jsf_features as V1  # noqa: E402
import jsf_features_v2 as V2  # noqa: E402
import label_specs as LS  # noqa: E402

WIN = 3
RATIO_MULT = 1.3
PRICE_DROP = -0.10
FLOOR_DAYS = 0.1
LIQ_YEN = 1e7
DEDUP = 10
HORIZONS = (5, 10, 20)
MAIN_H = 20
CTRL_REF_MAX = 1.0
GRID_RATIO = (1.2, 1.3, 1.5)
GRID_DROP = (-0.05, -0.10, -0.15)
GRID_WIN = (2, 3)
BASE_LO, BASE_HI = 22, 3     # 直前20営業日 = t−22〜t−3
BASE_MIN = 15
SEED = 20261218

BUY = ("LongBuyVa", "MrgnBuyNewVa", "MrgnBuyCloseVa")
SELL = ("LongSellVa", "ShrtNoMrgnVa", "MrgnSellNewVa", "MrgnSellCloseVa")
SHARES = {  # 名前: (分子の列, 分母 "buy"/"sell")
    "margin_new_buy_of_buys": (("MrgnBuyNewVa",), "buy"),
    "short_cover_buy_of_buys": (("MrgnBuyCloseVa",), "buy"),
    "cash_buy_of_buys": (("LongBuyVa",), "buy"),
    "cash_sell_of_sells": (("LongSellVa",), "sell"),
    "margin_close_sell_of_sells": (("MrgnSellCloseVa",), "sell"),
    "short_sell_of_sells": (("MrgnSellNewVa", "ShrtNoMrgnVa"), "sell"),
}
JSF_FLOWS = ("loan_new", "loan_ret", "stock_new", "stock_ret")


# ---------------------------------------------------------------------- #
def trading_days(cal: pd.DataFrame) -> pd.DatetimeIndex:
    c = cal.copy()
    c["Date"] = pd.to_datetime(c["Date"])
    return pd.DatetimeIndex(sorted(c.loc[c["HolDiv"].astype(str).isin(["1", "2"]), "Date"]))


def fe_cluster(y, x, g) -> dict:
    """y = 日付の固定効果 + β·x。日付でまとめた標準誤差。x の揺れが無い日付は β に効かないので落とす。"""
    d = pd.DataFrame({"y": np.asarray(y, float), "x": np.asarray(x, float), "g": np.asarray(g)}).dropna()
    nun = d.groupby("g")["x"].transform("nunique")
    d = d[nun > 1]
    if d.empty or d["g"].nunique() < 3:
        return {"beta": None, "se": None, "p": None, "dates": int(d["g"].nunique()), "n": int(len(d)),
                "n_x1": int((d["x"] == 1).sum())}
    yt = d["y"] - d.groupby("g")["y"].transform("mean")
    xt = d["x"] - d.groupby("g")["x"].transform("mean")
    sxx = float((xt ** 2).sum())
    beta = float((xt * yt).sum() / sxx)
    e = yt - beta * xt
    s = (xt * e).groupby(d["g"]).sum()
    G, N = int(s.size), int(len(d))
    var = float((s ** 2).sum()) / sxx ** 2 * G / (G - 1) * (N - 1) / max(N - 2, 1)
    se = math.sqrt(var)
    t = beta / se if se > 0 else float("nan")
    p = float(2 * SS.t.sf(abs(t), G - 1)) if se > 0 else None
    return {"beta": beta, "se": se, "t": t, "p": p, "dates": G, "n": N, "n_x1": int((d["x"] == 1).sum())}


def cluster_mean(y, g) -> dict:
    d = pd.DataFrame({"y": np.asarray(y, float), "g": np.asarray(g)}).dropna()
    if len(d) < 3 or d["g"].nunique() < 3:
        return {"mean": None, "p": None, "n": int(len(d)), "dates": int(d["g"].nunique())}
    m = float(d["y"].mean())
    s = (d["y"] - m).groupby(d["g"]).sum()
    G, N = int(s.size), int(len(d))
    se = math.sqrt(float((s ** 2).sum()) * G / (G - 1)) / N
    t = m / se if se > 0 else float("nan")
    return {"mean": m, "se": se, "p": float(2 * SS.t.sf(abs(t), G - 1)) if se > 0 else None, "n": N, "dates": G}


def dedup(rows: pd.DataFrame, gap: int = DEDUP) -> pd.DataFrame:
    """同じ銘柄で gap 営業日以内に続いた行は、残した行から数えて飛ばす（最初の1回だけ）。"""
    if rows.empty:
        return rows
    rows = rows.sort_values(["Code", "k"])
    keep = np.zeros(len(rows), bool)
    codes, ks = rows["Code"].to_numpy(), rows["k"].to_numpy()
    last_c, last_k = None, None
    for i in range(len(rows)):
        if codes[i] != last_c or ks[i] - last_k > gap:
            keep[i] = True
            last_c, last_k = codes[i], ks[i]
    return rows[keep]


def drop_near(ctl: pd.DataFrame, ev_raw: pd.DataFrame, gap: int = DEDUP) -> pd.DataFrame:
    """比べる相手から、同じ銘柄の出来事（重なりを除く前）の前後 gap 営業日の行を外す。"""
    if ctl.empty or ev_raw.empty:
        return ctl
    evk = ev_raw.groupby("Code")["k"].apply(lambda s: np.sort(s.to_numpy())).to_dict()
    bad = np.zeros(len(ctl), bool)
    for i, (c, k) in enumerate(zip(ctl["Code"].to_numpy(), ctl["k"].to_numpy())):
        a = evk.get(c)
        if a is not None:
            j = np.searchsorted(a, k)
            near = (j < len(a) and abs(a[j] - k) <= gap) or (j > 0 and abs(a[j - 1] - k) <= gap)
            bad[i] = near
    return ctl[~bad]


# ---------------------------------------------------------------------- #
def load_panel(md_path, bars_path, cal_path):
    val = {}
    cal = pd.read_parquet(cal_path)
    days = trading_days(cal)
    pos = pd.Series(np.arange(len(days)), index=days)
    md = pd.read_parquet(md_path, columns=["PubDate", "Date", "Code", "LongVol", "ShrtVol"])
    md["Date"] = pd.to_datetime(md["Date"])
    md["PubDate"] = pd.to_datetime(md["PubDate"])
    md["Code"] = md["Code"].astype(str)
    val["md_rows"] = int(len(md))
    val["md_first"], val["md_last"] = str(md["Date"].min().date()), str(md["Date"].max().date())
    val["md_codes"] = int(md["Code"].nunique())
    val["md_dup"] = int(md.duplicated(["Date", "Code"]).sum())
    val["md_nontrading"] = int((~md["Date"].isin(days)).sum())
    val["md_pub_nontrading"] = int((~md["PubDate"].isin(days)).sum())
    val["md_negative"] = int(((md["LongVol"] < 0) | (md["ShrtVol"] < 0)).sum())
    val["md_nan"] = int(md[["LongVol", "ShrtVol"]].isna().any(axis=1).sum())
    md["k"] = md["Date"].map(pos)
    md["kp"] = md["PubDate"].map(pos)
    lag = (md["kp"] - md["k"]).value_counts().sort_index()
    val["md_pub_lag_tradingdays"] = {str(int(a)): int(b) for a, b in lag.items()}

    bars = pd.read_parquet(bars_path, columns=["Date", "Code", "Vo", "Va", "AdjO", "AdjC", "AdjVo", "AdjFactor"])
    bars["Date"] = pd.to_datetime(bars["Date"])
    bars["Code"] = bars["Code"].astype(str)
    val["bars_last"] = str(bars["Date"].max().date())
    val["bars_dup"] = int(bars.duplicated(["Date", "Code"]).sum())
    val["bars_nontrading"] = int((~bars["Date"].isin(days)).sum())
    bars = bars.sort_values(["Code", "Date"]).reset_index(drop=True)
    bars["k"] = bars["Date"].map(pos)
    g = bars.groupby("Code", sort=False)
    bars["va20"] = g["Va"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    bars["avo20"] = g["AdjVo"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    bars["vo20"] = g["Vo"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    r = bars["AdjVo"] / bars["Vo"].where(bars["Vo"] > 0)
    bars["adjr"] = r.groupby(bars["Code"], sort=False).transform(lambda s: s.ffill().bfill())
    for h in HORIZONS:
        bars[f"ret{h}"] = g["AdjC"].shift(-h) / g["AdjO"].shift(-1) - 1.0
        bars[f"edate{h}"] = g["Date"].shift(-h)
    bars["entry_date"] = g["Date"].shift(-1)
    # 本番の +10% のラベル（build_dataset.attach_rise_label・DEFAULT_RISE）
    cfg = BDS.DEFAULT_RISE
    spec = LS.for_model("lgbm")
    assert (cfg.threshold, cfg.end_ratio, cfg.horizon, cfg.end_window, cfg.entry, cfg.require_uptrend,
            cfg.trend_short, cfg.trend_long, cfg.vol_norm_k, cfg.keep_days) == \
           (spec["threshold"], spec["end_ratio"], spec["horizon"], spec["end_window"], spec["entry"],
            spec["require_uptrend"], spec["trend_short"], spec["trend_long"], spec["vol_norm_k"], 0), "label spec"
    lab = bars[["Code", "Date"]].copy()
    lab["close"], lab["open"] = bars["AdjC"], bars["AdjO"]
    lab = BDS.attach_rise_label(lab, cfg)
    bars["label10"] = lab["label"].to_numpy()
    # 同じ公表日の全銘柄平均（同じ測り方: P の行の翌行の寄り → P+h 行の終値）
    mkt = bars.groupby("Date")[[f"ret{h}" for h in HORIZONS]].mean()
    return md, bars, days, pos, mkt, val


def attach_rows(md, bars, days):
    """margindaily の各行に、t と t−w の値と、公表日 P の行の将来の値をつける。"""
    x = md.merge(bars[["Code", "k", "AdjC", "va20", "avo20", "adjr", "AdjFactor"]], on=["Code", "k"], how="left")
    x["R"] = x["LongVol"] / x["ShrtVol"].where(x["ShrtVol"] > 0)
    x["L_adj"] = x["LongVol"] * x["adjr"]
    x["S_adj"] = x["ShrtVol"] * x["adjr"]
    for w in GRID_WIN:
        prev = x[["Code", "k", "R", "AdjC", "ShrtVol", "S_adj", "L_adj", "avo20"]].copy()
        prev["k"] = prev["k"] + w
        prev = prev.rename(columns={c: f"{c}_p{w}" for c in prev.columns if c not in ("Code", "k")})
        x = x.merge(prev, on=["Code", "k"], how="left")
        x[f"rr{w}"] = x["R"] / x[f"R_p{w}"]
        x[f"pc{w}"] = x["AdjC"] / x[f"AdjC_p{w}"] - 1.0
        x[f"elig{w}"] = (x["R"].notna() & x[f"R_p{w}"].notna() & x[f"pc{w}"].notna()
                         & (x["va20"] >= LIQ_YEN) & (x[f"S_adj_p{w}"] >= FLOOR_DAYS * x[f"avo20_p{w}"]))
    # 公表日 P の行（その銘柄の P の日足）から将来の値
    fut = bars[["Code", "Date", "entry_date", "label10"] + [f"ret{h}" for h in HORIZONS]
               + [f"edate{h}" for h in HORIZONS]].rename(columns={"Date": "PubDate"})
    x = x.merge(fut, on=["Code", "PubDate"], how="left")
    return x


def build_sets(x, w, mult, drop):
    el = x[x[f"elig{w}"] & (x[f"pc{w}"] <= drop)]
    ev_raw = el[el[f"rr{w}"] >= mult]
    ev = dedup(ev_raw)
    ctl = dedup(drop_near(el[el[f"rr{w}"] < mult], ev_raw))
    return ev, ctl, ev_raw


def excess(df, mkt, h):
    m = df["PubDate"].map(mkt[f"ret{h}"])
    return df[f"ret{h}"] - m


def compare(ev, ctl, mkt, h, label=False):
    a = ev.assign(x=1.0)
    b = ctl.assign(x=0.0)
    d = pd.concat([a, b], ignore_index=True)
    y = d["label10"] if label else excess(d, mkt, h)
    return fe_cluster(y, d["x"], d["Date"])


# ---------------------------------------------------------------------- #
def breakdown_grid(bd, pos, codes):
    bd = bd[bd["Code"].isin(codes)].copy()
    bd["k"] = bd["Date"].map(pos)
    k0, k1 = int(bd["k"].min()), int(bd["k"].max())
    cidx = {c: i for i, c in enumerate(sorted(codes))}
    shape = (len(cidx), k1 - k0 + 1)
    ci = bd["Code"].map(cidx).to_numpy()
    ki = (bd["k"] - k0).to_numpy(int)
    mats = {}
    for col in BUY + SELL:
        m = np.zeros(shape)
        m[ci, ki] = bd[col].fillna(0).to_numpy()
        mats[col] = np.concatenate([np.zeros((shape[0], 1)), np.cumsum(m, axis=1)], axis=1)
    obs = np.zeros(shape)
    obs[ci, ki] = 1.0
    mats["_obs"] = np.concatenate([np.zeros((shape[0], 1)), np.cumsum(obs, axis=1)], axis=1)
    return mats, cidx, k0, k1


def window_sum(mats, cidx, k0, k1, codes, a_rel, b_rel, ks, col):
    """各行（銘柄・k）の k+a_rel〜k+b_rel（両端を含む）の合計。範囲の外は NaN。"""
    out = np.full(len(ks), np.nan)
    for i, (c, k) in enumerate(zip(codes, ks)):
        r = cidx.get(c)
        lo, hi = k + a_rel - k0, k + b_rel - k0
        if r is None or lo < 0 or hi > k1 - k0:
            continue
        cs = mats[col][r]
        out[i] = cs[hi + 1] - cs[lo]
    return out


def bd_shares(rows, mats, cidx, k0, k1):
    codes, ks = rows["Code"].to_numpy(), rows["k"].to_numpy(int)
    res = {}
    for tag, (a, b, need) in {"win": (-(WIN - 1), 0, WIN), "base": (-BASE_LO, -BASE_HI, BASE_MIN)}.items():
        n_obs = window_sum(mats, cidx, k0, k1, codes, a, b, ks, "_obs")
        sums = {c: window_sum(mats, cidx, k0, k1, codes, a, b, ks, c) for c in BUY + SELL}
        buy = sum(sums[c] for c in BUY)
        sell = sum(sums[c] for c in SELL)
        ok = (n_obs >= need) & (buy > 0) & (sell > 0)
        res[f"{tag}_ok"] = ok
        res[f"{tag}_buy"], res[f"{tag}_sell"] = np.where(ok, buy, np.nan), np.where(ok, sell, np.nan)
        for name, (cols, den) in SHARES.items():
            num = sum(sums[c] for c in cols)
            res[f"{tag}_{name}"] = np.where(ok, num / (buy if den == "buy" else sell), np.nan)
        res[f"{tag}_newbuy_per_cashsell"] = np.where(ok & (sums["LongSellVa"] > 0),
                                                    sums["MrgnBuyNewVa"] / np.where(sums["LongSellVa"] > 0,
                                                                                    sums["LongSellVa"], 1), np.nan)
    return pd.DataFrame(res, index=rows.index)


def jsf_grid(jp, pos, codes):
    jp = jp[jp["Code"].isin(codes) & jp["observed"]].copy()
    jp["k"] = jp["app_date"].map(pos)
    jp = jp.dropna(subset=["k"])
    k0, k1 = int(jp["k"].min()), int(jp["k"].max())
    cidx = {c: i for i, c in enumerate(sorted(set(jp["Code"])))}
    shape = (len(cidx), k1 - k0 + 1)
    ci = jp["Code"].map(cidx).to_numpy()
    ki = (jp["k"] - k0).to_numpy(int)
    mats = {}
    for col in JSF_FLOWS:
        m = np.zeros(shape)
        m[ci, ki] = jp[col].fillna(0).to_numpy()
        mats[col] = np.concatenate([np.zeros((shape[0], 1)), np.cumsum(m, axis=1)], axis=1)
    obs = np.zeros(shape)
    obs[ci, ki] = 1.0
    mats["_obs"] = np.concatenate([np.zeros((shape[0], 1)), np.cumsum(obs, axis=1)], axis=1)
    return mats, cidx, k0, k1


def jsf_flows(rows, mats, cidx, k0, k1, split_free):
    """3日の流れ ÷（3 × 20日平均出来高）と、直前20営業日の同じ値。株数どうし（分割の入る行は外す）。"""
    codes, ks = rows["Code"].to_numpy(), rows["k"].to_numpy(int)
    vol = rows["vo20"].to_numpy(float)
    res = {}
    nw = window_sum(mats, cidx, k0, k1, codes, -(WIN - 1), 0, ks, "_obs")
    nb = window_sum(mats, cidx, k0, k1, codes, -BASE_LO, -BASE_HI, ks, "_obs")
    ok = (nw >= WIN) & (nb >= BASE_MIN) & (vol > 0) & split_free
    res["jsf_ok"] = ok
    for col in JSF_FLOWS:
        w = window_sum(mats, cidx, k0, k1, codes, -(WIN - 1), 0, ks, col)
        b = window_sum(mats, cidx, k0, k1, codes, -BASE_LO, -BASE_HI, ks, col)
        res[f"win_{col}"] = np.where(ok, w / (WIN * vol), np.nan)
        res[f"base_{col}"] = np.where(ok, b / (np.where(nb > 0, nb, 1) * vol), np.nan)
    return pd.DataFrame(res, index=rows.index)


def summarize_pair(ev, ctl, cols_win, cols_base, names):
    out = {}
    for name, cw, cb in zip(names, cols_win, cols_base):
        e_ok = ev[cw].notna() & ev[cb].notna()
        diff = (ev.loc[e_ok, cw] - ev.loc[e_ok, cb])
        cm = cluster_mean(diff, ev.loc[e_ok, "Date"])
        c_ok = ctl[cw].notna() & ctl[cb].notna()
        cdiff = (ctl.loc[c_ok, cw] - ctl.loc[c_ok, cb])
        both = pd.concat([ev.loc[e_ok].assign(x=1.0, y=diff), ctl.loc[c_ok].assign(x=0.0, y=cdiff)])
        fe_level = fe_cluster(pd.concat([ev.loc[e_ok, cw], ctl.loc[c_ok, cw]]),
                              np.r_[np.ones(e_ok.sum()), np.zeros(c_ok.sum())],
                              pd.concat([ev.loc[e_ok, "Date"], ctl.loc[c_ok, "Date"]]))
        out[name] = {
            "events_n": int(e_ok.sum()),
            "events_win_median": float(ev.loc[e_ok, cw].median()) if e_ok.any() else None,
            "events_base_median": float(ev.loc[e_ok, cb].median()) if e_ok.any() else None,
            "events_win_mean": float(ev.loc[e_ok, cw].mean()) if e_ok.any() else None,
            "events_base_mean": float(ev.loc[e_ok, cb].mean()) if e_ok.any() else None,
            "events_up_share": float((diff > 0).mean()) if e_ok.any() else None,
            "events_vs_own_base": cm,
            "controls_n": int(c_ok.sum()),
            "controls_win_median": float(ctl.loc[c_ok, cw].median()) if c_ok.any() else None,
            "controls_base_median": float(ctl.loc[c_ok, cb].median()) if c_ok.any() else None,
            "controls_win_mean": float(ctl.loc[c_ok, cw].mean()) if c_ok.any() else None,
            "events_vs_controls_win_level": fe_level,
            "events_vs_controls_change": fe_cluster(both["y"], both["x"], both["Date"]),
        }
    return out


# ---------------------------------------------------------------------- #
def independent_check(md, bars, days, x_main_ev, rng):
    """出来事の判定を、別の書き方（銘柄ごとの辞書と営業日の並びのループ）で作り直して突き合わせる（300銘柄）。"""
    codes = sorted(set(md["Code"]))
    pick = set(rng.choice(codes, size=min(300, len(codes)), replace=False))
    dl = list(days)
    ix = {d: i for i, d in enumerate(dl)}
    bsub = bars[bars["Code"].isin(pick)]
    msub = md[md["Code"].isin(pick)]
    found = set()
    for c, bg in bsub.groupby("Code"):
        bg = bg.sort_values("Date")
        va = bg["Va"].to_numpy(float)
        avo = bg["AdjVo"].to_numpy(float)
        vo = bg["Vo"].to_numpy(float)
        adjc = bg["AdjC"].to_numpy(float)
        bd = list(bg["Date"])
        rowof = {d: i for i, d in enumerate(bd)}
        # adjr: AdjVo/Vo（出来高0の日は前の値、先頭は後ろの値）
        adjr = np.where(vo > 0, avo / np.where(vo > 0, vo, 1), np.nan)
        s = pd.Series(adjr).ffill().bfill().to_numpy()
        mg = msub[msub["Code"] == c].set_index("Date")
        for t, mrow in mg.iterrows():
            if t not in ix or ix[t] < WIN:
                continue
            t3 = dl[ix[t] - WIN]
            if t3 not in mg.index or t not in rowof or t3 not in rowof:
                continue
            i, i3 = rowof[t], rowof[t3]
            L, S = mrow["LongVol"], mrow["ShrtVol"]
            L3, S3 = mg.loc[t3, "LongVol"], mg.loc[t3, "ShrtVol"]
            if not (S > 0 and S3 > 0):
                continue
            if i < 19 or i3 < 19:
                continue
            va20 = va[i - 19:i + 1].mean()
            avo20_3 = avo[i3 - 19:i3 + 1].mean()
            if not (va20 >= LIQ_YEN and S3 * s[i3] >= FLOOR_DAYS * avo20_3):
                continue
            rr = (L / S) / (L3 / S3)
            pc = adjc[i] / adjc[i3] - 1.0
            if rr >= RATIO_MULT and pc <= PRICE_DROP:
                found.add((c, t))
    mine = {(c, t) for c, t in zip(x_main_ev["Code"], x_main_ev["Date"]) if c in pick}
    return {"codes": len(pick), "events_loop": len(found), "events_main": len(mine),
            "only_loop": len(found - mine), "only_main": len(mine - found)}


def independent_outcomes(rows, bars, mkt, rng):
    """将来の値上がりと超過を、銘柄ごとの日足の並びから1行ずつ作り直して突き合わせる（最大300行）。"""
    rows = rows.dropna(subset=[f"ret{MAIN_H}"])
    if rows.empty:
        return {}
    take = rows.sample(min(300, len(rows)), random_state=SEED)
    mism = {h: 0 for h in HORIZONS}
    leak = 0
    for _, r in take.iterrows():
        bg = bars[bars["Code"] == r["Code"]].sort_values("Date").reset_index(drop=True)
        i = bg.index[bg["Date"] == r["PubDate"]]
        if len(i) != 1:
            mism[MAIN_H] += 1
            continue
        i = int(i[0])
        if bg.loc[i + 1, "Date"] <= r["PubDate"]:
            leak += 1
        for h in HORIZONS:
            if i + h >= len(bg):
                continue
            v = bg.loc[i + h, "AdjC"] / bg.loc[i + 1, "AdjO"] - 1.0
            if not np.isclose(v, r[f"ret{h}"], rtol=0, atol=1e-12):
                mism[h] += 1
    return {"rows": int(len(take)), "mismatch": {str(k): v for k, v in mism.items()}, "entry_not_after_pub": leak}


def independent_label(rows, bars):
    """+10% のラベルを、定義（翌行の寄り・20行の終値の最大 ≥ +10%・終盤5行平均 ≥ +5%・MA5 ≥ MA20）から作り直す。"""
    rows = rows.dropna(subset=["label10"])
    take = rows.sample(min(300, len(rows)), random_state=SEED + 1)
    mism = 0
    for _, r in take.iterrows():
        bg = bars[bars["Code"] == r["Code"]].sort_values("Date").reset_index(drop=True)
        i = int(bg.index[bg["Date"] == r["PubDate"]][0])
        c = bg["AdjC"].to_numpy(float)
        o = bg["AdjO"].to_numpy(float)
        entry = o[i + 1]
        fut = c[i + 1:i + 21]
        hit = fut.max() / entry - 1.0 >= 0.10 - 1e-12
        end = c[i + 16:i + 21].mean() / entry - 1.0 >= 0.05 - 1e-12
        ma5 = c[i + 16:i + 21].mean()
        ma20 = c[i + 1:i + 21].mean()
        lab = float(hit and end and ma5 >= ma20)
        if lab != r["label10"]:
            mism += 1
    return {"rows": int(len(take)), "mismatch": mism}


# ---------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", required=True)
    ap.add_argument("--bars", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--bd-dir", required=True)
    ap.add_argument("--jsf-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print("[e159] 手元だけで回す（Actions のログは公開。日証金・日々の信用残・売買内訳の値を出さない）")
        return 2
    rng = np.random.default_rng(SEED)
    out = {}

    md, bars, days, pos, mkt, val = load_panel(a.md, a.bars, a.cal)
    x = attach_rows(md, bars, days)
    out["validation"] = val
    w = WIN
    ev, ctl, ev_raw = build_sets(x, w, RATIO_MULT, PRICE_DROP)
    ctl_ref = ctl[ctl[f"rr{w}"] <= CTRL_REF_MAX]
    elig = x[x[f"elig{w}"]]
    out["counts"] = {
        "rows_with_ratio_3d": int((x["R"].notna() & x[f"R_p{w}"].notna() & x[f"pc{w}"].notna()).sum()),
        "eligible_rows": int(len(elig)),
        "drops": int((elig[f"pc{w}"] <= PRICE_DROP).sum()),
        "events_raw": int(len(ev_raw)), "events": int(len(ev)), "event_codes": int(ev["Code"].nunique()),
        "event_dates": int(ev["Date"].nunique()), "controls": int(len(ctl)), "controls_ref_le1": int(len(ctl_ref)),
        "event_first": str(ev["Date"].min().date()), "event_last": str(ev["Date"].max().date()),
        "events_per_month": {str(k): int(v) for k, v in ev.groupby(ev["Date"].dt.to_period("M")).size().items()},
        "max_events_one_day": int(ev.groupby("Date").size().max()),
    }
    for h in HORIZONS:
        out["counts"][f"events_with_{h}d"] = int(ev[f"ret{h}"].notna().sum())
        out["counts"][f"controls_with_{h}d"] = int(ctl[f"ret{h}"].notna().sum())
    out["counts"]["events_with_label"] = int(ev["label10"].notna().sum())
    # 先読みの確かめ: 公表日 > 基準日、寄りの日 > 公表日
    allr = pd.concat([ev, ctl])
    out["validation"]["pub_not_after_t"] = int((allr["PubDate"] <= allr["Date"]).sum())
    out["validation"]["entry_not_after_pub"] = int((allr["entry_date"].notna()
                                                    & (allr["entry_date"] <= allr["PubDate"])).sum())
    out["validation"]["no_bar_on_pubdate"] = int(allr["entry_date"].isna().sum())
    out["validation"]["split_on_t"] = int((allr["AdjFactor"].fillna(1) != 1).sum())
    out["validation"]["events_from_zero_long"] = int(np.isinf(ev[f"rr{w}"]).sum())
    out["validation"]["events_long_zero_now"] = int((ev["LongVol"] == 0).sum())
    out["validation"]["independent_events"] = independent_check(md, bars, days, ev_raw, rng)
    out["validation"]["independent_returns"] = independent_outcomes(pd.concat([ev, ctl]), bars, mkt, rng)
    out["validation"]["independent_label"] = independent_label(pd.concat([ev, ctl]), bars)
    out["validation"]["event_rr_range"] = [float(ev[f"rr{w}"].min()), float(ev[f"rr{w}"].max())]
    out["validation"]["event_pc_range"] = [float(ev[f"pc{w}"].min()), float(ev[f"pc{w}"].max())]
    out["validation"]["control_rr_max"] = float(ctl[f"rr{w}"].max())
    out["validation"]["inf_rr"] = int(np.isinf(x[f"rr{w}"]).sum())

    # ---- シグナル ---- #
    sig = {}
    for h in HORIZONS:
        sig[f"excess{h}"] = {
            "events": cluster_mean(excess(ev, mkt, h), ev["Date"]),
            "controls": cluster_mean(excess(ctl, mkt, h), ctl["Date"]),
            "controls_ref_le1": cluster_mean(excess(ctl_ref, mkt, h), ctl_ref["Date"]),
            "all_eligible": cluster_mean(excess(elig, mkt, h), elig["Date"]),
            "events_vs_controls": compare(ev, ctl, mkt, h),
            "events_vs_controls_ref_le1": compare(ev, ctl_ref, mkt, h),
        }
    sig["label10"] = {
        "events_rate": float(ev["label10"].mean()), "events_n": int(ev["label10"].notna().sum()),
        "controls_rate": float(ctl["label10"].mean()), "controls_n": int(ctl["label10"].notna().sum()),
        "controls_ref_le1_rate": float(ctl_ref["label10"].mean()),
        "all_eligible_rate": float(elig["label10"].mean()), "all_eligible_n": int(elig["label10"].notna().sum()),
        "events_vs_controls": compare(ev, ctl, mkt, MAIN_H, label=True),
        "events_vs_controls_ref_le1": compare(ev, ctl_ref, mkt, MAIN_H, label=True),
    }
    # 前半・後半（20営業日の結果がある出来事の日付の中央で分ける）
    evd = ev.dropna(subset=[f"ret{MAIN_H}"])
    dates = np.sort(evd["Date"].unique())
    cut = dates[(len(dates) - 1) // 2] if len(dates) else None
    halves = {}
    if cut is not None:
        for name, sel_e, sel_c in (("first", ev["Date"] <= cut, ctl["Date"] <= cut),
                                   ("second", ev["Date"] > cut, ctl["Date"] > cut)):
            halves[name] = compare(ev[sel_e], ctl[sel_c], mkt, MAIN_H)
        halves["cut_date"] = str(pd.Timestamp(cut).date())
    sig["halves"] = halves
    main = sig[f"excess{MAIN_H}"]["events_vs_controls"]
    b, p = main.get("beta"), main.get("p")
    hb = [halves.get(k, {}).get("beta") for k in ("first", "second")]
    if b is None or p is None or any(v is None for v in hb):
        verdict = "判断できない（数が足りない）"
    elif p < 0.05 and b > 0 and all(v > 0 for v in hb):
        verdict = "上昇のシグナル（同じくらい下げた銘柄より上がる）"
    elif p < 0.05 and b < 0 and all(v < 0 for v in hb):
        verdict = "逆のシグナル（同じくらい下げた銘柄より上がらない）"
    else:
        verdict = "判断できない（差がはっきりしない）"
    sig["verdict"] = verdict
    out["signal"] = sig

    # ---- 参考の表 ---- #
    grid = []
    for gw in GRID_WIN:
        for gm in GRID_RATIO:
            for gd in GRID_DROP:
                e2, c2, _ = build_sets(x, gw, gm, gd)
                r = compare(e2, c2, mkt, MAIN_H)
                rl = compare(e2, c2, mkt, MAIN_H, label=True)
                grid.append({"win": gw, "ratio": gm, "drop": gd, "events": int(len(e2)),
                             "events_20d": int(e2[f"ret{MAIN_H}"].notna().sum()), "controls": int(len(c2)),
                             "beta20": r.get("beta"), "p20": r.get("p"), "dates": r.get("dates"),
                             "label_diff": rl.get("beta"), "label_p": rl.get("p"),
                             "events_excess20": cluster_mean(excess(e2, mkt, MAIN_H), e2["Date"]).get("mean"),
                             "events_label_rate": float(e2["label10"].mean()) if len(e2) else None})
    out["grid"] = grid

    # ---- 原因: 倍率の上昇を分ける ---- #
    def decomp(df):
        dl = np.log(df["L_adj"] / df[f"L_adj_p{w}"])
        ds = np.log(df["S_adj"] / df[f"S_adj_p{w}"])
        ok = np.isfinite(dl) & np.isfinite(ds)
        dl, ds = dl[ok], ds[ok]
        dr = dl - ds
        return {"n": int(ok.sum()), "long_up_share": float((dl > 0).mean()), "short_down_share": float((ds < 0).mean()),
                "both_share": float(((dl > 0) & (ds < 0)).mean()),
                "long_driven_share": float((dl >= -ds).mean()),
                "median_dlogL": float(dl.median()), "median_dlogS": float(ds.median()),
                "median_dlogR": float(dr.median()),
                "median_long_chg_pct": float(np.expm1(dl).median()), "median_short_chg_pct": float(np.expm1(ds).median()),
                "median_dL_per_vol": float(((df["L_adj"] - df[f"L_adj_p{w}"]) / df[f"avo20_p{w}"])[ok].median()),
                "median_dS_per_vol": float(((df["S_adj"] - df[f"S_adj_p{w}"]) / df[f"avo20_p{w}"])[ok].median())}
    out["decomposition"] = {"events": decomp(ev), "controls": decomp(ctl)}

    # ---- 原因: 売買内訳 ---- #
    bd, bd_stats = BA.read(a.bd_dir, calendar=pd.read_parquet(a.cal), value_cols=BA.ALL_VALUE_COLS,
                           since="2026-07-01")
    out["validation"]["breakdown"] = bd_stats
    vb = bars.merge(bd, on=["Date", "Code"], how="inner")
    tot_buy = vb[list(BUY)].sum(axis=1)
    tot_sell = vb[list(SELL)].sum(axis=1)
    out["validation"]["breakdown_buy_eq_sell"] = float(np.isclose(tot_buy, tot_sell, rtol=1e-9, atol=0.5).mean())
    out["validation"]["breakdown_buy_eq_va"] = float(np.isclose(tot_buy, vb["Va"], rtol=1e-6, atol=0.5).mean())
    out["validation"]["breakdown_rows_matched"] = int(len(vb))
    codes = set(ev["Code"]) | set(ctl["Code"])
    mats, cidx, k0, k1 = breakdown_grid(bd, pos, codes)
    evb = pd.concat([ev, bd_shares(ev, mats, cidx, k0, k1)], axis=1)
    ctb = pd.concat([ctl, bd_shares(ctl, mats, cidx, k0, k1)], axis=1)
    names = list(SHARES) + ["newbuy_per_cashsell"]
    out["breakdown"] = summarize_pair(evb, ctb, [f"win_{n}" for n in names], [f"base_{n}" for n in names], names)
    out["breakdown"]["_coverage"] = {"events_with_window": int(evb["win_ok"].sum()),
                                     "controls_with_window": int(ctb["win_ok"].sum()),
                                     "breakdown_last": bd_stats.get("last")}

    # ---- 原因: 日証金 ---- #
    hist = V1.load_hist(os.path.join(a.jsf_dir, "jsf_hist.parquet"))
    daily = V1.load_daily(os.path.join(a.jsf_dir, "jsf_balance.parquet"), os.path.join(a.jsf_dir, "jsf_lending.parquet"))
    hist = hist[hist["app_date"] >= "2026-07-01"]
    daily = daily[daily["app_date"] >= "2026-07-01"]
    jp = V2.panel_v2(hist, daily, days)
    jo = jp[jp["observed"]]
    ident = (jo.groupby("Code")["loan_bal"].diff() - (jo["loan_new"] - jo["loan_ret"])).abs() <= 0.5
    has_prev = jo.groupby("Code")["loan_bal"].shift().notna()
    out["validation"]["jsf_loan_identity"] = float(ident[has_prev].mean())
    out["validation"]["jsf_rows"] = int(len(jo))
    out["validation"]["jsf_last"] = str(jo["app_date"].max().date())
    jm, jc, jk0, jk1 = jsf_grid(jp, pos, codes)
    # 分割の入る行（t−22〜t に AdjFactor ≠ 1）は株数の比べに使わない
    spl = bars[bars["AdjFactor"].fillna(1) != 1][["Code", "k"]]
    sk = spl.groupby("Code")["k"].apply(lambda s: np.sort(s.to_numpy())).to_dict()

    def split_free(df):
        okk = []
        for c, k in zip(df["Code"], df["k"]):
            a_ = sk.get(c)
            okk.append(a_ is None or not np.any((a_ >= k - BASE_LO) & (a_ <= k)))
        return np.array(okk, bool)
    evj = evb.merge(bars[["Code", "k", "vo20"]], on=["Code", "k"], how="left")
    ctj = ctb.merge(bars[["Code", "k", "vo20"]], on=["Code", "k"], how="left")
    evj = pd.concat([evj, jsf_flows(evj, jm, jc, jk0, jk1, split_free(evj))], axis=1)
    ctj = pd.concat([ctj, jsf_flows(ctj, jm, jc, jk0, jk1, split_free(ctj))], axis=1)
    out["jsf"] = summarize_pair(evj, ctj, [f"win_{c}" for c in JSF_FLOWS], [f"base_{c}" for c in JSF_FLOWS],
                                list(JSF_FLOWS))
    out["jsf"]["_coverage"] = {"events_with_jsf": int(evj["jsf_ok"].sum()), "controls_with_jsf": int(ctj["jsf_ok"].sum()),
                               "events_split_excluded": int((~split_free(evj)).sum())}

    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda o: None if o is None else float(o))
    print(json.dumps({"counts": out["counts"], "verdict": verdict,
                      "main": out["signal"][f"excess{MAIN_H}"]["events_vs_controls"],
                      "halves": out["signal"]["halves"]}, ensure_ascii=False, default=float, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
