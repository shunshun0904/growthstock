#!/usr/bin/env python3
"""
実験155: 日次の信用データ（2026-09-25 からの日々の信用残・売買内訳）で、+10% の正例と負例に差があるか（傾向分析。検証だけ）。
docs/MODEL_ADOPTION_RULES.md §130。本番（予測・学習・画面）は変えない。

経緯（2026-12-17）: 運用者の依頼「この、日次の信用取引データ以降だけでよいので、正例となったサンプル（銘柄）とそうでない銘柄の
傾向分析をしたいです。なにか両群で有意に差が出る知見が欲しいです。ダッシュボードへの反映は結果を見てから判断します。」
選択（AskUserQuestion）: 正例「+10%（推奨）」（本番の +10% のモデルの目的変数）・データ「日々の信用残（推奨）」「売買内訳
（新規・返済）」・基準「先に決めた基準で判定（推奨）」。

2段に分ける（Actions のログは公開なので、銘柄ごとの値・値の分布は Actions に出さない）
  --extract（Run Experiment。archive=convert・private_out=e155-work）: Build dataset の学習データ（本番の +10% のラベル）と、
      data-raw の日々の信用残・日足、保管の売買内訳から、候補ごとの項目を作って research/_data/private_out/e155_samples.parquet
      に書く（非公開の下書き e155-work に上がる）。ログには件数だけ
  --analyze PATH（手元だけ。Actions では止める）: 上の表を読み、先に決めた検定をする

対象（先に決めた）: 学習データの行のうち、候補日が「日々の信用残が初めて公表された日（全銘柄で最初の公表日）」以降で、
ラベル（+10%）が決まっている行。

項目（先に決めた。どれも候補日の夕方に分かる値だけ）
  日々の信用残: 公表日が候補日以前の、いちばん新しい基準日 b の行を使う。株数は J-Quants の AdjFactor で最新の単位にそろえる
    long_pnl      買い方の評価損益率 = 候補日の終値 ÷ 買いの平均建値 − 1（平均建値 = 買い残の金額 ÷ 株数）
    short_pnl     売り方の評価損益率 = 1 − 候補日の終値 ÷ 売りの平均建値
    credit_ratio  信用倍率 = 買い残 ÷ 売り残（売り残 0 株は欠測）
    long_days     買い残 ÷ b までの20営業日の平均出来高（何日分か）
    short_days    売り残 ÷ 同じ平均出来高
    long_mcap     買い残の時価（買い残 × 候補日の終値）÷ 時価総額
    long_chg_1/5/20   買い残の 1・5・20 行前（基準日）からの増減率
    short_chg_1/5/20  売り残の同じ増減率
    long_avg_chg_5    買いの平均建値の5行前からの変化率
    ratio_chg_5       信用倍率の5行前からの変化（対数）
  売買内訳（候補日の前の営業日までの 5・20 営業日。約定代金の割合。買いの3列の合計 = 売りの4列の合計 = 売買代金）
    bd_newbuy_5/20    信用新規買い ÷ 売買代金
    bd_closesell_5/20 信用返済売り ÷ 売買代金
    bd_short_5        空売り（信用新規売り ＋ 信用以外の空売り）÷ 売買代金
    bd_netmargin_5    （信用新規買い − 信用返済売り）÷ 売買代金
    bd_cover_5        信用返済買い（買い戻し）÷ 売買代金
  has_margin      公表済みの日々の信用残がある（2値）

判定（先に決めた。結果を見てから変えない）
  1. 項目ごとに、正例と負例の値の順位の差を両側のマン・ホイットニーの検定で（欠測は除く。片方の群が10件未満なら検定しない）。
     has_margin はフィッシャーの正確検定。効果の大きさは AUC（正例の値が負例より大きい確率）
  2. 22項目まとめて偽発見率（ベンジャミニ・ホッホベルク）で補正し、q < 0.05 を「差がある」
  3. 「差がある」項目は、次の2つも満たすときだけ「頑健な差」とする
     R1 同じ候補日の中での順位（その日に2件以上ある日だけ）に直しても、p < 0.05 で同じ向き
     R2 直近20日の値上がり（ret_20d）を一緒に入れたロジスティック回帰（どちらも順位を標準化）でも、項目の係数が p < 0.05 で同じ向き
  4. 参考（判定には使わない）: 期間の前半・後半それぞれの AUC
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
sys.path.insert(0, RESEARCH)
sys.path.insert(0, HERE)
import breakdown_archive as BA  # noqa: E402
import lab  # noqa: E402

TAG = "e155"
DATA_DIR = lab.DATA_DIR
ARCHIVE = os.path.join(DATA_DIR, "jq_archive")
BASE_DATASET = os.path.join(DATA_DIR, "dataset.parquet")
OUT_DIR = os.path.join(DATA_DIR, "private_out")
OUT_NAME = "e155_samples.parquet"
DAILY_FROM = "2026-09-25"
BD_SINCE = "2026-08-01"
CONTROL = "ret_20d"
FDR = 0.05
ALPHA = 0.05
MIN_GROUP = 10

MARGIN_FEATURES = [
    ("long_pnl", "買い方の評価損益率"), ("short_pnl", "売り方の評価損益率"), ("credit_ratio", "信用倍率"),
    ("long_days", "買い残 ÷ 20日平均出来高"), ("short_days", "売り残 ÷ 20日平均出来高"), ("long_mcap", "買い残の時価 ÷ 時価総額"),
    ("long_chg_1", "買い残の前日比"), ("long_chg_5", "買い残の5日前比"), ("long_chg_20", "買い残の20日前比"),
    ("short_chg_1", "売り残の前日比"), ("short_chg_5", "売り残の5日前比"), ("short_chg_20", "売り残の20日前比"),
    ("long_avg_chg_5", "買いの平均建値の5日前比"), ("ratio_chg_5", "信用倍率の5日前からの変化（対数）"),
]
BD_FEATURES = [
    ("bd_newbuy_5", "信用新規買いの割合（5日）"), ("bd_newbuy_20", "信用新規買いの割合（20日）"),
    ("bd_closesell_5", "信用返済売りの割合（5日）"), ("bd_closesell_20", "信用返済売りの割合（20日）"),
    ("bd_short_5", "空売りの割合（5日）"), ("bd_netmargin_5", "信用の新規買い − 返済売り（5日）"),
    ("bd_cover_5", "信用返済買い（買い戻し）の割合（5日）"),
]
FEATURES = MARGIN_FEATURES + BD_FEATURES
BINARY = ("has_margin", "公表済みの日々の信用残がある")
BUY_COLS = ("LongBuyVa", "MrgnBuyNewVa", "MrgnBuyCloseVa")
SELL_COLS = ("LongSellVa", "ShrtNoMrgnVa", "MrgnSellNewVa", "MrgnSellCloseVa")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _ns(x) -> pd.Series:
    """日付を datetime64[ns] にそろえる（parquet の us と文字列の ns が混ざると merge_asof が壊れる。実験154 で一度あった）。"""
    return pd.to_datetime(pd.Series(x), errors="coerce").astype("datetime64[ns]")


# --------------------------------------------------------------------------- #
# 項目を作る（--extract）
# --------------------------------------------------------------------------- #

def with_factor(bars: pd.DataFrame) -> pd.DataFrame:
    """日足に G（その日より後の AdjFactor の積）・最新の単位の終値と出来高・20営業日の平均出来高を足す。"""
    b = bars[["Code", "Date", "C", "Vo", "AdjFactor"]].copy()
    b["Code"] = b["Code"].astype(str)
    b["Date"] = _ns(b["Date"])
    b = b.sort_values(["Code", "Date"], kind="mergesort").drop_duplicates(["Code", "Date"], keep="last")
    b = b.reset_index(drop=True)
    f = pd.to_numeric(b["AdjFactor"], errors="coerce")
    lf = np.log(f.where(f > 0, 1.0).fillna(1.0))
    incl = lf.groupby(b["Code"]).transform(lambda s: s.iloc[::-1].cumsum().iloc[::-1])
    b["G"] = np.exp(incl - lf)
    c = pd.to_numeric(b["C"], errors="coerce")
    b["close_adj"] = c.where(c > 0) * b["G"]
    b["vol_adj"] = pd.to_numeric(b["Vo"], errors="coerce").fillna(0.0).clip(lower=0) / b["G"]
    b["vol20"] = b.groupby("Code")["vol_adj"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    return b


def margin_table(md: pd.DataFrame, bars_f: pd.DataFrame) -> pd.DataFrame:
    """日々の信用残の行ごとの項目（基準日 Date・公表日 PubDate）。株数は最新の単位。"""
    m = md[["Code", "Date", "PubDate", "LongVol", "ShrtVol", "LongVal", "ShrtVal"]].copy()
    m["Code"] = m["Code"].astype(str)
    m["Date"] = _ns(m["Date"])
    m["PubDate"] = _ns(m["PubDate"])
    m = m[(m["Date"] >= DAILY_FROM) & m["PubDate"].notna()]
    m = m.sort_values(["Code", "Date", "PubDate"], kind="mergesort").drop_duplicates(["Code", "Date"], keep="last")
    for c in ("LongVol", "ShrtVol", "LongVal", "ShrtVal"):
        v = pd.to_numeric(m[c], errors="coerce")
        m[c] = v.where(v >= 0)
    m = m.merge(bars_f[["Code", "Date", "G", "vol20"]], on=["Code", "Date"], how="left").reset_index(drop=True)
    m["L"] = m["LongVol"] / m["G"]
    m["S"] = m["ShrtVol"] / m["G"]
    m["avgL"] = (m["LongVal"] / m["L"]).where((m["L"] > 0) & (m["LongVal"] > 0))
    m["avgS"] = (m["ShrtVal"] / m["S"]).where((m["S"] > 0) & (m["ShrtVal"] > 0))
    m["credit_ratio"] = (m["LongVol"] / m["ShrtVol"]).where(m["ShrtVol"] > 0)
    g = m.groupby("Code", sort=False)
    for k in (1, 5, 20):
        pl, ps = g["L"].shift(k), g["S"].shift(k)
        m[f"long_chg_{k}"] = (m["L"] / pl - 1).where(pl > 0)
        m[f"short_chg_{k}"] = (m["S"] / ps - 1).where(ps > 0)
    pa = g["avgL"].shift(5)
    m["long_avg_chg_5"] = (m["avgL"] / pa - 1).where(pa > 0)
    pr = g["credit_ratio"].shift(5)
    m["ratio_chg_5"] = np.log(m["credit_ratio"] / pr).where((m["credit_ratio"] > 0) & (pr > 0))
    m["long_days"] = (m["L"] / m["vol20"]).where(m["vol20"] > 0)
    m["short_days"] = (m["S"] / m["vol20"]).where(m["vol20"] > 0)
    return m


def attach_margin(samples: pd.DataFrame, m: pd.DataFrame, bars_f: pd.DataFrame) -> pd.DataFrame:
    """
    候補（Code・Date・market_cap）に、公表日が候補日以前のいちばん新しい基準日の項目を付ける。行の並びは変えない。
    返す列: bal_date（使った基準日）・pub_date・日々の信用残の項目・has_margin。
    """
    s = samples[["Code", "Date", "market_cap"]].copy()
    s["Code"] = s["Code"].astype(str)
    s["Date"] = _ns(s["Date"])
    s["_i"] = np.arange(len(s))
    keep = ["Code", "PubDate", "Date", "L", "avgL", "avgS", "credit_ratio", "long_days", "short_days", "long_avg_chg_5",
            "ratio_chg_5"] + [f"{p}_chg_{k}" for p in ("long", "short") for k in (1, 5, 20)]
    right = m[keep].rename(columns={"Date": "bal_date", "PubDate": "pub_date"})
    right = right.sort_values(["pub_date", "bal_date"], kind="mergesort")
    j = pd.merge_asof(s.sort_values("Date", kind="mergesort"), right, left_on="Date", right_on="pub_date", by="Code",
                      direction="backward", allow_exact_matches=True)
    j = j.merge(bars_f[["Code", "Date", "close_adj"]], on=["Code", "Date"], how="left")
    j = j.sort_values("_i").reset_index(drop=True)
    j["long_pnl"] = (j["close_adj"] / j["avgL"] - 1).where(j["avgL"] > 0)
    j["short_pnl"] = (1 - j["close_adj"] / j["avgS"]).where(j["avgS"] > 0)
    j["long_mcap"] = (j["L"] * j["close_adj"] / (j["market_cap"] * 1e8)).where(j["market_cap"] > 0)
    j["has_margin"] = j["bal_date"].notna()
    cols = ["bal_date", "pub_date", "has_margin"] + [f for f, _ in MARGIN_FEATURES]
    out = j[cols].copy()
    out.index = samples.index
    return out


def breakdown_features(samples: pd.DataFrame, bd: pd.DataFrame, tdays: pd.DatetimeIndex) -> pd.DataFrame:
    """候補日の前の営業日までの 5・20 営業日の売買内訳の割合。売買内訳が窓の終わりまで無ければ欠測。"""
    out = pd.DataFrame(np.nan, index=samples.index, columns=[f for f, _ in BD_FEATURES])
    if bd is None or not len(bd):
        return out
    bd = bd.copy()
    bd["Code"] = bd["Code"].astype(str)
    bd["Date"] = _ns(bd["Date"])
    last = bd["Date"].max()
    for c in BUY_COLS + SELL_COLS:
        bd[c] = pd.to_numeric(bd[c], errors="coerce").fillna(0.0)
    groups = {c: g.sort_values("Date") for c, g in bd.groupby("Code", sort=False)}
    tdays = pd.DatetimeIndex(sorted(tdays))
    for idx, code, d in zip(samples.index, samples["Code"].astype(str), pd.to_datetime(samples["Date"])):
        g = groups.get(code)
        if g is None:
            continue
        pos = int(tdays.searchsorted(d))           # 候補日の位置。窓は pos-N 〜 pos-1（候補日を含めない）
        for n in (5, 20):
            if pos - n < 0 or tdays[pos - 1] > last:
                continue
            w = g[(g["Date"] >= tdays[pos - n]) & (g["Date"] <= tdays[pos - 1])]
            buy = float(w[list(BUY_COLS)].to_numpy().sum())
            sell = float(w[list(SELL_COLS)].to_numpy().sum())
            if buy <= 0 or sell <= 0:
                continue
            nb, cs = float(w["MrgnBuyNewVa"].sum()), float(w["MrgnSellCloseVa"].sum())
            out.loc[idx, f"bd_newbuy_{n}"] = nb / buy
            out.loc[idx, f"bd_closesell_{n}"] = cs / sell
            if n == 5:
                out.loc[idx, "bd_short_5"] = float((w["MrgnSellNewVa"] + w["ShrtNoMrgnVa"]).sum()) / sell
                out.loc[idx, "bd_netmargin_5"] = (nb - cs) / buy
                out.loc[idx, "bd_cover_5"] = float(w["MrgnBuyCloseVa"].sum()) / buy
    return out


def trading_days(cal: pd.DataFrame) -> pd.DatetimeIndex:
    key = [k for k in ("HolDiv", "HolidayDivision", "HolidayDiv") if k in cal.columns][0]
    d = pd.to_datetime(cal["Date"])
    return pd.DatetimeIndex(sorted(d[cal[key].astype(str).isin(["1", "2"])]))


def load_parts(prefix: str, years=None) -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(DATA_DIR, f"{prefix}_*.parquet")))
    if years:
        paths = [p for p in paths if any(p.endswith(f"_{y}.parquet") for y in years)]
    if not paths:
        raise SystemExit(f"{prefix}_*.parquet が {DATA_DIR} に無い")
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def extract() -> int:
    if not os.path.exists(BASE_DATASET):
        raise SystemExit(f"学習データが無い: {BASE_DATASET}（Run Experiment の Build dataset の後で回す）")
    ds = pd.read_parquet(BASE_DATASET)
    ds["Date"] = _ns(ds["Date"])
    ds["Code"] = ds["Code"].astype(str)
    for c in ("label", CONTROL, "market_cap"):
        if c not in ds.columns:
            raise SystemExit(f"学習データに {c} が無い")
    md = load_parts("margindaily")
    md["PubDate"] = _ns(md["PubDate"])
    md_from = md[_ns(md["Date"]) >= DAILY_FROM]
    first_pub = md_from["PubDate"].min()
    s = ds[(ds["Date"] >= first_pub) & ds["label"].notna()].copy()
    s = s.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)
    log(f"対象: 候補 {len(s):,}件（正例 {int(s['label'].sum()):,}）/ 候補日 {s['Date'].min().date()}〜{s['Date'].max().date()} / "
        f"{s['Date'].nunique()}日 / 銘柄 {s['Code'].nunique():,}（日々の信用残の最初の公表日 {first_pub.date()}）")
    bars = load_parts("bars", years=(2025, 2026))
    bars_f = with_factor(bars)
    m = margin_table(md, bars_f)
    mf = attach_margin(s, m, bars_f)
    used = mf["has_margin"]
    late = int((mf.loc[used, "pub_date"] > s.loc[used, "Date"]).sum())
    same = int((mf.loc[used, "bal_date"] >= s.loc[used, "Date"]).sum())
    if late or same:
        raise SystemExit(f"公表日より前の値を使った行がある（公表日が候補日より後 {late}・基準日が候補日以後 {same}）")
    log(f"日々の信用残: 付いた {int(used.sum()):,} / {len(s):,}（公表日が候補日より後の行 0・基準日が候補日以後の行 0）")
    cal = pd.read_parquet(os.path.join(DATA_DIR, "calendar.parquet"))
    tdays = trading_days(cal)
    bd, bst = BA.read(ARCHIVE, cal, value_cols=BA.ALL_VALUE_COLS, since=BD_SINCE)
    log(f"売買内訳: {bst['first']}〜{bst['last']} / {bst['days']}日 / {bst['codes']:,}銘柄 / {bst['rows']:,}行 / 重なり "
        f"{bst['duplicates']:,} / 営業日以外 {bst.get('non_trading_rows', 0):,}")
    bf = breakdown_features(s, bd, tdays)
    out = pd.concat([s[["Code", "Date", "label", CONTROL]], mf, bf], axis=1)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, OUT_NAME)
    out.to_parquet(path, index=False)
    pos = out["label"] == 1
    print("  値あり（正例 / 負例）: " + " / ".join(
        f"{f} {int(out.loc[pos, f].notna().sum())}/{int(out.loc[~pos, f].notna().sum())}" for f, _ in FEATURES))
    log(f"書いた: {path}（{len(out):,}行・{out.shape[1]}列。非公開の下書きに上げる。値はログに出さない）")
    return 0


# --------------------------------------------------------------------------- #
# 検定（--analyze。手元だけ）
# --------------------------------------------------------------------------- #

def bh(pvals) -> np.ndarray:
    """ベンジャミニ・ホッホベルクの q 値（単調にそろえる）。NaN はそのまま。"""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if not m:
        return q
    order = np.argsort(p[ok])
    ranked = p[ok][order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qq = np.empty(m)
    qq[order] = np.minimum(ranked, 1.0)
    q[ok] = qq
    return q


def auc_test(pos, neg):
    """(AUC, 両側 p)。AUC = 正例の値が負例より大きい確率（同じ値は半分）。"""
    from scipy.stats import mannwhitneyu
    r = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(r.statistic) / (len(pos) * len(neg)), float(r.pvalue)


def within_date_ranks(df: pd.DataFrame, col: str) -> pd.Series:
    """同じ候補日の中での順位（0〜1）。その日に値のある行が2件未満の日は欠測。"""
    x = df[col]
    ok = x.notna()
    n = ok.groupby(df["Date"]).transform("sum")
    r = x.groupby(df["Date"]).rank(method="average")
    return ((r - 0.5) / n).where(ok & (n >= 2))


def zrank(x: pd.Series) -> np.ndarray:
    r = x.rank(method="average").to_numpy(dtype=float)
    return (r - r.mean()) / (r.std() or 1.0)


def logit_wald(y: np.ndarray, X: np.ndarray):
    """ロジスティック回帰（IRLS）の係数・標準誤差・両側 p（切片を除く）。"""
    from scipy.stats import norm
    Xc = np.column_stack([np.ones(len(y)), X])
    beta = np.zeros(Xc.shape[1])
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-(Xc @ beta)))
        w = np.clip(p * (1 - p), 1e-10, None)
        z = Xc @ beta + (y - p) / w
        new = np.linalg.solve((Xc.T * w) @ Xc, (Xc.T * w) @ z)
        done = np.max(np.abs(new - beta)) < 1e-10
        beta = new
        if done:
            break
    p = 1.0 / (1.0 + np.exp(-(Xc @ beta)))
    cov = np.linalg.inv((Xc.T * (p * (1 - p))) @ Xc)
    se = np.sqrt(np.diag(cov))
    pv = 2 * norm.sf(np.abs(beta / se))
    return beta[1:], se[1:], pv[1:]


def analyze(path: str, out_json: str = "") -> dict:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        raise SystemExit("--analyze は手元だけで回す（Actions のログは公開。値の分布を出さない）")
    from scipy.stats import fisher_exact
    df = pd.read_parquet(path)
    df["Date"] = pd.to_datetime(df["Date"])
    y = (df["label"] == 1).to_numpy()
    mid = df["Date"].sort_values().iloc[len(df) // 2]
    rows = []
    for f, ja in FEATURES:
        x = df[f]
        ok = x.notna().to_numpy()
        pos, neg = x[ok & y].to_numpy(float), x[ok & ~y].to_numpy(float)
        row = {"feature": f, "ja": ja, "n_pos": int(len(pos)), "n_neg": int(len(neg)),
               "miss_pos": float(1 - ok[y].mean()) if y.any() else None,
               "miss_neg": float(1 - ok[~y].mean()) if (~y).any() else None}
        if len(pos) >= MIN_GROUP and len(neg) >= MIN_GROUP:
            row["auc"], row["p"] = auc_test(pos, neg)
            row["q_pos"] = np.quantile(pos, [0.25, 0.5, 0.75]).tolist()
            row["q_neg"] = np.quantile(neg, [0.25, 0.5, 0.75]).tolist()
            halves = []
            for part in (df["Date"] < mid, df["Date"] >= mid):
                pm = part.to_numpy()
                a, b = x[ok & y & pm].to_numpy(float), x[ok & ~y & pm].to_numpy(float)
                halves.append(auc_test(a, b)[0] if len(a) >= 5 and len(b) >= 5 else None)
            row["auc_halves"] = halves
        else:
            row["auc"], row["p"] = None, None
        rows.append(row)
    hm = df["has_margin"].astype(bool).to_numpy()
    table = [[int((hm & y).sum()), int((hm & ~y).sum())], [int((~hm & y).sum()), int((~hm & ~y).sum())]]
    _, p_bin = fisher_exact(table)
    rows.append({"feature": BINARY[0], "ja": BINARY[1], "table": table, "p": float(p_bin),
                 "rate_with": table[0][0] / max(1, sum(table[0])), "rate_without": table[1][0] / max(1, sum(table[1]))})
    qs = bh([r["p"] if r.get("p") is not None else np.nan for r in rows])
    for r, q in zip(rows, qs):
        r["q"] = None if not np.isfinite(q) else float(q)
        r["significant"] = bool(r["q"] is not None and r["q"] < FDR)
    for r in rows:
        if not r["significant"] or r["feature"] == BINARY[0]:
            continue
        f = r["feature"]
        sign = 1 if r["auc"] > 0.5 else -1
        wr = within_date_ranks(df, f)
        ok = wr.notna().to_numpy()
        a1, p1 = auc_test(wr[ok & y].to_numpy(float), wr[ok & ~y].to_numpy(float))
        r["r1"] = {"auc": a1, "p": p1, "n": int(ok.sum()), "pass": bool(p1 < ALPHA and (a1 - 0.5) * sign > 0)}
        both = df[f].notna() & df[CONTROL].notna()
        sub = df[both]
        X = np.column_stack([zrank(sub[f]), zrank(sub[CONTROL])])
        coef, se, pv = logit_wald((sub["label"] == 1).to_numpy(float), X)
        r["r2"] = {"coef": float(coef[0]), "se": float(se[0]), "p": float(pv[0]), "n": int(len(sub)),
                   "coef_control": float(coef[1]), "p_control": float(pv[1]),
                   "pass": bool(pv[0] < ALPHA and coef[0] * sign > 0)}
        r["robust"] = bool(r["r1"]["pass"] and r["r2"]["pass"])
    res = {"n": int(len(df)), "n_pos": int(y.sum()), "date_min": str(df["Date"].min().date()),
           "date_max": str(df["Date"].max().date()), "dates": int(df["Date"].nunique()), "codes": int(df["Code"].nunique()),
           "rows": rows}
    if out_json:
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    return res


def show(res: dict) -> None:
    print(f"候補 {res['n']}件（正例 {res['n_pos']}）/ {res['date_min']}〜{res['date_max']}・{res['dates']}日・{res['codes']}銘柄")
    for r in res["rows"]:
        if r["feature"] == BINARY[0]:
            print(f"  {r['ja']}: 正例率 あり {r['rate_with']:.1%} / なし {r['rate_without']:.1%} / p {r['p']:.3g} / q {r['q']:.3g}")
            continue
        if r.get("auc") is None:
            print(f"  {r['ja']}: 件数が足りない（正例 {r['n_pos']}・負例 {r['n_neg']}）")
            continue
        tail = ""
        if r["significant"]:
            tail = (f" / R1 AUC {r['r1']['auc']:.3f} p {r['r1']['p']:.3g} / R2 係数 {r['r2']['coef']:+.3f} p {r['r2']['p']:.3g}"
                    f" → {'頑健な差' if r['robust'] else '頑健でない'}")
        print(f"  {r['ja']}: AUC {r['auc']:.3f} / p {r['p']:.3g} / q {r['q']:.3g} / 正例 {r['n_pos']}・負例 {r['n_neg']}{tail}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験155: 日次の信用データで +10% の正例と負例に差があるか")
    ap.add_argument("--extract", action="store_true", help="Actions で候補ごとの項目を作る（ログは件数だけ）")
    ap.add_argument("--analyze", default="", help="手元で検定する（e155_samples*.parquet のパス）")
    ap.add_argument("--out", default="", help="--analyze の結果の JSON（手元の置き場）")
    args = ap.parse_args(argv)
    if args.analyze:
        show(analyze(args.analyze, args.out))
        return 0
    # Run Experiment は args を渡さないときも回すので、既定は --extract
    return extract()


if __name__ == "__main__":
    sys.exit(main())
