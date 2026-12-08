#!/usr/bin/env python3
"""
銘柄の地図: テクニカルと直近のファンダメンタルズで銘柄を並べ、似た銘柄を近くに置いて色を付ける。

2026-12-08、運用者の依頼:
  「テクニカルも直近のファンダメンタルズも使って銘柄を2次元もしくは3次元でクラスタリングしてほしい。
    そして新高値銘柄やリターンの大小で色付けて可視化してほしい」
運用者の選択（同日）:
  - リターン: 最新の地図は「過去 20/60/120 営業日のリターン」、過去の時点の地図は「その後のリターン」で色を付ける（両方を切り替える）
  - 特徴量: 厳選した約30列（テクニカル15・ファンダメンタルズ15）。地図は「テクニカルだけ・ファンダだけ・両方」を切り替える
  - 母集団: 予測モデルと同じ除外（20日平均の売買代金 0.1億円以上、ETF・REIT と普通株以外を除く、78週高値が定義できる銘柄）
  - 置き場: 図（銘柄ごとの値）は公開の場所に置かない。research/_data の下に書き出し、非公開のアーティファクトにする。
            リポジトリに入れるのは、このスクリプトとテスト、集計だけを書いた文書（docs/CLUSTER_MAP.md）

作り方
  1. 日足から株価の表を作り、時点（最新の営業日から 20 営業日おきに、さかのぼれるだけ）の行に、本番と同じ部品（build_dataset の関数）で
     決算・バリュエーション・テクニカル指標を付ける（build() は高値更新日だけを残すので、全銘柄ぶんはここで組み立てる。
     値が本番と同じかは compare_with_live で確かめる）。
  2. 列ごとに、同じ日の銘柄の中での順位（0〜1）に直す。欠測は真ん中（0.5）。テクニカルとファンダの2つのかたまりは、
     列の数が違っても全体の重みが同じになるようにそろえる。
  3. 主成分分析（PCA）と t-SNE で 2 次元・3 次元に落とす。k-means で K 個のクラスタに分ける。PCA と k-means は
     全時点をまとめて当てはめるので、どの時点でも軸とクラスタの意味は同じ。t-SNE は時点ごと。
  4. クラスタごとに、新高値（78週）の割合・過去のリターン・その後のリターンを集計する。その後のリターンは
     20 営業日おきの過去の全時点で数え、たまたまその時点だけの話かどうかを見る（中央値・平均・上位1割に入った割合）。

リターンの決め方（どれも既存の列・関数）
  過去のリターン  ret_20d・tx_roc_60・tx_roc_120（その日の終値までの 20・60・120 営業日の騰落率）
  その後のリターン lab.realized_returns の ret_o1_h（翌営業日の寄りで買い、h 営業日後の 5 日平均の終値で測る）

使い方
  python research/cluster_map.py                 # research/_data から作り、research/_data/cluster_map/ に書き出す
  python research/cluster_map.py --reuse         # 組み立てた時点の表（snapshot.parquet）があれば使い回す
  python research/cluster_map.py --reuse --seed-check 6,8,10   # K を決めるときの確かめ（乱数を変えても同じ分け方か）だけを測る
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import build_dataset as B  # noqa: E402
import features as F  # noqa: E402
import technicals as TX  # noqa: E402

DATA_DIR = os.path.join(HERE, "_data")
OUT_DIR = os.path.join(DATA_DIR, "cluster_map")
TEMPLATE = os.path.join(HERE, "viewer", "cluster_map.html")

# --------------------------------------------------------------------------- 設定

#: 地図に使う列。(列名, かたまり, 分類, 画面の名前, 単位, 小数の桁, 短い名前)。どれも本番の特徴量（features.all_columns）にある列
FEATURES: Tuple[Tuple[str, str, str, str, str, int, str], ...] = (
    ("r_high", "tech", "高値との距離", "78週高値に対する終値の位置", "%", 1, "78週高値比"),
    ("tx_ma_gap_200", "tech", "トレンド", "200日移動平均からの乖離", "%", 1, "200日線乖離"),
    ("tx_adx_14", "tech", "トレンド", "ADX（14日。トレンドの強さ）", "", 1, "ADX"),
    ("ret_5d", "tech", "モメンタム", "5日騰落率", "%", 1, "5日騰落"),
    ("ret_20d", "tech", "モメンタム", "20日騰落率", "%", 1, "20日騰落"),
    ("tx_roc_60", "tech", "モメンタム", "60日騰落率", "%", 1, "60日騰落"),
    ("tx_roc_250", "tech", "モメンタム", "250日騰落率", "%", 1, "250日騰落"),
    ("tx_rsi_14", "tech", "モメンタム", "RSI（14日）", "", 1, "RSI"),
    ("vol_20d", "tech", "値動きの大きさ", "20日ボラティリティ（日次）", "%", 2, "ボラティリティ"),
    ("tx_bb_width_rank_120", "tech", "値動きの大きさ", "ボリンジャーバンド幅の120日の中の順位", "%", 0, "バンド幅の順位"),
    ("tx_atr_ratio_14_50", "tech", "値動きの大きさ", "ATR 14日 ÷ 50日", "倍", 2, "ATR 14日÷50日"),
    ("tx_tv_ratio_20_120", "tech", "出来高", "売買代金 20日平均 ÷ 120日平均", "倍", 2, "売買代金 20日÷120日"),
    ("tx_vol_ratio_60_250", "tech", "出来高", "出来高 60日平均 ÷ 250日平均", "倍", 2, "出来高 60日÷250日"),
    ("tx_up_vol_share_20", "tech", "出来高", "上昇日の出来高の割合（20日）", "%", 0, "上昇日の出来高割合"),
    ("tx_cmf_20", "tech", "出来高", "チャイキン・マネーフロー（20日）", "", 2, "マネーフロー"),
    ("sales_growth_sym_q0", "fund", "成長", "売上成長率（直近四半期・前年同期比）", "%", 1, "売上成長"),
    ("eps_growth_sym_q0", "fund", "成長", "EPS成長率（直近四半期・前年同期比）", "%", 1, "EPS成長"),
    ("sales_growth_sym_chg1", "fund", "成長", "売上成長率の変化（前の期 → 直近）", "pt", 1, "売上成長の変化"),
    ("eps_growth_sym_chg1", "fund", "成長", "EPS成長率の変化（前の期 → 直近）", "pt", 1, "EPS成長の変化"),
    ("eps_growth_sym_pos_ratio", "fund", "成長", "EPS が増益だった期の割合（直近4期）", "", 2, "増益だった期の割合"),
    ("ROE_q0", "fund", "収益性・財務", "ROE", "%", 1, "ROE"),
    ("op_margin_q0", "fund", "収益性・財務", "営業利益率（直近四半期）", "%", 1, "営業利益率"),
    ("equity_ratio_q0", "fund", "収益性・財務", "自己資本比率", "%", 1, "自己資本比率"),
    ("earnings_yield", "fund", "割安度", "益利回り（実績。PER の逆数）", "%", 1, "益利回り（実績）"),
    ("jq_fwd_earnings_yield", "fund", "割安度", "益利回り（会社予想）", "%", 1, "益利回り（予想）"),
    ("book_yield", "fund", "割安度", "純資産 ÷ 株価（PBR の逆数）", "倍", 2, "純資産÷株価"),
    ("div_yield", "fund", "割安度", "配当利回り", "%", 2, "配当利回り"),
    ("guidance_op_growth", "fund", "会社予想・進捗", "会社予想の営業利益の前年比", "%", 1, "会社予想の増益率"),
    ("guidance_revision", "fund", "会社予想・進捗", "会社予想の営業利益の修正率", "%", 1, "会社予想の修正"),
    ("progress_pct", "fund", "会社予想・進捗", "決算進捗率の順位（例年のペース比）", "", 0, "進捗の順位"),
)
COLS: List[str] = [f[0] for f in FEATURES]
TECH_COLS: List[str] = [f[0] for f in FEATURES if f[1] == "tech"]
FUND_COLS: List[str] = [f[0] for f in FEATURES if f[1] == "fund"]
#: 地図の種類 -> 使うかたまり
MODES: Dict[str, Tuple[str, ...]] = {"both": ("tech", "fund"), "tech": ("tech",), "fund": ("fund",)}
MODE_JA = {"both": "テクニカル＋ファンダ", "tech": "テクニカルだけ", "fund": "ファンダだけ"}
BLOCK_COLS: Dict[str, List[str]] = {"tech": TECH_COLS, "fund": FUND_COLS}

#: 時点の間隔（営業日）と数。最新の営業日から 20 営業日おきに、さかのぼれるだけ（110 時点 = およそ9年。日足は 2016年10月からで、
#: 78週高値が定義できるのは 2018年4月からなので、2026-12-08 の時点で実際に行があるのは 106 時点）。
#: 時点を多く取るのは、(1) 「その後のリターン」の差が続いているかを、期間の重ならない 105 回で数えるため（2年ぶんの25時点では 24 回）、
#: (2) クラスタの分け方が少し安定するため（乱数を 0・1・2 と変えたときの一致度の最小は、テクニカル＋ファンダの K=8 で
#:     25時点 0.90 -> 106時点 0.92、ファンダだけで 0.92 -> 0.96。docs/CLUSTER_MAP.md §3）
SNAP_STEP = 20
SNAP_COUNT = 110
#: 地図にする時点（最新の営業日から何営業日前か）。そのほかの時点は、クラスタの当てはめと「その後のリターン」の集計だけに使う
VIEW_OFFSETS: Tuple[int, ...] = (0, 20, 60, 120)
#: 過去のリターンに使う列（営業日数 -> 列名）
TRAIL_COLS: Dict[int, str] = {20: "ret_20d", 60: "tx_roc_60", 120: "tx_roc_120"}
#: その後のリターンの営業日数（lab.realized_returns の ret_o1_h。単位は割合）
FWD_HORIZONS: Tuple[int, ...] = (20, 60, 120)
#: 新高値からの営業日数の区切り（当日・直近5営業日・直近20営業日）
NH_WINDOWS: Tuple[int, ...] = (1, 5, 20)
#: 「大きく上がった・下がった銘柄」の線引き。その日の全体の中で、その後のリターンが上位・下位のこの割合に入った銘柄
TAIL_SHARE = 0.10

#: クラスタの数と当てはめ方（research/exp/probe_cluster5.py と同じ: 順位にして k-means、初期値 20 通り、乱数 0）。
#: K=8 は、乱数を 0・1・2 と変えて当てはめ直したときの分け方の一致度（調整ランド指数）が、3種類の地図とも 0.92 以上
#: （K=6 は 0.95 以上、K=10 は 0.94 以上で、どれでも大きくは変わらない。docs/CLUSTER_MAP.md）
K = 8
K_CANDIDATES: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 12)
N_INIT = 20
SEED = 0
#: かたまりの中で値のある列がこの割合に満たない銘柄は地図に載せない（真ん中の値ばかりの点を作らないため）
MIN_FILLED = 0.5
TSNE_PERPLEXITY = 30.0
TSNE_ITER = 1000

#: 地図には使わないが、色や説明に使う列
EXTRA_COLS = ["tx_roc_120", "market_cap", "tv_ma20", "per", "pbr"]


def _log(msg: str) -> None:
    print(msg, flush=True)


class Timer:
    """段ごとの所要時間を出す（どこが重いかを毎回見えるようにする）。"""

    def __init__(self, log: Callable[[str], None] = _log):
        self.t = time.time()
        self.log = log

    def lap(self, name: str) -> None:
        now = time.time()
        self.log(f"[time] {name}: {now - self.t:.1f}s")
        self.t = now


# --------------------------------------------------------------------------- 時点と株価の表

def snapshot_days(days: Sequence, step: int = SNAP_STEP, count: int = SNAP_COUNT) -> List[pd.Timestamp]:
    """
    営業日の並び days（昇順）の最後の日から step 営業日おきに count 個（新しい順）。足りなければある分だけ。
    """
    d = pd.DatetimeIndex(pd.to_datetime(list(days))).sort_values().unique()
    out = []
    for i in range(count):
        pos = len(d) - 1 - i * step
        if pos < 0:
            break
        out.append(pd.Timestamp(d[pos]))
    return out


def days_since_new_high(panel: pd.DataFrame) -> np.ndarray:
    """
    行ごとに、その銘柄が最後に新高値（is_new_high）を付けてからの行数（その日が新高値なら 0。まだ一度も無ければ欠測）。
    panel は銘柄・日付の順（price_panel の並び）。
    """
    codes = panel["Code"].to_numpy()
    nh = (panel["is_new_high"] == True).to_numpy(dtype=bool)   # noqa: E712  欠測は「新高値でない」に数える
    n = len(panel)
    pos = np.arange(n, dtype=float)
    last = np.where(nh, pos, np.nan)
    # 銘柄の先頭で途切れさせる: 先頭の行が新高値でなければ「まだ無い」印（-1）を置いてから前の値で埋める
    first = np.r_[True, codes[1:] != codes[:-1]] if n else np.zeros(0, dtype=bool)
    last[first & ~nh] = -1.0
    last = pd.Series(last).ffill().to_numpy()
    out = pos - last
    out[last < 0] = np.nan
    return out


def build_panel(data_dir: str, log: Callable[[str], None] = _log) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    日足（bars）と、本番と同じ作りの株価の表（price_panel -> mark_new_highs -> add_breakout_context）。
    表には「最後の新高値からの営業日数」nh_days を足す。
    """
    tm = Timer(log)
    bars = B.load_parts("bars", data_dir)
    segments = B.load_market_segments(data_dir)
    gm = B.general_market_start(bars, segments)
    start = gm.loc[gm["tpm"]].set_index("Code")["start"] if B.GENERAL_MARKET_START else None
    tm.lap("日足の読み込み")
    panel = B.price_panel(bars, start=start)
    panel = B.mark_new_highs(panel)
    panel = B.add_breakout_context(panel)
    panel["nh_days"] = days_since_new_high(panel)
    tm.lap("株価の表（78週高値・新高値・騰落率）")
    return bars, panel


def technicals_at(panel: pd.DataFrame, keys: pd.DataFrame, cols: Optional[Sequence[str]] = None,
                  codes_per_chunk: int = B.TECH_CODES_PER_CHUNK) -> pd.DataFrame:
    """
    keys（Code・Date）の行ごとのテクニカル指標（keys の並びのまま。日足に無い行は欠測）。値は TX.compute_at と同じ
    （同じ TX.compute を銘柄のかたまりごとに呼ぶ。銘柄をまたぐ計算は無い）。違いは行の探し方だけ: compute_at は
    かたまりごとに全行の銘柄コードを突き合わせる（全銘柄ぶんだと十数分）が、ここでは銘柄ごとの行の範囲で切り出す。
    panel は銘柄・日付の順。
    """
    cols = list(cols) if cols is not None else list(TX.COLUMNS)
    need = [c for c in B.TECH_PANEL_COLS if c in panel.columns]
    k = pd.DataFrame({"Code": keys["Code"].astype(str).to_numpy(),
                      "Date": pd.to_datetime(keys["Date"]).to_numpy().astype("datetime64[ns]")})
    codes = panel["Code"].astype(str).to_numpy()
    n = len(codes)
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]]) if n else np.zeros(0, dtype=int)
    ends = np.r_[starts[1:], n] if n else np.zeros(0, dtype=int)
    uniq = codes[starts] if n else np.zeros(0, dtype=object)
    if len(set(uniq)) != len(uniq):
        raise ValueError("日足が銘柄の順に並んでいない（同じ銘柄の行が続いていない）")
    want = set(k["Code"])
    pick = [i for i, c in enumerate(uniq) if c in want]
    dates_all = pd.to_datetime(panel["Date"]).to_numpy().astype("datetime64[ns]")
    want_dates = np.unique(k["Date"].to_numpy())
    parts = []
    for s in range(0, len(pick), codes_per_chunk):
        rows = np.concatenate([np.arange(starts[i], ends[i]) for i in pick[s:s + codes_per_chunk]])
        sub = panel.iloc[rows][need].reset_index(drop=True)
        tx = TX.compute(sub)
        keep = np.isin(dates_all[rows], want_dates)
        part = tx.loc[keep, cols].reset_index(drop=True)
        part.insert(0, "Code", codes[rows][keep])
        part.insert(1, "Date", dates_all[rows][keep])
        parts.append(part)
    if parts:
        got = pd.concat(parts, ignore_index=True)
    else:
        got = pd.DataFrame({"Code": pd.Series(dtype=str), "Date": pd.Series(dtype="datetime64[ns]"),
                            **{c: pd.Series(dtype=float) for c in cols}})
    if got.duplicated(["Code", "Date"]).any():
        raise ValueError("日足の Code・Date が重なっている")
    m = k.merge(got, on=["Code", "Date"], how="left")
    if len(m) != len(k):
        raise ValueError("指標の突き合わせで行が増えた")
    return m[cols].astype(float).reset_index(drop=True)


# --------------------------------------------------------------------------- 時点の行に特徴量を付ける

def assemble(data_dir: str = DATA_DIR, step: int = SNAP_STEP, count: int = SNAP_COUNT,
             log: Callable[[str], None] = _log) -> pd.DataFrame:
    """
    時点（snapshot_days）ごとの全銘柄の行に、地図に要る列を付けた表。

    本番（build_dataset.build）と同じ部品を同じ順で呼ぶ。build() との違いは母集団だけ: build() は高値更新日の行だけを残すが、
    ここでは時点の日の全銘柄を残す。除外の条件は同じ（78週高値が未定義・売買代金の下限・ETF や REIT・普通株以外）。
    """
    import extra_features
    import lab

    bars, panel = build_panel(data_dir, log)
    tm = Timer(log)
    days = np.sort(panel["Date"].unique())
    snaps = snapshot_days(days, step, count)
    log(f"[snap] 時点 {len(snaps)}個: {snaps[-1].date()} 〜 {snaps[0].date()}（{step}営業日おき）")

    want = np.array([np.datetime64(d, "ns") for d in snaps])
    samples = panel[np.isin(panel["Date"].to_numpy().astype("datetime64[ns]"), want)].copy()
    n0 = samples.groupby("Date").size()
    samples = samples[samples["high52w"].notna()]
    n1 = samples.groupby("Date").size()
    if B.MIN_TRADING_VALUE is not None:
        samples = samples[samples["tv_ma20"] >= B.MIN_TRADING_VALUE]
    n2 = samples.groupby("Date").size()
    tm.lap("時点の行を取り出す")

    fins = B.load_parts("fins", data_dir)
    adj = panel[["Code", "Date", "close_raw", "close"]]
    q = B.quarterize_panel(fins, data_dir, adj=adj)
    samples = B.attach_fins(samples, q)
    if B.PIT_FINS:
        samples, info = B.repair_reissued(samples, q, fins, data_dir, adj=adj)
        log(f"[merge] 決算の出し直し（その日の版で付け直す）: 当たる行 {info['rows']:,}件")
    stale = (samples["Date"] - samples["DiscDate"]).dt.days > 365
    fin_cols = [c for c in q.columns if c not in ("Code", "DiscDate", "CurFYSt")]
    samples.loc[stale, fin_cols] = np.nan
    log(f"[merge] 決算が1年以上古い行: {int(stale.sum()):,}件を欠測扱い")
    tm.lap("決算")

    samples["market_cap"] = samples["close_raw"] * samples["shares_out"] / 1e8
    px = samples["close_raw"]
    samples["earnings_yield"] = np.where(px > 0, samples["eps_ttm"] / px * 100.0, np.nan)
    samples["book_yield"] = np.where(px > 0, samples["BPS"] / px, np.nan)
    samples["div_yield"] = np.where(px > 0, samples["dps"] / px * 100.0, np.nan)
    av = B.api_valuation(samples, "Date", data_dir=data_dir)
    per = np.where(samples["eps_ttm"] > 0, px / samples["eps_ttm"], np.nan)
    pbr = np.where(samples["BPS"] > 0, px / samples["BPS"], np.nan)
    for name, own, cap in (("per", per, B.PER_MAX), ("pbr", pbr, B.PBR_MAX)):
        a = (av[f"api_{name}"].to_numpy() if B.USE_API_VALUATION.get(name, True)
             else np.full(len(samples), np.nan))
        merged = np.where(np.isfinite(a) & (a > 0), a, own)
        samples[name] = np.where(np.isfinite(merged) & (merged <= cap), merged, np.nan)
    ext = extra_features.valuation(samples, data_dir)
    samples = pd.concat([samples, ext.drop(columns=[c for c in ext.columns if c in samples.columns])], axis=1)
    tm.lap("バリュエーション")

    mh_paths = sorted(glob.glob(os.path.join(data_dir, "master_hist_*.parquet")))
    if not mh_paths:
        raise SystemExit("master_hist が無い（業種・市場区分が分からず、ETF・REIT を除けない）")
    mh = pd.concat([pd.read_parquet(x) for x in mh_paths], ignore_index=True)
    mh["Date"] = pd.to_datetime(mh["Date"])
    found = [c for c in ("S33", "S17", "Mkt", "ScaleCat", "CoName", "S17Nm", "S33Nm", "MktNm") if c in mh.columns]
    mh = (mh[["Date", "Code"] + found].dropna(subset=["Date", "Code"])
          .sort_values("Date").drop_duplicates(["Date", "Code"], keep="last"))
    samples = pd.merge_asof(samples.sort_values("Date"), mh, on="Date", by="Code", direction="backward")
    for c in ("S33", "S17", "Mkt", "ScaleCat"):
        samples[f"{c.lower()}_code"] = B.encode_category(samples[c], c) if c in samples.columns else np.nan
    samples = B.drop_excluded_markets(samples)
    samples = B.drop_non_common_shares(samples)
    n3 = samples.groupby("Date").size()
    tm.lap("業種・市場区分と除外")

    tx_cols = [c for c in COLS + EXTRA_COLS if c.startswith("tx_")]
    tx = technicals_at(panel, samples[["Code", "Date"]], tx_cols)
    tx.index = samples.index
    samples = pd.concat([samples, tx], axis=1)
    tm.lap("テクニカル指標")

    rr = lab.realized_returns(bars[["Date", "Code", "AdjO", "AdjC"]])
    rr["Code"] = rr["Code"].astype(samples["Code"].dtype)
    fwd = [f"ret_o1_{h}" for h in FWD_HORIZONS]
    samples = samples.merge(rr[["Code", "Date"] + fwd], on=["Code", "Date"], how="left")
    tm.lap("その後のリターン")

    funnel = pd.DataFrame({"listed": n0, "high_window": n1, "liquidity": n2, "common": n3}).fillna(0).astype(int)
    last = snaps[0]
    log(f"[universe] {last.date()}: 上場 {funnel.loc[last, 'listed']:,} -> 78週高値が定義できる {funnel.loc[last, 'high_window']:,}"
        f" -> 売買代金 {B.MIN_TRADING_VALUE}億円以上 {funnel.loc[last, 'liquidity']:,}"
        f" -> ETF・REIT・普通株以外を除く {funnel.loc[last, 'common']:,}")
    keep = (["Code", "Date", "CoName", "S17Nm", "S33Nm", "MktNm", "is_new_high", "nh_days"]
            + COLS + [c for c in EXTRA_COLS if c not in COLS] + fwd)
    keep = [c for c in keep if c in samples.columns]
    out = samples[keep].sort_values(["Date", "Code"]).reset_index(drop=True)
    out["Code"] = out["Code"].astype(str)
    out.attrs["funnel"] = {str(pd.Timestamp(d).date()): {k: int(v) for k, v in r.items()} for d, r in funnel.iterrows()}
    return out


def compare_with_live(snap: pd.DataFrame, data_dir: str = DATA_DIR,
                      log: Callable[[str], None] = _log) -> Optional[Dict[str, float]]:
    """
    本番の予測用の特徴量（live_features.parquet。高値更新日の行）と同じ（Code, Date）の行で、地図の30列が同じ値かを確かめる。
    返すのは件数と差の最大だけ（銘柄ごとの値は出さない）。表が無ければ None。

    本番が途中で作りを変えた列（features.REDEFINED。列 -> 日付）は、本番のチェック（check_train_serve.py）と同じく、その日以降の
    行だけで比べる。それより前に控えた値は前の作りなので、いまの作りの値と違って当然（比べなかった個数は skipped_redefined）。
    """
    path = os.path.join(data_dir, "live_features.parquet")
    if not os.path.exists(path):
        log("[check] live_features.parquet が無いので、本番の値との突き合わせはしない")
        return None
    live = pd.read_parquet(path)
    live["Code"] = live["Code"].astype(str)
    live["Date"] = pd.to_datetime(live["Date"])
    cols = [c for c in COLS if c in live.columns]
    m = snap[["Code", "Date"] + cols].merge(live[["Code", "Date"] + cols], on=["Code", "Date"], suffixes=("", "_live"))
    worst, n_cmp, n_nan, n_old = 0.0, 0, 0, 0
    for c in cols:
        a = pd.to_numeric(m[c], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(m[c + "_live"], errors="coerce").to_numpy(dtype=float)
        if c in F.REDEFINED:
            old = (m["Date"] < pd.Timestamp(F.REDEFINED[c])).to_numpy()
            n_old += int((np.isfinite(a) & np.isfinite(b) & old).sum())
            a, b = a[~old], b[~old]
        both = np.isfinite(a) & np.isfinite(b)
        # 本番の表に列が入る前の行は本番の側だけ欠測（控えの最初の日: テクニカル指標 11列と5日騰落率は 2026-10-26、
        # 会社予想の益利回りと進捗の順位は 2026-09-28）。数えるのは、こちらだけ欠測の値
        n_nan += int((~np.isfinite(a) & np.isfinite(b)).sum())
        n_cmp += int(both.sum())
        if both.any():
            scale = np.maximum(1.0, np.abs(b[both]))
            worst = max(worst, float(np.max(np.abs(a[both] - b[both]) / scale)))
    res = {"rows": int(len(m)), "dates": int(m["Date"].nunique()), "cols": len(cols),
           "compared": n_cmp, "missing_only_here": n_nan, "max_rel_diff": worst, "skipped_redefined": n_old}
    log(f"[check] 本番の特徴量との突き合わせ: {res['rows']}行（{res['dates']}日）× {res['cols']}列、"
        f"比べた値 {n_cmp:,}個、差の最大（相対）{worst:.2e}、こちらだけ欠測 {n_nan}個"
        + (f"（本番が作りを変える前に控えた値 {n_old}個は比べていない）" if n_old else ""))
    return res


# --------------------------------------------------------------------------- 順位と重み

def filled_share(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """行ごとに、cols のうち値のある列の割合。"""
    return df[list(cols)].notna().to_numpy().mean(axis=1) if len(cols) else np.ones(len(df))


def select_universe(snap: pd.DataFrame, min_filled: float = MIN_FILLED) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """テクニカル・ファンダのどちらかで、値のある列が min_filled に満たない行を落とす。落とした件数を返す。"""
    ok_t = filled_share(snap, TECH_COLS) >= min_filled
    ok_f = filled_share(snap, FUND_COLS) >= min_filled
    out = snap[ok_t & ok_f].reset_index(drop=True)
    out.attrs.update(snap.attrs)
    return out, {"rows": int(len(snap)), "kept": int(len(out)),
                 "few_tech": int((~ok_t).sum()), "few_fund": int((ok_t & ~ok_f).sum())}


def rank_frame(df: pd.DataFrame, cols: Sequence[str], by: str = "Date") -> pd.DataFrame:
    """
    列ごとに、同じ by（日付）の行の中での順位を 0〜1 にしたもの（(順位 − 0.5) ÷ 件数。同じ値は平均の順位）。
    欠測は 0.5（真ん中）。行の並び・index は df のまま。
    """
    cols = list(cols)
    g = df.groupby(by, sort=False)[cols]
    r = g.rank(method="average")
    n = g.transform("count")
    out = (r - 0.5) / n.where(n > 0)
    return out.fillna(0.5)


def design(ranks: pd.DataFrame, mode: str) -> np.ndarray:
    """
    地図の入力。順位から 0.5 を引き、かたまり（テクニカル・ファンダ）ごとに 1/√列数 を掛けて横に並べる。
    こうすると、かたまりの列の数が違っても、距離に占める重みはかたまりどうしで同じになる。
    """
    parts = []
    for block in MODES[mode]:
        cols = BLOCK_COLS[block]
        parts.append((ranks[cols].to_numpy(dtype=float) - 0.5) / np.sqrt(len(cols)))
    return np.hstack(parts)


def mode_columns(mode: str) -> List[str]:
    return [c for block in MODES[mode] for c in BLOCK_COLS[block]]


# --------------------------------------------------------------------------- 次元を落とす・クラスタに分ける

def fit_pca(X: np.ndarray, n_components: int = 3):
    from sklearn.decomposition import PCA
    return PCA(n_components=n_components, svd_solver="full").fit(X)


def fit_kmeans(X: np.ndarray, k: int = K, seed: int = SEED, n_init: int = N_INIT):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)


def relabel_by_axis(labels: np.ndarray, score: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    クラスタの番号を、score（行ごとの値。第1主成分など）のクラスタ平均の小さい順に 0, 1, 2… と付け直す。
    k-means の番号は乱数で決まるので、番号に意味を持たせて当てはめ直しても並びが変わりにくいようにする。
    返すのは（新しい番号, 古い番号 -> 新しい番号 の表）。
    """
    ids = np.unique(labels)
    means = np.array([score[labels == i].mean() for i in ids])
    order = ids[np.argsort(means, kind="stable")]
    table = np.full(int(ids.max()) + 1, -1, dtype=int)
    table[order] = np.arange(len(order))
    return table[labels], table


def tsne_embed(X: np.ndarray, init: np.ndarray, dim: int, seed: int = SEED,
               perplexity: float = TSNE_PERPLEXITY, max_iter: int = TSNE_ITER) -> np.ndarray:
    """
    t-SNE で dim 次元に落とす。初期値は init（主成分の座標）の先頭 dim 列なので、時点が違っても大まかな向きはそろう。
    点の数が少ないとき（テスト）は perplexity を点の数に合わせて下げる。
    """
    from sklearn.manifold import TSNE
    n = len(X)
    if n < 5:
        return np.asarray(init[:, :dim], dtype=float).copy()
    p = float(min(perplexity, max(2.0, (n - 1) / 3.0)))
    start = np.asarray(init[:, :dim], dtype=float)
    sd = float(np.std(start[:, 0]))
    start = start / sd * 1e-4 if sd > 0 else start
    ts = TSNE(n_components=dim, perplexity=p, init=start.astype(np.float32), learning_rate="auto",
              max_iter=max_iter, random_state=seed, method="barnes_hut")
    return ts.fit_transform(X)


def unit_scale(Y: np.ndarray) -> np.ndarray:
    """座標を、真ん中（中央値）を 0、いちばん遠い点の距離を 1 にそろえる（軸どうしの比は変えない）。"""
    Y = np.asarray(Y, dtype=float)
    if not len(Y):
        return Y
    c = np.median(Y, axis=0)
    Z = Y - c
    m = float(np.max(np.abs(Z))) if Z.size else 0.0
    return Z / m if m > 0 else Z


def kmeans_quality(X: np.ndarray, ks: Iterable[int] = K_CANDIDATES, seed: int = SEED,
                   sample: int = 8000) -> List[Dict[str, float]]:
    """
    クラスタの数ごとの、まとまりの良さ（シルエット係数。−1〜1、0 に近いほどクラスタどうしが重なっている）と、
    乱数を変えたときの分け方の一致度（調整ランド指数。1 で同じ分け方）。銘柄は島に分かれているのか、
    ひと続きの雲を区切っているだけなのかを数字で見る。
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    out = []
    for k in ks:
        if k >= len(X):
            continue
        a = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(X)
        b = KMeans(n_clusters=k, n_init=5, random_state=seed + 1).fit(X)
        sil = float(silhouette_score(X[idx], a.labels_[idx])) if len(set(a.labels_[idx])) > 1 else float("nan")
        out.append({"k": int(k), "silhouette": sil, "ari_seed": float(adjusted_rand_score(a.labels_, b.labels_)),
                    "inertia": float(a.inertia_)})
    return out


def seed_agreement(X: np.ndarray, k: int, seeds: Sequence[int] = (0, 1, 2), n_init: int = N_INIT) -> Dict[str, float]:
    """
    乱数だけを変えて k-means を当てはめ直したときに、分け方がどれだけ同じか（K を決めるときの確かめ）。
    本番と同じ初期値の数（n_init）で当てはめ、乱数の組ごとの調整ランド指数（1 で同じ分け方）の最小と平均、
    目的関数（クラスタ内の平方和）の最大と最小の差の割合を返す。kmeans_quality の一致度は初期値 5 通りの速い目安。
    """
    import itertools

    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    seeds = list(seeds)
    if len(seeds) < 2:
        raise ValueError("乱数は2つ以上（比べる相手が要る）")
    fits = [KMeans(n_clusters=k, n_init=n_init, random_state=s).fit(X) for s in seeds]
    aris = [float(adjusted_rand_score(a.labels_, b.labels_)) for a, b in itertools.combinations(fits, 2)]
    inertia = [float(f.inertia_) for f in fits]
    spread = (max(inertia) - min(inertia)) / min(inertia) if min(inertia) > 0 else 0.0
    return {"k": int(k), "seeds": len(seeds), "ari_min": min(aris), "ari_mean": float(np.mean(aris)),
            "inertia_spread": float(spread)}


def seed_check(snap: pd.DataFrame, ks: Sequence[int], log: Callable[[str], None] = _log) -> Dict[str, List[Dict[str, float]]]:
    """地図の種類ごとに、ks の K で seed_agreement を測って出す（地図は作らない）。"""
    df, _ = select_universe(snap)
    ranks = rank_frame(df, COLS)
    out: Dict[str, List[Dict[str, float]]] = {}
    for mode in MODES:
        X = design(ranks, mode)
        out[mode] = []
        for k in ks:
            row = seed_agreement(X, int(k), n_init=N_INIT)
            out[mode].append(row)
            log(f"[seed] {MODE_JA[mode]} K={row['k']}: 一致度 最小 {row['ari_min']:.3f}・平均 {row['ari_mean']:.3f}"
                f"（乱数 {row['seeds']} 通り・初期値 {N_INIT} 通り。目的関数の差 {row['inertia_spread'] * 100:.4f}%）")
    return out


# --------------------------------------------------------------------------- 集計

def nh_class(nh_days: np.ndarray) -> np.ndarray:
    """
    最後の新高値からの営業日数 -> 区分。0 = その日に新高値、1 = 直近5営業日（その日を除く）、2 = 直近20営業日（直近5営業日を除く）、
    3 = それより前・まだ無い。
    """
    d = np.asarray(nh_days, dtype=float)
    out = np.full(len(d), 3, dtype=int)
    out[d < NH_WINDOWS[2]] = 2
    out[d < NH_WINDOWS[1]] = 1
    out[d < NH_WINDOWS[0]] = 0
    return out


def profile_table(ranks: pd.DataFrame, labels: np.ndarray, k: int) -> np.ndarray:
    """クラスタ × 列の、順位の平均（0〜1。0.5 が全体の真ん中）。COLS の順。"""
    R = ranks[COLS].to_numpy(dtype=float)
    out = np.full((k, len(COLS)), np.nan)
    for c in range(k):
        m = labels == c
        if m.any():
            out[c] = R[m].mean(axis=0)
    return out


def describe_profile(profile: np.ndarray, cols: Sequence[str], top: int = 3, min_gap: float = 0.1) -> Dict[str, List[str]]:
    """
    クラスタの特徴。順位の平均が全体の真ん中（0.5）からいちばん離れている列を、高い側・低い側に top 個ずつ
    （離れ方が min_gap に満たない列は出さない）。cols に無い列（その地図に使っていない列）は見ない。
    """
    use = [i for i, c in enumerate(COLS) if c in set(cols)]
    gap = np.array([profile[i] - 0.5 for i in use])
    hi = [COLS[use[j]] for j in np.argsort(-gap, kind="stable")[:top] if gap[j] >= min_gap]
    lo = [COLS[use[j]] for j in np.argsort(gap, kind="stable")[:top] if gap[j] <= -min_gap]
    return {"high": hi, "low": lo}


def describe_axes(components: np.ndarray, cols: Sequence[str], top: int = 3,
                  min_load: float = 0.15) -> List[Dict[str, List[str]]]:
    """
    主成分の軸の意味。軸ごとに、係数（その列の順位が上がると軸の値がどちらへ動くか）の大きい列を、
    プラス側・マイナス側に top 個ずつ（係数の大きさが min_load に満たない列は出さない）。
    components は 軸 × 列（cols の順）。軸の向きは PCA が決める（係数がいちばん大きい列がプラスになる向き）。
    """
    out = []
    for row in np.asarray(components, dtype=float):
        order = np.argsort(-row, kind="stable")
        pos = [cols[j] for j in order[:top] if row[j] >= min_load]
        neg = [cols[j] for j in order[::-1][:top] if row[j] <= -min_load]
        out.append({"pos": pos, "neg": neg})
    return out


def _median(v: np.ndarray) -> Optional[float]:
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else None


def cluster_stats(df: pd.DataFrame, labels: np.ndarray, k: int) -> List[Dict]:
    """
    1時点の表 df（行 = 銘柄）と、行ごとのクラスタ番号 -> クラスタごとの集計。リターンは % の単位にそろえる。
      n・share            件数と、全体に占める割合
      nh{w}・nh{w}_lift   新高値の割合（当日・直近5営業日・直近20営業日）と、全体の割合に対する倍率
      trail{h}・_ex       過去のリターンの中央値と、全体の中央値との差
      fwd{h}・_ex         その後のリターンの中央値と、全体の中央値との差（ふつうの銘柄がどうだったか）
      fwd{h}_avg_ex       その後のリターンの平均 − 全体の平均（全部を同じ金額ずつ買ったときの差。大きく動いた銘柄に引っ張られる）
      fwd{h}_top・_bot    その後のリターンが、その日の全体の上位1割・下位1割に入った銘柄の割合（全体では 10%）
    中央値と平均の両方を出すのは、大きく上がる銘柄が少しだけ混じるクラスタ（中央値は低いが平均は低くない）を見分けるため。
    """
    nh = nh_class(df["nh_days"].to_numpy(dtype=float))
    n_all = len(df)
    base = {w: float((nh <= i).mean()) if n_all else float("nan") for i, w in enumerate(NH_WINDOWS)}
    trail = {h: df[c].to_numpy(dtype=float) if c in df.columns else np.full(n_all, np.nan) for h, c in TRAIL_COLS.items()}
    fwd = {h: df[f"ret_o1_{h}"].to_numpy(dtype=float) * 100.0 if f"ret_o1_{h}" in df.columns else np.full(n_all, np.nan)
           for h in FWD_HORIZONS}
    all_fwd = {h: _median(v) for h, v in fwd.items()}
    all_trail = {h: _median(v) for h, v in trail.items()}
    all_avg, top_cut, bot_cut = {}, {}, {}
    for h, v in fwd.items():
        ok = v[np.isfinite(v)]
        all_avg[h] = float(ok.mean()) if len(ok) else None
        top_cut[h] = float(np.quantile(ok, 1.0 - TAIL_SHARE)) if len(ok) else None
        bot_cut[h] = float(np.quantile(ok, TAIL_SHARE)) if len(ok) else None
    out = []
    for c in range(k):
        m = labels == c
        n = int(m.sum())
        row: Dict = {"cluster": c, "n": n, "share": n / n_all if n_all else float("nan")}
        for i, w in enumerate(NH_WINDOWS):
            s = float((nh[m] <= i).mean()) if n else float("nan")
            row[f"nh{w}"] = s
            row[f"nh{w}_lift"] = s / base[w] if n and base[w] > 0 else None
        for h, v in trail.items():
            row[f"trail{h}"] = _median(v[m])
            row[f"trail{h}_ex"] = (row[f"trail{h}"] - all_trail[h]
                                   if row[f"trail{h}"] is not None and all_trail[h] is not None else None)
        for h, v in fwd.items():
            vm = v[m]
            vm = vm[np.isfinite(vm)]
            row[f"fwd{h}"] = _median(vm)
            row[f"fwd{h}_ex"] = (row[f"fwd{h}"] - all_fwd[h]
                                 if row[f"fwd{h}"] is not None and all_fwd[h] is not None else None)
            have = len(vm) > 0 and all_avg[h] is not None
            row[f"fwd{h}_avg_ex"] = float(vm.mean()) - all_avg[h] if have else None
            row[f"fwd{h}_top"] = float((vm >= top_cut[h]).mean()) if have else None
            row[f"fwd{h}_bot"] = float((vm <= bot_cut[h]).mean()) if have else None
        out.append(row)
    return out


def universe_stats(df: pd.DataFrame) -> Dict:
    """1時点の全体の集計（クラスタの表の「全体」の行）。"""
    one = cluster_stats(df, np.zeros(len(df), dtype=int), 1)[0]
    one["cluster"] = None
    return one


def _t_value(v: np.ndarray) -> Optional[float]:
    """平均 ÷（標準偏差 ÷ √個数）。2個に満たない・ばらつきが無いときは None。"""
    if len(v) < 2:
        return None
    sd = float(v.std(ddof=1))
    return float(v.mean() / (sd / np.sqrt(len(v)))) if sd > 0 else None


def stability(per_date: Dict[str, List[Dict]], k: int, latest: str) -> List[Dict]:
    """
    時点ごとのクラスタの集計（cluster_stats）を束ね、その後のリターンの差が時点をまたいで続いているかを見る。
    latest（最新の時点）はその後が無いので数えない。h = 20・60・120 営業日ごとに
      fwd{h}_n      数えた時点の数
      fwd{h}_mean   時点ごとの「クラスタの中央値 − 全体の中央値」（%pt）の平均
      fwd{h}_pos    その差がプラスだった時点の割合
      fwd{h}_t      平均 ÷（標準偏差 ÷ √時点の数）。20営業日は時点どうしの期間が重ならないので目安になる。
                    60・120 営業日は期間が重なるので出さない
      fwd{h}_avg・_avg_pos・_avg_t   同じことを「クラスタの平均 − 全体の平均」で数えたもの
      fwd{h}_top・_bot               その日の全体の上位1割・下位1割に入った銘柄の割合の、時点の平均
    新高値の割合の倍率（直近20営業日）は、全時点の平均と最小・最大。
    """
    out = []
    dates = sorted(per_date)
    past = [d for d in dates if d != latest]

    def series(c: int, key: str) -> np.ndarray:
        return np.array([per_date[d][c][key] for d in past if per_date[d][c].get(key) is not None], dtype=float)

    for c in range(k):
        row: Dict = {"cluster": c}
        for h in FWD_HORIZONS:
            v = series(c, f"fwd{h}_ex")
            row[f"fwd{h}_n"] = int(len(v))
            row[f"fwd{h}_mean"] = float(v.mean()) if len(v) else None
            row[f"fwd{h}_pos"] = float((v > 0).mean()) if len(v) else None
            a = series(c, f"fwd{h}_avg_ex")
            row[f"fwd{h}_avg"] = float(a.mean()) if len(a) else None
            row[f"fwd{h}_avg_pos"] = float((a > 0).mean()) if len(a) else None
            if h == SNAP_STEP:
                row[f"fwd{h}_t"] = _t_value(v)
                row[f"fwd{h}_avg_t"] = _t_value(a)
            for tail in ("top", "bot"):
                x = series(c, f"fwd{h}_{tail}")
                row[f"fwd{h}_{tail}"] = float(x.mean()) if len(x) else None
        w = NH_WINDOWS[-1]
        lift = np.array([per_date[d][c][f"nh{w}_lift"] for d in dates
                         if per_date[d][c].get(f"nh{w}_lift") is not None], dtype=float)
        row["lift_n"] = int(len(lift))
        row["lift_mean"] = float(lift.mean()) if len(lift) else None
        row["lift_min"] = float(lift.min()) if len(lift) else None
        row["lift_max"] = float(lift.max()) if len(lift) else None
        share = np.array([per_date[d][c]["share"] for d in dates], dtype=float)
        row["share_mean"] = float(np.nanmean(share)) if len(share) else None
        out.append(row)
    return out


# --------------------------------------------------------------------------- 全体の流れ

def analyse(snap: pd.DataFrame, view_offsets: Sequence[int] = VIEW_OFFSETS, k: int = K, seed: int = SEED,
            with_tsne: bool = True, with_quality: bool = True, tsne_iter: int = TSNE_ITER,
            log: Callable[[str], None] = _log) -> Dict:
    """
    時点の表 snap から、地図（座標・クラスタ）と集計を作る。

    返す dict:
      frame     地図にする時点の行（銘柄ごとの値・クラスタ番号・座標）。公開の場所に置かない
      dates     全時点（新しい順）の日付
      views     地図にする時点 [{date, offset, n, fwd: その後のリターンがある営業日数}]
      modes     地図の種類ごとの {pca_var, axes, clusters: [{id, high, low, profile}], stats: {日付: [...]}, stability, quality}
      universe  母集団の件数（最新の時点）
    """
    tm = Timer(log)
    snap, dropped = select_universe(snap)
    log(f"[universe] 値のある列が少ない行を落とす: {dropped['rows']:,} -> {dropped['kept']:,}"
        f"（テクニカルが少ない {dropped['few_tech']}、ファンダが少ない {dropped['few_fund']}）")
    dates = sorted(snap["Date"].unique(), reverse=True)
    dates = [pd.Timestamp(d) for d in dates]
    latest = dates[0]
    ranks = rank_frame(snap, COLS)
    view_dates = [dates[o // SNAP_STEP] for o in view_offsets if o % SNAP_STEP == 0 and o // SNAP_STEP < len(dates)]
    is_view = snap["Date"].isin(view_dates).to_numpy()
    frame = snap.loc[is_view].copy()
    frame["nh_class"] = nh_class(frame["nh_days"].to_numpy(dtype=float))
    date_key = snap["Date"].dt.strftime("%Y-%m-%d").to_numpy()
    out_modes: Dict[str, Dict] = {}
    for mode in MODES:
        X = design(ranks, mode)
        pca = fit_pca(X, 3)
        P = pca.transform(X)
        km = fit_kmeans(X, k, seed)
        labels, _ = relabel_by_axis(km.labels_, P[:, 0])
        prof = profile_table(ranks, labels, k)
        clusters = []
        for c in range(k):
            d = describe_profile(prof[c], mode_columns(mode))
            clusters.append({"id": c, "high": d["high"], "low": d["low"], "profile": [float(x) for x in prof[c]]})
        per_date = {}
        for d in sorted(set(date_key)):
            m = date_key == d
            per_date[d] = cluster_stats(snap.loc[m], labels[m], k)
        stab = stability(per_date, k, latest.strftime("%Y-%m-%d"))
        quality = kmeans_quality(X, seed=seed) if with_quality else []
        frame[f"cl_{mode}"] = labels[is_view]
        Pv = P[is_view]
        scale = float(np.max(np.abs(Pv - np.median(Pv, axis=0)))) or 1.0
        center = np.median(Pv, axis=0)
        for j, ax in enumerate("xyz"):
            frame[f"pca_{mode}_{ax}"] = (Pv[:, j] - center[j]) / scale
        tm.lap(f"{MODE_JA[mode]}: 主成分・k-means・集計")
        if with_tsne:
            for dim in (2, 3):
                for ax in "xyz"[:dim]:
                    frame[f"ts{dim}_{mode}_{ax}"] = np.nan
                for d in view_dates:
                    m = (snap["Date"] == d).to_numpy()
                    Y = unit_scale(tsne_embed(X[m], P[m], dim, seed, max_iter=tsne_iter))
                    fm = (frame["Date"] == d).to_numpy()
                    for j, ax in enumerate("xyz"[:dim]):
                        frame.loc[fm, f"ts{dim}_{mode}_{ax}"] = Y[:, j]
            tm.lap(f"{MODE_JA[mode]}: t-SNE（{len(view_dates)}時点 × 2次元・3次元）")
        out_modes[mode] = {
            "pca_var": [float(x) for x in pca.explained_variance_ratio_],
            "pca_loadings": [[float(x) for x in row] for row in pca.components_],
            "axes": describe_axes(pca.components_, mode_columns(mode)),
            "clusters": clusters,
            "stats": {d: per_date[d] for d in per_date},
            "stability": stab,
            "quality": quality,
        }
    views = []
    for d in view_dates:
        sub = snap[snap["Date"] == d]
        have = [h for h in FWD_HORIZONS if f"ret_o1_{h}" in sub.columns and sub[f"ret_o1_{h}"].notna().mean() > 0.5]
        views.append({"date": d.strftime("%Y-%m-%d"), "offset": int(dates.index(d) * SNAP_STEP), "n": int(len(sub)),
                      "fwd": have, "all": universe_stats(sub)})
    return {
        "frame": frame.reset_index(drop=True),
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "views": views,
        "modes": out_modes,
        "k": k,
        "dropped": dropped,
        "funnel": snap.attrs.get("funnel", {}),
    }


# --------------------------------------------------------------------------- 書き出し

def _r(v, digits: int):
    """JSON 用に丸める。欠測・無限大は None。"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    r = round(f, digits)
    return int(r) if digits == 0 else r


def _clean(obj):
    """dict・list の中の NaN・無限大を None に、numpy の数を Python の数に直す（JSON にそのまま書けるように）。"""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if np.isfinite(f) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def mode_summaries(res: Dict) -> Dict[str, Dict]:
    """
    地図の種類ごとの集計（銘柄ごとの値を含まない）。時点ごとの集計は、地図にする時点のぶんだけ
    （そのほかの時点は stability に束ねてある）。画面と summary.json の両方がこれを使う。
    """
    out = {}
    for m, v in res["modes"].items():
        out[m] = {key: v[key] for key in ("pca_var", "axes", "clusters", "stability", "quality")}
        out[m]["stats"] = {d["date"]: v["stats"][d["date"]] for d in res["views"]}
    return out


def point_fields(with_tsne: bool = True) -> List[str]:
    """銘柄の行（配列）の項目の並び。画面はこの名前で列を引く。"""
    f = ["d", "code", "name", "s17", "mkt", "mcap", "tv", "nh", "nhd"]
    f += [f"tr{h}" for h in TRAIL_COLS] + [f"fw{h}" for h in FWD_HORIZONS]
    f += [f"cl_{m}" for m in MODES]
    for m in MODES:
        f += [f"pca_{m}_{ax}" for ax in "xyz"]
    if with_tsne:
        for m in MODES:
            f += [f"ts2_{m}_{ax}" for ax in "xy"]
        for m in MODES:
            f += [f"ts3_{m}_{ax}" for ax in "xyz"]
    f += [f"f_{c}" for c in COLS]
    return f


def build_payload(res: Dict) -> Dict:
    """
    画面に渡すデータ。meta（集計・列の説明）と points（銘柄ごとの行。point_fields の並びの配列）。
    points は銘柄ごとの値なので、公開の場所に置かない。
    """
    frame = res["frame"]
    with_tsne = any(c.startswith("ts2_") for c in frame.columns)
    fields = point_fields(with_tsne)
    view_idx = {v["date"]: i for i, v in enumerate(res["views"])}
    s17 = sorted(x for x in frame["S17Nm"].dropna().unique()) if "S17Nm" in frame.columns else []
    mkt = sorted(x for x in frame["MktNm"].dropna().unique()) if "MktNm" in frame.columns else []
    s17_i = {x: i for i, x in enumerate(s17)}
    mkt_i = {x: i for i, x in enumerate(mkt)}
    digits = {f[0]: f[5] for f in FEATURES}
    points = []
    dkey = frame["Date"].dt.strftime("%Y-%m-%d").to_numpy()
    rec = frame.to_dict("list")
    for i in range(len(frame)):
        row: List = [view_idx[dkey[i]], str(rec["Code"][i]),
                     (rec["CoName"][i] if "CoName" in rec and isinstance(rec["CoName"][i], str) else ""),
                     s17_i.get(rec["S17Nm"][i], -1) if "S17Nm" in rec else -1,
                     mkt_i.get(rec["MktNm"][i], -1) if "MktNm" in rec else -1,
                     _r(rec["market_cap"][i], 0), _r(rec["tv_ma20"][i], 2),
                     int(rec["nh_class"][i]), _r(rec["nh_days"][i], 0)]
        row += [_r(rec[c][i], 1) for c in TRAIL_COLS.values()]
        row += [_r(rec[f"ret_o1_{h}"][i] * 100.0 if rec[f"ret_o1_{h}"][i] is not None else None, 1) for h in FWD_HORIZONS]
        row += [int(rec[f"cl_{m}"][i]) for m in MODES]
        for m in MODES:
            row += [_r(rec[f"pca_{m}_{ax}"][i], 3) for ax in "xyz"]
        if with_tsne:
            for m in MODES:
                row += [_r(rec[f"ts2_{m}_{ax}"][i], 3) for ax in "xy"]
            for m in MODES:
                row += [_r(rec[f"ts3_{m}_{ax}"][i], 3) for ax in "xyz"]
        row += [_r(rec[c][i], digits[c] + 1) for c in COLS]
        points.append(row)
    meta = {
        "asof": res["views"][0]["date"] if res["views"] else None,
        "k": res["k"],
        "views": res["views"],
        "dates": res["dates"],
        "fields": fields,
        "features": [{"key": f[0], "block": f[1], "group": f[2], "label": f[3], "unit": f[4], "digits": f[5], "short": f[6]}
                     for f in FEATURES],
        "modes": [{"key": m, "label": MODE_JA[m], "cols": mode_columns(m)} for m in MODES],
        "trail": list(TRAIL_COLS), "fwd": list(FWD_HORIZONS), "nh_windows": list(NH_WINDOWS),
        "s17": s17, "mkt": mkt,
        "has_tsne": with_tsne,
        "by_mode": mode_summaries(res),
        "funnel": res.get("funnel", {}),
        "dropped": res.get("dropped", {}),
        "rule": {"step": SNAP_STEP, "count": len(res["dates"]), "min_trading_value": B.MIN_TRADING_VALUE,
                 "high_window": B.HIGH_WINDOW, "min_filled": MIN_FILLED, "n_init": N_INIT, "seed": SEED,
                 "perplexity": TSNE_PERPLEXITY, "tail_share": TAIL_SHARE},
    }
    return _clean({"meta": meta, "points": points})


def dumps_lines(payload: Dict) -> str:
    """
    データの JSON。1つの配列で、1行目が meta、2行目からが銘柄の行（1行に1レコード）。
    画面は配列の先頭を meta、残りを points として読む。
    """
    def one(x):
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    lines = [one(payload["meta"])] + [one(p) for p in payload["points"]]
    return "[\n" + ",\n".join(lines) + "\n]\n"


def render(payload: Dict, template_path: str = TEMPLATE, inline: bool = True) -> str:
    """
    画面の HTML。inline=True ならデータを埋め込んだ1枚（そのまま開ける）。False ならデータは隣の data.json を読む
    （アーティファクト用。大きなデータを HTML と分ける）。
    """
    with open(template_path, encoding="utf-8") as fh:
        tpl = fh.read()
    if "__DATA__" not in tpl:
        raise SystemExit(f"{template_path} にデータの差し込み口（__DATA__）が無い")
    if inline:
        # <script> の中に置くので、タグの始まりに見える文字（<）を JSON のエスケープに直す（社名に入っていても HTML を壊さない）
        data = dumps_lines(payload).replace("<", "\\u003c")
    else:
        data = "null"
    return tpl.replace("__DATA__", data)


def summary(res: Dict) -> Dict:
    """集計だけ（銘柄ごとの値を含まない）。文書とログに使う。"""
    out = {"dates": res["dates"], "k": res["k"], "dropped": res["dropped"], "funnel": res.get("funnel", {}),
           "views": res["views"], "modes": mode_summaries(res)}
    return _clean(out)


def write_outputs(res: Dict, out_dir: str = OUT_DIR, template_path: str = TEMPLATE,
                  log: Callable[[str], None] = _log) -> Dict[str, str]:
    """
    out_dir に書き出す。
      cluster_map.html        データを埋め込んだ1枚（手元で開く用）
      artifact/index.html     アーティファクト用（データは隣の data.json）
      artifact/data.json      銘柄ごとの値
      summary.json            集計だけ
    銘柄ごとの値が入るので、out_dir は公開の場所にしない（既定は .gitignore に入っている research/_data の下）。
    """
    os.makedirs(os.path.join(out_dir, "artifact"), exist_ok=True)
    payload = build_payload(res)
    paths = {"html": os.path.join(out_dir, "cluster_map.html"),
             "index": os.path.join(out_dir, "artifact", "index.html"),
             "data": os.path.join(out_dir, "artifact", "data.json"),
             "summary": os.path.join(out_dir, "summary.json")}
    with open(paths["html"], "w", encoding="utf-8") as fh:
        fh.write(render(payload, template_path, inline=True))
    with open(paths["index"], "w", encoding="utf-8") as fh:
        fh.write(render(payload, template_path, inline=False))
    with open(paths["data"], "w", encoding="utf-8") as fh:
        fh.write(dumps_lines(payload))
    with open(paths["summary"], "w", encoding="utf-8") as fh:
        json.dump(summary(res), fh, ensure_ascii=False, indent=1)
    for k, p in paths.items():
        log(f"[out] {p} ({os.path.getsize(p) / 1e6:.2f}MB)")
    return paths


def print_summary(res: Dict, log: Callable[[str], None] = _log) -> None:
    """集計を表にして出す（銘柄ごとの値は出さない）。"""
    name = {f[0]: f[6] for f in FEATURES}
    for m, v in res["modes"].items():
        log(f"\n■ {MODE_JA[m]}（主成分の寄与率 {' / '.join(f'{x * 100:.1f}%' for x in v['pca_var'])}）")
        for i, ax in enumerate(v["axes"]):
            log(f"  主成分{i + 1}: プラス側 [{'・'.join(name[x] for x in ax['pos']) or '—'}] / "
                f"マイナス側 [{'・'.join(name[x] for x in ax['neg']) or '—'}]")
        if v["quality"]:
            log("  クラスタの数ごとのまとまり: " + "  ".join(
                f"k={q['k']} シルエット {q['silhouette']:.3f}・一致度 {q['ari_seed']:.2f}" for q in v["quality"]))
        for view in res["views"]:
            st = v["stats"][view["date"]]
            log(f"  ● {view['date']}（{view['offset']}営業日前、{view['n']:,}銘柄）")
            for row in st:
                fw = " ".join(f"その後{h}日 {row[f'fwd{h}']:+.1f}%（差 {row[f'fwd{h}_ex']:+.1f}）"
                              for h in view["fwd"] if row.get(f"fwd{h}") is not None)
                lift = row.get("nh20_lift")
                head = f"    C{row['cluster'] + 1}: {row['n']:>4}銘柄"
                if lift is not None:
                    head += f" 新高値20日 {row['nh20'] * 100:4.1f}%（{lift:.2f}倍）"
                tr = " ".join(f"過去{h}日 {row[f'trail{h}']:+.1f}%" for h in TRAIL_COLS if row.get(f"trail{h}") is not None)
                log(f"{head} / {tr} {fw}")
        log("  ● クラスタの特徴と、その後のリターンの続き方（過去の全時点の平均）")
        for c, st in zip(v["clusters"], v["stability"]):
            hi = "・".join(name[x] for x in c["high"]) or "—"
            lo = "・".join(name[x] for x in c["low"]) or "—"
            log(f"    C{c['id'] + 1}: 高い [{hi}] / 低い [{lo}]")
            if st.get("lift_mean") is not None:
                log(f"         全体に占める割合 {st['share_mean'] * 100:.1f}%・新高値（直近20営業日）の倍率 平均 {st['lift_mean']:.2f}"
                    f"（{st['lift_min']:.2f}〜{st['lift_max']:.2f}、{st['lift_n']}時点）")
            for h in FWD_HORIZONS:
                if st.get(f"fwd{h}_mean") is None:
                    continue
                t = f"・t {st[f'fwd{h}_t']:+.1f}" if st.get(f"fwd{h}_t") is not None else ""
                ta = f"・t {st[f'fwd{h}_avg_t']:+.1f}" if st.get(f"fwd{h}_avg_t") is not None else ""
                log(f"         その後{h}日（{st[f'fwd{h}_n']}時点）: 中央値の差 {st[f'fwd{h}_mean']:+.2f}pt"
                    f"（プラスの時点 {st[f'fwd{h}_pos'] * 100:.0f}%{t}）/ 平均の差 {st[f'fwd{h}_avg']:+.2f}pt"
                    f"（{st[f'fwd{h}_avg_pos'] * 100:.0f}%{ta}）/ 上位1割 {st[f'fwd{h}_top'] * 100:.1f}%・"
                    f"下位1割 {st[f'fwd{h}_bot'] * 100:.1f}%")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="テクニカル × ファンダメンタルズの銘柄の地図を作る")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--out", default=OUT_DIR, help="書き出し先（銘柄ごとの値が入る。公開の場所にしない）")
    ap.add_argument("--reuse", action="store_true", help="組み立て済みの時点の表（snapshot.parquet）があれば使う")
    ap.add_argument("--no-tsne", action="store_true", help="t-SNE を省く（主成分の地図だけ）")
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--count", type=int, default=SNAP_COUNT, help="時点の数（最新から SNAP_STEP 営業日おき）")
    ap.add_argument("--seed-check", default="", metavar="K,K,...",
                    help="地図を作らずに、乱数を変えた k-means の分け方の一致度だけを測る（例: 6,8,10）")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    cache = os.path.join(args.out, "snapshot.parquet")
    if args.reuse and os.path.exists(cache):
        snap = pd.read_parquet(cache)
        fpath = os.path.join(args.out, "funnel.json")
        if os.path.exists(fpath):
            with open(fpath, encoding="utf-8") as fh:
                snap.attrs["funnel"] = json.load(fh)
        _log(f"[reuse] {cache}（{len(snap):,}行）")
    else:
        snap = assemble(args.data_dir, count=args.count)
        snap.to_parquet(cache, index=False)
        with open(os.path.join(args.out, "funnel.json"), "w", encoding="utf-8") as fh:
            json.dump(snap.attrs.get("funnel", {}), fh)
    if args.seed_check:
        seed_check(snap, [int(x) for x in args.seed_check.split(",") if x.strip()])
        return 0
    compare_with_live(snap, args.data_dir)
    res = analyse(snap, k=args.k, with_tsne=not args.no_tsne)
    print_summary(res)
    if os.path.exists(TEMPLATE):
        write_outputs(res, args.out)
    else:
        _log(f"[out] 画面のひな形（{TEMPLATE}）が無いので、集計だけ書く")
        with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary(res), fh, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
