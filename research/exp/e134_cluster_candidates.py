#!/usr/bin/env python3
"""
実験134: モデルの候補に限って、銘柄クラスタ地図（research/cluster_map.py・docs/CLUSTER_MAP.md）のクラスタが、
モデルのスコアに上乗せの情報を持つかを測る（検証だけ。本番のモデル・購入条件・画面は変えない）。

運用者の問い（2026-12-08）「今の銘柄選定で利益を確実に狙うためにはどんな使い方になりますか？」
地図の集計（§106）は全銘柄のもので、モデルの候補（78週高値を更新した銘柄）に限ったものではない。地図の30列はどれも
モデルの入力に入っているので、地図が買う判断の役に立つかは、候補に限って測らないと分からない。

回す前に決めたこと（運用者の選択 2026-12-08、AskUserQuestion。docs/MODEL_ADOPTION_RULES.md §107）
  「確実に」  大きな負けを減らす。主な物差しは「−10%以下で終わる取引の割合」（LOSS）。+10% に届く割合・1取引の平均も並べる
  対象        モデルの候補（6本の out-of-fold がそろう行）。購入条件を通った行と、候補の全部の両方で測る
  判定        厳しめ。過去の期間だけで決めた使い方を、その後の期間で測り（前向き）、① 差が狙いの向き ② 半分を超える期間で
              同じ向き ③ 差が 2SE を超える、の3つがそろったときだけ「使える」とする
  記録        docs/MODEL_ADOPTION_RULES.md §107 に集計だけ

売買の成績は今の売り方（翌営業日の寄りで買い、+10% の指値、届かなければ 20営業日目の終値。research/live_track.forward）。
購入条件は「基準ラベルの木の3本（lgbm・xgb・cat）の百分位がすべて 95 以上」（src/lib/strategy.js）。
地図のクラスタは、地図の当てはめ（106時点・K=8・乱数0）をそのまま使い、候補の日の全銘柄の中での順位から一番近いクラスタに割り当てる。

測る使い方（地図は3種類: テクニカル＋ファンダ・テクニカルだけ・ファンダだけ）
  A. 注意の印       過去の候補の全部で、大きな負けの割合が全体より 2SE を超えて高かったクラスタに印を付ける。
                    その後の期間で、印の付いた候補は、付かない候補より大きな負けが多いか
  B. 見送りの目安   過去の「惜しい帯以上」（3本とも 85 以上）の候補で、同じように悪かったクラスタを決める。
                    その後の期間で、購入条件を通った行のうちそのクラスタの行は、ほかの通った行より大きな負けが多いか
  C. 分散の目安     保有が重なる2件（選定日の差が 19営業日以内・別の銘柄）が、同じクラスタのときと違うクラスタのときで、
                    2件とも大きな負けになる割合が違うか
  判定は、A は候補の全部と購入条件を通った行、B・C は購入条件を通った行（惜しい帯以上・候補の全部は「同じ向きか」の参考）。
  「前向き」の期間は半年（1〜6月・7〜12月）。過去 = その期間の最初の営業日より前に売買の結果が出ている行。
  百分位は過去の行のスコアの分布で付け直す（画面の物差し = 全期間の分布は参考）。

判定に足した条件 ④（2026-12-08。本番の成績を見る前。§107-0）
  物差しの確かめ（--placebo 0: 成績を同じ日の候補の中で入れ替える）で、①②③ が 12個のうち 4個でそろった。入れ替えは同じ日の
  中だけなので「日による違い」は残る。候補がどのクラスタに多いかも、大きな負けの出やすさも日（地合い）で変わるので、
  ①②③ は「その日の地合い」と「同じ日の中での銘柄の違い」を分けていなかった。地図を今の選定で使うのは、その日の候補のうち
  どれを買うか・見送るか・同時に持つかを決める場面なので、要るのは同じ日の中での違い。そこで
    ④ 同じ日の中の入れ替えを SHUFFLES 回（乱数 0, 1, ...）回し、実際の差が、入れ替えた回の差の上位 2.5% に入る
       （p = (1 + 実際の差以上だった回数) / (1 + 回数) ≤ PERM_P）
  を足し、「使える」は ①②③④ がそろったときだけにした（厳しくする方向だけの変更）。①②③ がそろって ④ が欠けたら、
  「差はあるが、その日の地合いで説明できる差と区別できない」と読む。

公開ログには集計だけ（件数・平均・割合）。銘柄・日付ごとの値は出さない。全営業日の表（銘柄ごとの値）は research/_data の下に
置く（.gitignore。公開しない）。

    exp=e134_cluster_candidates.py            # 全部（表が無ければ作る。16GB の機械で 40〜50分）
    exp=e134_cluster_candidates.py --build-only   # 全営業日の表だけ作る
    exp=e134_cluster_candidates.py --placebo 0    # 成績を同じ日の候補の中で入れ替えて回す（物差しの確かめ。④ は回さない）
    exp=e134_cluster_candidates.py --shuffles 0   # ④ を回さない（①②③ だけを見る）
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import glob
import io
import json
import multiprocessing
import os
import resource
import sys
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as B  # noqa: E402
import cluster_map as CM  # noqa: E402
import lab  # noqa: E402
import label_specs as LS  # noqa: E402
import live_track as LT  # noqa: E402
import model_artifacts as MA  # noqa: E402

# --------------------------------------------------------------------------- 決めたこと（回す前。§107）

#: 規則の3本（画面・live_track の RULE_MODELS と同じ）と、OOF をそろえる6本
RULE: Tuple[str, ...] = tuple(LS.BASE_MODELS)
SIX: Tuple[str, ...] = tuple(LS.BASE_MODELS) + tuple(LS.STRICT_MODELS)
#: 購入条件: 規則の3本の百分位がすべてこの値以上（src/lib/strategy.js の STRATEGY.agreePct・live_track.AGREE_PCT）
LINE = 95.0
#: 惜しい帯の下限（STRATEGY.nearLo）。見送りの目安（B）は、過去の「3本ともこの値以上」の行で決める
NEAR = 85.0
#: 売り方: 利確の指値（%）と、届かなければ何営業日目の終値で売るか（live_track.TAKE_PROFIT・HOLD）
TARGET = 10.0
HOLD = 20
#: 大きな負け: 売買の成績がこの値以下（%）。主な物差し
LOSS = -10.0
#: 前向きの期間の長さ（月。1〜6月・7〜12月）と、過去の行がこれに満たない期間は測らない線
PERIOD_MONTHS = 6
MIN_TRAIN_ROWS = 3000
#: 印を付ける線・判定の線（標準誤差の何倍か）
Z = 2.0
#: 印を付けるクラスタに要る過去の件数（A: 候補の全部 / B: 惜しい帯以上）
FLAG_MIN_N = 100
SKIP_MIN_N = 30
#: 期間ごとの向きを数えるのに要る件数（印あり・印なしのそれぞれ）と、組の数（同じ・違うのそれぞれ）
PERIOD_MIN_N = 5
PERIOD_MIN_PAIRS = 30
#: 分散の目安（C）: 選定日の差がこの営業日数以内の2件（翌営業日に買って 20営業日目まで持つので、19営業日以内なら保有が重なる）
PAIR_WINDOW = HOLD - 1
#: 判定の ④（2026-12-08 に足した。§107-0）: 同じ日の中の入れ替えの回数と、実際の差が入れ替えた回の差のどこまで上なら通すか（片側）
SHUFFLES = 200
PERM_P = 0.025

DATA_DIR = lab.DATA_DIR
#: 全営業日の表の置き場（銘柄ごとの値。公開しない）と、1かたまりの日数
DAILY_DIR = os.path.join(CM.OUT_DIR, "daily")
CHUNK_DAYS = 80
#: 全営業日の表に残す列（cluster_map.assemble の列から、名前の列を除いたもの）
KEEP: List[str] = (["Code", "Date", "is_new_high", "nh_days"] + list(CM.COLS)
                   + [c for c in CM.EXTRA_COLS if c not in CM.COLS] + [f"ret_o1_{h}" for h in CM.FWD_HORIZONS])

T0 = time.time()


def log(msg: str = "") -> None:
    print(msg, flush=True)


def stamp(msg: str) -> None:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    log(f"[{time.time() - T0:5.0f}s・最大 {peak:.1f}GB] {msg}")


def _quiet(msg: str) -> None:
    """cluster_map・build_dataset の途中の表示は出さない（行数の多いログになるので）。"""


def _trim() -> None:
    """消した表のメモリを OS に返す（返さないと、消したはずの分が残ったまま次のかたまりで上限に当たる）。"""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


# --------------------------------------------------------------------------- 全営業日の全銘柄の表

@contextlib.contextmanager
def shared_parts(data_dir: str, dates: Sequence, note: Callable[[str], None] = _quiet):
    """
    cluster_map.assemble を日付のかたまりごとに呼ぶあいだ、日付に依らない部品を1回だけ作って使い回す
    （株価の表・決算の表と四半期表・テクニカル指標・その後のリターン）。assemble が呼ぶ関数を差し替え、抜けるときに元に戻す。
    差し替えるのは計算の置き場だけで、値は同じ（main の確かめ: 地図の時点の表と、同じ日の値が一致する）。

    決算の四半期表（build_dataset.quarterize_panel）を使い回すのは、assemble が「全部の決算」で呼ぶときだけ。
    出し直しの付け直し（repair_reissued -> as_of_panel_rows）は、同じ関数を「その日までに開示された決算だけ」で呼ぶので、
    そちらは元の関数にそのまま回す（ここも使い回すと、後から出た版の値が過去の行に入る）。

    yield するのは入れ物（dict）。"days" に、次の assemble が使う日付を入れてから assemble を呼ぶ。

    メモリを抑えるために、部品を作ったあとは日足を手放し、株価の表は dates の日の行だけにする（51列 × 約1,000万行で 4GB を
    超えるため）。決算の出し直しの付け直し（build_dataset.repair_reissued）は全期間の株価（調整の倍率）を引くので、
    その4列だけは全期間ぶんを別に持って渡す。
    """
    bars, panel = CM.build_panel(data_dir, _quiet)
    note(f"株価の表 {len(panel):,}行 × {panel.shape[1]}列")
    want = np.array(sorted(pd.to_datetime(list(dates)))).astype("datetime64[ns]")
    # その後のリターンを先に作って日足を手放す（日足を持ったままテクニカル指標を計算すると、山が上限に近づく）
    fwd = [f"ret_o1_{h}" for h in CM.FWD_HORIZONS]
    rr = lab.realized_returns(bars[["Date", "Code", "AdjO", "AdjC"]])
    rr = rr.loc[np.isin(pd.to_datetime(rr["Date"]).to_numpy().astype("datetime64[ns]"), want),
                ["Code", "Date"] + fwd].reset_index(drop=True)
    # assemble は日足を「その後のリターン」にしか使わない（下で差し替える）ので、空の表に替える。
    # 元の表の切り出し（iloc[:0]）だと元のメモリをつかんだままになるので、新しく作る
    bars = pd.DataFrame({"Date": pd.Series(dtype="datetime64[ns]"), "Code": pd.Series(dtype=object),
                         "AdjO": pd.Series(dtype=float), "AdjC": pd.Series(dtype=float)})
    _trim()
    note(f"その後のリターン {len(rr):,}行")
    load, quarterize = B.load_parts, B.quarterize_panel
    fins_all = load("fins", data_dir)
    adj_full = panel[["Code", "Date", "close_raw", "close"]].copy()
    q_all = quarterize(fins_all, data_dir, adj=adj_full)
    note(f"決算の四半期表 {len(q_all):,}行")
    tx_cols = [c for c in CM.COLS + CM.EXTRA_COLS if c.startswith("tx_")]
    on_dates = np.isin(panel["Date"].to_numpy().astype("datetime64[ns]"), want)
    keys = panel.loc[on_dates & panel["high52w"].notna().to_numpy(), ["Code", "Date"]].reset_index(drop=True)
    tx = CM.technicals_at(panel, keys, tx_cols)
    tx.insert(0, "Code", keys["Code"].astype(str).to_numpy())
    tx.insert(1, "Date", pd.to_datetime(keys["Date"]).to_numpy().astype("datetime64[ns]"))
    del keys
    _trim()
    note(f"テクニカル指標 {len(tx):,}行 × {len(tx_cols)}列")
    panel = panel.iloc[np.flatnonzero(on_dates)]
    panel.index = pd.RangeIndex(len(panel))
    del on_dates
    _trim()
    note(f"株価の表を候補のある日の {len(panel):,}行に絞った")
    state: Dict[str, Optional[Sequence]] = {"days": None}
    repair = B.repair_reissued

    # 差し替える関数の引数の名前は元の関数と同じにする（名前付きで呼ばれても通るように）
    def build_panel(data_dir, log=None):
        return bars, panel

    def load_parts(prefix, data_dir):
        # assemble が毎回読む決算の表は、同じものを返す（下の quarterize_panel が「全部の決算」の呼び出しだと見分ける）
        return fins_all if prefix == "fins" else load(prefix, data_dir)

    def quarterize_panel(fins, data_dir=data_dir, adj=None):
        if fins is fins_all:
            return q_all.copy()
        return quarterize(fins, data_dir, adj=adj)      # その日までの決算だけの呼び出し（出し直しの付け直し）

    def repair_reissued(samples, q, fins, data_dir=data_dir, adj=None):
        return repair(samples, q, fins, data_dir, adj=adj_full)

    def technicals_at(panel, keys, cols=None, codes_per_chunk=None):
        k = pd.DataFrame({"Code": keys["Code"].astype(str).to_numpy(),
                          "Date": pd.to_datetime(keys["Date"]).to_numpy().astype("datetime64[ns]")})
        m = k.merge(tx, on=["Code", "Date"], how="left", indicator=True)
        if len(m) != len(k) or not (m["_merge"] == "both").all():
            raise RuntimeError("テクニカル指標の使い回しに無い行がある（日付の渡し方が違う）")
        return m[list(cols) if cols is not None else tx_cols].astype(float).reset_index(drop=True)

    def realized_returns(bars):
        return rr.copy()

    def snapshot_days(days, step=None, count=None):
        if state["days"] is None:
            raise RuntimeError("日付が入っていない（state['days'] に入れてから assemble を呼ぶ）")
        return sorted((pd.Timestamp(d) for d in state["days"]), reverse=True)

    saved = [(CM, "build_panel"), (CM, "technicals_at"), (CM, "snapshot_days"), (B, "load_parts"),
             (B, "quarterize_panel"), (B, "repair_reissued"), (lab, "realized_returns")]
    originals = [getattr(mod, name) for mod, name in saved]
    CM.build_panel, CM.technicals_at, CM.snapshot_days = build_panel, technicals_at, snapshot_days
    B.load_parts, B.quarterize_panel, B.repair_reissued = load_parts, quarterize_panel, repair_reissued
    lab.realized_returns = realized_returns
    try:
        yield state
    finally:
        for (mod, name), fn in zip(saved, originals):
            setattr(mod, name, fn)


def chunk_days(dates: Iterable, size: int = CHUNK_DAYS) -> List[List[pd.Timestamp]]:
    """日付（重なりは1つに）を古い順に size 日ずつのかたまりに分ける。"""
    d = sorted({pd.Timestamp(x) for x in pd.to_datetime(list(dates))})
    return [d[i:i + size] for i in range(0, len(d), size)]


def universe_days(data_dir: str, dates: Iterable, cache_dir: str = DAILY_DIR, size: int = CHUNK_DAYS,
                  log_fn: Callable[[str], None] = stamp) -> pd.DataFrame:
    """
    dates の営業日ごとの全銘柄の表（cluster_map.assemble と同じ作り・同じ除外。列は KEEP）。
    かたまりごとに cache_dir に置き、日付の並びが同じなら次からは読むだけ。
    """
    chunks = chunk_days(dates, size)
    os.makedirs(cache_dir, exist_ok=True)
    manifest_path = os.path.join(cache_dir, "manifest.json")
    manifest = {"dates": [str(d.date()) for ch in chunks for d in ch], "size": size, "cols": KEEP}
    paths = [os.path.join(cache_dir, f"daily_{j:02d}.parquet") for j in range(len(chunks))]
    old = None
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as fh:
            old = json.load(fh)
    if old != manifest:                     # 日付や列が違う控えは使わない（作り直す）
        for name in os.listdir(cache_dir):
            if name.startswith("daily_") and name.endswith(".parquet"):
                os.remove(os.path.join(cache_dir, name))
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh)
    todo = [j for j, p in enumerate(paths) if not os.path.exists(p)]
    if todo:
        with shared_parts(data_dir, manifest["dates"], log_fn) as state:
            log_fn(f"使い回す部品ができた。かたまり {len(todo)}個を作る")
            for j in todo:
                ch = chunks[j]
                state["days"] = ch
                out = CM.assemble(data_dir, step=1, count=len(ch), log=_quiet)
                out = out[[c for c in KEEP if c in out.columns]]
                got = sorted(pd.Timestamp(d) for d in out["Date"].unique())
                if got != ch:
                    raise SystemExit(f"かたまり {j}: 日付が合わない（{len(got)}日 / {len(ch)}日）")
                tmp = paths[j] + ".tmp"
                out.to_parquet(tmp, index=False)
                os.replace(tmp, paths[j])
                log_fn(f"かたまり {j + 1}/{len(chunks)}: {len(out):,}行・{len(ch)}日（{ch[0].date()} 〜 {ch[-1].date()}）")
                del out
                _trim()
    daily = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    daily["Code"] = daily["Code"].astype(str)
    daily["Date"] = pd.to_datetime(daily["Date"])
    return daily


# --------------------------------------------------------------------------- 候補（6本の OOF がそろう行）

def candidate_dates(data_dir: str = DATA_DIR) -> List[pd.Timestamp]:
    """候補のある営業日（基準モデルの OOF の日付）。"""
    path = os.path.join(data_dir, MA.filename(LS.BASE_MODELS[0], "oof"))
    if not os.path.exists(path):
        raise SystemExit(f"out-of-fold がありません（{os.path.basename(path)}）。週次の再学習が Release に上げたものを使う")
    d = pd.read_parquet(path, columns=["Date"])["Date"]
    return sorted(pd.Timestamp(x) for x in pd.to_datetime(d).unique())


def load_candidates(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """6本の out-of-fold がそろう行（Code・Date・score_<名前>）。日付・銘柄の順。"""
    wide = None
    for a in SIX:
        path = os.path.join(data_dir, MA.filename(a, "oof"))
        if not os.path.exists(path):
            raise SystemExit(f"{a} の out-of-fold がありません（{os.path.basename(path)}）")
        o = pd.read_parquet(path, columns=["Code", "Date", "score"])
        o["Code"] = o["Code"].astype(str)
        o["Date"] = pd.to_datetime(o["Date"])
        o = o.drop_duplicates(["Code", "Date"], keep="first").rename(columns={"score": f"score_{a}"})
        wide = o if wide is None else wide.merge(o, on=["Code", "Date"], how="inner")
    wide = wide.dropna(subset=[f"score_{a}" for a in SIX])
    return wide.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)


def attach_outcomes(df: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """
    売買の成績（今の売り方: 翌営業日の寄りで買い、+TARGET% の指値、届かなければ HOLD 営業日目の終値）。
    done = 結果が出ている（指値到達か満了）、ret = 規則どおりの収益（%）、hit = 指値に届いた、loss = 大きな負け（ret ≤ LOSS）。
    結果が出ていない行は ret が欠測で、hit・loss は False。「満了」でも、売る日（HOLD 営業日目）に値が付かず終値が無い行は
    成績が決まらないので、結果が出ていない行として外す（実データでは 16,675件のうち 3件）。
    """
    fw = LT.forward(bars, df[["Code", "Date"]], target=TARGET, hold=HOLD, fallback="close")
    if len(fw) != len(df):
        raise ValueError("売買の成績の行数が合わない（Code・Date が重なっている）")
    status = fw["status"].to_numpy()
    raw = pd.to_numeric(fw["ret"], errors="coerce").to_numpy(dtype=float)
    done = np.isin(status, [LT.HIT, "満了"]) & np.isfinite(raw)
    ret = np.where(done, raw, np.nan)
    out = df.copy()
    out["done"] = done
    out["ret"] = ret
    out["hit"] = done & (status == LT.HIT)
    out["loss"] = done & (ret <= LOSS)
    return out


def shuffle_outcomes(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """成績（done・ret・hit・loss）を、同じ日の候補の中で入れ替える（物差しの確かめ用。日ごとの成績の分布は変わらない）。"""
    rng = np.random.default_rng(seed)
    perm = np.arange(len(df))
    for _, rows in pd.Series(perm).groupby(df["Date"].to_numpy(), sort=True):
        v = rows.to_numpy()
        perm[v] = rng.permutation(v)
    out = df.copy()
    for c in ("done", "ret", "hit", "loss"):
        out[c] = df[c].to_numpy()[perm]
    return out


def day_numbers(dates, days: np.ndarray) -> np.ndarray:
    """営業日の並び days（昇順）の中での番号。days に無い日があれば ValueError。"""
    d = pd.DatetimeIndex(pd.to_datetime(np.asarray(dates))).to_numpy().astype("datetime64[ns]")
    pos = np.searchsorted(days, d)
    if len(d) and ((pos >= len(days)).any() or (days[np.minimum(pos, len(days) - 1)] != d).any()):
        raise ValueError("営業日の並びに無い日付がある")
    return pos


# --------------------------------------------------------------------------- 前向きの期間と百分位

def period_of(d) -> str:
    """半年の期間の名前（1〜6月が H1、7〜12月が H2）。"""
    d = pd.Timestamp(d)
    return f"{d.year}H{1 if d.month <= 6 else 2}"


def period_start(label: str) -> pd.Timestamp:
    return pd.Timestamp(int(label[:4]), 1 if label.endswith("H1") else 7, 1)


def pct_within(ref_sorted: np.ndarray, x: np.ndarray) -> np.ndarray:
    """ref の中で x より低い割合 × 100（画面の pctHistorical と同じ: 同点は数えない）。"""
    if len(ref_sorted) == 0:
        return np.full(len(x), np.nan)
    return np.searchsorted(ref_sorted, x, side="left") / len(ref_sorted) * 100.0


def min_pct(df: pd.DataFrame, rows: np.ndarray, ref_rows: np.ndarray, models: Sequence[str] = RULE) -> np.ndarray:
    """rows の行の「規則の3本の百分位の最小」。百分位は ref_rows の行のスコアの分布で付ける。"""
    cols = []
    for a in models:
        s = df[f"score_{a}"].to_numpy(dtype=float)
        cols.append(pct_within(np.sort(s[ref_rows]), s[rows]))
    return np.column_stack(cols).min(axis=1)


def forward_split(df: pd.DataFrame, days: np.ndarray, min_train: int = MIN_TRAIN_ROWS, hold: int = HOLD) -> List[Dict]:
    """
    半年ごとのテストの期間と、その「過去」。過去 = 期間の最初の営業日より前に売買の結果が出ている行
    （選定日の番号 + hold < 期間の最初の営業日の番号）。過去の行が min_train に満たない期間は入れない。
    min_tr・min_te は「規則の3本の百分位の最小」で、どちらも過去の行のスコアの分布で付ける。
    """
    d = pd.to_datetime(df["Date"])
    t = day_numbers(d, days)
    labels = np.array([period_of(x) for x in d], dtype=object)
    out = []
    for p in sorted(set(labels)):
        te = np.flatnonzero(labels == p)
        first = int(np.searchsorted(days, np.datetime64(period_start(p), "ns")))
        tr = np.flatnonzero(t + hold < first)
        if len(tr) < min_train:
            continue
        out.append({"period": p, "tr": tr, "te": te, "min_tr": min_pct(df, tr, tr), "min_te": min_pct(df, te, tr)})
    return out


def forward_rows(n: int, splits: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    """行ごとの (テストの期間の名前, 過去の分布で付けた「3本の最小」)。どの期間にも入らない行は "" と NaN。"""
    period = np.full(n, "", dtype=object)
    fmin = np.full(n, np.nan)
    for s in splits:
        period[s["te"]] = s["period"]
        fmin[s["te"]] = s["min_te"]
    return period, fmin


# --------------------------------------------------------------------------- 印の付け方と比べ方

def worse_clusters(loss: np.ndarray, cl: np.ndarray, k: int, min_n: int, z: float = Z) -> List[int]:
    """
    大きな負けの割合が、全体の割合 p より z × SE を超えて高いクラスタ（SE = sqrt(p(1−p)/件数)。件数が min_n 以上のものだけ）。
    """
    loss = np.asarray(loss, dtype=bool)
    cl = np.asarray(cl)
    if len(loss) == 0:
        return []
    p = float(loss.mean())
    out = []
    for c in range(k):
        m = cl == c
        n = int(m.sum())
        if n >= min_n and float(loss[m].mean()) - p > z * np.sqrt(p * (1.0 - p) / n):
            out.append(c)
    return out


def forward_marks(df: pd.DataFrame, splits: List[Dict], col: str, basis: str, k: int = CM.K) -> Tuple[np.ndarray, Dict[str, List[int]]]:
    """
    テストの行ごとの印（1 = 過去に大きな負けが多かったクラスタに居る、0 = 居ない、NaN = 測らない行・地図に無い行）と、
    期間ごとの印を付けたクラスタ。印は過去の行だけで決める: basis="all" は過去の候補の全部（件数 FLAG_MIN_N 以上）、
    "near" は過去の惜しい帯以上（3本とも NEAR 以上。件数 SKIP_MIN_N 以上）。col は df のクラスタの列（欠測 = 地図に無い）。
    """
    if basis not in ("all", "near"):
        raise ValueError(f"basis は all か near: {basis}")
    cl = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    done = df["done"].to_numpy(dtype=bool)
    loss = df["loss"].to_numpy(dtype=bool)
    mark = np.full(len(df), np.nan)
    picked: Dict[str, List[int]] = {}
    for s in splits:
        tr = s["tr"]
        ok = done[tr] & np.isfinite(cl[tr])
        if basis == "near":
            ok &= s["min_tr"] >= NEAR
        bad = worse_clusters(loss[tr][ok], cl[tr][ok].astype(int), k, FLAG_MIN_N if basis == "all" else SKIP_MIN_N)
        picked[s["period"]] = bad
        te = s["te"]
        has = np.isfinite(cl[te])
        mark[te[has]] = np.isin(cl[te][has].astype(int), bad).astype(float)
    return mark, picked


def diff_clustered(y, x, groups) -> Dict[str, float]:
    """
    x（真偽）で分けた y の平均の差（真 − 偽）と、groups（月など）でまとめた標準誤差。
    差は y = a + b·x の b と同じ。SE は groups ごとに残差をまとめた頑健な分散（CR0）:
    SE² = Σ_g (Σ_{i∈g} (x_i − x̄) u_i)² / (Σ_i (x_i − x̄)²)²。どちらかの組が空なら差も SE も欠測。
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=bool)
    g = np.asarray(groups)
    n1, n0 = int(x.sum()), int((~x).sum())
    out = {"n1": n1, "n0": n0, "m1": float(y[x].mean()) if n1 else np.nan,
           "m0": float(y[~x].mean()) if n0 else np.nan, "diff": np.nan, "se": np.nan}
    if n1 == 0 or n0 == 0:
        return out
    out["diff"] = out["m1"] - out["m0"]
    xc = x.astype(float) - x.mean()
    u = y - np.where(x, out["m1"], out["m0"])
    s = pd.Series(xc * u).groupby(g).sum().to_numpy()
    out["se"] = float(np.sqrt((s ** 2).sum()) / (xc ** 2).sum())
    return out


def compare_marks(y: np.ndarray, mark: np.ndarray, rows: np.ndarray, period: np.ndarray, month: np.ndarray) -> Dict:
    """
    rows（真偽）の行を印の有無で分けたときの y の平均の差（印あり − 印なし）。SE は月でまとめる。
    periods = 印あり・印なしがどちらも PERIOD_MIN_N 件以上ある期間の数、ups = そのうち印ありの平均のほうが高い期間の数。
    """
    use = np.asarray(rows, dtype=bool) & np.isfinite(mark) & np.isfinite(y)
    yy, xx, pp = y[use], mark[use] == 1, period[use]
    res = diff_clustered(yy, xx, month[use])
    n_p = ups = 0
    for p in sorted(set(pp)):
        m = pp == p
        a, b = yy[m & xx], yy[m & ~xx]
        if len(a) >= PERIOD_MIN_N and len(b) >= PERIOD_MIN_N:
            n_p += 1
            ups += int(a.mean() > b.mean())
    res.update(periods=n_p, ups=ups)
    return res


def judge(diff: float, se: float, ups: int, periods: int) -> Dict[str, bool]:
    """
    厳しめの判定の ①②③。① 差が狙いの向き（正）② 半分を超える期間で同じ向き（periods // 2 + 1 以上）③ 差が Z × SE を超える。
    3つともそろったときだけ ok。判定はこれに ④（shuffle_test・final_verdict）を足して決める。
    """
    c1 = bool(np.isfinite(diff) and diff > 0)
    c2 = bool(periods > 0 and ups >= periods // 2 + 1)
    c3 = bool(np.isfinite(diff) and np.isfinite(se) and diff > Z * se)
    return {"direction": c1, "majority": c2, "beyond": c3, "ok": c1 and c2 and c3}


def make_pairs(t: np.ndarray, code: np.ndarray, window: int = PAIR_WINDOW) -> Tuple[np.ndarray, np.ndarray]:
    """
    選定日の番号 t の差が window 以内で、銘柄の違う2件の組。返すのは行番号の（早いほう, 遅いほう）。同じ日どうしは行の順。
    """
    t = np.asarray(t)
    code = np.asarray(code)
    n = len(t)
    if n < 2:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    order = np.argsort(t, kind="stable")
    ts = t[order]
    hi = np.searchsorted(ts, ts + window, side="right")
    counts = hi - np.arange(n) - 1
    i = np.repeat(np.arange(n), counts)
    j = i + 1 + (np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts))
    keep = code[order][i] != code[order][j]
    return order[i][keep], order[j][keep]


def pair_compare(loss: np.ndarray, ret: np.ndarray, group: np.ndarray, t: np.ndarray, code: np.ndarray,
                 month: np.ndarray, period: np.ndarray, rows: np.ndarray) -> Dict:
    """
    rows（真偽）の行から、保有が重なる2件の組を作り、同じ group（クラスタや業種）の組と違う group の組で、
    「2件とも大きな負け」の割合（%）の差（同じ − 違う）を出す。SE は早いほうの行の月でまとめる。
    corr_same・corr_diff は成績（rows の中で標準化）の積の平均（= 2件の成績の相関）。
    periods = 同じ・違うの組がどちらも PERIOD_MIN_PAIRS 以上ある期間（早いほうの行の期間）の数、ups = 同じ組のほうが高い期間の数。
    """
    idx = np.flatnonzero(np.asarray(rows, dtype=bool))
    i, j = make_pairs(t[idx], code[idx])
    i, j = idx[i], idx[j]
    same = group[i] == group[j]
    both = (loss[i] & loss[j]).astype(float) * 100.0
    res = diff_clustered(both, same, month[i])
    z = np.full(len(ret), np.nan)
    sd = float(np.std(ret[idx])) if len(idx) else 0.0
    if sd > 0:
        z[idx] = (ret[idx] - ret[idx].mean()) / sd
    corr = diff_clustered(z[i] * z[j], same, month[i]) if len(i) else {"m1": np.nan, "m0": np.nan, "diff": np.nan, "se": np.nan}
    n_p = ups = 0
    pp = period[i]
    for p in sorted(set(pp)):
        m = pp == p
        a, b = both[m & same], both[m & ~same]
        if len(a) >= PERIOD_MIN_PAIRS and len(b) >= PERIOD_MIN_PAIRS:
            n_p += 1
            ups += int(a.mean() > b.mean())
    res.update(rows=int(len(idx)), pairs=int(len(i)), periods=n_p, ups=ups,
               corr_same=corr["m1"], corr_diff=corr["m0"], corr_gap=corr["diff"], corr_se=corr["se"])
    return res


def rank_persistence(df: pd.DataFrame, splits: List[Dict], col: str, k: int = CM.K,
                     min_tr: int = SKIP_MIN_N, min_te: int = PERIOD_MIN_N) -> Dict:
    """
    クラスタごとの大きな負けの割合の並びが、次の期間も続くか（参考）。期間ごとに、過去の割合とその期間の割合の順位相関
    （スピアマン）を出す。数えるのは、過去に min_tr 件以上・その期間に min_te 件以上あるクラスタ（3つ以上あるとき）。
    """
    cl = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    done = df["done"].to_numpy(dtype=bool)
    loss = df["loss"].to_numpy(dtype=bool)
    rhos = []
    for s in splits:
        a, b = [], []
        for c in range(k):
            tr = s["tr"][done[s["tr"]] & (cl[s["tr"]] == c)]
            te = s["te"][done[s["te"]] & (cl[s["te"]] == c)]
            if len(tr) >= min_tr and len(te) >= min_te:
                a.append(loss[tr].mean())
                b.append(loss[te].mean())
        if len(a) >= 3:
            ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
            if ra.std() > 0 and rb.std() > 0:
                rhos.append(float(np.corrcoef(ra, rb)[0, 1]))
    return {"periods": len(rhos), "mean": float(np.mean(rhos)) if rhos else np.nan,
            "positive": int(sum(r > 0 for r in rhos))}


def cluster_table(df: pd.DataFrame, col: str, rows: np.ndarray, k: int = CM.K) -> List[Dict]:
    """クラスタごとの件数と成績（rows の行のうち結果が出ているもの）。loss・hit は %、ret は1取引の平均（%）。"""
    cl = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    use = np.asarray(rows, dtype=bool) & df["done"].to_numpy(dtype=bool) & np.isfinite(cl)
    total = int(use.sum())
    out = []
    for c in range(k):
        m = use & (cl == c)
        n = int(m.sum())
        out.append({"cluster": c + 1, "n": n, "share": n / total * 100.0 if total else np.nan,
                    "loss": float(df["loss"].to_numpy()[m].mean() * 100.0) if n else np.nan,
                    "hit": float(df["hit"].to_numpy()[m].mean() * 100.0) if n else np.nan,
                    "ret": float(df["ret"].to_numpy()[m].mean()) if n else np.nan})
    return out


def stay_share(labels: pd.DataFrame, days: np.ndarray, lag: int = HOLD) -> Dict[str, Dict[str, float]]:
    """全銘柄で、lag 営業日後も同じクラスタに居る割合（%。地図の種類ごと。lag 営業日後の行が表にある銘柄だけ）。"""
    t = day_numbers(labels["Date"], days)
    a = labels[["Code"] + [f"cl_{m}" for m in CM.MODES]].copy()
    a["t"] = t
    b = a.rename(columns={f"cl_{m}": f"next_{m}" for m in CM.MODES})
    b["t"] = b["t"] - lag
    m = a.merge(b, on=["Code", "t"], how="inner")
    return {mode: {"rows": int(len(m)), "stay": float((m[f"cl_{mode}"] == m[f"next_{mode}"]).mean() * 100.0) if len(m) else np.nan}
            for mode in CM.MODES}


# --------------------------------------------------------------------------- 地図のクラスタを候補に付ける

def fit_map(snapshot: pd.DataFrame, before: Optional[pd.Timestamp] = None) -> Dict[str, Dict]:
    """
    地図の当てはめ（cluster_map.analyse と同じ順: 値の少ない行を落とす → 日付ごとの順位 → 主成分 → k-means →
    番号を第1主成分の平均の小さい順に付け直す）。before を渡すと、その日より前の時点だけで当てはめる
    （「過去だけで当てはめても同じ分け方になるか」の確かめ用）。
    """
    snap, _ = CM.select_universe(snapshot)
    if before is not None:
        snap = snap[pd.to_datetime(snap["Date"]) < pd.Timestamp(before)].reset_index(drop=True)
    ranks = CM.rank_frame(snap, CM.COLS)
    keys = snap[["Code", "Date"]].reset_index(drop=True)
    out = {}
    for mode in CM.MODES:
        X = CM.design(ranks, mode)
        P = CM.fit_pca(X, 3).transform(X)
        km = CM.fit_kmeans(X, CM.K, CM.SEED)
        labels, table = CM.relabel_by_axis(km.labels_, P[:, 0])
        out[mode] = {"km": km, "table": table, "labels": labels, "keys": keys}
    return out


def assign_clusters(rows: pd.DataFrame, fits: Dict[str, Dict[str, Dict]]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    rows（全銘柄の表）の行を、当てはめ済みの地図の一番近いクラスタに割り当てる。順位は rows の同じ日の全銘柄の中で付ける
    （地図と同じ）。fits = {名前: fit_map の返り値}。列は <名前>_<地図の種類>。値のある列が少なくて地図に載らない行は返さない。
    """
    u, dropped = CM.select_universe(rows)
    ranks = CM.rank_frame(u, CM.COLS)
    out = u[["Code", "Date"]].reset_index(drop=True)
    for mode in CM.MODES:
        X = CM.design(ranks, mode)
        for name, fit in fits.items():
            out[f"{name}_{mode}"] = fit[mode]["table"][fit[mode]["km"].predict(X)]
    return out, dropped


def same_values(a: pd.DataFrame, b: pd.DataFrame, cols: Sequence[str]) -> Dict:
    """a・b を (Code, Date) で突き合わせ、cols の値が同じか（欠測は欠測どうしで同じ）。件数だけ返す。"""
    m = a.merge(b, on=["Code", "Date"], how="outer", suffixes=("", "_b"), indicator=True)
    both = m[m["_merge"] == "both"]
    worst, n_diff, n_nan = 0.0, 0, 0
    for c in cols:
        x = pd.to_numeric(both[c], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(both[c + "_b"], errors="coerce").to_numpy(dtype=float)
        n_nan += int((np.isfinite(x) != np.isfinite(y)).sum())
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.any():
            rel = np.abs(x[ok] - y[ok]) / np.maximum(1.0, np.abs(y[ok]))
            worst = max(worst, float(rel.max()))
            n_diff += int((rel > 1e-9).sum())
    return {"rows": int(len(both)), "dates": int(both["Date"].nunique()),
            "only_a": int((m["_merge"] == "left_only").sum()), "only_b": int((m["_merge"] == "right_only").sum()),
            "cols": len(cols), "max_rel": worst, "n_diff": n_diff, "n_nan": n_nan}


def sectors_at(keys: pd.DataFrame, data_dir: str) -> np.ndarray:
    """
    keys（Code・Date）の行ごとの17業種（その日までの最後の master_hist の値。cluster_map.assemble と同じ引き方）。
    分からない行は ""。
    """
    paths = sorted(glob.glob(os.path.join(data_dir, "master_hist_*.parquet")))
    if not paths:
        return np.full(len(keys), "", dtype=object)
    mh = pd.concat([pd.read_parquet(p, columns=["Date", "Code", "S17"]) for p in paths], ignore_index=True)
    col = "S17"
    mh = mh.dropna(subset=["Date", "Code"])
    mh["Date"] = pd.to_datetime(mh["Date"])
    mh["Code"] = mh["Code"].astype(str)
    mh = mh.sort_values("Date").drop_duplicates(["Date", "Code"], keep="last")
    k = pd.DataFrame({"Code": keys["Code"].astype(str).to_numpy(), "Date": pd.to_datetime(keys["Date"]).to_numpy(),
                      "_row": np.arange(len(keys))})
    m = pd.merge_asof(k.sort_values("Date"), mh, on="Date", by="Code", direction="backward").sort_values("_row")
    return m[col].astype(object).where(m[col].notna(), "").astype(str).to_numpy(dtype=object)


# --------------------------------------------------------------------------- 表示

def _c(ids: Iterable[int]) -> str:
    ids = list(ids)
    return "・".join(f"C{i + 1}" for i in ids) if ids else "なし"


def _mark(ok: bool) -> str:
    return "○" if ok else "×"


def cmp_line(name: str, r: Dict, v: Optional[Dict] = None, unit: str = "%") -> str:
    """比べた結果の1行（印あり・印なしの件数と平均、差、SE、期間ごとの向き、判定）。"""
    if not (r["n1"] and r["n0"]):
        return f"    {name}: 印あり {r['n1']}件 / 印なし {r['n0']}件（比べられない）"
    s = (f"    {name}: 印あり {r['n1']:,}件 {r['m1']:.1f}{unit} / 印なし {r['n0']:,}件 {r['m0']:.1f}{unit} / "
         f"差 {r['diff']:+.1f}pt（SE {r['se']:.1f}）")
    if "periods" in r:
        s += f"・印ありが上の期間 {r['ups']}/{r['periods']}"
    if v is not None:
        s += f" → ① {_mark(v['direction'])} ② {_mark(v['majority'])} ③ {_mark(v['beyond'])}"
    return s


def pair_line(name: str, r: Dict, v: Optional[Dict] = None) -> str:
    if not (r["n1"] and r["n0"]):
        return f"    {name}: {r['rows']:,}行・組 {r['pairs']:,}（同じ {r['n1']:,} / 違う {r['n0']:,}。比べられない）"
    s = (f"    {name}: {r['rows']:,}行・組 {r['pairs']:,}。2件とも大きな負け 同じ {r['n1']:,}組 {r['m1']:.2f}% / "
         f"違う {r['n0']:,}組 {r['m0']:.2f}% / 差 {r['diff']:+.2f}pt（SE {r['se']:.2f}）・同じが上の期間 {r['ups']}/{r['periods']}"
         f"・成績の相関 同じ {r['corr_same']:+.3f} / 違う {r['corr_diff']:+.3f}（差 {r['corr_gap']:+.3f}、SE {r['corr_se']:.3f}）")
    if v is not None:
        s += f" → ① {_mark(v['direction'])} ② {_mark(v['majority'])} ③ {_mark(v['beyond'])}"
    return s


def base_stats(df: pd.DataFrame, rows: np.ndarray) -> Dict[str, float]:
    """rows の行のうち結果が出ているものの件数と成績（loss・hit は %、ret は1取引の平均 %）。"""
    m = np.asarray(rows, dtype=bool) & df["done"].to_numpy(dtype=bool)
    n = int(m.sum())
    if not n:
        return {"n": 0, "loss": np.nan, "hit": np.nan, "ret": np.nan}
    return {"n": n, "loss": float(df["loss"].to_numpy()[m].mean() * 100.0),
            "hit": float(df["hit"].to_numpy()[m].mean() * 100.0), "ret": float(df["ret"].to_numpy()[m].mean())}


def base_line(name: str, df: pd.DataFrame, rows: np.ndarray) -> str:
    s = base_stats(df, rows)
    if not s["n"]:
        return f"  {name}: 0件"
    return (f"  {name}: {s['n']:,}件・大きな負け {s['loss']:.1f}%・+{TARGET:g}% に届いた {s['hit']:.1f}%・"
            f"1取引の平均 {s['ret']:+.2f}%")


def _plain(o):
    """json に書ける形に直す（numpy の数・欠測）。"""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


# --------------------------------------------------------------------------- 一通り

def load_snapshot(path: str, data_dir: str) -> pd.DataFrame:
    """地図の時点の表（cluster_map.py が置いた snapshot.parquet）。無ければ同じ作りで作って置く。"""
    if os.path.exists(path):
        snap = pd.read_parquet(path)
    else:
        snap = CM.assemble(data_dir, log=_quiet)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        snap.to_parquet(path, index=False)
        _trim()
    snap["Code"] = snap["Code"].astype(str)
    snap["Date"] = pd.to_datetime(snap["Date"])
    return snap


def run(df: pd.DataFrame, days: np.ndarray, sector: np.ndarray) -> Dict:
    """
    候補の行 df（score_<名前>・done・ret・hit・loss・cl_<地図>）から、3つの使い方の集計と判定を出して表示する。
    返すのは集計（銘柄ごとの値は入れない）。
    """
    n = len(df)
    done = df["done"].to_numpy(dtype=bool)
    loss = df["loss"].to_numpy(dtype=bool)
    hit = df["hit"].to_numpy(dtype=bool)
    ret = df["ret"].to_numpy(dtype=float)
    code = df["Code"].to_numpy(dtype=object)
    d = pd.to_datetime(df["Date"])
    month = (d.dt.year * 12 + d.dt.month).to_numpy()
    t = day_numbers(d, days)
    splits = forward_split(df, days)
    period, fmin = forward_rows(n, splits)
    in_test = period != ""
    screen = min_pct(df, np.arange(n), np.arange(n))
    y_loss = np.where(done, loss.astype(float) * 100.0, np.nan)
    y_hit = np.where(done, hit.astype(float) * 100.0, np.nan)
    sets = {"候補の全部": in_test, "惜しい帯以上": in_test & (fmin >= NEAR), "通った行": in_test & (fmin >= LINE)}
    res: Dict = {"periods": [s["period"] for s in splits], "train_rows": {s["period"]: int(len(s["tr"])) for s in splits},
                 "A": {}, "B": {}, "C": {}, "persistence": {}, "tables": {}, "verdict": {}}

    log("\n■ 1. 行の数と全体の成績（結果が出ている行）")
    log(f"  前向きの期間 {len(splits)}個: {'・'.join(res['periods'])}（過去の行 {min(res['train_rows'].values()):,}"
        f" 〜 {max(res['train_rows'].values()):,}件）" if splits else "  前向きの期間 0個")
    log(base_line("候補の全部（全期間）", df, np.ones(n, dtype=bool)))
    log(base_line(f"購入条件を通った行（全期間・画面の物差し。3本とも {LINE:g} 以上）", df, screen >= LINE))
    for name, rows in sets.items():
        log(base_line(f"{name}（前向きの期間・過去の分布の百分位）", df, rows))
    res["base"] = {"all": int(done.sum()), "screen_pass": int((done & (screen >= LINE)).sum()),
                   **{name: int((rows & done).sum()) for name, rows in sets.items()}}
    res["rates"] = {"all": base_stats(df, np.ones(n, dtype=bool)), "screen_pass": base_stats(df, screen >= LINE),
                    **{name: base_stats(df, rows) for name, rows in sets.items()}}

    for mode in CM.MODES:
        col = f"cl_{mode}"
        ja = CM.MODE_JA[mode]
        cl = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        has = np.isfinite(cl)
        log(f"\n■ 地図: {ja}（候補のうち地図に載る行 {int(has.sum()):,} / {n:,}）")

        # --- A. 注意の印
        mark, picked = forward_marks(df, splits, col, "all")
        log("  A. 注意の印（過去の候補の全部で大きな負けが多かったクラスタ）: "
            + " / ".join(f"{p} {_c(c)}" for p, c in picked.items()))
        res["A"][mode] = {"picked": {p: [c + 1 for c in v] for p, v in picked.items()}}
        for name, rows in sets.items():
            r = compare_marks(y_loss, mark, rows, period, month)
            v = judge(r["diff"], r["se"], r["ups"], r["periods"])
            log(cmp_line(f"{name}・大きな負け", r, v))
            rh = compare_marks(y_hit, mark, rows, period, month)
            rr = compare_marks(ret, mark, rows, period, month)
            log(cmp_line(f"{name}・+{TARGET:g}% に届いた", rh))
            log(cmp_line(f"{name}・1取引の平均", rr))
            res["A"][mode][name] = {"loss": r, "hit": rh, "ret": rr, "judge": v}

        # --- B. 見送りの目安
        mark_b, picked_b = forward_marks(df, splits, col, "near")
        log("  B. 見送りの目安（過去の惜しい帯以上で大きな負けが多かったクラスタ）: "
            + " / ".join(f"{p} {_c(c)}" for p, c in picked_b.items()))
        res["B"][mode] = {"picked": {p: [c + 1 for c in v] for p, v in picked_b.items()}}
        for name in ("通った行", "惜しい帯以上"):
            rows = sets[name]
            r = compare_marks(y_loss, mark_b, rows, period, month)
            v = judge(r["diff"], r["se"], r["ups"], r["periods"])
            log(cmp_line(f"{name}・大きな負け", r, v))
            rh = compare_marks(y_hit, mark_b, rows, period, month)
            rr = compare_marks(ret, mark_b, rows, period, month)
            log(cmp_line(f"{name}・+{TARGET:g}% に届いた", rh))
            log(cmp_line(f"{name}・1取引の平均", rr))
            res["B"][mode][name] = {"loss": r, "hit": rh, "ret": rr, "judge": v}

        # --- C. 分散の目安
        log(f"  C. 分散の目安（選定日の差が {PAIR_WINDOW}営業日以内・別の銘柄の2件。同じクラスタ と 違うクラスタ）")
        res["C"][mode] = {}
        for name, rows in sets.items():
            r = pair_compare(loss, ret, cl, t, code, month, period, rows & done & has)
            v = judge(r["diff"], r["se"], r["ups"], r["periods"])
            log(pair_line(name, r, v))
            res["C"][mode][name] = {"pairs": r, "judge": v}

        # --- 参考
        pers = rank_persistence(df, splits, col)
        log(f"  参考: クラスタごとの大きな負けの割合の並びが次の期間も続くか（順位相関の平均）{pers['mean']:+.2f}"
            f"（正の期間 {pers['positive']}/{pers['periods']}）")
        res["persistence"][mode] = pers
        tab_all = cluster_table(df, col, np.ones(n, dtype=bool))
        tab_pass = cluster_table(df, col, screen >= LINE)
        res["tables"][mode] = {"all": tab_all, "pass": tab_pass}
        log("  参考: クラスタごとの成績（全期間。通った行は画面の物差し）")
        log("    クラスタ | 候補 件数（割合）・大きな負け・+10%到達・1取引の平均 | 通った行 件数（割合）・大きな負け・+10%到達・1取引の平均")
        for a, b in zip(tab_all, tab_pass):
            pa = (f"{a['n']:,}件（{a['share']:.1f}%）・{a['loss']:.1f}%・{a['hit']:.1f}%・{a['ret']:+.2f}%" if a["n"] else "0件")
            pb = (f"{b['n']:,}件（{b['share']:.1f}%）・{b['loss']:.1f}%・{b['hit']:.1f}%・{b['ret']:+.2f}%" if b["n"] else "0件")
            log(f"    C{a['cluster']} | {pa} | {pb}")

    # --- 業種で分けた場合（参考。C と同じ測り方）
    log(f"\n■ 参考: 業種（17業種）で分けた場合の「分散の目安」（C と同じ測り方）")
    res["C"]["sector"] = {}
    known = sector != ""
    for name, rows in sets.items():
        r = pair_compare(loss, ret, sector, t, code, month, period, rows & done & known)
        v = judge(r["diff"], r["se"], r["ups"], r["periods"])
        log(pair_line(name, r, v))
        res["C"]["sector"][name] = {"pairs": r, "judge": v}

    # --- ①②③ のまとめ（判定は、これに ④ を足して決める。final_verdict）
    log("\n■ ①②③ がそろったか（① 差が狙いの向き ② 半分を超える期間で同じ向き ③ 差が 2SE を超える）")
    for mode in CM.MODES:
        ja = CM.MODE_JA[mode]
        res["verdict"][mode] = {k: bool(res[part][mode][name]["judge"]["ok"]) for k, (part, name) in VERDICT_CELLS.items()}
        v = res["verdict"][mode]
        log(f"  {ja}: A 注意の印 候補の全部 {_three(v['A_all'])}・通った行 {_three(v['A_pass'])} / "
            f"B 見送りの目安 {_three(v['B_pass'])} / C 分散の目安 {_three(v['C_pass'])}")
    return res


#: 判定する枠（名前 -> 使い方と行）。A は候補の全部と通った行、B・C は通った行
VERDICT_CELLS: Dict[str, Tuple[str, str]] = {"A_all": ("A", "候補の全部"), "A_pass": ("A", "通った行"),
                                             "B_pass": ("B", "通った行"), "C_pass": ("C", "通った行")}


def _three(ok: bool) -> str:
    return "そろった" if ok else "そろわない"


# --------------------------------------------------------------------------- 判定の ④（同じ日の中の入れ替え）

def judged_cells(res: Dict) -> Dict[str, Dict]:
    """
    run の返り値から、比べた枠ごとの大きな負けの差（A・B は印あり − 印なし、C は同じ − 違う）と、①②③ がそろったかを抜き出す。
    枠の名前は "A/both/候補の全部" の形（C には業種で分けた "C/sector/..." も入る）。
    """
    out: Dict[str, Dict] = {}
    for part in ("A", "B"):
        for mode, d in res[part].items():
            for name, x in d.items():
                if name != "picked":
                    out[f"{part}/{mode}/{name}"] = {"diff": x["loss"]["diff"], "ok": bool(x["judge"]["ok"])}
    for mode, d in res["C"].items():
        for name, x in d.items():
            out[f"C/{mode}/{name}"] = {"diff": x["pairs"]["diff"], "ok": bool(x["judge"]["ok"])}
    return out


def permutation_p(real: float, null: Sequence[float]) -> float:
    """
    実際の差 real が、入れ替えた回の差 null の中でどれだけ上か（片側）。p = (1 + real 以上だった回数) / (1 + 回数)。
    入れ替えた回で差が出せなかった回（印が付かない・片方が空で欠測）は「real 以上ではない」と数える。
    real が欠測（実際のデータで比べられない）なら p も欠測。
    """
    if real is None or not np.isfinite(real):
        return float("nan")
    null = np.asarray([np.nan if v is None else v for v in null], dtype=float)
    b = int((np.isfinite(null) & (null >= real)).sum())
    return (1.0 + b) / (1.0 + len(null))


_SHARED: Dict = {}


def _shuffled_cells(seed: int) -> Dict[str, Dict]:
    """成績を同じ日の候補の中で入れ替えて（乱数 seed）、同じ手順（run）を回したときの枠ごとの差。表示は出さない。"""
    with contextlib.redirect_stdout(io.StringIO()):
        res = run(shuffle_outcomes(_SHARED["df"], seed), _SHARED["days"], _SHARED["sector"])
    return judged_cells(res)


def shuffle_test(df: pd.DataFrame, days: np.ndarray, sector: np.ndarray, real: Dict, n: int = SHUFFLES,
                 workers: int = 1) -> Dict[str, Dict]:
    """
    判定の ④。成績を同じ日の候補の中で入れ替える（乱数 0〜n−1）たびに、印を決めるところから同じ手順を回し、実際の差
    （real = run の返り値）が、入れ替えた回の差の中でどこに来るかを枠ごとに出す。入れ替えは同じ日の中だけなので、
    日による違い（地合い）は入れ替えた回にも残る。実際の差がそれを超えていなければ、地図は同じ日の中の銘柄を分けていない。
    返すのは枠ごとの {diff, p, null_n（差が出せた回数）, null_mean, null_q975, null_ok（①②③ がそろった回数）, shuffles}。
    """
    _SHARED.update(df=df, days=days, sector=sector)
    try:
        seeds = list(range(n))
        if workers > 1 and n > 1:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                cells = pool.map(_shuffled_cells, seeds, chunksize=1)
        else:
            cells = [_shuffled_cells(seed) for seed in seeds]
    finally:
        _SHARED.clear()
    out: Dict[str, Dict] = {}
    for key, r in judged_cells(real).items():
        null = np.asarray([np.nan if c[key]["diff"] is None else c[key]["diff"] for c in cells], dtype=float)
        fin = null[np.isfinite(null)]
        out[key] = {"diff": r["diff"], "p": permutation_p(r["diff"], null), "null_n": int(len(fin)),
                    "null_mean": float(fin.mean()) if len(fin) else np.nan,
                    "null_q975": float(np.quantile(fin, 0.975)) if len(fin) else np.nan,
                    "null_ok": int(sum(c[key]["ok"] for c in cells)), "shuffles": int(n)}
    return out


def final_verdict(res: Dict, perm: Dict[str, Dict], line: float = PERM_P) -> Dict[str, Dict[str, Dict]]:
    """
    判定。①②③（res["verdict"]）に ④（perm の p が line 以下 = 実際の差が、同じ日の中で入れ替えた回の差の上位に入る）を足す。
    4つともそろったときだけ ok（「使える」）。
    """
    out: Dict[str, Dict[str, Dict]] = {}
    for mode in CM.MODES:
        out[mode] = {}
        for k, (part, name) in VERDICT_CELLS.items():
            p = perm[f"{part}/{mode}/{name}"]["p"]
            three = bool(res["verdict"][mode][k])
            beyond_day = bool(np.isfinite(p) and p <= line)
            out[mode][k] = {"three": three, "p": p, "beyond_day": beyond_day, "ok": three and beyond_day}
    return out


def report_shuffles(res: Dict, perm: Dict[str, Dict], final: Dict[str, Dict[str, Dict]]) -> None:
    """④ の集計と、判定を表示する。"""
    n = next(iter(perm.values()))["shuffles"] if perm else 0
    log(f"\n■ ④ 同じ日の中の入れ替え {n}回（成績を同じ日の候補の中で入れ替え、印を決めるところから回し直す。大きな負けの差）")
    log("    枠 | 実際の差 | 入れ替えた回の差の平均・上位2.5%の線（差が出せた回数）| p | 入れ替えた回で ①②③ がそろった回数")
    names = dict(CM.MODE_JA)
    names["sector"] = "17業種（参考）"
    for key, r in perm.items():
        part, mode, name = key.split("/")
        diff = "比べられない" if not np.isfinite(r["diff"] if r["diff"] is not None else np.nan) else f"{r['diff']:+.2f}pt"
        null = (f"{r['null_mean']:+.2f}pt・{r['null_q975']:+.2f}pt（{r['null_n']}回）" if r["null_n"] else "差が出せた回なし")
        p = f"{r['p']:.3f}" if np.isfinite(r["p"]) else "—"
        log(f"    {part}・{names[mode]}・{name} | {diff} | {null} | {p} | {r['null_ok']}/{r['shuffles']}")
    log(f"\n■ 判定（厳しめ: ①②③ がそろい、④ p ≤ {PERM_P:g} のときだけ「使える」）")
    word = {True: "使える", False: "裏付けなし"}
    for mode in CM.MODES:
        v = final[mode]
        log(f"  {CM.MODE_JA[mode]}: A 注意の印 候補の全部 {word[v['A_all']['ok']]}・通った行 {word[v['A_pass']['ok']]} / "
            f"B 見送りの目安 {word[v['B_pass']['ok']]} / C 分散の目安 {word[v['C_pass']['ok']]}")
        for k, x in v.items():
            if x["three"] and not x["beyond_day"]:
                log(f"    {k}: ①②③ はそろったが ④ に届かない（その日の地合いで説明できる差と区別できない）")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="実験134: モデルの候補に限って、銘柄クラスタ地図の使い方を測る")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--daily-dir", default=DAILY_DIR, help="全営業日の表の置き場（銘柄ごとの値。公開の場所にしない）")
    ap.add_argument("--snapshot", default=os.path.join(CM.OUT_DIR, "snapshot.parquet"),
                    help="地図の時点の表（cluster_map.py が置いたもの。無ければ作って置く）")
    ap.add_argument("--build-only", action="store_true", help="全営業日の表だけ作って終わる")
    ap.add_argument("--placebo", type=int, default=None, metavar="SEED",
                    help="成績を同じ日の候補の中で入れ替えて回す（物差しの確かめ。①②③ だけを出し、④ は回さない）")
    ap.add_argument("--shuffles", type=int, default=SHUFFLES, help="④ の入れ替えの回数（0 で回さない）")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="④ を並べて回す数")
    ap.add_argument("--out", default=os.path.join(CM.OUT_DIR, "e134.json"), help="集計の書き出し先")
    args = ap.parse_args(argv)

    dates = candidate_dates(args.data_dir)
    stamp(f"候補のある営業日 {len(dates):,}日（{dates[0].date()} 〜 {dates[-1].date()}）")
    snap = load_snapshot(args.snapshot, args.data_dir)
    stamp(f"地図の時点の表 {len(snap):,}行・{snap['Date'].nunique()}時点")
    daily = universe_days(args.data_dir, dates, args.daily_dir)
    stamp(f"全営業日の表 {len(daily):,}行 × {daily.shape[1]}列・{daily['Date'].nunique():,}日")
    if args.build_only:
        return 0

    log("\n■ 0. 確かめ")
    df = load_candidates(args.data_dir)
    bars = LT.load_bars(args.data_dir, start=df["Date"].min() - pd.Timedelta(days=10))
    days = np.sort(bars["Date"].unique()).astype("datetime64[ns]")
    df = attach_outcomes(df, bars)
    del bars
    log(f"  候補（6本の out-of-fold がそろう行）{len(df):,}件・{df['Date'].nunique():,}日。結果が出ている {int(df['done'].sum()):,}件")
    if args.placebo is not None:
        df = shuffle_outcomes(df, args.placebo)
        log(f"  ★ 成績を同じ日の候補の中で入れ替えた（--placebo {args.placebo}。物差しの確かめ）")

    vals = list(CM.COLS) + ["nh_days"] + [c for c in CM.EXTRA_COLS if c not in CM.COLS] + [f"ret_o1_{h}" for h in CM.FWD_HORIZONS]
    on_map = daily["Date"].isin(snap["Date"].unique())
    chk = same_values(daily[on_map], snap[snap["Date"].isin(daily["Date"].unique())], vals)
    log(f"  全営業日の表 と 地図の時点の表: 同じ行 {chk['rows']:,}（{chk['dates']}日）・片方だけの行 {chk['only_a']}/{chk['only_b']}・"
        f"{chk['cols']}列の差の最大（相対）{chk['max_rel']:.2e}・1e-9 を超える値 {chk['n_diff']}・欠測の食い違い {chk['n_nan']}")
    if chk["rows"] == 0 or chk["only_a"] or chk["only_b"] or chk["n_diff"] or chk["n_nan"]:
        raise SystemExit("全営業日の表が地図の時点の表と合わない（cluster_map.py を回し直してから、--daily-dir を消して作り直す）")

    splits = forward_split(df, days)
    if not splits:
        raise SystemExit("前向きの期間が取れない（過去の行が足りない）")
    first = period_start(splits[0]["period"])
    fit = fit_map(snap)
    fit_past = fit_map(snap, before=first)
    stamp("地図の当てはめ（全時点と、最初の前向きの期間より前の時点だけ）")
    labels, dropped = assign_clusters(daily, {"cl": fit, "past": fit_past})
    del daily
    _trim()
    log(f"  地図に載る行 {dropped['kept']:,} / {dropped['rows']:,}（テクニカルの値が少ない {dropped['few_tech']:,}・ファンダの値が少ない {dropped['few_fund']:,}）")
    checks: Dict = {"values": chk, "dropped": dropped, "agree": {}, "past_ari": {}}
    from sklearn.metrics import adjusted_rand_score
    for mode in CM.MODES:
        keys = fit[mode]["keys"].copy()
        keys["fit"] = fit[mode]["labels"]
        m = labels.merge(keys, on=["Code", "Date"], how="inner")
        agree = float((m[f"cl_{mode}"] == m["fit"]).mean() * 100.0) if len(m) else np.nan
        checks["agree"][mode] = {"rows": int(len(m)), "dates": int(m["Date"].nunique()), "agree": agree}
        log(f"  {CM.MODE_JA[mode]}: 地図の時点（{m['Date'].nunique()}日・{len(m):,}行）で、割り当てたクラスタが地図のクラスタと同じ割合 {agree:.2f}%")
    n_rows = len(df)
    df = df.merge(labels, on=["Code", "Date"], how="left")
    if len(df) != n_rows:
        raise SystemExit("クラスタを付けたら候補の行が増えた（全営業日の表の Code・Date が重なっている）")
    period, _ = forward_rows(len(df), splits)
    for mode in CM.MODES:
        m = (period != "") & df[f"cl_{mode}"].notna().to_numpy()
        ari = float(adjusted_rand_score(df.loc[m, f"cl_{mode}"].astype(int), df.loc[m, f"past_{mode}"].astype(int)))
        checks["past_ari"][mode] = {"rows": int(m.sum()), "ari": ari}
        log(f"  {CM.MODE_JA[mode]}: {first.date()} より前の時点だけで当てはめ直した地図との一致度（調整ランド指数。前向きの期間の候補 {int(m.sum()):,}件）{ari:.3f}")
    stay = stay_share(labels, days)
    for mode in CM.MODES:
        log(f"  {CM.MODE_JA[mode]}: 全銘柄で {HOLD}営業日後も同じクラスタに居る割合 {stay[mode]['stay']:.1f}%（{stay[mode]['rows']:,}行）")
    checks["stay"] = stay
    del labels
    _trim()

    sector = sectors_at(df[["Code", "Date"]], args.data_dir)
    log(f"  業種（17業種）が分かる候補 {int((sector != '').sum()):,} / {len(df):,}")
    res = run(df, days, sector)
    if args.placebo is None and args.shuffles > 0:
        stamp(f"④ 同じ日の中の入れ替え {args.shuffles}回を回す（{args.workers}並列）")
        perm = shuffle_test(df, days, sector, res, args.shuffles, args.workers)
        res["shuffle"] = perm
        res["final"] = final_verdict(res, perm)
        report_shuffles(res, perm, res["final"])
    else:
        log("\n  （④ は回していない。判定は出さない）")
    res["checks"] = checks
    res["placebo"] = args.placebo
    res["decided"] = {"loss": LOSS, "line": LINE, "near": NEAR, "target": TARGET, "hold": HOLD, "z": Z,
                      "flag_min_n": FLAG_MIN_N, "skip_min_n": SKIP_MIN_N, "pair_window": PAIR_WINDOW,
                      "min_train_rows": MIN_TRAIN_ROWS, "period_months": PERIOD_MONTHS,
                      "shuffles": args.shuffles, "perm_p": PERM_P}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(_plain(res), fh, ensure_ascii=False, indent=1)
    stamp(f"集計を書いた: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
