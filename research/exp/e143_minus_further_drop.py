#!/usr/bin/env python3
"""
実験143: 含み損で引けた日に、「この先さらに 10% 以上下げる」日を、買ってからの日足で更新した荒さ（ベイズ推定）は、
買う前の荒さより見分けているか（リスク管理の物差し。売る規則は置かない。平均の損益では比べない。検証だけ。本番の売りの
ルール・買いの規則・モデル・画面は変えない）。

経緯（docs/MODEL_ADOPTION_RULES.md §115-1・§115-2・§116）
  実験141・142 で、含み益で引けた日（プラスの場面）の警告（式）は確かめた。ただし、大負けで終わった取引の半分ほど（候補の全部・
  選定日 2021年5月〜2023年6月では 583件のうち 308件）は、含み益で引けた日が 1日も無く、その警告の外にある。運用者の選択
  （2026-12-10、§115-2「含み損の日も調べる」）で、含み損で引けた日を調べる。今までの物差し（最終損益 −10% 以下）は、
  含み損の日では含み損の深さだけで順位の当たり具合が 83〜84% になり、両方の期間で参考の数としてもう見ている。そこで、
  まだ見ていない物差しを置く。
  運用者の選択（2026-12-10、AskUserQuestion。§116）
    見分けたいこと  この先さらに 10% 下げるか（その日の終値から、今の売り方で売る日の値までに、さらに 10% 以上下げる）
    主役の点        日足で更新した荒さ × √残りの日数（相手は 買う前の荒さ × √残りの日数。誤差の 2倍を超えて当たれば「当たる」）
    判定の対象      候補の全部
    判定の期間      選定日 2021年5月〜2026年10月の全部（前の期間・後の期間の数も並べる）

台本を作る段で決めたこと（その物差しの数を見る前。運用者には聞いていない。§116 に同じことを書いた）

取引の約束・場面（実験141・142 と同じ）
  選定日（0日目）の翌営業日（1日目）の寄りで買う。+10% の指値は毎日置き、高値が届いた日に +10% ちょうどで売れる。届かなければ
  20日目の終値で売る。
  含み損の場面【判定】  k日目（1〜19）の引けで、まだ指値に届いておらず、終値の含み益が 0% 以下
  まだ一度も含み益で引けていない含み損の場面（参考）  上のうち、1〜k日目に含み益で引けた日が無いもの

この先さらに下げる（判定の物差し）
  k日目の終値から、今の売り方で売る日の値（指値に届けば 買値 × 1.10、届かなければ 20日目の終値）までの値動きが −10% 以下。
  含み損の場面で、その後に指値に届いた取引は「さらに下げる」にならない（参考: −5% 以下・−15% 以下）

点（どれも、高いほど「危ない」。k日目の引けまでの値だけで決まる）
  upd   【主役】 日足で更新した荒さ × √(20 − k)
                 更新した荒さ = √{（買う前の 2乗の和 + 買ってからの k本の 2乗の和）÷（買う前の本数 + k）}
                 （日足の値動きを平均 0 の正規分布と置いたときの、幅（分散）のベイズ推定。事前分布は、買う前の本数ぶんの重さを持つ
                 逆ガンマ分布で、その中心は買う前の 2乗の平均。返すのは分散の事後の平均の平方根。買う前の 1本と、買ってからの
                 1本を同じ重さで数える）
  pre   【相手】 買う前の荒さ × √(20 − k)。買う前の荒さ = √（買う前の 2乗の平均）（主役で k = 0 のとき。更新しない）
  rough （読み）実験141・142 の荒さ ŝ（四分位の幅 ÷ 2）× √(20 − k)
  depth （読み）含み損の深さ（−終値の含み益）
  days  （読み）残りの日数（20 − k）
  post  （参考）買ってからの k本だけの荒さ × √(20 − k)（事前の見込みを使わない）
  upd20 （参考）事前の重さを 20本にして更新した荒さ × √(20 − k)
  買う前の 2乗: 選定日の終値までの 60本の日足の値動き（終値の対数の差）の 2乗（ŝ と同じ窓・同じ日足。40本に満たなければ外す。
  2乗の平均の平方根の下限は ŝ と同じ 0.0025）。買ってからの値動き: j日目の終値 ÷（j − 1）日目の終値 の対数（1日目は選定日の
  終値から）

対象（どれも、ŝ と買う前の 2乗の平均の測れた取引）
  候補の全部【判定】  前の期間（実験142 のその期間。選定日が実験141 の前向きの期間の最初の月より前）と、後の期間（実験141 の
                      前向きの期間）の取引の全部
  惜しい帯以上（参考） 前の期間は実験142 と同じ、後の期間は実験141 と同じ取引

判定（候補の全部・含み損の場面で）
  a  さらに 10% 以上下げた場面のある取引が 30件以上（満たなければ「判定できない」）
  b  順位の当たり具合の差（更新した荒さ − 買う前の荒さ）が、標準誤差の 2倍を超えて正 → 「買う前の荒さより当たる」。2倍を
     超えて負 → 「買う前の荒さに負ける」。どちらでもなければ「買う前の荒さより当たるとは言えない」
  順位の当たり具合と標準誤差は実験141・142 と同じ（選定日の月を単位にした式と、月のブロックのブートストラップ 2,000回の
  大きいほう。引き直しの種は 143）

先に決めた読み方（§116 に同じことを書いた）
  1. 結論は判定で書く
  2. 更新した荒さ − 四分位の荒さ・− 含み損の深さ・− 残りの日数 が、標準誤差の 2倍を超えて正でなければ、そう書く
  3. 「当たる」でも、警告を場面の 1割・4件に1件に置いたときの「捕まえた割合」の差（更新した荒さ − 買う前の荒さ）が、どちらも
     正でなければ、「警告を出す側では差が見えない」と書く
  4. 警告の出た場面のうち「さらに 10% 以上下げた割合」「待てば +10% に届いた割合」「その日の終値より上で終わった割合」を必ず
     並べる
  5. 含み益の帯 × 日の帯をそろえた、更新した荒さの順位の当たり具合が、50% を標準誤差の 2倍を超えて上回らなければ、「含み損の
     深さと残りの日数で分かること以上は、見分けていない」と書く
  6. 前の期間・後の期間で、更新した荒さ − 買う前の荒さ の向きが違えば、半年の期間ごとに上回る期間が比べられる期間の半分に
     満たなければ、取引の単位（含み損で引けた最初の日の点）の向きが違えば、そう書く
  7. 事前の見込みを使わない荒さ・事前の重さ 20本の更新（参考）の数で、更新の重さの読みを書くときは「結果を見た後の読み」とする
  8. 「当たるとは言えない」は「更新に効き目が無い」ではない。見つけられる差の大きさは、物差しの確かめで示す
  9. 参考の数で 2倍を超えるものがあっても、判定は変えない
  10. 「当たる」が出ても、本番の売り方は変えない。売る決まりも作らない。画面に出すかは、結果の後に運用者に聞く

確かめ（本番の成績を見る前に回す。どれも、実データの「この先さらに下げたか」は使わない）
  --selfcheck   部品の確かめ（小さい作りものの世界と、作りものの日足。実データは読まない）
  --ruler N     物差しの確かめ（候補の全部の件数・選定日の範囲に合わせた作りものの世界 3つを N 回ずつ。値動きの作りは実験142 の
                物差しの世界と同じで、買う前の 60本の日足も作る。1つ目は取引どうしが独立、2つ目は市場全体の日々の動きと、同じ月の
                取引に共通の向き・幅のぶれがある世界、3つ目は月の偏りがもっと強い世界（参考）。実データは読まない）
                線（1つ目と 2つ目の世界）: 標準誤差の平均が、世界ごとの散らばりの 0.9倍以上（更新した荒さ − 買う前の荒さ・
                同じ良さの点どうし）。同じ良さの点どうしで「2倍を超える」割合が 10% 以下。満たさなければ、実データは回さず、
                運用者に聞く
  --check-only  件数だけ（その後の結果は出さない）
  （引数なし）  本番。実データの成績を出すのは 1回だけ（集計が既にあれば回さない）

  python3 research/exp/e143_minus_further_drop.py --selfcheck
  python3 research/exp/e143_minus_further_drop.py --ruler 200
  python3 research/exp/e143_minus_further_drop.py --check-only
  python3 research/exp/e143_minus_further_drop.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e134_cluster_candidates as E134  # noqa: E402
import e135_cluster_exit as E135  # noqa: E402
import e136_bayes_after_reach as E  # noqa: E402
import e137_shape_after_reach as E7  # noqa: E402
import e138_exit_before_reach as E8  # noqa: E402
import e141_big_loss_risk as E1  # noqa: E402
import e142_formula_early as E2  # noqa: E402

# --------------------------------------------------------------------------- 決めたこと
HOLD = E1.HOLD
LIMIT = E1.LIMIT
#: この先さらに下げる線（%。k日目の終値から、今の売り方で売る日の値まで。以下）。最初が判定に使う線。ほかは参考
DROP = -10.0
DROPS: Tuple[Tuple[str, float], ...] = (("drop10", -10.0), ("drop5", -5.0), ("drop15", -15.0))
DROP_JA: Dict[str, str] = {"drop10": "さらに 10% 以上下げる", "drop5": "さらに 5% 以上下げる", "drop15": "さらに 15% 以上下げる"}
#: 対象（判定 = 候補の全部。運用者の選択）・期間の名前
SET_ALL, SET_NEAR = E135.SET_ALL, E135.SET_NEAR
JUDGED = SET_ALL
PERIODS: Tuple[str, str] = ("前の期間", "後の期間")
PERIOD_JA: Dict[str, str] = {"前の期間": "前の期間（選定日 2021年5月〜2023年6月）", "後の期間": "後の期間（選定日 2023年7月〜2026年10月）"}
#: 点（最初が判定する点。高いほど危ない）・判定の相手・読みの相手・参考
SCORES: Tuple[Tuple[str, str], ...] = (
    ("upd", "日足で更新した荒さ × √残りの日数"), ("pre", "買う前の荒さ × √残りの日数"),
    ("rough", "四分位の荒さ（実験141・142）× √残りの日数"), ("depth", "含み損の深さ"), ("days", "残りの日数が多い順"),
    ("post", "買ってからの日足だけの荒さ × √残りの日数"), ("upd20", "事前の重さ 20本で更新した荒さ × √残りの日数"))
SCORE_JA: Dict[str, str] = dict(SCORES)
MAIN = "upd"
RIVAL = "pre"
READS: Tuple[str, ...] = ("rough", "depth", "days")
REFS: Tuple[str, ...] = ("post", "upd20")
#: 事前の重さ（参考の更新。主役は買う前の本数）
PRIOR_REF = 20
#: 買う前の窓（ŝ と同じ）
SCALE_BARS, SCALE_MIN, SCALE_FLOOR = E8.SCALE_BARS, E8.SCALE_MIN, E8.SCALE_FLOOR
#: 警告の数（場面の何割に警告を出すか。参考の例）と、警告の出た取引を数え上げる点
SHARES: Tuple[float, ...] = E1.SHARES
WARN_SHARES: Tuple[float, ...] = (0.10, 0.25)
WARN_SCORES: Tuple[str, ...] = ("upd", "pre", "depth")
#: 判定の線
Z = E1.Z                       # 2倍
MIN_EVENTS = E1.MIN_EVENTS     # 判定 a（さらに下げた場面のある取引の数）
N_BOOT = 2000
BOOT_SEED = 143
TEXTS: Dict[str, str] = {"win": "買う前の荒さより当たる", "lose": "買う前の荒さに負ける",
                         "none": "買う前の荒さより当たるとは言えない"}

#: 物差しの確かめの世界。件数・選定日の範囲は、候補の全部に合わせた（件数は実験142 の件数だけの確かめで数えた、両方の期間の
#: 取引 16,621件から ŝ の測れない 14件を外した数。その後の結果は見ていない）。値動きの作りは実験142 の物差しの世界と同じ
WORLD_N = 16607
WORLD_START, WORLD_END = "2021-05-06", "2026-10-30"
WORLD_SPLIT = "2023-07"
WORLD_NEAR = 0.07
RULER_WORLDS: Tuple[Tuple[str, Dict], ...] = E2.RULER_WORLDS
RULER_LINE_WORLDS: Tuple[int, ...] = (0, 1)
RULER_BOOT = 400
RULER_SEED = 1_430_000
RULER_SCORES: Tuple[str, ...] = ("upd", "pre", "rough", "depth", "days")
RULER_SE_RATIO = E1.RULER_SE_RATIO
RULER_FALSE = E1.RULER_FALSE

DATA_DIR = E135.DATA_DIR
log = E.log
stamp = E.stamp
_num = E8._num
_pct = E1._pct
_auc = E1._auc
_pt = E1._pt
half_year = E2.half_year
month_name = E2.month_name


# --------------------------------------------------------------------------- 買う前の 2乗の平均

def rms_at(keys: pd.DataFrame, bars: pd.DataFrame, n_bars: int = SCALE_BARS, min_bars: int = SCALE_MIN,
           floor: float = SCALE_FLOOR) -> Tuple[np.ndarray, np.ndarray]:
    """
    取引（Code・Date = 選定日）ごとの、選定日の終値までの直近 n_bars 本の日足の値動き（終値の対数の差）の 2乗の平均の平方根
    （下限 floor）と、使った本数。ŝ（実験138 の scale_at）と同じ窓・同じ日足。値の付いた足が min_bars 本に満たない取引・
    選定日の日足が無い取引は NaN（本数 0）。選定日より後の値は使わない。
    """
    code = keys["Code"].astype(str).to_numpy()
    want = pd.to_datetime(keys["Date"]).to_numpy().astype("datetime64[ns]")
    out = np.full(len(keys), np.nan)
    cnt = np.zeros(len(keys), dtype=np.int64)
    by_code = pd.Series(np.arange(len(keys))).groupby(code).indices
    b = bars.loc[bars["Code"].astype(str).isin(set(code)), ["Code", "Date", "AdjC"]].sort_values(["Code", "Date"])
    for c, g in b.groupby("Code", sort=False):
        rows = by_code.get(str(c))
        if rows is None:
            continue
        dates = g["Date"].to_numpy(dtype="datetime64[ns]")
        close = g["AdjC"].to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            lc = np.where(close > 0, np.log(np.where(close > 0, close, 1.0)), np.nan)
        pos = np.searchsorted(dates, want[rows])
        for r, i in zip(rows, pos):
            if i >= len(dates) or dates[i] != want[r]:
                continue
            lr = np.diff(lc[max(0, i - n_bars):i + 1])
            lr = lr[np.isfinite(lr)]
            if len(lr) >= min_bars:
                out[r] = float(np.sqrt(np.mean(lr ** 2)))
                cnt[r] = len(lr)
    return np.where(np.isfinite(out), np.maximum(out, floor), np.nan), cnt


# --------------------------------------------------------------------------- 対象・期間

def all_sets(T, plan: List[Dict], sets: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
    """
    対象（取引の真偽）と、取引ごとの期間の名前（前の期間・後の期間・どちらでもない ""）。
      候補の全部   前の期間（実験142 のその期間）∪ 後の期間（実験141 の前向きの期間の取引 = 期間の評価の取引）
      惜しい帯以上 前の期間は実験142 と同じ（最初の前向きの期間の「過去の同じ対象の取引」）、後の期間は実験141 と同じ
    """
    early, split = E2.early_split(T)
    later = np.zeros(len(T), dtype=bool)
    for sp in plan:
        later[np.asarray(sp["eval"], dtype=np.int64)] = True
    if (early & later).any():
        raise ValueError("前の期間と後の期間に同じ取引がある")
    es = E2.early_sets(T, plan)
    near = es[SET_NEAR] | (np.asarray(sets[SET_NEAR], dtype=bool) & later)
    per = np.where(early, PERIODS[0], np.where(later, PERIODS[1], "")).astype(object)
    split = dict(split, later_period=int(later.sum()), later_is_forward=bool(np.array_equal(later, np.asarray(T.period) != "")))
    return {SET_ALL: early | later, SET_NEAR: near}, per, split


# --------------------------------------------------------------------------- 点

def post_sq(T) -> np.ndarray:
    """買ってからの値動きの 2乗の累積和（(行, HOLD − 1)。列 k − 1 = 1〜k日目の（log j日目の終値 ÷ (j − 1)日目の終値）² の和）。"""
    r = np.diff(np.log(np.asarray(T.C, dtype=float)), axis=1)[:, :HOLD - 1]
    return np.cumsum(r ** 2, axis=1)


def updated(rms: np.ndarray, npre: np.ndarray, sq: np.ndarray, weight: Optional[float] = None) -> np.ndarray:
    """
    更新した荒さ（(行, HOLD − 1)）: √{（重さ × 買う前の 2乗の平均 + 買ってからの k本の 2乗の和）÷（重さ + k）}。
    重さ = None なら買う前の本数（主役）。平均 0 の正規分布の分散に、重さぶんの逆ガンマの事前分布を置いたときの、事後の平均の平方根。
    """
    k = np.arange(1, HOLD, dtype=float)[None, :]
    rms = np.asarray(rms, dtype=float)
    w = (np.asarray(npre, dtype=float) if weight is None else np.full(len(rms), float(weight)))[:, None]
    return np.sqrt((w * rms[:, None] ** 2 + np.asarray(sq, dtype=float)) / (w + k))


def score_tables(T, rms: np.ndarray, npre: np.ndarray) -> Dict[str, np.ndarray]:
    """点の表（名前 → (行, HOLD − 1)。高いほど危ない）。どれも k日目の引けまでの値だけで決まる。"""
    left = np.sqrt((HOLD - np.arange(1, HOLD)).astype(float))[None, :]
    k = np.arange(1, HOLD, dtype=float)[None, :]
    sq = post_sq(T)
    shape = sq.shape
    rms = np.asarray(rms, dtype=float)
    s = np.asarray(T.s, dtype=float)
    return {"upd": updated(rms, npre, sq) * left,
            "pre": np.broadcast_to(rms[:, None] * left, shape).copy(),
            "rough": np.broadcast_to(s[:, None] * left, shape).copy(),
            "depth": -np.asarray(T.gain, dtype=float),
            "days": np.broadcast_to((HOLD - k).astype(float), shape).copy(),
            "post": np.sqrt(sq / k) * left,
            "upd20": updated(rms, npre, sq, PRIOR_REF) * left}


# --------------------------------------------------------------------------- 答え

def end_move(T) -> np.ndarray:
    """k日目の終値から、今の売り方で売る日の値までの対数の値動き（(行, HOLD − 1)）。売る日の値 = 買値 ×（1 + 今の売り方の損益）。"""
    end = np.log1p(np.asarray(T.R, dtype=float)[:, 0] / 100.0)
    return end[:, None] - np.asarray(T.x, dtype=float)


def drop_of(T, drop: float = DROP) -> np.ndarray:
    """場面ごとの答え（(行, HOLD − 1)）: k日目の終値から、売る日の値までの値動きが drop% 以下（この先さらに下げた）。"""
    return end_move(T) <= np.log1p(drop / 100.0)


def recover_of(T) -> np.ndarray:
    """場面ごとの: 売る日の値が k日目の終値より上（その日の終値より上で終わった）。"""
    return end_move(T) > 0.0


def never_plus_table(T) -> np.ndarray:
    """まだ一度も含み益で引けていない含み損の場面: 含み損の場面のうち、1〜k日目に含み益で引けた日が無いもの。"""
    plus = E1.plus_table(T)
    return E1.minus_table(T) & (np.cumsum(plus, axis=1) == 0)


# --------------------------------------------------------------------------- 集計

def scene_block(T, rows: np.ndarray, scene: np.ndarray, scores: Dict[str, np.ndarray], drop: float = DROP,
                shares: Sequence[float] = SHARES, reps: int = N_BOOT, seed: int = BOOT_SEED) -> Dict:
    """
    rows の取引の scene の場面で、実験141 の risk_block を回す（場面の単位。答え = この先さらに drop% 下げた。差は 主役 − 相手。
    期間は半年ごと）。警告の出た場面のうち「その日の終値より上で終わった割合」と、場面全体の割合を足す。
    """
    m = np.asarray(scene, dtype=bool) & np.asarray(rows, dtype=bool)[:, None]
    i, j = np.nonzero(m)
    y = drop_of(T, drop)[i, j]
    sc = {name: np.asarray(v, dtype=float)[i, j] for name, v in scores.items()}
    b = E1.risk_block(sc, y, T.month[i], i, T.hit_day[i] <= HOLD, T.R[i, 0], E1.gain_band(T.gain[i, j]), E8.band_of(j + 1),
                      shares, reps, seed, main=MAIN, period=half_year(T.month[i]))
    return _with_recover(b, sc, recover_of(T)[i, j], T.hit_day[i] <= HOLD, T.R[i, 0])


def _with_recover(b: Dict, sc: Dict[str, np.ndarray], rec: np.ndarray, reach: np.ndarray, wait: np.ndarray) -> Dict:
    """集計 b に、場面全体の割合（その日の終値より上で終わった・待てば届いた・損で終わった）と、警告の出た場面のうち
    「その日の終値より上で終わった割合」を足す。"""
    n = len(rec)
    b["base"] = {"recover": float(rec.mean() * 100.0) if n else float("nan"),
                 "reach": float(np.mean(reach) * 100.0) if n else float("nan"),
                 "lose": float((np.asarray(wait) < 0).mean() * 100.0) if n else float("nan")}
    for key, by in b.get("cap", {}).items():
        for name in by:
            f = E1.flags_top(sc[name], float(key))
            tot = float(f.sum())
            by[name]["recover"] = float((f * rec).sum() / tot * 100.0) if tot > 0 else float("nan")
    return b


def trade_block(T, rows: np.ndarray, scene: np.ndarray, scores: Dict[str, np.ndarray], drop: float = DROP,
                shares: Sequence[float] = SHARES, reps: int = N_BOOT, seed: int = BOOT_SEED) -> Dict:
    """取引の単位の読み: rows の取引のうち scene の場面のある取引を、最初の場面の点と、その日からの答えで比べる（1取引 1回）。"""
    scene = np.asarray(scene, dtype=bool)
    idx = np.flatnonzero(np.asarray(rows, dtype=bool) & scene.any(axis=1))
    k1 = E8.first_day(scene[idx])
    sc = {name: np.asarray(v, dtype=float)[idx, k1 - 1] for name, v in scores.items()}
    y = drop_of(T, drop)[idx, k1 - 1]
    b = E1.risk_block(sc, y, T.month[idx], idx, T.hit_day[idx] <= HOLD, T.R[idx, 0], E1.gain_band(T.gain[idx, k1 - 1]),
                      E8.band_of(k1), shares, reps, seed, main=MAIN, period=half_year(T.month[idx]))
    return _with_recover(b, sc, recover_of(T)[idx, k1 - 1], T.hit_day[idx] <= HOLD, T.R[idx, 0])


def warn_trades(T, rows: np.ndarray, scene: np.ndarray, score: np.ndarray, share: float, drop: float = DROP) -> Dict:
    """
    警告の出た取引の数え上げ（参考。平均は出さない）。rows の取引の scene の場面の share の割合に、点の高い順に警告を出したとき、
      trades = 場面のある取引、warned = 警告が 1日でも出た取引、events = さらに drop% 下げた場面のある取引、caught = そのうち、
      さらに下げた場面のどれかに警告の出た取引、
      最初に警告の出た日からの行方（警告の出た取引）: first_drop = その日からさらに下げた、first_reach = その後 +10% に届いた、
      first_recover = その日の終値より上で終わった、first_other = どれでもない、
      big・big_warned = 最終損益が −10% 以下の取引と、そのうち警告の出た取引（見たことのある物差し。数え上げだけ）、
      first_day = 最初に警告の出た日の帯ごとの件数
    線をまたぐ同じ点の組は、按分した警告が 0 より大きければ「出た」に数える。
    """
    scene = np.asarray(scene, dtype=bool)
    m = scene & np.asarray(rows, dtype=bool)[:, None]
    i, j = np.nonzero(m)
    f = np.zeros(m.shape)
    f[i, j] = E1.flags_top(np.asarray(score, dtype=float)[i, j], share)
    idx = np.flatnonzero(m.any(axis=1))
    w = f[idx] > 0
    warned = w.any(axis=1)
    dr = drop_of(T, drop)[idx] & m[idx]
    events = dr.any(axis=1)
    caught = (dr & w).any(axis=1)
    k1 = E8.first_day(w)
    wi = np.flatnonzero(warned)
    kk = k1[wi] - 1
    d1 = drop_of(T, drop)[idx[wi], kk]
    rc1 = recover_of(T)[idx[wi], kk]
    rh1 = T.hit_day[idx[wi]] <= HOLD
    big = E1.event_of(T)[idx]
    return {"trades": int(len(idx)), "warned": int(warned.sum()), "events": int(events.sum()), "caught": int(caught.sum()),
            "first_drop": int(d1.sum()), "first_reach": int(rh1.sum()), "first_recover": int((rc1 & ~rh1).sum()),
            "first_other": int((~d1 & ~rc1 & ~rh1).sum()), "big": int(big.sum()), "big_warned": int((big & warned).sum()),
            "first_day": np.bincount(E8.band_of(k1[wi]), minlength=len(E1.DAY_BANDS)).tolist() if len(wi)
            else [0] * len(E1.DAY_BANDS)}


def event_counts(T, rows: np.ndarray, drop: float = DROP) -> Dict:
    """取引の数え上げ: 対象の取引・含み損の場面のある取引・さらに drop% 下げた場面のある取引・最終損益 −10% 以下の取引（含み益で
    引けた日のある / 無い）・指値に届いた取引。"""
    rows = np.asarray(rows, dtype=bool)
    minus, plus = E1.minus_table(T), E1.plus_table(T)
    has_m, has_p = minus.any(axis=1), plus.any(axis=1)
    ev = (drop_of(T, drop) & minus).any(axis=1)
    big = E1.event_of(T)
    return {"rows": int(rows.sum()), "with_minus": int((rows & has_m).sum()), "events": int((rows & ev).sum()),
            "minus_scenes": int(minus[rows].sum()), "event_scenes": int((drop_of(T, drop) & minus)[rows].sum()),
            "big": int((rows & big).sum()), "big_with_plus": int((rows & big & has_p).sum()),
            "big_without_plus": int((rows & big & ~has_p).sum()), "reach": int((rows & (T.hit_day <= HOLD)).sum())}


def judge(block: Dict, rival: str = RIVAL, z: float = Z, min_events: int = MIN_EVENTS) -> Dict:
    """
    判定（候補の全部・含み損の場面の集計 block に当てる）。a = さらに下げた場面のある取引が min_events 件以上、b = 順位の当たり具合
    の差（更新した荒さ − 買う前の荒さ）が z × SE を超えて正なら「当たる」、z × SE を超えて負なら「負ける」、どちらでもなければ
    「当たるとは言えない」。a を外せば「判定できない」。ちょうど z 倍は超えたと数えない。
    """
    enough = bool(block.get("event_trades", 0) >= min_events and block.get("diff"))
    zz = float(block["diff"][rival]["z"]) if enough else float("nan")
    win = bool(np.isfinite(zz) and zz > z)
    lose = bool(np.isfinite(zz) and zz < -z)
    if not enough:
        text = f"判定できない（さらに下げた場面のある取引が {min_events}件に満たない）"
    elif win:
        text = TEXTS["win"]
    elif lose:
        text = TEXTS["lose"]
    else:
        text = TEXTS["none"]
    return {"enough": enough, "z": zz, "win": win, "lose": lose, "ok": bool(enough and win), "text": text}


def count_sets(T, sets: Dict[str, np.ndarray], per: np.ndarray, rms: np.ndarray) -> Dict:
    """件数（その後の結果は使わない）。対象ごとの取引・場面の種類ごとの場面と取引・期間ごと・半年の期間ごと・含み益の帯ごとの場面。"""
    ok = np.isfinite(np.asarray(T.s, dtype=float)) & np.isfinite(np.asarray(rms, dtype=float))
    kinds = {"minus": E1.minus_table(T), "never": never_plus_table(T), "plus": E1.plus_table(T)}
    gb = E1.gain_band(T.gain)
    hy = half_year(T.month)
    out: Dict = {}
    for name, m in sets.items():
        m = np.asarray(m, dtype=bool)
        mm = m & ok
        c: Dict = {"rows": int(m.sum()), "no_scale": int((m & ~ok).sum()), "used": int(mm.sum()),
                   "months": int(len(np.unique(np.asarray(T.month)[mm]))),
                   "first": month_name(int(np.asarray(T.month)[mm].min())) if mm.any() else "",
                   "last": month_name(int(np.asarray(T.month)[mm].max())) if mm.any() else ""}
        for kind, sc in kinds.items():
            c[kind] = {"trades": int((mm & sc.any(axis=1)).sum()), "scenes": int(sc[mm].sum()),
                       "bands": [int((sc[mm] & (gb[mm] == a)).sum()) for a in range(E1.N_BANDS)]}
        c["periods"] = [{"period": p, "trades": int((mm & (per == p)).sum()),
                         "minus_trades": int((mm & (per == p) & kinds["minus"].any(axis=1)).sum()),
                         "minus_scenes": int(kinds["minus"][mm & (per == p)].sum())} for p in PERIODS]
        c["half"] = [{"period": p, "trades": int((mm & (hy == p)).sum()),
                      "minus_trades": int((mm & (hy == p) & kinds["minus"].any(axis=1)).sum()),
                      "minus_scenes": int(kinds["minus"][mm & (hy == p)].sum())} for p in sorted(set(hy[mm].tolist()))]
        out[name] = c
    return out


def run(T, sets: Dict[str, np.ndarray], per: np.ndarray, rms: np.ndarray, npre: np.ndarray, reps: int = N_BOOT,
        boot_seed: int = BOOT_SEED, note: Callable[[str], None] = E._quiet) -> Dict:
    """一通り（その後の結果を使う）。sets = 対象の名前 → 取引の真偽。ŝ・買う前の 2乗の平均の測れない取引は、ここで外す。"""
    ok = np.isfinite(np.asarray(T.s, dtype=float)) & np.isfinite(np.asarray(rms, dtype=float))
    S = {name: np.asarray(m, dtype=bool) & ok for name, m in sets.items()}
    minus, never = E1.minus_table(T), never_plus_table(T)
    sc = score_tables(T, rms, npre)
    res: Dict = {
        "decided": {"judged": JUDGED, "main": MAIN, "rival": RIVAL, "reads": list(READS), "refs": list(REFS),
                    "scores": dict(SCORES), "drop": DROP, "drops": {k: v for k, v in DROPS}, "shares": list(SHARES),
                    "warn_shares": list(WARN_SHARES), "z": Z, "min_events": MIN_EVENTS, "boot": reps, "boot_seed": boot_seed,
                    "limit": LIMIT, "hold": HOLD, "prior_ref": PRIOR_REF, "scale_bars": SCALE_BARS, "scale_min": SCALE_MIN},
        "counts": count_sets(T, sets, per, rms),
        "events": {name: event_counts(T, m) for name, m in S.items()},
        "scene": {}, "trade": {}, "warn": {}, "judge": {}, "periods": {}, "others": {},
    }
    for name, rows in S.items():
        res["scene"][name] = {"minus": scene_block(T, rows, minus, sc, DROP, SHARES, reps, boot_seed),
                              "never": scene_block(T, rows, never, sc, DROP, SHARES, reps, boot_seed)}
        res["trade"][name] = trade_block(T, rows, minus, sc, DROP, SHARES, reps, boot_seed)
        res["warn"][name] = {f"{share:g}": {s: warn_trades(T, rows, minus, sc[s], share) for s in WARN_SCORES}
                             for share in WARN_SHARES}
        res["judge"][name] = judge(res["scene"][name]["minus"])
        note(f"{name}: 集計した")
    for p in PERIODS:
        res["periods"][p] = scene_block(T, S[JUDGED] & (np.asarray(per) == p), minus, sc, DROP, SHARES, reps, boot_seed)
    note("期間ごと: 集計した")
    for key, d in DROPS[1:]:
        res["others"][key] = {"drop": d, "scene": scene_block(T, S[JUDGED], minus, sc, d, SHARES, reps, boot_seed)}
    blk = res["scene"][JUDGED]["minus"]
    v = dict(res["judge"][JUDGED])
    d = blk.get("diff", {})
    v["reads"] = {r: bool(r in d and np.isfinite(d[r]["z"]) and d[r]["z"] > Z) for r in READS}
    cd = blk.get("cap_diff", {})
    v["top"] = bool(all(k in cd and RIVAL in cd[k] and cd[k][RIVAL]["diff"] > 0 for k in ("0.1", "0.25")))
    wi = blk.get("within", {})
    v["within"] = {kind: bool(wi.get(kind) and np.isfinite(wi[kind][MAIN]["z"]) and wi[kind][MAIN]["z"] > Z)
                   for kind in ("gain", "cell")}
    pd_ = {p: res["periods"][p].get("diff", {}).get(RIVAL) for p in PERIODS}
    v["periods_same_sign"] = (bool(np.sign(pd_[PERIODS[0]]["diff"]) == np.sign(pd_[PERIODS[1]]["diff"]))
                              if all(pd_.values()) else None)
    tb = res["trade"][JUDGED]
    v["trade_same_sign"] = (bool(np.sign(tb["diff"][RIVAL]["diff"]) == np.sign(d[RIVAL]["diff"]))
                            if tb.get("diff") and d else None)
    ups = blk.get("period_ups", {}).get(RIVAL)
    v["half_years"] = ups
    v["half_years_half"] = bool(ups is not None and ups[1] > 0 and 2 * ups[0] >= ups[1])
    res["verdict"] = v
    return res


# --------------------------------------------------------------------------- 表示

def _diff_text(d: Dict) -> str:
    return f"{_pt(d['diff'])}（標準誤差 {_pt(d['se']).lstrip('+')}・{_num(d['z'])}倍）"


def _report_block(title: str, b: Dict, full: bool = True) -> None:
    log(f"\n  ● {title}: 場面 {b['n']:,}個（取引 {b['trades']:,}件）・さらに下げた場面 {b['events']:,}個（取引 {b['event_trades']:,}件）・"
        f"場面のうち {_pct(b['rate'])}")
    if not b["auc"]:
        log("      （さらに下げた場面か、そうでない場面が無いので、比べられない）")
        return
    if "base" in b:
        log(f"      場面全体: その日の終値より上で終わった {_pct(b['base']['recover'])}・待てば届いた {_pct(b['base']['reach'])}・"
            f"損で終わった {_pct(b['base']['lose'])}")
    log("      順位の当たり具合（50% = でたらめ）: " + " / ".join(
        f"{SCORE_JA[s]} {_auc(a['auc'])}（±{_pt(a['se']).lstrip('+')}）" for s, a in b["auc"].items()))
    log("      差（更新した荒さ − 相手）: " + " / ".join(
        f"{SCORE_JA[r]} {_diff_text(d)}{'【判定】' if r == RIVAL else ''}" for r, d in b["diff"].items()))
    log(f"      月: {b['months']}か月のうち、さらに下げた場面のある月は {b['event_months']}か月。多い 3つの月で、さらに下げた場面の "
        f"{_pct(b['top3'])}")
    if b.get("periods"):
        names = (MAIN, RIVAL) + READS
        log("      半年の期間ごとの順位の当たり具合（" + " / ".join(SCORE_JA[s] for s in names)
            + "。かっこはさらに下げた場面のある取引の数）: " + "・".join(
                f"{r['period']} " + (" / ".join(_auc(r["auc"][s]) for s in names) if r["auc"] else "—")
                + f"（{r['event_trades']}件）" for r in b["periods"]))
        log("      更新した荒さが相手を上回った期間: " + " / ".join(f"{SCORE_JA[r]} {u[0]}/{u[1]}" for r, u in b["period_ups"].items()))
    for key, by in b["cap"].items():
        log(f"      警告を場面の {float(key) * 100:g}% に出したとき（{by[MAIN]['flagged']:,.0f}個）の、捕まえた割合 / 警告の出た場面のうち"
            f"さらに下げた割合 / 待てば届いた割合 / その日の終値より上で終わった割合:")
        for s, c in by.items():
            extra = ""
            if s != MAIN:
                x = b["cap_diff"][key][s]
                extra = f"・更新した荒さとの差 {_num(x['diff'], 1)}pt（標準誤差 {_num(x['se'], 1, False)}pt・{_num(x['z'])}倍）"
            log(f"        {SCORE_JA[s]}: {_pct(c['capture'])} / {_pct(c['hit_rate'])} / {_pct(c['reach'])} / {_pct(c['recover'])}"
                f"（警告の出た取引 {c['trades']:,}件）{extra}")
    if not full:
        return
    for kind, ja in (("gain", "含み益の帯をそろえた"), ("cell", "含み益の帯 × 日の帯をそろえた")):
        w = b["within"][kind]
        log(f"      {ja}順位の当たり具合: " + " / ".join(
            f"{SCORE_JA[s]} {_auc(a['auc'])}（50% との差 ÷ 標準誤差 {_num(a['z'])}）" for s, a in w.items()))
        log("        差（更新した荒さ − 相手）: " + " / ".join(
            f"{SCORE_JA[r]} {_diff_text(d)}" for r, d in b["within_diff"][kind].items() if np.isfinite(d["diff"])))


def report_counts(T, sets: Dict[str, np.ndarray], per: np.ndarray, rms: np.ndarray, npre: np.ndarray, info: Dict, split: Dict,
                  counts: Optional[Dict] = None) -> Dict:
    """件数（その後の結果は出さない）。"""
    p = info["paths"]
    counts = count_sets(T, sets, per, rms) if counts is None else counts
    log("\n■ 確かめ（件数。その後の結果は出さない）")
    log(f"  候補（6本の out-of-fold がそろう行）{p['rows']:,}件 → 値動きがそろう取引 {p['ok']:,}件。選定日 {info['first']} 〜 {info['last']}")
    log(f"  前の期間の取引 {split['early']:,}件・後の期間の取引 {split['later_period']:,}件（実験141 の前向きの期間と同じ取引: "
        f"{'はい' if split['later_is_forward'] else 'いいえ'}）・どちらにも入らない取引 {split['later']:,}件")
    ok = np.isfinite(np.asarray(rms, dtype=float))
    log(f"  買う前の 2乗の平均: 測れた {int(ok.sum()):,}件・測れない {int((~ok).sum()):,}件（ŝ が測れない {int((~np.isfinite(T.s)).sum()):,}件"
        f"・ŝ が測れて 2乗の平均が測れない {int((np.isfinite(T.s) & ~ok).sum()):,}件）・使った本数の中央値 "
        f"{float(np.median(np.asarray(npre)[ok])) if ok.any() else float('nan'):.0f}本")
    kinds = (("minus", "含み損の場面"), ("never", "まだ一度も含み益で引けていない含み損の場面"), ("plus", "プラスの場面"))
    for name, c in counts.items():
        log(f"  {name}: {c['rows']:,}件（測れない {c['no_scale']:,}件を外して {c['used']:,}件。選定日 {c['first']} 〜 {c['last']}・"
            f"{c['months']}か月）。" + " / ".join(f"{ja} {c[k]['scenes']:,}個（取引 {c[k]['trades']:,}件）" for k, ja in kinds))
        log("      含み損の場面の、含み益の帯ごと: " + " / ".join(
            f"{E1.band_name(a)} {c['minus']['bands'][a]:,}個" for a in range(E1.N_MINUS)))
        log("      期間ごと（取引・含み損の場面のある取引・含み損の場面）: " + " / ".join(
            f"{h['period']} {h['trades']:,}件・{h['minus_trades']:,}件・{h['minus_scenes']:,}個" for h in c["periods"]))
        log("      半年の期間ごと（同じ並び）: " + " / ".join(
            f"{h['period']} {h['trades']:,}件・{h['minus_trades']:,}件・{h['minus_scenes']:,}個" for h in c["half"]))
    return counts


def report(res: Dict) -> None:
    d = res["decided"]
    judged = d["judged"]
    log("\n■ 1. 取引の数え上げ")
    for name, e in res["events"].items():
        log(f"  {name}: {e['rows']:,}件のうち、含み損の場面のある取引 {e['with_minus']:,}件（場面 {e['minus_scenes']:,}個）・さらに 10% 以上"
            f"下げた場面のある取引 {e['events']:,}件（場面 {e['event_scenes']:,}個）・指値に届いた {e['reach']:,}件。最終損益 −10% 以下 "
            f"{e['big']:,}件（含み益で引けた日のある {e['big_with_plus']:,}件・無い {e['big_without_plus']:,}件）")
    log(f"\n■ 2. 判定（{judged}・含み損の場面。順位の当たり具合の差 = 更新した荒さ − 買う前の荒さ）")
    v = res["verdict"]
    blk = res["scene"][judged]["minus"]
    _report_block(f"{judged}・含み損の場面【判定】", blk)
    if blk["diff"]:
        x = blk["diff"][RIVAL]
        log(f"  b  更新した荒さ − {SCORE_JA[RIVAL]}: {_diff_text(x)}（標準誤差は 式 {_pt(x['se_lin']).lstrip('+')}・引き直し "
            f"{_pt(x['se_boot']).lstrip('+')} の大きいほう）→ {'○' if v['win'] else ('× 負' if v['lose'] else '×')}")
    log(f"  a  さらに下げた場面のある取引 {blk['event_trades']:,}件（{d['min_events']}件以上 → {'○' if v['enough'] else '×'}）")
    log(f"  → 判定: 「{v['text']}」")
    for r in d["reads"]:
        if blk["diff"]:
            log(f"     読み: 更新した荒さ − {SCORE_JA[r]} {_diff_text(blk['diff'][r])} → {'2倍を超える' if v['reads'][r] else '2倍を超えない'}")
    log("     読み: 警告を 1割・4件に1件に置いたときの、捕まえた割合の差（更新した荒さ − 買う前の荒さ）がどちらも正か → "
        + ("○" if v["top"] else "×"))
    if blk["auc"]:
        for kind, ja in (("gain", "含み益の帯"), ("cell", "含み益の帯 × 日の帯")):
            w = blk["within"][kind][MAIN]
            log(f"     読み: {ja}をそろえた、更新した荒さの順位の当たり具合 {_auc(w['auc'])}（50% との差 ÷ 標準誤差 {_num(w['z'])}）→ "
                f"{'2倍を超えて 50% より上' if v['within'][kind] else '50% より上とは言えない'}")
    if v["periods_same_sign"] is not None:
        log("     読み: 期間ごとの 更新した荒さ − 買う前の荒さ: " + " / ".join(
            f"{p} {_diff_text(res['periods'][p]['diff'][RIVAL])}" for p in PERIODS)
            + f" → 向きが{'同じ' if v['periods_same_sign'] else '違う'}")
    if v["trade_same_sign"] is not None:
        tx = res["trade"][judged]["diff"][RIVAL]
        log(f"     読み: 取引の単位の 更新した荒さ − 買う前の荒さ {_diff_text(tx)} → 場面の単位と向きが{'同じ' if v['trade_same_sign'] else '違う'}")
    if v["half_years"] is not None:
        log(f"     読み: 更新した荒さが買う前の荒さを上回った半年の期間 {v['half_years'][0]}/{v['half_years'][1]} → "
            f"{'半分以上' if v['half_years_half'] else '半分に満たない'}")
    log("\n■ 3. 警告の出た取引の数え上げ（候補の全部・含み損の場面。平均は出さない）")
    for key, by in res["warn"][judged].items():
        log(f"  警告を場面の {float(key) * 100:g}% に出したとき:")
        for s, w in by.items():
            log(f"    {SCORE_JA[s]}: 取引 {w['trades']:,}件のうち、警告が 1日でも出た {w['warned']:,}件。さらに下げた場面のある取引 "
                f"{w['events']:,}件のうち、さらに下げた日のどれかに警告の出た取引 {w['caught']:,}件")
            log(f"        最初に警告の出た日からの行方: さらに 10% 以上下げた {w['first_drop']:,}件・その後 +10% に届いた "
                f"{w['first_reach']:,}件・その日の終値より上で終わった（届かず）{w['first_recover']:,}件・どれでもない {w['first_other']:,}件"
                f"。最終損益 −10% 以下の取引 {w['big']:,}件のうち警告の出た {w['big_warned']:,}件")
            if s == MAIN:
                log("        最初に警告の出た日: " + " / ".join(f"{E1.day_name(a)} {n:,}件" for a, n in enumerate(w["first_day"])))
    log("\n■ 4. 期間ごと（候補の全部・含み損の場面。読み 6）")
    for p in PERIODS:
        _report_block(PERIOD_JA[p], res["periods"][p], full=False)
    log("\n■ 5. 参考の対象・場面（判定に使わない）")
    kinds = {"minus": "含み損の場面", "never": "まだ一度も含み益で引けていない含み損の場面"}
    for name, by in res["scene"].items():
        for kind, b in by.items():
            if name == judged and kind == "minus":
                continue
            _report_block(f"{name}・{kinds[kind]}", b, full=False)
            if kind == "minus":
                log(f"      同じ線を当てると: 「{res['judge'][name]['text']}」（参考）")
    log("\n■ 6. 取引の単位の読み（含み損で引けた最初の日の点と、その日からの行方。1取引 1回。参考）")
    for name, b in res["trade"].items():
        _report_block(f"{name}", b, full=False)
    log("\n■ 7. この先さらに下げる線を変えたとき（候補の全部・含み損の場面。参考）")
    for key, o in res["others"].items():
        _report_block(DROP_JA[key], o["scene"], full=False)
    log("\n" + "=" * 78)
    log(f"判定: 「{v['text']}」")
    log("=" * 78)


# --------------------------------------------------------------------------- 作りものの世界

def t_half_iqr(nu: float) -> float:
    """標準の t_ν（ν = ∞ なら正規）の四分位の幅 ÷ 2。"""
    if np.isinf(nu):
        return 0.6744897501960817
    from scipy import stats
    return float(stats.t.ppf(0.75, nu))


def world(n: int = WORLD_N, seed: int = 0, market_sd: float = 0.0, month_lam: float = 0.0, month_eta: float = 0.0,
          mu_eta: float = E8.WORLD["mu_eta"], mu_lam: float = E8.WORLD["mu_lam"], near: float = WORLD_NEAR, nu: float = E8.WORLD_NU,
          start: str = WORLD_START, end: str = WORLD_END, split: str = WORLD_SPLIT, n_pre: int = SCALE_BARS):
    """
    作りものの取引（実験142 の物差しの世界 early_world と同じ値動き。選定日は start 〜 end の営業日から一様に選ぶ）に、買う前の
    n_pre 本の日足の値動きを足す。買う前の値動きは、その取引の本当の幅 s で、四分位の幅 ÷ 2 が s になる t_ν（買ってからの
    値動きと同じ自由度）。ŝ（四分位の幅 ÷ 2）と 2乗の平均の平方根は、その n_pre 本から測る（下限は実データと同じ）。
    返すのは（取引の表（ŝ は測った値）, 対象, 期間の名前, 買う前の 2乗の平均の平方根, 本数）。
    """
    T, sets = E2.early_world(n, seed, market_sd=market_sd, month_lam=month_lam, month_eta=month_eta, near=near, nu=nu,
                             mu_eta=mu_eta, mu_lam=mu_lam, start=start, end=end)
    rng = np.random.default_rng([seed, 1431])
    z = rng.standard_normal((n, n_pre))
    if not np.isinf(nu):
        z = z / np.sqrt(rng.chisquare(nu, size=(n, n_pre)) / nu)
    r = (np.asarray(T.s, dtype=float) / t_half_iqr(nu))[:, None] * z
    q75, q25 = np.percentile(r, [75, 25], axis=1)
    s_hat = np.maximum((q75 - q25) / 2.0, SCALE_FLOOR)
    rms = np.maximum(np.sqrt(np.mean(r ** 2, axis=1)), SCALE_FLOOR)
    T2 = E8.Trades(C=T.C, H=T.H, entry=T.entry, s=s_hat, R=T.R, hit_day=T.hit_day, month=T.month, period=T.period)
    y, mo = (int(x) for x in split.split("-"))
    per = np.where(np.asarray(T.month) < y * 12 + mo, PERIODS[0], PERIODS[1]).astype(object)
    return T2, sets, per, rms, np.full(n, n_pre, dtype=np.int64)


def _ruler_one(job) -> Dict:
    seed, kw, reps, n = job
    T, sets, _, rms, npre = world(n, seed, **kw)
    rows = sets[SET_ALL] & np.isfinite(T.s) & np.isfinite(rms)
    minus = E1.minus_table(T)
    full = score_tables(T, rms, npre)
    sc = {s: full[s] for s in RULER_SCORES}
    # 同じ良さの点どうし: 更新した荒さに、同じ大きさの別々の雑音を足した 2つの点（差の本当の値は 0）
    i, j = np.nonzero(minus & rows[:, None])
    rng = np.random.default_rng([seed, 143])
    base = sc[MAIN][i, j]
    sd = float(base.std())
    twin_a, twin_b = np.full(minus.shape, np.nan), np.full(minus.shape, np.nan)
    twin_a[i, j] = base + sd * rng.standard_normal(len(i))
    twin_b[i, j] = base + sd * rng.standard_normal(len(i))
    blk = scene_block(T, rows, minus, sc, DROP, (0.25,), reps, seed)
    twin = scene_block(T, rows, minus, {MAIN: twin_a, "twin": twin_b}, DROP, (0.25,), reps, seed)
    out = {"n": blk["n"], "events": blk["events"], "event_trades": blk["event_trades"], "rate": blk["rate"],
           "event_months": blk.get("event_months", np.nan), "top3": blk.get("top3", np.nan), "text": judge(blk)["text"],
           "trades": int(rows.sum())}
    for s, a in blk["auc"].items():
        out[f"auc_{s}"] = a["auc"]
    for r, x in blk["diff"].items():
        out[f"d_{r}"], out[f"se_{r}"], out[f"z_{r}"] = x["diff"], x["se"], x["z"]
        out[f"selin_{r}"], out[f"seboot_{r}"] = x["se_lin"], x["se_boot"]
        c = blk["cap_diff"]["0.25"][r]
        out[f"cap_{r}"], out[f"capse_{r}"], out[f"capz_{r}"] = c["diff"], c["se"], c["z"]
    if twin["diff"]:
        x, c = twin["diff"]["twin"], twin["cap_diff"]["0.25"]["twin"]
        out.update({"d_twin": x["diff"], "se_twin": x["se"], "z_twin": x["z"], "selin_twin": x["se_lin"],
                    "seboot_twin": x["se_boot"], "cap_twin": c["diff"], "capse_twin": c["se"], "capz_twin": c["z"]})
    return out


def ruler(n: int, workers: int, reps: int = RULER_BOOT, seed: int = RULER_SEED, which: Sequence[int] = (0, 1, 2),
          trades: int = WORLD_N, worlds: Sequence[Tuple[str, Dict]] = RULER_WORLDS, line: Sequence[int] = RULER_LINE_WORLDS,
          note: Callable[[str], None] = E._quiet) -> Dict:
    """
    物差しの確かめ（作りものの世界を n 回ずつ。実データは読まない）。候補の全部・含み損の場面で、順位の当たり具合の差
    （更新した荒さ − 相手）の本当の値（n 回の平均）・世界ごとの散らばり・1回の中で出した標準誤差の平均・「2倍を超える」割合を
    数える。「同じ良さの点どうし」（更新した荒さに、同じ大きさの別々の雑音を足した 2つの点）では、差の本当の値は 0。
    線は line の世界に当てる。
    """
    out: Dict = {"n": n, "reps": reps, "seed": seed, "z": Z, "trades": int(trades), "line": [int(i) for i in line], "worlds": {}}
    others = tuple(s for s in RULER_SCORES if s != MAIN)
    for wi in which:
        name, kw = worlds[wi]
        jobs = [(seed + 100_000 * wi + r, kw, reps, trades) for r in range(n)]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                runs = list(ex.map(_ruler_one, jobs))
        else:
            runs = [_ruler_one(j) for j in jobs]
        g = lambda k: np.array([r.get(k, np.nan) for r in runs], dtype=float)      # noqa: E731
        w: Dict = {"ja": name, "kw": dict(kw), "line": bool(wi in line),
                   "shape": {k: float(np.nanmean(g(k))) for k in ("n", "events", "event_trades", "rate", "event_months", "top3",
                                                                   "trades")},
                   "auc": {s: float(np.nanmean(g(f"auc_{s}"))) for s in RULER_SCORES}, "parts": {}, "caps": {},
                   "texts": {t: int(sum(r["text"] == t for r in runs)) for t in sorted({r["text"] for r in runs})}}
        for r in others + ("twin",):
            for kind, dk, sk, zk in (("parts", f"d_{r}", f"se_{r}", f"z_{r}"), ("caps", f"cap_{r}", f"capse_{r}", f"capz_{r}")):
                m, se, zz = g(dk), g(sk), g(zk)
                okm = np.isfinite(m)
                truth = float(m[okm].mean()) if okm.any() else float("nan")
                sdv = float(m[okm].std(ddof=1)) if okm.sum() > 1 else float("nan")
                with np.errstate(invalid="ignore", divide="ignore"):
                    off = (m - truth) / se
                w[kind][r] = {"truth": truth, "sd": sdv, "se": float(np.nanmean(se)),
                              "ratio": float(np.nanmean(se) / sdv) if sdv and sdv > 0 else float("nan"),
                              "up": float(np.nanmean(zz > Z) * 100.0), "down": float(np.nanmean(zz < -Z) * 100.0),
                              "off": float(np.nanmean(np.abs(off) > Z) * 100.0)}
            w["parts"][r]["se_lin"] = float(np.nanmean(g(f"selin_{r}")))
            w["parts"][r]["se_boot"] = float(np.nanmean(g(f"seboot_{r}")))
        out["worlds"][str(wi)] = w
        note(f"{name}: 済。標準誤差 ÷ 散らばり = " + "・".join(f"{r} {w['parts'][r]['ratio']:.2f}" for r in (RIVAL, "twin"))
             + f"・同じ良さの点どうしで 2倍を超えた {w['parts']['twin']['up'] + w['parts']['twin']['down']:.0f}%・判定 "
             + " / ".join(f"{t} {c}回" for t, c in w["texts"].items()))
    judged = [w for w in out["worlds"].values() if w["line"]]
    ratios = [w["parts"][r]["ratio"] for w in judged for r in (RIVAL, "twin")]
    out["min_ratio"] = float(np.nanmin(ratios)) if len(ratios) else float("nan")
    out["pass_se"] = bool(out["min_ratio"] >= RULER_SE_RATIO)
    out["false"] = float(np.nanmax([w["parts"]["twin"]["up"] + w["parts"]["twin"]["down"] for w in judged])) if judged else float("nan")
    out["pass_false"] = bool(out["false"] <= RULER_FALSE)
    return out


def report_ruler(out: Dict) -> None:
    log(f"\n■ 物差しの確かめ（作りものの世界を {out['n']:,}回ずつ。取引 {out['trades']:,}件・引き直し {out['reps']:,}回）")
    ja = {**{r: f"更新した荒さ − {x}" for r, x in SCORE_JA.items()}, "twin": "同じ良さの点どうし（本当の差は 0）"}
    for w in out["worlds"].values():
        h = w["shape"]
        log(f"\n  ● {w['ja']}{'' if w['line'] else '（参考。線には入れない）'}")
        log(f"    世界の姿: 含み損の場面 {h['n']:.0f}個・さらに下げた場面 {h['events']:.0f}個（取引 {h['event_trades']:.0f}件）・場面のうち "
            f"{h['rate']:.1f}%・さらに下げた場面のある月 {h['event_months']:.1f}か月・多い 3つの月の割合 {h['top3']:.1f}%")
        log("    順位の当たり具合の平均: " + " / ".join(f"{SCORE_JA[s]} {_auc(a)}" for s, a in w["auc"].items()))
        for r, p in w["parts"].items():
            c = w["caps"][r]
            log(f"    {ja[r]}: 順位の当たり具合の差の本当の値 {_pt(p['truth'], 2)}・世界ごとの散らばり {_pt(p['sd'], 2).lstrip('+')}・"
                f"標準誤差の平均 {_pt(p['se'], 2).lstrip('+')}（式 {_pt(p['se_lin'], 2).lstrip('+')}・引き直し {_pt(p['se_boot'], 2).lstrip('+')}。"
                f"散らばりの {p['ratio']:.2f}倍）・2倍を超えて正 {p['up']:.0f}% / 負 {p['down']:.0f}%・本当の値から 2倍を超えて外れた "
                f"{p['off']:.0f}%")
            log(f"        捕まえた割合（4件に1件）の差: 本当の値 {_num(c['truth'], 2)}pt・散らばり {_num(c['sd'], 2, False)}pt・標準誤差の平均 "
                f"{_num(c['se'], 2, False)}pt（{c['ratio']:.2f}倍）・2倍を超えて正 {c['up']:.0f}% / 負 {c['down']:.0f}%")
        log("    判定の出方: " + " / ".join(f"{t} {c}回" for t, c in w["texts"].items()))
    log(f"\n  線（{'・'.join(str(i + 1) for i in out['line'])}つ目の世界）: 標準誤差の平均が、世界ごとの散らばりの {RULER_SE_RATIO:g}倍以上"
        f"（更新した荒さ − 買う前の荒さ・同じ良さの点どうし）→ いちばん小さい {out['min_ratio']:.2f}倍 → {'○' if out['pass_se'] else '×'}")
    log(f"  線: 同じ良さの点どうしで「2倍を超える」（正か負）の割合が {RULER_FALSE:g}% 以下 → {out['false']:.1f}% → "
        f"{'○' if out['pass_false'] else '×'}")


# --------------------------------------------------------------------------- 部品の確かめ

def toy_bars(seed: int = 3, n_codes: int = 4, n_days: int = 90) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """作りものの日足（Code・Date・AdjC）と、選定日の表（Code・Date）。部品の確かめ・テスト用。"""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-04", periods=n_days)
    rows, keys = [], []
    for c in range(n_codes):
        close = 1000.0 * np.exp(np.cumsum(0.02 * rng.standard_normal(n_days)))
        code = f"T{c:03d}"
        rows.append(pd.DataFrame({"Code": code, "Date": days, "AdjC": close}))
        for at in (30, 45, 61, 80):
            keys.append({"Code": code, "Date": days[at]})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(keys)


def parts_check(note: Callable[[str], None] = log, seed: int = 7) -> bool:
    """部品の確かめ（小さい作りものの世界と、作りものの日足。実データは読まない）。全部そろえば True。"""
    rows: List[Tuple[str, bool]] = []
    bars, keys = toy_bars()
    rms, cnt = rms_at(keys, bars)
    s, _ = E8.scale_at(keys, bars)
    ok_manual = True
    for r in range(len(keys)):
        g = bars[bars["Code"] == keys["Code"][r]].sort_values("Date")
        i = int(np.flatnonzero(g["Date"].to_numpy() == np.datetime64(keys["Date"][r]))[0])
        lr = np.diff(np.log(g["AdjC"].to_numpy()[max(0, i - SCALE_BARS):i + 1]))
        want = float(np.sqrt(np.mean(lr ** 2))) if len(lr) >= SCALE_MIN else float("nan")
        ok_manual &= bool((np.isnan(want) and np.isnan(rms[r])) or abs(max(want, SCALE_FLOOR) - rms[r]) < 1e-12)
        ok_manual &= bool(np.isfinite(rms[r]) == np.isfinite(s[r]) and (cnt[r] == len(lr) if np.isfinite(rms[r]) else cnt[r] == 0))
    later = bars.copy()
    later.loc[later["Date"] > keys["Date"].max(), "AdjC"] *= 3.0
    rows.append(("買う前の 2乗の平均: 選定日の終値までの 60本の対数の差の 2乗の平均の平方根・40本に満たなければ測らない・ŝ と同じ取引が"
                 "測れる・選定日より後の値は使わない",
                 bool(ok_manual and np.array_equal(rms_at(keys, later)[0], rms, equal_nan=True))))
    T, sets, per, rmsw, npre = world(1500, seed, **RULER_WORLDS[1][1])
    sc = score_tables(T, rmsw, npre)
    rr = np.diff(np.log(T.C), axis=1)[:, :HOLD - 1]
    k = 7
    want = np.sqrt((npre * rmsw ** 2 + (rr[:, :k] ** 2).sum(axis=1)) / (npre + k)) * np.sqrt(HOLD - k)
    rows.append(("更新した荒さ: √{（本数 × 買う前の 2乗の平均 + 買ってからの k本の 2乗の和）÷（本数 + k）}× √残りの日数・買う前の荒さは"
                 "更新しない（2乗の平均 × √残りの日数）・重さ 20本の参考も同じ形",
                 bool(np.allclose(sc["upd"][:, k - 1], want)
                      and np.allclose(sc["pre"][:, k - 1], rmsw * np.sqrt(HOLD - k))
                      and np.allclose(sc["upd20"][:, k - 1], np.sqrt((20 * rmsw ** 2 + (rr[:, :k] ** 2).sum(axis=1)) / (20 + k))
                                      * np.sqrt(HOLD - k))
                      and np.allclose(sc["post"][:, k - 1], np.sqrt((rr[:, :k] ** 2).mean(axis=1)) * np.sqrt(HOLD - k)))))
    C2 = T.C.copy()
    C2[:, 9:] *= np.exp(0.3 * np.random.default_rng(1).standard_normal((len(T), HOLD + 1 - 9)))
    T2 = E8.Trades(C=C2, H=T.H, entry=T.entry, s=T.s, R=T.R, hit_day=T.hit_day, month=T.month, period=T.period)
    sc2 = score_tables(T2, rmsw, npre)
    rows.append(("点は k日目の引けまでの値だけで決まる（9日目より後の終値を変えても、1〜8日目の点は同じ）",
                 bool(all(np.allclose(sc[s][:, :8], sc2[s][:, :8], equal_nan=True) for s in sc))))
    lr = np.diff(np.log(T.C), axis=1)
    lr[:, 4] = -(np.abs(lr[:, 4]) + 0.2)          # 5日目の値動きを、もとより大きい下げにする（ほかの日の値動きは同じ）
    big = T.C[:, :1] * np.exp(np.concatenate([np.zeros((len(T), 1)), np.cumsum(lr, axis=1)], axis=1))
    T3 = E8.Trades(C=big, H=T.H, entry=T.entry, s=T.s, R=T.R, hit_day=T.hit_day, month=T.month, period=T.period)
    up = score_tables(T3, rmsw, npre)["upd"]
    rows.append(("更新した荒さ: 5日目に大きく下げると、5日目からの更新した荒さが上がり、4日目までは変わらない",
                 bool((up[:, 4:] > sc["upd"][:, 4:]).all() and np.allclose(up[:, :4], sc["upd"][:, :4]))))
    minus = E1.minus_table(T)
    y = drop_of(T)
    hit = T.hit_day <= HOLD
    exit_v = np.where(hit, T.entry * (1 + LIMIT / 100.0), T.C[:, HOLD])
    by_price = (exit_v[:, None] / T.C[:, 1:HOLD]) <= 0.9
    rows.append(("この先さらに下げる: 売る日の値（届けば 買値 × 1.10、届かなければ 20日目の終値）÷ k日目の終値 ≤ 0.9 と同じ・"
                 "その後に指値に届いた取引は数えない",
                 bool(np.array_equal(y[minus], by_price[minus]) and not (y & minus & hit[:, None]).any()
                      and np.array_equal(recover_of(T)[minus], ((exit_v[:, None] / T.C[:, 1:HOLD]) > 1.0)[minus]))))
    never = never_plus_table(T)
    plus = E1.plus_table(T)
    rows.append(("まだ一度も含み益で引けていない含み損の場面: 含み損の場面の一部・その日までに含み益で引けた日が無い",
                 bool(not (never & ~minus).any() and not (never & (np.cumsum(plus, axis=1) > 0)).any()
                      and (minus & ~never).any())))
    Tw, plan, sw = E8.synth_world(2500, seed, near=0.3, passed=0.08, min_past=300, start="2023-01-02", end="2024-12-31")
    S, pw, split = all_sets(Tw, plan, sw)
    early, _ = E2.early_split(Tw)
    rows.append(("期間: 候補の全部 = 前の期間 ∪ 後の期間（重ならない）・後の期間は前向きの期間の取引・期間の名前がそろう",
                 bool(np.array_equal(S[SET_ALL], early | (np.asarray(Tw.period) != "")) and split["later_is_forward"]
                      and np.array_equal(pw == PERIODS[0], early) and np.array_equal(pw == PERIODS[1], np.asarray(Tw.period) != "")
                      and not (S[SET_NEAR] & ~S[SET_ALL]).any())))
    a = scene_block(T, sets[SET_ALL], minus, sc, DROP, SHARES, 50, 3)
    swapped = scene_block(T, sets[SET_ALL], minus, {**sc, "upd": sc["pre"], "pre": sc["upd"]}, DROP, SHARES, 50, 3)
    rows.append(("差は 更新した荒さ − 相手（2つを入れ替えると、差の符号が逆・標準誤差は同じ）",
                 bool(abs(a["diff"]["pre"]["diff"] + swapped["diff"]["pre"]["diff"]) < 1e-12
                      and abs(a["diff"]["pre"]["se_lin"] - swapped["diff"]["pre"]["se_lin"]) < 1e-12)))
    fake = lambda zz, ev: {"event_trades": ev, "diff": {"pre": {"z": zz}}}      # noqa: E731
    rows.append(("判定: 2倍を超えて正 → 当たる・2倍を超えて負 → 負ける・ちょうど 2倍は超えない・30件に満たなければ判定できない",
                 bool(judge(fake(2.01, 30))["text"] == TEXTS["win"] and judge(fake(-2.01, 30))["text"] == TEXTS["lose"]
                      and judge(fake(2.0, 30))["text"] == TEXTS["none"] and judge(fake(-2.0, 30))["text"] == TEXTS["none"]
                      and judge(fake(5.0, 29))["text"].startswith("判定できない"))))
    res = run(T, sets, per, rmsw, npre, reps=60)
    texts = set(TEXTS.values())
    rows.append(("一通り: 判定の言葉が決めた中にある・候補の全部と惜しい帯以上・期間ごと・線を変えた参考がそろう",
                 bool((res["verdict"]["text"] in texts or res["verdict"]["text"].startswith("判定できない"))
                      and set(res["scene"]) == {SET_ALL, SET_NEAR} and set(res["periods"]) == set(PERIODS)
                      and set(res["others"]) == {"drop5", "drop15"})))
    note("\n■ 部品の確かめ（小さい作りものの世界と、作りものの日足）")
    for name, okk in rows:
        note(f"  {'○' if okk else '×'} {name}")
    done = all(okk for _, okk in rows)
    note(f"  → {'全部そろった' if done else 'そろわないものがある'}（{sum(okk for _, okk in rows)}/{len(rows)}）")
    return done


# --------------------------------------------------------------------------- 実データ

def load_real(data_dir: str):
    """
    実データの取引の表・前向きの期間・対象（実験138 の load_real をそのまま使う）と、買う前の 2乗の平均・本数。ŝ を測る所
    （実験138 の scale_at）で、同じ日足から 2乗の平均も測る（ŝ の測り方・取引の表は変えない）。
    """
    box: Dict[str, np.ndarray] = {}
    orig = E8.scale_at

    def scale_and_rms(keys, bars, *a, **kw):
        box["rms"], box["n"] = rms_at(keys, bars)
        return orig(keys, bars, *a, **kw)

    E8.scale_at = scale_and_rms
    try:
        T, plan, sets, info = E8.load_real(data_dir)
    finally:
        E8.scale_at = orig
    if "rms" not in box or len(box["rms"]) != len(T):
        raise SystemExit("買う前の 2乗の平均を測れなかった")
    return T, plan, sets, info, box["rms"], box["n"]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="実験143: 含み損の日に、日足で更新した荒さは、この先さらに 10% 下げる日を買う前の荒さより見分けるか")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--check-only", action="store_true", help="件数だけ（その後の結果は出さない）")
    ap.add_argument("--selfcheck", action="store_true", help="部品の確かめ（作りものの世界。実データは読まない）")
    ap.add_argument("--ruler", type=int, default=0, metavar="N", help="物差しの確かめ: 作りものの世界を N 回ずつ")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--boot", type=int, default=N_BOOT, help="月のブロックのブートストラップの回数")
    ap.add_argument("--out", default=None, help="集計の書き出し先（既定は data-dir の e143.json）")
    args = ap.parse_args(argv)
    out_path = args.out or os.path.join(args.data_dir, "e143.json")

    log("=" * 78)
    log("実験143 含み損で引けた日に、日足で更新した荒さ（ベイズ推定）は、買う前の荒さより、この先さらに 10% 以上下げる日を見分けるか"
        "（検証だけ）")
    log(f"  この先さらに下げる: その日の終値から、今の売り方で売る日の値までが {DROP:g}% 以下 / 判定の場面: 含み損で引けた日（まだ指値に"
        f"届いていない日）/ 判定の対象: {JUDGED}（選定日 2021年5月〜2026年10月）")
    log(f"  判定: 順位の当たり具合の差（更新した荒さ − 買う前の荒さ）が、標準誤差の {Z:g}倍を超えて正・さらに下げた場面のある取引が "
        f"{MIN_EVENTS}件以上")
    log("=" * 78)

    def write(res: Dict, suffix: str = "") -> None:
        path = os.path.splitext(out_path)[0] + suffix + ".json"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(E134._plain(res), fh, ensure_ascii=False, indent=1)
        stamp(f"集計を書いた: {path}")

    if args.selfcheck:
        return 0 if parts_check() else 1
    if args.ruler:
        out = ruler(args.ruler, args.workers, note=stamp)
        report_ruler(out)
        write(out, "_ruler")
        return 0

    T, plan, sets0, info, rms, npre = load_real(args.data_dir)
    stamp(f"取引 {len(T):,}件を読んだ")
    sets, per, split = all_sets(T, plan, sets0)
    counts = report_counts(T, sets, per, rms, npre, info, split)
    if args.check_only:
        log("\n  （確かめだけ。その後の結果は出していない）")
        return 0
    if os.path.exists(out_path):
        log(f"\n  集計が既にある（{out_path}）。実データの成績を出すのは 1回だけなので、回さない")
        return 1
    res = run(T, sets, per, rms, npre, reps=args.boot, note=stamp)
    res["population"] = {"info": info, "split": split, "counts": counts}
    report(res)
    write(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
