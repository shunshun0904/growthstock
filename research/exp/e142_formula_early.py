#!/usr/bin/env python3
"""
実験142: 式（今の終値から −10% までの距離 ÷（買う前の値動きの荒さ × √残りの日数））は、点の成績をまだ出していない期間
（選定日 2021年5月〜2023年6月）でも、買う前の値動きが荒い順より、大負けで終わる取引の日を先に見分けているか
（リスク管理の物差し。売る規則は置かない。平均の損益では比べない。検証だけ。本番の売りのルール・買いの規則・モデル・画面は
変えない）。

経緯（docs/MODEL_ADOPTION_RULES.md §114〜§114-2・§115）
  実験141（前向きの期間 = 選定日 2023年7月〜2026年10月。惜しい帯以上・プラスの場面）の判定は「簡単な目安より当たるとは
  言えない」。型の「大負けの確率」は、含み益が小さい順には勝ったが、買う前の値動きが荒い順とは区別できなかった。読みの1つに
  置いた式（ベイズ推定を使わない）の順位の当たり具合は 80.0% で、並べた点の中でいちばん高かった（荒さ 72.2%・含み益 59.6%。
  候補の全部では 式 81.5%・荒さ 72.7%）。式がいちばん高いことは結果を見た後に分かったことなので、運用者の選択
  （2026-12-10、§114-2「式を別の期間で確かめる」）で、式を、点の成績を出していない期間で、回す前に線を決めて 1回だけ確かめる。
  その期間 = 前向きの期間の最初の月（2023年7月）より前に選定日のある取引。実験141 では、事前分布と頻度の表を決めるため
  （過去の取引として）だけに使い、点の順位の当たり具合は出していない。式・荒さ・含み益・残りの日数は、過去の取引から何も
  決めずに計算できる（型と頻度の表は、その期間より前の取引が無いので入らない）。
  運用者の選択（2026-12-10、AskUserQuestion）
    判定の対象  その期間の候補の全部（惜しい帯以上は、同じ線で参考に並べる）
    判定の線    式の順位の当たり具合が、買う前の値動きが荒い順より、標準誤差の 2倍を超えて高い（含み益が小さい順との比べは
                判定に入れない。前向きの期間で大きく勝っていたので）

台本を作る段で決めたこと（その期間の点の成績を見る前。運用者には聞いていない。§115 に同じことを書いた）

取引の約束・場面・大負け（実験141 と同じ）
  選定日（0日目）の翌営業日（1日目）の寄りで買う。+10% の指値は毎日置き、高値が届いた日に +10% ちょうどで売れる。届かなければ
  20日目の終値で売る。大負け = この売り方の最終損益が −10% 以下（参考: −5% 以下・−15% 以下）
  プラスの場面【判定】  k日目（1〜19）の引けで、まだ指値に届いておらず、終値の含み益が 0% 超
  含み損の場面（参考）  同じく、終値の含み益が 0% 以下
  全部の場面（参考）    指値に届いていない k日目（1〜19）の全部

対象（どれも、その期間の取引。ŝ の測れない取引は入れない）
  候補の全部【判定】    その期間の取引の全部
  惜しい帯以上（参考）  実験141 の最初の前向きの期間（2023年後半）の「過去の同じ対象の取引」と同じ取引（2023年7月の最初の
                        営業日より前に結果の出ていた取引のうち、その取引どうしの分布で付けた、規則の3本の百分位の最小が 85 以上）。
                        前向きの期間の惜しい帯以上は、過去の取引の分布で付けた百分位なので、付け方が少し違う

点（どれも、高いほど「危ない」。k日目の引けまでの値だけで決まる。実験141 と同じ式）
  式【判定する点】    −（今の終値から −10% までの対数の距離）÷（ŝ × √残りの日数）
  荒さ【判定の相手】  ŝ（選定日の終値までの 60本の日足の値動きの、四分位の幅 ÷ 2。買う前に決まる）
  含み益（読み）      −（終値の含み益）
  残りの日数（読み）  20 − k

判定（その期間の候補の全部・プラスの場面で）
  a  大負けで終わった取引（プラスの場面のあるもの）が 30件以上ある（満たなければ「判定できない」）
  b  順位の当たり具合の差（式 − 荒さ）が、標準誤差の 2倍を超えて正 → 「荒さの目安より当たる」。2倍を超えて負 →
     「荒さの目安に負ける」。どちらでもなければ「荒さの目安より当たるとは言えない」
  順位の当たり具合と標準誤差は実験141 と同じ（選定日の月を単位にした式と、月のブロックのブートストラップ 2,000回の大きいほう。
  引き直しの種は 142）

先に決めた読み方（§115 に同じことを書いた）
  1. 結論は判定で書く
  2. 式 − 含み益、式 − 残りの日数 が、標準誤差の 2倍を超えて正でなければ、そう書く
  3. 「当たる」でも、警告を場面の 1割・4件に1件に置いたときの「捕まえた割合」の差（式 − 荒さ）が、どちらも正でなければ、
     「警告を出す側では差が見えない」と書く
  4. 警告の出た場面のうち「大負けで終わった割合」と「待てば +10% に届いた割合」を必ず並べる
  5. 含み益の帯 × 日の帯をそろえた式の順位の当たり具合が、50% を標準誤差の 2倍を超えて上回らなければ、「含み益と残りの日数で
     分かること以上は、見分けていない」と書く
  6. 取引の単位の読み（プラスで引けた最初の日の点）で 式 − 荒さ の向きが違えば、半年の期間ごとに式が荒さを上回る期間が
     比べられる期間の半分に満たなければ、大負けの場面が少ない月にかたまっていれば、そう書く
  7. 実験141 の前向きの期間の数と並べる（比べるだけ。判定に使わない）
  8. 「当たるとは言えない」は「式に見分ける力が無い」ではない。見つけられる差の大きさは、物差しの確かめで示す
  9. 参考の数で 2倍を超えるものがあっても、判定は変えない
  10. 「当たる」が出ても、本番の売り方は変えない。売る決まりも作らない。式を画面に出すかは、結果の後に運用者に聞く

確かめ（本番の成績を見る前に回す。どれも、実データの「大負けで終わったか」は使わない）
  --selfcheck   部品の確かめ（小さい作りものの世界。実データは読まない）
  --ruler N     物差しの確かめ（その期間の件数・月に合わせた作りものの世界 3つを N 回ずつ。1つ目は取引どうしが独立
                （実験141 の物差しと同じ作り）。2つ目は、市場全体の日々の動きと、同じ月の取引に共通の向き・幅のぶれを入れ、
                大負けの月の偏りを前向きの期間に近づけた（同じ時期の取引がそろって動く。実験141 の物差しに無かったもの）。
                3つ目は、月の偏りがもっと強い世界（参考）。実データは読まない）
                線（1つ目と 2つ目の世界）: 標準誤差の平均が、世界ごとの散らばりの 0.9倍以上（式 − 荒さ・同じ良さの点どうし）。
                同じ良さの点どうしで「2倍を超える」割合が 10% 以下。満たさなければ、実データは回さず、運用者に聞く
  --check-only  件数だけ（その後の結果は出さない）
  （引数なし）  本番。実データの成績を出すのは 1回だけ（集計が既にあれば回さない）

  python3 research/exp/e142_formula_early.py --selfcheck
  python3 research/exp/e142_formula_early.py --ruler 500
  python3 research/exp/e142_formula_early.py --check-only
  python3 research/exp/e142_formula_early.py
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
import e131_exit_rl as E131  # noqa: E402
import e134_cluster_candidates as E134  # noqa: E402
import e135_cluster_exit as E135  # noqa: E402
import e136_bayes_after_reach as E  # noqa: E402
import e137_shape_after_reach as E7  # noqa: E402
import e138_exit_before_reach as E8  # noqa: E402
import e141_big_loss_risk as E1  # noqa: E402

# --------------------------------------------------------------------------- 決めたこと
HOLD = E1.HOLD
LIMIT = E1.LIMIT
PRE = E8.PRE
#: 大負けの線（最終損益 %。以下）。最初が判定に使う線。ほかは参考（実験141 と同じ）
LOSS = E1.LOSS
EVENTS: Tuple[Tuple[str, float], ...] = E1.EVENTS
EVENT_JA = E1.EVENT_JA
#: 対象（判定 = 候補の全部。運用者の選択）
SET_ALL, SET_NEAR = E135.SET_ALL, E135.SET_NEAR
JUDGED = SET_ALL
#: 点（最初が判定する点。高いほど危ない）・判定の相手・読みの相手
SCORES: Tuple[Tuple[str, str], ...] = (("dist", "式（距離 ÷ 荒さ）"), ("rough", "買う前の値動きが荒い順"),
                                       ("gain", "含み益が小さい順"), ("days", "残りの日数が多い順"))
SCORE_JA: Dict[str, str] = dict(SCORES)
MAIN = "dist"
RIVAL = "rough"
READS: Tuple[str, ...] = ("gain", "days")
#: 警告の数（場面の何割に警告を出すか。参考の例）と、警告の出た取引を数え上げる点（残りの日数は同じ点の場面が多いので入れない）
SHARES: Tuple[float, ...] = E1.SHARES
WARN_SCORES: Tuple[str, ...] = ("dist", "rough", "gain")
#: 判定の線
Z = E1.Z                       # 2倍
MIN_EVENTS = E1.MIN_EVENTS     # 判定 a（大負けで終わった取引の数）
N_BOOT = 2000
BOOT_SEED = 142
TEXTS: Dict[str, str] = {"win": "荒さの目安より当たる", "lose": "荒さの目安に負ける", "none": "荒さの目安より当たるとは言えない"}
#: 実験141 の前向きの期間の数（§114-1 の表。順位の当たり具合 %。並べるだけで、判定に使わない）
FORWARD_141: Dict[str, Dict[str, float]] = {
    "候補の全部・プラスの場面": {"dist": 81.5, "rough": 72.7, "gain": 61.0, "days": 73.1},
    "惜しい帯以上・プラスの場面": {"dist": 80.0, "rough": 72.2, "gain": 59.6, "days": 70.7},
    "候補の全部・取引の単位": {"dist": 70.3, "rough": 68.9, "gain": 48.0, "days": 53.7},
    "惜しい帯以上・取引の単位": {"dist": 68.8, "rough": 66.0, "gain": 54.1, "days": 54.2},
}

#: 物差しの確かめの世界。件数・選定日の範囲は、その期間の候補の全部に合わせた（件数は件数だけの確かめで数えた数。その後の結果は
#: 見ていない）。値動きの作りは実験137・138 の作りものの世界と同じで、向きの平均 λ と幅の平均 η だけを、前向きの期間の候補の全部
#: （実験141 で見た数: 指値に届いた 31.8%・大負け 10.6%・プラスの場面のある取引のうち大負け 6.2%・大負けの場面の多い 3つの月で
#: 27.8%（40か月））に近づけた。市場の動き・月ごとのぶれの大きさは作りものの数（その期間の値動きからは決めていない）
WORLD_N = 4863
WORLD_START, WORLD_END = "2021-05-06", "2023-06-30"
WORLD_NEAR = 0.07
RULER_WORLDS: Tuple[Tuple[str, Dict], ...] = (
    ("取引どうしが独立な世界（実験141 の物差しと同じ作り）", {"mu_lam": 0.04, "mu_eta": 0.15}),
    ("市場全体の日々の動きと、同じ月の取引に共通の向き・幅のぶれがある世界（月の偏りを前向きの期間に近づけた）",
     {"market_sd": 0.01, "month_lam": 0.15, "month_eta": 0.2, "mu_lam": 0.10, "mu_eta": -0.15}),
    ("月の偏りがもっと強い世界",
     {"market_sd": 0.01, "month_lam": 0.5, "month_eta": 0.3, "mu_lam": 0.16, "mu_eta": -0.3}),
)
#: 物差しの確かめの線を当てる世界
RULER_LINE_WORLDS: Tuple[int, ...] = (0, 1)
RULER_BOOT = 400
RULER_SEED = 1_420_000
#: 物差しの確かめの線（実験141 と同じ）: 標準誤差の平均 ÷ 世界ごとの散らばり の下限・同じ良さの点どうしで「2倍を超える」割合の上限（%）
RULER_SE_RATIO = E1.RULER_SE_RATIO
RULER_FALSE = E1.RULER_FALSE

DATA_DIR = E135.DATA_DIR
log = E.log
stamp = E.stamp
_num = E8._num
_pct = E1._pct
_auc = E1._auc
_pt = E1._pt


# --------------------------------------------------------------------------- 期間・対象

def half_year(month: np.ndarray) -> np.ndarray:
    """選定日の月（年 × 12 + 月）→ 半年の期間の名前（1〜6月が H1、7〜12月が H2。実験134 の period_of と同じ付け方）。"""
    m = np.asarray(month, dtype=np.int64)
    y = (m - 1) // 12
    mo = m - 12 * y
    return np.array([f"{a}H{1 if b <= 6 else 2}" for a, b in zip(y.tolist(), mo.tolist())], dtype=object)


def month_name(m: int) -> str:
    """選定日の月（年 × 12 + 月）→ 「2021-05」。"""
    y = (int(m) - 1) // 12
    return f"{y}-{int(m) - 12 * y:02d}"


def early_split(T) -> Tuple[np.ndarray, Dict]:
    """
    その期間の取引（真偽）: どの前向きの期間にも入っておらず、選定日の月が前向きの期間の最初の月より前の取引。
    ほかに、前向きの期間の取引の数・どちらにも入らない取引（前向きの期間の最初の月より後で、どの期間にも入らない）の数を返す。
    """
    period = np.asarray(T.period, dtype=object)
    month = np.asarray(T.month, dtype=np.int64)
    fwd = period != ""
    if not fwd.any():
        raise ValueError("前向きの期間の取引が無い")
    first = int(month[fwd].min())
    early = ~fwd & (month < first)
    return early, {"first_forward": first, "forward": int(fwd.sum()), "early": int(early.sum()),
                   "later": int((~fwd & ~early).sum())}


def early_sets(T, plan: List[Dict]) -> Dict[str, np.ndarray]:
    """
    対象（取引の真偽）: 候補の全部 = その期間の取引の全部、惜しい帯以上（参考）= 最初の前向きの期間の「過去の同じ対象の取引」。
    """
    early, _ = early_split(T)
    sp0 = min(plan, key=lambda sp: str(sp["period"]))
    near = np.zeros(len(T), dtype=bool)
    near[np.asarray(sp0["past_set"], dtype=np.int64)] = True
    if (near & ~early).any():
        raise ValueError("惜しい帯以上（参考）に、その期間でない取引がある")
    return {SET_ALL: early, SET_NEAR: near}


# --------------------------------------------------------------------------- 点

def score_tables(T, loss: float = LOSS) -> Dict[str, np.ndarray]:
    """
    点の表（名前 → (行, HOLD − 1)。高いほど危ない）。dist = 式（loss の線までの対数の距離 ÷（ŝ × √残りの日数）。ŝ の測れない
    取引は NaN）、rough = ŝ、gain = −含み益、days = 残りの日数。loss = −10% なら、式は実験141 の dist_score と同じ。
    """
    shape = np.asarray(T.gain).shape
    left = (HOLD - np.arange(1, HOLD)).astype(float)
    s = np.asarray(T.s, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        dist = -(np.asarray(T.x) - float(np.log1p(loss / 100.0))) / (s[:, None] * np.sqrt(left)[None, :])
    return {"dist": dist, "rough": np.broadcast_to(s[:, None], shape).copy(), "gain": -np.asarray(T.gain, dtype=float),
            "days": np.broadcast_to(left[None, :], shape).copy()}


# --------------------------------------------------------------------------- 集計

def scene_block(T, rows: np.ndarray, scene: np.ndarray, scores: Dict[str, np.ndarray], loss: float = LOSS,
                shares: Sequence[float] = SHARES, reps: int = N_BOOT, seed: int = BOOT_SEED) -> Dict:
    """rows の取引の scene の場面で、実験141 の risk_block を回す（場面の単位。差は 式 − 相手。期間は半年ごと）。"""
    i, j = np.nonzero(np.asarray(scene, dtype=bool) & np.asarray(rows, dtype=bool)[:, None])
    y = E1.event_of(T, loss)[i]
    sc = {name: np.asarray(v, dtype=float)[i, j] for name, v in scores.items()}
    return E1.risk_block(sc, y, T.month[i], i, T.hit_day[i] <= HOLD, T.R[i, 0], E1.gain_band(T.gain[i, j]), E8.band_of(j + 1),
                         shares, reps, seed, main=MAIN, period=half_year(T.month[i]))


def trade_block(T, rows: np.ndarray, scene: np.ndarray, scores: Dict[str, np.ndarray], loss: float = LOSS,
                shares: Sequence[float] = SHARES, reps: int = N_BOOT, seed: int = BOOT_SEED) -> Dict:
    """取引の単位の読み: rows の取引のうち scene の場面のある取引を、最初の場面の点で比べる（1取引 1回）。"""
    scene = np.asarray(scene, dtype=bool)
    idx = np.flatnonzero(np.asarray(rows, dtype=bool) & scene.any(axis=1))
    k1 = E8.first_day(scene[idx])
    sc = {name: np.asarray(v, dtype=float)[idx, k1 - 1] for name, v in scores.items()}
    return E1.risk_block(sc, E1.event_of(T, loss)[idx], T.month[idx], idx, T.hit_day[idx] <= HOLD, T.R[idx, 0],
                         E1.gain_band(T.gain[idx, k1 - 1]), E8.band_of(k1), shares, reps, seed, main=MAIN,
                         period=half_year(T.month[idx]))


def judge(block: Dict, rival: str = RIVAL, z: float = Z, min_events: int = MIN_EVENTS) -> Dict:
    """
    判定（候補の全部・プラスの場面の集計 block に当てる）。a = 大負けで終わった取引が min_events 件以上、b = 順位の当たり具合の
    差（式 − 荒さ）が z × SE を超えて正なら「当たる」、z × SE を超えて負なら「負ける」、どちらでもなければ「当たるとは言えない」。
    a を外せば「判定できない」。ちょうど z 倍は超えたと数えない。
    """
    enough = bool(block.get("event_trades", 0) >= min_events and block.get("diff"))
    zz = float(block["diff"][rival]["z"]) if enough else float("nan")
    win = bool(np.isfinite(zz) and zz > z)
    lose = bool(np.isfinite(zz) and zz < -z)
    if not enough:
        text = f"判定できない（大負けで終わった取引が {min_events}件に満たない）"
    elif win:
        text = TEXTS["win"]
    elif lose:
        text = TEXTS["lose"]
    else:
        text = TEXTS["none"]
    return {"enough": enough, "z": zz, "win": win, "lose": lose, "ok": bool(enough and win), "text": text}


def count_sets(T, sets: Dict[str, np.ndarray]) -> Dict:
    """件数（その後の結果は使わない）。対象ごとの取引・場面の種類ごとの場面と取引・半年の期間ごと・月の数・含み益の帯ごとの場面。"""
    ok = np.isfinite(np.asarray(T.s, dtype=float))
    kinds = {"plus": E1.plus_table(T), "minus": E1.minus_table(T), "open": E1.open_table(T)}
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
        c["half"] = [{"period": p, "trades": int((mm & (hy == p)).sum()),
                      "plus_trades": int((mm & (hy == p) & kinds["plus"].any(axis=1)).sum()),
                      "plus_scenes": int(kinds["plus"][mm & (hy == p)].sum())} for p in sorted(set(hy[mm].tolist()))]
        out[name] = c
    return out


def run(T, sets: Dict[str, np.ndarray], reps: int = N_BOOT, boot_seed: int = BOOT_SEED,
        note: Callable[[str], None] = E._quiet) -> Dict:
    """一通り（その後の結果を使う）。sets = 対象の名前 → 取引の真偽（その期間の取引。ŝ の測れない取引は、ここで外す）。"""
    ok = np.isfinite(np.asarray(T.s, dtype=float))
    S = {name: np.asarray(m, dtype=bool) & ok for name, m in sets.items()}
    plus, minus, every = E1.plus_table(T), E1.minus_table(T), E1.open_table(T)
    kinds = {"plus": plus, "minus": minus, "open": every}
    sc = score_tables(T)
    res: Dict = {
        "decided": {"judged": JUDGED, "main": MAIN, "rival": RIVAL, "reads": list(READS), "scores": dict(SCORES), "loss": LOSS,
                    "events": {k: v for k, v in EVENTS}, "shares": list(SHARES), "z": Z, "min_events": MIN_EVENTS, "boot": reps,
                    "boot_seed": boot_seed, "limit": LIMIT, "hold": HOLD, "forward_141": FORWARD_141},
        "counts": count_sets(T, sets),
        "events": {name: E1.event_counts(T, m, plus) for name, m in S.items()},
        "scene": {}, "trade": {}, "warn": {}, "judge": {}, "others": {},
    }
    for name, rows in S.items():
        res["scene"][name] = {kind: scene_block(T, rows, m, sc, LOSS, SHARES, reps, boot_seed) for kind, m in kinds.items()}
        res["trade"][name] = trade_block(T, rows, plus, sc, LOSS, SHARES, reps, boot_seed)
        res["warn"][name] = {f"{share:g}": {s: E1.warn_counts(T, rows, plus, sc[s], share) for s in WARN_SCORES}
                             for share in SHARES}
        res["judge"][name] = judge(res["scene"][name]["plus"])
        note(f"{name}: 集計した")
    # 大負けの線を変えたとき（参考。候補の全部・プラスの場面。式は、その線までの距離に替える）
    for key, loss in EVENTS[1:]:
        res["others"][key] = {"loss": loss, "scene": scene_block(T, S[JUDGED], plus, score_tables(T, loss), loss, SHARES, reps,
                                                                 boot_seed)}
    blk = res["scene"][JUDGED]["plus"]
    v = dict(res["judge"][JUDGED])
    d = blk.get("diff", {})
    v["reads"] = {r: bool(r in d and np.isfinite(d[r]["z"]) and d[r]["z"] > Z) for r in READS}
    cd = blk.get("cap_diff", {})
    v["top"] = bool(all(k in cd and RIVAL in cd[k] and cd[k][RIVAL]["diff"] > 0 for k in ("0.1", "0.25")))
    wi = blk.get("within", {})
    v["within"] = {kind: bool(wi.get(kind) and np.isfinite(wi[kind][MAIN]["z"]) and wi[kind][MAIN]["z"] > Z)
                   for kind in ("gain", "cell")}
    tb = res["trade"][JUDGED]
    v["trade_same_sign"] = (bool(np.sign(tb["diff"][RIVAL]["diff"]) == np.sign(d[RIVAL]["diff"]))
                            if tb.get("diff") and d else None)
    ups = blk.get("period_ups", {}).get(RIVAL)
    v["periods"] = ups
    v["periods_half"] = bool(ups is not None and ups[1] > 0 and 2 * ups[0] >= ups[1])
    res["verdict"] = v
    return res


# --------------------------------------------------------------------------- 表示

def _diff_text(d: Dict) -> str:
    return f"{_pt(d['diff'])}（標準誤差 {_pt(d['se']).lstrip('+')}・{_num(d['z'])}倍）"


def _report_block(title: str, b: Dict, full: bool = True) -> None:
    log(f"\n  ● {title}: 場面 {b['n']:,}個（取引 {b['trades']:,}件）・大負けの場面 {b['events']:,}個（取引 {b['event_trades']:,}件）・"
        f"場面のうち {_pct(b['rate'])}")
    if not b["auc"]:
        log("      （大負けの場面か、そうでない場面が無いので、比べられない）")
        return
    log("      順位の当たり具合（50% = でたらめ）: " + " / ".join(
        f"{SCORE_JA[s]} {_auc(a['auc'])}（±{_pt(a['se']).lstrip('+')}）" for s, a in b["auc"].items()))
    log("      差（式 − 相手）: " + " / ".join(
        f"{SCORE_JA[r]} {_diff_text(d)}{'【判定】' if r == RIVAL else ''}" for r, d in b["diff"].items()))
    log(f"      月: {b['months']}か月のうち、大負けの場面のある月は {b['event_months']}か月。大負けの場面の多い 3つの月で、大負けの場面の "
        f"{_pct(b['top3'])}")
    if b.get("periods"):
        log("      期間ごとの順位の当たり具合（" + " / ".join(SCORE_JA[s] for s in (MAIN, RIVAL) + READS)
            + "。かっこは大負けの取引の数）: " + "・".join(
                f"{r['period']} " + (" / ".join(_auc(r["auc"][s]) for s in (MAIN, RIVAL) + READS) if r["auc"] else "—")
                + f"（{r['event_trades']}件）" for r in b["periods"]))
        log("      式が相手を上回った期間: " + " / ".join(f"{SCORE_JA[r]} {u[0]}/{u[1]}" for r, u in b["period_ups"].items()))
    for key, by in b["cap"].items():
        log(f"      警告を場面の {float(key) * 100:g}% に出したとき（{by[MAIN]['flagged']:,.0f}個）の、捕まえた割合 / 警告の出た場面のうち"
            f"大負けで終わった割合 / 待てば届いた割合:")
        for s, c in by.items():
            extra = ""
            if s != MAIN:
                x = b["cap_diff"][key][s]
                extra = f"・式との差 {_num(x['diff'], 1)}pt（標準誤差 {_num(x['se'], 1, False)}pt・{_num(x['z'])}倍）"
            log(f"        {SCORE_JA[s]}: {_pct(c['capture'])} / {_pct(c['hit_rate'])} / {_pct(c['reach'])}（警告の出た取引 "
                f"{c['trades']:,}件）{extra}")
    if not full:
        return
    for kind, ja in (("gain", "含み益の帯をそろえた"), ("cell", "含み益の帯 × 日の帯をそろえた")):
        w = b["within"][kind]
        log(f"      {ja}順位の当たり具合: " + " / ".join(
            f"{SCORE_JA[s]} {_auc(a['auc'])}（50% との差 ÷ 標準誤差 {_num(a['z'])}）" for s, a in w.items()
            if not (s == "gain" and kind == "gain") and not (s == "days" and kind == "cell")))
        log("        差（式 − 相手）: " + " / ".join(f"{SCORE_JA[r]} {_diff_text(d)}" for r, d in b["within_diff"][kind].items()
                                                  if np.isfinite(d["diff"])))


def report_counts(T, sets: Dict[str, np.ndarray], info: Dict, split: Dict, counts: Optional[Dict] = None) -> Dict:
    """件数（その後の結果は出さない）。"""
    p = info["paths"]
    counts = count_sets(T, sets) if counts is None else counts
    log("\n■ 確かめ（件数。その後の結果は出さない）")
    log(f"  候補（6本の out-of-fold がそろう行）{p['rows']:,}件 → 値動きがそろう取引 {p['ok']:,}件。選定日 {info['first']} 〜 {info['last']}")
    log(f"  前向きの期間の最初の月 {month_name(split['first_forward'])}・前向きの期間の取引 {split['forward']:,}件・その期間（それより前）の取引 "
        f"{split['early']:,}件・どちらにも入らない取引 {split['later']:,}件")
    kinds = (("plus", "プラスの場面"), ("minus", "含み損の場面"), ("open", "全部の場面"))
    for name, c in counts.items():
        log(f"  {name}: {c['rows']:,}件（ŝ が測れない {c['no_scale']:,}件を外して {c['used']:,}件。選定日 {c['first']} 〜 {c['last']}・"
            f"{c['months']}か月）。" + " / ".join(f"{ja} {c[k]['scenes']:,}個（取引 {c[k]['trades']:,}件）" for k, ja in kinds))
        log("      含み益の帯ごとの場面: " + " / ".join(f"{E1.band_name(a)} {c['open']['bands'][a]:,}個" for a in range(E1.N_BANDS)))
        log("      半年の期間ごと（取引・プラスの場面のある取引・プラスの場面）: " + " / ".join(
            f"{h['period']} {h['trades']:,}件・{h['plus_trades']:,}件・{h['plus_scenes']:,}個" for h in c["half"]))
    return counts


def report(res: Dict) -> None:
    d = res["decided"]
    judged = d["judged"]
    kinds = {"plus": "プラスの場面", "minus": "含み損の場面（参考）", "open": "全部の場面（参考）"}
    log("\n■ 1. 大負けで終わった取引の数（その期間）")
    for name, e in res["events"].items():
        log(f"  {name}: {e['rows']:,}件のうち、指値に届いた {e['reach']:,}件・大負け（{EVENT_JA['big']}）{e['events']:,}件。大負けのうち、"
            f"プラスで引けた日のあった取引 {e['events_with_plus']:,}件・1日も無かった取引 {e['events_without_plus']:,}件"
            f"（プラスの場面のある取引は {e['with_plus']:,}件）")
    log(f"\n■ 2. 判定（{judged}・プラスの場面。順位の当たり具合の差 = 式 − 荒さ）")
    v = res["verdict"]
    blk = res["scene"][judged]["plus"]
    _report_block(f"{judged}・{kinds['plus']}【判定】", blk)
    if blk["diff"]:
        x = blk["diff"][RIVAL]
        log(f"  b  式 − {SCORE_JA[RIVAL]}: {_diff_text(x)}（標準誤差は 式 {_pt(x['se_lin']).lstrip('+')}・引き直し "
            f"{_pt(x['se_boot']).lstrip('+')} の大きいほう）→ {'○' if v['win'] else ('× 負' if v['lose'] else '×')}")
    log(f"  a  大負けで終わった取引（プラスの場面のあるもの）{blk['event_trades']:,}件（{d['min_events']}件以上 → "
        f"{'○' if v['enough'] else '×'}）")
    log(f"  → 判定: 「{v['text']}」")
    for r in d["reads"]:
        if blk["diff"]:
            log(f"     読み: 式 − {SCORE_JA[r]} {_diff_text(blk['diff'][r])} → {'2倍を超える' if v['reads'][r] else '2倍を超えない'}")
    log("     読み: 警告を 1割・4件に1件に置いたときの、捕まえた割合の差（式 − 荒さ）がどちらも正か → " + ("○" if v["top"] else "×"))
    if blk["auc"]:
        for kind, ja in (("gain", "含み益の帯"), ("cell", "含み益の帯 × 日の帯")):
            w = blk["within"][kind][MAIN]
            log(f"     読み: {ja}をそろえた、式の順位の当たり具合 {_auc(w['auc'])}（50% との差 ÷ 標準誤差 {_num(w['z'])}）→ "
                f"{'2倍を超えて 50% より上' if v['within'][kind] else '50% より上とは言えない'}")
    if v["trade_same_sign"] is not None:
        tx = res["trade"][judged]["diff"][RIVAL]
        log(f"     読み: 取引の単位の 式 − 荒さ {_diff_text(tx)} → 場面の単位と向きが{'同じ' if v['trade_same_sign'] else '違う'}")
    if v["periods"] is not None:
        log(f"     読み: 式が荒さを上回った半年の期間 {v['periods'][0]}/{v['periods'][1]} → "
            f"{'半分以上' if v['periods_half'] else '半分に満たない'}")
    log("\n■ 3. 警告の出た取引の数え上げ（候補の全部・プラスの場面。平均は出さない）")
    for key, by in res["warn"][judged].items():
        log(f"  警告を場面の {float(key) * 100:g}% に出したとき:")
        for s, w in by.items():
            log(f"    {SCORE_JA[s]}: 取引 {w['trades']:,}件のうち、警告が1日でも出た {w['warned']:,}件。その内訳 = 大負け {w['caught']:,}件"
                f"（大負け {w['events']:,}件のうち）・待てば届いた {w['reach_warned']:,}件（届いた {w['reach']:,}件のうち）・どちらでもない "
                f"{w['other_warned']:,}件")
            if s == MAIN:
                log("        大負けで終わって警告の出た取引の、最初に警告の出た日: "
                    + " / ".join(f"{E1.day_name(a)} {n:,}件" for a, n in enumerate(w["first_day"]))
                    + "・その日の含み益: " + " / ".join(f"{E1.band_name(a)} {n:,}件" for a, n in enumerate(w["first_gain"]) if n))
    log("\n■ 4. 参考の対象・場面（判定に使わない）")
    for name, by in res["scene"].items():
        for kind, b in by.items():
            if name == judged and kind == "plus":
                continue
            _report_block(f"{name}・{kinds[kind]}", b, full=(kind == "plus"))
            if kind == "plus":
                log(f"      同じ線を当てると: 「{res['judge'][name]['text']}」（参考）")
    log("\n■ 5. 取引の単位の読み（プラスで引けた最初の日の点で比べる。1取引 1回。参考）")
    for name, b in res["trade"].items():
        _report_block(f"{name}", b, full=False)
    log("\n■ 6. 大負けの線を変えたとき（候補の全部・プラスの場面。参考）")
    for key, o in res["others"].items():
        _report_block(f"大負け = 最終損益が {EVENT_JA[key]}", o["scene"], full=False)
    log("\n■ 7. 実験141 の前向きの期間（選定日 2023年7月〜）と並べる（順位の当たり具合。並べるだけ）")
    here = {"候補の全部・プラスの場面": res["scene"][SET_ALL]["plus"], "惜しい帯以上・プラスの場面": res["scene"][SET_NEAR]["plus"],
            "候補の全部・取引の単位": res["trade"][SET_ALL], "惜しい帯以上・取引の単位": res["trade"][SET_NEAR]}
    for key, fw in d["forward_141"].items():
        b = here.get(key)
        now = " / ".join(f"{SCORE_JA[s]} {_auc(b['auc'][s]['auc'])}" for s in fw) if b and b["auc"] else "—"
        log(f"  {key}: その期間 {now}・前向きの期間 " + " / ".join(f"{SCORE_JA[s]} {x:.1f}%" for s, x in fw.items()))
    log("\n" + "=" * 78)
    log(f"判定: 「{v['text']}」")
    log("=" * 78)


# --------------------------------------------------------------------------- 物差しの確かめ（作りものの世界）

def early_world(n: int = WORLD_N, seed: int = 0, market_sd: float = 0.0, month_lam: float = 0.0, month_eta: float = 0.0,
                near: float = WORLD_NEAR, nu: float = E8.WORLD_NU, kappa: float = E8.WORLD_KAPPA, beta: float = E7.WORLD_BETA,
                mu_eta: float = E8.WORLD["mu_eta"], mu_lam: float = E8.WORLD["mu_lam"], start: str = WORLD_START,
                end: str = WORLD_END) -> Tuple["E8.Trades", Dict[str, np.ndarray]]:
    """
    その期間に合わせた作りものの取引（実験138 の synth_world と同じ値動きの作り。選定日は start 〜 end の営業日から一様に選ぶ）。
    選定日の終値から j 本目の日足は r_j = ŝ × λ_i + ŝ × e^{η_i} × d_j × （標準の t_ν）+ m_t（t = その日の営業日）。
      month_lam・month_eta > 0 なら、選定日が同じ月の取引の λ・η に、月ごとの共通のぶれ（正規）を足す（実験137 の作りと同じ）
      market_sd > 0 なら、市場全体の日々の動き m_t（営業日ごとに 1つの正規。その日に持っている取引の全部に同じだけ足す）を入れる。
        選定日の近い取引は、同じ日の動きを多く分け合う（月をまたいでも分け合う）
    返すのは取引の表（期間の名前は全部 ""）と、対象（候補の全部 = 全部、惜しい帯以上 = でたらめに付けた印で割合 near）。
    """
    Wd = E8.WORLD
    rng = np.random.default_rng(seed)
    sel = pd.bdate_range(start, end)
    days = pd.bdate_range(sel[0], periods=len(sel) + HOLD + 1)
    at = np.sort(rng.integers(0, len(sel), size=n))
    date = days.values[at]
    s = np.maximum(np.exp(np.log(Wd["s_median"]) + Wd["sd_log_s"] * rng.standard_normal(n)), E8.SCALE_FLOOR)
    ls = np.log(s)
    pick = np.random.default_rng([seed, 142]).random(n)
    eta_i = mu_eta + beta * (ls - ls.mean()) + Wd["sd_eta"] * rng.standard_normal(n)
    lam_i = mu_lam + Wd["sd_lam"] * rng.standard_normal(n)
    stamp_d = pd.to_datetime(date)
    month = (stamp_d.year * 12 + stamp_d.month).to_numpy()
    if month_lam > 0 or month_eta > 0:
        _, inv = np.unique(month, return_inverse=True)
        shock = np.random.default_rng([seed, 1421]).standard_normal((2, int(inv.max()) + 1))
        lam_i = lam_i + month_lam * shock[0][inv]
        eta_i = eta_i + month_eta * shock[1][inv]
    d = E7.world_shape(HOLD)
    z = rng.standard_normal((n, HOLD))
    w = np.ones((n, HOLD)) if np.isinf(nu) else rng.chisquare(nu, size=(n, HOLD)) / nu
    sd = s[:, None] * np.exp(eta_i)[:, None] * d[None, :] / np.sqrt(w)
    r = (s * lam_i)[:, None] + sd * z
    if market_sd > 0:
        mkt = market_sd * np.random.default_rng([seed, 1422]).standard_normal(len(days))
        r = r + mkt[at[:, None] + np.arange(1, HOLD + 1)[None, :]]
        sd = np.sqrt(sd ** 2 + market_sd ** 2)
    x = np.concatenate([np.zeros((n, 1)), np.cumsum(r, axis=1)], axis=1)
    y = rng.exponential(1.0, size=(n, HOLD)) * kappa * sd ** 2 / 2.0
    high = (x[:, :-1] + x[:, 1:] + np.sqrt((x[:, 1:] - x[:, :-1]) ** 2 + 4.0 * y)) / 2.0
    opn = x[:, :-1]
    with np.errstate(over="ignore"):
        C = np.clip(1000.0 * np.exp(x), 1e-200, 1e200)
        Hh = np.clip(1000.0 * np.exp(high), 1e-200, 1e200)
        Oo = np.clip(1000.0 * np.exp(opn), 1e-200, 1e200)
    width = PRE + 1 + HOLD
    pad = np.full((n, PRE + 1), 1000.0)
    Cw = np.column_stack([pad, C[:, 1:]])
    Ow = np.column_stack([pad, Oo])
    Hw = np.column_stack([pad, Hh])
    Lw = np.column_stack([pad, np.minimum(Oo, C[:, 1:]) * 0.999])
    keys = pd.DataFrame({"Code": [f"S{i % 700:04d}" for i in range(n)], "Date": stamp_d, "_row": np.arange(n)})
    end_d = days.values[at + HOLD]
    P = E131.Paths(keys, Ow, Hw, Lw, Cw, np.full((n, width), 1000.0), np.ones((n, HOLD + 1)), np.full(n, 1000.0),
                   np.full(n, 2.0), end_d)
    T = E8.trades_from_paths(P, s, month, np.full(n, "", dtype=object))
    return T, {SET_ALL: np.ones(n, dtype=bool), SET_NEAR: pick < near}


def _ruler_one(job) -> Dict:
    seed, kw, reps, n = job
    T, sets = early_world(n, seed, **kw)
    rows = sets[SET_ALL] & np.isfinite(T.s)
    plus = E1.plus_table(T)
    sc = score_tables(T)
    # 同じ良さの点どうし: 式に、同じ大きさの別々の雑音を足した 2つの点（差の本当の値は 0）
    i, j = np.nonzero(plus & rows[:, None])
    rng = np.random.default_rng([seed, 142])
    base = sc[MAIN][i, j]
    sd = float(base.std())
    twin_a, twin_b = np.full(plus.shape, np.nan), np.full(plus.shape, np.nan)
    twin_a[i, j] = base + sd * rng.standard_normal(len(i))
    twin_b[i, j] = base + sd * rng.standard_normal(len(i))
    blk = scene_block(T, rows, plus, sc, LOSS, (0.25,), reps, seed)
    twin = scene_block(T, rows, plus, {MAIN: twin_a, "twin": twin_b}, LOSS, (0.25,), reps, seed)
    out = {"n": blk["n"], "events": blk["events"], "event_trades": blk["event_trades"], "rate": blk["rate"],
           "event_months": blk.get("event_months", np.nan), "top3": blk.get("top3", np.nan), "text": judge(blk)["text"]}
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
    物差しの確かめ（作りものの世界を n 回ずつ。実データは読まない）。候補の全部・プラスの場面で、順位の当たり具合の差
    （式 − 相手）の本当の値（n 回の平均）・世界ごとの散らばり・1回の中で出した標準誤差の平均・「2倍を超える」割合を数える。
    「同じ良さの点どうし」（式に、同じ大きさの別々の雑音を足した 2つの点）では、差の本当の値は 0。線は line の世界に当てる。
    """
    out: Dict = {"n": n, "reps": reps, "seed": seed, "z": Z, "trades": int(trades), "line": [int(i) for i in line], "worlds": {}}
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
                   "shape": {k: float(np.nanmean(g(k))) for k in ("n", "events", "event_trades", "rate", "event_months", "top3")},
                   "auc": {s: float(np.nanmean(g(f"auc_{s}"))) for s, _ in SCORES}, "parts": {}, "caps": {},
                   "texts": {t: int(sum(r["text"] == t for r in runs)) for t in sorted({r["text"] for r in runs})}}
        for r in (RIVAL,) + READS + ("twin",):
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
    ja = {**{r: f"式 − {x}" for r, x in SCORE_JA.items()}, "twin": "同じ良さの点どうし（本当の差は 0）"}
    for w in out["worlds"].values():
        h = w["shape"]
        log(f"\n  ● {w['ja']}{'' if w['line'] else '（参考。線には入れない）'}")
        log(f"    世界の姿: プラスの場面 {h['n']:.0f}個・大負けの場面 {h['events']:.0f}個（取引 {h['event_trades']:.0f}件）・場面のうち "
            f"{h['rate']:.1f}%・大負けの場面のある月 {h['event_months']:.1f}か月・多い 3つの月の割合 {h['top3']:.1f}%")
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
        f"（式 − 荒さ・同じ良さの点どうし）→ いちばん小さい "
        f"{out['min_ratio']:.2f}倍 → {'○' if out['pass_se'] else '×'}")
    log(f"  線: 同じ良さの点どうしで「2倍を超える」（正か負）の割合が {RULER_FALSE:g}% 以下 → {out['false']:.1f}% → "
        f"{'○' if out['pass_false'] else '×'}")


# --------------------------------------------------------------------------- 部品の確かめ

def parts_check(note: Callable[[str], None] = log, seed: int = 7) -> bool:
    """部品の確かめ（小さい作りものの世界。実データは読まない）。全部そろえば True。"""
    rows: List[Tuple[str, bool]] = []
    T, sets = early_world(1500, seed, **RULER_WORLDS[1][1])
    sc = score_tables(T)
    rows.append(("式の点（−10% の線）が、実験141 の dist_score と同じ",
                 bool(np.array_equal(sc["dist"], E1.dist_score(T), equal_nan=True))))
    x = T.x
    left = np.sqrt(HOLD - np.arange(1, HOLD, dtype=float))[None, :]
    above = x > E1.LOG_CUTS[0][1]
    rows.append(("式の点: −距離 ÷（ŝ × √残りの日数）。線より上の場面では、荒いほど・残りの日数が多いほど高い",
                 bool(np.nanmax(np.abs(sc["dist"] * T.s[:, None] * left + (x - E1.LOG_CUTS[0][1]))) < 1e-9
                      and (score_tables(_scaled(T, 1.5))["dist"][above] > sc["dist"][above]).all()
                      and (np.diff(-(np.full((1, HOLD - 1), 0.05) / left), axis=1) < 0).all())))
    m = np.array([24257, 24258, 24259, 24264, 24270, 24282])
    rows.append(("半年の名前: 2021-05・06 → 2021H1、2021-07・12 → 2021H2、2022-06 → 2022H1、2023-06 → 2023H1",
                 bool(half_year(m).tolist() == ["2021H1", "2021H1", "2021H2", "2021H2", "2022H1", "2023H1"]
                      and month_name(24257) == "2021-05" and month_name(24264) == "2021-12")))
    Tw, plan, _ = E8.synth_world(2500, seed, near=0.3, passed=0.08, min_past=300, start="2023-01-02", end="2024-12-31")
    early, info = early_split(Tw)
    es = early_sets(Tw, plan)
    fwd = np.asarray(Tw.period) != ""
    rows.append(("その期間: 前向きの期間の最初の月より前・どの期間にも入らない取引。最初の期間の過去の同じ対象の取引は、その期間の中",
                 bool(early.any() and not (early & fwd).any() and (np.asarray(Tw.month)[early] < info["first_forward"]).all()
                      and info["early"] + info["forward"] + info["later"] == len(Tw) and not (es[SET_NEAR] & ~early).any()
                      and es[SET_NEAR].sum() == len(min(plan, key=lambda sp: sp["period"])["past_set"]))))
    plus, minus, every = E1.plus_table(T), E1.minus_table(T), E1.open_table(T)
    rows.append(("場面: プラスと含み損で全部の場面を分ける・指値に届いた日より後は場面にしない",
                 bool(np.array_equal(plus | minus, every) and not (plus & minus).any()
                      and not (every & (np.arange(1, HOLD)[None, :] >= T.hit_day[:, None])).any())))
    y = E1.event_of(T)
    rows.append(("大負け: 指値に届いた取引は大負けにならない・最終損益が −10% 以下の取引と同じ",
                 bool(not (y & (T.hit_day <= HOLD)).any() and np.array_equal(y, T.R[:, 0] <= LOSS))))
    loud, _ = early_world(1500, seed, market_sd=0.2)
    flat, _ = early_world(1500, seed)
    day = world_days(1500, seed)
    r_m, r_f = np.log(loud.C[:, 1] / loud.C[:, 0]), np.log(flat.C[:, 1] / flat.C[:, 0])
    rows.append(("市場の動き: 同じ日に選定した取引の 1日目の値動きは、市場の動きを大きく入れた世界では一緒に動き、入れない世界では"
                 "動かない", bool(same_day_corr(day, r_m) > 0.5 and abs(same_day_corr(day, r_f)) < 0.1)))
    a = scene_block(T, sets[SET_ALL], plus, sc, LOSS, SHARES, 50, 3)
    swapped = scene_block(T, sets[SET_ALL], plus, {"dist": sc["rough"], "rough": sc["dist"], "gain": sc["gain"], "days": sc["days"]},
                          LOSS, SHARES, 50, 3)
    rows.append(("差は 式 − 相手（式と荒さを入れ替えると、差の符号が逆・標準誤差は同じ）",
                 bool(abs(a["diff"]["rough"]["diff"] + swapped["diff"]["rough"]["diff"]) < 1e-12
                      and abs(a["diff"]["rough"]["se_lin"] - swapped["diff"]["rough"]["se_lin"]) < 1e-12)))
    fake = lambda zz, ev: {"event_trades": ev, "diff": {"rough": {"z": zz}}}      # noqa: E731
    rows.append(("判定: 2倍を超えて正 → 当たる・2倍を超えて負 → 負ける・ちょうど 2倍は超えない・30件に満たなければ判定できない",
                 bool(judge(fake(2.01, 30))["text"] == TEXTS["win"] and judge(fake(-2.01, 30))["text"] == TEXTS["lose"]
                      and judge(fake(2.0, 30))["text"] == TEXTS["none"] and judge(fake(-2.0, 30))["text"] == TEXTS["none"]
                      and judge(fake(5.0, 29))["text"].startswith("判定できない"))))
    res = run(T, sets, reps=60)
    texts = set(TEXTS.values())
    rows.append(("一通り: 判定の言葉が決めた中にある・候補の全部と惜しい帯以上が集計される・大負けの線を変えた参考がある",
                 bool((res["verdict"]["text"] in texts or res["verdict"]["text"].startswith("判定できない"))
                      and set(res["scene"]) == {SET_ALL, SET_NEAR} and set(res["others"]) == {"big5", "big15"})))
    note("\n■ 部品の確かめ（小さい作りものの世界）")
    for name, okk in rows:
        note(f"  {'○' if okk else '×'} {name}")
    done = all(okk for _, okk in rows)
    note(f"  → {'全部そろった' if done else 'そろわないものがある'}（{sum(okk for _, okk in rows)}/{len(rows)}）")
    return done


def _scaled(T, k: float):
    """ŝ を k 倍にした取引の表（部品の確かめ用）。"""
    return E8.Trades(C=T.C, H=T.H, entry=T.entry, s=T.s * k, R=T.R, hit_day=T.hit_day, month=T.month, period=T.period)


def world_days(n: int, seed: int, start: str = WORLD_START, end: str = WORLD_END) -> np.ndarray:
    """early_world と同じ選定日の番号（start からの営業日の番号。同じ乱数の最初に引く数なので、同じものになる）。"""
    rng = np.random.default_rng(seed)
    return np.sort(rng.integers(0, len(pd.bdate_range(start, end)), size=n))


def same_day_corr(day: np.ndarray, r: np.ndarray) -> float:
    """同じ選定日の取引の組どうしの、値動き r の相関（組の（r − 平均）の積の平均 ÷ r の分散。部品の確かめ用）。"""
    r = np.asarray(r, dtype=float)
    mu, var = float(r.mean()), float(r.var())
    num, cnt = 0.0, 0
    for idx in pd.Series(np.arange(len(r))).groupby(np.asarray(day)).indices.values():
        if len(idx) < 2:
            continue
        v = r[idx] - mu
        num += float((v.sum() ** 2 - (v ** 2).sum()) / 2.0)
        cnt += len(idx) * (len(idx) - 1) // 2
    return num / cnt / var if cnt and var > 0 else float("nan")


# --------------------------------------------------------------------------- 実データ

def load_real(data_dir: str):
    """実データの取引の表・前向きの期間・対象（実験138・141 の読み方）。"""
    return E8.load_real(data_dir)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="実験142: 式（距離 ÷ 荒さ）は、点の成績を出していない期間でも、荒さの目安より当たるか")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--check-only", action="store_true", help="件数だけ（その後の結果は出さない）")
    ap.add_argument("--selfcheck", action="store_true", help="部品の確かめ（作りものの世界。実データは読まない）")
    ap.add_argument("--ruler", type=int, default=0, metavar="N", help="物差しの確かめ: 作りものの世界を N 回ずつ")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--boot", type=int, default=N_BOOT, help="月のブロックのブートストラップの回数")
    ap.add_argument("--out", default=None, help="集計の書き出し先（既定は data-dir の e142.json）")
    args = ap.parse_args(argv)
    out_path = args.out or os.path.join(args.data_dir, "e142.json")

    log("=" * 78)
    log("実験142 式（距離 ÷ 荒さ）は、点の成績を出していない期間（選定日 2021年5月〜2023年6月）でも、買う前の値動きが荒い順より、"
        "大負けになる取引の日を見分けられるか（検証だけ）")
    log(f"  大負け: 今の売り方の最終損益が {EVENT_JA['big']} / 判定の場面: プラスで引けた日（まだ指値に届いていない日）/ 判定の対象: "
        f"その期間の{JUDGED}")
    log(f"  判定: 順位の当たり具合の差（式 − 荒さ）が、標準誤差の {Z:g}倍を超えて正・大負けの取引が {MIN_EVENTS}件以上")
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

    T, plan, _, info = load_real(args.data_dir)
    stamp(f"取引 {len(T):,}件を読んだ")
    sets = early_sets(T, plan)
    _, split = early_split(T)
    counts = report_counts(T, sets, info, split)
    if args.check_only:
        log("\n  （確かめだけ。その後の結果は出していない）")
        return 0
    if os.path.exists(out_path):
        log(f"\n  集計が既にある（{out_path}）。実データの成績を出すのは 1回だけなので、回さない")
        return 1
    res = run(T, sets, reps=args.boot, note=stamp)
    res["population"] = {"info": info, "split": split, "counts": counts}
    report(res)
    write(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
