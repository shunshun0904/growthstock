#!/usr/bin/env python3
"""
実験144: 式（今の終値から −10% までの距離 ÷（買う前の値動きの荒さ × √残りの日数））は、新しいデータ（選定日 2026年11月以降。
どの実験でも成績を出していない取引）でも、買う前の値動きが荒い順より、大負けで終わる取引の日を先に見分けているか
（リスク管理の物差し。売る規則は置かない。平均の損益では比べない。検証だけ。本番の売りのルール・買いの規則・モデル・画面は
変えない）。

経緯（docs/MODEL_ADOPTION_RULES.md §114〜§117）
  式は実験141 で、回す前に決めた読みの相手（「ベイズ推定でなくても同じか」）の 1つとして入れ、結果を見た後で、並べた点の中で
  いちばん高かったので選んだ（惜しい帯以上 80.0%・型 77.5%。候補の全部 81.5%・荒さ 72.7%）。実験142 で、選ぶのに使っていない
  期間（選定日 2021年5月〜2023年6月）で 1回だけ確かめ、判定は「荒さの目安より当たる」（候補の全部 83.6% / 76.7%・差 +6.9pt・
  標準誤差 0.99pt）。ただし、どちらも過去のデータ。運用者の問い（2026-12-11、§116-2「なぜその式なのか、バックテスト的に
  当てはまりがよいだけでは？」）の後の選択（§117「新しいデータで確かめる準備」）で、まだどの実験でも成績を出していない取引で、
  回す前に線を決めて 1回だけ確かめる。
  運用者の選択（2026-12-11、AskUserQuestion）
    判定の対象  候補の全部（実験142 と同じ）
    回すとき    大負けで終わった取引（プラスの場面のあるもの）が 60件たまったら。運用者が声をかけたときに回す（自動では回さない）

台本を作る段で決めたこと（新しいデータの成績を見る前。運用者には聞いていない。§117 に同じことを書いた）

取引の約束・場面・大負け・点（実験141・142 と同じ。e142_formula_early の部品をそのまま使う）
  選定日（0日目）の翌営業日（1日目）の寄りで買う。+10% の指値は毎日置き、高値が届いた日に +10% ちょうどで売れる。届かなければ
  20日目の終値で売る。大負け = この売り方の最終損益が −10% 以下（参考: −5% 以下・−15% 以下）
  プラスの場面【判定】  k日目（1〜19）の引けで、まだ指値に届いておらず、終値の含み益が 0% 超
  式【判定する点】  −（今の終値から −10% までの対数の距離）÷（ŝ × √残りの日数）。荒さ【判定の相手】 ŝ（選定日の終値までの
  60本の日足の値動きの、四分位の幅 ÷ 2）。読み: 含み益が小さい順・残りの日数が多い順

新しいデータ
  6本の out-of-fold がそろう行（実験134〜143 と同じ候補）のうち、選定日が NEW_START（2026-11-01）以降で、値動きがそろう
  （20日目まで日足のある）取引。実験134〜143 の候補は選定日 2026-10-30 まで。週次の再学習が out-of-fold を足すにつれて増える。
  回す時点で値動きのそろう取引を全部使う（60件の時点で切らない。いつ数えても、増えるのは件数だけ）
  対象: 候補の全部【判定】・惜しい帯以上と通った行（参考。実験134 の前向きの期間の付け方。過去の取引の分布で付けた百分位）

判定（新しいデータの候補の全部・プラスの場面で）
  a  大負けで終わった取引（プラスの場面のあるもの）が MIN_EVENTS（60）件以上。満たなければ本番を回さない（件数だけ出して止まる）
  b  順位の当たり具合の差（式 − 荒さ）が、標準誤差の 2倍を超えて正 → 「荒さの目安より当たる」。2倍を超えて負 →
     「荒さの目安に負ける」。どちらでもなければ「荒さの目安より当たるとは言えない」。ちょうど 2倍は超えたと数えない
  標準誤差 = 選定日の月を単位にした式・月のブロックの引き直し・選定日の週を単位にした式・週のブロックの引き直しの 4つのうち
     いちばん大きいもの（引き直し 2,000回・種 144）。新しいデータは 4〜6か月ほどで、月だけではまとまりが少ない（物差しの確かめの
     下ごしらえで、月だけでは、同じ良さの点どうしで 2倍を超える割合が 13% と線を超えた。週だけでは、月の偏りが強い世界で
     標準誤差が小さく出た）

先に決めた読み方（§117 に同じことを書いた）
  1. 結論は判定で書く
  2. 式 − 含み益、式 − 残りの日数 が、標準誤差の 2倍を超えて正でなければ、そう書く
  3. 「当たる」でも、警告を場面の 1割・4件に1件に置いたときの「捕まえた割合」の差（式 − 荒さ）が、どちらも正でなければ、
     「警告を出す側では差が見えない」と書く
  4. 警告の出た場面のうち「大負けで終わった割合」と「待てば +10% に届いた割合」を必ず並べる
  5. 含み益の帯 × 日の帯をそろえた式の順位の当たり具合が、50% を標準誤差の 2倍を超えて上回らなければ、「含み益と残りの日数で
     分かること以上は、見分けていない」と書く
  6. 取引の単位の読み（プラスで引けた最初の日の点）で 式 − 荒さ の向きが違えば、月ごとに式が荒さを上回る月が比べられる月の
     半分に満たなければ、大負けの場面が少ない月にかたまっていれば、そう書く
  7. 実験141 の前向きの期間・実験142 の期間の数と並べる（比べるだけ。判定に使わない）
  8. 「当たるとは言えない」は「式に見分ける力が無い」ではない。見つけられる差の大きさは、物差しの確かめで示す
  9. 参考の数で 2倍を超えるものがあっても、判定は変えない
  10. 画面の案（§116-2。当てていない）の線（★ 余裕 1.61 以下・△ 2.31 以下）で、プラスの場面のうち線より下の割合・その場面の
      うち大負けで終わった割合・待てば +10% に届いた割合を、プラスの場面の全体と並べる（参考。判定に使わない）
  11. 「当たる」が出ても、本番の売り方は変えない。売る決まりも作らない。画面の案を当てるかは、結果の後に運用者に聞く

確かめ（本番の成績を見る前に回す。どれも、実データの「大負けで終わったか」は使わない）
  --selfcheck   部品の確かめ（小さい作りものの世界。実データは読まない）
  --ruler N     物差しの確かめ（実験142 の作りものの世界 3つを、選定日 2026年11月〜2027年10月に置き直し、大負けの取引
                （プラスの場面のあるもの）が 60件たまった日までの取引で判定を N 回ずつ。実データは読まない）
                線（1つ目と 2つ目の世界）: 標準誤差の平均が、世界ごとの散らばりの 0.9倍以上（式 − 荒さ・同じ良さの点どうし）。
                同じ良さの点どうしで「2倍を超える」割合が 10% 以下。満たさなければ、実データは回さず、運用者に聞く
  --check-only  件数だけ（新しいデータの取引・プラスの場面・大負けで終わった取引の数。点の当たり具合は出さない）
  （引数なし）  本番。実データの成績を出すのは 1回だけ（集計が既にあれば回さない。60件に満たなければ回さない）

  python3 research/exp/e144_formula_new.py --selfcheck
  python3 research/exp/e144_formula_new.py --ruler 500
  python3 research/exp/e144_formula_new.py --check-only
  python3 research/exp/e144_formula_new.py
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import live_track as LT  # noqa: E402
import e131_exit_rl as E131  # noqa: E402
import e134_cluster_candidates as E134  # noqa: E402
import e135_cluster_exit as E135  # noqa: E402
import e136_bayes_after_reach as E  # noqa: E402
import e138_exit_before_reach as E8  # noqa: E402
import e141_big_loss_risk as E1  # noqa: E402
import e142_formula_early as E2  # noqa: E402

# --------------------------------------------------------------------------- 決めたこと
HOLD = E2.HOLD
LIMIT = E2.LIMIT
LOSS = E2.LOSS
EVENTS = E2.EVENTS
EVENT_JA = E2.EVENT_JA
SET_ALL, SET_NEAR, SET_PASS = E135.SET_ALL, E135.SET_NEAR, E135.SET_PASS
JUDGED = SET_ALL
SCORES = E2.SCORES
SCORE_JA = E2.SCORE_JA
MAIN, RIVAL, READS = E2.MAIN, E2.RIVAL, E2.READS
SHARES = E2.SHARES
WARN_SCORES = E2.WARN_SCORES
Z = E2.Z
#: 新しいデータの最初の選定日（実験134〜143 の候補は 2026-10-30 まで）
NEW_START = "2026-11-01"
#: 判定 a（大負けで終わった取引（プラスの場面のあるもの）の数。運用者の選択）
MIN_EVENTS = 60
N_BOOT = 2000
BOOT_SEED = 144
TEXTS = E2.TEXTS
#: 標準誤差をまとめる単位（月・週。大きいほうを使う）
UNITS: Tuple[Tuple[str, str], ...] = (("month", "選定日の月"), ("week", "選定日の週"))
#: 画面の案（§116-2。当てていない）の線（余裕 = −式。この値以下に印）
MARK_LINES: Tuple[Tuple[str, float], ...] = (("star", 1.61), ("tri", 2.31))
MARK_JA = {"star": "★（余裕 1.61 以下）", "tri": "△（余裕 2.31 以下。★ を含む）"}
#: 実験141 の前向きの期間・実験142 の期間の数（§114-1・§115-1 の表。順位の当たり具合 %。並べるだけで、判定に使わない）
FORWARD_141 = E2.FORWARD_141
EARLY_142: Dict[str, Dict[str, float]] = {
    "候補の全部・プラスの場面": {"dist": 83.6, "rough": 76.7, "gain": 60.1, "days": 73.3},
    "惜しい帯以上・プラスの場面": {"dist": 70.7, "rough": 61.6, "gain": 65.5, "days": 63.8},
    "候補の全部・取引の単位": {"dist": 74.1, "rough": 72.3, "gain": 46.7, "days": 55.4},
    "惜しい帯以上・取引の単位": {"dist": 63.3, "rough": 54.7, "gain": 59.7, "days": 55.0},
}

#: 物差しの確かめの世界（実験142 の 3つの世界の値動きの作りのまま、選定日を新しいデータの頃に置き直した。取引の数は月に 250件
#: ほど（実験141 の前向きの期間の候補の全部 11,751件 ÷ 40か月 ≈ 294件。実験142 の期間 4,863件 ÷ 26か月 ≈ 187件の間）。
#: 大負けの取引（プラスの場面のあるもの）が 60件たまった日までの取引で判定する）
WORLD_N = 3000
WORLD_START, WORLD_END = "2026-11-02", "2027-10-29"
RULER_WORLDS = E2.RULER_WORLDS
RULER_LINE_WORLDS = E2.RULER_LINE_WORLDS
RULER_BOOT = 400
RULER_SEED = 1_440_000
RULER_SE_RATIO = E2.RULER_SE_RATIO
RULER_FALSE = E2.RULER_FALSE
#: 物差しの確かめで、本当の差がこの大きさのときに「当たる」が出る見込みも、標準誤差から出す（実験142 の差 +6.9pt に近い数。参考）
RULER_ASSUME_PT = 7.0

DATA_DIR = E135.DATA_DIR
OUT_JSON = "e144.json"
log = E.log
stamp = E.stamp
_num = E8._num
_pct = E1._pct
_auc = E1._auc
_pt = E1._pt
month_name = E2.month_name


# --------------------------------------------------------------------------- 期間・単位

def month_of(dates) -> np.ndarray:
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    return (d.dt.year * 12 + d.dt.month).to_numpy(dtype=np.int64)


def week_of(dates) -> np.ndarray:
    """選定日の週の番号（月曜はじまり。1970-01-05 の週を 0 とする）。"""
    d = np.asarray(pd.to_datetime(pd.Series(np.asarray(dates))).to_numpy(dtype="datetime64[D]"))
    return ((d - np.datetime64("1970-01-05", "D")).astype(np.int64) // 7).astype(np.int64)


def new_mask(dates, start: str = NEW_START) -> np.ndarray:
    """新しいデータの取引（選定日が start 以降）。"""
    return np.asarray(pd.to_datetime(pd.Series(np.asarray(dates))) >= pd.Timestamp(start))


# --------------------------------------------------------------------------- 標準誤差（月と週の大きいほう）

def _mx(*v: float) -> float:
    a = np.asarray([x for x in v if x is not None], dtype=float)
    return float(np.nanmax(a)) if np.isfinite(a).any() else float("nan")


def merge_blocks(bm: Dict, bw: Dict) -> Dict:
    """
    月を単位にした集計 bm と、週を単位にした集計 bw（どちらも e141 の risk_block。同じ場面・同じ点）から、標準誤差を
    大きいほうにした集計を作る。順位の当たり具合・差・警告の数などは bm のまま（単位で変わらない）。
      auc[点].se = 4つ（月の式・月の引き直し・週の式・週の引き直し）のいちばん大きいもの
      diff[相手].se = 同じく 4つのいちばん大きいもの。z = 差 ÷ se。se_month・se_week は単位ごとの大きいほう
      cap・cap_diff・within・within_diff の se も大きいほう（z は引き直す）
    """
    out = copy.deepcopy(bm)
    out["weeks"], out["event_weeks"], out["top3_weeks"] = bw.get("months"), bw.get("event_months"), bw.get("top3")
    if not bm.get("auc"):
        return out
    for name, a in out["auc"].items():
        w = bw["auc"][name]
        a["se_lin_month"], a["se_boot_month"], a["se_lin_week"], a["se_boot_week"] = a["se"], a["se_boot"], w["se"], w["se_boot"]
        a["se"] = _mx(a["se_lin_month"], a["se_boot_month"], a["se_lin_week"], a["se_boot_week"])
        a["se_boot"] = _mx(a["se_boot_month"], a["se_boot_week"])
    for name, d in out["diff"].items():
        w = bw["diff"][name]
        d["se_lin_month"], d["se_boot_month"], d["se_month"] = d["se_lin"], d["se_boot"], d["se"]
        d["se_lin_week"], d["se_boot_week"], d["se_week"] = w["se_lin"], w["se_boot"], w["se"]
        d["se"] = _mx(d["se_month"], d["se_week"])
        d["se_lin"] = _mx(d["se_lin_month"], d["se_lin_week"])
        d["se_boot"] = _mx(d["se_boot_month"], d["se_boot_week"])
        d["z"] = E1._z(d["diff"], d["se"])
    for key, by in out["cap"].items():
        for name, c in by.items():
            c["se"] = _mx(c["se"], bw["cap"][key][name]["se"])
    for key, by in out["cap_diff"].items():
        for name, c in by.items():
            c["se"] = _mx(c["se"], bw["cap_diff"][key][name]["se"])
            c["z"] = E1._z(c["diff"], c["se"])
    for kind in ("gain", "cell"):
        for name, a in out["within"][kind].items():
            a["se"] = _mx(a["se"], bw["within"][kind][name]["se"])
            a["z"] = E1._z(a["auc"] - 0.5, a["se"])
        for name, d in out["within_diff"][kind].items():
            d["se"] = _mx(d["se"], bw["within_diff"][kind][name]["se"])
            d["z"] = E1._z(d["diff"], d["se"])
    return out


def _risk2(sc: Dict[str, np.ndarray], y: np.ndarray, month: np.ndarray, week: np.ndarray, trade: np.ndarray, reach: np.ndarray,
           wait: np.ndarray, gb: np.ndarray, db: np.ndarray, shares: Sequence[float], reps: int, seed: int) -> Dict:
    """月と週を単位に risk_block を 2回回し、標準誤差を大きいほうにする（期間ごとの数は月ごと）。"""
    bm = E1.risk_block(sc, y, month, trade, reach, wait, gb, db, shares, reps, seed, main=MAIN, period=month)
    bw = E1.risk_block(sc, y, week, trade, reach, wait, gb, db, shares, reps, seed, main=MAIN)
    return merge_blocks(bm, bw)


def scene_block(T, rows: np.ndarray, scene: np.ndarray, scores: Dict[str, np.ndarray], week: np.ndarray, loss: float = LOSS,
                shares: Sequence[float] = SHARES, reps: int = N_BOOT, seed: int = BOOT_SEED) -> Dict:
    """rows の取引の scene の場面で集計する（場面の単位。差は 式 − 相手。標準誤差は月と週の大きいほう。期間は月ごと）。"""
    i, j = np.nonzero(np.asarray(scene, dtype=bool) & np.asarray(rows, dtype=bool)[:, None])
    y = E1.event_of(T, loss)[i]
    sc = {name: np.asarray(v, dtype=float)[i, j] for name, v in scores.items()}
    return _risk2(sc, y, np.asarray(T.month)[i], np.asarray(week)[i], i, T.hit_day[i] <= HOLD, T.R[i, 0],
                  E1.gain_band(T.gain[i, j]), E8.band_of(j + 1), shares, reps, seed)


def trade_block(T, rows: np.ndarray, scene: np.ndarray, scores: Dict[str, np.ndarray], week: np.ndarray, loss: float = LOSS,
                shares: Sequence[float] = SHARES, reps: int = N_BOOT, seed: int = BOOT_SEED) -> Dict:
    """取引の単位の読み: rows の取引のうち scene の場面のある取引を、最初の場面の点で比べる（1取引 1回）。"""
    scene = np.asarray(scene, dtype=bool)
    idx = np.flatnonzero(np.asarray(rows, dtype=bool) & scene.any(axis=1))
    k1 = E8.first_day(scene[idx])
    sc = {name: np.asarray(v, dtype=float)[idx, k1 - 1] for name, v in scores.items()}
    return _risk2(sc, E1.event_of(T, loss)[idx], np.asarray(T.month)[idx], np.asarray(week)[idx], idx, T.hit_day[idx] <= HOLD,
                  T.R[idx, 0], E1.gain_band(T.gain[idx, k1 - 1]), E8.band_of(k1), shares, reps, seed)


def judge(block: Dict, rival: str = RIVAL, z: float = Z, min_events: int = MIN_EVENTS) -> Dict:
    """判定（実験142 と同じ線。大負けで終わった取引の下限だけ min_events）。"""
    return E2.judge(block, rival, z, min_events)


# --------------------------------------------------------------------------- 画面の案の線（参考）

def mark_reads(T, rows: np.ndarray, scene: np.ndarray, dist: np.ndarray, lines: Sequence[Tuple[str, float]] = MARK_LINES,
               loss: float = LOSS) -> Dict:
    """
    画面の案の線（余裕 = −式 が線以下）を、rows の取引の scene の場面に当てる（参考。判定に使わない）。
      all    場面の数・そのうち大負けで終わった割合・待てば +10% に届いた割合（%）・取引の数・大負けの取引の数
      lines  線ごとに、線より下の場面の数・場面のうちの割合・その場面のうち大負けで終わった割合・待てば届いた割合・
             印が一度でも出た取引の数と割合（場面のある取引のうち）・大負けの取引のうち印が一度でも出た数
    """
    m = np.asarray(scene, dtype=bool) & np.asarray(rows, dtype=bool)[:, None]
    i, j = np.nonzero(m)
    ev = E1.event_of(T, loss)
    reach = np.asarray(T.hit_day) <= HOLD
    margin = -np.asarray(dist, dtype=float)[i, j]
    n = len(i)
    trades = np.unique(i)
    ev_tr = trades[ev[trades]]
    out: Dict = {"all": {"scenes": int(n), "event_rate": float(ev[i].mean() * 100.0) if n else float("nan"),
                         "reach_rate": float(reach[i].mean() * 100.0) if n else float("nan"),
                         "trades": int(len(trades)), "event_trades": int(len(ev_tr))}, "lines": {}}
    for key, line in lines:
        f = margin <= line
        k = int(f.sum())
        tf = np.unique(i[f])
        out["lines"][key] = {"line": float(line), "scenes": k, "share": float(k / n * 100.0) if n else float("nan"),
                             "event_rate": float(ev[i[f]].mean() * 100.0) if k else float("nan"),
                             "reach_rate": float(reach[i[f]].mean() * 100.0) if k else float("nan"),
                             "trades": int(len(tf)), "trade_share": float(len(tf) / len(trades) * 100.0) if len(trades) else float("nan"),
                             "event_trades": int(ev[tf].sum())}
    return out


# --------------------------------------------------------------------------- 件数・一通り

def count_new(T, sets: Dict[str, np.ndarray], dates, loss: float = LOSS) -> Dict:
    """
    件数（点の当たり具合は使わない）。対象ごとの取引・ŝ の測れない取引・プラスの場面のある取引・プラスの場面・大負けで終わった
    取引（プラスの場面のあるもの）・月ごと（取引・大負けの取引）・選定日の最初と最後・月と週の数。
    """
    ok = np.isfinite(np.asarray(T.s, dtype=float))
    plus = E1.plus_table(T)
    ev = E1.event_of(T, loss)
    month = np.asarray(T.month)
    week = week_of(dates)
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    out: Dict = {}
    for name, m in sets.items():
        m = np.asarray(m, dtype=bool)
        mm = m & ok
        pt = mm & plus.any(axis=1)
        out[name] = {"rows": int(m.sum()), "no_scale": int((m & ~ok).sum()), "used": int(mm.sum()),
                     "plus_trades": int(pt.sum()), "plus_scenes": int(plus[mm].sum()), "event_trades": int((pt & ev).sum()),
                     "events_all": int((mm & ev).sum()),
                     "months": int(len(np.unique(month[mm]))), "weeks": int(len(np.unique(week[mm]))),
                     "first": str(d[mm].min().date()) if mm.any() else "", "last": str(d[mm].max().date()) if mm.any() else "",
                     "by_month": [{"month": month_name(int(x)), "trades": int((mm & (month == x)).sum()),
                                   "event_trades": int((pt & ev & (month == x)).sum())} for x in sorted(set(month[mm].tolist()))]}
    return out


def run(T, sets: Dict[str, np.ndarray], dates, reps: int = N_BOOT, boot_seed: int = BOOT_SEED,
        note: Callable[[str], None] = E._quiet) -> Dict:
    """一通り（その後の結果を使う）。sets = 対象の名前 → 取引の真偽（新しいデータの取引。ŝ の測れない取引は、ここで外す）。"""
    ok = np.isfinite(np.asarray(T.s, dtype=float))
    S = {name: np.asarray(m, dtype=bool) & ok for name, m in sets.items()}
    week = week_of(dates)
    plus, minus, every = E1.plus_table(T), E1.minus_table(T), E1.open_table(T)
    kinds = {"plus": plus, "minus": minus, "open": every}
    sc = E2.score_tables(T)
    res: Dict = {
        "decided": {"judged": JUDGED, "main": MAIN, "rival": RIVAL, "reads": list(READS), "scores": dict(SCORES), "loss": LOSS,
                    "events": {k: v for k, v in EVENTS}, "shares": list(SHARES), "z": Z, "min_events": MIN_EVENTS, "boot": reps,
                    "boot_seed": boot_seed, "limit": LIMIT, "hold": HOLD, "new_start": NEW_START, "units": [u for u, _ in UNITS],
                    "mark_lines": {k: v for k, v in MARK_LINES}, "forward_141": FORWARD_141, "early_142": EARLY_142},
        "counts": count_new(T, sets, dates),
        "events": {name: E1.event_counts(T, m, plus) for name, m in S.items()},
        "scene": {}, "trade": {}, "warn": {}, "judge": {}, "marks": {}, "others": {},
    }
    for name, rows in S.items():
        res["scene"][name] = {kind: scene_block(T, rows, m, sc, week, LOSS, SHARES, reps, boot_seed) for kind, m in kinds.items()}
        res["trade"][name] = trade_block(T, rows, plus, sc, week, LOSS, SHARES, reps, boot_seed)
        res["warn"][name] = {f"{share:g}": {s: E1.warn_counts(T, rows, plus, sc[s], share) for s in WARN_SCORES}
                             for share in SHARES}
        res["judge"][name] = judge(res["scene"][name]["plus"])
        res["marks"][name] = mark_reads(T, rows, plus, sc[MAIN])
        note(f"{name}: 集計した")
    for key, loss in EVENTS[1:]:
        res["others"][key] = {"loss": loss, "scene": scene_block(T, S[JUDGED], plus, E2.score_tables(T, loss), week, loss, SHARES,
                                                                 reps, boot_seed)}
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
        f"{_pct(b['top3'])}。週: {b['weeks']}週のうち、大負けの場面のある週は {b['event_weeks']}週")
    if b.get("periods"):
        log("      月ごとの順位の当たり具合（" + " / ".join(SCORE_JA[s] for s in (MAIN, RIVAL) + READS)
            + "。かっこは大負けの取引の数）: " + "・".join(
                f"{month_name(r['period'])} " + (" / ".join(_auc(r["auc"][s]) for s in (MAIN, RIVAL) + READS) if r["auc"] else "—")
                + f"（{r['event_trades']}件）" for r in b["periods"]))
        log("      式が相手を上回った月: " + " / ".join(f"{SCORE_JA[r]} {u[0]}/{u[1]}" for r, u in b["period_ups"].items()))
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


def report_counts(counts: Dict, info: Dict) -> None:
    """件数（点の当たり具合は出さない）。"""
    p = info["paths"]
    log("\n■ 確かめ（件数。点の当たり具合は出さない）")
    log(f"  候補（6本の out-of-fold がそろう行）{p['rows']:,}件 → 値動きがそろう取引 {p['ok']:,}件。選定日 {info['first']} 〜 {info['last']}。"
        f"そのうち選定日が {NEW_START} 以降（新しいデータ）{info['new']:,}件（候補では {info['new_candidates']:,}件。20日目まで日足がそろって"
        f"いないものは入らない。実験134 の前向きの期間に入る {info['new_in_forward']:,}件）")
    for name, c in counts.items():
        log(f"  {name}: {c['rows']:,}件（ŝ が測れない {c['no_scale']:,}件を外して {c['used']:,}件。選定日 {c['first'] or '—'} 〜 "
            f"{c['last'] or '—'}・{c['months']}か月・{c['weeks']}週）。プラスの場面 {c['plus_scenes']:,}個（取引 {c['plus_trades']:,}件）・"
            f"大負けで終わった取引 {c['events_all']:,}件（そのうちプラスの場面のあるもの {c['event_trades']:,}件）")
        if c["by_month"]:
            log("      月ごと（取引・大負けで終わった取引（プラスの場面のあるもの））: " + " / ".join(
                f"{r['month']} {r['trades']:,}件・{r['event_trades']:,}件" for r in c["by_month"]))
    c = counts[JUDGED]
    enough = c["event_trades"] >= MIN_EVENTS
    log(f"  判定 a: {JUDGED} の大負けで終わった取引（プラスの場面のあるもの）{c['event_trades']:,}件 → {MIN_EVENTS}件"
        + ("以上。本番を回せる（回すのは、運用者が声をかけたとき）" if enough else "に満たない。まだ本番は回さない"))


def report(res: Dict) -> None:
    d = res["decided"]
    judged = d["judged"]
    kinds = {"plus": "プラスの場面", "minus": "含み損の場面（参考）", "open": "全部の場面（参考）"}
    log(f"\n■ 1. 大負けで終わった取引の数（新しいデータ。選定日 {d['new_start']} 以降）")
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
        log(f"  b  式 − {SCORE_JA[RIVAL]}: {_diff_text(x)}（標準誤差は 月の式 {_pt(x['se_lin_month']).lstrip('+')}・月の引き直し "
            f"{_pt(x['se_boot_month']).lstrip('+')}・週の式 {_pt(x['se_lin_week']).lstrip('+')}・週の引き直し "
            f"{_pt(x['se_boot_week']).lstrip('+')} のいちばん大きいもの）→ {'○' if v['win'] else ('× 負' if v['lose'] else '×')}")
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
        log(f"     読み: 式が荒さを上回った月 {v['periods'][0]}/{v['periods'][1]} → {'半分以上' if v['periods_half'] else '半分に満たない'}")
    log("\n■ 3. 警告の出た取引の数え上げ（候補の全部・プラスの場面。平均は出さない）")
    for key, by in res["warn"][judged].items():
        log(f"  警告を場面の {float(key) * 100:g}% に出したとき:")
        for s, w in by.items():
            log(f"    {SCORE_JA[s]}: 取引 {w['trades']:,}件のうち、警告が1日でも出た {w['warned']:,}件。その内訳 = 大負け {w['caught']:,}件"
                f"（大負け {w['events']:,}件のうち）・待てば届いた {w['reach_warned']:,}件（届いた {w['reach']:,}件のうち）・どちらでもない "
                f"{w['other_warned']:,}件")
    log("\n■ 4. 画面の案の線（§116-2。当てていない。プラスの場面。参考）")
    for name, mk in res["marks"].items():
        a = mk["all"]
        log(f"  {name}: プラスの場面 {a['scenes']:,}個（取引 {a['trades']:,}件）のうち、大負けで終わった {_pct(a['event_rate'])}・"
            f"待てば +10% に届いた {_pct(a['reach_rate'])}")
        for key, x in mk["lines"].items():
            log(f"    {MARK_JA[key]}: 場面 {x['scenes']:,}個（{_pct(x['share'])}）・そのうち大負けで終わった {_pct(x['event_rate'])}・待てば "
                f"+10% に届いた {_pct(x['reach_rate'])}。印が一度でも出た取引 {x['trades']:,}件（{_pct(x['trade_share'])}）・"
                f"大負けの取引 {a['event_trades']:,}件のうち {x['event_trades']:,}件")
    log("\n■ 5. 参考の対象・場面（判定に使わない）")
    for name, by in res["scene"].items():
        for kind, b in by.items():
            if name == judged and kind == "plus":
                continue
            _report_block(f"{name}・{kinds[kind]}", b, full=(kind == "plus"))
            if kind == "plus":
                log(f"      同じ線を当てると: 「{res['judge'][name]['text']}」（参考）")
    log("\n■ 6. 取引の単位の読み（プラスで引けた最初の日の点で比べる。1取引 1回。参考）")
    for name, b in res["trade"].items():
        _report_block(f"{name}", b, full=False)
    log("\n■ 7. 大負けの線を変えたとき（候補の全部・プラスの場面。参考）")
    for key, o in res["others"].items():
        _report_block(f"大負け = 最終損益が {EVENT_JA[key]}", o["scene"], full=False)
    log("\n■ 8. 実験141 の前向きの期間（選定日 2023年7月〜2026年10月）・実験142 の期間（2021年5月〜2023年6月）と並べる"
        "（順位の当たり具合。並べるだけ）")
    here = {"候補の全部・プラスの場面": res["scene"][SET_ALL]["plus"], "惜しい帯以上・プラスの場面": res["scene"][SET_NEAR]["plus"],
            "候補の全部・取引の単位": res["trade"][SET_ALL], "惜しい帯以上・取引の単位": res["trade"][SET_NEAR]}
    for key, fw in d["forward_141"].items():
        b = here.get(key)
        now = " / ".join(f"{SCORE_JA[s]} {_auc(b['auc'][s]['auc'])}" for s in fw) if b and b["auc"] else "—"
        e2 = d["early_142"][key]
        log(f"  {key}: 新しいデータ {now}・実験141 " + " / ".join(f"{x:.1f}%" for x in fw.values()) + "・実験142 "
            + " / ".join(f"{x:.1f}%" for x in e2.values()))
    log("\n" + "=" * 78)
    log(f"判定: 「{v['text']}」")
    log("=" * 78)


# --------------------------------------------------------------------------- 物差しの確かめ（作りものの世界）

def new_world(n: int = WORLD_N, seed: int = 0, need: int = MIN_EVENTS, start: str = WORLD_START, end: str = WORLD_END,
              **kw) -> Optional[Tuple["E8.Trades", Dict[str, np.ndarray], np.ndarray, np.ndarray]]:
    """
    実験142 の作りものの世界（early_world）を、選定日 start 〜 end に置き直したもの。選定日の順に数えて、大負けで終わった取引
    （プラスの場面のあるもの）が need 件に届いた日までの取引（その日の取引は全部）を、判定に使う取引にする（本番の
    「60件たまったら回す」の、いちばん早い時点）。届かなければ None。
    返すのは 取引の表・対象・選定日・判定に使う取引の真偽。選定日は early_world と同じ乱数の最初の引きから作り直し、月が
    取引の表と合うことを確かめる。
    """
    T, sets = E2.early_world(n, seed, start=start, end=end, **kw)
    rng = np.random.default_rng(seed)
    sel = pd.bdate_range(start, end)
    days = pd.bdate_range(sel[0], periods=len(sel) + HOLD + 1)
    at = np.sort(rng.integers(0, len(sel), size=n))
    dates = days.values[at]
    if not np.array_equal(month_of(dates), np.asarray(T.month)):
        raise ValueError("作りものの世界の選定日が、取引の表の月と合わない")
    ok = np.isfinite(np.asarray(T.s, dtype=float))
    ev_tr = ok & E1.plus_table(T).any(axis=1) & E1.event_of(T, LOSS)
    order = np.argsort(dates, kind="mergesort")
    cum = np.cumsum(ev_tr[order])
    if len(cum) == 0 or cum[-1] < need:
        return None
    cut = dates[order][int(np.searchsorted(cum, need))]
    return T, sets, dates, ok & (dates <= cut)


def _ruler_one(job) -> Dict:
    seed, kw, reps, n = job
    w = new_world(n, seed, **kw)
    if w is None:
        return {"short": True}
    T, sets, dates, rows = w
    week = week_of(dates)
    plus = E1.plus_table(T)
    sc = E2.score_tables(T)
    # 同じ良さの点どうし: 式に、同じ大きさの別々の雑音を足した 2つの点（差の本当の値は 0）
    i, j = np.nonzero(plus & rows[:, None])
    rng = np.random.default_rng([seed, 144])
    base = sc[MAIN][i, j]
    sd = float(base.std())
    twin_a, twin_b = np.full(plus.shape, np.nan), np.full(plus.shape, np.nan)
    twin_a[i, j] = base + sd * rng.standard_normal(len(i))
    twin_b[i, j] = base + sd * rng.standard_normal(len(i))
    blk = scene_block(T, rows, plus, sc, week, LOSS, (0.25,), reps, seed)
    twin = scene_block(T, rows, plus, {MAIN: twin_a, "twin": twin_b}, week, LOSS, (0.25,), reps, seed)
    span = int((pd.Timestamp(dates[rows].max()) - pd.Timestamp(dates[rows].min())).days) if rows.any() else 0
    out = {"short": False, "n": blk["n"], "events": blk["events"], "event_trades": blk["event_trades"], "rate": blk["rate"],
           "months": blk.get("months", np.nan), "weeks": blk.get("weeks", np.nan), "event_months": blk.get("event_months", np.nan),
           "top3": blk.get("top3", np.nan), "span": span, "text": judge(blk)["text"]}
    for s, a in blk["auc"].items():
        out[f"auc_{s}"] = a["auc"]
    for r, x in blk["diff"].items():
        out[f"d_{r}"], out[f"se_{r}"], out[f"z_{r}"] = x["diff"], x["se"], x["z"]
        out[f"sem_{r}"], out[f"sew_{r}"] = x["se_month"], x["se_week"]
        c = blk["cap_diff"]["0.25"][r]
        out[f"cap_{r}"], out[f"capse_{r}"], out[f"capz_{r}"] = c["diff"], c["se"], c["z"]
    if twin["diff"]:
        x, c = twin["diff"]["twin"], twin["cap_diff"]["0.25"]["twin"]
        out.update({"d_twin": x["diff"], "se_twin": x["se"], "z_twin": x["z"], "sem_twin": x["se_month"], "sew_twin": x["se_week"],
                    "cap_twin": c["diff"], "capse_twin": c["se"], "capz_twin": c["z"]})
    return out


def ruler(n: int, workers: int, reps: int = RULER_BOOT, seed: int = RULER_SEED, which: Sequence[int] = (0, 1, 2),
          trades: int = WORLD_N, worlds: Sequence[Tuple[str, Dict]] = RULER_WORLDS, line: Sequence[int] = RULER_LINE_WORLDS,
          note: Callable[[str], None] = E._quiet) -> Dict:
    """
    物差しの確かめ（作りものの世界を n 回ずつ。実データは読まない）。大負けの取引が 60件たまった日までの取引・プラスの場面で、
    順位の当たり具合の差（式 − 相手）の本当の値（n 回の平均）・世界ごとの散らばり・1回の中で出した標準誤差の平均
    （月と週の大きいほう。単位ごとの平均も）・「2倍を超える」割合を数える。60件に届かなかった回は数えて外す。
    """
    out: Dict = {"n": n, "reps": reps, "seed": seed, "z": Z, "trades": int(trades), "need": MIN_EVENTS,
                 "line": [int(i) for i in line], "assume_pt": RULER_ASSUME_PT, "worlds": {}}
    for wi in which:
        name, kw = worlds[wi]
        jobs = [(seed + 100_000 * wi + r, kw, reps, trades) for r in range(n)]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                runs = list(ex.map(_ruler_one, jobs))
        else:
            runs = [_ruler_one(j) for j in jobs]
        short = int(sum(1 for r in runs if r["short"]))
        runs = [r for r in runs if not r["short"]]
        g = lambda k: np.array([r.get(k, np.nan) for r in runs], dtype=float)      # noqa: E731
        w: Dict = {"ja": name, "kw": dict(kw), "line": bool(wi in line), "runs": len(runs), "short": short,
                   "shape": {k: float(np.nanmean(g(k))) for k in ("n", "events", "event_trades", "rate", "months", "weeks",
                                                                  "event_months", "top3", "span")},
                   "span_q": [float(np.nanpercentile(g("span"), q)) for q in (10, 90)] if runs else [float("nan")] * 2,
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
            w["parts"][r]["se_month"] = float(np.nanmean(g(f"sem_{r}")))
            w["parts"][r]["se_week"] = float(np.nanmean(g(f"sew_{r}")))
        # 本当の差が RULER_ASSUME_PT のとき「当たる」が出る見込み（この世界の標準誤差の平均から。正規で近似。参考）
        se_r = w["parts"][RIVAL]["se"]
        w["assume_power"] = float(100.0 * (1.0 - _norm_cdf(Z - RULER_ASSUME_PT / 100.0 / se_r))) if se_r and se_r > 0 else float("nan")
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


def _norm_cdf(x: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def report_ruler(out: Dict) -> None:
    log(f"\n■ 物差しの確かめ（作りものの世界を {out['n']:,}回ずつ。取引 {out['trades']:,}件（選定日 {WORLD_START} 〜 {WORLD_END}）のうち、"
        f"大負けの取引が {out['need']}件たまった日までを使う・引き直し {out['reps']:,}回）")
    ja = {**{r: f"式 − {x}" for r, x in SCORE_JA.items()}, "twin": "同じ良さの点どうし（本当の差は 0）"}
    for w in out["worlds"].values():
        h = w["shape"]
        log(f"\n  ● {w['ja']}{'' if w['line'] else '（参考。線には入れない）'}")
        log(f"    {out['need']}件に届いた回 {w['runs']}回・届かなかった回 {w['short']}回")
        log(f"    世界の姿: プラスの場面 {h['n']:.0f}個・大負けの場面 {h['events']:.0f}個（取引 {h['event_trades']:.1f}件）・場面のうち "
            f"{h['rate']:.1f}%・選定日の幅 {h['span']:.0f}日（10%〜90% {w['span_q'][0]:.0f}〜{w['span_q'][1]:.0f}日）・月 {h['months']:.1f}・"
            f"週 {h['weeks']:.1f}・大負けの場面の多い 3つの月の割合 {h['top3']:.1f}%")
        log("    順位の当たり具合の平均: " + " / ".join(f"{SCORE_JA[s]} {_auc(a)}" for s, a in w["auc"].items()))
        for r, p in w["parts"].items():
            c = w["caps"][r]
            log(f"    {ja[r]}: 順位の当たり具合の差の本当の値 {_pt(p['truth'], 2)}・世界ごとの散らばり {_pt(p['sd'], 2).lstrip('+')}・"
                f"標準誤差の平均 {_pt(p['se'], 2).lstrip('+')}（月 {_pt(p['se_month'], 2).lstrip('+')}・週 {_pt(p['se_week'], 2).lstrip('+')}。"
                f"散らばりの {p['ratio']:.2f}倍）・2倍を超えて正 {p['up']:.0f}% / 負 {p['down']:.0f}%・本当の値から 2倍を超えて外れた "
                f"{p['off']:.0f}%")
            log(f"        捕まえた割合（4件に1件）の差: 本当の値 {_num(c['truth'], 2)}pt・散らばり {_num(c['sd'], 2, False)}pt・標準誤差の平均 "
                f"{_num(c['se'], 2, False)}pt（{c['ratio']:.2f}倍）・2倍を超えて正 {c['up']:.0f}% / 負 {c['down']:.0f}%")
        log("    判定の出方: " + " / ".join(f"{t} {c}回" for t, c in w["texts"].items()))
        log(f"    参考: 本当の差が +{out['assume_pt']:g}pt なら、この標準誤差で「当たる」が出る見込み {w['assume_power']:.0f}%（正規で近似）")
    log(f"\n  線（{'・'.join(str(i + 1) for i in out['line'])}つ目の世界）: 標準誤差の平均が、世界ごとの散らばりの {RULER_SE_RATIO:g}倍以上"
        f"（式 − 荒さ・同じ良さの点どうし）→ いちばん小さい {out['min_ratio']:.2f}倍 → {'○' if out['pass_se'] else '×'}")
    log(f"  線: 同じ良さの点どうしで「2倍を超える」（正か負）の割合が {RULER_FALSE:g}% 以下 → {out['false']:.1f}% → "
        f"{'○' if out['pass_false'] else '×'}")


# --------------------------------------------------------------------------- 部品の確かめ

def parts_check(note: Callable[[str], None] = log, seed: int = 7) -> bool:
    """部品の確かめ（小さい作りものの世界。実データは読まない）。そろわなければ False。"""
    ok_all = True

    def check(name: str, ok: bool) -> None:
        nonlocal ok_all
        ok_all = ok_all and bool(ok)
        note(f"  {'○' if ok else '×'} {name}")

    note("■ 部品の確かめ（小さい作りものの世界）")
    # 1. 週の番号は月曜はじまり
    d = np.array(["2026-11-01", "2026-11-02", "2026-11-08", "2026-11-09"], dtype="datetime64[D]")
    wk = week_of(d)
    check("週の番号: 日曜（11/1）と次の月曜（11/2）は別の週・11/2〜11/8 は同じ週・11/9 は次の週",
          bool(wk[0] + 1 == wk[1] and wk[1] == wk[2] and wk[3] == wk[2] + 1))
    # 2. 新しいデータの切り出し
    check("新しいデータ: 2026-10-30 は入らず、2026-11-02 は入る",
          bool(list(new_mask(np.array(["2026-10-30", "2026-11-02"], dtype="datetime64[D]"))) == [False, True]))
    # 3. 作りものの世界の選定日が取引の表の月と合い、60件の日で切れている
    w = new_world(1500, seed, **RULER_WORLDS[0][1])
    good = w is not None
    if good:
        T, sets, dates, rows = w
        ok = np.isfinite(np.asarray(T.s, dtype=float))
        ev_tr = ok & E1.plus_table(T).any(axis=1) & E1.event_of(T, LOSS)
        cut = dates[rows].max()
        before = ev_tr & (dates < cut)
        good = bool(ev_tr[rows].sum() >= MIN_EVENTS and before.sum() < MIN_EVENTS and np.array_equal(month_of(dates), T.month))
    check(f"作りものの世界: 大負けの取引が {MIN_EVENTS}件に届いた日までで切れ、その前の日までは {MIN_EVENTS}件に満たない・月が合う", good)
    if w is None:
        return False
    T, sets, dates, rows = w
    week = week_of(dates)
    plus = E1.plus_table(T)
    sc = E2.score_tables(T)
    # 4. 標準誤差は月と週の大きいほう
    b = scene_block(T, rows, plus, sc, week, LOSS, (0.25,), 200, seed)
    x = b["diff"][RIVAL]
    check("差の標準誤差 = 月（式・引き直しの大きいほう）と週（同じ）の大きいほう・z = 差 ÷ 標準誤差",
          bool(np.isclose(x["se"], max(x["se_month"], x["se_week"])) and np.isclose(x["z"], x["diff"] / x["se"])
               and np.isclose(x["se_month"], max(x["se_lin_month"], x["se_boot_month"]))
               and np.isclose(x["se_week"], max(x["se_lin_week"], x["se_boot_week"]))))
    # 5. 順位の当たり具合は、実験142 の scene_block と同じ（単位で変わらない）
    b2 = E2.scene_block(T, rows, plus, sc, LOSS, (0.25,), 200, seed)
    check("順位の当たり具合・差は、実験142 の集計と同じ数（標準誤差だけが違う）",
          bool(all(np.isclose(b["auc"][s]["auc"], b2["auc"][s]["auc"]) for s in b["auc"])
               and np.isclose(b["diff"][RIVAL]["diff"], b2["diff"][RIVAL]["diff"])))
    check("月の標準誤差（式・引き直し）は、実験142 の集計の標準誤差と同じ",
          bool(np.isclose(x["se_lin_month"], b2["diff"][RIVAL]["se_lin"])
               and np.isclose(x["se_boot_month"], b2["diff"][RIVAL]["se_boot"])))
    # 6. 判定の線
    fake = {"event_trades": MIN_EVENTS - 1, "diff": {RIVAL: {"z": 5.0}}}
    j1 = judge(fake)
    fake2 = {"event_trades": MIN_EVENTS, "diff": {RIVAL: {"z": 2.0}}}
    j2 = judge(fake2)
    fake3 = {"event_trades": MIN_EVENTS, "diff": {RIVAL: {"z": 2.01}}}
    j3 = judge(fake3)
    check(f"判定: {MIN_EVENTS - 1}件では「判定できない」・ちょうど 2倍は「当たるとは言えない」・2倍を超えれば「当たる」",
          bool(not j1["enough"] and j1["text"].startswith("判定できない") and j2["text"] == TEXTS["none"] and j3["text"] == TEXTS["win"]))
    # 7. 画面の案の線の数え上げを、手で数えた数と比べる
    mk = mark_reads(T, rows, plus, sc[MAIN])
    i, j = np.nonzero(plus & rows[:, None])
    margin = -sc[MAIN][i, j]
    ev = E1.event_of(T, LOSS)
    f = margin <= 1.61
    hand = (int(f.sum()), float(ev[i[f]].mean() * 100.0) if f.any() else float("nan"), int(len(np.unique(i[f]))))
    got = mk["lines"]["star"]
    check("画面の案の線（★ 1.61）: 場面の数・大負けの割合・取引の数が、手で数えた数と同じ",
          bool(got["scenes"] == hand[0] and (np.isclose(got["event_rate"], hand[1]) or not f.any()) and got["trades"] == hand[2]))
    check("△ の場面は ★ の場面を含む", bool(mk["lines"]["tri"]["scenes"] >= mk["lines"]["star"]["scenes"]))
    # 8. 件数
    c = count_new(T, {SET_ALL: rows}, dates)[SET_ALL]
    check("件数: 大負けで終わった取引（プラスの場面のあるもの）が、集計の数と同じ", bool(c["event_trades"] == b["event_trades"]))
    # 9. 一通り（3つの対象。惜しい帯以上・通った行は小さく、大負けの場面が無いこともある）
    res = run(T, {SET_ALL: rows, SET_NEAR: rows & sets[SET_NEAR], SET_PASS: rows & sets[SET_NEAR] & (np.arange(len(T)) % 3 == 0)},
              dates, reps=40)
    texts = set(TEXTS.values())
    check("一通り: 判定の言葉が決めた中にある・3つの対象が集計される・大負けの線を変えた参考と画面の案の線の数え上げがある",
          bool((res["verdict"]["text"] in texts or res["verdict"]["text"].startswith("判定できない"))
               and set(res["scene"]) == {SET_ALL, SET_NEAR, SET_PASS} and set(res["others"]) == {"big5", "big15"}
               and set(res["marks"][SET_ALL]["lines"]) == {"star", "tri"}))
    note(f"  → {'全部そろった' if ok_all else 'そろわないものがある'}")
    return ok_all


# --------------------------------------------------------------------------- 実データ

def load_real(data_dir: str):
    """
    実データの取引の表・対象・選定日（実験138 の load_real と同じ読み方に、選定日を足したもの）。
    対象は実験134 の前向きの期間の付け方（候補の全部・惜しい帯以上・通った行）。新しいデータへの切り出しは呼ぶ側で行う。
    """
    df = E134.load_candidates(data_dir)
    new_candidates = int((pd.to_datetime(df["Date"]) >= pd.Timestamp(NEW_START)).sum())
    first = df["Date"].min() - pd.Timedelta(days=200)
    days = E135.market_days(data_dir, df["Date"].min() - pd.Timedelta(days=90))
    bars = LT.load_bars(data_dir, start=first, extra=("AdjL", "AdjVo"))
    df = E134.attach_outcomes(df, bars)
    P, pinfo = E131.build_paths(df[["Code", "Date"]], bars, E135.empty_topix())
    ctx = E135.make_context(P, df, days)
    ret134 = df["ret"].to_numpy(dtype=float)[ctx["row"]]
    same = int(np.isclose(ret134, ctx["cur"], rtol=0, atol=1e-9).sum())
    if same != len(P):
        raise SystemExit("今の売り方の損益が live_track.forward と合わない")
    worst = E135.check_schedules(P, ctx, {"損切り": E135.stop_schedule(P), "見切り": E135.cut_schedule(len(P)),
                                          "合図なし": np.zeros(len(P), dtype=np.int64)})
    if max(worst.values()) > 1e-9:
        raise SystemExit("損益の表が e131_exit_rl.simulate と合わない")
    s, floored = E8.scale_at(P.keys, bars)
    del bars
    T = E8.trades_from_paths(P, s, ctx["month"], ctx["period"], {"R": ctx["R"], "hit_day": ctx["hit_day"], "cur": ctx["cur"]})
    dates = pd.to_datetime(P.keys["Date"]).to_numpy(dtype="datetime64[D]")
    if not np.array_equal(month_of(dates), np.asarray(T.month)):
        raise SystemExit("選定日が取引の表の月と合わない")
    new = new_mask(dates)
    sets = {SET_ALL: new.copy(), SET_NEAR: new & np.asarray(ctx["sets"][SET_NEAR], dtype=bool),
            SET_PASS: new & np.asarray(ctx["sets"][SET_PASS], dtype=bool)}
    d = pd.to_datetime(P.keys["Date"])
    info = {"paths": pinfo, "same_as_live_track": same, "floored": int(floored.sum()), "no_scale": int((~np.isfinite(s)).sum()),
            "first": str(d.min().date()), "last": str(d.max().date()), "new": int(new.sum()),
            "new_candidates": new_candidates, "new_in_forward": int((new & np.asarray(ctx["sets"][SET_ALL], dtype=bool)).sum())}
    return T, sets, dates, info


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="実験144: 式（距離 ÷ 荒さ）は、新しいデータ（選定日 2026年11月以降）でも、荒さの目安より当たるか")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--check-only", action="store_true", help="件数だけ（点の当たり具合は出さない）")
    ap.add_argument("--selfcheck", action="store_true", help="部品の確かめ（作りものの世界。実データは読まない）")
    ap.add_argument("--ruler", type=int, default=0, metavar="N", help="物差しの確かめ: 作りものの世界を N 回ずつ")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--boot", type=int, default=N_BOOT, help="月・週のブロックのブートストラップの回数")
    ap.add_argument("--out", default=None, help=f"集計の書き出し先（既定は data-dir の {OUT_JSON}）")
    args = ap.parse_args(argv)
    out_path = args.out or os.path.join(args.data_dir, OUT_JSON)

    log("=" * 78)
    log(f"実験144 式（距離 ÷ 荒さ）は、新しいデータ（選定日 {NEW_START} 以降。どの実験でも成績を出していない取引）でも、買う前の"
        "値動きが荒い順より、大負けになる取引の日を見分けられるか（検証だけ）")
    log(f"  大負け: 今の売り方の最終損益が {EVENT_JA['big']} / 判定の場面: プラスで引けた日（まだ指値に届いていない日）/ 判定の対象: "
        f"新しいデータの{JUDGED}")
    log(f"  判定: 順位の当たり具合の差（式 − 荒さ）が、標準誤差（月と週の大きいほう）の {Z:g}倍を超えて正・大負けで終わった取引"
        f"（プラスの場面のあるもの）が {MIN_EVENTS}件以上")
    log("=" * 78)

    def write(res: Dict, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(E134._plain(res), fh, ensure_ascii=False, indent=1)
        stamp(f"集計を書いた: {path}")

    if args.selfcheck:
        return 0 if parts_check() else 1
    if args.ruler:
        out = ruler(args.ruler, args.workers, note=stamp)
        report_ruler(out)
        write(out, os.path.splitext(out_path)[0] + "_ruler.json")
        return 0
    if not args.check_only and os.path.exists(out_path):
        log(f"\n  集計が既にある（{out_path}）。実データの成績を出すのは 1回だけなので、回さない")
        return 1

    T, sets, dates, info = load_real(args.data_dir)
    stamp(f"取引 {len(T):,}件を読んだ（新しいデータ {info['new']:,}件）")
    counts = count_new(T, sets, dates)
    report_counts(counts, info)
    if args.check_only:
        log("\n  （確かめだけ。点の当たり具合は出していない）")
        return 0
    if counts[JUDGED]["event_trades"] < MIN_EVENTS:
        log(f"\n  大負けで終わった取引（プラスの場面のあるもの）が {MIN_EVENTS}件に満たないので、本番は回さない（集計は書かない）")
        return 1
    res = run(T, sets, dates, reps=args.boot, note=stamp)
    res["population"] = {"info": info, "counts": counts}
    report(res)
    write(res, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
