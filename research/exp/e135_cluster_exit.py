#!/usr/bin/env python3
"""
実験135: 保有中の銘柄が銘柄クラスタ地図（research/cluster_map.py・docs/CLUSTER_MAP.md）のどこに居るかを、売りの合図に
使えるか（検証だけ。本番の売りのルール・買いの規則・モデル・画面は変えない）。

運用者の依頼（2026-12-09）「Bに使えるか検証したいです。」
B は、実験134 の答え（§107-1）の後に示した次の選択肢「売り方の検証を再開する（買った後に持ち続けるか売るか。保留中の実験131）」。
地図（クラスタ）を、その「持ち続けるか・売るか」の判断に使えるかを測る。

回す前に決めたこと（運用者の選択 2026-12-09、AskUserQuestion。docs/MODEL_ADOPTION_RULES.md §107-2・§108）
  確かめる形        保有中の位置を合図にする。持っている間、毎日の引けでその銘柄が地図のどのクラスタに居るかを見て、過去の候補で
                    「持ち続けるより翌朝売ったほうが良かった」クラスタに居たら、翌営業日の寄りで売る。+10% の指値と 20営業日目の
                    終値はそのまま残す（今の売り方に、地図の合図を足す形）
  「使える」の線    今の売り方と同じ行で比べて、−10%以下で終わる割合（大きな負け）が 2SE を超えて減り、かつ 1取引の平均が
                    下がらない。前向き・過半の期間・同じ日の候補どうしで入れ替える確かめも課す（下の判定の ①②③④a⑤）。
                    ④b・④c は、質問には書かなかったが、成績を見る前に足した条件（厳しくする方向だけ。理由は下）
  地図なしの売り方  損切り −8%（終値で判断）と 10日目の見切りを、同じ行で並べる（参考。判定に使わない）。実験131 が見ずに残して
                    いた期間（窓3〜9）について、この2つの成績を見ることになる（強化学習のエージェントの成績は見ない）

取引の約束（live_track.forward・実験131 と同じ。値動きの部品は e131_exit_rl の Paths・simulate を使う）
  買い: 選定日（0日目）の翌営業日（1日目）の寄り。k日目（k = 1〜19）の引けの後に、その日までに分かる情報だけで決め、売ると
  決めたら k+1 日目の寄りで売る。+10% の指値は毎日置き、届けば +10% ちょうど（寄りで +10% を超えた日も、合図で寄りに売る日も
  +10% で頭打ち。控えめな側）。指値はその日の判断より先に効く。20日目まで持っていたら 20日目の終値。
  1〜20日目に値の付かない日がある取引は外す（件数を出す）。損益は %（売値 ÷ 買値 − 1）。手数料・税・すべりは入れない

地図の上の位置
  k日目の引けのクラスタ = その日の全銘柄の中での順位から、地図の当てはめ（106時点・K=8・乱数0。実験134 と同じ）の一番近い
  クラスタ。地図に載らない日（値のある列が少ない・その日の表に無い）は「合図なし」と数える。
  候補のない営業日と、最後の選定日の後の営業日（保有中の日）の全銘柄の表を、実験134 の表と同じ作りで足す

合図の決め方（前向き。期間ごと・地図ごと。期間は実験134 と同じ半年）
  過去 = その期間の最初の営業日より前に売買の結果が出ている候補の全部（実験131 の選択「候補すべてで学習」と同じ）。
  クラスタ c ごとに「c に初めて居た日の引けの翌朝に売る」規則を過去の取引に当て、その規則で実際に売ることになった取引
  （その日にまだ指値に届いていない取引）について、損益の差（売った損益 − 今の売り方の損益）の平均が、月でまとめた標準誤差の
  Z 倍を超えて正で、件数が SIGNAL_MIN_N 以上のクラスタを「売りの合図のクラスタ」にする。
  その期間の取引は、k = 1〜19日目の引けに合図のクラスタに居たら（最初の日に）翌朝売る

判定（地図ごと。前向きの期間の、購入条件を通った行で。3つの地図 = 3枠）
  差は、同じ行での（地図の合図を足した売り方）−（今の売り方）。Δloss = 大きな負けの割合の差（pt）、Δmean = 1取引の平均の差（pt）
    ①  Δloss < 0
    ②  通った行が PERIOD_MIN_N 件以上ある期間の半分を超える期間で Δloss < 0（合図が付かなかった期間は差が 0 で、数に入れる）
    ③  −Δloss が、月でまとめた標準誤差の Z 倍を超える
    ④a 同じ選定日の候補どうしで「地図の動き」（0〜19日目のクラスタの並び）を入れ替えて、合図を決めるところからやり直す。
        SHUFFLES 回のうち Δloss が実際以下だった回数から p_a = (1 + 回数) / (1 + SHUFFLES)。これが PERM_P 以下
        （合図が「その頃は早く売るほうが良かった」というだけで付くなら、入れ替えても同じように付いて同じように減る）
    ④b 同じ半年の、購入条件を通った行どうしで「合図の出る日」を入れ替える（売る回数と時期はそのまま、どの取引を売るかだけを
        でたらめにする）。N_PERM 回のうち Δloss が実際以下だった回数から p_b = (1 + 回数) / (1 + N_PERM)。これが PERM_P 以下
        （早く売れば大きな負けは必ず減る。地図が「どの取引を・いつ売るか」を当てていなければ、でたらめに売っても同じだけ減る）
    ④c ④a と同じ手順で、入れ替える相手を「同じ選定日で、買ったとき（選定日の引け）のクラスタも同じ候補」に限る。
        p_c が PERM_P 以下
        （通った行は、同じ日のほかの候補と、買ったときの場所が違う（通った行の約9割がテクニカルだけの地図の C8）。④a の
          入れ替えは通った行に「ほかの場所から始まった動き」を渡すので、差が「買ったときの場所」だけで出ていても通りうる。
          買ったときの場所は買う前に分かっていることで、保有中の合図ではない。保有中の動きに情報があるかを見るのが ④c）
    ⑤  Δmean ≥ 0
  7つともそろったときだけ「使える」。どの期間にも合図のクラスタが付かなければ「合図が付かず、比べられない」（裏付けなし）。
  3枠を別々に判定するので、どれも効かなくても偶然で1枠が通る見込みは最大で約 8%（3 × PERM_P）

参考（判定に使わない）
  - 地図なしの売り方: 損切り −8%（k日目の終値が買値の −8% 以下なら翌朝売る）＋指値、10日目の引けで見切って翌朝売る＋指値
  - 意味で決めた合図: 買ったとき（選定日の引け）のクラスタと違うクラスタに居たら翌朝売る（過去の成績で決めない）
  - 地図の合図を、惜しい帯以上・候補の全部の行に当てたとき（同じ向きか）
  - 地図を、最初の前向きの期間より前の時点だけで当てはめ直したとき（地図の形に先の時点が入らない版）
  - 地図の合図 − 地図なしの売り方（同じ行での差）
  読み方: 「使える」になっても、地図なしの売り方より大きな負けの減り方が少ないか、1取引の平均が低ければ、「単純な売り方で足りる」
  と書く。当てはめ直した地図で「使える」にならなければ、「地図の形に先の時点が入っていたため、の疑いが残る」と書く

確かめ（本番の成績を見る前に回す。どれも、実際の地図の合図の成績は出さない）
  --check-only  データと、成績に依らない確かめ（今の売り方の損益が live_track.forward と同じ・損益の表が e131_exit_rl.simulate
                と同じ・地図に載る割合・件数）
  --pit-check Y 先読みの確かめ。Y 年の年末より後のデータ（日足・決算・指標・市場区分）を消して全銘柄の表を作り直し、その年の
                最後の PIT_DAYS 営業日について、消す前の表と、地図の30列の値・割り当てたクラスタが同じかを比べる
                （地図の上の位置が、その日までの値だけで決まっているか。売りの合図に先の値が混ざると、効くように見えてしまう）
  --placebo N   物差しの確かめ。地図の動きを入れ替えた作りものの回を N 回ずつ作り、判定の一式（①〜⑤）を当てて、いくつ
                「使える」になるかを数える。入れ替え方は2つ: 同じ選定日の候補どうし（地図に銘柄ごとの情報が無い世界）と、
                同じ選定日で買ったときのクラスタも同じ候補どうし（買ったときの場所の違いだけが残る世界）
  --power N     物差しの確かめ。「先を知っている合図」を通った行に仕込んで N 回ずつ回し、どれだけ強い合図なら ①②③④b⑤ が
                そろうかを見る（今の売り方で大きな負けになる取引のうち POWER_FRACS の割合に、売れば大きな負けにならない日に
                合図を出す。同じ数の外れの合図も、大きな負けにならない取引に出す。合図を決める段と ④a・④c は通さないので、
                出る割合は見つけやすさの上限）

公開ログには集計だけ（件数・平均・割合）。銘柄・日付ごとの値は出さない。全営業日の表（銘柄ごとの値）は research/_data の下に
置く（.gitignore。公開しない）。

    exp=e135_cluster_exit.py                       # 全部（保有中の日の表が無ければ作る）
    exp=e135_cluster_exit.py --check-only          # データと確かめだけ（どの売り方の成績も比べない）
    exp=e135_cluster_exit.py --pit-check 2023 2024 # 先読みの確かめ
    exp=e135_cluster_exit.py --placebo 20          # 物差しの確かめ（入れ替え）
    exp=e135_cluster_exit.py --power 200           # 物差しの確かめ（見つけられる強さ）
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing
import os
import re
import sys
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cluster_map as CM  # noqa: E402
import e131_exit_rl as E131  # noqa: E402
import e134_cluster_candidates as E134  # noqa: E402
import lab  # noqa: E402
import live_track as LT  # noqa: E402

# --------------------------------------------------------------------------- 決めたこと（回す前。§108）

#: 購入条件・惜しい帯・売り方・大きな負け・標準誤差の倍率・期間の件数の下限は、実験134 と同じ値
LINE = E134.LINE
NEAR = E134.NEAR
TARGET = E134.TARGET
HOLD = E134.HOLD
LOSS = E134.LOSS
Z = E134.Z
PERIOD_MIN_N = E134.PERIOD_MIN_N
#: 合図のクラスタに要る過去の件数（「そのクラスタに初めて居た日の翌朝に売る」規則で、実際に売ることになった取引の数）
SIGNAL_MIN_N = 100
#: ④a・④c: 候補どうしで地図の動きを入れ替える回数 / ④b: 同じ半年の通った行どうしで合図の出る日を入れ替える回数
SHUFFLES = 200
N_PERM = 2000
#: ④a・④b・④c で、実際の差が入れ替えた回の差のどこまで下なら通すか（片側）
PERM_P = 0.025
#: 参考の売り方（実験131 と同じ値）: 終値が買値のこの % 以下なら翌朝売る / この日の引けで見切って翌朝売る
STOP_REF = E131.STOP_REF
HOLD10 = E131.HOLD10
#: 物差しの確かめ（--power）で仕込む合図の強さ（今の売り方で大きな負けになる取引のうち、合図を出す割合）
POWER_FRACS: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.5)
#: 物差しの確かめ（--placebo）の入れ替え方と、その乱数の始まり（④a・④c の乱数 0〜SHUFFLES−1 と重ならないようにする）
PLACEBO_KINDS: Tuple[str, ...] = ("day", "start")
PLACEBO_JA = {"day": "同じ選定日の候補どうしで入れ替えた回（地図から銘柄ごとの情報を消す）",
              "start": "同じ選定日で、買ったときのクラスタも同じ候補どうしで入れ替えた回（買ったときの場所は残し、保有中の動きの情報を消す）"}
PLACEBO_SEED = 10_000
#: 先読みの確かめ（--pit-check）で比べる営業日の数（その年の最後から）と、地図の列が読む年ごとの表（表の名前 -> 日付の列）
PIT_DAYS = 10
PIT_FAMILIES = {"bars": "Date", "fins": "DiscDate", "valuation": "Date", "master_hist": "Date"}

if E131.HOLD != HOLD or E131.LIMIT != TARGET:
    raise RuntimeError("実験131 と実験134 の売り方（保有日数・指値）が合っていない")

DATA_DIR = lab.DATA_DIR
#: 保有中の日（候補のない営業日・最後の選定日の後の営業日）の全銘柄の表の置き場（銘柄ごとの値。公開しない）
HOLD_DIR = os.path.join(CM.OUT_DIR, "daily_hold")
#: 地図の当てはめ: cl = 全時点（実験134・ビューアと同じ）、past = 最初の前向きの期間より前の時点だけ
FITS: Tuple[str, ...] = ("cl", "past")
FIT_JA = {"cl": "地図（全時点で当てはめ）", "past": "当てはめ直した地図（最初の前向きの期間より前の時点だけ）"}
#: 行の組（判定は「通った行」だけ。ほかは参考）
SET_PASS, SET_NEAR, SET_ALL = "通った行", "惜しい帯以上", "候補の全部"

log = E134.log
stamp = E134.stamp


# --------------------------------------------------------------------------- 保有中の日付と、地図の動き

def market_days(data_dir: str, start: pd.Timestamp) -> np.ndarray:
    """日足のある営業日（start の年から。昇順）。日付の列だけを読む。"""
    paths = [p for p in sorted(glob.glob(os.path.join(data_dir, "bars_*.parquet")))
             if os.path.basename(p)[5:9].isdigit() and int(os.path.basename(p)[5:9]) >= pd.Timestamp(start).year]
    if not paths:
        raise SystemExit(f"日足（bars_*.parquet）がありません: {data_dir}")
    d = pd.concat([pd.read_parquet(p, columns=["Date"])["Date"].drop_duplicates() for p in paths], ignore_index=True)
    return np.sort(pd.to_datetime(d).unique()).astype("datetime64[ns]")


def hold_days(cand_dates: Iterable, days: np.ndarray) -> List[pd.Timestamp]:
    """
    保有中の日のうち、候補のある営業日に入っていない日: 最初の候補の日から後の営業日（days）で、候補のない日。
    最後の選定日の後の営業日も入る（その日に買った取引の 1〜19日目）。
    """
    cand = {pd.Timestamp(x) for x in pd.to_datetime(list(cand_dates))}
    if not cand:
        return []
    first = min(cand)
    return [pd.Timestamp(d) for d in days if pd.Timestamp(d) >= first and pd.Timestamp(d) not in cand]


def bar_dates(keys: pd.DataFrame, bars: pd.DataFrame, upto: int = HOLD) -> np.ndarray:
    """
    keys（Code・Date = 選定日）ごとの、その銘柄の日足の日付（0日目 〜 upto 日目）。(行, upto + 1)。日足が無い分は NaT。
    日の数え方は live_track.forward・e131_exit_rl.build_paths と同じ（その銘柄の日足の並びで数える）。
    """
    code = keys["Code"].astype(str).to_numpy()
    want = pd.to_datetime(keys["Date"]).to_numpy().astype("datetime64[ns]")
    out = np.full((len(keys), upto + 1), np.datetime64("NaT"), dtype="datetime64[ns]")
    by_code = pd.Series(np.arange(len(keys))).groupby(code).indices
    b = bars.loc[bars["Code"].astype(str).isin(set(code)), ["Code", "Date"]].sort_values(["Code", "Date"])
    for c, g in b.groupby("Code", sort=False):
        rows = by_code.get(str(c))
        if rows is None:
            continue
        dates = g["Date"].to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(dates, want[rows])
        for r, i in zip(rows, pos):
            if i < len(dates) and dates[i] == want[r]:
                seg = dates[i:i + upto + 1]
                out[r, :len(seg)] = seg
    return out


def trajectories(code: Sequence, dates: np.ndarray, labels: pd.DataFrame, cols: Sequence[str]) -> Dict[str, np.ndarray]:
    """
    取引ごとの「地図の動き」: 列 k = k日目（0 = 選定日）の引けのクラスタ（0〜K−1）。地図に載らない日は −1。(行, 日数) の int8。
    dates は bar_dates の返り値（の 0〜HOLD−1 日目）、labels は全銘柄の表（Code・Date と cols。Code・Date は重ならない）。
    """
    if labels.duplicated(["Code", "Date"]).any():
        raise ValueError("クラスタの表の Code・Date が重なっている")
    n, w = dates.shape
    flat = pd.DataFrame({"Code": np.repeat(np.asarray(code).astype(str), w), "Date": dates.ravel()})
    m = flat.merge(labels[["Code", "Date"] + list(cols)], on=["Code", "Date"], how="left")
    if len(m) != len(flat):
        raise ValueError("クラスタを付けたら行が増えた")
    out = {}
    for c in cols:
        v = pd.to_numeric(m[c], errors="coerce").to_numpy(dtype=float)
        out[c] = np.where(np.isfinite(v), v, -1.0).astype(np.int8).reshape(n, w)
    return out


# --------------------------------------------------------------------------- 売る日を決めたときの損益

def outcome_table(P: "E131.Paths") -> Dict[str, np.ndarray]:
    """
    取引ごとの「k日目の引けに売ると決めたときの損益（%）」の表 R（(行, HOLD)。列 0 = 合図では売らない = 今の売り方）と、
    指値に届いた日 hit_day（1〜HOLD。届かなければ HOLD + 1）、今の売り方の損益 cur（= R の列 0）。
    k日目の引けの時点で既に指値で売れている取引（hit_day ≤ k）には合図が効かないので、今の売り方の損益のまま。
    まだ売れていない取引は k+1 日目の寄りで売る（+TARGET% で頭打ち）。e131_exit_rl.simulate（指値を残す版）と同じ約束。
    """
    n = len(P)
    hit = np.column_stack([P.hit(d) for d in range(1, HOLD + 1)]) if n else np.zeros((0, HOLD), dtype=bool)
    any_hit = hit.any(axis=1)
    hit_day = np.where(any_hit, hit.argmax(axis=1) + 1, HOLD + 1).astype(np.int64)
    cur = np.where(any_hit, TARGET, P.r_close(HOLD))
    R = np.empty((n, HOLD), dtype=float)
    R[:, 0] = cur
    for k in range(1, HOLD):
        R[:, k] = np.where(hit_day <= k, cur, P.sell_pay(k, "L"))
    return {"R": R, "hit_day": hit_day, "cur": cur}


def first_signal(sig: np.ndarray) -> np.ndarray:
    """
    合図の表（(行, HOLD) の真偽。列 k = k日目の引けに合図が出ているか。列 0 = 選定日は見ない）から、最初に合図の出る日
    （1〜HOLD−1。出なければ 0）。k日目の値は k日目までの列だけで決まる（後の列を変えても、それより前の合図の日は変わらない）。
    """
    s = np.array(sig, dtype=bool)
    if s.ndim != 2:
        raise ValueError("合図の表は (行, 日数)")
    if s.shape[1]:
        s[:, 0] = False
    return np.where(s.any(axis=1), s.argmax(axis=1), 0).astype(np.int64)


def apply_schedule(R: np.ndarray, kstar: np.ndarray) -> np.ndarray:
    """「最初に合図の出る日」kstar（0 = 合図なし）で売ったときの損益（%）。"""
    return R[np.arange(len(R)), kstar]


def sold_by_signal(hit_day: np.ndarray, kstar: np.ndarray) -> np.ndarray:
    """合図で実際に売ることになった取引（合図の日にまだ指値に届いていない）。"""
    return (kstar >= 1) & (hit_day > kstar)


def schedule_hold_fn(kstar: np.ndarray) -> Callable[[int, np.ndarray], np.ndarray]:
    """e131_exit_rl.simulate に渡す方針（kstar の日の引けに売ると決める）。R の表と同じ損益になることの確かめに使う。"""
    return lambda k, rows: kstar[rows] != k


def stop_schedule(P: "E131.Paths", level: float = STOP_REF) -> np.ndarray:
    """参考: 損切り。k日目の終値が買値の level% 以下になった最初の日（その翌朝に売る）。"""
    sig = np.zeros((len(P), HOLD), dtype=bool)
    for k in range(1, HOLD):
        sig[:, k] = P.r_close(k) <= level
    return first_signal(sig)


def cut_schedule(n: int, day: int = HOLD10) -> np.ndarray:
    """参考: 見切り。day 日目の引けで見切る（その翌朝に売る）。"""
    return np.full(n, day, dtype=np.int64)


def moved_schedule(traj: np.ndarray) -> np.ndarray:
    """
    参考: 意味で決めた合図。買ったとき（選定日の引け = 列 0）のクラスタと違うクラスタに居た最初の日（1〜HOLD−1）。
    どちらかが地図に載らない日は合図なし。
    """
    t = np.asarray(traj)
    return first_signal((t != t[:, [0]]) & (t >= 0) & (t[:, [0]] >= 0))


# --------------------------------------------------------------------------- 合図のクラスタ（過去の取引だけで決める）

def mean_clustered(d, groups) -> Tuple[float, float]:
    """
    d の平均と、groups（月など）でまとめた標準誤差（CR0: sqrt(Σ_g (Σ_{i∈g} (d_i − 平均))²) / 件数。実験134 の
    diff_clustered と同じまとめ方）。空なら平均も SE も欠測。組が1つだけなら SE は欠測（まとめた誤差を出せない）。
    """
    d = np.asarray(d, dtype=float)
    if len(d) == 0:
        return float("nan"), float("nan")
    m = float(d.mean())
    g = np.asarray(groups)
    if g.dtype.kind in "iu" and int(g.max()) - int(g.min()) < 100_000:
        inv = (g - g.min()).astype(np.int64)        # 月の番号のような小さい整数は、並べ替えずに数える（入れ替えを何千回も回すため）
        s = np.bincount(inv, weights=d - m)[np.bincount(inv) > 0]
    else:
        _, inv = np.unique(g, return_inverse=True)
        s = np.bincount(inv, weights=d - m)
    if len(s) < 2:
        return m, float("nan")
    return m, float(np.sqrt((s ** 2).sum()) / len(d))


def cluster_gains(traj: np.ndarray, R: np.ndarray, hit_day: np.ndarray, k: int = CM.K) -> Tuple[np.ndarray, np.ndarray]:
    """
    クラスタ c ごとの規則「c に初めて居た日の引けの翌朝に売る」を全部の取引に当てたときの、損益の差（規則 − 今の売り方。%）と、
    その規則で実際に売ることになったか（その日にまだ指値に届いていないか）。どちらも (行, k)。
    """
    n = len(traj)
    gain = np.zeros((n, k), dtype=float)
    touched = np.zeros((n, k), dtype=bool)
    for c in range(k):
        ks = first_signal(traj == c)
        gain[:, c] = apply_schedule(R, ks) - R[:, 0]
        touched[:, c] = sold_by_signal(hit_day, ks)
    return gain, touched


def signal_clusters(gain: np.ndarray, touched: np.ndarray, rows: np.ndarray, month: np.ndarray,
                    min_n: int = SIGNAL_MIN_N, z: float = Z) -> Tuple[List[int], List[Dict]]:
    """
    rows（過去の取引の行番号）だけで決める「売りの合図のクラスタ」: 規則で実際に売ることになった取引が min_n 件以上あり、
    損益の差の平均が、月でまとめた標準誤差の z 倍を超えて正。返すのは (クラスタの番号, クラスタごとの {n, mean, se, picked})。
    """
    rows = np.asarray(rows, dtype=np.int64)
    out, table = [], []
    for c in range(gain.shape[1]):
        r = rows[touched[rows, c]]
        m, se = mean_clustered(gain[r, c], month[r])
        ok = bool(len(r) >= min_n and np.isfinite(se) and m > z * se)
        table.append({"cluster": c + 1, "n": int(len(r)), "mean": m, "se": se, "picked": ok})
        if ok:
            out.append(c)
    return out, table


def forward_schedule(traj: np.ndarray, gain: np.ndarray, touched: np.ndarray, splits: List[Dict],
                     month: np.ndarray) -> Tuple[np.ndarray, Dict[str, List[int]], Dict[str, List[Dict]]]:
    """
    前向きの合図。期間ごとに、過去の取引（splits の "tr"）だけで合図のクラスタを決め、その期間の取引（"te"）の「最初に合図の
    出る日」を入れる（1〜HOLD−1。合図なし・どの期間にも入らない取引は 0）。返すのは (日, 期間ごとの合図のクラスタ, 期間ごとの表)。
    """
    kstar = np.zeros(len(traj), dtype=np.int64)
    picked: Dict[str, List[int]] = {}
    tables: Dict[str, List[Dict]] = {}
    for s in splits:
        chosen, table = signal_clusters(gain, touched, s["tr"], month)
        picked[s["period"]] = chosen
        tables[s["period"]] = table
        te = s["te"]
        if chosen and len(te):
            kstar[te] = first_signal(np.isin(traj[te], chosen))
    return kstar, picked, tables


# --------------------------------------------------------------------------- 比べ方と判定

def compare_rule(new: np.ndarray, cur: np.ndarray, rows: np.ndarray, period: np.ndarray, month: np.ndarray,
                 sold: Optional[np.ndarray] = None, kstar: Optional[np.ndarray] = None) -> Dict:
    """
    rows（真偽）の行で、売り方 new と今の売り方 cur（どちらも 1取引の損益 %）を同じ行で比べる。
    d_loss = 大きな負け（LOSS 以下）の割合の差（new − cur。pt）、d_mean = 1取引の平均の差（pt）。SE は月でまとめる。
    periods = rows の行が PERIOD_MIN_N 件以上ある期間の数、ups = そのうち d_loss < 0 の期間の数。
    sold（真偽）を渡すと、合図で売った件数と割合・売ると決めた日の平均（kstar）も入れる。
    """
    use = np.asarray(rows, dtype=bool)
    a, b = np.asarray(new, dtype=float)[use], np.asarray(cur, dtype=float)[use]
    n = int(use.sum())
    nan = float("nan")
    out = {"n": n, "loss_cur": nan, "loss_new": nan, "d_loss": nan, "se_loss": nan, "hit_cur": nan, "hit_new": nan,
           "mean_cur": nan, "mean_new": nan, "d_mean": nan, "se_mean": nan, "periods": 0, "ups": 0,
           "sold": 0, "sold_share": nan, "sold_day": nan}
    if n == 0:
        return out
    la, lb = (a <= LOSS) * 100.0, (b <= LOSS) * 100.0
    g = np.asarray(month)[use]
    d_loss, se_loss = mean_clustered(la - lb, g)
    d_mean, se_mean = mean_clustered(a - b, g)
    eps = 1e-9
    out.update(loss_cur=float(lb.mean()), loss_new=float(la.mean()), d_loss=d_loss, se_loss=se_loss,
               hit_cur=float((b >= TARGET - eps).mean() * 100.0), hit_new=float((a >= TARGET - eps).mean() * 100.0),
               mean_cur=float(b.mean()), mean_new=float(a.mean()), d_mean=d_mean, se_mean=se_mean)
    pp = np.asarray(period)[use]
    for p in sorted(set(pp)):
        m = pp == p
        if int(m.sum()) >= PERIOD_MIN_N:
            out["periods"] += 1
            out["ups"] += int((la[m] - lb[m]).mean() < 0)
    if sold is not None:
        s = np.asarray(sold, dtype=bool)[use]
        out["sold"] = int(s.sum())
        out["sold_share"] = float(s.mean() * 100.0)
        if kstar is not None and s.any():
            out["sold_day"] = float(np.asarray(kstar)[use][s].mean())
    return out


def judge(c: Dict) -> Dict[str, bool]:
    """
    判定の ①②③⑤。① 大きな負けの割合が減る（d_loss < 0）② 半分を超える期間で減る（periods // 2 + 1 以上）
    ③ 減り方が Z × SE を超える ⑤ 1取引の平均が下がらない（d_mean ≥ 0）。④a・④b は final_verdict で足す。
    """
    d, se = c["d_loss"], c["se_loss"]
    c1 = bool(np.isfinite(d) and d < 0)
    c2 = bool(c["periods"] > 0 and c["ups"] >= c["periods"] // 2 + 1)
    c3 = bool(np.isfinite(d) and np.isfinite(se) and -d > Z * se)
    c5 = bool(np.isfinite(c["d_mean"]) and c["d_mean"] >= 0)
    return {"direction": c1, "majority": c2, "beyond": c3, "mean_kept": c5, "ok": c1 and c2 and c3 and c5}


def lower_tail_p(real: float, null: Sequence[float]) -> float:
    """
    実際の差 real が、入れ替えた回の差 null の中でどれだけ下か（片側）。p = (1 + real 以下だった回数) / (1 + 回数)。
    同じ値は「real 以下」に数える（通しにくい側）。real が欠測なら p も欠測。
    """
    if real is None or not np.isfinite(real):
        return float("nan")
    null = np.asarray(null, dtype=float)
    return (1.0 + int((null <= real + 1e-9).sum())) / (1.0 + len(null))


def schedule_permutation(R: np.ndarray, kstar: np.ndarray, rows: np.ndarray, period: np.ndarray,
                         n_perm: int = N_PERM, seed: int = 0) -> Dict[str, np.ndarray]:
    """
    ④b。rows（真偽）の行の「最初に合図の出る日」を、同じ期間の rows の行どうしで入れ替える（売る回数と時期はそのまま、
    どの取引を売るかだけをでたらめにする）。入れ替えた回ごとの d_loss・d_mean（今の売り方との差。pt）を返す。
    """
    idx = np.flatnonzero(np.asarray(rows, dtype=bool))
    Rr, ks, pp = R[idx], np.asarray(kstar)[idx], np.asarray(period)[idx]
    cur = Rr[:, 0]
    base_loss = float((cur <= LOSS).mean() * 100.0) if len(idx) else float("nan")
    groups = [np.flatnonzero(pp == p) for p in sorted(set(pp))]
    rng = np.random.default_rng(seed)
    ar = np.arange(len(idx))
    dl = np.full(n_perm, np.nan)
    dm = np.full(n_perm, np.nan)
    if not len(idx):
        return {"d_loss": dl, "d_mean": dm}
    for j in range(n_perm):
        k2 = ks.copy()
        for g in groups:
            k2[g] = ks[g][rng.permutation(len(g))]
        new = Rr[ar, k2]
        dl[j] = float((new <= LOSS).mean() * 100.0) - base_loss
        dm[j] = float((new - cur).mean())
    return {"d_loss": dl, "d_mean": dm}


def same_day_perm(day_id: np.ndarray, seed: int) -> np.ndarray:
    """
    同じ選定日（day_id が同じ）の行どうしを入れ替える並び。out[i] = 行 i が受け取る行の番号。1件だけの日は動かない。
    """
    day_id = np.asarray(day_id)
    rng = np.random.default_rng(seed)
    base = np.argsort(day_id, kind="stable")
    order = np.lexsort((rng.random(len(day_id)), day_id))
    out = np.empty(len(day_id), dtype=np.int64)
    out[base] = order
    return out


def start_strata(day_id: np.ndarray, start: np.ndarray) -> np.ndarray:
    """
    ④c の入れ替えの組の番号: 同じ選定日で、買ったとき（選定日の引け）のクラスタも同じ行が同じ番号になる。
    start は地図の動きの列 0（−1 = 地図に載らない 〜 K−1）。
    """
    return np.asarray(day_id, dtype=np.int64) * (CM.K + 1) + (np.asarray(start, dtype=np.int64) + 1)


# --------------------------------------------------------------------------- 一式（地図の動き1つ分）

def evaluate(traj: np.ndarray, ctx: Dict, sets: Optional[Sequence[str]] = None) -> Dict:
    """
    地図の動き traj（(行, HOLD)）から、合図のクラスタを期間ごとに決め（過去の取引だけ）、前向きの期間の取引に当てて、
    行の組ごとに今の売り方と比べる。ctx は make_context の返り値。sets を渡すと、その行の組だけ比べる（入れ替えの回用）。
    """
    gain, touched = cluster_gains(traj, ctx["R"], ctx["hit_day"])
    kstar, picked, tables = forward_schedule(traj, gain, touched, ctx["splits"], ctx["month"])
    new = apply_schedule(ctx["R"], kstar)
    sold = sold_by_signal(ctx["hit_day"], kstar)
    cells = {name: compare_rule(new, ctx["cur"], ctx["sets"][name], ctx["period"], ctx["month"], sold, kstar)
             for name in (ctx["sets"] if sets is None else sets)}
    return {"kstar": kstar, "new": new, "picked": picked, "tables": tables, "cells": cells,
            "any": bool(any(len(v) for v in picked.values()))}


def schedule_cells(kstar: np.ndarray, ctx: Dict) -> Dict[str, Dict]:
    """決まった「売ると決める日」kstar の売り方を、行の組ごとに今の売り方と比べる（参考の売り方・意味で決めた合図に使う）。"""
    new = apply_schedule(ctx["R"], kstar)
    sold = sold_by_signal(ctx["hit_day"], kstar)
    return {name: compare_rule(new, ctx["cur"], rows, ctx["period"], ctx["month"], sold, kstar)
            for name, rows in ctx["sets"].items()}


def perm_summary(real: float, null: np.ndarray) -> Dict:
    """入れ替えた回の差のまとめ（p・平均・下から 2.5% の値・回数）。"""
    null = np.asarray(null, dtype=float)
    return {"p": lower_tail_p(real, null), "n": int(len(null)), "mean": float(null.mean()) if len(null) else float("nan"),
            "q025": float(np.quantile(null, 0.025)) if len(null) else float("nan")}


def shuffle_test(trajs: Dict[str, np.ndarray], real: Dict[str, Dict], ctx: Dict, n: int = SHUFFLES,
                 within_start: bool = False) -> Dict[str, Dict]:
    """
    ④a・④c。地図の動きを候補どうしで入れ替える（乱数 0〜n−1）たびに、合図のクラスタを決めるところからやり直し、通った行の
    d_loss を出す。入れ替えるのは、④a（within_start = False）が同じ選定日の候補どうし（どの地図も同じ並び）、
    ④c（within_start = True）が同じ選定日で、買ったとき（選定日の引け）のクラスタも同じ候補どうし（地図ごとの並び）。
    返すのは地図ごとの {p, n, mean, q025, any（合図が付いた回数）, ok（①②③⑤ がそろった回数）}。
    実際のデータで合図が付かなかった地図は p が欠測。
    """
    null = {key: np.zeros(n) for key in trajs}
    any_n = {key: 0 for key in trajs}
    ok_n = {key: 0 for key in trajs}
    ids = {key: start_strata(ctx["day_id"], traj[:, 0]) if within_start else ctx["day_id"] for key, traj in trajs.items()}
    for seed in range(n):
        for key, traj in trajs.items():
            ev = evaluate(traj[same_day_perm(ids[key], seed)], ctx, sets=(SET_PASS,))
            c = ev["cells"][SET_PASS]
            null[key][seed] = c["d_loss"] if np.isfinite(c["d_loss"]) else 0.0
            any_n[key] += int(ev["any"])
            ok_n[key] += int(judge(c)["ok"])
    out = {}
    for key in trajs:
        d = real[key]["cells"][SET_PASS]["d_loss"] if real[key]["any"] else float("nan")
        out[key] = {**perm_summary(d, null[key]), "any": any_n[key], "ok": ok_n[key]}
    return out


def final_verdict(ev: Dict, pa: Dict, pb: Dict, pc: Dict, line: float = PERM_P) -> Dict:
    """
    判定。①②③⑤（judge）に ④a（pa["p"] ≤ line）・④b（pb["p"] ≤ line）・④c（pc["p"] ≤ line）を足す。7つともそろった
    ときだけ ok（「使える」）。どの期間にも合図のクラスタが付かなければ measurable = False（「合図が付かず、比べられない」）。
    """
    j = judge(ev["cells"][SET_PASS])
    a = bool(np.isfinite(pa["p"]) and pa["p"] <= line)
    b = bool(np.isfinite(pb["p"]) and pb["p"] <= line)
    c = bool(np.isfinite(pc["p"]) and pc["p"] <= line)
    measurable = bool(ev["any"])
    return {**j, "p_a": pa["p"], "p_b": pb["p"], "p_c": pc["p"], "beyond_era": a, "beyond_random": b, "beyond_start": c,
            "measurable": measurable, "ok": bool(measurable and j["ok"] and a and b and c)}


def verdict_text(v: Dict) -> str:
    if not v["measurable"]:
        return "裏付けなし（合図が付かず、比べられない）"
    m = E134._mark
    return (f"{'**使える**' if v['ok'] else '裏付けなし'}（① {m(v['direction'])} ② {m(v['majority'])} ③ {m(v['beyond'])} "
            f"④a {m(v['beyond_era'])} p = {v['p_a']:.3f} ④b {m(v['beyond_random'])} p = {v['p_b']:.3f} "
            f"④c {m(v['beyond_start'])} p = {v['p_c']:.3f} ⑤ {m(v['mean_kept'])}）")


def verdicts(trajs: Dict[str, np.ndarray], ctx: Dict, shuffles: int = SHUFFLES, n_perm: int = N_PERM) -> Dict[str, Dict]:
    """
    地図ごとの判定の一式: 実際の比べ（ev）・④a（p_a）・④b（p_b。入れ替えた回の d_mean の平均つき）・④c（p_c）・判定（verdict）。
    """
    rows = ctx["sets"][SET_PASS]
    real = {m: evaluate(t, ctx) for m, t in trajs.items()}
    pa = shuffle_test(trajs, real, ctx, shuffles)
    pc = shuffle_test(trajs, real, ctx, shuffles, within_start=True)
    out = {}
    for m, ev in real.items():
        null_b = schedule_permutation(ctx["R"], ev["kstar"], rows, ctx["period"], n_perm, 0)
        d = ev["cells"][SET_PASS]["d_loss"] if ev["any"] else float("nan")
        pb = {**perm_summary(d, null_b["d_loss"]),
              "d_mean": float(np.mean(null_b["d_mean"])) if len(null_b["d_mean"]) else float("nan")}
        out[m] = {"ev": ev, "p_a": pa[m], "p_b": pb, "p_c": pc[m], "verdict": final_verdict(ev, pa[m], pb, pc[m])}
    return out


# --------------------------------------------------------------------------- データを組む

def make_context(P: "E131.Paths", df: pd.DataFrame, days: np.ndarray, min_train: int = E134.MIN_TRAIN_ROWS) -> Dict:
    """
    値動きがそろう取引 P（keys の _row = df の行番号）について、前向きの期間・過去の取引・行の組・損益の表をまとめる。
    期間と百分位は実験134 の forward_split・forward_rows をそのまま使う（百分位は過去の候補の全部のスコアの分布で付ける）。
    過去の取引 = 実験134 の過去の行のうち値動きがそろい、その銘柄の 20日目の日付が期間の最初の営業日より前の取引。
    """
    n = len(P)
    row = P.keys["_row"].to_numpy(dtype=np.int64)
    splits_df = E134.forward_split(df, days, min_train=min_train)
    period_df, fmin_df = E134.forward_rows(len(df), splits_df)
    pos = np.full(len(df), -1, dtype=np.int64)
    pos[row] = np.arange(n)
    end = P.end_date.astype("datetime64[ns]")
    splits = []
    for s in splits_df:
        i = int(np.searchsorted(days, np.datetime64(E134.period_start(s["period"]), "ns")))
        first_day = days[i] if i < len(days) else np.datetime64("NaT")
        tr = pos[s["tr"]]
        tr = tr[tr >= 0]
        tr = tr[end[tr] < first_day]
        te = pos[s["te"]]
        splits.append({"period": s["period"], "tr": tr, "te": te[te >= 0]})
    period = period_df[row]
    fmin = fmin_df[row]
    d = pd.to_datetime(P.keys["Date"])
    month = (d.dt.year * 12 + d.dt.month).to_numpy()
    _, day_id = np.unique(d.to_numpy().astype("datetime64[ns]"), return_inverse=True)
    in_test = period != ""
    T = outcome_table(P)
    return {"n": n, "row": row, "splits": splits, "period": period, "fmin": fmin, "month": month, "day_id": day_id,
            "sets": {SET_PASS: in_test & (fmin >= LINE), SET_NEAR: in_test & (fmin >= NEAR), SET_ALL: in_test},
            "R": T["R"], "hit_day": T["hit_day"], "cur": T["cur"],
            "periods": [s["period"] for s in splits], "train_rows": {s["period"]: int(len(s["tr"])) for s in splits}}


def check_schedules(P: "E131.Paths", ctx: Dict, schedules: Dict[str, np.ndarray]) -> Dict[str, float]:
    """損益の表 R で出した損益が、e131_exit_rl.simulate（指値を残す版）と同じか（売り方ごとの差の最大。%）。"""
    out = {}
    for name, ks in schedules.items():
        sim = E131.simulate(P, schedule_hold_fn(ks), "L")["ret"].to_numpy(dtype=float)
        out[name] = float(np.abs(sim - apply_schedule(ctx["R"], ks)).max()) if len(P) else 0.0
    return out


# --------------------------------------------------------------------------- 物差しの確かめ

#: placebo_counts が子プロセスに渡すもの（fork で引き継ぐ。回している間だけ入っている）
_PLACEBO: Dict = {}


def _placebo_one(j: int) -> Dict[str, Dict[str, bool]]:
    """物差しの確かめの1回分（乱数 PLACEBO_SEED + j で入れ替えた作りものの回に、判定の一式を当てる）。"""
    trajs, ctx, kind = _PLACEBO["trajs"], _PLACEBO["ctx"], _PLACEBO["kind"]
    fake = {}
    for key, traj in trajs.items():
        ids = ctx["day_id"] if kind == "day" else start_strata(ctx["day_id"], traj[:, 0])
        fake[key] = traj[same_day_perm(ids, PLACEBO_SEED + j)]
    out = {}
    for key, r in verdicts(fake, ctx, _PLACEBO["shuffles"], _PLACEBO["n_perm"]).items():
        v = r["verdict"]
        five = bool(v["measurable"] and v["direction"] and v["majority"] and v["beyond"] and v["mean_kept"])
        out[key] = {"any": bool(v["measurable"]), "five": five, "a": bool(five and v["beyond_era"]),
                    "b": bool(five and v["beyond_random"]), "c": bool(five and v["beyond_start"]), "all": bool(v["ok"])}
    return out


def placebo_counts(trajs: Dict[str, np.ndarray], ctx: Dict, n: int, kind: str = "day", shuffles: int = SHUFFLES,
                   n_perm: int = N_PERM, workers: int = 1) -> Dict[str, Dict[str, int]]:
    """
    物差しの確かめ。地図の動きを入れ替えた作りものの回を n 回（乱数 PLACEBO_SEED 〜）作り、それぞれに判定の一式（verdicts）を
    当てて、地図ごとに数える: any = 合図のクラスタが付いた回、five = ①②③⑤ がそろった回、a・b・c = そのうち ④a・④b・④c も
    通った回、all = 7つともそろった回（「使える」になった回）。
      kind = "day"    同じ選定日の候補どうしで入れ替える（地図に銘柄ごとの情報が無い世界。④a が確かめる形そのもの）
      kind = "start"  同じ選定日で、買ったときのクラスタも同じ候補どうしで入れ替える（買ったときの場所の違いだけが残る世界。
                      ④c が確かめる形そのもの。同じ組にほかの候補が居ない取引は動かない）
    workers > 1 なら回を子プロセスに分ける（数え方は同じ）。
    """
    if kind not in PLACEBO_KINDS:
        raise ValueError(f"入れ替え方は {PLACEBO_KINDS} のどれか")
    _PLACEBO.update(trajs=trajs, ctx=ctx, kind=kind, shuffles=shuffles, n_perm=n_perm)
    try:
        if workers > 1 and n > 1:
            with multiprocessing.get_context("fork").Pool(min(workers, n)) as pool:
                runs = pool.map(_placebo_one, range(n))
        else:
            runs = [_placebo_one(j) for j in range(n)]
    finally:
        _PLACEBO.clear()
    return {key: {"runs": n, **{k: int(sum(r[key][k] for r in runs)) for k in ("any", "five", "a", "b", "c", "all")}}
            for key in trajs}


def alone_share(ids: np.ndarray, rows: np.ndarray) -> float:
    """rows（真偽）の行のうち、入れ替えの組（ids が同じ行）に自分しか居ない行の割合（%）。入れ替えても動かない行。"""
    ids = np.asarray(ids)
    rows = np.asarray(rows, dtype=bool)
    if not rows.any():
        return float("nan")
    _, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
    return float((cnt[inv][rows] == 1).mean() * 100.0)


def planted_schedule(ctx: Dict, frac: float, rng: np.random.Generator) -> np.ndarray:
    """
    「先を知っている合図」を通った行に仕込む。今の売り方で大きな負けになる取引のうち frac の割合を選び、売れば大きな負けに
    ならない日（まだ指値に届いておらず、翌朝売った損益が LOSS を上回る日）から1日を選んで合図を出す（そういう日が無ければ
    出さない）。同じ数だけ、大きな負けにならない取引にも、まだ売れていない日から1日を選んで合図を出す（外れの合図）。
    """
    rows = np.flatnonzero(ctx["sets"][SET_PASS])
    R, hit_day, cur = ctx["R"], ctx["hit_day"], ctx["cur"]
    ks = np.zeros(ctx["n"], dtype=np.int64)
    big = rows[cur[rows] <= LOSS]
    rest = rows[cur[rows] > LOSS]
    n_sig = int(round(len(big) * frac))
    days = np.arange(1, HOLD)
    for i in rng.permutation(big)[:n_sig]:
        ok = days[(hit_day[i] > days) & (R[i, 1:] > LOSS)]
        if len(ok):
            ks[i] = rng.choice(ok)
    for i in rng.permutation(rest)[:n_sig]:
        ok = days[hit_day[i] > days]
        if len(ok):
            ks[i] = rng.choice(ok)
    return ks


def power_rates(ctx: Dict, n: int, fracs: Sequence[float] = POWER_FRACS, n_perm: int = N_PERM) -> List[Dict]:
    """仕込んだ合図の強さ frac ごとに、n 回のうち ①②③⑤ がそろった回・④b もそろった回と、差の平均。"""
    out = []
    rows = ctx["sets"][SET_PASS]
    for f in fracs:
        five = both = 0
        dl, dm = [], []
        for seed in range(n):
            rng = np.random.default_rng(seed)
            ks = planted_schedule(ctx, f, rng)
            c = compare_rule(apply_schedule(ctx["R"], ks), ctx["cur"], rows, ctx["period"], ctx["month"])
            dl.append(c["d_loss"])
            dm.append(c["d_mean"])
            if not judge(c)["ok"]:
                continue
            five += 1
            null = schedule_permutation(ctx["R"], ks, rows, ctx["period"], n_perm, seed)
            both += int(lower_tail_p(c["d_loss"], null["d_loss"]) <= PERM_P)
        out.append({"frac": f, "runs": n, "five": five, "all": both,
                    "d_loss": float(np.mean(dl)) if dl else float("nan"), "d_mean": float(np.mean(dm)) if dm else float("nan")})
    return out


# --------------------------------------------------------------------------- 表示

def _clusters(ids: Iterable[int]) -> str:
    ids = list(ids)
    return "・".join(f"C{i + 1}" for i in ids) if ids else "なし"


def cell_line(name: str, c: Dict) -> str:
    """1行: 件数・大きな負け・+10%・1取引の平均（今の売り方 → 比べる売り方）と差。件数が 10 未満なら割合は出さない。"""
    if c["n"] < 10:
        return f"  {name}: {c['n']}件（10件未満なので割合は出さない）"
    sold = f"・合図で売った {c['sold']:,}件（{c['sold_share']:.1f}%" + (
        f"・決めた日の平均 {c['sold_day']:.1f}日目）" if np.isfinite(c["sold_day"]) else "）")
    return (f"  {name}（{c['n']:,}件）: 大きな負け {c['loss_cur']:.1f}% → {c['loss_new']:.1f}%（差 {c['d_loss']:+.1f}pt・SE {c['se_loss']:.1f}・"
            f"減った期間 {c['ups']}/{c['periods']}）・+10% 到達 {c['hit_cur']:.1f}% → {c['hit_new']:.1f}%・"
            f"1取引の平均 {c['mean_cur']:+.2f}% → {c['mean_new']:+.2f}%（差 {c['d_mean']:+.2f}pt・SE {c['se_mean']:.2f}）{sold}")


def base_line(name: str, ctx: Dict, rows: np.ndarray) -> str:
    r = ctx["cur"][np.asarray(rows, dtype=bool)]
    if len(r) < 10:
        return f"  {name}: {len(r)}件"
    return (f"  {name}: {len(r):,}件・大きな負け {(r <= LOSS).mean() * 100:.1f}%・+10% 到達 {(r >= TARGET - 1e-9).mean() * 100:.1f}%・"
            f"1取引の平均 {r.mean():+.2f}%")


def report_map(ja: str, r: Dict) -> None:
    """地図1つ分の報告（r は verdicts の返り値の1つ）。"""
    ev, pa, pb, pc, v = r["ev"], r["p_a"], r["p_b"], r["p_c"], r["verdict"]
    log(f"\n■ {ja}")
    log("  合図のクラスタ（過去の取引だけで決めた。期間ごと）: " + " / ".join(f"{p} {_clusters(c)}" for p, c in ev["picked"].items()))
    for name in (SET_PASS, SET_NEAR, SET_ALL):
        log(cell_line(name, ev["cells"][name]))
    if ev["any"]:
        for mark, what, q in (("④a", "同じ選定日の候補どうしで地図の動きを入れ替えた", pa),
                              ("④c", "同じ選定日で、買ったときのクラスタも同じ候補どうしで地図の動きを入れ替えた", pc)):
            log(f"  {mark} {what} {q['n']}回: 合図が付いた {q['any']}回・d_loss の平均 {q['mean']:+.2f}pt・"
                f"下から 2.5% の値 {q['q025']:+.2f}pt・実際以下だった割合 p = {q['p']:.3f}（①②③⑤ がそろった {q['ok']}回）")
        log(f"  ④b 通った行どうしで合図の出る日を入れ替えた {pb['n']}回: d_loss の平均 {pb['mean']:+.2f}pt・下から 2.5% の値 {pb['q025']:+.2f}pt・"
            f"実際以下だった割合 p = {pb['p']:.3f}（d_mean の平均 {pb['d_mean']:+.2f}pt）")
    log(f"  判定: {verdict_text(v)}")


def learning_table(table: List[Dict]) -> str:
    """クラスタごとの「初めて居た日の翌朝に売る」規則の、過去の取引での損益の差（件数が 10 未満なら出さない）。"""
    parts = []
    for t in table:
        if t["n"] < 10:
            parts.append(f"C{t['cluster']} {t['n']}件")
        else:
            se = f"{t['se']:.2f}" if np.isfinite(t["se"]) else "—"
            parts.append(f"C{t['cluster']} {t['n']:,}件 {t['mean']:+.2f}pt（SE {se}）{'★' if t['picked'] else ''}")
    return " / ".join(parts)


# --------------------------------------------------------------------------- 実行

def run(P: "E131.Paths", ctx: Dict, T: Dict[str, np.ndarray], shuffles: int = SHUFFLES, n_perm: int = N_PERM) -> Dict:
    """
    本番。地図の合図の判定（地図ごと）と、参考（地図なしの売り方・意味で決めた合図・当てはめ直した地図・地図なしとの差）を
    表示して、集計を返す（銘柄ごとの値は入れない）。T は trajectories の返り値（cl_<地図>・past_<地図>）。
    """
    res: Dict = {"maps": {}, "verdict": {}, "ref": {}, "moved": {}, "past": {}, "verdict_past": {}, "vs_simple": {}}
    rows = ctx["sets"][SET_PASS]
    main_trajs = {m: T[f"cl_{m}"] for m in CM.MODES}
    t0 = time.time()
    real = verdicts(main_trajs, ctx, shuffles, n_perm)
    stamp(f"④a・④c の入れ替え {shuffles}回ずつと ④b の入れ替え {n_perm}回が終わった（{time.time() - t0:.0f}秒）")

    def keep(r: Dict) -> Dict:
        ev = r["ev"]
        return {"picked": {p: [c + 1 for c in cl] for p, cl in ev["picked"].items()}, "cells": ev["cells"],
                "tables": ev["tables"], "any": ev["any"], "p_a": r["p_a"], "p_b": r["p_b"], "p_c": r["p_c"]}

    log("\n■ 2. 地図の合図（k日目の引けに合図のクラスタに居たら翌朝売る。+10% の指値と 20日目の終値はそのまま）")
    schedules = {}
    last = ctx["periods"][-1] if ctx["periods"] else None
    for m in CM.MODES:
        r = real[m]
        report_map(CM.MODE_JA[m], r)
        if last is not None:
            log(f"  過去の取引での「初めて居た日の翌朝に売る」規則の損益の差（{last} の時点。★ = 合図のクラスタ）: "
                f"{learning_table(r['ev']['tables'][last])}")
        schedules[f"地図の合図・{CM.MODE_JA[m]}"] = r["ev"]["kstar"]
        res["maps"][m] = keep(r)
        res["verdict"][m] = r["verdict"]
    worst = check_schedules(P, ctx, schedules)
    log("\n  確かめ: 地図の合図の損益が e131_exit_rl.simulate と同じ（差の最大 %）: "
        + " / ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    if max(worst.values()) > 1e-9:
        raise SystemExit("地図の合図の損益が e131_exit_rl.simulate と合わない")
    res["check_schedules"] = worst

    log("\n■ 3. 参考（判定に使わない）")
    log("  3-1. 地図なしの売り方（＋指値）")
    simple = {f"損切り {STOP_REF:g}%（終値で判断）": stop_schedule(P), f"{HOLD10}日目の引けで見切り": cut_schedule(len(P))}
    for name, ks in simple.items():
        cells = schedule_cells(ks, ctx)
        res["ref"][name] = cells
        for s in (SET_PASS, SET_NEAR, SET_ALL):
            log(cell_line(f"{name}・{s}", cells[s]))

    log("  3-2. 意味で決めた合図: 買ったときのクラスタと違うクラスタに居たら翌朝売る（過去の成績で決めない）")
    for m in CM.MODES:
        ks = moved_schedule(main_trajs[m])
        cells = schedule_cells(ks, ctx)
        null_b = schedule_permutation(ctx["R"], ks, rows, ctx["period"], n_perm, 0)
        pb = perm_summary(cells[SET_PASS]["d_loss"], null_b["d_loss"])
        j = judge(cells[SET_PASS])
        log(cell_line(f"{CM.MODE_JA[m]}・{SET_PASS}", cells[SET_PASS]))
        log(f"    ①②③⑤ {E134._mark(j['ok'])}（① {E134._mark(j['direction'])} ② {E134._mark(j['majority'])} ③ {E134._mark(j['beyond'])} "
            f"⑤ {E134._mark(j['mean_kept'])}）・④b と同じ入れ替え: d_loss の平均 {pb['mean']:+.2f}pt・p = {pb['p']:.3f}")
        res["moved"][m] = {"cells": cells, "judge": j, "p_b": {**pb, "d_mean": float(np.mean(null_b["d_mean"]))}}

    log("  3-3. 当てはめ直した地図（最初の前向きの期間より前の時点だけ）での、同じ手順")
    past = verdicts({m: T[f"past_{m}"] for m in CM.MODES}, ctx, shuffles, n_perm)
    for m in CM.MODES:
        r = past[m]
        log(f"  {CM.MODE_JA[m]}: 合図のクラスタ " + " / ".join(f"{p} {_clusters(c)}" for p, c in r["ev"]["picked"].items()))
        log("  " + cell_line(SET_PASS, r["ev"]["cells"][SET_PASS]))
        log(f"    判定（同じ条件）: {verdict_text(r['verdict'])}")
        res["past"][m] = keep(r)
        res["verdict_past"][m] = r["verdict"]

    log("  3-4. 地図の合図 − 地図なしの売り方（通った行の同じ行での差。負 = 地図の合図のほうが大きな負けが少ない）")
    for m in CM.MODES:
        if not real[m]["ev"]["any"]:
            log(f"  {CM.MODE_JA[m]}: 合図が付かなかったので比べない")
            continue
        res["vs_simple"][m] = {}
        for name, ks in simple.items():
            c = compare_rule(real[m]["ev"]["new"], apply_schedule(ctx["R"], ks), rows, ctx["period"], ctx["month"])
            res["vs_simple"][m][name] = c
            log(f"  {CM.MODE_JA[m]} − {name}: 大きな負け {c['d_loss']:+.1f}pt（SE {c['se_loss']:.1f}）・"
                f"1取引の平均 {c['d_mean']:+.2f}pt（SE {c['se_mean']:.2f}）")

    log("\n■ 4. 判定のまとめ（「使える」は ①②③④a④b④c⑤ がそろったときだけ）")
    for m in CM.MODES:
        log(f"  {CM.MODE_JA[m]}: {verdict_text(res['verdict'][m])}")
    return res


def tables_ready(dates: Iterable, cache_dir: str, size: int = E134.CHUNK_DAYS) -> bool:
    """dates の全銘柄の表（実験134 の universe_days の控え）が cache_dir に全部そろっているか（同じ日付の並び・同じ列）。"""
    chunks = E134.chunk_days(dates, size)
    path = os.path.join(cache_dir, "manifest.json")
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as fh:
        old = json.load(fh)
    want = {"dates": [str(d.date()) for ch in chunks for d in ch], "size": size, "cols": E134.KEEP}
    return old == want and all(os.path.exists(os.path.join(cache_dir, f"daily_{j:02d}.parquet")) for j in range(len(chunks)))


def labels_key(cand_dates: Sequence, extra: Sequence, first: pd.Timestamp, snapshot: str, daily_dir: str,
               hold_dir: str) -> Dict:
    """クラスタの表の控えが、いまの全銘柄の表・地図の時点の表から作ったものかを見分ける鍵（日付の並び・表の更新時刻）。"""
    def newest(d: str) -> float:
        return max((os.path.getmtime(x) for x in glob.glob(os.path.join(d, "daily_*.parquet"))), default=0.0)

    def span(dates: Sequence) -> List:
        return [len(dates), str(pd.Timestamp(dates[0]).date()), str(pd.Timestamp(dates[-1]).date())] if len(dates) else [0, "", ""]

    st = os.stat(snapshot) if os.path.exists(snapshot) else None
    return {"cand": span(cand_dates), "extra": span(extra), "first": str(pd.Timestamp(first).date()),
            "snapshot": [st.st_size, st.st_mtime] if st else None, "daily": newest(daily_dir), "hold": newest(hold_dir),
            "k": CM.K, "seed": CM.SEED, "cols": list(CM.COLS), "fits": list(FITS)}


def load_labels(data_dir: str, cand_dates: Sequence, days: np.ndarray, snapshot: str, first: pd.Timestamp,
                daily_dir: str, hold_dir: str) -> Tuple[pd.DataFrame, Dict]:
    """
    候補のある営業日と保有中の日の全銘柄を、地図（全時点の当てはめ・first より前の時点だけの当てはめ）の一番近いクラスタに
    割り当てた表（Code・Date・cl_<地図>・past_<地図>）。全銘柄の表は実験134 と同じ作りで、無い日だけ作る。
    割り当てた表は hold_dir に控える（銘柄ごとの値。公開しない）。全銘柄の表・地図の時点の表が同じなら、次からは読むだけ。
    """
    extra = hold_days(cand_dates, days)
    cache, meta = os.path.join(hold_dir, "labels.parquet"), os.path.join(hold_dir, "labels.json")
    ready = tables_ready(cand_dates, daily_dir) and (not extra or tables_ready(extra, hold_dir)) and os.path.exists(snapshot)
    if ready and os.path.exists(cache) and os.path.exists(meta):
        with open(meta, encoding="utf-8") as fh:
            old = json.load(fh)
        if old.get("key") == E134._plain(labels_key(cand_dates, extra, first, snapshot, daily_dir, hold_dir)):
            labels = pd.read_parquet(cache)
            labels["Code"] = labels["Code"].astype(str)
            labels["Date"] = pd.to_datetime(labels["Date"])
            stamp(f"地図のクラスタの表（控え）{len(labels):,}行")
            return labels, old["info"]
    # 保有中の日の表を先に作る（作るときにメモリの山が高いので、候補のある日の表を読み込む前に済ませる）
    more = None
    if extra:
        more = E134.universe_days(data_dir, extra, hold_dir)
        stamp(f"全営業日の表（保有中の日で、候補のない日）{len(more):,}行・{more['Date'].nunique():,}日"
              f"（{extra[0].date()} 〜 {extra[-1].date()}）")
    daily = E134.universe_days(data_dir, cand_dates, daily_dir)
    stamp(f"全営業日の表（候補のある日）{len(daily):,}行・{daily['Date'].nunique():,}日")
    if more is not None:
        daily = pd.concat([daily, more], ignore_index=True)
        del more
    snap = E134.load_snapshot(snapshot, data_dir)
    fit = E134.fit_map(snap)
    fit_past = E134.fit_map(snap, before=first)
    labels, dropped = E134.assign_clusters(daily, {"cl": fit, "past": fit_past})
    info = {"rows": int(len(daily)), "days": int(daily["Date"].nunique()), "extra_days": int(len(extra)), "dropped": dropped}
    del daily, snap
    E134._trim()
    stamp(f"地図のクラスタを割り当てた {len(labels):,}行（地図に載る行 {dropped['kept']:,} / {dropped['rows']:,}）")
    tmp = cache + ".tmp"
    labels.to_parquet(tmp, index=False)
    os.replace(tmp, cache)
    with open(meta, "w", encoding="utf-8") as fh:
        json.dump(E134._plain({"key": labels_key(cand_dates, extra, first, snapshot, daily_dir, hold_dir), "info": info}), fh)
    return labels, E134._plain(info)


# --------------------------------------------------------------------------- 先読みの確かめ

def truncated_data_dir(data_dir: str, out_dir: str, year: int) -> Dict[str, int]:
    """
    year 年の年末より後のデータを消したデータ置き場を out_dir に作る（元の表へのリンク。年ごとの表は year より後の年を置かない）。
    地図の列が読む年ごとの表（PIT_FAMILIES）は、残した表に year 年の年末より後の日付が無いことを確かめる（あれば止まる）。
    返すのは {kept: 置いた表の数, dropped: 置かなかった表の数}。
    """
    cut = pd.Timestamp(year=int(year), month=12, day=31)
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(out_dir):
        if os.path.islink(os.path.join(out_dir, name)):
            os.remove(os.path.join(out_dir, name))
    kept = dropped = 0
    for name in sorted(os.listdir(data_dir)):
        src = os.path.join(data_dir, name)
        if not os.path.isfile(src):
            continue
        m = re.match(r"^(.+)_(\d{4})\.parquet$", name)
        if m and int(m.group(2)) > cut.year:
            dropped += 1
            continue
        if m and m.group(1) in PIT_FAMILIES:
            col = PIT_FAMILIES[m.group(1)]
            last = pd.to_datetime(pd.read_parquet(src, columns=[col])[col]).max()
            if pd.notna(last) and last > cut:
                raise SystemExit(f"{name} に {cut.date()} より後の日付がある（{col}）。年ごとの分け方が想定と違う")
        os.symlink(os.path.abspath(src), os.path.join(out_dir, name))
        kept += 1
    return {"kept": kept, "dropped": dropped}


def read_days(dates: Iterable, *cache_dirs: str) -> pd.DataFrame:
    """全銘柄の表の控え（実験134 の universe_days が置いたもの）から、dates の日の行だけを読む。無い日があれば止まる。"""
    want = {str(pd.Timestamp(x).date()) for x in dates}
    parts = []
    for cd in cache_dirs:
        path = os.path.join(cd, "manifest.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            man = json.load(fh)
        for j in sorted({i // man["size"] for i, d in enumerate(man["dates"]) if d in want}):
            t = pd.read_parquet(os.path.join(cd, f"daily_{j:02d}.parquet"))
            t["Code"] = t["Code"].astype(str)
            t["Date"] = pd.to_datetime(t["Date"])
            parts.append(t[t["Date"].dt.strftime("%Y-%m-%d").isin(want)])
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"Code": [], "Date": pd.Series(dtype="datetime64[ns]")})
    got = set(out["Date"].dt.strftime("%Y-%m-%d")) if len(out) else set()
    if got != want:
        raise SystemExit(f"全銘柄の表の控えに無い日がある（{len(want - got)}日）。先に --check-only で表を作る")
    return out


def compare_tables(full: pd.DataFrame, cut: pd.DataFrame, fit: Dict[str, Dict]) -> Dict:
    """
    消す前の表 full と、後のデータを消して作り直した表 cut を比べる: 地図の列の値（実験134 の same_values）と、同じ地図の当てはめで
    割り当てたクラスタが同じ行の割合（%。両方で地図に載る行）。返すのは件数と割合だけ。
    """
    same = E134.same_values(full, cut, CM.COLS)
    la, _ = E134.assign_clusters(full, {"cl": fit})
    lb, _ = E134.assign_clusters(cut, {"cl": fit})
    m = la.merge(lb, on=["Code", "Date"], suffixes=("", "_cut"))
    agree = {mode: float((m[f"cl_{mode}"] == m[f"cl_{mode}_cut"]).mean() * 100.0) if len(m) else float("nan") for mode in CM.MODES}
    return {"values": same, "rows": int(len(m)), "only_full": int(len(la) - len(m)), "only_cut": int(len(lb) - len(m)), "agree": agree}


def pit_check(data_dir: str, year: int, days: np.ndarray, fit: Dict[str, Dict], daily_dir: str, hold_dir: str,
              work_dir: str, n_days: int = PIT_DAYS) -> Dict:
    """
    先読みの確かめ。year 年の年末より後のデータ（日足・決算・指標・市場区分）を消して全銘柄の表を作り直し、year 年の最後の
    n_days 営業日について、消す前の表（控え）と、地図の30列の値・割り当てたクラスタが同じかを比べる。
    地図の位置がその日までの値だけで決まっていれば、同じになる。
    """
    cut = pd.Timestamp(year=int(year), month=12, day=31)
    d = [pd.Timestamp(x) for x in days if pd.Timestamp(x) <= cut][-n_days:]
    if not d or d[-1].year != int(year):
        raise SystemExit(f"{year} 年の営業日が無い")
    base = os.path.join(work_dir, f"pit_{int(year)}")
    files = truncated_data_dir(data_dir, os.path.join(base, "data"), year)
    rebuilt = E134.universe_days(os.path.join(base, "data"), d, os.path.join(base, "daily"))
    out = compare_tables(read_days(d, daily_dir, hold_dir), rebuilt, fit)
    out.update(year=int(year), days=len(d), first=str(d[0].date()), last=str(d[-1].date()), files=files)
    return out


def empty_topix() -> pd.DataFrame:
    """e131_exit_rl.build_paths に渡す空の TOPIX（この実験では使わない）。"""
    return pd.DataFrame({"Date": pd.Series(dtype="datetime64[ns]"), "topix": pd.Series(dtype=float)})


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="実験135: 保有中の銘柄の地図の上の位置を、売りの合図に使えるか")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--daily-dir", default=E134.DAILY_DIR, help="全営業日の表（候補のある日。実験134 と同じ置き場）")
    ap.add_argument("--hold-dir", default=HOLD_DIR, help="全営業日の表（保有中の日で、候補のない日）と、クラスタの表の控え")
    ap.add_argument("--snapshot", default=os.path.join(CM.OUT_DIR, "snapshot.parquet"))
    ap.add_argument("--check-only", action="store_true", help="データと確かめだけ（どの売り方の成績も比べない）")
    ap.add_argument("--pit-check", type=int, nargs="+", default=[], metavar="YEAR",
                    help="先読みの確かめ: その年の年末より後のデータを消して作り直した表と比べる（成績は使わない）")
    ap.add_argument("--placebo", type=int, default=0, metavar="N",
                    help="物差しの確かめ: 地図の動きを入れ替えた作りものの回を N 回ずつ作って判定の一式を当てる（実際の合図の成績は出さない）")
    ap.add_argument("--power", type=int, default=0, metavar="N",
                    help="物差しの確かめ: 先を知っている合図を仕込んで N 回ずつ回す（実際の合図の成績は出さない）")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="物差しの確かめ（--placebo）を分ける数")
    ap.add_argument("--shuffles", type=int, default=SHUFFLES, help="④a・④c の入れ替えの回数")
    ap.add_argument("--perm", type=int, default=N_PERM, help="④b の入れ替えの回数")
    ap.add_argument("--out", default=os.path.join(CM.OUT_DIR, "e135.json"), help="集計の書き出し先")
    args = ap.parse_args(argv)

    log("=" * 78)
    log("実験135 保有中の銘柄の「地図の上の位置」を売りの合図に使えるか（検証だけ。今の売り方に合図を足す形）")
    log(f"  売り方: +{TARGET:g}% の指値・{HOLD}営業日目の終値 / 大きな負け: {LOSS:g}%以下 / 購入条件: 3本とも {LINE:g} 以上")
    log(f"  合図のクラスタ: 過去の取引で {SIGNAL_MIN_N}件以上・損益の差の平均が {Z:g}SE を超えて正 / 判定: ①②③④a④b④c⑤"
        f"（④a・④c {args.shuffles}回・④b {args.perm}回・p ≤ {PERM_P}）")
    log("=" * 78)

    def write(res: Dict, suffix: str = "") -> None:
        out = os.path.splitext(args.out)[0] + suffix + ".json"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(E134._plain(res), fh, ensure_ascii=False, indent=1)
        stamp(f"集計を書いた: {out}")

    cand_dates = E134.candidate_dates(args.data_dir)
    stamp(f"候補のある営業日 {len(cand_dates):,}日（{cand_dates[0].date()} 〜 {cand_dates[-1].date()}）")
    df = E134.load_candidates(args.data_dir)
    days = market_days(args.data_dir, df["Date"].min() - pd.Timedelta(days=90))
    splits_df = E134.forward_split(df, days)
    if not splits_df:
        raise SystemExit("前向きの期間が取れない（過去の行が足りない）")
    first = E134.period_start(splits_df[0]["period"])

    if args.pit_check:
        log("\n■ 先読みの確かめ（その年の年末より後のデータを消して作り直した全銘柄の表と、消す前の表を比べる。成績は使わない）")
        fit = E134.fit_map(E134.load_snapshot(args.snapshot, args.data_dir))
        E134._trim()
        res = {"pit": []}
        for year in args.pit_check:
            r = pit_check(args.data_dir, year, days, fit, args.daily_dir, args.hold_dir, args.hold_dir)
            v = r["values"]
            log(f"  {year}年（{r['first']} 〜 {r['last']} の {r['days']}営業日。置いた表 {r['files']['kept']}・置かなかった表 {r['files']['dropped']}）: "
                f"同じ行 {v['rows']:,}行 × {v['cols']}列・値の違う個数 {v['n_diff']:,}（差の最大 相対 {v['max_rel']:.1e}）・"
                f"欠測の食い違い {v['n_nan']:,}・片方だけの行 {v['only_a']:,} / {v['only_b']:,}")
            log(f"    クラスタが同じ行の割合（{r['rows']:,}行）: "
                + " / ".join(f"{CM.MODE_JA[m]} {r['agree'][m]:.2f}%" for m in CM.MODES))
            res["pit"].append(r)
            E134._trim()
        write(res, "_pit")
        return 0

    labels, linfo = load_labels(args.data_dir, cand_dates, days, args.snapshot, first, args.daily_dir, args.hold_dir)
    E134._trim()

    log("\n■ 0. 確かめ")
    bars = LT.load_bars(args.data_dir, start=df["Date"].min() - pd.Timedelta(days=90), extra=("AdjL", "AdjVo"))
    df = E134.attach_outcomes(df, bars)
    P, pinfo = E131.build_paths(df[["Code", "Date"]], bars, empty_topix())
    log(f"  候補（6本の out-of-fold がそろう行）{pinfo['rows']:,}件 → 値動きがそろう取引 {pinfo['ok']:,}件（選定日の日足なし {pinfo['no_bar']:,}・"
        f"20日目まで日足が無い {pinfo['short']:,}・値の付かない日がある {pinfo['gap']:,}）")
    ctx = make_context(P, df, days)
    row = ctx["row"]
    ret134 = df["ret"].to_numpy(dtype=float)[row]
    same = int(np.isclose(ret134, ctx["cur"], rtol=0, atol=1e-9).sum())
    log(f"  今の売り方の損益が live_track.forward（実験134 の成績）と一致 {same:,} / {len(P):,}")
    if same != len(P):
        raise SystemExit("今の売り方の損益が live_track.forward と合わない")
    dates = bar_dates(P.keys, bars)
    del bars
    E134._trim()
    if not (dates[:, HOLD] == P.end_date.astype("datetime64[ns]")).all():
        raise SystemExit("保有中の日付が値動きの切り出しと合わない")
    cols = [f"{f}_{m}" for f in FITS for m in CM.MODES]
    T = trajectories(P.keys["Code"].to_numpy(), dates[:, :HOLD], labels, cols)
    del labels
    E134._trim()
    cover = {c: float((T[c][:, 1:] >= 0).mean() * 100.0) for c in cols}
    log("  保有中の日（1〜19日目）で地図に載る割合: " + " / ".join(f"{CM.MODE_JA[m]} {cover[f'cl_{m}']:.1f}%" for m in CM.MODES))
    stay = {m: float((T[f"cl_{m}"][:, 1:] == T[f"cl_{m}"][:, [0]]).all(axis=1).mean() * 100.0) for m in CM.MODES}
    log("  19日目まで買ったときのクラスタに居続ける取引の割合: " + " / ".join(f"{CM.MODE_JA[m]} {stay[m]:.1f}%" for m in CM.MODES))
    done134 = df["done"].to_numpy(dtype=bool)
    period_df, fmin_df = E134.forward_rows(len(df), splits_df)
    pass134 = int(((period_df != "") & (fmin_df >= LINE) & done134).sum())
    log(f"  前向きの期間 {len(ctx['periods'])}個: {'・'.join(ctx['periods'])}（過去の取引 {min(ctx['train_rows'].values()):,} 〜 "
        f"{max(ctx['train_rows'].values()):,}件）")
    log(f"  通った行: 実験134 の数え方（結果が出ている行）{pass134:,}件 → 値動きがそろう {int(ctx['sets'][SET_PASS].sum()):,}件")
    alone = {m: {name: alone_share(start_strata(ctx["day_id"], T[f"cl_{m}"][:, 0]), rows) for name, rows in ctx["sets"].items()}
             for m in CM.MODES}
    log("  ④c の入れ替えで動かない行（同じ選定日に、買ったときのクラスタが同じ候補がほかに居ない）の割合: "
        + " / ".join(f"{CM.MODE_JA[m]} 通った行 {alone[m][SET_PASS]:.1f}%・候補の全部 {alone[m][SET_ALL]:.1f}%" for m in CM.MODES))
    alone_day = {name: alone_share(ctx["day_id"], rows) for name, rows in ctx["sets"].items()}
    log(f"  ④a の入れ替えで動かない行（同じ選定日にほかの候補が居ない）の割合: 通った行 {alone_day[SET_PASS]:.1f}%・"
        f"候補の全部 {alone_day[SET_ALL]:.1f}%")
    ks_stop, ks_cut = stop_schedule(P), cut_schedule(len(P))
    rng = np.random.default_rng(0)
    worst = check_schedules(P, ctx, {"損切り": ks_stop, "見切り": ks_cut, "でたらめな日": rng.integers(0, HOLD, len(P)),
                                     "合図なし": np.zeros(len(P), dtype=np.int64)})
    log("  損益の表が e131_exit_rl.simulate と同じ（差の最大 %）: " + " / ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    if max(worst.values()) > 1e-9:
        raise SystemExit("損益の表が e131_exit_rl.simulate と合わない")

    log("\n■ 1. 行の数と今の売り方の成績（値動きがそろう取引）")
    for name, rows in ctx["sets"].items():
        log(base_line(f"{name}（前向きの期間・過去の分布の百分位）", ctx, rows))
    res: Dict = {"paths": pinfo, "labels": linfo, "cover": cover, "stay": stay, "alone": alone, "alone_day": alone_day,
                 "periods": ctx["periods"], "train_rows": ctx["train_rows"], "pass_rows_134": pass134,
                 "rows": {name: int(rows.sum()) for name, rows in ctx["sets"].items()},
                 "decided": {"loss": LOSS, "line": LINE, "near": NEAR, "target": TARGET, "hold": HOLD, "z": Z,
                             "signal_min_n": SIGNAL_MIN_N, "period_min_n": PERIOD_MIN_N, "shuffles": args.shuffles,
                             "perm": args.perm, "perm_p": PERM_P, "stop": STOP_REF, "hold10": HOLD10}}
    main_trajs = {m: T[f"cl_{m}"] for m in CM.MODES}

    if args.check_only:
        log("\n  （確かめだけ。売り方の成績は比べていない）")
        return 0

    if args.placebo:
        res["placebo"] = {}
        for kind in PLACEBO_KINDS:
            t0 = time.time()
            log(f"\n■ 物差しの確かめ: {PLACEBO_JA[kind]} を {args.placebo}回（実際の合図の成績は出さない）")
            counts = placebo_counts(main_trajs, ctx, args.placebo, kind, args.shuffles, args.perm, args.workers)
            for m in CM.MODES:
                c = counts[m]
                log(f"  {CM.MODE_JA[m]}: 合図のクラスタが付いた {c['any']}/{c['runs']}回・①②③⑤ がそろった {c['five']}回"
                    f"（そのうち ④a も通った {c['a']}・④b も通った {c['b']}・④c も通った {c['c']}）・7つともそろった {c['all']}回")
            total = {k: sum(counts[m][k] for m in CM.MODES) for k in ("runs", "any", "five", "a", "b", "c", "all")}
            log(f"  合わせて {total['runs']}枠: 合図が付いた {total['any']}・①②③⑤ がそろった {total['five']}"
                f"（④a も {total['a']}・④b も {total['b']}・④c も {total['c']}）・7つともそろった {total['all']}")
            stamp(f"{kind}: {time.time() - t0:.0f}秒")
            res["placebo"][kind] = counts
    if args.power:
        log(f"\n■ 物差しの確かめ: 先を知っている合図を通った行に仕込んで {args.power}回ずつ（実際の合図の成績は出さない。"
            f"④a・④c は当てていないので、ここで出る割合は見つけやすさの上限）")
        rates = power_rates(ctx, args.power, POWER_FRACS, args.perm)
        for r in rates:
            log(f"  大きな負けになる取引の {r['frac'] * 100:.0f}% に合図（同じ数の外れの合図つき）: 大きな負けの差の平均 {r['d_loss']:+.1f}pt・"
                f"1取引の平均の差の平均 {r['d_mean']:+.2f}pt・①②③⑤ がそろった {r['five']}/{r['runs']}回・④b もそろった {r['all']}回")
        res["power"] = rates
    if args.placebo or args.power:
        write(res, "_ruler")
        return 0

    res.update(run(P, ctx, T, args.shuffles, args.perm))
    write(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
