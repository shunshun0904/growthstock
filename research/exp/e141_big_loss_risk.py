#!/usr/bin/env python3
"""
実験141: 買った後の日足で更新する型（ベイズ推定）の「大負けの確率」は、簡単な目安（含み益が小さい順・買う前の値動きが荒い順）
より、大負けになる取引の日を先に見分けられるか
（リスク管理の物差し。売る規則は置かない。平均の損益では比べない。検証だけ。本番の売りのルール・買いの規則・モデル・画面は
変えない）。

経緯（docs/MODEL_ADOPTION_RULES.md §111〜§113-2・§114）
  実験138・139・140 は「翌朝の寄りで売る規則」を置き、「売った損益 − 待った損益」の平均で判定した。運用者から、売る決まりを
  作りたいのではなく（その時々に対応する）、平均では比べたくない、大負けを減らすためのリスク管理として使いたい、という話が
  あった（2026-12-10。§113-2）。実験140 の主の規則は、大負けをほとんど減らしていなかった（プラスの場面のある 824件で
  92 → 83件）。型の「下落期待値」は平均の差し引きで、売るのは含み益の大きい日になる。大負けは含み益の小さい日からの取引に多い。
  運用者の選択（2026-12-10、AskUserQuestion）
    大負け        今の売り方（+10% の指値・20営業日目の終値）で最後まで持ったときの損益が −10% 以下
    対象の日      含み益がプラスで引けた日（まだ +10% に届いていない日）で判定。含み損で引けた日は参考
    「使える」の線  型の「大負けの確率」が高い順に警告を出したとき、「含み益が小さい順」「買う前の値動きが荒い順」で同じ数の
                    警告を出すより、大負けを多く捕まえる（誤差の 2倍を超えて）

台本を作る段で決めたこと（成績を見る前。運用者には聞いていない。§114 に同じことを書いた）

取引の約束（実験131・135・138・140 と同じ。research/live_track.py の forward と同じ数え方）
  選定日（0日目）の翌営業日（1日目）の寄りで買う。+10% の指値は毎日置き、高値が届いた日に +10% ちょうどで売れる。届かなければ
  20日目の終値で売る。損益は %。手数料・税・すべりは入れない。この実験では、途中で売る規則は置かない

場面（1つの取引に何日もありうる。どれも k日目までの値動きだけで決まる）
  プラスの場面【判定】  k日目（1〜19）の引けで、まだ指値に届いておらず、終値の含み益が 0% 超（実験140 の場面と同じ）
  含み損の場面（参考）  同じく、終値の含み益が 0% 以下
  全部の場面（参考）    指値に届いていない k日目（1〜19）の全部

大負け（場面ごとの答え）
  その取引の、今の売り方の最終損益が −10% 以下（= 指値に届かず、20日目の終値が買値の −10% 以下）。同じ取引の場面は同じ答えに
  なる。参考: −5% 以下・−15% 以下

点（どれも、高いほど「危ない」。k日目の引けまでの値だけで決まる）
  型          型の「大負けの確率」。実験138 の主の型（t 分布・向きも幅も買ってからの日足で更新・事前分布は向きの2つが過去の
              取引の全部、幅の3つが過去の同じ対象の取引から）の事後分布から先の値動きを引き、「指値に届かず、20日目の終値が
              −10% 以下」になった割合。乱数の種と対の数は実験138・140 と同じで、届く確率・待つ損益はプラスの場面で同じ数になる
  含み益      −（終値の含み益）。含み益が小さいほど危ない【目安 1】
  荒さ        ŝ（選定日の終値までの 60本の日足の値動きの、四分位の幅 ÷ 2。買う前に決まる数）【目安 2】
  更新なし    更新なしの型の「大負けの確率」（事前分布のまま。買ってからの日足は、今の含み益と残りの日数にしか使わない）
  式          −（今の終値から −10% までの対数の距離）÷（ŝ × √残りの日数）。含み益・荒さ・残りの日数を1つの式にまとめた目安
  頻度の表    その期間より前に結果の出ている同じ対象の取引の、同じマス（含み益の帯 × 日の帯）の場面が大負けで終わった割合
              （マスが 30場面に満たなければ同じ含み益の帯、それも満たなければ全体）
  残りの日数  20 − k（買ってからの日が浅いほど高い。値動きを何も見ない目安）

判定の数: 順位の当たり具合（AUC）
  大負けの場面と、そうでない場面を1つずつ取り出したとき、大負けの場面のほうに高い点が付いている割合（同じ点は半分に数える）。
  でたらめなら 50%、完全に並べられれば 100%。「点の高い順に警告を出す」ときの「捕まえた割合」を、警告の数を 0 から全部まで
  動かしてならした数と同じもの（運用者は売る決まりを作らないので、警告の数を1つに決めない。数え方は §114）。
  警告の数を 1割・4件に1件・半分に置いたときの「捕まえた割合」（大負けの場面のうち、警告の出ていた場面の割合。同じ点の場面は
  按分する）は、読みやすい例として並べる

判定（前向きの期間の、惜しい帯以上の取引の、プラスの場面で）
      a  大負けで終わった取引（プラスの場面のあるもの）が 30件以上ある（満たなければ「判定できない」）
      b  順位の当たり具合の差（型 − 含み益）が、標準誤差の 2倍を超えて正
      c  順位の当たり具合の差（型 − 荒さ）が、標準誤差の 2倍を超えて正
      a・b・c がそろえば「簡単な目安より当たる」。b か c のどちらかが標準誤差の 2倍を超えて負なら「簡単な目安に負ける」。
      どちらでもなければ「簡単な目安より当たるとは言えない」
  標準誤差は、選定日の月を単位にする（場面は同じ取引の続いた日が多く、同じ月の取引は同じ相場を通るので、場面の数では
  割らない）。月でまとめた式（DeLong の式を月の単位に直したもの）と、月のブロックのブートストラップ（2,000回）の大きいほう

先に決めた読み方
  1. 結論は判定で書く。b・c の片方だけなら「片方の目安には勝つが、もう片方とは区別できない」と添える（判定は「言えない」）
  2. 「当たる」でも、次の差が標準誤差の 2倍を超えなければ、そう書く
       型 − 更新なし  超えなければ「買ってからの日足で幅・向きを更新した分は確かめられない。効いているのは、含み益・買う前の
                      荒さ・残りの日数を型で組み合わせた分」
       型 − 式        超えなければ「ベイズ推定でなくても、3つの数を1つの式にまとめれば同じだけ見分けられる」
       型 − 頻度の表  超えなければ「過去の頻度の表と区別できない」
       型 − 残りの日数  超えなければ「買ってからの日数だけで並べるのと区別できない」
     含み益の帯 × 日の帯をそろえた、型の順位の当たり具合が、50% を標準誤差の 2倍を超えて上回らなければ、「含み益と残りの日数で
     分かること以上は、見分けていない」と書く（標準誤差は月でまとめた式だけ）
  3. 順位の当たり具合の差が 2倍を超えても、警告の数を 1割・4件に1件に置いたときの「捕まえた割合」の差（型 − 目安）が正で
     なければ、「警告を出す側（点の高い側）では差が見えない」と書く
  4. 捕まえた割合が高くても、警告の出た場面の大半は大負けにならない（大負けは少ない）。警告の出た場面のうち「大負けで終わった
     割合」と「待てば +10% に届いた割合」を必ず並べる。警告で手放せば、届いたはずの取引も手放す
  5. 確率の当たり具合（型の言う確率と、実際に大負けになった割合）は参考。全体・確率で3等分した組・含み益の帯・日の帯のマスで、
     差が標準誤差の 4倍（確率は 2ポイントの下限つき）を超えるマスを「外れ」と書く。「外れ」があれば「型の確率の数字を
     そのまま信じてはいけない（順位としてだけ読む）」と書く。線の 4倍は実験138 の線の確かめで決めたもので、大負けの確率では
     線の確かめを回していない。だから判定にしない
  6. 判定は場面（取引 × 日）の単位。1つの取引は場面の数だけ数える。取引の単位の読み（プラスで引けた最初の日の点で比べる）を
     並べ、向きが違えばそう書く。半年の期間ごとの順位の当たり具合も並べ、型が目安を上回る期間が、比べられる期間の半分に
     満たなければ、そう書く。大負けの場面が少ない月にかたまっていれば（多い 3つの月が占める割合）、そう書く
  7. 含み益の帯ごとの大負けの割合は、同じ期間の同じ取引で、もう見ている（§113-1・§113-2。+0〜1% 11.9% 〜 +8〜10% 1.8%）。
     「含み益が小さいほど危ない」は分かっている。新しく見るのは、型の「大負けの確率」（出したことがない）と、点どうしの比べ
  8. 「当たるとは言えない」は「型に見分ける力が無い」ではない。見つけられる差の大きさは、物差しの確かめ（--ruler）で示す
  9. 参考（捕まえた割合・含み益の帯をそろえた読み・取引の単位・通った行・候補の全部・含み損の場面・全部の場面・−5%・−15%）で
     標準誤差の 2倍を超えるものがあっても、判定は変えない（並べる数が多いので、どれかは偶然で超えやすい）
  10. 「当たる」が出ても、本番の売り方は変えない（検証だけ）。売る決まりも作らない

参考（判定に使わない）
  - 点ごとの順位の当たり具合と、警告の数ごとの「捕まえた割合」「警告の出た場面のうち大負けで終わった割合・待てば届いた割合」
  - 含み益の帯をそろえた読み: 同じ含み益の帯の中だけで比べた順位の当たり具合（50% を超えれば、含み益の大きさだけでは
    分からないことを見分けている）。含み益の帯 × 日の帯をそろえた読みも並べる
  - 確率の当たり具合（上の 5）と、型の確率が 5%・10%・20%・30% 以上の場面の数・実際に大負けで終わった割合・待てば届いた割合、
    その高さ以上の日が1日でもあった取引の数（大負け・待てば届いた・どちらでもない）
  - 警告の数を場面の 5% きざみで動かしたときの「捕まえた割合」の並び（図に使う）
  - 取引の単位の読み（プラスで引けた最初の日の点）・警告の出た取引の数え上げ（警告が1日でも出た取引・そのうち大負け・
    そのうち待てば届いた取引）・最初に警告の出た日
  - 大負けの取引のうち、プラスで引けた日が1日も無かった取引の数（プラスの日の警告では捕まえられない）
  - 通った行（買った銘柄。惜しい帯以上の一部。同じ予測で読む）・候補の全部（事前分布を5つとも過去の取引の全部から決めた型。
    プラスの場面だけ。乱数の対は 5,000）・含み損の場面と全部の場面（惜しい帯以上・通った行）・大負けの線を −5%・−15% に
    置いたとき

確かめ（本番の成績を見る前に回す）
  --selfcheck     部品の確かめ（小さい作りものの世界。実データは読まない）
  --worlds        判定の出方の確かめ（型の分かっている作りものの世界で同じ一式を回す。実データは読まない）
  --ruler N       物差しの確かめ（型のとおりの世界を N 回ずつ。標準誤差が世界ごとの散らばりに見合うか・同じ良さの点どうしを
                  比べて偶然で「2倍を超える」割合・型が目安を超えると出る割合。実データは読まない）
  --check-only    件数だけ（型は回さない。その後の結果は出さない）
  --check-model   型を回して、予測の側の数だけ（大負けの確率の分布・実験140 と同じ予測になっているか）。その後の結果は出さない。
                  予測は data-dir の e141_pred.npz に書き、本番はそれを読む（同じ取引・同じ決めごとのときだけ）

  python3 research/exp/e141_big_loss_risk.py --selfcheck
  python3 research/exp/e141_big_loss_risk.py --worlds
  python3 research/exp/e141_big_loss_risk.py --ruler 40
  python3 research/exp/e141_big_loss_risk.py --check-only
  python3 research/exp/e141_big_loss_risk.py --check-model
  python3 research/exp/e141_big_loss_risk.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e131_exit_rl as E131  # noqa: E402
import e134_cluster_candidates as E134  # noqa: E402
import e135_cluster_exit as E135  # noqa: E402
import e136_bayes_after_reach as E  # noqa: E402
import e137_shape_after_reach as E7  # noqa: E402
import e138_exit_before_reach as E8  # noqa: E402
import e140_exit_plus_line as E140  # noqa: E402

# --------------------------------------------------------------------------- 決めたこと
HOLD = E131.HOLD
LIMIT = E131.LIMIT
LOG_LIMIT = E8.LOG_LIMIT
#: 大負けの線（最終損益 %。以下）。最初が判定に使う線（運用者の選択）。ほかは参考
LOSS = E134.LOSS
EVENTS: Tuple[Tuple[str, float], ...] = (("big", LOSS), ("big5", -5.0), ("big15", -15.0))
EVENT_JA = {"big": "−10% 以下", "big5": "−5% 以下", "big15": "−15% 以下"}
#: 型が場面ごとに出す数（実験138 の数に、大負けの確率を足す）
QUANT: Tuple[str, ...] = tuple(E8.QUANT) + tuple(name for name, _ in EVENTS)
#: 判定の対象（運用者の選択。実験138・140 と同じ）
JUDGED = E135.SET_NEAR
#: 型（実験138 の主の型と「更新なし」。候補の全部には、事前分布を5つとも過去の取引の全部から決めた型）
MAIN, NOUP = E8.MAIN, E8.NOUP
MAIN_ALL, NOUP_ALL = E8.ARMS_ALL
#: 先の値動きの乱数（惜しい帯以上は実験138・140 と同じ対の数。候補の全部は参考なので少なくする）と種
N_PAIRS = E8.N_PAIRS
PAIRS_ALL = 5000
SIM_SEED = E8.SIM_SEED
#: 含み益の帯。プラスの帯は実験140 と同じ。含み損の帯は参考の場面と頻度の表に使う（下の端を含み、上の端を含まない。
#: いちばん上の含み損の帯だけ 0% を含む）
PLUS_BANDS = E140.GAIN_BANDS
MINUS_EDGES: Tuple[float, ...] = (-8.0, -5.0, -3.0, -1.0)
DAY_BANDS = E140.DAY_BANDS
N_MINUS = len(MINUS_EDGES) + 1
N_BANDS = N_MINUS + len(PLUS_BANDS)
#: 点（最初が型。高いほど危ない）と、判定で比べる目安・読みで比べる相手
SCORES: Tuple[Tuple[str, str], ...] = (("model", "型（大負けの確率）"), ("gain", "含み益が小さい順"), ("rough", "買う前の値動きが荒い順"),
                                       ("noup", "更新なしの型"), ("dist", "式（距離 ÷ 荒さ）"), ("table", "頻度の表"),
                                       ("days", "残りの日数が多い順"))
SCORE_JA: Dict[str, str] = dict(SCORES)
RIVALS: Tuple[str, ...] = ("gain", "rough")
READS: Tuple[str, ...] = ("noup", "dist", "table", "days")
#: 警告の数（場面の何割に警告を出すか。参考の例）
SHARES: Tuple[float, ...] = (0.10, 0.25, 0.50)
#: 警告の数を動かしたときの並び（場面の 5% きざみ。図に使う参考の数）
CURVE_SHARES: Tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 21))
#: 警告の出た取引を数え上げる点（頻度の表・残りの日数は同じ点の場面が多く、線をまたぐ組をまとめて数えることになるので、入れない）
WARN_SCORES: Tuple[str, ...] = ("model", "gain", "rough", "noup", "dist")
#: 判定の線
Z = E8.Z                      # 判定 b・c、読み
Z_CELL = E8.Z_GROUP           # 確率の当たり具合の「外れ」（参考）
TOL = E8.TOL                  # 確率の差の下限（2ポイント）
MIN_EVENTS = 30               # 判定 a（大負けで終わった取引の数）
N_BOOT = 2000
N_BOOT_REF = 500              # 参考の対象（候補の全部）の「捕まえた割合」の引き直し
BOOT_SEED = 141
CELL_MIN_N = E140.CELL_MIN_N
#: 型の確率の高さごとの読み（参考）
LEVELS: Tuple[float, ...] = (0.05, 0.10, 0.20, 0.30)

#: 判定の出方の確かめ・物差しの確かめで使う世界の大きさ（惜しい帯以上・通った行の件数を実データの件数に近づけた。実験140 と同じ）
WORLD_N = E140.WORLD_N
WORLD_NEAR = E140.WORLD_NEAR
WORLD_PASSED = E140.WORLD_PASSED
WORLD_PAIRS = 4000
RULER_PAIRS = 2000
RULER_BOOT = 400
RULER_SEED = 1_410_000
#: 物差しの確かめの線: 標準誤差の平均が、世界ごとの散らばりの何倍以上か・同じ良さの点どうしで「2倍を超える」割合の上限（%）
RULER_SE_RATIO = 0.9
RULER_FALSE = 10.0

DATA_DIR = E135.DATA_DIR
log = E.log
stamp = E.stamp
_num = E8._num
_pct = E140._pct


def band_name(b: int) -> str:
    """含み益の帯の名前（含み損の帯 → プラスの帯の順）。"""
    if b >= N_MINUS:
        return E140.band_name(b - N_MINUS)
    if b == 0:
        return f"{MINUS_EDGES[0]:g}% 未満".replace("-", "−")
    hi = MINUS_EDGES[b] if b < len(MINUS_EDGES) else 0.0
    return f"{MINUS_EDGES[b - 1]:g}〜{hi:g}%".replace("-", "−")


def day_name(b: int) -> str:
    return E140.day_name(b)


# --------------------------------------------------------------------------- 場面と答え

def open_table(X) -> np.ndarray:
    """全部の場面（(行, HOLD − 1) の真偽。列 k − 1 = k日目）: k日目の引けでまだ指値に届いていない（hit_day > k）。"""
    k = np.arange(1, HOLD)
    return np.asarray(X.hit_day)[:, None] > k[None, :]


def plus_table(X) -> np.ndarray:
    """プラスの場面（実験140 と同じ）: まだ指値に届いておらず、終値の含み益が 0% 超。"""
    return E140.plus_table(X)


def minus_table(X) -> np.ndarray:
    """含み損の場面: まだ指値に届いておらず、終値の含み益が 0% 以下。"""
    return open_table(X) & ~(np.asarray(X.gain) > 0.0)


def gain_band(g: np.ndarray) -> np.ndarray:
    """含み益の帯の番号（0 〜 N_BANDS − 1。含み損の帯 → プラスの帯。+LIMIT% 以上・欠測は −1）。"""
    g = np.asarray(g, dtype=float)
    out = np.full(g.shape, -1, dtype=np.int64)
    with np.errstate(invalid="ignore"):
        minus = g <= 0.0
        out[minus] = np.searchsorted(np.asarray(MINUS_EDGES), g[minus], side="right")
    plus = E140.gain_band(g)
    out[plus >= 0] = plus[plus >= 0] + N_MINUS
    return out


def event_of(T, loss: float = LOSS) -> np.ndarray:
    """取引ごとの答え: 今の売り方の最終損益が loss 以下（指値に届いた取引は +LIMIT% なので、必ず偽）。"""
    return np.asarray(T.R)[:, 0] <= loss


# --------------------------------------------------------------------------- 型の予測

LOG_CUTS: Tuple[Tuple[str, float], ...] = tuple((name, float(np.log1p(v / 100.0))) for name, v in EVENTS)


def simulate_risk(post: np.ndarray, lam_g: np.ndarray, eta_g: np.ndarray, s: float, x0: float, tail: np.ndarray,
                  nu: float, kappa: float, draws: "E8.Draws", cuts: Sequence[Tuple[str, float]] = LOG_CUTS) -> Dict[str, float]:
    """
    1つの場面の「待ったとき」の予測。実験138 の simulate_wait と同じ乱数・同じ式で、同じ数（p・e・loss・dn・se）に、
    cuts の名前ごとの「指値に届かず、最後の終値の対数が線以下」になる確率を足す（big = 大負けの確率）。
    """
    tail = np.asarray(tail, dtype=float)
    m = len(tail)
    g = float(np.expm1(x0) * 100.0)
    if m == 0:
        out = {"p": 0.0, "e": g, "loss": float(x0 < 0), "dn": 0.0, "se": 0.0}
        out.update({name: float(x0 <= c) for name, c in cuts})
        return out
    cum = np.cumsum(np.asarray(post, dtype=float))
    idx = np.minimum(np.searchsorted(cum, draws.pos * cum[-1], side="left"), len(cum) - 1)
    drift = (lam_g[idx] * s)[:, None]
    sd = (np.exp(eta_g[idx]) * s)[:, None] * tail[None, :] * draws.rw(nu)[:, :m]
    step = sd * draws.z[:, :m]
    two_v = 2.0 / (kappa * sd * sd)
    u = draws.u[:, :m]
    pay, reach, lose = [], [], []
    low: Dict[str, List[float]] = {name: [] for name, _ in cuts}
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for sign in (1.0, -1.0):
            x = x0 + np.cumsum(drift + sign * step, axis=1)
            prev = np.empty_like(x)
            prev[:, 0] = x0
            prev[:, 1:] = x[:, :-1]
            hit = ((x >= LOG_LIMIT) | (u < np.exp(-two_v * (LOG_LIMIT - prev) * (LOG_LIMIT - x)))).any(axis=1)
            last = x[:, -1]
            pay.append(np.where(hit, LIMIT, np.expm1(np.minimum(last, 50.0)) * 100.0))
            reach.append(hit)
            lose.append(~hit & (last < 0))
            for name, c in cuts:
                low[name].append(float((~hit & (last <= c)).mean()))
    pair = (pay[0] + pay[1]) / 2.0
    out = {"p": float((reach[0].mean() + reach[1].mean()) / 2.0), "e": float(pair.mean()),
           "loss": float((lose[0].mean() + lose[1].mean()) / 2.0),
           "dn": float((np.maximum(g - pay[0], 0.0).mean() + np.maximum(g - pay[1], 0.0).mean()) / 2.0),
           "se": float(pair.std(ddof=1) / np.sqrt(len(pair))) if len(pair) > 1 else float("nan")}
    out.update({name: float((v[0] + v[1]) / 2.0) for name, v in low.items()})
    return out


def _fit_period(job) -> Dict:
    """
    1つの期間。実験138 の _fit_period と同じ順で、過去の取引だけで形・事前分布・自由度を決め、場面ごとに事後分布（事前分布 ×
    日足の尤度 ×「まだ指値に届いていない」確率）から先の値動きを予測する。違うのは (1) 予測に simulate_risk を使う（大負けの
    確率が足される）、(2) 型ごとに乱数の対の数を変えられる、(3) 型は t 分布の「更新あり」「更新なし」だけ、の3つ。
    同じ場面・同じ対の数なら、実験138 と同じ数になる（部品の確かめ・テストで確かめる）。
    """
    (name, u_past, s_past, in_set, u_rows, s_rows, x_rows, need, kappa, nus, lam, eta, pairs, seed, arms, min_set) = job
    for a in arms:
        if a[0] != "t" or a[1] not in ("upd", "noup"):
            raise ValueError(f"この実験の型は t 分布の upd・noup だけ: {a}")
    lam_g, eta_g = E.grid_axes(lam, eta)
    logs = np.log(s_past)
    x0 = float(logs.mean())
    x_past, x_now = logs - x0, np.log(s_rows) - x0
    fs = E7.forward_shape(u_past)
    shape = fs["smooth"]
    marg, theta = {}, {}
    init = np.array(E7.THETA0)
    for nu in nus:
        ll_past = E7.loglik_shaped(u_past, nu, shape, lam, eta, counts=(HOLD,))[HOLD]
        th, m, _ = E8.fit_prior(ll_past, x_past, lam, eta, init=init)
        marg[float(nu)], theta[float(nu)] = m, th
        init = th
        del ll_past
    nu = max(marg, key=lambda v: marg[v])
    th_all = theta[nu]
    in_set = np.asarray(in_set, dtype=bool)
    use_set = bool(int(in_set.sum()) >= min_set)
    priors = sorted({a[2] for a in arms})
    ll_set = None
    if use_set and any(pr != "all" for pr in priors):
        ll_set = E7.loglik_shaped(u_past[in_set], nu, shape, lam, eta, counts=(HOLD,))[HOLD]
    thetas: Dict[str, np.ndarray] = {}
    for pr in priors:
        own = ll_set is not None and pr != "all"
        if not own:
            th = th_all
        elif pr == "mix":
            th, _, _ = E8.fit_width_prior(ll_set, x_past[in_set], th_all[0], th_all[1], lam, eta, init=th_all)
        else:
            th, _, _ = E8.fit_prior(ll_set, x_past[in_set], lam, eta, init=th_all)
        thetas[pr] = th
    del ll_set
    keys = [E8.arm_key(a) for a in arms]
    any_need = np.zeros(np.asarray(need[keys[0]]).shape, dtype=bool)
    for k in keys:
        any_need |= np.asarray(need[k], dtype=bool)
    rows_i, rows_k = np.nonzero(any_need)
    out = {k: np.full((len(rows_i), len(QUANT)), np.nan) for k in keys}
    want = {k: np.asarray(need[k], dtype=bool)[rows_i, rows_k] for k in keys}
    draws = {k: E8.draws_for(int(pairs[k]), seed) for k in keys}
    lead = next((a for a in arms if a[1] == "upd"), None)
    post_wide = np.full(len(rows_i), np.nan)
    for a0 in range(0, len(s_rows), 256):
        b0 = min(len(s_rows), a0 + 256)
        sel = np.flatnonzero((rows_i >= a0) & (rows_i < b0))
        if not len(sel):
            continue
        days = sorted({int(k) + 1 for k in rows_k[sel]})
        ll = E7.loglik_shaped(u_rows[a0:b0], nu, shape, lam, eta, counts=tuple(days))
        w = {pr: E7.prior_rows(thetas[pr], x_now[a0:b0], False, lam, eta) for pr in priors}
        for j in sel:
            i, k = int(rows_i[j]), int(rows_k[j]) + 1
            row = ll[k][i - a0].astype(np.float64) + E8.no_hit_log(u_rows[i, :k] * s_rows[i], x_rows[i, :k], float(s_rows[i]),
                                                                   shape, nu, kappa, lam, eta)
            like = np.exp(row - row.max())
            for a in arms:
                key = E8.arm_key(a)
                if not want[key][j]:
                    continue
                post = w[a[2]][i - a0] if a[1] == "noup" else like * w[a[2]][i - a0]
                r = simulate_risk(post, lam_g, eta_g, float(s_rows[i]), float(x_rows[i, k - 1]), shape[k:], nu, kappa, draws[key])
                out[key][j] = [r[q] for q in QUANT]
                if a == lead:
                    p = post / post.sum()
                    post_wide[j] = float(p @ np.exp(eta_g))
        del ll, w
    return {"period": name, "pred": out, "rows_i": rows_i, "rows_k": rows_k, "post_wide": post_wide, "nu": nu,
            "marg": marg, "theta": {k: v.tolist() for k, v in theta.items()},
            "thetas": {f"t:{pr}": v.tolist() for pr, v in thetas.items()}, "shape": shape.tolist(), "coef": fs["coef"],
            "clipped": bool(fs["clipped"]), "n_past": int(len(s_past)), "n_past_set": int(in_set.sum()), "use_set": use_set}


def run_models(T: "E8.Trades", plan: List[Dict], need: Dict["E8.Arm", np.ndarray], pairs: Dict["E8.Arm", int],
               nus: Sequence[float] = E8.NUS, lam: np.ndarray = E8.LAM, eta: np.ndarray = E8.ETA, workers: int = 1,
               seed: int = SIM_SEED, min_set: int = E8.MIN_PAST_SET, note: Callable[[str], None] = E._quiet) -> Dict:
    """
    前向きの予測。need[型] = その型で数える場面（(行, HOLD − 1) の真偽）、pairs[型] = 乱数の対の数。返すのは
    pred[型の名前][数] = (行, HOLD − 1) の表（数えていない場面は NaN）、post_wide（最初の「更新あり」の型の、事後分布の幅 e^η の
    平均）、fit[期間] = その期間に決めた数。作りは実験138 の run_models と同じ（期間ごとに、過去の取引だけで決める）。
    """
    n = len(T)
    arms = tuple(need)
    ok = np.isfinite(T.s)
    U = np.where(ok[:, None], T.u, 0.0)
    X = T.x
    union = np.zeros((n, HOLD - 1), dtype=bool)
    for m in need.values():
        union |= np.asarray(m, dtype=bool)
    jobs, metas = [], []
    for sp in plan:
        past = sp["past"][ok[sp["past"]]]
        in_set = np.isin(past, sp.get("past_set", sp["past"]))
        rows = sp["eval"][ok[sp["eval"]] & union[sp["eval"]].any(axis=1)]
        kap = E8.excursion_ratio(T.C[past], T.H[past])
        jobs.append((sp["period"], U[past], T.s[past], in_set, U[rows], T.s[rows], X[rows],
                     {E8.arm_key(a): np.asarray(need[a], dtype=bool)[rows] for a in arms}, kap["kappa"],
                     tuple(float(v) for v in nus), lam, eta, {E8.arm_key(a): int(pairs[a]) for a in arms}, seed, arms, min_set))
        metas.append((rows, kap))
    outs = []

    def tell(o: Dict) -> None:
        note(f"{o['period']}: 過去の取引 {o['n_past']:,}件（同じ対象 {o['n_past_set']:,}件）で形と事前分布を決め、"
             f"場面 {len(o['rows_i']):,}個を予測した")

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            for o in ex.map(_fit_period, jobs):
                outs.append(o)
                tell(o)
    else:
        for job in jobs:
            outs.append(_fit_period(job))
            tell(outs[-1])
    blank = lambda: np.full((n, HOLD - 1), np.nan)      # noqa: E731
    pred = {E8.arm_key(a): {q: blank() for q in QUANT} for a in arms}
    post_wide = blank()
    fit = {}
    for o, (rows, kap) in zip(outs, metas):
        i, k = rows[o["rows_i"]], o["rows_k"]
        for a in arms:
            for qi, q in enumerate(QUANT):
                pred[E8.arm_key(a)][q][i, k] = o["pred"][E8.arm_key(a)][:, qi]
        post_wide[i, k] = o["post_wide"]
        fit[o["period"]] = {"n_past": o["n_past"], "n_past_set": o["n_past_set"], "use_set": o["use_set"], "nu": o["nu"],
                            "theta_all": o["theta"][o["nu"]], "thetas": o["thetas"],
                            "marg": {E.nu_name(v): m for v, m in o["marg"].items()},
                            "coef": o["coef"], "clipped": o["clipped"], "shape": o["shape"], "kappa": kap["kappa"],
                            "kappa_raw": kap["raw"], "scenes": int(len(o["rows_i"])), "trades": int(len(rows))}
    return {"pred": pred, "post_wide": post_wide, "fit": fit}


# --------------------------------------------------------------------------- 点

def dist_score(T) -> np.ndarray:
    """
    式の点（(行, HOLD − 1)）: −（k日目の終値から大負けの線までの対数の距離）÷（ŝ × √残りの日数）。距離が近い・値動きが荒い・
    残りの日数が多いほど高い。ŝ の測れない取引は NaN。
    """
    k = np.arange(1, HOLD)
    left = np.sqrt((HOLD - k).astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        return -(T.x - LOG_CUTS[0][1]) / (np.asarray(T.s, dtype=float)[:, None] * left[None, :])


def risk_table(T, plan: List[Dict], scene: np.ndarray, key: str = "past_set", loss: float = LOSS,
               min_n: int = CELL_MIN_N) -> np.ndarray:
    """
    頻度の表の点（場面ごと。(行, HOLD − 1)）: その期間の過去の取引（key = "past_set" なら過去の同じ対象の取引。無ければ past）の、
    同じマス（含み益の帯 × 日の帯）の場面が、大負け（最終損益が loss 以下）で終わった割合。マスの場面が min_n に満たなければ
    同じ含み益の帯の割合、それも満たなければ過去の場面の全部の割合。過去に場面が無い期間は NaN。その期間の取引の結果は使わない。
    """
    scene = np.asarray(scene, dtype=bool)
    out = np.full(scene.shape, np.nan)
    y_all = event_of(T, loss).astype(float)
    gb_all = gain_band(T.gain)
    db_cols = E8.band_of(np.arange(1, HOLD))
    for sp in plan:
        ps = np.asarray(sp.get(key, sp["past"]))
        i, j = np.nonzero(scene[ps])
        if not len(i):
            continue
        y, gb, db = y_all[ps][i], gb_all[ps][i, j], db_cols[j]
        tbl = np.full((N_BANDS, len(DAY_BANDS)), float(y.mean()))
        for a in range(N_BANDS):
            ma = gb == a
            if int(ma.sum()) >= min_n:
                tbl[a, :] = float(y[ma].mean())
            for b in range(len(DAY_BANDS)):
                m = ma & (db == b)
                if int(m.sum()) >= min_n:
                    tbl[a, b] = float(y[m].mean())
        ev = sp["eval"]
        ge = gb_all[ev]
        val = tbl[np.clip(ge, 0, None), np.broadcast_to(db_cols[None, :], ge.shape)]
        out[ev] = np.where(scene[ev] & (ge >= 0), val, np.nan)
    return out


def score_tables(T, model: np.ndarray, noup: np.ndarray, table: np.ndarray) -> Dict[str, np.ndarray]:
    """点の表（名前 → (行, HOLD − 1)。高いほど危ない）。model・noup = 型の大負けの確率、table = 頻度の表、days = 残りの日数。"""
    shape = np.asarray(T.gain).shape
    left = (HOLD - np.arange(1, HOLD)).astype(float)
    return {"model": np.asarray(model, dtype=float), "gain": -np.asarray(T.gain, dtype=float),
            "rough": np.broadcast_to(np.asarray(T.s, dtype=float)[:, None], shape).copy(),
            "noup": np.asarray(noup, dtype=float), "dist": dist_score(T), "table": np.asarray(table, dtype=float),
            "days": np.broadcast_to(left[None, :], shape).copy()}


# --------------------------------------------------------------------------- 順位の当たり具合（AUC）

def auc_infl(score: np.ndarray, y: np.ndarray, strata: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
    """
    順位の当たり具合（大負けの場面と、そうでない場面を1つずつ取り出したとき、大負けの場面のほうが点が高い割合。同じ点は半分）と、
    場面ごとの寄与（月でまとめた標準誤差に使う。寄与を月ごとに足して2乗和の平方根を取る）。strata を渡せば、同じ strata の中の
    組だけで比べる（組の数で重み付けした平均）。どちらかの場面が無ければ NaN。
    寄与は、大負けの場面 i に N_b ×（i が勝った相手の割合 − 当たり具合）÷ W、そうでない場面 j に P_b ×（j に勝った相手の割合 −
    当たり具合）÷ W（P_b・N_b = その strata の大負けの場面・そうでない場面の数、W = Σ P_b N_b。DeLong の式と同じ分け方）。
    """
    s = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=bool)
    n = len(s)
    if np.isnan(s).any():
        raise ValueError("点の無い場面がある")
    st = np.zeros(n, dtype=np.int64) if strata is None else np.unique(np.asarray(strata), return_inverse=True)[1]
    win = np.zeros(n)
    weight = np.zeros(n)
    total = 0.0
    for b in np.unique(st):
        m = st == b
        pos, neg = np.flatnonzero(m & y), np.flatnonzero(m & ~y)
        P, N = len(pos), len(neg)
        if P == 0 or N == 0:
            continue
        sn, sp = np.sort(s[neg]), np.sort(s[pos])
        less, leq = np.searchsorted(sn, s[pos], side="left"), np.searchsorted(sn, s[pos], side="right")
        win[pos] = (less + 0.5 * (leq - less)) / N
        lessp, leqp = np.searchsorted(sp, s[neg], side="left"), np.searchsorted(sp, s[neg], side="right")
        win[neg] = (P - leqp + 0.5 * (leqp - lessp)) / P
        weight[pos], weight[neg] = N, P
        total += float(P) * N
    if total <= 0:
        return float("nan"), np.zeros(n)
    a = float((weight * win)[y].sum() / total)
    return a, weight * (win - a) / total


def cluster_se(infl: np.ndarray, month: np.ndarray) -> float:
    """場面ごとの寄与を月ごとに足した数の、2乗和の平方根（月が1つなら NaN）。"""
    _, inv = np.unique(np.asarray(month), return_inverse=True)
    s = np.bincount(inv, weights=np.asarray(infl, dtype=float))
    return float(np.sqrt((s ** 2).sum())) if len(s) > 1 else float("nan")


def month_index(month: np.ndarray) -> Tuple[np.ndarray, int]:
    """月の番号（0 〜 M − 1）と月の数。"""
    uniq, inv = np.unique(np.asarray(month), return_inverse=True)
    return inv.astype(np.int64), int(len(uniq))


def auc_matrix(score: np.ndarray, y: np.ndarray, mi: np.ndarray, M: int) -> np.ndarray:
    """U[m, m'] = 月 m の大負けの場面と、月 m' のそうでない場面の組で、大負けの場面が勝った数（同じ点は半分）。"""
    s = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=bool)
    U = np.zeros((M, M))
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    if not len(pos) or not len(neg):
        return U
    sp, mp = s[pos], mi[pos]
    order = np.argsort(mi[neg], kind="stable")
    neg_sorted, bounds = neg[order], np.searchsorted(mi[neg][order], np.arange(M + 1))
    for m2 in range(M):
        sn = np.sort(s[neg_sorted[bounds[m2]:bounds[m2 + 1]]])
        if not len(sn):
            continue
        less, leq = np.searchsorted(sn, sp, side="left"), np.searchsorted(sn, sp, side="right")
        U[:, m2] = np.bincount(mp, weights=less + 0.5 * (leq - less), minlength=M)
    return U


def boot_weights(M: int, reps: int, seed: int) -> np.ndarray:
    """月のブロックのブートストラップの重み（(reps, M)。月を M 個、戻しながら引いた回数）。"""
    if reps <= 0 or M <= 0:
        return np.zeros((0, M))
    rng = np.random.default_rng([seed, M])
    return rng.multinomial(M, np.full(M, 1.0 / M), size=reps).astype(float)


def auc_boot(U: np.ndarray, pos_m: np.ndarray, neg_m: np.ndarray, W: np.ndarray) -> np.ndarray:
    """引き直しごとの順位の当たり具合（どちらかの場面が無い引き直しは NaN）。"""
    num = np.einsum("rm,mn,rn->r", W, U, W)
    den = (W @ pos_m) * (W @ neg_m)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


# --------------------------------------------------------------------------- 警告と「捕まえた割合」

def flags_top(score: np.ndarray, share: float) -> np.ndarray:
    """
    点の高い順に、場面の share の割合に警告を出したときの、場面ごとの警告（0〜1）。同じ点の場面が線をまたぐときは、
    その組の場面に同じ割合で按分する（でたらめに選んだときの期待値）。警告の合計は share × 場面の数。
    """
    s = np.asarray(score, dtype=float)
    n = len(s)
    if n == 0:
        return np.zeros(0)
    if np.isnan(s).any():
        raise ValueError("点の無い場面がある")
    order = np.argsort(-s, kind="stable")
    ss = s[order]
    gid = np.cumsum(np.r_[True, ss[1:] != ss[:-1]]) - 1
    size = np.bincount(gid).astype(float)
    start = np.cumsum(size) - size
    fg = np.clip((share * n - start) / size, 0.0, 1.0)
    f = np.empty(n)
    f[order] = fg[gid]
    return f


def capture_boot(score: np.ndarray, y: np.ndarray, mi: np.ndarray, M: int, shares: Sequence[float], W: np.ndarray,
                 chunk: int = 100) -> np.ndarray:
    """
    重み W（(回, M)。月ごとの重み）ごとの「捕まえた割合」（(回, shares の数)）: 重みを付けた場面の share の割合に、点の高い順に
    警告を出したとき（線は回ごとに引き直す。同じ点の組は按分）、大負けの場面のうち警告の出ていた割合。W の行が全部 1 なら、
    flags_top で数えた割合と同じ。大負けの場面の無い回は NaN。
    """
    s = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=bool)
    out = np.full((len(W), len(shares)), np.nan)
    if not len(s) or not len(W):
        return out
    _, inv = np.unique(-s, return_inverse=True)          # 点の高い順の組の番号
    G = int(inv.max()) + 1
    C = np.zeros((M, G))
    np.add.at(C, (mi, inv), 1.0)
    Ev = np.zeros((M, G))
    np.add.at(Ev, (mi[y], inv[y]), 1.0)
    chunk = max(1, min(chunk, 4_000_000 // G))
    for a in range(0, len(W), chunk):
        w = W[a:a + chunk]
        wg, eg = w @ C, w @ Ev
        cw, ce = np.cumsum(wg, axis=1), np.cumsum(eg, axis=1)
        tot, ev = cw[:, -1], ce[:, -1]
        r = np.arange(len(w))
        for si, share in enumerate(shares):
            target = share * tot
            g = np.minimum((cw < target[:, None] - 1e-12).sum(axis=1), G - 1)
            bw = np.where(g > 0, cw[r, np.maximum(g - 1, 0)], 0.0)
            be = np.where(g > 0, ce[r, np.maximum(g - 1, 0)], 0.0)
            wgg = wg[r, g]
            with np.errstate(invalid="ignore", divide="ignore"):
                frac = np.where(wgg > 0, np.clip((target - bw) / np.where(wgg > 0, wgg, 1.0), 0.0, 1.0), 0.0)
                out[a:a + len(w), si] = np.where(ev > 0, (be + frac * eg[r, g]) / np.where(ev > 0, ev, 1.0), np.nan)
    return out


# --------------------------------------------------------------------------- 1つの対象・1つの場面の種類の集計

def _z(diff: float, se: float) -> float:
    return diff / se if np.isfinite(se) and se > 0 and np.isfinite(diff) else float("nan")


def risk_block(scores: Dict[str, np.ndarray], y: np.ndarray, month: np.ndarray, trade: np.ndarray, reach: np.ndarray,
               wait: np.ndarray, gb: np.ndarray, db: np.ndarray, shares: Sequence[float] = SHARES, reps: int = N_BOOT,
               seed: int = BOOT_SEED, main: str = "model", period: Optional[np.ndarray] = None) -> Dict:
    """
    1つの対象・1つの場面の種類（プラスの場面、など）の集計。どの配列も場面（または取引）ごと。
      scores  点（名前 → 配列。高いほど危ない。main が型）、y = 大負けで終わったか、month = 選定日の月、trade = 取引の番号、
      reach = 待てば指値に届いたか、wait = 今の売り方の最終損益、gb・db = 含み益の帯・日の帯
    返すのは
      auc[点]       順位の当たり具合と標準誤差（月でまとめた式・引き直し）
      diff[相手]    順位の当たり具合の差（型 − 相手）と標準誤差（式・引き直し・大きいほう）、差 ÷ 標準誤差
      cap[割合][点] 警告を場面の「割合」に出したときの、捕まえた割合・警告の出た場面のうち大負けで終わった割合・待てば届いた
                    割合・損で終わった割合
      cap_diff[割合][相手]  捕まえた割合の差（型 − 相手）と、引き直しの標準誤差（線は引き直しごとに引き直す）
      curve[点]     警告の数を場面の 5% きざみで動かしたときの、捕まえた割合・警告の出た場面のうち大負けで終わった割合・待てば
                    届いた割合の並び（shares = 警告の数。図に使う）
      within[そろえ方][点]  含み益の帯（gain）・含み益の帯 × 日の帯（cell）をそろえた順位の当たり具合と、50% との差 ÷ 標準誤差
      within_diff[そろえ方][相手]  そろえた順位の当たり具合の差（型 − 相手）
      months・event_months・top3    月の数・大負けの場面のある月の数・大負けの場面の多い 3つの月が占める割合（%）
      periods・period_ups（period を渡したとき）  半年の期間ごとの順位の当たり具合と、型が相手を上回った期間の数 [上回った, 比べられた]
    """
    y = np.asarray(y, dtype=bool)
    n = len(y)
    names = list(scores)
    out: Dict = {"n": int(n), "trades": int(len(np.unique(trade))), "events": int(y.sum()),
                 "event_trades": int(len(np.unique(np.asarray(trade)[y]))),
                 "rate": float(y.mean() * 100.0) if n else float("nan"), "auc": {}, "diff": {}, "cap": {}, "cap_diff": {},
                 "within": {"gain": {}, "cell": {}}, "within_diff": {"gain": {}, "cell": {}}}
    if n == 0 or not y.any() or y.all():
        return out
    mi, M = month_index(month)
    W = boot_weights(M, reps, seed)
    pos_m, neg_m = np.bincount(mi[y], minlength=M).astype(float), np.bincount(mi[~y], minlength=M).astype(float)
    out["months"], out["event_months"] = int(M), int((pos_m > 0).sum())
    out["top3"] = float(np.sort(pos_m)[::-1][:3].sum() / pos_m.sum() * 100.0)
    infl, boots = {}, {}
    for name in names:
        a, inf = auc_infl(scores[name], y)
        infl[name] = inf
        boots[name] = auc_boot(auc_matrix(scores[name], y, mi, M), pos_m, neg_m, W) if len(W) else np.zeros(0)
        out["auc"][name] = {"auc": a, "se": cluster_se(inf, month),
                            "se_boot": float(np.nanstd(boots[name], ddof=1)) if len(W) > 1 else float("nan")}
    for name in names:
        if name == main:
            continue
        d = out["auc"][main]["auc"] - out["auc"][name]["auc"]
        se_lin = cluster_se(infl[main] - infl[name], month)
        se_boot = float(np.nanstd(boots[main] - boots[name], ddof=1)) if len(W) > 1 else float("nan")
        se = float(np.nanmax([se_lin, se_boot])) if np.isfinite(se_lin) or np.isfinite(se_boot) else float("nan")
        out["diff"][name] = {"diff": d, "se_lin": se_lin, "se_boot": se_boot, "se": se, "z": _z(d, se)}
    ones = np.ones((1, M))
    caps = {name: capture_boot(scores[name], y, mi, M, shares, ones)[0] for name in names}
    cap_b = {name: capture_boot(scores[name], y, mi, M, shares, W) for name in names} if len(W) else {}
    lose = np.asarray(wait, dtype=float) < 0
    reach = np.asarray(reach, dtype=bool)
    for si, share in enumerate(shares):
        key = f"{share:g}"
        out["cap"][key], out["cap_diff"][key] = {}, {}
        for name in names:
            f = flags_top(scores[name], share)
            tot = float(f.sum())
            out["cap"][key][name] = {
                "capture": float(caps[name][si] * 100.0), "flagged": tot,
                "se": float(np.nanstd(cap_b[name][:, si], ddof=1) * 100.0) if len(W) > 1 else float("nan"),
                "hit_rate": float((f * y).sum() / tot * 100.0) if tot > 0 else float("nan"),
                "reach": float((f * reach).sum() / tot * 100.0) if tot > 0 else float("nan"),
                "lose": float((f * lose).sum() / tot * 100.0) if tot > 0 else float("nan"),
                "trades": int(len(np.unique(np.asarray(trade)[f > 0])))}
        for name in names:
            if name == main:
                continue
            d = out["cap"][key][main]["capture"] - out["cap"][key][name]["capture"]
            se = float(np.nanstd(cap_b[main][:, si] - cap_b[name][:, si], ddof=1) * 100.0) if len(W) > 1 else float("nan")
            out["cap_diff"][key][name] = {"diff": d, "se": se, "z": _z(d, se)}
    out["curve"] = {"shares": list(CURVE_SHARES)}
    for name in names:
        fs = [flags_top(scores[name], share) for share in CURVE_SHARES]
        out["curve"][name] = {"capture": [float((f * y).sum() / y.sum() * 100.0) for f in fs],
                              "hit_rate": [float((f * y).sum() / f.sum() * 100.0) for f in fs],
                              "reach": [float((f * reach).sum() / f.sum() * 100.0) for f in fs]}
    cell = np.asarray(gb) * 100 + np.asarray(db)
    for kind, st in (("gain", np.asarray(gb)), ("cell", cell)):
        inf_w = {}
        for name in names:
            a, inf = auc_infl(scores[name], y, st)
            inf_w[name] = inf
            se = cluster_se(inf, month)
            out["within"][kind][name] = {"auc": a, "se": se, "z": _z(a - 0.5, se)}
        for name in names:
            if name == main:
                continue
            d = out["within"][kind][main]["auc"] - out["within"][kind][name]["auc"]
            se = cluster_se(inf_w[main] - inf_w[name], month)
            out["within_diff"][kind][name] = {"diff": d, "se": se, "z": _z(d, se)}
    if period is not None:
        period = np.asarray(period)
        out["periods"] = []
        for per in sorted(set(period.tolist())):
            m = period == per
            both = bool(y[m].any() and not y[m].all())
            out["periods"].append({"period": per, "n": int(m.sum()), "events": int(y[m].sum()),
                                   "event_trades": int(len(np.unique(np.asarray(trade)[m & y]))),
                                   "auc": {name: auc_infl(scores[name][m], y[m])[0] for name in names} if both else {}})
        rows = [r["auc"] for r in out["periods"] if r["auc"]]
        out["period_ups"] = {name: [int(sum(r[main] > r[name] for r in rows)), int(len(rows))] for name in names if name != main}
    return out


def scene_block(T, rows: np.ndarray, scene: np.ndarray, scores: Dict[str, np.ndarray], loss: float = LOSS,
                shares: Sequence[float] = SHARES, reps: int = N_BOOT, seed: int = BOOT_SEED) -> Dict:
    """rows の取引の scene の場面で、risk_block を回す（場面の単位）。"""
    i, j = np.nonzero(np.asarray(scene, dtype=bool) & np.asarray(rows, dtype=bool)[:, None])
    y = event_of(T, loss)[i]
    sc = {name: np.asarray(v, dtype=float)[i, j] for name, v in scores.items()}
    return risk_block(sc, y, T.month[i], i, T.hit_day[i] <= HOLD, T.R[i, 0], gain_band(T.gain[i, j]), E8.band_of(j + 1),
                      shares, reps, seed, period=T.period[i])


def trade_block(T, rows: np.ndarray, scene: np.ndarray, scores: Dict[str, np.ndarray], loss: float = LOSS,
                shares: Sequence[float] = SHARES, reps: int = N_BOOT, seed: int = BOOT_SEED) -> Dict:
    """取引の単位の読み: rows の取引のうち scene の場面のある取引を、最初の場面の点で比べる（1取引 1回）。"""
    scene = np.asarray(scene, dtype=bool)
    idx = np.flatnonzero(np.asarray(rows, dtype=bool) & scene.any(axis=1))
    k1 = E8.first_day(scene[idx])
    sc = {name: np.asarray(v, dtype=float)[idx, k1 - 1] for name, v in scores.items()}
    return risk_block(sc, event_of(T, loss)[idx], T.month[idx], idx, T.hit_day[idx] <= HOLD, T.R[idx, 0],
                      gain_band(T.gain[idx, k1 - 1]), E8.band_of(k1), shares, reps, seed, period=T.period[idx])


# --------------------------------------------------------------------------- 確率の当たり具合・数え上げ（参考）

def calib_tables(T, rows: np.ndarray, scene: np.ndarray, prob: np.ndarray, base: np.ndarray, loss: float = LOSS,
                 levels: Sequence[float] = LEVELS) -> Dict:
    """
    確率の当たり具合（参考）。rows の取引の scene の場面で、型の言う確率 prob と、実際に大負けで終わった割合を比べる。
      cells   全体と、確率で3等分した組のマス（差 = 予測の平均 − 実際の割合。月でまとめた標準誤差。線 = max(4SE, 2ポイント)）
      gain・day  含み益の帯ごと・日の帯ごとのマス
      brier   Brier（型）と、頻度の表 base との差（月でまとめた標準誤差）
      levels  型の確率が高さ以上の場面の数・実際に大負けで終わった割合・待てば届いた割合と、その高さ以上の日が1日でもあった
              取引の数・そのうち大負けで終わった取引・待てば届いた取引の数
    """
    i, j = np.nonzero(np.asarray(scene, dtype=bool) & np.asarray(rows, dtype=bool)[:, None])
    y = event_of(T, loss)[i].astype(float)
    p = np.asarray(prob, dtype=float)[i, j]
    b = np.asarray(base, dtype=float)[i, j]
    month = T.month[i]
    reach = T.hit_day[i] <= HOLD
    gb, db = gain_band(T.gain[i, j]), E8.band_of(j + 1)
    nan = float("nan")
    out: Dict = {"n": int(len(i)), "cells": E8.fit_cells(p, y, p, month, TOL, z=Z_CELL) if len(i) else [],
                 "gain": [E8.gap_cell(band_name(a), p[gb == a], y[gb == a], month[gb == a], Z_CELL, TOL)
                          for a in range(N_BANDS) if (gb == a).any()],
                 "day": [E8.gap_cell(day_name(a), p[db == a], y[db == a], month[db == a], Z_CELL, TOL)
                         for a in range(len(DAY_BANDS)) if (db == a).any()]}
    every = out["cells"] + out["gain"] + out["day"]
    out["bad"] = int(sum(not c["ok"] for c in every))
    out["cells_n"] = int(len(every))
    okb = np.isfinite(b)
    d, se = E135.mean_clustered(((p - y) ** 2 - (b - y) ** 2)[okb], month[okb])
    out["brier"] = {"model": float(((p - y) ** 2).mean()) if len(i) else nan,
                    "table": float(((b - y) ** 2)[okb].mean()) if okb.any() else nan, "diff": d, "se": se, "z": _z(d, se),
                    "n": int(okb.sum())}
    out["levels"] = []
    y_trade, reach_trade = event_of(T, loss), np.asarray(T.hit_day) <= HOLD
    for lv in levels:
        m = p >= lv
        tr = np.unique(i[m])
        out["levels"].append({"level": lv, "n": int(m.sum()), "share": float(m.mean() * 100.0) if len(i) else nan,
                              "trades": int(len(tr)), "trade_events": int(y_trade[tr].sum()),
                              "trade_reach": int(reach_trade[tr].sum()), "pred": float(p[m].mean() * 100.0) if m.any() else nan,
                              "real": float(y[m].mean() * 100.0) if m.any() else nan,
                              "reach": float(reach[m].mean() * 100.0) if m.any() else nan})
    return out


def warn_counts(T, rows: np.ndarray, scene: np.ndarray, score: np.ndarray, share: float, loss: float = LOSS) -> Dict:
    """
    警告の出た取引の数え上げ（参考。平均は出さない）。rows の取引の scene の場面の share の割合に、点の高い順に警告を出したとき、
      trades = 場面のある取引、warned = 警告が1日でも出た取引、events = 大負けで終わった取引、caught = そのうち警告の出た取引、
      reach = 待てば指値に届いた取引、reach_warned = そのうち警告の出た取引、
      first_day・first_gain = 大負けで終わって警告の出た取引の、最初に警告の出た日の帯・その日の含み益の帯ごとの件数
    線をまたぐ同じ点の組は、按分した警告が 0 より大きければ「出た」に数える。
    """
    scene = np.asarray(scene, dtype=bool)
    m = scene & np.asarray(rows, dtype=bool)[:, None]
    i, j = np.nonzero(m)
    f = np.zeros(m.shape)
    f[i, j] = flags_top(np.asarray(score, dtype=float)[i, j], share)
    idx = np.flatnonzero(m.any(axis=1))
    warned = (f[idx] > 0).any(axis=1)
    y = event_of(T, loss)[idx]
    reach = T.hit_day[idx] <= HOLD
    k1 = E8.first_day(f[idx] > 0)
    hit = y & warned
    g1 = T.gain[idx][np.flatnonzero(hit), k1[hit] - 1]
    return {"trades": int(len(idx)), "warned": int(warned.sum()), "events": int(y.sum()), "caught": int(hit.sum()),
            "reach": int(reach.sum()), "reach_warned": int((reach & warned).sum()),
            "other_warned": int((~y & ~reach & warned).sum()),
            "first_day": np.bincount(E8.band_of(k1[hit]), minlength=len(DAY_BANDS)).tolist() if hit.any() else [0] * len(DAY_BANDS),
            "first_gain": np.bincount(gain_band(g1), minlength=N_BANDS).tolist() if hit.any() else [0] * N_BANDS}


def event_counts(T, rows: np.ndarray, plus: np.ndarray, loss: float = LOSS) -> Dict:
    """大負けで終わった取引の数え上げ: 対象の取引・大負け・そのうちプラスの場面のある取引 / 無い取引。"""
    rows = np.asarray(rows, dtype=bool)
    y = event_of(T, loss) & rows
    has = np.asarray(plus, dtype=bool).any(axis=1)
    return {"rows": int(rows.sum()), "with_plus": int((rows & has).sum()), "events": int(y.sum()),
            "events_with_plus": int((y & has).sum()), "events_without_plus": int((y & ~has).sum()),
            "reach": int((rows & (T.hit_day <= HOLD)).sum())}


# --------------------------------------------------------------------------- 判定

def judge(block: Dict, rivals: Sequence[str] = RIVALS, z: float = Z, min_events: int = MIN_EVENTS) -> Dict:
    """
    判定（惜しい帯以上・プラスの場面の集計 block に当てる）。
      a = 大負けで終わった取引が min_events 件以上、b・c = 順位の当たり具合の差（型 − 目安）が、どの目安でも z × SE を超えて正。
    そろえば「簡単な目安より当たる」。どれかの目安で z × SE を超えて負なら「簡単な目安に負ける」。a を外せば「判定できない」。
    """
    enough = bool(block.get("event_trades", 0) >= min_events and block.get("diff"))
    zs = {r: block["diff"][r]["z"] if enough else float("nan") for r in rivals}
    wins = {r: bool(np.isfinite(v) and v > z) for r, v in zs.items()}
    loses = {r: bool(np.isfinite(v) and v < -z) for r, v in zs.items()}
    if not enough:
        text = f"判定できない（大負けで終わった取引が {min_events}件に満たない）"
    elif all(wins.values()):
        text = "簡単な目安より当たる"
    elif any(loses.values()):
        text = "簡単な目安に負ける"
    else:
        text = "簡単な目安より当たるとは言えない"
    return {"enough": enough, "z": zs, "wins": wins, "loses": loses, "ok": bool(enough and all(wins.values())), "text": text}


# --------------------------------------------------------------------------- 一通り

def predict(T, plan: List[Dict], sets: Dict[str, np.ndarray], judged: str = JUDGED, nus: Sequence[float] = E8.NUS,
            lam: np.ndarray = E8.LAM, eta: np.ndarray = E8.ETA, workers: int = 1, pairs: int = N_PAIRS,
            pairs_all: int = PAIRS_ALL, seed: int = SIM_SEED, min_set: int = E8.MIN_PAST_SET, all_sets: bool = True,
            plus_only: bool = False, note: Callable[[str], None] = E._quiet) -> Dict:
    """
    型の予測（その後の結果は使わない）。惜しい帯以上の取引は全部の場面（プラス・含み損）で主の型と「更新なし」、候補の全部の
    取引は（all_sets なら）プラスの場面で、事前分布を5つとも過去の取引の全部から決めた型と、その「更新なし」。
    plus_only なら、惜しい帯以上の取引もプラスの場面だけ（物差しの確かめで使う）。
    sets は run と同じ（前向きの期間・ŝ の測れた取引に絞る前でよい）。
    """
    ok = np.isfinite(T.s)
    in_plan = np.zeros(len(T), dtype=bool)
    for sp in plan:
        in_plan[sp["eval"]] = True
    J = np.asarray(sets[judged], dtype=bool) & in_plan & ok
    scene = plus_table(T) if plus_only else open_table(T)
    need = {MAIN: scene & J[:, None], NOUP: scene & J[:, None]}
    pr = {MAIN: pairs, NOUP: pairs}
    if all_sets and E135.SET_ALL in sets:
        A = np.asarray(sets[E135.SET_ALL], dtype=bool) & in_plan & ok
        need[MAIN_ALL] = need[NOUP_ALL] = plus_table(T) & A[:, None]
        pr[MAIN_ALL] = pr[NOUP_ALL] = pairs_all
    return run_models(T, plan, need, pr, nus, lam, eta, workers, seed, min_set, note)


def _kw_plain(v):
    """印に入れる決めごとを、JSON に書ける形にする（数の並びは float の並び。名前の並びはそのまま）。"""
    if isinstance(v, np.ndarray):
        return [float(x) for x in v.ravel()]
    if isinstance(v, (tuple, list)):
        return [x if isinstance(x, str) else float(x) for x in v]
    return v


def fingerprint(T, plan: List[Dict], sets: Dict[str, np.ndarray], **kw) -> str:
    """予測の入れ物の印（取引の表・期間・対象・決めごとが同じなら同じ字。その後の結果そのものは入れない）。"""
    h = hashlib.sha256()
    for a in (T.C, T.H, T.entry, T.s, T.hit_day):
        h.update(np.ascontiguousarray(np.nan_to_num(np.asarray(a, dtype=float), nan=-1.0)).tobytes())
    for sp in plan:
        h.update(str(sp["period"]).encode())
        for k in ("past", "eval", "past_set"):
            h.update(np.ascontiguousarray(np.asarray(sp.get(k, sp["past"]), dtype=np.int64)).tobytes())
    for name in sorted(sets):
        h.update(name.encode())
        h.update(np.ascontiguousarray(np.asarray(sets[name], dtype=bool)).tobytes())
    h.update(json.dumps({k: _kw_plain(v) for k, v in sorted(kw.items())}, sort_keys=True).encode())
    return h.hexdigest()


def save_pred(path: str, models: Dict, mark: str) -> None:
    arrays = {f"pred|{arm}|{q}": v for arm, by in models["pred"].items() for q, v in by.items()}
    arrays["post_wide"] = models["post_wide"]
    np.savez_compressed(path, mark=np.array(mark), fit=np.array(json.dumps(E134._plain(models["fit"]), ensure_ascii=False)),
                        **arrays)


def load_pred(path: str, mark: str) -> Optional[Dict]:
    """書いておいた予測を読む。印が違えば（取引・期間・決めごとが違えば）読まない。"""
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as z:
        if str(z["mark"]) != mark:
            return None
        pred: Dict[str, Dict[str, np.ndarray]] = {}
        for key in z.files:
            if key.startswith("pred|"):
                _, arm, q = key.split("|")
                pred.setdefault(arm, {})[q] = z[key]
        return {"pred": pred, "post_wide": z["post_wide"], "fit": json.loads(str(z["fit"]))}


def model_shape(T, plan: List[Dict], sets: Dict[str, np.ndarray], models: Dict, judged: str = JUDGED) -> Dict:
    """
    型の予測の姿（その後の結果は使わない）。対象ごと・場面の種類ごとの、場面の数・大負けの確率の平均と分位・高さごとの場面の
    割合、含み益の帯ごと・日の帯ごとの平均。惜しい帯以上のプラスの場面は、届く確率・待つ損益の平均も出す（実験140 と比べる）。
    """
    ok = np.isfinite(T.s)
    in_plan = np.zeros(len(T), dtype=bool)
    for sp in plan:
        in_plan[sp["eval"]] = True
    S = {name: np.asarray(m, dtype=bool) & in_plan & ok for name, m in sets.items()}
    J = S[judged]
    kinds = {"plus": plus_table(T), "minus": minus_table(T), "open": open_table(T)}
    out: Dict = {}
    for name, rows in S.items():
        inside = not (rows & ~J).any()
        arm, arm_n = (MAIN, NOUP) if inside else (MAIN_ALL, NOUP_ALL)
        if E8.arm_key(arm) not in models["pred"]:
            continue
        pr, pn = models["pred"][E8.arm_key(arm)], models["pred"][E8.arm_key(arm_n)]
        out[name] = {}
        for kind, sc in kinds.items():
            if not inside and kind != "plus":
                continue
            i, j = np.nonzero(sc & rows[:, None])
            p = pr["big"][i, j]
            if np.isnan(p).any():
                raise RuntimeError(f"{name}・{kind}: 予測の無い場面がある")
            gb, db = gain_band(T.gain[i, j]), E8.band_of(j + 1)
            some = len(i) > 0
            nan = float("nan")
            out[name][kind] = {
                "scenes": int(len(i)), "trades": int(len(np.unique(i))),
                "big_mean": float(p.mean() * 100.0) if some else nan,
                "big_q": [float(v * 100.0) for v in np.quantile(p, [0.5, 0.75, 0.9, 0.99])] if some else [],
                "noup_mean": float(pn["big"][i, j].mean() * 100.0) if some else nan,
                "levels": {f"{lv:g}": float((p >= lv).mean() * 100.0) if some else nan for lv in LEVELS},
                "p_mean": float(pr["p"][i, j].mean()) if some else nan, "e_mean": float(pr["e"][i, j].mean()) if some else nan,
                "loss_mean": float(pr["loss"][i, j].mean() * 100.0) if some else nan,
                "big5_mean": float(pr["big5"][i, j].mean() * 100.0) if some else nan,
                "big15_mean": float(pr["big15"][i, j].mean() * 100.0) if some else nan,
                "wide_mean": float(np.nanmean(models["post_wide"][i, j])) if some and inside else nan,
                "gain": [{"band": band_name(a), "n": int((gb == a).sum()), "big": float(p[gb == a].mean() * 100.0)}
                         for a in range(N_BANDS) if (gb == a).any()],
                "day": [{"band": day_name(a), "n": int((db == a).sum()), "big": float(p[db == a].mean() * 100.0)}
                        for a in range(len(DAY_BANDS)) if (db == a).any()]}
    return out


def same_as_e140(shape: Dict, data_dir: str, judged: str = JUDGED, tol: float = 1e-9) -> Optional[Dict]:
    """
    惜しい帯以上・プラスの場面の、場面の数・取引の数・型の予測の平均（届く確率・待つ損益・損で終わる確率）を、実験140 の集計
    （data_dir の e140.json）と比べる。読むのは予測の側の数だけ。集計が無ければ None。同じ型・同じ乱数なので、同じ数になるはず。
    """
    path = os.path.join(data_dir, "e140.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        a = json.load(fh)["model"][judged]["all"]
    s = shape[judged]["plus"]
    pairs = {"scenes": (s["scenes"], a["n"]), "trades": (s["trades"], a["trades"]), "p": (s["p_mean"], a["prob"]["pred"]),
             "e": (s["e_mean"], a["value"]["pred"]), "loss": (s["loss_mean"], a["loss_pred"])}
    return {"pairs": {k: [float(x), float(y)] for k, (x, y) in pairs.items()},
            "same": bool(all(abs(x - y) <= tol * max(1.0, abs(y)) for x, y in pairs.values()))}


def run(T, plan: List[Dict], sets: Dict[str, np.ndarray], models: Dict, judged: str = JUDGED, reps: int = N_BOOT,
        reps_ref: int = N_BOOT_REF, boot_seed: int = BOOT_SEED, note: Callable[[str], None] = E._quiet) -> Dict:
    """
    一通り（その後の結果を使う）。sets = 対象の名前 → 取引の真偽、models = predict の返す予測。
    judged の一部になっている対象（通った行）は同じ予測で読む。候補の全部は、予測があるときだけ（プラスの場面だけ）。
    """
    ok = np.isfinite(T.s)
    in_plan = np.zeros(len(T), dtype=bool)
    for sp in plan:
        in_plan[sp["eval"]] = True
    S = {name: np.asarray(m, dtype=bool) & in_plan & ok for name, m in sets.items()}
    J = S[judged]
    plus, minus, every = plus_table(T), minus_table(T), open_table(T)
    kinds = {"plus": plus, "minus": minus, "open": every}
    pred = models["pred"]
    tbl_set = risk_table(T, plan, every, "past_set")
    sc_set = score_tables(T, pred[E8.arm_key(MAIN)]["big"], pred[E8.arm_key(NOUP)]["big"], tbl_set)
    has_all = E8.arm_key(MAIN_ALL) in pred
    if has_all:
        tbl_all = risk_table(T, plan, every, "past")
        sc_all = score_tables(T, pred[E8.arm_key(MAIN_ALL)]["big"], pred[E8.arm_key(NOUP_ALL)]["big"], tbl_all)
    res: Dict = {
        "decided": {"judged": judged, "loss": LOSS, "events": {k: v for k, v in EVENTS}, "scores": dict(SCORES),
                    "rivals": list(RIVALS), "reads": list(READS), "shares": list(SHARES), "z": Z, "z_cell": Z_CELL, "tol": TOL,
                    "min_events": MIN_EVENTS, "boot": reps, "boot_ref": reps_ref, "boot_seed": boot_seed, "limit": LIMIT,
                    "hold": HOLD, "main": E8.arm_key(MAIN), "main_all": E8.arm_key(MAIN_ALL), "levels": list(LEVELS),
                    "plus_bands": [list(b) for b in PLUS_BANDS], "minus_edges": list(MINUS_EDGES),
                    "day_bands": [list(b) for b in DAY_BANDS], "cell_min_n": CELL_MIN_N},
        "periods": [sp["period"] for sp in plan], "fit": models["fit"],
        "counts": {"trades": int(len(T)), "no_scale": int((~ok).sum()),
                   "sets": {name: {"rows": int(m.sum()), **{k: {"trades": int((m & sc.any(axis=1)).sum()), "scenes": int(sc[m].sum())}
                                                           for k, sc in kinds.items()}} for name, m in S.items()}},
        "events": {name: event_counts(T, m, plus) for name, m in S.items()},
        "scene": {}, "trade": {}, "calib": {}, "warn": {}, "others": {},
    }
    for name, rows in S.items():
        inside = not (rows & ~J).any()
        if not inside and not (has_all and name == E135.SET_ALL):
            continue
        sc = sc_set if inside else sc_all
        r = reps if inside else reps_ref
        res["scene"][name] = {"plus": scene_block(T, rows, plus, sc, LOSS, SHARES, r, boot_seed)}
        if inside:
            res["scene"][name]["minus"] = scene_block(T, rows, minus, sc, LOSS, SHARES, r, boot_seed)
            res["scene"][name]["open"] = scene_block(T, rows, every, sc, LOSS, SHARES, r, boot_seed)
        res["trade"][name] = trade_block(T, rows, plus, sc, LOSS, SHARES, r, boot_seed)
        res["calib"][name] = {"plus": calib_tables(T, rows, plus, sc["model"], sc["table"])}
        if inside:
            res["calib"][name]["minus"] = calib_tables(T, rows, minus, sc["model"], sc["table"])
        res["warn"][name] = {f"{share:g}": {s: warn_counts(T, rows, plus, sc[s], share) for s in WARN_SCORES}
                             for share in SHARES}
        note(f"{name}: 集計した")
    # 大負けの線を変えたとき（参考。惜しい帯以上・プラスの場面。型の確率・更新なし・頻度の表は、その線のものに替える）
    for key, loss in EVENTS[1:]:
        tb = risk_table(T, plan, every, "past_set", loss)
        sc = score_tables(T, pred[E8.arm_key(MAIN)][key], pred[E8.arm_key(NOUP)][key], tb)
        k = np.arange(1, HOLD)
        with np.errstate(invalid="ignore", divide="ignore"):
            sc["dist"] = -(T.x - float(np.log1p(loss / 100.0))) / (np.asarray(T.s, dtype=float)[:, None] * np.sqrt(HOLD - k)[None, :])
        res["others"][key] = {"loss": loss, "scene": scene_block(T, J, plus, sc, loss, SHARES, reps, boot_seed),
                              "calib": calib_tables(T, J, plus, sc["model"], sc["table"], loss)}
    blk = res["scene"][judged]["plus"]
    v = judge(blk)
    d = blk.get("diff", {})
    v["reads"] = {r: bool(r in d and np.isfinite(d[r]["z"]) and d[r]["z"] > Z) for r in READS}
    cd = blk.get("cap_diff", {})
    v["top"] = {r: bool(all(k in cd and r in cd[k] and cd[k][r]["diff"] > 0 for k in ("0.1", "0.25"))) for r in RIVALS}
    wi = blk.get("within", {})
    v["within"] = {kind: bool(np.isfinite(wi[kind]["model"]["z"]) and wi[kind]["model"]["z"] > Z) if wi.get(kind) else False
                   for kind in ("gain", "cell")}
    v["calib_bad"] = int(res["calib"][judged]["plus"]["bad"])
    res["verdict"] = v
    return res


# --------------------------------------------------------------------------- 表示

def _auc(x: float) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100.0:.1f}%"


def _pt(x: float, d: int = 1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100.0:+.{d}f}pt"


def _diff_text(d: Dict) -> str:
    return f"{_pt(d['diff'])}（標準誤差 {_pt(d['se']).lstrip('+')}・{_num(d['z'])}倍）"


def report_shape(shape: Dict, judged: str = JUDGED) -> None:
    """型の予測の姿（その後の結果は出さない）。"""
    kinds = {"plus": "プラスの場面", "minus": "含み損の場面", "open": "全部の場面"}
    log("\n■ 型の予測の姿（その後の結果は使っていない）")
    for name, by in shape.items():
        for kind, s in by.items():
            if not s["scenes"]:
                continue
            log(f"  {name}・{kinds[kind]}: 場面 {s['scenes']:,}個（取引 {s['trades']:,}件）・型の大負けの確率 平均 {s['big_mean']:.2f}%"
                f"（中央値 {s['big_q'][0]:.2f}%・上位 25% {s['big_q'][1]:.2f}%・上位 10% {s['big_q'][2]:.2f}%・上位 1% {s['big_q'][3]:.2f}%）・"
                f"更新なしの型 平均 {s['noup_mean']:.2f}%")
            log("      型の確率が高さ以上の場面の割合: " + " / ".join(f"{float(k) * 100:g}% 以上 {v:.1f}%" for k, v in s["levels"].items())
                + f"・−5% 以下の確率の平均 {s['big5_mean']:.2f}%・−15% 以下 {s['big15_mean']:.2f}%・損で終わる確率 {s['loss_mean']:.2f}%")
            log("      含み益の帯ごとの平均: " + " / ".join(f"{c['band']} {c['big']:.2f}%（{c['n']:,}個）" for c in s["gain"]))
            log("      日の帯ごとの平均: " + " / ".join(f"{c['band']} {c['big']:.2f}%（{c['n']:,}個）" for c in s["day"]))
            if kind == "plus" and name == judged:
                log(f"      届く確率の平均 {s['p_mean']:.6f}・待つ損益の期待値の平均 {s['e_mean']:.6f}%・事後分布の幅（e^η）の平均 "
                    f"{s['wide_mean']:.4f}")


def _report_block(title: str, b: Dict, full: bool = True) -> None:
    log(f"\n  ● {title}: 場面 {b['n']:,}個（取引 {b['trades']:,}件）・大負けの場面 {b['events']:,}個（取引 {b['event_trades']:,}件）・"
        f"場面のうち {_pct(b['rate'])}")
    if not b["auc"]:
        log("      （大負けの場面か、そうでない場面が無いので、比べられない）")
        return
    log("      順位の当たり具合（50% = でたらめ）: " + " / ".join(
        f"{SCORE_JA[s]} {_auc(a['auc'])}（±{_pt(a['se']).lstrip('+')}）" for s, a in b["auc"].items()))
    log("      差（型 − 相手）: " + " / ".join(
        f"{SCORE_JA[r]} {_diff_text(d)}{'【判定】' if r in RIVALS else ''}" for r, d in b["diff"].items()))
    log(f"      月: {b['months']}か月のうち、大負けの場面のある月は {b['event_months']}か月。大負けの場面の多い 3つの月で、大負けの場面の "
        f"{_pct(b['top3'])}")
    if b.get("periods"):
        log("      期間ごとの順位の当たり具合（型 / " + " / ".join(SCORE_JA[r] for r in RIVALS) + "。かっこは大負けの取引の数）: " + "・".join(
            f"{r['period']} " + (" / ".join(_auc(r["auc"][s]) for s in ("model",) + RIVALS) if r["auc"] else "—")
            + f"（{r['event_trades']}件）" for r in b["periods"]))
        log("      型が相手を上回った期間: " + " / ".join(f"{SCORE_JA[r]} {u[0]}/{u[1]}" for r, u in b["period_ups"].items()))
    for key, by in b["cap"].items():
        log(f"      警告を場面の {float(key) * 100:g}% に出したとき（{by['model']['flagged']:,.0f}個）の、捕まえた割合 / 警告の出た場面のうち"
            f"大負けで終わった割合 / 待てば届いた割合:")
        for s, c in by.items():
            extra = ""
            if s != "model":
                cd = b["cap_diff"][key][s]
                extra = f"・型との差 {_num(cd['diff'], 1)}pt（標準誤差 {_num(cd['se'], 1, False)}pt・{_num(cd['z'])}倍）"
            log(f"        {SCORE_JA[s]}: {_pct(c['capture'])} / {_pct(c['hit_rate'])} / {_pct(c['reach'])}（警告の出た取引 "
                f"{c['trades']:,}件）{extra}")
    if not full:
        return
    for kind, ja in (("gain", "含み益の帯をそろえた"), ("cell", "含み益の帯 × 日の帯をそろえた")):
        w = b["within"][kind]
        log(f"      {ja}順位の当たり具合: " + " / ".join(
            f"{SCORE_JA[s]} {_auc(a['auc'])}（50% との差 ÷ 標準誤差 {_num(a['z'])}）" for s, a in w.items() if s != "gain" or kind != "gain"))
        log("        差（型 − 相手）: " + " / ".join(f"{SCORE_JA[r]} {_diff_text(d)}" for r, d in b["within_diff"][kind].items()
                                                  if np.isfinite(d["diff"])))


def _cell(c: Dict) -> str:
    mark = "○" if c["ok"] else "×"
    return (f"{c['name']}（{c['n']:,}個）予測 {c['pred'] * 100:.2f}% → 実際 {c['real'] * 100:.2f}%・差 {_num(c['gap'] * 100)}pt"
            f"（線 ±{_num(c['line'] * 100, 2, False)}pt・{_num(_z(c['gap'], c['se']))}倍）{mark}")


def _report_calib(title: str, c: Dict) -> None:
    if not c["n"]:
        return
    log(f"\n  ● {title}: 確率の当たり具合（型の言う大負けの確率 → 実際に大負けで終わった割合。場面 {c['n']:,}個）")
    for cell in c["cells"]:
        log("      " + _cell(cell))
    log("      含み益の帯: " + " / ".join(_cell(x) for x in c["gain"]))
    log("      日の帯: " + " / ".join(_cell(x) for x in c["day"]))
    b = c["brier"]
    log(f"      外れのマス {c['bad']}/{c['cells_n']}・Brier 型 {b['model']:.5f} / 頻度の表 {b['table']:.5f}・差 {_num(b['diff'], 5)}"
        f"（標準誤差 {_num(b['se'], 5, False)}・{_num(b['z'])}倍。負なら型のほうが良い）")
    log("      型の確率が高さ以上の場面: " + " / ".join(
        f"{lv['level'] * 100:g}% 以上 {lv['n']:,}個（場面の {_pct(lv['share'])}）→ 大負けで終わった "
        f"{_pct(lv['real'])}・待てば届いた {_pct(lv['reach'])}" for lv in c["levels"]))
    log("      その高さ以上の日が1日でもあった取引: " + " / ".join(
        f"{lv['level'] * 100:g}% 以上 {lv['trades']:,}件（大負け {lv['trade_events']:,}件・待てば届いた {lv['trade_reach']:,}件・"
        f"どちらでもない {lv['trades'] - lv['trade_events'] - lv['trade_reach']:,}件）" for lv in c["levels"]))


def report(res: Dict) -> None:
    d = res["decided"]
    judged = d["judged"]
    kinds = {"plus": "プラスの場面", "minus": "含み損の場面（参考）", "open": "全部の場面（参考）"}
    log("\n■ 1. 大負けで終わった取引の数")
    for name, e in res["events"].items():
        log(f"  {name}: {e['rows']:,}件のうち、指値に届いた {e['reach']:,}件・大負け（{EVENT_JA['big']}）{e['events']:,}件。大負けのうち、"
            f"プラスで引けた日のあった取引 {e['events_with_plus']:,}件・1日も無かった取引 {e['events_without_plus']:,}件"
            f"（プラスの場面のある取引は {e['with_plus']:,}件）")
    log("\n■ 2. 判定（惜しい帯以上・プラスの場面。順位の当たり具合の差 = 型 − 目安）")
    v = res["verdict"]
    blk = res["scene"][judged]["plus"]
    _report_block(f"{judged}・{kinds['plus']}【判定】", blk)
    for r in d["rivals"]:
        if blk["diff"]:
            x = blk["diff"][r]
            log(f"  {'b' if r == d['rivals'][0] else 'c'}  型 − {SCORE_JA[r]}: {_diff_text(x)}（標準誤差は 式 {_pt(x['se_lin']).lstrip('+')}・"
                f"引き直し {_pt(x['se_boot']).lstrip('+')} の大きいほう）→ {'○' if v['wins'][r] else ('× 負' if v['loses'][r] else '×')}")
    log(f"  a  大負けで終わった取引（プラスの場面のあるもの）{blk['event_trades']:,}件（{d['min_events']}件以上 → "
        f"{'○' if v['enough'] else '×'}）")
    log(f"  → 判定: 「{v['text']}」")
    for r in d["reads"]:
        if blk["diff"]:
            log(f"     読み: 型 − {SCORE_JA[r]} {_diff_text(blk['diff'][r])} → {'2倍を超える' if v['reads'][r] else '2倍を超えない'}")
    log("     読み: 警告を 1割・4件に1件に置いたときの、捕まえた割合の差（型 − 目安）がどちらも正か → "
        + " / ".join(f"{SCORE_JA[r]} {'○' if ok else '×'}" for r, ok in v["top"].items()))
    if blk["auc"]:
        for kind, ja in (("gain", "含み益の帯"), ("cell", "含み益の帯 × 日の帯")):
            w = blk["within"][kind]["model"]
            log(f"     読み: {ja}をそろえた、型の順位の当たり具合 {_auc(w['auc'])}（50% との差 ÷ 標準誤差 {_num(w['z'])}）→ "
                f"{'2倍を超えて 50% より上' if v['within'][kind] else '50% より上とは言えない'}")
    log("\n■ 3. 警告の出た取引の数え上げ（惜しい帯以上・プラスの場面。平均は出さない）")
    for key, by in res["warn"][judged].items():
        log(f"  警告を場面の {float(key) * 100:g}% に出したとき:")
        for s, w in by.items():
            log(f"    {SCORE_JA[s]}: 取引 {w['trades']:,}件のうち、警告が1日でも出た {w['warned']:,}件。その内訳 = 大負け {w['caught']:,}件"
                f"（大負け {w['events']:,}件のうち）・待てば届いた {w['reach_warned']:,}件（届いた {w['reach']:,}件のうち）・どちらでもない "
                f"{w['other_warned']:,}件")
            if s == "model":
                log("        大負けで終わって警告の出た取引の、最初に警告の出た日: "
                    + " / ".join(f"{day_name(a)} {n:,}件" for a, n in enumerate(w["first_day"]))
                    + "・その日の含み益: " + " / ".join(f"{band_name(a)} {n:,}件" for a, n in enumerate(w["first_gain"]) if n))
    log("\n■ 4. 確率の当たり具合（参考）")
    for name, by in res["calib"].items():
        for kind, c in by.items():
            _report_calib(f"{name}・{kinds[kind]}", c)
    log("\n■ 5. 参考の対象・場面（判定に使わない）")
    for name, by in res["scene"].items():
        for kind, b in by.items():
            if name == judged and kind == "plus":
                continue
            _report_block(f"{name}・{kinds[kind]}", b, full=(kind == "plus"))
    log("\n■ 6. 取引の単位の読み（プラスで引けた最初の日の点で比べる。1取引 1回。参考）")
    for name, b in res["trade"].items():
        _report_block(f"{name}", b, full=False)
    log("\n■ 7. 大負けの線を変えたとき（惜しい帯以上・プラスの場面。参考）")
    for key, o in res["others"].items():
        _report_block(f"大負け = 最終損益が {EVENT_JA[key]}", o["scene"], full=False)
        c = o["calib"]
        if c["n"] and c["cells"]:
            log("      確率の当たり具合: " + _cell(c["cells"][0]) + f"・外れのマス {c['bad']}/{c['cells_n']}")
    log("\n■ 8. 期間ごとに決めた数")
    for p in res["periods"]:
        f = res["fit"][p]
        th = f["thetas"].get("t:mix", f["theta_all"])
        log(f"  {p}: 過去の取引 {f['n_past']:,}件（同じ対象 {f['n_past_set']:,}件）・自由度 {E.nu_name(f['nu'])}・κ {f['kappa']:.3f}・"
            f"μλ {_num(th[0], 3)}・σλ {th[1]:.3f}・α {_num(th[2], 3)}・β {_num(th[3], 3)}・ση {th[4]:.3f}・場面 {f['scenes']:,}個")
    log("\n" + "=" * 78)
    log(f"判定: 「{v['text']}」")
    log("=" * 78)


# --------------------------------------------------------------------------- 確かめ（作りものの世界）

def brief(res: Dict) -> Dict:
    """1回ぶんの要約（確かめで並べる）。"""
    judged = res["decided"]["judged"]
    b = res["scene"][judged]["plus"]
    out = {"text": res["verdict"]["text"], "ok": res["verdict"]["ok"], "n": b["n"], "events": b["events"],
           "event_trades": b["event_trades"], "rate": b["rate"]}
    for s, a in b["auc"].items():
        out[f"auc_{s}"] = a["auc"]
    for r, x in b["diff"].items():
        out[f"d_{r}"], out[f"se_{r}"], out[f"z_{r}"] = x["diff"], x["se"], x["z"]
        out[f"selin_{r}"], out[f"seboot_{r}"] = x["se_lin"], x["se_boot"]
    for key in ("0.25",):
        for r, x in b["cap_diff"].get(key, {}).items():
            out[f"cap_{r}"], out[f"capse_{r}"], out[f"capz_{r}"] = x["diff"], x["se"], x["z"]
        for s, c in b["cap"].get(key, {}).items():
            out[f"capture_{s}"] = c["capture"]
    c = res["calib"][judged]["plus"]
    out["calib_bad"] = c["bad"]
    if c["cells"]:
        out["calib_gap"], out["calib_z"] = c["cells"][0]["gap"], _z(c["cells"][0]["gap"], c["cells"][0]["se"])
    return out


def worlds(workers: int, n: int = WORLD_N, seed: int = 141, pairs: int = WORLD_PAIRS, reps: int = 500,
           only: Optional[Sequence[int]] = None) -> Dict:
    """判定の出方の確かめ。型の分かっている世界（実験138 の 4つの世界）で同じ一式を回す。自由度の候補は世界の自由度だけ。"""
    out = {}
    for wi, (name, kw) in enumerate(E8.WORLDS):
        if only is not None and wi not in only:
            continue
        t0 = time.time()
        T, plan, sets = E8.synth_world(n, seed + wi, near=WORLD_NEAR, passed=WORLD_PASSED, **kw)
        models = predict(T, plan, sets, nus=(E8.WORLD_NU,), workers=workers, pairs=pairs, pairs_all=min(pairs, 2000))
        res = run(T, plan, sets, models, reps=reps, reps_ref=min(reps, 200))
        log("\n" + "=" * 78)
        log(f"● 世界 {wi + 1}: {name}（取引 {n:,}件・前向きの期間 {len(plan)}個・{time.time() - t0:.0f}秒）")
        log("=" * 78)
        report_shape(model_shape(T, plan, sets, models))
        report(res)
        out[name] = {"world": kw, "brief": brief(res), "res": res}
    return out


#: 物差しの確かめの世界の作り方と、型の回し方（テストでは小さい世界・粗い格子に替える）
RULER_WORLD: Dict = {"n": WORLD_N, "near": WORLD_NEAR, "passed": WORLD_PASSED}
RULER_MODEL: Dict = {"nus": (E8.WORLD_NU,)}


def _ruler_one(job) -> Dict:
    seed, kw, pairs, reps, world_kw, model_kw = job
    wk = dict(world_kw)
    T, plan, sets = E8.synth_world(wk.pop("n"), seed, **wk, **kw)
    models = predict(T, plan, sets, workers=1, pairs=pairs, all_sets=False, plus_only=True, **model_kw)
    ok = np.isfinite(T.s)
    in_plan = np.zeros(len(T), dtype=bool)
    for sp in plan:
        in_plan[sp["eval"]] = True
    J = sets[JUDGED] & ok & in_plan
    plus = plus_table(T)
    tbl = risk_table(T, plan, open_table(T), "past_set")
    pred = models["pred"]
    sc = score_tables(T, pred[E8.arm_key(MAIN)]["big"], pred[E8.arm_key(NOUP)]["big"], tbl)
    # 同じ良さの点どうし: 型の確率の対数に、同じ大きさの別々の雑音を足した2つの点（差の本当の値は 0）
    i, j = np.nonzero(plus & J[:, None])
    rng = np.random.default_rng([seed, 141])
    base = np.log(np.maximum(sc["model"][i, j], 1e-6))
    sd = float(base.std())
    twin_a, twin_b = np.full(plus.shape, np.nan), np.full(plus.shape, np.nan)
    twin_a[i, j] = base + sd * rng.standard_normal(len(i))
    twin_b[i, j] = base + sd * rng.standard_normal(len(i))
    blk = scene_block(T, J, plus, sc, LOSS, SHARES, reps, seed)
    twin = scene_block(T, J, plus, {"model": twin_a, "twin": twin_b}, LOSS, (0.25,), reps, seed)
    out = {"n": blk["n"], "events": blk["events"], "event_trades": blk["event_trades"], "rate": blk["rate"],
           "text": judge(blk)["text"]}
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


def ruler(n: int, workers: int, pairs: int = RULER_PAIRS, reps: int = RULER_BOOT, seed: int = RULER_SEED,
          which: Sequence[int] = (0, 1), world_kw: Optional[Dict] = None, model_kw: Optional[Dict] = None,
          note: Callable[[str], None] = E._quiet) -> Dict:
    """
    物差しの確かめ（型のとおりの世界を n 回ずつ。実データは読まない）。惜しい帯以上・プラスの場面で、順位の当たり具合の差
    （型 − 相手）の本当の値（n 回の平均）・世界ごとの散らばり・1回の中で出した標準誤差の平均・「2倍を超える」割合を数える。
    「同じ良さの点どうし」（型の確率に、同じ大きさの別々の雑音を足した2つの点）では、差の本当の値は 0。
    """
    world_kw = dict(RULER_WORLD if world_kw is None else world_kw)
    model_kw = dict(RULER_MODEL if model_kw is None else model_kw)
    out: Dict = {"n": n, "pairs": pairs, "reps": reps, "seed": seed, "z": Z, "trades": int(world_kw["n"]), "worlds": {}}
    for wi in which:
        name, kw = E8.WORLDS[wi]
        jobs = [(seed + 100_000 * wi + r, kw, pairs, reps, world_kw, model_kw) for r in range(n)]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                runs = list(ex.map(_ruler_one, jobs))
        else:
            runs = [_ruler_one(j) for j in jobs]
        g = lambda k: np.array([r.get(k, np.nan) for r in runs], dtype=float)      # noqa: E731
        w: Dict = {"ja": name, "shape": {k: float(np.nanmean(g(k))) for k in ("n", "events", "event_trades", "rate")},
                   "auc": {s: float(np.nanmean(g(f"auc_{s}"))) for s, _ in SCORES}, "parts": {}, "caps": {},
                   "texts": {t: int(sum(r["text"] == t for r in runs)) for t in sorted({r["text"] for r in runs})}}
        for r in RIVALS + READS + ("twin",):
            for kind, dk, sk, zk in (("parts", f"d_{r}", f"se_{r}", f"z_{r}"), ("caps", f"cap_{r}", f"capse_{r}", f"capz_{r}")):
                m, se, zz = g(dk), g(sk), g(zk)
                okm = np.isfinite(m)
                truth = float(m[okm].mean()) if okm.any() else float("nan")
                sd = float(m[okm].std(ddof=1)) if okm.sum() > 1 else float("nan")
                off = (m - truth) / se
                w[kind][r] = {"truth": truth, "sd": sd, "se": float(np.nanmean(se)),
                              "ratio": float(np.nanmean(se) / sd) if sd and sd > 0 else float("nan"),
                              "up": float(np.nanmean(zz > Z) * 100.0), "down": float(np.nanmean(zz < -Z) * 100.0),
                              "off": float(np.nanmean(np.abs(off) > Z) * 100.0)}
            w["parts"][r]["se_lin"] = float(np.nanmean(g(f"selin_{r}")))
            w["parts"][r]["se_boot"] = float(np.nanmean(g(f"seboot_{r}")))
        out["worlds"][str(wi)] = w
        note(f"{name}: 済。標準誤差 ÷ 散らばり = " + "・".join(f"{r} {w['parts'][r]['ratio']:.2f}" for r in RIVALS + ("twin",))
             + f"・同じ良さの点どうしで 2倍を超えた {w['parts']['twin']['up'] + w['parts']['twin']['down']:.0f}%・判定 "
             + " / ".join(f"{t} {c}回" for t, c in w["texts"].items()))
    ratios = [w["parts"][r]["ratio"] for w in out["worlds"].values() for r in RIVALS + ("twin",)]
    out["min_ratio"] = float(np.nanmin(ratios)) if len(ratios) else float("nan")
    out["pass_se"] = bool(out["min_ratio"] >= RULER_SE_RATIO)
    out["false"] = float(np.nanmax([w["parts"]["twin"]["up"] + w["parts"]["twin"]["down"] for w in out["worlds"].values()]))
    out["pass_false"] = bool(out["false"] <= RULER_FALSE)
    return out


def report_ruler(out: Dict) -> None:
    log(f"\n■ 物差しの確かめ（型のとおりの世界を {out['n']:,}回ずつ。乱数の対 {out['pairs']:,}・引き直し {out['reps']:,}回）")
    ja = {**SCORE_JA, "twin": "同じ良さの点どうし"}
    for w in out["worlds"].values():
        h = w["shape"]
        log(f"\n  ● {w['ja']}")
        log(f"    世界の姿: プラスの場面 {h['n']:.0f}個・大負けの場面 {h['events']:.0f}個（取引 {h['event_trades']:.0f}件）・場面のうち "
            f"{h['rate']:.1f}%・順位の当たり具合の平均: " + " / ".join(f"{SCORE_JA[s]} {_auc(a)}" for s, a in w["auc"].items()))
        for r, p in w["parts"].items():
            c = w["caps"][r]
            log(f"    型 − {ja[r]}: 順位の当たり具合の差の本当の値 {_pt(p['truth'], 2)}・世界ごとの散らばり {_pt(p['sd'], 2).lstrip('+')}・"
                f"標準誤差の平均 {_pt(p['se'], 2).lstrip('+')}（式 {_pt(p['se_lin'], 2).lstrip('+')}・引き直し {_pt(p['se_boot'], 2).lstrip('+')}。"
                f"散らばりの {p['ratio']:.2f}倍）・2倍を超えて正 {p['up']:.0f}% / 負 {p['down']:.0f}%・本当の値から 2倍を超えて外れた "
                f"{p['off']:.0f}%")
            log(f"        捕まえた割合（4件に1件）の差: 本当の値 {_num(c['truth'], 2)}pt・散らばり {_num(c['sd'], 2, False)}pt・標準誤差の平均 "
                f"{_num(c['se'], 2, False)}pt（{c['ratio']:.2f}倍）・2倍を超えて正 {c['up']:.0f}% / 負 {c['down']:.0f}%")
        log("    判定の出方: " + " / ".join(f"{t} {c}回" for t, c in w["texts"].items()))
    log(f"\n  線: 標準誤差の平均が、世界ごとの散らばりの {RULER_SE_RATIO:g}倍以上（型 − 含み益・型 − 荒さ・同じ良さの点どうし）→ いちばん小さい "
        f"{out['min_ratio']:.2f}倍 → {'○' if out['pass_se'] else '×'}")
    log(f"  線: 同じ良さの点どうしで「2倍を超える」（正か負）の割合が {RULER_FALSE:g}% 以下 → {out['false']:.1f}% → "
        f"{'○' if out['pass_false'] else '×'}")


def parts_check(note: Callable[[str], None] = log, seed: int = 7) -> bool:
    """部品の確かめ（小さい作りものの世界。実データは読まない）。全部そろえば True。"""
    lam = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.05), 6)
    eta = np.round(np.arange(-1.6, 2.0 + 1e-9, 0.15), 6)
    T, plan, sets = E8.synth_world(3000, seed, near=0.3, passed=0.08, min_past=300, start="2023-01-02", end="2024-12-31")
    kw = dict(nus=(4.0,), lam=lam, eta=eta, seed=5, min_set=60)
    ok = np.isfinite(T.s)
    J = sets[E135.SET_NEAR] & ok
    plus, every = plus_table(T), open_table(T)
    rows: List[Tuple[str, bool]] = []
    mine = predict(T, plan, sets, pairs=600, pairs_all=300, **kw)
    theirs = E8.run_models(T, plan, {MAIN: plus & J[:, None], NOUP: plus & J[:, None]}, pairs=600, **kw)
    m = plus & J[:, None]
    same = all(np.array_equal(mine["pred"][E8.arm_key(a)][q][m], theirs["pred"][E8.arm_key(a)][q][m], equal_nan=True)
               for a in (MAIN, NOUP) for q in E8.QUANT)
    rows.append(("プラスの場面の届く確率・待つ損益・損で終わる確率・下がる分が、実験138 の run_models と同じ数", bool(same)))
    A = sets[E135.SET_ALL] & ok
    ma = plus & A[:, None]
    ref = E8.run_models(T, plan, {MAIN_ALL: ma, NOUP_ALL: ma}, pairs=300, **kw)
    same = all(np.array_equal(mine["pred"][E8.arm_key(a)][q][ma], ref["pred"][E8.arm_key(a)][q][ma], equal_nan=True)
               for a in (MAIN_ALL, NOUP_ALL) for q in E8.QUANT)
    rows.append(("候補の全部の型（対の数が違う）も、実験138 の run_models と同じ数", bool(same)))
    pr = mine["pred"][E8.arm_key(MAIN)]
    mj = every & J[:, None]
    rows.append(("全部の場面に予測がある・確率は −15% 以下 ≤ −10% 以下 ≤ −5% 以下 ≤ 損で終わる ≤ 1 − 届く確率",
                 bool(not np.isnan(pr["big"][mj]).any() and (pr["big15"][mj] <= pr["big"][mj] + 1e-12).all()
                      and (pr["big"][mj] <= pr["big5"][mj] + 1e-12).all() and (pr["big5"][mj] <= pr["loss"][mj] + 1e-12).all()
                      and (pr["loss"][mj] <= 1.0 - pr["p"][mj] + 1e-12).all())))
    rows.append(("場面: プラスと含み損で全部の場面を分ける・指値に届いた日より後は場面にしない",
                 bool(np.array_equal(plus | minus_table(T), every) and not (plus & minus_table(T)).any()
                      and not (every & (np.arange(1, HOLD)[None, :] >= T.hit_day[:, None])).any())))
    y = event_of(T)
    rows.append(("大負け: 指値に届いた取引は大負けにならない・最終損益が −10% 以下の取引と同じ",
                 bool(not (y & (T.hit_day <= HOLD)).any() and np.array_equal(y, T.R[:, 0] <= LOSS))))
    tbl = risk_table(T, plan, every, "past_set")
    sc = score_tables(T, pr["big"], mine["pred"][E8.arm_key(NOUP)]["big"], tbl)
    i, j = np.nonzero(mj)
    rng = np.random.default_rng(seed)
    s, yy = sc["model"][i, j], y[i]
    a, inf = auc_infl(s, yy)
    brute = float(((s[yy][:, None] > s[~yy][None, :]) + 0.5 * (s[yy][:, None] == s[~yy][None, :])).mean())
    rows.append(("順位の当たり具合: 総当たりの数え方と同じ・寄与の合計は 0・点を逆にすると 1 − 当たり具合",
                 bool(abs(a - brute) < 1e-12 and abs(inf.sum()) < 1e-9 and abs(auc_infl(-s, yy)[0] - (1.0 - a)) < 1e-12)))
    mi, M = month_index(T.month[i])
    U = auc_matrix(s, yy, mi, M)
    pos_m, neg_m = np.bincount(mi[yy], minlength=M).astype(float), np.bincount(mi[~yy], minlength=M).astype(float)
    rows.append(("月ごとの表から出した順位の当たり具合（重みが全部 1）が、じかに数えた数と同じ",
                 bool(abs(auc_boot(U, pos_m, neg_m, np.ones((1, M)))[0] - a) < 1e-12)))
    good = True
    for name in ("model", "rough", "table"):
        v = sc[name][i, j]
        for share in SHARES:
            f = flags_top(v, share)
            cap = capture_boot(v, yy, mi, M, (share,), np.ones((1, M)))[0, 0]
            good &= abs(f.sum() - share * len(v)) < 1e-6 and abs(cap - (f * yy).sum() / yy.sum()) < 1e-9
            good &= bool((f >= 0).all() and (f <= 1).all())
    rows.append(("警告: 合計は 割合 × 場面の数・同じ点の組は按分・月ごとの表から出した「捕まえた割合」と同じ", bool(good)))
    grid = (np.arange(2000) + 0.5) / 2000.0
    area = {name: float(capture_boot(sc[name][i, j], yy, mi, M, grid, np.ones((1, M)))[0].mean()) for name in ("model", "gain")}
    da = auc_infl(sc["model"][i, j], yy)[0] - auc_infl(sc["gain"][i, j], yy)[0]
    rows.append(("警告の数（場面の 0〜100%）でならした「捕まえた割合」の差は、順位の当たり具合の差 ×（1 − 大負けの場面の割合）",
                 bool(abs((area["model"] - area["gain"]) - (1.0 - yy.mean()) * da) < 2e-3)))
    perfect = flags_top(yy.astype(float), 0.25)
    rows.append(("完全な点なら、捕まえた割合は min(1, 割合 ÷ 大負けの場面の割合)",
                 bool(abs((perfect * yy).sum() / yy.sum() - min(1.0, 0.25 * len(yy) / yy.sum())) < 1e-9)))
    noise = rng.standard_normal(len(yy))
    blk = risk_block({"model": s, "gain": noise}, yy, T.month[i], i, T.hit_day[i] <= HOLD, T.R[i, 0],
                     gain_band(T.gain[i, j]), E8.band_of(j + 1), SHARES, 200, 3)
    rows.append(("でたらめな点の順位の当たり具合は 50% の近く・型の点は 50% より上",
                 bool(abs(blk["auc"]["gain"]["auc"] - 0.5) < 0.1 and blk["auc"]["model"]["auc"] > 0.5)))
    alt = T.R.copy()
    ev = np.concatenate([sp["eval"] for sp in plan])
    T2 = E8.Trades(C=T.C, H=T.H, entry=T.entry, s=T.s, R=alt, hit_day=T.hit_day, month=T.month, period=T.period)
    last = plan[-1]["eval"]
    alt[last, 0] = -50.0
    t2 = risk_table(T2, plan, every, "past_set")
    rows.append(("頻度の表は、その期間の取引の結果を使わない（最後の期間の結果を書き換えても、その期間の表は変わらない）",
                 bool(np.array_equal(tbl[last], t2[last], equal_nan=True) and len(ev) > 0)))
    d = dist_score(T)
    rows.append(("式の点: 含み益が小さいほど・荒いほど・残りの日数が多いほど高い",
                 bool(np.nanmax(np.abs(d[:, 0] * T.s * np.sqrt(HOLD - 1) + (T.x[:, 0] - LOG_CUTS[0][1]))) < 1e-9)))
    res = run(T, plan, sets, mine, reps=100, reps_ref=50)
    texts = {"簡単な目安より当たる", "簡単な目安に負ける", "簡単な目安より当たるとは言えない"}
    rows.append(("一通り: 判定の言葉が決めた中にある・通った行と候補の全部も集計される",
                 bool((res["verdict"]["text"] in texts or res["verdict"]["text"].startswith("判定できない"))
                      and set(res["scene"]) == set(sets))))
    note("\n■ 部品の確かめ（小さい作りものの世界）")
    for name, okk in rows:
        note(f"  {'○' if okk else '×'} {name}")
    done = all(okk for _, okk in rows)
    note(f"  → {'全部そろった' if done else 'そろわないものがある'}（{sum(okk for _, okk in rows)}/{len(rows)}）")
    return done


# --------------------------------------------------------------------------- 実データ

def load_real(data_dir: str):
    """実データの取引の表・前向きの期間・対象（実験138 の読み方。枠の模擬は使わない）。"""
    return E8.load_real(data_dir)


def report_counts(T, plan: List[Dict], sets: Dict[str, np.ndarray], info: Dict) -> Dict:
    """件数（型は回さない。その後の結果は出さない）。"""
    p = info["paths"]
    ok = np.isfinite(T.s)
    in_plan = np.zeros(len(T), dtype=bool)
    for sp in plan:
        in_plan[sp["eval"]] = True
    kinds = {"プラスの場面": plus_table(T), "含み損の場面": minus_table(T), "全部の場面": open_table(T)}
    log("\n■ 確かめ（件数。その後の結果は出さない）")
    log(f"  候補（6本の out-of-fold がそろう行）{p['rows']:,}件 → 値動きがそろう取引 {p['ok']:,}件。選定日 {info['first']} 〜 {info['last']}")
    log(f"  今の売り方の損益が live_track.forward と一致 {info['same_as_live_track']:,} / {len(T):,}・ŝ が測れない取引 {info['no_scale']:,}件")
    log(f"  前向きの期間 {len(plan)}個: " + " / ".join(
        f"{sp['period']}（過去 {int(ok[sp['past']].sum()):,}件・うち同じ対象 {int(ok[sp['past_set']].sum()):,}件・測る "
        f"{int(ok[sp['eval']].sum()):,}件）" for sp in plan))
    counts = {}
    gb = gain_band(T.gain)
    for name, m in sets.items():
        mm = np.asarray(m, dtype=bool) & in_plan & ok
        counts[name] = {"rows": int(mm.sum())}
        for kind, sc in kinds.items():
            counts[name][kind] = {"trades": int((mm & sc.any(axis=1)).sum()), "scenes": int(sc[mm].sum()),
                                  "bands": [int((sc[mm] & (gb[mm] == a)).sum()) for a in range(N_BANDS)]}
        c = counts[name]
        log(f"  {name}: {c['rows']:,}件。" + " / ".join(
            f"{kind} {c[kind]['scenes']:,}個（取引 {c[kind]['trades']:,}件）" for kind in kinds))
        log("      含み益の帯ごとの場面: " + " / ".join(f"{band_name(a)} {c['全部の場面']['bands'][a]:,}個" for a in range(N_BANDS)))
    return counts


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="実験141: 型の「大負けの確率」は、簡単な目安より、大負けになる取引の日を見分けられるか")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--check-only", action="store_true", help="件数だけ（型は回さない。その後の結果は出さない）")
    ap.add_argument("--check-model", action="store_true", help="型を回して、予測の側の数だけ（その後の結果は出さない）。予測を書く")
    ap.add_argument("--selfcheck", action="store_true", help="部品の確かめ（作りものの世界。実データは読まない）")
    ap.add_argument("--worlds", action="store_true", help="判定の出方の確かめ（型の分かっている作りものの世界。実データは読まない）")
    ap.add_argument("--world", type=int, action="append", default=None, metavar="I", help="--worlds で回す世界の番号（1 から。何度でも）")
    ap.add_argument("--ruler", type=int, default=0, metavar="N", help="物差しの確かめ: 型のとおりの世界を N 回ずつ")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--pairs", type=int, default=N_PAIRS, help="先の値動きの乱数の対の数（惜しい帯以上）")
    ap.add_argument("--boot", type=int, default=N_BOOT, help="月のブロックのブートストラップの回数")
    ap.add_argument("--out", default=None, help="集計の書き出し先（既定は data-dir の e141.json）")
    args = ap.parse_args(argv)
    out_path = args.out or os.path.join(args.data_dir, "e141.json")
    pred_path = os.path.splitext(out_path)[0] + "_pred.npz"

    log("=" * 78)
    log("実験141 型の「大負けの確率」は、簡単な目安（含み益が小さい順・買う前の値動きが荒い順）より、大負けになる取引の日を見分けられるか"
        "（検証だけ）")
    log(f"  大負け: 今の売り方の最終損益が {EVENT_JA['big']} / 判定の場面: プラスで引けた日（まだ指値に届いていない日）/ 判定の対象: {JUDGED}")
    log(f"  判定: 順位の当たり具合の差（型 − 目安）が、どちらの目安でも標準誤差の {Z:g}倍を超えて正・大負けの取引が {MIN_EVENTS}件以上")
    log("=" * 78)

    def write(res: Dict, suffix: str = "") -> None:
        path = os.path.splitext(out_path)[0] + suffix + ".json"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(E134._plain(res), fh, ensure_ascii=False, indent=1)
        stamp(f"集計を書いた: {path}")

    if args.selfcheck:
        return 0 if parts_check() else 1
    if args.worlds:
        only = None if args.world is None else [i - 1 for i in args.world]
        out = worlds(args.workers, only=only)
        write({k: {"world": v["world"], "brief": v["brief"], "res": v["res"]} for k, v in out.items()},
              "_worlds" + ("" if only is None else "_" + "".join(str(i + 1) for i in only)))
        return 0
    if args.ruler:
        out = ruler(args.ruler, args.workers, note=stamp)
        report_ruler(out)
        write(out, "_ruler")
        return 0

    T, plan, sets, info = load_real(args.data_dir)
    stamp(f"取引 {len(T):,}件を読んだ")
    counts = report_counts(T, plan, sets, info)
    if args.check_only:
        log("\n  （確かめだけ。型は回していない。その後の結果は出していない）")
        return 0
    mark = fingerprint(T, plan, sets, pairs=args.pairs, pairs_all=PAIRS_ALL, seed=SIM_SEED, nus=E8.NUS, lam=E8.LAM, eta=E8.ETA,
                       min_set=E8.MIN_PAST_SET, quant=list(QUANT), cuts=[c for _, c in LOG_CUTS])
    models = None if args.check_model else load_pred(pred_path, mark)
    if models is None:
        models = predict(T, plan, sets, workers=args.workers, pairs=args.pairs, note=stamp)
        save_pred(pred_path, models, mark)
        stamp(f"型の予測を出して書いた: {pred_path}")
    else:
        stamp(f"書いておいた型の予測を読んだ（同じ取引・同じ決めごと）: {pred_path}")
    shape = model_shape(T, plan, sets, models)
    report_shape(shape)
    same = same_as_e140(shape, args.data_dir)
    if same is not None:
        ja = {"scenes": "場面の数", "trades": "取引の数", "p": "届く確率の平均", "e": "待つ損益の期待値の平均", "loss": "損で終わる確率の平均（%）"}
        log("\n■ 実験140 と同じ予測か（惜しい帯以上・プラスの場面。予測の側の数だけ）")
        for k, (x, y) in same["pairs"].items():
            log(f"  {ja[k]}: この実験 {x!r} / 実験140 {y!r}")
        log(f"  → {'同じ' if same['same'] else '違う'}")
    if args.check_model:
        log("\n  （型の予測の姿まで。その後の結果は出していない）")
        write({"shape": shape, "fit": models["fit"], "counts": counts, "mark": mark, "same_as_e140": same}, "_model")
        return 0
    res = run(T, plan, sets, models, reps=args.boot, note=stamp)
    res["shape"] = shape
    res["same_as_e140"] = same
    res["population"] = {"info": info, "counts": counts}
    report(res)
    write(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
