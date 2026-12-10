#!/usr/bin/env python3
"""
実験137: 実験136 の型（+10% に届いた後の下落確率を、日足が届くたびに事後分布を更新するベイズ推定で出す）を、
実験136 で外れた3点に合わせて直すと、前向きに当たるか
（検証だけ。本番の売りのルール・買いの規則・モデル・画面は変えない）。

経緯（docs/MODEL_ADOPTION_RULES.md §109-1・§109-2）
  実験136 では、コーシーの型は当たらず（外れたマス 18/27）、t 分布・正規の型も判定1 を通らなかった（5/27・3/27）。
  答えの後に示した選択肢から、運用者は「型を直して測り直す」を選んだ（2026-12-10）。実験136 の判定は変えない。
  実験136 で外れた点（この実験の型は、これを全部見た後に作った）
    A  更新した後に、下落確率を 2〜4pt 大きく出しすぎる（到達直後の日足は到達前の 1.6倍あり、30本かけて 1.2倍まで小さくなる）
    B  到達日の時点で、下落確率の開きが実際より広い（穏やかだった銘柄ほど、届いた後に到達前より大きく動く）
    C  更新した後の「安い」のマスで、過去の頻度をそのまま言う基準より悪い（最初の数本の向きは、その後の向きを教えない）

回す前に決めたこと（運用者の選択 2026-12-10、AskUserQuestion。§110）
  直す範囲      ① 到達直後の日足が大きい形、② 到達後の値動きは到達前の荒さほどには銘柄ごとに違わないこと、の2つを並べる
  当たるの条件  27マスの判定に加えて、下落確率の高い組・中の組・低い組のそれぞれでも、予測の平均と実際の頻度が合うこと
                （線の幅は、作りもののデータで数えてから決める）
  向きの扱い    ③「向きは足から学ばず、幅だけを学ぶ」を3つ目の直しとして並べる。①・①＋②・①＋②＋③ の3段を別々に判定する

台本を作る段で決めたこと（成績を見る前。運用者には聞いていない。§110 に同じことを書いた）

実験136 と同じもの（実験136 の関数をそのまま呼ぶ）
  対象（候補・事象・外す行・到達前の荒さ ŝ）、決める時点（到達日・5本後・10本後）、27マス（N = 5・10・20、X = 0・5・10%）、
  (λ, η) の格子、自由度の候補、前向きの期間（半年。過去の事象が 500件以上）、「過去」の定義、基準（過去の頻度）、
  標準誤差（到達日の月でまとめる）、判定1・判定2 の線

型
  到達後 k 本目の日足（÷ ŝ）を u_k ~ t_ν(λ, e^η × d_k) と置く（λ = 位置、e^η = 幅、d_k = k 本目の幅の倍率）。
  実験136 の型は、d_k が全部 1・η の事前分布が ŝ に依らない・λ を足から学ぶ、という形
    ① 形    d_k を、期間ごとに過去の事象の到達後 30本だけから決める。k 本目の足の四分位の幅 ÷ 30本の平均 を
            a + b × exp(−k ÷ c) でなめらかにし、SHAPE_RANGE に収めて、平均を 1 にそろえる
    ② 荒さ  η ~ 正規(α + β × x, ση²)、x = ln ŝ − 過去の事象の ln ŝ の平均。β = 0 なら実験136 と同じ（到達後の幅は ŝ に比例）、
            β = −1 なら到達後の幅は ŝ に依らない。β は、ほかの数と一緒に過去の事象の周辺尤度の最大化で決める（EM 法）
    ③ 向き  λ を足から学ばない。λ は、同じ期間・同じ自由度の ①＋② の型が決めた μλ の1点に置き、α・β・ση は λ を置いたまま
            決め直す。足が届いて変わるのは、幅 η の事後分布だけ
  下落確率  P = Σ_格子 事後 × F((ln(1 − X) ÷ ŝ − N λ) ÷ e^η)。F は、決める時点の次の足から N本ぶんの形を掛けた標準の t_ν の
            和の分布。正規は幅が √(Σ d²) 倍、コーシーは Σ d 倍（どちらも式）。そのほかは、乱数 100万回ぶんに形を掛けて足した表
  更新なし  同じ時点で、事前分布のまま（到達後の足を使わない）、同じ先の足の形で出した確率
  型 = 族 × 直し。族は t 分布（ν を、過去の事象の周辺尤度が一番高いものに期間ごと・直しごとに決める）と正規（ν = ∞）
      判定する型（6本）  ①・①＋②・①＋②＋③ の3段 × t 分布・正規
      参考の型（7本）    実験136 の型（直しなし。実験136 の数がそのまま出ることの確かめ）・② だけ・③ だけ（t 分布・正規）、
                         ① を本数ごとの値のまま入れた型（なめらかにしない。正規だけ）

判定（どれも前向きの期間の事象で。型ごと）
  判定1「27マスで当たるか」（実験136 と同じ）
      ① 予測の平均 − 実際の頻度 の絶対値が、max(3.5SE, 2ポイント) 以内
      ② Brier が、基準より 3.5SE を超えて悪くない
  判定4「組ごとにも当たるか」（運用者の選択で足した。番号は実験136 の判定1〜3 に続けた）
      「10本後に 5%以上安い」の確率で、測る事象を決める時点ごとに3等分する（区切りは、その時点の測る事象の全部の予測の
      3等分の点）。9つの組（決める時点 3 × 組 3）の全部で、予測の平均 − 実際の頻度 の絶対値が max(Z_GROUP × SE, 2ポイント) 以内。
      線 Z_GROUP = 3SE は、作りものの世界で「合っている型が偶然で外れる回数」を数えて決めた（--ruler 48。実データは読まない。
      2つの世界のどちらでも 48回のうち 2回以下になる一番狭い線。外れたのは 2回・1回。§110）
  「当たる」= 判定1 と判定4 の両方を通る
  判定2「更新は効くか」（実験136 と同じ。5本後・10本後のどちらでも、Brier の差が 2SE を超えて負なら「効く」）
  判定3「持ち続けるかの判断の材料になるか」（t 分布・①＋②＋③ の型。決める時点ごと）
      型の下落確率（10本後に 5%以上安い）で測る事象を3等分し（区切りは判定4 と同じ）、上（確率が高い組）と下を比べる。
        a  「10本後に 5%以上安い」の頻度が、上のほうが 2SE を超えて高い
        b  10本後までの値動きの平均が、上のほうが 2SE を超えて低い
      「材料になる」と書くのは、5本後と 10本後の両方で a と b がそろったときだけ。片方の時点だけなら「片方の時点だけ」と書く

先に決めた読み方
  - 6本の型は別々に判定する。答えは「3段のそれぞれで、t 分布・正規が当たるか」の表で出す。段ごとに、両方が当たる →「当たる」、
    片方だけ →「片方の族だけ（線の近く）」、どちらも外れる →「当たらない」
  - 一番少ない直しで当たる段を「要る直し」と読む。3段とも当たらなければ「直しても当たらない」
  - 「当たる」になっても、独立の確かめではない。型は実験136 の結果を全部見た後に、同じ事象に合わせて作った。下落確率を数字として
    使うなら、これから先の事象で同じ判定をもう一度通ることを確かめてから
  - 参考の「実験136 の型」が実験136 の数と同じにならなければ、結果を読む前に原因を調べる
  - 判定4 を通っても、開きの傾き（参考）が 1 から Z_SPREAD × SE を超えて離れている時点があれば「組の平均は線に収まるが、
    開きは合っていない」と書く（線 Z_SPREAD = 2.5SE も、同じ決め方で決めた。合っている型がそう読まれたのは 1回・1回。§110）

参考（判定に使わない）
  - 決める時点ごとの「予測の平均 − 実際の頻度」と AUC（13本の型の全部）、線を変えたときの外れたマス・組の数
  - 開きの合い方（結果を「切片 + 傾き × logit(予測)」のロジスティック回帰に当てたときの傾き。1 なら合う）
  - 予測の確率で5つに分けたときの予測と実際、期間ごとの予測の平均と実際の頻度（時期による動き）
  - 期間ごとの形・荒さの傾き β・位置 μλ・t 分布の型が選んだ自由度・自由度ごとの周辺対数尤度
  - 判定3 の組ごとの、持ち続けたときの値動きの表

確かめ（本番の成績を見る前に回す。どれも、実際の事象の到達後の値動きは集計しない）
  --check-only  候補・事象・前向きの期間の件数（実験136 と同じ関数を呼ぶので、同じ件数になるはず）
  --ruler N     物差しの確かめ（判定4 の線）。実データに近い作りものの世界（事象が互いに無関係な世界と、同じ月の事象が一緒に動く
                世界）を N 回ずつ作り、合っている型（①＋②）が偶然で外れる回数と、荒さの傾きを欠く型（①）が外れる回数
                （見つける力）を、線の候補ごとに数える
  --selfcheck   物差しの確かめ（判定の出方）。型の分かっている 5つの世界で同じ一式を回し、要る直しを欠く型が外れ、
                直した型が当たるかを見る

読むときの注意（回す前から分かっていること）
  - 実験136 の注意はそのまま当てはまる（「到達日の終値から持ち続ける」は今の売り方には無い仮の話・対象は候補の全部・
    売買の費用と税は入れていない）
  - 判定する型は 6本ある。同じ事象を見ているので 6回の独立な試しではないが、1本だけが線の近くで通る・外れることは偶然でも起きる
  - 判定4 の区切りは、測る事象の全部の予測から決める（区切りそのものは後から分かる数）。見るのは 3つの組の平均まで
  - 下落の起きやすさは時期で大きく変わる（実験136）。3つの直しのどれも、ここは直さない

公開ログには集計だけ（件数・平均・割合）。銘柄・日付ごとの値は出さない。

    exp=e137_shape_after_reach.py --check-only   # 候補と事象の件数だけ（到達後の値動きは集計しない）
    exp=e137_shape_after_reach.py --ruler 48     # 物差しの確かめ（判定4 の線。作りものの世界）
    exp=e137_shape_after_reach.py --selfcheck    # 物差しの確かめ（判定の出方。作りものの世界）
    exp=e137_shape_after_reach.py                # 全部
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e134_cluster_candidates as E134  # noqa: E402
import e136_bayes_after_reach as E  # noqa: E402

# --------------------------------------------------------------------------- 決めたこと（回す前。§110）

#: 実験136 と同じもの（事象・決める時点・マス・格子・前向きの期間・判定1〜3 の線）
STEPS, AHEAD, DROPS, CELLS, POST = E.STEPS, E.AHEAD, E.DROPS, E.CELLS, E.POST
NUS, LAM, ETA = E.NUS, E.LAM, E.ETA
MIN_PAST, Z, Z_CELLS, TOL, KEY = E.MIN_PAST, E.Z, E.Z_CELLS, E.TOL, E.KEY
#: 形（到達後 k 本目の幅の倍率）の取りうる範囲。外れたら収めて、件数を出す
SHAPE_RANGE: Tuple[float, float] = (0.2, 5.0)
#: 荒さの傾き β の取りうる範囲（β = 0 なら到達後の幅は ŝ に比例、−1 なら ŝ に依らない）
BETA: Tuple[float, float] = (-1.5, 1.5)
#: 下落確率を足すとき、まとめた行のどれでも重みがこれに満たない格子の点は足さない（落とす重みは 4e-6 より小さい）
WEIGHT_FLOOR = 1e-9
#: 事前分布の5つの数（μλ, σλ, α, β, ση）の出発点
THETA0: Tuple[float, float, float, float, float] = (E.THETA0[0], E.THETA0[1], E.THETA0[2], 0.0, E.THETA0[3])
#: 判定4（組ごとにも当たるか）: 予測の確率で分ける組の数・線の候補・決めた線
#: （線は、線の確かめ（--ruler 48。作りものの世界）で「合っている型が偶然で外れる回数が、2つの世界のどちらでも 48回のうち
#:   2回以下になる一番狭い線」に決めた。判定4 は 2.5SE で 12回・3回、3SE で 2回・1回。§110）
GROUPS = 3
GROUP_LINES: Tuple[float, ...] = (2.5, 3.0, 3.5, 4.0)
Z_GROUP = 3.0
#: 開きの傾き（参考）の読み方の線: 傾きが 1 からこの倍数の SE を超えて離れた時点があれば「開きは合っていない」と書く
#: （同じ決め方。2.5SE で 1回・1回）
Z_SPREAD = 2.5
#: 物差しの確かめ・テストで使う、実データに近い作りものの世界の数（実験136 の結果から。§109-1）
WORLD = {"mu_lam": -0.04, "sd_lam": 0.08, "mu_eta": 0.55, "sd_eta": 0.47, "s_median": 0.0128, "sd_log_s": 0.48}
WORLD_SHAPE: Tuple[float, float, float] = (0.948, 0.346, 5.0)      # a + b × exp(−k ÷ c)
WORLD_BETA = -0.35


@dataclass(frozen=True)
class Variant:
    """直しの組み合わせ。shape = 形の入れ方（flat = 入れない・smooth = なめらかな式・bybar = 本数ごとの値のまま）。"""
    key: str
    ja: str
    shape: str
    slope: bool        # ② 幅の事前分布を、到達前の荒さ ŝ に合わせて変える
    fix: bool          # ③ 位置（向き）を足から学ばない
    judged: bool       # 判定する型か（そうでなければ参考）
    normal_only: bool = False


VARIANTS: Tuple[Variant, ...] = (
    Variant("flat", "実験136 の型（直しなし）", "flat", False, False, False),
    Variant("shape", "① 形", "smooth", False, False, True),
    Variant("shape_s", "①＋② 形・荒さ", "smooth", True, False, True),
    Variant("shape_s_fix", "①＋②＋③ 形・荒さ・向き", "smooth", True, True, True),
    Variant("s", "② 荒さだけ", "flat", True, False, False),
    Variant("fix", "③ 向きだけ", "flat", False, True, False),
    Variant("bybar", "① 形（本数ごとの値のまま）", "bybar", False, False, False, True),
)
VARIANT = {v.key: v for v in VARIANTS}
#: ③ の位置を借りる先（同じ形・同じ荒さの扱いで、位置を足から学ぶ型）
FIX_SOURCE = {"shape_s_fix": "shape_s", "fix": "flat"}
FAMILIES: Tuple[str, ...] = ("t", "normal")
FAMILY_JA = {"t": "t 分布", "normal": "正規"}
JUDGED: Tuple[str, ...] = tuple(v.key for v in VARIANTS if v.judged)
#: 判定3（持ち続けるかの判断の材料になるか）を読む型
HOLD_ARM: Tuple[str, str] = ("t", "shape_s_fix")

T0 = time.time()
log = E.log


def stamp(msg: str) -> None:
    E.stamp(msg)


def arm_name(family: str, key: str) -> str:
    return f"{FAMILY_JA[family]}・{VARIANT[key].ja}"


# --------------------------------------------------------------------------- 形（到達後 k 本目の幅の倍率）

def clip_shape(shape: np.ndarray) -> Tuple[np.ndarray, bool]:
    """形を SHAPE_RANGE に収めて、平均を 1 にそろえる。返すのは（形, 収めたか）。"""
    shape = np.asarray(shape, dtype=float)
    hit = bool((shape < SHAPE_RANGE[0]).any() or (shape > SHAPE_RANGE[1]).any() or not np.isfinite(shape).all())
    out = np.clip(np.nan_to_num(shape, nan=1.0, posinf=SHAPE_RANGE[1], neginf=SHAPE_RANGE[0]), *SHAPE_RANGE)
    return out / out.mean(), hit


def forward_shape(u_past: np.ndarray) -> Dict:
    """
    過去の事象の到達後の足（÷ ŝ）から決める形。bybar = k 本目の足の四分位の幅 ÷ 全部の本数での平均（実験136 の width_shape）、
    smooth = それを a + b × exp(−k ÷ c) でなめらかにしたもの（実験136 の smooth_shape）。どちらも平均は 1。
    """
    raw = E.width_shape(u_past)
    smooth, coef = E.smooth_shape(raw)
    smooth, hit_s = clip_shape(smooth)
    bybar, hit_b = clip_shape(raw)
    return {"flat": np.ones(len(raw)), "smooth": smooth, "bybar": bybar, "coef": coef, "clipped": hit_s or hit_b}


# --------------------------------------------------------------------------- 尤度・事前分布・事後分布

def loglik_shaped(u: np.ndarray, nu: float, shape: np.ndarray, lam: np.ndarray = LAM, eta: np.ndarray = ETA,
                  counts: Sequence[int] = (5, 10, POST), chunk: int = 1024) -> Dict[int, np.ndarray]:
    """
    k 本目の足の幅を e^η × shape[k] と置いたときの、行ごと・格子の点ごとの対数尤度（返す形は実験136 の loglik と同じ。
    shape が全部 1 なら同じ値）。c 本ぶんの値は、c + 1 本目より後の足にも形にも依らない。
    """
    u = np.asarray(u, dtype=np.float32)
    shape = np.asarray(shape, dtype=float)
    n = len(u)
    want = sorted({int(c) for c in counts if c > 0})
    if want and want[-1] > min(u.shape[1], len(shape)):
        raise ValueError(f"足・形が {min(u.shape[1], len(shape))}本ぶんしか無いのに {want[-1]}本ぶんを求めた")
    L, G = len(lam), len(eta)
    lam32, eta32, inv = lam.astype(np.float32), eta.astype(np.float32), np.exp(-eta).astype(np.float32)
    out = {c: np.empty((n, L * G), dtype=np.float32) for c in want}
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        acc = np.zeros((b - a, L, G), dtype=np.float32)
        for kk in range(want[-1] if want else 0):
            z = (u[a:b, kk, None] - lam32[None, :])[:, :, None] * (inv / np.float32(shape[kk]))[None, None, :]
            acc += E.log_pdf(z, nu) - np.float32(np.log(shape[kk]))
            if kk + 1 in out:
                out[kk + 1][a:b] = (acc - np.float32(kk + 1) * eta32[None, None, :]).reshape(b - a, L * G)
    return out


def eta_weights(eta: np.ndarray, mean: np.ndarray, sd: float) -> np.ndarray:
    """行ごとの平均 mean の正規(mean, sd²) が、η の格子のますに落とす重み（(行, len(eta))。両端のますは外側の全部を受ける）。"""
    edges = np.concatenate([[-np.inf], (eta[1:] + eta[:-1]) / 2.0, [np.inf]])
    w = np.diff(ndtr((edges[None, :] - np.asarray(mean, dtype=float)[:, None]) / sd), axis=1)
    return w / w.sum(axis=1, keepdims=True)


def point_weights(grid: np.ndarray, at: float) -> np.ndarray:
    """格子の上で、at を挟む2点に、平均が at になるように置いた重み（at が格子の外なら端の1点）。"""
    w = np.zeros(len(grid))
    if at <= grid[0]:
        w[0] = 1.0
    elif at >= grid[-1]:
        w[-1] = 1.0
    else:
        i = int(np.searchsorted(grid, at, side="right")) - 1
        t = (at - grid[i]) / (grid[i + 1] - grid[i])
        w[i], w[i + 1] = 1.0 - t, t
    return w


def eta_mean(theta: Sequence[float], x: np.ndarray) -> np.ndarray:
    """行ごとの、幅の対数 η の事前分布の平均（α + β × x。格子からはみ出さない範囲に収める）。"""
    return np.clip(theta[2] + theta[3] * np.asarray(x, dtype=float), *E.MU_ETA)


def prior_rows(theta: Sequence[float], x: np.ndarray, fix: bool = False, lam: np.ndarray = LAM,
               eta: np.ndarray = ETA) -> np.ndarray:
    """
    行ごとの事前分布の、格子の点ごとの重み（(行, 格子の点)）。theta = (μλ, σλ, α, β, ση)、x = ln ŝ − 過去の事象の平均。
    λ ~ 正規(μλ, σλ²)（fix なら μλ の1点）、η ~ 正規(α + β x, ση²)。PRIOR_EPS だけ一様な重みを混ぜる。
    """
    wl = point_weights(lam, theta[0]) if fix else E.cell_weights(lam, theta[0], theta[1])
    we = eta_weights(eta, eta_mean(theta, x), theta[4])
    core = (wl[None, :, None] * we[:, None, :]).reshape(len(we), -1)
    return (1.0 - E.PRIOR_EPS) * core + E.PRIOR_EPS / core.shape[1]


def posterior_rows(w: np.ndarray, ll: np.ndarray) -> np.ndarray:
    """行ごとの事前の重み w（(行, 格子の点)）と対数尤度 ll から、行ごとの事後の重み。"""
    a = np.exp((ll - ll.max(axis=1, keepdims=True)).astype(np.float64)) * w
    return a / a.sum(axis=1, keepdims=True)


def fit_prior_x(ll: np.ndarray, x: np.ndarray, slope: bool, lam_at: Optional[float] = None, lam: np.ndarray = LAM,
                eta: np.ndarray = ETA, init: Sequence[float] = THETA0, tol: float = E.EM_TOL,
                max_iter: int = E.EM_MAX) -> Tuple[np.ndarray, float, int]:
    """
    過去の事象の対数尤度 ll（(行, 格子の点)）と x（ln ŝ − 平均）から、事前分布の5つの数（μλ, σλ, α, β, ση）を
    周辺尤度の最大化で決める（EM 法。実験136 の fit_prior と同じ作りで、η の平均を行ごとに α + β x にできる）。
    slope が偽なら β = 0（η の平均は全部の行で同じ = 実験136 と同じ事前分布）。lam_at を渡すと、位置 λ はその1点に
    置いたまま動かさない（σλ = 0）。返すのは (5つの数, 1事象あたりの周辺対数尤度, 回した回数)。

    E: いまの事前分布での、事象ごとの事後分布（一様な混ぜものの持ち分は除く）。
    M: λ は事後分布の平均と散らばりを事象で平均する。η は事後分布の平均を x に当てた直線（重みつきの最小二乗）と、
       その直線のまわりの散らばり。
    """
    n = len(ll)
    L, G = len(lam), len(eta)
    x = np.asarray(x, dtype=float)
    top = ll.max(axis=1)
    At = np.ascontiguousarray(np.exp(ll - top[:, None]).reshape(n, L, G).transpose(0, 2, 1)).reshape(n * G, L)
    flat = At.sum(axis=1, dtype=np.float64).reshape(n, G).sum(axis=1) / (L * G)     # 一様な混ぜものの周辺尤度
    theta = np.array(init, dtype=float)
    if lam_at is not None:
        theta[0], theta[1] = float(lam_at), 0.0
    if not slope:
        theta[3] = 0.0
    wl_fixed = point_weights(lam, float(lam_at)) if lam_at is not None else None

    def parts(th):
        wl = wl_fixed if wl_fixed is not None else E.cell_weights(lam, th[0], th[1])
        we = eta_weights(eta, eta_mean(th, x), th[4])
        dl = lam - th[0]
        m = (At @ np.column_stack([wl, wl * dl, wl * dl ** 2]).astype(np.float32)).astype(np.float64).reshape(n, G, 3)
        me = m[:, :, 0] * we                                    # (行, η): 正規の分の、η の周辺
        core = me.sum(axis=1)
        return me, core, (m[:, :, 1] * we).sum(axis=1), (m[:, :, 2] * we).sum(axis=1), \
            (1.0 - E.PRIOR_EPS) * core + E.PRIOR_EPS * flat

    it = 0
    for it in range(1, max_iter + 1):
        me, core, d1, d2, tot = parts(theta)
        share = (1.0 - E.PRIOR_EPS) * core / tot                # 正規の分の持ち分
        safe = np.where(core > 0, core, 1.0)
        wsum = share.sum()
        new = theta.copy()
        if lam_at is None:
            shift = float((share * d1 / safe).sum() / wsum)     # いまの μλ から見た、事後分布の平均
            var_l = float((share * d2 / safe).sum() / wsum) - shift ** 2
            new[0] = np.clip(theta[0] + shift, *E.MU_LAM)
            new[1] = np.clip(np.sqrt(max(var_l, 0.0)), *E.SD_LAM)
        pe = me / safe[:, None]
        m1, m2 = pe @ eta, pe @ (eta ** 2)
        xb, mb = float((share * x).sum() / wsum), float((share * m1).sum() / wsum)
        beta = 0.0
        if slope:
            sxx = float((share * (x - xb) ** 2).sum())
            beta = float(np.clip((share * (x - xb) * (m1 - mb)).sum() / sxx, *BETA)) if sxx > 0 else 0.0
        new[2] = np.clip(mb - beta * xb, *E.MU_ETA)
        new[3] = beta
        mean = eta_mean(new, x)
        var_e = float((share * (m2 - 2.0 * mean * m1 + mean ** 2)).sum() / wsum)
        new[4] = np.clip(np.sqrt(max(var_e, 0.0)), *E.SD_ETA)
        step = float(np.abs(new - theta).max())
        theta = new
        if step < tol:
            break
    tot = parts(theta)[4]
    return theta, float((np.log(tot) + top).mean()), it


# --------------------------------------------------------------------------- 幅の違う足の和の分布と、下落確率

class ShapedSum:
    """
    標準の t_ν に重み w_1, …, w_a を掛けて足した和の分布関数。重みが全部 1 なら実験136 の表（SumCdf）をそのまま使う。
    ν = 1（コーシー）は幅が重みの和のコーシー、ν = inf（正規）は幅が重みの2乗の和の平方根の正規（どちらも式）。
    そのほかは、ν ごとに1度だけ引いた乱数に重みを掛けて足した表（±を重ねて左右対称にする。同じ種なら同じ表）。
    """

    def __init__(self, draws: int = E.MC_DRAWS, seed: int = E.MC_SEED, points: int = E.MC_POINTS, width: int = max(AHEAD)):
        self.flat = E.SumCdf(draws=draws, seed=seed, points=points)
        self.draws, self.seed, self.points, self.width = int(draws), int(seed), int(points), int(width)
        self._base: Dict[float, np.ndarray] = {}
        self._tab: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, z: np.ndarray, nu: float, w: np.ndarray) -> np.ndarray:
        w = np.asarray(w, dtype=float)
        if np.all(w == 1.0):
            return self.flat(z, nu, len(w))
        if nu == 1.0:
            return 0.5 + np.arctan(np.asarray(z) / w.sum()) / np.pi
        if np.isinf(nu):
            return ndtr(np.asarray(z) / np.sqrt((w ** 2).sum()))
        q, p = self.table(nu, w)
        return np.interp(z, q, p, left=0.0, right=1.0)

    def base(self, nu: float) -> np.ndarray:
        key = float(nu)
        if key not in self._base:
            rng = np.random.default_rng([self.seed, int(round(nu * 1000)), 137])
            out = np.empty((self.draws, self.width), dtype=np.float32)
            for a in range(0, self.draws, 100_000):
                b = min(self.draws, a + 100_000)
                out[a:b] = rng.standard_t(nu, size=(b - a, self.width))
            self._base[key] = out
        return self._base[key]

    def table(self, nu: float, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        w = np.asarray(w, dtype=float)
        if len(w) > self.width:
            raise ValueError(f"重みが {len(w)}本ぶんあるが、乱数は {self.width}本ぶんしか引いていない")
        key = (float(nu), tuple(np.round(w, 12)))
        if key not in self._tab:
            total = (self.base(nu)[:, :len(w)] @ w.astype(np.float32)).astype(np.float64)
            both = np.sort(np.concatenate([total, -total]))
            p = np.arange(self.points + 1) / self.points
            pos = p * (len(both) - 1)                      # 並べた値のあいだを直線でつないだ分位点
            lo = np.minimum(pos.astype(np.int64), len(both) - 2)
            self._tab[key] = (both[lo] + (pos - lo) * (both[lo + 1] - both[lo]), p)
        return self._tab[key]


def predict_w(post: np.ndarray, s: np.ndarray, nu: float, w: np.ndarray, drop: float, cdf: ShapedSum,
              lam_g: np.ndarray, scale_g: np.ndarray, chunk: int = 512, floor: float = WEIGHT_FLOOR) -> np.ndarray:
    """
    下落確率。post は行ごとの格子の重み（(行, 格子の点)）、s は行ごとの ŝ、w は予測する足の形（決める時点の次の足から）。
    P = Σ_格子 重み × F_{ν,w}((ln(1 − drop) ÷ ŝ − len(w) × λ) ÷ e^η)。F_{ν,w} は重み w を掛けた t_ν の和の分布。
    drop = 0 なら F の中身は ŝ に依らないので、格子の点ごとに1度だけ数える。そのほかは、まとめた行のどれでも重みが
    floor に満たない格子の点を足さない（落とす重みは 格子の点の数 × floor より小さい）。
    """
    s = np.asarray(s, dtype=float)
    w = np.asarray(w, dtype=float)
    shift = len(w) * lam_g
    if drop == 0.0:
        return np.asarray(post, dtype=float) @ cdf(-shift / scale_g, nu, w)
    c = float(np.log1p(-drop))
    out = np.empty(len(s))
    for a in range(0, len(s), chunk):
        b = min(len(s), a + chunk)
        p = post[a:b]
        keep = np.flatnonzero(p.max(axis=0) > floor)
        f = cdf((c / s[a:b, None] - shift[None, keep]) / scale_g[None, keep], nu, w)
        out[a:b] = (f * p[:, keep]).sum(axis=1)
    return out


# --------------------------------------------------------------------------- 前向きの当てはめ

def _keys(nu: float, variants: Sequence[str]) -> List[str]:
    return [k for k in variants if not VARIANT[k].normal_only or np.isinf(nu)]


def _fit_one(job) -> Dict:
    """
    自由度 ν を1つ決めて、期間ごとに形・事前分布を過去の事象だけで決め、測る事象の下落確率を出す。
    pred[直し][時点, マス, 行] = 足で更新した確率、noup = 同じ時点・同じ先の足で、事前分布のまま出した確率（更新なし）。
    """
    u, s, pairs, nu, lam, eta, draws, seed, variants, with_noup = job
    cdf = ShapedSum(draws=draws, seed=seed)
    lam_g, eta_g = E.grid_axes(lam, eta)
    scale_g = np.exp(eta_g)
    logs = np.log(s)
    post_n = u.shape[1]
    steps = tuple(j for j in STEPS if j > 0)
    keys = _keys(nu, variants)
    kinds = sorted({VARIANT[k].shape for k in keys})
    for k in keys:
        if VARIANT[k].fix and FIX_SOURCE[k] not in keys:
            raise ValueError(f"{k} には {FIX_SOURCE[k]} が要る")
    blank = lambda: np.full((len(STEPS), len(CELLS), len(s)), np.nan, dtype=np.float32)   # noqa: E731
    pred = {k: blank() for k in keys}
    noup = {k: blank() for k in keys}
    theta = {k: np.full((len(pairs), 5), np.nan) for k in keys}
    marg = {k: np.full(len(pairs), np.nan) for k in keys}
    iters = {k: np.zeros(len(pairs), dtype=np.int64) for k in keys}
    shapes: List[Dict] = []
    ll_flat = E.loglik(u, nu, lam, eta, counts=steps + (post_n,)) if "flat" in kinds else None
    for pi, (past, rows) in enumerate(pairs):
        x0 = float(logs[past].mean())
        x_past, x_rows = logs[past] - x0, logs[rows] - x0
        fs = forward_shape(u[past])
        shapes.append({"coef": fs["coef"], "clipped": fs["clipped"], "smooth": fs["smooth"], "bybar": fs["bybar"]})
        ll: Dict[str, Tuple[np.ndarray, Dict[int, np.ndarray]]] = {}
        for kind in kinds:
            if kind == "flat":
                ll[kind] = (ll_flat[post_n][past], {j: ll_flat[j][rows] for j in steps})
            else:
                ll[kind] = (loglik_shaped(u[past], nu, fs[kind], lam, eta, counts=(post_n,))[post_n],
                            loglik_shaped(u[rows], nu, fs[kind], lam, eta, counts=steps))
        for k in sorted(keys, key=lambda q: VARIANT[q].fix):                 # ③ は、位置を借りる先の後に回す
            v = VARIANT[k]
            form = fs[v.shape]
            ll_past, ll_rows = ll[v.shape]
            init = theta[k][pi - 1] if pi > 0 else np.array(THETA0)
            if k == "flat":                                # 実験136 の計算をそのまま呼ぶ（同じ数になる）
                th4, m, it = E.fit_prior(ll_past, lam, eta, init=(init[0], init[1], init[2], init[4]))
                theta[k][pi], marg[k][pi], iters[k][pi] = (th4[0], th4[1], th4[2], 0.0, th4[3]), m, it
                w1 = E.prior_weights(th4, lam, eta)
                for ji, j in enumerate(STEPS):
                    post = w1 if j == 0 else E.posterior(w1, ll_rows[j])
                    for ci, (a, drop) in enumerate(CELLS):
                        pred[k][ji, ci, rows] = E.predict(post, s[rows], nu, a, drop, cdf.flat, lam_g, scale_g)
                        noup[k][ji, ci, rows] = pred[k][0, ci, rows]
                continue
            lam_at = float(theta[FIX_SOURCE[k]][pi][0]) if v.fix else None
            th, m, it = fit_prior_x(ll_past, x_past, v.slope, lam_at, lam, eta, init=init)
            theta[k][pi], marg[k][pi], iters[k][pi] = th, m, it
            w = prior_rows(th, x_rows, v.fix, lam, eta)
            for ji, j in enumerate(STEPS):
                post = w if j == 0 else posterior_rows(w, ll_rows[j])
                for ci, (a, drop) in enumerate(CELLS):
                    pred[k][ji, ci, rows] = predict_w(post, s[rows], nu, form[j:j + a], drop, cdf, lam_g, scale_g)
                    if not with_noup:
                        continue
                    if j == 0:
                        noup[k][ji, ci, rows] = pred[k][ji, ci, rows]
                    elif v.shape == "flat":                # 形が無ければ、更新なしの確率は到達日のものと同じ
                        noup[k][ji, ci, rows] = pred[k][0, ci, rows]
                    else:
                        noup[k][ji, ci, rows] = predict_w(w, s[rows], nu, form[j:j + a], drop, cdf, lam_g, scale_g)
    return {"nu": nu, "pred": pred, "noup": noup, "theta": theta, "marg": marg, "iters": iters, "shapes": shapes}


def run_models(ev: E.Events, plan: List[Dict], nus: Sequence[float] = NUS, lam: np.ndarray = LAM, eta: np.ndarray = ETA,
               workers: int = 1, draws: int = E.MC_DRAWS, seed: int = E.MC_SEED,
               variants: Sequence[str] = tuple(VARIANT), note: Callable[[str], None] = E._quiet,
               with_noup: bool = True) -> Dict:
    """
    自由度ごと・直しごとの下落確率。pred[直し][ν, 時点, マス, 行]・noup（更新なし。with_noup が偽なら数えない）・
    marg[直し][ν, 期間]（過去の事象の周辺対数尤度。1事象あたり）・theta[直し][ν, 期間, 5]・shapes[期間]（その期間に
    使った形。ν に依らない）。形・事前分布は期間ごとに過去の事象だけで決める。
    """
    u = ev.u
    pairs = [(sp["past"], sp["eval"]) for sp in plan]
    jobs = [(u, ev.s, pairs, float(nu), lam, eta, draws, seed, tuple(variants), with_noup) for nu in nus]
    outs = []
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            for o in ex.map(_fit_one, jobs):
                outs.append(o)
                note(f"自由度 {E.nu_name(o['nu'])}: 形と事前分布を {len(plan)}期間ぶん決めた")
    else:
        for job in jobs:
            outs.append(_fit_one(job))
            note(f"自由度 {E.nu_name(job[3])}: 形と事前分布を {len(plan)}期間ぶん決めた")
    nus_f = [float(v) for v in nus]
    res: Dict = {"nus": nus_f, "shapes": outs[0]["shapes"], "pred": {}, "noup": {}, "marg": {}, "theta": {}, "iters": {},
                 "nu_of": {}}
    for k in variants:
        have = [i for i, o in enumerate(outs) if k in o["pred"]]
        if not have:
            continue
        res["nu_of"][k] = [nus_f[i] for i in have]
        for name in ("pred", "noup", "marg", "theta", "iters"):
            res[name][k] = np.stack([outs[i][name][k] for i in have])
    return res


def arm_preds(models: Dict, plan: List[Dict]) -> Tuple[Dict[Tuple[str, str], Dict[str, np.ndarray]], Dict[str, List[float]]]:
    """
    型（族 × 直し）ごとの下落確率。正規 = ν ∞。t 分布 = その直しで、過去の事象の周辺尤度が一番高い ν（期間ごと）。
    返すのは（{(族, 直し): {"pred", "noup"}}, {直し: t 分布が期間ごとに選んだ ν}）。
    """
    arms: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    picked: Dict[str, List[float]] = {}
    for k, nus in models["nu_of"].items():
        inf = [i for i, v in enumerate(nus) if np.isinf(v)]
        if inf:
            arms[("normal", k)] = {"pred": models["pred"][k][inf[0]], "noup": models["noup"][k][inf[0]]}
        if VARIANT[k].normal_only:
            continue
        best = models["marg"][k].argmax(axis=0)
        out = {name: np.full(models[name][k].shape[1:], np.nan, dtype=models[name][k].dtype) for name in ("pred", "noup")}
        for pi, sp in enumerate(plan):
            for name in out:
                out[name][:, :, sp["eval"]] = models[name][k][best[pi]][:, :, sp["eval"]]
        arms[("t", k)] = out
        picked[k] = [nus[i] for i in best]
    return arms, picked


# --------------------------------------------------------------------------- 物差しと判定

def group_cells(p: np.ndarray, y: np.ndarray, month: np.ndarray, groups: int = GROUPS) -> List[Dict]:
    """
    予測の確率 p で groups 個の組に分けたとき（区切りは渡した行の p の等分）の、組ごとの予測の平均・実際の頻度・
    差（月でまとめた標準誤差つき）。tier 0 が確率の一番低い組。
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    cut = np.quantile(p, np.linspace(0, 1, groups + 1)[1:-1])
    tier = np.searchsorted(cut, p, side="left")
    out = []
    for t in range(groups):
        m = tier == t
        if not m.any():
            continue
        gap, se = E.clustered_mean(p[m] - y[m], month[m])
        out.append({"tier": t, "n": int(m.sum()), "pred": float(p[m].mean()), "freq": float(y[m].mean()),
                    "gap": gap, "gap_se": se})
    return out


def group_bad(cells: Sequence[Dict], z: float) -> int:
    """組ごとの差が max(z × SE, TOL) を超える組の数。"""
    return int(sum(abs(c["gap"]) > max(z * c["gap_se"], TOL) for c in cells))


def judge_groups(cells: Sequence[Dict]) -> Dict:
    """判定4: 全部の組で、予測の平均 − 実際の頻度 が max(Z_GROUP × SE, TOL) 以内のときだけ「組ごとにも当たる」。"""
    for c in cells:
        c["tol"] = max(Z_GROUP * c["gap_se"], TOL)
        c["ok"] = bool(abs(c["gap"]) <= c["tol"])
    bad = sum(not c["ok"] for c in cells)
    return {"ok": bad == 0, "n_cells": len(cells), "bad": int(bad),
            "worst_gap": float(max(abs(c["gap"]) for c in cells)),
            "bad_at": {f"{z:g}": group_bad(cells, z) for z in GROUP_LINES}}


def calib_slope(p: np.ndarray, y: np.ndarray, month: np.ndarray, clip: float = 1e-6) -> Dict:
    """
    開きの合い方（参考）。結果 y を「切片 + 傾き × logit(p)」のロジスティック回帰に当てたときの傾きと、月でまとめた標準誤差。
    1 なら予測の開きと実際の開きが合う。1 より小さければ、予測のほうが開きすぎている。
    """
    p = np.clip(np.asarray(p, dtype=float), clip, 1.0 - clip)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones(len(p)), np.log(p / (1.0 - p))])
    b = np.array([0.0, 1.0])
    for _ in range(50):
        q = 1.0 / (1.0 + np.exp(-(X @ b)))
        H = X.T @ (X * (q * (1.0 - q))[:, None])
        step = np.linalg.solve(H, X.T @ (y - q))
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    q = 1.0 / (1.0 + np.exp(-(X @ b)))
    bread = np.linalg.inv(X.T @ (X * (q * (1.0 - q))[:, None]))
    score = X * (y - q)[:, None]
    g = np.zeros((int(np.unique(month).size), 2))
    np.add.at(g, np.unique(month, return_inverse=True)[1], score)
    cov = bread @ (g.T @ g) @ bread
    return {"slope": float(b[1]), "se": float(np.sqrt(max(cov[1, 1], 0.0)))}


def judge_arm(pred: np.ndarray, noup: np.ndarray, Y: np.ndarray, R: np.ndarray, base: np.ndarray, rows: np.ndarray,
              mo: np.ndarray) -> Dict:
    """1つの型の判定1（27マス）・判定4（組ごと）・判定2（更新は効くか）と、参考の数（決める時点ごとのずれ・AUC・開き・判定3 の形）。"""
    cells = []
    for ji, j in enumerate(STEPS):
        for ci, (a, x) in enumerate(CELLS):
            st = E.cell_stats(pred[ji, ci, rows], Y[ji, ci, rows], base[ji, ci, rows], mo)
            st.update(step=j, ahead=a, drop=x)
            cells.append(st)
    fit = {"cells": cells, **E.judge_fit(cells), "bad_at": E.bad_by_line(cells)}
    ki, ni = CELLS.index(KEY), AHEAD.index(KEY[0])
    gcells, slopes, hold = [], {}, {}
    for ji, j in enumerate(STEPS):
        p = pred[ji, ki, rows].astype(float)
        for c in group_cells(p, Y[ji, ki, rows], mo):
            c["step"] = j
            gcells.append(c)
        slopes[j] = calib_slope(p, Y[ji, ki, rows], mo)
        lo, hi = np.quantile(p, [1.0 / 3.0, 2.0 / 3.0])
        tier = np.where(p <= lo, 0, np.where(p > hi, 2, 1))
        h = E.judge_hold(tier, Y[ji, ki, rows], R[ji, ni, rows], mo)
        h["tiers"] = [E.hold_table(R[ji][:, rows[tier == t]], mo[tier == t]) for t in (0, 1, 2)]
        hold[j] = h
    group = {"cells": gcells, **judge_groups(gcells)}
    eff = {j: E.update_effect(pred[ji][:, rows], noup[ji][:, rows], Y[ji][:, rows], mo)
           for ji, j in enumerate(STEPS) if j > 0}
    by_step = {}
    for j in STEPS:
        mine = [c for c in cells if c["step"] == j and c["drop"] > 0]
        g = np.array([c["gap"] for c in mine])
        by_step[j] = {"min": float(g.min()), "max": float(g.max()), "mean": float(g.mean()),
                      "auc": float(np.mean([c["auc"] for c in mine]))}
    return {"fit": fit, "group": group, "hit": bool(fit["ok"] and group["ok"]), "update": {"effects": eff, **E.judge_update(eff)},
            "by_step": by_step, "slope": slopes, "hold": hold,
            "reliability": {j: E.reliability(pred[ji, ki, rows], Y[ji, ki, rows]) for ji, j in enumerate(STEPS)}}


# --------------------------------------------------------------------------- 先に決めた読み方（§110）と、参考の表

def level_reading(t_hit: bool, normal_hit: bool) -> str:
    """段（直しの組み合わせ）ごとの読み方: t 分布・正規の両方が当たる →「当たる」、片方だけ →「片方の族だけ（線の近く）」。"""
    if t_hit and normal_hit:
        return "当たる"
    if t_hit or normal_hit:
        return "片方の族だけ（線の近く）"
    return "当たらない"


def hold_reading(hold: Dict[int, Dict]) -> str:
    """
    判定3 の全体の読み方: 更新後の時点（5本後・10本後）の全部で a と b がそろったときだけ「材料になる」。
    そろった時点が一部だけなら「片方の時点だけ」。到達日は数えない（実験136 の判定3 とほぼ同じ問いの確かめ直し）。
    """
    both = [bool(h["a"] and h["b"]) for j, h in hold.items() if int(j) > 0]
    if both and all(both):
        return "材料になる"
    if any(both):
        return "片方の時点だけ（3回見ているので、偶然の見込みがある）"
    return "材料にならない"


def spread_off(slopes: Dict[int, Dict]) -> List[int]:
    """開きの傾き（参考）が 1 から Z_SPREAD × SE を超えて離れている時点。"""
    return [int(j) for j, s in slopes.items() if np.isfinite(s["se"]) and abs(s["slope"] - 1.0) > Z_SPREAD * s["se"]]


def period_cells(p: np.ndarray, y: np.ndarray, b: np.ndarray, plan: List[Dict]) -> List[Dict]:
    """期間ごとの件数・予測の平均・実際の頻度・基準（参考。時期による動きを見る）。p・y・b は、事象の行に沿った1マスぶん。"""
    return [{"period": sp["period"], "n": int(len(sp["eval"])), "pred": float(np.mean(p[sp["eval"]])),
             "freq": float(np.mean(y[sp["eval"]])), "base": float(np.mean(b[sp["eval"]]))} for sp in plan]


# --------------------------------------------------------------------------- 一通り

def run(ev: E.Events, plan: Optional[List[Dict]] = None, nus: Sequence[float] = NUS, lam: np.ndarray = LAM,
        eta: np.ndarray = ETA, workers: int = 1, draws: int = E.MC_DRAWS, seed: int = E.MC_SEED,
        variants: Sequence[str] = tuple(VARIANT), note: Callable[[str], None] = E._quiet) -> Dict:
    """事象の表から、型ごとの判定と参考の集計を作る（集計だけを返す。銘柄・日付ごとの値は入れない）。"""
    plan = E.forward_plan(ev) if plan is None else plan
    if not plan:
        raise SystemExit("前向きに測れる期間が無い（過去の事象が足りない）")
    month = E.months(ev.tau)
    Y, R = E.outcomes(ev)
    rows = np.sort(np.concatenate([sp["eval"] for sp in plan]))
    mo = month[rows]
    models = run_models(ev, plan, nus, lam, eta, workers, draws, seed, variants, note)
    arms, picked = arm_preds(models, plan)
    base = E.base_rates(Y, plan)
    res: Dict = {
        "n_events": len(ev), "n_eval": int(len(rows)),
        "plan": [{"period": sp["period"], "past": int(len(sp["past"])), "eval": int(len(sp["eval"]))} for sp in plan],
        "settings": {"steps": list(STEPS), "ahead": list(AHEAD), "drops": list(DROPS), "post": POST,
                     "nus": [float(v) for v in nus], "lam": [float(lam[0]), float(lam[-1]), len(lam)],
                     "eta": [float(eta[0]), float(eta[-1]), len(eta)], "min_past": MIN_PAST, "z": Z, "z_cells": Z_CELLS,
                     "z_group": Z_GROUP, "z_spread": Z_SPREAD, "groups": GROUPS, "tol": TOL, "key": list(KEY), "draws": draws, "seed": seed,
                     "shape_range": list(SHAPE_RANGE), "beta": list(BETA)},
        "arms": {}, "picked_nu": {k: [float(v) for v in vs] for k, vs in picked.items()},
    }
    ki = CELLS.index(KEY)
    for (family, k), a in arms.items():
        out = judge_arm(a["pred"], a["noup"], Y, R, base, rows, mo)
        out.update(family=family, variant=k, judged=VARIANT[k].judged, name=arm_name(family, k))
        out["by_period"] = {j: period_cells(a["pred"][ji, ki], Y[ji, ki], base[ji, ki], plan) for ji, j in enumerate(STEPS)}
        res["arms"][f"{family}:{k}"] = out
    res["levels"] = {}
    for k in JUDGED:
        hits = {f: res["arms"][f"{f}:{k}"]["hit"] for f in FAMILIES if f"{f}:{k}" in res["arms"]}
        if len(hits) == len(FAMILIES):
            res["levels"][k] = {**hits, "reading": level_reading(hits["t"], hits["normal"])}
    hold_key = f"{HOLD_ARM[0]}:{HOLD_ARM[1]}"
    if hold_key in res["arms"]:
        res["hold"] = {"arm": hold_key, "reading": hold_reading(res["arms"][hold_key]["hold"])}
    res["shape"] = [{"period": sp["period"], **{c: float(sh["coef"][c]) for c in ("a", "b", "c")},
                     "clipped": bool(sh["clipped"]),
                     "at": {str(i): float(sh["smooth"][i - 1]) for i in (1, 2, 3, 5, 10, 20, 30) if i <= len(sh["smooth"])}}
                    for sp, sh in zip(plan, models["shapes"])]
    res["theta"] = {}
    for k, nus_k in models["nu_of"].items():
        inf = [i for i, v in enumerate(nus_k) if np.isinf(v)]
        pick = {}
        if not VARIANT[k].normal_only:
            pick["t"] = models["marg"][k].argmax(axis=0)
        if inf:
            pick["normal"] = np.full(len(plan), inf[0])
        for family, vi in pick.items():
            th = models["theta"][k][vi, np.arange(len(plan))]
            res["theta"][f"{family}:{k}"] = {"last": [float(v) for v in th[-1]],
                                             "beta": [float(v) for v in th[:, 3]],
                                             "mu_lam": [float(v) for v in th[:, 0]],
                                             "em_max": int(models["iters"][k][vi, np.arange(len(plan))].max())}
    res["by_nu"] = {k: [{"nu": nu, "marg": float(models["marg"][k][vi].mean())} for vi, nu in enumerate(models["nu_of"][k])]
                    for k in models["nu_of"] if not VARIANT[k].normal_only}
    return res


# --------------------------------------------------------------------------- 表示

def _step(j: int) -> str:
    return E._step_name(j)


def _tier_name(t: int) -> str:
    return ("低い", "中の", "高い")[t] if GROUPS == 3 else str(t)


def report(res: Dict) -> None:
    """集計の表示（集計だけ。銘柄・日付ごとの値は出さない）。"""
    arms = res["arms"]
    log(f"\n■ 前向きに測った事象 {res['n_eval']:,}件（{len(res['plan'])}期間。事象の全部は {res['n_events']:,}件）")
    log("\n■ 判定（型 = 族 × 直し。判定する型は ①・①＋②・①＋②＋③ の3段 × t 分布・正規）")
    log("  型 | 判定1 外れたマス（① ずれ・② Brier）・一番大きなずれ | 判定4 外れた組・一番大きなずれ | 当たるか | 判定2 更新")
    order = [f"{f}:{k}" for k in [v.key for v in VARIANTS] for f in FAMILIES if f"{f}:{k}" in arms]
    for name in order:
        log("  " + arm_line(arms[name]))
    if res.get("levels"):
        log("\n■ 段ごとの読み方（先に決めた。t 分布・正規の両方が当たる →「当たる」、片方だけ →「片方の族だけ（線の近く）」）")
        for k, lv in res["levels"].items():
            log(f"  {VARIANT[k].ja}: t 分布 {'当たる' if lv['t'] else '当たらない'}・正規 {'当たる' if lv['normal'] else '当たらない'}"
                f" → {lv['reading']}")
    log("\n■ 決める時点ごとの「予測の平均 − 実際の頻度」（下落の線が 5%・10% の 6マスの最小〜最大（平均））と AUC")
    for name in order:
        a = arms[name]
        log(f"  {a['name']}: " + " / ".join(
            f"{_step(j)} {b['min'] * 100:+.1f}〜{b['max'] * 100:+.1f}pt（{b['mean'] * 100:+.2f}）AUC {b['auc']:.3f}"
            for j, b in a["by_step"].items()))
    log("\n■ 判定1 のマスごと（判定する型。予測の平均 − 実際の頻度。× = ① を外す・▲ = ② を外す）")
    judged = [n for n in order if arms[n]["judged"]]
    log("  決める時点・N本後・下落の線 | 実際の頻度・基準 | " + " | ".join(arms[n]["name"] for n in judged))
    for i, c in enumerate(arms[judged[0]]["fit"]["cells"] if judged else []):
        cols = []
        for n in judged:
            q = arms[n]["fit"]["cells"][i]
            cols.append(f"{q['pred'] * 100:.1f}%（{q['gap'] * 100:+.1f}pt）" + ("" if q["ok_gap"] else " ×")
                        + ("" if q["ok_brier"] else " ▲"))
        log(f"  {_step(c['step'])}・{c['ahead']}本・{E._drop_name(c['drop'])} | {c['freq'] * 100:.1f}%・{c['base'] * 100:.1f}% | "
            + " | ".join(cols))
    for n in judged:
        f = arms[n]["fit"]
        log(f"  {arms[n]['name']}: 線を変えたときの外れたマスの数 " + "・".join(f"{z}SE で {k}" for z, k in f["bad_at"].items())
            + f" / Brier の基準との差（27マスの平均。負なら基準より良い）{f['dbrier']:+.5f}")
    log(f"\n■ 判定4 の組ごと（10本後に 5%以上安い。予測の確率で {GROUPS}等分。予測の平均 → 実際の頻度（差・線 = max({Z_GROUP:g}SE, "
        f"{TOL * 100:g}pt））。× = 外れ）")
    for n in order:
        a = arms[n]
        log(f"  {a['name']}{'' if a['judged'] else '（参考）'}: " + " / ".join(
            f"{_step(c['step'])}の{_tier_name(c['tier'])}組 "
            f"{c['pred'] * 100:.1f}% → {c['freq'] * 100:.1f}%（{c['gap'] * 100:+.1f}pt・線 {c['tol'] * 100:.1f}pt）"
            + ("" if c["ok"] else " ×") for c in a["group"]["cells"]))
        off = spread_off(a["slope"])
        log("    線を変えたときの外れた組の数: " + "・".join(f"{z}SE で {k}" for z, k in a["group"]["bad_at"].items())
            + " / 開きの合い方（傾き。1 なら合う）: " + "・".join(
                f"{_step(j)} {s['slope']:.2f}（±{s['se']:.2f}）" for j, s in a["slope"].items())
            + (" → 開きは合っていない（" + "・".join(_step(j) for j in off) + f"。1 から {Z_SPREAD:g}SE を超えて離れる）" if off else ""))
    key = res.get("hold", {}).get("arm")
    if key in arms:
        log(f"\n■ 判定3 持ち続けるかの判断の材料になるか（{arms[key]['name']} の下落確率で3等分。上 = 確率が高い組）")
        for j, h in arms[key]["hold"].items():
            fa, fb = h["freq"], h["mean"]
            log(f"  {_step(j)}: a 下落の頻度 上 {fa['m1'] * 100:.1f}%・下 {fa['m0'] * 100:.1f}%（差 {fa['diff'] * 100:+.1f}pt・SE "
                f"{fa['se'] * 100:.1f}）{E._mark(h['a'])} / b 10本後までの平均 上 {fb['m1'] * 100:+.2f}%・下 {fb['m0'] * 100:+.2f}%"
                f"（差 {fb['diff'] * 100:+.2f}pt・SE {fb['se'] * 100:.2f}）{E._mark(h['b'])} → {h['reading']}")
        log(f"  → 全体の読み方（5本後と 10本後の両方で a と b がそろったときだけ「材料になる」）: {res['hold']['reading']}")
        log("  組ごとの、持ち続けたときの値動き（決める時点の終値から N本後まで。参考）")
        for j, h in arms[key]["hold"].items():
            for t, rows in zip(("下", "中", "上"), h["tiers"]):
                for r in rows:
                    if "median" not in r:
                        continue
                    log(f"    {_step(j)}・{t}・{r['ahead']}本: {r['n']:,}件 平均 {r['mean'] * 100:+.2f}%（±{r['se'] * 100:.2f}）"
                        f"・中央値 {r['median'] * 100:+.2f}%・+5%以上 {r['up5'] * 100:.1f}%・+10%以上 {r['up10'] * 100:.1f}%"
                        f"・安い {r['d0'] * 100:.1f}%・5%以上安い {r['d5'] * 100:.1f}%・10%以上安い {r['d10'] * 100:.1f}%")
    log("\n■ 予測の確率で5つに分けたときの「予測の平均 → 実際の頻度」（10本後に 5%以上安い。判定する型。参考）")
    for n in judged:
        for j, rel in arms[n]["reliability"].items():
            log(f"  {arms[n]['name']}・{_step(j)}: " + " / ".join(f"{q['pred'] * 100:.1f}% → {q['freq'] * 100:.1f}%" for q in rel))
    log("\n■ 期間ごとの「予測の平均 → 実際の頻度（基準）」（10本後に 5%以上安い。参考。時期による動き）")
    for n in [key, f"{HOLD_ARM[0]}:flat"]:
        if n not in arms:
            continue
        for j, cells in arms[n]["by_period"].items():
            log(f"  {arms[n]['name']}・{_step(j)}: " + " / ".join(
                f"{c['period']} {c['pred'] * 100:.1f}% → {c['freq'] * 100:.1f}%（{c['base'] * 100:.1f}%）" for c in cells))
    log("\n■ 形（期間ごとに過去の事象から決めた a + b × exp(−k ÷ c)。平均を 1 にそろえた後の値）")
    for s in res["shape"]:
        log(f"  {s['period']}: a {s['a']:.3f}・b {s['b']:.3f}・c {s['c']:g} → " + "・".join(
            f"{k}本目 {v:.2f}" for k, v in s["at"].items()) + ("（範囲に収めた）" if s["clipped"] else ""))
    log("\n■ 事前分布（最後の期間。μλ・σλ・α・β・ση）と、荒さの傾き β・位置 μλ の期間ごとの最小〜最大")
    for name, th in res["theta"].items():
        f, k = name.split(":")
        b, m = th["beta"], th["mu_lam"]
        log(f"  {arm_name(f, k)}: " + "・".join(f"{v:+.3f}" for v in th["last"])
            + (f" / β {min(b):+.2f}〜{max(b):+.2f}" if VARIANT[k].slope else "") + f" / μλ {min(m):+.3f}〜{max(m):+.3f}"
            + f" / EM の回数は最大 {th['em_max']}" + ("（上限に届いた期間がある = 決め切れていない）" if th["em_max"] >= E.EM_MAX else ""))
    log("\n■ t 分布の型が期間ごとに選んだ自由度")
    for k, vs in res["picked_nu"].items():
        log(f"  {VARIANT[k].ja}: " + " ".join(E.nu_name(v) for v in vs))
    log("\n■ 自由度ごとの周辺対数尤度（過去の事象の 1事象あたり・期間の平均。大きいほど日足に合う。参考）")
    for k, rows in res["by_nu"].items():
        log(f"  {VARIANT[k].ja}: " + "・".join(f"{E.nu_name(r['nu'])} {r['marg']:.3f}" for r in rows))


# --------------------------------------------------------------------------- 物差しの確かめ（作りものの世界）

def world_shape(n: int = POST, coef: Sequence[float] = WORLD_SHAPE) -> np.ndarray:
    """作りものの世界の形（a + b × exp(−k ÷ c)。平均は 1）。"""
    k = np.arange(1, n + 1)
    d = coef[0] + coef[1] * np.exp(-k / coef[2])
    return d / d.mean()


def synth_events(n: int, nu: float, seed: int, shape: Optional[np.ndarray] = None, beta: float = 0.0, block: int = 0,
                 revert: float = 0.0, month_lam: float = 0.0, month_eta: float = 0.0, mu_lam: float = WORLD["mu_lam"],
                 sd_lam: float = WORLD["sd_lam"], mu_eta: float = WORLD["mu_eta"], sd_eta: float = WORLD["sd_eta"],
                 sd_log_s: float = WORLD["sd_log_s"], start: str = "2018-04-02", end: str = "2026-08-31") -> E.Events:
    """
    型の分かっている作りものの事象。到達後 k 本目の足は u_k = λ + e^{η_i} × shape[k] × （標準の t_ν）。
    η_i = mu_eta + beta × (ln ŝ_i − 平均) + 正規のぶれ（beta = 0 なら到達後の幅は ŝ に比例）。
    位置 λ は事象ごとに正規(mu_lam, sd_lam²) から1つ引く。block > 0 なら block 本ごとに引き直し（向きが続かない）、
    さらに revert > 0 なら、前のかたまりの足の平均が mu_lam より上に出たぶんの revert 倍だけ下げる（向きが逆に出る）。
    month_lam・month_eta > 0 なら、到達日が同じ月の事象の位置・幅の対数に、月ごとの共通のぶれ（正規）を足す
    （同じ月の事象が一緒に動く。型はこのぶれを知らない）。
    """
    rng = np.random.default_rng(seed)
    days = np.array(E.pd.bdate_range(start, end)).astype("datetime64[D]")
    at = np.sort(rng.integers(0, len(days), size=n))
    tau = days[at]
    s = np.maximum(np.exp(np.log(WORLD["s_median"]) + sd_log_s * rng.standard_normal(n)), E.SCALE_FLOOR)
    log_s = np.log(s)
    eta_i = mu_eta + beta * (log_s - log_s.mean()) + sd_eta * rng.standard_normal(n)
    lam_c = np.full(n, mu_lam)                               # 事象ごとの位置の中心（月ごとのぶれを足す前は全部同じ）
    if month_lam > 0 or month_eta > 0:
        _, inv = np.unique(E.months(tau), return_inverse=True)
        shock = np.random.default_rng([seed, 137]).standard_normal((2, int(inv.max()) + 1))
        lam_c = lam_c + month_lam * shock[0][inv]
        eta_i = eta_i + month_eta * shock[1][inv]
    d = np.ones(POST) if shape is None else np.asarray(shape, dtype=float)
    noise = rng.standard_normal((n, POST)) if np.isinf(nu) else rng.standard_t(nu, size=(n, POST))
    wide = np.exp(eta_i)[:, None] * d[None, :] * noise
    if block > 0:
        u = np.empty((n, POST))
        lam_b = lam_c + sd_lam * rng.standard_normal(n)
        for a in range(0, POST, block):
            b = min(POST, a + block)
            u[:, a:b] = lam_b[:, None] + wide[:, a:b]
            lam_b = lam_c + sd_lam * rng.standard_normal(n) - revert * (u[:, a:b].mean(axis=1) - lam_c)
    else:
        u = (lam_c + sd_lam * rng.standard_normal(n))[:, None] + wide
    with np.errstate(over="ignore"):
        path = np.exp(np.concatenate([np.zeros((n, 1)), np.cumsum(u * s[:, None], axis=1)], axis=1))
    path = np.clip(path, 1e-300, 1e300)
    k = rng.integers(1, E.HORIZON + 1, size=n)
    return E.Events(code=np.array([f"S{i % 500:04d}" for i in range(n)]),
                    base=np.busday_offset(tau, -k).astype("datetime64[ns]"), tau=tau.astype("datetime64[ns]"),
                    done=np.busday_offset(tau, POST).astype("datetime64[ns]"), pos=at * 1000 + np.arange(n), k=k, s=s,
                    path=path, over=np.full(n, 0.12), y=(rng.random(n) < 0.5).astype(float),
                    floored=np.zeros(n, dtype=bool))


#: 判定の出方の確かめに使う世界（どれも自由度 4。数は実験136 の結果に近づけてある）
WORLDS: Tuple[Tuple[str, Dict], ...] = (
    ("直しの要らない世界（実験136 の型どおり）", {}),
    ("形だけがある世界", {"shape": True}),
    ("形と荒さの傾きがある世界", {"shape": True, "beta": WORLD_BETA}),
    ("形・荒さの傾きに加えて、向きが逆に出る世界（弱い）", {"shape": True, "beta": WORLD_BETA, "block": 5, "revert": 0.1}),
    ("形・荒さの傾きに加えて、向きが逆に出る世界（強い）", {"shape": True, "beta": WORLD_BETA, "block": 5, "revert": 0.3}),
)
SELFCHECK_NUS: Tuple[float, ...] = (2.0, 4.0, 7.0, float("inf"))


def _world(kw: Dict) -> Dict:
    out = dict(kw)
    if out.get("shape") is True:
        out["shape"] = world_shape()
    return out


def arm_line(a: Dict) -> str:
    f, g, u = a["fit"], a["group"], a["update"]
    eff = "・".join(f"{j}本後 {e['diff'] / e['se'] if e['se'] else float('nan'):+.1f}SE" for j, e in u["effects"].items())
    return (f"{a['name']}{'' if a['judged'] else '（参考）'} | {f['bad']}/{f['n_cells']}（① {f['bad_gap']}・② {f['bad_brier']}）・"
            f"{f['worst_gap'] * 100:.1f}pt | {g['bad']}/{g['n_cells']}・{g['worst_gap'] * 100:.1f}pt | "
            f"{'当たる' if a['hit'] else '当たらない'} | {u['reading']}（{eff}）")


def selfcheck(workers: int, n: int = 5600, seed: int = 137, nus: Sequence[float] = SELFCHECK_NUS) -> Dict:
    """判定の出方の確かめ。型の分かっている世界で一式を回して、型ごとの判定を並べる（自由度の候補は少なくしてある）。"""
    out = {}
    for i, (name, kw) in enumerate(WORLDS):
        ev = synth_events(n, nu=4.0, seed=seed + i, **_world(kw))
        res = run(ev, nus=nus, workers=workers)
        out[name] = res
        log(f"\n■ {name}（事象 {len(ev):,}件・測る {res['n_eval']:,}件・{len(res['plan'])}期間）")
        log("  型 | 判定1 外れたマス（① ずれ・② Brier）・一番大きなずれ | 判定4 外れた組・一番大きなずれ | 当たるか | 判定2 更新")
        for key in [f"{f}:{v.key}" for v in VARIANTS for f in FAMILIES if f"{f}:{v.key}" in res["arms"]]:
            log("  " + arm_line(res["arms"][key]))
        log("  段ごとの読み方: " + " / ".join(f"{VARIANT[k].ja} → {lv['reading']}" for k, lv in res["levels"].items()))
        h = res["arms"][f"{HOLD_ARM[0]}:{HOLD_ARM[1]}"]["hold"]
        log("  判定3（" + arm_name(*HOLD_ARM) + "）: " + " / ".join(
            f"{_step(j)} {q['reading']}（a {E._mark(q['a'])}・b {E._mark(q['b'])}）" for j, q in h.items())
            + f" → 全体 {res['hold']['reading']}")
        for key in [f"{f}:{k}" for k in JUDGED for f in FAMILIES]:
            a = res["arms"][key]
            log(f"  {a['name']} の組ごと: " + " / ".join(
                f"{_step(c['step'])}の{_tier_name(c['tier'])}組 {c['pred'] * 100:.1f}% → {c['freq'] * 100:.1f}%（{c['gap'] * 100:+.1f}pt"
                f"・線 {c['tol'] * 100:.1f}pt）" + ("" if c["ok"] else " ×") for c in a["group"]["cells"]))
        last = res["shape"][-1]
        th = res["theta"]["t:shape_s"]
        log(f"  最後の期間の形: a {last['a']:.3f}・b {last['b']:.3f}・c {last['c']:g} / 荒さの傾き β（t 分布・①＋②）: "
            f"{min(th['beta']):+.2f}〜{max(th['beta']):+.2f} / t 分布が選んだ自由度（①＋②）: "
            + " ".join(E.nu_name(v) for v in res["picked_nu"]["shape_s"]))
        stamp(name)
    return out


def _ruler_one(job) -> Dict:
    """
    作りものの世界で1回。variants の型ごとに、判定1 の「ずれ ÷ SE」「Brier の差 ÷ SE」の一番大きな値と、
    判定4 の候補（3等分・5等分の組ごとの差 ÷ SE、開きの傾きのずれ ÷ SE）の一番大きな値を返す。
    """
    nu, seed, n, min_past, kw, variants, draws = job
    ev = synth_events(n, nu=nu, seed=seed, **kw)
    plan = E.forward_plan(ev, min_past)
    models = run_models(ev, plan, nus=(nu,), variants=variants, draws=draws, with_noup=False)
    Y, _ = E.outcomes(ev)
    base = E.base_rates(Y, plan)
    rows = np.sort(np.concatenate([sp["eval"] for sp in plan]))
    mo = E.months(ev.tau)[rows]
    ki = CELLS.index(KEY)
    drops_pos = [ci for ci, (_, x) in enumerate(CELLS) if x > 0]
    out: Dict = {"n_eval": int(len(rows))}
    for k in variants:
        pred = models["pred"][k][0]
        cells = [E.cell_stats(pred[ji, ci, rows], Y[ji, ci, rows], base[ji, ci, rows], mo)
                 for ji in range(len(STEPS)) for ci in range(len(CELLS))]
        over = [abs(c["gap"]) / c["gap_se"] for c in cells if abs(c["gap"]) > TOL]
        st = {"z_gap": float(max(over)) if over else 0.0,
              "z_brier": float(max(c["dbrier"] / c["dbrier_se"] for c in cells)),
              "max_gap": float(max(abs(c["gap"]) for c in cells))}
        for name, groups in (("g3", 3), ("g5", 5)):
            zs = []
            for ji in range(len(STEPS)):
                for c in group_cells(pred[ji, ki, rows], Y[ji, ki, rows], mo, groups):
                    if abs(c["gap"]) > TOL:
                        zs.append(abs(c["gap"]) / c["gap_se"] if c["gap_se"] > 0 else np.inf)
            st[name] = float(max(zs)) if zs else 0.0
        zs = []
        for ji in range(len(STEPS)):                      # 5%・10% の 6マスを事象ごとに平均した「予測 − 結果」を、組ごとに
            p_key = pred[ji, ki, rows].astype(float)
            resid = (pred[ji][drops_pos][:, rows].astype(float) - Y[ji][drops_pos][:, rows]).mean(axis=0)
            cut = np.quantile(p_key, [1.0 / 3.0, 2.0 / 3.0])
            tier = np.searchsorted(cut, p_key, side="left")
            for t in range(3):
                m = tier == t
                gap, se = E.clustered_mean(resid[m], mo[m])
                if abs(gap) > TOL:
                    zs.append(abs(gap) / se if se > 0 else np.inf)
        st["g3avg"] = float(max(zs)) if zs else 0.0
        sl = [calib_slope(pred[ji, ki, rows], Y[ji, ki, rows], mo) for ji in range(len(STEPS))]
        st["slope"] = float(max(abs(q["slope"] - 1.0) / q["se"] if q["se"] > 0 else np.inf for q in sl))
        st["slope_at"] = [float(q["slope"]) for q in sl]
        st["tiers"] = [[(c["pred"], c["freq"], c["gap"], c["gap_se"]) for c in group_cells(pred[ji, ki, rows], Y[ji, ki, rows], mo)]
                       for ji in range(len(STEPS))]
        out[k] = st
    return out


#: 線の確かめに使う世界。どちらも形と荒さの傾きがある（実データに近い）。2つ目は、同じ月の事象が一緒に動く
#: （月ごとのぶれの大きさは、半年ごとの下落の頻度の動く幅（最大 − 最小）が、実験136 の実データの約 22pt と同じくらいに
#:   なるように置いた。月でまとめた標準誤差は、事象を無関係と見たときの約 1.5倍になる）
RULER_WORLDS: Tuple[Tuple[str, Dict], ...] = (
    ("事象が互いに無関係な世界", {"shape": True, "beta": WORLD_BETA}),
    ("同じ月の事象が一緒に動く世界", {"shape": True, "beta": WORLD_BETA, "month_lam": 0.25, "month_eta": 0.25}),
)
#: 回す型（合っている型 = ①＋②、荒さの傾きを欠く型 = ①）
RULER_ARMS: Tuple[str, ...] = ("shape_s", "shape")
RULER_STATS: Tuple[Tuple[str, str], ...] = (("g3", "3等分の組（判定4）"), ("g5", "5等分の組"), ("g3avg", "3等分の組・6マスの平均"),
                                            ("slope", "開きの傾き"))


def ruler(reps: int, workers: int, n: int = 5600, min_past: int = MIN_PAST, seed: int = 2000, draws: int = 200_000,
          nu: float = 4.0, worlds: Sequence[Tuple[str, Dict]] = RULER_WORLDS) -> Dict:
    """
    物差しの確かめ（判定4 の線）。実データに近い作りものの世界を reps 回ずつ作り、合っている型（①＋②）と、荒さの傾きを
    欠く型（①）を本当の自由度で回す。合っている型が偶然で外れる回数と、欠く型が外れる回数（見つける力）を、線の候補ごとに
    数える。乱数の表は 20万回ぶん（本番は 100万回。作りものの世界の形で比べると、表の値の違いは最大 0.14pt）。
    """
    out: Dict = {}
    for wi, (world, kw) in enumerate(worlds):
        jobs = [(nu, seed + 1000 * wi + i, n, min_past, _world(kw), RULER_ARMS, draws) for i in range(reps)]
        rows = []
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for r in ex.map(_ruler_one, jobs):
                    rows.append(r)
                    if len(rows) % 8 == 0:
                        stamp(f"{world}: {len(rows)}/{reps}回")
        else:
            rows = [_ruler_one(j) for j in jobs]
        res: Dict = {"reps": reps, "n": n, "n_eval": int(np.median([r["n_eval"] for r in rows])), "arms": {}}
        log(f"\n■ {world}: 事象 {n:,}件（測る {res['n_eval']:,}件）× {reps}回")
        for k in RULER_ARMS:
            zg = np.array([r[k]["z_gap"] for r in rows])
            zb = np.array([r[k]["z_brier"] for r in rows])
            o: Dict = {"fit": {f"{z:g}": int(((zg > z) | (zb > z)).sum()) for z in E.RULER_LINES},
                       "max_gap_median": float(np.median([r[k]["max_gap"] for r in rows]))}
            for name, _ in RULER_STATS:
                v = np.array([r[k][name] for r in rows])
                o[name] = {f"{z:g}": int((v > z).sum()) for z in GROUP_LINES}
                o[name + "_both"] = {f"{z:g}": int(((v > z) | (zg > Z_CELLS) | (zb > Z_CELLS)).sum()) for z in GROUP_LINES}
            tiers = np.array([r[k]["tiers"] for r in rows])                  # 回 × 時点 × 組 × (予測, 頻度, 差, SE)
            o["tiers"] = {str(j): [{"pred": float(np.median(tiers[:, ji, t, 0])), "freq": float(np.median(tiers[:, ji, t, 1])),
                                    "gap": float(np.median(tiers[:, ji, t, 2])), "se": float(np.median(tiers[:, ji, t, 3]))}
                                   for t in range(tiers.shape[2])] for ji, j in enumerate(STEPS)}
            o["slope_median"] = [float(v) for v in np.median(np.array([r[k]["slope_at"] for r in rows]), axis=0)]
            res["arms"][k] = o
            log(f"  {VARIANT[k].ja}（{'合っている型' if k == RULER_ARMS[0] else '荒さの傾きを欠く型'}）")
            log("    判定1（27マス）で外れた回数: " + "・".join(f"{z}SE の線で {c}回" for z, c in o["fit"].items())
                + f"（一番大きなずれの中央値 {o['max_gap_median'] * 100:.1f}pt）")
            for name, ja in RULER_STATS:
                log(f"    {ja}で外れた回数: " + "・".join(f"{z}SE で {c}回" for z, c in o[name].items())
                    + " / 判定1 と合わせて: " + "・".join(f"{z}SE で {c}回" for z, c in o[name + "_both"].items()))
            for j in STEPS:
                log(f"    {_step(j)}の3つの組（予測 → 実際。回の中央値）: " + " / ".join(
                    f"{q['pred'] * 100:.1f}% → {q['freq'] * 100:.1f}%（{q['gap'] * 100:+.1f}pt・SE {q['se'] * 100:.1f}）"
                    for q in o["tiers"][str(j)]))
            log("    開きの傾き（回の中央値）: " + "・".join(f"{_step(j)} {v:.2f}" for j, v in zip(STEPS, o["slope_median"])))
        out[world] = res
        stamp(world)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="実験137: 実験136 の型を直すと、+10% 到達後の下落確率が前向きに当たるか")
    ap.add_argument("--data-dir", default=E.DATA_DIR)
    ap.add_argument("--check-only", action="store_true", help="候補と事象の件数だけ（到達後の値動きは集計しない）")
    ap.add_argument("--selfcheck", action="store_true", help="物差しの確かめ（判定の出方。作りものの世界。実データは読まない）")
    ap.add_argument("--ruler", type=int, default=0, metavar="N",
                    help="物差しの確かめ（判定4 の線）: 実データに近い作りものの世界を N 回作り、外れる回数を数える（実データは読まない）")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="自由度ごとの計算を分ける数")
    ap.add_argument("--out", default=None, help="集計の書き出し先（既定は data-dir の e137.json）")
    args = ap.parse_args(argv)
    out_path = args.out or os.path.join(args.data_dir, "e137.json")

    def write(res: Dict, suffix: str = "") -> None:
        path = os.path.splitext(out_path)[0] + suffix + ".json"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(E134._plain(res), fh, ensure_ascii=False, indent=1)
        stamp(f"集計を書いた: {path}")

    if args.ruler:
        log(f"\n■ 物差しの確かめ（判定4 の線）: 形と荒さの傾きがある作りものの世界を {args.ruler}回ずつ（実データは読まない）")
        write(ruler(args.ruler, args.workers), "_ruler")
        return 0
    if args.selfcheck:
        write(selfcheck(args.workers), "_selfcheck")
        return 0

    panel, cands, funnel = E.candidate_panel(args.data_dir)
    stamp(f"日足 {len(panel):,}行から候補 {len(cands):,}件を作り直した")
    match = E.oof_match(cands, args.data_dir)
    ev, counts = E.build_events(panel, cands)
    del panel
    plan = E.forward_plan(ev)
    E.report_population(funnel, match, counts, ev, plan, cands)
    if match is not None and (match["oof_only"] or match["mine_only"] or match["label_same"] != match["both"]):
        raise SystemExit("作り直した候補が本番の out-of-fold と合わない。先に原因を調べる")
    if args.check_only:
        log("\n  （確かめだけ。到達後の値動きは集計していない）")
        return 0
    res = run(ev, plan, workers=args.workers, note=stamp)
    res["population"] = {"funnel": funnel, "counts": counts}
    report(res)
    write(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
