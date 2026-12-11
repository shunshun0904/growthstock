#!/usr/bin/env python3
"""
実験138: 買った後、+10% の指値に届く前に含み益が +5〜8% になった場面で、「待つか・翌朝売るか」を、買ってからの日足の
ベイズ更新（下落期待値）で見分けられるか
（検証だけ。本番の売りのルール・買いの規則・モデル・画面は変えない）。

経緯（docs/MODEL_ADOPTION_RULES.md §110-2）
  実験136・137 は「+10% に届いた後」の下落確率を測った。運用者から、+10% に届けば指値で売れるので、使いたいのは
  「買った後、+10% に届くまで待つか、+5〜8% くらいの利益があるうちに売るか」の判断だ、という話があった（2026-12-10）。
  買ってからの日足を使って、下落の期待値を測れないか、という問い。到達後の型（実験137）の先の事象での確かめは見送った。

回す前に決めたこと（運用者の選択 2026-12-10、AskUserQuestion。§111）
  「使える」の線  型が「売る」とした場面で、売った損益 − 待った損益 の平均が、誤差の 2倍を超えて正。かつ、同じ数の場面を
                  でたらめに選んで売るより良い
  判定の対象      惜しい帯以上（規則の3本の百分位が全部 85 以上）。通った行（95 以上）と候補の全部は参考

台本を作る段で決めたこと（成績を見る前。運用者には聞いていない。§111 に同じことを書いた）

取引の約束（実験131・135 と同じ。research/live_track.py の forward と同じ数え方）
  選定日（0日目）の翌営業日（1日目）の寄りで買う。+10% の指値は毎日置き、高値が届いた日に +10% ちょうどで売れる。
  k日目（1〜19）の引けの後に、その日までの値だけで決め、売ると決めたら k+1 日目の寄りで売る（寄りが +10% を超えていたら
  +10%）。売らなければ 20日目の終値。損益は %。手数料・税・すべりは入れない

場面
  k日目（1〜19）の引けで、まだ指値に届いておらず、終値の含み益が +5% 以上 +8% 未満の（取引, 日）。1つの取引に何日もありうる
  参考の帯: +3〜5%・+8〜10%

型（実験137 で線に収まった「形＋荒さ」の型を、選定日の終値から後の日足に当てる。実験137 の関数をそのまま呼ぶ）
  選定日の終値から j 本目（j = 1〜20）の日足（終値の対数の差 ÷ ŝ）を u_j ~ t_ν(λ, e^η × d_j) と置く
    ŝ   選定日の終値までの 60本の日足の値動きの、四分位の幅 ÷ 2（40本に満たない取引は外す。下限 0.0025）
    d_j 形。期間ごとに、過去の取引の 20本だけから決める（j 本目の四分位の幅 ÷ 20本の平均 を a + b × exp(−j ÷ c) でなめらかに）
    事前分布  λ ~ 正規(μλ, σλ²)、η ~ 正規(α + β × x, ση²)、x = ln ŝ − 過去の取引の平均。5つの数は周辺尤度の最大化で決める
        向きの2つ（μλ・σλ）  過去の取引の全部から。周辺尤度を直接最大にする（実験137 の EM は、取引ごとの向きが日足では
                             ほとんど決まらないとき、σλ を大きく見積もる。作りものの世界で確かめた。fit_prior・§111）
        幅の3つ（α・β・ση）  過去の同じ対象の取引（その期間の過去の行の分布で付けた百分位が3本とも 85 以上）から、EM で。
                             向きは上の数を置いたまま。同じ対象の取引が 200件に満たない期間は、過去の取引の全部から
        理由: 取引ごとの向きは日足 20本ではほとんど決まらず、向きの事前分布には件数が要る。実験135 の記録では、1取引の
        平均は 惜しい帯以上 +0.64%・候補の全部 +0.74% で、差は誤差の中。幅は違うと分かっている（+10% に届いた割合が
        47.3% と 31.8%、大きな負けが 17.9% と 10.6%。惜しい帯以上は値動きが広い）
    自由度 ν  候補の中で、過去の取引の全部の周辺尤度が一番高いもの（期間ごと）。正規は ν = ∞
  場面（取引 i の k日目）の事後分布 = 事前分布 × 1〜k 本目の日足の尤度 × 「1〜k 日目の高値が、どの日も指値に届かなかった」
  確率（格子の上）。届かなかった確率は、下の高値の式から出す（終値を知った上での確率。幅の広い取引ほど、届かずにいる確率は
  低いので、掛けないと幅を広く見積もりすぎる）。「更新なし」は事前分布のまま（どちらも掛けない）
  先の値動き（k+1 〜 20日目）  事後分布から (λ, η) を引き、日ごとに「その日の荒さ」v_j = (ŝ e^η d_j)² ÷ w_j（w_j ~ χ²_ν ÷ ν。
    正規は 1）を引いて、終値の対数の差を 正規(ŝ λ, v_j) から引く（日ごとの値動きは t_ν になる）。その日の高値が指値に届く確率は、
    前日の終値と当日の終値をつなぐ道（ブラウン橋）の式 exp(−2 × (b − 前日) × (b − 当日) ÷ (κ v_j))（b = 指値の対数。
    当日の終値が指値以上なら 1）。κ = 「高値の伸び」の倍率。純粋な拡散なら 1 で、過去の取引の全部の日足から1つの数として決める
    （(高値 − 前日の終値) × (高値 − 当日の終値) ÷ 値動きの2乗 の中央値 ÷ 0.75。型のとおりなら中央値は 0.75 κ）
  型が出す数（場面ごと。乱数は場面をまたいで同じものを使う。±を対にして 4万本）
    届く確率        20日目までに指値に届く確率
    待つ損益        届けば +10%、届かなければ 20日目の終値の損益、の期待値
    下落期待値      今の含み益（k日目の終値）− 待つ損益。正なら「待つと、平均では今より減る」
    下がる分        待った損益が今の含み益を下回った分の期待値（下落期待値 = 下がる分 − 上がる分）
    損で終わる確率  届かずに、20日目の終値が買値を下回る確率
  「売る」  下落期待値が正の場面。取引は、最初に「売る」になった場面の翌朝に売る
  型の種類
    主（判定する）  t 分布・向きも幅も日足で更新する・事前分布は上のとおり
    参考            向きは固定（μλ の1点。幅だけ更新。実験137 の ③）／ 更新なし（事前分布のまま）／ 正規・更新あり／
                    事前分布を5つとも過去の取引の全部から決めた型 ／ 5つとも過去の同じ対象の取引から決めた型

判定（前向きの期間の、惜しい帯以上の取引の場面で。主の型）
  判定1「測れているか」  場面の全体と、3等分した組のそれぞれで。線は 4SE（線の確かめ（--ruler 24）の結果に、回す前に決めた
      決め方を当てた。型のとおりの作りものの世界で、4SE でも 48回のうち 2回は偶然で外れる。§111）
      a  届く確率: 予測の平均 − 実際の頻度 の絶対値が max(4SE, 2ポイント) 以内（組は届く確率で分ける）
      b  待つ損益: 予測の平均 − 実際の平均 の絶対値が 4SE 以内（組は下落期待値で分ける）
      c  下がる分: 予測の平均 − 実際の平均 の絶対値が 4SE 以内（組は下がる分の予測で分ける。実際の下がる分 = 待った損益が
         場面の含み益を下回った分。下回らなければ 0）
      d  届く確率の Brier が、基準（過去の同じ対象の取引の、同じ帯の場面で届いた割合）より 4SE を超えて悪くない
      12個のマスと d が全部そろえば「測れている」
  判定2「日足の更新は効くか」  届く確率の Brier の差（更新あり − 更新なし）が −2SE より下なら「効く」、+2SE より上なら「悪くなる」
  判定3「使えるか」（運用者の線）  場面のある取引ごとに、型が最初に「売る」とした場面の翌朝に売る
      a  売った取引が 30件以上ある（満たなければ「判定できない」）
      b  売った損益 − 待った損益 の平均が 2SE を超えて正
      c  でたらめに選んで売るより良い。次の2つの選び方（各 1万回）のどちらでも、型の平均以上になった回の割合 p が 0.025 以下
           場面の単位  期間ごとに、型が「売る」とした場面と同じ数の場面をでたらめに選び、取引は選ばれた最初の場面の翌朝に売る
           取引の単位  期間ごとに、型が売った取引と同じ数の取引をでたらめに選び、最初の場面の翌朝に売る
      a・b・c がそろえば「使える」。b だけなら「早く売ること自体の効き目で、型の見分けではない」。b を外せば「使えない」
  標準誤差は選定日の月でまとめる（場面は同じ取引の続いた日が多いので、場面の数では割らない）

先に決めた読み方
  - 結論は判定3 で書く。判定1 は「型の出す数（届く確率・待つ損益）を、そのまま下落期待値として読んでよいか」を決める
  - 型が全部の場面で「売る」なら、でたらめに選んでも同じ売り方になるので c は必ず外れる（型は場面を見分けていない）。
    全部で「待つ」なら「判定できない」。どちらも順位の読み（参考）を添える
  - 型が場面の 9割以上で「売る」と言うときは、「使える」と出ても、効き目のほとんどは「早く売ること」。型の見分けの分は
    「型で売った平均 − 一律に売った平均」で読む（線の確かめでは、型のとおりの世界でも、この上乗せは 0 の近くだった）
  - 型のとおりの作りものの世界でも「使える」は 48回のうち 0回だった。「使える」が出ないことは、型が間違っている証拠には
    ならない（型が正しくても、惜しい帯以上の件数では上乗せを見つけられない。§111 の見つける力）
  - 惜しい帯以上は件数が少ない。判定1 の線は広く、判定3 が見つけられるのは大きな差だけ（§111 の物差しの確かめ）。
    細かいずれは、件数の多い候補の全部（参考）で見る
  - 判定3 が「使える」でも、本番の売り方は変えない（検証だけ）

参考（判定に使わない）
  - 型を使わない数: 場面のある取引を「最初の場面の翌朝に一律に売る」と「待つ」の損益、届いた割合、損で終わった割合、
    大きな負け（−10% 以下）の割合。対象 3つ × 帯 3つ、最初の場面の日の帯ごと、期間ごと
  - 下落期待値の内訳（下がる分・上がる分）の、予測と実際
  - 見分けの読み: 場面を型の予測で3等分し、実際の値を「高い組 − 低い組」で比べる（届く確率 → 届いた割合、下がる分 →
    実際の下がる分。下がる分の予測で分けたときの、実際の上がる分と、差し引き（下がる分 − 上がる分）も並べる）。
    2SE を超えて正なら「見分けられる」と読む
  - 順位の読み: 最初の場面の下落期待値で取引を3等分し、組ごとの「売った損益 − 待った損益」を比べる（高い組 − 低い組）
  - 頻度の表の規則: 過去の取引の全部の場面を「日の帯 4 × 含み益の帯 2」に分け、売った損益 − 待った損益 の平均が 2SE を
    超えて正のマス（100場面以上）を「売る」とする規則。型と同じ判定3 を当てる
  - 参考の型（惜しい帯以上）。通った行は惜しい帯以上の一部なので、同じ予測で主の型と「更新なし」を読む。候補の全部は、
    事前分布を5つとも過去の取引の全部から決めた型（候補の全部にとっての「同じ対象」）の、更新ありと更新なし
  - 参考の帯（惜しい帯以上。主の型と「更新なし」）
  - 期間ごとの形・事前分布の数・自由度・κ、事後分布の向きと幅の散らばり

確かめ（本番の成績を見る前に回す。どれも、実際の取引の損益は集計しない）
  --check-only  取引・場面・前向きの期間・過去の同じ対象の取引の件数と、損益の表が実験135 と同じこと
  --selfcheck   物差しの確かめ（判定の出方）。型の分かっている作りものの世界で同じ一式を回す
  --ruler N     物差しの確かめ（線）。型のとおりの作りものの世界を N 回作り、判定1 が偶然で外れる回数（線の候補ごと）と、
                判定3 が偶然で「使える」になる回数を数える。世界の大きさは、惜しい帯以上の件数を実データに近づけたもの
  --power N     物差しの確かめ（見つける力）。同じ大きさの世界で、先を少し知っている合図を仕込み、判定3 が見つける割合を数える

読むときの注意（回す前から分かっていること）
  - 「待つ」と「売る」の平均の差は、その後の値動きの向きでほぼ決まる。実験136・137 では、日足から学べたのは幅で、向きは
    学べなかった。型が場面を見分けられない見込みが高い
  - 型の下落期待値の水準は、向きの事前分布（過去の取引の平均の向き）でほぼ決まる。値動きが酔歩（上がる分と下がる分が
    釣り合う）なら、幅がどれだけ広くても下落期待値は 0。型は対数の値動きの向きと幅を別々に置くので、幅が広い場面ほど
    損益の期待値は上に寄り、「待つ」寄りになる。これが実データで合うかは、判定1 b の組で確かめる
  - 早く売れば大きな負けは必ず減る（実験135）。だから判定は平均で見る
  - 型の「今売る損益」は k日目の終値の含み益と置く（型は翌朝の寄りを知らない）。実際の損益は翌朝の寄りで数える
  - 寄りが +10% を超えた日も +10% ちょうどで数える（本番の集計と同じ約束。実際の指値なら寄りの値で売れるので、待つ側に
    少し不利な数え方）

  python3 research/exp/e138_exit_before_reach.py --check-only
  python3 research/exp/e138_exit_before_reach.py --selfcheck
  python3 research/exp/e138_exit_before_reach.py --ruler 24
  python3 research/exp/e138_exit_before_reach.py --power 200
  python3 research/exp/e138_exit_before_reach.py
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
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e131_exit_rl as E131  # noqa: E402
import e134_cluster_candidates as E134  # noqa: E402
import e135_cluster_exit as E135  # noqa: E402
import e136_bayes_after_reach as E  # noqa: E402
import e137_shape_after_reach as E7  # noqa: E402
import live_track as LT  # noqa: E402

# --------------------------------------------------------------------------- 決めたこと
HOLD = E131.HOLD
PRE = E131.PRE
LIMIT = E131.LIMIT
#: 指値の対数（買値 = 0）
LOG_LIMIT = float(np.log1p(LIMIT / 100.0))
LOSS = E134.LOSS
#: 場面の帯（k日目の終値の含み益 %。下の端を含み、上の端を含まない）と、参考の帯
ZONE: Tuple[float, float] = (5.0, 8.0)
NEIGHBORS: Tuple[Tuple[float, float], ...] = ((3.0, 5.0), (8.0, 10.0))
#: 判定の対象と、参考の対象
JUDGED = E135.SET_NEAR
SETS: Tuple[str, ...] = (E135.SET_PASS, E135.SET_NEAR, E135.SET_ALL)

#: 型（実験136・137 と同じ格子・自由度の候補・ŝ の測り方）
LAM, ETA, NUS = E.LAM, E.ETA, E.NUS
SCALE_BARS, SCALE_MIN, SCALE_FLOOR = E.SCALE_BARS, E.SCALE_MIN, E.SCALE_FLOOR
#: 前向きの期間に要る過去の取引の数（実データでは実験134・135 の期間をそのまま使うので、効くのは作りものの世界だけ。
#: 実験134 の「過去の行が 3,000 以上」と同じ数）
MIN_PAST = E134.MIN_TRAIN_ROWS
#: 幅の事前分布を「過去の同じ対象の取引」から決めるのに要る件数（満たない期間は、過去の取引の全部から決めた数を使う）
MIN_PAST_SET = 200
#: 事前分布を決める繰り返し（幅の EM と、向きの直接の最大化を交互に回す回数の上限・止める幅）と、σλ を粗く探す点の数
PRIOR_ROUNDS = 12
PRIOR_TOL = 1e-4
SD_LAM_SCAN = 36
#: 「高値の伸び」の倍率 κ の取りうる範囲と、型のとおりなら (高値 − 前日)(高値 − 当日) ÷ 値動き² の中央値が κ の何倍か
KAPPA_RANGE: Tuple[float, float] = (0.1, 4.0)
KAPPA_MEDIAN = 0.75
#: 先の値動きの乱数（±の対の数。場面をまたいで同じ乱数を使う）と種
N_PAIRS = 20_000
SIM_SEED = 138
#: 型の種類（族, 更新のしかた, 事前分布の決め方）。主 = 判定する型
#:   事前分布の決め方  mix = 向きの2つ（μλ・σλ）は過去の取引の全部、幅の3つ（α・β・ση）は過去の同じ対象の取引から
#:                     all = 5つとも過去の取引の全部から / set = 5つとも過去の同じ対象の取引から
Arm = Tuple[str, str, str]
ARMS: Tuple[Arm, ...] = (("t", "upd", "mix"), ("t", "fix", "mix"), ("t", "noup", "mix"), ("normal", "upd", "mix"),
                         ("t", "upd", "all"), ("t", "upd", "set"))
MAIN: Arm = ("t", "upd", "mix")
NOUP: Arm = ("t", "noup", "mix")
#: 候補の全部（参考）で使う型（候補の全部にとっては「過去の同じ対象」= 過去の取引の全部）
ARMS_ALL: Tuple[Arm, ...] = (("t", "upd", "all"), ("t", "noup", "all"))
FAMILY_JA = {"t": "t 分布", "normal": "正規"}
MODE_JA = {"upd": "向きも幅も更新", "fix": "向きは固定（幅だけ更新）", "noup": "更新なし（事前分布のまま）"}
PRIOR_JA = {"mix": "", "all": "・事前分布は5つとも過去の取引の全部から", "set": "・事前分布は5つとも過去の同じ対象から"}

#: 判定の線
Z = 2.0                  # 判定2・判定3 b
Z_GROUP = 4.0            # 判定1（全体と組。線の確かめの結果に、回す前に決めた決め方を当てた。§111）
TOL = 0.02               # 判定1 a の、確率の差の下限
GROUPS = 3
MIN_SOLD = 30            # 判定3 a
N_PERM = 10_000          # 判定3 c
PERM_P = 0.025
#: 参考: 最初の場面の日の帯・頻度の表の規則
BANDS: Tuple[Tuple[int, int], ...] = ((1, 5), (6, 10), (11, 15), (16, 19))
FREQ_MIN_N = 100
PERIOD_MIN_N = E134.PERIOD_MIN_N
#: 判定1 の線の候補（線の確かめで、線ごとの外れた回数を数える）
LINES: Tuple[float, ...] = (2.5, 3.0, 3.5, 4.0)

#: 物差しの確かめで使う作りものの世界（数は実験137 の結果から。この実験の実データからは取っていない）
WORLD = dict(E7.WORLD)
WORLD_KAPPA = 0.8
WORLD_NU = 4.0
#: 作りものの世界で、対象（惜しい帯以上）の取引の幅 η に足す数。実験135 の記録（+10% に届いた割合が 惜しい帯以上 47.3%・
#: 候補の全部 31.8%、大きな負けが 17.9%・10.6%）から、対象の値動きは広いと置いた（数そのものは仮のもの）
WORLD_NEAR_ETA = 0.3
SELFCHECK_NUS: Tuple[float, ...] = (2.0, 4.0, 7.0, float("inf"))
#: 線の確かめ・見つける力の確かめで使う世界の大きさ（取引の数と、惜しい帯以上の割合）。惜しい帯以上の、前向きの期間の取引・
#: 場面のある取引・前向きの期間・月の数が、実データの件数（--check-only: 1,098件・389件・7期間・40か月）に近くなるように置いた
#: （件数だけを見て決めた。成績は見ていない）
RULER_N = 9000
RULER_NEAR = 0.22

DATA_DIR = E135.DATA_DIR
T0 = time.time()
log = E.log
stamp = E.stamp


def arm_name(arm: Arm) -> str:
    return f"{FAMILY_JA[arm[0]]}・{MODE_JA[arm[1]]}{PRIOR_JA[arm[2]]}"


def arm_key(arm: Arm) -> str:
    return ":".join(arm)


def zone_name(zone: Tuple[float, float]) -> str:
    return f"+{zone[0]:g}〜{zone[1]:g}%"


# --------------------------------------------------------------------------- 取引と場面

@dataclass
class Trades:
    """
    取引の表（1行 = 選定日の翌営業日の寄りで買った取引）。銘柄・日付は持たない。
    C[:, j] = j日目の終値（0 = 選定日）、H[:, j − 1] = j日目の高値（1〜HOLD）、R = 売る日を決めたときの損益の表
    （実験135 の outcome_table。列 0 = 今の売り方、列 k = k日目の引けに売ると決めた損益）。
    """
    C: np.ndarray
    H: np.ndarray
    entry: np.ndarray
    s: np.ndarray           # ŝ（下限つき。測れない取引は NaN）
    R: np.ndarray
    hit_day: np.ndarray     # 指値に届いた日（届かなければ HOLD + 1）
    month: np.ndarray       # 選定日の月（標準誤差をまとめる単位）
    period: np.ndarray      # 前向きの期間の名前（どの期間にも入らない取引は ""）

    def __len__(self) -> int:
        return len(self.entry)

    @property
    def u(self) -> np.ndarray:
        """選定日の終値から後の日足の値動き（終値の対数の差）÷ ŝ。(行, HOLD)。"""
        return np.diff(np.log(self.C), axis=1) / self.s[:, None]

    @property
    def x(self) -> np.ndarray:
        """k日目（1〜HOLD−1）の終値の、買値からの対数の値動き。(行, HOLD − 1)。列 k − 1 = k日目。"""
        return np.log(self.C[:, 1:HOLD] / self.entry[:, None])

    @property
    def gain(self) -> np.ndarray:
        """k日目（1〜HOLD−1）の終値の含み益（%）。(行, HOLD − 1)。"""
        return (self.C[:, 1:HOLD] / self.entry[:, None] - 1.0) * 100.0


def trades_from_paths(P: "E131.Paths", s: np.ndarray, month: np.ndarray, period: np.ndarray,
                      table: Optional[Dict[str, np.ndarray]] = None) -> Trades:
    """実験131 の値動きの表 P から取引の表を作る。損益の表は実験135 の outcome_table。"""
    t = E135.outcome_table(P) if table is None else table
    return Trades(C=P.C[:, PRE:PRE + HOLD + 1].copy(), H=P.H[:, PRE + 1:PRE + HOLD + 1].copy(), entry=P.entry.copy(),
                  s=np.asarray(s, dtype=float), R=t["R"], hit_day=t["hit_day"], month=np.asarray(month),
                  period=np.asarray(period, dtype=object))


def scale_at(keys: pd.DataFrame, bars: pd.DataFrame, n_bars: int = SCALE_BARS, min_bars: int = SCALE_MIN,
             floor: float = SCALE_FLOOR) -> Tuple[np.ndarray, np.ndarray]:
    """
    取引（Code・Date = 選定日）ごとの、選定日の終値までの値動きの荒さ ŝ（直近 n_bars 本の日足の値動き（終値の対数の差）の
    四分位の幅 ÷ 2。実験136・137 と同じ測り方で、下限 floor）と、下限に当たったか。値の付いた足が min_bars 本に満たない
    取引・選定日の日足が無い取引は NaN。選定日より後の値は使わない。
    """
    code = keys["Code"].astype(str).to_numpy()
    want = pd.to_datetime(keys["Date"]).to_numpy().astype("datetime64[ns]")
    out = np.full(len(keys), np.nan)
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
                q75, q25 = np.percentile(lr, [75, 25])
                out[r] = (q75 - q25) / 2.0
    floored = np.isfinite(out) & (out < floor)
    return np.where(np.isfinite(out), np.maximum(out, floor), np.nan), floored


def scene_table(T: Trades, zone: Tuple[float, float] = ZONE) -> np.ndarray:
    """
    場面の表（(行, HOLD − 1) の真偽。列 k − 1 = k日目）: k日目の引けでまだ指値に届いておらず（hit_day > k）、
    終値の含み益が zone[0] 以上 zone[1] 未満。k日目の値は k日目までの値動きだけで決まる。
    """
    k = np.arange(1, HOLD)
    g = T.gain
    return (T.hit_day[:, None] > k[None, :]) & (g >= zone[0]) & (g < zone[1])


def first_day(table: np.ndarray) -> np.ndarray:
    """真偽の表（(行, HOLD − 1)。列 k − 1 = k日目）で、最初に真になる日（1〜HOLD−1。無ければ 0）。"""
    t = np.asarray(table, dtype=bool)
    return np.where(t.any(axis=1), t.argmax(axis=1) + 1, 0).astype(np.int64)


def plan_from_dates(date: np.ndarray, end: np.ndarray, min_past: int = MIN_PAST) -> Tuple[List[Dict], np.ndarray]:
    """
    半年ごとの測る期間と、その「過去」（期間の最初の日より前に 20日目が済んでいる取引）。過去が min_past 件に満たない期間は
    入れない。返すのは（期間の並び, 取引ごとの期間の名前）。作りものの世界で使う（実データは実験135 の期間をそのまま使う）。
    """
    date = np.asarray(date, dtype="datetime64[ns]")
    end = np.asarray(end, dtype="datetime64[ns]")
    labels = np.array([E134.period_of(d) for d in date], dtype=object)
    plan: List[Dict] = []
    period = np.full(len(date), "", dtype=object)
    for p in sorted(set(labels)):
        past = np.flatnonzero(end < np.datetime64(E134.period_start(p), "ns"))
        if len(past) < min_past:
            continue
        ev = np.flatnonzero(labels == p)
        plan.append({"period": p, "past": past, "eval": ev})
        period[ev] = p
    return plan, period


# --------------------------------------------------------------------------- 高値の伸びの倍率 κ

def excursion_ratio(C: np.ndarray, H: np.ndarray) -> Dict[str, float]:
    """
    「高値の伸び」の倍率 κ。前日の終値 x0・当日の終値 x1・当日の高値 m（どれも対数）について、型は
    P(高値 ≥ m) = exp(−2 (m − x0)(m − x1) ÷ (κ v))（v = その日の荒さ）と置く。このとき Y = (m − x0)(m − x1) は平均 κ v ÷ 2 の
    指数分布で、値動き r = x1 − x0 と（v を決めれば）無関係なので、Y ÷ r² の中央値は 0.75 κ になる（v にも自由度にも依らない）。
    kappa = その中央値 ÷ 0.75（KAPPA_RANGE に収める。判定に使う）、moment = 2 × ΣY ÷ Σr²（参考。値幅制限の日に引っ張られる）。
    高値が前日の終値に届かなかった日は Y = 0。値動きも Y も 0 の日は数えない。
    """
    lc = np.log(np.asarray(C, dtype=float))
    lh = np.log(np.asarray(H, dtype=float))
    x0, x1 = lc[:, :-1], lc[:, 1:]
    y = np.maximum(lh - x0, 0.0) * np.maximum(lh - x1, 0.0)
    r2 = (x1 - x0) ** 2
    use = (r2 > 0) | (y > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(r2[use] > 0, y[use] / np.where(r2[use] > 0, r2[use], 1.0), np.inf)
    med = float(np.median(ratio)) if use.any() else float("nan")
    raw = med / KAPPA_MEDIAN
    return {"kappa": float(np.clip(raw, *KAPPA_RANGE)) if np.isfinite(raw) else 1.0, "raw": raw,
            "moment": float(2.0 * y.sum() / r2.sum()) if r2.sum() > 0 else float("nan"), "days": int(use.sum())}


# --------------------------------------------------------------------------- 先の値動き（事後分布からの予測）

class Draws:
    """
    先の値動きの乱数（±の対 n 個 × HOLD − 1 日ぶん）。場面をまたいで同じ乱数を使うので、同じ場面は何度呼んでも同じ数になる。
    z = 標準正規、u = 一様（高値が届いたかを決める）、rw(ν) = 1 ÷ √w（w ~ χ²_ν ÷ ν。その日の荒さの倍率。正規は 1）、
    pos = 事後分布から格子の点を等間隔に取る位置。
    """

    def __init__(self, n: int = N_PAIRS, seed: int = SIM_SEED, width: int = HOLD - 1):
        rng = np.random.default_rng([seed, 0])
        self.n, self.seed, self.width = int(n), int(seed), int(width)
        self.z = rng.standard_normal((self.n, self.width))
        self.u = rng.random((self.n, self.width))
        self.pos = (np.arange(self.n) + 0.5) / self.n
        self._rw: Dict[float, np.ndarray] = {}

    def rw(self, nu: float) -> np.ndarray:
        key = float(nu)
        if key not in self._rw:
            if np.isinf(nu):
                self._rw[key] = np.ones((self.n, self.width))
            else:
                rng = np.random.default_rng([self.seed, int(round(nu * 1000))])
                self._rw[key] = 1.0 / np.sqrt(rng.chisquare(nu, size=(self.n, self.width)) / nu)
        return self._rw[key]


_DRAWS: Dict[Tuple[int, int], Draws] = {}


def draws_for(n: int, seed: int) -> Draws:
    """同じ (対の数, 種) の乱数を、プロセスの中で1度だけ作る。"""
    if (n, seed) not in _DRAWS:
        _DRAWS[(n, seed)] = Draws(n, seed)
    return _DRAWS[(n, seed)]


def simulate_wait(post: np.ndarray, lam_g: np.ndarray, eta_g: np.ndarray, s: float, x0: float, tail: np.ndarray,
                  nu: float, kappa: float, draws: Draws) -> Dict[str, float]:
    """
    1つの場面の「待ったとき」の予測。post = 格子の点ごとの事後の重み、s = ŝ、x0 = 今の終値の対数（買値 = 0）、
    tail = 明日から 20日目までの形（d_{k+1}, …, d_HOLD）。返すのは
      p = 指値に届く確率、e = 待つ損益の期待値（%。届けば +LIMIT、届かなければ最後の日の終値）、
      loss = 届かずに、最後の終値が買値を下回る確率、
      dn = 下がる分の期待値（今の含み益 g から、待った損益が下回った分 max(g − 待った損益, 0) の期待値。
           下落期待値 g − e は「下がる分 − 上がる分」）、
      se = e の乱数の誤差（±の対の平均の標準誤差）。
    日ごとの終値の対数の差は 正規(ŝ λ, v)（v = (ŝ e^η d)² ÷ w）、高値が届く確率は exp(−2 (b − 前日)(b − 当日) ÷ (κ v))。
    """
    tail = np.asarray(tail, dtype=float)
    m = len(tail)
    g = float(np.expm1(x0) * 100.0)
    if m == 0:
        return {"p": 0.0, "e": g, "loss": float(x0 < 0), "dn": 0.0, "se": 0.0}
    cum = np.cumsum(np.asarray(post, dtype=float))
    idx = np.minimum(np.searchsorted(cum, draws.pos * cum[-1], side="left"), len(cum) - 1)
    drift = (lam_g[idx] * s)[:, None]
    sd = (np.exp(eta_g[idx]) * s)[:, None] * tail[None, :] * draws.rw(nu)[:, :m]
    step = sd * draws.z[:, :m]
    two_v = 2.0 / (kappa * sd * sd)
    u = draws.u[:, :m]
    pay, reach, lose = [], [], []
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
    pair = (pay[0] + pay[1]) / 2.0
    return {"p": float((reach[0].mean() + reach[1].mean()) / 2.0), "e": float(pair.mean()),
            "loss": float((lose[0].mean() + lose[1].mean()) / 2.0),
            "dn": float((np.maximum(g - pay[0], 0.0).mean() + np.maximum(g - pay[1], 0.0).mean()) / 2.0),
            "se": float(pair.std(ddof=1) / np.sqrt(len(pair))) if len(pair) > 1 else float("nan")}


def no_hit_log(r: np.ndarray, x: np.ndarray, s: float, shape: np.ndarray, nu: float, kappa: float,
               lam: np.ndarray = LAM, eta: np.ndarray = ETA) -> np.ndarray:
    """
    「1〜k 日目の高値が、どの日も指値に届かなかった」確率の対数（格子の点ごと。(λ の数 × η の数,) で λ が外側）。
    場面は「まだ指値に届いていない」取引だけなので、事後分布にはこの確率も掛ける（幅の広い取引ほど、届かずにいる確率は低い）。
    r = 1〜k 日目の値動き（終値の対数の差）、x = 1〜k 日目の終値（買値からの対数）、shape = 1〜k 日目の形 d_j。
    j 日目に届く確率は、型の高値の式 exp(−c w)（c = 2 (b − 前日の終値)(b − 当日の終値) ÷ (κ (ŝ e^η d_j)²)、w = その日の荒さの
    倍率）を、終値を知った上での w の分布（形 (ν+1)/2・率 (ν + z²)/2 のガンマ分布。z = (値動き − ŝ λ) ÷ (ŝ e^η d_j)）で
    ならしたもの = (1 + 2c ÷ (ν + z²))^(−(ν+1)/2)。正規（ν = ∞）は w = 1 なので exp(−c)。
    前日の終値か当日の終値が指値以上の日（1日目の寄りが前日の終値より大きく安いとき）は、型の式が当てはまらないので数えない。
    """
    r, x = np.asarray(r, dtype=float), np.asarray(x, dtype=float)
    lam, eta = np.asarray(lam, dtype=float), np.asarray(eta, dtype=float)
    out = np.zeros((len(lam), len(eta)))
    before, after = LOG_LIMIT - (x - r), LOG_LIMIT - x
    with np.errstate(divide="ignore", over="ignore"):
        for j in np.flatnonzero((before > 0) & (after > 0)):
            sig = s * np.exp(eta) * shape[j]
            c = 2.0 * before[j] * after[j] / (kappa * sig * sig)
            if np.isinf(nu):
                out += np.log(-np.expm1(-c))[None, :]
            else:
                z2 = ((r[j] - s * lam)[:, None] / sig[None, :]) ** 2
                out += np.log(-np.expm1(-0.5 * (nu + 1.0) * np.log1p(2.0 * c[None, :] / (nu + z2))))
    return out.ravel()


# --------------------------------------------------------------------------- 前向きの当てはめ

QUANT: Tuple[str, ...] = ("p", "e", "loss", "dn", "se")


def fit_width_prior(ll: np.ndarray, x: np.ndarray, mu_lam: float, sd_lam: float, lam: np.ndarray = LAM,
                    eta: np.ndarray = ETA, init: Sequence[float] = E7.THETA0, tol: float = E.EM_TOL,
                    max_iter: int = E.EM_MAX) -> Tuple[np.ndarray, float, int]:
    """
    向きの事前分布 λ ~ 正規(mu_lam, sd_lam²) を置いたまま、幅の3つの数（α, β, ση。η ~ 正規(α + β x, ση²)）だけを、
    取引の対数尤度 ll（(行, 格子の点)）の周辺尤度の最大化（EM）で決める。実験137 の fit_prior_x と同じ作りで、
    向きの M ステップだけが無い。返すのは (5つの数（μλ・σλ は渡したまま）, 1取引あたりの周辺対数尤度, 回した回数)。
    """
    n = len(ll)
    L, G = len(lam), len(eta)
    x = np.asarray(x, dtype=float)
    top = ll.max(axis=1)
    A = np.exp(ll - top[:, None]).reshape(n, L, G)
    wl = E.cell_weights(lam, float(mu_lam), float(sd_lam))
    m0 = np.einsum("nlg,l->ng", A, wl.astype(np.float32)).astype(np.float64)       # 向きをならした尤度（(行, η)）
    flat = A.sum(axis=(1, 2), dtype=np.float64) / (L * G)                           # 一様な混ぜものの周辺尤度
    del A
    theta = np.array(init, dtype=float)
    theta[0], theta[1] = float(mu_lam), float(sd_lam)

    def total(th):
        me = m0 * E7.eta_weights(eta, E7.eta_mean(th, x), th[4])
        core = me.sum(axis=1)
        return me, core, (1.0 - E.PRIOR_EPS) * core + E.PRIOR_EPS * flat

    it = 0
    for it in range(1, max_iter + 1):
        me, core, tot = total(theta)
        share = (1.0 - E.PRIOR_EPS) * core / tot
        safe = np.where(core > 0, core, 1.0)
        wsum = share.sum()
        pe = me / safe[:, None]
        m1, m2 = pe @ eta, pe @ (eta ** 2)
        xb, mb = float((share * x).sum() / wsum), float((share * m1).sum() / wsum)
        sxx = float((share * (x - xb) ** 2).sum())
        beta = float(np.clip((share * (x - xb) * (m1 - mb)).sum() / sxx, *E7.BETA)) if sxx > 0 else 0.0
        new = theta.copy()
        new[2] = np.clip(mb - beta * xb, *E.MU_ETA)
        new[3] = beta
        mean = E7.eta_mean(new, x)
        new[4] = np.clip(np.sqrt(max(float((share * (m2 - 2.0 * mean * m1 + mean ** 2)).sum() / wsum), 0.0)), *E.SD_ETA)
        step = float(np.abs(new - theta).max())
        theta = new
        if step < tol:
            break
    return theta, float((np.log(total(theta)[2]) + top).mean()), it


def direction_parts(ll: np.ndarray, x: np.ndarray, theta: Sequence[float], lam: np.ndarray = LAM,
                    eta: np.ndarray = ETA) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    向きの事前分布だけを動かして周辺尤度を出すための下ごしらえ。幅の事前分布（theta の α, β, ση）を置いて、
    B[i, l] = Σ_η（幅の事前の重み × 取引 i の尤度）を作る。返すのは (B, 一様な混ぜものの周辺尤度, 行ごとの対数尤度の最大)。
    取引 i の周辺尤度は (1 − ε) × B[i] · 向きの事前の重み + ε × 一様（× exp(最大)）。
    """
    n = len(ll)
    L, G = len(lam), len(eta)
    top = ll.max(axis=1)
    A = np.exp(ll - top[:, None]).reshape(n, L, G)
    we = E7.eta_weights(eta, E7.eta_mean(theta, np.asarray(x, dtype=float)), theta[4])
    B = np.einsum("nlg,ng->nl", A, we.astype(np.float32)).astype(np.float64)
    flat = A.sum(axis=(1, 2), dtype=np.float64) / (L * G)
    return B, flat, top


def _peak(f: Callable[[float], float], grid: np.ndarray) -> Tuple[float, float]:
    """1次元の山探し: grid の点で f を出し、一番高い点の両隣のあいだを細かく探す。返すのは (位置, f の値)。"""
    vals = [f(float(v)) for v in grid]
    i = int(np.argmax(vals))
    lo, hi = float(grid[max(i - 1, 0)]), float(grid[min(i + 1, len(grid) - 1)])
    if hi > lo:
        res = minimize_scalar(lambda v: -f(float(v)), bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
        if -float(res.fun) >= vals[i]:
            return float(res.x), -float(res.fun)
    return float(grid[i]), float(vals[i])


def fit_direction(B: np.ndarray, flat: np.ndarray, lam: np.ndarray = LAM, mu0: float = 0.0,
                  rounds: int = 20, tol: float = 1e-6) -> Tuple[float, float, float]:
    """
    向きの事前分布 λ ~ 正規(μλ, σλ²) の2つの数を、周辺尤度（direction_parts の B から出す）を直接最大にして決める。
    σλ は範囲（E.SD_LAM）を対数で等分した点で粗く探してから細かく探し、μλ は格子の点で粗く探してから細かく探す。
    2つを交互に、動きが tol より小さくなるまで回す。返すのは (μλ, σλ, 1取引あたりの周辺対数尤度（行ごとの最大を除く）)。
    """
    def value(mu: float, sd: float) -> float:
        core = B @ E.cell_weights(lam, mu, sd)
        return float(np.log((1.0 - E.PRIOR_EPS) * core + E.PRIOR_EPS * flat).mean())

    sd_grid = np.linspace(np.log(E.SD_LAM[0]), np.log(E.SD_LAM[1]), SD_LAM_SCAN)
    mu_grid = lam[(lam >= E.MU_LAM[0]) & (lam <= E.MU_LAM[1])]
    mu = float(np.clip(mu0, *E.MU_LAM))
    sd, best = float("nan"), float("nan")
    for _ in range(rounds):
        ls, _ = _peak(lambda v: value(mu, float(np.exp(v))), sd_grid)
        new_sd = float(np.clip(np.exp(ls), *E.SD_LAM))
        new_mu, best = _peak(lambda v: value(v, new_sd), mu_grid)
        new_mu = float(np.clip(new_mu, *E.MU_LAM))
        step = max(abs(new_mu - mu), abs(new_sd - sd) if np.isfinite(sd) else np.inf)
        mu, sd = new_mu, new_sd
        if step < tol:
            break
    return mu, sd, value(mu, sd)


def fit_prior(ll: np.ndarray, x: np.ndarray, lam: np.ndarray = LAM, eta: np.ndarray = ETA,
              init: Sequence[float] = E7.THETA0, rounds: int = PRIOR_ROUNDS, tol: float = PRIOR_TOL) -> Tuple[np.ndarray, float, int]:
    """
    事前分布の5つの数（μλ, σλ, α, β, ση）を、取引の対数尤度 ll（(行, 格子の点)）の周辺尤度の最大化で決める。
      幅の3つ（α, β, ση）  向きの事前分布を置いたままの EM（fit_width_prior）
      向きの2つ（μλ, σλ）  幅の事前分布を置いたまま、周辺尤度を直接最大にする（fit_direction）
    を交互に、5つの数の動きが tol より小さくなるまで回す。返すのは (5つの数, 1取引あたりの周辺対数尤度, 回した回数)。
    実験137 の fit_prior_x は σλ も EM で決める。取引ごとの向きは日足 20本ではほとんど決まらない（事後分布は事前分布とほぼ同じ）
    ので、EM は、格子に丸めた分だけ毎回 σλ を広げる力（刻み² ÷ 12）と釣り合うところで止まり、周辺尤度の山より大きな σλ を返す
    （型のとおりの作りものの世界で、本当の値 0.08 に対して 0.107。周辺尤度の山は 0.078。§111）。向きの学び方がこの実験の
    要なので、σλ は周辺尤度そのものを最大にして決める。
    """
    theta = np.array(init, dtype=float)
    marg, r = float("nan"), 0
    for r in range(1, rounds + 1):
        th, _, _ = fit_width_prior(ll, x, theta[0], theta[1], lam, eta, init=theta)
        B, flat, top = direction_parts(ll, x, th, lam, eta)
        mu, sd, m = fit_direction(B, flat, lam, th[0])
        new = th.copy()
        new[0], new[1] = mu, sd
        marg = m + float(top.mean())
        step = float(np.abs(new - theta).max())
        theta = new
        if step < tol:
            break
    return theta, marg, r


def _fit_period(job) -> Dict:
    """
    1つの期間。過去の取引だけで形・事前分布・自由度を決め、その期間の場面ごとに事後分布（事前分布 × 日足の尤度 ×
    「まだ指値に届いていない」確率）を出して、先の値動きを予測する。
      形 d_j・自由度 ν・向きの事前分布（μλ, σλ）  過去の取引の全部から（ν は周辺尤度が一番高いもの）
      幅の事前分布（α, β, ση）                    事前分布の決め方が mix なら、過去の同じ対象の取引から（向きは上のまま置く）
      all は5つとも過去の取引の全部、set は5つとも過去の同じ対象の取引から。同じ対象の取引が min_set 件に満たなければ、
      どれも過去の取引の全部から決めた数を使う
    返すのは、場面ごとの予測（型ごと。QUANT の順）と、決めた数。
    """
    (name, u_past, s_past, in_set, u_rows, s_rows, x_rows, need, kappa, nus, lam, eta, pairs, seed, arms, min_set) = job
    lam_g, eta_g = E.grid_axes(lam, eta)
    draws = draws_for(pairs, seed)
    logs = np.log(s_past)
    x0 = float(logs.mean())
    x_past, x_now = logs - x0, np.log(s_rows) - x0
    fs = E7.forward_shape(u_past)
    shape = fs["smooth"]
    marg, theta, iters = {}, {}, {}
    init = np.array(E7.THETA0)
    for nu in nus:
        ll_past = E7.loglik_shaped(u_past, nu, shape, lam, eta, counts=(HOLD,))[HOLD]
        th, m, it = fit_prior(ll_past, x_past, lam, eta, init=init)
        marg[float(nu)], theta[float(nu)], iters[float(nu)] = m, th, it
        init = th
        del ll_past
    picked = max(marg, key=lambda v: marg[v])
    fam_nu = {"t": picked, "normal": float("inf")}
    families = sorted({a[0] for a in arms})
    if "normal" in families and float("inf") not in marg:
        raise ValueError("正規の型には、自由度の候補に ∞ が要る")
    in_set = np.asarray(in_set, dtype=bool)
    use_set = bool(int(in_set.sum()) >= min_set)
    thetas: Dict[Tuple[str, str], np.ndarray] = {}
    fixes: Dict[Tuple[str, str], np.ndarray] = {}
    for fam in families:
        nu = fam_nu[fam]
        th_all = theta[nu]
        fam_arms = [a for a in arms if a[0] == fam]
        ll_set = None
        if use_set and any(a[2] != "all" for a in fam_arms):
            ll_set = E7.loglik_shaped(u_past[in_set], nu, shape, lam, eta, counts=(HOLD,))[HOLD]
        for pr in sorted({a[2] for a in fam_arms}):
            own = ll_set is not None and pr != "all"            # この決め方で、同じ対象の取引を使うか
            if not own:
                th = th_all
            elif pr == "mix":
                th, _, _ = fit_width_prior(ll_set, x_past[in_set], th_all[0], th_all[1], lam, eta, init=th_all)
            else:
                th, _, _ = fit_prior(ll_set, x_past[in_set], lam, eta, init=th_all)
            thetas[(fam, pr)] = th
            if (fam, "fix", pr) in fam_arms:
                # 向きを μλ の1点に置いて、幅の3つを決め直す（実験137 の ③ と同じ作り）
                if own:
                    fixes[(fam, pr)], _, _ = E7.fit_prior_x(ll_set, x_past[in_set], True, float(th[0]), lam, eta, init=th)
                else:
                    ll_past = E7.loglik_shaped(u_past, nu, shape, lam, eta, counts=(HOLD,))[HOLD]
                    fixes[(fam, pr)], _, _ = E7.fit_prior_x(ll_past, x_past, True, float(th[0]), lam, eta, init=th)
                    del ll_past
        del ll_set
    any_need = np.zeros(np.asarray(next(iter(need.values()))).shape, dtype=bool)
    for m in need.values():
        any_need |= m
    rows_i, rows_k = np.nonzero(any_need)
    out = {arm_key(a): np.full((len(rows_i), len(QUANT)), np.nan) for a in arms}
    want = {arm_key(a): np.asarray(need[arm_key(a)], dtype=bool)[rows_i, rows_k] for a in arms}
    post_lam = np.full(len(rows_i), np.nan)            # 主の型の、事後分布の向きの平均（ŝ の単位）
    post_wide = np.full(len(rows_i), np.nan)           # 同じく、幅 e^η の平均
    for fam in families:
        nu = fam_nu[fam]
        fam_arms = [a for a in arms if a[0] == fam]
        fam_want = np.zeros(len(rows_i), dtype=bool)
        for a in fam_arms:
            fam_want |= want[arm_key(a)]
        for a0 in range(0, len(s_rows), 256):
            b0 = min(len(s_rows), a0 + 256)
            sel = np.flatnonzero((rows_i >= a0) & (rows_i < b0) & fam_want)
            if not len(sel):
                continue
            days = sorted({int(k) + 1 for k in rows_k[sel]})
            ll = E7.loglik_shaped(u_rows[a0:b0], nu, shape, lam, eta, counts=tuple(days))
            w = {pr: E7.prior_rows(thetas[(fam, pr)], x_now[a0:b0], False, lam, eta) for pr in sorted({a[2] for a in fam_arms})}
            w_fix = {pr: E7.prior_rows(th, x_now[a0:b0], True, lam, eta) for (f, pr), th in fixes.items() if f == fam}
            for j in sel:
                i, k = int(rows_i[j]), int(rows_k[j]) + 1
                # 1〜k 本目の日足の尤度 × 「1〜k 日目に指値に届かなかった」確率
                row = ll[k][i - a0].astype(np.float64) + no_hit_log(u_rows[i, :k] * s_rows[i], x_rows[i, :k], float(s_rows[i]),
                                                                    shape, nu, kappa, lam, eta)
                like = np.exp(row - row.max())
                for a in fam_arms:
                    if not want[arm_key(a)][j]:
                        continue
                    mode, pr = a[1], a[2]
                    post = w[pr][i - a0] if mode == "noup" else like * (w_fix[pr][i - a0] if mode == "fix" else w[pr][i - a0])
                    r = simulate_wait(post, lam_g, eta_g, float(s_rows[i]), float(x_rows[i, k - 1]), shape[k:], nu, kappa, draws)
                    out[arm_key(a)][j] = [r[q] for q in QUANT]
                    if a == MAIN:
                        p = post / post.sum()
                        post_lam[j] = float(p @ lam_g)
                        post_wide[j] = float(p @ np.exp(eta_g))
            del ll, w, w_fix
    return {"period": name, "pred": out, "rows_i": rows_i, "rows_k": rows_k, "post_lam": post_lam, "post_wide": post_wide,
            "nu": picked, "marg": marg, "iters": iters, "theta": {k: v.tolist() for k, v in theta.items()},
            "thetas": {f"{f}:{pr}": v.tolist() for (f, pr), v in thetas.items()},
            "fixes": {f"{f}:{pr}": v.tolist() for (f, pr), v in fixes.items()}, "shape": shape.tolist(), "coef": fs["coef"],
            "clipped": bool(fs["clipped"]), "n_past": int(len(s_past)), "n_past_set": int(in_set.sum()), "use_set": use_set,
            "x0": x0}


def run_models(T: Trades, plan: List[Dict], need: Dict[Arm, np.ndarray], nus: Sequence[float] = NUS, lam: np.ndarray = LAM,
               eta: np.ndarray = ETA, workers: int = 1, pairs: int = N_PAIRS, seed: int = SIM_SEED,
               min_set: int = MIN_PAST_SET, note: Callable[[str], None] = E._quiet) -> Dict:
    """
    前向きの予測。need[型] = その型で数える場面（(行, HOLD − 1) の真偽）。返すのは
      pred[型の名前][数] = (行, HOLD − 1) の表（数えていない場面は NaN）、post_lam・post_wide（主の型の事後分布の平均）、
      fit[期間] = その期間に決めた数（自由度・事前分布・形・κ・過去の取引の数）。
    形・事前分布・自由度・κ は、期間ごとに過去の取引（plan の past のうち ŝ が測れた取引）だけで決める。
    「過去の同じ対象の取引」は plan の past_set（無ければ past と同じ）。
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
        kap = excursion_ratio(T.C[past], T.H[past])
        jobs.append((sp["period"], U[past], T.s[past], in_set, U[rows], T.s[rows], X[rows],
                     {arm_key(a): np.asarray(need[a], dtype=bool)[rows] for a in arms}, kap["kappa"],
                     tuple(float(v) for v in nus), lam, eta, pairs, seed, arms, min_set))
        metas.append((rows, kap))
    outs = []
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            for o in ex.map(_fit_period, jobs):
                outs.append(o)
                note(f"{o['period']}: 過去の取引 {o['n_past']:,}件（同じ対象 {o['n_past_set']:,}件）で形と事前分布を決め、"
                     f"場面 {len(o['rows_i']):,}個を予測した")
    else:
        for job in jobs:
            outs.append(_fit_period(job))
            note(f"{job[0]}: 過去の取引 {len(job[2]):,}件（同じ対象 {int(np.sum(job[3])):,}件）で形と事前分布を決め、"
                 f"場面 {len(outs[-1]['rows_i']):,}個を予測した")
    blank = lambda: np.full((n, HOLD - 1), np.nan)      # noqa: E731
    pred = {arm_key(a): {q: blank() for q in QUANT} for a in arms}
    post_lam, post_wide = blank(), blank()
    fit = {}
    for o, (rows, kap) in zip(outs, metas):
        i, k = rows[o["rows_i"]], o["rows_k"]
        for a in arms:
            for qi, q in enumerate(QUANT):
                pred[arm_key(a)][q][i, k] = o["pred"][arm_key(a)][:, qi]
        post_lam[i, k], post_wide[i, k] = o["post_lam"], o["post_wide"]
        fit[o["period"]] = {"n_past": o["n_past"], "n_past_set": o["n_past_set"], "use_set": o["use_set"], "nu": o["nu"],
                            "theta_all": o["theta"][o["nu"]], "theta_normal": o["theta"].get(float("inf")),
                            "thetas": o["thetas"], "fixes": o["fixes"],
                            "marg": {E.nu_name(v): m for v, m in o["marg"].items()},
                            "iters": {E.nu_name(v): int(m) for v, m in o["iters"].items()},
                            "coef": o["coef"], "clipped": o["clipped"], "shape": o["shape"], "kappa": kap["kappa"],
                            "kappa_raw": kap["raw"], "kappa_moment": kap["moment"], "scenes": int(len(o["rows_i"])),
                            "trades": int(len(rows))}
    return {"pred": pred, "post_lam": post_lam, "post_wide": post_wide, "fit": fit}


# --------------------------------------------------------------------------- 物差しと判定

def gap_cell(name: str, pred: np.ndarray, real: np.ndarray, month: np.ndarray, z: float = Z_GROUP, tol: float = 0.0) -> Dict:
    """1マス: 予測の平均 − 実際の平均 と、月でまとめた標準誤差。ok = 差の絶対値が max(z × SE, tol) 以内。"""
    pred, real = np.asarray(pred, dtype=float), np.asarray(real, dtype=float)
    gap, se = E135.mean_clustered(pred - real, month)
    line = max(z * se, tol) if np.isfinite(se) else float("nan")
    return {"name": name, "n": int(len(pred)), "pred": float(pred.mean()) if len(pred) else float("nan"),
            "real": float(real.mean()) if len(real) else float("nan"), "gap": gap, "se": se, "line": line,
            "ok": bool(np.isfinite(line) and abs(gap) <= line)}


def fit_cells(pred: np.ndarray, real: np.ndarray, by: np.ndarray, month: np.ndarray, tol: float = 0.0,
              groups: int = GROUPS, z: float = Z_GROUP) -> List[Dict]:
    """全体と、by の等分で分けた groups 個の組（組 1 が by の一番低い組）のマス。空の組は入れない。"""
    pred, real, by, month = (np.asarray(v) for v in (pred, real, by, month))
    cells = [gap_cell("全体", pred, real, month, z, tol)]
    if len(pred) == 0:
        return cells
    cut = np.quantile(by.astype(float), np.linspace(0, 1, groups + 1)[1:-1])
    tier = np.searchsorted(cut, by.astype(float), side="left")
    for t in range(groups):
        m = tier == t
        if m.any():
            cells.append(gap_cell(f"組{t + 1}", pred[m], real[m], month[m], z, tol))
    return cells


def judge_fit(p: np.ndarray, y: np.ndarray, e: np.ndarray, wait: np.ndarray, gain: np.ndarray, base: np.ndarray,
              month: np.ndarray, dn: np.ndarray) -> Dict:
    """
    判定1「測れているか」。p = 届く確率、y = 届いたか、e = 待つ損益の予測、wait = 実際の待った損益、gain = 今の含み益、
    base = 基準の確率（過去の頻度）、dn = 下がる分の予測。a = 届く確率のマス、b = 待つ損益のマス（下落期待値 gain − e で
    分ける。組 1 が一番「待つ」寄り）、c = 下がる分のマス（実際の下がる分 = max(gain − wait, 0)。下がる分の予測で分ける）、
    d = Brier。
    """
    y = np.asarray(y, dtype=float)
    gain, wait = np.asarray(gain, dtype=float), np.asarray(wait, dtype=float)
    prob = fit_cells(p, y, p, month, TOL)
    value = fit_cells(e, wait, gain - np.asarray(e), month, 0.0)
    down = fit_cells(dn, np.maximum(gain - wait, 0.0), dn, month, 0.0)
    d, d_se = E135.mean_clustered((np.asarray(p) - y) ** 2 - (np.asarray(base) - y) ** 2, month)
    ok_brier = bool(np.isfinite(d_se) and d <= Z_GROUP * d_se)
    bad = sum(not c["ok"] for c in prob + value + down) + (not ok_brier)
    return {"ok": bad == 0, "bad": int(bad), "prob": prob, "value": value, "down": down,
            "brier": float(((np.asarray(p) - y) ** 2).mean()) if len(y) else float("nan"),
            "brier_base": float(((np.asarray(base) - y) ** 2).mean()) if len(y) else float("nan"),
            "dbrier": d, "dbrier_se": d_se, "ok_brier": ok_brier}


def judge_update(p_upd: np.ndarray, p_noup: np.ndarray, y: np.ndarray, month: np.ndarray) -> Dict:
    """判定2「日足の更新は効くか」。Brier の差（更新あり − 更新なし）が −Z × SE より下なら効く、+Z × SE より上なら悪くなる。"""
    y = np.asarray(y, dtype=float)
    d, se = E135.mean_clustered((np.asarray(p_upd) - y) ** 2 - (np.asarray(p_noup) - y) ** 2, month)
    zval = d / se if np.isfinite(se) and se > 0 else float("nan")
    return {"diff": d, "se": se, "z": zval, "better": bool(np.isfinite(zval) and zval < -Z),
            "worse": bool(np.isfinite(zval) and zval > Z)}


def update_text(u: Dict) -> str:
    return "効く" if u["better"] else "悪くなる" if u["worse"] else "どちらとも言えない"


def judge_use(T: Trades, rows: np.ndarray, scene: np.ndarray, sell: np.ndarray, n_perm: int = N_PERM, seed: int = 0) -> Dict:
    """
    判定3「使えるか」。rows = 対象の取引（真偽）、scene = 場面の表、sell = 「売る」の表（どちらも (行, HOLD − 1)）。
    場面のある取引ごとに、最初に「売る」になった場面の翌朝に売る。d = 売った損益 − 待った損益（売った取引だけ）。
      a  売った取引が MIN_SOLD 件以上
      b  d の平均が Z × SE を超えて正（月でまとめた標準誤差）
      c  でたらめに選んで売るより良い。2つの選び方のどちらでも、p = (1 + 型の平均以上の回数) ÷ (1 + n_perm) が PERM_P 以下
           場面の単位  期間ごとに、型が「売る」とした場面と同じ数の場面をでたらめに選び、取引は選ばれた最初の場面の翌朝に売る
           取引の単位  期間ごとに、型が売った取引と同じ数の取引をでたらめに選び、最初の場面の翌朝に売る
    """
    scene = np.asarray(scene, dtype=bool)
    idx = np.flatnonzero(np.asarray(rows, dtype=bool) & scene.any(axis=1))
    nan = float("nan")
    out = {"trades": int(len(idx)), "scenes": int(scene[idx].sum()), "flagged": 0, "sold": 0, "share": nan, "day": nan,
           "mean": nan, "se": nan, "z": nan, "p_scene": nan, "p_trade": nan, "null_scene": nan, "null_trade": nan,
           "all_mean": nan, "all_se": nan, "spread_mean": nan, "spread_se": nan, "loss_cur": nan, "loss_new": nan,
           "periods": 0, "ups": 0, "enough": False, "beyond": False, "random": False, "ok": False,
           "text": "判定できない（場面のある取引が無い）"}
    if not len(idx):
        return out
    sc = scene[idx]
    flag = np.asarray(sell, dtype=bool)[idx] & sc
    kstar = first_day(flag)
    sold = kstar > 0
    Rr = T.R[idx]
    ar = np.arange(len(idx))
    new = Rr[ar, kstar]                               # 売らない取引は列 0 = 今の売り方
    d = new - Rr[:, 0]
    month, period = T.month[idx], T.period[idx]
    k1 = first_day(sc)
    d1 = Rr[ar, k1] - Rr[:, 0]                        # 最初の場面の翌朝に売ったときの差
    out["all_mean"], out["all_se"] = E135.mean_clustered(d1, month)
    out["spread_mean"], out["spread_se"] = E135.mean_clustered(d, month)
    out["loss_cur"] = float((Rr[:, 0] <= LOSS).mean() * 100.0)
    out["loss_new"] = float((new <= LOSS).mean() * 100.0)
    n_sold = int(sold.sum())
    out["flagged"], out["sold"], out["share"] = int(flag.sum()), n_sold, float(sold.mean() * 100.0)
    if n_sold == 0:
        out["text"] = "判定できない（型は「売る」を出さなかった）"
        return out
    out["day"] = float(kstar[sold].mean())
    mean, se = E135.mean_clustered(d[sold], month[sold])
    out["mean"], out["se"] = mean, se
    out["z"] = mean / se if np.isfinite(se) and se > 0 else nan
    names = sorted(set(period))
    for p in names:
        m = sold & (period == p)
        if int(m.sum()) >= PERIOD_MIN_N:
            out["periods"] += 1
            out["ups"] += int(d[m].mean() > 0)
    si, sj = np.nonzero(sc)                           # 場面を、取引の順・日の順に並べる
    dsc = Rr[si, sj + 1] - Rr[si, 0]
    per_s, flag_s = period[si], flag[si, sj]
    g_scene = [(np.flatnonzero(per_s == p), int(flag_s[per_s == p].sum())) for p in names]
    g_trade = [(np.flatnonzero(period == p), int(sold[period == p].sum())) for p in names]
    rng = np.random.default_rng(seed)
    null_s, null_t = np.empty(n_perm), np.empty(n_perm)
    for j in range(n_perm):
        pos = np.sort(np.concatenate([g[rng.permutation(len(g))[:m]] for g, m in g_scene if m]))
        tr = si[pos]
        first = np.ones(len(pos), dtype=bool)
        first[1:] = tr[1:] != tr[:-1]
        null_s[j] = float(dsc[pos[first]].mean())
        null_t[j] = sum(float(d1[g[rng.permutation(len(g))[:m]]].sum()) for g, m in g_trade if m) / n_sold
    if n_perm:
        out["null_scene"], out["null_trade"] = float(null_s.mean()), float(null_t.mean())
        out["p_scene"] = (1.0 + int((null_s >= mean - 1e-12).sum())) / (1.0 + n_perm)
        out["p_trade"] = (1.0 + int((null_t >= mean - 1e-12).sum())) / (1.0 + n_perm)
    out["enough"] = bool(n_sold >= MIN_SOLD)
    out["beyond"] = bool(np.isfinite(out["z"]) and out["z"] > Z)
    out["random"] = bool(np.isfinite(out["p_scene"]) and out["p_scene"] <= PERM_P
                         and np.isfinite(out["p_trade"]) and out["p_trade"] <= PERM_P)
    out["ok"] = bool(out["enough"] and out["beyond"] and out["random"])
    out["text"] = use_text(out)
    return out


def use_text(u: Dict) -> str:
    if u["sold"] == 0:
        return "判定できない（型は「売る」を出さなかった）"
    if not u["enough"]:
        return f"判定できない（売った取引が {MIN_SOLD}件に満たない）"
    if u["ok"]:
        return "使える"
    if u["beyond"]:
        return "早く売ること自体の効き目で、型の見分けではない"
    return "使えない"


def spread_reading(real: np.ndarray, by: np.ndarray, month: np.ndarray, groups: int = GROUPS) -> Dict:
    """
    見分けの読み（参考）。場面を by（型の予測）で groups 等分し、実際の値 real の平均を「一番高い組 − 一番低い組」で比べる
    （月でまとめた標準誤差つき）。型が場面を正しく並べていれば、diff は正になる。
    """
    real, by, month = np.asarray(real, dtype=float), np.asarray(by, dtype=float), np.asarray(month)
    nan = float("nan")
    if len(real) < groups:
        return {"diff": nan, "se": nan, "z": nan, "low": nan, "high": nan}
    cut = np.quantile(by, np.linspace(0, 1, groups + 1)[1:-1])
    tier = np.searchsorted(cut, by, side="left")
    ends = (tier == 0) | (tier == groups - 1)
    top = tier[ends] == groups - 1
    if not top.any() or top.all():
        return {"diff": nan, "se": nan, "z": nan, "low": nan, "high": nan}
    dc = E134.diff_clustered(real[ends], top, month[ends])
    zval = dc["diff"] / dc["se"] if np.isfinite(dc["se"]) and dc["se"] > 0 else nan
    return {"diff": dc["diff"], "se": dc["se"], "z": zval, "low": float(real[tier == 0].mean()),
            "high": float(real[tier == groups - 1].mean())}


def rank_reading(T: Trades, rows: np.ndarray, scene: np.ndarray, score: np.ndarray, groups: int = GROUPS) -> Dict:
    """
    順位の読み（参考）。場面のある取引を、最初の場面の score（下落期待値。高いほど「売る」寄り）で groups 等分し、組ごとの
    「最初の場面の翌朝に売った損益 − 待った損益」の平均を出す。diff = 一番高い組 − 一番低い組（月でまとめた標準誤差つき）。
    型が場面を正しく並べていれば、diff は正になる。
    """
    scene = np.asarray(scene, dtype=bool)
    idx = np.flatnonzero(np.asarray(rows, dtype=bool) & scene.any(axis=1))
    if len(idx) < groups:
        return {"cells": [], "diff": float("nan"), "se": float("nan"), "z": float("nan")}
    k1 = first_day(scene[idx])
    sc = np.asarray(score, dtype=float)[idx, k1 - 1]
    d = T.R[idx, k1] - T.R[idx, 0]
    month = T.month[idx]
    cut = np.quantile(sc, np.linspace(0, 1, groups + 1)[1:-1])
    tier = np.searchsorted(cut, sc, side="left")
    cells = []
    for t in range(groups):
        m = tier == t
        if m.any():
            mean, se = E135.mean_clustered(d[m], month[m])
            cells.append({"tier": t + 1, "n": int(m.sum()), "score": float(sc[m].mean()), "mean": mean, "se": se})
    ends = (tier == 0) | (tier == groups - 1)
    dc = E134.diff_clustered(d[ends], tier[ends] == groups - 1, month[ends])
    zval = dc["diff"] / dc["se"] if np.isfinite(dc["se"]) and dc["se"] > 0 else float("nan")
    return {"cells": cells, "diff": dc["diff"], "se": dc["se"], "z": zval}


def band_of(k: np.ndarray, bands: Sequence[Tuple[int, int]] = BANDS) -> np.ndarray:
    """日 k（1〜HOLD−1）の帯の番号。"""
    k = np.asarray(k)
    out = np.full(k.shape, -1, dtype=np.int64)
    for bi, (a, b) in enumerate(bands):
        out[(k >= a) & (k <= b)] = bi
    return out


def zone_table(T: Trades, rows: np.ndarray, scene: np.ndarray) -> Dict:
    """
    型を使わない数（参考）。場面のある取引を「最初の場面の翌朝に一律に売る」と「待つ」で比べる。
    d = 売った損益 − 待った損益。hit = 最初の場面の後に指値に届いた割合、lose = 待って損で終わった割合、
    big = 待って大きな負け（LOSS 以下）になった割合、nohit = 届かなかった取引の待った損益の平均、
    overnight = 翌朝の寄りで売った損益 − 最初の場面の終値の含み益。
    """
    scene = np.asarray(scene, dtype=bool)
    idx = np.flatnonzero(np.asarray(rows, dtype=bool) & scene.any(axis=1))
    out: Dict = {"trades": int(len(idx)), "scenes": int(scene[idx].sum())}
    if not len(idx):
        return out
    k1 = first_day(scene[idx])
    sell, wait = T.R[idx, k1], T.R[idx, 0]
    month, period = T.month[idx], T.period[idx]
    reach = T.hit_day[idx] <= HOLD

    def cell(m: np.ndarray) -> Dict:
        d, se = E135.mean_clustered(sell[m] - wait[m], month[m])
        return {"n": int(m.sum()), "sell": float(sell[m].mean()), "wait": float(wait[m].mean()), "d": d, "se": se,
                "hit": float(reach[m].mean() * 100.0), "lose": float((wait[m] < 0).mean() * 100.0),
                "big": float((wait[m] <= LOSS).mean() * 100.0),
                "nohit": float(wait[m][~reach[m]].mean()) if (~reach[m]).any() else float("nan")}

    out.update(cell(np.ones(len(idx), dtype=bool)))
    out["overnight"] = float((sell - T.gain[idx, k1 - 1]).mean())
    out["day"] = float(k1.mean())
    band = band_of(k1)
    out["bands"] = [{"band": f"{a}〜{b}日目", **cell(band == bi)} for bi, (a, b) in enumerate(BANDS) if (band == bi).any()]
    out["periods"] = [{"period": p, **cell(period == p)} for p in sorted(set(period))]
    big = [c for c in out["periods"] if c["n"] >= PERIOD_MIN_N]
    out["period_n"], out["period_ups"] = len(big), int(sum(c["d"] > 0 for c in big))
    return out


def freq_rule(T: Trades, plan: List[Dict], scene: np.ndarray, zone: Tuple[float, float] = ZONE) -> Tuple[np.ndarray, Dict]:
    """
    頻度の表の規則（参考）。期間ごとに、過去の取引の場面を「日の帯 × 含み益の帯（帯の真ん中で2つ）」のマスに分け、
    売った損益 − 待った損益 の平均が Z × SE を超えて正で、FREQ_MIN_N 場面以上あるマスを「売る」とする。
    返すのは（「売る」の表 (行, HOLD − 1), 期間ごとのマスの表）。
    """
    scene = np.asarray(scene, dtype=bool)
    mid = (zone[0] + zone[1]) / 2.0
    k = np.arange(1, HOLD)
    cell = band_of(k)[None, :] * 2 + (T.gain >= mid)
    d = T.R[:, 1:] - T.R[:, :1]
    sell = np.zeros(scene.shape, dtype=bool)
    tables: Dict[str, List[Dict]] = {}
    for sp in plan:
        past = sp["past"]
        table, picked = [], []
        for c in range(len(BANDS) * 2):
            m = scene[past] & (cell[past] == c)
            i, j = np.nonzero(m)
            mean, se = E135.mean_clustered(d[past][i, j], T.month[past][i])
            ok = bool(len(i) >= FREQ_MIN_N and np.isfinite(se) and mean > Z * se)
            a, b = BANDS[c // 2]
            table.append({"cell": f"{a}〜{b}日目・{'上' if c % 2 else '下'}の半分", "n": int(len(i)), "mean": mean, "se": se,
                          "picked": ok})
            if ok:
                picked.append(c)
        tables[sp["period"]] = table
        ev = sp["eval"]
        sell[ev] = scene[ev] & np.isin(cell[ev], picked)
    return sell, tables


# --------------------------------------------------------------------------- 一通り

def scene_arrays(T: Trades, scene: np.ndarray, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """rows の取引の場面の（行番号, 列番号）。"""
    m = np.asarray(scene, dtype=bool) & np.asarray(rows, dtype=bool)[:, None]
    return np.nonzero(m)


def base_rate(T: Trades, plan: List[Dict], scene: np.ndarray, key: str = "past") -> np.ndarray:
    """
    基準の確率（取引ごと）: その期間の過去の取引（key = "past_set" なら過去の同じ対象の取引。そこに場面が無ければ過去の取引の
    全部）の、同じ帯の場面で、指値に届いた割合。場面がどこにも無ければ NaN。
    """
    out = np.full(len(T), np.nan)
    reach = T.hit_day <= HOLD
    for sp in plan:
        for rows in (sp.get(key, sp["past"]), sp["past"]):
            i, _ = np.nonzero(scene[rows])
            if len(i):
                out[sp["eval"]] = float(reach[rows][i].mean())
                break
    return out


def judge_arm(T: Trades, rows: np.ndarray, scene: np.ndarray, pred: Dict[str, np.ndarray],
              noup: Optional[Dict[str, np.ndarray]], base: np.ndarray, n_perm: int, seed: int = 0) -> Dict:
    """
    1つの型・1つの対象・1つの帯の、判定1〜3 と順位の読み。下落期待値 = 今の含み益 − 待つ損益の期待値（正なら「売る」）。
    noup = 同じ事前分布の「更新なし」の予測（渡さなければ判定2 は出さない）。
    """
    i, j = scene_arrays(T, scene, rows)
    y = (T.hit_day[i] <= HOLD).astype(float)
    wait, gain, month = T.R[i, 0], T.gain[i, j], T.month[i]
    p, e, dn = pred["p"][i, j], pred["e"][i, j], pred["dn"][i, j]
    down = T.gain - pred["e"]
    ds = gain - e
    nan = float("nan")
    some = len(i) > 0
    real_dn, real_up = np.maximum(gain - wait, 0.0), np.maximum(wait - gain, 0.0)
    out = {"scenes": int(len(i)),
           "fit": judge_fit(p, y, e, wait, gain, base[i], month, dn),
           "update": judge_update(p, noup["p"][i, j], y, month) if noup is not None else None,
           "use": judge_use(T, rows, scene, scene & (down > 0), n_perm, seed),
           "rank": rank_reading(T, rows, scene, down),
           "down_mean": float(ds.mean()) if some else nan, "down_sd": float(ds.std()) if some else nan,
           "down_real": float((gain - wait).mean()) if some else nan,
           "sell_share": float((ds > 0).mean() * 100.0) if some else nan,
           "parts": {"dn": gap_cell("下がる分", dn, real_dn, month),
                     "up": gap_cell("上がる分", dn - ds, real_up, month)},
           "spread": {"prob": spread_reading(y, p, month), "down": spread_reading(real_dn, dn, month),
                      "up_by_down": spread_reading(real_up, dn, month),
                      "net_by_down": spread_reading(gain - wait, dn, month)},
           "loss_pred": float(pred["loss"][i, j].mean() * 100.0) if some else nan,
           "loss_real": float((wait < 0).mean() * 100.0) if some else nan,
           "mc_se": float(np.nanmean(pred["se"][i, j])) if some else nan}
    if noup is not None:
        v, v_se = E135.mean_clustered((e - wait) ** 2 - (noup["e"][i, j] - wait) ** 2, month)
        out["update_value"] = {"diff": v, "se": v_se}
    return out


def run(T: Trades, plan: List[Dict], sets: Dict[str, np.ndarray], judged: str = JUDGED, nus: Sequence[float] = NUS,
        lam: np.ndarray = LAM, eta: np.ndarray = ETA, workers: int = 1, pairs: int = N_PAIRS, seed: int = SIM_SEED,
        n_perm: int = N_PERM, all_sets: bool = True, arms: Sequence[Arm] = ARMS,
        zones: Sequence[Tuple[float, float]] = (ZONE,) + NEIGHBORS, min_set: int = MIN_PAST_SET,
        note: Callable[[str], None] = E._quiet) -> Dict:
    """
    一通り。sets = 対象の名前 → 取引の真偽（前向きの期間の中）。型の予測は、
      judged の取引        帯 ZONE の場面で arms の全部、参考の帯（zones の2つ目から）の場面で主の型と「更新なし」
      候補の全部の取引     all_sets が真のとき、帯 ZONE の場面で ARMS_ALL（事前分布は5つとも過去の取引の全部から）
    judged の一部になっている対象（通った行）は judged の予測をそのまま使う。ŝ が測れない取引は型に入れない。
    """
    arms = tuple(arms)
    if MAIN not in arms or NOUP not in arms:
        raise ValueError("主の型と「更新なし」は外せない")
    ok = np.isfinite(T.s)
    in_plan = np.zeros(len(T), dtype=bool)
    for sp in plan:
        in_plan[sp["eval"]] = True
    sets = {name: np.asarray(m, dtype=bool) & in_plan & ok for name, m in sets.items()}
    zones = tuple(zones)
    scenes = {z: scene_table(T, z) for z in zones}
    J = sets[judged]
    need: Dict[Arm, np.ndarray] = {a: scenes[ZONE] & J[:, None] for a in arms}
    for z in zones[1:]:
        for a in (MAIN, NOUP):
            need[a] = need[a] | (scenes[z] & J[:, None])
    wide = all_sets and E135.SET_ALL in sets
    if wide:
        for a in ARMS_ALL:
            need[a] = need.get(a, np.zeros_like(scenes[ZONE])) | (scenes[ZONE] & sets[E135.SET_ALL][:, None])
    models = run_models(T, plan, need, nus, lam, eta, workers, pairs, seed, min_set, note)
    note("型の予測を出した")
    pred = {a: models["pred"][arm_key(a)] for a in need}
    res: Dict = {"decided": {"zone": list(ZONE), "neighbors": [list(z) for z in zones[1:]], "judged": judged, "z": Z,
                             "z_group": Z_GROUP, "tol": TOL, "groups": GROUPS, "min_sold": MIN_SOLD, "n_perm": n_perm,
                             "perm_p": PERM_P, "pairs": pairs, "seed": seed, "nus": [E.nu_name(v) for v in nus],
                             "freq_min_n": FREQ_MIN_N, "limit": LIMIT, "hold": HOLD, "loss": LOSS, "min_past_set": min_set,
                             "arms": [arm_key(a) for a in arms], "main": arm_key(MAIN)},
                 "periods": [sp["period"] for sp in plan], "fit": models["fit"],
                 "counts": {"trades": int(len(T)), "no_scale": int((~ok).sum()),
                            "sets": {name: int(m.sum()) for name, m in sets.items()}},
                 "base": {}, "model": {}, "freq": {}, "neighbors": {}}
    for name, m in sets.items():
        res["base"][name] = {zone_name(z): zone_table(T, m, scenes[z]) for z in zones}
    base_set = base_rate(T, plan, scenes[ZONE], "past_set")
    res["model"][judged] = {arm_key(a): judge_arm(T, J, scenes[ZONE], pred[a], pred[NOUP] if a == MAIN else None, base_set,
                                                  n_perm, seed) for a in arms}
    note(f"{judged}: 判定の一式を当てた")
    for name, m in sets.items():
        if name == judged:
            continue
        if name == E135.SET_ALL:
            if not wide:
                continue
            base_all = base_rate(T, plan, scenes[ZONE], "past")
            res["model"][name] = {arm_key(a): judge_arm(T, m, scenes[ZONE], pred[a],
                                                        pred[ARMS_ALL[1]] if a == ARMS_ALL[0] else None, base_all, n_perm, seed)
                                  for a in ARMS_ALL}
        elif not (m & ~J).any():
            res["model"][name] = {arm_key(a): judge_arm(T, m, scenes[ZONE], pred[a], pred[NOUP] if a == MAIN else None,
                                                        base_set, n_perm, seed) for a in (MAIN, NOUP)}
        else:
            continue
        note(f"{name}: 判定の一式を当てた")
    sell_f, tables = freq_rule(T, plan, scenes[ZONE])
    res["freq"] = {"tables": tables, "use": {name: judge_use(T, m, scenes[ZONE], sell_f, n_perm, seed)
                                             for name, m in sets.items()}}
    for z in zones[1:]:
        bz = base_rate(T, plan, scenes[z], "past_set")
        res["neighbors"][zone_name(z)] = {arm_key(a): judge_arm(T, J, scenes[z], pred[a], pred[NOUP] if a == MAIN else None,
                                                                bz, n_perm, seed) for a in (MAIN, NOUP)}
    i, j = scene_arrays(T, scenes[ZONE], J)
    pl, pw = models["post_lam"][i, j], models["post_wide"][i, j]
    some = len(i) > 0
    res["posterior"] = {"lam_mean": float(np.nanmean(pl)) if some else float("nan"),
                        "lam_sd": float(np.nanstd(pl)) if some else float("nan"),
                        "wide_mean": float(np.nanmean(pw)) if some else float("nan"),
                        "drift_pct": float(np.nanmean(pl * T.s[i]) * 100.0) if some else float("nan"),
                        "drift_pct_sd": float(np.nanstd(pl * T.s[i]) * 100.0) if some else float("nan")}
    main = res["model"][judged][arm_key(MAIN)]
    res["verdict"] = {"fit": bool(main["fit"]["ok"]), "update": update_text(main["update"]), "use": main["use"]["text"],
                      "use_ok": bool(main["use"]["ok"])}
    return res


# --------------------------------------------------------------------------- 表示

def _num(x: float, d: int = 2, sign: bool = True) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _mark(ok: bool) -> str:
    return "○" if ok else "×"


def report_base(res: Dict) -> None:
    log("\n■ 1. 型を使わない数（参考。場面のある取引を「最初の場面の翌朝に一律に売る」と「待つ」で比べる）")
    for name, zones in res["base"].items():
        for zn, t in zones.items():
            if not t.get("trades"):
                log(f"  {name}・{zn}: 場面のある取引 0件")
                continue
            log(f"  {name}・{zn}: 場面のある取引 {t['trades']:,}件（場面 {t['scenes']:,}個・最初の場面は平均 {t['day']:.1f}日目）")
            log(f"    売る {_num(t['sell'])}%・待つ {_num(t['wait'])}%・差（売る − 待つ） {_num(t['d'])}pt（SE {_num(t['se'], 2, False)}）"
                f"・翌朝の寄りと終値の差 {_num(t['overnight'])}pt")
            log(f"    待ったとき: +{LIMIT:g}% に届いた {t['hit']:.1f}%・損で終わった {t['lose']:.1f}%・大きな負け {t['big']:.1f}%・"
                f"届かなかった取引の平均 {_num(t['nohit'])}%・差が正の期間 {t['period_ups']}/{t['period_n']}")
            for b in t["bands"]:
                log(f"      最初の場面が {b['band']}: {b['n']:,}件・届いた {b['hit']:.1f}%・差 {_num(b['d'])}pt（SE {_num(b['se'], 2, False)}）")


def _cells(cells: Sequence[Dict], scale: float) -> str:
    return " / ".join(f"{c['name']} 予測 {c['pred'] * scale:.2f}・実際 {c['real'] * scale:.2f}・差 {_num(c['gap'] * scale)}pt"
                      f"（線 ±{_num(c['line'] * scale, 2, False)}）{_mark(c['ok'])}" for c in cells)


def report_arm(title: str, a: Dict) -> None:
    f, u, w, r, parts = a["fit"], a["update"], a["use"], a["rank"], a["parts"]
    log(f"  {title}（場面 {a['scenes']:,}個）")
    log(f"    下落期待値（今の含み益 − 待つ損益の期待値）: 予測の平均 {_num(a['down_mean'])}pt・実際の平均 {_num(a['down_real'])}pt・"
        f"場面ごとの散らばり {_num(a['down_sd'], 2, False)}pt・「売る」（下落期待値が正）の場面 {a['sell_share']:.1f}%・"
        f"乱数の誤差 {_num(a['mc_se'], 3, False)}pt")
    log(f"      内訳（参考）: 下がる分 予測 {parts['dn']['pred']:.2f}・実際 {parts['dn']['real']:.2f}（差 {_num(parts['dn']['gap'])}pt・"
        f"SE {_num(parts['dn']['se'], 2, False)}） / 上がる分 予測 {parts['up']['pred']:.2f}・実際 {parts['up']['real']:.2f}"
        f"（差 {_num(parts['up']['gap'])}pt・SE {_num(parts['up']['se'], 2, False)}） / 損で終わる確率 予測 {a['loss_pred']:.1f}%・"
        f"実際 {a['loss_real']:.1f}%")
    log(f"    判定1 測れているか: {_mark(f['ok'])}（外れ {f['bad']}）")
    log("      届く確率: " + _cells(f["prob"], 100.0))
    log("      待つ損益: " + _cells(f["value"], 1.0))
    log("      下がる分: " + _cells(f["down"], 1.0))
    log(f"      Brier {f['brier']:.4f}（基準 {f['brier_base']:.4f}・差 {_num(f['dbrier'], 4)}・SE {_num(f['dbrier_se'], 4, False)}）"
        f"{_mark(f['ok_brier'])}")
    if u is not None:
        log(f"    判定2 更新は効くか: {update_text(u)}（Brier の差 {_num(u['diff'], 4)}・SE {_num(u['se'], 4, False)}・"
            f"差 ÷ SE {_num(u['z'])}）")
    log(f"    判定3 使えるか: {w['text']}（場面のある取引 {w['trades']:,}件のうち売った {w['sold']:,}件 = {_num(w['share'], 1, False)}%・"
        f"売った損益 − 待った損益 {_num(w['mean'])}pt・SE {_num(w['se'], 2, False)}・平均 ÷ SE {_num(w['z'])}・正の期間 {w['ups']}/{w['periods']}）")
    log(f"      でたらめとの比べ: 場面の単位 平均 {_num(w['null_scene'])}pt・p {_num(w['p_scene'], 4, False)} / "
        f"取引の単位 平均 {_num(w['null_trade'])}pt・p {_num(w['p_trade'], 4, False)}")
    log(f"      場面のある取引の全部でならした差 {_num(w['spread_mean'])}pt（SE {_num(w['spread_se'], 2, False)}）・"
        f"大きな負け 待つ {_num(w['loss_cur'], 1, False)}% → 規則 {_num(w['loss_new'], 1, False)}%・"
        f"一律に売ったときの差 {_num(w['all_mean'])}pt（SE {_num(w['all_se'], 2, False)}）")
    sp = a["spread"]
    log("      見分けの読み（参考。型の予測で3等分した、高い組 − 低い組 の実際の差）: "
        f"届く割合 {_num(sp['prob']['diff'] * 100.0)}pt（{_num(sp['prob']['z'])}SE） / "
        f"下がる分 {_num(sp['down']['diff'])}pt（{_num(sp['down']['z'])}SE） / "
        f"下がる分の予測で分けたときの上がる分 {_num(sp['up_by_down']['diff'])}pt（{_num(sp['up_by_down']['z'])}SE）・"
        f"差し引き（下がる分 − 上がる分） {_num(sp['net_by_down']['diff'])}pt（{_num(sp['net_by_down']['z'])}SE）")
    if r["cells"]:
        log("      順位の読み（参考）: " + " / ".join(
            f"組{c['tier']}（下落期待値 {_num(c['score'])}pt・{c['n']:,}件）売る − 待つ {_num(c['mean'])}pt（SE {_num(c['se'], 2, False)}）"
            for c in r["cells"]) + f" / 高い組 − 低い組 {_num(r['diff'])}pt（SE {_num(r['se'], 2, False)}・{_num(r['z'])}SE）")


def report(res: Dict) -> None:
    d = res["decided"]
    log("\n■ 0. 決めた数（期間ごと。過去の取引だけで決めた）")
    for p in res["periods"]:
        f = res["fit"][p]
        th, own = f["theta_all"], f["thetas"].get("t:mix", f["theta_all"])
        log(f"  {p}: 過去の取引 {f['n_past']:,}件（同じ対象 {f['n_past_set']:,}件"
            f"{'' if f['use_set'] else '。件数が足りないので、幅も過去の取引の全部から'}）・自由度 {E.nu_name(f['nu'])}・"
            f"向き μλ {_num(th[0], 3)}（σλ {th[1]:.3f}）・幅（過去の取引の全部） α {_num(th[2], 3)}・β {_num(th[3], 3)}・ση {th[4]:.3f}・"
            f"幅（同じ対象） α {_num(own[2], 3)}・β {_num(own[3], 3)}・ση {own[4]:.3f}")
        log(f"      形 {f['coef']['a']:.3f} + {f['coef']['b']:.3f} × exp(−j ÷ {f['coef']['c']:g})・高値の伸び κ {f['kappa']:.3f}"
            f"（参考の測り方 {_num(f['kappa_moment'], 3, False)}）・予測した場面 {f['scenes']:,}個")
    report_base(res)
    log(f"\n■ 2. 型の判定（帯 {zone_name(tuple(d['zone']))}。判定する対象は {d['judged']}・判定する型は {arm_name(MAIN)}）")
    names = {arm_key(a): arm_name(a) + ("【主】" if a == MAIN else "") for a in ARMS + ARMS_ALL}
    for name, arms in res["model"].items():
        log(f"\n  ● {name}" + ("（判定）" if name == d["judged"] else "（参考）"))
        for key, a in arms.items():
            report_arm(names[key], a)
    log("\n■ 3. 頻度の表の規則（参考。過去の取引の全部の場面で、売ったほうが 2SE を超えて良かったマスを「売る」とする）")
    for p, table in res["freq"]["tables"].items():
        picked = [c["cell"] for c in table if c["picked"]]
        log(f"  {p}: 「売る」のマス {'・'.join(picked) if picked else 'なし'}")
    for name, w in res["freq"]["use"].items():
        log(f"  {name}: {w['text']}（売った {w['sold']:,}/{w['trades']:,}件・売った損益 − 待った損益 {_num(w['mean'])}pt・"
            f"SE {_num(w['se'], 2, False)}・p 場面 {_num(w['p_scene'], 4, False)}・取引 {_num(w['p_trade'], 4, False)}）")
    log(f"\n■ 4. 参考の帯（{d['judged']}。主の型と、更新なし）")
    for zn, arms in res["neighbors"].items():
        for key, a in arms.items():
            report_arm(f"{zn}・{names[key]}", a)
    po = res["posterior"]
    log(f"\n■ 5. 事後分布（{d['judged']}の場面。主の型）: 向きの平均 {_num(po['lam_mean'], 3)}（ŝ の単位。1日あたり {_num(po['drift_pct'], 3)}%）・"
        f"場面ごとの散らばり {_num(po['lam_sd'], 3, False)}（{_num(po['drift_pct_sd'], 3, False)}%）・幅 e^η の平均 {_num(po['wide_mean'], 2, False)}")
    v = res["verdict"]
    log("\n■ 判定（" + d["judged"] + "・" + arm_name(MAIN) + "）")
    log(f"  判定1 測れているか: {'測れている' if v['fit'] else '測れていない'}")
    log(f"  判定2 日足の更新は効くか: {v['update']}")
    log(f"  判定3 使えるか: {v['use']}")


# --------------------------------------------------------------------------- 物差しの確かめ（作りものの世界）

def synth_world(n: int, seed: int, nu: float = WORLD_NU, kappa: float = WORLD_KAPPA, beta: float = E7.WORLD_BETA,
                revert: float = 0.0, gap: float = 0.0, near: float = 0.1, passed: float = 0.02,
                near_eta: float = WORLD_NEAR_ETA, near_lam: float = 0.0,
                mu_lam: float = WORLD["mu_lam"], sd_lam: float = WORLD["sd_lam"], mu_eta: float = WORLD["mu_eta"],
                sd_eta: float = WORLD["sd_eta"], sd_log_s: float = WORLD["sd_log_s"], min_past: int = MIN_PAST,
                start: str = "2021-05-06", end: str = "2026-10-30") -> Tuple[Trades, List[Dict], Dict[str, np.ndarray]]:
    """
    型の分かっている作りものの取引。選定日の終値から j 本目の日足は u_j = λ_i + e^{η_i} × d_j × （標準の t_ν）、
    η_i = mu_eta + beta × (ln ŝ_i − 平均) + 正規のぶれ、λ_i ~ 正規(mu_lam, sd_lam²)。高値は型のとおり
    （前日と当日の終値をつなぐ道の高値。伸びの倍率 kappa）。寄りは前日の終値から、その日の値動きの gap 倍だけ進んだところ
    （gap = 0 なら寄り = 前日の終値）。revert > 0 なら、j 本目の向きを、それまでの足の平均が mu_lam より上に出たぶんの
    revert 倍だけ下げる（上がった後は下がりやすい。型はこれを知らない）。
    対象は、取引ごとにでたらめに付けた印で決める（過去の取引にも同じ印が付く）: 惜しい帯以上 = 割合 near、通った行 = 割合
    passed（惜しい帯以上の一部）、候補の全部 = 全部。惜しい帯以上の取引は、幅 η に near_eta、向き λ に near_lam を足す。
    返す plan の past_set = 過去の惜しい帯以上の取引。
    """
    rng = np.random.default_rng(seed)
    days = np.array(pd.bdate_range(start, end)).astype("datetime64[D]")
    date = days[np.sort(rng.integers(0, len(days), size=n))]
    s = np.maximum(np.exp(np.log(WORLD["s_median"]) + sd_log_s * rng.standard_normal(n)), SCALE_FLOOR)
    ls = np.log(s)
    pick = np.random.default_rng([seed, 138]).random(n)
    member = pick < near
    eta_i = mu_eta + beta * (ls - ls.mean()) + sd_eta * rng.standard_normal(n) + near_eta * member
    lam_i = mu_lam + sd_lam * rng.standard_normal(n) + near_lam * member
    d = E7.world_shape(HOLD)
    z = rng.standard_normal((n, HOLD))
    w = np.ones((n, HOLD)) if np.isinf(nu) else rng.chisquare(nu, size=(n, HOLD)) / nu
    sd = s[:, None] * np.exp(eta_i)[:, None] * d[None, :] / np.sqrt(w)
    if revert > 0:
        r = np.empty((n, HOLD))
        for j in range(HOLD):
            past = r[:, :j].mean(axis=1) / s if j else np.full(n, mu_lam)
            r[:, j] = s * (lam_i - revert * (past - mu_lam)) + sd[:, j] * z[:, j]
    else:
        r = (s * lam_i)[:, None] + sd * z
    x = np.concatenate([np.zeros((n, 1)), np.cumsum(r, axis=1)], axis=1)
    y = rng.exponential(1.0, size=(n, HOLD)) * kappa * sd ** 2 / 2.0
    high = (x[:, :-1] + x[:, 1:] + np.sqrt((x[:, 1:] - x[:, :-1]) ** 2 + 4.0 * y)) / 2.0
    opn = x[:, :-1] + gap * r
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
    stamp_d = pd.to_datetime(date.astype("datetime64[ns]"))
    keys = pd.DataFrame({"Code": [f"S{i % 700:04d}" for i in range(n)], "Date": stamp_d, "_row": np.arange(n)})
    end_d = np.busday_offset(date, HOLD).astype("datetime64[ns]")
    P = E131.Paths(keys, Ow, Hw, Lw, Cw, np.full((n, width), 1000.0), np.ones((n, HOLD + 1)), np.full(n, 1000.0),
                   np.full(n, 2.0), end_d)
    plan, period = plan_from_dates(date.astype("datetime64[ns]"), end_d, min_past)
    for sp in plan:
        sp["past_set"] = sp["past"][member[sp["past"]]]
    month = (stamp_d.year * 12 + stamp_d.month).to_numpy()
    T = trades_from_paths(P, s, month, period)
    fwd = period != ""
    sets = {E135.SET_PASS: fwd & (pick < passed), E135.SET_NEAR: fwd & member, E135.SET_ALL: fwd}
    return T, plan, sets


#: 判定の出方の確かめに使う世界（どれも、対象の取引は幅が広い = WORLD_NEAR_ETA）
WORLDS: Tuple[Tuple[str, Dict], ...] = (
    ("型のとおりの世界（実験137 の数に近い。取引ごとの向きの違いは小さい）", {}),
    ("型のとおりで、取引ごとの向きの違いが大きい世界", {"sd_lam": 0.30, "mu_lam": -0.10}),
    ("上がった後は下がりやすい世界（型はこれを知らない）", {"revert": 0.3}),
    ("対象の取引だけ向きが上を向いている世界（主の型は、向きを過去の取引の全部から決めるので、これを知らない）",
     {"near_lam": 0.15}),
)
#: 判定の出方の確かめで、惜しい帯以上について並べる型
SELFCHECK_ARMS: Tuple[Arm, ...] = (MAIN, NOUP, ("t", "upd", "all"), ("t", "upd", "set"))


def brief(res: Dict, judged: str = JUDGED, arm: Arm = MAIN) -> Dict:
    """1回ぶんの判定の要約（物差しの確かめで数える）。"""
    a = res["model"][judged][arm_key(arm)]
    f = a["fit"]
    kinds = (("prob", TOL), ("value", 0.0), ("down", 0.0))
    cells = [(c, tol) for kind, tol in kinds for c in f[kind]]
    ratio = lambda c: c["gap"] / c["se"] if np.isfinite(c["se"]) and c["se"] > 0 else float("nan")      # noqa: E731
    worst = max((abs(ratio(c)) for c, _ in cells if np.isfinite(ratio(c))), default=float("nan"))
    z_brier = f["dbrier"] / f["dbrier_se"] if np.isfinite(f["dbrier_se"]) and f["dbrier_se"] > 0 else float("nan")
    # 線を変えたときに外れるマスの数（Brier を含む）。SE が出ないマスは、どの線でも外れに数える（判定と同じ）
    bad_at = {f"{z:g}": int(sum(not (np.isfinite(c["se"]) and abs(c["gap"]) <= max(z * c["se"], tol)) for c, tol in cells)
                            + (not (np.isfinite(f["dbrier_se"]) and f["dbrier"] <= z * f["dbrier_se"]))) for z in LINES}
    u, sp = a["use"], a["spread"]
    return {"fit": bool(f["ok"]), "bad": int(f["bad"]), "worst": float(worst),
            "z_prob": ratio(f["prob"][0]), "z_value": ratio(f["value"][0]), "z_down": ratio(f["down"][0]), "z_brier": z_brier,
            "gap_prob": f["prob"][0]["gap"], "gap_value": f["value"][0]["gap"], "gap_down": f["down"][0]["gap"],
            "line_prob": f["prob"][0]["line"], "line_value": f["value"][0]["line"], "line_down": f["down"][0]["line"],
            "down_mean": a["down_mean"], "down_real": a["down_real"],
            "update": update_text(a["update"]) if a["update"] is not None else "", "use": u["text"], "use_ok": bool(u["ok"]),
            "sold": int(u["sold"]), "trades": int(u["trades"]), "mean": u["mean"], "se": u["se"], "p_scene": u["p_scene"],
            "p_trade": u["p_trade"], "all_mean": u["all_mean"], "all_se": u["all_se"], "sell_share": a["sell_share"],
            "rank_z": a["rank"]["z"], "rank_diff": a["rank"]["diff"],
            "spread_prob_z": sp["prob"]["z"], "spread_down_z": sp["down"]["z"], "spread_net_z": sp["net_by_down"]["z"],
            "bad_at": bad_at}


def selfcheck(workers: int, n: int = 16000, seed: int = 138, nus: Sequence[float] = SELFCHECK_NUS,
              pairs: int = N_PAIRS, n_perm: int = N_PERM) -> Dict:
    """物差しの確かめ（判定の出方）。型の分かっている世界で同じ一式を回す。対象は候補の全部（件数が多い）と惜しい帯以上。"""
    out = {}
    for wi, (name, kw) in enumerate(WORLDS):
        t0 = time.time()
        T, plan, sets = synth_world(n, seed + wi, **kw)
        res = run(T, plan, sets, nus=nus, workers=workers, pairs=pairs, n_perm=n_perm, arms=SELFCHECK_ARMS,
                  zones=(ZONE,), note=E._quiet)
        log(f"\n● {name}（取引 {n:,}件・前向きの期間 {len(plan)}個・{time.time() - t0:.0f}秒）")
        f = res["fit"][res["periods"][-1]]
        th, own = f["theta_all"], f["thetas"]["t:mix"]
        log(f"  最後の期間に決めた数: 自由度 {E.nu_name(f['nu'])}・μλ {_num(th[0], 3)}・σλ {th[1]:.3f}・"
            f"幅（過去の取引の全部 {f['n_past']:,}件） α {_num(th[2], 3)}・β {_num(th[3], 3)}・ση {th[4]:.3f}・"
            f"幅（同じ対象 {f['n_past_set']:,}件） α {_num(own[2], 3)}・β {_num(own[3], 3)}・ση {own[4]:.3f}・κ {f['kappa']:.3f}")
        for sname, arms in ((E135.SET_ALL, ARMS_ALL), (JUDGED, SELFCHECK_ARMS)):
            t = res["base"][sname][zone_name(ZONE)]
            log(f"  {sname}: 場面のある取引 {t['trades']:,}件・一律に売る − 待つ {_num(t['d'])}pt（SE {_num(t['se'], 2, False)}）")
            for a in arms:
                report_arm(f"{sname}・{arm_name(a)}", res["model"][sname][arm_key(a)])
        out[name] = {"world": kw, "fit": res["fit"], "all": brief(res, E135.SET_ALL, ARMS_ALL[0]),
                     "judged": {arm_key(a): brief(res, JUDGED, a) for a in SELFCHECK_ARMS},
                     "base": {s: res["base"][s][zone_name(ZONE)] for s in (E135.SET_ALL, JUDGED)}}
    return out


def _ruler_one(job) -> Dict:
    seed, n, near, kw, nus, pairs, n_perm = job
    T, plan, sets = synth_world(n, seed, near=near, **kw)
    res = run(T, plan, sets, nus=nus, workers=1, pairs=pairs, n_perm=n_perm, all_sets=False, arms=(MAIN, NOUP),
              zones=(ZONE,))
    return brief(res)


def ruler(reps: int, workers: int, n: int = RULER_N, near: float = RULER_NEAR, seed: int = 3000,
          nus: Sequence[float] = (WORLD_NU,), pairs: int = N_PAIRS, n_perm: int = 2000) -> Dict:
    """
    物差しの確かめ（線）。型のとおりの世界（WORLDS の最初の2つ）を reps 回ずつ作り、惜しい帯以上の大きさの対象で、判定1 が
    偶然で外れる回数（線の候補ごと）・判定2 の出方・判定3 が「使える」になる回数を数える。自由度の候補は世界の自由度だけ
    （自由度の選び方は判定の出方の確かめで見る）。
    """
    out = {}
    for wi, (name, kw) in enumerate(WORLDS[:2]):
        jobs = [(seed + 1000 * wi + r, n, near, kw, tuple(nus), pairs, n_perm) for r in range(reps)]
        t0 = time.time()
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                runs = list(ex.map(_ruler_one, jobs))
        else:
            runs = [_ruler_one(j) for j in jobs]
        fit_bad = sum(not r["fit"] for r in runs)
        by_line = {f"{z:g}": sum(r["bad_at"][f"{z:g}"] > 0 for r in runs) for z in LINES}
        upd = {t: sum(r["update"] == t for r in runs) for t in ("効く", "どちらとも言えない", "悪くなる")}
        use = {}
        for r in runs:
            use[r["use"]] = use.get(r["use"], 0) + 1
        mean_of = lambda k: float(np.nanmean([r[k] for r in runs]))      # noqa: E731
        log(f"\n● {name}（{reps}回・{time.time() - t0:.0f}秒）")
        log(f"  場面のある取引 {mean_of('trades'):.0f}件・売った取引 {mean_of('sold'):.0f}件（「売る」の場面 {mean_of('sell_share'):.0f}%）")
        log(f"  判定1 が外れた {fit_bad}/{reps}回（線を変えたときに外れた回数: "
            + " / ".join(f"{z}SE {c}回" for z, c in by_line.items()) + "）")
        log(f"    全体のマスの 差 ÷ SE（回ごと）の平均: 届く確率 {_num(mean_of('z_prob'))}・待つ損益 {_num(mean_of('z_value'))}・"
            f"下がる分 {_num(mean_of('z_down'))}（差の平均 {_num(mean_of('gap_prob') * 100.0)}pt・{_num(mean_of('gap_value'))}pt・"
            f"{_num(mean_of('gap_down'))}pt）")
        log(f"    全体のマスの線の幅（回ごと）の平均: 届く確率 ±{_num(mean_of('line_prob') * 100.0, 2, False)}pt・"
            f"待つ損益 ±{_num(mean_of('line_value'), 2, False)}pt・下がる分 ±{_num(mean_of('line_down'), 2, False)}pt")
        log(f"    見分けの読み（高い組 − 低い組 が 2SE を超えて正になった回数）: 届く割合 "
            f"{sum(r['spread_prob_z'] > Z for r in runs)}回・下がる分 {sum(r['spread_down_z'] > Z for r in runs)}回・"
            f"差し引き {sum(r['spread_net_z'] > Z for r in runs)}回")
        log("  判定2: " + " / ".join(f"{t} {c}回" for t, c in upd.items()))
        log("  判定3: " + " / ".join(f"{t} {c}回" for t, c in use.items()))
        log(f"    p が {PERM_P} 以下になった回数: 場面の単位 {sum(r['p_scene'] <= PERM_P for r in runs)}回・"
            f"取引の単位 {sum(r['p_trade'] <= PERM_P for r in runs)}回")
        log(f"  売った損益 − 待った損益 の平均（回ごと）: 平均 {_num(mean_of('mean'))}pt・SE の平均 {_num(mean_of('se'), 2, False)}pt・"
            f"一律に売る − 待つ の平均 {_num(mean_of('all_mean'))}pt")
        log(f"  下落期待値の平均（回ごと）: 予測 {_num(mean_of('down_mean'))}pt・実際 {_num(mean_of('down_real'))}pt・"
            f"順位の読み（高い組 − 低い組）の平均 {_num(mean_of('rank_diff'))}pt（÷ SE の平均 {_num(mean_of('rank_z'))}）")
        out[name] = {"world": kw, "reps": reps, "fit_bad": fit_bad, "by_line": by_line, "update": upd, "use": use, "runs": runs}
    return out


#: 見つける力の確かめで仕込む合図の、先の知り方（差に足す雑音の大きさ。差の標準偏差の何倍か。小さいほどよく知っている）
POWER_NOISE: Tuple[float, ...] = (8.0, 4.0, 3.0, 2.0, 1.0)


def power(reps: int, n: int = RULER_N, near: float = RULER_NEAR, seed: int = 5000, n_perm: int = 2000,
          share: float = 0.5) -> List[Dict]:
    """
    物差しの確かめ（見つける力）。型のとおりの世界の惜しい帯以上で、場面のある取引の半分に「売る」の合図を仕込む。
    合図は、最初の場面の「売った損益 − 待った損益」に雑音を足した数の大きい順に付ける（雑音が小さいほど先をよく知っている）。
    型は回さない（判定3 の a・b・c だけを当てる）。返すのは、雑音の大きさごとの、合図の平均の差と「使える」になった割合。
    """
    out = []
    for noise in POWER_NOISE:
        hits, means, gains, alls, ses, counts = 0, [], [], [], [], []
        for r in range(reps):
            T, plan, sets = synth_world(n, seed + r, near=near)
            scene = scene_table(T)
            rows = sets[JUDGED]
            idx = np.flatnonzero(rows & scene.any(axis=1))
            k1 = first_day(scene[idx])
            d = T.R[idx, k1] - T.R[idx, 0]
            rng = np.random.default_rng([seed, r, int(noise * 10)])
            score = d + noise * d.std() * rng.standard_normal(len(d))
            top = np.argsort(-score)[:int(round(len(idx) * share))]
            sell = np.zeros(scene.shape, dtype=bool)
            sell[idx[top], k1[top] - 1] = True
            u = judge_use(T, rows, scene, sell, n_perm, seed + r)
            hits += int(u["ok"])
            means.append(u["mean"])
            gains.append(u["mean"] - u["all_mean"])
            alls.append(u["all_mean"])
            ses.append(u["se"])
            counts.append(u["trades"])
        out.append({"noise": noise, "reps": reps, "ok": hits, "mean": float(np.mean(means)), "gain": float(np.mean(gains)),
                    "all_mean": float(np.mean(alls)), "se": float(np.mean(ses)), "trades": float(np.mean(counts))})
        log(f"  雑音 {noise:g}倍: 合図で売った取引の「売る − 待つ」の平均 {_num(out[-1]['mean'])}pt"
            f"（一律に売るより {_num(out[-1]['gain'])}pt 良い。SE の平均 {_num(out[-1]['se'], 2, False)}pt・場面のある取引の平均 "
            f"{out[-1]['trades']:.0f}件）→「使える」 {hits}/{reps}回")
    return out


# --------------------------------------------------------------------------- 実データ

def load_real(data_dir: str) -> Tuple[Trades, List[Dict], Dict[str, np.ndarray], Dict]:
    """実データの取引の表・前向きの期間・対象。期間と百分位は実験134・135 と同じ（make_context）。"""
    df = E134.load_candidates(data_dir)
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
    s, floored = scale_at(P.keys, bars)
    del bars
    T = trades_from_paths(P, s, ctx["month"], ctx["period"], {"R": ctx["R"], "hit_day": ctx["hit_day"], "cur": ctx["cur"]})
    # 過去の同じ対象の取引 = 過去の取引のうち、その期間の過去の行の分布で付けた「規則の3本の百分位の最小」（実験134 の
    # forward_split の min_tr）が NEAR 以上の取引。選定日より後の値は使っていない（百分位は out-of-fold のスコアから）
    by_period = {sp["period"]: sp for sp in E134.forward_split(df, days, min_train=E134.MIN_TRAIN_ROWS)}
    plan = []
    for sp in ctx["splits"]:
        f = np.full(len(df), np.nan)
        f[by_period[sp["period"]]["tr"]] = by_period[sp["period"]]["min_tr"]
        past = sp["tr"]
        plan.append({"period": sp["period"], "past": past, "eval": sp["te"],
                     "past_set": past[f[ctx["row"][past]] >= E135.NEAR]})
    d = pd.to_datetime(P.keys["Date"])
    info = {"paths": pinfo, "same_as_live_track": same, "floored": int(floored.sum()), "no_scale": int((~np.isfinite(s)).sum()),
            "first": str(d.min().date()), "last": str(d.max().date()),
            "s_median": float(np.nanmedian(s)), "s_q": [float(v) for v in np.nanpercentile(s, [10, 90])]}
    return T, plan, ctx["sets"], info


def report_counts(T: Trades, plan: List[Dict], sets: Dict[str, np.ndarray], info: Dict) -> Dict:
    """件数（成績は出さない）。"""
    p = info["paths"]
    log("\n■ 確かめ（件数。成績は出さない）")
    log(f"  候補（6本の out-of-fold がそろう行）{p['rows']:,}件 → 値動きがそろう取引 {p['ok']:,}件（選定日の日足なし {p['no_bar']:,}・"
        f"20日目まで日足が無い {p['short']:,}・値の付かない日がある {p['gap']:,}）。選定日 {info['first']} 〜 {info['last']}")
    log(f"  今の売り方の損益が live_track.forward と一致 {info['same_as_live_track']:,} / {len(T):,}・"
        f"損益の表は e131_exit_rl.simulate と同じ")
    log(f"  ŝ が測れない取引 {info['no_scale']:,}件（型に入れない）・下限に当たった {info['floored']:,}件・"
        f"中央値 {info['s_median']:.4f}（10%点 {info['s_q'][0]:.4f}・90%点 {info['s_q'][1]:.4f}）")
    ok = np.isfinite(T.s)
    log(f"  前向きの期間 {len(plan)}個: " + " / ".join(
        f"{sp['period']}（過去 {int(ok[sp['past']].sum()):,}件・うち同じ対象 {int(ok[sp['past_set']].sum()):,}件・"
        f"測る {int(ok[sp['eval']].sum()):,}件）" for sp in plan))
    counts = {}
    for z in (ZONE,) + NEIGHBORS:
        sc = scene_table(T, z)
        counts[zone_name(z)] = {}
        for name, m in sets.items():
            mm = m & ok
            tr = int((mm & sc.any(axis=1)).sum())
            counts[zone_name(z)][name] = {"rows": int(mm.sum()), "trades": tr, "scenes": int(sc[mm].sum())}
        log(f"  帯 {zone_name(z)}: " + " / ".join(
            f"{name} {c['rows']:,}件のうち場面のある取引 {c['trades']:,}件（場面 {c['scenes']:,}個）" for name, c in counts[zone_name(z)].items()))
    return counts


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="実験138: +10% に届く前の +5〜8% の場面で、待つか売るかを日足のベイズ更新で見分けられるか")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--check-only", action="store_true", help="件数と確かめだけ（成績は出さない）")
    ap.add_argument("--selfcheck", action="store_true", help="物差しの確かめ（判定の出方。作りものの世界。実データは読まない）")
    ap.add_argument("--ruler", type=int, default=0, metavar="N", help="物差しの確かめ（線）: 型のとおりの世界を N 回ずつ（実データは読まない）")
    ap.add_argument("--power", type=int, default=0, metavar="N", help="物差しの確かめ（見つける力）: 合図を仕込んで N 回ずつ（実データは読まない）")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--pairs", type=int, default=N_PAIRS, help="先の値動きの乱数の対の数")
    ap.add_argument("--out", default=None, help="集計の書き出し先（既定は data-dir の e138.json）")
    args = ap.parse_args(argv)
    out_path = args.out or os.path.join(args.data_dir, "e138.json")

    log("=" * 78)
    log("実験138 +10% に届く前の「含み益 +5〜8% の場面」で、待つか・翌朝売るかを、買ってからの日足のベイズ更新で見分けられるか（検証だけ）")
    log(f"  場面: k日目（1〜{HOLD - 1}）の引けで指値に届いておらず、終値の含み益が {zone_name(ZONE)} / 判定の対象: {JUDGED} / "
        f"判定する型: {arm_name(MAIN)}")
    log(f"  判定1 は max({Z_GROUP:g}SE, {TOL * 100:g}pt)・判定2 は {Z:g}SE・判定3 は {MIN_SOLD}件以上・{Z:g}SE・でたらめ {N_PERM:,}回で p ≤ {PERM_P}")
    log("=" * 78)

    def write(res: Dict, suffix: str = "") -> None:
        path = os.path.splitext(out_path)[0] + suffix + ".json"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(E134._plain(res), fh, ensure_ascii=False, indent=1)
        stamp(f"集計を書いた: {path}")

    if args.selfcheck:
        log("\n■ 物差しの確かめ（判定の出方）: 型の分かっている作りものの世界（実データは読まない）")
        write(selfcheck(args.workers, pairs=args.pairs), "_selfcheck")
        return 0
    if args.ruler:
        log(f"\n■ 物差しの確かめ（線）: 型のとおりの世界を {args.ruler}回ずつ（実データは読まない）")
        write(ruler(args.ruler, args.workers, pairs=args.pairs), "_ruler")
        return 0
    if args.power:
        log(f"\n■ 物差しの確かめ（見つける力）: 先を少し知っている合図を仕込んで {args.power}回ずつ（実データは読まない）")
        write({"power": power(args.power)}, "_power")
        return 0

    T, plan, sets, info = load_real(args.data_dir)
    stamp(f"取引 {len(T):,}件を読んだ")
    counts = report_counts(T, plan, sets, info)
    if args.check_only:
        log("\n  （確かめだけ。成績は出していない）")
        return 0
    res = run(T, plan, sets, workers=args.workers, pairs=args.pairs, note=stamp)
    res["population"] = {"info": info, "scenes": counts}
    report(res)
    write(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
