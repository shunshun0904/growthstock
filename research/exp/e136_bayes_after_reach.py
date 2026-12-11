#!/usr/bin/env python3
"""
実験136: +10% に届いた銘柄の「その後の下落確率」を、日足が届くたびに事後分布を更新するベイズ推定で当てられるか。
値動きの型はコーシー分布（運用者の案）を主に置き、t 分布と正規分布を並べる
（検証だけ。本番の売りのルール・買いの規則・モデル・画面は変えない）。

運用者の依頼（2026-12-09）
  「今の本番稼働しているモデルの目的変数で正例（+10%上昇後の）となった銘柄の、その後（+10%上昇後の）の下落確率を予測したいです。
    コーシー分布でモデル化できないか考えています。」
  「イメージ、日足ないしは時間足がどんどん手にはいるので、ベイズ推定のみで枠組みで事後分布の推定とかできないか考えてます。」

回す前に決めたこと（運用者の選択 2026-12-09、AskUserQuestion。docs/MODEL_ADOPTION_RULES.md §109）
  測り始め    終値で +10% に届いた日（目的変数の「到達」と同じ定義: 候補の日の翌営業日の寄りを買値として、20営業日以内の
              終値が初めて買値の +10% 以上になった日）。その日の終値から測る。対象は届いた行の全部（後で正例になる行も、
              届いた後に崩れて負例になる行も入る）。「正例になった」と分かるのは 20営業日目なので、正例だけに絞ると
              先の値動きを知ったうえで選ぶことになる（先読み）
  下落の定義  N営業日後の終値が、測り始めの終値より X%以上安い。N = 5・10・20、X = 0・5・10 の 9マスを並べる
              （X = 0 は「測り始めの終値より安い」。同じ値は下落に数えない）
  足の種類    まず日足（2018年からの全期間）。成り立てば時間足に広げる（今回は測らない）
  使い道      持ち続けるかの判断（+10% に届いても売らずに持つ・指値を上げるかの材料）。下落確率と一緒に、持ち続けたときの
              値動き（平均・中央値・上げ下げの割合）も並べる

台本を作る段で決めたこと（成績を見る前。運用者には聞いていない。§109 に同じことを書いた）

対象
  候補は本番と同じ（78週高値を更新した日・ラベルが確定・流動性・市場区分・普通株）。build_dataset.build の候補を決める段と
  同じ関数を同じ順に通して日足だけから作り直し、本番の out-of-fold の行・ラベルと合うことを先に確かめる（--check-only）。
  事象 = 候補のうち、終値で +10% に届いた行。到達日を τ、その終値を P0 とする。次の行は外す（件数を出す）
    - 到達後 POST（30）本の行がまだ無い（データの終わり・上場廃止）
    - 到達後 30本のどこかに値の付かない日がある
    - 到達日までの 60本のうち、日足の値動き（終値の対数の差）が SCALE_MIN（40）本に満たない
  銘柄ごとの値動きの荒さ ŝ = 到達日までの 60本の日足の値動きの、四分位の幅 ÷ 2（下限 0.25%）。コーシー分布なら、この値が
  ちょうど分布の幅（尺度）になる。到達後の日足の値動きは ŝ で割って、銘柄をまたいで同じ物差しにそろえる（u = 値動き ÷ ŝ）

ベイズ推定の枠組み（3つの型で同じ作り。型だけが違う）
  到達後の日足 u_1, u_2, ... は、事象ごとの「位置 λ」と「幅 e^η」を持つ同じ分布から、互いに無関係に出てくると置く
      u_k ~ f_ν(λ, e^η)      f_ν は自由度 ν の t 分布。ν = 1 がコーシー分布、ν = ∞ が正規分布
  事前分布（到達日の時点。まだ到達後の足は無い）は、過去の事象から決める:
      λ ~ 正規(μλ, σλ²)、η ~ 正規(μη, ση²)。4つの数は、過去の事象の到達後 30本を使い、周辺尤度が最大になるように決める
      （経験ベイズ。EM 法）。過去 = その期間の最初の日より前に、到達後 30本が出そろっている事象
  事後分布は、(λ, η) の格子（λ: −1〜+1 を 0.025 刻み、η: −1.6〜+2.0 を 0.075 刻み）の上で、足が1本届くたびに
      事後 ∝ 事前 × 尤度  で更新する（共役な事前分布が無いので格子で数える。足した順に掛けるだけなので、何本目でも同じ作り）
  下落確率は、事後分布で重みを付けた「N本ぶんの値動きの和が線より下に来る確率」
      P(N本後の終値が X%以上安い) = Σ_格子 事後 × F_{ν,N}((ln(1 − X) ÷ ŝ − N λ) ÷ e^η)
      F_{ν,N} は、標準の t_ν を N個足した和の分布。コーシー（ν = 1）は和もコーシーで幅が N 倍、正規（ν = ∞）は幅が √N 倍
      （どちらも式で書ける）。そのほかの ν は式が無いので、乱数で 100万回足して表にする
  3つの型（腕）
      コーシー  ν = 1 に固定（運用者の案）
      t 分布    ν を {1, 1.5, 2, 3, 4, 5, 7, 10, 20, ∞} の中から、過去の事象の周辺尤度が一番高いものに期間ごとに決める
      正規      ν = ∞ に固定
  決める時点は 3つ: 到達日（到達後の足 0本 = 事前分布のまま）、5本後、10本後。5本後・10本後は、その時点の終値から
  N本後までを測る（下落の定義を、決める時点の終値に当てる）。「更新なし」= 同じ時点で事前分布のまま出した確率
  基準 = 過去の事象での実際の頻度を、そのまま全部の事象に言う（マスごと・期間ごとに1つの数）

前向きの測り方
  期間は半年（1〜6月・7〜12月。実験134・135 と同じ）。事象は到達日の属する期間で測り、事前分布・ν・基準・区切りは
  「過去」だけで決める。過去の事象が MIN_PAST（500）件に満たない期間は測らない。標準誤差は到達日の月でまとめる
  （MIN_PAST は、--check-only で事象の件数だけを見てから決めた。到達後の値動きは見ていない。1,000 にすると最初に測る期間が
    2021年の前半になり、2020年（急落と戻りの年）が測る期間から抜けるので、2020年の前半から測れる 500 にした）

判定（どれも前向きの期間の事象で）
  判定1「当たるか」（型ごと。27マス = 決める時点3 × N 3 × X 3）
      ① 予測の平均 − 実際の頻度 の絶対値が、max(3.5SE, 2ポイント) 以内
      ② Brier（予測と結果の差の2乗の平均）が、基準より 3.5SE を超えて悪くない
      27マスとも ①② を満たした型だけ「当たる」。27マスを同時に見るので、線は 2SE より広く取る。何倍にするかは、
      型の合っている作りものの世界で「合っている型が偶然で外れる回数」を数えて決めた（--ruler。実データは読まない。
      結果は §109-0）。3SE では合っている型でも 1割ほど外れ、3.5SE で 5% を下回ったので 3.5SE にした
      運用者の問い「コーシー分布でモデル化できないか」への答えは、コーシーの型の判定1
  判定2「更新は効くか」（型ごと。5本後と 10本後）
      事象ごとに 9マスの Brier の差（更新あり − 更新なし）を平均し、その平均が 5本後・10本後のどちらでも 2SE を超えて
      負なら「効く」。どちらかで 2SE を超えて正なら「悪くなる」。それ以外は「変わらない」
  判定3「持ち続けるかの判断の材料になるか」（到達日の時点。型に依らない）
      到達日には到達後の足がまだ無いので、どの型でも下落確率の順位は ŝ（到達前の値動きの荒さ）の順位と同じになる。
      そこで、過去の事象の ŝ の3等分の区切りで事象を分け、上（荒い）と下（穏やか）を比べる
        a  「10本後に 5%以上安い」の頻度が、上のほうが 2SE を超えて高い
        b  10本後までの値動きの平均が、上のほうが 2SE を超えて低い
      a と b → 「材料になる」（荒い銘柄は下がりやすく、平均の伸びも低い）
      a だけ → 「下落の起きやすさは見分けられるが、平均の伸びには差が無い」（b の逆が 2SE を超えたら「下がりやすいが
               平均の伸びは高い。危なさと見返りの交換で、どちらを持つかの材料にはならない」）
      a が無い → 「材料にならない」
      あわせて、事象の全部で、到達日の終値から N本後までの値動きの平均を出し、0 を 2SE 超えて上回れば「持ち続けると
      平均では伸びる」、下回れば「平均では下がる」、それ以外は「0 と区別できない」と書く

参考（判定に使わない）
  - 持ち続けたときの値動きの表（平均・中央値・+5%以上・+10%以上・下落の頻度）: 事象の全部、ŝ の3等分ごと、最終的な
    ラベルごと（正例だけに絞ると先読みになることの確かめ）、購入条件（3本とも 95 以上。実験134 と同じ前向きの百分位）を
    通った行
  - 買値から見た損益（到達日の終値から N本持った場合）と、今の売り方の +10%
  - 正例と確定した日（20営業日目）の終値から測った下落の頻度（正例に限る。先読みの無い「正例になった後」）
  - 自由度 ν ごとの当たり方（コーシーから正規までのどこが合うか）と、t 分布の型が選んだ ν
  - 判定1 の線を 3SE・4SE に変えたときの外れたマスの数（線の確かめ --ruler の後に足した。§109-0）
  - 型を N本ぶんの値動きに直接当てはめたとき（日足を足す仮定を使わない。更新もしない）
  - 足が届いて事後分布がどれだけ狭まるか（位置 λ・幅 η の事後分布の標準偏差 ÷ 事前分布の標準偏差。5本後・10本後）。
    質問の前に運用者に伝えた見込み「届く足が教えてくれるのは主に幅で、向きはほとんど分からない」の確かめ
  - 値動きの幅が N とともにどう広がるか（四分位の幅の伸び。独立なコーシーの和なら N の 1乗、分散が有限で独立なら 0.5乗）。
    同じく伝えた見込み「コーシーは幅が N 倍に広がるので、20本先の下落確率を大きく出しすぎる」の確かめ（判定1 のずれの向きにも出る）
  - 予測の確率で5つに分けたときの、予測と実際（決める時点ごと）、AUC

確かめ（本番の成績を見る前に回す。どれも、実際の事象の到達後の値動きは集計しない）
  --check-only  候補が本番の out-of-fold の行・ラベルと合うか、事象の件数、外した件数、前向きの期間の件数
  --ruler N     物差しの確かめ（判定1 の線）。型の合っている作りものの世界（コーシー・t・正規）を N 回ずつ作り、合っている型が
                偶然で外れる回数を、線の候補（3SE・3.5SE・4SE）ごとに数える。事象の数は実データに近い 5,600件と、
                少ない 1,500件の2通り
  --selfcheck   物差しの確かめ（判定の出方）。型の分かっている作りものの世界で同じ一式を回し、合っている型が判定1 を
                通り、合っていない型が落ちるか。銘柄ごとの違いが無い世界で判定2 が「効く」にならないか。荒い銘柄ほど
                伸びが低い世界で判定3 が「材料になる」になるか

結果を見た後に足した集計（--after。判定に使わない。§109-1 の結果を見てから足した。判定の線・予測の計算は変えていない）
  t 分布・正規の型が、5本後・10本後に更新すると下落確率を 2〜4pt 大きく出しすぎた。その理由を見るための集計
  - 到達後の日足の大きさ（四分位の幅 ÷ 2）が、到達後の本数とともにどう変わるか（ŝ の何倍か。ŝ の3等分ごとにも）
  - 到達後の最初の 5本の向きと、その後の向き
  - 下落確率（正規の型・前向き）で測る事象を3等分したときの、上と下の下落の頻度・平均の伸び（判定3 と同じ物差しを、
    5本後・10本後に更新した確率にも当てる。判定3 そのものは到達日の時点だけ）
  - 到達日の年ごとの下落の頻度と、基準（過去の頻度）− 実際の頻度（過去と測る期間で、下落の起きやすさが違ったか）
  - 同じ事象で事前分布を決めて、同じ事象で測る（前向きではない。過去と測る期間の違いを取り除いて、型の置き方から来る
    ずれだけを見る）。正規の型では、到達後 k 本目の足の幅を e^η × d_k と置いた場合も並べる（d_k = k 本目の日足の大きさの形。
    本数ごとの値と、a + b × exp(−k ÷ c) でなめらかにした値）
  結果に合わせて作った集計で、同じ事象で形も事前分布も決めているので、「形を入れれば当たる」ことの確かめにはならない
  （それは別の実験で、回す前に決めて前向きに測る）

読むときの注意（回す前から分かっていること）
  - 今の売り方は +10% の指値（日中の高値で届けば売れる）なので、終値で +10% に届いた日には必ずもう売れている。
    「到達日の終値から持ち続ける」は今の売り方には無い仮の話で、売りのルールを変えるなら別に売買の成績で確かめる
  - 「日足は互いに無関係で、同じ分布から出る」は置いた仮定。実際の値動きは荒い日が続きやすい。合わなければ判定1 に出る
  - 同じ銘柄の事象は、到達後 30本の窓が重なることがある（件数を出す）。標準誤差は月でまとめて、重なりと地合いを受ける
  - 対象は候補の全部で、本番で実際に買った銘柄ではない（購入条件を通った行は参考に並べる。件数は少ない）
  - 売買の費用・税は入れていない

公開ログには集計だけ（件数・平均・割合）。銘柄・日付ごとの値は出さない。

    exp=e136_bayes_after_reach.py --check-only   # 候補と事象の件数だけ（到達後の値動きは集計しない）
    exp=e136_bayes_after_reach.py --ruler 48     # 物差しの確かめ（判定1 の線。作りものの世界）
    exp=e136_bayes_after_reach.py --selfcheck    # 物差しの確かめ（判定の出方。作りものの世界）
    exp=e136_bayes_after_reach.py                # 全部（最大 6GB）
    exp=e136_bayes_after_reach.py --after        # 結果を見た後に足した集計だけ（判定に使わない）
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import io
import json
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import gammaln, ndtr, stdtr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as B  # noqa: E402
import e134_cluster_candidates as E134  # noqa: E402
import label_specs as LS  # noqa: E402
import model_artifacts as MA  # noqa: E402

# --------------------------------------------------------------------------- 決めたこと（回す前。§109）

SPEC = LS.for_model(LS.BASE_MODELS[0])
#: 到達の線（買値の +10%）と、到達を探す営業日数（本番の目的変数と同じ）
REACH = float(SPEC["threshold"])
HORIZON = int(SPEC["horizon"])
#: 決める時点（到達後の足の本数）・先の本数 N・下落の線 X
STEPS: Tuple[int, ...] = (0, 5, 10)
AHEAD: Tuple[int, ...] = (5, 10, 20)
DROPS: Tuple[float, ...] = (0.0, 0.05, 0.10)
CELLS: List[Tuple[int, float]] = [(n, x) for n in AHEAD for x in DROPS]
#: 到達後に要る足の本数（一番遅い決める時点 + 一番長い N）
POST = max(STEPS) + max(AHEAD)
#: 値動きの荒さ ŝ: 到達日までの SCALE_BARS 本の日足の値動きの四分位の幅 ÷ 2。値のある本数が SCALE_MIN に満たなければ外す
SCALE_BARS = 60
SCALE_MIN = 40
SCALE_FLOOR = 0.0025
#: 自由度の候補（1 = コーシー、inf = 正規）
NUS: Tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0, float("inf"))
#: 事後分布を数える格子（λ = 位置、η = 幅の対数。どちらも ŝ で割った物差し）
LAM = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.025), 6)
ETA = np.round(np.arange(-1.6, 2.0 + 1e-9, 0.075), 6)
#: 事前分布の4つの数（μλ, σλ, μη, ση）の出発点と、取りうる範囲（格子からはみ出さない範囲）
THETA0: Tuple[float, float, float, float] = (0.0, 0.10, 0.0, 0.50)
MU_LAM = (-0.5, 0.5)
SD_LAM = (0.01, 0.33)
MU_ETA = (-1.0, 1.4)
SD_ETA = (0.02, 1.20)
#: 事前分布に混ぜる一様な重み（事前分布から極端に外れた事象で確率が 0 になり、計算が止まるのを避ける）
PRIOR_EPS = 1e-6
#: EM 法の止め方（4つの数の動きがこの値より小さくなったら止める・回数の上限）
EM_TOL = 1e-5
EM_MAX = 400
#: 前向きに測る期間に要る過去の事象の数（件数だけを見て決めた。2020年の前半から測れる数）
MIN_PAST = 500
#: 判定の線: 2SE（判定2・3）、27マスを同時に見る判定1 は 3.5SE（作りものの世界での確かめ --ruler で決めた）、
#: 予測の平均のずれの許す幅（2ポイント）
Z = 2.0
Z_CELLS = 3.5
TOL = 0.02
#: 物差しの確かめ（--ruler）で並べる線の候補（Z_CELLS はこの中から決めた）。結果にも、線ごとの外れたマスの数を参考に並べる
RULER_LINES: Tuple[float, ...] = (3.0, 3.5, 4.0)
#: 判定3 で見るマス（10本後に 5%以上安い）
KEY: Tuple[int, float] = (10, 0.05)
#: t 分布の和の表（乱数の回数・種・表の点の数）
MC_DRAWS = 1_000_000
MC_SEED = 0
MC_POINTS = 20_000
#: 型（腕）
ARMS: Tuple[str, ...] = ("cauchy", "t", "normal")
ARM_JA = {"cauchy": "コーシー", "t": "t 分布", "normal": "正規"}
#: 値の比べ方の許す誤差（本番のラベルと同じ）
EPS = float(LS.NUMERIC_TOLERANCE)

DATA_DIR = B.DATA_DIR
PANEL_COLS = ["Code", "Date", "open", "close", "is_fresh_break", "label", "high52w", "tv_ma20",
              "future_rise", "end_level", "uptrend_end", "entry_price"]

T0 = time.time()


def log(msg: str = "") -> None:
    print(msg, flush=True)


def stamp(msg: str) -> None:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    log(f"[{time.time() - T0:5.0f}s・最大 {peak:.1f}GB] {msg}")


def _quiet(msg: str) -> None:
    """途中の表示を出さないときの置き場。"""


# --------------------------------------------------------------------------- 候補（本番と同じ作り方）と日足

def candidate_panel(data_dir: str = DATA_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """
    本番と同じ候補と、全銘柄の日足（銘柄・日付の順）。

    build_dataset.build の「候補を決める段」だけを、同じ関数・同じ順で通す（日足 → 78週高値の更新日 → ラベル →
    ラベルが確定・78週の履歴がある・流動性 → 市場区分で ETF・REIT 等を外す → 普通株）。決算・指標の結合はしない
    （候補の行は決算に依らない。全部を作ると 16GB の機械ではメモリが足りない）。本番と合うかは oof_match で確かめる。

    返すのは (日足: Code・Date・open・close, 候補: Code・Date・row = 日足の行の位置・y = 本番のラベル, 絞り込みの件数)。
    """
    with contextlib.redirect_stdout(io.StringIO()):
        bars = B.load_parts("bars", data_dir)
        gm = B.general_market_start(bars, B.load_market_segments(data_dir))
        start = gm.loc[gm["tpm"]].set_index("Code")["start"] if B.GENERAL_MARKET_START else None
        df = B.price_panel(bars, start=start)
        del bars
        df = B.mark_new_highs(df)
        df = B.attach_rise_label(df)
    df = df[PANEL_COLS]
    s = df[df["is_fresh_break"] == True]  # noqa: E712
    funnel = {"fresh": len(s)}
    s = s[s["label"].notna()]
    funnel["labeled"] = len(s)
    s = s[s["high52w"].notna()]
    if B.MIN_TRADING_VALUE is not None:
        s = s[s["tv_ma20"] >= B.MIN_TRADING_VALUE]
    funnel["liquid"] = len(s)
    s = s.assign(row=s.index.to_numpy(), Code=s["Code"].astype(str))
    paths = sorted(glob.glob(os.path.join(data_dir, "master_hist_*.parquet")))
    with contextlib.redirect_stdout(io.StringIO()):
        if paths:
            mh = pd.concat([pd.read_parquet(x, columns=["Date", "Code", "Mkt"]) for x in paths], ignore_index=True)
            mh["Date"] = pd.to_datetime(mh["Date"])
            mh["Code"] = mh["Code"].astype(str)
            mh = mh.dropna(subset=["Date", "Code"]).sort_values("Date").drop_duplicates(["Date", "Code"], keep="last")
            s = pd.merge_asof(s.sort_values("Date"), mh, on="Date", by="Code", direction="backward")
            s["mkt_code"] = B.encode_category(s["Mkt"], "Mkt")
        else:
            s = s.sort_values("Date").assign(mkt_code=np.nan)
        s = B.drop_excluded_markets(s)
        funnel["market"] = len(s)
        s = B.drop_non_common_shares(s)
        funnel["common"] = len(s)
    s = s.assign(y=LS.labels(s, LS.BASE_MODELS[0]).to_numpy())
    cands = s[["Code", "Date", "row", "y"]].reset_index(drop=True)
    return df[["Code", "Date", "open", "close"]], cands, funnel


def oof_match(cands: pd.DataFrame, data_dir: str = DATA_DIR) -> Optional[Dict]:
    """作り直した候補が、本番の out-of-fold（基準モデル）の行・ラベルと合うか。out-of-fold が無ければ None。"""
    path = os.path.join(data_dir, MA.filename(LS.BASE_MODELS[0], "oof"))
    if not os.path.exists(path):
        return None
    o = pd.read_parquet(path, columns=["Code", "Date", "label"])
    o["Code"] = o["Code"].astype(str)
    o["Date"] = pd.to_datetime(o["Date"])
    lo, hi = o["Date"].min(), o["Date"].max()
    mine = cands[(cands["Date"] >= lo) & (cands["Date"] <= hi)]
    m = o.merge(mine[["Code", "Date", "y"]], on=["Code", "Date"], how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    return {"from": lo, "to": hi, "oof": len(o), "mine": len(mine), "both": len(both),
            "oof_only": int((m["_merge"] == "left_only").sum()), "mine_only": int((m["_merge"] == "right_only").sum()),
            "label_same": int((both["label"].astype(float) == both["y"].astype(float)).sum())}


# --------------------------------------------------------------------------- 事象（終値で +10% に届いた行）

@dataclass
class Events:
    """
    事象の表（1行 = 終値で +10% に届いた候補）。銘柄・日付は公開しない（重なりの数え上げと、購入条件を通った行との
    突き合わせにだけ使う）。
    """
    code: np.ndarray      # 銘柄
    base: np.ndarray      # 候補の日（datetime64[ns]）
    tau: np.ndarray       # 到達日
    done: np.ndarray      # 到達日の POST 本後の日（この日の引けで、到達後の値動きが出そろう）
    pos: np.ndarray       # 到達日の、日足の表の中での行の位置（同じ銘柄の窓の重なりを数えるため）
    k: np.ndarray         # 到達までの本数（1〜HORIZON）
    s: np.ndarray         # 到達日までの値動きの荒さ ŝ
    path: np.ndarray      # (行, POST + 1) 到達日の終値を 1 とした終値の並び
    over: np.ndarray      # 到達日の終値 ÷ 買値 − 1
    y: np.ndarray         # 本番のラベル（+10% の正例 = 1）
    floored: np.ndarray   # ŝ が下限に当たった

    def __len__(self) -> int:
        return len(self.s)

    @property
    def u(self) -> np.ndarray:
        """到達後の日足の値動き（終値の対数の差）÷ ŝ。(行, POST)。"""
        return np.diff(np.log(self.path), axis=1) / self.s[:, None]

    def take(self, rows) -> "Events":
        rows = np.asarray(rows)
        return Events(**{f: getattr(self, f)[rows] for f in self.__dataclass_fields__})


def _runs(ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """銘柄ごとにまとまった並びで、行ごとの「その銘柄の最初の行・最後の行」の位置。"""
    n = len(ids)
    change = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change - 1, [n - 1]])
    run = np.zeros(n, dtype=np.int64)
    run[change] = 1
    run = np.cumsum(run)
    return starts[run], ends[run]


def _window(values: np.ndarray, rows: np.ndarray, offsets: np.ndarray, first: np.ndarray, last: np.ndarray):
    """rows[i] + offsets[j] の行の値（その銘柄の行の外は NaN）と、行があるかの真偽。"""
    idx = rows[:, None] + offsets[None, :]
    ok = (idx >= first[rows][:, None]) & (idx <= last[rows][:, None])
    return np.where(ok, values[np.clip(idx, 0, len(values) - 1)], np.nan), ok


def reached(rise: np.ndarray) -> np.ndarray:
    """買値からの上昇率が到達の線（+10%）以上か（本番のラベルと同じ許す誤差）。欠測は届いていない。"""
    with np.errstate(invalid="ignore"):
        return np.isfinite(rise) & ((rise >= REACH) | np.isclose(rise, REACH, rtol=0, atol=EPS))


def scale_of(lr: np.ndarray) -> np.ndarray:
    """日足の値動き lr（(行, 本数)。欠測は NaN）の四分位の幅 ÷ 2。"""
    if len(lr) == 0:
        return np.zeros(0)
    q = np.nanpercentile(lr, [75, 25], axis=1)
    return (q[0] - q[1]) / 2.0


def build_events(panel: pd.DataFrame, cands: pd.DataFrame) -> Tuple[Events, Dict[str, int]]:
    """
    日足（Code・Date・open・close。銘柄・日付の順）と候補（row = 日足の行の位置・y）から事象を作る。

    買値 = 候補の日の翌営業日（その銘柄の次の行）の寄り。到達日 = 1〜HORIZON 本先で、終値が初めて買値の +10% 以上になった行
    （本番の目的変数の「到達」と同じ。値の付かない日は飛ばす）。到達日より後の値は、到達日・ŝ を決めるのに使わない。
    """
    code = panel["Code"].to_numpy()
    date = panel["Date"].to_numpy(dtype="datetime64[ns]")
    op = panel["open"].to_numpy(dtype=float)
    cl = panel["close"].to_numpy(dtype=float)
    first, last = _runs(pd.factorize(code)[0])
    r = cands["row"].to_numpy(dtype=np.int64)
    y = cands["y"].to_numpy(dtype=float)

    entry = np.where(r + 1 <= last[r], op[np.minimum(r + 1, len(op) - 1)], np.nan)
    ahead, _ = _window(cl, r, np.arange(1, HORIZON + 1), first, last)
    with np.errstate(invalid="ignore", divide="ignore"):
        hit = reached(ahead / entry[:, None] - 1.0)
    got = hit.any(axis=1)
    counts = {"candidates": len(r), "reached": int(got.sum()), "positives": int((y == 1).sum()),
              "positives_reached": int((got & (y == 1)).sum())}

    r, y, entry = r[got], y[got], entry[got]
    k = hit[got].argmax(axis=1) + 1
    tau = r + k
    after, has_row = _window(cl, tau, np.arange(0, POST + 1), first, last)
    short = ~has_row.all(axis=1)
    with np.errstate(invalid="ignore"):
        priced = np.isfinite(after).all(axis=1) & (np.nan_to_num(after, nan=1.0) > 0).all(axis=1)
    gap = ~short & ~priced
    before, _ = _window(cl, tau, np.arange(-SCALE_BARS, 1), first, last)
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.diff(np.log(before), axis=1)
    lr[~np.isfinite(lr)] = np.nan
    thin = np.isfinite(lr).sum(axis=1) < SCALE_MIN
    keep = ~short & ~gap & ~thin
    counts.update(short=int(short.sum()), gap=int(gap.sum()), thin=int((~short & ~gap & thin).sum()))

    order = np.flatnonzero(keep)
    order = order[np.lexsort((code[tau[order]].astype(str), date[tau[order]]))]
    raw = scale_of(lr[order])
    s = np.maximum(raw, SCALE_FLOOR)
    p = after[order]
    ev = Events(code=code[tau[order]].astype(str), base=date[r[order]], tau=date[tau[order]], done=date[tau[order] + POST],
                pos=tau[order], k=k[order], s=s, path=p / p[:, :1], over=p[:, 0] / entry[order] - 1.0, y=y[order],
                floored=raw < SCALE_FLOOR)
    counts.update(events=len(ev), floored=int(ev.floored.sum()))
    return ev, counts


def overlap_count(ev: Events) -> int:
    """同じ銘柄のほかの事象と、到達後 POST 本の窓が重なる事象の数。"""
    order = np.lexsort((ev.pos, ev.code))
    c, p = ev.code[order], ev.pos[order]
    near = (c[1:] == c[:-1]) & (p[1:] - p[:-1] <= POST)
    hit = np.zeros(len(ev), dtype=bool)
    hit[1:] |= near
    hit[:-1] |= near
    return int(hit.sum())


def dropped(r: np.ndarray, drop: float) -> np.ndarray:
    """値動き r（終値 ÷ 測り始めの終値 − 1）が「drop 以上安い」か。drop = 0 は「安い」（同じ値は数えない）。"""
    r = np.asarray(r, dtype=float)
    return r < -EPS if drop == 0 else r <= -drop + EPS


def outcomes(ev: Events) -> Tuple[np.ndarray, np.ndarray]:
    """
    決める時点ごとの結果。Y[時点, マス, 行] = 下落したか、R[時点, N, 行] = N本後までの値動き
    （決める時点の終値から N本後の終値まで）。
    """
    n = len(ev)
    Y = np.zeros((len(STEPS), len(CELLS), n), dtype=bool)
    R = np.zeros((len(STEPS), len(AHEAD), n))
    for ji, j in enumerate(STEPS):
        for ni, a in enumerate(AHEAD):
            R[ji, ni] = ev.path[:, j + a] / ev.path[:, j] - 1.0
            for xi, x in enumerate(DROPS):
                Y[ji, ni * len(DROPS) + xi] = dropped(R[ji, ni], x)
    return Y, R


def months(d: np.ndarray) -> np.ndarray:
    """日付の月（標準誤差をまとめる単位）。"""
    return np.asarray(d, dtype="datetime64[ns]").astype("datetime64[M]").astype(np.int64)


def forward_plan(ev: Events, min_past: int = MIN_PAST) -> List[Dict]:
    """
    半年ごとの測る期間と、その「過去」。事象は到達日の属する期間で測る。過去 = 期間の最初の日より前に、到達後 POST 本が
    出そろっている事象。過去が min_past 件に満たない期間は入れない。
    """
    labels = np.array([E134.period_of(d) for d in ev.tau], dtype=object)
    out = []
    for p in sorted(set(labels)):
        start = np.datetime64(E134.period_start(p), "ns")
        past = np.flatnonzero(ev.done < start)
        if len(past) < min_past:
            continue
        out.append({"period": p, "past": past, "eval": np.flatnonzero(labels == p)})
    return out


# --------------------------------------------------------------------------- 型（t 分布の族）と格子の上のベイズ更新

def log_pdf(z: np.ndarray, nu: float) -> np.ndarray:
    """標準の t_ν の対数密度（ν = 1 はコーシー、ν = inf は正規）。z の型（float32 / float64）のまま返す。"""
    if np.isinf(nu):
        return -0.5 * z * z - float(0.5 * np.log(2.0 * np.pi))
    c = float(gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(nu * np.pi))
    return c - float(0.5 * (nu + 1.0)) * np.log(1.0 + z * z / float(nu))


def grid_axes(lam: np.ndarray = LAM, eta: np.ndarray = ETA) -> Tuple[np.ndarray, np.ndarray]:
    """格子の点ごとの (λ, η)。点の番号 = λ の番号 × len(eta) + η の番号。"""
    return np.repeat(lam, len(eta)), np.tile(eta, len(lam))


def loglik(u: np.ndarray, nu: float, lam: np.ndarray = LAM, eta: np.ndarray = ETA,
           counts: Sequence[int] = (5, 10, POST), chunk: int = 1024) -> Dict[int, np.ndarray]:
    """
    行ごと・格子の点ごとの対数尤度。counts の本数ごとに、先頭からその本数ぶんの足だけを使った値を返す
    （(行, 格子の点) の float32）。c 本ぶんの値は、c + 1 本目より後の足に依らない。
    """
    u = np.asarray(u, dtype=np.float32)
    n = len(u)
    want = sorted({int(c) for c in counts if c > 0})
    if want and want[-1] > u.shape[1]:
        raise ValueError(f"足が {u.shape[1]}本しか無いのに {want[-1]}本ぶんを求めた")
    L, E = len(lam), len(eta)
    lam32, eta32, inv = lam.astype(np.float32), eta.astype(np.float32), np.exp(-eta).astype(np.float32)
    out = {c: np.empty((n, L * E), dtype=np.float32) for c in want}
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        acc = np.zeros((b - a, L, E), dtype=np.float32)
        for kk in range(want[-1] if want else 0):
            z = (u[a:b, kk, None] - lam32[None, :])[:, :, None] * inv[None, None, :]
            acc += log_pdf(z, nu)
            if kk + 1 in out:
                out[kk + 1][a:b] = (acc - np.float32(kk + 1) * eta32[None, None, :]).reshape(b - a, L * E)
    return out


def cell_weights(grid: np.ndarray, mu: float, sd: float) -> np.ndarray:
    """正規(mu, sd²) が、格子の点のあいだで区切ったますに落とす重み（両端のますは外側の全部を受ける）。"""
    edges = np.concatenate([[-np.inf], (grid[1:] + grid[:-1]) / 2.0, [np.inf]])
    w = np.diff(ndtr((edges - mu) / sd))
    return w / w.sum()


def prior_weights(theta: Sequence[float], lam: np.ndarray = LAM, eta: np.ndarray = ETA) -> np.ndarray:
    """事前分布の、格子の点ごとの重み（λ と η は無関係。PRIOR_EPS だけ一様な重みを混ぜる）。"""
    core = np.outer(cell_weights(lam, theta[0], theta[1]), cell_weights(eta, theta[2], theta[3])).ravel()
    return (1.0 - PRIOR_EPS) * core + PRIOR_EPS / core.size


def posterior(w: np.ndarray, ll: np.ndarray) -> np.ndarray:
    """事前の重み w（格子の点）と対数尤度 ll（(行, 格子の点)）から、行ごとの事後の重み（事後 ∝ 事前 × 尤度）。"""
    a = np.exp((ll - ll.max(axis=1, keepdims=True)).astype(np.float64)) * w[None, :]
    return a / a.sum(axis=1, keepdims=True)


def grid_sd(w: np.ndarray, lam: np.ndarray = LAM, eta: np.ndarray = ETA) -> Tuple[float, float]:
    """
    格子の重み（1次元 = 事前分布、2次元 = 行ごとの事後分布）の、位置 λ と幅の対数 η の標準偏差（行の平均）。
    足が届いて事後分布がどれだけ狭まったかを見るのに使う。
    """
    p = np.atleast_2d(w).reshape(-1, len(lam), len(eta))
    out = []
    for marg, grid in ((p.sum(axis=2), lam), (p.sum(axis=1), eta)):
        mean = marg @ grid
        var = marg @ (grid ** 2) - mean ** 2
        out.append(float(np.sqrt(np.maximum(var, 0.0)).mean()))
    return out[0], out[1]


def fit_prior(ll: np.ndarray, lam: np.ndarray = LAM, eta: np.ndarray = ETA, init: Sequence[float] = THETA0,
              tol: float = EM_TOL, max_iter: int = EM_MAX) -> Tuple[np.ndarray, float, int]:
    """
    過去の事象の対数尤度 ll（(行, 格子の点)）から、事前分布の4つの数（μλ, σλ, μη, ση）を周辺尤度の最大化で決める（EM 法）。

    E: いまの事前分布での、事象ごとの事後分布（一様な混ぜものの持ち分は除く）。
    M: 事後分布の平均と散らばりを事象で平均して、4つの数を置き直す。
    返すのは (4つの数, 1事象あたりの周辺対数尤度, 回した回数)。
    """
    n = len(ll)
    L, E = len(lam), len(eta)
    top = ll.max(axis=1)
    A3 = np.exp(ll - top[:, None]).reshape(n, L, E)
    A3t = np.ascontiguousarray(A3.transpose(0, 2, 1))
    flat = A3.sum(axis=(1, 2), dtype=np.float64) / (L * E)        # 一様な混ぜものの周辺尤度
    theta = np.array(init, dtype=float)

    def parts(th):
        wl, we = cell_weights(lam, th[0], th[1]), cell_weights(eta, th[2], th[3])
        ml = (A3 @ we.astype(np.float32)).astype(np.float64) * wl[None, :]      # (行, λ): 正規の分の、λ の周辺
        me = (A3t @ wl.astype(np.float32)).astype(np.float64) * we[None, :]     # (行, η)
        core = ml.sum(axis=1)
        return ml, me, core, (1.0 - PRIOR_EPS) * core + PRIOR_EPS * flat

    it = 0
    for it in range(1, max_iter + 1):
        ml, me, core, tot = parts(theta)
        share = (1.0 - PRIOR_EPS) * core / tot                    # 正規の分の持ち分
        safe = np.where(core > 0, core, 1.0)
        pl, pe = ml / safe[:, None], me / safe[:, None]
        wsum = share.sum()
        mu_l = float((share * (pl @ lam)).sum() / wsum)
        var_l = float((share * (pl @ (lam - mu_l) ** 2)).sum() / wsum)
        mu_e = float((share * (pe @ eta)).sum() / wsum)
        var_e = float((share * (pe @ (eta - mu_e) ** 2)).sum() / wsum)
        new = np.array([np.clip(mu_l, *MU_LAM), np.clip(np.sqrt(max(var_l, 0.0)), *SD_LAM),
                        np.clip(mu_e, *MU_ETA), np.clip(np.sqrt(max(var_e, 0.0)), *SD_ETA)])
        step = float(np.abs(new - theta).max())
        theta = new
        if step < tol:
            break
    tot = parts(theta)[3]
    return theta, float((np.log(tot) + top).mean()), it


class SumCdf:
    """
    標準の t_ν を n 個足した和の分布関数。ν = 1（コーシー）と ν = inf（正規）は式、そのほかは乱数で足した表
    （±を重ねて左右対称にする。種は ν・n ごとに決まるので、何度呼んでも同じ表）。
    """

    def __init__(self, draws: int = MC_DRAWS, seed: int = MC_SEED, points: int = MC_POINTS):
        self.draws, self.seed, self.points = int(draws), int(seed), int(points)
        self._tab: Dict[Tuple[float, int], Tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, z: np.ndarray, nu: float, n: int) -> np.ndarray:
        if nu == 1.0:
            return 0.5 + np.arctan(np.asarray(z) / n) / np.pi
        if np.isinf(nu):
            return ndtr(np.asarray(z) / np.sqrt(n))
        q, p = self.table(nu, n)
        return np.interp(z, q, p, left=0.0, right=1.0)

    def table(self, nu: float, n: int) -> Tuple[np.ndarray, np.ndarray]:
        key = (float(nu), int(n))
        if key not in self._tab:
            rng = np.random.default_rng([self.seed, int(round(nu * 1000)), int(n)])
            total = np.empty(self.draws)
            for a in range(0, self.draws, 100_000):
                b = min(self.draws, a + 100_000)
                total[a:b] = rng.standard_t(nu, size=(b - a, n)).sum(axis=1)
            both = np.sort(np.concatenate([total, -total]))
            p = np.arange(self.points + 1) / self.points
            self._tab[key] = (np.quantile(both, p), p)
        return self._tab[key]


def predict(post: np.ndarray, s: np.ndarray, nu: float, ahead: int, drop: float, cdf: SumCdf,
            lam_g: np.ndarray, scale_g: np.ndarray, chunk: int = 512) -> np.ndarray:
    """
    下落確率。post は格子の重み（1次元 = 全部の行で同じ事前分布、2次元 = 行ごとの事後分布）、s は行ごとの ŝ。
    P = Σ_格子 重み × F_{ν,ahead}((ln(1 − drop) ÷ ŝ − ahead × λ) ÷ e^η)
    """
    s = np.asarray(s, dtype=float)
    c = float(np.log1p(-drop))
    shift = ahead * lam_g
    out = np.empty(len(s))
    for a in range(0, len(s), chunk):
        b = min(len(s), a + chunk)
        f = cdf((c / s[a:b, None] - shift[None, :]) / scale_g[None, :], nu, ahead)
        out[a:b] = (f * (post[None, :] if post.ndim == 1 else post[a:b])).sum(axis=1)
    return out


def _fit_one(job) -> Dict:
    """自由度 ν を1つ決めて、期間ごとに事前分布を決め、測る事象の下落確率を出す（別のプロセスでも動かせる形）。"""
    u, s, plan, nu, lam, eta, draws, seed = job
    cdf = SumCdf(draws=draws, seed=seed)
    lam_g, eta_g = grid_axes(lam, eta)
    scale_g = np.exp(eta_g)
    ll = loglik(u, nu, lam, eta, counts=tuple(j for j in STEPS if j > 0) + (u.shape[1],))
    pred = np.full((len(STEPS), len(CELLS), len(s)), np.nan, dtype=np.float32)
    sd = np.full((len(plan), len(STEPS), 2), np.nan)       # 期間 × 時点 × (λ, η): 事前・事後分布の標準偏差（行の平均）
    theta, thetas, marg, iters = THETA0, [], [], []
    for pi, (past, rows) in enumerate(plan):
        theta, m, it = fit_prior(ll[u.shape[1]][past], lam, eta, init=theta)
        thetas.append(theta)
        marg.append(m)
        iters.append(it)
        w = prior_weights(theta, lam, eta)
        for ji, j in enumerate(STEPS):
            post = w if j == 0 else posterior(w, ll[j][rows])
            sd[pi, ji] = grid_sd(post, lam, eta)
            for ci, (a, x) in enumerate(CELLS):
                pred[ji, ci, rows] = predict(post, s[rows], nu, a, x, cdf, lam_g, scale_g)
    return {"nu": nu, "pred": pred, "theta": np.array(thetas), "marg": np.array(marg), "iters": np.array(iters), "sd": sd}


def run_models(ev: Events, plan: List[Dict], nus: Sequence[float] = NUS, lam: np.ndarray = LAM, eta: np.ndarray = ETA,
               workers: int = 1, draws: int = MC_DRAWS, seed: int = MC_SEED,
               note: Callable[[str], None] = _quiet) -> Dict:
    """
    自由度ごとの下落確率。pred[ν, 時点, マス, 行]（測らない行は NaN）、marg[ν, 期間] = 過去の事象の周辺対数尤度（1事象あたり）、
    theta[ν, 期間] = 事前分布の4つの数、sd[ν, 期間, 時点, (λ, η)] = 事前・事後分布の標準偏差（測る事象の平均）。
    事前分布は期間ごとに過去の事象だけで決める（前の期間の値から出発する）。
    """
    u = ev.u
    pairs = [(sp["past"], sp["eval"]) for sp in plan]
    jobs = [(u, ev.s, pairs, float(nu), lam, eta, draws, seed) for nu in nus]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            outs = []
            for o in ex.map(_fit_one, jobs):
                outs.append(o)
                note(f"自由度 {nu_name(o['nu'])}: 事前分布を {len(plan)}期間ぶん決めた（EM 最大 {int(o['iters'].max())}回）")
    else:
        outs = []
        for job in jobs:
            outs.append(_fit_one(job))
            note(f"自由度 {nu_name(job[3])}: 事前分布を {len(plan)}期間ぶん決めた（EM 最大 {int(outs[-1]['iters'].max())}回）")
    return {"nus": [float(v) for v in nus], "pred": np.stack([o["pred"] for o in outs]),
            "marg": np.stack([o["marg"] for o in outs]), "theta": np.stack([o["theta"] for o in outs]),
            "iters": np.stack([o["iters"] for o in outs]), "sd": np.stack([o["sd"] for o in outs])}


def nu_name(nu: float) -> str:
    return "∞（正規）" if np.isinf(nu) else ("1（コーシー）" if nu == 1.0 else f"{nu:g}")


def arm_preds(models: Dict, plan: List[Dict]) -> Tuple[Dict[str, np.ndarray], List[float]]:
    """
    3つの型の下落確率（[時点, マス, 行]）と、t 分布の型が期間ごとに選んだ自由度。
    コーシー = ν 1、正規 = ν ∞、t 分布 = 過去の事象の周辺尤度が一番高い ν（期間ごと）。
    """
    nus = models["nus"]
    if 1.0 not in nus or not any(np.isinf(v) for v in nus):
        raise ValueError("自由度の候補に 1（コーシー）と ∞（正規）が要る")
    pred = models["pred"]
    best = models["marg"].argmax(axis=0)
    t = np.full(pred.shape[1:], np.nan, dtype=pred.dtype)
    for pi, sp in enumerate(plan):
        t[:, :, sp["eval"]] = pred[best[pi]][:, :, sp["eval"]]
    arms = {"cauchy": pred[nus.index(1.0)], "t": t, "normal": pred[[i for i, v in enumerate(nus) if np.isinf(v)][0]]}
    return arms, [nus[i] for i in best]


def narrowing(models: Dict, plan: List[Dict]) -> Dict[str, Dict[int, Dict[str, float]]]:
    """
    足が届いて事後分布がどれだけ狭まるか。型・決める時点ごとの「事後分布の標準偏差 ÷ 事前分布の標準偏差」
    （lam = 位置、eta = 幅の対数。期間ごとの値を、測る事象の数で重みを付けて平均）。1 に近いほど、足から学べていない。
    """
    nus = models["nus"]
    sd = models["sd"]
    best = models["marg"].argmax(axis=0)
    w = np.array([len(sp["eval"]) for sp in plan], dtype=float)
    pick = {"cauchy": np.full(len(plan), nus.index(1.0)), "t": best,
            "normal": np.full(len(plan), [i for i, v in enumerate(nus) if np.isinf(v)][0])}
    out: Dict[str, Dict[int, Dict[str, float]]] = {}
    for arm, vi in pick.items():
        mine = sd[vi, np.arange(len(plan))]                          # 期間 × 時点 × (λ, η)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = mine / mine[:, :1, :]
        out[arm] = {j: {"lam": float(np.average(ratio[:, ji, 0], weights=w)),
                        "eta": float(np.average(ratio[:, ji, 1], weights=w))}
                    for ji, j in enumerate(STEPS) if j > 0}
    return out


def base_rates(Y: np.ndarray, plan: List[Dict]) -> np.ndarray:
    """基準: 過去の事象での実際の頻度（[時点, マス, 行]。測らない行は NaN）。"""
    out = np.full(Y.shape, np.nan)
    for sp in plan:
        out[:, :, sp["eval"]] = Y[:, :, sp["past"]].mean(axis=2)[:, :, None]
    return out


# --------------------------------------------------------------------------- 参考: N本ぶんの値動きに型を直接当てはめる

def t_cdf(z: np.ndarray, nu: float) -> np.ndarray:
    """標準の t_ν の分布関数（ν = inf は正規）。"""
    return ndtr(z) if np.isinf(nu) else stdtr(nu, z)


def fit_loc_scale(y: np.ndarray, nu: float, tol: float = 1e-9, max_iter: int = 500) -> Tuple[float, float, float]:
    """値 y に t_ν（位置・幅）を最尤で当てはめる。返すのは (位置, 幅, 1件あたりの対数尤度)。"""
    y = np.asarray(y, dtype=float)
    if np.isinf(nu):
        loc, sc = float(y.mean()), float(y.std())
    else:
        q75, q50, q25 = np.percentile(y, [75, 50, 25])
        loc, sc = float(q50), float(max((q75 - q25) / 2.0, 1e-12))
        for _ in range(max_iter):
            w = (nu + 1.0) / (nu + ((y - loc) / sc) ** 2)
            new_loc = float((w * y).sum() / w.sum())
            new_sc = float(np.sqrt((w * (y - new_loc) ** 2).mean()))
            moved = abs(new_loc - loc) + abs(new_sc - sc)
            loc, sc = new_loc, max(new_sc, 1e-12)
            if moved < tol * sc:
                break
    return loc, sc, float((log_pdf((y - loc) / sc, nu) - np.log(sc)).mean())


def direct_preds(ev: Events, plan: List[Dict], nus: Sequence[float] = NUS) -> Tuple[Dict[str, np.ndarray], List[float]]:
    """
    N本ぶんの値動き（÷ ŝ）に、型を直接当てはめたときの下落確率（[時点, マス, 行]）。日足を足す仮定も、足ごとの更新も
    使わない。位置・幅（t 分布は自由度も）は過去の事象の最尤で、期間・決める時点・N ごとに決める。
    """
    logp = np.log(ev.path)
    out = {a: np.full((len(STEPS), len(CELLS), len(ev)), np.nan) for a in ARMS}
    picked: List[float] = []
    for sp in plan:
        past, rows = sp["past"], sp["eval"]
        for ji, j in enumerate(STEPS):
            for ni, a in enumerate(AHEAD):
                v = (logp[past, j + a] - logp[past, j]) / ev.s[past]
                fits = {float(nu): fit_loc_scale(v, float(nu)) for nu in nus}
                best = max(fits, key=lambda q: fits[q][2])
                picked.append(best)
                for arm, nu in (("cauchy", 1.0), ("t", best), ("normal", float("inf"))):
                    loc, sc, _ = fits[nu]
                    for xi, x in enumerate(DROPS):
                        z = (np.log1p(-x) / ev.s[rows] - loc) / sc
                        out[arm][ji, ni * len(DROPS) + xi, rows] = t_cdf(z, nu)
    return out, picked


# --------------------------------------------------------------------------- 物差しと判定

def clustered_mean(x, groups) -> Tuple[float, float]:
    """平均と、groups（月）でまとめた標準誤差（SE² = Σ_g (Σ_{i∈g} (x_i − 平均))² ÷ 件数²）。"""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan, np.nan
    with np.errstate(invalid="ignore", over="ignore"):
        m = float(x.mean())
        g = pd.Series(x - m).groupby(np.asarray(groups)).sum().to_numpy()
        return m, float(np.sqrt((g ** 2).sum()) / len(x))


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """下落した事象のほうに高い確率を付けている割合（0.5 = でたらめ）。"""
    y = np.asarray(y, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    rank = pd.Series(np.asarray(p, dtype=float)).rank(method="average").to_numpy()
    return float((rank[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def cell_stats(p: np.ndarray, y: np.ndarray, b: np.ndarray, month: np.ndarray) -> Dict:
    """
    1マスの当たり方。p = 予測、y = 結果、b = 基準（過去の頻度）。
    ok_gap = 予測の平均 − 実際の頻度 が max(Z_CELLS × SE, TOL) 以内、ok_brier = Brier が基準より Z_CELLS × SE を超えて悪くない。
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    b = np.asarray(b, dtype=float)
    gap, gap_se = clustered_mean(p - y, month)
    d, d_se = clustered_mean((p - y) ** 2 - (b - y) ** 2, month)
    tol = max(Z_CELLS * gap_se, TOL)
    return {"n": len(y), "freq": float(y.mean()), "pred": float(p.mean()), "base": float(b.mean()),
            "gap": gap, "gap_se": gap_se, "tol": tol, "brier": float(((p - y) ** 2).mean()),
            "brier_base": float(((b - y) ** 2).mean()), "dbrier": d, "dbrier_se": d_se,
            "ok_gap": bool(abs(gap) <= tol), "ok_brier": bool(d <= Z_CELLS * d_se), "auc": auc(p, y)}


def judge_fit(cells: Sequence[Dict]) -> Dict:
    """判定1: 全部のマスで ok_gap と ok_brier がそろったときだけ「当たる」。"""
    bad_gap = sum(not c["ok_gap"] for c in cells)
    bad_brier = sum(not c["ok_brier"] for c in cells)
    bad = sum(not (c["ok_gap"] and c["ok_brier"]) for c in cells)
    return {"ok": bad == 0, "n_cells": len(cells), "bad": bad, "bad_gap": bad_gap, "bad_brier": bad_brier,
            "worst_gap": float(max(abs(c["gap"]) for c in cells)),
            "dbrier": float(np.mean([c["dbrier"] for c in cells]))}


def bad_at(cells: Sequence[Dict], z: float) -> int:
    """線を z × SE に変えたときに、①② のどちらかを外すマスの数（参考。z = Z_CELLS なら judge_fit の bad と同じ）。"""
    return int(sum((abs(c["gap"]) > max(z * c["gap_se"], TOL)) or (c["dbrier"] > z * c["dbrier_se"]) for c in cells))


def bad_by_line(cells: Sequence[Dict]) -> Dict[str, int]:
    return {f"{z:g}": bad_at(cells, z) for z in RULER_LINES}


def update_effect(p_post: np.ndarray, p_prior: np.ndarray, y: np.ndarray, month: np.ndarray) -> Dict:
    """Brier の差（更新あり − 更新なし）。事象ごとに全部のマスを平均してから、月でまとめた標準誤差を付ける。"""
    y = np.asarray(y, dtype=float)
    d = ((p_post - y) ** 2 - (p_prior - y) ** 2).mean(axis=0)
    m, se = clustered_mean(d, month)
    return {"diff": m, "se": se}


def judge_update(effects: Dict[int, Dict]) -> Dict:
    """判定2: 全部の時点で差が −Z × SE より下なら「効く」。どこかで +Z × SE より上なら「悪くなる」。"""
    helps = bool(effects) and all(e["diff"] < -Z * e["se"] for e in effects.values())
    hurts = any(e["diff"] > Z * e["se"] for e in effects.values())
    return {"helps": helps, "hurts": hurts, "reading": "効く" if helps else ("悪くなる" if hurts else "変わらない")}


def hold_tiers(s: np.ndarray, plan: List[Dict]) -> np.ndarray:
    """ŝ の3等分（0 = 下・穏やか、1 = 中、2 = 上・荒い。測らない行は −1）。区切りは過去の事象の ŝ で決める。"""
    tier = np.full(len(s), -1, dtype=np.int64)
    for sp in plan:
        lo, hi = np.quantile(s[sp["past"]], [1.0 / 3.0, 2.0 / 3.0])
        rows = sp["eval"]
        tier[rows] = np.where(s[rows] <= lo, 0, np.where(s[rows] > hi, 2, 1))
    return tier


def judge_hold(tier: np.ndarray, y_key: np.ndarray, r_key: np.ndarray, month: np.ndarray) -> Dict:
    """
    判定3: ŝ の上（荒い）と下（穏やか）を比べる。a = 下落の頻度が上のほうが Z × SE を超えて高い、
    b = 値動きの平均が上のほうが Z × SE を超えて低い（b_rev = 超えて高い）。
    """
    use = (tier == 0) | (tier == 2)
    top = tier[use] == 2
    fa = E134.diff_clustered(np.asarray(y_key, dtype=float)[use], top, month[use])
    fb = E134.diff_clustered(np.asarray(r_key, dtype=float)[use], top, month[use])
    a = bool(np.isfinite(fa["diff"]) and np.isfinite(fa["se"]) and fa["diff"] > Z * fa["se"])
    fin = bool(np.isfinite(fb["diff"]) and np.isfinite(fb["se"]))
    b = fin and fb["diff"] < -Z * fb["se"]
    b_rev = fin and fb["diff"] > Z * fb["se"]
    if a and b:
        reading = "材料になる"
    elif a and b_rev:
        reading = "下がりやすいが平均の伸びは高い（材料にならない）"
    elif a:
        reading = "下落の起きやすさは見分けられるが、平均の伸びには差が無い"
    else:
        reading = "材料にならない"
    return {"freq": fa, "mean": fb, "a": a, "b": bool(b), "b_rev": bool(b_rev), "reading": reading}


def drift_reading(mean: float, se: float) -> str:
    if np.isfinite(mean) and np.isfinite(se):
        if mean > Z * se:
            return "平均では伸びる"
        if mean < -Z * se:
            return "平均では下がる"
    return "0 と区別できない"


def hold_table(R: np.ndarray, month: np.ndarray) -> List[Dict]:
    """持ち続けたときの値動きの表。R = [N, 行]（測り始めの終値から N本後まで）。"""
    out = []
    for ni, a in enumerate(AHEAD):
        r = R[ni]
        m, se = clustered_mean(r, month)
        row = {"ahead": a, "n": int(len(r)), "mean": m, "se": se}
        if len(r):
            row.update(median=float(np.median(r)), up5=float((r >= 0.05).mean()), up10=float((r >= 0.10).mean()),
                       **{f"d{int(x * 100)}": float(dropped(r, x).mean()) for x in DROPS})
        out.append(row)
    return out


def spread_growth(ev: Events, spans: Sequence[int] = (1, 5, 10, 20)) -> Dict:
    """値動きの幅（÷ ŝ の四分位の幅）が、本数 N とともにどう広がるか。slope = log 幅 を log N に当てた傾き。"""
    logp = np.log(ev.path)
    iqr = []
    for a in spans:
        q75, q25 = np.percentile(logp[:, a] / ev.s, [75, 25])
        iqr.append(float(q75 - q25))
    slope = float(np.polyfit(np.log(spans), np.log(iqr), 1)[0])
    return {"spans": list(spans), "iqr": iqr, "slope": slope}


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 5) -> List[Dict]:
    """予測の確率で bins 個に分けたときの、予測の平均と実際の頻度。"""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    cut = np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1])
    b = np.searchsorted(cut, p, side="right")
    return [{"n": int((b == i).sum()), "pred": float(p[b == i].mean()), "freq": float(y[b == i].mean())}
            for i in range(bins) if (b == i).any()]


# --------------------------------------------------------------------------- 一通り

def run(ev: Events, plan: Optional[List[Dict]] = None, nus: Sequence[float] = NUS, lam: np.ndarray = LAM,
        eta: np.ndarray = ETA, workers: int = 1, draws: int = MC_DRAWS, seed: int = MC_SEED,
        note: Callable[[str], None] = _quiet) -> Dict:
    """事象の表から、判定1〜3 と参考の集計を作る（集計だけを返す。銘柄・日付ごとの値は入れない）。"""
    plan = forward_plan(ev) if plan is None else plan
    if not plan:
        raise SystemExit("前向きに測れる期間が無い（過去の事象が足りない）")
    month = months(ev.tau)
    Y, R = outcomes(ev)
    rows = np.sort(np.concatenate([sp["eval"] for sp in plan]))
    mo = month[rows]
    models = run_models(ev, plan, nus, lam, eta, workers, draws, seed, note)
    arms, picked = arm_preds(models, plan)
    base = base_rates(Y, plan)
    direct, direct_nu = direct_preds(ev, plan, nus)
    note("N本ぶんの値動きへの直接の当てはめを終えた")

    def cells_of(pred: np.ndarray) -> List[Dict]:
        out = []
        for ji, j in enumerate(STEPS):
            for ci, (a, x) in enumerate(CELLS):
                st = cell_stats(pred[ji, ci, rows], Y[ji, ci, rows], base[ji, ci, rows], mo)
                st.update(step=j, ahead=a, drop=x)
                out.append(st)
        return out

    res: Dict = {
        "n_events": len(ev), "n_eval": int(len(rows)),
        "plan": [{"period": sp["period"], "past": int(len(sp["past"])), "eval": int(len(sp["eval"]))} for sp in plan],
        "settings": {"reach": REACH, "horizon": HORIZON, "steps": list(STEPS), "ahead": list(AHEAD), "drops": list(DROPS),
                     "post": POST, "scale_bars": SCALE_BARS, "scale_min": SCALE_MIN, "scale_floor": SCALE_FLOOR,
                     "nus": [float(v) for v in nus], "lam": [float(lam[0]), float(lam[-1]), len(lam)],
                     "eta": [float(eta[0]), float(eta[-1]), len(eta)], "min_past": MIN_PAST, "z": Z, "z_cells": Z_CELLS,
                     "tol": TOL, "key": list(KEY), "draws": draws, "seed": seed},
    }

    # 判定1
    res["fit"] = {}
    for a in ARMS:
        cells = cells_of(arms[a])
        res["fit"][a] = {"cells": cells, **judge_fit(cells), "bad_at": bad_by_line(cells)}
    res["picked_nu"] = [float(v) for v in picked]

    # 判定2
    res["update"] = {}
    for a in ARMS:
        eff = {j: update_effect(arms[a][ji][:, rows], arms[a][0][:, rows], Y[ji][:, rows], mo)
               for ji, j in enumerate(STEPS) if j > 0}
        res["update"][a] = {"effects": eff, **judge_update(eff)}

    # 判定3
    tier = hold_tiers(ev.s, plan)
    ki, ni = CELLS.index(KEY), AHEAD.index(KEY[0])
    res["hold"] = judge_hold(tier[rows], Y[0, ki, rows], R[0, ni, rows], mo)
    res["hold"]["tiers"] = [hold_table(R[0][:, rows[tier[rows] == t]], mo[tier[rows] == t]) for t in (0, 1, 2)]
    res["drift"] = hold_table(R[0], month)
    for row in res["drift"]:
        row["reading"] = drift_reading(row["mean"], row["se"])

    # 参考
    res["by_label"] = {name: hold_table(R[0][:, ev.y == v], month[ev.y == v]) for name, v in (("positive", 1.0), ("negative", 0.0))}
    res["label_share"] = float((ev.y == 1).mean())
    res["from_entry"] = {
        "over": float(ev.over.mean()),
        "rows": [dict(zip(("mean", "se"), clustered_mean((1.0 + ev.over) * (1.0 + R[0, i]) - 1.0, month)),
                      ahead=a, below_target=float(((1.0 + ev.over) * (1.0 + R[0, i]) - 1.0 < REACH - EPS).mean()),
                      below_zero=float(((1.0 + ev.over) * (1.0 + R[0, i]) - 1.0 < -EPS).mean()))
                 for i, a in enumerate(AHEAD)]}
    res["by_nu"] = []
    for vi, nu in enumerate(models["nus"]):
        nu_cells = cells_of(models["pred"][vi])
        j = judge_fit(nu_cells)
        res["by_nu"].append({"nu": nu, "bad": j["bad"], "bad_gap": j["bad_gap"], "bad_brier": j["bad_brier"],
                             "bad_at": bad_by_line(nu_cells),
                             "worst_gap": j["worst_gap"], "dbrier": j["dbrier"], "marg": float(models["marg"][vi].mean()),
                             "theta_last": [float(v) for v in models["theta"][vi, -1]],
                             "em_max": int(models["iters"][vi].max())})
    res["direct"] = {}
    for a in ARMS:
        cells = cells_of(direct[a])
        res["direct"][a] = {"cells": cells, **judge_fit(cells), "bad_at": bad_by_line(cells)}
    res["direct_nu"] = {nu_name(v): int(sum(1 for q in direct_nu if q == v)) for v in sorted(set(direct_nu))}
    res["narrow"] = narrowing(models, plan)
    res["spread"] = spread_growth(ev)
    res["reliability"] = {a: {j: reliability(arms[a][ji, ki, rows], Y[ji, ki, rows]) for ji, j in enumerate(STEPS)}
                          for a in ARMS}
    return res


# --------------------------------------------------------------------------- 表示

def _pct(x: float, d: int = 1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def _pt(x: float, d: int = 1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}pt"


def _ret(x: float, d: int = 2) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%"


def _mark(ok: bool) -> str:
    return "○" if ok else "×"


def _step_name(j: int) -> str:
    return "到達日（到達後の足 0本）" if j == 0 else f"{j}本後"


def _drop_name(x: float) -> str:
    return "安い" if x == 0 else f"{x * 100:g}%以上安い"


def report_population(funnel: Optional[Dict], match: Optional[Dict], counts: Dict, ev: Events, plan: List[Dict],
                      cands: Optional[pd.DataFrame] = None) -> None:
    log("\n■ 対象")
    if funnel is not None and cands is not None:
        log(f"  候補（本番と同じ作り方）: {len(cands):,}件（{cands['Date'].min().date()}〜{cands['Date'].max().date()}）")
        log(f"    78週高値の更新日 {funnel['fresh']:,} → ラベルが確定 {funnel['labeled']:,} → 78週の履歴・流動性 "
            f"{funnel['liquid']:,} → ETF・REIT 等を外す {funnel['market']:,} → 普通株 {funnel['common']:,}")
    if match is not None:
        log(f"    本番の out-of-fold（{match['from'].date()}〜{match['to'].date()}・{match['oof']:,}行）と比べる: "
            f"同じ行 {match['both']:,}・out-of-fold だけ {match['oof_only']:,}・作り直しただけ {match['mine_only']:,}・"
            f"ラベルが同じ {match['label_same']:,}")
    log(f"  終値で +{REACH * 100:g}% に届いた行: {counts['reached']:,}件（候補 {counts['candidates']:,}件の "
        f"{counts['reached'] / max(counts['candidates'], 1) * 100:.1f}%）。正例 {counts['positives']:,}件のうち届いている行 "
        f"{counts['positives_reached']:,}件")
    log(f"    外した行: 到達後 {POST}本の行がまだ無い {counts['short']:,}件・到達後 {POST}本に値の付かない日がある "
        f"{counts['gap']:,}件・到達日までの {SCALE_BARS}本の値動きが {SCALE_MIN}本に満たない {counts['thin']:,}件")
    if len(ev):
        yr = pd.Series(1, index=pd.DatetimeIndex(ev.tau).year).groupby(level=0).sum()
        log(f"  測る事象: {len(ev):,}件（到達日 {pd.Timestamp(ev.tau.min()).date()}〜{pd.Timestamp(ev.tau.max()).date()}）。"
            f"値動きの荒さ ŝ が下限 {SCALE_FLOOR * 100:g}% に当たった行 {counts['floored']:,}件")
        log("    年ごと: " + "  ".join(f"{y}: {n:,}" for y, n in yr.items()))
        ov = overlap_count(ev)
        log(f"    同じ銘柄のほかの事象と、到達後 {POST}本の窓が重なる行: {ov:,}件（{ov / len(ev) * 100:.1f}%）")
        log(f"    到達までの本数: 平均 {ev.k.mean():.1f}本・中央値 {np.median(ev.k):.0f}本")
    log(f"\n■ 前向きの期間（半年ごと。過去の事象が {MIN_PAST:,}件以上ある期間）")
    if not plan:
        log("  測れる期間が無い")
        return
    for sp in plan:
        log(f"  {sp['period']}: 過去 {len(sp['past']):,}件・測る {len(sp['eval']):,}件")
    log(f"  合わせて {len(plan)}期間・測る事象 {sum(len(sp['eval']) for sp in plan):,}件")


def _table_lines(rows: List[Dict], indent: str = "    ") -> List[str]:
    out = [f"{indent}N本後   件数     平均（±SE）        中央値   +5%以上  +10%以上   安い   5%以上安い  10%以上安い"]
    for r in rows:
        if not r["n"]:
            out.append(f"{indent}{r['ahead']:>3}本   {0:>6,}  —")
            continue
        out.append(f"{indent}{r['ahead']:>3}本   {r['n']:>6,}  {_ret(r['mean'])}（±{r['se'] * 100:.2f}）  "
                   f"{_ret(r['median']):>8}  {_pct(r['up5']):>7}  {_pct(r['up10']):>7}  {_pct(r['d0']):>6}  "
                   f"{_pct(r['d5']):>8}  {_pct(r['d10']):>9}")
    return out


def report(res: Dict) -> None:
    log(f"\n■ 持ち続けたときの値動き（到達日の終値から N本後の終値まで。事象の全部 {res['n_events']:,}件）")
    for line in _table_lines(res["drift"]):
        log(line)
    for row in res["drift"]:
        log(f"    {row['ahead']}本後: 平均 {_ret(row['mean'])}・2SE {row['se'] * 200:.2f}pt → {row['reading']}")

    log(f"\n■ 判定1 当たるか（前向きの期間の {res['n_eval']:,}件。27マス。① 予測の平均 − 実際の頻度 が max({Z_CELLS:g}SE, "
        f"{TOL * 100:g}pt) 以内 ② Brier が基準より {Z_CELLS:g}SE を超えて悪くない）")
    log("  マスごと: 実際の頻度・基準（過去の頻度）と、型ごとの「予測の平均（実際との差）」。印は ○ = ①②とも・"
        "× = ① を外す・▲ = ② を外す")
    for j in STEPS:
        log(f"  {_step_name(j)}")
        log("     N本後  下落の線       実際    基準    " + "    ".join(f"{ARM_JA[a]:<18}" for a in ARMS))
        for ci, (a, x) in enumerate(CELLS):
            parts = []
            ref = None
            for arm in ARMS:
                c = [q for q in res["fit"][arm]["cells"] if q["step"] == j and q["ahead"] == a and q["drop"] == x][0]
                ref = c
                mark = "○" if c["ok_gap"] and c["ok_brier"] else ("×" if not c["ok_gap"] else "▲")
                parts.append(f"{_pct(c['pred']):>6}（{_pt(c['gap'])}）{mark}")
            log(f"     {a:>3}本  {_drop_name(x):<10}  {_pct(ref['freq']):>6}  {_pct(ref['base']):>6}    " + "    ".join(parts))
    for arm in ARMS:
        f = res["fit"][arm]
        log(f"  {ARM_JA[arm]}: 外れたマス {f['bad']}/{f['n_cells']}（① {f['bad_gap']}・② {f['bad_brier']}）・一番大きなずれ "
            f"{f['worst_gap'] * 100:.1f}pt・Brier の基準との差（27マスの平均）{f['dbrier']:+.5f} → "
            f"{'当たる' if f['ok'] else '当たらない'}")
    log("  線を変えたときの外れたマスの数（参考。判定は " + f"{Z_CELLS:g}SE）: " + "・".join(
        f"{ARM_JA[a]} " + " ".join(f"{z}SE {k}" for z, k in res["fit"][a]["bad_at"].items()) for a in ARMS))
    nus = res["picked_nu"]
    log("  t 分布の型が選んだ自由度（期間ごと）: " + " ".join(nu_name(v) for v in nus))

    log(f"\n■ 判定2 更新は効くか（Brier の差 = 更新あり − 更新なし。9マスの平均。負なら更新したほうが当たる。線は {Z:g}SE）")
    for arm in ARMS:
        u = res["update"][arm]
        txt = "・".join(f"{j}本後 {e['diff']:+.5f}（SE {e['se']:.5f}・{e['diff'] / e['se'] if e['se'] else float('nan'):+.1f}SE）"
                        for j, e in u["effects"].items())
        log(f"  {ARM_JA[arm]}: {txt} → {u['reading']}")

    h = res["hold"]
    log(f"\n■ 判定3 持ち続けるかの判断の材料になるか（到達日の時点。到達前の値動きの荒さ ŝ の3等分。区切りは過去の事象）")
    for name, t in (("下（穏やか）", 0), ("中", 1), ("上（荒い）", 2)):
        log(f"  {name}")
        for line in _table_lines(h["tiers"][t]):
            log(line)
    fa, fb = h["freq"], h["mean"]
    log(f"  a「{KEY[0]}本後に {KEY[1] * 100:g}%以上安い」の頻度: 上 {_pct(fa['m1'])}（{fa['n1']:,}件）・下 {_pct(fa['m0'])}"
        f"（{fa['n0']:,}件）・差 {_pt(fa['diff'])}（SE {fa['se'] * 100:.1f}pt）→ {_mark(h['a'])}")
    log(f"  b {KEY[0]}本後までの値動きの平均: 上 {_ret(fb['m1'])}・下 {_ret(fb['m0'])}・差 {_pt(fb['diff'], 2)}"
        f"（SE {fb['se'] * 100:.2f}pt）→ {_mark(h['b'])}" + ("（逆向きに 2SE 超）" if h["b_rev"] else ""))
    log(f"  → {h['reading']}")

    log("\n■ 参考（判定に使わない）")
    log(f"  最終的なラベルごと（事象のうち正例 {_pct(res['label_share'])}。正例かどうかは 20営業日目まで分からないので、"
        f"到達日の時点では使えない）")
    for name, key in (("後で正例になった行", "positive"), ("後で負例になった行", "negative")):
        log(f"   {name}")
        for line in _table_lines(res["by_label"][key], "     "):
            log(line)
    for key, title in (("passed", "購入条件（3本とも 95 以上。過去の分布で付けた百分位）を通った行"),
                       ("after_label", "正例と確定した日（20営業日目）の終値から測る（正例に限る）")):
        if key in res:
            log(f"  {title}")
            for line in _table_lines(res[key], "     "):
                log(line)
    fe = res["from_entry"]
    log(f"  買値から見た損益（今の売り方は +{REACH * 100:g}% で売れている。到達日の終値は買値の平均 {_ret(fe['over'])}）")
    for r in fe["rows"]:
        log(f"     到達日の終値から {r['ahead']}本持った場合: 平均 {_ret(r['mean'])}（±{r['se'] * 100:.2f}）・"
            f"+{REACH * 100:g}% を下回る {_pct(r['below_target'])}・買値を下回る {_pct(r['below_zero'])}")
    log("  自由度ごとの当たり方（27マス。周辺尤度は過去の事象の 1事象あたり・期間の平均）")
    for r in res["by_nu"]:
        th = r["theta_last"]
        log(f"     ν = {nu_name(r['nu']):<10} 外れたマス {r['bad']:>2}/27（① {r['bad_gap']:>2}・② {r['bad_brier']:>2}。"
            + " ".join(f"{z}SE なら {k}" for z, k in r["bad_at"].items() if float(z) != Z_CELLS) + "）・"
            f"一番大きなずれ {r['worst_gap'] * 100:5.1f}pt・Brier の基準との差 {r['dbrier']:+.5f}・周辺対数尤度 {r['marg']:.3f}・"
            f"最後の期間の事前分布 μλ {th[0]:+.3f} σλ {th[1]:.3f} μη {th[2]:+.3f} ση {th[3]:.3f}・EM 最大 {r['em_max']}回")
    log("  型を N本ぶんの値動きに直接当てはめたとき（日足を足す仮定なし・更新なし）")
    for arm in ARMS:
        f = res["direct"][arm]
        log(f"     {ARM_JA[arm]}: 外れたマス {f['bad']}/{f['n_cells']}（① {f['bad_gap']}・② {f['bad_brier']}）・一番大きなずれ "
            f"{f['worst_gap'] * 100:.1f}pt・Brier の基準との差 {f['dbrier']:+.5f}")
    log("     直接の当てはめで選ばれた自由度（期間 × 時点 × N の回数）: "
        + "  ".join(f"{k}: {v}" for k, v in res["direct_nu"].items()))
    log("  事後分布の狭まり方（事後分布の標準偏差 ÷ 事前分布の標準偏差。測る事象の平均。1 に近いほど、足から学べていない）")
    for arm in ARMS:
        log(f"     {ARM_JA[arm]}: " + "・".join(
            f"{j}本後 位置 {v['lam']:.2f} 幅 {v['eta']:.2f}" for j, v in res["narrow"][arm].items()))
    sp = res["spread"]
    log("  値動きの幅の広がり（÷ ŝ の四分位の幅）: " + "  ".join(f"{a}本 {v:.2f}" for a, v in zip(sp["spans"], sp["iqr"]))
        + f" → 本数の {sp['slope']:.2f}乗（独立なコーシーの和なら 1、分散が有限で独立なら 0.5）")
    log(f"  予測の確率で5つに分けたときの「予測の平均 → 実際の頻度」（{KEY[0]}本後に {KEY[1] * 100:g}%以上安い）")
    for arm in ARMS:
        for j in STEPS:
            bins = res["reliability"][arm][j]
            log(f"     {ARM_JA[arm]}・{_step_name(j)}: " + "  ".join(f"{_pct(b['pred'])}→{_pct(b['freq'])}" for b in bins))
    log("  AUC（下落した事象に高い確率を付けている割合。0.5 = でたらめ）")
    for arm in ARMS:
        cells = res["fit"][arm]["cells"]
        txt = []
        for j in STEPS:
            v = [c["auc"] for c in cells if c["step"] == j and c["drop"] > 0 and np.isfinite(c["auc"])]
            txt.append(f"{_step_name(j)} {np.mean(v):.3f}" if v else f"{_step_name(j)} —")
        log(f"     {ARM_JA[arm]}（下落の線が 5%・10% の 6マスの平均）: " + "・".join(txt))

    log("\n■ まとめ（判定）")
    log("  判定1 当たるか: " + "・".join(f"{ARM_JA[a]} {_mark(res['fit'][a]['ok'])}（外れたマス {res['fit'][a]['bad']}/27）"
                                  for a in ARMS))
    log("  判定2 更新は効くか: " + "・".join(f"{ARM_JA[a]} {res['update'][a]['reading']}" for a in ARMS))
    log(f"  判定3 持ち続けるかの判断: {h['reading']}（a {_mark(h['a'])}・b {_mark(h['b'])}）")
    log("  持ち続けたときの平均: " + "・".join(f"{r['ahead']}本後 {_ret(r['mean'])}（{r['reading']}）" for r in res["drift"]))


# --------------------------------------------------------------------------- 参考の表（実データだけ）

def passed_mask(ev: Events, data_dir: str, days: np.ndarray) -> np.ndarray:
    """購入条件（規則の3本の百分位がすべて 95 以上。実験134 と同じ、過去の候補の分布で付けた百分位）を通った候補の事象。"""
    df = E134.load_candidates(data_dir)
    splits = E134.forward_split(df, days)
    _, fmin = E134.forward_rows(len(df), splits)
    ok = df[np.nan_to_num(fmin, nan=-1.0) >= E134.LINE]
    keys = set(zip(ok["Code"].astype(str), pd.to_datetime(ok["Date"]).to_numpy(dtype="datetime64[ns]")))
    return np.array([(c, d) in keys for c, d in zip(ev.code, ev.base)], dtype=bool)


def label_day_table(panel: pd.DataFrame, cands: pd.DataFrame) -> List[Dict]:
    """正例の候補について、正例と確定した日（HORIZON 本目）の終値から N本後までの値動きの表（値がそろう行だけ）。"""
    code = panel["Code"].to_numpy()
    date = panel["Date"].to_numpy(dtype="datetime64[ns]")
    cl = panel["close"].to_numpy(dtype=float)
    first, last = _runs(pd.factorize(code)[0])
    r = cands["row"].to_numpy(dtype=np.int64)[cands["y"].to_numpy(dtype=float) == 1]
    px, has_row = _window(cl, r, HORIZON + np.array([0] + list(AHEAD)), first, last)
    ok = has_row.all(axis=1) & np.isfinite(px).all(axis=1)
    px, r = px[ok], r[ok]
    R = (px[:, 1:] / px[:, :1] - 1.0).T
    return hold_table(R, months(date[r + HORIZON]))


# --------------------------------------------------------------------------- 物差しの確かめ（作りものの世界）

def synth_events(n: int, nu: float, seed: int, mu_lam: float = 0.0, sd_lam: float = 0.05, mu_eta: float = 0.0,
                 sd_eta: float = 0.4, tilt: float = 0.0, start: str = "2018-04-02", end: str = "2026-08-31") -> Events:
    """
    型の分かっている作りものの事象。到達後の足は u_k = λ_i + e^{η_i} × （標準の t_ν）で、λ_i・η_i は事象ごとに
    正規分布から引く。tilt は「荒い銘柄ほど位置（伸び）が低い」度合い（λ_i に tilt × (ln ŝ_i − 平均) を足す）。
    """
    rng = np.random.default_rng(seed)
    days = np.array(pd.bdate_range(start, end)).astype("datetime64[D]")
    at = np.sort(rng.integers(0, len(days), size=n))
    tau = days[at]
    log_s = np.log(0.012) + 0.35 * rng.standard_normal(n)
    s = np.exp(log_s)
    lam_i = mu_lam + tilt * (log_s - np.log(0.012)) + sd_lam * rng.standard_normal(n)
    eta_i = mu_eta + sd_eta * rng.standard_normal(n)
    noise = rng.standard_normal((n, POST)) if np.isinf(nu) else rng.standard_t(nu, size=(n, POST))
    u = lam_i[:, None] + np.exp(eta_i)[:, None] * noise
    with np.errstate(over="ignore"):
        path = np.exp(np.concatenate([np.zeros((n, 1)), np.cumsum(u * s[:, None], axis=1)], axis=1))
    path = np.clip(path, 1e-300, 1e300)
    k = rng.integers(1, HORIZON + 1, size=n)
    return Events(code=np.array([f"S{i % 500:04d}" for i in range(n)]), base=np.busday_offset(tau, -k).astype("datetime64[ns]"),
                  tau=tau.astype("datetime64[ns]"), done=np.busday_offset(tau, POST).astype("datetime64[ns]"),
                  pos=at * 1000 + np.arange(n), k=k, s=s, path=path, over=np.full(n, 0.12),
                  y=(rng.random(n) < 0.5).astype(float), floored=np.zeros(n, dtype=bool))


WORLDS: Tuple[Tuple[str, Dict], ...] = (
    ("コーシーの世界", {"nu": 1.0}),
    ("t 分布（自由度 4）の世界", {"nu": 4.0}),
    ("正規の世界", {"nu": float("inf")}),
    ("正規の世界・事象ごとの違いが無い", {"nu": float("inf"), "sd_lam": 0.0, "sd_eta": 0.0}),
    ("正規の世界・荒い銘柄ほど伸びが低い", {"nu": float("inf"), "tilt": -0.15}),
)


def selfcheck(workers: int, n: int = 5600, seed: int = 136) -> Dict:
    """物差しの確かめ。型の分かっている世界で一式を回して、判定の出方を並べる。"""
    out = {}
    for i, (name, kw) in enumerate(WORLDS):
        ev = synth_events(n, seed=seed + i, **kw)
        res = run(ev, workers=workers)
        out[name] = res
        log(f"\n■ {name}（事象 {len(ev):,}件・測る {res['n_eval']:,}件・{len(res['plan'])}期間）")
        log("  判定1 当たるか: " + "・".join(
            f"{ARM_JA[a]} {_mark(res['fit'][a]['ok'])}（外れたマス {res['fit'][a]['bad']}/27・一番大きなずれ "
            f"{res['fit'][a]['worst_gap'] * 100:.1f}pt）" for a in ARMS))
        log("  t 分布の型が選んだ自由度: " + " ".join(nu_name(v) for v in res["picked_nu"]))
        log("  判定2 更新は効くか: " + "・".join(
            f"{ARM_JA[a]} {res['update'][a]['reading']}（" + "・".join(
                f"{j}本後 {e['diff'] / e['se'] if e['se'] else float('nan'):+.1f}SE" for j, e in res["update"][a]["effects"].items())
            + "）" for a in ARMS))
        h = res["hold"]
        log(f"  判定3: {h['reading']}（a {_mark(h['a'])}・b {_mark(h['b'])}）")
        stamp(name)
    return out


#: 判定1 の線の確かめに使う世界（合っている型だけを回す）
RULER_WORLDS: Tuple[Tuple[str, float], ...] = (("コーシーの世界", 1.0), ("t 分布（自由度 4）の世界", 4.0),
                                               ("正規の世界", float("inf")))

def _ruler_one(job) -> Dict:
    """合っている型で1回。27マスの「ずれ ÷ SE」（ずれが TOL を超えるマスだけ）と「Brier の差 ÷ SE」の一番大きな値。"""
    nu, seed, n, min_past = job
    ev = synth_events(n, nu=nu, seed=seed)
    plan = forward_plan(ev, min_past)
    pred = run_models(ev, plan, nus=(nu,))["pred"][0]
    Y, _ = outcomes(ev)
    base = base_rates(Y, plan)
    rows = np.sort(np.concatenate([sp["eval"] for sp in plan]))
    mo = months(ev.tau)[rows]
    cells = [cell_stats(pred[ji, ci, rows], Y[ji, ci, rows], base[ji, ci, rows], mo)
             for ji in range(len(STEPS)) for ci in range(len(CELLS))]
    over = [abs(c["gap"]) / c["gap_se"] for c in cells if abs(c["gap"]) > TOL]
    return {"n_eval": int(len(rows)), "z_gap": float(max(over)) if over else 0.0,
            "z_brier": float(max(c["dbrier"] / c["dbrier_se"] for c in cells)),
            "max_gap": float(max(abs(c["gap"]) for c in cells))}


def ruler(reps: int, workers: int, sizes: Sequence[Tuple[int, int]] = ((5600, MIN_PAST), (1500, 300)),
          seed: int = 1000) -> Dict:
    """
    物差しの確かめ（判定1 の線）。型の合っている世界を reps 回ずつ作り、合っている型（本当の自由度）だけを回して、
    27マスのどれかが偶然で外れる回数を、線の候補ごとに数える。sizes は (事象の数, 過去に要る件数)。
    事象が少ないほうは、標準誤差が TOL より大きくなって「SE の何倍か」の線が効く場面を見るため。
    """
    out: Dict = {}
    for n, min_past in sizes:
        for name, nu in RULER_WORLDS:
            jobs = [(nu, seed + i, n, min_past) for i in range(reps)]
            if workers > 1:
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    rows = list(ex.map(_ruler_one, jobs))
            else:
                rows = [_ruler_one(j) for j in jobs]
            zg = np.array([r["z_gap"] for r in rows])
            zb = np.array([r["z_brier"] for r in rows])
            fails = {f"{z:g}": int(((zg > z) | (zb > z)).sum()) for z in RULER_LINES}
            out[f"{name}・{n}"] = {"reps": reps, "n_eval": int(np.median([r["n_eval"] for r in rows])), "fails": fails,
                                  "max_gap_median": float(np.median([r["max_gap"] for r in rows])),
                                  "max_gap_max": float(max(r["max_gap"] for r in rows)),
                                  "z_gap_max": float(zg.max()), "z_brier_max": float(zb.max())}
            o = out[f"{name}・{n}"]
            log(f"  {name}・事象 {n:,}件（測る {o['n_eval']:,}件）× {reps}回: 合っている型が外れた回数 "
                + "・".join(f"{z}SE の線で {k}回" for z, k in fails.items())
                + f"（一番大きなずれ: 中央値 {o['max_gap_median'] * 100:.1f}pt・最大 {o['max_gap_max'] * 100:.1f}pt）")
            stamp(f"{name}・{n}")
    return out


# --------------------------------------------------------------------------- 結果を見た後に足した集計（判定に使わない。§109-1）
#
# 本番の結果（判定1〜3）を見た後に、「t 分布・正規の型が、更新後に下落確率を大きく出しすぎるのはなぜか」を見るために足した。
# 判定の線・予測の計算・上の関数は変えていない（足しただけ）。結果に合わせて作った集計なので、判定には使わない。

#: 到達後の本数の帯（1本目、2本目、…、21〜30本目）
AFTER_BANDS: Tuple[Tuple[int, int], ...] = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 15), (16, 20), (21, 30))
AFTER_TIER_BANDS: Tuple[Tuple[int, int], ...] = ((1, 5), (6, 10), (11, 20), (21, 30))
#: 同じ事象で決めて同じ事象で測るときの自由度（t 分布の型が期間ごとに選んだ 4・5 のうちの 4 と、正規）
AFTER_NUS: Tuple[float, ...] = (4.0, float("inf"))
AFTER_HEAD = 5


def half_iqr(x: np.ndarray) -> float:
    """四分位の幅 ÷ 2。"""
    q75, q25 = np.percentile(np.asarray(x, dtype=float), [75, 25])
    return float((q75 - q25) / 2.0)


def width_by_bar(ev: Events, bands: Sequence[Tuple[int, int]] = AFTER_BANDS) -> List[Dict]:
    """到達後の日足の大きさ（四分位の幅 ÷ 2）を、到達後の本数の帯ごとに。over_s = ŝ の何倍か、pct = 値動きそのもの。"""
    u = ev.u
    lr = u * ev.s[:, None]
    return [{"first": a, "last": b, "over_s": half_iqr(u[:, a - 1:b]), "pct": half_iqr(lr[:, a - 1:b])} for a, b in bands]


def width_by_tier(ev: Events, bands: Sequence[Tuple[int, int]] = AFTER_TIER_BANDS) -> List[Dict]:
    """
    ŝ の3等分（事象の全部の3等分。0 = 穏やか・2 = 荒い）ごとの、到達後の日足の大きさ。
    到達後の幅が ŝ に比例するなら、over_s（ŝ の何倍か）は3つとも同じになる。
    """
    u = ev.u
    lr = u * ev.s[:, None]
    lo, hi = np.quantile(ev.s, [1.0 / 3.0, 2.0 / 3.0])
    tier = np.where(ev.s <= lo, 0, np.where(ev.s > hi, 2, 1))
    out = []
    for t in (0, 1, 2):
        m = tier == t
        out.append({"tier": t, "n": int(m.sum()), "s_median": float(np.median(ev.s[m])),
                    "bands": [{"first": a, "last": b, "over_s": half_iqr(u[m, a - 1:b]), "pct": half_iqr(lr[m, a - 1:b])}
                              for a, b in bands]})
    return out


def direction_after(ev: Events, head: int = AFTER_HEAD, spans: Sequence[int] = (5, 20)) -> Dict:
    """
    到達後の最初の head 本の向きと、その後の向き。fall_after_down = 最初の head 本で下げた事象のうち、次の N本でも下げた割合
    （fall_after_up = 下げなかった事象のうち）。rank_corr = 最初の head 本の値動きと、次の spans[0] 本の値動きの順位の相関。
    """
    logp = np.log(ev.path)
    first = logp[:, head]
    down = first < 0
    out: Dict = {"head": head, "n_down": int(down.sum()), "n_up": int((~down).sum()), "spans": []}
    for a in spans:
        nxt = logp[:, head + a] - logp[:, head]
        out["spans"].append({"ahead": a, "fall_after_down": float((nxt[down] < 0).mean()) if down.any() else np.nan,
                             "fall_after_up": float((nxt[~down] < 0).mean()) if (~down).any() else np.nan,
                             "mean_after_down": float(np.expm1(nxt[down]).mean()) if down.any() else np.nan,
                             "mean_after_up": float(np.expm1(nxt[~down]).mean()) if (~down).any() else np.nan})
    nxt = logp[:, head + spans[0]] - logp[:, head]
    out["rank_corr"] = float(pd.Series(first).corr(pd.Series(nxt), method="spearman"))
    return out


def by_year(ev: Events) -> List[Dict]:
    """到達日の年ごとの、下落の頻度（KEY のマス。到達日から）・値動きの平均・到達後 POST 本の日足の大きさ（ŝ の何倍か）。"""
    Y, R = outcomes(ev)
    ki, ni = CELLS.index(KEY), AHEAD.index(KEY[0])
    u = ev.u
    year = np.asarray(ev.tau, dtype="datetime64[Y]").astype(np.int64) + 1970
    out = []
    for y in np.unique(year):
        m = year == y
        out.append({"year": int(y), "n": int(m.sum()), "freq": float(Y[0, ki, m].mean()), "mean": float(R[0, ni, m].mean()),
                    "over_s": half_iqr(u[m]), "s_median": float(np.median(ev.s[m]))})
    return out


def base_gap(ev: Events, plan: List[Dict]) -> Dict:
    """
    基準（過去の頻度）− 実際の頻度（過去と測る期間で、下落の起きやすさが違ったかを見る）。
    cells = 27マスの差と標準誤差、bad = 判定1 の ① を基準そのものに当てはめたときに外れるマスの数、
    higher = KEY のマスで基準のほうが高かった期間の数（決める時点ごと）、period_gap = 期間ごとの差の最小と最大。
    """
    Y, _ = outcomes(ev)
    base = base_rates(Y, plan)
    rows = np.sort(np.concatenate([sp["eval"] for sp in plan]))
    mo = months(ev.tau)[rows]
    cells = []
    for ji, j in enumerate(STEPS):
        for ci, (a, x) in enumerate(CELLS):
            gap, se = clustered_mean(base[ji, ci, rows] - Y[ji, ci, rows], mo)
            cells.append({"step": j, "ahead": a, "drop": x, "gap": gap, "gap_se": se})
    ki = CELLS.index(KEY)
    higher, span = {}, {}
    for ji, j in enumerate(STEPS):
        d = [float(base[ji, ki, sp["eval"]].mean() - Y[ji, ki, sp["eval"]].mean()) for sp in plan]
        higher[j] = int(sum(v > 0 for v in d))
        span[j] = [float(min(d)), float(max(d))]
    return {"cells": cells, "bad": int(sum(abs(c["gap"]) > max(Z_CELLS * c["gap_se"], TOL) for c in cells)),
            "periods": len(plan), "higher": higher, "period_gap": span}


def width_shape(u: np.ndarray) -> np.ndarray:
    """到達後 k 本目の日足の大きさの形（k 本目の u の四分位の幅 ÷ 全部の本数での平均。平均は 1）。"""
    q75, q25 = np.percentile(np.asarray(u, dtype=float), [75, 25], axis=0)
    d = q75 - q25
    return d / d.mean()


def smooth_shape(shape: np.ndarray, rates: Sequence[float] = tuple(np.arange(1.0, 30.5, 0.5))) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    形を a + b × exp(−k ÷ c)（k = 1, 2, …。数は3つ）でなめらかにする。a・b は最小二乗、c は rates の中で残りが一番小さいもの。
    返すのは（平均を 1 にそろえた形, 3つの数）。
    """
    shape = np.asarray(shape, dtype=float)
    k = np.arange(1, len(shape) + 1)
    best = None
    for c in rates:
        X = np.column_stack([np.ones(len(k)), np.exp(-k / c)])
        coef, *_ = np.linalg.lstsq(X, shape, rcond=None)
        err = float(((X @ coef - shape) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, float(c), coef)
    fit = best[2][0] + best[2][1] * np.exp(-k / best[1])
    return fit / fit.mean(), {"a": float(best[2][0]), "b": float(best[2][1]), "c": best[1]}


def loglik_shaped(u: np.ndarray, shape: np.ndarray, lam: np.ndarray = LAM, eta: np.ndarray = ETA,
                  counts: Sequence[int] = (5, 10, POST), chunk: int = 1024) -> Dict[int, np.ndarray]:
    """
    正規の型で、k 本目の足の幅を e^η × shape[k] と置いたときの対数尤度（返す形は loglik と同じ。shape が全部 1 なら
    loglik(u, ∞) と同じ値）。
    """
    u = np.asarray(u, dtype=np.float32)
    shape = np.asarray(shape, dtype=float)
    n = len(u)
    want = sorted({int(c) for c in counts if c > 0})
    if want and want[-1] > min(u.shape[1], len(shape)):
        raise ValueError(f"足・形が {min(u.shape[1], len(shape))}本ぶんしか無いのに {want[-1]}本ぶんを求めた")
    L, E = len(lam), len(eta)
    lam32, eta32, inv = lam.astype(np.float32), eta.astype(np.float32), np.exp(-eta).astype(np.float32)
    out = {c: np.empty((n, L * E), dtype=np.float32) for c in want}
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        acc = np.zeros((b - a, L, E), dtype=np.float32)
        for kk in range(want[-1] if want else 0):
            z = (u[a:b, kk, None] - lam32[None, :])[:, :, None] * (inv / np.float32(shape[kk]))[None, None, :]
            acc += log_pdf(z, float("inf")) - np.float32(np.log(shape[kk]))
            if kk + 1 in out:
                out[kk + 1][a:b] = (acc - np.float32(kk + 1) * eta32[None, None, :]).reshape(b - a, L * E)
    return out


def same_events(ev: Events, nu: float, shape: Optional[np.ndarray] = None, lam: np.ndarray = LAM, eta: np.ndarray = ETA,
                draws: int = MC_DRAWS, seed: int = MC_SEED) -> Dict:
    """
    同じ事象で事前分布を決めて、同じ事象で測る（前向きではないので「当たるか」には使えない。過去と測る期間の違いを
    取り除いて、型の置き方から来るずれだけを見る）。shape を渡すと、k 本目の足の幅を e^η × shape[k] と置く
    （正規の型だけ。幅の違う足の和は、正規なら幅が 2乗の和の平方根になる。t 分布には式が無い）。
    """
    u = ev.u
    counts = tuple(j for j in STEPS if j > 0) + (u.shape[1],)
    if shape is None:
        ll = loglik(u, nu, lam, eta, counts=counts)
        form = np.ones(u.shape[1])
    else:
        if not np.isinf(nu):
            raise ValueError("形を入れられるのは正規の型だけ（幅の違う t 分布の和には式が無い）")
        form = np.asarray(shape, dtype=float)
        ll = loglik_shaped(u, form, lam, eta, counts=counts)
    theta, marg, it = fit_prior(ll[u.shape[1]], lam, eta)
    w = prior_weights(theta, lam, eta)
    lam_g, eta_g = grid_axes(lam, eta)
    scale_g = np.exp(eta_g)
    cdf = SumCdf(draws=draws, seed=seed)
    Y, _ = outcomes(ev)
    month = months(ev.tau)
    cells = []
    for ji, j in enumerate(STEPS):
        post = w if j == 0 else posterior(w, ll[j])
        for ci, (a, x) in enumerate(CELLS):
            adj = float(np.sqrt(np.mean(form[j:j + a] ** 2)))            # 予測する a 本ぶんの幅の形
            p = predict(post, ev.s, nu, a, x, cdf, lam_g, scale_g * adj)
            y = Y[ji, ci].astype(float)
            gap, se = clustered_mean(p - y, month)
            cells.append({"step": j, "ahead": a, "drop": x, "pred": float(p.mean()), "freq": float(y.mean()), "gap": gap,
                          "gap_se": se, "brier": float(((p - y) ** 2).mean()), "auc": auc(p, y)})
    return {"nu": float(nu), "name": nu_name(nu), "shaped": shape is not None, "n": len(ev),
            "theta": [float(v) for v in theta], "marg": marg, "em": int(it), "cells": cells}


def hold_by_prob(ev: Events, plan: List[Dict], lam: np.ndarray = LAM, eta: np.ndarray = ETA, draws: int = MC_DRAWS,
                 seed: int = MC_SEED) -> Dict[int, Dict]:
    """
    下落確率で分けても、平均の伸びに差は無いか（判定3 は到達日の時点だけなので、5本後・10本後に更新した確率でも見る）。
    決める時点ごとに、測る事象を「KEY のマスの下落確率（正規の型・前向き。事前分布は過去だけで決める）」で3等分し
    （区切りは測る事象の全部の3等分）、上（確率が高い）と下を、判定3 と同じ物差し（a・b。2SE）で比べる。
    正規の型を使うのは速さのため（下落の線が 5%・10% のマスでは、t 分布の型とほぼ同じ並びになる）。
    """
    pred = run_models(ev, plan, nus=(float("inf"),), lam=lam, eta=eta, draws=draws, seed=seed)["pred"][0]
    Y, R = outcomes(ev)
    rows = np.sort(np.concatenate([sp["eval"] for sp in plan]))
    mo = months(ev.tau)[rows]
    ki, ni = CELLS.index(KEY), AHEAD.index(KEY[0])
    out: Dict[int, Dict] = {}
    for ji, j in enumerate(STEPS):
        p = pred[ji, ki, rows].astype(float)
        lo, hi = np.quantile(p, [1.0 / 3.0, 2.0 / 3.0])
        tier = np.where(p <= lo, 0, np.where(p > hi, 2, 1))
        h = judge_hold(tier, Y[ji, ki, rows], R[ji, ni, rows], mo)
        h["tiers"] = [hold_table(R[ji][:, rows[tier == t]], mo[tier == t]) for t in (0, 1, 2)]
        h["pred"] = [float(p[tier == t].mean()) for t in (0, 1, 2)]
        out[j] = h
    return out


def gap_summary(cells: Sequence[Dict]) -> Dict[int, Dict[str, float]]:
    """決める時点ごとの、下落の線が 5%・10% のマスの「予測の平均 − 実際の頻度」の最小・最大・平均。"""
    out = {}
    for j in sorted({c["step"] for c in cells}):
        g = np.array([c["gap"] for c in cells if c["step"] == j and c["drop"] > 0])
        out[j] = {"min": float(g.min()), "max": float(g.max()), "mean": float(g.mean())}
    return out


def after(ev: Events, plan: List[Dict], lam: np.ndarray = LAM, eta: np.ndarray = ETA, draws: int = MC_DRAWS,
          seed: int = MC_SEED, nus: Sequence[float] = AFTER_NUS, note: Callable[[str], None] = _quiet) -> Dict:
    """結果を見た後に足した集計の一式（判定に使わない。集計だけを返す）。"""
    res: Dict = {"n_events": len(ev), "width_by_bar": width_by_bar(ev), "width_by_tier": width_by_tier(ev),
                 "direction": direction_after(ev), "by_year": by_year(ev), "base_gap": base_gap(ev, plan)}
    note("到達後の日足の大きさ・向き・年ごと・基準のずれを数えた")
    res["hold_by_prob"] = hold_by_prob(ev, plan, lam, eta, draws, seed)
    note("下落確率（正規の型・前向き）の3等分で、上と下を比べた")
    shape = width_shape(ev.u)
    smooth, coef = smooth_shape(shape)
    res["shape"] = {"by_bar": [float(v) for v in shape], "smooth": [float(v) for v in smooth], "coef": coef}
    res["same_events"] = []
    for nu in nus:
        res["same_events"].append({"form": "flat", **same_events(ev, float(nu), None, lam, eta, draws, seed)})
        note(f"同じ事象で決めて同じ事象で測った: 自由度 {nu_name(nu)}（形を入れない）")
    for name, form in (("by_bar", shape), ("smooth", smooth)):
        res["same_events"].append({"form": name, **same_events(ev, float("inf"), form, lam, eta, draws, seed)})
        note(f"同じ事象で決めて同じ事象で測った: 正規・到達後の本数ごとの幅の形を入れる（{'本数ごと' if name == 'by_bar' else 'なめらかな形'}）")
    return res


def report_after(res: Dict) -> None:
    """結果を見た後に足した集計の表示（集計だけ）。"""
    log(f"\n■ 結果を見た後に足した集計（判定に使わない。事象の全部 {res['n_events']:,}件）")
    log("  到達後の日足の大きさ（四分位の幅 ÷ 2。ŝ = 到達前 60本の同じ物差し）")
    for r in res["width_by_bar"]:
        name = f"{r['first']}本目" if r["first"] == r["last"] else f"{r['first']}〜{r['last']}本目"
        log(f"     {name}: ŝ の {r['over_s']:.2f}倍（値動きそのものでは {r['pct'] * 100:.2f}%）")
    log("  ŝ の3等分ごと（事象の全部の3等分。到達後の幅が ŝ に比例するなら、倍率は3つとも同じ）")
    for r in res["width_by_tier"]:
        log(f"     {('下（穏やか）', '中', '上（荒い）')[r['tier']]}: {r['n']:,}件・ŝ の中央値 {r['s_median'] * 100:.2f}%・" + "・".join(
            f"{b['first']}〜{b['last']}本目 {b['over_s']:.2f}倍（{b['pct'] * 100:.2f}%）" for b in r["bands"]))
    d = res["direction"]
    log(f"  向き: 最初の {d['head']}本で下げた事象 {d['n_down']:,}件・下げなかった事象 {d['n_up']:,}件")
    for s in d["spans"]:
        log(f"     次の {s['ahead']}本で下げた割合: 下げた事象 {_pct(s['fall_after_down'])}・下げなかった事象 {_pct(s['fall_after_up'])}"
            f"（次の {s['ahead']}本の平均 {_ret(s['mean_after_down'])}・{_ret(s['mean_after_up'])}）")
    log(f"     最初の {d['head']}本と次の {d['spans'][0]['ahead']}本の値動きの順位の相関: {d['rank_corr']:+.3f}")
    log(f"  下落確率（正規の型・前向き。{KEY[0]}本後に {_drop_name(KEY[1])}）で測る事象を3等分したときの、上（確率が高い）と下"
        f"（判定3 と同じ物差し。判定3 そのものは到達日の時点・ŝ の3等分）")
    for j, h in res["hold_by_prob"].items():
        fa, fb = h["freq"], h["mean"]
        log(f"     {_step_name(j)}: 予測の平均 下 {_pct(h['pred'][0])}・中 {_pct(h['pred'][1])}・上 {_pct(h['pred'][2])}")
        log(f"        a 下落の頻度: 上 {_pct(fa['m1'])}（{fa['n1']:,}件）・下 {_pct(fa['m0'])}（{fa['n0']:,}件）・差 {_pt(fa['diff'])}"
            f"（SE {fa['se'] * 100:.1f}pt）→ {_mark(h['a'])}")
        log(f"        b {KEY[0]}本後までの平均: 上 {_ret(fb['m1'])}・下 {_ret(fb['m0'])}・差 {_pt(fb['diff'], 2)}（SE {fb['se'] * 100:.2f}pt）"
            f"→ {_mark(h['b'])}" + ("（逆向きに 2SE 超）" if h["b_rev"] else "") + f"  → {h['reading']}")
        log("        " + "・".join(
            f"{name}: 中央値 {_ret(t[AHEAD.index(KEY[0])].get('median', np.nan))}・+10%以上 {_pct(t[AHEAD.index(KEY[0])].get('up10', np.nan))}"
            for name, t in zip(("下", "中", "上"), h["tiers"])))
    log(f"  到達日の年ごと（下落 = {KEY[0]}本後に {_drop_name(KEY[1])}。到達日から）")
    for r in res["by_year"]:
        log(f"     {r['year']}年: {r['n']:>5,}件・下落の頻度 {_pct(r['freq'])}・{KEY[0]}本後までの平均 {_ret(r['mean'])}・"
            f"到達後 {POST}本の日足の大きさ ŝ の {r['over_s']:.2f}倍・ŝ の中央値 {r['s_median'] * 100:.2f}%")
    g = res["base_gap"]
    gaps = np.array([c["gap"] for c in g["cells"]])
    zs = np.array([c["gap"] / c["gap_se"] if c["gap_se"] else np.nan for c in g["cells"]])
    log(f"  基準（過去の頻度）− 実際の頻度（前向きの期間。27マス）: {_pt(gaps.min())}〜{_pt(gaps.max())}・差 ÷ SE は "
        f"{np.nanmin(zs):+.1f}〜{np.nanmax(zs):+.1f}・判定1 の ① を基準そのものに当てはめると外れるマス {g['bad']}/27")
    log("     " + f"{KEY[0]}本後に {_drop_name(KEY[1])} のマスで、基準のほうが高かった期間: " + "・".join(
        f"{_step_name(j)} {g['higher'][j]}/{g['periods']}（期間ごとの差 {_pt(g['period_gap'][j][0])}〜{_pt(g['period_gap'][j][1])}）"
        for j in g["higher"]))
    sh = res["shape"]
    log("  到達後 k 本目の日足の大きさの形（30本の平均 = 1）")
    log("     本数ごと: " + " ".join(f"{v:.2f}" for v in sh["by_bar"]))
    log(f"     なめらかな形 {sh['coef']['a']:.3f} + {sh['coef']['b']:.3f} × exp(−k ÷ {sh['coef']['c']:g}): "
        + " ".join(f"{v:.2f}" for v in sh["smooth"]))
    log("  同じ事象で事前分布を決めて、同じ事象で測る（前向きではない。「予測の平均 − 実際の頻度」。下落の線が 5%・10% の 6マスの 最小〜最大（平均））")
    for r in res["same_events"]:
        name = f"{'正規' if r['nu'] is None or np.isinf(r['nu']) else 't 分布（自由度 ' + r['name'] + '）'}・" + {
            "flat": "形を入れない", "by_bar": "形を入れる（本数ごと）", "smooth": "形を入れる（なめらかな形）"}[r["form"]]
        s = gap_summary(r["cells"])
        log(f"     {name}: " + "・".join(
            f"{_step_name(j)} {_pt(s[j]['min'])}〜{_pt(s[j]['max'])}（{_pt(s[j]['mean'], 2)}）" for j in s)
            + f"・周辺対数尤度 {r['marg']:.3f}")
        for j in s:
            cs = [c for c in r["cells"] if c["step"] == j]
            log(f"        {_step_name(j)}: " + "  ".join(
                f"{c['ahead']}本・{_drop_name(c['drop'])} {_pt(c['gap'])}" for c in cs)
                + f"  ／ Brier（9マスの平均）{np.mean([c['brier'] for c in cs]):.5f}・AUC（6マスの平均）"
                  f"{np.mean([c['auc'] for c in cs if c['drop'] > 0]):.3f}")


# --------------------------------------------------------------------------- 入口

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="実験136: +10% 到達後の下落確率を、日足ごとに更新するベイズ推定で当てられるか")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--check-only", action="store_true", help="候補と事象の件数だけ（到達後の値動きは集計しない）")
    ap.add_argument("--selfcheck", action="store_true", help="物差しの確かめ（作りものの世界。実データは読まない）")
    ap.add_argument("--ruler", type=int, default=0, metavar="N",
                    help="物差しの確かめ（判定1 の線）: 合っている型を N 回ずつ回し、偶然で外れる回数を数える（実データは読まない）")
    ap.add_argument("--after", action="store_true",
                    help="結果を見た後に足した集計だけ（判定に使わない。到達後の日足の大きさの形と、同じ事象で決めて測る確かめ）")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="自由度ごとの計算を分ける数")
    ap.add_argument("--out", default=None, help="集計の書き出し先（既定は data-dir の e136.json）")
    args = ap.parse_args(argv)
    out_path = args.out or os.path.join(args.data_dir, "e136.json")

    log("=" * 78)
    log("実験136 +10% に届いた後の下落確率を、日足が届くたびに事後分布を更新するベイズ推定で当てられるか（検証だけ）")
    log(f"  測り始め: 終値で +{REACH * 100:g}% に届いた日の終値 / 下落: N = {'・'.join(map(str, AHEAD))} 本後の終値が "
        f"X = {'・'.join(f'{x * 100:g}' for x in DROPS)} %以上安い / 決める時点: 到達後 {'・'.join(map(str, STEPS))} 本")
    log(f"  型: コーシー（ν = 1）・t 分布（ν は過去で決める）・正規 / 判定1 は 27マスで max({Z_CELLS:g}SE, {TOL * 100:g}pt)、"
        f"判定2・3 は {Z:g}SE")
    log("=" * 78)

    def write(res: Dict, suffix: str = "") -> None:
        path = os.path.splitext(out_path)[0] + suffix + ".json"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(E134._plain(res), fh, ensure_ascii=False, indent=1)
        stamp(f"集計を書いた: {path}")

    if args.ruler:
        log(f"\n■ 物差しの確かめ（判定1 の線）: 合っている型を {args.ruler}回ずつ（実データは読まない）")
        write(ruler(args.ruler, args.workers), "_ruler")
        return 0
    if args.selfcheck:
        write(selfcheck(args.workers), "_selfcheck")
        return 0

    panel, cands, funnel = candidate_panel(args.data_dir)
    stamp(f"日足 {len(panel):,}行から候補 {len(cands):,}件を作り直した")
    match = oof_match(cands, args.data_dir)
    ev, counts = build_events(panel, cands)
    plan = forward_plan(ev)
    report_population(funnel, match, counts, ev, plan, cands)
    if match is not None and (match["oof_only"] or match["mine_only"] or match["label_same"] != match["both"]):
        raise SystemExit("作り直した候補が本番の out-of-fold と合わない。先に原因を調べる")
    if args.check_only:
        log("\n  （確かめだけ。到達後の値動きは集計していない）")
        return 0
    if args.after:
        del panel
        res = after(ev, plan, note=stamp)
        report_after(res)
        write(res, "_after")
        return 0

    days = np.sort(panel["Date"].unique()).astype("datetime64[ns]")
    extra = {"after_label": label_day_table(panel, cands)}
    del panel
    try:
        hit = passed_mask(ev, args.data_dir, days)
        _, R = outcomes(ev)
        extra["passed"] = hold_table(R[0][:, hit], months(ev.tau)[hit])
    except SystemExit as e:
        log(f"  （購入条件を通った行の表は作らない: {e}）")
    res = run(ev, plan, workers=args.workers, note=stamp)
    res.update(extra)
    res["population"] = {"funnel": funnel, "counts": counts,
                         "match": {k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in (match or {}).items()}}
    report(res)
    write(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
