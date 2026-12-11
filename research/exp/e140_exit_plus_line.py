#!/usr/bin/env python3
"""
実験140: 買った後、含み益がプラスで引けた日の全部（まだ +10% の指値に届いていない日）で、型の下落期待値が「売る線」を超えたら
翌朝売る売り方を、今の売り方と比べる
（1取引あたりの判定と、同時に3銘柄までの枠の模擬。検証だけ。本番の売りのルール・買いの規則・モデル・画面は変えない）。

経緯（docs/MODEL_ADOPTION_RULES.md §111〜§112-2・§113）
  実験138・139 は、含み益が +5〜8% で引けた日だけを見た。運用者から「+5〜8 は例なので、実際にはプラスで抱えてるものすべて」
  という話があった（2026-12-10）。対象を、含み益がプラスで引けた日の全部に広げる。
  運用者の選択（2026-12-10、AskUserQuestion）: 途中で売るのは、買った銘柄の「2〜3割ほど」まで
    → 売る線は「過去の取引で、型が売るのが 4件に1件ほどになる高さ」。1割・半分・「正なら売る」は参考に並べる

取引の約束（実験131・135・138・139 と同じ。research/live_track.py の forward・simulate と同じ数え方）
  選定日（0日目）の翌営業日（1日目）の寄りで買う。+10% の指値は毎日置き、高値が届いた日に +10% ちょうどで売れる。
  今の売り方  指値に届かなければ 20日目の終値で売る
  早く売る    k日目（1〜19）の引けの後に、その日までの値だけで決め、売ると決めたら k+1 日目の寄りで売る（寄りが +10% を
              超えていたら +10%）。枠は、売った日の翌営業日（k+2 日目）から空く
  損益は %。手数料・税・すべりは入れない

場面
  k日目（1〜19）の引けで、まだ指値に届いておらず、終値の含み益が 0% を超えている（取引, 日）。1つの取引に何日もありうる。
  指値に届いていなければ終値の含み益は +10% 未満。含み益の帯は +0〜1%（0% は入れない）・+1〜3%・+3〜5%・+5〜8%・+8〜10%
  （下の端を含み、上の端を含まない）

型（実験138 の主の型をそのまま使う。関数もそのまま呼ぶ）
  t 分布・向きも幅も買ってからの日足で更新する・事前分布は「向きの2つは過去の取引の全部、幅の3つは過去の同じ対象の取引」
  から。場面ごとに、届く確率・待つ損益の期待値・下落期待値（今の含み益 − 待つ損益の期待値）を出す。乱数の種と対の数は
  実験138 と同じなので、+3〜10% の場面の予測は実験138 と同じ数になる
  参考: 更新なしの型（事前分布のまま。買ってからの日足は、今の含み益と残りの日数にしか使わない）

売る線（期間ごと。その期間より前に結果の出ている取引だけで決める）
  期間ごとに、過去の同じ対象の取引（その期間の過去の行の分布で付けた百分位が3本とも 85 以上。ŝ の測れた取引）の場面を、
  その期間に決めた形・事前分布で予測し、取引ごとに「場面の中でいちばん高い下落期待値」を取る。売る線 = その大きいほうから
  ⌈割合 × 過去の同じ対象の取引の数⌉ 番目の値（場面の無い取引も数に入れる。割合 = 4件に1件 = 0.25）。
  前向きの期間の取引は、下落期待値がこの線以上になった最初の場面の翌朝に売る。そうならなければ今の売り方のまま

比べる規則（どれも、惜しい帯以上の取引の、プラスの場面だけで売る）
  主（判定する）  型の線（4件に1件）
  参考            型の線（1割・半分）／ 型で正なら売る（線 = 0。実験138 の規則を広げたもの）／ 一律（プラスで引けた最初の日の
                  翌朝に売る）／ 含み益だけの線（終値の含み益が線以上なら売る。線は同じ決め方で、過去の取引で売るのが同じ割合に
                  なる高さ。型を使わない相手）／ 更新なしの型の線（同じ決め方。買ってからの日足で幅・向きを更新しない相手）

判定
  判定A（1取引あたり。惜しい帯以上・主の規則。実験138 の判定3 と同じ線。運用者の選択 2026-12-10「平均が上がる」）
      a  売った取引が 30件以上ある（満たなければ「判定できない」）
      b  売った損益 − 待った損益 の平均が 2SE を超えて正（標準誤差は選定日の月でまとめる）
      c  でたらめに選んで売るより良い（同じ数の場面／同じ数の取引をでたらめに選ぶ。各 1万回。p ≤ 0.025 が両方）
      a・b・c がそろえば「使える」。b だけなら「早く売ること自体の効き目で、型の見分けではない」。b を外せば「使えない」
  判定B（資金全体。本番の買い方 = 3本とも 95 以上・その日の上位2件・同時に3銘柄。実験139 と同じ線。運用者の選択 2026-12-10
      「本番の買い方で判定」）
      資金全体の月の損益の差（主の規則 − 今の売り方）が、標準誤差（月を単位・月のブロックのブートストラップの大きいほう）の
      2倍を超えて正なら「上がる」、負なら「下がる」、どちらでもなければ「どちらとも言えない」

先に決めた読み方
  - 結論は判定A と判定B を並べて書く。A が「使える」で B が「下がる」でなければ「型の線で売ると 1取引あたりは良くなる」。
    資金全体でも良くなると言えるのは B が「上がる」のときだけ
  - A が「使える」でも、型の上乗せ（主の規則の損益 − 含み益だけの線の損益。場面のある取引の全部でならす）が 2SE を
    超えなければ、「高い含み益で売ること自体の効き目で、型（日足のベイズ更新）の分とは言えない」と書く。
    主の規則 − 更新なしの型の線 が 2SE を超えなければ「買ってからの日足で幅・向きを更新した分は確かめられない」と書く
  - +3〜10% の帯の成績（一律に売る − 待つ）は、実験138 でもう見ている（惜しい帯以上: +3〜5% +0.88pt・+5〜8% +0.15pt・
    +8〜10% +1.19pt）。型の線が高い含み益の場面を選ぶなら、判定A の正の結果は、同じデータでのなぞり直しにすぎない。
    売った場面の含み益の帯の内訳と、帯ごとの「売った損益 − 待った損益」を必ず並べる。新しいのは +0〜3% の場面と、
    帯をまたいだ線
  - 判定B は、本番の買い方では買える取引が 70件ほどで、見つけられるのは月 ±0.8〜0.9pt 前後より大きい差だけ
    （物差しの確かめ。§113-0）。「どちらとも言えない」は「差が無い」ではない
  - 判定A が「使えない」は「効き目が無い」ではない。型のとおりの作りものの世界でも、型が見込む効き目（+0.4〜1.5pt）は
    標準誤差の 2倍（+1.2〜1.8pt）に届かない（判定の出方の確かめ。§113-0）
  - 線の高さ（1割・半分・正なら売る）・一律・ほかの買い方の形は参考。2SE を超えても判定は変えない（並べる数が多いので、
    どれかは偶然で超えやすい）
  - 前向きの期間で主の規則が売る割合が、決めた高さ（25%）から 10ポイントを超えてずれたら（15% 未満・35% 超）、
    「線は、運用者の選んだ高さになっていない」と書く（線は過去の取引で決めるので、ずれうる）
  - 早く売れば大きな負け（−10% 以下）は必ず減る。判定は平均で見る（実験135・138 と同じ）
  - 型の「今売る損益」は k日目の終値の含み益と置く（型は翌朝の寄りを知らない）。実際の損益は翌朝の寄りで数える
  - 「使える」「上がる」が出ても、本番の売り方は変えない（検証だけ）

参考（判定に使わない）
  - 型を使わない数: 場面を「含み益の帯 × 日の帯」に分けた「翌朝売る − 待つ」・指値に届いた割合・待った損益。
    対象 3つ × 帯ごとの「最初の場面の翌朝に一律に売る − 待つ」（+3〜10% の帯は実験138 と同じ数になる）
  - 型の予測と実際（測れているかの読み）: 場面の全体・含み益の帯ごと・日の帯ごとの、届く確率・待つ損益・下がる分の
    「予測 → 実際」。差が 4SE を超えるマスを「外れ」と書く。線の 4SE は実験138 の線の確かめ（+5〜8% の帯）で決めたもので、
    広げた場面では線の確かめを回していない。だから判定にしない
  - 日足の更新の読み: 届く確率の Brier の差（更新あり − 更新なし）。−2SE より下なら「効く」
  - 見分けの読み: 下落期待値の予測で場面を 3等分した「実際の下落（含み益 − 待った損益）」の 高い組 − 低い組、
    含み益の帯をそろえた見分けの読み（帯ごとに予測の高い半分 − 低い半分）
  - 枠の模擬のほかの買い方の形（月に2件まで・同時に1〜2銘柄・85 以上まで買う）、内訳（取引ごとの分・回転の分）、
    枠がいつも埋まるときの目安
  - 通った行（買った銘柄。惜しい帯以上の一部）の 1取引あたりの数

確かめ（本番の成績を見る前に回す）
  --selfcheck    部品の確かめ（作りものの世界。実データは読まない）
  --worlds       判定の出方の確かめ（型の分かっている作りものの世界で同じ一式を回す。実データは読まない）
  --ruler N      枠の模擬の物差しの確かめ（含み益の線で 4件に1件を売る規則。作りものの候補の表を N 回ずつ。実データは読まない）
  --check-only   件数だけ（型は回さない。成績は出さない）
  --check-lines  型を回して、売る線と、前向きの期間で売る取引の数・売る日・売る場面の含み益まで（損益は出さない）

  python3 research/exp/e140_exit_plus_line.py --selfcheck
  python3 research/exp/e140_exit_plus_line.py --worlds
  python3 research/exp/e140_exit_plus_line.py --ruler 300
  python3 research/exp/e140_exit_plus_line.py --check-only
  python3 research/exp/e140_exit_plus_line.py --check-lines
  python3 research/exp/e140_exit_plus_line.py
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e131_exit_rl as E131  # noqa: E402
import e134_cluster_candidates as E134  # noqa: E402
import e135_cluster_exit as E135  # noqa: E402
import e136_bayes_after_reach as E  # noqa: E402
import e138_exit_before_reach as E8  # noqa: E402
import e139_slot_turnover as E9  # noqa: E402

# --------------------------------------------------------------------------- 決めたこと
HOLD = E131.HOLD
PRE = E131.PRE
LIMIT = E131.LIMIT
LOSS = E134.LOSS
LINE = E134.LINE
NEAR = E134.NEAR
#: 含み益の帯（k日目の終値の含み益 %）。最初の帯は 0% を入れない（0% 超）。ほかは下の端を含み、上の端を含まない
GAIN_BANDS: Tuple[Tuple[float, float], ...] = ((0.0, 1.0), (1.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 10.0))
DAY_BANDS: Tuple[Tuple[int, int], ...] = E8.BANDS
#: 判定の対象（1取引あたり）と、判定する買い方の形（資金全体）。運用者の選択（実験138・139 と同じ）
JUDGED = E135.SET_NEAR
JUDGED_FORM = E9.JUDGED_FORM
#: 型（実験138 の主の型と、「更新なし」）
MAIN, NOUP = E8.MAIN, E8.NOUP
#: 売る線の高さ = 過去の同じ対象の取引で、売るのが何割になるか。主は 4件に1件（運用者の選択 2026-12-10「2〜3割ほど」）
SHARE = 0.25
SHARES: Tuple[float, ...] = (0.10, 0.25, 0.50)
#: 線を決めるのに要る、過去の同じ対象の取引の数（満たない期間は線を決めず、その期間は早く売らない）
MIN_LINE_SET = 100
#: 前向きの期間で主の規則が売る割合が、決めた高さからこのポイントを超えてずれたら「高さがずれた」と書く
SHARE_TOL = 10.0
#: 判定の線（実験138・139 と同じ）
Z = E8.Z                      # 判定A b・判定B・上乗せの読み
Z_CELL = E8.Z_GROUP           # 型の予測と実際の「外れ」（参考）
MIN_SOLD = E8.MIN_SOLD
PERM_P = E8.PERM_P
N_PERM = E8.N_PERM            # 判定A c（主の規則）
N_PERM_REF = 2000             # 参考の規則
N_BOOT = E9.N_BOOT
BOOT_SEED = 140
#: 先の値動きの乱数（実験138 と同じ対の数・種。同じ場面は同じ予測になる）
N_PAIRS = E8.N_PAIRS
SIM_SEED = E8.SIM_SEED
#: 基準の確率・地図のマスに要る場面の数
CELL_MIN_N = 30


@dataclass(frozen=True)
class Rule:
    """
    売る規則。kind = 点の種類（model = 型の下落期待値・noup = 更新なしの型の下落期待値・gain = 終値の含み益・
    zero = 型の下落期待値が正・all = 一律）、share = 線の高さ（過去の同じ対象の取引で売るのが何割か。zero・all では使わない）。
    """
    key: str
    ja: str
    kind: str
    share: float = float("nan")


def _share_ja(share: float) -> str:
    return {0.10: "1割", 0.25: "4件に1件", 0.50: "半分"}.get(share, f"{share * 100:g}%")


#: 規則。最初が主（判定する）
RULES: Tuple[Rule, ...] = (
    Rule("m25", f"型の線（{_share_ja(0.25)}）", "model", 0.25),
    Rule("m10", f"型の線（{_share_ja(0.10)}）", "model", 0.10),
    Rule("m50", f"型の線（{_share_ja(0.50)}）", "model", 0.50),
    Rule("m0", "型で正なら売る（線 = 0）", "zero"),
    Rule("all", "一律（プラスで引けた最初の日の翌朝に売る）", "all"),
    Rule("g25", f"含み益だけの線（{_share_ja(0.25)}）", "gain", 0.25),
    Rule("g10", f"含み益だけの線（{_share_ja(0.10)}）", "gain", 0.10),
    Rule("g50", f"含み益だけの線（{_share_ja(0.50)}）", "gain", 0.50),
    Rule("n25", f"更新なしの型の線（{_share_ja(0.25)}）", "noup", 0.25),
    Rule("n10", f"更新なしの型の線（{_share_ja(0.10)}）", "noup", 0.10),
    Rule("n50", f"更新なしの型の線（{_share_ja(0.50)}）", "noup", 0.50),
)
MAIN_RULE = RULES[0].key
RULE_BY_KEY: Dict[str, Rule] = {r.key: r for r in RULES}
#: 枠の模擬に入れる規則
SLOT_RULES: Tuple[str, ...] = ("m25", "m10", "m50", "m0", "all", "g25", "n25")
#: 上乗せの読み（主の規則 − 相手。同じ高さどうし）
GAPS: Tuple[Tuple[str, str], ...] = (("m25", "g25"), ("m25", "n25"), ("m25", "all"), ("m10", "g10"), ("m10", "n10"),
                                     ("m50", "g50"), ("m50", "n50"), ("m0", "all"))
#: 買い方の形（実験139 と同じ。候補の全部から買う形は、型の予測を惜しい帯以上にしか出さないので入れない）
FORMS: Tuple[E9.Form, ...] = tuple(f for f in E9.FORMS if f.key != "all")

#: 判定の出方の確かめ（--worlds）で使う世界の大きさ。惜しい帯以上・通った行の件数を実データの件数（1,098件・219件）に近づけた
WORLD_N = 9000
WORLD_NEAR = E8.RULER_NEAR
WORLD_PASSED = 0.04
WORLD_PAIRS = 4000
#: 枠の模擬の物差しの確かめ（--ruler）の線（実験139 と同じ）
RULER_SE_RATIO = E9.RULER_SE_RATIO
RULER_FALSE_UP = E9.RULER_FALSE_UP
RULER_BOOT = E9.RULER_BOOT
RULER_SEED = 1_400_000
RULER_WORLDS: Tuple[str, ...] = ("null", "real", "early", "revert", "momentum")

DATA_DIR = E135.DATA_DIR
log = E.log
stamp = E.stamp
_num = E8._num


def line_key(kind: str, share: float) -> str:
    return f"{kind}:{share:g}"


def band_name(bi: int) -> str:
    a, b = GAIN_BANDS[bi]
    return f"+{a:g}〜{b:g}%"


def day_name(bi: int) -> str:
    a, b = DAY_BANDS[bi]
    return f"{a}〜{b}日目"


# --------------------------------------------------------------------------- 場面

def plus_table(X) -> np.ndarray:
    """
    場面の表（(行, HOLD − 1) の真偽。列 k − 1 = k日目）: k日目の引けでまだ指値に届いておらず（hit_day > k）、終値の含み益が
    0% を超え +LIMIT% 未満。X は取引の表（E8.Trades）でも候補の表（E9.Book）でもよい（hit_day と gain を使う）。
    """
    k = np.arange(1, HOLD)
    g = X.gain
    return (X.hit_day[:, None] > k[None, :]) & (g > 0.0) & (g < LIMIT)


def gain_band(g: np.ndarray) -> np.ndarray:
    """含み益の帯の番号（GAIN_BANDS。帯の外は −1）。最初の帯は 0% を入れない。"""
    g = np.asarray(g, dtype=float)
    out = np.full(g.shape, -1, dtype=np.int64)
    with np.errstate(invalid="ignore"):
        for bi, (a, b) in enumerate(GAIN_BANDS):
            out[((g > a) if bi == 0 else (g >= a)) & (g < b)] = bi
    return out


# --------------------------------------------------------------------------- 型の予測

def run_models(T: E8.Trades, plan: List[Dict], scene: np.ndarray, rows: np.ndarray, arms: Sequence[E8.Arm] = (MAIN, NOUP),
               nus: Sequence[float] = E8.NUS, lam: np.ndarray = E8.LAM, eta: np.ndarray = E8.ETA, workers: int = 1,
               pairs: int = N_PAIRS, seed: int = SIM_SEED, min_set: int = E8.MIN_PAST_SET,
               note: Callable[[str], None] = E._quiet) -> Dict:
    """
    型の予測。期間ごとに (1) 測る取引（rows のうち、その期間の取引）の場面と、(2) 売る線を決めるための、過去の同じ対象の取引
    （plan の past_set。無ければ past）の場面を、その期間に決めた形・事前分布・自由度・κ で予測する。当てはめと予測は実験138 の
    _fit_period をそのまま呼ぶ（1つの期間 = 1つの仕事。形・事前分布は過去の取引だけで決まる）。ŝ が測れない取引は入れない。
    返すのは
      pred[型][数]   (行, HOLD − 1) の表（測る取引の場面。数えていない場面は NaN。E8.run_models と同じ形）
      past[期間]     {"rows": 過去の同じ対象の取引のうち場面のある行, "n": 過去の同じ対象の取引の数, 型: 待つ損益の期待値の表
                     （(rows の数, HOLD − 1)）}
      post_lam・post_wide（主の型の事後分布の平均）、fit[期間]（決めた数）
    """
    n = len(T)
    arms = tuple(arms)
    ok = np.isfinite(T.s)
    U = np.where(ok[:, None], T.u, 0.0)
    X = T.x
    scene = np.asarray(scene, dtype=bool)
    rows = np.asarray(rows, dtype=bool) & ok
    jobs, metas = [], []
    for sp in plan:
        past = sp["past"][ok[sp["past"]]]
        pset = np.asarray(sp.get("past_set", sp["past"]))
        pset = pset[ok[pset]]
        in_set = np.isin(past, pset)
        ev = sp["eval"][rows[sp["eval"]] & scene[sp["eval"]].any(axis=1)]
        ps = pset[scene[pset].any(axis=1)]
        both = np.concatenate([ev, ps]).astype(np.int64)
        kap = E8.excursion_ratio(T.C[past], T.H[past])
        jobs.append((sp["period"], U[past], T.s[past], in_set, U[both], T.s[both], X[both],
                     {E8.arm_key(a): scene[both] for a in arms}, kap["kappa"], tuple(float(v) for v in nus), lam, eta,
                     pairs, seed, arms, min_set))
        metas.append((ev, ps, int(len(pset)), kap))
    outs = []

    def tell(o: Dict, meta) -> None:
        note(f"{o['period']}: 過去の取引 {o['n_past']:,}件（同じ対象 {o['n_past_set']:,}件）で形と事前分布を決め、測る取引 "
             f"{len(meta[0]):,}件と、線を決める過去の同じ対象の取引 {len(meta[1]):,}件の、場面 {len(o['rows_i']):,}個を予測した")

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            for o, meta in zip(ex.map(E8._fit_period, jobs), metas):
                outs.append(o)
                tell(o, meta)
    else:
        for job, meta in zip(jobs, metas):
            outs.append(E8._fit_period(job))
            tell(outs[-1], meta)
    blank = lambda: np.full((n, HOLD - 1), np.nan)      # noqa: E731
    pred = {E8.arm_key(a): {q: blank() for q in E8.QUANT} for a in arms}
    post_lam, post_wide = blank(), blank()
    past: Dict[str, Dict] = {}
    fit: Dict[str, Dict] = {}
    qe = E8.QUANT.index("e")
    for o, (ev, ps, n_set, kap) in zip(outs, metas):
        i, k = o["rows_i"], o["rows_k"]
        fwd = i < len(ev)
        entry: Dict = {"rows": ps, "n": n_set}
        for a in arms:
            key = E8.arm_key(a)
            for qi, q in enumerate(E8.QUANT):
                pred[key][q][ev[i[fwd]], k[fwd]] = o["pred"][key][fwd, qi]
            e = np.full((len(ps), HOLD - 1), np.nan)
            e[i[~fwd] - len(ev), k[~fwd]] = o["pred"][key][~fwd, qe]
            entry[key] = e
        post_lam[ev[i[fwd]], k[fwd]] = o["post_lam"][fwd]
        post_wide[ev[i[fwd]], k[fwd]] = o["post_wide"][fwd]
        past[o["period"]] = entry
        fit[o["period"]] = {"n_past": o["n_past"], "n_past_set": o["n_past_set"], "use_set": o["use_set"], "nu": o["nu"],
                            "theta_all": o["theta"][o["nu"]], "thetas": o["thetas"],
                            "marg": {E.nu_name(v): m for v, m in o["marg"].items()},
                            "coef": o["coef"], "clipped": o["clipped"], "shape": o["shape"], "kappa": kap["kappa"],
                            "kappa_raw": kap["raw"], "scenes": int(fwd.sum()), "trades": int(len(ev)),
                            "line_scenes": int((~fwd).sum()), "line_trades": int(len(ps)), "line_set": n_set}
    return {"pred": pred, "past": past, "post_lam": post_lam, "post_wide": post_wide, "fit": fit}


# --------------------------------------------------------------------------- 売る線と規則

def peak_of(score: np.ndarray, scene: np.ndarray) -> np.ndarray:
    """取引ごとの、場面の中でいちばん高い点（場面の無い取引は −inf）。場面に点の無いもの（NaN）があれば止める。"""
    score, scene = np.asarray(score, dtype=float), np.asarray(scene, dtype=bool)
    if np.isnan(score[scene]).any():
        raise ValueError("場面に、点の無いものがある")
    if not len(scene):
        return np.zeros(0)
    return np.where(scene, score, -np.inf).max(axis=1)


def line_at(peak: np.ndarray, n_all: int, share: float, min_set: int = MIN_LINE_SET) -> float:
    """
    売る線。peak = 取引ごとのいちばん高い点（場面の無い取引は −inf か、入れない）、n_all = 過去の同じ対象の取引の数（場面の無い
    取引も数える）。線 = peak の大きいほうから ⌈share × n_all⌉ 番目の値（「点が線以上の場面があれば売る」としたとき、過去の取引の
    share の割合が売るになる）。場面のある取引がそれより少なければ −inf（場面があれば必ず売る）。n_all が min_set に満たなければ
    +inf（線を決めない = 売らない）。
    """
    peak = np.asarray(peak, dtype=float)
    peak = peak[peak > -np.inf]
    k = int(np.ceil(share * n_all - 1e-9))
    if n_all < min_set or k < 1:
        return float("inf")
    if k > len(peak):
        return float("-inf")
    return float(np.sort(peak)[len(peak) - k])


def lines_for(T: E8.Trades, plan: List[Dict], scene: np.ndarray, past: Dict[str, Dict], shares: Sequence[float] = SHARES,
              min_set: int = MIN_LINE_SET) -> Dict[str, Dict]:
    """
    期間ごとの売る線。past = run_models の past（期間ごとの、過去の同じ対象の取引の予測）。点は 型の下落期待値（model）・
    更新なしの型の下落期待値（noup）・終値の含み益（gain）。返すのは 期間 → {"n": 過去の同じ対象の取引の数, "with_scene":
    場面のある取引の数, "lines": {点:高さ → 線}, "sold": {点:高さ → 過去の取引で「売る」になる取引の数}}。
    """
    scene = np.asarray(scene, dtype=bool)
    out: Dict[str, Dict] = {}
    for sp in plan:
        pa = past[sp["period"]]
        rows = pa["rows"]
        sc, g = scene[rows], T.gain[rows]
        score = {"gain": g}
        for kind, arm in (("model", MAIN), ("noup", NOUP)):
            if E8.arm_key(arm) in pa:
                score[kind] = g - pa[E8.arm_key(arm)]
        entry: Dict = {"n": int(pa["n"]), "with_scene": int(len(rows)), "lines": {}, "sold": {}}
        for kind, s in score.items():
            peak = peak_of(s, sc)
            for share in shares:
                th = line_at(peak, pa["n"], share, min_set)
                entry["lines"][line_key(kind, share)] = th
                entry["sold"][line_key(kind, share)] = int((peak >= th).sum())
            if kind == "model":
                entry["sold"]["zero"] = int((peak > 0).sum())
        out[sp["period"]] = entry
    return out


def rule_tables(T: E8.Trades, plan: List[Dict], scene: np.ndarray, rows: np.ndarray, pred: Dict[str, Dict[str, np.ndarray]],
                lines: Dict[str, Dict], rules: Sequence[Rule] = RULES) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    規則ごとの「売る」の表（(行, HOLD − 1) の真偽）と、点の表。どの規則も、rows の取引のうち前向きの期間（plan の eval）に
    入っている取引の、場面でだけ売る。点が線以上の場面が「売る」（zero は点が正、all は場面の全部）。点の無い場面（NaN）は
    売らない。線は、取引の期間の線（lines）。
    """
    in_plan = np.zeros(len(T), dtype=bool)
    for sp in plan:
        in_plan[sp["eval"]] = True
    base = np.asarray(scene, dtype=bool) & (np.asarray(rows, dtype=bool) & in_plan)[:, None]
    score = {"gain": T.gain}
    for kind, arm in (("model", MAIN), ("noup", NOUP)):
        if E8.arm_key(arm) in pred:
            score[kind] = T.gain - pred[E8.arm_key(arm)]["e"]
    out: Dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore"):
        for r in rules:
            if r.kind == "all":
                out[r.key] = base.copy()
            elif r.kind == "zero":
                out[r.key] = base & (score["model"] > 0)
            else:
                line = np.full(len(T), np.inf)
                for sp in plan:
                    line[sp["eval"]] = lines[sp["period"]]["lines"][line_key(r.kind, r.share)]
                out[r.key] = base & (score[r.kind] >= line[:, None])
    return out, score


def rule_shape(T: E8.Trades, rows: np.ndarray, scene: np.ndarray, sell: np.ndarray, down: Optional[np.ndarray] = None) -> Dict:
    """
    規則の姿（成績は使わない）。rows の取引のうち売る取引の数・割合、「売る」の場面の数、売る日・売る場面の含み益の平均、
    売る場面の含み益の帯・日の帯の内訳、期間ごとの数。down（型の下落期待値の表）を渡せば、pred = 売る場面（取引ごとに、
    最初に「売る」になった場面）の下落期待値の平均 = 型が見込む「売った損益 − 待った損益」。
    """
    idx = np.flatnonzero(np.asarray(rows, dtype=bool))
    sc = np.asarray(scene, dtype=bool)[idx]
    fl = np.asarray(sell, dtype=bool)[idx] & sc
    ks = E8.first_day(fl)
    sold = ks > 0
    g = T.gain[idx][np.flatnonzero(sold), ks[sold] - 1]
    period = T.period[idx]
    nan = float("nan")
    some = bool(sold.any())
    pred = nan
    if down is not None and some:
        dv = np.asarray(down, dtype=float)[idx][np.flatnonzero(sold), ks[sold] - 1]
        pred = float(np.nanmean(dv)) if np.isfinite(dv).any() else nan
    return {"rows": int(len(idx)), "with_scene": int(sc.any(axis=1).sum()), "scenes": int(sc.sum()), "flagged": int(fl.sum()),
            "sold": int(sold.sum()), "share": float(sold.mean() * 100.0) if len(idx) else nan,
            "day": float(ks[sold].mean()) if some else nan, "gain": float(g.mean()) if some else nan, "pred": pred,
            "bands": np.bincount(gain_band(g), minlength=len(GAIN_BANDS)).tolist() if some else [0] * len(GAIN_BANDS),
            "days": np.bincount(E8.band_of(ks[sold]), minlength=len(DAY_BANDS)).tolist() if some else [0] * len(DAY_BANDS),
            "periods": {p: {"rows": int((period == p).sum()), "sold": int(sold[period == p].sum())} for p in sorted(set(period))}}


def rule_use(T: E8.Trades, rows: np.ndarray, scene: np.ndarray, sell: np.ndarray, n_perm: int = N_PERM, seed: int = 0) -> Dict:
    """
    1つの規則の、1取引あたりの数。実験138 の判定3（judge_use）に、次を足す:
      by_band      売った場面の含み益の帯ごとの「売った損益 − 待った損益」（件数・平均・月でまとめた SE・待てば指値に届いた割合）
      sell_mean・wait_mean・hit  売った取引の、売った損益の平均・待った損益の平均・待てば指値に届いた割合
      overnight    売った取引の、翌朝の寄りで売った損益 − 売ると決めた日の終値の含み益
      row_mean・row_se  対象の取引の全部（場面の無い取引・売らない取引は 0）でならした「規則の損益 − 今の売り方の損益」
    """
    rows = np.asarray(rows, dtype=bool)
    scene = np.asarray(scene, dtype=bool)
    u = E8.judge_use(T, rows, scene, sell, n_perm, seed)
    idx = np.flatnonzero(rows)
    fl = np.asarray(sell, dtype=bool)[idx] & scene[idx]
    ks = E8.first_day(fl)
    sold = ks > 0
    new, wait, month = T.R[idx, ks], T.R[idx, 0], T.month[idx]
    d = new - wait
    reach = T.hit_day[idx] <= HOLD
    g = T.gain[idx][np.arange(len(idx)), np.maximum(ks - 1, 0)]
    gb = np.where(sold, gain_band(g), -1)
    nan = float("nan")
    cells = []
    for bi in range(len(GAIN_BANDS)):
        m = gb == bi
        mean, se = E135.mean_clustered(d[m], month[m])
        cells.append({"band": band_name(bi), "n": int(m.sum()), "mean": mean, "se": se,
                      "sell": float(new[m].mean()) if m.any() else nan, "wait": float(wait[m].mean()) if m.any() else nan,
                      "hit": float(reach[m].mean() * 100.0) if m.any() else nan})
    u["by_band"] = cells
    some = bool(sold.any())
    u["sell_mean"] = float(new[sold].mean()) if some else nan
    u["wait_mean"] = float(wait[sold].mean()) if some else nan
    u["hit"] = float(reach[sold].mean() * 100.0) if some else nan
    u["overnight"] = float((new[sold] - g[sold]).mean()) if some else nan
    u["gain"] = float(g[sold].mean()) if some else nan
    u["rows"] = int(len(idx))
    u["share_rows"] = float(sold.mean() * 100.0) if len(idx) else nan
    u["row_mean"], u["row_se"] = E135.mean_clustered(d, month)
    u["row_cur"] = float(wait.mean()) if len(idx) else nan
    u["row_new"] = float(new.mean()) if len(idx) else nan
    return u


def rule_gap(T: E8.Trades, rows: np.ndarray, scene: np.ndarray, sell_a: np.ndarray, sell_b: np.ndarray) -> Dict:
    """
    2つの規則の差（上乗せの読み）。場面のある取引の全部で、規則 a の損益 − 規則 b の損益 の平均（月でまとめた SE）。
    differ = 売る日が違う取引の数（片方だけが売る取引を含む）。
    """
    scene = np.asarray(scene, dtype=bool)
    idx = np.flatnonzero(np.asarray(rows, dtype=bool) & scene.any(axis=1))
    ka = E8.first_day(np.asarray(sell_a, dtype=bool)[idx] & scene[idx])
    kb = E8.first_day(np.asarray(sell_b, dtype=bool)[idx] & scene[idx])
    d = T.R[idx, ka] - T.R[idx, kb]
    mean, se = E135.mean_clustered(d, T.month[idx])
    return {"trades": int(len(idx)), "sold_a": int((ka > 0).sum()), "sold_b": int((kb > 0).sum()),
            "both": int(((ka > 0) & (kb > 0)).sum()), "differ": int((ka != kb).sum()), "mean": mean, "se": se,
            "z": mean / se if np.isfinite(se) and se > 0 else float("nan")}


# --------------------------------------------------------------------------- 型を使わない数・型の予測と実際（参考）

def scene_map(T: E8.Trades, rows: np.ndarray, scene: np.ndarray, down: Optional[np.ndarray] = None) -> Dict:
    """
    型を使わない地図（参考）。rows の取引の場面を「含み益の帯 × 日の帯」に分け、マスごとに
      n = 場面の数、trades = 取引の数、gain = 終値の含み益、sell = 翌朝の寄りで売った損益、wait = 待った損益（今の売り方）、
      d = 翌朝売る − 待つ（se = 月でまとめた標準誤差）、drop = 終値の含み益 − 待った損益（実際の下落）、
      hit = 待てば指値に届いた割合、lose = 待って損で終わった割合、pred = 型の下落期待値の平均（down を渡したとき）
    を出す。1つの取引は、場面の数だけ数えられる。
    """
    i, j = np.nonzero(np.asarray(scene, dtype=bool) & np.asarray(rows, dtype=bool)[:, None])
    k = j + 1
    sell, wait, g = T.R[i, k], T.R[i, 0], T.gain[i, j]
    reach, month = T.hit_day[i] <= HOLD, T.month[i]
    gb, db = gain_band(g), E8.band_of(k)
    pd_ = None if down is None else np.asarray(down, dtype=float)[i, j]
    nan = float("nan")

    def cell(m: np.ndarray) -> Dict:
        n = int(m.sum())
        d, se = E135.mean_clustered((sell - wait)[m], month[m])
        drop, drop_se = E135.mean_clustered((g - wait)[m], month[m])
        out = {"n": n, "trades": int(len(np.unique(i[m]))), "gain": float(g[m].mean()) if n else nan,
               "sell": float(sell[m].mean()) if n else nan, "wait": float(wait[m].mean()) if n else nan, "d": d, "se": se,
               "drop": drop, "drop_se": drop_se, "hit": float(reach[m].mean() * 100.0) if n else nan,
               "lose": float((wait[m] < 0).mean() * 100.0) if n else nan}
        if pd_ is not None:
            out["pred"] = float(pd_[m].mean()) if n else nan
        return out

    every = np.ones(len(i), dtype=bool)
    return {"all": cell(every),
            "gain": [{"band": band_name(a), **cell(gb == a)} for a in range(len(GAIN_BANDS))],
            "day": [{"band": day_name(b), **cell(db == b)} for b in range(len(DAY_BANDS))],
            "grid": [[cell((gb == a) & (db == b)) for b in range(len(DAY_BANDS))] for a in range(len(GAIN_BANDS))]}


def base_table(T: E8.Trades, plan: List[Dict], scene: np.ndarray, min_n: int = CELL_MIN_N) -> np.ndarray:
    """
    基準の確率（場面ごと。(行, HOLD − 1)）: その期間の過去の同じ対象の取引（plan の past_set。無ければ past）の、同じマス
    （含み益の帯 × 日の帯）の場面で、指値に届いた割合。マスの場面が min_n に満たなければ同じ含み益の帯の割合、それも満たなければ
    過去の同じ対象の取引の場面の全部の割合。過去に場面が無い期間は NaN。型を使わない「頻度の表」。
    """
    scene = np.asarray(scene, dtype=bool)
    out = np.full(scene.shape, np.nan)
    reach = T.hit_day <= HOLD
    gb_all = gain_band(T.gain)
    db_cols = E8.band_of(np.arange(1, HOLD))
    for sp in plan:
        ps = np.asarray(sp.get("past_set", sp["past"]))
        i, j = np.nonzero(scene[ps])
        if not len(i):
            continue
        y, gb, db = reach[ps][i].astype(float), gb_all[ps][i, j], db_cols[j]
        tbl = np.full((len(GAIN_BANDS), len(DAY_BANDS)), float(y.mean()))
        for a in range(len(GAIN_BANDS)):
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


def within_reading(real: np.ndarray, score: np.ndarray, band: np.ndarray, month: np.ndarray) -> Dict:
    """
    含み益の帯をそろえた見分けの読み（参考）。帯ごとに、score（型の予測）が帯の中央値より高い場面と、そうでない場面に分け、
    real（実際の値。帯ごとの平均を引いておく）の平均の差（高い − 低い）を、全部の帯をまとめて出す（月でまとめた SE）。
    含み益の大きさだけでは分からないことを型が見分けていれば、diff は正になる。
    """
    real, score, band, month = (np.asarray(v) for v in (real, score, band, month))
    nan = float("nan")
    top = np.zeros(len(real), dtype=bool)
    centred = np.asarray(real, dtype=float).copy()
    for b in np.unique(band):
        m = band == b
        top[m] = score[m] > np.median(score[m])
        centred[m] -= centred[m].mean()
    if not top.any() or top.all():
        return {"diff": nan, "se": nan, "z": nan, "high": int(top.sum()), "low": int((~top).sum())}
    dc = E134.diff_clustered(centred, top, month)
    return {"diff": dc["diff"], "se": dc["se"], "z": dc["diff"] / dc["se"] if np.isfinite(dc["se"]) and dc["se"] > 0 else nan,
            "high": int(top.sum()), "low": int((~top).sum())}


def fit_tables(T: E8.Trades, rows: np.ndarray, scene: np.ndarray, pred: Dict[str, np.ndarray],
               noup: Optional[Dict[str, np.ndarray]], base: np.ndarray) -> Dict:
    """
    型の予測と実際（参考）。rows の取引の場面で、
      fit     実験138 の判定1 と同じ作りのマス（全体と3等分の組 × 届く確率・待つ損益・下がる分、Brier と基準の差）
      gain・day  含み益の帯ごと・日の帯ごとの、届く確率・待つ損益・下がる分・上がる分の「予測 → 実際」と、下落期待値
                （差し引き）・損で終わる確率の予測と実際
      update  届く確率の Brier の差（更新あり − 更新なし）、update_value = 待つ損益の2乗の誤差の差
      spread  見分けの読み（予測で3等分した 高い組 − 低い組）、within = 含み益の帯をそろえた見分けの読み
    """
    i, j = np.nonzero(np.asarray(scene, dtype=bool) & np.asarray(rows, dtype=bool)[:, None])
    y = (T.hit_day[i] <= HOLD).astype(float)
    wait, gain, month = T.R[i, 0], T.gain[i, j], T.month[i]
    p, e, dn, ls = pred["p"][i, j], pred["e"][i, j], pred["dn"][i, j], pred["loss"][i, j]
    net = gain - e
    real_dn, real_up, real_net = np.maximum(gain - wait, 0.0), np.maximum(wait - gain, 0.0), gain - wait
    gb, db = gain_band(gain), E8.band_of(j + 1)
    nan = float("nan")
    some = len(i) > 0

    def cells(m: np.ndarray, name: str) -> Dict:
        n = int(m.sum())
        return {"name": name, "n": n, "trades": int(len(np.unique(i[m]))),
                "prob": E8.gap_cell(name, p[m], y[m], month[m], Z_CELL, E8.TOL),
                "value": E8.gap_cell(name, e[m], wait[m], month[m], Z_CELL),
                "down": E8.gap_cell(name, dn[m], real_dn[m], month[m], Z_CELL),
                "up": E8.gap_cell(name, (dn - net)[m], real_up[m], month[m], Z_CELL),
                "net_pred": float(net[m].mean()) if n else nan, "net_real": float(real_net[m].mean()) if n else nan,
                "net_sd": float(net[m].std()) if n else nan,
                "loss_pred": float(ls[m].mean() * 100.0) if n else nan, "loss_real": float((wait[m] < 0).mean() * 100.0) if n else nan}

    out: Dict = {"scenes": int(len(i)), "trades": int(len(np.unique(i))),
                 "fit": E8.judge_fit(p, y, e, wait, gain, base[i, j], month, dn),
                 "all": cells(np.ones(len(i), dtype=bool), "全体"),
                 "gain": [cells(gb == a, band_name(a)) for a in range(len(GAIN_BANDS))],
                 "day": [cells(db == b, day_name(b)) for b in range(len(DAY_BANDS))],
                 "spread": {"prob": E8.spread_reading(y, p, month), "down": E8.spread_reading(real_dn, dn, month),
                            "net": E8.spread_reading(real_net, net, month)},
                 "within": {"net": within_reading(real_net, net, gb, month), "prob": within_reading(y, p, gb, month),
                            "down": within_reading(real_dn, dn, gb, month)},
                 "sell_share": float((net > 0).mean() * 100.0) if some else nan,
                 "mc_se": float(np.nanmean(pred["se"][i, j])) if some else nan}
    if noup is not None:
        out["update"] = E8.judge_update(p, noup["p"][i, j], y, month)
        v, v_se = E135.mean_clustered((e - wait) ** 2 - (noup["e"][i, j] - wait) ** 2, month)
        out["update_value"] = {"diff": v, "se": v_se}
        out["noup"] = {"prob": E8.gap_cell("全体", noup["p"][i, j], y, month, Z_CELL, E8.TOL),
                       "value": E8.gap_cell("全体", noup["e"][i, j], wait, month, Z_CELL),
                       "net_pred": float((gain - noup["e"][i, j]).mean()) if some else nan,
                       "brier": float(((noup["p"][i, j] - y) ** 2).mean()) if some else nan}
    return out


# --------------------------------------------------------------------------- 枠の模擬（実験139 の部品で回す）

def plan_from_sell(B: E9.Book, sell: np.ndarray) -> E9.Plan:
    """
    「売る」の表から売り方を作る。最初に「売る」になった日 k の翌朝（k+1 日目の寄り）に売り、枠は k+2 日目から空く。
    「売る」の無い取引は今の売り方のまま（実験139 の plan_exit と同じ約束）。
    """
    base = E9.plan_base(B)
    ks = E8.first_day(sell)
    early = ks >= 1
    return E9.Plan(B.R[np.arange(len(B)), ks], np.where(early, ks + 1, base.cycle).astype(np.int64), early)


def run_form_plans(B: E9.Book, form: E9.Form, plans: Sequence[Tuple[str, str, E9.Plan]], reps: int = N_BOOT,
                   seed: int = BOOT_SEED) -> Dict:
    """
    1つの買い方の形で、今の売り方と、渡した売り方（鍵, 名前, 売り方）のそれぞれを回して比べる。実験139 の run_form と同じ
    数え方（run_form は帯の売り方しか受けないので、売り方をじかに受ける形に書き直した。帯の売り方を渡せば run_form と同じ数）。
    """
    o = E9.pick_order(B, form)
    month = B.month[o]
    day = B.day[o]
    base = E9.plan_base(B)
    sa = E9.slot_run(day, base.cycle[o], form.slots, month, form.cap)
    side_a = E9.side_stats(base, o, sa, B, form)
    out: Dict = {"form": form.key, "ja": form.ja, "picks": int(len(o)), "pick_days": int(len(np.unique(day))),
                 "rows": int((B.live & (B.pmin >= form.line)).sum()), "base": side_a, "exits": {}}
    ps = [p for _, _, p in plans]
    boot = E9.boot_months(day, month, base, ps, o, form.slots, form.cap, B.month_len, reps, seed) if reps else None
    nan = float("nan")
    for j, (key, ja, p) in enumerate(plans):
        sb = E9.slot_run(day, p.cycle[o], form.slots, month, form.cap)
        side_b = E9.side_stats(p, o, sb, B, form)
        d = E9.split_diff(base, p, o, sa, sb, month, form.slots, B.n_months)
        ta, tb = sa == E9.TAKEN, sb == E9.TAKEN
        both, ob, oa = ta & tb, tb & ~ta, ta & ~tb
        changed = both & p.early[o]
        dd = (p.ret - base.ret)[o]
        parts = {k: E9.part_stats(d[k], boot[:, j, i] if boot is not None else None, B.period_of_month)
                 for i, k in enumerate(("total", "trade", "turn"))}
        est = E9.split_sums(base.ret[o], p.ret[o], ta, tb)[2] / form.slots / B.n_months
        est_se = float(boot[:, j, 3].std(ddof=1)) if boot is not None and len(boot) > 1 else nan
        extra = side_b["n"] - side_a["n"]
        out["exits"][key] = {
            "ja": ja, "alt": side_b, "parts": parts,
            "est_turn": {"mean": est, "se": est_se, "pick_mean_base": float(base.ret[o].mean()) if len(o) else nan,
                         "pick_mean_alt": float(p.ret[o].mean()) if len(o) else nan,
                         "skip_n": int((~ta).sum()), "skip_mean_base": float(base.ret[o][~ta].mean()) if (~ta).any() else nan,
                         "skip_mean_alt": float(p.ret[o][~ta].mean()) if (~ta).any() else nan},
            "both": int(both.sum()), "only_alt": int(ob.sum()), "only_base": int(oa.sum()), "changed": int(changed.sum()),
            "changed_mean": float(dd[changed].mean()) if changed.any() else nan,
            "changed_hit": float((B.hit_day[o][changed] <= HOLD).mean() * 100) if changed.any() else nan,
            "changed_base_mean": float(base.ret[o][changed].mean()) if changed.any() else nan,
            "changed_alt_mean": float(p.ret[o][changed].mean()) if changed.any() else nan,
            "changed_days": float((base.cycle - p.cycle)[o][changed].mean()) if changed.any() else nan,
            "only_alt_mean": float(p.ret[o][ob].mean()) if ob.any() else nan,
            "only_base_mean": float(base.ret[o][oa].mean()) if oa.any() else nan,
            "pick_early": int(p.early[o].sum()),
            "costs": {f"{c:g}": parts["total"]["mean"] - c * extra / form.slots / B.n_months for c in E9.COSTS},
        }
    return out


def _form_one(job) -> Dict:
    B, form, plans, reps, seed = job
    return run_form_plans(B, form, plans, reps, seed)


def run_slots(B: E9.Book, plans: Sequence[Tuple[str, str, E9.Plan]], forms: Sequence[E9.Form] = FORMS, reps: int = N_BOOT,
              seed: int = BOOT_SEED, workers: int = 1) -> Dict[str, Dict]:
    """全部の買い方の形で、渡した売り方を回す。"""
    jobs = [(B, f, list(plans), reps, seed) for f in forms]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            done = list(ex.map(_form_one, jobs))
    else:
        done = [_form_one(j) for j in jobs]
    return {f.key: r for f, r in zip(forms, done)}


# --------------------------------------------------------------------------- 一通り

def check_pair(T: E8.Trades, B: E9.Book) -> None:
    """取引の表と候補の表が、同じ行の並び・同じ損益の表を持つこと（そろわなければ止める）。"""
    if len(T) != len(B):
        raise ValueError("取引の表と候補の表の行の数が違う")
    if not (np.array_equal(T.R, B.R, equal_nan=True) and np.array_equal(T.hit_day, B.hit_day)
            and np.allclose(T.gain, B.gain, rtol=0, atol=1e-9, equal_nan=True)):
        raise ValueError("取引の表と候補の表の、損益の表・指値に届いた日・含み益がそろわない")
    if not np.array_equal(np.asarray(T.period != "", dtype=bool), np.asarray(B.live, dtype=bool)):
        raise ValueError("取引の表の前向きの期間の行と、候補の表の模擬に入れる行がそろわない")


def run(T: E8.Trades, plan: List[Dict], sets: Dict[str, np.ndarray], B: E9.Book, judged: str = JUDGED,
        nus: Sequence[float] = E8.NUS, lam: np.ndarray = E8.LAM, eta: np.ndarray = E8.ETA, workers: int = 1,
        pairs: int = N_PAIRS, seed: int = SIM_SEED, n_perm: int = N_PERM, n_perm_ref: int = N_PERM_REF, reps: int = N_BOOT,
        boot_seed: int = BOOT_SEED, forms: Sequence[E9.Form] = FORMS, min_set: int = E8.MIN_PAST_SET,
        min_line_set: int = MIN_LINE_SET, lines_only: bool = False, note: Callable[[str], None] = E._quiet) -> Dict:
    """
    一通り。sets = 対象の名前 → 取引の真偽（前向きの期間の中）、B = 同じ行の並びの候補の表（枠の模擬に使う）。
    型の予測は judged の取引の場面（と、線を決める過去の同じ対象の取引の場面）にだけ出す。judged の一部になっている対象
    （通った行）は同じ予測で読む。lines_only なら、売る線と規則の姿（成績を使わない数）まで。
    """
    check_pair(T, B)
    ok = np.isfinite(T.s)
    in_plan = np.zeros(len(T), dtype=bool)
    for sp in plan:
        in_plan[sp["eval"]] = True
    sets = {name: np.asarray(m, dtype=bool) & in_plan & ok for name, m in sets.items()}
    J = sets[judged]
    scene = plus_table(T)
    models = run_models(T, plan, scene, J, (MAIN, NOUP), nus, lam, eta, workers, pairs, seed, min_set, note)
    note("型の予測を出した")
    pred, noup = models["pred"][E8.arm_key(MAIN)], models["pred"][E8.arm_key(NOUP)]
    lines = lines_for(T, plan, scene, models["past"], SHARES, min_line_set)
    tables, score = rule_tables(T, plan, scene, J, models["pred"], lines)
    inside = {name: m for name, m in sets.items() if not (m & ~J).any()}       # judged の一部（同じ予測で読める対象）
    o_live = E9.pick_order(B, next(f for f in forms if f.key == JUDGED_FORM)) if any(f.key == JUDGED_FORM for f in forms) else None
    res: Dict = {
        "decided": {"judged": judged, "judged_form": JUDGED_FORM, "main_rule": MAIN_RULE, "share": SHARE, "shares": list(SHARES),
                    "gain_bands": [list(b) for b in GAIN_BANDS], "day_bands": [list(b) for b in DAY_BANDS], "z": Z,
                    "z_cell": Z_CELL, "min_sold": MIN_SOLD, "n_perm": n_perm, "n_perm_ref": n_perm_ref, "perm_p": PERM_P,
                    "pairs": pairs, "seed": seed, "boot": reps, "boot_seed": boot_seed, "min_line_set": min_line_set,
                    "share_tol": SHARE_TOL, "limit": LIMIT, "hold": HOLD, "loss": LOSS, "main": E8.arm_key(MAIN),
                    "nus": [E.nu_name(v) for v in nus], "rules": {r.key: r.ja for r in RULES},
                    "slot_rules": list(SLOT_RULES), "forms": [f.key for f in forms]},
        "periods": [sp["period"] for sp in plan], "fit": models["fit"],
        "counts": {"trades": int(len(T)), "no_scale": int((~ok).sum()),
                   "sets": {name: {"rows": int(m.sum()), "with_scene": int((m & scene.any(axis=1)).sum()),
                                   "scenes": int(scene[m].sum())} for name, m in sets.items()},
                   "judged_no_scale": int((np.asarray(B.live) & (B.pmin >= NEAR) & ~ok).sum())},
        "lines": {p: {k: v for k, v in e.items()} for p, e in lines.items()},
        "shape": {name: {r.key: rule_shape(T, m, scene, tables[r.key], score["model"]) for r in RULES}
                  for name, m in inside.items()},
    }
    if o_live is not None:
        res["shape_picks"] = {r.key: {"picks": int(len(o_live)), "with_scene": int(scene[o_live].any(axis=1).sum()),
                                      "sold": int(tables[r.key][o_live].any(axis=1).sum())} for r in RULES}
    if lines_only:
        return res

    bands = gain_band(T.gain)
    res["base"] = {name: {"plus": E8.zone_table(T, m, scene),
                          **{band_name(a): E8.zone_table(T, m, scene & (bands == a)) for a in range(len(GAIN_BANDS))}}
                   for name, m in sets.items()}
    res["map"] = {name: scene_map(T, m, scene, score["model"] if name in inside else None) for name, m in sets.items()}
    base = base_table(T, plan, scene)
    res["model"] = {name: fit_tables(T, m, scene, pred, noup, base) for name, m in inside.items()}
    res["rank"] = E8.rank_reading(T, J, scene, score["model"])
    i, j = np.nonzero(scene & J[:, None])
    pl, pw = models["post_lam"][i, j], models["post_wide"][i, j]
    some = len(i) > 0
    nan = float("nan")
    res["posterior"] = {"lam_mean": float(np.nanmean(pl)) if some else nan, "lam_sd": float(np.nanstd(pl)) if some else nan,
                        "wide_mean": float(np.nanmean(pw)) if some else nan,
                        "drift_pct": float(np.nanmean(pl * T.s[i]) * 100.0) if some else nan}
    note("型を使わない数と、型の予測と実際を出した")
    res["rules"] = {name: {r.key: rule_use(T, m, scene, tables[r.key], n_perm if (r.key == MAIN_RULE and name == judged)
                                           else n_perm_ref, seed) for r in RULES} for name, m in inside.items()}
    res["gaps"] = {name: {f"{a}-{b}": rule_gap(T, m, scene, tables[a], tables[b]) for a, b in GAPS}
                   for name, m in inside.items()}
    note("規則ごとの 1取引あたりの数を出した")
    plans = [(k, RULE_BY_KEY[k].ja, plan_from_sell(B, tables[k])) for k in SLOT_RULES]
    res["slots"] = run_slots(B, plans, forms, reps, boot_seed, workers)
    base_plan = E9.plan_base(B)
    month = B.month
    res["full"] = {}
    for name, line in ((E135.SET_PASS, LINE), (E135.SET_NEAR, NEAR)):
        rows = np.flatnonzero(B.live & (B.pmin >= line))
        res["full"][name] = {k: E9.full_rate(rows, month, base_plan, p, B.n_months, reps, boot_seed) for k, _, p in plans}
    note("枠の模擬を回した")
    a = res["rules"][judged][MAIN_RULE]
    sh = res["shape"][judged][MAIN_RULE]["share"]
    v: Dict = {"A": a["text"], "A_ok": bool(a["ok"]),
               "share": sh, "share_ok": bool(np.isfinite(sh) and abs(sh - SHARE * 100.0) <= SHARE_TOL)}
    g = res["gaps"][judged]
    v["extra_gain"] = bool(np.isfinite(g[f"{MAIN_RULE}-g25"]["z"]) and g[f"{MAIN_RULE}-g25"]["z"] > Z)
    v["extra_update"] = bool(np.isfinite(g[f"{MAIN_RULE}-n25"]["z"]) and g[f"{MAIN_RULE}-n25"]["z"] > Z)
    if JUDGED_FORM in res["slots"]:
        d = res["slots"][JUDGED_FORM]["exits"][MAIN_RULE]["parts"]
        v.update({"B": E9.judge(d["total"]["mean"], d["total"]["se"]), "B_trade": E9.judge(d["trade"]["mean"], d["trade"]["se"]),
                  "B_turn": E9.judge(d["turn"]["mean"], d["turn"]["se"])})
    res["verdict"] = v
    return res


# --------------------------------------------------------------------------- 表示

def _pct(x: float, d: int = 1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{d}f}%"


def _line(x: float, unit: str = "pt") -> str:
    if x is None or np.isnan(x):
        return "—"
    if np.isposinf(x):
        return "線なし（売らない）"
    if np.isneginf(x):
        return "場面があれば売る"
    return f"{x:+.2f}{unit}"


def report_lines(res: Dict) -> None:
    """売る線と、規則の姿（成績は出さない）。"""
    d = res["decided"]
    c = res["counts"]
    log("\n■ 1. 場面と売る線（成績は出さない）")
    log(f"  取引 {c['trades']:,}件・ŝ が測れない取引 {c['no_scale']:,}件（型に入れない。うち惜しい帯以上の行 {c['judged_no_scale']:,}件は、"
        f"どの規則でも早く売らない）")
    for name, s in c["sets"].items():
        log(f"  {name}: {s['rows']:,}件のうち、プラスの場面のある取引 {s['with_scene']:,}件（場面 {s['scenes']:,}個）")
    log("  期間ごとの売る線（過去の同じ対象の取引で決めた高さ。型 = 下落期待値の pt、含み益だけ = 終値の含み益の %）:")
    for p in res["periods"]:
        e, f = res["lines"][p], res["fit"][p]
        L, S = e["lines"], e["sold"]
        log(f"    {p}: 過去の同じ対象 {e['n']:,}件（場面のある取引 {e['with_scene']:,}件・場面 {f['line_scenes']:,}個）・自由度 "
            f"{E.nu_name(f['nu'])}・κ {f['kappa']:.3f}")
        for kind, ja, unit in (("model", "型の線", "pt"), ("gain", "含み益だけの線", "%"), ("noup", "更新なしの型の線", "pt")):
            if line_key(kind, SHARE) not in L:
                continue
            log(f"      {ja}: " + " / ".join(
                f"{_share_ja(s)} {_line(L[line_key(kind, s)], unit)}（過去の取引で売る {S[line_key(kind, s)]:,}件 = "
                f"{S[line_key(kind, s)] / max(e['n'], 1) * 100:.1f}%）" for s in d["shares"]))
        if "zero" in S:
            log(f"      参考: 型で正なら売る → 過去の取引で売る {S['zero']:,}件 = {S['zero'] / max(e['n'], 1) * 100:.1f}%")
    for name, by_rule in res["shape"].items():
        log(f"\n  前向きの期間の {name}（" + ("判定の対象" if name == d["judged"] else "参考") + "）で、規則が売る取引（成績は出さない）:")
        for key, s in by_rule.items():
            mark = "【主】" if key == d["main_rule"] else ""
            log(f"    {d['rules'][key]}{mark}: {s['rows']:,}件のうち売る {s['sold']:,}件（{_pct(s['share'])}）・「売る」の場面 "
                f"{s['flagged']:,}個（場面 {s['scenes']:,}個のうち）・売る日の平均 {_num(s['day'], 1, False)}日目・売る場面の含み益の平均 "
                f"{_num(s['gain'])}%・売る場面の型の下落期待値の平均 {_num(s['pred'])}pt")
            log("        売る場面の含み益の帯: " + " / ".join(f"{band_name(a)} {n:,}件" for a, n in enumerate(s["bands"]))
                + "・日の帯: " + " / ".join(f"{day_name(b)} {n:,}件" for b, n in enumerate(s["days"])))
            log("        期間ごとの売る割合: " + " / ".join(
                f"{p} {v['sold']:,}/{v['rows']:,}（{v['sold'] / max(v['rows'], 1) * 100:.0f}%）" for p, v in s["periods"].items()))
    if "shape_picks" in res:
        s = res["shape_picks"][d["main_rule"]]
        log(f"\n  本番の買い方の「その日の上位の候補」{s['picks']:,}件のうち、プラスの場面のある候補 {s['with_scene']:,}件・主の規則が売る候補 "
            f"{s['sold']:,}件（枠に入って買えたかどうかは見ていない）")
    sh = res["shape"][d["judged"]][d["main_rule"]]["share"]
    ok = np.isfinite(sh) and abs(sh - d["share"] * 100.0) <= d["share_tol"]
    log(f"\n  主の規則が前向きの期間で売る割合 {_pct(sh)}（決めた高さ {d['share'] * 100:g}%。ずれが {d['share_tol']:g}ポイント以内 → "
        f"{'○' if ok else '× 線は、運用者の選んだ高さになっていない'}）")


def _cell_text(c: Dict, scale: float = 1.0, unit: str = "pt") -> str:
    if not c["n"]:
        return "—"
    mark = "○" if c["ok"] else "×"
    ratio = c["gap"] / c["se"] if np.isfinite(c["se"]) and c["se"] > 0 else float("nan")
    u = "%" if unit == "%" else unit
    return (f"{c['pred'] * scale:.2f}{u} → {c['real'] * scale:.2f}{u}・差 {_num(c['gap'] * scale)}pt（線 ±"
            f"{_num(c['line'] * scale, 2, False)}pt・{_num(ratio)}SE）{mark}")


def report_map(res: Dict) -> None:
    d = res["decided"]
    log("\n■ 2. 型を使わない数（参考）")
    log("  (a) 場面のある取引を「最初の場面の翌朝に一律に売る」と「待つ」で比べる（1取引 1回。帯ごとの表は、その帯の最初の場面）")
    for name, by in res["base"].items():
        for key, t in by.items():
            if not t["trades"]:
                continue
            title = "プラスの場面の全部" if key == "plus" else key
            log(f"    {name}・{title}: {t['trades']:,}件（場面 {t['scenes']:,}個）・最初の場面 {t['day']:.1f}日目・売る {_num(t['sell'])}%・"
                f"待つ {_num(t['wait'])}%・売る − 待つ {_num(t['d'])}pt（SE {_num(t['se'], 2, False)}・"
                f"{_num(t['d'] / t['se'] if t['se'] and np.isfinite(t['se']) and t['se'] > 0 else float('nan'))}SE）・待てば届いた "
                f"{_pct(t['hit'])}・届かなかった取引の平均 {_num(t['nohit'])}%・損で終わった {_pct(t['lose'])}・−10% 以下 {_pct(t['big'])}・"
                f"正の期間 {t['period_ups']}/{t['period_n']}")
    for name, m in res["map"].items():
        log(f"\n  (b) {name}の場面ごと（1つの取引は場面の数だけ数える）: 翌朝売る − 待つ の平均（SE は月でまとめた）")
        a = m["all"]
        log(f"    全体: 場面 {a['n']:,}個（取引 {a['trades']:,}件）・含み益 {_num(a['gain'])}%・翌朝売る {_num(a['sell'])}%・待つ "
            f"{_num(a['wait'])}%・差 {_num(a['d'])}pt（SE {_num(a['se'], 2, False)}）・待てば届いた {_pct(a['hit'])}・損で終わった {_pct(a['lose'])}"
            + (f"・型の下落期待値 {_num(a['pred'])}pt・実際の下落（含み益 − 待つ）{_num(a['drop'])}pt" if "pred" in a else ""))
        for c in m["gain"] + m["day"]:
            log(f"    {c['band']}: 場面 {c['n']:,}個（取引 {c['trades']:,}件）・含み益 {_num(c['gain'])}%・翌朝売る {_num(c['sell'])}%・待つ "
                f"{_num(c['wait'])}%・差 {_num(c['d'])}pt（SE {_num(c['se'], 2, False)}）・待てば届いた {_pct(c['hit'])}・損で終わった "
                f"{_pct(c['lose'])}" + (f"・型の下落期待値 {_num(c['pred'])}pt・実際の下落 {_num(c['drop'])}pt" if "pred" in c else ""))
        log("    含み益の帯 × 日の帯（場面の数・翌朝売る − 待つ・SE。場面が " + f"{CELL_MIN_N}個に満たないマスは数だけ）:")
        for ai, row in enumerate(m["grid"]):
            log(f"      {band_name(ai)}: " + " / ".join(
                f"{day_name(bi)} {c['n']:,}個" + (f" {_num(c['d'])}pt（{_num(c['se'], 2, False)}）" if c["n"] >= CELL_MIN_N else "")
                for bi, c in enumerate(row)))
    _ = d


def report_model(res: Dict) -> None:
    log("\n■ 3. 型の予測と実際（参考。差が 4SE を超えるマスに ×。線の確かめは、広げた場面では回していない）")
    for name, m in res["model"].items():
        f = m["fit"]
        log(f"\n  ● {name}（場面 {m['scenes']:,}個・取引 {m['trades']:,}件）")
        log(f"    実験138 の判定1 と同じ作りのマス: 外れ {f['bad']}個 / 13個")
        for kind, ja, scale, unit in (("prob", "届く確率", 100.0, "%"), ("value", "待つ損益", 1.0, "%"), ("down", "下がる分", 1.0, "pt")):
            log(f"      {ja}: " + " / ".join(f"{c['name']} {_cell_text(c, scale, unit)}" for c in f[kind]))
        log(f"      届く確率の Brier {f['brier']:.4f}（基準 = 過去の同じ対象の取引の、同じ「含み益の帯 × 日の帯」の頻度 {f['brier_base']:.4f}。"
            f"差 {_num(f['dbrier'], 4)}・SE {_num(f['dbrier_se'], 4, False)}）{'○' if f['ok_brier'] else '×'}")
        log("    含み益の帯ごと・日の帯ごと（予測 → 実際）:")
        for c in [m["all"]] + m["gain"] + m["day"]:
            if not c["n"]:
                continue
            log(f"      {c['name']}（場面 {c['n']:,}個・取引 {c['trades']:,}件）: 届く確率 {_cell_text(c['prob'], 100.0, '%')} / 待つ損益 "
                f"{_cell_text(c['value'], 1.0, '%')} / 下がる分 {_cell_text(c['down'])} / 上がる分 {_cell_text(c['up'])} / 下落期待値"
                f"（差し引き）予測 {_num(c['net_pred'])}pt（場面ごとの散らばり {_num(c['net_sd'], 2, False)}pt）→ 実際 {_num(c['net_real'])}pt / "
                f"損で終わる確率 {_pct(c['loss_pred'])} → {_pct(c['loss_real'])}")
        if "update" in m:
            u, v = m["update"], m["update_value"]
            log(f"    日足の更新の読み: 届く確率の Brier の差（更新あり − 更新なし）{_num(u['diff'], 4)}（SE {_num(u['se'], 4, False)}・"
                f"{_num(u['z'])}SE）→ 「{E8.update_text(u)}」・待つ損益の2乗の誤差の差 {_num(v['diff'], 3)}（SE {_num(v['se'], 3, False)}）")
        s, w = m["spread"], m["within"]
        log(f"    見分けの読み（予測で3等分した 高い組 − 低い組）: 届いた割合 {_num(s['prob']['diff'] * 100)}pt（{_num(s['prob']['z'])}SE）・"
            f"下がる分 {_num(s['down']['diff'])}pt（{_num(s['down']['z'])}SE）・実際の下落（下落期待値の予測で分ける）"
            f"{_num(s['net']['diff'])}pt（{_num(s['net']['z'])}SE）")
        log(f"    含み益の帯をそろえた見分けの読み（帯ごとに予測の高い半分 − 低い半分）: 実際の下落 {_num(w['net']['diff'])}pt"
            f"（{_num(w['net']['z'])}SE）・届いた割合 {_num(w['prob']['diff'] * 100)}pt（{_num(w['prob']['z'])}SE）・下がる分 "
            f"{_num(w['down']['diff'])}pt（{_num(w['down']['z'])}SE）")
        log(f"    型が「下落期待値は正」とした場面 {_pct(m['sell_share'])}・乱数の誤差（待つ損益の標準誤差の平均）{_num(m['mc_se'], 3, False)}pt")
    r = res["rank"]
    if r["cells"]:
        log("  順位の読み（最初の場面の下落期待値で取引を3等分した「最初の場面の翌朝に売る − 待つ」）: "
            + " / ".join(f"組{c['tier']} {c['n']:,}件 {_num(c['mean'])}pt" for c in r["cells"])
            + f"・高い組 − 低い組 {_num(r['diff'])}pt（{_num(r['z'])}SE）")
    p = res["posterior"]
    log(f"  事後分布（判定の対象の場面の平均）: 向き {_num(p['lam_mean'], 3)}（ŝ の単位・1日あたり。場面ごとの散らばり "
        f"{_num(p['lam_sd'], 3, False)}）= 1日あたり {_num(p['drift_pct'], 3)}%・幅 e^η {_num(p['wide_mean'], 2, False)}")


def use_line(u: Dict) -> str:
    return (f"売った取引 {u['sold']:,}件（対象 {u['rows']:,}件の {_pct(u['share_rows'])}・場面のある取引 {u['trades']:,}件の {_pct(u['share'])}）・"
            f"売った日の平均 {_num(u['day'], 1, False)}日目・売る場面の含み益 {_num(u['gain'])}%・売った損益 {_num(u['sell_mean'])}%・待った損益 "
            f"{_num(u['wait_mean'])}%・売った損益 − 待った損益 {_num(u['mean'])}pt（SE {_num(u['se'], 2, False)}・{_num(u['z'])}SE）・"
            f"でたらめとの比べ p {_num(u['p_scene'], 3, False)}（場面の単位。でたらめの平均 {_num(u['null_scene'])}pt）・"
            f"{_num(u['p_trade'], 3, False)}（取引の単位。{_num(u['null_trade'])}pt）・正の期間 {u['ups']}/{u['periods']}・待てば届いた "
            f"{_pct(u['hit'])}・翌朝の寄り − 終値 {_num(u['overnight'])}pt → 「{u['text']}」")


def report_rules(res: Dict) -> None:
    d = res["decided"]
    log("\n■ 4. 規則ごとの 1取引あたり（売った損益 − 待った損益。SE は選定日の月でまとめた）")
    for name, by_rule in res["rules"].items():
        log(f"\n  ● {name}" + ("【判定A の対象】" if name == d["judged"] else "（参考）"))
        for key, u in by_rule.items():
            mark = "【主】" if key == d["main_rule"] else "（参考）"
            log(f"    ○ {d['rules'][key]}{mark}")
            log("      " + use_line(u))
            log(f"        型が見込む「売った損益 − 待った損益」（売る場面の下落期待値の平均）{_num(res['shape'][name][key]['pred'])}pt → 実際 "
                f"{_num(u['mean'])}pt・この件数で {d['z']:g}SE になる大きさ {_num(d['z'] * u['se'], 2, False)}pt")
            log(f"        対象の取引の全部でならすと: 1取引の平均 {_num(u['row_cur'])}% → {_num(u['row_new'])}%（差 {_num(u['row_mean'])}pt・SE "
                f"{_num(u['row_se'], 2, False)}）・場面のある取引でならすと {_num(u['spread_mean'])}pt（SE {_num(u['spread_se'], 2, False)}）・"
                f"−10% 以下の割合（場面のある取引）{_pct(u['loss_cur'])} → {_pct(u['loss_new'])}")
            log("        売った場面の含み益の帯ごと: " + " / ".join(
                f"{c['band']} {c['n']:,}件" + (f" {_num(c['mean'])}pt（SE {_num(c['se'], 2, False)}・待てば届いた {_pct(c['hit'], 0)}）"
                                              if c["n"] else "") for c in u["by_band"]))
        log("    上乗せの読み（規則 a の損益 − 規則 b の損益。場面のある取引の全部でならす）:")
        for key, g in res["gaps"][name].items():
            a, b = key.split("-")
            log(f"      {d['rules'][a]} − {d['rules'][b]}: {_num(g['mean'])}pt（SE {_num(g['se'], 2, False)}・{_num(g['z'])}SE）・"
                f"売る取引 {g['sold_a']:,}件 と {g['sold_b']:,}件（両方が売る {g['both']:,}件・売る日が違う取引 {g['differ']:,}件）")


def report_slots(res: Dict) -> None:
    d = res["decided"]
    first = next(iter(res["slots"].values()))
    log(f"\n■ 5. 枠の模擬（{len(first['base']['months'])}か月。差は「規則 − 今の売り方」。月の損益は資金全体の %）")
    for fkey, r in res["slots"].items():
        log(f"\n  ● {r['ja']}" + ("【判定B】" if fkey == d["judged_form"] else "（参考）"))
        log(f"    規則を満たす行 {r['rows']:,}件（行のある日 {r['pick_days']:,}日）→ その日の上位だけ {r['picks']:,}件")
        log(E9.side_line("今の売り方", r["base"]))
        for key, e in r["exits"].items():
            log(f"    ○ {e['ja']}" + ("【主】" if key == d["main_rule"] else "（参考）"))
            log(E9.side_line("  規則", e["alt"]))
            p = e["parts"]
            log("      月の損益の差（規則 − 今の売り方）: " + E9.part_line("合計", p["total"]))
            log("        内訳: " + E9.part_line("取引ごとの分", p["trade"]))
            log("              " + E9.part_line("回転の分", p["turn"]))
            log(f"        両方で買えた {e['both']:,}件（うち早く売った {e['changed']:,}件・売った損益 {_num(e['changed_alt_mean'])}%・待った損益 "
                f"{_num(e['changed_base_mean'])}%・その「売る − 待つ」の平均 {_num(e['changed_mean'])}pt・待てば指値に届いた "
                f"{_num(e['changed_hit'], 0, False)}%・早く空いた日数の平均 {_num(e['changed_days'], 1, False)}日）・規則の側だけが買えた "
                f"{e['only_alt']:,}件（平均 {_num(e['only_alt_mean'])}%）・今の売り方の側だけが買えた {e['only_base']:,}件（平均 "
                f"{_num(e['only_base_mean'])}%）・その日の上位の候補のうち規則が売る {e['pick_early']:,}件")
            t = e["est_turn"]
            log(f"        参考（回転の分の見積もり）: {_num(t['mean'])}pt（標準誤差 {_num(t['se'], 2, False)}）・今の売り方では買えなかった候補 "
                f"{t['skip_n']:,}件の平均: 今の売り方 {_num(t['skip_mean_base'])}%・規則 {_num(t['skip_mean_alt'])}%")
            log("        半年ごとの合計の差: " + " / ".join(f"{k} {_num(v)}" for k, v in p["total"]["periods"].items()))
    log("\n  目安: 枠がいつも埋まるとしたときの月の損益（1枠・1日あたりの損益 × 21。対象の全部の取引で）")
    for name, by in res["full"].items():
        for key, f in by.items():
            if not f["n"]:
                continue
            log(f"    {name}（{f['n']:,}件）・{d['rules'][key]}: 今の売り方 {_num(f['base'])}%（1取引 {_num(f['mean_base'])}%・"
                f"{f['cycle_base']:.1f}日）→ 規則 {_num(f['alt'])}%（1取引 {_num(f['mean_alt'])}%・{f['cycle_alt']:.1f}日・早く売った "
                f"{f['early']:,}件）・差 {_num(f['diff'])}pt（標準誤差 {_num(f['se'], 2, False)}）")


def report_verdict(res: Dict) -> None:
    d, v = res["decided"], res["verdict"]
    a = res["rules"][d["judged"]][d["main_rule"]]
    g = res["gaps"][d["judged"]]
    log(f"\n■ 判定（主の規則 = {d['rules'][d['main_rule']]}）")
    log(f"  判定A（1取引あたり・{d['judged']}）: a 売った取引 {a['sold']:,}件（{d['min_sold']}件以上）{'○' if a['enough'] else '×'} / "
        f"b 売った損益 − 待った損益 {_num(a['mean'])}pt（SE {_num(a['se'], 2, False)}・{_num(a['z'])}SE。{d['z']:g}SE を超えて正）"
        f"{'○' if a['beyond'] else '×'} / c でたらめとの比べ p {_num(a['p_scene'], 3, False)}（場面の単位）・{_num(a['p_trade'], 3, False)}"
        f"（取引の単位）。{d['perm_p']} 以下 {'○' if a['random'] else '×'} → 「{v['A']}」")
    log(f"    型が見込む大きさ {_num(res['shape'][d['judged']][d['main_rule']]['pred'])}pt・この件数で「{d['z']:g}SE を超えて正」になる大きさ "
        f"{_num(d['z'] * a['se'], 2, False)}pt")
    for key, ja in ((f"{d['main_rule']}-g25", "型の上乗せ（主の規則 − 含み益だけの線）"),
                    (f"{d['main_rule']}-n25", "日足の更新の分（主の規則 − 更新なしの型の線）")):
        log(f"    {ja}: {_num(g[key]['mean'])}pt（SE {_num(g[key]['se'], 2, False)}・{_num(g[key]['z'])}SE。{d['z']:g}SE を超えて正なら"
            f"「上乗せがある」）")
    log(f"    前向きの期間で売った割合 {_pct(v['share'])}（決めた高さ {d['share'] * 100:g}%）{'○' if v['share_ok'] else '× 高さがずれた'}")
    if "B" in v:
        p = res["slots"][d["judged_form"]]["exits"][d["main_rule"]]["parts"]
        log(f"  判定B（資金全体・{res['slots'][d['judged_form']]['ja']}）: 月の損益の差（規則 − 今の売り方）{_num(p['total']['mean'])}pt"
            f"（標準誤差 {_num(p['total']['se'], 2, False)}・線は ±{d['z'] * p['total']['se']:.2f}pt）→ 「{v['B']}」")
        log(f"    内訳（判定ではない）: 取引ごとの分 {_num(p['trade']['mean'])}pt（標準誤差 {_num(p['trade']['se'], 2, False)}）→ "
            f"「{v['B_trade']}」・回転の分 {_num(p['turn']['mean'])}pt（標準誤差 {_num(p['turn']['se'], 2, False)}）→ 「{v['B_turn']}」・"
            f"年に直すと（× 12）差 {_num(p['total']['mean'] * 12, 1)}pt（標準誤差 {_num(p['total']['se'] * 12, 1, False)}）")


def report(res: Dict) -> None:
    report_lines(res)
    report_map(res)
    report_model(res)
    report_rules(res)
    report_slots(res)
    report_verdict(res)


# --------------------------------------------------------------------------- 作りものの世界（確かめ）

def _pmin_from_pick(pick: np.ndarray, near: float, passed: float) -> np.ndarray:
    """作りものの世界の印 pick（0〜1）から、百分位の最小を作る（pick < passed なら LINE 以上、pick < near なら NEAR 以上）。"""
    pick = np.asarray(pick, dtype=float)
    top = LINE + (100.0 - LINE) * (passed - pick) / passed
    mid = NEAR + (LINE - NEAR) * (near - pick) / (near - passed) * (1.0 - 1e-9)
    low = NEAR * (1.0 - pick) / (1.0 - near) * (1.0 - 1e-9)
    return np.where(pick < passed, top, np.where(pick < near, mid, low))


def synth_pair(n: int, seed: int, near: float = WORLD_NEAR, passed: float = WORLD_PASSED, start: str = "2021-05-06",
               end: str = "2026-10-30", **kw) -> Tuple[E8.Trades, List[Dict], Dict[str, np.ndarray], E9.Book]:
    """
    型の分かっている作りものの取引（実験138 の synth_world）と、同じ行の並びの候補の表（枠の模擬に使う）。
    synth_world は選定日と対象の印を返さないので、同じ乱数で作り直す（作り直した月・対象が synth_world と合わなければ止める）。
    候補の表の百分位の最小は印から作る（通った行 = 95 以上・惜しい帯以上 = 85 以上が、synth_world の対象と同じになる）。
    模擬の暦は、前向きの期間の最初の選定日から最後の選定日までの営業日。
    """
    T, plan, sets = E8.synth_world(n, seed, near=near, passed=passed, start=start, end=end, **kw)
    rng = np.random.default_rng(seed)
    days = np.array(pd.bdate_range(start, end)).astype("datetime64[D]")
    pos = np.sort(rng.integers(0, len(days), size=n))
    pick = np.random.default_rng([seed, 138]).random(n)
    stamp_d = pd.to_datetime(days[pos].astype("datetime64[ns]"))
    month = (stamp_d.year * 12 + stamp_d.month).to_numpy()
    live = np.asarray(T.period != "", dtype=bool)
    if not (np.array_equal(month, T.month) and np.array_equal(sets[E135.SET_NEAR], live & (pick < near))
            and np.array_equal(sets[E135.SET_PASS], live & (pick < passed))):
        raise RuntimeError("作りものの世界の選定日・印を作り直せない（E8.synth_world の乱数の順が変わった）")
    if not live.any():
        raise RuntimeError("作りものの世界に前向きの期間が無い")
    t0, t1 = int(pos[live].min()), int(pos[live].max())
    cal = pd.DatetimeIndex(days[t0:t1 + 1].astype("datetime64[ns]"))
    ym = (cal.year * 12 + cal.month).to_numpy()
    month_of_day = (ym - ym[0]).astype(np.int64)
    firsts = cal[np.r_[True, month_of_day[1:] != month_of_day[:-1]]]
    pmin = _pmin_from_pick(pick, near, passed)
    B = E9.Book(day=np.where(live, pos - t0, -1).astype(np.int64), pmin=np.where(live, pmin, np.nan), score=-pick, live=live,
                R=T.R, hit_day=T.hit_day, gain=T.gain, month_of_day=month_of_day,
                period_of_month=np.array([E134.period_of(x) for x in firsts], dtype=object))
    return T, plan, sets, B


def brief(res: Dict) -> Dict:
    """1回ぶんの要約（判定の出方の確かめで並べる）。"""
    d = res["decided"]
    a = res["rules"][d["judged"]][d["main_rule"]]
    g = res["gaps"][d["judged"]]
    m = res["model"][d["judged"]]
    out = {"A": res["verdict"]["A"], "B": res["verdict"].get("B", ""), "sold": a["sold"], "share": res["verdict"]["share"],
           "mean": a["mean"], "se": a["se"], "z": a["z"], "p_scene": a["p_scene"], "p_trade": a["p_trade"],
           "pred": res["shape"][d["judged"]][d["main_rule"]]["pred"], "day": a["day"], "gain": a["gain"],
           "gap_gain": g[f"{d['main_rule']}-g25"]["mean"], "gap_gain_z": g[f"{d['main_rule']}-g25"]["z"],
           "gap_noup": g[f"{d['main_rule']}-n25"]["mean"], "gap_noup_z": g[f"{d['main_rule']}-n25"]["z"],
           "all_mean": a["all_mean"], "all_se": a["all_se"], "fit_bad": m["fit"]["bad"],
           "net_pred": m["all"]["net_pred"], "net_real": m["all"]["net_real"],
           "band_bad": int(sum(not c[k]["ok"] for c in m["gain"] if c["n"] for k in ("prob", "value", "down"))),
           "within_z": m["within"]["net"]["z"], "update": E8.update_text(m["update"])}
    if d["judged_form"] in res["slots"]:
        p = res["slots"][d["judged_form"]]["exits"][d["main_rule"]]["parts"]["total"]
        out.update({"B_mean": p["mean"], "B_se": p["se"]})
    return out


def worlds(workers: int, n: int = WORLD_N, seed: int = 140, pairs: int = WORLD_PAIRS, n_perm: int = 2000, reps: int = 500,
           only: Optional[Sequence[int]] = None) -> Dict:
    """判定の出方の確かめ。型の分かっている世界（実験138 の 4つの世界）で同じ一式を回す。自由度の候補は世界の自由度だけ。"""
    out = {}
    for wi, (name, kw) in enumerate(E8.WORLDS):
        if only is not None and wi not in only:
            continue
        t0 = time.time()
        T, plan, sets, B = synth_pair(n, seed + wi, **kw)
        res = run(T, plan, sets, B, nus=(E8.WORLD_NU,), workers=workers, pairs=pairs, n_perm=n_perm, n_perm_ref=min(n_perm, 500),
                  reps=reps, note=E._quiet)
        log("\n" + "=" * 78)
        log(f"● 世界 {wi + 1}: {name}（取引 {n:,}件・前向きの期間 {len(plan)}個・{time.time() - t0:.0f}秒）")
        log("=" * 78)
        report(res)
        out[name] = {"world": kw, "brief": brief(res), "res": res}
    return out


def parts_check(note: Callable[[str], None] = log, seed: int = 7) -> bool:
    """部品の確かめ（小さい作りものの世界。実データは読まない）。全部そろえば True。"""
    lam = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.05), 6)
    eta = np.round(np.arange(-1.6, 2.0 + 1e-9, 0.15), 6)
    T, plan, sets, B = synth_pair(3000, seed, near=0.3, passed=0.08, min_past=300, start="2023-01-02", end="2024-12-31")
    kw = dict(nus=(4.0,), lam=lam, eta=eta, pairs=600, seed=5, min_set=60)
    J = sets[E135.SET_NEAR] & np.isfinite(T.s)
    scene = plus_table(T)
    rows: List[Tuple[str, bool]] = []
    mine = run_models(T, plan, scene, J, **kw)
    need = {a: scene & J[:, None] for a in (MAIN, NOUP)}
    theirs = E8.run_models(T, plan, need, **kw)
    same = all(np.array_equal(mine["pred"][E8.arm_key(a)][q], theirs["pred"][E8.arm_key(a)][q], equal_nan=True)
               for a in (MAIN, NOUP) for q in E8.QUANT)
    rows.append(("測る取引の場面の予測が、実験138 の run_models と同じ数", same))
    # 過去の同じ対象の取引の予測: その取引を「測る取引」に置いた計画で実験138 の run_models を回した数と同じ
    sp = plan[-1]
    alt = [{"period": sp["period"], "past": sp["past"], "eval": sp["past_set"], "past_set": sp["past_set"]}]
    ref = E8.run_models(T, alt, {a: scene for a in (MAIN, NOUP)}, **kw)
    pa = mine["past"][sp["period"]]
    same = all(np.array_equal(pa[E8.arm_key(a)], ref["pred"][E8.arm_key(a)]["e"][pa["rows"]], equal_nan=True) for a in (MAIN, NOUP))
    rows.append(("線を決める過去の同じ対象の取引の予測が、その取引を測る取引に置いて回した数と同じ", same))
    lines = lines_for(T, plan, scene, mine["past"], SHARES, 50)
    good = True
    for p, e in lines.items():
        for s in SHARES:
            for kind in ("model", "noup", "gain"):
                want = int(np.ceil(s * e["n"] - 1e-9))
                good &= e["sold"][line_key(kind, s)] == min(want, e["with_scene"]) or not np.isfinite(e["lines"][line_key(kind, s)])
    rows.append(("売る線: 過去の同じ対象の取引で「売る」になる件数 = ⌈割合 × 件数⌉", bool(good)))
    tables, score = rule_tables(T, plan, scene, J, mine["pred"], lines)
    rows.append(("どの規則も、対象の取引の場面でだけ売る・一律は場面の全部・線の高い規則ほど売る場面が少ない",
                 all(not (t & ~(scene & J[:, None])).any() for t in tables.values())
                 and np.array_equal(tables["all"], scene & J[:, None])
                 and all((tables[f"{k}10"] <= tables[f"{k}25"]).all() and (tables[f"{k}25"] <= tables[f"{k}50"]).all() for k in "mgn")))
    zone = (5.0, 8.0)
    p1, p2 = plan_from_sell(B, E8.scene_table(T, zone)), E9.plan_exit(B, E9.Exit("z", "", zone))
    rows.append(("「売る」の表から作った売り方が、実験139 の帯の売り方と同じ",
                 np.array_equal(p1.ret, p2.ret) and np.array_equal(p1.cycle, p2.cycle) and np.array_equal(p1.early, p2.early)))
    form = E9.FORMS[0]
    a = run_form_plans(B, form, [(ex.key, ex.ja, E9.plan_exit(B, ex)) for ex in E9.EXITS], 30, 3)
    b = E9.run_form(B, form, E9.EXITS, 30, 3)
    rows.append(("売り方をじかに受ける枠の模擬が、実験139 の run_form と同じ数",
                 json.dumps(E134._plain(a), sort_keys=True) == json.dumps(E134._plain(b), sort_keys=True)))
    never = run_form_plans(B, form, [("never", "", plan_from_sell(B, np.zeros_like(scene)))], 20, 3)["exits"]["never"]
    rows.append(("売らない規則では、枠の模擬の差は全部 0",
                 never["changed"] == 0 and all(abs(never["parts"][q]["mean"]) < 1e-12 for q in never["parts"])))
    u = rule_use(T, J, scene, tables[MAIN_RULE], 50, 0)
    pm = plan_from_sell(B, tables[MAIN_RULE])
    idx = np.flatnonzero(J)
    rows.append(("1取引あたりの数え方と、枠の模擬に渡す売り方の損益が同じ",
                 abs(u["row_new"] - float(pm.ret[idx].mean())) < 1e-9 and u["sold"] == int(pm.early[idx].sum())
                 and not pm.early[~J].any()))
    note("\n■ 部品の確かめ（小さい作りものの世界）")
    for name, ok in rows:
        note(f"  {'○' if ok else '×'} {name}")
    done = all(ok for _, ok in rows)
    note(f"  → {'全部そろった' if done else 'そろわないものがある'}（{sum(ok for _, ok in rows)}/{len(rows)}）")
    return done


def _ruler_one(job) -> Dict:
    seed, kw, reps = job
    B = E9.synth_book(seed, **kw)
    scene = plus_table(B)
    line = line_at(peak_of(B.gain, scene), len(B), SHARE, 0)
    form = E9.FORMS[0]
    plan = plan_from_sell(B, scene & (B.gain >= line))
    res = {"forms": {form.key: run_form_plans(B, form, [("g", "", plan)], reps, seed)}}
    out = E9.brief(res, form.key, "g")
    out["line"] = line
    out["sold_share"] = float(plan.early.mean() * 100.0) if len(B) else float("nan")
    return out


def ruler(n: int, workers: int, reps: int = RULER_BOOT, seed: int = RULER_SEED, names: Sequence[str] = RULER_WORLDS,
          note: Callable[[str], None] = E._quiet) -> Dict:
    """
    枠の模擬の物差しの確かめ（作りものの候補の表を n 回ずつ。実データは読まない）。実験139 の作りものの世界で、「終値の含み益が
    線以上で引けたら翌朝売る」規則（線 = その世界の候補の 4件に1件が売るになる高さ。プラスの場面だけ）を今の売り方と比べ、
    差の本当の値（n 回の平均）・世界ごとの散らばり・1回の中で出した標準誤差の平均・判定の出方を数える（数え方は実験139 と同じ）。
    """
    by = {key: (name, kw) for key, name, kw in E9.WORLDS}
    out: Dict = {"n": n, "reps": reps, "seed": seed, "z": Z, "worlds": {}}
    for i, key in enumerate(names):
        name, kw = by[key]
        jobs = [(seed + 100_000 * i + r, kw, reps) for r in range(n)]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                runs = list(ex.map(_ruler_one, jobs, chunksize=4))
        else:
            runs = [_ruler_one(j) for j in jobs]
        g = lambda k: np.array([r[k] for r in runs], dtype=float)      # noqa: E731
        w: Dict = {"ja": name, "shape": {k: float(g(k).mean()) for k in (
            "picks", "n_base", "n_alt", "full_base", "util_base", "mean_base", "hit_base", "monthly_base", "changed", "only_alt",
            "only_base", "pick_early", "line", "sold_share")}, "parts": {}}
        for k in ("total", "trade", "turn"):
            m, sm, sb = g(f"{k}_mean"), g(f"{k}_se_month"), g(f"{k}_se_boot")
            se = np.fmax(sm, sb)
            truth, sd = float(m.mean()), float(m.std(ddof=1))
            up, down = E9._rates(m, se)
            off_up, off_down = E9._rates(m - truth, se)
            w["parts"][k] = {"truth": truth, "truth_se": sd / np.sqrt(n), "sd": sd, "se_month": float(sm.mean()),
                             "se_boot": float(sb.mean()), "se": float(se.mean()), "ratio": float(se.mean() / sd) if sd > 0 else np.nan,
                             "off_up": off_up, "off_down": off_down, "up": up, "down": down}
        out["worlds"][key] = w
        note(f"{name}: 済")
    out["min_ratio"] = float(min(w["parts"]["total"]["ratio"] for w in out["worlds"].values()))
    out["pass_se"] = bool(out["min_ratio"] >= RULER_SE_RATIO)
    if "null" in out["worlds"]:
        out["false_up"] = out["worlds"]["null"]["parts"]["total"]["up"]
        out["pass_false_up"] = bool(out["false_up"] <= RULER_FALSE_UP)
    return out


def report_ruler(out: Dict) -> None:
    log(f"\n■ 枠の模擬の物差しの確かめ（作りものの候補の表を {out['n']:,}回ずつ。含み益の線で {_share_ja(SHARE)}を売る規則。"
        f"引き直しは {out['reps']:,}回）")
    names = {"total": "合計", "trade": "取引ごとの分", "turn": "回転の分"}
    for w in out["worlds"].values():
        h = w["shape"]
        log(f"\n  ● {w['ja']}")
        log(f"    世界の姿: その日の上位の候補 {h['picks']:.0f}件（うち規則が売る {h['pick_early']:.0f}件）・買えた {h['n_base']:.0f} → "
            f"{h['n_alt']:.0f}件・稼働率 {h['util_base']:.0f}%・1取引の平均 {_num(h['mean_base'])}%・指値に届いた {h['hit_base']:.0f}%・"
            f"線の平均 {_num(h['line'])}%・候補のうち売る {h['sold_share']:.0f}%・早く売った {h['changed']:.0f}件")
        for k, p in w["parts"].items():
            log(f"    {names[k]}: 本当の値 {_num(p['truth'], 3)}pt（±{p['truth_se']:.3f}）・世界ごとの散らばり {p['sd']:.3f}・標準誤差の平均 "
                f"月を単位 {p['se_month']:.3f} / 引き直し {p['se_boot']:.3f} / 大きいほう {p['se']:.3f}（散らばりの {p['ratio']:.2f}倍）・"
                f"本当の値から {out['z']:g}倍を超えて外れた割合 上 {p['off_up']:.1f}% / 下 {p['off_down']:.1f}%・"
                f"判定の出方 上がる {p['up']:.1f}% / 下がる {p['down']:.1f}%")
    log(f"\n  線: 標準誤差（大きいほう）の平均が、世界ごとの散らばりの {RULER_SE_RATIO:g}倍以上 → いちばん小さい世界で "
        f"{out['min_ratio']:.2f}倍 → {'○' if out['pass_se'] else '×'}")
    if "false_up" in out:
        log(f"  線: 差がほぼ無い世界で「上がる」と出る割合が {RULER_FALSE_UP:g}% 以下 → {out['false_up']:.1f}% → "
            f"{'○' if out['pass_false_up'] else '×'}")


# --------------------------------------------------------------------------- 実データ

def load_real(data_dir: str) -> Tuple[E8.Trades, List[Dict], Dict[str, np.ndarray], E9.Book, Dict]:
    """
    実データの取引の表（実験138 の読み方）と、候補の表（実験139 の読み方）。どちらも同じ候補・同じ日足から作るので、行の並びは
    同じ（そろわなければ止める）。対象（通った行・惜しい帯以上）が、候補の表の百分位の線と同じであることも確かめる。
    """
    T, plan, sets, info8 = E8.load_real(data_dir)
    B, info9 = E9.load_real(data_dir)
    check_pair(T, B)
    with np.errstate(invalid="ignore"):
        if not (np.array_equal(sets[E135.SET_NEAR], B.live & (B.pmin >= NEAR))
                and np.array_equal(sets[E135.SET_PASS], B.live & (B.pmin >= LINE)) and np.array_equal(sets[E135.SET_ALL], B.live)):
            raise SystemExit("取引の表の対象と、候補の表の百分位の線がそろわない")
    return T, plan, sets, B, {"trades": info8, "book": info9}


def report_counts(T: E8.Trades, plan: List[Dict], sets: Dict[str, np.ndarray], B: E9.Book, info: Dict) -> Dict:
    """件数（成績は出さない。型も回さない）。"""
    p = info["trades"]["paths"]
    i8, i9 = info["trades"], info["book"]
    ok = np.isfinite(T.s)
    scene = plus_table(T)
    log("\n■ 確かめ（件数。成績は出さない）")
    log(f"  候補（6本の out-of-fold がそろう行）{p['rows']:,}件 → 値動きがそろう取引 {p['ok']:,}件。選定日 {i8['first']} 〜 {i8['last']}")
    log(f"  今の売り方の損益が live_track.forward と一致 {i8['same_as_live_track']:,} / {len(T):,}・枠の模擬が live_track.simulate と"
        f"同じ取引を買う {i9['sim_same']:,} / {i9['sim_n']:,}・取引の表と候補の表は同じ行の並び（損益の表・指値に届いた日・含み益が一致）")
    log(f"  模擬の暦 {i9['first']} 〜 {i9['last']}（{B.n_days:,}営業日・{B.n_months}か月）・ŝ が測れない取引 {i8['no_scale']:,}件")
    log(f"  前向きの期間 {len(plan)}個: " + " / ".join(
        f"{sp['period']}（過去 {int(ok[sp['past']].sum()):,}件・うち同じ対象 {int(ok[sp['past_set']].sum()):,}件"
        f"（プラスの場面のある取引 {int((ok[sp['past_set']] & scene[sp['past_set']].any(axis=1)).sum()):,}件・場面 "
        f"{int(scene[sp['past_set']][ok[sp['past_set']]].sum()):,}個）・測る {int(ok[sp['eval']].sum()):,}件）" for sp in plan))
    counts = {}
    bands = gain_band(T.gain)
    for name, m in sets.items():
        mm = m & ok
        counts[name] = {"rows": int(mm.sum()), "with_scene": int((mm & scene.any(axis=1)).sum()), "scenes": int(scene[mm].sum()),
                        "bands": [int((scene[mm] & (bands[mm] == a)).sum()) for a in range(len(GAIN_BANDS))],
                        "band_trades": [int((scene[mm] & (bands[mm] == a)).any(axis=1).sum()) for a in range(len(GAIN_BANDS))]}
        c = counts[name]
        log(f"  {name}: {c['rows']:,}件のうちプラスの場面のある取引 {c['with_scene']:,}件（場面 {c['scenes']:,}個）。帯ごとの場面: "
            + " / ".join(f"{band_name(a)} {c['bands'][a]:,}個（{c['band_trades'][a]:,}件）" for a in range(len(GAIN_BANDS))))
    for f in FORMS:
        o = E9.pick_order(B, f)
        log(f"  {f.ja}: その日の上位の候補 {len(o):,}件（うちプラスの場面のある候補 {int(scene[o].any(axis=1).sum()):,}件・"
            f"ŝ が測れない候補 {int((~ok[o]).sum()):,}件）")
    return counts


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="実験140: プラスの場面の全部で、型の下落期待値が売る線を超えたら翌朝売る売り方を、今の売り方と比べる")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--check-only", action="store_true", help="件数だけ（型は回さない。成績は出さない）")
    ap.add_argument("--check-lines", action="store_true", help="型を回して、売る線と規則の姿まで（損益は出さない）")
    ap.add_argument("--selfcheck", action="store_true", help="部品の確かめ（作りものの世界。実データは読まない）")
    ap.add_argument("--worlds", action="store_true", help="判定の出方の確かめ（型の分かっている作りものの世界。実データは読まない）")
    ap.add_argument("--world", type=int, action="append", default=None, metavar="I", help="--worlds で回す世界の番号（1 から。何度でも）")
    ap.add_argument("--ruler", type=int, default=0, metavar="N", help="枠の模擬の物差しの確かめ: 作りものの候補の表を N 回ずつ")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--pairs", type=int, default=N_PAIRS, help="先の値動きの乱数の対の数")
    ap.add_argument("--boot", type=int, default=N_BOOT, help="月のブロックのブートストラップの回数")
    ap.add_argument("--out", default=None, help="集計の書き出し先（既定は data-dir の e140.json）")
    args = ap.parse_args(argv)
    out_path = args.out or os.path.join(args.data_dir, "e140.json")

    log("=" * 78)
    log("実験140 プラスの場面の全部で、型の下落期待値が「売る線」を超えたら翌朝売る売り方を、今の売り方と比べる（検証だけ）")
    log(f"  場面: k日目（1〜{HOLD - 1}）の引けで指値に届いておらず、終値の含み益が 0% 超 / 主の規則: {RULES[0].ja} / "
        f"判定A の対象: {JUDGED} / 判定B の買い方: {next(f.ja for f in FORMS if f.key == JUDGED_FORM)}")
    log(f"  判定A は {MIN_SOLD}件以上・{Z:g}SE・でたらめ {N_PERM:,}回で p ≤ {PERM_P} / 判定B は標準誤差の {Z:g}倍")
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

    T, plan, sets, B, info = load_real(args.data_dir)
    stamp(f"取引 {len(T):,}件を読んだ")
    counts = report_counts(T, plan, sets, B, info)
    if args.check_only:
        log("\n  （確かめだけ。型は回していない。成績は出していない）")
        return 0
    res = run(T, plan, sets, B, workers=args.workers, pairs=args.pairs, reps=args.boot, lines_only=args.check_lines, note=stamp)
    res["population"] = {"info": info, "counts": counts}
    if args.check_lines:
        report_lines(res)
        log("\n  （売る線と規則の姿まで。損益は出していない）")
        write(res, "_lines")
        return 0
    report(res)
    write(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
