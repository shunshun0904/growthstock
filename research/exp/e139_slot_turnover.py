#!/usr/bin/env python3
"""
実験139: 買った後、+10% の指値に届く前に含み益が +5〜8% で引けたら翌朝売る売り方を、資金の回転まで入れて、今の売り方と比べる
（同時に3銘柄までの枠の模擬。検証だけ。本番の売りのルール・買いの規則・モデル・画面は変えない）。

経緯（docs/MODEL_ADOPTION_RULES.md §111-1・§111-2・§112）
  実験138 では、+5〜8% の場面で翌朝に売っても待っても、1取引の平均は変わらなかった（惜しい帯以上 389件で +0.15pt・標準誤差
  0.33pt）。ただ、早く売れば枠が早く空き、次の取引に回せる。この「回転の分」は実験138 では数えていない。運用者の選択
  （2026-12-10）「資金の回転まで入れて比べる」で、同時に3銘柄までの枠の模擬で比べる。

取引の約束（実験131・135・138 と同じ。research/live_track.py の forward・simulate と同じ数え方）
  選定日（0日目）の翌営業日（1日目）の寄りで買う。+10% の指値は毎日置き、高値が届いた日に +10% ちょうどで売れる。
  今の売り方  指値に届かなければ 20日目の終値で売る
  早く売る    k日目（1〜19）の引けで、まだ指値に届いておらず、終値の含み益が +5% 以上 +8% 未満になった最初の日の、翌朝
              （k+1 日目）の寄りで売る（寄りが +10% を超えていたら +10%）。そうならなければ今の売り方のまま
  損益は %。手数料・税・すべりは入れない

枠の模擬（画面の「今日の戦略」・live_track.simulate と同じ形）
  選定日ごとに、規則を満たす候補を「規則の3本の百分位の最小」の高い順（同点は LightGBM のスコアの高い順）に並べ、上位2件を、
  枠が空いていれば翌営業日の寄りで買う（先着。空きが無ければ見送る。持っている玉は切らない）。同時に持つのは3銘柄まで。
  枠は、売った日の翌営業日から空く（指値に k日目で届けば k+1 日目から。20日目の終値で売れば 21日目から。早く売るときは、
  k+1 日目の寄りで売るので k+2 日目から。朝の寄りで売った代金で、同じ朝の寄りの買いは出せないと置く）
  百分位は、実験134・135・138 と同じ前向きの数（その半年の期間より前に結果の出ている候補のスコアの分布で付ける）。
  期間は 2023年7月〜2026年10月（7つの半年・暦の月で 40か月）

比べる数
  資金全体の月の損益（%）= 取引の損益（%）の合計 ÷ 枠の数 ÷ 月の数（複利なし。選定日の月に数える。実験87・99 と同じ）
  差 = 早く売る − 今の売り方。内訳は次の 2つで、足すと差になる
    取引ごとの分  両方の売り方で買えた取引の、売り方の違いの分（実験138 で見た「売る − 待つ」と同じもの）
    回転の分      早く売る側だけが買えた取引の損益 − 今の売り方の側だけが買えた取引の損益（枠が早く空いた分）
  標準誤差は、月を単位にしたものと、月のブロックのブートストラップ（暦の月を引き直して枠の模擬を回し直す）の大きいほう

判定（運用者の選択 2026-12-10: 本番の買い方で判定する）
  本番の買い方（3本とも 95 以上・その日の上位2件・同時に3銘柄）で、差（合計）が標準誤差の 2倍を超えて正なら「上がる」、
  負なら「下がる」、どちらでもなければ「どちらとも言えない」
  参考（判定に使わない）: 内訳、回転の分の見積もり（余分に買えた件数 × 見送った候補の平均。運用者の選択で、大きい・小さいの
  線は置かず、数と標準誤差だけを書く）、ほかの買い方の形（月に2件まで・同時に1〜2銘柄・85 以上まで買う・候補の全部から買う）、
  ほかの帯（+3〜5%・+8〜10%）、売った朝に次を買える約束、枠がいつも埋まるときの目安、手数料・すべり

  python3 research/exp/e139_slot_turnover.py --selfcheck       部品の確かめ（実データは読まない）
  python3 research/exp/e139_slot_turnover.py --ruler 1000      物差しの確かめ（作りものの世界。実データは読まない）
  python3 research/exp/e139_slot_turnover.py --check-only      件数だけ（今の売り方の側。損益と、早く売る側の数は出さない）
  python3 research/exp/e139_slot_turnover.py                   実データで回す（1回だけ）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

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
import live_track as LT  # noqa: E402

# --------------------------------------------------------------------------- 決めたこと
HOLD = E131.HOLD
PRE = E131.PRE
LIMIT = E131.LIMIT
LOSS = E134.LOSS
LINE = E134.LINE              # 買いの規則の線（規則の3本の百分位が全部これ以上）
NEAR = E134.NEAR              # 惜しい帯の線
SLOTS = LT.SLOTS              # 同時に持つ銘柄の数
TOP_K = LT.TOP_K              # その日に買う上位の件数
MONTH_DAYS = int(LT.MONTH)    # 1か月の営業日の数（月あたりに直すときの約束）
#: 早く売る場面の帯（k日目の終値の含み益 %。下の端を含み、上の端を含まない）と、参考の帯。実験138 と同じ
ZONE: Tuple[float, float] = E8.ZONE
NEIGHBORS: Tuple[Tuple[float, float], ...] = E8.NEIGHBORS


@dataclass(frozen=True)
class Form:
    """買い方の形。line = 百分位の線、top_k = その日の上位の件数、slots = 同時に持つ数、cap = 選定日の月に買う件数の上限（0 = なし）。"""
    key: str
    ja: str
    line: float
    top_k: int
    slots: int
    cap: int = 0


@dataclass(frozen=True)
class Exit:
    """早く売る売り方。zone = 場面の帯、same_morning = 売った朝の寄りで次を買えると置くか（参考）。"""
    key: str
    ja: str
    zone: Tuple[float, float]
    same_morning: bool = False


#: 買い方の形。最初が本番の買い方（画面の「今日の戦略」と同じ）
FORMS: Tuple[Form, ...] = (
    Form("live", f"本番の買い方（3本とも {LINE:g} 以上・その日の上位{TOP_K}件・同時に{SLOTS}銘柄）", LINE, TOP_K, SLOTS),
    Form("cap2", "月に2件まで（本番の買い方で、選定日の月に買うのは2件まで）", LINE, TOP_K, SLOTS, 2),
    Form("slot1", "同時に1銘柄（ほかは本番の買い方）", LINE, TOP_K, 1),
    Form("slot2", "同時に2銘柄（ほかは本番の買い方）", LINE, TOP_K, 2),
    Form("near", f"{NEAR:g} 以上まで買う（惜しい帯以上・その日の上位{TOP_K}件・同時に{SLOTS}銘柄）", NEAR, TOP_K, SLOTS),
    Form("all", f"候補の全部から買う（その日の上位{TOP_K}件・同時に{SLOTS}銘柄）", -np.inf, TOP_K, SLOTS),
)
#: 早く売る売り方。最初が主（判定する）
EXITS: Tuple[Exit, ...] = (
    Exit("z58", f"{E8.zone_name(ZONE)} で引けたら翌朝売る", ZONE),
    Exit("z35", f"{E8.zone_name(NEIGHBORS[0])} で引けたら翌朝売る", NEIGHBORS[0]),
    Exit("z810", f"{E8.zone_name(NEIGHBORS[1])} で引けたら翌朝売る", NEIGHBORS[1]),
    Exit("z58m", f"{E8.zone_name(ZONE)} で引けたら翌朝売る・売った朝の寄りで次を買える約束", ZONE, True),
)
MAIN_EXIT = EXITS[0].key
#: 判定する買い方の形（運用者の選択 2026-12-10: 本番の買い方で判定する）
JUDGED_FORM = "live"
#: 判定の線（差が、標準誤差の何倍を超えたら「上がる」「下がる」と書くか）
Z = 2.0
#: 月のブロックのブートストラップの回数と種
N_BOOT = 2000
BOOT_SEED = 139
#: 参考: 売買 1往復あたりの手数料・すべり（%）
COSTS: Tuple[float, ...] = (0.1, 0.2, 0.5)
#: 枠の模擬の結果の印
FULL, TAKEN, CAPPED = 0, 1, 2
#: 物差しの確かめの線。標準誤差（大きいほう）の平均が、世界ごとの散らばりの RULER_SE_RATIO 倍以上（誤差を小さく見積もって
#: いない）・差がほぼ無い世界で「上がる」と出る割合が RULER_FALSE_UP % 以下
RULER_SE_RATIO = 0.9
RULER_FALSE_UP = 5.0
RULER_BOOT = 500
RULER_SEED = 1_390_000

DATA_DIR = E135.DATA_DIR
log = E.log
stamp = E.stamp
_num = E8._num


# --------------------------------------------------------------------------- 取引の表

@dataclass
class Book:
    """
    候補の表（1行 = 候補1件 = 選定日の翌営業日の寄りで買える取引。銘柄・日付は持たない）。
    day = 選定日の営業日の番号（模擬の暦の最初の日が 0。模擬に入れない行は −1）、pmin = 規則の3本の百分位の最小、
    score = 同点のときの並べ方、live = 模擬に入れる行（前向きの期間の行）、R = 売る日を決めたときの損益の表（実験135 の
    outcome_table。列 0 = 今の売り方、列 k = k日目の引けに売ると決めた損益）、hit_day = 指値に届いた日（届かなければ HOLD + 1）、
    gain = k日目（1〜HOLD−1）の終値の含み益（%）、month_of_day = 暦の営業日ごとの月の通し番号（0 から）、
    period_of_month = 月ごとの半年の期間の名前。
    """
    day: np.ndarray
    pmin: np.ndarray
    score: np.ndarray
    live: np.ndarray
    R: np.ndarray
    hit_day: np.ndarray
    gain: np.ndarray
    month_of_day: np.ndarray
    period_of_month: np.ndarray

    def __len__(self) -> int:
        return len(self.day)

    @property
    def n_days(self) -> int:
        return len(self.month_of_day)

    @property
    def n_months(self) -> int:
        return int(self.month_of_day.max()) + 1 if len(self.month_of_day) else 0

    @property
    def month(self) -> np.ndarray:
        """行ごとの、選定日の月の通し番号（模擬に入れない行は −1）。"""
        return np.where(self.live, self.month_of_day[np.clip(self.day, 0, max(self.n_days - 1, 0))], -1)

    @property
    def month_len(self) -> np.ndarray:
        """月ごとの営業日の数。"""
        return np.bincount(self.month_of_day, minlength=self.n_months)


@dataclass
class Plan:
    """売り方。ret = 損益（%）、cycle = 買った日を1日目として、枠が次に買えるようになるまでの日数、early = 合図で早く売ったか。"""
    ret: np.ndarray
    cycle: np.ndarray
    early: np.ndarray


def plan_base(B: Book) -> Plan:
    """今の売り方（+LIMIT% の指値。届かなければ HOLD 日目の終値）。指値に k日目で届けば枠は k+1 日目から空く。"""
    return Plan(B.R[:, 0].copy(), np.where(B.hit_day <= HOLD, B.hit_day, HOLD).astype(np.int64), np.zeros(len(B), dtype=bool))


def scene_days(B: Book, zone: Tuple[float, float]) -> np.ndarray:
    """最初の場面の日（1〜HOLD−1。無ければ 0）。場面 = k日目の引けでまだ指値に届いておらず、終値の含み益が帯の中。"""
    k = np.arange(1, HOLD)
    scene = (B.hit_day[:, None] > k[None, :]) & (B.gain >= zone[0]) & (B.gain < zone[1])
    return E8.first_day(scene)


def plan_exit(B: Book, ex: Exit) -> Plan:
    """
    早く売る売り方。最初の場面の日 k の翌朝（k+1 日目の寄り）に売る。枠は、売った日の翌営業日（k+2 日目）から空く
    （same_morning なら、売った朝 = k+1 日目から）。場面の無い取引は今の売り方のまま。
    """
    base = plan_base(B)
    ks = scene_days(B, ex.zone)
    early = ks >= 1
    ret = B.R[np.arange(len(B)), ks]
    cycle = np.where(early, ks + (0 if ex.same_morning else 1), base.cycle).astype(np.int64)
    return Plan(ret, cycle, early)


def pick_order(B: Book, form: Form) -> np.ndarray:
    """
    買う順に並べた候補の行番号。模擬に入れる行のうち百分位の最小が line 以上の行を、選定日・百分位の最小の高い順・スコアの
    高い順に並べ、その日の上位 top_k 件だけを残す（live_track.decide と同じ並べ方）。
    """
    idx = np.flatnonzero(B.live & (B.pmin >= form.line))
    o = idx[np.lexsort((-B.score[idx], -B.pmin[idx], B.day[idx]))]
    if not len(o):
        return o
    d = B.day[o]
    first = np.r_[True, d[1:] != d[:-1]]
    rank = np.arange(len(o)) - np.maximum.accumulate(np.where(first, np.arange(len(o)), 0)) + 1
    return o[rank <= form.top_k]


def slot_run(day: np.ndarray, cycle: np.ndarray, slots: int, month: Optional[np.ndarray] = None, cap: int = 0) -> np.ndarray:
    """
    買う順に並んだ候補（day = 選定日の番号、cycle = 枠が次に買えるようになるまでの日数）を先着で枠へ入れる。
    翌営業日（day + 1）に買い、空きが無ければ見送る。cap > 0 なら、同じ月（month）に買うのは cap 件まで。
    返すのは候補ごとの印（TAKEN = 買えた・FULL = 枠が満杯で見送り・CAPPED = 月の上限で見送り）。
    """
    d = np.asarray(day).tolist()
    c = np.asarray(cycle).tolist()
    m = np.asarray(month).tolist() if cap else None
    free = [0] * slots
    used: Dict[int, int] = {}
    out = np.zeros(len(d), dtype=np.int8)
    for j in range(len(d)):
        if cap and used.get(m[j], 0) >= cap:
            out[j] = CAPPED
            continue
        buy = d[j] + 1
        for s in range(slots):
            if free[s] <= buy:
                free[s] = buy + c[j]
                out[j] = TAKEN
                if cap:
                    used[m[j]] = used.get(m[j], 0) + 1
                break
    return out


def equity_end(day: np.ndarray, cycle: np.ndarray, ret: np.ndarray, taken: np.ndarray, slots: int) -> float:
    """
    複利で回したときの最後の資産（始め 1）。1枠 = 買う時点の資産（現金 + 持っている玉の買値）の 1/slots。売った代金は、
    枠が空く日に現金へ戻る（実験35・41 と同じ約束。持っている間は買値で置く）。
    """
    cash = 1.0
    held: List[Tuple[int, float, float]] = []
    for j in np.flatnonzero(taken):
        buy = int(day[j]) + 1
        keep = []
        for free, cost, r in held:
            if free <= buy:
                cash += cost * (1.0 + r / 100.0)
            else:
                keep.append((free, cost, r))
        held = keep
        cost = (cash + sum(c for _, c, _ in held)) / slots
        cash -= cost
        held.append((buy + int(cycle[j]), cost, float(ret[j])))
    return float(cash + sum(c * (1.0 + r / 100.0) for _, c, r in held))


def side_stats(p: Plan, o: np.ndarray, state: np.ndarray, B: Book, form: Form) -> Dict:
    """1つの売り方で枠を回したときの数（o = 買う順の行番号、state = slot_run の印）。"""
    taken = state == TAKEN
    rows = o[taken]
    month = B.month[o]
    m = np.bincount(month[taken], weights=p.ret[rows] / form.slots, minlength=B.n_months)
    cum = np.cumsum(m)
    peak = np.maximum.accumulate(np.r_[0.0, cum])[1:]
    n = int(taken.sum())
    end = equity_end(B.day[o], p.cycle[o], p.ret[o], taken, form.slots)
    nan = float("nan")
    return {"n": n, "full": int((state == FULL).sum()), "capped": int((state == CAPPED).sum()),
            "mean": float(p.ret[rows].mean()) if n else nan, "win": float((p.ret[rows] > 0).mean() * 100) if n else nan,
            "hit": float(((B.hit_day[rows] <= HOLD) & ~p.early[rows]).mean() * 100) if n else nan,
            "early": int(p.early[rows].sum()), "loss": float((p.ret[rows] <= LOSS).mean() * 100) if n else nan,
            "cycle": float(p.cycle[rows].mean()) if n else nan,
            "util": float(p.cycle[rows].sum() / (form.slots * B.n_days) * 100),
            "monthly": float(m.mean()), "yearly": float(m.mean() * 12.0), "worst_month": float(m.min()),
            "max_dd": float((peak - cum).max()), "cagr": float((end ** (12.0 / B.n_months) - 1.0) * 100) if end > 0 else nan,
            "months": [float(v) for v in m]}


def split_diff(a: Plan, b: Plan, o: np.ndarray, sa: np.ndarray, sb: np.ndarray, month: np.ndarray, slots: int,
               n_months: int) -> Dict[str, np.ndarray]:
    """
    月ごとの「資金全体の損益」の差（b − a）と、その内訳。trade = 両方で買えた取引の売り方の違いの分、turn = b だけが買えた
    取引の損益 − a だけが買えた取引の損益。total = trade + turn。
    """
    ta, tb = sa == TAKEN, sb == TAKEN
    both, ob, oa = ta & tb, tb & ~ta, ta & ~tb
    ra, rb = a.ret[o], b.ret[o]
    w = 1.0 / slots
    trade = np.bincount(month[both], weights=(rb - ra)[both] * w, minlength=n_months)
    turn = (np.bincount(month[ob], weights=rb[ob] * w, minlength=n_months)
            - np.bincount(month[oa], weights=ra[oa] * w, minlength=n_months))
    return {"total": trade + turn, "trade": trade, "turn": turn}


def mean_se(x: np.ndarray) -> Tuple[float, float]:
    """月ごとの数の平均と、月を単位にした標準誤差。"""
    x = np.asarray(x, dtype=float)
    n = len(x)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")


def split_sums(ra: np.ndarray, rb: np.ndarray, ta: np.ndarray, tb: np.ndarray) -> Tuple[float, float, float]:
    """
    差（b − a）の内訳の合計（%。枠の数と月の数で割る前）。返すのは（取引ごとの分・回転の分・回転の分の見積もり）。
    ra・rb = 候補ごとの損益（a・b の売り方）、ta・tb = 買えたか。
    見積もり = b だけが買えた件数 × 「a では買えなかった候補」の b の損益の平均 − a だけが買えた件数 × 「b では買えなかった候補」の
    a の損益の平均。b だけが買えた取引は、a では買えなかった候補の中にある。その 1件ごとの当たり外れを、同じ集まりの平均で
    置きかえた数（余分に買えた取引が、見送った候補の中の平均的な取引だと置いたときの回転の分）。
    """
    both, ob, oa = ta & tb, tb & ~ta, ta & ~tb
    trade = float((rb - ra)[both].sum())
    turn = float(rb[ob].sum() - ra[oa].sum())
    est = 0.0
    if ob.any():
        est += float(ob.sum() * rb[~ta].mean())
    if oa.any():
        est -= float(oa.sum() * ra[~tb].mean())
    return trade, turn, est


def boot_months(day: np.ndarray, month: np.ndarray, base: Plan, alts: Sequence[Plan], o: np.ndarray, slots: int, cap: int,
                month_len: np.ndarray, reps: int = N_BOOT, seed: int = BOOT_SEED,
                seqs: Optional[np.ndarray] = None) -> np.ndarray:
    """
    月のブロックのブートストラップ。暦の月を重複ありで引き直して並べ、その暦で枠の模擬を回し直す（月の中の日の並びと、その月に
    選ばれた候補の値動きはそのまま）。返すのは (回, 売り方, 4) = 月あたりの差の（合計・取引ごとの分・回転の分・回転の分の見積もり）。
    day・month は買う順に並んだ候補のもの（o と同じ並び）。seqs を渡せば、その月の並びで回す（確かめ用）。
    """
    n_months = len(month_len)
    start = np.r_[0, np.cumsum(month_len)[:-1]]
    off = day - start[month]
    groups = [np.flatnonzero(month == m) for m in range(n_months)]
    sizes = np.array([len(g) for g in groups])
    ra = base.ret[o]
    ca = base.cycle[o]
    rbs = [p.ret[o] for p in alts]
    cbs = [p.cycle[o] for p in alts]
    rng = np.random.default_rng(seed)
    if seqs is None:
        seqs = rng.integers(0, n_months, size=(reps, n_months))
    out = np.zeros((len(seqs), len(alts), 4))
    for r, seq in enumerate(seqs):
        if not sizes[seq].sum():
            continue
        idx = np.concatenate([groups[m] for m in seq])
        pos = np.repeat(np.arange(n_months), sizes[seq])
        new_start = np.r_[0, np.cumsum(month_len[seq])[:-1]]
        d = new_start[pos] + off[idx]
        ta = slot_run(d, ca[idx], slots, pos, cap) == TAKEN
        for j in range(len(alts)):
            tb = slot_run(d, cbs[j][idx], slots, pos, cap) == TAKEN
            trade, turn, est = split_sums(ra[idx], rbs[j][idx], ta, tb)
            out[r, j] = (trade + turn, trade, turn, est)
    return out / slots / n_months


def full_rate(rows: np.ndarray, month: np.ndarray, base: Plan, alt: Plan, n_months: int, reps: int = N_BOOT,
              seed: int = BOOT_SEED) -> Dict:
    """
    目安: 枠がいつも埋まるとしたときの月の損益（枠が空いた日に、同じ対象の平均的な取引がすぐ入るとき）。
    1枠・1日あたりの損益 = 取引の損益の合計 ÷ 枠をふさいだ日数の合計。その MONTH_DAYS 倍。標準誤差は、月を単位に引き直して出す。
    """
    def sums(p: Plan) -> Tuple[np.ndarray, np.ndarray]:
        return (np.bincount(month[rows], weights=p.ret[rows], minlength=n_months),
                np.bincount(month[rows], weights=p.cycle[rows].astype(float), minlength=n_months))

    (ra, ca), (rb, cb) = sums(base), sums(alt)
    n = int(len(rows))
    nan = float("nan")
    if not n:
        return {"n": 0, "base": nan, "alt": nan, "diff": nan, "se": nan}
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_months, np.full(n_months, 1.0 / n_months), size=reps).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = ((w @ rb) / (w @ cb) - (w @ ra) / (w @ ca)) * MONTH_DAYS
    boot = boot[np.isfinite(boot)]
    one = lambda r, c: float(r.sum() / c.sum() * MONTH_DAYS)      # noqa: E731
    return {"n": n, "base": one(ra, ca), "alt": one(rb, cb), "diff": one(rb, cb) - one(ra, ca),
            "se": float(boot.std(ddof=1)) if len(boot) > 1 else nan,
            "mean_base": float(base.ret[rows].mean()), "mean_alt": float(alt.ret[rows].mean()),
            "cycle_base": float(base.cycle[rows].mean()), "cycle_alt": float(alt.cycle[rows].mean()),
            "early": int(alt.early[rows].sum())}


def judge(mean: float, se: float, z: float = Z) -> str:
    """差の読み方。標準誤差の z 倍を超えて正なら「上がる」、負なら「下がる」。"""
    if not (np.isfinite(mean) and np.isfinite(se)) or se <= 0:
        return "判定できない"
    if mean > z * se:
        return "上がる"
    if mean < -z * se:
        return "下がる"
    return "どちらとも言えない"


def part_stats(x: np.ndarray, boot: Optional[np.ndarray], period_of_month: np.ndarray) -> Dict:
    """月ごとの差 x の平均・標準誤差（月を単位・ブートストラップ・大きいほう）・半年の期間ごとの平均と、正の期間の数。"""
    mean, se_month = mean_se(x)
    se_boot = float(boot.std(ddof=1)) if boot is not None and len(boot) > 1 else float("nan")
    se = float(np.nanmax([se_month, se_boot])) if np.isfinite(se_month) or np.isfinite(se_boot) else float("nan")
    periods = {}
    for p in sorted(set(period_of_month.tolist())):
        periods[p] = float(x[period_of_month == p].mean())
    return {"mean": mean, "se_month": se_month, "se_boot": se_boot, "se": se,
            "boot_mean": float(boot.mean()) if boot is not None and len(boot) else float("nan"),
            "z": mean / se if se and np.isfinite(se) and se > 0 else float("nan"),
            "periods": periods, "ups": int(sum(v > 0 for v in periods.values())), "n_periods": len(periods)}


def run_form(B: Book, form: Form, exits: Sequence[Exit] = EXITS, reps: int = N_BOOT, seed: int = BOOT_SEED,
             a_only: bool = False) -> Dict:
    """1つの買い方の形で、今の売り方と、早く売る売り方のそれぞれを回して比べる。a_only なら今の売り方の件数だけ。"""
    o = pick_order(B, form)
    month = B.month[o]
    day = B.day[o]
    base = plan_base(B)
    sa = slot_run(day, base.cycle[o], form.slots, month, form.cap)
    side_a = side_stats(base, o, sa, B, form)
    out: Dict = {"form": form.key, "ja": form.ja, "picks": int(len(o)), "pick_days": int(len(np.unique(day))),
                 "rows": int((B.live & (B.pmin >= form.line)).sum()), "base": side_a, "exits": {}}
    if a_only:
        return out
    plans = [plan_exit(B, ex) for ex in exits]
    boot = boot_months(day, month, base, plans, o, form.slots, form.cap, B.month_len, reps, seed) if reps else None
    for j, (ex, p) in enumerate(zip(exits, plans)):
        sb = slot_run(day, p.cycle[o], form.slots, month, form.cap)
        side_b = side_stats(p, o, sb, B, form)
        d = split_diff(base, p, o, sa, sb, month, form.slots, B.n_months)
        ta, tb = sa == TAKEN, sb == TAKEN
        both, ob, oa = ta & tb, tb & ~ta, ta & ~tb
        changed = both & p.early[o]
        dd = (p.ret - base.ret)[o]
        nan = float("nan")
        parts = {k: part_stats(d[k], boot[:, j, i] if boot is not None else None, B.period_of_month)
                 for i, k in enumerate(("total", "trade", "turn"))}
        est = split_sums(base.ret[o], p.ret[o], ta, tb)[2] / form.slots / B.n_months
        est_se = float(boot[:, j, 3].std(ddof=1)) if boot is not None and len(boot) > 1 else nan
        extra = side_b["n"] - side_a["n"]
        out["exits"][ex.key] = {
            "ja": ex.ja, "alt": side_b, "parts": parts,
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
            "costs": {f"{c:g}": parts["total"]["mean"] - c * extra / form.slots / B.n_months for c in COSTS},
        }
    return out


def _form_one(job) -> Dict:
    B, form, exits, reps, seed = job
    return run_form(B, form, exits, reps, seed)


def run(B: Book, forms: Sequence[Form] = FORMS, exits: Sequence[Exit] = EXITS, reps: int = N_BOOT, seed: int = BOOT_SEED,
        note=E._quiet, workers: int = 1) -> Dict:
    """全部の買い方の形 × 売り方と、「枠がいつも埋まるとき」の目安。"""
    res: Dict = {"decided": {"judged_form": JUDGED_FORM, "main_exit": MAIN_EXIT, "z": Z, "slots": SLOTS,
                             "top_k": TOP_K, "boot": reps, "seed": seed, "n_days": B.n_days, "n_months": B.n_months},
                 "forms": {}, "full": {}}
    jobs = [(B, f, exits, reps, seed) for f in forms]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            done = list(ex.map(_form_one, jobs))
    else:
        done = [_form_one(j) for j in jobs]
    for f, r in zip(forms, done):
        res["forms"][f.key] = r
        note(f"{f.ja}: 済")
    base = plan_base(B)
    month = B.month
    for name, line in ((E135.SET_PASS, LINE), (E135.SET_NEAR, NEAR), (E135.SET_ALL, -np.inf)):
        rows = np.flatnonzero(B.live & (B.pmin >= line))
        res["full"][name] = {ex.key: full_rate(rows, month, base, plan_exit(B, ex), B.n_months, reps, seed) for ex in exits}
    e = res["forms"][JUDGED_FORM]["exits"][MAIN_EXIT]
    d = e["parts"]
    res["verdict"] = {"total": judge(d["total"]["mean"], d["total"]["se"]), "turn": judge(d["turn"]["mean"], d["turn"]["se"]),
                      "trade": judge(d["trade"]["mean"], d["trade"]["se"])}
    return res


# --------------------------------------------------------------------------- 報告

def side_line(name: str, s: Dict) -> str:
    cap = f"・月の上限で見送り {s['capped']:,}" if s["capped"] else ""
    return (f"    {name}: 買えた {s['n']:,}件（枠が満杯で見送り {s['full']:,}{cap}）・1取引の平均 {_num(s['mean'])}%・勝ち {s['win']:.0f}%・"
            f"指値に届いた {s['hit']:.0f}%・早く売った {s['early']:,}件・−10% 以下 {s['loss']:.1f}%・枠をふさいだ日数 {s['cycle']:.1f}日・"
            f"稼働率 {s['util']:.0f}%・資金全体の月の損益 {_num(s['monthly'])}%（年に直すと {_num(s['yearly'], 1)}%・複利の年率 "
            f"{_num(s['cagr'], 1)}%）・いちばん悪い月 {_num(s['worst_month'])}%・いちばん深い落ち込み {_num(s['max_dd'], 2, False)}pt")


def part_line(name: str, p: Dict) -> str:
    return (f"{name} {_num(p['mean'])}pt（標準誤差 月を単位 {_num(p['se_month'], 2, False)}・引き直し {_num(p['se_boot'], 2, False)}"
            f" → {_num(p['se'], 2, False)}・差 ÷ 標準誤差 {_num(p['z'])}・正の期間 {p['ups']}/{p['n_periods']}）")


def report_form(r: Dict, a_only: bool = False) -> None:
    log(f"\n  ● {r['ja']}" + ("【判定】" if r["form"] == JUDGED_FORM else "（参考）"))
    log(f"    規則を満たす行 {r['rows']:,}件（行のある日 {r['pick_days']:,}日）→ その日の上位だけ {r['picks']:,}件")
    if a_only:
        s = r["base"]
        cap = f"・月の上限で見送り {s['capped']:,}" if s["capped"] else ""
        log(f"    今の売り方: 買えた {s['n']:,}件（枠が満杯で見送り {s['full']:,}{cap}）・枠をふさいだ日数 {s['cycle']:.1f}日・"
            f"稼働率 {s['util']:.0f}%・指値に届いた {s['hit']:.0f}%")
        return
    log(side_line("今の売り方", r["base"]))
    for key, e in r["exits"].items():
        log(f"    ○ {e['ja']}" + ("【主】" if key == MAIN_EXIT else "（参考）"))
        log(side_line("  早く売る", e["alt"]))
        p = e["parts"]
        log("      月の損益の差（早く売る − 今の売り方）: " + part_line("合計", p["total"]))
        log("        内訳: " + part_line("取引ごとの分", p["trade"]))
        log("              " + part_line("回転の分", p["turn"]))
        log(f"        両方で買えた {e['both']:,}件（うち早く売った {e['changed']:,}件・売った損益 {_num(e['changed_alt_mean'])}%・待った損益 "
            f"{_num(e['changed_base_mean'])}%・その「売る − 待つ」の平均 {_num(e['changed_mean'])}pt・待てば指値に届いた "
            f"{_num(e['changed_hit'], 0, False)}%・早く空いた日数の平均 {_num(e['changed_days'], 1, False)}日）・早く売る側だけが買えた {e['only_alt']:,}件"
            f"（平均 {_num(e['only_alt_mean'])}%）・今の売り方の側だけが買えた {e['only_base']:,}件（平均 {_num(e['only_base_mean'])}%）")
        t = e["est_turn"]
        log(f"        参考（回転の分の見積もり = 早く売る側だけが買えた件数 × 今の売り方では買えなかった候補の平均 − 今の売り方の側だけが"
            f"買えた件数 × 早く売る側では買えなかった候補の平均）: {_num(t['mean'])}pt（標準誤差 {_num(t['se'], 2, False)}）")
        log(f"          今の売り方では買えなかった候補 {t['skip_n']:,}件の平均: 今の売り方 {_num(t['skip_mean_base'])}%・早く売る "
            f"{_num(t['skip_mean_alt'])}%（その日の上位の候補の全部では 今の売り方 {_num(t['pick_mean_base'])}%・早く売る "
            f"{_num(t['pick_mean_alt'])}%）")
        log("        半年ごとの合計の差: " + " / ".join(f"{k} {_num(v)}" for k, v in p["total"]["periods"].items()))
        log("        参考（手数料・すべりを 1往復あたり引いたときの合計の差）: "
            + " / ".join(f"{c}% で {_num(v)}pt" for c, v in e["costs"].items()))


def report(res: Dict) -> None:
    d = res["decided"]
    log(f"\n■ 1. 枠の模擬（暦 {d['n_days']:,}営業日・{d['n_months']}か月。差は「早く売る − 今の売り方」。月の損益は資金全体の %）")
    for r in res["forms"].values():
        report_form(r)
    log("\n■ 2. 目安: 枠がいつも埋まるとしたときの月の損益（1枠・1日あたりの損益 × 21。対象の全部の取引で）")
    for name, by_exit in res["full"].items():
        for key, f in by_exit.items():
            if not f["n"]:
                continue
            ja = next(ex.ja for ex in EXITS if ex.key == key)
            log(f"  {name}（{f['n']:,}件）・{ja}: 今の売り方 {_num(f['base'])}%（1取引 {_num(f['mean_base'])}%・{f['cycle_base']:.1f}日）→ "
                f"早く売る {_num(f['alt'])}%（1取引 {_num(f['mean_alt'])}%・{f['cycle_alt']:.1f}日・早く売った {f['early']:,}件）・"
                f"差 {_num(f['diff'])}pt（標準誤差 {_num(f['se'], 2, False)}）")
    v = res["verdict"]
    e = res["forms"][d["judged_form"]]["exits"][d["main_exit"]]
    p = e["parts"]
    log("\n■ 判定（" + next(f.ja for f in FORMS if f.key == d["judged_form"]) + "・"
        + next(ex.ja for ex in EXITS if ex.key == d["main_exit"]) + "）")
    log(f"  資金全体の月の損益の差（早く売る − 今の売り方）: {_num(p['total']['mean'])}pt（標準誤差 {_num(p['total']['se'], 2, False)}・"
        f"線は標準誤差の {d['z']:g}倍 = ±{d['z'] * p['total']['se']:.2f}pt）→ 「{v['total']}」")
    log(f"  内訳（判定ではない）: 取引ごとの分 {_num(p['trade']['mean'])}pt（標準誤差 {_num(p['trade']['se'], 2, False)}）→ 「{v['trade']}」・"
        f"回転の分 {_num(p['turn']['mean'])}pt（標準誤差 {_num(p['turn']['se'], 2, False)}）→ 「{v['turn']}」")
    log(f"  回転の分の見積もり（参考。大きい・小さいの線は置かない）: {_num(e['est_turn']['mean'])}pt（標準誤差 "
        f"{_num(e['est_turn']['se'], 2, False)}）")
    log(f"  年に直すと（× 12）: 差 {_num(p['total']['mean'] * 12, 1)}pt（標準誤差 {_num(p['total']['se'] * 12, 1, False)}）")


# --------------------------------------------------------------------------- 物差しの確かめ（作りものの世界）

#: 作りものの世界の、買う日の並び（静かな時期と、候補が続けて出る時期を行き来する）。数は、実データの件数と日の並びだけを見て
#: 合わせた（成績は見ていない）: p_on・p_off = 時期の入れ替わりの確率（1日あたり）、hot・cold = 候補のある日の割合、
#: two_hot・two_cold = 候補のある日のうち 2件ある日の割合。STREAM = 本番の買い方（3本とも 95 以上）の並びに近いもの、
#: STREAM_NEAR = 85 以上まで買う形の並びに近いもの
STREAM = {"p_on": 0.010, "p_off": 0.045, "hot": 0.62, "cold": 0.045, "two_hot": 0.45, "two_cold": 0.12}
STREAM_NEAR = {"p_on": 0.035, "p_off": 0.035, "hot": 0.80, "cold": 0.12, "two_hot": 0.62, "two_cold": 0.30}
#: 作りものの世界の値動き（実験137・138 の作りものの世界と同じ形）。向き（lam・sd_lam）と値動きの大きさ（mu_eta）は、記録に
#: ある「今の売り方」の数（実験135 の 108-0: 通った行の平均・+10% に届いた割合・−10% 以下の割合）に近づくように置いた
WORLD = dict(E7.WORLD)
WORLD_NU = E8.WORLD_NU
WORLD_KAPPA = E8.WORLD_KAPPA
WORLD_LAM = -0.07
WORLD_SD_LAM = 0.25
WORLD_MU_ETA = 0.60


def synth_stream(rng: np.random.Generator, n_days: int, p_on: float, p_off: float, hot: float, cold: float, two_hot: float,
                 two_cold: float) -> Tuple[np.ndarray, np.ndarray]:
    """買う日の並び（選定日の番号と、その日の中の順位）。"""
    u = rng.random((n_days, 3))
    state = bool(rng.random() < p_on / (p_on + p_off))
    day: List[int] = []
    rank: List[int] = []
    for t in range(n_days):
        state = (u[t, 0] >= p_off) if state else (u[t, 0] < p_on)
        if u[t, 1] < (hot if state else cold):
            k = 2 if u[t, 2] < (two_hot if state else two_cold) else 1
            day.extend([t] * k)
            rank.extend(range(1, k + 1))
    return np.asarray(day, dtype=np.int64), np.asarray(rank, dtype=np.int64)


def synth_book(seed: int, months: int = 40, nu: float = WORLD_NU, kappa: float = WORLD_KAPPA, gap: float = 0.3,
               lam: float = WORLD_LAM, sd_lam: float = WORLD_SD_LAM, early: float = 0.0, early_days: int = 5,
               revert: float = 0.0, mkt: float = 0.008, mu_eta: float = WORLD_MU_ETA,
               sd_eta: float = WORLD["sd_eta"], sd_log_s: float = WORLD["sd_log_s"], beta: float = E7.WORLD_BETA,
               stream: Optional[Dict] = None) -> Book:
    """
    型の分かっている作りものの候補の表。買う日の並びは synth_stream。選定日の終値から j 本目の日足（終値の対数の差）は
      r_j = ŝ × (λ_i + early × [j ≤ early_days] − revert × (それまでの足の平均の、λ からの出っぱり)) + mkt × （その日の市場の動き）
            + ŝ × e^{η_i} × d_j × （標準の t_ν）
    市場の動きは暦の日ごとに1つ（同じ日に持っている取引は一緒に動く）。高値は前日と当日の終値をつなぐ道の高値（伸びの倍率 kappa）、
    寄りは前日の終値から、その日の値動きの gap 倍だけ進んだところ。early > 0 なら買ってすぐの early_days 日だけ上に寄る
    （買ってすぐが伸びる世界）。revert > 0 なら上がった後は下がりやすい。
    """
    rng = np.random.default_rng(seed)
    n_days = months * MONTH_DAYS
    day, rank = synth_stream(rng, n_days, **(stream or STREAM))
    n = len(day)
    s = np.maximum(np.exp(np.log(WORLD["s_median"]) + sd_log_s * rng.standard_normal(n)), E8.SCALE_FLOOR)
    ls = np.log(s)
    eta = mu_eta + beta * (ls - (ls.mean() if n else 0.0)) + sd_eta * rng.standard_normal(n)
    lam_i = lam + sd_lam * rng.standard_normal(n)
    d = E7.world_shape(HOLD)
    z = rng.standard_normal((n, HOLD))
    w = np.ones((n, HOLD)) if np.isinf(nu) else rng.chisquare(nu, size=(n, HOLD)) / nu
    sd = s[:, None] * np.exp(eta)[:, None] * d[None, :] / np.sqrt(w)
    market = mkt * rng.standard_normal(n_days + HOLD + 2)
    common = market[day[:, None] + np.arange(1, HOLD + 1)[None, :]] if n else np.zeros((0, HOLD))
    drift = np.where(np.arange(1, HOLD + 1) <= early_days, early, 0.0)
    r = np.empty((n, HOLD))
    for j in range(HOLD):
        past = (r[:, :j].mean(axis=1) / s - lam_i) if j and revert else 0.0
        r[:, j] = s * (lam_i + drift[j] - revert * past) + common[:, j] + sd[:, j] * z[:, j]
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
    keys = pd.DataFrame({"Code": [f"S{i % 700:04d}" for i in range(n)],
                         "Date": pd.Timestamp("2000-01-03") + pd.to_timedelta(day, unit="D"), "_row": np.arange(n)})
    P = E131.Paths(keys, np.column_stack([pad, Oo]), np.column_stack([pad, Hh]),
                   np.column_stack([pad, np.minimum(Oo, C[:, 1:]) * 0.999]), np.column_stack([pad, C[:, 1:]]),
                   np.full((n, width), 1000.0), np.ones((n, HOLD + 1)), np.full(n, 1000.0), np.full(n, 2.0),
                   pd.Timestamp("2000-01-03") + pd.to_timedelta(day + HOLD, unit="D"))
    t = E135.outcome_table(P)
    gain = (P.C[:, PRE + 1:PRE + HOLD] / P.entry[:, None] - 1.0) * 100.0
    month_of_day = np.arange(n_days) // MONTH_DAYS
    period = np.array([f"P{m // 6 + 1}" for m in range(months)], dtype=object)
    return Book(day=day, pmin=99.0 - rank.astype(float), score=np.zeros(n), live=np.ones(n, dtype=bool), R=t["R"],
                hit_day=t["hit_day"], gain=gain, month_of_day=month_of_day, period_of_month=period)


#: 物差しの確かめに使う世界（鍵, 名前, synth_book に渡す数）。買い方の形の違いは「買う日の並びの混み具合」で表す
#: （どの世界でも、その日の上位2件・同時に3銘柄で回す）。null = 差がほぼ無い世界（「上がる」と出る割合の線を当てる）
WORLDS: Tuple[Tuple[str, str, Dict], ...] = (
    ("null", "差がほぼ無い世界（値動きに向きが無い）", {"lam": -0.02, "sd_lam": 0.0}),
    ("real", "本番の買い方の記録に近い世界", {}),
    ("early", "買ってすぐが伸びる世界", {"early": 0.35, "lam": -0.16}),
    ("revert", "上がった後は下がりやすい世界", {"revert": 0.3}),
    ("momentum", "上がった後も上がりやすい世界（待つほうが良い）", {"revert": -0.3}),
    ("early_big", "買ってすぐが大きく伸びる世界（大きな差）", {"early": 1.0, "lam": -0.33}),
    ("dense", "85 以上まで買う形に近い世界（候補が多い）", {"stream": STREAM_NEAR, "lam": -0.04}),
    ("dense_revert", "85 以上まで買う形に近く、上がった後は大きく下がる世界", {"stream": STREAM_NEAR, "lam": -0.04, "revert": 1.0}),
)


def brief(res: Dict, form: str = JUDGED_FORM, ex: str = MAIN_EXIT) -> Dict:
    """1回ぶんの要約（物差しの確かめで数える）。"""
    r = res["forms"][form]
    e = r["exits"][ex]
    out = {"picks": r["picks"], "n_base": r["base"]["n"], "full_base": r["base"]["full"], "util_base": r["base"]["util"],
           "mean_base": r["base"]["mean"], "hit_base": r["base"]["hit"], "monthly_base": r["base"]["monthly"],
           "n_alt": e["alt"]["n"], "pick_early": e["pick_early"], "changed": e["changed"], "only_alt": e["only_alt"],
           "only_base": e["only_base"]}
    for k, p in e["parts"].items():
        out.update({f"{k}_mean": p["mean"], f"{k}_se_month": p["se_month"], f"{k}_se_boot": p["se_boot"], f"{k}_ups": p["ups"]})
    out.update({"est_mean": e["est_turn"]["mean"], "est_se": e["est_turn"]["se"]})
    return out


def _world_one(job) -> Dict:
    seed, kw, reps = job
    B = synth_book(seed, **kw)
    form = FORMS[0]
    res = {"forms": {form.key: run_form(B, form, EXITS[:1], reps, seed)}}
    return brief(res, form.key)


def world_runs(kw: Dict, n: int, workers: int, seed: int, reps: int) -> List[Dict]:
    jobs = [(seed + r, kw, reps) for r in range(n)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_world_one, jobs, chunksize=4))
    return [_world_one(j) for j in jobs]


def same_as_simulate(B: Book, form: Form, dates: np.ndarray, days: Sequence) -> Tuple[int, int]:
    """枠の模擬（今の売り方）が live_track.simulate と同じ取引を買うか。返すのは（同じだった件数・候補の件数）。"""
    o = pick_order(B, form)
    base = plan_base(B)
    mine = slot_run(B.day[o], base.cycle[o], form.slots) == TAKEN
    d = np.asarray(dates)[o]
    rank = np.arange(len(o)) - np.maximum.accumulate(np.where(np.r_[True, d[1:] != d[:-1]], np.arange(len(o)), 0)) + 1
    picks = pd.DataFrame({"Date": d, "rank": rank, "status": np.where(B.hit_day[o] <= HOLD, LT.HIT, "満了"),
                          "hit_day": np.where(B.hit_day[o] <= HOLD, B.hit_day[o], np.nan)})
    theirs = (LT.simulate(picks, list(pd.DatetimeIndex(days)), slots=form.slots, hold=HOLD)["taken"] == LT.TAKEN).to_numpy()
    return int((mine == theirs).sum()), int(len(o))


def selfcheck(seeds: Sequence[int] = (1, 2, 3), note=log) -> bool:
    """部品の確かめ（作りものの候補の表。実データは読まない）。全部そろえば True。"""
    rows: List[Tuple[str, bool]] = []
    t0 = pd.Timestamp("2000-01-03")
    for seed in seeds:
        B = synth_book(seed)
        days = [t0 + pd.Timedelta(days=i) for i in range(B.n_days + HOLD + 2)]
        dates = np.array(days, dtype="datetime64[ns]")[B.day]
        for f in (FORMS[0], Form("s1", "", LINE, TOP_K, 1), Form("k1", "", LINE, 1, 2)):
            same, n = same_as_simulate(B, f, dates, days)
            rows.append((f"種 {seed}・枠 {f.slots}・上位 {f.top_k}: 枠の模擬が live_track.simulate と同じ取引を買う（{same}/{n}）", same == n))
        form = FORMS[0]
        o = pick_order(B, form)
        base = plan_base(B)
        month, day = B.month[o], B.day[o]
        sa = slot_run(day, base.cycle[o], form.slots)
        plans = [plan_exit(B, ex) for ex in EXITS]
        rows.append((f"種 {seed}: 早く売ると、枠が空くのは今の売り方より遅くならない",
                     all(bool((p.cycle <= base.cycle).all()) for p in plans)))
        seq = np.arange(B.n_months)[None, :]
        boot = boot_months(day, month, base, plans, o, form.slots, 0, B.month_len, seqs=seq)[0]
        r = run_form(B, form, EXITS, 0)
        for j, (ex, p) in enumerate(zip(EXITS, plans)):
            sb = slot_run(day, p.cycle[o], form.slots)
            d = split_diff(base, p, o, sa, sb, month, form.slots, B.n_months)
            e = r["exits"][ex.key]
            gap = abs(d["total"] - d["trade"] - d["turn"]).max()
            side = abs(d["total"].mean() - (e["alt"]["monthly"] - r["base"]["monthly"]))
            same = abs(boot[j] - np.array([d["total"].mean(), d["trade"].mean(), d["turn"].mean(), e["est_turn"]["mean"]])).max()
            rows.append((f"種 {seed}・{ex.key}: 合計 = 取引ごとの分 + 回転の分・合計 = 2つの売り方の月の損益の差・"
                         f"月をそのまま並べた引き直し = じかの数", max(gap, side, same) < 1e-9))
        never = Exit("never", "", (1e6, 2e6))
        e = run_form(B, form, (never,), 20, seed)["exits"]["never"]
        rows.append((f"種 {seed}: 場面の起きない帯では、差は全部 0",
                     e["changed"] == 0 and e["only_alt"] == 0 and e["only_base"] == 0
                     and all(abs(e["parts"][k]["mean"]) < 1e-12 and e["parts"][k]["se_boot"] < 1e-12 for k in e["parts"])))
        wide = run_form(B, Form("wide", "", LINE, TOP_K, 50), EXITS[:1], 20, seed)
        e = wide["exits"][MAIN_EXIT]
        rows.append((f"種 {seed}: 枠が十分にあれば全部買えて、回転の分は 0",
                     wide["base"]["n"] == wide["picks"] and e["only_alt"] == 0 and abs(e["parts"]["turn"]["mean"]) < 1e-12
                     and abs(e["est_turn"]["mean"]) < 1e-12))
        cap = Form("cap", "", LINE, TOP_K, SLOTS, 2)
        sc = slot_run(day, base.cycle[o], cap.slots, month, cap.cap)
        rows.append((f"種 {seed}: 月に2件までの形では、どの月も買うのは2件まで",
                     int(np.bincount(month[sc == TAKEN], minlength=B.n_months).max()) <= 2
                     and int((sc == TAKEN).sum() + (sc == FULL).sum() + (sc == CAPPED).sum()) == len(o)))
        zero = np.zeros(len(o))
        rows.append((f"種 {seed}: 損益が全部 0 なら、複利で回した資産は 1 のまま",
                     abs(equity_end(day, base.cycle[o], zero, sa == TAKEN, form.slots) - 1.0) < 1e-12))
    note("\n■ 部品の確かめ（作りものの候補の表）")
    for name, ok in rows:
        note(f"  {'○' if ok else '×'} {name}")
    good = all(ok for _, ok in rows)
    note(f"  → {'全部そろった' if good else 'そろわないものがある'}（{sum(ok for _, ok in rows)}/{len(rows)}）")
    return good


def _rates(m: np.ndarray, se: np.ndarray, z: float = Z) -> Tuple[float, float]:
    """差 m が、標準誤差 se の z 倍を超えて正・負になった割合（%）。"""
    return float((m > z * se).mean() * 100), float((m < -z * se).mean() * 100)


def ruler(n: int, workers: int, reps: int = RULER_BOOT, seed: int = RULER_SEED, worlds: Sequence = WORLDS, note=E._quiet) -> Dict:
    """
    物差しの確かめ（作りものの世界を n 回ずつ。実データは読まない）。世界ごとに、差の本当の値（n 回の平均）・世界ごとの
    散らばり・1回の中で出した標準誤差の平均・判定の出方を数える。
    """
    out: Dict = {"n": n, "reps": reps, "seed": seed, "z": Z, "worlds": {}}
    for i, (key, name, kw) in enumerate(worlds):
        runs = world_runs(kw, n, workers, seed + 100_000 * i, reps)
        g = lambda k: np.array([r[k] for r in runs], dtype=float)      # noqa: E731
        w: Dict = {"ja": name, "shape": {k: float(g(k).mean()) for k in (
            "picks", "n_base", "n_alt", "full_base", "util_base", "mean_base", "hit_base", "monthly_base", "changed", "only_alt",
            "only_base")}, "parts": {}}
        for k in ("total", "trade", "turn"):
            m, sm, sb = g(f"{k}_mean"), g(f"{k}_se_month"), g(f"{k}_se_boot")
            se = np.fmax(sm, sb)
            truth, sd = float(m.mean()), float(m.std(ddof=1))
            up, down = _rates(m, se)
            off_up, off_down = _rates(m - truth, se)
            w["parts"][k] = {"truth": truth, "truth_se": sd / np.sqrt(n), "sd": sd, "se_month": float(sm.mean()),
                             "se_boot": float(sb.mean()), "se": float(se.mean()), "ratio": float(se.mean() / sd) if sd > 0 else np.nan,
                             "off_up": off_up, "off_down": off_down, "up": up, "down": down}
        m, se = g("est_mean"), g("est_se")
        truth, sd = float(m.mean()), float(m.std(ddof=1))
        off_up, off_down = _rates(m - truth, se)
        w["est"] = {"mean": truth, "sd": sd, "se": float(se.mean()), "ratio": float(se.mean() / sd) if sd > 0 else np.nan,
                    "off_up": off_up, "off_down": off_down, "gap_sd": float((m - g("turn_mean")).std(ddof=1))}
        out["worlds"][key] = w
        note(f"{name}: 済")
    out["min_ratio"] = float(min(w["parts"]["total"]["ratio"] for w in out["worlds"].values()))
    out["pass_se"] = bool(out["min_ratio"] >= RULER_SE_RATIO)
    if "null" in out["worlds"]:
        out["false_up"] = out["worlds"]["null"]["parts"]["total"]["up"]
        out["pass_false_up"] = bool(out["false_up"] <= RULER_FALSE_UP)
    return out


def report_ruler(out: Dict) -> None:
    log(f"\n■ 物差しの確かめ（作りものの世界を {out['n']:,}回ずつ。その日の上位{TOP_K}件・同時に{SLOTS}銘柄。引き直しは {out['reps']:,}回）")
    names = {"total": "合計", "trade": "取引ごとの分", "turn": "回転の分"}
    for w in out["worlds"].values():
        h = w["shape"]
        log(f"\n  ● {w['ja']}")
        log(f"    世界の姿: その日の上位の候補 {h['picks']:.0f}件・買えた {h['n_base']:.0f} → {h['n_alt']:.0f}件・枠が満杯で見送り "
            f"{h['full_base']:.0f}件・稼働率 {h['util_base']:.0f}%・1取引の平均 {_num(h['mean_base'])}%・指値に届いた {h['hit_base']:.0f}%・"
            f"早く売った {h['changed']:.0f}件・早く売る側だけが買えた {h['only_alt']:.1f}件・今の売り方の側だけが買えた {h['only_base']:.1f}件")
        for k, p in w["parts"].items():
            log(f"    {names[k]}: 本当の値 {_num(p['truth'], 3)}pt（±{p['truth_se']:.3f}）・世界ごとの散らばり {p['sd']:.3f}・標準誤差の平均 "
                f"月を単位 {p['se_month']:.3f} / 引き直し {p['se_boot']:.3f} / 大きいほう {p['se']:.3f}（散らばりの {p['ratio']:.2f}倍）・"
                f"本当の値から {out['z']:g}倍を超えて外れた割合 上 {p['off_up']:.1f}% / 下 {p['off_down']:.1f}%・"
                f"判定の出方 上がる {p['up']:.1f}% / 下がる {p['down']:.1f}%")
        t = w["est"]
        log(f"    回転の分の見積もり: 平均 {_num(t['mean'], 3)}pt（じかの回転の分の本当の値 {_num(w['parts']['turn']['truth'], 3)}pt）・"
            f"世界ごとの散らばり {t['sd']:.3f}・標準誤差の平均 {t['se']:.3f}（散らばりの {t['ratio']:.2f}倍）・平均から {out['z']:g}倍を超えて"
            f"外れた割合 上 {t['off_up']:.1f}% / 下 {t['off_down']:.1f}%")
    log(f"\n  線: 標準誤差（大きいほう）の平均が、世界ごとの散らばりの {RULER_SE_RATIO:g}倍以上 → いちばん小さい世界で "
        f"{out['min_ratio']:.2f}倍 → {'○' if out['pass_se'] else '×'}")
    if "false_up" in out:
        log(f"  線: 差がほぼ無い世界で「上がる」と出る割合が {RULER_FALSE_UP:g}% 以下 → {out['false_up']:.1f}% → "
            f"{'○' if out['pass_false_up'] else '×'}")


# --------------------------------------------------------------------------- 実データ

def load_real(data_dir: str) -> Tuple[Book, Dict]:
    """実データの候補の表。期間と百分位は実験134・135・138 と同じ（make_context）。"""
    df = E134.load_candidates(data_dir)
    first = df["Date"].min() - pd.Timedelta(days=200)
    days = E135.market_days(data_dir, df["Date"].min() - pd.Timedelta(days=90))
    bars = LT.load_bars(data_dir, start=first, extra=("AdjL", "AdjVo"))
    df = E134.attach_outcomes(df, bars)
    P, pinfo = E131.build_paths(df[["Code", "Date"]], bars, E135.empty_topix())
    del bars
    ctx = E135.make_context(P, df, days)
    row = ctx["row"]
    same = int(np.isclose(df["ret"].to_numpy(dtype=float)[row], ctx["cur"], rtol=0, atol=1e-9).sum())
    if same != len(P):
        raise SystemExit("今の売り方の損益が live_track.forward と合わない")
    date = pd.to_datetime(P.keys["Date"])
    t = E134.day_numbers(date, days)
    live = ctx["period"] != ""
    t0, t1 = int(t[live].min()), int(t[live].max())
    cal = pd.DatetimeIndex(days[t0:t1 + 1])
    ym = (cal.year * 12 + cal.month).to_numpy()
    month_of_day = (ym - ym[0]).astype(np.int64)
    firsts = cal[np.r_[True, month_of_day[1:] != month_of_day[:-1]]]
    period_of_month = np.array([E134.period_of(x) for x in firsts], dtype=object)
    gain = (P.C[:, PRE + 1:PRE + HOLD] / P.entry[:, None] - 1.0) * 100.0
    B = Book(day=np.where(live, t - t0, -1).astype(np.int64), pmin=np.where(live, ctx["fmin"], np.nan),
             score=df[f"score_{E134.RULE[0]}"].to_numpy(dtype=float)[row], live=live, R=ctx["R"], hit_day=ctx["hit_day"],
             gain=gain, month_of_day=month_of_day, period_of_month=period_of_month)
    # 枠の模擬が live_track.simulate と同じ取引を買うこと（今の売り方・本番の買い方）
    sim_same, sim_n = same_as_simulate(B, FORMS[0], date.to_numpy(), days)
    info = {"paths": pinfo, "same_as_live_track": same, "first": str(cal[0].date()), "last": str(cal[-1].date()),
            "sim_same": sim_same, "sim_n": sim_n,
            "scenes": {name: {E8.zone_name(z): int(((scene_days(B, z) >= 1) & B.live & (B.pmin >= line)).sum())
                              for z in (ZONE,) + NEIGHBORS}
                       for name, line in ((E135.SET_PASS, LINE), (E135.SET_NEAR, NEAR), (E135.SET_ALL, -np.inf))}}
    if info["sim_same"] != info["sim_n"]:
        raise SystemExit("枠の模擬が live_track.simulate と合わない")
    return B, info


def report_counts(B: Book, info: Dict) -> Dict:
    """件数（今の売り方の側だけ。損益と、早く売る側の数は出さない）。"""
    p = info["paths"]
    log("\n■ 確かめ（件数。今の売り方の側だけ。損益と、早く売る側の数は出さない）")
    log(f"  候補（6本の out-of-fold がそろう行）{p['rows']:,}件 → 値動きがそろう取引 {p['ok']:,}件。模擬の暦 {info['first']} 〜 "
        f"{info['last']}（{B.n_days:,}営業日・{B.n_months}か月）・模擬に入れる行 {int(B.live.sum()):,}件")
    log(f"  今の売り方の損益が live_track.forward と一致 {info['same_as_live_track']:,} / {len(B):,}・"
        f"枠の模擬が live_track.simulate と同じ取引を買う {info['sim_same']:,} / {info['sim_n']:,}")
    for name, z in info["scenes"].items():
        log(f"  場面のある取引（{name}）: " + " / ".join(f"{k} {v:,}件" for k, v in z.items()))
    out = {}
    for f in FORMS:
        out[f.key] = run_form(B, f, a_only=True)
        report_form(out[f.key], a_only=True)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="実験139: +5〜8% で引けたら翌朝売る売り方を、枠の模擬で今の売り方と比べる")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--check-only", action="store_true", help="件数と確かめだけ（損益と、早く売る側の数は出さない）")
    ap.add_argument("--selfcheck", action="store_true", help="部品の確かめ（作りものの候補の表。実データは読まない）")
    ap.add_argument("--ruler", type=int, default=0, metavar="N", help="物差しの確かめ: 作りものの世界を N 回ずつ（実データは読まない）")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--boot", type=int, default=N_BOOT, help="月のブロックのブートストラップの回数")
    ap.add_argument("--out", default=None, help="集計の書き出し先（既定は data-dir の e139.json）")
    args = ap.parse_args(argv)
    out_path = args.out or os.path.join(args.data_dir, "e139.json")

    log("=" * 78)
    log("実験139 「+5〜8% で引けたら翌朝売る」と今の売り方を、同時に3銘柄までの枠の模擬で比べる（資金の回転まで入れる。検証だけ）")
    log("=" * 78)

    def write(res: Dict, suffix: str = "") -> None:
        path = os.path.splitext(out_path)[0] + suffix + ".json"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(E134._plain(res), fh, ensure_ascii=False, indent=1)
        stamp(f"集計を書いた: {path}")

    if args.selfcheck:
        return 0 if selfcheck() else 1
    if args.ruler:
        out = ruler(args.ruler, args.workers, note=stamp)
        report_ruler(out)
        write(out, "_ruler")
        return 0

    B, info = load_real(args.data_dir)
    stamp(f"候補 {len(B):,}件を読んだ")
    counts = report_counts(B, info)
    if args.check_only:
        log("\n  （確かめだけ。損益と、早く売る側の数は出していない）")
        return 0
    res = run(B, reps=args.boot, note=stamp, workers=args.workers)
    res["info"] = info
    res["counts"] = {k: {kk: vv for kk, vv in v.items() if kk != "exits"} for k, v in counts.items()}
    report(res)
    write(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
