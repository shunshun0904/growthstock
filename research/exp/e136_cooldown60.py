#!/usr/bin/env python3
"""
実験136: 新しいブレイクの間隔（BREAKOUT_COOLDOWN。直前の78週高値の更新から何営業日あいた日を数えるか）を 20 → 60 営業日に
すると、ラベルの比率・+10% の LightGBM（探索し直し）・選ぶ銘柄の実収益がどう変わるか。検証だけ。本番は変えない。

運用者の問い（2026-12-08）「ブレイク判定で、間隔の条件をいま20営業日に設定してますが、1決算分ということで、60営業日にすると
どうなるかみたいです。ねらいとしては、ただのじわじわあげる長期上昇トレンドではなくカップウィズハンドル型の業績改善型のブレイクを
検知したいからです。ラベルの比率がまずどう変わるか確認したいです」。ラベルの比率を見たあとの運用者の選択（同日、AskUserQuestion）:
「60日版でモデル比較」「実験として残す」、続けて「lgbmのみでいいですが、ハイパーパラメータのチューニングから実施してほしいです」、
判定は「実験90と同じ」（docs/MODEL_ADOPTION_RULES.md §109）。
番号: はじめ実験135（e135_cooldown60.py・§106）として書き、公開側の実験135 と衝突したので 136 に振り直した（§109 の注記）。

母集団（どちらも78週高値の更新日。列・ラベルの定義は同じ）
  D20  いまの本番: 直前20営業日に更新が無い日（BREAKOUT_COOLDOWN = 20）
  D60  直前60営業日に更新が無い日 = D20 のうち base_length（直前の更新からの営業日数）が 60 を超える行と、前の更新がデータに無い行
       （base_length が欠測）。間隔60 の日は間隔20 の日でもあり、後の絞り込みはどれも行ごとなので、build_dataset を
       BREAKOUT_COOLDOWN = 60 で作り直した表と同じ行・同じ値になる（2026-12-08 に手元で確かめた: 13,608行・373列・ラベルが
       すべて一致。tests/test_dataset.py の test_longer_cooldown_is_a_subset）。Run Experiment は既定（20）の表しか作らないので、
       ここで base_length から導く（どの行も base_length が 20 を超えるか欠測、でなければ止める）

腕（LightGBM だけ。どの腕も D20 の同じ窓・同じテストの行を予測し、学習の行とパラメータだけが違う）
  A  D20 で探索・D20 の行で学習（いまの本番の作り）
  B  D60 で探索し直し・D60 の行で学習 → 間隔を60にしたときに週次の再学習がやること（運用者の指示「チューニングから」）
  C  D60 の行で学習・A のパラメータ → 母集団を変えたことそのものの効果
  P  対照: D20 から、暦月ごとに D60 と同じ件数を無作為に抜いた行で学習（種 SUBSET_SEED）・A のパラメータ
     → 「学習の行が減っただけ」の幅。§7 の「対照 P の改善を上回る」に使う（D60 の割合が年で違うので月ごとにそろえる）
  探索は本番の週次と同じ関数・条件（tuning.tune・50試行 × 5分割・year_cap_date・PR-AUC・木200本固定・直近12か月の手前まで）。
  A も同じ期間・同じ条件で探索し直す（実験90 と同じ。本番の lgbm_params.json とは探索の日がずれるため。違いは表に出す）。

ラベル: 本番の +10%（label_specs.for_model("lgbm")。fixed_return_v1）。+15% は ■1 の比率にだけ出す（参考）。
窓: 本番と同じ作り（36/6/6か月・エンバーゴ20営業日）を 0/2/4か月ずらした3通り × 種 42・7・123 の平均。
行: モデルの比較（■3〜5・8）は D60 の行（両方の母集団にある行 = 実験90 の「共通の行」）で行う。規則の成績（■6）は各腕の自分の
  母集団で測る（A・P は D20、B・C は D60。間隔を変えれば候補そのものが変わるので）。

判定（回す前に決めた。運用者の選択 2026-12-08「実験90と同じ」）
  (i)  モデル: docs/MODEL_ADOPTION_RULES.md §7 を D60 の行で当てる。窓ごとの PR-AUC の差 C−A の平均が正・対照 P−A の平均を
       上回る・C が上の窓が過半（n//2 + 1 以上）→ 「D60 の行で学習するほうが、D60 の候補の順位付けが良い」。
       lgbm の1票（木3本の「2つ以上」は使えないので、lgbm が §7 を満たすかを出す。実験90 で lgbm だけにしたときと同じ）
  (ii) 規則: 各腕の自分の母集団で、前向きの百分位（テスト窓より前の窓の out-of-fold の分布。実験88 と同じ）が95以上の行の、
       +10% の指値・届かなければ20営業日目の終値（tp10c）の1取引の平均。B − A の窓ごとの差の平均が正で B が上の窓が過半、
       かつ B の月あたりの規則の行が A の半分以上 → 「間隔を60にすると、選ぶ銘柄の成績が良くなる」。
       規則は画面の「3本すべて95以上」を lgbm の1本で代える（実験90 と同じ）。百分位・規則は本番と同じ作りの out-of-fold
       （ずらし0・種42）で測る（実験90 と同じ）。3通りのずらし（種3つの平均）で同じことをした差は参考に並べる
  (iii) 軽い代わり: A の規則の行のうち D60 の行（= 学習はそのまま、規則に「直前60営業日に更新が無い」を足す）の成績が B と
       同等以上（1取引の平均の差が B の SE の範囲）なら、探索し直して学習し直すより、規則の条件を足すほうが軽い
  (i) と (ii) の両方を満たせば間隔の変更を運用者に出す。片方だけ・どちらも満たさないときは、結果を見せて運用者が決める
  （(iii) が立てば規則の条件だけを出す）。手数料・税・すべりは含まない。

出すもの（公開ログには件数・割合・日付・精度だけ。銘柄・値は出さない）
  0. 確かめ  1. ラベルの比率（全体・差の区間・年別・base_length の帯・実収益・1日あたりの候補数・業績と決算）
  2. 探索の CV  3. 本番と同じ作りの out-of-fold（D60 の行）  4. 窓ごとの差  5. §7  6. 規則の成績  7. 判定のまとめ
  8. 窓ごとの値

    exp=e136_cooldown60.py                    （1回で終わる見込み。止まったら同じ引数でもう1回 = 続きから）
ラベルの比率だけ: exp=e136_cooldown60.py args="--dry"
試運転:           exp=e136_cooldown60.py args="--tag e136smoke --n-trials 2 --shifts 0 --seeds 42"

探索・out-of-fold は research/_data/oof/<tag>_* に置き（Run Experiment が actions/cache で引き継ぐ）、同じデータ・同じ
パラメータなら次の回はそれを読む。--budget-min（既定 290分）を過ぎたら新しい計算を始めずに、そろった分だけ報告する。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as B  # noqa: E402
import features as F  # noqa: E402
import lab  # noqa: E402
import label_specs as LS  # noqa: E402
import live_track as LT  # noqa: E402
import train_model as T  # noqa: E402
import tuning  # noqa: E402
import e41_stop_loss as E41  # noqa: E402
import e79_model_clusters as E79  # noqa: E402
import e82_and_rule_variants as E82  # noqa: E402
import e83_tp10_rule as E83  # noqa: E402
import e90_close_breakout as E90  # noqa: E402
from e25_auc_noise import average, metrics  # noqa: E402
from e68_edinet_ab import judge7, keys_of, on_rows, pair, params_hash, short  # noqa: E402

OOF_DIR = os.path.join(lab.DATA_DIR, "oof")
ALGO = "lgbm"
SEEDS = (42, 7, 123)
SHIFTS = (0, 2, 4)
#: 本番と同じ作りの out-of-fold（規則の成績・■3）の種（実験90 と同じ）
PROD_SEED = 42
#: 探索（本番の週次と同じ: research/run_tuning.py --n-trials 50 --cv year_cap_date --n-splits 5）
N_TRIALS = 50
N_SPLITS = 5
CV_SCHEME = tuning.PRODUCTION_CV
CV_OBJECTIVE = tuning.PRODUCTION_OBJECTIVE
#: 比べる土台。回した時点の既定（373列）を名前で固定する
BASE_PRESET = "all_plus_prog_listing_vol_book_shape_dd_recent_tx_financial"
#: いまの本番の間隔と、比べる間隔（営業日。運用者の問い「1決算分ということで、60営業日」）
NOW_GAP = 20
NEW_GAP = 60
POPS = ("D20", "D60")
ARMS = ("A", "B", "C", "P")
POP_OF = {"A": "D20", "B": "D60", "C": "D60", "P": "D20"}
PARAMS_OF = {"A": "A", "B": "B", "C": "A", "P": "A"}
LABELS = {"A": "A いまの母集団（D20）・D20 で探索", "B": "B 間隔60（D60）・D60 で探索し直し",
          "C": "C 間隔60（D60）・A のパラメータ",
          "P": "P 対照（D20 から D60 と同じ件数を月ごとに無作為に抜いて学習・予測は D20 の全行）・A のパラメータ"}
PAIRS = (("A", "C"), ("A", "P"), ("P", "C"), ("A", "B"), ("C", "B"))
#: 対照の無作為の抜き方の種（結果を見る前に決めた）
SUBSET_SEED = 20261208
MIN_WINDOW_ROWS = E90.MIN_WINDOW_ROWS
#: 規則（画面と同じ線・出口）: 前向きの百分位が RULE_LINE 以上。+TP% の指値・届かなければ20営業日目の終値
RULE_LINE = LT.AGREE_PCT
TP = LT.TAKE_PROFIT
#: 窓ごとの差に要る規則の行の数（実験80・82・90 と同じ）
MIN_GROUP = E82.MIN_GROUP
#: (iii) の「同等」: 1取引の平均の差が B の SE 何倍まで（実験90 と同じ）
EQUIV_SE = 1.0
#: ■1 の差の区間（ブロック・ブートストラップ）の回数
BOOT = 2000
#: base_length の帯（■1）。右端を含む
BAND_EDGES = (NOW_GAP, 40, NEW_GAP, 90, 120, 250, B.HIGH_WINDOW, 10 ** 9)
BAND_NAMES = ("21〜40", "41〜60", "61〜90", "91〜120", "121〜250", f"251〜{B.HIGH_WINDOW}", f"{B.HIGH_WINDOW + 1}〜")
NO_BASE = "前の更新なし"
TAG = "e136"
DEADLINE: float | None = None
TIMED_OUT = False


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def path(name: str) -> str:
    return os.path.join(OOF_DIR, f"{TAG}_{name}")


def time_left() -> bool:
    global TIMED_OUT
    if DEADLINE is None or time.time() < DEADLINE:
        return True
    if not TIMED_OUT:
        TIMED_OUT = True
        log("[time] --budget-min を過ぎたので、新しい計算は始めない（保存済みの分だけで報告。続きは次の回）")
    return False


# --------------------------------------------------------------------------- #
# 母集団
# --------------------------------------------------------------------------- #
def gap_mask(df: pd.DataFrame, gap: int = NEW_GAP) -> np.ndarray:
    """直前 gap 営業日に78週高値の更新が無い行（base_length > gap か、前の更新がデータに無い = 欠測）。"""
    bl = pd.to_numeric(df["base_length"], errors="coerce")
    return (bl.isna() | (bl > gap)).to_numpy()


def check_population(df: pd.DataFrame) -> dict:
    """D20 から D60 を導けるか: 既定の間隔が 20 で、どの行も base_length が 20 を超えるか欠測。崩れていれば止める。"""
    if B.BREAKOUT_COOLDOWN != NOW_GAP:
        raise SystemExit(f"build_dataset の間隔が {B.BREAKOUT_COOLDOWN}（{NOW_GAP} のはず。SWEEP_BREAKOUT_COOLDOWN が入っている？）")
    bl = pd.to_numeric(df["base_length"], errors="coerce")
    bad = int((bl <= NOW_GAP).sum())
    out = {"cooldown": int(B.BREAKOUT_COOLDOWN), "rows": int(len(df)), "base_missing": int(bl.isna().sum()),
           "base_le_gap": bad, "base_min": float(bl.min()) if bl.notna().any() else None,
           "d60": int(gap_mask(df).sum())}
    print(f"  確かめ: 間隔 {out['cooldown']}営業日の表 {out['rows']:,}行のうち base_length が {NOW_GAP} 以下の行 {bad:,}"
          f"（0 のはず。最小 {out['base_min']}）・欠測（前の更新がデータに無い）{out['base_missing']:,} → D60 {out['d60']:,}行")
    if bad:
        raise SystemExit("base_length が間隔以下の行がある（base_length か間隔の作りが変わった。D60 を導けない）")
    return out


def placebo_mask(df: pd.DataFrame, m60, seed: int = SUBSET_SEED) -> np.ndarray:
    """対照 P の学習の行: D20 から、暦月ごとに D60 と同じ件数を無作為に（種を固定）。窓ごとの学習の行数が C とほぼそろう。"""
    d = pd.to_datetime(df["Date"])
    ym = (d.dt.year * 12 + d.dt.month - 1).to_numpy()
    m60 = np.asarray(m60, dtype=bool)
    rng = np.random.default_rng(seed)
    out = np.zeros(len(df), dtype=bool)
    for m in np.unique(ym):
        idx = np.flatnonzero(ym == m)
        k = int(m60[idx].sum())
        if k:
            out[rng.choice(idx, size=k, replace=False)] = True
    return out


def check_label(df: pd.DataFrame) -> dict:
    """データセットの label が本番の +10% の定義（label_specs）と全行一致するか。違えば止める。"""
    want = LS.labels(df, "lgbm")
    have = pd.to_numeric(df["label"], errors="coerce")
    same = (want.isna() & have.isna()) | (want.notna() & have.eq(want))
    out = {"rows": int(len(df)), "same": int(same.sum()), "defined": int(want.notna().sum())}
    print(f"  確かめ: データセットの label と本番の +10% の定義の一致 {out['same']:,} / {out['rows']:,}行"
          f"（決まる行 {out['defined']:,}）")
    if out["same"] != out["rows"]:
        raise SystemExit("データセットの label が本番の +10% の定義と合わない")
    return out


def data_key(df: pd.DataFrame) -> str:
    """out-of-fold を読み直してよいかの指紋（行・日付・ラベル・base_length）。"""
    h = hashlib.sha1()
    h.update(pd.util.hash_pandas_object(df[["Code", "Date"]], index=False).to_numpy().tobytes())
    h.update(np.nan_to_num(pd.to_numeric(df["label"], errors="coerce").to_numpy(dtype=float), nan=-1).tobytes())
    h.update(np.nan_to_num(pd.to_numeric(df["base_length"], errors="coerce").to_numpy(dtype=float), nan=-1).tobytes())
    return h.hexdigest()[:8]


def mask_tag(m) -> str:
    """学習の行の印の指紋（ファイル名に入れる）。None は全行。"""
    if m is None:
        return "all"
    return hashlib.sha1(np.packbits(np.asarray(m, dtype=bool)).tobytes()).hexdigest()[:8]


def prepare(cols: list):
    """lab.frame に出口（+10% の指値）を付けた表・確かめの記録・日足。"""
    t0 = time.time()
    df = lab.frame(rebuild=True)
    df["Date"] = pd.to_datetime(df["Date"]).astype("datetime64[ns]")
    df["Code"] = df["Code"].astype(str)
    miss = [c for c in cols + ["ret_o1_20", "ret_o1_40", "ret_o1_60", "label", "base_length"] if c not in df.columns]
    if miss:
        raise SystemExit(f"表に無い列: {miss[:8]}")
    df = df.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)
    log(f"[data] lab.frame {len(df):,}行 × {df.shape[1]}列 / {time.time()-t0:.0f}秒")
    print("\n■ 0. 確かめ")
    checks = {"label": check_label(df), "population": check_population(df)}
    t0 = time.time()
    bars = LT.load_bars(lab.DATA_DIR, start=df["Date"].min() - pd.Timedelta(days=10))
    bars["Date"] = bars["Date"].astype("datetime64[ns]")
    ex, chk = E83.attach_exits(df[["Code", "Date", "ret_o1_20"]], bars, targets=(TP,))
    if len(ex) != len(df) or not (ex["Code"].to_numpy() == df["Code"].to_numpy()).all():
        raise SystemExit("出口の突き合わせで行の並びが変わった")
    k = E83.tp_key(TP)
    exit_ok = chk["hold5_match"] == chk["hold5_both"] and chk["order_violations"] == 0
    df["hit10"] = ex[f"hit{k}"].to_numpy(dtype=float) if exit_ok else np.nan
    df["tp10c"] = pd.to_numeric(ex[f"tp{k}c"], errors="coerce").to_numpy(dtype=float) if exit_ok else np.nan
    checks["exits"] = {**chk, "ok": bool(exit_ok)}
    print(f"  確かめ: 出口の5日平均と ret_o1_20 の一致 {chk['hold5_match']:,} / {chk['hold5_both']:,}行 → "
          f"{'一致' if exit_ok else '合わない（■1 の +10% の出口は出さない）'}（{time.time()-t0:.0f}秒）")
    yr = df["Date"].dt.year
    stamp = {"rows": int(len(df)), "date_min": str(df["Date"].min().date()), "date_max": str(df["Date"].max().date()),
             "rows_by_year": {str(y): int((yr == y).sum()) for y in sorted(yr.unique())}, "checks": checks,
             "key": data_key(df)}
    return df, stamp, bars


# --------------------------------------------------------------------------- #
# ■1 ラベルの比率
# --------------------------------------------------------------------------- #
def rate(v) -> float:
    """欠測を除いた平均 × 100。"""
    s = pd.to_numeric(pd.Series(np.asarray(v, dtype=float)), errors="coerce").dropna()
    return float(s.mean() * 100) if len(s) else float("nan")


def block_diff(v, keep, blocks, n: int = BOOT, seed: int = 0) -> dict:
    """
    D60 の平均 − D20 だけの行の平均、D60 − D20 の平均を、ブロック（同じ日・同じ月の行をまとめる）単位の再抽出で。
    同じ日の銘柄は地合いを共有するので、行単位の再抽出では区間が狭く出すぎる（lab._block_ci と同じ考え方）。
    v の欠測は数えない。単位は v のまま。
    """
    v = np.asarray(v, dtype=float)
    keep = np.asarray(keep, dtype=bool)
    ok = np.isfinite(v)
    codes, uniq = pd.factorize(pd.Series(np.asarray(blocks)), sort=True)
    nb = len(uniq)
    x = np.where(ok, v, 0.0)
    s_k = np.bincount(codes, weights=np.where(keep & ok, x, 0.0), minlength=nb)
    c_k = np.bincount(codes, weights=(keep & ok).astype(float), minlength=nb)
    s_d = np.bincount(codes, weights=np.where(~keep & ok, x, 0.0), minlength=nb)
    c_d = np.bincount(codes, weights=(~keep & ok).astype(float), minlength=nb)

    def est(w):
        with np.errstate(invalid="ignore", divide="ignore"):
            k = (w * s_k).sum() / (w * c_k).sum()
            d = (w * s_d).sum() / (w * c_d).sum()
            a = (w * (s_k + s_d)).sum() / (w * (c_k + c_d)).sum()
        return k - d, k - a

    pt = est(np.ones(nb))
    rng = np.random.default_rng(seed)
    draws = np.array([est(np.bincount(rng.integers(0, nb, nb), minlength=nb)) for _ in range(int(n))])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return {"keep_minus_drop": float(pt[0]), "ci_drop": [float(lo[0]), float(hi[0])],
            "keep_minus_all": float(pt[1]), "ci_all": [float(lo[1]), float(hi[1])], "blocks": int(nb)}


def band_of(df: pd.DataFrame) -> pd.Series:
    bl = pd.to_numeric(df["base_length"], errors="coerce")
    band = pd.cut(bl, list(BAND_EDGES), labels=list(BAND_NAMES), right=True)
    return band.cat.add_categories([NO_BASE]).fillna(NO_BASE).astype(str)


def label_tables(df: pd.DataFrame, m60, bar_days, boot: int = BOOT) -> dict:
    """■1。D20・D60・D20 だけの行の件数・正例率・実収益・候補数・業績の形。件数・割合だけを出す。"""
    keep = np.asarray(m60, dtype=bool)
    y10 = LS.labels(df, "lgbm").to_numpy(dtype=float)
    y15 = LS.labels(df, "lgbm_k15").to_numpy(dtype=float)
    groups = (("D20", np.ones(len(df), dtype=bool)), ("D60", keep), ("only20", ~keep))
    ja = {"D20": f"D20（いま。直前{NOW_GAP}営業日に更新なし）", "D60": f"D60（直前{NEW_GAP}営業日に更新なし）",
          "only20": f"D20 だけの行（直前の更新が{NOW_GAP + 1}〜{NEW_GAP}営業日前）"}
    out = {"groups": {}, "ci": {}, "by_year": {}, "bands": {}, "returns": {}, "per_day": {}, "earnings": {}}
    print(f"\n■ 1. ラベルの比率（{df['Date'].min().date()} 〜 {df['Date'].max().date()}。+10% = 本番のラベル、"
          "+15% = 参考（到達 +15%・終盤 +7.5%））")
    print(f"  {'':<46}{'件数':>8}{'割合':>8}{'+10%':>8}{'+15%':>8}")
    for g, m in groups:
        out["groups"][g] = {"rows": int(m.sum()), "share": float(m.mean()), "pos10": rate(y10[m]), "pos15": rate(y15[m])}
        print(f"  {LT._l(ja[g], 46)}{int(m.sum()):>8,}{m.mean()*100:>7.1f}%{rate(y10[m]):>7.2f}%{rate(y15[m]):>7.2f}%")

    d = df["Date"]
    blocks = {"日": d.to_numpy(), "月": d.dt.to_period("M").astype(str).to_numpy()}
    print(f"  差の95%区間（ブロック・ブートストラップ {boot}回。同じ日・同じ月の行をまとめて引き直す。単位 pt）")
    for nm, y in (("+10%", y10), ("+15%", y15)):
        for bn, bl in blocks.items():
            r = block_diff(y * 100, keep, bl, boot)
            out["ci"][f"{nm}_{bn}"] = r
            print(f"    {nm} {bn}ブロック（{r['blocks']:,}）: D60 − D20 {r['keep_minus_all']:+.2f} "
                  f"[{r['ci_all'][0]:+.2f}, {r['ci_all'][1]:+.2f}] / D60 − D20 だけの行 {r['keep_minus_drop']:+.2f} "
                  f"[{r['ci_drop'][0]:+.2f}, {r['ci_drop'][1]:+.2f}]")

    print("  年別（件数 / +10% / +15%）")
    print(f"    {'年':>4}  {'D20':>7}{'+10%':>8}{'+15%':>8}  {'D60':>7}{'+10%':>8}{'+15%':>8}  {'残る割合':>8}")
    yr = d.dt.year.to_numpy()
    up = 0
    for y in np.unique(yr):
        a = yr == y
        k = a & keep
        out["by_year"][str(y)] = {"rows20": int(a.sum()), "rows60": int(k.sum()), "pos10_20": rate(y10[a]),
                                  "pos10_60": rate(y10[k]), "pos15_20": rate(y15[a]), "pos15_60": rate(y15[k])}
        up += int(rate(y10[k]) > rate(y10[a]))
        print(f"    {y:>4}  {int(a.sum()):>7,}{rate(y10[a]):>7.1f}%{rate(y15[a]):>7.1f}%  {int(k.sum()):>7,}"
              f"{rate(y10[k]):>7.1f}%{rate(y15[k]):>7.1f}%  {k.sum() / max(a.sum(), 1) * 100:>7.1f}%")
    out["years_up10"] = {"up": up, "of": int(len(np.unique(yr)))}
    print(f"    D60 の +10% の正例率が D20 を上回った年: {up}/{len(np.unique(yr))}")

    band = band_of(df).to_numpy()
    r20 = pd.to_numeric(df["ret_o1_20"], errors="coerce").to_numpy(dtype=float) * 100
    tp = pd.to_numeric(df["tp10c"], errors="coerce").to_numpy(dtype=float)
    print("  直前の更新からの営業日数（base_length）の帯ごと（D20 の行）")
    print(f"    {'帯':<12}{'件数':>7}{'構成比':>8}{'+10%':>8}{'+15%':>8}{'20日の実収益':>13}{'+10%指値':>10}")
    for b in BAND_NAMES + (NO_BASE,):
        m = band == b
        if not m.any():
            continue
        out["bands"][b] = {"rows": int(m.sum()), "pos10": rate(y10[m]), "pos15": rate(y15[m]),
                           "ret20_mean": float(np.nanmean(r20[m])) if np.isfinite(r20[m]).any() else None,
                           "tp10c_mean": float(np.nanmean(tp[m])) if np.isfinite(tp[m]).any() else None}
        print(f"    {LT._l(b, 12)}{int(m.sum()):>7,}{m.mean()*100:>7.1f}%{rate(y10[m]):>7.1f}%{rate(y15[m]):>7.1f}%"
              f"{np.nanmean(r20[m]) if np.isfinite(r20[m]).any() else float('nan'):>+12.2f}%"
              f"{np.nanmean(tp[m]) if np.isfinite(tp[m]).any() else float('nan'):>+9.2f}%")

    print("  実収益（ラベルの定義によらない物差し。翌営業日の寄りで買い、h営業日目の5日平均で売る / +10% の指値・届かなければ"
          "20営業日目の終値。手数料・税は含まない。差の区間は月ブロック）")
    print(f"    {'':<10}{'D20 平均':>10}{'D60 平均':>10}{'D20だけ':>10}{'D60 − D20だけ':>16}{'95%区間':>20}{'D60 勝率':>9}")
    mblocks = blocks["月"]
    for nm, v in (("h=20", r20), ("h=40", pd.to_numeric(df["ret_o1_40"], errors="coerce").to_numpy(dtype=float) * 100),
                  ("h=60", pd.to_numeric(df["ret_o1_60"], errors="coerce").to_numpy(dtype=float) * 100),
                  ("+10%指値", tp)):
        if not np.isfinite(v).any():
            continue
        r = block_diff(v, keep, mblocks, boot, seed=1)
        vk = v[keep & np.isfinite(v)]
        rec = {"mean20": float(np.nanmean(v)), "mean60": float(np.nanmean(v[keep])),
               "mean_only20": float(np.nanmean(v[~keep])), "diff": r["keep_minus_drop"], "ci": r["ci_drop"],
               "win60": float((vk > 0).mean() * 100) if len(vk) else float("nan")}
        out["returns"][nm] = rec
        print(f"    {nm:<10}{rec['mean20']:>+9.2f}%{rec['mean60']:>+9.2f}%{rec['mean_only20']:>+9.2f}%"
              f"{rec['diff']:>+15.2f}pt   [{rec['ci'][0]:+.2f}, {rec['ci'][1]:+.2f}]{rec['win60']:>8.1f}%")

    days = pd.DatetimeIndex(pd.to_datetime(list(bar_days)))
    days = days[(days >= d.min()) & (days <= d.max())]
    print(f"  1日あたりの候補数（期間の営業日 {len(days):,}日）")
    for g, m in groups[:2]:
        per = df.loc[m].groupby("Date").size().reindex(days, fill_value=0)
        out["per_day"][g] = {"mean": float(per.mean()), "median": float(per.median()),
                             "zero_days": float((per == 0).mean() * 100), "p90": float(per.quantile(0.9))}
        print(f"    {g}: 平均 {per.mean():.2f}件 / 中央 {per.median():.0f} / 候補0件の日 {(per == 0).mean()*100:.1f}% / "
              f"90%点 {per.quantile(0.9):.0f}")

    need = [c for c in ("sales_growth_sym_q0", "eps_growth_sym_q0", "days_since_disc") if c not in df.columns]
    if need:
        print(f"  業績・決算の形: 列が無いので飛ばす（{need}）")
        return out
    sg = pd.to_numeric(df["sales_growth_sym_q0"], errors="coerce")
    eg = pd.to_numeric(df["eps_growth_sym_q0"], errors="coerce")
    dsd = pd.to_numeric(df["days_since_disc"], errors="coerce")
    flags = {"増収増益": ((sg > 0) & (eg > 0)).where(sg.notna() & eg.notna()).to_numpy(dtype=float),
             "決算直後": (dsd <= 7).where(dsd.notna()).to_numpy(dtype=float)}
    print("  業績・決算の形（増収増益 = 直近の四半期の売上・EPS がともに前年同期を上回る（*_sym_q0 > 0）/ 決算直後 = "
          "直近の決算開示から7暦日以内）")
    for fn, f in flags.items():
        for g, m in groups:
            v = f[m]
            yes, no = m & (f == 1), m & (f == 0)
            rec = {"defined": int(np.isfinite(v).sum()), "share": rate(v), "pos10_yes": rate(y10[yes]),
                   "pos10_no": rate(y10[no])}
            out["earnings"][f"{fn}_{g}"] = rec
            print(f"    {fn} {g:<7} 判定できる行 {rec['defined']:>6,} / 該当 {rec['share']:5.1f}% / +10% の正例率 "
                  f"該当 {rec['pos10_yes']:5.1f}%・非該当 {rec['pos10_no']:5.1f}%")
    return out


# --------------------------------------------------------------------------- #
# 探索（本番の週次実行と同じ関数・条件）
# --------------------------------------------------------------------------- #
def tune(arm: str, df: pd.DataFrame, mask, cols: list, cutoff, n_trials: int, stamp: dict, compute: bool = True):
    """腕 arm のパラメータを、mask の行のうち cutoff までの行で探索する（保存済みで条件が同じなら読む）。"""
    p = path(f"params_{arm}.json")
    sub = df[np.asarray(mask, dtype=bool) & (df["Date"] <= cutoff).to_numpy() & df["label"].notna().to_numpy()]
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            rec = json.load(fh)
        if (rec.get("_n_trials") == n_trials and rec.get("_cutoff") == str(pd.Timestamp(cutoff).date())
                and rec.get("_data") == stamp["key"] and rec.get("_rows") == int(len(sub))):
            return rec
    if not compute or not time_left():
        return None
    t0 = time.time()
    log(f"  [{ALGO} {arm}] 探索（tuning.tune・{n_trials}試行 × {N_SPLITS}分割・{len(sub):,}件・{len(cols)}列）")
    params = tuning.tune(sub, cols, n_trials=n_trials, n_splits=N_SPLITS, embargo_days=T.EMBARGO_DAYS,
                         scheme=CV_SCHEME, objective=CV_OBJECTIVE, model="classifier", verbose=False)
    rec = {"params": tuning.params_for("x", store={"x": params}), "_cv": dict(tuning.LAST_CV)}
    rec["_seconds"] = round(time.time() - t0)
    rec["_n_trials"] = n_trials
    rec["_cutoff"] = str(pd.Timestamp(cutoff).date())
    rec["_data"] = stamp["key"]
    rec["_rows"] = int(len(sub))
    os.makedirs(OOF_DIR, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1, default=float)
    cv = rec["_cv"]
    log(f"  [{ALGO} {arm}] {rec['_seconds']}秒 / CV PR-AUC {cv.get('mean_pr_auc', float('nan')):.4f}"
        f"（±{cv.get('std', float('nan')):.4f}）/ ROC {cv.get('mean_roc_auc', float('nan')):.4f}")
    return rec


# --------------------------------------------------------------------------- #
# out-of-fold
# --------------------------------------------------------------------------- #
def oof(arm: str, df: pd.DataFrame, cols: list, params: dict, shift: int, seeds, folds, train_mask, key: str,
        compute: bool = True):
    """腕 × ずらし × 種の out-of-fold（種の平均）。学習は train_mask の行だけ、予測は窓の全行。保存済みなら読む。"""
    stem = f"{arm}_{params_hash(params)}_{mask_tag(train_mask)}_{key}_sh{shift}"
    files = [path(f"{stem}_s{sd}.parquet") for sd in seeds]
    missing = [f for f in files if not os.path.exists(f)]
    if missing and (not compute or not time_left()):
        return None
    parts = []
    for sd, f in zip(seeds, files):
        if os.path.exists(f):
            parts.append(pd.read_parquet(f))
            continue
        if not time_left():
            return None
        t0 = time.time()
        o = E41.oof_folds(ALGO, df, cols, params, sd, folds, train_mask=train_mask)
        os.makedirs(OOF_DIR, exist_ok=True)
        o.to_parquet(f, index=False)
        parts.append(o)
        log(f"    {arm} ずらし{shift}か月 種{sd}: {len(o):,}件 / {time.time()-t0:.0f}秒")
    o = average(parts)
    o["Date"] = pd.to_datetime(o["Date"])
    o["Code"] = o["Code"].astype(str)
    return o


def masks_of(m60, mp) -> dict:
    """腕ごとの学習の行（None は D20 の全行）。"""
    return {"A": None, "B": np.asarray(m60, dtype=bool), "C": np.asarray(m60, dtype=bool),
            "P": np.asarray(mp, dtype=bool)}


def plan(df: pd.DataFrame, m60, mp, shifts: list) -> pd.DataFrame:
    """窓ごとのテストの行（D20・D60）と腕ごとの学習の行数（計算の前に出す）。"""
    ok = df["label"].notna().to_numpy()
    d = df["Date"]
    m60 = np.asarray(m60, dtype=bool)
    tm = {"A": np.ones(len(df), dtype=bool), "B/C": m60, "P": np.asarray(mp, dtype=bool)}
    rows = []
    for sh in shifts:
        for f in E41.folds_for(d, sh):
            te = ok & ((d >= pd.Timestamp(f.test_start)) & (d <= pd.Timestamp(f.test_end))).to_numpy()
            tr = ok & (d <= pd.Timestamp(f.train_end)).to_numpy()
            r = {"shift": sh, "fold": f.index, "train_end": str(pd.Timestamp(f.train_end).date()),
                 "test_start": str(pd.Timestamp(f.test_start).date()), "test_end": str(pd.Timestamp(f.test_end).date()),
                 "n_test": int(te.sum()), "n_test60": int((te & m60).sum()), "use": bool(te.sum() >= 200)}
            for a, m in tm.items():
                r[f"n_{a}"] = int((tr & m).sum())
            rows.append(r)
    return pd.DataFrame(rows)


def show_plan(p: pd.DataFrame) -> dict:
    print(f"\n  窓と学習の行数（{len(p)}窓。テストが200行に満たない窓は使わない = 本番の out-of-fold と同じ）")
    print(f"  {'ずらし':>4}{'窓':>4}  {'学習の最終日':<12}{'テスト':<24}{'D20':>7}{'D60':>7}{'学習 A':>9}{'B/C':>8}{'P':>8}")
    for _, r in p.iterrows():
        print(f"  {int(r['shift']):>4}{int(r['fold']):>4}  {r['train_end']:<12}{r['test_start']}〜{r['test_end']}"
              f"{int(r['n_test']):>7,}{int(r['n_test60']):>7,}{int(r['n_A']):>9,}{int(r['n_B/C']):>8,}{int(r['n_P']):>8,}"
              + ("" if r["use"] else "  ← 使わない"))
    u = p[p["use"]]
    gap = (u["n_P"] - u["n_B/C"]).abs() / u["n_B/C"].clip(lower=1)
    out = {"windows": int(len(u)), "p_vs_c_max_rel": float(gap.max()) if len(u) else float("nan")}
    print(f"  確かめ: 使う窓 {out['windows']} / 対照 P と C の学習の行数の差 最大 {out['p_vs_c_max_rel']*100:.2f}%"
          "（月ごとにそろえたので、学習の最終日を含む月の分だけずれる）")
    return out


def run(df: pd.DataFrame, cols: list, m60, mp, cutoff, n_trials: int, shifts: list, seeds: list, stamp: dict,
        compute: bool = True) -> dict:
    """探索（A・B）→ 本番と同じ作りの out-of-fold（ずらし0・種42）→ 3通りのずらし × 種。そろった分を返す。"""
    res = {"recs": {}, "params": {}, "prod": {}, "oofs": {}, "complete": False}
    for arm, m in (("A", np.ones(len(df), dtype=bool)), ("B", np.asarray(m60, dtype=bool))):
        rec = tune(arm, df, m, cols, cutoff, n_trials, stamp, compute)
        if rec is None:
            return res
        res["recs"][arm] = rec
    params = {arm: res["recs"][PARAMS_OF[arm]]["params"] for arm in ARMS}
    res["params"] = params
    masks = masks_of(m60, mp)
    folds = {sh: E41.folds_for(df["Date"], sh) for sh in sorted(set(shifts) | {0})}
    for arm in ARMS:
        o = oof(arm, df, cols, params[arm], 0, (PROD_SEED,), folds[0], masks[arm], stamp["key"], compute)
        if o is None:
            return res
        res["prod"][arm] = o
    for sh in shifts:
        for arm in ARMS:
            o = oof(arm, df, cols, params[arm], sh, seeds, folds[sh], masks[arm], stamp["key"], compute)
            if o is None:
                return res
            res["oofs"][(sh, arm)] = o
    # テストの行が腕どうしで同じか（窓・行・順番）
    same = True
    for sh in shifts:
        sig = {hashlib.sha1(pd.util.hash_pandas_object(res["oofs"][(sh, a)][["fold", "Code", "Date"]],
                                                       index=False).to_numpy().tobytes()).hexdigest() for a in ARMS}
        same &= len(sig) == 1
    print(f"  確かめ: テストの行が腕どうしで同じ → {'同じ' if same else '違う'}")
    if not same:
        raise SystemExit("腕ごとにテストの行が違う")
    res["complete"] = True
    return res


def window_table(oofs: dict, shifts: list, keys: pd.MultiIndex) -> pd.DataFrame:
    """窓ごとの PR-AUC・ROC（keys の行。4腕がそろった窓だけ）。"""
    rows = []
    for sh in shifts:
        if not all((sh, a) in oofs for a in ARMS):
            continue
        w = None
        for arm in ARMS:
            x = E90.windows_on(oofs[(sh, arm)], keys).rename(columns={"pr": f"pr_{arm}", "roc": f"roc_{arm}"})
            if arm != "A":
                x = x[["fold", f"pr_{arm}", f"roc_{arm}"]]
            w = x if w is None else w.merge(x, on="fold")
        for _, r in w.iterrows():
            rows.append({"shift": sh, "fold": int(r["fold"]), "start": r["start"], "end": r["end"], "n": int(r["n"]),
                         "pos": float(r["pos"]), **{f"{m}_{a}": float(r[f"{m}_{a}"]) for m in ("pr", "roc") for a in ARMS}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 規則の成績（各腕の自分の母集団。前向きの百分位 → 95以上 → +10% の指値）
# --------------------------------------------------------------------------- #
def own_rows(arm: str, o: pd.DataFrame, k60: pd.MultiIndex) -> pd.DataFrame:
    """腕の母集団の行だけ（B・C は D60 の行。A・P は D20 の全行）。"""
    return o if POP_OF[arm] == "D20" else on_rows(o, k60)


def rule_of(arm: str, o: pd.DataFrame, frames: dict, k60: pd.MultiIndex, bars: pd.DataFrame) -> pd.DataFrame:
    """腕の規則の表（実験90 の rule_frame。common は D60 の行）。"""
    return E90.rule_frame({ALGO: own_rows(arm, o, k60)}, frames[POP_OF[arm]], bars, k60)


def strategy(prod: dict, frames: dict, k60: pd.MultiIndex, bars: pd.DataFrame, bar_days) -> dict:
    """本番と同じ作りの out-of-fold（ずらし0・種42）で、各腕の規則の成績と取引の形。"""
    t0 = time.time()
    out = {}
    for arm in ARMS:
        ft = rule_of(arm, prod[arm], frames, k60, bars)
        months = E82.n_months(ft)
        rule = ft[ft["min_K15"] >= RULE_LINE]
        rec = {"pop": POP_OF[arm], "rows": int(len(ft)), "windows": sorted(int(w) for w in ft["window"].unique()),
               "months": months, "rule": E90.rule_stats(rule, months), "trade": E90.trade_form(ft, bar_days, months)}
        if POP_OF[arm] == "D20":
            rec["rule_common"] = E90.rule_stats(rule[rule["common"]], months)
            rec["rule_other"] = E90.rule_stats(rule[~rule["common"]], months)
            if arm == "A":
                rec["trade_common"] = E90.trade_form(ft[ft["common"]].reset_index(drop=True), bar_days, months)
        out[arm] = rec
    out["pairs"] = {f"{y}-{x}": E90.paired_windows(out[x]["rule"], out[y]["rule"]) for x, y in PAIRS}
    out["pairs"]["A60-A"] = E90.paired_windows(out["A"]["rule"], out["A"]["rule_common"])
    out["pairs"]["B-A60"] = E90.paired_windows(out["A"]["rule_common"], out["B"]["rule"])
    log(f"[rule] 規則の成績を測った / {time.time()-t0:.0f}秒")
    return out


def strategy_shifts(oofs: dict, shifts: list, frames: dict, k60: pd.MultiIndex, bars: pd.DataFrame) -> dict:
    """参考: 3通りのずらし（種3つの平均）それぞれで同じ規則を当て、(ずらし, 窓) ごとの差を並べる（ずらしの窓は重なる）。"""
    t0 = time.time()
    bw = {k: {} for k in ARMS + ("A60",)}
    n = {k: 0 for k in ARMS + ("A60",)}
    for sh in shifts:
        for arm in ARMS:
            ft = rule_of(arm, oofs[(sh, arm)], frames, k60, bars)
            months = E82.n_months(ft)
            rule = ft[ft["min_K15"] >= RULE_LINE]
            groups = [(arm, rule)] + ([("A60", rule[rule["common"]])] if arm == "A" else [])
            for k, g in groups:
                st = E90.rule_stats(g, months)
                n[k] += st["n"]
                for w, v in st["by_window"].items():
                    bw[k][(sh, w)] = v
    pairs = {f"{y}-{x}": E90.paired_windows({"by_window": bw[x]}, {"by_window": bw[y]})
             for x, y in (("A", "B"), ("A", "C"), ("A", "P"), ("A", "A60"), ("C", "B"))}
    log(f"[rule] 参考: 3通りのずらしの規則を測った / {time.time()-t0:.0f}秒")
    return {"pairs": pairs, "rule_rows": n}


def judge_rule(d: dict, a_pm: float, b_pm: float) -> dict:
    """(ii): 窓ごとの差の平均が正・B が上の窓が過半（n//2 + 1 以上）・B の月あたりの規則の行が A の半分以上。"""
    ok_ret = bool(d.get("n") and d["mean"] > 0 and d["wins"] >= d["n"] // 2 + 1)
    ok_count = bool(np.isfinite(a_pm) and np.isfinite(b_pm) and b_pm >= a_pm * 0.5)
    return {"ret_ok": ok_ret, "count_ok": ok_count, "pass": bool(ok_ret and ok_count)}


def verdict_message(i: bool, ii: bool, iii: bool) -> str:
    """回す前に決めた読み方（実験90 と同じ）: (i) と (ii) の両方 → 間隔の変更を出す。そうでなければ結果を見せて運用者が
    決める。そのとき (iii) が立てば規則の条件だけを出す。どれも出すだけで、本番を変えるかは運用者が決める。"""
    if i and ii:
        return f"(i) と (ii) を満たす → 間隔を {NEW_GAP}営業日にする案を運用者に出す（本番を変えるかは運用者が決める）"
    if iii:
        return (f"(i) と (ii) の両方は満たさない・(iii) は立つ → 間隔は変えず、規則に「直前{NEW_GAP}営業日に更新なし」を"
                "足す案だけを出す（上の A60 − A も見て運用者が決める）")
    return "(i) と (ii) の両方は満たさない・(iii) も立たない → 結果を見せて運用者が決める（本番は変えない）"


def judge_filter(a60: dict, b: dict, k: float = EQUIV_SE) -> bool:
    """(iii): A の規則の行のうち D60 の行の1取引の平均が、B の平均 − k × B の SE 以上。"""
    return bool(np.isfinite(a60["mean"]) and np.isfinite(b["mean"]) and np.isfinite(b["se"])
                and a60["mean"] >= b["mean"] - k * b["se"])


def strategy_report(st: dict, ref: dict | None) -> dict:
    """■6（規則の成績）。(ii)・(iii) の判定を返す。"""
    print(f"\n■ 6. 規則の成績（各腕の自分の母集団。本番と同じ作りの out-of-fold（ずらし0・種42）で、前向きの百分位（前の窓 "
          f"{E90.MIN_TRAIN_WINDOWS}つ以上）が lgbm の1本で {RULE_LINE:g} 以上の行。出口 +{TP:g}% の指値・届かなければ"
          f"20営業日目の終値。手数料・税・すべりは含まない。D60 の行 = 直前{NEW_GAP}営業日に更新なし、D20 だけの行 = 直前の"
          f"更新が{NOW_GAP + 1}〜{NEW_GAP}営業日前）")
    print(f"  {'':<40}{'件数':>6}{'月あたり':>8}{'1取引':>9}{'中央':>8}{'SE':>6}{'勝率':>7}{'到達':>7}{'−10%割れ':>9}")

    def line(name, s):
        return (f"  {LT._l(name, 40)}{s['n']:>6,}{s['per_month']:>8.1f}{s['mean']:>+8.2f}%{s['med']:>+7.2f}%"
                f"{s['se']:>6.2f}{s['win']:>6.1f}%{s['hit']:>6.1f}%{s['bad10']:>8.1f}%")

    def tline(name, t):
        return (f"  {LT._l(name, 40)}{t['n']:>6,}{'':>8}{t['mean']:>+8.2f}%{t['med']:>+7.2f}%{t['se']:>6.2f}"
                f"{t['win']:>6.1f}%{t['hit']:>6.1f}%{t['bad10']:>8.1f}%  資金全体の月 {t['capital_pm']:+.2f}%")

    for arm in ARMS:
        r = st[arm]
        w = r["windows"]
        print(f"  {LABELS[arm]}（前向きの行 {r['rows']:,}・窓 {w[0] if w else '-'}〜{w[-1] if w else '-'}・{r['months']}か月）")
        print(line("  規則の行", r["rule"]))
        if "rule_common" in r:
            print(line("  うち D60 の行", r["rule_common"]))
            print(line("  うち D20 だけの行", r["rule_other"]))
        print(tline(f"  取引の形（上位{LT.TOP_K}件・{LT.SLOTS}枠・先着）", r["trade"]))
        if "trade_common" in r:
            print(tline("  取引の形（D60 の行だけから）", r["trade_common"]))
    print(f"  窓ごとの差（規則の行の1取引の平均。両方に {MIN_GROUP} 行以上ある窓。「A60」= A の規則の行のうち D60 の行）:")
    for key, s in st["pairs"].items():
        print(f"    {key:<8} {E79.fmt_s(s)}")
    if ref:
        print("  参考: 3通りのずらし（種3つの平均）で同じ規則を当てた (ずらし, 窓) ごとの差（ずらしの窓は期間が重なる）:")
        for key, s in ref["pairs"].items():
            print(f"    {key:<8} {E79.fmt_s(s)}")
    a, b = st["A"], st["B"]
    jr = judge_rule(st["pairs"]["B-A"], a["rule"]["per_month"], b["rule"]["per_month"])
    equiv = judge_filter(a["rule_common"], b["rule"])
    return {"rule": jr, "filter_equiv": equiv}


# --------------------------------------------------------------------------- #
# 報告
# --------------------------------------------------------------------------- #
def report(res: dict, shifts: list, seeds: list, stamp: dict, labels: dict, k60: pd.MultiIndex,
           strat: dict | None, ref: dict | None, prod_params: dict | None) -> dict:
    summary = {"data": stamp, "labels": labels, "subset_seed": SUBSET_SEED, "shifts": shifts, "seeds": seeds,
               "tuning": {}, "production_oof": {}, "windows": {}, "judge7": {}, "strategy": None, "verdict": {},
               "per_window": []}
    print("\n" + "=" * 78)
    recs = res.get("recs", {})
    if recs:
        print(f"\n■ 2. 探索の CV（{CV_SCHEME}・{N_SPLITS}分割・{recs[next(iter(recs))].get('_n_trials')}試行。楽観側に出る。"
              f"パラメータ選び用。A は D20・B は D60 の行。〜{recs[next(iter(recs))].get('_cutoff')}）")
        print(f"  {'腕':<4}{'行':>8}{'PR-AUC':>8}{'±SD':>8}{'ROC':>8}{'秒':>6}  分割ごとの PR-AUC")
        for arm, rec in recs.items():
            cv = rec.get("_cv", {})
            fs = cv.get("fold_scores") or []
            print(f"  {arm:<4}{rec.get('_rows', 0):>8,}{cv.get('mean_pr_auc', float('nan')):>8.4f}"
                  f"{cv.get('std', float('nan')):>8.4f}{cv.get('mean_roc_auc', float('nan')):>8.4f}"
                  f"{rec.get('_seconds', 0):>6}  " + " / ".join(f"{v:.4f}" for v in fs))
            summary["tuning"][arm] = {k: cv.get(k) for k in ("mean_pr_auc", "std", "mean_roc_auc", "fold_scores")}
            summary["tuning"][arm]["params"] = rec.get("params")
        if "A" in recs and "B" in recs:
            pa, pb = recs["A"]["params"], recs["B"]["params"]
            print("  選ばれたパラメータ: " + ("A と B で同じ" if params_hash(pa) == params_hash(pb)
                                          else f"A {short(pa)} / B {short(pb)}") + "（母集団が違うので CV の値そのものは比べない）")
        if prod_params and "A" in recs:
            same = params_hash({k: v for k, v in recs["A"]["params"].items() if k in prod_params}) == params_hash(prod_params)
            print(f"  本番の lgbm_params.json と A: {'同じ' if same else '違う（探索の日・期間が違う）'} / 本番 {short(prod_params)}")
    if not res.get("prod") or len(res["prod"]) < len(ARMS):
        print("\n  （探索か本番と同じ作りの out-of-fold がまだそろっていない。同じ引数でもう1回回すと続きから）")
        with open(path("summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
        return summary

    print(f"\n■ 3. 本番と同じ作りの out-of-fold（36/6/6か月・エンバーゴ20営業日・ずらし0・種{PROD_SEED}。D60 の行）")
    print(f"  {'腕':<4}{'PR-AUC':>8}{'リフト':>7}{'ROC':>8}{'日内':>8}{'上位10%超過':>12}{'勝窓':>7}{'最悪':>9}{'件数':>8}")
    ms = {}
    for arm in ARMS:
        o = on_rows(res["prod"][arm], k60)
        m = metrics(o)
        ms[arm] = m
        summary["production_oof"][arm] = {k: float(v) for k, v in m.items()}
        print(f"  {arm:<4}{m['pr_auc']:>8.4f}{m['lift']:>6.2f}x{m['roc_auc']:>8.4f}{m['day_auc']:>8.4f}"
              f"{m['ret_o1_20_mean']:>+10.2f}pt{int(m['ret_o1_20_won']):>4}/{int(m['ret_o1_20_n']):<2}"
              f"{m['ret_o1_20_worst']:>+8.2f}pt{len(o):>8,}")
    for x, y in PAIRS:
        print(f"  {y}−{x} {ms[y]['pr_auc'] - ms[x]['pr_auc']:>+8.4f}{'':>7}{ms[y]['roc_auc'] - ms[x]['roc_auc']:>+8.4f}"
              f"{ms[y]['day_auc'] - ms[x]['day_auc']:>+8.4f}{ms[y]['ret_o1_20_mean'] - ms[x]['ret_o1_20_mean']:>+10.2f}pt")

    s = window_table(res.get("oofs", {}), shifts, k60)
    j = None
    if len(s):
        s.to_csv(path("auc_by_window.csv"), index=False)
        print(f"\n■ 4. 窓ごとの差（境界を {'/'.join(map(str, shifts))}か月ずらした{len(shifts)}通り × 種{len(seeds)}つの平均。"
              f"D60 の行・{MIN_WINDOW_ROWS}件以上の窓。差は「後 − 前」）")
        print(f"  {'':<24}{'前':>9}{'後':>9}{'差の平均':>10}{'SE':>9}{'上の窓':>9}{'同じ':>6}")
        for met, nm in (("pr", "PR"), ("roc", "ROC")):
            for x, y in PAIRS:
                line, stt = pair(f"{nm} {y}−{x}", s[f"{met}_{x}"].to_numpy(), s[f"{met}_{y}"].to_numpy())
                print(line)
                summary["windows"][f"{met}_{y}-{x}"] = stt
        print("\n■ 5. §7（2026-09-26 改訂）の判定（窓の PR-AUC・D60 の行。lgbm の1票）: 平均 C−A が正 / 対照 P−A を上回る / "
              "C が上の窓が過半")
        j = judge7((s["pr_C"] - s["pr_A"]).to_numpy(), (s["pr_P"] - s["pr_A"]).to_numpy())
        summary["judge7"] = j
        print(f"  C−A {j['mean_ca']:>+8.4f} {'○' if j['positive'] else '×'} / P−A {j['mean_pa']:>+8.4f} "
              f"{'○' if j['beats_placebo'] else '×'} / 上の窓 {j['wins']}/{j['n']}（{j['need']} 以上）"
              f"{'○' if j['majority'] else '×'} → (i) {'満たす' if j['pass'] else '満たさない'}")
    else:
        print("\n■ 4〜5. 窓ごとの差・§7: 3通りのずらしの out-of-fold がまだそろっていない（続きは次の回）")

    jr = None
    if strat is not None:
        jr = strategy_report(strat, ref)
        summary["strategy"] = {"arms": {a: strat[a] for a in ARMS}, "pairs": strat["pairs"],
                               "reference_shifts": ref, **jr}

    print("\n■ 7. 判定のまとめ（回す前に決めた読み方。運用者の選択 2026-12-08「実験90と同じ」）")
    v = {"i": None if j is None else bool(j["pass"]), "ii": None if jr is None else bool(jr["rule"]["pass"]),
         "iii": None if jr is None else bool(jr["filter_equiv"])}
    if j is not None:
        print(f"  (i)  モデル（§7・D60 の行・lgbm の1票）: {'満たす' if v['i'] else '満たさない'}")
    if jr is not None:
        a, b = strat["A"], strat["B"]
        d = strat["pairs"]["B-A"]
        print(f"  (ii) 規則: B − A の窓ごとの差 {E79.fmt_s(d)} → {'○' if jr['rule']['ret_ok'] else '×'} / 月あたりの"
              f"規則の行 A {a['rule']['per_month']:.1f} → B {b['rule']['per_month']:.1f}（A の半分以上 "
              f"{'○' if jr['rule']['count_ok'] else '×'}）→ {'満たす' if v['ii'] else '満たさない'}")
        ac = a["rule_common"]
        print(f"  (iii) 軽い代わり: A の規則の行のうち D60 の行 {ac['n']:,}件 {ac['mean']:+.2f}% vs B {b['rule']['n']:,}件 "
              f"{b['rule']['mean']:+.2f}%（SE {b['rule']['se']:.2f}）→ "
              f"{'同等以上（規則の条件を足すほうが軽い）' if v['iii'] else '下回る'}")
        print(f"  参考: いまの規則に「直前{NEW_GAP}営業日に更新なし」を足すと（A60 − A）{E79.fmt_s(strat['pairs']['A60-A'])} / "
              f"C − A {E79.fmt_s(strat['pairs']['C-A'])}")
    if v["i"] is not None and v["ii"] is not None:
        v["message"] = verdict_message(v["i"], v["ii"], v["iii"])
        print(f"  → {v['message']}")
    summary["verdict"] = v
    if len(s):
        print("\n■ 8. 窓ごとの値（PR-AUC・D60 の行。差は「後 − 前」）")
        for sh in shifts:
            g = s[s["shift"] == sh].sort_values("fold")
            if not len(g):
                continue
            print(f"  ずらし{sh}か月（{len(g)}窓）")
            print(f"    {'窓':>2}  {'期間':<23}{'件数':>7}{'正例率':>7}{'A':>8}{'B':>8}{'C':>8}{'P':>8}"
                  f"{'C−A':>9}{'P−A':>9}{'B−A':>9}")
            for _, r in g.iterrows():
                print(f"    {int(r['fold']):>2}  {pd.Timestamp(r['start']).date()}〜{pd.Timestamp(r['end']).date()}"
                      f"{int(r['n']):>7,}{r['pos']*100:>6.1f}%{r['pr_A']:>8.4f}{r['pr_B']:>8.4f}{r['pr_C']:>8.4f}"
                      f"{r['pr_P']:>8.4f}{r['pr_C'] - r['pr_A']:>+9.4f}{r['pr_P'] - r['pr_A']:>+9.4f}"
                      f"{r['pr_B'] - r['pr_A']:>+9.4f}")
        summary["per_window"] = s.assign(start=s["start"].astype(str), end=s["end"].astype(str)).to_dict("records")
    with open(path("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    return summary


def production_params(cols: list) -> dict | None:
    """本番の lgbm_params.json の値（A の探索と並べる参考。列の指紋が違えば None）。"""
    rec = tuning.load_params().get(BASE_PRESET)
    if not rec or rec.get("_features_sig") != F.signature(cols):
        return None
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def main(argv=None) -> int:
    global TAG, DEADLINE
    ap = argparse.ArgumentParser(description="実験136: ブレイクの間隔を 20 → 60 営業日にしたときのラベルの比率と +10% の LightGBM")
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    ap.add_argument("--shifts", default=",".join(map(str, SHIFTS)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--tag", default=TAG, help="保存するファイルの頭（試運転は本番の回と分ける）")
    ap.add_argument("--boot", type=int, default=BOOT, help="■1 の差の区間の引き直しの回数")
    ap.add_argument("--budget-min", type=float, default=290.0, help="この分数を過ぎたら新しい計算を始めない（0 で無制限）")
    ap.add_argument("--dry", action="store_true", help="ラベルの比率（■0・■1）と窓の計画だけ出して終わる")
    args = ap.parse_args(argv)
    TAG = args.tag
    if args.budget_min > 0:
        DEADLINE = time.time() + args.budget_min * 60
    shifts = [int(x) for x in args.shifts.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if not shifts or not seeds:
        raise SystemExit("--shifts と --seeds は1つ以上")
    cols = F.columns(BASE_PRESET)

    print("=" * 78)
    print(f"実験136 ブレイクの間隔を {NOW_GAP} → {NEW_GAP} 営業日にしたときのラベルの比率と +10% の LightGBM（探索し直し）"
          "（本番は変えない）")
    print(f"  列: {BASE_PRESET} {len(cols)}列 指紋 {F.signature(cols)}"
          f"{'' if BASE_PRESET == F.DEFAULT_PRESET else '（いまの既定とは違う）'}")
    for arm in ARMS:
        print(f"  {LABELS[arm]}")
    print(f"  探索 {args.n_trials}試行 × {N_SPLITS}分割（{CV_SCHEME}・{CV_OBJECTIVE}）/ 窓のずらし {shifts}か月 / 種 {tuple(seeds)}"
          f" / 対照の種 {SUBSET_SEED} / 規則 lgbm {RULE_LINE:g} 以上・+{TP:g}% / 上限 {args.budget_min:g}分 / 保存 {TAG}_*")
    print("=" * 78)
    df, stamp, bars = prepare(cols)
    m60 = gap_mask(df)
    mp = placebo_mask(df, m60)
    bar_days = list(pd.to_datetime(np.sort(bars["Date"].unique())))
    labels = label_tables(df, m60, bar_days, args.boot)
    cutoff, _, _ = T.holdout_bounds(df["Date"], T.HOLDOUT_MONTHS, T.EMBARGO_DAYS)
    print(f"\n  探索の期間（〜{pd.Timestamp(cutoff).date()}。直近 {T.HOLDOUT_MONTHS}か月の手前）: D20 "
          f"{int((df['Date'] <= cutoff).sum()):,}行 / D60 {int(((df['Date'] <= cutoff).to_numpy() & m60).sum()):,}行。"
          f"対照 P の学習の行 {int(mp.sum()):,} / {len(mp):,}（{mp.mean()*100:.1f}%）")
    p = plan(df, m60, mp, shifts)
    stamp["plan"] = show_plan(p)
    if args.dry:
        os.makedirs(OOF_DIR, exist_ok=True)
        with open(path("labels.json"), "w", encoding="utf-8") as fh:
            json.dump({"data": stamp, "labels": labels}, fh, ensure_ascii=False, indent=1, default=str)
        return 0
    t0 = time.time()
    res = run(df, cols, m60, mp, cutoff, args.n_trials, shifts, seeds, stamp)
    log(f"[{ALGO}] 計算 {time.time()-t0:.0f}秒 / {'そろった' if res['complete'] else '途中（続きは次の回）'}")
    k60 = keys_of(df[m60])
    frames = {"D20": df[["Code", "Date"]], "D60": df.loc[m60, ["Code", "Date"]]}
    strat = ref = None
    if len(res["prod"]) == len(ARMS):
        strat = strategy(res["prod"], frames, k60, bars, bar_days)
        if res["complete"]:
            ref = strategy_shifts(res["oofs"], shifts, frames, k60, bars)
    report(res, shifts, seeds, stamp, labels, k60, strat, ref, production_params(cols))
    if TIMED_OUT:
        log("時間の上限で止めた。同じ引数でもう1回回すと、保存済みの探索・out-of-fold の続きから")
    log(f"記録: {path('*')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
