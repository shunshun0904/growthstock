#!/usr/bin/env python3
"""
実験145: 大量保有報告書の「同じ日に2件以上」の選び方を決めた直し（保有割合がいちばん大きい報告書）で、
木3モデル + ロジスティック回帰の探索（5分割 CV）・本番と同じ作りの out-of-fold・32窓がどう変わるか。

経緯（2026-12-11）: 毎日の学習と予測の一致チェックで lvs_ratio のずれが許容（1.0%）を超え続けた（12/10 に
7行・1.7%・6日）。調べると、同じ銘柄に同じ提出日の報告書が2件以上あるとき（生データの銘柄×提出日の 10.5%）、
research/extra_features.large_volume が提出日だけの安定でない並べ替えの偶然でどれかを選んでいて、生データの
行の順番が変わると過去の行の値も変わっていた（行の順番だけを入れ替えると、控えの414行のうち10〜16行が変わる）。
運用者の選択（2026-12-11）「保有割合が一番大きいもの」「まず検証してから（推奨）」。本番の既定
（extra_features.LVS_SAME_DAY = "asis"）はこの実験の結果を見て運用者が決めるまで変えない。
2026-12-13: 結果（木3つとも z > −2。docs/MODEL_ADOPTION_RULES.md §118）を受けて、運用者の選択で本番の既定を
"max_ratio" にした（2026-12-14 の予測から）。腕 A は「いまの本番 = asis」が前提なので、この台本は既定が asis でないと
準備で止まる（作り直すなら A の作りを "asis" と明示する直しが要る）。

腕（生データは同じ。large_volume の選び方だけが違う。列は本番の features.DEFAULT_PRESET。2026-12-11 時点で373列）
  A  いまの本番の作り（"asis"。このワークフローの Build dataset が作ったデータ）。A のデータで探索
  B  直した作り（"max_ratio"）。B のデータで探索し直し → 日曜の週次実行がやること
  C  直した作りを A のパラメータで（探索なし）→ データの違いだけの効果
  C−A が「直しそのものの効果」、B−A が「日曜の再学習で起きること」、B−C が「探索し直しの揺れ」
値が変わりうるのは lvs_ratio・lvs_ratio_chg だけ（lvs_days・lvs_n_* は選び方によらない）。

**先に決めた判定（2026-12-11。結果を見てから変えない）**: 木3モデル（lgbm / xgb / cat）それぞれで、32窓の
PR-AUC の C−A の平均を SE で割った z を出す。z > −2（下がっているとは言えない）のモデルが3つのうち2つ以上なら
「精度は下がらない」とみて、本番の既定を "max_ratio" に変える案を出す。そうでなければ変えない案を出す。
どちらも決めるのは運用者。logit は同じ表に並べて参考にする（決定的なので種は1つ）。

探索・評価は実験64 と同じ作り（50試行 × 5分割 year_cap_date・ホールドアウトより前・本番と同じ OOF（36/6/6か月・
エンバーゴ20営業日・種42）・窓のずらし 0/2/4か月 × 種3つの平均。logit は種1つ）。

Actions の1回の上限（330分）に収まるよう、モデルを分けて回す。データセット（両方の腕）は1回目に作って
research/_data/oof/e145_* に置き、以降の回はそれを使う（その間に増えた日のデータは混ぜない）。途中の結果も
同じ場所に置き、run-experiment のキャッシュで次の回に引き継ぐ。表は、結果のそろったモデルをすべて出す。
    exp=e145_lvs_same_day.py args="--algos lgbm,logit"
    exp=e145_lvs_same_day.py args="--algos xgb"
    exp=e145_lvs_same_day.py args="--algos cat"

本番の設定（research/lgbm_params.json、research/multi_params.json、extra_features.LVS_SAME_DAY）には書かない。
公開ログには件数・割合・日付・精度だけを出す（銘柄ごとの値は出さない）。

試運転:
    python3 research/exp/e145_lvs_same_day.py --algos logit --n-trials 2 --shifts 0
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
import extra_features as EX  # noqa: E402
import features as F  # noqa: E402
import lab  # noqa: E402
import train_model as T  # noqa: E402
import tuning  # noqa: E402
import tuning_multi as TM  # noqa: E402
import ab_oof as AB  # noqa: E402
import e41_stop_loss as E41  # noqa: E402
from e25_auc_noise import average, metrics  # noqa: E402

OOF_DIR = os.path.join(lab.DATA_DIR, "oof")
N_SPLITS = 5
CV_SCHEME = tuning.PRODUCTION_CV         # 本番の retrain-weekly.yml と同じ
#: 運用者の指示（2026-10-09）「実験にもロジスティックを含める」（MLP は外したまま）。実験68 と同じ
ALGOS = ("lgbm", "xgb", "cat", "logit")
#: 判定は木3モデル（運用の合議と同じ）。logit は同じ表に並べて参考にする
JUDGE_ALGOS = ("lgbm", "xgb", "cat")
SEEDS = {"lgbm": (42, 7, 123), "xgb": (42, 7, 123), "cat": (42, 7, 123), "logit": (42,)}
PROD_SEED = 42
ARMS = ("A", "B", "C")
DATA_OF = {"A": "A", "B": "B", "C": "B"}       # どのデータセット
PARAMS_OF = {"A": "A", "B": "B", "C": "A"}     # どの探索のパラメータ
LABELS = {"A": "A いまの作り（asis）", "B": "B 直した作り（max_ratio）・探索し直し",
          "C": "C 直した作り・A のパラメータ"}
PAIRS = (("A", "B"), ("A", "C"), ("C", "B"))
#: 選び方で値が変わりうる列
LVS_COLS = ("lvs_ratio", "lvs_ratio_chg")
#: 選び方によらない列（変わったら作りの誤り）
LVS_SAME = ("lvs_days", "lvs_n_20", "lvs_n_60", "lvs_n_250")
#: 先に決めた判定の線（C−A の z がこれより大きければ「下がっているとは言えない」）
Z_FLOOR = -2.0
NEED = 2


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def path(name: str) -> str:
    return os.path.join(OOF_DIR, f"e145_{name}")


def params_hash(p: dict) -> str:
    return hashlib.sha1(json.dumps(p, sort_keys=True, default=str).encode()).hexdigest()[:8]


# --------------------------------------------------------------------------- #
# データ（1回目に作って、以降の回は同じものを使う）
# --------------------------------------------------------------------------- #
def build_with_rule(rule: str, out_path: str) -> pd.DataFrame:
    """build_dataset.build を、大量保有の選び方だけ変えて回す（終わったら戻す）。"""
    if rule not in EX.LVS_SAME_DAY_RULES:
        raise ValueError(f"未知の選び方: {rule}")
    keep = EX.LVS_SAME_DAY
    EX.LVS_SAME_DAY = rule
    try:
        return B.build(lab.DATA_DIR, out_path)
    finally:
        EX.LVS_SAME_DAY = keep


def same(a: pd.Series, b: pd.Series) -> np.ndarray:
    """値が同じか（欠測どうしは同じ。数値でない列はそのまま比べる）。"""
    try:
        x = pd.to_numeric(a, errors="raise").to_numpy(dtype=float)
        y = pd.to_numeric(b, errors="raise").to_numpy(dtype=float)
        return np.isclose(x, y, rtol=1e-12, atol=0.0, equal_nan=True)
    except (TypeError, ValueError):
        xa, xb = a.astype(object).to_numpy(), b.astype(object).to_numpy()
        return np.array([(u == v) or (pd.isna(u) and pd.isna(v)) for u, v in zip(xa, xb)])


def prepare(rebuild: bool = False):
    """
    腕 A / B の表（lab.frame と同じ列: データセット + 実収益）を返す。

    A は lab.frame()（このワークフローの Build dataset がいまの本番の作りで作った dataset.parquet から）。
    同じ作り（asis）でもう一度作ったデータセットと全列一致することを確かめる（同じ実行の中で決定的か）。
    B は直した作り（max_ratio）で作ったデータセットの列で、A の表の特徴量の列を差し替えたもの（行・ラベル・
    実収益は A と同じ）。
    """
    pa, pb, ps = path("frame_A.parquet"), path("frame_B.parquet"), path("stamp.json")
    if not rebuild and all(os.path.exists(p) for p in (pa, pb, ps)):
        with open(ps, encoding="utf-8") as fh:
            stamp = json.load(fh)
        log(f"[data] 1回目に作った表を使う（{stamp['built_utc']} 作成・{stamp['rows']:,}行・"
            f"〜{stamp['date_max']}）")
        return pd.read_parquet(pa), pd.read_parquet(pb), stamp
    if EX.LVS_SAME_DAY != "asis":
        raise SystemExit(f"本番の既定が asis ではない（{EX.LVS_SAME_DAY}）。腕 A がいまの本番にならない")
    os.makedirs(OOF_DIR, exist_ok=True)
    t0 = time.time()
    fa = lab.frame(rebuild=True)
    fa["Date"] = pd.to_datetime(fa["Date"])
    fa["Code"] = fa["Code"].astype(str)
    log(f"[data] A（lab.frame、いまの本番の作り）{len(fa):,}行 × {fa.shape[1]}列 / {time.time()-t0:.0f}秒")

    t0 = time.time()
    da = build_with_rule("asis", path("dataset_A.parquet"))
    log(f"[data] A をもう一度作った {len(da):,}行 / {time.time()-t0:.0f}秒")
    t0 = time.time()
    db = build_with_rule("max_ratio", path("dataset_B.parquet"))
    log(f"[data] B（max_ratio）{len(db):,}行 / {time.time()-t0:.0f}秒")
    for d in (da, db):
        d["Date"] = pd.to_datetime(d["Date"])
        d["Code"] = d["Code"].astype(str)

    # 行がそろっているか（選び方は行を増減させない）
    ka = list(zip(fa["Code"], fa["Date"]))
    for name, d in (("A（もう一度）", da), ("B", db)):
        if list(zip(d["Code"], d["Date"])) != ka:
            raise SystemExit(f"{name} の行（銘柄・日付・並び）が lab.frame と違う")
        if not same(d["label"], fa["label"]).all():
            raise SystemExit(f"{name} のラベルが lab.frame と違う")
    feat = [c for c in da.columns if c in fa.columns and c not in ("Code", "Date")]
    redo = [c for c in feat if not same(da[c], fa[c]).all()]
    print(f"  作りが決定的か: いまの作りで2回作ったデータセットの {len(feat)}列のうち、"
          f"値が違う列 {len(redo)}本" + (f" → {redo[:12]}" if redo else "（全列一致）"))

    fb = fa.copy()
    changed = [c for c in feat if not same(db[c], fa[c]).all()]
    for c in changed:
        fb[c] = db[c].to_numpy()
    wrong = [c for c in changed if c not in LVS_COLS]
    if wrong:
        raise SystemExit(f"選び方で変わらないはずの列が変わった: {wrong[:8]}")
    stamp = {"built_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
             "rows": int(len(fa)), "date_max": str(fa["Date"].max().date()),
             "changed_columns": changed, "nondeterministic_columns": redo}
    fa.to_parquet(pa, index=False)
    fb.to_parquet(pb, index=False)
    with open(ps, "w", encoding="utf-8") as fh:
        json.dump(stamp, fh, ensure_ascii=False, indent=1)
    import glob
    for p in glob.glob(path("dataset_*")):     # キャッシュを小さくする（表に入れたので要らない）
        os.remove(p)
    return fa, fb, stamp


def show_diff(fa: pd.DataFrame, fb: pd.DataFrame, stamp: dict, cols: list, cutoff, oof_start) -> dict:
    print("\n■ 0. データの違い（A いまの作り / B 直した作り。行・ラベル・実収益は同じ）")
    if stamp.get("nondeterministic_columns"):
        print(f"  ※ いまの作りで2回作って値が違った列: {stamp['nondeterministic_columns']}")
    d = fa["Date"]
    in_tune = (d <= cutoff).to_numpy()
    in_oof = ((d >= oof_start) & fa["label"].notna()).to_numpy()
    print(f"  行 {len(fa):,}（探索の期間 〜{cutoff.date()}: {int(in_tune.sum()):,} / "
          f"OOF の検証の期間 {oof_start.date()}〜: {int(in_oof.sum()):,}）")
    print(f"  {'列':<22}{'本番の列':>8}{'違う行':>8}{'探索の期間':>10}{'OOF の期間':>10}"
          f"{'A だけ欠測':>10}{'B だけ欠測':>10}")
    out = {}
    changed = stamp.get("changed_columns", [])
    for c in sorted(set(changed) | set(LVS_COLS) | set(LVS_SAME)):
        if c not in fa.columns:
            continue
        diff = ~same(fa[c], fb[c])
        a_nan = pd.isna(fa[c]).to_numpy() & ~pd.isna(fb[c]).to_numpy()
        b_nan = ~pd.isna(fa[c]).to_numpy() & pd.isna(fb[c]).to_numpy()
        out[c] = {"rows": int(diff.sum()), "tune": int((diff & in_tune).sum()),
                  "oof": int((diff & in_oof).sum()), "a_nan": int(a_nan.sum()), "b_nan": int(b_nan.sum()),
                  "in_production": c in cols}
        print(f"  {c:<22}{'○' if c in cols else '':>8}{out[c]['rows']:>8,}{out[c]['tune']:>10,}"
              f"{out[c]['oof']:>10,}{out[c]['a_nan']:>10,}{out[c]['b_nan']:>10,}")
    rows_any = np.zeros(len(fa), dtype=bool)
    for c in changed:
        rows_any |= ~same(fa[c], fb[c])
    print(f"  どれかの列が違う行: {int(rows_any.sum()):,}（{rows_any.mean()*100:.2f}%）/ "
          f"探索の期間 {int((rows_any & in_tune).sum()):,} / OOF の期間 {int((rows_any & in_oof).sum()):,}")
    out["_rows_any"] = int(rows_any.sum())
    return out


# --------------------------------------------------------------------------- #
# 探索（本番の週次実行と同じ関数・条件）
# --------------------------------------------------------------------------- #
def tune(algo: str, arm: str, frame: pd.DataFrame, cols: list, cutoff, n_trials: int,
         stamp: dict, compute: bool = True):
    p = path(f"params_{algo}_{arm}.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            rec = json.load(fh)
        if (rec.get("_n_trials") == n_trials and rec.get("_cutoff") == str(cutoff.date())
                and rec.get("_data") == stamp["built_utc"]):
            return rec
    if not compute:
        return None
    sub = frame[(frame["Date"] <= cutoff) & frame["label"].notna()]
    t0 = time.time()
    if algo == "lgbm":
        log(f"  [{algo} {arm}] 探索（tuning.tune・{n_trials}試行 × {N_SPLITS}分割・{len(sub):,}件）")
        params = tuning.tune(sub, cols, n_trials=n_trials, n_splits=N_SPLITS,
                             embargo_days=T.EMBARGO_DAYS, scheme=CV_SCHEME, model="classifier",
                             verbose=False)
        rec = {"params": tuning.params_for("x", store={"x": params}), "_cv": dict(tuning.LAST_CV)}
    else:
        log(f"  [{algo} {arm}] 探索（tuning_multi.tune・{n_trials}試行 × {N_SPLITS}分割・{len(sub):,}件・"
            f"前処理 {TM.preprocess_version(algo) or 'なし'}）")
        TM.STUDY_DB = path(f"optuna_{arm}.db")   # 腕ごとに分ける（同じ study 名になるため）
        rec = TM.tune(algo, sub, cols, n_trials=n_trials, n_splits=N_SPLITS, verbose=False)
    rec["_seconds"] = round(time.time() - t0)
    rec["_n_trials"] = n_trials
    rec["_cutoff"] = str(cutoff.date())
    rec["_data"] = stamp["built_utc"]
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1, default=float)
    cv = rec["_cv"]
    log(f"  [{algo} {arm}] {rec['_seconds']}秒 / CV PR-AUC {cv['mean_pr_auc']:.4f}（±{cv['std']:.4f}）"
        f" / ROC {cv['mean_roc_auc']:.4f}")
    return rec


# --------------------------------------------------------------------------- #
# out-of-fold
# --------------------------------------------------------------------------- #
def oof(algo: str, data: str, frame: pd.DataFrame, cols: list, params: dict, shift: int, seeds,
        compute: bool = True):
    """
    データ（A / B）・パラメータ・ずらし・種ごとの out-of-fold（種の平均）。保存済みなら読む。
    compute=False なら無いとき None。名前は腕でなく「データ × パラメータ」で付けるので、A と B の探索が
    同じパラメータを選んだときは、B と C（同じデータ・同じパラメータ）が同じ計算を共有する。
    """
    ph = params_hash(params)
    files = [path(f"{algo}_d{data}_{ph}_sh{shift}_s{sd}.parquet") for sd in seeds]
    if not compute and not all(os.path.exists(f) for f in files):
        return None
    folds = E41.folds_for(frame["Date"], shift)
    parts = []
    for sd, f in zip(seeds, files):
        if os.path.exists(f):
            parts.append(pd.read_parquet(f))
            continue
        t0 = time.time()
        o = E41.oof_folds(algo, frame, cols, params, sd, folds)
        o.to_parquet(f, index=False)
        parts.append(o)
        log(f"    {algo} データ{data} ずらし{shift}か月 種{sd}: {len(o):,}件 / {time.time()-t0:.0f}秒")
    o = average(parts)
    o["Date"] = pd.to_datetime(o["Date"])
    o["Code"] = o["Code"].astype(str)
    return o


def pair(name: str, a: np.ndarray, b: np.ndarray) -> tuple:
    d = b - a
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
    line = (f"  {name:<20}{a.mean():>9.4f}{b.mean():>9.4f}{d.mean():>+10.4f}{se:>9.4f}"
            f"{int((d > 0).sum()):>5}/{len(d):<4}{int((d == 0).sum()):>6}")
    return line, {"n": int(len(d)), "mean_diff": float(d.mean()), "se": float(se),
                  "wins": int((d > 0).sum()), "ties": int((d == 0).sum())}


def judge(stats: dict, algos) -> dict:
    """
    先に決めた判定。stats は「{algo}_pr_C-A」→ pair() の集計。木3モデルのうち NEED 以上で
    z = 平均 / SE > Z_FLOOR なら「下がらない」。SE が 0 か欠けたモデルは、平均が負でなければ通す。
    """
    per = {}
    for a in algos:
        st = stats.get(f"{a}_pr_C-A")
        if st is None:
            continue
        m, se = st["mean_diff"], st["se"]
        z = m / se if se and np.isfinite(se) and se > 0 else (0.0 if m >= 0 else -np.inf)
        per[a] = {"mean": m, "se": se, "z": float(z), "ok": bool(z > Z_FLOOR)}
    done = [a for a in JUDGE_ALGOS if a in per]
    n_ok = sum(per[a]["ok"] for a in done)
    out = {"per_model": per, "judged": done, "n_ok": n_ok, "need": NEED,
           "complete": len(done) == len(JUDGE_ALGOS)}
    out["not_worse"] = bool(out["complete"] and n_ok >= NEED)
    return out


def run(algo: str, frames: dict, cols: list, cutoff, n_trials: int, stamp: dict, shifts: list,
        compute: bool) -> dict | None:
    """1モデルぶん。compute=False なら保存済みだけで表を作る（そろっていなければ None）。"""
    recs = {}
    for arm in ("A", "B"):
        recs[arm] = tune(algo, arm, frames[arm], cols, cutoff, n_trials, stamp, compute)
        if recs[arm] is None:
            return None
    params = {arm: recs[PARAMS_OF[arm]]["params"] for arm in ARMS}
    prod = {}
    for arm in ARMS:
        prod[arm] = oof(algo, DATA_OF[arm], frames[DATA_OF[arm]], cols, params[arm], 0, (PROD_SEED,), compute)
        if prod[arm] is None:
            return None
    wins = {}
    for sh in shifts:
        for arm in ARMS:
            o = oof(algo, DATA_OF[arm], frames[DATA_OF[arm]], cols, params[arm], sh, SEEDS[algo], compute)
            if o is None:
                return None
            wins[(sh, arm)] = AB.auc_by_window(o)
    return {"recs": recs, "params": params, "prod": prod, "wins": wins}


def report(results: dict, shifts: list, diff: dict) -> dict:
    algos = [a for a in ALGOS if results.get(a)]
    missing = [a for a in ALGOS if not results.get(a)]
    print("\n" + "=" * 78)
    print(f"結果のそろったモデル: {', '.join(algos) or 'なし'}"
          + (f" / まだ: {', '.join(missing)}" if missing else ""))
    summary = {"data": diff, "tuning": {}, "production_oof": {}, "windows": {}}

    print("\n■ 1. 探索の CV（層別5分割。楽観側に出る。パラメータ選び用）")
    print(f"  {'':<7}{'腕':<4}{'PR-AUC':>8}{'±SD':>8}{'ROC':>8}{'秒':>6}  分割ごとの PR-AUC / パラメータ")
    for a in algos:
        r = results[a]
        for arm in ("A", "B"):
            cv = r["recs"][arm]["_cv"]
            fs = cv.get("fold_scores") or []
            print(f"  {a:<7}{arm:<4}{cv['mean_pr_auc']:>8.4f}{cv['std']:>8.4f}{cv['mean_roc_auc']:>8.4f}"
                  f"{r['recs'][arm].get('_seconds', 0):>6}  " + " / ".join(f"{v:.4f}" for v in fs))
            summary["tuning"][f"{a}_{arm}"] = {k: cv.get(k) for k in
                                               ("mean_pr_auc", "std", "mean_roc_auc", "fold_scores")}
        pa, pb = r["recs"]["A"]["params"], r["recs"]["B"]["params"]
        fa = r["recs"]["A"]["_cv"].get("fold_scores") or []
        fb = r["recs"]["B"]["_cv"].get("fold_scores") or []
        if fa and len(fa) == len(fb):
            d = np.array(fb) - np.array(fa)
            print(f"  {a:<7}B−A {d.mean():>+8.4f}{'':>8}"
                  f"{r['recs']['B']['_cv']['mean_roc_auc'] - r['recs']['A']['_cv']['mean_roc_auc']:>+8.4f}"
                  f"{'':>6}  分割ごと " + " / ".join(f"{v:+.4f}" for v in d)
                  + f"（B が上 {(d > 0).sum()}/{len(d)}）")
        print(f"  {'':<7}選ばれたパラメータ: " + ("A と B で同じ" if params_hash(pa) == params_hash(pb)
                                              else f"A {short(pa)} / B {short(pb)}"))

    print("\n■ 2. 本番と同じ作りの out-of-fold（36/6/6か月・エンバーゴ20営業日・ずらし0・種42）")
    print(f"  {'':<7}{'腕':<4}{'PR-AUC':>8}{'リフト':>7}{'ROC':>8}{'日内':>8}{'上位10%超過':>12}{'勝窓':>7}{'最悪':>9}")
    for a in algos:
        ms = {}
        for arm in ARMS:
            m = metrics(results[a]["prod"][arm])
            ms[arm] = m
            summary["production_oof"][f"{a}_{arm}"] = {k: float(v) for k, v in m.items()}
            print(f"  {a:<7}{arm:<4}{m['pr_auc']:>8.4f}{m['lift']:>6.2f}x{m['roc_auc']:>8.4f}"
                  f"{m['day_auc']:>8.4f}{m['ret_o1_20_mean']:>+10.2f}pt"
                  f"{int(m['ret_o1_20_won']):>4}/{int(m['ret_o1_20_n']):<2}{m['ret_o1_20_worst']:>+8.2f}pt")
        for x, y in PAIRS:
            print(f"  {a:<7}{y}−{x} {ms[y]['pr_auc'] - ms[x]['pr_auc']:>+8.4f}{'':>7}"
                  f"{ms[y]['roc_auc'] - ms[x]['roc_auc']:>+8.4f}{ms[y]['day_auc'] - ms[x]['day_auc']:>+8.4f}"
                  f"{ms[y]['ret_o1_20_mean'] - ms[x]['ret_o1_20_mean']:>+10.2f}pt")

    rows = []
    for a in algos:
        for sh in shifts:
            w = None
            for arm in ARMS:
                x = results[a]["wins"][(sh, arm)].rename(columns={"pr": f"pr_{arm}", "roc": f"roc_{arm}"})
                w = x if w is None else w.merge(x, on="fold")
            for _, r in w.iterrows():
                rows.append({"algo": a, "shift": sh, "fold": int(r["fold"]),
                             **{f"{m}_{arm}": float(r[f"{m}_{arm}"]) for m in ("pr", "roc") for arm in ARMS}})
    s = pd.DataFrame(rows)
    if len(s):
        s.to_csv(path("auc_by_window.csv"), index=False)
        print(f"\n■ 3. 窓ごと（境界を {'/'.join(map(str, shifts))}か月ずらした{len(shifts)}通り。"
              "logit は種1つ、ほかは種3つの平均）")
        print(f"  {'':<20}{'前':>9}{'後':>9}{'差の平均':>10}{'SE':>9}{'上の窓':>9}{'同じ':>6}")
        for a in algos:
            g = s[s["algo"] == a]
            for met, nm in (("pr", "PR"), ("roc", "ROC")):
                for x, y in PAIRS:
                    line, st = pair(f"{a} {nm} {y}−{x}", g[f"{met}_{x}"].to_numpy(), g[f"{met}_{y}"].to_numpy())
                    print(line)
                    summary["windows"][f"{a}_{met}_{y}-{x}"] = st

    v = judge(summary["windows"], algos)
    summary["judge"] = v
    print(f"\n■ 4. 先に決めた判定（窓の PR-AUC の C−A。z > {Z_FLOOR:g} のモデルが木3つのうち {NEED}つ以上で「下がらない」）")
    for a in algos:
        p = v["per_model"].get(a)
        if p is None:
            continue
        ref = "（参考）" if a not in JUDGE_ALGOS else ""
        print(f"  {a:<7}C−A {p['mean']:>+8.4f} ± {p['se']:.4f}  z {p['z']:>+6.2f}  "
              f"{'○' if p['ok'] else '×'}{ref}")
    if v["complete"]:
        print(f"  → 木3モデル中 {v['n_ok']} が線より上 → "
              + ("精度は下がらない（本番の既定を max_ratio に変える案を出す）" if v["not_worse"]
                 else "下がっている恐れ（本番は変えない案を出す）") + "。決めるのは運用者")
    else:
        print(f"  → まだ判定しない（そろった木のモデル: {', '.join(v['judged']) or 'なし'}）")
    with open(path("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=float)
    return summary


#: 表に出さないパラメータ（どの探索でも同じ値）
_FIXED_KEYS = {"objective", "boosting_type", "n_jobs", "verbose", "random_state", "subsample_freq"}


def short(p: dict) -> str:
    """パラメータを短く（小数は有効4桁）。"""
    def fmt(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)
    return "{" + ", ".join(f"{k} {fmt(v)}" for k, v in sorted(p.items()) if k not in _FIXED_KEYS) + "}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験145: 大量保有の同じ日の選び方を決めた直しの前後")
    ap.add_argument("--algos", default=",".join(ALGOS), help="この回に計算するモデル")
    ap.add_argument("--n-trials", type=int, default=50)
    ap.add_argument("--shifts", default="0,2,4")
    ap.add_argument("--rebuild", action="store_true", help="データの表を作り直す（以前の結果は使えなくなる）")
    args = ap.parse_args(argv)
    algos = [a for a in args.algos.split(",") if a]
    bad = [a for a in algos if a not in ALGOS]
    if bad:
        raise SystemExit(f"知らないモデル: {bad}")
    shifts = [int(x) for x in args.shifts.split(",") if x.strip()]
    cols = F.columns(F.DEFAULT_PRESET)

    print("=" * 78)
    print("実験145 大量保有の同じ日の選び方（保有割合がいちばん大きい報告書）の前後（5分割 CV の探索 + OOF + 32窓）")
    print(f"  列: {F.DEFAULT_PRESET} {len(cols)}列 指紋 {F.signature(cols)} / 本番の既定 {EX.LVS_SAME_DAY}")
    for arm in ARMS:
        print(f"  {LABELS[arm]}")
    print(f"  この回に計算: {', '.join(algos)} / 探索 {args.n_trials}試行 × {N_SPLITS}分割（{CV_SCHEME}）/ "
          f"窓のずらし {shifts}か月 / 種 {SEEDS}")
    print("=" * 78)

    fa, fb, stamp = prepare(args.rebuild)
    for f in (fa, fb):
        f["Date"] = pd.to_datetime(f["Date"])
        f["Code"] = f["Code"].astype(str)
    miss = [c for c in cols if c not in fa.columns]
    if miss:
        raise SystemExit(f"データに無い列: {miss[:8]}")
    cutoff, _, _ = T.holdout_bounds(fa["Date"], T.HOLDOUT_MONTHS, T.EMBARGO_DAYS)
    oof_start = pd.Timestamp(min(f.test_start for f in E41.folds_for(fa["Date"], 0)))
    diff = show_diff(fa, fb, stamp, cols, cutoff, oof_start)
    frames = {"A": fa, "B": fb}

    results = {}
    for a in ALGOS:
        t0 = time.time()
        results[a] = run(a, frames, cols, cutoff, args.n_trials, stamp, shifts, compute=a in algos)
        if a in algos:
            log(f"[{a}] {time.time()-t0:.0f}秒")
    report(results, shifts, diff)
    log(f"記録: {OOF_DIR}/e145_*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
