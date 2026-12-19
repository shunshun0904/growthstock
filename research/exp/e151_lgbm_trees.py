#!/usr/bin/env python3
"""
実験151: +10% の lgbm（本番の基準モデル）を、木500本・Optuna 100試行（学習率 0.002〜0.12）で探索し直すと、今の作り
（木200本・50試行・学習率 0.01〜0.2）より良くなるか（docs/MODEL_ADOPTION_RULES.md §125）。検証だけ。本番は変えない。

経緯: 運用者の問い（2026-12-13）「特徴量もデータ数もだいぶ増えてきたので、n_estimator を1000にするというのはどうですか？
そのうえでハイパーパラメータをチューニング。optuna の回数も100に増やすなど。金曜深夜〜日曜の深夜まで丸2日あるので」。
選択（AskUserQuestion）は「lgbm の +10% モデルのみで、500本100試行でお願いします。学習率の範囲も少し広めでお願いします」、
比べる列は「420列で両方探索し直す（推奨）」、学習率は「0.002〜0.12（推奨）」、判定は「上がるか（平均が正・過半）（推奨）」。
（2026-09-25 にも500本を試したが、週次のジョブに収まらない見込みで全モデル200本に戻した。§12）

腕（同じ420列・同じ行・同じ窓。探索の条件だけが違う）
  A  今の作り: 木200本・50試行・学習率 tuning.lr_range(200)（0.01〜0.2）。12/19 の週次が420列でやる探索と同じ条件
  B  新しい作り: 木500本・100試行・学習率 0.002〜0.12（学習率 × 本数 = 1〜60。運用者の「少し広め」）
列は 12/19 から本番に入る420列（今の373列 + EDINET の core+mcap 47列。年次の値は提出日の125日後から。§124）。
探索は本番の週次と同じ tuning.tune（year_cap_date の5分割・目的関数 PR-AUC。ホールドアウトより前の行）。
評価は実験145 と同じ: 本番と同じ作りの窓（36/6/6か月・エンバーゴ20営業日）を 0/2/4か月ずらした33窓 × 種3つの平均。

**先に決めた判定（2026-12-13。結果を見てから変えない）**: 窓ごとの PR-AUC の差 D = B − A の平均が正で、B が上の窓が過半
（n//2 + 1 以上）なら「上がる」→ 本番の +10% の lgbm を500本・100試行・学習率 0.002〜0.12 にする案を出す（週次の時間の
見積りと一緒に）。そうでなければ今の作りのまま。決めるのは運用者。SE・z・同じ窓の数は参考に並べる。

段取り（Run Experiment。置き場は research/_data/oof/e151/。actions/cache で次の回に引き継ぐ）
  exp=e151_lgbm_trees.py              表を作り、A・B を探索し、窓を回して判定まで（時間切れなら同じ args でもう1回）
  試運転: args="--trials-a 2 --trials-b 2 --shifts 0 --seeds 42"

ログには件数・割合・日付・精度・時間だけを出す（銘柄・財務の値は出さない）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
sys.path.insert(0, RESEARCH)
sys.path.insert(0, HERE)
import e146_old_data as E146  # noqa: E402
import e150_edinet_rest as E150  # noqa: E402
import edinet_features as EDF  # noqa: E402
import features as F  # noqa: E402
import lab  # noqa: E402
import train_model as T  # noqa: E402
import tuning  # noqa: E402
import e41_stop_loss as E41  # noqa: E402
from e25_auc_noise import average  # noqa: E402

TAG = "e151"
DATA_DIR = lab.DATA_DIR
CACHE = os.path.join(DATA_DIR, "oof", TAG)
BASE_DATASET = os.path.join(DATA_DIR, "dataset.parquet")
ARMS = ("A", "B")
#: A は回したときの本番の 200本（tuning.SEARCH_N_ESTIMATORS は 2026-12-19 から 500。回し直しても同じ実験になるように書く）
TREES = {"A": 200, "B": 500}
TRIALS = {"A": 50, "B": 100}
#: 学習率の探索範囲。A は今の決まり（本数に合わせる。200本で 0.01〜0.2）、B は運用者の選択「0.002〜0.12」
LR = {"A": tuning.lr_range(200), "B": (0.002, 0.12)}
LABELS = {"A": "A 今の作り（200本・50試行）", "B": "B 新しい作り（500本・100試行）"}
N_SPLITS = 5
SEEDS = (42, 7, 123)
SHIFTS = (0, 2, 4)
BUDGET_MIN = 280.0
T0 = time.time()

log = E146.log


def cpath(name: str) -> str:
    return os.path.join(CACHE, name)


def elapsed_min() -> float:
    return (time.time() - T0) / 60.0


def lr_bounds(arm: str) -> tuple:
    lo, hi = LR[arm]
    return (float(lo), float(hi))


# --------------------------------------------------------------------------- #
# 表（420列）
# --------------------------------------------------------------------------- #
def build_frame(base: pd.DataFrame, fin: pd.DataFrame) -> tuple[pd.DataFrame, list, dict]:
    """学習データに core+mcap 47列（提出日の ED_LAG_DAYS 日後から）を足した表と列（373 + 47）。行と順番は変えない。"""
    cols = E146.columns()
    ed = E150.ed_columns()
    att = EDF.attach(base, EDF.feature_frame(EDF.annual_panel(fin, lag_days=E150.ED_LAG_DAYS)))
    if len(att) != len(base) or not att[["Date", "Code"]].reset_index(drop=True).equals(
            base[["Date", "Code"]].reset_index(drop=True)):
        raise SystemExit("EDINET の列を付けたら行か順番が変わった")
    out = base.copy()
    for x in ed:
        out[x] = pd.to_numeric(att[x], errors="coerce").astype(float).to_numpy()
    cov = att["ed_fiscal_year"].notna()
    info = {"rows": int(len(out)), "cols": len(cols), "ed": len(ed), "covered": int(cov.sum()),
            "covered_pct": round(float(cov.mean()) * 100, 1), "lag_days": E150.ED_LAG_DAYS}
    return out, cols + ed, info


def prepare(rebuild: bool = False) -> tuple[pd.DataFrame, list, dict]:
    """1回目に表を作って置き、以降の回はそれを使う（探索・窓の結果を同じ表で積み上げるため）。"""
    os.makedirs(CACHE, exist_ok=True)
    pf, ps = cpath("frame.parquet"), cpath("stamp.json")
    if not rebuild and os.path.exists(pf) and os.path.exists(ps):
        with open(ps, encoding="utf-8") as fh:
            stamp = json.load(fh)
        frame = E146.load_dataset(pf)
        log(f"[data] 1回目に作った表を使う（{stamp['built_utc']} 作成・{stamp['rows']:,}行・列 {stamp['cols']} + "
            f"{stamp['ed']}）")
        return frame, stamp["columns"], stamp
    if not os.path.exists(BASE_DATASET):
        raise SystemExit(f"学習データが無い: {BASE_DATASET}（Run Experiment の Build dataset の後で回す）")
    if not os.path.exists(EDF.FIN):
        raise SystemExit(f"{EDF.FIN} が無い（fetch-edinetdb.yml の成果物。Release data-raw の edinet_*）")
    base = E146.load_dataset(BASE_DATASET)
    E146.check_label(base, "学習データ")
    frame, cols, info = build_frame(base, EDF.load_fin(EDF.FIN))
    stamp = {"built_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), **info,
             "date_max": str(frame["Date"].max().date()), "features_sig": F.signature(cols), "columns": cols}
    frame.to_parquet(pf, index=False)
    with open(ps, "w", encoding="utf-8") as fh:
        json.dump(stamp, fh, ensure_ascii=False, indent=1)
    log(f"[data] 表を作った: {info['rows']:,}行・列 {info['cols']} + {info['ed']}（{F.signature(cols)}）・EDINET の値が付いた行 "
        f"{info['covered']:,}（{info['covered_pct']}%）・年次の値は提出日の{info['lag_days']}日後から")
    return frame, cols, stamp


# --------------------------------------------------------------------------- #
# 探索（本番の週次と同じ tuning.tune。本数・試行数・学習率の範囲だけ腕で変える）
# --------------------------------------------------------------------------- #
def tune_key(arm: str, cutoff, stamp: dict) -> dict:
    return {"trees": int(TREES[arm]), "trials": int(TRIALS[arm]), "lr": list(lr_bounds(arm)), "cutoff": str(cutoff.date()),
            "data": stamp["built_utc"], "sig": stamp["features_sig"]}


def tune_arm(arm: str, frame: pd.DataFrame, cols: list, cutoff, stamp: dict, compute: bool = True):
    """腕の探索（保存済みで条件が同じなら読む）。compute=False で無ければ None。"""
    p = cpath(f"params_{arm}.json")
    key = tune_key(arm, cutoff, stamp)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            rec = json.load(fh)
        if rec.get("_key") == key:
            return rec
    if not compute:
        return None
    sub = frame[(frame["Date"] <= cutoff) & frame["label"].notna()]
    log(f"  [{arm}] 探索（tuning.tune・木 {TREES[arm]}本・{TRIALS[arm]}試行 × {N_SPLITS}分割・学習率 "
        f"{lr_bounds(arm)[0]:g}〜{lr_bounds(arm)[1]:g}・{len(sub):,}件）")
    t0 = time.time()
    params = tuning.tune(sub, cols, n_trials=TRIALS[arm], n_splits=N_SPLITS, embargo_days=T.EMBARGO_DAYS,
                         scheme=tuning.PRODUCTION_CV, model="classifier", n_estimators=TREES[arm],
                         lr_bounds=lr_bounds(arm), verbose=False)
    if int(params.get("n_estimators", -1)) != int(TREES[arm]):
        raise SystemExit(f"{arm}: 探索の結果の木の本数 {params.get('n_estimators')} が {TREES[arm]} でない")
    rec = {"params": tuning.params_for("x", store={"x": params}), "_cv": dict(tuning.LAST_CV),
           "_seconds": round(time.time() - t0), "_key": key}
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1, default=float)
    cv = rec["_cv"]
    log(f"  [{arm}] {rec['_seconds']}秒 / CV PR-AUC {cv['mean_pr_auc']:.4f}（±{cv['std']:.4f}）/ ROC {cv['mean_roc_auc']:.4f}"
        f" / 学習率 {rec['params'].get('learning_rate', float('nan')):.4f}")
    return rec


# --------------------------------------------------------------------------- #
# 窓（本番と同じ作りの out-of-fold を 0/2/4か月ずらす）
# --------------------------------------------------------------------------- #
def oof_unit(arm: str, frame: pd.DataFrame, cols: list, params: dict, shift: int, seed: int,
             compute: bool = True):
    f = cpath(f"oof_{arm}_{E146.sha(params)}_sh{shift}_s{seed}.parquet")
    if os.path.exists(f):
        return pd.read_parquet(f)
    if not compute:
        return None
    t0 = time.time()
    o = E41.oof_folds("lgbm", frame, cols, params, seed, E41.folds_for(frame["Date"], shift))
    o.to_parquet(f, index=False)
    log(f"    {arm} ずらし{shift}か月 種{seed}: {o['fold'].nunique()}窓・{len(o):,}件 / {time.time() - t0:.0f}秒")
    return o


def window_table(oofs: dict, shifts) -> pd.DataFrame:
    """腕ごと・ずらしごとに種のスコアを平均し、窓ごとの PR-AUC を並べる（列 A・B。窓の鍵は (ずらし, 窓)）。"""
    rows = []
    for sh in shifts:
        per = {}
        for arm in ARMS:
            parts = oofs.get((arm, sh))
            if not parts:
                break
            per[arm] = average(parts)
        if len(per) != len(ARMS):
            continue
        key = ["Date", "Code", "fold"]
        if not per["B"][key].reset_index(drop=True).equals(per["A"][key].reset_index(drop=True)):
            raise SystemExit(f"腕 B の採点した行が A と違う（ずらし {sh}）")
        wa = E146.window_metric("lgbm", per["A"]).rename(columns={"metric": "A", "n": "n_A"})
        wb = E146.window_metric("lgbm", per["B"]).rename(columns={"metric": "B", "n": "n_B"})
        w = wa.merge(wb, on="fold", how="outer")
        w["shift"] = sh
        rows.append(w)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["fold", "A", "B", "shift"])


def judge_up(d) -> dict:
    """先に決めた判定: 平均 D = B − A > 0 かつ B が上の窓が過半（n//2 + 1 以上）なら「上がる」。SE・z は参考。"""
    d = np.asarray(d, dtype=float)
    j = E146.judge_strict(d)
    z = float(j["mean"] / j["se"]) if j["n"] > 1 and np.isfinite(j["se"]) and j["se"] > 0 else float("nan")
    out = {"n": j["n"], "mean": j["mean"], "se": j["se"], "z": z, "wins": j["wins"], "need": j["need"],
           "ties": int((d == 0).sum()), "positive": j["positive"], "majority": j["majority"]}
    out["up"] = bool(j["n"] > 0 and out["positive"] and out["majority"])
    return out


def short(params: dict) -> str:
    skip = {"objective", "boosting_type", "n_jobs", "verbose", "random_state", "subsample_freq"}
    return ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                     for k, v in sorted(params.items()) if k not in skip)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験151: +10% の lgbm を500本・100試行で探索し直すと良くなるか")
    ap.add_argument("--trials-a", type=int, default=TRIALS["A"])
    ap.add_argument("--trials-b", type=int, default=TRIALS["B"])
    ap.add_argument("--shifts", default=",".join(map(str, SHIFTS)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budget", type=float, default=BUDGET_MIN, help="新しい計算を始めてよい時間（分）")
    ap.add_argument("--rebuild", action="store_true", help="表を作り直す（以前の結果は使えなくなる）")
    args = ap.parse_args(argv)
    TRIALS["A"], TRIALS["B"] = int(args.trials_a), int(args.trials_b)
    shifts = [int(x) for x in args.shifts.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    print("=" * 78)
    print("実験151 +10% の lgbm を木500本・100試行（学習率 0.002〜0.12）で探索し直すと良くなるか")
    for arm in ARMS:
        print(f"  {LABELS[arm]}: 木 {TREES[arm]}本・{TRIALS[arm]}試行・学習率 {lr_bounds(arm)[0]:g}〜{lr_bounds(arm)[1]:g}")
    print(f"  窓のずらし {shifts}か月 / 種 {seeds} / 上限 {args.budget:g}分")
    print("=" * 78)
    frame, cols, stamp = prepare(args.rebuild)
    cutoff, _, _ = T.holdout_bounds(frame["Date"], T.HOLDOUT_MONTHS, T.EMBARGO_DAYS)
    log(f"[data] 探索の期間 〜{cutoff.date()}（{int(((frame['Date'] <= cutoff) & frame['label'].notna()).sum()):,}件）")
    done_all = True
    recs = {}
    for arm in ARMS:
        if tune_arm(arm, frame, cols, cutoff, stamp, compute=False) is None and elapsed_min() > args.budget:
            done_all = False
            continue
        recs[arm] = tune_arm(arm, frame, cols, cutoff, stamp)
    oofs: dict = {}
    for arm in ARMS:
        if arm not in recs:
            continue
        for sh in shifts:
            for sd in seeds:
                o = oof_unit(arm, frame, cols, recs[arm]["params"], sh, sd, compute=elapsed_min() < args.budget)
                if o is None:
                    done_all = False
                    continue
                oofs.setdefault((arm, sh), []).append(o)
    complete = done_all and all(len(oofs.get((arm, sh), [])) == len(seeds) for arm in ARMS for sh in shifts)
    summary = {"stamp": {k: v for k, v in stamp.items() if k != "columns"}, "cutoff": str(cutoff.date()),
               "arms": {arm: {"trees": TREES[arm], "trials": TRIALS[arm], "lr": list(lr_bounds(arm))} for arm in ARMS}}
    print("\n■ 1. 探索（year_cap_date の5分割。楽観側に出る。パラメータ選び用）")
    for arm, rec in recs.items():
        cv = rec["_cv"]
        summary["arms"][arm].update({"seconds": rec["_seconds"], "cv_pr_auc": cv.get("mean_pr_auc"),
                                     "params": rec["params"]})
        print(f"  {arm}: CV PR-AUC {cv['mean_pr_auc']:.4f}（±{cv['std']:.4f}）/ ROC {cv['mean_roc_auc']:.4f} / 探索 "
              f"{rec['_seconds'] / 60:.1f}分")
        print(f"     {short(rec['params'])}")
    if complete:
        w = window_table(oofs, shifts).dropna(subset=list(ARMS))
        j = judge_up((w["B"] - w["A"]).to_numpy())
        summary["windows"] = {"A": float(w["A"].mean()), "B": float(w["B"].mean()), "judge": j}
        print(f"\n■ 2. 窓ごと（{len(w)}窓。境界を {'/'.join(map(str, shifts))}か月ずらし、種 {len(seeds)}つの平均）")
        print(f"  PR-AUC A {w['A'].mean():.4f} / B {w['B'].mean():.4f} / B−A {j['mean']:+.4f}（SE {j['se']:.4f}・"
              f"z {j['z']:+.2f}）/ B が上の窓 {j['wins']}/{j['n']}（{j['need']} 以上）/ 同じ窓 {j['ties']}")
        print("\n■ 3. 判定（§125。回す前に決めた: 平均が正・B が上の窓が過半）")
        print(f"  平均 {'○' if j['positive'] else '×'} / 過半 {'○' if j['majority'] else '×'} → "
              + ("「上がる」: 本番の +10% の lgbm を500本・100試行・学習率 0.002〜0.12 にする案を出す（決めるのは運用者）"
                 if j["up"] else "「上がる」とは言えない: 今の作りのまま"))
        w.to_csv(cpath("windows.csv"), index=False)
    summary["complete"] = bool(complete)
    summary["minutes"] = round(elapsed_min(), 1)
    with open(cpath("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    log("すべてそろった" if complete else f"時間切れで止めた（{elapsed_min():.0f}分）。同じ args でもう一度回すと続きから")
    return 0


if __name__ == "__main__":
    sys.exit(main())
