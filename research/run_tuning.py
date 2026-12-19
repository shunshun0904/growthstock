#!/usr/bin/env python3
"""
LightGBM のハイパーパラメータを探索して保存する。

探索に使う期間を「ホールドアウトより前」に限る。
ここを間違えるとリークし、以降の評価がすべて無効になるので、
境界は train_model.holdout_bounds から機械的に導く（手で書かない）。

    |--- 探索に使ってよい ---|--エンバーゴ--|--- ホールドアウト(直近1年) ---|
                            ↑ ここで打ち切る

以前はウォークフォワードの最初のフォールドの訓練終了日で打ち切っていた。
それだと min_train_months（根拠のない36という数字）が探索に使える
データ量を決めてしまい、実測で 2018-07〜2021-07 の約2割しか使えていなかった。
ホールドアウト方式なら直前までの全期間が使える。

結果は research/_data/lgbm_params.json に保存し、
単一分割（train_model.py）とウォークフォワード（walkforward.py）が共有する。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F  # noqa: E402
import tuning  # noqa: E402
import tune_budget as TB  # noqa: E402
import label_specs as LS
from train_model import (  # noqa: E402
    DATA_DIR, EMBARGO_DAYS, HOLDOUT_MONTHS, holdout_bounds,
)
from walkforward import DEFAULT_PRESETS  # noqa: E402


def tuning_cutoff(dates: pd.Series, args) -> pd.Timestamp:
    """
    探索に使ってよい最終日。ホールドアウト開始日からエンバーゴぶん戻した日。

    学習側（train_model.holdout_split）と同じ関数から取るので、
    ホールドアウトの長さを変えても片方だけずれることがない。
    """
    train_end, _, _ = holdout_bounds(dates, args.holdout_months, EMBARGO_DAYS)
    return train_end


def plan_for(prev: Optional[dict], cols: List[str], label_spec, scheme: str, objective: str,
             model: str) -> "TB.Plan":
    """
    その週の試行回数と、1試行目に測る前回の最良（tune_budget）。前回の記録（lgbm_params.json の同じ鍵）と比べて、
    列・目的変数・木の本数・分割・目的関数・モデルの型が同じで、前回の最良が今の探索の範囲の中なら 25試行（前回の最良から）、
    どれかが違えば（列が変わった週など）100試行。
    """
    lo, hi = tuning.lr_range(tuning.SEARCH_N_ESTIMATORS)
    dists = TB.space_of(lambda t: tuning.lgbm_space(t, lo, hi))
    prev = prev or {}
    cv = prev.get("_cv", {}) or {}
    prev_params = {k: v for k, v in prev.items() if not k.startswith("_")} or None
    checks = [("列", prev.get("_features_sig"), F.signature(cols)),
              ("目的変数の定義", cv.get("label_spec"), label_spec),
              ("木の本数", cv.get("n_estimators"), tuning.SEARCH_N_ESTIMATORS),
              ("分割", cv.get("scheme"), scheme),
              ("目的関数", cv.get("objective", "pr_auc"), objective),
              ("モデルの型", cv.get("model", "classifier"), model)]
    return TB.plan(prev_params, checks, dists)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="LightGBM のパラメータ探索")
    ap.add_argument("--dataset", default=os.path.join(DATA_DIR, "dataset.parquet"))
    ap.add_argument("--n-trials", type=int, default=None,
                    help="試行回数。省くと週次の決め方（tune_budget: 初回・列やラベルが変わった週は100、ほかは前回の最良から30。"
                         "環境変数 TUNE_FULL=1 なら100）。数を渡すと前回の最良からは始めない（実験用）")
    ap.add_argument("--features", nargs="*", default=None,
                    help=f"探索するプリセット。既定: {' '.join(DEFAULT_PRESETS)}")
    ap.add_argument("--holdout-months", type=int, default=HOLDOUT_MONTHS,
                    help="評価用に取り分ける直近の月数。ここより後は探索に使わない")
    ap.add_argument("--n-splits", type=int, default=5,
                    help="探索の評価に使う分割の数")
    ap.add_argument("--cv", choices=list(tuning.SCHEMES), default=tuning.PRODUCTION_CV,
                    help="分割方式。year_cap_date=年×時価総額帯で層別・日付単位で分割（既定・本番） / "
                         "walkforward=本番の窓と同じ前進分割（候補。実験73 で検証中） / "
                         "year=年で層別 / year_cap=年×時価総額帯 / cap=時価総額帯のみ / "
                         "timeseries=時系列（件数で等分）")
    ap.add_argument("--model", choices=["classifier", "ranker"],
                    default="classifier",
                    help="classifier=pointwise（既定） / ranker=LTR（lambdarank）。"
                         "ranker は --cv year_cap_date か walkforward（日付単位）が必須")
    ap.add_argument("--objective", choices=list(tuning.OBJECTIVES), default=tuning.PRODUCTION_OBJECTIVE,
                    help="探索の目的関数（分割の平均）。pr_auc=PR-AUC（既定・本番） / lift=PR-AUC ÷ 正例率 / "
                         "excess=PR-AUC − 正例率（§32。前進分割で窓の重みをそろえる候補）")
    args = ap.parse_args(argv)

    # 学習データと同じ (Date, Code) の順（build_dataset.canonical_order）。日付だけの
    # 並べ替えは安定でなく、同じ日の中の並びが入力しだいで変わる
    df = (pd.read_parquet(args.dataset)
          .sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True))
    if args.model == "classifier":
        LS.check_training_frame(df, "lgbm")
    dates = pd.to_datetime(df["Date"])

    cutoff = tuning_cutoff(dates, args)
    tune_df = df[dates <= cutoff]
    print(f"[load] 全体 {len(df):,}件 / {dates.min().date()} 〜 {dates.max().date()}")
    print(f"[tune] 探索に使う期間: 〜{cutoff.date()} ({len(tune_df):,}件 "
          f"/ 正例率 {tune_df['label'].mean()*100:.2f}%)")
    print(f"[tune] これ以降は一切見ない（ホールドアウトより前で打ち切り）")
    if len(tune_df) == 0 or tune_df["label"].nunique() < 2:
        raise SystemExit("探索期間に両クラスが揃いません")

    presets = args.features or DEFAULT_PRESETS
    store = tuning.load_params()
    t0 = time.time()
    for i, preset in enumerate(presets, 1):
        cols = [c for c in F.columns(preset) if c in df.columns]
        missing = [c for c in F.columns(preset) if c not in df.columns]
        if missing:
            print(f"[skip] {preset}: 列がありません {missing[:3]}...")
            continue
        el = time.time() - t0
        print(f"\n[{i}/{len(presets)}] {preset} ({len(cols)}列) "
              f"— 経過 {el/60:.1f}分")
        # LTR は同じ特徴量セットでも目的関数が違うので鍵を分ける
        key = preset + ("__ltr" if args.model == "ranker" else "")
        label_spec = LS.for_model("lgbm") if args.model == "classifier" else None
        tp = (TB.explicit(args.n_trials) if args.n_trials is not None
              else plan_for(store.get(key), cols, label_spec, args.cv, args.objective, args.model))
        print(f"  [tune] {tp.describe()}")
        params = tuning.tune(tune_df, cols, n_trials=tp.n_trials,
                             n_splits=args.n_splits, embargo_days=EMBARGO_DAYS,
                             scheme=args.cv, model=args.model, objective=args.objective,
                             label_spec=label_spec, warm=tp.warm)
        # 探索の記録を一緒に保存する。params_for が読むときに落とすので
        # LightGBM には渡らない
        # どの列で探索したかを残す。学習側（train_production）が、学習する
        # 列と同じ列で探索したパラメータかを確かめるのに使う
        store[key] = {**params, "_cv": {**tuning.LAST_CV, **tp.record()},
                      "_n_features": len(cols),
                      "_features_sig": F.signature(cols),
                      "_preset": preset}
        tuning.save_params(store)      # 途中で落ちても結果を失わない

    print(f"\n[done] {len(store)}件を {tuning.PARAMS_PATH} に保存 "
          f"({(time.time()-t0)/60:.1f}分)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
