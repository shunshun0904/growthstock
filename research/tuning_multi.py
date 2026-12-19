#!/usr/bin/env python3
"""
複数アルゴリズムのパラメータ探索。

なぜ別モジュールにするか
----------------------
tuning.py は本番の学習パス（retrain-weekly.yml → run_tuning.py →
train_production.py）に組み込まれていて動いている。そこに分岐を増やすと、
本番の探索を壊す危険がある。ここは新しいモデルを足すための場所にして、
tuning.py からは分割の作り方（year_folds）と重みの付け方だけを借りる。

lgbm と条件を完全に揃える
------------------------
アルゴリズムを比べるのに片方だけ探索済みだと、差が手法の差なのか
探索労力の差なのか分からない。以下を全モデルで共通にする。

  分割        本番と同じ（tuning.PRODUCTION_CV＝年 × 時価総額帯で層別・日付単位の5分割
              year_cap_date。前進分割 walkforward は候補で実験73 で検証中。tuning.cv_folds で作る）
  目的関数    分割平均の PR-AUC
  試行数      50
  木の本数    500 で固定（lgbm の SEARCH_N_ESTIMATORS と同じ。N_ESTIMATORS の注記。2026-12-19 までは 200）
  学習率      本数で決まる範囲（tuning.lr_range。500本は 0.002〜0.12、200本は 0.01〜0.2。lr_bounds）
              early stopping で決めると検証窓のばらつきが本数に乗り、
              試行ごとに「別の大きさのモデル」を比べることになる
  探索期間    ホールドアウト（直近12ヶ月）より手前だけ
              （train_model.holdout_bounds から導く。手で書かない）

探索するモデル
-------------
  lgbm     LightGBM。本番と同じ。条件を揃えるため再探索する
  xgb      XGBoost。欠損はネイティブ。depth-wise で木の形が違う
  cat      CatBoost。欠損と正則化の扱いが違う
  rf       ランダムフォレスト。欠損は中央値補完（Pipeline で fold 内に閉じる）
  logit    ロジスティック回帰。中央値補完 + 欠損指示子 + 標準化
           （分位変換は窓ごとの安定性を損なうと実測で分かっている）

保存先は research/multi_params.json。本番が読む lgbm_params.json とは
別ファイルにして、探索が失敗しても本番が動き続けるようにする。
"""
from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import features as F
import tuning

PARAMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "multi_params.json")

#: Optuna の試行を保存する場所。
#:
#: これが無いと、コンテナが再起動したとき（この環境では実際に2回起きた）
#: 試行が全部消える。実測の探索時間（50試行×5分割）は
#: xgb 21分 / logit 51分 / cat 7分 / mlp 7分 で、合計86分。
#: 途中で落ちたときに全部やり直すのは重いので、完了済みの試行を
#: 引き継いで残りだけを回す。
#:
#: 引き継ぎは「同じ訓練データに対するやり直し」だけに効かせる。
#: 週次で新しい営業日が積まれると母集団が変わり、先週の試行は別のデータで
#: 測った値になる。それを同じ study に混ぜると、best_value が
#: 「先週のデータで高かった試行」に決まってしまう。だから study 名に
#: 訓練データの最終日を入れる（下の tune を参照）。
#:
#: research/_data/ の下に置く（gitignore 済み）。探索結果そのものは
#: multi_params.json に出すので、この DB はやり直しのための作業ファイル。
STUDY_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "_data", "optuna_multi.db")

#: one-hot すべき列。整数コードだが順序に意味がない。
#:
#: 木は閾値分割なので生の整数でも致命的ではない（並びは最適でないが
#: 分割の組み合わせで表現できる）。線形と MLP は値の大小をそのまま
#: 重みに掛けるので、s33_code=5250 を 1050 の5倍として扱ってしまう。
#:
#: 実測: logit を最初に走らせたときこれを見落としていた。
#:       「唯一 t>=2 を超えた」という結果は不利な条件下のもの。
CATEGORICAL = ("s33_code", "s17_code", "mkt_code", "scalecat_code")

#: 線形・MLP の前処理の版の既定。"v1" = preprocess（中央値補完 + 指示子 + 標準化 + one-hot）、
#: "v2" = linear_preprocess.preprocess_v2（列の型ごとに切る / asinh / log1p、欠損を意味で埋める。
#: docs/MODEL_LINEAR_PREPROCESSING.md）
PREPROCESS = "v1"
#: モデルごとの版（既定より優先）。実験58（docs/MODEL_ADOPTION_RULES.md §22）で v2 はロジスティック回帰
#: では OOF と32窓の過半で上、MLP では決め手にならなかった → 運用者の決定（2026-10-03）で
#: **ロジスティック回帰だけ v2**。MLP は v1 のまま。2026-10-04 の日曜の再学習から入る
PREPROCESS_BY_ALGO = {"logit": "v2"}


def preprocess_version(algo: str, prep: Optional[str] = None) -> str:
    """
    線形・MLP の前処理の版。引数 prep > モデルごとの設定（PREPROCESS_BY_ALGO）> 既定（PREPROCESS）。
    木のモデルは前処理を持たないので ""。
    """
    base = base_algo(algo)              # ラベル違いのモデルは元の学習器の設定（logit_k15 → logit の v2）
    if base in TREE_ALGOS:
        return ""
    return prep or PREPROCESS_BY_ALGO.get(base) or PREPROCESS

#: 整数列だが順序に意味があるので one-hot にしない
#:   cap_band        時価総額帯 0〜4。大小に意味がある
#:   *_up_streak     連続改善回数 0〜3。多いほど良い
#:   has_dividend 等 二値なのでそのまま
ORDINAL_KEEP = ("cap_band",)

#: 木の本数（xgb / cat / rf と、比べる用の lgbm）。本番の LightGBM の探索と同じ値にする。
#:
#: 2026-09-25 に本番だけ 500 にして、ここを 200 のまま切り離したことがある。追加モデル
#: まで500本にすると週次の再学習（retrain-weekly.yml。本番の探索と追加モデルの探索を
#: 1つのジョブで続けて回し、上限は330分）に収まらない見込みだったため。運用者の判断で
#: 全モデル200本にそろえ、同じ値の参照に戻した（「であれば、lgbmも200のままでよいです」。
#: docs/MODEL_ADOPTION_RULES.md §12）。
#:
#: 変えたときに前の本数で探索した結果を使い回さない作りになっている
#: （e15_tune_all.why_retune・study_name・train_multi.untuned が本数を見る）。
#: 2026-12-19 から 500（全モデル。tuning.SEARCH_N_ESTIMATORS の注記。実験160 の C の形。§135-2）。
N_ESTIMATORS = tuning.SEARCH_N_ESTIMATORS      # 500
SEED = 0
ALGOS = ("lgbm", "xgb", "cat", "logit", "mlp")
#: 木の本数が結果を変えるモデル。探索の記録と study 名で本数を突き合わせる
TREE_ALGOS = ("lgbm", "xgb", "cat", "rf")

#: ラベル違いのモデル（運用者の指示 2026-10-11「ダッシュボードにも 1.5σ・1.8σ での予測結果を表示」）。
#: 本番と同じ列・同じ学習器（base）で、目的変数の到達しきい値 k（必要な上昇率 = k × σ20 × √20）だけ
#: 変えたラベルで学習する。本番の合議（models.ALGOS）には入れず、画面とスプレッドシートに並べる。
#: 名前が探索の記録（multi_params.json）・保存先（research/model/models/<名前>/）・Release のアセット名の鍵。
#: k の根拠は実験78（docs/MODEL_ADOPTION_RULES.md §34）。本番のラベル（build_dataset.VOL_NORM_K = 1.2）は変えない
#: 2026-10-11 夜、実験78 の4モデルの結果（§34）を見た運用者の指示で xgb / cat / logit の 1.5σ・1.8σ も足した（計8本。
#: 「切り替えではなく追加」「ロジスティックも当然」）。1.5σ は木のモデル（lgbm / xgb / cat）で分離力が少し上がる。1.8σ と
#: ロジスティック回帰の版は分離力の根拠が無く、仮説「厳しいラベルで上位なら緩いラベルでも上位」の確認とクラスタリングの
#: 特徴量のための追加。並びは k ごと（1.5σ の4本 → 1.8σ の4本。画面・シートの順）。
#: 探索・学習は土曜の Retrain Weekly 2回（only=<1.5σ の4本> / only=<1.8σ の4本>。各 1.5〜2時間）で行い、日曜の週次
#: （1.2σ の4本）には含めない（e15_tune_all.py / train_multi.py の既定に入れない。.github/workflows/retrain-weekly.yml）
#: 2026-10-24 に運用者の依頼で 1.8σ の4本を週次の学習・毎日の採点・画面・スプレッドシートから外した（models.RETIRED_VARIANTS）。
#: ここには過去の実験の記録を読むために残す。土曜の学習は 1.5σ の4本の1回だけ
VARIANTS: Dict[str, Dict] = {
    "lgbm_k15": {"base": "lgbm", "k": 1.5},
    "xgb_k15": {"base": "xgb", "k": 1.5},
    "cat_k15": {"base": "cat", "k": 1.5},
    "logit_k15": {"base": "logit", "k": 1.5},
    "lgbm_k18": {"base": "lgbm", "k": 1.8},
    "xgb_k18": {"base": "xgb", "k": 1.8},
    "cat_k18": {"base": "cat", "k": 1.8},
    "logit_k18": {"base": "logit", "k": 1.8},
}


def variants_of(k: float) -> Tuple[str, ...]:
    """到達しきい値 k のラベル違いのモデル名（土曜の Retrain Weekly の only= に渡す組）。"""
    return tuple(a for a, v in VARIANTS.items() if float(v["k"]) == float(k))


def base_algo(algo: str) -> str:
    """ラベル違いのモデルなら元の学習器の名前、そうでなければそのまま。"""
    return VARIANTS.get(algo, {}).get("base", algo)


def label_k(algo: str) -> Optional[float]:
    """ラベル違いのモデルの k（σ の倍数）。本番のラベルのモデルは None。"""
    v = VARIANTS.get(algo)
    return float(v["k"]) if v else None


def is_tree(algo: str) -> bool:
    return base_algo(algo) in TREE_ALGOS


# --------------------------------------------------------------------------- #
# アルゴリズムごとの探索空間
# --------------------------------------------------------------------------- #

def lr_bounds() -> Tuple[float, float]:
    """
    木のモデル（lgbm / xgb / cat）の学習率の探索範囲。木の本数（N_ESTIMATORS。呼んだ時点の値）に合わせる（tuning.lr_range）。
    200本は前と同じ 0.01〜0.2、500本は 0.002〜0.12（2026-12-19 から。実験160 の C と同じ範囲。§135-2）。
    """
    return tuning.lr_range(N_ESTIMATORS)


def _space_lgbm(trial) -> Dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", *lr_bounds(), log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 300,
                                               log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def _space_xgb(trial) -> Dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", *lr_bounds(), log=True),
        # depth-wise なので葉数ではなく深さ。6 を中心に振る
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 50.0,
                                                log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
    }


def _space_cat(trial) -> Dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", *lr_bounds(), log=True),
        # CatBoost は深さを 6〜8 に取るのが定石。16 まで許すと学習が極端に遅い
        "depth": trial.suggest_int("depth", 4, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 30.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 1e-3, 10.0,
                                               log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature",
                                                   0.0, 2.0),
        "border_count": trial.suggest_categorical("border_count", [32, 64, 128,
                                                                   254]),
    }


def _space_rf(trial) -> Dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 4, 24),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50,
                                              log=True),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 50,
                                               log=True),
        "max_features": trial.suggest_float("max_features", 0.05, 0.8),
        "class_weight": trial.suggest_categorical(
            "class_weight", ["balanced", "balanced_subsample"]),
    }


def _space_logit(trial) -> Dict:
    return {
        # 正則化の強さが本命。実効標本数が小さいので強めも試せる幅を取る
        "C": trial.suggest_float("C", 1e-4, 10.0, log=True),
        "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
    }


def _space_mlp(trial) -> Dict:
    """
    多層パーセプトロン。

    木とも線形とも関数クラスが違う。木は特徴量空間を階段状に切るが、
    MLP は滑らかな交互作用を表現する。同じデータでも外す銘柄が変わる
    はずで、それが「並べて見る」価値になる。単体性能ではなく
    誤りの出方の違いを狙って入れる。

    層は浅く小さく取る。実効標本数が数十しかない問題（1,949日あるが
    ラベルが60営業日先を見るので隣接日が強く相関する）で大きな網を
    張ると、局面を覚えるだけになる。
    """
    # h1 / two_layers のまま返す。hidden_layer_sizes への変換は build が行う。
    # Optuna が保存するのは suggest した名前（h1, two_layers）なので、
    # ここで別の名前に変えると、保存したパラメータを build に渡せなくなる
    return {
        "h1": trial.suggest_categorical("h1", [16, 32, 64, 128]),
        "two_layers": trial.suggest_categorical("two_layers", [False, True]),
        "alpha": trial.suggest_float("alpha", 1e-5, 10.0, log=True),
        "learning_rate_init": trial.suggest_float("learning_rate_init",
                                                  1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
    }


SPACES: Dict[str, Callable] = {
    "lgbm": _space_lgbm, "xgb": _space_xgb, "cat": _space_cat,
    "rf": _space_rf, "logit": _space_logit, "mlp": _space_mlp,
}


# --------------------------------------------------------------------------- #
# アルゴリズムごとの学習
# --------------------------------------------------------------------------- #

def preprocess(cols: List[str]):
    """
    線形・MLP 用の前処理。木には不要（閾値分割なので単調変換に不変）。

    カテゴリ列は one-hot。整数コードのまま線形モデルに渡すと
    s33_code=5250 を 1050 の5倍として重みに掛けてしまう。
    未知のカテゴリは handle_unknown="ignore" で全ゼロにする
    （検証期間に訓練期間で見なかった業種が出ても落ちない）。

    数値列は中央値補完 + 欠損指示子 + 標準化。補完も標準化も
    ColumnTransformer の中なので fold ごとに訓練側だけから決まる。
    標準化を使うのは、分位変換が窓ごとの安定性を損なうと実測で
    分かっているため（窓SD 1.73 vs 3.34）。
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cat = [i for i, c in enumerate(cols) if c in CATEGORICAL]
    num = [i for i, c in enumerate(cols) if c not in CATEGORICAL]
    return ColumnTransformer([
        ("cat", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat),
        ("num", make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler()), num),
    ])


def _preprocess(cols: List[str], prep: Optional[str] = None):
    """線形・MLP の前処理。prep が無ければモジュールの既定 PREPROCESS（v1）。版の解決は preprocess_version。"""
    prep = prep or PREPROCESS
    if prep == "v1":
        return preprocess(cols)
    if prep == "v2":
        import linear_preprocess as LP
        return LP.preprocess_v2(cols)
    raise ValueError(f"知らない前処理の版: {prep}")


def build(algo: str, params: Dict, y: np.ndarray,
          cols: Optional[List[str]] = None, prep: Optional[str] = None):
    """
    パラメータから学習器を組む。探索と評価で同じものを使うため、
    モデルの定義はここ1箇所に置く。

    cols は線形・MLP の one-hot に要る（どの列がカテゴリかを知るため）。
    木には不要。prep は線形・MLP の前処理の版（無ければ preprocess_version(algo) =
    モデルごとの設定 PREPROCESS_BY_ALGO、無ければ既定 PREPROCESS）。
    """
    spw = tuning.scale_pos_weight(y)
    p = dict(params)
    algo = base_algo(algo)          # ラベル違いのモデルは元の学習器で組む

    if algo == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            objective="binary", boosting_type="gbdt",
            n_estimators=N_ESTIMATORS, random_state=SEED, n_jobs=-1,
            verbose=-1, subsample_freq=1, scale_pos_weight=spw, **p)

    if algo == "xgb":
        import xgboost as xgbm
        return xgbm.XGBClassifier(
            n_estimators=N_ESTIMATORS, tree_method="hist", n_jobs=-1,
            random_state=SEED, eval_metric="logloss",
            scale_pos_weight=spw, **p)

    if algo == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=N_ESTIMATORS, random_seed=SEED, verbose=0,
            allow_writing_files=False, scale_pos_weight=spw, **p)

    if algo == "rf":
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        # 欠損を扱えないので中央値で埋める。Pipeline なので fold の中で
        # 訓練側だけから中央値が決まり、検証側の分布は漏れない
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=N_ESTIMATORS, n_jobs=-1,
                                   random_state=SEED, **p))

    if algo == "logit":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        # l1 は liblinear/saga のみ。saga は収束が遅いので liblinear にする
        solver = "liblinear" if p.get("penalty") == "l1" else "lbfgs"
        return make_pipeline(
            _preprocess(cols or [], preprocess_version(algo, prep)),
            LogisticRegression(max_iter=3000, class_weight="balanced",
                               random_state=SEED, solver=solver, **p))

    if algo == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        # 不均衡の補正: MLP は class_weight を持たないので、
        # 代わりに early_stopping で過学習を抑えつつ学習率を探索に任せる。
        # 重み付けが要るなら sample_weight を渡す形になるが、
        # Pipeline 経由では渡しにくいので今回は入れない。
        # （しきい値運用はスコアの順位だけを使うので、確率の水準が
        #   多数派に寄っていても順位が保たれれば運用には影響しない）
        # 探索空間が返す h1 / two_layers を層構成に直す。MLPClassifier は
        # この2つを知らないので、ここで必ず畳んでから渡す
        if "h1" in p:
            n1 = int(p.pop("h1"))
            two = bool(p.pop("two_layers", False))
            p["hidden_layer_sizes"] = (n1, max(8, n1 // 2)) if two else (n1,)
        return make_pipeline(
            _preprocess(cols or [], preprocess_version(algo, prep)),
            MLPClassifier(max_iter=200, early_stopping=True,
                          n_iter_no_change=10, validation_fraction=0.15,
                          random_state=SEED, **p))

    raise ValueError(algo)


def fit_eval(algo: str, params: Dict, tr: pd.DataFrame, va: pd.DataFrame,
             cols: List[str]) -> Tuple[float, float]:
    """内側検証の PR-AUC と ROC-AUC。目的関数は PR-AUC（lgbm と同じ）。"""
    Xtr = tr[cols].to_numpy(dtype=float)
    ytr = tr["label"].to_numpy(dtype=int)
    Xva = va[cols].to_numpy(dtype=float)
    yva = va["label"].to_numpy(dtype=int)
    m = build(algo, params, ytr, cols)
    m.fit(Xtr, ytr)
    prob = m.predict_proba(Xva)[:, 1]
    return (float(average_precision_score(yva, prob)),
            float(roc_auc_score(yva, prob)))


# --------------------------------------------------------------------------- #
# 探索
# --------------------------------------------------------------------------- #

def study_name(algo: str, n_splits: int, train_to: str, cols: List[str],
               scheme: str = "year_cap_date", objective: str = "pr_auc", label_spec=None) -> str:
    """
    Optuna の study 名。「解こうとしている問題」を表すものだけで作る
    （モデル・分割数・訓練データの最終日・列、木のモデルは木の本数、分割方式も）。
    理由は tune() の中の注記。分割方式が違えば別の問題なので、year_cap_date 以外は
    名前に入れる（別の分割で測った試行を引き継がないため）。
    """
    name = f"{algo}_s{n_splits}_{train_to}_{F.signature(cols)}"
    if scheme != "year_cap_date":
        name += f"_{scheme}"
    if objective != "pr_auc":                       # 目的関数が違えば別の問題（同上）
        name += f"_{objective}"
    # 本数を変えて同じ週に探索し直したとき、前の本数で測った試行を引き継がない
    name += f"_t{N_ESTIMATORS}" if is_tree(algo) else ""
    # 線形・MLP は前処理の版も入れる（v1 以外）。版が違えば別の問題なので、前の版の試行を引き継がない
    version = preprocess_version(algo)
    if version and version != "v1":
        name += f"_{version}"
    if label_spec is not None:
        import label_specs as LS
        name += "_label_" + LS.signature(label_spec)
    return name


def tune(algo: str, df: pd.DataFrame, cols: List[str], *, n_trials: int = 50,
         n_splits: int = 5, seed: int = SEED, verbose: bool = True,
         scheme: str = tuning.PRODUCTION_CV, objective: str = tuning.PRODUCTION_OBJECTIVE,
         label_spec=None, warm: Optional[Dict] = None) -> Dict:
    """
    1アルゴリズムを探索する。df はホールドアウトより手前だけを渡すこと。

    分割は tuning.cv_folds（既定は本番と同じ tuning.PRODUCTION_CV。実験で別の方式を
    試すときは scheme で渡す）。どの方式も日付単位で切る。同じ日の銘柄は
    地合いを共有するので、行単位で切ると同じ日が訓練と検証に分かれ、検証が楽になる。

    warm（前回の最良。tune_budget.plan）を渡すと、新しい study の1試行目にそれを測ってから残りを探す（週次の 25試行の週）。
    同じ週のやり直しで完了済みの試行を引き継ぐときは入れ直さない（1回目の実行で入れてある）。
    """
    import optuna
    import tune_budget as TB
    from train_model import EMBARGO_DAYS

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if objective not in tuning.OBJECTIVES:
        raise SystemExit(f"未知の目的関数: {objective}（{' / '.join(tuning.OBJECTIVES)}）")
    folds = tuning.cv_folds(df, scheme, n_splits=n_splits, seed=seed, embargo_days=EMBARGO_DAYS)
    if not folds:
        raise SystemExit("分割を作れません")
    rates = [float(v["label"].mean()) for _, v in folds]
    if verbose:
        print(f"  [{algo}] {tuning.SCHEME_JA[scheme]}{len(folds)}分割 / 木{N_ESTIMATORS}本固定 / "
              f"{n_trials}試行 / 目的関数 {tuning.OBJECTIVE_JA[objective]}")
        print("  " + " / ".join(
            f"訓練{len(t):,}→検証{len(v):,}(正例{int(v['label'].sum())})"
            for t, v in folds))
        if scheme in ("walkforward", "timeseries"):
            print("  検証窓: " + " / ".join(
                f"{w['valid_from']}〜{w['valid_to']}（訓練〜{w['train_to']}）" for w in tuning.fold_windows(folds)))

    def _trial_objective(trial):
        params = SPACES[base_algo(algo)](trial)
        prs, rocs = [], []
        for tr, va in folds:
            pr, roc = fit_eval(algo, params, tr, va, cols)
            prs.append(pr)
            rocs.append(roc)
        trial.set_user_attr("fold_scores", [round(x, 4) for x in prs])
        trial.set_user_attr("roc_auc", float(np.mean(rocs)))
        # 分割ごとのばらつきが大きい設定は、たまたま当たっただけの可能性がある。
        # 平均で選ぶが、ばらつきも残して後から見られるようにする
        trial.set_user_attr("score_std", float(np.std(prs)))
        trial.set_user_attr("mean_pr_auc", float(np.mean(prs)))
        return tuning.cv_objective(prs, rates, objective)

    train_to = str(pd.to_datetime(df["Date"]).max().date())
    sig = F.signature(cols)
    os.makedirs(os.path.dirname(STUDY_DB), exist_ok=True)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        storage=f"sqlite:///{STUDY_DB}",
        # study 名は「解こうとしている問題」を表すものだけで作る。
        #
        # n_trials は入れない。試行数を変えるだけで別の study になり、
        # 引き継ぎが効かなくなる（実際それで効かなかった）。
        #
        # 訓練データの最終日は入れる。週次で営業日が積まれると母集団が
        # 変わるので、先週の試行は「別のデータで測った値」になる。
        # 同じ study に混ぜると best_value が先週のデータで決まってしまう。
        # 日付を入れておけば、週が変われば自動的に新しい study から
        # 50試行やり直し、同じ週のやり直しでは試行を引き継ぐ
        #
        # 列の指紋も入れる。入れないと、同じ週に列を変えて探索し直したとき
        # 別の列で測った50試行を「完了済み」として引き継ぎ、1試行もせずに
        # 旧い列の最良値を返す（153列 -> 205列 に切り替えた 2026-09-23 に
        # この穴に気づいた）
        study_name=study_name(algo, n_splits, train_to, cols, scheme, objective, label_spec),
        load_if_exists=True,
    )
    done = len([t for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE])
    if done and verbose:
        print(f"  [{algo}] 完了済み {done}試行を引き継ぐ（残り {max(0, n_trials-done)}）")
    if not done:
        TB.enqueue(study, warm)
    remain = max(0, n_trials - done)
    if remain:
        study.optimize(_trial_objective, n_trials=remain, show_progress_bar=False)
    at = study.best_trial.user_attrs
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    warm_info = TB.warm_result(complete, warm, study.best_trial.number)
    out = {
        "params": dict(study.best_params),
        "_cv": {
            "algo": algo, "scheme": scheme, "n_splits": len(folds),
            **({"label_spec": label_spec} if label_spec is not None else {}),
            "fold_windows": tuning.fold_windows(folds),
            "objective": objective, "objective_value": round(float(study.best_value), 4),
            "n_trials": n_trials, "n_estimators": N_ESTIMATORS,
            # 前回の最良から始めたか（tune_budget。warm のときだけ。前回の最良のその週の値と、最良がそのままだったか）
            "warm_start": warm is not None, **warm_info,
            # 目的関数が何であれ、最良の試行の PR-AUC の平均（前の週との比較用）
            "mean_pr_auc": round(float(at.get("mean_pr_auc", study.best_value)), 4),
            "std": round(float(at.get("score_std", 0.0)), 4),
            "fold_scores": at.get("fold_scores", []),
            "mean_roc_auc": round(float(at.get("roc_auc", float("nan"))), 4),
            "base_rate": round(float(np.mean(
                [v["label"].mean() for _, v in folds])), 4),
            "train_rows": int(len(df)),
            # 次に探索すべきかの判定に使う（research/exp/e15_tune_all.py）。
            # 訓練データの最終日が動いていれば母集団が変わっている
            "train_to": train_to,
            # どの列で探索したか。学習側（train_multi）が、学習する列と
            # 同じ列で探索したパラメータかを確かめるのに使う
            "n_features": len(cols),
            "features_sig": sig,
        },
    }
    if verbose:
        cv = out["_cv"]
        print(f"  [{algo}] PR-AUC {cv['mean_pr_auc']:.4f} "
              f"(±{cv['std']:.4f}) / ROC-AUC {cv['mean_roc_auc']:.4f} / "
              f"正例率 {cv['base_rate']*100:.1f}%")
        if warm is not None:
            print(f"  [{algo}] 前回の最良をこの週のデータで測った値 {warm_info.get('warm_value')} / "
                  + ("最良は前回の最良のまま" if warm_info.get("best_is_warm") else
                     f"最良は試行{study.best_trial.number}（前回の最良より良い）"))
        print(f"  [{algo}] {out['params']}")
    return out


def load(path: str = PARAMS_PATH) -> Dict[str, Dict]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save(store: Dict[str, Dict], path: str = PARAMS_PATH) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(store, fh, ensure_ascii=False, indent=2, sort_keys=True)


def params_for(algo: str, store: Optional[Dict[str, Dict]] = None) -> Dict:
    """探索済みパラメータを返す。無ければ空（各 build の既定に任せる）。"""
    s = load() if store is None else store
    return dict(s.get(algo, {}).get("params", {}))
