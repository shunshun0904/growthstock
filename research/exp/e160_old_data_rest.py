#!/usr/bin/env python3
"""
実験160: 保管した昔のデータ（2009年〜）を足して探索し直す形（実験152 の C）を、+10% の lgbm 以外の7本で確かめる
（docs/MODEL_ADOPTION_RULES.md §135）。検証だけ。本番は変えない。

経緯: 運用者の問い（2026-12-18）「学習データは、プレミアムで追加した古い分も入ってますよね？」→ 入っていない（本番の学習は
2018-04-03 からの行だけ。実験152 の C を本番に入れる作りはまだ無い）と答えた。選択（AskUserQuestion）は「先にほかの7本で
確かめる」。続けて、形「cでお願いします。trial100は初回のみなのと、金曜深夜から始めれば、日曜の深夜には終わってると思います。」、
判定「上がる（平均が正・過半）（推奨）」、時期「今すぐ」。

モデル（1回の Run Experiment で1本。actions/cache の置き場と順番待ちは実験のファイル名ごとなので、モデルごとの入口のファイル
e160_xgb.py・e160_cat.py・e160_lgbm_k15.py・e160_xgb_k15.py・e160_cat_k15.py・e160_ltr.py・e160_ltr5.py から回す。並べて回せる）
  +10% の xgb・cat、+15% の lgbm_k15・xgb_k15・cat_k15、日次の ltr、直近5営業日の組の ltr5（本番と同じ学習器・ラベル・列）
  +10% の lgbm（e160_lgbm.py）は運用者の依頼（2026-12-19「含んでいると思ってました。これだけ実験しない理由もないので、こちらも
  追加でお願いします。」）で後から足した（実験152 は420列だった）。探索は本番の週次と同じ tuning.tune（ほかの分類の tuning_multi.tune
  ではない）で、記録はこの台本の SQLite に残す
腕（同じ表・同じ428列・同じテストの窓。学習に使う行の始まりと探索の条件だけが違う。どちらもこの実験の中で探索する）
  A  本番の形: 2018-04-03 からの行・木200本・100試行・学習率は本番の範囲（0.01〜0.2）。週次の探索の初回（100試行）と同じ作り
  C  2009年からの行・木500本・100試行・学習率 0.002〜0.12（実験152 の C と同じ）
探索は本番の週次と同じ関数（分類は tuning_multi.tune、ltr は ltr.tune、ltr5 は ltr5.tune。分割・目的・ホールドアウトより前の行も
同じ）。この台本の中で、木の本数と学習率の範囲だけを差し替える（tm_space・ranker_space）。探索の記録は置き場（research/_data/
oof/e160_<モデル>/）の SQLite に残し、時間の上限を過ぎたらその試行の終わりで止めて、次の回で続きから探索する。
窓は実験146・152 と同じ（A の日付で本番と同じ作りの窓を 0/2/4か月ずらし、種 42・7・123 の平均。分類は PR-AUC、ランキングは
NDCG@5）。C は各窓の学習に 2018-04-02 以前の行も足す（窓の学習の最終日より前だけ）。

表は、保管の一括を data-raw の形に直して足したデータ（research/jq_archive_convert.py。実験146・152 と同じ）から、今のコードの
build_dataset で作る（428列。株式分割の単位の直しは 12/19 から既定になるので SWEEP_SPLIT_UNITS=1 で明示し、週次の信用残の
第2版の8列も SWEEP_MARGIN_WEEKLY=2 で明示する。どちらも 12/19 の週次からの本番と同じ）。

判定（先に決めた。結果を見てから変えない）: モデルごとに、窓ごとの差 C − A の平均が正で、C が上の窓が過半（n//2 + 1 以上）なら
「上がる」→ そのモデルを C の形にする本番の案を出す（決めるのは運用者）。SE・z は参考。

回し方（docs/MODEL_ADOPTION_RULES.md §135）
  1回目: exp=e160_<モデル>.py archive=convert（スワップも付く）。表を作って置き、時間の許す分だけ探索・窓を計算する
  2回目以降: exp=e160_<モデル>.py（archive は no。置いた表と記録の続きから。そろえば判定を出す）
  確かめ（args="--verify-base"。2026-12-19 の運用者の選択「今の本番 対 新しい本番（推奨）」。verify_base）: 置き場の C の採点と、
    この回の Build dataset が data-raw だけで作った学習データで学習・採点する A0（今の本番の作り）を、同じ窓・同じ行で比べる
ログには件数・割合・日付・精度だけを出す（銘柄・値は出さない）。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
sys.path.insert(0, RESEARCH)
sys.path.insert(0, HERE)
import e146_old_data as E146  # noqa: E402
import e151_lgbm_trees as E151  # noqa: E402
import features as F  # noqa: E402
import lab  # noqa: E402
import label_specs as LS  # noqa: E402
import ltr  # noqa: E402
import ltr5  # noqa: E402
import train_model as T  # noqa: E402
import tune_budget as TB  # noqa: E402
import tuning  # noqa: E402
import tuning_multi as TM  # noqa: E402
from e25_auc_noise import average  # noqa: E402

DATA_DIR = lab.DATA_DIR
ARCHIVE = os.path.join(DATA_DIR, "jq_archive")
BASE_DATASET = os.path.join(DATA_DIR, "dataset.parquet")
#: 列の組（2026-12-19 の週次からの本番の428列）。回す時点の既定を名前で固定する
BASE_PRESET = "all_plus_prog_listing_vol_book_shape_dd_recent_tx_financial_edinet_mrgw"
A_START_EXPECTED = E146.A_START_EXPECTED
CLASSIFIERS = ("xgb", "cat", "lgbm_k15", "xgb_k15", "cat_k15")
RANKERS = E146.RANKERS
#: +10% の lgbm（基準モデル）。本番の探索は tuning.tune（run_tuning.py）なので、ほかの分類と別の道で探索する
BASE = ("lgbm",)
MODELS = CLASSIFIERS + RANKERS + BASE
ARMS = ("A", "C")
#: True = 表の最初の行（2009年〜）から学ぶ。False = A の始まり（2018-04-03）から
FROM_START = {"A": False, "C": True}
#: A は 2026-12-19 の週次までの本番の 200本（tuning.SEARCH_N_ESTIMATORS は 12/19 から 500。回し直しても同じ実験になるように書く）
TREES = {"A": 200, "C": 500}
TRIALS = {"A": TB.FULL_TRIALS, "C": 100}
#: 学習率の探索範囲。A は本番のまま（None = 差し替えない。200本で 0.01〜0.2）、C は実験152 の C と同じ「0.002〜0.12」
LR = {"A": None, "C": (0.002, 0.12)}
LABELS = {"A": "A 本番の形（2018-04〜・200本・100試行）", "C": "C 2009年〜・500本・100試行・学習率 0.002〜0.12"}
#: 表を作るときに明示する設定（12/19 の週次からの本番と同じ。日付で既定が切り替わる前でも同じ表になるように）
BUILD_ENV = {"SWEEP_SPLIT_UNITS": "1", "SWEEP_MARGIN_WEEKLY": "2"}
SEEDS = (42, 7, 123)
SHIFTS = (0, 2, 4)
BUDGET_MIN = 270.0
T0 = time.time()

#: configure() で決まる（モデルごとの置き場）
MODEL = None
TAG = "e160"
CACHE = os.path.join(DATA_DIR, "oof", TAG)
EXT_RAW = os.path.join(DATA_DIR, "e160_raw")

log = E146.log


def configure(model: str) -> None:
    """回すモデルを決め、置き場（research/_data/oof/e160_<モデル>/）を決める。"""
    global MODEL, TAG, CACHE, EXT_RAW
    if model not in MODELS:
        raise SystemExit(f"知らないモデル: {model}（{' / '.join(MODELS)}）")
    MODEL = model
    TAG = f"e160_{model}"
    CACHE = os.path.join(DATA_DIR, "oof", TAG)
    EXT_RAW = os.path.join(DATA_DIR, f"{TAG}_raw")


def cpath(name: str) -> str:
    return os.path.join(CACHE, name)


def elapsed_min() -> float:
    return (time.time() - T0) / 60.0


def columns() -> list:
    cols = list(F.columns(BASE_PRESET))
    if F.DEFAULT_PRESET != BASE_PRESET:
        log(f"[warn] 本番の既定の列の組（{F.DEFAULT_PRESET}）が、この実験の組（{BASE_PRESET}）と違う")
    return cols


def metric_name(model: str) -> str:
    return "NDCG@5" if model in RANKERS else "PR-AUC"


# --------------------------------------------------------------------------- #
# 表（2009年〜・428列）とランキングの表
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def build_env(env: dict = None):
    """表を作る別のプロセスに渡す設定（BUILD_ENV）を、抜けるときに元に戻す。"""
    env = BUILD_ENV if env is None else env
    keep = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def rank_tables(model: str, dataset: str, data_dir: str, cols: list) -> dict:
    """
    ltr は R20（20営業日目の終値の収益）、ltr5 は組の行と取引日の暦を作って置く（どちらも日足が要るので、日足のある準備の回に
    作る。実験146 の save_rank_frames と同じ列）。確かめ（値動きの列の計算し直し・判断日の候補の R20）が合わなければ止める。
    """
    if model == "ltr":
        daily = ltr.load_frame(dataset, data_dir, cols)
        daily[["Code", "Date", ltr.R20]].to_parquet(cpath("r20_ext.parquet"), index=False, compression="zstd")
        out = {"r20_rows": int(daily[ltr.R20].notna().sum())}
        print(f"  ランキングの表: R20 がある行 {out['r20_rows']:,}")
        return out
    if model == "ltr5":
        pool, _, cal, info = ltr5.load_pool(dataset, data_dir, cols)
        if info["check_cols"]["same"] != info["check_cols"]["rows"] or info["check_same_day"]["mismatch"]:
            raise SystemExit("ランキングの表（組の行）の確かめが合わない")
        keep = (["Code", "Date", "cand_date", "r5_days"] + list(ltr5.MOVE_COLS)
                + [ltr5.R20, ltr5.RET, ltr5.HIT, "label"] + [c for c in cols if c not in ltr5.MOVE_COLS])
        pool[list(dict.fromkeys(keep))].to_parquet(cpath("pool_ext.parquet"), index=False, compression="zstd")
        pd.DataFrame({"Date": pd.DatetimeIndex(cal)}).to_parquet(cpath("cal.parquet"), index=False)
        out = {"pool_rows": int(info["rows"]), "pool_days": int(info["days"]), "cal_days": int(len(cal)),
               "check_cols": info["check_cols"], "check_same_day": info["check_same_day"]}
        print(f"  ランキングの表: 組の行 {out['pool_rows']:,}・判断日 {out['pool_days']:,}日・暦 {out['cal_days']:,}日 / 値動きの列の"
              f"計算し直し {info['check_cols']['same']}/{info['check_cols']['rows']} 行が同じ / 判断日の候補の R20 が日次と合わない行 "
              f"{info['check_same_day']['mismatch']}")
        return out
    return {}


def prepare(rebuild: bool = False, raw_dir: str = None) -> dict:
    """
    1回目に表（とランキングの表）を作って置き、以降の回はそれを使う（探索・窓の結果を同じ表で積み上げるため）。
    raw_dir は手元の確かめだけ（保管の変換を通さず、渡したデータの置き場で表を作る。Actions では使わない）。
    """
    os.makedirs(CACHE, exist_ok=True)
    ps = cpath("stamp.json")
    if not rebuild and os.path.exists(ps) and os.path.exists(cpath("dataset_ext.parquet")):
        with open(ps, encoding="utf-8") as fh:
            stamp = json.load(fh)
        log(f"[data] 1回目に作った表を使う（{stamp['built_utc']} 作成・{stamp['rows']:,}行・{stamp['date_min']}〜"
            f"{stamp['date_max']}・A の始まり {stamp['a_start']}・{len(stamp['columns'])}列・探索は 〜{stamp['cutoff']}）")
        return stamp
    if raw_dir is None and (not os.path.isdir(ARCHIVE) or not os.listdir(ARCHIVE)):
        raise SystemExit("保管の tar が無い（1回目は Run Experiment の入力 archive=convert で回す）")
    if not os.path.exists(BASE_DATASET):
        raise SystemExit(f"足す前の学習データが無い: {BASE_DATASET}（Run Experiment の Build dataset の後で回す）")
    cols = columns()
    base = E146.load_dataset(BASE_DATASET)
    absent = [c for c in cols if c not in base.columns]
    if absent:
        raise SystemExit(f"足す前の学習データに {len(absent)}列が無い（今のコードで作った428列でない）: {absent[:5]}")
    E146.check_label(base, "足す前の学習データ")
    a_start = pd.Timestamp(base["Date"].min())
    if abs((a_start - A_START_EXPECTED).days) > 7:
        raise SystemExit(f"足す前の学習データの最初の日 {a_start.date()} が本番の trainFrom（{A_START_EXPECTED.date()}）と大きく違う")
    if raw_dir is None:
        log("1. 保管の一括を data-raw の形に直して足す（research/jq_archive_convert.py。別のプロセスで回し、終われば使った"
            "メモリが返る）")
        if os.path.exists(EXT_RAW):
            shutil.rmtree(EXT_RAW)
        rc = subprocess.run([sys.executable, os.path.join(RESEARCH, "jq_archive_convert.py"), "--tars", ARCHIVE,
                             "--raw", DATA_DIR, "--out", EXT_RAW, "--report", cpath("convert.json")]).returncode
        if rc != 0:
            raise SystemExit(f"変換が失敗した（終了コード {rc}）")
        with open(cpath("convert.json"), encoding="utf-8") as fh:
            probs = E146.conversion_problems(json.load(fh))
        print("\n  変換の突き合わせ: " + ("許せる範囲" if not probs else "外れた点 " + " / ".join(probs)))
        if probs:
            raise SystemExit("変換の突き合わせが許せる範囲を外れた（学習データは作らない）")
        src = EXT_RAW
    else:
        log(f"1. 手元の確かめ: 保管の変換は通さず、{raw_dir} で表を作る（結果としては使わない）")
        src = raw_dir
    log("2. 足したデータで学習データを作る（build_dataset.py --data-dir。今のコード = 428列。"
        + "・".join(f"{k}={v}" for k, v in BUILD_ENV.items()) + "）")
    with build_env():
        E146.run_build(src, cpath("dataset_ext.parquet"))
    ext = E146.load_dataset(cpath("dataset_ext.parquet"))
    E146.check_label(ext, "足した学習データ")
    absent = [c for c in cols if c not in ext.columns]
    if absent:
        raise SystemExit(f"足した学習データに {len(absent)}列が無い: {absent[:5]}")
    chk = E146.dataset_checks(ext, base, cols, a_start)
    E146.print_checks(chk)
    if chk["dup_keys"]:
        raise SystemExit("足した学習データに同じ（銘柄・日）の行がある")
    cutoff, _, _ = T.holdout_bounds(ext["Date"], T.HOLDOUT_MONTHS, T.EMBARGO_DAYS)
    log(f"3. ランキングの表（{MODEL} の分だけ）")
    rank = rank_tables(MODEL, cpath("dataset_ext.parquet"), src, cols)
    if raw_dir is None:
        shutil.rmtree(EXT_RAW, ignore_errors=True)
    stamp = {"built_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "model": MODEL, "rows": int(len(ext)),
             "rows_before_a": int((ext["Date"] < a_start).sum()), "a_start": str(a_start.date()),
             "date_min": str(ext["Date"].min().date()), "date_max": str(ext["Date"].max().date()),
             "cutoff": str(pd.Timestamp(cutoff).date()), "build_env": dict(BUILD_ENV), "rank": rank,
             "local_raw": raw_dir is not None, "features_sig": F.signature(cols), "columns": cols}
    with open(ps, "w", encoding="utf-8") as fh:
        json.dump(stamp, fh, ensure_ascii=False, indent=1, default=str)
    log(f"[data] 表を作った: {stamp['rows']:,}行（A の始まりより前 {stamp['rows_before_a']:,}行）・{len(cols)}列"
        f"（{stamp['features_sig']}）・探索は 〜{stamp['cutoff']}")
    return stamp


def model_frame(model: str) -> pd.DataFrame:
    """
    モデルが学習・採点に使う行（実験146 の model_frame と同じ）。分類は label をそのモデルの定義に引き直してラベルのある行、
    ltr は R20 を付けてラベルと R20 のある行、ltr5 は組の行のうち収益と R20 のある行。(Date, Code) の順。
    """
    if model == "ltr5":
        p = pd.read_parquet(cpath("pool_ext.parquet"))
        p["Date"] = pd.to_datetime(p["Date"]).astype("datetime64[ns]")
        p["Code"] = p["Code"].astype(str)
        p = p[ltr5.trainable(p)]
        return p.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)
    ds = E146.load_dataset(cpath("dataset_ext.parquet"))
    if model == "ltr":
        r = pd.read_parquet(cpath("r20_ext.parquet"))
        r["Date"] = pd.to_datetime(r["Date"]).astype("datetime64[ns]")
        r["Code"] = r["Code"].astype(str)
        ds = ds.merge(r, on=["Code", "Date"], how="left", validate="one_to_one")
        ds = ds[ltr.trainable(ds)]
    else:
        ds["label"] = LS.labels(ds, model)
        ds = ds[ds["label"].notna()]
    return ds.reset_index(drop=True)


def load_cal() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(cpath("cal.parquet"))["Date"]))


# --------------------------------------------------------------------------- #
# 探索（本番の週次と同じ関数。木の本数と学習率の範囲だけ差し替え、記録を SQLite に残して回をまたいで続きから）
# --------------------------------------------------------------------------- #
class LRTrial:
    """探索空間の関数に渡す試行の包み。learning_rate の範囲だけを差し替え、ほかは元の試行にそのまま渡す。"""

    def __init__(self, trial, lo: float, hi: float):
        self._trial, self._lo, self._hi = trial, float(lo), float(hi)

    def suggest_float(self, name, low, high, *args, **kwargs):
        if name == "learning_rate":
            low, high = self._lo, self._hi
        return self._trial.suggest_float(name, low, high, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._trial, name)


@contextlib.contextmanager
def trees(arm: str):
    """分類の学習器（tuning_multi.build）の木の本数を腕の本数にする（抜けると元に戻す）。"""
    keep = TM.N_ESTIMATORS
    TM.N_ESTIMATORS = int(TREES[arm])
    try:
        yield
    finally:
        TM.N_ESTIMATORS = keep


@contextlib.contextmanager
def tm_space(model: str, arm: str):
    """分類の探索（tuning_multi.tune）の木の本数と、C の学習率の範囲を差し替える（抜けると元に戻す）。"""
    keep = dict(TM.SPACES)
    try:
        with trees(arm):
            if LR[arm] is not None:
                base = TM.base_algo(model)
                orig = keep[base]
                lo, hi = LR[arm]
                TM.SPACES[base] = lambda trial, _o=orig: _o(LRTrial(trial, lo, hi))
            yield
    finally:
        TM.SPACES.clear()
        TM.SPACES.update(keep)


@contextlib.contextmanager
def ranker_space(arm: str):
    """ランキングの探索空間（ltr.search_space。ltr5 も同じものを使う）の木の本数と学習率の範囲を差し替える。"""
    if LR[arm] is None and int(TREES[arm]) == tuning.SEARCH_N_ESTIMATORS:
        yield
        return
    orig = ltr.search_space
    n = int(TREES[arm])
    lo, hi = LR[arm] if LR[arm] is not None else tuning.lr_range(n)

    def space(trial, n_trees: int = n):
        return orig(LRTrial(trial, lo, hi), n_trees)

    ltr.search_space = space
    try:
        yield
    finally:
        ltr.search_space = orig


def completed(study) -> int:
    import optuna

    return sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)


def trials_done(db: str, name: str) -> int:
    """置き場の記録で終わっている試行の数（記録が無ければ 0）。"""
    if not os.path.exists(db):
        return 0
    import optuna

    try:
        return completed(optuna.load_study(study_name=name, storage=f"sqlite:///{db}"))
    except KeyError:
        return 0


def clean_study(db: str, name: str) -> int:
    """
    置き場の記録から、終わっていない試行（途中で止められた RUNNING・FAIL など）を外し、終わった試行だけの study に作り直す。
    ltr.tune・ltr5.tune は最後にすべての試行の値を読む（値の無い試行があると止まる）ので、ランキングの探索の前に通す。
    外した数を返す（記録が無ければ 0）。Actions の置き場は回が成功したときだけ保存されるので、ふつうは 0。
    """
    if not os.path.exists(db):
        return 0
    import optuna

    storage = f"sqlite:///{db}"
    try:
        study = optuna.load_study(study_name=name, storage=storage)
    except KeyError:
        return 0
    trials = study.trials
    keep = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(keep) == len(trials):
        return 0
    direction = study.direction
    optuna.delete_study(study_name=name, storage=storage)
    optuna.create_study(study_name=name, storage=storage, direction=direction).add_trials(keep)
    return len(trials) - len(keep)


@contextlib.contextmanager
def guarded_study(deadline: float, holder: dict, db: str = None, name: str = None, target: int = None):
    """
    探索の関数の中の optuna.create_study を包む（探索の中身はそのまま）。deadline（time.time() の値）を過ぎたら、その試行が
    終わったところで止める。db を渡すと記録をその SQLite に残し（ltr・ltr5 の探索は記録を残さない作りなので）、終わった試行を
    数えて target までの残りだけ回す。tuning_multi.tune は自分で SQLite に残して残りを数えるので、db を渡さない。
    作った study は holder["study"] に置く（止まったかを数えるため）。
    """
    import optuna

    real = optuna.create_study

    def create_study(*args, **kwargs):
        if db is not None:
            kwargs.update(storage=f"sqlite:///{db}", study_name=name, load_if_exists=True)
        study = real(*args, **kwargs)
        holder["study"] = study
        run = study.optimize

        def stop_at_deadline(st, _trial):
            if time.time() > deadline:
                st.stop()

        def optimize(func, n_trials=None, **kw):
            n = n_trials if target is None else max(0, int(target) - completed(study))
            if not n:
                return
            callbacks = list(kw.pop("callbacks", None) or []) + [stop_at_deadline]
            run(func, n_trials=n, callbacks=callbacks, **kw)

        study.optimize = optimize
        return study

    optuna.create_study = create_study
    try:
        yield
    finally:
        optuna.create_study = real


def tune_key(arm: str, stamp: dict) -> dict:
    return {"model": MODEL, "trees": int(TREES[arm]), "trials": int(TRIALS[arm]),
            "lr": list(LR[arm]) if LR[arm] is not None else None, "from_start": bool(FROM_START[arm]),
            "cutoff": stamp["cutoff"], "data": stamp["built_utc"], "sig": stamp["features_sig"]}


def tune_rows(model: str, frame: pd.DataFrame, arm: str, cutoff, a_start, cal=None):
    """
    探索に使う行（本番の週次と同じ: ホールドアウトより前・ラベルのある行。ltr・ltr5 は R20・収益もある行）。A は A の始まりから。
    ltr5 は (行, 分割) を返す（分割は判断日を暦月の塊にまとめる本番の作り。cal は取引日の暦）。
    """
    src = frame if FROM_START[arm] else frame[pd.to_datetime(frame["Date"]) >= pd.Timestamp(a_start)]
    if model == "ltr":
        return ltr.search_rows(src, cutoff)
    if model == "ltr5":
        sub, _ = ltr5.search_rows(src, cutoff)
        return sub, ltr5.search_folds(sub, cal)
    m = (pd.to_datetime(src["Date"]) <= pd.Timestamp(cutoff)) & src["label"].notna()
    return src[m]


def tune_arm(arm: str, frame: pd.DataFrame, cols: list, stamp: dict, deadline: float, compute: bool = True,
             cal=None):
    """腕の探索。保存済みで条件が同じなら読む。試行がそろわないうちは None（記録は残して次の回で続き）。"""
    p = cpath(f"params_{arm}.json")
    key = tune_key(arm, stamp)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            rec = json.load(fh)
        if rec.get("_key") == key:
            return rec
    if not compute or time.time() > deadline:
        return None
    cutoff, a_start = pd.Timestamp(stamp["cutoff"]), pd.Timestamp(stamp["a_start"])
    holder: dict = {}
    t0 = time.time()
    lr_txt = (f"{LR[arm][0]:g}〜{LR[arm][1]:g}" if LR[arm] is not None
              else "本番の範囲 " + "〜".join(f"{x:g}" for x in tuning.lr_range(TREES[arm])))
    if MODEL in RANKERS:
        db, name = cpath(f"study_{arm}.db"), f"{TAG}_{arm}_{E146.sha(key)}"
        dropped = clean_study(db, name)
        if dropped:
            log(f"  [{arm}] 記録から終わっていない試行を {dropped}件外した（終わった試行だけで続ける）")
        before = trials_done(db, name)
        rows = tune_rows(MODEL, frame, arm, cutoff, a_start, cal)
        sub = rows[0] if MODEL == "ltr5" else rows
        log(f"  [{arm}] 探索（{MODEL}.tune・木 {TREES[arm]}本・{TRIALS[arm]}試行・学習率 {lr_txt}・{len(sub):,}件・"
            f"{pd.to_datetime(sub['Date']).min().date()}〜{pd.to_datetime(sub['Date']).max().date()}・済み {before}試行）")
        with guarded_study(deadline, holder, db=db, name=name, target=TRIALS[arm]), ranker_space(arm):
            if MODEL == "ltr":
                rec = ltr.tune(sub, cols, n_trials=TRIALS[arm], warm=None)
            else:
                rec = ltr5.tune(sub, cols, rows[1], n_trials=TRIALS[arm], warm=None)
        done = trials_done(db, name)
        rec = {"params": {**rec["params"], "n_estimators": int(TREES[arm])},   # ltr.tune の best は本数を 200 で書く
               "_cv": rec["_cv"]}
    elif MODEL in BASE:
        # +10% の lgbm: 本番の週次と同じ tuning.tune（5分割 year_cap_date・PR-AUC）。木の本数と学習率の範囲は引数で渡せるので
        # 差し替えない（A は本番の範囲 = lr_range(200)）。記録はこの台本の SQLite に残して、回をまたいで続きから
        db, name = cpath(f"study_{arm}.db"), f"{TAG}_{arm}_{E146.sha(key)}"
        dropped = clean_study(db, name)
        if dropped:
            log(f"  [{arm}] 記録から終わっていない試行を {dropped}件外した（終わった試行だけで続ける）")
        before = trials_done(db, name)
        sub = tune_rows(MODEL, frame, arm, cutoff, a_start)
        log(f"  [{arm}] 探索（tuning.tune・木 {TREES[arm]}本・{TRIALS[arm]}試行・学習率 {lr_txt}・{len(sub):,}件・"
            f"{pd.to_datetime(sub['Date']).min().date()}〜{pd.to_datetime(sub['Date']).max().date()}・正例率 "
            f"{sub['label'].mean() * 100:.1f}%・済み {before}試行）")
        with guarded_study(deadline, holder, db=db, name=name, target=TRIALS[arm]):
            best = tuning.tune(sub, cols, n_trials=TRIALS[arm], n_splits=5, embargo_days=T.EMBARGO_DAYS,
                               scheme=tuning.PRODUCTION_CV, model="classifier", n_estimators=int(TREES[arm]),
                               lr_bounds=LR[arm], verbose=False)
        done = trials_done(db, name)
        if int(best.get("n_estimators", -1)) != int(TREES[arm]):
            raise SystemExit(f"{arm}: 探索の木の本数 {best.get('n_estimators')} が {TREES[arm]} でない")
        rec = {"params": tuning.params_for("x", store={"x": best}), "_cv": dict(tuning.LAST_CV)}
    else:
        TM.STUDY_DB = cpath(f"optuna_{arm}.db")
        sub = tune_rows(MODEL, frame, arm, cutoff, a_start)
        log(f"  [{arm}] 探索（tuning_multi.tune・木 {TREES[arm]}本・{TRIALS[arm]}試行・学習率 {lr_txt}・{len(sub):,}件・"
            f"{pd.to_datetime(sub['Date']).min().date()}〜{pd.to_datetime(sub['Date']).max().date()}・正例率 "
            f"{sub['label'].mean() * 100:.1f}%）")
        with guarded_study(deadline, holder), tm_space(MODEL, arm):
            rec = TM.tune(MODEL, sub, cols, n_trials=TRIALS[arm], label_spec=LS.for_model(MODEL), warm=None,
                          verbose=False)
        done = completed(holder["study"]) if "study" in holder else 0
        if int(rec["_cv"].get("n_estimators", -1)) != int(TREES[arm]):
            raise SystemExit(f"{arm}: 探索の木の本数 {rec['_cv'].get('n_estimators')} が {TREES[arm]} でない")
    spent = round(time.time() - t0)
    pp = cpath(f"progress_{arm}.json")
    prog = {"seconds": 0, "runs": 0}
    if os.path.exists(pp):
        with open(pp, encoding="utf-8") as fh:
            prog = json.load(fh)
    prog = {"seconds": int(prog.get("seconds", 0)) + spent, "runs": int(prog.get("runs", 0)) + 1, "key": key}
    with open(pp, "w", encoding="utf-8") as fh:
        json.dump(prog, fh, ensure_ascii=False, indent=1)
    if done < TRIALS[arm]:
        log(f"  [{arm}] 時間の上限で止めた（{done}/{TRIALS[arm]}試行・この回 {spent / 60:.0f}分）。次の回で続きから")
        return None
    out = {"params": rec["params"], "_cv": rec["_cv"], "_seconds": prog["seconds"], "_trials": int(done),
           "_runs": prog["runs"], "_key": key}
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    log(f"  [{arm}] 探索がそろった（{done}試行・計 {out['_seconds'] / 60:.0f}分・{prog['runs']}回）/ {cv_text(out['_cv'])}")
    return out


def cv_text(cv: dict) -> str:
    """探索の記録の目的の値（分類は CV の PR-AUC、ランキングは分割平均 NDCG@5）。"""
    if "mean_pr_auc" in cv:
        return f"CV PR-AUC {cv['mean_pr_auc']:.4f}（±{cv.get('std', float('nan')):.4f}）"
    return f"分割平均 NDCG@5 {cv.get('ndcg', float('nan')):.4f}"


# --------------------------------------------------------------------------- #
# 窓（実験146・152 と同じ: A の日付で本番と同じ作りの窓。C は 2018-04-02 以前の行も学習に足す）
# --------------------------------------------------------------------------- #
def plan(frame: pd.DataFrame, a_start, shifts) -> pd.DataFrame:
    """窓ごとのテストの行数と腕ごとの学習の行数。テストが MIN_TEST_ROWS・A の学習が MIN_TRAIN_ROWS に満たない窓は使わない。"""
    rows = []
    a_start = pd.Timestamp(a_start)
    for sh in shifts:
        for f in E146.folds_for(frame["Date"], a_start, sh):
            r = {"shift": sh, "fold": int(f.index), "train_end": str(pd.Timestamp(f.train_end).date()),
                 "n_test": int(E146.test_rows(frame["Date"], f).sum())}
            for arm in ARMS:
                r[f"n_{arm}"] = int(E146.train_rows(frame["Date"], f.train_end, "B" if FROM_START[arm] else "A",
                                                    a_start).sum())
            r["use"] = bool(r["n_test"] >= E146.MIN_TEST_ROWS and r["n_A"] >= E146.MIN_TRAIN_ROWS)
            rows.append(r)
    return pd.DataFrame(rows)


def oof_unit(arm: str, frame: pd.DataFrame, cols: list, params: dict, shift: int, seed: int, p: pd.DataFrame,
             a_start, compute: bool = True):
    """1つの組（腕・ずらし・種）の out-of-fold。使う窓だけ。置いてあれば読む。"""
    f = cpath(f"oof_{arm}_{E146.sha([params, E146.frame_key(frame)])}_sh{shift}_s{seed}.parquet")
    if os.path.exists(f):
        return pd.read_parquet(f)
    if not compute:
        return None
    t0 = time.time()
    use = set(p.loc[(p["shift"] == shift) & p["use"], "fold"].astype(int))
    keep = ["Code", "Date"] + [c for c in ("label", ltr.R20) if c in frame.columns]
    parts = []
    with trees(arm):
        for fo in E146.folds_for(frame["Date"], pd.Timestamp(a_start), shift):
            if int(fo.index) not in use:
                continue
            te = E146.test_rows(frame["Date"], fo)
            tr = E146.train_rows(frame["Date"], fo.train_end, "B" if FROM_START[arm] else "A", pd.Timestamp(a_start))
            part = frame.loc[te, keep].copy()
            part["score"] = E146.fit_score(MODEL, frame, cols, params, seed, tr, te)
            part["fold"] = int(fo.index)
            parts.append(part)
    o = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=keep + ["score", "fold"])
    o.to_parquet(f, index=False)
    log(f"    {MODEL} {arm} ずらし{shift}か月 種{seed}: {o['fold'].nunique()}窓・{len(o):,}件 / {time.time() - t0:.0f}秒")
    return o


def window_table(oofs: dict, shifts) -> pd.DataFrame:
    """腕ごと・ずらしごとに種のスコアを平均し、窓ごとの物差しを並べる（列は腕の名前。窓の鍵は (ずらし, 窓)）。"""
    rows = []
    for sh in shifts:
        per = {arm: average(oofs[(arm, sh)]) for arm in ARMS if oofs.get((arm, sh))}
        if len(per) != len(ARMS):
            continue
        key = ["Date", "Code", "fold"]
        first = per[ARMS[0]][key].reset_index(drop=True)
        for arm in ARMS[1:]:
            if not per[arm][key].reset_index(drop=True).equals(first):
                raise SystemExit(f"腕 {arm} の採点した行が {ARMS[0]} と違う（ずらし {sh}）")
        w = None
        for arm in ARMS:
            m = E146.window_metric(MODEL, per[arm]).rename(columns={"metric": arm, "n": f"n_{arm}"})
            w = m if w is None else w.merge(m, on="fold", how="outer")
        w["shift"] = sh
        rows.append(w)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["fold", "shift", *ARMS])


# --------------------------------------------------------------------------- #
# 確かめ: 今の本番 対 新しい本番（--verify-base）
# --------------------------------------------------------------------------- #
#: 運用者の選択（2026-12-19）: 学習の値は「予測も2009年〜で作る」、入れる前に「確かめてから入れる（推奨）」、確かめ方は
#: 「今の本番 対 新しい本番（推奨）」。予測も 2009年〜の値で作るなら、新しい本番は学習も採点も 2009年〜の値（実験160 の C そのもの）。
#: 今の本番は data-raw（2016-10〜）だけで作った値で 2018-04-03 からの行を学習・採点する。切り替えの前後をそのまま比べる
VERIFY_ARMS = ("A0", "C", "A")
VERIFY_LABELS = {"A0": "A0 今の本番の作り（data-raw だけの値・2018-04-03〜・木200本・実験160 の A の探索の値）",
                 "C": "C 新しい本番の作り（2009年〜の値で学習・採点・木500本・実験160 の C の探索の値）",
                 "A": "A 実験160 の A（2009年〜の値で 2018-04-03〜 を学習・採点・木200本。参考）"}


def base_frame(model: str) -> pd.DataFrame:
    """この回の Build dataset が data-raw だけで作った学習データの model の行（label をそのモデルの定義に引き直したラベルのある行）。"""
    if not os.path.exists(BASE_DATASET):
        raise SystemExit(f"data-raw だけの学習データが無い: {BASE_DATASET}（Run Experiment の Build dataset の後で回す）")
    ds = E146.load_dataset(BASE_DATASET)
    E146.check_label(ds, "この回の data-raw だけの学習データ")
    ds["label"] = LS.labels(ds, model)
    return ds[ds["label"].notna()].reset_index(drop=True)


def oof_unit_base(frame_b: pd.DataFrame, frame_e: pd.DataFrame, cols: list, params: dict, shift: int, seed: int,
                  p: pd.DataFrame, a_start, compute: bool = True):
    """
    A0 の1つの組（ずらし・種）。窓は実験160 と同じ（2009年〜の表の日付で作る E146.folds_for。使う窓も plan の use）。
    学習は data-raw だけの値の行のうち窓の訓練の終わりまで（2018-04-03〜）、採点は data-raw だけの値の行の窓の中。木は A の200本。
    置いてあれば読む。
    """
    f = cpath(f"oofbase_A0_{E146.sha([params, E146.frame_key(frame_b)])}_sh{shift}_s{seed}.parquet")
    if os.path.exists(f):
        return pd.read_parquet(f)
    if not compute:
        return None
    t0 = time.time()
    use = set(p.loc[(p["shift"] == shift) & p["use"], "fold"].astype(int))
    keep = ["Code", "Date", "label"]
    parts = []
    with trees("A"):
        for fo in E146.folds_for(frame_e["Date"], pd.Timestamp(a_start), shift):
            if int(fo.index) not in use:
                continue
            te = E146.test_rows(frame_b["Date"], fo)
            tr = E146.train_rows(frame_b["Date"], fo.train_end, "A", pd.Timestamp(a_start))
            part = frame_b.loc[te, keep].copy()
            part["score"] = E146.fit_score(MODEL, frame_b, cols, params, seed, tr, te)
            part["fold"] = int(fo.index)
            parts.append(part)
    o = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=keep + ["score", "fold"])
    o.to_parquet(f, index=False)
    log(f"    {MODEL} A0 ずらし{shift}か月 種{seed}: {o['fold'].nunique()}窓・{len(o):,}件 / {time.time() - t0:.0f}秒")
    return o


def verify_windows(avg: dict, shift: int) -> tuple:
    """
    ずらし1つぶん。腕ごとに種を平均した採点（avg）を、同じ（銘柄・日・窓）の行にそろえて窓ごとの PR-AUC を並べる。
    返すもの: (窓の表, 件数)。同じ行でラベルが食い違えば止める。
    """
    key = ["Code", "Date", "fold"]
    m = avg["A0"][key + ["label", "score"]].merge(avg["C"][key + ["label", "score"]], on=key, how="inner",
                                                  suffixes=("_A0", "_C"))
    if "A" in avg:
        m = m.merge(avg["A"][key + ["score"]].rename(columns={"score": "score_A"}), on=key, how="left")
    bad = int((m["label_A0"].astype(int) != m["label_C"].astype(int)).sum())
    counts = {"A0": int(len(avg["A0"])), "C": int(len(avg["C"])), "common": int(len(m)), "label_mismatch": bad}
    if bad:
        raise SystemExit(f"同じ（銘柄・日）の行でラベルが食い違う: {bad}行（ずらし {shift}）")
    w = None
    for arm in VERIFY_ARMS:
        if f"score_{arm}" not in m.columns:
            continue
        g = m[["fold", "label_A0", f"score_{arm}"]].rename(columns={"label_A0": "label", f"score_{arm}": "score"})
        wm = E146.window_metric(MODEL, g).rename(columns={"metric": arm, "n": f"n_{arm}"})
        w = wm if w is None else w.merge(wm, on="fold", how="outer")
    w["shift"] = shift
    return w, counts


#: 学習と予測の一致チェック（research/check_train_serve.py）が予測時の控えを残す日数。この期間に値の違う列を数える
LIVE_KEEP_DAYS = 400


def value_diffs(frame_e: pd.DataFrame, frame_b: pd.DataFrame, cols: list, a_start) -> tuple:
    """
    data-raw だけの値と 2009年〜の値が違う行の数を、列ごと・年ごとに数える（A の始まり以降の同じ（銘柄・日）の行。件数だけ）。
    許容は学習と予測の一致チェック（check_train_serve.compare）と同じ（rtol 1e-6・atol 1e-9・両方欠測は同じ）。
    予測も 2009年〜の値で作るので、切り替える前に控えた予測の行と比べない列（features.REDEFINED）を決めるのに使う。
    返すもの: (列ごとの表, 比べた行の数)
    """
    import numpy as np

    a_start = pd.Timestamp(a_start)
    e = frame_e[frame_e["Date"] >= a_start]
    b = frame_b[frame_b["Date"] >= a_start]
    m = e[["Code", "Date"] + cols].merge(b[["Code", "Date"] + cols], on=["Code", "Date"], how="inner",
                                          suffixes=("__e", "__b"))
    recent = m["Date"] >= m["Date"].max() - pd.Timedelta(days=LIVE_KEEP_DAYS)
    yr = m["Date"].dt.year
    rows = []
    for c in cols:
        x = pd.to_numeric(m[c + "__b"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(m[c + "__e"], errors="coerce").to_numpy(dtype=float)
        bad = ~np.isclose(x, y, rtol=1e-6, atol=1e-9, equal_nan=True)
        if not bad.any():
            continue
        rec = {"column": c, "rows": int(bad.sum()), "recent": int((bad & recent.to_numpy()).sum()),
               "base_nan_ext_value": int((np.isnan(x) & ~np.isnan(y)).sum()),
               "base_value_ext_nan": int((~np.isnan(x) & np.isnan(y)).sum())}
        for k, v in pd.Series(bad, index=m.index).groupby(yr).sum().items():
            rec[f"y{int(k)}"] = int(v)
        rows.append(rec)
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["recent", "rows"], ascending=False).reset_index(drop=True)
    return out, {"rows": int(len(m)), "recent_rows": int(recent.sum()), "cols": len(cols)}


def print_value_diffs(d: pd.DataFrame, n: dict) -> None:
    print(f"\n■ 値の作りの違い（A の始まり以降の同じ行 {n['rows']:,}行・{n['cols']}列。直近{LIVE_KEEP_DAYS}日 {n['recent_rows']:,}行）")
    if not len(d):
        print("  違う列は無い")
        return
    rec = d[d["recent"] > 0]
    print(f"  違う行のある列 {len(d)}本 / そのうち直近{LIVE_KEEP_DAYS}日にも違う行がある列 {len(rec)}本（予測の控えと比べない列の候補）")
    years = [c for c in d.columns if c.startswith("y")]
    for r in rec.itertuples(index=False):
        rr = r._asdict()
        print(f"    {rr['column']:<30} 直近 {rr['recent']:>5} / 全 {rr['rows']:>6}（今の作りは欠測 {rr['base_nan_ext_value']:,}・"
              f"2009年〜は欠測 {rr['base_value_ext_nan']:,}）/ 年ごと "
              + " ".join(f"{k[1:]}:{int(rr[k])}" for k in years if pd.notna(rr.get(k)) and int(rr[k])))
    old = d[d["recent"] == 0]
    print(f"  直近{LIVE_KEEP_DAYS}日には違いが無い列 {len(old)}本（昔の行だけ違う。履歴の長さが足りない頃の値）")


def verify_base(shifts, seeds, budget: float) -> int:
    """今の本番（A0）と新しい本番（C）を同じ窓・同じ行で比べる。判定は回す前に決めた「平均が正・上の窓が過半」。"""
    if MODEL in RANKERS:
        raise SystemExit("確かめ（--verify-base）は分類のモデルだけ")
    print("=" * 78)
    print(f"実験160 の確かめ: 今の本番 対 新しい本番（{MODEL}・428列・物差し {metric_name(MODEL)}）")
    for arm in VERIFY_ARMS:
        print(f"  {VERIFY_LABELS[arm]}")
    print(f"  窓は実験160 と同じ（ずらし {shifts}か月・種 {seeds}）。同じ（銘柄・日）の行で比べる")
    print("=" * 78)
    # 本番の学習に写す探索の値も、丸めずに出す（--export-params と同じ行）。値の取り出しの回を別に回さずに済む
    # （同じ実験名の順番待ちは1つしか持てないので、続けて2つ起動すると前の待ちが取り消される）
    export_params()
    stamp = prepare()
    cols = list(stamp["columns"])
    a_start = pd.Timestamp(stamp["a_start"])
    frame_e = model_frame(MODEL)
    recs = {arm: tune_arm(arm, frame_e, cols, stamp, 0.0, compute=False) for arm in ARMS}
    miss = [arm for arm, r in recs.items() if r is None]
    if miss:
        raise SystemExit(f"置き場に探索の値が無い: {miss}（先に実験160 の {MODEL} をそろえる）")
    frame_b = base_frame(MODEL)
    absent = [c for c in cols if c not in frame_b.columns]
    if absent:
        raise SystemExit(f"data-raw だけの学習データに {len(absent)}列が無い: {absent[:5]}")
    if abs((pd.Timestamp(frame_b["Date"].min()) - a_start).days) > 7:
        raise SystemExit(f"data-raw だけの学習データの最初の日 {frame_b['Date'].min().date()} が A の始まり {a_start.date()} と大きく違う")
    p = plan(frame_e, a_start, shifts)
    log(f"[data] 2009年〜の値の行 {len(frame_e):,} / data-raw だけの値の行 {len(frame_b):,}（{frame_b['Date'].min().date()}〜"
        f"{frame_b['Date'].max().date()}）/ 窓 {int(p['use'].sum())}")
    vd, vn = value_diffs(frame_e, frame_b, cols, a_start)
    vd.to_csv(cpath("verify_value_diffs.csv"), index=False)
    print_value_diffs(vd, vn)
    tables, counts, complete = [], {}, True
    for sh in shifts:
        units = {arm: [] for arm in VERIFY_ARMS}
        for sd in seeds:
            units["C"].append(oof_unit("C", frame_e, cols, recs["C"]["params"], sh, sd, p, a_start, compute=False))
            units["A"].append(oof_unit("A", frame_e, cols, recs["A"]["params"], sh, sd, p, a_start, compute=False))
            units["A0"].append(oof_unit_base(frame_b, frame_e, cols, recs["A"]["params"], sh, sd, p, a_start,
                                             compute=elapsed_min() < budget))
        if any(u is None for u in units["C"]):
            raise SystemExit(f"置き場に C の採点が無い（ずらし {sh}）。先に実験160 の {MODEL} をそろえる")
        if any(u is None for u in units["A0"]):
            complete = False
            continue
        avg = {arm: average(us) for arm, us in units.items() if us and all(u is not None for u in us)}
        w, c = verify_windows(avg, sh)
        tables.append(w)
        counts[sh] = c
        print(f"  ずらし{sh}か月: 採点した行 A0 {c['A0']:,} / C {c['C']:,} / 同じ行 {c['common']:,} / ラベルの食い違い "
              f"{c['label_mismatch']}")
    summary = {"model": MODEL, "counts": counts, "complete": bool(complete)}
    if not complete:
        print("  時間切れで A0 がそろっていない。同じ入口でもう一度回すと続きから")
    else:
        w = pd.concat(tables, ignore_index=True).dropna(subset=["A0", "C"])
        w.to_csv(cpath("windows_verify_base.csv"), index=False)
        j = E151.judge_up((w["C"] - w["A0"]).to_numpy())
        summary["result"] = {"mean_A0": float(w["A0"].mean()), "mean_C": float(w["C"].mean()), **j}
        print(f"\n■ 確かめ（窓ごと・種 {len(seeds)}つの平均。{metric_name(MODEL)}）")
        print(f"  C−A0: A0 {w['A0'].mean():.4f} / C {w['C'].mean():.4f} / 差 {j['mean']:+.4f}（SE {j['se']:.4f}・"
              f"z {j['z']:+.2f}）/ C が上の窓 {j['wins']}/{j['n']}（{j['need']} 以上）/ 同じ窓 {j['ties']}")
        if "A" in w.columns and w["A"].notna().all():
            ja = E151.judge_up((w["C"] - w["A"]).to_numpy())
            jb = E151.judge_up((w["A"] - w["A0"]).to_numpy())
            summary["reference"] = {"C_minus_A": ja, "A_minus_A0": jb, "mean_A": float(w["A"].mean())}
            print(f"  参考 C−A（実験160 の比べ方を同じ行で）: 差 {ja['mean']:+.4f}（z {ja['z']:+.2f}）/ C が上の窓 "
                  f"{ja['wins']}/{ja['n']}")
            print(f"  参考 A−A0（同じ形で値の作りだけ違う）: 差 {jb['mean']:+.4f}（z {jb['z']:+.2f}）/ A が上の窓 "
                  f"{jb['wins']}/{jb['n']}")
        print("\n■ 判定（回す前に決めた: 平均が正・上の窓が過半）: 新しい本番の作りは "
              + ("「上がる」→ 本番を新しい作りにする案を出す（決めるのは運用者）" if j["up"]
                 else "「上がる」とは言えない（入れる前に運用者に相談）"))
    summary["minutes"] = round(elapsed_min(), 1)
    with open(cpath("verify_base.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    return 0


def export_params() -> int:
    """
    置き場の探索の結果（params_A.json・params_C.json）を、丸めずに腕ごとに1行（`[params] {JSON}`）で出して終わる。
    本番の学習に実験160 の値をそのまま写すため（運用者の選択 2026-12-19「7本とも C」・「探索はせず実験160 で探した値で学習だけ」）。
    値は JSON の浮動小数点のまま（Python の repr と同じで、読み直すと同じ値になる）。出すのは探索の値と記録（_cv）だけ。
    """
    found = 0
    for arm in ARMS:
        p = cpath(f"params_{arm}.json")
        if not os.path.exists(p):
            print(f"[params] {MODEL} {arm}: 置き場に無い")
            continue
        with open(p, encoding="utf-8") as fh:
            rec = json.load(fh)
        out = {"model": MODEL, "arm": arm, "params": rec["params"], "cv": rec.get("_cv"), "key": rec.get("_key"),
               "trials": rec.get("_trials"), "seconds": rec.get("_seconds"), "runs": rec.get("_runs")}
        print("[params] " + json.dumps(out, ensure_ascii=False, sort_keys=True))
        found += 1
    if not found:
        raise SystemExit(f"{MODEL}: 置き場に探索の結果が無い（{CACHE}）")
    return 0


def short(params: dict) -> str:
    skip = {"objective", "boosting_type", "n_jobs", "verbose", "random_state", "subsample_freq"}
    return ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                     for k, v in sorted(params.items()) if k not in skip)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験160: 昔のデータ（2009年〜）を足して探索し直す形を、ほかの7本で確かめる")
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--trials-a", type=int, default=TRIALS["A"])
    ap.add_argument("--trials-c", type=int, default=TRIALS["C"])
    ap.add_argument("--shifts", default=",".join(map(str, SHIFTS)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budget", type=float, default=BUDGET_MIN, help="新しい計算を始めてよい時間（分）")
    ap.add_argument("--rebuild", action="store_true", help="表を作り直す（以前の結果は使えなくなる）")
    ap.add_argument("--dry", action="store_true", help="表と窓の行数だけ出す（探索・学習しない）")
    ap.add_argument("--raw-dir", default=None, help="手元の確かめだけ: 保管の変換を通さず、この置き場で表を作る")
    ap.add_argument("--export-params", action="store_true",
                    help="置き場の探索の結果を丸めずに出して終わる（表は作らない。本番の学習に写すため）")
    ap.add_argument("--verify-base", action="store_true",
                    help="確かめ: 今の本番の作り（data-raw だけの値・A）と新しい本番の作り（2009年〜の値・C）を同じ窓・同じ行で比べる"
                         "（分類のモデルだけ。実験160 のそのモデルがそろってから）")
    args = ap.parse_args(argv)
    if args.raw_dir and os.environ.get("GITHUB_ACTIONS") == "true":
        raise SystemExit("--raw-dir は手元の確かめだけ（Actions では保管の変換から作る）")
    configure(args.model)
    if args.export_params:
        return export_params()
    TRIALS.update({"A": int(args.trials_a), "C": int(args.trials_c)})
    shifts = [int(x) for x in args.shifts.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.verify_base:
        return verify_base(shifts, seeds, float(args.budget))
    deadline = T0 + float(args.budget) * 60.0
    print("=" * 78)
    print(f"実験160 昔のデータ（2009年〜）を足して探索し直す形を {MODEL} で確かめる（428列。物差し {metric_name(MODEL)}）")
    for arm in ARMS:
        print(f"  {LABELS[arm]}: 木 {TREES[arm]}本・{TRIALS[arm]}試行")
    print(f"  窓のずらし {shifts}か月 / 種 {seeds} / 上限 {args.budget:g}分 / 置き場 research/_data/oof/{TAG}/")
    print("=" * 78)
    stamp = prepare(args.rebuild, args.raw_dir)
    cols = list(stamp["columns"])
    mcols = E146.ranker_cols(MODEL, cols)
    frame = model_frame(MODEL)
    cal = load_cal() if MODEL == "ltr5" else None
    a_start = pd.Timestamp(stamp["a_start"])
    p = plan(frame, a_start, shifts)
    used = p[p["use"]]
    log(f"[data] {MODEL} の行 {len(frame):,}（{frame['Date'].min().date()}〜{frame['Date'].max().date()}）/ 探索の期間 〜"
        f"{stamp['cutoff']} / 窓 {len(used)}（ずらし {shifts}）/ 窓の学習の行（中央値）"
        + " / ".join(f"{arm} {int(used[f'n_{arm}'].median()) if len(used) else 0:,}" for arm in ARMS)
        + f" / テストの行（中央値）{int(used['n_test'].median()) if len(used) else 0:,}")
    if args.dry:
        for _, r in used.iterrows():
            print(f"    ずらし{r['shift']} 窓{r['fold']}: 学習〜{r['train_end']}・テスト {r['n_test']:,}行 / 学習 A "
                  f"{r['n_A']:,}・C {r['n_C']:,}")
        return 0
    recs, oofs = {}, {}

    def run_oof(arm):
        for sh in shifts:
            for sd in seeds:
                o = oof_unit(arm, frame, mcols, recs[arm]["params"], sh, sd, p, a_start,
                             compute=elapsed_min() < args.budget)
                if o is not None:
                    oofs.setdefault((arm, sh), []).append(o)

    # 順番: A の探索 → A の窓 → C の探索（長い）→ C の窓。時間切れなら次の回で続きから
    for arm in ARMS:
        rec = tune_arm(arm, frame, mcols, stamp, deadline, cal=cal)
        if rec is not None:
            recs[arm] = rec
            run_oof(arm)
    have = {arm: arm in recs and all(len(oofs.get((arm, sh), [])) == len(seeds) for sh in shifts) for arm in ARMS}
    summary = {"model": MODEL, "stamp": {k: v for k, v in stamp.items() if k != "columns"},
               "windows_used": int(len(used)), "arms": {}}
    print(f"\n■ 1. 探索（本番の週次と同じ関数。{'分割平均 NDCG@5' if MODEL in RANKERS else 'CV の PR-AUC'}。"
          "楽観側に出る。パラメータ選び用）")
    for arm in ARMS:
        info = {"trees": TREES[arm], "trials": TRIALS[arm], "lr": LR[arm], "from_start": FROM_START[arm]}
        if arm in recs:
            info.update({"seconds": recs[arm]["_seconds"], "cv": cv_text(recs[arm]["_cv"]), "params": recs[arm]["params"]})
            print(f"  {LABELS[arm]}: {cv_text(recs[arm]['_cv'])} / 探索 計 {recs[arm]['_seconds'] / 60:.0f}分"
                  f"（{recs[arm]['_runs']}回）")
            print(f"     {short(recs[arm]['params'])}")
        else:
            print(f"  {LABELS[arm]}: 探索の途中")
        summary["arms"][arm] = info
    complete = all(have.values())
    print(f"\n■ 2. 窓ごと（境界を {'/'.join(map(str, shifts))}か月ずらし、種 {len(seeds)}つの平均。{metric_name(MODEL)}）")
    if complete:
        w = window_table(oofs, shifts).dropna(subset=list(ARMS))
        j = E151.judge_up((w["C"] - w["A"]).to_numpy())
        w.to_csv(cpath("windows_C_A.csv"), index=False)
        summary["result"] = {"mean_A": float(w["A"].mean()), "mean_C": float(w["C"].mean()), **j}
        print(f"  C−A: A {w['A'].mean():.4f} / C {w['C'].mean():.4f} / 差 {j['mean']:+.4f}（SE {j['se']:.4f}・z {j['z']:+.2f}）"
              f" / C が上の窓 {j['wins']}/{j['n']}（{j['need']} 以上）/ 同じ窓 {j['ties']}")
        print(f"\n■ 3. 判定（§135。回す前に決めた: 平均が正・上の窓が過半）: {MODEL} は "
              + ("「上がる」→ C の形にする本番の案を出す（決めるのは運用者）" if j["up"] else "「上がる」とは言えない（今の形のまま）"))
    else:
        n_have = {arm: sum(len(oofs.get((arm, sh), [])) for sh in shifts) for arm in ARMS}
        print("  まだそろっていない（" + " / ".join(f"{arm} {n_have[arm]}/{len(shifts) * len(seeds)}組" for arm in ARMS) + "）")
    summary["complete"] = bool(complete)
    summary["minutes"] = round(elapsed_min(), 1)
    with open(cpath("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    log("すべてそろった" if complete else f"時間切れで止めた（{elapsed_min():.0f}分）。同じ入口のファイルでもう一度回すと続きから")
    return 0


if __name__ == "__main__":
    sys.exit(main())
