#!/usr/bin/env python3
"""
実験152: +10% の lgbm（本番の基準モデル）を、J-Quants の保管から足した昔のデータ（2009年〜）の学習データで探索し直すと、
今の作りより良くなるか。木の本数・試行数を増やした作りも並べる（docs/MODEL_ADOPTION_RULES.md §126）。検証だけ。本番は変えない。

経緯: 実験151（2018年4月〜の学習データだけで、木200本・50試行と500本・100試行を比べる）を回している途中の運用者の問い
（2026-12-13）「学習データがプレミアムにしたことで2009年まで使えることによる変更でもあります。今の検証に含まれてますか？」
→ 含まれていない（実験146 は2009年〜を本番のパラメータのまま比べただけ）と答えると「というより今の実験151がいらないです」
（実験151 は「今止める（推奨）」で取り消し）。選択（AskUserQuestion）: 列「420列で比べる」、腕「A・B・C の3つ（推奨）」、
判定「上がるか（平均が正・過半）（推奨）」。

腕（同じ表・同じ420列・同じテストの窓。学習に使う行の始まりと探索の条件だけが違う。どの腕も自分の学習の範囲で探索し直す）
  A  今の作り: 2018-04-03 からの行・木200本・50試行・学習率 0.01〜0.2（12/19 の週次と同じ条件）
  B  2009年からの行・木200本・50試行・学習率 0.01〜0.2
  C  2009年からの行・木500本・100試行・学習率 0.002〜0.12（実験151 の B と同じ探索の条件）
表は、保管の一括を data-raw の形に直して足したデータ（research/jq_archive_convert.py。実験146 と同じ）から、今のコードの
build_dataset で作る（420列。2009〜2015年の行は有報の47列が欠測 — EDINET DB の提出日が2016年度から。§124-3）。
窓は A の日付（2018-04-03 以降）で本番と同じ作りの out-of-fold を 0/2/4か月ずらし、種 42・7・123 の平均（実験146 と同じ窓）。
B と C は各窓の学習に、2018-04-02 以前の行も足す（窓の学習の最終日より前だけ）。

判定（先に決めた。結果を見てから変えない）: 窓ごとの PR-AUC の差（B − A・C − A）の平均が正で、上の窓が過半（n//2 + 1 以上）
なら「上がる」→ その作りを本番の +10% の lgbm にする案を、週次の時間の見積り（この回の探索の時間から）と一緒に出す。
決めるのは運用者。SE・z・C − B は参考。

探索は本番の週次と同じ tuning.tune（year_cap_date の5分割・目的関数 PR-AUC・ホールドアウトより前の行）。C の探索は手元の
見積りで約3.7時間かかり、1回の Run Experiment（330分）に収まらないので、Optuna の記録を置き場（research/_data/oof/e152/）の
SQLite に残し、時間の上限を過ぎたらその試行の終わりで止めて、次の回で続きから探索する（tuning.tune の中身は変えない。
この台本の中で study の作り方だけ差し替える。resumable_study）。

回し方（docs/MODEL_ADOPTION_RULES.md §126）
  1回目: exp=e152_old_data_trees.py archive=convert（スワップも付く）。表を作って置き、時間の許す分だけ探索・窓を計算する
  2回目以降: exp=e152_old_data_trees.py（archive は no。置いた表と記録の続きから。そろえば判定を出す）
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

HERE =os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
sys.path.insert(0, RESEARCH)
sys.path.insert(0, HERE)
import e146_old_data as E146  # noqa: E402
import e151_lgbm_trees as E151  # noqa: E402
import features as F  # noqa: E402
import lab  # noqa: E402
import train_model as T  # noqa: E402
import tuning  # noqa: E402
from e25_auc_noise import average  # noqa: E402

TAG = "e152"
DATA_DIR = lab.DATA_DIR
CACHE = os.path.join(DATA_DIR, "oof", TAG)
ARCHIVE = os.path.join(DATA_DIR, "jq_archive")
EXT_RAW = os.path.join(DATA_DIR, "e152_raw")
BASE_DATASET = os.path.join(DATA_DIR, "dataset.parquet")
#: 列の組（12/19 の週次からの本番の420列）。回す時点の既定を名前で固定する
BASE_PRESET = "all_plus_prog_listing_vol_book_shape_dd_recent_tx_financial_edinet"
A_START_EXPECTED = E146.A_START_EXPECTED
ARMS = ("A", "B", "C")
#: True = 表の最初の行（2009年〜）から学ぶ。False = A の始まり（2018-04-03）から
FROM_START = {"A": False, "B": True, "C": True}
TREES = {"A": tuning.SEARCH_N_ESTIMATORS, "B": tuning.SEARCH_N_ESTIMATORS, "C": 500}
TRIALS = {"A": 50, "B": 50, "C": 100}
#: 学習率の探索範囲。A・B は今の決まり（本数に合わせる。200本で 0.01〜0.2）、C は実験151 の B と同じ「0.002〜0.12」
LR = {"A": tuning.lr_range(tuning.SEARCH_N_ESTIMATORS), "B": tuning.lr_range(tuning.SEARCH_N_ESTIMATORS),
      "C": (0.002, 0.12)}
LABELS = {"A": "A 今の作り（2018-04〜・200本・50試行）", "B": "B 2009年〜・200本・50試行",
          "C": "C 2009年〜・500本・100試行"}
#: 判定する差（回す前に決めた）と、参考に並べる差
JUDGED = (("B", "A"), ("C", "A"))
REFERENCE = (("C", "B"),)
N_SPLITS = 5
SEEDS = (42, 7, 123)
SHIFTS = (0, 2, 4)
BUDGET_MIN = 270.0
T0 = time.time()

log = E146.log


def cpath(name: str) -> str:
    return os.path.join(CACHE, name)


def elapsed_min() -> float:
    return (time.time() - T0) / 60.0


def lr_bounds(arm: str) -> tuple:
    lo, hi = LR[arm]
    return (float(lo), float(hi))


def columns() -> list:
    cols = list(F.columns(BASE_PRESET))
    if F.DEFAULT_PRESET != BASE_PRESET:
        log(f"[warn] 本番の既定の列の組（{F.DEFAULT_PRESET}）が、この実験の組（{BASE_PRESET}）と違う")
    return cols


# --------------------------------------------------------------------------- #
# 表（2009年〜・420列）
# --------------------------------------------------------------------------- #
def edinet_coverage_by_year(frame: pd.DataFrame) -> dict:
    """年ごとの「有報の47列のどれかが付いた行」の割合。"""
    ed = list(F.GROUPS["edinet_core_mcap"])
    cov = frame[ed].notna().any(axis=1)
    return {int(y): round(float(v), 3) for y, v in cov.groupby(pd.to_datetime(frame["Date"]).dt.year).mean().items()}


def prepare(rebuild: bool = False) -> tuple[pd.DataFrame, list, dict]:
    """1回目に表を作って置き、以降の回はそれを使う（探索・窓の結果を同じ表で積み上げるため）。"""
    os.makedirs(CACHE, exist_ok=True)
    pf, ps = cpath("frame.parquet"), cpath("stamp.json")
    if not rebuild and os.path.exists(pf) and os.path.exists(ps):
        with open(ps, encoding="utf-8") as fh:
            stamp = json.load(fh)
        frame = E146.load_dataset(pf)
        log(f"[data] 1回目に作った表を使う（{stamp['built_utc']} 作成・{stamp['rows']:,}行・{stamp['date_min']}〜"
            f"{stamp['date_max']}・A の始まり {stamp['a_start']}・{len(stamp['columns'])}列）")
        return frame, stamp["columns"], stamp
    if not os.path.isdir(ARCHIVE) or not os.listdir(ARCHIVE):
        raise SystemExit("保管の tar が無い（1回目は Run Experiment の入力 archive=convert で回す）")
    if not os.path.exists(BASE_DATASET):
        raise SystemExit(f"足す前の学習データが無い: {BASE_DATASET}（Run Experiment の Build dataset の後で回す）")
    cols = columns()
    base = E146.load_dataset(BASE_DATASET)
    absent = [c for c in cols if c not in base.columns]
    if absent:
        raise SystemExit(f"足す前の学習データに {len(absent)}列が無い（今のコードで作った420列でない）: {absent[:5]}")
    E146.check_label(base, "足す前の学習データ")
    a_start = pd.Timestamp(base["Date"].min())
    if abs((a_start - A_START_EXPECTED).days) > 7:
        raise SystemExit(f"足す前の学習データの最初の日 {a_start.date()} が本番の trainFrom（{A_START_EXPECTED.date()}）と大きく違う")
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
    log("2. 足したデータで学習データを作る（build_dataset.py --data-dir。今のコード = 420列・有報は提出日の125日後から）")
    E146.run_build(EXT_RAW, cpath("dataset_ext.parquet"))
    shutil.rmtree(EXT_RAW, ignore_errors=True)
    ext = E146.load_dataset(cpath("dataset_ext.parquet"))
    E146.check_label(ext, "足した学習データ")
    absent = [c for c in cols if c not in ext.columns]
    if absent:
        raise SystemExit(f"足した学習データに {len(absent)}列が無い: {absent[:5]}")
    E146.print_checks(E146.dataset_checks(ext, base, cols, a_start))
    cov = edinet_coverage_by_year(ext)
    print("  有報の47列が付いた行の割合（年ごと）: " + " / ".join(f"{y} {v * 100:.0f}%" for y, v in cov.items()))
    frame = ext[list(dict.fromkeys(["Code", "Date", "label"] + cols))].copy()
    frame.to_parquet(pf, index=False)
    os.remove(cpath("dataset_ext.parquet"))
    stamp = {"built_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "rows": int(len(frame)),
             "rows_before_a": int((frame["Date"] < a_start).sum()), "a_start": str(a_start.date()),
             "date_min": str(frame["Date"].min().date()), "date_max": str(frame["Date"].max().date()),
             "edinet_coverage": cov, "features_sig": F.signature(cols), "columns": cols}
    with open(ps, "w", encoding="utf-8") as fh:
        json.dump(stamp, fh, ensure_ascii=False, indent=1)
    log(f"[data] 表を作った: {stamp['rows']:,}行（A の始まりより前 {stamp['rows_before_a']:,}行）・{len(cols)}列"
        f"（{stamp['features_sig']}）")
    return frame, cols, stamp


# --------------------------------------------------------------------------- #
# 探索（本番の週次と同じ tuning.tune。記録を SQLite に残して、回をまたいで続きから）
# --------------------------------------------------------------------------- #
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


@contextlib.contextmanager
def resumable_study(db: str, name: str, target: int, deadline: float):
    """
    tuning.tune の中の optuna.create_study を、置き場の SQLite に記録を残す study に差し替える（探索の中身はそのまま）。
    終わった試行を数えて残りだけ回し、deadline（time.time() の値）を過ぎたら、その試行が終わったところで止める。
    """
    import optuna

    real = optuna.create_study

    def create_study(*args, **kwargs):
        study = real(*args, storage=f"sqlite:///{db}", study_name=name, load_if_exists=True, **kwargs)
        run = study.optimize

        def stop_at_deadline(st, _trial):
            if time.time() > deadline:
                st.stop()

        def optimize(func, n_trials=None, **kw):
            left = max(0, int(target) - completed(study))
            if left == 0:
                return
            callbacks = list(kw.pop("callbacks", None) or []) + [stop_at_deadline]
            run(func, n_trials=left, callbacks=callbacks, **kw)

        study.optimize = optimize
        return study

    optuna.create_study = create_study
    try:
        yield
    finally:
        optuna.create_study = real


def tune_key(arm: str, cutoff, stamp: dict) -> dict:
    return {"trees": int(TREES[arm]), "trials": int(TRIALS[arm]), "lr": list(lr_bounds(arm)),
            "from_start": bool(FROM_START[arm]), "cutoff": str(pd.Timestamp(cutoff).date()), "data": stamp["built_utc"],
            "sig": stamp["features_sig"]}


def tune_rows(frame: pd.DataFrame, arm: str, cutoff, a_start) -> pd.DataFrame:
    """探索に使う行: ホールドアウトより前・ラベルのある行。A は A の始まりから。"""
    m = (frame["Date"] <= pd.Timestamp(cutoff)) & frame["label"].notna()
    if not FROM_START[arm]:
        m &= frame["Date"] >= pd.Timestamp(a_start)
    return frame[m]


def tune_arm(arm: str, frame: pd.DataFrame, cols: list, cutoff, stamp: dict, deadline: float, compute: bool = True):
    """腕の探索。保存済みで条件が同じなら読む。試行がそろわないうちは None（記録は残して次の回で続き）。"""
    p = cpath(f"params_{arm}.json")
    key = tune_key(arm, cutoff, stamp)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            rec = json.load(fh)
        if rec.get("_key") == key:
            return rec
    if not compute or time.time() > deadline:
        return None
    db, name = cpath(f"study_{arm}.db"), f"{TAG}_{arm}_{E146.sha(key)}"
    sub = tune_rows(frame, arm, cutoff, stamp["a_start"])
    before = trials_done(db, name)
    log(f"  [{arm}] 探索（tuning.tune・木 {TREES[arm]}本・{TRIALS[arm]}試行 × {N_SPLITS}分割・学習率 "
        f"{lr_bounds(arm)[0]:g}〜{lr_bounds(arm)[1]:g}・{len(sub):,}件・{sub['Date'].min().date()}〜・済み {before}試行）")
    t0 = time.time()
    with resumable_study(db, name, TRIALS[arm], deadline):
        params = tuning.tune(sub, cols, n_trials=TRIALS[arm], n_splits=N_SPLITS, embargo_days=T.EMBARGO_DAYS,
                             scheme=tuning.PRODUCTION_CV, model="classifier", n_estimators=TREES[arm],
                             lr_bounds=lr_bounds(arm), verbose=False)
    spent = round(time.time() - t0)
    pp = cpath(f"progress_{arm}.json")
    prog = {"seconds": 0, "runs": 0}
    if os.path.exists(pp):
        with open(pp, encoding="utf-8") as fh:
            prog = json.load(fh)
    prog = {"seconds": int(prog.get("seconds", 0)) + spent, "runs": int(prog.get("runs", 0)) + 1, "key": key}
    with open(pp, "w", encoding="utf-8") as fh:
        json.dump(prog, fh, ensure_ascii=False, indent=1)
    done = trials_done(db, name)
    if done < TRIALS[arm]:
        log(f"  [{arm}] 時間の上限で止めた（{done}/{TRIALS[arm]}試行・この回 {spent / 60:.0f}分）。次の回で続きから")
        return None
    if int(params.get("n_estimators", -1)) != int(TREES[arm]):
        raise SystemExit(f"{arm}: 探索の結果の木の本数 {params.get('n_estimators')} が {TREES[arm]} でない")
    rec = {"params": tuning.params_for("x", store={"x": params}), "_cv": dict(tuning.LAST_CV),
           "_seconds": prog["seconds"], "_trials": done, "_runs": prog["runs"], "_key": key}
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1, default=float)
    cv = rec["_cv"]
    log(f"  [{arm}] 探索がそろった（{done}試行・計 {rec['_seconds'] / 60:.0f}分・{prog['runs']}回）/ CV PR-AUC "
        f"{cv['mean_pr_auc']:.4f}（±{cv['std']:.4f}）/ 学習率 {rec['params'].get('learning_rate', float('nan')):.4f}")
    return rec


# --------------------------------------------------------------------------- #
# 窓（実験146 と同じ: A の日付で本番と同じ作りの窓。B・C は 2018-04-02 以前の行も学習に足す）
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
    f = cpath(f"oof_{arm}_{E146.sha(params)}_sh{shift}_s{seed}.parquet")
    if os.path.exists(f):
        return pd.read_parquet(f)
    if not compute:
        return None
    t0 = time.time()
    use = set(p.loc[(p["shift"] == shift) & p["use"], "fold"].astype(int))
    parts = []
    for fo in E146.folds_for(frame["Date"], pd.Timestamp(a_start), shift):
        if int(fo.index) not in use:
            continue
        te = E146.test_rows(frame["Date"], fo)
        tr = E146.train_rows(frame["Date"], fo.train_end, "B" if FROM_START[arm] else "A", pd.Timestamp(a_start))
        part = frame.loc[te, ["Code", "Date", "label"]].copy()
        part["score"] = E146.fit_score("lgbm", frame, cols, params, seed, tr, te)
        part["fold"] = int(fo.index)
        parts.append(part)
    o = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["Code", "Date", "label", "score", "fold"])
    o.to_parquet(f, index=False)
    log(f"    {arm} ずらし{shift}か月 種{seed}: {o['fold'].nunique()}窓・{len(o):,}件 / {time.time() - t0:.0f}秒")
    return o


def window_table(oofs: dict, shifts, arms=ARMS) -> pd.DataFrame:
    """腕ごと・ずらしごとに種のスコアを平均し、窓ごとの PR-AUC を並べる（列は腕の名前。窓の鍵は (ずらし, 窓)）。"""
    rows = []
    for sh in shifts:
        per = {}
        for arm in arms:
            parts = oofs.get((arm, sh))
            if parts:
                per[arm] = average(parts)
        if len(per) != len(arms):
            continue
        key = ["Date", "Code", "fold"]
        first = per[arms[0]][key].reset_index(drop=True)
        for arm in arms[1:]:
            if not per[arm][key].reset_index(drop=True).equals(first):
                raise SystemExit(f"腕 {arm} の採点した行が {arms[0]} と違う（ずらし {sh}）")
        w = None
        for arm in arms:
            m = E146.window_metric("lgbm", per[arm]).rename(columns={"metric": arm, "n": f"n_{arm}"})
            w = m if w is None else w.merge(m, on="fold", how="outer")
        w["shift"] = sh
        rows.append(w)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["fold", "shift", *arms])


def short(params: dict) -> str:
    return E151.short(params)


#: 非公開の下書き（Release e146-work。Run Experiment の入力 private_out=e146-work で上げる。名前に e152_ と run の ID が付く）
#: に写すもの。運用者の依頼（2026-12-14）「新たに追加された学習期間（昔）のデータのEDAとバリデーションチェックをして
#: アーティファクトで見してほしいです」: 実験152 が使った表そのものを手元で確かめるため（公開の成果物・ログには出さない）
PRIVATE_OUT = os.path.join(DATA_DIR, "private_out")
PRIVATE_FILES = ("frame.parquet", "stamp.json")


def write_private_out(cache: str = None, out: str = None) -> int:
    """置いた表と記録（PRIVATE_FILES）を、上げる置き場に e152_ を付けた名前で写す。写した数を返す。"""
    cache = CACHE if cache is None else cache
    out = PRIVATE_OUT if out is None else out
    missing = [n for n in PRIVATE_FILES if not os.path.exists(os.path.join(cache, n))]
    if missing:
        raise SystemExit(f"置いた表が無い（{', '.join(missing)}）。先に archive=convert の回で表を作る")
    os.makedirs(out, exist_ok=True)
    for name in PRIVATE_FILES:
        shutil.copy2(os.path.join(cache, name), os.path.join(out, f"{TAG}_{name}"))
    return len(PRIVATE_FILES)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験152: 2009年からの学習データで +10% の lgbm を探索し直すと良くなるか")
    ap.add_argument("--trials-a", type=int, default=TRIALS["A"])
    ap.add_argument("--trials-b", type=int, default=TRIALS["B"])
    ap.add_argument("--trials-c", type=int, default=TRIALS["C"])
    ap.add_argument("--shifts", default=",".join(map(str, SHIFTS)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budget", type=float, default=BUDGET_MIN, help="新しい計算を始めてよい時間（分）")
    ap.add_argument("--rebuild", action="store_true", help="表を作り直す（以前の結果は使えなくなる）")
    ap.add_argument("--export", action="store_true",
                    help="置いた表と記録を非公開の下書きに上げる置き場に写すだけ（計算しない。入力 private_out=e146-work と一緒に）")
    args = ap.parse_args(argv)
    if args.export:
        n = write_private_out()
        log(f"置いた表と記録を {PRIVATE_OUT} に写した（{n}ファイル。private_out=e146-work なら非公開の下書きに上がる）")
        return 0
    TRIALS.update({"A": int(args.trials_a), "B": int(args.trials_b), "C": int(args.trials_c)})
    shifts = [int(x) for x in args.shifts.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    deadline = T0 + float(args.budget) * 60.0
    print("=" * 78)
    print("実験152 2009年からの学習データで +10% の lgbm を探索し直すと良くなるか（420列）")
    for arm in ARMS:
        print(f"  {LABELS[arm]}: 木 {TREES[arm]}本・{TRIALS[arm]}試行・学習率 {lr_bounds(arm)[0]:g}〜{lr_bounds(arm)[1]:g}")
    print(f"  窓のずらし {shifts}か月 / 種 {seeds} / 上限 {args.budget:g}分")
    print("=" * 78)
    frame, cols, stamp = prepare(args.rebuild)
    a_start = pd.Timestamp(stamp["a_start"])
    cutoff, _, _ = T.holdout_bounds(frame["Date"], T.HOLDOUT_MONTHS, T.EMBARGO_DAYS)
    p = plan(frame, a_start, shifts)
    used = p[p["use"]]
    log(f"[data] 探索の期間 〜{cutoff.date()} / 窓 {len(used)}（ずらし {shifts}）/ 窓の学習の行（中央値）"
        + " / ".join(f"{arm} {int(used[f'n_{arm}'].median()):,}" for arm in ARMS)
        + f" / テストの行（中央値）{int(used['n_test'].median()):,}")
    if "edinet_coverage" in stamp:
        print("  有報の47列が付いた行の割合（年ごと）: "
              + " / ".join(f"{y} {v * 100:.0f}%" for y, v in stamp["edinet_coverage"].items()))
    recs, oofs = {}, {}

    def run_oof(arm):
        for sh in shifts:
            for sd in seeds:
                o = oof_unit(arm, frame, cols, recs[arm]["params"], sh, sd, p, a_start, compute=elapsed_min() < args.budget)
                if o is not None:
                    oofs.setdefault((arm, sh), []).append(o)

    # 順番: A・B の探索 → A・B の窓 → C の探索（長い）→ C の窓。時間切れなら次の回で続きから
    for arm in ("A", "B"):
        rec = tune_arm(arm, frame, cols, cutoff, stamp, deadline)
        if rec is not None:
            recs[arm] = rec
    for arm in ("A", "B"):
        if arm in recs:
            run_oof(arm)
    rec = tune_arm("C", frame, cols, cutoff, stamp, deadline)
    if rec is not None:
        recs["C"] = rec
        run_oof("C")
    have = {arm: arm in recs and all(len(oofs.get((arm, sh), [])) == len(seeds) for sh in shifts) for arm in ARMS}
    summary = {"stamp": {k: v for k, v in stamp.items() if k != "columns"}, "cutoff": str(cutoff.date()),
               "windows_used": int(len(used)), "arms": {}}
    print("\n■ 1. 探索（year_cap_date の5分割。楽観側に出る。パラメータ選び用）")
    for arm in ARMS:
        info = {"trees": TREES[arm], "trials": TRIALS[arm], "lr": list(lr_bounds(arm)), "from_start": FROM_START[arm]}
        if arm in recs:
            cv = recs[arm]["_cv"]
            info.update({"seconds": recs[arm]["_seconds"], "cv_pr_auc": cv.get("mean_pr_auc"), "params": recs[arm]["params"]})
            print(f"  {LABELS[arm]}: CV PR-AUC {cv['mean_pr_auc']:.4f}（±{cv['std']:.4f}）/ ROC {cv['mean_roc_auc']:.4f} / "
                  f"探索 計 {recs[arm]['_seconds'] / 60:.0f}分（{recs[arm]['_runs']}回）")
            print(f"     {short(recs[arm]['params'])}")
        else:
            db, name = cpath(f"study_{arm}.db"), f"{TAG}_{arm}_{E146.sha(tune_key(arm, cutoff, stamp))}"
            print(f"  {LABELS[arm]}: 探索の途中（{trials_done(db, name)}/{TRIALS[arm]}試行）")
        summary["arms"][arm] = info
    results = {}
    for pair_list, title in ((JUDGED, "判定（§126。回す前に決めた: 平均が正・上の窓が過半）"), (REFERENCE, "参考")):
        for x, y in pair_list:
            if not (have[x] and have[y]):
                continue
            w = window_table(oofs, shifts, arms=(y, x)).dropna(subset=[x, y])
            j = E151.judge_up((w[x] - w[y]).to_numpy())
            results[f"{x}-{y}"] = {"mean_" + y: float(w[y].mean()), "mean_" + x: float(w[x].mean()), **j}
            w.to_csv(cpath(f"windows_{x}_{y}.csv"), index=False)
    print(f"\n■ 2. 窓ごと（境界を {'/'.join(map(str, shifts))}か月ずらし、種 {len(seeds)}つの平均。PR-AUC）")
    for k, j in results.items():
        x, y = k.split("-")
        verdict = ""
        if (x, y) in JUDGED:
            verdict = " → 「上がる」" if j["up"] else " → 「上がる」とは言えない"
        print(f"  {x}−{y}: {y} {j['mean_' + y]:.4f} / {x} {j['mean_' + x]:.4f} / 差 {j['mean']:+.4f}（SE {j['se']:.4f}・"
              f"z {j['z']:+.2f}）/ {x} が上の窓 {j['wins']}/{j['n']}（{j['need']} 以上）/ 同じ窓 {j['ties']}{verdict}")
    summary["results"] = results
    complete = all(have.values())
    if complete:
        ups = [f"{x}−{y}" for x, y in JUDGED if results.get(f"{x}-{y}", {}).get("up")]
        print("\n■ 3. 判定（§126）: " + ("「上がる」: " + "・".join(ups) + "（その作りを本番の +10% の lgbm にする案を、"
                                       "週次の時間の見積りと一緒に出す。決めるのは運用者）" if ups
                                       else "B・C とも「上がる」とは言えない: 今の作りのまま"))
    summary["complete"] = bool(complete)
    summary["minutes"] = round(elapsed_min(), 1)
    with open(cpath("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    log("すべてそろった" if complete else f"時間切れで止めた（{elapsed_min():.0f}分）。同じ args でもう一度回すと続きから")
    return 0


if __name__ == "__main__":
    sys.exit(main())
