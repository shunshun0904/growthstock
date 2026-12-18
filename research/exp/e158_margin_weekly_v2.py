#!/usr/bin/env python3
"""
実験158: 週次の信用残の8列を、変化率の定義を直した第2版（research/margin_weekly.py の version=2）にして、+10% の木3本（lgbm・xgb・cat）を
§7 で判定する（docs/MODEL_ADOPTION_RULES.md §133）。検証だけ。本番は変えない（build_dataset.MARGIN_WEEKLY の既定は 0）。

経緯（2026-12-18）: 運用者の依頼「信用取引系の特徴量9列ですが、その生の値よりかは前日との変化率のほうが大事かと思います。…0や無限大
（算出不可）のようなことも起きえるので確認とそれを受けて、各列における変化率の定義を決めましょう」→ 0 の株数の組を数えて（売り残は
前の週が 0 の組が週の組の 34.9%）、選択（AskUserQuestion）「前週比と4週前比」「対称な増減率」「売りの割合の差」「残して変化率も使う」。
続けて「週次更新の前にやはり実験してほしいです」→ xgb・cat のパラメータは「420列で探索し直してから」。実験157（§132。第1版の列・
本番のパラメータ）は回さずに、この実験に置き換えた。

比べ方
  表   保管の一括を data-raw の形に直したデータ（実験152〜156 と同じ変換）から、列無し（420列）と列有り（428列。SWEEP_MARGIN_WEEKLY=2）
       の2つを作る。どちらも SWEEP_SPLIT_UNITS=1（12/19 の週次から本番）・SWEEP_MARGIN_PL 空。行と420列が同じでなければ止める
  lgbm 腕 C（2009年からの行で学習・木500本・実験152 の C の探索の結果。実験156 と同じ）
  xgb・cat  本番の形（A の始まり 2018-04 からの行で学習・木200本）。パラメータはこの実験の中で、列無しの表（420列）で探索し直す。
       週次と同じ作り（research/exp/e15_tune_all.py）: A の始まりから・ホールドアウト（12か月・20日空け。train_model.holdout_bounds）
       より手前・本番の分割（年×時価総額帯で層別・日付単位）と目的関数（PR-AUC）・100試行（列が変わった週の数）。探索の記録
       （optuna）はこの実験の置き場に置き、時間切れでも続きから。列有り・対照にも同じパラメータを使う（§7: 足した列で探索し直さない）
  対照 P  列有りの表の8列を、同じ日付の行どうしで入れ替えた表（e44_shortsale.permuted・種 PERM_SEED）。行・ラベル・420列が同じで、
       8列は日ごとの値の組が同じでなければ止める
  窓・種・物差し  実験156 と同じ（A の日付で本番と同じ作りの out-of-fold を 0/2/4か月ずらし、種 42・7・123 の平均。33窓。PR-AUC）

判定（§7・2026-09-26 改訂。回す前に決めた。結果を見てから変えない）: モデルごとに、窓ごとの差 D = 列有り − 列無し の平均が正・対照の差
P − 列無し の平均を上回る・列有りが上の窓が過半（33窓なら17以上）の3つ（実験150 の judge7）。3本のうち2本以上が満たせば、8列（第2版）
を学習と毎日の予測に足す本番の案を出す（決めるのは運用者）。1本以下なら入れない（記録だけ）。SE・z は参考。

表を作った直後の確かめ（集計だけ。銘柄ごとの値・値の分布は出さない）
  1. 行（銘柄・日・ラベル）が2つの表で同じ・420列が1ビットも同じ・ラベルが本番の +10% の定義と同じ
  2. 足した8列の値ありの割合（週次の信用残の始まり 2012-02 より前・昔の期間・今の期間・年ごと）
  3. 無限大 0・生の値の3列が負でない・対称な増減率が −2〜+2・売りの割合の差が −1〜+1。外れたら止める（件数だけ）。端の値（±2・0）の
     件数と、時価総額を超える行（止めない）も数える

回し方（docs/MODEL_ADOPTION_RULES.md §133）
  1回目: exp=e158_margin_weekly_v2.py archive=convert（スワップも付く）。表・探索・窓を時間の許す分だけ
  2回目以降: exp=e158_margin_weekly_v2.py（archive は no。置いた表・探索・窓の続きから。そろえば判定を出す）

ログには件数・割合・日付・精度だけを出す（銘柄・値は出さない）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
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
import e151_lgbm_trees as E151  # noqa: E402
import e153_split_units as E153  # noqa: E402
import features as F  # noqa: E402
import lab  # noqa: E402
import label_specs as LS  # noqa: E402
import margin_weekly as MW  # noqa: E402
import tune_budget as TB  # noqa: E402
import tuning  # noqa: E402
import tuning_multi as TM  # noqa: E402
from e44_shortsale import permuted  # noqa: E402

TAG = "e158"
DATA_DIR = lab.DATA_DIR
CACHE = os.path.join(DATA_DIR, "oof", TAG)
ARCHIVE = os.path.join(DATA_DIR, "jq_archive")
EXT_RAW = os.path.join(DATA_DIR, "e158_raw")
BASE_DATASET = os.path.join(DATA_DIR, "dataset.parquet")
VERSION = 2
NEW_COLS = list(MW.columns(VERSION))
MODELS = ("lgbm", "xgb", "cat")
#: 探索し直すモデル（lgbm は実験152 の C の探索の結果）
TUNE_MODELS = ("xgb", "cat")
#: 探索1回にかかる時間の見込み（分）。週次の 50試行・373列で xgb 33分・cat 13分（2026-12-11 の回）→ 100試行・420列で約2.3倍に
#: 余裕をみた。探索は途中で止められないので、上限までにこれが終わらないときは始めない（ジョブの時間切れで置き場ごと失わない）
TUNE_EST_MIN = {"xgb": 90.0, "cat": 45.0}
#: 腕（C = 2009年からの行で学習。A = A の始まりからの行で学習）
ARM = {"lgbm": "C", "xgb": "A", "cat": "A"}
VARIANTS = ("off", "on", "perm")
VARIANT_JA = {"off": "列無し（420列）", "on": "列有り（428列。第2版の8列）", "perm": "対照 P（428列。8列を日付の中で入れ替え）"}
LABELS = {"lgbm": "lgbm 腕 C（2009年〜・木500本・実験152 の C の設定）",
          "xgb": "xgb 本番の形（2018-04〜・木200本・420列で探索し直したパラメータ）",
          "cat": "cat 本番の形（2018-04〜・木200本・420列で探索し直したパラメータ）"}
PARAMS_E152 = E153.PARAMS_E152
SEEDS = (42, 7, 123)
SHIFTS = (0, 2, 4)
BUDGET_MIN = 270.0
PERM_SEED = 20261218
#: 保管の一括の週次の信用残の始まり（それより前の行は8列とも欠測になる）
MARGIN_FROM = pd.Timestamp("2012-02-01")
LEVEL_COLS = ("mrgw_long_days", "mrgw_short_days", "mrgw_long_mcap")
SYM_COLS = ("mrgw_long_sym_1w", "mrgw_long_sym_4w", "mrgw_short_sym_1w", "mrgw_short_sym_4w")
SHARE_COLS = ("mrgw_sshare_chg_1w",)
SHORT = {"mrgw_long_days": "買日数", "mrgw_short_days": "売日数", "mrgw_long_mcap": "買/時価", "mrgw_long_sym_1w": "買1週",
         "mrgw_long_sym_4w": "買4週", "mrgw_short_sym_1w": "売1週", "mrgw_short_sym_4w": "売4週", "mrgw_sshare_chg_1w": "売割合1週"}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cpath(name: str) -> str:
    return os.path.join(CACHE, name)


def elapsed_min() -> float:
    return (time.time() - T0) / 60.0


def columns(var: str) -> list:
    base = E153.columns()
    return base if var == "off" else base + NEW_COLS


def lgbm_params() -> dict:
    return tuning.params_for("x", store={"x": dict(PARAMS_E152["C"])})


def build_env(on: bool, base: dict = None) -> dict:
    """
    表を作る build_dataset.py の環境変数。分割の単位の直しは両方とも入れ、信用評価損益率は両方とも入れない。
    2026-12-19 の週次から本番の既定は第2版の8列（build_dataset.MARGIN_WEEKLY = 2）なので、列無しは 0 を明示する（空だと既定の 2）。
    """
    env = dict(os.environ if base is None else base)
    env["SWEEP_SPLIT_UNITS"] = "1"
    env["SWEEP_MARGIN_PL"] = ""
    env["SWEEP_MARGIN_WEEKLY"] = str(VERSION) if on else "0"
    return env


def run_build(data_dir: str, out: str, on: bool) -> list:
    """build_dataset.py を別の場所のデータで回す（SWEEP_MARGIN_WEEKLY だけ変える）。"""
    cmd = [sys.executable, os.path.join(RESEARCH, "build_dataset.py"), "--data-dir", data_dir, "--out", out]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=build_env(on))
    lines = (p.stdout + "\n" + p.stderr).strip().splitlines()
    keep = [x for x in lines if x.startswith(("[mrgw]", "[split]", "[sweep]"))]
    for ln in keep + lines[-12:]:
        print("    " + ln)
    if p.returncode != 0:
        raise SystemExit(f"学習データを作れなかった（{VARIANT_JA['on' if on else 'off']}・終了コード {p.returncode}）")
    log(f"学習データを作った: {os.path.basename(out)}（{(time.time() - t0) / 60:.1f}分）")
    return keep


def coverage(frame: pd.DataFrame, a_start: pd.Timestamp) -> dict:
    """足した列の値ありの割合（期間ごと・年ごと）。値の分布は出さない。"""
    d = pd.to_datetime(frame["Date"])
    parts = {"信用残の始まり（2012-02）より前": d < MARGIN_FROM,
             "昔（2012-02 から A の始まりより前）": (d >= MARGIN_FROM) & (d < a_start),
             "今（A の始まりから）": d >= a_start}
    out = {}
    for name, msk in parts.items():
        n = int(msk.sum())
        out[name] = {"rows": n, **{c: (float(frame.loc[msk, c].notna().mean() * 100) if n else None) for c in NEW_COLS}}
    print("  足した列の値ありの割合（%）:")
    for k, v in out.items():
        cells = "・".join(f"{SHORT[c]} {v[c]:.1f}" for c in NEW_COLS if v[c] is not None)
        print(f"    {k} {v['rows']:,}行: {cells if cells else '行なし'}")
    by = frame.assign(_y=d.dt.year).groupby("_y")[NEW_COLS].apply(lambda g: g.notna().mean() * 100)
    print("  年ごとの値あり（%。" + "/".join(SHORT[c] for c in NEW_COLS) + "）:")
    for y, r in by.iterrows():
        print(f"    {int(y)}: " + "/".join(f"{r[c]:.0f}" for c in NEW_COLS))
    out["by_year"] = {int(y): {c: float(r[c]) for c in NEW_COLS} for y, r in by.iterrows()}
    return out


def validity(frame: pd.DataFrame) -> dict:
    """
    足した8列の作りの誤りの印を数える（件数だけ）。無限大・生の値の負・範囲の外（対称な増減率 −2〜+2・売りの割合の差 −1〜+1）が
    1行でもあれば止める。端の値（±2・±1・0）と、時価総額との比が 1 を超える行（止めない）も数える。
    """
    out, bad = {}, []
    for c in NEW_COLS:
        x = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)
        r = {"present": int(np.isfinite(x).sum()), "inf": int(np.isinf(x).sum())}
        if c in LEVEL_COLS:
            r["negative"] = int((x < 0).sum())
        else:
            lim = 2.0 if c in SYM_COLS else 1.0
            r["outside"] = int(((x < -lim) | (x > lim)).sum())
            r["plus_edge"] = int((x == lim).sum())
            r["minus_edge"] = int((x == -lim).sum())
            r["zero"] = int((x == 0).sum())
        if c == "mrgw_long_mcap":
            r["above_1"] = int((x > 1.0).sum())
        out[c] = r
        if r["inf"] or r.get("negative", 0) or r.get("outside", 0):
            bad.append(c)
    parts = []
    for c, r in out.items():
        s = f"{SHORT[c]} 無限大 {r['inf']}"
        if "negative" in r:
            s += f"・負 {r['negative']}"
        if "outside" in r:
            s += f"・範囲の外 {r['outside']}・+端 {r['plus_edge']:,}・−端 {r['minus_edge']:,}・0 {r['zero']:,}"
        if "above_1" in r:
            s += f"・1 を超える {r['above_1']:,}行"
        parts.append(s)
    print("  足した列の確かめ（件数）: " + " / ".join(parts))
    if bad:
        raise SystemExit(f"足した列に作りの誤りの印がある（無限大・負・範囲の外）: {bad}")
    return out


def build_tables(data_dir: str, a_start: pd.Timestamp) -> tuple:
    """data_dir から列無し・列有りの2つの表を作って確かめ、列有りの表と stamp を CACHE に置く。"""
    os.makedirs(CACHE, exist_ok=True)
    pf, ps = cpath("frame_on.parquet"), cpath("stamp.json")
    base_cols = columns("off")
    ds, notes = {}, {}
    for v in ("off", "on"):
        log(f"2. 学習データを作る: {VARIANT_JA[v]}（build_dataset.py --data-dir。SWEEP_MARGIN_WEEKLY={VERSION if v == 'on' else '空'}・"
            "SWEEP_SPLIT_UNITS=1・SWEEP_MARGIN_PL=空）")
        out = cpath(f"dataset_{v}.parquet")
        notes[v] = run_build(data_dir, out, on=(v == "on"))
        ds[v] = E146.load_dataset(out)
        E146.check_label(ds[v], VARIANT_JA[v])
        absent = [c for c in columns(v) if c not in ds[v].columns]
        if absent:
            raise SystemExit(f"{VARIANT_JA[v]}に {len(absent)}列が無い: {absent[:5]}")
    if any(c in ds["off"].columns for c in set(NEW_COLS) | set(MW.COLUMNS)):
        raise SystemExit("列無しの表に週次の信用残の列がある（SWEEP_MARGIN_WEEKLY が効いていない）")
    if any(c in ds["on"].columns for c in set(MW.COLUMNS) - set(NEW_COLS)):
        raise SystemExit("列有りの表に第1版の列がある（版が違う）")
    log("3. 2つの表の確かめ")
    key = ["Code", "Date", "label"]
    if not ds["off"][key].reset_index(drop=True).equals(ds["on"][key].reset_index(drop=True)):
        raise SystemExit("2つの表の行（銘柄・日・ラベル）が違う（列を足す作りは行を変えないはず）")
    print(f"  行は同じ: {len(ds['off']):,}行（A の始まりより前 {int((ds['off']['Date'] < a_start).sum()):,}行）")
    changed = [c for c in base_cols if not E153.same_values(ds["off"][c], ds["on"][c]).all()]
    if changed:
        raise SystemExit(f"420列のうち値が変わった列がある（列を足す作りがほかの列を変えた）: {changed[:10]}")
    print(f"  420列は2つの表で1ビットも同じ（{len(base_cols)}列）")
    cov = coverage(ds["on"], a_start)
    val = validity(ds["on"])
    frame = ds["on"][list(dict.fromkeys(key + columns("on")))].copy()
    frame.to_parquet(pf, index=False)
    for v in ("off", "on"):
        os.remove(cpath(f"dataset_{v}.parquet"))
    stamp = {"built_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "rows": int(len(frame)),
             "rows_before_a": int((frame["Date"] < a_start).sum()), "a_start": str(a_start.date()),
             "date_min": str(frame["Date"].min().date()), "date_max": str(frame["Date"].max().date()),
             "features_sig_off": F.signature(columns("off")), "features_sig_on": F.signature(columns("on")),
             "version": VERSION, "coverage": cov, "validity": val, "build_notes": notes}
    with open(ps, "w", encoding="utf-8") as fh:
        json.dump(stamp, fh, ensure_ascii=False, indent=1, default=str)
    log(f"[data] 表を作った: {stamp['rows']:,}行・{len(columns('on'))}列（列無しは同じ表の {len(columns('off'))}列）")
    return frame, stamp


def prepare(rebuild: bool = False) -> tuple:
    """1回目に2つの表を作って確かめ、列有りの表（428列）だけを置く（列無しは同じ表の420列）。以降の回はそれを使う。"""
    os.makedirs(CACHE, exist_ok=True)
    pf, ps = cpath("frame_on.parquet"), cpath("stamp.json")
    if not rebuild and os.path.exists(pf) and os.path.exists(ps):
        with open(ps, encoding="utf-8") as fh:
            stamp = json.load(fh)
        if stamp.get("version") != VERSION:
            raise SystemExit(f"置いてある表の版 {stamp.get('version')} が {VERSION} と違う（--rebuild で作り直す）")
        frame = E146.load_dataset(pf)
        log(f"[data] 1回目に作った表を使う（{stamp['built_utc']} 作成・{stamp['rows']:,}行・{stamp['date_min']}〜"
            f"{stamp['date_max']}・A の始まり {stamp['a_start']}）")
        return frame, stamp
    if not os.path.isdir(ARCHIVE) or not os.listdir(ARCHIVE):
        raise SystemExit("保管の tar が無い（1回目は Run Experiment の入力 archive=convert で回す）")
    if not os.path.exists(BASE_DATASET):
        raise SystemExit(f"足す前の学習データが無い: {BASE_DATASET}（Run Experiment の Build dataset の後で回す）")
    base = E146.load_dataset(BASE_DATASET)
    a_start = pd.Timestamp(base["Date"].min())
    if abs((a_start - E146.A_START_EXPECTED).days) > 7:
        raise SystemExit(f"足す前の学習データの最初の日 {a_start.date()} が本番の trainFrom と大きく違う")
    del base
    log("1. 保管の一括を data-raw の形に直して足す（research/jq_archive_convert.py。実験152〜156 と同じ）")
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
    out = build_tables(EXT_RAW, a_start)
    shutil.rmtree(EXT_RAW, ignore_errors=True)
    return out


def tune_frame(frame: pd.DataFrame, a_start) -> pd.DataFrame:
    """探索に使う行: 週次と同じく A の始まりから・ホールドアウト（12か月・20日空け）より手前・ラベルあり（e15_tune_all と同じ）。"""
    from train_model import EMBARGO_DAYS, HOLDOUT_MONTHS, holdout_bounds

    d = pd.to_datetime(frame["Date"])
    a = d >= pd.Timestamp(a_start)
    train_end, _, _ = holdout_bounds(d[a], HOLDOUT_MONTHS, EMBARGO_DAYS)
    return frame[a & (d <= train_end) & frame["label"].notna()]


def tune(frame: pd.DataFrame, a_start, budget: float, elapsed) -> dict:
    """
    xgb・cat を列無しの表（420列）で探索し直す（週次と同じ作り・100試行）。結果は CACHE の params_<モデル>.json に置き、次の回は
    読むだけ。optuna の記録も CACHE に置くので、時間切れで止まっても同じ試行から続く。探索を始められない（時間切れ）なら None。
    """
    for m in TUNE_MODELS:
        if LS.for_model(m) != LS.for_model("lgbm"):
            raise SystemExit(f"{m} のラベルが +10% の lgbm と違う（表の label をそのまま使えない）")
    TM.STUDY_DB = cpath("optuna_e158.db")
    cols = columns("off")
    out = {}
    for m in TUNE_MODELS:
        f = cpath(f"params_{m}.json")
        if os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                out[m] = json.load(fh)
            continue
        if elapsed() + TUNE_EST_MIN[m] > budget:
            log(f"{m} の探索（見込み {TUNE_EST_MIN[m]:.0f}分）が上限 {budget:g}分までに終わらない（今 {elapsed():.0f}分）ので始めない")
            return None
        sub = tune_frame(frame, a_start)
        log(f"4. {m} を420列で探索し直す（{TB.FULL_TRIALS}試行・{len(sub):,}件・{sub['Date'].min().date()}〜"
            f"{sub['Date'].max().date()}・正例率 {sub['label'].mean() * 100:.1f}%）")
        t0 = time.time()
        rec = TM.tune(m, sub, cols, n_trials=TB.FULL_TRIALS, label_spec=LS.for_model(m), warm=None)
        with open(f, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, ensure_ascii=False, indent=1, default=str)
        log(f"   {m}: 探索の CV PR-AUC {rec['_cv']['mean_pr_auc']:.4f}・{rec['_cv']['n_trials']}試行・"
            f"列 {rec['_cv']['n_features']}（指紋 {rec['_cv']['features_sig']}）/ {(time.time() - t0) / 60:.0f}分")
        out[m] = rec
    return out


def model_params(m: str, tuned: dict) -> dict:
    """lgbm は実験152 の C。xgb・cat はこの実験で420列で探索し直したもの（列の指紋・木の本数・ラベルを確かめる）。"""
    if m == "lgbm":
        return lgbm_params()
    import train_multi as TMU

    why = TMU.untuned([m], {m: tuned[m]}, columns("off"))
    if why:
        raise SystemExit(f"{m} の探索の結果が今の420列の学習に使えない（{why[m]}）")
    return dict(tuned[m]["params"])


def perm_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """対照 P の表。8列だけを同じ日付の行どうしで入れ替える（行・ラベル・ほかの列はそのまま）。"""
    return permuted(frame, NEW_COLS, PERM_SEED)


def check_perm(frame: pd.DataFrame, pf: pd.DataFrame, base_cols: list = None) -> dict:
    """
    対照 P の表の確かめ。外れたら止める。入れ替わった行の数を返す（件数だけ）。
    base_cols は入れ替えない列（既定は420列）。行・ラベル・base_cols が同じで、8列は日ごとの値の組が同じ（並びだけ違う）こと
    """
    base_cols = columns("off") if base_cols is None else list(base_cols)
    key = ["Code", "Date", "label"]
    if not frame[key].reset_index(drop=True).equals(pf[key].reset_index(drop=True)):
        raise SystemExit("対照の表の行（銘柄・日・ラベル）が列有りの表と違う")
    changed = [c for c in base_cols if not E153.same_values(frame[c], pf[c]).all()]
    if changed:
        raise SystemExit(f"対照の表で、入れ替えない列の値が変わった: {changed[:5]}")
    for c in NEW_COLS:
        a = frame.groupby("Date")[c].apply(lambda s: tuple(sorted(s.dropna().tolist())))
        b = pf.groupby("Date")[c].apply(lambda s: tuple(sorted(s.dropna().tolist())))
        if not a.equals(b):
            raise SystemExit(f"対照の表の {c} の日ごとの値の組が列有りの表と違う（入れ替え以外の変化）")
    moved = np.zeros(len(frame), dtype=bool)
    for c in NEW_COLS:
        moved |= ~E153.same_values(frame[c].reset_index(drop=True), pf[c].reset_index(drop=True))
    return {"rows": int(len(frame)), "moved_rows": int(moved.sum())}


def oof_unit(model: str, var: str, frame_v: pd.DataFrame, prm: dict, shift: int, seed: int, p: pd.DataFrame, a_start,
             compute: bool = True):
    """1つの組（モデル・表・ずらし・種）の out-of-fold。置いてあれば読むだけ。"""
    arm = ARM[model]
    f = cpath(f"oof_{model}_{arm}_{var}_{E146.sha(prm)}_sh{shift}_s{seed}.parquet")
    if os.path.exists(f):
        return pd.read_parquet(f)
    if not compute:
        return None
    t0 = time.time()
    cols = columns(var)
    use = set(p.loc[(p["shift"] == shift) & p["use"], "fold"].astype(int))
    parts = []
    for fo in E146.folds_for(frame_v["Date"], pd.Timestamp(a_start), shift):
        if int(fo.index) not in use:
            continue
        te = E146.test_rows(frame_v["Date"], fo)
        tr = E146.train_rows(frame_v["Date"], fo.train_end, "B" if arm == "C" else "A", pd.Timestamp(a_start))
        part = frame_v.loc[te, ["Code", "Date", "label"]].copy()
        part["score"] = E146.fit_score(model, frame_v, cols, prm, seed, tr, te)
        part["fold"] = int(fo.index)
        parts.append(part)
    o = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["Code", "Date", "label", "score", "fold"])
    os.makedirs(CACHE, exist_ok=True)
    o.to_parquet(f, index=False)
    log(f"    {model} {VARIANT_JA[var]} ずらし{shift}か月 種{seed}: {o['fold'].nunique()}窓・{len(o):,}件 / {time.time() - t0:.0f}秒")
    return o


def decision(n_pass: int) -> str:
    """§133 の先に決めた読み方（§7: 3本のうち2本以上）。"""
    if n_pass >= 2:
        return "「満たす」（3本のうち2本以上）: 8列（第2版）を学習と毎日の予測に足す本番の案を出す"
    return "「満たさない」（3本のうち1本以下）: 入れない（記録だけ）"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験158: 変化率の定義を直した週次の信用残の8列を +10% の木3本で §7 の判定")
    ap.add_argument("--shifts", default=",".join(map(str, SHIFTS)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budget", type=float, default=BUDGET_MIN, help="新しい計算を始めてよい時間（分）")
    ap.add_argument("--rebuild", action="store_true", help="表を作り直す（以前の結果は使えなくなる）")
    args = ap.parse_args(argv)
    shifts = [int(x) for x in args.shifts.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    print("=" * 78)
    print(f"実験158 週次の信用残の8列（第2版: {', '.join(NEW_COLS)}）を +10% の木3本で §7 の判定（列無し 420列・列有り 428列・対照 P）")
    for m in MODELS:
        print(f"  {LABELS[m]}")
    print(f"  lgbm の設定: {E151.short(lgbm_params())}")
    print(f"  窓のずらし {shifts}か月 / 種 {seeds} / 上限 {args.budget:g}分")
    print("=" * 78)
    frame, stamp = prepare(args.rebuild)
    a_start = pd.Timestamp(stamp["a_start"])
    tuned = tune(frame, a_start, args.budget, elapsed_min)
    if tuned is None:
        log("時間切れで止めた（探索の途中）。同じ args でもう一度回すと続きから")
        return 0
    prms = {m: model_params(m, tuned) for m in MODELS}
    print("  探索し直したパラメータ（420列・この実験の置き場）:")
    for m in TUNE_MODELS:
        cv = tuned[m]["_cv"]
        print(f"    {m}: CV PR-AUC {cv['mean_pr_auc']:.4f}（±{cv['std']:.4f}）・{cv['n_trials']}試行・{cv['train_rows']:,}件・"
              f"探索の学習の最後の日 {cv['train_to']}・{E151.short(prms[m])}")
    pf = perm_frame(frame)
    chk = check_perm(frame, pf)
    log(f"[data] 対照 P の表: {chk['rows']:,}行のうち8列のどれかが入れ替わった行 {chk['moved_rows']:,}"
        f"（行・ラベル・420列は列有りと同じ・8列は日ごとの値の組が同じ）")
    p = E153.plan(frame, a_start, shifts)
    used = p[p["use"]]
    log(f"[data] 窓 {len(used)}（ずらし {shifts}）/ 窓の学習の行（中央値）C {int(used['n_C'].median()):,}・"
        f"A {int(used['n_A'].median()):,} / テストの行（中央値）{int(used['n_test'].median()):,}")
    oofs = {}
    for m in MODELS:
        for var in VARIANTS:
            fv = pf if var == "perm" else frame
            for sh in shifts:
                for sd in seeds:
                    o = oof_unit(m, var, fv, prms[m], sh, sd, p, a_start, compute=elapsed_min() < args.budget)
                    if o is not None:
                        oofs.setdefault((f"{m}_{var}", sh), []).append(o)
    summary = {"stamp": {k: stamp.get(k) for k in ("built_utc", "rows", "a_start", "date_min", "date_max", "version")},
               "windows_used": int(len(used)), "perm": chk, "results": {},
               "tuned_cv": {m: {k: tuned[m]["_cv"].get(k) for k in ("mean_pr_auc", "std", "n_trials", "train_rows", "train_to",
                                                                     "n_features", "features_sig")} for m in TUNE_MODELS}}
    print(f"\n■ 窓ごと（境界を {'/'.join(map(str, shifts))}か月ずらし、種 {len(seeds)}つの平均。PR-AUC）")
    passed, complete = [], True
    for m in MODELS:
        keys = tuple(f"{m}_{v}" for v in VARIANTS)
        if not all(len(oofs.get((k, sh), [])) == len(seeds) for k in keys for sh in shifts):
            done = sum(len(v) for k, v in oofs.items() if k[0] in keys)
            print(f"  {LABELS[m]}: 途中（{done} / {len(VARIANTS) * len(shifts) * len(seeds)} の組）")
            complete = False
            continue
        w = E153.window_table(oofs, shifts, keys).dropna(subset=list(keys))
        d_on = (w[keys[1]] - w[keys[0]]).to_numpy()
        d_p = (w[keys[2]] - w[keys[0]]).to_numpy()
        j7 = E150.judge7(d_on, d_p)
        jz = E153.verdict(d_on)
        summary["results"][m] = {"mean_off": float(w[keys[0]].mean()), "mean_on": float(w[keys[1]].mean()),
                                 "mean_perm": float(w[keys[2]].mean()), "se": jz["se"], "z": jz["z"],
                                 "losses": jz["losses"], **j7}
        w.to_csv(cpath(f"windows_{m}.csv"), index=False)
        if j7["pass"]:
            passed.append(m)
        print(f"  {LABELS[m]}: 列無し {w[keys[0]].mean():.4f} / 列有り {w[keys[1]].mean():.4f} / 対照 {w[keys[2]].mean():.4f}"
              f" / 列有り−列無し {j7['mean_ca']:+.4f}（SE {jz['se']:.4f}・z {jz['z']:+.2f}）/ 対照−列無し {j7['mean_pa']:+.4f}"
              f" / 上の窓 {j7['wins']}・下の窓 {jz['losses']}（{j7['n']}窓。過半は {j7['need']}）→ §7 "
              f"{'満たす' if j7['pass'] else '満たさない'}（正 {'○' if j7['positive'] else '×'}・対照を上回る "
              f"{'○' if j7['beats_placebo'] else '×'}・過半 {'○' if j7['majority'] else '×'}）")
    if complete:
        print(f"\n■ 判定（§133。回す前に決めた）: §7 を満たしたのは {len(passed)}本（{', '.join(passed) if passed else 'なし'}）"
              f"→ {decision(len(passed))}（決めるのは運用者）")
    summary["complete"] = bool(complete)
    summary["passed"] = passed
    summary["minutes"] = round(elapsed_min(), 1)
    with open(cpath("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    log("すべてそろった" if complete else f"時間切れで止めた（{elapsed_min():.0f}分）。同じ args でもう一度回すと続きから")
    return 0


if __name__ == "__main__":
    sys.exit(main())
