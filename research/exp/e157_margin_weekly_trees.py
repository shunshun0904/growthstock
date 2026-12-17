#!/usr/bin/env python3
"""
実験157: 週次の信用残の8列（実験156・research/margin_weekly.py）を +10% の xgb・cat でも確かめ、木3本（lgbm・xgb・cat）を §7 で
判定する（docs/MODEL_ADOPTION_RULES.md §132）。検証だけ。本番は変えない（build_dataset.MARGIN_WEEKLY の既定は偽のまま）。

経緯（2026-12-17）: 実験156（§131-1）で +10% の lgbm が先に決めた線で「上がる」（差 +0.0002・z +0.24）。運用者の依頼
「+10%のxgbとcatでもお願いします。」→ 選択（AskUserQuestion）: 実験157 の形「本番の形・12/19の後（推奨）」・判定「3本とも対照を
回す（推奨）」。

比べ方（表は実験156 と同じもの。Run Experiment の actions/cache の鍵は実験のファイル名なので、e156_margin_weekly.py --e157 から呼ぶ）
  lgbm  実験156 と同じ腕 C（2009年からの行で学習・木500本・実験152 の C の探索の結果）。列無し・列有りは実験156 の計算を読み直し、
        対照だけ足す
  xgb   本番の形: A の始まり（2018-04）からの行で学習・木200本・本番のパラメータ（research/multi_params.json）
  cat   同上
  本番のパラメータは 12/19 の週次で420列で探索し直したもの。本番の学習と同じ確かめ（train_multi.untuned。列の指紋・木の本数・
  ラベルの定義）を通らなければ止める（12/19 の週次の前の373列のパラメータでは回さない）
  対照 P: 足した8列を、同じ日付の行どうしで入れ替えた表（e44_shortsale.permuted・種 PERM_SEED）。列は列有りと同じ428列。
  行・ラベル・420列は列有りの表と同じで、8列は日ごとの値の組が同じ（並びだけ違う）でなければ止める
窓・種・物差しは実験156 と同じ（A の日付で本番と同じ作りの out-of-fold を 0/2/4か月ずらし、種 42・7・123 の平均。33窓。PR-AUC）。
探索はしない。

判定（§7。2026-09-26 改訂。回す前に決めた。結果を見てから変えない）: モデルごとに、窓ごとの差 D = 列有り − 列無し の平均が正、
対照の差 P − 列無し の平均を上回る、列有りが上の窓が過半（33窓なら17以上）の3つを満たすか（実験150 の judge7 と同じ）。
3本のうち2本以上が満たせば、本番に入れる案を出す（決めるのは運用者）。1本以下なら入れない（記録だけ）。SE・z は参考。

ログには件数・割合・日付・精度だけを出す（銘柄・値は出さない）。
"""
from __future__ import annotations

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
import e153_split_units as E153  # noqa: E402
import e156_margin_weekly as E156  # noqa: E402
import train_multi as TMU  # noqa: E402
import tuning_multi as TM  # noqa: E402
from e44_shortsale import permuted  # noqa: E402

TAG = "e157"
CACHE = os.path.join(E156.DATA_DIR, "oof", TAG)
NEW_COLS = E156.NEW_COLS
MODELS = ("lgbm", "xgb", "cat")
#: 腕（C = 2009年からの行で学習。A = A の始まりからの行で学習）
ARM = {"lgbm": "C", "xgb": "A", "cat": "A"}
VARIANTS = ("off", "on", "perm")
VARIANT_JA = {"off": "列無し（420列）", "on": "列有り（428列）", "perm": "対照 P（428列。8列を日付の中で入れ替え）"}
LABELS = {"lgbm": "lgbm 腕 C（2009年〜・木500本・実験152 の C の設定）",
          "xgb": "xgb 本番の形（2018-04〜・木200本・本番のパラメータ）",
          "cat": "cat 本番の形（2018-04〜・木200本・本番のパラメータ）"}
PERM_SEED = 20261217


def cpath(name: str) -> str:
    return os.path.join(CACHE, name)


def columns(var: str) -> list:
    return E156.columns("off" if var == "off" else "on")


def model_params(model: str, store: dict = None) -> dict:
    """lgbm は実験156 と同じ（実験152 の C）。xgb・cat は本番のパラメータで、420列で探索したものでなければ止める。"""
    if model == "lgbm":
        return E156.params("C")
    store = TM.load() if store is None else store
    why = TMU.untuned([model], store, columns("off"))
    if why:
        raise SystemExit(f"{model} の本番のパラメータが今の420列の学習に使えない（{why[model]}）。12/19 の週次で探索し直した後に回す")
    return dict(store[model]["params"])


def params_note(model: str, store: dict) -> str:
    """本番のパラメータの探索の記録（件数・日付・精度だけ）。"""
    cv = (store.get(model) or {}).get("_cv") or {}
    return (f"{model}: 列 {cv.get('n_features')}（指紋 {cv.get('features_sig')}）・木 {cv.get('n_estimators')}本・"
            f"試行 {cv.get('n_trials')}・探索の学習の最後の日 {cv.get('train_to')}・探索の CV PR-AUC {cv.get('mean_pr_auc')}")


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
        raise SystemExit(f"対照の表で、入れ替えない420列の値が変わった: {changed[:5]}")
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
    """1つの組（モデル・表・ずらし・種）の out-of-fold。lgbm の列無し・列有りは実験156 の計算（同じ置き場）を使う。"""
    if model == "lgbm" and var in ("off", "on"):
        return E156.oof_unit("C", var, frame_v, prm, shift, seed, p, a_start, compute=compute)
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
    E156.log(f"    {model} {VARIANT_JA[var]} ずらし{shift}か月 種{seed}: {o['fold'].nunique()}窓・{len(o):,}件 / "
             f"{time.time() - t0:.0f}秒")
    return o


def decision(n_pass: int) -> str:
    """§132 の先に決めた読み方（§7: 3本のうち2本以上）。"""
    if n_pass >= 2:
        return "「満たす」（3本のうち2本以上）: 8列を学習と毎日の予測に足す本番の案を出す"
    return "「満たさない」（3本のうち1本以下）: 入れない（記録だけ）"


def header(shifts, seeds, budget: float) -> None:
    print("=" * 78)
    print("実験157 週次の信用残の8列を +10% の木3本（lgbm・xgb・cat）で §7 の判定（列無し 420列・列有り 428列・対照 P）")
    for m in MODELS:
        print(f"  {LABELS[m]}")
    print(f"  窓のずらし {list(shifts)}か月 / 種 {list(seeds)} / 上限 {budget:g}分")
    print("=" * 78)


def run(frame: pd.DataFrame, stamp: dict, shifts, seeds, budget: float, elapsed) -> int:
    """e156_margin_weekly.py --e157 から、実験156 の表（frame・stamp）で呼ぶ。"""
    os.makedirs(CACHE, exist_ok=True)
    a_start = pd.Timestamp(stamp["a_start"])
    store = TM.load()
    prms = {m: model_params(m, store) for m in MODELS}
    print("  本番のパラメータ（420列で探索したもの。research/multi_params.json の探索の記録）:")
    for m in ("xgb", "cat"):
        print("    " + params_note(m, store))
    absent = [c for c in columns("on") if c not in frame.columns]
    if absent:
        raise SystemExit(f"実験156 の表に {len(absent)}列が無い: {absent[:5]}")
    pf = perm_frame(frame)
    chk = check_perm(frame, pf)
    E156.log(f"[data] 対照 P の表: {chk['rows']:,}行のうち8列のどれかが入れ替わった行 {chk['moved_rows']:,}"
             f"（行・ラベル・420列は列有りと同じ・8列は日ごとの値の組が同じ）")
    p = E153.plan(frame, a_start, shifts)
    used = p[p["use"]]
    E156.log(f"[data] 窓 {len(used)}（ずらし {list(shifts)}）/ 窓の学習の行（中央値）C {int(used['n_C'].median()):,}・"
             f"A {int(used['n_A'].median()):,} / テストの行（中央値）{int(used['n_test'].median()):,}")
    oofs = {}
    for m in MODELS:
        for var in VARIANTS:
            fv = pf if var == "perm" else frame
            for sh in shifts:
                for sd in seeds:
                    o = oof_unit(m, var, fv, prms[m], sh, sd, p, a_start, compute=elapsed() < budget)
                    if o is not None:
                        oofs.setdefault((f"{m}_{var}", sh), []).append(o)
    summary = {"stamp": {k: stamp.get(k) for k in ("built_utc", "rows", "a_start", "date_min", "date_max")},
               "windows_used": int(len(used)), "perm": chk, "results": {},
               "params_cv": {m: {k: (store[m].get("_cv") or {}).get(k) for k in
                                 ("features_sig", "n_features", "n_estimators", "n_trials", "train_to", "mean_pr_auc")}
                             for m in ("xgb", "cat")}}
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
        print(f"\n■ 判定（§132。回す前に決めた）: §7 を満たしたのは {len(passed)}本（{', '.join(passed) if passed else 'なし'}）"
              f"→ {decision(len(passed))}（決めるのは運用者）")
    summary["complete"] = bool(complete)
    summary["passed"] = passed
    summary["minutes"] = round(elapsed(), 1)
    os.makedirs(CACHE, exist_ok=True)
    with open(cpath("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    E156.log("すべてそろった" if complete else f"時間切れで止めた（{elapsed():.0f}分）。同じ args でもう一度回すと続きから")
    return 0
