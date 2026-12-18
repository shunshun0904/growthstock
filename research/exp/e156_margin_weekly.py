#!/usr/bin/env python3
"""
実験156: 週次の信用残から作る8列（research/margin_weekly.py・build_dataset.MARGIN_WEEKLY）を足すと、+10% の lgbm が良くなるか・
悪くなるか（docs/MODEL_ADOPTION_RULES.md §131）。検証だけ。本番は変えない（MARGIN_WEEKLY の既定は偽）。

経緯（2026-12-17）: 実験155（§130）の15項目のうち、週次の信用残で過去の分も作れて、今の420列に無い8項目について、運用者の依頼
「週次の8項目を足すA/B実験を設計してください」。選択（AskUserQuestion）: 腕「C でお願いします。」（2009年〜だけ。A は回さない）・
モデル「+10% の lgbm だけ（推奨）」・木の形「実験152 のまま（推奨）」

比べ方: 同じデータ（保管の一括を data-raw の形に直して足したもの。実験152〜154 と同じ変換）から、列無し（今の420列）と列有り
（SWEEP_MARGIN_WEEKLY=1。428列）の2つの表を作る。どちらも株式分割の単位の直し（SWEEP_SPLIT_UNITS=1。12/19 の週次から本番）を入れ、
信用評価損益率（SWEEP_MARGIN_PL）は入れない。足すのは列だけで、行と420列は同じでなければ止める。
  腕 C  2009年からの行で学習・実験152 の C の設定（木500本）
窓は実験152〜154 と同じ（A の日付で本番と同じ作りの out-of-fold を 0/2/4か月ずらし、種 42・7・123 の平均。33窓）。
探索はしない（実験152 の探索の結果をそのまま使う。列を足しても同じパラメータ）。

列の期間（C の腕の昔の行に効く）: 週次の信用残は保管の一括で 2012-02 から（それより前の行は欠測）。4週の増減は始まりから4週は欠測。

判定（回す前に決めた。結果を見てから変えない）: 窓ごとの PR-AUC の差（列有り − 列無し）の平均が正で、上の窓が過半
（n//2 + 1 以上）なら「上がる」、平均が負で、下の窓が過半なら「下がる」、ほかは「変わらない」。「上がる」なら、ほかのモデル
（+10% の xgb・cat、+15% の木3本、ltr・ltr5）でも確かめる次の実験を提案する（§7 は木3本のうち2本以上なので、lgbm だけでは本番に
入れる案は出さない）。「下がる」なら入れない。「変わらない」は記録だけ。決めるのは運用者。

表を作った直後の確かめ（集計だけ。銘柄ごとの値・値の分布は出さない）
  1. 行（銘柄・日・ラベル）が2つの表で同じ
  2. 420列が2つの表で1ビットも同じ（列を足す作りが、ほかの列を変えていない）。違えば止める
  3. 足した8列の値ありの割合（週次の信用残の始まりより前・昔の期間・今の期間・年ごと）
  4. 足した8列に無限大が無い・株数の比（日数・時価総額との比）が負でない・増減率が −100% を下回らない。外れたら止める（件数だけ）

回し方（docs/MODEL_ADOPTION_RULES.md §131）
  1回目: exp=e156_margin_weekly.py archive=convert（スワップも付く）。表を2つ作って置き、時間の許す分だけ窓を計算する
  2回目以降: exp=e156_margin_weekly.py（archive は no。置いた表と窓の続きから。そろえば判定を出す）
  実験157（§132。+10% の xgb・cat と木3本の対照）: exp=e156_margin_weekly.py args="--e157"（この実験の表と lgbm の計算を使う。
  research/exp/e157_margin_weekly_trees.py）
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
import e151_lgbm_trees as E151  # noqa: E402
import e153_split_units as E153  # noqa: E402
import features as F  # noqa: E402
import lab  # noqa: E402
import margin_weekly as MW  # noqa: E402
import tuning  # noqa: E402

TAG = "e156"
DATA_DIR = lab.DATA_DIR
CACHE = os.path.join(DATA_DIR, "oof", TAG)
ARCHIVE = os.path.join(DATA_DIR, "jq_archive")
EXT_RAW = os.path.join(DATA_DIR, "e156_raw")
BASE_DATASET = os.path.join(DATA_DIR, "dataset.parquet")
NEW_COLS = list(MW.COLUMNS)
ARMS = ("C",)
VARIANTS = ("off", "on")
FROM_START = {"C": True}
LABELS = {"C": "C 2009年〜・木500本（実験152 の C の設定）"}
VARIANT_JA = {"off": "列無し（420列）", "on": "列有り（428列。週次の信用残の8列）"}
PARAMS_E152 = E153.PARAMS_E152
SEEDS = (42, 7, 123)
SHIFTS = (0, 2, 4)
BUDGET_MIN = 270.0
#: 保管の一括の週次の信用残の始まり（§131。それより前の行は8列とも欠測になる）
MARGIN_FROM = pd.Timestamp("2012-02-01")
#: 株数の比（負は作りの誤り）
NONNEG_COLS = ("mrgw_long_days", "mrgw_short_days", "mrgw_long_mcap")
#: 増減率（−100% より下は作りの誤り。比の対数 mrgw_ratio_chg_1w は入れない）
CHANGE_COLS = ("mrgw_long_chg_1w", "mrgw_long_chg_4w", "mrgw_short_chg_1w", "mrgw_short_chg_4w")
SHORT = {"mrgw_long_days": "買日数", "mrgw_short_days": "売日数", "mrgw_long_mcap": "買/時価", "mrgw_long_chg_1w": "買1週",
         "mrgw_long_chg_4w": "買4週", "mrgw_short_chg_1w": "売1週", "mrgw_short_chg_4w": "売4週", "mrgw_ratio_chg_1w": "倍率1週"}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cpath(name: str) -> str:
    return os.path.join(CACHE, name)


def elapsed_min() -> float:
    return (time.time() - T0) / 60.0


def columns(var: str) -> list:
    base = E153.columns()
    return base + NEW_COLS if var == "on" else base


def params(arm: str) -> dict:
    return tuning.params_for("x", store={"x": dict(PARAMS_E152[arm])})


def build_env(on: bool, base: dict = None) -> dict:
    """
    表を作る build_dataset.py の環境変数。分割の単位の直しは両方とも入れ、信用評価損益率は両方とも入れない。
    2026-12-19 の週次から本番の既定は第2版の8列（build_dataset.MARGIN_WEEKLY = 2）なので、列無しは 0 を明示する（空だと既定の 2）。
    """
    env = dict(os.environ if base is None else base)
    env["SWEEP_SPLIT_UNITS"] = "1"
    env["SWEEP_MARGIN_PL"] = ""
    env["SWEEP_MARGIN_WEEKLY"] = "1" if on else "0"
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
    足した8列の作りの誤りの印を数える（件数だけ）。無限大・株数の比の負・−100% を下回る増減率が1行でもあれば止める。
    時価総額との比が 1（買い残が時価総額を超える）を超える行は、止めずに数だけ出す（分母の時価総額の側の欠けでも起きる）。
    """
    out, bad = {}, []
    for c in NEW_COLS:
        x = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)
        r = {"present": int(np.isfinite(x).sum()), "inf": int(np.isinf(x).sum())}
        if c in NONNEG_COLS:
            r["negative"] = int((x < 0).sum())
        if c in CHANGE_COLS:
            r["below_minus_1"] = int((x < -1.0).sum())
        if c == "mrgw_long_mcap":
            r["above_1"] = int((x > 1.0).sum())
            r["above_1_codes"] = int(frame.loc[x > 1.0, "Code"].nunique()) if r["above_1"] else 0
        out[c] = r
        if r["inf"] or r.get("negative", 0) or r.get("below_minus_1", 0):
            bad.append(c)
    print("  足した列の確かめ（件数）: " + " / ".join(
        f"{SHORT[c]} 無限大 {r['inf']}" + (f"・負 {r['negative']}" if "negative" in r else "")
        + (f"・−100%未満 {r['below_minus_1']}" if "below_minus_1" in r else "")
        + (f"・1 を超える {r['above_1']:,}行（{r['above_1_codes']:,}銘柄）" if "above_1" in r else "")
        for c, r in out.items()))
    if bad:
        raise SystemExit(f"足した列に作りの誤りの印がある（無限大・負・−100%未満）: {bad}")
    return out


def prepare(rebuild: bool = False) -> tuple:
    """1回目に2つの表を作って確かめ、列有りの表（428列）だけを置く（列無しは同じ表の420列）。以降の回はそれを使う。"""
    os.makedirs(CACHE, exist_ok=True)
    pf, ps = cpath("frame_on.parquet"), cpath("stamp.json")
    if not rebuild and os.path.exists(pf) and os.path.exists(ps):
        with open(ps, encoding="utf-8") as fh:
            stamp = json.load(fh)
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
    log("1. 保管の一括を data-raw の形に直して足す（research/jq_archive_convert.py。実験152〜154 と同じ）")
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


def build_tables(data_dir: str, a_start: pd.Timestamp) -> tuple:
    """
    data_dir から列無し・列有りの2つの表を作って確かめ、列有りの表と stamp を CACHE に置く（prepare の 2・3）。
    手元の小さな置き場でも同じ確かめを通せるように分けてある（実験154 と同じ）。
    """
    os.makedirs(CACHE, exist_ok=True)
    pf, ps = cpath("frame_on.parquet"), cpath("stamp.json")
    base_cols = columns("off")
    ds, notes = {}, {}
    for v in VARIANTS:
        log(f"2. 学習データを作る: {VARIANT_JA[v]}（build_dataset.py --data-dir。SWEEP_MARGIN_WEEKLY={'1' if v == 'on' else '空'}・"
            "SWEEP_SPLIT_UNITS=1・SWEEP_MARGIN_PL=空）")
        out = cpath(f"dataset_{v}.parquet")
        notes[v] = run_build(data_dir, out, on=(v == "on"))
        ds[v] = E146.load_dataset(out)
        E146.check_label(ds[v], VARIANT_JA[v])
        absent = [c for c in columns(v) if c not in ds[v].columns]
        if absent:
            raise SystemExit(f"{VARIANT_JA[v]}に {len(absent)}列が無い: {absent[:5]}")
    if any(c in ds["off"].columns for c in NEW_COLS):
        raise SystemExit("列無しの表に週次の信用残の列がある（SWEEP_MARGIN_WEEKLY が効いていない）")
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
    for v in VARIANTS:
        os.remove(cpath(f"dataset_{v}.parquet"))
    stamp = {"built_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "rows": int(len(frame)),
             "rows_before_a": int((frame["Date"] < a_start).sum()), "a_start": str(a_start.date()),
             "date_min": str(frame["Date"].min().date()), "date_max": str(frame["Date"].max().date()),
             "features_sig_off": F.signature(columns("off")), "features_sig_on": F.signature(columns("on")),
             "coverage": cov, "validity": val, "build_notes": notes}
    with open(ps, "w", encoding="utf-8") as fh:
        json.dump(stamp, fh, ensure_ascii=False, indent=1, default=str)
    log(f"[data] 表を作った: {stamp['rows']:,}行・{len(columns('on'))}列（列無しは同じ表の {len(columns('off'))}列）")
    return frame, stamp


def oof_unit(arm: str, var: str, frame: pd.DataFrame, prm: dict, shift: int, seed: int, p: pd.DataFrame,
             a_start, compute: bool = True):
    f = cpath(f"oof_{arm}_{var}_{E146.sha(prm)}_sh{shift}_s{seed}.parquet")
    if os.path.exists(f):
        return pd.read_parquet(f)
    if not compute:
        return None
    t0 = time.time()
    cols = columns(var)
    use = set(p.loc[(p["shift"] == shift) & p["use"], "fold"].astype(int))
    parts = []
    for fo in E146.folds_for(frame["Date"], pd.Timestamp(a_start), shift):
        if int(fo.index) not in use:
            continue
        te = E146.test_rows(frame["Date"], fo)
        tr = E146.train_rows(frame["Date"], fo.train_end, "B" if FROM_START[arm] else "A", pd.Timestamp(a_start))
        part = frame.loc[te, ["Code", "Date", "label"]].copy()
        part["score"] = E146.fit_score("lgbm", frame, cols, prm, seed, tr, te)
        part["fold"] = int(fo.index)
        parts.append(part)
    o = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["Code", "Date", "label", "score", "fold"])
    o.to_parquet(f, index=False)
    log(f"    {arm} {VARIANT_JA[var]} ずらし{shift}か月 種{seed}: {o['fold'].nunique()}窓・{len(o):,}件 / "
        f"{time.time() - t0:.0f}秒")
    return o


def decision(verdict: str) -> str:
    """§131 の先に決めた読み方（腕 C だけ）。"""
    if verdict == "上がる":
        return ("「上がる」: ほかのモデル（+10% の xgb・cat、+15% の木3本、ltr・ltr5）でも確かめる次の実験を提案する"
                "（lgbm だけでは本番に入れる案は出さない）")
    if verdict == "下がる":
        return "「下がる」: 入れない"
    return "「変わらない」: 本番に入れる案は出さない（記録だけ）"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験156: 週次の信用残の8列で +10% の lgbm が変わるか（腕 C）")
    ap.add_argument("--shifts", default=",".join(map(str, SHIFTS)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budget", type=float, default=BUDGET_MIN, help="新しい計算を始めてよい時間（分）")
    ap.add_argument("--rebuild", action="store_true", help="表を作り直す（以前の結果は使えなくなる）")
    ap.add_argument("--e157", action="store_true",
                    help="実験157（§132）: この表で +10% の xgb・cat と木3本の対照を回し、§7 で判定する")
    args = ap.parse_args(argv)
    shifts = [int(x) for x in args.shifts.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.e157:
        # actions/cache の鍵は実験のファイル名なので、実験157 はこの実験から呼んで同じ表と lgbm の計算を引き継ぐ
        import e157_margin_weekly_trees as E157

        E157.header(shifts, seeds, args.budget)
        frame, stamp = prepare(args.rebuild)
        return E157.run(frame, stamp, shifts, seeds, args.budget, elapsed_min)
    print("=" * 78)
    print(f"実験156 週次の信用残の8列（{', '.join(NEW_COLS)}）で +10% の lgbm が変わるか（420列 → 428列・実験152 の設定のまま）")
    for arm in ARMS:
        print(f"  {LABELS[arm]}: {E151.short(params(arm))}")
    print(f"  窓のずらし {shifts}か月 / 種 {seeds} / 上限 {args.budget:g}分")
    print("=" * 78)
    frame, stamp = prepare(args.rebuild)
    a_start = pd.Timestamp(stamp["a_start"])
    p = E153.plan(frame, a_start, shifts)
    used = p[p["use"]]
    log(f"[data] 窓 {len(used)}（ずらし {shifts}）/ 窓の学習の行（中央値）C {int(used['n_C'].median()):,} / "
        f"テストの行（中央値）{int(used['n_test'].median()):,}")
    oofs = {}
    for arm in ARMS:
        for var in VARIANTS:
            for sh in shifts:
                for sd in seeds:
                    o = oof_unit(arm, var, frame, params(arm), sh, sd, p, a_start, compute=elapsed_min() < args.budget)
                    if o is not None:
                        oofs.setdefault((f"{arm}_{var}", sh), []).append(o)
    have = {k: all(len(oofs.get((k, sh), [])) == len(seeds) for sh in shifts)
            for k in (f"{a}_{v}" for a in ARMS for v in VARIANTS)}
    summary = {"stamp": stamp, "windows_used": int(len(used)), "params": {arm: params(arm) for arm in ARMS},
               "results": {}}
    print(f"\n■ 窓ごと（境界を {'/'.join(map(str, shifts))}か月ずらし、種 {len(seeds)}つの平均。PR-AUC。列有り − 列無し）")
    for arm in ARMS:
        k_off, k_on = f"{arm}_off", f"{arm}_on"
        if not (have[k_off] and have[k_on]):
            done = sum(len(v) for k, v in oofs.items() if k[0] in (k_off, k_on))
            print(f"  {LABELS[arm]}: 途中（{done} / {2 * len(shifts) * len(seeds)} の組）")
            continue
        w = E153.window_table(oofs, shifts, (k_off, k_on)).dropna(subset=[k_off, k_on])
        j = E153.verdict((w[k_on] - w[k_off]).to_numpy())
        summary["results"][arm] = {"mean_off": float(w[k_off].mean()), "mean_on": float(w[k_on].mean()), **j}
        w.to_csv(cpath(f"windows_{arm}.csv"), index=False)
        print(f"  {LABELS[arm]}: 列無し {w[k_off].mean():.4f} / 列有り {w[k_on].mean():.4f} / 差 {j['mean']:+.4f}"
              f"（SE {j['se']:.4f}・z {j['z']:+.2f}）/ 上の窓 {j['wins']}・下の窓 {j['losses']}・同じ {j['ties']}"
              f"（{j['n']}窓。過半は {j['need']}）→ 「{j['verdict']}」")
    complete = all(have.values())
    if complete:
        print(f"\n■ 判定（§131。回す前に決めた）: {decision(summary['results']['C']['verdict'])}（決めるのは運用者）")
    summary["complete"] = bool(complete)
    summary["minutes"] = round(elapsed_min(), 1)
    with open(cpath("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    log("すべてそろった" if complete else f"時間切れで止めた（{elapsed_min():.0f}分）。同じ args でもう一度回すと続きから")
    return 0


if __name__ == "__main__":
    sys.exit(main())
