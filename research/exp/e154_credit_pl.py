#!/usr/bin/env python3
"""
実験154: 信用評価損益率（credit_pl・credit_pl_mkt。research/margin_pl.py・build_dataset.MARGIN_PL）を足すと、+10% の lgbm が
良くなるか・悪くなるか（docs/MODEL_ADOPTION_RULES.md §129）。検証だけ。本番は変えない（MARGIN_PL の既定は空）。

経緯（2026-12-16）: 運用者の依頼「信用評価損益率の特徴量を作ってほしいです」。選択（AskUserQuestion）:
  作り方「推定で全期間に作る（推奨）」・列「銘柄ごと＋市場全体（推奨）」・確かめ方「+10% の lgbm だけで先に見る」
  推定の材料「両方作って本物に近い方（推奨）」（プレミアムで保管した売買内訳を使う）・9/25 以降「本物の金額に切り替える（推奨）」
  推定の作り「列ごとに使い分ける（推奨）」→ 極端な値の比べを見て「建て替えを数える作りにする（推奨）」（銘柄ごとも市場全体も
  turnover。margin_pl.CONFIGS["turnover"]）

比べ方: 同じデータ（保管の一括を data-raw の形に直して足したもの。実験152・153 と同じ変換。売買内訳は保管の tar から
research/breakdown_archive.py で年別にする）から、列無し（今の420列）と列有り（SWEEP_MARGIN_PL=turnover。422列）の2つの表を
作る。どちらも株式分割の単位の直し（SWEEP_SPLIT_UNITS=1。12/19 の週次から本番）を入れる。足すのは列だけで、行と420列は
同じでなければ止める。
  腕 A  2018-04-03 からの行で学習・実験152 の A の設定（木200本）
  腕 C  2009年からの行で学習・実験152 の C の設定（木500本）
窓は実験152・153 と同じ（A の日付で本番と同じ作りの out-of-fold を 0/2/4か月ずらし、種 42・7・123 の平均。33窓）。
探索はしない（実験152 の探索の結果をそのまま使う。列を足しても同じパラメータ）。

列の期間（C の腕の昔の行に効く）: 信用残は 2012-02 から、売買内訳は 2015-04 から（それより前の週は週の平均約定値で数える）。
信用残の始まりから26週は慣らしで欠測。2026-09-25 からは本物の金額。

判定（回す前に決めた。結果を見てから変えない）: 腕ごとに、窓ごとの PR-AUC の差（列有り − 列無し）の
  平均が正で、上の窓が過半（n//2 + 1 以上）なら「上がる」、平均が負で、下の窓が過半なら「下がる」、ほかは「変わらない」。
  A・C とも「上がる」なら、ほかのモデル（+10% の xgb・cat、+15% の木3本、ltr・ltr5）でも確かめる次の実験を提案する
  （§7 の決め方は木3本のうち2本以上なので、lgbm だけでは本番に入れる案は出さない）。どちらかが「下がる」なら入れない。
  ほかは入れる案を出さない（記録だけ）。決めるのは運用者。

表を作った直後の確かめ（集計だけ。銘柄ごとの値・値の分布は出さない）
  1. 行（銘柄・日・ラベル）が2つの表で同じ
  2. 420列が2つの表で1ビットも同じ（列を足す作りが、ほかの列を変えていない）。違えば止める
  3. 足した2列の値ありの割合（昔の期間・今の期間・2026-09-25 から）

回し方（docs/MODEL_ADOPTION_RULES.md §129）
  1回目: exp=e154_credit_pl.py archive=convert（スワップも付く）。表を2つ作って置き、時間の許す分だけ窓を計算する
  2回目以降: exp=e154_credit_pl.py（archive は no。置いた表と窓の続きから。そろえば判定を出す）
"""
from __future__ import annotations

import argparse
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
import breakdown_archive as BA  # noqa: E402
import e146_old_data as E146  # noqa: E402
import e151_lgbm_trees as E151  # noqa: E402
import e153_split_units as E153  # noqa: E402
import features as F  # noqa: E402
import lab  # noqa: E402
import margin_pl as MPL  # noqa: E402
import tuning  # noqa: E402

TAG = "e154"
DATA_DIR = lab.DATA_DIR
CACHE = os.path.join(DATA_DIR, "oof", TAG)
ARCHIVE = os.path.join(DATA_DIR, "jq_archive")
EXT_RAW = os.path.join(DATA_DIR, "e154_raw")
BASE_DATASET = os.path.join(DATA_DIR, "dataset.parquet")
BASE_PRESET = E153.BASE_PRESET
CONFIG = "turnover"
NEW_COLS = list(MPL.COLUMNS)
ARMS = ("A", "C")
VARIANTS = ("off", "on")
FROM_START = {"A": False, "C": True}
LABELS = {"A": "A 2018-04〜・木200本（実験152 の A の設定）", "C": "C 2009年〜・木500本（実験152 の C の設定）"}
VARIANT_JA = {"off": "列無し（420列）", "on": "列有り（422列。信用評価損益率）"}
PARAMS_E152 = E153.PARAMS_E152
SEEDS = (42, 7, 123)
SHIFTS = (0, 2, 4)
BUDGET_MIN = 270.0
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


def run_build(data_dir: str, out: str, on: bool) -> list:
    """build_dataset.py を別の場所のデータで回す（SWEEP_MARGIN_PL だけ変える。分割の直しは両方とも入れる）。"""
    env = dict(os.environ)
    env["SWEEP_SPLIT_UNITS"] = "1"
    env["SWEEP_MARGIN_PL"] = CONFIG if on else ""
    cmd = [sys.executable, os.path.join(RESEARCH, "build_dataset.py"), "--data-dir", data_dir, "--out", out]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    lines = (p.stdout + "\n" + p.stderr).strip().splitlines()
    keep = [x for x in lines if x.startswith(("[credit_pl]", "[split]"))]
    for ln in keep + lines[-12:]:
        print("    " + ln)
    if p.returncode != 0:
        raise SystemExit(f"学習データを作れなかった（{VARIANT_JA['on' if on else 'off']}・終了コード {p.returncode}）")
    log(f"学習データを作った: {os.path.basename(out)}（{(time.time() - t0) / 60:.1f}分）")
    return keep


def coverage(frame: pd.DataFrame, a_start: pd.Timestamp) -> dict:
    """足した列の値ありの割合（期間ごと）。値の分布は出さない。"""
    d = pd.to_datetime(frame["Date"])
    parts = {"昔（A の始まりより前）": d < a_start, "今（A の始まりから）": d >= a_start,
             "2026-09-25 から（本物の金額）": d >= MPL.TRUTH_FROM}
    out = {}
    for name, msk in parts.items():
        n = int(msk.sum())
        out[name] = {"rows": n, **{c: (float(frame.loc[msk, c].notna().mean() * 100) if n else None) for c in NEW_COLS}}
    print("  足した列の値ありの割合: " + " / ".join(
        f"{k} {v['rows']:,}行: " + "・".join(f"{c} {v[c]:.1f}%" for c in NEW_COLS if v[c] is not None)
        for k, v in out.items()))
    yr = d.dt.year
    by = frame.assign(_y=yr).groupby("_y")[NEW_COLS].apply(lambda g: g.notna().mean() * 100)
    print("  年ごとの値あり（%）: " + " ".join(f"{int(y)}:{r[NEW_COLS[0]]:.0f}/{r[NEW_COLS[1]]:.0f}" for y, r in by.iterrows()))
    return out


def prepare(rebuild: bool = False) -> tuple:
    """1回目に2つの表を作って確かめ、列有りの表（422列）だけを置く（列無しは同じ表の420列）。以降の回はそれを使う。"""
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
    if not BA.JC.tar_paths(ARCHIVE, BA.SLUG):
        raise SystemExit(f"売買内訳の tar（{BA.SLUG}__*.tar）が {ARCHIVE} に無い")
    if not os.path.exists(BASE_DATASET):
        raise SystemExit(f"足す前の学習データが無い: {BASE_DATASET}（Run Experiment の Build dataset の後で回す）")
    base = E146.load_dataset(BASE_DATASET)
    a_start = pd.Timestamp(base["Date"].min())
    if abs((a_start - E146.A_START_EXPECTED).days) > 7:
        raise SystemExit(f"足す前の学習データの最初の日 {a_start.date()} が本番の trainFrom と大きく違う")
    del base
    log("1. 保管の一括を data-raw の形に直して足す（research/jq_archive_convert.py。実験152・153 と同じ）")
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
    log("2. 売買内訳を年別にする（research/breakdown_archive.py。信用新規買い・信用返済売りの約定代金と株数だけ）")
    cal = pd.read_parquet(os.path.join(EXT_RAW, "calendar.parquet"))
    bd, bst = BA.read(ARCHIVE, cal)
    years = BA.write_years(bd, EXT_RAW)
    print(f"  売買内訳 {bst['first']}〜{bst['last']} / {bst['days']:,}日 / {bst['codes']:,}銘柄 / {bst['rows']:,}行 / "
          f"重なり {bst['duplicates']:,} / 営業日以外 {bst.get('non_trading_rows', 0):,} / 暦の範囲の外 "
          f"{bst.get('outside_calendar_rows', 0):,} / 年 {min(years)}〜{max(years)}")
    del bd
    out = build_tables(EXT_RAW, a_start, bst)
    shutil.rmtree(EXT_RAW, ignore_errors=True)
    return out


def build_tables(data_dir: str, a_start: pd.Timestamp, bst: dict) -> tuple:
    """
    data_dir から列無し・列有りの2つの表を作って確かめ、列有りの表と stamp を CACHE に置く（prepare の 3・4）。
    手元の小さな置き場でも同じ確かめを通せるように分けてある（2026-12-17。2回目は表の段で止まり、その先を一度も
    通していなかったため）。
    """
    os.makedirs(CACHE, exist_ok=True)
    pf, ps = cpath("frame_on.parquet"), cpath("stamp.json")
    base_cols = columns("off")
    ds, notes = {}, {}
    for v in VARIANTS:
        log(f"3. 学習データを作る: {VARIANT_JA[v]}（build_dataset.py --data-dir。SWEEP_MARGIN_PL={CONFIG if v == 'on' else '空'}・"
            "SWEEP_SPLIT_UNITS=1）")
        out = cpath(f"dataset_{v}.parquet")
        notes[v] = run_build(data_dir, out, on=(v == "on"))
        ds[v] = E146.load_dataset(out)
        E146.check_label(ds[v], VARIANT_JA[v])
        absent = [c for c in columns(v) if c not in ds[v].columns]
        if absent:
            raise SystemExit(f"{VARIANT_JA[v]}に {len(absent)}列が無い: {absent[:5]}")
    if any(c in ds["off"].columns for c in NEW_COLS):
        raise SystemExit("列無しの表に信用評価損益率の列がある（SWEEP_MARGIN_PL が効いていない）")
    log("4. 2つの表の確かめ")
    key = ["Code", "Date", "label"]
    if not ds["off"][key].reset_index(drop=True).equals(ds["on"][key].reset_index(drop=True)):
        raise SystemExit("2つの表の行（銘柄・日・ラベル）が違う（列を足す作りは行を変えないはず）")
    print(f"  行は同じ: {len(ds['off']):,}行（A の始まりより前 {int((ds['off']['Date'] < a_start).sum()):,}行）")
    changed = [c for c in base_cols if not E153.same_values(ds["off"][c], ds["on"][c]).all()]
    if changed:
        raise SystemExit(f"420列のうち値が変わった列がある（列を足す作りがほかの列を変えた）: {changed[:10]}")
    print(f"  420列は2つの表で1ビットも同じ（{len(base_cols)}列）")
    cov = coverage(ds["on"], a_start)
    frame = ds["on"][list(dict.fromkeys(key + columns("on")))].copy()
    frame.to_parquet(pf, index=False)
    for v in VARIANTS:
        os.remove(cpath(f"dataset_{v}.parquet"))
    stamp = {"built_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "rows": int(len(frame)),
             "rows_before_a": int((frame["Date"] < a_start).sum()), "a_start": str(a_start.date()),
             "date_min": str(frame["Date"].min().date()), "date_max": str(frame["Date"].max().date()),
             "features_sig_off": F.signature(columns("off")), "features_sig_on": F.signature(columns("on")),
             "coverage": cov, "breakdown": {k: v for k, v in bst.items()}, "build_notes": notes, "config": CONFIG}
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験154: 信用評価損益率の2列で +10% の lgbm が変わるか")
    ap.add_argument("--shifts", default=",".join(map(str, SHIFTS)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budget", type=float, default=BUDGET_MIN, help="新しい計算を始めてよい時間（分）")
    ap.add_argument("--rebuild", action="store_true", help="表を作り直す（以前の結果は使えなくなる）")
    args = ap.parse_args(argv)
    shifts = [int(x) for x in args.shifts.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    print("=" * 78)
    print(f"実験154 信用評価損益率（{', '.join(NEW_COLS)}・作り {CONFIG}）で +10% の lgbm が変わるか（420列 → 422列・"
          "実験152 の設定のまま）")
    for arm in ARMS:
        print(f"  {LABELS[arm]}: {E151.short(params(arm))}")
    print(f"  窓のずらし {shifts}か月 / 種 {seeds} / 上限 {args.budget:g}分")
    print("=" * 78)
    frame, stamp = prepare(args.rebuild)
    a_start = pd.Timestamp(stamp["a_start"])
    p = E153.plan(frame, a_start, shifts)
    used = p[p["use"]]
    log(f"[data] 窓 {len(used)}（ずらし {shifts}）/ 窓の学習の行（中央値）A {int(used['n_A'].median()):,} / "
        f"C {int(used['n_C'].median()):,} / テストの行（中央値）{int(used['n_test'].median()):,}")
    oofs = {}
    for arm in ARMS:                 # A（短い）を先に、C（長い）を後に。時間切れなら次の回で続きから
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
            print(f"  {LABELS[arm]}: 途中")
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
        v = {arm: summary["results"][arm]["verdict"] for arm in ARMS}
        if all(x == "上がる" for x in v.values()):
            msg = "A・C とも「上がる」: ほかのモデル（+10% の xgb・cat、+15% の木3本、ltr・ltr5）でも確かめる次の実験を提案する"
        elif any(x == "下がる" for x in v.values()):
            msg = "「下がる」腕がある（" + "・".join(a for a in ARMS if v[a] == "下がる") + "）: 入れない"
        else:
            msg = "「上がる」がそろわない: 本番に入れる案は出さない（記録だけ）"
        print(f"\n■ 判定（§129。回す前に決めた）: {msg}（決めるのは運用者）")
    summary["complete"] = bool(complete)
    summary["minutes"] = round(elapsed_min(), 1)
    with open(cpath("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    log("すべてそろった" if complete else f"時間切れで止めた（{elapsed_min():.0f}分）。同じ args でもう一度回すと続きから")
    return 0


if __name__ == "__main__":
    sys.exit(main())
