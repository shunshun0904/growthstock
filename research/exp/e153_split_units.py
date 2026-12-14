#!/usr/bin/env python3
"""
実験153: 株式分割の前後で、決算の株数と1株あたりの値を株価と同じ単位にそろえる直し（build_dataset.SPLIT_UNITS・
research/split_units.py）を入れると、+10% の lgbm が良くなるか・悪くなるか（docs/MODEL_ADOPTION_RULES.md §127）。
検証だけ。本番は変えない（SPLIT_UNITS の既定は今の作りのまま）。

経緯（2026-12-14）: 昔の学習期間の検証（運用者の依頼「新たに追加された学習期間（昔）のデータのEDAとバリデーション
チェックをしてアーティファクトで見してほしい」）で、分割の比（2・3・5・10・100・200倍）だけずれた値を見つけた。未調整の
終値は分割の権利落ち日から分割後の単位になるが、決算の株数・1株利益・1株純資産・1株配当は次の決算までその決算の単位の
まま使われていた。J-Quants の日々の時価総額と比べて、行の約1%（昔の期間も今の期間も）が分割の比だけ食い違う。
運用者の選択（AskUserQuestion）: 「直し方を作って実験で確かめる（推奨）」→ 直し方「単位だけそろえる（推奨）」・実験
「実験152 の探索を使い回す（推奨）」・前年比の列「含める（推奨）」。

比べ方: 同じデータ（保管の一括を data-raw の形に直して足したもの。実験152 と同じ変換）から、直し無し（今の作り）と
直し有り（SWEEP_SPLIT_UNITS=1）の2つの表を作る（420列）。行は同じ（直しは行の選び方を変えない。確かめる）。
  腕 A  2018-04-03 からの行で学習・実験152 の A の設定（木200本）
  腕 C  2009年からの行で学習・実験152 の C の設定（木500本）
窓は実験152 と同じ（A の日付で本番と同じ作りの out-of-fold を 0/2/4か月ずらし、種 42・7・123 の平均。33窓）。
探索はしない（実験152 の探索の結果をそのまま使う。PARAMS_E152）。

判定（回す前に決めた。結果を見てから変えない）: 腕ごとに、窓ごとの PR-AUC の差（直し有り − 直し無し）の
  平均が正で、上の窓が過半（n//2 + 1 以上）なら「上がる」、平均が負で、下の窓が過半なら「下がる」、ほかは「変わらない」。
直しは誤りを正すものなので、A・C のどちらも「下がる」でなければ、本番に入れる案を出す（決めるのは運用者）。

表を作った直後の確かめ（集計だけ。銘柄ごとの値は出さない）
  1. 行（銘柄・日・ラベル）が2つの表で同じ
  2. 値が変わった列とその行数（昔の期間・今の期間）。変わってよい列（株数・1株の値から作る列と、その順位の列）の外が
     変わったら止める
  3. J-Quants の日々の時価総額・PBR との突き合わせ（昔の期間・今の期間）: 2%以内で合う行の割合と、分割の比だけずれた行の数

回し方（docs/MODEL_ADOPTION_RULES.md §127）
  1回目: exp=e153_split_units.py archive=convert（スワップも付く）。表を2つ作って置き、時間の許す分だけ窓を計算する
  2回目以降: exp=e153_split_units.py（archive は no。置いた表と窓の続きから。そろえば判定を出す）
"""
from __future__ import annotations

import argparse
import glob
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
import features as F  # noqa: E402
import lab  # noqa: E402
import tuning  # noqa: E402
from e25_auc_noise import average  # noqa: E402

TAG = "e153"
DATA_DIR = lab.DATA_DIR
CACHE = os.path.join(DATA_DIR, "oof", TAG)
ARCHIVE = os.path.join(DATA_DIR, "jq_archive")
EXT_RAW = os.path.join(DATA_DIR, "e153_raw")
BASE_DATASET = os.path.join(DATA_DIR, "dataset.parquet")
#: 12/19 の週次から8本とも使う420列（実験152 と同じ）
BASE_PRESET = "all_plus_prog_listing_vol_book_shape_dd_recent_tx_financial_edinet"
ARMS = ("A", "C")
VARIANTS = ("off", "on")
FROM_START = {"A": False, "C": True}
LABELS = {"A": "A 2018-04〜・木200本（実験152 の A の設定）", "C": "C 2009年〜・木500本（実験152 の C の設定）"}
VARIANT_JA = {"off": "直し無し（今の作り）", "on": "直し有り（SPLIT_UNITS）"}
#: 実験152 の探索の結果（run 49177132463 のログに出した値。有効数字4桁）。この実験では探索し直さない（運用者の選択）
PARAMS_E152 = {
    "A": {"colsample_bytree": 0.4012, "learning_rate": 0.02093, "min_child_samples": 210, "n_estimators": 200,
          "num_leaves": 67, "reg_alpha": 1.409e-06, "reg_lambda": 4.368e-08, "subsample": 0.8387},
    "C": {"colsample_bytree": 0.5086, "learning_rate": 0.01377, "min_child_samples": 169, "n_estimators": 500,
          "num_leaves": 117, "reg_alpha": 1.16, "reg_lambda": 9.086, "subsample": 0.9651},
}
SEEDS = (42, 7, 123)
SHIFTS = (0, 2, 4)
BUDGET_MIN = 270.0
T0 = time.time()

#: 直しで値が変わってよい列（株数・1株の値から作る列）。順位の列（_r）も含める。ほかの列が変わったら止める
EXPECTED_CHANGE = {
    "log_market_cap", "cap_band", "per", "pbr", "peg", "earnings_yield", "book_yield", "psr", "sales_yield",
    "div_yield", "cfo_yield", "fcf_yield", "cash_mcap", "cfi_mcap", "cff_mcap", "payout_ratio",
    "sustainable_growth", "sustainable_growth_chg1", "sustainable_growth_chg2", "div_growth_sym",
    "div_growth_sym_p1", "div_up", "bps_yoy", "bps_yoy_p1", "shares_yoy", "shares_yoy_p1", "jq_per_gap",
    "xh_bookval_mc", "xh_net_mc", "fund_complete",
    "ed_fcf_yield", "ed_netcash_mcap", "ed_ev_ebitda", "ed_xhold_mcap", "ed_div_yield", "ed_buyback_yield", "ed_re_mcap",
}
EXPECTED_PREFIX = ("eps_growth", "tv_", "missing_tv_")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cpath(name: str) -> str:
    return os.path.join(CACHE, name)


def elapsed_min() -> float:
    return (time.time() - T0) / 60.0


def columns() -> list:
    cols = list(F.columns(BASE_PRESET))
    if len(cols) != 420:
        raise SystemExit(f"{BASE_PRESET} が420列でない（{len(cols)}列）")
    return cols


def params(arm: str) -> dict:
    return tuning.params_for("x", store={"x": dict(PARAMS_E152[arm])})


def expected_change(col: str) -> bool:
    base = col[:-2] if col.endswith("_r") else col
    return base in EXPECTED_CHANGE or base.startswith(EXPECTED_PREFIX)


def run_build(data_dir: str, out: str, split_units: bool) -> list:
    """build_dataset.py を別の場所のデータで回す（SWEEP_SPLIT_UNITS だけ変える）。末尾の行と [split] の行を出す。"""
    env = dict(os.environ)
    env["SWEEP_SPLIT_UNITS"] = "1" if split_units else "0"
    cmd = [sys.executable, os.path.join(RESEARCH, "build_dataset.py"), "--data-dir", data_dir, "--out", out]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    lines = (p.stdout + "\n" + p.stderr).strip().splitlines()
    for ln in [x for x in lines if x.startswith("[split]")] + lines[-12:]:
        print("    " + ln)
    if p.returncode != 0:
        raise SystemExit(f"学習データを作れなかった（{VARIANT_JA['on' if split_units else 'off']}・終了コード {p.returncode}）")
    log(f"学習データを作った: {os.path.basename(out)}（{(time.time() - t0) / 60:.1f}分）")
    return [x for x in lines if x.startswith("[split]")]


def same_values(a: pd.Series, b: pd.Series) -> np.ndarray:
    """値が同じ（欠測どうしも同じ）。数値は1ビットまで同じかで見る。"""
    x = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)
    return (np.isnan(x) & np.isnan(y)) | (x == y)


def split_ratio_off(r: np.ndarray) -> np.ndarray:
    """比が分割の比（2 以上の整数倍・整数分の1。2%以内）になっている行。"""
    k = np.where(r >= 1, r, 1 / r)
    return np.isfinite(k) & (k >= 1.9) & (np.abs(k - np.round(k)) <= 0.02 * np.round(k))


def reference_checks(ds: dict, raw_dir: str, a_start: pd.Timestamp) -> dict:
    """J-Quants の日々の時価総額（百万円）・PBR との突き合わせ。集計だけ返す。"""
    paths = sorted(glob.glob(os.path.join(raw_dir, "valuation_*.parquet")))
    if not paths:
        print("  （J-Quants の日々の評価の表が無いので突き合わせは省く）")
        return {}
    v = pd.concat([pd.read_parquet(p, columns=["Date", "Code", "MktCap", "PBR"]) for p in paths], ignore_index=True)
    v["Date"] = pd.to_datetime(v["Date"]).astype("datetime64[ns]")
    v["Code"] = v["Code"].astype(str)
    out = {}
    for var, d in ds.items():
        m = d[["Code", "Date", "market_cap", "book_yield"]].merge(v, on=["Code", "Date"], how="left")
        old = (m["Date"] < a_start).to_numpy()
        for name, a, b in (("時価総額", pd.to_numeric(m["market_cap"], errors="coerce"),
                            pd.to_numeric(m["MktCap"], errors="coerce") / 100.0),
                           ("純資産の利回り×PBR", pd.to_numeric(m["book_yield"], errors="coerce"),
                            1.0 / pd.to_numeric(m["PBR"], errors="coerce"))):
            r = (a / b).to_numpy(dtype=float)
            ok = np.isfinite(r) & (r > 0)
            for per, msk in (("昔", old), ("今", ~old)):
                n = int((ok & msk).sum())
                within = int((ok & msk & (np.abs(r - 1) <= 0.02)).sum())
                off = int((ok & msk & split_ratio_off(r)).sum())
                out[f"{var}|{name}|{per}"] = {"n": n, "within2": within, "split_off": off}
    print("  J-Quants の日々の値との突き合わせ（2%以内で合う行の割合 / 分割の比だけずれた行）")
    for name in ("時価総額", "純資産の利回り×PBR"):
        for per in ("昔", "今"):
            cells = []
            for var in ds:
                c = out.get(f"{var}|{name}|{per}")
                if c and c["n"]:
                    cells.append(f"{VARIANT_JA[var]} {c['within2'] / c['n'] * 100:.2f}%・{c['split_off']:,}行")
            print(f"    {name}（{per}の期間）: " + " / ".join(cells))
    return out


def change_report(off: pd.DataFrame, on: pd.DataFrame, cols: list, a_start: pd.Timestamp) -> dict:
    """直しで値が変わった列と行数（昔・今の期間）。変わってよい列の外が変わっていたら止める。"""
    old = (off["Date"] < a_start).to_numpy()
    rows, bad = {}, []
    for c in cols:
        diff = ~same_values(off[c], on[c])
        if diff.any():
            rows[c] = {"old": int((diff & old).sum()), "recent": int((diff & ~old).sum())}
            if not expected_change(c):
                bad.append(c)
    n_old, n_new = int(old.sum()), int((~old).sum())
    print(f"  直しで値が変わった列: {len(rows)}列（420列のうち）")
    for c, r in sorted(rows.items(), key=lambda kv: -(kv[1]["old"] + kv[1]["recent"])):
        print(f"    {c:34s} 昔 {r['old']:6,}行（{r['old'] / max(n_old, 1) * 100:5.2f}%）/ 今 {r['recent']:6,}行"
              f"（{r['recent'] / max(n_new, 1) * 100:5.2f}%）")
    if bad:
        raise SystemExit(f"変わってはいけない列が変わった: {bad}")
    return rows


def prepare(rebuild: bool = False) -> tuple:
    """1回目に2つの表を作って置き、以降の回はそれを使う。"""
    os.makedirs(CACHE, exist_ok=True)
    pfs = {v: cpath(f"frame_{v}.parquet") for v in VARIANTS}
    ps = cpath("stamp.json")
    if not rebuild and all(os.path.exists(p) for p in pfs.values()) and os.path.exists(ps):
        with open(ps, encoding="utf-8") as fh:
            stamp = json.load(fh)
        frames = {v: E146.load_dataset(p) for v, p in pfs.items()}
        log(f"[data] 1回目に作った表を使う（{stamp['built_utc']} 作成・{stamp['rows']:,}行・{stamp['date_min']}〜"
            f"{stamp['date_max']}・A の始まり {stamp['a_start']}）")
        return frames, stamp["columns"], stamp
    if not os.path.isdir(ARCHIVE) or not os.listdir(ARCHIVE):
        raise SystemExit("保管の tar が無い（1回目は Run Experiment の入力 archive=convert で回す）")
    if not os.path.exists(BASE_DATASET):
        raise SystemExit(f"足す前の学習データが無い: {BASE_DATASET}（Run Experiment の Build dataset の後で回す）")
    cols = columns()
    base = E146.load_dataset(BASE_DATASET)
    a_start = pd.Timestamp(base["Date"].min())
    if abs((a_start - E146.A_START_EXPECTED).days) > 7:
        raise SystemExit(f"足す前の学習データの最初の日 {a_start.date()} が本番の trainFrom と大きく違う")
    del base
    log("1. 保管の一括を data-raw の形に直して足す（research/jq_archive_convert.py。実験152 と同じ）")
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
    ds, split_lines = {}, {}
    for v in VARIANTS:
        log(f"2. 学習データを作る: {VARIANT_JA[v]}（build_dataset.py --data-dir。SWEEP_SPLIT_UNITS={int(v == 'on')}）")
        out = cpath(f"dataset_{v}.parquet")
        split_lines[v] = run_build(EXT_RAW, out, split_units=(v == "on"))
        ds[v] = E146.load_dataset(out)
        E146.check_label(ds[v], VARIANT_JA[v])
        absent = [c for c in cols if c not in ds[v].columns]
        if absent:
            raise SystemExit(f"{VARIANT_JA[v]}に {len(absent)}列が無い: {absent[:5]}")
    log("3. 2つの表の確かめ")
    key = ["Code", "Date", "label"]
    if not ds["off"][key].reset_index(drop=True).equals(ds["on"][key].reset_index(drop=True)):
        raise SystemExit("2つの表の行（銘柄・日・ラベル）が違う（直しは行の選び方を変えないはず）")
    print(f"  行は同じ: {len(ds['off']):,}行（A の始まりより前 {int((ds['off']['Date'] < a_start).sum()):,}行）")
    changes = change_report(ds["off"], ds["on"], cols, a_start)
    ref = reference_checks(ds, EXT_RAW, a_start)
    shutil.rmtree(EXT_RAW, ignore_errors=True)
    frames = {}
    for v in VARIANTS:
        frames[v] = ds[v][list(dict.fromkeys(key + cols))].copy()
        frames[v].to_parquet(pfs[v], index=False)
        os.remove(cpath(f"dataset_{v}.parquet"))
    f0 = frames["off"]
    stamp = {"built_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "rows": int(len(f0)),
             "rows_before_a": int((f0["Date"] < a_start).sum()), "a_start": str(a_start.date()),
             "date_min": str(f0["Date"].min().date()), "date_max": str(f0["Date"].max().date()),
             "features_sig": F.signature(cols), "columns": cols, "changes": changes, "reference": ref,
             "split_lines": split_lines}
    with open(ps, "w", encoding="utf-8") as fh:
        json.dump(stamp, fh, ensure_ascii=False, indent=1)
    log(f"[data] 表を2つ作った: {stamp['rows']:,}行・{len(cols)}列（{stamp['features_sig']}）")
    return frames, cols, stamp


def plan(frame: pd.DataFrame, a_start, shifts) -> pd.DataFrame:
    """窓ごとのテストの行数と A の学習の行数。実験152 と同じ使う・使わないの決め方。"""
    rows = []
    a_start = pd.Timestamp(a_start)
    for sh in shifts:
        for f in E146.folds_for(frame["Date"], a_start, sh):
            r = {"shift": sh, "fold": int(f.index), "train_end": str(pd.Timestamp(f.train_end).date()),
                 "n_test": int(E146.test_rows(frame["Date"], f).sum()),
                 "n_A": int(E146.train_rows(frame["Date"], f.train_end, "A", a_start).sum()),
                 "n_C": int(E146.train_rows(frame["Date"], f.train_end, "B", a_start).sum())}
            r["use"] = bool(r["n_test"] >= E146.MIN_TEST_ROWS and r["n_A"] >= E146.MIN_TRAIN_ROWS)
            rows.append(r)
    return pd.DataFrame(rows)


def oof_unit(arm: str, var: str, frame: pd.DataFrame, cols: list, prm: dict, shift: int, seed: int, p: pd.DataFrame,
             a_start, compute: bool = True):
    f = cpath(f"oof_{arm}_{var}_{E146.sha(prm)}_sh{shift}_s{seed}.parquet")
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
        part["score"] = E146.fit_score("lgbm", frame, cols, prm, seed, tr, te)
        part["fold"] = int(fo.index)
        parts.append(part)
    o = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["Code", "Date", "label", "score", "fold"])
    o.to_parquet(f, index=False)
    log(f"    {arm} {VARIANT_JA[var]} ずらし{shift}か月 種{seed}: {o['fold'].nunique()}窓・{len(o):,}件 / "
        f"{time.time() - t0:.0f}秒")
    return o


def window_table(oofs: dict, shifts, keys) -> pd.DataFrame:
    """種のスコアを平均し、窓ごとの PR-AUC を並べる（列は keys。窓の鍵は (ずらし, 窓)）。"""
    rows = []
    for sh in shifts:
        per = {k: average(oofs[(k, sh)]) for k in keys if oofs.get((k, sh))}
        if len(per) != len(keys):
            continue
        key = ["Date", "Code", "fold"]
        first = per[keys[0]][key].reset_index(drop=True)
        for k in keys[1:]:
            if not per[k][key].reset_index(drop=True).equals(first):
                raise SystemExit(f"{k} の採点した行が {keys[0]} と違う（ずらし {sh}）")
        w = None
        for k in keys:
            m = E146.window_metric("lgbm", per[k]).rename(columns={"metric": k, "n": f"n_{k}"})
            w = m if w is None else w.merge(m, on="fold", how="outer")
        w["shift"] = sh
        rows.append(w)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["fold", "shift", *keys])


def verdict(d) -> dict:
    """先に決めた判定: 上がる（平均が正・上の窓が過半）・下がる（平均が負・下の窓が過半）・変わらない。"""
    d = np.asarray(d, dtype=float)
    up = E151.judge_up(d)
    down = E151.judge_up(-d)
    out = dict(up)
    out["losses"] = int(down["wins"])
    out["verdict"] = "上がる" if up["up"] else ("下がる" if down["up"] else "変わらない")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験153: 株式分割の単位の直しで +10% の lgbm が変わるか")
    ap.add_argument("--shifts", default=",".join(map(str, SHIFTS)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budget", type=float, default=BUDGET_MIN, help="新しい計算を始めてよい時間（分）")
    ap.add_argument("--rebuild", action="store_true", help="表を作り直す（以前の結果は使えなくなる）")
    args = ap.parse_args(argv)
    shifts = [int(x) for x in args.shifts.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    print("=" * 78)
    print("実験153 株式分割の単位の直し（SPLIT_UNITS）で +10% の lgbm が変わるか（420列・実験152 の設定のまま）")
    for arm in ARMS:
        print(f"  {LABELS[arm]}: {E151.short(params(arm))}")
    print(f"  窓のずらし {shifts}か月 / 種 {seeds} / 上限 {args.budget:g}分")
    print("=" * 78)
    frames, cols, stamp = prepare(args.rebuild)
    a_start = pd.Timestamp(stamp["a_start"])
    p = plan(frames["off"], a_start, shifts)
    used = p[p["use"]]
    log(f"[data] 窓 {len(used)}（ずらし {shifts}）/ 窓の学習の行（中央値）A {int(used['n_A'].median()):,} / "
        f"C {int(used['n_C'].median()):,} / テストの行（中央値）{int(used['n_test'].median()):,}")
    oofs = {}
    for arm in ARMS:                 # A（短い）を先に、C（長い）を後に。時間切れなら次の回で続きから
        for var in VARIANTS:
            for sh in shifts:
                for sd in seeds:
                    o = oof_unit(arm, var, frames[var], cols, params(arm), sh, sd, p, a_start,
                                 compute=elapsed_min() < args.budget)
                    if o is not None:
                        oofs.setdefault((f"{arm}_{var}", sh), []).append(o)
    have = {k: all(len(oofs.get((k, sh), [])) == len(seeds) for sh in shifts)
            for k in (f"{a}_{v}" for a in ARMS for v in VARIANTS)}
    summary = {"stamp": {k: v for k, v in stamp.items() if k != "columns"}, "windows_used": int(len(used)),
               "params": {arm: params(arm) for arm in ARMS}, "results": {}}
    print(f"\n■ 窓ごと（境界を {'/'.join(map(str, shifts))}か月ずらし、種 {len(seeds)}つの平均。PR-AUC。直し有り − 直し無し）")
    for arm in ARMS:
        k_off, k_on = f"{arm}_off", f"{arm}_on"
        if not (have[k_off] and have[k_on]):
            print(f"  {LABELS[arm]}: 途中")
            continue
        w = window_table(oofs, shifts, (k_off, k_on)).dropna(subset=[k_off, k_on])
        j = verdict((w[k_on] - w[k_off]).to_numpy())
        summary["results"][arm] = {"mean_off": float(w[k_off].mean()), "mean_on": float(w[k_on].mean()), **j}
        w.to_csv(cpath(f"windows_{arm}.csv"), index=False)
        print(f"  {LABELS[arm]}: 直し無し {w[k_off].mean():.4f} / 直し有り {w[k_on].mean():.4f} / 差 {j['mean']:+.4f}"
              f"（SE {j['se']:.4f}・z {j['z']:+.2f}）/ 上の窓 {j['wins']}・下の窓 {j['losses']}・同じ {j['ties']}"
              f"（{j['n']}窓。過半は {j['need']}）→ 「{j['verdict']}」")
    complete = all(have.values())
    if complete:
        downs = [arm for arm in ARMS if summary["results"][arm]["verdict"] == "下がる"]
        print("\n■ 判定（§127。回す前に決めた）: " + (
            "「下がる」腕がある（" + "・".join(downs) + "）: 直しは本番に入れない案（決めるのは運用者）" if downs
            else "A・C とも「下がる」ではない: 直し（SPLIT_UNITS）を本番に入れる案を出す（決めるのは運用者）"))
    summary["complete"] = bool(complete)
    summary["minutes"] = round(elapsed_min(), 1)
    with open(cpath("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    log("すべてそろった" if complete else f"時間切れで止めた（{elapsed_min():.0f}分）。同じ args でもう一度回すと続きから")
    return 0


if __name__ == "__main__":
    sys.exit(main())
