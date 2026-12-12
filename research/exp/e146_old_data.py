#!/usr/bin/env python3
"""
実験146: 保管した昔のデータ（2008年〜）を学習に足すと良くなるか（docs/MODEL_ADOPTION_RULES.md §120）。検証だけ。本番は変えない。

運用者の依頼（2026-12-12）で J-Quants の昔のデータを保管した（docs/JQ_ARCHIVE.md）。運用者の選択「まず検証してから（推奨）」（§119）・
「6本＋ランキング学習2本」「実験133と同じ厳しめ（推奨）」「欠測のまま入れる（推奨）」「2009年から全部（推奨）」（§120）。
回し方の選択（2026-12-12）: 「実験の流れに入力を足す（推奨）」（Run Experiment の archive=convert で保管の tar を取り出す）・
「Actions のキャッシュに置く」（足した学習データを回をまたいで使う）・「計画どおり2009年から（推奨）」（2013年7月の東証・大証の
統合より前は東証の銘柄だけと分かったうえで）。

腕（同じ学習データ・同じ列・同じパラメータ・同じテストの行。学習に使う行の始まりだけが違う）
  A   本番の学習の最初の行（足す前の学習データの最初の日。2018-04-03）から
  B   足した学習データの最初の行から（2009年〜）
  A0  診断（判定には使わない）: 足す前の学習データ（data-raw だけで作ったもの）で、A と同じ窓
モデル: +10% の lgbm・xgb・cat、+15% の lgbm_k15・xgb_k15・cat_k15、日次の ltr、直近5営業日の組の ltr5（本番と同じ学習器・ラベル・列）
窓: 本番と同じ作り（36/6/6か月・エンバーゴ = ラベルが確定する営業日数）を A の日付で作り、0/2/4か月ずらした3通り。
    テストが 200行・A の学習が 1000行に満たない窓は使わない（本番の out-of-fold と同じ下限）。種 42・7・123 のスコアの平均
パラメータ: 回した時点の本番の値（探索し直さない）。準備の回で控え、あとの回も同じ値を使う
測るもの: 分類は窓の PR-AUC、ランキングは窓の NDCG@5（ltr は日付内・5段階、ltr5 は組の中・10段階。利得は20営業日目の終値の段階）

判定（回す前に決めた。§120）: モデルごとに窓ごとの D = B − A で ① 平均が正 ② B が上の窓が過半（n//2 + 1 以上。同じ値は上に
数えない）③ 平均が 2SE を超える。3つとも満たせば「良くなる」。+10% の木3本・+15% の木3本は、それぞれ3本のうち2本以上で組として
「良くなる」。ltr・ltr5 は1本ずつ。本番に入れるかは運用者が決める。

段取り（Run Experiment。結果の置き場は research/_data/oof/e146/。actions/cache で次の回に引き継ぐ）
  準備: exp=e146_old_data.py archive=convert args="--stage prep"
        保管の一括を data-raw の形に直して足し（research/jq_archive_convert.py）、足したデータで学習データを作り、確かめる。
        足す前の学習データ（この回の Build dataset）の写し・本番のパラメータ・ランキングの表もここで作って置く
  学習: exp=e146_old_data.py args="--stage train"（時間の許す分だけ計算して置く。そろうまで何回か回す。そろえば判定を出す）
  窓と行数だけ: args="--stage train --dry"

ログには件数・割合・日付・精度だけを出す（銘柄・値は出さない）。
"""
from __future__ import annotations

import argparse
import hashlib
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
import features as F  # noqa: E402
import jq_archive_convert as JC  # noqa: E402
import lab  # noqa: E402
import label_specs as LS  # noqa: E402
import ltr  # noqa: E402
import ltr5  # noqa: E402
import tuning  # noqa: E402
import tuning_multi as TM  # noqa: E402

TAG = "e146"
DATA_DIR = lab.DATA_DIR
CACHE = os.path.join(DATA_DIR, "oof", TAG)
ARCHIVE = os.path.join(DATA_DIR, "jq_archive")
EXT_RAW = os.path.join(DATA_DIR, "e146_raw")
BASE_DATASET = os.path.join(DATA_DIR, "dataset.parquet")
#: 列は回した時点の既定（373列）を名前で固定する（実験133 と同じ）
BASE_PRESET = "all_plus_prog_listing_vol_book_shape_dd_recent_tx_financial"
#: A の始まりの目安（足す前の学習データの最初の日。本番の trainFrom）。準備の回に実際の値を確かめて控える
A_START_EXPECTED = pd.Timestamp("2018-04-03")
CLASSIFIERS = ("lgbm", "xgb", "cat", "lgbm_k15", "xgb_k15", "cat_k15")
RANKERS = ("ltr", "ltr5")
MODELS = CLASSIFIERS + RANKERS
GROUPS = {"+10% の木3本": ("lgbm", "xgb", "cat"), "+15% の木3本": ("lgbm_k15", "xgb_k15", "cat_k15")}
ARMS = ("A", "B")
DIAG = "A0"
SEEDS = (42, 7, 123)
SHIFTS = (0, 2, 4)
MIN_TEST_ROWS = 200
MIN_TRAIN_ROWS = 1000
MIN_WINDOW_ROWS = 100
#: 変換の突き合わせで許す食い違い（重なる期間の行・値の割合）。手元の確かめ（2026-12-12）では最大 0.08%（信用規制の data-raw の二重の行）
ROW_TOL = 0.001
VALUE_TOL = 0.001
#: この回で新しい計算を始めてよい時間（分）。Run Experiment の上限 330分から、前の手順（約25分）とキャッシュの保存の分を引いた
BUDGET_MIN = 270.0
#: 1つの組（モデル・腕・ずらし・種）の所要の見積もり（分）の初期値。測れたら測った最大に置き換える
DEFAULT_COST = {"cat": 15.0, "cat_k15": 15.0, "ltr5": 15.0, "xgb": 8.0, "xgb_k15": 8.0}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cpath(name: str) -> str:
    return os.path.join(CACHE, name)


def elapsed_min() -> float:
    return (time.time() - T0) / 60.0


def sha(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:10]


def columns() -> list:
    cols = list(F.columns(BASE_PRESET))
    if F.DEFAULT_PRESET != BASE_PRESET:
        log(f"[warn] 本番の既定の列の組（{F.DEFAULT_PRESET}）が、この実験の組（{BASE_PRESET}）と違う")
    return cols


def ranker_cols(model: str, cols: list) -> list:
    return cols + list(ltr5.MOVE_COLS) if model == "ltr5" else list(cols)


# --------------------------------------------------------------------------- #
# 準備
# --------------------------------------------------------------------------- #
def conversion_problems(rep: dict) -> list:
    """
    変換の記録（jq_archive_convert の --report）が許せる範囲か。外れた点の説明の一覧（空なら通る）。
    - 重なる期間で、片方だけの行の割合が ROW_TOL 以下・列ごとの食い違い（違う・片方だけ欠測）の割合が VALUE_TOL 以下
      （株価の係数 AdjFactor は data-raw の 2016-10 が空なので「違う」だけを見る。空は 1 と同じ扱い）
    - 足す株価に、四本値の大小の矛盾・0以下の値・負の出来高が無い。境目で調整後の終値が2倍・半分を超える銘柄が2以下
    """
    out = []
    cal = rep.get("calendar") or {}
    if cal.get("overlap_same") != cal.get("overlap_days"):
        out.append("calendar: 重なる日の区分が違う")
    kinds = rep.get("kinds") or {}
    for kind in JC.KINDS:
        if kind not in kinds:
            out.append(f"{kind}: 変換の記録が無い")
    for kind, r in kinds.items():
        c = r.get("compare") or {}
        raw = int(c.get("raw") or 0)
        if raw == 0:
            out.append(f"{kind}: 重なる期間に data-raw の行が無い")
            continue
        if "uniq_raw" in c:
            # 鍵の無い種別は、まったく同じ行の重なりを除いた行の種類で見る（data-raw に同じ行が二重に入った日がある。§120-1）
            rows_bad = (int(c.get("uniq_bulk_only", 0)) + int(c.get("uniq_raw_only", 0))) / max(1, int(c.get("uniq_raw", 0)))
        else:
            rows_bad = (int(c.get("bulk_only", 0)) + int(c.get("raw_only", 0))) / raw
        if rows_bad > ROW_TOL:
            out.append(f"{kind}: 片方だけの行が {rows_bad * 100:.3f}%")
        for col, v in (c.get("cols") or {}).items():
            n = sum(int(v.get(k, 0)) for k in ("same", "fmt", "both_na", "one_na", "diff"))
            bad = int(v.get("diff", 0)) + (0 if (kind == "bars" and col == "AdjFactor") else int(v.get("one_na", 0)))
            if n and bad / n > VALUE_TOL:
                out.append(f"{kind}.{col}: 食い違い {bad / n * 100:.3f}%")
        if kind == "bars":
            for y in r.get("older_years") or []:
                if y.get("ohlc_bad") or y.get("price_nonpos") or y.get("vo_neg"):
                    out.append(f"bars {y['year']}: 四本値の矛盾 {y.get('ohlc_bad')}・0以下 {y.get('price_nonpos')}・"
                               f"負の出来高 {y.get('vo_neg')}")
            b = ((r.get("boundary") or {}).get("boundary")) or {}
            if int(b.get("jump", 0)) > 2:
                out.append(f"bars: 境目で調整後の終値が2倍・半分を超える銘柄 {b.get('jump')}")
    return out


def run_build(data_dir: str, out: str) -> None:
    """build_dataset.py を別の場所のデータで回す（Run Experiment の Build dataset と同じ既定）。末尾30行だけ出す（件数だけ）。"""
    cmd = [sys.executable, os.path.join(RESEARCH, "build_dataset.py"), "--data-dir", data_dir, "--out", out]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    lines = (p.stdout + "\n" + p.stderr).strip().splitlines()
    for ln in lines[-30:]:
        print("    " + ln)
    if p.returncode != 0:
        raise SystemExit(f"学習データを作れなかった（終了コード {p.returncode}）")
    log(f"学習データを作った: {os.path.basename(out)}（{(time.time() - t0) / 60:.1f}分）")


def load_dataset(path: str) -> pd.DataFrame:
    ds = pd.read_parquet(path)
    ds["Date"] = pd.to_datetime(ds["Date"]).astype("datetime64[ns]")
    ds["Code"] = ds["Code"].astype(str)
    return ds.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)


def check_label(ds: pd.DataFrame, name: str) -> dict:
    """データセットの label が本番の +10% の定義（label_specs）と全行一致するか（実験133 と同じ確かめ）。違えば止める。"""
    want = LS.labels(ds, "lgbm")
    have = pd.to_numeric(ds["label"], errors="coerce")
    same = (want.isna() & have.isna()) | (want.notna() & have.eq(want))
    out = {"rows": int(len(ds)), "same": int(same.sum())}
    print(f"  確かめ（{name}）: label と本番の +10% の定義の一致 {out['same']:,} / {out['rows']:,}行")
    if out["same"] != out["rows"]:
        raise SystemExit(f"{name}: データセットの label が本番の +10% の定義と合わない")
    return out


def production_params(cols: list) -> dict:
    """
    本番のパラメータ（回した時点の値）。本番の学習と同じ確かめ（列の指紋・木の本数・ラベルの定義・ltr5 の段階）を通らなければ止める。
    +10% の lgbm は lgbm_params.json（train_production）、ほかの木は multi_params.json（train_multi）、ランキングは ltr / ltr5 の params。
    """
    import train_multi as TMU

    sig = F.signature(cols)
    out = {}
    rec = tuning.load_params().get(BASE_PRESET)
    if not rec:
        raise SystemExit(f"lgbm_params.json に {BASE_PRESET} が無い")
    if rec.get("_features_sig") != sig:
        raise SystemExit(f"lgbm の列の指紋 {rec.get('_features_sig')} が今の列 {sig} と違う")
    spec = (rec.get("_cv") or {}).get("label_spec") or {}
    if spec.get("version") != (LS.for_model("lgbm") or {}).get("version"):
        raise SystemExit(f"lgbm のパラメータのラベル {spec.get('version')} が今の +10% と違う")
    out["lgbm"] = {k: v for k, v in rec.items() if not k.startswith("_")}
    others = [m for m in CLASSIFIERS if m != "lgbm"]
    store = TM.load()
    bad = TMU.untuned(others, store, cols)
    if bad:
        raise SystemExit(f"本番の探索済みパラメータが使えない: {bad}")
    for m in others:
        out[m] = dict(store[m]["params"])
    r = ltr.load_params()
    why = ltr.params_mismatch(r, cols)
    if why:
        raise SystemExit(f"ltr の木の形が今の列で探索したものではない: {why}")
    out["ltr"] = dict(r["params"])
    r5 = ltr5.load_params()
    why = ltr.params_mismatch(r5, ranker_cols("ltr5", cols))
    if why:
        raise SystemExit(f"ltr5 の木の形が今の列で探索したものではない: {why}")
    if int((r5.get("_cv") or {}).get("n_grades", ltr.N_GRADES)) != ltr5.N_GRADES:
        raise SystemExit("ltr5 の木の形が今の段階数で探索したものではない")
    out["ltr5"] = dict(r5["params"])
    return out


def save_rank_frames(dataset: str, data_dir: str, cols: list, tag: str) -> dict:
    """ltr の R20（20営業日目の終値の収益）と ltr5 の組の行を作って置く（どちらも日足が要るので、日足のある準備の回に作る）。"""
    daily = ltr.load_frame(dataset, data_dir, cols)
    daily[["Code", "Date", ltr.R20]].to_parquet(cpath(f"r20_{tag}.parquet"), index=False, compression="zstd")
    n_r20 = int(daily[ltr.R20].notna().sum())
    del daily
    pool, _, _, info = ltr5.load_pool(dataset, data_dir, cols)
    keep = (["Code", "Date", "cand_date", "r5_days"] + list(ltr5.MOVE_COLS)
            + [ltr5.R20, ltr5.RET, ltr5.HIT, "label"] + [c for c in cols if c not in ltr5.MOVE_COLS])
    pool[list(dict.fromkeys(keep))].to_parquet(cpath(f"pool_{tag}.parquet"), index=False, compression="zstd")
    out = {"r20_rows": n_r20, "pool_rows": int(info["rows"]), "pool_days": int(info["days"]),
           "check_cols": info["check_cols"], "check_same_day": info["check_same_day"]}
    print(f"  ランキングの表（{tag}）: R20 がある行 {n_r20:,} / 組の行 {out['pool_rows']:,}・判断日 {out['pool_days']:,}日 / "
          f"値動きの列の計算し直し {info['check_cols']['same']}/{info['check_cols']['rows']} 行が同じ / 判断日の候補の R20 が"
          f"日次と合わない行 {info['check_same_day']['mismatch']}")
    return out


def dataset_checks(ext: pd.DataFrame, base: pd.DataFrame, cols: list, a_start: pd.Timestamp) -> dict:
    """
    足した学習データの確かめ（§120 の確かめ 2。値は出さない）。
      列方向: 年ごとの列の欠測率（ほぼ全部欠測の列の数）と、昔だけ欠ける列（使えるようになる年ごと）
      横方向: 年ごとの「特徴量が全部欠測の行」と、行ごとの欠測の割合の中央値
      銘柄間: 年ごとの行数・銘柄数・前年と共通の銘柄数・同じ（銘柄・日）の重なり
      値: 終値・時価総額が0以下の行、ラベルの値、年ごとの正例率（+10%・+15%）
      足す前と比べる: A の始まり以降の行が足す前の学習データと同じか（行の鍵・列ごと。履歴の長さで変わる列は名前と数）
    """
    out: dict = {}
    y = ext["Date"].dt.year
    years = {}
    prev = None
    k15 = LS.labels(ext, "lgbm_k15")
    for yr in sorted(y.unique()):
        g = ext[y == yr]
        codes = set(g["Code"])
        miss_row = g[cols].isna().mean(axis=1)
        years[int(yr)] = {"rows": int(len(g)), "codes": len(codes),
                          "common_prev": (len(codes & prev) if prev is not None else None),
                          "pos10": float(g["label"].mean()), "pos15": float(k15[y == yr].mean()),
                          "all_missing_rows": int((miss_row >= 1.0).sum()),
                          "row_missing_median": float(miss_row.median())}
        prev = codes
    out["years"] = years
    out["dup_keys"] = int(ext.duplicated(["Code", "Date"]).sum())
    miss = ext[cols].isna().groupby(y).mean()
    out["cols_all_missing_by_year"] = {int(yy): int((miss.loc[yy] >= 0.99).sum()) for yy in miss.index}
    recent = miss.loc[miss.index >= a_start.year + 1].mean()
    older = miss.loc[miss.index < a_start.year]
    gone = {}
    for c in cols:
        if len(older) and (older[c] >= 0.99).any() and recent[c] < 0.5:
            first = next((int(yy) for yy in miss.index if miss.loc[yy, c] < 0.5), None)
            gone.setdefault(str(first), []).append(c)
    out["old_only_missing"] = gone
    out["nonpos"] = {c: int((pd.to_numeric(ext[c], errors="coerce") <= 0).sum())
                     for c in ("close", "close_raw", "market_cap") if c in ext.columns}
    out["label_values"] = sorted(float(v) for v in ext["label"].dropna().unique())
    out["label_na"] = int(ext["label"].isna().sum())
    e = ext[ext["Date"] >= a_start]
    b = base[base["Date"] >= a_start]
    extra = [c for c in ("label", "future_rise", "close", "close_raw", "market_cap") if c in e.columns and c in b.columns]
    want = list(dict.fromkeys(cols + extra))
    m = e[["Code", "Date"] + want].merge(b[["Code", "Date"] + want], on=["Code", "Date"], how="outer",
                                          suffixes=("__e", "__b"), indicator=True)
    both = m[m["_merge"] == "both"]
    out["vs_base_rows"] = {"both": int(len(both)), "ext_only": int((m["_merge"] == "left_only").sum()),
                           "base_only": int((m["_merge"] == "right_only").sum())}
    diffs = {}
    for c in want:
        r = JC.compare_col(both[c + "__e"].reset_index(drop=True), both[c + "__b"].reset_index(drop=True))
        n_bad = r["diff"] + r["one_na"]
        if n_bad:
            diffs[c] = int(n_bad)
    out["vs_base_cols"] = dict(sorted(diffs.items(), key=lambda kv: -kv[1]))
    out["vs_base_same_cols"] = int(len(want) - len(diffs))
    return out


def print_checks(chk: dict) -> None:
    print("\n■ 足した学習データの確かめ（§120 の確かめ 2）")
    print(f"  同じ（銘柄・日）の重なり {chk['dup_keys']} / ラベルの値 {chk['label_values']}・欠測 {chk['label_na']} / "
          f"0以下の値 {chk['nonpos']}")
    print("  年: 行数 / 銘柄数（前年と共通）/ 正例率 +10%・+15% / 特徴量が全部欠測の行 / 行ごとの欠測の割合（中央値）/ "
          "ほぼ全部欠測の列の数")
    for yr, v in chk["years"].items():
        cp = f"（{v['common_prev']:,}）" if v["common_prev"] is not None else ""
        print(f"    {yr}: {v['rows']:,} / {v['codes']:,}{cp} / {v['pos10'] * 100:.1f}%・{v['pos15'] * 100:.1f}% / "
              f"{v['all_missing_rows']} / {v['row_missing_median'] * 100:.1f}% / {chk['cols_all_missing_by_year'].get(yr)}")
    print("  昔だけ欠ける列（足す前の期間より前にほぼ全部欠測・A の期間では半分以上ある）を、使えるようになる年ごとに:")
    for yr, cs in sorted(chk["old_only_missing"].items()):
        print(f"    {yr}〜: {len(cs)}列 " + ", ".join(cs[:12]) + (" …" if len(cs) > 12 else ""))
    r = chk["vs_base_rows"]
    print(f"  A の始まり以降の行を足す前の学習データと比べる: 両方 {r['both']:,} / 足した側だけ {r['ext_only']:,} / "
          f"足す前だけ {r['base_only']:,}。列がすべての行で同じ {chk['vs_base_same_cols']}列 / 違う行のある列 "
          f"{len(chk['vs_base_cols'])}列")
    for c, n in list(chk["vs_base_cols"].items())[:30]:
        print(f"    {c:<32} 違う行 {n:,}")


def prepare(args) -> int:
    """準備の回: 変換 → 足した学習データ → 確かめ → 足す前の写し・パラメータ・ランキングの表を置く。"""
    os.makedirs(CACHE, exist_ok=True)
    if os.path.exists(cpath("prep.json")) and not args.force:
        log("準備はもう済んでいる（research/_data/oof/e146/prep.json）。やり直すなら --force")
        return 0
    if not os.path.isdir(ARCHIVE) or not os.listdir(ARCHIVE):
        raise SystemExit("保管の tar が無い（Run Experiment の入力 archive=convert で回す）")
    if not os.path.exists(BASE_DATASET):
        raise SystemExit("足す前の学習データが無い（Run Experiment の Build dataset の後で回す）")
    cols = columns()
    params = production_params(cols)
    log("1. 保管の一括を data-raw の形に直して足す（research/jq_archive_convert.py。別のプロセスで回し、終われば使った"
        "メモリが返る。2026-12-12 の1回目の準備は、変換と学習データ作りが同じプロセスに重なりメモリが尽きた）")
    if os.path.exists(EXT_RAW):
        shutil.rmtree(EXT_RAW)
    rc = subprocess.run([sys.executable, os.path.join(RESEARCH, "jq_archive_convert.py"), "--tars", ARCHIVE,
                         "--raw", DATA_DIR, "--out", EXT_RAW, "--report", cpath("convert.json")]).returncode
    if rc != 0:
        raise SystemExit(f"変換が失敗した（終了コード {rc}）")
    with open(cpath("convert.json"), encoding="utf-8") as fh:
        rep = json.load(fh)
    probs = conversion_problems(rep)
    print("\n  変換の突き合わせ: " + ("許せる範囲（" + f"片方だけの行 ≤ {ROW_TOL * 100:g}%・列の食い違い ≤ {VALUE_TOL * 100:g}%）"
                                   if not probs else "外れた点 " + " / ".join(probs)))
    if probs:
        raise SystemExit("変換の突き合わせが許せる範囲を外れた（学習データは作らない）")
    log("2. 足したデータで学習データを作る（build_dataset.py --data-dir）")
    run_build(EXT_RAW, cpath("dataset_ext.parquet"))
    shutil.copy2(BASE_DATASET, cpath("dataset_base.parquet"))
    meta = os.path.splitext(BASE_DATASET)[0] + "_meta.json"
    if os.path.exists(meta):
        shutil.copy2(meta, cpath("dataset_base_meta.json"))
    ext = load_dataset(cpath("dataset_ext.parquet"))
    base = load_dataset(cpath("dataset_base.parquet"))
    log(f"足した学習データ {len(ext):,}行（{ext['Date'].min().date()}〜{ext['Date'].max().date()}）/ 足す前 {len(base):,}行"
        f"（{base['Date'].min().date()}〜{base['Date'].max().date()}）")
    a_start = pd.Timestamp(base["Date"].min())
    if abs((a_start - A_START_EXPECTED).days) > 7:
        raise SystemExit(f"足す前の学習データの最初の日 {a_start.date()} が本番の trainFrom（{A_START_EXPECTED.date()}）と大きく違う")
    print("\n■ 確かめ")
    labels = {"ext": check_label(ext, "足した学習データ"), "base": check_label(base, "足す前の学習データ")}
    miss = [c for c in cols if c not in ext.columns or c not in base.columns]
    if miss:
        raise SystemExit(f"学習データに無い列: {miss[:8]}")
    chk = dataset_checks(ext, base, cols, a_start)
    print_checks(chk)
    if chk["dup_keys"]:
        raise SystemExit("足した学習データに同じ（銘柄・日）の行がある")
    log("3. ランキングの表（R20・組の行）を作る")
    frames = {"ext": save_rank_frames(cpath("dataset_ext.parquet"), EXT_RAW, cols, "ext"),
              "base": save_rank_frames(cpath("dataset_base.parquet"), DATA_DIR, cols, "base")}
    for k, v in frames.items():
        if v["check_cols"]["same"] != v["check_cols"]["rows"] or v["check_same_day"]["mismatch"]:
            raise SystemExit(f"ランキングの表（{k}）の確かめが合わない")
    with open(cpath("params.json"), "w", encoding="utf-8") as fh:
        json.dump(params, fh, ensure_ascii=False, indent=1, sort_keys=True)
    prep = {"a_start": str(a_start.date()), "cols": len(cols), "features_sig": F.signature(cols),
            "params_hash": {m: sha(p) for m, p in params.items()}, "labels": labels, "checks": chk, "frames": frames,
            "ext": {"rows": int(len(ext)), "from": str(ext["Date"].min().date()), "to": str(ext["Date"].max().date())},
            "base": {"rows": int(len(base)), "from": str(base["Date"].min().date()), "to": str(base["Date"].max().date())},
            "conversion": {k: {"older_rows": v.get("older_rows"), "compare": {x: v["compare"][x] for x in
                                                                             ("raw", "both", "bulk_only", "raw_only")}}
                           for k, v in rep["kinds"].items()},
            "minutes": round(elapsed_min(), 1)}
    with open(cpath("prep.json"), "w", encoding="utf-8") as fh:
        json.dump(prep, fh, ensure_ascii=False, indent=1, default=str)
    n = write_private_out()
    log(f"準備が済んだ（{elapsed_min():.0f}分）。非公開の下書きに上げる置き場に {n}ファイル。次は args=\"--stage train\"")
    return 0


#: 非公開の下書き（Release e146-work）に上げるもの（Run Experiment の入力 private_out=e146-work で上げる）。
#: 運用者の選択（2026-12-12）「学習データを非公開の下書きに（推奨）」: 足す前と足した後の特徴量の分布を手元で比べるため
PRIVATE_OUT = os.path.join(DATA_DIR, "private_out")
PRIVATE_FILES = ("dataset_ext.parquet", "dataset_ext_meta.json", "dataset_base.parquet", "dataset_base_meta.json",
                 "prep.json", "convert.json")


def write_private_out(cache: str = None, out: str = None) -> int:
    """準備の回に作ったもの（PRIVATE_FILES）を、上げる置き場に e146_ を付けた名前で写す。写した数を返す。"""
    cache = CACHE if cache is None else cache
    out = PRIVATE_OUT if out is None else out
    os.makedirs(out, exist_ok=True)
    n = 0
    for name in PRIVATE_FILES:
        src = os.path.join(cache, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out, f"{TAG}_{name}"))
            n += 1
    return n


# --------------------------------------------------------------------------- #
# 窓と学習の行
# --------------------------------------------------------------------------- #
def model_frame(model: str, src: str) -> pd.DataFrame:
    """
    モデルが学習・採点に使う行（src は ext か base）。分類は label をそのモデルの定義に引き直してラベルのある行、ltr は R20 を付けて
    ラベルと R20 のある行、ltr5 は組の行のうち収益と R20 のある行（本番の oof_scores と同じ）。(Date, Code) の順。
    """
    if model == "ltr5":
        p = pd.read_parquet(cpath(f"pool_{src}.parquet"))
        p["Date"] = pd.to_datetime(p["Date"]).astype("datetime64[ns]")
        p["Code"] = p["Code"].astype(str)
        p = p[ltr5.trainable(p)]
        return p.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)
    ds = load_dataset(cpath(f"dataset_{src}.parquet"))
    if model == "ltr":
        r = pd.read_parquet(cpath(f"r20_{src}.parquet"))
        r["Date"] = pd.to_datetime(r["Date"]).astype("datetime64[ns]")
        r["Code"] = r["Code"].astype(str)
        ds = ds.merge(r, on=["Code", "Date"], how="left", validate="one_to_one")
        ds = ds[ltr.trainable(ds)]
    else:
        ds["label"] = LS.labels(ds, model)
        ds = ds[ds["label"].notna()]
    return ds.reset_index(drop=True)


def folds_for(dates: pd.Series, a_start: pd.Timestamp, shift: int) -> list:
    """A の日付（a_start 以降）で、本番と同じ作りの窓を shift か月ずらして作る（実験41 の folds_for と同じ）。"""
    import e41_stop_loss as E41

    d = pd.to_datetime(dates)
    return list(E41.folds_for(d[d >= a_start], shift))


def train_rows(dates: pd.Series, train_end, arm: str, a_start: pd.Timestamp) -> np.ndarray:
    """学習に使う行: A は a_start 〜 train_end、B と A0 は最初 〜 train_end（A0 は足す前の学習データなので a_start から）。"""
    d = pd.to_datetime(dates)
    m = d <= pd.Timestamp(train_end)
    if arm == "A":
        m &= d >= a_start
    return m.to_numpy()


def test_rows(dates: pd.Series, f) -> np.ndarray:
    d = pd.to_datetime(dates)
    return ((d >= pd.Timestamp(f.test_start)) & (d <= pd.Timestamp(f.test_end))).to_numpy()


def plan_model(model: str, ext: pd.DataFrame, base: pd.DataFrame, a_start: pd.Timestamp, shifts) -> pd.DataFrame:
    """窓ごとのテストの行数と腕ごとの学習の行数。テストが MIN_TEST_ROWS・A の学習が MIN_TRAIN_ROWS に満たない窓は使わない。"""
    rows = []
    for sh in shifts:
        for f in folds_for(ext["Date"], a_start, sh):
            te = test_rows(ext["Date"], f)
            r = {"model": model, "shift": sh, "fold": int(f.index), "train_end": str(pd.Timestamp(f.train_end).date()),
                 "test_start": str(pd.Timestamp(f.test_start).date()), "test_end": str(pd.Timestamp(f.test_end).date()),
                 "n_test": int(te.sum()), "n_test_A0": int(test_rows(base["Date"], f).sum())}
            for arm in ARMS:
                r[f"n_{arm}"] = int(train_rows(ext["Date"], f.train_end, arm, a_start).sum())
            r["n_A0"] = int(train_rows(base["Date"], f.train_end, "B", a_start).sum())
            r["use"] = bool(r["n_test"] >= MIN_TEST_ROWS and r["n_A"] >= MIN_TRAIN_ROWS)
            r["use_A0"] = bool(r["use"] and r["n_test_A0"] >= MIN_TEST_ROWS and r["n_A0"] >= MIN_TRAIN_ROWS)
            rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# out-of-fold
# --------------------------------------------------------------------------- #
def fit_score(model: str, frame: pd.DataFrame, cols: list, params: dict, seed: int, tr: np.ndarray,
              te: np.ndarray) -> np.ndarray:
    """
    1つの窓: tr の行で学習し、te の行を採点する（本番と同じ学習器。実験41 の oof_folds と同じ組み方）。
      +10% の lgbm: train_production.oof_scores と同じ LGBMClassifier（scale_pos_weight）。種は random_state
      ほかの木: train_multi.oof_scores と同じ models.fit（tuning_multi.build。種は tuning_multi.SEED）
      ltr・ltr5: ltr.fit（LambdaRank。段階は ltr が5・ltr5 が10）
    """
    Xte = frame.loc[te, cols].to_numpy(dtype=float)
    if model in RANKERS:
        n_grades = ltr5.N_GRADES if model == "ltr5" else ltr.N_GRADES
        m = ltr.fit(frame[tr], cols, params, seed, n_grades)
        return ltr.predict(m, Xte)
    Xtr = frame.loc[tr, cols].to_numpy(dtype=float)
    ytr = frame.loc[tr, "label"].to_numpy(dtype=int)
    if model == "lgbm":
        import lightgbm as lgb

        m = lgb.LGBMClassifier(**{**params, "random_state": seed}, scale_pos_weight=tuning.scale_pos_weight(ytr))
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]
    import models as M

    try:
        TM.SEED = seed
        m = M.fit(model, Xtr, ytr, cols, params=params)
        return M.predict(m, Xte)
    finally:
        TM.SEED = 0


def unit_name(model: str, arm: str, shift: int, seed: int, fp: str) -> str:
    return f"oof_{model}_{arm}_sh{shift}_s{seed}_{fp}.parquet"


def frame_key(frame: pd.DataFrame) -> str:
    """表の指紋（行の鍵）。キャッシュの out-of-fold を読み直してよいかに使う。"""
    h = hashlib.sha1(pd.util.hash_pandas_object(frame[["Code", "Date"]], index=False).to_numpy().tobytes())
    return h.hexdigest()[:8]


def run_unit(model: str, arm: str, shift: int, seed: int, frame: pd.DataFrame, cols: list, params: dict,
             p: pd.DataFrame, a_start: pd.Timestamp) -> pd.DataFrame:
    """1つの組（モデル・腕・ずらし・種）の out-of-fold。使う窓だけ。"""
    use = p[(p["shift"] == shift) & (p["use_A0"] if arm == DIAG else p["use"])]
    parts = []
    for f in folds_for(frame_dates_for_folds(arm), a_start, shift):
        if int(f.index) not in set(use["fold"].astype(int)):
            continue
        te = test_rows(frame["Date"], f)
        tr = train_rows(frame["Date"], f.train_end, "A" if arm == "A" else "B", a_start)
        sc = fit_score(model, frame, cols, params, seed, tr, te)
        keep = ["Code", "Date"] + [c for c in ("label", ltr.R20) if c in frame.columns]
        part = frame.loc[te, keep].copy()
        part["score"] = sc
        part["fold"] = int(f.index)
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


#: 窓は足した学習データ（ext）の A の日付で作る。A0 も同じ窓（ext の日付）を使う
_FOLD_DATES: dict = {}


def frame_dates_for_folds(arm: str) -> pd.Series:
    return _FOLD_DATES["ext"]


# --------------------------------------------------------------------------- #
# 測る・判定
# --------------------------------------------------------------------------- #
def window_metric(model: str, o: pd.DataFrame) -> pd.DataFrame:
    """窓ごとの物差し（分類は PR-AUC、ランキングは NDCG@5）と件数。"""
    rows = []
    for f, g in o.groupby("fold", sort=True):
        if len(g) < MIN_WINDOW_ROWS:
            continue
        if model in RANKERS:
            n_grades = ltr5.N_GRADES if model == "ltr5" else ltr.N_GRADES
            gain = ltr.grades(g["Date"], g[ltr.R20].to_numpy(dtype=float), n_grades)
            v = ltr.ndcg_at_k(g["Date"], g["score"].to_numpy(dtype=float), gain, ltr.NDCG_K, ltr.MIN_DAY)
        else:
            y = g["label"].to_numpy(dtype=int)
            if y.min() == y.max():
                continue
            from sklearn.metrics import average_precision_score
            v = float(average_precision_score(y, g["score"].to_numpy(dtype=float)))
        if np.isfinite(v):
            rows.append({"fold": int(f), "metric": float(v), "n": int(len(g))})
    return pd.DataFrame(rows, columns=["fold", "metric", "n"])


def judge_strict(d) -> dict:
    """厳しめの判定（実験133 と同じ。research/exp/e133_train_years.judge_strict）。"""
    from e133_train_years import judge_strict as J

    return J(np.asarray(d, dtype=float))


def group_verdict(passes: dict, members) -> dict:
    n = sum(1 for m in members if passes.get(m))
    have = sum(1 for m in members if m in passes)
    return {"pass": n, "have": have, "better": bool(have == len(members) and n >= 2)}


def evaluate(model: str, oofs: dict) -> pd.DataFrame:
    """腕ごと・ずらしごとに種のスコアを平均し、窓ごとの物差しを並べる（窓の鍵は (ずらし, 窓)）。"""
    from e25_auc_noise import average

    out = None
    for arm in ARMS + (DIAG,):
        rows = []
        for sh in SHIFTS:
            parts = oofs.get((arm, sh))
            if not parts:
                continue
            w = window_metric(model, average(parts))
            w["shift"] = sh
            rows.append(w)
        if not rows:
            continue
        w = pd.concat(rows, ignore_index=True).rename(columns={"metric": arm, "n": f"n_{arm}"})
        out = w if out is None else out.merge(w, on=["shift", "fold"], how="outer")
    return out if out is not None else pd.DataFrame()


# --------------------------------------------------------------------------- #
# 学習の回
# --------------------------------------------------------------------------- #
def train(args) -> int:
    if not os.path.exists(cpath("prep.json")):
        raise SystemExit("準備が済んでいない（先に args=\"--stage prep\" と archive=convert で回す）")
    with open(cpath("prep.json"), encoding="utf-8") as fh:
        prep = json.load(fh)
    with open(cpath("params.json"), encoding="utf-8") as fh:
        params = json.load(fh)
    cols = columns()
    if F.signature(cols) != prep["features_sig"]:
        raise SystemExit("列の指紋が準備の回と違う")
    a_start = pd.Timestamp(prep["a_start"])
    models = [m for m in args.models.split(",") if m]
    bad = [m for m in models if m not in MODELS]
    if bad:
        raise SystemExit(f"知らないモデル: {bad}")
    seeds = [int(s) for s in args.seeds.split(",") if s]
    log(f"準備の回: 足した学習データ {prep['ext']['rows']:,}行（{prep['ext']['from']}〜）/ 足す前 {prep['base']['rows']:,}行"
        f"（{prep['base']['from']}〜）/ A の始まり {prep['a_start']} / 列 {prep['cols']}")
    summary = {"prep": {k: prep[k] for k in ("a_start", "ext", "base", "cols")}, "models": {}, "groups": {}}
    state = {"done_all": True, "cost": {}}

    def setup(model: str):
        ext = model_frame(model, "ext")
        base = model_frame(model, "base")
        _FOLD_DATES["ext"] = ext["Date"]
        p = plan_model(model, ext, base, a_start, SHIFTS)
        fp = {"ext": sha([params[model], frame_key(ext), prep["features_sig"]]),
              "base": sha([params[model], frame_key(base), prep["features_sig"]])}
        return ext, base, p, fp

    def units(model: str, arms, ext, base, p, fp) -> dict:
        """腕ごと・ずらしごとの out-of-fold（種の数ぶん）。置いてあれば読み、無ければ時間の許す分だけ計算して置く。"""
        mcols = ranker_cols(model, cols)
        oofs: dict = {}
        for arm in arms:
            frame = base if arm == DIAG else ext
            for sh in SHIFTS:
                for sd in seeds:
                    f = cpath(unit_name(model, arm, sh, sd, fp["base" if arm == DIAG else "ext"]))
                    if os.path.exists(f):
                        oofs.setdefault((arm, sh), []).append(pd.read_parquet(f))
                        continue
                    est = state["cost"].get(model, DEFAULT_COST.get(model, 5.0))
                    if args.dry or elapsed_min() + est > args.budget:
                        state["done_all"] = False
                        continue
                    t0 = time.time()
                    o = run_unit(model, arm, sh, sd, frame, mcols, params[model], p, a_start)
                    o.to_parquet(f, index=False)
                    oofs.setdefault((arm, sh), []).append(o)
                    dt_min = (time.time() - t0) / 60.0
                    state["cost"][model] = max(state["cost"].get(model, 0.0), dt_min)
                    log(f"  {model} {arm} ずらし{sh} 種{sd}: {o['fold'].nunique() if len(o) else 0}窓・{len(o):,}行 / "
                        f"{dt_min:.1f}分")
        return oofs

    # 1巡目: 判定に使う A・B を全モデルぶん先に（時間切れでも、判定のそろうモデルを増やす）
    for model in models:
        ext, base, p, fp = setup(model)
        pu = p[p["use"]]
        print(f"\n■ {model}: 使う窓 {len(pu)}（ずらし {'/'.join(map(str, SHIFTS))}か月。テスト {MIN_TEST_ROWS}行・A の学習 "
              f"{MIN_TRAIN_ROWS}行以上）・学習の行の平均 A {pu['n_A'].mean():,.0f} / B {pu['n_B'].mean():,.0f} / "
              f"A0 {pu['n_A0'].mean():,.0f}・テストの行の平均 {pu['n_test'].mean():,.0f}（A0 {pu['n_test_A0'].mean():,.0f}）")
        if args.dry:
            for _, r in pu.iterrows():
                print(f"    ずらし{r['shift']} 窓{r['fold']}: 学習〜{r['train_end']}・テスト {r['test_start']}〜{r['test_end']} "
                      f"{r['n_test']:,}行 / 学習 A {r['n_A']:,}・B {r['n_B']:,}・A0 {r['n_A0']:,}")
            continue
        units(model, ARMS, ext, base, p, fp)
        summary["models"][model] = {"windows": int(len(pu)),
                                    "train_rows_mean": {a: float(pu[f"n_{a}"].mean()) for a in ("A", "B", "A0")}}
    if args.dry:
        return 0
    # 2巡目: 診断（A0）を足して、モデルごとに測って判定する
    print("\n■ モデルごとの結果（判定は A と B。A0 は診断）")
    for model in models:
        ext, base, p, fp = setup(model)
        oofs = units(model, ARMS + (DIAG,), ext, base, p, fp)
        rec = summary["models"][model]
        complete = all(len(oofs.get((arm, sh), [])) == len(seeds) for arm in ARMS for sh in SHIFTS)
        diag_complete = all(len(oofs.get((DIAG, sh), [])) == len(seeds) for sh in SHIFTS)
        rec.update({"complete": bool(complete), "diag_complete": bool(diag_complete)})
        if not complete:
            state["done_all"] = False
            n_have = sum(len(v) for k, v in oofs.items() if k[0] in ARMS)
            print(f"  {model}: まだそろっていない（A・B の組 {n_have}/{len(ARMS) * len(SHIFTS) * len(seeds)}）")
            continue
        w = evaluate(model, oofs)
        ab = w.dropna(subset=["A", "B"])
        j = judge_strict((ab["B"] - ab["A"]).to_numpy())
        rec.update({"A": float(ab["A"].mean()), "B": float(ab["B"].mean()), "judge": j})
        met = "NDCG@5" if model in RANKERS else "PR-AUC"
        print(f"  {model}: 窓 {len(ab)}・{met} A {rec['A']:.4f} / B {rec['B']:.4f} / B−A {j['mean']:+.4f}（SE {j['se']:.4f}）"
              f"{'○' if j['positive'] else '×'} / B が上の窓 {j['wins']}/{j['n']}（{j['need']} 以上）"
              f"{'○' if j['majority'] else '×'} / 2SE {2 * j['se']:.4f} を{'超える ○' if j['beyond_2se'] else '超えない ×'}"
              f" → {'良くなる' if j['pass'] else '良くなるとは言えない'}")
        if diag_complete and DIAG in w.columns:
            aa = w.dropna(subset=["A", DIAG])
            dd = (aa["A"] - aa[DIAG]).to_numpy()
            rec["diag"] = {"n": int(len(dd)), "mean": float(dd.mean()) if len(dd) else None,
                           "se": float(dd.std(ddof=1) / np.sqrt(len(dd))) if len(dd) > 1 else None,
                           "wins": int((dd > 0).sum())}
            if len(dd) > 1:
                print(f"    診断（判定に使わない）: A − A0（履歴が長くなったことによる列の変化）{rec['diag']['mean']:+.4f}"
                      f"（SE {rec['diag']['se']:.4f}・A が上の窓 {rec['diag']['wins']}/{rec['diag']['n']}）")
        else:
            state["done_all"] = False
        w.to_csv(cpath(f"windows_{model}.csv"), index=False)
    done_all = state["done_all"]
    passes = {m: r["judge"]["pass"] for m, r in summary["models"].items() if "judge" in r}
    print("\n■ 判定（§120。回す前に決めた）")
    for g, members in GROUPS.items():
        v = group_verdict(passes, members)
        summary["groups"][g] = v
        if v["have"] == len(members):
            print(f"  {g}: 3本のうち {v['pass']}本が「良くなる」 → 組として"
                  f"{'「良くなる」' if v['better'] else '「良くなる」とは言えない'}")
        else:
            print(f"  {g}: まだそろっていない（{v['have']}/{len(members)}本）")
    for m in RANKERS:
        if m in passes:
            print(f"  {m}: {'良くなる' if passes[m] else '良くなるとは言えない'}")
    summary["complete"] = bool(done_all)
    summary["minutes"] = round(elapsed_min(), 1)
    with open(cpath("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    log("すべてそろった" if done_all else f"時間切れで止めた（{elapsed_min():.0f}分）。もう一度 args=\"--stage train\" で続きから")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験146: 保管した昔のデータを学習に足すと良くなるか")
    ap.add_argument("--stage", choices=("prep", "train"), required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budget", type=float, default=BUDGET_MIN, help="新しい計算を始めてよい時間（分）")
    ap.add_argument("--dry", action="store_true", help="窓と行数だけ出す（学習しない）")
    ap.add_argument("--force", action="store_true", help="準備をやり直す")
    args = ap.parse_args(argv)
    return prepare(args) if args.stage == "prep" else train(args)


if __name__ == "__main__":
    sys.exit(main())
