#!/usr/bin/env python3
"""
実験146 の付け足し: 昔のデータ（2008年〜）を足す前と後で、特徴量の分布がどう変わるか（運用者の依頼 2026-12-12。
docs/MODEL_ADOPTION_RULES.md §120-1）。

  足す前       = 今の本番の学習データ（data-raw だけで作ったもの。2018-04-03〜）
  足した後     = 足した学習データの全部（2009年〜）
  足した期間   = 足した学習データのうち、足す前の最初の日より前の行（2009年〜2018-03）

連続値の列: 組ごとの基本統計量（件数・欠測率・平均・標準偏差・最小・1/5/25/50/75/95/99%点・最大・0の割合）と、共通の区切りの
            ヒストグラム（割合。区切りは足す前と足した後を合わせた 0.5〜99.5% 点の間を40等分。外側は両端に数える）
カテゴリの列（業種・市場区分・規模区分の4列）と、値の種類が12以下の整数の列: カーディナリティと各値の割合
欠測: 列ごとの欠測率を4つの帯（ほぼ null ≥99% / 多く欠ける 50〜99% / 一部欠ける 1〜50% / ほぼ埋まる <1%）に数える。年ごとの
      欠測率（列ごと・大区分ごと）
ずれの目安: 足す前と足した期間・足した後の PSI（ヒストグラムの区切り・カテゴリで）と KS
足す前の最初の日以降で、足す前と足した後の同じ（銘柄・日）の値が違う行の割合（履歴が長くなったことで変わる列）

出力は集計だけの JSON（銘柄・日ごとの値は入れない）。学習データは非公開の下書き（Release e146-work）から手元に落としたものを読む。
J-Quants のデータから作った集計なので、出力はリポジトリ・ログ・公開の成果物に置かない。

  python3 research/exp/e146_feature_dist.py --base DATASET_BASE --ext DATASET_EXT --out dist.json [--master DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
sys.path.insert(0, RESEARCH)
import features as F  # noqa: E402
import feature_dict as FD  # noqa: E402

BASE_PRESET = "all_plus_prog_listing_vol_book_shape_dd_recent_tx_financial"
CATEGORICAL = tuple(F.GROUPS["sector"])
GROUPS = ("before", "added", "after")
GROUP_JA = {"before": "足す前（今の本番）", "added": "足した期間", "after": "足した後（全部）"}
N_BINS = 40
DISCRETE_MAX = 12
#: 欠測の帯（下限を含む）。名前と下限・上限
BANDS = (("null", "ほぼ null（99% 以上が欠測）", 0.99, 1.01), ("most", "多く欠ける（50〜99%）", 0.5, 0.99),
         ("some", "一部欠ける（1〜50%）", 0.01, 0.5), ("filled", "ほぼ埋まる（欠測 1% 未満）", 0.0, 0.01))
QS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
EPS = 1e-4


def band_of(rate: float) -> str:
    for key, _, lo, hi in BANDS:
        if lo <= rate < hi:
            return key
    return "filled"


def kinds(union: pd.DataFrame, cols) -> dict:
    """列の種類: cat（業種・市場区分・規模区分）・disc（値が12種類以下の整数）・cont（そのほか）。"""
    out = {}
    for c in cols:
        if c in CATEGORICAL:
            out[c] = "cat"
            continue
        v = pd.to_numeric(union[c], errors="coerce").dropna().to_numpy(dtype=float)
        u = np.unique(v)
        out[c] = "disc" if (0 < len(u) <= DISCRETE_MAX and np.all(np.equal(np.round(u), u))) else "cont"
    return out


def cont_stats(x: np.ndarray) -> dict:
    n = int(len(x))
    v = x[~np.isnan(x)]
    out = {"rows": n, "n": int(len(v)), "missing": (1.0 - len(v) / n) if n else None}
    if not len(v):
        return out
    q = np.quantile(v, QS)
    out.update({"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "min": float(v.min()), "max": float(v.max()), "zero": float((v == 0).mean())})
    for p, val in zip(QS, q):
        out[f"q{int(round(p * 100)):02d}"] = float(val)
    return out


def edges_for(*arrays) -> np.ndarray:
    """共通の区切り: 合わせた値の 0.5〜99.5% 点の間を N_BINS 等分（幅が0なら1つの区切り）。"""
    pooled = np.concatenate([a[~np.isnan(a)] for a in arrays if len(a)]) if arrays else np.array([])
    if not len(pooled):
        return np.array([])
    lo, hi = np.quantile(pooled, [0.005, 0.995])
    if not hi > lo:
        lo, hi = float(pooled.min()), float(pooled.max())
    if not hi > lo:
        return np.array([lo - 0.5, lo + 0.5])
    return np.linspace(lo, hi, N_BINS + 1)


def hist(x: np.ndarray, edges: np.ndarray) -> dict:
    """区切りごとの割合（非欠測の行に対して）と、区切りの外（下・上）の割合。"""
    v = x[~np.isnan(x)]
    if not len(v) or not len(edges):
        return {"p": [], "under": 0.0, "over": 0.0}
    inside = v[(v >= edges[0]) & (v <= edges[-1])]
    cnt, _ = np.histogram(inside, bins=edges)
    n = len(v)
    return {"p": [round(float(c) / n, 6) for c in cnt], "under": float((v < edges[0]).sum() / n),
            "over": float((v > edges[-1]).sum() / n)}


def psi(p, q) -> float:
    """Population Stability Index（p が基準）。0 の区切りは EPS にそろえる。"""
    p = np.maximum(np.asarray(p, dtype=float), EPS)
    q = np.maximum(np.asarray(q, dtype=float), EPS)
    return float(np.sum((q - p) * np.log(q / p)))


def hist_psi(a: dict, b: dict) -> float:
    if not a["p"] or not b["p"]:
        return float("nan")
    return psi([a["under"]] + a["p"] + [a["over"]], [b["under"]] + b["p"] + [b["over"]])


def ks(a: np.ndarray, b: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if not len(a) or not len(b):
        return float("nan")
    from scipy.stats import ks_2samp

    return float(ks_2samp(a, b).statistic)


def cat_shares(x: pd.Series) -> dict:
    """値ごとの割合（非欠測の行に対して）・カーディナリティ・欠測率。"""
    n = int(len(x))
    v = x.dropna()
    vc = v.value_counts()
    return {"rows": n, "n": int(len(v)), "missing": (1.0 - len(v) / n) if n else None, "card": int(len(vc)),
            "shares": {_key(k): round(float(c) / len(v), 6) for k, c in vc.items()} if len(v) else {}}


def _key(v) -> str:
    f = float(v)
    return str(int(f)) if f == int(f) else repr(f)


def cat_psi(a: dict, b: dict) -> float:
    keys = sorted(set(a["shares"]) | set(b["shares"]))
    if not keys or not a["shares"] or not b["shares"]:
        return float("nan")
    return psi([a["shares"].get(k, 0.0) for k in keys], [b["shares"].get(k, 0.0) for k in keys])


def category_labels(master_dir: str, cat_values: dict) -> dict:
    """
    カテゴリの値の名前（業種・市場区分は銘柄一覧の名前の列から。規模区分は build_dataset.encode_category と同じく、文字列の
    値を辞書順に並べた番号なので、銘柄一覧の値の数と学習データの値の数が同じときだけ名前を付ける）。
    """
    out = {c: {} for c in CATEGORICAL}
    paths = sorted(glob.glob(os.path.join(master_dir, "master_hist_*.parquet"))) if master_dir else []
    if not paths:
        return out
    cols = ["S33", "S33Nm", "S17", "S17Nm", "Mkt", "MktNm", "ScaleCat"]
    m = pd.concat([pd.read_parquet(p, columns=cols) for p in paths], ignore_index=True)
    for code_col, name_col, key in (("S33", "S33Nm", "s33_code"), ("S17", "S17Nm", "s17_code"),
                                    ("Mkt", "MktNm", "mkt_code")):
        x = m[[code_col, name_col]].dropna().drop_duplicates()
        x = x.assign(k=pd.to_numeric(x[code_col], errors="coerce")).dropna(subset=["k"])
        for k, nm in x.groupby("k")[name_col].agg(lambda s: s.iloc[-1]).items():
            out[key][_key(k)] = str(nm)
    vals = sorted(str(v) for v in m["ScaleCat"].dropna().unique())
    if len(vals) == len(cat_values.get("scalecat_code", ())):
        out["scalecat_code"] = {str(i): v for i, v in enumerate(vals)}
    return out


def diff_share(base: pd.DataFrame, ext: pd.DataFrame, cols, a_start: pd.Timestamp) -> tuple:
    """足す前の最初の日以降で、同じ（銘柄・日）の行の値が足す前と足した後で違う行の割合（列ごと）と、突き合わせた行数。"""
    b = base[base["Date"] >= a_start].set_index(["Code", "Date"])
    e = ext[ext["Date"] >= a_start].set_index(["Code", "Date"])
    idx = b.index.intersection(e.index)
    b = b.loc[idx]
    e = e.loc[idx]
    out = {}
    for c in cols:
        x = pd.to_numeric(b[c], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(e[c], errors="coerce").to_numpy(dtype=float)
        both_na = np.isnan(x) & np.isnan(y)
        with np.errstate(invalid="ignore"):
            same = both_na | (x == y) | (np.abs(x - y) <= 1e-9 * np.maximum(np.abs(x), np.abs(y)))
        out[c] = float(1.0 - same.mean()) if len(x) else 0.0
    return out, int(len(idx))


def macro_of(cols) -> dict:
    """列 -> 大区分の名前（feature_dict.MACRO。中区分は features.GROUPS）。"""
    mid = {}
    for g, cs in F.GROUPS.items():
        for c in cs:
            mid.setdefault(c, g)
    macro = {}
    for name, groups, _ in FD.MACRO:
        for g in groups:
            macro[g] = name
    return {c: macro.get(mid.get(c, ""), "その他") for c in cols}


def load(path: str) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["Date"] = pd.to_datetime(d["Date"])
    d["Code"] = d["Code"].astype(str)
    return d


def summarize(base: pd.DataFrame, ext: pd.DataFrame, cols, a_start: pd.Timestamp, master_dir: str = "") -> dict:
    added = ext[ext["Date"] < a_start]
    frames = {"before": base, "added": added, "after": ext}
    kind = kinds(pd.concat([base[cols], ext[cols]], ignore_index=True), cols)
    macro = macro_of(cols)
    years = sorted(int(y) for y in ext["Date"].dt.year.unique())
    ext_year = ext["Date"].dt.year
    diff, n_matched = diff_share(base, ext, cols, a_start)
    feats = []
    cat_values = {}
    for c in cols:
        rec = {"col": c, "ja": FD.name_ja(c), "macro": macro[c], "kind": kind[c], "recent_diff": round(diff[c], 6)}
        arrays = {g: pd.to_numeric(f[c], errors="coerce").to_numpy(dtype=float) for g, f in frames.items()}
        rec["missing"] = {g: round(float(np.isnan(a).mean()), 6) if len(a) else None for g, a in arrays.items()}
        rec["band"] = {g: band_of(v) for g, v in rec["missing"].items() if v is not None}
        miss_y = pd.Series(np.isnan(arrays["after"])).groupby(ext_year.to_numpy()).mean()
        rec["miss_by_year"] = [round(float(miss_y.get(y, np.nan)), 4) for y in years]
        if kind[c] == "cont":
            edges = edges_for(arrays["before"], arrays["after"])
            rec["edges"] = [float(x) for x in edges]
            rec["stats"] = {g: cont_stats(a) for g, a in arrays.items()}
            rec["hist"] = {g: hist(a, edges) for g, a in arrays.items()}
            rec["psi"] = {g: _r(hist_psi(rec["hist"]["before"], rec["hist"][g])) for g in ("added", "after")}
            rec["ks"] = {g: _r(ks(arrays["before"], arrays[g])) for g in ("added", "after")}
        else:
            rec["cats"] = {g: cat_shares(pd.Series(a)) for g, a in arrays.items()}
            rec["psi"] = {g: _r(cat_psi(rec["cats"]["before"], rec["cats"][g])) for g in ("added", "after")}
            cat_values[c] = sorted(set().union(*[set(rec["cats"][g]["shares"]) for g in GROUPS]))
        feats.append(rec)
    labels = category_labels(master_dir, cat_values)
    for rec in feats:
        if rec["col"] in labels and labels[rec["col"]]:
            rec["labels"] = labels[rec["col"]]
    # 欠測の帯の数（組ごと）と、足す前 → 足した期間 の帯の移り
    band_counts = {g: {k: sum(1 for r in feats if r["band"].get(g) == k) for k, *_ in BANDS} for g in GROUPS}
    cross = {}
    for r in feats:
        key = f"{r['band'].get('before')}>{r['band'].get('added')}"
        cross[key] = cross.get(key, 0) + 1
    # 大区分ごとの年別の欠測率（列の平均）
    macros = []
    for name in dict.fromkeys(macro[c] for c in cols):
        members = [r for r in feats if r["macro"] == name]
        m = np.array([r["miss_by_year"] for r in members], dtype=float)
        macros.append({"name": name, "cols": len(members),
                       "miss_by_year": [round(float(v), 4) for v in np.nanmean(m, axis=0)],
                       "missing": {g: round(float(np.mean([r["missing"][g] for r in members])), 4) for g in GROUPS}})
    meta = {"a_start": str(a_start.date()), "years": years, "features": len(cols),
            "kinds": {k: sum(1 for r in feats if r["kind"] == k) for k in ("cont", "disc", "cat")},
            "groups": {g: {"label": GROUP_JA[g], "rows": int(len(f)),
                           "from": str(f["Date"].min().date()) if len(f) else None,
                           "to": str(f["Date"].max().date()) if len(f) else None,
                           "codes": int(f["Code"].nunique())} for g, f in frames.items()},
            "rows_by_year": {str(y): int((ext_year == y).sum()) for y in years},
            "base_rows_by_year": {str(y): int(n) for y, n in base["Date"].dt.year.value_counts().sort_index().items()},
            "matched_recent_rows": n_matched,
            "bands": [{"key": k, "label": lab} for k, lab, *_ in BANDS],
            "band_counts": band_counts, "band_cross": cross, "n_bins": N_BINS}
    return {"meta": meta, "macros": macros, "features": feats}


def _r(v: float):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 6)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="昔のデータを足す前と後の特徴量の分布（実験146 の付け足し）")
    ap.add_argument("--base", required=True, help="足す前の学習データ（parquet）")
    ap.add_argument("--ext", required=True, help="足した学習データ（parquet）")
    ap.add_argument("--out", required=True, help="集計の JSON の書き先（リポジトリの外に置く）")
    ap.add_argument("--master", default="", help="カテゴリの名前に使う銘柄一覧（master_hist_*.parquet の置き場。省略可）")
    ap.add_argument("--a-start", default="", help="足す前の最初の日（省略すると足す前の学習データの最初の日）")
    args = ap.parse_args(argv)
    t0 = time.time()
    base = load(args.base)
    ext = load(args.ext)
    cols = [c for c in F.columns(BASE_PRESET) if c in base.columns and c in ext.columns]
    a_start = pd.Timestamp(args.a_start) if args.a_start else pd.Timestamp(base["Date"].min())
    out = summarize(base, ext, cols, a_start, args.master)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))
    m = out["meta"]
    print(f"列 {m['features']}（連続 {m['kinds']['cont']}・離散 {m['kinds']['disc']}・カテゴリ {m['kinds']['cat']}）/ 足す前 "
          f"{m['groups']['before']['rows']:,}行・足した期間 {m['groups']['added']['rows']:,}行・足した後 "
          f"{m['groups']['after']['rows']:,}行 / {time.time() - t0:.0f}秒")
    for g in GROUPS:
        print(f"  {GROUP_JA[g]}: " + " / ".join(f"{lab.split('（')[0]} {m['band_counts'][g][k]}"
                                                for k, lab, *_ in BANDS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
