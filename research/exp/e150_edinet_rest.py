#!/usr/bin/env python3
"""
実験150: EDINET の core+mcap（47列）を、本番の取り込みの遅れに合わせて（提出日の125日後から）本番の373列に足したとき、
8本（+10% の木3本・+15% の木3本・ltr・ltr5）が下がらないか（docs/MODEL_ADOPTION_RULES.md §124）。検証だけ。本番は変えない。

経緯: 実験68 の確かめ直し（§29。2026-12-13）で、core+mcap を足すと +10% の木3本のうち2本（lgbm・cat）が、全行と EDINET の
年次の値が付いた行の両方で §7 を満たした（年次の値は提出日の翌日から使う作り）。運用者の選択（2026-12-13）「本番入りの計画を
出す（推奨）」「比較と鮮度の直しを並べて（推奨）」。本番は8本とも同じ列の組（features.DEFAULT_PRESET）で学ぶ。
本番の取り込み（EDINET DB の無料枠。月850社・1日85社・古い順に約4か月ごとに取り直す）では、新しい有価証券報告書の値が
本番で使えるのは提出のおよそ1週間〜4か月後なので、運用者の選択「学習を本番の遅れに合わせる」「固定で約4か月遅らせる
（推奨）」で、学習でも予測でも提出日の125日後から使う作り（edinet_features.annual_panel の lag_days）にする。
続けて「遅らせた作りで8本まとめて（推奨）」: 翌日から使う作りでは回さず、この作りで8本を比べる。

腕（行・ラベル・窓・パラメータは同じ。列だけが違う）
  A  今の本番の列（373列。この回の Build dataset の学習データ）
  C  373列 + core+mcap 47列（research/edinet_features.py。年次の値は提出日の ED_LAG_DAYS 日後から使う。時価総額との
     組み合わせ7列は学習データの market_cap と組む）
  P  対照: C の47列の値を、同じ日付の行どうしで入れ替えたもの（列ごと。実験68 と同じ e44_shortsale.permuted。種 PERM_SEED）
パラメータは回した時点の本番（実験146 の production_params。373列で探索したもの）をどの腕にも使う（探索し直さない）。
モデル・窓・種・物差しは実験146・147 と同じ（36/6/6か月の窓を A の日付で作って 0/2/4か月ずらす。種 42・7・123 の平均。
分類は PR-AUC、ランキングは NDCG@5）。

**先に決めた判定（2026-12-13。運用者の選択「下がらないかで判定（推奨）」「全行で判定・付いた行は参考（推奨）」「遅らせた
作りで8本まとめて（推奨）」）**: 全行の窓で、窓ごとの差 D = C − A の平均を SE で割った z を出す。
  +10% の木3本: z > −2 のモデルが3本のうち2本以上
  +15% の木3本: z > −2 のモデルが3本のうち2本以上
  ltr・ltr5: それぞれ z > −2
をすべて満たせば「下がらない」→ 8本とも420列（遅らせた作り）にする案を出す。満たさないモデルがあれば、そのモデルを373列に
残す作りを考える。§7（平均 C−A > 0・対照 P−A を上回る・C が上の窓が過半）は全モデルで参考に並べる（+10% の木3本が
遅らせても良くなるかの目安）。EDINET の年次の値が付いた行だけで採点した結果も参考。本番に入れるかは運用者が決める。

段取り（Run Experiment。置き場は research/_data/oof/e150/。actions/cache で次の回に引き継ぐ）
  exp=e150_edinet_rest.py args="--stage all"     準備（腕の学習データ・ランキングの表）と学習を1回で
  窓と行数だけ: args="--stage all --dry"
  時間切れで止まったら同じ args でもう1回（済んだ組は読み直す）

ログには件数・割合・日付・精度だけを出す（銘柄・財務の値は出さない）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
sys.path.insert(0, RESEARCH)
sys.path.insert(0, HERE)
import e146_old_data as E146  # noqa: E402
import edinet_features as EDF  # noqa: E402
import features as F  # noqa: E402
import lab  # noqa: E402
import label_specs as LS  # noqa: E402
import ltr  # noqa: E402
import ltr5  # noqa: E402
from e44_shortsale import permuted  # noqa: E402

TAG = "e150"
DATA_DIR = lab.DATA_DIR
CACHE = os.path.join(DATA_DIR, "oof", TAG)
BASE_DATASET = os.path.join(DATA_DIR, "dataset.parquet")
ED_SET = "core+mcap"
N_ED = 47
PERM_SEED = 20261213
ARMS = ("A", "C", "P")
SRC = {"A": "a", "C": "c", "P": "p"}
K10 = ("lgbm", "xgb", "cat")
K15 = ("lgbm_k15", "xgb_k15", "cat_k15")
RANKERS = ("ltr", "ltr5")
MODELS = K10 + K15 + RANKERS
#: 年次の値を提出日の何日後から使うか（本番の取り込みで各社を取り直す間隔 約4か月 + EDINET DB に載るまでの数日）
ED_LAG_DAYS = 125
SEEDS = E146.SEEDS
SHIFTS = E146.SHIFTS
MIN_TEST_ROWS = E146.MIN_TEST_ROWS
MIN_TRAIN_ROWS = E146.MIN_TRAIN_ROWS
#: 先に決めた線: z = 平均(C−A) / SE がこれより上なら「下がっているとは言えない」
Z_LINE = -2.0
BUDGET_MIN = 270.0
DEFAULT_COST = E146.DEFAULT_COST
COV = "_ed_cov"
T0 = time.time()

log = E146.log
sha = E146.sha
frame_key = E146.frame_key


def cpath(name: str) -> str:
    return os.path.join(CACHE, name)


def elapsed_min() -> float:
    return (time.time() - T0) / 60.0


def ed_columns() -> list:
    """足す列（core 40列 + mcap 7列。research/edinet_features.py の定義順）。"""
    cols = list(EDF.columns("core")) + list(EDF.columns("mcap"))
    if len(cols) != N_ED or len(set(cols)) != N_ED:
        raise SystemExit(f"core+mcap の列が {len(cols)}（重なりを除くと {len(set(cols))}）で、{N_ED} ではない")
    return cols


def arm_cols(arm: str, base: list, ed: list) -> list:
    return list(base) if arm == "A" else list(base) + list(ed)


# --------------------------------------------------------------------------- #
# 準備: 腕の学習データを作って確かめる（値は出さない）
# --------------------------------------------------------------------------- #
def same_values(xa: pd.Series, xb: pd.Series) -> np.ndarray:
    a = pd.to_numeric(xa, errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(xb, errors="coerce").to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        return (np.isnan(a) & np.isnan(b)) | (a == b)


def check_arms(a: pd.DataFrame, c: pd.DataFrame, p: pd.DataFrame, base: list, ed: list) -> dict:
    """
    腕の学習データの確かめ（列方向・行方向・銘柄間）。どれかが外れたら止める。
      - 行（日付, 銘柄）と順番・label が3つとも同じ。(日付, 銘柄) の重なりが無い
      - 373列の値が3つとも同じ（C・P は47列を足しただけ）。A に47列が無い
      - P の47列は、日付ごとに C の値の並べ替え（日付ごとの値の集まり・欠測の数が列ごとに同じ）
    返すのは件数だけ。
    """
    key = ["Date", "Code"]
    for name, d in (("A", a), ("C", c), ("P", p)):
        n = int(d.duplicated(key).sum())
        if n:
            raise SystemExit(f"{name}: (日付, 銘柄) が {n} 行重なる")
    for name, d in (("C", c), ("P", p)):
        if len(d) != len(a) or not (d[key].reset_index(drop=True).equals(a[key].reset_index(drop=True))):
            raise SystemExit(f"{name}: 行（日付, 銘柄）か順番が A と違う")
        if not same_values(d["label"], a["label"]).all():
            raise SystemExit(f"{name}: label が A と違う")
        miss = [x for x in base + ed if x not in d.columns]
        if miss:
            raise SystemExit(f"{name}: 列が足りない {miss[:5]}")
        bad = [x for x in base if not same_values(d[x], a[x]).all()]
        if bad:
            raise SystemExit(f"{name}: 373列のうち {len(bad)} 列の値が A と違う（{bad[:5]}）")
    if any(x in a.columns for x in ed):
        raise SystemExit("A に足す列（ed_*）が入っている")
    moved, rows_moved = 0, np.zeros(len(c), dtype=bool)
    for x in ed:
        vc = pd.to_numeric(c[x], errors="coerce")
        vp = pd.to_numeric(p[x], errors="coerce")
        g = pd.DataFrame({"Date": c["Date"].to_numpy(), "c": vc.to_numpy(), "p": vp.to_numpy()})
        # 日付の順・日付の中は値の順に並べると、日付ごとの値の集まりが同じなら同じ並びになる（欠測は日付の中の最後）
        sc = g.sort_values(["Date", "c"], kind="mergesort", na_position="last")["c"].to_numpy()
        sp = g.sort_values(["Date", "p"], kind="mergesort", na_position="last")["p"].to_numpy()
        if not np.array_equal(sc, sp, equal_nan=True):
            raise SystemExit(f"P の {x} が、日付ごとに C の値の並べ替えになっていない")
        diff = ~same_values(vc, vp)
        moved += int(diff.any())
        rows_moved |= diff
    return {"rows": int(len(a)), "base_cols": len(base), "ed_cols": len(ed), "p_cols_moved": int(moved),
            "p_rows_moved": int(rows_moved.sum())}


def coverage(c: pd.DataFrame, ed: list, cov: np.ndarray) -> dict:
    """y0 の付き方（年別）と47列の充足（付いた行の中で）。件数と割合だけ。"""
    y = c["Date"].dt.year
    filled = [float(pd.to_numeric(c.loc[cov, x], errors="coerce").notna().mean()) if cov.any() else 0.0 for x in ed]
    return {"rows": int(len(c)), "covered": int(cov.sum()), "covered_pct": round(float(cov.mean()) * 100, 1),
            "covered_codes": int(c.loc[cov, "Code"].nunique()),
            "by_year": {str(k): [int((y == k).sum()), int((cov & (y == k).to_numpy()).sum())] for k in sorted(y.unique())},
            "filled_in_covered": {"min": round(min(filled) * 100, 1) if filled else 0.0,
                                  "median": round(float(np.median(filled)) * 100, 1) if filled else 0.0,
                                  "max": round(max(filled) * 100, 1) if filled else 0.0}}


def rank_frames(dataset: str, data_dir: str, cols: list, tag: str) -> dict:
    """ltr の R20 と ltr5 の組の行（実験147 の rank_frames と同じ作り。置き場だけ e150）。"""
    daily = ltr.load_frame(dataset, data_dir, cols)
    daily[["Code", "Date", ltr.R20]].to_parquet(cpath(f"r20_{tag}.parquet"), index=False, compression="zstd")
    n_r20 = int(daily[ltr.R20].notna().sum())
    del daily
    pool, _, _, info = ltr5.load_pool(dataset, data_dir, cols)
    keep = (["Code", "Date", "cand_date", "r5_days"] + list(ltr5.MOVE_COLS)
            + [ltr5.R20, ltr5.RET, ltr5.HIT, "label"] + [c for c in cols if c not in ltr5.MOVE_COLS])
    pool[list(dict.fromkeys(keep))].to_parquet(cpath(f"pool_{tag}.parquet"), index=False, compression="zstd")
    dup = int(pool.duplicated(["Date", "Code"]).sum())
    out = {"r20_rows": n_r20, "pool_rows": int(info["rows"]), "pool_days": int(info["days"]), "pool_dup_keys": dup,
           "pool_key": frame_key(pool), "check_cols": info["check_cols"], "check_same_day": info["check_same_day"]}
    print(f"  ランキングの表（{tag}）: R20 がある行 {n_r20:,} / 組の行 {out['pool_rows']:,}・判断日 {out['pool_days']:,}日"
          f"・(日付, 銘柄) の重なり {dup} / 値動きの列の計算し直し {info['check_cols']['same']}/{info['check_cols']['rows']} 行"
          f"が同じ / 判断日の候補の R20 が日次と合わない行 {info['check_same_day']['mismatch']}")
    if dup:
        raise SystemExit(f"{tag}: ltr5 の組の行で (日付, 銘柄) が重なる")
    return out


def lag_compare(a: pd.DataFrame, fin: pd.DataFrame, fy_lag: pd.Series) -> dict:
    """遅らせた作りの y0 の年度を、提出日の翌日から使う作りと行ごとに比べる（件数だけ）。新しい年度になる行は 0 のはず。"""
    fy1 = EDF.attach(a[["Date", "Code", "market_cap"]], EDF.feature_frame(EDF.annual_panel(fin, lag_days=1)))["ed_fiscal_year"]
    x, y = fy1.to_numpy(dtype=float), np.asarray(fy_lag, dtype=float)
    both = ~np.isnan(x) & ~np.isnan(y)
    return {"older": int((both & (y < x)).sum()), "newer": int((both & (y > x)).sum()),
            "lost": int((~np.isnan(x) & np.isnan(y)).sum()), "gained": int((np.isnan(x) & ~np.isnan(y)).sum())}


def prepare(args) -> int:
    os.makedirs(CACHE, exist_ok=True)
    if os.path.exists(cpath("prep.json")) and not args.force:
        log(f"準備はもう済んでいる（{os.path.relpath(cpath('prep.json'), RESEARCH)}）。やり直すなら --force")
        return 0
    if not os.path.exists(BASE_DATASET):
        raise SystemExit(f"今の学習データが無い: {BASE_DATASET}（Run Experiment の Build dataset の後で回す）")
    if not os.path.exists(EDF.FIN):
        raise SystemExit(f"{EDF.FIN} が無い（fetch-edinetdb.yml の成果物。Release data-raw の edinet_*）")
    base = E146.columns()
    ed = ed_columns()
    params = E146.production_params(base)
    log(f"本番のパラメータ: {', '.join(m for m in sorted(params) if m in MODELS)} / 列 {len(base)}（{F.signature(base)}）"
        f" / 足す列 {ED_SET} {len(ed)}")
    a = E146.load_dataset(BASE_DATASET)
    lab_a = E146.check_label(a, "今の学習データ")
    if "market_cap" not in a.columns:
        raise SystemExit("学習データに market_cap が無い（時価総額との組み合わせ7列が作れない）")
    fin = EDF.load_fin(EDF.FIN)
    t0 = time.time()
    att = EDF.attach(a, EDF.feature_frame(EDF.annual_panel(fin, lag_days=ED_LAG_DAYS)))
    if len(att) != len(a) or not att[["Date", "Code"]].reset_index(drop=True).equals(a[["Date", "Code"]]):
        raise SystemExit("EDINET の列を付けたら行か順番が変わった")
    cov = att["ed_fiscal_year"].notna().to_numpy()
    lagc = lag_compare(a, fin, att["ed_fiscal_year"])
    c = a.copy()
    for x in ed:
        c[x] = pd.to_numeric(att[x], errors="coerce").astype(float).to_numpy()
    del att
    p = permuted(c, ed, seed=PERM_SEED)
    log(f"腕の学習データを作った（EDINET {fin[EDF.KEY].nunique():,}社・{time.time() - t0:.0f}秒）")
    chk = check_arms(a, c, p, base, ed)
    cover = coverage(c, ed, cov)
    print(f"  確かめ: 行 {chk['rows']:,}・label と373列は3つの腕で同じ・(日付, 銘柄) の重なり 0 / 足した列 {chk['ed_cols']}"
          f" / P は日付ごとに C の並べ替え（入れ替わった列 {chk['p_cols_moved']}・入れ替わった行 {chk['p_rows_moved']:,}）")
    print(f"  EDINET の年次の値が付いた行: {cover['covered']:,}（{cover['covered_pct']}%）・{cover['covered_codes']:,}銘柄 / "
          f"47列の充足（付いた行の中で）: 最小 {cover['filled_in_covered']['min']}%・中央 {cover['filled_in_covered']['median']}%"
          f"・最大 {cover['filled_in_covered']['max']}%")
    print("  年別（行 / 付いた行）: " + " ".join(f"{k}:{v[0]:,}/{v[1]:,}" for k, v in cover["by_year"].items()))
    print(f"  提出日の{ED_LAG_DAYS}日後から使う作り: 翌日から使う作りと比べて、y0 が前の年度になる行 {lagc['older']:,}・y0 が"
          f"付かなくなる行 {lagc['lost']:,}・付くようになる行 {lagc['gained']:,}（古すぎて外す線 STALE_DAYS は使い始めの日から"
          f"数えるので、遅らせた分だけ後ろにずれる）・新しい年度になる行 {lagc['newer']}（0 のはず）")
    if lagc["newer"]:
        raise SystemExit("遅らせた作りで y0 が新しい年度になった行がある（遅らせ方の誤り）")
    shutil.copy2(BASE_DATASET, cpath("dataset_a.parquet"))
    c.to_parquet(cpath("dataset_c.parquet"), index=False)
    p.to_parquet(cpath("dataset_p.parquet"), index=False)
    a.loc[cov, ["Date", "Code"]].to_parquet(cpath("covered.parquet"), index=False)
    del a, c, p
    frames = {arm: rank_frames(cpath(f"dataset_{SRC[arm]}.parquet"), DATA_DIR, arm_cols(arm, base, ed), SRC[arm])
              for arm in ARMS}
    for arm in ("C", "P"):
        if frames[arm]["pool_key"] != frames["A"]["pool_key"] or frames[arm]["r20_rows"] != frames["A"]["r20_rows"]:
            raise SystemExit(f"{arm}: ランキングの表の行が A と違う")
    with open(cpath("params.json"), "w", encoding="utf-8") as fh:
        json.dump(params, fh, ensure_ascii=False, indent=1, sort_keys=True)
    a0 = E146.load_dataset(cpath("dataset_a.parquet"))
    prep = {"a_start": str(a0["Date"].min().date()), "to": str(a0["Date"].max().date()), "label": lab_a,
            "features_sig": F.signature(base), "ed_sig": F.signature(ed), "cols": len(base), "ed": len(ed),
            "lag_days": ED_LAG_DAYS, "lag_compare": lagc, "perm_seed": PERM_SEED, "check": chk, "coverage": cover,
            "frames": frames, "minutes": round(elapsed_min(), 1)}
    with open(cpath("prep.json"), "w", encoding="utf-8") as fh:
        json.dump(prep, fh, ensure_ascii=False, indent=1, default=str)
    log(f"準備が済んだ（{elapsed_min():.0f}分）")
    return 0


# --------------------------------------------------------------------------- #
# 学習と採点
# --------------------------------------------------------------------------- #
def covered_keys() -> pd.DataFrame:
    k = pd.read_parquet(cpath("covered.parquet"))
    k["Date"] = pd.to_datetime(k["Date"]).astype("datetime64[ns]")
    k["Code"] = k["Code"].astype(str)
    return k


def mark_covered(frame: pd.DataFrame, keys: pd.DataFrame, model: str) -> pd.DataFrame:
    """付いた行の印（COV）。ltr5 の組の行は候補の日（cand_date）で見る（値は候補の日のもの）。"""
    on = "cand_date" if model == "ltr5" else "Date"
    k = keys.rename(columns={"Date": on}).assign(**{COV: True})
    out = frame.merge(k, on=["Code", on], how="left", validate="many_to_one")
    out[COV] = out[COV].eq(True).to_numpy()
    return out


def model_frame(model: str, arm: str, keys: pd.DataFrame | None = None) -> pd.DataFrame:
    """モデルが学習・採点に使う行（実験147 の model_frame と同じ作り。arm の学習データから）。(Date, Code) の順。"""
    src = SRC[arm]
    if model == "ltr5":
        fr = pd.read_parquet(cpath(f"pool_{src}.parquet"))
        fr["Date"] = pd.to_datetime(fr["Date"]).astype("datetime64[ns]")
        fr["cand_date"] = pd.to_datetime(fr["cand_date"]).astype("datetime64[ns]")
        fr["Code"] = fr["Code"].astype(str)
        fr = fr[ltr5.trainable(fr)]
        fr = fr.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)
    else:
        fr = E146.load_dataset(cpath(f"dataset_{src}.parquet"))
        if model == "ltr":
            r = pd.read_parquet(cpath(f"r20_{src}.parquet"))
            r["Date"] = pd.to_datetime(r["Date"]).astype("datetime64[ns]")
            r["Code"] = r["Code"].astype(str)
            fr = fr.merge(r, on=["Code", "Date"], how="left", validate="one_to_one")
            fr = fr[ltr.trainable(fr)]
        else:
            fr["label"] = LS.labels(fr, model)
            fr = fr[fr["label"].notna()]
        fr = fr.reset_index(drop=True)
    if keys is not None:
        fr = mark_covered(fr, keys, model)
    return fr


def train_rows(dates: pd.Series, train_end) -> np.ndarray:
    return (pd.to_datetime(dates) <= pd.Timestamp(train_end)).to_numpy()


def plan_model(model: str, frames: dict, a_start: pd.Timestamp, shifts) -> pd.DataFrame:
    """窓ごとのテストと学習の行数。窓は A の日付で作る（3つの腕は同じ行）。下限に満たない窓は使わない。"""
    rows = []
    for sh in shifts:
        for f in E146.folds_for(frames["A"]["Date"], a_start, sh):
            n_te = int(E146.test_rows(frames["A"]["Date"], f).sum())
            n_tr = int(train_rows(frames["A"]["Date"], f.train_end).sum())
            rows.append({"model": model, "shift": sh, "fold": int(f.index),
                         "train_end": str(pd.Timestamp(f.train_end).date()),
                         "test_start": str(pd.Timestamp(f.test_start).date()),
                         "test_end": str(pd.Timestamp(f.test_end).date()), "n_test": n_te, "n_train": n_tr,
                         "use": bool(n_te >= MIN_TEST_ROWS and n_tr >= MIN_TRAIN_ROWS)})
    return pd.DataFrame(rows)


def run_unit(model: str, shift: int, seed: int, frame: pd.DataFrame, cols: list, params: dict, p: pd.DataFrame,
             a_start: pd.Timestamp) -> pd.DataFrame:
    """1つの組（モデル・腕・ずらし・種）の out-of-fold。使う窓だけ。"""
    use = set(p.loc[(p["shift"] == shift) & p["use"], "fold"].astype(int))
    parts = []
    for f in E146.folds_for(frame["Date"], a_start, shift):
        if int(f.index) not in use:
            continue
        te = E146.test_rows(frame["Date"], f)
        tr = train_rows(frame["Date"], f.train_end)
        sc = E146.fit_score(model, frame, cols, params, seed, tr, te)
        keep = ["Code", "Date"] + [c for c in ("label", ltr.R20, COV) if c in frame.columns]
        part = frame.loc[te, keep].copy()
        part["score"] = sc
        part["fold"] = int(f.index)
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def window_table(model: str, oofs: dict, covered_only: bool = False) -> pd.DataFrame:
    """腕ごと・ずらしごとに種のスコアを平均し、窓ごとの物差しを並べる（列 A・C・P。窓の鍵は (ずらし, 窓)）。"""
    from e25_auc_noise import average

    rows = []
    for sh in SHIFTS:
        per = {}
        for arm in ARMS:
            parts = oofs.get((arm, sh))
            if not parts:
                break
            o = average(parts)
            if covered_only:
                o = o[o[COV].astype(bool)]
            per[arm] = o
        if len(per) != len(ARMS):
            continue
        key = ["Date", "Code", "fold"]
        for arm in ("C", "P"):
            if not per[arm][key].reset_index(drop=True).equals(per["A"][key].reset_index(drop=True)):
                raise SystemExit(f"{model}: 腕 {arm} の採点した行が A と違う（ずらし {sh}）")
        w = None
        for arm in ARMS:
            m = E146.window_metric(model, per[arm]).rename(columns={"metric": arm, "n": f"n_{arm}"})
            w = m if w is None else w.merge(m, on="fold", how="outer")
        w["shift"] = sh
        rows.append(w)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["fold", *ARMS, "shift"])


def judge_not_worse(d) -> dict:
    """先に決めた線: z = 平均 / SE > Z_LINE（下がっているとは言えない）。窓が2つ未満なら判定しない（ok は False）。"""
    d = np.asarray(d, dtype=float)
    j = E146.judge_strict(d)
    n, mean, se = j["n"], j["mean"], j["se"]
    if n < 2 or not np.isfinite(se):
        z = float("nan")
    elif se > 0:
        z = float(mean / se)
    else:                                   # 窓の差がすべて同じ
        z = 0.0 if mean == 0 else float(np.copysign(np.inf, mean))
    return {"n": n, "mean": mean, "se": se, "z": z, "wins": j["wins"], "need": j["need"],
            "ok": bool(n >= 2 and not np.isnan(z) and z > Z_LINE)}


def judge7(d_ca, d_pa) -> dict:
    """参考: §7（2026-09-26 改訂）の1モデル分（実験68 の judge7 と同じ）。"""
    d_ca, d_pa = np.asarray(d_ca, dtype=float), np.asarray(d_pa, dtype=float)
    n = int(len(d_ca))
    wins = int((d_ca > 0).sum())
    need = n // 2 + 1
    out = {"n": n, "mean_ca": float(d_ca.mean()) if n else float("nan"),
           "mean_pa": float(d_pa.mean()) if n else float("nan"), "wins": wins, "need": need}
    out["positive"] = bool(n and out["mean_ca"] > 0)
    out["beats_placebo"] = bool(n and out["mean_ca"] > out["mean_pa"])
    out["majority"] = bool(n and wins >= need)
    out["pass"] = out["positive"] and out["beats_placebo"] and out["majority"]
    return out


def verdict(ok: dict) -> dict:
    """先に決めた判定の全体。ok はモデル → z > −2 か（そろっていないモデルは入れない）。"""
    out = {}
    for g, members in (("k10", K10), ("k15", K15)):
        have = [m for m in members if m in ok]
        n = sum(1 for m in members if ok.get(m))
        out.update({f"{g}_have": len(have), f"{g}_ok": n, g: bool(len(have) == len(members) and n >= 2)})
    out["ltr"] = bool(ok.get("ltr", False))
    out["ltr5"] = bool(ok.get("ltr5", False))
    out["complete"] = bool(all(m in ok for m in MODELS))
    out["not_worse"] = bool(out["complete"] and out["k10"] and out["k15"] and out["ltr"] and out["ltr5"])
    return out


def train(args) -> int:
    if not os.path.exists(cpath("prep.json")):
        raise SystemExit("準備が済んでいない（先に args=\"--stage prep\" か \"--stage all\" で回す）")
    with open(cpath("prep.json"), encoding="utf-8") as fh:
        prep = json.load(fh)
    with open(cpath("params.json"), encoding="utf-8") as fh:
        params = json.load(fh)
    base, ed = E146.columns(), ed_columns()
    if F.signature(base) != prep["features_sig"] or F.signature(ed) != prep["ed_sig"]:
        raise SystemExit("列の指紋が準備の回と違う")
    if prep.get("lag_days") != ED_LAG_DAYS:
        raise SystemExit(f"準備の回の遅らせ方（{prep.get('lag_days')}日）がこの回（{ED_LAG_DAYS}日）と違う。--force で準備し直す")
    a_start = pd.Timestamp(prep["a_start"])
    models = [m for m in args.models.split(",") if m]
    bad = [m for m in models if m not in MODELS]
    if bad:
        raise SystemExit(f"知らないモデル: {bad}（{', '.join(MODELS)}）")
    seeds = [int(s) for s in args.seeds.split(",") if s]
    keys = covered_keys()
    cv = prep["coverage"]
    log(f"準備の回: 学習データ {prep['check']['rows']:,}行（{prep['a_start']}〜{prep['to']}）/ 列 {prep['cols']} + {prep['ed']}"
        f" / EDINET の値が付いた行 {cv['covered']:,}（{cv['covered_pct']}%）")
    summary = {"prep": {k: prep[k] for k in ("a_start", "to", "cols", "ed", "perm_seed", "check", "coverage")},
               "models": {}}
    done_all, cost = True, {}
    for model in models:
        frames = {arm: model_frame(model, arm, keys) for arm in ARMS}
        for arm in ("C", "P"):
            if frame_key(frames[arm]) != frame_key(frames["A"]):
                raise SystemExit(f"{model}: 腕 {arm} の行が A と違う")
        p = plan_model(model, frames, a_start, SHIFTS)
        pu = p[p["use"]]
        cov_rows = int(frames["A"][COV].sum())
        print(f"\n■ {model}: 使う窓 {len(pu)}（ずらし {'/'.join(map(str, SHIFTS))}か月）・学習の行の平均 {pu['n_train'].mean():,.0f}"
              f"・テストの行の平均 {pu['n_test'].mean():,.0f} / 行 {len(frames['A']):,}（付いた行 {cov_rows:,}）")
        if args.dry:
            continue
        fp = {arm: sha([params[model], frame_key(frames[arm]), prep["features_sig"], prep["ed_sig"], arm,
                        prep["perm_seed"], prep["lag_days"]]) for arm in ARMS}
        oofs: dict = {}
        for arm in ARMS:
            mcols = E146.ranker_cols(model, arm_cols(arm, base, ed))
            for sh in SHIFTS:
                for sd in seeds:
                    f = cpath(f"oof_{model}_{arm}_sh{sh}_s{sd}_{fp[arm]}.parquet")
                    if os.path.exists(f):
                        oofs.setdefault((arm, sh), []).append(pd.read_parquet(f))
                        continue
                    est = cost.get(model, DEFAULT_COST.get(model, 5.0))
                    if elapsed_min() + est > args.budget:
                        done_all = False
                        continue
                    t0 = time.time()
                    o = run_unit(model, sh, sd, frames[arm], mcols, params[model], p, a_start)
                    o.to_parquet(f, index=False)
                    oofs.setdefault((arm, sh), []).append(o)
                    dt_min = (time.time() - t0) / 60.0
                    cost[model] = max(cost.get(model, 0.0), dt_min)
                    log(f"  {model} {arm} ずらし{sh} 種{sd}: {o['fold'].nunique() if len(o) else 0}窓・{len(o):,}行 / {dt_min:.1f}分")
        complete = all(len(oofs.get((arm, sh), [])) == len(seeds) for arm in ARMS for sh in SHIFTS)
        rec = {"windows": int(len(pu)), "complete": bool(complete)}
        summary["models"][model] = rec
        if not complete:
            done_all = False
            continue
        met = "NDCG@5" if model in RANKERS else "PR-AUC"
        for scope, w in (("all", window_table(model, oofs)), ("covered", window_table(model, oofs, covered_only=True))):
            w = w.dropna(subset=list(ARMS))
            ca, pa, cp = (w["C"] - w["A"]).to_numpy(), (w["P"] - w["A"]).to_numpy(), (w["C"] - w["P"]).to_numpy()
            j, jp, jcp, j7 = judge_not_worse(ca), judge_not_worse(pa), judge_not_worse(cp), judge7(ca, pa)
            rec[scope] = {"A": float(w["A"].mean()), "C": float(w["C"].mean()), "P": float(w["P"].mean()),
                          "ca": j, "pa": jp, "cp": jcp, "s7": j7}
            label = "全行（判定）" if scope == "all" else "付いた行（参考）"
            print(f"  {model} {label}: 窓 {j['n']}・{met} A {rec[scope]['A']:.4f} / C {rec[scope]['C']:.4f} / P {rec[scope]['P']:.4f}")
            print(f"    C−A {j['mean']:+.4f}（SE {j['se']:.4f}・z {j['z']:+.2f}）{'○' if j['ok'] else '×'}（線 z > {Z_LINE:g}）"
                  f" / C が上の窓 {j['wins']}/{j['n']} / P−A {jp['mean']:+.4f}（z {jp['z']:+.2f}）/ C−P {jcp['mean']:+.4f}"
                  f"（z {jcp['z']:+.2f}）/ 参考 §7 {'満たす' if j7['pass'] else '満たさない'}"
                  f"（C−A>0 {'○' if j7['positive'] else '×'}・P を上回る {'○' if j7['beats_placebo'] else '×'}・"
                  f"過半 {'○' if j7['majority'] else '×'}）")
            w.to_csv(cpath(f"windows_{model}_{scope}.csv"), index=False)
    if args.dry:
        return 0
    ok = {m: r["all"]["ca"]["ok"] for m, r in summary["models"].items() if "all" in r}
    v = verdict(ok)
    summary["verdict"] = v
    print(f"\n■ 判定（§124。回す前に決めた。全行の窓の C−A の z > {Z_LINE:g}。年次の値は提出日の{ED_LAG_DAYS}日後から）")
    for g, name, members in (("k10", "+10% の木3本", K10), ("k15", "+15% の木3本", K15)):
        print(f"  {name}: {v[g + '_have']}本そろい、{v[g + '_ok']}本が線より上 → "
              + ("組として「下がらない」" if v[g] else ("まだそろっていない" if v[g + "_have"] < len(members)
                                              else "組として「下がらない」とは言えない")))
    s7 = [m for m in K10 if summary["models"].get(m, {}).get("all", {}).get("s7", {}).get("pass")]
    print(f"  参考 §7（+10% の木3本、全行）: 満たしたのは {len(s7)}本（{', '.join(s7) if s7 else 'なし'}）")
    for m in RANKERS:
        if m in ok:
            print(f"  {m}: {'下がらない' if ok[m] else '下がらないとは言えない'}")
        else:
            print(f"  {m}: まだそろっていない")
    if v["complete"]:
        print("  → " + ("5本とも「下がらない」: 8本とも420列にする案を出す（決めるのは運用者）" if v["not_worse"]
                       else "線を満たさないモデルがある: そのモデルを373列に残す作りを考える（決めるのは運用者）"))
    summary["complete"] = bool(done_all)
    summary["minutes"] = round(elapsed_min(), 1)
    with open(cpath("summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    log("すべてそろった" if done_all else f"時間切れで止めた（{elapsed_min():.0f}分）。同じ args でもう一度回すと続きから")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験150: core+mcap 47列を足したとき、残り5本が下がらないか")
    ap.add_argument("--stage", choices=("prep", "train", "all"), required=True,
                    help="all は準備（済んでいれば飛ばす）のあと続けて学習")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budget", type=float, default=BUDGET_MIN, help="新しい計算を始めてよい時間（分）")
    ap.add_argument("--dry", action="store_true", help="窓と行数だけ出す（学習しない）")
    ap.add_argument("--force", action="store_true", help="準備をやり直す")
    args = ap.parse_args(argv)
    if args.stage in ("prep", "all"):
        rc = prepare(args)
        if rc or args.stage == "prep":
            return rc
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
