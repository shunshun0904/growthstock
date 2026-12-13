#!/usr/bin/env python3
"""
実験147: 学習データの4つの直しをまとめて入れると良くなるか（docs/MODEL_ADOPTION_RULES.md §120-2・§121）。検証だけ。本番は変えない。

実験146 の学習データの確かめで見つけた、今の本番の学習データにも関わる点（§120-2）。運用者の選択（AskUserQuestion、2026-12-12）:
「4点まとめて1回で（推奨）」・③は「その期間の Small 2 を欠測に（推奨）」・⑤は「途切れたら別の銘柄に（推奨）」。
  ① 大量保有報告の件数（lvs_n_20・60・250）を、元データの始まり（大量保有の最初の提出日。2021-07-01）より前の行と、
     窓がそれより前にかかる行で欠測にする（今は 0 で入る）
  ② 直前20営業日の高値の更新が全部判定できる日だけを「新規のブレイク」にする（今はデータの始まり・新規上場の直後に、
     更新を続けていた銘柄が新規として入る）
  ③ 銘柄一覧に「TOPIX Small 1」が出てくる（2018-09-28）前の記録の「TOPIX Small 2」を欠測にする
  ⑤ 株価が120日より長く途切れて再開する銘柄は、再開した日から別の銘柄として数える（証券コードの再利用・長い売買停止）
（④ 上場からの年数は、運用者の選択どおりの作りで誤りではなかった。§120-2）

腕（同じ列・同じパラメータ・同じ窓。学習データだけが違う）
  A0  今の学習データ（この回の Build dataset。本番と同じ作り）
  C   4つの直しを入れた学習データ（build_dataset.py を FIX_ENV の SWEEP_* で作る）
モデル・窓・種・パラメータ・物差しは実験146 と同じ（+10% の lgbm・xgb・cat、+15% の lgbm_k15・xgb_k15・cat_k15、ltr、ltr5。
36/6/6か月の窓を A0 の日付で作って 0/2/4か月ずらす。種 42・7・123 の平均。回した時点の本番のパラメータ）。
学習はそれぞれの学習データの行で、**採点は両方にある行だけ**（(日付, 銘柄) で突き合わせる。直しで外れた行は採点に入れない）。

判定（回す前に決めた。§121）: 実験146 と同じ厳しめ。窓ごとの D = C − A0 で ① 平均が正 ② C が上の窓が過半（n//2 + 1 以上）
③ 平均が 2SE を超える。3つとも満たせば「良くなる」。+10% の木3本・+15% の木3本は3本のうち2本以上で組として「良くなる」。
ltr・ltr5 は1本ずつ。本番に入れるかは運用者が決める。

段取り（Run Experiment。結果の置き場は research/_data/oof/e147/。actions/cache で次の回に引き継ぐ）
  準備: exp=e147_data_fixes.py args="--stage prep"（直した学習データを作り、今の学習データと突き合わせる。説明のつかない違いが
        あれば止める。ランキングの表・本番のパラメータもここで作って置く）
  学習: exp=e147_data_fixes.py args="--stage train"（時間の許す分だけ。そろえば判定を出す）
  窓と行数だけ: args="--stage train --dry"
  ①・② を1つずつ（運用者の選択 2026-12-13「①と②を別々に確かめる（推奨）」。4点まとめては8本中0本が「良くなる」で、
  cat・xgb_k15 は約2SE 下がった）: args="--stage all --variant lvs" と args="--stage all --variant cooldown"
  （準備と学習を1回で。置き場は research/_data/oof/e147_lvs/・e147_cooldown/。判定の線は同じ）

2026-12-13: ①③⑤ の組は8本とも 2SE を超えて下がらなかった（§121-4）ので、運用者の選択「①③⑤を今日入れる（推奨）」で
①③⑤ を build_dataset の本番の既定にした（2026-12-14 の予測から）。この台本は「A0 = 直す前の作り」が前提なので、既定に
直しが入った今は準備で止まる（check_base_is_unfixed。比べ直すなら A0 を直す前の作りで作る直しが要る）。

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
import build_dataset as B  # noqa: E402
import e146_old_data as E146  # noqa: E402
import extra_features as EF  # noqa: E402
import features as F  # noqa: E402
import lab  # noqa: E402
import label_specs as LS  # noqa: E402
import ltr  # noqa: E402
import ltr5  # noqa: E402

TAG = "e147"
DATA_DIR = lab.DATA_DIR
CACHE = os.path.join(DATA_DIR, "oof", TAG)
BASE_DATASET = os.path.join(DATA_DIR, "dataset.parquet")
GAP_DAYS = 120
#: 直しの名前 → (build_dataset の切り替えの名前, メタに残るはずの値)。環境変数は SWEEP_<名前>
FIXES = {"lvs": ("LVS_COUNT_COVERAGE", True), "cooldown": ("COOLDOWN_NEEDS_HISTORY", True),
         "scalecat": ("SCALECAT_SMALL_SPLIT", True), "split": ("SPLIT_CODE_GAP_DAYS", GAP_DAYS)}
#: 回し方の組。all = 4点まとめて（運用者の選択 2026-12-12）。lvs・cooldown = ①・② を1つずつ（運用者の選択 2026-12-13
#: 「①と②を別々に確かめる（推奨）」。③⑤は変わる行が少ないので、その結果を見てから）。lvs_scalecat_split = ② を外した
#: ①③⑤（運用者の選択 2026-12-13「①③⑤の組で確かめる（推奨）」。4点まとめたときの cat の下げは ② から来ていた。§121-3）
VARIANTS = {"all": ("lvs", "cooldown", "scalecat", "split"), "lvs": ("lvs",), "cooldown": ("cooldown",),
            "lvs_scalecat_split": ("lvs", "scalecat", "split")}


def fix_env(active) -> dict:
    """直した学習データを作るときの環境変数（build_dataset の _sweep_override）。"""
    return {f"SWEEP_{FIXES[k][0]}": ("1" if FIXES[k][1] is True else str(FIXES[k][1])) for k in active}


def fix_overrides(active) -> dict:
    """直した学習データのメタ（sweepOverrides）に残るはずの差し替え。"""
    return {FIXES[k][0]: FIXES[k][1] for k in active}


#: 4点まとめての回（all）の環境変数と差し替え
FIX_ENV = fix_env(VARIANTS["all"])
FIX_OVERRIDES = fix_overrides(VARIANTS["all"])
#: この回の組（main で決める）
VARIANT = "all"
ACTIVE = frozenset(VARIANTS["all"])
ARMS = ("A0", "C")
SRC = {"A0": "a0", "C": "c"}
CLASSIFIERS = E146.CLASSIFIERS
RANKERS = E146.RANKERS
MODELS = E146.MODELS
GROUPS = E146.GROUPS
SEEDS = E146.SEEDS
SHIFTS = E146.SHIFTS
MIN_TEST_ROWS = E146.MIN_TEST_ROWS
MIN_TRAIN_ROWS = E146.MIN_TRAIN_ROWS
BUDGET_MIN = 270.0
DEFAULT_COST = E146.DEFAULT_COST
LVS_COLS = ("lvs_n_20", "lvs_n_60", "lvs_n_250")
#: 日付の中の順位の列（build_dataset.add_cross_sectional_ranks が「元の列_r」で作る）。同じ日の行が増減すると値が変わる
RANK_COLS = frozenset(f"{c}_r" for c in F.RAW_FOR_RANK)
REL_TOL = 1e-9
T0 = time.time()

log = E146.log
sha = E146.sha
frame_key = E146.frame_key


def cpath(name: str) -> str:
    return os.path.join(CACHE, name)


def elapsed_min() -> float:
    return (time.time() - T0) / 60.0


# --------------------------------------------------------------------------- #
# 準備: 直した学習データを作る
# --------------------------------------------------------------------------- #
def run_build_fixed(data_dir: str, out: str, active=None) -> dict:
    """build_dataset.py を直し（active。省くとこの回の組）を入れて回す。直しの行と末尾だけ出す（件数だけ）。"""
    active = ACTIVE if active is None else frozenset(active)
    want = fix_overrides(active)
    env = dict(os.environ)
    for k in FIXES.values():
        env.pop(f"SWEEP_{k[0]}", None)
    env.update(fix_env(active))
    cmd = [sys.executable, os.path.join(RESEARCH, "build_dataset.py"), "--data-dir", data_dir, "--out", out]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    lines = (p.stdout + "\n" + p.stderr).strip().splitlines()
    keys = ("[sweep]", "[seg]", "規模区分: 「", "区間より前の銘柄一覧", "うち新規のブレイク")
    for ln in [x for x in lines if any(k in x for k in keys)] + ["    …"] + lines[-12:]:
        print("    " + ln)
    if p.returncode != 0:
        raise SystemExit(f"直した学習データを作れなかった（終了コード {p.returncode}）")
    with open(os.path.splitext(out)[0] + "_meta.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    got = meta.get("sweepOverrides") or {}
    if got != want:
        raise SystemExit(f"直しの差し替えが効いていない（メタ {got} / 期待 {want}）")
    log(f"直した学習データを作った（{(time.time() - t0) / 60:.1f}分）")
    return meta


# --------------------------------------------------------------------------- #
# 準備: 今の学習データとの突き合わせ（値は出さない）
# --------------------------------------------------------------------------- #
def bar_positions(bars_key: pd.DataFrame, split: bool = True) -> pd.DataFrame:
    """銘柄ごとの日足の行の番号（日付の順。0 から）と、⑤ で分かれる番号か（split=False なら分けない回なので全部 False）。"""
    k = bars_key[["Date", "Code"]].copy()
    k["Code"] = k["Code"].astype(str)
    k["Date"] = pd.to_datetime(k["Date"])
    k = k.drop_duplicates().sort_values(["Code", "Date"], kind="mergesort")
    k["pos"] = k.groupby("Code").cumcount()
    k["split"] = False
    if split:
        _, tab = B.code_segments(k[["Date", "Code"]], GAP_DAYS)
        k["split"] = k["Code"].isin(set(tab.loc[tab["split"], "Code"]))
    return k.reset_index(drop=True)


def classify_rows(a0: pd.DataFrame, c: pd.DataFrame, pos: pd.DataFrame,
                  high_window: int = B.HIGH_WINDOW, cooldown: int = B.BREAKOUT_COOLDOWN, active=None) -> dict:
    """
    行の増減を分ける（active はこの回の直し。省くと4つとも）。
      ⑤ 分けた番号の行（増えても減ってもよい）
      ② 今の学習データだけにある行（② は行を外すだけ）。日足の行の番号が「78週の判定ができる最初の日」から cooldown 日以内なら
         「履歴の始まりの直後」、それ以外は「途中で判定できない日を挟む」。② を入れない回では説明がつかない
      説明がつかない: 分けていない番号で、直した学習データだけにある行
    """
    active = frozenset(VARIANTS["all"]) if active is None else frozenset(active)
    key = ["Date", "Code"]
    m = a0[key].merge(c[key], on=key, how="outer", indicator=True)
    m = m.merge(pos[["Date", "Code", "pos", "split"]], on=key, how="left")
    m["split"] = m["split"].fillna(False).astype(bool)
    only_a0 = m[m["_merge"] == "left_only"]
    only_c = m[m["_merge"] == "right_only"]
    k = only_a0.loc[~only_a0["split"], "pos"] - high_window
    start = int(((k >= 0) & (k < cooldown)).sum())
    rest_a0 = int((~only_a0["split"]).sum())
    if "cooldown" not in active:
        start = 0
    out = {
        "a0_rows": int(len(a0)), "c_rows": int(len(c)), "common": int((m["_merge"] == "both").sum()),
        "only_a0": int(len(only_a0)), "only_c": int(len(only_c)),
        "split_only_a0": int(only_a0["split"].sum()), "split_only_c": int(only_c["split"].sum()),
        "cooldown_start": start, "cooldown_other": (rest_a0 - start) if "cooldown" in active else 0,
        "unexplained_only_a0": 0 if "cooldown" in active else rest_a0,
        "unexplained_only_c": int((~only_c["split"]).sum()),
        "only_a0_by_year": {str(y): int(n) for y, n in
                            only_a0.loc[~only_a0["split"], "Date"].dt.year.value_counts().sort_index().items()},
        "changed_dates": sorted({d.date().isoformat() for d in pd.concat([only_a0["Date"], only_c["Date"]])}),
    }
    return out


def _same(xa: pd.Series, xc: pd.Series) -> np.ndarray:
    a = pd.to_numeric(xa, errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(xc, errors="coerce").to_numpy(dtype=float)
    both_nan = np.isnan(a) & np.isnan(b)
    with np.errstate(invalid="ignore"):
        close = np.isclose(a, b, rtol=REL_TOL, atol=0.0, equal_nan=False)
    return both_nan | close


def classify_columns(a0: pd.DataFrame, c: pd.DataFrame, cols: list, pos: pd.DataFrame, changed_dates: set,
                     lvs_start: pd.Timestamp, small1: pd.Timestamp | None, active=None) -> pd.DataFrame:
    """
    両方にある行で、列ごとに値の違う行を数えて分ける（1列1行の表。値は持たない）。active はこの回の直し（省くと4つとも）で、
    入れていない直しの形の違いは説明がつかない側に数える。
      ⑤ 分けた番号の行
      ① lvs_n_*: 直した側が欠測・窓が元データの始まりより前にかかる日（今の側は 0 か、始まり以降の報告の数）
      ③ scalecat_code: 直した側が欠測・「TOPIX Small 1」が出てくる前の日（今の側の値は1種類であること）
      行の増減: 順位の列（RANK_COLS）で、行が増減した日
      説明がつかない: それ以外（label を含む）
    """
    active = frozenset(VARIANTS["all"]) if active is None else frozenset(active)
    key = ["Date", "Code"]
    use = [x for x in dict.fromkeys(list(cols) + ["label"]) if x in a0.columns and x in c.columns]
    j = a0[key + use].merge(c[key + use], on=key, suffixes=("_a", "_c"))
    j = j.merge(pos[["Date", "Code", "split"]].drop_duplicates(key), on=key, how="left")
    split = j["split"].fillna(False).astype(bool).to_numpy()
    on_changed = j["Date"].dt.date.astype(str).isin(changed_dates).to_numpy()
    rows = []
    for col in use:
        xa, xc = j[f"{col}_a"], j[f"{col}_c"]
        diff = ~_same(xa, xc)
        if not diff.any():
            continue
        a = pd.to_numeric(xa, errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(xc, errors="coerce").to_numpy(dtype=float)
        cat = {"split": diff & split}
        rest = diff & ~split
        if col in LVS_COLS and "lvs" in active:
            w = int(col.rsplit("_", 1)[1])
            short = (j["Date"] - pd.Timedelta(days=w) + pd.Timedelta(days=1) < lvs_start).to_numpy()
            # 始まりより後でも窓が始まりの前にかかれば欠測（今の側は窓の中の始まり以降の報告を数えていて 0 でないこともある）
            ok = rest & np.isnan(b) & short
            cat["lvs"] = ok
            rest = rest & ~ok
        if col == "scalecat_code" and small1 is not None and "scalecat" in active:
            ok = rest & np.isnan(b) & ~np.isnan(a) & (j["Date"] < small1).to_numpy()
            if len(np.unique(a[ok])) <= 1:
                cat["scalecat"] = ok
                rest = rest & ~ok
        if col in RANK_COLS:
            # 日付の中の順位は、同じ日の行が増減すると変わる
            cat["rowset"] = rest & on_changed
            rest = rest & ~on_changed
        rows.append({"col": col, "rows": int(diff.sum()), **{k: int(v.sum()) for k, v in cat.items()},
                     "unexplained": int(rest.sum())})
    cols_out = ["col", "rows", "split", "lvs", "scalecat", "rowset", "unexplained"]
    out = pd.DataFrame(rows, columns=cols_out).fillna(0)
    for x in cols_out[1:]:
        out[x] = out[x].astype(int)
    return out


def lvs_start(data_dir: str) -> pd.Timestamp:
    d = EF._read("lvshld", data_dir)
    return pd.Timestamp(pd.to_datetime(d["SubDate"], errors="coerce").min())


def print_compare(rows: dict, colt: pd.DataFrame, lvs0: pd.Timestamp, small1) -> None:
    print(f"  行: 今 {rows['a0_rows']:,} / 直した {rows['c_rows']:,} / 両方 {rows['common']:,} / 今だけ {rows['only_a0']:,} / "
          f"直しただけ {rows['only_c']:,}")
    print(f"    今だけ: ② 履歴の始まりの直後 {rows['cooldown_start']:,}・② 途中で判定できない日を挟む "
          f"{rows['cooldown_other']:,}・⑤ 分けた番号 {rows['split_only_a0']:,}（年別 "
          + " ".join(f"{y}:{n}" for y, n in rows["only_a0_by_year"].items()) + "）")
    if rows.get("unexplained_only_a0"):
        print(f"    今だけで説明がつかない（② を入れない回）: {rows['unexplained_only_a0']:,}")
    print(f"    直しただけ: ⑤ 分けた番号 {rows['split_only_c']:,}・説明がつかない {rows['unexplained_only_c']:,}")
    print(f"  列（両方にある行で値の違う行。元データの始まり {lvs0.date()}・Small 1 の始まり "
          f"{small1.date() if small1 is not None else '無い'}）: 違う列 {len(colt)}")
    for _, r in colt.sort_values("rows", ascending=False).iterrows():
        parts = [f"{k} {int(r[k]):,}" for k in ("lvs", "scalecat", "split", "rowset", "unexplained") if int(r[k])]
        print(f"    {r['col']}: {int(r['rows']):,}行（" + "・".join(parts) + "）")


def rank_frames(dataset: str, data_dir: str, cols: list, tag: str) -> dict:
    """ltr の R20 と ltr5 の組の行（実験146 の save_rank_frames と同じ作り。置き場だけ e147）。"""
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
           "check_cols": info["check_cols"], "check_same_day": info["check_same_day"]}
    print(f"  ランキングの表（{tag}）: R20 がある行 {n_r20:,} / 組の行 {out['pool_rows']:,}・判断日 {out['pool_days']:,}日"
          f"・(日付, 銘柄) の重なり {dup} / 値動きの列の計算し直し {info['check_cols']['same']}/{info['check_cols']['rows']} 行"
          f"が同じ / 判断日の候補の R20 が日次と合わない行 {info['check_same_day']['mismatch']}")
    if dup:
        raise SystemExit(f"{tag}: ltr5 の組の行で (日付, 銘柄) が重なる")
    return out


def check_base_is_unfixed() -> None:
    """A0（この回の Build dataset の学習データ）が直す前の作りか。本番の既定に直しが入っていれば止める（§121-4）。"""
    on = [k for k, (name, val) in FIXES.items() if getattr(B, name) == val]
    if on:
        raise SystemExit(f"本番の既定にもう直しが入っている（{', '.join(on)}）。A0 が直す前の作りにならない"
                         "（2026-12-14 から ①③⑤ は本番の既定。docs/MODEL_ADOPTION_RULES.md §121-4）")


def prepare(args) -> int:
    check_base_is_unfixed()
    os.makedirs(CACHE, exist_ok=True)
    if os.path.exists(cpath("prep.json")) and not args.force:
        log(f"準備はもう済んでいる（{os.path.relpath(cpath('prep.json'), RESEARCH)}）。やり直すなら --force")
        return 0
    log(f"組: {VARIANT}（直し {', '.join(k for k in FIXES if k in ACTIVE)}）")
    if not os.path.exists(BASE_DATASET):
        raise SystemExit(f"今の学習データが無い: {BASE_DATASET}（Run Experiment の Build dataset の後で回す）")
    cols = E146.columns()
    params = E146.production_params(cols)
    log(f"本番のパラメータ: {', '.join(sorted(params))} / 列 {len(cols)}（{F.signature(cols)}）")
    shutil.copy2(BASE_DATASET, cpath("dataset_a0.parquet"))
    meta = os.path.splitext(BASE_DATASET)[0] + "_meta.json"
    if os.path.exists(meta):
        shutil.copy2(meta, cpath("dataset_a0_meta.json"))
    log("直した学習データを作る")
    run_build_fixed(DATA_DIR, cpath("dataset_c.parquet"))
    a0 = E146.load_dataset(cpath("dataset_a0.parquet"))
    c = E146.load_dataset(cpath("dataset_c.parquet"))
    lab_a0 = E146.check_label(a0, "今の学習データ")
    lab_c = E146.check_label(c, "直した学習データ")
    for name, ds in (("今", a0), ("直した", c)):
        n = int(ds.duplicated(["Date", "Code"]).sum())
        if n:
            raise SystemExit(f"{name}の学習データで (日付, 銘柄) が {n} 行重なる")
    log("突き合わせ（値は出さない）")
    bars = B.load_parts("bars", DATA_DIR)[["Date", "Code"]]
    pos = bar_positions(bars, split="split" in ACTIVE)
    del bars
    rows = classify_rows(a0, c, pos, active=ACTIVE)
    lvs0 = lvs_start(DATA_DIR)
    mh_full = None
    try:
        mh_full = B.load_parts("master_hist", DATA_DIR)
    except SystemExit:
        pass
    small1 = B.small1_start(mh_full) if mh_full is not None else None
    del mh_full
    colt = classify_columns(a0, c, cols, pos, set(rows["changed_dates"]), lvs0, small1, active=ACTIVE)
    print_compare(rows, colt, lvs0, small1)
    unexplained = int(colt["unexplained"].sum()) + rows["unexplained_only_c"] + rows["unexplained_only_a0"]
    if unexplained and not args.allow_unexplained:
        raise SystemExit(f"説明のつかない違いが {unexplained} か所ある。調べてから（確かめたうえで進めるなら --allow-unexplained）")
    frames = {s: rank_frames(cpath(f"dataset_{s}.parquet"), DATA_DIR, cols, s) for s in SRC.values()}
    with open(cpath("params.json"), "w", encoding="utf-8") as fh:
        json.dump(params, fh, ensure_ascii=False, indent=1, sort_keys=True)
    a_start = pd.Timestamp(a0["Date"].min())
    prep = {"variant": VARIANT, "fixes": sorted(ACTIVE), "a_start": a_start.date().isoformat(), "cols": len(cols),
            "features_sig": F.signature(cols),
            "a0": {"rows": int(len(a0)), "from": str(a0["Date"].min().date()), "to": str(a0["Date"].max().date()),
                   "label": lab_a0},
            "c": {"rows": int(len(c)), "from": str(c["Date"].min().date()), "to": str(c["Date"].max().date()),
                  "label": lab_c},
            "rows": {k: v for k, v in rows.items() if k != "changed_dates"}, "changed_dates": len(rows["changed_dates"]),
            "columns": colt.to_dict(orient="records"), "lvs_start": str(lvs0.date()),
            "small1_start": str(small1.date()) if small1 is not None else None, "frames": frames,
            "unexplained": unexplained, "minutes": round(elapsed_min(), 1)}
    with open(cpath("prep.json"), "w", encoding="utf-8") as fh:
        json.dump(prep, fh, ensure_ascii=False, indent=1, default=str)
    log(f"準備が済んだ（{elapsed_min():.0f}分）。次は args=\"--stage train\"")
    return 0


# --------------------------------------------------------------------------- #
# 学習の回
# --------------------------------------------------------------------------- #
def model_frame(model: str, arm: str) -> pd.DataFrame:
    """モデルが学習・採点に使う行（実験146 の model_frame と同じ作り。arm の学習データから）。(Date, Code) の順。"""
    src = SRC[arm]
    if model == "ltr5":
        p = pd.read_parquet(cpath(f"pool_{src}.parquet"))
        p["Date"] = pd.to_datetime(p["Date"]).astype("datetime64[ns]")
        p["Code"] = p["Code"].astype(str)
        p = p[ltr5.trainable(p)]
        return p.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)
    ds = E146.load_dataset(cpath(f"dataset_{src}.parquet"))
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


def train_rows(dates: pd.Series, train_end) -> np.ndarray:
    return (pd.to_datetime(dates) <= pd.Timestamp(train_end)).to_numpy()


def plan_model(model: str, frames: dict, a_start: pd.Timestamp, shifts) -> pd.DataFrame:
    """窓ごとのテストと学習の行数（腕ごと）。窓は A0 の日付で作る。どちらかの腕が下限に満たない窓は使わない。"""
    rows = []
    for sh in shifts:
        for f in E146.folds_for(frames["A0"]["Date"], a_start, sh):
            r = {"model": model, "shift": sh, "fold": int(f.index), "train_end": str(pd.Timestamp(f.train_end).date()),
                 "test_start": str(pd.Timestamp(f.test_start).date()), "test_end": str(pd.Timestamp(f.test_end).date())}
            for arm in ARMS:
                r[f"n_test_{arm}"] = int(E146.test_rows(frames[arm]["Date"], f).sum())
                r[f"n_{arm}"] = int(train_rows(frames[arm]["Date"], f.train_end).sum())
            r["use"] = bool(all(r[f"n_test_{a}"] >= MIN_TEST_ROWS and r[f"n_{a}"] >= MIN_TRAIN_ROWS for a in ARMS))
            rows.append(r)
    return pd.DataFrame(rows)


def run_unit(model: str, arm: str, shift: int, seed: int, frame: pd.DataFrame, cols: list, params: dict,
             p: pd.DataFrame, fold_dates: pd.Series, a_start: pd.Timestamp) -> pd.DataFrame:
    """1つの組（モデル・腕・ずらし・種）の out-of-fold。使う窓だけ。"""
    use = set(p.loc[(p["shift"] == shift) & p["use"], "fold"].astype(int))
    parts = []
    for f in E146.folds_for(fold_dates, a_start, shift):
        if int(f.index) not in use:
            continue
        te = E146.test_rows(frame["Date"], f)
        tr = train_rows(frame["Date"], f.train_end)
        sc = E146.fit_score(model, frame, cols, params, seed, tr, te)
        keep = ["Code", "Date"] + [c for c in ("label", ltr.R20) if c in frame.columns]
        part = frame.loc[te, keep].copy()
        part["score"] = sc
        part["fold"] = int(f.index)
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def common_rows(a: pd.DataFrame, c: pd.DataFrame, model: str) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """
    両方の腕にある行だけに絞る（(日付, 銘柄, 窓) で突き合わせる）。答え（分類は label、ランキングは R20）が両方で同じことも
    確かめ、違う行は外して数を返す（分けた番号の行だけで起きるはず）。
    """
    key = ["Date", "Code", "fold"]
    ans = ltr.R20 if model in RANKERS else "label"
    m = a[key + [ans]].merge(c[key + [ans]], on=key, suffixes=("_a", "_c"))
    same = _same(m[f"{ans}_a"], m[f"{ans}_c"])
    m = m[same][key]
    return (a.merge(m, on=key).sort_values(key, kind="mergesort").reset_index(drop=True),
            c.merge(m, on=key).sort_values(key, kind="mergesort").reset_index(drop=True), int((~same).sum()))


def evaluate(model: str, oofs: dict) -> tuple[pd.DataFrame, dict]:
    """腕ごと・ずらしごとに種のスコアを平均し、両方にある行だけで窓ごとの物差しを並べる。"""
    from e25_auc_noise import average

    rows, info = [], {"dropped_answer": 0, "rows_a0": 0, "rows_c": 0, "rows_common": 0}
    for sh in SHIFTS:
        pa, pc = oofs.get(("A0", sh)), oofs.get(("C", sh))
        if not pa or not pc:
            continue
        a, c = average(pa), average(pc)
        info["rows_a0"] += int(len(a))
        info["rows_c"] += int(len(c))
        a, c, bad = common_rows(a, c, model)
        info["dropped_answer"] += bad
        info["rows_common"] += int(len(a))
        wa = E146.window_metric(model, a).rename(columns={"metric": "A0", "n": "n_A0"})
        wc = E146.window_metric(model, c).rename(columns={"metric": "C", "n": "n_C"})
        w = wa.merge(wc, on="fold", how="outer")
        w["shift"] = sh
        rows.append(w)
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), info


def train(args) -> int:
    if not os.path.exists(cpath("prep.json")):
        raise SystemExit("準備が済んでいない（先に args=\"--stage prep\" で回す）")
    with open(cpath("prep.json"), encoding="utf-8") as fh:
        prep = json.load(fh)
    with open(cpath("params.json"), encoding="utf-8") as fh:
        params = json.load(fh)
    cols = E146.columns()
    if F.signature(cols) != prep["features_sig"]:
        raise SystemExit("列の指紋が準備の回と違う")
    if prep.get("variant", "all") != VARIANT:
        raise SystemExit(f"準備の回の組（{prep.get('variant', 'all')}）がこの回の組（{VARIANT}）と違う")
    a_start = pd.Timestamp(prep["a_start"])
    models = [m for m in args.models.split(",") if m]
    bad = [m for m in models if m not in MODELS]
    if bad:
        raise SystemExit(f"知らないモデル: {bad}")
    seeds = [int(s) for s in args.seeds.split(",") if s]
    log(f"準備の回: 今の学習データ {prep['a0']['rows']:,}行 / 直した学習データ {prep['c']['rows']:,}行（両方 "
        f"{prep['rows']['common']:,}）/ 始まり {prep['a_start']} / 列 {prep['cols']}")
    summary = {"prep": {k: prep[k] for k in ("a_start", "a0", "c", "rows", "cols")}, "models": {}, "groups": {}}
    done_all, cost = True, {}
    for model in models:
        frames = {arm: model_frame(model, arm) for arm in ARMS}
        p = plan_model(model, frames, a_start, SHIFTS)
        pu = p[p["use"]]
        fp = {arm: sha([params[model], frame_key(frames[arm]), prep["features_sig"]]) for arm in ARMS}
        print(f"\n■ {model}: 使う窓 {len(pu)}（ずらし {'/'.join(map(str, SHIFTS))}か月）・学習の行の平均 今 {pu['n_A0'].mean():,.0f}"
              f" / 直した {pu['n_C'].mean():,.0f}・テストの行の平均 今 {pu['n_test_A0'].mean():,.0f} / 直した "
              f"{pu['n_test_C'].mean():,.0f}")
        if args.dry:
            continue
        mcols = E146.ranker_cols(model, cols)
        oofs: dict = {}
        for arm in ARMS:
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
                    o = run_unit(model, arm, sh, sd, frames[arm], mcols, params[model], p, frames["A0"]["Date"], a_start)
                    o.to_parquet(f, index=False)
                    oofs.setdefault((arm, sh), []).append(o)
                    dt_min = (time.time() - t0) / 60.0
                    cost[model] = max(cost.get(model, 0.0), dt_min)
                    log(f"  {model} {'今' if arm == 'A0' else '直した'} ずらし{sh} 種{sd}: "
                        f"{o['fold'].nunique() if len(o) else 0}窓・{len(o):,}行 / {dt_min:.1f}分")
        complete = all(len(oofs.get((arm, sh), [])) == len(seeds) for arm in ARMS for sh in SHIFTS)
        rec = {"windows": int(len(pu)), "complete": bool(complete),
               "train_rows_mean": {a: float(pu[f"n_{a}"].mean()) for a in ARMS}}
        summary["models"][model] = rec
        if not complete:
            done_all = False
            continue
        w, info = evaluate(model, oofs)
        ab = w.dropna(subset=["A0", "C"])
        j = E146.judge_strict((ab["C"] - ab["A0"]).to_numpy())
        rec.update({"A0": float(ab["A0"].mean()), "C": float(ab["C"].mean()), "judge": j, "rows": info})
        met = "NDCG@5" if model in RANKERS else "PR-AUC"
        print(f"  {model}: 窓 {len(ab)}・{met} 今 {rec['A0']:.4f} / 直した {rec['C']:.4f} / C−A0 {j['mean']:+.4f}"
              f"（SE {j['se']:.4f}）{'○' if j['positive'] else '×'} / 直したほうが上の窓 {j['wins']}/{j['n']}（{j['need']} 以上）"
              f"{'○' if j['majority'] else '×'} / 2SE {2 * j['se']:.4f} を{'超える ○' if j['beyond_2se'] else '超えない ×'}"
              f" → {'良くなる' if j['pass'] else '良くなるとは言えない'}")
        print(f"    採点した行（種の平均・ずらし3通りの合計）: 今 {info['rows_a0']:,} / 直した {info['rows_c']:,} / 両方 "
              f"{info['rows_common']:,}（答えが違って外した行 {info['dropped_answer']}）")
        w.to_csv(cpath(f"windows_{model}.csv"), index=False)
    if args.dry:
        return 0
    passes = {m: r["judge"]["pass"] for m, r in summary["models"].items() if "judge" in r}
    print("\n■ 判定（§121。回す前に決めた）")
    for g, members in GROUPS.items():
        v = E146.group_verdict(passes, members)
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


def use_variant(variant: str) -> str:
    """この回の直しの組を決める（置き場も組ごとに分ける: all は e147、ほかは e147_<組>）。置き場を返す。"""
    global VARIANT, ACTIVE, CACHE
    if variant not in VARIANTS:
        raise SystemExit(f"知らない組: {variant}（{', '.join(VARIANTS)}）")
    VARIANT = variant
    ACTIVE = frozenset(VARIANTS[variant])
    CACHE = os.path.join(DATA_DIR, "oof", TAG if variant == "all" else f"{TAG}_{variant}")
    return CACHE


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験147: 学習データの4つの直しをまとめて入れると良くなるか")
    ap.add_argument("--stage", choices=("prep", "train", "all"), required=True,
                    help="all は準備（済んでいれば飛ばす）のあと続けて学習")
    ap.add_argument("--variant", choices=tuple(VARIANTS), default="all",
                    help="直しの組（all = 4点まとめて、lvs = ① だけ、cooldown = ② だけ、lvs_scalecat_split = ② を外した"
                         " ①③⑤）。置き場は組ごとに分ける")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budget", type=float, default=BUDGET_MIN, help="新しい計算を始めてよい時間（分）")
    ap.add_argument("--dry", action="store_true", help="窓と行数だけ出す（学習しない）")
    ap.add_argument("--force", action="store_true", help="準備をやり直す")
    ap.add_argument("--allow-unexplained", action="store_true",
                    help="説明のつかない違いがあっても準備を進める（違いを確かめたあとだけ）")
    args = ap.parse_args(argv)
    use_variant(args.variant)
    if args.stage == "prep":
        return prepare(args)
    if args.stage == "all":
        rc = prepare(args)
        if rc:
            return rc
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
