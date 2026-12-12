#!/usr/bin/env python3
"""
実験149: 画面の規則（基準ラベルの木3本 lgbm / xgb / cat の百分位がすべて95以上）に「直前60営業日に78週高値の更新なし」を
足すと、選ぶ銘柄の成績はどう変わるか。本番の out-of-fold で測る（学習しない）。検証だけ。本番は変えない。

いきさつ: 実験148（docs/MODEL_ADOPTION_RULES.md §122）で、ブレイクの間隔を 60営業日にして学習し直す案は判定 (i)(ii) を満たさず、
(iii)「学習はいまのまま、規則の行を間隔60 の行（D60）に絞る」が立った（lgbm 1本が95以上の規則で、1取引 +0.69% → +1.13%・
窓ごとの差 +1.05 ± 0.53pt、上 7/9）。運用者の選択（2026-12-08、AskUserQuestion）:「3本の規則で確かめる」（画面の規則は3本
すべて95以上なので）。回す前に件数だけを数えて伝えた（54か月で約250件・月4〜5件、その半分近くが直近の1窓、D60 は約54%、
差の見分けの目安 SE 約1.5pt）うえで、判定は「(iii)と同じ形で回す」（§123）。
番号: はじめ実験136（e136_rule_gap60.py・§107）として書き、公開側と番号が衝突したので 149 に振り直した（§122 の注記）。

データ
  本番の3本の out-of-fold（週次の再学習が Release data-raw に上げた fixed_return_v1_* を、research/model の meta.json の
  SHA-256 と突き合わせて読む = live_track.find_oof。合わなければ止める）。ラベルは本番の +10%（fixed_return_v1）
  D60 = いまの表（間隔20）のうち base_length が 60 を超えるか欠測の行（実験148 と同じ。間隔60 で作り直した表と同じ行）
  窓 = 本番の out-of-fold と同じ作り（36/6/6か月・エンバーゴ20営業日・ずらし0）。百分位は前向き（テスト窓より前の窓の
  out-of-fold の分布。前の窓 2つ以上。実験88・90・148 と同じ）
  規則 = 3本の前向きの百分位の最小が 95 以上。出口 = +10% の指値・届かなければ20営業日目の終値（画面と同じ）
  取引の形 = 画面と同じ（1日に3本の最小の百分位が高い順に上位2件・同点は lgbm のスコア順、3枠・先着、発火の数では見送らない）。
  条件を足すときは、D60 の行だけを候補にして同じ回し方をする（外れた行は枠を使わない）

判定（回す前に決めた。運用者の選択 2026-12-08「(iii)と同じ形で回す」）
  ① 規則の行を D60 に絞った1取引の平均が、絞らないときより高い: 窓ごとの差（A60 − A。両方に5行以上ある窓）の平均が正で、
     正の窓が過半（n//2 + 1 以上）
  ② 取引の形で、D60 に絞ったときの1取引の平均と資金全体の月が、どちらも絞らないときより下がらない
  ① と ② の両方を満たせば、規則に「直前60営業日に更新なし」を足す案を運用者に出す（本番を変えるかは運用者が決める）。
  そうでなければ足す案は出さない（結果を見せて運用者が決める）。手数料・税・すべりは含まない。
  参考（判定には使わない）: 窓で層にした並べ替え検定（D60 − D20だけ、片側 p）/ 3本の最小の百分位の帯ごとの差 /
  画面と同じ百分位（out-of-fold 全体のうちそのスコアより低い割合。後の窓の分布も使う）/ lgbm 1本の規則 / 窓ごとの件数と平均

出すもの（公開ログには件数・割合・日付・平均だけ。銘柄・1件ごとの値は出さない）
  0. 確かめ  1. 規則の行  2. 取引の形  3. 窓ごとの差・並べ替え検定  4. 判定  5. 参考

    exp=e149_rule_gap60.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402
import live_track as LT  # noqa: E402
import e41_stop_loss as E41  # noqa: E402
import e79_model_clusters as E79  # noqa: E402
import e82_and_rule_variants as E82  # noqa: E402
import e83_tp10_rule as E83  # noqa: E402
import e88_breaks_returns as E88  # noqa: E402
import e90_close_breakout as E90  # noqa: E402
import e148_cooldown60 as E148  # noqa: E402

OOF_DIR = os.path.join(lab.DATA_DIR, "oof")
TAG = "e149"
MODELS = tuple(LT.RULE_MODELS)          # 画面の規則の3本（lgbm / xgb / cat）
NEW_GAP = E148.NEW_GAP                  # 60
RULE_LINE = LT.AGREE_PCT                # 95
TP = LT.TAKE_PROFIT                     # +10%
MIN_GROUP = E82.MIN_GROUP               # 窓ごとの比較で、群に要る行（5）
N_PERM = 5000
SEED = 20261208
BANDS = ((95.0, None), (90.0, 95.0), (85.0, 90.0), (80.0, 85.0))
NEED = ("Code", "Date", "label", lab.OUTCOME, "score")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha12(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]


# --------------------------------------------------------------------------- #
# データ
# --------------------------------------------------------------------------- #
def load_prod(data_dir: str = lab.DATA_DIR, model_dir: str = LT.MODEL_DIR) -> tuple[dict, dict]:
    """本番の3本の out-of-fold（meta.json の SHA-256 と合うものだけ）。銘柄コードは文字、日付は日時にそろえる。"""
    prods, info = {}, {}
    for a in MODELS:
        try:
            p = LT.find_oof(a, data_dir, model_dir)
        except ValueError as e:
            raise SystemExit(f"{a} の本番の out-of-fold が学習のメタと合いません: {e}")
        if p is None:
            raise SystemExit(f"{a} の本番の out-of-fold がありません（{data_dir}）")
        o = pd.read_parquet(p)
        miss = [c for c in NEED if c not in o.columns]
        if miss:
            raise SystemExit(f"{a} の out-of-fold に列がありません: {miss}")
        o = o[list(NEED)].copy()
        o["Code"] = o["Code"].astype(str)
        o["Date"] = pd.to_datetime(o["Date"]).astype("datetime64[ns]")
        info[a] = {"file": os.path.basename(p), "sha": sha12(p), "rows": int(len(o)),
                   "dups": int(o.duplicated(["Code", "Date"]).sum()), "nan_scores": int(o["score"].isna().sum())}
        prods[a] = o
    return prods, info


def assign_folds(o: pd.DataFrame, folds) -> np.ndarray:
    """本番の out-of-fold の窓（テストの期間）の番号。どの窓にも入らない行は 0。"""
    d = pd.to_datetime(o["Date"]).to_numpy()
    w = np.zeros(len(o), dtype=int)
    for f in folds:
        m = (d >= np.datetime64(pd.Timestamp(f.test_start))) & (d <= np.datetime64(pd.Timestamp(f.test_end)))
        w[m] = int(f.index)
    return w


def prepare():
    """表（D60 の印）・本番の3本の out-of-fold（窓の番号付き）・日足・確かめの記録。"""
    t0 = time.time()
    fr = lab.frame(rebuild=True)
    fr["Date"] = pd.to_datetime(fr["Date"]).astype("datetime64[ns]")
    fr["Code"] = fr["Code"].astype(str)
    for c in ("label", "base_length"):
        if c not in fr.columns:
            raise SystemExit(f"表に {c} がありません")
    fr = fr.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)
    log(f"[data] lab.frame {len(fr):,}行 / {time.time()-t0:.0f}秒")
    print("\n■ 0. 確かめ")
    checks = {"population": E148.check_population(fr)}
    m60 = E148.gap_mask(fr)
    k60 = pd.MultiIndex.from_frame(fr.loc[m60, ["Code", "Date"]])

    prods, info = load_prod()
    for a in MODELS:
        x = info[a]
        print(f"  確かめ: {a} の out-of-fold {x['file']}（SHA-256 {x['sha']}…・学習のメタと一致）{x['rows']:,}行・"
              f"重複 {x['dups']}・スコアの欠測 {x['nan_scores']}")
    keys = {a: set(zip(prods[a]["Code"], prods[a]["Date"])) for a in MODELS}
    same = all(keys[a] == keys[MODELS[0]] for a in MODELS)
    print(f"  確かめ: 3本の行（銘柄×日付）が同じ → {'同じ' if same else '違う（3本そろう行だけを使う）'}")

    base = prods["lgbm"]
    ft_keys = pd.MultiIndex.from_frame(fr[["Code", "Date"]])
    in_ds = pd.MultiIndex.from_frame(base[["Code", "Date"]]).isin(ft_keys)
    j = base.merge(fr[["Code", "Date", "label"]].rename(columns={"label": "label_ds"}), on=["Code", "Date"], how="inner")
    lab_ok = int((j["label"].astype(float) == j["label_ds"].astype(float)).sum())
    print(f"  確かめ: out-of-fold の行のうち表にある行 {int(in_ds.sum()):,} / {len(base):,}（無い行は使わない）・"
          f"ラベルの一致 {lab_ok:,} / {len(j):,}")

    folds = E41.folds_for(fr["Date"], 0)
    for a in MODELS:
        o = prods[a]
        o = o[pd.MultiIndex.from_frame(o[["Code", "Date"]]).isin(ft_keys)].copy()
        o["fold"] = assign_folds(o, folds)
        prods[a] = o.reset_index(drop=True)
    w = prods["lgbm"]["fold"].to_numpy()
    print(f"  確かめ: 本番の窓（36/6/6か月・ずらし0）に入らない行 {int((w == 0).sum())}（0 のはず）・"
          f"窓 {int(w[w > 0].min()) if (w > 0).any() else 0}〜{int(w.max()) if len(w) else 0}")
    for a in MODELS:
        prods[a] = prods[a][prods[a]["fold"] > 0].reset_index(drop=True)

    t0 = time.time()
    bars = LT.load_bars(lab.DATA_DIR, start=base["Date"].min() - pd.Timedelta(days=10))
    bars["Date"] = pd.to_datetime(bars["Date"]).astype("datetime64[ns]")
    ex, chk = E83.attach_exits(prods["lgbm"][["Code", "Date", lab.OUTCOME]], bars, targets=(TP,))
    exit_ok = chk["hold5_match"] == chk["hold5_both"] and chk["order_violations"] == 0
    print(f"  確かめ: 出口の5日平均と {lab.OUTCOME} の一致 {chk['hold5_match']:,} / {chk['hold5_both']:,}行・到達の順序の"
          f"食い違い {chk['order_violations']} → {'一致' if exit_ok else '合わない'}（{time.time()-t0:.0f}秒）")
    if not exit_ok:
        raise SystemExit("出口が ret_o1_20 と合わない（日足と表の対応を確かめる）")
    checks.update({"models": info, "same_rows": bool(same), "in_dataset": int(in_ds.sum()), "oof_rows": int(len(base)),
                   "label_match": lab_ok, "label_rows": int(len(j)), "outside_windows": int((w == 0).sum()),
                   "exits": chk})
    return fr, prods, k60, bars, checks


# --------------------------------------------------------------------------- #
# 規則の表
# --------------------------------------------------------------------------- #
def screen_frame(prods: dict, pop_frame: pd.DataFrame, bars: pd.DataFrame, ck: pd.MultiIndex) -> pd.DataFrame:
    """
    E90.rule_frame と同じ表を、画面と同じ百分位（out-of-fold 全体のうち、そのスコアより低い割合。live_track.pct_of）で
    作る。すべての窓の行が入る（後の窓の分布も使うので参考）。
    """
    algos = [a for a in E90.JUDGE_ALGOS if a in prods]
    o = None
    for a in algos:
        x = prods[a][["Code", "Date", "fold", "label", lab.OUTCOME, "score"]].rename(columns={"score": f"score_{a}"})
        x[f"pct_{a}"] = LT.pct_of(x[f"score_{a}"].to_numpy(dtype=float), x[f"score_{a}"].to_numpy(dtype=float))
        if o is None:
            o = x
        else:
            o = o.merge(x[["Code", "Date", "fold", f"score_{a}", f"pct_{a}"]], on=["Code", "Date", "fold"], how="inner")
    o = o.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)
    o["min_K15"] = o[[f"pct_{a}" for a in algos]].min(axis=1)
    o["score"] = o[f"score_{'lgbm' if 'lgbm' in algos else algos[0]}"]
    nb = pop_frame.groupby("Date").size()
    o["n_break"] = o["Date"].map(nb).fillna(0).astype(int)
    o, _ = E83.attach_exits(o, bars, targets=(TP,))
    o["common"] = E90.in_keys(o, ck)
    o["window"] = o["fold"].astype(int)
    return o


def measure(ft: pd.DataFrame, bar_days, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """規則の行（全体・D60・D20だけ）、取引の形（絞らない・D60 に絞る）、窓ごとの差、並べ替え検定、帯ごとの差。"""
    months = E82.n_months(ft)        # 実験90・148 と同じ数え方（候補のある月）。D60 に絞った取引の形も同じ分母
    rule = ft[ft["min_K15"].to_numpy(dtype=float) >= RULE_LINE]
    c = rule["common"].to_numpy(dtype=bool)
    rec = {"rows": int(len(ft)), "windows": sorted(int(w) for w in ft["window"].unique()), "months": months,
           "d60_share": float(ft["common"].mean()) if len(ft) else float("nan"),
           "rule": E90.rule_stats(rule, months), "rule60": E90.rule_stats(rule[c], months),
           "rule20": E90.rule_stats(rule[~c], months),
           "trade": E90.trade_form(ft, bar_days, months),
           "trade60": E90.trade_form(ft[ft["common"].to_numpy(dtype=bool)], bar_days, months)}
    rec["pairs"] = {"A60-A": E90.paired_windows(rec["rule"], rec["rule60"]),
                    "A60-A20": E90.paired_windows(rec["rule20"], rec["rule60"])}
    v = pd.to_numeric(rule["tp10c"], errors="coerce").to_numpy(dtype=float)
    p = E88.strat_perm(v, ~c, rule["window"].to_numpy(), n_perm=n_perm, seed=seed)
    # strat_perm の D は「印の側 − 残り」= D20だけ − D60。p_less が小さいほど D60 の側が良い（片側）
    rec["perm"] = {"diff": -p["D"] if np.isfinite(p["D"]) else float("nan"), "p_one": p["p_less"], "p_two": p["p_two"],
                   "n60": p["n_no"], "n20": p["n_yes"], "strata": p.get("strata_used", 0)}
    bands = []
    mk = ft["min_K15"].to_numpy(dtype=float)
    for lo, hi in BANDS:
        m = (mk >= lo) & ((mk < hi) if hi is not None else True)
        g = ft[m]
        gc = g["common"].to_numpy(dtype=bool)
        r = pd.to_numeric(g["tp10c"], errors="coerce").to_numpy(dtype=float)
        a60, a20 = r[gc & np.isfinite(r)], r[~gc & np.isfinite(r)]
        bands.append({"lo": lo, "hi": hi, "n": int(np.isfinite(r).sum()), "n60": int(len(a60)), "n20": int(len(a20)),
                      "m60": float(a60.mean()) if len(a60) else float("nan"),
                      "m20": float(a20.mean()) if len(a20) else float("nan")})
    rec["bands"] = bands
    return rec


def judge(rec: dict) -> dict:
    """回す前に決めた判定（実験148 の (iii) と同じ形）。"""
    d = rec["pairs"]["A60-A"]
    one = bool(d.get("n") and np.isfinite(d["mean"]) and d["mean"] > 0 and d["wins"] >= d["n"] // 2 + 1)
    t, t60 = rec["trade"], rec["trade60"]
    vals = (t.get("mean"), t60.get("mean"), t.get("capital_pm"), t60.get("capital_pm"))
    two = bool(t.get("n") and t60.get("n") and all(v is not None and np.isfinite(v) for v in vals)
               and t60["mean"] >= t["mean"] and t60["capital_pm"] >= t["capital_pm"])
    return {"one": one, "two": two, "pass": bool(one and two)}


def verdict_message(v: dict) -> str:
    if v["pass"]:
        return (f"① と ② を満たす → 規則に「直前{NEW_GAP}営業日に更新なし」を足す案を運用者に出す"
                "（本番を変えるかは運用者が決める）")
    return "① と ② の両方は満たさない → 足す案は出さない（結果を見せて運用者が決める。本番は変えない）"


# --------------------------------------------------------------------------- #
# 報告
# --------------------------------------------------------------------------- #
def _f(x, fmt="{:+.2f}") -> str:
    return "—" if x is None or not np.isfinite(x) else fmt.format(x)


def _p(x) -> str:
    """% を付けた値（欠測は — だけ）。"""
    t = _f(x)
    return t if t == "—" else t + "%"


def stat_line(name: str, s: dict, width: int = 34) -> str:
    return (f"  {LT._l(name, width)}{s['n']:>6,}  {_f(s.get('per_month'), '{:6.1f}'):>6}  {_p(s['mean']):>8}  "
            f"{_p(s['med']):>8}  {_f(s['se'], '{:.2f}'):>5}  {_f(s['win'], '{:.1f}')+'%':>6}  "
            f"{_f(s['hit'], '{:.1f}')+'%':>6}  {_f(s['bad10'], '{:.1f}')+'%':>6}")


def trade_line(name: str, s: dict, width: int = 34) -> str:
    return (f"  {LT._l(name, width)}{s['n']:>6,}  {_p(s['mean']):>8}  {_p(s['med']):>8}  "
            f"{_f(s['se'], '{:.2f}'):>5}  {_f(s['win'], '{:.1f}')+'%':>6}  {_f(s['hit'], '{:.1f}')+'%':>6}  "
            f"{_f(s['bad10'], '{:.1f}')+'%':>6}  {_p(s.get('capital_pm')):>8}")


def pair_text(d: dict) -> str:
    return E79.fmt_s(d) if d.get("n") else "—（両方に5行以上ある窓が無い）"


def head_stats() -> str:
    return (f"  {LT._l('', 34)}{'件数':>6}  {'月あたり':>6}  {'1取引':>8}  {'中央':>8}  {'SE':>5}  {'勝率':>6}  "
            f"{'到達':>6}  {'−10%割れ':>6}")


def head_trade() -> str:
    return (f"  {LT._l('', 34)}{'件数':>6}  {'1取引':>8}  {'中央':>8}  {'SE':>5}  {'勝率':>6}  {'到達':>6}  "
            f"{'−10%割れ':>6}  {'資金の月':>8}")


def window_rows(ft: pd.DataFrame) -> list:
    rule = ft[ft["min_K15"].to_numpy(dtype=float) >= RULE_LINE]
    out = []
    for w, g in rule.groupby("window"):
        r = pd.to_numeric(g["tp10c"], errors="coerce")
        c = g["common"].to_numpy(dtype=bool)
        d = pd.to_datetime(g["Date"])
        out.append({"window": int(w), "start": str(d.min().date()), "end": str(d.max().date()), "n": int(r.notna().sum()),
                    "n60": int(r[c].notna().sum()), "m": float(r.mean()), "m60": float(r[c].mean()) if c.any() else
                    float("nan"), "m20": float(r[~c].mean()) if (~c).any() else float("nan")})
    return out


def report(rec: dict, ref: dict) -> dict:
    main = rec
    period = f"窓 {main['windows'][0]}〜{main['windows'][-1]}・{main['months']}か月" if main["windows"] else "窓なし"
    print(f"\n■ 1. 規則の行（3本 {' / '.join(MODELS)} の前向きの百分位がすべて {RULE_LINE:g} 以上。{period}。"
          f"+{TP:g}% の指値・届かなければ20営業日目の終値。手数料・税・すべりは含まない。D60 の行 = 直前{NEW_GAP}営業日に"
          f"更新なし、D20 だけの行 = 直前の更新が21〜{NEW_GAP}営業日前）")
    print(f"  前向きの百分位が付く行 {main['rows']:,}（うち D60 {main['d60_share']*100:.1f}%）")
    print(head_stats())
    print(stat_line("A 規則の行（いま）", main["rule"]))
    print(stat_line("A60 うち D60 の行", main["rule60"]))
    print(stat_line("　　うち D20 だけの行", main["rule20"]))

    print("\n■ 2. 取引の形（画面と同じ: 1日に上位2件・3枠・先着・発火の数では見送らない。「資金の月」= 資金全体に対する月の平均）")
    print(head_trade())
    print(trade_line("絞らない（いまの規則）", main["trade"]))
    print(trade_line("D60 に絞る", main["trade60"]))

    print(f"\n■ 3. 窓ごとの差（規則の行の1取引の平均。両方に {MIN_GROUP}行以上ある窓）と並べ替え検定")
    print(f"  A60 − A    {pair_text(main['pairs']['A60-A'])}")
    print(f"  A60 − A20  {pair_text(main['pairs']['A60-A20'])}（参考）")
    p = main["perm"]
    print(f"  並べ替え検定（参考。窓で層にして D60 の印を並べ替え {N_PERM}回）: D60 − D20だけ {_f(p['diff'])}pt"
          f"（D60 {p['n60']}件・D20だけ {p['n20']}件・層 {p['strata']}）片側 p {_f(p['p_one'], '{:.3f}')}・"
          f"両側 p {_f(p['p_two'], '{:.3f}')}")

    v = judge(main)
    d = main["pairs"]["A60-A"]
    t, t60 = main["trade"], main["trade60"]
    print("\n■ 4. 判定（回す前に決めた読み方。運用者の選択 2026-12-08「(iii)と同じ形で回す」）")
    need = d["n"] // 2 + 1 if d.get("n") else 0
    print(f"  ① A60 − A: {pair_text(d)}・正の窓 {need} 以上が要る → {'○' if v['one'] else '×'}")
    print(f"  ② 取引の形: 1取引 {_f(t['mean'])}% → {_f(t60['mean'])}%・資金の月 {_f(t.get('capital_pm'))}% → "
          f"{_f(t60.get('capital_pm'))}%（件数 {t['n']} → {t60['n']}）→ {'○' if v['two'] else '×'}")
    v["message"] = verdict_message(v)
    print(f"  → {v['message']}")

    print("\n■ 5. 参考（判定には使わない）")
    print("  (a) 3本の最小の百分位の帯ごと（前向き）の1取引の平均: D60 / D20だけ / 差")
    for b in main["bands"]:
        name = f"{b['lo']:g}以上" if b["hi"] is None else f"{b['lo']:g}〜{b['hi']:g}"
        diff = b["m60"] - b["m20"] if np.isfinite(b["m60"]) and np.isfinite(b["m20"]) else float("nan")
        print(f"    {LT._l(name, 10)} {b['n']:>6,}件  D60 {b['n60']:>5,}件 {_p(b['m60']):>8}  D20だけ "
              f"{b['n20']:>5,}件 {_p(b['m20']):>8}  差 {_f(diff)}pt")
    for key, title in (("screen", "(b) 画面と同じ百分位（out-of-fold 全体。後の窓の分布も使う）"),
                       ("lgbm", "(c) lgbm 1本が95以上（前向き。実験148 の A に近い形・本番の lgbm）")):
        r = ref.get(key)
        if not r:
            continue
        per = f"窓 {r['windows'][0]}〜{r['windows'][-1]}・{r['months']}か月" if r["windows"] else ""
        print(f"  {title}（{per}）")
        print(head_stats())
        print(stat_line("  規則の行", r["rule"]))
        print(stat_line("  うち D60 の行", r["rule60"]))
        print(stat_line("  うち D20 だけの行", r["rule20"]))
        print(head_trade())
        print(trade_line("  取引の形・絞らない", r["trade"]))
        print(trade_line("  取引の形・D60 に絞る", r["trade60"]))
        print(f"    A60 − A {pair_text(r['pairs']['A60-A'])} / 並べ替え検定 D60 − D20だけ {_f(r['perm']['diff'])}pt・"
              f"片側 p {_f(r['perm']['p_one'], '{:.3f}')} / 判定の形に当てると {verdict_message(judge(r))}")
    print("  (d) 窓ごとの規則の行（前向き）: 窓 期間 件数（うち D60）平均 / D60 / D20だけ")
    for x in main["window_rows"]:
        print(f"    {x['window']:>3}  {x['start']}〜{x['end']}  {x['n']:>4}（{x['n60']:>3}）  {_p(x['m']):>8}  "
              f"{_p(x['m60']):>8}  {_p(x['m20']):>8}")
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="実験149: 画面の規則に「直前60営業日に更新なし」を足す（本番の out-of-fold で）")
    ap.add_argument("--perm", type=int, default=N_PERM)
    args = ap.parse_args(argv)
    t00 = time.time()
    print("=" * 78)
    print(f"実験149 画面の規則（{' / '.join(MODELS)} がすべて {RULE_LINE:g} 以上）に「直前{NEW_GAP}営業日に更新なし」を"
          "足したら（本番の out-of-fold・学習しない・本番は変えない）")
    print("=" * 78)
    fr, prods, k60, bars, checks = prepare()
    bar_days = list(pd.to_datetime(np.sort(bars["Date"].unique())))
    pop = fr[["Code", "Date"]]
    ft = E90.rule_frame(prods, pop, bars, k60)
    main_rec = measure(ft, bar_days, n_perm=args.perm)
    main_rec["window_rows"] = window_rows(ft)
    ref = {"screen": measure(screen_frame(prods, pop, bars, k60), bar_days, n_perm=args.perm),
           "lgbm": measure(E90.rule_frame({"lgbm": prods["lgbm"]}, pop, bars, k60), bar_days, n_perm=args.perm)}
    v = report(main_rec, ref)
    os.makedirs(OOF_DIR, exist_ok=True)
    out = os.path.join(OOF_DIR, f"{TAG}_summary.json")

    def conv(o):
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"verdict": v, "main": main_rec, "ref": ref, "checks": checks}, fh, ensure_ascii=False, indent=1,
                  default=conv)
    log(f"記録: {out} / 全体 {time.time()-t00:.0f}秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
