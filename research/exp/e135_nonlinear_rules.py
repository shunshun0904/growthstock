#!/usr/bin/env python3
"""E135: non-linear rules for tail events (model scores x valuation x context).

Opt-in research. Reads the private outputs of E134 (frame.parquet, scores.parquet). Nothing in production changes.
Targets are tail-event probabilities, not means:
  G = the 20-day max close reaches +10% over the next-open entry (future_rise >= 0.10)
  L = 20-day close return <= -10% (ret_c20 <= -0.10)
Discovery uses 2020-2023 only; 2024-2026 is held out to check every rule found.
Methods: SHAP interaction values (LightGBM), shallow decision trees, beam-search subgroup discovery with a
shuffled-target null, and kernel-smoothed 2D probability surfaces.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exp"))
from e134_value_model_atlas import setup_matplotlib  # noqa: E402

TRAIN = (2020, 2023)
TEST = (2024, 2026)
FEATS = {  # column -> label
    "p_class10": "+10%分類の日内順位", "p_class15": "+15%分類の日内順位", "p_ltr": "ランキングの日内順位",
    "disagree": "ランキング−+15%分類(順位差)",
    "p_ri": "RIM割安(日内順位)", "ri_unc": "RIM幅(std/株価)", "p_ddm": "DDM割安(日内順位)",
    "p_bp": "B/P(日内順位)", "p_ep": "E/P(日内順位)", "p_div": "配当利回り(日内順位)", "missing_tv_ri": "RIM算出不可",
    "tv_beta": "β", "log_market_cap_r": "時価総額(順位)", "log_trading_value_r": "流動性(順位)",
    "vol_20d_r": "ボラ20日(順位)", "ret_20d_r": "直近20日上昇(順位)", "max_dd_120": "120日最大DD",
    "base_length": "ベース期間", "break_margin": "ブレイク幅", "eps_growth_sym_q0_r": "EPS成長(順位)",
    "sales_growth_sym_q0_r": "売上成長(順位)", "days_since_disc": "決算からの日数",
    "topix_ret_20": "TOPIX20日", "growth250_ret_20": "グロース250 20日",
}
EVENTS = {"G": "+10%到達", "L": "20日後−10%以下"}


def build(out):
    f = pd.read_parquet(out / "frame.parquet")
    s = pd.read_parquet(out / "scores.parquet")
    f["Code"] = f.Code.astype(str); s["Code"] = s.Code.astype(str)
    d = f.merge(s, on=["Code", "Date"])
    d["year"] = d.Date.dt.year
    d = d[d.year.between(TRAIN[0], TEST[1]) & d.ret_c20.notna() & d.future_rise.notna()].copy()
    pct = lambda c: d.groupby("Date")[c].rank(pct=True, method="average")
    for t in ["class10", "class15", "ltr"]:
        d["p_" + t] = pct("score_" + t)
    d["disagree"] = d.p_ltr - d.p_class15
    for k, c in [("ri", "tv_ri_median_rel"), ("ddm", "tv_ddm_median_rel"), ("bp", "tv_book_yield"),
                 ("ep", "tv_earnings_yield"), ("div", "tv_div_yield")]:
        d["p_" + k] = pct(c)
    d["ri_unc"] = d.tv_ri_std_rel
    d["G"] = (d.future_rise >= .10).astype(int)
    d["L"] = (d.ret_c20 <= -.10).astype(int)
    d["A"] = d.G - d.L  # +1 reached +10% without ending <= -10%, -1 crash, 0 neither (or both)
    d["split"] = np.where(d.year <= TRAIN[1], "train", "test")
    return d


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ------------------------------------------------------------------ subgroup discovery
def conditions(train, feats, nb=5):
    """Interval conditions on quintile edges learned on TRAIN (low tail, high tail, middle bands)."""
    conds = []
    for c in feats:
        x = train[c].dropna()
        if x.nunique() <= 2:
            for v in sorted(x.unique()):
                conds.append((c, "==", float(v)))
            continue
        q = np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)))
        for i in range(1, len(q) - 1):
            conds.append((c, "<=", float(q[i]))); conds.append((c, ">", float(q[i])))
        for i in range(1, len(q) - 2):
            conds.append((c, "in", (float(q[i]), float(q[i + 1]))))
    return conds


def mask(df, cond):
    c, op, v = cond
    x = df[c]
    if op == "<=":
        return (x <= v).to_numpy()
    if op == ">":
        return (x > v).to_numpy()
    if op == "==":
        return (x == v).to_numpy()
    return ((x > v[0]) & (x <= v[1])).to_numpy()


def beam(train, y, conds, depth=3, width=40, min_support=.02):
    """WRAcc beam search; returns best rules (as tuples of condition indexes)."""
    n = len(train); base = y.mean()
    M = np.column_stack([mask(train, c) for c in conds])
    def q(m):
        k = m.sum()
        if k < min_support * n:
            return -np.inf
        return k / n * (y[m].mean() - base)
    beamset = [((), np.ones(n, bool))]
    found = {}
    for _ in range(depth):
        cand = []
        for rule, m in beamset:
            used = {conds[i][0] for i in rule}
            for j in range(len(conds)):
                if conds[j][0] in used:
                    continue
                mm = m & M[:, j]
                key = tuple(sorted(rule + (j,)))
                if key in found:
                    continue
                v = q(mm); found[key] = v
                if np.isfinite(v):
                    cand.append((v, key, mm))
        cand.sort(key=lambda x: -x[0])
        beamset = [(k, m) for _, k, m in cand[:width]]
    best = sorted(((v, k) for k, v in found.items() if np.isfinite(v)), key=lambda x: -x[0])
    return best


def describe(rule, conds):
    out = []
    for i in rule:
        c, op, v = conds[i]
        name = FEATS.get(c, c)
        fmt = lambda a: f"{a:.2f}" if abs(a) < 100 else f"{a:.0f}"
        out.append(f"{name}≤{fmt(v)}" if op == "<=" else f"{name}>{fmt(v)}" if op == ">" else
                   (f"{name}={int(v)}" if op == "==" else f"{fmt(v[0])}<{name}≤{fmt(v[1])}"))
    return " かつ ".join(out)


def discover(d, ev, args, rng):
    tr, te = d[d.split == "train"], d[d.split == "test"]
    feats = list(FEATS)
    conds = conditions(tr, feats)
    y = tr[ev].to_numpy()
    best = beam(tr, y, conds, depth=args.depth, width=args.width)
    # null: same search on a target shuffled within date -> how large does WRAcc get by chance?
    null = []
    for _ in range(args.null):
        ys = tr.groupby("Date")[ev].transform(lambda s: rng.permutation(s.to_numpy())).to_numpy()
        nb = beam(tr, ys, conds, depth=args.depth, width=max(10, args.width // 4))
        null.append(nb[0][0] if nb else 0)
    thr = float(np.quantile(null, .95)) if null else -np.inf
    rows, seen = [], []
    for v, rule in best:
        if len(rows) >= args.top:
            break
        mt = np.logical_and.reduce([mask(tr, conds[i]) for i in rule])
        # skip near-duplicates (Jaccard > .7 with a kept rule on train)
        if any((mt & s).sum() / max(1, (mt | s).sum()) > .7 for s in seen):
            continue
        seen.append(mt)
        me = np.logical_and.reduce([mask(te, conds[i]) for i in rule])
        nt, ne = int(mt.sum()), int(me.sum())
        if ev == "A":
            # report the two tails separately; "lift" = (P(G)-P(L)) inside minus outside-the-rule base
            rows.append({"event": ev, "rule": describe(rule, conds), "len": len(rule), "wracc": v, "null95": thr,
                         "train_n": nt, "train_G": tr.loc[mt, "G"].mean(), "train_L": tr.loc[mt, "L"].mean(),
                         "test_n": ne, "test_G": te.loc[me, "G"].mean(), "test_L": te.loc[me, "L"].mean(),
                         "test_G_ci": wilson(int(te.loc[me, "G"].sum()), ne), "test_L_ci": wilson(int(te.loc[me, "L"].sum()), ne),
                         "base_G": te.G.mean(), "base_L": te.L.mean(),
                         "years_better": int((d.assign(m=np.logical_and.reduce([mask(d, conds[i]) for i in rule]))
                                              .pipe(lambda z: z[z.m].groupby("year").A.mean() > z.groupby("year").A.mean())).sum())})
            continue
        kt = int(tr.loc[mt, ev].sum())
        ke = int(te.loc[me, ev].sum())
        lo, hi = wilson(ke, ne)
        other = "L" if ev == "G" else "G"
        yrs = d.assign(m=np.logical_and.reduce([mask(d, conds[i]) for i in rule]))
        by = yrs[yrs.m].groupby("year")[ev].mean() / d.groupby("year")[ev].mean()
        rows.append({"event": ev, "rule": describe(rule, conds), "len": len(rule), "wracc": v, "null95": thr,
                     "train_n": nt, "train_rate": kt / nt, "train_base": tr[ev].mean(), "train_lift": kt / nt / tr[ev].mean(),
                     "test_n": ne, "test_rate": ke / ne if ne else np.nan, "test_base": te[ev].mean(),
                     "test_lift": (ke / ne / te[ev].mean()) if ne else np.nan, "test_ci_lo": lo, "test_ci_hi": hi,
                     "test_other_rate": te.loc[me, other].mean() if ne else np.nan, "test_other_base": te[other].mean(),
                     "years_lift_gt1": int((by > 1).sum()), "years": int(by.notna().sum()),
                     **{f"lift_{int(y)}": v for y, v in by.items()}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e134", type=Path, required=True, help="E134 output dir (private)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--width", type=int, default=40)
    ap.add_argument("--null", type=int, default=20)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    fig_dir = args.output / "figures"; fig_dir.mkdir(exist_ok=True)
    plt = setup_matplotlib()
    rng = np.random.default_rng(135)
    d = build(args.e134)
    tr, te = d[d.split == "train"], d[d.split == "test"]
    res = {"train_rows": len(tr), "test_rows": len(te), "base": {e: {"train": tr[e].mean(), "test": te[e].mean()} for e in EVENTS}}
    feats = list(FEATS)

    # 1. SHAP interaction values ------------------------------------------------------------
    import lightgbm as lgb
    import shap
    inter = {}
    for ev in EVENTS:
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=80,
                               subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1, random_state=0)
        m.fit(tr[feats], tr[ev])
        from sklearn.metrics import roc_auc_score
        res.setdefault("lgbm_auc", {})[ev] = {"train": roc_auc_score(tr[ev], m.predict_proba(tr[feats])[:, 1]),
                                              "test": roc_auc_score(te[ev], m.predict_proba(te[feats])[:, 1])}
        samp = tr.sample(min(4000, len(tr)), random_state=0)
        iv = shap.TreeExplainer(m).shap_interaction_values(samp[feats])
        iv = iv[1] if isinstance(iv, list) else iv
        a = np.abs(iv).mean(axis=0)
        main_eff = np.diag(a).copy(); np.fill_diagonal(a, 0)
        pairs = sorted(((a[i, j] * 2, feats[i], feats[j]) for i in range(len(feats)) for j in range(i + 1, len(feats))), reverse=True)[:12]
        inter[ev] = {"main": sorted(zip(main_eff, feats), reverse=True)[:12], "pairs": pairs}
        # heat map of interaction strength
        fig, ax = plt.subplots(figsize=(11, 9.5))
        im = ax.imshow(a, cmap="magma")
        ax.set_xticks(range(len(feats)), [FEATS[f] for f in feats], rotation=75, fontsize=7)
        ax.set_yticks(range(len(feats)), [FEATS[f] for f in feats], fontsize=7); ax.grid(False)
        fig.colorbar(im, ax=ax, label="|SHAP交互作用|の平均")
        ax.set_title(f"SHAP交互作用の強さ: {EVENTS[ev]}(2020〜2023で学習)")
        fig.tight_layout(); fig.savefig(fig_dir / f"21_shap_interaction_{ev}.png"); plt.close(fig)
        # dependence plots for top 4 pairs: colour = second feature
        fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
        for ax, (_, f1, f2) in zip(axes, pairs[:4]):
            i, j = feats.index(f1), feats.index(f2)
            x = samp[f1].to_numpy(); c = samp[f2].to_numpy()
            ok = np.isfinite(x) & np.isfinite(c)
            lo_, hi_ = np.nanpercentile(c[ok], [5, 95])
            sc = ax.scatter(x[ok], 2 * iv[ok, i, j], c=np.clip(c[ok], lo_, hi_), s=5, cmap="coolwarm", alpha=.7)
            fig.colorbar(sc, ax=ax, label=FEATS[f2]); ax.axhline(0, color="black", lw=.6)
            ax.set_xlabel(FEATS[f1]); ax.set_ylabel("交互作用の寄与(log-odds)")
            ax.set_title(f"{FEATS[f1]} × {FEATS[f2]}", fontsize=9)
        fig.suptitle(f"上位の交互作用ペア: {EVENTS[ev]}"); fig.tight_layout()
        fig.savefig(fig_dir / f"22_shap_pairs_{ev}.png"); plt.close(fig)
    res["shap"] = {ev: {"main": [(FEATS[f], float(v)) for v, f in x["main"]],
                        "pairs": [(FEATS[a_], FEATS[b_], float(v)) for v, a_, b_ in x["pairs"]]} for ev, x in inter.items()}

    # 2. shallow decision trees, leaves checked on the held-out years -----------------------
    from sklearn.tree import DecisionTreeClassifier, plot_tree
    leaf_rows = []
    for ev in EVENTS:
        X = tr[feats].fillna(-999); Xe = te[feats].fillna(-999)
        t = DecisionTreeClassifier(max_depth=4, min_samples_leaf=int(.02 * len(tr)), random_state=0).fit(X, tr[ev])
        lt, le = t.apply(X), t.apply(Xe)
        for leaf in np.unique(lt):
            a_, b_ = lt == leaf, le == leaf
            ke, ne = int(te.loc[b_, ev].sum()), int(b_.sum())
            leaf_rows.append({"event": ev, "leaf": int(leaf), "train_n": int(a_.sum()), "train_lift": tr.loc[a_, ev].mean() / tr[ev].mean(),
                              "test_n": ne, "test_lift": (ke / ne / te[ev].mean()) if ne else np.nan,
                              "test_ci": wilson(ke, ne)})
        fig, ax = plt.subplots(figsize=(26, 10))
        plot_tree(t, feature_names=[FEATS[f] for f in feats], filled=True, impurity=False, proportion=True,
                  class_names=["なし", EVENTS[ev]], fontsize=7, ax=ax, precision=2)
        ax.set_title(f"決定木(深さ4、2020〜2023で学習): {EVENTS[ev]}")
        fig.tight_layout(); fig.savefig(fig_dir / f"23_tree_{ev}.png"); plt.close(fig)
    leaves = pd.DataFrame(leaf_rows); leaves.to_csv(args.output / "tree_leaves.csv", index=False)
    lv = leaves.dropna(subset=["test_lift"])
    res["tree_leaf_lift_corr"] = {ev: float(np.corrcoef(g.train_lift, g.test_lift)[0, 1]) for ev, g in lv.groupby("event")}

    # 3. subgroup discovery with a shuffled-target null --------------------------------------
    rules = pd.concat([discover(d, ev, args, rng) for ev in EVENTS], ignore_index=True)
    rules.to_csv(args.output / "rules.csv", index=False)
    asym = discover(d, "A", args, rng)
    asym.to_csv(args.output / "rules_asym.csv", index=False)
    # also with volatility/drawdown/momentum held out of the search, to see what remains beyond "volatile = both tails"
    keep = dict(FEATS)
    for c in ["vol_20d_r", "max_dd_120", "tv_beta", "ret_20d_r"]:
        FEATS.pop(c)
    asym_nv = discover(d, "A", args, rng)
    asym_nv.to_csv(args.output / "rules_asym_novol.csv", index=False)
    FEATS.clear(); FEATS.update(keep)

    # 4. 2D kernel-smoothed probability surfaces ---------------------------------------------
    def surface(df, x, y, ev, bw=.08, n=41):
        gx = np.linspace(0, 1, n); gy = np.linspace(0, 1, n)
        xx, yy = np.meshgrid(gx, gy)
        X_, Y_, Z_ = df[x].to_numpy(), df[y].to_numpy(), df[ev].to_numpy()
        ok = np.isfinite(X_) & np.isfinite(Y_)
        X_, Y_, Z_ = X_[ok], Y_[ok], Z_[ok]
        w = np.exp(-((xx.ravel()[:, None] - X_) ** 2 + (yy.ravel()[:, None] - Y_) ** 2) / (2 * bw * bw))
        p = (w @ Z_) / w.sum(axis=1); dens = w.sum(axis=1)
        return gx, gy, p.reshape(n, n) / df[ev].mean(), dens.reshape(n, n)
    pairs2d = [("p_ri", "p_ltr"), ("p_ri", "p_class15"), ("p_class15", "p_ltr"), ("p_ri", "vol_20d_r"),
               ("p_ri", "ret_20d_r"), ("p_ri", "log_market_cap_r")]
    for ev in EVENTS:
        fig, axes = plt.subplots(2, len(pairs2d), figsize=(4 * len(pairs2d), 7.6))
        for col, (x, y) in enumerate(pairs2d):
            for row, (part, name) in enumerate([(tr, "2020〜23"), (te, "2024〜26")]):
                gx, gy, P, D = surface(part, x, y, ev)
                P = np.where(D > np.quantile(D, .05), P, np.nan)
                ax = axes[row, col]
                im = ax.contourf(gx, gy, P, levels=np.linspace(.4, 1.8, 15), cmap="RdBu_r" if ev == "L" else "RdBu", extend="both")
                ax.contour(gx, gy, P, levels=[1.0], colors="black", linewidths=.8)
                ax.set_xlabel(FEATS[x], fontsize=8); ax.set_ylabel(FEATS[y], fontsize=8); ax.grid(False)
                ax.set_title(f"{name}", fontsize=9)
        fig.colorbar(im, ax=axes, label=f"{EVENTS[ev]}の確率 ÷ 全体の確率(リフト)", shrink=.8)
        fig.suptitle(f"非線形の確率曲面(カーネル平滑、帯域0.08): {EVENTS[ev]}  上段=探索期間 下段=検証期間")
        fig.savefig(fig_dir / f"24_surface_{ev}.png", bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(2, len(pairs2d), figsize=(4 * len(pairs2d), 7.6))
    for col, (x, y) in enumerate(pairs2d):
        for row, (part, name) in enumerate([(tr, "2020〜23"), (te, "2024〜26")]):
            gx, gy, PG, D = surface(part, x, y, "G"); _, _, PL, _ = surface(part, x, y, "L")
            R = np.log2((PG * part.G.mean()) / (PL * part.L.mean()) / (part.G.mean() / part.L.mean()))
            R = np.where(D > np.quantile(D, .05), R, np.nan)
            ax = axes[row, col]
            im = ax.contourf(gx, gy, R, levels=np.linspace(-1.2, 1.2, 13), cmap="RdBu", extend="both")
            ax.contour(gx, gy, R, levels=[0], colors="black", linewidths=.8)
            ax.set_xlabel(FEATS[x], fontsize=8); ax.set_ylabel(FEATS[y], fontsize=8); ax.grid(False); ax.set_title(name, fontsize=9)
    fig.colorbar(im, ax=axes, label="log2( P(+10%到達)/P(−10%以下) ÷ 全体の比 )", shrink=.8)
    fig.suptitle("非対称性の曲面: 青=上振れが下振れより出やすい、赤=逆  上段=探索 下段=検証")
    fig.savefig(fig_dir / "24_surface_asym.png", bbox_inches="tight"); plt.close(fig)

    # 5. rule chart: train vs test lift ------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    for ax, ev in zip(axes, EVENTS):
        r = rules[rules.event == ev].reset_index(drop=True)
        y_ = np.arange(len(r))[::-1]
        ax.errorbar(r.test_lift, y_, xerr=[r.test_lift - r.test_ci_lo / r.test_base, r.test_ci_hi / r.test_base - r.test_lift],
                    fmt="o", color="#2f6db3", label="検証 2024〜26(95%CI)")
        ax.scatter(r.train_lift, y_, marker="x", color="#d9822b", label="探索 2020〜23")
        ax.axvline(1, color="black", lw=.8)
        ax.set_yticks(y_, [f"{t}  (n={n})" for t, n in zip(r.rule, r.test_n)], fontsize=7)
        ax.set_xlabel("リフト(条件内の確率 ÷ 全体の確率)"); ax.set_title(f"ルール探索の上位: {EVENTS[ev]}"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "25_rules.png"); plt.close(fig)

    # 6. regions read off the 2D surfaces (round thresholds; chosen after viewing the surfaces) ----
    R = {"モデル不一致: +15%分類高・ランキング低": (d.p_class15 >= .6) & (d.p_ltr <= .4),
         "モデル一致: +15%分類高・ランキング高": (d.p_class15 >= .6) & (d.p_ltr >= .6),
         "+15%分類高 × 割高": (d.p_class15 >= .6) & (d.p_ri <= 1 / 3),
         "+15%分類高 × 割安": (d.p_class15 >= .6) & (d.p_ri >= 2 / 3),
         "+15%分類高 × RIM算出不可": (d.p_class15 >= .6) & (d.missing_tv_ri == 1),
         "高ボラ × 割高": (d.vol_20d_r >= 2 / 3) & (d.p_ri <= 1 / 3),
         "高ボラ × 割安": (d.vol_20d_r >= 2 / 3) & (d.p_ri >= 2 / 3),
         "直近急騰 × 割高": (d.ret_20d_r >= 2 / 3) & (d.p_ri <= 1 / 3),
         "直近急騰 × 割安": (d.ret_20d_r >= 2 / 3) & (d.p_ri >= 2 / 3),
         "小型 × 割高": (d.log_market_cap_r <= 1 / 3) & (d.p_ri <= 1 / 3),
         "小型 × 割安": (d.log_market_cap_r <= 1 / 3) & (d.p_ri >= 2 / 3),
         "両モデル中央以上 × 割安 × ボラ上位1/3除く": (d.p_ltr >= .5) & (d.p_class15 >= .5) & (d.p_ri >= 2 / 3) & (d.vol_20d_r <= 2 / 3)}
    rr = []
    for name, m in R.items():
        for sp in ["train", "test"]:
            g = d[m & (d.split == sp)]
            for ev in ["G", "L"]:
                lo, hi = wilson(int(g[ev].sum()), len(g))
                rr.append({"region": name, "split": sp, "event": ev, "n": len(g), "p": g[ev].mean(), "lo": lo, "hi": hi,
                           "base": d.loc[d.split == sp, ev].mean()})
    reg = pd.DataFrame(rr); reg.to_csv(args.output / "regions.csv", index=False)
    names = list(R)
    fig, ax = plt.subplots(figsize=(11, 8.5))
    yb = np.arange(len(names))[::-1]
    for ev, col, off in [("G", "#2f6db3", .15), ("L", "#c0392b", -.15)]:
        for sp, mk, dy in [("train", "x", .06), ("test", "o", -.06)]:
            t = reg[(reg.event == ev) & (reg.split == sp)].set_index("region").loc[names]
            ax.errorbar(100 * t.p, yb + off + dy, xerr=[100 * (t.p - t.lo), 100 * (t.hi - t.p)], fmt=mk, color=col, ms=5, lw=1,
                        label=f"{EVENTS[ev]}・{'探索2020〜23' if sp == 'train' else '検証2024〜26'}")
        ax.axvline(100 * d.loc[d.split == "test", ev].mean(), color=col, ls=":", lw=1)
    ax.set_yticks(yb, [f"{n}" for n in names], fontsize=9); ax.set_xlabel("確率(%)・95%CI  点線=検証期間の全体の確率")
    ax.set_title("領域ごとの上振れ(+10%到達)と下振れ(−10%以下)の確率"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(fig_dir / "26_regions.png"); plt.close(fig)

    (args.output / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(rules[["event", "rule", "wracc", "null95", "train_n", "train_lift", "test_n", "test_lift", "test_ci_lo", "test_ci_hi",
                 "test_other_rate", "test_other_base", "years_lift_gt1", "years"]].round(3).to_string())
    print(leaves.round(3).to_string())
    for name, t in [("ASYM", asym), ("ASYM no vol/dd/beta/mom", asym_nv)]:
        print(name); print(t.drop(columns=["test_G_ci", "test_L_ci"]).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
