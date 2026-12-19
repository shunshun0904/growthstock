#!/usr/bin/env python3
"""E134: model score x theoretical value (RIM/DDM) -- walk-forward scores and a multi-angle atlas.

Opt-in research only. Production models, features, parameters and the daily pipeline are NOT changed.

1. prepare : dataset rows + RIM/DDM values (financial_inputs.calculate, same as production) + 20/60-day returns.
2. scores  : yearly walk-forward. For test year Y, fit on rows whose 20-day outcome matured before Jan 1 of Y,
             with the production feature preset and the saved production parameters (1 seed, 200 trees).
             Tasks: +10% classifier, +15% classifier, daily LambdaRank. Parameters were tuned on data that overlaps
             these years, so the scores are mildly optimistic (stated in the report).
3. atlas   : cross tabs, box plots, KDE, radar, donut, bubble, k-means, GMM, t-SNE, and robustness checks
             (per-year sign counts, within-day permutation test, day-clustered bootstrap, Benjamini-Hochberg).

Row-level values (stock codes, prices, financials, scores) stay in the private output directory.
Do not commit or upload the output directory: the repository is public.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "exp"))

TEST_YEARS = (2020, 2021, 2022, 2023, 2024, 2025, 2026)
TASKS = ("class10", "class15", "ltr")
VALUE_COLS = ["tv_ri_median_rel", "tv_ddm_median_rel", "tv_book_yield", "tv_earnings_yield", "tv_div_yield"]
VALUE_JA = {"tv_ri_median_rel": "RIM割安度", "tv_ddm_median_rel": "DDM割安度", "tv_book_yield": "B/P",
            "tv_earnings_yield": "E/P", "tv_div_yield": "配当利回り"}


# ----------------------------------------------------------------------------- prepare
def load_parts(prefix, data_dir, columns=None):
    files = sorted(Path(data_dir).glob(f"{prefix}_*.parquet"))
    if not files:
        raise SystemExit(f"no {prefix}_*.parquet in {data_dir}")
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def forward_close(keys, bars, hold):
    """Buy next open, sell close at day `hold` (same convention as ltr.R20)."""
    out = np.full(len(keys), np.nan)
    keys = keys.reset_index(drop=True)
    want = {c: g.index.to_numpy() for c, g in keys.groupby("Code", sort=False)}
    for code, g in bars.groupby("Code", sort=False):
        if code not in want:
            continue
        g = g.sort_values("Date")
        dates = g.Date.to_numpy(dtype="datetime64[ns]")
        ix = want[code]
        sel = keys.loc[ix, "Date"].to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(dates, sel)
        ok = (pos + hold < len(dates)) & (dates[np.minimum(pos, len(dates) - 1)] == sel)
        j = pos[ok]
        o = g.AdjO.to_numpy(dtype=float)[j + 1]
        c = g.AdjC.to_numpy(dtype=float)[j + hold]
        good = (o > 0) & np.isfinite(o) & np.isfinite(c)
        out[ix[ok][good]] = c[good] / o[good] - 1
    return out


def prepare(args):
    path = args.output / "frame.parquet"
    if path.exists():
        return pd.read_parquet(path)
    import financial_inputs as FI
    import ltr
    import label_specs as LS
    from e119_capital_efficiency import forward_maturity
    ds = pd.read_parquet(args.dataset)
    ds["Date"] = pd.to_datetime(ds.Date)
    ds["Code"] = ds.Code.astype(str)
    ds = ds.sort_values(["Date", "Code"], kind="mergesort").reset_index(drop=True)
    bars = load_parts("bars", args.data_dir, ["Code", "Date", "C", "AdjO", "AdjH", "AdjL", "AdjC"])
    bars["Date"] = pd.to_datetime(bars.Date)
    bars["Code"] = bars.Code.astype(str)
    bars = bars[bars.Code.isin(set(ds.Code))].sort_values(["Code", "Date"]).reset_index(drop=True)
    prices = pd.DataFrame({"Code": bars.Code, "Date": bars.Date,
                           "close": bars.AdjC.fillna(bars.C), "close_raw": bars.C})
    fins = load_parts("fins", args.data_dir)
    topix = load_parts("topix", args.data_dir)
    print("[prepare] RIM/DDM with financial_inputs.calculate", flush=True)
    fin = FI.calculate(ds[["Code", "Date", "close_raw"]], prices, fins, topix, FI.yields(args.data_dir))
    keep = [c for c in fin.columns if c.startswith("tv_") and c not in ds.columns and not c.endswith("_date")]
    for c in keep:
        ds[c] = fin[c].to_numpy()
    del fins, fin, prices
    print("[prepare] forward returns", flush=True)
    ds = ltr.attach_r20(ds, bars)
    ds["ret60"] = forward_close(ds[["Code", "Date"]], bars, 60)
    ds["maturity_date"] = forward_maturity(ds, bars).to_numpy()
    ds["y_class10"] = LS.labels(ds, "lgbm")
    ds["y_class15"] = LS.labels(ds, "lgbm_k15")
    ds.to_parquet(path, index=False)
    return ds


# ----------------------------------------------------------------------------- scores
def fit_scores(args, ds):
    path = args.output / "scores.parquet"
    if path.exists():
        return pd.read_parquet(path)
    import lightgbm as lgb
    import features as F
    import ltr
    import tuning
    cols = F.columns(F.DEFAULT_PRESET)
    std = json.loads((HERE / "lgbm_params.json").read_text())[F.DEFAULT_PRESET]
    k15 = json.loads((HERE / "multi_params.json").read_text())["lgbm_k15"]["params"]
    params = {"class10": {k: v for k, v in std.items() if not str(k).startswith("_")},
              "class15": dict(k15, objective="binary", boosting_type="gbdt", subsample_freq=1),
              "ltr": ltr.load_params()["params"]}
    out = ds[["Code", "Date"]].copy()
    for t in TASKS:
        out["score_" + t] = np.nan
    for year in TEST_YEARS:
        cut = pd.Timestamp(year=year, month=1, day=1)
        te = ds.Date.dt.year.eq(year)
        if not te.any():
            continue
        for t in TASKS:
            start = time.monotonic()
            base = ds[ltr.R20].notna() & ds.maturity_date.notna() & ds.maturity_date.lt(cut) & ds.Date.lt(cut)
            if t.startswith("class"):
                tr = ds[base & ds["y_" + t].notna()]
                y = tr["y_" + t].to_numpy(dtype=int)
                p = dict(params[t], n_jobs=args.threads, random_state=42, n_estimators=200, verbose=-1,
                         scale_pos_weight=tuning.scale_pos_weight(y))
                m = lgb.LGBMClassifier(**p).fit(tr[cols].to_numpy(dtype=float), y)
                s = m.predict_proba(ds.loc[te, cols].to_numpy(dtype=float))[:, 1]
            else:
                tr = ds[base & ltr.trainable(ds)].sort_values(["Date", "Code"], kind="mergesort")
                p = dict(params[t], n_jobs=args.threads, random_state=42, n_estimators=200, verbose=-1)
                m = ltr.fit(tr, cols, p, seed=42)
                s = ltr.predict(m, ds.loc[te, cols].to_numpy(dtype=float))
            out.loc[te, "score_" + t] = s
            print(json.dumps({"year": year, "task": t, "train": len(tr), "test": int(te.sum()),
                              "sec": round(time.monotonic() - start, 1)}), flush=True)
    out.to_parquet(path, index=False)
    return out


# ----------------------------------------------------------------------------- atlas helpers
def day_pct(df, col):
    return df.groupby("Date")[col].rank(pct=True, method="average")


def tercile(p):
    return pd.cut(p, [0, 1 / 3, 2 / 3, 1.0], labels=["低", "中", "高"], include_lowest=True)


def day_bootstrap(df, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby("Date")]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(fn(pd.concat([groups[i] for i in pick], ignore_index=True)))
    vals = np.array(vals, dtype=float)
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5)), float(np.nanmean(vals <= 0))


def bh(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, p[i] * len(p) / rank)
        q[i] = prev
    return q


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ["Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "TakaoGothic", "Noto Sans JP"]:
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25})
    return plt


# ----------------------------------------------------------------------------- atlas
def atlas(args, ds, sc):
    from scipy import stats
    plt = setup_matplotlib()
    fig_dir = args.output / "figures"
    fig_dir.mkdir(exist_ok=True)
    d = ds.merge(sc, on=["Code", "Date"])
    d = d[d.Date.dt.year.isin(TEST_YEARS) & d.ret_c20.notna()].copy()
    d["year"] = d.Date.dt.year
    d["r20"] = 100 * d.ret_c20
    d["r60"] = 100 * d.ret60
    d["hit10"] = d.y_class10
    for t in TASKS:
        d["p_" + t] = day_pct(d, "score_" + t)
    d["p_model"] = d[["p_" + t for t in TASKS]].mean(axis=1)
    d["p_model"] = day_pct(d, "p_model")
    for v in VALUE_COLS:
        d["p_" + v] = day_pct(d, v)
    d["ri_ok"] = d.tv_ri_median_rel.notna()
    d["M"] = tercile(d.p_model)
    d["V"] = tercile(d.p_tv_ri_median_rel)
    res = {"rows": len(d), "days": int(d.Date.nunique()), "codes": int(d.Code.nunique()),
           "date_min": str(d.Date.min().date()), "date_max": str(d.Date.max().date()),
           "ri_available": float(d.ri_ok.mean()), "mean_r20_all": float(d.r20.mean())}
    COLORS = {"高": "#2f6db3", "中": "#9aa5b1", "低": "#d9822b"}

    # --- 1. rank correlations (model vs value) and ICs -----------------------------------------
    rows = []
    for a in ["p_model"] + ["p_" + t for t in TASKS]:
        for v in VALUE_COLS:
            z = d[["Date", a, v]].dropna()
            r = z.groupby("Date").apply(lambda g: g[a].corr(g[v], method="spearman") if len(g) >= 5 else np.nan).dropna()
            rows.append({"score": a, "value": v, "mean_daily_spearman": r.mean(), "days": len(r)})
    corr = pd.DataFrame(rows)
    corr.to_csv(args.output / "corr_model_value.csv", index=False)
    ic_rows = []
    for col in ["p_model"] + ["p_" + t for t in TASKS] + ["p_" + v for v in VALUE_COLS]:
        for h in ["r20", "r60"]:
            z = d[["Date", "year", col, h]].dropna()
            ic = z.groupby("Date").apply(lambda g: g[col].corr(g[h], method="spearman") if len(g) >= 5 else np.nan).dropna()
            years = z.assign(ic=z.Date.map(ic)).dropna().groupby("year").ic.mean()
            t, p = stats.ttest_1samp(ic, 0) if len(ic) > 2 else (np.nan, np.nan)
            ic_rows.append({"signal": col, "horizon": h, "mean_ic": ic.mean(), "days": len(ic), "t": t, "p": p,
                            "years_positive": int((years > 0).sum()), "years": len(years)})
    ics = pd.DataFrame(ic_rows)
    ics.to_csv(args.output / "ic.csv", index=False)

    # --- 2. cross tabulation model tercile x RIM tercile --------------------------------------
    sub = d[d.ri_ok]
    agg = sub.groupby(["M", "V"], observed=True).agg(n=("r20", "size"), mean=("r20", "mean"), median=("r20", "median"),
                                                     win=("r20", lambda x: (x > 0).mean()),
                                                     hit10=("hit10", "mean"), r60=("r60", "mean")).reset_index()
    agg.to_csv(args.output / "crosstab_model_ri.csv", index=False)
    per_year = sub.groupby(["year", "M", "V"], observed=True).r20.mean().unstack(["M", "V"])
    per_year.to_csv(args.output / "crosstab_by_year.csv")
    # heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (col, title, fmt) in zip(axes, [("mean", "20日後リターン平均(%)", "{:+.2f}"),
                                            ("win", "勝率(>0)", "{:.0%}"), ("hit10", "+10%到達ラベル率", "{:.0%}")]):
        m = agg.pivot(index="M", columns="V", values=col).loc[["高", "中", "低"], ["低", "中", "高"]]
        im = ax.imshow(m.to_numpy(dtype=float), cmap="RdBu" if col == "mean" else "Blues",
                       vmin=(-abs(m).max().max() if col == "mean" else None), vmax=(abs(m).max().max() if col == "mean" else None))
        for i in range(3):
            for j in range(3):
                n = int(agg[(agg.M == m.index[i]) & (agg.V == m.columns[j])].n.iloc[0])
                ax.text(j, i, fmt.format(m.iat[i, j]) + f"\nn={n:,}", ha="center", va="center", fontsize=9)
        ax.set_xticks(range(3), ["割高", "中", "割安"]); ax.set_yticks(range(3), ["モデル高", "中", "モデル低"])
        ax.set_xlabel("RIM割安度(日内3分位)"); ax.set_title(title); ax.grid(False)
    fig.suptitle("クロス集計: モデル順位 × RIM割安度 (RIM算出可能な行)")
    fig.tight_layout(); fig.savefig(fig_dir / "01_crosstab_heatmap.png"); plt.close(fig)

    # --- 3. two-axis rule tests with robustness -------------------------------------------------
    def diff(g, a, b):
        return g.loc[a, "r20"].mean() - g.loc[b, "r20"].mean()
    rules = {
        "モデル上位3分の1で 割安−割高": (sub.M.eq("高") & sub.V.eq("高"), sub.M.eq("高") & sub.V.eq("低")),
        "割安3分の1で モデル高−低": (sub.V.eq("高") & sub.M.eq("高"), sub.V.eq("高") & sub.M.eq("低")),
        "モデル高×割安 − モデル高(全体)": (sub.M.eq("高") & sub.V.eq("高"), sub.M.eq("高")),
        "モデル高×割安 − 全体": (sub.M.eq("高") & sub.V.eq("高"), pd.Series(True, index=sub.index)),
        "モデル高(全体) − 全体": (sub.M.eq("高"), pd.Series(True, index=sub.index)),
        "割安(全体) − 全体": (sub.V.eq("高"), pd.Series(True, index=sub.index)),
        "RIM算出不可(赤字等) − 算出可": (None, None),
    }
    rng = np.random.default_rng(134)
    rule_rows = []
    for name, (a, b) in rules.items():
        if a is None:
            g = d.assign(A=~d.ri_ok, B=d.ri_ok)
        else:
            g = sub.assign(A=a.to_numpy(), B=b.to_numpy())
        g = g[g.A | g.B]
        f = lambda x: x.loc[x.A, "r20"].mean() - x.loc[x.B, "r20"].mean()
        obs = f(g)
        lo, hi, p_boot = day_bootstrap(g[["Date", "A", "B", "r20"]], f, n=args.boot)
        years = g.groupby("year").apply(f)
        # permutation: shuffle the value axis within day (keeps model ranks & daily returns)
        perm = []
        if a is not None and "割安" in name:
            base = sub[["Date", "M", "r20", "p_tv_ri_median_rel"]].copy()
            for _ in range(args.perm):
                base["Vp"] = tercile(base.groupby("Date").p_tv_ri_median_rel.transform(lambda s: rng.permutation(s.to_numpy())))
                A = (base.M.eq("高") & base.Vp.eq("高")) if name.startswith(("モデル上位", "モデル高×")) else (base.Vp.eq("高") & base.M.eq("高"))
                if name == "モデル上位3分の1で 割安−割高":
                    B = base.M.eq("高") & base.Vp.eq("低")
                elif name == "割安3分の1で モデル高−低":
                    break
                elif name == "モデル高×割安 − モデル高(全体)":
                    B = base.M.eq("高")
                elif name == "割安(全体) − 全体":
                    A = base.Vp.eq("高"); B = pd.Series(True, index=base.index)
                else:
                    B = pd.Series(True, index=base.index)
                perm.append(base.loc[A, "r20"].mean() - base.loc[B, "r20"].mean())
        p_perm = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (len(perm) + 1) if perm else np.nan
        rule_rows.append({"rule": name, "diff_pct": obs, "ci_lo": lo, "ci_hi": hi, "boot_p_le0": p_boot,
                          "perm_p": p_perm, "n_A": int(g.A.sum()), "n_B": int(g.B.sum()),
                          "years_positive": int((years > 0).sum()), "years": int(years.notna().sum()),
                          **{f"y{int(y)}": v for y, v in years.items()}})
    rr = pd.DataFrame(rule_rows)
    p2 = rr.boot_p_le0.clip(1 / args.boot, 1).to_numpy() * 2
    rr["bh_q"] = bh(np.minimum(p2, np.minimum(p2, 2 - p2)).clip(max=1))
    rr.to_csv(args.output / "rules.csv", index=False)

    # interaction regression (within-day demeaned)
    z = sub[["Date", "r20", "p_model", "p_tv_ri_median_rel"]].dropna().copy()
    z["m"] = z.p_model - .5; z["v"] = z.p_tv_ri_median_rel - .5; z["mv"] = z.m * z.v
    for c in ["r20", "m", "v", "mv"]:
        z[c + "_d"] = z[c] - z.groupby("Date")[c].transform("mean")
    X = z[["m_d", "v_d", "mv_d"]].to_numpy(); yv = z.r20_d.to_numpy()
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]
    bb = []
    groups = [g.index.to_numpy() for _, g in z.groupby("Date")]
    rb = np.random.default_rng(7)
    for _ in range(args.boot):
        ix = np.concatenate([groups[i] for i in rb.integers(0, len(groups), len(groups))])
        bb.append(np.linalg.lstsq(z.loc[ix, ["m_d", "v_d", "mv_d"]].to_numpy(), z.loc[ix, "r20_d"].to_numpy(), rcond=None)[0])
    bb = np.array(bb)
    res["interaction_regression"] = {k: {"coef": float(beta[i]), "ci": [float(np.percentile(bb[:, i], 2.5)), float(np.percentile(bb[:, i], 97.5))]}
                                     for i, k in enumerate(["model", "rim_value", "model_x_value"])}

    # --- 4. box plot + KDE --------------------------------------------------------------------
    order = [(m, v) for m in ["高", "中", "低"] for v in ["高", "中", "低"]]
    fig, ax = plt.subplots(figsize=(13, 5))
    data = [sub.loc[sub.M.eq(m) & sub.V.eq(v), "r20"].clip(-40, 60) for m, v in order]
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=.6, showmeans=True,
                    meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=5))
    for patch, (m, v) in zip(bp["boxes"], order):
        patch.set_facecolor(COLORS[v]); patch.set_alpha(.75)
    ax.set_xticks(range(1, 10), [f"モデル{m}\n{'割安' if v=='高' else '割高' if v=='低' else '中'}" for m, v in order])
    ax.axhline(0, color="black", lw=.8); ax.set_ylabel("20営業日後リターン(%)")
    ax.set_title("箱ひげ図: モデル3分位 × RIM割安3分位 (◇=平均、外れ値は非表示)")
    fig.tight_layout(); fig.savefig(fig_dir / "02_boxplot.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    xs = np.linspace(-30, 45, 400)
    for ax, mlev in zip(axes, ["高", "低"]):
        for v, lab in [("高", "割安"), ("中", "中"), ("低", "割高")]:
            x = sub.loc[sub.M.eq(mlev) & sub.V.eq(v), "r20"].clip(-60, 100).dropna()
            ax.plot(xs, stats.gaussian_kde(x)(xs), color=COLORS[v], lw=2, label=f"{lab} (n={len(x):,}, 平均{x.mean():+.2f}%)")
        x = d.loc[~d.ri_ok & d.M.eq(mlev), "r20"].clip(-60, 100).dropna()
        if len(x) > 20:
            ax.plot(xs, stats.gaussian_kde(x)(xs), color="#7b3fa0", lw=1.5, ls="--", label=f"RIM算出不可 (n={len(x):,}, 平均{x.mean():+.2f}%)")
        ax.axvline(0, color="black", lw=.8); ax.set_title(f"カーネル密度推定: モデル{mlev}位の候補"); ax.set_xlabel("20営業日後リターン(%)")
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "03_kde.png"); plt.close(fig)

    # --- 5. radar: profile of the four corners --------------------------------------------------
    prof_cols = {"p_model": "モデル順位", "p_tv_ri_median_rel": "RIM割安", "p_tv_book_yield": "B/P",
                 "p_tv_earnings_yield": "E/P", "p_tv_div_yield": "配当利回り"}
    extra = {"ret20d": "直近20日上昇", "vol20d": "ボラティリティ", "log_trading_value": "流動性", "market_cap": "時価総額",
             "tv_beta": "β"}
    for c in extra:
        if c in d.columns:
            d["p_" + c] = day_pct(d, c); prof_cols["p_" + c] = extra[c]
    sub = d[d.ri_ok]
    corners = {"モデル高×割安": sub.M.eq("高") & sub.V.eq("高"), "モデル高×割高": sub.M.eq("高") & sub.V.eq("低"),
               "モデル低×割安": sub.M.eq("低") & sub.V.eq("高"), "モデル低×割高": sub.M.eq("低") & sub.V.eq("低")}
    ccol = ["#2f6db3", "#d9822b", "#5aa469", "#b33b3b"]
    keys = list(prof_cols)
    ang = np.linspace(0, 2 * np.pi, len(keys), endpoint=False).tolist(); ang += ang[:1]
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(111, polar=True)
    radar = {}
    for (name, mask), col in zip(corners.items(), ccol):
        vals = [float(sub.loc[mask, k].mean()) for k in keys]; radar[name] = dict(zip(prof_cols.values(), vals))
        ax.plot(ang, vals + vals[:1], color=col, lw=2, label=f"{name} (平均{sub.loc[mask,'r20'].mean():+.2f}%)")
        ax.fill(ang, vals + vals[:1], color=col, alpha=.08)
    ax.set_xticks(ang[:-1], list(prof_cols.values())); ax.set_ylim(0, 1)
    ax.set_title("レーダーチャート: 4群の特徴(日内百分位の平均、0.5=その日の中央)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "04_radar.png"); plt.close(fig)
    res["radar"] = radar

    # --- 6. donut: where do the winners come from -----------------------------------------------
    top = d[d.M.eq("高")]
    def bucket(x):
        if not x.ri_ok:
            return "RIM算出不可"
        return {"高": "割安", "中": "中", "低": "割高"}[x.V]
    top = top.assign(B=[bucket(x) for x in top[["ri_ok", "V"]].itertuples()])
    labels = ["割安", "中", "割高", "RIM算出不可"]; cols4 = ["#2f6db3", "#9aa5b1", "#d9822b", "#7b3fa0"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    donut = {}
    for ax, (title, mask) in zip(axes, [("モデル上位3分の1 全体", np.ones(len(top), bool)),
                                        ("うち +10%到達", top.hit10.eq(1).to_numpy()),
                                        ("うち 20日後 −10%以下", top.r20.le(-10).to_numpy())]):
        cnt = top.loc[mask, "B"].value_counts().reindex(labels).fillna(0)
        donut[title] = (cnt / cnt.sum()).round(4).to_dict()
        ax.pie(cnt, labels=[f"{l}\n{c/cnt.sum():.0%}" for l, c in cnt.items()], colors=cols4, startangle=90,
               wedgeprops=dict(width=.38, edgecolor="white"), textprops=dict(fontsize=9))
        ax.set_title(f"{title}\n(n={int(cnt.sum()):,})")
    fig.suptitle("ドーナツチャート: モデル上位の内訳(RIM割安度)")
    fig.tight_layout(); fig.savefig(fig_dir / "05_donut.png"); plt.close(fig)
    res["donut"] = donut

    # --- 7. bubble: decile grid ----------------------------------------------------------------
    sub = d[d.ri_ok].copy()
    sub["md"] = np.minimum(4, (sub.p_model * 5).astype(int)); sub["vd"] = np.minimum(4, (sub.p_tv_ri_median_rel * 5).astype(int))
    g = sub.groupby(["md", "vd"]).agg(n=("r20", "size"), mean=("r20", "mean"), hit=("hit10", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    lim = np.nanmax(np.abs(g["mean"]))
    s = ax.scatter(g.vd, g.md, s=g.n / g.n.max() * 2200, c=g["mean"], cmap="RdBu", vmin=-lim, vmax=lim, edgecolor="black", lw=.5)
    for r in g.itertuples():
        ax.text(r.vd, r.md, f"{r.mean:+.1f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(5), ["最割高", "", "中", "", "最割安"]); ax.set_yticks(range(5), ["モデル最低", "", "中", "", "モデル最高"])
    ax.set_xlim(-.6, 4.6); ax.set_ylim(-.6, 4.6)
    fig.colorbar(s, ax=ax, label="20日後リターン平均(%)")
    ax.set_title("バブルプロット: 5×5(大きさ=件数、色=平均リターン)")
    fig.tight_layout(); fig.savefig(fig_dir / "06_bubble.png"); plt.close(fig)
    g.to_csv(args.output / "bubble_5x5.csv", index=False)

    # --- 8. clustering / GMM / t-SNE -------------------------------------------------------------
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
    from sklearn.manifold import TSNE
    feats = list(prof_cols)
    Z = d[d.ri_ok][feats + ["r20", "r60", "hit10", "year", "Date"]].dropna(subset=feats + ["r20"]).copy()
    X = Z[feats].to_numpy() - .5
    km_rows = []
    best = None
    for k in range(3, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        km_rows.append({"k": k, "inertia": km.inertia_})
    k = args.k
    km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(X)
    Z["km"] = km.labels_
    bic = []
    for n in range(2, 11):
        gm = GaussianMixture(n_components=n, covariance_type="full", random_state=0, n_init=2).fit(X)
        bic.append((n, gm.bic(X)))
    nbest = min(bic, key=lambda x: x[1])[0]
    gm = GaussianMixture(n_components=nbest, covariance_type="full", random_state=0, n_init=3).fit(X)
    Z["gmm"] = gm.predict(X)
    Z["gmm_conf"] = gm.predict_proba(X).max(axis=1)

    def cluster_table(col):
        t = Z.groupby(col).agg(n=("r20", "size"), mean=("r20", "mean"), median=("r20", "median"),
                               win=("r20", lambda x: (x > 0).mean()), hit10=("hit10", "mean"), r60=("r60", "mean"),
                               **{prof_cols[f]: (f, "mean") for f in feats})
        yrs = Z.groupby([col, "year"]).r20.mean().unstack()
        t["years_above_all"] = (yrs.sub(Z.groupby("year").r20.mean(), axis=1) > 0).sum(axis=1)
        t["years"] = yrs.notna().sum(axis=1)
        return t.sort_values("mean", ascending=False)
    kt, gt = cluster_table("km"), cluster_table("gmm")
    kt.to_csv(args.output / "kmeans_clusters.csv"); gt.to_csv(args.output / "gmm_components.csv")
    res["gmm_bic"] = {int(n): float(b) for n, b in bic}; res["gmm_components"] = int(nbest)

    for name, t in [("07_kmeans_profile.png", kt), ("08_gmm_profile.png", gt)]:
        prof = t[list(prof_cols.values())]
        fig, ax = plt.subplots(figsize=(12, .55 * len(prof) + 2.2))
        im = ax.imshow(prof.to_numpy() - .5, cmap="PuOr_r", vmin=-.35, vmax=.35, aspect="auto")
        ax.set_xticks(range(len(prof.columns)), prof.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(prof)), [f"群{i}: n={int(r.n):,} 平均{r.mean:+.2f}% 勝率{r.win:.0%} ({int(r.years_above_all)}/{int(r.years)}年で全体超)"
                                          for i, r in zip(prof.index, t.itertuples())])
        for i in range(prof.shape[0]):
            for j in range(prof.shape[1]):
                ax.text(j, i, f"{prof.iat[i,j]:.2f}", ha="center", va="center", fontsize=7)
        ax.grid(False); fig.colorbar(im, ax=ax, label="日内百分位−0.5")
        ax.set_title(("k-means" if "kmeans" in name else f"混合ガウス分布 (BIC最小 {nbest}成分)") + ": 群ごとの特徴とリターン(平均リターン順)")
        fig.tight_layout(); fig.savefig(fig_dir / name); plt.close(fig)

    samp = Z.sample(min(len(Z), args.tsne_n), random_state=0)
    emb = TSNE(n_components=2, perplexity=40, init="pca", random_state=0).fit_transform(samp[feats].to_numpy() - .5)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    for ax, (col, title, cmap) in zip(axes, [("p_model", "色=モデル順位", "viridis"), ("p_tv_ri_median_rel", "色=RIM割安度", "viridis"),
                                             ("r20", "色=20日後リターン(±20%で頭打ち)", "RdBu")]):
        c = samp[col].clip(-20, 20) if col == "r20" else samp[col]
        sc_ = ax.scatter(emb[:, 0], emb[:, 1], c=c, s=4, cmap=cmap, alpha=.7)
        fig.colorbar(sc_, ax=ax); ax.set_title("t-SNE " + title); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(fig_dir / "09_tsne.png"); plt.close(fig)
    # how much return structure does the t-SNE neighbourhood carry? kNN in embedding vs shuffled
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=31).fit(emb)
    _, idx = nn.kneighbors(emb)
    neigh = samp.r20.to_numpy()[idx[:, 1:]].mean(axis=1)
    res["tsne_neighbour_return_corr"] = float(stats.spearmanr(neigh, samp.r20).correlation)

    # --- 9. year-by-year small multiples of the key rule ---------------------------------------
    sub = d[d.ri_ok]
    yr = sub.groupby(["year", "M", "V"], observed=True).r20.mean().reset_index()
    fig, axes = plt.subplots(1, len(TEST_YEARS), figsize=(3 * len(TEST_YEARS), 3.6), sharey=True)
    for ax, y in zip(axes, TEST_YEARS):
        t = yr[yr.year == y]
        for v, lab in [("高", "割安"), ("中", "中"), ("低", "割高")]:
            q = t[t.V == v].set_index("M").reindex(["低", "中", "高"]).r20
            ax.plot(["低", "中", "高"], q.to_numpy(), marker="o", color=COLORS[v], label=lab)
        ax.axhline(0, color="black", lw=.7); ax.set_title(str(y)); ax.set_xlabel("モデル3分位")
    axes[0].set_ylabel("20日後リターン平均(%)"); axes[-1].legend(fontsize=8)
    fig.suptitle("年ごとの頑健性: 線=RIM割安3分位")
    fig.tight_layout(); fig.savefig(fig_dir / "10_by_year.png"); plt.close(fig)

    # --- 10. IC bar chart -------------------------------------------------------------------------
    t = ics[ics.horizon == "r20"].copy()
    names = {"p_model": "モデル(3本平均)", "p_class10": "+10%分類", "p_class15": "+15%分類", "p_ltr": "ランキング",
             **{"p_" + v: VALUE_JA[v] for v in VALUE_COLS}}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(t))
    ax.bar(x, t.mean_ic, color=["#2f6db3" if s.startswith("p_model") or s in ("p_class10", "p_class15", "p_ltr") else "#d9822b" for s in t.signal])
    for i, r in enumerate(t.itertuples()):
        ax.text(i, r.mean_ic, f"{r.mean_ic:+.3f}\n{r.years_positive}/{r.years}年", ha="center", va="bottom" if r.mean_ic >= 0 else "top", fontsize=8)
    ax.set_xticks(x, [names[s] for s in t.signal], rotation=20); ax.axhline(0, color="black", lw=.8)
    ax.set_ylabel("日内Spearman順位相関の平均"); ax.set_title("情報係数(IC): 20日後リターンとの順位相関 (青=モデル、橙=理論値・倍率)")
    fig.tight_layout(); fig.savefig(fig_dir / "11_ic.png"); plt.close(fig)

    res["kmeans_inertia"] = km_rows
    (args.output / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(corr.round(3).to_string()); print(ics.round(4).to_string()); print(agg.round(3).to_string())
    print(rr.round(3).to_string()); print(json.dumps(res["interaction_regression"], indent=1))
    print(kt.round(3).to_string()); print(gt.round(3).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=HERE / "_data" / "dataset.parquet")
    ap.add_argument("--data-dir", type=Path, default=HERE / "_data")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dump-yields", action="store_true",
                    help="print the public MOF 10Y JGB series (for sessions that cannot reach mof.go.jp) and exit")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--perm", type=int, default=300)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--tsne-n", type=int, default=6000)
    args = ap.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.dump_yields:
        import financial_inputs as FI
        y = FI.yields(args.output)
        print("=====YIELDS-BEGIN=====")
        print(y.loc[y.Date.ge("2015-01-01"), ["Date", "10Y"]].assign(Date=lambda x: x.Date.dt.strftime("%Y-%m-%d"))
              .to_csv(index=False), end="")
        print("=====YIELDS-END=====")
        return 0
    ds = prepare(args)
    sc = fit_scores(args, ds)
    atlas(args, ds, sc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
