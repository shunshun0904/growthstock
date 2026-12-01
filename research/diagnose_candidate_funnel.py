#!/usr/bin/env python3
"""Fast, read-only candidate funnel diagnostic using production price/filter functions."""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os

import numpy as np
import pandas as pd

import build_dataset as B


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--data-dir", default=B.DATA_DIR)
    args = ap.parse_args()
    target = pd.Timestamp(dt.date.fromisoformat(args.date))
    data_dir = args.data_dir

    def on_day(frame: pd.DataFrame) -> pd.DataFrame:
        if frame is None or frame.empty:
            return frame.iloc[0:0].copy() if frame is not None else pd.DataFrame()
        dates = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
        return frame.loc[dates.eq(target)].copy()

    results = {}

    def emit(key: str, label: str, frame: pd.DataFrame) -> pd.DataFrame:
        day = on_day(frame)
        codes = sorted(day["Code"].astype(str).str.strip().unique().tolist()) if "Code" in day else []
        p = {"key": key, "label": label, "rows": int(len(day)),
             "symbols": int(len(codes)), "codes": codes[:300],
             "codes_truncated": max(0, len(codes) - 300)}
        results[key] = p
        print("[FUNNEL_JSON] " + json.dumps(p, ensure_ascii=False))
        print(f"[funnel] {label}: {p['rows']:,}行 / {p['symbols']:,}銘柄")
        if codes:
            print("[funnel-codes] " + key + ": " + ", ".join(codes[:300]))
        return day

    print(f"[diagnosis] target={target.date()} / fast read-only mode / data_dir={data_dir}")
    print("[config] "
          f"HIGH_WINDOW={B.HIGH_WINDOW}営業日（約{B.HIGH_WINDOW / 245 * 52:.0f}週）, "
          f"BREAKOUT_COOLDOWN={B.BREAKOUT_COOLDOWN}, "
          f"BREAKOUT_REF={B.BREAKOUT_REF}, BREAKOUT_ON_HIGH={B.BREAKOUT_ON_HIGH}, "
          f"MIN_TRADING_VALUE={B.MIN_TRADING_VALUE}億円, "
          f"EXCLUDE_MKT_CODES={B.EXCLUDE_MKT_CODES}, "
          f"EXCLUDE_NON_COMMON={B.EXCLUDE_NON_COMMON}, "
          f"GENERAL_MARKET_START={B.GENERAL_MARKET_START}, "
          f"FUND_REQUIREMENT={B.FUND_REQUIREMENT}, FUND_QUALITY={B.FUND_QUALITY}, "
          f"MIN_MARKET_CAP={B.MIN_MARKET_CAP}, MAX_MARKET_CAP={B.MAX_MARKET_CAP}")

    # 現行設定ではこの後続条件は候補を落とさない。条件が変更されている場合は、
    # 本診断で「最終候補」と誤表示しないよう明示的に停止する。
    if (B.FUND_REQUIREMENT != "none" or B.FUND_QUALITY != "none"
            or B.MIN_MARKET_CAP is not None or B.MAX_MARKET_CAP is not None):
        raise SystemExit("[fatal] 財務または時価総額フィルターが有効です。高速診断では最終候補を保証できません")

    bars = B.load_parts("bars", data_dir)
    raw_day = emit("00_raw_bars", "当日の日足データ", on_day(bars))
    if raw_day.empty:
        raise SystemExit(f"[fatal] bars parquet に {target.date()} の日足がありません")

    # Production build() と同じ TPM 移行日の取り扱い。
    segments = B.load_market_segments(data_dir)
    gm = B.general_market_start(bars, segments)
    start = (gm.loc[gm["tpm"]].set_index("Code")["start"]
             if B.GENERAL_MARKET_START else None)

    # Production price_panel() と mark_new_highs() をそのまま利用。
    panel = B.price_panel(bars, start=start)
    panel = B.mark_new_highs(panel)

    new_highs = panel.loc[panel["is_new_high"].fillna(False)]
    fresh = panel.loc[panel["is_fresh_break"].fillna(False)]
    emit("01_new_high", "① 現行設定の高値更新", new_highs)
    emit("02_fresh_break", f"② {B.BREAKOUT_COOLDOWN}営業日クールダウン適用後", fresh)

    # Prediction mode keeps unlabeled rows. No label-related row exclusion here.
    samples = fresh.copy()
    before = len(samples)
    samples = samples.loc[samples["high52w"].notna()].copy()
    removed = before - len(samples)
    print(f"[filter] 52週高値（実際は{B.HIGH_WINDOW}営業日）未定義を除外: {before:,} -> {len(samples):,}")
    emit("02b_before_liquidity", "②b 高値窓定義済み・流動性フィルター直前", samples)

    if B.MIN_TRADING_VALUE is None:
        liquid = samples.copy()
    else:
        liquid = samples.loc[
            pd.to_numeric(samples["tv_ma20"], errors="coerce") >= B.MIN_TRADING_VALUE
        ].copy()
    emit("03_liquidity_pass", "③ 20日平均売買代金フィルター通過後", liquid)
    if B.MIN_TRADING_VALUE is not None:
        print(f"[filter] 低流動性（20日平均売買代金<{B.MIN_TRADING_VALUE}億円）除外: "
              f"{len(samples):,} -> {len(liquid):,}")

    # Production build() joins the historically valid market category using merge_asof.
    samples = liquid
    mh_paths = sorted(glob.glob(os.path.join(data_dir, "master_hist_*.parquet")))
    if mh_paths:
        mh = pd.concat([pd.read_parquet(x) for x in mh_paths], ignore_index=True)
        mh["Date"] = pd.to_datetime(mh["Date"])
        mh["Code"] = mh["Code"].astype(str)
        want = ("S33", "S17", "Mkt", "ScaleCat")
        found = [c for c in want if c in mh.columns]
        mh = (mh[["Date", "Code"] + found].dropna(subset=["Date", "Code"])
              .sort_values("Date").drop_duplicates(["Date", "Code"], keep="last"))
        samples = pd.merge_asof(
            samples.sort_values("Date"), mh, on="Date", by="Code", direction="backward"
        )
        for c in found:
            samples[f"{c.lower()}_code"] = B.encode_category(samples[c], c)
    else:
        print("[warn] master_hist が無いため市場区分は欠測扱い（production と同じ）")
    if "mkt_code" not in samples:
        samples["mkt_code"] = np.nan

    before_market = on_day(samples)
    after_market_all = B.drop_excluded_markets(samples)
    after_market = on_day(after_market_all)
    removed_market = before_market.loc[~before_market.index.isin(after_market.index)]
    emit("04a_after_market", "④a 市場区分フィルター後", after_market_all)
    emit("04a_market_removed", "④a 市場区分で除外", removed_market)

    before_common = on_day(after_market_all)
    after_common_all = B.drop_non_common_shares(after_market_all)
    after_common = on_day(after_common_all)
    removed_common = before_common.loc[~before_common.index.isin(after_common.index)]
    emit("04b_after_common", "④b 普通株式フィルター後", after_common_all)
    emit("04b_non_common_removed", "④b 普通株式以外として除外", removed_common)

    # The production build applies these two functions after the other feature joins.
    # Current config is "none" for both and market-cap bounds are None, so they are no-ops.
    final = B.apply_fund_requirement(after_common_all)
    final = B.apply_fund_quality(final)
    emit("05_final_candidates", "⑤ 最終予測候補（後続の財務・時価総額条件は無効）", final)
    print(f"[diagnosis] high-window undefined rows among cooldown passes before liquidity: {removed:,}")
    print("[diagnosis] complete")

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(f"## {target.date()} 候補ファネル診断\n\n")
            fh.write("| 段階 | 行数 | 銘柄数 |\n|---|---:|---:|\n")
            for key in ("00_raw_bars", "01_new_high", "02_fresh_break",
                        "02b_before_liquidity", "03_liquidity_pass",
                        "04a_after_market", "04b_after_common", "05_final_candidates"):
                p = results.get(key)
                if p:
                    fh.write(f"| {p['label']} | {p['rows']:,} | {p['symbols']:,} |\n")
            fh.write("\n**条件:** ")
            fh.write(f"{B.HIGH_WINDOW}営業日高値 / クールダウン{B.BREAKOUT_COOLDOWN}営業日 / ")
            fh.write(f"平均売買代金下限 {B.MIN_TRADING_VALUE}億円 / 市場除外 {B.EXCLUDE_MKT_CODES} / ")
            fh.write(f"普通株以外除外 {B.EXCLUDE_NON_COMMON}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
