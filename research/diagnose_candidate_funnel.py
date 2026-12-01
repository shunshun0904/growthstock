#!/usr/bin/env python3
"""Read-only, date-specific candidate funnel diagnosis using the production builder."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

import build_dataset as B


def main() -> int:
    parser = argparse.ArgumentParser(description="既存 build_dataset と同じロジックで日付別候補ファネルを診断")
    parser.add_argument("--date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--data-dir", default=B.DATA_DIR)
    args = parser.parse_args()

    target = pd.Timestamp(dt.date.fromisoformat(args.date))
    result_rows: dict[str, dict] = {}

    def day_rows(frame: pd.DataFrame) -> pd.DataFrame:
        if frame is None or frame.empty or "Date" not in frame.columns:
            return frame.iloc[0:0].copy() if frame is not None else pd.DataFrame()
        dates = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
        return frame.loc[dates.eq(target)].copy()

    def emit(key: str, label: str, frame: pd.DataFrame) -> dict:
        day = day_rows(frame)
        codes = sorted(day["Code"].astype(str).str.strip().dropna().unique().tolist()) \
            if "Code" in day.columns else []
        payload = {
            "key": key,
            "label": label,
            "rows": int(len(day)),
            "symbols": int(len(codes)),
            "codes": codes[:300],
            "codes_truncated": max(0, len(codes) - 300),
        }
        result_rows[key] = payload
        print("[FUNNEL_JSON] " + json.dumps(payload, ensure_ascii=False))
        print(f"[funnel] {label}: {payload['rows']:,}行 / {payload['symbols']:,}銘柄")
        if codes:
            print("[funnel-codes] " + key + ": " + ", ".join(codes[:300]))
        return payload

    print(f"[diagnosis] 対象日={target.date()} / read-only / data_dir={args.data_dir}")
    print(
        "[config] "
        f"HIGH_WINDOW={B.HIGH_WINDOW}営業日（約{B.HIGH_WINDOW / 245 * 52:.0f}週）, "
        f"BREAKOUT_COOLDOWN={B.BREAKOUT_COOLDOWN}営業日, "
        f"BREAKOUT_REF={B.BREAKOUT_REF}, BREAKOUT_ON_HIGH={B.BREAKOUT_ON_HIGH}, "
        f"MIN_TRADING_VALUE={B.MIN_TRADING_VALUE}億円, "
        f"EXCLUDE_MKT_CODES={B.EXCLUDE_MKT_CODES}, "
        f"EXCLUDE_NON_COMMON={B.EXCLUDE_NON_COMMON}, "
        f"FUND_REQUIREMENT={B.FUND_REQUIREMENT}, FUND_QUALITY={B.FUND_QUALITY}, "
        f"MIN_MARKET_CAP={B.MIN_MARKET_CAP}, MAX_MARKET_CAP={B.MAX_MARKET_CAP}"
    )

    # build() が読む日足に対象日が実在することを先に確認する。
    original_load_parts = B.load_parts

    def traced_load_parts(prefix: str, data_dir: str) -> pd.DataFrame:
        frame = original_load_parts(prefix, data_dir)
        if prefix == "bars":
            day = day_rows(frame)
            print(f"[raw] {target.date()} の日足: {len(day):,}行 / "
                  f"{day['Code'].astype(str).nunique() if len(day) else 0:,}銘柄")
            if day.empty:
                raise SystemExit(f"[fatal] bars parquet に {target.date()} の日足がありません")
        return frame

    B.load_parts = traced_load_parts

    # ① 高値更新 / ② 20営業日クールダウン適用後
    original_mark = B.mark_new_highs

    def traced_mark_new_highs(frame: pd.DataFrame, *a, **kw) -> pd.DataFrame:
        out = original_mark(frame, *a, **kw)
        day = day_rows(out)
        emit("01_new_high", "① 現行設定の高値更新", day.loc[day["is_new_high"].fillna(False)])
        emit("02_fresh_break", "② 20営業日クールダウン適用後", day.loc[day["is_fresh_break"].fillna(False)])
        return out

    B.mark_new_highs = traced_mark_new_highs

    # ③ 流動性条件の直前にある候補群と、条件を通過した候補群を数える。
    # この関数は production build() で high52w.notna の除外後、
    # MIN_TRADING_VALUE の適用直前に呼ばれる。
    original_liquidity_report = B.report_liquidity_threshold

    def traced_liquidity_report(samples: pd.DataFrame) -> None:
        day = day_rows(samples)
        emit("02b_before_liquidity", "②b 流動性フィルター直前（高値窓定義済み）", day)
        if B.MIN_TRADING_VALUE is None:
            kept = day
        else:
            kept = day.loc[pd.to_numeric(day["tv_ma20"], errors="coerce") >= B.MIN_TRADING_VALUE]
        emit("03_liquidity_pass", "③ 20日平均売買代金フィルター通過後", kept)
        original_liquidity_report(samples)

    B.report_liquidity_threshold = traced_liquidity_report

    # ④ 市場区分（ETF・REIT等）と普通株式の条件を個別にも記録する。
    original_drop_market = B.drop_excluded_markets

    def traced_drop_market(samples: pd.DataFrame, *a, **kw) -> pd.DataFrame:
        before = day_rows(samples)
        out = original_drop_market(samples, *a, **kw)
        after = day_rows(out)
        dropped = before.loc[~before.index.isin(after.index)]
        emit("04a_after_market", "④a 市場区分フィルター後", out)
        emit("04a_market_removed", "④a 市場区分で除外", dropped)
        return out

    B.drop_excluded_markets = traced_drop_market

    original_drop_common = B.drop_non_common_shares

    def traced_drop_common(samples: pd.DataFrame, *a, **kw) -> pd.DataFrame:
        before = day_rows(samples)
        out = original_drop_common(samples, *a, **kw)
        after = day_rows(out)
        dropped = before.loc[~before.index.isin(after.index)]
        emit("04b_after_common", "④b 普通株式フィルター後（④の最終）", out)
        emit("04b_non_common_removed", "④b 普通株式以外として除外", dropped)
        return out

    B.drop_non_common_shares = traced_drop_common

    # 予測用の build_dataset.py --keep-unlabeled と同じ設定にする。
    B.KEEP_UNLABELED = True

    # 通常の dataset_predict.parquet や公開ファイルには触れず、一時ディレクトリに出力する。
    with tempfile.TemporaryDirectory(prefix="growthstock-candidate-funnel-") as tmp:
        out_path = str(Path(tmp) / "diagnostic_dataset.parquet")
        result = B.build(args.data_dir, out_path)
        final_day = day_rows(result)
        emit("05_final_dataset", "⑤ 最終的な予測候補データセット", final_day)

    print("[diagnosis] complete")
    # GitHub Actions の Summary にも件数だけを残す。生データ・parquet は保存/アップロードしない。
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(f"## {target.date()} 候補ファネル診断\n\n")
            fh.write("| 段階 | 行数 | 銘柄数 |\n|---|---:|---:|\n")
            for key in ("01_new_high", "02_fresh_break", "03_liquidity_pass",
                        "04b_after_common", "05_final_dataset"):
                item = result_rows.get(key)
                if item:
                    fh.write(f"| {item['label']} | {item['rows']:,} | {item['symbols']:,} |\n")
            fh.write("\n**設定:** ")
            fh.write(f"{B.HIGH_WINDOW}営業日高値 / クールダウン{B.BREAKOUT_COOLDOWN}営業日 / ")
            fh.write(f"売買代金下限 {B.MIN_TRADING_VALUE}億円\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
