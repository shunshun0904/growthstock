#!/usr/bin/env python3
"""
予測の状態ファイル（public/data/prediction_status.json）の単体テスト。

2026-12-01 は高値更新が25銘柄あったが、20営業日のクールダウンで全部落ちて候補が0件になり、画面は前の日（11/30）の
予測を最新の予測のように出し続けた（運用者の依頼 2026-12-03「ダッシュボードの予測対象なし表示の改善」）。ここでは:

  - 件数（build_dataset.CandidateFunnel）から、状態（success / no_candidates / failed / data_unavailable）と、
    0件になった段（cooldown / liquidity / market_filter / common_stock_filter / unknown …）を正しく決めること
  - 推測で理由を付けないこと（特定できなければ unknown）
  - 2026-12-01 の実際の件数（日足 4,449 → 高値更新 25 → クールダウン後 0 → … → 最終 0）を再現すること
  - 0件の日の実行で、前に出した日（11/30）の予測を採点し直して上書きしないこと（predict_daily.freeze_past_days）
  - 失敗した日・日足が無い日は workflow の失敗時の段が状態だけを書くこと（関門の出力・predict.yml）

を固定する。件数は市場全体の数で、銘柄の値は使わない（合成の銘柄コードだけ）。

  python3 tests/test_prediction_status.py
"""
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))

import pandas as pd  # noqa: E402

import build_dataset as B  # noqa: E402
import predict_daily as PD  # noqa: E402
import prediction_status as PS  # noqa: E402
import trading_calendar as TC  # noqa: E402
import trading_day_gate as GATE  # noqa: E402


def funnel(date, counts, inactive=("market_cap", "fund_filter"), conditions=None):
    """build() が _meta.json に書く funnel の形。counts は段の順に {key: 件数}。"""
    return {
        "prediction_date": date,
        "stages": [{"key": k, "count": n, "active": k not in inactive} for k, n in counts.items()],
        "conditions": conditions or {"highWindow": 368, "cooldown": 20, "minTradingValue": 0.1},
    }


def counts(raw, new_high, cooldown, high_window=None, liquidity=None, market_filter=None,
           common_stock=None, final=None):
    """段の件数（後ろの段を省くと、前の段の数のまま）。時価総額の帯・財務の条件は今は掛けていない（前の段と同じ数）。"""
    hw = cooldown if high_window is None else high_window
    lq = hw if liquidity is None else liquidity
    mf = lq if market_filter is None else market_filter
    cs = mf if common_stock is None else common_stock
    fin = cs if final is None else final
    return {"raw_bars": raw, "new_high": new_high, "cooldown": cooldown, "high_window": hw,
            "liquidity": lq, "market_cap": lq, "market_filter": mf, "common_stock": cs,
            "fund_filter": cs, "final": fin}


#: 2026-12-01 の実際の件数（運用者の依頼の表。銘柄の値ではなく市場全体の数）
DEC1 = funnel("2026-12-01", counts(4449, 25, 0))


class Dec1Reproduction(unittest.TestCase):
    """2026-12-01: 日足 4,449 → 高値更新 25 → クールダウン後 0 → 売買代金 0 → 市場区分・普通株式 0 → 最終 0。"""

    def test_reason_is_cooldown(self):
        self.assertEqual(PS.classify(DEC1), (PS.NO_CANDIDATES, "cooldown"))

    def test_status_file_fields(self):
        st = PS.build_status(DEC1, "2026-11-30", 0, generated_at="2026-12-01T10:55:00+00:00")
        self.assertEqual(st["prediction_date"], "2026-12-01")
        self.assertEqual(st["prediction_status"], "no_candidates")
        self.assertEqual(st["no_candidate_reason"], "cooldown")
        self.assertEqual(
            {k: st[k] for k in PS.FLAT_FIELDS},
            {"raw_bar_count": 4449, "new_high_count": 25, "cooldown_pass_count": 0, "liquidity_pass_count": 0,
             "market_filter_pass_count": 0, "common_stock_pass_count": 0, "final_candidate_count": 0})
        # 予測の日と、候補がある最新の日（前の日の予測）を取り違えない
        self.assertEqual(st["latest_candidate_date"], "2026-11-30")
        self.assertNotEqual(st["prediction_date"], st["latest_candidate_date"])
        self.assertIsNone(st["detail"])
        self.assertEqual(st["schemaVersion"], PS.SCHEMA_VERSION)
        # 段の名前（画面に出す）
        labels = {s["key"]: s["label"] for s in st["stages"]}
        self.assertEqual(labels["new_high"], "約78週の高値更新")
        self.assertEqual(labels["cooldown"], "20営業日クールダウン適用後")
        self.assertIn("0.1億円以上", labels["liquidity"])
        self.assertEqual([s["key"] for s in st["stages"]], list(PS.STAGE_KEYS))
        self.assertFalse(next(s for s in st["stages"] if s["key"] == "market_cap")["active"])

    def test_written_file_round_trips(self):
        d = tempfile.mkdtemp()
        try:
            path = PS.write_status(PS.build_status(DEC1, "2026-11-30", 0), os.path.join(d, "s.json"))
            with open(path, encoding="utf-8") as fh:
                got = json.load(fh)
            self.assertEqual(got["prediction_status"], "no_candidates")
            self.assertEqual(got["no_candidate_reason"], "cooldown")
            self.assertFalse(os.path.exists(path + ".tmp"))
        finally:
            shutil.rmtree(d)

    def test_log_line_has_counts_only(self):
        line = PS.summary_line(PS.build_status(DEC1, "2026-11-30", 0))
        self.assertTrue(line.startswith("[status] "))
        for part in ("予測基準日 2026-12-01", "状態 no_candidates", "理由 cooldown", "new_high 25",
                     "cooldown 0", "候補がある最新の日 2026-11-30"):
            self.assertIn(part, line)
        self.assertNotIn("market_cap", line)          # 掛けていない段は出さない


class ReasonByStage(unittest.TestCase):
    def test_liquidity(self):
        """25 → クールダウン後 10 → 売買代金 0。"""
        f = funnel("2026-12-02", counts(4449, 25, 10, liquidity=0))
        self.assertEqual(PS.classify(f), (PS.NO_CANDIDATES, "liquidity"))
        st = PS.build_status(f, "2026-11-30", 0)
        self.assertEqual((st["new_high_count"], st["cooldown_pass_count"], st["liquidity_pass_count"]), (25, 10, 0))
        self.assertEqual(st["final_candidate_count"], 0)

    def test_market_filter(self):
        f = funnel("2026-12-02", counts(4449, 25, 3, market_filter=0))
        self.assertEqual(PS.classify(f), (PS.NO_CANDIDATES, "market_filter"))

    def test_common_stock_filter(self):
        f = funnel("2026-12-02", counts(4449, 25, 3, common_stock=0))
        self.assertEqual(PS.classify(f), (PS.NO_CANDIDATES, "common_stock_filter"))

    def test_high_window(self):
        f = funnel("2026-12-02", counts(4449, 4, 2, high_window=0))
        self.assertEqual(PS.classify(f), (PS.NO_CANDIDATES, "high_window"))

    def test_no_new_high(self):
        f = funnel("2026-12-02", counts(4449, 0, 0))
        self.assertEqual(PS.classify(f), (PS.NO_CANDIDATES, "no_new_high"))

    def test_inactive_stage_is_skipped(self):
        """掛けていない段（active False）は理由にしない。0件でも次の段を見る。"""
        f = funnel("2026-12-02", counts(4449, 25, 3, market_filter=0))
        for s in f["stages"]:
            if s["key"] == "liquidity":
                s.update(active=False, count=0)        # 起きない形だが、無効な段で止まらないこと
        self.assertEqual(PS.classify(f), (PS.NO_CANDIDATES, "market_filter"))

    def test_unknown_when_no_stage_is_zero(self):
        """どの段も0件でないのに最終候補が0件（数えていない所で落ちた）。推測で理由を付けない。"""
        f = funnel("2026-12-02", counts(4449, 25, 3, final=0))
        self.assertEqual(PS.classify(f), (PS.NO_CANDIDATES, "unknown"))

    def test_unknown_when_a_stage_is_missing(self):
        f = funnel("2026-12-02", counts(4449, 25, 3, final=0))
        f["stages"] = [s for s in f["stages"] if s["key"] not in ("high_window", "liquidity")]
        self.assertEqual(PS.classify(f), (PS.NO_CANDIDATES, "unknown"))

    def test_unknown_when_a_count_is_missing(self):
        f = funnel("2026-12-02", counts(4449, 25, 3, final=0))
        next(s for s in f["stages"] if s["key"] == "cooldown")["count"] = None
        self.assertEqual(PS.classify(f), (PS.NO_CANDIDATES, "unknown"))

    def test_unknown_when_final_count_is_missing(self):
        f = funnel("2026-12-02", counts(4449, 25, 3))
        f["stages"] = [s for s in f["stages"] if s["key"] != "final"]
        self.assertEqual(PS.classify(f), (PS.NO_CANDIDATES, "unknown"))

    def test_no_funnel(self):
        self.assertEqual(PS.classify(None), (None, None))


class StatusDecision(unittest.TestCase):
    def test_success_when_candidates_exist(self):
        """最終候補 5 → 候補あり（今の表示のまま）。"""
        f = funnel("2026-12-02", counts(4449, 30, 6, final=5))
        st = PS.build_status(f, "2026-12-02", 5)
        self.assertEqual((st["prediction_status"], st["no_candidate_reason"]), ("success", None))
        self.assertEqual(st["final_candidate_count"], 5)
        self.assertEqual(st["prediction_date"], st["latest_candidate_date"])

    def test_predictions_file_wins_over_counts(self):
        """状態は予測ファイルに載った候補の数で決める（件数との食い違いは推測で埋めない）。"""
        f = funnel("2026-12-02", counts(4449, 30, 6, final=5))
        st = PS.build_status(f, "2026-11-30", 0)
        self.assertEqual((st["prediction_status"], st["no_candidate_reason"]), ("no_candidates", "unknown"))
        self.assertEqual(st["final_candidate_count"], 0)
        f0 = funnel("2026-12-02", counts(4449, 25, 0))
        st0 = PS.build_status(f0, "2026-12-02", 4)
        self.assertEqual((st0["prediction_status"], st0["no_candidate_reason"]), ("success", None))
        self.assertEqual(st0["final_candidate_count"], 4)

    def test_no_bars_is_data_unavailable(self):
        """当日の日足が0件 → データ不足（予測対象なしとは別）。"""
        f = funnel("2026-12-02", counts(0, 0, 0))
        self.assertEqual(PS.classify(f), (PS.DATA_UNAVAILABLE, None))
        st = PS.build_status(f, "2026-11-30", 0)
        self.assertEqual((st["prediction_status"], st["no_candidate_reason"]), ("data_unavailable", None))
        self.assertEqual(st["raw_bar_count"], 0)

    def test_old_dataset_without_funnel(self):
        """件数の無い古いデータセット: 状態は success、件数は null、日付は候補がある最新の日（今までどおり）。"""
        st = PS.build_status(None, "2026-11-30", None)
        self.assertEqual((st["prediction_status"], st["no_candidate_reason"]), ("success", None))
        self.assertEqual(st["prediction_date"], "2026-11-30")
        self.assertTrue(all(st[k] is None for k in PS.FLAT_FIELDS))
        self.assertEqual(st["stages"], [])

    def test_write_rejects_unknown_status(self):
        with self.assertRaises(ValueError):
            PS.write_status({"prediction_status": "maybe"}, os.path.join(tempfile.gettempdir(), "x.json"))

    def test_failure_status_rejects_other_kinds(self):
        with self.assertRaises(ValueError):
            PS.failure_status("no_candidates", "2026-12-02", "2026-11-30")


class FailureFromWorkflow(unittest.TestCase):
    """workflow の失敗時の段（Record prediction status (failure)）から書く状態。"""

    OK = ("download=success gate=success model=success freshness=success build=success score=success "
          "live=success details=success valuations=success registry=success commit=success")

    def env(self, **kw):
        e = {"STALE": "false", "STALE_REASON": "", "LAST_BAR": "2026-12-01", "EXPECTED": "2026-12-01",
             "OUTCOMES": self.OK}
        e.update(kw)
        return e

    def test_build_failure_is_failed(self):
        st = PS.failure_from_env(self.env(OUTCOMES=self.OK.replace("build=success", "build=failure")
                                          .replace("score=success", "score=skipped")), "2026-11-30")
        self.assertEqual(st["prediction_status"], "failed")
        self.assertEqual(st["prediction_date"], "2026-12-01")
        self.assertIsNone(st["no_candidate_reason"])
        self.assertEqual(st["detail"]["failed_step"], "build")
        self.assertEqual(st["detail"]["failed_step_label"], "予測用データの作成")
        self.assertTrue(all(st[k] is None for k in PS.FLAT_FIELDS))      # 数えていない（0件ではない）
        self.assertEqual(st["latest_candidate_date"], "2026-11-30")

    def test_first_failed_step_is_named(self):
        out = self.OK.replace("details=success", "details=failure").replace("commit=success", "commit=failure")
        st = PS.failure_from_env(self.env(OUTCOMES=out), "2026-11-30")
        self.assertEqual(st["detail"]["failed_step"], "details")

    def test_download_failure_has_no_date(self):
        out = "download=failure gate=skipped model=skipped freshness=skipped build=skipped"
        st = PS.failure_from_env(self.env(OUTCOMES=out, LAST_BAR="", EXPECTED=""), "2026-11-30")
        self.assertEqual((st["prediction_status"], st["prediction_date"]), ("failed", None))
        self.assertEqual(st["detail"]["failed_step_label"], "生データの取り出し")

    def test_stale_bars_are_data_unavailable(self):
        reason = "2026-12-02 の日足が保存データに無い（最終バー 2026-12-01）。取り込みを疑う"
        st = PS.failure_from_env(self.env(STALE="true", STALE_REASON=reason, EXPECTED="2026-12-02"), "2026-12-01")
        self.assertEqual(st["prediction_status"], "data_unavailable")
        self.assertEqual(st["prediction_date"], "2026-12-02")          # 揃っているはずの日
        self.assertEqual(st["raw_bar_count"], 0)
        self.assertEqual(st["detail"]["message"], reason)
        self.assertIsNone(st["no_candidate_reason"])

    def test_freshness_failure_is_data_unavailable(self):
        out = self.OK.replace("freshness=success", "freshness=failure")
        st = PS.failure_from_env(self.env(OUTCOMES=out, EXPECTED=""), "2026-11-30")
        self.assertEqual(st["prediction_status"], "data_unavailable")
        self.assertEqual(st["prediction_date"], "2026-12-01")
        self.assertEqual(st["detail"]["failed_step"], "freshness")
        self.assertIn("鮮度", st["detail"]["message"])

    def test_outcomes_survive_folded_yaml(self):
        """predict.yml の >- は改行を空白にする。改行が残っても読めること。"""
        got = PS.parse_outcomes("download=success gate=success\nbuild=failure  score=skipped")
        self.assertEqual(got, {"download": "success", "gate": "success", "build": "failure", "score": "skipped"})

    def test_bad_dates_are_ignored(self):
        st = PS.failure_from_env(self.env(LAST_BAR="昨日", OUTCOMES="build=failure"), None)
        self.assertIsNone(st["prediction_date"])

    def test_main_writes_the_file(self):
        d = tempfile.mkdtemp()
        try:
            out = os.path.join(d, "prediction_status.json")
            env = self.env(OUTCOMES=self.OK.replace("score=success", "score=failure"))
            with patch.dict(os.environ, env), patch.object(PS, "published_asof", return_value="2026-11-30"):
                self.assertEqual(PS.main(["failure", "--out", out]), 0)
            with open(out, encoding="utf-8") as fh:
                got = json.load(fh)
            self.assertEqual((got["prediction_status"], got["prediction_date"]), ("failed", "2026-12-01"))
            self.assertEqual(got["detail"]["failed_step_label"], "候補の採点")
            self.assertEqual(got["latest_candidate_date"], "2026-11-30")
        finally:
            shutil.rmtree(d)

    def test_published_asof_falls_back_to_the_file(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "predictions.json")
            with open(p, "w", encoding="utf-8") as fh:
                json.dump({"asOf": "2026-11-30"}, fh)
            with patch.object(PS.subprocess, "run", side_effect=OSError("git が無い")):
                self.assertEqual(PS.published_asof(p), "2026-11-30")
                self.assertIsNone(PS.published_asof(os.path.join(d, "missing.json")))
        finally:
            shutil.rmtree(d)

    def test_run_info(self):
        with patch.dict(os.environ, {"GITHUB_RUN_ID": "123", "GITHUB_REPOSITORY": "o/r",
                                     "GITHUB_SERVER_URL": "https://github.com"}):
            self.assertEqual(PS.run_info(), {"id": "123", "url": "https://github.com/o/r/actions/runs/123"})
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(PS.run_info())


# ---------------------------------------------------------------- 件数の数え方（build_dataset）


def make_bars(closes, code, end="2026-12-01"):
    """1銘柄ぶんの日次バー（合成。カレンダーは連番の日とみなす。High=Close）。"""
    n = len(closes)
    d1 = dt.date.fromisoformat(end)
    return pd.DataFrame({
        "Date": [(d1 - dt.timedelta(days=n - 1 - i)).isoformat() for i in range(n)],
        "Code": [code] * n,
        "O": closes, "H": closes, "L": closes, "C": closes,
        "Vo": [100000] * n, "Va": [c * 100000 for c in closes],
        "AdjO": closes, "AdjH": closes, "AdjL": closes, "AdjC": closes, "AdjVo": [100000] * n,
    })


class FunnelCounting(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({"Date": ["2026-11-30", "2026-12-01", "2026-12-01", "2026-12-01", "2026-12-01"],
                             "Code": ["00010", "00010", "00020", "00020 ", "00030"],
                             "flag": [True, True, None, True, False]})

    def test_counts_unique_codes_on_the_last_day_only(self):
        df = self.frame()
        f = B.CandidateFunnel.for_bars(df)
        self.assertEqual(f.target, pd.Timestamp("2026-12-01"))
        self.assertEqual(f.stages, [{"key": "raw_bars", "count": 3, "active": True}])
        self.assertEqual(f.count(df, mask=df["flag"]), 2)                # 欠けた印は False
        self.assertEqual(f.count(df.iloc[0:0]), 0)

    def test_add_replaces_the_same_stage(self):
        df = self.frame()
        f = B.CandidateFunnel.for_bars(df)
        f.add("new_high", df, mask=df["flag"])
        f.add("new_high", df.iloc[:2])
        f.add("liquidity", df.iloc[:2], active=False)
        self.assertEqual([(s["key"], s["count"], s["active"]) for s in f.stages],
                         [("raw_bars", 3, True), ("new_high", 1, True), ("liquidity", 1, False)])

    def test_counting_errors_do_not_stop_the_build(self):
        """数え方の不具合（列が無いなど）で予測用データの作成を止めない。件数は null で、理由は unknown。"""
        f = B.CandidateFunnel.for_bars(self.frame())
        self.assertIsNone(f.add("new_high", pd.DataFrame({"Date": ["2026-12-01"]})))     # Code 列が無い
        self.assertEqual(f.stages[-1], {"key": "new_high", "count": None, "active": True})
        self.assertEqual(f.line(), "[funnel] 2026-12-01: raw_bars 3 → new_high -")
        self.assertEqual(PS.classify(f.as_dict()), (PS.NO_CANDIDATES, "unknown"))

    def test_no_dates_means_no_funnel(self):
        self.assertIsNone(B.CandidateFunnel.for_bars(pd.DataFrame({"Date": [None], "Code": ["00010"]})))

    def test_dict_and_log_line(self):
        f = B.CandidateFunnel.for_bars(self.frame())
        d = f.as_dict()
        self.assertEqual(d["prediction_date"], "2026-12-01")
        self.assertEqual(d["conditions"]["highWindow"], B.HIGH_WINDOW)
        self.assertEqual(d["conditions"]["cooldown"], B.BREAKOUT_COOLDOWN)
        self.assertEqual(d["conditions"]["minTradingValue"], B.MIN_TRADING_VALUE)
        json.dumps(d)                                                    # そのまま _meta.json に書ける
        self.assertEqual(f.line(), "[funnel] 2026-12-01: raw_bars 3")

    def test_dec1_shape_through_the_real_functions(self):
        """
        2026-12-01 の形を、build() と同じ関数（price_panel → mark_new_highs）で再現する。25銘柄は最終日に高値を
        更新しているが、直前20営業日にも更新しているのでクールダウンで全部落ちる。75銘柄は横ばい（更新なし）。
        """
        n = B.HIGH_WINDOW + 40
        rising = [make_bars([1000 + i for i in range(n)], f"9{k:03d}0") for k in range(25)]
        flat = [make_bars([1000] * n, f"8{k:03d}0") for k in range(75)]
        bars = pd.concat(rising + flat, ignore_index=True)
        f = B.CandidateFunnel.for_bars(bars)
        df = B.mark_new_highs(B.price_panel(bars), cooldown=20)
        samples = df[df["is_fresh_break"] == True]                       # noqa: E712
        f.add("new_high", df, mask=df["is_new_high"])
        f.add("cooldown", samples)
        for key in ("high_window", "liquidity", "market_cap", "market_filter", "common_stock", "fund_filter",
                    "final"):
            f.add(key, samples, active=key not in ("market_cap", "fund_filter"))
        got = {s["key"]: s["count"] for s in f.stages}
        self.assertEqual((got["raw_bars"], got["new_high"], got["cooldown"], got["final"]), (100, 25, 0, 0))
        self.assertEqual(PS.classify(f.as_dict()), (PS.NO_CANDIDATES, "cooldown"))
        st = PS.build_status(f.as_dict(), "2026-11-30", 0)
        self.assertEqual((st["prediction_date"], st["new_high_count"], st["cooldown_pass_count"]),
                         ("2026-12-01", 25, 0))

    def test_a_fresh_break_passes_the_cooldown(self):
        """横ばいから最終日に初めて高値を更新した銘柄は、クールダウンを通る（候補あり）。"""
        n = B.HIGH_WINDOW + 40
        bars = pd.concat([make_bars([1000] * (n - 1) + [1100], "70010"),
                          make_bars([1000 + i for i in range(n)], "70020")], ignore_index=True)
        f = B.CandidateFunnel.for_bars(bars)
        df = B.mark_new_highs(B.price_panel(bars), cooldown=20)
        f.add("new_high", df, mask=df["is_new_high"])
        f.add("cooldown", df[df["is_fresh_break"] == True])               # noqa: E712
        got = {s["key"]: s["count"] for s in f.stages}
        self.assertEqual((got["new_high"], got["cooldown"]), (2, 1))


# ---------------------------------------------------------------- 予測ファイルの凍結（predict_daily）


def row(date, code, score, rank=1):
    return {"date": date, "jqCode": f"{code}0", "code": code, "score": score, "rankInDay": rank}


class ZeroCandidateDayKeepsThePreviousPrediction(unittest.TestCase):
    """
    予測の日（12/1）に候補が0件だと、データセットの最新の日は前の日（11/30）。今までは 11/30 を採点し直して
    上書きしていた（「最新の日を予測し直した」）。0件の日の実行では 11/30 も前に出した値のまま。
    """

    DAYS = ["2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30"]
    RUN = {"trainedAt": "2026-11-28T00:00:00", "generatedAt": "2026-12-01T10:55:00+00:00"}

    def prev(self):
        return {"asOf": "2026-11-30", "dates": ["2026-11-24"] + self.DAYS,
                "generatedAt": "2026-11-30T10:50:00+00:00", "model": {"trainedAt": "2026-11-28T00:00:00"},
                "dayInfo": {"2026-11-30": {"trainedAt": "2026-11-28T00:00:00",
                                           "generatedAt": "2026-11-30T10:50:00+00:00"}},
                "candidates": [row("2026-11-26", "1111", 0.5), row("2026-11-30", "2222", 0.6),
                               row("2026-11-30", "3333", 0.4, 2)]}

    def rescored(self):
        return [row("2026-11-26", "1111", 0.9), row("2026-11-30", "3333", 0.8), row("2026-11-30", "2222", 0.2, 2)]

    def test_latest_day_is_frozen(self):
        rows, info, st = PD.freeze_past_days(self.rescored(), self.DAYS, self.prev(), self.RUN, freeze_latest=True)
        got = sorted((x["date"], x["code"], x["score"]) for x in rows)
        self.assertEqual(got, [("2026-11-26", "1111", 0.5), ("2026-11-30", "2222", 0.6),
                               ("2026-11-30", "3333", 0.4)])
        self.assertEqual(st["scored"], [])
        self.assertFalse(st["latest_overwritten"])
        self.assertEqual(info["2026-11-30"]["generatedAt"], "2026-11-30T10:50:00+00:00")   # 出したときの素性

    def test_without_the_flag_the_latest_day_is_rescored_as_before(self):
        rows, _, st = PD.freeze_past_days(self.rescored(), self.DAYS, self.prev(), self.RUN)
        latest = sorted((x["code"], x["score"]) for x in rows if x["date"] == "2026-11-30")
        self.assertEqual(latest, [("2222", 0.2), ("3333", 0.8)])
        self.assertTrue(st["latest_overwritten"])

    def test_first_run_still_scores_the_latest_day(self):
        """前のファイルにまだ無い日は、凍結の指定があっても今回の採点（初めて出す日）。"""
        prev = self.prev()
        prev["dates"] = prev["dates"][:-1]
        prev["candidates"] = [x for x in prev["candidates"] if x["date"] != "2026-11-30"]
        rows, _, st = PD.freeze_past_days(self.rescored(), self.DAYS, prev, self.RUN, freeze_latest=True)
        self.assertEqual(st["scored"], ["2026-11-30"])
        self.assertEqual(sorted(x["score"] for x in rows if x["date"] == "2026-11-30"), [0.2, 0.8])

    def test_no_new_prediction_day(self):
        self.assertTrue(PD.no_new_prediction_day({"prediction_date": "2026-12-01"}, self.DAYS))
        self.assertFalse(PD.no_new_prediction_day({"prediction_date": "2026-11-30"}, self.DAYS))
        self.assertFalse(PD.no_new_prediction_day(None, self.DAYS))
        self.assertFalse(PD.no_new_prediction_day({"prediction_date": "2026-12-01"}, []))

    def test_load_funnel(self):
        d = tempfile.mkdtemp()
        try:
            ds = os.path.join(d, "dataset_predict.parquet")
            meta = os.path.join(d, "dataset_predict_meta.json")
            self.assertIsNone(PD.load_funnel(ds))                       # 無い
            with open(meta, "w", encoding="utf-8") as fh:
                json.dump({"funnel": DEC1}, fh)
            self.assertEqual(PD.load_funnel(ds)["prediction_date"], "2026-12-01")
            with open(meta, "w", encoding="utf-8") as fh:
                json.dump({"funnel": {"stages": []}}, fh)
            self.assertIsNone(PD.load_funnel(ds))                       # 予測の日が無い
            with open(meta, "w", encoding="utf-8") as fh:
                fh.write("{壊れた")
            self.assertIsNone(PD.load_funnel(ds))
            with open(meta, "w", encoding="utf-8") as fh:
                json.dump([1, 2], fh)
            self.assertIsNone(PD.load_funnel(ds))
        finally:
            shutil.rmtree(d)


# ---------------------------------------------------------------- 関門の出力と workflow


class GateWritesDates(unittest.TestCase):
    """関門は失敗時の状態ファイルのために最終バーの日と揃っているはずの日を出す（判定は変えない）。"""

    def gate(self, now_jst, last_bar, as_of, force="false"):
        jst = dt.timezone(dt.timedelta(hours=9))
        fixed = dt.datetime(*now_jst, tzinfo=jst)

        class Now(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed.astimezone(tz)

        days, cov = [], []
        d = dt.date(2026, 11, 1)
        while d <= dt.date(2026, 12, 31):
            cov.append(d)
            if d.weekday() < 5:
                days.append(d)
            d += dt.timedelta(days=1)
        cal = TC.Calendar(days, cov)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            predictions = Path(directory) / "predictions.json"
            predictions.write_text('{"asOf":"%s"}' % as_of.isoformat())
            with patch.dict(os.environ, {"FORCE_PREDICT": force, "GITHUB_OUTPUT": str(output)}), \
                    patch.object(GATE.dt, "datetime", Now), \
                    patch.object(GATE.trading_calendar, "load", return_value=cal), \
                    patch.object(GATE, "last_bar_date", return_value=last_bar):
                self.assertEqual(GATE.main(["--data-dir", directory, "--predictions", str(predictions)]), 0)
            return dict(line.split("=", 1) for line in output.read_text().splitlines())

    def test_zero_candidate_day_runs_and_writes_dates(self):
        """12/1 は0件で asOf が 11/30 のまま。12/1 の夜の再実行も進む（凍結するので上書きしない）。"""
        out = self.gate((2026, 12, 1, 20, 0), dt.date(2026, 12, 1), dt.date(2026, 11, 30))
        self.assertEqual((out["run"], out["stale"]), ("true", "false"))
        self.assertEqual((out["last_bar"], out["expected"]), ("2026-12-01", "2026-12-01"))

    def test_missing_bars_write_the_expected_day(self):
        out = self.gate((2026, 12, 2, 20, 0), dt.date(2026, 12, 1), dt.date(2026, 12, 1))
        self.assertEqual((out["run"], out["stale"]), ("false", "true"))
        self.assertEqual((out["last_bar"], out["expected"]), ("2026-12-01", "2026-12-02"))
        self.assertIn("2026-12-02", out["stale_reason"])

    def test_force_leaves_expected_empty(self):
        out = self.gate((2026, 12, 2, 20, 0), dt.date(2026, 12, 2), dt.date(2026, 12, 2), force="true")
        self.assertEqual((out["run"], out["last_bar"], out["expected"]), ("true", "2026-12-02", ""))


class WorkflowRecordsTheStatus(unittest.TestCase):
    def setUp(self):
        import yaml
        with open(os.path.join(ROOT, ".github", "workflows", "predict.yml"), encoding="utf-8") as fh:
            self.wf = yaml.safe_load(fh)
        self.steps = self.wf["jobs"]["predict"]["steps"]
        self.names = [s.get("name") for s in self.steps]

    def step(self, name):
        return self.steps[self.names.index(name)]

    def test_commit_includes_the_status_file(self):
        run = self.step("Commit predictions")["run"]
        # 無いときに git add で止まらないよう、あるときだけ足す（予測のコミットを止めない）
        self.assertIn("if [ -e public/data/prediction_status.json ]; then git add public/data/prediction_status.json; fi",
                      run)
        first_add = next(ln for ln in run.splitlines() if ln.strip().startswith("git add -A"))
        self.assertNotIn("prediction_status", first_add)

    def test_failure_step(self):
        s = self.step("Record prediction status (failure)")
        self.assertEqual(s["if"], "always() && (failure() || steps.gate.outputs.stale == 'true')")
        self.assertIn("python3 research/prediction_status.py failure", s["run"])
        # 状態ファイルだけをコミットする（predictions.json と履歴には触れない）
        adds = [ln.strip() for ln in s["run"].splitlines() if ln.strip().startswith("git add")]
        self.assertEqual(adds, ["git add public/data/prediction_status.json"])
        # 最後の「日足が無ければ赤にする」段より前に置く（赤にする前に書く）
        self.assertLess(self.names.index("Record prediction status (failure)"),
                        self.names.index("Fail if bars are missing"))
        # 失敗した段の名前に使う id が workflow にある
        ids = {st.get("id") for st in self.steps}
        for key, _ in PS.FAILED_STEPS:
            self.assertIn(key, ids)
            self.assertIn(f"{key}=${{{{ steps.{key}.outcome }}}}", s["env"]["OUTCOMES"])
        for k in ("STALE", "STALE_REASON", "LAST_BAR", "EXPECTED"):
            self.assertIn(k, s["env"])


if __name__ == "__main__":
    unittest.main()
