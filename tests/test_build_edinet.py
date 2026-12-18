#!/usr/bin/env python3
"""
research/build_dataset.attach_edinet（有報の core+mcap 47列を学習データ・予測データに付ける段。2026-12-19 の週次から本番。
docs/MODEL_ADOPTION_RULES.md §124）。合成の EDINET の財務（tests/test_edinet_features.fin_rows）で:

- 値: research/edinet_features の作り（提出日の125日後から使う）とそのまま同じ。行の数と順番は変えない
- 遅れ: 提出日の124日後の行には付かず、125日後の行から付く（EDINET_LAG_DAYS の既定 125。SWEEP_EDINET_LAG_DAYS で変えられる）
- 時価総額（億円）との組み合わせ7列も付く
- ファイルが無い・空・読めない: 学習データは止める。予測（--keep-unlabeled）は止めずに47列を欠測で出す
  （運用者の選択 2026-12-13「学習は止め、予測は続ける（推奨）」）
- 47列は features.GROUPS["edinet_core_mcap"] で、本番の既定の列の組の後ろ47列
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_dataset as B  # noqa: E402
import edinet_features as EF  # noqa: E402
import features as F  # noqa: E402
from test_edinet_features import fin_rows  # noqa: E402

COLS = list(F.GROUPS["edinet_core_mcap"])


def fin_frame():
    """2社・4年度。1社目は毎年6/25 に提出、2社目は3年度だけ。"""
    rows = fin_rows("10000", [2020, 2021, 2022, 2023], [100.0, 80.0, 90.0, 120.0],
                    op=[10.0, -5.0, 8.0, 12.0], ni=[6.0, -8.0, 5.0, 9.0],
                    cash_dividends_paid=[1.0, 1.0, 1.0, 2.0], retained_earnings=[50.0, 40.0, 45.0, 60.0])
    rows += fin_rows("20000", [2021, 2022, 2023], [500.0, 550.0, 600.0])
    return pd.DataFrame(rows)


def samples_frame():
    """順番をわざと日付順にしない。2023 の提出（2023-06-25）の 124日後・125日後の行を含む。"""
    sub = pd.Timestamp("2023-06-25")
    d = pd.DataFrame({
        "Code": ["10000", "20000", "10000", "10000", "20000", "30000", "10000"],
        "Date": [sub + pd.Timedelta(days=125), sub + pd.Timedelta(days=125), sub + pd.Timedelta(days=124),
                 pd.Timestamp("2021-01-10"), pd.Timestamp("2024-01-10"), pd.Timestamp("2024-01-10"),
                 pd.Timestamp("2025-03-03")],
        "market_cap": [10.0, 50.0, 10.0, 8.0, 55.0, 3.0, 12.0],            # 億円
    })
    d.index = [70, 10, 30, 50, 20, 60, 40]
    return d


@contextlib.contextmanager
def data_dir(fin=None, raw=None):
    with tempfile.TemporaryDirectory() as t:
        path = os.path.join(t, "edinet_fin.parquet")
        if fin is not None:
            fin.to_parquet(path, index=False)
        if raw is not None:
            with open(path, "wb") as fh:
                fh.write(raw)
        yield t


def run(samples, d, keep_unlabeled=False):
    out = io.StringIO()
    with mock.patch.object(B, "KEEP_UNLABELED", keep_unlabeled), contextlib.redirect_stdout(out):
        got, info = B.attach_edinet(samples, d)
    return got, info, out.getvalue()


class 列(unittest.TestCase):
    def test_production_tail_is_the_47_columns(self):
        self.assertEqual(len(COLS), 47)
        self.assertEqual(COLS, EF.columns("core") + EF.columns("mcap"))
        self.assertEqual(F.columns(F.EDINET_PRESET)[-47:], COLS)
        # 2026-12-19 の週次から本番は、その後ろに週次の信用残の8列（第2版。§133-1）が続く428列
        self.assertEqual(F.columns(F.DEFAULT_PRESET)[-55:-8], COLS)
        self.assertEqual(B.EDINET_LAG_DAYS, 125)


class 値(unittest.TestCase):
    def test_same_values_as_edinet_features_with_the_lag(self):
        s = samples_frame()
        with data_dir(fin_frame()) as d:
            got, info, log = run(s.copy(), d)
        want = EF.attach(s[["Code", "Date", "market_cap"]],
                         EF.feature_frame(EF.annual_panel(fin_frame(), lag_days=125)))
        self.assertEqual(list(got.index), list(s.index))                      # 行の数と順番は変えない
        self.assertEqual(list(got["Code"]), list(s["Code"]))
        pd.testing.assert_frame_equal(got[COLS], want[COLS].astype(float), check_dtype=False)
        self.assertEqual(info["lagDays"], 125)
        self.assertEqual(info["rows"], len(s))
        self.assertEqual(info["companies"], 2)
        self.assertIn("[edinet]", log)

    def test_lag_boundary(self):
        s = samples_frame()
        with data_dir(fin_frame()) as d:
            got, _, _ = run(s.copy(), d)
        # 2023-06-25 提出の値は 125日後（2023-10-28）から。124日後はひとつ前の年度（2022）の値
        on, before = got.loc[70], got.loc[30]
        self.assertAlmostEqual(on["ed_revenue_yoy1"], EF.sym(pd.Series([120.0]), pd.Series([90.0]))[0])
        self.assertAlmostEqual(before["ed_revenue_yoy1"], EF.sym(pd.Series([90.0]), pd.Series([80.0]))[0])
        # 2021-01-10 は 2020 年度（2020-06-25 提出 → 2020-10-28 から。2021 年度は 2021-10-28 から）
        self.assertTrue(np.isnan(got.loc[50, "ed_revenue_yoy1"]))           # 2020 年度に前年が無い
        self.assertTrue(got.loc[60, COLS].isna().all())                       # EDINET に無い銘柄

    def test_market_cap_columns_use_oku_yen(self):
        s = samples_frame()
        with data_dir(fin_frame()) as d:
            got, _, _ = run(s.copy(), d)
        # 1社目・2023 年度の配当の支払い 2.0（円の単位のまま）÷ 時価総額 10億円
        self.assertAlmostEqual(got.loc[70, "ed_div_yield"], 2.0 / (10.0 * EF.MCAP_UNIT))
        self.assertAlmostEqual(got.loc[70, "ed_re_mcap"], 60.0 / (10.0 * EF.MCAP_UNIT))

    def test_lag_can_be_changed_for_experiments(self):
        s = samples_frame()
        with data_dir(fin_frame()) as d, mock.patch.object(B, "EDINET_LAG_DAYS", 1):
            got, info, _ = run(s.copy(), d)
        self.assertEqual(info["lagDays"], 1)
        self.assertAlmostEqual(got.loc[30, "ed_revenue_yoy1"], EF.sym(pd.Series([120.0]), pd.Series([90.0]))[0])

    def test_env_override(self):
        with mock.patch.dict(B.SWEEP_OVERRIDES, {}, clear=True), contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.dict(os.environ, {"SWEEP_EDINET_LAG_DAYS": "90"}):
                self.assertEqual(B._sweep_override("EDINET_LAG_DAYS", 125, int), 90)
                self.assertEqual(B.SWEEP_OVERRIDES, {"EDINET_LAG_DAYS": 90})       # 効いたら meta に残る
            B.SWEEP_OVERRIDES.clear()
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SWEEP_EDINET_LAG_DAYS", None)
                self.assertEqual(B._sweep_override("EDINET_LAG_DAYS", 125, int), 125)
                self.assertEqual(B.SWEEP_OVERRIDES, {})


class ファイルが無いとき(unittest.TestCase):
    def check(self, **kw):
        s = samples_frame()
        with data_dir(**kw) as d:
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(B, "KEEP_UNLABELED", False):
                B.attach_edinet(s.copy(), d)
            self.assertIn("学習データは作らない", str(cm.exception))
            got, info, log = run(s.copy(), d, keep_unlabeled=True)
        self.assertEqual(list(got.index), list(s.index))
        self.assertTrue(got[COLS].isna().all().all())
        self.assertEqual(info["covered"], 0)
        self.assertIn("missing", info)
        self.assertIn("[warn] [edinet]", log)

    def test_missing_file(self):
        self.check()

    def test_empty_file(self):
        self.check(fin=fin_frame().iloc[0:0])

    def test_broken_file(self):
        self.check(raw=b"not a parquet file")


if __name__ == "__main__":
    unittest.main()
