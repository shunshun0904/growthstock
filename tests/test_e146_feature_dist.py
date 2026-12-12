"""
research/exp/e146_feature_dist.py（昔のデータを足す前と後の特徴量の分布）のテスト。値はすべて作り物。
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))
import e146_feature_dist as D  # noqa: E402


def frames(seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-01", "2020-12-31")
    rows = [{"Date": d, "Code": f"{1000 + i}0"} for d in days for i in range(3)]
    ext = pd.DataFrame(rows)
    n = len(ext)
    ext["x"] = rng.normal(0, 1, n)
    ext["flag"] = rng.integers(0, 2, n).astype(float)
    ext["mkt_code"] = rng.choice([101.0, 102.0, 104.0], n)
    ext["late"] = np.where(ext["Date"] >= "2018-04-03", rng.normal(size=n), np.nan)   # 足した期間は全部欠測
    ext.loc[ext["Date"] < "2018-04-03", "x"] += 1.0                                   # 足した期間だけずらす
    base = ext[ext["Date"] >= "2018-04-03"].copy()
    ext.loc[ext.index[-10:], "flag"] = 1 - ext.loc[ext.index[-10:], "flag"]           # 2018-04 以降の10行だけ値が違う
    return base.reset_index(drop=True), ext.reset_index(drop=True)


class Pieces(unittest.TestCase):
    def test_kinds(self):
        base, ext = frames()
        k = D.kinds(pd.concat([base, ext]), ["x", "flag", "mkt_code", "late"])
        self.assertEqual(k, {"x": "cont", "flag": "disc", "mkt_code": "cat", "late": "cont"})

    def test_stats_and_hist(self):
        rng = np.random.default_rng(1)
        x = np.append(rng.normal(size=1000), [np.nan] * 10)
        s = D.cont_stats(x)
        self.assertEqual((s["rows"], s["n"]), (1010, 1000))
        self.assertAlmostEqual(s["q50"], float(np.nanmedian(x)))
        self.assertAlmostEqual(s["missing"], 10 / 1010)
        e = D.edges_for(x)
        self.assertEqual(len(e), D.N_BINS + 1)
        h = D.hist(x, e)
        self.assertAlmostEqual(sum(h["p"]) + h["under"] + h["over"], 1.0, places=5)
        self.assertGreater(h["under"], 0)

    def test_constant_column_gets_one_bin(self):
        e = D.edges_for(np.array([2.0, 2.0, np.nan]))
        self.assertEqual(len(e), 2)
        self.assertEqual(D.hist(np.array([2.0, 2.0]), e)["p"], [1.0])

    def test_psi_and_bands(self):
        self.assertAlmostEqual(D.psi([0.5, 0.5], [0.5, 0.5]), 0.0)
        self.assertGreater(D.psi([0.9, 0.1], [0.1, 0.9]), 1.0)
        self.assertEqual([D.band_of(v) for v in (1.0, 0.995, 0.7, 0.2, 0.005, 0.0)],
                         ["null", "null", "most", "some", "filled", "filled"])

    def test_cat_shares(self):
        c = D.cat_shares(pd.Series([101.0, 101.0, 102.0, np.nan]))
        self.assertEqual((c["card"], c["n"]), (2, 3))
        self.assertAlmostEqual(c["shares"]["101"], 2 / 3, places=5)


class Summary(unittest.TestCase):
    def test_summarize(self):
        base, ext = frames()
        a = pd.Timestamp("2018-04-03")
        out = D.summarize(base, ext, ["x", "flag", "mkt_code", "late"], a)
        m = out["meta"]
        self.assertEqual(m["groups"]["added"]["rows"], int((ext["Date"] < a).sum()))
        self.assertEqual(m["groups"]["before"]["rows"], len(base))
        self.assertEqual(m["groups"]["after"]["rows"], len(ext))
        for g in D.GROUPS:
            self.assertEqual(sum(m["band_counts"][g].values()), 4)
        f = {r["col"]: r for r in out["features"]}
        self.assertEqual(f["late"]["band"]["added"], "null")
        self.assertEqual(f["late"]["band"]["before"], "filled")
        self.assertEqual(m["band_cross"].get("filled>null"), 1)
        self.assertGreater(f["x"]["psi"]["added"], 0.5)          # 足した期間だけ平均が 1 ずれている
        self.assertGreater(f["x"]["ks"]["added"], 0.3)
        self.assertLess(f["x"]["psi"]["after"], f["x"]["psi"]["added"])
        self.assertAlmostEqual(f["flag"]["recent_diff"], 10 / len(base), places=6)
        self.assertEqual(f["x"]["recent_diff"], 0.0)
        self.assertEqual(len(f["x"]["miss_by_year"]), len(m["years"]))
        self.assertEqual(f["late"]["miss_by_year"][0], 1.0)       # 2015 年は全部欠測
        self.assertIn("cats", f["mkt_code"])
        self.assertEqual(f["mkt_code"]["cats"]["before"]["card"], 3)
        self.assertEqual(sum(r["cols"] for r in out["macros"]), 4)

    def test_category_labels_from_master(self):
        with tempfile.TemporaryDirectory() as td:
            pd.DataFrame({"S33": ["0050", "3050"], "S33Nm": ["水産", "食料"], "S17": ["1", "2"], "S17Nm": ["a", "b"],
                          "Mkt": ["0101", "0102"], "MktNm": ["一部", "二部"], "ScaleCat": ["-", "TOPIX Small 1"]}
                         ).to_parquet(os.path.join(td, "master_hist_2016.parquet"), index=False)
            lab = D.category_labels(td, {"scalecat_code": ["0", "1"]})
            self.assertEqual(lab["s33_code"], {"50": "水産", "3050": "食料"})
            self.assertEqual(lab["mkt_code"], {"101": "一部", "102": "二部"})
            self.assertEqual(lab["scalecat_code"], {"0": "-", "1": "TOPIX Small 1"})
            # 値の数が合わなければ規模区分の名前は付けない
            self.assertEqual(D.category_labels(td, {"scalecat_code": ["0"]})["scalecat_code"], {})


if __name__ == "__main__":
    unittest.main()
