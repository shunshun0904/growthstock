"""実験147 の台本（research/exp/e147_data_fixes.py）の突き合わせと採点の行のテスト。値は合成。"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "exp"))

import build_dataset as B  # noqa: E402
import e147_data_fixes as E  # noqa: E402


def T(s):
    return pd.Timestamp(s)


class 直しの差し替えの名前(unittest.TestCase):
    def test_build_dataset_にある名前だけを使う(self):
        for name in E.FIX_OVERRIDES:
            self.assertTrue(hasattr(B, name), name)
            self.assertIn(f"SWEEP_{name}", E.FIX_ENV)
        self.assertEqual(E.FIX_OVERRIDES["SPLIT_CODE_GAP_DAYS"], 120)

    def test_順位の列の名前(self):
        some = sorted(E.RANK_COLS)[0]
        self.assertTrue(some.endswith("_r"))


class 行の増減を分ける(unittest.TestCase):
    @staticmethod
    def pos(rows):
        return pd.DataFrame(rows, columns=["Date", "Code", "pos", "split"]).assign(Date=lambda x: pd.to_datetime(x["Date"]))

    def test_分け方(self):
        p = self.pos([("2020-01-10", "A", 370, False),     # 今だけ: 判定できる最初の日から2日目 → 履歴の始まりの直後
                      ("2020-01-11", "A", 500, False),     # 今だけ: 途中で判定できない日を挟む
                      ("2020-01-12", "S", 10, True),       # 今だけ: 分けた番号
                      ("2020-01-13", "S", 11, True),       # 直しただけ: 分けた番号
                      ("2020-01-14", "B", 400, False),     # 直しただけ: 説明がつかない
                      ("2020-01-15", "A", 600, False)])    # 両方
        a0 = pd.DataFrame({"Date": pd.to_datetime(["2020-01-10", "2020-01-11", "2020-01-12", "2020-01-15"]),
                           "Code": ["A", "A", "S", "A"]})
        c = pd.DataFrame({"Date": pd.to_datetime(["2020-01-13", "2020-01-14", "2020-01-15"]), "Code": ["S", "B", "A"]})
        r = E.classify_rows(a0, c, p, high_window=368, cooldown=20)
        self.assertEqual((r["only_a0"], r["only_c"], r["common"]), (3, 2, 1))
        self.assertEqual((r["cooldown_start"], r["cooldown_other"], r["split_only_a0"]), (1, 1, 1))
        self.assertEqual((r["split_only_c"], r["unexplained_only_c"]), (1, 1))
        self.assertEqual(r["changed_dates"], ["2020-01-10", "2020-01-11", "2020-01-12", "2020-01-13", "2020-01-14"])

    def test_判定できる最初の日から20日目は外す側に入らない(self):
        p = self.pos([("2020-01-10", "A", 388, False)])
        a0 = pd.DataFrame({"Date": pd.to_datetime(["2020-01-10"]), "Code": ["A"]})
        r = E.classify_rows(a0, a0.iloc[:0], p, high_window=368, cooldown=20)
        self.assertEqual((r["cooldown_start"], r["cooldown_other"]), (0, 1))


class 列の違いを分ける(unittest.TestCase):
    def setUp(self):
        self.rank = sorted(E.RANK_COLS)[0]
        d = pd.to_datetime(["2021-06-20", "2021-06-20", "2022-05-02", "2018-05-01", "2018-10-01"])
        self.a0 = pd.DataFrame({"Date": d, "Code": ["A", "S", "A", "B", "B"],
                                "lvs_n_20": [0.0, 0.0, 3.0, 0.0, 0.0],
                                "scalecat_code": [5.0, 5.0, 5.0, 5.0, 5.0],
                                self.rank: [0.1, 0.2, 0.3, 0.4, 0.5],
                                "label": [1, 0, 1, 0, 1],
                                "other": [1.0, 2.0, 3.0, 4.0, 5.0]})
        self.pos = pd.DataFrame({"Date": d, "Code": ["A", "S", "A", "B", "B"], "pos": 0,
                                 "split": [False, True, False, False, False]})

    def classify(self, c, changed=()):
        return E.classify_columns(self.a0, c, ["lvs_n_20", "scalecat_code", self.rank, "other"], self.pos,
                                  set(changed), T("2021-07-01"), T("2018-09-28")).set_index("col")

    def test_同じなら出ない(self):
        self.assertEqual(len(self.classify(self.a0.copy())), 0)

    def test_件数の欠測は元データの始まりの前だけ説明がつく(self):
        c = self.a0.copy()
        c.loc[[0, 2], "lvs_n_20"] = np.nan        # 0 は始まりの前（説明がつく）、2 は後（説明がつかない）
        t = self.classify(c)
        self.assertEqual((t.loc["lvs_n_20", "lvs"], t.loc["lvs_n_20", "unexplained"]), (1, 1))

    def test_始まりより後でも窓が欠ける行は今の側が0でなくても説明がつく(self):
        a0 = self.a0.copy()
        a0.loc[2, ["Date", "lvs_n_20"]] = [T("2021-07-10"), 2.0]     # 窓 (06-20, 07-10] は始まりの前にかかる
        pos = self.pos.copy()
        pos.loc[2, "Date"] = T("2021-07-10")
        c = a0.copy()
        c.loc[2, "lvs_n_20"] = np.nan
        t = E.classify_columns(a0, c, ["lvs_n_20"], pos, set(), T("2021-07-01"), T("2018-09-28")).set_index("col")
        self.assertEqual((t.loc["lvs_n_20", "lvs"], t.loc["lvs_n_20", "unexplained"]), (1, 0))

    def test_分けた番号の行は何が違ってもよい(self):
        c = self.a0.copy()
        c.loc[1, ["other", "label"]] = [9.0, 1]
        t = self.classify(c)
        self.assertEqual((t.loc["other", "split"], t.loc["label", "split"]), (1, 1))
        self.assertEqual(int(t["unexplained"].sum()), 0)

    def test_規模区分はSmall1の前の欠測だけ(self):
        c = self.a0.copy()
        c.loc[[3, 4], "scalecat_code"] = np.nan    # 3 は 2018-05（前）、4 は 2018-10（後）
        t = self.classify(c)
        self.assertEqual((t.loc["scalecat_code", "scalecat"], t.loc["scalecat_code", "unexplained"]), (1, 1))

    def test_順位は行の増減した日だけ説明がつく(self):
        c = self.a0.copy()
        c.loc[[0, 2], self.rank] = [0.9, 0.9]
        t = self.classify(c, changed=["2021-06-20"])
        self.assertEqual((t.loc[self.rank, "rowset"], t.loc[self.rank, "unexplained"]), (1, 1))

    def test_順位でない列は行の増減した日でも説明がつかない(self):
        c = self.a0.copy()
        c.loc[0, ["other", "label"]] = [9.0, 0]
        t = self.classify(c, changed=["2021-06-20"])
        self.assertEqual((t.loc["other", "unexplained"], t.loc["label", "unexplained"]), (1, 1))

    def test_ごく小さい計算の誤差は同じとみなす(self):
        c = self.a0.copy()
        c["other"] = c["other"] * (1 + 1e-12)
        self.assertEqual(len(self.classify(c)), 0)


class 採点は両方にある行だけ(unittest.TestCase):
    def test_鍵と答えで突き合わせる(self):
        a = pd.DataFrame({"Date": pd.to_datetime(["2023-01-04"] * 3), "Code": ["A", "B", "C"], "fold": 1,
                          "label": [1, 0, 1], "score": [0.9, 0.1, 0.5]})
        c = pd.DataFrame({"Date": pd.to_datetime(["2023-01-04"] * 3), "Code": ["B", "C", "D"], "fold": 1,
                          "label": [0, 0, 1], "score": [0.2, 0.4, 0.7]})
        x, y, bad = E.common_rows(a, c, "lgbm")
        self.assertEqual(x["Code"].tolist(), ["B"])        # A は直した側に無い、D は今の側に無い、C は答えが違う
        self.assertEqual(y["Code"].tolist(), ["B"])
        self.assertEqual(bad, 1)
        self.assertEqual(x["score"].tolist(), [0.1])
        self.assertEqual(y["score"].tolist(), [0.2])


class 窓は今の日付で作る(unittest.TestCase):
    def test_どちらかが下限に満たない窓は使わない(self):
        d = pd.Series(pd.bdate_range("2018-04-03", "2024-12-30"))
        frames = {"A0": pd.DataFrame({"Date": d}), "C": pd.DataFrame({"Date": d.iloc[::2].reset_index(drop=True)})}
        p = E.plan_model("lgbm", frames, T("2018-04-03"), (0,))
        self.assertTrue(len(p) > 0)
        both = p["n_test_A0"].ge(E.MIN_TEST_ROWS) & p["n_test_C"].ge(E.MIN_TEST_ROWS)
        self.assertTrue((p["use"] <= both).all())


if __name__ == "__main__":
    unittest.main()
