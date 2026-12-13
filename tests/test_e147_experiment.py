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


class 直しを1つずつ入れる組(unittest.TestCase):
    """運用者の選択（2026-12-13）「①と②を別々に確かめる（推奨）」。組ごとに環境変数・置き場・説明のつく違いが変わる。"""

    def tearDown(self):
        E.use_variant("all")

    def test_組ごとの環境変数(self):
        self.assertEqual(E.fix_env(E.VARIANTS["lvs"]), {"SWEEP_LVS_COUNT_COVERAGE": "1"})
        self.assertEqual(E.fix_env(E.VARIANTS["cooldown"]), {"SWEEP_COOLDOWN_NEEDS_HISTORY": "1"})
        self.assertEqual(len(E.fix_env(E.VARIANTS["all"])), 4)
        self.assertEqual(E.fix_overrides(E.VARIANTS["lvs"]), {"LVS_COUNT_COVERAGE": True})
        self.assertEqual(E.FIX_OVERRIDES, E.fix_overrides(E.VARIANTS["all"]))

    def test_置き場は組ごと(self):
        self.assertTrue(E.use_variant("all").endswith(os.path.join("oof", "e147")))
        self.assertTrue(E.use_variant("lvs").endswith(os.path.join("oof", "e147_lvs")))
        self.assertEqual(E.ACTIVE, frozenset({"lvs"}))
        self.assertTrue(E.use_variant("cooldown").endswith(os.path.join("oof", "e147_cooldown")))
        with self.assertRaises(SystemExit):
            E.use_variant("scalecat")

    def test_クールダウンを入れない組では今だけの行は説明がつかない(self):
        p = pd.DataFrame({"Date": pd.to_datetime(["2020-01-10"]), "Code": ["A"], "pos": [370], "split": [False]})
        a0 = pd.DataFrame({"Date": pd.to_datetime(["2020-01-10"]), "Code": ["A"]})
        r = E.classify_rows(a0, a0.iloc[:0], p, high_window=368, cooldown=20, active={"lvs"})
        self.assertEqual((r["cooldown_start"], r["cooldown_other"], r["unexplained_only_a0"]), (0, 0, 1))
        r2 = E.classify_rows(a0, a0.iloc[:0], p, high_window=368, cooldown=20, active={"cooldown"})
        self.assertEqual((r2["cooldown_start"], r2["unexplained_only_a0"]), (1, 0))

    def test_入れていない直しの形の違いは説明がつかない(self):
        d = pd.to_datetime(["2021-06-20", "2018-05-01"])
        a0 = pd.DataFrame({"Date": d, "Code": ["A", "B"], "lvs_n_20": [0.0, 0.0], "scalecat_code": [5.0, 5.0]})
        c = a0.copy()
        c.loc[0, "lvs_n_20"] = np.nan
        c.loc[1, "scalecat_code"] = np.nan
        pos = pd.DataFrame({"Date": d, "Code": ["A", "B"], "pos": 0, "split": False})
        t = E.classify_columns(a0, c, ["lvs_n_20", "scalecat_code"], pos, set(), T("2021-07-01"), T("2018-09-28"),
                               active={"cooldown"}).set_index("col")
        self.assertEqual((t.loc["lvs_n_20", "unexplained"], t.loc["scalecat_code", "unexplained"]), (1, 1))
        t2 = E.classify_columns(a0, c, ["lvs_n_20", "scalecat_code"], pos, set(), T("2021-07-01"), T("2018-09-28"),
                                active={"lvs"}).set_index("col")
        self.assertEqual((t2.loc["lvs_n_20", "lvs"], t2.loc["lvs_n_20", "unexplained"]), (1, 0))
        self.assertEqual(t2.loc["scalecat_code", "unexplained"], 1)

    def test_分けない組では分けた番号にしない(self):
        k = pd.DataFrame({"Date": pd.to_datetime(["2015-01-01", "2015-12-01"]), "Code": ["A", "A"]})
        self.assertFalse(E.bar_positions(k, split=False)["split"].any())
        self.assertTrue(E.bar_positions(k, split=True)["split"].all())


class 二を外した組(unittest.TestCase):
    """運用者の選択（2026-12-13）「①③⑤の組で確かめる（推奨）」。② を入れずに ①③⑤ をまとめる。"""

    def tearDown(self):
        E.use_variant("all")

    def test_環境変数と置き場(self):
        v = E.VARIANTS["lvs_scalecat_split"]
        self.assertEqual(E.fix_env(v), {"SWEEP_LVS_COUNT_COVERAGE": "1", "SWEEP_SCALECAT_SMALL_SPLIT": "1",
                                        "SWEEP_SPLIT_CODE_GAP_DAYS": "120"})
        self.assertEqual(E.fix_overrides(v), {"LVS_COUNT_COVERAGE": True, "SCALECAT_SMALL_SPLIT": True,
                                              "SPLIT_CODE_GAP_DAYS": 120})
        self.assertNotIn("SWEEP_COOLDOWN_NEEDS_HISTORY", E.fix_env(v))
        self.assertTrue(E.use_variant("lvs_scalecat_split").endswith(os.path.join("oof", "e147_lvs_scalecat_split")))
        self.assertEqual(E.ACTIVE, frozenset({"lvs", "scalecat", "split"}))

    def test_行の増減は分けた番号だけ説明がつく(self):
        p = pd.DataFrame({"Date": pd.to_datetime(["2020-01-10", "2020-01-11", "2020-01-12", "2020-01-13"]),
                          "Code": ["A", "S", "S", "B"], "pos": [370, 10, 380, 400], "split": [False, True, True, False]})
        a0 = pd.DataFrame({"Date": pd.to_datetime(["2020-01-10", "2020-01-11"]), "Code": ["A", "S"]})
        c = pd.DataFrame({"Date": pd.to_datetime(["2020-01-12", "2020-01-13"]), "Code": ["S", "B"]})
        r = E.classify_rows(a0, c, p, high_window=368, cooldown=20, active=E.VARIANTS["lvs_scalecat_split"])
        # 分けた番号の行は増えても減ってもよい。分けていない番号の行の増減は、② を入れないので説明がつかない
        self.assertEqual((r["split_only_a0"], r["split_only_c"]), (1, 1))
        self.assertEqual((r["cooldown_start"], r["cooldown_other"]), (0, 0))
        self.assertEqual((r["unexplained_only_a0"], r["unexplained_only_c"]), (1, 1))

    def test_列の違いは入れた直しの形だけ説明がつく(self):
        d = pd.to_datetime(["2021-06-20", "2018-05-01", "2019-03-01", "2023-01-05"])
        a0 = pd.DataFrame({"Date": d, "Code": ["A", "B", "S", "C"], "lvs_n_20": [0.0, 0.0, 1.0, 2.0],
                           "scalecat_code": [5.0, 5.0, 5.0, 5.0], "other": [1.0, 2.0, 3.0, 4.0]})
        c = a0.copy()
        c.loc[0, "lvs_n_20"] = np.nan          # ① 窓が元データの始まりより前にかかる
        c.loc[1, "scalecat_code"] = np.nan     # ③ Small 1 が出てくる前
        c.loc[2, "other"] = 9.0                # ⑤ 分けた番号の行
        c.loc[3, "other"] = 9.0                # どれにも当たらない
        pos = pd.DataFrame({"Date": d, "Code": ["A", "B", "S", "C"], "pos": 0, "split": [False, False, True, False]})
        t = E.classify_columns(a0, c, ["lvs_n_20", "scalecat_code", "other"], pos, set(), T("2021-07-01"),
                               T("2018-09-28"), active=E.VARIANTS["lvs_scalecat_split"]).set_index("col")
        self.assertEqual((t.loc["lvs_n_20", "lvs"], t.loc["lvs_n_20", "unexplained"]), (1, 0))
        self.assertEqual((t.loc["scalecat_code", "scalecat"], t.loc["scalecat_code", "unexplained"]), (1, 0))
        self.assertEqual((t.loc["other", "split"], t.loc["other", "unexplained"]), (1, 1))


class 本番に入れた後は止める(unittest.TestCase):
    def test_既定に直しが入っていれば準備しない(self):
        # 2026-12-14 から ①③⑤ は本番の既定（§121-4）。A0 が直す前の作りにならないので止める
        with self.assertRaises(SystemExit):
            E.check_base_is_unfixed()
        keep = {name: getattr(B, name) for name, _ in E.FIXES.values()}
        try:
            B.LVS_COUNT_COVERAGE, B.COOLDOWN_NEEDS_HISTORY, B.SCALECAT_SMALL_SPLIT, B.SPLIT_CODE_GAP_DAYS = False, False, False, 0
            E.check_base_is_unfixed()            # 直す前の作りなら通る
        finally:
            for name, v in keep.items():
                setattr(B, name, v)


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
