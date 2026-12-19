#!/usr/bin/env python3
"""
2009年からのデータの置き場（research/ext_data.py）と、それを使う週次の学習（retrain-weekly.yml）・毎日の予測（predict.yml）の
テスト（2026-12-19。運用者の選択「7本とも C」「予測も2009年〜で作る」。docs/MODEL_ADOPTION_RULES.md §135-2）。値は合成。

- 変換の突き合わせの規則（実験146 と同じ）・止める条件
- 週次の学習データの確かめ: 通る形と、止める形（同じ行の重なり・列の欠け・ラベルの定義・古い年の足りなさ・片方だけの行・
  同じ行のラベルの違い）。値の違いは数えるだけで止めない（履歴の長さで値が変わる列は違ってよい）
- 置き換え: data-raw だけの学習データを控え、2009年〜の学習データを置く（_meta.json も）
- ワークフロー: 置き場は data-raw に上げた後で作り、research/_data の外に置く。学習と予測の両方が置き場から特徴量を作る
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))

import ext_data as X  # noqa: E402
import jq_archive_convert as JC  # noqa: E402
import label_specs as LS  # noqa: E402


def good_report():
    kinds = {}
    for k in JC.KINDS:
        kinds[k] = {"older_rows": 10, "compare": {"raw": 100, "both": 100, "bulk_only": 0, "raw_only": 0,
                                                  "cols": {"Close": {"same": 100, "fmt": 0, "both_na": 0, "one_na": 0,
                                                                     "diff": 0}}}}
    kinds["bars"]["older_years"] = [{"year": 2009, "ohlc_bad": 0, "price_nonpos": 0, "vo_neg": 0}]
    kinds["bars"]["boundary"] = {"boundary": {"jump": 1}}
    return {"calendar": {"overlap_days": 50, "overlap_same": 50, "older_days": 1800}, "kinds": kinds}


class 変換の突き合わせ(unittest.TestCase):
    def test_許せる範囲なら通る(self):
        self.assertEqual(X.conversion_problems(good_report()), [])

    def test_外れたら理由を返す(self):
        r = good_report()
        r["kinds"]["bars"]["compare"]["bulk_only"] = 5                        # 5% が片方だけ
        r["kinds"]["fins"]["compare"]["cols"]["Close"]["diff"] = 1
        r["kinds"]["bars"]["boundary"]["boundary"]["jump"] = 3
        r["calendar"]["overlap_same"] = 49
        del r["kinds"]["margin"]
        probs = " / ".join(X.conversion_problems(r))
        for want in ("bars: 片方だけの行", "fins.Close: 食い違い", "境目で調整後の終値", "calendar", "margin: 変換の記録が無い"):
            self.assertIn(want, probs)

    def test_株価の係数は空と欠測を違いにしない(self):
        r = good_report()
        r["kinds"]["bars"]["compare"]["cols"]["AdjFactor"] = {"same": 50, "fmt": 0, "both_na": 0, "one_na": 50, "diff": 0}
        self.assertEqual(X.conversion_problems(r), [])

    def test_実験146と同じ規則(self):
        sys.path.insert(0, os.path.join(ROOT, "research", "exp"))
        import e146_old_data as E146
        self.assertEqual((X.ROW_TOL, X.VALUE_TOL), (E146.ROW_TOL, E146.VALUE_TOL))
        for r in (good_report(), {**good_report(), "calendar": {"overlap_days": 2, "overlap_same": 1}}):
            self.assertEqual(X.conversion_problems(r), E146.conversion_problems(r))


class 変換(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.tars = os.path.join(self.dir, "tars")
        self.raw = os.path.join(self.dir, "raw")
        self.out = os.path.join(self.dir, "ext", "raw")
        self.rep = os.path.join(self.dir, "ext", "convert.json")
        os.makedirs(self.tars)
        os.makedirs(self.raw)
        open(os.path.join(self.tars, "a.tar"), "w").close()
        open(os.path.join(self.raw, "bars_2026.parquet"), "w").close()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def fake_run(self, report, rc=0):
        def run(cmd, *a, **kw):
            self.cmd = cmd
            os.makedirs(self.out, exist_ok=True)
            with open(self.rep, "w", encoding="utf-8") as fh:
                json.dump(report, fh)
            return mock.Mock(returncode=rc)
        return run

    def test_保管もdataRawも無ければ止める(self):
        with self.assertRaises(SystemExit):
            X.convert(os.path.join(self.dir, "none"), self.raw, self.out, self.rep)
        shutil.rmtree(self.raw)
        os.makedirs(self.raw)
        with self.assertRaises(SystemExit):
            X.convert(self.tars, self.raw, self.out, self.rep)

    def test_作り直し_突き合わせが通れば済む(self):
        os.makedirs(self.out)
        open(os.path.join(self.out, "old.parquet"), "w").close()               # 前の回の残り
        with mock.patch.object(X.subprocess, "run", side_effect=self.fake_run(good_report())):
            rec = X.convert(self.tars, self.raw, self.out, self.rep)
        self.assertFalse(os.path.exists(os.path.join(self.out, "old.parquet")))  # 空にしてから変換に渡す
        self.assertEqual(self.cmd[self.cmd.index("--out") + 1], self.out)
        self.assertEqual(self.cmd[self.cmd.index("--raw") + 1], self.raw)
        self.assertEqual(rec["older_rows"]["bars"], 10)

    def test_変換の失敗と突き合わせの外れは止める(self):
        with mock.patch.object(X.subprocess, "run", side_effect=self.fake_run(good_report(), rc=1)):
            with self.assertRaises(SystemExit):
                X.convert(self.tars, self.raw, self.out, self.rep)
        bad = good_report()
        bad["kinds"]["bars"]["compare"]["raw_only"] = 50
        with mock.patch.object(X.subprocess, "run", side_effect=self.fake_run(bad)):
            with self.assertRaises(SystemExit):
                X.convert(self.tars, self.raw, self.out, self.rep)


def datasets():
    """2009年〜の合成の学習データ（1日8銘柄。label は setUp で付ける）。"""
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2009-11-05", "2026-11-19")
    codes = ["99990", "99991", "99992", "99993", "99994", "99995", "99996", "99997"]
    ext = pd.DataFrame({"Date": np.repeat(d, len(codes)), "Code": np.tile(codes, len(d))})
    ext["x1"] = rng.normal(size=len(ext))
    ext["x2"] = rng.normal(size=len(ext))
    return ext


class 学習データの確かめ(unittest.TestCase):
    def setUp(self):
        ext = datasets()
        # label は本番の定義（label_specs.labels）が返す値にそろえる（定義の中身はここでは問わない）
        self.labels = mock.patch.object(LS, "labels", side_effect=lambda f, algo="lgbm": f["y_true"])
        self.labels.start()
        ext["y_true"] = (np.arange(len(ext)) % 5 == 0).astype(float)
        ext["label"] = ext["y_true"]
        self.ext = ext
        base = ext[ext["Date"] >= pd.Timestamp(X.BASE_START)].copy()
        base.loc[base["Date"] < pd.Timestamp("2019-01-01"), "x2"] = np.nan    # 履歴が短い頃は欠測（違ってよい）
        self.base = base.reset_index(drop=True)

    def tearDown(self):
        self.labels.stop()

    def test_通る形(self):
        chk = X.check(self.ext, self.base, ["x1", "x2"])
        self.assertEqual(chk["problems"], [])
        self.assertEqual(chk["vs_base"]["base_only"], 0)
        self.assertEqual(chk["vs_base"]["ext_only"], 0)
        self.assertEqual(list(chk["vs_base"]["cols_diff"]), ["x2"])          # 違いは数えるだけ
        self.assertGreater(chk["rows_before_start"], X.MIN_OLD_ROWS)
        self.assertEqual(min(chk["years"]), 2009)
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            X.print_check(chk)
        self.assertIn("判定: 通る", buf.getvalue())

    def test_止める形(self):
        cases = []
        e = pd.concat([self.ext, self.ext.iloc[:1]], ignore_index=True)        # 同じ行の重なり
        cases.append((e, self.base, ["x1"], "同じ（銘柄・日）の行"))
        cases.append((self.ext, self.base, ["x1", "x9"], "学習する列が 1本無い"))
        e = self.ext.copy()
        e.loc[5, "label"] = 1 - e.loc[5, "label"]                              # ラベルの定義と合わない
        cases.append((e, self.base, ["x1"], "本番の +10% の定義と合わない"))
        e = self.ext[self.ext["Date"] >= pd.Timestamp("2016-01-04")]           # 古い年が足りない
        cases.append((e, self.base, ["x1"], "最初の日が"))
        b = pd.concat([self.base, self.base.assign(Code="99989")], ignore_index=True)   # data-raw の側だけの行が多い
        cases.append((self.ext, b, ["x1"], "data-raw だけの学習データにだけある行"))
        b = self.base.copy()
        b.loc[3, "label"] = 1 - b.loc[3, "label"]                              # 同じ行でラベルが違う
        cases.append((self.ext, b, ["x1"], "同じ行でラベルが"))
        for ext, base, cols, want in cases:
            probs = " / ".join(X.check(ext, base, cols)["problems"])
            self.assertIn(want, probs)

    def test_古い年の行の数の下限(self):
        e = self.ext[(self.ext["Date"] >= pd.Timestamp("2016-01-01")) | (self.ext["Date"] < pd.Timestamp("2010-01-01"))]
        probs = X.check(e, self.base, ["x1"])["problems"]
        self.assertEqual(len(probs), 1)                                       # 最初の日は 2009年のまま
        self.assertIn("行に足りない", probs[0])

    def test_ラベルの材料が無ければ止める(self):
        self.labels.stop()
        try:
            probs = " / ".join(X.check(self.ext, self.base, ["x1"])["problems"])
        finally:
            self.labels.start()
        self.assertIn("ラベルを確かめられない", probs)


class 置き換えと入口(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_置き換えは前のものを控えて_metaも替える(self):
        ext = os.path.join(self.dir, "ext", "dataset.parquet")
        dest = os.path.join(self.dir, "data", "dataset.parquet")
        copy = os.path.join(self.dir, "ext", "dataset_base.parquet")
        os.makedirs(os.path.dirname(ext))
        os.makedirs(os.path.dirname(dest))
        for p, v in ((ext, "E"), (dest, "B"), (ext.replace(".parquet", "_meta.json"), "EM"),
                     (dest.replace(".parquet", "_meta.json"), "BM")):
            with open(p, "w") as fh:
                fh.write(v)
        X.replace(ext, dest, copy)

        def text(p):
            with open(p) as fh:
                return fh.read()
        self.assertEqual(text(dest), "E")
        self.assertEqual(text(dest.replace(".parquet", "_meta.json")), "EM")
        self.assertEqual(text(copy), "B")
        self.assertFalse(os.path.exists(ext))

    def test_確かめが通らなければ置き換えない(self):
        ext = os.path.join(self.dir, "e.parquet")
        base = os.path.join(self.dir, "b.parquet")
        d = pd.bdate_range("2018-04-03", periods=10)
        f = pd.DataFrame({"Date": d, "Code": "99990", "label": 0.0, "x1": 1.0})
        f.to_parquet(ext)
        f.to_parquet(base)
        with mock.patch.object(X, "replace") as rp, self.assertRaises(SystemExit):
            X.main(["check", "--ext", ext, "--base", base, "--replace"])        # 古い年が無い
        rp.assert_not_called()

    def test_置き場はdata_rawの外(self):
        self.assertFalse(X.EXT_ROOT.startswith(X.DATA_DIR + os.sep))
        self.assertTrue(X.RAW_DIR.startswith(X.EXT_ROOT))
        self.assertEqual(X.BASE_START, __import__("train_production").OOF_FROM)
        with open(os.path.join(ROOT, ".gitignore"), encoding="utf-8") as fh:
            self.assertIn("research/_data_ext/", fh.read().splitlines())


class 窓の起点(unittest.TestCase):
    """out-of-fold の窓は 2018-04-03 起点のまま（運用者の選択「今と同じ期間（推奨）」）。古い行は各窓の学習にだけ入る。"""

    @staticmethod
    def frame(start, end="2024-06-28", per_day=6, seed=0):
        import train_production as TP

        rng = np.random.default_rng(seed)
        d = pd.bdate_range(start, end)
        n = len(d) * per_day
        x1 = rng.normal(size=n)
        f = pd.DataFrame({"Date": np.repeat(d, per_day), "Code": np.tile([f"9999{i}" for i in range(per_day)], len(d)),
                          "x1": x1, "x2": rng.normal(size=n)})
        f["label"] = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * x1 - 1.0)))).astype(int)
        for c in ("ref_end", "ref_rise", TP.OUTCOME_COL):
            f[c] = rng.normal(size=n)
        return f

    def test_窓は古い行を足しても同じで_起点は2018_04_03(self):
        import build_dataset as B
        import train_production as TP
        import walkforward as WF

        d_new = pd.Series(pd.bdate_range("2018-04-03", "2026-11-19"))
        d_old = pd.Series(pd.bdate_range("2009-11-05", "2026-11-19"))
        key = lambda fs: [(f.train_end, f.test_start, f.test_end) for f in fs]  # noqa: E731
        f_old, f_new = TP.oof_folds(d_old), TP.oof_folds(d_new)
        self.assertEqual(key(f_old), key(f_new))
        self.assertEqual({f.train_start for f in f_old}, {"2018-04-03"})
        # 今までの作り（data-raw だけの学習データの最初の日 2018-04-03 が起点）と同じ窓
        plain = WF.make_folds(pd.to_datetime(d_new), min_train_months=TP.OOF_MIN_TRAIN_MONTHS,
                              test_months=TP.OOF_TEST_MONTHS, step_months=TP.OOF_STEP_MONTHS,
                              embargo_days=B.RISE_HORIZON)
        self.assertEqual(key(f_new), key(plain))
        self.assertEqual(f_new[0].test_start[:7], "2021-05")                # 2021年春から（訓練の終わり 2021-04-03 + エンバーゴ）
        self.assertEqual(len(f_new), 12)        # 最後の窓は短く、テストの行が 200 に満たなければ採点しない（今は11窓を採点）

    def test_採点する行は同じで_学習には古い行も入る(self):
        import train_production as TP

        old = self.frame("2015-01-05")
        new = old[old["Date"] >= pd.Timestamp("2018-04-03")].reset_index(drop=True)
        params = {"n_estimators": 5, "learning_rate": 0.1, "num_leaves": 4, "min_child_samples": 5, "verbose": -1,
                  "random_state": 0}
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            o_old = TP.oof_scores(old, ["x1", "x2"], params)
            o_new = TP.oof_scores(new, ["x1", "x2"], params)
        key = ["Code", "Date"]
        self.assertTrue(o_old[key].reset_index(drop=True).equals(o_new[key].reset_index(drop=True)))
        self.assertGreaterEqual(o_new["Date"].min(), pd.Timestamp("2021-04-01"))
        self.assertFalse(np.allclose(o_old["score"].to_numpy(), o_new["score"].to_numpy()))   # 学習の行が違う


class ワークフロー(unittest.TestCase):
    def load(self, name, job):
        import yaml

        with open(os.path.join(ROOT, ".github", "workflows", name), encoding="utf-8") as fh:
            wf = yaml.safe_load(fh)
        steps = wf["jobs"][job]["steps"]
        return wf, steps, [s.get("name") for s in steps]

    def test_週次は上げた後で置き場を作り_確かめてから学習する(self):
        wf, steps, names = self.load("retrain-weekly.yml", "retrain")
        i = names.index
        self.assertLess(i("Upload refreshed raw data"), i("Download archive"))
        self.assertLess(i("Build dataset"), i("Build dataset from 2009"))
        self.assertLess(i("Download archive"), i("Add swap"))
        self.assertLess(i("Add swap"), i("Build dataset from 2009"))
        self.assertLess(i("Build dataset from 2009"), i("Resolve scope"))
        dl = steps[i("Download archive")]
        self.assertEqual(dl["env"]["GH_DOWNLOAD_REQUIRED"], "1")
        self.assertIn("scripts/gh_release_download.sh jq-archive research/_data/jq_archive", dl["run"])
        run = steps[i("Build dataset from 2009")]["run"]
        self.assertIn("python3 research/ext_data.py convert", run)
        self.assertIn("--data-dir research/_data_ext/raw", run)
        self.assertIn("--out research/_data_ext/dataset.parquet", run)
        self.assertIn("python3 research/ext_data.py check --base research/_data/dataset.parquet --replace", run)
        for name, script in (("Tune ranking model", "tune_ltr.py"), ("Train ranking model", "train_ltr.py"),
                             ("Tune 5-day ranking model", "tune_ltr5.py"), ("Train 5-day ranking model", "train_ltr5.py")):
            self.assertIn(f"research/{script} --data-dir research/_data_ext/raw", steps[i(name)]["run"], name)
        self.assertGreaterEqual(steps[i("Train extra models")]["timeout-minutes"], 60)
        for s in steps:
            if "Upload" in (s.get("name") or "") and "run" in s:
                self.assertNotIn("_data_ext", s["run"], s["name"])                 # 置き場は data-raw に上げない

    def test_予測も置き場から特徴量を作る(self):
        wf, steps, names = self.load("predict.yml", "predict")
        i = names.index
        self.assertGreaterEqual(wf["jobs"]["predict"]["timeout-minutes"], 120)
        self.assertLess(i("Trading-day gate"), i("Download archive"))
        self.assertLess(i("Download archive"), i("Add swap"))
        self.assertLess(i("Add swap"), i("Build prediction dataset"))
        for n in ("Download archive", "Add swap", "Build prediction dataset"):
            self.assertEqual(steps[i(n)]["if"], "steps.gate.outputs.run != 'false'", n)   # 休場日は飛ばす
        self.assertEqual(steps[i("Download archive")]["env"]["GH_DOWNLOAD_REQUIRED"], "1")
        run = steps[i("Build prediction dataset")]["run"]
        self.assertIn("python3 research/ext_data.py convert", run)
        self.assertIn("--keep-unlabeled --data-dir research/_data_ext/raw", run)
        self.assertIn("--out research/_data/dataset_predict.parquet", run)


if __name__ == "__main__":
    unittest.main()
