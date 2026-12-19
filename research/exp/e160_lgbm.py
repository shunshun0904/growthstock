#!/usr/bin/env python3
"""
実験160 の+10% の lgbmの回（台本は e160_old_data_rest.py。docs/MODEL_ADOPTION_RULES.md §135）。

運用者の依頼（2026-12-19「含んでいると思ってました。これだけ実験しない理由もないので、こちらも追加でお願いします。」）で
後から足した。探索は本番の週次と同じ tuning.tune。1回目は archive=convert、2回目以降は archive=no で、同じファイルを回すと続きから。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e160_old_data_rest as E  # noqa: E402

MODEL = "lgbm"

if __name__ == "__main__":
    sys.exit(E.main(["--model", MODEL] + sys.argv[1:]))
