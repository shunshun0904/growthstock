#!/usr/bin/env python3
"""
実験160 の+15% の lgbm（lgbm_k15）の回（台本は e160_old_data_rest.py。docs/MODEL_ADOPTION_RULES.md §135）。

Run Experiment の actions/cache の置き場と順番待ち（concurrency）は実験のファイル名ごとなので、7本を並べて回せるように
モデルごとに入口のファイルを分けた。1回目は archive=convert、2回目以降は archive=no で、同じファイルを回すと続きから。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e160_old_data_rest as E  # noqa: E402

MODEL = "lgbm_k15"

if __name__ == "__main__":
    sys.exit(E.main(["--model", MODEL] + sys.argv[1:]))
