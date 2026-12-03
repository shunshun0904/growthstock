#!/usr/bin/env python3
"""
予測の状態ファイル（public/data/prediction_status.json）を作る。

候補が0件の日（2026-12-01: 高値更新は25銘柄あったが、20営業日のクールダウンで全部落ちた）に、画面が前の日（11/30）の予測を
最新の予測のように出し続けていた。候補を作る条件・クールダウン・モデルは変えずに、**その日の絞り込みの各段の件数と、
予測がどう終わったか**を記録して、画面が「予測対象なし」「失敗」「データ不足」を取り違えないようにする
（運用者の依頼 2026-12-03「ダッシュボードの予測対象なし表示の改善」。docs/OPERATIONS.md「予測の状態ファイル」）。

予測ファイル（predictions.json）の asOf（候補がある最新の日）の意味は変えない。関門・スプレッドシートへの追記・
割安度・ニュースなど10か所以上がその意味で読んでいるため。状態は別のファイルに書き、画面だけが読む。

  prediction_status   success（候補あり）/ no_candidates（正常に終わったが候補なし）/
                      failed（予測の処理が失敗）/ data_unavailable（要る日足が無い）
  no_candidate_reason 候補が0件になった段（最初に0件になった段）。候補ありと失敗・データ不足では null。
                      no_new_high（高値更新が無い）/ cooldown / high_window / liquidity / market_cap /
                      market_filter / common_stock_filter / fund_filter / unknown（どの段か特定できない）

件数は build_dataset.py の build() が予測用（--keep-unlabeled）のときに数える（CandidateFunnel。最終バーの日だけ）。
理由は件数だけから決める。推測で理由を付けない（特定できなければ unknown）。

失敗した日は、workflow の失敗時の段からこのファイルだけを書く（predictions.json と履歴には触れない）:
  python3 research/prediction_status.py failure
（必要な値は環境変数で渡す。下の failure_from_env）
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATUS_PATH = os.path.join(ROOT, "public", "data", "prediction_status.json")
PRED_PATH = os.path.join(ROOT, "public", "data", "predictions.json")
PRED_REL = "public/data/predictions.json"
SCHEMA_VERSION = 1

SUCCESS = "success"
NO_CANDIDATES = "no_candidates"
FAILED = "failed"
DATA_UNAVAILABLE = "data_unavailable"
STATUSES = (SUCCESS, NO_CANDIDATES, FAILED, DATA_UNAVAILABLE)

#: 絞り込みの段（build() で掛ける順）。key: 件数の名前 / reason: その段で0件になったときの理由 /
#: flat: 状態ファイルの平らな項目の名前（運用者の指定した名前。無い段は stages にだけ出す）
STAGES = (
    {"key": "raw_bars", "reason": None, "flat": "raw_bar_count"},
    {"key": "new_high", "reason": "no_new_high", "flat": "new_high_count"},
    {"key": "cooldown", "reason": "cooldown", "flat": "cooldown_pass_count"},
    {"key": "high_window", "reason": "high_window", "flat": None},
    {"key": "liquidity", "reason": "liquidity", "flat": "liquidity_pass_count"},
    {"key": "market_cap", "reason": "market_cap", "flat": None},
    {"key": "market_filter", "reason": "market_filter", "flat": "market_filter_pass_count"},
    {"key": "common_stock", "reason": "common_stock_filter", "flat": "common_stock_pass_count"},
    {"key": "fund_filter", "reason": "fund_filter", "flat": None},
    {"key": "final", "reason": None, "flat": "final_candidate_count"},
)
STAGE_KEYS = tuple(s["key"] for s in STAGES)
FLAT_FIELDS = tuple(s["flat"] for s in STAGES if s["flat"])
REASONS = tuple(s["reason"] for s in STAGES if s["reason"]) + ("unknown",)

#: 失敗時に段の名前を出す順（predict.yml の段の id と同じ順）
FAILED_STEPS = (
    ("download", "生データの取り出し"),
    ("gate", "関門（予測するかの判定）"),
    ("model", "モデルの取り出し"),
    ("freshness", "日足の鮮度の確認"),
    ("build", "予測用データの作成"),
    ("score", "候補の採点"),
    ("live", "特徴量の控えの保存"),
    ("details", "候補の詳細の取得"),
    ("valuations", "割安度の書き出し"),
    ("registry", "モデル一覧の書き出し"),
    ("commit", "予測のコミット"),
)


def stage_label(key: str, cond: Optional[Dict] = None) -> str:
    """段の日本語名（画面と状態ファイルの stages に出す）。条件の値は build() の設定から入れる。"""
    c = cond or {}
    weeks = round(c["highWindow"] / 245 * 52) if c.get("highWindow") else 78
    cd = c.get("cooldown") or 20
    mtv = c.get("minTradingValue")
    labels = {
        "raw_bars": "当日の日足データ",
        "new_high": f"約{weeks}週の高値更新",
        "cooldown": f"{cd}営業日クールダウン適用後",
        "high_window": "高値の窓が定まる銘柄（上場直後を除く）",
        "liquidity": (f"売買代金フィルター適用後（20日平均 {mtv:g}億円以上）" if isinstance(mtv, (int, float))
                      else "売買代金フィルター適用後"),
        "market_cap": "時価総額の帯の適用後",
        "market_filter": "市場区分フィルター適用後（ETF・REIT などを除く）",
        "common_stock": "普通株式フィルター適用後（優先株などを除く）",
        "fund_filter": "財務の条件の適用後",
        "final": "最終予測候補",
    }
    return labels[key]


def _count(stages: Dict[str, Dict], key: str) -> Optional[int]:
    v = (stages.get(key) or {}).get("count")
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def classify(funnel: Optional[Dict]) -> tuple:
    """
    (状態, 理由) を件数だけから決める。funnel が無ければ (None, None)（決められない）。

    当日の日足が0件なら data_unavailable。最終候補が1件以上なら success。0件なら、最初に0件になった段を理由にする。
    無効な段（active が False。時価総額の帯・財務の条件は今は掛けていない）は飛ばす。件数が欠けていて段を決められない、
    あるいはどの段も0件でないのに最終候補が0件なら unknown（推測で理由を付けない）。
    """
    if not funnel:
        return None, None
    stages = {s.get("key"): s for s in funnel.get("stages") or []}
    raw = _count(stages, "raw_bars")
    final = _count(stages, "final")
    if raw == 0:
        return DATA_UNAVAILABLE, None
    if final is not None and final > 0:
        return SUCCESS, None
    if final is None:
        return NO_CANDIDATES, "unknown"
    for st in STAGES[1:-1]:
        s = stages.get(st["key"])
        if s is None:
            # 数えていない段（古い作り）。ここから先は特定できない
            return NO_CANDIDATES, "unknown"
        if s.get("active") is False:
            continue
        n = _count(stages, st["key"])
        if n is None:
            return NO_CANDIDATES, "unknown"
        if n == 0:
            return NO_CANDIDATES, st["reason"]
    # どの段も0件でないのに最終候補が0件（数えていない所で落ちた）。推測で理由を付けない
    return NO_CANDIDATES, "unknown"


def _stage_list(funnel: Optional[Dict]) -> List[Dict]:
    cond = (funnel or {}).get("conditions") or {}
    by_key = {s.get("key"): s for s in (funnel or {}).get("stages") or []}
    out = []
    for st in STAGES:
        s = by_key.get(st["key"])
        if s is None:
            continue
        out.append({"key": st["key"], "label": stage_label(st["key"], cond),
                    "count": _count(by_key, st["key"]),
                    "active": s.get("active", True) is not False})
    return out


def _flat(funnel: Optional[Dict]) -> Dict[str, Optional[int]]:
    by_key = {s.get("key"): s for s in (funnel or {}).get("stages") or []}
    return {st["flat"]: _count(by_key, st["key"]) for st in STAGES if st["flat"]}


def run_info() -> Optional[Dict]:
    """GitHub Actions の run（公開のリポジトリなので画面から開けてよい）。手元では None。"""
    rid = os.environ.get("GITHUB_RUN_ID")
    repo = os.environ.get("GITHUB_REPOSITORY")
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    if not rid or not repo:
        return None
    return {"id": rid, "url": f"{server}/{repo}/actions/runs/{rid}"}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def build_status(funnel: Optional[Dict], latest_candidate_date: Optional[str],
                 candidates_on_date: Optional[int], generated_at: Optional[str] = None,
                 run: Optional[Dict] = None) -> Dict:
    """
    予測が最後まで走った日の状態（success / no_candidates。当日の日足が無ければ data_unavailable）。

    funnel: build() が数えた件数（dataset_predict_meta.json の funnel）。無ければ件数は null にして、
      予測の日付は latest_candidate_date にする（古い作りのデータセット。状態は success）。
    latest_candidate_date: 予測ファイルの最新の日（asOf。候補がある最新の日）。
    candidates_on_date: 予測ファイルのうち、予測の日（funnel の prediction_date）の候補の行の数。
      **状態はこの数で決める**（予測ファイルに載った候補が正）。件数（funnel）との食い違いは unknown として残す。
    """
    flat = _flat(funnel)
    pdate = (funnel or {}).get("prediction_date") or latest_candidate_date
    status, reason = classify(funnel)
    if candidates_on_date and candidates_on_date > 0:
        status, reason = SUCCESS, None
        flat["final_candidate_count"] = int(candidates_on_date)
    elif funnel is None:
        status, reason = SUCCESS, None
    elif status == SUCCESS:
        # 件数では最終候補があるのに、予測ファイルにその日の行が無い（起きないはず）。推測で理由を付けない
        status, reason = NO_CANDIDATES, "unknown"
    if status == NO_CANDIDATES:
        flat["final_candidate_count"] = 0
    out = {
        "schemaVersion": SCHEMA_VERSION,
        "generatedAt": generated_at or _now(),
        "prediction_date": pdate,
        "prediction_status": status,
        "no_candidate_reason": reason if status == NO_CANDIDATES else None,
        **flat,
        "latest_candidate_date": latest_candidate_date,
        "stages": _stage_list(funnel),
        "conditions": (funnel or {}).get("conditions"),
        "detail": None,
        "run": run,
    }
    return out


def failure_status(kind: str, prediction_date: Optional[str], latest_candidate_date: Optional[str],
                   failed_step: Optional[str] = None, message: Optional[str] = None,
                   generated_at: Optional[str] = None, run: Optional[Dict] = None) -> Dict:
    """
    予測が最後まで走らなかった日の状態（failed / data_unavailable）。件数は数えていないので null
    （data_unavailable は当日の日足が無いことが分かっているので raw_bar_count だけ 0）。
    """
    if kind not in (FAILED, DATA_UNAVAILABLE):
        raise ValueError(f"失敗の種類が不正: {kind}")
    flat = {f: None for f in FLAT_FIELDS}
    if kind == DATA_UNAVAILABLE:
        flat["raw_bar_count"] = 0
    label = dict(FAILED_STEPS).get(failed_step) if failed_step else None
    return {
        "schemaVersion": SCHEMA_VERSION,
        "generatedAt": generated_at or _now(),
        "prediction_date": prediction_date,
        "prediction_status": kind,
        "no_candidate_reason": None,
        **flat,
        "latest_candidate_date": latest_candidate_date,
        "stages": [],
        "conditions": None,
        "detail": {"failed_step": failed_step, "failed_step_label": label,
                   "message": (message or None)},
        "run": run,
    }


def write_status(status: Dict, path: str = STATUS_PATH) -> str:
    if status.get("prediction_status") not in STATUSES:
        raise ValueError(f"状態が不正: {status.get('prediction_status')}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(status, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def summary_line(status: Dict) -> str:
    """ログに出す1行（件数・日付・状態だけ。銘柄は出さない）。"""
    parts = [f"予測基準日 {status.get('prediction_date')}", f"状態 {status.get('prediction_status')}"]
    if status.get("no_candidate_reason"):
        parts.append(f"理由 {status['no_candidate_reason']}")
    st = status.get("stages") or []
    if st:
        parts.append("件数 " + " → ".join(
            f"{s['key']} {'-' if s['count'] is None else s['count']}" for s in st if s.get("active", True)))
    if status.get("latest_candidate_date"):
        parts.append(f"候補がある最新の日 {status['latest_candidate_date']}")
    d = status.get("detail") or {}
    if d.get("failed_step_label"):
        parts.append(f"失敗した段 {d['failed_step_label']}")
    return "[status] " + " / ".join(parts)


# ---------------------------------------------------------------- 失敗時（workflow から）


def published_asof(path: str = PRED_PATH, rel: str = PRED_REL) -> Optional[str]:
    """
    公開済みの予測の最新の日（asOf）。**コミット済みの版**を読む（失敗した run の作業ツリーには、
    書きかけの predictions.json が残っていることがある）。git で読めなければ作業ツリーのファイル。
    """
    try:
        txt = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True,
                             text=True, check=True, timeout=30).stdout
        v = json.loads(txt).get("asOf")
        return str(v)[:10] if v else None
    except Exception:                              # noqa: BLE001
        pass
    try:
        with open(path, encoding="utf-8") as fh:
            v = json.load(fh).get("asOf")
        return str(v)[:10] if v else None
    except Exception:                              # noqa: BLE001
        return None


def parse_outcomes(text: str) -> Dict[str, str]:
    """'download=success gate=success build=failure ...' を辞書に。"""
    out = {}
    for tok in (text or "").split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _date_or_none(v: Optional[str]) -> Optional[str]:
    v = (v or "").strip()
    if not v:
        return None
    try:
        return dt.date.fromisoformat(v[:10]).isoformat()
    except ValueError:
        return None


def failure_from_env(env: Optional[Dict[str, str]] = None,
                     latest_candidate_date: Optional[str] = None) -> Dict:
    """
    workflow の失敗時の段から呼ぶ。決め方:
      関門が「揃っているはずの日足が無い」（STALE=true）か、鮮度の確認で止まった → data_unavailable
        （予測の日付は揃っているはずの日 EXPECTED。無ければ LAST_BAR）
      それ以外で失敗した段がある → failed（予測の日付は関門が見た最終バーの日 LAST_BAR。分からなければ null）
    """
    e = env if env is not None else os.environ
    outcomes = parse_outcomes(e.get("OUTCOMES", ""))
    stale = (e.get("STALE", "") or "").strip().lower() == "true"
    expected = _date_or_none(e.get("EXPECTED"))
    last_bar = _date_or_none(e.get("LAST_BAR"))
    failed = next((k for k, _ in FAILED_STEPS if outcomes.get(k) == "failure"), None)
    if stale or failed == "freshness":
        msg = (e.get("STALE_REASON") or "").strip() or (
            "日足が古いので予測を止めた（鮮度の確認）" if failed == "freshness" else None)
        return failure_status(DATA_UNAVAILABLE, expected or last_bar, latest_candidate_date,
                              failed_step=failed, message=msg, run=run_info())
    return failure_status(FAILED, last_bar, latest_candidate_date, failed_step=failed,
                          message=None, run=run_info())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="予測の状態ファイル（prediction_status.json）を書く")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("failure", help="失敗した日の状態を書く（workflow の失敗時の段から。値は環境変数）")
    f.add_argument("--out", default=STATUS_PATH)
    args = ap.parse_args(argv)
    if args.cmd == "failure":
        status = failure_from_env(latest_candidate_date=published_asof())
        write_status(status, args.out)
        print(summary_line(status))
    return 0


if __name__ == "__main__":
    sys.exit(main())
