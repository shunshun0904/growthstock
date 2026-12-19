"""
週次の探索（Optuna）の試行回数と、前回の最良から始める作り。

運用者の依頼（2026-12-14）「パラメータチューニングですが、初回のみ optuna の試行回数を 100 にして、以降はそれを
初期値として、optuna の試行回数を 30 にしてほしいです」。選択（AskUserQuestion、2026-12-14）:
  対象        8本すべて（+10% の木3本・+15% の木3本・ランキング学習2本）
  初回        12/19 の週次（420列と株式分割の直しが入る週。列が変わるので自動で 100 になる）
  初期値      前回の最良を最初に測る（その週のデータで前回の最良を1試行目に測り、残りを TPE で探す）
  100 に戻す  列やラベルが変わった週（自動）。手でも指定できる（Retrain Weekly の入力 full_tune=yes → TUNE_FULL=1）

full  FULL_TRIALS 試行。前の探索が無い・列（指紋）・目的変数（ラベル・ランキングの目的）・木の本数・分割・目的関数の
      どれかが前と違う・前の最良が今の探索の範囲の外・手で指定、のどれか
warm  WARM_TRIALS 試行。1試行目に前の最良（探索する名前だけ）を測る。前の週の試行の値は使わない（毎週データが増えるので、
      前の週の値はそのままでは比べられない）。その週のデータで前の最良より良いものが無ければ、前の最良がそのまま残る

前の最良の値（warm の1試行目の値）と、最良がそのままだったかは、探索の記録（_cv の warm_value・best_is_warm）に残す。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: 初回・列やラベルが変わった週・手で指定したときの試行回数
FULL_TRIALS = 100
#: 前回の最良から始める週の試行回数（1試行目が前回の最良）。2026-12-14 の依頼で 30、運用者の依頼（2026-12-19「次週以降は、
#: 特徴量が大幅に追加されるみたいなことがない限り、次週以降はトライアルの回数は25回で大丈夫です」）で 25
WARM_TRIALS = 25
#: 1 なら必ず FULL_TRIALS（Retrain Weekly の入力 full_tune=yes）
FORCE_ENV = "TUNE_FULL"


@dataclass(frozen=True)
class Plan:
    """その週の探索の回数と、1試行目に測る前回の最良（full なら None）。"""
    n_trials: int
    warm: Optional[Dict[str, Any]]
    reason: str

    @property
    def mode(self) -> str:
        return "warm" if self.warm is not None else "full"

    def describe(self) -> str:
        return (f"{self.n_trials}試行（前回の最良を1試行目に測って続ける）" if self.mode == "warm"
                else f"{self.n_trials}試行（{self.reason}）")

    def record(self) -> Dict[str, Any]:
        """探索の記録（_cv）に足す項目。"""
        return {"trial_mode": self.mode, "trial_reason": self.reason}


def forced(env: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(FORCE_ENV, "")).strip().lower() in ("1", "yes", "true")


def space_of(space_fn: Callable) -> Dict[str, Any]:
    """
    探索の範囲（名前 -> Optuna の分布）。space_fn(trial) を、使い捨ての study の試行で1回だけ呼んで拾う
    （学習はしない。space_fn は trial.suggest_* だけを呼ぶ関数）。
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    trial = study.ask()
    space_fn(trial)
    return dict(trial.distributions)


def outside(params: Mapping[str, Any], dists: Mapping[str, Any]) -> List[str]:
    """前の最良のうち、今の探索の範囲に無い名前・範囲の外の値の名前（無ければ空）。"""
    bad = []
    for name, dist in dists.items():
        if name not in params:
            bad.append(name)
            continue
        try:
            if not dist._contains(dist.to_internal_repr(params[name])):
                bad.append(name)
        except (ValueError, TypeError):
            bad.append(name)
    return bad


def _same(a: Any, b: Any) -> bool:
    """JSON に書いて読み戻した値（タプルが list になる）とも比べられるように、JSON の文字列で比べる。"""
    def norm(x):
        return json.dumps(x, sort_keys=True, ensure_ascii=False, default=str)
    return norm(a) == norm(b)


def plan(prev_params: Optional[Mapping[str, Any]], checks: Sequence[Tuple[str, Any, Any]],
         dists: Mapping[str, Any], force: Optional[bool] = None,
         env: Optional[Mapping[str, str]] = None) -> Plan:
    """
    その週の探索を決める。

    prev_params  前回の最良（探索した名前を含む辞書。固定の名前が混じっていてもよい）。無ければ None
    checks       (名前, 前の値, 今の値) の並び。どれかが違えば full（例: ("列", 前の指紋, 今の指紋)）
    dists        今の探索の範囲（space_of）
    """
    if force is None:
        force = forced(env)
    if force:
        return Plan(FULL_TRIALS, None, f"手で {FULL_TRIALS}試行を指定（full_tune=yes）")
    if not prev_params:
        return Plan(FULL_TRIALS, None, "前の探索が無い（初回）")
    for name, before, now in checks:
        if not _same(before, now):
            return Plan(FULL_TRIALS, None, f"{name}が前の探索と違う")
    bad = outside(prev_params, dists)
    if bad:
        return Plan(FULL_TRIALS, None, f"前回の最良が今の探索の範囲の外（{', '.join(bad)}）")
    return Plan(WARM_TRIALS, {k: prev_params[k] for k in dists}, "前回の最良から続ける")


def explicit(n_trials: int) -> Plan:
    """試行回数を引数で渡したとき（実験・テスト）。前回の最良からは始めない。"""
    return Plan(int(n_trials), None, f"試行回数を {int(n_trials)} と指定")


def enqueue(study, warm: Optional[Mapping[str, Any]]) -> None:
    """warm なら、前回の最良を次の試行として入れる（study.optimize が最初に測る）。"""
    if warm:
        study.enqueue_trial(dict(warm))


def warm_result(trials: Iterable, warm: Optional[Mapping[str, Any]], best_number: Optional[int]) -> Dict[str, Any]:
    """
    warm のとき、前回の最良を測った試行のその週の値と、最良がその試行のままだったか。
    試行は params が前回の最良と同じもの（enqueue した値はそのまま使われる）で見つける。
    """
    if not warm:
        return {}
    hit = None
    for t in trials:
        p = getattr(t, "params", {}) or {}
        if all(k in p and _same(p[k], v) for k, v in warm.items()) and getattr(t, "value", None) is not None:
            hit = t
            break
    if hit is None:
        return {"warm_value": None, "best_is_warm": False}
    return {"warm_value": round(float(hit.value), 4), "best_is_warm": best_number is not None
            and int(hit.number) == int(best_number)}
