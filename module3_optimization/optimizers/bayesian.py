"""베이지안 최적화 — Optuna TPE (권장 #7).

소유자: P4  (이 파일은 P4만 수정한다)

앞서 평가한 결과로 "좋았던 곳"과 "나빴던 곳"의 분포를 추정해 다음 후보를 고른다.

  - 탐색 공간: 현장 단위 격자의 칸 번호 (정수 3개) → 찾은 해가 그대로 현장 단위다
  - 목적: search_score (비용, prefer 모드면 학습 범위 밖에 벌점)
  - 제약: 위반량을 제약 값으로 넘긴다 (0 이하면 실행 가능)
  - 한 번에 batch 개씩 물어보고 묶어서 평가한다 — 예측 모델은 여러 행을 한 번에 계산할 때 빠르다

optuna 는 requirements.txt 에만 있다 (Docker 런타임 이미지에는 없음).
"""

from __future__ import annotations

import time
import warnings
from typing import TYPE_CHECKING

import pandas as pd

from module3_optimization.optimizers.base import (
    DEFAULT_BUDGET,
    OptResult,
    finish,
    search_score,
    search_violation,
    unit_axes,
)

if TYPE_CHECKING:
    from module3_optimization.problem import Problem


class BayesianSearch:
    name = "bayes"

    def __init__(self, batch: int = 10, startup_fraction: float = 0.2):
        self.batch = batch
        self.startup_fraction = startup_fraction  # 처음 이 비율은 무작위로 뿌린다

    def run(
        self, problem: Problem, budget: int | None = None, seed: int = 0
    ) -> OptResult:
        try:
            import optuna
        except ImportError as exc:  # pragma: no cover - 설치 안내
            raise ImportError(
                "algo='bayes' 는 optuna 가 필요하다: pip install -r requirements.txt"
            ) from exc

        start = time.perf_counter()
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        budget = int(budget or DEFAULT_BUDGET)
        axes = unit_axes(problem.variables)
        # 제약 넘기는 방법이 optuna 버전에 따라 다르다: 5.0 부터 trial.set_constraint,
        # 그 전에는 sampler 의 constraints_func (5.0 에서 사용 중단 예고)
        per_trial = hasattr(optuna.trial.Trial, "set_constraint")
        options = dict(
            seed=seed,
            n_startup_trials=max(10, int(budget * self.startup_fraction)),
            multivariate=True,
            constant_liar=True,  # 묶음 안의 후보가 한곳에 몰리지 않게
        )
        if not per_trial:
            options["constraints_func"] = lambda trial: trial.user_attrs["violation"]
        with warnings.catch_warnings():
            # multivariate · constant_liar · constraints_func 는 optuna 에서 "실험적" 표시가 붙는다
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            sampler = optuna.samplers.TPESampler(**options)
        study = optuna.create_study(direction="minimize", sampler=sampler)

        parts: list[pd.DataFrame] = []
        done = 0
        while done < budget:
            trials = [study.ask() for _ in range(min(self.batch, budget - done))]
            U = pd.DataFrame(
                [
                    {
                        var: values[trial.suggest_int(var, 0, len(values) - 1)]
                        for var, values in axes.items()
                    }
                    for trial in trials
                ]
            )
            history = problem.evaluate(U)
            score = search_score(history, problem.rank_keys)
            violation = search_violation(history)
            for trial, s, v in zip(trials, score, violation):
                if per_trial:
                    trial.set_constraint("violation", float(v))
                else:
                    trial.set_user_attr("violation", [float(v)])
                study.tell(trial, float(s))
            parts.append(history)
            done += len(trials)
        return finish(problem, parts, start, self.name)
