"""유전 알고리즘 — pymoo GA (권장 #7).

소유자: P4  (이 파일은 P4만 수정한다)

후보 집단을 만들어 좋은 후보끼리 섞고(교차) 조금씩 바꿔(변이) 세대를 거듭한다.

  - 유전자: 현장 단위 격자의 칸 번호 (정수 3개) → 찾은 해가 그대로 현장 단위다
  - 적합도: search_score (비용, prefer 모드면 학습 범위 밖에 벌점)
  - 제약: 위반량을 G 로 넘긴다 (실행 가능한 후보가 항상 실행 불가 후보를 이긴다)
  - 한 세대(pop_size 개)를 한 번에 평가한다. 세대 단위로 멈추므로 실제 평가 횟수(n_evals)는
    budget 보다 최대 pop_size − 1 만큼 많을 수 있다

pymoo 는 requirements.txt 에만 있다 (Docker 런타임 이미지에는 없음).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from module3_optimization.optimizers.base import (
    DEFAULT_BUDGET,
    OptResult,
    decode,
    finish,
    search_score,
    search_violation,
    unit_axes,
)

if TYPE_CHECKING:
    from module3_optimization.problem import Problem


class GeneticSearch:
    name = "ga"

    def __init__(self, pop_size: int = 30):
        self.pop_size = pop_size

    def run(
        self, problem: Problem, budget: int | None = None, seed: int = 0
    ) -> OptResult:
        try:
            from pymoo.algorithms.soo.nonconvex.ga import GA
            from pymoo.core.problem import Problem as PymooProblem
            from pymoo.operators.crossover.sbx import SBX
            from pymoo.operators.mutation.pm import PM
            from pymoo.operators.repair.rounding import RoundingRepair
            from pymoo.operators.sampling.rnd import IntegerRandomSampling
            from pymoo.optimize import minimize
        except ImportError as exc:  # pragma: no cover - 설치 안내
            raise ImportError(
                "algo='ga' 는 pymoo 가 필요하다: pip install -r requirements.txt"
            ) from exc

        start = time.perf_counter()
        budget = int(budget or DEFAULT_BUDGET)
        axes = unit_axes(problem.variables)
        upper = np.array([len(v) - 1 for v in axes.values()])
        parts: list[pd.DataFrame] = []

        class Lattice(PymooProblem):
            def __init__(self):
                super().__init__(
                    n_var=len(axes), n_obj=1, n_ieq_constr=1, xl=0, xu=upper, vtype=int
                )

            def _evaluate(self, X, out, *args, **kwargs):
                history = problem.evaluate(decode(X, axes))
                parts.append(history)
                out["F"] = search_score(history, problem.rank_keys)
                out["G"] = search_violation(history)

        algorithm = GA(
            pop_size=min(self.pop_size, budget),
            sampling=IntegerRandomSampling(),
            crossover=SBX(prob=1.0, eta=3.0, vtype=float, repair=RoundingRepair()),
            mutation=PM(prob=1.0, eta=3.0, vtype=float, repair=RoundingRepair()),
            eliminate_duplicates=True,
        )
        minimize(Lattice(), algorithm, ("n_eval", budget), seed=seed, verbose=False)
        return finish(problem, parts, start, self.name)
