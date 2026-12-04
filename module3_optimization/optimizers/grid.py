"""Grid Search (필수).

소유자: P4  (이 파일은 P4만 수정한다)

기본은 현장 단위 격자 (10 L × 1 ℃ × 0.5 hr ≈ 9.3만 점) 를 한 번에 평가한다.
격자 자체가 현장 단위라 반올림 · 재검증 단계가 필요 없다.
step_key="coarse_step" 은 비교 실험용 성긴 격자.

σ 는 결과를 바꿀 수 있는 행에만 계산한다 (Problem.evaluate 의 lazy_std). 최선 해 · 가장 근접한
해는 전부 계산한 것과 같고, history 의 std_exact 열이 σ 를 실제로 계산한 행을 표시한다.
모든 행의 σ 가 필요하면 GridSearch(lazy_std=False).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from module3_optimization.optimizers.base import OptResult, axis_values, select_best

if TYPE_CHECKING:
    from module3_optimization.problem import Problem


def make_grid(variables: dict, step_key: str = "unit") -> pd.DataFrame:
    names = list(variables)
    axes = [axis_values(variables[v], variables[v][step_key]) for v in names]
    mesh = np.meshgrid(*axes, indexing="ij")
    return pd.DataFrame({v: m.ravel() for v, m in zip(names, mesh)})


class GridSearch:
    name = "grid"

    def __init__(self, step_key: str = "unit", lazy_std: bool = True):
        self.step_key = step_key
        self.lazy_std = lazy_std

    def run(
        self, problem: Problem, budget: int | None = None, seed: int = 0
    ) -> OptResult:
        """budget · seed 는 인터페이스 통일용이며 Grid 에서는 쓰지 않는다."""
        start = time.perf_counter()
        history = problem.evaluate(
            make_grid(problem.variables, self.step_key), lazy_std=self.lazy_std
        )
        history["eval_order"] = np.arange(len(history))
        best = select_best(history, problem.rank_keys)
        return OptResult(
            history=history,
            best=best,
            n_evals=len(history),
            elapsed_s=time.perf_counter() - start,
            algorithm=self.name
            if self.step_key == "unit"
            else f"{self.name}:{self.step_key}",
            # 성긴 격자는 현장 단위 격자의 일부만 본다
            exhaustive=self.step_key == "unit",
        )
