"""Random Search (권장 #7 비교 기준선).

소유자: P4  (이 파일은 P4만 수정한다)

현장 단위 격자에서 budget 개의 점을 겹치지 않게 무작위로 뽑아 한 번에 평가한다.
"같은 횟수를 그냥 무작위로 써도 되는가"를 보는 기준선이다.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from module3_optimization.optimizers.base import (
    DEFAULT_BUDGET,
    OptResult,
    decode,
    finish,
    unit_axes,
)

if TYPE_CHECKING:
    from module3_optimization.problem import Problem


class RandomSearch:
    name = "random"

    def run(
        self, problem: Problem, budget: int | None = None, seed: int = 0
    ) -> OptResult:
        start = time.perf_counter()
        axes = unit_axes(problem.variables)
        sizes = [len(v) for v in axes.values()]
        total = int(np.prod(sizes))
        n = min(int(budget or DEFAULT_BUDGET), total)
        flat = np.random.default_rng(seed).choice(total, size=n, replace=False)
        index = np.stack(np.unravel_index(flat, sizes), axis=1)
        return finish(
            problem, [problem.evaluate(decode(index, axes))], start, self.name
        )
