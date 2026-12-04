"""최적화기 공통 인터페이스 · 결과 구조 · 해 선택 규칙.

소유자: P4  (이 파일은 P4만 수정한다)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from module3_optimization.problem import Problem

# 탐색형 알고리즘(random · bayes · ga)의 기본 평가 횟수. Grid 는 격자 전체(약 9.3만 점)를 본다.
DEFAULT_BUDGET = 300
# prefer 모드에서 학습 범위 밖 후보에 더하는 벌점 (원). 원가 · 이익 차이보다 훨씬 크면 된다.
RANGE_PENALTY = 1e9
# 예측 실패(위반량 inf) 후보를 탐색 알고리즘에 넘길 때 쓰는 유한한 상한
MAX_VIOLATION = 1e6


@dataclass
class OptResult:
    history: pd.DataFrame  # 평가한 모든 점 + 예측 + 제약 + cost + eval_order
    best: pd.Series | None  # 실행 가능 해 중 최선. 없으면 None
    n_evals: int
    elapsed_s: float
    algorithm: str
    # 현장 단위 격자를 전부 평가했는가 (전체 Grid 만 True). False 인 알고리즘이 실행 가능 해를
    # 찾지 못한 것은 "없다"가 아니라 "못 찾았다"일 수 있다 — recommend() 가 전체 격자로 확인한다.
    exhaustive: bool = False

    @property
    def found(self) -> bool:
        return self.best is not None


class Optimizer(Protocol):
    name: str

    def run(
        self, problem: Problem, budget: int | None = None, seed: int = 0
    ) -> OptResult: ...


def rank_feasible(history: pd.DataFrame, tie_break: list[str]) -> pd.DataFrame:
    """실행 가능 해를 동점 처리 순서대로 정렬 (모두 작은 쪽 우선). 없는 컬럼은 건너뛴다."""
    feasible = history[history["feasible"]]
    keys = [k for k in tie_break if k in feasible.columns]
    return feasible.sort_values(keys, kind="mergesort") if keys else feasible


def select_best(history: pd.DataFrame, tie_break: list[str]) -> pd.Series | None:
    ranked = rank_feasible(history, tie_break)
    return None if ranked.empty else ranked.iloc[0]


def select_closest(history: pd.DataFrame) -> pd.Series | None:
    """목표 달성 불가 시 대체 해: 목표 외 제약은 만족하면서 ① 미달량 합 최소 ② 비용 최소."""
    candidates = history[history["hard_ok"]]
    if candidates.empty:
        return None
    return candidates.sort_values(["shortfall_total", "cost"], kind="mergesort").iloc[0]


# ── 탐색형 알고리즘 공통 (random · bayes · ga) ─────────────────


def axis_values(spec: dict, step: float) -> np.ndarray:
    """한 변수의 격자 값: min, min + step, … (max 이하)."""
    n = int(np.floor((spec["max"] - spec["min"]) / step + 1e-9))
    return np.round(spec["min"] + step * np.arange(n + 1), 6)


def unit_axes(variables: dict) -> dict[str, np.ndarray]:
    """변수별 현장 단위 격자 값. 탐색형 알고리즘은 이 격자의 칸 번호(정수)를 고른다 —
    그래서 찾은 해가 그대로 현장 단위이고, Grid 의 정답과 같은 후보 집합에서 비교된다."""
    return {var: axis_values(spec, spec["unit"]) for var, spec in variables.items()}


def decode(index: np.ndarray, axes: dict[str, np.ndarray]) -> pd.DataFrame:
    """칸 번호 (n, 변수 수) → 공정 조건 표."""
    index = np.asarray(index, dtype=int).reshape(-1, len(axes))
    return pd.DataFrame(
        {var: values[index[:, j]] for j, (var, values) in enumerate(axes.items())}
    )


def search_score(history: pd.DataFrame, rank_keys: list[str]) -> np.ndarray:
    """탐색 알고리즘이 후보를 비교할 한 줄 점수 (작을수록 좋음).

    비용을 그대로 쓰되, 줄 세우는 첫 기준이 range_out(prefer 모드)이면 학습 범위 밖 후보에
    큰 벌점을 더한다 — 탐색이 Grid 와 같은 순서(범위 안 먼저, 그다음 비용)를 따라가게 한다.
    제약 위반은 여기 넣지 않고 search_violation 으로 따로 넘긴다.
    """
    score = history["cost"].to_numpy(dtype=float).copy()
    if rank_keys and rank_keys[0] == "range_out" and "range_out" in history:
        score += RANGE_PENALTY * history["range_out"].to_numpy(dtype=float)
    return np.nan_to_num(score, nan=RANGE_PENALTY * 10, posinf=RANGE_PENALTY * 10)


def search_violation(history: pd.DataFrame) -> np.ndarray:
    """제약 위반량 (0 이면 실행 가능). inf · NaN 은 유한한 큰 값으로 바꾼다."""
    violation = history["violation"].to_numpy(dtype=float)
    return np.clip(np.nan_to_num(violation, nan=MAX_VIOLATION), 0.0, MAX_VIOLATION)


def finish(
    problem: Problem, parts: list[pd.DataFrame], start: float, algorithm: str
) -> OptResult:
    """평가한 점을 평가 순서대로 이어 붙이고 최선 해를 고른다 (Grid 와 같은 규칙)."""
    history = pd.concat(parts, ignore_index=True)
    history["eval_order"] = np.arange(len(history))
    return OptResult(
        history=history,
        best=select_best(history, problem.rank_keys),
        n_evals=len(history),
        elapsed_s=time.perf_counter() - start,
        algorithm=algorithm,
    )
