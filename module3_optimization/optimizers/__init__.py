"""최적화 알고리즘 모음. 소유자: P4

    grid         현장 단위 격자 전체 (기본 — 필수)
    grid_coarse  성긴 격자 (비교용)
    random       무작위 탐색                 ┐
    bayes        베이지안 최적화 (Optuna TPE) ├ 권장 #7 비교용. 비교 실험은 compare.py
    ga           유전 알고리즘 (pymoo)        ┘

bayes · ga 는 optuna · pymoo 가 있어야 돈다. 없는 환경에서도 이 모듈은 import 된다
(run() 안에서 불러온다).
"""

from module3_optimization.optimizers.base import (
    DEFAULT_BUDGET,
    Optimizer,
    OptResult,
    select_best,
    select_closest,
)
from module3_optimization.optimizers.bayesian import BayesianSearch
from module3_optimization.optimizers.genetic import GeneticSearch
from module3_optimization.optimizers.grid import GridSearch, make_grid
from module3_optimization.optimizers.random_search import RandomSearch

_REGISTRY = {
    "grid": lambda: GridSearch("unit"),
    "grid_coarse": lambda: GridSearch("coarse_step"),
    "random": RandomSearch,
    "bayes": BayesianSearch,
    "ga": GeneticSearch,
}


def get_optimizer(name: str) -> Optimizer:
    if name not in _REGISTRY:
        raise ValueError(
            f"알 수 없는 알고리즘: {name} (사용 가능: {sorted(_REGISTRY)})"
        )
    return _REGISTRY[name]()


__all__ = [
    "DEFAULT_BUDGET",
    "BayesianSearch",
    "GeneticSearch",
    "GridSearch",
    "OptResult",
    "Optimizer",
    "RandomSearch",
    "get_optimizer",
    "make_grid",
    "select_best",
    "select_closest",
]
