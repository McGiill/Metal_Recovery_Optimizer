"""탐색형 알고리즘 (random · bayes · ga) — 권장 #7.

정답은 Grid 다: 모든 알고리즘이 같은 현장 단위 격자에서 고르므로 Grid 보다 좋은 해는 나올 수 없다.
bayes · ga 는 optuna · pymoo 가 없으면 건너뛴다.
"""

import numpy as np
import pandas as pd
import pytest

from module3_optimization.optimizers import GridSearch, get_optimizer
from module3_optimization.optimizers.base import (
    RANGE_PENALTY,
    decode,
    search_score,
    search_violation,
    unit_axes,
)
from module3_optimization.problem import Problem
from module3_optimization.recommend import recommend
from module3_optimization.tests.conftest import unit_config

NEEDS = {"random": None, "bayes": "optuna", "ga": "pymoo"}
ALGOS = list(NEEDS)


@pytest.fixture(params=ALGOS)
def algo(request):
    if NEEDS[request.param]:
        pytest.importorskip(NEEDS[request.param])
    return request.param


@pytest.fixture
def problem(cfg, feed_a):
    return Problem.from_config(feed_a, cfg)


def test_registry_knows_every_algorithm():
    for name in ("grid", "grid_coarse", *ALGOS):
        assert get_optimizer(name).name in (name, "grid")
    with pytest.raises(ValueError):
        get_optimizer("simulated_annealing")


def test_decode_maps_cell_numbers_to_field_units(cfg):
    axes = unit_axes(cfg["decision_variables"])
    assert [len(v) for v in axes.values()] == [111, 56, 15]
    U = decode(np.array([[0, 0, 0], [110, 55, 14], [1, 2, 3]]), axes)
    assert U.iloc[0].tolist() == [400.0, 40.0, 1.0]
    assert U.iloc[1].tolist() == [1500.0, 95.0, 8.0]
    assert U.iloc[2].tolist() == [410.0, 42.0, 2.5]


def test_search_score_penalizes_out_of_range_only_in_prefer_order():
    history = pd.DataFrame({"cost": [10.0, 5.0, np.nan], "range_out": [0, 1, 0]})
    flat = search_score(history, ["cost", "uncertainty"])
    prefer = search_score(history, ["range_out", "cost"])
    assert flat[:2].tolist() == [10.0, 5.0]
    assert prefer[0] == 10.0 and prefer[1] == 5.0 + RANGE_PENALTY
    assert np.isfinite(flat[2]) and flat[2] > RANGE_PENALTY  # NaN 비용은 가장 나쁜 점수


def test_search_violation_is_finite_and_zero_when_feasible():
    history = pd.DataFrame({"violation": [0.0, 2.5, np.inf, np.nan]})
    v = search_violation(history)
    assert v[0] == 0.0 and v[1] == 2.5 and np.isfinite(v).all() and (v[2:] > 2.5).all()


def test_stays_on_the_field_unit_grid_and_respects_budget(algo, problem, cfg):
    result = get_optimizer(algo).run(problem, budget=120, seed=1)
    history = result.history
    assert result.algorithm == algo
    assert result.n_evals == len(history)
    assert 120 <= result.n_evals < 120 + 60  # ga 는 세대 단위로 멈춘다
    assert list(history["eval_order"]) == list(range(len(history)))
    for var, spec in cfg["decision_variables"].items():
        steps = (history[var] - spec["min"]) / spec["unit"]
        assert history[var].between(spec["min"], spec["max"]).all()
        assert np.allclose(steps, steps.round())


def test_same_seed_gives_the_same_search(algo, problem):
    a = get_optimizer(algo).run(problem, budget=90, seed=7).history
    b = get_optimizer(algo).run(problem, budget=90, seed=7).history
    cols = ["acid_l", "temp_c", "time_hr"]
    assert a[cols].equals(b[cols])
    c = get_optimizer(algo).run(problem, budget=90, seed=8).history
    assert not a[cols].equals(c[cols])


def test_never_beats_grid_and_usually_finds_a_feasible_recipe(algo, problem):
    truth = GridSearch().run(problem).best
    result = get_optimizer(algo).run(problem, budget=600, seed=0)
    assert result.found and result.best["feasible"]
    assert result.best["cost"] >= truth["cost"] - 1e-9


def test_guided_search_gets_closer_than_random(problem):
    """같은 600회로 베이지안 · 유전 알고리즘은 무작위보다 정답에 가깝다 (가짜 모델, seed 3개 평균)."""
    pytest.importorskip("optuna")
    pytest.importorskip("pymoo")
    truth = GridSearch().run(problem).best["cost"]

    def mean_gap(name):
        gaps = []
        for seed in range(3):
            best = get_optimizer(name).run(problem, budget=600, seed=seed).best
            gaps.append(best["cost"] - truth if best is not None else 1e9)
        return float(np.mean(gaps))

    random_gap = mean_gap("random")
    assert mean_gap("bayes") <= random_gap
    assert mean_gap("ga") <= random_gap


def test_reports_no_solution_on_infeasible_feed(algo, cfg, feed_c):
    result = get_optimizer(algo).run(
        Problem.from_config(feed_c, cfg), budget=120, seed=0
    )
    assert not result.found and not result.history["feasible"].any()
    # 격자의 일부만 봤다 — "없다"고 답하기 전에 recommend() 가 전체 격자로 확인한다
    assert not result.exhaustive


def test_recommend_runs_with_each_algorithm(algo, feed_a, feed_c):
    cfg = unit_config({"domain": {"enabled": False}})
    # 실행 가능한 조건이 격자의 1% 미만이라 무작위는 많이 뽑아야 하나라도 걸린다
    budget = 3000 if algo == "random" else 400
    ok = recommend(feed_a, cfg=cfg, algo=algo, budget=budget, seed=0)
    assert ok.status == "ok" and ok.meta["algorithm"] == algo
    assert ok.meta["n_evals"] >= budget and ok.prediction["ni"]["mean"] >= 95.0
    bad = recommend(feed_c, cfg=cfg, algo=algo, budget=120, seed=0)
    assert bad.status == "infeasible" and bad.shortfall is not None
