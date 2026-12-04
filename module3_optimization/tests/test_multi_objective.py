"""다목적 최적화 · 파레토 프론티어 (추가 #8)."""

import itertools

import numpy as np
import pandas as pd
import pytest

from module3_optimization import multi_objective as MO
from module3_optimization.optimizers import GridSearch
from module3_optimization.problem import DECISION_VARS, Problem
from module3_optimization.tests.conftest import unit_config
from module3_optimization.tests.test_recommend import _RangeAwareMock

RECIPE = list(DECISION_VARS)


def econ(objective="cost_min", **extra):
    return unit_config(
        {
            "domain": {"enabled": False},
            "economics": {"enabled": True, "objective": objective},
            **extra,
        }
    )


@pytest.fixture
def problem(feed_a):
    return Problem.from_config(feed_a, econ())


def _dominates(a, b):
    return bool((a <= b).all() and (a < b).any())


def test_non_dominated_matches_brute_force():
    rng = np.random.default_rng(0)
    for n_obj in (2, 3):
        F = rng.integers(0, 12, size=(150, n_obj)).astype(float)
        keep = set(MO.non_dominated(F).tolist())
        kept_values = {tuple(F[i]) for i in keep}
        for i in range(len(F)):
            dominated = any(_dominates(F[j], F[i]) for j in range(len(F)))
            # 지배당하지 않는 값은 프론티어에 한 번씩만 들어 있다
            assert (tuple(F[i]) in kept_values) == (not dominated)
        assert len(kept_values) == len(keep)


def test_non_dominated_skips_nan_rows_and_handles_empty():
    F = np.array([[1.0, 5.0], [np.nan, 0.0], [2.0, 1.0], [3.0, 3.0]])
    assert MO.non_dominated(F).tolist() == [0, 2]
    assert MO.non_dominated(np.empty((0, 2))).tolist() == []


def test_knee_is_the_elbow_of_an_l_shaped_front():
    front = pd.DataFrame(
        {"obj_cost": [1.0, 1.1, 1.3, 5.0, 9.0], "obj_margin": [0.0, 2.0, 2.4, 2.6, 2.7]}
    )
    knee = MO.knee_point(front, ("cost", "margin"))
    assert knee["obj_cost"] == 1.3
    assert MO.knee_point(front.iloc[0:0], ("cost", "margin")) is None
    assert MO.knee_point(front.iloc[:1], ("cost", "margin"))["obj_cost"] == 1.0


def test_unknown_or_single_objective_is_rejected(problem):
    with pytest.raises(ValueError):
        MO.exact_front(problem, ("cost", "happiness"))
    with pytest.raises(ValueError):
        MO.exact_front(problem, ("cost",))


def test_exact_front_is_mutually_non_dominated_and_feasible(problem):
    result = MO.exact_front(problem)
    front = result.front
    assert result.scope == "feasible" and len(front) >= 3
    assert front["feasible"].all() and (front["obj_margin"] >= -1e-9).all()
    F = MO._minimized(front, result.objectives)
    for a, b in itertools.permutations(range(len(F)), 2):
        assert not _dominates(F[a], F[b])
    # 원가 순으로 놓으면 안전 여유도 함께 커진다 (원가를 더 써야 여유가 생긴다)
    assert front["obj_cost"].is_monotonic_increasing
    assert front["obj_margin"].is_monotonic_increasing


def test_no_feasible_candidate_dominates_the_front(problem):
    result = MO.exact_front(problem)
    history = problem.evaluate(MO.make_grid(problem.variables))
    pool = history[history["feasible"]]
    P = MO._minimized(
        MO.objective_frame(pool, problem, result.objectives), result.objectives
    )
    F = MO._minimized(result.front, result.objectives)
    for f in F:
        assert not ((P <= f).all(axis=1) & (P < f).any(axis=1)).any()


def test_cheapest_end_of_front_is_the_cost_min_recommendation(problem):
    single = GridSearch().run(problem).best
    cheapest = MO.exact_front(problem).front.iloc[0]
    assert cheapest[RECIPE].tolist() == single[RECIPE].tolist()
    assert cheapest["obj_cost"] == pytest.approx(single["c_total"])


def test_profit_max_recommendation_lies_on_the_cost_value_front(feed_a):
    front = MO.exact_front(Problem.from_config(feed_a, econ()), ("cost", "value")).front
    best = GridSearch().run(Problem.from_config(feed_a, econ("profit_max"))).best
    assert (front[RECIPE] == best[RECIPE].to_numpy(dtype=float)).all(axis=1).any()


def test_knee_is_on_the_front_and_between_the_ends(problem):
    result = MO.exact_front(problem)
    table = MO.front_table(result)
    assert table["knee"].sum() == 1
    knee = result.knee
    assert (
        result.front["obj_cost"].min()
        <= knee["obj_cost"]
        <= result.front["obj_cost"].max()
    )


def test_infeasible_feed_falls_back_to_hard_constraints(feed_c):
    result = MO.exact_front(Problem.from_config(feed_c, econ()))
    assert result.scope == "hard" and len(result.front) >= 1
    assert result.front["hard_ok"].all() and (result.front["obj_margin"] < 0).all()


def test_ni_and_co_do_not_trade_off_for_a_fixed_feed(problem):
    """가짜 모델은 세 변수에 대해 둘 다 단조 증가 → (ni, co) 프론티어는 가장 센 조건 한 점."""
    info = MO.ni_co_tradeoff(problem)
    assert info["front_size"] == 1 and info["pearson_r"] > 0.95
    assert info["front_ni_span"] == 0.0 and info["grid_ni_span"] > 10


def test_prefer_mode_keeps_only_in_range_candidates(feed_a):
    cfg = econ(model_range={"mode": "prefer"})
    problem = Problem(feed=dict(feed_a), cfg=cfg, predictor=_RangeAwareMock())
    inside = MO.exact_front(problem)
    assert inside.in_range_only and (inside.front["temp_c"] <= 94.66).all()
    everything = MO.exact_front(problem, in_range_only=False)
    assert not everything.in_range_only and (everything.front["temp_c"] > 94.66).any()

    flag = Problem(
        feed=dict(feed_a),
        cfg=econ(model_range={"mode": "flag"}),
        predictor=_RangeAwareMock(),
    )
    assert not MO.exact_front(flag).in_range_only


def test_three_objectives(problem):
    result = MO.exact_front(problem, ("cost", "ni", "co"))
    assert {"obj_cost", "obj_ni", "obj_co"} <= set(result.front.columns)
    assert result.knee is not None


def test_nsga2_recovers_most_of_the_exact_front(problem):
    pytest.importorskip("pymoo")
    exact = MO.exact_front(problem)
    approx = MO.nsga2_front(problem, pop_size=40, n_gen=30, seed=0)
    assert approx.method == "nsga2" and approx.n_evals < exact.n_evals / 10
    assert approx.front["feasible"].all()
    score = MO.compare_fronts(exact, approx)
    assert score["on_front"] >= 0.8 and score["found"] >= 0.5
    assert 0.9 <= score["hv_ratio"] <= 1.0 + 1e-9


def test_nsga2_is_reproducible(problem):
    pytest.importorskip("pymoo")
    a = MO.nsga2_front(problem, pop_size=20, n_gen=8, seed=3).front[RECIPE]
    b = MO.nsga2_front(problem, pop_size=20, n_gen=8, seed=3).front[RECIPE]
    assert a.equals(b)


def test_cli_prints_front(monkeypatch, capsys, tmp_path, feed_a):
    cfg = econ()
    data = pd.DataFrame([feed_a])
    monkeypatch.setattr("module3_optimization.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("module3_optimization.recommend.load_batches", lambda cfg: data)
    out = tmp_path / "front.csv"
    assert MO.main(["--batch-id", "TEST-A", "--out", str(out)]) == 0
    assert "프론티어" in capsys.readouterr().out
    saved = pd.read_csv(out)
    assert saved["knee"].sum() == 1 and {"acid_l", "obj_cost", "obj_margin"} <= set(
        saved.columns
    )
    assert MO.main(["--batch-id", "NOPE"]) == 2
