"""그림 함수가 작은 표로도 PNG 를 만들어 내는지 (모양이 아니라 "깨지지 않는가"를 본다)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from module3_optimization import visualize as V  # noqa: E402
from module3_optimization.analysis.evidence import contour_slice  # noqa: E402
from module3_optimization.multi_objective import exact_front  # noqa: E402
from module3_optimization.predictors import MockAnalyticPredictor  # noqa: E402
from module3_optimization.problem import Problem  # noqa: E402
from module3_optimization.tests.conftest import FEED_A, unit_config  # noqa: E402


def _saved(path) -> bool:
    return path.exists() and path.stat().st_size > 5_000


def test_distance_figure(tmp_path):
    rng = np.random.default_rng(0)
    groups = {
        "history": rng.gamma(4, 0.1, 300),
        "default": rng.uniform(0.1, 0.5, 30),
        "nodomain": rng.uniform(0.1, 1.4, 60),
    }
    V.distance_figure(groups, threshold=0.55, path=tmp_path / "a.png")
    assert _saved(tmp_path / "a.png")


def test_distance_figure_with_no_recommendations(tmp_path):
    groups = {
        "history": np.array([0.2, 0.3, 0.4]),
        "default": np.array([]),
        "nodomain": np.array([]),
    }
    V.distance_figure(groups, threshold=0.35, path=tmp_path / "a.png")
    assert _saved(tmp_path / "a.png")


@pytest.mark.parametrize(
    "feed_scale", [1.0, 3.0]
)  # 달성 가능 / 불순물을 키워 달성 불가
def test_contour_figure(tmp_path, feed_scale):
    cfg = unit_config({"domain": {"enabled": False}})
    feed = dict(FEED_A)
    for col in ("cu_pct", "fe_pct", "al_pct"):
        feed[col] *= feed_scale
    grid = contour_slice(feed, cfg, MockAnalyticPredictor(), None, time_hr=6.0)
    assert len(grid) == grid["acid_l"].nunique() * grid["temp_c"].nunique()
    best = grid.sort_values("margin").iloc[-1]
    history = pd.DataFrame(
        {"acid_l": [600, 900, 1200], "temp_c": [60, 75, 90], "time_hr": [5.5, 6.0, 7.5]}
    )
    V.contour_figure(
        grid,
        recipe={"acid_l": best["acid_l"], "temp_c": best["temp_c"], "status": "ok"},
        history=history,
        time_hr=6.0,
        label="TEST-A",
        feature_range=pd.DataFrame(
            {"p01": [450.0, 42.0], "p99": [1450.0, 93.0]}, index=["acid_l", "temp_c"]
        ),
        path=tmp_path / "a.png",
    )
    assert _saved(tmp_path / "a.png")


def _sensitivity(with_cost=True):
    table = pd.DataFrame(
        {
            "ni_target": [93.0, 94.0, 95.0, 96.0, 97.0],
            "co_target": [88.0, 89.0, 90.0, 91.0, 92.0],
            "n": 420,
            "n_ok": [117, 82, 39, 15, 0],
        }
    )
    if with_cost:
        table["n_common"] = [15, 15, 15, 15, np.nan]
        table["cost_median"] = [215000.0, 221000.0, 229000.0, 241000.0, np.nan]
    return table


@pytest.mark.parametrize("with_cost", [True, False])
def test_sensitivity_figure(tmp_path, with_cost):
    V.sensitivity_figure(
        _sensitivity(with_cost), base=(95.0, 90.0), path=tmp_path / "a.png"
    )
    assert _saved(tmp_path / "a.png")


def test_trend_figure(tmp_path):
    rng = np.random.default_rng(1)
    ok = pd.DataFrame({"impurity_total": rng.uniform(1.5, 5.0, 40)})
    ok["acid_per_feed"] = 7 + ok["impurity_total"] + rng.normal(0, 0.5, 40)
    ok["temp_c"] = np.round(80 + 2 * ok["impurity_total"])
    ok["time_hr"] = 6.0  # 값이 하나뿐이면 추세선 · r 을 그리지 않는다
    V.trend_figure(ok, label="기본 목표", path=tmp_path / "a.png")
    assert _saved(tmp_path / "a.png")


def test_grade_figure(tmp_path):
    table = pd.DataFrame(
        {
            "series": ["95 / 90"] * 3 + ["93 / 88"] * 3,
            "grade": ["A", "B", "C"] * 2,
            "n": [150, 160, 110] * 2,
            "ok": [39, 0, 0, 95, 20, 2],
        }
    )
    table["ok_rate"] = table["ok"] / table["n"]
    V.grade_figure(table, path=tmp_path / "a.png")
    assert _saved(tmp_path / "a.png")


def test_backtest_figure(tmp_path):
    back = pd.DataFrame(
        {
            "batch_id": ["B-1", "B-2", "B-3"],
            "grade": ["A", "A", "A"],
            "actual_ni": [95.9, 97.8, 95.2],
            "actual_co": [90.5, 91.4, 90.1],
            "actual_cost": [240000.0, np.nan, 228000.0],
            "loo_status": ["ok", "infeasible", "ok"],
            "loo_cost": [231000.0, 262000.0, 236000.0],
        }
    )
    V.backtest_figure(back, path=tmp_path / "a.png")
    assert _saved(tmp_path / "a.png")


def test_totals_figure(tmp_path):
    table = pd.DataFrame(
        {
            "variant": ["acid_proxy", "cost_min", "default"],
            "label": ["A안 · 황산 최소", "B안 · 원가 최소", "C안 · 이익 최대 (기본)"],
            "group": "전체",
            "n": 39,
            "cost_sum": [9_200_000.0, 9_100_000.0, 9_122_000.0],
            "profit_sum": [23_900_000.0, 24_000_000.0, 24_015_000.0],
        }
    )
    V.totals_figure(table, path=tmp_path / "a.png")
    assert _saved(tmp_path / "a.png")


def test_algorithm_figure(tmp_path):
    rows = []
    for algo, speed in (("random", 0.3), ("bayes", 1.0), ("ga", 0.8)):
        for evals in (30, 50, 100, 200, 300, 500, 700, 1000):
            reach = 1 - np.exp(-speed * evals / 150)
            rows.append(
                {
                    "algo": algo,
                    "evals": evals,
                    "runs": 195,
                    "feasible_rate": reach,
                    "optimal_rate": reach**3,
                }
            )
    summary = pd.DataFrame({"algo": ["grid", "bayes"], "budget": [93240, 300]})
    V.algorithm_figure(pd.DataFrame(rows), summary, path=tmp_path / "a.png")
    assert _saved(tmp_path / "a.png")


def test_pareto_figure(tmp_path):
    cfg = unit_config(
        {
            "domain": {"enabled": False},
            "economics": {"enabled": True, "objective": "cost_min"},
        }
    )
    problem = Problem(feed=dict(FEED_A), cfg=cfg, predictor=MockAnalyticPredictor())
    result = exact_front(problem)
    assert len(result.front) >= 3
    first = result.front.iloc[0]
    V.pareto_figure(
        result,
        approx=result,
        marks={"원가 최소 추천": (first["obj_cost"], first["obj_margin"])},
        label="TEST-A",
        path=tmp_path / "a.png",
    )
    assert _saved(tmp_path / "a.png")
