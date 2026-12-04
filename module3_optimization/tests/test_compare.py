"""알고리즘 비교 실험 틀 (권장 #7)."""

import numpy as np
import pandas as pd
import pytest

from module3_optimization import compare
from module3_optimization.predictors import MockAnalyticPredictor
from module3_optimization.tests.conftest import unit_config


@pytest.fixture
def cfg():
    return unit_config({"domain": {"enabled": False}})


def test_compare_feed_reports_grid_as_truth_and_non_negative_gaps(cfg, feed_a):
    runs, curve = compare.compare_feed(
        feed_a,
        cfg,
        MockAnalyticPredictor(),
        None,
        algos=("random",),
        budgets=(60, 300),
        seeds=2,
    )
    runs = pd.DataFrame(runs)
    grid = runs[runs["algo"] == "grid"].iloc[0]
    assert (
        grid["feasible"]
        and grid["optimal"]
        and grid["gap"] == 0.0
        and grid["n_evals"] == 93240
    )
    other = runs[runs["algo"] == "random"]
    assert len(other) == 4 and set(other["budget"]) == {60, 300}
    assert (other["gap"].dropna() >= -1e-9).all()
    assert (other["n_evals"] == other["budget"]).all()
    # 해를 못 찾았으면 gap 은 비어 있다
    assert other.loc[~other["feasible"], "gap"].isna().all()
    # 수렴 곡선은 가장 큰 budget 실행만, 체크포인트는 budget 이하
    curve = pd.DataFrame(curve)
    assert set(curve["algo"]) == {"random"} and curve["evals"].max() <= 300
    assert curve.groupby("seed")["evals"].count().eq(5).all()  # 30, 50, 100, 200, 300


def test_infeasible_feed_has_no_gap_and_no_curve(cfg, feed_c):
    runs, curve = compare.compare_feed(
        feed_c,
        cfg,
        MockAnalyticPredictor(),
        None,
        algos=("random",),
        budgets=(60,),
        seeds=1,
    )
    runs = pd.DataFrame(runs)
    assert not runs["grid_feasible"].any() and not runs["feasible"].any()
    assert runs["gap"].isna().all() and curve == []


def test_summaries(cfg, feed_a, feed_c):
    rows = []
    for feed in (feed_a, feed_c):
        r, _ = compare.compare_feed(
            feed,
            cfg,
            MockAnalyticPredictor(),
            None,
            algos=("random",),
            budgets=(300,),
            seeds=3,
        )
        rows += r
    runs = pd.DataFrame(rows)
    summary = compare.summarize(runs).set_index("algo")
    assert (
        summary.loc["grid", "optimal_rate"] == 1.0 and summary.loc["grid", "feeds"] == 1
    )
    assert (
        0.0
        <= summary.loc["random", "optimal_rate"]
        <= summary.loc["random", "feasible_rate"]
        <= 1.0
    )
    assert summary.loc["random", "runs"] == 3
    bad = compare.summarize_infeasible(runs)
    assert bad["feasible_rate"].eq(0.0).all() and bad["feeds"].eq(1).all()


def test_run_writes_tables(monkeypatch, tmp_path, cfg, feed_a, feed_c):
    data = pd.DataFrame([feed_a, feed_c])
    monkeypatch.setattr(compare, "load_batches", lambda cfg: data)
    monkeypatch.setattr(compare, "build_predictor", lambda cfg: MockAnalyticPredictor())
    monkeypatch.setattr(
        "module3_optimization.recommend.build_predictor",
        lambda cfg: MockAnalyticPredictor(),
    )
    tables = compare.run(
        cfg=cfg, algos=("random",), budgets=(100,), seeds=2, out_dir=tmp_path
    )
    assert set(tables) == {"runs", "summary", "infeasible", "curve"}
    assert set(tables["runs"]["batch_id"]) == {
        "TEST-A",
        "TEST-C",
    }  # 추천 가능 + 달성 불가 근접
    for name in tables:
        assert (tmp_path / f"{name}.csv").exists()
    assert np.isfinite(tables["summary"]["elapsed_s_mean"]).all()


def test_each_feed_gets_its_own_random_stream():
    """같은 seed 번호라도 원료가 다르면 다른 점을 뽑아야 실행들이 서로 독립이다."""
    a = [compare.run_seed("BP-2025-0001", s) for s in range(5)]
    b = [compare.run_seed("BP-2025-0002", s) for s in range(5)]
    assert a == [
        compare.run_seed("BP-2025-0001", s) for s in range(5)
    ]  # 다시 불러도 같다
    assert len(set(a)) == 5 and not set(a) & set(b)
    assert all(0 <= v < 2**31 - 1 for v in a + b)


def test_compare_feed_is_reproducible(cfg, feed_a):
    kwargs = {"algos": ("random",), "budgets": (60,), "seeds": 2}
    first, _ = compare.compare_feed(
        feed_a, cfg, MockAnalyticPredictor(), None, **kwargs
    )
    again, _ = compare.compare_feed(
        feed_a, cfg, MockAnalyticPredictor(), None, **kwargs
    )
    drop = ["elapsed_s"]
    pd.testing.assert_frame_equal(
        pd.DataFrame(first).drop(columns=drop), pd.DataFrame(again).drop(columns=drop)
    )
