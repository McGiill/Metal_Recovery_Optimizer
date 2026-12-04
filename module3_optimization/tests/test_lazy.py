"""σ 를 필요한 행에만 계산하는 평가(Problem.evaluate lazy_std)가 결과를 바꾸지 않는지.

가짜 해석 모델은 σ 가 상수라 차이가 드러나지 않는다. 그래서 조건에 따라 σ 가 달라지는
예측기(_VaryingStd)로 "전부 계산"과 "필요한 행만 계산"을 맞춰 본다.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from module3_optimization.optimizers import GridSearch, select_best, select_closest
from module3_optimization.predictors import MockAnalyticPredictor, RecoveryModelAdapter
from module3_optimization.problem import Problem
from module3_optimization.recommend import recommend, recommend_all
from module3_optimization.tests.conftest import FEED_A, FEED_C, unit_config


class _VaryingStd(MockAnalyticPredictor):
    """σ = 하한 + (조건이 데이터 중심에서 멀수록 커지는 값) — 실제 모델의 앙상블 편차 흉내."""

    FLOOR = (1.0, 1.2)

    def __init__(self, claimed_floor=None, **kwargs):
        super().__init__(**kwargs)
        self.claimed_floor = claimed_floor
        self.std_calls: list[int] = []

    @property
    def std_floor(self):
        return self.FLOOR if self.claimed_floor is None else self.claimed_floor

    def predict_std(self, X):
        self.std_calls.append(len(X))
        away = (
            np.abs(X["temp_c"].to_numpy(dtype=float) - 75.0) / 20.0
            + np.abs(X["acid_l"].to_numpy(dtype=float) - 1000.0) / 500.0
            + np.abs(X["time_hr"].to_numpy(dtype=float) - 5.0) / 4.0
        )
        return np.column_stack([self.FLOOR[0] + 0.6 * away, self.FLOOR[1] + 0.8 * away])

    def predict(self, X):
        out = super().predict(X)
        std = self.predict_std(X)
        self.std_calls.pop()
        out["ni_std"], out["co_std"] = std[:, 0], std[:, 1]
        return out


def _problem(feed, predictor, **overrides):
    cfg = unit_config({"domain": {"enabled": False}, **overrides})
    return Problem(feed=dict(feed), cfg=cfg, predictor=predictor)


def _same_row(a, b):
    if a is None or b is None:
        return a is None and b is None
    cols = [c for c in a.index if c != "std_exact"]
    return a.name == b.name and np.allclose(
        a[cols].to_numpy(dtype=float), b[cols].to_numpy(dtype=float), equal_nan=True
    )


CASES = [
    (FEED_A, {}),  # 달성 가능
    (FEED_C, {}),  # 달성 불가 → 가장 근접한 조건
    (
        FEED_A,
        {"targets": {"ni_recovery_pct": 99.5, "co_recovery_pct": 99.0}},
    ),  # 달성 불가
    (FEED_A, {"uncertainty": {"use_chance_constraint": False}}),
    (FEED_C, {"uncertainty": {"use_chance_constraint": False}}),
    (FEED_A, {"economics": {"enabled": True, "objective": "profit_max"}}),
    (FEED_A, {"economics": {"enabled": True, "objective": "cost_min"}}),
]


@pytest.mark.parametrize("feed, overrides", CASES)
def test_lazy_gives_the_same_best_and_closest_as_full(feed, overrides):
    full = GridSearch(lazy_std=False).run(_problem(feed, _VaryingStd(), **overrides))
    predictor = _VaryingStd()
    problem = _problem(feed, predictor, **overrides)
    lazy = GridSearch().run(problem)

    hf, hl = full.history, lazy.history
    assert (hf["feasible"] == hl["feasible"]).all()
    assert (hf["hard_ok"] == hl["hard_ok"]).all()
    assert _same_row(full.best, lazy.best)
    assert _same_row(
        select_best(hf, problem.rank_keys), select_best(hl, problem.rank_keys)
    )
    assert _same_row(select_closest(hf), select_closest(hl))

    # σ 를 실제로 계산한 행은 전부 계산한 값과 같고, 나머지는 낙관적인 값(미달량이 작거나 같다)
    exact = hl["std_exact"].to_numpy()
    assert hf["std_exact"].all() and 0 < exact.sum() < len(hl)
    for col in ("ni_std", "co_std", "shortfall_total", "cost"):
        assert np.allclose(hf.loc[exact, col], hl.loc[exact, col])
    assert (
        hl.loc[~exact, "shortfall_total"] <= hf.loc[~exact, "shortfall_total"] + 1e-9
    ).all()
    # σ 계산은 격자의 일부에만 했다
    assert sum(predictor.std_calls) == exact.sum() < 0.5 * len(hl)


def test_lazy_falls_back_to_full_when_the_floor_is_wrong():
    """예측기가 말한 σ 하한이 틀리면(실제 σ 가 더 작다) 전부 다시 계산한다."""
    lying = _VaryingStd(claimed_floor=(5.0, 5.0))
    problem = _problem(FEED_A, lying)
    with pytest.warns(RuntimeWarning, match="std_floor"):
        lazy = GridSearch().run(problem)
    full = GridSearch(lazy_std=False).run(_problem(FEED_A, _VaryingStd()))
    assert lazy.history["std_exact"].all()
    assert _same_row(full.best, lazy.best)


class _NoFloor(_VaryingStd):
    std_floor = None


@pytest.mark.parametrize(
    "predictor_cls", [_NoFloor, lambda: _VaryingStd(claimed_floor=(0.0, 0.0))]
)
def test_unknown_floor_is_treated_as_zero(predictor_cls):
    """하한을 모르는 예측기(std_floor = None)도 결과는 같다 — σ ≥ 0 만 쓴다."""
    for feed in (FEED_A, FEED_C):
        full = GridSearch(lazy_std=False).run(_problem(feed, _VaryingStd()))
        lazy = GridSearch().run(_problem(feed, predictor_cls()))
        assert _same_row(full.best, lazy.best)
        assert _same_row(select_closest(full.history), select_closest(lazy.history))


def test_predictor_without_staged_methods_is_evaluated_in_full(feed_a):
    class Plain:
        name = "plain"

        def predict(self, X):
            return MockAnalyticPredictor().predict(X)

    problem = _problem(feed_a, Plain())
    out = GridSearch("coarse_step").run(problem).history
    assert out["std_exact"].all()


def test_lazy_does_not_warn_for_the_shipped_mock(cfg, feed_a):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = GridSearch().run(Problem.from_config(feed_a, cfg))
    assert result.found


# ── 어댑터: 평균 · σ 를 나눠 계산 ───────────────────────────


class _ModelWithStd:
    residual_rmse_ = [2.0, 2.3]

    def predict(self, X):
        return np.column_stack([np.full(len(X), 96.0), np.full(len(X), 91.0)])

    def predict_std(self, X):
        return np.column_stack([np.full(len(X), 2.5), np.full(len(X), 2.3)])


def test_adapter_floor_comes_from_residual_rmse():
    assert RecoveryModelAdapter(_ModelWithStd()).std_floor == (2.0, 2.3)


def test_adapter_floor_is_unknown_with_custom_std_fn_or_missing_rmse():
    custom = RecoveryModelAdapter(
        _ModelWithStd(), std_fn=lambda X: np.zeros((len(X), 2))
    )
    assert custom.std_floor is None

    class NoRmse(_ModelWithStd):
        residual_rmse_ = None

    assert RecoveryModelAdapter(NoRmse()).std_floor is None


def test_adapter_floor_is_zero_without_predict_std():
    class MeanOnly:
        def predict(self, X):
            return np.zeros((len(X), 2))

    assert RecoveryModelAdapter(MeanOnly()).std_floor == (0.0, 0.0)


def test_adapter_predict_equals_mean_plus_std():
    X = pd.DataFrame({"a": [1, 2, 3]}, index=[7, 8, 9])
    adapter = RecoveryModelAdapter(_ModelWithStd())
    whole = adapter.predict(X)
    mean, std = adapter.predict_mean(X), adapter.predict_std(X)
    assert list(whole.index) == [7, 8, 9] == list(mean.index)
    assert whole["ni_pred"].equals(mean["ni_pred"]) and whole["co_pred"].equals(
        mean["co_pred"]
    )
    assert np.array_equal(whole[["ni_std", "co_std"]].to_numpy(), std)


# ── 예측기 재사용 · 일괄 추천 ───────────────────────────────


def test_recommend_uses_the_given_predictor(monkeypatch, feed_a):
    """predictor 를 넘기면 모델 파일을 다시 읽지 않는다."""

    def boom(cfg):
        raise AssertionError("build_predictor 를 부르면 안 된다")

    monkeypatch.setattr("module3_optimization.recommend.build_predictor", boom)
    cfg = unit_config({"domain": {"enabled": False}})
    recipe = recommend(feed_a, cfg=cfg, predictor=MockAnalyticPredictor())
    assert recipe.status == "ok"


def test_recommend_all_parallel_matches_serial(feed_a, feed_c):
    cfg = unit_config({"domain": {"enabled": False}})
    broken = {**feed_a, "batch_id": "TEST-BAD", "ni_pct": None}
    data = pd.DataFrame(
        [feed_a, feed_c, broken, {**feed_a, "batch_id": "TEST-A2", "feed_kg": 110.0}]
    )

    serial, serial_err = recommend_all(data, cfg=cfg, algo="grid_coarse")
    parallel, parallel_err = recommend_all(data, cfg=cfg, algo="grid_coarse", jobs=2)

    def strip(recipe):
        d = recipe.to_dict()
        d["meta"] = {
            k: v
            for k, v in d["meta"].items()
            if k not in ("elapsed_ms", "generated_at")
        }
        return d

    assert [strip(r) for r in serial] == [strip(r) for r in parallel]
    assert [r.batch_id for r in serial] == ["TEST-A", "TEST-C", "TEST-A2"]
    assert serial_err == parallel_err and serial_err[0][0] == "TEST-BAD"
