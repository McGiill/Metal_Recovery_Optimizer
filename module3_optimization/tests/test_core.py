import math

import numpy as np
import pandas as pd
import pytest

from module3_optimization import constraints as C
from module3_optimization.config import config_hash, load_config
from module3_optimization.optimizers import select_best
from module3_optimization.predictors import MockAnalyticPredictor, RecoveryModelAdapter
from module3_optimization.problem import InputError, Problem, Recipe, validate_feed
from module3_optimization.tests.conftest import unit_config

# ── 제약 ───────────────────────────────────────────────


def test_bounded_includes_edges_and_measures_violation():
    ok, viol = C.bounded(pd.Series([399.0, 400.0, 1500.0, 1510.0]), 400, 1500)
    assert ok.tolist() == [False, True, True, False]
    assert viol.tolist() == [1.0, 0.0, 0.0, 10.0]


def test_bounded_none_side_is_ignored():
    ok, _ = C.bounded(pd.Series([-1e9, 1e9]), lo=None, hi=None)
    assert ok.all()


@pytest.mark.parametrize("lo, hi", [(95, 100), (95, None), (None, 100), (None, None)])
def test_bounded_rejects_nonfinite_values(lo, hi):
    values = pd.Series([np.nan, np.inf, -np.inf, 97.0], index=[8, 2, 5, 1])
    ok, violation = C.bounded(values, lo=lo, hi=hi)
    assert ok.tolist() == [False, False, False, True]
    assert np.isposinf(violation.iloc[:3]).all()
    assert violation.iloc[3] == 0.0
    assert ok.index.equals(values.index)


def test_round_to_unit_snaps_and_clips(cfg):
    U = pd.DataFrame(
        {
            "acid_l": [404.9, 1499.0, 2000.0],
            "temp_c": [40.4, 94.6, 10.0],
            "time_hr": [1.2, 7.8, 9.0],
        }
    )
    R = C.round_to_unit(U, cfg["decision_variables"])
    assert R["acid_l"].tolist() == [400.0, 1500.0, 1500.0]
    assert R["temp_c"].tolist() == [40.0, 95.0, 40.0]
    assert R["time_hr"].tolist() == [1.0, 8.0, 8.0]


# ── 예측기 ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "var, values",
    [("acid_l", [400, 800, 1200]), ("temp_c", [40, 70, 95]), ("time_hr", [1, 4, 8])],
)
def test_mock_is_monotone_in_each_decision_variable(feed_a, var, values):
    base = {"acid_l": 800.0, "temp_c": 80.0, "time_hr": 4.0, **feed_a}
    X = pd.DataFrame([{**base, var: v} for v in values])
    pred = MockAnalyticPredictor().predict(X)
    assert pred["ni_pred"].is_monotonic_increasing
    assert pred["co_pred"].is_monotonic_increasing
    assert list(pred.index) == list(X.index)


class _DummyModel:
    def predict(self, X):
        return np.column_stack([np.full(len(X), 96.0), np.full(len(X), 91.0)])


def test_adapter_converts_ndarray_and_fills_zero_std():
    X = pd.DataFrame({"a": [1, 2, 3]}, index=[10, 11, 12])
    adapter = RecoveryModelAdapter(_DummyModel())
    out = adapter.predict(X)
    assert list(out.index) == [10, 11, 12]
    assert out["ni_pred"].eq(96.0).all() and out["co_std"].eq(0.0).all()
    assert not adapter.has_std


def test_adapter_rejects_wrong_shape():
    class Bad:
        def predict(self, X):
            return np.zeros(len(X))

    with pytest.raises(ValueError):
        RecoveryModelAdapter(Bad()).predict(pd.DataFrame({"a": [1, 2]}))


# ── 예측 모델 학습 범위 (1~99 백분위) ──────────────────────

_FEATURES = [
    "ni_pct", "co_pct", "li_pct", "mn_pct", "cu_pct", "fe_pct", "al_pct",
    "feed_kg", "acid_l", "temp_c", "time_hr",
]  # fmt: skip


class _RangedModel:
    """Module 2 RecoveryModel 처럼 feature_range_ 를 가진 더미 (실제 모델 파일 없이)."""

    model_version = "test-ranged"
    feature_range_ = pd.DataFrame(
        {
            "p01": [0, 0, 0, 0, 0, 0, 0, 80.6, 421.4, 40.74, 1.05],
            "p99": [40, 20, 10, 20, 6, 6, 7, 198.6, 1487.1, 94.66, 7.91],
        },
        index=_FEATURES,
    )

    def predict(self, X):
        return np.column_stack([np.full(len(X), 96.0), np.full(len(X), 91.0)])


def _ranged_rows(feed_a):
    base = {k: v for k, v in feed_a.items() if k != "batch_id"}
    return pd.DataFrame(
        [
            {**base, "acid_l": 800.0, "temp_c": 90.0, "time_hr": 6.0},  # 모두 범위 안
            {**base, "acid_l": 800.0, "temp_c": 95.0, "time_hr": 6.0},  # 온도만 범위 밖
            {**base, "acid_l": 800.0, "temp_c": 90.0, "time_hr": 6.0, "cu_pct": 6.5},
        ],
        index=[5, 9, 2],
    )


def test_adapter_flags_model_range_like_module2(feed_a):
    out = RecoveryModelAdapter(_RangedModel()).predict(_ranged_rows(feed_a))
    assert list(out.index) == [5, 9, 2]
    assert out["range_process_ok"].tolist() == [True, False, True]
    assert out["range_feed_ok"].tolist() == [True, True, False]


def test_adapter_range_violations_lists_columns(feed_a):
    adapter = RecoveryModelAdapter(_RangedModel())
    rows = _ranged_rows(feed_a)
    assert adapter.range_violations(rows.iloc[[0]]) == []
    (v,) = adapter.range_violations(rows.iloc[[1]])
    assert (v["kind"], v["column"], v["value"], v["p99"]) == (
        "process",
        "temp_c",
        95.0,
        94.66,
    )
    (v,) = adapter.range_violations(rows.iloc[[2]])
    assert (v["kind"], v["column"]) == ("feed", "cu_pct")


def test_adapter_without_range_info_adds_no_range_columns():
    X = pd.DataFrame({"a": [1, 2]})
    out = RecoveryModelAdapter(_DummyModel()).predict(X)
    assert not {"range_process_ok", "range_feed_ok"} & set(out.columns)
    assert RecoveryModelAdapter(_DummyModel()).range_violations(X) == []


class _TempLimitedPredictor:
    """95 ℃ 이상을 학습 범위 밖으로 표시하는 예측기 (Problem 단위 테스트용)."""

    name = "temp-limited"

    def predict(self, X):
        return pd.DataFrame(
            {
                "ni_pred": 96.0,
                "co_pred": 91.0,
                "ni_std": 0.0,
                "co_std": 0.0,
                "range_process_ok": (X["temp_c"] < 95).to_numpy(),
                "range_feed_ok": True,
            },
            index=X.index,
        )


@pytest.mark.parametrize("mode", ["flag", "prefer", "exclude"])
def test_model_range_mode_flag_keeps_exclude_removes(feed_a, mode):
    cfg = unit_config({"model_range": {"mode": mode}, "domain": {"enabled": False}})
    problem = Problem(feed=feed_a, cfg=cfg, predictor=_TempLimitedPredictor())
    out = problem.evaluate(
        pd.DataFrame(
            {"acid_l": [800.0, 800.0], "temp_c": [90.0, 95.0], "time_hr": [6.0, 6.0]}
        )
    )
    assert out["range_process_ok"].tolist() == [True, False]
    assert out["range_out"].tolist() == [0, 1]
    if mode in ("flag", "prefer"):  # 제약이 아니다: 95 ℃도 후보로 남는다
        assert "ok_model_range" not in out
        assert out["feasible"].tolist() == [True, True]
    else:  # 제외: 필수 제약이라 대체 해(hard_ok)에서도 빠진다
        assert out["feasible"].tolist() == [True, False]
        assert out["hard_ok"].tolist() == [True, False]
    # prefer 만 줄 세우는 순서 맨 앞에 range_out 을 둔다
    assert (problem.rank_keys[0] == "range_out") == (mode == "prefer")
    assert problem.rank_keys[-len(cfg["tie_break"]) :] == cfg["tie_break"]


def test_prefer_mode_ranks_in_range_candidates_before_cheaper_ones(feed_a):
    """prefer: 더 비싸도 학습 범위 안 후보가 먼저. 범위 안이 없으면 범위 밖에서 가장 싼 것."""

    def best(mode, U):
        cfg = unit_config({"model_range": {"mode": mode}, "domain": {"enabled": False}})
        problem = Problem(feed=feed_a, cfg=cfg, predictor=_TempLimitedPredictor())
        return select_best(problem.evaluate(U), problem.rank_keys)

    # 비용 = 황산 L (단위 테스트 기준). 900 L · 90 ℃ 는 범위 안, 800 L · 95 ℃ 는 범위 밖
    mixed = pd.DataFrame(
        {"acid_l": [900.0, 800.0], "temp_c": [90.0, 95.0], "time_hr": [6.0, 6.0]}
    )
    assert best("flag", mixed)["acid_l"] == 800.0
    assert best("prefer", mixed)["acid_l"] == 900.0
    all_out = mixed.assign(temp_c=95.0)
    assert best("prefer", all_out)["acid_l"] == 800.0


def test_predictor_without_range_columns_counts_as_in_range(cfg, feed_a):
    out = Problem.from_config(feed_a, cfg).evaluate(
        pd.DataFrame({"acid_l": [800.0], "temp_c": [95.0], "time_hr": [8.0]})
    )
    assert out["range_process_ok"].all() and out["range_feed_ok"].all()


def test_unknown_model_range_mode_is_rejected(feed_a):
    cfg = unit_config({"model_range": {"mode": "drop"}})
    problem = Problem.from_config(feed_a, cfg)
    with pytest.raises(ValueError):
        problem.evaluate(
            pd.DataFrame({"acid_l": [800.0], "temp_c": [90.0], "time_hr": [6.0]})
        )


# ── 입력 검증 · 설정 ────────────────────────────────────


def test_validate_feed_rejects_missing_and_nan(feed_a):
    del feed_a["cu_pct"]
    feed_a["fe_pct"] = math.nan
    with pytest.raises(InputError) as exc:
        validate_feed(feed_a)
    assert exc.value.missing == ["cu_pct"]
    assert exc.value.invalid == ["fe_pct"]


@pytest.mark.parametrize(
    "change, bad",
    [({"cu_pct": -0.1}, ["cu_pct"]), ({"ni_pct": 60.0, "mn_pct": 30.0}, None)],
    ids=["음수 성분", "성분 합 > 100"],
)
def test_validate_feed_rejects_impossible_composition(feed_a, change, bad):
    """Module 2 가 거절할 입력은 Module 3 입력 단계에서 원인과 함께 거절한다."""
    with pytest.raises(InputError) as exc:
        validate_feed({**feed_a, **change})
    if bad:
        assert exc.value.invalid == bad


def test_validate_feed_keeps_optional_keys(feed_a):
    assert validate_feed(feed_a)["batch_id"] == "TEST-A"


def test_default_config_is_profit_max_and_prefers_model_range():
    """config.yaml 기본값 (2026-12-01 팀 결정): 이익 최대 · 학습 범위 안 우선 · 배치 원가 기준."""
    cfg = load_config()
    assert cfg["economics"]["enabled"] is True
    assert cfg["economics"]["objective"] == "profit_max"
    assert cfg["economics"]["cost_warning_krw_per_batch"] == 250000
    assert cfg["model_range"]["mode"] == "prefer"
    # 단위 테스트 기준 설정은 정답을 아는 황산 최소로 고정한다 (conftest.UNIT_BASE)
    assert unit_config()["economics"]["enabled"] is False
    assert unit_config({"economics": {"enabled": True}})["economics"]["enabled"] is True


def test_config_hash_tracks_changes():
    assert config_hash(load_config()) == config_hash(load_config())
    assert config_hash(load_config()) != config_hash(
        load_config(overrides={"targets": {"ni_recovery_pct": 96.0}})
    )


# ── Problem.evaluate ───────────────────────────────────


@pytest.mark.parametrize("chance_enabled", [True, False])
@pytest.mark.parametrize(
    "column, value",
    [
        (col, value)
        for col in ("ni_pred", "co_pred", "ni_std", "co_std")
        for value in (np.nan, np.inf, -np.inf)
    ]
    + [("ni_std", -1.0), ("co_std", -1e-12)],
)
def test_invalid_prediction_is_excluded_from_all_candidates(
    cfg, feed_a, chance_enabled, column, value
):
    class Predictor:
        def predict(self, X):
            out = pd.DataFrame(
                {"ni_pred": 96.0, "co_pred": 91.0, "ni_std": 0.0, "co_std": 0.0},
                index=X.index,
            )
            out.loc[7, column] = value
            return out

    cfg["uncertainty"]["use_chance_constraint"] = chance_enabled
    problem = Problem(feed=feed_a, cfg=cfg, predictor=Predictor())
    candidates = pd.DataFrame(
        {"acid_l": [400.0, 410.0], "temp_c": [90.0, 90.0], "time_hr": [6.0, 6.0]},
        index=[7, 3],
    )
    out = problem.evaluate(candidates)
    assert out["hard_ok"].tolist() == [False, True]
    assert out["feasible"].tolist() == [False, True]
    assert np.isposinf(out.loc[7, "violation"])


def test_evaluate_single_row_equals_batch_row(cfg, feed_a):
    problem = Problem.from_config(feed_a, cfg)
    U = pd.DataFrame(
        {
            "acid_l": [500.0, 900.0, 1300.0],
            "temp_c": [60.0, 80.0, 95.0],
            "time_hr": [2.0, 4.0, 8.0],
        }
    )
    batch = problem.evaluate(U)
    for i in range(len(U)):
        single = problem.evaluate(U.iloc[[i]])
        pd.testing.assert_series_equal(single.iloc[0], batch.iloc[i], check_names=False)


def test_evaluate_survives_feature_fn_that_resets_index(cfg, feed_a):
    """P2 add_features 가 index 를 초기화해도 예측이 올바른 행에 붙어야 한다."""
    U = pd.DataFrame(
        {"acid_l": [500.0, 1500.0], "temp_c": [40.0, 95.0], "time_hr": [1.0, 8.0]},
        index=[7, 3],
    )
    plain = Problem.from_config(feed_a, cfg).evaluate(U)
    resetting = Problem.from_config(feed_a, cfg)
    resetting.feature_fn = lambda X: X.reset_index(drop=True)
    out = resetting.evaluate(U)
    assert list(out.index) == [7, 3]
    assert not out["ni_pred"].isna().any()
    pd.testing.assert_frame_equal(out, plain)


def test_evaluate_feasible_requires_every_constraint(cfg, feed_a):
    problem = Problem.from_config(feed_a, cfg)
    out = problem.evaluate(
        pd.DataFrame(
            {"acid_l": [1500.0, 1600.0], "temp_c": [95.0, 95.0], "time_hr": [8.0, 8.0]}
        )
    )
    assert out["feasible"].tolist() == [True, False]
    assert not out.loc[1, "ok_box_acid_l"] and out.loc[1, "violation"] > 0


def test_chance_constraint_uses_lower_bound(cfg, feed_a):
    problem = Problem.from_config(feed_a, cfg)
    out = problem.evaluate(
        pd.DataFrame({"acid_l": [1000.0], "temp_c": [90.0], "time_hr": [6.0]})
    )
    z = cfg["uncertainty"]["chance_z"]
    assert out.loc[0, "ni_judged"] == pytest.approx(
        out.loc[0, "ni_pred"] - z * out.loc[0, "ni_std"]
    )


def test_target_override_only_replaces_given_key(cfg, feed_a):
    problem = Problem.from_config(feed_a, cfg, target={"ni_recovery_pct": 96.0})
    assert problem.target == {"ni_recovery_pct": 96.0, "co_recovery_pct": 90.0}


def test_ratio_constraint_applies_when_configured(feed_a):
    feed_a["feed_kg"] = 150.0
    cfg = unit_config(
        {"ratio_constraints": {"acid_per_feed": {"min": 3.0, "max": 8.0}}}
    )
    problem = Problem.from_config(feed_a, cfg)  # feed_kg = 150 → 450 ~ 1200 L
    out = problem.evaluate(
        pd.DataFrame(
            {
                "acid_l": [400.0, 600.0, 1300.0],
                "temp_c": [95.0] * 3,
                "time_hr": [8.0] * 3,
            }
        )
    )
    assert out["ok_ratio_acid_per_feed"].tolist() == [False, True, False]


# ── Recipe ─────────────────────────────────────────────


def test_recipe_rejects_unknown_status():
    with pytest.raises(ValueError):
        Recipe(status="maybe", target={})


def test_recipe_json_has_schema_keys():
    d = Recipe(
        status="out_of_domain",
        target={"ni_recovery_pct": 95.0, "co_recovery_pct": 90.0},
    ).to_dict()
    assert list(d)[:3] == ["schema_version", "status", "batch_id"]
    assert d["recipe"] is None and d["prediction"] is None
