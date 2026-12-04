"""통합 테스트 — Module 1 정제본 + Module 2 학습 모델로 실제 파이프라인이 동작하는가.

단위 테스트(가짜 해석 모델)와 달리 정확한 정답값은 모른다. 대신 실제 모델에서도
반드시 지켜져야 할 성질을 확인한다.

필요한 파일 (둘 다 .gitignore, 각자 생성):
    python -m module1_preprocessing.cleaning   → data/processed/batches.csv
    python -m module2_prediction.train         → artifacts/recovery_model.joblib
없으면 이 파일의 테스트는 skip 된다. 저장소 루트에서 실행한다.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from module3_optimization.config import get, load_config
from module3_optimization.domain import build_domains
from module3_optimization.predictors import (
    PRED_COLS,
    RecoveryModelAdapter,
    build_predictor,
)
from module3_optimization.problem import DECISION_VARS, InputError, Problem
from module3_optimization.recommend import (
    load_batches,
    predict_at,
    recommend,
    recommend_all,
)
from module3_optimization.tests.conftest import FEED_A, FEED_C

REAL_CFG = load_config()  # config.yaml 그대로 (predictor.type: real)
MODEL_PATH = Path(get(REAL_CFG, "predictor.path", ""))
DATA_PATH = Path(get(REAL_CFG, "domain.path", ""))

pytestmark = pytest.mark.skipif(
    get(REAL_CFG, "predictor.type") != "real"
    or not MODEL_PATH.is_file()
    or not DATA_PATH.is_file(),
    reason=f"실제 모델/정제본 없음 ({MODEL_PATH}, {DATA_PATH}) — module1 cleaning, module2 train 먼저 실행",
)

ALGO = "grid_coarse"  # 4,140점. 전체 격자(9.3만)는 건당 1초 이상 걸려 통합 테스트에는 성긴 격자를 쓴다


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def domains(cfg):
    return build_domains(cfg)


def _strict_json(recipe) -> dict:
    """P5 가 받을 JSON 이 표준 JSON 인지 (NaN · inf 금지)."""
    return json.loads(json.dumps(recipe.to_dict(), ensure_ascii=False, allow_nan=False))


def test_predict_at_reproduces_the_recommended_prediction(cfg, domains):
    """조건을 직접 넣는 예측(명세 #8)은 추천과 같은 예측기 · 구간을 쓴다 — 추천 레시피를 넣으면 같은 값."""
    process, feed_dom = domains
    predictor = build_predictor(cfg)
    for feed in (FEED_A, FEED_C):
        r = recommend(
            dict(feed),
            cfg=cfg,
            algo=ALGO,
            domain=process,
            feed_domain=feed_dom,
            predictor=predictor,
        )
        if r.recipe is None:  # 원료가 적용 범위 밖이면 추천 조건이 없다
            continue
        out = predict_at(dict(feed), r.recipe, cfg=cfg, predictor=predictor)
        assert out["process"] == r.recipe and out["prediction"] == r.prediction
        json.loads(json.dumps(out, ensure_ascii=False, allow_nan=False))


def test_real_predictor_loads_and_predicts(cfg):
    predictor = build_predictor(cfg)
    assert isinstance(predictor, RecoveryModelAdapter) and predictor.has_std
    U = pd.DataFrame(
        {
            "acid_l": [600.0, 1000.0, 1400.0],
            "temp_c": [60.0, 80.0, 95.0],
            "time_hr": [2.0, 5.0, 7.0],
        }
    )
    pred = predictor.predict(
        U.assign(**{k: v for k, v in FEED_A.items() if k != "batch_id"})
    )
    assert list(pred.index) == list(U.index)
    assert np.isfinite(pred[PRED_COLS].to_numpy(dtype=float)).all()
    # 실제 모델은 학습 범위표가 있으므로 범위 판정 열(선택 열)도 돌려준다. 95 ℃ > p99 94.66 ℃
    assert pred["range_process_ok"].tolist() == [True, True, False]
    assert (pred[["ni_std", "co_std"]] > 0).all().all()  # 행별 불확실성이 실제로 온다


@pytest.mark.parametrize("feed", [FEED_A, FEED_C], ids=["A급", "C급"])
def test_real_recipe_satisfies_every_constraint(cfg, domains, feed):
    process, feed_dom = domains
    r = recommend(dict(feed), cfg=cfg, algo=ALGO, domain=process, feed_domain=feed_dom)
    assert r.status in ("ok", "infeasible", "out_of_domain")
    _strict_json(r)
    if r.recipe is None:
        return

    # 추천 조건을 같은 문제로 다시 채점해 제약을 직접 확인한다
    problem = Problem(
        feed=dict(feed), cfg=cfg, predictor=build_predictor(cfg), domain=process
    )
    row = problem.evaluate(
        pd.DataFrame([{v: r.recipe[v] for v in DECISION_VARS}])
    ).iloc[0]
    assert row["ok_prediction"]
    assert row["hard_ok"]  # 범위 · 비율 · 적용 범위는 ok 든 infeasible 이든 지킨다
    if r.status == "ok":
        assert row["feasible"]
        assert row["ni_judged"] >= cfg["targets"]["ni_recovery_pct"] - 1e-9
        assert row["co_judged"] >= cfg["targets"]["co_recovery_pct"] - 1e-9
    else:
        assert r.shortfall is not None

    for var, spec in cfg["decision_variables"].items():  # 현장 단위 위의 값
        steps = (r.recipe[var] - spec["min"]) / spec["unit"]
        assert np.isclose(steps, round(steps))


def test_real_rejects_typo_feed(cfg, domains):
    process, feed_dom = domains
    with pytest.raises(InputError):
        recommend(
            {**FEED_A, "cu_pct": -0.1},
            cfg=cfg,
            algo=ALGO,
            domain=process,
            feed_domain=feed_dom,
        )


def test_real_extreme_feed_is_out_of_domain(cfg, domains):
    process, feed_dom = domains
    r = recommend(
        {**FEED_A, "feed_kg": 900.0},
        cfg=cfg,
        algo=ALGO,
        domain=process,
        feed_domain=feed_dom,
    )
    assert r.status == "out_of_domain" and r.recipe is None
    _strict_json(r)


def test_real_batches_run_end_to_end(cfg):
    data = load_batches(cfg).head(5)
    recipes, errors = recommend_all(data, cfg=cfg, algo=ALGO)
    assert not errors and len(recipes) == len(data)
    for r in recipes:
        _strict_json(r)
        if r.prediction is not None:
            assert all(
                np.isfinite(v) for m in r.prediction.values() for v in m.values()
            )


def test_real_cost_based_objectives_keep_constraints_and_order(cfg, domains):
    """실제 모델 · 실제 단가 가정: B안 원가 ≤ A안 원가, C안 이익 ≥ B안 이익, 제약은 모두 만족."""
    from module3_optimization.config import _deep_merge

    process, feed_dom = domains
    runs = {}
    for obj in ("acid_proxy", "cost_min", "profit_max"):
        c = _deep_merge(cfg, {"economics": {"enabled": True, "objective": obj}})
        runs[obj] = recommend(
            dict(FEED_A), cfg=c, algo=ALGO, domain=process, feed_domain=feed_dom
        )
        r = runs[obj]
        _strict_json(r)
        if r.recipe is None:
            pytest.skip("추천 조건 없음")
        problem = Problem(
            feed=dict(FEED_A), cfg=c, predictor=build_predictor(c), domain=process
        )
        row = problem.evaluate(
            pd.DataFrame([{v: r.recipe[v] for v in DECISION_VARS}])
        ).iloc[0]
        assert row["hard_ok"]
        if r.status == "ok":
            assert row["feasible"]
    if all(r.status == "ok" for r in runs.values()):
        e = {k: r.economics for k, r in runs.items()}
        assert e["cost_min"]["total_cost"] <= e["acid_proxy"]["total_cost"]
        assert e["profit_max"]["profit"] >= e["cost_min"]["profit"]


def _outside_process_range(cfg, recipe: dict) -> list[str]:
    rng = build_predictor(cfg).feature_range
    return [
        c
        for c in ("acid_l", "temp_c", "time_hr")
        if not rng.loc[c, "p01"] <= recipe[c] <= rng.loc[c, "p99"]
    ]


@pytest.mark.parametrize("mode", ["flag", "prefer"])
def test_real_range_warnings_match_recipe_and_lower_confidence(cfg, domains, mode):
    """학습 범위 밖 공정 조건이면 그 수만큼 경고가 붙고, 범위 경고가 있으면 신뢰도는 high 가 아니다."""
    process, feed_dom = domains
    cfg_mode = {**cfg, "model_range": {"mode": mode}}
    r = recommend(
        dict(FEED_A), cfg=cfg_mode, algo=ALGO, domain=process, feed_domain=feed_dom
    )
    if r.recipe is None:
        pytest.skip("추천 조건 없음")
    outside = _outside_process_range(cfg, r.recipe)
    process_warnings = [w for w in r.warnings if "검증 실험 권장" in w]
    assert len(process_warnings) == len(outside)
    # 원가 경고("원가 …")는 예측의 믿을 만함과 무관하므로 신뢰도를 내리지 않는다
    if any(not w.startswith("원가") for w in r.warnings):
        assert r.confidence != "high"
    _strict_json(r)


@pytest.mark.parametrize("feed", [FEED_A, FEED_C], ids=["A급", "C급"])
def test_real_prefer_mode_is_exclude_when_possible_else_flag(cfg, domains, feed):
    """prefer(기본): 범위 안에서 목표를 지키는 조건이 있으면 exclude 와, 없으면 flag 와 같은 결과."""
    process, feed_dom = domains
    assert get(cfg, "model_range.mode") == "prefer"
    runs = {
        mode: recommend(
            dict(feed),
            cfg={**cfg, "model_range": {"mode": mode}},
            algo=ALGO,
            domain=process,
            feed_domain=feed_dom,
        )
        for mode in ("prefer", "exclude", "flag")
    }
    expected = runs["exclude"] if runs["exclude"].status == "ok" else runs["flag"]
    got = runs["prefer"]
    assert (got.status, got.recipe, got.warnings) == (
        expected.status,
        expected.recipe,
        expected.warnings,
    )
    if got.recipe is not None:  # 기본 추천 기준은 이익 최대 — 원가 내역이 함께 온다
        assert got.meta["objective"] == "profit_max" and got.economics is not None


def test_real_exclude_mode_keeps_process_inside_model_range(cfg, domains):
    process, feed_dom = domains
    cfg_ex = {**cfg, "model_range": {"mode": "exclude"}}
    r = recommend(
        dict(FEED_A), cfg=cfg_ex, algo=ALGO, domain=process, feed_domain=feed_dom
    )
    if r.recipe is None:
        pytest.skip("추천 조건 없음")
    assert _outside_process_range(cfg, r.recipe) == []
    assert not any("검증 실험 권장" in w for w in r.warnings)
