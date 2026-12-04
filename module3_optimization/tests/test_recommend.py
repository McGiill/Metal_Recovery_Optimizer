import json

import pandas as pd
import pytest

from module3_optimization import report
from module3_optimization.domain import build_domains
from module3_optimization.optimizers import GridSearch
from module3_optimization.predictors import MockAnalyticPredictor
from module3_optimization.problem import InputError, Problem
from module3_optimization.recommend import (
    feed_from_row,
    main,
    predict_at,
    recommend,
    recommend_all,
)
from module3_optimization.tests.conftest import unit_config
from module3_optimization.tests.test_domain import synthetic_train


@pytest.fixture
def cfg_nodomain():
    return unit_config({"domain": {"enabled": False}})


@pytest.fixture
def domains(cfg):
    return build_domains(cfg, synthetic_train())


# ── 상태별 결과 ────────────────────────────────────────


@pytest.mark.parametrize("chance_enabled", [True, False])
@pytest.mark.parametrize(
    "bad_column, bad_value", [("ni_pred", float("nan")), ("co_std", float("inf"))]
)
@pytest.mark.parametrize("scenario", ["mixed", "all_invalid", "fallback"])
def test_recommend_never_returns_invalid_predictions(
    cfg_nodomain, feed_a, monkeypatch, chance_enabled, bad_column, bad_value, scenario
):
    class Predictor:
        def predict(self, X):
            meets_target = scenario != "fallback"
            out = pd.DataFrame(
                {
                    "ni_pred": 96.0 if meets_target else 94.0,
                    "co_pred": 91.0 if meets_target else 89.0,
                    "ni_std": 0.25,
                    "co_std": 0.25,
                },
                index=X.index,
            )
            bad = (
                pd.Series(True, index=X.index)
                if scenario == "all_invalid"
                else X["acid_l"].eq(400)
            )
            out.loc[bad, bad_column] = bad_value
            return out

    monkeypatch.setattr(
        "module3_optimization.recommend.build_predictor", lambda cfg: Predictor()
    )
    cfg_nodomain["uncertainty"]["use_chance_constraint"] = chance_enabled
    cfg_nodomain["decision_variables"] = {
        "acid_l": {"min": 400, "max": 420, "unit": 10},
        "temp_c": {"min": 90, "max": 90, "unit": 1},
        "time_hr": {"min": 6, "max": 6, "unit": 0.5},
    }
    result = recommend(feed_a, cfg=cfg_nodomain)
    if scenario == "all_invalid":
        assert result.status == "infeasible"
        assert result.recipe is None and result.prediction is None
        assert result.shortfall is None
    else:
        assert result.status == ("ok" if scenario == "mixed" else "infeasible")
        assert result.recipe["acid_l"] == 410
        assert result.prediction["ni"]["mean"] == (
            96.0 if scenario == "mixed" else 94.0
        )
        if scenario == "fallback":
            assert result.shortfall["ni"] > 0 and result.shortfall["co"] > 0
    # JSON 응답에 NaN/Infinity 가 남으면 표준 JSON 직렬화가 실패한다.
    json.dumps(result.to_dict(), allow_nan=False)


def test_ok_recipe_meets_target_and_constraints(cfg_nodomain, feed_a):
    r = recommend(feed_a, cfg=cfg_nodomain)
    assert r.status == "ok" and r.shortfall is None
    z = cfg_nodomain["uncertainty"]["chance_z"]
    # 구간 표시는 1.645σ, 판정은 1.28σ — 판정 하한이 목표 이상
    ni = r.prediction["ni"]
    sigma = (ni["high"] - ni["mean"]) / cfg_nodomain["uncertainty"]["interval_z"]
    assert ni["mean"] - z * sigma >= 95.0 - 1e-6
    spec = cfg_nodomain["decision_variables"]
    for var in ("acid_l", "temp_c", "time_hr"):
        assert spec[var]["min"] <= r.recipe[var] <= spec[var]["max"]
    assert r.recipe["acid_per_feed"] == pytest.approx(
        r.recipe["acid_l"] / 100.0, abs=0.01
    )


def test_infeasible_returns_closest_with_shortfall(cfg_nodomain, feed_c):
    r = recommend(feed_c, cfg=cfg_nodomain)
    assert r.status == "infeasible" and r.confidence == "low"
    assert r.recipe is not None and r.shortfall["co"] > 0
    assert "블렌딩" in r.message  # 불순물 16%


def test_impossible_target_is_infeasible(cfg_nodomain, feed_a):
    # 100% 는 받을 수 있는 가장 높은 목표다 (가짜 모델의 판정값은 최대 97.5%)
    r = recommend(
        feed_a, target={"ni_recovery_pct": 100.0}, cfg=cfg_nodomain, algo="grid_coarse"
    )
    assert r.status == "infeasible"


@pytest.mark.parametrize(
    "bad", [float("nan"), None, float("inf"), -5.0, 150.0, "95", True]
)
def test_invalid_target_is_rejected(cfg_nodomain, feed_a, bad):
    """NaN · None 은 목표 제약을 조용히 끈다 (달성 불가 원료가 ok 로 나온다). 0~100 밖의 값과
    문자열은 뜻이 없다. 모두 입력 단계에서 거절한다."""
    with pytest.raises(InputError, match="목표 입력 오류"):
        recommend(feed_a, target={"co_recovery_pct": bad}, cfg=cfg_nodomain)
    with pytest.raises(InputError, match="ni_recovery_pct"):
        Problem.from_config(feed_a, cfg_nodomain, target={"ni_recovery_pct": bad})


def test_target_bounds_are_accepted(cfg_nodomain, feed_a):
    r = recommend(
        feed_a, target={"ni_recovery_pct": 0, "co_recovery_pct": 0.0}, cfg=cfg_nodomain
    )
    assert r.status == "ok" and r.target == {"ni_recovery_pct": 0, "co_recovery_pct": 0.0}


def test_invalid_target_in_config_stops_before_running(
    tmp_path, cfg_nodomain, feed_a, capsys
):
    """--ni-min nan 처럼 설정으로 들어온 목표도 같다. 일괄 실행은 배치마다 건너뛰지 않고 멈춘다."""
    cfg_nodomain["targets"]["ni_recovery_pct"] = float("nan")
    with pytest.raises(InputError, match="목표 입력 오류"):
        recommend_all(pd.DataFrame([feed_a]), cfg=cfg_nodomain)

    path = tmp_path / "feed.json"
    path.write_text(json.dumps(feed_a), encoding="utf-8")
    assert main(["--feed", str(path), "--ni-min", "nan"]) == 2
    assert "목표 입력 오류" in capsys.readouterr().err


# ── 전체 격자가 아닌 알고리즘이 해를 못 찾았을 때 ───────────


def test_search_miss_is_rechecked_with_the_full_grid(cfg_nodomain, feed_a, feed_c):
    """무작위 20회는 실행 가능 조건(격자의 1% 미만)을 못 찾는다. "못 찾았다"를 "달성 불가"로
    답하지 않고 전체 격자로 확인한다 — 결과는 Grid 와 같고, 다시 확인했다는 기록이 남는다."""
    grid = recommend(feed_a, cfg=cfg_nodomain)
    assert grid.status == "ok" and "fallback" not in grid.meta
    r = recommend(feed_a, cfg=cfg_nodomain, algo="random", budget=20, seed=0)
    assert (r.status, r.recipe, r.prediction) == (
        grid.status,
        grid.recipe,
        grid.prediction,
    )
    assert r.meta["algorithm"] == "grid"
    assert r.meta["fallback"] == {
        "from": "random",
        "to": "grid",
        "reason": "no_feasible_found",
        "n_evals": 20,
    }
    assert r.meta["n_evals"] == 20 + grid.meta["n_evals"]
    assert "전체 격자로 다시 확인" in report.format_card(r)
    assert "전체 격자로 다시 확인" not in report.format_card(grid)

    # 정말 달성 불가인 원료는 그대로 infeasible 이고, 가장 근접한 조건은 전체 격자 기준이다
    bad = recommend(feed_c, cfg=cfg_nodomain, algo="random", budget=20, seed=0)
    truth = recommend(feed_c, cfg=cfg_nodomain)
    assert bad.status == "infeasible" and bad.meta["fallback"]["from"] == "random"
    assert (bad.recipe, bad.shortfall) == (truth.recipe, truth.shortfall)


def test_search_hit_is_not_rechecked(cfg_nodomain, feed_a):
    r = recommend(feed_a, cfg=cfg_nodomain, algo="random", budget=3000, seed=0)
    assert r.status == "ok" and r.meta["algorithm"] == "random"
    assert "fallback" not in r.meta and r.meta["n_evals"] == 3000


def test_extreme_feed_is_out_of_domain(cfg, feed_a, domains):
    process, feed_dom = domains
    # 성분은 물리적으로 가능하지만 투입량이 과거(80~200 kg)와 동떨어진 원료.
    # (성분 합 > 100% 같은 불가능한 값은 validate_feed 가 InputError 로 먼저 거절한다)
    feed_a.update(feed_kg=900.0)
    r = recommend(feed_a, cfg=cfg, domain=process, feed_domain=feed_dom)
    assert r.status == "out_of_domain" and r.recipe is None and r.prediction is None


def test_domain_adds_similar_batches(cfg, feed_a, domains):
    process, feed_dom = domains
    r = recommend(
        feed_a, cfg=cfg, domain=process, feed_domain=feed_dom, algo="grid_coarse"
    )
    assert r.status in ("ok", "infeasible")
    assert r.similar_batches is not None and r.domain_distance is not None


def test_missing_feed_raises(cfg_nodomain, feed_a):
    feed_a["co_pct"] = None
    with pytest.raises(InputError):
        recommend(feed_a, cfg=cfg_nodomain)


def test_interval_is_clipped_to_100(cfg_nodomain, feed_a):
    r = recommend(feed_a, cfg=cfg_nodomain)
    assert all(0 <= v <= 100 for m in r.prediction.values() for v in m.values())


def test_deterministic(cfg_nodomain, feed_a):
    a = recommend(feed_a, cfg=cfg_nodomain, algo="grid_coarse").to_dict()
    b = recommend(feed_a, cfg=cfg_nodomain, algo="grid_coarse").to_dict()
    for d in (a, b):
        d["meta"].pop("elapsed_ms")
        d["meta"].pop("generated_at")
    assert a == b


# ── 정답 검증: 해석 모델은 단조라 최소 황산량을 이분 탐색으로 정확히 구할 수 있다 ──


def true_min_acid(problem, temp_c, time_hr, lo=400.0, hi=1500.0, tol=0.01):
    def ok(acid):
        U = pd.DataFrame({"acid_l": [acid], "temp_c": [temp_c], "time_hr": [time_hr]})
        return bool(problem.evaluate(U)["feasible"].iloc[0])

    if not ok(hi):
        return None
    if ok(lo):
        return lo
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def test_grid_matches_bisection_optimum(cfg_nodomain, feed_a):
    problem = Problem.from_config(feed_a, cfg_nodomain)
    unit = cfg_nodomain["decision_variables"]["acid_l"]["unit"]
    # 비교 대상 (T, t) 를 성긴 격자로 — 연속 최적값 중 최소가 전역 최적
    answers = [
        true_min_acid(problem, T, t) for T in range(40, 96, 5) for t in (1, 2, 4, 6, 8)
    ]
    best_true = min(a for a in answers if a is not None)
    grid_best = GridSearch().run(problem).best["acid_l"]
    assert best_true <= grid_best < best_true + unit + 1e-6


# ── 출력 ───────────────────────────────────────────────


def test_card_and_json_for_each_status(cfg, cfg_nodomain, feed_a, feed_c, domains):
    process, feed_dom = domains
    extreme = {**feed_a, "feed_kg": 900.0}
    recipes = [
        recommend(feed_a, cfg=cfg_nodomain),
        recommend(feed_c, cfg=cfg_nodomain),
        recommend(extreme, cfg=cfg, domain=process, feed_domain=feed_dom),
    ]
    titles = ["[추천 레시피]", "[목표 달성 불가]", "[추천 불가"]
    for r, title in zip(recipes, titles):
        card = report.format_card(r)
        assert card.startswith(title)
        # 가짜 모델 경고는 predictor.type=mock_analytic 일 때만 붙는다.
        # 실제 모델(real)에서는 나오지 않으므로 카드 본문만 검증한다.
        assert "배치" in card or "목표" in card
        assert json.loads(r.to_json())["status"] == r.status


def test_csv_roundtrip(tmp_path, cfg_nodomain, feed_a, feed_c):
    recipes = [
        recommend(f, cfg=cfg_nodomain, algo="grid_coarse") for f in (feed_a, feed_c)
    ]
    path = tmp_path / "out" / "recipes.csv"
    report.write_csv(recipes, path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    assert df["status"].tolist() == ["ok", "infeasible"]
    assert {"acid_l", "ni_mean", "shortfall_co", "model_version"} <= set(df.columns)


def test_feed_from_row_turns_nan_into_none(feed_a):
    row = pd.Series({**feed_a, "co_pct": float("nan"), "grade": "A"})
    feed = feed_from_row(row)
    assert feed["co_pct"] is None and feed["grade"] == "A"


# ── 실측이 아닌 성분값 경고 ─────────────────────────────


def test_feed_from_row_marks_imputed_composition(feed_a):
    """정제본의 imputed_<성분> 플래그가 켜진 열을 feed["imputed"] 에 담는다. 공정 열 플래그는 아니다."""
    flags = {
        "imputed_ni_pct": True,
        "imputed_fe_pct": "True",  # CSV 를 문자열로 읽은 경우
        "imputed_co_pct": False,
        "imputed_cu_pct": float("nan"),
        "imputed_temp_c": True,
    }
    assert feed_from_row(pd.Series({**feed_a, **flags}))["imputed"] == [
        "ni_pct",
        "fe_pct",
    ]
    assert "imputed" not in feed_from_row(pd.Series(feed_a))


def test_imputed_composition_adds_a_notice_and_keeps_the_recommendation(
    cfg_nodomain, feed_a
):
    """채운 성분값으로 추천했으면 "성분 …" 경고 1건. 추천 · 예측 · 신뢰도는 바꾸지 않는다."""
    plain = recommend(feed_a, cfg=cfg_nodomain)
    r = recommend({**feed_a, "imputed": ["fe_pct", "ni_pct"]}, cfg=cfg_nodomain)
    assert (r.status, r.recipe, r.prediction, r.confidence) == (
        plain.status,
        plain.recipe,
        plain.prediction,
        plain.confidence,
    )
    assert plain.warnings == []
    (w,) = r.warnings
    assert w.startswith("성분 Ni 함량 25% · Fe 불순물 0.8%는 실측값이 아닌")
    assert f"⚠ {w}" in report.format_card(r)
    # 모르는 열 이름 · 빈 목록은 경고를 만들지 않는다
    for imputed in ([], ["temp_c"], None):
        assert recommend({**feed_a, "imputed": imputed}, cfg=cfg_nodomain).warnings == []


def test_imputed_notice_stays_when_there_is_no_recommendation(
    cfg, cfg_nodomain, feed_a, feed_c, domains
):
    """목표 달성 불가 · 범위 밖 원료에도 "성분 …" 알림을 남긴다 — 성분을 다시 분석하면 판정이 달라질 수 있다."""
    bad = recommend({**feed_c, "imputed": ["co_pct"]}, cfg=cfg_nodomain)
    assert bad.status == "infeasible"
    (w,) = bad.warnings
    assert w.startswith("성분 Co 함량 3%는 실측값이 아닌")

    process, feed_dom = domains
    far = recommend(
        {**feed_a, "feed_kg": 900.0, "imputed": ["ni_pct"]},
        cfg=cfg,
        domain=process,
        feed_domain=feed_dom,
    )
    assert far.status == "out_of_domain" and far.recipe is None
    (w,) = far.warnings
    assert w.startswith("성분 Ni 함량 25%는 실측값이 아닌")
    assert f"⚠ {w}" in report.format_card(far)


def test_interval_z_travels_with_the_result(cfg_nodomain, feed_a):
    """prediction 의 low · high 를 만든 z 를 meta 에 싣는다. 화면 · 카드는 이 값으로 범위를 설명한다
    (σ 가 보정된 값이 아니라서 "90% 구간"이라고 적지 않는다)."""
    r = recommend(feed_a, cfg=cfg_nodomain)
    assert r.meta["interval_z"] == 1.645
    card = report.format_card(r)
    assert "(μ ± 1.645σ 범위 " in card and "90% 구간" not in card

    cfg_nodomain["uncertainty"]["interval_z"] = 2.0
    wide = recommend(feed_a, cfg=cfg_nodomain)
    assert wide.meta["interval_z"] == 2.0 and wide.recipe == r.recipe
    assert wide.prediction["co"]["low"] < r.prediction["co"]["low"]
    assert "(μ ± 2σ 범위 " in report.format_card(wide)
    assert predict_at(feed_a, r.recipe, cfg=cfg_nodomain)["meta"]["interval_z"] == 2.0


# ── 조건을 직접 넣는 예측 (명세 #8 "회수율을 예측") ─────────


def test_predict_at_reproduces_the_recommendation(cfg_nodomain, feed_a, feed_c):
    """추천과 같은 예측기 · 같은 구간을 쓴다 — 추천이 준 레시피를 넣으면 같은 값이 나온다."""
    for feed in (feed_a, feed_c):  # 추천이 나오는 원료 · 달성 불가(가장 근접한 조건) 원료
        rec = recommend(feed, cfg=cfg_nodomain)
        out = predict_at(feed, rec.recipe, cfg=cfg_nodomain)
        assert out["process"] == rec.recipe and out["prediction"] == rec.prediction
        assert out["batch_id"] == rec.batch_id
        assert out["meta"]["model_version"] == rec.meta["model_version"]
        assert out["in_training_range"] and out["warnings"] == []
        json.dumps(out, allow_nan=False)  # 표준 JSON


def test_predict_at_takes_the_condition_as_given(cfg_nodomain, feed_a):
    """조건을 고르지 않는다 — 목표에 못 미치는 약한 조건도 그대로 예측한다."""
    weak = predict_at(
        feed_a, {"acid_l": 500, "temp_c": 45, "time_hr": 1.5}, cfg=cfg_nodomain
    )
    strong = predict_at(
        feed_a, {"acid_l": "1400", "temp_c": 90, "time_hr": 7}, cfg=cfg_nodomain
    )
    assert weak["process"] == {
        "acid_l": 500,
        "temp_c": 45,
        "time_hr": 1.5,
        "acid_per_feed": 5.0,
    }
    assert weak["prediction"]["ni"]["mean"] < 95.0 < strong["prediction"]["ni"]["mean"]
    for out in (weak, strong):
        for metal in ("ni", "co"):
            p = out["prediction"][metal]
            assert 0 <= p["low"] <= p["mean"] <= p["high"] <= 100


@pytest.mark.parametrize(
    "bad",
    [
        {"acid_l": None},
        {"temp_c": float("nan")},
        {"temp_c": float("inf")},
        {"time_hr": 0},
        {"acid_l": -10},
        {"time_hr": "길게"},
    ],
)
def test_predict_at_rejects_bad_process_values(cfg_nodomain, feed_a, bad):
    process = {"acid_l": 1000, "temp_c": 80, "time_hr": 4, **bad}
    with pytest.raises(InputError, match="공정 조건 입력 오류") as exc:
        predict_at(feed_a, process, cfg=cfg_nodomain)
    assert list(bad) == (exc.value.missing or exc.value.invalid)


def test_predict_at_rejects_bad_feed(cfg_nodomain, feed_a):
    feed_a["co_pct"] = None
    with pytest.raises(InputError, match="원료 입력 오류"):
        predict_at(feed_a, {"acid_l": 1000, "temp_c": 80, "time_hr": 4}, cfg=cfg_nodomain)


def test_predict_at_flags_what_the_model_has_not_seen(cfg_nodomain, feed_a):
    """학습 범위 밖 조건도 예측은 하되 표시한다. 채운 성분값 알림은 범위 표시와 별개다."""
    process = {"acid_l": 1000, "temp_c": 95, "time_hr": 4}
    out = predict_at(feed_a, process, cfg=cfg_nodomain, predictor=_RangeAwareMock())
    assert not out["in_training_range"]
    (w,) = out["warnings"]
    assert w.startswith("온도 95 ℃는 예측 모델 학습 범위") and "검증 실험 권장" in w

    inside = predict_at(
        {**feed_a, "imputed": ["ni_pct"]},
        {**process, "temp_c": 90},
        cfg=cfg_nodomain,
        predictor=_RangeAwareMock(),
    )
    assert inside["in_training_range"]
    (w,) = inside["warnings"]
    assert w.startswith("성분 Ni 함량 25%는 실측값이 아닌")


# ── 예측 모델 학습 범위 경고 (DEVELOPMENT_PLAN 1단계) ───────


class _RangeAwareMock(MockAnalyticPredictor):
    """가짜 해석 모델 + 실제 Module 2 처럼 온도 99 백분위(94.66 ℃) 초과를 범위 밖으로 표시."""

    T_P01, T_P99 = 40.74, 94.66

    def predict(self, X):
        out = super().predict(X)
        out["range_process_ok"] = (X["temp_c"] <= self.T_P99).to_numpy()
        out["range_feed_ok"] = True
        return out

    def range_violations(self, X):
        t = float(X.iloc[0]["temp_c"])
        if t <= self.T_P99:
            return []
        return [
            {
                "kind": "process",
                "column": "temp_c",
                "value": t,
                "p01": self.T_P01,
                "p99": self.T_P99,
            }
        ]


@pytest.fixture
def range_aware(monkeypatch):
    monkeypatch.setattr(
        "module3_optimization.recommend.build_predictor", lambda cfg: _RangeAwareMock()
    )


def test_flag_mode_keeps_boundary_recipe_with_warning(
    cfg_nodomain, feed_a, range_aware
):
    cfg_nodomain["model_range"] = {"mode": "flag"}
    r = recommend(feed_a, cfg=cfg_nodomain)
    assert r.status == "ok" and r.recipe["temp_c"] == 95  # 가짜 모델의 최적은 95 ℃
    assert len(r.warnings) == 1 and "검증 실험 권장" in r.warnings[0]
    assert "94.66" in r.warnings[0]
    # 판정기 없음 → 보통, 학습 범위 밖 → 한 단계 내려 낮음
    assert r.confidence == "low"
    card = report.format_card(r)
    assert "⚠ 온도 95 ℃는 예측 모델 학습 범위" in card
    d = json.loads(r.to_json())
    assert d["schema_version"] == "1.1" and d["warnings"] == r.warnings


def test_exclude_mode_moves_recipe_inside_range(cfg_nodomain, feed_a, range_aware):
    cfg_nodomain["model_range"] = {"mode": "exclude"}
    r = recommend(feed_a, cfg=cfg_nodomain)
    assert r.status == "ok" and r.recipe["temp_c"] <= 94
    assert r.warnings == [] and r.confidence == "medium"


def test_prefer_mode_picks_in_range_recipe_when_one_exists(
    cfg_nodomain, feed_a, range_aware
):
    """prefer(config.yaml 기본): 범위 안에 목표를 지키는 조건이 있으면 exclude 와 같은 레시피."""
    assert cfg_nodomain["model_range"]["mode"] == "prefer"
    r = recommend(feed_a, cfg=cfg_nodomain)
    cfg_nodomain["model_range"] = {"mode": "exclude"}
    ex = recommend(feed_a, cfg=cfg_nodomain)
    assert r.status == "ok" and r.recipe == ex.recipe and r.recipe["temp_c"] <= 94
    assert r.warnings == [] and r.confidence == "medium"


def test_prefer_mode_falls_back_to_out_of_range_with_warning(
    cfg_nodomain, feed_a, range_aware
):
    """범위 안에 후보가 하나도 없으면 prefer 는 범위 밖 조건을 경고와 함께 내고, exclude 는 불가."""
    cfg_nodomain["decision_variables"]["temp_c"] = {
        "min": 95, "max": 95, "unit": 1, "coarse_step": 5,
    }  # fmt: skip
    r = recommend(feed_a, cfg=cfg_nodomain)
    assert r.status == "ok" and r.recipe["temp_c"] == 95
    assert len(r.warnings) == 1 and "검증 실험 권장" in r.warnings[0]
    assert r.confidence == "low"
    cfg_nodomain["model_range"] = {"mode": "exclude"}
    assert recommend(feed_a, cfg=cfg_nodomain).status == "infeasible"


def test_warnings_are_written_to_csv(tmp_path, cfg_nodomain, feed_a, range_aware):
    cfg_nodomain["model_range"] = {"mode": "flag"}
    path = tmp_path / "recipes.csv"
    report.write_csv([recommend(feed_a, cfg=cfg_nodomain, algo="grid_coarse")], path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    assert "검증 실험 권장" in df.loc[0, "warnings"]


# ── 실제 단가 기반 목표 함수 (DEVELOPMENT_PLAN 2단계) ────────


def econ_cfg(cfg_nodomain, objective="cost_min", **sections):
    """config.yaml economics 블록을 켜고, 섹션별 값만 덮어쓴다 (가짜 모델 · 판정기 없음)."""
    from module3_optimization.config import _deep_merge

    econ = {"enabled": True, "objective": objective, **sections}
    return _deep_merge(cfg_nodomain, {"economics": econ})


ZERO_BUT_ACID = {
    "neutralizer": {"price_usd_per_t": 0},
    "energy": {"elec_krw_per_kwh": 0, "gas_krw_per_mj": 0},
    "vapor": {"loss_kw_per_kpa": 0},
    "capacity": {"reactor_hour_krw": 0},
}


def test_economics_off_keeps_previous_behavior(cfg_nodomain, feed_a):
    r = recommend(feed_a, cfg=cfg_nodomain, algo="grid_coarse")
    assert r.economics is None and r.meta["objective"] == "acid_proxy"
    assert json.loads(r.to_json())["economics"] is None


def test_cost_min_with_acid_price_only_reduces_to_acid_proxy(cfg_nodomain, feed_a):
    """황산 외 단가가 0 이면 원가 ∝ 황산 L → 종전과 같은 레시피 (환원)."""
    a = recommend(feed_a, cfg=econ_cfg(cfg_nodomain, "acid_proxy"), algo="grid_coarse")
    b = recommend(
        feed_a, cfg=econ_cfg(cfg_nodomain, **ZERO_BUT_ACID), algo="grid_coarse"
    )
    assert a.recipe == b.recipe


def test_cost_min_is_cheapest_and_profit_max_most_profitable(cfg_nodomain, feed_a):
    """같은 후보 · 같은 제약에서 B안 원가 ≤ A안 원가, C안 이익 ≥ B안 이익."""
    runs = {
        obj: recommend(feed_a, cfg=econ_cfg(cfg_nodomain, obj), algo="grid_coarse")
        for obj in ("acid_proxy", "cost_min", "profit_max")
    }
    assert all(r.status == "ok" for r in runs.values())
    e = {k: r.economics for k, r in runs.items()}
    assert e["cost_min"]["total_cost"] <= e["acid_proxy"]["total_cost"]
    assert e["profit_max"]["profit"] >= e["cost_min"]["profit"]


def test_economics_breakdown_and_assumptions(cfg_nodomain, feed_a):
    r = recommend(feed_a, cfg=econ_cfg(cfg_nodomain), algo="grid_coarse")
    e = r.economics
    assert abs(sum(e["breakdown"].values()) - e["total_cost"]) <= len(e["breakdown"])
    assert e["profit"] == pytest.approx(e["metal_value"] - e["total_cost"], abs=2)
    assert e["per_tonne_feed"]["total_cost"] == pytest.approx(
        e["total_cost"] * 1000 / feed_a["feed_kg"], abs=10
    )
    assert "자체 생산" in e["assumptions"]["acid"]["price_basis"]
    json.loads(json.dumps(r.to_dict(), ensure_ascii=False, allow_nan=False))


@pytest.mark.parametrize(
    "section, low, high, lever, direction",
    [
        (
            "capacity",
            {"reactor_hour_krw": 0},
            {"reactor_hour_krw": 60000},
            "time_hr",
            -1,
        ),
        ("acid", {"price_usd_per_t": 113}, {"price_usd_per_t": 2000}, "acid_l", -1),
        ("energy", {"elec_krw_per_kwh": 50}, {"elec_krw_per_kwh": 3000}, "temp_c", -1),
    ],
)
def test_raising_a_price_does_not_increase_its_lever(
    cfg_nodomain, feed_a, section, low, high, lever, direction
):
    lo = recommend(
        feed_a, cfg=econ_cfg(cfg_nodomain, **{section: low}), algo="grid_coarse"
    )
    hi = recommend(
        feed_a, cfg=econ_cfg(cfg_nodomain, **{section: high}), algo="grid_coarse"
    )
    assert lo.status == hi.status == "ok"
    assert (hi.recipe[lever] - lo.recipe[lever]) * direction >= 0


def test_card_and_csv_show_cost(tmp_path, cfg_nodomain, feed_a):
    r = recommend(feed_a, cfg=econ_cfg(cfg_nodomain), algo="grid_coarse")
    card = report.format_card(r)
    assert "예상 원가 ₩" in card and "자체 생산" in card
    path = tmp_path / "r.csv"
    report.write_csv([r], path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    assert df.loc[0, "cost_total_krw"] == r.economics["total_cost"]
    assert df.loc[0, "objective"] == "cost_min"


def test_unknown_objective_is_rejected(cfg_nodomain, feed_a):
    with pytest.raises(ValueError):
        recommend(feed_a, cfg=econ_cfg(cfg_nodomain, "max_recovery"))


# ── 배치 원가 기준 초과 경고 (2026-12-01) ────────────────────


def test_cost_warning_is_added_above_limit_and_keeps_recipe_and_confidence(
    cfg_nodomain, feed_a
):
    """기준을 넘으면 "원가 …" 경고 1건. 레시피 · 신뢰도는 그대로다 (알리기만 한다)."""
    off = recommend(
        feed_a,
        cfg=econ_cfg(cfg_nodomain, cost_warning_krw_per_batch=None),
        algo="grid_coarse",
    )
    over = recommend(
        feed_a,
        cfg=econ_cfg(cfg_nodomain, cost_warning_krw_per_batch=1),
        algo="grid_coarse",
    )
    assert off.status == over.status == "ok" and off.warnings == []
    assert over.recipe == off.recipe and over.confidence == off.confidence
    (w,) = over.warnings
    assert w.startswith("원가 ₩") and "기준 ₩1 초과" in w and "최소 원가" in w
    assert f"₩{over.economics['total_cost']:,}" in w
    assert "⚠ 원가 ₩" in report.format_card(over)


def test_cost_warning_is_silent_at_or_below_limit(cfg_nodomain, feed_a):
    cfg = econ_cfg(cfg_nodomain, cost_warning_krw_per_batch=None)
    cost = recommend(feed_a, cfg=cfg, algo="grid_coarse").economics["total_cost"]
    cfg["economics"]["cost_warning_krw_per_batch"] = cost + 1
    assert recommend(feed_a, cfg=cfg, algo="grid_coarse").warnings == []


def test_cost_warning_says_minimum_only_for_cost_min(cfg_nodomain, feed_a):
    """이익 최대로 고른 조건은 최소 원가가 아니므로 "최소 원가"라고 쓰지 않는다."""
    r = recommend(
        feed_a,
        cfg=econ_cfg(cfg_nodomain, "profit_max", cost_warning_krw_per_batch=1),
        algo="grid_coarse",
    )
    (w,) = r.warnings
    assert w.startswith("원가 ₩") and "최소 원가" not in w


def test_cost_warning_needs_economics_and_ok_status(cfg_nodomain, feed_a, feed_c):
    # 황산 최소(economics 꺼짐): 원가를 계산하지 않으므로 기준이 있어도 경고 없음
    cfg_nodomain["economics"]["cost_warning_krw_per_batch"] = 1
    assert recommend(feed_a, cfg=cfg_nodomain, algo="grid_coarse").warnings == []
    # 목표 달성 불가: 추천이 아니므로 원가 경고를 붙이지 않는다
    r = recommend(
        feed_c,
        cfg=econ_cfg(cfg_nodomain, cost_warning_krw_per_batch=1),
        algo="grid_coarse",
    )
    assert r.status == "infeasible" and not any(
        w.startswith("원가") for w in r.warnings
    )


def test_cost_warning_names_the_candidate_set_it_is_minimal_in(
    cfg_nodomain, feed_a, range_aware
):
    """범위 안에서 고른 해는 "학습 범위 안에서" 최소. 범위 밖으로 물러난 해는 전체에서 최소."""
    cfg = econ_cfg(cfg_nodomain, cost_warning_krw_per_batch=1)
    assert cfg["model_range"]["mode"] == "prefer"
    (w,) = recommend(feed_a, cfg=cfg).warnings
    assert "(학습 범위 안에서 목표를 지키는 최소 원가)" in w

    cfg["decision_variables"]["temp_c"] = {
        "min": 95, "max": 95, "unit": 1, "coarse_step": 5,
    }  # fmt: skip
    r = recommend(feed_a, cfg=cfg)
    process, cost = r.warnings  # 학습 범위 경고가 먼저, 원가 경고가 뒤
    assert "검증 실험 권장" in process
    assert cost.startswith("원가 ₩") and "(목표를 지키는 최소 원가)" in cost
    assert r.confidence == "low"  # 범위 경고로만 한 단계 내려간다 (보통 → 낮음)


@pytest.mark.parametrize(
    "base, in_range, expected",
    [
        (dict(similar=6, has_std=True), True, "high"),
        (dict(similar=6, has_std=True), False, "medium"),
        (dict(similar=3, has_std=True), False, "low"),
        (dict(similar=None, has_std=True), False, "low"),
        (dict(similar=1, has_std=True), False, "low"),
    ],
)
def test_confidence_drops_one_level_outside_model_range(
    cfg_nodomain, base, in_range, expected
):
    from module3_optimization.recommend import grade_confidence

    got = grade_confidence(
        cfg_nodomain, "ok", base["similar"], base["has_std"], in_model_range=in_range
    )
    assert got == expected
