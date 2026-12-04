"""5단계 근거 표(analysis/evidence.py)가 세는 방법대로 세는지.

420건 실행은 여기서 하지 않는다 — 손으로 답을 낼 수 있는 작은 표와 가짜 해석 모델로 본다.
"""

import json
from math import erf, sqrt

import numpy as np
import pandas as pd
import pytest

from module3_optimization.analysis import evidence as EV
from module3_optimization.domain import DomainChecker
from module3_optimization.predictors import MockAnalyticPredictor
from module3_optimization.problem import DECISION_VARS, FEED_COLS
from module3_optimization.recommend import recommend_all
from module3_optimization.tests.conftest import FEED_A, FEED_C, unit_config

# ── Markdown ────────────────────────────────────────────────


def test_md_table_formats_numbers_and_marks_missing():
    frame = pd.DataFrame({"name": ["a", "b"], "cost": [1234.5, np.nan], "skip": [1, 2]})
    text = EV.md_table(
        frame,
        {"name": ("이름", ""), "cost": ("원가", "{:,.0f}"), "none": ("없는 열", "")},
    )
    lines = text.splitlines()
    assert lines[0] == "| 이름 | 원가 |"  # 표에 없는 열은 건너뛴다
    assert lines[1] == "| :--- | ---: |"  # 숫자 열만 오른쪽 정렬
    assert lines[2] == "| a | 1,234 |"
    assert lines[3] == "| b | – |"


def test_status_text_orders_known_statuses_and_keeps_unknown():
    assert (
        EV._status_text({"infeasible": 381, "ok": 39}) == "추천 39건 · 달성 불가 381건"
    )
    assert EV._status_text({"ok": 1, "weird": 2}) == "추천 1건 · weird 2건"
    assert EV._status_text({}) == "결과 없음"


def test_report_writes_sections_in_order(tmp_path):
    rep = EV.Report("제목", ["머리말"])
    rep.section("1. 절", "문단")
    rep.table(pd.DataFrame({"x": [1]}), {"x": ("값", "{:d}")})
    rep.figure("a.png", "그림 설명")
    rep.write(tmp_path / "sub" / "out.md")
    text = (tmp_path / "sub" / "out.md").read_text(encoding="utf-8")
    assert text.startswith("# 제목\n\n머리말\n\n## 1. 절\n\n문단\n")
    assert "| 값 |\n| ---: |\n| 1 |" in text
    assert text.endswith("![그림 설명](a.png)\n")


# ── 추천 결과 → 표 ──────────────────────────────────────────


def _batches() -> pd.DataFrame:
    """달성 가능한 A급 3건 (불순물을 조금씩 키움) + 달성 불가 C급 1건 + 원료량이 빠진 1건."""
    rows = []
    for i, extra in enumerate((0.0, 0.3, 0.6)):
        feed = dict(FEED_A, batch_id=f"A-{i}", grade="A")
        feed["cu_pct"] += extra
        rows.append(feed)
    rows.append(dict(FEED_C, batch_id="C-0", grade="C"))
    rows.append(dict(FEED_A, batch_id="A-missing", grade="A", feed_kg=np.nan))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def econ_cfg():
    return unit_config(
        {
            "domain": {"enabled": False},
            "economics": {"enabled": True, "objective": "cost_min"},
        }
    )


@pytest.fixture(scope="module")
def frame(econ_cfg):
    data = _batches()
    recipes, errors = recommend_all(data, cfg=econ_cfg, algo="grid_coarse")
    rows = [r.to_dict() for r in recipes]
    rows += [
        {"batch_id": bid, "status": "input_error", "message": msg}
        for bid, msg in errors
    ]
    return EV.flatten(rows, data)


def test_flatten_gives_one_row_per_batch(frame):
    assert frame["batch_id"].tolist() == ["A-0", "A-1", "A-2", "C-0", "A-missing"]
    assert frame["status"].tolist() == ["ok", "ok", "ok", "infeasible", "input_error"]
    assert set(EV.RECIPE_COLUMNS) <= set(frame.columns)
    ok = frame[frame["status"] == "ok"]
    assert (
        ok[["acid_l", "temp_c", "time_hr", "ni_mean", "co_low", "cost", "profit"]]
        .notna()
        .all()
        .all()
    )
    # 달성 불가는 가장 근접한 조건과 부족분을 싣는다
    bad = frame[frame["status"] == "infeasible"].iloc[0]
    assert pd.notna(bad["acid_l"]) and max(bad["shortfall_ni"], bad["shortfall_co"]) > 0
    assert frame["impurity_total"].iloc[0] == pytest.approx(3.0)
    assert frame["grade"].tolist() == ["A", "A", "A", "C", "A"]
    # 입력이 빠진 배치는 레시피가 없다
    assert (
        frame[frame["status"] == "input_error"][list(DECISION_VARS)].isna().all().all()
    )


def test_flatten_does_not_count_the_imputed_notice_as_a_range_warning():
    """"성분 …"(실측이 아닌 성분값 알림)은 학습 범위 밖 경고가 아니다 — 어느 쪽에도 세지 않는다."""
    row = {
        "batch_id": "A-0",
        "status": "ok",
        "warnings": [
            "온도 95 ℃는 예측 모델 학습 범위(40.74 ~ 94.66 ℃) 밖 — 검증 실험 권장",
            "원료 Ni 함량 31%는 예측 모델 학습 범위(9 ~ 30%) 밖 — 예측 신뢰도 낮음",
            "성분 Ni 함량 31%는 실측값이 아닌 등급 중앙값(결측 대치) — 성분 분석 후 재확인 권장",
            "원가 ₩500,000 — 기준 ₩400,000 초과",
        ],
    }
    out = EV.flatten([row], pd.DataFrame([dict(FEED_A, batch_id="A-0", grade="A")]))
    assert out[["warn_process", "warn_feed", "warn_cost"]].iloc[0].tolist() == [1, 1, 1]


def test_evaluate_points_reproduces_the_recommendation_economics(frame, econ_cfg):
    points = EV.evaluate_points(frame, econ_cfg, MockAnalyticPredictor())
    assert list(points.index) == [0, 1, 2, 3]  # 레시피가 없는 행은 빠진다
    ok = frame.loc[[0, 1, 2]]
    # 추천 카드의 원가 · 이익은 원 단위로 반올림한 값이다
    assert np.allclose(points.loc[[0, 1, 2], "c_total"], ok["cost"], atol=1.0)
    assert np.allclose(points.loc[[0, 1, 2], "profit"], ok["profit"], atol=1.0)
    assert np.allclose(points.loc[[0, 1, 2], "ni_pred"], ok["ni_mean"], atol=0.01)
    feed_ni_kg = FEED_A["feed_kg"] * FEED_A["ni_pct"] / 100
    assert points.loc[0, "ni_kg"] == pytest.approx(
        feed_ni_kg * points.loc[0, "ni_pred"] / 100
    )


def test_grade_table_counts_statuses_per_grade(frame):
    table = EV.grade_table({"default": frame}).set_index("grade")
    assert table.loc["A", ["n", "ok", "infeasible", "input_error"]].tolist() == [
        4,
        3,
        0,
        1,
    ]
    assert table.loc["A", "ok_rate"] == pytest.approx(0.75)
    assert table.loc["C", ["n", "ok", "infeasible"]].tolist() == [1, 0, 1]
    assert EV.grade_table({"other": frame}).empty  # 요청한 변형이 없으면 빈 표


def test_trend_table_uses_only_recommended_batches(frame):
    table = EV.trend_table({"default": frame}).set_index("column")
    assert (table["n"] == 3).all()
    # 가짜 모델에서는 불순물이 많을수록 원료당 황산이 늘어난다 (단조)
    assert table.loc["acid_per_feed", "spearman_r"] == pytest.approx(1.0)


def test_trend_table_skips_constant_columns():
    ok = pd.DataFrame(
        {
            "status": "ok",
            "impurity_total": [1.0, 2.0, 3.0, 4.0],
            "acid_per_feed": [8.0, 9.0, 10.0, 11.0],
            "acid_l": [900.0, 800.0, 700.0, 600.0],
            "temp_c": 90.0,  # 값이 하나뿐이면 상관을 내지 않는다
            "time_hr": [5.0, 5.0, 6.0, 6.0],
            "cost": [1.0, 2.0, 3.0, 4.0],
        }
    )
    table = EV.trend_table({"default": ok}, names=("default",)).set_index("column")
    assert table.loc["acid_per_feed", "pearson_r"] == pytest.approx(1.0)
    assert table.loc["acid_l", "pearson_r"] == pytest.approx(-1.0)
    assert np.isnan(table.loc["temp_c", "pearson_r"])


def test_totals_table_sums_with_one_price_list(frame, econ_cfg):
    predictor = MockAnalyticPredictor()
    table = EV.totals_table({"cost_min": frame, "default": frame}, econ_cfg, predictor)
    assert set(table["variant"]) == {"cost_min", "default"}
    one = table[table["variant"] == "cost_min"].set_index(["scope", "group"])
    assert one.loc[("ok", "전체"), "n"] == 3
    assert (
        one.loc[("all", "전체"), "n"] == 4
    )  # 달성 불가의 가장 근접한 조건 포함, 입력 결측 제외
    assert one.loc[("all", "A급"), "n"] + one.loc[("all", "C급"), "n"] == 4
    points = EV.evaluate_points(frame, econ_cfg, predictor)
    assert one.loc[("ok", "전체"), "cost_sum"] == pytest.approx(
        points.loc[[0, 1, 2], "c_total"].sum()
    )
    assert one.loc[("all", "전체"), "profit_sum"] == pytest.approx(
        points["profit"].sum()
    )
    assert one.loc[("ok", "전체"), "profit_sum"] == pytest.approx(
        one.loc[("ok", "전체"), "value_sum"] - one.loc[("ok", "전체"), "cost_sum"]
    )


# ── 5-1 ─────────────────────────────────────────────────────


def test_filters_table_reads_the_target_probability_from_the_interval(frame, econ_cfg):
    table = EV.filters_table({"default": frame}, econ_cfg, domain=None)
    row = table.set_index("variant").loc["default"]
    assert row["n_ok"] == 3
    assert "out_of_domain" not in table  # 판정기가 없으면 거리 열을 만들지 않는다
    # 추천은 μ − zσ ≥ 목표를 지키므로 금속별 달성 확률은 Φ(z) 이상이다
    z = float(econ_cfg["uncertainty"]["chance_z"])
    floor = 0.5 * (1 + erf(z / sqrt(2)))
    assert row["p_target_min"] >= floor - 1e-3
    assert 0.0 <= row["share_time_max"] <= 1.0


def test_filters_table_counts_recipes_outside_the_domain():
    rng = np.random.default_rng(0)
    train = pd.DataFrame(
        {
            "acid_l": rng.normal(1000, 50, 60),
            "temp_c": rng.normal(80, 3, 60),
            "time_hr": rng.normal(6, 0.4, 60),
        }
    )
    domain = DomainChecker().fit(
        train, ["acid_l", "temp_c", "time_hr"], k=5, percentile=85
    )
    ok = pd.DataFrame(
        {
            "status": "ok",
            "acid_l": [1000.0, 1500.0],  # 둘째는 과거 배치에서 멀다
            "temp_c": [80.0, 95.0],
            "time_hr": [6.0, 8.0],
            "ni_mean": 97.0, "ni_low": 95.0, "co_mean": 92.0, "co_low": 90.0,
            "warn_process": [0, 2],
            "cost": [200_000.0, 260_000.0],
        }
    )  # fmt: skip
    cfg = unit_config()
    row = EV.filters_table({"nodomain": ok}, cfg, domain).iloc[0]
    assert (
        row["n_ok"],
        row["out_of_domain"],
        row["zero_similar"],
        row["out_of_range"],
    ) == (2, 1, 1, 1)
    assert row["share_time_max"] == pytest.approx(0.5)
    groups = EV.filter_distances({"default": ok.head(1), "nodomain": ok}, domain)
    assert (
        len(groups["history"]) == 60
        and len(groups["default"]) == 1
        and len(groups["nodomain"]) == 2
    )
    assert groups["nodomain"][1] > domain.threshold >= groups["nodomain"][0]


# ── 5-3 ─────────────────────────────────────────────────────


def _step(ok_ids, cost):
    ids = [f"B-{i}" for i in range(8)]
    return pd.DataFrame(
        {
            "batch_id": ids,
            "status": ["ok" if b in ok_ids else "infeasible" for b in ids],
            "cost": cost, "profit": 1000.0 - cost, "acid_l": 1000.0, "temp_c": 90.0, "time_hr": 5.0,
        }
    )  # fmt: skip


def test_sensitivity_compares_the_same_feeds_across_targets():
    ids = [f"B-{i}" for i in range(8)]
    frames = {
        "t93": _step(set(ids), 100.0),
        "t94": _step(set(ids[:6]), 110.0),
        "default": _step(set(ids[:5]), 120.0),
        "t96": _step(set(ids[:2]), 130.0),  # 공통 원료가 5건 아래로 떨어진다
        "t97": _step(set(), 140.0),
    }
    table = EV.sensitivity_table(frames, min_common=5).set_index("variant")
    assert table["n_ok"].tolist() == [8, 6, 5, 2, 0]
    assert table.loc[["t93", "t94", "default"], "n_common"].tolist() == [5, 5, 5]
    assert table.loc[["t93", "t94", "default"], "cost_median"].tolist() == [
        100.0,
        110.0,
        120.0,
    ]
    assert table.loc[["t96", "t97"], "cost_median"].isna().all()
    assert table.loc["default", ["ni_target", "co_target"]].tolist() == [95.0, 90.0]
    assert table.loc["t93", "ni_target"] == 93.0


# ── 5-6 ─────────────────────────────────────────────────────


def _oof() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "batch_id": ["a", "b", "c", "d"],
            "ni_actual": [96.0, 96.0, 90.0, 94.0],
            "co_actual": [91.0, 91.0, 85.0, 91.0],
            "ni_pred": [99.0, 96.0, 96.0, 91.0],
            "co_pred": [94.0, 91.0, 91.0, 86.0],
            "ni_std": 2.0,
            "co_std": 2.0,
        }
    )


def test_judgment_table_counts_passes_and_hits():
    table = EV.judgment_table(_oof(), z=1.0, targets=((95.0, 90.0),)).set_index("rule")
    # 실제 달성 a · b. μ ≥ 목표: a · b · c 통과 (c 는 헛통과). μ − σ ≥ 목표: a 만 통과
    assert table.loc["mean", ["actual", "passed", "hit"]].tolist() == [2, 3, 2]
    assert table.loc["mean", "precision"] == pytest.approx(2 / 3)
    assert table.loc["mean", "recall"] == pytest.approx(1.0)
    assert table.loc["chance", ["passed", "hit"]].tolist() == [1, 1]
    assert table.loc["chance", "precision"] == pytest.approx(1.0)
    assert table.loc["chance", "recall"] == pytest.approx(0.5)


def test_judgment_table_leaves_ratios_empty_when_nothing_passes():
    table = EV.judgment_table(_oof(), z=1.0, targets=((99.5, 99.0),))
    assert table["passed"].tolist() == [0, 0] and table["actual"].tolist() == [0, 0]
    assert table["precision"].isna().all() and table["recall"].isna().all()


def test_coverage_table_is_the_share_at_or_above_the_judged_value():
    table = EV.coverage_table(_oof(), z=1.0).set_index("metal")
    # 판정값 = μ − σ → Ni: 97 · 94 · 94 · 89, 실제 96 · 96 · 90 · 94 → b · d 만 이상
    assert table.loc["Ni", "covered"] == pytest.approx(0.5)
    assert table.loc["Co", "covered"] == pytest.approx(0.5)
    assert table.loc["Ni · Co 모두", "covered"] == pytest.approx(0.5)
    assert table.loc["Ni", "mae"] == pytest.approx((3 + 0 + 6 + 3) / 4)
    assert table.loc["Ni", "sigma_mean"] == pytest.approx(2.0)


def test_confidence_table_grades_by_neighbours_other_than_itself():
    # 한 덩어리 8건 + 멀리 떨어진 2건
    train = pd.DataFrame(
        {
            "batch_id": [f"n-{i}" for i in range(8)] + ["far-0", "far-1"],
            "acid_l": [1000.0 + i for i in range(8)] + [400.0, 1500.0],
            "temp_c": [80.0 + 0.1 * i for i in range(8)] + [45.0, 95.0],
            "time_hr": [6.0] * 8 + [2.0, 8.0],
        }
    )
    domain = DomainChecker().fit(
        train, ["acid_l", "temp_c", "time_hr"], k=3, percentile=85
    )
    oof = pd.DataFrame(
        {
            "batch_id": train["batch_id"],
            "ni_actual": 95.0, "co_actual": 90.0,
            "ni_pred": [95.5] * 8 + [99.0, 91.0],
            "co_pred": [90.5] * 8 + [94.0, 86.0],
            "ni_std": 2.0, "co_std": 2.0,
        }
    )  # fmt: skip
    cfg = unit_config()
    table, stats = EV.confidence_table(oof, cfg, domain, train, z=1.28)
    table = table.set_index("level")
    assert table["n"].sum() == 10 and stats["n"] == 10
    assert (
        table.loc["high", "n"] == 8 and table.loc["low", "n"] == 2
    )  # 외딴 2건은 이웃이 자기뿐
    assert table.loc["high", "mae_ni"] == pytest.approx(0.5)
    assert table.loc["low", "mae_ni"] == pytest.approx(4.0)
    assert stats["spearman_distance_error"] > 0.5
    with pytest.raises(ValueError):
        EV.confidence_table(oof, cfg, domain, train.head(5), z=1.28)


def test_backtest_needs_a_refittable_model(econ_cfg):
    """가짜 모델처럼 다시 학습할 수 없는 예측기면 빈 표를 돌려준다 (실행은 이 절을 건너뛴다)."""
    predictor = MockAnalyticPredictor()
    assert EV._final_model(predictor) is None
    assert EV.backtest_table(
        econ_cfg, _batches(), _batches(), predictor, pd.DataFrame()
    ).empty


def test_refit_and_oof_use_only_the_other_batches():
    """실제 Module 2 모델: 배치를 뺀 데이터로 다시 학습하고, 보지 않은 배치만 예측한다."""
    pytest.importorskip("module2_prediction")
    from module2_prediction import config as C2
    from module2_prediction.data import load_module1
    from module2_prediction.model import RecoveryModel

    if not C2.M1_BATCHES.exists():
        pytest.skip("Module 1 출력 없음")
    history = load_module1().head(120)
    final = RecoveryModel("ridge", "C", "F4").fit(history, history[C2.TARGETS])
    final.residual_rmse_ = [2.0, 2.3]
    final.fit_uncertainty(history, history[C2.TARGETS], models=("ridge",))

    part = history.iloc[10:]
    model = EV.refit(final, part)
    assert model.residual_rmse_ == [2.0, 2.3] and model.ensemble_names_ == ("ridge",)
    full = history[history["process_complete"].astype(bool)].head(5)
    assert not np.allclose(
        model.predict(full), final.predict(full)
    )  # 학습 자료가 다르다

    oof = EV.oof_frame(final, history, k=3)
    assert oof["batch_id"].is_unique
    assert set(oof["batch_id"]) == set(
        history.loc[history["process_complete"].astype(bool), "batch_id"]
    )
    assert sorted(oof["fold"].unique()) == [0, 1, 2]
    assert (
        oof[["ni_std", "co_std"]].to_numpy() >= 2.0 - 1e-9
    ).all()  # σ 하한 = 잔차 RMSE


# ── 저장해 둔 420건 결과 ────────────────────────────────────


def test_run_variant_reuses_saved_results_until_refreshed(tmp_path, monkeypatch):
    calls = []

    def fake_recommend_all(data, cfg=None, jobs=1, **kwargs):
        calls.append(jobs)
        return [], [(str(b), "입력 결측") for b in data["batch_id"]]

    monkeypatch.setattr(EV, "recommend_all", fake_recommend_all)
    data = _batches()
    first = EV.run_variant("t93", data, jobs=2, out_dir=tmp_path)
    assert [r["status"] for r in first] == ["input_error"] * len(data)
    assert EV.run_variant("t93", data, out_dir=tmp_path) == first and len(calls) == 1
    EV.run_variant("t93", data, out_dir=tmp_path, refresh=True)
    assert len(calls) == 2
    # 설정이 달라졌으면(저장된 표식이 다르면) 다시 계산한다
    path = tmp_path / "recipes_t93.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["stamp"]["config_hash"] = "다른 설정"
    path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    EV.run_variant("t93", data, out_dir=tmp_path)
    assert len(calls) == 3
    # out_dir=None 이면 저장하지 않는다
    EV.run_variant("t94", data, out_dir=None)
    assert not (tmp_path / "recipes_t94.json").exists()


def test_variants_only_change_what_their_name_says():
    from module3_optimization.config import load_config

    base = load_config()
    assert (
        EV.VARIANTS["default"] in ({}, None)
        or load_config(overrides=EV.VARIANTS["default"]) == base
    )
    assert load_config(overrides=EV.VARIANTS["nodomain"])["domain"]["enabled"] is False
    for name, shift in (("t93", -2), ("t94", -1), ("t96", 1), ("t97", 2)):
        targets = load_config(overrides=EV.VARIANTS[name])["targets"]
        assert targets["ni_recovery_pct"] == base["targets"]["ni_recovery_pct"] + shift
        assert targets["co_recovery_pct"] == base["targets"]["co_recovery_pct"] + shift
    assert set(EV.FILTER_ROWS) | set(EV.TARGET_STEPS) | set(EV.OBJECTIVE_ROWS) <= set(
        EV.VARIANTS
    )


def test_pick_batch_prefers_a_real_success_that_is_still_recommended(frame, econ_cfg):
    history = pd.DataFrame(
        {
            "batch_id": ["A-0", "A-1", "C-0"],
            "ni_recovery_pct": [90.0, 96.0, 97.0],
            "co_recovery_pct": [85.0, 91.0, 92.0],
        }
    )
    assert (
        EV.pick_batch({"default": frame}, history, econ_cfg) == "A-1"
    )  # C-0 은 지금 추천이 안 나온다
    assert EV.pick_batch({"default": frame}, None, econ_cfg) == "A-0"
    none = frame.assign(status="infeasible")
    assert EV.pick_batch({"default": none}, history, econ_cfg) is None


def test_feed_columns_cover_what_the_tables_need():
    assert {"cu_pct", "fe_pct", "al_pct", "feed_kg", "ni_pct", "co_pct"} <= set(
        FEED_COLS
    )
