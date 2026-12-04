"""추천 파이프라인 + CLI.

소유자: P4  (이 파일은 P4만 수정한다)

흐름:
  1. validate_feed (결측이면 InputError — 대치하지 않는다)
  2. 원료가 학습 범위 밖 → status = out_of_domain
  3. 최적화 (기본 grid)
  4. 실행 가능 해 → 현장 단위 반올림 · 재평가 → 여전히 실행 가능한 첫 후보 → ok
     (model_range.mode = prefer 면 학습 범위 안 후보가 먼저, 없을 때만 범위 밖)
     없으면 select_closest → infeasible + shortfall
     단, 전체 격자가 아닌 알고리즘(random · bayes · ga · grid_coarse)이 해를 찾지 못했으면
     전체 격자로 한 번 확인한 뒤에 판단한다 (meta.fallback 에 기록)
  5. 예측 구간 μ ± interval_z·σ, 신뢰도 등급, 유사 배치 수,
     경고 (학습 범위 밖 · 실측이 아닌 성분값 · 배치 원가 기준 초과)
  6. Recipe 반환

    python -m module3_optimization.recommend --batch-id BP-2025-0048
    python -m module3_optimization.recommend --feed feed.json --ni-min 95 --co-min 90
    python -m module3_optimization.recommend --all --out artifacts/recipes.csv
    python -m module3_optimization.recommend --all --jobs 8      # 프로세스 8개로 나눠 실행

조건을 직접 넣어 회수율만 예측하는 것은 predict_at(feed, process) — 탐색 없이 예측만 한다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from module3_optimization import economics as E
from module3_optimization.config import config_hash, get, load_config
from module3_optimization.constraints import round_to_unit
from module3_optimization.domain import DomainChecker, build_domains
from module3_optimization.optimizers import get_optimizer, select_closest
from module3_optimization.optimizers.base import rank_feasible
from module3_optimization.predictors import Predictor, build_predictor
from module3_optimization.problem import (
    COMPOSITION_COLS,
    DECISION_VARS,
    FEED_COLS,
    STATUS_INFEASIBLE,
    STATUS_OK,
    STATUS_OUT_OF_DOMAIN,
    InputError,
    Problem,
    Recipe,
    build_feature_fn,
    validate_feed,
    validate_process,
    validate_target,
)

# 반올림 후 재검증할 상위 후보 수. Grid 는 격자가 현장 단위라 첫 후보가 그대로 통과한다.
SNAP_CANDIDATES = 50
BLEND_HINT_IMPURITY = 6.0  # 불순물 합이 이보다 크면 블렌딩 제안
# feed 의 선택 키: 실측값이 아니라 Module 1 이 등급 중앙값으로 채운 성분 열 이름 목록
# (feed_from_row 가 정제본의 imputed_<col> 플래그에서 만든다). 추천 계산에는 쓰지 않고 경고만 붙인다.
IMPUTED_KEY = "imputed"


def recommend(
    feed: dict,
    target: dict | None = None,
    algo: str = "grid",
    cfg: dict | None = None,
    domain: DomainChecker | None = None,
    feed_domain: DomainChecker | None = None,
    seed: int = 0,
    budget: int | None = None,
    predictor: Predictor | None = None,
) -> Recipe:
    """원료 하나에 대한 추천. domain · feed_domain 을 안 주면 config 에 따라 만든다.

    feed 에 "imputed" 키(실측값이 아닌 성분 열 이름 목록 — feed_from_row 가 정제본에서 만든다)가
    있으면 결과에 "성분 …" 경고를 붙인다. 추천 계산에는 쓰지 않는다.
    target 은 0~100 의 숫자여야 한다 (NaN · 범위 밖 · 문자열이면 InputError).

    predictor 를 안 주면 호출마다 모델 파일을 읽는다 (약 0.2초). 여러 건을 추천하는 쪽
    (recommend_all · API · 데모 화면)은 build_predictor(cfg) 를 한 번만 불러 넘긴다.
    """
    start = time.perf_counter()
    cfg = cfg or load_config()
    clean = validate_feed(feed)
    target_full = validate_target({**cfg["targets"], **(target or {})})

    if domain is None and feed_domain is None and get(cfg, "domain.enabled"):
        domain, feed_domain = build_domains(cfg)

    predictor = predictor or build_predictor(cfg)
    meta = {
        "objective": E.objective(cfg),
        "algorithm": algo,
        "n_evals": 0,
        "elapsed_ms": 0,
        "model_version": getattr(predictor, "name", type(predictor).__name__),
        # prediction 의 low · high 를 만든 z (μ ± z·σ). 화면이 "1.645" 를 박아 두지 않고 이 값을 쓴다
        "interval_z": get(cfg, "uncertainty.interval_z", 1.645),
        "config_hash": config_hash(cfg),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    def finish(**kwargs) -> Recipe:
        meta["elapsed_ms"] = round((time.perf_counter() - start) * 1000)
        return Recipe(
            target=target_full, batch_id=clean.get("batch_id"), meta=meta, **kwargs
        )

    # 2. 원료 자체가 범위 밖
    if feed_domain is not None:
        dist = float(feed_domain.distance(pd.DataFrame([clean]))[0])
        if dist > feed_domain.threshold:
            return finish(
                status=STATUS_OUT_OF_DOMAIN,
                domain_distance=round(dist, 3),
                message=(
                    "원료 성분이 과거 데이터와 많이 달라 예측을 신뢰할 수 없어 추천하지 않습니다 "
                    f"(거리 {dist:.2f} / 기준 {feed_domain.threshold:.2f}). "
                    "성분 재분석 또는 소규모 시험 후 데이터 추가를 권장합니다."
                ),
                # 채운 성분값 때문에 범위 밖으로 판정됐을 수 있다 — 추천이 없어도 알린다
                warnings=imputed_warnings(clean, feed.get(IMPUTED_KEY)),
            )

    # 3. 최적화
    problem = Problem(
        feed=feed,
        cfg=cfg,
        predictor=predictor,
        feature_fn=build_feature_fn(cfg),
        domain=domain,
        target=target,
    )
    result = get_optimizer(algo).run(problem, budget=budget, seed=seed)
    meta["algorithm"] = result.algorithm
    meta["n_evals"] = result.n_evals

    # 4. 실행 가능 해 → 반올림 · 재검증
    row = _snap_and_verify(problem, result.history)
    if row is None and not result.exhaustive:
        # 격자의 일부만 보는 알고리즘은 "못 찾았다"와 "없다"를 구별하지 못한다.
        # 달성 불가라고 답하기 전에 전체 격자로 한 번 확인한다 (약 0.3초).
        meta["fallback"] = {
            "from": result.algorithm,
            "to": "grid",
            "reason": "no_feasible_found",
            "n_evals": result.n_evals,
        }
        result = get_optimizer("grid").run(problem)
        meta["algorithm"] = result.algorithm
        meta["n_evals"] += result.n_evals
        row = _snap_and_verify(problem, result.history)
    if row is not None:
        status = STATUS_OK
    else:
        status = STATUS_INFEASIBLE
        row = select_closest(result.history)
        if row is None:
            return finish(
                status=STATUS_INFEASIBLE,
                message="유효한 예측과 박스 · 비율 · 적용 범위 제약을 모두 만족하는 공정 조건이 없습니다.",
            )

    # 5. 예측 구간 · 신뢰도 · 학습 범위 경고
    z = meta["interval_z"]
    x_row = _feature_row(problem, row)
    similar = None
    if domain is not None:
        similar = int(domain.similar_count(x_row)[0])
    has_std = bool(row["ni_std"] > 0 or row["co_std"] > 0)
    # 신뢰도는 학습 범위 경고로만 내린다. 원가 경고는 예측의 믿을 만함과 무관하다.
    range_warn = range_warnings(predictor, x_row)
    # 실측이 아닌 성분값 경고도 신뢰도를 바꾸지 않는다 (알리기만 한다).
    warnings = (
        range_warn
        + imputed_warnings(clean, feed.get(IMPUTED_KEY))
        + (
            cost_warnings(cfg, row, problem.model_range_mode)
            if status == STATUS_OK
            else []
        )
    )

    recipe = {var: _num(row[var]) for var in DECISION_VARS}
    recipe["acid_per_feed"] = round(float(row["acid_per_feed"]), 2)
    prediction = {
        metal: _interval(row[f"{metal}_pred"], row[f"{metal}_std"], z)
        for metal in ("ni", "co")
    }
    shortfall = None
    if status == STATUS_INFEASIBLE:
        shortfall = {
            "ni": round(float(row["shortfall_ni"]), 2),
            "co": round(float(row["shortfall_co"]), 2),
        }

    return finish(
        status=status,
        recipe=recipe,
        prediction=prediction,
        shortfall=shortfall,
        confidence=grade_confidence(
            cfg, status, similar, has_std, in_model_range=not range_warn
        ),
        similar_batches=similar,
        domain_distance=(
            round(float(row["domain_distance"]), 3)
            if "domain_distance" in row
            else None
        ),
        message=_message(status, clean, row, shortfall),
        warnings=warnings,
        economics=economics_summary(cfg, row, clean),
    )


def predict_at(
    feed: dict,
    process: dict,
    cfg: dict | None = None,
    predictor: Predictor | None = None,
) -> dict:
    """원료 + 공정 조건(황산 · 온도 · 시간) 한 건의 예상 회수율 — 명세 #8 "회수율을 예측".

    recommend() 와 달리 조건을 고르지 않는다. 넣은 조건 그대로 예측만 한다 (목표 판정 · 원가 없음).
    예측기와 구간(μ ± interval_z·σ, [0, 100] 으로 자름)은 recommend() 와 같다 — recommend() 가 준
    recipe 를 그대로 넣으면 그 결과의 prediction 과 같은 값이 나온다.

    process 에서는 acid_l · temp_c · time_hr 만 읽는다 (recipe 의 acid_per_feed 는 무시).
    탐색 범위 밖 조건도 예측하되, 예측 모델 학습 범위(1~99 백분위) 밖이면 in_training_range = False
    와 경고 문구를 붙인다. 원료 · 공정 값이 비었거나 쓸 수 없는 값이면 InputError.
    """
    cfg = cfg or load_config()
    clean = validate_feed(feed)
    condition = validate_process(process)
    predictor = predictor or build_predictor(cfg)
    problem = Problem(
        feed=feed, cfg=cfg, predictor=predictor, feature_fn=build_feature_fn(cfg)
    )
    row = problem.evaluate(pd.DataFrame([condition])).iloc[0]
    if not bool(row["ok_prediction"]):
        raise InputError(
            "입력 오류 — 예측할 수 없는 값이다. 원료 성분과 공정 조건을 확인한다."
        )

    z = get(cfg, "uncertainty.interval_z", 1.645)
    range_warn = range_warnings(predictor, _feature_row(problem, row))
    recipe = {var: _num(row[var]) for var in DECISION_VARS}
    recipe["acid_per_feed"] = round(float(row["acid_per_feed"]), 2)
    return {
        "batch_id": clean.get("batch_id"),
        "process": recipe,
        "prediction": {
            metal: _interval(row[f"{metal}_pred"], row[f"{metal}_std"], z)
            for metal in ("ni", "co")
        },
        "in_training_range": not range_warn,
        "warnings": range_warn + imputed_warnings(clean, feed.get(IMPUTED_KEY)),
        "meta": {
            "model_version": getattr(predictor, "name", type(predictor).__name__),
            "interval_z": z,
            "config_hash": config_hash(cfg),
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    }


def _snap_and_verify(problem: Problem, history: pd.DataFrame) -> pd.Series | None:
    """상위 실행 가능 후보를 현장 단위로 반올림 → 재평가 → 여전히 실행 가능한 최선.

    줄 세우는 순서는 problem.rank_keys — prefer 모드면 학습 범위 안 후보가 비용보다 먼저다.
    """
    ranked = rank_feasible(history, problem.rank_keys).head(SNAP_CANDIDATES)
    if ranked.empty:
        return None
    cols = list(DECISION_VARS)
    snapped = round_to_unit(ranked[cols], problem.variables)
    # 후보가 이미 현장 단위면(격자에서 고르는 알고리즘) 다시 평가해도 같은 값이 나온다 —
    # 예측 모델을 한 번 더 부르지 않고 첫 후보를 그대로 쓴다. σ 를 실제로 계산한 행이어야 한다.
    exact = bool(ranked["std_exact"].all()) if "std_exact" in ranked else False
    if exact and np.allclose(
        snapped.to_numpy(dtype=float),
        ranked[cols].to_numpy(dtype=float),
        rtol=0,
        atol=1e-9,
    ):
        return ranked.iloc[0]
    snapped = snapped.drop_duplicates()
    rechecked = problem.evaluate(snapped)
    survivors = rank_feasible(rechecked, problem.rank_keys)
    return None if survivors.empty else survivors.iloc[0]


def _interval(mean: float, std: float, z: float) -> dict:
    """μ ± z·σ, 회수율이므로 [0, 100] 으로 자른다."""
    clip = lambda v: round(min(max(float(v), 0.0), 100.0), 2)
    return {
        "mean": clip(mean),
        "low": clip(mean - z * std),
        "high": clip(mean + z * std),
    }


def _feature_row(problem: Problem, row: pd.Series) -> pd.DataFrame:
    U = pd.DataFrame([{var: row[var] for var in DECISION_VARS}])
    return problem.feature_fn(problem._attach_feed(U))


def grade_confidence(
    cfg: dict,
    status: str,
    similar: int | None,
    has_std: bool,
    in_model_range: bool = True,
) -> str:
    """high / medium / low. 임계값은 config.yaml confidence.

    목표 여유(margin)는 쓰지 않는다. 비용 최소해는 정의상 목표 경계 위에 있어 여유가
    항상 0 에 가깝고, 안전 여유는 이미 확률 제약(μ − 1.28σ)에 들어 있다.
    예측 모델 학습 범위 밖 조건이면 한 단계 내린다 (high → medium → low).
    """
    if status != STATUS_OK:
        return "low"
    if similar is None:  # 적용 범위 판정기 없음 → 근거 부족
        level = "medium"
    elif has_std and similar >= get(cfg, "confidence.high_similar", 5):
        level = "high"
    elif similar >= get(cfg, "confidence.medium_similar", 2):
        level = "medium"
    else:
        level = "low"
    if not in_model_range:
        level = {"high": "medium", "medium": "low", "low": "low"}[level]
    return level


ECON_BREAKDOWN = {  # 출력 키 → economics.py 열
    "acid": "c_acid",
    "neutralization": "c_neut",
    "heating": "c_heat",
    "holding": "c_hold",
    "vapor": "c_vapor",
    "reactor_time": "c_capacity",
    "carbon": "c_carbon",
}


def economics_summary(cfg: dict, row: pd.Series, feed: dict) -> dict | None:
    """추천 조건 1건의 원가 내역 (원 / 배치, 원료 1 t당 환산). economics 가 꺼져 있으면 None.

    단가 가정과 근거(황산: 영풍 자체 생산 → 기회비용)를 함께 담아, 결과를 보는 쪽이
    "어떤 단가로 계산했는가"를 알 수 있게 한다.
    """
    if not E.enabled(cfg) or "c_total" not in row:
        return None
    per_t = 1000.0 / float(feed["feed_kg"])
    return {
        "objective": E.objective(cfg),
        "currency": "KRW",
        "total_cost": round(float(row["c_total"])),
        "breakdown": {k: round(float(row[c])) for k, c in ECON_BREAKDOWN.items()},
        "metal_value": round(float(row["revenue"])),
        "profit": round(float(row["profit"])),
        "per_tonne_feed": {
            "total_cost": round(float(row["c_total"]) * per_t),
            "metal_value": round(float(row["revenue"]) * per_t),
        },
        "acid_kg": round(float(row["acid_kg"]), 1),
        "energy_kwh": round(float(row["energy_kwh"]), 1),
        "assumptions": E.assumptions(cfg),
    }


# 경고 문구용 이름 · 단위
RANGE_LABELS = {
    "acid_l": ("황산", " L"),
    "temp_c": ("온도", " ℃"),
    "time_hr": ("시간", " hr"),
    # 원료 경고 문구가 "원료 …" 로 시작하므로 "원료" 를 겹쳐 쓰지 않는다
    "feed_kg": ("투입량", " kg"),
    "ni_pct": ("Ni 함량", "%"),
    "co_pct": ("Co 함량", "%"),
    "li_pct": ("Li 함량", "%"),
    "mn_pct": ("Mn 함량", "%"),
    "cu_pct": ("Cu 불순물", "%"),
    "fe_pct": ("Fe 불순물", "%"),
    "al_pct": ("Al 불순물", "%"),
}


def range_warnings(predictor, x_row: pd.DataFrame) -> list[str]:
    """추천 조건이 예측 모델 학습 범위(1~99 백분위) 밖이면 경고 문구 목록.

    공정 조건은 "검증 실험 권장", 원료는 "예측 신뢰도 낮음". 범위 정보가 없는 예측기는 [].
    """
    violations = getattr(predictor, "range_violations", None)
    if violations is None:
        return []

    def fmt(v: float) -> str:
        return f"{round(v, 2):g}"

    out = []
    for v in violations(x_row):
        name, unit = RANGE_LABELS.get(v["column"], (v["column"], ""))
        span = f"{fmt(v['p01'])} ~ {fmt(v['p99'])}{unit}"
        if v["kind"] == "process":
            out.append(
                f"{name} {fmt(v['value'])}{unit}는 예측 모델 학습 범위({span}) 밖 — 검증 실험 권장"
            )
        else:
            out.append(
                f"원료 {name} {fmt(v['value'])}{unit}는 예측 모델 학습 범위({span}) 밖 — 예측 신뢰도 낮음"
            )
    return out


def imputed_warnings(feed: dict, imputed) -> list[str]:
    """실측값이 아닌(결측을 등급 중앙값으로 채운) 성분으로 추천했으면 경고 문구 1건.

    imputed 는 성분 열 이름 목록 (feed 의 "imputed" 키). 추천과 신뢰도는 바꾸지 않는다 —
    "이 추천은 추정한 성분값에 기대고 있다"를 알리는 표시다.
    문구는 "성분"으로 시작한다 (화면이 첫 단어로 경고 종류를 가른다 — Recipe.warnings).
    """
    if isinstance(imputed, str):
        imputed = [imputed]
    if not isinstance(imputed, (list, tuple, set, frozenset)):
        return []  # 키가 없거나(None) 목록이 아닌 값
    cols = [c for c in COMPOSITION_COLS if c in imputed]
    if not cols:
        return []
    parts = []
    for col in cols:
        name, unit = RANGE_LABELS[col]
        parts.append(f"{name} {round(float(feed[col]), 2):g}{unit}")
    listed = " · ".join(parts)
    return [
        f"성분 {listed}는 실측값이 아닌 등급 중앙값(결측 대치) — 성분 분석 후 재확인 권장"
    ]


def cost_warnings(cfg: dict, row: pd.Series, range_mode: str = "flag") -> list[str]:
    """배치 원가가 기준(economics.cost_warning_krw_per_batch)을 넘으면 경고 문구 1건.

    추천은 바꾸지 않는다 — "목표를 지키려면 이만큼 든다"를 알리는 표시다. 원가를 계산하지
    않았거나(economics 꺼짐) 기준이 null · 0 이면 [].
    문구는 "원가"로 시작한다 (화면이 첫 단어로 경고 종류를 가른다 — Recipe.warnings).
    """
    limit = get(cfg, "economics.cost_warning_krw_per_batch")
    if not E.enabled(cfg) or not limit or "c_total" not in row:
        return []
    cost, limit = float(row["c_total"]), float(limit)
    if cost <= limit:
        return []
    text = f"원가 ₩{cost:,.0f} — 기준 ₩{limit:,.0f} 초과"
    if E.objective(cfg) == "cost_min":
        # prefer · exclude 로 범위 안에서 고른 해는 "범위 안 후보 중" 최소다 (범위 밖에 더 싼
        # 후보가 있을 수 있다). 그 밖에는 목표를 지키는 모든 후보 중 최소다.
        in_range_pick = range_mode != "flag" and bool(row.get("range_process_ok", True))
        scope = "학습 범위 안에서 " if in_range_pick else ""
        text += f" ({scope}목표를 지키는 최소 원가)"
    return [text]


def _message(status: str, feed: dict, row: pd.Series, shortfall: dict | None) -> str:
    if status == STATUS_OK:
        return "목표 달성 가능 (확률 제약 기준)."
    impurity = feed["cu_pct"] + feed["fe_pct"] + feed["al_pct"]
    text = (
        f"허용 범위 안에서는 목표 달성이 어렵습니다. 가장 근접한 조건의 예상 회수율은 "
        f"Ni {row['ni_pred']:.1f}% / Co {row['co_pred']:.1f}% 입니다 "
        f"(부족분 Ni {shortfall['ni']:.1f}%p, Co {shortfall['co']:.1f}%p, 확률 제약 기준)."
    )
    if impurity > BLEND_HINT_IMPURITY:
        text += f" 불순물 합 {impurity:.1f}% — 저불순물 원료와의 블렌딩을 검토하세요."
    return text


def _num(value) -> float | int:
    value = float(value)
    return int(value) if value.is_integer() else round(value, 3)


# ── 배치 ID · 일괄 ─────────────────────────────────────


def feed_from_row(row: pd.Series) -> dict:
    """정제본 한 행 → recommend() 가 받는 원료 dict.

    행에 imputed_<성분> 플래그가 켜져 있으면(Module 1 이 결측을 등급 중앙값으로 채운 값)
    그 열 이름을 "imputed" 키에 담는다 — recommend() 가 경고를 붙인다.
    """
    feed = {col: row[col] for col in FEED_COLS}
    for key in ("batch_id", "grade"):
        if key in row and pd.notna(row[key]):
            feed[key] = row[key]
    feed = {
        k: (None if (not isinstance(v, str) and pd.isna(v)) else v)
        for k, v in feed.items()
    }
    imputed = [c for c in COMPOSITION_COLS if _flag_on(row.get(f"imputed_{c}"))]
    if imputed:
        feed[IMPUTED_KEY] = imputed
    return feed


def _flag_on(value) -> bool:
    """imputed_ 플래그 값이 참인가. CSV 를 어떻게 읽었느냐에 따라 bool · 0/1 · 문자열로 온다."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "1.0")
    return bool(value)


class _BatchRunner:
    """일괄 추천용: 설정 · 예측기 · 판정기를 한 번만 만들고 원료를 하나씩 받는다."""

    def __init__(self, cfg: dict, algo: str, kwargs: dict):
        self.cfg, self.algo, self.kwargs = cfg, algo, kwargs
        self.predictor = build_predictor(cfg)
        self.domain = self.feed_domain = None
        if get(cfg, "domain.enabled"):
            self.domain, self.feed_domain = build_domains(cfg)

    def __call__(self, feed: dict) -> Recipe | str:
        """Recipe, 입력 오류면 오류 문구."""
        try:
            return recommend(
                feed,
                cfg=self.cfg,
                algo=self.algo,
                domain=self.domain,
                feed_domain=self.feed_domain,
                predictor=self.predictor,
                **self.kwargs,
            )
        except InputError as exc:
            return str(exc)


_WORKER: _BatchRunner | None = None


def _worker_init(cfg: dict, algo: str, kwargs: dict, threads: int) -> None:
    # 프로세스마다 CPU 수만큼 스레드를 띄우면(RandomForest n_jobs=-1) 서로 밀어낸다
    os.environ["LOKY_MAX_CPU_COUNT"] = str(threads)
    global _WORKER
    _WORKER = _BatchRunner(cfg, algo, kwargs)


def _worker_run(feed: dict) -> Recipe | str:
    return _WORKER(feed)


def recommend_all(
    data: pd.DataFrame,
    cfg: dict | None = None,
    algo: str = "grid",
    jobs: int = 1,
    **kwargs,
) -> tuple[list[Recipe], list[tuple[str, str]]]:
    """여러 배치 일괄 추천. 예측기 · 판정기는 한 번만 만든다. (recipes, [(batch_id, 오류)]) 반환.

    jobs > 1 이면 배치를 프로세스 여러 개에 나눠 돌린다. 결과와 순서는 jobs = 1 과 같다.
    """
    cfg = cfg or load_config()
    # 목표가 잘못됐으면 배치마다 같은 오류로 건너뛰지 않고 시작하기 전에 멈춘다 (InputError)
    validate_target({**cfg["targets"], **(kwargs.get("target") or {})})
    ids = [str(row.get("batch_id")) for _, row in data.iterrows()]
    feeds = [feed_from_row(row) for _, row in data.iterrows()]
    jobs = max(1, min(int(jobs or 1), len(feeds)))
    if jobs > 1:
        threads = max(1, (os.cpu_count() or 1) // jobs)
        with ProcessPoolExecutor(
            max_workers=jobs,
            initializer=_worker_init,
            initargs=(cfg, algo, kwargs, threads),
        ) as pool:
            results = list(pool.map(_worker_run, feeds, chunksize=4))
    else:
        runner = _BatchRunner(cfg, algo, kwargs)
        results = [runner(feed) for feed in feeds]
    recipes = [r for r in results if isinstance(r, Recipe)]
    errors = [(i, r) for i, r in zip(ids, results) if not isinstance(r, Recipe)]
    return recipes, errors


def load_batches(cfg: dict) -> pd.DataFrame:
    """--all / --batch-id 가 읽을 배치 데이터.

    기본은 Module 1 정제본(data.path)이다. 정제본은 원료 성분을 등급별 중앙값으로
    대치하고 공정 변수는 NaN 으로 남기므로, 공정 결측만 거절하게 된다(Module 2 정책 C 와 동일).
    data.source = raw_minimal 로 두면 종전처럼 원본 최소 정리본을 읽는다(성분 결측도 거절).
    """
    source = get(cfg, "data.source", "processed")
    if source == "raw_minimal":
        from module3_optimization.analysis.load_raw import load_minimal

        return load_minimal()
    if source != "processed":
        raise ValueError(f"알 수 없는 data.source: {source}")
    path = get(cfg, "data.path", "data/processed/batches.csv")
    frame = pd.read_csv(path)
    missing = set(FEED_COLS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} 에 원료 컬럼이 없다: {sorted(missing)}")
    return frame


def main(argv: list[str] | None = None) -> int:
    from module3_optimization import report

    parser = argparse.ArgumentParser(description="Module 3 — 최적 공정 레시피 추천")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--feed", help="원료 성분 JSON 파일")
    src.add_argument("--batch-id", help="원본 데이터의 배치 ID")
    src.add_argument("--all", action="store_true", help="원본 데이터 전체 배치")
    parser.add_argument("--algo", default="grid")
    parser.add_argument("--ni-min", type=float)
    parser.add_argument("--co-min", type=float)
    parser.add_argument("--json", action="store_true", help="카드 대신 JSON 출력")
    parser.add_argument("--out", help="--all 결과 CSV 경로")
    parser.add_argument(
        "--no-domain", action="store_true", help="적용 범위 필터 끄기 (비교용)"
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="--all 을 나눠 돌릴 프로세스 수 (기본 1)"
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.no_domain:
        cfg["domain"]["enabled"] = False
    target = {}
    if args.ni_min is not None:
        target["ni_recovery_pct"] = args.ni_min
    if args.co_min is not None:
        target["co_recovery_pct"] = args.co_min
    if target:
        cfg["targets"] = {**cfg["targets"], **target}

    if args.all or args.batch_id:
        data = load_batches(cfg)
        if args.batch_id:
            data = data[data["batch_id"] == args.batch_id]
            if data.empty:
                print(f"배치 ID 없음: {args.batch_id}", file=sys.stderr)
                return 2

    try:
        if args.all:
            recipes, errors = recommend_all(
                data, cfg=cfg, algo=args.algo, jobs=args.jobs
            )
            out = args.out or "artifacts/recipes.csv"
            report.write_csv(recipes, out)
            counts = pd.Series([r.status for r in recipes]).value_counts().to_dict()
            print(
                f"{len(recipes)}건 저장 → {out}  {counts}  (입력 결측으로 건너뜀 {len(errors)}건)"
            )
            return 0
        if args.batch_id:
            feed = feed_from_row(data.iloc[0])
        else:
            with open(args.feed, encoding="utf-8") as f:
                feed = json.load(f)
        recipe = recommend(feed, cfg=cfg, algo=args.algo)
    except InputError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(recipe.to_json() if args.json else report.format_card(recipe))
    return 0


if __name__ == "__main__":
    sys.exit(main())
