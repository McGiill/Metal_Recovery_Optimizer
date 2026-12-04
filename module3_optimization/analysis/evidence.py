"""5단계 — 현장 적용성 근거 (DEVELOPMENT_PLAN 5-1 ~ 5-7) 와 7단계 결과 모음.

소유자: P4  (이 파일은 P4만 수정한다)

질문: "추천 레시피가 이론상 값이 아니라 현장에서 쓸 수 있는 값인가."
안전장치(적용 범위 판정 · 확률 제약 · 학습 범위 우선)를 켰을 때와 껐을 때를 420건으로 비교하고,
과거에 실제로 목표를 달성한 배치로 추천을 되짚어 본다. 결과가 불리하게 나와도 그대로 적는다.

    python -m module3_optimization.analysis.evidence --jobs 8
    python -m module3_optimization.analysis.evidence --only filters,contour
    python -m module3_optimization.analysis.evidence --refresh        # 420건 결과를 다시 계산

항목 (--only 에 쓰는 이름)
    filters      5-1  안전장치 켬 / 끔 비교
    contour      5-2  황산 × 온도 평면의 목표 달성 영역과 추천 조건
    sensitivity  5-3  목표를 1 %p 올리고 내릴 때
    trend        5-4  불순물이 많을수록 더 센 조건을 추천하는가
    grade        5-5  등급별 달성률
    backtest     5-6  실제 목표 달성 배치로 되짚기 + 판정 · 신뢰도 등급 검증
    totals       5-7  420건 총 회수량 · 총원가 (목표 함수 A · B · C)
    algorithms   7-1  알고리즘 비교 (compare.py 결과를 읽는다)
    pareto       7-2  다목적 최적화 · 파레토 프론티어

산출
    docs/figures/p4_*.png          그림
    docs/figures/p4_evidence.md    표 · 수치 (자동 생성 — 직접 고치지 않는다)
    artifacts/m3_evidence/         변형별 420건 결과 · 표 CSV (다음 실행 때 재사용)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from module3_optimization import economics as E
from module3_optimization.config import config_hash, get, load_config
from module3_optimization.domain import DomainChecker, build_domains, load_training_data
from module3_optimization.optimizers.base import axis_values
from module3_optimization.predictors import RecoveryModelAdapter, build_predictor
from module3_optimization.problem import (
    DECISION_VARS,
    FEED_COLS,
    Problem,
    build_feature_fn,
)
from module3_optimization.recommend import (
    feed_from_row,
    load_batches,
    recommend,
    recommend_all,
)

FIG_DIR = Path("docs/figures")
OUT_DIR = Path("artifacts/m3_evidence")
COMPARE_DIR = Path("artifacts/m3_compare")
NI, CO = "ni_recovery_pct", "co_recovery_pct"
SECTIONS = (
    "filters",
    "contour",
    "sensitivity",
    "trend",
    "grade",
    "backtest",
    "totals",
    "algorithms",
    "pareto",
)

# 이름 → config.yaml 에 덮어쓸 값. default 는 config.yaml 그대로다.
VARIANTS: dict[str, dict] = {
    "default": {},
    "cost_min": {"economics": {"objective": "cost_min"}},
    "acid_proxy": {"economics": {"enabled": False}},
    "flag": {"model_range": {"mode": "flag"}},
    "exclude": {"model_range": {"mode": "exclude"}},
    "nodomain": {"domain": {"enabled": False}},
    "nochance": {"uncertainty": {"use_chance_constraint": False}},
    "t93": {"targets": {NI: 93.0, CO: 88.0}},
    "t94": {"targets": {NI: 94.0, CO: 89.0}},
    "t96": {"targets": {NI: 96.0, CO: 91.0}},
    "t97": {"targets": {NI: 97.0, CO: 92.0}},
}
FILTER_ROWS = {
    "default": "기본 (모두 켬)",
    "nodomain": "적용 범위 판정 끔",
    "nochance": "확률 제약 끔 (μ ≥ 목표)",
    "flag": "학습 범위: 표시만 (flag)",
    "exclude": "학습 범위: 제외 (exclude)",
}
TARGET_STEPS = ("t93", "t94", "default", "t96", "t97")
OBJECTIVE_ROWS = {
    "acid_proxy": "A안 · 황산 최소",
    "cost_min": "B안 · 원가 최소",
    "default": "C안 · 이익 최대 (기본)",
}
RECIPE_COLUMNS = [
    "batch_id", "status", *DECISION_VARS, "acid_per_feed",
    "ni_mean", "ni_low", "ni_high", "co_mean", "co_low", "co_high",
    "shortfall_ni", "shortfall_co", "confidence", "similar_batches", "domain_distance",
    "warn_process", "warn_feed", "warn_cost", "cost", "value", "profit",
]  # fmt: skip


# ── 420건 결과 (변형별) ─────────────────────────────────────


def _stamp(cfg: dict) -> dict:
    """저장해 둔 결과가 지금 설정 · 모델 · 데이터로 만든 것인지 가릴 값."""

    def sig(path) -> list | None:
        p = Path(path) if path else None
        if p is None or not p.exists():
            return None
        return [p.stat().st_size, int(p.stat().st_mtime)]

    return {
        "config_hash": config_hash(cfg),
        "model": sig(get(cfg, "predictor.path")),
        "data": sig(get(cfg, "data.path")),
        "domain": sig(get(cfg, "domain.path")),
    }


def run_variant(
    name: str,
    data: pd.DataFrame,
    jobs: int = 1,
    out_dir: str | Path | None = OUT_DIR,
    refresh: bool = False,
) -> list[dict]:
    """설정 변형 하나로 전체 배치를 추천한 결과 (Recipe.to_dict 목록 + 입력 오류 행).

    out_dir 에 저장해 두고, 설정 · 모델 파일 · 데이터 파일이 그대로면 다시 계산하지 않는다.
    코드를 바꾼 뒤에는 refresh=True 로 부른다.
    """
    cfg = load_config(overrides=VARIANTS[name])
    stamp = _stamp(cfg)
    path = Path(out_dir) / f"recipes_{name}.json" if out_dir is not None else None
    if path is not None and path.exists() and not refresh:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("stamp") == stamp:
            return saved["rows"]
    recipes, errors = recommend_all(data, cfg=cfg, jobs=jobs)
    rows = [r.to_dict() for r in recipes]
    rows += [
        {"batch_id": bid, "status": "input_error", "message": msg}
        for bid, msg in errors
    ]
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"stamp": stamp, "rows": rows}, ensure_ascii=False),
            encoding="utf-8",
        )
    return rows


def flatten(rows: list[dict], data: pd.DataFrame) -> pd.DataFrame:
    """추천 결과 → 한 배치 = 한 행. 원료 성분 · 등급 · 불순물 합을 붙인다."""
    out = []
    for r in rows:
        row = {"batch_id": r.get("batch_id"), "status": r["status"]}
        row.update(r.get("recipe") or {})
        for metal, stats in (r.get("prediction") or {}).items():
            row.update({f"{metal}_{k}": v for k, v in stats.items()})
        for metal, value in (r.get("shortfall") or {}).items():
            row[f"shortfall_{metal}"] = value
        for key in ("confidence", "similar_batches", "domain_distance"):
            row[key] = r.get(key)
        # 경고는 첫 단어로 종류를 가른다 (Recipe.warnings)
        warns = r.get("warnings") or []
        row["warn_feed"] = sum(w.startswith("원료") for w in warns)
        row["warn_cost"] = sum(w.startswith("원가") for w in warns)
        # "성분 …"(실측이 아닌 성분값 알림)은 학습 범위 경고가 아니다 — 세지 않는다
        notices = sum(w.startswith("성분") for w in warns)
        row["warn_process"] = len(warns) - row["warn_feed"] - row["warn_cost"] - notices
        econ = r.get("economics")
        if econ:
            row.update(
                cost=econ["total_cost"],
                value=econ["metal_value"],
                profit=econ["profit"],
            )
        out.append(row)
    frame = pd.DataFrame(out).reindex(columns=RECIPE_COLUMNS)
    keep = [c for c in ("batch_id", "grade", *FEED_COLS) if c in data]
    frame = frame.merge(data[keep], on="batch_id", how="left")
    frame["impurity_total"] = frame[["cu_pct", "fe_pct", "al_pct"]].sum(
        axis=1, min_count=3
    )
    return frame


def evaluate_points(points: pd.DataFrame, cfg: dict, predictor) -> pd.DataFrame:
    """(원료 + 공정 조건) 행마다 예측 · σ · 원가 · 금속 가치 · 회수량 — cfg 의 단가로 계산한다.

    목표 함수가 다른 추천끼리 같은 단가로 견주려고 쓴다 (황산 최소 추천에는 원가 내역이 없다).
    공정 조건이 없는 행은 뺀다. index 는 points 와 같다.
    """
    has = points.dropna(subset=[*DECISION_VARS, *FEED_COLS])
    cols = [c for c in ("grade", *FEED_COLS, *DECISION_VARS) if c in has]
    X = has[cols].astype({c: float for c in (*FEED_COLS, *DECISION_VARS)})
    if X.empty:
        return pd.DataFrame(index=X.index)
    pred = predictor.predict(build_feature_fn(cfg)(X)).set_axis(X.index)
    rows = []
    for idx in X.index:
        x, p = X.loc[idx], pred.loc[idx]
        one = pd.DataFrame(
            [
                {
                    **{v: x[v] for v in DECISION_VARS},
                    "ni_pred": p["ni_pred"],
                    "co_pred": p["co_pred"],
                }
            ]
        )
        econ = E.evaluate(one, {c: x[c] for c in FEED_COLS}, cfg).iloc[0]
        rows.append(
            {
                "ni_pred": p["ni_pred"],
                "co_pred": p["co_pred"],
                "ni_std": p["ni_std"],
                "co_std": p["co_std"],
                "c_total": econ["c_total"],
                "revenue": econ["revenue"],
                "profit": econ["profit"],
                "ni_kg": x["feed_kg"]
                * x["ni_pct"]
                / 100
                * np.clip(p["ni_pred"], 0, 100)
                / 100,
                "co_kg": x["feed_kg"]
                * x["co_pct"]
                / 100
                * np.clip(p["co_pred"], 0, 100)
                / 100,
            }
        )
    return pd.DataFrame(rows, index=X.index)


def _ok(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["status"] == "ok"]


def _spearman(a: pd.Series, b: pd.Series) -> float:
    """순위 상관. 3건 미만이거나 한쪽 값이 하나뿐이면 NaN."""
    if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(a.corr(b, method="spearman"))


def _normal_cdf(z) -> np.ndarray:
    from math import erf, sqrt

    return np.array(
        [0.5 * (1.0 + erf(v / sqrt(2.0))) for v in np.asarray(z, dtype=float)]
    )


# ── 5-1 안전장치 켬 / 끔 ────────────────────────────────────


def filters_table(
    frames: dict[str, pd.DataFrame], cfg: dict, domain: DomainChecker | None
) -> pd.DataFrame:
    """변형별로 추천(ok)이 어디에 놓이는가.

    out_of_domain   추천 조건이 적용 범위 밖(과거 배치와의 거리 > 기준)인 건수
    zero_similar    기준 반경 안에 과거 배치가 하나도 없는 건수
    out_of_range    공정 조건이 예측 모델 학습 범위(1 ~ 99 %) 밖이라 경고가 붙은 건수
    p_target        모델이 본 목표 달성 확률 = min(P(Ni ≥ 목표), P(Co ≥ 목표)) 의 중앙값
                    (예측 오차를 정규분포로 본 값. 두 금속을 함께 지킬 확률은 이보다 크지 않다)
    """
    z_show = float(get(cfg, "uncertainty.interval_z", 1.645))
    t_ni, t_co = float(cfg["targets"][NI]), float(cfg["targets"][CO])
    rows = []
    for name, label in FILTER_ROWS.items():
        if name not in frames:
            continue
        ok = _ok(frames[name])
        row = {"variant": name, "label": label, "n_ok": len(ok)}
        if len(ok) and domain is not None:
            row["out_of_domain"] = int(
                (domain.distance(ok[domain.cols]) > domain.threshold).sum()
            )
            row["zero_similar"] = int(
                (domain.similar_count(ok[domain.cols]) == 0).sum()
            )
        if len(ok):
            sigma_ni = ((ok["ni_mean"] - ok["ni_low"]) / z_show).clip(lower=1e-9)
            sigma_co = ((ok["co_mean"] - ok["co_low"]) / z_show).clip(lower=1e-9)
            p = np.minimum(
                _normal_cdf((ok["ni_mean"] - t_ni) / sigma_ni),
                _normal_cdf((ok["co_mean"] - t_co) / sigma_co),
            )
            vars_ = cfg["decision_variables"]
            row.update(
                out_of_range=int((ok["warn_process"] > 0).sum()),
                share_time_max=float((ok["time_hr"] >= vars_["time_hr"]["max"]).mean()),
                share_temp_max=float((ok["temp_c"] >= vars_["temp_c"]["max"]).mean()),
                acid_mean=float(ok["acid_l"].mean()),
                temp_mean=float(ok["temp_c"].mean()),
                time_mean=float(ok["time_hr"].mean()),
                cost_mean=float(ok["cost"].mean()),
                p_target_median=float(np.median(p)),
                p_target_min=float(np.min(p)),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def filter_distances(
    frames: dict[str, pd.DataFrame], domain: DomainChecker
) -> dict[str, np.ndarray]:
    """그림용: 과거 배치끼리의 거리와, 판정을 켰을 때 · 껐을 때 추천 조건의 거리."""
    out = {"history": np.asarray(domain.train_distance_, dtype=float)}
    for name in ("default", "nodomain"):
        ok = _ok(frames[name])
        out[name] = domain.distance(ok[domain.cols]) if len(ok) else np.array([])
    return out


# ── 5-2 등고선 ──────────────────────────────────────────────


def contour_slice(
    feed: dict, cfg: dict, predictor, domain: DomainChecker | None, time_hr: float
) -> pd.DataFrame:
    """반응 시간을 고정하고 황산 × 온도 평면 전체를 평가한다 (σ 는 모든 점에서 계산).

    margin = min(Ni 판정값 − 목표, Co 판정값 − 목표). 0 이상이면 목표를 지킨다.
    """
    v = cfg["decision_variables"]
    acid = axis_values(v["acid_l"], v["acid_l"]["unit"])
    temp = axis_values(v["temp_c"], v["temp_c"]["unit"])
    U = pd.DataFrame(
        [(a, t, float(time_hr)) for t in temp for a in acid],
        columns=list(DECISION_VARS),
    )
    problem = Problem(
        feed=feed,
        cfg=cfg,
        predictor=predictor,
        feature_fn=build_feature_fn(cfg),
        domain=domain,
    )
    out = problem.evaluate(U)
    out["margin"] = np.minimum(
        out["ni_judged"] - problem.target[NI], out["co_judged"] - problem.target[CO]
    )
    return out


# ── 5-3 목표 민감도 ─────────────────────────────────────────


def sensitivity_table(
    frames: dict[str, pd.DataFrame], min_common: int = 5
) -> pd.DataFrame:
    """목표 단계별 추천 가능 건수와, 같은 원료에서 본 원가 · 이익 · 레시피의 변화.

    목표가 높아지면 추천 가능한 원료가 줄어 평균을 그대로 견줄 수 없다. 그래서 낮은 목표부터
    올라가며 "지금까지 모든 단계에서 추천이 나온 원료"가 min_common 건 이상 남는 단계까지만
    같은 원료(공통 원료)로 중앙값을 낸다.
    """
    steps = [s for s in TARGET_STEPS if s in frames]
    ok_ids = {s: set(_ok(frames[s])["batch_id"]) for s in steps}
    common: set | None = None
    used = []
    for s in steps:
        nxt = ok_ids[s] if common is None else common & ok_ids[s]
        if len(nxt) < min_common:
            break
        common, used = nxt, [*used, s]
    rows = []
    for s in steps:
        target = load_config(overrides=VARIANTS[s])["targets"]
        frame = frames[s]
        row = {
            "variant": s,
            "ni_target": float(target[NI]),
            "co_target": float(target[CO]),
            "n": int((frame["status"] != "input_error").sum()),
            "n_ok": len(ok_ids[s]),
        }
        if s in used and common:
            same = frame[frame["batch_id"].isin(common)]
            row.update(
                n_common=len(same),
                cost_median=float(same["cost"].median()),
                profit_median=float(same["profit"].median()),
                acid_median=float(same["acid_l"].median()),
                temp_median=float(same["temp_c"].median()),
                time_median=float(same["time_hr"].median()),
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ── 5-4 불순물 경향 ─────────────────────────────────────────


def trend_table(
    frames: dict[str, pd.DataFrame], names=("default", "t93")
) -> pd.DataFrame:
    """불순물 합(Cu + Fe + Al)과 추천 조건의 상관. 화학 상식: 불순물이 많으면 더 센 조건."""
    rows = []
    for name in names:
        if name not in frames:
            continue
        ok = _ok(frames[name])
        for col in ("acid_per_feed", "acid_l", "temp_c", "time_hr", "cost"):
            pair = ok[["impurity_total", col]].dropna()
            enough = len(pair) >= 3 and pair[col].nunique() > 1
            rows.append(
                {
                    "variant": name,
                    "column": col,
                    "n": len(pair),
                    "pearson_r": float(pair["impurity_total"].corr(pair[col]))
                    if enough
                    else np.nan,
                    "spearman_r": float(
                        pair["impurity_total"].corr(pair[col], method="spearman")
                    )
                    if enough
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


# ── 5-5 등급별 달성률 ───────────────────────────────────────


def grade_table(
    frames: dict[str, pd.DataFrame], names=("default", "t93")
) -> pd.DataFrame:
    rows = []
    for name in names:
        if name not in frames:
            continue
        frame = frames[name]
        for grade, g in frame.groupby("grade", sort=True):
            counts = g["status"].value_counts()
            n = int(len(g))
            rows.append(
                {
                    "variant": name,
                    "grade": grade,
                    "n": n,
                    "ok": int(counts.get("ok", 0)),
                    "infeasible": int(counts.get("infeasible", 0)),
                    "out_of_domain": int(counts.get("out_of_domain", 0)),
                    "input_error": int(counts.get("input_error", 0)),
                    "ok_rate": float(counts.get("ok", 0) / n) if n else np.nan,
                    "impurity_median": float(g["impurity_total"].median()),
                }
            )
    return pd.DataFrame(rows)


# ── 5-7 420건 총계 ──────────────────────────────────────────


def totals_table(frames: dict[str, pd.DataFrame], cfg: dict, predictor) -> pd.DataFrame:
    """목표 함수 A · B · C 로 추천한 레시피대로 돌렸다고 볼 때의 합계 (같은 단가 cfg 로 계산).

    scope = ok      추천이 나온 배치만
    scope = all     추천 + 달성 불가 배치의 "가장 근접한 조건"까지 (등급별 소계 포함)
    """
    rows = []
    for name, label in OBJECTIVE_ROWS.items():
        if name not in frames:
            continue
        frame = frames[name]
        points = evaluate_points(frame, cfg, predictor)
        # 추천 결과에 이미 있는 이익(profit) 대신 같은 단가로 다시 계산한 값을 쓴다
        base = frame.loc[points.index].drop(columns=points.columns, errors="ignore")
        joined = base.join(points)
        scopes = [
            ("ok", "전체", joined[joined["status"] == "ok"]),
            ("all", "전체", joined),
        ]
        scopes += [
            ("all", f"{g}급", sub) for g, sub in joined.groupby("grade", sort=True)
        ]
        for scope, group, sub in scopes:
            if sub.empty:
                continue
            rows.append(
                {
                    "variant": name,
                    "label": label,
                    "scope": scope,
                    "group": group,
                    "n": len(sub),
                    "cost_sum": float(sub["c_total"].sum()),
                    "value_sum": float(sub["revenue"].sum()),
                    "profit_sum": float(sub["profit"].sum()),
                    "ni_kg_sum": float(sub["ni_kg"].sum()),
                    "co_kg_sum": float(sub["co_kg"].sum()),
                    "ni_pred_mean": float(sub["ni_pred"].mean()),
                    "co_pred_mean": float(sub["co_pred"].mean()),
                    "acid_mean": float(sub["acid_l"].mean()),
                    "temp_mean": float(sub["temp_c"].mean()),
                    "time_mean": float(sub["time_hr"].mean()),
                }
            )
    return pd.DataFrame(rows)


# ── 5-6 백테스트 ────────────────────────────────────────────


def _final_model(predictor):
    """RecoveryModelAdapter 안의 Module 2 모델. 다시 학습할 수 없는 예측기면 None."""
    model = getattr(predictor, "model", None)
    needed = ("model", "policy", "feature_set", "params", "arrhenius_k")
    return (
        model if model is not None and all(hasattr(model, a) for a in needed) else None
    )


def refit(final, train: pd.DataFrame):
    """최종 모델과 같은 설정으로 train 만 써서 다시 학습한다 (불확실성용 보조 모델 포함).

    잔차 RMSE(σ 의 하한)는 최종 모델 값을 그대로 쓴다 — Module 2 가 교차검증으로 구한 상수다.
    """
    from module2_prediction import config as C2
    from module2_prediction.model import RecoveryModel

    model = RecoveryModel(
        model=final.model,
        policy=final.policy,
        feature_set=final.feature_set,
        params=final.params,
        arrhenius_k=final.arrhenius_k,
    ).fit(train, train[C2.TARGETS])
    model.model_version = getattr(final, "model_version", model.model_version)
    if getattr(final, "residual_rmse_", None) is not None:
        model.residual_rmse_ = final.residual_rmse_
    if hasattr(final, "ensemble_names_"):
        model.fit_uncertainty(train, train[C2.TARGETS], models=final.ensemble_names_)
    return model


def oof_frame(final, history: pd.DataFrame, k: int = 5, seed: int = 0) -> pd.DataFrame:
    """과거 배치의 실제 공정 조건을 "그 배치를 보지 않은 모델"로 예측한다 (k-겹 교차).

    history 는 Module 2 학습 입력 (module2_prediction.data.load_module1 — 대치 전 결측 복원본).
    공정 값이 빠져 예측하지 않는 배치는 뺀다.
    """
    from sklearn.model_selection import KFold

    parts = []
    splitter = KFold(n_splits=k, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(splitter.split(history)):
        model = refit(final, history.iloc[tr])
        test = history.iloc[te]
        mu, sd = model.predict(test), model.predict_std(test)
        parts.append(
            pd.DataFrame(
                {
                    "batch_id": test["batch_id"].to_numpy(),
                    "grade": test["grade"].to_numpy(),
                    "fold": fold,
                    "ni_actual": test[NI].to_numpy(dtype=float),
                    "co_actual": test[CO].to_numpy(dtype=float),
                    "ni_pred": mu[:, 0],
                    "co_pred": mu[:, 1],
                    "ni_std": sd[:, 0],
                    "co_std": sd[:, 1],
                }
            )
        )
    out = pd.concat(parts, ignore_index=True)
    return out.dropna(subset=["ni_pred", "co_pred", "ni_std", "co_std"]).reset_index(
        drop=True
    )


JUDGE_TARGETS = ((95.0, 90.0), (93.0, 88.0), (90.0, 85.0), (85.0, 80.0))


def judgment_table(oof: pd.DataFrame, z: float, targets=JUDGE_TARGETS) -> pd.DataFrame:
    """ "달성 가능" 판정이 실제와 얼마나 맞는가 — 보지 않은 배치의 예측으로 센다.

    rule = mean    μ ≥ 목표           (확률 제약 없음)
    rule = chance  μ − z·σ ≥ 목표     (확률 제약 — 추천이 쓰는 판정)
    passed 판정을 통과한 배치 수 · hit 그중 실제로 목표를 달성한 수 · precision = hit ÷ passed ·
    recall = hit ÷ 실제 달성 배치 수. 목표를 낮춘 행은 실제 달성 사례가 적은 점을 보완하려고 둔다.
    """
    rows = []
    for t_ni, t_co in targets:
        actual = (oof["ni_actual"] >= t_ni) & (oof["co_actual"] >= t_co)
        rules = {
            "mean": (oof["ni_pred"] >= t_ni) & (oof["co_pred"] >= t_co),
            "chance": (oof["ni_pred"] - z * oof["ni_std"] >= t_ni)
            & (oof["co_pred"] - z * oof["co_std"] >= t_co),
        }
        for rule, passed in rules.items():
            hit = int((passed & actual).sum())
            rows.append(
                {
                    "ni_target": t_ni,
                    "co_target": t_co,
                    "rule": rule,
                    "n": len(oof),
                    "actual": int(actual.sum()),
                    "passed": int(passed.sum()),
                    "hit": hit,
                    "precision": hit / passed.sum() if passed.sum() else np.nan,
                    "recall": hit / actual.sum() if actual.sum() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def coverage_table(oof: pd.DataFrame, z: float) -> pd.DataFrame:
    """실제 회수율이 판정값(μ − z·σ) 이상이었던 비율. z = 1.28 이면 설계값은 90 % 다."""
    ni = oof["ni_actual"] >= oof["ni_pred"] - z * oof["ni_std"]
    co = oof["co_actual"] >= oof["co_pred"] - z * oof["co_std"]
    rows = [
        {"metal": "Ni", "n": len(oof), "covered": float(ni.mean())},
        {"metal": "Co", "n": len(oof), "covered": float(co.mean())},
        {"metal": "Ni · Co 모두", "n": len(oof), "covered": float((ni & co).mean())},
    ]
    out = pd.DataFrame(rows)
    out["mae"] = [
        float((oof["ni_actual"] - oof["ni_pred"]).abs().mean()),
        float((oof["co_actual"] - oof["co_pred"]).abs().mean()),
        np.nan,
    ]
    out["sigma_mean"] = [
        float(oof["ni_std"].mean()),
        float(oof["co_std"].mean()),
        np.nan,
    ]
    return out


def confidence_table(
    oof: pd.DataFrame, cfg: dict, domain: DomainChecker, train: pd.DataFrame, z: float
) -> tuple[pd.DataFrame, dict]:
    """신뢰도 등급의 근거인 "유사 과거 배치 수"가 예측 오차와 관계가 있는가.

    과거 배치마다 자기 자신을 뺀 유사 배치 수로 등급(high · medium · low)을 매기고,
    보지 않은 모델의 예측 오차를 등급별로 모은다. 등급이 의미가 있으면 high 쪽 오차가 작아야 한다.
    train 은 domain 을 만든 표(같은 행 순서)다.
    """
    rows = train.dropna(subset=domain.cols)
    if len(rows) != len(domain.train_distance_):
        raise ValueError("train 이 domain 을 만든 표와 다르다.")
    near = pd.DataFrame(
        {
            "batch_id": rows["batch_id"].to_numpy(),
            "similar": domain.similar_count(rows[domain.cols]) - 1,  # 자기 자신 제외
            "distance": domain.train_distance_,
        }
    )
    joined = oof.merge(near, on="batch_id", how="inner")
    high = get(cfg, "confidence.high_similar", 5)
    medium = get(cfg, "confidence.medium_similar", 2)
    joined["level"] = np.where(
        joined["similar"] >= high,
        "high",
        np.where(joined["similar"] >= medium, "medium", "low"),
    )
    joined["abs_err"] = (
        (joined["ni_actual"] - joined["ni_pred"]).abs()
        + (joined["co_actual"] - joined["co_pred"]).abs()
    ) / 2
    joined["covered"] = (
        joined["ni_actual"] >= joined["ni_pred"] - z * joined["ni_std"]
    ) & (joined["co_actual"] >= joined["co_pred"] - z * joined["co_std"])
    table = []
    for level in ("high", "medium", "low"):
        g = joined[joined["level"] == level]
        table.append(
            {
                "level": level,
                "n": len(g),
                "mae_ni": float((g["ni_actual"] - g["ni_pred"]).abs().mean())
                if len(g)
                else np.nan,
                "mae_co": float((g["co_actual"] - g["co_pred"]).abs().mean())
                if len(g)
                else np.nan,
                "sigma_mean": float(((g["ni_std"] + g["co_std"]) / 2).mean())
                if len(g)
                else np.nan,
                "covered": float(g["covered"].mean()) if len(g) else np.nan,
            }
        )
    sigma = (joined["ni_std"] + joined["co_std"]) / 2
    stats = {
        "n": len(joined),
        "spearman_distance_error": _spearman(joined["distance"], joined["abs_err"]),
        "spearman_similar_error": _spearman(joined["similar"], joined["abs_err"]),
        "spearman_sigma_error": _spearman(sigma, joined["abs_err"]),
    }
    return pd.DataFrame(table), stats


def backtest_table(
    cfg: dict,
    data: pd.DataFrame,
    history: pd.DataFrame,
    predictor,
    shipped: pd.DataFrame,
) -> pd.DataFrame:
    """실제로 목표를 달성한 배치마다 "그 배치를 모르는 시스템"으로 추천해 실제 레시피와 견준다.

    그 배치를 뺀 데이터로 예측 모델과 적용 범위 판정기를 다시 만든다 (정답 미리 보기 · 자기 자신이
    이웃이 되는 문제를 막는다). shipped 는 지금 시스템(전체 데이터로 학습)의 추천 표다.

    actual_*   실제 레시피 · 실제 회수율 · 실제 레시피의 원가 (공정 값이 빠진 배치는 비운다)
    loo_*      그 배치를 뺀 시스템의 추천 (status = ok 가 아니면 "가장 근접한 조건")
    judged_*   그 배치를 뺀 시스템이 실제 레시피를 어떻게 봤는가 (예측 · 판정 통과 · 적용 범위 안)
    """
    final = _final_model(predictor)
    if final is None:
        return pd.DataFrame()
    t_ni, t_co = float(cfg["targets"][NI]), float(cfg["targets"][CO])
    hits = history[(history[NI] >= t_ni) & (history[CO] >= t_co)]
    domain_train = load_training_data(cfg) if get(cfg, "domain.enabled") else None
    rows = []
    for _, past in hits.iterrows():
        bid = past["batch_id"]
        loo = RecoveryModelAdapter(
            refit(final, history[history["batch_id"] != bid]), name=predictor.name
        )
        dom = feed_dom = None
        if domain_train is not None:
            dom, feed_dom = build_domains(
                cfg, domain_train[domain_train["batch_id"] != bid]
            )
        feed = feed_from_row(data[data["batch_id"] == bid].iloc[0])
        rec = recommend(
            feed, cfg=cfg, domain=dom, feed_domain=feed_dom, predictor=loo
        ).to_dict()
        row = {
            "batch_id": bid,
            "grade": past["grade"],
            "composition_complete": bool(past.get("composition_complete", True)),
            "actual_ni": float(past[NI]),
            "actual_co": float(past[CO]),
            **{f"actual_{v}": float(past[v]) for v in DECISION_VARS},
            "loo_status": rec["status"],
            **{f"loo_{v}": (rec["recipe"] or {}).get(v, np.nan) for v in DECISION_VARS},
            "loo_ni": ((rec["prediction"] or {}).get("ni") or {}).get("mean", np.nan),
            "loo_co": ((rec["prediction"] or {}).get("co") or {}).get("mean", np.nan),
            "loo_cost": (rec["economics"] or {}).get("total_cost", np.nan),
            "loo_confidence": rec["confidence"],
            "loo_similar": rec["similar_batches"],
        }
        actual = pd.DataFrame([{v: past[v] for v in DECISION_VARS}]).astype(float)
        if actual.notna().all(axis=1).iloc[0] and rec["status"] != "out_of_domain":
            problem = Problem(
                feed=feed,
                cfg=cfg,
                predictor=loo,
                feature_fn=build_feature_fn(cfg),
                domain=dom,
            )
            seen = problem.evaluate(actual).iloc[0]
            row.update(
                actual_cost=float(seen["c_total"]) if "c_total" in seen else np.nan,
                judged_ni=float(seen["ni_pred"]),
                judged_co=float(seen["co_pred"]),
                judged_ni_std=float(seen["ni_std"]),
                judged_co_std=float(seen["co_std"]),
                judged_feasible=bool(seen["feasible"]),
                judged_target_ok=bool(seen["ok_target_ni"] and seen["ok_target_co"]),
                judged_in_domain=bool(seen["ok_domain"])
                if "ok_domain" in seen
                else None,
            )
        now = shipped[shipped["batch_id"] == bid]
        if len(now):
            now = now.iloc[0]
            row.update(
                now_status=now["status"],
                **{f"now_{v}": now[v] for v in DECISION_VARS},
                now_cost=now["cost"],
            )
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty and "actual_cost" in out:
        out["cost_diff"] = out["loo_cost"] - out["actual_cost"]
    return out


# ── 7-1 · 7-2 ───────────────────────────────────────────────


def load_compare(
    compare_dir: str | Path = COMPARE_DIR,
) -> dict[str, pd.DataFrame] | None:
    """compare.py 가 저장한 표. 없으면 None."""
    out = {}
    for name in ("summary", "infeasible", "curve", "runs"):
        path = Path(compare_dir) / f"{name}.csv"
        if not path.exists():
            return None
        out[name] = pd.read_csv(path)
    return out


def pareto_results(problem: Problem, seed: int = 0) -> dict:
    """대표 원료 1건의 (원가, 안전 여유) 프론티어 — 전수 계산 · NSGA-II · 대조 · Ni–Co 상충 여부."""
    from module3_optimization import multi_objective as M

    exact = M.exact_front(problem)
    out = {"exact": exact, "tradeoff": M.ni_co_tradeoff(problem)}
    try:
        approx = M.nsga2_front(problem, seed=seed)
    except ImportError:
        approx = None
    out["nsga2"] = approx
    if approx is not None:
        out["compare"] = M.compare_fronts(exact, approx)
    return out


# ── Markdown ────────────────────────────────────────────────


def md_table(frame: pd.DataFrame, columns: dict[str, tuple[str, str]]) -> str:
    """columns: 열 이름 → (머리글, 형식). 형식은 format 문자열("{:,.0f}") 또는 "" (그대로).

    NaN · None 은 "–" 로 적는다. 숫자 열은 오른쪽 정렬.
    """
    cols = [c for c in columns if c in frame]
    head = "| " + " | ".join(columns[c][0] for c in cols) + " |"
    align = []
    for c in cols:
        numeric = bool(columns[c][1]) and pd.api.types.is_numeric_dtype(frame[c])
        align.append("---:" if numeric else ":---")
    lines = [head, "| " + " | ".join(align) + " |"]
    for _, row in frame.iterrows():
        cells = []
        for c in cols:
            value, fmt = row[c], columns[c][1]
            if value is None or (not isinstance(value, str) and pd.isna(value)):
                cells.append("–")
            elif fmt:
                cells.append(fmt.format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


STATUS_NAMES = {
    "ok": "추천",
    "infeasible": "달성 불가",
    "out_of_domain": "원료 범위 밖",
    "input_error": "입력 결측",
}


def _status_text(counts: dict) -> str:
    """{'ok': 39, 'infeasible': 381} → '추천 39건 · 달성 불가 381건' (STATUS_NAMES 순서)."""
    known = [
        f"{label} {counts[key]:,}건"
        for key, label in STATUS_NAMES.items()
        if counts.get(key)
    ]
    other = [
        f"{key} {n:,}건" for key, n in counts.items() if key not in STATUS_NAMES and n
    ]
    return " · ".join(known + other) or "결과 없음"


def _yes(value) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return "–"
    return "예" if bool(value) else "아니오"


class Report:
    """p4_evidence.md 를 조립한다."""

    def __init__(self, title: str, intro: list[str]):
        self.lines = [f"# {title}", "", *intro, ""]

    def section(self, title: str, *paragraphs: str) -> None:
        self.lines += [f"## {title}", ""]
        for p in paragraphs:
            self.lines += [p, ""]

    def text(self, *paragraphs: str) -> None:
        for p in paragraphs:
            self.lines += [p, ""]

    def table(self, frame: pd.DataFrame, columns: dict[str, tuple[str, str]]) -> None:
        self.lines += [md_table(frame, columns), ""]

    def figure(self, name: str, caption: str) -> None:
        self.lines += [f"![{caption}]({name})", ""]

    def write(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines).rstrip() + "\n", encoding="utf-8")


# ── 실행 ────────────────────────────────────────────────────


def _recipe_text(row, prefix: str = "") -> str:
    values = [row.get(f"{prefix}{v}") for v in DECISION_VARS]
    if any(v is None or pd.isna(v) for v in values):
        return "–"
    return f"{values[0]:,.0f} L · {values[1]:g} ℃ · {values[2]:g} hr"


def pick_batch(
    frames: dict[str, pd.DataFrame], history: pd.DataFrame | None, cfg: dict
) -> str | None:
    """대표 원료: 실제로 목표를 달성했고 지금도 추천이 나오는 배치, 없으면 추천이 나오는 첫 배치."""
    ok = _ok(frames["default"])
    if ok.empty:
        return None
    if history is not None:
        hits = history[
            (history[NI] >= cfg["targets"][NI]) & (history[CO] >= cfg["targets"][CO])
        ]
        both = ok[ok["batch_id"].isin(hits["batch_id"])]
        if len(both):
            return str(both.iloc[0]["batch_id"])
    return str(ok.iloc[0]["batch_id"])


def run(
    only: tuple[str, ...] = SECTIONS,
    jobs: int = 1,
    fig_dir: str | Path = FIG_DIR,
    out_dir: str | Path = OUT_DIR,
    compare_dir: str | Path = COMPARE_DIR,
    refresh: bool = False,
    batch_id: str | None = None,
    figures: bool = True,
) -> dict:
    """항목별 표를 만들고 그림 · p4_evidence.md · CSV 를 쓴다. 표는 dict 로도 돌려준다."""
    fig_dir, out_dir = Path(fig_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    data = load_batches(cfg)
    predictor = build_predictor(cfg)
    domain = feed_domain = None
    if get(cfg, "domain.enabled"):
        domain, feed_domain = build_domains(cfg)
    z = float(get(cfg, "uncertainty.chance_z", 1.28))
    t_ni, t_co = float(cfg["targets"][NI]), float(cfg["targets"][CO])

    need = {"default"}
    if "filters" in only:
        need |= set(FILTER_ROWS)
    if "sensitivity" in only:
        need |= set(TARGET_STEPS)
    if {"trend", "grade"} & set(only):
        need |= {"t93"}
    if "totals" in only or "pareto" in only:
        need |= set(OBJECTIVE_ROWS)
    frames = {}
    for name in VARIANTS:
        if name in need:
            print(f"[420건] {name} …", flush=True)
            frames[name] = flatten(
                run_variant(name, data, jobs, out_dir, refresh), data
            )
    counts = frames["default"]["status"].value_counts().to_dict()

    history = None
    if _final_model(predictor) is not None:
        from module2_prediction.data import load_module1

        history = load_module1(get(cfg, "data.path", "data/processed/batches.csv"))

    viz = None
    if figures:
        from module3_optimization import visualize as viz

    tables: dict = {"frames": frames}
    model_name = getattr(
        getattr(predictor, "model", None), "model_version", None
    ) or getattr(predictor, "name", type(predictor).__name__)
    rep = Report(
        "Module 3 — 현장 적용성 근거와 실험 결과",
        [
            "> 자동 생성 파일이다 (`python -m module3_optimization.analysis.evidence`). "
            "직접 고치지 않는다 — 수치를 바꾸려면 다시 실행한다.",
            "",
            f"- 생성일 {date.today().isoformat()} · 예측 모델 {model_name} · 설정 해시 `{config_hash(cfg)}`",
            f"- 배치 {len(data)}건 · 기본 설정 결과 {_status_text(counts)} · 목표 Ni ≥ {t_ni:g} % · Co ≥ {t_co:g} %"
            f" · 목표 함수 {E.objective(cfg)}",
            "- 원가 · 금속 가치는 config.yaml 의 가정 단가로 계산한 값이다 (COST_BASED_OPTIMIZATION.md).",
        ],
    )

    # 5-1 ─────────────────────────────────────────────────────
    if "filters" in only:
        table = filters_table(frames, cfg, domain)
        tables["filters"] = table
        table.to_csv(out_dir / "filters.csv", index=False, encoding="utf-8-sig")
        rep.section(
            "5-1. 안전장치를 켰을 때와 껐을 때",
            f"전체 {len(data)}건을 설정만 바꿔 다시 추천했다. 아래 수치는 추천이 나온(ok) 건만 센 것이다. "
            "적용 범위 = 추천 조건에서 가장 가까운 과거 배치 5건까지의 평균 거리가 기준 이하. "
            "달성 확률 = 예측 오차를 정규분포로 봤을 때 min(P(Ni ≥ 목표), P(Co ≥ 목표)) — "
            "두 금속을 함께 지킬 확률은 이보다 크지 않다.",
        )
        rep.table(
            table,
            {
                "label": ("설정", ""),
                "n_ok": ("추천 건수", "{:,.0f}"),
                "out_of_domain": ("적용 범위 밖 추천", "{:,.0f}"),
                "zero_similar": ("유사 과거 배치 0건", "{:,.0f}"),
                "out_of_range": ("학습 범위 밖 경고", "{:,.0f}"),
                "p_target_median": ("달성 확률 중앙값", "{:.0%}"),
                "p_target_min": ("달성 확률 최저", "{:.0%}"),
                "share_time_max": ("시간 상한(8 hr) 비율", "{:.0%}"),
                "share_temp_max": ("온도 상한(95 ℃) 비율", "{:.0%}"),
                "acid_mean": ("평균 황산 (L)", "{:,.0f}"),
                "temp_mean": ("평균 온도 (℃)", "{:.1f}"),
                "time_mean": ("평균 시간 (hr)", "{:.2f}"),
                "cost_mean": ("평균 원가 (원)", "{:,.0f}"),
            },
        )
        if viz is not None and domain is not None:
            viz.distance_figure(
                filter_distances(frames, domain),
                domain.threshold,
                percentile=domain.percentile,
                path=fig_dir / "p4_01_filter_distance.png",
            )
            rep.figure(
                "p4_01_filter_distance.png",
                "적용 범위 판정을 켰을 때와 껐을 때 추천 조건의 위치",
            )

    # 5-2 ─────────────────────────────────────────────────────
    batch_id = batch_id or pick_batch(frames, history, cfg)
    feed = None
    if batch_id is not None:
        hit = data[data["batch_id"] == batch_id]
        if hit.empty:
            raise ValueError(f"배치 ID 없음: {batch_id}")
        feed = feed_from_row(hit.iloc[0])
    if "contour" in only and feed is not None:
        mine = frames["default"][frames["default"]["batch_id"] == batch_id].iloc[0]
        if pd.notna(mine["time_hr"]):
            grid = contour_slice(feed, cfg, predictor, domain, float(mine["time_hr"]))
            tables["contour"] = grid
            feasible = grid[grid["feasible"]]
            rep.section(
                "5-2. 황산 × 온도 평면에서 본 추천 조건",
                f"원료 {batch_id} ({mine['grade']}급, 불순물 합 {mine['impurity_total']:.2f} %, "
                f"{feed['feed_kg']:g} kg), 반응 시간을 추천값 {mine['time_hr']:g} hr 로 고정했다. "
                f"이 평면의 후보 {len(grid):,}개 중 목표와 제약을 모두 지키는 조건은 {len(feasible):,}개"
                f" ({len(feasible) / len(grid):.1%}), 적용 범위 밖은 "
                f"{int((~grid['ok_domain']).sum()) if 'ok_domain' in grid else 0:,}개다. "
                f"추천 조건: {_recipe_text(mine)} (상태 {mine['status']}).",
            )
            if viz is not None:
                past = (history if history is not None else data).dropna(
                    subset=list(DECISION_VARS)
                )
                viz.contour_figure(
                    grid,
                    recipe=mine,
                    history=past,
                    time_hr=float(mine["time_hr"]),
                    label=f"{batch_id} · {mine['grade']}급",
                    feature_range=getattr(predictor, "feature_range", None),
                    path=fig_dir / "p4_02_contour.png",
                )
                rep.figure(
                    "p4_02_contour.png", "황산 × 온도 평면의 안전 여유와 추천 조건"
                )

    # 5-3 ─────────────────────────────────────────────────────
    if "sensitivity" in only:
        table = sensitivity_table(frames)
        tables["sensitivity"] = table
        table.to_csv(out_dir / "sensitivity.csv", index=False, encoding="utf-8-sig")
        n_common = (
            table["n_common"].dropna()
            if "n_common" in table
            else pd.Series(dtype=float)
        )
        rep.section(
            "5-3. 목표를 올리고 내릴 때",
            "Ni · Co 목표를 함께 1 %p 씩 옮겨 전체를 다시 추천했다. 원가 · 이익 · 레시피는 "
            + (
                f"표의 값이 있는 모든 단계에서 추천이 나온 같은 원료 {int(n_common.iloc[0])}건의 중앙값이다."
                if len(n_common)
                else "공통 원료가 부족해 비웠다."
            ),
        )
        rep.table(
            table,
            {
                "ni_target": ("Ni 목표 (%)", "{:g}"),
                "co_target": ("Co 목표 (%)", "{:g}"),
                "n_ok": ("추천 건수", "{:,.0f}"),
                "n_common": ("공통 원료", "{:,.0f}"),
                "cost_median": ("원가 중앙값 (원)", "{:,.0f}"),
                "profit_median": ("이익 중앙값 (원)", "{:,.0f}"),
                "acid_median": ("황산 (L)", "{:,.0f}"),
                "temp_median": ("온도 (℃)", "{:g}"),
                "time_median": ("시간 (hr)", "{:g}"),
            },
        )
        if viz is not None:
            viz.sensitivity_figure(
                table, base=(t_ni, t_co), path=fig_dir / "p4_03_target_sensitivity.png"
            )
            rep.figure(
                "p4_03_target_sensitivity.png",
                "목표 단계별 추천 건수와 같은 원료의 원가",
            )

    # 5-4 ─────────────────────────────────────────────────────
    if "trend" in only:
        table = trend_table(frames)
        tables["trend"] = table
        table.to_csv(out_dir / "trend.csv", index=False, encoding="utf-8-sig")
        names = {"default": f"기본 목표 ({t_ni:g} / {t_co:g})", "t93": "목표 93 / 88"}
        labels = {
            "acid_per_feed": "원료 1 kg당 황산 (L/kg)",
            "acid_l": "황산 (L)",
            "temp_c": "온도 (℃)",
            "time_hr": "시간 (hr)",
            "cost": "원가 (원)",
        }
        shown = table.assign(
            variant=table["variant"].map(names), column=table["column"].map(labels)
        )
        rep.section(
            "5-4. 불순물이 많을수록 더 센 조건을 추천하는가",
            "추천이 나온 원료에서 불순물 합(Cu + Fe + Al, %)과 추천 조건의 상관이다. "
            "기본 목표에서는 추천이 나오는 원료의 불순물 범위가 좁아, 범위가 넓은 목표 93 / 88 결과를 함께 둔다.",
        )
        rep.table(
            shown,
            {
                "variant": ("대상", ""),
                "column": ("추천 조건", ""),
                "n": ("건수", "{:,.0f}"),
                "pearson_r": ("상관 (Pearson)", "{:+.2f}"),
                "spearman_r": ("순위 상관 (Spearman)", "{:+.2f}"),
            },
        )
        if viz is not None:
            wide = (
                "t93"
                if "t93" in frames
                and len(_ok(frames["t93"])) > len(_ok(frames["default"]))
                else "default"
            )
            viz.trend_figure(
                _ok(frames[wide]),
                label=names[wide],
                path=fig_dir / "p4_04_impurity_trend.png",
            )
            rep.figure(
                "p4_04_impurity_trend.png", f"불순물 합과 추천 조건 ({names[wide]})"
            )

    # 5-5 ─────────────────────────────────────────────────────
    if "grade" in only:
        table = grade_table(frames)
        tables["grade"] = table
        table.to_csv(out_dir / "grade.csv", index=False, encoding="utf-8-sig")
        names = {"default": f"기본 ({t_ni:g} / {t_co:g})", "t93": "93 / 88"}
        rep.section(
            "5-5. 등급별 달성률",
            "등급별로 추천이 나온 비율이다. 목표를 2 %p 낮춘 경우를 함께 둔다.",
        )
        rep.table(
            table.assign(variant=table["variant"].map(names)),
            {
                "variant": ("목표", ""),
                "grade": ("등급", ""),
                "n": ("배치", "{:,.0f}"),
                "ok": ("추천", "{:,.0f}"),
                "infeasible": ("달성 불가", "{:,.0f}"),
                "out_of_domain": ("원료 범위 밖", "{:,.0f}"),
                "input_error": ("입력 결측", "{:,.0f}"),
                "ok_rate": ("추천 비율", "{:.1%}"),
                "impurity_median": ("불순물 합 중앙값 (%)", "{:.2f}"),
            },
        )
        if viz is not None:
            viz.grade_figure(
                table.assign(series=table["variant"].map(names)),
                path=fig_dir / "p4_05_grade_rate.png",
            )
            rep.figure("p4_05_grade_rate.png", "등급별 추천 비율")

    # 5-6 ─────────────────────────────────────────────────────
    if "backtest" in only:
        final = _final_model(predictor)
        if final is None or history is None:
            rep.section(
                "5-6. 백테스트",
                "다시 학습할 수 있는 예측 모델(Module 2)이 아니어서 건너뛰었다.",
            )
        else:
            print("[백테스트] 배치를 하나씩 빼고 다시 학습 …", flush=True)
            back = backtest_table(cfg, data, history, predictor, frames["default"])
            oof = oof_frame(final, history)
            judge = judgment_table(oof, z)
            cover = coverage_table(oof, z)
            tables.update(backtest=back, oof=oof, judgment=judge, coverage=cover)
            back.to_csv(out_dir / "backtest.csv", index=False, encoding="utf-8-sig")
            oof.to_csv(out_dir / "oof.csv", index=False, encoding="utf-8-sig")
            judge.to_csv(out_dir / "judgment.csv", index=False, encoding="utf-8-sig")

            rep.section(
                "5-6. 실제 목표 달성 배치로 되짚기",
                f"과거에 Ni ≥ {t_ni:g} % · Co ≥ {t_co:g} % 를 실제로 달성한 배치는 {len(back)}건이다. "
                "배치마다 그 배치를 뺀 데이터로 예측 모델과 적용 범위 판정기를 다시 만들어 "
                "(정답을 미리 보지 않게) 같은 원료에 추천을 냈다.",
            )
            shown = back.copy()
            shown["actual_recipe"] = [
                _recipe_text(r, "actual_") for _, r in back.iterrows()
            ]
            shown["loo_recipe"] = [_recipe_text(r, "loo_") for _, r in back.iterrows()]
            shown["actual_rec"] = [
                f"{r.actual_ni:.1f} / {r.actual_co:.1f}" for r in back.itertuples()
            ]
            shown["loo_rec"] = [
                "–" if pd.isna(r.loo_ni) else f"{r.loo_ni:.1f} / {r.loo_co:.1f}"
                for r in back.itertuples()
            ]
            rep.text("**(1) 추천과 실제 레시피**")
            rep.table(
                shown,
                {
                    "batch_id": ("배치", ""),
                    "grade": ("등급", ""),
                    "actual_recipe": ("실제 레시피", ""),
                    "actual_rec": ("실제 회수율 Ni / Co (%)", ""),
                    "actual_cost": ("실제 레시피 원가 (원)", "{:,.0f}"),
                    "loo_status": ("추천 상태", ""),
                    "loo_recipe": ("추천 레시피", ""),
                    "loo_rec": ("추천 예측 Ni / Co (%)", ""),
                    "loo_cost": ("추천 원가 (원)", "{:,.0f}"),
                    "cost_diff": ("추천 − 실제 (원)", "{:+,.0f}"),
                    "loo_confidence": ("신뢰도", ""),
                },
            )
            rep.text(
                "추천 상태가 infeasible 이면 추천 레시피는 '가장 근접한 조건'이다. "
                "실제 레시피의 공정 값이 원본에서 빠진 배치는 원가를 비웠다."
            )
            if "judged_ni" in back:
                seen = back.dropna(subset=["judged_ni"]).copy()
                seen["judged"] = [
                    f"{r.judged_ni:.1f} ± {r.judged_ni_std:.1f} / {r.judged_co:.1f} ± {r.judged_co_std:.1f}"
                    for r in seen.itertuples()
                ]
                seen["judged_target_ok"] = seen["judged_target_ok"].map(_yes)
                seen["judged_in_domain"] = seen["judged_in_domain"].map(_yes)
                seen["actual_rec"] = [
                    f"{r.actual_ni:.1f} / {r.actual_co:.1f}" for r in seen.itertuples()
                ]
                rep.text(
                    "**(2) 그 배치를 모르는 시스템은 실제로 성공한 레시피를 어떻게 봤는가** "
                    f"(판정 = μ − {z:g}σ ≥ 목표)"
                )
                rep.table(
                    seen,
                    {
                        "batch_id": ("배치", ""),
                        "actual_rec": ("실제 회수율 Ni / Co (%)", ""),
                        "judged": ("예측 μ ± σ, Ni / Co (%)", ""),
                        "judged_target_ok": ("목표 판정 통과", ""),
                        "judged_in_domain": ("적용 범위 안", ""),
                    },
                )
                if len(seen) < len(back):
                    rep.text(
                        f"실제 공정 값이 원본에서 빠진 {len(back) - len(seen)}건은 판정할 수 없어 이 표에서 뺐다."
                    )

            rep.text(
                f"**(3) '달성 가능' 판정은 실제와 얼마나 맞는가** — 과거 배치 {len(oof)}건의 실제 공정 조건을, "
                "그 배치를 학습에서 뺀 모델(5-겹 교차)로 예측해 판정했다. 목표를 낮춘 행은 실제 달성 사례가 "
                "적은 점을 보완하려고 둔다."
            )
            rule_names = {
                "mean": "μ ≥ 목표 (확률 제약 없음)",
                "chance": f"μ − {z:g}σ ≥ 목표 (추천이 쓰는 판정)",
            }
            rep.table(
                judge.assign(
                    target=[
                        f"{a:g} / {b:g}"
                        for a, b in zip(judge["ni_target"], judge["co_target"])
                    ],
                    rule=judge["rule"].map(rule_names),
                ),
                {
                    "target": ("목표 Ni / Co (%)", ""),
                    "rule": ("판정", ""),
                    "actual": ("실제 달성", "{:,.0f}"),
                    "passed": ("판정 통과", "{:,.0f}"),
                    "hit": ("그중 실제 달성", "{:,.0f}"),
                    "precision": ("통과한 것 중 실제 달성", "{:.0%}"),
                    "recall": ("실제 달성 중 통과", "{:.0%}"),
                },
            )
            rep.text(
                f"**(4) 판정값은 얼마나 보수적인가** — 실제 회수율이 판정값(μ − {z:g}σ) 이상이었던 비율. "
                "설계값은 금속별 90 % 다."
            )
            rep.table(
                cover,
                {
                    "metal": ("금속", ""),
                    "n": ("배치", "{:,.0f}"),
                    "covered": ("실제 ≥ 판정값", "{:.1%}"),
                    "mae": ("평균 절대 오차 (%p)", "{:.2f}"),
                    "sigma_mean": ("평균 σ (%p)", "{:.2f}"),
                },
            )
            if domain is not None:
                conf, stats = confidence_table(
                    oof, cfg, domain, load_training_data(cfg), z
                )
                tables.update(confidence=conf, confidence_stats=stats)
                conf.to_csv(
                    out_dir / "confidence.csv", index=False, encoding="utf-8-sig"
                )
                rep.text(
                    "**(5) 신뢰도 등급의 근거(유사 과거 배치 수)는 예측 오차와 관계가 있는가** — "
                    f"과거 배치마다 자기 자신을 뺀 유사 배치 수로 등급을 매겼다 (high ≥ "
                    f"{get(cfg, 'confidence.high_similar', 5)}건, medium ≥ "
                    f"{get(cfg, 'confidence.medium_similar', 2)}건). 등급이 의미가 있으면 high 의 오차가 작아야 한다."
                )
                rep.table(
                    conf,
                    {
                        "level": ("등급", ""),
                        "n": ("배치", "{:,.0f}"),
                        "mae_ni": ("Ni 평균 절대 오차 (%p)", "{:.2f}"),
                        "mae_co": ("Co 평균 절대 오차 (%p)", "{:.2f}"),
                        "sigma_mean": ("평균 σ (%p)", "{:.2f}"),
                        "covered": ("실제 ≥ 판정값 (둘 다)", "{:.1%}"),
                    },
                )
                rep.text(
                    f"순위 상관 (Spearman, {stats['n']}건): 예측 오차 ↔ 과거 배치와의 거리 "
                    f"{stats['spearman_distance_error']:+.2f}, 예측 오차 ↔ 유사 배치 수 "
                    f"{stats['spearman_similar_error']:+.2f}, 예측 오차 ↔ σ {stats['spearman_sigma_error']:+.2f}."
                )
            if viz is not None and not back.empty:
                viz.backtest_figure(back, path=fig_dir / "p4_06_backtest.png")
                rep.figure(
                    "p4_06_backtest.png",
                    "실제 목표 달성 배치의 실제 레시피 원가와 추천 원가",
                )

    # 5-7 ─────────────────────────────────────────────────────
    if "totals" in only:
        table = totals_table(frames, cfg, predictor)
        tables["totals"] = table
        table.to_csv(out_dir / "totals.csv", index=False, encoding="utf-8-sig")
        cols = {
            "label": ("목표 함수", ""),
            "group": ("구분", ""),
            "n": ("배치", "{:,.0f}"),
            "cost_sum": ("원가 합 (원)", "{:,.0f}"),
            "value_sum": ("금속 가치 합 (원)", "{:,.0f}"),
            "profit_sum": ("가치 − 원가 합 (원)", "{:,.0f}"),
            "ni_kg_sum": ("Ni 회수량 (kg)", "{:,.1f}"),
            "co_kg_sum": ("Co 회수량 (kg)", "{:,.1f}"),
            "ni_pred_mean": ("Ni 회수율 평균 (%)", "{:.2f}"),
            "co_pred_mean": ("Co 회수율 평균 (%)", "{:.2f}"),
            "acid_mean": ("평균 황산 (L)", "{:,.0f}"),
            "temp_mean": ("평균 온도 (℃)", "{:.1f}"),
            "time_mean": ("평균 시간 (hr)", "{:.2f}"),
        }
        rep.section(
            "5-7. 추천대로 돌렸을 때의 총 회수량 · 총원가",
            "목표 함수 세 가지로 각각 추천한 레시피대로 처리했다고 보고, 같은 단가로 합계를 냈다. "
            "회수량 = 원료량 × 함량 × 예상 회수율.",
        )
        rep.text("**(1) 추천이 나온 배치만**")
        rep.table(table[table["scope"] == "ok"], cols)
        rep.text(
            "**(2) 전체 — 달성 불가 배치는 '가장 근접한 조건'으로 돌렸다고 본다** "
            "(가장 근접한 조건은 목표 함수와 무관하게 같다)"
        )
        rep.table(table[table["scope"] == "all"], cols)
        if viz is not None:
            viz.totals_figure(
                table[table["scope"] == "ok"],
                path=fig_dir / "p4_07_objective_totals.png",
            )
            rep.figure(
                "p4_07_objective_totals.png",
                "목표 함수별 원가 합과 가치 − 원가 합 (추천이 나온 배치)",
            )

    # 7-1 ─────────────────────────────────────────────────────
    if "algorithms" in only:
        compare = load_compare(compare_dir)
        if compare is None:
            rep.section(
                "7-1. 알고리즘 비교",
                f"비교 실험 결과가 없다 (`{compare_dir}`). 먼저 "
                "`python -m module3_optimization.compare --jobs 8` 을 실행한다.",
            )
        else:
            tables["compare"] = compare
            summary = compare["summary"]
            names = {
                "grid": "Grid (전수)",
                "random": "무작위",
                "bayes": "베이지안 (Optuna TPE)",
                "ga": "유전 (pymoo GA)",
            }
            feeds = int(summary["feeds"].max()) if len(summary) else 0
            seeds = (
                int(compare["runs"].query("algo != 'grid'")["seed"].nunique())
                if len(compare["runs"])
                else 0
            )
            rep.section(
                "7-1. 알고리즘 비교 (권장 #7)",
                f"Grid 로 추천이 나오는 원료 {feeds}건에서, 모든 알고리즘이 같은 현장 단위 격자"
                f"(9.3만 점)에서 고르게 하고 Grid 의 해를 정답으로 뒀다. 탐색형은 seed {seeds}개씩 돌렸다. "
                "최적 = Grid 와 비용이 같은 해를 찾음.",
            )
            rep.table(
                summary.assign(algo=summary["algo"].map(names)),
                {
                    "algo": ("알고리즘", ""),
                    "budget": ("평가 횟수", "{:,.0f}"),
                    "runs": ("실행", "{:,.0f}"),
                    "feasible_rate": ("해를 찾음", "{:.1%}"),
                    "optimal_rate": ("최적", "{:.1%}"),
                    "feeds_always_optimal": ("모든 seed 에서 최적인 원료", "{:,.0f}"),
                    "range_worse_rate": ("학습 범위 밖 해에 머묾", "{:.1%}"),
                    "gap_median": ("비용 차 중앙값 (원)", "{:,.0f}"),
                    "gap_max": ("비용 차 최대 (원)", "{:,.0f}"),
                    "gap_seed_std": ("seed 간 표준편차 (원)", "{:,.0f}"),
                    "elapsed_s_mean": ("평균 시간 (초)", "{:.2f}"),
                },
            )
            bad = compare["infeasible"]
            if len(bad):
                rep.text(
                    "**Grid 가 '해 없음'으로 확정한 원료** — 탐색형 알고리즘이 해를 찾았다고 한 비율 (0 이어야 한다). "
                    "탐색형은 해를 못 찾아도 '없다'고 확정하지 못한다."
                )
                rep.table(
                    bad.assign(algo=bad["algo"].map(names)),
                    {
                        "algo": ("알고리즘", ""),
                        "budget": ("평가 횟수", "{:,.0f}"),
                        "feeds": ("원료", "{:,.0f}"),
                        "runs": ("실행", "{:,.0f}"),
                        "feasible_rate": ("해를 찾았다고 한 비율", "{:.1%}"),
                    },
                )
            if viz is not None and len(compare["curve"]):
                viz.algorithm_figure(
                    compare["curve"],
                    summary,
                    path=fig_dir / "p4_08_algorithm_comparison.png",
                )
                rep.figure(
                    "p4_08_algorithm_comparison.png",
                    "평가 횟수에 따라 해 · 최적 해를 찾은 비율",
                )
                rep.text(
                    f"그림은 평가 횟수 {int(compare['curve']['evals'].max()):,}회 실행의 중간 경과다. "
                    "베이지안은 초기 무작위 횟수가 전체 횟수에 비례하므로, 같은 횟수라도 그 횟수에 맞춰 "
                    "돌린 실행(위 표)보다 낮게 나온다."
                )

    # 7-2 ─────────────────────────────────────────────────────
    if "pareto" in only and feed is not None:
        from module3_optimization import multi_objective as M

        problem = Problem(
            feed=feed,
            cfg=cfg,
            predictor=predictor,
            feature_fn=build_feature_fn(cfg),
            domain=domain,
        )
        res = pareto_results(problem)
        tables["pareto"] = res
        exact, approx, trade = res["exact"], res["nsga2"], res["tradeoff"]
        front = M.front_table(exact)
        front.to_csv(out_dir / "pareto_front.csv", index=False, encoding="utf-8-sig")
        marks = {}
        for name, label in (
            ("cost_min", "원가 최소 추천"),
            ("default", "이익 최대 추천 (기본)"),
        ):
            if name not in frames:
                continue
            row = frames[name][frames[name]["batch_id"] == batch_id]
            if len(row) and row.iloc[0]["status"] == "ok":
                point = problem.evaluate(
                    pd.DataFrame([row.iloc[0][list(DECISION_VARS)].astype(float)])
                )
                values = M.objective_frame(point, problem, exact.objectives).iloc[0]
                marks[label] = (float(values.iloc[0]), float(values.iloc[1]))
        knee = exact.knee
        rep.section(
            "7-2. 다목적 최적화 · 파레토 프론티어 (추가 #8)",
            f"원료 {batch_id}. 목표 두 개 — 배치 원가(작을수록 좋다)와 안전 여유 "
            "= min(Ni 판정값 − 목표, Co 판정값 − 목표)(클수록 좋다) — 를 함께 놓고, "
            "어느 쪽으로도 다른 조건에 지지 않는 조건들(프론티어)을 구했다. "
            f"후보 {exact.n_candidates:,}개(목표와 제약을 지키는 조건"
            f"{', 학습 범위 안' if exact.in_range_only else ''}) 중 프론티어는 {len(exact.front)}점이다.",
        )
        if len(front):
            ends = front.iloc[[0, -1]]
            rep.text(
                f"프론티어 양 끝: 원가 ₩{ends.iloc[0]['obj_cost']:,.0f} · 여유 {ends.iloc[0]['obj_margin']:+.2f} %p "
                f"({_recipe_text(ends.iloc[0])}) ↔ 원가 ₩{ends.iloc[1]['obj_cost']:,.0f} · 여유 "
                f"{ends.iloc[1]['obj_margin']:+.2f} %p ({_recipe_text(ends.iloc[1])})."
                + (
                    f" 무릎점: 원가 ₩{knee['obj_cost']:,.0f} · 여유 {knee['obj_margin']:+.2f} %p ({_recipe_text(knee)})."
                    if knee is not None
                    else ""
                )
            )
        if marks:
            rep.text(
                "\n".join(
                    f"- {label}: 원가 ₩{cost:,.0f} · 여유 {margin:+.2f} %p"
                    for label, (cost, margin) in marks.items()
                )
            )
        if approx is not None:
            cmp_ = res["compare"]
            rep.text(
                f"**NSGA-II 와 대조** — 전수 계산 {exact.n_evals:,}회 평가 · {exact.elapsed_s:.2f}초, "
                f"NSGA-II {approx.n_evals:,}회 평가 · {approx.elapsed_s:.2f}초. "
                f"정답 프론티어 {cmp_['exact_size']}점 중 NSGA-II 가 찾은 비율 {cmp_['found']:.0%}, "
                f"NSGA-II 프론티어 {cmp_['approx_size']}점 중 정답 위에 있는 비율 {cmp_['on_front']:.0%}, "
                f"덮는 넓이(초부피) 비 {cmp_['hv_ratio']:.3f}."
            )
        else:
            rep.text(
                "NSGA-II 대조는 pymoo 가 없어 건너뛰었다 (`pip install -r requirements.txt`)."
            )
        rep.text(
            "**Ni 와 Co 는 서로 부딪히는가** — 이 원료에서 공정 범위 · 적용 범위를 지키는 후보"
            f"(목표에 못 미치는 조건 포함) {trade['candidates']:,}개의 "
            f"Ni · Co 예측 상관은 {trade['pearson_r']:+.3f} (순위 상관 {trade['spearman_r']:+.3f}) 다. "
            f"(Ni, Co) 를 함께 최대화하는 프론티어는 {trade['front_size']}점이고 그 폭은 Ni "
            f"{trade['front_ni_span']:.2f} %p · Co {trade['front_co_span']:.2f} %p 다 "
            f"(후보 전체의 폭 Ni {trade['grid_ni_span']:.1f} %p · Co {trade['grid_co_span']:.1f} %p)."
        )
        if viz is not None:
            viz.pareto_figure(
                exact,
                approx,
                marks=marks,
                label=str(batch_id),
                path=fig_dir / "p4_09_pareto.png",
            )
            rep.figure("p4_09_pareto.png", "원가와 안전 여유의 파레토 프론티어")

    rep.write(fig_dir / "p4_evidence.md")
    print(f"저장 → {fig_dir / 'p4_evidence.md'} · 표 {out_dir}/")
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Module 3 — 현장 적용성 근거 (5단계) · 실험 결과 모음"
    )
    parser.add_argument(
        "--only", help=f"쉼표로 구분 (기본 전부): {', '.join(SECTIONS)}"
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="420건 추천을 나눠 돌릴 프로세스 수"
    )
    parser.add_argument(
        "--batch-id", help="등고선 · 파레토에 쓸 대표 원료 (기본: 자동 선택)"
    )
    parser.add_argument("--fig-dir", default=str(FIG_DIR))
    parser.add_argument("--out", default=str(OUT_DIR), help="중간 결과 · 표 CSV 폴더")
    parser.add_argument("--compare-dir", default=str(COMPARE_DIR))
    parser.add_argument(
        "--refresh", action="store_true", help="저장해 둔 420건 결과를 다시 계산"
    )
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    only = tuple(s.strip() for s in args.only.split(",")) if args.only else SECTIONS
    unknown = [s for s in only if s not in SECTIONS]
    if unknown:
        print(
            f"알 수 없는 항목: {unknown} (사용 가능: {', '.join(SECTIONS)})",
            file=sys.stderr,
        )
        return 2
    run(
        only=only,
        jobs=args.jobs,
        fig_dir=args.fig_dir,
        out_dir=args.out,
        compare_dir=args.compare_dir,
        refresh=args.refresh,
        batch_id=args.batch_id,
        figures=not args.no_figures,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
