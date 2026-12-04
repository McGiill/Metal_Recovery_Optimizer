"""문제 정의 (Problem) 와 출력 구조 (Recipe).

소유자: P4  (이 파일은 P4만 수정한다)

Problem 은 알고리즘과 무관하다. 모든 최적화기는 Problem.evaluate() 만 호출한다.

    minimize   cost(u)                      (기본: −(금속 가치 − 원가) — economics.objective)
    subject to μ_Ni − z·σ_Ni ≥ 95,  μ_Co − z·σ_Co ≥ 90
               u ∈ 박스 · 비율 · (적용 범위)

    model_range.mode = prefer (기본) 이면 예측 모델 학습 범위 안 후보를 비용보다 먼저 본다
    (Problem.rank_keys).
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from module3_optimization import constraints as C
from module3_optimization import economics as E
from module3_optimization.config import get, load_config
from module3_optimization.predictors import (
    PRED_COLS,
    RANGE_COLS,
    Predictor,
    build_predictor,
    supports_staged,
)

if TYPE_CHECKING:
    from module3_optimization.domain import DomainChecker

DECISION_VARS = ("acid_l", "temp_c", "time_hr")
FEED_COLS = (
    "ni_pct",
    "co_pct",
    "li_pct",
    "mn_pct",
    "cu_pct",
    "fe_pct",
    "al_pct",
    "feed_kg",
)
# 성분(wt%) 7개. Module 2 predict_batch 와 같은 규칙으로 검사한다: 각 0 이상, 합 100 이하.
COMPOSITION_COLS = FEED_COLS[:7]
OPTIONAL_FEED_KEYS = ("batch_id", "grade")
TARGET_KEYS = ("ni_recovery_pct", "co_recovery_pct")

STATUS_OK = "ok"
STATUS_INFEASIBLE = "infeasible"
STATUS_OUT_OF_DOMAIN = "out_of_domain"
STATUSES = (STATUS_OK, STATUS_INFEASIBLE, STATUS_OUT_OF_DOMAIN)
# 1.1 (2026-11-30): "warnings" (예측 모델 학습 범위 밖 경고) · "economics" (실제 단가 기반
#     원가 내역, economics.enabled 일 때만 값, 아니면 null) 추가. 기존 키는 그대로.
SCHEMA_VERSION = "1.1"
# prefer: 학습 범위 안 후보를 먼저 고르고 없을 때만 범위 밖 (기본) / flag: 범위를 보지 않고
# 고른 뒤 경고만 / exclude: 범위 밖 후보를 제약으로 제외. 설명은 config.yaml model_range.
MODEL_RANGE_MODES = ("prefer", "flag", "exclude")


class InputError(ValueError):
    """원료 · 목표 입력이 비었거나 쓸 수 없는 값일 때. API 에서는 422 로 매핑한다."""

    def __init__(
        self,
        message: str,
        missing: list[str] | None = None,
        invalid: list[str] | None = None,
    ):
        super().__init__(message)
        self.missing = missing or []
        self.invalid = invalid or []


def validate_feed(feed: dict) -> dict:
    """필수 원료 키를 확인하고 float 로 바꾼다. 결측은 대치하지 않고 거절한다."""
    missing = [c for c in FEED_COLS if feed.get(c) is None]
    invalid = []
    clean: dict = {}
    for col in FEED_COLS:
        if col in missing:
            continue
        try:
            value = float(feed[col])
        except (TypeError, ValueError):
            invalid.append(col)
            continue
        if not math.isfinite(value):
            invalid.append(col)
        else:
            clean[col] = value

    if missing or invalid:
        parts = []
        if missing:
            parts.append(f"누락: {', '.join(missing)}")
        if invalid:
            parts.append(f"숫자 아님/NaN: {', '.join(invalid)}")
        raise InputError(
            "원료 입력 오류 — " + " / ".join(parts), missing=missing, invalid=invalid
        )
    if clean["feed_kg"] <= 0:
        raise InputError(
            "원료 입력 오류 — feed_kg 는 0보다 커야 한다.", invalid=["feed_kg"]
        )

    # 물리적으로 불가능한 성분값. 통과시키면 Module 2 가 모든 후보의 예측을 거절(NaN)해
    # 추천 대신 "예측 불가" 로 끝난다. 입력 단계에서 원인을 짚어 거절한다 (API 422).
    negative = [c for c in COMPOSITION_COLS if clean[c] < 0]
    if negative:
        raise InputError(
            f"원료 입력 오류 — 성분은 0 이상이어야 한다: {', '.join(negative)}",
            invalid=negative,
        )
    total = sum(clean[c] for c in COMPOSITION_COLS)
    if total > 100:
        raise InputError(
            f"원료 입력 오류 — 성분 합이 100 wt% 를 넘는다 ({total:.1f}%).",
            invalid=list(COMPOSITION_COLS),
        )

    for key in OPTIONAL_FEED_KEYS:
        if feed.get(key) is not None:
            clean[key] = feed[key]
    return clean


def validate_process(process: dict) -> dict:
    """공정 조건 3개(황산 · 온도 · 시간)가 0보다 큰 숫자인지 확인하고 float 로 바꾼다.

    조건을 직접 넣는 예측(recommend.predict_at)의 입력 검사다. 탐색 범위(박스) 밖 값은
    거절하지 않는다 — 예측은 하고, 학습 범위 밖이면 경고로 알린다.
    """
    missing = [v for v in DECISION_VARS if process.get(v) is None]
    invalid = []
    clean: dict = {}
    for var in DECISION_VARS:
        if var in missing:
            continue
        try:
            value = float(process[var])
        except (TypeError, ValueError):
            invalid.append(var)
            continue
        if math.isfinite(value) and value > 0:
            clean[var] = value
        else:
            invalid.append(var)
    if missing or invalid:
        parts = []
        if missing:
            parts.append(f"누락: {', '.join(missing)}")
        if invalid:
            parts.append(f"0보다 큰 숫자가 아님: {', '.join(invalid)}")
        raise InputError(
            "공정 조건 입력 오류 — " + " / ".join(parts), missing=missing, invalid=invalid
        )
    return clean


def validate_target(target: dict) -> dict:
    """목표 회수율(%) 두 개가 0~100 의 숫자인지 확인한다. 값은 바꾸지 않고 그대로 돌려준다.

    NaN · None 은 비교가 성립하지 않아 목표 제약이 조용히 꺼지고(달성 불가 원료가 ok 로
    나온다), 문자열은 평가 도중 알아보기 어려운 오류로 끝난다. 입력 단계에서 거절한다.
    """
    invalid = []
    for key in TARGET_KEYS:
        value = target.get(key)
        # bool 은 int 의 하위 형이라 따로 막는다 (True 가 목표 1% 로 읽히지 않게)
        is_number = isinstance(
            value, (int, float, np.integer, np.floating)
        ) and not isinstance(value, bool)
        if not (is_number and math.isfinite(value) and 0 <= value <= 100):
            invalid.append(key)
    if invalid:
        shown = ", ".join(f"{key} = {target.get(key)!r}" for key in invalid)
        raise InputError(
            f"목표 입력 오류 — 회수율 목표는 0~100 사이의 숫자여야 한다: {shown}",
            invalid=invalid,
        )
    return target


def identity_features(X: pd.DataFrame) -> pd.DataFrame:
    """P2 add_features 가 오기 전까지 쓰는 자리 표시."""
    return X


def build_feature_fn(cfg: dict) -> Callable[[pd.DataFrame], pd.DataFrame]:
    kind = get(cfg, "features.type", "identity")
    if kind == "identity":
        return identity_features
    if kind == "p2":
        from module1_preprocessing.features import add_features

        return add_features
    raise ValueError(f"알 수 없는 features.type: {kind}")


@dataclass
class Problem:
    feed: dict
    cfg: dict
    predictor: Predictor
    feature_fn: Callable[[pd.DataFrame], pd.DataFrame] = identity_features
    domain: DomainChecker | None = None
    target: dict | None = None  # None → cfg.targets, 일부만 주면 그 키만 덮어쓴다

    def __post_init__(self):
        self.feed = validate_feed(self.feed)
        self.target = validate_target({**self.cfg["targets"], **(self.target or {})})

    @classmethod
    def from_config(
        cls,
        feed: dict,
        cfg: dict | None = None,
        target: dict | None = None,
        domain: DomainChecker | None = None,
    ) -> Problem:
        cfg = cfg or load_config()
        return cls(
            feed=feed,
            cfg=cfg,
            predictor=build_predictor(cfg),
            feature_fn=build_feature_fn(cfg),
            domain=domain,
            target=target,
        )

    @property
    def variables(self) -> dict:
        return self.cfg["decision_variables"]

    @property
    def model_version(self) -> str:
        return getattr(self.predictor, "name", type(self.predictor).__name__)

    @property
    def model_range_mode(self) -> str:
        mode = get(self.cfg, "model_range.mode", "flag")
        if mode not in MODEL_RANGE_MODES:
            raise ValueError(f"model_range.mode 는 {MODEL_RANGE_MODES} 중 하나: {mode}")
        return mode

    @property
    def rank_keys(self) -> list[str]:
        """실행 가능 해를 줄 세우는 열 순서 (모두 작은 쪽 우선). 최적화기 · recommend 가 같이 쓴다.

        prefer 모드는 tie_break 앞에 range_out(학습 범위 밖 = 1)을 둔다. 그래서 범위 안 후보가
        하나라도 있으면 그중 가장 싼 것을, 없을 때만 범위 밖에서 가장 싼 것을 고른다.
        """
        keys = list(self.cfg["tie_break"])
        return ["range_out", *keys] if self.model_range_mode == "prefer" else keys

    # ── 평가 ────────────────────────────────────────────────

    def evaluate(self, U: pd.DataFrame, lazy_std: bool = False) -> pd.DataFrame:
        """후보 공정 조건 여러 개 → 예측 · 판정값 · 제약 · 비용이 붙은 DataFrame.

        U 는 DECISION_VARS 컬럼을 가진 여러 행. 예측은 한 번만 호출한다 (배치).
        반환 index 는 U 의 index 와 같다.

        lazy_std=True 면 σ 를 "결과를 바꿀 수 있는 행"에만 계산한다 (_evaluate_lazy — Grid 가속용).
        실행 가능 여부(feasible · hard_ok)와 최선 해 · 가장 근접한 해는 전부 계산한 것과 같다.
        σ 를 계산하지 않은 행은 std_exact = False 이고, 그 행의 σ · 판정값 · 미달량은 하한 σ 로
        계산한 낙관적인 값이다. 등고선처럼 모든 행의 σ 가 필요하면 lazy_std=False(기본)로 부른다.
        """
        missing = [v for v in DECISION_VARS if v not in U]
        if missing:
            raise KeyError(f"결정 변수 컬럼 누락: {missing}")
        U = U[list(DECISION_VARS)].astype(float)

        X = self.feature_fn(self._attach_feed(U))
        if lazy_std and supports_staged(self.predictor):
            out = self._evaluate_lazy(U, X)
            if out is not None:
                return out
        pred = self._aligned(self.predictor.predict(X), U)
        # feature_fn(P2)이 index 를 바꿔도 concat 에서 행이 어긋나지 않게 위치 기준으로 맞춘다.
        out = self._assemble(U, X.set_axis(U.index), pred)
        out["std_exact"] = True
        return out

    @staticmethod
    def _aligned(pred: pd.DataFrame, U: pd.DataFrame) -> pd.DataFrame:
        if len(pred) != len(U):
            raise ValueError(
                f"예측 행 수 {len(pred)} 가 입력 행 수 {len(U)} 와 다르다."
            )
        return pred.set_axis(U.index)

    def _chance_z(self) -> float:
        if not get(self.cfg, "uncertainty.use_chance_constraint"):
            return 0.0
        return float(get(self.cfg, "uncertainty.chance_z", 0.0))

    def _evaluate_lazy(self, U: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame | None:
        """σ 를 필요한 행에만 계산하는 평가. 결과가 달라질 수 있으면 None (호출 쪽이 전부 계산).

        σ 계산(보조 앙상블 예측)이 평가 시간의 3분의 2를 차지한다. σ ≥ 하한(std_floor)이고
        판정값 μ − z·σ 는 σ 가 클수록 작아지므로, 하한 σ 로 계산한 값은 "가장 유리한 경우"다.

          1. 하한 σ 로도 실행 불가인 행은 실제로도 실행 불가 → σ 를 계산하지 않는다.
             실행 가능할 수 있는 행에만 σ 를 계산한다. 실행 가능 해가 있으면 여기서 끝.
          2. 실행 가능 해가 없으면 "가장 근접한 조건"(미달량 합 최소)을 찾아야 한다.
             하한 σ 로 계산한 미달량은 실제 미달량의 하한이다. 그 하한이 지금까지 정확히
             계산한 최소 미달량보다 큰 행은 최소가 될 수 없다 → 나머지 행에만 σ 를 계산한다.
        """
        mean = self._aligned(self.predictor.predict_mean(X), U)
        X = X.set_axis(U.index)
        n = len(U)
        floor = np.asarray(
            getattr(self.predictor, "std_floor", None) or (0.0, 0.0), dtype=float
        )
        std = np.tile(floor, (n, 1))
        exact = np.zeros(n, dtype=bool)
        distance = self.domain.distance(X) if self.domain is not None else None

        def assemble() -> pd.DataFrame:
            pred = mean.assign(ni_std=std[:, 0], co_std=std[:, 1])
            return self._assemble(U, X, pred, distance)

        def refine(rows: np.ndarray) -> bool:
            """rows(위치)의 σ 를 실제로 계산한다. 하한보다 작은 σ 가 나오면 False."""
            rows = rows[~exact[rows]]
            if rows.size == 0:
                return True
            got = np.asarray(self.predictor.predict_std(X.iloc[rows]), dtype=float)
            std[rows] = got
            exact[rows] = True
            return not (got < floor - 1e-9).any()

        def floor_broken() -> None:
            warnings.warn(
                "예측기의 std_floor 보다 작은 σ 가 나왔다. σ 를 전부 다시 계산한다.",
                RuntimeWarning,
                stacklevel=3,
            )

        # 1. 실행 가능할 수 있는 행
        out = assemble()
        maybe = np.flatnonzero(out["feasible"].to_numpy())
        if maybe.size:
            if not refine(maybe):
                return floor_broken()
            out = assemble()

        # 2. 실행 가능 해가 없으면 가장 근접한 조건의 후보
        if not out["feasible"].any():
            candidate = out["hard_ok"].to_numpy()
            mu = mean[["ni_pred", "co_pred"]].to_numpy(dtype=float)
            chunk = 512
            while True:
                short = self._shortfall(mu, std).sum(axis=1)
                known = candidate & exact & np.isfinite(short)
                best = short[known].min() if known.any() else np.inf
                todo = np.flatnonzero(candidate & ~exact & (short <= best))
                if todo.size == 0:
                    break
                todo = todo[np.argsort(short[todo], kind="stable")][:chunk]
                if not refine(todo):
                    return floor_broken()
                chunk *= 4
            out = assemble()

        out["std_exact"] = exact
        return out

    def _shortfall(self, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
        """목표 미달량 (n, 2), 열 순서 [ni, co]: max(목표 − (μ − z·σ), 0)."""
        target = np.array(
            [self.target["ni_recovery_pct"], self.target["co_recovery_pct"]],
            dtype=float,
        )
        # 확률 제약을 끈 채(z = 0) σ 가 inf 면 0 × inf = NaN 이다 — 그 행은 예측 실패로 걸러진다
        with np.errstate(invalid="ignore"):
            return np.clip(target - (mu - self._chance_z() * std), 0.0, None)

    def _assemble(
        self,
        U: pd.DataFrame,
        X: pd.DataFrame,
        pred: pd.DataFrame,
        distance: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """예측(평균 · σ)이 정해진 뒤의 계산: 판정값 · 미달량 · 제약 · 비용."""
        out = pd.concat([U, pred[PRED_COLS]], axis=1)
        # 예측 모델 학습 범위 판정 (선택 열). 범위 정보가 없는 예측기는 '범위 안'으로 본다.
        for col in RANGE_COLS:
            out[col] = pred[col].astype(bool) if col in pred else True
        # 공정 조건이 학습 범위 밖이면 1. prefer 모드의 첫 정렬 기준 (rank_keys)
        out["range_out"] = (~out["range_process_ok"]).astype(int)
        out["acid_per_feed"] = out["acid_l"] / self.feed["feed_kg"]
        out["uncertainty"] = out["ni_std"] + out["co_std"]

        z = self._chance_z()
        out["ni_judged"] = out["ni_pred"] - z * out["ni_std"]
        out["co_judged"] = out["co_pred"] - z * out["co_std"]
        short = self._shortfall(
            out[["ni_pred", "co_pred"]].to_numpy(dtype=float),
            out[["ni_std", "co_std"]].to_numpy(dtype=float),
        )
        out["shortfall_ni"] = short[:, 0]
        out["shortfall_co"] = short[:, 1]
        out["shortfall_total"] = out["shortfall_ni"] + out["shortfall_co"]

        if self.domain is not None:
            out["domain_distance"] = (
                self.domain.distance(X) if distance is None else distance
            )

        results = self._constraints(out)
        hard = [name for name in results if not name.startswith("target_")]
        for name, (ok, viol) in results.items():
            out[f"ok_{name}"] = ok
            out[f"viol_{name}"] = viol
        out["hard_ok"] = out[[f"ok_{n}" for n in hard]].all(axis=1)
        out["feasible"] = out[[f"ok_{n}" for n in results]].all(axis=1)
        out["violation"] = out[[f"viol_{n}" for n in results]].sum(axis=1)
        if E.enabled(self.cfg):
            out = out.join(E.evaluate(out, self.feed, self.cfg))
        out["cost"] = self.cost(out)
        return out

    def cost(self, df: pd.DataFrame) -> pd.Series:
        """최소화할 값. economics 목적 함수에 따라 (COST_BASED_OPTIMIZATION.md 7장):

        acid_proxy : Σ cost.weights × 변수 (종전 — 황산 L)
        cost_min   : 실제 원가 합 c_total (원)          — B안: 목표는 제약으로 지키며 원가 최소
        profit_max : −(금속 가치 − 원가) (원)           — C안: 목표는 제약으로 지키며 이익 최대
        """
        objective = E.objective(self.cfg)
        if objective == "acid_proxy":
            weights = get(self.cfg, "cost.weights", {"acid_l": 1.0})
            total = pd.Series(0.0, index=df.index)
            for var, w in weights.items():
                if w:
                    total += w * df[var]
            return total
        econ = df if "c_total" in df else E.evaluate(df, self.feed, self.cfg)
        if objective == "cost_min":
            return econ["c_total"]
        return -econ["profit"]

    def _attach_feed(self, U: pd.DataFrame) -> pd.DataFrame:
        X = U.copy()
        for col, value in self.feed.items():
            if col != "batch_id":
                X[col] = value
        return X

    def _constraints(self, out: pd.DataFrame) -> dict[str, C.ConstraintResult]:
        results: dict[str, C.ConstraintResult] = {}
        # 예측 실패 후보는 목표 미달 대체안에서도 제외한다. 확률 제약을 꺼도
        # 표시 구간에 σ를 쓰므로 유한하고 음수가 아닌 불확실성이 필요하다.
        prediction_ok = np.isfinite(out[PRED_COLS]).all(axis=1) & out[
            ["ni_std", "co_std"]
        ].ge(0).all(axis=1)
        results["prediction"] = (
            prediction_ok,
            pd.Series(0.0, index=out.index).where(prediction_ok, np.inf),
        )
        for var, spec in self.variables.items():
            results[f"box_{var}"] = C.box(out, var, spec["min"], spec["max"])

        for col, spec in (self.cfg.get("ratio_constraints") or {}).items():
            spec = spec or {}
            if spec.get("min") is not None or spec.get("max") is not None:
                results[f"ratio_{col}"] = C.ratio(
                    out, col, spec.get("min"), spec.get("max")
                )

        if self.domain is not None:
            results["domain"] = C.bounded(
                out["domain_distance"], hi=self.domain.threshold
            )

        # 예측 모델 학습 범위: exclude 모드에서만 제약. prefer 는 정렬 순서(rank_keys)로,
        # flag 는 recommend 의 경고로 처리한다.
        # 원료 범위(range_feed_ok)는 고를 수 없는 값이라 제약에 넣지 않는다.
        if self.model_range_mode == "exclude":
            in_range = out["range_process_ok"]
            results["model_range"] = (
                in_range,
                pd.Series(0.0, index=out.index).where(in_range, 1.0),
            )

        results["target_ni"] = C.target(
            out, "ni_judged", self.target["ni_recovery_pct"]
        )
        results["target_co"] = C.target(
            out, "co_judged", self.target["co_recovery_pct"]
        )
        return results


# ── 출력 구조 ──────────────────────────────────────────────


@dataclass
class Recipe:
    """추천 결과. to_dict() 가 P5 로 넘어가는 JSON 스키마다 (README 4.3)."""

    status: str
    target: dict
    batch_id: str | None = None
    recipe: dict | None = None  # acid_l, temp_c, time_hr, acid_per_feed
    prediction: dict | None = None  # {"ni": {mean, low, high}, "co": {...}}
    shortfall: dict | None = None  # infeasible 일 때 {"ni": %p, "co": %p}
    confidence: str | None = None  # high | medium | low
    similar_batches: int | None = None
    domain_distance: float | None = None
    message: str = ""
    # 경고 문자열 목록. 첫 단어로 종류를 가른다: "황산 · 온도 · 시간 …" 공정 조건이 학습 범위 밖,
    # "원료 …" 원료가 학습 범위 밖, "원가 …" 배치 원가가 기준 초과,
    # "성분 …" 실측이 아닌(결측을 등급 중앙값으로 채운) 성분값으로 추천 (2026-12-04 추가).
    # "원가" · "성분" 은 알림이다 — 데이터 밖 조건이 아니라서 화면 상태와 공정 시연을 바꾸지 않는다
    warnings: list = field(default_factory=list)
    # 실제 단가 기반 원가 내역 (economics.enabled 일 때). 단가 가정 · 근거 포함
    economics: dict | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"status 는 {STATUSES} 중 하나여야 한다: {self.status}")

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": self.status,
            "batch_id": self.batch_id,
            "target": self.target,
            "recipe": self.recipe,
            "prediction": self.prediction,
            "shortfall": self.shortfall,
            "confidence": self.confidence,
            "similar_batches": self.similar_batches,
            "domain_distance": self.domain_distance,
            "message": self.message,
            "warnings": list(self.warnings),
            "economics": self.economics,
            "meta": self.meta,
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)
