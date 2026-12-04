"""예측기 인터페이스 · 가짜 모델 · 어댑터.

소유자: P4  (이 파일은 P4만 수정한다)

Module 3 내부의 모든 예측기는 Predictor 형태로 맞춘다.
  입력: 여러 행 DataFrame (배치)
  출력: 같은 행 수 · 같은 index, 컬럼 ni_pred, co_pred, ni_std, co_std

P3 의 RecoveryModel.predict() 는 ndarray (n, 2) 를 반환하므로
RecoveryModelAdapter 로 감싸서 쓴다 (P3 시그니처는 변경 금지).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar, Protocol, runtime_checkable

import numpy as np
import pandas as pd

PRED_COLS = ["ni_pred", "co_pred", "ni_std", "co_std"]
TARGET_COLS = ["ni_recovery_pct", "co_recovery_pct"]

# 예측 모델 학습 범위(1~99 백분위) 판정 — 선택 열. 범위 정보가 있는 예측기만 돌려준다.
#   range_process_ok : 공정 조건(Module 3 가 고르는 값)이 모두 범위 안
#   range_feed_ok    : 원료 성분 · 투입량(사용자가 주는 값)이 모두 범위 안
RANGE_COLS = ["range_process_ok", "range_feed_ok"]
RANGE_PROCESS_COLS = ("acid_l", "temp_c", "time_hr")
RANGE_FEED_COLS = (
    "ni_pct", "co_pct", "li_pct", "mn_pct",
    "cu_pct", "fe_pct", "al_pct", "feed_kg",
)  # fmt: skip


@runtime_checkable
class Predictor(Protocol):
    """필수 열: PRED_COLS. 선택 열: RANGE_COLS (없으면 Problem 이 '범위 안'으로 본다).

    선택 메서드 (셋 다 있으면 Problem.evaluate(lazy_std=True) 가 σ 를 필요한 행에만 계산한다):
      predict_mean(X) → DataFrame   ni_pred · co_pred (+ RANGE_COLS). σ 는 계산하지 않는다
      predict_std(X)  → ndarray (n, 2)   열 순서 [ni, co]
      std_floor       → (ni, co) | None  모든 행에서 σ 가 이 값 이상이라는 하한. 모르면 None
    """

    name: str

    def predict(self, X: pd.DataFrame) -> pd.DataFrame: ...


def supports_staged(predictor) -> bool:
    """평균과 σ 를 따로 계산할 수 있는 예측기인가 (Problem.evaluate 의 lazy_std 경로)."""
    return all(hasattr(predictor, m) for m in ("predict_mean", "predict_std"))


def _frame(index: pd.Index, ni, co, ni_std, co_std) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ni_pred": np.asarray(ni, dtype=float),
            "co_pred": np.asarray(co, dtype=float),
            "ni_std": np.asarray(ni_std, dtype=float),
            "co_std": np.asarray(co_std, dtype=float),
        },
        index=index,
    )


class MockAnalyticPredictor:
    """개발·검증용 해석적 가짜 모델. 결과 수치로 쓰지 않는다.

    가산형 포화 모델 (상수는 analysis/calibrate_mock.py 로 원본 데이터에 맞춤):

        회수율 = b0 + b_acid·g(산 비율, s_acid) + b_temp·g(온도 − 40, s_temp)
                    + b_time·g(시간, s_time) − b_imp·불순물 합,   g(x, s) = 1 − exp(−x/s)

    - 결정 변수마다 증가하다가 둔해진다 (원본 잔차가 가운데 +, 양 끝 − 인 패턴)
    - 100% 로 자른다
    - 결정 변수에 대해 단조 비감소 → 최소 황산량 정답을 이분 탐색으로 구할 수 있다
    - σ 는 상수 (보정 잔차 RMSE)
    """

    name = "mock_analytic"

    DEFAULT_NI: ClassVar[dict] = {
        "b0": 60.94,
        "acid": 19.93,
        "temp": 11.57,
        "time": 14.36,
        "impurity": 0.8919,
    }
    DEFAULT_CO: ClassVar[dict] = {
        "b0": 55.59,
        "acid": 19.52,
        "temp": 13.65,
        "time": 13.35,
        "impurity": 1.254,
    }

    def __init__(
        self,
        acid_scale: float = 6.0,
        temp_scale: float = 29.16,
        time_scale: float = 3.154,
        temp_origin: float = 40.0,
        cap: float = 100.0,
        ni: dict | None = None,
        co: dict | None = None,
        std: dict | None = None,
    ):
        self.acid_scale = acid_scale
        self.temp_scale = temp_scale
        self.time_scale = time_scale
        self.temp_origin = temp_origin
        self.cap = cap
        self.ni = {**self.DEFAULT_NI, **(ni or {})}
        self.co = {**self.DEFAULT_CO, **(co or {})}
        self.std = {"ni": 1.62, "co": 1.84, **(std or {})}

    @staticmethod
    def _sat(x, scale):
        return 1.0 - np.exp(-np.asarray(x, dtype=float) / scale)

    def _recovery(self, X: pd.DataFrame, coef: dict) -> np.ndarray:
        impurity = X["cu_pct"] + X["fe_pct"] + X["al_pct"]
        value = (
            coef["b0"]
            + coef["acid"] * self._sat(X["acid_l"] / X["feed_kg"], self.acid_scale)
            + coef["temp"] * self._sat(X["temp_c"] - self.temp_origin, self.temp_scale)
            + coef["time"] * self._sat(X["time_hr"], self.time_scale)
            - coef["impurity"] * impurity
        )
        return np.minimum(np.asarray(value, dtype=float), self.cap)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        n = len(X)
        return _frame(
            X.index,
            self._recovery(X, self.ni),
            self._recovery(X, self.co),
            np.full(n, self.std["ni"]),
            np.full(n, self.std["co"]),
        )

    # σ 가 상수라 평균 · σ 를 나눠 계산해도 결과가 같다 (lazy_std 경로 검증용)
    @property
    def std_floor(self) -> tuple[float, float]:
        return float(self.std["ni"]), float(self.std["co"])

    def predict_mean(self, X: pd.DataFrame) -> pd.DataFrame:
        # predict 를 고쳐 쓴 하위 클래스가 붙인 열(RANGE_COLS 등)은 그대로 둔다
        return self.predict(X).drop(columns=["ni_std", "co_std"])

    def predict_std(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile(self.std_floor, (len(X), 1))


class RecoveryModelAdapter:
    """P3 RecoveryModel (predict → ndarray (n, 2), 열 순서 [ni, co]) 을 Predictor 로 감싼다.

    불확실성은 std_fn → model.predict_std → 0 순서로 찾는다.
    """

    def __init__(
        self,
        model,
        std_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
        name: str | None = None,
    ):
        self.model = model
        self.std_fn = std_fn
        self.name = name or f"real:{type(model).__name__}"

    @property
    def has_std(self) -> bool:
        return self.std_fn is not None or hasattr(self.model, "predict_std")

    @property
    def feature_range(self) -> pd.DataFrame | None:
        """Module 2 학습 범위표 (index = 특성, 열 p01 · p99). 없으면 None."""
        rng = getattr(self.model, "feature_range_", None)
        if rng is None or not {"p01", "p99"} <= set(rng.columns):
            return None
        return rng

    def _out_of_range(self, X: pd.DataFrame, cols) -> pd.DataFrame:
        """열별 '범위 밖' bool 표. Module 2 predict_batch 와 같은 기준 (v < p01 또는 v > p99).

        predict_batch 의 warnings 문자열을 읽지 않고 같은 범위표를 직접 비교한다 —
        문구가 바뀌어도 깨지지 않고, 9.3만 행을 벡터 연산으로 한 번에 처리한다.
        """
        rng = self.feature_range
        cols = [c for c in cols if c in X.columns and c in rng.index]
        values = X[cols].astype(float)
        lo = rng.loc[cols, "p01"].astype(float)
        hi = rng.loc[cols, "p99"].astype(float)
        return values.lt(lo, axis=1) | values.gt(hi, axis=1)

    def range_violations(self, X: pd.DataFrame) -> list[dict]:
        """X 의 첫 행(추천 조건 1건)에서 학습 범위 밖인 항목 목록 — 경고 문구용."""
        if self.feature_range is None or X.empty:
            return []
        rng = self.feature_range
        out = []
        for kind, cols in (("process", RANGE_PROCESS_COLS), ("feed", RANGE_FEED_COLS)):
            flags = self._out_of_range(X.iloc[[0]], cols).iloc[0]
            for col in flags.index[flags.to_numpy()]:
                out.append(
                    {
                        "kind": kind,
                        "column": col,
                        "value": float(X.iloc[0][col]),
                        "p01": float(rng.loc[col, "p01"]),
                        "p99": float(rng.loc[col, "p99"]),
                    }
                )
        return out

    def _mean(self, X: pd.DataFrame):
        """P3 의 predict_batch 가 있으면 그쪽을 쓴다.

        predict_batch 는 predict 와 같은 예측에 입력 검증(성분 합 100% 초과, 공정 값
        0 이하, 학습 범위 1~99% 밖 등)을 더해 주고, 걸린 행은 NaN 으로 돌려준다.
        없으면 종전대로 predict 를 부른다.
        """
        try:
            from module2_prediction.inference import predict_batch
        except Exception:
            return self.model.predict(X)
        if not hasattr(self.model, "feature_range_"):
            return self.model.predict(X)
        out = predict_batch(self.model, X, mode="optimization")
        return out[["ni_recovery_pct_pred", "co_recovery_pct_pred"]].to_numpy(dtype=float)

    @property
    def std_floor(self) -> tuple[float, float] | None:
        """모든 행에서 σ ≥ 이 값 (ni, co). 근거가 없으면 None.

        P3 predict_std 는 σ = sqrt(잔차 RMSE² + 앙상블 편차²) 이라 잔차 RMSE(행마다 같은 상수)가
        하한이다. std_fn 을 따로 준 경우는 식을 모르므로 None, predict_std 가 없으면 σ = 0 이다.
        Problem.evaluate 가 계산한 σ 로 이 하한을 다시 확인하고, 어긋나면 전부 다시 계산한다.
        """
        if self.std_fn is not None:
            return None
        if not hasattr(self.model, "predict_std"):
            return 0.0, 0.0
        base = getattr(self.model, "residual_rmse_", None)
        if base is None:
            return None
        base = np.asarray(base, dtype=float).ravel()
        if base.shape != (2,) or not np.isfinite(base).all() or (base < 0).any():
            return None
        return float(base[0]), float(base[1])

    def predict_mean(self, X: pd.DataFrame) -> pd.DataFrame:
        """평균 예측 + 학습 범위 판정. σ 는 계산하지 않는다 (ni_pred · co_pred · RANGE_COLS)."""
        mean = np.asarray(self._mean(X), dtype=float)
        if mean.shape != (len(X), 2):
            raise ValueError(
                f"predict() 는 shape ({len(X)}, 2) 를 반환해야 한다. 받은 shape: {mean.shape}"
            )
        out = pd.DataFrame({"ni_pred": mean[:, 0], "co_pred": mean[:, 1]}, index=X.index)
        if self.feature_range is not None:
            out["range_process_ok"] = (
                ~self._out_of_range(X, RANGE_PROCESS_COLS).any(axis=1).to_numpy()
            )
            out["range_feed_ok"] = (
                ~self._out_of_range(X, RANGE_FEED_COLS).any(axis=1).to_numpy()
            )
        return out

    def predict_std(self, X: pd.DataFrame) -> np.ndarray:
        """σ (n, 2), 열 순서 [ni, co]. std_fn → model.predict_std → 0 순서로 찾는다."""
        if self.std_fn is not None:
            std = self.std_fn(X)
        elif hasattr(self.model, "predict_std"):
            std = self.model.predict_std(X)
        else:
            std = np.zeros((len(X), 2))
        std = np.asarray(std, dtype=float)
        if std.shape != (len(X), 2):
            raise ValueError(
                f"std shape {std.shape} 가 예측 shape {(len(X), 2)} 와 다르다."
            )
        return std

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        mean = self.predict_mean(X)
        std = self.predict_std(X)
        out = _frame(X.index, mean["ni_pred"], mean["co_pred"], std[:, 0], std[:, 1])
        for col in RANGE_COLS:
            if col in mean:
                out[col] = mean[col].to_numpy()
        return out


class ProxyRFPredictor:
    """개발용 임시 대리 모델 (결측 없는 행만으로 학습한 RandomForest 2개).

    최종 산출물이 아니다. artifacts/ 에만 저장하고 커밋하지 않는다.
    std 는 트리별 예측의 표준편차.
    """

    name = "proxy_rf"

    DEFAULT_FEATURES = (
        "ni_pct", "co_pct", "li_pct", "mn_pct",
        "cu_pct", "fe_pct", "al_pct",
        "feed_kg", "acid_l", "temp_c", "time_hr",
    )  # fmt: skip

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        n_estimators: int = 300,
        random_state: int = 0,
    ):
        self.feature_cols = list(feature_cols or self.DEFAULT_FEATURES)
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.models_: dict = {}

    def fit(self, df: pd.DataFrame) -> ProxyRFPredictor:
        from sklearn.ensemble import RandomForestRegressor

        data = df.dropna(subset=self.feature_cols + TARGET_COLS)
        X = data[self.feature_cols].to_numpy(dtype=float)
        for target in TARGET_COLS:
            rf = RandomForestRegressor(
                n_estimators=self.n_estimators, random_state=self.random_state
            )
            self.models_[target] = rf.fit(X, data[target].to_numpy(dtype=float))
        self.n_train_ = len(data)
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.models_:
            raise RuntimeError("fit() 을 먼저 호출해야 한다.")
        values = X[self.feature_cols].to_numpy(dtype=float)
        stats = {}
        for target, rf in self.models_.items():
            per_tree = np.stack([tree.predict(values) for tree in rf.estimators_])
            stats[target] = (per_tree.mean(axis=0), per_tree.std(axis=0))
        (ni, ni_std), (co, co_std) = stats["ni_recovery_pct"], stats["co_recovery_pct"]
        return _frame(X.index, ni, co, ni_std, co_std)


def build_predictor(cfg: dict) -> Predictor:
    """config 의 predictor.type 에 따라 예측기를 만든다."""
    pcfg = cfg["predictor"]
    kind = pcfg["type"]

    if kind == "mock_analytic":
        return MockAnalyticPredictor(**(pcfg.get("mock") or {}))

    if kind in ("proxy_rf", "real"):
        path = pcfg.get("path")
        if not path:
            raise ValueError(f"predictor.type={kind} 에는 predictor.path 가 필요하다.")
        import joblib

        obj = joblib.load(path)
        if kind == "proxy_rf":
            return obj
        return RecoveryModelAdapter(obj, name=pcfg.get("version") or None)

    raise ValueError(f"알 수 없는 predictor.type: {kind}")
