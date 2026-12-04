"""배치 추론 · 혼합 원료 예시.

소유자: P3  (이 파일은 P3만 수정한다)

Module 3 는 joblib 으로 RecoveryModel 을 불러 predict() 를 직접 쓸 수 있다 (RecoveryModelAdapter).
predict_batch() 는 같은 모델에 입력 검증·적용 범위 상태를 덧붙인 화면·API 용 함수다.

status
  ok             정상 예측
  out_of_domain  학습 자료 1~99 백분위 범위 밖 입력이 있음 → 예측은 하되 정상 추천으로 쓰지 않는다
  invalid_input  필수 값 누락 또는 물리적으로 불가능한 값 → 예측하지 않음
"""

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data import load_module1
from .model import RecoveryModel


def load_model(path=C.MODEL_PATH) -> RecoveryModel:
    return joblib.load(path)


def predict_batch(model: RecoveryModel, candidates: pd.DataFrame, mode: str = "optimization") -> pd.DataFrame:
    """행 순서·index 를 보존해 Ni·Co 예측과 상태를 반환한다.

    mode="optimization": 공정 4변수가 모두 필요 (추천 후보 평가)
    mode="historical"  : 공정 값이 빠진 과거 배치도 모델 정책이 허용하면 예측
    """
    if mode not in ("optimization", "historical"):
        raise ValueError(mode)
    X = candidates.copy()
    for col in C.FEATURE_COLS:
        # 일반 float64 · NaN 으로 맞춘다. 결측 허용 자료형(Float64 · Int64, pd.NA)을 그대로 두면
        # 비교 결과에 NA 가 섞여 아래 마스크를 만들다가 배치 전체가 실패한다 (TypeError).
        values = pd.to_numeric(X[col], errors="coerce") if col in X else np.nan
        X[col] = pd.Series(values, index=X.index).astype("float64")
    # 행마다 파이썬 반복을 돌지 않는다 — Module 3 가 후보 9.3만 행을 한 번에 넘긴다.
    n = len(X)
    invalid = np.zeros(n, dtype=bool)
    outside = np.zeros(n, dtype=bool)
    notes = np.full(n, "", dtype=object)

    def flag(mask, state, msg):
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return
        notes[mask] = np.where(notes[mask] == "", msg, notes[mask] + "; " + msg)
        (invalid if state == "invalid_input" else outside)[mask] = True

    need = C.PROCESS if mode == "optimization" else ["feed_kg"]
    flag(X[need].isna().any(axis=1).to_numpy(), "invalid_input", "필수 공정 값 누락")
    # 무한대는 숫자로 읽히지만 물리적으로 불가능한 값이다. 통과시키면 모델이 그 행 하나 때문에
    # 배치 전체를 거절한다 (ValueError).
    flag(np.isinf(X[C.FEATURE_COLS].to_numpy(dtype=float)).any(axis=1), "invalid_input",
         "유한하지 않은 값 (inf)")
    flag((X[C.COMPOSITION] < 0).any(axis=1) | (X[C.COMPOSITION].sum(axis=1) > 100), "invalid_input",
         "성분 값이 0~100 wt% 범위를 벗어남")
    flag(((X[C.PROCESS] <= 0) & X[C.PROCESS].notna()).any(axis=1), "invalid_input", "공정 값이 0 이하")
    no_grade = ("grade" not in X) or X["grade"].isna()
    flag(np.asarray(no_grade & X[C.COMPOSITION].isna().any(axis=1)), "invalid_input",
         "성분 결측인데 등급 정보 없음")

    rng = model.feature_range_
    for col in C.FEATURE_COLS:
        v = X[col]
        out = (v < rng.loc[col, "p01"]) | (v > rng.loc[col, "p99"])
        flag(out.to_numpy(), "out_of_domain", f"{col} 학습 범위(1~99%) 밖")

    pred = np.full((n, 2), np.nan)
    ok = ~invalid
    if ok.any():
        pred[ok] = model.predict(X.loc[ok])
    rejected = ok & np.isnan(pred).any(axis=1)
    flag(rejected, "invalid_input", "모델 정책상 공정 결측 입력은 예측하지 않음")

    # invalid_input 이 out_of_domain 보다 우선한다
    status = np.where(invalid, "invalid_input", np.where(outside, "out_of_domain", "ok"))
    result = {
        "ni_recovery_pct_pred": pred[:, 0], "co_recovery_pct_pred": pred[:, 1],
        "status": pd.Series(status, index=X.index, dtype=object),
        # tolist(): 종전(Series.map)과 같은 dtype 으로 추론되게 한다
        "warnings": pd.Series(notes.tolist(), index=X.index),
        "model_version": model.model_version,
    }
    if hasattr(model, "conformal_"):
        # 위에서 구한 예측을 그대로 쓴다. 입력 오류 행은 예측하지 않았으므로(NaN) 구간도 NaN 이다.
        # X 전체를 다시 예측하면 입력 오류 행 하나(예: 온도 −273.15 ℃)가 배치 전체를 실패시킨다.
        lower, upper = model.predict_interval(X, level=0.90, joint=True, pred=pred)
        # 보정 구간은 학습 적용 범위 안의 정상 입력에만 제시한다.
        unreliable = status != "ok"
        lower[unreliable] = np.nan
        upper[unreliable] = np.nan
        result.update({
            "ni_recovery_pct_lower_90": lower[:, 0],
            "ni_recovery_pct_upper_90": upper[:, 0],
            "co_recovery_pct_lower_90": lower[:, 1],
            "co_recovery_pct_upper_90": upper[:, 1],
        })
    return pd.DataFrame(result, index=X.index)


def mix_materials(a: dict, b: dict, ratio_a: float, total_feed_kg: float,
                  composition_fill: dict | None = None) -> dict:
    """같은 질량 기준 성분 가중 평균. 혼합 등급은 임의로 만들지 않는다(grade=None).

    결측 성분은 composition_fill[원료등급][성분] (학습 자료 등급별 중앙값) 으로 원료별로 먼저 채운다.
    혼합물의 회수율 실측이 없으므로 이 결과는 추론 예시이지 정확도 검증이 아니다.
    """
    def complete(m):
        m = dict(m)
        for col in C.COMPOSITION:
            if m.get(col) is None or pd.isna(m.get(col)):
                if not composition_fill or m.get("grade") not in composition_fill:
                    raise ValueError(f"{col} 결측을 채울 등급 정보가 없음")
                m[col] = composition_fill[m["grade"]][col]
        return m

    a, b = complete(a), complete(b)
    mix = {col: ratio_a * a[col] + (1 - ratio_a) * b[col] for col in C.COMPOSITION}
    mix.update(feed_kg=total_feed_kg, grade=None)
    return mix


def grade_medians(model: RecoveryModel) -> dict:
    """모델 학습 시 사용한 등급별 성분 중앙값 (혼합 예시용)."""
    imp = model.pipelines_[C.TARGETS[0]].named_steps["impute"]
    return imp.grade_median_[C.COMPOSITION].to_dict(orient="index")


def demo() -> None:
    model = load_model()
    df = load_module1()  # 대치 전 NaN 복원본
    base = df[df["process_complete"] & df["composition_complete"]].head(3)
    cand = base[["grade"] + C.FEATURE_COLS].copy()
    cand.loc[cand.index[1], "temp_c"] = np.nan          # 공정 값 누락 → invalid_input
    cand.loc[cand.index[2], "acid_l"] = 3000            # 학습 범위 밖 → out_of_domain
    print(pd.concat([cand[C.DECISION], predict_batch(model, cand)], axis=1).to_string())

    a = df[df["grade"] == "A"].iloc[0].to_dict()
    b = df[df["grade"] == "C"].iloc[0].to_dict()
    mix = mix_materials(a, b, 0.7, total_feed_kg=150.0, composition_fill=grade_medians(model))
    rows = pd.DataFrame([{**mix, "acid_l": acid, "temp_c": 85.0, "time_hr": 6.0} for acid in (800, 1100, 1400)])
    print("\nA:C = 7:3 혼합, 원료 150kg, 85℃, 6h")
    print(pd.concat([rows[["acid_l"]], predict_batch(model, rows)], axis=1).to_string())


if __name__ == "__main__":
    demo()
