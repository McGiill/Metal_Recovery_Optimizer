"""시간순 전방 CV, 지표, 하위군 집계.

소유자: P3  (이 파일은 P3만 수정한다)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support, r2_score)
from sklearn.model_selection import TimeSeriesSplit

from . import config as C
from .model import RecoveryModel

TRACK_COLS = ["batch_id", "batch_seq", "grade", "process_complete", "composition_complete",
              "missing_temp_c", "missing_time_hr"]


def use_m1_filled(df: pd.DataFrame) -> pd.DataFrame:
    """비교용: Module 1 이 전체 420행으로 대치한 값을 그대로 쓴 프레임 (누수 포함 참고 기준)."""
    out = df.copy()
    for col in C.FEATURE_COLS:
        out[col] = out[f"m1_filled_{col}"]
    return out


def predict_frame(model: RecoveryModel, frame: pd.DataFrame, fold=-1) -> pd.DataFrame:
    pred = model.predict(frame)
    out = frame[TRACK_COLS + C.TARGETS].copy()
    for j, t in enumerate(C.TARGETS):
        out[f"{t}_pred"] = pred[:, j]
    out["fold"] = fold
    out["n_train"] = model.n_train_
    return out


def forward_cv(make_model, dev: pd.DataFrame, n_splits=C.N_CV_SPLITS, m1_filled=False):
    """확장 윈도 전방 CV. 대치·파생·스케일·모델은 매 fold 의 train 에서만 fit 한다.

    m1_filled=True 는 Module 1 전역 대치값을 그대로 쓰는 참고 실험이다.
    """
    data = use_m1_filled(dev) if m1_filled else dev
    parts = []
    for fold, (tr, va) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(data)):
        train, val = data.iloc[tr], data.iloc[va]
        model = make_model().fit(train, train[C.TARGETS])
        frame = predict_frame(model, val, fold)
        # 하위군 표시는 대치 전 결측 기준으로 유지
        frame[["process_complete", "missing_temp_c", "missing_time_hr", "composition_complete"]] = \
            dev.iloc[va][["process_complete", "missing_temp_c", "missing_time_hr",
                          "composition_complete"]].to_numpy()
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def metrics(frame: pd.DataFrame) -> dict:
    n = len(frame)
    covered = frame.dropna(subset=[f"{t}_pred" for t in C.TARGETS])
    res = {"n_eval": n, "coverage": len(covered) / n if n else np.nan}
    if len(covered) < 2:
        return res
    rmses = []
    for t in C.TARGETS:
        key = t.split("_")[0]  # ni / co
        y, p = covered[t], covered[f"{t}_pred"]
        res[f"rmse_{key}"] = float(np.sqrt(mean_squared_error(y, p)))
        res[f"mae_{key}"] = float(mean_absolute_error(y, p))
        res[f"r2_{key}"] = float(r2_score(y, p))
        rmses.append(res[f"rmse_{key}"])
    res["rmse_mean"] = float(np.mean(rmses))
    return res


SUBGROUPS = {
    "primary_process_complete": lambda f: f["process_complete"].astype(bool),
    "all_rows": lambda f: pd.Series(True, index=f.index),
    "temp_missing_only": lambda f: f["missing_temp_c"].astype(bool) & ~f["missing_time_hr"].astype(bool),
    "time_missing_only": lambda f: f["missing_time_hr"].astype(bool) & ~f["missing_temp_c"].astype(bool),
    "temp_and_time_missing": lambda f: f["missing_temp_c"].astype(bool) & f["missing_time_hr"].astype(bool),
    "composition_imputed": lambda f: ~f["composition_complete"].astype(bool),
}


def summarize(oof: pd.DataFrame, name: str) -> dict:
    """주 지표: fold 별 공정 완전군 Ni·Co 평균 RMSE 의 평균·표준편차."""
    per_fold = [metrics(f[f["process_complete"].astype(bool)]).get("rmse_mean", np.nan)
                for _, f in oof.groupby("fold")]
    out = {"spec": name, "cv_rmse_mean": float(np.mean(per_fold)),
           "cv_rmse_std": float(np.std(per_fold)), "fold_rmse": per_fold,
           "n_train_last_fold": int(oof["n_train"].iloc[-1])}
    for sub, sel in SUBGROUPS.items():
        for k, v in metrics(oof[sel(oof)]).items():
            out[f"{sub}.{k}"] = v
    return out


def paired_better(cand: dict, base: dict, min_wins: int = 3) -> bool:
    """복잡한 후보는 평균 RMSE 가 낮고 4 fold 중 min_wins 이상에서 이길 때만 채택한다."""
    c, b = np.array(cand["fold_rmse"]), np.array(base["fold_rmse"])
    return bool(c.mean() < b.mean() and (c < b).sum() >= min_wins)


def subgroup_table(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = [{"set": label, "subgroup": s, **metrics(frame[sel(frame)])} for s, sel in SUBGROUPS.items()]
    rows += [{"set": label, "subgroup": f"grade_{g}", **metrics(f)} for g, f in frame.groupby("grade")]
    return pd.DataFrame(rows)


def _conformal_quantile(values: np.ndarray, level: float) -> float:
    """유한 표본 보정을 적용한 split-conformal 분위수(method='higher')."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("conformal 보정에 사용할 유효 잔차가 없음")
    q = min(1.0, np.ceil((len(values) + 1) * float(level)) / len(values))
    return float(np.quantile(values, q, method="higher"))


def calibrate_conformal(oof: pd.DataFrame, levels=C.INTERVAL_LEVELS) -> dict:
    """시간순 CV의 OOF 절대잔차로 금속별·동시 예측구간 폭을 보정한다.

    marginal은 금속별 포함률, joint는 Ni·Co가 동시에 포함될 비율을 목표로 한다.
    joint는 금속별 RMSE로 잔차 크기를 정규화한 뒤 최대값을 사용한다.
    """
    valid = oof[oof["process_complete"].astype(bool)].dropna(
        subset=[f"{t}_pred" for t in C.TARGETS]
    )
    actual = valid[C.TARGETS].to_numpy(float)
    pred = valid[[f"{t}_pred" for t in C.TARGETS]].to_numpy(float)
    abs_error = np.abs(actual - pred)
    scale = np.sqrt(np.mean((actual - pred) ** 2, axis=0))
    if np.any(scale <= 0):
        raise ValueError("joint conformal 보정의 RMSE scale이 0 이하")
    joint_score = np.max(abs_error / scale, axis=1)
    marginal, joint = {}, {}
    for level in levels:
        key = f"{float(level):.2f}"
        marginal[key] = [_conformal_quantile(abs_error[:, j], level) for j in range(2)]
        joint[key] = (_conformal_quantile(joint_score, level) * scale).tolist()
    return {
        "method": "time_ordered_oof_conformal",
        "calibration_rows": int(len(valid)),
        "levels": [float(v) for v in levels],
        "rmse_scale": scale.tolist(),
        "marginal": marginal,
        "joint": joint,
        "note": "internal calibration; validate again on new future batches",
    }


def add_prediction_intervals(frame: pd.DataFrame, calibration: dict) -> pd.DataFrame:
    """예측 프레임에 marginal/joint 하한·상한을 추가한다."""
    out = frame.copy()
    for mode in ("marginal", "joint"):
        for key, widths in calibration[mode].items():
            pct = int(round(float(key) * 100))
            for j, target in enumerate(C.TARGETS):
                prefix = target.split("_")[0]
                pred_col = f"{target}_pred"
                out[f"{prefix}_{mode}_lower_{pct}"] = out[pred_col] - float(widths[j])
                out[f"{prefix}_{mode}_upper_{pct}"] = out[pred_col] + float(widths[j])
    return out


def interval_coverage_table(frame: pd.DataFrame, label: str, calibration: dict) -> pd.DataFrame:
    """전체와 등급별 예측구간의 경험적 포함률을 계산한다."""
    rows = []
    scopes = {"all": frame}
    scopes.update({f"grade_{g}": part for g, part in frame.groupby("grade")})
    for scope, part in scopes.items():
        valid = part.dropna(subset=[f"{t}_pred" for t in C.TARGETS])
        for mode in ("marginal", "joint"):
            for key, widths in calibration[mode].items():
                level = float(key)
                hits = []
                for j, target in enumerate(C.TARGETS):
                    err = np.abs(valid[target] - valid[f"{target}_pred"])
                    hits.append((err <= float(widths[j])).to_numpy())
                rows.append({
                    "set": label, "scope": scope, "mode": mode, "nominal_level": level,
                    "n": int(len(valid)), "ni_coverage": float(hits[0].mean()) if len(valid) else np.nan,
                    "co_coverage": float(hits[1].mean()) if len(valid) else np.nan,
                    "joint_coverage": float(np.logical_and(*hits).mean()) if len(valid) else np.nan,
                    "ni_half_width": float(widths[0]), "co_half_width": float(widths[1]),
                })
    return pd.DataFrame(rows)


def goal_classification_table(frame: pd.DataFrame, label: str, calibration: dict | None = None,
                              level: float = 0.90) -> pd.DataFrame:
    """Ni, Co, 동시 목표의 점예측·보수적 하한 판정을 평가한다."""
    rows = []
    valid = frame.dropna(subset=[f"{t}_pred" for t in C.TARGETS]).copy()
    scopes = {"all": valid}
    scopes.update({f"grade_{g}": part for g, part in valid.groupby("grade")})
    decisions = {"point": None}
    if calibration is not None:
        decisions[f"joint_lower_{int(level * 100)}"] = calibration["joint"][f"{level:.2f}"]
    for scope, part in scopes.items():
        actual_by_target = {
            "ni": part["ni_recovery_pct"] >= C.TARGET_GOAL["ni_recovery_pct"],
            "co": part["co_recovery_pct"] >= C.TARGET_GOAL["co_recovery_pct"],
        }
        actual_by_target["both"] = actual_by_target["ni"] & actual_by_target["co"]
        for decision, widths in decisions.items():
            ni_pred = part["ni_recovery_pct_pred"]
            co_pred = part["co_recovery_pct_pred"]
            if widths is not None:
                ni_pred = ni_pred - float(widths[0])
                co_pred = co_pred - float(widths[1])
            predicted = {
                "ni": ni_pred >= C.TARGET_GOAL["ni_recovery_pct"],
                "co": co_pred >= C.TARGET_GOAL["co_recovery_pct"],
            }
            predicted["both"] = predicted["ni"] & predicted["co"]
            for target in ("ni", "co", "both"):
                actual, pred = actual_by_target[target], predicted[target]
                tn, fp, fn, tp = confusion_matrix(actual, pred, labels=[False, True]).ravel()
                precision, recall, f1, _ = precision_recall_fscore_support(
                    actual, pred, average="binary", zero_division=0
                )
                n = len(part)
                rows.append({
                    "set": label, "scope": scope, "decision": decision, "target": target,
                    "n": int(n), "actual_positive": int(actual.sum()),
                    "predicted_positive": int(pred.sum()), "tn": int(tn), "fp": int(fp),
                    "fn": int(fn), "tp": int(tp),
                    "accuracy": float((tn + tp) / n) if n else np.nan,
                    "precision": float(precision), "recall": float(recall), "f1": float(f1),
                })
    return pd.DataFrame(rows)
