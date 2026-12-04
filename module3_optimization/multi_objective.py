"""추가구현(#8) — 다목적 최적화 + 파레토 프론티어.

소유자: P4  (이 파일은 P4만 수정한다)

단일 목적 추천(recommend)은 "목표를 지키는 조건 중 비용이 가장 좋은 한 점"만 준다.
여기서는 서로 부딪히는 목표 여러 개를 함께 놓고, 어느 목표로도 다른 해에 지지 않는 해들의
집합(파레토 프론티어)을 구한다 — "한쪽을 더 얻으려면 다른 쪽을 얼마나 내줘야 하는가"를 보여 준다.

목표 (OBJECTIVES)
    cost    배치 원가 (원)                                         작을수록 좋다
    margin  안전 여유 = min(Ni 판정값 − 목표, Co 판정값 − 목표) (%p)   클수록 좋다
    value   회수 금속 가치 (원)                                     클수록 좋다
    ni · co 예상 회수율 (%)                                         클수록 좋다
    acid    황산량 (L)                                             작을수록 좋다

기본 쌍은 (cost, margin) 이다. 명세가 예로 든 (ni, co) 쌍은 이 데이터에서 서로 부딪히지 않는다 —
배치 사이 상관 r = 0.915 이고, 원료를 고정하면 황산 · 온도 · 시간을 올릴수록 둘 다 같이 오른다.
그래서 (ni, co) 의 프론티어는 "가장 센 조건" 근처의 몇 점으로 줄어든다. ni_co_tradeoff() 가
이를 수치로 확인한다.

방법
    exact_front   현장 단위 격자 9.3만 점을 전부 평가해 비지배 해를 직접 골라낸다 (정답)
    nsga2_front   NSGA-II (pymoo) — 격자를 다 보지 않고 프론티어를 근사한다
    compare_fronts 로 둘을 대조한다. 변수가 3개뿐이라 정답을 구할 수 있어서 가능한 검증이다.

후보 범위 (scope)
    feasible  모든 제약 + 목표를 지키는 조건만 (기본). 없으면 hard 로 내려간다
    hard      목표를 뺀 제약만 지키는 조건 — 목표 달성 불가 원료에서 "덜 미달 ↔ 원가"를 본다
model_range.mode 가 prefer · exclude 이고 학습 범위 안 후보가 있으면 범위 안 후보만 쓴다
(단일 목적 추천과 같은 규칙). 그래서 (cost, margin) 프론티어의 원가 최소 끝은
economics.objective = cost_min 추천과 같은 점이다.

    python -m module3_optimization.multi_objective --batch-id BP-2025-0074
    python -m module3_optimization.multi_objective --batch-id BP-2025-0074 --method both
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from module3_optimization.optimizers.base import (
    decode,
    rank_feasible,
    search_violation,
    unit_axes,
)
from module3_optimization.optimizers.grid import make_grid
from module3_optimization.problem import DECISION_VARS, Problem

# 이름 → (history 열을 만드는 함수, 방향)  방향 +1 = 작을수록 좋다, −1 = 클수록 좋다
OBJECTIVES = {
    "cost": (lambda h, p: h["c_total"] if "c_total" in h else h["cost"], +1),
    "margin": (
        lambda h, p: np.minimum(
            h["ni_judged"] - p.target["ni_recovery_pct"],
            h["co_judged"] - p.target["co_recovery_pct"],
        ),
        -1,
    ),
    "value": (lambda h, p: h["revenue"], -1),
    "ni": (lambda h, p: h["ni_pred"], -1),
    "co": (lambda h, p: h["co_pred"], -1),
    "acid": (lambda h, p: h["acid_l"], +1),
}
OBJECTIVE_LABELS = {
    "cost": "배치 원가 (원)",
    "margin": "안전 여유 (%p)",
    "value": "회수 금속 가치 (원)",
    "ni": "Ni 예상 회수율 (%)",
    "co": "Co 예상 회수율 (%)",
    "acid": "황산량 (L)",
}
DEFAULT_OBJECTIVES = ("cost", "margin")


@dataclass
class ParetoResult:
    objectives: tuple[str, ...]
    front: (
        pd.DataFrame
    )  # 비지배 해. 공정 조건 + 목표 값(obj_*) + 예측. 첫 목표 순으로 정렬
    knee: pd.Series | None  # 무릎점 (front 가 비면 None)
    scope: str  # 실제로 쓴 후보 범위: feasible | hard
    in_range_only: bool  # 학습 범위 안 후보만 썼는가
    n_candidates: int
    n_evals: int
    elapsed_s: float
    method: str


def _validate(objectives: tuple[str, ...]) -> None:
    unknown = [o for o in objectives if o not in OBJECTIVES]
    if unknown:
        raise ValueError(
            f"알 수 없는 목표: {unknown} (사용 가능: {sorted(OBJECTIVES)})"
        )
    if len(objectives) < 2:
        raise ValueError("목표는 2개 이상이어야 한다.")


def objective_frame(
    history: pd.DataFrame, problem: Problem, objectives: tuple[str, ...]
) -> pd.DataFrame:
    """history → 목표 값 표 (열 obj_<이름>, 원래 단위 · 원래 방향)."""
    _validate(objectives)
    return pd.DataFrame(
        {
            f"obj_{name}": np.asarray(
                OBJECTIVES[name][0](history, problem), dtype=float
            )
            for name in objectives
        },
        index=history.index,
    )


def _minimized(values: pd.DataFrame, objectives: tuple[str, ...]) -> np.ndarray:
    """모든 목표를 '작을수록 좋다'로 바꾼 배열."""
    signs = np.array([OBJECTIVES[name][1] for name in objectives], dtype=float)
    return values[[f"obj_{n}" for n in objectives]].to_numpy(dtype=float) * signs


def non_dominated(F: np.ndarray) -> np.ndarray:
    """비지배 해의 위치 (F: 행 = 해, 열 = 목표, 모두 작을수록 좋다).

    a 가 b 를 지배한다 = 모든 목표에서 a ≤ b 이고 하나 이상에서 a < b.
    목표 값이 완전히 같은 해는 먼저 나온 것만 남긴다. NaN 이 있는 행은 뺀다.
    """
    F = np.asarray(F, dtype=float)
    valid = np.flatnonzero(np.isfinite(F).all(axis=1))
    if valid.size == 0:
        return valid
    # 사전식 정렬: 뒤에 오는 해는 앞의 해를 지배할 수 없다 (같은 값이 아니면)
    order = valid[np.lexsort(F[valid].T[::-1])]
    keep: list[int] = []
    front = np.empty((0, F.shape[1]))
    for i in order:
        if front.shape[0] and (front <= F[i]).all(axis=1).any():
            continue  # 이미 남긴 해가 이 해를 지배하거나 값이 같다
        keep.append(i)
        front = np.vstack([front, F[i]])
    return np.array(sorted(keep), dtype=int)


def knee_point(front: pd.DataFrame, objectives: tuple[str, ...]) -> pd.Series | None:
    """무릎점 — "조금 더 쓰면 많이 얻고, 그보다 더 쓰면 얻는 것이 줄어드는" 지점.

    각 목표를 0 ~ 1 로 맞춘 뒤 (0 = 프론티어에서 가장 좋은 값):
    목표 2개 — 양 끝점을 잇는 직선에서 이상점 쪽으로 가장 멀리 떨어진 점.
    그 밖(목표 3개 이상, 점이 3개 미만, 직선보다 안쪽인 점이 없음) — 모든 목표가 최선인
    가상의 점(이상점)에 가장 가까운 점.
    """
    if front.empty:
        return None
    F = _minimized(front, objectives)
    span = F.max(axis=0) - F.min(axis=0)
    span[span == 0] = 1.0
    Z = (F - F.min(axis=0)) / span
    if len(front) >= 3 and len(objectives) == 2:
        a, b = Z[np.argmin(Z[:, 0])], Z[np.argmin(Z[:, 1])]
        line = b - a
        norm = np.hypot(*line)
        if norm > 0:
            cross = line[0] * (Z[:, 1] - a[1]) - line[1] * (Z[:, 0] - a[0])
            # 이상점 (0, 0) 쪽으로 떨어진 거리를 양수로 센다
            toward_ideal = np.sign(line[0] * (0.0 - a[1]) - line[1] * (0.0 - a[0]))
            distance = cross / norm * toward_ideal
            if distance.max() > 1e-12:
                return front.iloc[int(np.argmax(distance))]
    return front.iloc[int(np.argmin(np.linalg.norm(Z, axis=1)))]


def _candidates(
    history: pd.DataFrame, problem: Problem, scope: str, in_range_only: bool | None
) -> tuple[pd.DataFrame, str, bool]:
    """프론티어를 고를 후보 행 · 실제로 쓴 scope · 범위 안 한정 여부."""
    if scope not in ("feasible", "hard"):
        raise ValueError(f"scope 는 feasible | hard: {scope}")
    pool = history[history["feasible"]] if scope == "feasible" else history.iloc[0:0]
    if pool.empty:
        scope, pool = "hard", history[history["hard_ok"]]
    if in_range_only is None:
        in_range_only = problem.model_range_mode in ("prefer", "exclude")
    restricted = False
    if in_range_only and "range_out" in pool:
        inside = pool[pool["range_out"] == 0]
        if not inside.empty:
            pool, restricted = inside, True
    return pool, scope, restricted


def _front_from(
    history: pd.DataFrame,
    problem: Problem,
    objectives: tuple[str, ...],
    scope: str,
    in_range_only: bool | None,
) -> tuple[pd.DataFrame, str, bool, int]:
    pool, scope, restricted = _candidates(history, problem, scope, in_range_only)
    pool = pool.drop_duplicates(list(DECISION_VARS))
    if scope == "feasible":
        # 목표 값이 같은 해가 여럿이면 단일 목적 추천과 같은 순서로 하나를 남긴다
        pool = rank_feasible(pool, problem.rank_keys)
    values = objective_frame(pool, problem, objectives)
    keep = non_dominated(_minimized(values, objectives))
    front = pd.concat([pool.iloc[keep], values.iloc[keep]], axis=1)
    front = front.sort_values(f"obj_{objectives[0]}", kind="mergesort")
    return front.reset_index(drop=True), scope, restricted, len(pool)


def exact_front(
    problem: Problem,
    objectives: tuple[str, ...] = DEFAULT_OBJECTIVES,
    scope: str = "feasible",
    in_range_only: bool | None = None,
) -> ParetoResult:
    """현장 단위 격자 전체에서 비지배 해를 직접 고른다 (정답 프론티어)."""
    start = time.perf_counter()
    grid = make_grid(problem.variables)
    history = problem.evaluate(grid, lazy_std=True)
    if scope == "hard" or not history["feasible"].any():
        # 목표 미달 후보를 쓰려면 모든 행의 σ 가 필요하다
        history = problem.evaluate(grid)
    front, scope, restricted, n = _front_from(
        history, problem, objectives, scope, in_range_only
    )
    return ParetoResult(
        objectives=tuple(objectives),
        front=front,
        knee=knee_point(front, objectives),
        scope=scope,
        in_range_only=restricted,
        n_candidates=n,
        n_evals=len(history),
        elapsed_s=time.perf_counter() - start,
        method="exact",
    )


def nsga2_front(
    problem: Problem,
    objectives: tuple[str, ...] = DEFAULT_OBJECTIVES,
    scope: str = "feasible",
    in_range_only: bool | None = None,
    pop_size: int = 60,
    n_gen: int = 40,
    seed: int = 0,
) -> ParetoResult:
    """NSGA-II 로 프론티어를 근사한다. 평가한 모든 점에서 비지배 해를 고른다.

    유전자는 현장 단위 격자의 칸 번호(정수)다. 제약 위반량을 G 로 넘겨, 실행 가능한 해가
    항상 실행 불가 해를 이기게 한다 (constraint domination).
    """
    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import Problem as PymooProblem
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.operators.repair.rounding import RoundingRepair
        from pymoo.operators.sampling.rnd import IntegerRandomSampling
        from pymoo.optimize import minimize
    except ImportError as exc:  # pragma: no cover - 설치 안내
        raise ImportError(
            "NSGA-II 는 pymoo 가 필요하다: pip install -r requirements.txt"
        ) from exc

    start = time.perf_counter()
    _validate(objectives)
    axes = unit_axes(problem.variables)
    upper = np.array([len(v) - 1 for v in axes.values()])
    restrict = (
        problem.model_range_mode in ("prefer", "exclude")
        if in_range_only is None
        else in_range_only
    )
    parts: list[pd.DataFrame] = []

    class Lattice(PymooProblem):
        def __init__(self):
            super().__init__(
                n_var=len(axes),
                n_obj=len(objectives),
                n_ieq_constr=2,
                xl=0,
                xu=upper,
                vtype=int,
            )

        def _evaluate(self, X, out, *args, **kwargs):
            history = problem.evaluate(decode(X, axes))
            parts.append(history)
            F = _minimized(objective_frame(history, problem, objectives), objectives)
            out["F"] = np.nan_to_num(F, nan=1e12, posinf=1e12, neginf=-1e12)
            if scope == "feasible":
                violation = search_violation(history)
            else:  # 목표를 뺀 제약만
                violation = (~history["hard_ok"].to_numpy()).astype(float)
            outside = (
                history["range_out"].to_numpy(dtype=float)
                if restrict and "range_out" in history
                else np.zeros(len(history))
            )
            out["G"] = np.column_stack([violation, outside])

    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=0.9, eta=5.0, vtype=float, repair=RoundingRepair()),
        mutation=PM(prob=1.0, eta=5.0, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True,
    )
    minimize(Lattice(), algorithm, ("n_gen", n_gen), seed=seed, verbose=False)
    history = pd.concat(parts, ignore_index=True)
    front, scope, restricted, n = _front_from(
        history, problem, objectives, scope, in_range_only
    )
    return ParetoResult(
        objectives=tuple(objectives),
        front=front,
        knee=knee_point(front, objectives),
        scope=scope,
        in_range_only=restricted,
        n_candidates=n,
        n_evals=len(history),
        elapsed_s=time.perf_counter() - start,
        method="nsga2",
    )


def compare_fronts(exact: ParetoResult, approx: ParetoResult) -> dict:
    """근사 프론티어(NSGA-II)를 정답과 대조한다.

    found      정답 프론티어의 해 중 근사가 찾은 비율 (같은 공정 조건)
    on_front   근사 프론티어의 해 중 정답 위에 있는 비율
    hv_ratio   근사 초부피 ÷ 정답 초부피 (목표 2개일 때만). 1 에 가까울수록 정답과 같은 넓이를 덮는다
    """
    key = list(DECISION_VARS)
    truth = set(map(tuple, exact.front[key].round(6).to_numpy()))
    got = set(map(tuple, approx.front[key].round(6).to_numpy()))
    out = {
        "exact_size": len(truth),
        "approx_size": len(got),
        "found": len(truth & got) / len(truth) if truth else float("nan"),
        "on_front": len(truth & got) / len(got) if got else float("nan"),
        "hv_ratio": float("nan"),
    }
    if len(exact.objectives) == 2 and truth and got and exact.scope == approx.scope:
        Fe = _minimized(exact.front, exact.objectives)
        Fa = _minimized(approx.front, approx.objectives)
        lo, hi = Fe.min(axis=0), Fe.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        hv_exact = _hypervolume_2d((Fe - lo) / span)
        if hv_exact > 0:
            out["hv_ratio"] = _hypervolume_2d((Fa - lo) / span) / hv_exact
    return out


def _hypervolume_2d(Z: np.ndarray, ref: float = 1.1) -> float:
    """정규화한 2목표 프론티어가 기준점 (ref, ref) 까지 덮는 넓이."""
    Z = Z[(Z < ref).all(axis=1)]
    if len(Z) == 0:
        return 0.0
    Z = Z[non_dominated(Z)]
    Z = Z[np.argsort(Z[:, 0])]
    area, prev = 0.0, ref
    for x, y in Z:
        area += (ref - x) * (prev - y)
        prev = y
    return float(area)


def ni_co_tradeoff(problem: Problem) -> dict:
    """원료를 고정했을 때 Ni · Co 예상 회수율이 서로 부딪히는가.

    목표를 뺀 제약을 지키는 격자 후보에서 두 예측의 상관, (ni, co) 프론티어의 크기와 폭을 낸다.
    프론티어가 몇 점뿐이고 폭이 좁으면 "둘을 동시에 최대화하는 조건이 사실상 하나"라는 뜻이다.
    """
    result = exact_front(problem, ("ni", "co"), scope="hard", in_range_only=False)
    grid = problem.evaluate(make_grid(problem.variables), lazy_std=True)
    pool = grid[grid["hard_ok"]]
    front = result.front
    return {
        "candidates": len(pool),
        "pearson_r": float(pool["ni_pred"].corr(pool["co_pred"])),
        "spearman_r": float(pool["ni_pred"].corr(pool["co_pred"], method="spearman")),
        "front_size": len(front),
        "front_ni_span": float(front["ni_pred"].max() - front["ni_pred"].min()),
        "front_co_span": float(front["co_pred"].max() - front["co_pred"].min()),
        "grid_ni_span": float(pool["ni_pred"].max() - pool["ni_pred"].min()),
        "grid_co_span": float(pool["co_pred"].max() - pool["co_pred"].min()),
    }


FRONT_COLUMNS = [
    *DECISION_VARS,
    "ni_pred",
    "co_pred",
    "ni_judged",
    "co_judged",
    "c_total",
    "revenue",
    "profit",
    "range_out",
]


def front_table(result: ParetoResult) -> pd.DataFrame:
    """보고용 표: 공정 조건 · 목표 값 · 예측 · 원가. 무릎점에 knee = True."""
    front = result.front
    cols = [c for c in FRONT_COLUMNS if c in front]
    table = front[[*cols, *[f"obj_{o}" for o in result.objectives]]].copy()
    knee = result.knee
    table["knee"] = False
    if knee is not None:
        same = (front[list(DECISION_VARS)] == knee[list(DECISION_VARS)]).all(axis=1)
        table.loc[same.to_numpy(), "knee"] = True
    return table


def main(argv: list[str] | None = None) -> int:
    from module3_optimization.config import get, load_config
    from module3_optimization.domain import build_domains
    from module3_optimization.predictors import build_predictor
    from module3_optimization.problem import build_feature_fn
    from module3_optimization.recommend import feed_from_row, load_batches

    parser = argparse.ArgumentParser(
        description="Module 3 — 다목적 최적화 · 파레토 프론티어"
    )
    parser.add_argument("--batch-id", required=True)
    parser.add_argument(
        "--objectives",
        default=",".join(DEFAULT_OBJECTIVES),
        help="쉼표로 구분 (기본 cost,margin)",
    )
    parser.add_argument("--method", choices=("exact", "nsga2", "both"), default="exact")
    parser.add_argument("--scope", choices=("feasible", "hard"), default="feasible")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="프론티어 CSV 경로")
    parser.add_argument("--fig", help="프론티어 그림 경로 (.png)")
    args = parser.parse_args(argv)

    cfg = load_config()
    data = load_batches(cfg)
    hit = data[data["batch_id"] == args.batch_id]
    if hit.empty:
        print(f"배치 ID 없음: {args.batch_id}", file=sys.stderr)
        return 2
    domain = build_domains(cfg)[0] if get(cfg, "domain.enabled") else None
    problem = Problem(
        feed=feed_from_row(hit.iloc[0]),
        cfg=cfg,
        predictor=build_predictor(cfg),
        feature_fn=build_feature_fn(cfg),
        domain=domain,
    )
    objectives = tuple(o.strip() for o in args.objectives.split(",") if o.strip())

    results = {}
    if args.method in ("exact", "both"):
        results["exact"] = exact_front(problem, objectives, scope=args.scope)
    if args.method in ("nsga2", "both"):
        results["nsga2"] = nsga2_front(
            problem, objectives, scope=args.scope, seed=args.seed
        )

    for name, res in results.items():
        table = front_table(res)
        print(
            f"[{name}] 목표 {res.objectives} · 후보 {res.n_candidates:,}개({res.scope}"
            f"{', 학습 범위 안' if res.in_range_only else ''}) → 프론티어 {len(res.front)}점"
            f" · 평가 {res.n_evals:,}회 · {res.elapsed_s:.2f}초"
        )
        print(table.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    if len(results) == 2:
        print("[대조]", compare_fronts(results["exact"], results["nsga2"]))

    first = next(iter(results.values()))
    if args.out:
        front_table(first).to_csv(args.out, index=False, encoding="utf-8-sig")
    if args.fig:
        from module3_optimization import visualize

        visualize.pareto_figure(first, results.get("nsga2"), path=args.fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
