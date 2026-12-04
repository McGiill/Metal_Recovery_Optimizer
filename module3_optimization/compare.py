"""권장 #7 — 최적화 알고리즘 비교 실험.

소유자: P4  (이 파일은 P4만 수정한다)

질문: 변수가 3개인 이 문제에서, 격자 전체(9.3만 점)를 다 보는 Grid 대신 무작위 탐색 ·
      베이지안 최적화(Optuna TPE) · 유전 알고리즘(pymoo GA)을 쓰면 같은 답을 더 싸게 얻는가.

방법: 원료마다 Grid 의 해를 정답으로 둔다 (모든 알고리즘이 같은 현장 단위 격자에서 고르므로
      Grid 가 찾은 해가 그 격자의 전역 최적이다). 각 알고리즘을 평가 횟수(budget) · seed 를 바꿔
      돌리고 다음을 잰다.

    feasible     실행 가능한 해를 하나라도 찾았는가 (Grid 는 찾았는데 못 찾으면 "달성 불가"로 잘못 답한다)
    optimal      Grid 해와 비용이 같은 해를 찾았는가 (gap = 0)
    hit          Grid 와 같은 레시피를 찾았는가 (비용이 같은 다른 레시피는 세지 않는다)
    gap          찾은 해의 비용 − Grid 해의 비용 (목적 함수 단위: 원. 0 이면 최적)
    range_worse  Grid 는 학습 범위 안 해를 찾았는데 범위 밖 해에 머물렀는가 (prefer 모드)
    n_evals · elapsed_s   예측 모델 호출 수 · 걸린 시간

대상 원료 (기본): Grid 로 추천이 나오는 원료 전부 + 달성 불가 원료 중 목표에 가장 가까운 몇 건.
달성 불가 원료는 "해가 없다"를 Grid 만 확정할 수 있다는 점을 보려고 넣는다.

    python -m module3_optimization.compare --jobs 8
    python -m module3_optimization.compare --batches BP-2025-0074,BP-2025-0033 --seeds 3

산출 (기본 artifacts/m3_compare/):
    runs.csv     실행 1회 = 1행
    summary.csv  알고리즘 × budget 요약
    curve.csv    평가 횟수에 따른 도달 비율 (가장 큰 budget 실행의 중간 경과. 베이지안은 초기 무작위
                 횟수가 budget 에 비례하므로, 같은 횟수라도 그 횟수로 맞춘 실행(summary)보다 낮게 나온다)
"""

from __future__ import annotations

import argparse
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from module3_optimization.config import get, load_config
from module3_optimization.domain import build_domains
from module3_optimization.optimizers import get_optimizer
from module3_optimization.optimizers.base import search_score
from module3_optimization.predictors import build_predictor
from module3_optimization.problem import (
    DECISION_VARS,
    InputError,
    Problem,
    build_feature_fn,
)
from module3_optimization.recommend import feed_from_row, load_batches, recommend_all

ALGOS = ("random", "bayes", "ga")
BUDGETS = (300, 1000)
CHECKPOINTS = (30, 50, 100, 200, 300, 500, 700, 1000, 2000, 3000)
GAP_TOL = 1e-6  # 비용 차이가 이보다 작으면 같은 비용으로 본다
OUT_DIR = Path("artifacts/m3_compare")


def run_seed(batch_id, seed: int) -> int:
    """실행에 실제로 넘기는 난수 seed — 원료마다 다르다 (같은 원료 · 같은 seed 번호면 늘 같다).

    seed 번호를 원료끼리 그대로 같이 쓰면, 격자가 같으므로 탐색형 알고리즘이 원료마다 같은 점을
    뽑는다. 추천이 나오는 조건은 원료끼리 겹치므로 결과가 한꺼번에 맞거나 틀려서, 실행 수가
    많아도 seed 개수만큼의 표본밖에 되지 않는다.
    """
    return (zlib.crc32(str(batch_id).encode("utf-8")) + int(seed)) % (2**31 - 1)


def _same_recipe(a: pd.Series, b: pd.Series) -> bool:
    return bool(
        np.allclose([a[v] for v in DECISION_VARS], [b[v] for v in DECISION_VARS])
    )


def compare_feed(
    feed: dict,
    cfg: dict,
    predictor,
    domain,
    algos: tuple[str, ...] = ALGOS,
    budgets: tuple[int, ...] = BUDGETS,
    seeds: int = 5,
) -> tuple[list[dict], list[dict]]:
    """원료 1건에 대해 (실행별 행, 수렴 곡선 행)."""
    problem = Problem(
        feed=feed,
        cfg=cfg,
        predictor=predictor,
        feature_fn=build_feature_fn(cfg),
        domain=domain,
    )
    batch_id = problem.feed.get("batch_id")
    grid = get_optimizer("grid").run(problem)
    truth = grid.best
    truth_score = (
        float(search_score(truth.to_frame().T, problem.rank_keys)[0])
        if truth is not None
        else np.nan
    )
    base = {"batch_id": batch_id, "grid_feasible": truth is not None}
    runs = [
        {
            **base,
            "algo": "grid",
            "budget": grid.n_evals,
            "seed": 0,
            "feasible": truth is not None,
            "optimal": truth is not None,
            "hit": truth is not None,
            "range_worse": False,
            "gap": 0.0 if truth is not None else np.nan,
            "gap_pct": 0.0 if truth is not None else np.nan,
            "n_evals": grid.n_evals,
            "evals_to_best": np.nan,
            "elapsed_s": grid.elapsed_s,
        }
    ]
    curves: list[dict] = []
    for algo in algos:
        for budget in budgets:
            for seed in range(seeds):
                result = get_optimizer(algo).run(
                    problem, budget=budget, seed=run_seed(batch_id, seed)
                )
                best = result.best
                found = best is not None
                range_worse = bool(
                    found
                    and truth is not None
                    and best.get("range_out", 0) > truth.get("range_out", 0)
                )
                gap = (
                    float(best["cost"] - truth["cost"])
                    if found and truth is not None and not range_worse
                    else np.nan
                )
                runs.append(
                    {
                        **base,
                        "algo": algo,
                        "budget": budget,
                        "seed": seed,
                        "feasible": found,
                        "optimal": bool(np.isfinite(gap) and gap <= GAP_TOL),
                        "hit": bool(
                            found and truth is not None and _same_recipe(best, truth)
                        ),
                        "range_worse": range_worse,
                        "gap": gap,
                        "gap_pct": 100.0 * gap / abs(float(truth["cost"]))
                        if np.isfinite(gap) and truth["cost"] != 0
                        else np.nan,
                        "n_evals": result.n_evals,
                        "evals_to_best": float(best["eval_order"]) + 1
                        if found
                        else np.nan,
                        "elapsed_s": result.elapsed_s,
                    }
                )
                if budget == max(budgets) and truth is not None:
                    curves += _curve(
                        result.history, problem, truth_score, base, algo, seed
                    )
    return runs, curves


def _curve(history, problem, truth_score, base, algo, seed) -> list[dict]:
    """평가 순서대로 '지금까지의 최선'을 따라가며 체크포인트마다 기록."""
    score = search_score(history, problem.rank_keys)
    score = np.where(history["feasible"].to_numpy(), score, np.inf)
    incumbent = np.minimum.accumulate(score)
    rows = []
    for k in CHECKPOINTS:
        if k > len(incumbent):
            break
        value = incumbent[k - 1]
        rows.append(
            {
                **base,
                "algo": algo,
                "seed": seed,
                "evals": k,
                "feasible": bool(np.isfinite(value)),
                "optimal": bool(np.isfinite(value) and value - truth_score <= GAP_TOL),
            }
        )
    return rows


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """알고리즘 × budget 요약. Grid 로 추천이 나오는 원료(grid_feasible)만 센다."""
    ok = runs[runs["grid_feasible"]]
    rows = []
    for (algo, budget), g in ok.groupby(["algo", "budget"], sort=False):
        gap = g["gap"].dropna()
        per_feed_optimal = g.groupby("batch_id")["optimal"].mean()
        rows.append(
            {
                "algo": algo,
                "budget": int(budget),
                "feeds": g["batch_id"].nunique(),
                "runs": len(g),
                "feasible_rate": g["feasible"].mean(),
                "optimal_rate": g["optimal"].mean(),
                "hit_rate": g["hit"].mean(),
                "feeds_always_optimal": int((per_feed_optimal == 1.0).sum()),
                "range_worse_rate": g["range_worse"].mean(),
                "gap_median": gap.median() if len(gap) else np.nan,
                "gap_mean": gap.mean() if len(gap) else np.nan,
                "gap_max": gap.max() if len(gap) else np.nan,
                "gap_pct_mean": g["gap_pct"].mean(),
                # 같은 원료에서 seed 만 바꿨을 때 결과가 흔들리는 정도 (원료별 표준편차의 평균)
                "gap_seed_std": g.groupby("batch_id")["gap"].std().mean(),
                "n_evals_mean": g["n_evals"].mean(),
                "elapsed_s_mean": g["elapsed_s"].mean(),
            }
        )
    return pd.DataFrame(rows)


def summarize_infeasible(runs: pd.DataFrame) -> pd.DataFrame:
    """Grid 가 '해 없음'으로 확정한 원료에서 각 알고리즘이 해를 찾았다고 한 비율 (0 이어야 한다)."""
    bad = runs[~runs["grid_feasible"] & (runs["algo"] != "grid")]
    if bad.empty:
        return pd.DataFrame(
            columns=["algo", "budget", "feeds", "runs", "feasible_rate"]
        )
    out = bad.groupby(["algo", "budget"], sort=False).agg(
        feeds=("batch_id", "nunique"),
        runs=("feasible", "size"),
        feasible_rate=("feasible", "mean"),
    )
    return out.reset_index()


def summarize_curve(curve: pd.DataFrame) -> pd.DataFrame:
    if curve.empty:
        return curve
    out = curve.groupby(["algo", "evals"], sort=False).agg(
        runs=("optimal", "size"),
        feasible_rate=("feasible", "mean"),
        optimal_rate=("optimal", "mean"),
    )
    return out.reset_index()


def default_batches(
    data: pd.DataFrame, cfg: dict, jobs: int = 1, n_infeasible: int = 5
) -> list[str]:
    """Grid 로 추천이 나오는 원료 전부 + 달성 불가 원료 중 미달량이 가장 작은 n_infeasible 건."""
    recipes, _ = recommend_all(data, cfg=cfg, jobs=jobs)
    ok = [r.batch_id for r in recipes if r.status == "ok"]
    near = sorted(
        (r for r in recipes if r.status == "infeasible" and r.shortfall),
        key=lambda r: r.shortfall["ni"] + r.shortfall["co"],
    )
    return ok + [r.batch_id for r in near[:n_infeasible]]


# ── 프로세스 풀 ─────────────────────────────────────────────

_STATE: dict = {}


def _init(cfg: dict, threads: int) -> None:
    os.environ["LOKY_MAX_CPU_COUNT"] = str(threads)
    _STATE["cfg"] = cfg
    _STATE["predictor"] = build_predictor(cfg)
    _STATE["domain"] = build_domains(cfg)[0] if get(cfg, "domain.enabled") else None


def _task(args) -> tuple[list[dict], list[dict]]:
    feed, algos, budgets, seeds = args
    try:
        return compare_feed(
            feed,
            _STATE["cfg"],
            _STATE["predictor"],
            _STATE["domain"],
            algos,
            budgets,
            seeds,
        )
    except InputError:
        return [], []


def run(
    cfg: dict | None = None,
    batches: list[str] | None = None,
    algos: tuple[str, ...] = ALGOS,
    budgets: tuple[int, ...] = BUDGETS,
    seeds: int = 5,
    jobs: int = 1,
    out_dir: str | Path | None = OUT_DIR,
) -> dict[str, pd.DataFrame]:
    """비교 실험 전체. {'runs', 'summary', 'infeasible', 'curve'} 표를 돌려주고 out_dir 에 저장한다."""
    cfg = cfg or load_config()
    data = load_batches(cfg)
    batches = batches or default_batches(data, cfg, jobs=jobs)
    rows = data[data["batch_id"].isin(batches)]
    tasks = [
        (feed_from_row(r), tuple(algos), tuple(budgets), seeds)
        for _, r in rows.iterrows()
    ]
    jobs = max(1, min(int(jobs or 1), len(tasks)))
    if jobs > 1:
        threads = max(1, (os.cpu_count() or 1) // jobs)
        with ProcessPoolExecutor(
            jobs, initializer=_init, initargs=(cfg, threads)
        ) as pool:
            results = list(pool.map(_task, tasks))
    else:
        _init(cfg, os.cpu_count() or 1)
        results = [_task(t) for t in tasks]

    runs = pd.DataFrame([row for r, _ in results for row in r])
    curve = pd.DataFrame([row for _, c in results for row in c])
    tables = {
        "runs": runs,
        "summary": summarize(runs),
        "infeasible": summarize_infeasible(runs),
        "curve": summarize_curve(curve),
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Module 3 — 최적화 알고리즘 비교 (권장 #7)"
    )
    parser.add_argument(
        "--batches",
        help="쉼표로 구분한 배치 ID (기본: 추천 가능 전부 + 달성 불가 근접 5건)",
    )
    parser.add_argument("--algos", default=",".join(ALGOS))
    parser.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args(argv)

    tables = run(
        batches=args.batches.split(",") if args.batches else None,
        algos=tuple(args.algos.split(",")),
        budgets=tuple(int(b) for b in args.budgets.split(",")),
        seeds=args.seeds,
        jobs=args.jobs,
        out_dir=args.out,
    )
    pd.set_option("display.width", 200)
    print(tables["summary"].round(3).to_string(index=False))
    if len(tables["infeasible"]):
        print("\n[Grid 가 해 없음으로 확정한 원료]")
        print(tables["infeasible"].round(3).to_string(index=False))
    print(f"\n저장 → {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
