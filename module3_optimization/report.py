"""결과 출력 (텍스트 카드 · JSON · CSV).

소유자: P4  (이 파일은 P4만 수정한다)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from module3_optimization.problem import STATUS_INFEASIBLE, STATUS_OK, Recipe

CONFIDENCE_KO = {"high": "높음", "medium": "보통", "low": "낮음", None: "-"}


def _header(recipe: Recipe, title: str) -> str:
    batch = recipe.batch_id or "직접 입력"
    return f"[{title}]  배치 {batch}"


def _dev_notice(recipe: Recipe) -> list[str]:
    version = str(recipe.meta.get("model_version", ""))
    if version.startswith(("mock", "proxy")):
        return [f"  ※ 개발·검증용 모델({version}) 결과 — 실제 추천 수치가 아님"]
    return []


def _fallback_notice(recipe: Recipe) -> list[str]:
    """요청한 알고리즘이 해를 찾지 못해 전체 격자로 다시 확인한 결과면 그 사실 1줄."""
    fallback = recipe.meta.get("fallback")
    if not fallback:
        return []
    return [
        f"  ※ {fallback['from']} 탐색은 조건을 찾지 못했다 — 전체 격자로 다시 확인한 결과"
    ]


def _pred_line(recipe: Recipe) -> str:
    """예상 회수율과 예측 참고 범위(μ ± z·σ). σ 는 보정된 값이 아니라서 "90% 구간"이라고 적지 않는다."""
    ni, co = recipe.prediction["ni"], recipe.prediction["co"]
    z = recipe.meta.get("interval_z")
    label = f"μ ± {z:g}σ 범위" if isinstance(z, int | float) else "예측 참고 범위"
    return (
        f"  예상 Ni {ni['mean']:.1f}% ({label} {ni['low']:.1f}~{ni['high']:.1f})"
        f" · Co {co['mean']:.1f}% ({co['low']:.1f}~{co['high']:.1f})"
    )


def _recipe_line(recipe: Recipe) -> str:
    r = recipe.recipe
    return (
        f"  황산 {r['acid_l']:g} L ({r['acid_per_feed']:.2f} L/kg)"
        f" · {r['temp_c']:g} ℃ · {r['time_hr']:g} 시간"
    )


ECON_KO = {
    "acid": "황산",
    "neutralization": "중화",
    "heating": "가열",
    "holding": "교반·보온",
    "vapor": "증발·배기",
    "reactor_time": "반응조 시간",
    "carbon": "탄소",
}


def _won(v: float) -> str:
    return f"₩{v:,.0f}"


def _economics_lines(recipe: Recipe) -> list[str]:
    """원가 내역 2줄 + 단가 근거 1줄. economics 가 없으면 []."""
    e = recipe.economics
    if not e:
        return []
    parts = " · ".join(
        f"{ECON_KO[k]} {_won(v)}" for k, v in e["breakdown"].items() if v
    )
    a, s = e["assumptions"]["acid"], e["assumptions"]
    return [
        f"  예상 원가 {_won(e['total_cost'])} / 배치 ({parts})",
        f"  회수 금속 가치 {_won(e['metal_value'])} · 차이 {_won(e['profit'])}"
        f" (원료 1 t당 원가 {_won(e['per_tonne_feed']['total_cost'])})",
        f"  단가 가정: {a['price_basis']} · {a['molarity']:g} M · 중화 "
        f"{a['excess_neutralized']:.0%} · 반응조 {_won(s['reactor_hour_krw'])}/hr"
        f" — {s['basis']}",
    ]


def format_card(recipe: Recipe) -> str:
    """작업자용 레시피 카드. infeasible / out_of_domain 이면 안내문."""
    t = recipe.target
    goal = f"  목표 Ni ≥ {t['ni_recovery_pct']:g}% · Co ≥ {t['co_recovery_pct']:g}%"

    if recipe.status == STATUS_OK:
        similar = (
            f" — 유사 과거 배치 {recipe.similar_batches}건"
            if recipe.similar_batches is not None
            else ""
        )
        lines = [
            _header(recipe, "추천 레시피"),
            goal,
            _recipe_line(recipe),
            _pred_line(recipe),
            *_economics_lines(recipe),
            f"  신뢰도: {CONFIDENCE_KO[recipe.confidence]}{similar}",
        ]
    elif recipe.status == STATUS_INFEASIBLE:
        lines = [_header(recipe, "목표 달성 불가"), goal]
        if recipe.recipe is not None:
            lines += [
                "  가장 근접한 조건:",
                _recipe_line(recipe),
                _pred_line(recipe),
                *_economics_lines(recipe),
            ]
        lines.append(f"  {recipe.message}")
    else:
        lines = [
            _header(recipe, "추천 불가 — 학습 범위 밖 원료"),
            f"  {recipe.message}",
        ]

    lines += [f"  ⚠ {w}" for w in recipe.warnings]
    return "\n".join(lines + _fallback_notice(recipe) + _dev_notice(recipe))


def write_json(recipe: Recipe, path: str | Path) -> None:
    Path(path).write_text(recipe.to_json(), encoding="utf-8")


def to_frame(recipes: list[Recipe]) -> pd.DataFrame:
    """여러 결과를 한 행씩 평탄화."""
    rows = []
    for r in recipes:
        row = {"batch_id": r.batch_id, "status": r.status}
        row.update(r.recipe or {})
        for metal, stats in (r.prediction or {}).items():
            row.update({f"{metal}_{k}": v for k, v in stats.items()})
        for metal, value in (r.shortfall or {}).items():
            row[f"shortfall_{metal}"] = value
        row.update(
            confidence=r.confidence,
            similar_batches=r.similar_batches,
            domain_distance=r.domain_distance,
            algorithm=r.meta.get("algorithm"),
            model_version=r.meta.get("model_version"),
            message=r.message,
            warnings="; ".join(r.warnings),
        )
        if r.economics:
            e = r.economics
            row.update(
                objective=e["objective"],
                cost_total_krw=e["total_cost"],
                **{f"cost_{k}_krw": v for k, v in e["breakdown"].items()},
                metal_value_krw=e["metal_value"],
                profit_krw=e["profit"],
                cost_per_t_feed_krw=e["per_tonne_feed"]["total_cost"],
            )
        rows.append(row)
    return pd.DataFrame(rows)


def write_csv(recipes: list[Recipe], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: 엑셀에서 한글이 깨지지 않게
    to_frame(recipes).to_csv(path, index=False, encoding="utf-8-sig")
