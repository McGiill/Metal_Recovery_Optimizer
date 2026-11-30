"""실제 단가 기반 원가 · 금속 가치 계산.

소유자: P4  (이 파일은 P4만 수정한다)

설계 근거 · 단가 출처: COST_BASED_OPTIMIZATION.md (5장 비용 · 수익 모델, 10장 출처).
모든 단가 · 가정은 config.yaml `economics` 블록에서 읽는다. 코드에 수치를 두지 않는다.

후보 공정 조건 표(acid_l · temp_c · time_hr · ni_pred · co_pred)를 받아, 배치 1회 기준(원)
원가 항목별 열과 금속 가치 · 이익 열을 돌려준다. 9.3만 행을 벡터 연산으로 처리한다.

    c_acid     황산               acid_l × M × 0.09808 kg/mol × 단가
    c_neut     남은 산 중화        순수 황산 kg × 중화 비율 × 중화제 kg/kg × 단가
    c_heat     가열 (1회)          슬러리 질량 × 비열 × (T − 실온) ÷ 효율 × 에너지 단가
    c_hold     교반 + 보온          (교반 kW × 전기) + (열손실 kW ÷ 효율 × 열원) × 시간
    c_vapor    고온 증발 · 배기     (증발 손실 kW ÷ 효율 × 열원 + 배기 가산) × 시간   ← 온도 비선형
    c_capacity 반응조 점유          반응조 1시간 가치 × 시간
    c_carbon   전력 탄소 (선택)     전력 kWh × 배출계수 × 배출권 가격
    revenue    회수 금속 가치       원료 kg × (Ni 함량 × μ_Ni + Co 함량 × μ_Co) × 가격 × 지급률 × 환율
    profit     revenue − c_total
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from module3_optimization.config import get

H2SO4_KG_PER_MOL = 0.09808  # 98.08 g/mol
KJ_PER_KWH = 3600.0
MJ_PER_KWH = 3.6

OBJECTIVES = ("acid_proxy", "cost_min", "profit_max")
COST_COLS = [
    "c_acid",
    "c_neut",
    "c_heat",
    "c_hold",
    "c_vapor",
    "c_capacity",
    "c_carbon",
]
ECON_COLS = ["acid_kg", "energy_kwh", *COST_COLS, "c_total", "revenue", "profit"]


def enabled(cfg: dict) -> bool:
    return bool(get(cfg, "economics.enabled", False))


def objective(cfg: dict) -> str:
    """economics 가 꺼져 있으면 acid_proxy (종전 cost.weights 방식)."""
    if not enabled(cfg):
        return "acid_proxy"
    obj = get(cfg, "economics.objective", "cost_min")
    if obj not in OBJECTIVES:
        raise ValueError(f"economics.objective 는 {OBJECTIVES} 중 하나: {obj}")
    return obj


def water_vapor_kpa(temp_c) -> np.ndarray:
    """물의 포화 수증기압 (kPa). Antoine 식, 1 ~ 100 ℃ 구간 상수.

    log10(P[mmHg]) = 8.07131 − 1730.63 / (233.426 + T)
    80 ℃ ≈ 47.4 kPa, 95 ℃ ≈ 84.5 kPa — 온도에 따라 지수적으로 커진다.
    """
    t = np.asarray(temp_c, dtype=float)
    mmhg = 10.0 ** (8.07131 - 1730.63 / (233.426 + t))
    return mmhg * 0.133322


def _krw_per_kg(usd_per_t: float, fx: float) -> float:
    return float(usd_per_t) * float(fx) / 1000.0


def evaluate(df: pd.DataFrame, feed: dict, cfg: dict) -> pd.DataFrame:
    """후보 표 → 원가 · 금속 가치 · 이익 열 (index 는 df 와 같다, 단위: 원 / 배치)."""
    e = get(cfg, "economics", {}) or {}
    fx = float(e.get("fx_krw_per_usd", 1340))

    acid_l = df["acid_l"].astype(float)
    temp_c = df["temp_c"].astype(float)
    time_hr = df["time_hr"].astype(float)
    feed_kg = float(feed["feed_kg"])

    # ── 황산 · 중화 ─────────────────────────────────────
    acid = e.get("acid", {}) or {}
    acid_kg = acid_l * float(acid.get("molarity", 2.0)) * H2SO4_KG_PER_MOL
    c_acid = acid_kg * _krw_per_kg(acid.get("price_usd_per_t", 113), fx)

    neut = e.get("neutralizer", {}) or {}
    c_neut = (
        acid_kg
        * float(acid.get("excess_neutralized", 0.5))
        * float(neut.get("kg_per_kg_acid", 0.816))
        * _krw_per_kg(neut.get("price_usd_per_t", 345), fx)
    )

    # ── 에너지 ───────────────────────────────────────────
    en = e.get("energy", {}) or {}
    eff = float(en.get("heater_efficiency", 0.85))
    ambient = float(en.get("ambient_c", 20.0))
    elec = float(en.get("elec_krw_per_kwh", 170.0))
    if en.get("heat_source", "electric") == "gas":
        heat_krw_per_kwh = float(en.get("gas_krw_per_mj", 25.9)) * MJ_PER_KWH
        heat_is_elec = False
    elif en.get("heat_source", "electric") == "electric":
        heat_krw_per_kwh = elec
        heat_is_elec = True
    else:
        raise ValueError(f"economics.energy.heat_source: {en.get('heat_source')}")

    delta_t = (temp_c - ambient).clip(lower=0)
    slurry_kg = acid_l * float(acid.get("density_kg_per_l", 1.12)) + feed_kg
    heat_kwh = (
        slurry_kg * float(en.get("slurry_cp_kj_per_kg_k", 3.8)) * delta_t / KJ_PER_KWH
    ) / eff
    c_heat = heat_kwh * heat_krw_per_kwh

    agit_kwh = float(en.get("agitation_kw", 5.0)) * time_hr
    loss_kwh = float(en.get("heat_loss_kw_per_k", 0.1)) * delta_t * time_hr / eff
    c_hold = agit_kwh * elec + loss_kwh * heat_krw_per_kwh

    # ── 고온 비선형: 증발 손실 · 배기 ────────────────────
    vap = e.get("vapor", {}) or {}
    vap_kwh = (
        float(vap.get("loss_kw_per_kpa", 0.0)) * water_vapor_kpa(temp_c) * time_hr / eff
    )
    offgas = vap.get("offgas_krw_per_c_above", {}) or {}
    above = (temp_c - float(offgas.get("threshold_c", 90.0))).clip(lower=0)
    c_vapor = (
        vap_kwh * heat_krw_per_kwh
        + float(offgas.get("krw_per_c_hr", 0.0)) * above * time_hr
    )

    # ── 반응조 점유 · 탄소 ───────────────────────────────
    c_capacity = (
        float((e.get("capacity", {}) or {}).get("reactor_hour_krw", 0.0)) * time_hr
    )

    elec_kwh = agit_kwh + (heat_kwh + loss_kwh + vap_kwh if heat_is_elec else 0.0)
    carbon = e.get("carbon", {}) or {}
    if carbon.get("enabled"):
        c_carbon = (
            elec_kwh
            * float(carbon.get("ef_t_per_mwh", 0.4173))
            / 1000.0
            * float(carbon.get("kau_krw_per_t", 23700))
        )
    else:
        c_carbon = pd.Series(0.0, index=df.index)

    # ── 금속 가치 ────────────────────────────────────────
    rev = e.get("revenue", {}) or {}
    ni_kg = feed_kg * float(feed["ni_pct"]) / 100 * df["ni_pred"].clip(0, 100) / 100
    co_kg = feed_kg * float(feed["co_pct"]) / 100 * df["co_pred"].clip(0, 100) / 100
    revenue = (
        (
            ni_kg * float(rev.get("ni_usd_per_t", 15745))
            + co_kg * float(rev.get("co_usd_per_t", 44000))
        )
        / 1000.0
        * float(rev.get("payable", 0.80))
        * fx
    )

    out = pd.DataFrame(
        {
            "acid_kg": acid_kg,
            "energy_kwh": heat_kwh + agit_kwh + loss_kwh + vap_kwh,
            "c_acid": c_acid,
            "c_neut": c_neut,
            "c_heat": c_heat,
            "c_hold": c_hold,
            "c_vapor": c_vapor,
            "c_capacity": c_capacity,
            "c_carbon": c_carbon,
        },
        index=df.index,
    )
    out["c_total"] = out[COST_COLS].sum(axis=1)
    out["revenue"] = revenue
    out["profit"] = out["revenue"] - out["c_total"]
    return out[ECON_COLS]


def assumptions(cfg: dict) -> dict:
    """출력 · 보고서에 함께 적을 단가 가정 요약 (근거 포함)."""
    e = get(cfg, "economics", {}) or {}
    acid = e.get("acid", {}) or {}
    return {
        "objective": objective(cfg),
        "basis": e.get("basis", "가정 단가"),
        "acid": {
            "molarity": acid.get("molarity", 2.0),
            "price_usd_per_t": acid.get("price_usd_per_t", 113),
            "price_basis": acid.get(
                "price_basis",
                "영풍은 황산을 자체 생산 → 기회비용(국내 수출 단가) 기준",
            ),
            "excess_neutralized": acid.get("excess_neutralized", 0.5),
        },
        "fx_krw_per_usd": e.get("fx_krw_per_usd", 1340),
        "reactor_hour_krw": (e.get("capacity", {}) or {}).get("reactor_hour_krw", 0),
    }
