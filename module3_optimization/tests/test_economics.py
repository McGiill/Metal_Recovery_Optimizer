"""economics.py 단위 테스트 — 손계산 대조 · 단조성 · 비선형 · 설정 처리.

단가는 config.yaml 에 의존하지 않도록 테스트 안에 적는다 (COST_BASED_OPTIMIZATION.md 5.4 기본값).
"""

import numpy as np
import pandas as pd
import pytest

from module3_optimization import economics as E
from module3_optimization.tests.conftest import FEED_A

ECON = {
    "enabled": True,
    "objective": "cost_min",
    "fx_krw_per_usd": 1340,
    "acid": {
        "molarity": 2.0,
        "density_kg_per_l": 1.12,
        "price_usd_per_t": 113,
        "excess_neutralized": 0.5,
    },
    "neutralizer": {"kind": "naoh", "kg_per_kg_acid": 0.816, "price_usd_per_t": 345},
    "energy": {
        "heat_source": "electric",
        "elec_krw_per_kwh": 170,
        "gas_krw_per_mj": 25.9,
        "heater_efficiency": 0.85,
        "ambient_c": 20,
        "slurry_cp_kj_per_kg_k": 3.8,
        "agitation_kw": 5,
        "heat_loss_kw_per_k": 0.1,
    },
    "vapor": {
        "loss_kw_per_kpa": 0.0,
        "offgas_krw_per_c_above": {"threshold_c": 90, "krw_per_c_hr": 0},
    },
    "capacity": {"reactor_hour_krw": 16000},
    "revenue": {"ni_usd_per_t": 15745, "co_usd_per_t": 44000, "payable": 0.80},
    "carbon": {"enabled": False, "kau_krw_per_t": 23700, "ef_t_per_mwh": 0.4173},
}


def cfg_with(**override):
    econ = {k: (dict(v) if isinstance(v, dict) else v) for k, v in ECON.items()}
    for path, value in override.items():
        section, key = path.split("__")
        econ[section][key] = value
    return {"economics": econ}


def rows(**cols):
    base = {
        "acid_l": [1000.0],
        "temp_c": [80.0],
        "time_hr": [4.0],
        "ni_pred": [90.0],
        "co_pred": [85.0],
    }
    base.update({k: v if isinstance(v, list) else [v] for k, v in cols.items()})
    n = max(len(v) for v in base.values())
    return pd.DataFrame({k: v * n if len(v) == 1 else v for k, v in base.items()})


# ── 손계산 대조 (COST_BASED_OPTIMIZATION.md 5.1 식) ────────────


def test_matches_hand_calculation():
    out = E.evaluate(rows(), FEED_A, {"economics": ECON}).iloc[0]
    fx = 1340
    acid_kg = 1000 * 2.0 * 0.09808  # 196.16 kg
    assert out["acid_kg"] == pytest.approx(acid_kg)
    assert out["c_acid"] == pytest.approx(acid_kg * 113 * fx / 1000)  # ≈ ₩29,700
    assert out["c_neut"] == pytest.approx(acid_kg * 0.5 * 0.816 * 345 * fx / 1000)
    slurry = 1000 * 1.12 + 100  # 1,220 kg
    heat_kwh = slurry * 3.8 * (80 - 20) / 3600 / 0.85
    assert out["c_heat"] == pytest.approx(heat_kwh * 170)  # ≈ ₩15,450
    hold = 5 * 4 * 170 + 0.1 * (80 - 20) * 4 / 0.85 * 170
    assert out["c_hold"] == pytest.approx(hold)  # ≈ ₩8,200
    assert out["c_capacity"] == pytest.approx(16000 * 4)
    assert out["c_vapor"] == 0 and out["c_carbon"] == 0
    revenue = (100 * 0.25 * 0.90 * 15745 + 100 * 0.10 * 0.85 * 44000) / 1000 * 0.8 * fx
    assert out["revenue"] == pytest.approx(revenue)  # ≈ ₩780,700
    assert out["c_total"] == pytest.approx(
        out[["c_acid", "c_neut", "c_heat", "c_hold", "c_capacity"]].sum()
    )
    assert out["profit"] == pytest.approx(out["revenue"] - out["c_total"])


def test_index_is_preserved_and_columns_fixed():
    df = rows(acid_l=[800.0, 900.0]).set_axis([7, 3])
    out = E.evaluate(df, FEED_A, {"economics": ECON})
    assert list(out.index) == [7, 3] and list(out.columns) == E.ECON_COLS


# ── 단조성 · 비선형 ─────────────────────────────────────


@pytest.mark.parametrize(
    "col, values, cost",
    [
        ("acid_l", [600.0, 900.0, 1200.0], "c_acid"),
        ("acid_l", [600.0, 900.0, 1200.0], "c_neut"),
        ("temp_c", [50.0, 70.0, 90.0], "c_heat"),
        ("time_hr", [2.0, 4.0, 6.0], "c_hold"),
        ("time_hr", [2.0, 4.0, 6.0], "c_capacity"),
    ],
)
def test_each_cost_grows_with_its_lever(col, values, cost):
    out = E.evaluate(rows(**{col: values}), FEED_A, {"economics": ECON})
    assert out[cost].is_monotonic_increasing and out[cost].iloc[-1] > out[cost].iloc[0]


def test_vapor_cost_is_convex_in_temperature():
    """멘토: 온도 비용은 비선형일 수 있다 — 증발 손실은 고온에서 가파르게 는다."""
    cfg = cfg_with(vapor__loss_kw_per_kpa=0.01)
    out = E.evaluate(rows(temp_c=[75.0, 85.0, 95.0]), FEED_A, cfg)
    step1 = out["c_vapor"].iloc[1] - out["c_vapor"].iloc[0]
    step2 = out["c_vapor"].iloc[2] - out["c_vapor"].iloc[1]
    assert step2 > step1 > 0


def test_offgas_surcharge_only_above_threshold():
    cfg = cfg_with(
        vapor__offgas_krw_per_c_above={"threshold_c": 90, "krw_per_c_hr": 100}
    )
    out = E.evaluate(rows(temp_c=[85.0, 90.0, 95.0], time_hr=2.0), FEED_A, cfg)
    assert out["c_vapor"].tolist() == pytest.approx([0.0, 0.0, 100 * 5 * 2])


def test_water_vapor_pressure_reference_points():
    p = E.water_vapor_kpa([80.0, 95.0, 100.0])
    assert p == pytest.approx([47.4, 84.5, 101.3], abs=0.5)


def test_revenue_grows_with_recovery_and_price():
    out = E.evaluate(rows(co_pred=[85.0, 90.0]), FEED_A, {"economics": ECON})
    assert out["revenue"].iloc[1] > out["revenue"].iloc[0]
    hi = E.evaluate(rows(), FEED_A, cfg_with(revenue__co_usd_per_t=60000))
    lo = E.evaluate(rows(), FEED_A, {"economics": ECON})
    assert hi["revenue"].iloc[0] > lo["revenue"].iloc[0]


def test_zero_prices_give_zero_cost():
    cfg = cfg_with(
        acid__price_usd_per_t=0,
        neutralizer__price_usd_per_t=0,
        energy__elec_krw_per_kwh=0,
        capacity__reactor_hour_krw=0,
    )
    out = E.evaluate(rows(), FEED_A, cfg)
    assert out["c_total"].iloc[0] == 0


# ── 설정 처리 ────────────────────────────────────────────


def test_gas_heating_uses_gas_price():
    elec = E.evaluate(rows(), FEED_A, {"economics": ECON}).iloc[0]
    gas = E.evaluate(rows(), FEED_A, cfg_with(energy__heat_source="gas")).iloc[0]
    assert gas["c_heat"] == pytest.approx(elec["c_heat"] / 170 * 25.9 * 3.6)


def test_carbon_cost_only_when_enabled():
    on = cfg_with(carbon__enabled=True)
    out = E.evaluate(rows(), FEED_A, on).iloc[0]
    assert out["c_carbon"] == pytest.approx(out["energy_kwh"] * 0.4173 / 1000 * 23700)


def test_objective_selection():
    assert E.objective({}) == "acid_proxy"  # economics 블록 없음 → 종전 방식
    assert E.objective({"economics": {**ECON, "enabled": False}}) == "acid_proxy"
    assert E.objective({"economics": ECON}) == "cost_min"
    with pytest.raises(ValueError):
        E.objective({"economics": {**ECON, "objective": "max_recovery"}})


def test_unknown_heat_source_is_rejected():
    with pytest.raises(ValueError):
        E.evaluate(rows(), FEED_A, cfg_with(energy__heat_source="coal"))


def test_assumptions_record_self_produced_acid_basis():
    a = E.assumptions({"economics": ECON})
    assert a["acid"]["price_usd_per_t"] == 113
    assert "자체 생산" in a["acid"]["price_basis"]


def test_no_nan_on_full_grid_shape():
    n = 1000
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "acid_l": rng.uniform(400, 1500, n),
            "temp_c": rng.uniform(40, 95, n),
            "time_hr": rng.uniform(1, 8, n),
            "ni_pred": rng.uniform(60, 100, n),
            "co_pred": rng.uniform(50, 95, n),
        }
    )
    out = E.evaluate(df, FEED_A, {"economics": ECON})
    assert np.isfinite(out.to_numpy()).all()
