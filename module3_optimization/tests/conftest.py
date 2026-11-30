"""Module 3 테스트 공통 설정.

테스트는 두 층으로 나뉜다.

  단위 테스트  (test_core · test_grid · test_recommend · test_domain)
      알고리즘이 수학적으로 맞는지 본다. 정답을 미리 아는 가짜 해석 모델(mock_analytic)을
      쓴다 — 단조라 최소 황산량 정답을 이분 탐색으로 구할 수 있다. config.yaml 은 실제 모델
      (predictor.type: real) 그대로 두고, 테스트 설정에서만 예측기를 바꾼다.

  통합 테스트  (test_integration_real)
      Module 1 정제본 + Module 2 학습 모델로 실제 파이프라인이 동작하는지 본다.
      파일이 없으면 skip 한다.
"""

import pytest

from module3_optimization.config import load_config

UNIT_PREDICTOR = {"predictor": {"type": "mock_analytic"}}


def unit_config(overrides: dict | None = None) -> dict:
    """단위 테스트용 설정: config.yaml + overrides, 예측기만 가짜 해석 모델로 고정."""
    return load_config(overrides={**(overrides or {}), **UNIT_PREDICTOR})


# 불순물 합 3% (A급 수준), 원료 100kg (실제 성공 배치 95~117kg) — 확률 제약에서도 달성 가능
FEED_A = {
    "batch_id": "TEST-A",
    "ni_pct": 25.0, "co_pct": 10.0, "li_pct": 4.0, "mn_pct": 8.0,
    "cu_pct": 1.0, "fe_pct": 0.8, "al_pct": 1.2,
    "feed_kg": 100.0,
}  # fmt: skip

# 불순물 합 16% (C급 수준) — 가짜 모델에서 어떤 조건으로도 달성 불가
FEED_C = {
    "batch_id": "TEST-C",
    "ni_pct": 10.0, "co_pct": 3.0, "li_pct": 3.0, "mn_pct": 12.0,
    "cu_pct": 5.0, "fe_pct": 5.0, "al_pct": 6.0,
    "feed_kg": 150.0,
}  # fmt: skip


@pytest.fixture
def cfg():
    return unit_config()


@pytest.fixture
def feed_a():
    return dict(FEED_A)


@pytest.fixture
def feed_c():
    return dict(FEED_C)
