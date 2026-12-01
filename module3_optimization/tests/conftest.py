"""Module 3 테스트 공통 설정.

테스트는 두 층으로 나뉜다.

  단위 테스트  (test_core · test_grid · test_recommend · test_domain)
      알고리즘이 수학적으로 맞는지 본다. 정답을 미리 아는 가짜 해석 모델(mock_analytic)을
      쓴다 — 단조라 최소 황산량 정답을 이분 탐색으로 구할 수 있다. config.yaml 은 실제 모델
      (predictor.type: real) 그대로 두고, 테스트 설정에서만 예측기를 바꾼다.
      같은 이유로 목표 함수도 황산 최소(economics 꺼짐)를 기준으로 둔다 — config.yaml 기본은
      이익 최대(2026-12-01)지만 정답을 아는 문제는 황산 최소다. 원가 · 원가 경고 테스트는
      overrides 로 economics 를 켜서 본다 (test_recommend.econ_cfg).

  통합 테스트  (test_integration_real)
      Module 1 정제본 + Module 2 학습 모델로 실제 파이프라인이 동작하는지 본다.
      config.yaml 기본값(이익 최대 · 범위 안 우선)을 그대로 쓴다. 파일이 없으면 skip 한다.
"""

import pytest

from module3_optimization.config import _deep_merge, load_config

UNIT_PREDICTOR = {"predictor": {"type": "mock_analytic"}}
# 황산 최소 — 이분 탐색 정답과 맞춰 볼 수 있다
UNIT_BASE = {"economics": {"enabled": False}}


def unit_config(overrides: dict | None = None) -> dict:
    """단위 테스트용 설정: config.yaml + 황산 최소 + overrides, 예측기는 가짜 해석 모델로 고정."""
    merged = _deep_merge(_deep_merge(UNIT_BASE, overrides or {}), UNIT_PREDICTOR)
    return load_config(overrides=merged)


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
