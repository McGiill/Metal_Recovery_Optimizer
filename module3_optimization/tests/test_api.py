"""API(api/main.py) 통합 테스트 — 명세 #8 "회수율을 예측하고 최적 레시피를 추천".

서버를 띄우지 않고 경로 함수와 입력 모델을 직접 부른다 (런타임 환경에는 httpx 가 없어
fastapi 의 TestClient 를 쓸 수 없다). 기동 절차(lifespan)는 실제와 같이 거친다.
fastapi 가 없거나 실제 모델 · 정제본이 없으면 skip 한다. 저장소 루트에서 실행한다.
"""

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from pydantic import ValidationError

from module3_optimization.config import get, load_config

REAL_CFG = load_config()
MODEL_PATH = Path(get(REAL_CFG, "predictor.path", ""))
DATA_PATH = Path(get(REAL_CFG, "domain.path", ""))

pytestmark = pytest.mark.skipif(
    get(REAL_CFG, "predictor.type") != "real"
    or not MODEL_PATH.is_file()
    or not DATA_PATH.is_file(),
    reason=f"실제 모델/정제본 없음 ({MODEL_PATH}, {DATA_PATH})",
)

PROCESS_KEYS = ("acid_l", "temp_c", "time_hr")


@pytest.fixture(scope="module")
def api():
    """기동이 끝난 API 모듈 (설정 · 배치 · 판정기 · 예측기가 올라온 상태)."""
    from api import main

    loop = asyncio.new_event_loop()
    ctx = main.lifespan(main.app)
    loop.run_until_complete(ctx.__aenter__())
    yield main
    loop.run_until_complete(ctx.__aexit__(None, None, None))
    loop.close()


def _feed(api, batch_id):
    row = api.S["batches"].set_index("batch_id").loc[batch_id]
    return api.Feed(**{k: float(row[k]) for k in api.Feed.model_fields})


def test_both_kinds_of_route_are_published(api):
    paths = api.app.openapi()["paths"]
    assert {"/predict", "/recommend", "/recommend/{batch_id}", "/health"} <= set(paths)
    assert api.health()["batches"] == len(api.S["batches"]) > 0


def test_predict_returns_the_same_numbers_as_recommend(api):
    """/recommend 가 준 레시피를 /predict 에 넣으면 같은 예상 회수율 · 구간이 나온다."""
    checked = 0
    for batch_id in api.S["batches"]["batch_id"].head(40):
        row = api.S["batches"].set_index("batch_id").loc[batch_id]
        if row[list(api.Feed.model_fields)].isna().any():
            continue
        feed = _feed(api, batch_id)
        rec = api.post_recommend(api.Request(feed=feed))
        if rec["recipe"] is None:  # 원료가 적용 범위 밖
            continue
        process = api.Process(**{k: rec["recipe"][k] for k in PROCESS_KEYS})
        out = api.post_predict(api.PredictRequest(feed=feed, process=process))
        assert out["process"] == rec["recipe"] and out["prediction"] == rec["prediction"]
        json.loads(json.dumps(out, ensure_ascii=False, allow_nan=False))
        checked += 1
        if checked == 3:
            break
    assert checked == 3


def test_predict_takes_any_condition_and_flags_the_unseen(api):
    feed = _feed(api, api.S["batches"]["batch_id"].iloc[0])
    weak = api.post_predict(
        api.PredictRequest(feed=feed, process=api.Process(acid_l=500, temp_c=45, time_hr=1.5))
    )
    strong = api.post_predict(
        api.PredictRequest(feed=feed, process=api.Process(acid_l=1400, temp_c=90, time_hr=7))
    )
    assert weak["prediction"]["ni"]["mean"] < strong["prediction"]["ni"]["mean"]
    far = api.post_predict(
        api.PredictRequest(feed=feed, process=api.Process(acid_l=2500, temp_c=120, time_hr=12))
    )
    assert not far["in_training_range"] and len(far["warnings"]) >= 3


def test_validation_error_with_an_infinite_number_stays_422(api):
    """JSON 숫자 1e309 는 무한대로 읽힌다. 검증 오류 내용에 그 값이 실려도 응답은 422 여야 한다
    (종전에는 오류 응답을 JSON 으로 바꾸다가 500 이 됐다)."""
    from fastapi.encoders import jsonable_encoder
    from fastapi.exceptions import RequestValidationError

    assert json.loads('{"temp_c": 1e309}')["temp_c"] == float("inf")
    with pytest.raises(ValidationError) as caught:
        api.Process(acid_l=1000, temp_c=float("inf"), time_hr=4)
    errors = caught.value.errors()
    with pytest.raises(ValueError):  # 기본 처리 방식으로는 표준 JSON 으로 바꿀 수 없다
        json.dumps(jsonable_encoder(errors), allow_nan=False)

    loop = asyncio.new_event_loop()
    try:
        response = loop.run_until_complete(
            api.invalid_request(None, RequestValidationError(errors))
        )
    finally:
        loop.close()
    assert response.status_code == 422
    detail = json.loads(response.body)["detail"]
    assert detail[0]["loc"][-1] == "temp_c" and detail[0]["input"] == "inf"


def test_predict_rejects_bad_input(api):
    for bad in ({"acid_l": -1}, {"temp_c": 0}, {"time_hr": float("inf")}, {"acid_l": "많이"}):
        with pytest.raises(ValidationError):
            api.Process(**{"acid_l": 1000, "temp_c": 80, "time_hr": 4, **bad})
    with pytest.raises(ValidationError):
        api.Process(acid_l=1000, temp_c=80)  # 시간 누락

    # 성분 합이 100 % 를 넘는 원료는 항목별 범위는 통과하지만 422 로 거절한다
    feed = api.Feed(
        ni_pct=40, co_pct=20, li_pct=12, mn_pct=25, cu_pct=5, fe_pct=5, al_pct=5, feed_kg=100
    )
    process = api.Process(acid_l=1000, temp_c=80, time_hr=4)
    with pytest.raises(api.HTTPException) as exc:
        api.post_predict(api.PredictRequest(feed=feed, process=process))
    assert exc.value.status_code == 422 and "성분 합" in exc.value.detail
