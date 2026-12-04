"""LIME 지역 설명 (explain.lime_tables) 테스트.

실행: python -m pytest module2_prediction/tests -q   (data/processed/batches.csv 와 lime 필요)
"""

import numpy as np
import pytest

from module2_prediction import config as C
from module2_prediction.data import load_module1, split_dev_test
from module2_prediction.model import RecoveryModel

pytest.importorskip("lime")
pytestmark = pytest.mark.skipif(not C.M1_BATCHES.exists(), reason="Module 1 출력 없음")

from module2_prediction.explain import lime_tables, make_lime_figure  # noqa: E402


@pytest.fixture(scope="module")
def explained():
    dev, test = split_dev_test(load_module1())
    model = RecoveryModel("ridge", "C", "F4").fit(dev, dev[C.TARGETS])
    background, frame = dev[dev["process_complete"]], test[test["process_complete"]]
    values, importance = lime_tables(model, background, frame, max_rows=6, num_samples=500)
    return model, background, frame, values, importance


def test_lime_explains_every_input_of_every_batch(explained):
    _, _, frame, values, importance = explained
    complete = frame.dropna(subset=C.FEATURE_COLS).head(6)  # 입력이 빠진 배치는 설명하지 않는다
    assert set(values["batch_id"]) == set(complete["batch_id"].astype(str))
    assert len(values) == len(complete) * len(C.TARGETS) * len(C.FEATURE_COLS)
    assert set(values["feature"]) == set(C.FEATURE_COLS) and set(values["target"]) == {"ni", "co"}
    assert np.isfinite(values[["lime_weight", "z", "contribution", "local_r2"]].to_numpy()).all()
    assert len(importance) == len(C.TARGETS) * len(C.FEATURE_COLS)
    for _, part in importance.groupby("target"):
        assert part["mean_abs_contribution"].is_monotonic_decreasing


def test_lime_contributions_add_up_to_the_local_prediction(explained):
    _, background, _, values, _ = explained
    for (_, _), part in values.groupby(["batch_id", "target"]):
        head = part.iloc[0]
        assert head["intercept"] + part["contribution"].sum() == pytest.approx(head["local_prediction"])
    # z 는 background(학습 구간) 평균 · 표준편차 기준이다
    reference = background[C.FEATURE_COLS].dropna()
    row = values.iloc[0]
    col = reference[row["feature"]]
    assert row["z"] == pytest.approx((row["feature_value"] - col.mean()) / col.std(ddof=0))


def test_lime_follows_a_near_linear_model_closely(explained):
    """ridge 는 원본 입력에 거의 선형이라 지역 선형 근사가 잘 맞아야 한다 (방향도 사전 상관과 같다)."""
    _, _, _, values, importance = explained
    per_batch = values.drop_duplicates(["batch_id", "target"])
    assert per_batch["local_r2"].min() > 0.8
    sign = importance.set_index(["target", "feature"])["mean_weight"]
    for target in ("ni", "co"):
        assert sign[(target, "temp_c")] > 0 and sign[(target, "acid_l")] > 0
        assert sign[(target, "al_pct")] < 0 and sign[(target, "cu_pct")] < 0


def test_lime_is_reproducible(explained):
    model, background, frame, values, _ = explained
    again, _ = lime_tables(model, background, frame, max_rows=6, num_samples=500)
    assert np.array_equal(values["lime_weight"].to_numpy(), again["lime_weight"].to_numpy())


def test_lime_figure_is_written(explained, tmp_path):
    values = explained[3]
    make_lime_figure(values, out_dir=tmp_path)
    assert (tmp_path / "p3_08_lime_local.png").stat().st_size > 20_000
