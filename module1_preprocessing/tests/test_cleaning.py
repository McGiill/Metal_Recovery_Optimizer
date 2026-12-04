"""Module 1 정제(cleaning.py) 단위 테스트 + 원본 엑셀 회귀 테스트.

단위 테스트는 작은 표를 직접 만들어 규칙 하나씩 본다.
회귀 테스트(RAW_PATH)는 원본 엑셀이 있을 때만 돈다 — 정제 결과가 문서에 적은 수치
(424 → 420행, 센티널 9건, 등급 A · B · C)와 달라지면 알려 준다.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from module1_preprocessing import cleaning as p1

RAW_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "raw"
    / "영풍그룹_금속회수율최적화_RawMaterialData_학생배포용.xlsx"
)
TO_RAW = {v: k for k, v in p1.COLUMN_MAP.items()}


def _frame(n=6, **overrides) -> pd.DataFrame:
    """정제 전 단계(영문 컬럼명)의 작은 표. 등급은 A · A · B · B · C · C 순서."""
    step = np.arange(n, dtype=float)
    data = {
        "batch_id": [f"T-{i:03d}" for i in range(n)],
        "analysis_date": ["2025-01-02"] * n,
        "grade": np.resize(["A", "A", "B", "B", "C", "C"], n),
        "ni_pct": 20.0 + step,
        "co_pct": 8.0 + step / 10,
        "li_pct": 4.0,
        "mn_pct": 10.0,
        "cu_pct": 1.0,
        "fe_pct": 1.0,
        "al_pct": 2.0,
        "feed_kg": 100.0 + step,
        "acid_l": 800.0 + 10 * step,
        "temp_c": 70.0 + step,
        "time_hr": 4.0,
        "ni_recovery_pct": 90.0,
        "co_recovery_pct": 85.0,
    }
    data.update(overrides)
    return pd.DataFrame(data)


def _raw_like(frame: pd.DataFrame) -> pd.DataFrame:
    """영문 컬럼명 표 → 원본 엑셀과 같은 한글 컬럼명."""
    return frame.rename(columns=TO_RAW)


# ── 컬럼명 · 중복 ───────────────────────────────────────────


def test_normalize_columns_renames_to_snake_case():
    out = p1.normalize_columns(_raw_like(_frame()))
    assert list(out.columns) == list(p1.COLUMN_MAP.values())


def test_normalize_columns_rejects_missing_columns():
    raw = _raw_like(_frame()).drop(columns=["침출온도_C"])
    with pytest.raises(ValueError, match="침출온도_C"):
        p1.normalize_columns(raw)


def test_drop_duplicate_rows_removes_only_identical_rows():
    frame = _frame()
    doubled = pd.concat([frame, frame.iloc[[0, 3]]], ignore_index=True)
    nearly = frame.iloc[[1]].assign(acid_l=999.0)  # 한 칸이라도 다르면 남긴다
    out = p1.drop_duplicate_rows(pd.concat([doubled, nearly], ignore_index=True))
    assert len(out) == len(frame) + 1
    assert list(out.index) == list(range(len(out)))


# ── 날짜 ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    ["2025-01-03", "2025/01/03", "03.01.2025", "20250103", "Jan 03, 2025", "01/03/25", " 2025-01-03 "],
)
def test_parse_dates_reads_all_six_formats_as_the_same_day(text):
    """03.01.2025 는 일.월.연, 01/03/25 는 월/일/연 으로 읽는다 (배치 순서로 확정한 규칙)."""
    assert p1.parse_dates(pd.Series([text]))[0] == pd.Timestamp("2025-01-03")


def test_parse_dates_leaves_missing_and_unknown_as_nat():
    out = p1.parse_dates(pd.Series([None, "", "모름", "2025-13-45", "2025-02-10"]))
    assert out.isna().tolist() == [True, True, True, True, False]
    assert str(out.dtype) == "datetime64[ns]"


def test_parse_dates_keeps_the_index():
    series = pd.Series(["2025-01-02", "20250105"], index=[10, 20])
    assert list(p1.parse_dates(series).index) == [10, 20]


# ── 등급 ────────────────────────────────────────────────────


def test_normalize_grade_merges_all_twelve_spellings():
    raw = pd.Series(["A", "a", " A ", "A급", "B", "b", " B ", "B급", "C", "c", " C ", "C급"])
    assert p1.normalize_grade(raw).tolist() == ["A"] * 4 + ["B"] * 4 + ["C"] * 4


def test_normalize_grade_rejects_unknown_grade():
    with pytest.raises(ValueError, match="D"):
        p1.normalize_grade(pd.Series(["A", "D급"]))


# ── 센티널 ──────────────────────────────────────────────────


def test_mask_sentinels_turns_them_into_nan_with_flags():
    frame = _frame()
    frame.loc[0, "ni_pct"] = 999.0
    frame.loc[1, "acid_l"] = 15000.0
    frame.loc[2, "temp_c"] = -5.0
    frame.loc[3, "time_hr"] = 0.0
    out = p1.mask_sentinels(frame)
    for row, col in enumerate(["ni_pct", "acid_l", "temp_c", "time_hr"]):
        assert pd.isna(out.loc[row, col])
        assert out[f"sentinel_{col}"].tolist() == [i == row for i in range(len(frame))]
    # 원래 표는 그대로다
    assert frame.loc[0, "ni_pct"] == 999.0


def test_mask_sentinels_keeps_valid_boundary_values():
    """정상 범위의 끝 값(황산 1500 L, 온도 40 ℃)은 센티널이 아니다."""
    frame = _frame()
    frame.loc[0, "acid_l"] = 1500.0
    frame.loc[1, "temp_c"] = 40.0
    out = p1.mask_sentinels(frame)
    assert out.loc[0, "acid_l"] == 1500.0 and out.loc[1, "temp_c"] == 40.0
    assert not out[[c for c in out if c.startswith("sentinel_")]].any().any()


# ── 대치 ────────────────────────────────────────────────────


def test_impute_fills_composition_with_the_grade_median():
    frame = _frame(n=9, grade=["A"] * 3 + ["B"] * 3 + ["C"] * 3)
    frame["ni_pct"] = [24.0, 26.0, np.nan, 18.0, np.nan, 20.0, 12.0, 14.0, 13.0]
    out = p1.impute(frame)
    assert out.loc[2, "ni_pct"] == 25.0  # A급 중앙값
    assert out.loc[4, "ni_pct"] == 19.0  # B급 중앙값 — 전체 중앙값(18)이 아니다
    assert out["imputed_ni_pct"].tolist() == [False, False, True, False, True] + [False] * 4


def test_impute_never_fills_process_columns():
    """공정 조건은 작업자가 정한 값이라 추정하지 않는다. 결측 위치만 플래그로 남긴다."""
    frame = _frame()
    frame.loc[0, "temp_c"] = np.nan
    frame.loc[1, "time_hr"] = np.nan
    frame.loc[2, "acid_l"] = np.nan
    frame.loc[3, "feed_kg"] = np.nan
    for strategy in ("grade_median", "median", "mean"):
        out = p1.impute(frame, strategy=strategy)
        assert out[p1.PROCESS_COLS].isna().sum().sum() == 4
        assert out["imputed_temp_c"].tolist()[:2] == [True, False]
        assert out["imputed_feed_kg"].sum() == 1


def test_impute_never_fills_targets():
    """회수율은 정답이다. 중앙값으로 채우면 만들어 낸 값이 학습 정답으로 쓰인다 — NaN 으로 둔다."""
    frame = _frame()
    frame.loc[0, "ni_recovery_pct"] = np.nan
    frame.loc[3, "co_recovery_pct"] = np.nan
    for strategy in ("grade_median", "median", "mean"):
        out = p1.impute(frame, strategy=strategy)
        assert np.isnan(out.loc[0, "ni_recovery_pct"])
        assert np.isnan(out.loc[3, "co_recovery_pct"])
        assert out["imputed_ni_recovery_pct"].tolist() == [True] + [False] * 5
        assert out["imputed_co_recovery_pct"].sum() == 1
    # drop 은 정답이 없는 행도 뺀다
    assert list(p1.impute(frame, strategy="drop").index) == [0, 1, 2, 3]
    assert p1.impute(frame, strategy="drop")["batch_id"].tolist() == [
        "T-001",
        "T-002",
        "T-004",
        "T-005",
    ]


def test_impute_falls_back_to_overall_median_when_a_grade_is_all_missing():
    frame = _frame(n=6)
    frame.loc[frame["grade"] == "C", "co_pct"] = np.nan
    out = p1.impute(frame)
    assert out["co_pct"].notna().all()
    assert out.loc[4, "co_pct"] == pytest.approx(frame["co_pct"].median())


def test_impute_median_mean_and_drop():
    frame = _frame(n=6)
    frame["cu_pct"] = [1.0, 2.0, 3.0, 10.0, np.nan, np.nan]
    assert p1.impute(frame, strategy="median").loc[4, "cu_pct"] == 2.5
    assert p1.impute(frame, strategy="mean").loc[5, "cu_pct"] == 4.0
    dropped = p1.impute(frame, strategy="drop")
    assert len(dropped) == 4 and list(dropped.index) == [0, 1, 2, 3]


def test_impute_treats_non_numeric_cells_as_missing():
    frame = _frame().astype({"fe_pct": object})
    frame.loc[0, "fe_pct"] = "측정불가"
    out = p1.impute(frame)
    assert bool(out.loc[0, "imputed_fe_pct"]) and out.loc[0, "fe_pct"] == 1.0


def test_impute_rejects_unknown_strategy():
    with pytest.raises(ValueError):
        p1.impute(_frame(), strategy="knn")


# ── clean (전체 흐름) ───────────────────────────────────────


def test_clean_returns_the_contract_schema():
    frame = _frame()
    frame.loc[0, "ni_pct"] = 999.0
    frame["grade"] = ["a", " A ", "B급", "b", "C", "c"]
    frame["analysis_date"] = ["2025-01-02", "2025/01/02", "03.01.2025", "20250103", None, "01/05/25"]
    raw = _raw_like(pd.concat([frame, frame.iloc[[2]]], ignore_index=True))
    out = p1.clean(raw)

    numeric = p1.FEATURE_COLS + p1.TARGET_COLS
    expected = (
        ["batch_id", "analysis_date", "grade"]
        + numeric
        + [f"sentinel_{c}" for c in p1.SENTINELS]
        + [f"imputed_{c}" for c in numeric]
    )
    assert list(out.columns) == expected
    assert len(out) == 6  # 중복 1건 제거
    assert set(out["grade"]) == {"A", "B", "C"}
    assert out["analysis_date"].isna().sum() == 1
    # 센티널은 결측으로 바뀐 뒤 등급 중앙값으로 채워지고, 두 플래그가 모두 남는다
    assert bool(out.loc[0, "sentinel_ni_pct"]) and bool(out.loc[0, "imputed_ni_pct"])
    assert out.loc[0, "ni_pct"] == 21.0  # 같은 A급의 남은 값


# ── 표준화 ──────────────────────────────────────────────────


def test_standardize_fits_on_train_only():
    train, other = _frame(n=6), _frame(n=6, ni_pct=np.full(6, 100.0))
    scaler, train_z, other_z = p1.standardize(train, other)
    assert np.allclose(train_z[p1.FEATURE_COLS].mean(), 0.0, atol=1e-9)
    varying = [c for c in p1.FEATURE_COLS if train[c].nunique() > 1]
    assert np.allclose(train_z[varying].std(ddof=0), 1.0)
    # 다른 표는 학습 표의 평균 · 표준편차로 바꾼다 (자기 평균으로 바꾸면 0 이 된다)
    expected = (100.0 - train["ni_pct"].mean()) / train["ni_pct"].std(ddof=0)
    assert np.allclose(other_z["ni_pct"], expected)
    assert train["ni_pct"].iloc[0] == 20.0  # 입력은 바꾸지 않는다
    assert scaler.n_features_in_ == len(p1.FEATURE_COLS)


# ── 원본 엑셀 회귀 ──────────────────────────────────────────


@pytest.fixture(scope="module")
def cleaned_raw():
    if not RAW_PATH.exists():
        pytest.skip("원본 엑셀이 없다 (data/raw/)")
    return p1.load_raw(str(RAW_PATH)), p1.clean(p1.load_raw(str(RAW_PATH)))


def test_raw_file_row_counts(cleaned_raw):
    raw, out = cleaned_raw
    assert raw.shape == (424, 16)
    assert len(out) == 420  # 완전히 같은 행 4건 제거
    assert out["batch_id"].is_unique


def test_raw_file_grades_and_dates(cleaned_raw):
    raw, out = cleaned_raw
    assert raw["원료등급"].nunique() == 12
    assert set(out["grade"]) == {"A", "B", "C"}
    # 원본에서 날짜가 빈 배치만 NaT 다 (형식을 못 읽어서 생긴 NaT 는 없다)
    raw_missing = p1.drop_duplicate_rows(p1.normalize_columns(raw))["analysis_date"].isna()
    assert out["analysis_date"].isna().tolist() == raw_missing.tolist()
    # 배치 ID 순서와 날짜 순서가 같다 — 6종 포맷의 일 · 월 순서를 바르게 읽었다는 확인
    dated = out.dropna(subset=["analysis_date"])
    assert dated["analysis_date"].is_monotonic_increasing


def test_raw_file_sentinels(cleaned_raw):
    _, out = cleaned_raw
    counts = {c: int(out[f"sentinel_{c}"].sum()) for c in p1.SENTINELS}
    assert counts == {"ni_pct": 3, "acid_l": 2, "temp_c": 2, "time_hr": 2}
    for col, values in p1.SENTINELS.items():
        assert not out[col].isin(values).any()


def test_raw_file_missing_values(cleaned_raw):
    _, out = cleaned_raw
    assert out[p1.COMPOSITION_COLS + p1.TARGET_COLS].notna().all().all()
    # 공정 값은 채우지 않는다: 남은 결측 = 결측 플래그
    for col in p1.PROCESS_COLS:
        assert out[col].isna().equals(out[f"imputed_{col}"])
    assert not out[[f"imputed_{c}" for c in p1.TARGET_COLS]].any().any()
    # 채운 성분 값은 그 등급의 관측값 범위 안에 있다
    for col in p1.COMPOSITION_COLS:
        seen = out[~out[f"imputed_{col}"]].groupby("grade", observed=True)[col].agg(["min", "max"])
        filled = out[out[f"imputed_{col}"]]
        lo, hi = filled["grade"].map(seen["min"]), filled["grade"].map(seen["max"])
        assert ((filled[col] >= lo.astype(float)) & (filled[col] <= hi.astype(float))).all()
