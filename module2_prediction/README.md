# Module 2 — 회수율 예측

> 기준일 2026-11-30, 모델 버전 `p3-v0.2`. 2026-12-04 LIME 지역 설명 추가 (모델 · 평가 수치는 그대로).

## 실행

```bash
python -m module1_preprocessing.cleaning
python -m module2_prediction.train
python -m module2_prediction.inference
python -m pytest module2_prediction/tests -q
```

`train`은 데이터 정책, 파생변수, Ridge·RandomForest·XGBoost·LightGBM, Arrhenius 가정값을 시간순 CV로 비교한 뒤 최종 모델을 저장한다. 실행 시간은 약 1분이다.

| 산출물 | 위치 |
|---|---|
| 저장 모델 | `artifacts/recovery_model.joblib` |
| 비교·평가표 | `data/processed/p3_prediction/` |
| 평가 그림 | `docs/figures/p3_01~08_*.png` |
| 전체 모델링 과정 | `notebooks/03_module2_prediction.ipynb` |

## 데이터와 평가 설계

- Module 1의 420행을 사용한다. 전역 대치된 성분 211칸은 검증 누수를 막기 위해 NaN으로 되돌리고 각 학습 fold 안에서 다시 대치한다 (`imputed_` 표시는 291칸이고, 나머지 공정 조건 80칸은 Module 1에서부터 비어 있다).
- 앞 365행은 개발 구간, 마지막 55행은 시험 구간이다. 개발 구간에서는 4-fold 확장 윈도 시간순 CV를 사용한다.
- 시험 구간은 과거 분석에서 이미 본 자료이므로 외부 검증이 아닌 내부 참고 평가다.
- 최종 정책 C는 공정변수가 모두 관측된 345행만 학습하며, 공정변수 결측 입력은 예측하지 않는다.
- 회수율(정답)은 대치하지 않는다. 정답이 비었거나 대치된 값으로 표시된 배치가 있으면 `load_module1()`이 학습을 멈추고 배치 ID를 알린다 (현 데이터에는 없다).

## 파생변수와 Arrhenius 가정

F5 후보로 `acid_time_interaction`, `acid_temp_interaction`, `arrhenius`를 함께 시험했다. Ridge에서 F5 CV RMSE는 2.174%p로 F4의 2.161%p보다 높아 채택하지 않았다.

Arrhenius 변수는 다음 식이다.

```text
arrhenius = exp(-(Ea/R) / (temp_c + 273.15))
```

여기서 3000 K는 공정 온도가 아니라 `Ea/R` 가정값이다. 에너지로 환산하면 약 24.94 kJ/mol이다. 실제 활성화에너지가 제공되지 않아 1500, 2250, 3000, 4500, 6000 K를 개발 CV에서 비교했다.

| Ea/R | CV RMSE (%p) |
|---:|---:|
| 1500 K | 2.1643 |
| 2250 K | 2.1628 |
| **3000 K** | **2.1610** |
| 4500 K | 2.1611 |
| 6000 K | 2.1611 |

차이가 매우 작기 때문에 3000 K를 물리적으로 규명된 값으로 해석하지 않는다. 현재는 기존값을 유지하고, 영풍 측의 반응 활성화에너지 또는 신규 공정 데이터가 들어오면 다시 검증한다.

## 최종 모델

최종 설정은 **Ridge, 정책 C, 원본 11변수 + arrhenius, Ea/R=3000 K**다.

| 평가 | Ni | Co |
|---|---:|---:|
| 개발 OOF RMSE | 2.02 | 2.31 |
| 개발 OOF R² | 0.88 | 0.88 |
| 시험 RMSE | 1.85 | 1.98 |
| 시험 R² | 0.90 | 0.92 |

트리 모델은 Ridge를 4개 fold 중 3개 이상에서 이기지 못했다. 데이터가 추가되면 같은 비교 절차로 다시 선택한다.

## 등급별·목표 달성 평가

시험 데이터의 C급 RMSE는 Ni 2.21%p, Co 2.34%p로 전체 시험 RMSE보다 크다.

개발 OOF의 점예측 목표 판정 결과는 다음과 같다.

| 목표 | 실제 달성 | 예측 달성 | Precision | Recall |
|---|---:|---:|---:|---:|
| Ni ≥ 95 | 14 | 6 | 0.83 | 0.36 |
| Co ≥ 90 | 6 | 2 | 1.00 | 0.33 |
| 동시 달성 | 3 | 2 | 1.00 | 0.67 |

전체 accuracy는 높지만 달성 사례가 적어서 생긴 결과다. 특히 낮은 recall 때문에 현재 모델을 목표 달성 보증으로 사용하지 않는다.

## 보정된 예측구간

`predict_std()`는 Module 3의 보수적 판정(μ − zσ ≥ 목표)에 쓰는 조건별 σ다. 개발 OOF RMSE(Ni 2.02, Co 2.31)와 ridge·rf·hgb 예측 편차를 제곱합으로 합치며, 학습 데이터에서 먼 조건일수록 커진다(`fit_uncertainty`). 보정된 신뢰구간은 아니다. 포함률을 보정한 구간은 `predict_interval(level, joint)`가 시간순 OOF 절대잔차로 보정한 80%, 90%, 95% conformal 구간으로 제공한다.

90% 구간의 반폭은 다음과 같다.

| 구간 | Ni | Co | 개발 OOF 동시 포함률 | 시험 동시 포함률 |
|---|---:|---:|---:|---:|
| 금속별 marginal | ±3.29 | ±3.94 | 84.1% | 87.8% |
| Ni·Co joint | **±4.08** | **±4.65** | **91.0%** | **98.0%** |

joint 구간은 두 금속을 동시에 판단할 때 사용한다. 이는 현재 데이터의 내부 보정 결과이며 미래 배치의 통계적 보장은 신규 데이터로 다시 확인해야 한다. `predict_batch()`는 정상 입력에만 90% joint 구간을 표시하고 학습 범위 밖 입력에는 경고와 NaN 구간을 반환한다. 입력 오류 행(필수 값 누락 · 0 이하 공정 값 · 무한대 등)은 `invalid_input`으로 표시하고 그 행만 예측하지 않는다 — 한 행 때문에 배치 전체가 실패하지 않는다. pandas 의 결측 허용 자료형(`Float64` · `Int64` · `pd.NA`, `convert_dtypes()` 를 거친 표)으로 들어와도 결과가 같다.

## 변수 영향과 SHAP

Permutation importance와 SHAP을 함께 저장한다. 시험 데이터의 평균 절대 SHAP 기준 상위 변수는 두 금속 모두 `temp_c`, `arrhenius`, `acid_l` 순이다. `temp_c`와 `arrhenius`는 강하게 연결되어 있으므로 기여도가 나뉘거나 서로 상쇄될 수 있다. SHAP은 예측 기여도이며 인과 효과가 아니다.

SHAP 표·그림(`p3_06`, `p3_07`)은 `shap`이 설치된 환경(`requirements.txt`)에서만 만든다. Docker 런타임 이미지처럼 `shap`이 없으면 학습은 그대로 하고 이 단계만 건너뛴다.

## LIME — 배치 하나의 예측 근거

SHAP이 시험 구간 전체에서 어느 변수가 중요한지를 보여 준다면, LIME은 배치 하나의 예측을 그 배치 주변에서 선형식으로 근사해 "이 배치는 왜 이 값인가"를 설명한다 (`explain.py`의 `lime_tables`, `make_lime_figure`).

| 산출물 | 내용 |
|---|---|
| `data/processed/p3_prediction/lime_values_test.csv` | 배치 × 금속 × 입력 변수별 기울기(`lime_weight`) · 기여도(`contribution`) · 지역 R²(`local_r2`) |
| `data/processed/p3_prediction/lime_importance_test.csv` | 변수별 평균 절대 기여도 |
| `docs/figures/p3_08_lime_local.png` | 예측 Ni 회수율이 가장 높은 배치와 가장 낮은 배치의 기여도 (Ni · Co) |

- **대상:** 입력 11개가 모두 기록된 시험 배치 31건. 흔들 범위는 개발 구간 자료로 정한다.
- **읽는 법:** `lime_weight`는 그 배치 근처에서 입력이 1 표준편차 커질 때 예측이 달라지는 양(%p), `contribution = lime_weight × z`는 평균적인 배치와 견줘 그 입력 때문에 예측이 달라진 양이다. 절편 + 기여도 합 = 선형 근사의 예측값이다.
- **원본 입력 11개 단위로 설명한다.** 파생 변수와 회귀식을 통째로 블랙박스로 두므로, 온도를 흔들면 `arrhenius` 항도 함께 바뀐다. SHAP에서 `temp_c`와 `arrhenius`로 나뉘던 온도의 기여가 하나로 합쳐진다.
- **결과:** 지역 R² 중앙값 Ni 0.94 · Co 0.97. 평균 절대 기여도 상위는 Ni가 `acid_l` 2.48 · `temp_c` 2.44 · `time_hr` 2.23 · `al_pct` 1.43, Co가 `temp_c` 2.92 · `acid_l` 2.37 · `al_pct` 2.17 · `time_hr` 1.96 (%p)이다. 온도 · 황산 · 시간은 예측을 올리고 불순물(Al · Cu · Fe)과 원료 투입량은 내리는 방향으로, SHAP의 결과와 같다.
- **구간으로 나누지 않는다** (`discretize_continuous=False`). LIME 기본값처럼 입력을 사분위 구간으로 나누면 "temp_c > 82"처럼 읽기 쉽지만, 이 모델에서는 지역 R²가 0.4 안팎으로 떨어져 설명이 예측을 따라가지 못했다.
- LIME 값도 예측 기여도이며 인과 효과가 아니다.

LIME 표·그림은 `lime`이 설치된 환경(`requirements.txt`)에서만 만든다. 없으면 SHAP과 마찬가지로 이 단계만 건너뛴다. 테스트는 `tests/test_explain.py`.

## 한계

- 목표 동시 달성 표본이 매우 적어 보수적 90% 하한으로 목표 달성을 확정한 사례는 없다.
- C급과 목표 부근의 신규 배치 데이터가 우선 필요하다.
- 3000 K의 물리적 타당성은 기업의 공정 지식이나 실험값으로 별도 확인해야 한다.
- Ridge는 학습 범위 밖에서 100%를 넘는 값을 낼 수 있으므로 `out_of_domain` 입력을 추천에 사용하지 않는다.
