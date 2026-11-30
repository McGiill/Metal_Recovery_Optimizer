# Module 2 — 회수율 예측

> 기준일 2026-11-30, 모델 버전 `p3-v0.2`.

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
| 평가 그림 | `docs/figures/p3_01~07_*.png` |
| 전체 모델링 과정 | `notebooks/03_module2_prediction.ipynb` |

## 데이터와 평가 설계

- Module 1의 420행을 사용한다. 전역 대치된 291칸은 검증 누수를 막기 위해 NaN으로 되돌리고 각 학습 fold 안에서 다시 대치한다.
- 앞 365행은 개발 구간, 마지막 55행은 시험 구간이다. 개발 구간에서는 4-fold 확장 윈도 시간순 CV를 사용한다.
- 시험 구간은 과거 분석에서 이미 본 자료이므로 외부 검증이 아닌 내부 참고 평가다.
- 최종 정책 C는 공정변수가 모두 관측된 345행만 학습하며, 공정변수 결측 입력은 예측하지 않는다.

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

joint 구간은 두 금속을 동시에 판단할 때 사용한다. 이는 현재 데이터의 내부 보정 결과이며 미래 배치의 통계적 보장은 신규 데이터로 다시 확인해야 한다. `predict_batch()`는 정상 입력에만 90% joint 구간을 표시하고 학습 범위 밖 입력에는 경고와 NaN 구간을 반환한다.

## 변수 영향과 SHAP

Permutation importance와 SHAP을 함께 저장한다. 시험 데이터의 평균 절대 SHAP 기준 상위 변수는 두 금속 모두 `temp_c`, `arrhenius`, `acid_l` 순이다. `temp_c`와 `arrhenius`는 강하게 연결되어 있으므로 기여도가 나뉘거나 서로 상쇄될 수 있다. SHAP은 예측 기여도이며 인과 효과가 아니다.

SHAP 표·그림(`p3_06`, `p3_07`)은 `shap`이 설치된 환경(`requirements.txt`)에서만 만든다. Docker 런타임 이미지처럼 `shap`이 없으면 학습은 그대로 하고 이 단계만 건너뛴다.

## 한계

- 목표 동시 달성 표본이 매우 적어 보수적 90% 하한으로 목표 달성을 확정한 사례는 없다.
- C급과 목표 부근의 신규 배치 데이터가 우선 필요하다.
- 3000 K의 물리적 타당성은 기업의 공정 지식이나 실험값으로 별도 확인해야 한다.
- Ridge는 학습 범위 밖에서 100%를 넘는 값을 낼 수 있으므로 `out_of_domain` 입력을 추천에 사용하지 않는다.
