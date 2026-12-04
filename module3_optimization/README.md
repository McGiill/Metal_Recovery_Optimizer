# Module 3 — 최적 공정 레시피 추천

> **소유자: P4** — 이 디렉터리는 P4만 수정한다.
> 상태 (2026-11-18): 실제 예측 모델(`predictor.type: real`)로 동작. 입력은 모듈 1 정제본, 적용 범위 판정은 결정 변수 3축·85 백분위, σ 는 조건별 값이다. 예측값이 계산되지 않은 후보는 제외한다. 아래 본문의 '가짜 모델' 서술은 개발 단계 기록이다. 아래 결정은 진행하면서 바뀔 수 있으며, 바뀌면 [9. 결정 기록](#9-결정-기록)에 남긴다.
> **2026-12-01 기본 동작 변경 (팀 결정, P1 반영):** ① 추천 기준이 황산 최소 → **이익 최대**(회수 금속 가치 − 원가 최대, `economics.objective: profit_max`. 같은 날 원가 최소로 먼저 바꿨다가 정정) ② 목표를 지키는 후보 중 **예측 모델 학습 범위 안 조건을 먼저** 고른다(`model_range.mode: prefer`) ③ 배치 원가가 **₩250,000**을 넘으면 경고를 붙인다(`economics.cost_warning_krw_per_batch`). 설명은 [3.2 목표 함수](#32-목표-함수) · [4.3 출력 JSON](#43-출력-json).
> **2026-12-04 개발 마무리:** ① 추천 1건 1.2초 → 약 0.3초 (결과는 그대로, [3.8 실행 속도](#38-실행-속도)) ② 탐색형 알고리즘 3종과 비교 실험 ([3.6](#36-알고리즘)) ③ 다목적 최적화 · 파레토 ([3.7](#37-다목적-보너스)) ④ 현장 적용성 근거 표 · 그림 (`analysis/evidence.py` → [`docs/figures/p4_evidence.md`](../docs/figures/p4_evidence.md)). 보고서용 서술은 [`REPORT.md`](../REPORT.md) 5장에 있다.
> 참고: [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) · [COST_BASED_OPTIMIZATION.md](COST_BASED_OPTIMIZATION.md) · [P4_OVERVIEW.md](P4_OVERVIEW.md) · [P5_HANDOFF.md](P5_HANDOFF.md). 초기 기획 문서(`MODULE3_OPTIMIZATION_SPEC.md` · `MODULE3_INDEPENDENT_WORK.md` · `PROJECT_PLAN.md`)는 저장소에 없다.

---

## 1. 무엇을 하는가

학습된 예측 모델 `f(원료, 공정) → (Ni 회수율, Co 회수율)`을 **가상 공정**으로 삼아,
주어진 원료에 대해 **Ni ≥ 95% · Co ≥ 90%를 달성하는 가장 경제적인 공정 조건**(황산·온도·시간)을
현실적인 제약 안에서 찾고, 작업자가 바로 쓸 수 있는 **레시피**로 출력한다.

새 모델을 학습하지 않는다. P3의 모델을 고정해 두고 **원하는 출력이 나오는 입력을 탐색**한다.

```
원료 성분(고정) + 목표
   │
   ├─ 후보 공정 조건 생성 (optimizers/)
   ├─ feature_fn  ── 지금: 항등 함수   / 나중: P2 add_features
   ├─ predictor   ── P3 RecoveryModel (config predictor.type: real) · 개발용 가짜 모델도 남아 있음
   ├─ 제약 판정 (constraints.py, domain.py)
   └─ 최적 선택 → 반올림·재검증 → Recipe
                                     │
                                     ▼
                        텍스트 카드 / JSON(→ P5) / CSV
```

---

## 2. 진행 원칙

- **다른 파트를 기다리지 않는다.** P1·P2·P3 결과물 자리는 인터페이스로 비워두고 가짜 구현으로 먼저 완성한다.
- **다른 모듈 파일은 건드리지 않는다.** 원본 최소 정리는 `analysis/`에서만, 임시 RF는 `artifacts/`(git 제외)에만 둔다.
- **모든 수치는 `config.yaml`에.** 목표치·범위·단위·z값·predictor 종류를 코드에 하드코딩하지 않는다.
- **가짜 모델의 수치는 결과로 쓰지 않는다.** 보고서·발표에 쓸 때는 "개발·검증용 가짜 모델"로 표기한다.
  예외: 해석적 모델로 한 **알고리즘 정확성 검증**은 그 자체가 결과다.

---

## 3. 핵심 설계 결정

### 3.1 변수

| 구분 | 컬럼 | 비고 |
|---|---|---|
| **결정 변수** | `acid_l`(400–1500 L), `temp_c`(40–95 ℃), `time_hr`(1–8 hr) | 명세 문장마다 조합이 달라 셋 다 사용 |
| 주어진 값 | `ni_pct`, `co_pct`, `li_pct`, `mn_pct`, `cu_pct`, `fe_pct`, `al_pct`, `grade`, `feed_kg` | `feed_kg`는 배치 크기로 가정 (멘토 확인 필요) |
| 파생 변수 | `acid_per_feed`, `impurity_total`, `temp_x_time`, `arrhenius` … | 후보마다 **반드시 재계산** |

컬럼명은 저장소 뼈대(`module1_preprocessing/cleaning.py`, `features.py`)의 snake_case를 따른다.

### 3.2 목표 함수

```
기본:       maximize   회수 금속 가치 − 원가 (원 / 배치)   ← 2026-12-01 부터 (profit_max). 그 전에는 acid_l 최소
            subject to μ_Ni − z·σ_Ni ≥ 95
                       μ_Co − z·σ_Co ≥ 90
                       u ∈ U  (박스 · 비율 · 현장 단위 · 적용 범위)
            학습 범위 안 후보가 있으면 그 안에서 먼저 고른다 (아래 "학습 범위 안 우선")

해 없음:    ① 목표 미달량 합  max(0, 95−판정값_Ni) + max(0, 90−판정값_Co)  최소   (판정값 = μ − z·σ)
            ② 같으면 비용 최소             → status = "infeasible"
```

- 단순 최대화(A)는 비용을 무시하고 항상 상한으로 몰리므로 채택하지 않는다.
- 달성 불가 시 사전식 비교를 써서 (C)의 임의 가중치 λ를 없앤다. 후보는 적용 범위 안으로 제한한다.
- **이익 최대가 기본이다 (2026-12-01 팀 결정, `economics.objective: profit_max`).** 목표를 지키는 조건 중 (회수 금속 가치 − 원가)가 가장 큰 것을 고른다. 원가(황산 · 중화 · 가열 · 교반 보온 · 증발 배기 · 반응조 시간)와 금속 가치(Ni · Co 시세 × 지급률)는 `config.yaml` `economics`의 가정값으로 계산한다 ([COST_BASED_OPTIMIZATION.md](COST_BASED_OPTIMIZATION.md)). 가정이 바뀌면 추천 레시피도 바뀐다. 여기서 "이익"은 침출 단계만 본 값이다 — 원료 구입비 · 후속 공정비는 들어 있지 않다. `objective: cost_min`이면 원가 최소, `economics.enabled: false`면 종전처럼 황산량을 대리 비용으로 쓴다 (`cost.weights`).
- 원가 최소와 비교하면 추천 가능한 39건 중 21건의 레시피가 조금 달라진다(황산 +0 ~ 60 L, 온도 −0 ~ 6 ℃, 시간 같음). 가치 − 원가는 평균 +0.06%, 원가는 평균 +0.24%이고, 신뢰도 `high`는 9건 → 6건이다.
- **학습 범위 안 우선 (`model_range.mode: prefer`, 기본).** 목표를 지키는 후보 중 황산 · 온도 · 시간이 모두 예측 모델 학습 범위(변수별 1~99 백분위: 421.44~1,487.12 L · 40.74~94.66 ℃ · 1.05~7.91 hr) 안인 것을 먼저 고른다. 그런 후보가 없을 때만 범위 밖 조건을 "검증 실험 권장" 경고와 함께 낸다. 탐색 범위(박스)는 그대로라 95 ℃ · 1,500 L · 8 hr도 후보로 남는다 — 막지 않고 뒤로 미룬다. 정렬 순서는 `Problem.rank_keys`가 정한다.
- **배치 원가 기준 (`economics.cost_warning_krw_per_batch`, 기본 ₩250,000).** 고른 레시피의 배치 원가가 이 값을 넘으면 "원가 … 기준 … 초과" 경고를 붙인다. 추천은 바꾸지 않는다 — 목표를 지키려면 이만큼 든다는 표시다. `null`이면 경고하지 않는다.

420건 결과 (이익 최대 · 학습 범위 안 우선, 2026-12-01): `ok` 39건 중 공정 조건이 학습 범위 밖인 것은 2건(BP-2025-0103 · 0407 — 범위 안에서는 목표를 지킬 수 없다)이고, 원가 기준 초과는 4건이다 (원가 최소로 골라도 같은 배치다). 범위를 보지 않을 때(`flag`)와의 비교는 원가 최소 기준으로 쟀다 — 13건이 범위 밖이었고, 그중 11건을 범위 안으로 옮기는 데 든 원가는 +0.1 ~ 1.6%(₩164 ~ ₩3,674)다.

### 3.3 동점 처리

(학습 범위 안 조건 먼저 — `model_range.mode: prefer`일 때) → 비용 → 예측 불확실성 → 학습 데이터와의 거리 → 온도 → 시간 (모두 작은 쪽 우선)

### 3.4 제약과 처리 방식

| 제약 | 내용 | 처리 방식 |
|---|---|---|
| 박스 | 데이터 사전 정상 범위 | 탐색 공간 제한 |
| 비율 | `acid_per_feed`가 관측 1~99 백분위 안 | 필터 / 페널티 |
| 현장 단위 | 황산 10 L · 온도 1 ℃ · 시간 0.5 hr | 격자 자체를 현장 단위로 생성 |
| 목표 회수율 | Ni ≥ 95, Co ≥ 90 | 필터 / 페널티 |
| 확률 제약 | `μ − 1.28σ ≥ 목표` (단측 90%) | 필터 / 페널티 |
| 적용 범위 | 결정 변수 3축(황산·온도·시간) 표준화 공간 kNN 평균 거리 ≤ 학습 데이터 85 백분위. 원료는 별도 판정기(99 백분위) | 필터 / 페널티 |
| 예측 모델 학습 범위 | 황산 · 온도 · 시간이 각각 Module 2 학습 데이터의 1~99 백분위 안 | `prefer`(기본): 제약이 아니라 **정렬 우선순위** — 범위 안 후보 먼저 / `exclude`: 필터 / `flag`: 경고만 |

- 모든 제약 함수는 `(만족 여부: bool Series, 위반량: float Series)`를 반환한다. Grid·Random은 bool, GA·Optuna는 페널티, NSGA-II는 위반량을 `G`로 쓴다.
- 박스는 데이터 사전 범위, 실측 범위 바깥은 적용 범위 필터가 담당한다.

### 3.5 z값 두 가지를 섞지 않는다

| 용도 | z | 의미 |
|---|---|---|
| 확률 제약 판정 | **1.28** | 단측 90% — P(실제 ≥ 목표) ≥ 0.9 |
| 카드·JSON의 예측 구간 | **1.645** | 양측 90% 구간 — `low`, `high` |

σ가 없으면(P3 모델이 std 미제공) σ = 0으로 두고 신뢰도는 최대 `medium`으로 제한한다.

신뢰도 등급(`ok`일 때): **high** = σ 있음 + 유사 배치 ≥ 5, **medium** = 유사 배치 ≥ 2 또는 적용 범위 판정기 없음, 나머지 **low**.
목표 여유(margin)는 쓰지 않는다. 비용 최소해는 정의상 목표 경계 위에 있어 여유가 항상 0에 가깝고, 안전 여유는 이미 확률 제약에 들어 있다.

### 3.6 알고리즘

| 알고리즘 | `--algo` | 역할 | 메모 |
|---|---|---|---|
| **Grid** | `grid` (기본) | 기본 엔진 (필수) | 현장 단위 격자 111 × 56 × 15 = 93,240점, 배치 예측 1회. 반올림 불필요 |
| Grid (조밀도 낮춤) | `grid_coarse` | 비교용 | 50 L · 5 ℃ · 0.5 hr ≈ 4,140점 |
| Random | `random` | 기준 비교 | 같은 격자에서 무작위로 뽑는다 |
| Optuna TPE | `bayes` | 권장 고급 기법 | 격자 번호를 정수로 제안, 제약은 위반량으로 전달. optuna 필요 |
| GA (pymoo) | `ga` | 권장 고급 기법 | 정수 인코딩으로 현장 단위 직접 반영. pymoo 필요 |
| NSGA-II (pymoo) | — | 보너스 | 아래 3.7 (`multi_objective.py`) |

선택 근거: 변수가 3개라 현장 단위 격자 9.3만 점을 배치 예측 1회로 전수 평가할 수 있어 Grid가 현장 단위 위의 전역 최적을 보장한다.
격자 자체가 현장 단위라 반올림이 필요 없고, 학습 범위 거절(`predict_batch`의 NaN)·적용 범위·박스·비율처럼 통과/탈락으로 갈리는 제약이 많아
경사 기반 방법과 맞지 않으며, 예측 모델 종류와 무관하게 동작한다. 그래서 Grid를 기본으로 쓰고, 고급 기법은 "더 적은 호출로 같은 해" 및 변수 확장 대비로 평가한다.

> 초기 근거였던 "트리 모델은 계단 함수라 기울기가 0"은 P3 최종 모델이 **Ridge**로 정해지면서 철회했다 (2026-11-18, 9장 결정 기록). 결론(Grid 기본)은 그대로다.

**비교 실험 결과 (2026-12-04, `compare.py`).** Grid 로 추천이 나오는 원료 39건에서 모든 알고리즘이 같은 격자에서 고르게 하고 Grid 의 해를 정답으로 뒀다. 탐색형은 평가 횟수마다 원료 39건 × seed 5개 = 195회 실행이다. 전체 표는 [`p4_evidence.md` 7-1](../docs/figures/p4_evidence.md).

| 알고리즘 | 평가 횟수 | 해를 찾음 | 최적 | Grid 해와의 차 중앙값 (원) | 평균 시간 (초) |
|---|---:|---:|---:|---:|---:|
| Grid (전수) | 93,240 | 100.0% | 100.0% | 0 | 0.31 |
| 무작위 | 300 / 1,000 | 53.8% / 77.4% | 1.0% / 0.0% | 6,645 / 3,741 | 0.12 / 0.14 |
| 베이지안 (Optuna TPE) | 300 / 1,000 | 100.0% / 100.0% | 30.3% / 69.7% | 224 / 0 | 3.49 / 12.65 |
| 유전 (pymoo GA) | 300 / 1,000 | 96.4% / 100.0% | 12.3% / 65.6% | 1,579 / 0 | 1.02 / 3.41 |

- 3변수에서는 해를 놓치지 않는 알고리즘 가운데 Grid 가 가장 빠르다. 무작위 탐색(0.12 ~ 0.14초)은 더 빠르지만 해를 놓치고, 베이지안 · 유전 알고리즘은 평가 횟수는 적어도 후보를 조금씩 물어보느라 시간이 더 든다.
- "Grid 해와의 차"는 목적 함수 값의 차다. 기본 기준이 이익 최대라, 원가가 아니라 (가치 − 원가)가 그만큼 작다는 뜻이다.
- Grid 가 달성 불가로 확정한 원료 5건에서 탐색형이 "해가 있다"고 잘못 답한 경우는 없었다. 다만 탐색형은 못 찾은 것과 없는 것을 구별하지 못한다. 그래서 `recommend()` 는 전체 격자가 아닌 알고리즘(`random` · `bayes` · `ga` · `grid_coarse`)이 조건을 찾지 못하면 전체 격자로 한 번 더 확인한 뒤에만 `infeasible` 로 답한다 (2026-12-04, 4.3절 `meta.fallback`). 이 비교 실험은 알고리즘을 직접 부르므로 위 표의 숫자와는 무관하다.
- 실행마다 seed 는 원료별로 다르게 준다 (`compare.run_seed` — 원료 ID 의 CRC32 + seed 번호). 모든 원료에 같은 seed 를 주면 같은 격자 점을 뽑아 원료 간 결과가 함께 움직인다.

### 3.7 다목적 (보너스)

**구현 (2026-12-04, `multi_objective.py`).**

- 기본 목표 쌍: **(배치 원가 최소, 안전 여유 최대)** — `cost`, `margin`. 안전 여유 = `min(판정값_Ni − 95, 판정값_Co − 90)`, 판정값 = `μ − 1.28σ`. 그 밖에 `value`(금속 가치) · `ni` · `co` · `acid`(황산량)를 목표로 고를 수 있다.
- (Ni, Co) 쌍을 쓰지 않는 이유: 배치 간 회수율 상관이 r = 0.916 이고, 원료를 고정한 예측 표면에서도 상충이 없다 — 원료 BP-2025-0048 의 후보 68,461개에서 Ni · Co 예측 상관 +0.993, (Ni, Co) 프론티어는 3점(폭 Ni 0.03 %p · Co 0.12 %p).
- 변수가 3개라 격자 전체에서 프론티어를 정확히 구할 수 있다 (`exact_front`). NSGA-II(`nsga2_front`)는 이것을 정답으로 두고 대조한다 (`compare_fronts`).
- 결과 (BP-2025-0048): 후보 393개 중 프론티어 65점. 원가 최소 끝 ₩226,799 · 여유 +0.00 %p ↔ 여유 최대 끝 ₩254,783 · +1.12 %p, 무릎점 ₩246,648 · +0.83 %p (1,480 L · 94 ℃ · 6.5 hr). 여유 0 인 끝은 원가 최소(`cost_min`) 추천과 같은 점이다. NSGA-II 는 2,400회 평가로 65점을 모두 찾았다 (6.3초, 전수 계산 0.4초).
- **데모 화면에는 넣지 않는다 (2026-12-04 결정).** 분석 결과로만 둔다.

### 3.8 실행 속도

추천 1건 1.24초 → 0.30초 (목표 달성 원료), 1.07초 → 0.35초 (달성 불가 원료). 420건 일괄은 `--jobs 8` 로 약 20초다 (2026-12-04).

| 바꾼 것 | 위치 |
|---|---|
| σ 를 필요한 후보에만 계산한다. σ 의 하한으로 계산해도 실행 불가인 후보는 실제로도 실행 불가이므로 건너뛴다. 해가 없을 때는 "가장 근접한 조건"이 될 수 있는 후보에만 계산한다 | `Problem._evaluate_lazy` |
| 입력 검증을 행 단위 반복에서 표 전체 연산으로 | `module2_prediction/inference.py` `predict_batch` |
| 격자 전체의 적용 범위 거리를 기억해 두고 다시 쓴다 (원료와 무관) | `domain.py` `CACHE_MIN_ROWS` |
| Grid 가 고른 조건은 이미 현장 단위라 다시 예측하지 않는다 | `recommend.py` `_snap_and_verify` |
| 일괄 실행을 프로세스로 나눈다. 예측기 · 판정기는 한 번만 만든다 | `recommend.py` `--jobs` |

**결과 동일성.** 설정 11가지 × 420건 = 4,620건의 추천이 개선 전과 같다. 하한보다 작은 σ 가 실제로 나오는 등 결과가 달라질 수 있는 경우에는 `_evaluate_lazy` 가 `None` 을 돌려주고 종전처럼 전부 계산한다. 테스트는 `tests/test_lazy.py`.

---

## 4. 인터페이스 (P4가 가정하는 것)

팀 `docs/INTERFACE.md`는 만들지 않았다. 모듈 사이의 약속은 이 절과 코드(`module1_preprocessing/cleaning.py`의 `COLUMN_MAP` · `FEATURE_COLS`, `Recipe.to_dict()`)가 기준이다. 아래 표의 "지금 대체"는 실제 모델 · 정제본을 연결하기 전의 기록이다.

### 4.1 받는 것

| 출처 | 가정 | 지금 대체 |
|---|---|---|
| P3 `RecoveryModel.predict(X) -> ndarray (n, 2)` | 여러 행 입력, 열 순서 `[ni, co]` (저장소 뼈대 기준) | `MockAnalyticPredictor`, `ProxyRFPredictor` |
| P3 불확실성 | 있으면 사용, 없으면 σ = 0 | 가짜 모델이 σ 반환 |
| P3 out-of-fold 예측 | 백테스트용 (없으면 백테스트는 리허설로만) | 임시 RF의 OOF |
| P2 `add_features(df) -> df` | 순수 함수, 결정 변수만 바꿔 다시 넣어도 동작 | `identity_features` |
| P1 정제 데이터 | `data/processed/` | `analysis/`의 최소 정리본 |

내부에서는 모든 예측기를 아래 형태로 맞춘다 (`SklearnPairAdapter` 등 어댑터 사용).

```python
class Predictor(Protocol):
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """같은 행 수·같은 index. 컬럼: ni_pred, co_pred, ni_std, co_std"""
```

### 4.2 주는 것 — `recommend()`

```python
recommend(feed: dict, target: dict | None = None, algo: str = "grid") -> Recipe
Recipe.to_dict() -> dict      # 아래 JSON
```

- `feed` 필수 키: `ni_pct, co_pct, li_pct, mn_pct, cu_pct, fe_pct, al_pct, feed_kg` / 선택: `batch_id`, `grade`, `imputed`
- `imputed` 는 실측값이 아닌(정제 단계에서 등급 중앙값으로 채운) 성분 열 이름 목록이다. 정제본에서 원료를 읽는 `feed_from_row()` 가 `imputed_<열>` 플래그를 보고 채운다. 있으면 결과에 "성분 …" 경고가 붙고, 추천 계산에는 쓰지 않는다 (2026-12-04).
- 필수 키가 없거나 NaN이면 `InputError`를 던진다 (API에서는 422로 매핑). 원료 결측은 대치하지 않는다.
- `target` 은 0 ~ 100 의 숫자여야 한다. NaN · 범위 밖 · 문자열이면 `InputError` 다 (2026-12-04 — NaN 목표는 제약을 조용히 꺼서 달성 불가 원료가 `ok` 로 나왔다). 일괄 실행(`recommend_all` · `--all`)은 배치마다 건너뛰지 않고 시작하기 전에 멈춘다.

조건을 직접 넣어 회수율만 예측하는 함수도 있다 (2026-12-04 — 명세 #8 "회수율을 예측", API `POST /predict`).

```python
predict_at(feed: dict, process: dict) -> dict     # process: acid_l, temp_c, time_hr
# → { batch_id, process, prediction: {ni: {mean, low, high}, co: {…}}, in_training_range, warnings, meta }
```

- 조건을 고르지 않고 넣은 그대로 예측한다. 목표 판정과 원가는 없다.
- 예측기와 구간(μ ± 1.645σ)은 `recommend()` 와 같다. `recommend()` 가 준 `recipe` 를 그대로 넣으면 그 결과의 `prediction` 과 같은 값이 나온다.
- 탐색 범위 밖 조건도 예측한다. 예측 모델 학습 범위 밖이면 `in_training_range` 가 `false` 이고 `warnings` 에 4.3절과 같은 문구가 붙는다. 공정 값이 0 이하이거나 숫자가 아니면 `InputError` 다.

### 4.3 출력 JSON

```json
{
  "schema_version": "1.1",
  "status": "ok",
  "batch_id": "BP-2025-0412",
  "target": { "ni_recovery_pct": 95.0, "co_recovery_pct": 90.0 },
  "recipe": { "acid_l": 820, "temp_c": 85, "time_hr": 4.5, "acid_per_feed": 5.5 },
  "prediction": {
    "ni": { "mean": 95.8, "low": 94.1, "high": 97.2 },
    "co": { "mean": 91.3, "low": 89.0, "high": 93.1 }
  },
  "shortfall": null,
  "confidence": "medium",
  "similar_batches": 7,
  "domain_distance": 0.84,
  "message": "목표 달성 가능",
  "warnings": ["온도 95 ℃는 예측 모델 학습 범위(40.74 ~ 94.66 ℃) 밖 — 검증 실험 권장"],
  "economics": { "objective": "profit_max", "total_cost": 216080, "…": "아래 설명" },
  "meta": {
    "objective": "profit_max", "algorithm": "grid", "n_evals": 93240, "elapsed_ms": 820,
    "model_version": "mock_analytic", "config_hash": "…", "generated_at": "…"
  }
}
```

| `status` | 뜻 | `recipe` / `prediction` | `shortfall` |
|---|---|---|---|
| `ok` | 목표 달성 조건 있음 | 추천 조건 | `null` |
| `infeasible` | 적용 범위 안에서 목표 달성 불가 | **가장 근접한 조건** | `{ "ni": 2.6, "co": 1.9 }` (%p) |
| `out_of_domain` | 원료 자체가 학습 범위 밖 | `null` | `null` |

(수치는 형식 예시다.)

**`warnings` (schema 1.1, 2026-11-30 추가).** 문자열 목록이고 없으면 `[]`. 첫 단어로 종류를 가른다.

| 첫 단어 | 뜻 | 예 | `confidence` |
|---|---|---|---|
| `황산` · `온도` · `시간` | 추천한 공정 조건이 예측 모델(Module 2) 학습 범위(변수별 1~99 백분위) 밖 | `황산 1500 L는 예측 모델 학습 범위(421.44 ~ 1487.12 L) 밖 — 검증 실험 권장` | 한 단계 내림 |
| `원료` | 원료 성분 · 투입량이 학습 범위 밖 (고를 수 없는 값) | `원료 투입량 80.3 kg는 예측 모델 학습 범위(80.63 ~ 198.6 kg) 밖 — 예측 신뢰도 낮음` | 한 단계 내림 |
| `원가` | 배치 원가가 기준(`economics.cost_warning_krw_per_batch`) 초과. `status = ok`일 때만 (2026-12-01 추가) | `원가 ₩256,027 — 기준 ₩250,000 초과` | 그대로 |
| `성분` | 원료 성분이 실측값이 아니라 정제 단계에서 등급 중앙값으로 채운 값 (2026-12-04 추가). 추천은 바꾸지 않는다 | `성분 Ni 함량 24.27%는 실측값이 아닌 등급 중앙값(결측 대치) — 성분 분석 후 재확인 권장` | 그대로 |

공정 조건 경고는 기본(`model_range.mode: prefer`)에서는 범위 안에 목표를 지키는 조건이 하나도 없을 때만 나온다. `flag`는 범위를 보지 않고 고른 뒤 경고만 붙이고(2026-11-30 ~ 12-01 기본), `exclude`는 범위 밖 조건을 후보에서 아예 뺀다.
원가 경고는 기본(이익 최대)에서는 금액만 적는다. 원가 최소 기준(`cost_min`)일 때만 뒤에 괄호가 붙는다 — 범위 안에서 고른 해는 "(학습 범위 안에서 목표를 지키는 최소 원가)", 범위 밖으로 물러난 해는 "(목표를 지키는 최소 원가)". 기존 키는 1.0과 같다.
성분 경고는 정제본에서 읽은 원료(`--batch-id` · `--all` · 데모 화면 · API `/recommend/{batch_id}`)에 붙는다. 직접 넣은 원료에는 `imputed` 키를 주지 않는 한 붙지 않는다. 원가 경고처럼 알림이라 신뢰도 · 화면 상태 · 3D 공정 시연을 바꾸지 않는다. 420건 중 169건, 추천이 나온 39건 중 13건이 해당한다.

**`meta.fallback` (2026-12-04 추가).** 전체 격자가 아닌 알고리즘이 조건을 찾지 못해 전체 격자로 다시 확인했을 때만 생긴다 — `{ "from": "random", "to": "grid", "reason": "no_feasible_found", "n_evals": 300 }`. 이때 `meta.algorithm` 은 실제로 답을 낸 `grid`, `meta.n_evals` 는 두 탐색의 합이다. 기본(`grid`)에서는 생기지 않는다.

**`economics` (schema 1.1, 2026-11-30 추가).** `config.yaml` `economics.enabled: true`(기본, 2026-12-01 부터)일 때 값이 있고, 꺼 두면 `null`. `out_of_domain`이면 항상 `null`.
배치 1회 원가(원) · 항목별 내역(황산 · 중화 · 가열 · 교반 보온 · 증발 배기 · 반응조 시간 · 탄소) · 회수 금속 가치 · 차이 · 원료 1 t당 환산 · 단가 가정(황산: 영풍 자체 생산 → 기회비용 $113/t 기준)을 담는다.
`economics.objective`가 `profit_max`(기본)면 목표를 지키며 이익 최대, `cost_min`이면 원가 최소, `acid_proxy`면 종전(황산 L) 방식이다. 설계 · 단가 근거: [COST_BASED_OPTIMIZATION.md](COST_BASED_OPTIMIZATION.md).

---

## 5. 디렉터리 구성

```
module3_optimization/
├── README.md            이 문서
├── config.yaml          목표 · 범위 · 현장 단위 · z값 · 적용 범위 · 신뢰도 · predictor 종류
├── config.py            설정 로드 · config_hash
├── problem.py           Problem (evaluate: 배치 입력), Recipe
├── predictors.py        Predictor Protocol, MockAnalytic, ProxyRF, 어댑터
├── constraints.py       박스 · 비율 · 목표 · 확률 · (만족, 위반량)
├── domain.py            DomainChecker (kNN 거리, 유사 배치 수)
├── economics.py         원가 7항목 · 금속 가치 · 이익 (단가는 config.yaml economics)
├── optimizers/
│   ├── __init__.py      알고리즘 레지스트리 (grid · grid_coarse · random · bayes · ga)
│   ├── base.py          Optimizer Protocol, OptResult(history, best, n_evals, elapsed_s, algorithm, exhaustive), 탐색형 공통 점수
│   ├── grid.py          현장 단위 격자 전수 탐색 (기본)
│   ├── random_search.py 무작위 탐색
│   ├── bayesian.py      Optuna TPE
│   └── genetic.py       pymoo GA
├── multi_objective.py   파레토 프론티어 (전수 계산 · NSGA-II) · 무릎점 · Ni–Co 상충 확인, CLI
├── recommend.py         원료 → 최적화 → 재검증 → 신뢰도 → Recipe, CLI (--jobs 로 일괄 병렬)
├── optimize.py          recommend() 재노출 (기존 뼈대 진입점 유지)
├── report.py            텍스트 카드 · JSON · CSV
├── visualize.py         근거 그림 9종 (적용 범위 · 등고선 · 민감도 · 경향 · 등급 · 백테스트 · 합계 · 알고리즘 · 파레토)
├── compare.py           알고리즘 비교 실험, CLI
├── analysis/
│   ├── evidence.py      현장 적용성 근거 표 · 그림 (5-1 ~ 5-7, 7-1, 7-2) → docs/figures/p4_*
│   ├── load_raw.py      원본 최소 정리 (중복 · 등급 · 센티널만) — 초기 설계 근거용
│   ├── facts.py         설계 근거 10개 질문 요약
│   └── calibrate_mock.py 가짜 모델 상수 보정
└── tests/               13개 파일. 모델 파일이 없어도 도는 단위 테스트 + 실제 모델 통합 테스트 + API 통합 테스트
```

---

## 6. 로드맵

### 1단계 — 기반

- [x] `analysis/`: 원본 최소 정리 (중복 · 등급 · 센티널만, 대치 없음)
- [x] `acid_per_feed` 분포와 1~99 백분위 → 비율 제약 값
- [x] 목표 달성 6건 상세표 (등급 · 비율 · 온도 · 시간의 위치)
- [x] 결정 변수 공간의 빈 영역 확인
- [x] `config.yaml`, `problem.py`(`Problem`, `Recipe`), `predictors.py`(Protocol)
- [x] `MockAnalyticPredictor` — 상수를 실제 데이터 수준에 맞춰 **목표 달성 영역이 좁게나마 존재**하도록 보정
      (평균 기준 / 하한 기준 두 경우 모두 영역이 사라지지 않는지 확인)
- [x] `evaluate()`가 1행과 N행에서 같은 결과를 내는지 테스트

### 2단계 — 필수 산출물 완성

- [x] `constraints.py` + 경계값 단위 테스트
- [x] `optimizers/grid.py` (현장 단위 격자, 배치 예측 1회)
- [x] 정답 검증: 해석 모델에서 (T, t)마다 이분 탐색으로 최소 황산량 → Grid 결과와 일치
- [x] `recommend.py`: out_of_domain → 최적화 → infeasible 대체 → 신뢰도 → Recipe
- [x] `report.py`: 텍스트 카드 · JSON · CSV · 달성 불가 안내
- [x] CLI: `--feed`, `--batch-id`, `--all --out`

> 여기까지가 필수 산출물 3종(목표·제약 설정 / 알고리즘 / 결과 출력)이다.

### 3단계 — 외삽 방지

- [x] `ProxyRFPredictor` (결측 없는 행만, 트리별 std, `artifacts/`에만 저장) — 실제 모델이 연결된 뒤로는 쓰지 않는다
- [x] `domain.py` 구현 (kNN, process / feed 두 판정기)
- [x] `domain.py`: 거리 계산 컬럼 · 백분위 결정 → 공정 판정은 결정 변수 3축 · 85 백분위, 원료 판정은 99 백분위
- [x] 필터 on/off 비교 그림 — 끄면 추천 71건 중 34건이 과거 데이터 밖 (`p4_01_filter_distance.png`, 근거 5-1)
- [ ] 임시 RF로 동점 수백 개 상황 점검 — 하지 않았다. 최종 모델이 Ridge(연속 예측)라 동점이 드물다

### 4단계 — 실제 모델 연결 (P3 모델 도착 시)

- [x] `config.yaml`의 `predictor.type: real`, 어댑터 연결 (`RecoveryModelAdapter`)
- [ ] `feature_fn = add_features`로 교체 — 하지 않았다. 최종 모델의 파생 변수(`arrhenius`)는 Module 2 모델 안에서 계산하므로 `features.type: identity` 그대로 둔다
- [x] `DomainChecker`를 정제 데이터로 다시 학습 (`domain.source: processed`)
- [x] 테스트 전체 재실행. 신뢰도 임계값(5건 · 2건)은 그대로 두고 등급별 실제 오차로 검증했다 (근거 5-6 (5))
- [ ] 7:3 혼합 원료 시나리오 데모 — 하지 않았다

### 5단계 — 고급 기법 · 보너스

- [x] `random_search.py`, `bayesian.py`, `genetic.py`
- [x] `compare.py`: 원료(Grid 로 추천이 나오는 39건 + 달성 불가 5건) × 알고리즘 × 평가 횟수 2가지 × seed 5개
      → 해를 찾은 비율 · 최적 비율 · 정답 대비 비용 차 · 호출 수 · 시간 · seed 간 편차
- [x] `multi_objective.py`: 전수 프론티어 · NSGA-II · 무릎점 · 단일목적 해와의 일관성
- [x] 원료 고정 시 Ni–Co 예측 표면 상충 여부 — 그림 대신 수치로 확인 (상관 +0.993, `ni_co_tradeoff`)

### 6단계 — 검증 · 시각화 · 문서

결과는 모두 [`docs/figures/p4_evidence.md`](../docs/figures/p4_evidence.md) 와 `p4_01 ~ 09` 그림에 있다 (`python -m module3_optimization.analysis.evidence`).

- [x] 등고선(황산 × 온도, 시간 고정) + 목표 경계 + 적용 범위 + 추천점 + 과거 배치 점 (`p4_02`)
- [x] 민감도: 목표 93 / 88 → 97 / 92 변화에 따른 추천 건수 · 원가 (`p4_03`)
- [x] 경향성: 불순물이 많을수록 시간 · 원료 1 kg당 황산 · 원가가 는다 (`p4_04`)
- [x] 등급별 목표 달성 가능 배치 비율 — A 26.4% · B 0% · C 0% (`p4_05`)
- [x] 백테스트: 목표 달성 6건 원료에 추천 → 실제 레시피와 비교. OOF 예측 대신 **그 배치를 뺀 데이터로 모델 · 판정기를 다시 만들었다** (`p4_06`)
- [x] 보고서 Module 3 섹션 — [`REPORT.md`](../REPORT.md) 5장

---

## 7. 분석 결과 요약 (원본, 2026-10-11)

`python -m module3_optimization.analysis.facts` — 원본 최소 정리본 420행 기준. P1 정제 데이터가 오면 다시 확인한다.

| 항목 | 결과 | 설계 반영 |
|---|---|---|
| 원료 1kg당 황산 1~99 백분위 | 2.35 ~ 16.16 L/kg | `ratio_constraints` |
| 목표 동시 달성 | 6건 (A급 5, B급 1). 상위 20% 안에 든 비율: 산 비율 5/6, 온도 4/5 (1건 결측), 시간 3/6 | 성공 영역 = 고산 · 고온 · 저불순물, 시간은 영향이 상대적으로 약함 |
| 단독 달성 | Ni ≥ 95: 22건, Co ≥ 90: 9건 | **Co가 병목** |
| 등급별 최대 | A: Ni 97.8 / Co 93.6, B: 98.8 / 91.2, C: 91.0 / 83.2 | C급은 사실상 달성 불가 → 블렌딩 안내 |
| Ni–Co 상관 | r = 0.916 | 다목적 = (안전 마진, 황산량) |
| 회수율 상관 | 산 비율 +0.50, 온도 +0.50, 시간 +0.38, 불순물 −0.48 (Ni 기준) | 가짜 모델 구조 |
| 결정 변수 간 상관 | 모두 |r| < 0.1 — 박스 전체에 고르게 분포 | 아래 "적용 범위" 참고 |

**가짜 모델 보정.** 처음 쓴 곱셈형(아레니우스 × 포화) 모델은 Ni 최대치가 91.7%에 묶이고 RMSE 4.3%p였다.
선형 잔차가 변수마다 가운데 +, 양 끝 −인 오목한 패턴이라 가산형 포화 모델로 바꿨고 RMSE Ni 1.62 / Co 1.84%p (선형 2.1)가 됐다.
확률 제약을 켜면 불순물 합 ≲ 4%(A급 수준)만 달성 가능하고 Co가 병목이 되어 원본 경향과 맞는다.

**일괄 실행 (가짜 모델, 개발·검증용 수치).** 원료 결측이 없는 251건 중 ok 50 (A 49, B 1) / infeasible 201, 결측으로 169건 건너뜀. 약 0.5초/건.

**발견한 설계 이슈** (결정 필요)

1. **추천이 항상 95 ℃ · 8 시간으로 간다.** 비용이 황산량뿐이라 온도 · 시간은 공짜이기 때문이다. 실제 모델에서도 같은 일이 생긴다. → `cost.weights`에 온도 · 시간 가중치를 주거나, 멘토에게 에너지 · 처리량 비용 정보를 요청.
2. **kNN 적용 범위 필터가 공정 조건을 거의 거르지 않는다.** 성공 배치 원료 기준 격자의 99%(결정 변수 + feed_kg만 써도 93%)가 범위 안이다. 공정 변수가 박스 전체에 고르게 실험돼 있어서 "데이터가 없는 공정 조건"이 거의 없다. 이 데이터에서 외삽 위험의 본질은 공정 공간이 아니라 **목표 영역(출력)에 사례가 6건뿐**이라는 점이다. → 실질적 안전장치는 확률 제약(σ)과 P3의 목표 영역 오차이고, kNN 필터는 원료 이상치(out_of_domain) 판정에 주로 의미가 있다.
3. **원료 결측 169건.** 결측은 거절하므로 P1 대치 결과가 와야 전체 배치에 추천할 수 있다.
4. **학습 배치로 추천하면 자기 자신이 이웃에 포함된다.** `--batch-id` · `--all`은 학습 데이터에 들어 있는 배치를 다시 넣으므로, 적용 범위 거리가 작게 나오고 `similar_batches`에 자기 자신이 1건 들어간다 (일괄 실행에서 out_of_domain 0건인 것도 이 영향이 있다). 새 원료에는 해당 없음. 백테스트(6단계) 때는 그 배치를 빼고 판정기를 학습해야 한다.

## 8. 검증 기준

| 검증 | 통과 기준 |
|---|---|
| 제약 위반 | 모든 추천에서 0건 |
| 반올림 재검증 (Optuna 결과) | 재예측 후에도 목표 만족 100% |
| 정답 검증 (해석 모델) | Grid 결과가 이분 탐색 정답과 격자 간격 이내 |
| 알고리즘 일관성 | Grid · Optuna · GA 최적 비용 차이 작음 |
| 파레토 일관성 | 마진 = 0 지점이 단일목적 해와 일치 |
| 달성 불가 | Ni ≥ 100 처럼 닿을 수 없는 목표에서 `infeasible` (100 을 넘는 목표는 입력 오류) |
| 범위 밖 원료 | 극단 성분에서 `out_of_domain` |
| 결정성 | 같은 seed → 같은 결과 |

---

## 9. 결정 기록

| 날짜 | 결정 | 이유 | 상태 |
|---|---|---|---|
| 2026-10-10 | 결정 변수 3개 (황산 · 온도 · 시간) | 명세 문장 간 불일치를 모두 충족 | 멘토 확인 전 |
| 2026-10-10 | `feed_kg`는 주어진 값 | 설비 용량으로 정해지는 배치 크기 | 멘토 확인 전 |
| 2026-10-10 | 목표 제약 + 황산 최소화, 달성 불가 시 사전식 | 시나리오 부합, λ 제거 | 확정 |
| 2026-10-10 | z = 1.28 (판정) / 1.645 (표시) 분리 | 단측 90%와 양측 90% 구간은 다른 양 | 확정 |
| 2026-10-10 | Grid를 현장 단위로 생성 | 9.3만 점도 빠르고 반올림 단계 제거 | 확정 |
| 2026-10-10 | 다목적 = (안전 마진, 황산량) | Ni–Co r = 0.916 | 예측 표면 확인 후 확정 |
| 2026-10-10 | 원료 입력 결측은 거절 | 대치는 P1 영역, 추천 근거 왜곡 방지 | 팀 합의 전 |
| 2026-10-11 | 비율 제약 2.35 ~ 16.16 L/kg | 원본 1~99 백분위 | P1 정제 후 재계산 |
| 2026-10-11 | 가짜 모델을 가산형 포화 모델로 교체 | 곱셈형은 RMSE 4.3, 가산형 1.6~1.8 | 확정 |
| 2026-10-11 | 신뢰도에서 목표 여유 기준 제거 | 비용 최소해는 항상 경계 위 | 실제 σ 보고 재조정 |
| 2026-10-11 | 적용 범위 기본 컬럼 = 결정 변수 + 원료 | 대안(결정 변수 + feed_kg)도 거르는 비율 7%에 그침 | 7장 이슈 2 참고 |
| 2026-11-16 | 탐색 온도 상한 95 ℃ 확정 | 멘토: 95 ℃는 유해가스가 나오기 전 온도, 더 올리면 설비 교체 비용이 커 이득이 적다 | 확정 (멘토) |
| 2026-11-16 | 목표 함수에 시약 · 온도 · 시간 비용을 모두 반영 | 멘토: 회사 입장에서 셋 다 비용. 단가는 공개 자료 + 설비 규모 가정으로 추정, 온도 비용은 비선형일 수 있음 | **구현** (2026-11-30) — `economics` 블록 ([COST_BASED_OPTIMIZATION.md](COST_BASED_OPTIMIZATION.md)). 2026-12-01 부터 기본 켬 (아래) |
| 2026-11-18 | Grid 선택 근거에서 "트리 모델 = 기울기 0" 제거 | P3 최종 모델이 Ridge. 나머지 근거(전수 탐색 · 현장 단위 · 불연속 제약 · 모델 독립성)로 Grid 유지 | 확정 |
| 2026-11-30 | 학습 범위(99 백분위) 경계 조건은 제외하지 않고 "검증 실험 권장"으로 표시 + 신뢰도 하향 | 95 ℃ 상한 확정(멘토), 외삽 폭이 0.1 ℃ · 0.02 hr 수준, 단가 반영 시 95 ℃ 쏠림 감소 예상 | **구현** — `model_range.mode: flag`, `exclude` 전환 가능, 출력 schema 1.1 `warnings` ([DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) 1단계). 2026-12-01 부터 기본은 `prefer` (아래) |
| 2026-12-01 | 추천 기준을 황산 최소 → 원가 최소로 (같은 날 아래 "이익 최대"로 정정) | 팀 결정. 회사 입장에서 황산 · 온도 · 시간이 모두 비용이다(멘토 2026-11-16). 추천 가능한 39건에서 황산 최소 대비 원가 평균 −3.8% | **구현** — `economics.enabled: true` 기본. 단위 테스트 기준 설정은 정답을 아는 황산 최소로 고정 (`tests/conftest.py`) |
| 2026-12-01 | 추천 기준 기본값을 원가 최소 → **이익 최대**로 정정 | 팀 결정. 목표를 지키는 조건 중 (회수 금속 가치 − 원가)가 가장 큰 것을 고른다. 원가 최소 대비 39건 중 21건의 레시피가 조금 달라지고(황산 +0 ~ 60 L, 온도 −0 ~ 6 ℃, 시간 같음) 가치 − 원가 평균 +0.06% · 원가 평균 +0.24%, 신뢰도 `high` 9 → 6건. 금속 시세 가정(Ni $15,745/t · Co $44,000/t · 지급률 0.80)에 따라 추천이 달라진다 | **구현** — `economics.objective: profit_max` 기본. 공정 조건 경고 2건 · 원가 경고 4건 · 3D 실행 37건은 원가 최소와 같은 배치 |
| 2026-12-01 | 목표를 지키는 후보 중 **학습 범위 안 조건을 먼저** 추천 (`prefer`) | 팀 결정: 비용이 조금 더 들어도 범위 안 레시피를 준다. 원가 최소에서 범위 밖이던 13건 중 11건은 원가 +0.1 ~ 1.6%로 범위 안 레시피가 있다. 95 ℃ 상한(멘토)은 그대로 — 범위 안에 없으면 범위 밖 조건을 경고와 함께 낸다(2건) | **구현** — `model_range.mode: prefer` 기본, `Problem.rank_keys` |
| 2026-12-01 | 배치 원가가 기준을 넘으면 경고 (추천은 유지) | 팀 결정: 목표를 지키려면 기준보다 많이 든다는 것을 알린다 (원가 최소 기준이면 "최소 원가인데도"라는 문구가 붙는다). 기준은 1 t당이 아니라 **배치당** — 같은 성분에서 원료가 62% 늘어도 원가는 20%만 늘어, 1 t당으로 나누면 작은 배치만 걸린다. ₩250,000은 임의로 정한 값(39건 중 4건, 모두 7시간 레시피) | **구현** — `economics.cost_warning_krw_per_batch: 250000`, `warnings`에 "원가 …" 문구 |
| 2026-12-04 | σ 를 필요한 후보에만 계산 (추천 1건 1.2초 → 0.3초) | 420건을 설정을 바꿔 여러 번 돌려야 하는데 1회에 약 9분이 걸렸다. 시간의 3분의 2가 σ 계산이었다 | **구현** — `Problem._evaluate_lazy`. 설정 11가지 × 420건의 추천이 개선 전과 같은 것을 확인 ([3.8](#38-실행-속도)) |
| 2026-12-04 | Grid 를 기본 알고리즘으로 유지 | 비교 실험에서 Grid 가 정답을 보장했고, 해를 놓치지 않는 알고리즘 가운데 가장 빨랐다 (0.31초 — 무작위 탐색은 0.12 ~ 0.14초로 더 빠르지만 해를 놓친다). 베이지안 · 유전 알고리즘은 1,000회 평가로 최적 해를 69.7% · 65.6% 만 찾았다 | 확정 — 탐색형은 `--algo` 로 쓸 수 있게 남김 ([3.6](#36-알고리즘)) |
| 2026-12-04 | 알고리즘 비교의 seed 를 원료마다 다르게 | 모든 원료에 같은 seed 를 주면 같은 격자 점을 뽑아 결과가 원료끼리 함께 움직였고, 무작위 탐색이 해를 찾은 비율이 이론값과 어긋났다. 고친 뒤에는 53.8% · 77.4% 로 이론값(55.5% · 77.2%)과 맞는다 | **구현** — `compare.run_seed` |
| 2026-12-04 | 확률 제약 z = 1.28 유지 | 백테스트에서 실제 성공 레시피 5건을 모두 "미달"로 판정하고 추천이 실제보다 8 ~ 13% 비쌌다. 실패를 피하는 쪽이 설계 의도이므로 그대로 두고, 보수적이라는 점을 보고서에 밝힌다 (P1 결정) | 확정 ([REPORT.md 5.5](../REPORT.md)) |
| 2026-12-04 | 다목적 목표 쌍을 (원가, 안전 여유)로. 파레토는 데모에 넣지 않음 | 원가 모드가 기본이 돼 황산량 대신 원가를 쓴다. 안전 여유는 μ 가 아니라 판정값(μ − 1.28σ) 기준 — 단일 목적 추천의 제약과 같은 값이라 여유 0 인 끝이 원가 최소 추천과 일치한다. 파레토는 데모 화면에 넣지 않고 분석 결과로 둔다 (P1 결정) | **구현** — `multi_objective.py` ([3.7](#37-다목적-보너스)) |
| 2026-12-04 | 백테스트는 OOF 예측 대신 그 배치를 뺀 재학습으로 | 적용 범위 판정기도 그 배치를 빼고 다시 만들어야 "자기 자신이 이웃"인 문제가 없다 | **구현** — `analysis/evidence.py` `refit` |
| 2026-12-04 | 탐색형이 조건을 찾지 못하면 전체 격자로 다시 확인 | 격자의 일부만 보는 알고리즘은 못 찾은 것과 없는 것을 구별하지 못해, 추천이 나오는 원료에 "달성 불가"라고 답했다 (BP-2025-0033, `--algo random` — 외부 리뷰) | **구현** — `OptResult.exhaustive`, `meta.fallback` ([3.6](#36-알고리즘)) |
| 2026-12-04 | 목표값은 0 ~ 100 의 숫자만 받는다 | NaN 목표가 제약을 조용히 꺼서 달성 불가 원료가 `ok` 로 나왔다 (외부 리뷰) | **구현** — `problem.validate_target` |
| 2026-12-04 | 채운 성분값으로 추천하면 "성분 …" 경고. 신뢰도는 그대로 | 정제본의 성분 결측은 등급 중앙값인데, 아무 표시 없이 신뢰도 높음까지 나왔다 (BP-2025-0239 — 외부 리뷰). 신뢰도 등급은 내리지 않는다 (P1 결정 — 기존 신뢰도 집계 유지) | **구현** — `recommend.imputed_warnings` (4.3절) |
| 2026-12-04 | 조건을 직접 넣는 예측 `predict_at()` 과 API `POST /predict` 추가 | 명세 #8 이 "회수율을 예측하고 최적 레시피를 추천"인데 API 로는 추천만 나가 있었다. 예측을 따로 부를 수 있게 했다. 전용 화면은 만들지 않았다 (API 문서 페이지로 시연) | **구현** ([4.2](#42-주는-것--recommend)) |

---

## 10. 실행 방법

Module 1 정제본(`data/processed/batches.csv`)과 Module 2 모델(`artifacts/recovery_model.joblib`)이 있어야 한다 — `--batch-id` · `--all` · 적용 범위 판정기가 정제본을, 예측기가 모델을 읽는다. 없으면 `python -m module1_preprocessing.cleaning`, `python -m module2_prediction.train` 을 먼저 돌린다. 저장소 루트에서 실행한다.

```bash
python -m module3_optimization.recommend --batch-id BP-2025-0048          # 레시피 카드
python -m module3_optimization.recommend --batch-id BP-2025-0048 --json   # P5용 JSON
python -m module3_optimization.recommend --feed feed.json --ni-min 95 --co-min 90
python -m module3_optimization.recommend --all --jobs 8 --out artifacts/recipes.csv   # 420건, 약 20초
python -m module3_optimization.recommend --batch-id BP-2025-0048 --no-domain   # 필터 끄고 비교
python -m module3_optimization.recommend --batch-id BP-2025-0048 --algo bayes  # 탐색형 (random · bayes · ga)
python -m module3_optimization.compare --jobs 8                                # 알고리즘 비교 → artifacts/m3_compare/
python -m module3_optimization.multi_objective --batch-id BP-2025-0048 --method both   # 파레토 (전수 + NSGA-II)
python -m module3_optimization.analysis.evidence --jobs 8                      # 근거 표 · 그림 → docs/figures/p4_*
python -m module3_optimization.analysis.evidence --only filters,contour        # 일부 항목만
python -m module3_optimization.analysis.facts            # 설계 근거 요약
python -m module3_optimization.analysis.calibrate_mock   # 가짜 모델 보정
pytest module3_optimization/tests                        # 모델 파일이 없으면 통합 테스트만 건너뛴다
```

- `evidence` 의 알고리즘 비교 절은 `artifacts/m3_compare/` 를 읽는다 — `compare` 를 먼저 돌린다.
- `evidence` 는 420건 결과를 `artifacts/m3_evidence/` 에 저장해 두고 다음 실행 때 다시 쓴다. 다시 계산하려면 `--refresh`.

`feed.json` 예: `{"ni_pct": 24, "co_pct": 11, "li_pct": 4, "mn_pct": 8, "cu_pct": 0.5, "fe_pct": 0.5, "al_pct": 0.6, "feed_kg": 110}`

필요 패키지: 추천은 `requirements-runtime.txt` 로 충분하다 (pandas · numpy · scikit-learn · PyYAML 등). `--algo bayes` · `--algo ga` · `compare` · NSGA-II 는 `requirements.txt` 의 optuna · pymoo 가 있어야 한다. pytest 는 따로 설치한다.
