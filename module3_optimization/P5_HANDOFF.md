# Module 3 출력 변경 안내 — P5 전달용

> **보내는 사람: P4 (Module 3)** · **받는 사람: P5 (Module 4 디지털 트윈 · API · 데모 앱)**
> 작성 2026-11-30 · 기준 브랜치 `fix/p4-input-validation-and-tests`
> Module 3 결과 JSON이 **schema 1.0 → 1.1**로 바뀌었습니다. 기존 키는 이름 · 의미가 그대로이고, 키 두 개(`warnings`, `economics`)와 `meta.objective`가 **추가**됐습니다.
> **2026-12-01 수정 (P1):** 화면 파일을 실제 데모 화면 `module4_digital_twin/module4.html`(v5) 기준으로 바로잡았습니다. 처음 문서가 가리킨 `module4/index.html`은 v2 시연본이라 저장소에서 지웠습니다. 요청 1 · 2 · 3은 반영됐습니다 (3장). 3D 화면은 공정 조건 경고가 있으면 공정을 대기하고, 원료 경고만 있으면 주황 경고를 띄운 채 공정을 돌립니다.
> **2026-12-01 기본 동작 변경 (팀 결정, P1 반영):** ① 추천 기준 기본값이 황산 최소 → **이익 최대**(회수 금속 가치 − 원가 최대, `profit_max`. 같은 날 원가 최소로 먼저 바꿨다가 정정) — 이제 기본 결과에 `economics`가 들어옵니다. ② 목표를 지키는 조건 중 **학습 범위 안 조건을 먼저** 추천합니다(`model_range.mode: prefer`) — 공정 조건 경고가 드물어집니다. ③ 배치 원가가 ₩250,000을 넘으면 `warnings`에 **"원가 …"** 문구가 추가됩니다 — 3D는 이 경고만으로 공정을 멈추지 않고 원가 칸에 표시합니다. JSON 형식(schema 1.1)은 그대로입니다. 아래 본문은 이 기준으로 고쳤고, 5장 예시 JSON은 2026-11-30에 뽑은 그대로입니다.

---

## 0. 요약

| 항목 | 내용 |
|---|---|
| 바뀐 것 | `schema_version` `"1.0"` → `"1.1"`, 새 키 `warnings` · `economics` · `meta.objective` |
| 기존 화면 영향 | **깨지지 않습니다.** 기존 키는 같고, 3D 화면 `module4_digital_twin/module4.html`(v5)은 `1.x`를 그대로 읽습니다 |
| 기본 화면의 원가 | 2026-12-01 부터 이익 최대가 기본이라 **기본 결과에 원가 내역이 보입니다**. 데모 앱에서 추천 기준을 "황산 최소"로 고르면 `economics: null`이라 안 보입니다 (정상) |
| 요청 | **필수 1건**(버전 검사 `1.x` 허용) ✅, **권장 2건**(`warnings` ✅ · `economics` 표시 ✅), 선택 1건 (3장) |
| 예시 JSON | 실제 모델 출력 5종 (5장) |

---

## 1. Module 3에 추가된 설정 (`module3_optimization/config.yaml`)

| 설정 | 선택지 | 기본값 | 하는 일 |
|---|---|---|---|
| `model_range.mode` | `prefer` / `flag` / `exclude` | **`prefer`** (2026-12-01 부터, 그 전 `flag`) | 추천 조건(황산 · 온도 · 시간)과 예측 모델 학습 범위(변수별 1~99 백분위)의 관계. `prefer` = 목표를 지키는 조건 중 **범위 안 조건을 먼저** 고르고, 없을 때만 범위 밖 조건을 경고 + 신뢰도 한 단계 하향과 함께 냄. `flag` = 범위를 보지 않고 고른 뒤 경고만. `exclude` = 범위 밖 조건을 후보에서 뺌 |
| `economics.objective` | `acid_proxy` / `cost_min` / `profit_max` | **`profit_max`** (`economics.enabled: true`, 2026-12-01 부터. 그 전에는 꺼짐) | 목표를 지키는 조건 중 무엇을 고를지. 황산 L 최소(종전) / 실제 원가(원) 최소 / 금속 가치 − 원가 최대. 켜져 있으면 결과에 원가 내역이 담김 |
| `economics.cost_warning_krw_per_batch` | 숫자 / `null` | **`250000`** (2026-12-01 추가) | 추천 레시피의 배치 원가가 이 값을 넘으면 `warnings`에 "원가 … 기준 … 초과" 문구를 붙임. 추천은 그대로. `null`이면 붙이지 않음 |

**지금 기본값으로 P5가 받는 변화**

- `schema_version`: `"1.1"`
- `warnings`: 경고 문구가 들어올 수 있음 — 원료가 학습 범위 밖("예측 신뢰도 낮음"), 범위 안에 목표를 지키는 조건이 없어 범위 밖 조건을 추천("검증 실험 권장"), 배치 원가 기준 초과("원가 …"), 실측이 아닌 성분값("성분 …", 2026-12-04 추가)
- `confidence`: 학습 범위 경고(공정 조건 · 원료)가 있으면 한 단계 내려가 있음. 원가 · 성분 경고로는 내려가지 않음
- `economics`: **원가 내역 객체** (`ok` · `infeasible`에서. 황산 최소로 바꾸면 `null`)
- `meta.objective`: `"profit_max"`
- `meta.interval_z`: `prediction` 의 `low` · `high` 를 만든 z (기본 `1.645`, 2026-12-05 추가). 3D 화면은 이 값으로 "예측 참고 범위 (μ ± zσ)"라고 적습니다

420건을 기본값으로 돌리면 `ok` 39건 중 경고 없음 24건, 원료 경고 12건, 공정 조건 경고 2건(BP-2025-0103 · 0407), 원가 경고 4건입니다 (겹치는 배치 있음). 이와 별도로 "성분 …" 알림이 13건에 붙습니다 (화면 상태와 공정 실행은 그대로). 3D 공정이 도는 배치는 37건입니다 (초록 25 · 주황 12, 대기 2).

---

## 2. 새 키 설명

### 2.1 `warnings` — 문자열 배열 (없으면 `[]`)

추천 조건이 **예측 모델이 학습한 데이터 범위 밖**이거나 **배치 원가가 기준을 넘거나** **원료 성분이 실측값이 아니면** 문구가 들어갑니다. 범위 경고는 상태(`ok` · `infeasible`)와 관계없이 붙을 수 있고, 원가 경고는 `ok`일 때만 붙습니다. **문구의 첫 단어로 종류를 가릅니다** (황산 · 온도 · 시간 / 원료 / 원가 / 성분).

| 종류 | 문구 예 | 뜻 |
|---|---|---|
| 공정 조건 | `"온도 95 ℃는 예측 모델 학습 범위(40.74 ~ 94.66 ℃) 밖 — 검증 실험 권장"` | 추천 조건(황산 · 온도 · 시간)이 과거 실험 범위 끝을 넘음 → 현장에서 검증 실험 권장 |
| 원료 | `"원료 Cu 불순물 5%는 예측 모델 학습 범위(0.11 ~ 4.95%) 밖 — 예측 신뢰도 낮음"` | 입력 원료 성분이 과거 범위를 넘음 → 예측을 덜 믿어야 함 |
| 원가 (2026-12-01 추가) | `"원가 ₩256,027 — 기준 ₩250,000 초과"` | 추천 레시피의 배치 원가가 기준(`economics.cost_warning_krw_per_batch`)을 넘음. 데이터 밖 조건이 아니라 "목표를 지키려면 이만큼 든다"는 표시 → 레시피 · 신뢰도 · 공정 실행은 그대로 |
| 성분 (2026-12-04 추가) | `"성분 Ni 함량 24.27%는 실측값이 아닌 등급 중앙값(결측 대치) — 성분 분석 후 재확인 권장"` | 그 배치의 성분 결측을 정제 단계에서 등급 중앙값으로 채웠다는 알림. 데이터 밖 조건이 아님 → 레시피 · 신뢰도 · 공정 실행은 그대로 |

- 공정 조건 · 원료 경고가 하나라도 있으면 `confidence`가 한 단계 내려가 있습니다 (`high → medium → low`). 원가 · 성분 경고로는 내려가지 않습니다. 화면은 `confidence`를 그대로 쓰면 됩니다.
- 원가 경고는 기본(이익 최대)에서는 금액만 적습니다. 원가 최소 기준(`cost_min`)으로 돌릴 때만 뒤에 괄호가 붙습니다. 학습 범위 안에서 고른 레시피는 `(학습 범위 안에서 목표를 지키는 최소 원가)`, 범위 밖으로 물러난 레시피는 `(목표를 지키는 최소 원가)`입니다.
- 3D 화면은 "원가 …" 경고를 `W-COST`로 받아 **원가 칸 맨 위**에 보여 줍니다. 화면 상태(초록 · 주황)와 공정 실행에는 넣지 않습니다 (`module4.html` `isDataWarn()`). 데모 앱도 원가 칸에서 따로 보여 줍니다.
- 3D 화면은 "성분 …" 경고를 `W-IMPUTE`로 받아 **결과 카드 아래 안내문**에 보여 줍니다. 원가 경고와 같이 화면 상태와 공정 실행에는 넣지 않습니다. 데모 앱은 추천 결과 위에 별도 상자로 보여 줍니다. 목표 달성 불가 · 범위 밖 원료 결과에도 이 알림은 들어오고, 두 화면 모두 표시합니다 (2026-12-05).
- **주의:** `module4_digital_twin/module4.html` 안의 `inp.warnings`는 화면이 쓰는 경고 목록(입력 검증 경고 `W-INPUT` + 데이터 밖 조건 경고)입니다. Module 3의 `r.warnings`는 어댑터 `module3V1`이 `m3Warnings`로 받아 `applyWarningRules()`에서 데이터 밖 조건 경고로 옮깁니다.

### 2.2 `economics` — 객체 또는 `null`

원가 모드(`economics.enabled: true`, 2026-12-01 부터 기본)일 때 값이 있습니다. **단위는 원(KRW) / 배치 1회.** `out_of_domain`이면 항상 `null`.

| 키 | 타입 | 내용 | 화면 표시 제안 |
|---|---|---|---|
| `objective` | 문자열 | `acid_proxy` · `cost_min` · `profit_max` | "기준: 원가 최소" 등 |
| `total_cost` | 정수 | 배치 원가 합 | **크게** "예상 원가 ₩235,244" |
| `breakdown` | 객체 | 항목별 원가 (아래 표) | 막대 · 도넛 · 표 |
| `metal_value` | 정수 | 회수 금속 가치 (Ni · Co, 지급률 반영) | "회수 금속 가치 ₩859,115" |
| `profit` | 정수 | `metal_value − total_cost` | "차이 ₩623,871" |
| `per_tonne_feed.total_cost` · `.metal_value` | 정수 | 원료 1 t당 환산 | 작게 |
| `acid_kg` | 실수 | 순수 황산 kg (농도 가정 반영) | 선택 |
| `energy_kwh` | 실수 | 가열 · 보온 · 교반 · 증발 에너지 | 선택 |
| `assumptions` | 객체 | 단가 가정 (아래) | **반드시 함께 표시** (3장 요청 3) |

**`breakdown` 키 → 한글 라벨**

| 키 | 라벨 | 비고 |
|---|---|---|
| `acid` | 황산 | |
| `neutralization` | 중화 | 남은 산 중화 (NaOH) |
| `heating` | 가열 | 실온 → 목표 온도 |
| `holding` | 교반·보온 | 시간 비례 |
| `vapor` | 증발·배기 | 고온에서 가파르게 증가 |
| `reactor_time` | 반응조 시간 | 처리량 기회비용 — **보통 가장 큰 항목** |
| `carbon` | 탄소 | 기본 0 (꺼짐) |

**`assumptions`** — 수치가 **가정 단가**라는 근거

```json
"assumptions": {
  "objective": "cost_min",
  "basis": "가정 단가 (2026-11 공개 자료 + 설비 규모 가정)",
  "acid": {
    "molarity": 2.0,
    "price_usd_per_t": 113,
    "price_basis": "영풍은 황산을 자체 생산 → 기회비용(국내 수출 단가 $113/t) 기준",
    "excess_neutralized": 0.5
  },
  "fx_krw_per_usd": 1340,
  "reactor_hour_krw": 16000
}
```

### 2.3 `meta.objective` — 문자열

어떤 기준으로 레시피를 골랐는지. 기본은 `"profit_max"`(2026-12-01 부터), 원가 모드를 끄면 `"acid_proxy"`.

---

## 3. 요청 사항

| # | 요청 | 위치 | 우선 |
|---|---|---|---|
| 1 | **`schema_version` 검사를 `'1.x'` 허용으로.** 1.1은 키 추가만 있어 그대로 동작합니다 | `module4_digital_twin/module4.html` `isV1()` | **필수** — ✅ v5에 반영됨 |
| 2 | **`warnings` 표시.** 비어 있지 않으면 경고 배지 · 목록으로. 공정 경고("검증 실험 권장")는 현장에 "검증 실험이 필요한 조건"임을 알리는 용도라 눈에 띄게 | `module4.html` 어댑터 `module3V1` · `applyWarningRules()`, `app/streamlit_app.py` | 권장 — ✅ 반영됨 (2026-12-01). 공정 조건 경고가 있으면 3D는 주황 · 공정 대기, 원료 경고만 있으면 주황 · 공정 실행, 원가 경고는 원가 칸에만 표시(상태 · 공정 그대로). 앱은 경고 목록 표시 |
| 3 | **`economics` 표시.** `null`이 아닐 때 배치 원가 · 항목별 내역 · 금속 가치와 차이 · 원료 1 t당 원가. **`assumptions.basis`와 `assumptions.acid.price_basis` 문구를 같이 표시**해 주세요 — 가정 단가라는 점이 화면에 드러나야 합니다 | `module4.html` `econBlock()` · 결과 카드, `app/streamlit_app.py` | 권장 — ✅ 반영됨 (2026-12-01). 데모 앱의 "추천 기준" 선택(황산 최소 / 원가 최소 / 이익 최대)은 `config.yaml` 기본값(원가 최소)에서 시작한다 |
| 4 | (선택) 데모에서 기준을 바꿔 볼 수 있게 API 옵션. 예: `objective=acid_proxy\|cost_min\|profit_max`. Module 3는 `recommend(feed, cfg=...)`에 설정을 덮어써 넘기면 됩니다 (아래 코드) | `api/main.py` `_run()` | 선택 |
| ~~5~~ | ~~API 원료 입력에 `grade` 칸~~ — **불필요.** 원료 등급별 목표 기능을 검토했으나 제외했습니다 (모든 원료에 Ni 95 / Co 90 적용) | — | — |

**요청 4 예시 (Module 3 호출 방법)**

```python
from module3_optimization.config import load_config
from module3_optimization.recommend import recommend

cfg = load_config(overrides={"economics": {"enabled": True, "objective": "cost_min"}})   # 기본은 profit_max
rec = recommend(feed, cfg=cfg, domain=domain, feed_domain=feed_domain)   # 판정기는 기동 시 한 번만 만들기
payload = rec.to_dict()   # schema 1.1
```

**null 처리 규칙 (화면 공통)**

| 상태 | `recipe` · `prediction` | `warnings` | `economics` |
|---|---|---|---|
| `ok` | 있음 | 있을 수 있음 | 원가 모드면 있음 |
| `infeasible` | **가장 근접한 조건** (있을 수 있음, 3D 화면 v5는 무시) | 있을 수 있음 | 원가 모드 + 조건이 있으면 있음 |
| `out_of_domain` | `null` | `[]` | `null` |

---

## 4. 원가가 화면에 보이는 경우 (2026-12-01 반영 후)

| # | 경우 | 원가 표시 |
|---|---|---|
| 1 | 데모 앱에서 추천 기준 "이익 최대"(기본, `config.yaml`) · "원가 최소" | 앱 결과 칸과 3D 결과 카드에 원가 내역 · 단가 가정. 배치 원가가 ₩250,000을 넘으면 원가 칸에 "원가 기준 초과" 경고 |
| 2 | 데모 앱에서 추천 기준 "황산 최소" | 없음 — `economics: null` (정상) |
| 3 | 3D 파일만 열었을 때 | 화면 안 테스트 시나리오(schema 1.0)라 없음. 5장 예시 JSON을 오른쪽 패널 "JSON 불러오기"로 넣으면 보인다 |

---

## 5. 예시 JSON (실제 모델 출력)

실제 Module 2 모델(`ridge|C|F4`)과 Module 3로 2026-11-30에 뽑았습니다. 원료는 테스트용 가상 원료입니다 (실제 배치 아님).
`meta`의 `elapsed_ms` · `config_hash` · `generated_at`은 `"…"`로 가렸습니다.
**원가 수치는 가정 단가로 계산한 개발 중 값**이라 시연 화면에도 "가정"이 드러나게 해 주세요.

> **2026-12-01:** 아래 예시는 그날 설정(범위를 보지 않는 `flag`, 원가 기준 없음)으로 뽑은 것이라 형식 참고용입니다. 지금 기본값(이익 최대 · 범위 안 우선 · 원가 기준)으로 다시 뽑으면 ②·⑤처럼 95 ℃가 나오던 원료는 범위 안 조건으로 바뀌고, 기본 결과는 ⑤가 아니라 ①과 같은 구조(`economics` 있음)에 `meta.objective: "profit_max"`입니다. 배치 원가가 기준을 넘는 결과에는 `"warnings": ["원가 ₩256,027 — 기준 ₩250,000 초과"]`처럼 문구가 하나 더 붙습니다.

| 파일 | 상태 | 레시피 | 신뢰도 | `warnings` | `economics` |
|---|---|---|---|---|---|
| ① 원가 최소 | `ok` | 1470 L · 92 ℃ · 6 hr | medium | 없음 | 있음 (`cost_min`) |
| ② 경고 있음 | `ok` | 1320 L · 95 ℃ · 7 hr | low | 온도 95 ℃ 1건 | 있음 (`acid_proxy`) |
| ③ 달성 불가 | `infeasible` | 1500 L · 91 ℃ · 7 hr (가장 근접) | low | 황산 1건 + 원료 2건 | 있음 |
| ④ 추천 거부 | `out_of_domain` | `null` | `null` | 없음 | `null` |
| ⑤ 원가 모드 꺼짐 (당시 기본) | `ok` | 1320 L · 95 ℃ · 7 hr | low | 온도 95 ℃ 1건 | **`null`** (원가 모드 꺼짐) |

### ① `ok` — 원가 최소 (`cost_min`), 경고 없음

```json
{
  "schema_version": "1.1",
  "status": "ok",
  "batch_id": "TEST-A",
  "target": { "ni_recovery_pct": 95.0, "co_recovery_pct": 90.0 },
  "recipe": { "acid_l": 1470, "temp_c": 92, "time_hr": 6, "acid_per_feed": 14.7 },
  "prediction": {
    "ni": { "mean": 98.96, "low": 94.98, "high": 100.0 },
    "co": { "mean": 93.61, "low": 88.97, "high": 98.25 }
  },
  "shortfall": null,
  "confidence": "medium",
  "similar_batches": 3,
  "domain_distance": 0.456,
  "message": "목표 달성 가능 (확률 제약 기준).",
  "warnings": [],
  "economics": {
    "objective": "cost_min",
    "currency": "KRW",
    "total_cost": 235244,
    "breakdown": {
      "acid": 43663, "neutralization": 54389, "heating": 26545, "holding": 13740,
      "vapor": 906, "reactor_time": 96000, "carbon": 0
    },
    "metal_value": 859115,
    "profit": 623871,
    "per_tonne_feed": { "total_cost": 2352436, "metal_value": 8591149 },
    "acid_kg": 288.4,
    "energy_kwh": 242.3,
    "assumptions": {
      "objective": "cost_min",
      "basis": "가정 단가 (2026-11 공개 자료 + 설비 규모 가정)",
      "acid": {
        "molarity": 2.0,
        "price_usd_per_t": 113,
        "price_basis": "영풍은 황산을 자체 생산 → 기회비용(국내 수출 단가 $113/t) 기준",
        "excess_neutralized": 0.5
      },
      "fx_krw_per_usd": 1340,
      "reactor_hour_krw": 16000
    }
  },
  "meta": {
    "objective": "cost_min", "algorithm": "grid", "n_evals": 93240, "elapsed_ms": "…",
    "model_version": "real:RecoveryModel", "config_hash": "…", "generated_at": "…"
  }
}
```

### ② `ok` — 경고 있음 (온도 95 ℃)

①과 같은 원료를 종전 기준(`acid_proxy`)으로 고른 결과. 다른 키는 ①과 같은 형식이고, 차이는 아래뿐입니다.

```json
{
  "recipe": { "acid_l": 1320, "temp_c": 95, "time_hr": 7, "acid_per_feed": 13.2 },
  "confidence": "low",
  "warnings": ["온도 95 ℃는 예측 모델 학습 범위(40.74 ~ 94.66 ℃) 밖 — 검증 실험 권장"],
  "economics": { "objective": "acid_proxy", "total_cost": 242671, "...": "①과 같은 구조" },
  "meta": { "objective": "acid_proxy", "...": "…" }
}
```

### ③ `infeasible` — 목표 달성 불가 (C급 원료)

```json
{
  "schema_version": "1.1",
  "status": "infeasible",
  "batch_id": "TEST-C",
  "target": { "ni_recovery_pct": 95.0, "co_recovery_pct": 90.0 },
  "recipe": { "acid_l": 1500, "temp_c": 91, "time_hr": 7, "acid_per_feed": 10.0 },
  "prediction": {
    "ni": { "mean": 86.55, "low": 83.04, "high": 90.06 },
    "co": { "mean": 76.04, "low": 72.24, "high": 79.83 }
  },
  "shortfall": { "ni": 11.18, "co": 16.92 },
  "confidence": "low",
  "similar_batches": 3,
  "domain_distance": 0.522,
  "message": "허용 범위 안에서는 목표 달성이 어렵습니다. 가장 근접한 조건의 예상 회수율은 Ni 86.6% / Co 76.0% 입니다 (부족분 Ni 11.2%p, Co 16.9%p, 확률 제약 기준). 불순물 합 16.0% — 저불순물 원료와의 블렌딩을 검토하세요.",
  "warnings": [
    "황산 1500 L는 예측 모델 학습 범위(421.44 ~ 1487.12 L) 밖 — 검증 실험 권장",
    "원료 Cu 불순물 5%는 예측 모델 학습 범위(0.11 ~ 4.95%) 밖 — 예측 신뢰도 낮음",
    "원료 Fe 불순물 5%는 예측 모델 학습 범위(0.11 ~ 4.6%) 밖 — 예측 신뢰도 낮음"
  ],
  "economics": {
    "objective": "cost_min",
    "currency": "KRW",
    "total_cost": 256391,
    "breakdown": {
      "acid": 44554, "neutralization": 55499, "heating": 27430, "holding": 15890,
      "vapor": 1018, "reactor_time": 112000, "carbon": 0
    },
    "metal_value": 380523,
    "profit": 124133,
    "per_tonne_feed": { "total_cost": 1709273, "metal_value": 2536823 },
    "acid_kg": 294.2,
    "energy_kwh": 260.8,
    "assumptions": { "...": "①과 같음" }
  },
  "meta": {
    "objective": "cost_min", "algorithm": "grid", "n_evals": 93240, "elapsed_ms": "…",
    "model_version": "real:RecoveryModel", "config_hash": "…", "generated_at": "…"
  }
}
```

### ④ `out_of_domain` — 추천 거부

```json
{
  "schema_version": "1.1",
  "status": "out_of_domain",
  "batch_id": "TEST-EXTREME",
  "target": { "ni_recovery_pct": 95.0, "co_recovery_pct": 90.0 },
  "recipe": null,
  "prediction": null,
  "shortfall": null,
  "confidence": null,
  "similar_batches": null,
  "domain_distance": 20.612,
  "message": "원료 성분이 과거 데이터와 많이 달라 예측을 신뢰할 수 없어 추천하지 않습니다 (거리 20.61 / 기준 2.09). 성분 재분석 또는 소규모 시험 후 데이터 추가를 권장합니다.",
  "warnings": [],
  "economics": null,
  "meta": {
    "objective": "cost_min", "algorithm": "grid", "n_evals": 0, "elapsed_ms": "…",
    "model_version": "real:RecoveryModel", "config_hash": "…", "generated_at": "…"
  }
}
```

### ⑤ 원가 모드 꺼짐 (2026-11-30 당시 기본 설정)

②와 레시피 · 경고가 같고, `"economics": null`, `"meta": { "objective": "acid_proxy", ... }`입니다.

---

## 6. 직접 뽑아 보기

저장소 루트에서 (Module 1 정제 · Module 2 학습으로 `data/processed/batches.csv`, `artifacts/recovery_model.joblib`이 있어야 함):

```bash
python -m module3_optimization.recommend --batch-id BP-2025-0074 --json         # 기본 설정 (이익 최대 — ①과 같은 구조)
python -m module3_optimization.recommend --feed feed.json --json                 # 원료 직접 입력
```

종전 방식(황산 최소, `economics: null`)으로 보려면 `module3_optimization/config.yaml`에서 `economics.enabled: false`로 바꾸거나, 위 3장 코드처럼 `load_config(overrides={"economics": {"enabled": False}})`로 넘기면 됩니다. 원가 경고가 붙는 예: `--batch-id BP-2025-0157`(원가만) · `BP-2025-0103`(공정 조건 + 원가).

---

## 7. 참고 문서

| 문서 | 내용 |
|---|---|
| `module3_optimization/README.md` 4.3절 | 출력 JSON 형식 (1.1) |
| `module3_optimization/COST_BASED_OPTIMIZATION.md` | 원가 모델 · 단가 조사 · 출처 |
| `module3_optimization/P4_OVERVIEW.md` 8.4절 | 1단계(학습 범위 경고) · 2단계(원가 기반) 구현 설명 |

문의: P4
