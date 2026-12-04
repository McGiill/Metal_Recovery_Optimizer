"""추천 데모 + 디지털 트윈 — 명세 #8 '실시간 예측 시스템'.

    streamlit run app/streamlit_app.py

module3_optimization.recommend() 를 그대로 호출하므로 트리 앙상블 sigma,
두 개의 적용 범위 판정기, 비율 제약이 전부 실물이다.
3D 화면(module4_digital_twin/module4.html, P5)은 아래에 끼워 넣는다. 추천을 실행하면
결과(목표 달성 · 목표 미달 · 범위 밖)를 원료 정보와 묶어 window.__TWIN_INPUT__ 으로 넘긴다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from module2_prediction import config as C  # noqa: E402
from module3_optimization.config import load_config  # noqa: E402
from module3_optimization.domain import build_domains  # noqa: E402
from module3_optimization.predictors import build_predictor  # noqa: E402
from module3_optimization.problem import InputError  # noqa: E402
from module3_optimization.recommend import feed_from_row, load_batches, recommend  # noqa: E402

SCENE = ROOT / "module4_digital_twin/module4.html"
EVIDENCE_COLS = ("acid_l", "temp_c", "time_hr", "ni_recovery_pct", "co_recovery_pct")
# 추천 기준 (Module 3 economics.objective). 기본은 config.yaml 을 따른다 — 이익 최대 (2026-12-01).
# acid_proxy 는 원가 모드를 끈 종전 방식(황산 L 최소)이다
OBJECTIVES = {"acid_proxy": "황산 최소", "cost_min": "원가 최소", "profit_max": "이익 최대"}
ECON_KO = {"acid": "황산", "neutralization": "중화", "heating": "가열", "holding": "교반·보온",
           "vapor": "증발·배기", "reactor_time": "반응조 시간", "carbon": "탄소"}


def with_objective(cfg: dict, objective: str) -> dict:
    """기동 때 읽은 설정에 추천 기준만 바꿔 끼운다 (config.yaml 은 그대로)."""
    econ = {**cfg.get("economics", {}), "enabled": objective != "acid_proxy"}
    if objective != "acid_proxy":
        econ["objective"] = objective
    return {**cfg, "economics": econ}


def won(v: float) -> str:
    return f"{'−' if v < 0 else ''}₩{abs(v):,.0f}"

st.set_page_config(page_title="금속 회수율 최적화", page_icon="⚗", layout="wide")


@st.cache_resource(show_spinner="모델과 적용 범위 판정기를 불러오는 중…")
def boot():
    cfg = load_config()
    batches = load_batches(cfg)
    process_dom, feed_dom = build_domains(cfg)
    # 모델 파일은 여기서 한 번만 읽는다 (recommend 에 넘기지 않으면 추천마다 다시 읽는다)
    return cfg, batches, process_dom, feed_dom, build_predictor(cfg)


def twin_input(r: dict, row: pd.Series) -> dict:
    """3D 화면(P5)이 읽는 입력 묶음(bundle_version 1) — 원료 정보 + 실측 근거 + Module 3 JSON 그대로."""
    evidence = {c: float(row[c]) for c in EVIDENCE_COLS if pd.notna(row.get(c))}
    return {
        "bundle_version": "1",
        "source": "module3",
        "feed": feed_from_row(row),
        # 공정 값이 빈 배치는 실측 근거를 싣지 않는다 (화면이 빈 칸을 그대로 찍는다)
        "evidence": ({"source": "원본 데이터 실측", **evidence}
                     if len(evidence) == len(EVIDENCE_COLS) else None),
        "recipe": r,
    }


cfg, batches, process_dom, feed_dom, predictor = boot()

st.title("황산 침출 — 최적 공정 레시피 추천")
st.caption(
    "원료 성분과 목표 회수율을 받아 황산 투입량·침출 온도·침출 시간을 추천한다. "
    f"모듈 1 정제본 {len(batches)}건, 결정 변수 격자는 현장 단위로 93,240점."
)

# ── 입력 ─────────────────────────────────────────────────────────
left, right = st.columns([1, 1.6], gap="large")

with left:
    st.subheader("원료")
    bid = st.selectbox("배치", batches["batch_id"].tolist())
    row = batches[batches["batch_id"] == bid].iloc[0]

    imp = sum(float(row[c]) for c in ("cu_pct", "fe_pct", "al_pct"))
    m1, m2, m3 = st.columns(3)
    m1.metric("등급", f"{row.get('grade', '?')}급")
    m2.metric("Ni / Co", f"{row['ni_pct']:.1f} / {row['co_pct']:.1f} %")
    m3.metric("불순물 합", f"{imp:.1f} %")

    st.subheader("목표")
    ni_min = st.slider("Ni 회수율 하한 (%)", 80.0, 99.0,
                       float(cfg["targets"]["ni_recovery_pct"]), 0.5)
    co_min = st.slider("Co 회수율 하한 (%)", 70.0, 99.0,
                       float(cfg["targets"]["co_recovery_pct"]), 0.5)
    st.caption(
        f"금속별로 μ − {cfg['uncertainty']['chance_z']}σ ≥ 목표를 요구하는 보수적 판정이다. "
        "σ 는 검증 잔차 RMSE 와 ridge·rf·hgb 예측 편차를 합친 값으로, 보정된 확률이 아니므로 "
        "'90% 확률로 달성'을 뜻하지는 않는다."
    )
    cfg_objective = cfg["economics"]["objective"] if cfg.get("economics", {}).get("enabled") else "acid_proxy"
    objective = st.radio(
        "추천 기준 (목표를 지키는 조건 중에서)", list(OBJECTIVES), format_func=OBJECTIVES.get,
        index=list(OBJECTIVES).index(cfg_objective), horizontal=True,
        help="이익 최대 (기본): 회수 금속 가치 − 원가가 가장 큰 조건. 원가 최소: 원가가 가장 낮은 조건. "
             "둘 다 공개 자료와 설비 규모를 가정한 단가로 계산한다 "
             "(module3_optimization/COST_BASED_OPTIMIZATION.md). 황산 최소: 황산량을 비용 대신 쓰는 종전 방식.",
    )
    run = st.button("최적 레시피 추천", type="primary", use_container_width=True)

# ── 추천 ─────────────────────────────────────────────────────────
if "recipe" not in st.session_state:
    st.session_state.recipe = None
    st.session_state.recipe_key = None

# 원료 · 목표 · 추천 기준을 바꾸면 이전 추천은 현재 입력의 결과가 아니다
key = (bid, float(ni_min), float(co_min), objective)

if run:
    with st.spinner("격자 93,240점을 평가하는 중…"):
        try:
            rec = recommend(
                feed_from_row(row),
                target={"ni_recovery_pct": ni_min, "co_recovery_pct": co_min},
                cfg=with_objective(cfg, objective), algo="grid",
                domain=process_dom, feed_domain=feed_dom, predictor=predictor,
            )
            st.session_state.recipe = rec.to_dict()
            st.session_state.recipe_key = key
        except InputError as exc:
            st.session_state.recipe = None
            st.session_state.recipe_key = None
            st.error(f"입력을 받을 수 없다: {exc}")

with right:
    st.subheader("추천 결과")
    r = st.session_state.recipe if st.session_state.recipe_key == key else None
    if r is None and st.session_state.recipe is not None:
        st.info("원료 · 목표 · 추천 기준이 바뀌었다. **최적 레시피 추천** 을 다시 누른다.")
    elif r is None:
        st.info("왼쪽에서 원료와 목표를 고르고 **최적 레시피 추천** 을 누른다.")
    elif r["status"] == "ok":
        st.success(f"{r['message']} — 기준: {OBJECTIVES.get(r['meta'].get('objective'), '황산 최소')}")
        # Module 3 경고 (schema 1.1) 는 첫 단어로 종류를 가른다. 3D 화면과 같은 규칙:
        # 공정 조건(황산 · 온도 · 시간) 경고는 공정 대기, 원료 경고만 있으면 공정은 돈다.
        # "원가 …"(배치 원가 기준 초과)는 데이터 밖 조건이 아니므로 아래 원가 칸에서 따로 보여 준다
        # "성분 …"(실측이 아닌 성분값)도 알림이라 데이터 밖 조건으로 세지 않고 따로 보여 준다
        cost_warn = [w for w in r.get("warnings") or [] if w.startswith("원가")]
        imputed_warn = [w for w in r.get("warnings") or [] if w.startswith("성분")]
        range_warn = [w for w in r.get("warnings") or [] if not w.startswith(("원가", "성분"))]
        if range_warn:
            process_warn = any(not w.startswith("원료") for w in range_warn)
            st.warning(
                ("**데이터 밖 조건** — 검증 실험이 필요한 조건이라 3D 공정은 대기한다"
                 if process_warn else
                 "**원료가 학습 범위 밖** — 예측 신뢰도가 낮다 (3D 공정은 시연한다)")
                + "\n\n" + "\n".join(f"- {w}" for w in range_warn)
            )
        if imputed_warn:
            st.warning(
                "**실측이 아닌 성분값** — 추천과 신뢰도는 그대로다 (이 경고는 3D 공정을 멈추지 않는다)\n\n"
                + "\n".join(f"- {w}" for w in imputed_warn)
            )
        c = st.columns(4)
        c[0].metric("황산", f"{r['recipe']['acid_l']:,} L")
        c[1].metric("온도", f"{r['recipe']['temp_c']} ℃")
        c[2].metric("시간", f"{r['recipe']['time_hr']} hr")
        c[3].metric("산 비율", f"{r['recipe']['acid_per_feed']:.2f} L/kg")
        p = r["prediction"]
        st.dataframe(pd.DataFrame({
            "예측 평균": [p["ni"]["mean"], p["co"]["mean"]],
            "구간 하한": [p["ni"]["low"], p["co"]["low"]],
            "구간 상한": [p["ni"]["high"], p["co"]["high"]],
        }, index=["Ni 회수율 %", "Co 회수율 %"]), use_container_width=True)
        st.caption(
            f"신뢰도 {r['confidence']} · 유사 배치 {r['similar_batches']}건 · "
            f"적용 범위 거리 {r['domain_distance']} · {r['meta'].get('model_version', '')}"
        )
        # 실제 단가 기반 원가 (원가 최소 · 이익 최대 기준일 때만 Module 3 가 채운다)
        e = r.get("economics")
        if e:
            st.markdown("**예상 원가** (배치 1회, 가정 단가)")
            if cost_warn:
                st.warning(
                    "**원가 기준 초과** — 추천 레시피는 그대로다 (이 경고는 3D 공정을 멈추지 않는다)\n\n"
                    + "\n".join(f"- {w}" for w in cost_warn)
                )
            m = st.columns(3)
            m[0].metric("배치 원가", won(e["total_cost"]))
            m[1].metric("회수 금속 가치", won(e["metal_value"]))
            m[2].metric("차이 (가치 − 원가)", won(e["profit"]))
            st.dataframe(
                pd.DataFrame(
                    [(ECON_KO.get(k, k), won(v), v / e["total_cost"] * 100)
                     for k, v in e["breakdown"].items() if v],
                    columns=["항목", "금액", "비중"],
                ),
                hide_index=True, use_container_width=True,
                column_config={"비중": st.column_config.ProgressColumn(
                    format="%.0f%%", min_value=0, max_value=100)},
            )
            a = e["assumptions"]
            st.caption(
                f"원료 1 t당 원가 {won(e['per_tonne_feed']['total_cost'])} · {a['basis']} · "
                f"{a['acid']['price_basis']} · 황산 농도 {a['acid']['molarity']:g} M 가정 · "
                f"반응조 1시간 {won(a['reactor_hour_krw'])}"
            )
    else:
        st.warning(r["message"])
        if r.get("shortfall"):
            st.caption(f"부족분 — Ni {r['shortfall'].get('ni', 0)}%p · Co {r['shortfall'].get('co', 0)}%p")
        # 채운 성분값으로 판정했으면 추천이 없는 화면에도 알린다 — 성분을 분석해 다시 넣으면 판정이 달라질 수 있다
        imputed_warn = [w for w in r.get("warnings") or [] if w.startswith("성분")]
        if imputed_warn:
            st.warning(
                "**실측이 아닌 성분값** — 성분을 분석해 다시 넣으면 판정이 달라질 수 있다\n\n"
                + "\n".join(f"- {w}" for w in imputed_warn)
            )

# ── 3D 디지털 트윈 ───────────────────────────────────────────────
st.divider()
st.subheader("공정 디지털 트윈")
st.caption(
    "명세 #2-6 모델링 구현 (P5) — 공장 25m×17m×6m · 맵 1 · 설비 1 · 애니메이션 3 · 광석 3. "
    "드래그로 회전, 휠로 확대, 설비를 누르면 정보가 나온다."
)

if not SCENE.exists():
    st.error("module4_digital_twin/module4.html 이 없다.")
else:
    html = SCENE.read_text(encoding="utf-8")
    r = st.session_state.recipe if st.session_state.recipe_key == key else None
    if r:
        # </script> 가 문자열 안에 있어도 태그가 닫히지 않게 </ 를 이스케이프한다
        payload = json.dumps(twin_input(r, row), ensure_ascii=False).replace("</", "<\\/")
        html = html.replace("</head>", f"<script>window.__TWIN_INPUT__ = {payload};</script>\n</head>", 1)
        st.caption(f"위 추천 결과({bid})가 3D 화면에 들어가 있다.")
    else:
        st.caption("3D 화면은 기본 시나리오(BP-2025-0074 정상 추천)를 보여 준다. 추천을 실행하면 그 결과로 바뀐다.")
    components.html(html, height=780, scrolling=False)

st.divider()
st.caption(
    "모듈 1 전처리 → 모듈 2 예측 → 모듈 3 최적화가 한 프로세스에서 이어진다. "
    f"목표 달성이 드문 것은 데이터의 성질이다 — 원본 420건 중 Ni≥{cfg['targets']['ni_recovery_pct']:.0f} 와 "
    f"Co≥{cfg['targets']['co_recovery_pct']:.0f} 를 동시에 만족한 실측은 6건뿐이다."
)
