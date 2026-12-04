"""Module 3 그림 (DEVELOPMENT_PLAN 5단계 · 7단계).

소유자: P4  (이 파일은 P4만 수정한다)

그림만 그린다. 계산은 analysis/evidence.py · compare.py · multi_objective.py 가 하고 여기에는
표(DataFrame)가 들어온다. 모든 함수는 path 를 주면 PNG 로 저장하고 Figure 를 돌려준다.

    python -m module3_optimization.analysis.evidence --jobs 8     # docs/figures/p4_*.png

그림 규칙 (전체가 한 벌로 보이게)
    계열 색     파랑 → 주황 → 청록 순서로 고정 (색각 이상에서도 구분되는지 검증한 순서).
                색은 대상에 붙는다 — 같은 알고리즘 · 같은 계열은 어느 그림에서나 같은 색.
    하나만 강조  강조할 것 하나만 파랑, 나머지는 회색
    목표 대비    파랑(여유) ↔ 빨강(미달), 가운데는 회색
    글자        검정 · 회색만 쓴다 (계열 색으로 글자를 쓰지 않는다)
    축          한 그림에 축 눈금은 하나. 단위가 다른 두 값은 그림을 나눈다
    선 · 막대   선 2 px 안팎, 막대는 가늘게(값 쪽 끝만 둥글게), 격자는 옅은 실선
    계열이 둘 이상이면 범례를 두고, 값 표시는 꼭 필요한 곳에만 붙인다
"""

from __future__ import annotations

import functools
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

DPI = 130
SURFACE = "#ffffff"
INK = "#191919"  # 제목 · 값
INK2 = "#666666"  # 축 · 범례 · 부제
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#b4b4b4"  # 강조하지 않는 것 · 배경 자료
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # 계열 1 · 2 · 3 (순서 고정)
# 목표 대비 (미달 ← 0 → 여유): 빨강 — 회색 — 파랑
DIVERGING = LinearSegmentedColormap.from_list(
    "margin",
    ["#a82022", "#ec4647", "#f6b3b3", "#efefef", "#9dc8f7", "#257de0", "#0f4a96"],
)
KOREAN_FONTS = (
    "Apple SD Gothic Neo",
    "AppleGothic",
    "Malgun Gothic",
    "NanumGothic",
    "Noto Sans CJK KR",
    "Noto Sans KR",
)
BAR_PX = 22  # 막대 두께
RADIUS_PX = 4  # 막대 값 쪽 끝의 둥근 정도
ALGO_STYLE = {  # 알고리즘 → (이름, 색). 그림이 달라도 같은 색
    "random": ("무작위 탐색", BLUE),
    "bayes": ("베이지안 (Optuna TPE)", ORANGE),
    "ga": ("유전 알고리즘 (pymoo GA)", AQUA),
}
OBJECTIVE_AXIS = {
    "cost": "배치 원가 (원)",
    "margin": "안전 여유 (%p)",
    "value": "회수 금속 가치 (원)",
    "ni": "Ni 예상 회수율 (%)",
    "co": "Co 예상 회수율 (%)",
    "acid": "황산량 (L)",
}


# ── 공통 ────────────────────────────────────────────────────


def _rc() -> dict:
    available = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in KOREAN_FONTS if f in available]
    return {
        # 한글 글꼴이 없는 환경(CI)에서는 기본 글꼴로 그린다 — 글자는 깨져도 그림은 만들어진다
        "font.family": [*fonts, "DejaVu Sans"],
        "font.size": 10,
        "axes.unicode_minus": False,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.labelsize": 10,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": INK2,
    }


def _styled(fn):
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        with matplotlib.rc_context(_rc()):
            return fn(*args, **kwargs)

    return inner


def _figure(
    width: float,
    height: float,
    title: str,
    subtitle: str = "",
    nrows=1,
    ncols=1,
    legend=None,
    **kw,
):
    """제목 · 부제를 왼쪽 위에 두고 그 아래를 그림 영역으로 쓴다. (fig, axes 2차원 배열)

    legend: 범례 항목(handles). 칸이 여럿인 그림은 범례를 부제 아래에 한 번만 둔다.
    """
    fig = Figure(figsize=(width, height), dpi=DPI, layout="constrained")
    FigureCanvasAgg(fig)
    lines = subtitle.count("\n") + 1 if subtitle else 0
    head = 0.46 + 0.24 * lines  # 제목 영역 높이 (inch)
    if legend:
        fig.legend(
            handles=legend, loc="upper left", bbox_to_anchor=(0.06 / width, 1 - (head + 0.02) / height),
            ncols=len(legend), handlelength=1.8, handletextpad=0.5, columnspacing=1.8, borderaxespad=0.0,
        )  # fmt: skip
        head += 0.34
    fig.get_layout_engine().set(
        rect=(0, 0, 1, 1 - head / height), w_pad=0.12, h_pad=0.1, wspace=0.07
    )
    fig.text(
        0.14 / width,
        1 - 0.12 / height,
        title,
        ha="left",
        va="top",
        fontsize=13,
        color=INK,
    )
    if subtitle:
        fig.text(
            0.14 / width, 1 - 0.42 / height, subtitle,
            ha="left", va="top", fontsize=9.5, color=INK2, linespacing=1.45,
        )  # fmt: skip
    return fig, fig.subplots(nrows, ncols, squeeze=False, **kw)


def _save(fig: Figure, path) -> Figure:
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=DPI)
    return fig


def _panel_title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=10.5, color=INK, pad=8)


def _won(value: float, sign: bool = False) -> str:
    # 그림 글자에는 '−'(U+2212) 대신 '-' 를 쓴다 — 한글 글꼴에 그 글자가 없어 굵게 찍힌다
    return f"{'+' if sign and value > 0 else ''}{'-' if value < 0 else ''}₩{abs(value):,.0f}"


def _unit_px(ax) -> tuple[float, float]:
    """데이터 단위 1 이 몇 px 인가 (x, y). 배치가 끝난 뒤(fig.canvas.draw) 에 부른다."""
    (x0, y0), (x1, y1) = ax.transData.transform([(0.0, 0.0), (1.0, 1.0)])
    return abs(x1 - x0), abs(y1 - y0)


def _bar(
    ax, pos: float, value: float, color: str, horizontal=False, base=0.0, offset_px=0.0
):
    """막대 하나. 두께는 px 로 고정하고 값 쪽 끝만 둥글게, 기준선 쪽은 각지게 그린다.

    offset_px: 묶음 막대에서 가운데로부터 옮길 거리 (두께 방향, px).
    """
    sx, sy = _unit_px(ax)
    along, across = (sx, sy) if horizontal else (sy, sx)
    length = value - base
    if not np.isfinite(length) or length == 0:
        return None
    sign = 1.0 if length > 0 else -1.0
    half = BAR_PX / 2 / across
    pos = pos + offset_px / across
    r_along = min(RADIUS_PX / along, abs(length))
    r_across = min(RADIUS_PX / across, half)
    a0, a1, b_mid = pos - half, pos + half, value - sign * r_along
    verts = [
        (a0, base), (a0, b_mid), (a0, value), (a0 + r_across, value),
        (a1 - r_across, value), (a1, value), (a1, b_mid), (a1, base), (a0, base),
    ]  # fmt: skip
    codes = [
        MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
        MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY,
    ]  # fmt: skip
    if horizontal:
        verts = [(b, a) for a, b in verts]
    patch = PathPatch(
        MplPath(verts, codes), facecolor=color, edgecolor="none", zorder=3
    )
    ax.add_patch(patch)
    return patch


def _dot_handle(color: str, label: str, hollow=False, marker="o", size=7.5) -> Line2D:
    return Line2D(
        [], [], linestyle="none", marker=marker, markersize=size, label=label,
        markerfacecolor=SURFACE if hollow else color,
        markeredgecolor=color if hollow else SURFACE,
        markeredgewidth=1.6 if hollow else 1.0,
    )  # fmt: skip


def _legend_above(ax, handles, ncols=None) -> None:
    ax.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncols=ncols or len(handles),
        handlelength=1.6, handletextpad=0.5, columnspacing=1.6, borderaxespad=0.0,
    )  # fmt: skip


# ── 5-1 적용 범위 판정 켬 / 끔 ──────────────────────────────


@_styled
def distance_figure(
    groups: dict[str, np.ndarray],
    threshold: float,
    percentile: float = 85,
    k: int = 5,
    path=None,
) -> Figure:
    """추천 조건이 과거 배치와 얼마나 가까운가. groups: history · default · nodomain → 거리 배열."""
    rows = [
        ("history", "과거 배치끼리"),
        ("default", "추천 — 판정 켬"),
        ("nodomain", "추천 — 판정 끔"),
    ]
    rows = [(key, label) for key, label in rows if key in groups]
    fig, axes = _figure(
        9.2, 1.9 + 0.75 * len(rows),
        "추천 조건은 과거 배치와 얼마나 가까운가 — 적용 범위 판정 켬 / 끔",
        f"점 하나 = 조건 하나. 세로선 오른쪽은 과거 배치의 {percentile:g} %보다 더 외딴 조건(적용 범위 밖)이다.",
    )  # fmt: skip
    ax = axes[0, 0]
    rng = np.random.default_rng(0)
    labels = []
    for i, (key, label) in enumerate(rows):
        d = np.asarray(groups[key], dtype=float)
        y = (len(rows) - 1 - i) + rng.uniform(-0.27, 0.27, len(d))
        outside = d > threshold
        if key == "history":
            ax.scatter(
                d, y, s=16, color=MUTED, edgecolor=SURFACE, linewidth=0.4, zorder=2
            )
            labels.append(f"{label}\n{len(d):,}건")
        else:
            ax.scatter(
                d[~outside],
                y[~outside],
                s=40,
                color=BLUE,
                edgecolor=SURFACE,
                linewidth=1.0,
                zorder=3,
            )
            ax.scatter(
                d[outside],
                y[outside],
                s=40,
                color=ORANGE,
                edgecolor=SURFACE,
                linewidth=1.0,
                zorder=3,
            )
            labels.append(f"{label}\n{len(d):,}건 중 범위 밖 {int(outside.sum()):,}건")
    ax.axvline(threshold, color=INK, linewidth=1.2, zorder=1)
    ax.annotate(
        f"기준 {threshold:.2f}", (threshold, len(rows) - 0.42), xytext=(5, 0),
        textcoords="offset points", ha="left", va="center", fontsize=9.5, color=INK,
    )  # fmt: skip
    ax.set_yticks(range(len(rows) - 1, -1, -1), labels)
    ax.tick_params(axis="y", length=0, labelsize=9.5)
    ax.set_ylim(-0.55, len(rows) - 0.3)
    top = max(float(np.max(v)) if len(v) else 0.0 for v in groups.values())
    ax.set_xlim(0, max(top, threshold) * 1.06)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_xlabel(
        f"가장 가까운 과거 배치 {k}건까지의 평균 거리 (황산 · 온도 · 시간을 표준화한 공간)"
    )
    _legend_above(
        ax,
        [
            _dot_handle(BLUE, "추천 — 적용 범위 안"),
            _dot_handle(ORANGE, "추천 — 적용 범위 밖"),
            _dot_handle(MUTED, "과거 배치 (기준을 정한 자료)", size=5.5),
        ],
    )
    return _save(fig, path)


# ── 5-2 등고선 ──────────────────────────────────────────────


@_styled
def contour_figure(
    grid: pd.DataFrame,
    recipe=None,
    history: pd.DataFrame | None = None,
    time_hr: float | None = None,
    label: str = "",
    feature_range: pd.DataFrame | None = None,
    time_window: float = 1.0,
    path=None,
) -> Figure:
    """황산 × 온도 평면의 안전 여유(margin). grid 는 evidence.contour_slice 의 결과."""
    acid = np.sort(grid["acid_l"].unique())
    temp = np.sort(grid["temp_c"].unique())
    wide = grid.pivot(index="temp_c", columns="acid_l", values="margin").reindex(
        index=temp, columns=acid
    )
    Z = np.ma.masked_invalid(wide.to_numpy(dtype=float))
    when = f", 반응 {time_hr:g} hr" if time_hr is not None else ""
    fig, axes = _figure(
        9.4, 6.0,
        f"황산 × 온도 평면의 목표 달성 영역 — {label}{when}",
        "색 = 안전 여유 = min(Ni 판정값 - 목표, Co 판정값 - 목표). "
        "파랑은 목표를 지키는 조건, 빨강은 못 미치는 조건이다.",
    )  # fmt: skip
    ax = axes[0, 0]
    levels = np.arange(-8.0, 8.01, 2.0)
    norm = BoundaryNorm(levels, DIVERGING.N, extend="both")
    filled = ax.contourf(
        acid, temp, Z, levels=levels, cmap=DIVERGING, norm=norm, extend="both"
    )
    handles = []
    if Z.min() < 0 < Z.max():
        ax.contour(acid, temp, Z, levels=[0.0], colors=[INK], linewidths=2.0)
        handles.append(
            Line2D([], [], color=INK, linewidth=2.0, label="목표 경계 (여유 0)")
        )
    if "ok_domain" in grid and not grid["ok_domain"].all():
        out = (
            (~grid["ok_domain"].astype(bool))
            .astype(float)
            .to_frame("out")
            .join(grid[["temp_c", "acid_l"]])
            .pivot(index="temp_c", columns="acid_l", values="out")
            .reindex(index=temp, columns=acid)
            .to_numpy()
        )
        ax.contourf(acid, temp, out, levels=[0.5, 1.5], colors=[SURFACE], alpha=0.62)
        ax.contour(acid, temp, out, levels=[0.5], colors=[INK2], linewidths=1.0)
        handles.append(
            Patch(
                facecolor="#f4f4f4",
                edgecolor=INK2,
                linewidth=1.0,
                label="적용 범위 밖 (과거 데이터가 드묾)",
            )
        )
    if feature_range is not None:
        drawn = False
        for col, line in (("acid_l", ax.axvline), ("temp_c", ax.axhline)):
            lo_ax, hi_ax = (
                (acid[0], acid[-1]) if col == "acid_l" else (temp[0], temp[-1])
            )
            for bound in ("p01", "p99"):
                if (
                    col in feature_range.index
                    and lo_ax < feature_range.loc[col, bound] < hi_ax
                ):
                    line(
                        float(feature_range.loc[col, bound]),
                        color=INK2,
                        linewidth=1.0,
                        linestyle=(0, (5, 3)),
                    )
                    drawn = True
        if drawn:
            handles.append(
                Line2D(
                    [],
                    [],
                    color=INK2,
                    linewidth=1.0,
                    linestyle=(0, (5, 3)),
                    label="예측 모델 학습 범위 경계 (1 ~ 99 %)",
                )
            )
    if history is not None and time_hr is not None and len(history):
        near = history[(history["time_hr"] - time_hr).abs() <= time_window]
        ax.scatter(
            near["acid_l"],
            near["temp_c"],
            s=24,
            facecolor=SURFACE,
            edgecolor=INK,
            linewidth=0.9,
            zorder=4,
        )
        lo, hi = time_hr - time_window, time_hr + time_window
        handles.append(
            _dot_handle(
                INK,
                f"과거 배치 (반응 {lo:g} ~ {hi:g} hr, {len(near):,}건)",
                hollow=True,
                size=5.5,
            )
        )
    if recipe is not None and pd.notna(recipe.get("acid_l")):
        x, y = float(recipe["acid_l"]), float(recipe["temp_c"])
        ok = recipe.get("status", "ok") == "ok"
        name = "추천 조건" if ok else "가장 근접한 조건 (목표 미달)"
        ax.scatter(
            [x],
            [y],
            marker="*",
            s=430,
            color=INK,
            edgecolor=SURFACE,
            linewidth=1.6,
            zorder=6,
            clip_on=False,
        )
        left = x > acid[0] + 0.7 * (acid[-1] - acid[0])
        low = y > temp[0] + 0.85 * (temp[-1] - temp[0])
        ax.annotate(
            f"{name}\n{x:,.0f} L · {y:g} ℃",
            (x, y), xytext=(-14 if left else 14, -16 if low else 14), textcoords="offset points",
            ha="right" if left else "left", va="top" if low else "bottom", fontsize=10, color=INK, zorder=7,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.92},
        )  # fmt: skip
        handles.append(
            Line2D([], [], linestyle="none", marker="*", markersize=13, markerfacecolor=INK,
                   markeredgecolor=SURFACE, label=name)
        )  # fmt: skip
    ax.set_xlim(acid[0], acid[-1])
    ax.set_ylim(temp[0], temp[-1])
    ax.set_xlabel("황산량 (L)")
    ax.set_ylabel("온도 (℃)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    bar = fig.colorbar(filled, ax=ax, pad=0.02, shrink=0.92, ticks=levels)
    bar.set_label("안전 여유 (%p) — 0 이상이면 목표 달성", color=INK2)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=9.5)
    bar.ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:+g}" if v else "0")
    )
    if handles:
        _legend_above(ax, handles, ncols=min(3, len(handles)))
    return _save(fig, path)


# ── 5-3 목표 민감도 ─────────────────────────────────────────


@_styled
def sensitivity_figure(
    table: pd.DataFrame, base: tuple[float, float] | None = None, path=None
) -> Figure:
    """왼쪽: 목표 단계별 추천 건수 (현재 목표만 강조). 오른쪽: 같은 원료의 원가 중앙값."""
    table = table.reset_index(drop=True)
    names = [f"{a:g} / {b:g}" for a, b in zip(table["ni_target"], table["co_target"])]
    total = int(table["n"].max()) if "n" in table else None
    fig, axes = _figure(
        9.6, 4.3,
        "목표를 1 %p 씩 올리고 내릴 때",
        "Ni · Co 목표를 함께 옮겨 전체를 다시 추천했다 (가로축 = Ni 목표 / Co 목표, %). 파란 막대가 현재 목표다.",
        ncols=2,
    )  # fmt: skip
    left, right = axes[0]
    x = np.arange(len(table))

    counts = table["n_ok"].to_numpy(dtype=float)
    left.set_xlim(-0.6, len(table) - 0.4)
    left.set_ylim(0, max(counts.max(), 1) * 1.18)
    left.set_xticks(x, names)
    left.tick_params(axis="x", length=0)
    left.tick_params(axis="y", length=0, labelleft=False)
    left.spines["left"].set_visible(False)
    _panel_title(
        left, f"추천이 나오는 원료 수{f' (전체 {total:,}건)' if total else ''}"
    )
    for xi, n in zip(x, counts):
        left.annotate(
            f"{n:,.0f}", (xi, n), xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=10, color=INK,
        )  # fmt: skip

    has_cost = "cost_median" in table and table["cost_median"].notna().sum() >= 2
    if has_cost:
        same = table[table["cost_median"].notna()]
        xs, ys = same.index.to_numpy(), same["cost_median"].to_numpy(dtype=float)
        right.plot(
            xs, ys, color=BLUE, linewidth=2.0, marker="o", markersize=7.5,
            markeredgecolor=SURFACE, markeredgewidth=1.4, solid_capstyle="round", zorder=3,
        )  # fmt: skip
        pad = max((ys.max() - ys.min()) * 0.35, ys.max() * 0.01)
        right.set_ylim(ys.min() - pad, ys.max() + pad)
        for i in (0, len(xs) - 1):
            right.annotate(
                _won(ys[i]), (xs[i], ys[i]), xytext=(0, 9), textcoords="offset points",
                ha="center", va="bottom", fontsize=10, color=INK,
            )  # fmt: skip
        right.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v / 10000:,.1f}만")
        )
        right.grid(axis="y")
        _panel_title(
            right, f"같은 원료 {int(same['n_common'].iloc[0]):,}건의 원가 중앙값 (원)"
        )
    else:
        right.text(
            0.5, 0.5, "모든 단계에서 추천이 나오는\n공통 원료가 부족하다",
            ha="center", va="center", color=INK2, transform=right.transAxes,
        )  # fmt: skip
        right.tick_params(axis="y", length=0, labelleft=False)
        _panel_title(right, "같은 원료의 원가 중앙값 (원)")
    right.set_xlim(-0.6, len(table) - 0.4)
    right.set_xticks(x, names)
    right.tick_params(axis="x", length=0)
    right.tick_params(axis="y", length=0)
    right.spines["left"].set_visible(False)

    fig.canvas.draw()  # 배치를 확정한 뒤 막대를 px 기준으로 그린다
    for xi, n, ni, co in zip(x, counts, table["ni_target"], table["co_target"]):
        current = (
            base is not None and np.isclose(ni, base[0]) and np.isclose(co, base[1])
        )
        _bar(left, xi, n, BLUE if current or base is None else MUTED)
    return _save(fig, path)


# ── 5-4 불순물 경향 ─────────────────────────────────────────


@_styled
def trend_figure(ok: pd.DataFrame, label: str = "", path=None) -> Figure:
    """불순물 합과 추천 조건 (원료 1 kg당 황산 · 온도 · 시간). ok: 추천이 나온 원료 표."""
    panels = [
        ("acid_per_feed", "원료 1 kg당 황산 (L/kg)"),
        ("temp_c", "온도 (℃)"),
        ("time_hr", "반응 시간 (hr)"),
    ]
    fig, axes = _figure(
        10.2, 4.1,
        "불순물이 많은 원료일수록 추천 조건은 어떻게 달라지는가",
        f"추천이 나온 원료 {len(ok):,}건{f' ({label})' if label else ''}. "
        "점 하나 = 원료 하나, 선 = 직선 추세, r = 상관계수.",
        ncols=3,
    )  # fmt: skip
    for ax, (col, name) in zip(axes[0], panels):
        pair = ok[["impurity_total", col]].dropna().astype(float)
        ax.scatter(
            pair["impurity_total"], pair[col], s=34, color=BLUE, edgecolor=SURFACE,
            linewidth=0.8, alpha=0.9, zorder=3,
        )  # fmt: skip
        if (
            len(pair) >= 3
            and pair[col].nunique() > 1
            and pair["impurity_total"].nunique() > 1
        ):
            slope, intercept = np.polyfit(pair["impurity_total"], pair[col], 1)
            xs = np.array([pair["impurity_total"].min(), pair["impurity_total"].max()])
            ax.plot(xs, slope * xs + intercept, color=INK2, linewidth=1.3, zorder=2)
            r = pair["impurity_total"].corr(pair[col])
            ax.annotate(
                f"r = {r:+.2f}", (0.03, 0.96), xycoords="axes fraction",
                ha="left", va="top", fontsize=10.5, color=INK,
            )  # fmt: skip
        _panel_title(ax, name)
        ax.set_xlabel("불순물 합 Cu + Fe + Al (%)")
        ax.grid(axis="y")
        ax.tick_params(length=0)
        ax.margins(x=0.06, y=0.14)
    return _save(fig, path)


# ── 5-5 등급별 달성률 ───────────────────────────────────────


@_styled
def grade_figure(table: pd.DataFrame, path=None) -> Figure:
    """등급별 추천 비율. table: series(계열 이름) · grade · n · ok · ok_rate."""
    series = list(dict.fromkeys(table["series"]))[:3]
    colors = dict(zip(series, (BLUE, ORANGE, AQUA)))
    grades = sorted(table["grade"].unique())
    fig, axes = _figure(
        8.6, 4.3,
        "등급별 추천 비율",
        "추천이 나온 배치 ÷ 그 등급의 전체 배치. 막대 위는 비율과 건수(추천 / 전체)다.",
    )  # fmt: skip
    ax = axes[0, 0]
    top = max(float(table["ok_rate"].max()), 0.05)
    ax.set_xlim(-0.6, len(grades) - 0.4)
    ax.set_ylim(0, top * 1.32)
    ax.set_xticks(range(len(grades)), [f"{g}급" for g in grades])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.tick_params(length=0)
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    step = 74  # 묶음 안 막대 간격 (px) — 막대 위 두 줄 표시가 서로 겹치지 않을 만큼
    offsets = {s: (i - (len(series) - 1) / 2) * step for i, s in enumerate(series)}
    fig.canvas.draw()
    sx, _ = _unit_px(ax)
    for gi, grade in enumerate(grades):
        for s in series:
            row = table[(table["grade"] == grade) & (table["series"] == s)]
            if row.empty:
                continue
            row = row.iloc[0]
            _bar(ax, gi, float(row["ok_rate"]), colors[s], offset_px=offsets[s])
            ax.annotate(
                f"{row['ok_rate']:.0%}\n{int(row['ok'])} / {int(row['n'])}",
                (gi + offsets[s] / sx, float(row["ok_rate"])), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=9, color=INK, linespacing=1.25,
            )  # fmt: skip
    if len(series) > 1:
        _legend_above(
            ax,
            [
                Patch(facecolor=colors[s], edgecolor="none", label=f"목표 {s}")
                for s in series
            ],
        )
    return _save(fig, path)


# ── 5-6 백테스트 ────────────────────────────────────────────


@_styled
def backtest_figure(back: pd.DataFrame, path=None) -> Figure:
    """실제 목표 달성 배치의 실제 레시피 원가(회색)와 추천 원가(파랑)."""
    back = back.reset_index(drop=True)
    n = len(back)
    fig, axes = _figure(
        9.4, 2.1 + 0.62 * n,
        "실제로 목표를 달성한 배치 — 실제 레시피 원가와 추천 원가",
        "배치마다 그 배치를 뺀 데이터로 예측 모델 · 적용 범위를 다시 만들어 추천했다. 오른쪽 숫자 = 추천 - 실제.",
    )  # fmt: skip
    ax = axes[0, 0]
    has_actual = "actual_cost" in back
    values = pd.concat(
        [
            back["loo_cost"],
            back["actual_cost"] if has_actual else pd.Series(dtype=float),
        ]
    ).dropna()
    lo, hi = (float(values.min()), float(values.max())) if len(values) else (0.0, 1.0)
    span = max(hi - lo, hi * 0.02, 1.0)
    ax.set_xlim(lo - 0.08 * span, hi + 0.42 * span)
    ax.set_ylim(-0.6, n - 0.4)
    labels = []
    for i, row in back.iterrows():
        y = n - 1 - i
        actual = row["actual_cost"] if has_actual else np.nan
        rec, ok = row["loo_cost"], row["loo_status"] == "ok"
        if pd.notna(actual) and pd.notna(rec):
            ax.plot(
                [actual, rec],
                [y, y],
                color=MUTED,
                linewidth=2.0,
                solid_capstyle="round",
                zorder=2,
            )
        if pd.notna(actual):
            ax.plot([actual], [y], marker="o", markersize=8.5, color=INK2, markeredgecolor=SURFACE,
                    markeredgewidth=1.4, zorder=3)  # fmt: skip
        if pd.notna(rec):
            ax.plot([rec], [y], marker="o", markersize=8.5, zorder=4,
                    markerfacecolor=BLUE if ok else SURFACE,
                    markeredgecolor=SURFACE if ok else BLUE, markeredgewidth=1.4 if ok else 1.8)  # fmt: skip
        if pd.notna(actual) and pd.notna(rec):
            note = f"{_won(rec - actual, sign=True)} ({(rec - actual) / actual:+.1%})"
        elif pd.notna(rec):
            note = "실제 공정 값이 원본에 없음"
        else:
            note = "추천 없음 (원료가 범위 밖)"
        right_end = (
            np.nanmax(
                [
                    actual if pd.notna(actual) else np.nan,
                    rec if pd.notna(rec) else np.nan,
                ]
            )
            if (pd.notna(actual) or pd.notna(rec))
            else lo
        )
        ax.annotate(note, (right_end, y), xytext=(10, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9.5, color=INK)  # fmt: skip
        labels.append(
            f"{row['batch_id']}\n{row['grade']}급 · 실제 Ni {row['actual_ni']:.1f} / Co {row['actual_co']:.1f} %"
        )
    ax.set_yticks(range(n - 1, -1, -1), labels)
    ax.tick_params(axis="y", length=0, labelsize=9)
    ax.tick_params(axis="x", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 10000:,.0f}만"))
    ax.set_xlabel("배치 원가 (원)")
    handles = [_dot_handle(INK2, "실제 레시피"), _dot_handle(BLUE, "추천")]
    if (back["loo_status"] != "ok").any():
        handles.append(_dot_handle(BLUE, "추천 불가 — 가장 근접한 조건", hollow=True))
    _legend_above(ax, handles)
    return _save(fig, path)


# ── 5-7 목표 함수별 합계 ────────────────────────────────────


@_styled
def totals_figure(table: pd.DataFrame, baseline: str = "cost_min", path=None) -> Figure:
    """목표 함수별 합계를 기준(baseline) 대비 차이로 그린다. table: scope 하나의 행들."""
    table = table[table["group"] == "전체"].reset_index(drop=True)
    base = table[table["variant"] == baseline]
    base = base.iloc[0] if len(base) else table.iloc[0]
    n = int(base["n"])
    fig, axes = _figure(
        9.8, 1.9 + 0.62 * len(table),
        f"목표 함수에 따른 합계 차이 — 추천이 나온 {n:,}건, '{base['label']}' 대비",
        f"기준 합계: 원가 {_won(base['cost_sum'])} · (금속 가치 - 원가) {_won(base['profit_sum'])}. "
        "막대 = 기준과의 차이 (오른쪽이 더 큼).",
        ncols=2,
    )  # fmt: skip
    panels = [
        ("cost_sum", "원가 합의 차이 (원)"),
        ("profit_sum", "(금속 가치 - 원가) 합의 차이 (원)"),
    ]
    y = np.arange(len(table))[::-1]
    diffs = {}
    for ax, (col, name) in zip(axes[0], panels):
        diff = (table[col] - base[col]).to_numpy(dtype=float)
        diffs[col] = diff
        reach = max(np.abs(diff).max(), 1.0)
        ax.set_xlim(
            -reach * 1.9 if diff.min() < 0 else -reach * 0.12,
            reach * 1.9 if diff.max() > 0 else reach * 0.12,
        )
        ax.set_ylim(-0.6, len(table) - 0.4)
        ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
        ax.set_yticks(y, table["label"] if ax is axes[0, 0] else [""] * len(table))
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:+,.0f}" if v else "0")
        )
        _panel_title(ax, name)
        for yi, d, total in zip(y, diff, table[col]):
            text = (
                "기준"
                if d == 0
                else f"{_won(d, sign=True)} ({d / abs(base[col]):+.2%})"
            )
            ax.annotate(
                text, (d, yi), xytext=(8 if d >= 0 else -8, 0), textcoords="offset points",
                ha="left" if d >= 0 else "right", va="center", fontsize=9.5, color=INK,
            )  # fmt: skip
    fig.canvas.draw()
    for ax, (col, _) in zip(axes[0], panels):
        for yi, d in zip(y, diffs[col]):
            _bar(ax, yi, d, BLUE, horizontal=True)
    return _save(fig, path)


# ── 7-1 알고리즘 비교 ───────────────────────────────────────


@_styled
def algorithm_figure(
    curve: pd.DataFrame, summary: pd.DataFrame | None = None, path=None
) -> Figure:
    """평가 횟수에 따라 해 · 최적 해를 찾은 비율. curve: algo · evals · feasible_rate · optimal_rate."""
    grid_evals = None
    if summary is not None and len(summary) and (summary["algo"] == "grid").any():
        grid_evals = int(summary.loc[summary["algo"] == "grid", "budget"].iloc[0])
    note = (
        f"Grid 는 격자 {grid_evals:,}점을 모두 평가해 두 비율이 항상 100 %다. "
        if grid_evals
        else ""
    )
    algos = [a for a in ALGO_STYLE if a in set(curve["algo"])]
    legend = [
        Line2D([], [], color=ALGO_STYLE[a][1], linewidth=2.0, marker="o", markersize=7,
               markeredgecolor=SURFACE, markeredgewidth=1.3, label=ALGO_STYLE[a][0])
        for a in algos
    ]  # fmt: skip
    fig, axes = _figure(
        10.0, 4.9,
        "격자를 다 보지 않고도 같은 답을 찾는가 — 평가 횟수별 도달 비율",
        f"{note}탐색형은 같은 격자에서 일부만 평가한다 (원료 × seed 실행의 비율).",
        ncols=2, sharey=True, legend=legend,
    )  # fmt: skip
    panels = [
        ("feasible_rate", "목표를 지키는 조건을 하나라도 찾은 비율"),
        ("optimal_rate", "Grid 와 같은 최적 조건을 찾은 비율"),
    ]
    ticks = sorted(curve["evals"].unique())
    for ax, (col, name) in zip(axes[0], panels):
        ends = []
        for algo in algos:
            line = curve[curve["algo"] == algo].sort_values("evals")
            label, color = ALGO_STYLE[algo]
            ax.plot(
                line["evals"], line[col], color=color, linewidth=2.0, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.3, solid_capstyle="round", zorder=3, label=label,
            )  # fmt: skip
            ends.append((float(line[col].iloc[-1]), float(line["evals"].iloc[-1])))
        # 끝 값 표시는 서로 떨어져 있을 때만 (겹치면 범례와 표가 대신한다)
        ys = sorted(v for v, _ in ends)
        if all(b - a >= 0.07 for a, b in zip(ys, ys[1:])):
            for value, x in ends:
                ax.annotate(
                    f"{value:.0%}", (x, value), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9.5, color=INK,
                )  # fmt: skip
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(ticks[0] * 0.8, ticks[-1] * 1.45)
        ax.set_ylim(-0.03, 1.06)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y")
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("예측 모델에 물어본 조건 수 (평가 횟수)")
        _panel_title(ax, name)
    return _save(fig, path)


# ── 7-2 파레토 프론티어 ─────────────────────────────────────


@_styled
def pareto_figure(
    result, approx=None, path=None, marks: dict | None = None, label: str = ""
) -> Figure:
    """두 목표의 파레토 프론티어. result · approx: multi_objective.ParetoResult (정답 · NSGA-II).

    marks: 이름 → (첫째 목표 값, 둘째 목표 값) — 단일 목적 추천 같은 비교 점.
    """
    ox, oy = result.objectives[0], result.objectives[1]
    front = result.front.sort_values(f"obj_{ox}")
    scope = (
        "목표를 지키는 조건"
        if result.scope == "feasible"
        else "목표에 못 미치는 조건 포함"
    )
    fig, axes = _figure(
        9.2, 5.4,
        f"{OBJECTIVE_AXIS.get(ox, ox).split(' (')[0]}와 {OBJECTIVE_AXIS.get(oy, oy).split(' (')[0]}의 "
        f"교환 관계{f' — {label}' if label else ''}",
        f"선 위의 점은 두 목표 어느 쪽으로도 다른 조건에 지지 않는 조건이다 ({scope} {result.n_candidates:,}개 중 "
        f"{len(front):,}점).",
    )  # fmt: skip
    ax = axes[0, 0]
    dense = len(front) > 40
    ax.plot(
        front[f"obj_{ox}"], front[f"obj_{oy}"], color=BLUE, linewidth=2.0, zorder=3,
        marker="o", markersize=4.5 if dense else 7, markeredgecolor=SURFACE,
        markeredgewidth=0.6 if dense else 1.3, solid_capstyle="round",
    )  # fmt: skip
    handles = [
        Line2D([], [], color=BLUE, linewidth=2.0, marker="o", markersize=6, markeredgecolor=SURFACE,
               label="프론티어 (격자 전수 계산)")
    ]  # fmt: skip
    if approx is not None and len(approx.front):
        ax.scatter(
            approx.front[f"obj_{ox}"], approx.front[f"obj_{oy}"], s=95, facecolor="none",
            edgecolor=ORANGE, linewidth=1.6, zorder=4,
        )  # fmt: skip
        handles.append(
            _dot_handle(
                ORANGE,
                f"NSGA-II 가 찾은 프론티어 ({approx.n_evals:,}회 평가)",
                hollow=True,
                size=9,
            )
        )
    if marks:
        # 이름표는 그림 안쪽으로 낸다 — 점이 아래쪽 절반에 있으면 위로, 아니면 아래로 (축 눈금과 겹치지 않게)
        lo, hi = float(front[f"obj_{oy}"].min()), float(front[f"obj_{oy}"].max())
        for i, (name, (x, y)) in enumerate(marks.items()):
            ax.scatter(
                [x],
                [y],
                marker="D",
                s=70,
                color=AQUA,
                edgecolor=SURFACE,
                linewidth=1.3,
                zorder=5,
            )
            up = y <= (lo + hi) / 2
            # 점이 붙어 있어도 지시선이 다른 이름표를 가로지르지 않게, 먼 이름표일수록 왼쪽에서 시작한다
            dx = 12 + 26 * (len(marks) - 1 - i)
            ax.annotate(
                name, (x, y), xytext=(dx, (28 + 17 * i) * (1 if up else -1)), textcoords="offset points",
                ha="left", va="bottom" if up else "top", fontsize=9.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.8, "shrinkB": 5},
            )  # fmt: skip
        handles.append(_dot_handle(AQUA, "단일 목적 추천", marker="D", size=7))
    knee = result.knee
    if knee is not None:
        x, y = float(knee[f"obj_{ox}"]), float(knee[f"obj_{oy}"])
        ax.scatter(
            [x], [y], s=150, facecolor="none", edgecolor=INK, linewidth=1.6, zorder=6
        )
        ax.annotate(
            f"무릎점  {knee['acid_l']:,.0f} L · {knee['temp_c']:g} ℃ · {knee['time_hr']:g} hr",
            (x, y), xytext=(-12, 16), textcoords="offset points", ha="right", va="bottom",
            fontsize=10, color=INK,
            arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.8, "shrinkB": 7},
        )  # fmt: skip
    for axis, name in ((ax.xaxis, ox), (ax.yaxis, oy)):
        if name in ("cost", "value"):
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        elif name == "margin":
            axis.set_major_formatter(
                FuncFormatter(lambda v, _: f"{v:+.1f}" if v else "0")
            )
    ax.set_xlabel(OBJECTIVE_AXIS.get(ox, ox))
    ax.set_ylabel(OBJECTIVE_AXIS.get(oy, oy))
    ax.grid(True)
    ax.tick_params(length=0)
    ax.margins(x=0.08, y=0.12)
    _legend_above(ax, handles)
    return _save(fig, path)
