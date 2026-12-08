"""M6 결과보고서용 차트 내보내기.

출력: docs/charts/report_charts.html — 보고서 그림 9개를 한 페이지에 모음.
      각 차트 오른쪽 위 카메라 아이콘을 누르면 그림 번호 이름(fig01_….png, 2배 해상도)으로 저장된다.
      kaleido 가 설치돼 있으면 docs/charts/*.png 도 자동 저장 (없으면 건너뜀).
실행: python scripts/export_charts.py
API·DART 호출 없음 (저장된 파일만 읽음).
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import channel_pnl as cp  # noqa: E402
from modules import supply_signal as ss  # noqa: E402
from scripts.make_m2_preview import similarity_chart  # noqa: E402
from scripts.run_brand_score import quadrant_chart, supply_chart  # noqa: E402
from scripts.run_channel_pnl import _layout, bridge_chart, channel_chart, tornado_chart  # noqa: E402

OUT = ROOT / "docs" / "charts"
DISC = ROOT / "data" / "processed" / "disclosure"
DIAG = ROOT / "data" / "processed" / "diagnosis"
BRAND = ROOT / "data" / "processed" / "brand"
SRC, DST = "홈쇼핑", "미국 B2C(아마존·틱톡샵)"
COMPANY = "디케이센텔리안"
SERIES = ["#257de0", "#f47230", "#00b894"]


def _csv(path: Path, **kw) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949", **kw)


def agreement_chart(agr: pd.DataFrame) -> go.Figure:
    d = agr[agr["대상"] == "라벨 시트 50문장"]
    pairs = ["사람 vs LLM", "사람 vs 규칙", "규칙 vs LLM"]
    fig = go.Figure()
    for i, item in enumerate(["카테고리", "위험 여부"]):
        g = d[d["항목"] == item].set_index("비교").reindex(pairs)
        fig.add_trace(go.Bar(x=pairs, y=g["kappa"], name=item, marker=dict(color=SERIES[i], cornerradius=4),
                             text=[f"{v:.2f}" for v in g["kappa"]], textposition="outside",
                             customdata=g["accuracy"] * 100,
                             hovertemplate=f"{item} · %{{x}}<br>kappa %{{y:.2f}} · 단순 일치 %{{customdata:.0f}}%<extra></extra>"))
    _layout(fig, "누가 사람 판단에 가장 가까운가 (Cohen's kappa, 50문장)",
            "kappa = 우연히 맞은 몫을 뺀 일치도. 0.6 이상 '상당한 일치'. 규칙은 위험 문장을 하나도 잡지 못함(0.00)", 420)
    fig.update_layout(barmode="group", bargap=0.3, legend=dict(orientation="h", y=-0.15))
    fig.update_yaxes(title="kappa", range=[0, 0.8])
    return fig


def scenario_chart(sc: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Bar(x=sc["scenario"], y=sc["op_margin"] * 100,
                           marker=dict(color=["#e5484d", "#666666", "#00b894"], cornerradius=4),
                           text=[f"{v:.1%}" for v in sc["op_margin"]], textposition="outside",
                           hovertemplate="%{x}: 영업이익률 %{y:.1f}%<extra></extra>"))
    _layout(fig, "시나리오별 화장품 영업이익률", "보수 = 모든 가정이 불리한 끝, 낙관 = 모든 가정이 유리한 끝", 380)
    fig.update_yaxes(title="영업이익률 (%)")
    return fig


def _side_labels(x: pd.Series, y: pd.Series, gap: float) -> list[str]:
    """같은 x 에서 y 가 gap 이내로 붙은 점은 이름표를 왼쪽/오른쪽으로 번갈아 둔다."""
    pos = ["top center"] * len(x)
    for v in x.unique():
        idx = [i for i in y[x == v].sort_values().index]
        for a, b in zip(idx, idx[1:]):
            if abs(y[a] - y[b]) < gap:
                pos[list(x.index).index(a)] = "middle left"
                pos[list(x.index).index(b)] = "middle right"
    return pos


def backtest_chart(bt: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=bt["signal_score"], y=bt["revenue_cagr"] * 100, mode="markers+text", text=bt["company"],
        textposition=_side_labels(bt["signal_score"], bt["revenue_cagr"] * 100, 6),
        marker=dict(size=[14 if c == COMPANY else 10 for c in bt["company"]], color=SERIES[0],
                    line=dict(color="#ffffff", width=2)),
        hovertemplate="<b>%{text}</b><br>신호 점수 %{x}<br>매출 CAGR %{y:.1f}%<extra></extra>"))
    _layout(fig, "2023 공시 신호 점수 vs 2023→2025 매출 연평균 성장률 (탐색적)",
            "신호 점수 = D1~D3 신호(초록 +1, 노랑 0, 빨강 −1)의 합. 6개 회사, DART 주요계정", 420)
    fig.update_xaxes(title="신호 점수", dtick=1, range=[bt["signal_score"].min() - 0.6, bt["signal_score"].max() + 0.6])
    fig.update_yaxes(title="매출 CAGR (%)")
    return fig


def build() -> list[tuple[str, str, go.Figure]]:
    sim = _csv(DISC / "doc_similarity.csv", dtype={"stock_code": str, "period": str, "prev_period": str})
    agr = _csv(DISC / "agreement.csv")
    ch, pr = cp.load_inputs()
    base_t, _ = cp.run(ch, pr)
    pum, dk, amore = ss.load()
    cmp = ss.compare(ss.customer_demand(pum), ss.brand_side(dk, amore))
    card = _csv(BRAND / "scorecard.csv")
    bt = _csv(DIAG / "backtest.csv")
    return [
        ("fig01_disclosure_similarity", "그림 1. 사업의 내용 전년 대비 문구 유사도", similarity_chart(sim)),
        ("fig02_label_agreement", "그림 2. 사람·LLM·규칙 분류 일치도", agreement_chart(agr)),
        ("fig03_channel_margin", "그림 3. 채널별 공헌이익률", channel_chart(base_t)),
        ("fig04_scenarios", "그림 4. 시나리오별 영업이익률", scenario_chart(cp.run_scenarios(ch, pr))),
        ("fig05_channel_bridge", "그림 5. 홈쇼핑 10%p → 미국 B2C 전환 손익 브리지", bridge_chart(cp.bridge(ch, pr, 10, SRC, DST))),
        ("fig06_tornado", "그림 6. 결과를 가장 크게 흔드는 가정", tornado_chart(cp.tornado(ch, pr), 10)),
        ("fig07_brand_quadrant", "그림 7. 관심 × 판매 사분면 (21개 브랜드)", quadrant_chart(card)),
        ("fig08_supply_signal", "그림 8. 공급망 선행 신호 vs 브랜드사 실적", supply_chart(cmp)),
        ("fig09_backtest", "그림 9. 사후검증: 2023 신호 vs 이후 매출 성장", backtest_chart(bt)),
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figs = build()
    blocks = []
    for i, (name, caption, fig) in enumerate(figs):
        fig.update_layout(width=1000)
        config = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "filename": name, "scale": 2}}
        blocks.append(f"<section><h2>{html.escape(caption)}</h2>"
                      + fig.to_html(full_html=False, include_plotlyjs=(i == 0), config=config) + "</section>")
    page = ("<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>결과보고서 차트</title>"
            "<style>body{font-family:'Malgun Gothic',sans-serif;max-width:1040px;margin:24px auto;color:#191919}"
            "h1{font-size:22px}h2{font-size:16px;margin-top:36px}p{color:#666}section{border-top:1px solid #e7e7e7}</style>"
            "</head><body><h1>결과보고서 차트 모음</h1>"
            "<p>각 차트에 마우스를 올리면 오른쪽 위에 나오는 카메라 아이콘(Download plot as a png)을 누르면 "
            "그림 번호 이름으로 PNG(2배 해상도)가 저장됩니다.</p>" + "".join(blocks) + "</body></html>")
    (OUT / "report_charts.html").write_text(page, encoding="utf-8")
    print(f"저장: {OUT / 'report_charts.html'} (차트 {len(figs)}개)")
    try:
        import kaleido  # noqa: F401
    except ImportError:
        print("kaleido 없음 → PNG 자동 저장은 건너뜀 (HTML의 카메라 아이콘으로 저장)")
        return
    for name, _, fig in figs:
        fig.write_image(OUT / f"{name}.png", scale=2)
    print(f"PNG {len(figs)}개 저장")


if __name__ == "__main__":
    main()
