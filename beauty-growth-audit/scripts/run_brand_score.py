"""M4 실행: 공급망 선행 신호(항상) + 브랜드 지속성 스코어카드(수집 데이터가 있을 때).

입력: data/research/(펌텍·아모레·동국), data/manual/trends/*.csv, data/manual/amazon_snapshot.csv
출력: data/processed/brand/ 아래 CSV + m4_preview.html
실행: python scripts/run_brand_score.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules import brand_score as bs  # noqa: E402
from modules import supply_signal as ss  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
QCOLOR = dict(zip(bs.QUADS, SERIES))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _layout(fig, title, subtitle, height=420):
    fig.update_layout(
        title=dict(text=f"{title}<br><span style='font-size:12px;color:{INK2}'>{subtitle}</span>",
                   font=dict(size=16, color=INK)),
        font=dict(family="Pretendard, 'Malgun Gothic', sans-serif", color=INK2, size=12),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", margin=dict(l=60, r=30, t=80, b=50),
        hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=AXIS), height=height)
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


def supply_chart(cmp: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for i, (col, name) in enumerate([("supply_yoy", "공급망 신호(펌텍 고객군 매출)"), ("yoy", "브랜드사 실적")]):
        fig.add_trace(go.Bar(x=cmp["group"] + "<br><sub>" + cmp["brand"] + "</sub>", y=cmp[col] * 100, name=name,
                             marker=dict(color=SERIES[i], cornerradius=4),
                             text=[f"{v:+.0%}" for v in cmp[col]], textposition="outside",
                             hovertemplate=f"{name}<br>%{{x}}: %{{y:.1f}}%<extra></extra>"))
    _layout(fig, "공급망 선행 신호 vs 브랜드사 실적 (3Q26 전년 대비)",
            "용기 회사 고객군별 매출이 브랜드사 매출과 같은 방향인지. 고객군 매출 = 사업부 매출 × 고객 비중(펌텍 IR)")
    fig.update_layout(barmode="group", bargap=0.3, legend=dict(orientation="h", y=-0.2))
    fig.update_yaxes(title="전년 대비 (%)")
    return fig


def quadrant_chart(df: pd.DataFrame) -> go.Figure:
    d = df[df["quad_3M"].notna()].copy()
    new = d["new_3M"].fillna(False).astype(bool) if "new_3M" in d else pd.Series(False, index=d.index)
    # 전년 검색량 0 → 증감률이 없는 '신규 관심' 브랜드는 오른쪽 끝에 따로 표시
    d["x_3M"] = d["x_3M"].where(~new, d["x_3M"].max() * 1.15)
    d["brand_ko"] = d["brand_ko"].where(~new, d["brand_ko"] + "<br>(신규 관심)")
    d["pos"] = _label_positions(d["x_3M"] * 100, np.log10(d["bsr_beauty"]), d["brand_ko"])
    fig = go.Figure()
    for q in bs.QUADS:
        g = d[d["quad_3M"] == q]
        fig.add_trace(go.Scatter(
            x=g["x_3M"] * 100, y=g["bsr_beauty"], mode="markers+text", name=q, text=g["brand_ko"],
            textposition=g["pos"].tolist(), marker=dict(size=[14 if r == "main" else 10 for r in g["role"]],
                                                         color=QCOLOR[q], line=dict(color="#ffffff", width=2)),
            hovertemplate="<b>%{text}</b><br>관심 모멘텀 %{x:.0f}%<br>아마존 순위 %{y:,}위<extra></extra>"))
    fig.add_vline(x=d["x_3M"].median() * 100, line=dict(color=AXIS, dash="dot"))
    fig.add_hline(y=10 ** (-d["y_sales"].median()), line=dict(color=AXIS, dash="dot"))
    _layout(fig, "관심 × 판매 사분면 (3M)", "가로: 구글 트렌드 관심도 전년 대비, 세로: 아마존 Beauty 순위(위로 갈수록 잘 팔림). 점선 = 중위값", 520)
    fig.update_yaxes(type="log", autorange="reversed", title="아마존 Beauty 순위 (로그)",
                     tickvals=[1, 10, 100, 1000, 10000], ticktext=["1위", "10위", "100위", "1,000위", "10,000위"])
    xs = d["x_3M"] * 100
    pad = (xs.max() - xs.min()) * 0.08
    fig.update_xaxes(title="관심 모멘텀 (%)", range=[xs.min() - pad, xs.max() + pad])
    return fig


def _label_positions(x: pd.Series, logy: pd.Series, text: pd.Series | None = None,
                     width: float = 820, height: float = 380) -> list[str]:
    """이름표 상자를 화면 픽셀로 어림해, 다른 이름표·점과 덜 겹치는 위치(위/아래/오른쪽/왼쪽)를 고른다."""
    text = text if text is not None else pd.Series("", index=x.index)
    xr = (x.max() - x.min()) * 1.16 or 1
    x0 = x.min() - (x.max() - x.min()) * 0.08
    yr = (logy.max() - logy.min()) * 1.1 or 1
    y0 = logy.min() - (logy.max() - logy.min()) * 0.05
    px = (x - x0) / xr * width
    py = (logy - y0) / yr * height                     # 세로축 뒤집힘: 순위가 클수록 아래(픽셀 큼)

    def size(t: str) -> tuple[float, float]:
        lines = str(t).split("<br>")
        w = max(sum(12 if ord(ch) > 0x1100 else 7 for ch in ln) for ln in lines)
        return w, 15 * len(lines)

    def box(i, pos):
        w, h = size(text[i])
        cx, cy = px[i], py[i]
        if pos == "top center":
            cy -= 9 + h / 2
        elif pos == "bottom center":
            cy += 9 + h / 2
        elif pos == "middle right":
            cx += 9 + w / 2
        else:
            cx -= 9 + w / 2
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    def overlap(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

    dots = [(px[j] - 6, py[j] - 6, px[j] + 6, py[j] + 6) for j in x.index]
    order = ["top center", "bottom center", "middle right", "middle left"]
    placed: list[tuple] = []
    out = {}
    # 이웃이 많은 점부터 자리를 잡는다
    crowd = {i: sum(abs(px[j] - px[i]) < 80 and abs(py[j] - py[i]) < 40 for j in x.index) for i in x.index}
    for i in sorted(x.index, key=lambda k: -crowd[k]):
        cost = {}
        for k, pos in enumerate(order):
            b = box(i, pos)
            off = (b[0] < 0) + (b[2] > width) + (b[1] < -10)       # 그림 밖으로 나가면 벌점
            cost[pos] = sum(overlap(b, o) for o in placed) + sum(overlap(b, dd) for dd in dots) + off * 500 + k
        pos = min(cost, key=cost.get)
        placed.append(box(i, pos))
        out[i] = pos
    return [out[i] for i in x.index]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    bs.OUT.mkdir(parents=True, exist_ok=True)

    pum, dk, amore = ss.load()
    demand = ss.customer_demand(pum)
    cmp = ss.compare(demand, ss.brand_side(dk, amore))
    demand.to_csv(bs.OUT / "supply_demand.csv", index=False, encoding="utf-8-sig")
    cmp.to_csv(bs.OUT / "supply_vs_brand.csv", index=False, encoding="utf-8-sig")
    print("[공급망 신호] 펌텍 고객군 매출 3Q26 YoY vs 브랜드사")
    print(cmp[["group", "brand", "supply_yoy", "yoy", "supply_dir", "brand_dir", "aligned"]].round(3).to_string(index=False))

    parts = [supply_chart(cmp).to_html(full_html=False, include_plotlyjs=True)]
    status = bs.readiness()
    score_html = ""
    if status["trends_files"] and status["snapshot_rows"]:
        cfg = bs.load_config()
        ts = bs.load_trends(anchor=cfg["anchor"])
        brands = pd.read_csv(bs.BRANDS, encoding="utf-8-sig")
        card = bs.build_scorecard(brands, bs.interest_metrics(ts, cfg["windows"]), bs.load_snapshot(), cfg)
        sens = bs.weight_sensitivity(card, cfg["weights"], cfg["sensitivity_draws"])
        mirae = pd.read_csv(ROOT / "data" / "research" / "mirae_brand_quadrant.csv", encoding="utf-8-sig")
        bench = bs.benchmark(card, mirae, list(cfg["windows"]))
        card.to_csv(bs.OUT / "scorecard.csv", index=False, encoding="utf-8-sig")
        sens.to_csv(bs.OUT / "weight_sensitivity.csv", index=False, encoding="utf-8-sig")
        bench.to_csv(bs.OUT / "benchmark_mirae.csv", index=False, encoding="utf-8-sig")
        print("\n[스코어카드]")
        print(card[["rank", "brand_ko", "x_3M", "bsr_beauty", "quad_3M", "score_100"]].round(3).to_string(index=False))
        print("\n[미래에셋 표7과 일치도]")
        print(bench.to_string(index=False))
        parts.append(quadrant_chart(card).to_html(full_html=False, include_plotlyjs=False))
        tbl = card.merge(sens[["brand_ko", "rank_p05", "rank_p95"]], on="brand_ko")
        tbl = tbl[["rank", "brand_ko", "company", "quad_3M", "quad_6M", "quad_YTD", "score_100", "rank_p05", "rank_p95"]]
        score_html = (f"<section><h2>지속성 점수 (가중치를 흔들었을 때 순위 범위 포함)</h2>"
                      f"{tbl.to_html(index=False, border=0, classes='t', float_format=lambda v: f'{v:,.0f}')}</section>"
                      f"<section><h2>미래에셋 표7(20개 브랜드)과 사분면 일치도</h2>{bench.to_html(index=False, border=0, classes='t')}</section>")
    else:
        print(f"\n[스코어카드] 수집 데이터 대기 — 구글 트렌드 파일 {status['trends_files']}개 / "
              f"아마존 순위 기록 {status['snapshot_rows']}행 (data/manual/수집가이드.md 참고)")
        score_html = (f"<section><h2>브랜드 스코어카드 — 데이터 대기</h2><p>구글 트렌드 파일 {status['trends_files']}개, "
                      f"아마존 순위 {status['snapshot_rows']}행. <code>data/manual/수집가이드.md</code> 대로 수집하면 채워집니다.</p></section>")

    tbl_cmp = cmp.assign(supply_yoy=cmp.supply_yoy * 100, yoy=cmp.yoy * 100)[
        ["group", "brand", "supply_yoy", "yoy", "gap_pp", "aligned", "source"]].rename(columns={
            "group": "고객군", "brand": "비교 브랜드사", "supply_yoy": "공급망 YoY(%)", "yoy": "브랜드사 YoY(%)",
            "gap_pp": "차이(%p)", "aligned": "방향 일치", "source": "브랜드사 출처"})
    doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>M4 미리보기 — 브랜드·공급망</title>
<style>
body{{font-family:Pretendard,'Malgun Gothic',sans-serif;background:#f9f9f9;color:#191919;padding:24px;max-width:1100px;margin:auto}}
section{{background:#fff;border:1px solid #e7e7e7;border-radius:8px;padding:16px;margin-bottom:20px}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:0}} small{{color:#666}}
table.t{{border-collapse:collapse;width:100%;font-size:13px}} .t th,.t td{{border-bottom:1px solid #e7e7e7;padding:6px 8px;text-align:right}}
.t th{{color:#666;font-weight:600}} .t td:first-child,.t th:first-child,.t td:nth-child(2){{text-align:left}}
</style></head><body>
<h1>M4 미리보기 — 브랜드 지속성 · 공급망 선행 신호</h1>
<p><small>공급망: 펌텍코리아 3Q26 IR. 브랜드사: 대신·하나증권. 관심·판매: 직접 수집(구글 트렌드, 아마존). 투자 권유 아님.</small></p>
<section>{parts[0]}{tbl_cmp.to_html(index=False, border=0, classes='t', float_format=lambda v: f'{v:,.1f}')}
<p><small>방향 판정: ±5% 이내는 보합. 방향이 다르거나 차이가 큰 고객군은 M5 종합 진단의 확인 포인트로 넘깁니다.</small></p></section>
{''.join(f'<section>{p}</section>' for p in parts[1:])}
{score_html}
</body></html>"""
    (bs.OUT / "m4_preview.html").write_text(doc, encoding="utf-8")
    print(f"\n저장: {(bs.OUT / 'm4_preview.html').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
