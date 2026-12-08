"""M2 결과 미리보기 HTML (Streamlit 통합 전 확인용).

1. 기업별 '사업의 내용' 전년 대비 유사도 추이 (낮을수록 많이 바꿈)
2. 메인 케이스 연도별 변화 문장 수 × LLM 카테고리 히트맵
3. 메인 케이스 주요 변화 문장 표 (규칙·LLM 분류 + DART 원문 링크)

실행: python scripts/make_m2_preview.py  →  data/processed/disclosure/m2_preview.html
"""
import html
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.llm_classify import CATEGORIES, OUT, load_llm_labels  # noqa: E402

# 기본 팔레트(dataviz 기준 범주색 순서 고정). 기업 → 색은 기업에 고정되어 순위와 무관.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
BLUE_SEQ = ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _layout(fig: go.Figure, title: str, subtitle: str) -> None:
    fig.update_layout(
        title=dict(text=f"{title}<br><span style='font-size:12px;color:{INK2}'>{subtitle}</span>",
                   font=dict(size=16, color=INK)),
        font=dict(family="Pretendard, 'Malgun Gothic', sans-serif", color=INK2, size=12),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", margin=dict(l=60, r=30, t=80, b=50),
        hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=AXIS),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)


def similarity_chart(sim: pd.DataFrame) -> go.Figure:
    d = sim[(sim["section"] == "사업의 내용")].copy()
    d["x"] = d.apply(lambda r: r["period"] + (" (3Q)" if r["comparison"] != "연간" else ""), axis=1)
    d = d[d["comparison"].isin(["연간", "분기(전년동기)"])]
    order = sorted(d["x"].unique())
    fig = go.Figure()
    companies = list(dict.fromkeys(d.sort_values("role", key=lambda s: s.ne("main"))["company"]))
    for i, c in enumerate(companies):
        g = d[d["company"] == c].set_index("x").reindex(order).reset_index()
        main = (g["role"] == "main").any()
        fig.add_trace(go.Scatter(
            x=g["x"], y=g["cos_char"], name=c, mode="lines+markers",
            line=dict(color=SERIES[i % len(SERIES)], width=3 if main else 2),
            marker=dict(size=9 if main else 8, line=dict(color="#ffffff", width=2)),
            opacity=1 if main else 0.75,
            customdata=g[["prev_period", "cos_word", "sent_new", "sent_deleted"]].values,
            hovertemplate=(f"<b>{c}</b> %{{x}}<br>문자 유사도 %{{y:.2f}} · 단어 유사도 %{{customdata[1]:.2f}}"
                           "<br>비교 기준 %{customdata[0]} · 신규 %{customdata[2]}문장 / 삭제 %{customdata[3]}문장"
                           "<extra></extra>")))
    _layout(fig, "사업의 내용 — 전년 대비 문구 유사도",
            "1에 가까울수록 작년 문구를 그대로 둔 것, 낮을수록 많이 고쳐 쓴 것 (문자 2~4gram TF-IDF 코사인, 숫자는 0으로 정규화)")
    fig.update_yaxes(range=[0.3, 1.02], title="코사인 유사도")
    # '2022.12' 같은 기간 문자열을 숫자로 읽어 2022.5 눈금이 생기지 않도록 범주형 축으로 고정
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=order)
    fig.update_layout(legend=dict(orientation="h", y=-0.15), height=460)
    return fig


def heatmap(df: pd.DataFrame, company: str) -> go.Figure:
    d = df[(df["company"] == company) & (df["section"] == "사업의 내용") & (df["comparison"] == "연간")]
    pv = pd.crosstab(d["llm_category"], d["period"]).reindex(CATEGORIES, fill_value=0)
    fig = go.Figure(go.Heatmap(
        z=pv.values, x=pv.columns, y=pv.index, colorscale=[[i / 7, c] for i, c in enumerate(BLUE_SEQ)],
        xgap=2, ygap=2, text=pv.values, texttemplate="%{text}",
        hovertemplate="%{y} · %{x}<br>변화 문장 %{z}개<extra></extra>", colorbar=dict(title="문장 수")))
    _layout(fig, f"{company} — 연도별 변화 문장의 주제 (LLM 분류)",
            "사업의 내용 섹션, 신규·변경·삭제 문장 합계. 2022년은 보고서 전면 개편으로 변화가 몰림")
    fig.update_layout(height=360)
    return fig


def key_table(df: pd.DataFrame, company: str) -> str:
    d = df[(df["company"] == company) & (df["llm_category"] != "기타")].copy()
    d = d.sort_values(["period", "llm_category"], ascending=[False, True])
    rows = []
    for _, r in d.iterrows():
        risk = "⚠ 위험" if str(r["llm_risk"]).lower() in ("true", "1") else ""
        agree = "" if r["rule_category"] == r["llm_category"] else f"<span class='diff'>규칙: {html.escape(r['rule_category'])}</span>"
        rows.append(
            f"<tr><td>{r['period']}<br><small>{html.escape(r['comparison'])} · {html.escape(r['section'])}</small></td>"
            f"<td>{r['change_type']}</td><td>{html.escape(r['llm_category'])} {risk}<br>{agree}</td>"
            f"<td>{html.escape(r['sentence'])}<br><small>{html.escape(str(r['llm_reason']))}</small></td>"
            f"<td><a href='{r['source_url']}' target='_blank'>DART</a></td></tr>")
    return ("<table><thead><tr><th>시점</th><th>유형</th><th>분류</th><th>문장 · 분류 이유</th><th>원문</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sim = pd.read_csv(OUT / "doc_similarity.csv", dtype={"stock_code": str, "period": str, "prev_period": str})
    changes = pd.read_csv(OUT / "changes.csv", dtype={"stock_code": str, "period": str, "prev_period": str})
    df = changes.merge(load_llm_labels(), on="change_id", how="inner")
    main_co = changes.loc[changes["role"] == "main", "company"].iloc[0]
    agree = pd.read_csv(OUT / "agreement.csv") if (OUT / "agreement.csv").exists() else pd.DataFrame()

    parts = [similarity_chart(sim).to_html(full_html=False, include_plotlyjs=True),
             heatmap(df, main_co).to_html(full_html=False, include_plotlyjs=False)]
    agree_html = agree.astype(object).fillna("-").to_html(index=False, classes="agree") if not agree.empty else ""
    doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<title>M2 미리보기 — 공시 변화 탐지</title>
<style>
body{{font-family:Pretendard,'Malgun Gothic',sans-serif;background:#f9f9f9;color:#191919;margin:0;padding:24px;max-width:1100px;margin:auto}}
section{{background:#fff;border:1px solid #e7e7e7;border-radius:8px;padding:16px;margin-bottom:20px}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:0}} small{{color:#666}}
table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{border-bottom:1px solid #e7e7e7;padding:6px 8px;text-align:left;vertical-align:top}}
th{{color:#666;font-weight:600}} .diff{{color:#666;font-size:12px}} a{{color:#2370cd}}
</style></head><body>
<h1>M2 미리보기 — 공시 변화 탐지 (Lazy Prices 방식)</h1>
<p><small>출처: 금융감독원 DART OpenAPI 사업·분기보고서 원문. LLM 분류는 claude-opus-5-5 (Claude Code 세션, prompts/classify_changes.md v1). 투자 권유 아님.</small></p>
<section>{parts[0]}</section>
<section>{parts[1]}</section>
<section><h2>분류 일치도 (규칙 vs LLM vs 사람)</h2>
<p><small>kappa 해석: Landis &amp; Koch (1977). 사람 라벨은 label_sheet.csv 작성 후 채워집니다.</small></p>{agree_html}</section>
<section><h2>{main_co} — 주요 변화 문장 (LLM이 '기타'가 아니라고 본 문장)</h2>{key_table(df, main_co)}</section>
</body></html>"""
    out = OUT / "m2_preview.html"
    out.write_text(doc, encoding="utf-8")
    print(f"저장: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
