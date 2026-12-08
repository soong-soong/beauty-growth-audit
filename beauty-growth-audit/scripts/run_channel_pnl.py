"""M3 실행: 채널 손익 기본값·시나리오·민감도·채널 전환 브리지 계산 + 미리보기 HTML.

입력: data/model/m3_channels.csv, data/model/m3_params.csv
출력: data/processed/channel/ 아래 CSV 5개 + m3_preview.html
실행: python scripts/run_channel_pnl.py
"""
import html
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.channel_pnl import (OUT, bridge, load_inputs, overseas_sensitivity, run,  # noqa: E402
                                 run_scenarios, tornado)

SRC, DST = "홈쇼핑", "미국 B2C(아마존·틱톡샵)"
DST2 = "미국 B2B(얼타·코스트코 등)"
SERIES = ["#257de0", "#f47230", "#00b894"]
POS, NEG, TOTAL = "#00b894", "#e5484d", "#666666"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TYPE_COLOR = {"출처 있음": "#2370cd", "리포트 추정": "#9dc8f7", "본인 가정": "#f2a600"}


def _layout(fig: go.Figure, title: str, subtitle: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=f"{title}<br><span style='font-size:12px;color:{INK2}'>{subtitle}</span>",
                   font=dict(size=16, color=INK)),
        font=dict(family="Pretendard, 'Malgun Gothic', sans-serif", color=INK2, size=12),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", margin=dict(l=60, r=30, t=80, b=50),
        hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=AXIS), height=height)
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


def channel_chart(t: pd.DataFrame) -> go.Figure:
    d = t[t["revenue"] > 0].sort_values("cm_ratio")
    fig = go.Figure(go.Bar(
        x=d["cm_ratio"] * 100, y=d["channel"], orientation="h", marker=dict(color=SERIES[0], cornerradius=4),
        text=[f"{v:.0f}%" for v in d["cm_ratio"] * 100], textposition="outside",
        customdata=d[["revenue", "contribution"]].values,
        hovertemplate="<b>%{y}</b><br>공헌이익률 %{x:.1f}%<br>매출 %{customdata[0]:.1f} · 공헌이익 %{customdata[1]:.1f} 십억원<extra></extra>"))
    return _layout(fig, "채널별 공헌이익률 (기본 가정, 2025 매출 기준)",
                   "매출 100원을 팔았을 때 원가·수수료·광고·물류·관세를 빼고 남는 돈", 420)


def sensitivity_chart(s: pd.DataFrame, dst: str) -> go.Figure:
    fig = go.Figure()
    for i, fx in enumerate(sorted(s["fx_usd"].unique())):
        g = s[s["fx_usd"] == fx]
        fig.add_trace(go.Scatter(x=g["shift_pp"], y=g["op_margin"] * 100, name=f"원/달러 {fx:,.0f}원",
                                 mode="lines+markers", line=dict(color=SERIES[i], width=2),
                                 marker=dict(size=8, line=dict(color="#ffffff", width=2)),
                                 hovertemplate=f"원/달러 {fx:,.0f}<br>%{{x}}%p 이동 → 영업이익률 %{{y:.1f}}%<extra></extra>"))
    _layout(fig, f"홈쇼핑 → {dst} 비중 이동 시 화장품 영업이익률",
            "가로축: 전체 매출 중 홈쇼핑에서 옮긴 비중(%p). 원화가 강해져도(1,300원) 해외 확대가 이익인지 확인", 420)
    fig.update_xaxes(title="옮긴 비중 (%p)")
    fig.update_yaxes(title="영업이익률 (%)")
    fig.update_layout(legend=dict(orientation="h", y=-0.2))
    return fig


def bridge_chart(b: pd.DataFrame) -> go.Figure:
    measure = ["absolute" if k == "total" else "relative" for k in b["kind"]]
    fig = go.Figure(go.Waterfall(
        x=b["item"], y=b["value"], measure=measure,
        text=[f"{v:+.1f}" if k == "delta" else f"{v:.1f}" for v, k in zip(b["value"], b["kind"])],
        textposition="outside", connector=dict(line=dict(color=AXIS, width=1)),
        increasing=dict(marker=dict(color=POS)), decreasing=dict(marker=dict(color=NEG)),
        totals=dict(marker=dict(color=TOTAL)),
        hovertemplate="%{x}: %{y:.2f} 십억원<extra></extra>"))
    a = b.attrs
    return _layout(fig, f"채널 전환 손익 브리지: {a['src']} {a['share_pp']:.0f}%p → {a['dst']}",
                   f"옮긴 매출 {a['moved_bn']:.1f}십억원. 초록 = 공헌이익 증가, 빨강 = 감소 (단위: 십억원)", 420)


def tornado_chart(tor: pd.DataFrame, n: int = 12) -> go.Figure:
    d = tor.head(n).iloc[::-1]
    labels = [f"{l} ({s})" for l, s in zip(d["label"], d["source_type"])]
    fig = go.Figure()
    for side, col, name in [("delta_low", SERIES[0], "낮은 값"), ("delta_high", SERIES[1], "높은 값")]:
        val = d["low_value"] if side == "delta_low" else d["high_value"]
        fig.add_trace(go.Bar(y=labels, x=d[side], orientation="h", name=name, marker=dict(color=col),
                             customdata=val, hovertemplate="%{y}<br>가정값 %{customdata} → 공헌이익 %{x:+.2f} 십억원<extra></extra>"))
    _layout(fig, "어떤 가정이 결과를 가장 크게 흔드나 (민감도)",
            "가정 하나만 범위 끝으로 바꿨을 때 화장품 공헌이익 변화(십억원). 괄호 = 근거 수준 → 위쪽 '본인 가정'부터 확인 필요", 520)
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=-0.12), margin=dict(l=330))
    return fig


def _fmt_table(df: pd.DataFrame, cols: dict) -> str:
    d = df[list(cols)].rename(columns=cols)
    return d.to_html(index=False, float_format=lambda v: f"{v:,.1f}", classes="t", border=0)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    ch, pr = load_inputs()
    t, s = run(ch, pr)
    sc = run_scenarios(ch, pr)
    tor = tornado(ch, pr)
    sens = pd.concat([overseas_sensitivity(ch, pr, SRC, d, [1300, 1342, 1500]).assign(dst=d) for d in (DST, DST2)])
    br = bridge(ch, pr, 10, SRC, DST)
    br2 = bridge(ch, pr, 10, SRC, DST2)

    t.to_csv(OUT / "channel_pnl_base.csv", index=False, encoding="utf-8-sig")
    sc.to_csv(OUT / "scenarios.csv", index=False, encoding="utf-8-sig")
    tor.to_csv(OUT / "tornado.csv", index=False, encoding="utf-8-sig")
    sens.to_csv(OUT / "overseas_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.concat([br.assign(dst=DST), br2.assign(dst=DST2)]).to_csv(OUT / "bridge.csv", index=False, encoding="utf-8-sig")

    print(f"[기본] 매출 {s['revenue']:.1f} · 공헌이익 {s['contribution']:.1f} ({s['cm_ratio']:.1%}) · "
          f"고정비 {s['fixed_cost']:.1f} · 영업이익 {s['operating_profit']:.1f} ({s['op_margin']:.1%}) · "
          f"손익분기 매출 {s['breakeven_revenue']:.1f} 십억원")
    print(sc[["scenario", "revenue", "contribution", "cm_ratio", "operating_profit", "op_margin"]].round(3).to_string(index=False))
    print("\n민감도 상위 8개")
    print(tor.head(8)[["label", "source_type", "low_value", "high_value", "delta_low", "delta_high"]].round(2).to_string(index=False))
    print("\n브리지(홈쇼핑 10%p → 미국 B2C)")
    print(br[["item", "value"]].round(2).to_string(index=False))

    srcs = pr["source_type"].value_counts()
    parts = [channel_chart(t).to_html(full_html=False, include_plotlyjs=True)]
    for f in (sensitivity_chart(sens[sens.dst == DST], DST), sensitivity_chart(sens[sens.dst == DST2], DST2),
              bridge_chart(br), bridge_chart(br2), tornado_chart(tor)):
        parts.append(f.to_html(full_html=False, include_plotlyjs=False))
    sc_tbl = sc.assign(cm_ratio=sc.cm_ratio * 100, op_margin=sc.op_margin * 100, overseas_share=sc.overseas_share * 100)
    pr_tbl = pr[pr["key"] != "base_revenue_bn"]
    chips = " · ".join(f"<span style='color:{TYPE_COLOR.get(k, INK)}'>■</span> {html.escape(k)} {v}개" for k, v in srcs.items())
    doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>M3 미리보기 — 채널 손익</title>
<style>
body{{font-family:Pretendard,'Malgun Gothic',sans-serif;background:#f9f9f9;color:#191919;padding:24px;max-width:1100px;margin:auto}}
section{{background:#fff;border:1px solid #e7e7e7;border-radius:8px;padding:16px;margin-bottom:20px}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:0}} small{{color:#666}}
.kpi{{display:flex;gap:16px;flex-wrap:wrap}} .kpi div{{flex:1;min-width:150px;border:1px solid #e7e7e7;border-radius:8px;padding:12px}}
.kpi b{{display:block;font-size:24px;color:#191919}} .kpi span{{font-size:12px;color:#666}}
table.t{{border-collapse:collapse;width:100%;font-size:13px}} .t th,.t td{{border-bottom:1px solid #e7e7e7;padding:6px 8px;text-align:right}}
.t th{{color:#666;font-weight:600}} .t td:first-child,.t th:first-child{{text-align:left}}
</style></head><body>
<h1>M3 미리보기 — 디케이센텔리안 화장품 채널 손익</h1>
<p><small>2025 화장품 매출 217.3십억원(리포트 재구성)을 채널별로 나누고, 공정위·IR·증권사 근거와 본인 가정을 합쳐 계산. 금액 단위 십억원. 투자 권유 아님.</small></p>
<section><div class="kpi">
<div><span>화장품 공헌이익률</span><b>{s['cm_ratio']:.1%}</b><span>공헌이익 {s['contribution']:.1f}</span></div>
<div><span>추정 영업이익률</span><b>{s['op_margin']:.1%}</b><span>고정비 {s['fixed_cost']:.1f} 차감 (회사 목표 OPM 10%대 중반)</span></div>
<div><span>손익분기 매출</span><b>{s['breakeven_revenue']:.0f}</b><span>현재 매출 {s['revenue']:.1f}</span></div>
<div><span>해외 매출 비중</span><b>{s['overseas_share']:.1%}</b><span>2025 기준</span></div>
</div></section>
<section>{parts[0]}</section>
<section><h2>시나리오 (보수 = 모든 가정이 불리한 쪽, 낙관 = 유리한 쪽)</h2>
{_fmt_table(sc_tbl, {"scenario": "시나리오", "revenue": "매출", "contribution": "공헌이익", "cm_ratio": "공헌이익률(%)", "operating_profit": "영업이익", "op_margin": "영업이익률(%)"})}
<p><small>극단 조합이라 실제 범위는 이보다 좁을 가능성이 큽니다.</small></p></section>
<section>{parts[1]}</section><section>{parts[2]}</section>
<section>{parts[3]}</section><section>{parts[4]}</section>
<section>{parts[5]}</section>
<section><h2>가정 목록 ({chips})</h2>
{_fmt_table(pr_tbl, {"label": "가정", "base": "기본", "low": "낮음", "high": "높음", "unit": "단위", "source_type": "근거", "memo": "메모", "fact_ids": "근거 ID"})}
</section></body></html>"""
    (OUT / "m3_preview.html").write_text(doc, encoding="utf-8")
    print(f"\n저장: {(OUT / 'm3_preview.html').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
