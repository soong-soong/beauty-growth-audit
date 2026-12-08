"""K-뷰티 성장 지속성 교차검증 진단기 — Streamlit 통합 화면 (M5).

데모 모드: 저장된 파일(data/)만 읽는다. API·DART 호출 없음 → 키 없이 배포 가능.
실행: streamlit run app.py
데이터를 새로 만들려면 로컬에서 scripts/ 의 run_*.py 를 순서대로 실행한다(README 참고).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from modules import brand_score as bs  # noqa: E402
from modules import channel_pnl as cp  # noqa: E402
from modules import diagnosis as dg  # noqa: E402
from modules import memo as mm  # noqa: E402
from modules import supply_signal as ss  # noqa: E402
from modules.llm_classify import load_llm_labels  # noqa: E402
from scripts.export_charts import agreement_chart, backtest_chart, scenario_chart  # noqa: E402
from scripts.make_m2_preview import heatmap, similarity_chart  # noqa: E402
from scripts.run_brand_score import quadrant_chart, supply_chart  # noqa: E402
from scripts.run_channel_pnl import _layout, bridge_chart, channel_chart, tornado_chart  # noqa: E402

DIAG = ROOT / "data" / "processed" / "diagnosis"
DISC = ROOT / "data" / "processed" / "disclosure"
BRAND = ROOT / "data" / "processed" / "brand"
RESEARCH = ROOT / "data" / "research"
SRC, DST = "홈쇼핑", "미국 B2C(아마존·틱톡샵)"
COMPANY = "디케이센텔리안"

st.set_page_config(page_title="K-뷰티 성장 지속성 진단기", page_icon="🔎", layout="wide")


# ---------------- 데이터 읽기 (캐시) ----------------
def _csv(path: Path, **kw) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949", **kw)


@st.cache_data
def load_diagnosis():
    return (_csv(DIAG / "signals.csv"), _csv(DIAG / "threshold_sensitivity.csv"), _csv(DIAG / "checklist.csv"),
            json.loads((DIAG / "summary.json").read_text(encoding="utf-8")))


@st.cache_data
def load_memo():
    return mm.load_checked()


@st.cache_data
def load_disclosure():
    sim = _csv(DISC / "doc_similarity.csv", dtype={"stock_code": str, "period": str, "prev_period": str})
    ch = _csv(DISC / "changes.csv", dtype={"stock_code": str, "period": str, "prev_period": str})
    labeled = ch.merge(load_llm_labels(), on="change_id", how="inner")
    return sim, ch, labeled


@st.cache_data
def load_channel():
    return cp.load_inputs()


@st.cache_data
def load_brand():
    card = _csv(BRAND / "scorecard.csv")
    bench = _csv(BRAND / "benchmark_mirae.csv") if (BRAND / "benchmark_mirae.csv").exists() else pd.DataFrame()
    pum, dk, amore = ss.load()
    cmp = ss.compare(ss.customer_demand(pum), ss.brand_side(dk, amore))
    return card, bench, cmp


@st.cache_data
def load_backtest():
    return _csv(DIAG / "backtest.csv"), json.loads((DIAG / "backtest_summary.json").read_text(encoding="utf-8"))


# ---------------- 사이드바 ----------------
with st.sidebar:
    st.markdown("### 🔎 성장 지속성 진단기")
    st.caption("주 사례: 디케이센텔리안(086450) · 센텔리안24")
    st.success("데모 모드 — 저장된 데이터만 사용합니다. API·DART 호출 없음.", icon="💾")
    st.markdown(
        "**4개 축을 서로 맞춰 봅니다**\n\n"
        "- **말**: 공시 문장이 어떻게 바뀌었나\n"
        "- **숫자**: 채널별로 실제 남는 돈\n"
        "- **시장**: 미국 소비자 관심·판매 순위\n"
        "- **공급망**: 용기 회사 고객 수요\n")
    st.divider()
    st.caption("⚠️ " + mm.DISCLAIMER)

st.title("K-뷰티 성장 지속성 교차검증 진단기")
st.caption("회사가 말하는 성장 이야기(공시)를 숫자·시장·공급망 데이터로 교차검증합니다. 기준일 2026-12-08.")

tabs = st.tabs(["① 진단 요약", "② 공시 변화 (말)", "③ 채널 손익 (숫자)", "④ 브랜드·공급망 (시장)", "⑤ 사후검증", "⑥ 데이터·출처"])

# ================= ① 진단 요약 =================
with tabs[0]:
    sig, sens, chk, summ = load_diagnosis()
    c = summ["counts"]
    k = st.columns(4)
    k[0].metric("🟢 양호", c.get("green", 0))
    k[1].metric("🟡 주의", c.get("yellow", 0))
    k[2].metric("🔴 경고", c.get("red", 0))
    k[3].metric("⚪ 데이터 없음", c.get("gray", 0))

    st.markdown("#### 축별 신호")
    ax = st.columns(len(summ["axes"]))
    for col, (name, light) in zip(ax, summ["axes"].items()):
        col.markdown(f"<div style='text-align:center;font-size:28px'>{dg.LIGHT_ICON[light]}</div>"
                     f"<div style='text-align:center'><b>{name}</b><br><small>{dg.LIGHT_KO[light]}</small></div>",
                     unsafe_allow_html=True)
    st.caption("축 안에 빨강이 하나라도 있으면 빨강, 노랑이 있으면 노랑. 규칙은 config/diagnosis_rules.yaml 에서 바꿀 수 있습니다.")

    st.markdown("#### 신호등 14개 — 값 · 근거 · 출처")
    view = sig[["icon", "axis", "id", "name", "value_text", "robust", "threshold", "evidence", "source"]].rename(columns={
        "icon": "", "axis": "축", "id": "ID", "name": "신호", "value_text": "값", "robust": "임계값 ±20%",
        "threshold": "기준", "evidence": "근거", "source": "출처"})
    st.dataframe(view, hide_index=True, width="stretch", height=530,
                 column_config={"근거": st.column_config.TextColumn(width="large")})
    st.caption("임계값 ±20%: 기준선을 ±20% 옮겨도 색이 그대로면 '견고', 바뀌면 '경계'(기준선 근처라 해석 주의).")

    x = sig[sig["axis"] == "교차검증"]
    st.markdown("#### 교차검증 — 말과 데이터가 어긋나는 곳")
    for r in x.itertuples():
        with st.container(border=True):
            st.markdown(f"{r.icon} **{r.name}** → **{r.value_text}**")
            st.caption(r.evidence)
            st.caption(f"의미: {r.meaning}")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### 다음 분기 체크리스트")
        st.dataframe(chk, hide_index=True, width="stretch", height=530)
    with right:
        st.markdown("#### 임계값 민감도")
        st.caption("기준선을 −40% ~ +40% 옮겼을 때 신호 색. 색이 자주 바뀌는 줄은 결론을 단정하면 안 되는 신호입니다.")
        st.dataframe(sens, hide_index=True, width="stretch", height=360)

    st.markdown("#### AI 애널리스트 메모 · 레드팀 반론")
    memo = load_memo()
    if memo is None:
        st.info("메모 대조 결과가 없습니다. `python scripts/run_diagnosis.py` 를 먼저 실행하세요.")
    else:
        ok = [s for s in memo["sentences"] if s["verified"]]
        st.caption(f"모든 문장은 공시 원문 인용을 붙여야 하고, 코드가 원문·신호값과 글자 단위로 대조합니다. "
                   f"통과 {len(ok)}/{len(memo['sentences'])}문장 · 통과하지 못한 문장은 숨김. 작성: {memo['author']}")
        for part, title in [("memo", "📝 메모"), ("red_team", "🛡️ 레드팀 반론 (메모를 반박)")]:
            st.markdown(f"**{title}**")
            for s in memo["sentences"]:
                if s["part"] != part:
                    continue
                if not s["verified"]:
                    st.warning(f"검증 실패로 숨김: {', '.join(s['problems'])}")
                    continue
                with st.expander(f"✅ {s['text']}"):
                    st.markdown(f"> “{s['quote']}”")
                    st.caption(f"{s['source_company']} · {s['source_period']} {s['source_section']} · "
                               f"[DART 원문]({s['source_url']})")
                    if s.get("numbers"):
                        st.caption("숫자 대조: " + ", ".join(f"{n['text']} = 신호 {n['signal']}" for n in s["numbers"]))
        st.warning(f"⚠️ {memo['disclaimer']}")

# ================= ② 공시 변화 =================
with tabs[1]:
    sim, changes, labeled = load_disclosure()
    st.plotly_chart(similarity_chart(sim), width="stretch")
    st.plotly_chart(agreement_chart(_csv(DISC / "agreement.csv")), width="stretch")
    st.caption("사람이 블라인드로 라벨을 붙인 50문장 기준. LLM 분류는 규칙보다 사람 판단에 가깝고, 규칙은 위험 문장을 잡지 못했습니다.")
    comp = st.selectbox("회사", sorted(labeled["company"].unique()), index=0)
    if (labeled["company"] == comp).any():
        st.plotly_chart(heatmap(labeled, comp), width="stretch")
    st.markdown("#### 변화 문장 찾아보기")
    f1, f2, f3 = st.columns(3)
    c_sel = f1.selectbox("회사 ", sorted(changes["company"].unique()), index=sorted(changes["company"].unique()).index(COMPANY))
    p_sel = f2.selectbox("시점", sorted(changes["period"].unique(), reverse=True))
    cat_sel = f3.multiselect("주제(규칙 분류)", sorted(changes["rule_category"].unique()),
                             default=[x for x in sorted(changes["rule_category"].unique()) if x != "기타"])
    d = changes[(changes["company"] == c_sel) & (changes["period"] == p_sel) & changes["rule_category"].isin(cat_sel)]
    st.dataframe(d[["comparison", "section", "change_type", "rule_category", "risk_flag", "sentence", "source_url"]].rename(columns={
        "comparison": "비교", "section": "섹션", "change_type": "유형", "rule_category": "주제", "risk_flag": "위험",
        "sentence": "문장", "source_url": "원문"}), hide_index=True, width="stretch",
        column_config={"원문": st.column_config.LinkColumn(display_text="DART"),
                       "문장": st.column_config.TextColumn(width="large")})
    st.caption(f"{len(d)}문장. 규칙 분류는 키워드 기반, LLM 분류는 주 사례 문장에만 있습니다(M2 라벨 일치도 참고).")

# ================= ③ 채널 손익 =================
with tabs[2]:
    ch, pr = load_channel()
    base = cp.param_values(pr, "base")
    st.markdown("슬라이더를 움직이면 화장품 사업 손익을 바로 다시 계산합니다. 기본값은 출처·리포트·본인 가정에서 가져왔습니다(⑥ 탭).")
    s1, s2, s3 = st.columns(3)

    def _rng(key, channel="-"):
        r = pr[(pr["key"] == key) & (pr["channel"] == channel)].iloc[0]
        return float(r["low"]), float(r["high"]), float(r["base"]), r["source_type"]

    p = dict(base)
    lo, hi, b, t = _rng("fx_usd")
    p[("fx_usd", "-")] = s1.slider(f"원/달러 환율 ({t})", lo, hi, b, 10.0)
    lo, hi, b, t = _rng("tariff_rate")
    p[("tariff_rate", "-")] = s1.slider(f"미국 관세율 % ({t})", lo, hi, b, 0.5)
    lo, hi, b, t = _rng("passthrough")
    p[("passthrough", "-")] = s2.slider(f"관세 소비자 전가율 % ({t})", lo, hi, b, 5.0)
    lo, hi, b, t = _rng("commission", SRC)
    p[("commission", SRC)] = s2.slider(f"홈쇼핑 수수료율 % ({t})", lo, hi, b, 0.1)
    lo, hi, b, t = _rng("ad", DST)
    p[("ad", DST)] = s3.slider(f"미국 B2C 광고비율 % ({t})", lo, hi, b, 0.5)
    lo, hi, b, t = _rng("oy_share")
    p[("oy_share", "-")] = s3.slider(f"올리브영+다이소 중 올리브영 % ({t})", lo, hi, b, 5.0)
    shift = st.slider("홈쇼핑 매출을 미국 B2C로 옮기기 (전체 매출 대비 %p)", 0, 30, 0, 1)

    table = cp.compute(ch, p, base)
    now = cp.summarize(table, p)
    moved = cp.shift_mix(ch, p, base, shift, SRC, DST) if shift else now
    ref = cp.summarize(cp.compute(ch, base, base), base)
    m = st.columns(4)
    m[0].metric("화장품 매출", f"{moved['revenue']:.1f}십억원", f"{moved['revenue'] - ref['revenue']:+.1f}")
    m[1].metric("공헌이익률", f"{moved['cm_ratio']:.1%}", f"{(moved['cm_ratio'] - ref['cm_ratio']) * 100:+.1f}%p")
    m[2].metric("추정 영업이익", f"{moved['operating_profit']:.1f}십억원", f"{moved['operating_profit'] - ref['operating_profit']:+.1f}")
    m[3].metric("추정 영업이익률", f"{moved['op_margin']:.1%}", f"{(moved['op_margin'] - ref['op_margin']) * 100:+.1f}%p")
    st.caption("변화량(작은 글씨)은 기본 가정 대비. 고정비는 2025 매출 × 고정비율로 고정. 회사 목표 OPM '10%대 중반'.")

    fig = scenario_chart(cp.run_scenarios(ch, pr))
    a, bcol = st.columns(2)
    a.plotly_chart(channel_chart(table), width="stretch")
    bcol.plotly_chart(fig, width="stretch")
    st.plotly_chart(bridge_chart(cp.bridge(ch, pr, max(shift, 10), SRC, DST)), width="stretch")
    st.caption("브리지 차트는 기본 가정으로 계산합니다(옮긴 비중 = 슬라이더 값, 0이면 10%p).")
    st.plotly_chart(tornado_chart(cp.tornado(ch, pr), 10), width="stretch")

# ================= ④ 브랜드·공급망 =================
with tabs[3]:
    card, bench, cmp = load_brand()
    st.plotly_chart(quadrant_chart(card), width="stretch")
    st.caption(f"아마존 순위가 있는 {int(card['score'].notna().sum())}개 브랜드를 점수화 (미래에셋 표8 2026-11-22 + 직접 기록 2026-12-08). 센텔리안24는 전년 검색량 0 → 관심 증가율을 관측 최고치로 대신 넣음(중위값으로 두면 5위).")
    cols = [c for c in ["rank", "brand_ko", "quad_3M", "score", "x_3M", "level_3M", "bsr_beauty", "hero_dependency"] if c in card.columns]
    st.dataframe(card[card["score"].notna()][cols].sort_values(cols[0] if cols[0] == "rank" else "score",
                 ascending=cols[0] == "rank"), hide_index=True, width="stretch")
    st.plotly_chart(supply_chart(cmp), width="stretch")
    if not bench.empty:
        with st.expander("미래에셋 사분면과 비교"):
            st.dataframe(bench, hide_index=True, width="stretch")

# ================= ⑤ 사후검증 =================
with tabs[4]:
    bt, bsum = load_backtest()
    st.markdown("**질문:** 2023년 사업보고서(2024년 3월 공시)만 보고 매긴 '말' 신호가, 그 뒤 2023→2025 실적 방향과 맞았나?")
    st.info(f"🧪 탐색적 검증 — {bsum['note']}")
    m = st.columns(3)
    m[0].metric("신호 점수 vs 매출 CAGR (스피어만)", bsum["spearman_score_vs_revenue"])
    m[1].metric("신호 점수 vs 영업이익 변화", bsum["spearman_score_vs_op"])
    m[2].metric("방향 적중 (중위값 기준)", bsum["direction_hits"])
    fig = backtest_chart(bt)
    st.plotly_chart(fig, width="stretch")
    show = bt[["company", "lights", "signal_score", "similarity", "risk_share", "growth_focus", "revenue_cagr", "op_change"]].rename(columns={
        "company": "회사", "lights": "D1·D2·D3", "signal_score": "신호 점수", "similarity": "문구 유사도", "risk_share": "위험 비중",
        "growth_focus": "해외·채널 비중", "revenue_cagr": "매출 CAGR", "op_change": "영업이익 변화"})
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="percent") for c in ["위험 비중", "해외·채널 비중", "매출 CAGR", "영업이익 변화"]})
    st.caption("해석: 에이피알은 2023년에 사업 설명을 크게 고쳐 써 신호가 낮았지만 실제로는 가장 빠르게 성장했습니다. "
               "'문구 변화 = 나쁜 신호'(Lazy Prices)는 사업 모델이 바뀌는 고성장 기업에서는 반대로 작동할 수 있습니다. "
               f"출처: {bsum['outcome']}")

# ================= ⑥ 데이터·출처 =================
with tabs[5]:
    st.markdown("#### 채널 손익 가정 (근거 수준별)")
    _, pr = load_channel()
    st.dataframe(pr[["label", "base", "low", "high", "unit", "source_type", "memo", "fact_ids"]].rename(columns={
        "label": "가정", "base": "기본", "low": "낮음", "high": "높음", "unit": "단위", "source_type": "근거 수준",
        "memo": "설명", "fact_ids": "근거 ID"}), hide_index=True, width="stretch", height=420)
    st.caption(" / ".join(f"{k} {v}개" for k, v in pr["source_type"].value_counts().items()))
    st.markdown("#### 자료 출처")
    src = _csv(RESEARCH / "research_sources.csv")
    st.dataframe(src, hide_index=True, width="stretch")
    st.markdown("#### 재무 (DART 주요계정, 억원)")
    fin = _csv(ROOT / "data" / "processed" / "financials.csv")
    fin["억원"] = (fin["value_won"] / 1e8).round(0)
    pv = fin.pivot_table(index=["company", "metric"], columns="year", values="억원").reset_index()
    pv.columns = [str(c) for c in pv.columns]
    st.dataframe(pv, hide_index=True, width="stretch")
    st.caption("공시: DART OpenAPI · 구글 트렌드: 사용자가 직접 내려받은 CSV · 아마존 순위: 미래에셋 리포트 표8 · "
               "웹 스크래핑 없음. AI 사용 기록은 PROMPT_LOG.md.")
    st.warning(f"⚠️ {mm.DISCLAIMER}")
