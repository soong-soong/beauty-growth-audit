"""M5 ④ 종합 진단: 말(공시)·숫자(채널 손익)·시장(브랜드)·공급망 신호를 규칙으로 신호등화하고 서로 어긋나는지 본다.

규칙은 config/diagnosis_rules.yaml. 각 신호는 값·근거(원문 인용/수치/출처)·다음 확인할 것을 함께 낸다.
모든 입력은 앞 마일스톤이 저장한 파일이며, 여기서 새 데이터를 만들지 않는다.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "config" / "diagnosis_rules.yaml"
DISC = ROOT / "data" / "processed" / "disclosure"
BRAND = ROOT / "data" / "processed" / "brand"
OUT = ROOT / "data" / "processed" / "diagnosis"
LIGHT_ICON = {"green": "🟢", "yellow": "🟡", "red": "🔴", "gray": "⚪"}
LIGHT_KO = {"green": "양호", "yellow": "주의", "red": "경고", "gray": "데이터 없음"}
MAIN_BRAND = "센텔리안24"


def load_rules(path: Path = RULES) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# ---------------- 지표 계산 ----------------
def _changes_main() -> pd.DataFrame:
    from modules.llm_classify import load_llm_labels
    c = pd.read_csv(DISC / "changes.csv", dtype={"stock_code": str, "period": str, "prev_period": str})
    d = c[(c["role"] == "main") & (c["comparison"] == "연간")].merge(load_llm_labels(), on="change_id", how="inner")
    return d[d["period"] == d["period"].max()]


def _quote(d: pd.DataFrame, text: str) -> dict | None:
    hit = d[d["sentence"].str.contains(text, regex=False, na=False)]
    if hit.empty:
        return None
    r = hit.iloc[0]
    return {"quote": r["sentence"], "period": r["period"], "section": r["section"], "url": r["source_url"]}


def compute_metrics() -> dict:
    """{metric: {"value", "text", "evidence", "source"}}"""
    from modules import brand_score as bs
    from modules import channel_pnl as cp
    from modules import supply_signal as ss

    m: dict = {}
    # 말
    sim = pd.read_csv(DISC / "doc_similarity.csv", dtype={"stock_code": str, "period": str, "prev_period": str})
    s = sim[(sim["role"] == "main") & (sim["comparison"] == "연간") & (sim["section"] == "사업의 내용")]
    s = s.sort_values("period").iloc[-1]
    m["disclosure_similarity"] = dict(value=float(s["cos_char"]), text=f"{s['cos_char']:.2f}",
                                      evidence=f"{s['period']} vs {s['prev_period']} 사업의 내용: 신규 {s['sent_new']} · 변경 {s['sent_modified']} · 삭제 {s['sent_deleted']}문장",
                                      source="DART 사업보고서 (M2 doc_similarity.csv)")
    d = _changes_main()
    risk = d["llm_risk"].astype(str).str.lower().isin(["true", "1"])
    rq = d[risk]
    m["disclosure_risk_share"] = dict(value=float(risk.mean()), text=f"{risk.mean():.0%} ({risk.sum()}/{len(d)}문장)",
                                      evidence=(f"예: “{rq.iloc[0]['sentence'][:120]}…”" if len(rq) else "위험 문장 없음"),
                                      source=f"{d['period'].iloc[0]} 사업보고서 변화 문장, LLM 분류 (M2)")
    nz = d[d["llm_category"] != "기타"]
    focus = nz["llm_category"].isin(["해외지역", "플랫폼·채널 의존"]).mean() if len(nz) else float("nan")
    m["disclosure_growth_focus"] = dict(value=float(focus), text=f"{focus:.0%} ({len(nz)}문장 중)",
                                        evidence=" / ".join(f"{k} {v}" for k, v in nz["llm_category"].value_counts().items()),
                                        source=f"{d['period'].iloc[0]} 사업보고서 변화 문장, LLM 분류 (M2)")
    # 숫자
    ch, pr = cp.load_inputs()
    _, base = cp.run(ch, pr)
    sc = cp.run_scenarios(ch, pr).set_index("scenario")
    br = cp.bridge(ch, pr, 10, "홈쇼핑", "미국 B2C(아마존·틱톡샵)")
    gain = float(br["value"].iloc[-1] - br["value"].iloc[0])
    tor = cp.tornado(ch, pr)
    top3 = tor.head(3)
    m["m3_op_margin"] = dict(value=base["op_margin"], text=f"{base['op_margin']:.1%}",
                             evidence=f"공헌이익률 {base['cm_ratio']:.1%} − 고정비 {base['fixed_cost']:.1f}십억원. 회사 목표 OPM '10%대 중반'(F019)",
                             source="M3 채널 손익 모델 (data/model)")
    m["m3_op_margin_conservative"] = dict(value=float(sc.loc["보수", "op_margin"]), text=f"{sc.loc['보수', 'op_margin']:.1%}",
                                          evidence=f"낙관 {sc.loc['낙관', 'op_margin']:.1%} / 기본 {sc.loc['기본', 'op_margin']:.1%} / 보수 {sc.loc['보수', 'op_margin']:.1%}",
                                          source="M3 시나리오 (모든 가정을 한쪽 끝으로)")
    items = br[br["kind"] == "delta"]
    m["m3_shift_gain_bn"] = dict(value=gain, text=f"{gain:+.1f}십억원",
                                 evidence=" · ".join(f"{r.item} {r.value:+.1f}" for r in items.itertuples()),
                                 source="M3 채널 전환 브리지")
    n_self = int((top3["source_type"] == "본인 가정").sum())
    m["m3_top3_self_assumed"] = dict(value=n_self, text=f"{n_self}개",
                                     evidence=" / ".join(f"{r.label}({r.source_type})" for r in top3.itertuples()),
                                     source="M3 민감도(토네이도)")
    t = cp.compute(ch, cp.param_values(pr))
    dom = t[(t["region"] == "국내") & (t["revenue"] > 0)].set_index("channel")["cm_ratio"]
    # 시장
    card_path = BRAND / "scorecard.csv"
    if card_path.exists():
        card = pd.read_csv(card_path, encoding="utf-8-sig")
        row = card[card["brand_ko"] == MAIN_BRAND].iloc[0]
        q = row.get("quad_3M")
        new = str(row.get("new_3M")).lower() == "true"
        mom = "신규 관심(전년 0)" if new else f"{row['x_3M']:+.0%}"
        m["m4_quadrant"] = dict(value=q if isinstance(q, str) else None, text=str(q),
                                evidence=f"관심 모멘텀 {mom}, 아마존 Beauty {row['bsr_beauty']:.0f}위 (비교 {card['quad_3M'].notna().sum()}개 브랜드 중위값 기준)",
                                source="구글 트렌드(미국, 직접 수집) · 아마존 순위(미래에셋 표8) (M4)")
        ratio = row["level_3M"] / card.loc[card["brand_ko"] != MAIN_BRAND, "level_3M"].median()
        m["m4_interest_level_ratio"] = dict(value=float(ratio), text=f"{ratio:.2f}배",
                                            evidence=f"최근 3개월 관심 수준 {row['level_3M']:.2f} vs 비교 브랜드 중위값 {card.loc[card['brand_ko'] != MAIN_BRAND, 'level_3M'].median():.2f} (cosrx 기준 척도)",
                                            source="구글 트렌드 (M4)")
        market_up = new or (row["x_3M"] > 0)
    else:
        m["m4_quadrant"] = dict(value=None, text="-", evidence="M4 스코어카드 미실행", source="-")
        m["m4_interest_level_ratio"] = dict(value=None, text="-", evidence="M4 스코어카드 미실행", source="-")
        market_up = None
    # 공급망·실적
    pum, dk, amore = ss.load()
    demand = ss.customer_demand(pum)
    cmp = ss.compare(demand, ss.brand_side(dk, amore)).set_index("group")
    ind = cmp.loc["국내 인디"]
    m["supply_indie_aligned"] = dict(value=bool(ind["aligned"]), text="일치" if ind["aligned"] else "불일치",
                                     evidence=f"펌텍 인디 고객 매출 {ind['supply_yoy']:+.0%} vs 디케이센텔리안 헬스케어 {ind['yoy']:+.0%} (3Q26 YoY)",
                                     source="펌텍코리아 3Q26 IR · 하나증권 2026-11-17")
    m["healthcare_yoy"] = dict(value=float(ind["yoy"]), text=f"{ind['yoy']:+.1%}",
                               evidence="헬스케어 매출 3Q25 74.2 → 3Q26 101.5십억원(잠정)", source="하나증권 2026-11-17 (dk_segments.csv)")
    # 교차검증
    focus_ok = focus >= 0.4
    if market_up is None:
        x1 = None
    else:
        x1 = "일치" if (focus_ok and market_up) else ("불일치" if (focus_ok and not market_up) else "부분")
    q_hs = _quote(pd.read_csv(DISC / "changes.csv", dtype=str).query("role == 'main'"), "저수익 채널인 홈쇼핑")
    hs, med = float(dom.get("홈쇼핑")), float(dom.median())
    x2 = "일치" if hs < med - 0.03 else ("부분" if hs < med + 0.03 else "불일치")
    sup_ok = (demand.set_index("group").loc[["국내 인디", "해외"], "yoy"] > 0).all()
    x3 = "일치" if (focus_ok and sup_ok) else ("부분" if (focus_ok or sup_ok) else "불일치")
    m["cross_disclosure_market"] = dict(value=x1, text=x1 or "-",
                                        evidence=f"공시 성장 서술 중 해외·채널 {focus:.0%} / 시장 관심 {'증가' if market_up else ('감소' if market_up is not None else '미확인')}",
                                        source="M2 + M4")
    m["cross_disclosure_numbers"] = dict(value=x2, text=x2,
                                         evidence=(f"공시: “{q_hs['quote'][:80]}…”({q_hs['period']} {q_hs['section']}) / 모델: 홈쇼핑 공헌이익률 {hs:.0%} vs 국내 채널 중위값 {med:.0%} (올리브영 {dom.get('올리브영(H&B)'):.0%})"
                                                   if q_hs else f"모델: 홈쇼핑 {hs:.0%} vs 국내 중위값 {med:.0%}"),
                                         source="M2 공시 원문 + M3 (공정위 실질수수료 기준)")
    m["cross_disclosure_supply"] = dict(value=x3, text=x3,
                                        evidence=f"공시 해외·채널 {focus:.0%} / 펌텍 인디 {demand.set_index('group').loc['국내 인디', 'yoy']:+.0%}, 해외 {demand.set_index('group').loc['해외', 'yoy']:+.0%}",
                                        source="M2 + 펌텍 IR (M4-b)")
    return m


# ---------------- 신호등 ----------------
def light(value, rule: dict, shift: float = 0.0) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "gray"
    if "map" in rule:
        key = value if not isinstance(value, bool) else value
        return rule["map"].get(key, rule["map"].get(str(key), "gray"))
    g, r = float(rule["green"]), float(rule["red"])
    step = shift * abs(g - r) if g != r else shift * max(abs(g), 1)
    if rule["direction"] == "higher":
        g, r = g + step, r + step
        return "green" if value >= g else ("red" if value < r else "yellow")
    g, r = g + step, r + step
    return "green" if value <= g else ("red" if value > r else "yellow")


def evaluate(metrics: dict, rules: dict) -> pd.DataFrame:
    s = float(rules.get("sensitivity", 0.2))
    rows = []
    for rule in rules["rules"]:
        mv = metrics.get(rule["metric"], {})
        v = mv.get("value")
        base = light(v, rule)
        if "map" in rule or base == "gray":
            robust = "-"
        else:
            alt = {light(v, rule, -s), light(v, rule, s)}
            robust = "견고" if alt == {base} else "경계"
        rows.append(dict(id=rule["id"], axis=rule["axis"], name=rule["name"], value_text=mv.get("text", "-"),
                         light=base, icon=LIGHT_ICON[base], status=LIGHT_KO[base], robust=robust,
                         threshold=(f"초록 {'≥' if rule.get('direction') == 'higher' else '≤'} {rule['green']}, "
                                    f"빨강 {'<' if rule.get('direction') == 'higher' else '>'} {rule['red']}") if "green" in rule else "범주",
                         meaning=rule["meaning"], evidence=mv.get("evidence", "-"), source=mv.get("source", "-"),
                         next_check=rule["next_check"]))
    return pd.DataFrame(rows)


def sensitivity_table(metrics: dict, rules: dict, steps=(-0.4, -0.2, 0.0, 0.2, 0.4)) -> pd.DataFrame:
    rows = []
    for rule in rules["rules"]:
        if "map" in rule:
            continue
        v = metrics.get(rule["metric"], {}).get("value")
        rows.append({"id": rule["id"], "name": rule["name"],
                     **{f"{int(st * 100):+d}%": LIGHT_ICON[light(v, rule, st)] for st in steps}})
    return pd.DataFrame(rows)


def checklist(table: pd.DataFrame) -> pd.DataFrame:
    """노랑·빨강·데이터 없음 신호를 먼저, 그다음 경계(임계값 근처) 신호."""
    order = {"red": 0, "yellow": 1, "gray": 2, "green": 3}
    t = table.assign(_o=table["light"].map(order), _b=(table["robust"] == "경계").map({True: 0, False: 1}))
    t = t.sort_values(["_o", "_b"])
    return t[["icon", "id", "name", "next_check"]].rename(columns={"icon": "", "name": "신호", "next_check": "다음 분기에 확인할 것"})


def summary(table: pd.DataFrame) -> dict:
    cnt = table["light"].value_counts().to_dict()
    axes = {}
    for ax, g in table.groupby("axis", sort=False):
        lights = g["light"].tolist()
        axes[ax] = "red" if "red" in lights else ("yellow" if "yellow" in lights else ("green" if "green" in lights else "gray"))
    return {"counts": cnt, "axes": axes}
