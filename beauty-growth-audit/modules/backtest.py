"""사후검증(탐색적): 2023년 사업보고서(2024년 3월 공시)만 보고 '말' 신호를 매긴 뒤,
그 이후 2023→2025 매출·영업이익이 실제로 어떻게 움직였는지 비교한다.

- 신호는 ④ 진단의 D1~D3 규칙을 그대로 쓴다. 단, 6개 회사 모두 LLM 라벨이 없으므로
  위험·카테고리는 규칙 기반(rule_category / risk_flag) 분류를 쓴다.
- n=6 이라 통계적 검정이 아니다. 방향이 맞았는지 보는 '탐색적 검증'이다.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from modules import diagnosis as dg

ROOT = Path(__file__).resolve().parents[1]
DISC = ROOT / "data" / "processed" / "disclosure"
FIN = ROOT / "data" / "processed" / "financials.csv"
SIGNAL_YEAR, FROM_YEAR, TO_YEAR = "2023.12", 2023, 2025
FOCUS = ["해외지역", "플랫폼·채널 의존"]


def disclosure_signals(period: str = SIGNAL_YEAR) -> pd.DataFrame:
    c = pd.read_csv(DISC / "changes.csv", dtype=str)
    c = c[(c["comparison"] == "연간") & (c["period"] == period) & (c["change_type"].isin(["신규", "변경"]))]
    sim = pd.read_csv(DISC / "doc_similarity.csv", dtype={"period": str})
    sim = sim[(sim["comparison"] == "연간") & (sim["period"] == period) & (sim["section"] == "사업의 내용")]
    rows = []
    for comp, g in c.groupby("company"):
        risk = g["risk_flag"].astype(str).str.lower().eq("true").mean()
        nz = g[g["rule_category"] != "기타"]
        focus = nz["rule_category"].isin(FOCUS).mean() if len(nz) else float("nan")
        s = sim.loc[sim["company"] == comp, "cos_char"]
        rows.append(dict(company=comp, n_sentences=len(g), similarity=float(s.iloc[0]) if len(s) else float("nan"),
                         risk_share=float(risk), growth_focus=float(focus)))
    return pd.DataFrame(rows)


def apply_rules(sig: pd.DataFrame, rules: dict) -> pd.DataFrame:
    by_metric = {r["metric"]: r for r in rules["rules"]}
    cols = {"D1": ("similarity", "disclosure_similarity"), "D2": ("risk_share", "disclosure_risk_share"),
            "D3": ("growth_focus", "disclosure_growth_focus")}
    out = sig.copy()
    for rid, (col, metric) in cols.items():
        out[rid] = [dg.light(v, by_metric[metric]) for v in out[col]]
    pts = {"green": 1, "yellow": 0, "red": -1, "gray": 0}
    out["signal_score"] = out[list(cols)].apply(lambda r: sum(pts[x] for x in r), axis=1)
    out["lights"] = out[list(cols)].apply(lambda r: "".join(dg.LIGHT_ICON[x] for x in r), axis=1)
    return out


def outcomes(path: Path = FIN) -> pd.DataFrame:
    f = pd.read_csv(path)
    p = f.pivot_table(index="company", columns=["metric", "year"], values="value_won", aggfunc="first")
    yrs = TO_YEAR - FROM_YEAR
    rev0, rev1 = p[("revenue", FROM_YEAR)], p[("revenue", TO_YEAR)]
    op0, op1 = p[("operating_profit", FROM_YEAR)], p[("operating_profit", TO_YEAR)]
    return pd.DataFrame({"company": p.index,
                         "revenue_cagr": ((rev1 / rev0) ** (1 / yrs) - 1).values,
                         "op_change": ((op1 - op0) / op0.abs()).values,
                         "revenue_2023_eok": (rev0 / 1e8).round(0).values,
                         "revenue_2025_eok": (rev1 / 1e8).round(0).values}).reset_index(drop=True)


def run(rules: dict | None = None) -> dict:
    rules = rules or dg.load_rules()
    t = apply_rules(disclosure_signals(), rules).merge(outcomes(), on="company", how="inner")
    t["continuous"] = t["growth_focus"] - t["risk_share"]
    med_rev, med_op = t["revenue_cagr"].median(), t["op_change"].median()
    t["rev_above_median"] = t["revenue_cagr"] > med_rev
    good = t["signal_score"] > t["signal_score"].median()
    hits = int((good == t["rev_above_median"]).sum())
    summary = {
        "n": int(len(t)),
        "signal_from": f"{SIGNAL_YEAR} 사업보고서 (공시 2024년 3월)",
        "outcome": f"{FROM_YEAR}→{TO_YEAR} 매출 CAGR · 영업이익 변화 (DART 주요계정)",
        "spearman_score_vs_revenue": round(float(t["signal_score"].corr(t["revenue_cagr"], method="spearman")), 2),
        "spearman_score_vs_op": round(float(t["signal_score"].corr(t["op_change"], method="spearman")), 2),
        "spearman_continuous_vs_revenue": round(float(t["continuous"].corr(t["revenue_cagr"], method="spearman")), 2),
        "direction_hits": f"{hits}/{len(t)}",
        "note": "n=6 탐색적 검증: 통계적 유의성을 주장하지 않음. 규칙 분류 사용(LLM 라벨은 주 사례만 있음).",
        "median_revenue_cagr": round(float(med_rev), 3), "median_op_change": round(float(med_op), 3),
    }
    return {"table": t.sort_values("signal_score", ascending=False).reset_index(drop=True), "summary": summary}
