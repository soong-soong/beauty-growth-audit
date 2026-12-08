"""M4 ③-b 공급망 선행 신호: 펌텍코리아(용기) 고객 믹스로 본 고객군별 수요.

고객군 매출 = 사업부 매출 × 고객 비중 (회사 IR 3Q26). 전년 동기 대비 증감을 계산하고,
같은 시기 브랜드사 실적(아모레 국내 = 국내 빅2 대표, 디케이센텔리안 헬스케어 = 인디·신흥 대표)과 방향을 비교한다.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "data" / "research"

GROUPS = {  # 고객 비중 segment 이름 → 고객군
    "국내 빅2": ["펌프-국내 빅2", "튜브-국내 빅2"],
    "국내 인디": ["펌프-국내 기타(인디 등)", "튜브-국내 기타(인디 등)"],
    "해외": ["펌프-해외", "펌프-일본", "튜브-해외"],
}


def customer_demand(pumtech: pd.DataFrame) -> pd.DataFrame:
    rev = pumtech[(pumtech["metric"] == "매출")].set_index(["segment", "period"])["value"]
    share = pumtech[pumtech["metric"] == "고객비중%"]
    rows = []
    for period in sorted(share["period"].unique()):
        for group, segs in GROUPS.items():
            amt = 0.0
            for s in segs:
                div = s.split("-")[0] + "사업부"
                v = share[(share["segment"] == s) & (share["period"] == period)]["value"]
                if len(v) and (div, period) in rev.index:
                    amt += rev[(div, period)] * float(v.iloc[0]) / 100
            rows.append(dict(period=period, group=group, amount_100m=amt))
    d = pd.DataFrame(rows)
    piv = d.pivot(index="group", columns="period", values="amount_100m")
    out = piv.reset_index()
    if {"3Q25", "3Q26"} <= set(piv.columns):
        out["yoy"] = piv["3Q26"].values / piv["3Q25"].values - 1
    if {"2Q26", "3Q26"} <= set(piv.columns):
        out["qoq"] = piv["3Q26"].values / piv["2Q26"].values - 1
    return out


def brand_side(dk: pd.DataFrame, amore: pd.DataFrame) -> pd.DataFrame:
    def yoy(df, company, segment):
        s = df[(df["metric"] == "매출") & (df["segment"] == segment)].set_index("period")["value"]
        cur = s.get("3Q26P", s.get("3Q26"))
        return float(cur) / float(s["3Q25"]) - 1
    return pd.DataFrame([
        dict(group="국내 빅2", brand="아모레퍼시픽 국내", yoy=yoy(amore, "아모레퍼시픽", "국내"),
             source="대신증권 2026-11 (3Q26 잠정)"),
        dict(group="해외", brand="아모레퍼시픽 해외", yoy=yoy(amore, "아모레퍼시픽", "해외"),
             source="대신증권 2026-11 (3Q26 잠정)"),
        dict(group="국내 인디", brand="디케이센텔리안 헬스케어", yoy=yoy(dk, "디케이센텔리안", "헬스케어"),
             source="하나증권 2026-11-17 (3Q26 잠정)"),
    ])


def direction(v: float, flat: float = 0.05) -> str:
    return "증가" if v > flat else ("감소" if v < -flat else "보합")


def compare(demand: pd.DataFrame, brands: pd.DataFrame, flat: float = 0.05) -> pd.DataFrame:
    m = brands.merge(demand[["group", "yoy"]].rename(columns={"yoy": "supply_yoy"}), on="group")
    m["supply_dir"] = m["supply_yoy"].map(lambda v: direction(v, flat))
    m["brand_dir"] = m["yoy"].map(lambda v: direction(v, flat))
    m["aligned"] = m["supply_dir"] == m["brand_dir"]
    m["gap_pp"] = (m["supply_yoy"] - m["yoy"]) * 100
    return m


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    r = lambda f: pd.read_csv(RESEARCH / f, encoding="utf-8-sig", dtype={"period": str})
    return r("pumtech_signals.csv"), r("dk_segments.csv"), r("amore_regions.csv")
