"""M3 채널 손익 시뮬레이터 (디케이센텔리안 화장품 사업).

채널별 공헌이익 = 매출 - 원가 - 판매수수료 - 광고비 - 물류비 - 미국 관세(전가되지 않은 몫)

- 입력: data/model/m3_channels.csv (채널별 2025 매출과 통화), data/model/m3_params.csv (모든 비율·환율·관세 가정)
- 모든 가정에는 출처구분(출처 있음 / 리포트 추정 / 본인 가정)과 근거 fact_id 가 붙어 있다.
- 환율: 해외 매출은 현지 통화 기준 판매량이 그대로라고 보고 원화 환산액만 바뀐다.
  원가는 국내 생산(원화)이라 그대로, 수수료·광고·물류·관세는 현지 통화라 매출과 같이 움직인다.
- 금액 단위: 십억원
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "model"
OUT = ROOT / "data" / "processed" / "channel"

COST_ITEMS = ["cogs", "commission", "ad", "logistics"]
COST_LABEL = {"cogs": "원가", "commission": "판매수수료", "ad": "광고비", "logistics": "물류비", "tariff": "미국 관세"}
FX_KEY = {"USD": "fx_usd", "JPY": "fx_jpy", "EUR": "fx_eur"}


def load_inputs(model_dir: Path = MODEL_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    ch = pd.read_csv(model_dir / "m3_channels.csv", encoding="utf-8-sig")
    pr = pd.read_csv(model_dir / "m3_params.csv", encoding="utf-8-sig")
    pr["channel"] = pr["channel"].fillna("-")
    return ch, pr


def param_values(params: pd.DataFrame, which: str = "base") -> dict:
    """{(key, channel): 값} — which 는 base / low / high."""
    return {(r.key, r.channel): float(getattr(r, which)) for r in params.itertuples()}


def _get(p: dict, key: str, channel: str = "-") -> float:
    return p[(key, channel)] if (key, channel) in p else p.get((key, "-"), 0.0)


def compute(channels: pd.DataFrame, p: dict, base: dict | None = None,
            revenue_override: dict | None = None) -> pd.DataFrame:
    """채널별 손익표. p: 시나리오 값, base: 환율 기준값(없으면 p 자신 → 환율 영향 0)."""
    base = base or p
    df = channels.copy()
    rev = df.set_index("channel")["revenue_2025_bn"].astype(float).to_dict()
    # 국내 오프라인(올리브영+다이소) 매출 나눔 비율은 근거가 없어 가정으로 둔다
    oy, ds = "올리브영(H&B)", "다이소(마데카21)"
    if oy in rev and ds in rev and ("oy_share", "-") in p:
        total = rev[oy] + rev[ds]
        rev[oy], rev[ds] = total * p[("oy_share", "-")] / 100, total * (1 - p[("oy_share", "-")] / 100)
    if revenue_override:
        rev.update(revenue_override)

    rows = []
    for r in df.itertuples():
        c = r.channel
        fx = 1.0
        if r.ccy in FX_KEY:
            k = FX_KEY[r.ccy]
            fx = _get(p, k) / _get(base, k)
        revenue_local = rev[c]                    # 기준 환율로 본 매출(물량)
        revenue = revenue_local * fx              # 원화 환산 매출
        cogs = revenue_local * _get(p, "cogs", c) / 100          # 원화 원가: 환율과 무관
        commission = revenue * _get(p, "commission", c) / 100
        ad = revenue * _get(p, "ad", c) / 100
        logistics = revenue * _get(p, "logistics", c) / 100
        tariff = 0.0
        if r.us_tariff == "Y":
            customs = revenue * _get(p, "customs_value", c) / 100
            tariff = customs * _get(p, "tariff_rate") / 100 * (1 - _get(p, "passthrough") / 100)
        cm = revenue - cogs - commission - ad - logistics - tariff
        rows.append(dict(channel=c, region=r.region, ccy=r.ccy, revenue=revenue, cogs=cogs,
                         commission=commission, ad=ad, logistics=logistics, tariff=tariff,
                         contribution=cm, cm_ratio=cm / revenue if revenue else float("nan")))
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame, p: dict) -> dict:
    rev = table["revenue"].sum()
    cm = table["contribution"].sum()
    fixed = _fixed_cost(table, p)
    cm_ratio = cm / rev if rev else float("nan")
    overseas = table.loc[table["region"] != "국내", "revenue"].sum()
    return dict(revenue=rev, contribution=cm, cm_ratio=cm_ratio, fixed_cost=fixed,
                operating_profit=cm - fixed, op_margin=(cm - fixed) / rev if rev else float("nan"),
                breakeven_revenue=fixed / cm_ratio if cm_ratio > 0 else float("nan"),
                overseas_share=overseas / rev if rev else float("nan"))


def _fixed_cost(table: pd.DataFrame, p: dict) -> float:
    """고정비 = 2025 화장품 매출(기준 환율) × 고정비율. 매출이 바뀌어도 고정비는 그대로."""
    return _get(p, "base_revenue_bn") * _get(p, "fixed_cost_ratio") / 100


def run(channels: pd.DataFrame, params: pd.DataFrame, which: str = "base") -> tuple[pd.DataFrame, dict]:
    p, b = param_values(params, which), param_values(params, "base")
    t = compute(channels, p, b)
    return t, summarize(t, p)


def scenario_values(params: pd.DataFrame) -> dict[str, dict]:
    """보수(모든 가정이 불리한 쪽) / 기본 / 낙관(모든 가정이 유리한 쪽)."""
    base = param_values(params, "base")
    out = {"보수": dict(base), "기본": dict(base), "낙관": dict(base)}
    for r in params.itertuples():
        if r.favourable not in ("low", "high"):
            continue
        good, bad = (r.low, r.high) if r.favourable == "low" else (r.high, r.low)
        out["낙관"][(r.key, r.channel)] = float(good)
        out["보수"][(r.key, r.channel)] = float(bad)
    return out


def run_scenarios(channels: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
    base = param_values(params, "base")
    rows = []
    for name, p in scenario_values(params).items():
        s = summarize(compute(channels, p, base), p)
        rows.append({"scenario": name, **s})
    return pd.DataFrame(rows)


def tornado(channels: pd.DataFrame, params: pd.DataFrame, metric: str = "contribution") -> pd.DataFrame:
    """가정 하나만 low/high 로 바꿨을 때 지표 변화 (나머지는 기본값)."""
    base = param_values(params, "base")
    ref = summarize(compute(channels, base, base), base)[metric]
    rows = []
    for r in params.itertuples():
        if r.low == r.high or r.key == "base_revenue_bn":
            continue
        vals = {}
        for side in ("low", "high"):
            p = dict(base)
            p[(r.key, r.channel)] = float(getattr(r, side))
            vals[side] = summarize(compute(channels, p, base), p)[metric] - ref
        rows.append(dict(key=r.key, channel=r.channel, label=r.label, source_type=r.source_type,
                         low_value=r.low, high_value=r.high, delta_low=vals["low"], delta_high=vals["high"],
                         swing=abs(vals["high"] - vals["low"])))
    return pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)


def shift_mix(channels: pd.DataFrame, p: dict, base: dict, share_pp: float,
              src: str, dst: str) -> dict:
    """전체 매출의 share_pp%p 를 src 채널에서 dst 채널로 옮긴 뒤 요약 (기준 환율 매출 기준)."""
    t0 = compute(channels, base, base)
    total = t0["revenue"].sum()
    rev = t0.set_index("channel")["revenue"].to_dict()
    move = min(total * share_pp / 100, rev[src])
    override = {src: rev[src] - move, dst: rev[dst] + move}
    for c in rev:
        override.setdefault(c, rev[c])
    p2 = {k: v for k, v in p.items() if k != ("oy_share", "-")}
    t = compute(channels, p2, base, revenue_override=override)
    return summarize(t, p)


def overseas_sensitivity(channels: pd.DataFrame, params: pd.DataFrame, src: str, dst: str,
                         fx_levels: list[float], steps: range = range(0, 31, 5)) -> pd.DataFrame:
    """홈쇼핑 → 해외 채널로 비중을 옮길 때 공헌이익률·영업이익 (원/달러 수준별)."""
    base = param_values(params, "base")
    rows = []
    for fx in fx_levels:
        p = dict(base)
        p[("fx_usd", "-")] = fx
        for s in steps:
            out = shift_mix(channels, p, base, s, src, dst)
            rows.append(dict(fx_usd=fx, shift_pp=s, **out))
    return pd.DataFrame(rows)


def bridge(channels: pd.DataFrame, params: pd.DataFrame, share_pp: float, src: str, dst: str) -> pd.DataFrame:
    """채널 전환 손익 브리지: 옮긴 매출만큼 비용 항목별 공헌이익 변화 (+는 이익 증가)."""
    base = param_values(params, "base")
    t0 = compute(channels, base, base)
    total = t0["revenue"].sum()
    rev = t0.set_index("channel")["revenue"].to_dict()
    move = min(total * share_pp / 100, rev[src])
    override = dict(rev)
    override[src] -= move
    override[dst] += move
    p2 = {k: v for k, v in base.items() if k != ("oy_share", "-")}
    t1 = compute(channels, p2, base, revenue_override=override)
    rows = [dict(item="전환 전 공헌이익", value=t0["contribution"].sum(), kind="total")]
    for item in ["revenue"] + COST_ITEMS + ["tariff"]:
        d = t1[item].sum() - t0[item].sum()
        if item == "revenue":
            if abs(d) > 1e-9:
                rows.append(dict(item="매출 변화", value=d, kind="delta"))
            continue
        rows.append(dict(item=COST_LABEL[item], value=-d, kind="delta"))
    rows.append(dict(item="전환 후 공헌이익", value=t1["contribution"].sum(), kind="total"))
    out = pd.DataFrame(rows)
    out.attrs.update(moved_bn=move, src=src, dst=dst, share_pp=share_pp)
    return out
