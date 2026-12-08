"""M3 채널 손익 모델 테스트 (실제 입력 CSV 사용, 네트워크·키 불필요)."""
import pandas as pd
import pytest

from modules.channel_pnl import (bridge, compute, load_inputs, param_values, run, run_scenarios,
                                 shift_mix, summarize, tornado)

SRC, DST = "홈쇼핑", "미국 B2C(아마존·틱톡샵)"


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


def test_inputs_have_sources(inputs):
    ch, pr = inputs
    assert ch["revenue_2025_bn"].sum() == pytest.approx(217.3)          # F052 화장품 매출
    assert set(pr["source_type"]) <= {"출처 있음", "리포트 추정", "본인 가정"}
    assert (pr["low"] <= pr["base"]).all() and (pr["base"] <= pr["high"]).all()
    assert pr["memo"].notna().all()


def test_contribution_identity(inputs):
    t, s = run(*inputs)
    lhs = t["revenue"] - t[["cogs", "commission", "ad", "logistics", "tariff"]].sum(axis=1)
    assert (lhs - t["contribution"]).abs().max() < 1e-9
    assert s["revenue"] == pytest.approx(217.3)
    assert s["breakeven_revenue"] * s["cm_ratio"] == pytest.approx(s["fixed_cost"])


def test_weaker_won_raises_overseas_revenue_only(inputs):
    ch, pr = inputs
    base = param_values(pr)
    p = dict(base)
    p[("fx_usd", "-")] = base[("fx_usd", "-")] * 1.1
    t0, t1 = compute(ch, base, base), compute(ch, p, base)
    us = t0["ccy"] == "USD"
    assert (t1.loc[us, "revenue"] >= t0.loc[us, "revenue"]).all()
    assert t1.loc[~us, "revenue"].equals(t0.loc[~us, "revenue"])
    assert t1.loc[us, "cogs"].equals(t0.loc[us, "cogs"])                  # 원가는 원화라 그대로


def test_full_passthrough_means_no_tariff_cost(inputs):
    ch, pr = inputs
    p = param_values(pr)
    p[("passthrough", "-")] = 100
    assert compute(ch, p)["tariff"].sum() == 0


def test_scenarios_ordered(inputs):
    sc = run_scenarios(*inputs).set_index("scenario")
    assert sc.loc["보수", "contribution"] < sc.loc["기본", "contribution"] < sc.loc["낙관", "contribution"]


def test_bridge_adds_up(inputs):
    b = bridge(*inputs, 10, SRC, DST)
    start, end = b["value"].iloc[0], b["value"].iloc[-1]
    assert start + b.loc[b["kind"] == "delta", "value"].sum() == pytest.approx(end)
    ch, pr = inputs
    base = param_values(pr)
    assert shift_mix(ch, base, base, 10, SRC, DST)["contribution"] == pytest.approx(end)


def test_tornado_sorted_and_zero_shift_matches_base(inputs):
    tor = tornado(*inputs)
    assert tor["swing"].is_monotonic_decreasing
    ch, pr = inputs
    base = param_values(pr)
    assert shift_mix(ch, base, base, 0, SRC, DST)["contribution"] == pytest.approx(
        summarize(compute(ch, base, base), base)["contribution"])
