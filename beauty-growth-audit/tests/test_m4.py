"""M4 테스트. 구글 트렌드 파일은 테스트 안에서만 만드는 가짜 숫자(형식 검증용)이며 결과 데이터로 쓰지 않는다."""
import numpy as np
import pandas as pd
import pytest

from modules import brand_score as bs
from modules import supply_signal as ss

WINDOWS = {"3M": ["2026-08-01", "2026-10-31"], "YTD": ["2026-01-01", "2026-10-31"]}


def _write_trends(path, terms, values_fn):
    dates = pd.date_range("2025-01-05", "2026-11-29", freq="W-SUN")
    lines = ["Category: All categories", "", "Week," + ",".join(f"{t}: (United States)" for t in terms)]
    for i, d in enumerate(dates):
        lines.append(d.strftime("%Y-%m-%d") + "," + ",".join(values_fn(t, i, d) for t in terms))
    path.write_text("\n".join(lines), encoding="utf-8")


def test_parse_handles_header_and_less_than_one(tmp_path):
    f = tmp_path / "t.csv"
    _write_trends(f, ["cosrx", "abc"], lambda t, i, d: "<1" if t == "abc" else "50")
    df = bs.parse_trends_file(f)
    assert set(df["term"]) == {"cosrx", "abc"}
    assert (df[df.term == "abc"]["value"] == 0.5).all()


def test_stitch_rescales_by_anchor(tmp_path):
    # 파일2는 기준어(cosrx)가 파일1의 절반으로 찍힘 → 파일2 값은 2배로 맞춰져야 함
    _write_trends(tmp_path / "a.csv", ["cosrx", "x"], lambda t, i, d: "40" if t == "cosrx" else "10")
    _write_trends(tmp_path / "b.csv", ["cosrx", "y"], lambda t, i, d: "20" if t == "cosrx" else "10")
    ts = bs.load_trends(tmp_path, "cosrx")
    assert ts[ts.term == "y"]["value"].mean() == pytest.approx(20)
    assert ts[ts.term == "x"]["value"].mean() == pytest.approx(10)


def test_interest_momentum_is_yoy(tmp_path):
    _write_trends(tmp_path / "a.csv", ["cosrx", "up"],
                  lambda t, i, d: "30" if t == "cosrx" else ("40" if d.year == 2026 else "20"))
    m = bs.interest_metrics(bs.load_trends(tmp_path, "cosrx"), WINDOWS).set_index("term")
    assert m.loc["up", "x_3M"] == pytest.approx(1.0)       # 20 → 40 = +100%
    assert m.loc["cosrx", "x_3M"] == pytest.approx(0.0)


def test_quadrant_labels():
    x = pd.Series([1.0, -1.0, 1.0, -1.0])
    y = pd.Series([1.0, 1.0, -1.0, -1.0])
    assert bs.quadrant(x, y).tolist() == ["Core", "Sticky", "Hype-led", "Cooling"]


def test_score_ignores_missing_component():
    df = pd.DataFrame({"x_3M": [0.5, 0.0, -0.5], "y_sales": [-1.0, -2.0, -3.0], "level_3M": [10, 20, 30],
                       "hero_dependency": [np.nan, np.nan, np.nan]})
    s = bs.score(df, {"momentum": 0.3, "sales": 0.3, "conversion": 0.2, "hero_dependency": 0.2})
    assert s.notna().all() and s.is_monotonic_decreasing


def test_supply_signal_matches_ir_tube_indie():
    pum, dk, amore = ss.load()
    d = ss.customer_demand(pum).set_index("group")
    # 펌텍 IR: 튜브 인디 고객향 +59%. 펌프 포함 인디 전체는 그보다 낮아야 함
    tube = pum[(pum.metric == "매출") & (pum.segment == "튜브사업부")].set_index("period")["value"]
    sh = pum[pum.segment == "튜브-국내 기타(인디 등)"].set_index("period")["value"]
    assert tube["3Q26"] * sh["3Q26"] / (tube["3Q25"] * sh["3Q25"]) - 1 == pytest.approx(0.58, abs=0.01)
    assert 0 < d.loc["국내 인디", "yoy"] < 0.58
    cmp = ss.compare(ss.customer_demand(pum), ss.brand_side(dk, amore))
    assert set(cmp["group"]) == {"국내 빅2", "국내 인디", "해외"}


def test_scorecard_end_to_end(tmp_path):
    terms = ["cosrx", "medicube", "anua", "missha"]
    growth = {"cosrx": 1.0, "medicube": 2.0, "anua": 1.2, "missha": 0.6}
    _write_trends(tmp_path / "a.csv", terms,
                  lambda t, i, d: str(round(20 * (growth[t] if d.year == 2026 else 1), 1)))
    brands = pd.DataFrame({"brand_ko": ["코스알엑스", "메디큐브", "아누아", "미샤"], "search_term": terms,
                           "company": ["a", "b", "c", "d"], "role": ["peer", "peer", "benchmark", "benchmark"]})
    snap = pd.DataFrame({"brand_ko": brands.brand_ko, "best_product": "p", "bsr_beauty": [35, 1, 7, 900],
                         "reviews_1st": [100, 100, 50, 10], "reviews_2nd": [50, 10, 50, 10],
                         "reviews_3rd": [None] * 4, "as_of": "2026-12-09"})
    (tmp_path / "manual").mkdir()
    snap_path = tmp_path / "manual" / "snap.csv"
    snap.to_csv(snap_path, index=False, encoding="utf-8-sig")
    cfg = {"windows": WINDOWS, "weights": {"momentum": 0.3, "sales": 0.3, "conversion": 0.2, "hero_dependency": 0.2}}
    card = bs.build_scorecard(brands, bs.interest_metrics(bs.load_trends(tmp_path, "cosrx"), WINDOWS),
                              bs.load_snapshot(snap_path), cfg)
    assert card.iloc[0]["brand_ko"] == "메디큐브" and card.iloc[-1]["brand_ko"] == "미샤"
    assert card.set_index("brand_ko").loc["메디큐브", "quad_3M"] == "Core"
    sens = bs.weight_sensitivity(card, cfg["weights"], draws=50)
    assert (sens["rank_p05"] <= sens["rank_p95"]).all()
    mirae = pd.DataFrame({"brand_ko": ["메디큐브", "아누아", "미샤"], "q_3m": ["Core", "Sticky", "Cooling"],
                          "q_6m": "Core", "q_ytd": "Core"})
    b = bs.benchmark(card, mirae, list(WINDOWS))
    assert b.loc[b["기간"] == "3M", "n"].iloc[0] == 3
