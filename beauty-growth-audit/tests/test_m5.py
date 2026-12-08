"""M5 테스트: 신호등 규칙 · AI 메모 인용 대조 · 사후검증 · Streamlit 화면."""
from pathlib import Path

import pandas as pd
import pytest

from modules import backtest, diagnosis as dg, memo

ROOT = Path(__file__).resolve().parents[1]

CHANGES = pd.DataFrame([
    {"change_id": "a1", "company": "테스트", "period": "2025.12", "section": "이사의 경영진단",
     "source_url": "u", "sentence": "저수익 채널인 홈쇼핑 축소로  수익성 개선과 함께 성장하고 있습니다."}])
SIGNALS = pd.DataFrame([{"id": "N3", "value_text": "+0.7십억원", "evidence": "광고비 -4.9"}])


# ---------- 신호등 ----------
def test_light_numeric_and_map():
    hi = {"direction": "higher", "green": 0.8, "red": 0.6}
    lo = {"direction": "lower", "green": 0.1, "red": 0.2}
    assert dg.light(0.9, hi) == "green" and dg.light(0.7, hi) == "yellow" and dg.light(0.5, hi) == "red"
    assert dg.light(0.05, lo) == "green" and dg.light(0.15, lo) == "yellow" and dg.light(0.3, lo) == "red"
    assert dg.light(None, hi) == "gray" and dg.light(float("nan"), hi) == "gray"
    assert dg.light(True, {"map": {True: "green", False: "yellow"}}) == "green"
    # 임계값을 20% 올리면 경계값 0.81 은 노랑이 된다
    assert dg.light(0.81, hi, 0.2) == "yellow"


def test_evaluate_marks_borderline():
    rules = {"sensitivity": 0.2, "rules": [
        {"id": "A", "axis": "말", "name": "a", "metric": "m", "direction": "higher", "green": 0.8, "red": 0.6,
         "meaning": "", "next_check": ""}]}
    t = dg.evaluate({"m": {"value": 0.81, "text": "0.81"}}, rules)
    assert t.loc[0, "light"] == "green" and t.loc[0, "robust"] == "경계"
    t = dg.evaluate({"m": {"value": 0.99, "text": "0.99"}}, rules)
    assert t.loc[0, "robust"] == "견고"


# ---------- 인용 대조 ----------
def test_memo_quote_ok_with_whitespace_normalization():
    s = memo.check_sentence({"text": "x", "quote": "홈쇼핑 축소로 수익성 개선", "change_id": "a1"}, CHANGES, SIGNALS)
    assert s["verified"] and s["source_period"] == "2025.12"


@pytest.mark.parametrize("item, problem", [
    ({"text": "x", "quote": "", "change_id": "a1"}, "인용 없음"),
    ({"text": "x", "quote": "홈쇼핑 확대", "change_id": "a1"}, "인용 불일치"),
    ({"text": "x", "quote": "홈쇼핑", "change_id": "zz"}, "인용 불일치"),
    ({"text": "이익 +0.9십억원", "quote": "홈쇼핑", "change_id": "a1",
      "numbers": [{"signal": "N3", "text": "+0.9십억원"}]}, "숫자 불일치"),
    ({"text": "이익", "quote": "홈쇼핑", "change_id": "a1",
      "numbers": [{"signal": "N3", "text": "+0.7십억원"}]}, "숫자 불일치"),
])
def test_memo_rejects_fabrication(item, problem):
    s = memo.check_sentence(item, CHANGES, SIGNALS)
    assert not s["verified"] and any(p.startswith(problem) for p in s["problems"])


def test_saved_memo_all_verified():
    checked = memo.verify_file()
    assert checked["sentences"] and all(s["verified"] for s in checked["sentences"])
    assert checked["disclaimer"] == "본 결과는 투자 권유가 아니며 일부 수치는 가정치임"
    assert {s["part"] for s in checked["sentences"]} == {"memo", "red_team"}


# ---------- 사후검증 ----------
def test_backtest_uses_2023_signals_and_six_companies():
    out = backtest.run()
    t = out["table"]
    assert len(t) == 6 and set(["D1", "D2", "D3", "signal_score", "revenue_cagr"]) <= set(t.columns)
    assert -1 <= out["summary"]["spearman_score_vs_revenue"] <= 1
    assert "탐색적" in out["summary"]["note"]


# ---------- 화면 ----------
def test_app_runs_without_api():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 6
    op = [m for m in at.metric if m.label == "추정 영업이익률"][0].value
    at.slider[-1].set_value(20).run()          # 홈쇼핑 → 미국 B2C 20%p
    assert not at.exception
    assert [m for m in at.metric if m.label == "추정 영업이익률"][0].value != op


# ---------- M6 보고서 차트 ----------
def test_report_charts_build():
    from scripts.export_charts import build
    figs = build()
    assert len(figs) == 9 and all(name.startswith("fig0") for name, _, _ in figs)


def test_label_positions_avoid_overlap():
    from scripts.run_brand_score import _label_positions
    x = pd.Series([0.0, 0.5, 100.0])
    y = pd.Series([3.0, 3.05, 0.0])                       # 앞 두 점이 거의 같은 자리
    pos = _label_positions(x, y, pd.Series(["가나다", "라마바", "사아자"]))
    assert pos[0] != pos[1]
