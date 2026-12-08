"""M5 ④ 종합 진단 실행: 신호등 · 임계값 민감도 · 체크리스트 · AI 메모 인용 대조 · 사후검증을 저장한다.

실행: python scripts/run_diagnosis.py
API·DART 호출 없음 (앞 마일스톤이 저장한 파일만 읽음).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules import backtest, diagnosis as dg, memo  # noqa: E402


def main() -> None:
    out = dg.OUT
    out.mkdir(parents=True, exist_ok=True)
    rules = dg.load_rules()
    metrics = dg.compute_metrics()
    table = dg.evaluate(metrics, rules)
    table.to_csv(out / "signals.csv", index=False, encoding="utf-8-sig")
    dg.sensitivity_table(metrics, rules).to_csv(out / "threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
    dg.checklist(table).to_csv(out / "checklist.csv", index=False, encoding="utf-8-sig")
    summ = dg.summary(table)
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"신호등: {summ['counts']}")

    checked = memo.verify_file()
    memo.save_checked(checked)
    ok = sum(1 for s in checked["sentences"] if s["verified"])
    print(f"AI 메모 인용 대조: {ok}/{len(checked['sentences'])}문장 통과")

    bt = backtest.run()
    bt["table"].to_csv(out / "backtest.csv", index=False, encoding="utf-8-sig")
    (out / "backtest_summary.json").write_text(json.dumps(bt["summary"], ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"사후검증: {bt['summary']}")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
