"""M2: 검증용 라벨링 시트 + LLM 분류 대상 목록 만들기.

    python scripts/make_labeling.py          # 라벨 시트 만들기 (이미 있으면 덮어쓰지 않음)
    python scripts/make_labeling.py --api    # (API 키가 있을 때) LLM 분류까지 실행

출력 (data/processed/disclosure/)
    label_sheet.csv   ← 내가 직접 채우는 블라인드 시트 (규칙·LLM 결과 없음)
    llm_todo.csv      ← LLM이 분류할 문장 (메인 케이스 전체 + 라벨 시트 50개)
    llm_labels.csv    ← LLM 분류 결과 (--api 로 만들거나, Claude Code 세션에서 생성)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.llm_classify import (  # noqa: E402
    LLM_LABELS, OUT, classify_with_api, has_api_credentials, make_label_sheet,
)


def main(use_api: bool):
    ch = pd.read_csv(OUT / "changes.csv", dtype={"stock_code": str, "period": str})

    sheet_path = OUT / "label_sheet.csv"
    if sheet_path.exists():
        sheet = pd.read_csv(sheet_path, dtype=str)
        print(f"라벨 시트가 이미 있어 그대로 둡니다 ({len(sheet)}개): {sheet_path.relative_to(ROOT)}")
    else:
        sheet = make_label_sheet(ch, n=50)
        sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")
        print(f"라벨 시트 생성 ({len(sheet)}개): {sheet_path.relative_to(ROOT)}")

    todo = ch[(ch["role"] == "main") | ch["change_id"].isin(sheet["change_id"])]
    todo = todo.drop_duplicates("change_id")[["change_id", "company", "period", "change_type", "sentence"]]
    todo.to_csv(OUT / "llm_todo.csv", index=False, encoding="utf-8-sig")
    print(f"LLM 분류 대상 {len(todo)}개: llm_todo.csv")

    if use_api:
        if not has_api_credentials():
            print("ANTHROPIC_API_KEY 가 없어 API 분류를 건너뜁니다.")
            return
        done = classify_with_api(todo)
        done.to_csv(LLM_LABELS, index=False, encoding="utf-8-sig")
        print(f"LLM 분류 완료 {len(done)}개 → {LLM_LABELS.relative_to(ROOT)}")


if __name__ == "__main__":
    main("--api" in sys.argv)
