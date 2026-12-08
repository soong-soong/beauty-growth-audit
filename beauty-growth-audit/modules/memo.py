"""AI 애널리스트 메모 · 레드팀 반론의 인용/숫자를 코드로 대조한다.

규칙(prompts/analyst_memo.md):
- 모든 문장에 공시 인용(quote + change_id)이 있어야 한다. 없으면 '인용 없음'.
- quote 는 그 change_id 문장의 연속 부분 문자열이어야 한다(공백 정규화). 아니면 '인용 불일치'.
- numbers 의 text 는 문장에 실제로 쓰였고, 해당 신호의 값 또는 근거에 그대로 있어야 한다. 아니면 '숫자 불일치'.
통과하지 못한 문장은 화면에서 숨긴다(verified=False).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "data" / "manual" / "ai_memo_draft.json"
CHANGES = ROOT / "data" / "processed" / "disclosure" / "changes.csv"
SIGNALS = ROOT / "data" / "processed" / "diagnosis" / "signals.csv"
CHECKED = ROOT / "data" / "processed" / "diagnosis" / "ai_memo_checked.json"
DISCLAIMER = "본 결과는 투자 권유가 아니며 일부 수치는 가정치임"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def check_sentence(item: dict, changes: pd.DataFrame, signals: pd.DataFrame) -> dict:
    out = dict(item)
    problems: list[str] = []
    cid, quote = item.get("change_id"), norm(item.get("quote", ""))
    src = changes[changes["change_id"] == cid] if cid else changes.iloc[0:0]
    if not cid or not quote:
        problems.append("인용 없음")
    elif src.empty:
        problems.append(f"인용 불일치: change_id {cid} 없음")
    elif quote not in norm(src.iloc[0]["sentence"]):
        problems.append("인용 불일치: 원문에 없는 문구")
    else:
        r = src.iloc[0]
        out.update(source_company=r["company"], source_period=r["period"], source_section=r["section"],
                   source_url=r.get("source_url", ""), source_sentence=r["sentence"])
    sig = signals.set_index("id") if not signals.empty else signals
    for n in item.get("numbers", []):
        t = str(n.get("text", ""))
        if t not in item.get("text", ""):
            problems.append(f"숫자 불일치: '{t}'가 문장에 없음")
            continue
        if n.get("signal") not in sig.index:
            problems.append(f"숫자 불일치: 신호 {n.get('signal')} 없음")
            continue
        row = sig.loc[n["signal"]]
        if t not in str(row["value_text"]) and t not in str(row["evidence"]):
            problems.append(f"숫자 불일치: '{t}'가 신호 {n['signal']} 값/근거에 없음")
    out["verified"] = not problems
    out["problems"] = problems
    return out


def verify(draft: dict, changes: pd.DataFrame, signals: pd.DataFrame) -> dict:
    sentences = []
    for part in ("memo", "red_team"):
        for i, item in enumerate(draft.get(part, []), 1):
            s = check_sentence(item, changes, signals)
            s.update(part=part, no=i)
            sentences.append(s)
    return {"author": draft.get("author", ""), "written": draft.get("written", ""),
            "disclaimer": DISCLAIMER, "sentences": sentences}


def verify_file(draft_path: Path = DRAFT) -> dict:
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    changes = pd.read_csv(CHANGES, dtype=str)
    signals = pd.read_csv(SIGNALS, encoding="utf-8-sig") if SIGNALS.exists() else pd.DataFrame(columns=["id"])
    return verify(draft, changes, signals)


def save_checked(checked: dict, path: Path = CHECKED) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(checked, ensure_ascii=False, indent=2), encoding="utf-8")


def load_checked(path: Path = CHECKED) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
