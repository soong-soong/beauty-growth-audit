"""LLM 분류 + 사람 라벨 검증.

두 가지 경로
- API 키가 있으면: classify_with_api() 로 Claude API 호출 (prompts/classify_changes.md 사용)
- 키가 없으면: Claude Code 세션에서 같은 프롬프트로 분류해 둔 CSV(llm_labels.csv)를 읽는다

검증
- make_label_sheet(): 사람이 직접 라벨링할 문장 50개를 뽑아 '블라인드' 시트로 내보냄
  (규칙·LLM 결과를 숨겨야 사람이 영향받지 않음)
- agreement(): 두 라벨 열의 일치율과 Cohen's kappa
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "prompts" / "classify_changes.md"
OUT = ROOT / "data" / "processed" / "disclosure"
LLM_LABELS = OUT / "llm_labels.csv"

CATEGORIES = ["플랫폼·채널 의존", "해외지역", "관세·통상·환율", "신사업·사업전환", "기타"]
MODEL = "claude-opus-5-5"

_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "category": {"type": "string", "enum": CATEGORIES},
                    "risk": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "category", "risk", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}


def load_prompt() -> str:
    text = PROMPT_PATH.read_text(encoding="utf-8")
    return text.split("---", 1)[-1].strip()   # 머리말(설명) 제외한 본문만


def has_api_credentials() -> bool:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    return bool(os.getenv("ANTHROPIC_API_KEY", "").strip())


# ---------------------------------------------------------------- API 경로

def classify_with_api(rows: pd.DataFrame, batch_size: int = 40) -> pd.DataFrame:
    """rows: change_id, change_type, sentence 열을 가진 표 → llm_category, llm_risk, llm_reason."""
    import anthropic  # 키가 있을 때만 필요

    client = anthropic.Anthropic()
    system = load_prompt()
    out = []
    for start in range(0, len(rows), batch_size):
        chunk = rows.iloc[start:start + batch_size]
        items = [{"id": r.change_id, "type": r.change_type, "sentence": r.sentence}
                 for r in chunk.itertuples()]
        try:
            resp = client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=system,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": "low",
                               "format": {"type": "json_schema", "schema": _SCHEMA}},
                messages=[{"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
            )
        except anthropic.AuthenticationError:
            raise RuntimeError("Anthropic API 키가 올바르지 않습니다. .env 를 확인하세요.") from None
        except anthropic.RateLimitError:
            raise RuntimeError("API 요청 한도에 걸렸습니다. 잠시 후 다시 실행하세요.") from None
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"API 오류 ({e.status_code})") from None
        except anthropic.APIConnectionError:
            raise RuntimeError("네트워크 오류: 인터넷 연결을 확인하세요.") from None
        if resp.stop_reason == "refusal":
            continue  # 이 묶음은 분류 실패로 두고 넘어감
        text = next(b.text for b in resp.content if b.type == "text")
        for r in json.loads(text)["results"]:
            out.append({"change_id": r["id"], "llm_category": r["category"],
                        "llm_risk": r["risk"], "llm_reason": r["reason"],
                        "llm_source": f"api:{resp.model}"})
    return pd.DataFrame(out)


def load_llm_labels() -> pd.DataFrame:
    if not LLM_LABELS.exists():
        return pd.DataFrame(columns=["change_id", "llm_category", "llm_risk", "llm_reason", "llm_source"])
    return pd.read_csv(LLM_LABELS)


# ---------------------------------------------------------------- 사람 라벨링

def make_label_sheet(changes: pd.DataFrame, n: int = 50, seed: int = 42) -> pd.DataFrame:
    """규칙 카테고리별로 고르게 n개를 뽑는다 (메인 케이스는 우선 포함).

    반환 표에는 규칙·LLM 결과가 없다 → 사람이 먼저 판단하고, 비교는 나중에.
    """
    pool = changes[changes["sentence"].str.len().between(25, 300)].copy()
    main = pool[pool["role"] == "main"]
    picked = main.sample(min(len(main), n // 5), random_state=seed)
    rest = pool.drop(picked.index)
    per_cat = max(1, (n - len(picked)) // len(CATEGORIES))
    for cat in CATEGORIES:
        sub = rest[rest["rule_category"] == cat]
        picked = pd.concat([picked, sub.sample(min(len(sub), per_cat), random_state=seed)])
    if len(picked) < n:
        picked = pd.concat([picked, rest.drop(picked.index, errors="ignore")
                                         .sample(n - len(picked), random_state=seed)])
    picked = picked.sample(frac=1, random_state=seed).head(n)   # 순서 섞기
    sheet = picked[["change_id", "company", "period", "change_type", "sentence", "prev_sentence"]].copy()
    sheet.insert(0, "no", range(1, len(sheet) + 1))
    sheet["human_category"] = ""
    sheet["human_risk"] = ""
    sheet["memo"] = ""
    return sheet


# ---------------------------------------------------------------- 일치율

def agreement(a: pd.Series, b: pd.Series) -> dict:
    """두 라벨 열의 일치율과 Cohen's kappa (둘 다 값이 있는 행만)."""
    mask = a.notna() & b.notna() & (a.astype(str).str.strip() != "") & (b.astype(str).str.strip() != "")
    a, b = a[mask].astype(str).str.strip(), b[mask].astype(str).str.strip()
    if len(a) == 0:
        return {"n": 0, "accuracy": None, "kappa": None}
    return {"n": int(len(a)),
            "accuracy": round(float((a == b).mean()), 3),
            "kappa": round(float(cohen_kappa_score(a, b)), 3)}


def interpret_kappa(k: float | None) -> str:
    """Landis & Koch (1977) 해석 기준."""
    if k is None or k != k:      # None 또는 NaN(아직 비교 불가)
        return "-"
    for cut, label in [(0.8, "거의 완벽"), (0.6, "상당한 일치"), (0.4, "중간 수준"),
                       (0.2, "약한 일치"), (0.0, "미미")]:
        if k > cut:
            return label
    return "우연 이하"
