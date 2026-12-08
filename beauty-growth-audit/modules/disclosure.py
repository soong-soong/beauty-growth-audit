"""① 공시 변화 탐지 (Lazy Prices 방식).

Lazy Prices (Cohen, Malloy & Nguyen, 2020, Journal of Finance):
  기업이 보고서 문구를 전년과 다르게 바꾸면, 그 변화가 미래 실적·주가에 대한 정보를 담고 있다.
  → 전년 대비 문서 유사도가 낮을수록(=많이 바꿀수록) 주목할 신호.

이 모듈이 하는 일
1. 문장 분리         split_sentences
2. 문서 유사도       doc_similarity     (문자 n-gram vs 단어 단위, 두 방식 비교)
3. 문장 변화 추출     compare_sentences  (그대로 / 변경 / 신규 / 삭제)
4. 키워드 규칙 분류   RuleClassifier     (5개 카테고리 + 위험 문장 표시)
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CATEGORY_ETC = "기타"

# ---------------------------------------------------------------- 1. 문장 분리

_BULLET = re.compile(
    r"^\s*(?:[-–·•○●◦□■▶▷※*]+|\(?\d{1,2}\)|\d{1,2}\.(?!\d)|[가-하]\.|\([가-하]\)|[①-⑳])\s*"
)
# 문장 끝: '~다.' '~음.' 등 뒤에 공백이 없어도 자른다 (DART 원문은 "있습니다.2) 전문의약품"처럼 붙어 있음)
_SENT_END = re.compile(r"(?<=[다음함임됨요])\.\s*")
# 한 줄에 이어 붙은 목록 항목 "개발- 홈쇼핑, ..." → 항목별로 자른다 (K-뷰티, e-커머스 같은 단어는 건드리지 않음)
_INLINE_ITEM = re.compile(r"(?<=[가-힣)])\s?-\s?(?=[가-힣'\"‘“])")
# 문장이 아닌 것: 이미지 파일명, 재무제표 각주
_NOISE = re.compile(r"\.(?:jpg|jpeg|png|gif|bmp)\b|^\(\*\d*\)|^\*\d", re.I)


def _hangul_ratio(s: str) -> float:
    chars = re.sub(r"\s", "", s)
    return len(re.findall(r"[가-힣]", chars)) / max(1, len(chars))


def split_sentences(text: str, min_chars: int = 20, min_hangul_ratio: float = 0.4) -> list[str]:
    """한국어 공시 본문 → 문장 목록 (중복 제거, 순서 유지)."""
    out, seen = [], set()
    # "있습니다 . 지금" / "다 ," 처럼 문장부호 앞에 공백이 들어간 원문(PDF 변환본 등) 정리
    text = re.sub(r"\s+([.,])", r"\1", text)
    for line in text.split("\n"):
        for chunk in _SENT_END.split(line):
            for piece in _INLINE_ITEM.split(chunk):
                s = _BULLET.sub("", piece).strip()
                s = re.sub(r"\s+", " ", s)
                if s and not s.endswith(".") and re.search(r"[다음함임됨요]$", s):
                    s += "."
                if len(s) < min_chars or _hangul_ratio(s) < min_hangul_ratio or _NOISE.search(s):
                    continue
                if s not in seen:
                    seen.add(s)
                    out.append(s)
    return out


def normalize(s: str) -> str:
    """비교용 정규화: 숫자는 모두 0으로 (연도·금액만 바뀐 문장은 '그대로'로 보기 위해)."""
    return re.sub(r"\d+(?:[.,]\d+)*", "0", s)


def sentence_id(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------- 2. 문서 유사도

def _vectorizer(kind: str) -> TfidfVectorizer:
    if kind == "char":
        # 문자 2~4글자 조각: 조사가 붙어도("해외에서"/"해외로") 공통 조각 "해외"를 잡는다
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    if kind == "word":
        # 띄어쓰기 단위: "해외에서"와 "해외로"를 완전히 다른 단어로 본다 (비교용)
        return TfidfVectorizer(token_pattern=r"[가-힣A-Za-z0-9]+", sublinear_tf=True)
    raise ValueError(kind)


def doc_similarity(texts: list[str], kind: str = "char") -> np.ndarray:
    """같은 기업의 여러 시점 문서 → 바로 이전 문서와의 코사인 유사도 배열 (첫 값은 nan).

    IDF(희귀 단어 가중치)는 그 기업의 전 기간 문서로 함께 학습해 연도 간 기준을 통일한다.
    """
    norm = [normalize(t) for t in texts]
    X = _vectorizer(kind).fit_transform(norm)
    sims = [np.nan] + [float(cosine_similarity(X[i - 1], X[i])[0, 0]) for i in range(1, len(texts))]
    return np.array(sims)


# ---------------------------------------------------------------- 3. 문장 변화

@dataclass
class Change:
    change_type: str     # 변경 / 신규 / 삭제
    sentence: str        # 신규·변경: 올해 문장 / 삭제: 작년 문장
    prev_sentence: str   # 변경일 때 짝지어진 작년 문장
    similarity: float


def compare_sentences(prev: list[str], cur: list[str],
                      unchanged: float = 0.80, modified: float = 0.50):
    """작년 문장 목록 vs 올해 문장 목록 → (변화 목록, 그대로 유지된 문장 수)."""
    if not prev or not cur:
        changes = [Change("신규", s, "", 0.0) for s in cur] + \
                  [Change("삭제", s, "", 0.0) for s in prev]
        return changes, 0
    vec = _vectorizer("char").fit([normalize(s) for s in prev + cur])
    P = vec.transform([normalize(s) for s in prev])
    C = vec.transform([normalize(s) for s in cur])
    S = cosine_similarity(C, P)                       # [올해 문장 × 작년 문장]

    changes, kept = [], 0
    best_prev = S.argmax(axis=1)
    for i, s in enumerate(cur):
        sim = float(S[i, best_prev[i]])
        if sim >= unchanged:
            kept += 1
        elif sim >= modified:
            changes.append(Change("변경", s, prev[best_prev[i]], sim))
        else:
            changes.append(Change("신규", s, "", sim))
    best_cur = S.max(axis=0)
    for j, s in enumerate(prev):
        if best_cur[j] < modified:
            changes.append(Change("삭제", s, "", float(best_cur[j])))
    return changes, kept


# ---------------------------------------------------------------- 4. 규칙 분류

class RuleClassifier:
    """키워드 규칙 분류기 — LLM과 비교할 기준선(baseline)."""

    def __init__(self, categories: dict[str, list[str]], priority: list[str],
                 risk_keywords: list[str]):
        self.categories = {k: [w.lower() for w in v] for k, v in categories.items()}
        self.priority = priority
        self.risk = [w.lower() for w in risk_keywords]

    @classmethod
    def from_config(cls, cfg: dict) -> "RuleClassifier":
        return cls(cfg["categories"], cfg["priority"], cfg["risk_keywords"])

    def labels(self, sentence: str) -> list[str]:
        s = sentence.lower()
        return [c for c, words in self.categories.items() if any(w in s for w in words)]

    def primary(self, sentence: str) -> str:
        labs = self.labels(sentence)
        for c in self.priority:
            if c in labs:
                return c
        return labs[0] if labs else CATEGORY_ETC

    def matched_keywords(self, sentence: str) -> list[str]:
        s = sentence.lower()
        return sorted({w for words in self.categories.values() for w in words if w in s})

    def is_risk(self, sentence: str) -> bool:
        s = sentence.lower()
        return any(w in s for w in self.risk)
