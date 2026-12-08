"""M2 테스트: 문장 분리, 변화 탐지, 규칙 분류 (실제 DART 원문에서 본 사례 기반)."""
from pathlib import Path

import yaml

from modules.disclosure import (
    RuleClassifier, compare_sentences, doc_similarity, normalize, split_sentences,
)

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config" / "disclosure.yaml").read_text(encoding="utf-8"))


def test_split_glued_sentences_and_inline_items():
    text = ("높은 직거래 판매 비중은 시너지 효과를 창출할 것으로 기대됩니다.2) 전문의약품 부문 당사는 차별화된 "
            "전문의약품 출시를 통해 시장 경쟁력을 확보하고자 노력하고 있습니다.\n"
            "'센텔리안24'의 지속 성장을 위한 라인 확대 및 신상품 개발- 홈쇼핑, 대형마트, 백화점 등 유통채널 지속적 확대")
    s = split_sentences(text)
    assert s[0].endswith("기대됩니다.")
    assert s[1].startswith("전문의약품 부문")           # "2)" 번호 제거
    assert any(x.startswith("홈쇼핑, 대형마트") for x in s)  # 목록 항목 분리


def test_split_keeps_hyphenated_words_and_drops_noise():
    s = split_sentences("K-뷰티 브랜드의 e-커머스 채널 매출이 빠르게 증가하고 있습니다.\n"
                        "연구소 조직도.jpg 연구소 조직도_2025 자료입니다\n"
                        "(*1) 당기 중 유형자산 취득과 관련하여 미지급금이 증가하였습니다.")
    assert s == ["K-뷰티 브랜드의 e-커머스 채널 매출이 빠르게 증가하고 있습니다."]


def test_numbers_only_change_is_unchanged():
    prev = ["당사의 2024년 화장품 매출은 1,234억원으로 전년 대비 10% 증가하였습니다."]
    cur = ["당사의 2025년 화장품 매출은 1,560억원으로 전년 대비 26% 증가하였습니다."]
    assert normalize(prev[0]) == normalize(cur[0])
    changes, kept = compare_sentences(prev, cur)
    assert kept == 1 and changes == []


def test_detects_new_modified_deleted():
    prev = ["헬스케어 사업부의 경우 화장품 사업, 건강기능식품 사업, 생활용품 사업으로 이루어져 있습니다.",
            "당사는 웹 전시회와 화상 회의를 통해 글로벌 파머징 시장과 소통하고 있습니다."]
    cur = ["헬스앤뷰티 사업부의 경우 화장품 사업, 건강기능식품 사업, 생활용품 사업으로 이루어져 있습니다.",
           "틱톡과 인스타그램 인플루언서 유가 시딩을 확대하고 있습니다."]
    changes, kept = compare_sentences(prev, cur, CFG["thresholds"]["unchanged"],
                                      CFG["thresholds"]["modified"])
    types = {c.change_type for c in changes}
    assert kept == 1 or "변경" in types          # 부문 이름만 바뀐 문장은 '그대로' 또는 '변경'
    assert "신규" in types and "삭제" in types


def test_doc_similarity_char_vs_word():
    a = "당사는 해외에서 매출이 증가하고 있습니다. 해외 채널 확대를 추진합니다."
    b = "당사는 해외로 매출이 늘고 있습니다. 해외 채널 확장을 추진합니다."
    c = doc_similarity([a, b], "char")[1]
    w = doc_similarity([a, b], "word")[1]
    assert c > w   # 조사 차이에 문자 n-gram이 더 강함


def test_rule_classifier():
    r = RuleClassifier.from_config(CFG)
    assert r.primary("올리브영 등 오프라인 유통망까지 확장하며 해외수출을 진행하고 있습니다.") == "플랫폼·채널 의존"
    assert r.primary("미국 관세 정책 변화가 수출에 영향을 미칠 수 있습니다.") == "관세·통상·환율"
    assert r.is_risk("미국 관세 정책 변화가 수출에 영향을 미칠 수 있습니다.")
    assert r.primary("당사는 1968년에 창립하였습니다.") == "기타"


def test_split_space_before_period():
    s = split_sentences("올해 국내외 경제환경 전망이 밝지 않습니다 . 고환율 · 고금리 리스크도 해소되지 않았습니다 .")
    assert s == ["올해 국내외 경제환경 전망이 밝지 않습니다.", "고환율 · 고금리 리스크도 해소되지 않았습니다."]


def test_agreement_and_kappa_labels():
    import pandas as pd
    from modules.llm_classify import agreement, interpret_kappa
    a = pd.Series(["해외지역", "기타", "기타", "", None])
    b = pd.Series(["해외지역", "기타", "해외지역", "기타", "기타"])
    r = agreement(a, b)
    assert r["n"] == 3 and r["accuracy"] == round(2 / 3, 3)   # 빈칸·None 행은 제외
    assert interpret_kappa(float("nan")) == "-"                  # 아직 사람 라벨이 없을 때
    assert interpret_kappa(0.85) == "거의 완벽"
