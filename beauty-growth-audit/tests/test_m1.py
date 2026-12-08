"""M1 테스트: DART 키 없이 돌아가는 부분(보고서 선택, 섹션 추출, 키 가리기)을 검증."""
from pathlib import Path

from modules.dart_client import Filing, redact
from modules.sections import extract_sections, full_text, parse_report_name, read_xml, select_filings

FIX = Path(__file__).parent / "fixtures" / "sample_dart.xml"


def test_parse_report_name():
    m = parse_report_name("[기재정정]사업보고서 (2024.12)")
    assert (m.kind, m.year, m.month, m.is_correction) == ("annual", 2024, 12, True)
    assert parse_report_name("분기보고서 (2026.09)").kind == "quarter"
    assert parse_report_name("주요사항보고서(유상증자결정)") is None


def test_select_filings_prefers_latest_correction_and_latest_interim():
    fs = [
        Filing("1", "사업보고서 (2024.12)", "20250318", "A"),
        Filing("2", "[기재정정]사업보고서 (2024.12)", "20250520", "A"),
        Filing("3", "사업보고서 (2025.12)", "20260317", "A"),
        Filing("4", "반기보고서 (2026.06)", "20260814", "A"),
        Filing("5", "분기보고서 (2026.09)", "20261114", "A"),
        Filing("6", "사업보고서 (2019.12)", "20200320", "A"),  # 범위 밖
        Filing("7", "분기보고서 (2025.09)", "20251114", "A"),  # 전년 동기
        Filing("8", "분기보고서 (2025.03)", "20250515", "A"),  # 다른 분기 → 제외
    ]
    chosen = select_filings(fs, annual_years=[2024, 2025])
    assert [f.rcept_no for f, _ in chosen] == ["2", "7", "3", "5"]


def test_extract_sections():
    secs = extract_sections(read_xml(FIX))
    assert set(secs) == {"business", "mdna"}
    biz = secs["business"]
    assert [s.title for s in biz.subsections] == ["1. 사업의 개요", "7. 기타 참고사항"]
    text = full_text(biz)
    assert "R&D 투자" in text                      # 이스케이프 안 된 & 처리
    assert "아마존" in text
    assert "관세 정책" in text                      # 글 상자형 표는 본문으로 유지
    assert "1,234" not in text                      # 숫자표는 제외
    assert "회사의 개요" not in text                # 다른 섹션이 섞이지 않음
    assert "헬스케어 부문" in full_text(secs["mdna"])


def test_redact_hides_key():
    key = "abcdef1234567890"
    msg = f"HTTPSConnectionPool url: /api/list.json?crtfc_key={key}&corp_code=1 failed; key={key}"
    out = redact(msg, key)
    assert key not in out and "crtfc_key=***" in out


def test_library_wrapper_and_dart_entities():
    secs = extract_sections(read_xml(FIX))
    biz = secs["business"]
    # LIBRARY 로 감싸진 하위 섹션도 찾는다
    assert [s.title for s in biz.subsections] == ["1. 사업의 개요", "7. 기타 참고사항"]
    text = full_text(biz)
    assert "채널의 판매수수료" in text and "변동은\n수익성" in text   # &nbsp; / &cr; 처리


def test_broken_tag_does_not_leak_into_other_sections():
    secs = extract_sections(read_xml(FIX))
    assert "대손충당금" not in full_text(secs["business"])
    mdna = full_text(secs["mdna"])
    assert "헬스케어 부문" in mdna and "대손충당금" not in mdna


def test_cp949_file_declared_as_utf8(tmp_path):
    xml = FIX.read_text(encoding="utf-8")
    p = tmp_path / "old.xml"
    p.write_bytes(xml.encode("cp949"))   # 선언은 utf-8, 실제 바이트는 cp949
    assert "사업의 내용" in read_xml(p)
    assert "business" in extract_sections(read_xml(p))
