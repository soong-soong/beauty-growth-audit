"""DART 보고서 XML → 분석용 섹션 텍스트 추출.

DART 원문은 이런 구조다 (태그는 대문자, 섹션이 중첩됨):
    <SECTION-1><TITLE>II. 사업의 내용</TITLE>
        <SECTION-2><TITLE>1. 사업의 개요</TITLE><P>...</P><TABLE>...</TABLE></SECTION-2>
        ...
    </SECTION-1>

뽑는 섹션
- business : 'II. 사업의 내용' (하위 1~7 포함)
- mdna     : 'IV. 이사의 경영진단 및 분석의견' (사업보고서에만 있는 경우가 많음)

참고: 한국 사업보고서에는 미국 10-K 같은 독립된 '위험요인(Risk Factors)' 섹션이 없다.
위험 관련 문장은 사업의 내용(산업 특성·경기변동·기타 참고사항)과 경영진단에 흩어져 있어,
M2에서 키워드로 문장을 골라낸다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup

TARGETS = {
    "business": "사업의내용",
    "mdna": "이사의경영진단",
}

# ---------------------------------------------------------------- 보고서명 해석

_PERIOD_RE = re.compile(r"\((\d{4})\.(\d{2})\)")


@dataclass
class ReportMeta:
    kind: str          # annual / half / quarter
    year: int          # 회계연도
    month: int         # 기준월 (12, 06, 03, 09)
    is_correction: bool

    @property
    def period(self) -> str:
        return f"{self.year}.{self.month:02d}"


def parse_report_name(report_nm: str) -> ReportMeta | None:
    """'[기재정정]사업보고서 (2024.12)' → ReportMeta(annual, 2024, 12, True)."""
    m = _PERIOD_RE.search(report_nm)
    if not m:
        return None
    if "사업보고서" in report_nm:
        kind = "annual"
    elif "반기보고서" in report_nm:
        kind = "half"
    elif "분기보고서" in report_nm:
        kind = "quarter"
    else:
        return None
    return ReportMeta(kind, int(m.group(1)), int(m.group(2)),
                      is_correction="정정" in report_nm)


def select_filings(filings, annual_years, include_latest_interim=True):
    """기간별로 보고서 1건씩 고른다.

    - 같은 기간에 정정본이 여러 개면 '가장 나중에 접수된 것'(최종본)을 쓴다.
    - 반기/분기보고서는 가장 최근 1건만 (최신 동향 확인용).
    반환: [(filing, ReportMeta), ...] 기간순 정렬
    """
    best = {}
    for f in filings:
        meta = parse_report_name(f.report_nm)
        if meta is None:
            continue
        key = (meta.kind, meta.period)
        if key not in best or f.rcept_dt > best[key][0].rcept_dt:
            best[key] = (f, meta)

    chosen = [v for (kind, _), v in best.items()
              if kind == "annual" and v[1].year in set(annual_years)]

    if include_latest_interim:
        all_interims = [v for (kind, _), v in best.items() if kind in ("half", "quarter")]
        latest_annual = max((m.period for _, m in chosen), default="0000.00")
        recent = [v for v in all_interims if v[1].period > latest_annual]
        if recent:
            latest = max(recent, key=lambda v: v[1].period)
            chosen.append(latest)
            # 같은 분기끼리 비교하려고 전년 동기 보고서도 함께 (예: 2026.09 ↔ 2025.09)
            lm = latest[1]
            prev = [v for v in all_interims
                    if v[1].year == lm.year - 1 and v[1].month == lm.month]
            if prev:
                chosen.append(prev[0])

    return sorted(chosen, key=lambda v: (v[1].period, v[1].kind))


# ---------------------------------------------------------------- XML 파싱

@dataclass
class Section:
    title: str
    text: str
    subsections: list["Section"] = field(default_factory=list)

    def to_dict(self):
        return {"title": self.title, "text": self.text,
                "subsections": [s.to_dict() for s in self.subsections]}


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


_VALID_ENTITY = re.compile(r"&(?=(?:amp|lt|gt|quot|apos|#\d+|#x[0-9A-Fa-f]+);)")


def _clean(xml_text: str) -> str:
    # DART 전용 기호: &cr; = 줄바꿈, &nbsp; = 공백
    xml_text = xml_text.replace("&cr;", "\n").replace("&nbsp;", " ")
    # XML이 아는 엔티티(&amp; &lt; &#123; 등)가 아닌 '&'는 전부 글자 '&'로 취급
    return re.sub(r"&", "&amp;", _VALID_ENTITY.sub("\x00", xml_text)).replace("\x00", "&")


def _load(xml_text: str) -> BeautifulSoup:
    return BeautifulSoup(_clean(xml_text), "lxml-xml")


def _is_text_table(table) -> bool:
    """숫자표가 아니라 '글 상자'로 쓰인 표인지 판단 (셀 평균 글자수가 길면 문장으로 본다)."""
    cells = [c.get_text(" ", strip=True) for c in table.find_all(re.compile(r"^(TD|TE|TU|TH)$", re.I))]
    cells = [c for c in cells if c]
    if not cells:
        return False
    hangul_ratio = sum(len(re.findall(r"[가-힣]", c)) for c in cells) / max(1, sum(len(c) for c in cells))
    return sum(len(c) for c in cells) / len(cells) >= 40 and hangul_ratio > 0.3


_SECTION = re.compile(r"^SECTION-\d+$", re.I)
_CONTAINERS = {"LIBRARY"}  # 내용을 감싸기만 하는 태그 → 안으로 들어가서 읽는다


def _collect(node, parts: list[str]):
    for child in node.children:
        name = getattr(child, "name", None)
        if name is None:
            continue
        upper = name.upper()
        if _SECTION.match(upper) or upper == "TITLE":
            continue
        if upper in _CONTAINERS:
            _collect(child, parts)
            continue
        if upper in ("TABLE", "TABLE-GROUP"):
            tables = [child] if upper == "TABLE" else child.find_all(re.compile("^TABLE$", re.I))
            for t in tables:
                if _is_text_table(t):
                    parts.append(t.get_text("\n", strip=True))
            continue
        txt = child.get_text(" ", strip=True)
        if txt:
            parts.append(txt)


def _block_text(node) -> str:
    """섹션 노드에서 '자기 몫'의 본문만 (하위 SECTION 과 숫자표는 제외)."""
    parts: list[str] = []
    _collect(node, parts)
    text = "\n".join(parts)
    text = re.sub(r"[ \t　\xa0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def _child_sections(node):
    """바로 아래 단계 하위 섹션 (LIBRARY 안에 들어 있어도 찾는다)."""
    return [s for s in node.find_all(_SECTION)
            if s.find_parent(_SECTION) is node]


def _build(node) -> Section:
    title_tag = node.find(re.compile("^TITLE$", re.I))
    title = title_tag.get_text(" ", strip=True) if title_tag else ""
    subs = [_build(c) for c in _child_sections(node)]
    return Section(title=title, text=_block_text(node), subsections=subs)


def full_text(sec: Section) -> str:
    """하위 섹션까지 이어붙인 전체 본문 (소제목 포함)."""
    chunks = [sec.text] if sec.text else []
    for s in sec.subsections:
        chunks.append(f"[{s.title}]")
        sub = full_text(s)
        if sub:
            chunks.append(sub)
    return "\n".join(chunks)


_SEC1_START = re.compile(r"<SECTION-1\b", re.I)
_TITLE_RE = re.compile(r"<TITLE\b[^>]*>(.*?)</TITLE>", re.I | re.S)


def extract_sections(xml_text: str) -> dict[str, Section]:
    """{'business': Section, 'mdna': Section} — 없는 섹션은 빠진다.

    원문 전체를 한 번에 파싱하면, 어딘가 태그 하나만 깨져도 뒤 섹션들이 통째로
    앞 섹션 안으로 빨려 들어간다(재무제표 수백만 자가 '사업의 내용'에 붙는 현상).
    그래서 대분류(SECTION-1) 경계에서 원문을 먼저 자르고, 필요한 조각만 파싱한다.
    """
    starts = [m.start() for m in _SEC1_START.finditer(xml_text)] + [len(xml_text)]
    found = {}
    for a, b in zip(starts, starts[1:]):
        chunk = xml_text[a:b]
        t = _TITLE_RE.search(chunk)
        if not t:
            continue
        title = _norm(re.sub(r"<[^>]+>", "", t.group(1)))
        for key, needle in TARGETS.items():
            if key not in found and needle in title:
                node = _load(chunk).find(_SECTION)
                if node is not None:
                    found[key] = _build(node)
    return found


def read_xml(path) -> str:
    """원문 디코딩. 선언은 UTF-8인데 실제로는 EUC-KR(CP949)인 파일이 있어(2022년 이전 제출본 등)
    UTF-8로 먼저 시도하고, 실패하면 CP949로 읽는다."""
    raw = open(path, "rb").read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp949", errors="replace")
