"""DART OpenAPI 클라이언트.

하는 일
- 종목코드 → DART 고유번호(corp_code) 변환
- 기업의 정기공시(사업/반기/분기보고서) 목록 조회
- 보고서 원문(XML) 다운로드 + 로컬 캐시

보안 원칙
- API 키는 .env 에서만 읽고, 어떤 출력/에러 메시지에도 키가 찍히지 않도록 가린다(redact).
"""
from __future__ import annotations

import io
import os
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
from dotenv import load_dotenv

BASE = "https://opendart.fss.or.kr/api"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# DART 응답 상태코드 중 자주 보는 것 (전체: OpenDART 개발가이드 참고)
STATUS_MSG = {
    "010": "등록되지 않은 키입니다. .env 의 DART_API_KEY 를 확인하세요.",
    "011": "사용할 수 없는 키입니다.",
    "013": "조회된 데이터가 없습니다.",
    "020": "요청 제한을 초과했습니다(일 20,000건). 잠시 후 다시 시도하세요.",
    "100": "필드 값이 부적절합니다.",
    "800": "DART 시스템 점검 중입니다.",
}


class DartError(RuntimeError):
    pass


def redact(text: str, secret: str | None) -> str:
    """문자열에서 API 키를 *** 로 가린다. URL 쿼리의 crtfc_key=... 도 가린다."""
    text = re.sub(r"(crtfc_key=)[^&\s'\"]+", r"\1***", str(text))
    if secret:
        text = text.replace(secret, "***")
    return text


def load_api_key() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.getenv("DART_API_KEY", "").strip()
    if not key:
        raise DartError(
            "DART_API_KEY 가 없습니다. .env.example 을 복사해 .env 를 만들고 키를 넣어주세요."
        )
    return key


@dataclass
class Filing:
    rcept_no: str      # 접수번호 (보고서 고유 ID)
    report_nm: str     # 예: "사업보고서 (2025.12)", "[기재정정]사업보고서 (2024.12)"
    rcept_dt: str      # 접수일 YYYYMMDD
    corp_name: str

    @property
    def viewer_url(self) -> str:
        """사람이 열어볼 수 있는 DART 공시뷰어 주소 (출처 표기용)."""
        return f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={self.rcept_no}"


class DartClient:
    def __init__(self, api_key: str | None = None, pause: float = 0.3):
        self._key = api_key or load_api_key()
        self._pause = pause  # 연속 호출 사이 대기(초) — 서버 배려

    # ---------- 내부 공통 ----------
    def _get(self, endpoint: str, **params) -> requests.Response:
        params["crtfc_key"] = self._key
        try:
            resp = requests.get(f"{BASE}/{endpoint}", params=params, timeout=60)
            resp.raise_for_status()
        except requests.RequestException as e:  # 에러 메시지에 URL(=키 포함)이 섞여 나오므로 가림
            raise DartError(redact(f"DART 요청 실패({endpoint}): {e}", self._key)) from None
        finally:
            time.sleep(self._pause)
        return resp

    def _check_json(self, data: dict) -> dict:
        status = data.get("status")
        if status not in ("000", "013"):
            msg = STATUS_MSG.get(status, data.get("message", "알 수 없는 오류"))
            raise DartError(f"DART 오류 {status}: {msg}")
        return data

    # ---------- 기업 고유번호 ----------
    def corp_code_map(self) -> dict[str, dict]:
        """{종목코드: {corp_code, corp_name}} 전체 목록. 한 번 받아 캐시한다."""
        cache = RAW_DIR / "CORPCODE.xml"
        if not cache.exists():
            resp = self._get("corpCode.xml")
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(zf.read(zf.namelist()[0]))
        xml = cache.read_text(encoding="utf-8")
        out = {}
        for block in re.findall(r"<list>(.*?)</list>", xml, flags=re.S):
            stock = re.search(r"<stock_code>\s*(\d{6})\s*</stock_code>", block)
            if not stock:
                continue  # 비상장사
            out[stock.group(1)] = {
                "corp_code": re.search(r"<corp_code>(\d+)</corp_code>", block).group(1),
                "corp_name": re.search(r"<corp_name>(.*?)</corp_name>", block).group(1).strip(),
            }
        return out

    def company_info(self, corp_code: str) -> dict:
        """기업개황(정식 명칭, 설립일 등). 사명 변경 여부 확인용."""
        return self._check_json(self._get("company.json", corp_code=corp_code).json())

    # ---------- 주요 재무 (사후검증용) ----------
    def key_accounts(self, corp_code: str, year: int, reprt_code: str = "11011") -> list[dict]:
        """단일회사 주요계정(매출액·영업이익 등). 11011 = 사업보고서. 당기·전기·전전기 3개년이 함께 온다."""
        data = self._check_json(self._get("fnlttSinglAcnt.json", corp_code=corp_code,
                                          bsns_year=str(year), reprt_code=reprt_code).json())
        return data.get("list", [])

    # ---------- 공시 목록 ----------
    def list_periodic_filings(self, corp_code: str, bgn_de: str, end_de: str) -> list[Filing]:
        """정기공시(A) 목록. bgn_de/end_de 는 YYYYMMDD."""
        filings, page = [], 1
        while True:
            data = self._check_json(
                self._get(
                    "list.json", corp_code=corp_code, bgn_de=bgn_de, end_de=end_de,
                    pblntf_ty="A", page_no=page, page_count=100,
                ).json()
            )
            for row in data.get("list", []):
                filings.append(Filing(row["rcept_no"], row["report_nm"].strip(),
                                      row["rcept_dt"], row["corp_name"]))
            if page >= int(data.get("total_page", 1) or 1):
                break
            page += 1
        return filings

    # ---------- 원문 ----------
    def document_xml(self, rcept_no: str, stock_code: str) -> Path:
        """보고서 본문 XML을 받아 data/raw/{종목코드}/{접수번호}.xml 로 저장(이미 있으면 재사용)."""
        path = RAW_DIR / stock_code / f"{rcept_no}.xml"
        if path.exists():
            return path
        resp = self._get("document.xml", rcept_no=rcept_no)
        if resp.content[:2] != b"PK":  # zip 이 아니면 JSON 오류 응답
            self._check_json(resp.json())
            raise DartError(f"원문을 받지 못했습니다: {rcept_no}")
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            names = zf.namelist()
            # 본문은 '접수번호.xml'. 감사보고서 등 첨부는 '접수번호_00760.xml' 형태
            main = next((n for n in names if n == f"{rcept_no}.xml"), None) \
                or max(names, key=lambda n: zf.getinfo(n).file_size)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(zf.read(main))
        return path
