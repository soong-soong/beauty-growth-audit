"""M1: 사업보고서 수집 + 섹션 추출.

실행 (프로젝트 폴더에서):
    python scripts/collect_reports.py              # config 의 전체 기업
    python scripts/collect_reports.py 086450       # 특정 종목만

결과
    data/processed/sections/{종목코드}_{기간}_{종류}.json   ← 섹션 본문 + 출처
    data/processed/reports_manifest.csv                   ← 수집 목록 한눈에 보기
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.dart_client import DartClient, DartError  # noqa: E402
from modules.sections import extract_sections, full_text, read_xml, select_filings  # noqa: E402

OUT_DIR = ROOT / "data" / "processed" / "sections"
MANIFEST = ROOT / "data" / "processed" / "reports_manifest.csv"


def main(only: list[str]):
    cfg = yaml.safe_load((ROOT / "config" / "companies.yaml").read_text(encoding="utf-8"))
    coll = cfg["collection"]
    companies = [c for c in cfg["companies"] if not only or c["stock_code"] in only]

    client = DartClient()
    codes = client.corp_code_map()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    bgn = f"{min(coll['annual_years'])}0101"
    end = date.today().strftime("%Y%m%d")

    for comp in companies:
        stock = comp["stock_code"]
        if stock not in codes:
            print(f"[건너뜀] {comp['name']}({stock}): DART에서 종목코드를 찾지 못함")
            continue
        corp_code = codes[stock]["corp_code"]
        info = client.company_info(corp_code)
        print(f"\n=== {comp['name']} ({stock})  DART 정식명칭: {info.get('corp_name')}"
              f"  설립일: {info.get('est_dt')}")
        bare = lambda s: re.sub(r"\(주\)|주식회사|\s", "", s or "")  # noqa: E731
        known = {bare(n) for n in [comp["name"], *comp.get("aliases", [])]}
        if info.get("corp_name") and bare(info["corp_name"]) not in known:
            print(f"  ⚠ config 이름({comp['name']})과 DART 이름({info['corp_name']})이 다릅니다.")

        filings = client.list_periodic_filings(corp_code, bgn, end)
        chosen = select_filings(filings, coll["annual_years"], coll["include_latest_interim"])
        print(f"  정기공시 {len(filings)}건 중 {len(chosen)}건 선택")

        for f, meta in chosen:
            try:
                path = client.document_xml(f.rcept_no, stock)
            except DartError as e:
                print(f"  [실패] {f.report_nm}: {e}")
                continue
            secs = extract_sections(read_xml(path))
            record = {
                "company": comp["name"], "stock_code": stock, "corp_code": corp_code,
                "dart_corp_name": f.corp_name,
                "report_nm": f.report_nm, "rcept_no": f.rcept_no, "rcept_dt": f.rcept_dt,
                "kind": meta.kind, "period": meta.period, "fiscal_year": meta.year,
                "is_correction": meta.is_correction, "source_url": f.viewer_url,
                "collected_on": date.today().isoformat(),
                "sections": {k: {**s.to_dict(), "full_text": full_text(s)} for k, s in secs.items()},
            }
            out = OUT_DIR / f"{stock}_{meta.period.replace('.', '')}_{meta.kind}.json"
            out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")

            biz = record["sections"].get("business", {}).get("full_text", "")
            mdna = record["sections"].get("mdna", {}).get("full_text", "")
            rows.append({
                "company": comp["name"], "stock_code": stock, "period": meta.period,
                "kind": meta.kind, "report_nm": f.report_nm, "rcept_dt": f.rcept_dt,
                "business_chars": len(biz), "mdna_chars": len(mdna),
                "business_subsections": len(record["sections"].get("business", {}).get("subsections", [])),
                "source_url": f.viewer_url, "file": out.name,
            })
            flag = "" if biz else "  ⚠ 사업의 내용 섹션을 못 찾음"
            print(f"  ✓ {f.report_nm:<28} 사업의내용 {len(biz):>7,}자 / 경영진단 {len(mdna):>6,}자{flag}")

    if rows:
        new = pd.DataFrame(rows)
        if MANIFEST.exists() and only:  # 일부 종목만 돌린 경우 기존 목록과 합치기
            old = pd.read_csv(MANIFEST, dtype={"stock_code": str})
            new = pd.concat([old[~old.stock_code.isin(only)], new])
        new.sort_values(["stock_code", "period"]).to_csv(MANIFEST, index=False, encoding="utf-8-sig")
        print(f"\n목록 저장: {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except DartError as e:
        print(f"\n[중단] {e}")
        sys.exit(1)
