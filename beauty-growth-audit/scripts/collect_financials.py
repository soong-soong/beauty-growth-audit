"""사후검증용 연간 매출액·영업이익 수집 (DART OpenAPI 단일회사 주요계정, 연결 우선).

2023·2025 사업보고서를 받으면 2021~2025 다섯 해가 모두 나온다.
출력: data/processed/financials.csv
실행: python scripts/collect_financials.py
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.dart_client import DartClient, DartError  # noqa: E402

ACCOUNTS = {"매출액": "revenue", "영업이익": "operating_profit"}
COLS = [("thstrm_amount", 0), ("frmtrm_amount", 1), ("bfefrmtrm_amount", 2)]


def _num(v) -> float | None:
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "config" / "companies.yaml").read_text(encoding="utf-8"))
    client = DartClient()
    codes = client.corp_code_map()
    rows = []
    for c in cfg["companies"]:
        corp = codes[c["stock_code"]]["corp_code"]
        for year in (2025, 2023):
            try:
                items = client.key_accounts(corp, year)
            except DartError as e:
                print(f"  {c['name']} {year}: {e}")
                continue
            for fs in ("CFS", "OFS"):          # 연결이 있으면 연결, 없으면 별도
                sel = [i for i in items if i.get("fs_div") == fs and i.get("account_nm") in ACCOUNTS]
                if sel:
                    break
            for i in sel:
                for col, back in COLS:
                    v = _num(i.get(col))
                    if v is not None:
                        rows.append(dict(company=c["name"], stock_code=c["stock_code"], role=c["role"],
                                         year=year - back, metric=ACCOUNTS[i["account_nm"]], value_won=v,
                                         fs_div=fs, source=f"DART 사업보고서 {year} 주요계정 (rcept_no {i.get('rcept_no', '')})"))
        print(f"  {c['name']}: 완료")
    df = pd.DataFrame(rows).sort_values(["company", "metric", "year", "source"])
    df = df.drop_duplicates(["company", "metric", "year"], keep="first")   # 최신 보고서 값 우선
    out = ROOT / "data" / "processed" / "financials.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"저장: {out.relative_to(ROOT)} ({len(df)}행)")
    print(df.pivot_table(index=["company", "metric"], columns="year", values="value_won").div(1e8).round(0).to_string())


if __name__ == "__main__":
    main()
