"""M2 분류 일치도 평가: 규칙 vs LLM vs 사람.

- 규칙 vs LLM : 메인 케이스(디케이센텔리안) 전체 + 라벨 시트 50문장
- 사람 vs 규칙, 사람 vs LLM : label_sheet.csv 의 human_category 를 채운 뒤에 계산됨

출력: data/processed/disclosure/agreement.csv, confusion_rule_llm.csv
실행: python scripts/evaluate_labels.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.llm_classify import CATEGORIES, OUT, agreement, interpret_kappa, load_llm_labels  # noqa: E402


def _bool_str(s: pd.Series) -> pd.Series:
    m = {"true": "1", "1": "1", "y": "1", "yes": "1", "o": "1",
         "false": "0", "0": "0", "n": "0", "no": "0", "x": "0"}
    return s.astype(str).str.strip().str.lower().map(m)


def _read_sheet(path: Path) -> pd.DataFrame:
    """엑셀에서 저장하면 CP949(ANSI)로 바뀔 수 있어 두 인코딩 모두 시도."""
    try:
        return pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, dtype=str, encoding="cp949")


def _apply_xlsx(sheet: pd.DataFrame, xlsx: Path) -> pd.DataFrame:
    """label_sheet.xlsx(드롭다운 시트)에 채운 값이 있으면 그 값을 사람 라벨로 쓴다."""
    if not xlsx.exists():
        return sheet
    x = pd.read_excel(xlsx, sheet_name="라벨링", dtype=str)
    x = x.rename(columns={"카테고리 ▼": "human_category", "위험 ▼": "human_risk", "메모(선택)": "memo"})
    x = x[["change_id", "human_category", "human_risk", "memo"]].dropna(subset=["change_id"])
    # 드롭다운 대신 숫자 1~5를 직접 친 경우 카테고리 이름으로 변환
    num = {str(i): c for i, c in enumerate(CATEGORIES, 1)}
    x["human_category"] = x["human_category"].str.strip().str.replace(r"\.0$", "", regex=True).map(
        lambda v: num.get(v, v) if isinstance(v, str) else v)
    if x["human_category"].fillna("").str.strip().eq("").all():
        return sheet
    print(f"사람 라벨: {xlsx.name} 에서 읽음")
    return sheet.drop(columns=["human_category", "human_risk", "memo"], errors="ignore").merge(
        x, on="change_id", how="left")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    changes = pd.read_csv(OUT / "changes.csv", dtype={"stock_code": str, "period": str, "prev_period": str})
    llm = load_llm_labels()
    if llm.empty:
        print("llm_labels.csv 가 없습니다. scripts/make_labeling.py --api 로 먼저 분류하세요.")
        return
    df = changes.merge(llm, on="change_id", how="inner")
    df["rule_risk"] = df["risk_flag"].astype(bool).astype(int).astype(str)
    df["llm_risk01"] = _bool_str(df["llm_risk"])

    sheet = _apply_xlsx(_read_sheet(OUT / "label_sheet.csv"), OUT / "label_sheet.xlsx").merge(
        df[["change_id", "rule_category", "llm_category", "rule_risk", "llm_risk01"]], on="change_id", how="left")
    sheet["human_risk01"] = _bool_str(sheet["human_risk"].fillna(""))

    groups = {
        "메인 케이스 전체": df[df["role"] == "main"],
        "라벨 시트 50문장": sheet,
    }
    rows = []
    for name, g in groups.items():
        for target, (a, b) in {"카테고리": ("rule_category", "llm_category"),
                               "위험 여부": ("rule_risk", "llm_risk01")}.items():
            rows.append({"대상": name, "비교": "규칙 vs LLM", "항목": target, **agreement(g[a], g[b])})
    for who in ["rule", "llm"]:
        rows.append({"대상": "라벨 시트 50문장", "비교": f"사람 vs {'규칙' if who == 'rule' else 'LLM'}",
                     "항목": "카테고리", **agreement(sheet["human_category"], sheet[f"{who}_category"])})
        rows.append({"대상": "라벨 시트 50문장", "비교": f"사람 vs {'규칙' if who == 'rule' else 'LLM'}",
                     "항목": "위험 여부",
                     **agreement(sheet["human_risk01"], sheet["rule_risk" if who == "rule" else "llm_risk01"])})
    res = pd.DataFrame(rows)
    res["해석"] = res["kappa"].map(interpret_kappa)
    # 카파 역설: 한쪽이 거의 한 값만 내면 일치율이 높아도 kappa≈0 → 양쪽의 '위험' 비율을 함께 기록
    def pos_rate(g, col):
        v = g[col].dropna()
        return round(float((v == "1").mean()), 3) if len(v) else None
    res["비고"] = ""
    for i, r in res[res["항목"] == "위험 여부"].iterrows():
        g = groups[r["대상"]]
        if r["비교"] == "규칙 vs LLM":
            res.at[i, "비고"] = f"위험 비율 규칙 {pos_rate(g, 'rule_risk')} / LLM {pos_rate(g, 'llm_risk01')}"
    res.to_csv(OUT / "agreement.csv", index=False, encoding="utf-8-sig")

    main_df = groups["메인 케이스 전체"]
    conf = pd.crosstab(main_df["rule_category"], main_df["llm_category"]).reindex(
        index=CATEGORIES, columns=CATEGORIES, fill_value=0)
    conf.to_csv(OUT / "confusion_rule_llm.csv", encoding="utf-8-sig")

    print(res.to_string(index=False))
    print("\n[메인 케이스] 행=규칙, 열=LLM")
    print(conf.to_string())
    n_human = sheet["human_category"].fillna("").str.strip().ne("").sum()
    if n_human == 0:
        print("\n사람 라벨이 아직 없습니다 → label_sheet.csv 의 human_category / human_risk 를 채운 뒤 다시 실행하세요.")


if __name__ == "__main__":
    main()
