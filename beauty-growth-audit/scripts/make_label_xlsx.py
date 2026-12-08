"""사람 라벨링용 엑셀 시트 만들기 (드롭다운으로 고르기만 하면 됨).

- 규칙·LLM 분류 결과는 넣지 않는다 (보고 고르면 검증이 안 되므로).
- 결과: data/processed/disclosure/label_sheet.xlsx
- 다 채운 뒤 python scripts/evaluate_labels.py 를 실행하면 엑셀 값을 읽어 일치도를 계산한다.

실행: python scripts/make_label_xlsx.py   (이미 파일이 있으면 덮어쓰지 않음, --force 로 덮어쓰기)
"""
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.llm_classify import CATEGORIES, OUT  # noqa: E402

XLSX = OUT / "label_sheet.xlsx"
HEAD = Font(name="Malgun Gothic", bold=True, color="FFFFFF")
BODY = Font(name="Malgun Gothic", size=10)
INPUT_FILL = PatternFill("solid", fgColor="FFF6D5")
HEAD_FILL = PatternFill("solid", fgColor="2370CD")
DONE_FILL = PatternFill("solid", fgColor="E3F1E6")
THIN = Border(bottom=Side(style="thin", color="E7E7E7"))
WRAP = Alignment(wrap_text=True, vertical="top")

GUIDE = [
    ("플랫폼·채널 의존", "판매 채널·유통 플랫폼 이야기", "올리브영·홈쇼핑·아마존·틱톡샵 입점, 수수료, 자사몰, 채널 확대·축소"),
    ("해외지역", "특정 나라·지역 시장 진출·확대·축소, 수출", "미국 매출 확대, 중국 축소, 유럽 진출"),
    ("관세·통상·환율", "관세, 무역 규제, 수입 인허가, 환율 영향", "미국 관세, FDA·MoCRA 등록, 환율 상승으로 손익 변동"),
    ("신사업·사업전환", "새 사업·브랜드·카테고리, 사업 개편, 인수합병", "뷰티디바이스 출시, 제약→뷰티 비중 이동, 자회사 인수"),
    ("기타", "위 넷에 안 맞음", "연혁, 재무위험관리 일반론, R&D 일반, 공장·설비, 의약품 품목 설명"),
]
RULES = [
    "1. 단어가 아니라 문장의 주제로 고릅니다. ('달러'가 있어도 시장 규모 얘기면 관세·환율이 아님)",
    "2. 여러 주제가 섞이면 문장이 가장 강조하는 쪽 하나만 고릅니다.",
    "3. 위험 = 회사에 불리할 수 있는 내용(감소·악화·의존·불확실·규제 부담)이면 O, 아니면 X.",
    "   위험관리 정책을 설명하는 상투적 문장은 X.",
    "4. 오래 고민하지 말고 첫 판단으로 고르세요. 문장당 20~30초면 충분합니다.",
    "5. 애매하면 메모 칸에 한 줄 적어 두세요 (보고서에 '판단이 갈린 사례'로 쓸 수 있음).",
    "6. 드롭다운이 안 열리면: 엑셀 위쪽 노란 줄의 [편집 사용]을 누르세요. 그래도 안 되면 카테고리 칸에 숫자 1~5, 위험 칸에 O/X를 직접 치면 됩니다.",
    "   1=플랫폼·채널 의존  2=해외지역  3=관세·통상·환율  4=신사업·사업전환  5=기타",
    "7. 다 하면 저장(엑셀 형식 그대로)하고, Claude에게 '라벨링 끝났어'라고 말하면 됩니다.",
]


def build(sheet: pd.DataFrame) -> Workbook:
    wb = Workbook()
    ws = wb.active
    ws.title = "라벨링"
    cols = [("번호", 6), ("회사", 12), ("시점", 9), ("유형", 7), ("문장", 70), ("이전 문장(변경일 때)", 40),
            ("카테고리 ▼", 20), ("위험 ▼", 8), ("메모(선택)", 25), ("change_id", 14)]
    for j, (name, w) in enumerate(cols, 1):
        c = ws.cell(row=1, column=j, value=name)
        c.font, c.fill, c.alignment = HEAD, HEAD_FILL, Alignment(vertical="center", wrap_text=True)
        ws.column_dimensions[c.column_letter].width = w
    for i, r in enumerate(sheet.itertuples(index=False), 2):
        vals = [int(r.no), r.company, r.period, r.change_type, r.sentence,
                "" if pd.isna(r.prev_sentence) else r.prev_sentence, None, None, None, r.change_id]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font, c.alignment, c.border = BODY, WRAP, THIN
        for j in (7, 8, 9):
            ws.cell(row=i, column=j).fill = INPUT_FILL
        ws.row_dimensions[i].height = max(30, min(150, 15 * (len(str(r.sentence)) // 45 + 1)))
    last = len(sheet) + 1
    # 목록을 별도 시트 범위로 참조 (한셀·구글시트·LibreOffice에서도 드롭다운이 잘 뜸).
    # 드롭다운이 안 되면 숫자 1~5를 직접 쳐도 되도록 오류 경고는 끈다 (평가 때 숫자→카테고리 변환).
    lst = wb.create_sheet("목록")
    for i, c in enumerate(CATEGORIES, 1):
        lst.cell(row=i, column=1, value=c)
        lst.cell(row=i, column=2, value=i)
    lst["C1"], lst["C2"] = "O", "X"
    lst.sheet_state = "hidden"
    n = len(CATEGORIES)
    dv_cat = DataValidation(type="list", formula1=f"목록!$A$1:$A${n}", allow_blank=True, showErrorMessage=False,
                            showInputMessage=True, promptTitle="카테고리",
                            prompt="오른쪽 ▼ 클릭 또는 Alt+↓. 안 되면 숫자 입력: " + " ".join(f"{i}={c}" for i, c in enumerate(CATEGORIES, 1)))
    dv_risk = DataValidation(type="list", formula1="목록!$C$1:$C$2", allow_blank=True, showErrorMessage=False,
                             showInputMessage=True, promptTitle="위험", prompt="O = 불리한 내용, X = 아님 (직접 타이핑해도 됨)")
    ws.add_data_validation(dv_cat)
    ws.add_data_validation(dv_risk)
    dv_cat.add(f"G2:G{last}")
    dv_risk.add(f"H2:H{last}")
    ws.conditional_formatting.add(f"A2:J{last}", FormulaRule(formula=["AND($G2<>\"\",$H2<>\"\")"], fill=DONE_FILL))
    ws.freeze_panes = "A2"
    ws.column_dimensions["J"].hidden = True
    ws["L1"] = "진행"
    ws["L1"].font = Font(name="Malgun Gothic", bold=True)
    ws["L2"] = f'=COUNTIFS(G2:G{last},"<>",H2:H{last},"<>")&" / {len(sheet)} 완료"'

    g = wb.create_sheet("설명")
    g.column_dimensions["A"].width, g.column_dimensions["B"].width, g.column_dimensions["C"].width = 20, 42, 70
    g["A1"] = "카테고리 (하나만 고르기)"
    g["A1"].font = Font(name="Malgun Gothic", bold=True, size=13)
    for j, h in enumerate(["카테고리", "뜻", "예시"], 1):
        c = g.cell(row=2, column=j, value=h)
        c.font, c.fill = HEAD, HEAD_FILL
    for i, row in enumerate(GUIDE, 3):
        for j, v in enumerate(row, 1):
            c = g.cell(row=i, column=j, value=v)
            c.font, c.alignment = BODY, WRAP
    g["A10"] = "규칙"
    g["A10"].font = Font(name="Malgun Gothic", bold=True, size=13)
    for i, t in enumerate(RULES, 11):
        g.cell(row=i, column=1, value=t).font = BODY
    g["A21"] = "노란 칸만 채우면 됩니다. 두 칸을 다 채운 줄은 초록색으로 바뀝니다."
    g["A21"].font = Font(name="Malgun Gothic", bold=True, color="2370CD")
    wb.move_sheet("설명", offset=-1)
    wb.active = 0
    return wb


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if XLSX.exists() and "--force" not in sys.argv:
        print(f"이미 있음: {XLSX.relative_to(ROOT)} (덮어쓰려면 --force)")
        return
    sheet = pd.read_csv(OUT / "label_sheet.csv", dtype=str, encoding="utf-8-sig")
    build(sheet).save(XLSX)
    print(f"저장: {XLSX.relative_to(ROOT)} ({len(sheet)}문장)")


if __name__ == "__main__":
    main()
