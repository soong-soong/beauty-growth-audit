# Beauty Growth Audit — K-뷰티 성장 지속성 교차검증 진단기

K-뷰티 기업의 성장이 지속 가능한지를 **말(공시 문구) · 숫자(채널 손익) · 시장(소비자 반응)** 세 관점으로 교차검증합니다.

> 본 결과는 투자 권유가 아니며 일부 수치는 가정치입니다.

**제출물 한눈에**: 결과보고서 초안 `docs/결과보고서_초안.md` · 시연 시나리오 `docs/시연_시나리오.md` · AI 활용 기록 `PROMPT_LOG.md` · 통합 화면 `app.py`

설계 상세(문제 정의, 페르소나, 심사기준 대응)는 [DESIGN.md](DESIGN.md)를 보세요.

## 진행 상황
- [x] M1 환경 세팅 + 사업보고서 수집 & 섹션 추출 (6개 사 × 7건 = 42건, 2026-12-08 수집)
- [x] M2 공시 변화 탐지 (문자 n-gram 실험, 규칙·LLM 일치율) — 사람 라벨 50문장 검증 완료 (사람 vs LLM kappa 0.64, 사람 vs 규칙 0.54)
- [x] M3 채널 손익 시뮬레이터 (시나리오·민감도·환율별 해외 확대·채널 전환 워터폴) — 슬라이더 화면은 M5 Streamlit 통합 때
- [x] M4 브랜드 지속성 스코어카드 + 공급망 선행 신호 — 21개 브랜드 전체 점수화 (미래에셋 표8 8개 + 직접 기록 13개, [수집가이드](data/manual/수집가이드.md))
- [x] M5 종합 진단(신호등 14개) + AI 메모·레드팀(인용 코드 대조) + 사후검증 + Streamlit 통합 화면(데모 모드) — GitHub 올리기·배포는 사용자 단계
- [x] M6 결과보고서 초안([docs/결과보고서_초안.md](docs/결과보고서_초안.md)), 보고서 차트 9개([docs/charts/report_charts.html](docs/charts/report_charts.html)), 시연 시나리오([docs/시연_시나리오.md](docs/시연_시나리오.md))

## 실행 방법
```powershell
pip install -r requirements.txt
copy .env.example .env        # 그다음 .env 를 열어 DART_API_KEY= 뒤에 키 입력
python scripts/collect_reports.py         # M1: 6개 기업 공시 수집
python scripts/run_disclosure.py          # M2: 유사도·변화 문장·규칙 분류
python scripts/make_labeling.py           # M2: 사람 라벨 시트 + LLM 분류 대상 목록 (--api 로 API 분류)
python scripts/evaluate_labels.py         # M2: 규칙·LLM·사람 일치도
python scripts/make_m2_preview.py         # M2: 결과 미리보기 HTML
python scripts/run_channel_pnl.py         # M3: 채널 손익·시나리오·민감도 + 미리보기 HTML
python scripts/run_brand_score.py         # M4: 공급망 신호 + 브랜드 스코어카드(수집 데이터 있을 때) + 미리보기
python scripts/run_diagnosis.py           # M5: 신호등·민감도·체크리스트·AI 메모 인용 대조·사후검증 저장
python scripts/export_charts.py           # M6: 보고서 차트 모음 HTML (kaleido 가 있으면 PNG 도 저장)
streamlit run app.py                      # M5: 통합 화면 (데모 모드: 저장된 파일만 읽음, 키 불필요)
python -m pytest -q                       # 테스트
```

## 데이터 출처
| 데이터 | 출처 | 수집일 |
|---|---|---|
| 사업보고서·분기보고서 원문 | 금융감독원 DART OpenAPI | `data/processed/reports_manifest.csv` 의 collected_on |
| 리서치·IR·공정위·기사 등 22건 (수치 189개) | 사용자 제공 PDF → [data/research/](data/research/README.md) | 2026-12-08 정리, 출처·페이지 포함 |

## M2 산출물 (data/processed/disclosure/)
| 파일 | 내용 |
|---|---|
| doc_similarity.csv | 기업·섹션·시점별 전년 대비 유사도 (문자/단어 방식 둘 다) |
| changes.csv | 신규·변경·삭제 문장 + 규칙 분류 + DART 원문 링크 |
| llm_labels.csv | LLM 분류 (카테고리·위험·이유·출처 모델) |
| label_sheet.csv | 50문장 블라인드 라벨 시트 (원본 목록) |
| label_sheet.xlsx | 같은 50문장을 **드롭다운으로 고른 엑셀** — 사람 라벨 작성 완료본. evaluate_labels.py가 이 파일을 우선 읽음 (새로 만들 땐 `python scripts/make_label_xlsx.py --force`) |
| agreement.csv / confusion_rule_llm.csv | 일치율·Cohen's kappa / 규칙×LLM 혼동표 |
| m2_preview.html | 차트·표 미리보기 (plotly 포함, 오프라인 열람 가능) |

## M3 산출물
입력: `data/model/m3_channels.csv`(채널 10개, 2025 매출) · `data/model/m3_params.csv`(가정 50개, 각각 기본/낮음/높음 + 근거 구분 + 근거 ID)

| 파일 (data/processed/channel/) | 내용 |
|---|---|
| channel_pnl_base.csv | 채널별 매출·원가·수수료·광고·물류·관세·공헌이익 |
| scenarios.csv | 보수/기본/낙관 (모든 가정을 불리한 쪽/유리한 쪽 끝으로) |
| tornado.csv | 가정 하나씩 바꿨을 때 공헌이익 변화 (큰 순서) |
| overseas_sensitivity.csv | 홈쇼핑 → 미국 B2C/B2B 비중 이동 × 원/달러 1,300/1,342/1,500 |
| bridge.csv | 홈쇼핑 10%p 전환 시 비용 항목별 공헌이익 변화 (워터폴) |
| m3_preview.html | 차트·표 미리보기 |

## M4 산출물 (data/processed/brand/)
| 파일 | 내용 |
|---|---|
| supply_demand.csv | 펌텍 고객군(국내 빅2/인디/해외)별 매출 추정 = 사업부 매출 × 고객 비중, YoY·QoQ |
| supply_vs_brand.csv | 공급망 신호 vs 브랜드사 실적 방향 비교 |
| scorecard.csv / weight_sensitivity.csv / benchmark_mirae.csv | (수집 후) 브랜드 점수·사분면, 가중치 흔들기 순위 범위, 미래에셋 표7 일치도 |
| m4_preview.html | 차트·표 미리보기 |

직접 수집 입력: `data/manual/trends/trends_1~5.csv`(구글 트렌드), `data/manual/amazon_snapshot.csv`(아마존 순위·리뷰). 브랜드 목록 `config/brands.csv`, 가중치·기간 `config/brand_score.yaml`.

## M5 산출물 (data/processed/diagnosis/)
| 파일 | 내용 |
|---|---|
| signals.csv | 신호등 14개 (말 3 · 숫자 4 · 시장 2 · 공급망 1 · 실적 1 · 교차검증 3) — 값·근거·출처·임계값 ±20% 견고/경계·다음 확인할 것 |
| threshold_sensitivity.csv | 임계값을 −40%~+40% 옮겼을 때 신호 색 |
| checklist.csv | 다음 분기 체크리스트 (빨강·노랑·경계 신호 먼저) |
| summary.json | 색깔별 개수, 축별 신호 |
| ai_memo_checked.json | AI 메모 7문장 + 레드팀 4문장, 문장마다 인용·숫자 대조 결과 (원본: `data/manual/ai_memo_draft.json`, 지침: `prompts/analyst_memo.md`) |
| backtest.csv / backtest_summary.json | 사후검증: 2023 보고서 신호 vs 2023→2025 매출·영업이익 (DART 주요계정 `data/processed/financials.csv`) |

규칙은 `config/diagnosis_rules.yaml` 에서 숫자만 바꾸면 신호등이 바뀝니다.

## 배포 (Streamlit Community Cloud) — 사용자가 직접 할 단계
1. GitHub에 새 저장소를 만들고 이 폴더를 올립니다. **`.env` 는 `.gitignore` 에 있어 올라가지 않습니다** (올리기 전에 `git status` 로 `.env` 가 목록에 없는지 확인).
2. https://share.streamlit.io 에서 *Create app* → 저장소·브랜치 선택 → Main file path `app.py`.
3. 앱은 데모 모드라 API 키가 필요 없습니다. Secrets 칸은 비워 둡니다.
4. `data/raw/`(DART 원문 캐시)는 올리지 않아도 됩니다. 화면은 `data/processed/`, `data/model/`, `data/research/`, `data/manual/` 만 읽습니다.

## 알려진 한계
- 한국 사업보고서에는 독립된 '위험요인' 섹션이 없어, '사업의 내용'과 '이사의 경영진단'에서 위험 관련 문장을 골라 씁니다.
- 원문 인코딩이 선언(UTF-8)과 실제(EUC-KR)가 다른 파일이 있어 자동 판별합니다.
- 코스맥스의 '이사의 경영진단'은 예측정보 주의사항 위주의 짧은 문구라 분석 가치가 낮습니다.
- 숫자표는 본문 비교에서 제외하고, 글 상자로 쓰인 표(셀 평균 40자 이상, 한글 위주)만 본문으로 취급합니다.
- LLM 분류는 API 키 없이 Claude Code 세션(claude-opus-5-5)이 같은 지침서(prompts/classify_changes.md)로 수행해 llm_labels.csv 에 저장했습니다. API 키가 생기면 `make_labeling.py --api` 로 같은 형식으로 다시 만들 수 있습니다.
- 위험 문장은 전체의 약 11%로 드물어, 일치율이 높아도 kappa가 낮게 나올 수 있습니다(카파 역설). agreement.csv 의 '비고'에 양쪽 위험 비율을 함께 적었습니다.
- (M3) 디케이센텔리안은 채널별 매출을 공시하지 않습니다. 채널 매출은 학회 리포트 재구성값(리포트 추정)이고, 오프라인 40:60(올리브영+다이소 : 기타)은 업계 비율 대용, 올리브영·다이소 나눔(50:50)과 물류비·일본·유럽 비용은 **본인 가정**입니다. 가정 50개 중 25개가 본인 가정이며, 민감도 차트에서 결과를 크게 흔드는 가정부터 확인이 필요합니다.
- (M3) 원가율은 제약 포함 연결 기준(원재료+외주 38.8%)을 화장품 대용치로 씁니다. 고정비는 연결 판관비율에서 수수료·광고비를 뺀 22.9%를 화장품 매출 비중만큼 배분한 값입니다.
- (M4) 아마존 순위는 과거 이력이 유료라 **현재 시점 하나**만 씁니다. 그래서 3M·6M·YTD 사분면은 관심 축(x)만 기간별로 달라지고 판매 축(y)은 같습니다. 미래에셋 표7은 기간별 판매 점수를 써서, 일치도가 낮게 나올 수 있습니다.
- (M4) 관심 모멘텀은 '전년 같은 기간 대비'로 계산합니다(뷰티 연말 성수기 계절성 제거). 미래에셋의 '관심지수 증감' 정의와 다를 수 있습니다.
- (M4) 공급망 신호는 펌텍코리아 한 곳의 3개 분기 자료입니다. 코스맥스 고객 믹스는 공개 자료가 없어 넣지 못했습니다.
- (M5) 신호등 임계값은 판단 기준이 정해진 것이 없어 직접 정한 값입니다. 그래서 임계값 ±20% 견고/경계 표시와 −40%~+40% 민감도 표를 함께 보여 줍니다.
- (M5) 사후검증은 6개 회사뿐이라 통계 검정이 아닌 **탐색적 검증**입니다. 2023년 신호 점수와 이후 매출 성장의 순위 상관은 0.40, 영업이익 변화와는 −0.12로 뚜렷하지 않았습니다. 특히 에이피알은 2023년에 사업 설명을 크게 고쳐 써(유사도 0.69) 신호가 낮았지만 가장 빠르게 성장해, '문구 변화 = 나쁜 신호'가 고성장 전환 기업에서는 반대로 작동할 수 있음을 보여 줍니다.
- (M5) 사후검증의 '말' 신호는 6개 회사 모두에 있는 규칙 분류를 씁니다(LLM 분류는 주 사례만 있음).
- (M5) AI 메모는 API 키 없이 Claude Code 세션이 작성한 캐시 파일입니다. 인용 대조는 '문구가 원문에 있는지'만 확인하며, 해석이 맞는지는 레드팀 반론과 사람의 검토로 보완합니다.
- (M4) 아마존 순위 출처가 두 가지입니다: 8개는 미래에셋 표8(2026-11-22), 13개는 직접 기록(2026-12-08). 직접 기록 리뷰 수는 대표 제품 1개뿐이라 '히어로 제품 의존도' 지표는 빠지고 나머지 3개 지표로 점수를 냅니다. 조선미녀·롬앤·퓌는 기록한 제품이 1만 위 밖이라 브랜드 대표 제품이 아닐 수 있습니다.
- (M4) 센텔리안24는 전년 검색량이 0이라 관심 증가율을 '관측 최고치'로 대신 넣습니다. 이 처리 때문에 점수 1위가 되며, 증가율을 중위값으로 두면 5위입니다.
