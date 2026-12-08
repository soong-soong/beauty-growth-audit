"""M2: 공시 변화 탐지 실행.

    python scripts/run_disclosure.py

입력  data/processed/sections/*.json  (M1 결과)
출력  data/processed/disclosure/
      doc_similarity.csv    기업·기간별 전년 대비 문서 유사도 (문자 n-gram / 단어)
      changes.csv           신규·변경·삭제 문장 원문 + 규칙 분류 + 출처
      category_summary.csv  기업·기간·카테고리별 변화 문장 수 (히트맵용)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.disclosure import (  # noqa: E402
    RuleClassifier, compare_sentences, doc_similarity, sentence_id, split_sentences,
)

SEC_DIR = ROOT / "data" / "processed" / "sections"
OUT = ROOT / "data" / "processed" / "disclosure"
SECTION_KO = {"business": "사업의 내용", "mdna": "이사의 경영진단"}


def units(section: dict):
    """섹션 → [(소제목, 본문)] (하위 섹션까지 펼침)."""
    out = [("", section.get("text", ""))]
    for sub in section.get("subsections", []):
        for title, text in units(sub):
            out.append((title or sub["title"], text))
    return out


def sentences_with_subsection(section: dict, scfg: dict):
    sents, where = [], {}
    for title, text in units(section):
        for s in split_sentences(text, scfg["min_chars"], scfg["min_hangul_ratio"]):
            if s not in where:
                where[s] = title
                sents.append(s)
    return sents, where


def main():
    cfg = yaml.safe_load((ROOT / "config" / "disclosure.yaml").read_text(encoding="utf-8"))
    roles = {c["stock_code"]: c["role"] for c in
             yaml.safe_load((ROOT / "config" / "companies.yaml").read_text(encoding="utf-8"))["companies"]}
    rules = RuleClassifier.from_config(cfg)
    th = cfg["thresholds"]
    OUT.mkdir(parents=True, exist_ok=True)

    docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SEC_DIR.glob("*.json"))]
    by_company: dict[str, list[dict]] = {}
    for d in docs:
        by_company.setdefault(d["stock_code"], []).append(d)

    sim_rows, change_rows = [], []
    for stock, ds in by_company.items():
        annual = sorted([d for d in ds if d["kind"] == "annual"], key=lambda d: d["period"])
        interim = sorted([d for d in ds if d["kind"] != "annual"], key=lambda d: d["period"])
        # 비교 묶음: 연간(사업의 내용, 경영진단) + 분기 전년 동기(사업의 내용만 — 분기 경영진단은 대부분 생략됨)
        series = [("연간", annual, "business"), ("연간", annual, "mdna")]
        if len(interim) >= 2:
            series.append(("분기(전년동기)", interim[-2:], "business"))

        for comp_kind, seq, sec in series:
            texts = [d["sections"].get(sec, {}).get("full_text", "") for d in seq]
            if sum(bool(t) for t in texts) < 2:
                continue
            sim_c, sim_w = doc_similarity(texts, "char"), doc_similarity(texts, "word")
            parsed = [sentences_with_subsection(d["sections"].get(sec, {}), cfg["sentence"]) for d in seq]

            for i in range(1, len(seq)):
                prev_d, cur_d = seq[i - 1], seq[i]
                (prev_s, prev_where), (cur_s, cur_where) = parsed[i - 1], parsed[i]
                changes, kept = compare_sentences(prev_s, cur_s, th["unchanged"], th["modified"])
                n = {t: sum(c.change_type == t for c in changes) for t in ("신규", "변경", "삭제")}
                sim_rows.append({
                    "company": cur_d["company"], "stock_code": stock, "role": roles.get(stock, ""),
                    "comparison": comp_kind, "section": SECTION_KO[sec],
                    "period": cur_d["period"], "prev_period": prev_d["period"],
                    "cos_char": round(sim_c[i], 4), "cos_word": round(sim_w[i], 4),
                    "sent_prev": len(prev_s), "sent_cur": len(cur_s), "sent_unchanged": kept,
                    "sent_new": n["신규"], "sent_modified": n["변경"], "sent_deleted": n["삭제"],
                    # 문장 변화율: 바뀐(신규+변경+삭제) 문장이 전체에서 차지하는 비중
                    "change_rate": round((n["신규"] + n["변경"] + n["삭제"]) /
                                         max(1, len(cur_s) + n["삭제"]), 4),
                })
                for c in changes:
                    src = prev_d if c.change_type == "삭제" else cur_d
                    where = prev_where if c.change_type == "삭제" else cur_where
                    change_rows.append({
                        "change_id": sentence_id(stock, comp_kind, sec, cur_d["period"],
                                                 c.change_type, c.sentence),
                        "company": cur_d["company"], "stock_code": stock, "role": roles.get(stock, ""),
                        "comparison": comp_kind, "section": SECTION_KO[sec],
                        "period": cur_d["period"], "prev_period": prev_d["period"],
                        "change_type": c.change_type, "similarity": round(c.similarity, 3),
                        "subsection": where.get(c.sentence, ""),
                        "sentence": c.sentence, "prev_sentence": c.prev_sentence,
                        "rule_category": rules.primary(c.sentence),
                        "rule_labels": "|".join(rules.labels(c.sentence)),
                        "rule_keywords": "|".join(rules.matched_keywords(c.sentence)),
                        "risk_flag": rules.is_risk(c.sentence),
                        "source_report": src["report_nm"], "source_url": src["source_url"],
                    })

    sim = pd.DataFrame(sim_rows)
    ch = pd.DataFrame(change_rows)
    sim.to_csv(OUT / "doc_similarity.csv", index=False, encoding="utf-8-sig")
    ch.to_csv(OUT / "changes.csv", index=False, encoding="utf-8-sig")

    summary = (ch.groupby(["company", "stock_code", "comparison", "period", "rule_category", "change_type"])
                 .size().unstack("change_type", fill_value=0).reset_index())
    for t in ("신규", "변경", "삭제"):
        if t not in summary:
            summary[t] = 0
    summary["total"] = summary[["신규", "변경", "삭제"]].sum(axis=1)
    summary.to_csv(OUT / "category_summary.csv", index=False, encoding="utf-8-sig")

    print(f"문서 비교 {len(sim)}건, 변화 문장 {len(ch)}개 → {OUT.relative_to(ROOT)}")
    return sim, ch


if __name__ == "__main__":
    main()
