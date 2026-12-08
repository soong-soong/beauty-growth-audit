"""M4 ③ 브랜드 지속성 스코어카드.

입력 (모두 사람이 직접 내려받거나 기록한 파일 — 웹 스크래핑 없음)
- data/manual/trends/*.csv : 구글 트렌드 '시간 흐름에 따른 관심도' CSV (미국, 주간). 모든 파일에 기준 검색어(anchor) 포함
- data/manual/amazon_snapshot.csv : 브랜드별 대표 제품의 아마존 Beauty 순위(BSR)·리뷰 수
- config/brands.csv : 브랜드 목록과 검색어

지표
- x 관심 모멘텀: 기간 평균 관심도 ÷ 전년 같은 기간 평균 − 1
- y 판매 점수: −log10(BSR)  (순위 1위 = 0, 100위 = −2)
- 관심→판매 전환: 판매 백분위 − 관심 수준 백분위 (관심에 비해 잘 팔리면 +)
- 히어로 의존도: 상위 1개 제품 리뷰 ÷ 상위 3개 제품 리뷰 합
- 사분면(중위값 기준): Core(관심↑·판매↑) / Sticky(관심↓·판매↑) / Hype-led(관심↑·판매↓) / Cooling(관심↓·판매↓)
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "data" / "manual"
TRENDS_DIR = MANUAL / "trends"
SNAPSHOT = MANUAL / "amazon_snapshot.csv"
BRANDS = ROOT / "config" / "brands.csv"
CONFIG = ROOT / "config" / "brand_score.yaml"
OUT = ROOT / "data" / "processed" / "brand"
QUADS = ["Core", "Sticky", "Hype-led", "Cooling"]


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# ---------- 구글 트렌드 ----------
def _clean_term(col: str) -> str:
    return re.sub(r":\s*\(.*\)\s*$", "", col).strip().lower()


def parse_trends_file(path: Path) -> pd.DataFrame:
    """구글 트렌드 CSV → (date, term, value). 앞쪽 'Category:' 줄과 '<1' 값을 처리."""
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines)
                  if re.match(r"^(Week|Day|Month|Time|주|일|월|시간)\b", l.split(",")[0].strip('"'), re.I)), None)
    if start is None:
        raise ValueError(f"{path.name}: 구글 트렌드 CSV 형식이 아닙니다 ('Week' 또는 '주'로 시작하는 머리줄이 없음)")
    rows = list(csv.reader(io.StringIO("\n".join(lines[start:]))))
    header, body = rows[0], [r for r in rows[1:] if r and r[0].strip()]
    df = pd.DataFrame(body, columns=header)
    date_col = header[0]
    long = df.melt(id_vars=date_col, var_name="term", value_name="value")
    long["term"] = long["term"].map(_clean_term)
    long["value"] = long["value"].str.strip().replace({"<1": "0.5"}).astype(float)
    long["date"] = pd.to_datetime(long[date_col])
    long["file"] = path.name
    return long[["date", "term", "value", "file"]]


def stitch(frames: list[pd.DataFrame], anchor: str) -> pd.DataFrame:
    """여러 파일을 기준 검색어 비율로 맞춰 한 척도로 합친다 (첫 파일 기준)."""
    anchor = anchor.lower()
    ref = frames[0]
    ref_a = ref[ref["term"] == anchor].set_index("date")["value"]
    if ref_a.empty:
        raise ValueError(f"{frames[0]['file'].iloc[0]} 에 기준 검색어 '{anchor}' 가 없습니다.")
    out = [ref.assign(scale=1.0)]
    for f in frames[1:]:
        a = f[f["term"] == anchor].set_index("date")["value"]
        if a.empty:
            raise ValueError(f"{f['file'].iloc[0]} 에 기준 검색어 '{anchor}' 가 없습니다.")
        common = ref_a.index.intersection(a.index)
        scale = ref_a[common].mean() / a[common].mean()
        out.append(f[f["term"] != anchor].assign(value=lambda d: d["value"] * scale, scale=scale))
    allf = pd.concat(out, ignore_index=True)
    return allf.groupby(["date", "term"], as_index=False)["value"].mean()


def load_trends(trends_dir: Path = TRENDS_DIR, anchor: str = "cosrx") -> pd.DataFrame | None:
    files = sorted(trends_dir.glob("*.csv"))
    if not files:
        return None
    return stitch([parse_trends_file(f) for f in files], anchor)


def interest_metrics(ts: pd.DataFrame, windows: dict) -> pd.DataFrame:
    rows = []
    for term, g in ts.groupby("term"):
        s = g.set_index("date")["value"].sort_index()
        r = {"term": term}
        for name, (a, b) in windows.items():
            a, b = pd.Timestamp(a), pd.Timestamp(b)
            cur = s[a:b].mean()
            prev = s[a - pd.DateOffset(years=1):b - pd.DateOffset(years=1)].mean()
            r[f"x_{name}"] = cur / prev - 1 if prev and prev > 0 else np.nan
            r[f"level_{name}"] = cur
            # 전년 같은 기간 검색량이 0(구글 트렌드 반올림)인데 올해 생겼으면 '신규 관심' → 증감률 대신 표시
            r[f"new_{name}"] = bool((prev == 0 or pd.isna(prev)) and cur > 0)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------- 아마존 스냅샷 ----------
def load_snapshot(path: Path = SNAPSHOT) -> pd.DataFrame:
    try:
        s = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:          # 엑셀에서 저장하면 CP949가 될 수 있음
        s = pd.read_csv(path, encoding="cp949")
    s = s[pd.to_numeric(s["bsr_beauty"], errors="coerce").notna()].copy()
    s["bsr_beauty"] = s["bsr_beauty"].astype(float)
    revs = s[["reviews_1st", "reviews_2nd", "reviews_3rd"]].apply(pd.to_numeric, errors="coerce")
    s["y_sales"] = -np.log10(s["bsr_beauty"])
    s["hero_dependency"] = np.where(revs.notna().sum(axis=1) >= 2,
                                    revs["reviews_1st"] / revs.sum(axis=1, min_count=1), np.nan)
    return s


# ---------- 점수 ----------
def quadrant(x: pd.Series, y: pd.Series) -> pd.Series:
    hx, hy = x >= x.median(), y >= y.median()
    return pd.Series(np.select([hx & hy, ~hx & hy, hx & ~hy], ["Core", "Sticky", "Hype-led"], "Cooling"),
                     index=x.index).where(x.notna() & y.notna())


def _z(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and sd > 0 else s * 0


def components(df: pd.DataFrame) -> pd.DataFrame:
    c = pd.DataFrame(index=df.index)
    c["momentum"] = _z(df["x_3M"])
    c["sales"] = _z(df["y_sales"])
    conv = df["y_sales"].rank(pct=True) - df["level_3M"].rank(pct=True)
    c["conversion"] = _z(conv)
    c["hero_dependency"] = -_z(df["hero_dependency"])   # 의존도가 낮을수록 +
    return c


def score(df: pd.DataFrame, weights: dict) -> pd.Series:
    """가중 평균 (값이 없는 지표는 빼고 남은 가중치로 다시 나눔)."""
    c = components(df)
    w = pd.Series(weights, dtype=float)
    num = (c[w.index] * w).sum(axis=1, min_count=1)
    den = c[w.index].notna().mul(w).sum(axis=1)
    return num / den


def build_scorecard(brands: pd.DataFrame, interest: pd.DataFrame, snap: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """아마존 순위가 있는 브랜드만 점수·사분면을 매긴다 (순위가 없으면 판매 축을 알 수 없음)."""
    df = brands.merge(interest, left_on="search_term", right_on="term", how="left")
    df = df.merge(snap[["brand_ko", "best_product", "bsr_beauty", "y_sales", "hero_dependency", "as_of"]],
                  on="brand_ko", how="left")
    scored = df["y_sales"].notna() & df["level_3M"].notna()
    d = df[scored].copy()
    for w in cfg["windows"]:
        new = d.get(f"new_{w}", pd.Series(False, index=d.index)).fillna(False).astype(bool)
        x_q = d[f"x_{w}"].where(~new, np.inf)            # 신규 관심은 '관심 증가' 쪽으로 분류
        df.loc[scored, f"quad_{w}"] = quadrant(x_q, d["y_sales"])
    new3 = d.get("new_3M", pd.Series(False, index=d.index)).fillna(False).astype(bool)
    d["x_3M"] = d["x_3M"].where(~new3, d["x_3M"].max())  # 점수 계산 땐 관측된 최고 증가율로 대체
    df.loc[scored, "score"] = score(d, cfg["weights"])
    df["score_100"] = (df["score"].rank(pct=True) * 100).round(0)
    df["rank"] = df["score"].rank(ascending=False, method="min")
    return df.sort_values(["score", "level_3M"], ascending=[False, False], na_position="last").reset_index(drop=True)


def weight_sensitivity(df: pd.DataFrame, weights: dict, draws: int = 500, seed: int = 0) -> pd.DataFrame:
    """가중치를 디리클레 분포로 흔들어 브랜드별 순위 범위(5~95%)를 구한다 (점수가 있는 브랜드만)."""
    df = df[df["score"].notna()].copy()
    if "new_3M" in df:
        df["x_3M"] = df["x_3M"].where(~df["new_3M"].fillna(False).astype(bool), df["x_3M"].max())
    rng = np.random.default_rng(seed)
    keys = list(weights)
    base = np.array([weights[k] for k in keys], dtype=float)
    base = base / base.sum()
    ranks = []
    for _ in range(draws):
        w = dict(zip(keys, rng.dirichlet(base * 20)))
        ranks.append(score(df, w).rank(ascending=False, method="min"))
    r = pd.concat(ranks, axis=1)
    return pd.DataFrame({"brand_ko": df["brand_ko"], "rank_base": df["rank"],
                         "rank_p05": r.quantile(0.05, axis=1), "rank_p95": r.quantile(0.95, axis=1),
                         "top5_share": (r <= 5).mean(axis=1)})


def benchmark(df: pd.DataFrame, mirae: pd.DataFrame, windows: list[str]) -> pd.DataFrame:
    from modules.llm_classify import agreement, interpret_kappa
    m = df.merge(mirae[["brand_ko", "q_3m", "q_6m", "q_ytd"]], on="brand_ko", how="inner")
    rows = []
    for w in windows:
        res = agreement(m[f"quad_{w}"], m[f"q_{w.lower()}"])
        rows.append({"기간": w, **res, "해석": interpret_kappa(res["kappa"])})
    return pd.DataFrame(rows)


def readiness() -> dict:
    snap_ok = SNAPSHOT.exists() and len(load_snapshot()) > 0
    n_files = len(list(TRENDS_DIR.glob("*.csv"))) if TRENDS_DIR.exists() else 0
    return {"trends_files": n_files, "snapshot_rows": len(load_snapshot()) if snap_ok else 0}

