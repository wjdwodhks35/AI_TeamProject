"""최근 실거래 둘러보기 표.

화면에서 "지금 어떤 거래가 있었고 그중 뭐가 수상한가" 를 훑어보게 하는 용도다.

기준가와 격차를 **여기서 계산하지 않는다.** `scripts/build_recent.py` 가 추출할 때
모델을 한 번 돌려 넣어 둔 값을 읽기만 한다. 7,520건을 요청마다 다시 예측하면 응답이
느려지고, 기동할 때 한꺼번에 돌리면 서버가 뜨는 데 그만큼 걸린다.

**모델을 다시 학습하면 이 파일도 다시 만들어야 한다.** 기준가가 옛 모델의 것이면
화면의 판정과 `/predict/price` 의 답이 서로 어긋난다.

실거래 신고 기한은 계약일로부터 30일이라, 가장 최근 달은 아직 덜 차 있다. 건수가
적은 것은 거래가 준 것이 아니라 아직 안 들어온 것이다 — `data_note` 로 알린다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from apartment_ml import schemas as S

__all__ = ["RecentTransactions", "RecentTransactionsError"]

REQUIRED_COLUMNS = (
    S.CONTRACT_DATE,
    S.DISTRICT,
    S.PRICE_KRW,
    "reference_price_krw",
    "gap",
    "is_suspicious",
)

# 마지막 달이 이 비율보다 적으면 "아직 집계 중" 으로 본다. 직전 달들의 중앙 건수 대비다.
INCOMPLETE_RATIO = 0.6


class RecentTransactionsError(RuntimeError):
    """표를 읽을 수 없을 때."""


@dataclass(frozen=True)
class RecentSummary:
    """목록 전체의 요약. 화면 머리에 한 줄로 적는다."""

    rows: int
    suspicious: int
    first_date: str
    last_date: str
    incomplete_month: str | None


class RecentTransactions:
    """추출된 최근 실거래 표."""

    def __init__(self, frame: pd.DataFrame) -> None:
        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            raise RecentTransactionsError(f"필요한 컬럼이 없습니다: {missing}")
        self._frame = frame.reset_index(drop=True)

    # -- 읽기 ---------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> RecentTransactions:
        p = Path(path)
        if not p.exists():
            raise RecentTransactionsError(f"파일이 없습니다: {p}")
        try:
            frame = pd.read_csv(p, encoding="utf-8", low_memory=False)
        except Exception as exc:  # noqa: BLE001 - 깨진 파일도 같은 오류로 묶는다
            raise RecentTransactionsError(f"읽을 수 없습니다: {p} ({exc})") from exc
        return cls(frame)

    # -- 조회 ---------------------------------------------------------------
    def filter(
        self,
        *,
        district: str | None = None,
        dong: str | None = None,
        suspicious: str = "all",
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict], int]:
        """조건에 맞는 거래를 최신순으로. ``(목록, 조건에 맞는 전체 건수)``.

        전체 건수를 함께 주는 것은 화면이 "123건 중 50건" 을 적을 수 있게 하기 위함이다.
        """
        f = self._frame
        if district:
            f = f[f[S.DISTRICT] == district]
        if dong and S.DONG in f.columns:
            f = f[f[S.DONG] == dong]
        # 의심만 보는 것과 빼고 보는 것 둘 다 쓸모가 있다. 걸린 건을 살필 때와,
        # 평범한 거래의 시세를 훑을 때가 다르다.
        if suspicious == "only":
            f = f[f["is_suspicious"] == 1]
        elif suspicious == "exclude":
            f = f[f["is_suspicious"] == 0]
        total = len(f)
        page = f.iloc[offset : offset + limit]
        return [_to_item(r) for _, r in page.iterrows()], total

    def summary(self) -> RecentSummary:
        f = self._frame
        months = f[S.CONTRACT_DATE].str[:7]
        counts = months.value_counts().sort_index()
        incomplete: str | None = None
        if len(counts) >= 2:
            last, rest = counts.iloc[-1], counts.iloc[:-1].median()
            if rest > 0 and last < rest * INCOMPLETE_RATIO:
                incomplete = str(counts.index[-1])
        return RecentSummary(
            rows=len(f),
            suspicious=int(f["is_suspicious"].sum()),
            first_date=str(f[S.CONTRACT_DATE].min()),
            last_date=str(f[S.CONTRACT_DATE].max()),
            incomplete_month=incomplete,
        )

    @property
    def districts(self) -> list[str]:
        return sorted(self._frame[S.DISTRICT].dropna().unique().tolist())


def _blank(value: object) -> object | None:
    """``NaN`` 을 ``None`` 으로. JSON 에 ``NaN`` 을 내보내면 파싱이 깨진다."""
    return None if value is None or pd.isna(value) else value


def _to_item(row: pd.Series) -> dict:
    gap = float(row["gap"])
    return {
        "contract_date": str(row[S.CONTRACT_DATE]),
        "district": str(row[S.DISTRICT]),
        "dong": _blank(row.get(S.DONG)),
        "apartment_name": _blank(row.get("apartment_name")),
        "complex_id": _blank(row.get(S.COMPLEX_ID)),
        "area_m2": _blank(row.get(S.AREA_M2)),
        "floor": _blank(row.get(S.FLOOR)),
        "built_year": _blank(row.get(S.BUILT_YEAR)),
        "price_krw": int(row[S.PRICE_KRW]),
        "reference_price_krw": int(row["reference_price_krw"]),
        "gap": round(gap, 4),
        "is_direct_deal": bool(row.get(S.IS_DIRECT_DEAL) or 0),
        "is_suspicious": bool(row["is_suspicious"]),
    }
