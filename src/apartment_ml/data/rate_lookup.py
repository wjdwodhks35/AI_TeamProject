"""계약일로 한국은행 기준금리를 찾아준다.

왜 필요한가
-----------
기준금리는 계약일만 있으면 정해지는 값이다. 규제(RegulationLookup)와 같은 성격이라,
사용자에게 물을 이유가 없다. 묻는 쪽이 오히려 나쁘다 — 2023년 6월 계약을 보면서
오늘 금리를 적어 넣으면 학습 때 본 적 없는 조합이 모델에 들어간다.

한계
----
- ``configs/base_rate_history.csv`` 는 월 단위로 병합된 값이라 시행일이 모두 월초다.
  한국은행 실제 발표일과 며칠 차이가 날 수 있다. 모델이 학습한 값과 맞추는 게 목적이다.
- 표의 첫 행 이전 날짜는 ``None`` 을 돌려준다. 모르는 값을 지어내지 않는다.
- 마지막 행 이후(= 오늘, 미래)는 마지막 값을 그대로 쓴다. 기준금리는 다음 변경까지
  유지되는 값이라 이게 맞다.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

BASE_RATE_HISTORY_PATH = Path("configs/base_rate_history.csv")


class RateLookupError(RuntimeError):
    """기준금리 이력을 읽을 수 없을 때."""


class RateLookup:
    """기준금리 이력을 한 번 읽어 두고 날짜로 조회한다."""

    def __init__(self, history: pd.DataFrame) -> None:
        if history.empty:
            raise RateLookupError("기준금리 이력이 비어 있습니다.")
        self._history = history.sort_values("effective_from").reset_index(drop=True)

    @classmethod
    def load(cls, path: str | Path = BASE_RATE_HISTORY_PATH) -> RateLookup:
        try:
            frame = pd.read_csv(path, comment="#")
            frame["effective_from"] = pd.to_datetime(frame["effective_from"])
            frame["base_rate"] = pd.to_numeric(frame["base_rate"])
            return cls(frame.dropna())
        except (OSError, ValueError, KeyError) as exc:
            raise RateLookupError(f"기준금리 이력을 읽을 수 없습니다: {path}") from exc

    @property
    def latest(self) -> float:
        """가장 최근 기준금리. 화면 기본값으로 쓴다."""
        return float(self._history["base_rate"].iat[-1])

    @property
    def latest_from(self) -> date:
        """그 금리가 적용되기 시작한 날."""
        return self._history["effective_from"].iat[-1].date()

    @property
    def observed_range(self) -> tuple[float, float]:
        """이력에 들어 있는 금리의 최소·최대. 모델이 본 범위이기도 하다."""
        rates = self._history["base_rate"]
        return float(rates.min()), float(rates.max())

    def at(self, on: date) -> float | None:
        """그 날 적용되던 기준금리. 이력보다 이른 날짜면 None."""
        when = pd.Timestamp(on)
        applicable = self._history[self._history["effective_from"] <= when]
        if applicable.empty:
            return None
        return float(applicable["base_rate"].iat[-1])
