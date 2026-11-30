"""단지·평형의 '직전 달 수준'. 회귀 입력이자 서빙용 조회표.

왜 필요한가
-----------
모델은 자치구 시세(시장지수)를 받지만, "이 단지 이 평형이 그 동네에서 어느 위치인가"
는 단지 식별자 하나로만 알았다. 측정해 보니 그 차이가 크다 (docs/MODEL_PLAN.md §5):

- 같은 단지·같은 평형·같은 달 실거래의 실제 편차: −4.9% ~ +5.5%
- 모델이 그 묶음 평균을 빗나간 정도:              −9.5% ~ +14.8%

시장이 흩어진 게 아니라 모델이 그 묶음의 수준을 못 맞히고 있었다. 그래서 **직전 달에
그 단지 그 평형이 실제로 얼마였는지**를 입력으로 준다.

얼마나 좋아지나 — 조회표가 얼마나 최신인지에 달려 있다
-------------------------------------------------------
학습 로그에 찍히는 test MAE 0.97억은 조회표가 그 행의 **바로 직전 달**까지 있을 때의
값이다. 운영에서는 조회표가 학습 끝난 달까지만 있어서 몇 달 묵은 채로 답한다. 조회표를
valid 끝까지만 만들고 test 를 서빙 경로로 재면 (시차 중앙 4달):

- 시차 1~2달 : MAE 0.63억  MAPE  5.9%
- 시차 3~4달 : MAE 1.20억  MAPE  8.5%
- 시차 5달+  : MAE 1.30억  MAPE  9.6%
- 조회 실패  : MAE 1.67억  MAPE 17.2%  (1.4%)
- **전체**   : MAE 1.13억  MAPE  8.7%   (피처 없을 때 1.12억)

즉 **데이터가 최신이면 절반으로 줄고, 묵으면 본전이다.** 이 피처의 값은 모델이 아니라
데이터 갱신 주기가 결정한다. UI 가 띄우는 숫자는 1.13억이어야 한다 (ui/app.js).

왜 상대값인가
-------------
값을 절대 평당가로 두면 서빙할 때 어긋난다. 조회표는 학습 데이터가 끝난 달까지만
있는데, 사용자는 그보다 몇 달 뒤를 묻기 때문이다. 그래서 **시장지수 대비 상대 로그
평당가** — 타깃과 같은 척도 — 로 둔다. 이 값은 시점에 무관해서 몇 달 묵어도 그대로
쓸 수 있다.

누수 방지
---------
같은 달 거래는 보지 않는다. 계약 시점에는 그 달 신고가 아직 끝나지 않았다. 월 단위로
묶은 뒤 **직전 달 이전**만 참조한다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from apartment_ml import schemas as S
from apartment_ml.models.market_index import MarketIndex

LEVEL_FORMAT = 1

# 전용면적을 1㎡ 단위로 묶는다. 84.97 과 84.9 는 같은 평형이고, 더 잘게 쪼개면 묶음당
# 거래가 너무 적어져 수준 추정이 흔들린다.
AREA_DECIMALS = 0

# 직전 몇 달을 평균할지. 한 달치만 쓰면 그 달 거래가 1~2건인 묶음에서 값이 튄다.
ROLLING_MONTHS = 3


class ComplexLevelError(RuntimeError):
    """조회표를 만들거나 읽을 수 없을 때."""


def _area_key(value: float) -> float:
    """평형 묶음 키. 학습과 서빙이 **같은 함수**를 써야 조회가 어긋나지 않는다."""
    return float(np.round(float(value), AREA_DECIMALS))


def _key(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out["complex_id"] = frame[S.COMPLEX_ID].astype("string")
    out["area"] = pd.to_numeric(frame[S.AREA_M2], errors="coerce").round(AREA_DECIMALS)
    out["ym"] = pd.to_datetime(frame[S.CONTRACT_DATE]).dt.to_period("M")
    return out


class ComplexLevel:
    """(단지, 평형) → 월별 상대 수준. 학습에서 만들고 서빙에서 조회한다."""

    def __init__(self, monthly: pd.DataFrame, latest: dict | None = None) -> None:
        # columns: complex_id, area, ym, level
        self._monthly = monthly.sort_values(["complex_id", "area", "ym"]).reset_index(drop=True)
        self._latest_table = latest if latest is not None else self._build_latest()

    def _build_latest(self) -> dict[tuple[str, float], dict[str, Any]]:
        """(단지, 평형) 마다 마지막 수준 하나. 서빙은 이것만 있으면 된다."""
        out: dict[tuple[str, float], dict[str, Any]] = {}
        for (cid, area), group in self._monthly.groupby(["complex_id", "area"], sort=False):
            tail = group.tail(ROLLING_MONTHS)
            out[(str(cid), float(area))] = {
                "level": float(group["level"].iat[-1]),
                "level3": float(tail["level"].mean()),
                "month": str(group["ym"].iat[-1]),
            }
        return out

    # -- 생성 ---------------------------------------------------------------
    @classmethod
    def build(cls, df: pd.DataFrame, market: MarketIndex) -> ComplexLevel:
        """가격이 있는 거래에서 (단지, 평형, 달) 평균 상대 수준을 만든다."""
        needed = (S.COMPLEX_ID, S.AREA_M2, S.CONTRACT_DATE, S.REGRESSION_TARGET, S.DISTRICT)
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ComplexLevelError(f"단지 수준 표에 필요한 컬럼이 없습니다: {missing}")

        key = _key(df)
        area = pd.to_numeric(df[S.AREA_M2], errors="coerce")
        price = pd.to_numeric(df[S.REGRESSION_TARGET], errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = np.log(price / area) - market.transform(df)

        rows = key.assign(level=relative)
        rows = rows[np.isfinite(rows["level"]) & rows["complex_id"].notna() & rows["area"].notna()]
        if rows.empty:
            raise ComplexLevelError("단지 수준 표를 만들 유효한 거래가 없습니다.")

        monthly = rows.groupby(["complex_id", "area", "ym"], as_index=False)["level"].mean()
        return cls(monthly)

    # -- 학습용 -------------------------------------------------------------
    def attach(self, df: pd.DataFrame) -> pd.DataFrame:
        """각 행에 '그 달 **이전**' 수준을 붙인다. 같은 달은 쓰지 않는다.

        학습·평가에서 쓴다. 조회표가 그 프레임 자신에서 만들어졌더라도, 참조는 항상
        직전 달 이전이라 그 행의 가격이 자기 입력으로 돌아오지 않는다.
        """
        lagged = self._lagged()
        key = _key(df)
        merged = key.merge(lagged, on=["complex_id", "area", "ym"], how="left")
        merged.index = df.index

        out = df.copy()
        out[S.PREV_LEVEL] = merged["prev_level"].to_numpy()
        out[S.PREV_LEVEL3] = merged["prev_level3"].to_numpy()
        out[S.PREV_LEVEL_GAP] = merged["prev_gap"].to_numpy()
        return out

    def _lagged(self) -> pd.DataFrame:
        """관측된 달마다 '그 전까지의 수준' 을 미리 계산해 둔다."""
        m = self._monthly
        g = m.groupby(["complex_id", "area"], sort=False)
        out = m[["complex_id", "area", "ym"]].copy()
        out["prev_level"] = g["level"].shift(1)
        out["prev_level3"] = g["level"].transform(
            lambda s: s.shift(1).rolling(ROLLING_MONTHS, min_periods=1).mean()
        )
        months = g["ym"].transform(lambda s: s.astype("int64"))
        out["prev_gap"] = months.diff().where(g.cumcount() > 0)
        return out

    # -- 서빙용 -------------------------------------------------------------
    def latest(self, complex_id: str, area_m2: float) -> dict[str, float] | None:
        """그 단지·평형의 **가장 최근** 수준. 없으면 None.

        서빙에서는 조회표가 학습 끝난 달까지만 있으므로 '직전 달' 이 아니라 '마지막으로
        관측된 달' 을 쓴다. 상대값이라 몇 달 묵어도 수준 자체는 유효하다.
        """
        cid = str(complex_id)
        exact = self._latest_table.get((cid, _area_key(area_m2)))
        if exact:
            return dict(exact)

        # 정확히 같은 평형이 없으면 그 단지에서 가장 가까운 평형으로 떨어진다. 1㎡ 넘게
        # 차이 나면 다른 평형이므로 쓰지 않는다 (84㎡ 와 59㎡ 는 수준이 다르다).
        asked = float(area_m2)
        near = [
            (abs(area - asked), key)
            for (key_cid, area), key in ((k, k) for k in self._latest_table)
            if key_cid == cid and abs(area - asked) <= 1.0
        ]
        if not near:
            return None
        return dict(self._latest_table[min(near)[1]])

    def attach_for_serving(self, df: pd.DataFrame) -> pd.DataFrame:
        """단건 예측 프레임에 수준을 채운다. 못 찾으면 비워 둔다 (모델이 결측을 받는다)."""
        out = df.copy()
        levels: list[float] = []
        levels3: list[float] = []
        gaps: list[float] = []
        for _, row in df.iterrows():
            found = None
            if pd.notna(row.get(S.COMPLEX_ID)) and pd.notna(row.get(S.AREA_M2)):
                found = self.latest(str(row[S.COMPLEX_ID]), float(row[S.AREA_M2]))
            if found is None:
                levels.append(np.nan)
                levels3.append(np.nan)
                gaps.append(np.nan)
                continue
            levels.append(found["level"])
            levels3.append(found["level3"])
            asked = pd.Period(pd.Timestamp(row[S.CONTRACT_DATE]), freq="M")
            gaps.append(float((asked - pd.Period(found["month"], freq="M")).n))
        out[S.PREV_LEVEL] = levels
        out[S.PREV_LEVEL3] = levels3
        out[S.PREV_LEVEL_GAP] = gaps
        return out

    # -- 저장 / 불러오기 -----------------------------------------------------
    def __len__(self) -> int:
        return len(self._monthly)

    @property
    def n_groups(self) -> int:
        return len(self._latest_table)

    def save(self, path: str | Path) -> Path:
        """**서빙 요약표만** 저장한다 — (단지, 평형) 마다 마지막 수준 한 줄.

        월별 전체 이력은 학습할 때 데이터셋에서 다시 만들면 되므로 담지 않는다.
        전체를 담으면 7.2MB, 요약만 담으면 1MB 남짓이다.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "format": LEVEL_FORMAT,
            "n_groups": len(self._latest_table),
            "rows": [
                {"complex_id": cid, "area": area, **value}
                for (cid, area), value in self._latest_table.items()
            ],
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), "utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> ComplexLevel:
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ComplexLevelError(f"단지 수준 표를 읽을 수 없습니다: {source}") from exc
        if payload.get("format") != LEVEL_FORMAT:
            raise ComplexLevelError(
                f"단지 수준 표 형식이 다릅니다 (파일 {payload.get('format')!r}, "
                f"현재 {LEVEL_FORMAT}): {source}"
            )
        latest = {
            (str(r["complex_id"]), float(r["area"])): {
                "level": float(r["level"]),
                "level3": float(r["level3"]),
                "month": str(r["month"]),
            }
            for r in payload["rows"]
        }
        # 저장본에는 월별 이력이 없다. 서빙에는 요약표만 있으면 되고, 학습은 build() 로
        # 데이터셋에서 다시 만든다.
        empty = pd.DataFrame({"complex_id": [], "area": [], "ym": [], "level": []})
        empty["ym"] = pd.PeriodIndex([], freq="M")
        return cls(empty, latest=latest)
