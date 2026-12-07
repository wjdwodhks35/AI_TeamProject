"""시장지수 예측과 미래 가격 예측."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from apartment_ml import schemas as S
from apartment_ml.models.forecast import (
    BAND_Z,
    BAND_Z_INNER,
    MAX_HORIZON,
    SCENARIO_RATES,
    ForecastError,
    MarketIndexForecaster,
    forecast_prices,
    forecast_rate_lines,
)
from apartment_ml.models.market_index import MarketIndex


def history(months: int = 36, monthly_growth: float = 0.004) -> pd.DataFrame:
    """자치구 2곳 × months 개월, 매달 일정하게 오르는 시장."""
    rows = []
    start = pd.Timestamp("2022-01-15")
    for m in range(months):
        date = start + pd.DateOffset(months=m)
        for district, level in (("강남구", 20_000_000), ("노원구", 8_000_000)):
            for i in range(12):
                area = 60.0 + i
                ppm = level * np.exp(monthly_growth * m)
                rows.append(
                    {
                        S.CONTRACT_DATE: date,
                        S.DISTRICT: district,
                        S.AREA_M2: area,
                        S.REGRESSION_TARGET: ppm * area,
                    }
                )
    return pd.DataFrame(rows)


def test_extend_continues_the_series():
    """연장한 지수는 미래 달에도 값을 주고, 오르는 시장이면 계속 오른다."""
    f = MarketIndexForecaster().fit(history())
    extended = f.extend(6)

    future = [f.last_month + i for i in range(1, 7)]
    values = [extended.gu_[(m, "강남구")] for m in future]
    assert all(np.isfinite(values))
    assert values == sorted(values)  # 감쇠는 하지만 방향은 유지한다

    # 연장 전에는 미래 달이 마지막 값으로 고정되지만, 연장하면 달라진다
    frame = pd.DataFrame(
        {
            S.CONTRACT_DATE: [future[-1].to_timestamp()],
            S.DISTRICT: ["강남구"],
            S.AREA_M2: [84.0],
        }
    )
    assert extended.transform(frame)[0] > f.base_.transform(frame)[0]


def test_horizon_spread_grows():
    """멀리 볼수록 구간이 넓어져야 한다. 안 그러면 구간이 거짓말이 된다."""
    f = MarketIndexForecaster().fit(history())
    assert f.horizon_sd(1) <= f.horizon_sd(6) <= f.horizon_sd(12)
    assert f.horizon_sd(MAX_HORIZON + 99) == f.horizon_sd(MAX_HORIZON)


def test_forecast_prices_shape_and_band():
    class FakeModel:
        name = "fake"
        market_ = None
        log_residual_sd_ = 0.1

        def predict_with_market(self, frame, market):
            # 지수를 그대로 가격처럼 쓴다. 바꿔 끼운 지수가 쓰이는지 확인하는 용도.
            return np.exp(market.transform(frame)) * 1000.0

    f = MarketIndexForecaster().fit(history())
    row = pd.DataFrame(
        {
            S.CONTRACT_DATE: [pd.Timestamp("2025-01-15")],
            S.DISTRICT: ["강남구"],
            S.AREA_M2: [84.0],
        }
    )
    points = forecast_prices(FakeModel(), row, f, months=12)

    assert len(points) == 12
    assert [p.horizon for p in points] == list(range(1, 13))
    assert all(p.low_krw < p.price_krw < p.high_krw for p in points)
    # 지평이 길수록 구간이 넓어진다
    width = [(p.high_krw / p.price_krw) for p in points]
    assert width[-1] > width[0]

    with pytest.raises(ValueError, match="1행"):
        forecast_prices(FakeModel(), pd.concat([row, row]), f, months=3)
    with pytest.raises(ValueError, match="months"):
        forecast_prices(FakeModel(), row, f, months=0)


def test_rejects_short_history():
    with pytest.raises(ForecastError, match="개월 이상"):
        MarketIndexForecaster().fit(history(months=6))
    with pytest.raises(ForecastError, match="fit"):
        MarketIndexForecaster.from_index(MarketIndex())


class _RateFake:
    """금리 자체에는 반응하지 않는 스텁. 선이 벌어지는 건 rate_delta 때문이어야 한다."""

    name = "fake"
    market_ = None
    log_residual_sd_ = 0.1

    def predict_with_market(self, frame, market):
        return np.exp(market.transform(frame)) * 1000.0


def _one_row() -> pd.DataFrame:
    return pd.DataFrame(
        {
            S.CONTRACT_DATE: [pd.Timestamp("2025-01-15")],
            S.DISTRICT: ["강남구"],
            S.AREA_M2: [84.0],
            S.BASE_RATE: [3.0],
        }
    )


def test_rate_lines_diverge_over_time():
    """금리 선은 평행하면 안 된다 — 12개월을 그려도 정보가 늘지 않기 때문이다.

    높이는 회귀가(여기 스텁은 반응하지 않는다), 기울기는 RATE_GROWTH_PER_PP 가정이
    만든다. 가정이 들어갔으므로 지평이 길수록 벌어져야 한다.
    """
    f = MarketIndexForecaster().fit(history())
    lines = forecast_rate_lines(_RateFake(), _one_row(), f, 12, current_rate=3.0)

    assert len(lines) == len(SCENARIO_RATES)
    assert sum(line.is_current for line in lines) == 1

    low = next(line for line in lines if line.base_rate == 0.5)
    cur = next(line for line in lines if line.is_current)
    first = low.points[0].price_krw / cur.points[0].price_krw
    last = low.points[-1].price_krw / cur.points[-1].price_krw
    assert last > first


def test_rate_delta_zero_keeps_old_behaviour():
    """rate_delta 를 안 주면 기존 예측과 한 푼도 달라지지 않아야 한다."""
    f = MarketIndexForecaster().fit(history())
    row = _one_row()
    plain = forecast_prices(_RateFake(), row, f, months=6)
    same = forecast_prices(_RateFake(), row, f, months=6, rate_delta=0.0)
    assert [p.price_krw for p in plain] == [p.price_krw for p in same]


def test_inner_band_is_narrower_than_outer():
    """50% 구간은 80% 안에 들어 있어야 한다. 화면이 그리는 건 안쪽이다."""
    f = MarketIndexForecaster().fit(history())
    for p in forecast_prices(_RateFake(), _one_row(), f, months=12):
        assert p.low_krw < p.inner_low_krw < p.price_krw < p.inner_high_krw < p.high_krw


def test_inner_band_width_matches_the_50_percent_quantile():
    """폭은 같은 산포에서 분위수만 바꾼 것이다 — 따로 재지 않는다."""
    f = MarketIndexForecaster().fit(history())
    p = forecast_prices(_RateFake(), _one_row(), f, months=1)[0]
    outer = math.log(p.high_krw / p.price_krw)
    inner = math.log(p.inner_high_krw / p.price_krw)
    assert inner / outer == pytest.approx(BAND_Z_INNER / BAND_Z)


def test_level_gap_follows_the_forecast_month():
    """계약일을 옮기면 '조회표가 몇 달 낡았는지' 도 같이 옮겨야 한다.

    전에는 prev_level_gap 이 사용자가 넣은 계약일에 묶여 12개월치 전망 전체에
    그대로 박혔다. 그래서 계약일만 바꿔도 전망이 달라졌다 — 전망은 '지금부터
    앞으로' 라 계약일과 무관해야 하는데도.
    """
    seen: list[float] = []

    class GapModel:
        name = "gap"
        market_ = None
        log_residual_sd_ = 0.0

        def predict_with_market(self, frame, market):
            seen.extend(frame[S.PREV_LEVEL_GAP].tolist())
            return np.full(len(frame), 1e9)

    f = MarketIndexForecaster().fit(history())

    def row(date: str, gap: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                S.CONTRACT_DATE: [pd.Timestamp(date)],
                S.DISTRICT: ["강남구"],
                S.AREA_M2: [84.0],
                S.PREV_LEVEL_GAP: [gap],
            }
        )

    # 조회표 기록 시점이 같으면(2024-07), 계약일이 무엇이든 전망에 들어가는 gap 은 같다
    seen.clear()
    forecast_prices(GapModel(), row("2025-01-15", 6.0), f, months=3)
    from_january = list(seen)

    seen.clear()
    forecast_prices(GapModel(), row("2025-06-15", 11.0), f, months=3)
    assert seen == from_january

    # 그리고 달이 갈수록 1씩 낡는다
    assert from_january == [from_january[0] + i for i in range(3)]
