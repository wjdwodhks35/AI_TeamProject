"""단지·평형 수준: 누수 방지 · 평형 묶음 · 서빙 조회 · 파일 왕복.

이 표는 회귀의 가장 강한 입력이면서(MAE 1.32 → 1.13억) 가장 깨지기 쉽다. 같은 달을
참조하면 정답을 입력으로 주는 셈이고, 학습과 서빙이 평형 키를 다르게 만들면 조회가
조용히 전부 빗나간다. 그래서 그 두 가지를 먼저 고정한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apartment_ml import schemas as S
from apartment_ml.models.complex_level import ComplexLevel, ComplexLevelError


class FlatMarket:
    """지수가 0인 시장. 상대값 = log(평당가) 라서 기대값을 손으로 쓸 수 있다."""

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(df), dtype="float64")


def deals(spec: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    """(계약일, 단지, 면적, 가격) 목록 → 거래 프레임."""
    return pd.DataFrame(
        {
            S.CONTRACT_DATE: pd.to_datetime([s[0] for s in spec]),
            S.DISTRICT: ["강남구"] * len(spec),
            S.COMPLEX_ID: [s[1] for s in spec],
            S.AREA_M2: [s[2] for s in spec],
            S.REGRESSION_TARGET: [s[3] for s in spec],
        }
    )


def level_of(price: float, area: float) -> float:
    return float(np.log(price / area))


# -- 누수 방지 ---------------------------------------------------------------


def test_same_month_is_not_visible():
    """그 행의 가격이 자기 입력으로 돌아오면 안 된다.

    계약 시점에는 그 달 신고가 아직 끝나지 않았다. 첫 달 행은 참조할 과거가 없으므로
    결측이어야 하고, 둘째 달 행은 **첫 달** 값을 봐야 한다.
    """
    df = deals(
        [
            ("2024-01-10", "A", 84.0, 1_000_000_000),
            ("2024-02-10", "A", 84.0, 2_000_000_000),
        ]
    )
    out = ComplexLevel.build(df, FlatMarket()).attach(df)

    assert pd.isna(out[S.PREV_LEVEL].iloc[0])  # 과거가 없다
    assert out[S.PREV_LEVEL].iloc[1] == pytest.approx(level_of(1_000_000_000, 84.0))
    # 2월 행이 자기 달 평균(20억)을 보면 이 값이 나올 것이다 — 나오면 누수다
    assert out[S.PREV_LEVEL].iloc[1] != pytest.approx(level_of(2_000_000_000, 84.0))


def test_same_month_multiple_deals_do_not_see_each_other():
    """같은 달 여러 건도 서로를 보지 않는다 (월 단위로 묶은 뒤 직전 달 이전만)."""
    df = deals(
        [
            ("2024-01-10", "A", 84.0, 1_000_000_000),
            ("2024-01-20", "A", 84.0, 3_000_000_000),
        ]
    )
    out = ComplexLevel.build(df, FlatMarket()).attach(df)
    assert out[S.PREV_LEVEL].isna().all()


def test_rolling_mean_averages_three_prior_months():
    """prev_level3 은 직전 3달 평균. 한 달치만 쓰면 거래 1~2건 묶음에서 값이 튄다."""
    df = deals(
        [
            ("2024-01-10", "A", 100.0, 1_000_000_000),
            ("2024-02-10", "A", 100.0, 2_000_000_000),
            ("2024-03-10", "A", 100.0, 4_000_000_000),
            ("2024-04-10", "A", 100.0, 9_900_000_000),
        ]
    )
    out = ComplexLevel.build(df, FlatMarket()).attach(df)
    expected = np.mean([level_of(p, 100.0) for p in (1e9, 2e9, 4e9)])
    assert out[S.PREV_LEVEL3].iloc[3] == pytest.approx(expected)
    assert out[S.PREV_LEVEL].iloc[3] == pytest.approx(level_of(4_000_000_000, 100.0))


def test_gap_counts_months_since_last_observation():
    """시차는 '몇 달 전 값인지'. 거래가 드문 평형일수록 커지고, 정확도가 거기서 갈린다."""
    df = deals(
        [
            ("2024-01-10", "A", 84.0, 1_000_000_000),
            ("2024-07-10", "A", 84.0, 1_100_000_000),
        ]
    )
    out = ComplexLevel.build(df, FlatMarket()).attach(df)
    assert out[S.PREV_LEVEL_GAP].iloc[1] == pytest.approx(6.0)


def test_other_complex_is_not_mixed_in():
    df = deals(
        [
            ("2024-01-10", "A", 84.0, 1_000_000_000),
            ("2024-02-10", "B", 84.0, 5_000_000_000),
        ]
    )
    out = ComplexLevel.build(df, FlatMarket()).attach(df)
    assert out[S.PREV_LEVEL].isna().all()  # B 는 A 의 과거를 쓸 수 없다


# -- 평형 묶음 ---------------------------------------------------------------


def test_areas_within_one_square_meter_are_one_group():
    """84.97 과 84.9 는 같은 평형이다. 더 잘게 쪼개면 묶음당 거래가 1~2건이 된다."""
    df = deals(
        [
            ("2024-01-10", "A", 84.97, 1_000_000_000),
            ("2024-02-10", "A", 84.9, 1_000_000_000),
        ]
    )
    level = ComplexLevel.build(df, FlatMarket())
    assert level.n_groups == 1
    assert level.attach(df)[S.PREV_LEVEL].iloc[1] is not None
    assert not pd.isna(level.attach(df)[S.PREV_LEVEL].iloc[1])


def test_different_areas_stay_separate():
    """59㎡ 와 84㎡ 는 수준이 다르다 — 섞으면 안 된다."""
    df = deals(
        [
            ("2024-01-10", "A", 59.0, 800_000_000),
            ("2024-02-10", "A", 84.0, 1_000_000_000),
        ]
    )
    level = ComplexLevel.build(df, FlatMarket())
    assert level.n_groups == 2
    assert level.attach(df)[S.PREV_LEVEL].isna().all()


# -- 서빙 조회 ---------------------------------------------------------------


def test_latest_returns_most_recent_month():
    """서빙은 '직전 달' 이 아니라 '마지막으로 관측된 달' 을 쓴다.

    조회표는 학습이 끝난 달까지만 있고 사용자는 그 뒤를 묻는다. 상대값이라 몇 달 묵어도
    수준 자체는 유효하다.
    """
    df = deals(
        [
            ("2024-01-10", "A", 84.0, 1_000_000_000),
            ("2024-02-10", "A", 84.0, 2_000_000_000),
        ]
    )
    found = ComplexLevel.build(df, FlatMarket()).latest("A", 84.0)
    assert found is not None
    assert found["level"] == pytest.approx(level_of(2_000_000_000, 84.0))
    assert found["month"] == "2024-02"


def test_latest_falls_back_to_nearest_area_within_one_meter():
    df = deals([("2024-01-10", "A", 84.0, 1_000_000_000)])
    level = ComplexLevel.build(df, FlatMarket())
    assert level.latest("A", 84.4) is not None  # 같은 평형으로 본다
    assert level.latest("A", 59.0) is None  # 1㎡ 넘게 다르면 다른 평형


def test_latest_returns_none_for_unknown_complex():
    df = deals([("2024-01-10", "A", 84.0, 1_000_000_000)])
    assert ComplexLevel.build(df, FlatMarket()).latest("없는단지", 84.0) is None


def test_attach_for_serving_leaves_missing_rows_empty():
    """못 찾으면 비워 둔다. 모델이 결측을 받도록 해야 0 으로 채우는 사고가 안 난다."""
    df = deals([("2024-01-10", "A", 84.0, 1_000_000_000)])
    level = ComplexLevel.build(df, FlatMarket())

    ask = pd.DataFrame(
        {
            S.CONTRACT_DATE: pd.to_datetime(["2024-05-01", "2024-05-01"]),
            S.COMPLEX_ID: ["A", "없는단지"],
            S.AREA_M2: [84.0, 84.0],
        }
    )
    out = level.attach_for_serving(ask)
    assert out[S.PREV_LEVEL].iloc[0] == pytest.approx(level_of(1_000_000_000, 84.0))
    assert out[S.PREV_LEVEL_GAP].iloc[0] == pytest.approx(4.0)  # 1월 값으로 5월을 답한다
    assert pd.isna(out[S.PREV_LEVEL].iloc[1])
    assert pd.isna(out[S.PREV_LEVEL_GAP].iloc[1])


def test_attach_for_serving_handles_missing_complex_id():
    """단지를 안 보낸 요청도 그냥 통과해야 한다 (자치구 수준 추정으로 떨어진다)."""
    df = deals([("2024-01-10", "A", 84.0, 1_000_000_000)])
    ask = pd.DataFrame(
        {
            S.CONTRACT_DATE: pd.to_datetime(["2024-05-01"]),
            S.COMPLEX_ID: [None],
            S.AREA_M2: [84.0],
        }
    )
    out = ComplexLevel.build(df, FlatMarket()).attach_for_serving(ask)
    assert pd.isna(out[S.PREV_LEVEL].iloc[0])


# -- 파일 왕복 ---------------------------------------------------------------


def test_save_load_roundtrip_keeps_serving_lookup(tmp_path):
    """저장본은 서빙 요약표만 담는다. 월별 이력은 학습 때 다시 만든다."""
    df = deals(
        [
            ("2024-01-10", "A", 84.0, 1_000_000_000),
            ("2024-02-10", "A", 84.0, 2_000_000_000),
            ("2024-02-10", "B", 59.0, 700_000_000),
        ]
    )
    level = ComplexLevel.build(df, FlatMarket())
    path = level.save(tmp_path / "level.json")

    loaded = ComplexLevel.load(path)
    assert loaded.n_groups == level.n_groups == 2
    for cid, area in (("A", 84.0), ("B", 59.0)):
        assert loaded.latest(cid, area) == level.latest(cid, area)


def test_load_rejects_other_format(tmp_path):
    """형식이 다른 파일을 조용히 읽으면 조회가 전부 빗나간다."""
    path = tmp_path / "level.json"
    path.write_text('{"format": 0, "rows": []}', encoding="utf-8")
    with pytest.raises(ComplexLevelError, match="형식"):
        ComplexLevel.load(path)


def test_load_rejects_broken_file(tmp_path):
    path = tmp_path / "level.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ComplexLevelError, match="읽을 수 없"):
        ComplexLevel.load(path)


# -- 만들 수 없는 경우 -------------------------------------------------------


def test_build_requires_columns():
    with pytest.raises(ComplexLevelError, match="컬럼"):
        ComplexLevel.build(pd.DataFrame({S.DISTRICT: ["강남구"]}), FlatMarket())


def test_build_rejects_frame_without_usable_prices():
    df = deals([("2024-01-10", "A", 84.0, 0.0)])
    df[S.REGRESSION_TARGET] = np.nan
    with pytest.raises(ComplexLevelError, match="유효한 거래"):
        ComplexLevel.build(df, FlatMarket())


# -- 과거 날짜 조회 -----------------------------------------------------------


def test_serving_uses_the_reading_before_the_contract_month():
    """서빙도 학습과 같이 '계약 월 직전' 을 본다.

    전에는 날짜와 무관하게 마지막 관측을 썼다. 그래서 과거 거래를 물어보면 거래
    이후에 측정된 수준이 붙고 prev_level_gap 이 음수가 됐다 — 학습에서는 항상
    양수(1~61)였던 값이라 모델이 본 적 없는 입력이고, 그 시점에 알 수 없었던
    정보를 쓰는 것이라 누출이기도 하다. 서빙 표본의 68%가 그랬다.
    """
    table = ComplexLevel.build(
        deals(
            [
                ("2021-03-10", "A", 84.0, 840_000_000),
                ("2023-05-10", "A", 84.0, 1_050_000_000),
                ("2026-08-10", "A", 84.0, 1_260_000_000),
            ]
        ),
        FlatMarket(),
    )

    def gap_and_month(contract: str) -> tuple[float, str]:
        frame = pd.DataFrame(
            {
                S.CONTRACT_DATE: pd.to_datetime([contract]),
                S.COMPLEX_ID: ["A"],
                S.AREA_M2: [84.0],
            }
        )
        out = table.attach_for_serving(frame)
        return float(out[S.PREV_LEVEL_GAP].iat[0]), str(out[S.PREV_LEVEL].iat[0])

    # 2023-06 거래는 2023-05 를 참조해야 한다 (2026-08 이 아니라)
    gap, level = gap_and_month("2023-06-15")
    assert gap == 1
    assert level == str(level_of(1_050_000_000, 84.0))

    # 지금·미래를 물으면 마지막 관측을 쓴다 — 종전과 같다
    assert gap_and_month("2026-09-15")[0] == 1
    assert gap_and_month("2027-08-15")[0] == 12

    # 어느 관측보다도 앞선 날짜면 비워 둔다. 여기서 마지막 관측으로 떨어지면
    # 거래 이후 정보를 쓰게 된다.
    frame = pd.DataFrame(
        {
            S.CONTRACT_DATE: pd.to_datetime(["2021-01-15"]),
            S.COMPLEX_ID: ["A"],
            S.AREA_M2: [84.0],
        }
    )
    out = table.attach_for_serving(frame)
    assert pd.isna(out[S.PREV_LEVEL].iat[0])
    assert pd.isna(out[S.PREV_LEVEL_GAP].iat[0])


def test_save_load_keeps_monthly_history(tmp_path):
    """과거 날짜 조회가 월별 이력에 달려 있으므로 저장본에 들어가야 한다."""
    table = ComplexLevel.build(
        deals(
            [
                ("2021-03-10", "A", 84.0, 840_000_000),
                ("2023-05-10", "A", 84.0, 1_050_000_000),
                ("2026-08-10", "A", 84.0, 1_260_000_000),
            ]
        ),
        FlatMarket(),
    )
    back = ComplexLevel.load(table.save(tmp_path / "level.json"))

    hit = back.as_of("A", 84.0, pd.Period("2023-06", freq="M"))
    assert hit is not None and hit["month"] == "2023-05"
    assert back.as_of("A", 84.0, pd.Period("2021-01", freq="M")) is None
    assert back.latest("A", 84.0)["month"] == "2026-08"
