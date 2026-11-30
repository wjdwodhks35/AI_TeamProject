"""학습 데이터(data/processed/training_dataset.csv) → 가격 회귀 모델 학습·비교.

``scripts/build_dataset.py`` 로 만든 표가 있어야 한다. 외부 네트워크는 쓰지 않는다.

실행
----
    python scripts/train_price.py                      # 전체 비교 후 최고 모델 저장
    python scripts/train_price.py --models gradient_boosting
    python scripts/train_price.py --no-market          # 시장지수 없이 (절대가격 학습)
    python scripts/train_price.py --no-location        # 동·단지 인코딩 없이

평가 방식
---------
계약일 기준 시간순 70/15/15 분할. test 구간은 학습 구간보다 **미래**이므로,
무작위 분할보다 점수가 낮게 나오는 게 정상이고 실제 쓰임에 가까운 수치다.

기준선을 함께 출력한다: '자치구 + 평형대(10㎡ 단위) 중앙값' 조회. 학습이 전혀
없는 방식이므로, 모델이 이걸 못 넘기면 모델을 쓸 이유가 없다.

모델 비교 표는 전부 **train 만으로** 학습한 값이다(공정한 비교). 저장하는 배포본은
여기서 두 단계를 더 거친다.

1. 최고 모델의 로그 복원 편향 보정계수를 **valid** 에서 구한다.
2. **train+valid** 로 다시 학습하고 1의 계수를 그대로 적용해 저장한다.

valid 구간(최근 7개월)을 버리면 그 사이 거래된 단지를 못 본 상태로 예측하게 된다.
측정 결과 test MAE 1.34억 -> 1.12억, 편향 -0.41억 -> -0.02억 차이가 났다. 보정계수는
valid 를 학습에 넣기 전 모델에서 구하므로 test 정보는 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from apartment_ml import schemas as S
from apartment_ml.config import get_settings
from apartment_ml.evaluation.metrics import regression_metrics
from apartment_ml.evaluation.split import (
    TimeSplit,
    expanding_window_splits,
    time_based_split,
)
from apartment_ml.models.complex_directory import ComplexDirectory
from apartment_ml.models.complex_level import ComplexLevel
from apartment_ml.models.forecast import BAND_Z
from apartment_ml.models.market_index import MarketIndex
from apartment_ml.models.regression import REGRESSOR_FACTORIES, PriceRegressionModel

DEFAULT_DATA = Path("data/processed/training_dataset.csv")
AREA_BAND = 10.0


def load_split(path: Path) -> TimeSplit:
    if not path.exists():
        raise SystemExit(
            f"학습 데이터가 없습니다: {path}\n먼저 scripts/build_dataset.py 를 실행하세요."
        )
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df[S.CONTRACT_DATE] = pd.to_datetime(df[S.CONTRACT_DATE])
    return time_based_split(df)


def baseline_lookup(split: TimeSplit) -> dict[str, np.ndarray]:
    """기준선: 학습 구간의 '자치구 + 평형대' 중앙값을 그대로 쓴다."""
    overall = float(split.train[S.REGRESSION_TARGET].median())

    def band(part: pd.DataFrame) -> pd.Series:
        return (part[S.AREA_M2] // AREA_BAND * AREA_BAND).astype("float64")

    table = split.train.groupby([split.train[S.DISTRICT], band(split.train)])[
        S.REGRESSION_TARGET
    ].median()

    def predict(part: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([part[S.DISTRICT], band(part)])
        return table.reindex(keys).fillna(overall).to_numpy("float64")

    return {"valid": predict(split.valid), "test": predict(split.test)}


def score(split: TimeSplit, pred: dict[str, np.ndarray]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in ("valid", "test"):
        part = getattr(split, name)
        truth = part[S.REGRESSION_TARGET].to_numpy("float64")
        guess = np.clip(pred[name], 1.0, None)
        for key, value in regression_metrics(truth, guess).items():
            out[f"{name}_{key}"] = value
        out[f"{name}_bias"] = float(np.mean(guess - truth))
    return out


def print_header() -> None:
    print(f"\n{'모델':30}{'valid MAE':>11}{'test MAE':>11}{'R2':>8}{'MAPE':>8}{'편향':>10}")
    print("-" * 78)


def print_row(label: str, m: dict[str, float], *, valid_in_train: bool = False) -> None:
    # valid 를 학습에 넣은 모델의 valid MAE 는 자기 학습 데이터 점수라 의미가 없다.
    valid = "         -" if valid_in_train else f"{m['valid_mae'] / 1e8:10.2f}억"
    print(
        f"{label:30}{valid}{m['test_mae'] / 1e8:10.2f}억"
        f"{m['test_r2']:8.3f}{m['test_mape']:7.1f}%{m['test_bias'] / 1e8:+9.2f}억",
        flush=True,
    )


def monthly_bias(split: TimeSplit, pred: np.ndarray) -> None:
    """test 구간의 월별 편향. 한쪽으로 쏠리면 시점 흐름을 못 따라가는 것이다."""
    frame = pd.DataFrame(
        {
            "ym": split.test[S.CONTRACT_DATE].dt.to_period("M"),
            "err": np.clip(pred, 1.0, None) - split.test[S.REGRESSION_TARGET].to_numpy("float64"),
        }
    )
    print("\ntest 월별 편향 (예측 - 실제)")
    for ym, group in frame.groupby("ym"):
        print(f"  {ym}  n={len(group):6,}  {group['err'].mean() / 1e8:+6.2f}억")


def main() -> None:
    parser = argparse.ArgumentParser(description="가격 회귀 모델 학습·비교")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    # 기본 경로는 설정에서 가져온다. API 가 읽는 경로와 어긋나면 모델을 못 찾는다.
    parser.add_argument(
        "--out", type=Path, default=None, help="기본값: settings 의 price_model_path"
    )
    parser.add_argument(
        "--directory-out",
        type=Path,
        default=None,
        help="기본값: settings 의 complex_directory_path",
    )
    parser.add_argument(
        "--models", nargs="+", default=list(REGRESSOR_FACTORIES), choices=list(REGRESSOR_FACTORIES)
    )
    parser.add_argument(
        "--no-market",
        action="store_true",
        help="시장지수 없이 절대가격을 학습한다 (시점 흐름을 못 따라간다 — 비교용)",
    )
    parser.add_argument("--no-location", action="store_true", help="동·단지 인코딩을 쓰지 않는다")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split = load_split(args.data)
    for name in ("train", "valid", "test"):
        part = getattr(split, name)
        dates = part[S.CONTRACT_DATE]
        print(f"{name:5} {len(part):8,}건  {dates.min():%Y-%m-%d} ~ {dates.max():%Y-%m-%d}")

    print_header()
    print_row("기준선: 자치구+평형 중앙값", score(split, baseline_lookup(split)))

    # 시장지수는 '예측 시점에 이미 신고가 끝난 직전월 거래' 로 만든다. 운영에서도
    # 같은 정보를 쓸 수 있으므로, 전 구간 이력으로 만들어 두고 각 행은 직전월 값만 본다.
    history = pd.concat([split.train, split.valid, split.test])
    market = None if args.no_market else MarketIndex().fit(history)
    location = () if args.no_location else S.REGRESSION_LOCATION_FEATURES

    # 단지·평형의 직전 달 수준을 입력에 붙인다. 참조는 항상 직전 달 이전이므로 그 행의
    # 가격이 자기 입력으로 돌아오지 않는다 (models/complex_level.py).
    level: ComplexLevel | None = None
    if market is not None:
        level = ComplexLevel.build(history, market)
        split = TimeSplit(
            train=level.attach(split.train),
            valid=level.attach(split.valid),
            test=level.attach(split.test),
        )
        filled = split.train[S.PREV_LEVEL].notna().mean()
        print(f"\n단지·평형 수준: {level.n_groups:,}개 묶음, train 채움률 {filled:.1%}")

    best: tuple[float, str, PriceRegressionModel] | None = None
    for name in args.models:
        started = time.time()
        model = PriceRegressionModel(
            name,
            location_features=location,
            relative_to_market=market is not None,
            market_index=market,
            random_state=args.seed,
        ).fit(split.train)
        pred = {part: model.predict(getattr(split, part)) for part in ("valid", "test")}
        metrics = score(split, pred)
        print_row(f"{name} ({time.time() - started:.0f}초)", metrics)
        if best is None or metrics["valid_mae"] < best[0]:
            best = (metrics["valid_mae"], name, model)

    if best is None:
        return
    _, name, model = best

    # (1) 로그 복원 편향 보정계수를 valid 에서 구한다
    factor = model.calibrate(split.valid)
    print_row(
        f"{name} + 편향보정 (x{factor:.4f})",
        score(split, {p: model.predict(getattr(split, p)) for p in ("valid", "test")}),
    )

    # (2) valid 까지 넣어 다시 학습한다. 이게 저장되는 배포본이다.
    deployed = PriceRegressionModel(
        name,
        location_features=location,
        relative_to_market=market is not None,
        market_index=market,
        random_state=args.seed,
    ).fit(pd.concat([split.train, split.valid]))
    # 구간용 산포는 배포본과 같은 조건에서 재야 한다 (oof_residual_sd 주석 참고).
    residual_sd = oof_residual_sd(
        name,
        pd.concat([split.train, split.valid]),
        location=location,
        market=market,
        seed=args.seed,
    )
    deployed.set_log_bias_factor(factor, residual_sd=residual_sd, source=_date_range(split.valid))
    pred_test = deployed.predict(split.test)
    print_row(
        f"{name} + 보정 + train+valid 학습",
        score(split, {"valid": model.predict(split.valid), "test": pred_test}),
        valid_in_train=True,
    )

    monthly_bias(split, pred_test)

    settings = get_settings()
    out = args.out or settings.price_model_path
    out.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"\n저장: {name}, train+valid {deployed.metadata['n_train']:,}건 학습, "
        f"보정계수 {factor:.4f} -> {deployed.save(out)}"
    )

    # 단지 목록: API 가 프론트에 내려줄 선택 목록. 모델이 학습한 구간과 같게 만든다.
    directory = ComplexDirectory.build(pd.concat([split.train, split.valid]))
    directory_out = args.directory_out or settings.complex_directory_path
    print(f"단지 목록: {len(directory):,}개 단지 -> {directory.save(directory_out)}")

    # 서빙용 수준 조회표. API 가 단건 예측에서 이 값을 채운다.
    if level is not None:
        path = level.save(settings.complex_level_path)
        print(f"단지·평형 수준: {level.n_groups:,}개 묶음 -> {path}")


def oof_residual_sd(
    name: str,
    frame: pd.DataFrame,
    *,
    location: tuple[str, ...],
    market: MarketIndex | None,
    seed: int,
    n_splits: int = 4,
) -> float:
    """예측구간에 쓸 로그 잔차 산포를 out-of-fold 로 잰다.

    왜 valid 에서 재면 안 되는가
    ---------------------------
    valid 잔차는 **train 만으로 학습한 모델**의 것이다. 배포본은 train+valid 로 다시
    학습해서 더 정확하므로, 그 값을 그대로 쓰면 구간이 실제보다 넓어진다. 실제로
    test 커버리지가 목표 80% 가 아니라 88.3% 였다 (sd 0.1426 vs test 실측 0.1233).

    test 로 재는 것은 반칙이므로, train+valid 안에서 시간순 교차검증을 돌려 각 fold 의
    **학습에 쓰이지 않은 구간** 잔차를 모은다.

    fold 마다 학습량이 다르므로(1/5 ~ 4/5) 마지막 fold 만 쓴다. 학습 데이터 크기와
    시점이 배포본에 가장 가깝다. 앞 fold 들은 참고용으로 찍기만 한다.

    표준편차를 그대로 쓰지 않는다
    ----------------------------
    구간은 ``sd * 1.2816`` (정규분포의 80% 지점) 으로 그려지는데, 로그 잔차는 정규분포가
    아니다. 가운데가 뾰족하고 꼬리가 두꺼워서 같은 표준편차라도 실제 80% 범위는 더 좁다.
    sd 를 정확히 맞춰도 구간이 10% 쯤 넓게 나온다.

    그래서 **관측된 10~90 분위를 그대로 재고**, 그것을 되돌려 주는 '실효 sd' 를 돌려준다.
    이렇게 하면 구간 계산식(제곱합으로 시점 오차와 합치는 부분)은 그대로 두면서 모델
    오차 부분만 실측에 맞출 수 있다.
    """
    frame = frame.sort_values(S.CONTRACT_DATE, kind="stable").reset_index(drop=True)
    last_sd = 0.0
    print("\n예측구간 보정 (out-of-fold 로그 잔차)")
    for k, (train_idx, valid_idx) in enumerate(expanding_window_splits(frame, n_splits), 1):
        fold = PriceRegressionModel(
            name,
            location_features=location,
            relative_to_market=market is not None,
            market_index=market,
            random_state=seed,
        ).fit(frame.iloc[train_idx])
        holdout = frame.iloc[valid_idx]
        pred = np.clip(fold.predict(holdout), 1.0, None)
        true = holdout[S.REGRESSION_TARGET].to_numpy("float64")
        residual = np.log(true) - np.log(pred)
        q10, q90 = np.quantile(residual, [0.1, 0.9])
        effective = float((q90 - q10) / (2 * BAND_Z))
        print(
            f"  fold {k}: 학습 {len(train_idx):7,}건 / 검증 {len(valid_idx):6,}건  "
            f"sd {np.std(residual):.4f}  10~90분위 ±{(q90 - q10) / 2:.4f}  실효sd {effective:.4f}"
        )
        last_sd = effective
    print(f"  -> 마지막 fold 채택: 실효 sd {last_sd:.4f}")
    return last_sd


def _date_range(part: pd.DataFrame) -> list[str]:
    dates = part[S.CONTRACT_DATE]
    return [dates.min().date().isoformat(), dates.max().date().isoformat()]


if __name__ == "__main__":
    main()
