#!/usr/bin/env python3
"""단지·평형 조회표(models/complex_level.json)만 다시 만든다. 재학습은 하지 않는다.

왜 따로 있는가
--------------
조회표는 저장할 때 (단지, 평형) 마다 **마지막 한 줄**만 담았다. 그래서 과거 날짜를
물어보면 거래 이후에 측정된 수준이 붙고 prev_level_gap 이 음수가 됐다 — 학습에서는
항상 양수(1~61)였던 값이다. 월별 이력까지 담도록 고쳤으므로(LEVEL_FORMAT 2),
기존 파일은 다시 만들어야 한다.

모델은 건드리지 않는다. 시장지수는 저장된 회귀 모델 안의 것을 그대로 쓰므로
조회표와 모델이 어긋날 일이 없다.

    python scripts/rebuild_complex_level.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from apartment_ml import schemas as S
from apartment_ml.models.complex_level import ComplexLevel
from apartment_ml.models.regression import PriceRegressionModel

DEFAULT_DATA = Path("data/processed/training_dataset.csv")
DEFAULT_MODEL = Path("models/price_regression.joblib")
DEFAULT_OUT = Path("models/complex_level.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    if not args.data.exists():
        print(f"데이터셋이 없습니다: {args.data}")
        return 1

    model = PriceRegressionModel.load(args.model)
    market = model.market_
    if market is None:
        print("저장된 모델에 시장지수가 없습니다 (상대가격으로 학습한 모델이 필요합니다).")
        return 1

    df = pd.read_csv(args.data, encoding="utf-8-sig", low_memory=False)
    df[S.CONTRACT_DATE] = pd.to_datetime(df[S.CONTRACT_DATE])
    print(f"거래 {len(df):,}건, 시장지수 ~ {market.last_month_}")

    level = ComplexLevel.build(df, market)
    path = level.save(args.out)
    size_mb = path.stat().st_size / 1024 / 1024

    months = level._monthly["ym"]
    print(f"\n{path}  ({size_mb:.1f}MB)")
    print(f"  묶음 {level.n_groups:,}개 / 월별 기록 {len(level._monthly):,}줄")
    print(f"  관측 기간 {months.min()} ~ {months.max()}")

    # 되읽어서 과거 조회가 되는지 확인한다
    back = ComplexLevel.load(path)
    sample = level._monthly.iloc[len(level._monthly) // 2]
    cid, area = str(sample["complex_id"]), float(sample["area"])
    for m in ("2021-06", "2023-06", "2026-09", "2027-06"):
        hit = back.as_of(cid, area, pd.Period(m, freq="M")) or back.latest(cid, area)
        gap = (pd.Period(m, freq="M") - pd.Period(hit["month"], freq="M")).n if hit else None
        print(f"  {cid} {area}㎡ @ {m} -> 참조 {hit['month'] if hit else '없음'} (gap {gap})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
