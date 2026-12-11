"""최근 실거래 둘러보기 표를 만든다 (``data/recent/transactions.csv``).

화면의 "최근 실거래" 탭이 읽는 파일이다. 한 줄이 실제로 체결된 거래 한 건이고,
모델이 본 기준가·격차·규칙 판정이 함께 들어 있다.

**기준가를 여기서 미리 계산해 넣는다.** 7천 건을 요청마다 다시 예측하면 응답이
느려지고, 서버가 뜰 때 한꺼번에 돌리면 기동이 그만큼 늦어진다. 대신 대가가 있다 —
**모델을 다시 학습하면 이 스크립트도 다시 돌려야 한다.** 안 그러면 목록의 판정과
``/predict/price`` 의 답이 서로 어긋난다.

덜 찬 달
--------
실거래 신고 기한은 계약일로부터 30일이다. 그래서 가장 최근 달은 아직 다 안 들어와
있고, 건수가 적은 것은 거래가 준 것이 아니라 신고가 안 된 것이다. 목록에 띄우는
것은 괜찮다 — 한 줄 한 줄은 전부 실제 거래다. 월별 시세 지수를 만들 때만 문제가
되므로 그쪽(``train_price.py``)에는 덜 찬 달을 넣지 않는다.

사용법
------
    python scripts/build_recent.py                 # 최근 3개월
    python scripts/build_recent.py --months 6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from apartment_ml import schemas as S  # noqa: E402
from apartment_ml.data.collect import (  # noqa: E402
    load_regulation_events,
    normalize_molit_api_frame,
    read_rate_series,
    to_national_regulation_state,
    to_regulation_history,
)
from apartment_ml.data.merge import (  # noqa: E402
    add_regulation_score,
    attach_base_rate,
    attach_base_rate_changes,
    attach_national_regulation,
    attach_rate_series,
    attach_regulation,
)
from apartment_ml.data.preprocess import (  # noqa: E402
    add_date_features,
    add_deal_features,
    add_peer_price,
    add_price_features,
    ensure_optional_columns,
    preprocess_transactions,
)
from apartment_ml.models.anomaly_rules import GAP_THRESHOLD  # noqa: E402
from apartment_ml.models.complex_level import ComplexLevel  # noqa: E402
from apartment_ml.models.regression import PriceRegressionModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TRAINING = ROOT / "data" / "processed" / "training_dataset.csv"
OUT = ROOT / "data" / "recent" / "transactions.csv"

KEEP = [
    S.CONTRACT_DATE,
    S.DISTRICT,
    S.DONG,
    "apartment_name",
    S.COMPLEX_ID,
    S.AREA_M2,
    S.FLOOR,
    S.PRICE_KRW,
    S.BUILT_YEAR,
    S.IS_DIRECT_DEAL,
    "reference_price_krw",
    "gap",
    "is_suspicious",
]


def _months_after(last: pd.Timestamp, months: int) -> pd.Timestamp:
    """표에 담을 첫 날. 마지막 거래가 있는 달의 1일에서 거슬러 센다."""
    return (last.normalize().replace(day=1) - pd.DateOffset(months=months - 1)).normalize()


def _new_months(existing_end: pd.Timestamp) -> pd.DataFrame:
    """학습 데이터가 끝난 뒤에 받은 달들을 원본에서 읽어 정제한다."""
    rows: list[dict] = []
    for path in sorted(RAW.glob("*/[0-9][0-9][0-9][0-9][0-9][0-9].json")):
        ym = path.stem
        if pd.Timestamp(f"{ym[:4]}-{ym[4:]}-01") <= existing_end.replace(day=1):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for item in payload.get("items", []):
            item = dict(item)
            item.setdefault("sggCd", payload["lawd_cd"])
            rows.append(item)
    if not rows:
        return pd.DataFrame()
    return preprocess_transactions(
        normalize_molit_api_frame(pd.DataFrame(rows)), invalid="drop"
    ).data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", type=int, default=3, help="표에 담을 개월 수")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    if not TRAINING.exists():
        print(f"학습 데이터가 없습니다: {TRAINING}", file=sys.stderr)
        print("scripts/build_dataset.py 를 먼저 돌리세요.", file=sys.stderr)
        return 1

    # [1] 학습 데이터 + 그 뒤에 받은 달 ------------------------------------
    hist = pd.read_csv(TRAINING, encoding="utf-8-sig", low_memory=False)
    hist[S.CONTRACT_DATE] = pd.to_datetime(hist[S.CONTRACT_DATE])
    end = hist[S.CONTRACT_DATE].max()
    new = _new_months(end)
    base = [c for c in (new.columns if len(new) else hist.columns)]
    frame = pd.concat([hist[[c for c in base if c in hist.columns]], new], ignore_index=True)
    frame[S.CONTRACT_DATE] = pd.to_datetime(frame[S.CONTRACT_DATE])
    print(
        f"[1] 학습분 {len(hist):,} (~{end.date()}) + 새로 받은 달 {len(new):,} = {len(frame):,}건"
    )

    # [2] 학습과 같은 파생 ---------------------------------------------------
    frame = add_date_features(ensure_optional_columns(frame))
    frame = add_price_features(frame)
    frame = add_deal_features(frame)
    frame = add_peer_price(frame)
    rates = read_rate_series(RAW / "금리")
    changes = pd.read_csv(RAW / "base_rate.csv", encoding="utf-8-sig")
    frame = attach_base_rate(frame, changes)
    frame = attach_base_rate_changes(frame, changes)
    frame = attach_rate_series(frame, rates)
    events = load_regulation_events()
    history = to_regulation_history(events)
    national = to_national_regulation_state(events)
    frame = attach_regulation(frame, history)
    frame = attach_national_regulation(frame, national)
    frame = add_regulation_score(frame, history=history, national_state=national)
    print(f"[2] 파생 완료 — 기준금리가 빈 거래 {int(frame[S.BASE_RATE].isna().sum()):,}건")

    # [3] 최근 N개월만 -------------------------------------------------------
    last = frame[S.CONTRACT_DATE].max()
    recent = frame[frame[S.CONTRACT_DATE] >= _months_after(last, args.months)]
    recent = recent.copy().reset_index(drop=True)
    by_month = recent.groupby(recent[S.CONTRACT_DATE].dt.to_period("M")).size()
    print(
        f"[3] 최근 {args.months}개월 {len(recent):,}건 — "
        + ", ".join(f"{m} {n:,}" for m, n in by_month.items())
    )

    # [4] 모델 기준가 --------------------------------------------------------
    model = PriceRegressionModel.load(ROOT / "models" / "price_regression.joblib")
    level = ComplexLevel.load(ROOT / "models" / "complex_level.json")
    feats = level.attach_for_serving(recent.copy())
    reference = model.predict(feats.drop(columns=[S.REGRESSION_TARGET], errors="ignore"))
    actual = recent[S.PRICE_KRW].to_numpy("float64")
    gap = (actual - reference) / reference
    direct = recent[S.IS_DIRECT_DEAL].fillna(0).astype(int).to_numpy()

    recent["reference_price_krw"] = np.round(reference).astype("int64")
    recent["gap"] = np.round(gap, 4)
    recent["is_suspicious"] = ((np.abs(gap) >= GAP_THRESHOLD) | (direct == 1)).astype(int)
    outside = int((np.abs(gap) >= GAP_THRESHOLD).sum())
    print(
        f"[4] 기준가 — ±{GAP_THRESHOLD:.0%} 밖 {outside:,}건 "
        f"(싼 {int((gap <= -GAP_THRESHOLD).sum()):,} / 비싼 {int((gap >= GAP_THRESHOLD).sum()):,}), "
        f"직거래 {int(direct.sum()):,}건, 의심 {int(recent['is_suspicious'].sum()):,}건"
    )

    # [5] 저장 ---------------------------------------------------------------
    out = recent[[c for c in KEEP if c in recent.columns]]
    out = out.sort_values(S.CONTRACT_DATE, ascending=False).reset_index(drop=True)
    out[S.CONTRACT_DATE] = out[S.CONTRACT_DATE].dt.strftime("%Y-%m-%d")
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False, encoding="utf-8")
    print(f"[5] 저장 {dest} — {len(out):,}행 {dest.stat().st_size / 1024:.0f}KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
