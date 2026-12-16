# API 계약

- 구현: `src/apartment_ml/api/main.py`, 스키마: `src/apartment_ml/api/schemas.py`
- 실행 중에는 OpenAPI 문서를 `http://127.0.0.1:8000/docs`(Swagger)와 `/openapi.json`에서 확인할 수 있습니다.
- 모든 금액은 **원(KRW)**, 금리는 **%** 단위입니다. 날짜는 `YYYY-MM-DD` 형식입니다.

## 공통: 거래 조건 `ApartmentFeatures`
```json
{
  "district": "강남구",
  "dong": "대치동",
  "complex_id": "11680-218",
  "contract_date": "2024-05-20",
  "area_m2": 84.9,
  "floor": 12,
  "built_year": 2008,
  "base_rate": 3.5,
  "regulation": {"speculation_overheated": true, "adjustment_target": true, "land_permit": false}
}
```
| 필드 | 필수 | 제약 |
|---|---|---|
| district | ✅ | 서울 25개 자치구 |
| dong | - | 법정동. 60자 이하 |
| complex_id | - | 단지 일련번호. `GET /locations/{자치구}` 에서 받은 값 |
| is_direct_deal | - | 직거래면 true, 중개거래면 false. 모르면 생략 |
| contract_date | ✅ | 2006-01-01 ~ 오늘+1년. 그보다 먼 미래는 `/forecast/price` |
| area_m2 | ✅ | 10 ~ 400 |
| floor | ✅ | -5 ~ 100 |
| built_year | - | 1950 ~ 2030 |
| base_rate | - | **보내지 마세요.** 생략하면 서버가 계약일 시점 값으로 채웁니다 (아래) |
| regulation | - | **보내지 마세요.** 생략하면 서버가 자치구+계약일로 채웁니다 (아래) |

### `complex_id` 는 형식상 선택이지만 사실상 필수입니다

단지를 보내지 않으면 모델이 **자치구 수준**으로만 추정합니다. 같은 모델로 test 구간을
재면 이렇게 차이가 납니다.

| 보낸 입력 | 평균오차(MAE) | R² |
|---|---|---|
| 자치구 + 동 + 단지 | 1.08억 | 0.952 |
| 자치구만 | 4.16억 | 0.499 |

R² 0.499 는 '자치구+평형 중앙값 조회'(0.605)보다도 낮습니다. 즉 단지를 안 보내면
모델을 쓰는 의미가 없습니다. 실제 호출로 보면 대치동 은마 84.4㎡ 12층이
**단지 지정 36.23억 / 단지 없음 24.72억** 입니다.

`dong` 만 보내고 `complex_id` 를 빼면 서버가 `dong` 도 **버립니다.** 동만 있는 조합은
학습 때 본 적이 없어 오차가 오히려 더 커지기 때문입니다 (4.16억 → 5.03억).

정의되지 않은 필드는 거부됩니다 (`extra="forbid"`). 예를 들어 `/predict/price`에 `price_krw`를 넣으면 422가 반환됩니다.

## 오류 형식
```json
{"detail": {"code": "MODEL_NOT_READY", "message": "가격 예측 모델이 아직 학습/배포되지 않았습니다."}}
```
| HTTP | code | 의미 |
|---|---|---|
| 422 | `VALIDATION_ERROR` | 요청 스키마 검증 실패 (`detail.issues`에 location/message/type 제공) |
| 500 | `INTERNAL_ERROR` | 모델 예측 또는 서버 처리 실패 |
| 422 | `SCENARIO_NOT_SUPPORTED` | 금리를 입력 변수로 쓰지 않는 모델 등, 시나리오 계산 불가 |
| 503 | `MODEL_NOT_READY` | 모델이 학습·배포되지 않음. **가짜 예측값은 반환하지 않음** |

---

## `GET /locations/{district}`
단지 선택용 참조 데이터입니다. 자치구를 고를 때 **한 번만** 호출해서 동·단지 드롭다운을
둘 다 채우면 됩니다 (강남구 기준 동 14개, 단지 563개, 약 100KB).

- 응답 200:
```json
{
  "district": "강남구",
  "dongs": ["개포동", "논현동", "대치동", "..."],
  "complexes": [
    {"complex_id": "11680-218", "apartment_name": "은마", "dong": "대치동",
     "n_deals": 310, "built_year": 1979}
  ]
}
```
- `complexes` 는 동 → 단지명 순으로 정렬돼 있습니다. `n_deals` 는 학습 데이터에서의
  거래 수로, 많을수록 그 단지의 추정이 안정적입니다. 화면 목록을 이걸로 정렬해 봤더니
  순서에 규칙이 없어 찾을 수가 없었습니다 — 사용자는 자기 단지 이름을 알고 들어오므로
  이름 순이 맞습니다. 신뢰도 표시로는 쓸 수 있습니다.
- 목록에는 **모델이 학습한 단지만** 들어갑니다. 모르는 단지를 고르게 해도 추정이
  좋아지지 않으므로, 고를 수 있는 것과 모델이 아는 것을 일치시켰습니다.
- `built_year` 는 단지마다 고정이라 **단지를 고르면 화면에서 자동으로 채우면 됩니다.**
  일부 단지는 null 입니다. 면적·층은 같은 단지 안에서도 집마다 달라 여기 없습니다.
- 404 `DISTRICT_NOT_FOUND`: 서울 25개 자치구가 아닌 값
- 503 `MODEL_NOT_READY`: 단지 목록 파일이 없을 때 (이 엔드포인트만 503이고 예측은 동작)

## `GET /complexes/search?q=은마`

자치구를 고르지 않고 **이름만으로** 서울 전체에서 단지를 찾습니다. `q` 는 1~40자,
`limit` 은 1~50(기본 20)입니다. 응답의 `items[]` 에 `district`·`dong`·`complex_id`·
`apartment_name`·`n_deals` 가 옵니다.

자치구를 먼저 골라야만 단지를 찾을 수 있으면 "은마가 몇 구인지" 를 먼저 알아야 합니다.
이름은 아는데 구를 모르는 쪽이 흔해서 이 길을 둡니다. 같은 이름의 다른 단지가 511개라
줄마다 자치구·동을 함께 보내고, 이름이 질의로 시작하는 것과 거래가 많은 것을 앞에
둡니다.

## `GET /transactions/recent`

최근 실거래 목록. 화면에서 훑어보고 수상한 건을 골라내는 용도입니다.

| 쿼리 | 기본값 | 설명 |
|---|---|---|
| `district` | 없음 | 자치구. 없으면 서울 전체 |
| `dong` | 없음 | 법정동 |
| `suspicious` | `all` | `all` / `only`(걸린 건만) / `exclude`(걸린 건 빼고) |
| `limit` | 50 | 1~200 |
| `offset` | 0 | 다음 쪽 |

응답의 `items[]` 한 건에 실거래가(`price_krw`), 모델 기준가(`reference_price_krw`),
격차(`gap`), 직거래 여부, 규칙 판정(`is_suspicious`)이 함께 옵니다. `total` 은 조건에
맞는 전체 건수라 "299건 중 50건" 을 적을 수 있습니다.

`complex_id` 와 `area_m2` 를 그대로 `POST /forecast/price` 에 넣을 수 있습니다. 화면은
한 건을 누르면 그렇게 넘어갑니다.

### 이 엔드포인트는 모델을 돌리지 않습니다

기준가는 `scripts/build_recent.py` 가 추출할 때 미리 계산해 `data/recent/transactions.csv`
에 넣어 둔 값입니다. 7천 건을 요청마다 다시 예측하면 응답이 느리고, 기동할 때 한꺼번에
돌리면 서버가 뜨는 데 그만큼 걸립니다.

**대가가 있습니다 — 모델을 다시 학습하면 그 스크립트도 다시 돌려야 합니다.** 안 그러면
이 목록의 판정과 `POST /predict/price` 의 답이 서로 어긋납니다.

### 마지막 달은 덜 차 있습니다

실거래 신고 기한이 계약일로부터 30일이라 가장 최근 달은 아직 다 안 들어와 있습니다.
건수가 적은 것은 거래가 준 것이 아닙니다. 서버가 감지하면 `data_note` 에 한 줄 담아
보내므로 화면은 그대로 띄우면 됩니다.

파일이 없으면 이 엔드포인트만 503 이고 나머지 기능은 그대로 동작합니다.

## `GET /defaults?on=YYYY-MM-DD`

화면이 처음 열릴 때 채워 넣을 값들입니다. 숫자를 화면에 박아 두면 데이터를 갱신해도
화면만 옛날 값으로 남기 때문에 서버가 내려줍니다.

- 응답 200:
```json
{
  "contract_date": "2026-11-30",
  "base_rate": 3.0,
  "base_rate_from": "2026-08-01",
  "base_rate_observed": [0.5, 3.5],
  "market_index_last_month": "2026-09",
  "scenario": {"base_rate_before": 3.0, "base_rate_after": 2.75}
}
```
- `contract_date` 는 **언제나 오늘**입니다. `on` 을 줘도 바뀌지 않습니다.
- `on` 을 주면 `base_rate` 가 그 날짜 기준이 됩니다. 사용자가 계약일을 바꿨을 때
  '그때 금리는 얼마였는지' 를 보여주는 용도입니다. 이력보다 이른 날짜는 `null` 입니다.
- `scenario` 는 `on` 과 무관하게 **지금 금리에서 0.25%p 내린** 비교입니다.
- `base_rate_observed` 밖의 금리는 모델이 경계값과 같은 답을 냅니다.
- `market_index_last_month` 이후의 계약일은 전부 그 달의 시세 수준으로 계산됩니다.
  오늘 날짜가 기본값이라 보통 해당되므로, 화면에 그 사실을 띄우는 게 좋습니다.

### 기준금리는 보내지 않습니다

규제와 같습니다. 계약일만 있으면 정해지는 값이라 네 예측 엔드포인트 모두 `base_rate`
가 비어 있으면 `configs/base_rate_history.csv` 에서 채웁니다. 보내면 보낸 값이
우선합니다.

비워 두는 것보다 **틀리게 넣는 쪽이 더 나쁩니다.** 2023년 6월 계약을 보면서 오늘
금리를 적으면 학습 때 본 적 없는 조합이 모델에 들어갑니다.

## `GET /regulation/{district}?on=YYYY-MM-DD`

투기과열지구·조정대상지역·토지거래허가구역은 **고시로 정해진 사실**입니다. 자치구와
날짜가 정해지면 답이 하나뿐이라 사용자가 고를 값이 아니고, 모르면 '미지정'을 고르던
기존 입력칸은 실제로 규제가 걸려 있던 거래를 규제 없음으로 보내고 있었습니다.

- 예측 요청에서 `regulation` 을 **생략하면 서버가 같은 이력으로 채웁니다.** 네 예측
  엔드포인트 모두 그렇습니다. 보내면 보낸 값이 우선합니다(지정한 항목만).
- 이 엔드포인트는 **화면 표시용**입니다. 같은 값을 미리 보여주려고 둔 것이지,
  받아서 다시 보낼 필요는 없습니다.
- `on` 을 생략하면 오늘 기준입니다.

- 응답 200:
```json
{
  "district": "강남구",
  "on": "2023-06-01",
  "speculation_overheated": true,
  "adjustment_target": true,
  "land_permit": true,
  "note": "자치구 단위 판정입니다. ..."
}
```
- 자치구 단위 판정입니다. 동·단지 단위로 지정된 구역도 그 자치구 전체로 적용됩니다.
- 404 `DISTRICT_NOT_FOUND` / 503 `MODEL_NOT_READY`(규제 이력 파일 없음)

### 금리 시나리오는 화면에서 빠졌습니다 (엔드포인트는 유지)

`POST /scenario/interest-rate` 는 **화면에서 호출하지 않습니다.** 금리별 경로가 시세
전망의 `rate_lines` 로 합쳐졌기 때문입니다. 엔드포인트는 분석·보고서용으로 남겨 둡니다
— 전망은 0.5%p 간격인데 이쪽은 0.25%p 간격이라 계단이 생기는 지점을 더 정확히
보여 줍니다.

### 금리 시나리오는 곡선을 같이 줍니다

`POST /scenario/interest-rate` 응답에 `curve`(관측 범위 전체의 예측가격),
`observed_range`, `extrapolated` 가 들어 있습니다. **두 값의 차이만 보여주면 안 됩니다.**

모델의 금리 반응은 매끄러운 관계가 아니라 분기 몇 개가 만든 **계단**입니다. 대치동
은마로 재면 0.5~2.5% 가 거의 평평하다가 2.5% → 2.75% 한 구간에서 10.6% 떨어지고 그
뒤로 다시 평평합니다. 그리고 학습 데이터의 기준금리가 0.5~3.5% 열두 값뿐이라
**그 밖은 모델이 구분하지 못합니다** — 5% 를 넣어도 3.5% 와 소수점까지 같은 답입니다.

- `extrapolated: true` 면 요청한 금리가 관측 범위 밖입니다. 숫자는 경계값과 같으므로
  화면에 그 사실을 반드시 띄우세요.
- 큰 계단이 있으면 `warnings` 에 **어느 구간에서 몇 % 움직이는지** 들어갑니다.
- `curve` 를 그래프로 그리면 위 두 가지가 한눈에 보입니다.

금리 변수는 가격 정확도에 기여하지 않습니다(값을 섞어도 MAE 변화 0.006억 미만).
이 비교는 학습 데이터에서 그 금리대에 함께 나타난 특징을 반영한 것이지 금리의
인과효과가 아닙니다.

## `POST /forecast/price`
향후 N개월 예상 거래가격. 요청은 `/predict/price` 와 같고 `months` (1~24, 기본 12) 만
더 받습니다.

- 응답 200:
```json
{
  "base_month": "2026-09",
  "model_name": "gradient_boosting",
  "points": [
    {"month": "2026-10", "horizon": 1,
     "predicted_price_krw": 3544075000, "low_krw": 2901600000, "high_krw": 4328900000}
  ],
  "rate_lines": [
    {"base_rate": 0.5, "is_current": false, "prices_krw": [4005000000, "..."]},
    {"base_rate": 3.0, "is_current": true,  "prices_krw": [3584000000, "..."]}
  ],
  "warnings": ["12개월 뒤 구간은 ±21% 입니다. 이 가운데 ±16%p 는 ..."]
}
```
- `base_month` 는 예측의 출발이 되는 마지막 실거래 집계월입니다. `points` 는 그 다음
  달부터 `months` 개입니다.
- `rate_lines` 는 기준금리를 0.5~3.5% 로 유지했을 때의 경로 7개입니다.
  `prices_krw` 는 `points` 와 같은 순서·길이입니다. 구간은 현재 금리 선에만 있으므로
  (`points` 의 `low_krw`/`high_krw`) 나머지는 가는 선으로 깔고 `is_current` 를 굵게
  그리세요. 범위를 0.5~3.5% 로 둔 이유는 학습이 본 범위 밖은 모델이 경계값과 같은 답을
  내서 거짓 선이 되기 때문입니다.
- **금리 선 사이의 기울기 차이는 가정값입니다.** 금리가 시장 상승 속도를 설명하는지
  검정했으나 유의하지 않아(R² 0.019, p 0.337) 보수적인 값을 가정했습니다
  (`forecast.RATE_GROWTH_PER_PP`). 모델 추정이 아니므로 숫자를 단정적으로 쓰지 마세요.
  자세한 근거는 [MODEL_PLAN](MODEL_PLAN.md) §5.
- `low_krw` ~ `high_krw` 는 **80% 구간**, `inner_low_krw` ~ `inner_high_krw` 는
  **50% 구간**입니다. 둘 다 지평이 길수록 넓어집니다. 화면은 50% 를 그립니다 —
  80% 는 21억짜리에 ±4억이 붙어서 폭만 보이고 선이 안 읽힙니다.
- **구간을 반드시 같이 보여주세요.** 12개월 뒤 구간이 ±21% 수준이라 가운뎃값만 보여주면
  틀린 인상을 줍니다. 구간의 대부분(±16%p)은 시점이 아니라 같은 조건에서도 거래마다
  가격이 다르기 때문이고, `warnings` 에 그 분해가 들어 있습니다. 지평이 길어져도
  ±18.7% → ±21.4% 로 조금만 넓어지는 것은 그래서입니다.
- 503 `MODEL_NOT_READY`: 가격 모델이 없거나, 지수가 24개월치가 안 될 때

### 이상거래 응답은 판정을 둘 준다

`POST /predict/anomaly` 는 **규칙 판정**과 **분류 모델 판정**을 같이 돌려줍니다.
규칙이 더 정확하므로 화면에는 규칙을 앞에 두세요.

| 판정 | Precision | Recall | F1 |
|---|---|---|---|
| **규칙** (아래 두 조건 중 하나) | 0.174 | 0.440 | **0.250** |
| 분류 모델 (decision_tree) | 0.091 | 0.151 | 0.113 |

test 구간에서 레이블이 있는 28,980건 기준입니다. 기준가격은 가격 회귀 모델의 예측값입니다.

규칙은 두 줄입니다. 둘 다 걸리면 `strong`, 하나만 걸리면 `suspect`, 아니면 `normal`.

1. 거래가격이 기준가격보다 **20% 이상 벗어났다** (싼 쪽·비싼 쪽 모두)
2. **직거래**다 (`is_direct_deal: true`)

둘 다 걸린 건은 **10건 중 6건이 실제 이상거래**였습니다 (Precision 0.604).

```json
{
  "rule_level": "strong",
  "rule_label": "강한 의심",
  "rule_reasons": ["기준가격보다 42% 쌉니다 (20% 이상이면 걸립니다).", "..."],
  "is_suspicious": false,
  "suspicion_score": 0.037,
  "reference_price_krw": 2604000000,
  "price_gap_pct": -42.4
}
```

`rule_reasons` 는 사람이 읽을 문장이므로 화면에 그대로 보여주면 됩니다. 규칙과 모델의
판정이 다르면 `warnings` 에 그 사실이 들어갑니다.

왜 모델이 지는지는 [MODEL_PLAN §2](MODEL_PLAN.md) 에 있습니다. 요약하면, 레이블이
`기준가 대비 ±20% 밖` 인데 분류 입력 13개에 기준가가 없습니다. 기준가를 주면 모델이
레이블 공식을 그대로 되계산하므로 일부러 뺀 것이고, 그래서 모델은 규칙을 복원하지
못합니다.

## `GET /health`
```json
{"status": "ok", "version": "0.1.0", "models": {"price": false, "anomaly": false}}
```

## `POST /predict/price`
- 요청: `ApartmentFeatures`
- 응답 200:
```json
{"predicted_price_krw": 2350000000, "model_name": "linear_regression", "warnings": []}
```
- `warnings`: 다음 경우에 채워집니다. UI 에 그대로 보여주면 됩니다.
  - `complex_id` 를 보내지 않았을 때 — 자치구 수준 추정이라는 안내
  - 보낸 `complex_id` 를 그 자치구 목록에서 찾지 못했을 때
  - 입력값이 학습 데이터 범위를 벗어났을 때(외삽)
- 503: 가격 모델이 없을 때

## `POST /predict/anomaly`
- 요청: `ApartmentFeatures` + `"price_krw": 2500000000` (실제 거래가격, 필수)
- 응답 200:
```json
{
  "is_suspicious": true,
  "suspicion_score": 0.82,
  "threshold": 0.5,
  "reference_price_krw": 2100000000,
  "price_gap_pct": 19.05,
  "model_name": "voting_decision_tree+random_forest+hist_gradient_boosting",
  "warnings": []
}
```
- `is_suspicious`는 *의심* 판정일 뿐, 위법 여부를 확정하는 값이 아닙니다.
- `reference_price_krw`(기준가격)는 가격 회귀 모델의 예상가격입니다. 가격 모델이 없으면 `null`이고 warning이 추가됩니다.
- 503: 분류 모델이 없거나 미학습인 경우입니다. 실제 모델이 배포되면 위 계약으로 판정합니다.

## `POST /scenario/interest-rate`
- 요청:
```json
{"features": { "...ApartmentFeatures..." }, "base_rate_before": 3.5, "base_rate_after": 2.5}
```
  `features.base_rate` 값은 무시됩니다. 금리를 뺀 나머지 조건은 그대로 고정됩니다.
- 응답 200:
```json
{
  "base_rate_before": 3.5,
  "base_rate_after": 2.5,
  "predicted_price_before_krw": 2300000000.0,
  "predicted_price_after_krw": 2350000000.0,
  "price_diff_krw": 50000000.0,
  "price_change_pct": 2.17,
  "model_name": "linear_regression",
  "warnings": [],
  "disclaimer": "모델 예측값의 조건별 비교 결과이며, 금리 변동이 실제 시장 가격에 미치는 인과효과를 의미하지 않습니다."
}
```
- `price_change_pct`: 기존 조건의 예측가격이 0이면 `null`
- 503: 가격 모델이 없을 때 / 422: 모델이 `base_rate`를 입력 변수로 쓰지 않을 때

## 모델 배포 방식
서버가 시작될 때 `configs/settings.yaml`의 `models.price_model_path`와 `models.anomaly_model_path` 파일이 있으면 해당 모델을 불러옵니다.
`models.complex_directory_path` (단지 목록 JSON) 도 함께 읽습니다. `scripts/train_price.py` 가 모델과 단지 목록을 같이 저장하므로 **두 파일을 같은 실행에서 나온 것으로 맞춰야** 합니다.
모델 파일은 `PriceRegressionModel.save()` / `AnomalyClassificationModel.save()`로 만듭니다 (joblib 형식, `format_version=1`).
joblib 파일은 신뢰할 수 있는 출처에서 받은 것만 사용해야 합니다.

## 변경 규칙
요청·응답 필드를 추가하거나 바꿀 때는 `api/schemas.py`, 이 문서, `tests/test_api.py`를 같은 PR에서 함께 수정합니다.
기존 필드를 삭제하거나 이름을 바꾸면 UI 담당자와 먼저 합의해야 합니다.
