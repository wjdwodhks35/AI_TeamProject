import pytest
from fastapi.testclient import TestClient

from apartment_ml.api.main import create_app
from tests.fakes import FakeAnomalyModel, FakePriceModel

FEATURES = {
    "district": "강남구",
    "contract_date": "2024-05-20",
    "area_m2": 84.9,
    "floor": 12,
    "built_year": 2008,
    "base_rate": 3.5,
}


@pytest.fixture
def client():
    with TestClient(create_app(load_from_disk=False)) as c:
        yield c


@pytest.fixture
def ready_client():
    app = create_app(FakePriceModel(), FakeAnomalyModel(), load_from_disk=False)
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["models"] == {"price": False, "anomaly": False}


@pytest.mark.parametrize(
    "path,payload",
    [
        ("/predict/price", FEATURES),
        ("/predict/anomaly", {**FEATURES, "price_krw": 2_500_000_000}),
        (
            "/scenario/interest-rate",
            {"features": FEATURES, "base_rate_before": 3.5, "base_rate_after": 2.5},
        ),
    ],
)
def test_model_not_ready_returns_503(client, path, payload):
    r = client.post(path, json=payload)
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail["code"] == "MODEL_NOT_READY"
    assert "predicted_price_krw" not in r.json()  # 가짜 예측값 없음


@pytest.mark.parametrize(
    "payload",
    [
        {**FEATURES, "district": "부산진구"},
        {**FEATURES, "area_m2": -1},
        {**FEATURES, "contract_date": "2024-02-31"},
        {k: v for k, v in FEATURES.items() if k != "floor"},
        {**FEATURES, "price_krw": 1},  # 가격 예측 입력에 실거래가 포함 금지
    ],
)
def test_validation_error_422(client, payload):
    assert client.post("/predict/price", json=payload).status_code == 422


def test_openapi_lists_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/health", "/predict/price", "/predict/anomaly", "/scenario/interest-rate"):
        assert p in paths


def test_endpoints_with_injected_fake_models(ready_client):
    """API 배선 확인용 — 가짜 모델은 tests/ 에만 존재한다."""
    assert ready_client.get("/health").json()["models"] == {"price": True, "anomaly": True}
    r = ready_client.post("/predict/price", json=FEATURES)
    assert r.status_code == 200
    assert r.json()["model_name"].endswith("TEST_ONLY")

    r = ready_client.post("/predict/anomaly", json={**FEATURES, "price_krw": 900_000_000})
    assert r.status_code == 200
    body = r.json()
    assert body["is_suspicious"] is True and body["reference_price_krw"] is not None

    r = ready_client.post(
        "/scenario/interest-rate",
        json={"features": FEATURES, "base_rate_before": 3.5, "base_rate_after": 2.5},
    )
    assert r.status_code == 200
    assert r.json()["price_diff_krw"] == pytest.approx(10_000_000)


def test_validation_error_contract(client):
    response = client.post("/predict/price", json={**FEATURES, "district": "unknown"})
    detail = response.json()["detail"]
    assert detail["code"] == "VALIDATION_ERROR"
    assert detail["issues"][0]["location"] == ["body", "district"]
    assert response.headers["X-Request-ID"]
    assert (
        client.post(
            "/predict/price", content="{", headers={"Content-Type": "application/json"}
        ).json()["detail"]["code"]
        == "VALIDATION_ERROR"
    )


def test_cors(client):
    headers = {
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }
    response = client.options("/predict/price", headers=headers)
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == headers["Origin"]
    headers["Origin"] = "https://untrusted.example"
    assert (
        "access-control-allow-origin"
        not in client.options("/predict/price", headers=headers).headers
    )


@pytest.mark.parametrize("failure", [RuntimeError("private server detail"), float("nan")])
def test_prediction_failure_is_safe(failure):
    class BrokenModel(FakePriceModel):
        def predict(self, X):
            if isinstance(failure, Exception):
                raise failure
            return [failure]

    with TestClient(
        create_app(BrokenModel(), load_from_disk=False), raise_server_exceptions=False
    ) as client:
        response = client.post(
            "/predict/price", json=FEATURES, headers={"Origin": "http://localhost:5173"}
        )
        assert response.status_code == 500
        assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
        assert response.json()["detail"]["code"] == "INTERNAL_ERROR"
        assert "private server detail" not in response.text
        assert response.headers["X-Request-ID"]


def test_anomaly_requires_real_price(client):
    assert client.post("/predict/anomaly", json=FEATURES).status_code == 422


def test_anomaly_without_price_model():
    with TestClient(create_app(anomaly_model=FakeAnomalyModel(), load_from_disk=False)) as c:
        result = c.post("/predict/anomaly", json={**FEATURES, "price_krw": 900_000_000})
        assert result.status_code == 200
        assert result.json()["reference_price_krw"] is None
        assert result.json()["warnings"]


def test_unsupported_scenario():
    model = FakePriceModel()
    model.feature_columns = ["area_m2"]
    with TestClient(create_app(model, load_from_disk=False)) as c:
        response = c.post(
            "/scenario/interest-rate",
            json={"features": FEATURES, "base_rate_before": 3, "base_rate_after": 2},
        )
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "SCENARIO_NOT_SUPPORTED"


def test_broken_artifact_does_not_stop_server(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from apartment_ml.api import main

    broken = tmp_path / "broken.joblib"
    broken.write_bytes(b"not a joblib model")
    missing = tmp_path / "missing.joblib"
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: SimpleNamespace(
            price_model_path=broken,
            anomaly_model_path=missing,
            complex_directory_path=missing,
        ),
    )
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["models"] == {"price": False, "anomaly": False}
        assert client.post("/predict/price", json=FEATURES).status_code == 503
        # 단지 목록이 없어도 서버는 뜬다 (해당 엔드포인트만 503)
        assert client.get("/locations/강남구").status_code == 503


def test_model_not_ready_during_prediction():
    from apartment_ml.models.base import ModelNotReadyError

    class Unready(FakePriceModel):
        def predict(self, X):
            raise ModelNotReadyError("unavailable")

    with TestClient(create_app(Unready(), load_from_disk=False)) as client:
        assert client.post("/predict/price", json=FEATURES).status_code == 503


# -- 단지 선택 입력 --------------------------------------------------------------
# 단지를 못 받으면 위치 인코딩이 '처음 보는 단지'로 떨어져 자치구 수준 추정이 된다.
# 측정: MAE 1.41억 -> 4.18억, R2 0.935 -> 0.499 (기준선 0.603 보다도 낮다).
# 그래서 (1) 고를 목록을 내려주고 (2) 안 주면 경고한다.


def _directory():
    import pandas as pd

    from apartment_ml.models.complex_directory import ComplexDirectory

    return ComplexDirectory.build(
        pd.DataFrame(
            {
                "district": ["강남구", "강남구", "마포구"],
                "dong": ["대치동", "역삼동", "서교동"],
                "complex_id": ["11680-218", "11680-2", "11440-1"],
                "apartment_name": ["은마", "래미안", "메세나폴리스"],
            }
        )
    )


@pytest.fixture
def located_client():
    app = create_app(FakePriceModel(), load_from_disk=False, complex_directory=_directory())
    with TestClient(app) as c:
        yield c


def test_locations_lists_dongs_and_complexes(located_client):
    body = located_client.get("/locations/강남구").json()
    assert body["dongs"] == ["대치동", "역삼동"]
    assert [c["apartment_name"] for c in body["complexes"]] == ["은마", "래미안"]
    assert located_client.get("/locations/없는구").status_code == 404
    assert (
        located_client.get("/locations/강남구").json()["complexes"][0]["complex_id"] == "11680-218"
    )


def test_locations_503_without_directory(ready_client):
    r = ready_client.get("/locations/강남구")
    assert r.status_code == 503
    assert r.json()["detail"]["code"] == "MODEL_NOT_READY"


def test_price_warns_about_complex_input(located_client):
    def warnings(extra: dict) -> list[str]:
        r = located_client.post("/predict/price", json={**FEATURES, **extra})
        assert r.status_code == 200
        return r.json()["warnings"]

    assert any("complex_id" in w for w in warnings({}))
    assert any("찾지 못했습니다" in w for w in warnings({"complex_id": "99999-1"}))
    assert warnings({"dong": "대치동", "complex_id": "11680-218"}) == []


# -- 규칙 판정 ------------------------------------------------------------------
# 분류 모델의 레이블은 '기준가에서 벗어난 거래' 인데 분류 입력에 기준가가 없어 모델이
# 규칙을 복원하지 못한다. 기준가는 응답에 이미 있으므로 규칙을 같이 낸다.


def test_rule_verdict_levels():
    from apartment_ml.models.anomaly_rules import RuleLevel, rule_verdict

    assert rule_verdict(-30.0, True).level is RuleLevel.STRONG
    assert rule_verdict(-30.0, False).level is RuleLevel.SUSPECT
    assert rule_verdict(-5.0, True).level is RuleLevel.SUSPECT
    assert rule_verdict(-5.0, False).level is RuleLevel.NORMAL
    assert rule_verdict(None).level is RuleLevel.NORMAL  # 기준가 없으면 판정하지 않는다

    # 직거래 여부를 모르면 가격만 보고, 그 사실을 알려 준다
    unknown = rule_verdict(-5.0, None)
    assert unknown.level is RuleLevel.NORMAL
    assert any("직거래 여부" in r for r in unknown.reasons)


def test_rule_verdict_catches_expensive_side():
    """레이블이 direction=both 이므로 규칙도 비싼 쪽을 잡아야 한다.

    예전에는 ``gap <= -20%`` 만 봐서 터무니없이 비싼 거래가 '의심 아님' 으로 나왔다.
    """
    from apartment_ml.models.anomaly_rules import GAP_THRESHOLD, RuleLevel, rule_verdict

    assert GAP_THRESHOLD > 0  # 절댓값 기준이다

    assert rule_verdict(30.0, False).level is RuleLevel.SUSPECT
    assert rule_verdict(30.0, True).level is RuleLevel.STRONG
    assert rule_verdict(19.0, False).level is RuleLevel.NORMAL  # 경계 안쪽

    # 양쪽이 대칭이다
    for pct in (20.0, 25.0, 60.0):
        assert rule_verdict(pct, False).level is rule_verdict(-pct, False).level

    # 어느 쪽으로 벗어났는지 말해 준다
    assert any("비쌉니다" in r for r in rule_verdict(30.0, False).reasons)
    assert any("쌉니다" in r for r in rule_verdict(-30.0, False).reasons)


def test_anomaly_rejects_absurd_price(ready_client):
    """사람이 넣는 가격은 서울 실거래 범위(5,400만원~290억)에 여유를 둔 선에서 막는다."""
    from apartment_ml.schemas import MAX_QUERY_PRICE_KRW, MIN_QUERY_PRICE_KRW

    def status(price: int) -> int:
        return ready_client.post(
            "/predict/anomaly", json={**FEATURES, "price_krw": price}
        ).status_code

    assert status(1) == 422  # 1원
    assert status(MIN_QUERY_PRICE_KRW - 1) == 422
    assert status(10**12) == 422  # 1조원
    assert status(MAX_QUERY_PRICE_KRW + 1) == 422

    assert status(MIN_QUERY_PRICE_KRW) == 200
    assert status(MAX_QUERY_PRICE_KRW) == 200
    assert status(925_000_000) == 200  # 천만원 배수가 아닌 실제 가격도 받는다


def test_contract_date_bounds(ready_client):
    """면적·층·자치구는 막는데 날짜만 뚫려 있었다. 1900년이 200 으로 통과했다.

    하한은 2006(실거래가 공개)이 아니라 **시장지수가 시작하는 2021-02** 다.
    그 전 날짜는 지수를 못 찾아 전역 평균 상수로 조용히 떨어져서, 오류도 없이
    근거 없는 숫자가 나왔다 (2006-01-01 에 15억).
    """
    from datetime import date, timedelta

    from apartment_ml.schemas import MIN_QUERY_CONTRACT_DATE

    def status(value: str) -> int:
        return ready_client.post(
            "/predict/price", json={**FEATURES, "contract_date": value}
        ).status_code

    assert status("1900-01-01") == 422
    assert status("2006-01-01") == 422  # 자료는 있어도 시세 지수가 없다
    assert status((MIN_QUERY_CONTRACT_DATE - timedelta(days=1)).isoformat()) == 422
    assert status(MIN_QUERY_CONTRACT_DATE.isoformat()) == 200
    assert status((date.today() + timedelta(days=30)).isoformat()) == 200
    assert status("2099-01-01") == 422  # 1년 넘는 미래는 /forecast/price 로


def test_최근_실거래_표가_없으면_그_탭만_503(client):
    """표가 없어도 나머지 기능은 그대로 동작해야 한다.

    둘러보기는 곁가지다. 추출 파일이 빠졌다고 가격 예측까지 멈추면, 팀원이 모델만
    받고 데이터를 안 받았을 때 전부 못 쓰게 된다.
    """
    assert client.get("/transactions/recent").status_code == 503
    assert client.get("/health").status_code == 200


def test_최근_실거래_조회와_거르기(tmp_path):
    """자치구·의심 조건으로 거르고, 전체 건수는 페이지와 따로 센다."""
    import pandas as pd

    from apartment_ml.models.recent_transactions import RecentTransactions

    frame = pd.DataFrame(
        [
            ("2026-12-10", "강남구", 1_000_000_000, 900_000_000, 0.111, 0),
            ("2026-12-09", "강남구", 2_000_000_000, 1_000_000_000, 1.0, 1),
            ("2026-12-08", "노원구", 500_000_000, 500_000_000, 0.0, 0),
        ],
        columns=[
            "contract_date",
            "district",
            "price_krw",
            "reference_price_krw",
            "gap",
            "is_suspicious",
        ],
    )
    path = tmp_path / "recent.csv"
    frame.to_csv(path, index=False, encoding="utf-8")
    table = RecentTransactions.load(path)

    _, total = table.filter(district="강남구")
    assert total == 2
    items, total = table.filter(district="강남구", suspicious="only")
    assert total == 1 and items[0]["is_suspicious"] is True
    items, total = table.filter(district="강남구", suspicious="exclude")
    assert total == 1 and items[0]["is_suspicious"] is False
    # 한 페이지만 받아도 전체 건수는 조건에 맞는 수 그대로다
    items, total = table.filter(limit=1)
    assert len(items) == 1 and total == 3
