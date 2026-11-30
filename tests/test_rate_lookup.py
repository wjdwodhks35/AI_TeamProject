"""기준금리 자동 입력. 계약일만 있으면 정해지는 값이라 사용자가 입력하지 않는다."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from apartment_ml.api.main import create_app
from apartment_ml.data.rate_lookup import RateLookup
from tests.fakes import FakeAnomalyModel, FakePriceModel


@pytest.fixture(scope="module")
def lookup() -> RateLookup:
    return RateLookup.load()


def test_lookup_holds_until_next_change(lookup):
    """금리는 다음 변경까지 유지된다. 이력보다 이른 날짜는 지어내지 않는다."""
    assert lookup.at(date(2023, 6, 15)) == 3.5  # 2023-01 인상 후 유지
    assert lookup.at(date(2025, 3, 10)) == 2.75
    assert lookup.at(date(2019, 1, 1)) is None


def test_lookup_extends_past_last_change(lookup):
    """마지막 변경 이후(오늘·미래)는 마지막 값을 쓴다."""
    assert lookup.at(date(2099, 1, 1)) == lookup.latest


@pytest.fixture
def client():
    app = create_app(FakePriceModel(), FakeAnomalyModel(), load_from_disk=False)
    app.state.rate_lookup = RateLookup.load()
    with TestClient(app) as c:
        yield c


def test_defaults_resolves_rate_for_a_date(client):
    body = client.get("/defaults", params={"on": "2023-06-01"}).json()
    assert body["base_rate"] == 3.5
    # 시나리오 출발점은 조회 날짜와 무관하게 '지금' 기준이어야 한다.
    assert body["scenario"]["base_rate_before"] == client.get("/defaults").json()["base_rate"]
