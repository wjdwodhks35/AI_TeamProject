"""모델 공통 계약: 예외, Protocol, 저장/불러오기 형식."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import joblib
import numpy as np
import pandas as pd
import sklearn

ARTIFACT_FORMAT_VERSION = 1


class ModelNotReadyError(RuntimeError):
    """학습되지 않았거나 불러오지 못한 모델을 사용하려 할 때."""


class LabelsNotAvailableError(RuntimeError):
    """이상거래 정답 레이블이 확보되지 않아 학습할 수 없을 때."""


class TrainingDisabledError(RuntimeError):
    """설정상 학습이 비활성화되어 있을 때 (예: classification.training_enabled=false)."""


@runtime_checkable
class PricePredictor(Protocol):
    """가격 예측기 계약. API·금리 시나리오는 이 계약에만 의존한다."""

    name: str

    @property
    def is_fitted(self) -> bool: ...

    @property
    def feature_columns(self) -> list[str]: ...

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@runtime_checkable
class AnomalyDetector(Protocol):
    """이상거래 판정기 계약. ``predict_proba`` 는 (n,) 형태의 '이상(1)' 확률을 반환한다."""

    name: str

    @property
    def is_fitted(self) -> bool: ...

    @property
    def feature_columns(self) -> list[str]: ...

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def save_artifact(obj: Any, metadata: dict[str, Any], path: str | Path) -> Path:
    """모델 객체와 메타데이터를 joblib 파일 하나로 저장한다.

    파일 형식: ``{"format_version": int, "metadata": dict, "model": obj}``
    ※ joblib/pickle 파일은 신뢰할 수 있는 출처의 것만 불러올 것.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": ARTIFACT_FORMAT_VERSION,
        # pickle 은 저장할 때와 같은 scikit-learn 에서만 안전하게 열린다. 버전이
        # 다르면 조용히 다른 값을 낼 수 있으므로 무엇으로 만들었는지 남긴다.
        "metadata": {**metadata, "sklearn_version": sklearn.__version__},
        "model": obj,
    }
    # 압축하면 가격 회귀 모델이 23MB -> 11MB 가 된다. 로드 시간은 그대로다(0.1초).
    # git 에 올릴 수 있는 크기로 만드는 것이 목적이다.
    joblib.dump(payload, path, compress=3)
    return path


def load_artifact(path: str | Path) -> tuple[Any, dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise ModelNotReadyError(f"모델 파일이 없습니다: {path}")
    try:
        payload = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - 어떤 예외든 같은 안내가 필요하다
        raise ModelNotReadyError(_unpickle_hint(path, exc)) from exc
    if not isinstance(payload, dict) or payload.get("format_version") != ARTIFACT_FORMAT_VERSION:
        raise ModelNotReadyError(f"지원하지 않는 모델 파일 형식입니다: {path}")
    return payload["model"], payload["metadata"]


def _unpickle_hint(path: Path, exc: Exception) -> str:
    """피클이 깨질 때 무엇을 해야 하는지 알려 준다.

    scikit-learn 버전이 모델을 만든 환경과 다르면 결정트리 피클이 열리지 않는다.
    그때 올라오는 것은 ``__cinit__() takes exactly 4 positional arguments (3 given)``
    같은 Cython 오류라, 그것만 보고 버전 문제인 줄 알기 어렵다. 실제로 서버에서
    이상거래 모델만 안 열린 적이 있는데, 가격 모델은 그 클래스를 안 써서 멀쩡히
    열리는 바람에 더 헷갈렸다.
    """
    try:
        import sklearn

        installed = sklearn.__version__
    except Exception:  # noqa: BLE001 - 버전을 못 읽어도 안내는 해야 한다
        installed = "알 수 없음"
    return (
        f"모델 파일을 읽지 못했습니다: {path} ({exc}). "
        f"scikit-learn 버전이 모델을 만든 환경과 다를 때 이렇게 됩니다 "
        f"(지금 설치된 버전 {installed}). pyproject.toml 이 고정한 버전으로 "
        f"다시 설치하세요 — 가상환경을 지우고 다시 만들면 됩니다."
    )
