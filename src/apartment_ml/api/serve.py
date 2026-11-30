"""API 와 정적 UI 를 한 포트에서 함께 제공하는 실행 전용 앱.

``deploy.sh`` 가 이 모듈을 띄운다::

    uvicorn apartment_ml.api.serve:app --host 0.0.0.0 --port 8010

개발 중에는 ``apartment_ml.api.main:app`` 과 ``python -m http.server`` 를 따로 띄워도 된다.

``main.app`` 에 라우트를 추가하지 않고 정적 파일 mount 만 뒤에 붙인다.
Starlette 는 등록 순서대로 경로를 찾으므로, 나중에 등록한 ``/`` mount 보다
``/health``, ``/predict/*``, ``/scenario/*``, ``/docs``, ``/openapi.json`` 이 먼저 매칭된다.
UI 와 API 가 같은 출처가 되므로 이 구성에서는 CORS 설정이 필요하지 않다.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from fastapi.staticfiles import StaticFiles
from starlette.responses import Response

from apartment_ml.api.main import app

__all__ = ["app", "UI_DIR", "RevalidatingStaticFiles"]

logger = logging.getLogger(__name__)


class RevalidatingStaticFiles(StaticFiles):
    """매번 서버에 물어보고 쓰게 하는 정적 파일.

    기본 ``StaticFiles`` 는 ``ETag`` 와 ``Last-Modified`` 만 보내고 ``Cache-Control``
    은 보내지 않는다. 그러면 브라우저가 알아서 '이 정도면 아직 괜찮겠지' 하고
    재사용한다 (휴리스틱 캐싱). 배포를 다시 해도 옛 ``app.js`` 가 그대로 돌아가는데,
    화면은 멀쩡해 보이고 동작만 예전 것이라 알아채기가 어렵다.

    ``no-cache`` 는 '쓰지 말라' 가 아니라 '쓰기 전에 물어보라' 다. 바뀐 게 없으면
    304 로 끝나서 느려지지도 않는다.
    """

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _resolve_ui_dir() -> Path:
    """UI 디렉터리 경로. ``APARTMENT_ML_UI_DIR`` 로 덮어쓸 수 있다."""
    override = os.environ.get("APARTMENT_ML_UI_DIR")
    if override:
        return Path(override).expanduser().resolve()
    # 이 파일: <저장소>/src/apartment_ml/api/serve.py  →  <저장소>/ui
    # editable 설치(`pip install -e .`)가 아니면 경로가 달라지므로 환경변수를 쓴다.
    return Path(__file__).resolve().parents[3] / "ui"


UI_DIR = _resolve_ui_dir()

if UI_DIR.is_dir():
    app.mount("/", RevalidatingStaticFiles(directory=UI_DIR, html=True), name="ui")
    logger.info("정적 UI 제공: %s", UI_DIR)
else:
    logger.warning(
        "UI 디렉터리가 없어 정적 파일을 제공하지 않습니다 (API 는 그대로 동작): %s", UI_DIR
    )
