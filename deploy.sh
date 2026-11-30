#!/usr/bin/env bash
#
# 리눅스에서 API 와 UI 를 한 포트로 띄운다. 창을 닫아도 서버는 계속 돈다.
#
#   ./deploy.sh           서버 시작. 이미 떠 있으면 내리고 다시 시작한다
#   ./deploy.sh stop      서버 종료
#   ./deploy.sh status    지금 떠 있는지 확인
#   ./deploy.sh logs      로그 따라가기 (Ctrl+C 로 빠져나와도 서버는 그대로)
#
# 접속:  http://<서버주소>:8010      (API 문서: /docs, 상태: /health)
#
# 환경변수
#   HOST=127.0.0.1   바인딩 주소. 기본값 0.0.0.0 (외부 접속 허용)
#   SKIP_INSTALL=1   의존성 설치 건너뛰기. 두 번째 실행부터 쓰면 빠르다
#   RELOAD=1         코드 변경 시 자동 재시작 (개발용)
#   FOREGROUND=1     창에 붙여서 실행 (Ctrl+C 로 종료). 로그를 바로 볼 때

set -Eeuo pipefail

PORT=8010                      # 고정
HOST="${HOST:-0.0.0.0}"

cd "$(dirname "$(readlink -f "$0")")"
ROOT="$PWD"
VENV="$ROOT/.venv"
RUN_DIR="$ROOT/.run"
PID_FILE="$RUN_DIR/server.pid"
LOG_FILE="$RUN_DIR/server.log"

# ---------------------------------------------------------------- 서버 찾기

# 떠 있는 서버의 PID. 없으면 빈 문자열.
#
# PID 파일을 먼저 보고, 없거나 죽어 있으면 포트를 붙들고 있는 프로세스를 찾는다.
# 파일이 지워졌거나 예전 방식으로 띄운 서버가 남아 있을 수 있어서다. 그걸 놓치면
# 다시 띄울 때 "address already in use" 로 죽는다.
server_pid() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "$pid"
      return 0
    fi
  fi

  local found=""
  if command -v ss >/dev/null 2>&1; then
    found="$(ss -lptnH "sport = :$PORT" 2>/dev/null |
      grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2 || true)"
  fi
  if [[ -z "$found" ]] && command -v lsof >/dev/null 2>&1; then
    found="$(lsof -ti "tcp:$PORT" -sTCP:LISTEN 2>/dev/null | head -1 || true)"
  fi
  if [[ -z "$found" ]] && command -v fuser >/dev/null 2>&1; then
    found="$(fuser -n tcp "$PORT" 2>/dev/null | tr -s ' ' '\n' | head -1 || true)"
  fi
  [[ -n "$found" ]] && echo "$found"
}

# 돌고 있는 서버를 내린다. 없으면 조용히 지나간다.
stop_server() {
  local pid
  pid="$(server_pid || true)"
  if [[ -z "$pid" ]]; then
    rm -f "$PID_FILE"
    return 0
  fi

  echo "      기존 서버 종료 (PID $pid)"
  # setsid 로 띄웠으면 PID 가 곧 프로세스 그룹 ID 다. 그룹째 내려야 RELOAD=1 로
  # 띄웠을 때 갈라져 나온 자식까지 같이 정리된다. 그룹이 아니면 개별로 보낸다.
  kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true

  local waited=0
  while kill -0 "$pid" 2>/dev/null && ((waited < 100)); do
    sleep 0.1
    ((waited += 1))
  done

  if kill -0 "$pid" 2>/dev/null; then
    echo "      10초 안에 안 내려가서 강제 종료"
    kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    sleep 0.5
  fi
  rm -f "$PID_FILE"
}

# ---------------------------------------------------------------- 보조 명령

case "${1:-start}" in
start) ;;
stop)
  if [[ -z "$(server_pid || true)" ]]; then
    echo "실행 중인 서버가 없습니다."
    exit 0
  fi
  stop_server
  echo "서버를 종료했습니다."
  exit 0
  ;;
status)
  pid="$(server_pid || true)"
  if [[ -n "$pid" ]]; then
    echo "실행 중 (PID $pid)  http://127.0.0.1:$PORT"
    exit 0
  fi
  echo "실행 중이 아닙니다."
  exit 1
  ;;
logs)
  [[ -f "$LOG_FILE" ]] || {
    echo "로그가 없습니다: $LOG_FILE" >&2
    exit 1
  }
  exec tail -n 100 -f "$LOG_FILE"
  ;;
*)
  echo "사용법: $0 [start|stop|status|logs]" >&2
  exit 2
  ;;
esac

# ---------------------------------------------------------------- Python 찾기

find_python() {
  local candidate
  for candidate in python3.13 python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1 &&
      "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' \
        >/dev/null 2>&1; then
      command -v "$candidate"
      return 0
    fi
  done
  return 1
}

# ---------------------------------------------------------------- 1. 가상환경

if [[ -x "$VENV/bin/python" ]]; then
  echo "[1/5] 가상환경 확인: $VENV"
else
  if ! PYTHON="$(find_python)"; then
    echo "오류: Python 3.11 이상을 찾을 수 없습니다." >&2
    echo "      예) sudo apt install python3.11 python3.11-venv" >&2
    exit 1
  fi
  echo "[1/5] 가상환경 생성: $VENV  ($("$PYTHON" -V))"
  "$PYTHON" -m venv "$VENV"
fi

PY="$VENV/bin/python"

# ---------------------------------------------------------------- 2. 기존 서버

echo "[2/5] 기존 서버 확인"
stop_server

# ---------------------------------------------------------------- 3. 캐시 정리

# 파이썬은 .pyc 를 소스 변경 시각으로 판단해 다시 만든다. git 으로 파일을 되돌리면
# 시각이 과거로 갈 수 있어서, 고친 코드 대신 옛 .pyc 가 그대로 실행되는 일이 있다.
# 배포는 자주 하는 일이 아니니 매번 지우고 간다. 브라우저 캐시는 서버가
# Cache-Control: no-cache 로 막는다 (api/serve.py).
echo "[3/5] 캐시 정리"
find "$ROOT/src" "$ROOT/scripts" "$ROOT/tests" \
  -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
rm -rf "$ROOT/.pytest_cache" "$ROOT/.ruff_cache" "$ROOT/.mypy_cache"

# ---------------------------------------------------------------- 4. 의존성

if [[ "${SKIP_INSTALL:-0}" == "1" ]]; then
  echo "[4/5] 의존성 설치 건너뜀 (SKIP_INSTALL=1)"
else
  echo "[4/5] 의존성 설치 중"
  "$PY" -m pip install --upgrade pip --quiet
  "$PY" -m pip install -e "$ROOT" --quiet
fi

# ---------------------------------------------------------------- 5. 서버 시작

# UI 와 API 가 같은 출처이므로 CORS 설정은 필요하지 않다.
export APARTMENT_ML_UI_DIR="$ROOT/ui"
export APARTMENT_ML_CONFIG="${APARTMENT_ML_CONFIG:-$ROOT/configs/settings.yaml}"

echo "[5/5] 모델 파일 확인"
# 경로는 configs/settings.yaml 의 models.* 와 같아야 한다.
for model in models/price_regression.joblib models/complex_directory.json \
  models/complex_level.json models/anomaly_model.joblib; do
  if [[ -f "$ROOT/$model" ]]; then
    echo "      $model — 있음"
  else
    echo "      $model — 없음 (해당 기능은 503 MODEL_NOT_READY)"
  fi
done
echo

UVICORN_ARGS=(--host "$HOST" --port "$PORT" --log-level info)
if [[ "${RELOAD:-0}" == "1" ]]; then
  UVICORN_ARGS+=(--reload)
fi

print_urls() {
  echo "      http://127.0.0.1:$PORT"
  if command -v hostname >/dev/null 2>&1; then
    for ip in $(hostname -I 2>/dev/null || true); do
      echo "      http://$ip:$PORT"
    done
  fi
}

if [[ "${FOREGROUND:-0}" == "1" ]]; then
  print_urls
  echo "      종료: Ctrl+C"
  echo
  exec "$PY" -m uvicorn apartment_ml.api.serve:app "${UVICORN_ARGS[@]}"
fi

mkdir -p "$RUN_DIR"
# setsid 로 터미널에서 떼어 낸다. 창을 닫을 때 오는 SIGHUP 이 전달되지 않고,
# 자기 프로세스 그룹을 가져서 나중에 그룹째 내릴 수 있다. setsid 가 없는 환경이
# 있을 수 있어 nohup 으로 떨어뜨린다.
if command -v setsid >/dev/null 2>&1; then
  setsid "$PY" -m uvicorn apartment_ml.api.serve:app "${UVICORN_ARGS[@]}" \
    </dev/null >>"$LOG_FILE" 2>&1 &
else
  nohup "$PY" -m uvicorn apartment_ml.api.serve:app "${UVICORN_ARGS[@]}" \
    </dev/null >>"$LOG_FILE" 2>&1 &
fi
SERVER_PID=$!
echo "$SERVER_PID" >"$PID_FILE"
disown "$SERVER_PID" 2>/dev/null || true

# 모델을 올리는 데 시간이 걸린다. /health 가 답할 때까지 기다렸다가 결과를 알린다.
# 바로 끝내 버리면 창을 닫은 뒤에 죽어도 알 길이 없다.
echo -n "      서버 기동 중"
ready=0
for _ in $(seq 1 120); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    break
  fi
  if "$PY" - "$PORT" <<'PYEOF' 2>/dev/null
import sys, urllib.request
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=1) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PYEOF
  then
    ready=1
    break
  fi
  echo -n "."
  sleep 0.5
done
echo

if [[ "$ready" != "1" ]]; then
  echo
  echo "오류: 서버가 올라오지 않았습니다. 마지막 로그:" >&2
  tail -n 20 "$LOG_FILE" >&2
  rm -f "$PID_FILE"
  exit 1
fi

echo "      올라왔습니다 (PID $SERVER_PID). 이 창을 닫아도 계속 돕니다."
echo
print_urls
echo
echo "      종료: ./deploy.sh stop"
echo "      로그: ./deploy.sh logs      ($LOG_FILE)"
