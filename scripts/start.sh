#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

FRONTEND_HOST="${FRONTEND_HOST:-0.0.0.0}"
FRONTEND_PORT="${FRONTEND_PORT:-3900}"
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-3901}"
INSIGHTTALK_AUTO_KILL="${INSIGHTTALK_AUTO_KILL:-1}"
INSIGHTTALK_FOREGROUND="${INSIGHTTALK_FOREGROUND:-0}"

for arg in "$@"; do
  case "$arg" in
    --foreground|-f)
      INSIGHTTALK_FOREGROUND=1
      ;;
    --help|-h)
      echo "Usage: $0 [--foreground]"
      echo
      echo "Default: start frontend/backend in the background and exit."
      echo "Use --foreground or INSIGHTTALK_FOREGROUND=1 to keep this script attached."
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

mkdir -p logs data/sessions

pids_for_port() {
  local port="$1"
  lsof -ti tcp:"$port" 2>/dev/null | sort -u || true
}

stop_pids() {
  local label="$1"
  local pids
  pids="$(printf "%s\n" "${@:2}" | awk 'NF' | sort -u)"
  if [[ -z "$pids" ]]; then
    return
  fi

  echo "Stopping ${label}: $pids"
  kill $pids >/dev/null 2>&1 || true

  for _ in {1..30}; do
    sleep 0.1
    local alive=""
    for pid in $pids; do
      if kill -0 "$pid" >/dev/null 2>&1; then
        alive="${alive}${pid}"$'\n'
      fi
    done
    [[ -z "$alive" ]] && return
    pids="$alive"
  done

  echo "Force stopping ${label}: $pids"
  kill -9 $pids >/dev/null 2>&1 || true
}

stop_port() {
  local port="$1"
  local pids
  pids="$(pids_for_port "$port")"
  if [[ -z "$pids" ]]; then
    echo "No existing process on port $port"
    return
  fi
  stop_pids "processes on port $port" $pids
}

pids_from_pidfile() {
  local file="$1"
  if [[ ! -f "$file" ]]; then
    return
  fi
  awk 'NF {print $1}' "$file" 2>/dev/null || true
}

pids_for_project_command() {
  local fragment="$1"
  ps -eo pid=,args= | while read -r pid args; do
    [[ -n "${pid:-}" ]] || continue
    [[ "$pid" != "$$" ]] || continue
    [[ "$args" == *"$fragment"* ]] || continue
    local cwd
    cwd="$(readlink "/proc/$pid/cwd" 2>/dev/null || true)"
    [[ "$cwd" == "$ROOT_DIR" ]] || continue
    printf "%s\n" "$pid"
  done | sort -u
}

stop_known_processes() {
  stop_pids "pidfile backend" $(pids_from_pidfile logs/backend.pid)
  stop_pids "pidfile frontend" $(pids_from_pidfile logs/frontend.pid)
  stop_port "$FRONTEND_PORT"
  stop_port "$BACKEND_PORT"
  stop_pids "project uvicorn app.main:app" $(pids_for_project_command "uvicorn app.main:app")
  stop_pids "project frontend_proxy.py" $(pids_for_project_command "scripts/frontend_proxy.py")
}

print_log_tail() {
  local label="$1"
  local file="$2"
  echo
  echo "----- ${label}: ${file} -----"
  if [[ -f "$file" ]]; then
    tail -n 80 "$file" || true
  else
    echo "Log file not found"
  fi
}

if [[ ! -x ".venv/bin/python" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv .venv
  else
    python3 -m venv .venv
  fi
fi

if ! .venv/bin/python -c "import fastapi, uvicorn, httpx, websockets, google.protobuf, lark_oapi" >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    uv --native-tls pip install --python .venv/bin/python -r requirements.txt -i "${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
  else
    .venv/bin/python -m pip install -r requirements.txt
  fi
fi

if [[ "$INSIGHTTALK_AUTO_KILL" != "0" && "$INSIGHTTALK_AUTO_KILL" != "false" ]]; then
  stop_known_processes
else
  echo "Skipping port cleanup because INSIGHTTALK_AUTO_KILL=$INSIGHTTALK_AUTO_KILL"
fi

: > logs/backend.log
: > logs/frontend.log

echo "Starting backend on http://${BACKEND_HOST}:${BACKEND_PORT}"
nohup ".venv/bin/uvicorn" app.main:app \
  --host "$BACKEND_HOST" \
  --port "$BACKEND_PORT" \
  > logs/backend.log 2>&1 < /dev/null &
BACKEND_PID=$!
echo "$BACKEND_PID" > logs/backend.pid

echo "Starting frontend on http://${FRONTEND_HOST}:${FRONTEND_PORT}"
nohup ".venv/bin/python" scripts/frontend_proxy.py \
  --host "$FRONTEND_HOST" \
  --port "$FRONTEND_PORT" \
  --backend "http://${BACKEND_HOST}:${BACKEND_PORT}" \
  > logs/frontend.log 2>&1 < /dev/null &
FRONTEND_PID=$!
echo "$FRONTEND_PID" > logs/frontend.pid

sleep 1
if ! kill -0 "$BACKEND_PID" >/dev/null 2>&1; then
  echo "Backend failed to start."
  print_log_tail "backend" "logs/backend.log"
  exit 1
fi

if ! kill -0 "$FRONTEND_PID" >/dev/null 2>&1; then
  echo "Frontend failed to start."
  print_log_tail "frontend" "logs/frontend.log"
  print_log_tail "backend" "logs/backend.log"
  exit 1
fi

echo
echo "InsightTalk is running:"
echo "  Frontend: http://${FRONTEND_HOST}:${FRONTEND_PORT}"
echo "  Backend:  http://${BACKEND_HOST}:${BACKEND_PORT}"
echo "  Logs:     logs/frontend.log, logs/backend.log"
echo "  PIDs:     backend=${BACKEND_PID}, frontend=${FRONTEND_PID}"
echo
echo "Stop:     ./scripts/stop.sh ${FRONTEND_PORT} ${BACKEND_PORT}"

if [[ "$INSIGHTTALK_FOREGROUND" != "1" && "$INSIGHTTALK_FOREGROUND" != "true" ]]; then
  disown "$BACKEND_PID" "$FRONTEND_PID" >/dev/null 2>&1 || true
  exit 0
fi

cleanup() {
  echo "Stopping InsightTalk..."
  kill "$FRONTEND_PID" "$BACKEND_PID" >/dev/null 2>&1 || true
  wait "$FRONTEND_PID" "$BACKEND_PID" >/dev/null 2>&1 || true
}
trap cleanup INT TERM EXIT

echo
echo "Foreground mode: press Ctrl+C to stop."

wait -n "$FRONTEND_PID" "$BACKEND_PID"
EXIT_CODE=$?
echo "One InsightTalk process exited with code $EXIT_CODE."
print_log_tail "frontend" "logs/frontend.log"
print_log_tail "backend" "logs/backend.log"
exit "$EXIT_CODE"
