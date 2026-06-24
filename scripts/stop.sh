#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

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
    echo "No process listening on port $port"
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

stop_pids "pidfile backend" $(pids_from_pidfile logs/backend.pid)
stop_pids "pidfile frontend" $(pids_from_pidfile logs/frontend.pid)
stop_port "${1:-3900}"
stop_port "${2:-3901}"
stop_pids "project uvicorn app.main:app" $(pids_for_project_command "uvicorn app.main:app")
stop_pids "project frontend_proxy.py" $(pids_for_project_command "scripts/frontend_proxy.py")
