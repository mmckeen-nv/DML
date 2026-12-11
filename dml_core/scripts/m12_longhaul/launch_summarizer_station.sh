#!/usr/bin/env bash
# M12 metered summarizer station — systemd-free launcher for 192.168.50.133.
# Idempotent: refuses to double-start; logs and pidfile live in $BASE.
set -euo pipefail

BASE="${M12_STATION_BASE:-/home/test/dml-debug/m12-summarizer-v1}"
REPO="${M12_REPO:-/home/test/DML-m8-neutral-smoke}"
PY="${M12_PYTHON:-/home/test/dml-venv/bin/python}"
LISTEN="${M12_STATION_LISTEN:-0.0.0.0:8091}"
UPSTREAM="${M12_STATION_UPSTREAM:-http://127.0.0.1:8000/v1}"
PIDFILE="$BASE/station.pid"
LOG="$BASE/station.log"

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "station already running (pid $(cat "$PIDFILE"))"
  exit 0
fi

[[ -f "$BASE/config.json" ]] || { echo "MISSING: $BASE/config.json"; exit 1; }
[[ -f "$REPO/dml_core/scripts/m12_longhaul/summarizer_station.py" ]] \
  || { echo "MISSING: station module under $REPO"; exit 1; }

cd "$REPO/dml_core"
setsid nohup "$PY" scripts/m12_longhaul/summarizer_station.py \
  --config "$BASE/config.json" --listen "$LISTEN" --upstream "$UPSTREAM" \
  >>"$LOG" 2>&1 </dev/null &
echo $! >"$PIDFILE"

sleep 2
if kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "station up: pid $(cat "$PIDFILE") listen $LISTEN upstream $UPSTREAM log $LOG"
else
  echo "station FAILED to start; see $LOG"
  exit 1
fi
