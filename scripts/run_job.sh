#!/usr/bin/env bash
# Run a long job detached: scripts/run_job.sh <job-name> <python args...>
# Log: logs/<job>_<UTC timestamp>.log, PID: logs/<job>.pid. Refuses to start a second copy.
set -u
cd "$(dirname "$0")/.."
job="$1"; shift
mkdir -p logs
pidfile="logs/${job}.pid"
if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
  echo "job '$job' is already running (pid $(cat "$pidfile")); not starting another" >&2
  exit 1
fi
py=".venv/bin/python"
[ -x "$py" ] || py=".venv/Scripts/python.exe"
log="logs/${job}_$(date -u +%Y%m%dT%H%M%SZ).log"
PYTHONUNBUFFERED=1 nohup "$py" "$@" > "$log" 2>&1 &
echo $! > "$pidfile"
echo "started $job pid $(cat "$pidfile") -> $log"
