#!/usr/bin/env bash
# Log GPU usage to a CSV file every INTERVAL seconds, in a tmux session that keeps running after logout.
#
#   training/gpu_monitor.sh            start (does nothing if already running), 60 s interval
#   training/gpu_monitor.sh 30         start with a 30 s interval
#   training/gpu_monitor.sh stop       stop it
#
# Output: bert_checkpoints/gpu_usage.csv (appended; a new header line marks each restart of the monitor)
# Columns: timestamp, GPU util %, memory-controller util %, memory used / total MiB, temperature C,
#          power draw / limit W, SM clock MHz, throttle reasons (bitmask; 0x0 = none)
set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="gpu_monitor"
OUT="$REPO/bert_checkpoints/gpu_usage.csv"
FIELDS="timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm,clocks_throttle_reasons.active"

if [[ "$1" == "stop" ]]; then
    tmux kill-session -t "$SESSION" 2>/dev/null && echo "stopped" || echo "not running"
    exit 0
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "already running (tmux session '$SESSION'), logging to $OUT"
    exit 0
fi

INTERVAL="${1:-60}"
mkdir -p "$(dirname "$OUT")"
tmux new-session -d -s "$SESSION" "nvidia-smi --query-gpu=$FIELDS --format=csv -l $INTERVAL >> '$OUT'"
echo "logging GPU usage every ${INTERVAL}s to $OUT (tmux session '$SESSION')"
