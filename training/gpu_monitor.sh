#!/usr/bin/env bash
# Log GPU usage, and which users/processes are on the GPU, every INTERVAL seconds, in a tmux session that keeps
# running after logout.
#
#   training/gpu_monitor.sh            start (does nothing if already running), 60 s interval
#   training/gpu_monitor.sh 30         start with a 30 s interval
#   training/gpu_monitor.sh stop       stop it
# Start on boot:  (crontab -l; echo "@reboot $HOME/HelaBERT/training/gpu_monitor.sh") | crontab -
#
# Output (appended) in bert_checkpoints/:
#   gpu_usage.csv      one row per sample: timestamp, GPU util %, memory-controller util %, memory used / total MiB,
#                      temperature C, power draw / limit W, SM clock MHz, throttle reasons (bitmask; 0x0 = none)
#   gpu_processes.csv  one row per compute process per sample: timestamp, pid, user, sm % (this process's share of
#                      GPU compute), mem % (memory bandwidth), GPU memory MiB, elapsed (process run time), command
set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT="$REPO/training/gpu_monitor.sh"
SESSION="gpu_monitor"
GPU_CSV="$REPO/bert_checkpoints/gpu_usage.csv"
PROC_CSV="$REPO/bert_checkpoints/gpu_processes.csv"
FIELDS="timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm,clocks_throttle_reasons.active"

# ---- inside tmux: the sampling loop ----
if [[ "$1" == "--inner" ]]; then
    INTERVAL="$2"
    [[ -s "$GPU_CSV" ]] || nvidia-smi --query-gpu="$FIELDS" --format=csv | head -1 > "$GPU_CSV"
    [[ -s "$PROC_CSV" ]] || echo "timestamp,pid,user,sm_pct,mem_pct,gpu_mem_mib,elapsed,command" > "$PROC_CSV"
    while true; do
        nvidia-smi --query-gpu="$FIELDS" --format=csv,noheader >> "$GPU_CSV" || true
        ts="$(date '+%Y/%m/%d %H:%M:%S')"
        # pmon columns: gpu pid type sm mem enc dec jpg ofa fb ccpm command; keep compute processes (C, C+G)
        nvidia-smi pmon -c 1 -s um 2>/dev/null | awk '!/^#/ && $3 ~ /C/ {print $2, $4, $5, $10}' |
        while read -r pid sm mem fb; do
            user="$(ps -o user= -p "$pid" 2>/dev/null || echo "?")"
            etime="$(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
            cmd="$(ps -o args= -p "$pid" 2>/dev/null | cut -c1-200 | tr ',"' ';'"'" || true)"
            echo "$ts,$pid,$user,$sm,$mem,$fb,$etime,\"$cmd\""
        done >> "$PROC_CSV" || true
        sleep $(( INTERVAL - $(date +%s) % INTERVAL ))  # stay on the interval grid
    done
fi

# ---- outside: start / stop ----
if [[ "$1" == "stop" ]]; then
    tmux kill-session -t "$SESSION" 2>/dev/null && echo "stopped" || echo "not running"
    exit 0
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "already running (tmux session '$SESSION'), logging to $GPU_CSV and $PROC_CSV"
    exit 0
fi

INTERVAL="${1:-60}"
mkdir -p "$(dirname "$GPU_CSV")"
tmux new-session -d -s "$SESSION" "bash '$SCRIPT' --inner $INTERVAL"
echo "logging every ${INTERVAL}s to $GPU_CSV and $PROC_CSV (tmux session '$SESSION')"
