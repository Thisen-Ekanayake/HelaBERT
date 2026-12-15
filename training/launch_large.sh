#!/usr/bin/env bash
# Start the full 20-epoch BERT-large run once the LR sweep (training/lr_sweep.sh) has finished, with the sweep's best LR.
#
#   training/launch_large.sh           launch the watcher in tmux session "launch_large"
#   training/launch_large.sh --boot    same, for the @reboot cron job (waits for the GPU first)
#   training/launch_large.sh --inner   run in the foreground
#
# Safe to call any time:
# - LR already chosen (bert_checkpoints/helabert_large/lr exists): hands over to `run.sh large`, which starts the full
#   run or resumes it from its newest intact checkpoint (and does nothing if it is running or finished).
# - Otherwise waits for the sweep. If the sweep isn't running and isn't complete (e.g. after a reboot), it restarts
#   lr_sweep.sh, which skips finished LRs (at most 2 restarts). Then it picks the LR with the lowest final val loss
#   (finite only) among the finished sweep runs, writes it to helabert_large/lr, and starts `run.sh large`.
# Install for reboots:
#   (crontab -l 2>/dev/null; echo "@reboot $HOME/HelaBERT/training/launch_large.sh --boot") | crontab -
# Log: bert_checkpoints/launch_large.log
set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT="$REPO/training/launch_large.sh"
SWEEP="$REPO/bert_checkpoints/large_lr_sweep"
OUT="$REPO/bert_checkpoints/helabert_large"
SESSION="launch_large"
LOG="$REPO/bert_checkpoints/launch_large.log"
eval "$(grep '^LRS=' "$REPO/training/lr_sweep.sh")"  # the sweep's LR list

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
sweep_running() { pgrep -u "$(id -u)" -f "[l]r_sweep.sh --inner" >/dev/null; }
sweep_complete() {
    for lr in "${LRS[@]}"; do [[ -f "$SWEEP/lr_$lr/final/eval_results.json" ]] || return 1; done
}

if [[ "$1" != "--inner" ]]; then
    if [[ -s "$OUT/lr" ]]; then
        exec bash "$REPO/training/run.sh" ${1:+"$1"} large
    fi
    if [[ "$1" == "--boot" ]]; then
        for _ in $(seq 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 5; done
    fi
    if pgrep -u "$(id -u)" -f "[l]aunch_large.sh --inner" >/dev/null; then
        log "watcher already running, nothing to do"; exit 0
    fi
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    tmux new-session -d -s "$SESSION" -c "$REPO" "bash '$SCRIPT' --inner; exec bash"
    log "watcher launched in tmux session '$SESSION'"
    exit 0
fi

cd "$REPO"
log "waiting for the LR sweep (${LRS[*]})"
restarts=0
while ! sweep_complete || sweep_running; do
    if ! sweep_running; then
        if (( restarts >= 2 )); then
            log "sweep still incomplete after $restarts restarts, picking among the finished LRs"; break
        fi
        restarts=$((restarts + 1))
        log "sweep not running and incomplete, (re)starting lr_sweep.sh (restart $restarts)"
        tmux kill-session -t lr_sweep 2>/dev/null || true
        TMUX= bash training/lr_sweep.sh
        sleep 60
    fi
    sleep 300
done

best="$(.venv/bin/python - "$SWEEP" "${LRS[@]}" 2>>"$LOG" <<'EOF'
import json, math, sys
sweep, lrs = sys.argv[1], sys.argv[2:]
res = {}
for lr in lrs:
    try:
        v = json.load(open(f"{sweep}/lr_{lr}/final/eval_results.json"))["val"]["val_loss"]
    except (FileNotFoundError, KeyError, ValueError):
        print(f"lr {lr}: no result", file=sys.stderr)
        continue
    print(f"lr {lr}: final val loss {v:.4f}", file=sys.stderr)
    if math.isfinite(v):
        res[lr] = v
if not res:
    sys.exit("no finished sweep run with a finite val loss")
print(min(res, key=res.get))
EOF
)" || { log "could not pick an LR, full run NOT started (see above)"; exit 1; }

mkdir -p "$OUT"
echo "$best" > "$OUT/lr"
log "chosen LR: $best (lowest final val loss), starting the full run"
TMUX= bash training/run.sh large
