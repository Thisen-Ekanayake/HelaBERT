#!/usr/bin/env bash
# Start or resume the HelaBERT pretraining run in a tmux session.
#
#   training/run.sh            start the run, or resume it from the newest complete checkpoint
#   training/run.sh --boot     same, but first wait for the GPU and the network (for the @reboot cron job)
#
# Safe to call any time: it does nothing if training is already running or the run has finished.
# Install it so training resumes after a server reboot:
#   (crontab -l 2>/dev/null; echo "@reboot $HOME/HelaBERT/training/run.sh --boot") | crontab -
#
# - Resumes from the newest checkpoint-N whose files all read back intact (CRC of the .pt files, every tensor of
#   model.safetensors, trainer_state.json). A checkpoint cut off by a crash is moved to $OUT/bad/ and the one before
#   it is used. (train.py also fsyncs each checkpoint after saving, so this should be rare.)
# - Keeps logging to the same wandb run: its id is kept in $OUT/wandb_run_id.
# - Re-uploads epoch checkpoints whose upload was cut off (left in $OUT/epoch_uploads/epoch-NN).
# - WANDB_API_KEY comes from ~/.bashrc.
# Logs: training -> bert_checkpoints/helabert_base_train.log, this script -> bert_checkpoints/run_sh.log
set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT="$REPO/training/run.sh"
OUT="$REPO/bert_checkpoints/helabert_base"
SESSION="helabert"
RCLONE="$HOME/bin/rclone"
UPLOAD="gdrive:HelaBERT/checkpoints"
TRAIN_ARGS=(--epochs 20 --epoch-upload "$UPLOAD" --rclone "$RCLONE" --output-dir "$OUT")
TRAIN_LOG="$REPO/bert_checkpoints/helabert_base_train.log"
RUN_LOG="$REPO/bert_checkpoints/run_sh.log"

mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $*" | tee -a "$RUN_LOG"; }

running() { pgrep -u "$(id -u)" -f "[t]raining/train.py" >/dev/null; }

# exits non-zero (with the reason on stderr) unless every file of checkpoint $1 reads back intact
valid_checkpoint() {
    "$REPO/.venv/bin/python" - "$1" <<'EOF'
import json, sys, zipfile
from safetensors import safe_open
c = sys.argv[1]
json.load(open(f"{c}/trainer_state.json"))
for f in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):  # torch zip files: testzip checks every CRC
    with zipfile.ZipFile(f"{c}/{f}") as z:
        if z.testzip() is not None:
            raise SystemExit(f"{f}: bad CRC")
with safe_open(f"{c}/model.safetensors", "pt") as s:
    for k in s.keys():
        s.get_tensor(k)
EOF
}

# ---- inside tmux: the actual run ----
if [[ "$1" == "--inner" ]]; then
    source "$HOME/.bashrc"  # WANDB_API_KEY, PATH
    cd "$REPO"

    # finish epoch uploads that the reboot cut off
    for d in "$OUT"/epoch_uploads/epoch-*/; do
        [[ -d "$d" ]] || continue
        name="$(basename "$d")"
        pgrep -u "$(id -u)" -f "[r]clone copy .*$name" >/dev/null && continue
        log "re-uploading leftover $name"
        setsid bash -c "'$RCLONE' copy '$d' '$UPLOAD/$name' --retries 5 --low-level-retries 20 --log-level INFO \
            --log-file '$OUT/epoch_uploads/upload.log' && rm -rf '$d'" </dev/null >/dev/null 2>&1 &
    done

    # newest checkpoint whose files all read back fine; broken ones (e.g. cut off by a crash) go to $OUT/bad/
    ckpt=""
    for c in $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -Vr || true); do
        if err="$(valid_checkpoint "$c" 2>&1)"; then
            ckpt="$c"; break
        fi
        mkdir -p "$OUT/bad"
        dest="$OUT/bad/$(basename "$c")-$(date +%Y%m%d-%H%M%S)"
        mv "$c" "$dest"
        log "$(basename "$c") is broken ($(echo "$err" | tail -1)), moved to $dest"
    done
    if [[ ! -f "$OUT/wandb_run_id" ]]; then
        .venv/bin/python -c "import wandb; print(wandb.util.generate_id())" > "$OUT/wandb_run_id"
    fi
    WANDB_RUN_ID="$(cat "$OUT/wandb_run_id")"
    export WANDB_RUN_ID WANDB_RESUME=allow
    if [[ -n "$ckpt" ]]; then
        log "resuming from $(basename "$ckpt") (wandb run $WANDB_RUN_ID)"
        resume=(--resume "$ckpt")
    else
        log "starting a new run (wandb run $WANDB_RUN_ID)"
        resume=()
    fi
    status=0
    .venv/bin/python training/train.py "${TRAIN_ARGS[@]}" "${resume[@]}" 2>&1 | tee -a "$TRAIN_LOG" || status=$?
    log "train.py exited with status $status"
    exit 0
fi

# ---- outside: checks, then launch in tmux ----
if [[ -f "$OUT/final/eval_results.json" ]]; then
    log "run already finished ($OUT/final), nothing to do"; exit 0
fi
if running; then
    log "train.py is already running, nothing to do"; exit 0
fi

if [[ "$1" == "--boot" ]]; then
    log "boot: waiting for GPU and network"
    for _ in $(seq 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 5; done
    for _ in $(seq 60); do "$RCLONE" lsf "${UPLOAD%%/*}" --max-depth 1 >/dev/null 2>&1 && break; sleep 10; done
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
    log "tmux session '$SESSION' exists but train.py isn't running; launching in a new window"
    tmux new-window -t "$SESSION" -c "$REPO" "bash '$SCRIPT' --inner; exec bash"
else
    tmux new-session -d -s "$SESSION" -c "$REPO" "bash '$SCRIPT' --inner; exec bash"
fi
log "launched in tmux session '$SESSION' (attach: tmux attach -t $SESSION)"
