#!/usr/bin/env bash
# Start or resume the HelaBERT pretraining run in a tmux session.
#
#   training/run.sh            start the run, or resume it from the newest complete checkpoint
#   training/run.sh --boot     same, but first wait for the GPU and the network (for the @reboot cron job)
#   training/run.sh large      the same for the BERT-large run (configs/bert_large_config.json, peak LR read from
#                              bert_checkpoints/helabert_large/lr, which training/launch_large.sh writes after the
#                              LR sweep; does nothing until that file exists). Combine with --boot as needed.
#   training/run.sh small      the same for the BERT-small run (configs/bert_small_config.json, lr 1e-4, batch 32 x 8,
#                              --masked-head)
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
# Logs: training -> bert_checkpoints/helabert_<run>_train.log, this script -> bert_checkpoints/run_sh.log (base),
# run_sh_<run>.log (large, small)
set -eo pipefail

MODE=""
RUN="base"
for arg in "$@"; do
    case "$arg" in
        --boot|--inner) MODE="$arg" ;;
        base|large|small) RUN="$arg" ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT="$REPO/training/run.sh"
RCLONE="$HOME/bin/rclone"
OUT="$REPO/bert_checkpoints/helabert_$RUN"
TRAIN_LOG="$REPO/bert_checkpoints/helabert_${RUN}_train.log"
if [[ "$RUN" == "base" ]]; then
    SESSION="helabert"
    UPLOAD="gdrive:HelaBERT/checkpoints"
    RUN_LOG="$REPO/bert_checkpoints/run_sh.log"
    TRAIN_ARGS=()
elif [[ "$RUN" == "small" ]]; then
    SESSION="helabert_small"
    UPLOAD="gdrive:HelaBERT/checkpoints_small"
    RUN_LOG="$REPO/bert_checkpoints/run_sh_small.log"
    TRAIN_ARGS=(--config configs/bert_small_config.json --batch-size 32 --grad-accum 8 --masked-head
                --run-name helabert_small)
else
    SESSION="helabert_large"
    UPLOAD="gdrive:HelaBERT/checkpoints_large"
    RUN_LOG="$REPO/bert_checkpoints/run_sh_large.log"
    if [[ ! -s "$OUT/lr" ]]; then
        echo "$(date '+%F %T') no LR chosen yet ($OUT/lr missing), nothing to do" | tee -a "$RUN_LOG"; exit 0
    fi
    TRAIN_ARGS=(--config configs/bert_large_config.json --lr "$(cat "$OUT/lr")" --run-name helabert_large)
fi
TRAIN_ARGS+=(--epochs 20 --epoch-upload "$UPLOAD" --rclone "$RCLONE" --output-dir "$OUT")

mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $*" | tee -a "$RUN_LOG"; }

# only this run's train.py (the LR sweep and the other run have a different --output-dir)
running() { pgrep -u "$(id -u)" -f "[t]raining/train.py .*--output-dir $OUT( |$)" >/dev/null; }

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
if [[ "$MODE" == "--inner" ]]; then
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

if [[ "$MODE" == "--boot" ]]; then
    log "boot: waiting for GPU and network"
    for _ in $(seq 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 5; done
    for _ in $(seq 60); do "$RCLONE" lsf "${UPLOAD%%/*}" --max-depth 1 >/dev/null 2>&1 && break; sleep 10; done
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
    log "tmux session '$SESSION' exists but train.py isn't running; launching in a new window"
    tmux new-window -t "$SESSION" -c "$REPO" "bash '$SCRIPT' --inner $RUN; exec bash"
else
    tmux new-session -d -s "$SESSION" -c "$REPO" "bash '$SCRIPT' --inner $RUN; exec bash"
fi
log "launched in tmux session '$SESSION' (attach: tmux attach -t $SESSION)"
