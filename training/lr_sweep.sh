#!/usr/bin/env bash
# Short peak-LR sweep for the BERT-large config, one LR after another, in a tmux session.
#
#   training/lr_sweep.sh             launch in tmux session "lr_sweep" (attach: tmux attach -t lr_sweep)
#   training/lr_sweep.sh --inner     run in the foreground
#
# Each LR: 1,500 steps at batch 256 x 512 (8 x 32 accumulation), 25% warmup (375 steps) then linear decay,
# val loss on the first 2,000 val windows every 250 steps, no intermediate checkpoints, no test eval.
# LRs that already have final/eval_results.json are skipped, so calling it again continues the sweep.
# Output: bert_checkpoints/large_lr_sweep/lr_<LR>/ (+ lr_<LR>.log); wandb group "large_lr_sweep".
set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO/bert_checkpoints/large_lr_sweep"
SESSION="lr_sweep"
LRS=(5e-5 1e-4 2e-4)
STEPS=1500

if [[ "$1" != "--inner" ]]; then
    tmux new-session -d -s "$SESSION" -c "$REPO" "bash '$REPO/training/lr_sweep.sh' --inner; exec bash"
    echo "launched in tmux session '$SESSION'"
    exit 0
fi

source "$HOME/.bashrc"  # WANDB_API_KEY, PATH
cd "$REPO"
mkdir -p "$OUT"
export WANDB_RUN_GROUP=large_lr_sweep
for lr in "${LRS[@]}"; do
    dir="$OUT/lr_$lr"
    if [[ -f "$dir/final/eval_results.json" ]]; then
        echo "lr $lr already done, skipping"; continue
    fi
    echo "$(date '+%F %T') lr $lr: start"
    status=0
    .venv/bin/python training/train.py \
        --config configs/bert_large_config.json \
        --lr "$lr" --max-steps "$STEPS" --warmup-ratio 0.25 \
        --batch-size 8 --grad-accum 32 \
        --eval-steps 250 --eval-windows 2000 --save-steps 100000 --skip-test \
        --run-name "large_lr$lr" --output-dir "$dir" 2>&1 | tee "$OUT/lr_$lr.log" || status=$?
    echo "$(date '+%F %T') lr $lr: train.py exited with status $status"
done
echo "$(date '+%F %T') sweep finished"
