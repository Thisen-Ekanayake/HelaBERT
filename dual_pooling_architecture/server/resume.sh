#!/bin/bash
# Resume the dual pooling experiment queues on the lab server after a reboot or a crash.
#
#   resume.sh              (re)start run_queue.py if it is not running and a job in ACTIVE_QUEUES is pending, and labq.sh (jobs of lab.py) if none runs and a job in v3/labq.txt is pending
#   resume.sh --install    add the two cron lines below to this user's crontab (other entries are kept)
#   resume.sh --uninstall  remove them again
#   resume.sh --status     show the queue, the GPU and the last events
#
# Cron runs it at boot and every 5 minutes:
#   @reboot sleep 120; /mnt/data-new/helabert_dual_pooling/resume.sh   # helabert_dual_pooling
#   */5 * * * * /mnt/data-new/helabert_dual_pooling/resume.sh           # helabert_dual_pooling
# It does nothing while the HDD is not mounted, while STOP (or v3/LABSTOP for the lab queue) exists, while the GPU is not
# visible (a late driver after a boot), while that queue runs, or while a runner left by a killed queue is still going. The
# queue then goes on where it stopped: finished jobs are skipped and an interrupted job keeps its finished runs
# (run_sinhala_glue.py --resume; lab.py always). Every start is logged in logs/resume.log.
# DP, MOUNT and LOCK can be set for a test (tests/check_labq.py).
DP=${DP:-/mnt/data-new/helabert_dual_pooling}; MOUNT=${MOUNT:-/mnt/data-new}; LOCK=${LOCK:-/dev/shm/helabert_dp_resume.lock}
SERVER=$DP/repo/dual_pooling_architecture/server
TAG="# helabert_dual_pooling"
SELF="$DP/resume.sh"

case "$1" in
    --install)
        current="$(crontab -l 2>/dev/null)"
        if grep -qF "$TAG" <<<"$current"; then echo "already installed:"; grep -F "$TAG" <<<"$current"; exit 0; fi
        { [ -n "$current" ] && printf '%s\n' "$current"
          echo "@reboot sleep 120; $SELF $TAG"
          echo "*/5 * * * * $SELF $TAG"; } | crontab -
        echo "installed:"; crontab -l | grep -F "$TAG"; exit 0 ;;
    --uninstall)
        crontab -l 2>/dev/null | grep -vF "$TAG" | crontab -
        echo "removed; crontab now:"; crontab -l; exit 0 ;;
    --status)
        pgrep -u "$(id -u)" -af "^[^ ]*python[^ ]* (run_queue|eval/run_sinhala_glue|[^ ]*/labq|[^ ]*/lab)\.py" | cut -c1-200 || echo "no queue or runner running"
        ls "$DP/STOP" "$DP/v3/LABSTOP" 2>/dev/null
        echo "active queues: $(grep -v '^\s*#' "$DP/ACTIVE_QUEUES" 2>/dev/null | tr '\n' ' ')"
        nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
        tail -3 "$DP/logs/queue_events.log"; tail -5 "$DP/v3/logs/labq.log"; tail -3 "$DP/logs/resume.log" 2>/dev/null; exit 0 ;;
    "") ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
esac

mountpoint -q "$MOUNT" || exit 0
[ -f "$DP/env.sh" ] || exit 0
exec 9>"$LOCK"
flock -n 9 || exit 0                                               # another resume.sh is running
timeout 60 nvidia-smi -L >/dev/null 2>&1 || exit 0                 # GPU not visible yet
source "$DP/env.sh"
cd "$DP" || exit 0
say() { echo "[$(date '+%F %T')] $1 (up since $(uptime -s))" >> logs/resume.log; }

harness_queue() {
    [ -s ACTIVE_QUEUES ] && [ ! -e STOP ] || return
    pgrep -u "$(id -u)" -f "^[^ ]*python[^ ]* run_queue\.py" >/dev/null && return                  # the queue is running
    pgrep -u "$(id -u)" -f "^[^ ]*python[^ ]* eval/run_sinhala_glue\.py" >/dev/null && return      # a runner left by a killed queue
    venv/bin/python run_queue.py --pending 2>/dev/null || return                                   # nothing pending
    say "queue not running and jobs pending: starting run_queue.py"
    setsid nohup venv/bin/python run_queue.py >> logs/queue_runner.out 2>&1 < /dev/null 9>&- &
}

lab_queue() {
    [ -s v3/labq.txt ] && [ -f "$SERVER/labq.sh" ] || return
    venv/bin/python "$SERVER/labq.py" --pending >/dev/null 2>&1 || return                          # it runs, is paused or has nothing to do
    say "lab queue not running and jobs pending: starting labq.sh"
    setsid nohup bash "$SERVER/labq.sh" --jobs 2 >> v3/logs/labq.out 2>&1 < /dev/null 9>&- &
}

harness_queue
lab_queue
exit 0
