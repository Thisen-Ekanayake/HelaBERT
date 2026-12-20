#!/bin/bash
# Resume the dual pooling experiment queue on the lab server after a reboot or a crash.
#
#   resume.sh              (re)start run_queue.py if it is not running and a job in ACTIVE_QUEUES is pending
#   resume.sh --install    add the two cron lines below to this user's crontab (other entries are kept)
#   resume.sh --uninstall  remove them again
#   resume.sh --status     show the queue, the GPU and the last events
#
# Cron runs it at boot and every 5 minutes:
#   @reboot sleep 120; /mnt/data-new/helabert_dual_pooling/resume.sh   # helabert_dual_pooling
#   */5 * * * * /mnt/data-new/helabert_dual_pooling/resume.sh           # helabert_dual_pooling
# It does nothing while the HDD is not mounted, while STOP exists, while the GPU is not visible (a late driver after a
# boot), while a queue runs, or while a runner left by a killed queue is still going. The queue then goes on where it
# stopped: finished jobs are skipped and an interrupted job keeps its finished runs (run_sinhala_glue.py --resume).
# Every start is logged in logs/resume.log.
DP=/mnt/data-new/helabert_dual_pooling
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
        pgrep -u "$(id -u)" -af "^[^ ]*python[^ ]* (run_queue|eval/run_sinhala_glue)\.py" | cut -c1-200 || echo "no queue or runner running"
        [ -e "$DP/STOP" ] && echo "STOP file present"
        echo "active queues: $(grep -v '^\s*#' "$DP/ACTIVE_QUEUES" 2>/dev/null | tr '\n' ' ')"
        nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
        tail -5 "$DP/logs/queue_events.log"; tail -3 "$DP/logs/resume.log" 2>/dev/null; exit 0 ;;
    "") ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
esac

mountpoint -q /mnt/data-new || exit 0
[ -f "$DP/env.sh" ] && [ -s "$DP/ACTIVE_QUEUES" ] || exit 0
[ -e "$DP/STOP" ] && exit 0
exec 9>/dev/shm/helabert_dp_resume.lock
flock -n 9 || exit 0                                               # another resume.sh is running
pgrep -u "$(id -u)" -f "^[^ ]*python[^ ]* run_queue\.py" >/dev/null && exit 0           # the queue is running
pgrep -u "$(id -u)" -f "^[^ ]*python[^ ]* eval/run_sinhala_glue\.py" >/dev/null && exit 0   # a runner left by a killed queue
nvidia-smi -L >/dev/null 2>&1 || exit 0                            # GPU not visible yet
source "$DP/env.sh"
cd "$DP" || exit 0
venv/bin/python run_queue.py --pending 2>/dev/null || exit 0       # nothing pending
echo "[$(date '+%F %T')] queue not running and jobs pending: starting run_queue.py (up since $(uptime -s))" \
    >> logs/resume.log
setsid nohup venv/bin/python run_queue.py >> logs/queue_runner.out 2>&1 < /dev/null &
