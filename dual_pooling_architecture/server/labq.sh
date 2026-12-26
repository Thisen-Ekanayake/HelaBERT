#!/bin/bash
# Starts the queue of lab.py jobs, and starts it again a minute after a crash; it ends when the queue is empty or v3/LABSTOP exists.
#   DP=/mnt/data-new/helabert_dual_pooling setsid nohup bash labq.sh --jobs 2 >> $DP/v3/logs/labq.out 2>&1 < /dev/null &
cd "${DP:?folder of the experiments}" || exit 1
[ -f env.sh ] && source env.sh
export DP; HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")"); PY=venv/bin/python; [ -x $PY ] || PY=python3
until "$PY" "$HERE/labq.py" "$@"; do date "+[%F %T] the queue program crashed, starting it again in a minute"; sleep "${WAIT:-60}"; done
