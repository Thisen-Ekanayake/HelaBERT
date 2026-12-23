#!/usr/bin/env python3
"""Runs lab.py jobs from $DP/v3/labq.txt, up to --jobs at a time, in file order; re-reads the file after every job.

A line is "<name> <lab.py arguments>"; the job writes v3/<name>.jsonl and v3/logs/<name>.log. Two lines with the same
name never run at the same time (they would compute the same missing runs twice). lab.py skips runs its output already holds, so after a crash or reboot the same command goes on where it stopped. Finished jobs (exit code 0)
are listed in v3/labq.done with a hash of the line; failed ones are retried once. touch v3/LABSTOP: start nothing new.
A job starts only when the GPU has room for it beside the jobs of run_queue.py (the same gate and run_queue.LAB_MIB).
"""
import argparse
import fcntl
import hashlib
import os
import subprocess
import sys
import time

import run_queue

DP = os.environ.get("DP", "/mnt/data-new/helabert_dual_pooling")
V3 = os.path.join(DP, "v3")
LAB = os.path.join(DP, "repo/dual_pooling_architecture/server/lab.py")


def say(msg):
    with open(os.path.join(V3, "logs/labq.log"), "a") as f:
        f.write(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg + "\n")


class Adopted:
    """A job an earlier queue process started: watched by pid until it ends."""

    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        return None if os.path.exists(f"/proc/{self.pid}") else -1


def key(line):
    return hashlib.md5(" ".join(line.split()).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--adopt", default="", help="jobs already running, as name:pid,name:pid; they take up slots")
    a = ap.parse_args()
    ext = [x.split(":") for x in a.adopt.split(",") if x]
    running, tries, idle = {f"pid{pid}": (Adopted(pid), name) for name, pid in ext}, {}, 0
    while True:
        for k, (p, name) in list(running.items()):
            if p.poll() is not None:
                del running[k]
                say(f"adopted job {name} ended" if isinstance(p, Adopted) else
                    f"{'done' if p.returncode == 0 else 'FAIL'} {name} (exit {p.returncode})")
                if p.returncode == 0:
                    with open(os.path.join(V3, "labq.done"), "a") as f:
                        f.write(f"{k} {name}\n")
        done = {x.split()[0] for x in open(os.path.join(V3, "labq.done"))} if os.path.exists(
            os.path.join(V3, "labq.done")) else set()
        lines = [x.strip() for x in open(os.path.join(V3, "labq.txt")) if x.strip() and not x.startswith("#")]
        todo = [x for x in lines if key(x) not in done and key(x) not in running and tries.get(key(x), 0) < 2]
        stop = os.path.exists(os.path.join(V3, "LABSTOP"))
        while len(running) < a.jobs and not stop:
            line = next((x for x in todo if x.split()[0] not in {n for _, n in running.values()}), None)
            if line is None:
                break
            name, args = line.split(None, 1)
            words = args.split()
            need = run_queue.LAB_MIB.get(os.path.basename(words[words.index("--model") + 1].rstrip("/")), 5000)
            if "source" in args and "V3" in args:                                       # 19,000 rows to solve a head on
                need = max(need, 4600)
            gate = open(run_queue.GATE, "w")
            fcntl.flock(gate, fcntl.LOCK_EX)                                            # closed again when the job has started
            if run_queue.free_gpu_mib() - run_queue.promised_mib() < need:
                gate.close()
                time.sleep(20)
                break
            todo.remove(line)
            k = key(line)
            tries[k] = tries.get(k, 0) + 1
            log = open(os.path.join(V3, f"logs/{name}.log"), "a")
            running[k] = (subprocess.Popen([sys.executable, LAB, "--out", os.path.join(V3, f"{name}.jsonl")]
                                           + args.split(), stdout=log, stderr=subprocess.STDOUT, cwd=DP), name)
            gate.close()
            say(f"start {line}")
        idle = 0 if running or (todo and not stop) else idle + 1
        if idle > 360 or (stop and not running):                                    # an hour with nothing to do
            say("stopped" if stop else "queue empty for an hour, stopping")
            return
        time.sleep(10 if not running else 3)


if __name__ == "__main__":
    main()
