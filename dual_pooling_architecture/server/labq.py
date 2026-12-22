#!/usr/bin/env python3
"""Runs lab.py jobs from $DP/v3/labq.txt, up to --jobs at a time, in file order; re-reads the file after every job.

A line is "<name> <lab.py arguments>"; the job writes v3/<name>.jsonl and v3/logs/<name>.log. lab.py skips runs its
output already holds, so after a crash or reboot the same command goes on where it stopped. Finished jobs (exit code 0)
are listed in v3/labq.done with a hash of the line; failed ones are retried once. touch v3/LABSTOP: start nothing new.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import time

DP = os.environ.get("DP", "/mnt/data-new/helabert_dual_pooling")
V3 = os.path.join(DP, "v3")
LAB = os.path.join(DP, "repo/dual_pooling_architecture/server/lab.py")


def say(msg):
    with open(os.path.join(V3, "logs/labq.log"), "a") as f:
        f.write(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg + "\n")


def key(line):
    return hashlib.md5(" ".join(line.split()).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--wait-for", default="", help="pids to wait for first (jobs started by hand), comma separated")
    a = ap.parse_args()
    for pid in filter(None, a.wait_for.split(",")):
        while os.path.exists(f"/proc/{pid}"):
            time.sleep(5)
    running, tries, idle = {}, {}, 0
    while True:
        done = {x.split()[0] for x in open(os.path.join(V3, "labq.done"))} if os.path.exists(
            os.path.join(V3, "labq.done")) else set()
        for k, (p, name) in list(running.items()):
            if p.poll() is not None:
                del running[k]
                say(f"{'done' if p.returncode == 0 else 'FAIL'} {name} (exit {p.returncode})")
                if p.returncode == 0:
                    with open(os.path.join(V3, "labq.done"), "a") as f:
                        f.write(f"{k} {name}\n")
        lines = [x.strip() for x in open(os.path.join(V3, "labq.txt")) if x.strip() and not x.startswith("#")]
        todo = [x for x in lines if key(x) not in done and key(x) not in running and tries.get(key(x), 0) < 2]
        stop = os.path.exists(os.path.join(V3, "LABSTOP"))
        while todo and len(running) < a.jobs and not stop:
            line = todo.pop(0)
            name, args = line.split(None, 1)
            k = key(line)
            tries[k] = tries.get(k, 0) + 1
            log = open(os.path.join(V3, f"logs/{name}.log"), "a")
            running[k] = (subprocess.Popen([sys.executable, LAB, "--out", os.path.join(V3, f"{name}.jsonl")]
                                           + args.split(), stdout=log, stderr=subprocess.STDOUT, cwd=DP), name)
            say(f"start {line}")
        idle = 0 if running or (todo and not stop) else idle + 1
        if idle > 360 or (stop and not running):                                    # an hour with nothing to do
            say("stopped" if stop else "queue empty for an hour, stopping")
            return
        time.sleep(10 if not running else 3)


if __name__ == "__main__":
    main()
