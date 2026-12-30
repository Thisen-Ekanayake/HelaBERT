#!/usr/bin/env python3
"""Runs lab.py jobs from $DP/v3/labq.txt, up to --jobs at a time, in file order; re-reads the file after every job.

A line is "<name> <lab.py arguments>"; the job writes v3/<name>.jsonl and v3/logs/<name>.log. Two lines with the same
name never run at the same time (they would compute the same missing runs twice). lab.py skips runs its output already holds, so after a crash or reboot the same command goes on where it stopped. Finished jobs (exit code 0)
are listed in v3/labq.done with a hash of the line; failed ones are retried once. touch v3/LABSTOP: start nothing new.
A job starts only when the GPU has room for it beside the jobs of run_queue.py (the same gate, and run_queue.lab_need) and the
server has enough main memory left (run_queue.lab_ram_mib) and has had no trouble with it for some minutes (run_queue.settled). If the main memory fills up while jobs run (other people use the
server, too) and the machine only swaps for --patience seconds, nobody gets on: our jobs are stopped, which is no failure, and
start again --rest seconds later as soon as there is room. A stopped job loses the run it was at, nothing else. If Linux itself has to
end a program for lack of memory, it takes our job first; that is no failure either, unless it happens more than EARLY times in a row before the job has finished a run.
One queue program at a time. It can be stopped and started again while jobs run: it finds them by their --out and waits for
them; when such a job has ended, its line is called once more, which finds nothing to do or does what is missing.
Start it with labq.sh, which starts it again if it crashes. After a reboot resume.sh (cron, every 5 minutes) starts labq.sh if labq.py --pending says so (exit code 0: no queue
program runs and a job is left that has not failed four times). To pause the queue use LABSTOP; a killed queue program would come back.
"""
import argparse
import fcntl
import hashlib
import os
import signal
import subprocess
import sys
import time

import run_queue

DP = os.environ.get("DP", "/mnt/data-new/helabert_dual_pooling")
V3 = os.path.join(DP, "v3")
LAB = os.path.join(DP, "repo/dual_pooling_architecture/server/lab.py")
EARLY = 5                                                                               # a job that is ended this often in a row before its first run may be too large for the server itself


def say(msg):
    with open(os.path.join(V3, "logs/labq.log"), "a") as f:
        f.write(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg + "\n")


class Adopted:
    """A job an earlier queue process started: watched by pid until it ends."""

    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        return None if os.path.exists(f"/proc/{self.pid}") else -1

    def send_signal(self, number):
        try:
            os.kill(int(self.pid), number)
        except ProcessLookupError:                                                      # it has just ended
            pass


def first_to_go(pid):
    """If Linux has to end a program for lack of main memory: this one, not one of the other users (it normally takes the largest)."""
    try:
        with open(f"/proc/{pid}/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:                                                                     # it has just ended
        pass


def size(name):
    path = os.path.join(V3, f"{name}.jsonl")
    return os.path.getsize(path) if os.path.exists(path) else 0


def running_jobs():
    """{pid: name} of the jobs of this folder that run already: an earlier queue program started them."""
    jobs = {}
    for pid in run_queue.runners(run_queue.LAB):
        try:
            with open(f"/proc/{pid}/cmdline") as f:
                cmd = f.read().split("\0")
            out = cmd[cmd.index("--out") + 1]
        except (OSError, ValueError, IndexError):                                       # it has just ended
            continue
        if os.path.realpath(os.path.dirname(out)) == os.path.realpath(V3):
            jobs[pid] = os.path.basename(out).removesuffix(".jsonl")
    return jobs


def key(line):
    return hashlib.md5(" ".join(line.split()).encode()).hexdigest()[:12]


def finished():
    path = os.path.join(V3, "labq.done")
    return {x.split()[0] for x in open(path) if x.strip()} if os.path.exists(path) else set()


def jobs_in_file():
    return [x.strip() for x in open(os.path.join(V3, "labq.txt")) if x.strip() and not x.startswith("#")]


def pending():
    """Is there a job left for a new queue program? One that failed in both tries of two queue programs is not called again."""
    log = os.path.join(V3, "logs/labq.log")
    text = open(log).read() if os.path.exists(log) else ""
    return not os.path.exists(os.path.join(V3, "LABSTOP")) and any(key(x) not in finished() and text.count(f"] FAIL {x.split()[0]} (") < 4 for x in jobs_in_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--gap", type=float, default=180, help="seconds before a second job starts beside another, which has its memory by then")
    ap.add_argument("--patience", type=float, default=120, help="seconds that main memory may be full before our jobs are stopped")
    ap.add_argument("--rest", type=float, default=600, help="seconds before a job starts again after that")
    ap.add_argument("--pending", action="store_true", help="only tell whether a queue program is missing: exit code 0 if none runs and a job is left")
    a = ap.parse_args()
    only = open(os.path.join(V3, "labq.lock"), "w")                                     # its jobs do not inherit it
    try:
        fcntl.flock(only, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another queue program is running")
        sys.exit(1 if a.pending else 0)
    if a.pending:
        sys.exit(0 if pending() else 1)
    running, tries, idle, waits, last = {f"pid{pid}": (Adopted(pid), name) for pid, name in running_jobs().items()}, {}, 0, None, 0.0
    full, calm = None, 0.0                                                              # since when main memory is full, when jobs may start again
    halted, began, early = {}, {}, {}                                                   # {job stopped for that: when}, {job: size of its output file at its start}, {job: how often in a row Linux ended it before a run was finished}
    for p, name in running.values():
        first_to_go(p.pid)
        say(f"found running: {name} (pid {p.pid})")
    while True:
        for k, (p, name) in list(running.items()):
            if p.poll() is not None:
                del running[k]
                ours = halted.pop(k, None) is not None                                  # else by Linux, or a guard of the server, for lack of main memory
                killed = not ours and p.returncode in (-signal.SIGKILL, -signal.SIGTERM)
                if killed:
                    early[k] = 0 if size(name) > began.get(k, 0) else early.get(k, 0) + 1
                if ours or (killed and early[k] <= EARLY):
                    tries[k], calm = tries.get(k, 1) - 1, time.time() + a.rest
                    say(f"stopped {name}{'' if ours else ' by the system'}, main memory was full; it goes on when there is room")
                    continue
                say(f"adopted job {name} ended" if isinstance(p, Adopted) else
                    f"{'done' if p.returncode == 0 else 'FAIL'} {name} (exit {p.returncode})")
                if p.returncode == 0:
                    with open(os.path.join(V3, "labq.done"), "a") as f:
                        f.write(f"{k} {name}\n")
        full = (full or time.time()) if running and run_queue.thrashing() else None
        for k, (p, name) in running.items():
            if k not in halted and full and time.time() - full > a.patience:
                halted[k] = time.time()
                p.send_signal(signal.SIGTERM)
            elif k in halted and time.time() - halted[k] > 120:                         # it hangs
                p.send_signal(signal.SIGKILL)
        done = finished()
        todo = [x for x in jobs_in_file() if key(x) not in done and key(x) not in running and tries.get(key(x), 0) < 2]
        stop = os.path.exists(os.path.join(V3, "LABSTOP"))
        while len(running) < a.jobs and not stop:
            line = next((x for x in todo if x.split()[0] not in {n for _, n in running.values()}), None)
            if line is None or (running and time.time() - last < a.gap) or time.time() < calm or run_queue.thrashing():
                break
            name, args = line.split(None, 1)
            need, ram = run_queue.lab_need(args.split()), run_queue.lab_ram_mib(args.split())
            room, settled = run_queue.free_ram_mib(), run_queue.settled()
            if room < ram or not settled:
                if waits != (name, settled):
                    say(f"{name} waits for main memory: " + (f"{room} of {ram} MiB" if settled else f"the server lost {run_queue.lost_to_memory(300):.0f}% of the last five minutes"))
                waits = name, settled
                time.sleep(20)
                break
            gate = open(run_queue.GATE, "w")
            fcntl.flock(gate, fcntl.LOCK_EX)                                            # closed again when the job has started
            if run_queue.free_gpu_mib() - run_queue.promised_mib() < need:
                gate.close()
                time.sleep(20)
                break
            todo.remove(line)
            k = key(line)
            tries[k] = tries.get(k, 0) + 1
            log, began[k] = open(os.path.join(V3, f"logs/{name}.log"), "a"), size(name)
            running[k] = (subprocess.Popen([sys.executable, LAB, "--out", os.path.join(V3, f"{name}.jsonl")]
                                           + args.split(), stdout=log, stderr=subprocess.STDOUT, cwd=DP), name)
            first_to_go(running[k][0].pid)
            gate.close()
            waits, last = None, time.time()
            say(f"start {line}")
        idle = 0 if running or (todo and not stop) else idle + 1
        if idle > 360 or (stop and not running):                                    # an hour with nothing to do
            say("stopped" if stop else "queue empty for an hour, stopping")
            return
        time.sleep(10 if not running else 3)


if __name__ == "__main__":
    main()
