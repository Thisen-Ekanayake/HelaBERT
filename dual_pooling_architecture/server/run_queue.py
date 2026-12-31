#!/usr/bin/env python3
"""Runs the dual pooling experiment jobs on the lab server and survives crashes and reboots.

    run_queue.py                       run the jobs of the queue files listed in ACTIVE_QUEUES (re-read every job)
    run_queue.py QUEUE [QUEUE ...]     run the jobs of these queue files, in order
    run_queue.py --lane 2 [QUEUE ...]  a second queue beside the first (any name); a job runs in one lane only
    run_queue.py --pending [QUEUE ...] exit 0 if a job is pending, 1 if none (resume.sh uses it); runs nothing

Queue file: one job per line, '#' starts a comment (gen_queue.py writes them):
    tier  model                task  head  head_lr  runs  max_train  [restart_below]
    T1    helabert_small_new   sa    F     -        5     0
    T1    helabert_base        sts   F     -        5     0          0.4
    T3    xlm_roberta_base     nhp   A     -        5     0          const+0.01
    LC    helabert_base        nhp   V3    -        5     n1000
max_train is 0, a number (smoke test: the first rows of train and dev) or n<N> (learning curve: --train-rows N).
Each job is one call of eval/run_sinhala_glue.py:
    --model repo/eval/models/<model> --task <task> --head <head> [--head-lr <head_lr>] --runs <runs>
    [--max-train <max_train> | --train-rows <N>] [--restart-below <restart_below>]
    --out outputs/<tier>/head_<head>[_hlr<head_lr>][_smoke<max_train> | _n<N>] --resume
so results land in outputs/<tier>/<head dir>/<model>/<task>/results.json, and the job's output is appended to
logs/<tier>/<model>_<task>_<head dir>.log. With restart_below (the runner's restart rule) a job is done only once
its results.json records that rule (the same bar: a number, or const+M for the classification tasks), so a line
with it applies the rule to a task that was finished without it, or with another bar.

Crash safety (resume.sh restarts this queue from cron after a reboot or a crash):
- One queue per lane: an flock on /dev/shm/helabert_dp_queue.lock<lane> (a reboot empties /dev/shm). A second queue of
  a lane exits at once, and so does one started while a runner from a killed queue is still going. Every job holds an
  flock of its own, which its runner inherits, so two lanes never run the same job. Cron restarts the first lane only:
  list the other lanes' queue files in ACTIVE_QUEUES as well, at the end.
- A job whose results.json says "complete" is skipped. Every other job runs with --resume: the runs it finished
  before a crash are kept and it goes on from the next run. Each run re-seeds, so the numbers are the same as
  without the crash.
- A job that fails (an error, or its process killed, e.g. by the OOM killer) is retried on later passes,
  MAX_TRIES times in all (counts in logs/failures.json, kept across restarts). A job stopped together with the
  queue (shutdown, reboot, kill of the queue) is not counted, and a power loss leaves no record at all.
- SIGTERM/SIGINT/SIGHUP to the queue stop its job first (so no runner is left without a queue), then the queue.
- Before each job the queue waits until the GPU is visible (after a boot the driver can come up late), while other
  users' processes hold more than 2 GB of GPU memory, and until the memory the job needs is free, not counting what the
  running jobs may still take. One lane at a time checks and starts, so two jobs never count on the same memory.
- STOP: touch $DP/STOP to stop after the current job; resume.sh does not restart the queue while STOP exists.
Events (start, done, fail, waits, stops) go to logs/queue_events.log.
"""
import datetime
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

DP = "/mnt/data-new/helabert_dual_pooling"
REPO = os.path.join(DP, "repo")
PY = os.path.join(DP, "venv/bin/python")
EVENTS = os.path.join(DP, "logs/queue_events.log")
FAILURES = os.path.join(DP, "logs/failures.json")
ACTIVE = os.path.join(DP, "ACTIVE_QUEUES")
LOCK = "/dev/shm/helabert_dp_queue.lock"
GATE = "/dev/shm/helabert_dp_start.lock"                                    # held while a lane checks the memory and starts a job
RUNNER = r"^[^ ]*python[^ ]* eval/run_sinhala_glue\.py"
LAB = r"^[^ ]*python[^ ]* [^ ]*/lab\.py "                                   # jobs of labq.py, which uses the same gate
MAX_TRIES = 3
# GPU memory of a job: ordinary head; V3* (solved, so more for a moment at the start of a run); V3* on SA and NHP (long pairs). Others: 8000
NEED_MIB = {"helabert_small_new": (2300, 2700, 4500), "sinbert_small": (5000, 5000, 5000)}
child = None


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def event(msg):
    with open(EVENTS, "a") as f:
        f.write(f"[{now()}] {msg}\n")


def queue_files(args):
    if args:
        return args
    with open(ACTIVE) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]


def read_jobs(paths):
    jobs = []
    for path in paths:
        if not os.path.isfile(os.path.join(DP, path)):
            print(f"queue file {path} not found, skipped", file=sys.stderr)
            continue
        for line in open(os.path.join(DP, path)):
            fields = line.split("#")[0].split()
            if not fields:
                continue
            if len(fields) not in (7, 8):
                # skipped, not fatal: a bad line must not stop the whole queue
                print(f"{path}: not a job line (7 or 8 fields), skipped: {line.strip()}", file=sys.stderr)
                continue
            tier, model, task, head, head_lr, runs, max_train = fields[:7]
            restart = fields[7] if len(fields) > 7 else "-"
            curve = max_train[1:] if max_train.startswith("n") else ""      # n<N>: a point of the learning curve
            head_dir = f"head_{head}" + (f"_hlr{head_lr}" if head_lr != "-" else "") + \
                       (f"_n{curve}" if curve else f"_smoke{max_train}" if max_train != "0" else "")
            out = os.path.join(DP, "outputs", tier, head_dir)
            args = ["--model", os.path.join(REPO, "eval/models", model), "--task", task, "--head", head,
                    "--runs", runs, "--out", out, "--resume"]
            if head_lr != "-":
                args += ["--head-lr", head_lr]
            if curve:
                args += ["--train-rows", curve]
            elif max_train != "0":
                args += ["--max-train", max_train]
            if restart != "-":
                args += ["--restart-below", restart]
            jobs.append({"id": f"{tier}/{model}/{task}/{head_dir}", "args": args, "need": need_mib(model, head, task), "runs": int(runs),
                         "restart_below": None if restart == "-" else restart,  # a number, or const+M
                         "results": os.path.join(out, model, task, "results.json"),
                         "log": os.path.join(DP, "logs", tier, f"{model}_{task}_{head_dir}.log")})
    return jobs


def same_bar(recorded, wanted):
    """The bar results.json records (a number, or a string such as const+0.01) is the queue line's."""
    try:
        return recorded is not None and float(recorded) == float(wanted)
    except (TypeError, ValueError):
        return str(recorded) == wanted


def complete(job):
    """results.json says complete, with all runs of the job, and (a job with restart_below) the restart rule applied."""
    try:
        with open(job["results"]) as f:
            r = json.load(f)
    except (OSError, ValueError):
        return False
    if not r.get("complete") or len(r.get("runs", [])) < job["runs"]:
        return False
    return job.get("restart_below") is None or same_bar((r.get("restart_rule") or {}).get("below"),
                                                        job["restart_below"])


def failures():
    try:
        with open(FAILURES) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def add_failure(job_id):
    counts = failures()
    counts[job_id] = counts.get(job_id, 0) + 1
    with open(FAILURES + ".tmp", "w") as f:
        json.dump(counts, f, indent=1)
    os.replace(FAILURES + ".tmp", FAILURES)
    return counts[job_id]


def pending(paths):
    counts = failures()
    return [j for j in read_jobs(paths) if not complete(j) and counts.get(j["id"], 0) < MAX_TRIES]


def gpu_visible():
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def other_gpu_mib():
    """GPU memory held by processes that are not ours (MiB)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    total = 0
    for row in out.strip().splitlines():
        pid, mib = (x.strip() for x in row.split(","))
        try:
            mine = os.stat(f"/proc/{pid}").st_uid == os.getuid()
        except OSError:
            mine = False  # another user's process (its /proc entry may be hidden), or gone
        if not mine:
            total += int(mib)
    return total


def free_gpu_mib():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=60).stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0


def need_mib(model, head, task):
    return NEED_MIB.get(model, (8000,) * 3)[0 if "V3" not in head else 2 if task in ("sa", "nhp") else 1]


def lab_need(words):
    """The same for a job of lab.py, from its arguments (it solves large heads on the CPU). Batches of 32; NHP and SA have texts of up to 512 tokens.
    HelaBERT: measured (base on NHP held up to 12,078 MiB; base on STS ran out of memory at 5,820 and wanted 230 more, and needs 3,470 with --budget 2048); the other encoders: estimated from
    it by their number of weights and layers. `fixed` is what does not depend on --budget: weights, gradients, Adam's averages and the best state."""
    value = lambda option: words[words.index(option) + 1]                                                    # noqa: E731
    model, v3 = os.path.basename(value("--model").rstrip("/")), "V3" in value("--heads")
    long = bool({"nhp", "sa"} & set(value("--tasks").split(",")))
    if model == "helabert_small_new":
        return 2700 if long else 2300 if v3 else 1600
    fixed, need = {"xlm_roberta_base": (6100, 13500 if long else 9600),       # 250,000 word pieces
                   "infoxlm_large": (9200, 28800),                            # 560 million weights, with --best-on-cpu; needs --budget 2048 or less
                   "sinbert_small": (2100, 5600 if long else 3900)}.get(model, (2700, (12100 if v3 else 8500) if long else 6200))
    budget = int(value("--budget")) if "--budget" in words else 8192          # padded tokens per group; evaluation takes four times as many
    return need if budget >= 8192 else round(fixed + (need - fixed) * budget / 8192) + 800


def lab_ram_mib(words):
    """Main memory that must be free before a job of lab.py starts: what it takes at most and about 4 GB for the other users of the server. Measured: 2.6 GB. With info-XLM-Large,
    measured over 20 runs on NHP: 1.5 to 4.0 GB in training (the most when the GPU has no room for the best weights), 4.4 GB for a few seconds while a head is solved; the pages of
    the encoder's file, 2.6 GB, are not counted, because the system can drop them and read them again."""
    return 8000 if "--best-on-cpu" in words else 6000


def free_ram_mib():
    with open("/proc/meminfo") as f:
        return next(int(x.split()[1]) for x in f if x.startswith("MemAvailable:")) // 1024


def lost_to_memory(span):
    """Share (%) of the last 60 or 300 seconds in which all processes waited for main memory (Linux measures it; 0 with a kernel that does not)."""
    try:
        with open("/proc/pressure/memory") as f:
            return next(float(x.split(f"avg{span}=")[1].split()[0]) for x in f if x.startswith("full"))
    except (OSError, StopIteration, IndexError, ValueError):
        return 0.0


def thrashing():
    """Is main memory so full that the server only swaps? Then more than a tenth of the last minute was lost by all processes waiting for memory, and less than 3 GB are available."""
    return lost_to_memory(60) > 10 and free_ram_mib() < 3000


def settled():
    """Has main memory been at ease for some minutes? Right after a stall much of it looks free, but the programs of other people fill it up again: on 31 December 8 GB within
    50 seconds. After a stall the average of five minutes needs about 11 minutes to get from 100% below a tenth."""
    return lost_to_memory(300) < 10


def runners(pattern=RUNNER):
    return subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", pattern], capture_output=True, text=True).stdout.split()


def promised_mib():
    """GPU memory that the running jobs may still take: what each one needs (NEED_MIB, lab_need) minus what it holds already.
    If nvidia-smi does not answer (the server hangs), more than any card has, so that nothing is started."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
        held = {p.strip(): int(m) for p, m in (row.split(",") for row in out.strip().splitlines())}
    except (OSError, subprocess.SubprocessError, ValueError):
        return 10 ** 6
    total = 0
    for pattern in (RUNNER, LAB):
        for pid in runners(pattern):
            try:
                with open(f"/proc/{pid}/cmdline") as f:
                    cmd = f.read().split("\0")
                value = lambda option: cmd[cmd.index(option) + 1]                                            # noqa: E731, B023
                need = lab_need(cmd) if pattern == LAB else need_mib(os.path.basename(value("--model").rstrip("/")), value("--head"), value("--task"))
            except (OSError, ValueError, IndexError):                       # it has just ended
                continue
            total += max(0, need - held.get(pid, 0))
    return total


def runner_alive():
    """The run_sinhala_glue.py processes of ours without a queue, e.g. left over from one killed with SIGKILL."""
    def parent(pid):
        try:
            with open(f"/proc/{pid}/stat") as f:
                ppid = f.read().rsplit(")", 1)[1].split()[1]
            with open(f"/proc/{ppid}/cmdline") as f:
                return f.read()
        except OSError:                                                     # it has just ended
            return "run_queue.py"
    return [p for p in runners() if "run_queue.py" not in parent(p)]


def claim(job):
    """The job's own lock (kept until its runner has ended), or None if another lane runs it."""
    f = open(os.path.join("/dev/shm", "helabert_dp_job_" + job["id"].replace("/", "_") + ".lock"), "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


def stop(signum, _frame):
    if child is not None and child.poll() is None:
        event(f"signal {signum}: stopping the running job (pid {child.pid}) first")
        child.terminate()
        try:
            child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            child.kill()
    event(f"queue stopped by signal {signum}")
    sys.exit(128 + signum)


def wait_for(condition, message, every=30):
    waited = False
    while not condition():
        if not waited:
            event(f"waiting: {message}")
            waited = True
        time.sleep(every)
    if waited:
        event("waiting over")


def main():
    global child
    args = sys.argv[1:]
    if args[:1] == ["--pending"]:
        sys.exit(0 if pending(queue_files(args[1:])) else 1)
    lane = ""
    if args[:1] == ["--lane"]:
        lane, args = args[1], args[2:]
    lock = open(LOCK + lane, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another queue is running", file=sys.stderr)
        sys.exit(0)
    if runner_alive():
        print("a runner of a killed queue is still going; not starting", file=sys.stderr)
        sys.exit(0)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, stop)
    with open(os.path.join(DP, "queue.pid" + lane), "w") as f:
        f.write(f"{os.getpid()} {now()} {' '.join(args) or 'ACTIVE_QUEUES'}\n")
    event(f"queue start{' lane ' + lane if lane else ''} (pid {os.getpid()}): {' '.join(queue_files(args))}")
    while True:
        if os.path.exists(os.path.join(DP, "STOP")):
            event("STOP file found, queue stops")
            break
        todo = pending(queue_files(args))
        if not todo:
            event("queue empty, done")
            break
        job, held = next(((j, f) for j in todo for f in [claim(j)] if f), (None, None))
        if job is None:
            event(f"queue{' lane ' + lane if lane else ''}: the other lanes run all that is left, done")
            break
        if complete(job):                                                   # another lane finished it a moment ago
            held.close()
            continue
        wait_for(gpu_visible, "no GPU visible (driver not up yet?)")
        wait_for(lambda: other_gpu_mib() <= 2048, "other users' processes hold more than 2 GB of GPU memory", 60)
        os.makedirs(os.path.dirname(job["log"]), exist_ok=True)
        gate = open(GATE, "w")

        def room():                                                         # True keeps the gate shut until the job has started
            fcntl.flock(gate, fcntl.LOCK_EX)
            if free_gpu_mib() - promised_mib() >= job["need"]:
                return True
            fcntl.flock(gate, fcntl.LOCK_UN)
            return False
        wait_for(room, f"less than {job['need']} MiB of GPU memory free for {job['id']}", 20)
        event(f"start {job['id']}")
        t0 = time.time()
        with open(job["log"], "a") as log:
            log.write(f"\n[{now()}] {PY} eval/run_sinhala_glue.py {' '.join(job['args'])}\n")
            log.flush()
            child = subprocess.Popen([PY, "eval/run_sinhala_glue.py", *job["args"]], cwd=REPO, stdout=log,
                                     stderr=subprocess.STDOUT, pass_fds=(held.fileno(),))
            gate.close()
            rc = child.wait()
            child = None
        held.close()
        minutes = (time.time() - t0) / 60
        if rc == 0 and complete(job):
            event(f"done  {job['id']} ({minutes:.1f} min)")
        else:  # a stop of the queue itself never gets here (stop() exits first), so this is the job's own failure
            n = add_failure(job["id"])
            why = f"killed by signal {-rc}" if rc < 0 else f"exit {rc}"
            event(f"FAIL  {job['id']} ({why}, {minutes:.1f} min, failure {n} of {MAX_TRIES}), see {job['log']}")


if __name__ == "__main__":
    main()
