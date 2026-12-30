"""The queue of lab.py jobs (server/labq.py, labq.sh), with stand-ins for lab.py and nvidia-smi in a temporary folder: a silent nvidia-smi and little main memory start nothing and
crash nothing; after a crash the queue goes on by itself, waits for the job that still runs and starts nothing twice; a second queue program ends at once; after a reboot the watchdog
(server/resume.sh) starts it again, but only if it does not run, is not paused and has work left; when main memory fills up, it stops its jobs, also one that an earlier
queue program started, and goes on later without losing or repeating a finished run; the same if Linux ends a job for lack of memory; right after a stall it starts
nothing.   python check_labq.py   (about four minutes)"""
import os
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "../server")
sys.path.insert(0, SERVER)
import run_queue  # noqa: E402

LAB = '''import json, os, sys, time
a = sys.argv; out, name = a[a.index("--out") + 1], os.path.basename(a[a.index("--out") + 1])[:-6]
with open(os.path.join(os.path.dirname(out), "calls.txt"), "a") as f: f.write(name + "\\n")
have = sum(1 for _ in open(out)) if os.path.exists(out) else 0
for i in range(have, int(a[a.index("--runs") + 1])):
    time.sleep(1.0)
    with open(out, "a") as f: f.write(json.dumps({"run": i, "pid": os.getpid(), "oom": int(open("/proc/self/oom_score_adj").read())}) + "\\n")
'''
SMI = '''#!/bin/bash
[ -e "$DP/silent" ] && { echo "Unable to determine the device handle for GPU"; exit 9; }
case "$1" in --query-gpu=memory.free) echo "$(cat "$DP/free")";; --query-compute-apps*) ;; esac
'''


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def wait(what, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        if what():
            return True
        time.sleep(.1)
    return False


def main():
    # 1. what the queue does when nvidia-smi does not answer, or not with numbers
    real = subprocess.run
    for name, answer in (("no answer", subprocess.TimeoutExpired("nvidia-smi", 60)), ("no such program", FileNotFoundError()), ("no numbers", "4711, [N/A]\n")):
        def fake(cmd, **kw):
            if cmd[0] != "nvidia-smi":
                return real(cmd, **kw)
            if isinstance(answer, Exception):                                                                # noqa: B023
                raise answer                                                                                 # noqa: B023
            return subprocess.CompletedProcess(cmd, 0, answer, "")                                           # noqa: B023
        subprocess.run = fake
        try:
            room = run_queue.free_gpu_mib() - run_queue.promised_mib()
        finally:
            subprocess.run = real
        assert room < 0, (name, room)
    assert run_queue.thrashing() is False and run_queue.settled() is True and 0 <= run_queue.lost_to_memory(300) < 10, "this computer is short of main memory"
    assert 100 < run_queue.free_ram_mib() < 10 ** 7 and run_queue.lab_ram_mib(["--best-on-cpu"]) > run_queue.lab_ram_mib([])
    with tempfile.TemporaryDirectory() as dp:
        dp = os.path.realpath(dp)
        v3, server = os.path.join(dp, "v3"), os.path.join(dp, "repo/dual_pooling_architecture/server")
        write(os.path.join(server, "lab.py"), LAB)
        for x in ("labq.py", "labq.sh", "run_queue.py"):
            write(os.path.join(server, x), open(os.path.join(SERVER, x)).read().replace("\nEARLY = 5 ", "\nEARLY = 1 "))
        assert "\nEARLY = 1 " in open(os.path.join(server, "labq.py")).read()
        write(os.path.join(dp, "bin/nvidia-smi"), SMI, 0o755)
        write(os.path.join(dp, "bin/python3"), f'#!/bin/bash\nexec "{sys.executable}" "$@"\n', 0o755)
        write(os.path.join(dp, "free"), "16000")
        write(os.path.join(dp, "silent"), "")
        os.makedirs(os.path.join(v3, "logs"))
        line = "{} --model m/helabert_small_new --tasks sts --heads A --runs {}"
        write(os.path.join(v3, "labq.txt"), "\n".join(["# jobs", line.format("one", 6), line.format("two", 2), line.format("three", 1), ""]))
        env = {**os.environ, "DP": dp, "PATH": os.path.join(dp, "bin") + ":" + os.environ["PATH"], "WAIT": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        read = lambda f: open(os.path.join(v3, f)).read() if os.path.exists(os.path.join(v3, f)) else ""      # noqa: E731
        queue = lambda: [int(p) for p in real(["pgrep", "-f", server + "/labq.py"], capture_output=True, text=True).stdout.split()      # noqa: E731
                         if "labq.sh" not in open(f"/proc/{p}/cmdline").read()]
        shell = subprocess.Popen(["bash", os.path.join(server, "labq.sh"), "--jobs", "2", "--gap", "2"], env=env, stdout=open(os.path.join(v3, "logs/labq.out"), "w"),
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            assert wait(lambda: len(queue()) == 1), "the queue program does not start: " + read("logs/labq.out")
            time.sleep(3)
            assert not read("calls.txt") and len(queue()) == 1, "something was started, or the queue died, while nvidia-smi was silent"
            # 2. nvidia-smi answers again: the first job starts, the second later than the gap
            os.remove(os.path.join(dp, "silent"))
            assert wait(lambda: "one" in read("calls.txt"), 40), "no start after nvidia-smi came back"
            t = time.time()
            # 3. a second queue program ends at once
            r = real([sys.executable, os.path.join(server, "labq.py")], env=env, capture_output=True, text=True, timeout=20)
            assert r.returncode == 0 and "another queue program" in r.stdout, r
            # 4. the queue program is killed while the first job runs; labq.sh starts it again and it finds the job
            old = queue()[0]
            os.kill(old, signal.SIGKILL)
            assert wait(lambda: queue() and queue()[0] != old), "not started again after the crash"
            assert wait(lambda: "found running: one" in read("logs/labq.log")), read("logs/labq.log")
            assert wait(lambda: "done one" in read("logs/labq.log") and "done two" in read("logs/labq.log") and "done three" in read("logs/labq.log"), 40), read("logs/labq.log")
            log, calls = read("logs/labq.log"), read("calls.txt").split()
            rows = {n: [eval(x) for x in read(f"{n}.jsonl").splitlines()] for n in ("one", "two", "three")}
            assert {n: [r["run"] for r in x] for n, x in rows.items()} == {"one": [*range(6)], "two": [0, 1], "three": [0]}, rows
            assert len({r["pid"] for r in rows["one"]}) == 1, "the running job was started a second time beside itself"
            assert {r["oom"] for x in rows.values() for r in x} == {1000}, "a job is not the first to go when main memory runs out"
            assert calls.count("one") == 2 and calls.count("two") == calls.count("three") == 1, calls         # one: once more after it ended, with nothing left to do
            assert log.index("adopted job one ended") < log.index("done one") and time.time() - t > 5, log
            assert len(read("labq.done").split("\n")) == 4 and "crashed, starting it again" in read("logs/labq.out")
            # 5. little main memory: the job waits and says so
            write(os.path.join(server, "run_queue.py"), open(os.path.join(SERVER, "run_queue.py")).read() + "\n\ndef free_ram_mib():\n    return 500 if os.path.exists(os.path.join(os.environ['DP'], 'low')) else 99999\n")
            write(os.path.join(dp, "low"), "")
            os.kill(queue()[0], signal.SIGKILL)
            with open(os.path.join(v3, "labq.txt"), "a") as f:
                f.write(line.format("four", 1) + "\n")
            assert wait(lambda: "four waits for main memory: 500 of 6000 MiB" in read("logs/labq.log")), read("logs/labq.log")
            assert "four" not in read("calls.txt")
            # 5b. main memory fills up while a job runs: a short time changes nothing, then the job is stopped (no failure) and goes on after a rest, with every run once; the same for a job
            # that an earlier queue program started
            write(os.path.join(server, "run_queue.py"), open(os.path.join(SERVER, "run_queue.py")).read() + "\n\ndef thrashing():\n    return os.path.exists(os.path.join(os.environ['DP'], 'full'))\n\n\n"
                  "def settled():\n    return not os.path.exists(os.path.join(os.environ['DP'], 'stalled'))\n\n\n"
                  "def free_ram_mib():\n    return 500 if os.path.exists(os.path.join(os.environ['DP'], 'low')) else 99999\n")
            text = read("labq.txt")
            os.remove(os.path.join(dp, "low"))
            for name, adopted in (("six", False), ("seven", True)):
                write(os.path.join(v3, "labq.txt"), line.format(name, 20) + "\n")
                write(os.path.join(server, "labq.sh"), open(os.path.join(SERVER, "labq.sh")).read().replace('"$@"', '"$@" --patience 3 --rest 4'))
                old = queue()
                real(["pkill", "-KILL", "-f", server + "/labq"])
                assert wait(lambda: not queue())                                                             # noqa: B023
                shell = subprocess.Popen(["bash", os.path.join(server, "labq.sh"), "--jobs", "2", "--gap", "2"], env=env, stdout=open(os.path.join(v3, "logs/labq.out"), "a"), stderr=subprocess.STDOUT, start_new_session=True)
                assert wait(lambda: read(f"{name}.jsonl").count("\n") >= 1, 40), read("logs/labq.log")       # noqa: B023
                if adopted:
                    old = queue()[0]
                    os.kill(old, signal.SIGKILL)
                    assert wait(lambda: f"found running: {name}" in read("logs/labq.log")), read("logs/labq.log")       # noqa: B023
                write(os.path.join(dp, "full"), "")
                time.sleep(1.5)
                os.remove(os.path.join(dp, "full"))
                time.sleep(3.5)
                assert f"stopped {name}" not in read("logs/labq.log"), "stopped after a short time: " + read("logs/labq.log")
                write(os.path.join(dp, "full"), "")
                assert wait(lambda: f"stopped {name}, main memory was full" in read("logs/labq.log"), 30), read("logs/labq.log")       # noqa: B023
                n, calls = read(f"{name}.jsonl").count("\n"), read("calls.txt").split().count(name)
                time.sleep(6)
                assert calls == 1 and read("calls.txt").split().count(name) == 1 and read(f"{name}.jsonl").count("\n") == n < 20, "it went on, or started again, while main memory was full"
                os.remove(os.path.join(dp, "full"))
                assert wait(lambda: f"done {name}" in read("logs/labq.log"), 40), read("logs/labq.log")      # noqa: B023
                assert [eval(x)["run"] for x in read(f"{name}.jsonl").splitlines()] == [*range(20)] and f"FAIL {name}" not in read("logs/labq.log"), read(f"{name}.jsonl") + read("logs/labq.log")
            # 5c. Linux ends a job for lack of main memory (kill -9; some guards ask first, with kill -15): no failure, it goes on after a rest. If that happens too often in a row (here:
            # twice) before the job has finished a run, it is one
            write(os.path.join(v3, "labq.txt"), line.format("nine", 5) + "\n")
            assert wait(lambda: read("nine.jsonl").count("\n") >= 2, 40), read("logs/labq.log")
            os.kill(eval(read("nine.jsonl").splitlines()[-1])["pid"], signal.SIGTERM)
            assert wait(lambda: "stopped nine by the system, main memory was full" in read("logs/labq.log")), read("logs/labq.log")
            assert wait(lambda: "done nine" in read("logs/labq.log"), 40) and [eval(x)["run"] for x in read("nine.jsonl").splitlines()] == [*range(5)], read("logs/labq.log")
            write(os.path.join(v3, "labq.txt"), line.format("eight", 5) + "\n")
            assert wait(lambda: read("eight.jsonl").count("\n") >= 2, 40), read("logs/labq.log")
            os.kill(eval(read("eight.jsonl").splitlines()[-1])["pid"], signal.SIGKILL)
            assert wait(lambda: "stopped eight by the system, main memory was full" in read("logs/labq.log")), read("logs/labq.log")
            assert wait(lambda: "start eight" in read("logs/labq.log").split("stopped eight")[1], 40), read("logs/labq.log")
            pid = lambda: real(["pgrep", "-f", os.path.join(v3, "eight.jsonl")], capture_output=True, text=True).stdout.split()      # noqa: E731
            for n in (2, 3):
                assert wait(pid, 40) and "FAIL eight" not in read("logs/labq.log"), read("logs/labq.log")
                os.kill(int(pid()[0]), signal.SIGKILL)
                assert wait(lambda: not pid()) and wait(lambda: read("logs/labq.log").count("stopped eight by the system") + read("logs/labq.log").count("FAIL eight (exit -9)") == n), read("logs/labq.log")      # noqa: B023
            assert read("logs/labq.log").count("stopped eight by the system") == 2 and "FAIL eight (exit -9)" in read("logs/labq.log"), read("logs/labq.log")
            assert wait(lambda: "done eight" in read("logs/labq.log"), 40), read("logs/labq.log")
            assert [eval(x)["run"] for x in read("eight.jsonl").splitlines()] == [*range(5)]
            # 5d. a stall is just over: there is room, but nothing starts before the memory has been at ease for some minutes
            write(os.path.join(dp, "stalled"), "")
            write(os.path.join(v3, "labq.txt"), line.format("ten", 1) + "\n")
            assert wait(lambda: "ten waits for main memory: the server lost" in read("logs/labq.log"), 40), read("logs/labq.log")
            time.sleep(3)
            assert "ten" not in read("calls.txt"), "started right after a stall"
            os.remove(os.path.join(dp, "stalled"))
            assert wait(lambda: "done ten" in read("logs/labq.log"), 60), read("logs/labq.log")
            write(os.path.join(dp, "low"), "")
            write(os.path.join(v3, "labq.txt"), text)
            # 6. the watchdog. The queue runs: nothing happens
            write(os.path.join(server, "resume.sh"), open(os.path.join(SERVER, "resume.sh")).read())
            write(os.path.join(dp, "env.sh"), "")
            os.makedirs(os.path.join(dp, "venv/bin"))
            os.makedirs(os.path.join(dp, "logs"))
            os.symlink(os.path.join(dp, "bin/python3"), os.path.join(dp, "venv/bin/python"))
            boot = lambda: real(["bash", os.path.join(server, "resume.sh")], env={**env, "MOUNT": "/", "LOCK": os.path.join(dp, "lock")}, timeout=30, check=True)      # noqa: E731
            starts = lambda: open(os.path.join(dp, "logs/resume.log")).read().count("starting labq.sh") if os.path.exists(os.path.join(dp, "logs/resume.log")) else 0      # noqa: E731
            assert wait(lambda: queue()), "no queue program"
            boot()
            assert starts() == 0 and len(queue()) == 1, "a second queue was started"
            # a reboot: everything is gone; paused, or without a GPU, it stays so
            os.killpg(shell.pid, signal.SIGKILL)
            assert wait(lambda: not queue())
            for f in ("v3/LABSTOP", "silent"):
                write(os.path.join(dp, f), "")
                boot()
                assert starts() == 0 and not queue(), f
                os.remove(os.path.join(dp, f))
            # then it comes back once, does the job that is left, and has nothing more to do
            os.remove(os.path.join(dp, "low"))
            boot()
            assert wait(lambda: len(queue()) == 1) and starts() == 1, "not started after the reboot"
            boot()
            assert starts() == 1, "started twice"
            assert wait(lambda: "done four" in read("logs/labq.log"), 40), read("logs/labq.log")
            real(["pkill", "-KILL", "-f", server + "/labq"])
            boot()
            assert starts() == 1 and not queue(), "started without work"
            # a job that failed four times is not tried for ever
            with open(os.path.join(v3, "labq.txt"), "a") as f:
                f.write(line.format("five", 1) + "\n")
            with open(os.path.join(v3, "logs/labq.log"), "a") as f:
                f.write("[x] FAIL five (exit 1)\n" * 4)
            boot()
            assert starts() == 1 and not queue(), "a failing job started the queue again"
        finally:
            real(["pkill", "-KILL", "-f", server + "/labq"])
            if shell.poll() is None:
                os.killpg(shell.pid, signal.SIGKILL)
    print("ok: the queue starts nothing blindly, survives a crash and a reboot and starts nothing twice")


if __name__ == "__main__":
    main()
