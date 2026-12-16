"""Run a queue of experiment jobs with at most MAXP in parallel (one thread each). Jobs whose output already exists
are skipped by the experiment scripts themselves, so the queue can be restarted safely.
Run detached:  python experiments/run_queue.py <queue.txt> <maxp>
queue.txt: one job per line,  KEY=VAL KEY=VAL ... script.py   (lines starting with # ignored)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
q, maxp = Path(sys.argv[1]), int(sys.argv[2])
jobs = [l.split() for l in q.read_text().splitlines() if l.strip() and not l.startswith("#")]
logdir = ROOT / "results" / "queue_logs"; logdir.mkdir(exist_ok=True)
base = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1", NJOBS="1")
running = []
status = logdir / "_queue_status.txt"


def note(s):
    with open(status, "a") as f:
        f.write(time.strftime("%H:%M:%S ") + s + "\n")


note(f"start {len(jobs)} jobs, max {maxp}")
while jobs or running:
    running = [(p, n) for p, n in running if p.poll() is None or note(f"done rc={p.returncode} {n}")]
    while jobs and len(running) < maxp:
        parts = jobs.pop(0); env = dict(base); script = parts[-1]
        for kv in parts[:-1]:
            k, v = kv.split("=", 1); env[k] = v
        name = "_".join(parts).replace("/", "-").replace("=", "-").replace(",", "-")[:150]
        log = open(logdir / f"{name}.log", "w")
        p = subprocess.Popen([sys.executable, "-W", "ignore", script], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        running.append((p, name)); note(f"launch {name}")
    time.sleep(20)
note("queue finished")
