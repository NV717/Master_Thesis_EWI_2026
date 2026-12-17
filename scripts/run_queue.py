import json, os, subprocess, sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "runs"
queue_file = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "queue.json"


def log(msg):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}", flush=True)


def load_queue():
    return json.loads(queue_file.read_text())["runs"]


for name in load_queue():
    for needed in ("config.json", "data"):
        if not (RUNS / name / needed).exists():
            sys.exit(f"{name}: missing {needed}")

attempted, failed = set(), []
while True:
    pending = [r for r in load_queue() if r not in attempted]
    if not pending:
        break
    name = pending[0]
    attempted.add(name)
    run_dir = RUNS / name

    if (run_dir / "final.pt").exists():
        log(f"{name}: already finished, skipped")
        continue

    log(f"{name}: start (log: {run_dir / 'train.log'})")
    with open(run_dir / "train.log", "a", encoding="utf-8") as f:
        code = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "train.py"), name],
            stdout=f, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
        ).returncode
    log(f"{name}: end (exit code {code})")
    if code != 0:
        failed.append(name)

log(f"queue done, failed: {failed or 'none'}")