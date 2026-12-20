"""Run in a fresh directory, preserving the published snapshot."""
from pathlib import Path
import argparse
import shutil
import subprocess
import sys
from datetime import datetime

home = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=home.parent)
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--reports-only", action="store_true")
args = parser.parse_args()
root = args.root.resolve()
if not args.reports_only:
    for part in range(6, 10):
        f = root / "raw_data/train.parquet" / f"partition_id={part}" / "part-0.parquet"
        if not f.is_file():
            parser.error(f"Missing {f}")
output = home / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
print(output, flush=True)
shutil.copytree(home / "src", output / "src", ignore=shutil.ignore_patterns("__pycache__"))
stages = ["screen", "tune", "freeze", "diagnostics", "final", "audit", "reports"]
if args.reports_only:
    shutil.copytree(home / "results", output / "results")
    for name in ("audit_results", "interval_repair_audit", "frozen_protocol", "reuse_manifest", "source_revision"):
        shutil.copyfile(home / (name + ".json"), output / (name + ".json"))
    stages = ["reports"]
for stage in stages:
    source = home / "reference" if stage == "reports" else root
    subprocess.run([sys.executable, "-X", "utf8", str(output / "src/run_experiment.py"),
                    stage, "--root", str(source), "--workers", str(args.workers)], check=True)
