"""Run the selected analyses, or choose --dynamics for simulations only."""

import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"), help="Output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--data", type=Path, help="Directory with all three SocioPatterns inputs")
    mode.add_argument("--dynamics", choices=("quick", "full"),
                      help="Run just the four Python dynamics experiments")
    parser.add_argument("--runs", type=int, default=512,
                        help="Replicates per school replay condition, 0 skips replay")
    args = parser.parse_args()
    if args.runs < 0:
        parser.error("--runs must be nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dynamics:
        flags = ["--quick"] if args.dynamics == "quick" else []
        for name in ("percolation", "connectors", "kuramoto", "contagion"):
            out = args.out / name
            print(f"{name} -> {out / 'quick' if flags else out}", flush=True)
            subprocess.run([sys.executable, HERE / "experiments" / name / "run.py",
                            "--out", out, *flags], check=True)
        return

    def run(script, output, *params):
        print(f"{script} -> {args.out / output}", flush=True)
        result = subprocess.run([sys.executable, HERE / script, *params],
                                stdout=subprocess.PIPE, check=True)
        (args.out / output).write_bytes(result.stdout)

    run("../examples/run_core_demo.py", "demo.json")
    subprocess.run([sys.executable, HERE / "experiments/weight_families/run.py",
                    "--out", args.out / "weight_families"], check=True)
    run("table_s15.py", "table_s15.csv")
    run("sync.py", "sync.csv")
    run("memory.py", "memory.csv")
    if args.data is None:
        print("School and ward analyses skipped. Supply --data to include them.")
        return
    run("ward.py", "ward.json", args.data / "hospital_lyon_contacts.dat.gz")
    subprocess.run([sys.executable, HERE / "school/run.py", "--data", args.data,
                    "--out", args.out / "school", "--runs", str(args.runs)], check=True)


if __name__ == "__main__":
    main()
