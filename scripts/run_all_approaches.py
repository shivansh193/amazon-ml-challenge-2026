"""Launch all (or a subset of) approaches as separate parallel processes.

Each approach's run.py is CPU-heavy and mostly independent, so running them
concurrently (not threads -- separate OS processes, since xgboost/sklearn
don't share state safely across threads anyway) is the fastest way to get
all of them done, whether on this machine or a bigger one (e.g. a Kaggle
notebook with more cores). A crash in one approach (e.g. 3/4 while still
under construction) doesn't affect the others -- each is logged separately.

Usage:
    python scripts/run_all_approaches.py --dataset-root dataset --split test
    python scripts/run_all_approaches.py --local-validate
    python scripts/run_all_approaches.py --only 01_rule_based_fuzzy 02_ml_classifier_features
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ALL_APPROACHES = [
    "01_rule_based_fuzzy",
    "02_ml_classifier_features",
    "03_embedding_similarity",
    "04_finetuned_pair_classifier",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument(
        "--local-validate", action="store_true",
        help="run each approach's threshold sweep instead of writing a submission",
    )
    ap.add_argument(
        "--only", nargs="*", default=None,
        help="subset of approach folder names to run (default: all 4)",
    )
    args = ap.parse_args()

    approaches = args.only or ALL_APPROACHES

    procs = []
    for name in approaches:
        script = ROOT / "approaches" / name / "run.py"
        out_dir = ROOT / "output" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "run.log"

        cmd = [sys.executable, str(script), "--dataset-root", args.dataset_root]
        if args.local_validate:
            cmd.append("--local-validate")
        else:
            cmd += ["--split", args.split, "--output-dir", str(out_dir)]

        print(f"[{name}] launching (log: {log_path.relative_to(ROOT)})")
        log_file = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, cwd=str(ROOT))
        procs.append((name, proc, log_file))

    exit_codes = {}
    for name, proc, log_file in procs:
        code = proc.wait()
        log_file.close()
        exit_codes[name] = code
        status = "OK" if code == 0 else f"FAILED (exit {code})"
        print(f"[{name}] {status}")

    failed = [n for n, c in exit_codes.items() if c != 0]
    if failed:
        print(f"\n{len(failed)} approach(es) failed: {failed} -- see their output/*/run.log")
        sys.exit(1)
    print("\nAll approaches completed.")


if __name__ == "__main__":
    main()
