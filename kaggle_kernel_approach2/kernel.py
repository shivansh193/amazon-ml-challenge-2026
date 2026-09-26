"""Kaggle entry point for approach 2 local validation.

Approach 2 is mostly CPU work; Kaggle's win is ~30GB RAM (vs a 16GB laptop),
which lets it train on a bigger entity sample. The GPU only speeds up xgboost.
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/kaggle/working/repo")
MAX_TRAIN_ENTITIES = "500000"
# "validate" = held-out F_0.5 sweep on train; "submit" = write test outputs + run the validator
MODE = "validate"


def find_dir(marker: str) -> Path:
    """Dataset mount depth under /kaggle/input varies, so search for a marker file."""
    hits = sorted(Path("/kaggle/input").rglob(marker))
    if not hits:
        raise FileNotFoundError(f"{marker} not found under /kaggle/input")
    return hits[0].parents[len(Path(marker).parts) - 1]


def main():
    code = find_dir("shared/blocking.py")
    data = find_dir("train/train_source1.tsv")
    print(f"code={code} data={data}", flush=True)
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(code, REPO)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rapidfuzz"], check=True)
    if shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi", "-L"])
    subprocess.run(["grep", "-E", "MemTotal|MemAvailable", "/proc/meminfo"])

    run = [sys.executable, "-u", "approaches/02_ml_classifier_features/run.py", "--dataset-root", str(data)]
    if MODE == "validate":
        sys.exit(subprocess.run(run + ["--local-validate", "--max-train-entities", MAX_TRAIN_ENTITIES], cwd=REPO).returncode)

    out = Path("/kaggle/working/output")
    subprocess.run(run + ["--split", "test", "--output-dir", str(out), "--threshold", "0.9", "0.7",
                          "--max-train-entities", MAX_TRAIN_ENTITIES], cwd=REPO, check=True)
    for matching in sorted(out.glob("matching_results*.tsv")):
        print(f"validating {matching.name}", flush=True)
        subprocess.run([sys.executable, "utils/validate_submission.py", "--matching", str(matching),
                        "--candidate", str(out / "candidate_pairs.tsv"), "--test-dir", str(data / "test")], cwd=REPO)


if __name__ == "__main__":
    main()
