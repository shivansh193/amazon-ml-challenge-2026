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
    subprocess.run(["nvidia-smi", "-L"])
    subprocess.run(["grep", "-E", "MemTotal|MemAvailable", "/proc/meminfo"])

    result = subprocess.run(
        [sys.executable, "-u", "approaches/02_ml_classifier_features/run.py",
         "--dataset-root", str(data), "--local-validate",
         "--max-train-entities", MAX_TRAIN_ENTITIES],
        cwd=REPO,
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
