"""Kaggle GPU entry point for approach 4 (fine-tuned cross-encoder) local validation.

Kaggle's image already has a CUDA torch + transformers; install nothing that
could swap torch out.
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/kaggle/working/repo")
ARGS = ["--epochs", "1", "--batch-size", "64",
        "--max-train-entities", "100000", "--max-val-entities", "100000"]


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

    import torch
    print(f"torch {torch.__version__}, cuda: {torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available():
        sys.exit("no CUDA -- refusing to fine-tune on CPU")

    result = subprocess.run(
        [sys.executable, "-u", "approaches/04_finetuned_pair_classifier/run.py",
         "--dataset-root", str(data), "--local-validate", *ARGS],
        cwd=REPO,
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
