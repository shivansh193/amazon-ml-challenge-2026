"""Kaggle GPU entry point for approach 4 (fine-tuned cross-encoder) test submission (final run, writes matching_results + raw scores).

Kaggle's image already has a CUDA torch + transformers; install nothing that
could swap torch out.
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/kaggle/working/repo")
ARGS = ["--epochs", "1", "--batch-size", "64", "--max-train-entities", "100000"]
# "validate" = held-out F_0.5 sweep on train; "submit" = write test outputs + run the validator
MODE = "test"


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

    run = [sys.executable, "-u", "approaches/04_finetuned_pair_classifier/run.py", "--dataset-root", str(data), *ARGS]
    if MODE == "validate":
        sys.exit(subprocess.run(run + ["--local-validate", "--max-val-entities", "100000"], cwd=REPO).returncode)

    out = Path("/kaggle/working/output")
    subprocess.run(run + ["--split", "test", "--output-dir", str(out), "--threshold", "0.95", "0.9",
                          "--save-model", "/kaggle/working/model",
                          "--dump-scores", "/kaggle/working/test_scores.pkl"], cwd=REPO, check=True)
    for matching in sorted(out.glob("matching_results*.tsv")):
        print(f"validating {matching.name}", flush=True)
        subprocess.run([sys.executable, "utils/validate_submission.py", "--matching", str(matching),
                        "--candidate", str(out / "candidate_pairs.tsv"), "--test-dir", str(data / "test")], cwd=REPO)


if __name__ == "__main__":
    main()
