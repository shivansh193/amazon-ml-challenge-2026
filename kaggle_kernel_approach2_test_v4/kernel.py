"""Kaggle CPU kernel: approach 2 test submission with char-trigram retrieval
(--retrieval char). Writes matching_results at several thresholds -- pick the
file using the decoding-lab-char validation sweep -- and runs the organizer's
format checker on each.
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/kaggle/working/repo")
THRESHOLDS = ["0.7", "0.5", "0.6", "0.65", "0.75", "0.8", "0.85"]


def find_dir(marker: str) -> Path:
    hits = sorted(Path("/kaggle/input").rglob(marker))
    if not hits:
        raise FileNotFoundError(f"{marker} not found under /kaggle/input")
    return hits[0].parents[len(Path(marker).parts) - 1]


def main():
    code = find_dir("shared/char_blocking.py")
    data = find_dir("train/train_source1.tsv")
    print(f"code={code} data={data}", flush=True)
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(code, REPO)
    for req in ["requirements-common.txt", "approaches/02_ml_classifier_features/requirements.txt"]:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / req)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sparse_dot_topn"])

    out = Path("/kaggle/working/output")
    subprocess.run(
        [sys.executable, "-u", "approaches/02_ml_classifier_features/run.py",
         "--dataset-root", str(data), "--split", "test", "--output-dir", str(out),
         "--retrieval", "char", "--max-train-entities", "200000", "--dump-scores", "/kaggle/working/a2_test_scores.pkl",
         "--threshold", *THRESHOLDS],
        cwd=REPO, check=True,
    )
    for matching in sorted(out.glob("matching_results*.tsv")):
        print(f"validating {matching.name}", flush=True)
        subprocess.run([sys.executable, "utils/validate_submission.py", "--matching", str(matching),
                        "--candidate", str(out / "candidate_pairs.tsv"), "--test-dir", str(data / "test")],
                       cwd=REPO)


if __name__ == "__main__":
    main()
