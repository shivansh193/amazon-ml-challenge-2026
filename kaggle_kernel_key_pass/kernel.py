"""Kaggle kernel: supplementary exact-key retrieval (scripts/key_candidates.py)
scored by approach 2 with the learned Indic name dictionary; the dumped scores
go into the dictionary merge via merge_shards.py --scores-extra."""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/kaggle/working/repo")


def find_dir(marker: str) -> Path:
    hits = sorted(Path("/kaggle/input").rglob(marker))
    return hits[0].parents[len(Path(marker).parts) - 1]


def main():
    code, data = find_dir("shared/char_blocking.py"), find_dir("train/train_source1.tsv")
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(code, REPO)
    for req in ["requirements-common.txt", "approaches/02_ml_classifier_features/requirements.txt"]:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / req)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sparse_dot_topn"], check=True)
    pairs = "/kaggle/working/key_pairs.tsv"
    subprocess.run([sys.executable, "-u", "scripts/key_candidates.py", "--dataset-root", str(data), "--out", pairs],
                   cwd=REPO, check=True)
    subprocess.run([sys.executable, "-u", "approaches/02_ml_classifier_features/run.py",
                    "--dataset-root", str(data), "--split", "test", "--output-dir", "/kaggle/working/keyout",
                    "--retrieval", "char", "--max-train-entities", "60000", "--name-dictionary",
                    "--candidates-file", pairs, "--dump-scores", "/kaggle/working/key_scores.pkl",
                    "--threshold", "0.5"], cwd=REPO, check=True)
    shutil.rmtree(REPO)


if __name__ == "__main__":
    main()
