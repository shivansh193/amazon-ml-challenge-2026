"""Kaggle CPU kernel: one shard of approach 2 (+ learned Indic name dictionary) test submission (validated
0.9509: char retrieval max_df 0.03 + targeted passes, 34 features, 60k training
entities). Shard index comes from the kernel title suffix; merge the shards'
dumped scores with scripts/merge_shards.py.
"""
import shutil
import subprocess
import sys
from pathlib import Path

SHARD = "2/4"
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
    out = Path("/kaggle/working/output")
    subprocess.run([sys.executable, "-u", "approaches/02_ml_classifier_features/run.py",
                    "--dataset-root", str(data), "--split", "test", "--output-dir", str(out),
                    "--retrieval", "char", "--max-train-entities", "60000", "--shard", SHARD,
                    "--dump-scores", f"/kaggle/working/a2_scores_{SHARD.replace('/', 'of')}.pkl",
                    "--threshold", "0.8", "--name-dictionary"], cwd=REPO, check=True)


if __name__ == "__main__":
    main()
