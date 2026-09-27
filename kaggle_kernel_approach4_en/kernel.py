"""Kaggle GPU kernel: approach 4 (cross-encoder), char retrieval, trained ONCE.
1. --local-validate on 60k held-out train entities (same entities as
   scripts/decoding_lab.py): prints the threshold sweep, saves the model and
   dumps validation scores for averaging with approach 2.
2. Test submission with that same model (--load-model), writing
   matching_results at several thresholds + raw test scores.
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/kaggle/working/repo")
MODEL = sys.argv[1] if len(sys.argv) > 1 else "distilbert-base-uncased"
COMMON = ["--retrieval", "char", "--model-name", MODEL, "--epochs", "1", "--batch-size", "64"]


def find_dir(marker: str) -> Path:
    hits = sorted(Path("/kaggle/input").rglob(marker))
    if not hits:
        raise FileNotFoundError(f"{marker} not found under /kaggle/input")
    return hits[0].parents[len(Path(marker).parts) - 1]


def main():
    code, data = find_dir("shared/char_blocking.py"), find_dir("train/train_source1.tsv")
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(code, REPO)
    # neither depends on torch, so this can't swap out Kaggle's CUDA build
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "anyascii", "sparse_dot_topn"], check=True)
    import torch
    print(f"torch {torch.__version__}, cuda: {torch.cuda.is_available()}, model: {MODEL}", flush=True)
    if not torch.cuda.is_available():
        sys.exit("no CUDA -- refusing to fine-tune on CPU")
    run = [sys.executable, "-u", "approaches/04_finetuned_pair_classifier/run.py", "--dataset-root", str(data), *COMMON]
    subprocess.run(run + ["--local-validate", "--max-train-entities", "100000", "--max-val-entities", "60000",
                          "--save-model", "/kaggle/working/model", "--dump-scores", "/kaggle/working/a4_val_scores.pkl"],
                   cwd=REPO, check=True)
    out = Path("/kaggle/working/output")
    subprocess.run(run + ["--split", "test", "--output-dir", str(out), "--load-model", "/kaggle/working/model",
                          "--dump-scores", "/kaggle/working/a4_test_scores.pkl",
                          "--threshold", "0.8", "0.7", "0.85", "0.9", "0.6"], cwd=REPO, check=True)
    for matching in sorted(out.glob("matching_results*.tsv")):
        print(f"validating {matching.name}", flush=True)
        subprocess.run([sys.executable, "utils/validate_submission.py", "--matching", str(matching),
                        "--candidate", str(out / "candidate_pairs.tsv"), "--test-dir", str(data / "test")], cwd=REPO)


if __name__ == "__main__":
    main()
