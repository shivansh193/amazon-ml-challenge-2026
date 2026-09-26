"""Kaggle GPU run for approach 5: validate (fine-tune mBERT on 80% of train,
grid-search K / weights / threshold on the other 20%), then reuse that model
and those params on the test split and run the submission validator."""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/kaggle/working/repo")
PARAMS_DIR = Path("/kaggle/working/approach5")  # encoder.pt + params.json, kept as kernel output
OUT = Path("/kaggle/working/output")
WORK = Path("/tmp/approach5")  # fp16 embedding memmaps, not kept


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
    # faiss-cpu / anyascii / rapidfuzz have no torch dependency, so Kaggle's CUDA torch stays put
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu", "anyascii", "rapidfuzz"], check=True)
    subprocess.run(["nvidia-smi", "-L"])
    subprocess.run(["df", "-h", "/tmp", "/kaggle/working"])

    import torch
    if not torch.cuda.is_available():
        sys.exit("no CUDA -- refusing to fine-tune BERT on CPU")

    run = [sys.executable, "-u", "approaches/05_embedding_ivf_jw/run.py", "--dataset-root", str(data),
           "--workdir", str(WORK)]
    subprocess.run(run + ["--local-validate", "--output-dir", str(PARAMS_DIR)], cwd=REPO, check=True)
    shutil.rmtree(WORK, ignore_errors=True)  # free the train embeddings before encoding test
    subprocess.run(run + ["--split", "test", "--output-dir", str(OUT),
                          "--encoder-path", str(PARAMS_DIR / "encoder.pt"),
                          "--params", str(PARAMS_DIR / "params.json")], cwd=REPO, check=True)
    subprocess.run([sys.executable, "utils/validate_submission.py", "--matching", str(OUT / "matching_results.tsv"),
                    "--candidate", str(OUT / "candidate_pairs.tsv"), "--test-dir", str(data / "test")], cwd=REPO)


if __name__ == "__main__":
    main()
