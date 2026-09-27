"""Kaggle CPU kernel for scripts/measure_char_blocking.py: char-retrieval variants
retrieval recall on the blocking-recall validation sample. No
training, CPU only -- keeps the heavy pass off the local machine.
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/kaggle/working/repo")


def find_mount(expected_name: str) -> Path:
    root = Path("/kaggle/input")
    dirs = [p for p in root.rglob("*") if p.is_dir()]
    exact = [d for d in dirs if d.name == expected_name]
    if exact:
        return exact[0]
    fuzzy = [d for d in dirs if expected_name in d.name]
    if fuzzy:
        return fuzzy[0]
    raise FileNotFoundError(f"no mount for {expected_name!r}: {sorted(map(str, dirs))[:50]}")


def main():
    code_src = find_mount("amazon-ml-challenge-2026-code")
    data_src = find_mount("amazon-ml-challenge-2026-data")
    print(f"code: {code_src}\ndata: {data_src}", flush=True)

    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(code_src, REPO)

    for req in ["requirements-common.txt", "approaches/02_ml_classifier_features/requirements.txt"]:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / req)], check=True)
    # fast top-k sparse matmul; the script falls back to scipy if this fails
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sparse_dot_topn"])

    result = subprocess.run(
        [
            sys.executable, "-u", str(REPO / "scripts" / "measure_char_blocking.py"),
            "--dataset-root", str(data_src),
            "--max-df", "0.1", "--query-keep", "15", "--reverse-k", "1", "--s1-sample-only",
        ],
        cwd=str(REPO),
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
