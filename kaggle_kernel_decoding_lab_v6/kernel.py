"""Kaggle CPU kernel for scripts/decoding_lab.py: score approach 2 once on a
held-out train slice, save the scores to /kaggle/working (downloadable), and
print the R0 miss-type breakdown and R3 margin-gating sweep.

CPU only: approach 2's XGBoost doesn't need a GPU, and this keeps the heavy
blocking pass off the local machine.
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
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sparse_dot_topn"])

    result = subprocess.run(
        [
            sys.executable, "-u", str(REPO / "scripts" / "decoding_lab.py"),
            "--dataset-root", str(data_src),
            "--out", "/kaggle/working/decoding_lab_scores_v6.pkl", "--retrieval", "char", "--name-dictionary",
        ],
        cwd=str(REPO),
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
