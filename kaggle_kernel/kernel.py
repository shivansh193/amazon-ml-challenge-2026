"""Kaggle GPU kernel entry point for approaches 3 (embedding similarity) and
4 (fine-tuned cross-encoder) -- the two approaches whose matching model
actually benefits from a GPU, unlike approaches 1/2 which are pure CPU
pandas/rapidfuzz work.

Kaggle Datasets uploaded with --dir-mode zip are auto-extracted into their
natural directory structure under /kaggle/input -- there are no literal
.zip files to unpack. The code dataset needs a writable copy (output paths
are derived from the script's own file location, and /kaggle/input is
read-only); the ~3GB data dataset does NOT need copying since it's only
ever read, never written to.
"""
import subprocess
import sys
import shutil
from pathlib import Path

CODE_SRC = Path("/kaggle/input/amazon-ml-challenge-2026-code")
DATA_SRC = Path("/kaggle/input/amazon-ml-challenge-2026-data")  # read in place, never copied
REPO = Path("/kaggle/working/repo")


def unpack_code():
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(CODE_SRC, REPO)
    print(f"Copied code into {REPO}:")
    for p in sorted(REPO.rglob("*.py")):
        print(" ", p.relative_to(REPO))


def install_deps():
    # torch is already provided (GPU-matched) by the Kaggle image -- do not
    # reinstall it, just add what approaches 3/4 need on top of it.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "sentence-transformers", "faiss-cpu", "transformers", "datasets"],
        check=True,
    )


def find_mount(expected_name: str) -> Path:
    """Locate a dataset's mount point under /kaggle/input by exact or
    fuzzy name match, searching at ANY depth -- observed nesting has been
    inconsistent (sometimes /kaggle/input/<slug>, sometimes nested under an
    extra /kaggle/input/datasets/<owner>/<slug>), so don't assume a depth.
    """
    root = Path("/kaggle/input")
    all_dirs = [p for p in root.rglob("*") if p.is_dir()] if root.exists() else []
    print(f"All directories under {root} ({len(all_dirs)}):")
    for d in sorted(all_dirs):
        print(" ", d)

    exact = [d for d in all_dirs if d.name == expected_name]
    if exact:
        return exact[0]
    fuzzy = [d for d in all_dirs if expected_name in d.name or d.name in expected_name]
    if fuzzy:
        print(f"Using fuzzy match for {expected_name!r}: {fuzzy[0]}")
        return fuzzy[0]
    raise FileNotFoundError(f"No mount found for {expected_name!r} under {root}; see tree above")


def main():
    global CODE_SRC, DATA_SRC
    CODE_SRC = find_mount("amazon-ml-challenge-2026-code")
    DATA_SRC = find_mount("amazon-ml-challenge-2026-data")

    unpack_code()
    install_deps()

    print("\nData dataset contents:")
    for p in sorted(DATA_SRC.rglob("*")):
        if p.is_file():
            print(" ", p.relative_to(DATA_SRC), p.stat().st_size)

    sys.path.insert(0, str(REPO))
    result = subprocess.run(
        [
            sys.executable, str(REPO / "scripts" / "run_all_approaches.py"),
            "--only", "03_embedding_similarity", "04_finetuned_pair_classifier",
            "--dataset-root", str(DATA_SRC),
            "--local-validate",
        ],
        cwd=str(REPO),
    )

    for name in ["03_embedding_similarity", "04_finetuned_pair_classifier"]:
        log_path = REPO / "output" / name / "run.log"
        if log_path.exists():
            print(f"\n===== {name}/run.log =====")
            print(log_path.read_text())

    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
