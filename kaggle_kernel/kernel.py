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
    # torch is already provided (GPU-matched) by the Kaggle image. A plain
    # `pip install sentence-transformers` lets pip's resolver decide it needs
    # a different torch to satisfy version constraints and silently swaps in
    # a generic (often CPU-only) wheel -- this is exactly what happened on a
    # prior run here: the embedding step ran for hours with no result, while
    # a local benchmark on a much weaker laptop GPU cleared the same amount
    # of work in under an hour. --no-deps on the torch-adjacent packages
    # keeps Kaggle's existing torch untouched; faiss-cpu/datasets don't
    # depend on torch so install normally.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps",
         "sentence-transformers", "transformers"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "faiss-cpu", "datasets"],
        check=True,
    )

    import torch
    print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA not available after installing deps -- torch was likely "
            "replaced by pip. Failing loudly instead of silently running on "
            "CPU for hours."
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


def print_memory(label: str):
    print(f"\n--- memory at: {label} ---")
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(("MemTotal", "MemFree", "MemAvailable", "SwapTotal")):
                    print(" ", line.strip())
    except Exception as e:
        print("  (could not read /proc/meminfo)", e)
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free",
                                  "--format=csv"], capture_output=True, text=True, timeout=10)
        print("  GPU:", result.stdout.strip().replace("\n", " | "))
    except Exception as e:
        print("  (could not query nvidia-smi)", e)


def main():
    global CODE_SRC, DATA_SRC
    print_memory("kernel start")
    CODE_SRC = find_mount("amazon-ml-challenge-2026-code")
    DATA_SRC = find_mount("amazon-ml-challenge-2026-data")

    unpack_code()
    print_memory("after unpack_code")
    install_deps()
    print_memory("after install_deps")

    print("\nData dataset contents:")
    for p in sorted(DATA_SRC.rglob("*")):
        if p.is_file():
            print(" ", p.relative_to(DATA_SRC), p.stat().st_size)

    sys.path.insert(0, str(REPO))

    # Run SEQUENTIALLY, not via scripts/run_all_approaches.py's parallel
    # launch: each approach independently loads the full ~1.3GB of training
    # DataFrames via its own load_split() call. Running both at once nearly
    # doubles peak memory before either gets to the real work -- measured:
    # this OOM-killed (exit -9) both processes on the previous attempt,
    # within seconds of model-weight loading, well before any embedding or
    # training actually started.
    exit_codes = {}
    for name in ["03_embedding_similarity", "04_finetuned_pair_classifier"]:
        print(f"\n===== running {name} =====")
        print_memory(f"before {name}")
        out_dir = REPO / "output" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [
                sys.executable, "-u", str(REPO / "approaches" / name / "run.py"),
                "--dataset-root", str(DATA_SRC),
                "--local-validate",
            ],
            cwd=str(REPO),
        )
        exit_codes[name] = result.returncode
        print(f"===== {name} exit code: {result.returncode} =====")
        print_memory(f"after {name}")

    failed = [n for n, c in exit_codes.items() if c != 0]
    if failed:
        print(f"\n{len(failed)} approach(es) failed: {failed}")
        sys.exit(1)
    print("\nBoth approaches completed.")


if __name__ == "__main__":
    main()
