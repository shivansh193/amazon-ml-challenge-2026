"""Kaggle CPU kernel: full-scale --local-validate for approaches 1 and 2
after the docs/DATA_PATTERNS_REPORT.md normalization/blocking fixes, to
measure the real impact against the established baselines (README.md):
approach 1 F_0.5=0.5240 @ threshold=0.82, approach 2 F_0.5=0.6274 @ 0.85.

No GPU needed -- approach 1 is pure pandas/rapidfuzz, approach 2's XGBoost
runs fine on CPU. Same code/data dataset layout as kaggle_kernel/kernel.py.
"""
import subprocess
import sys
import shutil
from pathlib import Path

CODE_SRC = Path("/kaggle/input/amazon-ml-challenge-2026-code")
DATA_SRC = Path("/kaggle/input/amazon-ml-challenge-2026-data")
REPO = Path("/kaggle/working/repo")


def unpack_code():
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(CODE_SRC, REPO)
    print(f"Copied code into {REPO}:")
    for p in sorted(REPO.rglob("*.py")):
        print(" ", p.relative_to(REPO))


def install_deps():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements-common.txt")],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "-r", str(REPO / "approaches" / "01_rule_based_fuzzy" / "requirements.txt")],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "-r", str(REPO / "approaches" / "02_ml_classifier_features" / "requirements.txt")],
        check=True,
    )
    import anyascii  # noqa: F401 -- fail loudly here, not mid-run, if missing
    print("anyascii import OK")


def find_mount(expected_name: str) -> Path:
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


def main():
    global CODE_SRC, DATA_SRC
    print_memory("kernel start")
    CODE_SRC = find_mount("amazon-ml-challenge-2026-code")
    DATA_SRC = find_mount("amazon-ml-challenge-2026-data")

    unpack_code()
    print_memory("after unpack_code")
    install_deps()
    print_memory("after install_deps")

    sys.path.insert(0, str(REPO))

    exit_codes = {}
    for name in ["01_rule_based_fuzzy", "02_ml_classifier_features"]:
        print(f"\n===== running {name} --local-validate =====")
        print_memory(f"before {name}")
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
    print("\nDone.")


if __name__ == "__main__":
    main()
