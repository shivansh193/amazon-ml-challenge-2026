import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/kaggle/working/repo")


def find(pattern: str) -> list[Path]:
    return sorted(Path("/kaggle/input").rglob(pattern))


def setup():
    code = find("shared/char_blocking.py")[0].parents[1]
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(code, REPO)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "anyascii", "sparse_dot_topn"], check=True)
    return find("test/test_source1.tsv")[0].parents[1]


SHARDS = [0, 1, 2]


def main():
    data = setup()
    pkls = [str(p) for i in SHARDS for p in find(f"a2_scores_{i}of5.pkl")]
    model = find("model/config.json")[0].parent if find("model/config.json") else find("model/*")[0].parent
    print(f"shards {SHARDS}: {pkls}", flush=True)
    print(f"model: {model}", flush=True)
    top = "/kaggle/working/top8.tsv"
    subprocess.run([sys.executable, "scripts/topk_candidates.py", "--scores", *pkls, "--k", "8", "--out", top],
                   cwd=REPO, check=True)
    tag = "_".join(map(str, SHARDS))
    subprocess.run([sys.executable, "-u", "approaches/04_finetuned_pair_classifier/run.py",
                    "--dataset-root", str(data), "--split", "test", "--output-dir", "/kaggle/working/out",
                    "--load-model", str(model), "--candidates-file", top, "--batch-size", "128",
                    "--dump-scores", f"/kaggle/working/a4_scores_{tag}.pkl", "--threshold", "0.8"],
                   cwd=REPO, check=True)


if __name__ == "__main__":
    main()
