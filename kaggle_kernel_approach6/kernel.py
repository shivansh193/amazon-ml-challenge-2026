"""Kaggle GPU run for approach 6 (approach 5 siamese retrieval + multilingual
cross-encoder rerank). Reuses approach 5's encoder.pt from that kernel's output.

Order: deps -> smoke run on a small train slice (fails in minutes, not hours)
-> full validate+test -> submission validator.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path("/kaggle/working/repo")
OUT = Path("/kaggle/working/output")
MINI = Path("/tmp/mini")


def find(marker: str) -> Path:
    hits = sorted(Path("/kaggle/input").rglob(marker))
    if not hits:
        raise FileNotFoundError(f"{marker} not found under /kaggle/input")
    return hits[0]


def install_faiss():
    """faiss-gpu if it imports and sees a GPU, else faiss-cpu. Neither touches torch."""
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.run(pip + ["anyascii", "rapidfuzz"], check=True)
    ok = subprocess.run(pip + ["faiss-gpu-cu12"]).returncode == 0 and subprocess.run(
        [sys.executable, "-c", "import faiss, sys; sys.exit(0 if faiss.get_num_gpus() > 0 else 1)"]).returncode == 0
    if not ok:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "faiss-gpu-cu12"])
        subprocess.run(pip + ["faiss-cpu"], check=True)
    print(f"faiss backend: {'gpu' if ok else 'cpu'}", flush=True)


def make_mini(data: Path):
    """2k matched + 500 singleton train entities, all their matches, 20k distractors per source."""
    r = lambda f: pd.read_csv(data / "train" / f"train_{f}.tsv", sep="\t", dtype=str, keep_default_na=False)
    gt, s1, s2, s3 = r("ground_truth"), r("source1"), r("source2"), r("source3")
    g = pd.concat([gt[gt.matched_entity_ids != ""].sample(2000, random_state=0),
                   gt[gt.matched_entity_ids == ""].sample(500, random_state=0)])
    m = set(g.matched_entity_ids.str.split(",").explode()) - {""}
    for split in ("train", "test"):
        d = MINI / split
        d.mkdir(parents=True, exist_ok=True)
        s1[s1.entity_id.isin(set(g.source1_entity_id))].to_csv(d / f"{split}_source1.tsv", sep="\t", index=False)
        for name, df in (("source2", s2), ("source3", s3)):
            pd.concat([df[df.entity_id.isin(m)], df.sample(20000, random_state=1)]).drop_duplicates(
                "entity_id").to_csv(d / f"{split}_{name}.tsv", sep="\t", index=False)
        if split == "train":
            g.to_csv(d / "train_ground_truth.tsv", sep="\t", index=False)


def main():
    # approach 5's kernel output also holds an older repo copy, so key on a file only this code has
    code = find("approaches/06_siamese_cross_rerank/run.py").parents[2]
    data = find("train/train_source1.tsv").parents[1]
    encoder = find("encoder.pt")
    print(f"code={code} data={data} encoder={encoder}", flush=True)
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(code, REPO)
    install_faiss()
    subprocess.run(["nvidia-smi", "-L"])
    import torch
    if not torch.cuda.is_available():
        sys.exit("no CUDA -- refusing to run BERT on CPU")

    run = [sys.executable, "-u", "approaches/06_siamese_cross_rerank/run.py", "--encoder-path", str(encoder)]
    # smoke: unit tests + a tiny end-to-end run, so a bug costs minutes instead of the whole budget
    subprocess.run([sys.executable, "approaches/05_embedding_ivf_jw/test_run.py"], cwd=REPO, check=True)
    make_mini(data)
    subprocess.run(run + ["--dataset-root", str(MINI), "--output-dir", "/tmp/mini_out", "--workdir", "/tmp/mini_work",
                          "--n-train", "1500", "--n-val", "800"], cwd=REPO, check=True)
    subprocess.run([sys.executable, "utils/validate_submission.py", "--matching", "/tmp/mini_out/matching_results.tsv",
                    "--candidate", "/tmp/mini_out/candidate_pairs.tsv", "--test-dir", str(MINI / "test")],
                   cwd=REPO, check=True)
    print("===== smoke run passed, starting the full run =====", flush=True)

    subprocess.run(run + ["--dataset-root", str(data), "--output-dir", str(OUT), "--workdir", "/tmp/approach6"],
                   cwd=REPO, check=True)
    subprocess.run([sys.executable, "utils/validate_submission.py", "--matching", str(OUT / "matching_results.tsv"),
                    "--candidate", str(OUT / "candidate_pairs.tsv"), "--test-dir", str(data / "test")], cwd=REPO)


if __name__ == "__main__":
    main()
