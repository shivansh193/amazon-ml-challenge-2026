"""Kaggle GPU run of approach 5 v3 = v2 + each S1's top-5 char-trigram TF-IDF
candidates unioned with the dense IVF candidates (retrieval-ceiling push),
validated on a 120k-entity val subset. Reuses v2's saved embeddings when this
kernel is given v2's output. v2 notes: Euclidean IVF over 16*sqrt(N) Voronoi cells
(256 k-means points per cell, nprobe 256), finer threshold search, relative
margin + per-country thresholds tuned from a precision/recall breakdown.
Reuses approach 5's fine-tuned encoder.pt and SAVES all embeddings to
/kaggle/working/emb (kernel output) so a later retune can skip encoding.

Order: deps -> smoke (unit tests + tiny end-to-end) -> full validate -> test -> validator.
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
    # approach 5's kernel output also holds an older repo copy, so key on a file only the new code has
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

    run = [sys.executable, "-u", "approaches/05_embedding_ivf_jw/run.py", "--encoder-path", str(encoder)]
    params_dir = Path("/kaggle/working/approach5_v3")
    # reuse a previous run's saved embeddings if this kernel was given one as input
    prev = sorted(Path("/kaggle/input").rglob("emb/train_other.npy"))
    emb = Path("/kaggle/working/emb")
    if prev:
        shutil.copytree(prev[0].parent, emb, dirs_exist_ok=True)
        print(f"copied saved embeddings from {prev[0].parent}", flush=True)
    run += ["--reuse-embeddings", "--char-union", "5", "--n-val", "120000"]

    def pipeline(root, params_out, out, work):
        subprocess.run(run + ["--dataset-root", str(root), "--local-validate", "--output-dir", str(params_out),
                              "--workdir", work], cwd=REPO, check=True)
        subprocess.run(run + ["--dataset-root", str(root), "--split", "test", "--output-dir", str(out),
                              "--workdir", work, "--params", str(Path(params_out) / "params.json")],
                       cwd=REPO, check=True)
        subprocess.run([sys.executable, "utils/validate_submission.py", "--matching", str(Path(out) / "matching_results.tsv"),
                        "--candidate", str(Path(out) / "candidate_pairs.tsv"), "--test-dir", str(Path(root) / "test")],
                       cwd=REPO, check=True)

    subprocess.run([sys.executable, "approaches/05_embedding_ivf_jw/test_run.py"], cwd=REPO, check=True)
    make_mini(data)
    pipeline(MINI, "/tmp/mini_params", "/tmp/mini_out", "/tmp/mini_work")
    shutil.rmtree("/tmp/mini_work", ignore_errors=True)
    print("===== smoke run passed, starting the full run =====", flush=True)
    pipeline(data, params_dir, OUT, str(emb))  # embeddings stay in /kaggle/working/emb as kernel output


if __name__ == "__main__":
    main()
