"""Kaggle CPU kernel: merge the 5 approach 2 shards, optionally averaged with
approach 4's top-8 scores, into submission files, one directory per variant,
each checked with utils/validate_submission.py."""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/kaggle/working/repo")
# name -> extra merge_shards.py args
VARIANTS = {
    "a2": ["--thresholds", "0.5", "0.6", "--noaddr-threshold", "0.3"],
    "ens": ["--thresholds", "0.5", "0.6", "--noaddr-threshold", "0.3", "--weight-b", "0.5", "B"],
    "ens_fr035": ["--thresholds", "0.5", "--noaddr-threshold", "0.3", "--weight-b", "0.5",
                  "--country-thresholds", "france=0.35", "B"],
}


def find(pattern):
    return sorted(Path("/kaggle/input").rglob(pattern))


def main():
    code = find("shared/char_blocking.py")[0].parents[1]
    data = find("test/test_source1.tsv")[0].parent
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(code, REPO)
    scores = [str(p) for p in find("a2_scores_*of5.pkl")]
    cands = [str(p) for p in find("output/candidate_pairs.tsv")]
    b = [str(p) for p in find("a4_scores_*.pkl")]
    print(scores, cands, b, flush=True)
    assert len(scores) == 5 and len(cands) == 5
    for name, extra in VARIANTS.items():
        if "B" in extra:
            if len(b) != 2:
                print(f"skip {name}: approach 4 scores missing", flush=True)
                continue
            extra = [x for x in extra if x != "B"] + ["--scores-b", *b]
        out = Path("/kaggle/working") / name
        subprocess.run([sys.executable, "scripts/merge_shards.py", "--scores", *scores, "--candidates", *cands,
                        "--test-dir", str(data), "--output-dir", str(out), *extra], cwd=REPO, check=True)
        subprocess.run([sys.executable, "utils/validate_submission.py", "--matching", str(out / "matching_results.tsv"),
                        "--candidate", str(out / "candidate_pairs.tsv"), "--test-dir", str(data)], cwd=REPO, check=True)
    # one candidate_pairs.tsv (identical across variants, ~540MB) is enough to download
    dirs = [Path("/kaggle/working") / n for n in VARIANTS if (Path("/kaggle/working") / n).exists()]
    for d in dirs[1:]:
        (d / "candidate_pairs.tsv").unlink(missing_ok=True)
    shutil.rmtree(REPO)


if __name__ == "__main__":
    main()
