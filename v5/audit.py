"""Inspect V4 validation archives offline. No scores, model weights or EEG required."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def distribution(first, rank):
    if (first.shape != rank.shape or first.shape[-1] != 200 or not np.all((first >= 0) & (first < 200))
            or not np.all((rank >= 1) & (rank <= 200)) or
            not np.array_equal(first == np.arange(200), rank == 1)):
        raise ValueError("验证排名和第一名记录不一致")
    counts = np.bincount(first.ravel(), minlength=200)
    hits = (rank == 1).reshape(-1, 200).sum(0)
    return dict(top1=float(100 * (rank == 1).mean()), top5=float(100 * (rank <= 5).mean()),
                top10_share_pct=float(100 * np.sort(counts)[-10:].sum() / first.size),
                max_predictions=int(counts.max()), never_hit=int((hits == 0).sum())), counts, hits


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(archive, folder):
    folder.mkdir(exist_ok=True, parents=True)
    with (Path(__file__).resolve().parents[1]/"v3/assets/train.csv").open(encoding="utf-8") as f:
        names = [row["concept"] for row in csv.DictReader(f)]
    overview, classes = [], []
    with ZipFile(archive) as z:
        stage = "expand" if "expand_summary.json" in z.namelist() else "screen-all"
        summary = json.loads(z.read(stage + "_summary.json"))
        for seed in summary["seeds"]:
            with np.load(io.BytesIO(z.read(f"split_{seed}.npz")), allow_pickle=False) as parts:
                val = parts["validation"]
            ids = np.random.default_rng(seed).permutation(1654)[:200]
            if not np.array_equal(val, ids[:,None]*10 + np.arange(10)):
                raise ValueError("验证概念与划分记录不一致")
            for variant in "ABCD":
                preds, ranks = [], []
                for sub in range(1, 11):
                    key = f"validation/sub-{sub:02d}/seed-{seed}/{variant}/"
                    meta = json.loads(z.read(key + "done.json"))
                    buf = z.read(key + "validation_ranks.npz")
                    if hashlib.sha256(buf).hexdigest() != meta["ranks_sha256"]:
                        raise ValueError(key)
                    with np.load(io.BytesIO(buf), allow_pickle=False) as a:
                        preds.append(a["first"])
                        ranks.append(a["rank"])
                first, rank = np.stack(preds), np.stack(ranks)
                if first.shape != (10,10,200):
                    raise ValueError("缺少验证轮次")
                stats, counts, hits = distribution(first, rank)
                if variant == "A":
                    control = rank
                changes = {}
                for k in (1,5):
                    changes[f"gained_{k}_vs_A"] = int(((rank<=k) & (control>k)).sum())
                    changes[f"lost_{k}_vs_A"] = int(((rank>k) & (control<=k)).sum())
                overview.append(dict(seed=seed, variant=variant, **stats, **changes))
                for c in np.argsort(-counts, kind="stable"):
                    classes.append(dict(seed=seed, variant=variant, concept=names[val[c,0]],
                                        true_count=100, predicted=counts[c], correct=hits[c],
                                        false_positive=counts[c]-hits[c]))
    save(folder/"validation_by_seed.csv", overview)
    save(folder/"validation_by_class.csv", classes)
    for v in "ABCD":
        values = [[r[k] for k in ("top1","top5","top10_share_pct")] for r in overview if r["variant"]==v]
        print(v, "Top-1 / Top-5 / 每种子最高频十类占比的均值 (%)", np.mean(values, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results_v5_audit"))
    args = parser.parse_args()
    audit(args.archive, args.out)
