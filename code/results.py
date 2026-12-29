"""Top-k 和宏平均 F1 以百分数报告，P-R 使用 200×200 个一对其余的二元判断。"""
import csv
import json
import numpy as np


def metrics(scores):
    if scores.shape != (200,200) or not np.isfinite(scores).all():
        raise ValueError("应为有限的 200×200 相似度矩阵")
    labels = np.arange(200)
    order = np.argsort(-scores, axis=1, kind="stable")
    pred = order[:, 0]
    correct = (pred == labels)
    counts = np.bincount(pred, minlength=len(labels))
    return dict(top1=100*correct.mean(), top5=100*(order[:, :5]==labels[:, None]).any(1).mean(),
                macro_f1=100*np.mean(2*correct/(1+counts)))


def precision_recall(scores):
    flat = scores.ravel()
    idx = np.argsort(-flat, kind="stable")
    positives = np.eye(len(scores), dtype=int).ravel()[idx].cumsum()
    # 相同预测分数必须共用阈值。
    end = np.flatnonzero(np.r_[np.diff(flat[idx]) != 0, True])
    return positives[end]/len(scores), positives[end]/(end+1)


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(root, cfg, test=False, partial=False):
    rows, curves, histories = [], [], {}
    for sub in cfg["subjects"]:
        for seed in cfg["seeds"]:
            for variant in cfg["variants"]:
                path = root / f"sub-{sub:02d}" / f"seed-{seed}" / variant
                if partial and not (path/"done.json").exists():
                    continue
                done = json.loads((path/"done.json").read_text())
                r = dict(subject=sub, seed=seed, variant=variant, params=done["params"],
                         epoch=done["best_epoch"], train_seconds=done["train_seconds"])
                if test:
                    matrix = np.load(path/"scores.npy", allow_pickle=False)
                    r.update(metrics(matrix))
                    if variant == "full":
                        rec, prec = precision_recall(matrix)
                        grid = np.arange(1,201)/200
                        curves.append(prec[np.searchsorted(rec, grid)])
                else:
                    r.update({k: v for k,v in done["validation"].items() if k.startswith("val_")})
                    if len(cfg["subjects"]) == 1:
                        histories[variant] = json.loads((path/"history.json").read_text())
                rows.append(r)
    prefix = "test" if test else "validation"
    table(root/f"{prefix}_runs.csv", rows)
    if partial:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if histories:
        fig, axs = plt.subplots(1,2, figsize=(10,4), layout="constrained")
        for ax, key, title in zip(axs, ["loss", "val_loss"], ["Training objective","Validation cross-entropy"]):
            for name,h in histories.items():
                ax.plot([a["epoch"] for a in h],[a[key] for a in h],marker="o",label=name)
            ax.set(title=title, xlabel="Epoch", xticks=range(1,cfg["epochs"]+1))
        fig.suptitle("Development only | " + root.name + " | Validation on 200 held-out training classes")
        axs[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02,0.5))
        fig.savefig(root/"diagnostic.png", dpi=150)
        plt.close(fig)
    if not test:
        return
    by_sub, overall = [], []
    for variant in cfg["variants"]:
        group = [r for r in rows if r["variant"] == variant]
        result = dict(variant=variant, params=group[0]["params"],
                      train_hours=sum(r["train_seconds"] for r in group)/3600)
        for sub in cfg["subjects"]:
            items = [r for r in group if r["subject"]==sub]
            item = dict(variant=variant, subject=sub)
            for key in ("top1","top5","macro_f1"):
                values = [r[key] for r in items]
                item[key] = float(np.mean(values))
                item[key+"_seed_sd"] = float(np.std(values, ddof=1))
            by_sub.append(item)
        for key in ("top1","top5","macro_f1"):
            vals = [a[key] for a in by_sub if a["variant"]==variant]
            result[key] = float(np.mean(vals))
            result[key+"_subject_sd"] = float(np.std(vals, ddof=1))
        result["delta_top1_pp"] = result["top1"]-15.6
        result["delta_top5_pp"] = result["top5"]-42.8
        result["exceeds_both"] = round(result["top1"],8)>15.6 and round(result["top5"],8)>42.8
        overall.append(result)
    table(root/"test_subjects.csv", by_sub)
    table(root/"test_summary.csv", overall)
    precision = np.mean(curves,axis=0)
    table(root/"pr.csv", [dict(recall=r,precision=p) for r,p in zip(grid,precision)])
    fig, ax = plt.subplots(figsize=(6,4),layout="constrained")
    ax.plot(grid, precision, label="Full model")
    ax.axhline(1/200, ls="--", color="gray", label="Chance")
    ax.set(xlabel="Recall",ylabel="Mean micro precision",title="200-way retrieval")
    ax.legend()
    fig.savefig(root/"pr.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax, key, base in zip(axes, ["top1","top5"],[15.6,42.8]):
        ax.bar([r["variant"] for r in overall],[r[key] for r in overall],
               yerr=[r[key+"_subject_sd"] for r in overall],capsize=3,color="#237886")
        ax.axhline(base,ls="--",color="#b94a22",label="NICE-GA")
        ax.set(ylabel=key+" (%)")
        ax.legend()
    fig.savefig(root/"ablation.png",dpi=180)
    plt.close(fig)
