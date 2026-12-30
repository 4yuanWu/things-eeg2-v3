"""V5 calibration on frozen V4 validation checkpoints. No refit or test commands."""
import argparse
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.multiprocessing import spawn

from audit import distribution, save
from calibration import GRID, PRIMARY, adjusted, rankings, reference_bias

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v4"))
import pipeline as v4
from training import SpatialDecoder, atomic, digest, load, prepare, read, ready, split_indices
from eeg_data import formal, image_features

OUT = HERE.parent/"results_v5_calibration"


def inputs(seeds):
    if read(v4.ROOT/"identity.json") != v4.identity():
        raise ValueError("V4 源码、配置或数据版本与原实验不符")
    for seed in seeds:
        tr,val = split_indices(seed)
        with np.load(v4.ROOT/f"split_{seed}.npz", allow_pickle=False) as split:
            if not np.array_equal(tr,split["train"]) or not np.array_equal(val,split["validation"]):
                raise ValueError(f"V4 划分不符 seed={seed}")
    missing = [name for _,_,_,name in v4.grid(seeds,v4.VARIANTS)
               if not (v4.ROOT/"validation"/name/"best.pt").is_file()]
    if missing:
        raise FileNotFoundError(f"缺 {len(missing)} 份验证权重，例如 results_v4/validation/{missing[0]}/best.pt。"
                                "请使用原训练目录，不能代入 refit 权重或仅用回传包。")
    v4.preflight()


def archive_npz(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


@torch.inference_mode()
def encode(model, x):
    return torch.cat([model(batch) for batch in x.split(128)])


@torch.inference_mode()
def replay(source, dest, data, seed, variant, device):
    start = time.perf_counter()
    if not ready(source):
        raise FileNotFoundError(source)
    meta = read(source/"done.json")
    stamp = dict(weights=meta["sha256"], ranks=meta["ranks_sha256"])
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/"predictions.npz"
    if (dest/"done.json").exists():
        record = read(dest/"done.json")
        if record["source"] != stamp or digest(path) != record["sha256"]:
            raise ValueError(f"校准记录或原权重改变 {dest}")
        return
    state = load(source/"best.pt","cpu")
    if (state["refit"] or state["seed"] != seed or state["variant"] != variant
            or state["epoch"] != meta["best_epoch"]
            or any(not torch.equal(state[k],data[k]) for k in ("mu","sd"))):
        raise ValueError(f"不是对应验证权重或训练统计不符 {source}")
    model = SpatialDecoder(63,250,rms=False)
    model.load_state_dict(state["model"])
    model.eval().to(device)
    centers = data["centers"]
    query = encode(model,data["q"]).reshape(10,200,-1)
    raw = torch.bmm(query, centers.transpose(1,2))
    raw_rank, raw_first = rankings(raw)
    with np.load(source/"validation_ranks.npz", allow_pickle=False) as saved:
        rank_diff = int(np.count_nonzero(raw_rank != saved["rank"]))
        first_diff = int(np.count_nonzero(raw_first != saved["first"]))
        hit_diff = sum(np.count_nonzero((raw_rank<=k) != (saved["rank"]<=k)) for k in (1,5))
    if hit_diff or first_diff:
        raise ValueError(f"原始命中或首选类别复验不一致 {source}，检查设备和运行环境")
    bias = reference_bias(encode(model,data["x"]), centers)
    rows = {"rank_raw":raw_rank, "first_raw":raw_first}
    for k,values in bias.items():
        rows[f"bias_{k}"] = values.cpu().numpy()
    for setting in GRID:
        if setting != "raw":
            rows["rank_"+setting], rows["first_"+setting] = rankings(adjusted(raw,bias,setting))
    archive_npz(path, **rows)
    atomic(dest/"done.json",dict(source=stamp, sha256=digest(path), seconds=time.perf_counter()-start,
                                rank_diff=rank_diff, first_diff=first_diff, hit_diff=int(hit_diff)))
    print("completed",dest.relative_to(OUT),flush=True)


def worker(rank, count, seeds):
    torch.set_num_threads(3)
    torch.cuda.set_device(rank)
    device = torch.device("cuda",rank)
    images = image_features(v4.DATA)
    for subject in v4.jobs(rank,count):
        eeg = formal(v4.DATA,subject,test=False)
        for seed in seeds:
            data = prepare(eeg,images,None,seed,device)
            for variant in v4.VARIANTS:
                name = v4.key(subject,seed,variant)
                replay(v4.ROOT/"validation"/name, OUT/"runs"/name, data, seed, variant, device)
            del data
        del eeg


def describe(runs):
    fields = ("top1","top5","top10_share_pct","max_predictions","never_hit","delta1_pp","delta5_pp")
    result = {k: float(np.mean([r[k] for r in runs])) for k in fields}
    for k in (1,5):
        for action in ("gained","lost"):
            name = f"top{k}_{action}"
            result[name] = sum(r[name] for r in runs)
    return result


def summarize(seeds, stage):
    runs, subjects, per_seed, classes, pooled_rows = [], [], [], [], []
    for seed in seeds:
        val_ids = split_indices(seed)[1][:,0]//10
        for variant in v4.VARIANTS:
            pooled = {}
            for sub in v4.SUBJECTS:
                folder = OUT/"runs"/v4.key(sub,seed,variant)
                with np.load(folder/"predictions.npz",allow_pickle=False) as batch:
                    base = batch["rank_raw"]
                    for setting in GRID:
                        rank, first = batch["rank_"+setting], batch["first_"+setting]
                        stats, predicted, correct = distribution(first, rank)
                        if setting in ("raw",PRIMARY):
                            pooled.setdefault(setting,np.zeros((2,200),dtype=int))
                            pooled[setting] += np.stack([predicted,correct])
                        for k in (1,5):
                            gains = int(((rank<=k) & (base>k)).sum())
                            losses = int(((rank>k) & (base<=k)).sum())
                            stats[f"top{k}_gained"] = gains
                            stats[f"top{k}_lost"] = losses
                            stats[f"delta{k}_pp"] = 100*(gains-losses)/rank.size
                        runs.append(dict(subject=sub,seed=seed,variant=variant,setting=setting,**stats))
            for setting,(predicted,correct) in pooled.items():
                pooled_rows.append(dict(seed=seed,variant=variant,setting=setting,
                                        top10_share_pct=float(100*np.sort(predicted)[-10:].sum()/predicted.sum()),
                                        max_predictions=int(predicted.max()),never_hit=int((correct==0).sum())))
                for i in range(200):
                    classes.append(dict(seed=seed,variant=variant,setting=setting,local_class=i,
                                        concept_row=int(val_ids[i]),
                                        true_count=10*len(v4.SUBJECTS),predicted=predicted[i],correct=correct[i],
                                        false_positive=predicted[i]-correct[i]))
    totals = []
    for variant in v4.VARIANTS:
        for setting in GRID:
            group = [r for r in runs if (r["variant"],r["setting"]) == (variant,setting)]
            label = dict(variant=variant,setting=setting)
            for seed in seeds:
                per_seed.append(dict(**label,seed=seed,**describe([r for r in group if r["seed"]==seed])))
            by_subject = []
            for sub in v4.SUBJECTS:
                own = [r for r in group if r["subject"]==sub]
                stats = describe(own)
                for k in (1,5):
                    stats[f"seed_sd_top{k}"] = (float(np.std([r[f"top{k}"] for r in own],ddof=1))
                                                if len(seeds)>1 else None)
                by_subject.append(dict(**label,subject=sub,**stats))
            subjects.extend(by_subject)
            avg = describe(group)
            for k in (1,5):
                avg[f"subject_sd_top{k}"] = float(np.std([r[f"top{k}"] for r in by_subject],ddof=1))
                avg[f"subjects_up_top{k}"] = sum(r[f"delta{k}_pp"] > 1e-7 for r in by_subject)
            avg["subjects_both_up"] = sum(min(r["delta1_pp"],r["delta5_pp"])>1e-7 for r in by_subject)
            totals.append(dict(**label,**avg))
    for name,rows in (("runs",runs),("subjects",subjects),("seeds",per_seed),("classes",classes),("grid",totals)):
        save(OUT/f"{stage}_{name}.csv",rows)
    save(OUT/f"{stage}_pooled.csv",pooled_rows)
    main = {r["setting"]:r for r in totals if r["variant"]=="D" and r["setting"] in ("raw",PRIMARY)}
    summary = dict(seeds=seeds, primary=PRIMARY, D=main, validation_only=True, tasks=len(runs)//len(GRID))
    atomic(OUT/f"{stage}_summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def pack(stage, seeds):
    target = OUT.parent/f"v5_calibration_{stage}_return.zip"
    files = [OUT/"identity.json", *sorted(OUT.glob(stage+"_*"))]
    for _,_,_,name in v4.grid(seeds,v4.VARIANTS):
        files.extend(OUT/"runs"/name/f for f in ("done.json","predictions.npz"))
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path,path.relative_to(OUT).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise IOError("回传文件损坏")
    tmp.replace(target)
    print("回传文件",target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("screen","expand"))
    parser.add_argument("--gpus",type=int,choices=(1,2),default=2)
    args = parser.parse_args()
    seeds = v4.SEEDS[:1] if args.stage=="screen" else v4.SEEDS
    inputs(seeds)
    if torch.cuda.device_count() < args.gpus:
        raise SystemExit("可见 CUDA 卡不足，单卡可加 --gpus 1")
    OUT.mkdir(exist_ok=True)
    sources = {f:v4.file_id(HERE/f) for f in ("audit.py","calibration.py","calibrate.py")}
    policy = dict(v4=v4.identity(),sources=sources,primary=PRIMARY,grid={k:list(v) for k,v in GRID.items()})
    v4.lock(OUT/"identity.json",policy)
    start = time.perf_counter()
    env = dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
               cuda=torch.version.cuda,devices=[torch.cuda.get_device_name(i) for i in range(args.gpus)])
    spawn(worker,args=(args.gpus,seeds),nprocs=args.gpus,join=True)
    summarize(seeds,args.stage)
    atomic(OUT/f"{args.stage}_environment.json",dict(**env,seconds=time.perf_counter()-start))
    pack(args.stage,seeds)


if __name__=="__main__":
    main()
