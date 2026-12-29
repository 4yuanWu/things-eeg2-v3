"""V4 双卡分阶段运行。screen 和 expand 仅验证。refit 按锁定轮次重训。test 仅评估冻结模型。"""
import argparse
import json
import os
import platform
import shutil
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.multiprocessing import spawn
from training import (BASE, HERE, CONFIG, SpatialDecoder, atomic, digest, fit, load, evaluate,
                      prepare, read, ready, split_indices, validation_ranks)
from teacher import teacher_cache
from eeg_data import DATA as DEFAULT_DATA, formal, image_features
from autodl_setup import FILES
from results import metrics, table

ROOT = BASE/"results_v4"
DATA = Path(os.environ.get("V4_DATA", os.environ.get("V3_DATA", DEFAULT_DATA))).expanduser().resolve()
SUBJECTS, SEEDS, VARIANTS = (CONFIG[k] for k in ("subjects","seeds","variants"))


def preflight(test=False):
    split = "test" if test else "training"
    image_features(DATA, test=test)
    missing = []
    for sub in SUBJECTS:
        name = f"Preprocessed_data_250Hz/sub-{sub:02d}/preprocessed_eeg_{split}.npy"
        cache = DATA/"averages"/f"{sub:02d}_{split}_{FILES[name][1][:16]}.npy"
        if not cache.is_file() and not (DATA/name).is_file():
            missing.append(name)
    if missing:
        raise FileNotFoundError(f"请用 V4_DATA 指定原 data 目录。{DATA} 缺 {len(missing)} 份数据，如 {missing[0]}")


def file_id(path):
    if path.suffix == ".csv":
        return digest(path)
    from hashlib import sha256
    return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def identity():
    paths = [HERE/n for n in ("pipeline.py","training.py","losses.py","teacher.py","config.json")]
    paths += [BASE/"v2/engine.py", BASE/"v3/prepare_text.py", BASE/"v3/assets/train.csv"]
    paths += [BASE/"code"/n for n in ("autodl_setup.py","eeg_data.py","run.py","model.py","results.py")]
    return dict(config=CONFIG, files={p.relative_to(BASE).as_posix():file_id(p) for p in paths},
                data={k:v[1] for k,v in FILES.items()})


def lock(path, value):
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f"与已锁定记录不符 {path}，请检查代码、权重和配置")
    else:
        atomic(path,value)


def key(sub, seed, variant):
    return f"sub-{sub:02d}/seed-{seed}/{variant}"


def jobs(rank, count):
    return SUBJECTS[rank*len(SUBJECTS)//count:(rank+1)*len(SUBJECTS)//count]


def grid(seeds, variants=VARIANTS):
    for sub in SUBJECTS:
        for seed in seeds:
            for v in variants:
                yield sub,seed,v,key(sub,seed,v)


def compatible_v3(directory, seed):
    """Accept only the same image-only training protocol and the exact split."""
    if not (directory/"identity.json").is_file() or not (directory/f"split_{seed}.npz").is_file():
        return False
    old = read(directory/"identity.json")
    cfg = read(BASE/"v3/config.json")
    common = ("subjects","seeds","batch","lr","betas","epochs","patience",
              "temperature","evaluation","selection")
    if old["config"] != cfg or any(cfg[k] != CONFIG[k] for k in common):
        return False
    files = [BASE/"v3"/name for name in ("pipeline.py","training.py","prepare_text.py","config.json")]
    files += [BASE/"v2/engine.py"]
    files += [BASE/"code"/name for name in ("autodl_setup.py","eeg_data.py","run.py","model.py","results.py")]
    if old["files"] != {p.relative_to(BASE).as_posix():digest(p) for p in files}:
        return False
    if old["data"] != {k:v[1] for k,v in FILES.items()}:
        return False
    tr,val = split_indices(seed)
    with np.load(directory/f"split_{seed}.npz",allow_pickle=False) as saved:
        return np.array_equal(saved["train"],tr) and np.array_equal(saved["validation"],val)


def reuse_control(source, target, data, seed):
    # 回传包带 done.json 和日志，不带 best.pt。这种情况正常重训 A。
    if (target/"resume.pt").exists() or not (source/"best.pt").is_file():
        return False
    if not (source/"history.json").is_file() or not ready(source):
        return False
    meta = read(source/"done.json")
    state = load(source/"best.pt","cpu")
    if (state["refit"] or state["variant"] != "A" or state["seed"] != seed
            or state["epoch"] != meta["best_epoch"] or meta["text_weight"] or meta["channel_drop"]
            or not torch.equal(state["mu"],data["mu"]) or not torch.equal(state["sd"],data["sd"])):
        return False
    model = SpatialDecoder(*data["x"].shape[1:],rms=False).to(data["x"].device)
    model.load_state_dict(state["model"])
    validation = evaluate(model,data)
    if any(not np.isclose(val,meta["validation"][k],atol=1e-5,rtol=0) for k,val in validation.items()):
        return False
    target.mkdir(exist_ok=True,parents=True)
    for file in ("history.json","best.pt"):
        shutil.copyfile(source/file,target/file)
    meta.update(source="V3-A replayed",prototype_weight=0.,teacher_weight=0.,
                ranks_sha256=validation_ranks(model,data,target))
    atomic(target/"done.json",meta)
    print("已复验并复用",source,flush=True)
    return True


def training_worker(rank, count, root, seeds, variants, epochs, teacher_hash, reuse_seeds):
    torch.cuda.set_device(rank)
    torch.set_num_threads(3)
    device = torch.device("cuda",rank)
    images = image_features(DATA)
    teacher = teacher_cache(DATA, expected=teacher_hash)[0] if teacher_hash else None
    for sub in jobs(rank,count):
        if all(ready(root/key(sub,seed,v)) for seed in seeds for v in variants):
            continue
        eeg = formal(DATA,sub,test=False)
        for seed in seeds:
            pending = [v for v in variants if not ready(root/key(sub,seed,v))]
            if not pending:
                continue
            data = prepare(eeg,images,teacher,seed,device,refit=epochs is not None)
            for v in pending:
                name = key(sub,seed,v)
                if v=="A" and seed in reuse_seeds and epochs is None:
                    source = BASE/"results_v3"/"validation"/name
                    if reuse_control(source,root/name,data,seed):
                        continue
                fit(root/name,data,v,seed,CONFIG,None if epochs is None else epochs[name])
            del data
        del eeg


@torch.no_grad()
def predict(weights, eeg, centers, device):
    if not weights["refit"]:
        raise ValueError("正式评测只接受全量重训权重")
    model = SpatialDecoder(63,250,False).to(device)
    model.load_state_dict(weights["model"])
    model.eval()
    x = (torch.tensor(eeg,device=device)-weights["mu"].to(device))/weights["sd"].to(device)
    z = torch.cat([model(batch) for batch in x.split(128)])
    return (z @ torch.as_tensor(centers,device=device).T).cpu().numpy()


def test_worker(rank, count, root, frozen):
    torch.cuda.set_device(rank)
    torch.set_num_threads(3)
    device = torch.device("cuda",rank)
    # 正式推理路径只读冻结权重、测试 EEG 和固定原始中心。
    centers = image_features(DATA,test=True)
    for sub in jobs(rank,count):
        eeg = formal(DATA,sub,test=True)
        for seed in SEEDS:
            for v in VARIANTS:
                name = key(sub,seed,v)
                d = root/"test"/name
                d.mkdir(parents=True,exist_ok=True)
                if (d/"done.json").exists():
                    check_test(d,frozen[name])
                    continue
                start = time.perf_counter()
                w = load(root/"refit"/name/"best.pt","cpu")
                if w["seed"] != seed or w["variant"] != v or w["epoch"] != frozen[name]["epoch"]:
                    raise ValueError(f"权重标识不符 {name}")
                scores = predict(w,eeg,centers,device)
                result = metrics(scores)
                np.save(d/"scores.npy", scores, allow_pickle=False)
                atomic(d/"done.json",dict(**result, seconds=time.perf_counter()-start,
                                          weights=frozen[name], sha256=digest(d/"scores.npy")))
                print("test", name, result, flush=True)


def check_test(folder, stamp):
    info = read(folder/"done.json")
    if info["weights"] != stamp or info["sha256"] != digest(folder/"scores.npy"):
        raise ValueError(f"评测记录与权重不符 {folder}")
    return info


def records(root, seeds, variants=VARIANTS):
    out = {}
    for _,_,_,name in grid(seeds,variants):
        if not ready(root/name):
            raise RuntimeError(f"尚未完成 {root/name}")
        out[name] = read(root/name/"done.json")
    return out


def summarize(rows, seeds, official, variants=VARIANTS):
    # 数据轴为四组、十名被试、种子、两个指标。先被试内平均。
    index = {(r["variant"],r["subject"],r["seed"]):[r["top1"],r["top5"]] for r in rows}
    cube = np.array([[[index[v,s,t] for t in seeds] for s in SUBJECTS] for v in variants])
    if len(index) != len(rows) or not np.isfinite(cube).all():
        raise ValueError("重复或非有限结果")
    means = cube.mean(axis=2)
    summary, by_subject = {}, []
    for i,v in enumerate(variants):
        avg = means[i].mean(axis=0)
        summary[v] = dict(mean=avg.tolist(),subject_sd=means[i].std(0,ddof=1).tolist())
        if official:
            # 测试每人 200 个查询，按命中数判断严格大于，避免浮点临界误判。
            hits = np.rint(cube[i]*2).astype(int).sum(axis=(0,1))
            n = len(SUBJECTS)*len(seeds)*200
            summary[v].update(vs_NICE_GA_pp=(avg-[15.6,42.8]).tolist(),
                              above_both=bool((hits*1000 > np.array([156,428])*n).all()))
        for j,sub in enumerate(SUBJECTS):
            sd = cube[i,j].std(0,ddof=1).tolist() if len(seeds)>1 else [None,None]
            by_subject.append(dict(variant=v,subject=sub,top1=means[i,j,0],top5=means[i,j,1],
                                   seed_sd_top1=sd[0],seed_sd_top5=sd[1]))
    paired = {}
    for a,b in (("D","A"),("D","C"),("D","B"),("B","A"),("C","A")):
        if a not in variants or b not in variants:
            continue
        delta = means[variants.index(a)]-means[variants.index(b)]
        seed_delta = (cube[variants.index(a)]-cube[variants.index(b)]).mean(axis=0)
        paired[a+"-"+b] = dict(mean_pp=delta.mean(0).tolist(), by_seed_pp=seed_delta.tolist(),
                               subjects_up=(delta>1e-6).sum(axis=0).tolist(),
                               both_improved=int((delta>1e-6).all(1).sum()),
                               by_subject_pp=delta.tolist())
    out = dict(metric_order=["top1","top5"],seeds=seeds,variants=summary,paired=paired)
    if not official:
        out["allow_refit"] = seeds == SEEDS and "D-A" in paired and min(paired["D-A"]["mean_pp"]) > 1e-6
    return out, by_subject


def paired_rank_changes(root, seeds, pairs):
    rows = []
    for sub in SUBJECTS:
        for seed in seeds:
            ranks = {}
            for pair in pairs:
                a,b = pair.split("-")
                for variant in (a,b):
                    if variant not in ranks:
                        path = root/"validation"/key(sub,seed,variant)/"validation_ranks.npz"
                        with np.load(path,allow_pickle=False) as saved:
                            ranks[variant] = saved["rank"].astype(int)
                row = dict(subject=sub,seed=seed,comparison=pair,queries=ranks[a].size)
                for k in (1,5):
                    new = ranks[a] <= k
                    old = ranks[b] <= k
                    row[f"top{k}_gained"] = int((new & ~old).sum())
                    row[f"top{k}_lost"] = int((old & ~new).sum())
                row["median_rank_improvement"] = float(np.median(ranks[b]-ranks[a]))
                rows.append(row)
    return rows


def report(root, stage, seeds, training, variants=VARIANTS):
    official = stage == "test"
    rows = []
    for s,t,v,name in grid(seeds,variants):
        m = training[name]
        r = dict(subject=s,seed=t,variant=v,source=m.get("source","V4"),
                 epoch=m["best_epoch"],params=m["params"],
                 train_seconds=m["train_seconds"],peak_bytes=m["peak_bytes"])
        if official:
            result = check_test(root/"test"/name,dict(epoch=m["best_epoch"],sha256=m["sha256"]))
            r.update(top1=result["top1"],top5=result["top5"],macro_f1=result["macro_f1"],
                     test_seconds=result["seconds"])
        else:
            val = m["validation"]
            r.update(top1=val["val_top1"],top5=val["val_top5"],ce=val["val_loss"])
        rows.append(r)
    summary, by_subject = summarize(rows,seeds,official,variants)
    if not official:
        changes = paired_rank_changes(root,seeds,summary["paired"])
        table(root/f"{stage}_changes.csv",changes)
        for pair, stats in summary["paired"].items():
            own = [r for r in changes if r["comparison"] == pair]
            for k in (1,5):
                for action in ("gained","lost"):
                    field = f"top{k}_{action}"
                    stats[field] = sum(r[field] for r in own)
    table(root/f"{stage}_runs.csv", rows)
    table(root/f"{stage}_subjects.csv", by_subject)
    atomic(root/f"{stage}_summary.json", summary)
    print(json.dumps(summary["variants"],ensure_ascii=False),flush=True)
    if not official:
        print("允许全量重训",summary["allow_refit"],flush=True)
    return summary


def pack(root,stage):
    target = root.parent/f"v4_{stage}_return.zip"
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in {".json",".npz",".csv",".npy",".log"}:
                z.write(p, p.relative_to(root).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise IOError("回传压缩包校验失败")
    tmp.replace(target)
    print("回传文件",target,"权重保留在 results_v4 目录",flush=True)


def frozen_records(metadata, epochs):
    if set(epochs) != set(metadata) or any(m["best_epoch"] != epochs[k] for k,m in metadata.items()):
        raise RuntimeError("重训轮次与验证锁定记录不一致")
    return {k:dict(sha256=m["sha256"],epoch=m["best_epoch"]) for k,m in metadata.items()}


def stage_run(stage,n,root):
    seeds = SEEDS[:1] if stage in ("screen","screen-all") else SEEDS
    variants = VARIANTS[:2] if stage=="screen" else VARIANTS
    dev = root/"validation"
    if stage == "test":
        if (read(root/"identity.json") != identity() or not (root/"frozen.json").exists()
                or not read(root/"expand_summary.json")["allow_refit"]):
            raise RuntimeError("尚未通过验证或未锁定全部重训权重")
        data = records(root/"refit",SEEDS)
        frozen = frozen_records(data,read(root/"epochs.json"))
        if frozen != read(root/"frozen.json"):
            raise ValueError("重训权重与冻结清单不一致")
        preflight(test=True)
        spawn(test_worker,args=(n,root,frozen),nprocs=n,join=True)
        report(root,stage,seeds,data)
        return
    preflight()
    lock(root/"identity.json",identity())
    teacher_hash = None
    if "C" in variants:
        _, metadata = teacher_cache(DATA)
        lock(root/"teacher.json",metadata)
        teacher_hash = metadata["features_sha256"]
    if stage in ("screen","screen-all","expand"):
        for seed in seeds:
            train,val = split_indices(seed)
            np.savez(root/f"split_{seed}.npz",train=train,validation=val)
        reuse_seeds = [s for s in seeds if compatible_v3(BASE/"results_v3",s)]
        spawn(training_worker,args=(n,dev,seeds,variants,None,teacher_hash,reuse_seeds),nprocs=n,join=True)
        report(root,stage,seeds,records(dev,seeds,variants),variants)
        return
    if stage != "refit":
        raise ValueError(stage)
    dev_results = records(dev,SEEDS)
    if not report(root,"expand",SEEDS,dev_results)["allow_refit"]:
        raise RuntimeError("D 相对 A 的两项完整验证均值未同时改善，停止重训和测试")
    epochs = {k:m["best_epoch"] for k,m in dev_results.items()}
    lock(root/"epochs.json",epochs)
    spawn(training_worker,args=(n,root/"refit",SEEDS,VARIANTS,epochs,teacher_hash,[]),nprocs=n,join=True)
    lock(root/"frozen.json",frozen_records(records(root/"refit",SEEDS),epochs))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["screen","screen-all","expand","refit","test"])
    ap.add_argument("--gpus",type=int,choices=[1,2],default=2)
    a = ap.parse_args()
    if torch.cuda.device_count()<a.gpus:
        raise SystemExit("可见 CUDA 卡不足。单卡使用 --gpus 1，CPU 自检运行 python v4/check.py")
    ROOT.mkdir(exist_ok=True)
    start = time.perf_counter()
    env = dict(stage=a.stage,python=platform.python_version(),torch=str(torch.__version__),data=str(DATA),
               numpy=np.__version__,cuda=torch.version.cuda,
               devices=[torch.cuda.get_device_name(i) for i in range(a.gpus)])
    log = ROOT/f"{a.stage}_{time.time_ns()}.json"
    atomic(log,env)
    try:
        stage_run(a.stage,a.gpus,ROOT)
        env["success"] = True
    except BaseException:
        env.update(success=False,error=traceback.format_exc())
        raise
    finally:
        env["seconds"] = time.perf_counter()-start
        atomic(log,env)
    pack(ROOT,a.stage)


if __name__ == "__main__":
    main()
