"""V3 双卡分阶段运行。screen 和 expand 仅验证。refit 按锁定轮次重训。test 仅评估冻结模型。"""
import argparse
import json
import os
import platform
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.multiprocessing import spawn
from training import (BASE, HERE, CONFIG, SpatialDecoder, atomic, digest, fit, load,
                      prepare, read, ready, split_indices, text_assets)
from eeg_data import DATA as DEFAULT_DATA, formal, image_features
from autodl_setup import FILES
from results import metrics, table

ROOT = BASE/"results_v3"
DATA = Path(os.environ.get("V3_DATA", DEFAULT_DATA)).expanduser().resolve()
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
        raise FileNotFoundError(f"请用 V3_DATA 指定原 data 目录。{DATA} 缺 {len(missing)} 份数据，如 {missing[0]}")


def identity():
    paths = [HERE/n for n in ("pipeline.py","training.py","prepare_text.py","config.json")]
    paths += [BASE/"v2/engine.py"]
    paths += [BASE/"code"/n for n in ("autodl_setup.py","eeg_data.py","run.py","model.py","results.py")]
    return dict(config=CONFIG, files={p.relative_to(BASE).as_posix():digest(p) for p in paths},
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


def grid(seeds):
    for sub in SUBJECTS:
        for seed in seeds:
            for v in VARIANTS:
                yield sub,seed,v,key(sub,seed,v)


def training_worker(rank, count, root, seeds, epochs):
    torch.cuda.set_device(rank)
    torch.set_num_threads(3)
    device = torch.device("cuda",rank)
    images = image_features(DATA)
    text = text_assets()
    for sub in jobs(rank,count):
        eeg = formal(DATA,sub,test=False)
        for seed in seeds:
            pending = [v for v in VARIANTS if not ready(root/key(sub,seed,v))]
            if not pending:
                continue
            data = prepare(eeg,images,text,seed,device,refit=epochs is not None)
            for v in pending:
                name = key(sub,seed,v)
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


def records(root, seeds):
    out = {}
    for _,_,_,name in grid(seeds):
        if not ready(root/name):
            raise RuntimeError(f"尚未完成 {root/name}")
        out[name] = read(root/name/"done.json")
    return out


def summarize(rows, seeds, official):
    # 数据轴为四组、十名被试、种子、两个指标。先被试内平均。
    index = {(r["variant"],r["subject"],r["seed"]):[r["top1"],r["top5"]] for r in rows}
    cube = np.array([[[index[v,s,t] for t in seeds] for s in SUBJECTS] for v in VARIANTS])
    if len(index) != len(rows) or not np.isfinite(cube).all():
        raise ValueError("重复或非有限结果")
    means = cube.mean(axis=2)
    summary, by_subject = {}, []
    for i,v in enumerate(VARIANTS):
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
        delta = means[VARIANTS.index(a)]-means[VARIANTS.index(b)]
        paired[a+"-"+b] = dict(mean_pp=delta.mean(0).tolist(),
                               both_improved=int((delta>1e-6).all(1).sum()),
                               by_subject_pp=delta.tolist())
    out = dict(metric_order=["top1","top5"],seeds=seeds,variants=summary,paired=paired)
    if not official:
        out["allow_refit"] = seeds == SEEDS and min(paired["D-A"]["mean_pp"]) > 1e-6
    return out, by_subject


def report(root, stage, seeds, training):
    official = stage == "test"
    rows = []
    for s,t,v,name in grid(seeds):
        m = training[name]
        r = dict(subject=s,seed=t,variant=v,epoch=m["best_epoch"],params=m["params"],
                 train_seconds=m["train_seconds"],peak_bytes=m["peak_bytes"])
        if official:
            result = check_test(root/"test"/name,dict(epoch=m["best_epoch"],sha256=m["sha256"]))
            r.update(top1=result["top1"],top5=result["top5"],macro_f1=result["macro_f1"],
                     test_seconds=result["seconds"])
        else:
            val = m["validation"]
            r.update(top1=val["val_top1"],top5=val["val_top5"],ce=val["val_loss"])
        rows.append(r)
    summary, by_subject = summarize(rows,seeds,official)
    table(root/f"{stage}_runs.csv", rows)
    table(root/f"{stage}_subjects.csv", by_subject)
    atomic(root/f"{stage}_summary.json", summary)
    print(json.dumps(summary["variants"],ensure_ascii=False),flush=True)
    if not official:
        print("允许全量重训",summary["allow_refit"],flush=True)
    return summary


def pack(root,stage):
    target = root.parent/f"v3_{stage}_return.zip"
    tmp = target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in {".json",".npz",".csv",".npy",".log"}:
                z.write(p, p.relative_to(root).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise IOError("回传压缩包校验失败")
    tmp.replace(target)
    print("回传文件",target,"权重保留在 results_v3 目录",flush=True)


def frozen_records(metadata, epochs):
    if set(epochs) != set(metadata) or any(m["best_epoch"] != epochs[k] for k,m in metadata.items()):
        raise RuntimeError("重训轮次与验证锁定记录不一致")
    return {k:dict(sha256=m["sha256"],epoch=m["best_epoch"]) for k,m in metadata.items()}


def stage_run(stage,n,root):
    seeds = SEEDS[:1] if stage=="screen" else SEEDS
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
    text_assets()
    preflight()
    lock(root/"identity.json",identity())
    lock(root/"text_audit.json",read(HERE/"assets/audit.json"))
    if stage in ("screen","expand"):
        for seed in seeds:
            train,val = split_indices(seed)
            np.savez(root/f"split_{seed}.npz",train=train,validation=val)
        spawn(training_worker,args=(n,dev,seeds,None),nprocs=n,join=True)
        report(root,stage,seeds,records(dev,seeds))
        return
    if stage != "refit":
        raise ValueError(stage)
    dev_results = records(dev,SEEDS)
    if not report(root,"expand",SEEDS,dev_results)["allow_refit"]:
        raise RuntimeError("D 相对 A 的两项完整验证均值未同时改善，停止重训和测试")
    epochs = {k:m["best_epoch"] for k,m in dev_results.items()}
    lock(root/"epochs.json",epochs)
    spawn(training_worker,args=(n,root/"refit",SEEDS,epochs),nprocs=n,join=True)
    lock(root/"frozen.json",frozen_records(records(root/"refit",SEEDS),epochs))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["screen","expand","refit","test"])
    ap.add_argument("--gpus",type=int,choices=[1,2],default=2)
    a = ap.parse_args()
    if torch.cuda.device_count()<a.gpus:
        raise SystemExit("可见 CUDA 卡不足。单卡使用 --gpus 1，CPU 自检运行 python v3/check.py")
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
