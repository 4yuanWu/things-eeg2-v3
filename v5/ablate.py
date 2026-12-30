"""Optional seed-17 validation ablations. Runs only explicitly requested groups."""
import argparse
import copy
import time
import zipfile

import numpy as np
import torch
from torch.multiprocessing import spawn

import variants
from calibrate import HERE, v4, atomic, digest, image_features, formal, load, prepare, read, ready, save
from training import CONFIG, SpatialDecoder, evaluate, objective, validation_ranks
from teacher import teacher_cache

OUT = HERE.parent/"results_v5_ablations"
SEED = CONFIG["seeds"][0]


def fit(folder,group,data):
    folder.mkdir(parents=True,exist_ok=True)
    if ready(folder):
        return
    device = data["x"].device
    torch.manual_seed(SEED)
    model = variants.build(SpatialDecoder(63,250,False),group).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=CONFIG["lr"],betas=tuple(CONFIG["betas"]))
    amp = device.type=="cuda" and torch.cuda.is_bf16_supported()
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    resume = folder/"resume.pt"
    history, selected, best = [],0,None
    if resume.exists():
        state = load(resume,device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history,selected,best = state["history"],state["selected"],state["best"]
        del state
    for epoch in range(len(history)+1,CONFIG["epochs"]+1):
        if epoch-1-selected >= CONFIG["patience"]:
            break
        start = time.perf_counter()
        tag = SEED*10000 + epoch
        torch.manual_seed(tag)
        rng = torch.Generator(device=device).manual_seed(tag+1000000)
        model.train()
        total = torch.zeros(4,device=device)
        order = torch.randperm(len(data["x"]),generator=rng,device=device)
        for ix in order.split(CONFIG["batch"]):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=amp):
                z = model(data["x"][ix])
            losses = variants.objective(objective,group,z,ix,data,CONFIG)
            losses[0].backward()
            opt.step()
            total += torch.stack(losses).detach()*len(ix)
        loss,image,proto,teacher = (total/len(order)).tolist()
        val = evaluate(model,data)
        if not np.isfinite([loss,image,proto,teacher,*val.values()]).all():
            raise FloatingPointError(folder)
        if not selected or val["val_loss"] < history[selected-1]["val_loss"]:
            selected,best = epoch,copy.deepcopy(model.state_dict())
        history.append(dict(epoch=epoch,loss=loss,image_loss=image,prototype_loss=proto,
                            teacher_loss=teacher,seconds=time.perf_counter()-start,
                            peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0,
                            **val))
        print(folder.name,epoch,loss,val["val_top1"],val["val_top5"],flush=True)
        if epoch%5 == 0:
            atomic(resume,dict(model=model.state_dict(),optimizer=opt.state_dict(),
                               history=history,selected=selected,best=best),True)
    model.load_state_dict(best)
    if abs(evaluate(model,data)["val_loss"]-history[selected-1]["val_loss"]) > 1e-4:
        raise RuntimeError("验证复算失败")
    atomic(folder/"best.pt",dict(model=best,mu=data["mu"],sd=data["sd"],variant=group,
                                 epoch=selected,refit=False,seed=SEED),True)
    atomic(folder/"history.json",history)
    atomic(folder/"done.json",dict(variant=group,best_epoch=selected,validation=history[selected-1],
           sha256=digest(folder/"best.pt"),ranks_sha256=validation_ranks(model,data,folder),
           train_seconds=sum(r["seconds"] for r in history),params=sum(p.numel() for p in model.parameters()),
           peak_bytes=max(r["peak_bytes"] for r in history)))
    resume.unlink(missing_ok=True)


def worker(rank,count,group,teacher_hash):
    torch.cuda.set_device(rank)
    torch.set_num_threads(3)
    images = image_features(v4.DATA)
    teacher,_ = teacher_cache(v4.DATA,expected=teacher_hash)
    for sub in v4.jobs(rank,count):
        folder = OUT/group/f"sub-{sub:02d}"
        if ready(folder):
            continue
        eeg = formal(v4.DATA,sub,test=False)
        data = prepare(eeg,images,teacher,SEED,torch.device("cuda",rank))
        fit(folder,group,data)
        del eeg,data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group",choices=variants.GROUPS)
    ap.add_argument("--gpus",type=int,choices=(1,2),default=2)
    args = ap.parse_args()
    if torch.cuda.device_count()<args.gpus:
        raise SystemExit("可见 CUDA 卡不足")
    if v4.identity()!=read(v4.ROOT/"identity.json"):
        raise ValueError("V4 版本不符")
    v4.preflight()
    _,teacher = teacher_cache(v4.DATA)
    if teacher!=read(v4.ROOT/"teacher.json"):
        raise ValueError("EVA 缓存与 V4 不一致")
    root = OUT/args.group
    root.mkdir(parents=True,exist_ok=True)
    controls = {}
    for sub in v4.SUBJECTS:
        path = v4.ROOT/"validation"/v4.key(sub,SEED,"D")
        if not ready(path):
            raise FileNotFoundError(path)
        controls[sub] = read(path/"done.json")
    v4.lock(root/"identity.json",dict(group=args.group,seed=SEED,v4=v4.identity(),teacher=teacher,
            files={f:v4.file_id(HERE/f) for f in ("variants.py","ablate.py")},
            controls=[r["sha256"] for r in controls.values()]))
    spawn(worker,args=(args.gpus,args.group,teacher["features_sha256"]),nprocs=args.gpus,join=True)
    rows = []
    for sub,base in controls.items():
        folder = root/f"sub-{sub:02d}"
        if not ready(folder):
            raise RuntimeError(folder)
        m = read(folder/"done.json")
        row = dict(subject=sub,seed=SEED,group=args.group,epoch=m["best_epoch"],params=m["params"],
                   train_seconds=m["train_seconds"],peak_bytes=m["peak_bytes"])
        for k in ("top1","top5"):
            row[k] = m["validation"]["val_"+k]
            row["D_"+k] = base["validation"]["val_"+k]
            row["delta_"+k+"_pp"] = row[k]-row["D_"+k]
        rows.append(row)
    save(root/"pairs.csv",rows)
    atomic(root/"summary.json",{k:float(np.mean([r[k] for r in rows]))
                               for k in ("top1","top5","delta_top1_pp","delta_top5_pp")})
    target = OUT.parent/f"v5_{args.group}_return.zip"
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in (".csv",".json",".npz"):
                z.write(path,path.relative_to(root).as_posix())
    print("回传文件",target)


if __name__=="__main__":
    main()
