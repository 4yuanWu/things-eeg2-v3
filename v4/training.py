"""V4 image alignment, training-only visual prototypes and EVA distillation."""
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE/"v2"))
from engine import SpatialDecoder, evaluate, leave_one_out
from eeg_data import split_indices
from run import atomic, load
from losses import leave_one_out_galleries, objective

CONFIG = json.loads((HERE/"config.json").read_text(encoding="utf-8"))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(eeg, images, teacher, seed, device, refit=False):
    if len(eeg) != len(images) or (teacher is not None and len(teacher) != len(images)):
        raise ValueError("EEG、CLIP 和 EVA 训练行数不一致")
    if refit:
        tr, val = np.arange(len(eeg)), None
    else:
        tr, val = split_indices(seed)
        if np.intersect1d(tr//10, val[:,0]//10).size:
            raise ValueError("训练与验证概念发生重叠")
    classes = tr[::10]//10
    if not np.array_equal(tr.reshape(-1,10), classes[:,None]*10 + np.arange(10)):
        raise ValueError("每个概念应有连续十张图")
    x = eeg[tr]
    mu = x.mean((0,2), keepdims=True, dtype="f8").astype("f4")
    sd = x.std((0,2), keepdims=True, dtype="f8").astype("f4").clip(min=1e-6)
    x -= mu
    x /= sd
    def tensor(a):
        return torch.as_tensor(a, device=device)
    raw = tensor(images[tr])
    data = dict(x=tensor(x), image=F.normalize(raw, dim=1),
                galleries=leave_one_out_galleries(raw),
                teacher=None if teacher is None else tensor(teacher[tr]),
                mu=torch.from_numpy(mu), sd=torch.from_numpy(sd))
    if val is not None:
        gallery = leave_one_out(tensor(images[val.ravel()]))
        data["centers"] = gallery.reshape(200,10,768).transpose(0,1).contiguous()
        data["q"] = tensor((eeg[val.T.ravel()]-mu)/sd)
    return data


@torch.no_grad()
def validation_ranks(model, data, folder):
    """Record the best checkpoint's rankings for each independently rotated gallery."""
    model.eval()
    z = torch.cat([model(x) for x in data["q"].split(128)]).reshape(10,200,-1)
    scores = torch.bmm(z, data["centers"].transpose(1,2))
    if not torch.isfinite(scores).all():
        raise FloatingPointError("验证候选分数异常")
    order = scores.argsort(dim=-1, descending=True, stable=True)
    truth = torch.arange(200,device=z.device)[None,:,None]
    rank = (order == truth).long().argmax(-1) + 1
    path = folder/"validation_ranks.npz"
    tmp = folder/"validation_ranks.tmp.npz"
    np.savez_compressed(tmp, rank=rank.cpu().numpy().astype("u1"),
                        first=order[:,:,0].cpu().numpy().astype("u1"))
    tmp.replace(path)
    return digest(path)


def ready(folder):
    if not (folder/"done.json").exists():
        return False
    meta = read(folder/"done.json")
    if "validation" in meta and "ranks_sha256" in meta:
        if digest(folder/"validation_ranks.npz") != meta["ranks_sha256"]:
            raise ValueError(f"验证排名损坏 {folder}")
    if (not (folder/"history.json").is_file() or not (folder/"best.pt").is_file()
            or digest(folder/"best.pt") != meta["sha256"]):
        raise ValueError(f"权重或训练记录缺失或损坏 {folder}")
    return True


def fit(folder, data, variant, seed, cfg, refit_epochs=None, stop=None):
    if variant not in ("A","B","C","D"):
        raise ValueError(variant)
    refit = refit_epochs is not None
    if refit == ("q" in data):
        raise ValueError("验证与全量重训数据混用")
    x = data["x"]
    device = x.device
    center_weight = cfg["prototype_weight"] if variant in ("B","D") else 0.
    teacher_weight = cfg["teacher_weight"] if variant in ("C","D") else 0.
    galleries = data["galleries"] if center_weight else None
    teacher = data["teacher"] if teacher_weight else None
    if teacher_weight and teacher is None:
        raise ValueError("Missing EVA-CLIP features for " + variant)
    epochs = refit_epochs if refit else cfg["epochs"]
    if not 1 <= epochs <= cfg["epochs"]:
        raise ValueError("锁定轮数超出范围")
    folder.mkdir(exist_ok=True, parents=True)
    if ready(folder):
        return
    torch.manual_seed(seed)
    model = SpatialDecoder(*x.shape[1:], rms=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]))
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    resume = folder/"resume.pt"
    history, selected, best = [], 0, None
    if resume.exists():
        state = load(resume, device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, selected, best = state["history"], state["selected"], state["best"]
        del state
    for epoch in range(len(history)+1, epochs+1):
        if not refit and epoch-1-selected >= cfg["patience"]:
            break
        start = time.perf_counter()
        tag = seed*10000 + epoch
        torch.manual_seed(tag)
        order = torch.Generator(device=device).manual_seed(tag+1000000)
        model.train()
        sums = torch.zeros(4, device=device)
        for ix in torch.randperm(len(x), device=device, generator=order).split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                z = model(x[ix])
            losses = objective(z, ix, data["image"], galleries, teacher, cfg["temperature"],
                               center_weight, teacher_weight)
            losses[0].backward()
            optimizer.step()
            sums += torch.stack(losses).detach()*len(ix)
        loss, image_loss, prototype_loss, teacher_loss = (sums / len(x)).tolist()
        result = {} if refit else evaluate(model, data)
        if not np.isfinite([loss, image_loss, prototype_loss, teacher_loss, *result.values()]).all():
            raise FloatingPointError(f"损失或验证指标异常 {folder} epoch {epoch}")
        if refit:
            selected = epoch
        elif not selected or result["val_loss"] < history[selected-1]["val_loss"]:
            selected = epoch
            best = copy.deepcopy(model.state_dict())
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        row = dict(epoch=epoch, loss=loss, image_loss=image_loss, prototype_loss=prototype_loss,
                   teacher_loss=teacher_loss,
                   seconds=time.perf_counter()-start, peak_bytes=peak, **result)
        history.append(row)
        print(folder.parent.parent.name, seed, variant, json.dumps(row), flush=True)
        # 每五轮保存包含最优状态的完整断点。各轮独立重设随机流，掉电最多重算四轮。
        if epoch % 5 == 0 or epoch == stop:
            atomic(resume, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                history=history, selected=selected, best=best), True)
        if epoch == stop:
            return
    if not refit:
        model.load_state_dict(best)
        if abs(evaluate(model, data)["val_loss"] - history[selected-1]["val_loss"]) > 1e-4:
            raise RuntimeError("最佳验证权重复验失败")
    atomic(folder/"best.pt", dict(model=model.state_dict(), mu=data["mu"], sd=data["sd"],
                                epoch=selected, variant=variant, seed=seed, refit=refit), True)
    atomic(folder/"history.json", history)
    meta = dict(best_epoch=selected, params=sum(p.numel() for p in model.parameters()),
                train_seconds=sum(r["seconds"] for r in history), peak_bytes=max(r["peak_bytes"] for r in history),
                bf16=bf16, prototype_weight=center_weight, teacher_weight=teacher_weight,
                sha256=digest(folder/"best.pt"))
    if not refit:
        meta["validation"] = history[selected-1]
        meta["ranks_sha256"] = validation_ranks(model,data,folder)
    atomic(folder/"done.json", meta)
    resume.unlink(missing_ok=True)
