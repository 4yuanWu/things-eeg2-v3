"""V3. 训练路径只接收训练 EEG、图像配对和训练概念。"""
import copy
import csv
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
from eeg_data import split_indices, TRAIN_FEATURE
from autodl_setup import FILES
from run import atomic, load
from prepare_text import digest, WEIGHT_SHA

CONFIG = json.loads((HERE/"config.json").read_text(encoding="utf-8"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text_assets(folder=HERE/"assets"):
    audit = read(folder/"audit.json")
    if (audit["weights"] != WEIGHT_SHA or audit["train_features"] != FILES[TRAIN_FEATURE][1]
            or audit["text_sha256"] != digest(folder/"text.npy")
            or audit["csv_sha256"] != digest(folder/"train.csv")
            or len({s["index"] for s in audit["samples"]}) < 48
            or np.mean([s["cosine"] for s in audit["samples"]]) < 0.98
            or not all(s["nearest"] == s["index"] and s["cosine"] >= 0.95 and s["gap"] >= 0.01
                       for s in audit["samples"])):
        raise ValueError("训练文本特征校验失败")
    with (folder/"train.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 16540 or len(set(x["prompt"] for x in rows)) != 1654:
        raise ValueError("训练清单不完整")
    for i, r in enumerate(rows):
        if (int(r["index"]) != i or int(r["text_row"]) != i//10
                or int(r["concept"].split("_")[0]) != i//10+1
                or r["prompt"] != rows[i//10*10]["prompt"]):
            raise ValueError(f"训练清单行号异常 {i}")
    t = np.load(folder/"text.npy", allow_pickle=False)
    if t.shape != (1654,768) or t.dtype != np.float32 or not np.allclose(np.linalg.norm(t,axis=1), 1, atol=1e-5):
        raise ValueError("文本向量应为 1654 行单位向量")
    return t


def prepare(eeg, images, text, seed, device, refit=False):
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
    # 标签必须是训练折词表的局部行号，不能把留出的 200 类作为文本负样本。
    data = dict(x=tensor(x), image=F.normalize(tensor(images[tr]), dim=1),
                text=tensor(text[classes]), labels=torch.arange(len(classes),device=device).repeat_interleave(10),
                mu=torch.from_numpy(mu), sd=torch.from_numpy(sd))
    if val is not None:
        gallery = leave_one_out(tensor(images[val.ravel()]))
        data["centers"] = gallery.reshape(200,10,768).transpose(0,1).contiguous()
        data["q"] = tensor((eeg[val.T.ravel()]-mu)/sd)
    return data


def mask_channels(x, p, rng):
    if not p:
        return x
    keep = torch.rand((*x.shape[:2],1), device=x.device, generator=rng) >= p
    return x * keep / (1-p)


def objective(z, images, text, labels, weight, tau):
    targets = torch.arange(len(z), device=z.device)
    s = (z @ images.T) / tau
    image_loss = (F.cross_entropy(s, targets) + F.cross_entropy(s.T, targets)) * 0.5
    text_loss = F.cross_entropy((z @ text.T)/tau, labels) if weight else z.new_zeros(())
    return image_loss + weight*text_loss, image_loss, text_loss


def ready(folder):
    if not (folder/"done.json").exists():
        return False
    meta = read(folder/"done.json")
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
    weight = cfg["text_weight"] if variant in ("B","D") else 0.
    drop = cfg["channel_drop"] if variant in ("C","D") else 0.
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
        masks = torch.Generator(device=device).manual_seed(tag+2000000)
        model.train()
        sums = torch.zeros(3, device=device)
        for ix in torch.randperm(len(x), device=device, generator=order).split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            inputs = mask_channels(x[ix], drop, masks)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                z = model(inputs)
            losses = objective(z, data["image"][ix], data["text"], data["labels"][ix],
                               weight, cfg["temperature"])
            losses[0].backward()
            optimizer.step()
            sums += torch.stack(losses).detach()*len(ix)
        loss, image_loss, text_loss = (sums / len(x)).tolist()
        result = {} if refit else evaluate(model, data)
        if not np.isfinite([loss, image_loss, text_loss, *result.values()]).all():
            raise FloatingPointError(f"损失或验证指标异常 {folder} epoch {epoch}")
        if refit:
            selected = epoch
        elif not selected or result["val_loss"] < history[selected-1]["val_loss"]:
            selected = epoch
            best = copy.deepcopy(model.state_dict())
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        row = dict(epoch=epoch, loss=loss, image_loss=image_loss, text_loss=text_loss,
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
                bf16=bf16, text_weight=weight, channel_drop=drop, sha256=digest(folder/"best.pt"))
    if not refit:
        meta["validation"] = history[selected-1]
    atomic(folder/"done.json", meta)
    resume.unlink(missing_ok=True)
