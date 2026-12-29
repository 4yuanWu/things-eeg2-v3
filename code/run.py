"""分阶段运行。local 和 pilot 只做开发，train 不读测试 EEG，test 只评估冻结权重。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch.nn import functional as F

from eeg_data import BASE, DATA, teaching, formal, prepare, image_features
from model import Decoder, objective
from results import metrics, aggregate


def atomic(path, payload, binary=False):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if binary:
        torch.save(payload, tmp)
    else:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load(path, device):
    return torch.load(path, map_location=device, weights_only=True)


@torch.no_grad()
def scores(model, eeg, centers):
    model.eval()
    z = torch.cat([model(batch) for batch in eeg.split(128)])
    return z @ F.normalize(centers, dim=1).T


def train_one(folder, cfg, arrays, stats, variant, seed, device, stop_after=None):
    folder.mkdir(parents=True, exist_ok=True)
    done, best, last = [folder / k for k in ("done.json", "best.pt", "resume.pt")]
    if done.exists():
        if not best.exists():
            raise FileNotFoundError(best)
        print("跳过已完成", folder, flush=True)
        return
    torch.manual_seed(seed)
    x, image, query, centers = arrays
    model = Decoder(x.size(1), x.size(2), variant, cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    record, min_loss, chosen = [], float("inf"), 0
    if last.exists():
        state = load(last, device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        record, min_loss, chosen = state["record"], state["min_loss"], state["chosen"]
        del state
    labels = torch.arange(len(query), device=device)
    for epoch in range(len(record) + 1, cfg["epochs"]+1):
        if epoch - 1 - chosen >= cfg["patience"]:
            break
        start = time.perf_counter()
        torch.manual_seed(seed * 10000 + epoch)
        model.train()
        order = torch.randperm(len(x), device=device)
        total = torch.zeros((), device=device)
        lr = opt.param_groups[0]["lr"]
        for ix in order.split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                z = model(x[ix])
            loss = objective(z, image[ix], model.joint, cfg["temperature"], cfg["cos_weight"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.detach()*len(ix)
        sched.step()
        val = scores(model, query, centers)
        ce = F.cross_entropy(val/cfg["temperature"], labels).item()
        if not np.isfinite(ce):
            raise ValueError("验证损失异常")
        hit = val.topk(5, 1).indices.eq(labels[:, None]).float().mean(0)*100
        row = dict(epoch=epoch, lr=lr, loss=total.item()/len(x), val_loss=ce,
                   val_top1=hit[0].item(), val_top5=hit.sum().item(), seconds=time.perf_counter()-start)
        print(folder.name, json.dumps(row), flush=True)
        record.append(row)
        if ce < min_loss:
            chosen, min_loss = epoch, ce
            atomic(best, dict(model=model.state_dict(), epoch=epoch,
                              mu=torch.from_numpy(stats[0]), sd=torch.from_numpy(stats[1])), True)
        atomic(folder / "history.json", record)
        atomic(last, dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                          record=record, chosen=chosen, min_loss=min_loss), True)
        if stop_after and epoch == stop_after:
            return
    summary = dict(best_epoch=chosen, params=sum(p.numel() for p in model.parameters()),
                   train_seconds=sum(r["seconds"] for r in record), validation=record[chosen-1])
    # 重载最佳权重，验证磁盘上的模型确实能复现选模结果。
    checkpoint = load(best, device)
    model.load_state_dict(checkpoint["model"])
    replay = F.cross_entropy(scores(model, query, centers)/cfg["temperature"], labels).item()
    if checkpoint["epoch"] != chosen or abs(replay-min_loss) > 1e-4:
        raise RuntimeError("最佳模型验证复查失败")
    atomic(done, summary)
    last.unlink(missing_ok=True)


def test_one(folder, variant, eeg, centers, device):
    if (folder/"test.json").exists():
        return
    state = load(folder / "best.pt", device)
    model = Decoder(63, 250, variant).to(device)
    model.load_state_dict(state["model"])
    pred = scores(model, (eeg-state["mu"])/state["sd"], centers).cpu().numpy()
    np.save(folder / "scores.npy", pred)
    result = metrics(pred)
    print(folder, result, flush=True)
    atomic(folder / "test.json", result)


def settings(mode):
    cfg = json.loads((BASE / "configs/experiment.json").read_text(encoding="utf-8"))
    if mode in ("local","pilot"):
        cfg.update(subjects=[1], seeds=cfg["seeds"][:1], epochs=2 if mode=="local" else 3)
        if mode == "local":
            cfg.update(batch=64)
        else:
            cfg.update(variants=["full"])
    # 固定训练实现和实验设计，防止错用不同版本的旧权重。
    files = [Path(__file__).with_name(n) for n in ["run.py","model.py","eeg_data.py"]]
    cfg["code_sha256"] = hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in files)).hexdigest()
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["local","pilot","train","test","summary"])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--db", type=Path, default=BASE.parent.parent/"sub-01_experiment_data/sub-01_student_paired_data.sqlite")
    ap.add_argument("--subject", type=int, choices=range(1,11), help="只训练指定被试")
    args = ap.parse_args()
    if args.subject and args.mode != "train":
        ap.error("--subject 仅用于 train")
    local = args.mode == "local"
    stage = args.mode if args.mode in ("local","pilot") else "formal"
    root = BASE/"results"/stage
    cfg = settings(args.mode)
    if args.mode == "summary":
        aggregate(root, cfg, test=True)
        return
    device = torch.device("cpu" if local else "cuda")
    if not local and not torch.cuda.is_available():
        ap.error("正式训练和测试请使用有卡模式。本地调试用 local")
    root.mkdir(exist_ok=True, parents=True)
    config = root / "config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != cfg:
        raise SystemExit("实现或配置变化。请先归档原结果目录，再启动新实验。")
    if not config.exists():
        atomic(config, cfg)
    atomic(root / f"environment_{args.mode}.json",
           dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                cuda=torch.version.cuda, device="CPU" if local else torch.cuda.get_device_name(0),
                platform=platform.platform()))
    testing = args.mode == "test"
    subjects = [args.subject] if args.subject else cfg["subjects"]
    def directory(sub, seed, variant):
        return root / f"sub-{sub:02d}" / f"seed-{seed}" / variant
    if testing:
        for sub in subjects:
            for seed in cfg["seeds"]:
                for variant in cfg["variants"]:
                    folder = directory(sub,seed,variant)
                    if not (folder/"done.json").exists() or not (folder/"best.pt").exists():
                        raise SystemExit(f"请先完成全部训练，缺少 {folder}")
    img = image_features(args.data, testing)
    for sub in subjects:
        if all((directory(sub,s,v)/("test.json" if testing else "done.json")).exists()
               for s in cfg["seeds"] for v in cfg["variants"]):
            continue
        eeg = teaching(args.db) if local else formal(args.data, sub, testing)
        if testing:
            query = torch.tensor(eeg, device=device)
            centers = torch.tensor(img, device=device)
        for seed in cfg["seeds"]:
            if not testing:
                data, stats, indices = prepare(eeg, img, seed, local)
                arrays = tuple(torch.as_tensor(a, device=device) for a in data)
                split = root/f"split_{seed}.npz"
                if not split.exists():
                    np.savez(split, train=indices[0], validation=indices[1])
                del data
            for variant in cfg["variants"]:
                folder = directory(sub, seed, variant)
                print(args.mode, sub, seed, variant, flush=True)
                if testing:
                    test_one(folder, variant, query, centers, device)
                else:
                    train_one(folder, cfg, arrays, stats, variant, seed, device)
            if not testing:
                del arrays
        del eeg
    aggregate(root, cfg, testing, partial=bool(args.subject))


if __name__ == "__main__":
    main()
