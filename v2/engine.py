"""V2 训练与验证。每组十张训练图按概念连续排列；不加载正式测试数据。"""
import sys
import time
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "code"))
from model import Decoder
from run import atomic, load
from eeg_data import split_indices

# 两项因子的全组合。v1 是旧版基线，只作为同口径并跑的参考。
VARIANTS = ("v1", "control", "rms_only", "proto_only", "both")


class SpatialDecoder(nn.Module):
    """先时域滤波和池化，再联合混合时间滤波器和电极。"""
    def __init__(self, channels, samples, rms):
        super().__init__()
        self.rms = rms
        k, pool, stride = (25, 51, 5) if samples==250 else (11, 21, 2)
        bins = (samples-k+1-pool)//stride+1
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 40, (1,k), bias=False),
            nn.AvgPool2d((1,pool), stride=(1,stride)),
            nn.BatchNorm2d(40), nn.ELU(),
            nn.Conv2d(40,40,(channels,1),bias=False),
            nn.BatchNorm2d(40), nn.ELU(), nn.Dropout(0.5),
            nn.Conv2d(40,40,1), nn.Flatten(),
            nn.Linear(40*bins,768))
        self.residual = nn.Sequential(nn.GELU(),nn.Linear(768,768),nn.Dropout(0.5))
        self.norm = nn.LayerNorm(768)

    def forward(self, x):
        if self.rms:
            # 全图只除以一个数，保留通道之间的相对响应及时间结构。
            x = x * (x.square().mean((1,2),keepdim=True) + 1e-6).rsqrt()
        z = self.encoder(x[:,None])
        return F.normalize(self.norm(z+self.residual(z)).float(),dim=1)


def make_model(variant, channels, samples):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant=="v1":
        return Decoder(channels,samples,"baseline")
    return SpatialDecoder(channels,samples,variant in ("both","rms_only"))


def leave_one_out(x):
    """对每个概念的每张图，取其余九张的原始 CLIP 均值。"""
    groups = x.reshape(-1,10,x.size(-1))
    return ((groups.sum(1,keepdim=True)-groups)/9).reshape_as(x)


def criterion(z, image, peers, ids, weight):
    y = torch.arange(len(z),device=z.device)
    logits = (z @ F.normalize(image,dim=1).T)/0.07
    if weight:
        # 仅排除批内同概念的非对角图，不把其他概念当正例。
        same = ids[:,None].eq(ids[None,:])
        same.fill_diagonal_(False)
        logits = logits.masked_fill(same, -torch.inf)
    loss = 0.5*(F.cross_entropy(logits,y)+F.cross_entropy(logits.T,y))
    if not weight:
        return loss
    scores = (z @ peers.T)/0.07
    proto = F.cross_entropy(scores.masked_fill(same, -torch.inf), y)
    return (1-weight)*loss + weight*proto


def prepare(eeg, images, seed, device, limit=None):
    tr, val = split_indices(seed)
    if limit is not None:
        tr = tr[:10*limit]
    assert np.all(np.diff(tr.reshape(-1,10),axis=1)==1)
    assert not np.intersect1d(tr//10,val[:,0]//10).size
    x = eeg[tr]
    mu = x.mean((0,2),keepdims=True,dtype='f8').astype('f4')
    sd = x.std((0,2),keepdims=True,dtype='f8').astype('f4').clip(min=1e-6)
    x -= mu
    x /= sd
    def tensor(a):
        return torch.as_tensor(a,device=device)
    image = tensor(images[tr])
    # 10 轮轮换查询图，每一轮仍然是固定 200 个候选。第 1 轮与 V1 验证查询一致。
    q = tensor((eeg[val.T.ravel()]-mu)/sd)
    centers = leave_one_out(tensor(images[val.ravel()])).view(200,10,-1).transpose(0,1).contiguous()
    return dict(x=tensor(x),image=image,peers=leave_one_out(image),
                classes=tensor(tr//10),q=q,centers=centers,mu=torch.from_numpy(mu),sd=torch.from_numpy(sd))


@torch.no_grad()
def evaluate(model,data):
    model.eval()
    z = torch.cat([model(a) for a in data["q"].split(128)]).reshape(10,200,-1)
    # 与 NICE 作者实现一致，EEG 向量单位化，类别中心保留均值向量的原长度。
    scores = torch.bmm(z,data["centers"].transpose(1,2))
    labels = torch.arange(200,device=z.device)
    ce = F.cross_entropy(scores.flatten(0,1)/0.07,labels.repeat(10))
    hits = scores.topk(5,dim=-1).indices.eq(labels[None,:,None])
    one = hits[:,:,0].float().mean(1)*100
    five = hits.any(2).float().mean(1)*100
    return dict(val_loss=ce.item(),val_top1=one.mean().item(),val_top5=five.mean().item(),
                first_top1=one[0].item(),first_top5=five[0].item())


def fit(folder,cfg,data,variant,seed,stop=None):
    folder.mkdir(exist_ok=True,parents=True)
    done, best, last = [folder/name for name in ("done.json","best.pt","resume.pt")]
    if done.exists():
        if not best.is_file():
            raise FileNotFoundError(best)
        return
    x = data["x"]
    device = x.device
    torch.manual_seed(seed)
    model = make_model(variant,*x.shape[1:]).to(device)
    proto = cfg["proto"] if variant in ("both","proto_only") else 0.
    opt = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg["epochs"])
    history, optimum, selected = [],float("inf"),0
    if last.exists():
        saved = load(last,device)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        history, optimum, selected = saved["history"],saved["optimum"],saved["selected"]
        del saved
    for e in range(len(history)+1,cfg["epochs"]+1):
        if e-1-selected >= cfg["patience"]:
            break
        torch.manual_seed(seed*10000+e)
        tic = time.perf_counter()
        model.train()
        total = torch.zeros((),device=device)
        for ix in torch.randperm(len(x),device=device).split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,
                                enabled=device.type=="cuda" and torch.cuda.is_bf16_supported()):
                z = model(x[ix])
            loss = criterion(z,data["image"][ix],data["peers"][ix],data["classes"][ix],proto)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            total += loss.detach()*len(ix)
        result = evaluate(model,data)
        if not np.isfinite(result["val_loss"]):
            raise ValueError("验证损失异常")
        row = dict(epoch=e,lr=opt.param_groups[0]["lr"],loss=total.item()/len(x),
                   seconds=time.perf_counter()-tic,**result)
        sched.step()
        history.append(row)
        print(folder.parent.parent.name,seed,variant,json.dumps(row),flush=True)
        if result["val_loss"]<optimum:
            selected, optimum = e,result["val_loss"]
            atomic(best,dict(model=model.state_dict(),mu=data["mu"],sd=data["sd"],epoch=e),True)
        atomic(folder/"history.json",history)
        atomic(last,dict(model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                         history=history,selected=selected,optimum=optimum),True)
        if stop==e:
            return
    chk=load(best,device)
    model.load_state_dict(chk["model"])
    if chk["epoch"]!=selected or abs(evaluate(model,data)["val_loss"]-optimum)>1e-4:
        raise RuntimeError("最优权重复验失败")
    atomic(done,dict(best_epoch=selected,params=sum(p.numel() for p in model.parameters()),
                     train_seconds=sum(a["seconds"] for a in history),validation=history[selected-1]))
    last.unlink(missing_ok=True)
