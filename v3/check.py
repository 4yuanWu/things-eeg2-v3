"""CPU 离线自检。只用合成 EEG，不访问正式测试数据。"""
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from torch.nn import functional as F
import pipeline

from training import (CONFIG, SpatialDecoder, fit, load, mask_channels, objective,
                      prepare, read, ready, split_indices, text_assets)
from pipeline import (SEEDS, VARIANTS, frozen_records, grid, identity, jobs, lock,
                      pack, predict, summarize)


def check_splits(text):
    rng = np.random.default_rng(1)
    images = rng.standard_normal((16540,768),dtype=np.float32)
    eeg = rng.standard_normal((16540,2,3),dtype=np.float32)
    for seed in SEEDS:
        tr, val = split_indices(seed)
        assert len(tr)==14540 and val.shape==(200,10)
        assert np.array_equal(np.sort(np.r_[tr,val.ravel()]),np.arange(16540))
        assert not np.intersect1d(tr//10,val[:,0]//10).size
    tr,val = split_indices(17)
    eeg[val.ravel()] += 100
    data = prepare(eeg,images,text,17,"cpu")
    assert data["mu"].abs().max() < 0.05
    assert data["text"].shape == (1454,768)
    assert torch.equal(data["text"][data["labels"]],torch.from_numpy(text[tr//10]))
    for i in range(10):
        true = images[np.delete(val,i,axis=1)].mean(1)
        np.testing.assert_allclose(data["centers"][i],true,atol=1e-6)
        q = (eeg[val[:,i]]-data["mu"].numpy()) / data["sd"].numpy()
        np.testing.assert_allclose(data["q"][i*200:(i+1)*200],q)
    data = prepare(eeg,images,text,17,"cpu",refit=True)
    assert "q" not in data and len(data["text"]) == 1654 and len(data["x"]) == 16540


def check_losses():
    x = torch.ones(48,63,250)
    old = torch.get_rng_state()
    y = mask_channels(x,0.1,torch.Generator().manual_seed(5))
    assert torch.equal(old,torch.get_rng_state()) and torch.equal(x,mask_channels(x,0,None))
    assert torch.equal(y,y[:,:,:1].expand_as(y))
    assert 0.07 < (y==0).float().mean() < 0.13
    z = F.normalize(torch.randn(10,768),dim=1).requires_grad_()
    im = F.normalize(torch.randn(10,768),dim=1)
    text = F.normalize(torch.randn(2,768),dim=1)
    ids = torch.arange(2).repeat_interleave(5)
    logits = z @ im.T / 0.07
    ref = sum(F.cross_entropy(s,torch.arange(10)) for s in [logits,logits.T])*0.5
    assert torch.equal(objective(z,im,None,None,0.,0.07)[0],ref)
    loss,main,aux = objective(z,im,text,ids,0.1,0.07)
    torch.testing.assert_close(loss,ref+0.1*F.cross_entropy(z @ text.T / 0.07,ids))
    loss.backward()
    assert aux > 0 and torch.isfinite(z.grad).all()


def check_fit(root):
    cfg = dict(CONFIG,epochs=2,batch=8)
    x = torch.randn(18,17,100)
    data = dict(x=x, image=F.normalize(torch.randn(len(x),768),dim=1),
                labels=torch.arange(3).repeat_interleave(6),text=F.normalize(torch.randn(3,768),dim=1),
                mu=torch.zeros(1,17,1),sd=torch.ones(1,17,1))
    for v in VARIANTS:
        fit(root/v,data,v,17,cfg,refit_epochs=2)
        assert ready(root/v)
        m = read(root/v/"done.json")
        assert (m["text_weight"]>0)==(v in "BD") and (m["channel_drop"]>0)==(v in "CD")
    fit(root/"restart",data,"D",17,cfg,refit_epochs=2,stop=1)
    assert not ready(root/"restart")
    fit(root/"restart",data,"D",17,cfg,refit_epochs=2)
    a,b = [load(root/v/"best.pt","cpu")["model"] for v in ("D","restart")]
    assert all(torch.equal(a[k],b[k]) for k in a)
    data.update(q=torch.randn(2000,17,100),centers=torch.randn(10,200,768))
    fit(root/"dev",data,"B",17,dict(cfg,epochs=1))
    m = read(root/"dev/done.json")
    assert m["best_epoch"]==1 and np.isfinite(m["validation"]["val_loss"])
    with patch("training.evaluate", return_value={"val_loss":2.}):
        fit(root/"ties",data,"A",17,dict(cfg,epochs=4,patience=1))
        assert read(root/"ties/done.json")["best_epoch"] == 1
        assert len(read(root/"ties/history.json")) == 2


def check_inference():
    net = SpatialDecoder(63,250,False).eval()
    eeg = np.random.default_rng(5).standard_normal((9,63,250),dtype="f4")
    centers = np.random.default_rng(17).standard_normal((200,768),dtype="f4")
    before = centers.copy()
    w = dict(model=net.state_dict(),mu=torch.zeros(1,63,1),sd=torch.ones(1,63,1),refit=True)
    scores = predict(w,eeg,centers,"cpu")
    with torch.no_grad():
        np.testing.assert_allclose(scores,(net(torch.from_numpy(eeg)) @ torch.from_numpy(before).T).numpy(),atol=1e-6)
    assert np.array_equal(before,centers)
    try:
        predict(dict(w,refit=False),eeg,centers,"cpu")
    except ValueError:
        pass
    else:
        raise AssertionError("接受了开发权重")


def check_stages(root):
    assert jobs(0,2)+jobs(1,2)==jobs(0,1) and len(list(grid(SEEDS)))==200
    assert len(list(grid(SEEDS[:1])))==40
    rows = [dict(subject=s,seed=t,variant=v,top1=15+(v=="D"),top5=42+(v=="D"))
            for s,t,v,k in grid(SEEDS)]
    stats,_ = summarize(rows,SEEDS,False)
    assert stats["allow_refit"]
    assert not summarize([r for r in rows if r["seed"]==17],[17],False)[0]["allow_refit"]
    assert summarize(rows,SEEDS,True)[0]["variants"]["D"]["above_both"]
    for r in rows:
        r.update(top1=15.5+0.5*(r["seed"]==17),top5=42.5+0.5*(r["seed"] in SEEDS[:3]))
    assert not summarize(rows,SEEDS,True)[0]["variants"]["D"]["above_both"]
    assert not summarize(rows,SEEDS,False)[0]["allow_refit"]
    for action in (lambda: frozen_records({"run":{"best_epoch":2}},{"run":3}),
                   lambda: lock(root/"identity.json",{})):
        try:
            action()
        except RuntimeError:
            pass
        else:
            raise AssertionError("未拒绝不匹配的锁定记录")
    pack(root,"check")
    with zipfile.ZipFile(root.parent/"v3_check_return.zip") as z:
        assert "identity.json" in z.namelist() and not any(n.endswith(".pt") for n in z.namelist())


def check_pipeline(root):
    """用模拟任务替代 GPU 进程，检查正式入口和文件交接。"""
    root.mkdir()
    calls = []
    def fake_spawn(worker,args,nprocs,join):
        calls.append(worker.__name__)
        if worker is pipeline.training_worker:
            _,folder,seeds,epochs = args
            for s,t,v,name in grid(seeds):
                d = folder/name
                d.mkdir(parents=True,exist_ok=True)
                (d/"best.pt").write_bytes(b"fixture")
                pipeline.atomic(d/"history.json",[])
                selected = 2 if epochs is None else epochs[name]
                meta = dict(best_epoch=selected,params=10,train_seconds=1,peak_bytes=0,
                            sha256=pipeline.digest(d/"best.pt"))
                if epochs is None:
                    meta["validation"] = dict(val_top1=11+(v=="D"),val_top5=30+(v=="D"),val_loss=1.)
                pipeline.atomic(d/"done.json",meta)
        else:
            _,folder,stamps = args
            for name,stamp in stamps.items():
                d = folder/"test"/name
                d.mkdir(parents=True,exist_ok=True)
                np.save(d/"scores.npy",np.zeros(1))
                pipeline.atomic(d/"done.json",dict(top1=10.,top5=30.,macro_f1=8.,seconds=1,
                                weights=stamp,sha256=pipeline.digest(d/"scores.npy")))
    with patch.object(pipeline,"spawn",fake_spawn), patch.object(pipeline,"preflight") as preflight:
        pipeline.stage_run("screen",2,root)
        assert not read(root/"screen_summary.json")["allow_refit"]
        try:
            pipeline.stage_run("test",2,root)
        except RuntimeError:
            pass
        else:
            raise AssertionError("试跑后不应能直接测试")
        pipeline.stage_run("expand",2,root)
        pipeline.stage_run("refit",2,root)
        assert len(read(root/"frozen.json"))==200
        assert all(not call.kwargs.get("test") for call in preflight.call_args_list)
        with patch.object(pipeline,"text_assets",side_effect=AssertionError("推理加载了文本")):
            pipeline.stage_run("test",2,root)
        assert calls == ["training_worker"]*3 + ["test_worker"]
        assert (root/"test_runs.csv").exists()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请不要使用 python -O 跳过断言")
    torch.set_num_threads(2)
    torch.manual_seed(17)
    check_splits(text_assets())
    check_losses()
    check_inference()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)/"runs"
        root.mkdir()
        lock(root/"identity.json",identity())
        with redirect_stdout(StringIO()):
            check_fit(root)
            check_stages(root)
            check_pipeline(Path(tmp)/"mock")
    print("V3 CPU 自检全部通过。仅使用合成 EEG，未访问正式测试数据。")
