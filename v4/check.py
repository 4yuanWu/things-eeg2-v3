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
import losses
import teacher

from training import (CONFIG, SpatialDecoder, fit, load,
                      prepare, read, ready, split_indices)
from pipeline import (SEEDS, VARIANTS, frozen_records, grid, identity, jobs, lock,
                      pack, predict, summarize)


def check_splits():
    rng = np.random.default_rng(1)
    teacher_rows = rng.standard_normal((16540,10),dtype=np.float32)
    images = rng.standard_normal((16540,768),dtype=np.float32)
    eeg = rng.standard_normal((16540,2,3),dtype=np.float32)
    for seed in SEEDS:
        tr, val = split_indices(seed)
        assert len(tr)==14540 and val.shape==(200,10)
        assert np.array_equal(np.sort(np.r_[tr,val.ravel()]),np.arange(16540))
        assert not np.intersect1d(tr//10,val[:,0]//10).size
    tr,val = split_indices(17)
    eeg[val.ravel()] += 100
    data = prepare(eeg,images,teacher_rows,17,"cpu")
    assert data["mu"].abs().max() < 0.05
    assert torch.equal(data["teacher"],torch.from_numpy(teacher_rows[tr]))
    assert data["galleries"].shape == (10,1454,768)
    for j in range(10):
        expected = np.delete(images[tr[:30]].reshape(3,10,768),j,axis=1).mean(1)
        np.testing.assert_allclose(data["galleries"][j,:3],expected,atol=1e-6)
    for i in range(10):
        true = images[np.delete(val,i,axis=1)].mean(1)
        np.testing.assert_allclose(data["centers"][i],true,atol=1e-6)
        q = (eeg[val[:,i]]-data["mu"].numpy()) / data["sd"].numpy()
        np.testing.assert_allclose(data["q"][i*200:(i+1)*200],q)
    data = prepare(eeg,images,teacher_rows,17,"cpu",refit=True)
    assert "q" not in data and len(data["teacher"]) == 16540 and len(data["x"]) == 16540


def check_teacher_cache(root):
    folder = root/"v4_teacher"
    folder.mkdir()
    path = folder/"eva_train.npy"
    np.save(path,np.eye(4,dtype=np.float32))
    info = dict(model=teacher.MODEL, weights_sha256=teacher.MODEL_SHA,
                images_sha256=teacher.IMAGE_SHA, csv_sha256=teacher.CSV_SHA,
                features_sha256=teacher.digest(path))
    pipeline.atomic(folder/"eva_train.json",info)
    with patch.multiple(teacher, N=4, DIM=4):
        matrix, meta = teacher.teacher_cache(root, info["features_sha256"])
        assert meta==info and np.array_equal(matrix,np.eye(4))
        del matrix
        np.save(path,np.eye(4,dtype=np.float32)[::-1])
        try:
            teacher.teacher_cache(root)
        except ValueError:
            pass
        else:
            raise AssertionError("EVA 特征行序被改动后仍通过校验")


def check_fit(root):
    cfg = dict(CONFIG,epochs=2,batch=8)
    x = torch.randn(30,17,100)
    data = dict(x=x, image=F.normalize(torch.randn(len(x),768),dim=1),
                teacher=F.normalize(torch.randn(len(x),12),dim=1),
                mu=torch.zeros(1,17,1),sd=torch.ones(1,17,1))
    data["galleries"] = losses.leave_one_out_galleries(data["image"])
    for v in VARIANTS:
        fit(root/v,data,v,17,cfg,refit_epochs=2)
        assert ready(root/v)
        m = read(root/v/"done.json")
        assert (m["prototype_weight"]>0)==(v in "BD") and (m["teacher_weight"]>0)==(v in "CD")
    fit(root/"restart",data,"D",17,cfg,refit_epochs=2,stop=1)
    assert not ready(root/"restart")
    fit(root/"restart",data,"D",17,cfg,refit_epochs=2)
    a,b = [load(root/v/"best.pt","cpu")["model"] for v in ("D","restart")]
    assert all(torch.equal(a[k],b[k]) for k in a)
    data.update(q=torch.randn(2000,17,100),centers=torch.randn(10,200,768))
    fit(root/"dev",data,"B",17,dict(cfg,epochs=1))
    m = read(root/"dev/done.json")
    assert m["best_epoch"]==1 and np.isfinite(m["validation"]["val_loss"])
    fit(root/"control",data,"A",17,dict(cfg,epochs=1))
    source = root/"control"
    rec = read(source/"done.json")
    rec.update(text_weight=0.,channel_drop=0.)
    pipeline.atomic(source/"done.json",rec)
    assert pipeline.reuse_control(source,root/"reuse",data,17)
    with np.load(root/"reuse/validation_ranks.npz") as saved:
        assert saved["rank"].shape == (10,200)
        assert np.isclose((saved["rank"]<=5).mean()*100,rec["validation"]["val_top5"])
    assert not pipeline.reuse_control(source,root/"mismatch",data,29)
    (source/"best.pt").unlink()
    assert not pipeline.reuse_control(source,root/"zip_only",data,17)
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
    with zipfile.ZipFile(root.parent/"v4_check_return.zip") as z:
        assert "identity.json" in z.namelist() and not any(n.endswith(".pt") for n in z.namelist())


def check_pipeline(root):
    """用模拟任务替代 GPU 进程，检查正式入口和文件交接。"""
    root.mkdir()
    calls = []
    def fake_spawn(worker,args,nprocs,join):
        calls.append(worker.__name__)
        if worker is pipeline.training_worker:
            _,folder,seeds,variants,epochs,teacher_hash,reuse = args
            for s,t,v,name in grid(seeds,variants):
                d = folder/name
                d.mkdir(parents=True,exist_ok=True)
                (d/"best.pt").write_bytes(b"fixture")
                pipeline.atomic(d/"history.json",[])
                selected = 2 if epochs is None else epochs[name]
                meta = dict(best_epoch=selected,params=10,train_seconds=1,peak_bytes=0,
                            sha256=pipeline.digest(d/"best.pt"))
                if epochs is None:
                    meta["validation"] = dict(val_top1=11+(v=="D"),val_top5=30+(v=="D"),val_loss=1.)
                    rank = np.full(2000,10,dtype="u1")
                    rank[:600+20*(v=="D")] = 3
                    rank[:220+20*(v=="D")] = 1
                    np.savez(d/"validation_ranks.npz",rank=rank.reshape(10,200))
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
        with patch.object(pipeline,"teacher_cache",side_effect=AssertionError("A/B read teacher cache")):
            pipeline.stage_run("screen",2,root)
        assert set(read(root/"screen_summary.json")["variants"]) == {"A","B"}
        assert len(list((root/"validation").rglob("done.json")))==20
        assert not read(root/"screen_summary.json")["allow_refit"]
        try:
            pipeline.stage_run("test",2,root)
        except RuntimeError:
            pass
        else:
            raise AssertionError("试跑后不应能直接测试")
        with patch.object(pipeline,"teacher_cache",return_value=(None,dict(features_sha256="fixture"))):
            pipeline.stage_run("screen-all",2,root)
            changes = read(root/"screen-all_summary.json")["paired"]["D-A"]
            assert changes["top1_gained"] == changes["top5_gained"] == 200
            assert changes["top5_lost"] == 0
            assert len(list((root/"validation").rglob("done.json")))==40
            pipeline.stage_run("expand",2,root)
            pipeline.stage_run("refit",2,root)
        assert len(read(root/"frozen.json"))==200
        assert all(not call.kwargs.get("test") for call in preflight.call_args_list)
        with patch.object(pipeline,"teacher_cache",side_effect=AssertionError("推理加载了 EVA")):
            pipeline.stage_run("test",2,root)
        assert calls == ["training_worker"]*4 + ["test_worker"]
        assert (root/"test_runs.csv").exists()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请不要使用 python -O 跳过断言")
    torch.set_num_threads(2)
    torch.manual_seed(17)
    assert len(teacher.manifest())==16540
    check_splits()
    losses.self_check()
    check_inference()
    with TemporaryDirectory() as tmp:
        check_teacher_cache(Path(tmp))
        root = Path(tmp)/"runs"
        root.mkdir()
        lock(root/"identity.json",identity())
        with redirect_stdout(StringIO()):
            check_fit(root)
            check_stages(root)
            check_pipeline(Path(tmp)/"mock")
    print("V4 CPU 自检全部通过。仅使用合成 EEG，未访问正式测试数据。")
