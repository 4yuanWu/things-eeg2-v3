"""Estimate training-only residual correlations and temporal repeatability before whitening."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v4"))
from pipeline import DATA, SUBJECTS, SEEDS, BASE
from eeg_data import payload_offset, split_indices
from autodl_setup import verify
from results import table
from training import atomic


def residual_stats(raw, train, times):
    # Split the four repetitions into 2+2 in all three possible ways.
    # Average these three inner products to remove dependence on repetition order.
    channels = raw.shape[2]
    gram = np.zeros((channels,channels))
    windows = [(0,.1),(.1,.3),(.3,.5),(.5,.8),(.8,1.)]
    bins = [(times>=lo-1e-7)&(times<hi-1e-7) for lo,hi in windows]
    sums = np.zeros((len(windows),3))
    total = np.zeros((channels,len(times)))
    for ids in np.array_split(np.sort(train), (len(train)+63)//64):
        x = np.asarray(raw[ids],dtype=np.float64)
        if x.shape[1] != 4 or not np.isfinite(x).all():
            raise ValueError("需使用每张训练图的四次有效 EEG")
        avg = x.mean(1)
        total += avg.sum(0)
        residual = (x-avg[:,None]).transpose(0,1,3,2).reshape(-1,channels)
        gram += residual.T @ residual
        for j in (1,2,3):
            first = (x[:,0]+x[:,j])/2
            other = 2*avg-first
            for i,mask in enumerate(bins):
                a,b = first[...,mask],other[...,mask]
                sums[i] += [(a*b).sum(),(a*a).sum(),(b*b).sum()]
    if np.min(gram.diagonal()) <= 0:
        raise ValueError("训练重复残差中有零方差电极")
    scale = np.sqrt(gram.diagonal())
    corr = gram / scale[:,None] / scale[None,:]
    eig = np.linalg.eigvalsh(corr)
    off = np.abs(corr[~np.eye(channels,dtype=bool)])
    result = dict(train_images=len(train),channels=channels,mean_abs_offdiag=float(off.mean()),
                  p95_abs_offdiag=float(np.quantile(off,.95)),min_eigenvalue=float(eig[0]),
                  max_eigenvalue=float(eig[-1]))
    for i,(lo,hi) in enumerate(windows):
        if not bins[i].any():
            continue
        # Subtract the across-image average before comparing the two halves.
        xy,aa,bb = sums[i]/3 - (total[:,bins[i]]**2).sum()/len(train)
        result[f"repeatability_{round(1000*lo)}_{round(1000*hi)}ms"] = float(xy / max((aa+bb)/2,1e-20))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed",type=int,choices=SEEDS,default=17)
    args = ap.parse_args()
    out = BASE/"results_v5_noise"
    out.mkdir(exist_ok=True)
    train,_ = split_indices(args.seed)
    report,missing = [],[]
    shape = (16540,4,63,250)
    for sub in SUBJECTS:
        name = f"Preprocessed_data_250Hz/sub-{sub:02d}/preprocessed_eeg_training.npy"
        path = DATA/name
        if not path.is_file():
            missing.append(sub)
            continue
        verify(path,name)
        with path.open("rb") as f:
            offset = payload_offset(f.read(256), int(np.prod(shape))*8)
        raw = np.memmap(path,mode="r",dtype="<f8",offset=offset,shape=shape)
        stats = residual_stats(raw,train,np.arange(250)/250)
        entry = dict(subject=sub,seed=args.seed,**stats)
        report.append(entry)
        print(json.dumps(entry),flush=True)
        del raw
    target = out/f"noise_seed_{args.seed}.json"
    atomic(target,dict(subjects=report,missing=missing,seed=args.seed))
    if report:
        table(out/f"noise_seed_{args.seed}.csv",report)
    if missing:
        print("缺少四次独立重复文件的被试",missing,"仅有平均缓存无法恢复残差。")
    print("噪声诊断结果",target)


if __name__=="__main__":
    main()
