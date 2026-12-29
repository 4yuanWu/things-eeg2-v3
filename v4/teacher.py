"""Extract frozen EVA02-L/14 features for V4 C/D in the exact NICE training order."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import tarfile
import time

import numpy as np
import torch
from training import BASE, atomic, digest, read

MANIFEST = BASE / "v3/assets/train.csv"
CSV_SHA = "cea8919edf4ada07b87d8977c4f8afd5260af5d7f3db77b7bec5438d7682b398"
MODEL = "EVA02-L-14"
MODEL_REPO = "timm/eva02_large_patch14_clip_224.merged2b_s4b_b131k"
MODEL_REV = "bf4190eb65dd5204ffb03e980108beb1200e0873"
MODEL_SHA = "00af04296f09f24dcc69559440a80b7a44daf4855a72827e016067e6e571b851"
IMAGE_REPO = "LidongYang/EEG_Image_decode"
IMAGE_REV = "dbe34bb2407164f70883c661c76664f0d596e522"
IMAGE_SHA = "5e5a444f4ae6e2b1bf911e4c579b5e5f53184cab9bd9c25240bf1196e1d02680"
N, DIM = 16540, 768


def manifest():
    if digest(MANIFEST) != CSV_SHA:
        raise ValueError("训练文件名清单与 V3 发布版本不符")
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    paths = {}
    for i, row in enumerate(rows):
        if int(row["index"]) != i or int(row["text_row"]) != i // 10:
            raise ValueError(f"训练行序异常 {i}")
        paths[f"images_set/training_images/{row['concept']}/{row['image_file']}"] = i
    if len(paths) != N or len(rows) != N:
        raise ValueError("训练清单存在重复或缺失")
    return paths


def source(folder, filename, repo, revision, sha, kind):
    path = folder / filename
    if not path.is_file():
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(repo_id=repo, repo_type=kind, filename=filename,
                                    revision=revision, local_dir=str(folder)))
    if digest(path) != sha:
        raise ValueError(f"SHA-256 不符，请核对文件版本 {path}")
    return path


def teacher_cache(data, expected=None):
    path = data / "v4_teacher"
    array = path / "eva_train.npy"
    info = path / "eva_train.json"
    if not info.is_file() or not array.is_file():
        raise FileNotFoundError("请先运行 python v4/teacher.py 生成 EVA 训练特征")
    meta = read(info)
    if (meta["model"] != MODEL or meta["weights_sha256"] != MODEL_SHA
            or meta["images_sha256"] != IMAGE_SHA or meta["csv_sha256"] != CSV_SHA
            or digest(MANIFEST) != CSV_SHA or digest(array) != meta["features_sha256"]
            or (expected is not None and meta["features_sha256"] != expected)):
        raise ValueError("EVA 特征、权重或图片清单与锁定版本不符")
    x = np.load(array, allow_pickle=False, mmap_mode="r")
    if (x.shape != (N, DIM) or x.dtype != np.float32
            or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4)):
        raise ValueError("EVA 缓存必须包含 16540 行 768 维单位向量")
    return x,meta


def read_images(archive):
    # Only read whitelisted training JPEG members. Never unpack paths or load pickles.
    paths = manifest()
    blobs = [None] * N
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or member.name not in paths:
                continue
            i = paths[member.name]
            if blobs[i] is not None:
                raise ValueError(f"重复的训练图像 {i}")
            with tar.extractfile(member) as stream:
                blobs[i] = stream.read()
    missing = [i for i,x in enumerate(blobs) if not x]
    if missing:
        raise ValueError(f"训练图像缺少 {len(missing)} 行，首行 {missing[0]}")
    return blobs


@torch.inference_mode()
def encode(model, preprocess, blobs, device):
    from PIL import Image
    tensors = []
    for jpeg in blobs:
        with Image.open(io.BytesIO(jpeg)) as im:
            tensors.append(preprocess(im.convert("RGB")))
    x = torch.stack(tensors).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type=="cuda"):
        features = model.encode_image(x)
    vals = torch.nn.functional.normalize(features.float(),dim=1).cpu().numpy()
    if vals.shape != (len(blobs), DIM) or not np.allclose(np.linalg.norm(vals,axis=1),1,atol=1e-4):
        raise ValueError("EVA 输出异常")
    return vals


def extract(data, device, batch, smoke=False):
    folder = data / "v4_teacher"
    folder.mkdir(parents=True, exist_ok=True)
    info = folder / "eva_train.json"
    if info.exists() and not smoke:
        teacher_cache(data)
        print("已核验完整 EVA 缓存",folder)
        return
    import open_clip
    import timm
    started = time.perf_counter()
    archive = source(folder,"images_set.tar.gz",IMAGE_REPO,IMAGE_REV,IMAGE_SHA,"dataset")
    weights = source(folder,"open_clip_model.safetensors",MODEL_REPO,MODEL_REV,MODEL_SHA,"model")
    blobs = read_images(archive)
    print("已逐行核对 16540 张训练图片",flush=True)
    model,_,preprocess = open_clip.create_model_and_transforms(MODEL,pretrained=str(weights),device=device)
    model.eval().requires_grad_(False)
    if smoke:
        sample = encode(model,preprocess,[blobs[i] for i in (0,1,9,10,8250,N-1)],device)
        print("EVA 真实图片自检通过",sample.shape)
        return
    metadata = dict(model=MODEL, weights_sha256=MODEL_SHA, images_sha256=IMAGE_SHA,
                    csv_sha256=CSV_SHA, open_clip=open_clip.__version__, timm=timm.__version__,
                    torch=str(torch.__version__), device=str(device), batch=batch)
    checkpoint = folder/"progress.json"
    partial = folder/"partial.npy"
    start = 0
    previous = 0.
    if checkpoint.exists() and partial.is_file():
        state = read(checkpoint)
        if state["config"] != metadata:
            raise ValueError("EVA 提取断点配置不同，请沿用相同环境与批量")
        start,previous = state["next_row"],state["seconds"]
    matrix = np.lib.format.open_memmap(partial,mode="r+" if start else "w+",
                                       dtype=np.float32,shape=(N,DIM))
    for i in range(start,N,batch):
        end = min(i+batch,N)
        matrix[i:end] = encode(model,preprocess,blobs[i:end],device)
        if (i//batch+1)%10==0 or end==N:
            matrix.flush()
            atomic(checkpoint,dict(config=metadata,next_row=end,
                                   seconds=previous+time.perf_counter()-started))
            print(f"EVA {end}/{N}",flush=True)
    del matrix
    array = folder/"eva_train.npy"
    partial.replace(array)
    metadata.update(features_sha256=digest(array),seconds=previous+time.perf_counter()-started)
    atomic(info,metadata)
    teacher_cache(data)
    checkpoint.unlink(missing_ok=True)
    print("已完成",array,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch",type=int,default=64)
    parser.add_argument("--smoke",action="store_true",help="核对全部图片并用六张真实图片验证模型")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch 应为正整数")
    data = Path(os.environ.get("V4_DATA",os.environ.get("V3_DATA",BASE/"data"))).expanduser().resolve()
    torch.set_num_threads(4)
    extract(data,torch.device(args.device),args.batch,args.smoke)
