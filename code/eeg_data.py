"""教学库只取训练记录。正式版只接受固定发布版本，用分块平均控制内存。"""
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
from autodl_setup import verify, FILES

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
TRAIN_FEATURE = "dnn_feature/clip_feature_maps_training.npy"
CENTER = "dnn_feature/center_clip.npy"


def image_features(root, test=False):
    key = CENTER if test else TRAIN_FEATURE
    verify(root / key, key)
    x = np.load(root / key, allow_pickle=False).squeeze()
    if x.shape != ((200 if test else 16540), 768) or not np.isfinite(x).all():
        raise ValueError("图像特征形状或数值异常")
    return x


def split_indices(seed, quick=False):
    # 固定按概念分组，验证类的第 1 张做 EEG 查询，另外 9 张组成候选中心。
    ids = np.random.default_rng(seed).permutation(1654)
    groups = ids[200:264] if quick else ids[200:]
    def rows(classes):
        return classes[:, None] * 10 + np.arange(10)
    return rows(groups).ravel(), rows(ids[:200])


def teaching(path):
    """读取图片顺序，并验证每连续十个索引为同一类。禁止取教学测试记录。"""
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        meta = dict(db.execute("select key,value from metadata"))
        if json.loads(meta["train_eeg_shape"]) != [16540, 4, 17, 100]:
            raise ValueError("教学库结构不匹配")
        rows = db.execute("SELECT pair_index,concept,eeg_zlib_float32 FROM pairs "
                          "WHERE split='train' ORDER BY pair_index")
        out = np.empty((16540, 17, 100), np.float32)
        for i, (idx, name, buf) in enumerate(rows):
            if idx != i or int(name.split('_')[0]) != i // 10 + 1:
                raise ValueError(f"教学库图片顺序异常 {idx}")
            out[i] = np.frombuffer(zlib.decompress(buf), "<f4").reshape(4, 17, 100).mean(0)
        if i != 16539 or not np.isfinite(out).all():
            raise ValueError("教学训练数据不完整")
        return out
    finally:
        db.close()


def payload_offset(header, nbytes):
    """固定源文件虽以 .npy 结尾，实际为协议 4 pickle。定位首个连续的 float64 数组。"""
    if not header.startswith(b"\x80\x04\x95") or b"preprocessed_eeg_data" not in header:
        raise ValueError("EEG 文件头与发布版本不符")
    pos = 11 + int.from_bytes(header[3:11], "little")
    width = {b"B": 4, b"\x8e": 8}.get(header[pos:pos + 1])
    if not width or int.from_bytes(header[pos+1:pos+1+width], "little") != nbytes:
        raise ValueError("EEG 数组长度不符")
    return pos + 1 + width


def average_trials(raw, out):
    # 每块不超过约 80 MB，逐图对所有重复测量等权平均。
    step = max(1, 640 // raw.shape[1])
    for start in range(0, len(raw), step):
        chunk = raw[start:start + step]
        y = chunk.mean(axis=1, dtype=np.float64).astype(np.float32)
        if not np.isfinite(y).all():
            raise ValueError(f"非有限 EEG 值，块起点 {start}")
        out[start:start+step] = y


def formal(root, subject, test=False):
    """首次使用前比对源文件哈希。避免反序列化 pickle，直接映射已校验的数组。"""
    split = "test" if test else "training"
    key = f"Preprocessed_data_250Hz/sub-{subject:02d}/preprocessed_eeg_{split}.npy"
    path = root / key
    shape = (200, 80, 63, 250) if test else (16540, 4, 63, 250)
    target = (shape[0], *shape[2:])
    cache = root / "averages" / f"{subject:02d}_{split}_{FILES[key][1][:16]}.npy"
    if not cache.exists():
        verify(path, key)
        with path.open("rb") as f:
            offset = payload_offset(f.read(256), int(np.prod(shape)) * 8)
            # NICE 记录的 times 可能还含刺激前 50 点，信号本身已经截去这部分。
            f.seek(-2006, 2)
            times = np.frombuffer(f.read(2000), dtype="<f8")
            if not np.allclose(times, np.arange(250) / 250, atol=1e-6):
                raise ValueError("时间轴不符合 0–996 ms、250 Hz 规格")
        raw = np.memmap(path, mode="r", dtype="<f8", offset=offset, shape=shape)
        cache.parent.mkdir(exist_ok=True, parents=True)
        tmp = cache.with_suffix(".tmp.npy")
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32", shape=target)
        average_trials(raw, out)
        out.flush()
        del out, raw
        tmp.replace(cache)
    x = np.load(cache, mmap_mode="r", allow_pickle=False)
    if x.shape != target or x.dtype != np.float32:
        raise ValueError("平均缓存维度异常")
    return x


def prepare(eeg, image, seed, quick):
    rows, val = split_indices(seed, quick)
    x = eeg[rows]
    # 训练部分的逐通道统计量同时用于验证、测试，避免泄漏。
    mu = x.mean(axis=(0, 2), keepdims=True, dtype=np.float64).astype("f4")
    sd = x.std(axis=(0, 2), keepdims=True, dtype=np.float64).astype("f4").clip(min=1e-6)
    x -= mu
    x /= sd
    query = (eeg[val[:, 0]] - mu) / sd
    centers = image[val[:, 1:]].mean(1)
    return (x, image[rows], query, centers), (mu, sd), (rows, val)
