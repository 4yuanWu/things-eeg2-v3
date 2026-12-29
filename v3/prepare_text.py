"""仅在重建文本特征时需要教学 SQLite 和 OpenAI CLIP。只查训练元数据及抽查图片。"""
import argparse
import csv
import hashlib
import io
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from eeg_data import image_features, DATA, TRAIN_FEATURE
from autodl_setup import FILES

WEIGHT_SHA = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
# 按本地训练图片核对有编号的词义，类 ID 仍保留原值。
SENSES = {
    "bat": ["flying bat", "sports bat"],
    "baton": ["conductor's baton", "police baton", "twirling baton"],
    "bow": ["hair bow", "archery bow", "gift bow"],
    "bracelet": ["watch strap", "jewelry bracelet"],
    "button": ["sewing button", "snap fastener"],
    "calf": ["young cow", "calf muscle"],
    "camera": ["still camera", "video camera"],
    "chest": ["human chest"],
    "chicken": ["chicken meat", "live chicken"],
    "clipper": ["pruning shears", "nail clipper"],
    "crystal": ["frost crystal", "quartz crystal"],
    "file": ["metal hand file", "document folder"],
    "hook": ["door hook latch", "hanging hook"],
    "juicer": ["manual citrus juicer", "electric juicer"],
    "mold": ["baking mold", "fungal mold"],
    "mouse": ["mouse animal", "computer mouse"],
    "pepper": [None, "bell pepper vegetable"],
    "pipe": ["smoking pipe", "plumbing pipe"],
    "punch": ["fruit punch"],
    "rack": ["wire magazine rack", "storage shelf rack"],
    "screen": ["projection screen", "mesh screen"],
    "shell": ["ammunition casing", "seashell", "nut shell"],
    "stamp": ["postage stamp", "rubber stamp"],
    "stove": ["kitchen stove", "wood burning stove"],
    "straw": ["dried straw", "drinking straw"],
    "tank": ["military tank", "gas cylinder"],
    "walker": ["walking aid for adults", "baby walker"],
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def manifest(db):
    rows = db.execute("SELECT pair_index,concept,concept_things,image_file FROM pairs "
                      "WHERE split='train' ORDER BY pair_index").fetchall()
    paths = [c + "/" + f for _, c, _, f in rows]
    if len(set(paths)) != 16540 or paths != sorted(paths) or len(rows) != 16540:
        raise ValueError("图片清单与 NICE 训练路径排序不符")
    prompts = []
    for i, (index, concept, original, name) in enumerate(rows):
        num, word = concept.split("_", 1)
        if index != i or int(num) != i // 10 + 1 or (concept, original) != rows[i//10*10][1:3]:
            raise ValueError(f"概念与训练行号不符 {i}")
        if i % 10 == 0:
            sense = SENSES[word[:-1]][int(word[-1])-1] if word[-1].isdigit() else word.replace("_", " ")
            if not sense:
                raise ValueError(word)
            prompts.append("a photo of a " + sense)
    if len(set(prompts)) != 1654:
        raise ValueError("存在提示词冲突，需复查词义")
    return rows, prompts


@torch.no_grad()
def build(db, out, weights, device):
    import clip
    from PIL import Image
    started = time.perf_counter()
    rows, prompts = manifest(db)
    if digest(weights) != WEIGHT_SHA:
        raise ValueError("要求 OpenAI 官方 ViT-L-14.pt 权重")
    model, transform = clip.load(str(weights), device=device, jit=False)
    model.eval()
    # 原脚本按训练路径排序。检查两端、全程等间隔样本以及全部编号概念。
    ids = sorted(set(np.linspace(0, 16539, 48, dtype=int).tolist()) |
                 {i for i, r in enumerate(rows) if i % 10 == 0 and r[1][-1].isdigit()})
    data_root = Path(os.environ.get("V3_DATA", DATA)).expanduser().resolve()
    gallery = F.normalize(torch.from_numpy(image_features(data_root)).float(), dim=1)
    audit = []
    for start in range(0, len(ids), 8):
        block = ids[start:start+8]
        images = []
        for i in block:
            blob, = db.execute("SELECT image_bytes FROM pairs WHERE split='train' AND pair_index=?", (i,)).fetchone()
            with Image.open(io.BytesIO(blob)) as im:
                images.append(transform(im.convert("RGB")))
        z = F.normalize(model.encode_image(torch.stack(images).to(device)).float(), dim=1)
        sim = z.cpu() @ gallery.T
        for i, score in zip(block, sim):
            match = int(score.argmax())
            gap = float(score[i] - score.topk(2).values[1])
            if match != i or not 0.95 <= float(score[i]) <= 1.001 or gap < 0.01:
                raise ValueError(f"训练图片或权重不匹配 {i=} {match=} cosine={float(score[i])}")
            audit.append(dict(index=i, nearest=match, cosine=float(score[i]), gap=gap))
    if np.mean([s["cosine"] for s in audit]) < 0.98:
        raise ValueError("抽查图片平均余弦低于 0.98")
    print("训练图片抽查", len(ids), "最低余弦", min(r["cosine"] for r in audit), flush=True)
    tokens = clip.tokenize(prompts)
    features = []
    # CLIP 文本采用因果注意力。裁掉全批 EOT 之后的 padding，并对照完整长度复核。
    probe = model.encode_text(tokens[:4].to(device)).float()
    width = int(tokens.argmax(1).max()) + 1
    tokens = tokens[:, :width]
    model.positional_embedding = torch.nn.Parameter(model.positional_embedding[:width], requires_grad=False)
    for block in model.transformer.resblocks:
        block.attn_mask = block.attn_mask[:width,:width]
    if not torch.allclose(probe, model.encode_text(tokens[:4].to(device)).float(), atol=0.0002, rtol=0.0002):
        raise ValueError("文本裁剪复核失败")
    for batch in tokens.split(32):
        features.append(F.normalize(model.encode_text(batch.to(device)).float(), dim=1).cpu())
    matrix = torch.cat(features).numpy()
    if matrix.shape != (1654, 768) or not np.isfinite(matrix).all():
        raise ValueError("文本特征异常")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "train.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["index", "concept", "concept_things", "image_file", "text_row", "prompt"])
        for r in rows:
            w.writerow([*r, r[0]//10, prompts[r[0]//10]])
    np.save(out / "text.npy", matrix, allow_pickle=False)
    info = dict(model="OpenAI CLIP ViT-L/14", weights=WEIGHT_SHA, rows=len(rows),
                train_features=FILES[TRAIN_FEATURE][1], samples=audit, device=str(device),
                seconds=time.perf_counter()-started, torch=str(torch.__version__),
                text_sha256=digest(out/"text.npy"), csv_sha256=digest(out/"train.csv"))
    (out/"audit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("完成", matrix.shape, out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite", type=Path)
    p.add_argument("--out", type=Path, default=HERE/"assets")
    p.add_argument("--weights", type=Path, default=Path.home()/".cache/clip/ViT-L-14.pt")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(4)
    with sqlite3.connect(args.sqlite.resolve().as_uri()+"?mode=ro", uri=True) as conn:
        build(conn, args.out, args.weights, args.device)
