"""Train-only reference scores. Each rotation has a different nine-image gallery."""
import torch

# The coefficient applies directly to the dot product. Report the whole grid.
PRIMARY = "k1000_w0.5"
GRID = {"raw": (0, 0.0)}
GRID.update({f"k{k}_w{w:g}": (k, w) for k in (100, 1000) for w in (0.25, 0.5, 0.75, 1.0)})


@torch.inference_mode()
def reference_bias(train_embedding, centers):
    """Only training-fold EEG embeddings may enter this function."""
    if train_embedding.ndim != 2 or centers.ndim != 3 or train_embedding.size(1) != centers.size(2):
        raise ValueError("训练表征与候选维度不符")
    if not torch.isfinite(train_embedding).all() or not torch.isfinite(centers).all():
        raise ValueError("非有限特征")
    sizes = sorted({k for k,_ in GRID.values() if k})
    out = {k: [] for k in sizes}
    for gallery in centers:
        highest = (train_embedding @ gallery.T).topk(max(sizes), dim=0, sorted=True).values
        for k in sizes:
            out[k].append(highest[:k].mean(0))
    return {k: torch.stack(values) for k,values in out.items()}


def adjusted(raw, bias, setting):
    k, weight = GRID[setting]
    if not k:
        return raw
    return raw - weight * bias[k].unsqueeze(-2)


def rankings(scores):
    if not torch.isfinite(scores).all():
        raise ValueError("非有限候选分数")
    order = scores.argsort(dim=-1, descending=True, stable=True)
    truth = torch.arange(scores.size(-1), device=scores.device)[None,:,None]
    rank = (order == truth).long().argmax(-1) + 1
    return rank.byte().cpu().numpy(), order[...,0].byte().cpu().numpy()
