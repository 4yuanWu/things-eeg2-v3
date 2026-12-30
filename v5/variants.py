"""Independent validation experiments relative to V4 D. No test or refit entry point."""
import torch
from torch import nn
from torch.nn import functional as F

GROUPS = ("multi", "smooth", "multi_smooth", "graph")


def multi_positive(z, image, ids, temperature):
    # In a shuffled batch ids are local concept indices in the training fold.
    scores = z.float() @ image.float().T / temperature
    same = ids[:,None] == ids[None,:]
    positive = scores.masked_fill(~same,-torch.inf)
    def direction(dim):
        return (scores.logsumexp(dim) - positive.logsumexp(dim)).mean()
    return (direction(1) + direction(0)) * 0.5


class LowPass(nn.Module):
    """Fixed symmetric 5-sample filter within each electrode."""
    def __init__(self):
        super().__init__()
        self.register_buffer("kernel",torch.tensor([1.,4.,6.,4.,1.]).view(1,1,5)/16)

    def forward(self, x):
        y = F.pad(x.reshape(-1,1,x.size(-1)),(2,2),mode="reflect")
        return F.conv1d(y,self.kernel).reshape_as(x).float()


class ElectrodeGraph(nn.Module):
    """Single attention head. Each sample has its own channel × channel graph."""
    def __init__(self, samples):
        super().__init__()
        self.projection = nn.Linear(samples,samples,bias=False)
        self.pair = nn.Linear(samples,2,bias=False)
        self.dropout = nn.Dropout(0.3)

    def forward(self,x):
        h = self.projection(x)
        dst,src = self.pair(h).unbind(-1)
        logits = F.leaky_relu(dst[:,:,None]+src[:,None,:],negative_slope=0.2)
        weights = logits.float().softmax(-1).to(h.dtype)
        return x + self.dropout(weights @ h)


def build(backbone, group):
    if group not in GROUPS:
        raise ValueError(group)
    # Construct the common encoder first to match V4's initialization.
    if group == "graph":
        return nn.Sequential(ElectrodeGraph(250),backbone)
    if group in ("smooth","multi_smooth"):
        return nn.Sequential(LowPass(),backbone)
    return backbone


def objective(base_loss, group, z, ix, data, config):
    tau = config["temperature"]
    total, image, center, teacher = base_loss(z,ix,data["image"],data["galleries"],
                                             data["teacher"],tau,config["prototype_weight"],
                                             config["teacher_weight"])
    if group in ("multi","multi_smooth"):
        image = multi_positive(z,data["image"][ix],ix//10,tau)
        total = image + config["prototype_weight"]*center + config["teacher_weight"]*teacher
    return total,image,center,teacher
