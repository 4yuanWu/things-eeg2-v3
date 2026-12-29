"""以时空卷积为对照，分别测试多尺度、通道重标定和显式配对损失。"""
import torch
from torch import nn
from torch.nn import functional as F

# 每个配置依次表示多尺度、通道门控、联合损失
VARIANTS = {
    "baseline": (False, False, False),
    "full": (True, True, True),
    "no_scale": (False, True, True),
    "no_gate": (True, False, True),
    "no_cos": (True, True, False),
}


class ChannelGate(nn.Module):
    """用逐通道均方根估计响应强度，输出相对于原信号的增益。"""
    def __init__(self, channels):
        super().__init__()
        width = max(4, channels // 4)
        self.net = nn.Sequential(nn.Linear(channels, width), nn.GELU(),
                                 nn.Linear(width, channels), nn.Sigmoid())

    def forward(self, x):
        rms = (x.square().mean(-1) + 1e-6).sqrt()
        return x * (2 * self.net(rms)).unsqueeze(-1)


class Decoder(nn.Module):
    def __init__(self, channels, samples, variant, dropout=0.35):
        super().__init__()
        multi, gate, self.joint = VARIANTS[variant]
        self.gate = ChannelGate(channels) if gate else nn.Identity()
        # 所有分组共 36 个时间滤波器，三种尺度的平均宽度等于单尺度宽度。
        step = 6 if samples == 250 else 2
        kernels = [2*step+1, 4*step+1, 6*step+1] if multi else [4*step+1]
        self.temporal = nn.ModuleList([
            nn.Conv2d(1, 36 // len(kernels), (1, k), padding=(0, k//2), bias=False)
            for k in kernels])
        self.spatial = nn.Sequential(
            nn.BatchNorm2d(36),
            nn.Conv2d(36, 36, (channels, 1), groups=36, bias=False),
            nn.BatchNorm2d(36), nn.ELU(),
            nn.AvgPool2d((1, 8*step+1), (1, step)),
            nn.Dropout(dropout), nn.Flatten())
        bins = 1 + (samples - (8*step+1)) // step
        self.project = nn.Sequential(nn.Linear(36*bins, 768), nn.LayerNorm(768))
        self.refine = nn.Sequential(nn.Linear(768, 256), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(256, 768))

    def forward(self, eeg):
        x = self.gate(eeg).unsqueeze(1)
        t = torch.cat([conv(x) for conv in self.temporal], dim=1)
        z = self.project(self.spatial(t))
        return F.normalize((z + self.refine(z)).float(), dim=1)


def objective(z, image, joint, temperature, weight):
    # 共享固定 CLIP 空间，匹配关系为批内对角线。
    scores = z @ F.normalize(image, dim=1).T
    labels = torch.arange(len(z), device=z.device)
    logits = scores / temperature
    loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    return loss + weight*(1 - scores.diag().mean()) if joint else loss
