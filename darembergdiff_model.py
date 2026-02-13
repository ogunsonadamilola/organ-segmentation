import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ======================
# Time Embedding (sinusoidal)
# ======================
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)

# ======================
# Haar-like Downsample
# ======================
class HaarDownsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(
            channels, channels,
            kernel_size=2, stride=2,
            groups=channels, bias=False
        )
        nn.init.constant_(self.conv.weight, 0.25)

    def forward(self, x):
        return self.conv(x)

# ======================
# Double Conv with time conditioning
# ======================
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
        )
        self.time_proj = nn.Linear(time_dim, out_ch)

    def forward(self, x, t):
        h = self.net(x)
        time_emb = self.time_proj(t)[:, :, None, None]
        return h + time_emb

# ======================
# Memory-efficient SCSA
# ======================
class MemoryEfficientSCSA(nn.Module):
    def __init__(self, channels, pool_size=16):
        super().__init__()
        self.pool_size = pool_size
        self.qkv_conv = nn.Conv2d(channels, channels * 3, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        pooled = F.adaptive_avg_pool2d(x, (self.pool_size, self.pool_size))
        qkv = self.qkv_conv(pooled).reshape(B, 3, C, self.pool_size*self.pool_size)
        q, k, v = qkv[:,0], qkv[:,1], qkv[:,2]
        attn = torch.softmax(torch.einsum('bcp,bcq->bpq', q, k) / math.sqrt(C), dim=-1)
        out = torch.einsum('bpq,bcq->bcp', attn, v)
        out = out.view(B, C, self.pool_size, self.pool_size)
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        return x + self.gamma * out

# ======================
# DarembergDiff UNet
# ======================
class DarembergDiff(nn.Module):
    def __init__(self, in_channels=4, base_ch=64, time_dim=256):  # <- 4 channels for boosted
        super().__init__()

        self.time_embed = nn.Sequential(
            TimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )

        # Encoder
        self.enc1 = DoubleConv(in_channels, base_ch, time_dim)
        self.down1 = HaarDownsample(base_ch)

        self.enc2 = DoubleConv(base_ch, base_ch * 2, time_dim)
        self.down2 = HaarDownsample(base_ch * 2)

        self.enc3 = DoubleConv(base_ch * 2, base_ch * 4, time_dim)

        # Decoder
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = DoubleConv(base_ch * 4 + base_ch * 2, base_ch * 2, time_dim)

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = DoubleConv(base_ch * 2 + base_ch, base_ch, time_dim)

        # Memory-efficient attention at decoder output
        self.scsa5 = MemoryEfficientSCSA(base_ch, pool_size=16)

        # Output: predicted noise
        self.out = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, xt, t, cond):
        t_emb = self.time_embed(t)
        x = torch.cat([xt, cond], dim=1)  # B,4,H,W for boosted

        e1 = self.enc1(x, t_emb)
        e2 = self.enc2(self.down1(e1), t_emb)
        e3 = self.enc3(self.down2(e2), t_emb)

        d2 = self.up2(e3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1), t_emb)

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1), t_emb)

        # Memory-efficient SCSA
        d1 = self.scsa5(d1)

        return self.out(d1)
