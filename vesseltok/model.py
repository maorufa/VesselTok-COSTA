"""Step 3: the VesselTok autoencoder (kl_d256_m512_l4).

Minimal reimplementation of implicit_fn_attempt/im_models/vessel_tok.py (KLAutoEncoder).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 3a: Fourier positional encoding ----------
class FourierEmbed(nn.Module):
    """xyz -> [sin(f*xyz), cos(f*xyz), xyz] -> Linear -> dim, f = pi * [1, 2, ..., 128]"""

    def __init__(self, dim=256, num_freqs=8):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(num_freqs)) * math.pi)
        self.linear = nn.Linear(6 * num_freqs + 3, dim)

    def forward(self, xyz):
        proj = (xyz[..., None] * self.freqs).flatten(-2)
        return self.linear(torch.cat([proj.sin(), proj.cos(), xyz], dim=-1))


# ---------- 3b: farthest point sampling ----------
def farthest_point_sampling(xyz, padding_mask, k=512, random_start=True):
    """Pick k evenly spread points per graph; padding is never picked."""
    B, N, _ = xyz.shape
    batch = torch.arange(B, device=xyz.device)
    dist = torch.full((B, N), float("inf"), device=xyz.device)
    dist[padding_mask] = -1.0
    if random_start:
        lengths = (~padding_mask).sum(dim=1)
        current = (torch.rand(B, device=xyz.device) * lengths).long()
    else:
        current = torch.zeros(B, dtype=torch.long, device=xyz.device)
    idx = torch.empty(B, k, dtype=torch.long, device=xyz.device)
    for i in range(k):
        idx[:, i] = current
        d = ((xyz - xyz[batch, current][:, None]) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        current = dist.argmax(dim=1)
    return xyz[batch[:, None], idx], idx


# ---------- 3c: attention blocks ----------
class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = (torch.rand(x.shape[0], *([1] * (x.dim() - 1)), device=x.device) >= self.p).to(x.dtype)
        return x * keep / (1 - self.p)


class Attention(nn.Module):
    def __init__(self, dim, context_dim=None, heads=8, dim_head=64, drop_path=0.0):
        super().__init__()
        inner = heads * dim_head
        self.heads, self.scale = heads, dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(context_dim) if context_dim is not None else None
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(context_dim or dim, 2 * inner, bias=False)
        self.to_out = nn.Linear(inner, dim)
        self.drop_path = DropPath(drop_path)

    def forward(self, x, context=None, context_mask=None):
        B, Nq, _ = x.shape
        h = self.heads
        x = self.norm(x)
        context = x if context is None else self.norm_context(context)
        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        q, k, v = [t.reshape(B, t.shape[1], h, -1).transpose(1, 2) for t in (q, k, v)]
        scores = (q @ k.transpose(-1, -2)) * self.scale
        if context_mask is not None:
            scores = scores.masked_fill(context_mask[:, None, None, :], float("-inf"))
        out = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, Nq, -1)
        return self.drop_path(self.to_out(out))


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, drop_path=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * mult * 2)
        self.fc2 = nn.Linear(dim * mult, dim)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        a, gate = self.fc1(self.norm(x)).chunk(2, dim=-1)
        return self.drop_path(self.fc2(a * F.gelu(gate)))


# ---------- 3d: encoder + VAE ----------
class Encoder(nn.Module):
    def __init__(self, dim=256, num_tokens=512, latent_channels=4,
                 depth=8, heads=8, dim_head=64, drop_path=0.1):
        super().__init__()
        self.num_tokens = num_tokens
        self.embed = FourierEmbed(dim)
        self.cross_attn = Attention(dim, context_dim=dim, heads=1, dim_head=dim)
        self.cross_ff = FeedForward(dim)
        self.layers = nn.ModuleList([
            nn.ModuleList([Attention(dim, heads=heads, dim_head=dim_head, drop_path=drop_path),
                           FeedForward(dim, drop_path=drop_path)])
            for _ in range(depth)
        ])
        self.to_mean = nn.Linear(dim, latent_channels)
        self.to_logvar = nn.Linear(dim, latent_channels)

    def forward(self, points, padding_mask, random_start=True):
        fps_points, _ = farthest_point_sampling(points, padding_mask, self.num_tokens, random_start)
        tokens = self.embed(fps_points)
        nodes = self.embed(points)
        x = tokens + self.cross_attn(tokens, nodes, padding_mask)
        x = x + self.cross_ff(x)
        for attn, ff in self.layers:
            x = x + attn(x)
            x = x + ff(x)
        mean = self.to_mean(x)
        logvar = self.to_logvar(x).clamp(-30.0, 20.0)
        z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        kl = 0.5 * (mean.pow(2) + logvar.exp() - 1.0 - logvar).mean(dim=(1, 2))
        return z, mean, logvar, kl


# ---------- 3e: decoder + full model ----------
class Decoder(nn.Module):
    def __init__(self, embed, dim=256, latent_channels=4, depth=16, heads=8, dim_head=64, drop_path=0.1):
        super().__init__()
        self.embed = embed
        self.proj = nn.Linear(latent_channels, dim)
        self.layers = nn.ModuleList([
            nn.ModuleList([Attention(dim, heads=heads, dim_head=dim_head, drop_path=drop_path),
                           FeedForward(dim, drop_path=drop_path)])
            for _ in range(depth)
        ])
        self.cross_attn = Attention(dim, context_dim=dim, heads=1, dim_head=dim)
        self.to_logit = nn.Linear(dim, 1)

    def forward(self, z, queries):
        x = self.proj(z)
        for attn, ff in self.layers:
            x = x + attn(x)
            x = x + ff(x)
        q = self.embed(queries)
        return self.to_logit(self.cross_attn(q, x)).squeeze(-1)


class VesselTok(nn.Module):
    def __init__(self, dim=256, num_tokens=512, latent_channels=4):
        super().__init__()
        self.encoder = Encoder(dim, num_tokens, latent_channels)
        self.decoder = Decoder(self.encoder.embed, dim, latent_channels)

    def forward(self, points, padding_mask, queries, random_start=True):
        z, mean, logvar, kl = self.encoder(points, padding_mask, random_start)
        return self.decoder(z, queries), kl