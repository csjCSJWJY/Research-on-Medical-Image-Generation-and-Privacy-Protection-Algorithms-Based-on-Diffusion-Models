import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout(dropout)
        
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()
    
    def forward(self, x, time_emb=None):
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        return h + self.residual_conv(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.num_heads = num_heads
    
    def forward(self, x, time_emb=None):
        b, c, h, w = x.shape
        h_norm = self.norm(x)
        qkv = self.qkv(h_norm)
        q, k, v = rearrange(qkv, 'b (qkv heads c) h w -> qkv b heads c (h w)', 
                           heads=self.num_heads, qkv=3)
        
        scale = (c // self.num_heads) ** -0.5
        attn = torch.einsum('bhci,bhcj->bhij', q, k) * scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.einsum('bhij,bhcj->bhci', attn, v)
        out = rearrange(out, 'b heads c (h w) -> b (heads c) h w', h=h, w=w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
    
    def forward(self, x, time_emb=None):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
    
    def forward(self, x, time_emb=None):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim)
        )
    
    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return self.mlp(emb)


class UNet(nn.Module):
    def __init__(self, in_channels=3, base_channels=128, channel_mults=(1, 2, 4), 
                 num_res_blocks=2, attention_resolutions=(2,), dropout=0.1):
        super().__init__()
        self.time_emb = TimeEmbedding(base_channels)
        
        self.conv_in = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        
        self.down_blocks = nn.ModuleList()
        channels = [base_channels]
        now_channels = base_channels
        
        for level, mult in enumerate(channel_mults):
            out_channels = base_channels * mult
            for _ in range(num_res_blocks):
                self.down_blocks.append(ResidualBlock(now_channels, out_channels, dropout))
                now_channels = out_channels
                channels.append(now_channels)
                
                if level in attention_resolutions:
                    self.down_blocks.append(AttentionBlock(now_channels))
                    channels.append(now_channels)
            
            if level != len(channel_mults) - 1:
                self.down_blocks.append(Downsample(now_channels))
                channels.append(now_channels)
        
        self.middle_block = nn.Sequential(
            ResidualBlock(now_channels, now_channels, dropout),
            AttentionBlock(now_channels),
            ResidualBlock(now_channels, now_channels, dropout)
        )
        
        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mults))):
            out_channels = base_channels * mult
            for _ in range(num_res_blocks + 1):
                self.up_blocks.append(ResidualBlock(now_channels + channels.pop(), out_channels, dropout))
                now_channels = out_channels
                
                if level in attention_resolutions:
                    self.up_blocks.append(AttentionBlock(now_channels))
            
            if level != 0:
                self.up_blocks.append(Upsample(now_channels))
        
        self.conv_out = nn.Sequential(
            nn.GroupNorm(8, now_channels),
            nn.SiLU(),
            nn.Conv2d(now_channels, in_channels, 3, padding=1)
        )
    
    def forward(self, x, t):
        t_emb = self.time_emb(t)
        
        h = self.conv_in(x)
        hs = [h]
        
        for module in self.down_blocks:
            if isinstance(module, ResidualBlock):
                h = module(h, t_emb)
            elif isinstance(module, AttentionBlock):
                h = module(h, t_emb)
            else:
                h = module(h)
            hs.append(h)
        
        h = self.middle_block[0](h, t_emb)
        h = self.middle_block[1](h)
        h = self.middle_block[2](h, t_emb)
        
        for module in self.up_blocks:
            if isinstance(module, ResidualBlock):
                h = torch.cat([h, hs.pop()], dim=1)
                h = module(h, t_emb)
            elif isinstance(module, AttentionBlock):
                h = module(h, t_emb)
            else:
                h = module(h)
        
        return self.conv_out(h)