import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, in_channels=1, latent_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, latent_dim, 4, 2, 1),
        )

    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    def __init__(self, out_channels=1, latent_dim=256):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, out_channels, 4, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, z):
        return self.decoder(z)


class Autoencoder(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, latent_dim=256):
        super().__init__()
        self.encoder = Encoder(in_channels, latent_dim)
        self.decoder = Decoder(out_channels, latent_dim)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0, device=device)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None].float() * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels),
        )
        self.block = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.residual = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t):
        h = self.block(x)
        t_emb = self.time_mlp(t)[:, :, None, None]
        h = h + t_emb
        return h + self.residual(x)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.ConvTranspose2d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class DiffusionUNet(nn.Module):
    def __init__(self, in_channels=256, base_channels=128, time_dim=256):
        super().__init__()
        self.time_pos_emb = SinusoidalPosEmb(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        self.inc = ResidualBlock(in_channels, base_channels, time_dim)
        self.down1 = ResidualBlock(base_channels, base_channels * 2, time_dim)
        self.down2 = ResidualBlock(base_channels * 2, base_channels * 2, time_dim)
        self.mid = ResidualBlock(base_channels * 2, base_channels * 2, time_dim)

        self.downsample1 = Downsample(base_channels)
        self.downsample2 = Downsample(base_channels * 2)
        self.upsample1 = Upsample(base_channels * 2)
        self.upsample2 = Upsample(base_channels * 2)

        self.up2 = ResidualBlock(base_channels * 4, base_channels * 2, time_dim)
        self.up1 = ResidualBlock(base_channels * 3, base_channels, time_dim)

        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, in_channels, 1),
        )

    def forward(self, x, t=None):
        if t is None:
            t = torch.zeros(x.size(0), device=x.device, dtype=torch.long)
        t = self.time_pos_emb(t)
        t = self.time_mlp(t)

        x1 = self.inc(x, t)
        x2 = self.down1(self.downsample1(x1), t)
        x3 = self.down2(self.downsample2(x2), t)
        xm = self.mid(x3, t)

        xu = self.upsample2(xm)
        xu = self.up2(torch.cat([xu, x2], dim=1), t)
        xu = self.upsample1(xu)
        xu = self.up1(torch.cat([xu, x1], dim=1), t)

        return self.out_conv(xu)
