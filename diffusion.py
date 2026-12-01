"""Time-conditioned noise predictor and ancestral DDPM sampler."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, inputs, outputs, time_width):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(4, inputs), nn.SiLU(), nn.Conv2d(inputs, outputs, 3, padding=1))
        self.time = nn.Linear(time_width, outputs)
        self.second = nn.Sequential(nn.GroupNorm(4, outputs), nn.SiLU(), nn.Conv2d(outputs, outputs, 3, padding=1))
        self.skip = nn.Identity() if inputs == outputs else nn.Conv2d(inputs, outputs, 1)

    def forward(self, x, time):
        h = self.first(x) + self.time(time)[:, :, None, None]
        return self.skip(x) + self.second(h)


class UNet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(width // 2) / (width // 2 - 1)))
        context = 4 * width
        self.time = nn.Sequential(nn.Linear(width, context), nn.SiLU(), nn.Linear(context, context))
        self.stem = nn.Conv2d(3, width, 3, padding=1)
        self.enc1 = Block(width, width, context)
        self.down1 = nn.Conv2d(width, 2 * width, 4, stride=2, padding=1)
        self.enc2 = Block(2 * width, 2 * width, context)
        self.down2 = nn.Conv2d(2 * width, 4 * width, 4, stride=2, padding=1)
        self.mid = Block(4 * width, 4 * width, context)
        self.up2 = nn.Conv2d(4 * width, 2 * width, 3, padding=1)
        self.dec2 = Block(4 * width, 2 * width, context)
        self.up1 = nn.Conv2d(2 * width, width, 3, padding=1)
        self.dec1 = Block(2 * width, width, context)
        self.out = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(), nn.Conv2d(width, 3, 3, padding=1))

    def forward(self, x, t):
        phase = t[:, None] * self.frequencies
        time = self.time(torch.cat([phase.sin(), phase.cos()], dim=1))
        high = self.enc1(self.stem(x), time)
        low = self.enc2(self.down1(high), time)
        h = self.mid(self.down2(low), time)
        h = self.up2(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.dec2(torch.cat([h, low], dim=1), time)
        h = self.up1(F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.out(self.dec1(torch.cat([h, high], dim=1), time))


class Diffusion(nn.Module):
    def __init__(self, steps=100):
        super().__init__()
        u = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
        curve = torch.cos((u + 0.008) / 1.008 * math.pi / 2).square()
        beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
        alpha = 1 - beta
        bar = alpha.cumprod(0)
        prev = F.pad(bar[:-1], (1, 0), value=1)
        for name, value in {
            "signal": bar.sqrt(), "sigma": (1 - bar).sqrt(),
            "clean_coef": beta * prev.sqrt() / (1 - bar),
            "noisy_coef": alpha.sqrt() * (1 - prev) / (1 - bar),
            "posterior_std": (beta * (1 - prev) / (1 - bar)).sqrt(),
        }.items():
            self.register_buffer(name, value.float())

    def noisy(self, x, t, noise):
        return self.signal[t, None, None, None] * x + self.sigma[t, None, None, None] * noise

    @torch.inference_mode()
    def sample(self, model, count, side=64):
        device = self.signal.device
        x = torch.randn(count, 3, side, side, device=device)
        for index in reversed(range(len(self.signal))):
            t = torch.full((count,), index, device=device, dtype=torch.long)
            clean = ((x - self.sigma[index] * model(x, t)) / self.signal[index]).clamp(-1, 1)
            x = self.clean_coef[index] * clean + self.noisy_coef[index] * x
            if index:
                x = x + self.posterior_std[index] * torch.randn_like(x)
        return (x.clamp(-1, 1) + 1) / 2
