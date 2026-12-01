"""Train the noise predictor and save a restartable checkpoint after each epoch."""
import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from diffusion import Diffusion, UNet
from prepare import SEED


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(args):
    if min(args.steps, args.epochs, args.batch_size) < 1 or args.width < 4 or args.width % 4:
        raise ValueError("Use positive training settings and a width divisible by four.")
    device = torch.device(args.device)
    manifest_hash = hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest()
    config = dict(width=args.width, steps=args.steps, batch_size=args.batch_size, learning_rate=2e-4,
                  seed=SEED, ema_decay=0.995, manifest_sha256=manifest_hash)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "checkpoint.pt"
    if path.exists() and not args.resume:
        raise FileExistsError(f"Use --resume or a new output directory: {path}")
    torch.manual_seed(SEED)
    model = UNet(args.width).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion = Diffusion(args.steps).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.0)
    history = []
    if args.resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Checkpoint training configuration or data split differs.")
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["optimizer"])
        history = saved["loss"]
    pixels = torch.from_numpy(np.load(args.data / "train.npy")).permute(0, 3, 1, 2)
    for epoch in range(len(history) + 1, args.epochs + 1):
        torch.manual_seed(SEED + epoch)
        total = 0.0
        for indices in torch.randperm(len(pixels)).split(args.batch_size):
            x = pixels[indices].to(device).float().div_(127.5).sub_(1)
            flip = torch.rand(len(x), 1, 1, 1, device=device) < 0.5
            x = torch.where(flip, x.flip([-1]), x)
            t = torch.randint(args.steps, (len(x),), device=device)
            noise = torch.randn_like(x)
            loss = F.mse_loss(model(diffusion.noisy(x, t, noise), t), noise)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for target, current in zip(ema.parameters(), model.parameters()):
                    target.lerp_(current, 1 - config["ema_decay"])
            total += loss.item() * len(x)
        history.append(total / len(pixels))
        checkpoint = dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                          config=config, loss=history)
        tmp = path.with_suffix(".tmp")
        torch.save(checkpoint, tmp)
        tmp.replace(path)
        print(f"Epoch {epoch}/{args.epochs}: MSE {history[-1]:.5f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("run"))
    p.add_argument("--device", default=device_name(), choices=("cuda", "mps", "cpu"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())
