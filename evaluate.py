"""Evaluate the EMA checkpoint using matched sample counts and Ignite metrics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ignite.metrics import FID, InceptionScore
from torch import nn
from torchvision.models import Inception_V3_Weights, inception_v3
from torchvision.utils import save_image

from diffusion import Diffusion, UNet
from train import device_name


@torch.inference_mode()
def evaluate(args):
    run, data = args.run, args.data
    saved = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    config = saved["config"]
    if hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest() != config["manifest_sha256"]:
        raise ValueError("Evaluation data must match the checkpoint split.")
    real = torch.from_numpy(np.load(data / "test.npy")).permute(0, 3, 1, 2)
    n = len(real) if args.count is None else args.count
    if not 2 <= n <= len(real):
        raise ValueError("Evaluation count must be between 2 and the size of the held-out set.")
    model = UNet(config["width"]).to(args.device).eval()
    model.load_state_dict(saved["ema"])
    diffusion = Diffusion(config["steps"]).to(args.device)
    weights = Inception_V3_Weights.DEFAULT
    net = inception_v3(weights=weights).to(args.device).eval()
    # The official transform performs ImageNet normalization. Inception's internal
    # transform_input then maps those inputs to its expected training range.
    preprocess = weights.transforms()
    pooled = []
    hook = net.avgpool.register_forward_hook(lambda module, inputs, y: pooled.append(y.flatten(1).cpu()))
    fid = FID(num_features=2048, feature_extractor=nn.Identity())
    score = InceptionScore(num_features=1000, feature_extractor=nn.Identity())
    torch.manual_seed(config["seed"] + 100_000)
    examples = []
    fake_rgb_sum = torch.zeros(3, dtype=torch.float64)
    real_rgb_sum = torch.zeros(3, dtype=torch.float64)
    for start in range(0, n, args.batch_size):
        batch = real[start:min(start + args.batch_size, n)].to(args.device).float() / 255
        fake = diffusion.sample(model, len(batch))
        fake_rgb_sum += fake.mean(dim=(2, 3)).cpu().double().sum(0)
        real_rgb_sum += batch.mean(dim=(2, 3)).cpu().double().sum(0)
        if start < 36:
            examples.append(fake[:36-start].cpu())
        net(preprocess(batch))
        logits = net(preprocess(fake))
        real_features, generated_features = pooled
        pooled.clear()
        fid.update((generated_features, real_features))
        score.update(logits.softmax(1).cpu())
        if (start // args.batch_size + 1) % 8 == 0:
            print(f"Evaluated {start + len(batch)}/{n} image pairs", flush=True)
    hook.remove()
    result = dict(fid=float(fid.compute()), inception_score=float(score.compute()), count=n,
                  epochs=len(saved["loss"]), seed=config["seed"] + 100_000,
                  real_mean_rgb=(real_rgb_sum / n).tolist(), fake_mean_rgb=(fake_rgb_sum / n).tolist())
    save_image(torch.cat(examples), run / "generated.png", nrow=6, padding=2, pad_value=1)
    (run / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("run"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--device", default=device_name(), choices=("cuda", "mps", "cpu"))
    p.add_argument("--count", type=int)
    p.add_argument("--batch-size", type=int, default=32)
    evaluate(p.parse_args())
