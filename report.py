"""Create the two-page PDF from one measured run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pypdf import PdfReader
from torchvision.utils import save_image
import torch


def build(data, run):
    source = Path(__file__).resolve().parent
    state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    config = state["config"]
    manifest = (data / "manifest.json").read_bytes()
    info = json.loads(manifest)
    scores = json.loads((run / "metrics.json").read_text())
    if hashlib.sha256(manifest).hexdigest() != config["manifest_sha256"] or len(state["loss"]) != scores["epochs"]:
        raise ValueError("Run evaluation again with the data and checkpoint for this report.")
    width = config["width"]
    first_loss, last_loss = state["loss"][0], state["loss"][-1]
    values = dict(Epochs=scores["epochs"], Count=scores["count"], FID=f"{scores['fid']:.2f}",
                  IS=f"{scores['inception_score']:.3f}", TrainN=len(info["splits"]["train"]),
                  TestN=len(info["splits"]["test"]), Duplicates=len(info["duplicates"]),
                  Steps=config["steps"], Widths=f"{width}, {2*width}, and {4*width}",
                  LossStart=f"{first_loss:.3f}", LossEnd=f"{last_loss:.3f}",
                  Batch=config["batch_size"], Shown=min(36, scores["count"]), EvalSeed=scores["seed"])
    with tempfile.TemporaryDirectory(dir=run) as folder:
        folder = Path(folder)
        for name in ("neurips_2025.sty", "report.tex"):
            shutil.copyfile(source / name, folder / name)
        shutil.copyfile(run / "generated.png", folder / "generated.png")
        held_out = np.load(data / "test.npy", mmap_mode="r")[:values["Shown"]].copy()
        grid = torch.from_numpy(held_out).permute(0, 3, 1, 2).float() / 255
        save_image(grid, folder / "heldout.png", nrow=6, padding=2, pad_value=1)
        (folder / "results.tex").write_text("".join(
            "\\newcommand{\\" + key + "}{" + str(val) + "}\n" for key, val in values.items()))
        fig, ax = plt.subplots(figsize=(6, 1.9), layout="constrained")
        ax.plot(range(1, len(state["loss"]) + 1), state["loss"], color="#744675")
        ax.set(xlabel="Epoch", ylabel="Training MSE")
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(folder / "loss.pdf")
        plt.close(fig)
        command = ["tectonic"]
        if bundle := os.environ.get("TECTONIC_LOCAL_BUNDLE"):
            command.extend(["--bundle", bundle])
        subprocess.run(command + ["report.tex"], check=True, cwd=folder)
        result = folder / "report.pdf"
        if len(PdfReader(result).pages) != 2:
            raise RuntimeError("Inspect the layout. The report did not fit exactly two pages.")
        result.replace(run / "ECE285_HW3_Report.pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("run"))
    p.add_argument("--data", type=Path, default=Path("data"))
    args = p.parse_args()
    build(args.data, args.run)
