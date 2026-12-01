"""Prepare only the assigned Histopathology folder, from a Kaggle ZIP or directory."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

SEED = 28503
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}


def is_image(name):
    path = Path(name)
    return (path.suffix.lower() in EXTENSIONS and
            "histopathology" in [s.casefold() for s in path.parts[:-1]] and
            not any(s.startswith(".") or s == "__MACOSX" for s in path.parts))


def members(source):
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            name = (Path(source.name) / path.relative_to(source)).as_posix()
            if is_image(name):
                yield name, path.read_bytes()
    else:
        with ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                if is_image(name):
                    yield name, archive.read(name)


def prepare(source, destination):
    names, images, duplicates = [], [], []
    seen = {}
    for name, raw in members(source):
        with Image.open(io.BytesIO(raw)) as original:
            rgba = ImageOps.exif_transpose(original).convert("RGBA")
            white = Image.new("RGB", rgba.size, "white")
            white.paste(rgba, mask=rgba.getchannel("A"))
            rgb = ImageOps.fit(white, (64, 64), method=Image.Resampling.LANCZOS)
            pixels = np.asarray(rgb)
        digest = hashlib.sha256(pixels.tobytes()).hexdigest()
        if digest in seen:
            duplicates.append([name, seen[digest]])
            continue
        seen[digest] = name
        names.append(name)
        images.append(pixels)
    if len(images) < 3:
        raise ValueError("Need at least 3 unique images inside a directory named Histopathology.")
    order = list(range(len(images)))
    random.Random(SEED).shuffle(order)
    n_test = min(len(order) - 1, max(2, round(len(order) * 0.2)))
    splits = {"train": order[n_test:], "test": order[:n_test]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Prepared directory already exists: {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        manifest = {"seed": SEED, "duplicates": duplicates, "splits": {}}
        for label, indices in splits.items():
            np.save(stage / f"{label}.npy", np.stack([images[i] for i in indices]))
            manifest["splits"][label] = [names[i] for i in indices]
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(destination)
    print(f"{len(splits['train'])} train, {n_test} held out, {len(duplicates)} duplicate images removed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare(args.source, args.out)
