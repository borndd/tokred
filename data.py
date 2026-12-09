"""Imagenette validation subset (10 ImageNet classes) with ImageNet-C corruptions
applied on the fly to the 224x224 centre crop, exactly as ImageNet-C does."""
import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import config

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def download_imagenette(dest=config.DATA):
    dest.mkdir(parents=True, exist_ok=True)
    folder = dest / "imagenette2-320"
    if (folder / "val").exists():
        return folder
    archive = dest / "imagenette2-320.tgz"
    if not archive.exists():
        print(f"Downloading Imagenette (~340 MB) to {archive} ...")
        urllib.request.urlretrieve(config.IMAGENETTE_URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(dest)
    return folder


def build_subset(n_images, seed=config.SEED, root=None):
    """Class-balanced, fixed list of validation images (same list for every method)."""
    root = Path(root or config.DATA / "imagenette2-320") / "val"
    rng = np.random.default_rng(seed)
    per_class = n_images // len(config.IMAGENETTE_CLASSES)
    items = []
    for wnid, label in sorted(config.IMAGENETTE_CLASSES.items()):
        files = sorted((root / wnid).glob("*.JPEG"))
        if len(files) < per_class:
            raise RuntimeError(f"{wnid}: only {len(files)} images")
        for f in rng.choice(files, per_class, replace=False):
            items.append((str(f), label))
    return items


def center_crop(path, size=config.IMAGE_SIZE, resize=256):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = resize / min(w, h)
    img = img.resize((round(w * s), round(h * s)), Image.BILINEAR)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)


def import_corrupt():
    """imagecorruptions 1.1.2 was written for older numpy / scikit-image. These two small
    shims make it work with current versions without changing its results."""
    for name, val in (("float", float), ("int", int), ("bool", bool), ("float_", np.float64), ("complex_", np.complex128)):
        if not hasattr(np, name):
            setattr(np, name, val)
    import skimage.filters as skf
    if not getattr(skf.gaussian, "_tokred_shim", False):
        original = skf.gaussian

        def gaussian(*args, multichannel=None, **kw):
            if multichannel is not None and "channel_axis" not in kw:
                kw["channel_axis"] = -1 if multichannel else None
            return original(*args, **kw)
        gaussian._tokred_shim = True
        skf.gaussian = gaussian
    from imagecorruptions import corrupt
    return corrupt


def _seed(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class CorruptedImages(Dataset):
    """Item i = (normalised tensor, ImageNet label, index). The corruption noise is seeded
    by (image, corruption, severity), so every method sees exactly the same pixels."""

    def __init__(self, items, corruption="clean", severity=0):
        self.items, self.corruption, self.severity = items, corruption, severity

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = center_crop(path)
        if self.corruption != "clean":
            corrupt = import_corrupt()
            np.random.seed(_seed(path, self.corruption, self.severity))
            img = corrupt(img, corruption_name=self.corruption, severity=self.severity)
            img = np.clip(np.asarray(img), 0, 255).astype(np.uint8)[: config.IMAGE_SIZE, : config.IMAGE_SIZE]
        x = (img.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)), label, i
