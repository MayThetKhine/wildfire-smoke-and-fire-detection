"""Dataset helpers: download, data.yaml, split checks, labels and seeded subsets."""

import random
from pathlib import Path

import yaml

from . import CLASS_NAMES

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLITS = ("train", "val", "test")
KAGGLE_DATASET = "sayedgamal99/smoke-fire-detection-yolo"


def download_dfire():
    """Download (or reuse the cached copy of) the Kaggle D-Fire dataset and return its data folder."""
    import kagglehub  # imported here so the rest of the package works without it

    return str(Path(kagglehub.dataset_download(KAGGLE_DATASET)) / "data")


def list_images(folder):
    """Image files in a folder, sorted by name."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def label_path(img_path):
    """YOLO label file for an image: <split>/images/x.jpg -> <split>/labels/x.txt"""
    img_path = Path(img_path)
    return img_path.parent.parent / "labels" / (img_path.stem + ".txt")


def read_classes(img_path):
    """Class ids of every box in an image's label file. An empty list means a background image."""
    lp = label_path(img_path)
    if not lp.exists():
        return []
    return [int(float(line.split()[0])) for line in lp.read_text().splitlines() if line.strip()]


def write_data_yaml(root, out, train="train/images"):
    """Write the YAML that tells YOLO where the images are and what the classes are.

    The Kaggle copy's own data.yaml points to the uploader's machine and the folder is
    read-only, so a new file is written instead of editing the original.
    """
    cfg = {
        "path": str(root),
        "train": str(train),
        "val": "val/images",
        "test": "test/images",
        "names": dict(CLASS_NAMES),
    }
    Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(out)


def check_splits(root):
    """Count images, boxes per class and background images in each split.

    Raises FileNotFoundError if a split folder is missing, so a wrong path fails
    before any GPU time is spent.
    """
    rows = []
    for split in SPLITS:
        folder = Path(root) / split / "images"
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing split folder: {folder}")
        row = dict(split=split, images=0, background=0, smoke_images=0, fire_images=0,
                   smoke_boxes=0, fire_boxes=0)
        for img in list_images(folder):
            cls = read_classes(img)
            row["images"] += 1
            row["background"] += not cls
            row["smoke_images"] += 0 in cls
            row["fire_images"] += 1 in cls
            row["smoke_boxes"] += cls.count(0)
            row["fire_boxes"] += cls.count(1)
        row["background_pct"] = round(100 * row["background"] / max(row["images"], 1), 1)
        rows.append(row)
    return rows


def random_subset(root, n, seed, out_txt):
    """Write a seeded random sample of n training images as a list of paths YOLO can train on.

    This is the fix for the pilot's sampling bug: Ultralytics' `fraction` argument takes the
    FIRST part of the file list, and the first D-Fire files are almost all background images.
    """
    images = list_images(Path(root) / "train" / "images")
    if n > len(images):
        raise ValueError(f"Asked for {n} images but the training set has {len(images)}")
    subset = random.Random(seed).sample(images, n)
    Path(out_txt).write_text("\n".join(str(p) for p in subset) + "\n")
    return subset
