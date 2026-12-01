"""Tests for dataset helpers, using a tiny fake dataset (no real images needed)."""

import pytest
import yaml

from wildfire.data import check_splits, random_subset, read_classes, write_data_yaml


def make_dataset(root, layout):
    """layout: {split: [label lines or None for a background image with no label file]}"""
    for split, images in layout.items():
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i, lines in enumerate(images):
            (root / split / "images" / f"img{i:04d}.jpg").write_bytes(b"")
            if lines is not None:
                (root / split / "labels" / f"img{i:04d}.txt").write_text("\n".join(lines))
    return root


SMOKE = "0 0.5 0.5 0.2 0.2"
FIRE = "1 0.3 0.3 0.1 0.1"


def test_read_classes_background_and_boxes(tmp_path):
    root = make_dataset(tmp_path, {"train": [None, [], [SMOKE, FIRE, FIRE]]})
    imgs = sorted((root / "train" / "images").iterdir())
    assert read_classes(imgs[0]) == []          # no label file
    assert read_classes(imgs[1]) == []          # empty label file
    assert read_classes(imgs[2]) == [0, 1, 1]


def test_check_splits_counts(tmp_path):
    root = make_dataset(tmp_path, {
        "train": [None, [SMOKE], [FIRE, FIRE], [SMOKE, FIRE]],
        "val": [None, [SMOKE]],
        "test": [[FIRE]],
    })
    train = check_splits(root)[0]
    assert train == dict(split="train", images=4, background=1, smoke_images=2, fire_images=2,
                         smoke_boxes=2, fire_boxes=3, background_pct=25.0)


def test_check_splits_missing_folder_fails_early(tmp_path):
    root = make_dataset(tmp_path, {"train": [None], "val": [None]})  # no test split
    with pytest.raises(FileNotFoundError):
        check_splits(root)


def test_data_yaml_round_trip(tmp_path):
    out = write_data_yaml(tmp_path, tmp_path / "data.yaml")
    cfg = yaml.safe_load(open(out))
    assert cfg["path"] == str(tmp_path)
    assert cfg["names"] == {0: "smoke", 1: "fire"}
    assert cfg["train"] == "train/images"


def test_random_subset_is_reproducible(tmp_path):
    root = make_dataset(tmp_path, {"train": [None] * 50})
    a = random_subset(root, 10, seed=42, out_txt=tmp_path / "a.txt")
    b = random_subset(root, 10, seed=42, out_txt=tmp_path / "b.txt")
    assert a == b
    assert (tmp_path / "a.txt").read_text().count("\n") == 10


def test_random_subset_avoids_the_pilot_sampling_bug(tmp_path):
    """Regression test for the pilot bug.

    Files are sorted with 90% background first, like D-Fire. Taking the first 10%
    (what Ultralytics' fraction does) gives only background. A random sample must
    contain smoke/fire images in roughly the dataset's proportion.
    """
    layout = [None] * 900 + [[SMOKE]] * 100
    root = make_dataset(tmp_path, {"train": layout})
    subset = random_subset(root, 200, seed=42, out_txt=tmp_path / "s.txt")
    positives = sum(bool(read_classes(p)) for p in subset)
    assert 10 <= positives <= 35          # expected 20 (10% of 200)


def test_random_subset_too_large(tmp_path):
    root = make_dataset(tmp_path, {"train": [None] * 5})
    with pytest.raises(ValueError):
        random_subset(root, 6, seed=0, out_txt=tmp_path / "s.txt")
