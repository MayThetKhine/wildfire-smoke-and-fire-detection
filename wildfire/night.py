"""Night (low-light) subset: find the darkest test images and score models on them alone."""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import list_images, read_classes


def mean_brightness(img_path, size=160):
    """Average grey level (0 = black, 255 = white) of a downscaled copy of the image."""
    from PIL import Image

    with Image.open(img_path) as im:
        im = im.convert("L")
        im.thumbnail((size, size))
        return float(np.asarray(im, dtype=np.float32).mean())


def brightness_table(images_dir):
    """One row per image: brightness and whether it holds smoke, fire or nothing."""
    rows = []
    for img in list_images(images_dir):
        cls = read_classes(img)
        rows.append(dict(image=str(img), brightness=mean_brightness(img),
                         has_smoke=0 in cls, has_fire=1 in cls, background=not cls))
    return pd.DataFrame(rows)


def night_subset(table, threshold=60.0):
    """Images darker than `threshold` (mean grey level). 60 is roughly dusk-to-night."""
    return table[table.brightness < threshold].reset_index(drop=True)
