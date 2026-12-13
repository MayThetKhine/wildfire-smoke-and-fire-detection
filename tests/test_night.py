import pandas as pd
from PIL import Image

from wildfire.night import mean_brightness, night_subset


def test_mean_brightness(tmp_path):
    dark, light = tmp_path / "d.jpg", tmp_path / "l.jpg"
    Image.new("RGB", (50, 50), (10, 10, 10)).save(dark)
    Image.new("RGB", (50, 50), (240, 240, 240)).save(light)
    assert mean_brightness(dark) < 20 < 200 < mean_brightness(light)


def test_night_subset_threshold():
    t = pd.DataFrame(dict(image=["a", "b", "c"], brightness=[30.0, 59.9, 60.0]))
    assert night_subset(t, 60).image.tolist() == ["a", "b"]
