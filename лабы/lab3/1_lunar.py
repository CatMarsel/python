from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

folder = Path(__file__).resolve().parent
output = folder / "processed"
output.mkdir(exist_ok=True)

with ZipFile(folder / "lunar_images.zip") as archive:
    for name in sorted(archive.namelist()):
        path = Path(name)
        if path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
            continue
        with archive.open(name) as file:
            pixels = np.array(Image.open(file).convert("L"), dtype=float)

        low, high = pixels.min(), pixels.max()
        if high > low:
            pixels = (pixels - low) * 255 / (high - low)
        else:
            pixels = np.zeros_like(pixels)

        Image.fromarray(pixels.round().astype("uint8")).save(output / (path.stem + ".png"))
