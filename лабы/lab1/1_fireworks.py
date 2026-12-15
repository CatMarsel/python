from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent

with ZipFile(folder / "dead_moroz.zip") as archive:
    files = sorted(item.filename for item in archive.infolist() if not item.is_dir())
    for i, name in enumerate(files, 1):
        with archive.open(name) as file:
            n = int(file.readline())
            points = [list(map(float, file.readline().split())) for _ in range(n)]

        x, y = zip(*points)
        fig, ax = plt.subplots()
        ax.scatter(x, y, s=6)
        ax.set_aspect("equal")
        ax.set(xlabel="X", ylabel="Y", title=Path(name).name)
        ax.grid(alpha=0.25)
        fig.savefig(folder / f"fireworks_{i:02}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
