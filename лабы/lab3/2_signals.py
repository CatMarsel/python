from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

folder = Path(__file__).resolve().parent
output = folder / "filtered"
output.mkdir(exist_ok=True)

with ZipFile(folder / "signals.zip") as archive:
    for item in sorted(archive.infolist(), key=lambda item: item.filename):
        if item.is_dir():
            continue
        with archive.open(item) as file:
            signal = np.loadtxt(file).reshape(-1)

        ends = np.arange(1, len(signal) + 1)
        starts = np.maximum(ends - 10, 0)
        sums = np.r_[0, np.cumsum(signal)]
        smooth = (sums[ends] - sums[starts]) / (ends - starts)

        name = Path(item.filename).stem
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(signal, label="Исходный", alpha=0.5)
        ax.plot(smooth, label="Сглаженный")
        ax.set(title=name, xlabel="Номер отсчёта", ylabel="Сигнал")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / (name + ".png"))
        plt.close(fig)
