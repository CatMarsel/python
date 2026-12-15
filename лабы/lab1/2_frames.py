from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

folder = Path(__file__).resolve().parent
lines = (folder / "frames.dat").read_text().splitlines()
xs = [list(map(float, line.split())) for line in lines[::2]]
ys = [list(map(float, line.split())) for line in lines[1::2]]

xmin, xmax = min(map(min, xs)), max(map(max, xs))
ymin, ymax = min(map(min, ys)), max(map(max, ys))
dx = (xmax - xmin) * 0.03 or 1
dy = (ymax - ymin) * 0.05 or 1

output = folder / "frames"
output.mkdir(exist_ok=True)
for i, (x, y) in enumerate(zip(xs, ys), 1):
    fig, ax = plt.subplots()
    ax.plot(x, y)
    ax.set(title=f"Кадр {i} из {len(xs)}", xlabel="X", ylabel="Y",
           xlim=(xmin - dx, xmax + dx), ylim=(ymin - dy, ymax + dy))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(alpha=0.5)
    ax.grid(which="minor", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / f"frame_{i:03}.png")
    plt.close(fig)
