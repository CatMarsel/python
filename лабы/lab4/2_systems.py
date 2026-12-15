from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve

folder = Path(__file__).resolve().parent

for name in ["small", "large"]:
    with (folder / (name + ".txt")).open() as file:
        n = int(file.readline())
        a = np.array([list(map(float, file.readline().split())) for _ in range(n)])
        b = np.array(list(map(float, file.readline().split())))

    x = solve(a, b)
    print(f"{name}: максимальная невязка {np.max(np.abs(a @ x - b)):.2e}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(np.arange(1, n + 1), x)
    ax.set(title=f"Решение системы ({name})", xlabel="Номер неизвестной", ylabel="Значение")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / (name + ".png"))
    plt.close(fig)
