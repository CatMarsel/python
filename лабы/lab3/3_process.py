from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

folder = Path(__file__).resolve().parent
u = np.loadtxt(folder / "start.dat").reshape(-1)
states = [u]

for step in range(255):
    u = u - 0.5 * (u - np.roll(u, 1))
    states.append(u)

fig, ax = plt.subplots(figsize=(7, 4))
line, = ax.plot(states[0])
title = ax.set_title("Шаг 0")
margin = (states[0].max() - states[0].min()) * 0.05 or 1
ax.set_ylim(states[0].min() - margin, states[0].max() + margin)
ax.set(xlabel="Номер точки", ylabel="u")
ax.grid(alpha=0.3)
fig.tight_layout()


def update(step):
    line.set_ydata(states[step])
    title.set_text(f"Шаг {step}")


animation = FuncAnimation(fig, update, frames=len(states), interval=60)
animation.save(folder / "process.gif", writer="pillow", dpi=80)
