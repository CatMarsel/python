from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "flights.csv", index_col=0)
data.columns = data.columns.str.strip().str.upper()

result = data.groupby("CARGO").agg(
    flights=("CARGO", "size"),
    price=("PRICE", "sum"),
    weight=("WEIGHT", "sum"),
)
print(result)

fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
for ax, column, title in zip(axes, result, ["Число рейсов", "Стоимость грузов", "Масса грузов"]):
    result[column].plot.barh(ax=ax)
    ax.set_title(title)
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.3)

fig.tight_layout()
fig.savefig(folder / "flights.png")
