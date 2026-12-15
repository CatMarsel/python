from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

folder = Path(__file__).resolve().parent
x = sp.symbols("x")
y = sp.Function("y")
equation = sp.Eq(y(x).diff(x), -2 * y(x))
exact = sp.dsolve(equation, ics={y(0): sp.sqrt(2)})
print(exact)


def derivative(x, y):
    return -2 * y


points = np.linspace(0, 10, 400)
analytical = sp.lambdify(x, exact.rhs, "numpy")(points)
solution = solve_ivp(derivative, (0, 10), [np.sqrt(2)], t_eval=points,
                     rtol=1e-8, atol=1e-10)
numerical = solution.y[0]

fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
axes[0].plot(points, analytical, label="SymPy")
axes[0].plot(points, numerical, "--", label="SciPy")
axes[0].set_ylabel("y(x)")
axes[0].legend()
axes[1].plot(points, analytical - numerical)
axes[1].set(xlabel="x", ylabel="SymPy − SciPy")
for ax in axes:
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(folder / "ode.png")
