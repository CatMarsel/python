"""Подсчёт строк, эксперимент с измерениями и серия для k=n/2."""
from math import comb, ceil, sqrt
import numpy as np
from circuit import compile_band, evolve
from noise import noisy_metrics


def radius(n, k):
    """Радиус, при котором допустимы все строки веса k."""
    return ceil(2*k*(n-k)/n)


def table(n, k, b):
    if not 1 <= k < n or b < 1:
        raise ValueError("Нужно 1 ≤ k < n и b ≥ 1")
    rows = [{} for _ in range(n+1)]
    rows[n][k] = 1
    for j in range(n-1, -1, -1):
        # Границы получаем из |2(ns-jk)| ≤ nb без округления float.
        low = max(0, k-n+j, (2*j*k-n*b+2*n-1)//(2*n))
        high = min(k, j, (2*j*k+n*b)//(2*n))
        for s in range(low, high+1):
            count = rows[j+1].get(s, 0) + rows[j+1].get(s+1, 0)
            if count:
                rows[j][s] = count
    return rows


class Experiment:
    """Параметры одного запуска и скомпилированная схема."""
    def __init__(self, n, k, b, basis):
        if not 2 <= n <= 14:
            raise ValueError("Для отдельной схемы выберите 2 ≤ n ≤ 14")
        self.n, self.k, self.b, self.basis = n, k, b, basis
        self.rows = table(n, k, b)
        self.total = comb(n, k)
        self.allowed = self.rows[0][0]
        self.f = self.allowed / self.total
        self.circuit = compile_band(self.rows, basis, True)
        self.g2 = sum(self.circuit.cost.values())

    def measure(self, shots, seed):
        if not 1 <= shots <= 10**7 or seed < 0:
            raise ValueError("Измерений от 1 до 10 млн, seed ≥ 0")
        state = evolve(self.circuit, self.n)
        idx = [i for i in range(len(state)) if i.bit_count() == self.k]
        # Сумма амплитуд учитывает также относительные фазы.
        overlap = abs(state[idx].sum())**2 / self.total
        if not np.isclose(overlap, self.f, atol=1e-10, rtol=0):
            raise ArithmeticError("Схема не совпала с комбинаторным расчётом")
        prob = abs(state)**2
        counts = np.random.default_rng(seed).multinomial(shots, prob/prob.sum())
        return [dict(bits=format(i, f"0{self.n}b"), probability=prob[i],
                     counts=int(counts[i]), frequency=counts[i]/shots,
                     real=state[i].real, imag=state[i].imag) for i in idx]

    def noise(self, model, p1, p2):
        return noisy_metrics(self.circuit, self.n, self.k, self.f, model, p1, p2)


def noise_series(n, k, basis, model, p1, p2):
    results = []
    for b in range(1, radius(n, k)+1):
        exp = Experiment(n, k, b, basis)
        f, weight = exp.noise(model, p1, p2)
        results.append(dict(b=b, ideal=exp.f, noisy=f, weight=weight, gates=exp.g2))
    return results


def balanced_counts(n):
    """Числа допустимых путей по методу отражений для всех b."""
    k = n//2
    row = [1]
    for j in range(1, k+1):
        row.append(row[-1]*(n+1-j)//j)
    counts = [0]
    for b in range(1, k+1):
        step = b+1
        correction = sum((-1)**j * row[k-j*step] for j in range(1, k//step+1))
        counts.append(row[k]+2*correction)
    return counts


def scaling(limit, target, basis):
    if not 12 <= limit <= 512 or limit % 2 or not 0 < target < 1:
        raise ValueError("Задайте чётное N от 12 до 512 и 0 < f < 1")
    # Не более 33 сечений, включая оба конца диапазона.
    sizes = np.unique(np.linspace(2, limit//2, 33, dtype=int))*2
    result = []
    grid = []
    width = ceil(2.2*sqrt(limit))
    for size in sizes:
        n = int(size)
        counts = balanced_counts(n)
        total = counts[-1]
        b = next(i for i, c in enumerate(counts) if c >= target*total)
        fraction = (target*total-counts[b-1])/(counts[b]-counts[b-1])
        gates = sum(compile_band(table(n, n//2, b), basis).cost.values())
        result.append(dict(n=n, b=b, interpolated=b-1+float(fraction),
                           fidelity=counts[b]/total, gates=gates, ratio=gates/n**1.5))
        width = max(width, b)
        grid.append([c/total for c in counts[1:]])
    # За пределами полного радиуса F остаётся равной единице.
    surface = np.array([(row+[1.0]*width)[:width] for row in grid])
    x = np.sqrt(sizes)
    y = np.array([r["interpolated"] for r in result])
    a, d = np.polyfit(x, y, 1)
    error = np.sqrt(np.mean((a*x+d-y)**2))
    for r, fit in zip(result, a*x+d):
        r["fit"] = fit
    return result, surface, a, d, error
