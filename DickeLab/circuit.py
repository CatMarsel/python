"""Разложения SCS из compile_native.py, версия 02."""
from collections import Counter
from math import atan2, pi, sqrt

import numpy as np



I = np.eye(2)
H = np.array([[1, 1], [1, -1]]) / sqrt(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
S = np.diag([1, 1j])
SD = S.conj().T
CZ = np.diag([1, 1, 1, -1])
BASES = ("cz", "iswap", "xy", "hybrid")


def rot(pauli, angle):
    return np.cos(angle / 2) * I - 1j * np.sin(angle / 2) * pauli


def xy(angle):
    c, s = np.cos(angle), 1j * np.sin(angle)
    return np.array([[1, 0, 0, 0], [0, c, s, 0], [0, s, c, 0], [0, 0, 0, 1]])


class Circuit:
    """Собирает схему или только считает стоимость без хранения матриц."""
    def __init__(self, basis, record=False):
        if basis not in BASES:
            raise ValueError("Неизвестный базис")
        self.basis = basis
        self.names = []
        self.operations = [] if record else None
        self.cost = Counter()

    def add(self, name, wires, matrix):
        if len(wires) == 2:
            self.cost[name] += 1
        if self.operations is not None:
            self.names.append(name)
            self.operations.append((wires, matrix))

    def local(self, p, matrix):
        self.add("local", (p,), matrix)

    def exchange(self, p, q, angle):
        if self.basis == "iswap":
            if angle < 0:
                self.local(p, Z)
            self.add("iSWAP", (p, q), xy(pi / 2))
            if angle < 0:
                self.local(p, Z)
        else:
            self.add("XY", (p, q), xy(angle))

    def cz(self, p, q):
        if self.basis in ("cz", "hybrid"):
            self.add("CZ", (p, q), CZ)
            return
        self.local(q, rot(X, -pi / 2))
        self.exchange(p, q, -pi / 2)
        self.local(p, rot(X, pi / 2))
        self.exchange(p, q, pi / 2)
        self.local(q, rot(X, pi / 2))
        self.local(p, np.exp(1j * pi / 4) * SD)
        self.local(q, SD)

    def rbs(self, p, q, angle, full=False):
        """Поворот в подпространстве |01>, |10>. full означает угол π/2."""
        if self.basis in ("xy", "hybrid") or (self.basis == "iswap" and full):
            self.local(p, S)
            self.exchange(p, q, angle)
            self.local(p, SD)
            return
        if self.basis == "cz":
            dp = rot(X, -pi / 2)
            dq = dp @ H
        else:
            dp = rot(Y, pi / 2)
            dq = rot(Z, pi / 2) @ H
        dp = S @ dp
        self.local(p, dp.conj().T)
        self.local(q, dq.conj().T)
        if self.basis == "cz":
            self.cz(p, q)
        else:
            self.exchange(p, q, -pi / 2)
        self.local(p, rot(X, angle))
        self.local(q, rot(X, angle))
        if self.basis == "cz":
            self.cz(p, q)
        else:
            self.exchange(p, q, pi / 2)
        self.local(p, dp)
        self.local(q, dq)

    def prepare_pair(self, p, q, angle, full=False):
        if full:
            self.local(p, X)
            self.local(q, X)
        elif self.basis == "cz":
            self.local(p, rot(Y, 2 * angle))
            self.local(q, H)
            self.cz(p, q)
            self.local(q, H)
        elif self.basis == "iswap":
            self.local(p, H @ X)
            self.local(q, rot(Y, 2 * angle) @ X)
            self.exchange(p, q, pi / 2)
            self.local(p, SD)
            self.local(q, H @ SD)
        else:
            self.rbs(p, q, angle)

    def controlled(self, p, c, q, angle):
        """Два противоположных полуповорота с CZ между ними и в конце."""
        self.rbs(p, q, angle / 2)
        self.cz(c, p)
        self.rbs(p, q, -angle / 2)
        self.cz(c, p)


def bit(m, ell, shifted, wire):
    return int(m - ell - 1 <= wire < m - 1) if shifted else int(m - ell <= wire)


def compile_band(rows, basis, record=False):
    n = len(rows) - 1
    k = next(iter(rows[n]))
    circuit = Circuit(basis, record)
    # Только для центральной полосы b=1 получаются независимые пары.
    if n == 2*k and rows[0][0] == 2**k:
        for p in range(0, n, 2):
            circuit.local(p + 1, X)
            circuit.prepare_pair(p, p + 1, pi / 4)
        return circuit

    for q in range(n-k, n):
        circuit.local(q, X)
    # Храним только реально достижимые числа единиц префикса.
    reached = {0}
    for j in range(n - 1):
        m = n - j
        current = {(k - s, False) for s in reached}
        following = set()
        for s in sorted(reached, reverse=True):
            ell = k - s
            c0, c1 = (rows[j + 1].get(s + b, 0) for b in (0, 1))
            if c0:
                following.add(s)
            if c1:
                following.add(s + 1)
            if not (0 < ell < m and c0):
                continue
            p, c, q = m - ell - 1, m - ell, m - 1
            # По локальным тройкам определяем, нужен ли управляющий кубит.
            patterns = {tuple(bit(m, w, shifted, wire) for wire in (p, c, q))
                        for w, shifted in current}
            pairs = {(a, b) for a, _, b in patterns}
            angle = atan2(sqrt(c0 / (c0 + c1)), sqrt(c1 / (c0 + c1)))
            if pairs == {(0, 1)}:
                circuit.prepare_pair(p, q, angle, not c1)
            elif ell == 1 or not (patterns & {(0, 0, 1), (1, 0, 0)}):
                circuit.rbs(p, q, angle, not c1)
            else:
                circuit.controlled(p, c, q, angle)
            if not c1:
                current.remove((ell, False))
            current.add((ell, True))
        reached = following
    return circuit


def evolve(circuit, n, initial=0):
    state = np.zeros(2**n, dtype=complex)
    state[initial] = 1
    for wires, matrix in circuit.operations:
        # Переносим оси участников гейта вперёд и после умножения возвращаем.
        order = (*wires, *(i for i in range(n) if i not in wires))
        front = state.reshape((2,) * n).transpose(order)
        updated = matrix @ front.reshape(2**len(wires), -1)
        state = updated.reshape((2,) * n).transpose(np.argsort(order)).reshape(-1)
    return state



