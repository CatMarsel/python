"""Каналы из profiles.py (03) и параметры из noise04.py (04)."""
import numpy as np
from circuit import Z

# Параметры деполяризации уже пересчитаны из средних ошибок гейтов.
PROFILES = {
    "IBM Fez": (0.000585, 0.0034),
    "IQM Garnet": (0.0018, 0.02/3),
    "Helios": (0.00005, 4*0.00079/3),
}


def local_channel(gate, model, probability):
    """Матрица действия гейта с шумом на развёрнутый блок плотности."""
    d = len(gate)
    ideal = np.kron(gate, gate.conj())
    p = probability
    if model == "depol":
        identity = np.eye(d).ravel()
        # Вклад полностью смешанного состояния с тем же следом блока.
        mixed = np.outer(identity, identity) / d
        return (1-p)*ideal + p*mixed

    # На каждой затронутой линии независимо применяем Z с вероятностью p.
    phase = (1-p)*np.eye(4) + p*np.kron(Z, Z)
    if d == 4:
        # Сначала группируем индексы строк двух кубитов, затем столбцов.
        pair = np.kron(phase, phase).reshape((2,)*8)
        phase = pair.transpose(0,2,1,3,4,6,5,7).reshape(16,16)
    return phase @ ideal


def noisy_metrics(circuit, n, k, ideal, model, p1, p2):
    """Возвращает точность и вероятность измерить правильный вес."""
    if n > 8 or model not in ("depol", "phase") or not (0 <= p1 <= 1 and 0 <= p2 <= 1):
        raise ValueError("Проверьте размер системы и вероятности шума")
    size = 2**n
    rho = np.zeros((size,size), complex)
    rho[0,0] = 1
    shape = (2,)*(2*n)
    for wires, gate in circuit.operations:
        probability = p2 if len(wires) == 2 else p1
        channel = local_channel(gate, model, probability)
        # Переносим оси строк и столбцов выбранных кубитов вперёд.
        front = wires + tuple(i+n for i in wires)
        axes = front + tuple(i for i in range(2*n) if i not in front)
        block = rho.reshape(shape).transpose(axes).reshape(len(channel),-1)
        rho = (channel @ block).reshape(shape).transpose(np.argsort(axes))

    rho = rho.reshape(size,size)
    assert abs(np.trace(rho)-1) < 1e-10
    assert np.max(abs(rho-rho.conj().T)) < 1e-10
    idx = [x for x in range(size) if x.bit_count() == k]
    fidelity = rho[np.ix_(idx,idx)].sum().real / len(idx)
    weight = rho.diagonal()[idx].sum().real
    assert -1e-10 <= fidelity <= weight+1e-10
    if p2 == 0 and p1 == 0:
        assert abs(fidelity-ideal) < 1e-10 and abs(weight-1) < 1e-10
    return float(fidelity), float(weight)
