"""amplitude encoding tramite QRAM (Grover-Rudolph / Kerenidis-Prakash)"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Sequence

import numpy as np

# encoder della famiglia QRAM

_QRAM_RE = re.compile(r"^qram-(?:(?P<query>qrom|bb)-)?b(?P<bits>\d+)$")


@dataclass(frozen=True)
class QRAMEncoder:
    """descrizione di un encoder QRAM. kind"""

    name: str
    kind: str
    bits: int | None

    @property
    def explicit_circuit(self) -> bool:
        return self.kind in ("qrom", "bb")


def parse_qram_encoder(name: str) -> QRAMEncoder | None:
    key = name.strip().lower()
    if key in ("qram-ideal", "qram-oracle"):
        return QRAMEncoder("qram-ideal", "ideal", None)
    m = _QRAM_RE.match(key)
    if not m:
        return None
    bits = int(m.group("bits"))
    if not 1 <= bits <= 24:
        raise ValueError("Bit di precisione QRAM in 1..24")
    query = m.group("query")
    kind = {"qrom": "qrom", "bb": "bb", None: "state"}[query]
    return QRAMEncoder(key, kind, bits)


def is_qram_encoder(name: str) -> bool:
    return parse_qram_encoder(name) is not None


# angoli dell'albero e quantizzazione

def tree_angles(state: np.ndarray) -> list[list[float]]:
    """angoli di Grover-Rudolph"""
    from .quantum import _conditional_ry_angles

    return _conditional_ry_angles(np.asarray(state, dtype=np.float64))


def level_range(level: int, n_levels: int, signed: bool) -> float:
    """intervallo coperto dagli angoli del livello"""
    if signed and level == n_levels - 1:
        return 4.0 * math.pi
    return math.pi


def quantize_angle(theta: float, bits: int, rng_range: float) -> int:
    """intero k in [0, 2^b) con theta ~ rng_range * k / 2^b"""
    levels = 1 << bits
    if rng_range >= 4.0 * math.pi - 1e-12:
        t = theta % (4.0 * math.pi)
        return int(round(t / rng_range * levels)) % levels
    k = int(round(theta / rng_range * levels))
    return min(max(k, 0), levels - 1)


def dequantize_angle(k: int, bits: int, rng_range: float) -> float:
    return rng_range * k / (1 << bits)


def _state_from_angles(levels: list[list[float]]) -> np.ndarray:
    amps = np.ones(1, dtype=np.float64)
    for angles in levels:
        nxt = np.empty(2 * len(amps), dtype=np.float64)
        th = np.asarray(angles, dtype=np.float64)
        nxt[0::2] = amps * np.cos(th / 2.0)
        nxt[1::2] = amps * np.sin(th / 2.0)
        amps = nxt
    return amps


def quantized_angle_table(state: np.ndarray, bits: int, signed: bool) -> list[list[int]]:
    levels = tree_angles(state)
    n = len(levels)
    return [
        [quantize_angle(t, bits, level_range(l, n, signed)) for t in angles]
        for l, angles in enumerate(levels)
    ]


def quantized_state(state: np.ndarray, bits: int | None, signed: bool | None = None) -> np.ndarray:
    """stato prodotto da gr+qram con angoli a ``bits`` bit (None = esatto)"""
    state = np.asarray(state, dtype=np.float64)
    if bits is None:
        return state.copy()
    if signed is None:
        signed = bool(np.any(state < -1e-15))
    n = int(round(math.log2(len(state))))
    table = quantized_angle_table(state, bits, signed)
    levels = [
        [dequantize_angle(k, bits, level_range(l, n, signed)) for k in row]
        for l, row in enumerate(table)
    ]
    out = _state_from_angles(levels)
    norm = np.linalg.norm(out)
    return out / norm if norm > 0 else out


# memoria

@dataclass
class QRAMMemory:
    """tabelle degli angoli quantizzati, una per livello"""

    vectors: list[np.ndarray]
    index_bits: int
    bits: int
    signed: bool

    def __post_init__(self) -> None:
        if not self.vectors:
            raise ValueError("Memoria vuota")
        dims = {len(v) for v in self.vectors}
        if len(dims) != 1:
            raise ValueError("Tutti i vettori devono avere la stessa dimensione")
        self.n = int(round(math.log2(dims.pop())))
        if len(self.vectors) > (1 << self.index_bits):
            raise ValueError("Troppi vettori per index_bits")
        self.tables = [quantized_angle_table(v, self.bits, self.signed) for v in self.vectors]

    def level_table(self, level: int) -> list[int]:
        """tabella del livello: lunghezza 2^(index_bits + level)"""
        width = 1 << level
        table = [0] * ((1 << self.index_bits) * width)
        for v, t in enumerate(self.tables):
            for p, k in enumerate(t[level]):
                table[v * width + p] = k
        return table

    def rotation_step(self, level: int) -> float:
        return level_range(level, self.n, self.signed) / (1 << self.bits)

    @property
    def memory_cells(self) -> int:
        """celle classiche: angoli dell'albero per tutti i vettori"""
        return len(self.vectors) * ((1 << self.n) - 1)


# query

def qrom_query(qc: Any, addr: Sequence[Any], out: Sequence[Any], table: Sequence[int]) -> None:
    """|addr>|y> : |addr>|y xor table[addr]>"""
    k = len(addr)
    if len(table) != (1 << k):
        raise ValueError("Dimensione tabella != 2^len(addr)")
    for value, data in enumerate(table):
        if data == 0:
            continue
        flips = [addr[i] for i in range(k) if not (value >> (k - 1 - i)) & 1]
        for q in flips:
            qc.x(q)
        for j, target in enumerate(out):
            if (data >> j) & 1:
                if k == 0:
                    qc.x(target)
                else:
                    qc.mcx(list(addr), target)
        for q in flips:
            qc.x(q)


@dataclass
class BucketBrigadeTree:
    """albero bucket-brigade a qubit per indirizzi fino a ``depth`` bit"""

    depth: int
    routers: Any  # quantumRegister di 2^depth - 1 qubit
    wires: Any  # quantumRegister di 2^(depth+1) - 1 qubit

    @classmethod
    def allocate(cls, depth: int, QuantumRegister: Any) -> "BucketBrigadeTree":
        if depth < 1:
            raise ValueError("Profondita' albero >= 1")
        return cls(depth, QuantumRegister((1 << depth) - 1, "rt"), QuantumRegister((1 << (depth + 1)) - 1, "wr"))

    def r(self, v: int):
        return self.routers[v - 1]

    def w(self, v: int):
        return self.wires[v - 1]

    def _route_level(self, qc: Any, depth: int, down: bool) -> None:
        """sposta i contenuti dei fili a profondita' ``depth`` verso i figli"""
        for v in range(1 << depth, 1 << (depth + 1)):
            r, w, left, right = self.r(v), self.w(v), self.w(2 * v), self.w(2 * v + 1)
            ops = [("R", right), ("L", left)]
            if not down:
                ops = ops[::-1]
            for side, child in ops:
                if side == "R":
                    qc.cswap(r, w, child)
                else:
                    qc.x(r)
                    qc.cswap(r, w, child)
                    qc.x(r)

    def route_down(self, qc: Any, levels: int) -> None:
        for d in range(levels):
            self._route_level(qc, d, down=True)

    def route_up(self, qc: Any, levels: int) -> None:
        for d in reversed(range(levels)):
            self._route_level(qc, d, down=False)


def bucket_brigade_query(
    qc: Any, addr: Sequence[Any], out: Sequence[Any], table: Sequence[int], tree: BucketBrigadeTree,
) -> None:
    """query bucket-brigade: |addr>|y> : |addr>|y xor table[addr]>. 1"""
    k = len(addr)
    if k > tree.depth:
        raise ValueError("Indirizzo piu' lungo della profondita' dell'albero")
    if len(table) != (1 << k):
        raise ValueError("Dimensione tabella != 2^len(addr)")

    def load_address() -> None:
        for d, q in enumerate(addr):
            qc.swap(q, tree.w(1))
            tree.route_down(qc, d)
            for v in range(1 << d, 1 << (d + 1)):
                qc.swap(tree.w(v), tree.r(v))

    def unload_address() -> None:
        for d in reversed(range(k)):
            q = addr[d]
            for v in range(1 << d, 1 << (d + 1)):
                qc.swap(tree.w(v), tree.r(v))
            tree.route_up(qc, d)
            qc.swap(q, tree.w(1))

    load_address()
    for j, bus in enumerate(out):
        marked = [value for value, data in enumerate(table) if (data >> j) & 1]
        if not marked:
            continue
        qc.h(bus)
        qc.swap(bus, tree.w(1))
        tree.route_down(qc, k)
        for value in marked:
            qc.z(tree.w((1 << k) + value))
        tree.route_up(qc, k)
        qc.swap(bus, tree.w(1))
        qc.h(bus)
    unload_address()


def _angle_rotation(qc: Any, angle: Sequence[Any], target: Any, step: float) -> None:
    """RY(step * k) sul target, con k letto bit per bit dal registro angolo"""
    for j, q in enumerate(angle):
        qc.cry(step * (1 << j), q, target)


def kp_state_preparation(
    qc: Any,
    index: Sequence[Any],
    data: Sequence[Any],
    angle: Sequence[Any],
    memory: QRAMMemory,
    query: str,
    tree: BucketBrigadeTree | None = None,
) -> None:
    """Grover-Rudolph con angoli letti dalla QRAM. ``index``"""
    n = len(data)
    for level in range(n):
        target = data[n - 1 - level]
        prefix = [data[n - 1 - i] for i in range(level)]
        addr = list(index) + prefix
        table = memory.level_table(level)
        if query == "qrom":
            qrom_query(qc, addr, angle, table)
        elif query == "bb":
            if tree is None:
                raise ValueError("bucket-brigade richiede l'albero")
            bucket_brigade_query(qc, addr, angle, table, tree)
        else:
            raise ValueError(f"query sconosciuta: {query}")
        _angle_rotation(qc, angle, target, memory.rotation_step(level))
        if query == "qrom":
            qrom_query(qc, addr, angle, table)
        else:
            bucket_brigade_query(qc, addr, angle, table, tree)


# classificatore di Mengoni con QRAM

def make_qram_pair_circuit(
    test_state: np.ndarray,
    sad_state: np.ndarray,
    happy_state: np.ndarray,
    *,
    bits: int,
    query: str,
    measure: bool = True,
):
    """circuito di coppia, fig 7"""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    states = [np.asarray(s, dtype=np.float64) for s in (test_state, sad_state, happy_state)]
    signed = any(np.any(s < -1e-15) for s in states)
    memory = QRAMMemory([states[0], states[0], states[1], states[2]], index_bits=2, bits=bits, signed=signed)
    n = memory.n
    a = QuantumRegister(1, "a")
    m = QuantumRegister(1, "m")
    g = QuantumRegister(n, "g")
    c = QuantumRegister(1, "c")
    th = QuantumRegister(bits, "theta")
    regs = [a, m, g, c, th]
    tree = None
    if query == "bb":
        tree = BucketBrigadeTree.allocate(2 + n - 1 if n > 1 else 2, QuantumRegister)
        regs += [tree.routers, tree.wires]
    qc = QuantumCircuit(*regs)
    if measure:
        out = ClassicalRegister(2, "out")
        qc.add_register(out)
    qc.h(a[0])
    qc.h(m[0])
    kp_state_preparation(qc, [a[0], m[0]], list(g), list(th), memory, query, tree)
    qc.cx(m[0], c[0])
    qc.h(a[0])
    if measure:
        qc.measure(a[0], out[0])
        qc.measure(c[0], out[1])
    return qc


def pair_circuit_qubits(n: int, bits: int, query: str) -> int:
    base = 3 + n + bits  # a, m, c, dati, angolo
    if query == "bb":
        depth = max(2, n + 1)
        base += (1 << depth) - 1 + (1 << (depth + 1)) - 1
    return base


def simulate_qram_pair_circuit(
    test_state: np.ndarray,
    sad_state: np.ndarray,
    happy_state: np.ndarray,
    *,
    bits: int,
    query: str,
    simulator: Any = None,
    shots: int = 1024,
    seed: int | None = None,
):
    """esegue il circuito QRAM esplicito con Aer e restituisce i conteggi"""
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    qc = make_qram_pair_circuit(test_state, sad_state, happy_state, bits=bits, query=query)
    if simulator is None:
        method = "statevector" if qc.num_qubits <= 28 else "matrix_product_state"
        simulator = AerSimulator(method=method)
    tqc = transpile(qc, simulator, optimization_level=0)
    result = simulator.run(tqc, shots=shots, seed_simulator=seed).result()
    return result.get_counts(), qc


def expected_pair_probabilities(test_q: np.ndarray, sad_q: np.ndarray, happy_q: np.ndarray) -> dict[str, float]:
    """p(a, c) attese per il circuito di coppia con stati gia' quantizzati"""
    os_ = float(np.dot(test_q, sad_q))
    oh = float(np.dot(test_q, happy_q))
    return {
        "a0c0": (1 + os_) / 4, "a1c0": (1 - os_) / 4,
        "a0c1": (1 + oh) / 4, "a1c1": (1 - oh) / 4,
    }


# protocollo Superposition

def superposition_joint_state(test_state: np.ndarray, references: Sequence[tuple[np.ndarray, int]]) -> np.ndarray:
    """stato prima dell'Hadamard finale"""
    refs = list(references)
    r = len(refs)
    if r == 0:
        raise ValueError("Nessun riferimento")
    k = max(1, int(math.ceil(math.log2(r))))
    t = np.asarray(test_state, dtype=np.float64)
    n = int(round(math.log2(len(t))))
    dim = 1 << (1 + k + n + 1)
    out = np.zeros(dim, dtype=np.complex128)
    norm = 1.0 / math.sqrt(2 * r)
    for mi, (x, y) in enumerate(refs):
        x = np.asarray(x, dtype=np.float64)
        for g in range(1 << n):
            base = (mi << 1) | (g << (1 + k)) | (int(y) << (1 + k + n))
            out[base] += norm * t[g]  # a = 0
            out[base | 1] += norm * x[g]  # a = 1
    return out


def superposition_expected(test_state: np.ndarray, references: Sequence[tuple[np.ndarray, int]]) -> tuple[float, float]:
    """p(a=0, c=0) e P(a=0, c=1) esatte: sum_{m in c} (1 + <t|x_m>) / (2R)"""
    r = len(references)
    p = [0.0, 0.0]
    for x, y in references:
        p[int(y)] += (1.0 + float(np.dot(test_state, x))) / (2.0 * r)
    return p[0], p[1]


def make_superposition_circuit(test_state: np.ndarray, references: Sequence[tuple[np.ndarray, int]]):
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    state = superposition_joint_state(test_state, references)
    nq = int(round(math.log2(len(state))))
    q = QuantumRegister(nq, "q")
    out = ClassicalRegister(2, "out")
    qc = QuantumCircuit(q, out)
    qc.initialize(state, q)
    qc.h(q[0])
    qc.measure(q[0], out[0])
    qc.measure(q[nq - 1], out[1])
    return qc


# risorse

def pair_circuit_resources(
    n: int,
    bits: int,
    query: str,
    *,
    seed: int = 0,
    basis_gates: Sequence[str] = ("cx", "u"),
    optimization_level: int = 1,
) -> dict[str, Any]:
    """compila il circuito di coppia via QRAM su vettori casuali e conta le"""
    from qiskit import transpile

    rng = np.random.default_rng(seed)
    vecs = []
    for _ in range(3):
        v = rng.normal(size=1 << n)
        vecs.append(v / np.linalg.norm(v))
    qc = make_qram_pair_circuit(*vecs, bits=bits, query=query, measure=False)
    raw_depth = qc.depth()
    tqc = transpile(qc, basis_gates=list(basis_gates), optimization_level=optimization_level, seed_transpiler=seed)
    ops = tqc.count_ops()
    return {
        "loader": f"qram-{query}",
        "data_qubits": n,
        "angle_bits": bits,
        "qubits": qc.num_qubits,
        "raw_depth": raw_depth,
        "depth": tqc.depth(),
        "cx": int(ops.get("cx", 0)),
        "size": int(tqc.size()),
    }

