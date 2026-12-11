from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

_PASS_MANAGER_CACHE: dict[tuple[Any, ...], Any] = {}

import numpy as np

from .constants import (
    DEFAULT_BASIS_GATES,
    DEFAULT_FIDELITY_TOL,
    ENCODER_ALIASES,
    IMPLEMENTED_ENCODERS,
    SHOTS,
)


@dataclass(frozen=True)
class QiskitDependencies:
    qiskit_version: str
    ClassicalRegister: Any
    QuantumCircuit: Any
    QuantumRegister: Any
    transpile: Any
    RYGate: Any
    UCRYGate: Any
    StatePreparation: Any
    Statevector: Any
    AerSimulator: Any
    CouplingMap: Any
    generate_preset_pass_manager: Any


@dataclass(frozen=True)
class PreparedState:
    """one exact state-preparation circuit plus its target state"""

    method: str
    target_state: np.ndarray
    circuit: Any
    fidelity: float
    data_qubits: int
    total_qubits: int
    ancilla_qubits: int

    def to_gate(self, label: str | None = None):
        gate = self.circuit.to_gate(label=label)
        return gate


@dataclass(frozen=True)
class EncoderBenchmark:
    method: str
    qiskit_version: str
    vector_length: int
    padded_dimension: int
    nonzero_amplitudes: int
    data_qubits: int
    total_qubits: int
    ancilla_qubits: int
    fidelity: float
    raw_depth: int
    raw_size: int
    raw_1q: int
    raw_2q: int
    transpiled_depth: int
    transpiled_size: int
    transpiled_1q: int
    transpiled_2q: int
    transpiled_cx: int
    transpiled_swap: int
    basis_gates: str
    coupling: str
    cost_model: str = "measured"
    qram_memory_cells: int = 0
    qram_router_qubits: int = 0
    qram_angle_bits: int = 0
    qram_queries: int = 0

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass(frozen=True)
class QuantumDecision:
    prediction: int | None  # 0=Sad, 1=Happy, None=tie/unknown
    sad_counts: int
    happy_counts: int
    accepted_shots: int
    p_happy_conditional: float
    depth: int
    size: int
    qubits: int
    one_qubit_gates: int
    two_qubit_gates: int
    cx_count: int
    swap_count: int


def require_qiskit() -> QiskitDependencies:
    try:
        import qiskit
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
        from qiskit.circuit.library import RYGate, StatePreparation, UCRYGate
        from qiskit.quantum_info import Statevector
        from qiskit.transpiler import CouplingMap, generate_preset_pass_manager
        from qiskit_aer import AerSimulator
    except ImportError as exc:
        raise RuntimeError(
            "Dipendenze quantum mancanti. Installare qiskit e qiskit-aer."
        ) from exc
    return QiskitDependencies(
        qiskit_version=str(qiskit.__version__),
        ClassicalRegister=ClassicalRegister,
        QuantumCircuit=QuantumCircuit,
        QuantumRegister=QuantumRegister,
        transpile=transpile,
        RYGate=RYGate,
        UCRYGate=UCRYGate,
        StatePreparation=StatePreparation,
        Statevector=Statevector,
        AerSimulator=AerSimulator,
        CouplingMap=CouplingMap,
        generate_preset_pass_manager=generate_preset_pass_manager,
    )


def canonical_encoder_name(method: str) -> str:
    key = method.strip().lower()
    return ENCODER_ALIASES.get(key, key)


def is_known_encoder(method: str) -> bool:
    """encoder classici della lista oppure famiglia QRAM"""
    from .qram import is_qram_encoder

    m = canonical_encoder_name(method)
    return m in IMPLEMENTED_ENCODERS or is_qram_encoder(m)


def normalize_amplitudes(vector: np.ndarray) -> np.ndarray:
    """return the exact target amplitude state, padded to a power of two"""
    x = np.asarray(vector, dtype=np.float64).reshape(-1)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("Vettore vuoto o non finito")
    norm = np.linalg.norm(x)
    if norm <= 1e-14:
        raise ValueError("Grafo con vettore nullo: stato amplitude-encoded non definito")
    nqubits = max(1, int(math.ceil(math.log2(len(x)))))
    out = np.zeros(1 << nqubits, dtype=np.float64)
    out[: len(x)] = x / norm
    return out


def _conditional_ry_angles(state: np.ndarray) -> list[list[float]]:
    """angles for the binary conditional-RY decomposition of a real state"""
    state = np.asarray(state, dtype=np.float64).reshape(-1)
    n = int(round(math.log2(len(state))))
    if (1 << n) != len(state):
        raise ValueError("Lo stato deve avere lunghezza 2**n")
    levels: list[list[float]] = []
    for level in range(n):
        width = 1 << (n - level)
        angles: list[float] = []
        for idx in range(1 << level):
            pos = idx * width
            if width == 2:  # ultimo livello: ampiezze singole, segno incluso
                left = float(state[pos])
                right = float(state[pos + 1])
            else:
                left = float(np.linalg.norm(state[pos : pos + width // 2]))
                right = float(np.linalg.norm(state[pos + width // 2 : pos + width]))
            total = math.hypot(left, right)
            theta = 0.0 if total <= 1e-15 else 2.0 * math.atan2(right, left)
            angles.append(float(theta))
        levels.append(angles)
    return levels


def _bit_reverse(value: int, width: int) -> int:
    out = 0
    for bit in range(width):
        out = (out << 1) | ((value >> bit) & 1)
    return out


def paper_shende_real_circuit(state: np.ndarray, name: str = "Shende"):
    """shende-style multiplexor preparation specialized to real >=0"""
    deps = require_qiskit()
    state = np.asarray(state, dtype=np.float64).reshape(-1)
    n = int(round(math.log2(len(state))))
    if (1 << n) != len(state) or n < 1:
        raise ValueError("Lo stato deve avere lunghezza 2**n")
    if not np.isclose(np.linalg.norm(state), 1.0, atol=1e-10):
        raise ValueError("Lo stato deve essere normalizzato")

    qc = deps.QuantumCircuit(n, name=name)
    levels = _conditional_ry_angles(state)
    for level, angles_prefix_order in enumerate(levels):
        target = n - 1 - level
        if level == 0:
            if abs(angles_prefix_order[0]) > 1e-15:
                qc.ry(angles_prefix_order[0], target)
            continue

        # UCRYGate indexes selector states according to the order of qargs
        angles_local = [0.0] * (1 << level)
        for local_idx in range(1 << level):
            prefix_idx = _bit_reverse(local_idx, level)
            angles_local[local_idx] = angles_prefix_order[prefix_idx]
        controls = [n - 1 - k for k in range(level)]
        qc.append(deps.UCRYGate(angles_local), [target] + controls)
    return qc


def _gray(i: int) -> int:
    return i ^ (i >> 1)


def grover_rudolph_circuit(state: np.ndarray, name: str = "GR"):
    """Grover-Rudolph con rotazioni uniformemente controllate"""
    deps = require_qiskit()
    state = np.asarray(state, dtype=np.float64).reshape(-1)
    n = int(round(math.log2(len(state))))
    if (1 << n) != len(state) or n < 1:
        raise ValueError("Lo stato deve avere lunghezza 2**n")
    if not np.isclose(np.linalg.norm(state), 1.0, atol=1e-10):
        raise ValueError("Lo stato deve essere normalizzato")
    qc = deps.QuantumCircuit(n, name=name)
    for level, alpha in enumerate(_conditional_ry_angles(state)):
        target = n - 1 - level
        if level == 0:
            if abs(alpha[0]) > 1e-14:
                qc.ry(alpha[0], target)
            continue
        k = level
        size = 1 << k
        alpha = np.asarray(alpha, dtype=np.float64)
        # bit j del prefisso (LSB = 0) = qubit dati n - k + j
        x = np.arange(size)
        phi = np.empty(size)
        for i in range(size):
            g = _gray(i)
            signs = np.array([-1.0 if bin(int(xx) & g).count("1") % 2 else 1.0 for xx in x])
            phi[i] = float(np.dot(signs, alpha)) / size
        for i in range(size):
            if abs(phi[i]) > 1e-14:
                qc.ry(float(phi[i]), target)
            flipped = _gray(i) ^ _gray((i + 1) % size)
            j = flipped.bit_length() - 1
            qc.cx(n - k + j, target)
    return qc


def grover_rudolph_mcry_circuit(state: np.ndarray, name: str = "GR"):
    """conditional-RY tree (Grover-Rudolph) with multi-controlled RY gates"""
    deps = require_qiskit()
    state = np.asarray(state, dtype=np.float64).reshape(-1)
    n = int(round(math.log2(len(state))))
    if (1 << n) != len(state) or n < 1:
        raise ValueError("Lo stato deve avere lunghezza 2**n")
    if not np.isclose(np.linalg.norm(state), 1.0, atol=1e-10):
        raise ValueError("Lo stato deve essere normalizzato")

    qc = deps.QuantumCircuit(n, name=name)
    for level, angles in enumerate(_conditional_ry_angles(state)):
        target = n - 1 - level
        for idx, theta in enumerate(angles):
            if abs(theta) <= 1e-14:
                continue
            if level == 0:
                qc.ry(theta, target)
                continue
            controls = [n - 1 - k for k in range(level)]
            binary = format(idx, f"0{level}b")
            zero_controls = [q for q, bit in zip(controls, binary) if bit == "0"]
            for q in zero_controls:
                qc.x(q)
            qc.append(deps.RYGate(theta).control(level, annotated=False), controls + [target])
            for q in zero_controls:
                qc.x(q)
    return qc


def _qiskit_isometry_circuit(state: np.ndarray, name: str = "Iso"):
    deps = require_qiskit()
    n = int(round(math.log2(len(state))))
    qc = deps.QuantumCircuit(n, name=name)
    qc.append(deps.StatePreparation(state, normalize=False, label=name), list(range(n)))
    return qc


def _target_fidelity(circuit: Any, target_state: np.ndarray) -> float:
    deps = require_qiskit()
    actual = np.asarray(deps.Statevector.from_instruction(circuit).data)
    target = np.asarray(target_state, dtype=np.complex128)
    return float(abs(np.vdot(target, actual)) ** 2)


def prepare_state(
    vector: np.ndarray,
    method: str,
    name: str = "G",
    *,
    fidelity_tol: float = DEFAULT_FIDELITY_TOL,
) -> PreparedState:
    """build and verify one exact preparation of the common target state"""
    method = canonical_encoder_name(method)
    target = normalize_amplitudes(vector)
    n = int(round(math.log2(len(target))))

    if method == "paper-shende":
        circuit = paper_shende_real_circuit(target, name=name)
    elif method == "qiskit-isometry":
        circuit = _qiskit_isometry_circuit(target, name=name)
    elif method == "grover-rudolph":
        circuit = grover_rudolph_circuit(target, name=name)
    elif method == "grover-rudolph-mcry":
        circuit = grover_rudolph_mcry_circuit(target, name=name)
    elif method.startswith("qram-"):
        # famiglia QRAM: lo stato e' quello prodotto da Grover-Rudolph con gli angoli
        from .qram import parse_qram_encoder, quantized_state

        enc = parse_qram_encoder(method)
        if enc is None:
            raise ValueError(f"Encoder QRAM sconosciuto: {method}")
        exact = target
        target = quantized_state(exact, enc.bits)
        fid = float(abs(np.dot(exact, target)) ** 2)
        if enc.bits is None and fid < 1.0 - fidelity_tol:
            raise RuntimeError(f"qram-ideal: fidelity {fid}")
        return PreparedState(
            method=method, target_state=target, circuit=None, fidelity=fid,
            data_qubits=n, total_qubits=n, ancilla_qubits=0,
        )
    elif method == "low-depth":
        raise NotImplementedError(
            "low-depth e' riservato a un algoritmo specifico con ancilla e depth "
            "asintoticamente inferiore. Non viene simulato finche' non scegliamo e "
            "implementiamo una costruzione pubblicata verificabile."
        )
    elif method == "qram":
        raise NotImplementedError(
            "QRAM non e' equivalente a StatePreparation. Serve un vero modello di "
            "memory loading/query e vanno contabilizzati separatamente build/load e query."
        )
    else:
        raise ValueError(f"Encoder sconosciuto: {method}")

    fidelity = _target_fidelity(circuit, target)
    if fidelity < 1.0 - fidelity_tol:
        raise RuntimeError(
            f"Encoder {method}: fidelity={fidelity:.12f} < {1.0-fidelity_tol:.12f}. "
            "Preparazione non equivalente al target: benchmark interrotto."
        )
    return PreparedState(
        method=method,
        target_state=target,
        circuit=circuit,
        fidelity=fidelity,
        data_qubits=n,
        total_qubits=int(circuit.num_qubits),
        ancilla_qubits=int(circuit.num_qubits - n),
    )


def compare_encoder_fidelity(vector: np.ndarray, method_a: str, method_b: str) -> float:
    a = prepare_state(vector, method_a, "A")
    b = prepare_state(vector, method_b, "B")
    deps = require_qiskit()
    av = np.asarray(deps.Statevector.from_instruction(a.circuit).data)
    bv = np.asarray(deps.Statevector.from_instruction(b.circuit).data)
    return float(abs(np.vdot(av, bv)) ** 2)


def _operation_counts(circuit: Any) -> tuple[int, int, int, int]:
    one = two = cx = swap = 0
    for instruction in circuit.data:
        op = instruction.operation
        nq = int(op.num_qubits)
        if nq == 1:
            one += 1
        elif nq == 2:
            two += 1
        if op.name == "cx":
            cx += 1
        elif op.name == "swap":
            swap += 1
    return one, two, cx, swap


def _coupling_map(kind: str, nqubits: int):
    deps = require_qiskit()
    kind = kind.lower()
    if kind in ("none", "abstract", "all-to-all"):
        return None
    if kind == "line":
        edges: list[list[int]] = []
        for i in range(max(0, nqubits - 1)):
            edges.extend(([i, i + 1], [i + 1, i]))
        return deps.CouplingMap(edges)
    raise ValueError("coupling deve essere 'abstract', 'all-to-all' oppure 'line'")




def _cached_pass_manager(
    *,
    num_qubits: int,
    basis_gates: Iterable[str] | None,
    coupling: str,
    optimization_level: int,
    seed_transpiler: int | None,
):
    """build a transpiler pass manager once and reuse it"""
    deps = require_qiskit()
    basis = tuple(x.strip() for x in (basis_gates or ()) if x.strip())
    seed_key = None if seed_transpiler is None else int(seed_transpiler)
    key = (int(num_qubits), basis, coupling, int(optimization_level), seed_key)
    pm = _PASS_MANAGER_CACHE.get(key)
    if pm is None:
        cmap = _coupling_map(coupling, int(num_qubits))
        kwargs: dict[str, Any] = {
            "optimization_level": int(optimization_level),
            "seed_transpiler": seed_key,
        }
        if basis:
            kwargs["basis_gates"] = list(basis)
        if cmap is not None:
            kwargs["coupling_map"] = cmap
        pm = deps.generate_preset_pass_manager(**kwargs)
        _PASS_MANAGER_CACHE[key] = pm
    return pm


def _transpile_cached(
    circuit: Any,
    *,
    basis_gates: Iterable[str] | None,
    coupling: str,
    optimization_level: int,
    seed_transpiler: int | None,
):
    pm = _cached_pass_manager(
        num_qubits=int(circuit.num_qubits),
        basis_gates=basis_gates,
        coupling=coupling,
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
    )
    return pm.run(circuit)


def benchmark_prepared_state(
    vector: np.ndarray,
    method: str,
    *,
    basis_gates: Iterable[str] = DEFAULT_BASIS_GATES,
    coupling: str = "abstract",
    optimization_level: int = 0,
    seed_transpiler: int = 42,
    fidelity_tol: float = DEFAULT_FIDELITY_TOL,
) -> tuple[PreparedState, EncoderBenchmark]:
    """benchmark state preparation alone"""
    deps = require_qiskit()
    prepared = prepare_state(vector, method, fidelity_tol=fidelity_tol)
    if prepared.method.startswith("qram-"):
        from .qram import parse_qram_encoder

        enc = parse_qram_encoder(prepared.method)
        target = normalize_amplitudes(vector)
        est = qram_resource_estimate(prepared.data_qubits, enc.bits or 16)
        bench = EncoderBenchmark(
            method=prepared.method, qiskit_version=deps.qiskit_version,
            vector_length=int(np.asarray(vector).size), padded_dimension=int(len(target)),
            nonzero_amplitudes=int(np.count_nonzero(np.abs(target) > 1e-14)),
            data_qubits=prepared.data_qubits, total_qubits=est["total_qubits"],
            ancilla_qubits=est["total_qubits"] - prepared.data_qubits,
            fidelity=round(prepared.fidelity, 14),
            raw_depth=est["depth"], raw_size=0, raw_1q=0, raw_2q=0,
            # fidelity = |<amplitude encoding esatto | stato QRAM a b bit>|^2
            transpiled_depth=est["depth"], transpiled_size=0, transpiled_1q=0,
            transpiled_2q=0, transpiled_cx=0, transpiled_swap=0,
            basis_gates="", coupling="qram-model",
            cost_model="analytic: Grover-Rudolph + KP-tree + bucket-brigade",
            qram_memory_cells=est["memory_cells"], qram_router_qubits=est["router_qubits"],
            qram_angle_bits=est["angle_bits"], qram_queries=est["queries"],
        )
        return prepared, bench
    raw_1q, raw_2q, _, _ = _operation_counts(prepared.circuit)
    basis = tuple(x.strip() for x in basis_gates if x.strip())
    tqc = _transpile_cached(
        prepared.circuit,
        basis_gates=basis,
        coupling=coupling,
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
    )
    t1, t2, tcx, tswap = _operation_counts(tqc)
    target = normalize_amplitudes(vector)
    bench = EncoderBenchmark(
        method=prepared.method,
        qiskit_version=deps.qiskit_version,
        vector_length=int(np.asarray(vector).size),
        padded_dimension=int(len(target)),
        nonzero_amplitudes=int(np.count_nonzero(np.abs(target) > 1e-14)),
        data_qubits=prepared.data_qubits,
        total_qubits=prepared.total_qubits,
        ancilla_qubits=prepared.ancilla_qubits,
        fidelity=round(prepared.fidelity, 14),
        raw_depth=int(prepared.circuit.depth()),
        raw_size=int(prepared.circuit.size()),
        raw_1q=raw_1q,
        raw_2q=raw_2q,
        transpiled_depth=int(tqc.depth()),
        transpiled_size=int(tqc.size()),
        transpiled_1q=t1,
        transpiled_2q=t2,
        transpiled_cx=tcx,
        transpiled_swap=tswap,
        basis_gates=",".join(basis),
        coupling=coupling,
    )
    return prepared, bench


def make_mengoni_pair_circuit_from_prepared(
    test: PreparedState,
    sad: PreparedState,
    happy: PreparedState,
):
    """circuito di coppia, fig 7"""
    deps = require_qiskit()
    if len({test.data_qubits, sad.data_qubits, happy.data_qubits}) != 1:
        raise ValueError("Gli stati test/sad/happy devono avere la stessa dimensione")
    if any(p.ancilla_qubits for p in (test, sad, happy)):
        raise NotImplementedError(
            "Il classificatore controllato con loader ad ancilla richiede una specifica "
            "clean-ancilla embedding. Non viene assunto automaticamente."
        )
    nqubits = test.data_qubits

    a = deps.QuantumRegister(1, "a")
    m = deps.QuantumRegister(1, "m")
    g = deps.QuantumRegister(nqubits, "g")
    c = deps.QuantumRegister(1, "c")
    out = deps.ClassicalRegister(2, "out")
    qc = deps.QuantumCircuit(a, m, g, c, out)

    qc.h(a[0])
    qc.h(m[0])

    g_test = test.to_gate("Gtest")
    g_sad = sad.to_gate("Gsad")
    g_happy = happy.to_gate("Ghappy")

    # test state on ancilla |0>
    qc.x(a[0])
    qc.append(g_test.control(1, annotated=False), [a[0], *g])
    qc.x(a[0])

    # training state on ancilla |1>, selected by m
    qc.x(m[0])
    qc.append(g_sad.control(2, annotated=False), [a[0], m[0], *g])
    qc.x(m[0])
    qc.append(g_happy.control(2, annotated=False), [a[0], m[0], *g])

    qc.cx(m[0], c[0])
    qc.h(a[0])
    qc.measure(a[0], out[0])
    qc.measure(c[0], out[1])
    return qc


def qram_resource_estimate(data_qubits: int, angle_bits: int = 16) -> dict[str, int]:
    """stima analitica (costanti unitarie) di Grover-Rudolph con QRAM."""
    n = int(data_qubits)
    b = int(angle_bits)
    routers = max(0, (1 << (n - 1)) - 1)
    depth = sum(2 * (2 * l + 1) + b for l in range(n))
    return {
        "data_qubits": n,
        "angle_bits": b,
        "router_qubits": routers,
        "total_qubits": n + b + routers,
        "memory_cells": (1 << n) - 1,
        "queries": 2 * n,
        "depth": depth,
    }


def _qram_ideal_joint_state(test: PreparedState, sad: PreparedState, happy: PreparedState) -> np.ndarray:
    """stato del classificatore di Mengoni subito prima dell'Hadamard finale"""
    n = test.data_qubits
    dim_g = 1 << n
    out = np.zeros(1 << (n + 3), dtype=np.complex128)
    for m, train in ((0, sad), (1, happy)):
        for a, vec in ((0, test.target_state), (1, train.target_state)):
            for k in range(dim_g):
                idx = a | (m << 1) | (k << 2) | (m << (n + 2))
                out[idx] += 0.5 * vec[k]
    return out


def make_qram_ideal_pair_circuit(test: PreparedState, sad: PreparedState, happy: PreparedState):
    """classificatore di fig 7"""
    deps = require_qiskit()
    n = test.data_qubits
    a = deps.QuantumRegister(1, "a")
    m = deps.QuantumRegister(1, "m")
    g = deps.QuantumRegister(n, "g")
    c = deps.QuantumRegister(1, "c")
    out = deps.ClassicalRegister(2, "out")
    qc = deps.QuantumCircuit(a, m, g, c, out)
    qc.initialize(_qram_ideal_joint_state(test, sad, happy), qc.qubits)
    qc.h(a[0])
    qc.measure(a[0], out[0])
    qc.measure(c[0], out[1])
    return qc


def make_mengoni_pair_circuit(
    test_vector: np.ndarray,
    sad_vector: np.ndarray,
    happy_vector: np.ndarray,
    encoder: str,
):
    return make_mengoni_pair_circuit_from_prepared(
        prepare_state(test_vector, encoder, "Gtest"),
        prepare_state(sad_vector, encoder, "Gsad"),
        prepare_state(happy_vector, encoder, "Ghappy"),
    )


def _interpret_pair_counts(counts: dict[str, int]) -> tuple[int | None, int, int, int, float]:
    sad = 0
    happy = 0
    for bits, number in counts.items():
        val = int(bits.replace(" ", ""), 2)
        ancilla = val & 1
        klass = (val >> 1) & 1
        if ancilla == 0:
            if klass == 0:
                sad += int(number)
            else:
                happy += int(number)
    accepted = sad + happy
    if accepted == 0:
        # puo' succedere se il test e' antiparallelo a entrambi i riferimenti
        return None, 0, 0, 0, float("nan")
    p_happy = happy / accepted
    pred = None if sad == happy else int(happy > sad)
    return pred, sad, happy, accepted, p_happy


def simulate_mengoni_pair_prepared(
    test: PreparedState,
    sad: PreparedState,
    happy: PreparedState,
    *,
    simulator: Any,
    shots: int = SHOTS,
    seed: int | None = None,
    optimization_level: int = 0,
    basis_gates: Iterable[str] | None = None,
    coupling: str = "abstract",
    sampler: str = "aer",
) -> QuantumDecision:
    deps = require_qiskit()
    if sampler == "exact" and test.method.startswith("qram-") and not test.method.startswith(("qram-qrom", "qram-bb")):
        # campionamento diretto dalle probabilita' di Born del circuito ideale
        os_ = float(np.dot(test.target_state, sad.target_state))
        oh = float(np.dot(test.target_state, happy.target_state))
        probs = np.clip(np.array([(1 + os_) / 4, (1 - os_) / 4, (1 + oh) / 4, (1 - oh) / 4]), 0, None)
        counts_arr = np.random.default_rng(seed).multinomial(shots, probs / probs.sum())
        counts = {"00": int(counts_arr[0]), "01": int(counts_arr[1]), "10": int(counts_arr[2]), "11": int(counts_arr[3])}
        pred, sad_counts, happy_counts, accepted, p_happy = _interpret_pair_counts(counts)
        from .qram import parse_qram_encoder

        enc = parse_qram_encoder(test.method)
        est = qram_resource_estimate(test.data_qubits, enc.bits or 16)
        return QuantumDecision(
            prediction=pred, sad_counts=sad_counts, happy_counts=happy_counts,
            accepted_shots=accepted, p_happy_conditional=p_happy,
            depth=int(est["depth"]), size=0, qubits=test.data_qubits + 3,
            one_qubit_gates=0, two_qubit_gates=0, cx_count=0, swap_count=0,
        )
    if test.method.startswith("qram-"):
        from .qram import parse_qram_encoder, simulate_qram_pair_circuit

        enc = parse_qram_encoder(test.method)
        if enc.explicit_circuit:
            # circuito QRAM esplicito (query QROM o bucket-brigade) eseguito da Aer
            counts, qc_explicit = simulate_qram_pair_circuit(
                test.target_state, sad.target_state, happy.target_state,
                bits=enc.bits, query=enc.kind, shots=shots, seed=seed,
            )
            pred, sad_counts, happy_counts, accepted, p_happy = _interpret_pair_counts(counts)
            return QuantumDecision(
                prediction=pred, sad_counts=sad_counts, happy_counts=happy_counts,
                accepted_shots=accepted, p_happy_conditional=p_happy,
                depth=int(qc_explicit.depth()), size=int(qc_explicit.size()),
                qubits=int(qc_explicit.num_qubits), one_qubit_gates=0, two_qubit_gates=0,
                cx_count=0, swap_count=0,
            )
        qc = make_qram_ideal_pair_circuit(test, sad, happy)
        result = simulator.run(qc, shots=shots, seed_simulator=seed).result()
        pred, sad_counts, happy_counts, accepted, p_happy = _interpret_pair_counts(result.get_counts())
        est = qram_resource_estimate(test.data_qubits, enc.bits or 16)
        return QuantumDecision(
            prediction=pred, sad_counts=sad_counts, happy_counts=happy_counts,
            accepted_shots=accepted, p_happy_conditional=p_happy,
            depth=int(est["depth"]), size=0, qubits=int(qc.num_qubits),
            one_qubit_gates=0, two_qubit_gates=0, cx_count=0, swap_count=0,
        )
    qc = make_mengoni_pair_circuit_from_prepared(test, sad, happy)
    # compile against one explicit abstract target and use Aer only for execution
    tqc = _transpile_cached(
        qc,
        basis_gates=basis_gates,
        coupling=coupling,
        optimization_level=optimization_level,
        seed_transpiler=42,
    )
    result = simulator.run(tqc, shots=shots, seed_simulator=seed).result()
    pred, sad_counts, happy_counts, accepted, p_happy = _interpret_pair_counts(result.get_counts())
    one, two, cx, swap = _operation_counts(tqc)
    return QuantumDecision(
        prediction=pred,
        sad_counts=sad_counts,
        happy_counts=happy_counts,
        accepted_shots=accepted,
        p_happy_conditional=p_happy,
        depth=int(tqc.depth()),
        size=int(tqc.size()),
        qubits=int(qc.num_qubits),
        one_qubit_gates=one,
        two_qubit_gates=two,
        cx_count=cx,
        swap_count=swap,
    )


def simulate_mengoni_pair(
    test_vector: np.ndarray,
    sad_vector: np.ndarray,
    happy_vector: np.ndarray,
    *,
    encoder: str,
    simulator: Any,
    shots: int = SHOTS,
    seed: int | None = None,
    optimization_level: int = 0,
) -> QuantumDecision:
    return simulate_mengoni_pair_prepared(
        prepare_state(test_vector, encoder, "Gtest"),
        prepare_state(sad_vector, encoder, "Gsad"),
        prepare_state(happy_vector, encoder, "Ghappy"),
        simulator=simulator,
        shots=shots,
        seed=seed,
        optimization_level=optimization_level,
    )



@dataclass(frozen=True)
class ExactPairProbabilities:
    """probabilita' congiunte senza shot, post-selezione e overlap attesi"""

    sad_joint: float
    happy_joint: float
    rejected_probability: float
    acceptance_probability: float
    p_happy_conditional: float
    overlap_sad: float
    overlap_happy: float
    prediction: int | None


def exact_pair_probabilities_prepared(
    test: PreparedState,
    sad: PreparedState,
    happy: PreparedState,
) -> ExactPairProbabilities:
    """statevector dell'intero circuito Mengoni, prima delle misure"""
    deps = require_qiskit()
    if test.method.startswith("qram-"):
        qc = make_qram_ideal_pair_circuit(test, sad, happy)
    else:
        qc = make_mengoni_pair_circuit_from_prepared(test, sad, happy)
    unmeasured = qc.remove_final_measurements(inplace=False)
    label_qubit = 2 + test.data_qubits  # a, m, g[0..n-1], c
    probs = np.asarray(
        deps.Statevector.from_instruction(unmeasured).probabilities(
            qargs=[0, label_qubit]
        ),
        dtype=float,
    )
    p_sad = float(probs[0])
    p_happy = float(probs[2])
    p_accepted = p_sad + p_happy
    if p_accepted <= 0:
        raise RuntimeError("Nessuna probabilita' post-selezionata")
    t, s, h = test.target_state, sad.target_state, happy.target_state
    os = float(np.dot(t, s))
    oh = float(np.dot(t, h))
    p_cond = p_happy / p_accepted
    prediction = None if np.isclose(p_sad, p_happy, atol=1e-12, rtol=0) else int(p_happy > p_sad)
    return ExactPairProbabilities(
        sad_joint=p_sad,
        happy_joint=p_happy,
        rejected_probability=float(probs[1] + probs[3]),
        acceptance_probability=p_accepted,
        p_happy_conditional=p_cond,
        overlap_sad=os,
        overlap_happy=oh,
        prediction=prediction,
    )


def validate_mengoni_pair_statevector(
    test_vector: np.ndarray,
    sad_vector: np.ndarray,
    happy_vector: np.ndarray,
    *,
    encoder: str = "grover-rudolph",
    atol: float = 1e-9,
) -> dict[str, float | int | str | None]:
    """test fail-fast delle probabilita' teoriche contro il circuito completo"""
    t = prepare_state(test_vector, encoder, "Test")
    s = prepare_state(sad_vector, encoder, "Sad")
    h = prepare_state(happy_vector, encoder, "Happy")
    actual = exact_pair_probabilities_prepared(t, s, h)
    os, oh = actual.overlap_sad, actual.overlap_happy
    expected_sad = (1.0 + os) / 4.0
    expected_happy = (1.0 + oh) / 4.0
    expected_accepted = expected_sad + expected_happy
    expected_cond = expected_happy / expected_accepted
    expected_pred = ideal_pair_prediction(test_vector, sad_vector, happy_vector)
    checks = {
        "p_sad_joint": (actual.sad_joint, expected_sad),
        "p_happy_joint": (actual.happy_joint, expected_happy),
        "p_accept": (actual.acceptance_probability, expected_accepted),
        "p_happy_conditional": (actual.p_happy_conditional, expected_cond),
        "p_rejected": (actual.rejected_probability, 1.0 - expected_accepted),
    }
    errors = {k: abs(got - expected) for k, (got, expected) in checks.items()}
    if any(not np.isfinite(error) or error > atol for error in errors.values()):
        raise AssertionError(f"Circuito vs teoria: errore eccessivo: {errors}")
    if actual.prediction != expected_pred:
        raise AssertionError(f"Predizione differente: Statevector={actual.prediction}, teoria={expected_pred}")
    return {
        "encoder": canonical_encoder_name(encoder),
        "nqubits": t.data_qubits,
        "overlap_sad": os,
        "overlap_happy": oh,
        "p_sad_joint": actual.sad_joint,
        "p_happy_joint": actual.happy_joint,
        "p_accept": actual.acceptance_probability,
        "p_happy_conditional": actual.p_happy_conditional,
        "prediction": actual.prediction,
        "max_abs_error": max(errors.values()),
    }

def ideal_pair_prediction(test_vector: np.ndarray, sad_vector: np.ndarray, happy_vector: np.ndarray) -> int | None:
    """no-shot reference: overlap ranking for the common target states"""
    t = normalize_amplitudes(test_vector)
    s = normalize_amplitudes(sad_vector)
    h = normalize_amplitudes(happy_vector)
    os = float(np.dot(t, s))
    oh = float(np.dot(t, h))
    if np.isclose(os, oh, atol=1e-12, rtol=0):
        return None
    return int(oh > os)


def implemented_encoders() -> tuple[str, ...]:
    return IMPLEMENTED_ENCODERS


def encoder_metadata() -> list[dict[str, str]]:
    """methodological status table written with each experiment"""
    return [
        {
            "encoder": "paper-shende",
            "status": "implemented",
            "role": "paper baseline",
            "target_state": "exact amplitude encoding",
            "depth_claim": "measure; dense no-ancilla preparation scales with state dimension",
            "notes": "real/non-negative multiplexed-Ry specialization; fidelity checked at runtime",
        },
        {
            "encoder": "qiskit-isometry",
            "status": "implemented",
            "role": "modern Qiskit control",
            "target_state": "exact amplitude encoding",
            "depth_claim": "measure",
            "notes": "current StatePreparation uses Isometry synthesis; not the historical Mengoni/Shende baseline",
        },
        {
            "encoder": "grover-rudolph",
            "status": "implemented",
            "role": "thesis loader: GR angles + multiplexed RY (Mottonen, Gray code)",
            "target_state": "exact amplitude encoding",
            "depth_claim": "2^n - 2 CX, same as paper-shende; O(log^2 N) only with a QRAM supplying the angles",
            "notes": "grover-rudolph-mcry = same angles with multi-controlled RY (much deeper)",
        },
        {
            "encoder": "qram-ideal",
            "status": "implemented (oracle + analytic cost)",
            "role": "QRAM data loading for accuracy experiments",
            "target_state": "exact amplitude encoding (same state as grover-rudolph)",
            "depth_claim": "analytic model O(n^2 + n*b) = O(log^2 N) with O(N) router qubits",
            "notes": "accuracy simulated with ideal loading; resources from qram_resource_estimate",
        },
        {
            "encoder": "low-depth",
            "status": "reserved",
            "role": "thesis target",
            "target_state": "must be exact or have reported approximation error",
            "depth_claim": "candidate should have provably lower asymptotic depth",
            "notes": "select one published ancilla-assisted construction before implementation",
        },
        {
            "encoder": "qram",
            "status": "reserved",
            "role": "data-loading extension",
            "target_state": "amplitude encoded after a specified QRAM protocol",
            "depth_claim": "separate memory build/load cost from query depth",
            "notes": "never alias to StatePreparation",
        },
    ]


def ideal_prediction_from_states(test: PreparedState, sad: PreparedState, happy: PreparedState) -> int | None:
    """predizione a infiniti shot sugli stati effettivamente preparati"""
    os_ = float(np.dot(test.target_state, sad.target_state))
    oh = float(np.dot(test.target_state, happy.target_state))
    if np.isclose(os_, oh, atol=1e-12, rtol=0):
        return None
    return int(oh > os_)


def simulate_superposition(
    test: PreparedState,
    references: list[tuple[PreparedState, int]],
    *,
    simulator: Any,
    shots: int = SHOTS,
    seed: int | None = None,
    sampler: str = "aer",
) -> tuple[int | None, int | None, float]:
    """protocollo Superposition (QRAM)"""
    from .qram import make_superposition_circuit, superposition_expected

    refs = [(p.target_state, y) for p, y in references]
    p0, p1 = superposition_expected(test.target_state, refs)
    if sampler == "exact":
        probs = np.clip(np.array([p0, p1, 1.0 - p0 - p1]), 0, None)
        k = np.random.default_rng(seed).multinomial(shots, probs / probs.sum())
        pred = None if k[0] == k[1] else int(k[1] > k[0])
        if k[0] + k[1] == 0:
            pred = None
    else:
        qc = make_superposition_circuit(test.target_state, refs)
        result = simulator.run(qc, shots=shots, seed_simulator=seed).result()
        pred = _interpret_pair_counts(result.get_counts())[0]
    exact = None if np.isclose(p0, p1, atol=1e-12, rtol=0) else int(p1 > p0)
    return pred, exact, p0 + p1
