"""test del modulo QRAM: python -m pytest -q tests/test_qram.py"""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Code.qram import (
    expected_pair_probabilities, make_qram_pair_circuit, parse_qram_encoder, quantized_state,
    superposition_expected, superposition_joint_state, pair_circuit_qubits,
)
from Code.quantum import normalize_amplitudes


def _rand(n, rng, signed=True):
    v = rng.normal(size=1 << n) if signed else rng.uniform(0.1, 1, size=1 << n)
    return v / np.linalg.norm(v)


def test_parse_encoder_names():
    assert parse_qram_encoder("qram-ideal").kind == "ideal"
    e = parse_qram_encoder("qram-b6"); assert (e.kind, e.bits) == ("state", 6)
    e = parse_qram_encoder("qram-bb-b4"); assert (e.kind, e.bits) == ("bb", 4)
    assert parse_qram_encoder("grover-rudolph") is None


@pytest.mark.parametrize("signed", [True, False])
def test_quantized_state_converges(signed):
    rng = np.random.default_rng(3)
    v = _rand(4, rng, signed)
    fids = [abs(np.dot(v, quantized_state(v, b))) ** 2 for b in (2, 4, 8, 12, 16)]
    assert fids[-1] > 1 - 1e-6
    assert fids[0] < fids[-1]


def _marginals(qc, a_idx, c_idx, clean_idx):
    from qiskit.quantum_info import Statevector
    sv = Statevector.from_instruction(qc)
    probs = sv.probabilities_dict()
    out = {"a0c0": 0.0, "a1c0": 0.0, "a0c1": 0.0, "a1c1": 0.0}
    dirty = 0.0
    nq = qc.num_qubits
    for bits, p in probs.items():
        b = bits[::-1]  # b[i] = qubit i
        if any(b[i] == "1" for i in clean_idx):
            dirty += p
        out[f"a{b[a_idx]}c{b[c_idx]}"] += p
    return out, dirty


@pytest.mark.parametrize("query,n,bits", [("qrom", 1, 4), ("qrom", 2, 5), ("qrom", 3, 3), ("bb", 1, 3)])
def test_explicit_qram_pair_circuit_matches_theory(query, n, bits):
    rng = np.random.default_rng(10 + n)
    t, s, h = (_rand(n, rng) for _ in range(3))
    qc = make_qram_pair_circuit(t, s, h, bits=bits, query=query, measure=False)
    assert qc.num_qubits == pair_circuit_qubits(n, bits, query)
    nq = qc.num_qubits
    a_idx, c_idx = 0, 2 + n
    clean = list(range(3 + n, nq))  # registro angolo + albero
    got, dirty = _marginals(qc, a_idx, c_idx, clean)
    signed = True
    tq, sq, hq = (quantized_state(x, bits, signed) for x in (t, s, h))
    exp = expected_pair_probabilities(tq, sq, hq)
    assert dirty < 1e-9, "ancille QRAM non ripulite"
    for k in exp:
        assert got[k] == pytest.approx(exp[k], abs=1e-9)


def test_superposition_state_probabilities():
    rng = np.random.default_rng(5)
    t = _rand(2, rng)
    refs = [(_rand(2, rng), y) for y in (0, 1, 0, 1, 1, 0)]
    st = superposition_joint_state(t, refs)
    assert np.linalg.norm(st) == pytest.approx(1.0)
    # applica H su a (qubit 0) e calcola P(a=0, c)
    nq = int(np.log2(len(st)))
    psi = st.reshape(-1, 2)  # ultimo asse = qubit 0
    plus = (psi[:, 0] + psi[:, 1]) / np.sqrt(2)
    plus = plus.reshape(2, -1)  # primo asse = qubit c (piu' significativo)
    p0, p1 = (float(np.sum(np.abs(plus[c]) ** 2)) for c in (0, 1))
    e0, e1 = superposition_expected(t, refs)
    assert p0 == pytest.approx(e0) and p1 == pytest.approx(e1)


def test_bucket_brigade_two_data_qubits_mps():
    """bucket-brigade con 2 qubit dati"""
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    rng = np.random.default_rng(12)
    n, bits = 2, 3
    t, s, h = (_rand(n, rng) for _ in range(3))
    qc = make_qram_pair_circuit(t, s, h, bits=bits, query="bb", measure=False)
    qc.save_probabilities([0, 2 + n], label="ac")
    qc.save_probabilities(list(range(3 + n, 3 + n + bits)), label="theta")
    sim = AerSimulator(method="matrix_product_state")
    data = sim.run(transpile(qc, sim, optimization_level=0), shots=1).result().data()
    p = data["ac"]
    exp = expected_pair_probabilities(*(quantized_state(x, bits, True) for x in (t, s, h)))
    assert p[0] == pytest.approx(exp["a0c0"], abs=1e-8)
    assert p[2] == pytest.approx(exp["a0c1"], abs=1e-8)
    assert data["theta"][0] == pytest.approx(1.0, abs=1e-8)
