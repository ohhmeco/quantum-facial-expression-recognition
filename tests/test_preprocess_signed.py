"""test delle modifiche: preprocessing"""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Code.graphs_handle import FeaturePreprocessor
from Code.quantum import (
    normalize_amplitudes,
    prepare_state,
    qram_resource_estimate,
    validate_mengoni_pair_statevector,
)


def test_preprocessor_fit_only_on_training():
    train = np.array([[1.0, 10.0], [3.0, 14.0]])
    prep = FeaturePreprocessor("standardize").fit(train)
    np.testing.assert_allclose(prep.mean_, [2.0, 12.0])
    np.testing.assert_allclose(prep.std_, [1.0, 2.0])
    # il test viene trasformato con le statistiche del training, non con le proprie
    np.testing.assert_allclose(prep.transform(np.array([4.0, 12.0])), [2.0, 0.0])


def test_preprocessor_none_is_identity_and_constant_feature_safe():
    train = np.array([[1.0, 0.0], [3.0, 0.0]])
    v = np.array([5.0, 0.0])
    np.testing.assert_allclose(FeaturePreprocessor("none").fit(train).transform(v), v)
    out = FeaturePreprocessor("standardize").fit(train).transform(v)
    assert np.all(np.isfinite(out))


def test_centering_separates_parallel_states():
    # esempio della spiegazione: happy (30,12), sad (26,10)
    h, s = np.array([30.0, 12.0]), np.array([26.0, 10.0])
    raw_overlap = normalize_amplitudes(h) @ normalize_amplitudes(s)
    prep = FeaturePreprocessor("center").fit(np.stack([h, s]))
    cen_overlap = normalize_amplitudes(prep.transform(h)) @ normalize_amplitudes(prep.transform(s))
    assert raw_overlap > 0.999
    assert cen_overlap == pytest.approx(-1.0)


@pytest.mark.parametrize("method", ["grover-rudolph", "paper-shende", "qiskit-isometry", "qram-ideal"])
@pytest.mark.parametrize("length", [2, 5, 8, 28])
def test_signed_amplitudes_exact(method, length):
    rng = np.random.default_rng(length)
    v = rng.normal(size=length)
    prep = prepare_state(v, method)  # fallisce internamente se fidelity < 1-1e-9
    assert prep.fidelity == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("encoder", ["grover-rudolph", "paper-shende", "qram-ideal"])
def test_full_circuit_signed_vectors(encoder):
    rng = np.random.default_rng(7)
    for _ in range(3):
        t, s, h = (rng.normal(size=8) for _ in range(3))
        res = validate_mengoni_pair_statevector(t, s, h, encoder=encoder)
        assert res["max_abs_error"] <= 1e-9


def test_qram_resource_estimate_scaling():
    est = [qram_resource_estimate(n) for n in (5, 6, 7)]
    assert [e["memory_cells"] for e in est] == [31, 63, 127]
    assert [e["router_qubits"] for e in est] == [15, 31, 63]
    assert all(a["depth"] < b["depth"] for a, b in zip(est, est[1:]))


def test_presence_variance_ranking_prefers_stable_edges():
    from Code.dataset_handle import FaceSample
    from Code.graphs_handle import GraphConfiguration, rank_features_presence_variance

    # bocca con 3 soli punti non nulli
    rng = np.random.default_rng(0)
    samples = []
    for k in range(20):
        pts = np.array([[0, 0], [10 + rng.normal(), 0], [0, 5 + 3 * rng.normal()]], float)
        face = np.zeros((68, 2)); face[48:51] = pts
        face[36:42] = [-5, -5]; face[42:48] = [15, -5]
        samples.append(FaceSample(k, 3, face, face[48:68].copy(), np.zeros((48, 48), np.uint8), "dlib"))
    from Code.graphs_handle import rank_features_variance, upper_triangle_pair_indices
    cfg = GraphConfiguration("mouth", "complete")
    half = np.arange(3)
    pi, pj = upper_triangle_pair_indices(20)
    r_var = rank_features_variance(samples, cfg, half, pi, pj)
    r_pv, presence, _ = rank_features_presence_variance(samples, cfg, half, pi, pj, min_presence=0.9)
    # archi con presenza piena (lunghezza > 0) vengono prima di quelli sempre nulli
    assert np.all(presence[r_pv[:3]] == 1.0)
    assert set(r_pv[:3]) == set(r_var[:3])


def test_fisher_picks_discriminative_edge():
    from Code.dataset_handle import FaceSample
    from Code.graphs_handle import GraphConfiguration, rank_features_fisher, upper_triangle_pair_indices

    rng = np.random.default_rng(1)
    samples, y = [], []
    for k in range(40):
        label = k % 2
        # punto 1: rumore grande ma uguale tra le classi
        pts = np.array([[0, 0], [10 + 3 * rng.normal(), 0], [0, 5 + label + 0.1 * rng.normal()]], float)
        face = np.zeros((68, 2)); face[48:51] = pts
        samples.append(FaceSample(k, 3, face, face[48:68].copy(), np.zeros((48, 48), np.uint8), "dlib"))
        y.append(label)
    cfg = GraphConfiguration("mouth", "complete")
    pi, pj = upper_triangle_pair_indices(20)
    ranking, _, _ = rank_features_fisher(samples, np.array(y), cfg, np.arange(3), pi, pj)
    assert (int(pi[ranking[0]]), int(pj[ranking[0]])) == (0, 2)
