"""test leggeri che non richiedono il dataset CK+"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Code.graphs_handle import graph_vector_from_points  # noqa: E402
from Code.quantum import ideal_pair_prediction, normalize_amplitudes  # noqa: E402


def _adjacency(vector: np.ndarray, n: int) -> np.ndarray:
    a = np.zeros((n, n))
    i, j = np.triu_indices(n, k=1)
    a[i, j] = vector
    return a + a.T


def test_graph_vector_complete():
    pts = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    v = graph_vector_from_points(pts, "complete")
    assert v.shape == (3,)
    assert np.allclose(np.sort(v), np.sort([1.0, 1.0, np.sqrt(2)]))


def test_graph_vector_meshed_has_only_delaunay_edges():
    # quadrato con un punto al centro
    pts = np.asarray([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [1.0, 1.0]])
    full = graph_vector_from_points(pts, "complete")
    mesh = graph_vector_from_points(pts, "meshed")
    assert mesh.shape == full.shape
    assert np.count_nonzero(mesh) == 8  # 4 lati + 4 raggi verso il centro
    assert np.allclose(mesh[mesh > 0], full[mesh > 0])


def test_frobenius_equals_upper_triangle_distance():
    """eq"""
    rng = np.random.default_rng(0)
    x, y = rng.uniform(size=6), rng.uniform(size=6)
    frob = np.linalg.norm(_adjacency(x, 4) - _adjacency(y, 4))
    assert np.isclose(frob, np.sqrt(2) * np.linalg.norm(x - y))


def test_amplitude_padding():
    s = normalize_amplitudes(np.asarray([1.0, 2.0, 3.0]))
    assert len(s) == 4
    assert np.isclose(np.linalg.norm(s), 1.0)
    assert s[3] == 0.0


def test_ideal_pair_nearest_overlap():
    t = np.asarray([1.0, 0.0])
    sad = np.asarray([0.9, 0.1])
    happy = np.asarray([0.1, 0.9])
    assert ideal_pair_prediction(t, sad, happy) == 0
