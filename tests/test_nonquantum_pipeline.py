"""pipeline classica"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Code.dataset_handle import FaceSample  # noqa: E402
from Code.graphs_handle import (  # noqa: E402
    GraphConfiguration,
    feature_vector,
    rank_features_variance,
    select_half_mouth_indices,
    upper_triangle_pair_indices,
)


def make_sample(idx, shift):
    face = np.stack([np.linspace(0, 47, 68), np.linspace(5, 42, 68) + shift], axis=1)
    mouth = face[48:68].copy()
    return FaceSample(idx, 3 if idx % 2 else 4, face, mouth, np.zeros((48, 48), dtype=np.uint8), "dlib")


def test_variance_ranking_and_feature_vector():
    train = [make_sample(i, 0.1 * i) for i in range(1, 7)]
    half = select_half_mouth_indices(train)
    config = GraphConfiguration("mouth", "complete")
    i, j = upper_triangle_pair_indices(20)
    rank = rank_features_variance(train, config, half, i, j)
    assert len(rank) == 190
    x = feature_vector(train[0], config, half, i, j, rank[:32])
    assert x.shape == (32,)
    assert np.all(x >= 0)
