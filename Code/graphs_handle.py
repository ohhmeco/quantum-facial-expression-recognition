from __future__ import annotations

from dataclasses import dataclass
import itertools
from math import comb

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError

from .constants import DLIB_MOUTH_COUNT, PERIMETER_EXCLUSIONS, PREPROCESS_MODES, REGIONS, SCALE_MODES, TOPOLOGIES, LOGGER
from .dataset_handle import FaceSample


@dataclass(frozen=True)
class GraphConfiguration:
    region: str
    topology: str

    @property
    def key(self) -> str:
        return f"{self.region}-{self.topology}"


def select_configurations(region: str, topology: str) -> list[GraphConfiguration]:
    regions = REGIONS if region == "all" else (region,)
    topologies = TOPOLOGIES if topology == "all" else (topology,)
    if any(r not in REGIONS for r in regions):
        raise ValueError(f"Regioni ammesse: {REGIONS} oppure all")
    if any(t not in TOPOLOGIES for t in topologies):
        raise ValueError(f"Topologie ammesse: {TOPOLOGIES} oppure all")
    return [GraphConfiguration(r, t) for r in regions for t in topologies]


def select_half_mouth_indices(training: list[FaceSample], side: str = "left") -> np.ndarray:
    normalized_x = []
    for item in training:
        xy = item.mouth_points
        xlow, xhigh = float(np.min(xy[:, 0])), float(np.max(xy[:, 0]))
        if xhigh - xlow <= 1e-12:
            continue
        normalized_x.append((xy[:, 0] - (xlow + xhigh) / 2.0) / (xhigh - xlow))
    if not normalized_x:
        raise ValueError("Impossibile stimare l'asse della bocca")
    x_mean = np.mean(normalized_x, axis=0)
    chosen = np.flatnonzero(x_mean <= 0 if side == "left" else x_mean > 0)
    if len(chosen) < 3:
        raise ValueError("Meno di 3 landmark nella mezza bocca")
    LOGGER.info("Half-mouth %s: %d/%d landmark", side, len(chosen), len(x_mean))
    return chosen.astype(np.int32)


def region_points(sample: FaceSample, region: str, half_indices: np.ndarray) -> np.ndarray:
    if region == "face":
        return sample.face_points
    if region == "mouth":
        return sample.mouth_points
    if region == "half-mouth":
        return sample.mouth_points[half_indices]
    raise ValueError(region)


def upper_triangle_pair_indices(n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n_vertices, k=1)


def pair_to_flat_index(i: np.ndarray, j: np.ndarray, n: int) -> np.ndarray:
    return i * (2 * n - i - 1) // 2 + (j - i - 1)


def _triangulation_edges(sample: FaceSample, region: str, half_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    key = (region, tuple(half_indices.tolist()) if region == "half-mouth" else ())
    if key in sample.edges_cache:
        return sample.edges_cache[key]
    points = region_points(sample, region, half_indices)
    try:
        triangles = Delaunay(points).simplices
    except QhullError as exc:
        raise ValueError(f"Delaunay fallita per sample {sample.source_id}, {region}: {exc}") from exc
    edges = np.vstack((triangles[:, (0, 1)], triangles[:, (1, 2)], triangles[:, (0, 2)]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    i, j = edges[:, 0], edges[:, 1]
    flat = pair_to_flat_index(i, j, len(points))
    dist = np.linalg.norm(points[i] - points[j], axis=1)
    order = np.argsort(flat)
    result = flat[order].astype(np.int64), dist[order].astype(np.float64)
    sample.edges_cache[key] = result
    return result


def feature_vector(
    sample: FaceSample,
    config: GraphConfiguration,
    half_indices: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    selected: np.ndarray | None = None,
    scale: str = "none",
) -> np.ndarray:
    points = region_points(sample, config.region, half_indices)
    dim = len(pair_i)
    positions = np.arange(dim, dtype=np.int64) if selected is None else np.asarray(selected, dtype=np.int64)
    factor = scale_factor(sample, scale)
    if config.topology == "complete":
        return np.linalg.norm(points[pair_i[positions]] - points[pair_j[positions]], axis=1) / factor
    edge_idx, edge_dist = _triangulation_edges(sample, config.region, half_indices)
    result = np.zeros(len(positions), dtype=np.float64)
    search = np.searchsorted(edge_idx, positions)
    valid_pos = np.flatnonzero(search < len(edge_idx))
    if len(valid_pos):
        matched = valid_pos[edge_idx[search[valid_pos]] == positions[valid_pos]]
        result[matched] = edge_dist[search[matched]]
    return result / factor


def rank_features_variance(
    training: list[FaceSample],
    config: GraphConfiguration,
    half_indices: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    scale: str = "none",
) -> np.ndarray:
    """unsupervised feature ranking computed only on training samples"""
    dim = len(pair_i)
    sum_x = np.zeros(dim, dtype=np.float64)
    sum_sq = np.zeros(dim, dtype=np.float64)
    for k, sample in enumerate(training, start=1):
        x = feature_vector(sample, config, half_indices, pair_i, pair_j, scale=scale)
        sum_x += x
        sum_sq += x * x
        if k % 100 == 0 or k == len(training):
            LOGGER.info("[VAR] %s %d/%d", config.key, k, len(training))
    n = len(training)
    var = np.maximum(0.0, sum_sq / n - (sum_x / n) ** 2)
    return np.argsort(-var, kind="stable")


def rank_features_presence_variance(
    training: list[FaceSample],
    config: GraphConfiguration,
    half_indices: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    scale: str = "none",
    min_presence: float = 0.9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ranking "presenza + varianza", calcolato solo sul training"""
    if not 0.0 <= min_presence <= 1.0:
        raise ValueError("min_presence deve stare in [0, 1]")
    dim = len(pair_i)
    sum_x = np.zeros(dim, dtype=np.float64)
    sum_sq = np.zeros(dim, dtype=np.float64)
    present = np.zeros(dim, dtype=np.float64)
    for sample in training:
        x = feature_vector(sample, config, half_indices, pair_i, pair_j, scale=scale)
        sum_x += x
        sum_sq += x * x
        present += x > 0
    n = len(training)
    var = np.maximum(0.0, sum_sq / n - (sum_x / n) ** 2)
    presence = present / n
    idx = np.arange(dim)
    stable = idx[presence >= min_presence]
    stable = stable[np.argsort(-var[stable], kind="stable")]
    rest = idx[presence < min_presence]
    rest = rest[np.lexsort((-var[rest], -presence[rest]))]
    LOGGER.info(
        "[PRESENZA] %s: %d/%d archi con presenza >= %.2f",
        config.key, len(stable), dim, min_presence,
    )
    return np.concatenate([stable, rest]).astype(np.int64), presence, var


def random_mouth_vertex_subsets(mouth_count: int, n_vertices: int, n_subsets: int, seed: int) -> list[np.ndarray]:
    if not 2 <= n_vertices <= mouth_count:
        raise ValueError(f"n_vertices deve essere in 2..{mouth_count}")
    total = comb(mouth_count, n_vertices)
    target = min(n_subsets, total)
    if n_vertices == mouth_count:
        return [np.arange(mouth_count, dtype=np.int32)]
    rng = np.random.default_rng(seed)
    chosen: set[tuple[int, ...]] = set()
    while len(chosen) < target:
        chosen.add(tuple(sorted(rng.choice(mouth_count, size=n_vertices, replace=False).tolist())))
    return [np.asarray(v, dtype=np.int32) for v in sorted(chosen)]


def graph_vector_from_points(points: np.ndarray, topology: str) -> np.ndarray:
    """mengoni-style upper-triangle vector for a chosen point subset"""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        raise ValueError("Servono almeno due punti")
    i, j = np.triu_indices(n, k=1)
    if topology == "complete":
        return np.linalg.norm(pts[i] - pts[j], axis=1)
    if topology != "meshed":
        raise ValueError(topology)
    out = np.zeros(len(i), dtype=np.float64)
    if n == 2:
        out[0] = np.linalg.norm(pts[0] - pts[1])
        return out
    try:
        triangles = Delaunay(pts).simplices
    except QhullError as exc:
        raise ValueError(f"Delaunay fallita: {exc}") from exc
    edges: set[tuple[int, int]] = set()
    for tri in triangles:
        for a, b in itertools.combinations(map(int, tri), 2):
            edges.add((min(a, b), max(a, b)))
    lookup = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(i, j))}
    for a, b in edges:
        out[lookup[(a, b)]] = np.linalg.norm(pts[a] - pts[b])
    return out


# normalizzazione di scala e preprocessing delle feature (pesi degli archi)

def interocular_distance(sample: FaceSample) -> float:
    """distanza tra i centri degli occhi, invariante rispetto all'espressione"""
    pts = sample.face_points
    if sample.backend == "dlib" and len(pts) >= 68:
        left, right = pts[36:42].mean(axis=0), pts[42:48].mean(axis=0)
    elif len(pts) >= 468:
        left, right = pts[[33, 133]].mean(axis=0), pts[[362, 263]].mean(axis=0)
    else:
        raise ValueError(f"Impossibile calcolare la distanza interoculare per sample {sample.source_id}")
    d = float(np.linalg.norm(left - right))
    if d <= 1e-9:
        raise ValueError(f"Distanza interoculare nulla per sample {sample.source_id}")
    return d


def scale_factor(sample: FaceSample, scale: str) -> float:
    if scale == "none":
        return 1.0
    if scale == "interocular":
        return interocular_distance(sample)
    raise ValueError(f"scale ammessi: {SCALE_MODES}")


@dataclass
class FeaturePreprocessor:
    """preprocessing dei vettori-grafo prima dell'amplitude encoding"""

    mode: str = "none"
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, train_vectors: np.ndarray) -> "FeaturePreprocessor":
        if self.mode not in PREPROCESS_MODES:
            raise ValueError(f"preprocess ammessi: {PREPROCESS_MODES}")
        x = np.asarray(train_vectors, dtype=np.float64)
        if x.ndim != 2 or len(x) < 2:
            raise ValueError("Servono almeno 2 vettori di training per il fit")
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0)
        # archi costanti
        self.std_ = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, vector: np.ndarray) -> np.ndarray:
        v = np.asarray(vector, dtype=np.float64)
        if self.mode == "none":
            return v.copy()
        if self.mean_ is None:
            raise RuntimeError("FeaturePreprocessor non fittato")
        v = v - self.mean_
        if self.mode == "standardize":
            v = v / self.std_
        return v

    @property
    def signed(self) -> bool:
        """true se il vettore preprocessato puo' avere componenti negative"""
        return self.mode != "none"


def perimeter_edge_mask(
    training: list[FaceSample],
    config: GraphConfiguration,
    half_indices: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    mode: str,
) -> np.ndarray:
    """maschera booleana (True = da escludere) sugli archi del perimetro"""
    if mode not in PERIMETER_EXCLUSIONS:
        raise ValueError(f"esclusioni ammesse: {PERIMETER_EXCLUSIONS}")
    mask = np.zeros(len(pair_i), dtype=bool)
    if mode == "none":
        return mask
    mean_shape = np.mean([region_points(s, config.region, half_indices) for s in training], axis=0)
    hull = ConvexHull(mean_shape)
    if mode == "hull-edges":
        hull_edges = {tuple(sorted(map(int, e))) for e in hull.simplices}
        for k, (a, b) in enumerate(zip(pair_i, pair_j)):
            mask[k] = (int(a), int(b)) in hull_edges
    else:
        on_hull = np.zeros(len(mean_shape), dtype=bool)
        on_hull[hull.vertices] = True
        mask = on_hull[pair_i] | on_hull[pair_j]
    LOGGER.info("[PERIMETRO] %s %s: esclusi %d/%d archi (%d punti sul perimetro)",
                config.key, mode, int(mask.sum()), len(mask), len(hull.vertices))
    return mask


def rank_features_fisher(
    training: list[FaceSample],
    targets: np.ndarray,
    config: GraphConfiguration,
    half_indices: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    scale: str = "none",
    min_presence: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """selezione supervisionata: Fisher score calcolato solo sul training"""
    y = np.asarray(targets, dtype=int)
    if len(y) != len(training) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Servono etichette binarie 0/1 per tutti i campioni di training")
    x = np.stack([feature_vector(s, config, half_indices, pair_i, pair_j, scale=scale) for s in training])
    x0, x1 = x[y == 0], x[y == 1]
    fisher = (x1.mean(axis=0) - x0.mean(axis=0)) ** 2 / (x1.var(axis=0) + x0.var(axis=0) + 1e-12)
    presence = (x > 0).mean(axis=0)
    idx = np.arange(x.shape[1])
    if min_presence is None:
        ranking = np.argsort(-fisher, kind="stable")
    else:
        stable = idx[presence >= min_presence]
        stable = stable[np.argsort(-fisher[stable], kind="stable")]
        rest = idx[presence < min_presence]
        rest = rest[np.lexsort((-fisher[rest], -presence[rest]))]
        ranking = np.concatenate([stable, rest])
    top = ranking[:4]
    LOGGER.info("[FISHER] %s: top archi %s score %s", config.key,
                [(int(pair_i[k]), int(pair_j[k])) for k in top], np.round(fisher[top], 3).tolist())
    return ranking.astype(np.int64), presence, fisher
