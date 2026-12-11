from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import time
import zlib
from typing import Any

import numpy as np

from .constants import (
    CLASS_MODES,
    DEFAULT_BASIS_GATES,
    DEFAULT_FIDELITY_TOL,
    DEFAULT_MIN_PRESENCE,
    DEFAULT_N_PAIRS,
    DEFAULT_N_TEST,
    DEFAULT_UNKNOWN_EPS,
    DEFAULT_VERTEX_COUNTS,
    DEFAULT_VERTEX_SUBSETS,
    EMOTION_IDS,
    ENCODERS,
    EXPERIMENTS,
    FEATURE_SELECTORS,
    IMPLEMENTED_ENCODERS,
    LANDMARK_BACKENDS,
    LOGGER,
    MAX_DATA_QUBITS,
    PERIMETER_EXCLUSIONS,
    PREPROCESS_MODES,
    SCALE_MODES,
    SHOTS,
)
from .dataset_handle import (
    FaceSample,
    binary_target,
    filter_for_classification,
    load_csv_samples,
    save_landmark_previews,
    split_binary_pool,
)
from .graphs_handle import (
    FeaturePreprocessor,
    GraphConfiguration,
    interocular_distance,
    feature_vector,
    graph_vector_from_points,
    random_mouth_vertex_subsets,
    perimeter_edge_mask,
    rank_features_fisher,
    rank_features_presence_variance,
    rank_features_variance,
    region_points,
    select_configurations,
    select_half_mouth_indices,
    upper_triangle_pair_indices,
)
from .quantum import (
    benchmark_prepared_state,
    canonical_encoder_name,
    ideal_pair_prediction,
    ideal_prediction_from_states,
    is_known_encoder,
    normalize_amplitudes,
    simulate_superposition,
    require_qiskit,
    simulate_mengoni_pair_prepared,
)
from .sugar import majority_vote, parse_int_list, setup_logging, write_csv


def _accuracy(pred: list[int | None], target: list[int]) -> float:
    if not target:
        return float("nan")
    return sum(p == y for p, y in zip(pred, target)) / len(target)


def _balanced_accuracy(pred: list[int | None], target: list[int]) -> float:
    recalls = []
    for c in (0, 1):
        ids = [i for i, y in enumerate(target) if y == c]
        if ids:
            recalls.append(sum(pred[i] == c for i in ids) / len(ids))
    return float(np.mean(recalls)) if recalls else float("nan")


def _nearest_raw(test: np.ndarray, neg: np.ndarray, pos: np.ndarray, eps: float) -> int | None:
    d0 = float(np.linalg.norm(test - neg))
    d1 = float(np.linalg.norm(test - pos))
    if abs(d0 - d1) < eps:
        return None
    return int(d1 < d0)


# tolleranza per i pareggi su vettori normalizzati
NORMALIZED_TIE_TOL = 1e-12


def _config_seed(base: int, descriptor: dict[str, Any], encoder: str) -> int:
    """seed degli shot diverso per ogni configurazione"""
    key = "|".join(str(descriptor.get(k, "")) for k in (
        "region", "topology", "nqubits", "n_vertices", "subset", "preprocess", "scale", "selector", "exclude_perimeter"
    )) + "|" + encoder
    return (int(base) + zlib.crc32(key.encode("utf-8"))) % (2**31 - 1)


def _nearest_normalized(test: np.ndarray, neg: np.ndarray, pos: np.ndarray, eps: float = NORMALIZED_TIE_TOL) -> int | None:
    t, n, p = normalize_amplitudes(test), normalize_amplitudes(neg), normalize_amplitudes(pos)
    d0 = float(np.linalg.norm(t - n))
    d1 = float(np.linalg.norm(t - p))
    if abs(d0 - d1) < eps:
        return None
    return int(d1 < d0)


def _is_encodable(v: np.ndarray) -> bool:
    """un vettore nullo"""
    return bool(np.linalg.norm(v) > 1e-14)


def _overlap_margin(test: np.ndarray, neg: np.ndarray, pos: np.ndarray) -> float:
    t, n, p = normalize_amplitudes(test), normalize_amplitudes(neg), normalize_amplitudes(pos)
    return abs(float(np.dot(t, p)) - float(np.dot(t, n)))


def resolve_nqubits(option: str) -> list[int]:
    if option == "all":
        return list(range(1, MAX_DATA_QUBITS + 1))
    if option == "max":
        return [MAX_DATA_QUBITS]
    if "-" in option:
        a, b = map(int, option.split("-", 1))
        if not 1 <= a <= b <= MAX_DATA_QUBITS:
            raise ValueError(f"Intervallo qubit fuori 1..{MAX_DATA_QUBITS}")
        return list(range(a, b + 1))
    q = int(option)
    if not 1 <= q <= MAX_DATA_QUBITS:
        raise ValueError(f"nqubits fuori 1..{MAX_DATA_QUBITS}")
    return [q]


def _evaluate_vectors(
    *,
    experiment: str,
    run: int,
    descriptor: dict[str, Any],
    encoder: str,
    vectors: dict[int, np.ndarray],
    raw_vectors: dict[int, np.ndarray],
    full_vectors: dict[int, np.ndarray] | None,
    tests: list[FaceSample],
    pairs: list[tuple[FaceSample, FaceSample]],
    class_mode: str,
    positive_emotions: frozenset[int],
    simulator: Any,
    shots: int,
    seed: int,
    unknown_eps: float,
    optimization_level: int,
    basis_gates: tuple[str, ...],
    coupling: str,
    fidelity_tol: float,
    superposition: bool = False,
    sampler: str = "aer",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """valuta un encoder su test e coppie di riferimento"""
    unique = {s.source_id: s for s in tests}
    for n, p in pairs:
        unique[n.source_id] = n
        unique[p.source_id] = p

    prepared = {}
    bench_rows = []
    for k, (sid, sample) in enumerate(sorted(unique.items())):
        if not _is_encodable(vectors[sid]):
            continue
        prep, bench = benchmark_prepared_state(
            vectors[sid], encoder,
            basis_gates=basis_gates, coupling=coupling,
            optimization_level=optimization_level,
            seed_transpiler=seed, fidelity_tol=fidelity_tol,
        )
        prepared[sid] = prep
        bench_rows.append({"experiment": experiment, "run": run, **descriptor, "sample_id": sid, **bench.as_dict()})

    protocols = ["SingleFace", "WholeSet"] + (["Superposition"] if superposition else [])
    metrics = {p: {k: [] for k in ("target", "raw", "raw_full", "norm", "exact", "qasm")} for p in protocols}
    sup_accept: list[float] = []
    details = []
    depth, cx, margins, accepted = [], [], [], []

    shot_seed = _config_seed(seed, descriptor, encoder)
    invalid_items = 0
    total_qasm = len(tests) * len(pairs)
    completed_qasm = 0
    for ti, test in enumerate(tests):
        target = binary_target(test, class_mode, positive_emotions)
        votes = {k: [] for k in ("raw", "raw_full", "norm", "exact", "qasm")}
        for pi, (neg, pos) in enumerate(pairs):
            tv, nv, pv = vectors[test.source_id], vectors[neg.source_id], vectors[pos.source_id]
            # baseline classica di Mengoni: Frobenius sui pesi non preprocessati
            raw = _nearest_raw(raw_vectors[test.source_id], raw_vectors[neg.source_id], raw_vectors[pos.source_id], unknown_eps)
            # controparte classica esatta del circuito
            encodable = all(sid in prepared for sid in (test.source_id, neg.source_id, pos.source_id))
            norm = _nearest_normalized(tv, nv, pv) if encodable else None
            exact = (
                ideal_prediction_from_states(prepared[test.source_id], prepared[neg.source_id], prepared[pos.source_id])
                if encodable else None
            )
            raw_full = None
            if full_vectors is not None:
                raw_full = _nearest_raw(full_vectors[test.source_id], full_vectors[neg.source_id], full_vectors[pos.source_id], unknown_eps)
            qseed = (shot_seed + 1_000_003 * (ti + 1) + 97 * (pi + 1)) % (2**31 - 1)
            completed_qasm += 1
            if not encodable:
                # item non codificabile: conta come "unknown"
                invalid_items += 1
                for key, value in {"raw": raw, "raw_full": raw_full, "norm": None, "exact": None, "qasm": None}.items():
                    votes[key].append(value)
                    metrics["SingleFace"][key].append(value)
                metrics["SingleFace"]["target"].append(target)
                continue
            qd = simulate_mengoni_pair_prepared(
                prepared[test.source_id], prepared[neg.source_id], prepared[pos.source_id],
                simulator=simulator, shots=shots, seed=qseed,
                optimization_level=optimization_level, basis_gates=basis_gates, coupling=coupling,
                sampler=sampler,
            )
            if completed_qasm == 1 or completed_qasm % 25 == 0 or completed_qasm == total_qasm:
                LOGGER.info(
                    "[QASM] %d/%d circuiti | test %d/%d | pair %d/%d",
                    completed_qasm, total_qasm, ti + 1, len(tests), pi + 1, len(pairs),
                )
            vals = {"raw": raw, "raw_full": raw_full, "norm": norm, "exact": exact, "qasm": qd.prediction}
            for key, value in vals.items():
                votes[key].append(value)
            for key in metrics["SingleFace"]:
                metrics["SingleFace"][key].append(target if key == "target" else vals[key])
            m = _overlap_margin(tv, nv, pv)
            margins.append(m)
            depth.append(qd.depth)
            cx.append(qd.cx_count)
            accepted.append(qd.accepted_shots)
            details.append({
                "experiment": experiment, "run": run, **descriptor, "encoder": encoder,
                "test_id": test.source_id, "target": target, "pair": pi + 1,
                "negative_id": neg.source_id, "positive_id": pos.source_id,
                "raw_selected_pred": raw, "raw_full_pred": raw_full,
                "normalized_pred": norm, "ideal_quantum_pred": exact,
                "qasm_pred": qd.prediction, "overlap_margin": round(m, 10),
                "accepted_shots": qd.accepted_shots, "qasm_depth": qd.depth,
                "qasm_cx": qd.cx_count,
            })
        metrics["WholeSet"]["target"].append(target)
        for key in ("raw", "raw_full", "norm", "exact", "qasm"):
            valid_votes = votes[key]
            metrics["WholeSet"][key].append(majority_vote(valid_votes) if any(v is not None for v in valid_votes) else None)

        if superposition:
            sp = metrics["Superposition"]
            sp["target"].append(target)
            # baseline classica: Eq
            rt = raw_vectors[test.source_id]
            d_sad = sum(float(np.linalg.norm(rt - raw_vectors[n.source_id])) for n, _ in pairs)
            d_hap = sum(float(np.linalg.norm(rt - raw_vectors[p.source_id])) for _, p in pairs)
            sp["raw"].append(None if abs(d_sad - d_hap) < unknown_eps else int(d_hap < d_sad))
            sp["raw_full"].append(None)
            refs = [
                (prepared[x.source_id], y)
                for n, p in pairs for x, y in ((n, 0), (p, 1))
                if x.source_id in prepared
            ]
            if test.source_id in prepared and refs:
                spred, sexact, pacc = simulate_superposition(
                    prepared[test.source_id], refs, simulator=simulator, shots=shots,
                    seed=(shot_seed + 7_919 * (ti + 1)) % (2**31 - 1), sampler=sampler,
                )
                sup_accept.append(pacc)
                sp["qasm"].append(spred)
                sp["exact"].append(sexact)
                sp["norm"].append(sexact)
            else:
                for key in ("qasm", "exact", "norm"):
                    sp[key].append(None)

    rows = []
    for protocol, m in metrics.items():
        target = m["target"]
        row = {
            "experiment": experiment, "run": run, **descriptor, "encoder": encoder,
            "protocol": protocol, "items": len(target), "shots": shots,
            "raw_selected_accuracy": round(_accuracy(m["raw"], target), 6),
            "raw_selected_bal_acc": round(_balanced_accuracy(m["raw"], target), 6),
            "normalized_accuracy": round(_accuracy(m["norm"], target), 6),
            "normalized_bal_acc": round(_balanced_accuracy(m["norm"], target), 6),
            "ideal_quantum_accuracy": round(_accuracy(m["exact"], target), 6),
            "ideal_quantum_bal_acc": round(_balanced_accuracy(m["exact"], target), 6),
            "qasm_accuracy": round(_accuracy(m["qasm"], target), 6),
            "qasm_bal_acc": round(_balanced_accuracy(m["qasm"], target), 6),
            "qasm_vs_exact_disagreement": round(sum(a != b for a, b in zip(m["qasm"], m["exact"])) / max(1, len(target)), 6),
            "overlap_margin_mean": round(float(np.mean(margins)), 10) if margins else float("nan"),
            "overlap_margin_min": round(float(np.min(margins)), 10) if margins else float("nan"),
            "qasm_depth_mean": round(float(np.mean(depth)), 3) if depth else float("nan"),
            "qasm_cx_mean": round(float(np.mean(cx)), 3) if cx else float("nan"),
            "accepted_shots_mean": round(float(np.mean(accepted)), 3) if accepted else float("nan"),
            "invalid_pair_items": invalid_items,
        }
        if protocol == "Superposition":
            row["accepted_probability_mean"] = round(float(np.mean(sup_accept)), 6) if sup_accept else float("nan")
            row["qasm_depth_mean"] = float("nan")
            row["qasm_cx_mean"] = float("nan")
        if full_vectors is not None:
            row["raw_full_accuracy"] = round(_accuracy(m["raw_full"], target), 6)
            row["raw_full_bal_acc"] = round(_balanced_accuracy(m["raw_full"], target), 6)
        rows.append(row)
    return rows, details, bench_rows


def _summarise(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    identity = [
        "experiment", "backend", "class_mode", "preprocess", "scale", "selector", "min_presence",
        "exclude_perimeter",
        "region", "topology",
        "nqubits", "features", "n_vertices", "encoder", "protocol", "shots",
    ]
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(k, "") for k in identity)
        groups[key].append(row)
    out = []
    metric_fields = [k for k in rows[0] if k.endswith("accuracy") or k.endswith("bal_acc") or k in (
        "qasm_vs_exact_disagreement", "overlap_margin_mean", "qasm_depth_mean", "qasm_cx_mean"
    )]
    for key, items in groups.items():
        rec = {k: v for k, v in zip(identity, key)}
        rec["runs_or_subsets"] = len(items)
        for field in metric_fields:
            vals = [float(x[field]) for x in items if field in x and x[field] is not None]
            if vals:
                rec[field + "_mean"] = round(float(np.mean(vals)), 6)
                rec[field + "_min"] = round(float(np.min(vals)), 6)
                rec[field + "_max"] = round(float(np.max(vals)), 6)
        out.append(rec)
    return out


COMPARISON_METRICS = (
    "qasm_accuracy", "ideal_quantum_accuracy", "normalized_accuracy", "raw_selected_accuracy",
)


def _encoding_comparison(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """confronto affiancato encoding di Mengoni"""
    if not summary:
        return []
    identity = [k for k in (
        "experiment", "backend", "class_mode", "scale", "selector", "min_presence", "exclude_perimeter",
        "region", "topology", "nqubits", "features", "n_vertices", "encoder", "protocol",
    ) if k in summary[0]]
    groups: dict[tuple, dict[str, Any]] = {}
    modes: list[str] = []
    for row in summary:
        key = tuple(row.get(k, "") for k in identity)
        rec = groups.setdefault(key, {k: v for k, v in zip(identity, key)})
        mode = str(row.get("preprocess", ""))
        if mode not in modes:
            modes.append(mode)
        rec["runs_or_subsets"] = row.get("runs_or_subsets", "")
        for m in COMPARISON_METRICS:
            if m + "_mean" in row:
                rec[f"{m}__{mode}"] = row[m + "_mean"]
    out = []
    for rec in groups.values():
        for mode in modes:
            if mode == "none":
                continue
            for m in COMPARISON_METRICS:
                a, b = rec.get(f"{m}__none"), rec.get(f"{m}__{mode}")
                if a not in (None, "") and b not in (None, ""):
                    rec[f"delta_{m}__{mode}_vs_mengoni"] = round(float(b) - float(a), 6)
        out.append(rec)
    return out


def _write_outputs(output_dir: Path, rows, details, bench, save_details: bool) -> None:
    write_csv(output_dir / "results.csv", rows)
    summary = _summarise(rows)
    write_csv(output_dir / "summary.csv", summary)
    write_csv(output_dir / "stateprep_benchmarks.csv", bench)
    if len({r.get("preprocess") for r in rows}) > 1:
        write_csv(output_dir / "confronto_encoding.csv", _encoding_comparison(summary))
    if save_details:
        write_csv(output_dir / "pair_details.csv", details)


def _use_superposition(args: argparse.Namespace, encoder: str) -> bool:
    """protocollo Superposition: di default attivo per gli encoder QRAM"""
    if args.superposition == "off":
        return False
    if args.superposition == "on":
        return True
    return encoder.startswith("qram-")


def _parse_positive(text: str) -> frozenset[int]:
    vals = frozenset(int(x.strip()) for x in text.split(",") if x.strip())
    if not vals or not vals.issubset(EMOTION_IDS) or vals == frozenset(EMOTION_IDS):
        raise ValueError("--positive-emotions deve essere un sottoinsieme proprio non vuoto di 0..7")
    return vals


def run(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    setup_logging(output_dir, args.verbose)
    positive = _parse_positive(args.positive_emotions)
    encoders = tuple(dict.fromkeys(canonical_encoder_name(x) for x in args.encoders.split(",") if x.strip()))
    if not encoders or any(not is_known_encoder(e) for e in encoders):
        raise ValueError(
            f"Encoder ammessi: {IMPLEMENTED_ENCODERS} oppure qram-b<k>, qram-qrom-b<k>, qram-bb-b<k>"
        )

    samples, detection = load_csv_samples(
        Path(args.csv), backend=args.landmark_backend,
        dlib_model=Path(args.dlib_model) if args.dlib_model else None,
        mediapipe_model=Path(args.mediapipe_model) if args.mediapipe_model else None,
        target_size=args.landmark_target_size,
        detector_upsamples=args.dlib_detector_upsamples,
        fallback_full_frame=args.dlib_fallback_full_frame,
        max_images=args.max_images,
    )
    write_csv(output_dir / "landmark_detection.csv", detection.rows())
    save_landmark_previews(samples, output_dir / "landmark_previews", args.preview_per_class)
    LOGGER.info("Landmark validi %d/%d (%.1f%%)", detection.valid_rows, detection.total_rows, 100*detection.valid_rows/max(1,detection.total_rows))
    if args.landmarks_only:
        return 0

    preprocess_modes = tuple(dict.fromkeys(x.strip() for x in args.preprocess.split(",") if x.strip()))
    if not preprocess_modes or any(m not in PREPROCESS_MODES for m in preprocess_modes):
        raise ValueError(f"--preprocess: valori ammessi {PREPROCESS_MODES}, separati da virgola")

    samples = filter_for_classification(samples, class_mode=args.class_mode, positive_emotions=positive)
    deps = require_qiskit()
    simulator = deps.AerSimulator(method="automatic")
    basis = tuple(x.strip() for x in args.basis_gates.split(",") if x.strip())
    all_rows, all_details, all_bench = [], [], []
    t0 = time.perf_counter()

    for run_idx in range(1, args.runs + 1):
        seed = args.seed + 100_003 * run_idx
        train, tests, pairs = split_binary_pool(
            samples, class_mode=args.class_mode, positive_emotions=positive,
            n_test=args.n_test, n_pairs=args.n_pairs, seed=seed,
        )

        if args.experiment == "mengoni-like":
            if args.class_mode != "happy-sad-only":
                raise ValueError("mengoni-like richiede --class-mode happy-sad-only")
            if any(len(s.mouth_points) < 20 for s in samples):
                raise ValueError("mengoni-like richiede almeno 20 landmark della bocca")
            for n in parse_int_list(args.vertex_counts):
                if not 4 <= n <= 20:
                    raise ValueError("Mengoni-like: vertex-counts in 4..20")
                subsets = random_mouth_vertex_subsets(20, n, args.subsets, seed + 1009*n)
                for subset_idx, ids in enumerate(subsets, start=1):
                    for topology in (("complete", "meshed") if args.topology == "all" else (args.topology,)):
                        unique = {s.source_id: s for s in tests}
                        for neg, pos in pairs:
                            unique[neg.source_id] = neg; unique[pos.source_id] = pos

                        def _vec(s: FaceSample) -> np.ndarray:
                            v = graph_vector_from_points(s.mouth_points[ids], topology)
                            return v / interocular_distance(s) if args.scale == "interocular" else v

                        raw_vectors = {sid: _vec(s) for sid, s in unique.items()}
                        train_matrix = np.stack([_vec(s) for s in train])
                        for mode in preprocess_modes:
                          prep = FeaturePreprocessor(mode).fit(train_matrix)
                          vectors = {sid: prep.transform(v) for sid, v in raw_vectors.items()}
                          n_feat = len(next(iter(vectors.values())))
                          descriptor = {
                            "backend": args.landmark_backend, "class_mode": args.class_mode,
                            "preprocess": mode, "scale": args.scale,
                            "region": "mouth", "topology": topology,
                            "nqubits": max(1, int(np.ceil(np.log2(n_feat)))),
                            "features": n_feat, "n_vertices": n,
                            "subset": subset_idx, "vertex_ids": " ".join(map(str, ids.tolist())),
                          }
                          for enc in encoders:
                            rows, details, bench = _evaluate_vectors(
                                experiment="mengoni-like", run=run_idx, descriptor=descriptor,
                                encoder=enc, vectors=vectors, raw_vectors=raw_vectors, full_vectors=None,
                                tests=tests, pairs=pairs,
                                class_mode=args.class_mode, positive_emotions=positive, simulator=simulator,
                                shots=args.shots, seed=seed, unknown_eps=args.unknown_eps,
                                optimization_level=args.optimization_level, basis_gates=basis,
                                coupling=args.coupling, fidelity_tol=args.fidelity_tol,
                                superposition=_use_superposition(args, enc), sampler=args.sampler,
                            )
                            all_rows.extend(rows); all_details.extend(details); all_bench.extend(bench)
                            _write_outputs(output_dir, all_rows, all_details, all_bench, args.save_pair_details)
        else:
            half = select_half_mouth_indices(train, args.half_side)
            configs = select_configurations(args.region, args.topology)
            qubits = resolve_nqubits(args.nqubits)
            for config in configs:
                n_points = len(region_points(train[0], config.region, half))
                pair_i, pair_j = upper_triangle_pair_indices(n_points)
                presence = None
                if args.feature_selector == "presence-variance":
                    ranking, presence, _ = rank_features_presence_variance(
                        train, config, half, pair_i, pair_j,
                        scale=args.scale, min_presence=args.min_presence,
                    )
                elif args.feature_selector in ("fisher", "presence-fisher"):
                    train_y = np.array([binary_target(s, args.class_mode, positive) for s in train])
                    ranking, presence, _ = rank_features_fisher(
                        train, train_y, config, half, pair_i, pair_j, scale=args.scale,
                        min_presence=args.min_presence if args.feature_selector == "presence-fisher" else None,
                    )
                else:
                    ranking = rank_features_variance(train, config, half, pair_i, pair_j, scale=args.scale)
                if args.exclude_perimeter != "none":
                    excluded = perimeter_edge_mask(train, config, half, pair_i, pair_j, args.exclude_perimeter)
                    # gli archi esclusi restano in coda: usati solo se non ne restano abbastanza
                    ranking = np.concatenate([ranking[~excluded[ranking]], ranking[excluded[ranking]]])
                for q in qubits:
                    if q > 1 and (1 << (q - 1)) >= len(ranking):
                        LOGGER.info(
                            "Skip %s q=%d: solo %d archi disponibili (bastano %d qubit)",
                            config.key, q, len(ranking), int(np.ceil(np.log2(len(ranking)))),
                        )
                        continue
                    selected = ranking[:min(1 << q, len(ranking))]
                    unique = {s.source_id: s for s in tests}
                    for neg, pos in pairs:
                        unique[neg.source_id] = neg; unique[pos.source_id] = pos
                    raw_vectors = {
                        sid: feature_vector(s, config, half, pair_i, pair_j, selected, scale=args.scale)
                        for sid, s in unique.items()
                    }
                    # fit del preprocessing solo sul training
                    train_matrix = np.stack([
                        feature_vector(s, config, half, pair_i, pair_j, selected, scale=args.scale)
                        for s in train
                    ])
                    full_vectors = None
                    if args.full_frobenius:
                        full_vectors = {sid: feature_vector(s, config, half, pair_i, pair_j, None, scale=args.scale) for sid, s in unique.items()}
                    for mode in preprocess_modes:
                      prep = FeaturePreprocessor(mode).fit(train_matrix)
                      vectors = {sid: prep.transform(v) for sid, v in raw_vectors.items()}
                      descriptor = {
                        "backend": args.landmark_backend, "class_mode": args.class_mode,
                        "preprocess": mode, "scale": args.scale,
                        "selector": args.feature_selector,
                        "exclude_perimeter": args.exclude_perimeter,
                        "min_presence": args.min_presence if args.feature_selector.startswith("presence") else "",
                        "selected_presence_mean": (
                            round(float(np.mean(presence[selected])), 4) if presence is not None else ""
                        ),
                        "region": config.region, "topology": config.topology,
                        "nqubits": q, "features": len(selected), "n_vertices": n_points,
                        "subset": "", "vertex_ids": "",
                      }
                      for enc in encoders:
                        rows, details, bench = _evaluate_vectors(
                            experiment="extended", run=run_idx, descriptor=descriptor,
                            encoder=enc, vectors=vectors, raw_vectors=raw_vectors, full_vectors=full_vectors,
                            tests=tests, pairs=pairs, class_mode=args.class_mode,
                            positive_emotions=positive, simulator=simulator, shots=args.shots,
                            seed=seed, unknown_eps=args.unknown_eps,
                            optimization_level=args.optimization_level, basis_gates=basis,
                            coupling=args.coupling, fidelity_tol=args.fidelity_tol,
                            superposition=_use_superposition(args, enc), sampler=args.sampler,
                        )
                        all_rows.extend(rows); all_details.extend(details); all_bench.extend(bench)
                        _write_outputs(output_dir, all_rows, all_details, all_bench, args.save_pair_details)

    LOGGER.info("Completato in %.1f s", time.perf_counter() - t0)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Interference classifier inspired by Mengoni: dlib/MediaPipe + extended or Mengoni-like experiments")
    p.add_argument("--csv", default="ckextended.csv")
    p.add_argument("--experiment", choices=EXPERIMENTS, default="extended")
    p.add_argument("--landmark-backend", choices=LANDMARK_BACKENDS, default="dlib")
    p.add_argument("--dlib-model", default="shape_predictor_68_face_landmarks.dat")
    p.add_argument("--mediapipe-model", default="face_landmarker_v2_with_blendshapes.task")
    p.add_argument("--landmark-target-size", type=int, default=192, help="Upsampling only for detector stability; it does not add image information")
    p.add_argument("--dlib-detector-upsamples", type=int, default=1)
    p.add_argument("--dlib-fallback-full-frame", action="store_true", help="Diagnostic only: force predictor on full crop if HOG detector fails")
    p.add_argument("--preview-per-class", type=int, default=0)
    p.add_argument("--landmarks-only", action="store_true")
    p.add_argument("--max-images", type=int, default=None, help="Quick smoke tests only")

    p.add_argument("--class-mode", choices=CLASS_MODES, default="happy-sad-only")
    p.add_argument("--positive-emotions", default="3,5", help="Used only by macro-binary; CSV IDs, default Happy+Surprise")
    p.add_argument("--n-test", type=int, default=DEFAULT_N_TEST)
    p.add_argument("--n-pairs", type=int, default=DEFAULT_N_PAIRS)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--region", choices=("all", "face", "mouth", "half-mouth"), default="all")
    p.add_argument("--topology", choices=("all", "complete", "meshed"), default="all")
    p.add_argument("--nqubits", default="all", help="extended: 1..8, range 3-5, all, max")
    p.add_argument(
        "--feature-selector", choices=FEATURE_SELECTORS, default="variance",
        help="variance: archi piu' varianti; presence-variance: prima gli archi presenti (!=0) in almeno "
             "--min-presence dei grafi di training, ordinati per varianza (utile nel meshed)",
    )
    p.add_argument("--exclude-perimeter", choices=PERIMETER_EXCLUSIONS, default="none",
                   help="Esclude gli archi sul perimetro (inviluppo convesso della forma media del training)")
    p.add_argument("--min-presence", type=float, default=DEFAULT_MIN_PRESENCE,
                   help="Soglia di presenza per presence-variance (frazione dei grafi di training)")
    p.add_argument("--half-side", choices=("left", "right"), default="left")
    p.add_argument(
        "--preprocess", default="center",
        help="Uno o piu' (separati da virgola, es. none,center: stessi split e coppie, piu' "
             "confronto_encoding.csv). none = encoding originale di Mengoni; "
             "center = sottrae la media del training; standardize = media e dev. std. del training",
    )
    p.add_argument(
        "--scale", choices=SCALE_MODES, default="none",
        help="interocular: divide ogni distanza per la distanza tra i centri degli occhi del campione",
    )
    p.add_argument("--full-frobenius", action="store_true", help="Also compute old full-graph Frobenius; direct fair baseline is selected-feature Frobenius")

    p.add_argument("--vertex-counts", default=",".join(map(str, DEFAULT_VERTEX_COUNTS)))
    p.add_argument("--subsets", type=int, default=DEFAULT_VERTEX_SUBSETS)

    p.add_argument("--encoders", default="grover-rudolph", help="Senza QRAM: grover-rudolph, paper-shende, qiskit-isometry. Con QRAM: qram-ideal "
             "(precisione infinita), qram-b<k> (angoli a k bit, simulazione di stato), "
             "qram-qrom-b<k> / qram-bb-b<k> (circuito QRAM esplicito: lookup table o bucket-brigade)")
    p.add_argument(
        "--superposition", choices=("auto", "on", "off"), default="auto",
        help="Protocollo Superposition (tutti i riferimenti in un circuito via QRAM). auto = solo encoder qram-*",
    )
    p.add_argument("--shots", type=int, default=SHOTS)
    p.add_argument(
        "--sampler", choices=("aer", "exact"), default="aer",
        help="Solo encoder qram-ideal/qram-b<k>: 'exact' campiona gli shot dalle probabilita' di Born "
             "del circuito ideale (identico in distribuzione ad Aer, ~100x piu' veloce)",
    )
    p.add_argument("--unknown-eps", type=float, default=DEFAULT_UNKNOWN_EPS)
    p.add_argument("--optimization-level", type=int, choices=(0,1,2,3), default=0)
    p.add_argument("--basis-gates", default=",".join(DEFAULT_BASIS_GATES))
    p.add_argument("--coupling", choices=("abstract", "all-to-all", "line"), default="abstract")
    p.add_argument("--fidelity-tol", type=float, default=DEFAULT_FIDELITY_TOL)
    p.add_argument("--save-pair-details", action="store_true")
    p.add_argument("--output-dir", default="risultati_tesi")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.n_test < 2 or args.n_pairs < 1 or args.runs < 1 or args.shots < 1 or args.subsets < 1:
        raise SystemExit("n-test>=2, n-pairs>=1, runs>=1, shots>=1, subsets>=1")
    try:
        return run(args)
    except (ValueError, RuntimeError, FileNotFoundError, NotImplementedError) as exc:
        LOGGER.error("Esecuzione interrotta: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
