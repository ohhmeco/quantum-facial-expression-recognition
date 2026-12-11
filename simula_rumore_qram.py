"""rumore: loader senza QRAM"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from Code.dataset_handle import binary_target, filter_for_classification, load_csv_samples, split_binary_pool  # noqa: E402
from Code.graphs_handle import (  # noqa: E402
    FeaturePreprocessor, GraphConfiguration, feature_vector, rank_features_fisher, region_points,
    select_half_mouth_indices, upper_triangle_pair_indices,
)
from Code.qram import make_qram_pair_circuit  # noqa: E402
from Code.quantum import _interpret_pair_counts, make_mengoni_pair_circuit_from_prepared, prepare_state  # noqa: E402
from Code.sugar import majority_vote, write_csv  # noqa: E402


def main() -> int:
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loaders", default="gr,qrom,bb")
    p.add_argument("--region", default="face")
    p.add_argument("--nqubits", type=int, default=1)
    p.add_argument("--bits", type=int, default=6)
    p.add_argument("--p1", type=float, default=1e-4)
    p.add_argument("--p2", type=float, default=1e-3)
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--n-test", type=int, default=10)
    p.add_argument("--n-pairs", type=int, default=25)
    p.add_argument("--output-dir", default="rumore_qram")
    args = p.parse_args()

    noise = NoiseModel()
    if args.p1 > 0:
        noise.add_all_qubit_quantum_error(depolarizing_error(args.p1, 1), ["u"])
    if args.p2 > 0:
        noise.add_all_qubit_quantum_error(depolarizing_error(args.p2, 2), ["cx"])

    samples, _ = load_csv_samples(ROOT / "ckextended.csv", backend="dlib", dlib_model=ROOT / "shape_predictor_68_face_landmarks.dat")
    pos = frozenset({3, 5})
    samples = filter_for_classification(samples, class_mode="happy-sad-only", positive_emotions=pos)
    loaders = [x.strip() for x in args.loaders.split(",") if x.strip()]
    stats = {l: {"sf": 0, "sf_n": 0, "ws": 0, "ws_n": 0, "depth": [], "cx": [], "qubits": 0, "secs": 0.0} for l in loaders}
    rows = []
    for run in range(1, args.runs + 1):
        seed = 42 + 100_003 * run
        train, tests, pairs = split_binary_pool(samples, class_mode="happy-sad-only", positive_emotions=pos,
                                                n_test=args.n_test, n_pairs=args.n_pairs, seed=seed)
        half = select_half_mouth_indices(train, "left")
        cfg = GraphConfiguration(args.region, "complete")
        n_pts = len(region_points(train[0], args.region, half))
        pi, pj = upper_triangle_pair_indices(n_pts)
        y = np.array([binary_target(s, "happy-sad-only", pos) for s in train])
        selected = rank_features_fisher(train, y, cfg, half, pi, pj)[0][: 1 << args.nqubits]
        vec = lambda s: feature_vector(s, cfg, half, pi, pj, selected)  # noqa: E731
        prep = FeaturePreprocessor("center").fit(np.stack([vec(s) for s in train]))
        states = {}
        for s in list(tests) + [x for pr in pairs for x in pr]:
            states.setdefault(s.source_id, prepare_state(prep.transform(vec(s)), "grover-rudolph"))
        for loader in loaders:
            st = stats[loader]
            votes: dict[int, list] = {}
            truth: dict[int, int] = {}
            t0 = time.perf_counter()
            for t in tests:
                yt = binary_target(t, "happy-sad-only", pos)
                truth[t.source_id] = yt
                for ng, ps in pairs:
                    a, b, c = states[t.source_id], states[ng.source_id], states[ps.source_id]
                    if loader == "gr":
                        qc = make_mengoni_pair_circuit_from_prepared(a, b, c)
                    else:
                        qc = make_qram_pair_circuit(a.target_state, b.target_state, c.target_state,
                                                    bits=args.bits, query=loader)
                    tqc = transpile(qc, basis_gates=["cx", "u"], optimization_level=1, seed_transpiler=1)
                    method = "statevector" if tqc.num_qubits <= 16 else "matrix_product_state"
                    sim = AerSimulator(method=method, noise_model=noise)
                    counts = sim.run(tqc, shots=args.shots, seed_simulator=seed).result().get_counts()
                    pred = _interpret_pair_counts(counts)[0]
                    st["sf"] += pred == yt
                    st["sf_n"] += 1
                    st["depth"].append(tqc.depth())
                    st["cx"].append(tqc.count_ops().get("cx", 0))
                    st["qubits"] = tqc.num_qubits
                    votes.setdefault(t.source_id, []).append(pred)
            for tid, vs in votes.items():
                st["ws"] += majority_vote(vs) == truth[tid]
                st["ws_n"] += 1
            st["secs"] += time.perf_counter() - t0
            print(f"run {run} {loader}: SF {st['sf']/st['sf_n']:.3f} WS {st['ws']/st['ws_n']:.3f} "
                  f"qubit {st['qubits']} depth {np.mean(st['depth']):.0f} CX {np.mean(st['cx']):.0f} "
                  f"({st['secs']:.0f}s)", flush=True)
    for loader, st in stats.items():
        rows.append({
            "loader": {"gr": "grover-rudolph (senza QRAM)", "qrom": f"qram-qrom-b{args.bits}",
                       "bb": f"qram-bb-b{args.bits}"}[loader],
            "region": args.region, "data_qubits": args.nqubits, "p1": args.p1, "p2": args.p2,
            "runs": args.runs, "n_test": args.n_test, "n_pairs": args.n_pairs,
            "SingleFace_rumore": round(st["sf"] / max(1, st["sf_n"]), 4),
            "WholeSet_rumore": round(st["ws"] / max(1, st["ws_n"]), 4),
            "qubits": st["qubits"], "depth_media": round(float(np.mean(st["depth"])), 1),
            "cx_medi": round(float(np.mean(st["cx"])), 1), "secondi": round(st["secs"], 1),
        })
    write_csv(Path(args.output_dir) / f"rumore_qram_p2_{args.p2:g}.csv", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
