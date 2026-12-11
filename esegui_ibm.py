"""esecuzione del classificatore della tesi su un processore IBM Quantum"""
from __future__ import annotations

import argparse
import json
import os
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
    FeaturePreprocessor, GraphConfiguration, feature_vector, rank_features_fisher, rank_features_variance,
    region_points, select_half_mouth_indices, upper_triangle_pair_indices,
)
from Code.quantum import (  # noqa: E402
    _interpret_pair_counts, ideal_prediction_from_states, make_mengoni_pair_circuit_from_prepared, prepare_state,
)
from Code.sugar import majority_vote, write_csv  # noqa: E402

POS = frozenset({3, 5})


def build_circuits(args: argparse.Namespace):
    """circuiti di coppia + metadati"""
    samples, _ = load_csv_samples(ROOT / args.csv, backend="dlib", dlib_model=ROOT / args.dlib_model)
    samples = filter_for_classification(samples, class_mode="happy-sad-only", positive_emotions=POS)
    seed = 42 + 100_003 * args.run
    train, tests, pairs = split_binary_pool(samples, class_mode="happy-sad-only", positive_emotions=POS,
                                            n_test=args.n_test, n_pairs=args.n_pairs, seed=seed)
    half = select_half_mouth_indices(train, "left")
    cfg = GraphConfiguration(args.region, args.topology)
    pi, pj = upper_triangle_pair_indices(len(region_points(train[0], args.region, half)))
    if args.selector == "fisher":
        y = np.array([binary_target(s, "happy-sad-only", POS) for s in train])
        ranking = rank_features_fisher(train, y, cfg, half, pi, pj)[0]
    else:
        ranking = rank_features_variance(train, cfg, half, pi, pj)
    sel = ranking[: 1 << args.nqubits]
    vec = lambda s: feature_vector(s, cfg, half, pi, pj, sel)  # noqa: E731
    prep = FeaturePreprocessor(args.preprocess).fit(np.stack([vec(s) for s in train]))
    states = {}
    for s in list(tests) + [x for p in pairs for x in p]:
        states.setdefault(s.source_id, prepare_state(prep.transform(vec(s)), args.encoder))
    circuits, meta = [], []
    for t in tests:
        y_t = binary_target(t, "happy-sad-only", POS)
        for ng, ps in pairs:
            a, b, c = states[t.source_id], states[ng.source_id], states[ps.source_id]
            circuits.append(make_mengoni_pair_circuit_from_prepared(a, b, c))
            meta.append({"test_id": int(t.source_id), "target": int(y_t), "sad_id": int(ng.source_id),
                         "happy_id": int(ps.source_id), "ideal": ideal_prediction_from_states(a, b, c)})
    return circuits, meta


def _service(args: argparse.Namespace):
    from qiskit_ibm_runtime import QiskitRuntimeService

    kwargs = {}
    if os.environ.get("QISKIT_IBM_TOKEN"):
        kwargs = {"channel": "ibm_quantum_platform", "token": os.environ["QISKIT_IBM_TOKEN"]}
    if args.instance:
        kwargs["instance"] = args.instance
    return QiskitRuntimeService(**kwargs)


def evaluate(counts_list: list[dict], meta: list[dict]) -> tuple[list[dict], list[dict]]:
    per_circuit, votes, truth, ideal_votes = [], {}, {}, {}
    sf_hw = sf_id = 0
    for counts, m in zip(counts_list, meta):
        pred, sad, happy, accepted, p_h = _interpret_pair_counts(counts)
        sf_hw += pred == m["target"]
        sf_id += m["ideal"] == m["target"]
        votes.setdefault(m["test_id"], []).append(pred)
        ideal_votes.setdefault(m["test_id"], []).append(m["ideal"])
        truth[m["test_id"]] = m["target"]
        per_circuit.append({**m, "hw_pred": pred, "sad_counts": sad, "happy_counts": happy,
                            "accepted_shots": accepted, "p_happy": round(p_h, 5) if accepted else ""})
    ws_hw = sum(majority_vote(v) == truth[t] for t, v in votes.items())
    ws_id = sum(majority_vote(v) == truth[t] for t, v in ideal_votes.items())
    n, k = len(meta), len(truth)
    summary = [
        {"protocol": "SingleFace", "items": n, "hardware_accuracy": round(sf_hw / n, 4), "ideal_accuracy": round(sf_id / n, 4)},
        {"protocol": "WholeSet", "items": k, "hardware_accuracy": round(ws_hw / k, 4), "ideal_accuracy": round(ws_id / k, 4)},
    ]
    return summary, per_circuit


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="esegue in locale su FakeTorino (rumore realistico, nessun account)")
    p.add_argument("--backend", default=None, help="es. ibm_kingston (ibm_torino e' stato ritirato); default: il meno occupato")
    p.add_argument("--instance", default=None)
    p.add_argument("--retrieve", default=None, help="JOB_ID da recuperare (usa job_<id>.json in --output-dir)")
    p.add_argument("--no-wait", action="store_true", help="invia e termina; recuperare poi con --retrieve")
    p.add_argument("--region", default="face")
    p.add_argument("--topology", default="complete")
    p.add_argument("--selector", choices=("fisher", "variance"), default="fisher")
    p.add_argument("--preprocess", default="center")
    p.add_argument("--encoder", default="grover-rudolph")
    p.add_argument("--nqubits", type=int, default=1)
    p.add_argument("--run", type=int, default=1, help="quale split di M_tesi.py usare")
    p.add_argument("--n-test", type=int, default=10)
    p.add_argument("--n-pairs", type=int, default=25)
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--dd", action="store_true", help="dynamical decoupling")
    p.add_argument("--twirling", action="store_true", help="twirling di gate e misure")
    p.add_argument("--csv", default="ckextended.csv")
    p.add_argument("--dlib-model", default="shape_predictor_68_face_landmarks.dat")
    p.add_argument("--output-dir", default="risultati_ibm")
    args = p.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import SamplerV2

    if args.retrieve:
        info = json.loads((out / f"job_{args.retrieve}.json").read_text())
        job = _service(args).job(args.retrieve)
        print("stato del job:", job.status())
        result = job.result()
        meta, job_id = info["meta"], args.retrieve
    else:
        circuits, meta = build_circuits(args)
        if args.dry_run:
            from qiskit_ibm_runtime.fake_provider import FakeTorino

            backend = FakeTorino()
        else:
            service = _service(args)
            backend = service.backend(args.backend) if args.backend else service.least_busy(operational=True, simulator=False)
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=7)
        isa = pm.run(circuits)
        twoq = [sum(v for k, v in c.count_ops().items() if k in ("cz", "ecr", "cx")) for c in isa]
        print(f"backend {backend.name}: {len(isa)} circuiti, depth media {np.mean([c.depth() for c in isa]):.0f}, "
              f"porte a 2 qubit medie {np.mean(twoq):.0f}")
        sampler = SamplerV2(mode=backend)
        if not args.dry_run:
            sampler.options.dynamical_decoupling.enable = args.dd
            sampler.options.twirling.enable_gates = args.twirling
            sampler.options.twirling.enable_measure = args.twirling
        job = sampler.run(isa, shots=args.shots)
        job_id = job.job_id() if not args.dry_run else f"dryrun_{int(time.time())}"
        info = {"job_id": job_id, "backend": backend.name, "args": vars(args), "meta": meta}
        (out / f"job_{job_id}.json").write_text(json.dumps(info, indent=1))
        print("job inviato:", job_id, "-> metadati in", out / f"job_{job_id}.json")
        if args.no_wait and not args.dry_run:
            print(f"recupera poi con: python esegui_ibm.py --retrieve {job_id} --output-dir {out}")
            return 0
        result = job.result()

    counts_list = [result[i].data.out.get_counts() for i in range(len(meta))]
    summary, per_circuit = evaluate(counts_list, meta)
    for row in summary:
        row.update({"job_id": job_id, "backend": info["backend"], "shots": info["args"]["shots"],
                    "nqubits": info["args"]["nqubits"], "region": info["args"]["region"],
                    "selector": info["args"]["selector"], "preprocess": info["args"]["preprocess"],
                    "encoder": info["args"]["encoder"], "run": info["args"]["run"]})
        print(f"{row['protocol']:10s} hardware {row['hardware_accuracy']:.3f}  ideale {row['ideal_accuracy']:.3f}")
    write_csv(out / f"risultati_ibm_{job_id}.csv", summary)
    write_csv(out / f"conteggi_{job_id}.csv", per_circuit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
