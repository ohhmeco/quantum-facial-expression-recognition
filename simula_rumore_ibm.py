"""simulazione con il rumore di un processore IBM"""
import sys, warnings, time
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from Code.dataset_handle import load_csv_samples, filter_for_classification, split_binary_pool, binary_target
from Code.graphs_handle import (GraphConfiguration, FeaturePreprocessor, feature_vector, rank_features_variance,
    rank_features_fisher, select_half_mouth_indices, region_points, upper_triangle_pair_indices)
from Code.quantum import prepare_state, make_mengoni_pair_circuit_from_prepared, _interpret_pair_counts
from Code.sugar import majority_vote
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeTorino

backend = FakeTorino(); noisy = AerSimulator.from_backend(backend)
samples, _ = load_csv_samples(ROOT/"ckextended.csv", backend="dlib", dlib_model=ROOT/"shape_predictor_68_face_landmarks.dat")
pos = frozenset({3, 5})
samples = filter_for_classification(samples, class_mode="happy-sad-only", positive_emotions=pos)
RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
rows = []
for region in ("face", "mouth", "half-mouth"):
  for sel in ("variance", "fisher"):
    for q in (1, 2):
      sf_n = sf_c = sf_i = ws_n = ws_i = 0; n_sf = n_ws = 0; depths = []; twoq = []
      for run in range(1, RUNS + 1):
        seed = 42 + 100_003 * run
        train, tests, pairs = split_binary_pool(samples, class_mode="happy-sad-only", positive_emotions=pos, n_test=10, n_pairs=25, seed=seed)
        half = select_half_mouth_indices(train, "left")
        cfg = GraphConfiguration(region, "complete")
        n_pts = len(region_points(train[0], region, half)); pi, pj = upper_triangle_pair_indices(n_pts)
        if sel == "fisher":
            y = np.array([binary_target(s, "happy-sad-only", pos) for s in train])
            ranking = rank_features_fisher(train, y, cfg, half, pi, pj)[0]
        else:
            ranking = rank_features_variance(train, cfg, half, pi, pj)
        selected = ranking[: 1 << q]
        vec = lambda s: feature_vector(s, cfg, half, pi, pj, selected)
        prep = FeaturePreprocessor("center").fit(np.stack([vec(s) for s in train]))
        states = {}
        for s in list(tests) + [x for p in pairs for x in p]:
            states.setdefault(s.source_id, prepare_state(prep.transform(vec(s)), "grover-rudolph"))
        circs, meta = [], []
        for t in tests:
            for (ng, ps) in pairs:
                circs.append(make_mengoni_pair_circuit_from_prepared(states[t.source_id], states[ng.source_id], states[ps.source_id]))
                tv, nv, pv = (states[x].target_state for x in (t.source_id, ng.source_id, ps.source_id))
                meta.append((t.source_id, binary_target(t, "happy-sad-only", pos), int(tv @ pv > tv @ nv)))
        tc = transpile(circs, backend, optimization_level=3, seed_transpiler=7)
        depths += [c.depth() for c in tc]; twoq += [c.count_ops().get("cz", 0) for c in tc]
        res = noisy.run(tc, shots=1024, seed_simulator=seed).result()
        votes_n, votes_i, tgt = {}, {}, {}
        for k, (tid, y, ideal) in enumerate(meta):
            pred = _interpret_pair_counts(res.get_counts(k))[0]
            sf_n += pred == y; sf_i += ideal == y; n_sf += 1
            votes_n.setdefault(tid, []).append(pred); votes_i.setdefault(tid, []).append(ideal); tgt[tid] = y
        for tid, y in tgt.items():
            ws_n += majority_vote(votes_n[tid]) == y; ws_i += majority_vote(votes_i[tid]) == y; n_ws += 1
      rows.append((region, sel, q, sf_i/n_sf, sf_n/n_sf, ws_i/n_ws, ws_n/n_ws, np.mean(depths), np.mean(twoq)))
      print(f"{region:10s} {sel:8s} q={q} | SF ideale {sf_i/n_sf:.3f} rumore {sf_n/n_sf:.3f} | WS ideale {ws_i/n_ws:.3f} rumore {ws_n/n_ws:.3f} | depth {np.mean(depths):.0f} CZ {np.mean(twoq):.0f}", flush=True)
import csv
with open(Path(__file__).with_name("noisy_fake_torino.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["region","selector","data_qubits","SF_ideale","SF_rumore_FakeTorino","WS_ideale","WS_rumore_FakeTorino","depth_transpilata","CZ"]); w.writerows(rows)
