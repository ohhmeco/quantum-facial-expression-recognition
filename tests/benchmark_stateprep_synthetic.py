"""small state-preparation depth benchmark that does not require CK+. It"""
from __future__ import annotations

import csv
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Code.quantum import benchmark_prepared_state, require_qiskit


def main() -> int:
    try:
        deps = require_qiskit()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1

    rng = np.random.default_rng(2026)
    rows = []
    methods = ("paper-shende", "qiskit-isometry", "grover-rudolph")
    for n in (4, 6, 8, 10, 12, 14, 16, 18, 20):
        dim = n * (n - 1) // 2
        dense = rng.uniform(0.1, 2.0, size=dim)
        sparse = np.zeros(dim, dtype=float)
        # a planar triangulation has at most 3n-6 edges for n>=3
        support = min(dim, max(1, 3 * n - 6))
        sparse[rng.choice(dim, size=support, replace=False)] = rng.uniform(0.1, 2.0, size=support)
        for kind, vector in (("dense", dense), ("sparse", sparse)):
            for method in methods:
                _, bench = benchmark_prepared_state(
                    vector,
                    method,
                    basis_gates=("u", "cx"),
                    coupling="abstract",
                    optimization_level=0,
                    seed_transpiler=42,
                )
                row = {"n_vertices": n, "synthetic_kind": kind, **bench.as_dict()}
                rows.append(row)
                print(
                    f"n={n:2d} {kind:6s} {method:18s} "
                    f"depth={bench.transpiled_depth:6d} cx={bench.transpiled_cx:6d} "
                    f"fid={bench.fidelity:.12f}"
                )

    path = Path("synthetic_stateprep_benchmark.csv")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", path.resolve())
    print("Qiskit", deps.qiskit_version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
