"""run on the machine that has Qiskit installed"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Code.quantum import compare_encoder_fidelity, prepare_state, require_qiskit


def main() -> int:
    try:
        deps = require_qiskit()
    except RuntimeError as exc:
        print(f"SKIP: {exc}")
        return 0

    print("Qiskit", deps.qiskit_version)
    rng = np.random.default_rng(1234)
    methods = ("paper-shende", "qiskit-isometry", "grover-rudolph")
    for length in (6, 15, 28, 66, 190):
        vector = rng.uniform(0.05, 2.0, size=length)
        print(f"vector length={length}")
        for method in methods:
            prepared = prepare_state(vector, method)
            print(f"  {method:18s} fidelity={prepared.fidelity:.14f} q={prepared.data_qubits}")
            assert prepared.fidelity > 1 - 1e-9
        for other in methods[1:]:
            f = compare_encoder_fidelity(vector, "paper-shende", other)
            print(f"  pairwise paper-shende vs {other}: {f:.14f}")
            assert f > 1 - 1e-9
    print("quantum encoder equivalence: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
