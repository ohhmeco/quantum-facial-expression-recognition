"""risorse del circuito di coppia di Mengoni"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from Code.qram import pair_circuit_resources  # noqa: E402
from Code.quantum import make_mengoni_pair_circuit, qram_resource_estimate  # noqa: E402
from Code.sugar import write_csv  # noqa: E402


def classic_pair_resources(n: int, encoder: str, seed: int = 0) -> dict:
    from qiskit import transpile

    rng = np.random.default_rng(seed)
    vecs = [rng.normal(size=1 << n) for _ in range(3)]
    qc = make_mengoni_pair_circuit(*vecs, encoder=encoder).remove_final_measurements(inplace=False)
    tqc = transpile(qc, basis_gates=["cx", "u"], optimization_level=1, seed_transpiler=seed)
    ops = tqc.count_ops()
    return {"loader": encoder, "data_qubits": n, "angle_bits": "", "qubits": qc.num_qubits,
            "depth": tqc.depth(), "cx": int(ops.get("cx", 0)), "size": int(tqc.size())}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-n", type=int, default=4)
    p.add_argument("--model-n", type=int, default=10)
    p.add_argument("--bits", type=int, default=6)
    p.add_argument("--loaders", default="grover-rudolph,paper-shende,qrom,bb")
    p.add_argument("--output-dir", default="risorse_qram")
    args = p.parse_args()
    out = Path(args.output_dir)
    rows = []
    loaders = [x.strip() for x in args.loaders.split(",") if x.strip()]
    for n in range(1, args.max_n + 1):
        for loader in loaders:
            t0 = time.perf_counter()
            if loader in ("qrom", "bb"):
                r = pair_circuit_resources(n, args.bits, loader)
                r.pop("raw_depth", None)
            else:
                r = classic_pair_resources(n, loader)
            r["kind"] = "compilato"
            r["compile_s"] = round(time.perf_counter() - t0, 2)
            rows.append(r)
            print(r, flush=True)
            write_csv(out / "qram_risorse.csv", rows)
    for n in range(1, args.model_n + 1):
        est = qram_resource_estimate(n, args.bits)
        rows.append({"loader": "qram-bb-modello", "data_qubits": n, "angle_bits": args.bits,
                     "qubits": est["total_qubits"] + 3, "depth": est["depth"], "cx": "", "size": "",
                     "kind": "modello analitico (una preparazione)", "compile_s": 0})
    write_csv(out / "qram_risorse.csv", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
