"""eseguire dalla cartella che contiene Code"""
import unittest
import numpy as np
from .quantum import validate_mengoni_pair_statevector


class TestMengoniWholeCircuit(unittest.TestCase):
    def test_exact_probabilities_against_overlap_formula(self):
        # quattro tipologie: netta Happy, netta Sad, pareggio, margine minuscolo
        examples = [
            ([1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]),
            ([1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]),
            ([1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]),
            ([1, 1, 1, 1], [1, 1, 1, 1.0001], [1, 1.0001, 1, 1]),
            ([0.2, 0.4, 0.8, 0.1, 0.3, 0.5, 0.7, 0.6],
             [0.3, 0.5, 0.8, 0.1, 0.2, 0.7, 0.4, 0.6],
             [0.2, 0.7, 0.6, 0.2, 0.3, 0.5, 0.8, 0.6]),
        ]
        for encoder in ("grover-rudolph", "paper-shende"):
            for idx, (test, sad, happy) in enumerate(examples):
                with self.subTest(encoder=encoder, example=idx):
                    result = validate_mengoni_pair_statevector(
                        np.array(test, dtype=float),
                        np.array(sad, dtype=float),
                        np.array(happy, dtype=float),
                        encoder=encoder,
                    )
                    self.assertLessEqual(result["max_abs_error"], 1e-9)
                    print(f"OK {encoder} esempio={idx} n={result['nqubits']} "
                          f"p_happy={result['p_happy_conditional']:.12f} "
                          f"max_error={result['max_abs_error']:.2e}")


if __name__ == "__main__":
    unittest.main()
