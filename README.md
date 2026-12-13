# Is one data qubit enough for binary classification tasks?

Code of the Master's thesis *Quantum Machine Learning algorithms for facial expression recognition enhanced by quantum memory models for data encoding* (Michele Bonomi, supervisor Prof. Alessandra Di Pierro).

A summary of the thesis, with the circuits and the results, is in [docs/Summary.pdf](docs/Summary.pdf).

We revisit the quantum classifier for facial expressions of Mengoni, Incudini and Di Pierro (2021), which encodes a face as a graph of landmark distances, loads it into qubits with amplitude encoding and classifies it with the interference circuit of Schuld et al. (2017). By centring the weights on the training mean and selecting the edges with the Fisher score instead of the variance, a **single data qubit** (2 edges out of 2278) reaches 0.97–0.99 accuracy on Happy vs. Sad, with 19 CNOTs and no measurable loss under the noise model of an IBM Heron processor. Adding qubits does not improve accuracy, while the cost grows as O(2^n). We also implement two explicit QRAM circuits (QROM and bucket-brigade) and show that they move the loading cost rather than remove it.

## Pipeline

1. **From faces to vectors** (`Code/dataset_handle.py`, `Code/graphs_handle.py`): CK+ images (48×48, Happy and Sad), dlib 68-point landmarks, graph of Euclidean distances (complete or Delaunay), selection of 2^n edges (variance or Fisher score), centring on the training mean.
2. **Amplitude encoding** (`Code/quantum.py`): Grover–Rudolph state preparation, one qubit at a time as a binary tree.
3. **Interference classifier** (`Code/quantum.py`): the pair circuit of Mengoni et al., which compares a test face with a Sad and a Happy reference; protocols SingleFace, WholeSet and Superposition.
4. **Loading with a QRAM** (`Code/qram.py`): Grover–Rudolph angles stored in a memory and read with a QROM or a bucket-brigade query.
5. **Resources and noise** (`qram_risorse.py`, `simula_rumore_qram.py`, `simula_rumore_ibm.py`): CNOT counts, depolarising noise and the FakeTorino noise model. `esegui_ibm.py` runs the circuit on real IBM hardware.

## Data

`ckextended.csv` (a CSV version of CK+, available under the CK+ licence) and the dlib model `shape_predictor_68_face_landmarks.dat` (from http://dlib.net/files/) are not included and must be placed in the main folder.

## Main run

All the experiments of the thesis are the lines of `cluster/jobs_immagini.txt`, launched on a SLURM cluster with:

```bash
bash cluster/lancia_tutto.sh
```

The results (CSV files and figures) are in `risultati/`.

## One data qubit only

To run only the best configuration (face, complete graph, Fisher selection, centred encoding, 1 data qubit) with the real Grover–Rudolph circuit simulated in Qiskit Aer:

```bash
python3 M_tesi.py --region face --topology complete --nqubits 1 --feature-selector fisher --preprocess center --encoders grover-rudolph --runs 20 --output-dir risultati_1qubit
```

The accuracies are written in `risultati_1qubit/summary.csv`.

## Main result

Face, complete graph, Fisher selection, centred encoding, 20 runs, 1024 shots:

| n | Edges | Qubits | CNOTs | SingleFace | WholeSet | Superposition |
|---|---|---|---|---|---|---|
| **1** | **2** | **4** | **19** | **0.970** | **0.985** | **0.985** |
| 2 | 4 | 5 | 115 | 0.977 | 0.985 | 0.985 |
| 4 | 16 | 7 | 667 | 0.975 | 0.980 | 0.980 |
| 8 | 256 | 11 | 12139 | 0.955 | 0.965 | 0.970 |

## References

- R. Mengoni, M. Incudini, A. Di Pierro, *Facial expression recognition on a quantum computer*, Quantum Machine Intelligence 3, 8 (2021).
- M. Schuld, M. Fingerhuth, F. Petruccione, *Implementing a distance-based classifier with a quantum interference circuit*, EPL 119, 60002 (2017).
- L. Grover, T. Rudolph, *Creating superpositions that correspond to efficiently integrable probability distributions*, arXiv:quant-ph/0208112 (2002).
- I. Kerenidis, A. Prakash, *Quantum recommendation systems*, ITCS (2017).
- V. Giovannetti, S. Lloyd, L. Maccone, *Quantum random access memory*, PRL 100, 160501 (2008).
- A. Luongo, *Quantum algorithms for data analysis*, online book, https://quantumalgorithms.org.
