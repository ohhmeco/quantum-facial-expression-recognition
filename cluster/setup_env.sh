#!/bin/bash
# crea l'ambiente Python una sola volta (dalla cartella del progetto)
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install scikit-learn qiskit-ibm-runtime pytest
# opzionale, embedding neurali per il testo (richiede accesso a HuggingFace)
python -m pytest -q tests/test_qram.py tests/test_preprocess_signed.py Code/test_statevector_pair.py
