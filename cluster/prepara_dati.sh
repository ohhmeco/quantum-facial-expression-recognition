#!/bin/bash
# da eseguire una volta sul nodo di login
set -euo pipefail
source .venv/bin/activate
pip install torch transformers
python - <<'PY'
from transformers import AutoModel, AutoTokenizer
m = "bert-base-uncased"
AutoTokenizer.from_pretrained(m).save_pretrained("data/bert-base-uncased")
AutoModel.from_pretrained(m).save_pretrained("data/bert-base-uncased")
print("BERT salvato in data/bert-base-uncased")
from Code.qnlp import download_glove
print("GloVe in", download_glove(300))
PY
python -m pytest -q tests/
