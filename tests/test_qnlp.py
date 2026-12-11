"""test dell'esperimento extra sul testo"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Code.qnlp import main, rank_text_features


def _toy_dataset(folder: Path) -> None:
    pos = ["great fun movie", "wonderful moving film", "great acting and fun", "a wonderful great story",
           "fun and moving", "great wonderful cast", "moving great film", "fun wonderful movie"] * 4
    neg = ["boring dull movie", "terrible waste of time", "dull boring plot", "a terrible boring story",
           "waste and dull", "terrible dull cast", "boring terrible film", "dull waste movie"] * 4
    df = pd.DataFrame({"text": pos + neg, "label": [1] * len(pos) + [0] * len(neg)})
    df.sample(frac=1, random_state=0).to_csv(folder / "train.csv", index=False)
    df.sample(frac=1, random_state=1).to_csv(folder / "test.csv", index=False)


def test_fisher_ranking_uses_labels():
    x = np.array([[0.0, 1.0], [0.1, 1.0], [1.0, 1.1], [1.1, 0.9]])
    y = np.array([0, 0, 1, 1])
    assert rank_text_features(x, y, "fisher")[0] == 0


def test_text_pipeline_runs_and_separates(tmp_path):
    _toy_dataset(tmp_path)
    out = tmp_path / "out"
    rc = main(["--data-dir", str(tmp_path), "--text-features", "tfidf", "--n-components", "16",
               "--nqubits", "2", "--encoders", "grover-rudolph,qram-ideal", "--preprocess", "none,center",
               "--protocols", "pairs,all-train", "--runs", "1", "--n-test", "8", "--n-pairs", "3",
               "--output-dir", str(out)])
    assert rc == 0
    s = pd.read_csv(out / "summary.csv")
    assert set(s.protocol) >= {"SingleFace", "WholeSet", "Superposition", "SuperpositionAllTrain"}
    best = s[(s.preprocess == "center") & (s.protocol == "WholeSet")].qasm_accuracy_mean.max()
    assert best >= 0.75
    assert (out / "confronto_encoding.csv").is_file()


def _tiny_bert(folder: Path) -> Path:
    """BERT minuscolo a pesi casuali"""
    from transformers import BertConfig, BertModel, BertTokenizerFast

    words = sorted({w for t in ["great fun movie wonderful moving film acting and a story cast",
                                "boring dull terrible waste of time plot"] for w in t.split()})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    (folder / "vocab.txt").write_text("\n".join(vocab))
    tok = BertTokenizerFast(vocab_file=str(folder / "vocab.txt"))
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=64)
    BertModel(cfg).save_pretrained(folder / "bert")
    tok.save_pretrained(folder / "bert")
    return folder / "bert"


def test_bert_pipeline_offline(tmp_path):
    import pytest

    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    _toy_dataset(tmp_path)
    model_dir = _tiny_bert(tmp_path)
    out = tmp_path / "out_bert"
    rc = main(["--data-dir", str(tmp_path), "--text-features", "bert", "--bert-model", str(model_dir),
               "--nqubits", "1-3", "--runs", "1", "--n-test", "8", "--n-pairs", "5",
               "--embeddings-cache", str(tmp_path / "cache"), "--output-dir", str(out)])
    assert rc == 0
    assert any((tmp_path / "cache").glob("bert_*.npz"))
    s = pd.read_csv(out / "summary.csv")
    assert set(s.nqubits) == {1, 2, 3}
    assert set(s.protocol) >= {"SingleFace", "WholeSet"}
