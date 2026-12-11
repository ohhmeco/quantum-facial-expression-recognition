"""esperimento extra, separato dalla tesi"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
import zlib
from typing import Any

import numpy as np
import pandas as pd

from .constants import DEFAULT_BASIS_GATES, LOGGER, PREPROCESS_MODES
from .graphs_handle import FeaturePreprocessor
from .main import _encoding_comparison, _summarise
from .qram import parse_qram_encoder, quantized_state
from .quantum import (
    IMPLEMENTED_ENCODERS,
    canonical_encoder_name,
    ideal_prediction_from_states,
    is_known_encoder,
    normalize_amplitudes,
    prepare_state,
    require_qiskit,
    simulate_mengoni_pair_prepared,
    simulate_superposition,
)
from .sugar import majority_vote, setup_logging, write_csv

TEXT_FEATURES = ("bert", "glove", "lsa", "tfidf", "sbert")
TEXT_SELECTORS = ("fisher", "variance", "presence-fisher", "presence-variance")
GLOVE_URL = "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-{dim}/glove-wiki-gigaword-{dim}.gz"
DEFAULT_GLOVE = "data/embeddings/glove-wiki-gigaword-300.gz"
MAX_TEXT_QUBITS = 8


@dataclass(frozen=True)
class TextSample:
    source_id: int
    text: str
    label: int


# caricamento

def load_sst2_tsv(path: Path, id_offset: int = 0) -> list[TextSample]:
    """file glue/sst-2 "frase<TAB>0|1", con o senza intestazione"""
    df = pd.read_csv(path, sep="\t", header=None, names=["text", "label"], quoting=3, dtype=str)
    if str(df.iloc[0]["label"]).strip().lower() == "label":
        df = df.iloc[1:]
    df = df.dropna()
    return [TextSample(id_offset + i, str(r.text), int(r.label)) for i, r in enumerate(df.itertuples(index=False))]


def load_binary_text_csv(path: Path, *, text_col: str = "text", label_col: str = "label", id_offset: int = 0) -> list[TextSample]:
    df = pd.read_csv(path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"CSV testuale deve contenere {text_col!r} e {label_col!r}")
    labels = sorted(pd.unique(df[label_col]))
    if len(labels) != 2:
        raise ValueError(f"Il classificatore e' binario: trovate classi {labels}")
    mapping = {labels[0]: 0, labels[1]: 1}
    return [TextSample(id_offset + i, str(r[text_col]), mapping[r[label_col]]) for i, (_, r) in enumerate(df.iterrows())]


def load_text_dataset(data_dir: Path) -> tuple[list[TextSample], list[TextSample]]:
    """train/test da una cartella"""
    data_dir = Path(data_dir)
    if (data_dir / "train.tsv").is_file():
        train = load_sst2_tsv(data_dir / "train.tsv", 0)
        test_file = data_dir / "test.tsv" if (data_dir / "test.tsv").is_file() else data_dir / "dev.tsv"
        test = load_sst2_tsv(test_file, 10_000_000)
    elif (data_dir / "train.csv").is_file():
        train = load_binary_text_csv(data_dir / "train.csv", id_offset=0)
        test = load_binary_text_csv(data_dir / "test.csv", id_offset=10_000_000)
    else:
        raise FileNotFoundError(f"In {data_dir} servono train.tsv/test.tsv (SST-2) o train.csv/test.csv")
    LOGGER.info("Testo: train=%d (pos=%d) test=%d (pos=%d)", len(train), sum(s.label for s in train),
                len(test), sum(s.label for s in test))
    return train, test


# feature

def download_glove(dim: int, dest_dir: Path = Path("data/embeddings")) -> Path:
    """scarica GloVe"""
    import urllib.request

    if dim not in (50, 100, 200, 300):
        raise ValueError("GloVe disponibile a 50, 100, 200, 300 dimensioni")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"glove-wiki-gigaword-{dim}.gz"
    if not out.is_file():
        LOGGER.info("Scarico %s", GLOVE_URL.format(dim=dim))
        urllib.request.urlretrieve(GLOVE_URL.format(dim=dim), out)
    return out


def load_word_vectors(path: Path, vocabulary: set[str] | None = None) -> dict[str, np.ndarray]:
    """vettori di parole in formato word2vec testuale"""
    import gzip

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Embedding non trovati: {path}. Usare --download-glove 300 (o 100)")
    opener = gzip.open if path.suffix == ".gz" else open
    vectors: dict[str, np.ndarray] = {}
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        first = f.readline().split()
        if len(first) > 2:  # nessuna intestazione: la prima riga e' gia' un vettore
            f.seek(0)
        for line in f:
            word, _, rest = line.rstrip().partition(" ")
            if vocabulary is None or word in vocabulary:
                vectors[word] = np.array(rest.split(), dtype=np.float32)
    LOGGER.info("Embedding caricati: %d parole da %s", len(vectors), path.name)
    return vectors


def bert_embeddings(
    texts: list[str], model_name: str = "bert-base-uncased", *, pooling: str = "mean",
    max_length: int = 64, batch_size: int = 64, device: str | None = None,
) -> np.ndarray:
    """embedding delle frasi con BERT pre-addestrato"""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("--text-features bert richiede: pip install torch transformers") from exc
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
    except OSError as exc:
        raise RuntimeError(
            f"Impossibile caricare {model_name!r}: serve accesso a HuggingFace oppure una cartella locale "
            "(--bert-model /percorso/bert-base-uncased). Senza rete usare --text-features glove."
        ) from exc
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=max_length,
                        return_tensors="pt").to(device)
            hidden = model(**batch).last_hidden_state
            if pooling == "cls":
                emb = hidden[:, 0]
            else:
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            out.append(emb.float().cpu().numpy())
            if (i // batch_size) % 20 == 0:
                LOGGER.info("[BERT] %d/%d frasi", min(i + batch_size, len(texts)), len(texts))
    return np.concatenate(out).astype(np.float64)


class TextFeaturizer:
    """frase : vettore reale"""

    def __init__(self, kind: str, *, n_components: int = 256, max_vocab: int = 20000, seed: int = 0,
                 sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 embeddings_file: str | Path = DEFAULT_GLOVE, vocabulary: set[str] | None = None,
                 word_weighting: str = "sif", bert_model: str = "bert-base-uncased", bert_pooling: str = "mean"):
        if kind not in TEXT_FEATURES:
            raise ValueError(f"text-features ammessi: {TEXT_FEATURES}")
        if word_weighting not in ("sif", "mean"):
            raise ValueError("word-weighting: sif o mean")
        self.kind, self.n_components, self.max_vocab, self.seed, self.sbert_model = kind, n_components, max_vocab, seed, sbert_model
        self.embeddings_file, self.vocabulary = Path(embeddings_file), vocabulary
        self.word_weighting, self.bert_model, self.bert_pooling = word_weighting, bert_model, bert_pooling
        self._vec = self._svd = self._sbert = None
        self._words: dict[str, np.ndarray] | None = None
        self._freq: dict[str, float] = {}

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return text.lower().split()

    def fit(self, texts: list[str]) -> "TextFeaturizer":
        if self.kind == "bert":
            return self  # pre-addestrato, nessun fit
        if self.kind == "glove":
            # gloVe e' pre-addestrato; dal training si stimano solo le frequenze per SIF
            self._words = load_word_vectors(self.embeddings_file, self.vocabulary)
            from collections import Counter

            counts = Counter(w for t in texts for w in self.tokenize(t))
            total = max(1, sum(counts.values()))
            self._freq = {w: c / total for w, c in counts.items()}
            return self
        if self.kind == "sbert":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("--text-features sbert richiede: pip install sentence-transformers") from exc
            self._sbert = SentenceTransformer(self.sbert_model)
            return self
        from sklearn.feature_extraction.text import TfidfVectorizer

        if self.kind == "tfidf":
            self._vec = TfidfVectorizer(max_features=self.n_components, sublinear_tf=True, min_df=2).fit(texts)
            return self
        from sklearn.decomposition import TruncatedSVD

        self._vec = TfidfVectorizer(max_features=self.max_vocab, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        x = self._vec.fit_transform(texts)
        self._svd = TruncatedSVD(n_components=self.n_components, random_state=self.seed).fit(x)
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        if self.kind == "bert":
            return bert_embeddings(texts, self.bert_model, pooling=self.bert_pooling)
        if self.kind == "glove":
            dim = len(next(iter(self._words.values())))
            out = np.zeros((len(texts), dim), dtype=np.float64)
            for i, t in enumerate(texts):
                words = [w for w in self.tokenize(t) if w in self._words]
                if not words:
                    continue
                if self.word_weighting == "sif":
                    a = np.array([1e-3 / (1e-3 + self._freq.get(w, 0.0)) for w in words])
                else:
                    a = np.ones(len(words))
                out[i] = (a[:, None] * np.stack([self._words[w] for w in words])).sum(axis=0) / a.sum()
            return out
        if self.kind == "sbert":
            return np.asarray(self._sbert.encode(texts, batch_size=128, show_progress_bar=False), dtype=np.float64)
        x = self._vec.transform(texts)
        if self.kind == "tfidf":
            return x.toarray().astype(np.float64)
        return self._svd.transform(x).astype(np.float64)


def rank_text_features(x: np.ndarray, y: np.ndarray, selector: str, min_presence: float = 0.9) -> np.ndarray:
    """stessi criteri della tesi, calcolati solo sul training"""
    base = selector.replace("presence-", "")
    if base == "variance":
        score = x.var(axis=0)
    elif base == "fisher":
        x0, x1 = x[y == 0], x[y == 1]
        score = (x1.mean(axis=0) - x0.mean(axis=0)) ** 2 / (x1.var(axis=0) + x0.var(axis=0) + 1e-12)
    else:
        raise ValueError(f"feature-selector ammessi: {TEXT_SELECTORS}")
    if not selector.startswith("presence-"):
        return np.argsort(-score, kind="stable")
    presence = (np.abs(x) > 0).mean(axis=0)
    idx = np.arange(x.shape[1])
    stable = idx[presence >= min_presence]
    stable = stable[np.argsort(-score[stable], kind="stable")]
    rest = idx[presence < min_presence]
    rest = rest[np.lexsort((-score[rest], -presence[rest]))]
    return np.concatenate([stable, rest])


def split_text(train_pool: list[TextSample], test_pool: list[TextSample], *, n_test: int, n_pairs: int, seed: int):
    """test bilanciato dal test set"""
    rng = np.random.default_rng(seed)
    n0 = n_test // 2
    neg_t = [s for s in test_pool if s.label == 0]
    pos_t = [s for s in test_pool if s.label == 1]
    tests = list(rng.choice(neg_t, size=n0, replace=False)) + list(rng.choice(pos_t, size=n_test - n0, replace=False))
    rng.shuffle(tests)
    neg = [s for s in train_pool if s.label == 0]
    pos = [s for s in train_pool if s.label == 1]
    i0 = rng.choice(len(neg), size=n_pairs, replace=False)
    i1 = rng.choice(len(pos), size=n_pairs, replace=False)
    return tests, [(neg[int(a)], pos[int(b)]) for a, b in zip(i0, i1)]


# valutazione

def _accuracy(pred: list, target: list) -> float:
    return round(sum(p == y for p, y in zip(pred, target)) / max(1, len(target)), 6)


def evaluate_pairs(
    *, run: int, descriptor: dict[str, Any], encoder: str, vectors: dict[int, np.ndarray],
    raw_vectors: dict[int, np.ndarray], tests: list[TextSample], pairs: list[tuple[TextSample, TextSample]],
    simulator: Any, shots: int, seed: int, sampler: str, superposition: bool, unknown_eps: float,
) -> list[dict[str, Any]]:
    """SingleFace / WholeSet (come nella tesi) e"""
    ids = {s.source_id for s in tests} | {x.source_id for p in pairs for x in p}
    prepared = {sid: prepare_state(vectors[sid], encoder) for sid in ids if np.linalg.norm(vectors[sid]) > 1e-14}
    key = "|".join(str(descriptor.get(k, "")) for k in ("topology", "selector", "preprocess", "nqubits")) + encoder
    base_seed = (seed + zlib.crc32(key.encode())) % (2**31 - 1)

    protocols = ["SingleFace", "WholeSet"] + (["Superposition"] if superposition else [])
    m = {p: {k: [] for k in ("target", "raw", "exact", "qasm")} for p in protocols}
    for ti, t in enumerate(tests):
        votes = {k: [] for k in ("raw", "exact", "qasm")}
        for pi, (ng, ps) in enumerate(pairs):
            rt, rn, rp = raw_vectors[t.source_id], raw_vectors[ng.source_id], raw_vectors[ps.source_id]
            d0, d1 = np.linalg.norm(rt - rn), np.linalg.norm(rt - rp)
            raw = None if abs(d0 - d1) < unknown_eps else int(d1 < d0)
            if all(x in prepared for x in (t.source_id, ng.source_id, ps.source_id)):
                a, b, c = prepared[t.source_id], prepared[ng.source_id], prepared[ps.source_id]
                exact = ideal_prediction_from_states(a, b, c)
                qd = simulate_mengoni_pair_prepared(
                    a, b, c, simulator=simulator, shots=shots,
                    seed=(base_seed + 1_000_003 * (ti + 1) + 97 * (pi + 1)) % (2**31 - 1), sampler=sampler,
                    # stessi parametri di compilazione della tesi
                    optimization_level=0, basis_gates=DEFAULT_BASIS_GATES, coupling="abstract",
                )
                qasm = qd.prediction
            else:
                exact = qasm = None
            for k, v in (("raw", raw), ("exact", exact), ("qasm", qasm)):
                votes[k].append(v)
                m["SingleFace"][k].append(v)
            m["SingleFace"]["target"].append(t.label)
        m["WholeSet"]["target"].append(t.label)
        for k in ("raw", "exact", "qasm"):
            m["WholeSet"][k].append(majority_vote(votes[k]) if any(v is not None for v in votes[k]) else None)
        if superposition:
            sp = m["Superposition"]
            sp["target"].append(t.label)
            rt = raw_vectors[t.source_id]
            ds = sum(np.linalg.norm(rt - raw_vectors[n.source_id]) for n, _ in pairs)
            dh = sum(np.linalg.norm(rt - raw_vectors[p.source_id]) for _, p in pairs)
            sp["raw"].append(None if abs(ds - dh) < unknown_eps else int(dh < ds))
            refs = [(prepared[x.source_id], y) for n, p in pairs for x, y in ((n, 0), (p, 1)) if x.source_id in prepared]
            if t.source_id in prepared and refs:
                pred, ex, _ = simulate_superposition(prepared[t.source_id], refs, simulator=simulator, shots=shots,
                                                     seed=(base_seed + 7_919 * (ti + 1)) % (2**31 - 1), sampler=sampler)
                sp["qasm"].append(pred); sp["exact"].append(ex)
            else:
                sp["qasm"].append(None); sp["exact"].append(None)
    rows = []
    for protocol, d in m.items():
        rows.append({
            "experiment": "sst2", "run": run, **descriptor, "encoder": encoder, "protocol": protocol,
            "items": len(d["target"]),
            "raw_selected_accuracy": _accuracy(d["raw"], d["target"]),
            "ideal_quantum_accuracy": _accuracy(d["exact"], d["target"]),
            "qasm_accuracy": _accuracy(d["qasm"], d["target"]),
        })
    return rows


def _class_balanced_superposition_probabilities(test_state: np.ndarray, class_means: list[np.ndarray]) -> np.ndarray:
    """la QRAM prepara l'indice in sum_m w_m|m>"""
    L = len(class_means)
    p = [(1.0 + float(np.dot(test_state, mu))) / (2.0 * L) for mu in class_means]
    return np.array(p + [max(0.0, 1.0 - sum(p))])


def _encoded_states(vectors: np.ndarray, encoder: str) -> np.ndarray:
    enc = parse_qram_encoder(encoder)
    bits = enc.bits if enc is not None else None
    out = np.zeros((len(vectors), 1 << max(1, int(np.ceil(np.log2(vectors.shape[1]))))))
    for i, v in enumerate(vectors):
        if np.linalg.norm(v) > 1e-14:
            out[i] = quantized_state(normalize_amplitudes(v), bits)
    return out


def evaluate_all_train(
    *, run: int, descriptor: dict[str, Any], encoder: str, train_vectors: np.ndarray, y_train: np.ndarray,
    test_vectors: np.ndarray, y_test: np.ndarray, raw_train: np.ndarray, raw_test: np.ndarray, shots: int, seed: int,
) -> list[dict[str, Any]]:
    """SuperpositionAllTrain: tutte le frasi di training indicizzate dalla"""
    tr, te = _encoded_states(train_vectors, encoder), _encoded_states(test_vectors, encoder)
    means = [tr[y_train == c].mean(axis=0) for c in (0, 1)]
    rng = np.random.default_rng(seed)
    exact, qasm = [], []
    for t in te:
        if not np.any(t):
            exact.append(None); qasm.append(None); continue
        p = _class_balanced_superposition_probabilities(t, means)
        exact.append(None if np.isclose(p[0], p[1], atol=1e-15) else int(p[1] > p[0]))
        k = rng.multinomial(shots, p / p.sum())
        qasm.append(None if k[0] == k[1] else int(k[1] > k[0]))
    c0, c1 = raw_train[y_train == 0].mean(axis=0), raw_train[y_train == 1].mean(axis=0)
    raw = [int(np.linalg.norm(x - c1) < np.linalg.norm(x - c0)) for x in raw_test]
    return [{
        "experiment": "sst2", "run": run, **descriptor, "encoder": encoder, "protocol": "SuperpositionAllTrain",
        "items": len(y_test), "references": len(y_train), "index_qubits": int(np.ceil(np.log2(len(y_train)))),
        "raw_selected_accuracy": _accuracy(raw, list(y_test)),
        "ideal_quantum_accuracy": _accuracy(exact, list(y_test)),
        "qasm_accuracy": _accuracy(qasm, list(y_test)),
    }]


# esperimento

def _features_with_cache(feat: str, args: argparse.Namespace, train_pool: list[TextSample], test_pool: list[TextSample]):
    """calcola (o rilegge dalla cache) le matrici di feature di training e"""
    tag = {"bert": f"{args.bert_model}_{args.bert_pooling}", "glove": f"{Path(args.embeddings_file).stem}_{args.word_weighting}",
           "lsa": str(args.n_components), "tfidf": str(args.n_components), "sbert": "minilm"}[feat]
    key = f"{feat}_{zlib.crc32((tag + str(Path(args.data_dir).resolve())).encode()):08x}"
    cache = Path(args.embeddings_cache) / f"{key}.npz" if args.embeddings_cache else None
    if cache is not None and cache.is_file():
        data = np.load(cache)
        LOGGER.info("[SST2] feature %s lette dalla cache %s", feat, cache)
        return data["train"], data["test"]
    LOGGER.info("[SST2] feature %s: calcolo su %d + %d frasi", feat, len(train_pool), len(test_pool))
    vocab = {w for s in train_pool + test_pool for w in TextFeaturizer.tokenize(s.text)} if feat == "glove" else None
    fz = TextFeaturizer(feat, n_components=args.n_components, seed=args.seed, embeddings_file=args.embeddings_file,
                        vocabulary=vocab, word_weighting=args.word_weighting, bert_model=args.bert_model,
                        bert_pooling=args.bert_pooling).fit([s.text for s in train_pool])
    x_train = fz.transform([s.text for s in train_pool])
    x_test = fz.transform([s.text for s in test_pool])
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, train=x_train, test=x_test)
    return x_train, x_test


def _resolve_qubits(option: str) -> list[int]:
    out = list(range(int(option.split("-")[0]), int(option.split("-")[1]) + 1)) if "-" in option else [int(x) for x in option.split(",")]
    if any(not 1 <= q <= MAX_TEXT_QUBITS for q in out):
        raise ValueError(f"nqubits in 1..{MAX_TEXT_QUBITS}")
    return out


def _csv_list(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(x.strip() for x in text.split(",") if x.strip()))


def run(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    setup_logging(out_dir, args.verbose)
    encoders = tuple(canonical_encoder_name(e) for e in _csv_list(args.encoders))
    if not encoders or any(not is_known_encoder(e) for e in encoders):
        raise ValueError(f"Encoder ammessi: {IMPLEMENTED_ENCODERS} oppure qram-ideal, qram-b<k>, qram-qrom-b<k>, qram-bb-b<k>")
    modes, features, selectors = _csv_list(args.preprocess), _csv_list(args.text_features), _csv_list(args.feature_selector)
    if any(m not in PREPROCESS_MODES for m in modes):
        raise ValueError(f"preprocess ammessi: {PREPROCESS_MODES}")
    protocols = set(_csv_list(args.protocols))
    if not protocols or not protocols <= {"pairs", "all-train"}:
        raise ValueError("--protocols: pairs, all-train")
    qubits = _resolve_qubits(args.nqubits)

    train_pool, test_pool = load_text_dataset(Path(args.data_dir))
    y_train = np.array([s.label for s in train_pool])
    simulator = require_qiskit().AerSimulator(method="automatic")
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def flush() -> None:
        write_csv(out_dir / "results.csv", rows)
        summary = _summarise(rows)
        write_csv(out_dir / "summary.csv", summary)
        if len(modes) > 1:
            write_csv(out_dir / "confronto_encoding.csv", _encoding_comparison(summary))

    for feat in features:
        LOGGER.info("[SST2] feature %s: fit su %d frasi di training", feat, len(train_pool))
        x_train, x_test = _features_with_cache(feat, args, train_pool, test_pool)
        vec_of = {s.source_id: x_train[i] for i, s in enumerate(train_pool)}
        vec_of.update({s.source_id: x_test[i] for i, s in enumerate(test_pool)})
        for sel in selectors:
            ranking = rank_text_features(x_train, y_train, sel, args.min_presence)
            for run_idx in range(1, args.runs + 1):
                seed = args.seed + 100_003 * run_idx
                tests, pairs = split_text(train_pool, test_pool, n_test=args.n_test, n_pairs=args.n_pairs, seed=seed)
                ids = {s.source_id for s in tests} | {x.source_id for p in pairs for x in p}
                y_test = np.array([s.label for s in tests])
                for q in qubits:
                    if (1 << (q - 1)) >= x_train.shape[1]:
                        continue
                    k = ranking[: 1 << q]
                    raw = {sid: vec_of[sid][k] for sid in ids}
                    for mode in modes:
                        prep = FeaturePreprocessor(mode).fit(x_train[:, k])
                        vectors = {sid: prep.transform(v) for sid, v in raw.items()}
                        desc = {"backend": "text", "class_mode": "sst2", "preprocess": mode, "scale": "none",
                                "selector": sel, "region": "text", "topology": feat, "nqubits": q,
                                "features": len(k), "n_vertices": ""}
                        for enc in encoders:
                            if "pairs" in protocols:
                                rows.extend(evaluate_pairs(
                                    run=run_idx, descriptor=desc, encoder=enc, vectors=vectors, raw_vectors=raw,
                                    tests=tests, pairs=pairs, simulator=simulator, shots=args.shots, seed=seed,
                                    sampler=args.sampler, unknown_eps=args.unknown_eps,
                                    superposition=args.superposition == "on"
                                    or (args.superposition == "auto" and enc.startswith("qram-")),
                                ))
                            if "all-train" in protocols:
                                rows.extend(evaluate_all_train(
                                    run=run_idx, descriptor=desc, encoder=enc,
                                    train_vectors=np.stack([prep.transform(v) for v in x_train[:, k]]), y_train=y_train,
                                    test_vectors=np.stack([vectors[s.source_id] for s in tests]), y_test=y_test,
                                    raw_train=x_train[:, k], raw_test=np.stack([raw[s.source_id] for s in tests]),
                                    shots=args.shots, seed=seed + q,
                                ))
                    flush()
                LOGGER.info("[SST2] %s/%s run %d/%d completata", feat, sel, run_idx, args.runs)
    LOGGER.info("Completato in %.1f s", time.perf_counter() - t0)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ESPERIMENTO EXTRA (separato dalla tesi): SST-2 con il classificatore a interferenza della tesi",
    )
    p.add_argument("--data-dir", default="data/sst2", help="train.tsv/test.tsv (SST-2) o train.csv/test.csv")
    p.add_argument("--text-features", default="bert", help=f"uno o piu' tra {TEXT_FEATURES}")
    p.add_argument("--bert-model", default="bert-base-uncased", help="nome HuggingFace o cartella locale")
    p.add_argument("--bert-pooling", choices=("mean", "cls"), default="mean")
    p.add_argument("--word-weighting", choices=("sif", "mean"), default="sif", help="pesatura delle parole per glove")
    p.add_argument("--embeddings-cache", default="data/embeddings/cache", help="cartella cache delle feature ('' = nessuna)")
    p.add_argument("--embeddings-file", default=DEFAULT_GLOVE, help="vettori di parole per --text-features glove")
    p.add_argument("--download-glove", type=int, choices=(50, 100, 200, 300), default=None,
                   help="scarica GloVe a quella dimensione in data/embeddings/ e lo usa")
    p.add_argument("--min-presence", type=float, default=0.9, help="soglia per i selettori presence-*")
    p.add_argument("--n-components", type=int, default=256, help="dimensione LSA / vocabolario tfidf")
    p.add_argument("--feature-selector", default="fisher", help=f"uno o piu' tra {TEXT_SELECTORS}")
    p.add_argument("--nqubits", default="1-6", help="es. 1-6, 1-8 o 2,4,6 (max 8); migliori di solito 5-6")
    p.add_argument("--preprocess", default="center", help="none = encoding di Mengoni; center = tesi; anche none,center")
    p.add_argument("--encoders", default="qram-ideal",
                   help="come nella tesi: grover-rudolph, paper-shende, qram-ideal, qram-b<k>, ...")
    p.add_argument("--protocols", default="pairs", help="pairs (come la tesi) e/o all-train (tutto il training via QRAM)")
    p.add_argument("--superposition", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--sampler", choices=("aer", "exact"), default="exact",
                   help="exact: solo per encoder qram-ideal/qram-b<k>, campiona dalle probabilita' esatte")
    p.add_argument("--n-test", type=int, default=50)
    p.add_argument("--n-pairs", type=int, default=100,
                   help="coppie di riferimento (Mengoni: 25). Sul testo 100 migliora WholeSet di ~5 punti")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--unknown-eps", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="risultati_sst2")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.download_glove:
            args.embeddings_file = str(download_glove(args.download_glove))
        return run(args)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        LOGGER.error("Esecuzione interrotta: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
