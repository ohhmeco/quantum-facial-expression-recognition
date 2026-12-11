from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import (
    CLASS_MODES,
    CSV_EMOTIONS,
    DLIB_MOUTH_SLICE,
    EMOTION_IDS,
    HAPPY_LABEL,
    LANDMARK_BACKENDS,
    LOGGER,
    SAD_LABEL,
)


@dataclass
class FaceSample:
    """one CSV image plus landmarks extracted by the selected backend"""

    source_id: int
    label: int
    face_points: np.ndarray
    mouth_points: np.ndarray
    image: np.ndarray
    backend: str
    edges_cache: dict[tuple[str, tuple[int, ...]], tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )

    @property
    def sample_id(self) -> str:
        return str(self.source_id)

    @property
    def subject_id(self) -> str:
        # the Kaggle-style CSV contains no subject identity
        return "unknown"


@dataclass
class DetectionReport:
    backend: str
    total_rows: int
    valid_rows: int
    failures: dict[str, int]
    valid_by_label: dict[int, int]

    def rows(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        labels = sorted(set(EMOTION_IDS) | set(self.valid_by_label))
        for label in labels:
            out.append({
                "backend": self.backend,
                "label": label,
                "emotion": CSV_EMOTIONS.get(label, "Unknown"),
                "valid": int(self.valid_by_label.get(label, 0)),
                "total_rows": self.total_rows,
                "valid_rows": self.valid_rows,
            })
        for reason, count in sorted(self.failures.items()):
            out.append({
                "backend": self.backend,
                "label": "",
                "emotion": f"FAIL:{reason}",
                "valid": int(count),
                "total_rows": self.total_rows,
                "valid_rows": self.valid_rows,
            })
        return out


def _label_column(df: pd.DataFrame) -> str:
    col = next(
        (x for x in ("label", "emotion", "class", "expression", "target", "emotion_label") if x in df.columns),
        None,
    )
    if col is None:
        raise ValueError("Etichette autentiche assenti nel CSV")
    return col


def _read_csv_image(row: pd.Series) -> np.ndarray:
    pix = np.fromstring(str(row["pixels"]), sep=" ", dtype=np.float64)
    side = int(round(np.sqrt(pix.size)))
    if side * side != pix.size:
        raise ValueError(f"Numero pixel non quadrato: {pix.size}")
    return np.clip(pix, 0, 255).astype(np.uint8).reshape((side, side))


def _largest_rect(rects):
    return max(rects, key=lambda r: max(0, r.right() - r.left()) * max(0, r.bottom() - r.top()))


def _load_dlib_samples(
    df: pd.DataFrame,
    label_col: str,
    model_path: Path,
    *,
    target_size: int,
    detector_upsamples: int,
    fallback_full_frame: bool,
    max_images: int | None,
) -> tuple[list[FaceSample], DetectionReport]:
    try:
        import cv2
        import dlib
    except ImportError as exc:
        raise RuntimeError("Backend dlib richiede dlib e opencv-python") from exc

    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Predictor dlib non trovato: {model_path}")
    if target_size < 48:
        raise ValueError("--dlib-target-size deve essere >=48")

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(model_path))
    failures = Counter()
    valid_by_label = Counter()
    samples: list[FaceSample] = []

    iterable = df.iloc[:max_images] if max_images else df
    for row_no, (idx, row) in enumerate(iterable.iterrows(), start=1):
        if row_no == 1 or row_no % 100 == 0 or row_no == len(iterable):
            LOGGER.info("[DLIB] %d/%d | validi=%d | scarti=%d", row_no, len(iterable), len(samples), sum(failures.values()))
        try:
            label = int(row[label_col])
            if label not in CSV_EMOTIONS:
                failures["unknown_label"] += 1
                continue
            image = _read_csv_image(row)
            h, w = image.shape
            if target_size != w or target_size != h:
                resized = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
            else:
                resized = image
            rects = detector(resized, detector_upsamples)
            if len(rects):
                rect = _largest_rect(rects)
            elif fallback_full_frame:
                # useful diagnostic for tightly cropped 48x48 fer images
                margin = max(1, int(round(0.02 * target_size)))
                rect = dlib.rectangle(margin, margin, target_size - margin - 1, target_size - margin - 1)
                failures["detector_fallback_used"] += 1
            else:
                failures["face_not_detected"] += 1
                continue

            shape = predictor(resized, rect)
            if shape.num_parts != 68:
                failures["not_68_landmarks"] += 1
                continue
            scale_x = w / float(target_size)
            scale_y = h / float(target_size)
            face = np.asarray(
                [(shape.part(i).x * scale_x, shape.part(i).y * scale_y) for i in range(68)],
                dtype=np.float64,
            )
            mouth = face[DLIB_MOUTH_SLICE].copy()
            if not np.all(np.isfinite(face)):
                failures["non_finite"] += 1
                continue
            samples.append(FaceSample(int(idx), label, face, mouth, image, "dlib"))
            valid_by_label[label] += 1
        except Exception as exc:
            failures["generic_error"] += 1
            LOGGER.debug("DLIB sample %s scartato: %s", idx, exc)

    report = DetectionReport("dlib", len(iterable), len(samples), dict(failures), dict(valid_by_label))
    return samples, report


def _load_mediapipe_samples(
    df: pd.DataFrame,
    label_col: str,
    model_path: Path,
    *,
    target_size: int,
    max_images: int | None,
) -> tuple[list[FaceSample], DetectionReport]:
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise RuntimeError("Backend mediapipe richiede mediapipe e opencv-python") from exc

    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Modello MediaPipe non trovato: {model_path}")
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        output_face_blendshapes=False,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    mouth_ids = sorted({k for conn in vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS for k in (conn.start, conn.end)})
    failures = Counter()
    valid_by_label = Counter()
    samples: list[FaceSample] = []
    iterable = df.iloc[:max_images] if max_images else df
    try:
        for row_no, (idx, row) in enumerate(iterable.iterrows(), start=1):
            if row_no == 1 or row_no % 100 == 0 or row_no == len(iterable):
                LOGGER.info("[MEDIAPIPE] %d/%d | validi=%d | scarti=%d", row_no, len(iterable), len(samples), sum(failures.values()))
            try:
                label = int(row[label_col])
                if label not in CSV_EMOTIONS:
                    failures["unknown_label"] += 1
                    continue
                image = _read_csv_image(row)
                h, w = image.shape
                resized = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_CUBIC) if target_size != w else image
                rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
                detection = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not detection.face_landmarks or len(detection.face_landmarks[0]) < 468:
                    failures["face_not_detected"] += 1
                    continue
                lm = detection.face_landmarks[0]
                face = np.asarray([(lm[i].x * w, lm[i].y * h) for i in range(468)], dtype=np.float64)
                mouth = face[np.asarray(mouth_ids, dtype=np.int32)]
                if not np.all(np.isfinite(face)):
                    failures["non_finite"] += 1
                    continue
                samples.append(FaceSample(int(idx), label, face, mouth, image, "mediapipe"))
                valid_by_label[label] += 1
            except Exception as exc:
                failures["generic_error"] += 1
                LOGGER.debug("MediaPipe sample %s scartato: %s", idx, exc)
    finally:
        detector.close()
    report = DetectionReport("mediapipe", len(iterable), len(samples), dict(failures), dict(valid_by_label))
    return samples, report


def load_csv_samples(
    csv_path: Path,
    *,
    backend: str,
    dlib_model: Path | None = None,
    mediapipe_model: Path | None = None,
    target_size: int = 192,
    detector_upsamples: int = 1,
    fallback_full_frame: bool = False,
    max_images: int | None = None,
) -> tuple[list[FaceSample], DetectionReport]:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV non trovato: {csv_path}")
    if backend not in LANDMARK_BACKENDS:
        raise ValueError(f"Backend ammessi: {LANDMARK_BACKENDS}")
    df = pd.read_csv(csv_path)
    if "pixels" not in df.columns:
        raise ValueError("Il CSV deve contenere la colonna pixels")
    label_col = _label_column(df)
    if backend == "dlib":
        if dlib_model is None:
            raise ValueError("--dlib-model richiesto con backend dlib")
        return _load_dlib_samples(
            df, label_col, Path(dlib_model), target_size=target_size,
            detector_upsamples=detector_upsamples,
            fallback_full_frame=fallback_full_frame, max_images=max_images,
        )
    if mediapipe_model is None:
        raise ValueError("--mediapipe-model richiesto con backend mediapipe")
    return _load_mediapipe_samples(
        df, label_col, Path(mediapipe_model), target_size=target_size, max_images=max_images,
    )


def binary_target(sample: FaceSample, class_mode: str, positive_emotions: frozenset[int]) -> int:
    if class_mode == "happy-sad-only":
        if sample.label not in (HAPPY_LABEL, SAD_LABEL):
            raise ValueError("Campione non Happy/Sad in happy-sad-only")
        return int(sample.label == HAPPY_LABEL)
    if class_mode == "macro-binary":
        return int(sample.label in positive_emotions)
    raise ValueError(f"class_mode sconosciuto: {class_mode}")


def filter_for_classification(
    samples: list[FaceSample],
    *,
    class_mode: str,
    positive_emotions: frozenset[int],
) -> list[FaceSample]:
    if class_mode not in CLASS_MODES:
        raise ValueError(f"class_mode ammessi: {CLASS_MODES}")
    if class_mode == "happy-sad-only":
        out = [s for s in samples if s.label in (HAPPY_LABEL, SAD_LABEL)]
    else:
        out = list(samples)
    if not out:
        raise ValueError("Nessun campione dopo il filtro classi")
    counts = Counter(binary_target(s, class_mode, positive_emotions) for s in out)
    if counts[0] == 0 or counts[1] == 0:
        raise ValueError(f"Manca una macroclasse: {dict(counts)}")
    LOGGER.info("Classificazione: mode=%s | class0=%d class1=%d", class_mode, counts[0], counts[1])
    return out


def split_binary_pool(
    samples: list[FaceSample],
    *,
    class_mode: str,
    positive_emotions: frozenset[int],
    n_test: int,
    n_pairs: int,
    seed: int,
) -> tuple[list[FaceSample], list[FaceSample], list[tuple[FaceSample, FaceSample]]]:
    """balanced test set + sampled (negative, positive) reference pairs"""
    if n_test < 2 or n_pairs < 1:
        raise ValueError("n_test>=2 e n_pairs>=1")
    rng = np.random.default_rng(seed)
    neg = [s for s in samples if binary_target(s, class_mode, positive_emotions) == 0]
    pos = [s for s in samples if binary_target(s, class_mode, positive_emotions) == 1]
    n0 = n_test // 2
    n1 = n_test - n0
    if len(neg) <= n0 or len(pos) <= n1:
        raise ValueError("Campioni insufficienti per test bilanciato e training residuo")
    test0 = list(rng.choice(neg, size=n0, replace=False))
    test1 = list(rng.choice(pos, size=n1, replace=False))
    tests = test0 + test1
    rng.shuffle(tests)
    test_ids = {s.source_id for s in tests}
    train = [s for s in samples if s.source_id not in test_ids]
    train0 = [s for s in train if binary_target(s, class_mode, positive_emotions) == 0]
    train1 = [s for s in train if binary_target(s, class_mode, positive_emotions) == 1]
    total_pairs = len(train0) * len(train1)
    if total_pairs < n_pairs:
        raise ValueError(f"Solo {total_pairs} coppie train disponibili, richieste {n_pairs}")
    chosen = rng.choice(total_pairs, size=n_pairs, replace=False)
    pairs = [(train0[int(k) // len(train1)], train1[int(k) % len(train1)]) for k in chosen]
    LOGGER.info("Split: train=%d test=%d (neg=%d,pos=%d) pairs=%d", len(train), len(tests), n0, n1, len(pairs))
    return train, tests, pairs


def save_landmark_previews(samples: list[FaceSample], output_dir: Path, per_class: int = 1) -> None:
    if per_class <= 0:
        return
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Preview landmark richiede opencv-python") from exc
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    used = defaultdict(int)
    for sample in samples:
        if used[sample.label] >= per_class:
            continue
        img = cv2.cvtColor(sample.image, cv2.COLOR_GRAY2BGR)
        for i, (x, y) in enumerate(sample.face_points):
            radius = 1
            cv2.circle(img, (int(round(x)), int(round(y))), radius, (0, 0, 255), -1)
            if sample.backend == "dlib" and i in (48, 54, 60, 64, 67):
                cv2.putText(img, str(i), (int(round(x)) + 1, int(round(y)) - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.18, (255, 255, 255), 1, cv2.LINE_AA)
        scale = max(4, 384 // max(img.shape))
        big = cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
        name = f"{sample.backend}_class{sample.label}_{CSV_EMOTIONS.get(sample.label,'unknown')}_id{sample.source_id}.png"
        cv2.imwrite(str(output_dir / name), big)
        used[sample.label] += 1
