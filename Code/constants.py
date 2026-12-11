from __future__ import annotations

from pathlib import Path
import logging

# mapping actually used by the ckextended.csv supplied with the thesis project
CSV_EMOTIONS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
    7: "Contempt",
}
EMOTION_IDS = tuple(CSV_EMOTIONS)
HAPPY_LABEL = 3
SAD_LABEL = 4

SHOTS = 1024
MAX_DATA_QUBITS = 8
REGIONS = ("face", "mouth", "half-mouth")
TOPOLOGIES = ("complete", "meshed")
EXPERIMENTS = ("extended", "mengoni-like")
LANDMARK_BACKENDS = ("dlib", "mediapipe")
CLASS_MODES = ("happy-sad-only", "macro-binary")
FEATURE_SELECTORS = ("variance", "presence-variance", "fisher", "presence-fisher")
DEFAULT_MIN_PRESENCE = 0.9
PERIMETER_EXCLUSIONS = ("none", "hull-edges", "hull-vertices")
PROTOCOLS = ("SingleFace", "WholeSet")
# preprocessing dei pesi degli archi prima dell'amplitude encoding
PREPROCESS_MODES = ("none", "center", "standardize")
SCALE_MODES = ("none", "interocular")

# dlib's conventional 68-point layout: mouth is 48..67 inclusive
DLIB_FACE_LANDMARKS = 68
DLIB_MOUTH_SLICE = slice(48, 68)
DLIB_MOUTH_COUNT = 20

# mengoni-like protocol
DEFAULT_VERTEX_COUNTS = (4, 6, 8, 10, 12, 14, 16, 18, 20)
DEFAULT_VERTEX_SUBSETS = 20
DEFAULT_N_TEST = 10
DEFAULT_N_PAIRS = 25
DEFAULT_UNKNOWN_EPS = 1e-3

DEFAULT_BASIS_GATES = ("u", "cx")
DEFAULT_FIDELITY_TOL = 1e-9

# the thesis experiment does not require the historical Shende implementation
ENCODERS = (
    "grover-rudolph",
    "grover-rudolph-mcry",
    "qiskit-isometry",
    "paper-shende",
    "low-depth",
    "qram",
    "qram-ideal",
)
IMPLEMENTED_ENCODERS = ("grover-rudolph", "grover-rudolph-mcry", "qiskit-isometry", "paper-shende", "qram-ideal")
ENCODER_ALIASES = {
    "gr": "grover-rudolph",
    "stateprep": "qiskit-isometry",
    "shende": "paper-shende",
    "qram-oracle": "qram-ideal",
}

LOGGER = logging.getLogger("tesi")


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]
