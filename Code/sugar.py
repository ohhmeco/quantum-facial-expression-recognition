from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Iterable

from .constants import LOGGER


def setup_logging(output_dir: Path, verbose: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.handlers.clear()
    LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(output_dir / "pipeline_execution.log", "w", encoding="utf-8"),
    ):
        handler.setFormatter(fmt)
        LOGGER.addHandler(handler)
    logging.getLogger("qiskit").setLevel(logging.WARNING)


def majority_vote(votes: Iterable[int | None], *, unknown_as_sad: bool = True) -> int | None:
    """wholeSet vote"""
    happy = 0
    sad = 0
    for v in votes:
        if v == 1:
            happy += 1
        elif v == 0 or unknown_as_sad:
            sad += 1
    if happy == sad:
        return None
    return int(happy > sad)


def accuracy(predictions: Iterable[int | None], targets: Iterable[int]) -> float:
    p = list(predictions)
    y = list(targets)
    if len(p) != len(y):
        raise ValueError("prediction/target length mismatch")
    if not y:
        return float("nan")
    return sum(a == b for a, b in zip(p, y)) / len(y)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_int_list(spec: str) -> tuple[int, ...]:
    values = tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    if not values:
        raise ValueError("Lista interi vuota")
    return values
