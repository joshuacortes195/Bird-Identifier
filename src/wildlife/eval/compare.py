"""Math for comparing two models on the same photos. NumPy only, so it runs anywhere."""

from __future__ import annotations

import math

import numpy as np

Z95 = 1.96  # 95% confidence


def wilson_interval(hits: int, n: int) -> tuple[float, float]:
    # 95% range for an accuracy, holds up better than plus or minus when it's near 0 or 1
    if n == 0:
        raise ValueError("need at least one photo")
    p = hits / n
    denom = 1 + Z95**2 / n
    mid = (p + Z95**2 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2)) / denom
    return mid - half, mid + half


def top_k_hits(logits: np.ndarray, targets: np.ndarray, k: int) -> np.ndarray:
    # true for every photo where the right bird is in the top k
    top = np.argsort(-logits, axis=1)[:, :k]
    return (top == targets[:, None]).any(axis=1)


def accuracy_report(logits: np.ndarray, targets: np.ndarray) -> dict:
    # top 1 and top 5 for one model, each with its range
    out: dict = {}
    for k in (1, 5):
        hits = int(top_k_hits(logits, targets, k).sum())
        low, high = wilson_interval(hits, len(targets))
        out[f"top{k}"] = {"accuracy": hits / len(targets), "low95": low, "high95": high}
    return out


def paired_difference(
    small: np.ndarray, full: np.ndarray, targets: np.ndarray, k: int = 1
) -> dict[str, float]:
    # small model minus full model on the same photos, with its 95% margin
    diff = top_k_hits(small, targets, k).astype(float) - top_k_hits(full, targets, k)
    n = len(diff)
    margin = Z95 * float(diff.std(ddof=1)) / math.sqrt(n) if n > 1 else float("nan")
    return {"difference": float(diff.mean()), "margin95": margin}
