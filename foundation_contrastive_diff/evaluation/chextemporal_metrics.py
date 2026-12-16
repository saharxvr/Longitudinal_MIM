"""Map-level gold-box grounding metrics, not a validated paper reproduction.

Inputs must already share verified image geometry. No resizing, sign selection,
box rasterization, or target-dependent cropping is performed here. The paper
does not specify its tie handling or CNR formula, so these conventions must be
checked against author outputs before comparing published headline values.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

METRIC_CONVENTIONS = {
    "paper_reproduction_verified": False,
    "normalization": "per-map min-max; constant maps become zero",
    "auroc_ties": "average ranks",
    "pointing_ties": "uniform random choice among maximum-score pixels, reported as expected hit",
    "area_matching": "exact gold-box union area; equal scores ordered by row-major index",
    "cnr": "abs(mean_inside - mean_outside) / sqrt(var_inside + var_outside), ddof=0",
    "undefined_metrics": "null with an explicit reason",
}


def grounding_metrics(scores, reference):
    """Score one class-conditioned map against a nonempty, non-full boolean mask.

    The mask is the union of the relevant expert boxes in the evaluation frame.
    Raw signed maps must be converted into a declared class/direction evidence
    map upstream. These metrics do not measure clinical progression prediction.
    """
    scores = np.asarray(scores)
    reference = np.asarray(reference)
    if scores.ndim != 2 or scores.shape != reference.shape or reference.dtype != np.bool_:
        raise ValueError("Expected matching 2D scores and a boolean reference mask")
    if not np.issubdtype(scores.dtype, np.number) or np.iscomplexobj(scores):
        raise ValueError("Scores must be real numbers")
    scores = scores.astype(np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    target_area = int(reference.sum())
    pixels = reference.size
    if not 0 < target_area < pixels:
        raise ValueError("Box reference must contain both foreground and background pixels")

    values, labels = scores.ravel(), reference.ravel()
    ranks = rankdata(values, method="average")
    auroc = ((ranks[labels].sum() - target_area * (target_area + 1) / 2)
             / (target_area * (pixels - target_area)))
    maxima = values == values.max()
    pointing = float(labels[maxima].mean())

    # Stable sorting makes cutoff ties reproducible, but this is not author-confirmed.
    order = np.argsort(-values, kind="stable")
    intersection = int(labels[order[:target_area]].sum())
    iou = intersection / (2 * target_area - intersection)
    cutoff_tied = bool(values[order[target_area - 1]] == values[order[target_area]])

    low, high = float(values.min()), float(values.max())
    constant = high == low
    normalized = np.zeros_like(values) if constant else (values - low) / (high - low)
    if not np.isfinite(normalized).all():
        raise ValueError("Map dynamic range is too large for safe min-max normalization")
    inside, outside = normalized[labels], normalized[~labels]
    difference = float(inside.mean() - outside.mean())
    noise = float(np.sqrt(inside.var() + outside.var()))
    energy = float(normalized.sum())
    undefined = {}
    if noise == 0:
        undefined["cnr"] = "Zero within-region variance; CNR has a zero denominator"
        undefined["signed_contrast"] = undefined["cnr"]
    if energy == 0:
        undefined["energy_in_box"] = "Constant map has zero energy after min-max normalization"

    return dict(
        pixel_auroc=float(auroc), pointing_accuracy=pointing,
        area_matched_iou=float(iou), cnr=abs(difference) / noise if noise else None,
        signed_contrast=difference / noise if noise else None,
        energy_in_box=float(inside.sum() / energy) if energy else None,
        random_pointing_baseline=target_area / pixels,
        target_pixels=target_area, total_pixels=pixels,
        constant_map=constant, maximum_ties=int(maxima.sum()),
        area_cutoff_tied=cutoff_tied, undefined_metrics=undefined,
    )
