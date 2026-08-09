from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from agent.tools.SpectralIndexEngine import (
    _compute_spectral_index_impl,
    _qa_raster_impl,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNTIME_DIR = PROJECT_ROOT / "outputs" / "runtime"


def stable_output_path(
    question_id: str,
    index_id: str,
    band_paths: dict[str, str],
    output_dir: str | Path = DEFAULT_RUNTIME_DIR,
) -> Path:
    if output_dir is None:
        output_dir = DEFAULT_RUNTIME_DIR
    digest = hashlib.sha1(
        (question_id + index_id + "|".join(sorted(map(str, band_paths.values())))).encode("utf-8")
    ).hexdigest()[:12]
    return Path(output_dir) / f"{question_id}_{digest}_{index_id}.tif"


def compute_index_for_question(
    question_id: str,
    index_id: str,
    band_paths: dict[str, str],
    params: dict[str, Any] | None = None,
    output_dir: str | Path = DEFAULT_RUNTIME_DIR,
) -> dict[str, Any]:
    if output_dir is None:
        output_dir = DEFAULT_RUNTIME_DIR
    output_path = stable_output_path(question_id, index_id, band_paths, output_dir=output_dir)
    return _compute_spectral_index_impl(
        index_id=index_id,
        band_paths=band_paths,
        output_path=str(output_path),
        params=params or {},
    )


def summarize_output_raster(path: str | Path) -> dict[str, Any]:
    return _qa_raster_impl(str(path))


def raster_semantics(
    raster_path: str | Path,
    domain: str,
    index_id: str,
) -> dict[str, Any]:
    with rasterio.open(raster_path) as src:
        arr = src.read(1).astype("float32")
        nodata = src.nodata
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    finite = np.isfinite(arr)
    if not finite.any():
        return {
            "target_ratio": 0.0,
            "threshold": None,
            "threshold_direction": "none",
            "target_label": "no-valid-pixels",
            "dominant_quadrant": "not available",
            "quadrant_scores": {},
        }
    threshold, direction, target_label = threshold_rule(domain, index_id, arr)
    if direction == "greater":
        target_mask = finite & (arr > threshold)
    elif direction == "less":
        target_mask = finite & (arr < threshold)
    else:
        target_mask = finite & (arr > np.nanmean(arr))
    target_ratio = float(target_mask.sum() / finite.sum()) if finite.sum() else 0.0
    quadrant_scores = quadrant_target_scores(target_mask, finite)
    dominant = max(quadrant_scores, key=quadrant_scores.get) if quadrant_scores else "not available"
    return {
        "target_ratio": target_ratio,
        "threshold": float(threshold) if threshold is not None else None,
        "threshold_direction": direction,
        "target_label": target_label,
        "dominant_quadrant": dominant,
        "quadrant_scores": quadrant_scores,
    }


def threshold_rule(domain: str, index_id: str, arr: Any) -> tuple[float, str, str]:
    domain = (domain or "").lower()
    if domain == "water":
        return 0.0, "greater", "water-like"
    if domain == "vegetation":
        return 0.3, "greater", "high-vegetation"
    if domain == "urban":
        return 0.0, "greater", "built-up-like"
    if domain == "snow":
        return 0.4, "greater", "snow-like"
    if domain == "burn" and index_id in {"NBR", "NBR2", "NBRSWIR", "NBRplus"}:
        return 0.1, "less", "burn-disturbance-like"
    if domain == "burn":
        return float(np.nanpercentile(arr, 75)), "greater", "burn-sensitive high-response"
    if domain == "radar":
        return float(np.nanpercentile(arr, 75)), "greater", "radar high-response"
    return float(np.nanmean(arr)), "greater", "high-response"


def quadrant_target_scores(target_mask: Any, finite_mask: Any) -> dict[str, float]:
    h, w = target_mask.shape
    mid_h = h // 2
    mid_w = w // 2
    windows = {
        "upper-left": (slice(0, mid_h), slice(0, mid_w)),
        "upper-right": (slice(0, mid_h), slice(mid_w, w)),
        "lower-left": (slice(mid_h, h), slice(0, mid_w)),
        "lower-right": (slice(mid_h, h), slice(mid_w, w)),
    }
    scores = {}
    for name, window in windows.items():
        finite = finite_mask[window]
        scores[name] = float(target_mask[window].sum() / finite.sum()) if finite.sum() else 0.0
    return scores
