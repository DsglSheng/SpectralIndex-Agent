from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import spyndex
try:
    from fastmcp import FastMCP
except ModuleNotFoundError:
    class FastMCP:  # type: ignore[no-redef]
        def tool(self, *args: Any, **kwargs: Any):
            def decorator(func):
                return func
            return decorator

        def run(self) -> None:
            raise RuntimeError("fastmcp is required to run SpectralIndexEngine as an MCP server.")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.indices_agent.memory import SpectralIndexMemory, clean_text
from agent.indices_agent.planner import KGPlanner
from agent.indices_agent.tool_registry import normalize_band_key
from agent.indices_agent.verifier import ScientificVerifier


mcp = FastMCP()
parser = argparse.ArgumentParser()
parser.add_argument("--temp_dir", type=str, default=str(PROJECT_ROOT / "outputs" / "runtime"))
parser.add_argument(
    "--kg_path",
    type=str,
    default=str(PROJECT_ROOT / "knowledge_graph" / "data" / "spectral_index_kg.json"),
)
args, unknown = parser.parse_known_args()

TEMP_DIR = Path(args.temp_dir)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
MEMORY = SpectralIndexMemory(args.kg_path)
PLANNER = KGPlanner(MEMORY)
VERIFIER = ScientificVerifier(MEMORY)


def _jsonish(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return value
    return value


def _output_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return TEMP_DIR / path


def _read_single_band(path: str) -> tuple[np.ndarray, dict[str, Any]]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nodata = src.nodata
        profile = src.profile.copy()
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    return arr, profile


def _write_result(result: np.ndarray, profile: dict[str, Any], output_path: str) -> str:
    out_path = _output_path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(dtype=rasterio.float32, nodata=-9999, count=1, compress="lzw")
    result = np.asarray(result, dtype=np.float32)
    result = np.where(np.isfinite(result), result, out_profile["nodata"]).astype(np.float32)
    with rasterio.open(out_path, "w", **out_profile) as dst:
        dst.write(result, 1)
    return str(out_path)


def _qa_array(arr: np.ndarray) -> dict[str, Any]:
    finite = np.isfinite(arr)
    valid_count = int(finite.sum())
    total_count = int(arr.size)
    if valid_count == 0:
        return {
            "valid_count": 0,
            "total_count": total_count,
            "valid_ratio": 0.0,
            "finite_min": None,
            "finite_max": None,
            "finite_mean": None,
            "finite_std": None,
        }
    values = arr[finite]
    return {
        "valid_count": valid_count,
        "total_count": total_count,
        "valid_ratio": round(valid_count / total_count, 6) if total_count else 0.0,
        "finite_min": float(np.nanmin(values)),
        "finite_max": float(np.nanmax(values)),
        "finite_mean": float(np.nanmean(values)),
        "finite_std": float(np.nanstd(values)),
    }


def _prepare_band_paths(index_id: str, band_paths: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    card = MEMORY.get_index_card(index_id)
    if not card:
        raise ValueError(f"Unknown spectral index: {index_id}")

    normalized_to_path = {}
    for key, path in (band_paths or {}).items():
        normalized = normalize_band_key(key)
        if normalized:
            normalized_to_path[normalized] = path

    resolved = {}
    missing = []
    required_bands = list(card.get("required_bands", []))
    if not required_bands:
        formula = card.get("formula") or ""
        for token in sorted(set(re.findall(r"\b[A-Za-z][A-Za-z0-9]*\b", formula))):
            normalized = normalize_band_key(token)
            if normalized and normalized in normalized_to_path:
                required_bands.append({"symbol": token, "common_name": normalized})

    for band in required_bands:
        symbol = clean_text(band.get("symbol"))
        preferred_key = normalize_band_key(symbol) or normalize_band_key(band.get("common_name"))
        path = None
        for candidate in [symbol, preferred_key, band.get("common_name"), band.get("long_name")]:
            candidate_key = normalize_band_key(candidate)
            if candidate_key and candidate_key in normalized_to_path:
                path = normalized_to_path[candidate_key]
                break
        if path:
            resolved[symbol] = path
        else:
            missing.append(preferred_key or symbol)
    return resolved, sorted(set(missing))


def _parameter_kwargs(index_id: str, params: dict[str, Any] | None) -> dict[str, Any]:
    params = params or {}
    card = MEMORY.get_index_card(index_id) or {}
    out = {}
    for parameter in card.get("parameters", []) or []:
        name = parameter.get("name")
        if not name:
            continue
        if name in params:
            out[name] = params[name]
        elif parameter.get("default") is not None:
            out[name] = parameter.get("default")
    for key, value in params.items():
        out.setdefault(key, value)
    return out


def _compute_array(index_id: str, band_paths: dict[str, str], params: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    resolved_paths, missing = _prepare_band_paths(index_id, band_paths)
    if missing:
        raise ValueError(f"Missing required bands for {index_id}: {', '.join(missing)}")

    arrays = {}
    profile = None
    shape = None
    for symbol, path in resolved_paths.items():
        arr, band_profile = _read_single_band(path)
        if shape is None:
            shape = arr.shape
            profile = band_profile
        elif arr.shape != shape:
            raise ValueError(
                f"Band shape mismatch for {index_id}: expected {shape}, got {arr.shape} for {symbol}"
            )
        arrays[symbol] = arr

    kwargs = {**arrays, **_parameter_kwargs(index_id, params)}
    result = spyndex.computeIndex(index=index_id, **kwargs)
    return np.asarray(result, dtype=np.float32), profile or {}


def _compute_spectral_index_impl(
    index_id: str,
    band_paths: dict[str, str] | str,
    output_path: str,
    params: dict[str, Any] | str | None = None,
) -> dict[str, Any]:
    band_paths = _jsonish(band_paths)
    params = _jsonish(params) or {}
    try:
        if not isinstance(band_paths, dict):
            raise ValueError("band_paths must be a dictionary.")
        result, profile = _compute_array(index_id, band_paths, params=params if isinstance(params, dict) else {})
        saved_path = _write_result(result, profile, output_path)
        qa = _qa_array(result)
        qa_check = VERIFIER.verify_raster_stats(qa)
        return {
            "ok": True,
            "index_id": index_id,
            "output_path": saved_path,
            "message": f"Result saved at {saved_path}",
            "qa": qa,
            "scientific_verification": qa_check,
        }
    except Exception as exc:
        return {
            "ok": False,
            "index_id": index_id,
            "error": str(exc),
        }


def _compute_batch_spectral_index_impl(
    index_id: str,
    scene_band_paths: list[dict[str, str]] | str,
    output_paths: list[str] | str,
    params: dict[str, Any] | str | None = None,
) -> list[dict[str, Any]]:
    scene_band_paths = _jsonish(scene_band_paths)
    output_paths = _jsonish(output_paths)
    params = _jsonish(params) or {}
    if not isinstance(scene_band_paths, list):
        return [{"ok": False, "index_id": index_id, "error": "scene_band_paths must be a list."}]
    if not isinstance(output_paths, list):
        return [{"ok": False, "index_id": index_id, "error": "output_paths must be a list."}]
    results = []
    for idx, (band_paths, output_path) in enumerate(zip(scene_band_paths, output_paths), start=1):
        results.append(
            _compute_spectral_index_impl(
                index_id=index_id,
                band_paths=band_paths,
                output_path=output_path,
                params=params if isinstance(params, dict) else {},
            )
        )
        results[-1]["scene_index"] = idx
    return results


def _qa_raster_impl(image_path: str) -> dict[str, Any]:
    try:
        arr, _ = _read_single_band(image_path)
        stats = _qa_array(arr)
        return {
            "ok": True,
            "image_path": image_path,
            "qa": stats,
            "scientific_verification": VERIFIER.verify_raster_stats(stats),
        }
    except Exception as exc:
        return {"ok": False, "image_path": image_path, "error": str(exc)}


def _verify_spectral_index_plan_impl(
    index_id: str,
    scene_band_paths: dict[str, str] | list[dict[str, str]] | str | None = None,
    selected_tool_names: list[str] | str | None = None,
) -> dict[str, Any]:
    scene_band_paths = _jsonish(scene_band_paths) or {}
    selected_tool_names = _jsonish(selected_tool_names) or []
    if isinstance(selected_tool_names, str):
        selected_tool_names = [selected_tool_names]
    return VERIFIER.verify_plan(index_id, scene_band_paths, selected_tool_names)


@mcp.tool(description="""
Search SI-KG for spectral indices by task description, index name, domain, physical meaning, or paper metadata.

Parameters:
    query (str): Natural-language task or index name.
    domain (str | None): Optional application domain such as vegetation, water, burn, soil, urban, snow, radar.
    top_k (int): Number of candidates to return.

Returns:
    list[dict]: Ranked SI-KG index candidates with formula, required bands, scenarios, and paper source.
""")
def search_spectral_indices(query: str, domain: str | None = None, top_k: int = 8) -> list[dict[str, Any]]:
    return MEMORY.search(query=query, domain=domain, top_k=top_k)


@mcp.tool(description="""
Return a compact SI-KG card for one spectral index, including formula, bands, domain, scenarios, constraints, and paper source.
""")
def get_spectral_index_card(index_id: str) -> dict[str, Any]:
    card = MEMORY.concise_card(index_id)
    if not card:
        return {"ok": False, "error": f"Unknown spectral index: {index_id}"}
    return {"ok": True, **card}


@mcp.tool(description="""
Create a knowledge-grounded plan for a spectral-index remote sensing task.

The plan selects or disambiguates an index using SI-KG, lists required bands, suggests the execution tools, and reports missing bands when scene_band_paths are provided.
""")
def plan_spectral_index_task(
    question: str,
    scene_band_paths: dict[str, str] | list[dict[str, str]] | str | None = None,
    metadata: dict[str, Any] | str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    scene_band_paths = _jsonish(scene_band_paths) or {}
    metadata = _jsonish(metadata) or {}
    available_bands = set()
    if isinstance(scene_band_paths, dict):
        available_bands = {normalize_band_key(key) for key in scene_band_paths.keys()}
    elif isinstance(scene_band_paths, list):
        for item in scene_band_paths:
            if isinstance(item, dict):
                available_bands.update(normalize_band_key(key) for key in item.keys())
    return PLANNER.plan(
        question_text=question,
        available_band_keys=available_bands,
        metadata=metadata if isinstance(metadata, dict) else {},
        top_k=top_k,
    )


@mcp.tool(description="""
Compute one spectral index from a schema-style band path dictionary.

Use exact case-sensitive index_id values from SI-KG, for example MSR705 and mSR705 are different indices.
band_paths may use ASI symbols (N, R, S1), common keys (nir, red, swir1), or benchmark scene keys.
""")
def compute_spectral_index(
    index_id: str,
    band_paths: dict[str, str] | str,
    output_path: str,
    params: dict[str, Any] | str | None = None,
) -> dict[str, Any]:
    return _compute_spectral_index_impl(index_id, band_paths, output_path, params=params)


@mcp.tool(description="""
Batch-compute one case-sensitive spectral index for multiple scenes.

scene_band_paths is a list of dictionaries. Each dictionary maps band keys such as nir/red/swir1 to raster paths.
output_paths is a list of relative or absolute output GeoTIFF paths.
""")
def compute_batch_spectral_index(
    index_id: str,
    scene_band_paths: list[dict[str, str]] | str,
    output_paths: list[str] | str,
    params: dict[str, Any] | str | None = None,
) -> list[dict[str, Any]]:
    return _compute_batch_spectral_index_impl(index_id, scene_band_paths, output_paths, params=params)


@mcp.tool(description="""
Inspect a raster output for scientific QA: valid ratio, min, max, mean, and warnings for all-NaN or extreme values.
""")
def qa_raster(image_path: str) -> dict[str, Any]:
    return _qa_raster_impl(image_path)


@mcp.tool(description="""
Verify whether a planned spectral-index computation is scientifically executable with the available bands and selected tools.
""")
def verify_spectral_index_plan(
    index_id: str,
    scene_band_paths: dict[str, str] | list[dict[str, str]] | str | None = None,
    selected_tool_names: list[str] | str | None = None,
) -> dict[str, Any]:
    return _verify_spectral_index_plan_impl(index_id, scene_band_paths, selected_tool_names)


if __name__ == "__main__":
    mcp.run()
