from __future__ import annotations

import re
from typing import Any

from .memory import SpectralIndexMemory, clean_text, normalize_identifier


DOMAIN_TO_SERVER = {
    "vegetation": "VegetationIndex",
    "water": "WaterIndex",
    "radar": "RadarIndex",
    "snow": "SnowIndex",
    "soil": "SoilIndex",
    "urban": "UrbanIndex",
    "burn": "BurnIndex",
    "kernel": "KernelIndex",
    "clouds": "SpectralIndexEngine",
}

SYMBOL_TO_BAND_KEY = {
    "A": "coastal",
    "B": "blue",
    "B1": "blue",
    "B2": "blue",
    "G": "green",
    "G1": "green",
    "R": "red",
    "RE1": "red_edge1",
    "RE2": "red_edge2",
    "RE3": "red_edge3",
    "N": "nir",
    "N2": "nir2",
    "S1": "swir1",
    "S2": "swir2",
    "T": "thermal",
    "T1": "thermal",
    "T2": "thermal2",
    "VV": "vv",
    "VH": "vh",
    "HH": "hh",
    "HV": "hv",
}

BAND_KEY_ALIASES = {
    "coastal": "coastal",
    "coastalaerosol": "coastal",
    "aerosol": "coastal",
    "blue": "blue",
    "green": "green",
    "red": "red",
    "rededge": "red_edge1",
    "rededge1": "red_edge1",
    "rededge2": "red_edge2",
    "rededge3": "red_edge3",
    "nir": "nir",
    "nearinfrared": "nir",
    "nir2": "nir2",
    "swir": "swir1",
    "swir1": "swir1",
    "swir2": "swir2",
    "thermal": "thermal",
    "thermal1": "thermal",
    "thermal2": "thermal2",
    "vv": "vv",
    "vh": "vh",
    "hh": "hh",
    "hv": "hv",
}


def canonical_tool_suffix(index_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", clean_text(index_id).lower())


def legacy_batch_tool_name(index_id: str) -> str:
    return f"calculate_batch_{canonical_tool_suffix(index_id)}"


def legacy_single_tool_name(index_id: str) -> str:
    return f"calculate_{canonical_tool_suffix(index_id)}"


def normalize_band_key(value: Any) -> str:
    raw = clean_text(value)
    if not raw:
        return ""
    if raw in SYMBOL_TO_BAND_KEY:
        return SYMBOL_TO_BAND_KEY[raw]
    normalized = normalize_identifier(raw)
    return BAND_KEY_ALIASES.get(normalized, normalized)


def required_band_keys(index_card: dict[str, Any]) -> list[str]:
    keys = []
    for band in index_card.get("required_bands", []) or []:
        key = normalize_band_key(band.get("symbol")) or normalize_band_key(band.get("common_name"))
        if key:
            keys.append(key)
    return list(dict.fromkeys(keys))


def extract_available_band_keys(scene_band_paths: Any) -> set[str]:
    if not scene_band_paths:
        return set()
    if isinstance(scene_band_paths, list):
        keys = set()
        for item in scene_band_paths:
            keys.update(extract_available_band_keys(item))
        return keys
    if not isinstance(scene_band_paths, dict):
        return set()
    if "band_paths" in scene_band_paths and isinstance(scene_band_paths["band_paths"], dict):
        scene_band_paths = scene_band_paths["band_paths"]
    return {normalize_band_key(key) for key in scene_band_paths.keys() if normalize_band_key(key)}


class SpectralToolRegistry:
    """Schema view that connects SI-KG indices to executable tools."""

    def __init__(self, memory: SpectralIndexMemory) -> None:
        self.memory = memory

    def get_tool_schema(self, index_id: str) -> dict[str, Any] | None:
        card = self.memory.get_index_card(index_id)
        if not card:
            return None
        domain = clean_text(card.get("application_domain")).lower()
        required_keys = required_band_keys(card)
        legacy_batch = legacy_batch_tool_name(card["index_id"])
        legacy_single = legacy_single_tool_name(card["index_id"])
        return {
            "index_id": card["index_id"],
            "domain": domain,
            "server": DOMAIN_TO_SERVER.get(domain, "SpectralIndexEngine"),
            "preferred_tools": [
                "compute_batch_spectral_index",
                "compute_spectral_index",
            ],
            "legacy_tools": [legacy_batch, legacy_single],
            "required_band_symbols": [band.get("symbol") for band in card.get("required_bands", [])],
            "required_band_keys": required_keys,
            "parameters": card.get("parameters", []),
            "output_type": "single-band float32 GeoTIFF",
        }

    def validate_bands(
        self,
        index_id: str,
        scene_band_paths: dict[str, Any] | list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        schema = self.get_tool_schema(index_id)
        if not schema:
            return {
                "ok": False,
                "reason": f"Unknown spectral index: {index_id}",
                "missing_band_keys": [],
                "available_band_keys": [],
            }
        available = extract_available_band_keys(scene_band_paths)
        required = set(schema["required_band_keys"])
        missing = sorted(required - available)
        return {
            "ok": not missing,
            "index_id": schema["index_id"],
            "required_band_keys": sorted(required),
            "available_band_keys": sorted(available),
            "missing_band_keys": missing,
            "reason": "" if not missing else "Missing required raster bands for this index.",
        }
