from __future__ import annotations

from typing import Any

from .memory import SpectralIndexMemory, clean_text
from .tool_registry import (
    SpectralToolRegistry,
    extract_available_band_keys,
    legacy_batch_tool_name,
    legacy_single_tool_name,
)


class ScientificVerifier:
    """Lightweight scientific checks before and after tool execution."""

    def __init__(self, memory: SpectralIndexMemory) -> None:
        self.memory = memory
        self.registry = SpectralToolRegistry(memory)

    def verify_plan(
        self,
        index_id: str,
        scene_band_paths: dict[str, Any] | list[dict[str, Any]] | None = None,
        selected_tool_names: list[str] | None = None,
        check_bands: bool = True,
    ) -> dict[str, Any]:
        card = self.memory.get_index_card(index_id)
        if not card:
            return {
                "ok": False,
                "severity": "error",
                "messages": [f"Unknown spectral index: {index_id}"],
            }

        if check_bands:
            band_check = self.registry.validate_bands(index_id, scene_band_paths)
        else:
            schema = self.registry.get_tool_schema(index_id) or {}
            band_check = {
                "ok": True,
                "required_band_keys": schema.get("required_band_keys", []),
                "available_band_keys": [],
                "missing_band_keys": [],
                "reason": "Band validation disabled for this ablation.",
            }
        schema = self.registry.get_tool_schema(index_id) or {}
        selected_names = {clean_text(name) for name in selected_tool_names or [] if clean_text(name)}
        acceptable_tools = {
            "compute_spectral_index",
            "compute_batch_spectral_index",
            legacy_batch_tool_name(card["index_id"]),
            legacy_single_tool_name(card["index_id"]),
        }
        tool_ok = True
        if selected_names:
            tool_ok = bool(selected_names.intersection(acceptable_tools))

        messages = []
        if not band_check.get("ok"):
            messages.append(
                "Missing required bands: "
                + ", ".join(band_check.get("missing_band_keys") or [])
            )
        if not tool_ok:
            messages.append(
                "Selected tools do not include the schema-driven compute tool or the legacy index tool."
            )
        if not card.get("formula"):
            messages.append("Formula is missing from SI-KG.")
        if not card.get("paper_title") and not card.get("paper_abstract"):
            messages.append("Paper title and abstract are missing from SI-KG.")

        return {
            "ok": not messages,
            "severity": "ok" if not messages else "warning",
            "index_id": card["index_id"],
            "formula": card.get("formula"),
            "domain": card.get("application_domain"),
            "required_band_keys": schema.get("required_band_keys", []),
            "available_band_keys": sorted(extract_available_band_keys(scene_band_paths)),
            "missing_band_keys": band_check.get("missing_band_keys", []),
            "tool_ok": tool_ok,
            "messages": messages,
        }

    @staticmethod
    def verify_raster_stats(stats: dict[str, Any]) -> dict[str, Any]:
        messages = []
        valid_ratio = stats.get("valid_ratio")
        if valid_ratio is not None and valid_ratio == 0:
            messages.append("Output raster has no valid pixels.")
        if valid_ratio is not None and 0 < valid_ratio < 0.01:
            messages.append("Output raster has less than 1% valid pixels.")
        if stats.get("finite_min") is not None and stats.get("finite_max") is not None:
            if abs(float(stats["finite_min"])) > 1e6 or abs(float(stats["finite_max"])) > 1e6:
                messages.append("Output values are extremely large; check scale factors and input units.")
        return {
            "ok": not messages,
            "severity": "ok" if not messages else "warning",
            "messages": messages,
        }
