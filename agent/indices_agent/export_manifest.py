from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .memory import DEFAULT_KG_PATH, SpectralIndexMemory
from .tool_registry import SpectralToolRegistry, legacy_batch_tool_name, legacy_single_tool_name


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "index_tools.json"


def build_manifest(memory: SpectralIndexMemory) -> dict[str, Any]:
    registry = SpectralToolRegistry(memory)
    entries = []
    legacy_batch_counter = Counter()
    legacy_single_counter = Counter()

    for index_id in sorted(memory.index_nodes, key=lambda value: value.lower()):
        card = memory.get_index_card(index_id) or {}
        schema = registry.get_tool_schema(index_id) or {}
        legacy_batch = legacy_batch_tool_name(index_id)
        legacy_single = legacy_single_tool_name(index_id)
        legacy_batch_counter[legacy_batch] += 1
        legacy_single_counter[legacy_single] += 1
        entries.append({
            "index_id": index_id,
            "short_name": card.get("short_name"),
            "long_name": card.get("long_name"),
            "aliases": card.get("aliases", []),
            "application_domain": card.get("application_domain"),
            "formula": card.get("formula"),
            "required_band_symbols": schema.get("required_band_symbols", []),
            "required_band_keys": schema.get("required_band_keys", []),
            "parameters": schema.get("parameters", []),
            "supported_sensors": card.get("supported_sensors", []),
            "application_scenarios": card.get("application_scenarios", []),
            "physical_meanings": card.get("physical_meanings", []),
            "suitable_conditions": card.get("suitable_conditions", []),
            "unsuitable_conditions": card.get("unsuitable_conditions", []),
            "paper_title": card.get("paper_title"),
            "doi": card.get("doi"),
            "reference": card.get("reference"),
            "server": schema.get("server"),
            "preferred_tools": schema.get("preferred_tools", []),
            "legacy_tools": schema.get("legacy_tools", []),
            "output_type": schema.get("output_type"),
        })

    domain_counts = Counter(entry["application_domain"] or "unknown" for entry in entries)
    batch_to_indices: dict[str, list[str]] = defaultdict(list)
    single_to_indices: dict[str, list[str]] = defaultdict(list)
    for entry in entries:
        batch_to_indices[entry["legacy_tools"][0]].append(entry["index_id"])
        single_to_indices[entry["legacy_tools"][1]].append(entry["index_id"])

    ambiguous_legacy_tools = []
    for tool_name, indices in sorted(batch_to_indices.items()):
        if len(indices) > 1:
            ambiguous_legacy_tools.append({
                "tool_name": tool_name,
                "indices": sorted(indices),
                "risk": "legacy function names are lowercase and cannot distinguish case-sensitive SI-KG index ids",
            })
    for tool_name, indices in sorted(single_to_indices.items()):
        if len(indices) > 1:
            ambiguous_legacy_tools.append({
                "tool_name": tool_name,
                "indices": sorted(indices),
                "risk": "legacy function names are lowercase and cannot distinguish case-sensitive SI-KG index ids",
            })

    return {
        "manifest_version": "indices-agent-tool-registry-v0.1",
        "source_kg": str(memory.kg_path),
        "index_count": len(entries),
        "domain_counts": dict(sorted(domain_counts.items())),
        "runtime_design": {
            "preferred": "schema-driven execution through compute_spectral_index / compute_batch_spectral_index",
            "legacy_fallback": "domain-specific calculate_batch_* tools generated before SI-KG integration",
            "case_sensitive_index_id": True,
        },
        "ambiguous_legacy_tools": ambiguous_legacy_tools,
        "indices": entries,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export SI-KG tool registry manifest.")
    parser.add_argument("--kg-path", type=Path, default=DEFAULT_KG_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    memory = SpectralIndexMemory(args.kg_path)
    manifest = build_manifest(memory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Manifest written to: {args.output}")
    print(
        f"{manifest['index_count']} indices, "
        f"{len(manifest['ambiguous_legacy_tools'])} ambiguous legacy tool names"
    )


if __name__ == "__main__":
    main()
