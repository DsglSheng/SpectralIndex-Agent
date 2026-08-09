from __future__ import annotations

import re
from typing import Any

from .memory import SpectralIndexMemory, clean_text
from .tool_registry import DOMAIN_TO_SERVER, SpectralToolRegistry


STATISTIC_PATTERNS = [
    ("positive_ratio_change", ["proportion", "index value > 0", "greater than 0", "expanded", "shrank"]),
    ("which_date_higher_mean", ["higher mean", "which acquisition", "which date"]),
    ("mean_change_direction", ["temporal change", "compare the mean", "best describes the temporal change"]),
    ("single_scene_mean", ["using the multispectral scene", "single scene", "mean value"]),
]


def infer_task_intent(question_text: str) -> str:
    text = clean_text(question_text).lower()
    for intent, patterns in STATISTIC_PATTERNS:
        if any(pattern in text for pattern in patterns):
            return intent
    return "generic"


def extract_explicit_index(question_text: str, memory: SpectralIndexMemory) -> str | None:
    text = clean_text(question_text)
    candidates = set()
    candidates.update(re.findall(r"\b[A-Za-z][A-Za-z0-9+\-]{1,}\b", text))
    match = re.search(
        r"\bcompute\s+(?:the\s+)?([A-Za-z][A-Za-z0-9+\-]{1,})\s*(?:\(|\b)",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        candidates.add(match.group(1))

    exact = []
    for candidate in candidates:
        resolved = memory.resolve_index_key(candidate)
        if resolved:
            exact.append(resolved)
    if not exact:
        return None
    exact.sort(key=lambda item: (-len(item), item.lower()))
    return exact[0]


def extract_primary_objective_text(question_text: str) -> str | None:
    """Return the main task clause when the prompt separates primary and secondary notes."""
    text = clean_text(question_text)
    match = re.search(
        r"primary\s+objective\s*:\s*(.*?)(?:\bsecondary\s+comment\s*:|$)",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    primary = clean_text(match.group(1))
    return primary or None


def is_index_selection_question(question_text: str) -> bool:
    text = clean_text(question_text).lower()
    return any(
        phrase in text
        for phrase in [
            "select the most scientifically suitable",
            "select the most suitable",
            "which spectral-index action",
            "which spectral index action",
            "which spectral-index plan",
            "which index plan",
            "which index interpretation",
            "which operational decision",
            "which spectral index",
            "which index",
            "choose the most suitable",
        ]
    )


def resolve_choice_indices(choices: list[dict[str, Any]] | None, memory: SpectralIndexMemory) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for choice in choices or []:
        label = clean_text(choice.get("label")).upper()
        text = clean_text(choice.get("text"))
        if not label or not text:
            continue
        candidates = set(re.findall(r"\b[A-Za-z][A-Za-z0-9+\-]{1,}\b", text))
        candidates.update(re.findall(r"\b(?:use|compute|requested index)\s+([A-Za-z][A-Za-z0-9+\-]{1,})\b", text, flags=re.IGNORECASE))
        matches = []
        for candidate in candidates:
            index_id = memory.resolve_index_key(candidate)
            if index_id:
                matches.append(index_id)
        if not matches:
            continue
        matches = sorted(set(matches), key=lambda item: (-len(item), item.lower()))
        key = (label, matches[0])
        if key in seen:
            continue
        seen.add(key)
        resolved.append({"choice_label": label, "choice_text": text, "index_id": matches[0]})
    return resolved


class KGPlanner:
    """Knowledge-constrained planner for spectral-index tasks."""

    def __init__(self, memory: SpectralIndexMemory) -> None:
        self.memory = memory
        self.registry = SpectralToolRegistry(memory)

    def plan(
        self,
        question_text: str,
        choices: list[dict[str, Any]] | None = None,
        available_servers: set[str] | list[str] | None = None,
        available_band_keys: set[str] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        metadata = metadata or {}
        available_server_set = set(available_servers or [])
        available_band_keys = set(available_band_keys or [])
        selection_question = is_index_selection_question(question_text)
        choice_indices = resolve_choice_indices(choices, self.memory) if selection_question else []
        primary_objective = extract_primary_objective_text(question_text)

        explicit_index = (
            self.memory.resolve_index_key(metadata.get("index"))
            or (None if (primary_objective or choice_indices) else extract_explicit_index(question_text, self.memory))
        )
        domain_hint = clean_text(metadata.get("application_domain")).lower()

        if explicit_index:
            candidates = []
            card = self.memory.get_index_card(explicit_index) or {}
            candidates.append({
                "index_id": explicit_index,
                "score": 100.0,
                "short_name": card.get("short_name"),
                "long_name": card.get("long_name"),
                "application_domain": card.get("application_domain"),
                "formula": card.get("formula"),
                "required_bands": card.get("required_bands", []),
                "reason": "explicit_index_or_metadata_match",
            })
        elif primary_objective:
            candidates = self.memory.search(
                primary_objective,
                domain=domain_hint or None,
                top_k=top_k,
            )
            for item in candidates:
                item["reason"] = "primary_objective_ranked_by_SI_KG"
        elif choice_indices:
            ranked = self.memory.search(
                question_text,
                domain=domain_hint or None,
                top_k=max(len(self.memory.index_nodes), top_k),
            )
            rank_by_index = {item["index_id"]: item for item in ranked}
            candidates = []
            for choice in choice_indices:
                index_id = choice["index_id"]
                card = self.memory.get_index_card(index_id) or {}
                ranked_item = rank_by_index.get(index_id, {})
                candidates.append({
                    "index_id": index_id,
                    "choice_label": choice["choice_label"],
                    "choice_text": choice["choice_text"],
                    "score": ranked_item.get("score", 0.0),
                    "score_parts": ranked_item.get("score_parts", {}),
                    "short_name": card.get("short_name"),
                    "long_name": card.get("long_name"),
                    "application_domain": card.get("application_domain"),
                    "formula": card.get("formula"),
                    "required_bands": card.get("required_bands", []),
                    "reason": "choice_index_reranked_by_SI_KG",
                })
            candidates.sort(key=lambda item: (-float(item.get("score") or 0.0), item["index_id"].lower()))
        else:
            candidates = self.memory.search(
                question_text,
                domain=domain_hint or None,
                top_k=top_k,
            )

        selected = candidates[0] if candidates else None
        selected_index = selected.get("index_id") if selected else None
        card = self.memory.get_index_card(selected_index) if selected_index else None
        schema = self.registry.get_tool_schema(selected_index) if selected_index else None

        domain = (
            clean_text(card.get("application_domain")).lower()
            if card
            else domain_hint
        )
        routed_servers = {"Statistics", "SpectralIndexEngine"}
        domain_server = DOMAIN_TO_SERVER.get(domain)
        if domain_server:
            routed_servers.add(domain_server)
        if available_server_set:
            routed_servers = {server for server in routed_servers if server in available_server_set}

        band_validation = None
        if selected_index and available_band_keys:
            band_validation = self.registry.validate_bands(
                selected_index,
                {band_key: "" for band_key in available_band_keys},
            )

        plan = {
            "planner": "KG-constrained hierarchical planner",
            "task_type": "spectral_index_reasoning",
            "intent": infer_task_intent(question_text),
            "selected_index": selected_index,
            "candidate_indices": candidates[:top_k],
            "choice_indices": choice_indices,
            "domain": domain,
            "servers": sorted(routed_servers),
            "tool_schema": schema,
            "required_bands": schema.get("required_band_keys", []) if schema else [],
            "required_band_symbols": schema.get("required_band_symbols", []) if schema else [],
            "available_band_keys": sorted(available_band_keys),
            "band_validation": band_validation,
            "kg_context": self.memory.prompt_context(selected_index) if selected_index else "",
            "reason": (
                "explicit index resolved through SI-KG"
                if explicit_index
                else "index selected from primary objective by SI-KG"
                if primary_objective
                else "index selected by SI-KG lexical-semantic retrieval"
            ),
        }
        return plan
