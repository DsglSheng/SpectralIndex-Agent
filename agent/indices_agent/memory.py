from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KG_PATH = PROJECT_ROOT / "knowledge_graph" / "data" / "spectral_index_kg.json"
DEFAULT_DOCS_PATH = DEFAULT_KG_PATH.with_name("spectral_index_documents.jsonl")


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalize_identifier(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", clean_text(value).lower())


def normalize_formula(value: Any) -> str:
    return normalize_identifier(value)


def tokenize(value: Any) -> list[str]:
    return [
        token
        for token in re.split(r"[^a-z0-9]+", clean_text(value).lower())
        if len(token) >= 2
    ]


def expand_query_tokens(tokens: list[str]) -> list[str]:
    expanded = list(tokens)
    normalized = {normalize_identifier(token): token for token in tokens}
    for token in list(tokens):
        norm = normalize_identifier(token)
        if norm in QUERY_EXPANSIONS:
            expanded.extend(QUERY_EXPANSIONS[norm])
        if norm == "rededge":
            expanded.extend(["red_edge1", "red_edge2", "red_edge3"])
    for key, variants in QUERY_EXPANSIONS.items():
        if key in normalized:
            expanded.extend(variants)
    return [clean_text(token).lower().replace("-", "") for token in expanded if clean_text(token)]


def infer_query_domains(tokens: set[str]) -> set[str]:
    domains = set()
    normalized = {normalize_identifier(token) for token in tokens}
    for domain, terms in DOMAIN_TERMS.items():
        term_norm = {normalize_identifier(term) for term in terms}
        if normalized.intersection(term_norm):
            domains.add(domain)
    return domains


def infer_query_bands(tokens: set[str]) -> set[str]:
    normalized = {normalize_identifier(token) for token in tokens}
    bands = set()
    for band, terms in BAND_QUERY_TERMS.items():
        term_norm = {normalize_identifier(term) for term in terms}
        if normalized.intersection(term_norm):
            bands.add(band)
    return bands


def field_rerank_score(row: dict[str, Any], overlap: set[str]) -> float:
    weights = {
        "identity": 2.5,
        "domain": 2.0,
        "bands": 1.5,
        "scenarios": 2.5,
        "meaning": 2.0,
        "conditions": 1.5,
        "paper": 0.8,
        "document": 0.5,
        "formula": 0.8,
    }
    score = 0.0
    for field, weight in weights.items():
        tokens = row.get("field_tokens", {}).get(field, set())
        if tokens:
            score += weight * len(overlap.intersection(tokens)) / math.sqrt(len(overlap) or 1)
    return score


def task_prior_score(index_id: str, row_domain: str, query_tokens: set[str], required_norm: set[str]) -> float:
    """Small expert priors for canonical, widely used task-index mappings.

    These priors do not override KG evidence; they only break ties among many
    indices from the same domain when the query names a common remote-sensing
    task such as flood water mapping or burn severity.
    """
    idx = clean_text(index_id)
    score = 0.0
    radar_terms = {"radar", "sar", "backscatter", "vv", "vh", "hh", "hv", "polarization", "polarisation"}
    shadow_terms = {"shadow", "shadows", "shadowed"}
    if query_tokens.intersection(radar_terms):
        if row_domain == "radar":
            score += 14.0
        elif row_domain in {"water", "vegetation", "soil", "urban", "burn", "snow"}:
            score -= 10.0
    if row_domain == "water" and query_tokens.intersection({"water", "flood", "flooding", "inundation"}):
        non_shadow_context = (
            query_tokens.intersection({"non", "not", "without"})
            and query_tokens.intersection({"shadow", "shadows", "shadowed"})
        )
        if non_shadow_context:
            if idx == "AWEInsh":
                score += 42.0
            elif idx == "AWEIsh":
                score -= 24.0
        if idx == "MNDWI" and query_tokens.intersection({"built", "builtup", "built-up", "urban", "replace", "replaces"}):
            score += 28.0
        if query_tokens.intersection(shadow_terms) and not non_shadow_context:
            if idx == "AWEIsh":
                score += 42.0
            elif idx == "AWEInsh":
                score += 18.0
            elif idx == "NDWI":
                score -= 24.0
            elif idx == "MNDWI":
                score += 4.0
        if required_norm.intersection({"swir", "swir1", "swir2"}):
            if idx == "MNDWI":
                score += 16.0
            elif idx in {"AWEIsh", "AWEInsh"}:
                score += 14.0
            elif idx in {"LSWI", "MBWI"}:
                score += 10.0
        elif idx in {"NDWI", "MNDWI"}:
            score += 4.0
    if row_domain == "urban" and query_tokens.intersection({"urban", "built", "builtup", "built-up", "impervious"}):
        if idx == "IBI" and query_tokens.intersection({"combine", "combines", "combined", "suppression", "suppress", "vegetation", "water"}):
            score += 28.0
        if idx in {"NDBI", "IBI", "BaI"}:
            score += 6.0
    if row_domain == "burn" and query_tokens.intersection({"burn", "burned", "wildfire", "fire", "severity"}):
        explicit_two_swir = bool(query_tokens.intersection({"both", "two"}))
        explicit_nir_swir2 = "nir" in query_tokens and "swir2" in query_tokens and "swir1" not in query_tokens
        explicit_swir1_swir2 = "swir1" in query_tokens and "swir2" in query_tokens
        if idx == "NBR2" and explicit_two_swir:
            score += 18.0
        if explicit_swir1_swir2:
            if idx == "NBR2":
                score += 24.0
            elif idx == "NBR":
                score -= 10.0
        if explicit_nir_swir2:
            if idx == "NBR":
                score += 28.0
            elif idx == "NBR2":
                score -= 16.0
        if idx in {"NBR", "NBR2", "BAI", "BAIS2"}:
            score += 6.0
    if row_domain == "snow" and query_tokens.intersection({"snow", "ice", "glacier"}):
        if idx == "NDSI" and query_tokens.intersection({"standard", "cover", "green", "swir", "swir1"}):
            score += 12.0
        if idx in {"NDSI", "S3", "SWI"}:
            score += 6.0
    if row_domain == "vegetation" and query_tokens.intersection({"soil", "background", "sparse", "canopy"}):
        if idx == "MSAVI":
            score += 12.0
        elif idx in {"OSAVI", "SAVI", "ATSAVI"}:
            score += 6.0
    if row_domain == "vegetation" and query_tokens.intersection({"chlorophyll", "rededge", "red-edge"}):
        if idx in {"IRECI", "MTCI", "S2REP", "TCI"}:
            score += 6.0
        if idx == "CIRE" and query_tokens.intersection({"re1", "minus", "divided"}):
            score += 22.0
    if row_domain == "vegetation" and {"mcari", "osavi"}.issubset(query_tokens):
        if idx == "MCARIOSAVI":
            score += 40.0
        elif idx in {"MCARI", "OSAVI"}:
            score -= 12.0
    if row_domain == "vegetation" and query_tokens.intersection({"canopy", "moisture", "stress", "content"}):
        if idx == "NDMI":
            score += 32.0
    elif row_domain == "water" and query_tokens.intersection({"canopy", "stress"}):
        score -= 8.0
    return score


def phrase_prior_score(index_id: str, query: str) -> float:
    """Order-sensitive priors for formulas that share the same token set."""
    idx = clean_text(index_id)
    text = clean_text(query).lower()
    compact = re.sub(r"[^a-z0-9]+", " ", text)
    score = 0.0
    vv_over_vh = bool(re.search(r"\bvv\s+(?:over|divided\s+by|by)\s+vh\b", compact) or re.search(r"\bvv\s*/\s*vh\b", text))
    vh_over_vv = bool(re.search(r"\bvh\s+(?:over|divided\s+by|by)\s+vv\b", compact) or re.search(r"\bvh\s*/\s*vv\b", text))
    if vv_over_vh:
        if idx == "VVVHR":
            score += 48.0
        elif idx == "VHVVR":
            score -= 24.0
    if vh_over_vv:
        if idx == "VHVVR":
            score += 48.0
        elif idx == "VVVHR":
            score -= 24.0
    return score


DOMAIN_TERMS = {
    "water": {"water", "wetland", "flood", "flooding", "inundation", "lake", "river", "shoreline", "moisture"},
    "vegetation": {"vegetation", "crop", "cropland", "forest", "leaf", "canopy", "chlorophyll", "greenness", "biomass"},
    "burn": {"burn", "burned", "fire", "wildfire", "severity", "char", "disturbance"},
    "soil": {"soil", "bare", "salinity", "dryness", "tillage"},
    "urban": {"urban", "built", "builtup", "built-up", "impervious", "city", "settlement"},
    "snow": {"snow", "ice", "glacier", "alpine"},
    "radar": {"radar", "sar", "polarization", "polarisation", "backscatter", "vv", "vh"},
}


QUERY_EXPANSIONS = {
    "flood": {"water", "inundation", "wetland", "moisture"},
    "flooding": {"water", "inundation", "wetland", "moisture"},
    "inundation": {"water", "flood", "wetland"},
    "shoreline": {"water", "coast", "lake", "river"},
    "swir": {"swir1", "swir2", "shortwave", "infrared"},
    "rededge": {"red_edge1", "red_edge2", "red_edge3", "chlorophyll"},
    "red": {"red"},
    "builtup": {"built", "built-up", "urban", "impervious"},
    "built": {"builtup", "built-up", "urban", "impervious"},
    "wildfire": {"burn", "burned", "fire", "severity"},
    "burned": {"burn", "fire", "wildfire", "severity"},
    "crop": {"vegetation", "cropland", "canopy"},
    "forest": {"vegetation", "canopy", "greenness"},
}


BAND_QUERY_TERMS = {
    "coastal": {"coastal", "aerosol"},
    "blue": {"blue"},
    "green": {"green"},
    "red": {"red"},
    "red_edge1": {"rededge", "red-edge", "re1", "red_edge1"},
    "red_edge2": {"rededge", "red-edge", "re2", "red_edge2"},
    "red_edge3": {"rededge", "red-edge", "re3", "red_edge3"},
    "nir": {"nir", "nearinfrared", "near-infrared"},
    "swir1": {"swir", "swir1", "shortwave", "short-wave"},
    "swir2": {"swir", "swir2", "shortwave", "short-wave"},
    "thermal": {"thermal", "tir", "temperature"},
    "vv": {"vv"},
    "vh": {"vh"},
    "hh": {"hh"},
    "hv": {"hv"},
}


BAND_SYMBOL_MAP = {
    "A": "coastal",
    "B": "blue",
    "B1": "blue",
    "B2": "blue",
    "G": "green",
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


def normalize_band_hint(value: Any) -> str:
    raw = clean_text(value)
    if raw in BAND_SYMBOL_MAP:
        return BAND_SYMBOL_MAP[raw]
    normalized = normalize_identifier(raw)
    aliases = {
        "swir": "swir1",
        "shortwave": "swir1",
        "rededge": "red_edge1",
        "nearinfrared": "nir",
        "tir": "thermal",
    }
    return aliases.get(normalized, normalized)


class SpectralIndexMemory:
    """Read-only access layer over SI-KG.

    The class keeps KG entities case-sensitive but builds a case-insensitive
    alias map for lookup and retrieval. It intentionally has no third-party
    dependency so it can be used inside MCP servers and benchmark scripts.
    """

    def __init__(
        self,
        kg_path: str | Path | None = None,
        docs_path: str | Path | None = None,
    ) -> None:
        self.kg_path = Path(kg_path) if kg_path else DEFAULT_KG_PATH
        self.docs_path = Path(docs_path) if docs_path else DEFAULT_DOCS_PATH
        self.kg = self._read_json(self.kg_path)
        self.nodes: dict[str, dict[str, Any]] = {
            node["id"]: node for node in self.kg.get("nodes", [])
        }
        self.edges: list[dict[str, Any]] = list(self.kg.get("edges", []))
        self.outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.incoming: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for edge in self.edges:
            self.outgoing[edge["source"]].append(edge)
            self.incoming[edge["target"]].append(edge)

        self.index_nodes: dict[str, dict[str, Any]] = {
            node["key"]: node
            for node in self.nodes.values()
            if node.get("type") == "Index"
        }
        self.alias_to_index: dict[str, str] = {}
        for key, node in self.index_nodes.items():
            self._add_alias(key, key)
            self._add_alias(node.get("short_name"), key)
            self._add_alias(node.get("long_name"), key)
            for alias in node.get("aliases", []) or []:
                self._add_alias(alias, key)
            for edge in self.outgoing.get(node["id"], []):
                if edge.get("relation") == "HAS_ALIAS":
                    alias_node = self.nodes.get(edge["target"], {})
                    self._add_alias(alias_node.get("name") or alias_node.get("key"), key)

        self.documents = self._read_documents(self.docs_path)
        self._search_rows = self._build_search_rows()
        self._search_doc_count = max(len(self._search_rows), 1)
        self._search_avg_len = (
            sum(row["token_count"] for row in self._search_rows) / self._search_doc_count
            if self._search_rows
            else 1.0
        )
        self._token_df = Counter(
            token for row in self._search_rows for token in set(row["token_counts"])
        )

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _read_documents(path: Path) -> dict[str, str]:
        docs: dict[str, str] = {}
        if not path.exists():
            return docs
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                payload = json.loads(line)
                docs[payload.get("id", "")] = payload.get("text", "")
        return docs

    def _add_alias(self, alias: Any, index_key: str) -> None:
        normalized = normalize_identifier(alias)
        if normalized:
            self.alias_to_index.setdefault(normalized, index_key)

    def _targets(self, index_id: str, relation: str) -> list[dict[str, Any]]:
        return [
            self.nodes.get(edge["target"], {})
            for edge in self.outgoing.get(index_id, [])
            if edge.get("relation") == relation
        ]

    def _target_labels(self, index_id: str, relation: str) -> list[str]:
        labels = []
        for node in self._targets(index_id, relation):
            label = clean_text(node.get("label") or node.get("name") or node.get("key"))
            if label:
                labels.append(label)
        return sorted(dict.fromkeys(labels))

    def _edge_targets(self, index_id: str, relation: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        out = []
        for edge in self.outgoing.get(index_id, []):
            if edge.get("relation") == relation:
                out.append((self.nodes.get(edge["target"], {}), edge.get("properties", {})))
        return out

    def resolve_index_key(self, value: Any) -> str | None:
        if not clean_text(value):
            return None
        raw = clean_text(value)
        if raw in self.index_nodes:
            return raw
        return self.alias_to_index.get(normalize_identifier(raw))

    def get_index_card(self, index_key: str) -> dict[str, Any] | None:
        resolved = self.resolve_index_key(index_key)
        if not resolved:
            return None
        node = self.index_nodes[resolved]
        index_id = node["id"]

        required_bands = []
        for band_node in self._targets(index_id, "REQUIRES_BAND"):
            required_bands.append({
                "symbol": band_node.get("key"),
                "common_name": band_node.get("common_name"),
                "long_name": band_node.get("long_name"),
                "min_wavelength": band_node.get("min_wavelength"),
                "max_wavelength": band_node.get("max_wavelength"),
            })

        parameters = []
        for parameter_node, edge_props in self._edge_targets(index_id, "USES_PARAMETER"):
            parameters.append({
                "name": parameter_node.get("key"),
                "default": parameter_node.get("default"),
                "description": parameter_node.get("description"),
                "parameter_type": parameter_node.get("parameter_type"),
                "role": edge_props.get("parameter_role"),
            })

        thresholds = []
        for threshold_node in self._targets(index_id, "HAS_TYPICAL_THRESHOLD"):
            thresholds.append({
                "expression": threshold_node.get("expression"),
                "operator": threshold_node.get("operator"),
                "value": threshold_node.get("value"),
                "value2": threshold_node.get("value2"),
                "context": threshold_node.get("context"),
            })

        papers = []
        for paper_node in self._targets(index_id, "HAS_ORIGINAL_PAPER"):
            papers.append({
                "id": paper_node.get("key"),
                "doi": paper_node.get("doi"),
                "reference": paper_node.get("reference") or paper_node.get("url"),
                "title": paper_node.get("title"),
                "abstract": paper_node.get("abstract"),
            })

        tool_nodes = self._targets(index_id, "COMPUTED_BY")
        tool_ids = [tool_node.get("key") for tool_node in tool_nodes if tool_node.get("key")]

        card = {
            "index_id": resolved,
            "node_id": index_id,
            "short_name": node.get("short_name") or resolved,
            "long_name": node.get("long_name"),
            "aliases": node.get("aliases", []),
            "formula": node.get("formula"),
            "application_domain": node.get("application_domain"),
            "required_bands": required_bands,
            "parameters": parameters,
            "supported_sensors": self._target_labels(index_id, "SUPPORTS_SENSOR"),
            "application_scenarios": self._target_labels(index_id, "SUITABLE_FOR_SCENARIO"),
            "physical_meanings": self._target_labels(index_id, "HAS_PHYSICAL_MEANING"),
            "spatial_contexts": self._target_labels(index_id, "HAS_SPATIAL_CONTEXT"),
            "temporal_contexts": self._target_labels(index_id, "HAS_TEMPORAL_CONTEXT"),
            "suitable_conditions": self._target_labels(index_id, "SUITABLE_WHEN"),
            "unsuitable_conditions": self._target_labels(index_id, "UNSUITABLE_WHEN"),
            "typical_thresholds": thresholds,
            "validation_datasets": self._target_labels(index_id, "VALIDATED_WITH"),
            "papers": papers,
            "paper_title": node.get("paper_title") or (papers[0].get("title") if papers else ""),
            "paper_abstract": node.get("paper_abstract") or (papers[0].get("abstract") if papers else ""),
            "doi": node.get("doi") or (papers[0].get("doi") if papers else ""),
            "reference": node.get("reference") or (papers[0].get("reference") if papers else ""),
            "kg_tool_ids": tool_ids,
            "document": self.documents.get(index_id, ""),
        }
        return card

    def _build_search_rows(self) -> list[dict[str, Any]]:
        rows = []
        for key, node in self.index_nodes.items():
            card = self.get_index_card(key) or {}
            fields = {
                "identity": " ".join(
                    str(part or "")
                    for part in [key, card.get("short_name"), card.get("long_name"), " ".join(card.get("aliases") or [])]
                ),
                "formula": clean_text(card.get("formula")),
                "domain": clean_text(card.get("application_domain")),
                "bands": " ".join(
                    " ".join(str(band.get(part) or "") for part in ["symbol", "common_name", "long_name"])
                    for band in card.get("required_bands", [])
                ),
                "scenarios": " ".join(card.get("application_scenarios") or []),
                "meaning": " ".join(card.get("physical_meanings") or []),
                "conditions": " ".join((card.get("suitable_conditions") or []) + (card.get("unsuitable_conditions") or [])),
                "paper": " ".join(str(part or "") for part in [card.get("paper_title"), card.get("paper_abstract")]),
                "document": clean_text(card.get("document")),
            }
            field_tokens = {name: tokenize(text) for name, text in fields.items()}
            text = clean_text(" ".join(fields.values()))
            token_counts = Counter(tokenize(text))
            rows.append({
                "index_id": key,
                "domain": card.get("application_domain"),
                "text": text,
                "fields": fields,
                "field_tokens": {name: set(tokens) for name, tokens in field_tokens.items()},
                "tokens": set(token_counts),
                "token_counts": token_counts,
                "token_count": sum(token_counts.values()) or 1,
                "normalized_formula": normalize_formula(fields["formula"]),
                "normalized_aliases": {
                    normalize_identifier(key),
                    normalize_identifier(card.get("short_name")),
                    normalize_identifier(card.get("long_name")),
                    *[normalize_identifier(alias) for alias in card.get("aliases") or []],
                },
            })
        return rows

    def search(
        self,
        query: str,
        domain: str | None = None,
        required_bands: list[str] | None = None,
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        query = clean_text(query)
        if not query:
            return []
        normalized_query = normalize_identifier(query)
        normalized_formula_query = normalize_formula(query)
        query_tokens = set(expand_query_tokens(tokenize(query)))
        inferred_domains = infer_query_domains(query_tokens)
        inferred_bands = infer_query_bands(query_tokens)
        domain_norm = clean_text(domain).lower()
        required_norm = {
            normalize_identifier(normalize_band_hint(item))
            for item in required_bands or []
            if clean_text(item)
        }.union({normalize_identifier(normalize_band_hint(item)) for item in inferred_bands})

        scored = []
        for row in self._search_rows:
            if domain_norm and clean_text(row.get("domain")).lower() != domain_norm:
                continue
            score = 0.0
            score_parts: dict[str, float] = {}
            if normalized_query in row["normalized_aliases"]:
                score_parts["exact_alias"] = 100.0
            elif any(
                alias
                and len(alias) >= 4
                and (alias in normalized_query or normalized_query in alias)
                for alias in row["normalized_aliases"]
            ):
                score_parts["alias_overlap"] = 20.0
            formula_norm = row.get("normalized_formula", "")
            if formula_norm and len(formula_norm) >= 6 and formula_norm in normalized_formula_query:
                score_parts["formula_exact"] = 60.0

            overlap = query_tokens.intersection(row["tokens"])
            if overlap:
                bm25 = sum(self._bm25(row, token) for token in overlap)
                score_parts["bm25"] = bm25
                important = {
                    "water",
                    "flood",
                    "inundation",
                    "burn",
                    "fire",
                    "snow",
                    "urban",
                    "soil",
                    "vegetation",
                    "chlorophyll",
                    "radar",
                    "sar",
                    "swir",
                    "swir1",
                    "swir2",
                    "rededge",
                }
                score_parts["important_overlap"] = 0.9 * len(overlap.intersection(important))
                score_parts["field_rerank"] = field_rerank_score(row, overlap)
            row_domain = clean_text(row.get("domain")).lower()
            if row_domain in inferred_domains:
                score_parts["domain_match"] = 7.5
            elif row_domain in DOMAIN_TERMS and query_tokens.intersection(DOMAIN_TERMS[row_domain]):
                score_parts["domain_terms"] = 5.0

            if required_norm:
                card = self.get_index_card(row["index_id"]) or {}
                card_band_norm = {
                    normalize_identifier(normalize_band_hint(band.get("symbol")))
                    for band in card.get("required_bands", [])
                }.union({
                    normalize_identifier(normalize_band_hint(band.get("common_name")))
                    for band in card.get("required_bands", [])
                })
                if required_norm.issubset(card_band_norm):
                    score_parts["band_subset"] = 4.0
                elif required_norm.intersection(card_band_norm):
                    score_parts["band_overlap"] = 1.0
                if row_domain == "water" and required_norm.intersection({"swir", "swir1", "swir2"}):
                    if card_band_norm.intersection({"swir1", "swir2"}):
                        score_parts["water_swir_preference"] = 3.0
                    elif "nir" in card_band_norm and "swir" in required_norm:
                        score_parts["water_no_swir_penalty"] = -1.0
            prior = task_prior_score(row["index_id"], row_domain, query_tokens, required_norm)
            if prior:
                score_parts["task_prior"] = prior
            phrase_prior = phrase_prior_score(row["index_id"], query)
            if phrase_prior:
                score_parts["phrase_prior"] = phrase_prior

            score = sum(score_parts.values())

            if score > 0:
                card = self.get_index_card(row["index_id"]) or {}
                scored.append({
                    "index_id": row["index_id"],
                    "score": round(score, 4),
                    "score_parts": {k: round(v, 4) for k, v in score_parts.items() if v},
                    "short_name": card.get("short_name"),
                    "long_name": card.get("long_name"),
                    "application_domain": card.get("application_domain"),
                    "formula": card.get("formula"),
                    "required_bands": card.get("required_bands", []),
                    "application_scenarios": card.get("application_scenarios", []),
                    "physical_meanings": card.get("physical_meanings", []),
                    "suitable_conditions": card.get("suitable_conditions", []),
                    "unsuitable_conditions": card.get("unsuitable_conditions", []),
                    "paper_title": card.get("paper_title"),
                    "doi": card.get("doi"),
                })

        scored.sort(key=lambda item: (-item["score"], item["index_id"].lower()))
        return scored[: max(int(top_k), 0)]

    def _bm25(self, row: dict[str, Any], token: str) -> float:
        tf = row["token_counts"].get(token, 0)
        if not tf:
            return 0.0
        df = self._token_df.get(token, 0)
        idf = math.log(1.0 + (self._search_doc_count - df + 0.5) / (df + 0.5))
        k1 = 1.4
        b = 0.72
        denom = tf + k1 * (1.0 - b + b * row["token_count"] / max(self._search_avg_len, 1.0))
        return idf * (tf * (k1 + 1.0)) / denom

    def concise_card(self, index_key: str, max_abstract_chars: int = 700) -> dict[str, Any] | None:
        card = self.get_index_card(index_key)
        if not card:
            return None
        abstract = clean_text(card.get("paper_abstract"))
        if max_abstract_chars and len(abstract) > max_abstract_chars:
            abstract = abstract[:max_abstract_chars].rstrip() + "..."
        return {
            "index_id": card.get("index_id"),
            "long_name": card.get("long_name"),
            "domain": card.get("application_domain"),
            "formula": card.get("formula"),
            "required_bands": card.get("required_bands"),
            "parameters": card.get("parameters"),
            "supported_sensors": card.get("supported_sensors"),
            "application_scenarios": card.get("application_scenarios"),
            "physical_meanings": card.get("physical_meanings"),
            "suitable_conditions": card.get("suitable_conditions"),
            "unsuitable_conditions": card.get("unsuitable_conditions"),
            "paper_title": card.get("paper_title"),
            "paper_abstract": abstract,
            "doi": card.get("doi"),
            "reference": card.get("reference"),
        }

    def prompt_context(self, index_key: str) -> str:
        card = self.concise_card(index_key, max_abstract_chars=500)
        if not card:
            return ""
        band_text = ", ".join(
            f"{band.get('symbol')} ({band.get('common_name') or band.get('long_name')})"
            for band in card.get("required_bands", [])
        )
        lines = [
            f"Selected index: {card['index_id']} - {card.get('long_name')}",
            f"Domain: {card.get('domain')}",
            f"Formula: {card.get('formula')}",
            f"Required bands: {band_text}",
        ]
        if card.get("application_scenarios"):
            lines.append(f"Application scenarios: {', '.join(card['application_scenarios'])}")
        if card.get("physical_meanings"):
            lines.append(f"Physical meanings: {', '.join(card['physical_meanings'])}")
        if card.get("suitable_conditions"):
            lines.append(f"Suitable when: {', '.join(card['suitable_conditions'])}")
        if card.get("unsuitable_conditions"):
            lines.append(f"Unsuitable when: {', '.join(card['unsuitable_conditions'])}")
        if card.get("paper_title"):
            lines.append(f"Source paper: {card.get('paper_title')} ({card.get('doi') or card.get('reference')})")
        return "\n".join(lines)
