from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = PROJECT_ROOT / "benchmark" / "data" / "questions" / "formal_3000.json"
DEFAULT_SCENE_MANIFEST = PROJECT_ROOT / "benchmark" / "data" / "scene_manifests" / "released_scenes.json"


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def load_questions(
    benchmark_path: str | Path = DEFAULT_BENCHMARK,
    split: str | None = None,
    question_ids: set[str] | None = None,
    question_types: set[str] | None = None,
    question_categories: set[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    payload = read_json(benchmark_path)
    questions = payload.get("questions", payload if isinstance(payload, list) else [])
    output = []
    for question in questions:
        if split and question.get("split") != split:
            continue
        if question_ids and question.get("question_id") not in question_ids:
            continue
        if question_types and question.get("question_type") not in question_types:
            continue
        if question_categories and question.get("question_category") not in question_categories:
            continue
        output.append(question)
        if limit is not None and len(output) >= limit:
            break
    return output


def load_scene_lookup(scene_manifest: str | Path = DEFAULT_SCENE_MANIFEST) -> dict[str, dict[str, Any]]:
    payload = read_json(scene_manifest)
    return {scene["scene_id"]: scene for scene in payload.get("scenes", [])}


def scene_band_paths(question: dict[str, Any], scene_lookup: dict[str, dict[str, Any]]) -> dict[str, str] | list[dict[str, str]]:
    scene_names = (question.get("assets") or {}).get("scene_names") or []
    scenes = [scene_lookup[name] for name in scene_names if name in scene_lookup]
    if not scenes:
        return {}
    band_sets = [remap_band_paths(scene.get("band_paths") or {}) for scene in scenes]
    return band_sets[0] if len(band_sets) == 1 else band_sets


def remap_band_paths(band_paths: dict[str, Any]) -> dict[str, Any]:
    return {key: remap_workspace_path(value) for key, value in band_paths.items()}


def remap_workspace_path(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    path = Path(value)
    if path.exists():
        return value
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            return str(candidate)
    return value


def agent_visible_question(question: dict[str, Any]) -> dict[str, Any]:
    """Return the benchmark fields an agent is allowed to see at runtime.

    Gold labels, gold numeric values, hidden evaluation hints, and answer
    explanations are evaluator-only. Public raster products for image-cognition
    items are exposed under assets.computed_rasters because the task itself asks
    the agent to reason from a computed raster.
    """
    visible = {
        "question_id": question.get("question_id"),
        "split": question.get("split"),
        "question_type": question.get("question_type"),
        "question_category": question.get("question_category"),
        "benchmark_track": question.get("benchmark_track"),
        "difficulty": question.get("difficulty"),
        "question": question.get("question"),
        "choices": question.get("choices", []),
        "assets": public_assets(question),
        "metadata": public_metadata(question),
    }
    return {key: value for key, value in visible.items() if value not in (None, {}, [])}


def public_assets(question: dict[str, Any]) -> dict[str, Any]:
    assets = dict(question.get("assets") or {})
    metadata = question.get("metadata") or {}
    output_raster = metadata.get("output_raster")
    if output_raster:
        assets.setdefault("computed_rasters", [])
        if output_raster not in assets["computed_rasters"]:
            assets["computed_rasters"].append(output_raster)
    return assets


def public_metadata(question: dict[str, Any]) -> dict[str, Any]:
    metadata = question.get("metadata") or {}
    allowed_keys = {
        "cohort_id",
        "requires_scene_materialization",
        "source",
    }
    return {
        key: value
        for key, value in metadata.items()
        if key in allowed_keys and value is not None
    }


def question_choices_text(question: dict[str, Any]) -> str:
    return "\n".join(
        f"{choice.get('label')}. {choice.get('text')}"
        for choice in question.get("choices", [])
    )


def safe_question_filename(question_id: str) -> str:
    keep = []
    for char in question_id:
        if char.isalnum() or char in {"_", "-"}:
            keep.append(char)
        else:
            keep.append("_")
    return "".join(keep)
