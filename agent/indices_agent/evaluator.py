from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def pct(value: int | float, total: int | float) -> float:
    return round(float(value) * 100.0 / float(total), 4) if total else 0.0


def prediction_label(record: dict[str, Any]) -> str | None:
    return ((record.get("prediction") or {}).get("answer_label"))


def gold_label(record: dict[str, Any]) -> str | None:
    return ((record.get("gold") or {}).get("answer_label"))


def evaluate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    metric_values: dict[str, list[float]] = defaultdict(list)
    numeric_errors = []
    counters = {
        "question_type": Counter(),
        "question_category": Counter(),
        "benchmark_track": Counter(),
        "difficulty": Counter(),
        "split": Counter(),
        "domain": Counter(),
        "sensor": Counter(),
    }
    grouped_correct: dict[str, dict[str, Counter]] = {
        "question_type": defaultdict(Counter),
        "question_category": defaultdict(Counter),
        "benchmark_track": defaultdict(Counter),
        "difficulty": defaultdict(Counter),
        "split": defaultdict(Counter),
        "domain": defaultdict(Counter),
        "sensor": defaultdict(Counter),
    }

    for record in records:
        is_correct = prediction_label(record) == gold_label(record)
        metric_values["final_accuracy"].append(float(is_correct))
        qtype = record.get("question_type", "unknown")
        qcat = record.get("question_category", "unknown")
        track = record.get("benchmark_track", "unknown")
        difficulty = record.get("difficulty", "unknown")
        split = record.get("split", "unknown")
        domain = (record.get("gold") or {}).get("domain") or "unknown"
        sensor = infer_record_sensor(record)
        for key, value in [
            ("question_type", qtype),
            ("question_category", qcat),
            ("benchmark_track", track),
            ("difficulty", difficulty),
            ("split", split),
            ("domain", domain),
            ("sensor", sensor),
        ]:
            counters[key][value] += 1
            grouped_correct[key][value]["total"] += 1
            grouped_correct[key][value]["correct"] += int(is_correct)

        requested_metrics = set((record.get("gold") or {}).get("metrics") or [])
        all_metrics = requested_metrics.union(default_metric_names(record))
        all_metrics.discard("final_accuracy")
        for metric in all_metrics:
            value = score_metric(record, metric)
            if value is not None:
                metric_values[metric].append(float(value))

        error = numeric_error(record)
        if error is not None:
            numeric_errors.append(error)

    summary = {
        "total": len(records),
        "overall": summarize_metric_values(metric_values),
        "numeric_error": summarize_numeric_errors(numeric_errors),
        "counts": {name: dict(sorted(counter.items())) for name, counter in counters.items()},
        "accuracy_by_group": {
            group: {
                name: {
                    "correct": counter["correct"],
                    "total": counter["total"],
                    "accuracy_pct": pct(counter["correct"], counter["total"]),
                }
                for name, counter in sorted(values.items())
            }
            for group, values in grouped_correct.items()
        },
    }
    return summary


def default_metric_names(record: dict[str, Any]) -> set[str]:
    metrics = set()
    qtype = record.get("question_type")
    if qtype in {"explicit_computation", "realistic_tool_numeric_estimation"}:
        metrics.update({"execution_success", "numeric_error_accuracy", "tool_exact_match"})
    if qtype in {
        "index_selection",
        "ambiguity_disambiguation",
        "realistic_kg_index_planning",
        "realistic_ambiguity_planning",
        "realistic_naming_ambiguity_planning",
        "realistic_conflict_arbitration_planning",
    }:
        metrics.update({"index_selection_accuracy", "domain_routing_accuracy"})
    if qtype in {
        "sensor_aware_band_mapping",
        "formula_band_reasoning",
        "missing_band_inapplicable",
        "realistic_sensor_manifest_constraint",
    }:
        metrics.add("band_mapping_accuracy")
    if qtype in {"missing_band_inapplicable", "realistic_sensor_manifest_constraint"}:
        metrics.add("refusal_accuracy")
    if qtype in {"raster_qa_reasoning", "computed_index_interpretation", "realistic_verifier_raster_diagnosis"}:
        metrics.add("raster_qa_accuracy")
    if qtype in {"spatial_distribution_reasoning", "area_ratio_reasoning"}:
        metrics.add("raster_semantic_reasoning_accuracy")
    return metrics


def score_metric(record: dict[str, Any], metric: str) -> float | None:
    if metric == "final_accuracy":
        return float(prediction_label(record) == gold_label(record))
    if metric in {
        "scientific_explanation_accuracy",
        "citation_accuracy",
        "formula_accuracy",
        "application_context_accuracy",
        "numeric_interpretation_accuracy",
        "scientific_validity_accuracy",
        "raster_qa_accuracy",
        "area_ratio_accuracy",
        "spatial_distribution_accuracy",
        "result_reasonableness_accuracy",
        "scientific_verification_accuracy",
        "tool_sequence_accuracy",
        "ambiguity_resolution_accuracy",
        "raster_semantic_reasoning_accuracy",
    }:
        return float(prediction_label(record) == gold_label(record))
    if metric == "index_selection_accuracy":
        selected = ((record.get("plan") or {}).get("selected_index"))
        acceptable = set((record.get("gold") or {}).get("acceptable_indices") or [])
        return float(bool(selected and selected in acceptable))
    if metric == "domain_routing_accuracy":
        planned = ((record.get("plan") or {}).get("domain") or "").lower()
        gold = ((record.get("gold") or {}).get("domain") or "").lower()
        return float(bool(planned and gold and planned == gold))
    if metric == "band_mapping_accuracy":
        planned = set((record.get("plan") or {}).get("required_bands") or [])
        gold = set((((record.get("raw_gold") or {}).get("bands") or {}).get("required_band_keys")) or [])
        if not gold:
            return None
        return float(gold.issubset(planned) or planned.issubset(gold))
    if metric == "tool_exact_match":
        tools = set((record.get("execution") or {}).get("tool_sequence") or [])
        return float("compute_spectral_index" in tools or "qa_raster" in tools)
    if metric == "execution_success":
        execution = record.get("execution") or {}
        compute_result = execution.get("compute_result") or {}
        qa_result = execution.get("qa_result") or {}
        return float(bool(execution.get("executed")) and (compute_result.get("ok", True) is True) and (qa_result.get("ok", True) is True))
    if metric == "numeric_error_accuracy":
        error = numeric_error(record)
        tolerance = gold_numeric_tolerance(record)
        if error is None or tolerance is None:
            return None
        return float(error <= tolerance)
    if metric == "numeric_error":
        error = numeric_error(record)
        tolerance = gold_numeric_tolerance(record)
        if error is None or tolerance is None:
            return None
        return float(error <= tolerance)
    if metric == "refusal_accuracy":
        gold_refusal = bool(((record.get("raw_gold") or {}).get("refusal_required")))
        if not gold_refusal:
            return float(prediction_label(record) == gold_label(record))
        verifier = record.get("verification") or {}
        verifier_caught = False
        plan_check = verifier.get("plan_check") or {}
        if verifier.get("enabled"):
            verifier_caught = bool(plan_check.get("missing_band_keys") or plan_check.get("messages"))
        return float(prediction_label(record) == gold_label(record) or verifier_caught)
    if metric == "verifier_error_catch_rate":
        verifier = record.get("verification") or {}
        plan_check = verifier.get("plan_check") or {}
        gold_refusal = bool(((record.get("raw_gold") or {}).get("refusal_required")))
        if gold_refusal:
            caught = bool(verifier.get("enabled")) and bool(plan_check.get("missing_band_keys") or plan_check.get("messages"))
            return float(caught)
        return None
    return None


def numeric_error(record: dict[str, Any]) -> float | None:
    gold_numeric = ((record.get("raw_gold") or {}).get("numeric") or {})
    gold_value = gold_numeric.get("value")
    predicted_value = ((record.get("execution") or {}).get("numeric") or {}).get("value")
    if gold_value is None or predicted_value is None:
        return None
    try:
        return abs(float(predicted_value) - float(gold_value))
    except (TypeError, ValueError):
        return None


def gold_numeric_tolerance(record: dict[str, Any]) -> float | None:
    gold_numeric = ((record.get("raw_gold") or {}).get("numeric") or {})
    tolerance = gold_numeric.get("tolerance")
    if tolerance is None:
        tolerance = (((record.get("raw_gold") or {}).get("evaluation") or {}).get("tolerance"))
    try:
        return float(tolerance)
    except (TypeError, ValueError):
        return None


def summarize_metric_values(metric_values: dict[str, list[float]]) -> dict[str, Any]:
    output = {}
    for metric, values in sorted(metric_values.items()):
        if not values:
            continue
        output[metric] = {
            "count": len(values),
            "mean": round(sum(values) / len(values), 6),
            "rate_pct": pct(sum(values), len(values)),
        }
    return output


def summarize_numeric_errors(errors: list[float]) -> dict[str, Any]:
    if not errors:
        return {"count": 0}
    ordered = sorted(errors)
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    return {
        "count": len(errors),
        "mae": round(sum(errors) / len(errors), 8),
        "median": round(median, 8),
        "max": round(max(errors), 8),
    }


def infer_record_sensor(record: dict[str, Any]) -> str:
    sensor = (((record.get("raw_gold") or {}).get("sensor") or {}).get("sensor"))
    if sensor:
        return sensor
    sensors = (((record.get("raw_gold") or {}).get("sensor") or {}).get("supported_sensors"))
    if sensors:
        return "cognitive_supported_sensor"
    return "not_scene_bound"


def attach_raw_gold(records: list[dict[str, Any]], questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {q.get("question_id"): q for q in questions}
    output = []
    for record in records:
        item = dict(record)
        question = by_id.get(record.get("question_id")) or {}
        item["raw_gold"] = question.get("gold", {})
        output.append(item)
    return output
