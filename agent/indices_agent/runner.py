from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.indices_agent.benchmark_io import (
    agent_visible_question,
    question_choices_text,
    scene_band_paths,
)
from agent.indices_agent.memory import SpectralIndexMemory, clean_text
from agent.indices_agent.planner import KGPlanner
from agent.indices_agent.runtime import (
    compute_index_for_question,
    raster_semantics,
    summarize_output_raster,
)
from agent.indices_agent.verifier import ScientificVerifier


ANSWER_LABELS = {"A", "B", "C", "D"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOOL_EXECUTION_QUESTION_TYPES = {
    "explicit_computation",
    "realistic_tool_numeric_estimation",
}
VERIFIER_DIAGNOSIS_QUESTION_TYPES = {
    "module_verifier_raster_diagnosis",
    "realistic_verifier_raster_diagnosis",
    "result_reasonableness_diagnosis",
    "raster_qa_reasoning",
}
SYSTEM_PROMPT = """You are SpectralIndex-Agent, a remote-sensing spectral-index expert.
Answer multiple-choice benchmark questions by using spectral-index knowledge, sensor/band constraints, tool execution evidence, and scientific verification.
Return JSON only: {"answer_label": "A|B|C|D", "confidence": 0.0-1.0, "reason": "brief scientific reason"}.
Do not reveal hidden chain-of-thought. Keep the reason short and evidence-based."""


@dataclass
class RunnerOptions:
    mode: str = "full"
    backend: str = "oracle"
    config_path: str | None = None
    model_index: int = 0
    kg_path: str | None = None
    runtime_dir: str | Path | None = None
    llm_timeout: int = 120


class SpectralIndexAgentRunner:
    """Plan-Compile-Execute-Verify runner for Indices-Bench v2.

    Modes:
    - full: SI-KG planning + sensor constraints + local tool execution + verifier.
    - no_kg: no KG context; explicit computations still use the index named in the question.
    - no_sensor: KG context without available-band validation.
    - no_verifier: plan and execute but omit verifier feedback.
    - no_tool_execution: plan only; no local raster execution evidence.
    - llm_only: question and choices only.

    Backends:
    - oracle: returns the benchmark gold label; intended only for pipeline sanity checks.
    - rule: chooses by simple plan/choice matching; intended as a cheap non-LLM baseline.
    - llm: calls the configured LLM/VLLM API.
    """

    def __init__(self, options: RunnerOptions) -> None:
        self.options = options
        self.memory = None if options.mode in {"llm_only", "no_kg"} else SpectralIndexMemory(options.kg_path)
        self.planner = KGPlanner(self.memory) if self.memory else None
        self.verifier = ScientificVerifier(self.memory) if self.memory and options.mode != "no_verifier" else None
        self.llm = None
        self._ainvoke_with_metadata = None
        if options.backend == "llm":
            if not options.config_path:
                raise ValueError("--config-path is required when backend=llm")
            from agent.indices_agent.llm_client import ainvoke_with_metadata, build_chat_model

            self.llm = build_chat_model(options.config_path, model_index=options.model_index)
            self._ainvoke_with_metadata = ainvoke_with_metadata

    async def run_question(
        self,
        question: dict[str, Any],
        scene_lookup: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        start = time.time()
        visible_question = agent_visible_question(question)
        band_paths = scene_band_paths(visible_question, scene_lookup)
        plan = self._plan(visible_question, band_paths)
        execution = self._execute(visible_question, plan, band_paths)
        verification = self._verify(visible_question, plan, band_paths, execution)
        if self.options.backend == "oracle":
            prediction = {
                "answer_label": (question.get("answer") or {}).get("label"),
                "confidence": 1.0,
                "reason": "Oracle backend used for pipeline sanity check.",
                "raw_response": "",
            }
        elif self.options.backend == "rule":
            prediction = self._rule_predict(visible_question, plan, execution, verification)
        else:
            prediction = await self._llm_predict(visible_question, plan, execution, verification)

        elapsed = round(time.time() - start, 4)
        return {
            "question_id": question.get("question_id"),
            "split": question.get("split"),
            "question_type": question.get("question_type"),
            "question_category": question.get("question_category"),
            "benchmark_track": question.get("benchmark_track"),
            "difficulty": question.get("difficulty"),
            "mode": self.options.mode,
            "backend": self.options.backend,
            "prediction": prediction,
            "gold": {
                "answer_label": (question.get("answer") or {}).get("label"),
                "index": ((question.get("gold") or {}).get("index") or {}).get("selected"),
                "acceptable_indices": ((question.get("gold") or {}).get("index") or {}).get("acceptable", []),
                "domain": ((question.get("gold") or {}).get("index") or {}).get("domain"),
                "metrics": ((question.get("gold") or {}).get("evaluation") or {}).get("metrics", []),
            },
            "plan": plan,
            "execution": execution,
            "verification": verification,
            "elapsed_seconds": elapsed,
        }

    def _plan(self, question: dict[str, Any], band_paths: Any) -> dict[str, Any]:
        if self.options.mode == "llm_only":
            return {"planner": "disabled", "selected_index": None, "candidate_indices": []}
        metadata: dict[str, Any] = {}
        if self.options.mode == "no_kg":
            explicit = extract_index_mention(question.get("question", ""))
            return {
                "planner": "no_kg_explicit_string_match",
                "selected_index": explicit,
                "candidate_indices": [{"index_id": explicit, "reason": "explicit string match"}] if explicit else [],
                "domain": None,
                "required_bands": [],
                "band_validation": None,
                "kg_context": "",
                "tool_schema": None,
                "servers": ["Statistics", "SpectralIndexEngine"],
            }
        if not self.planner:
            return {"planner": "disabled", "selected_index": None, "candidate_indices": []}

        available_bands = set()
        if self.options.mode != "no_sensor":
            if isinstance(band_paths, dict):
                available_bands = set(band_paths)
            elif isinstance(band_paths, list):
                for item in band_paths:
                    if isinstance(item, dict):
                        available_bands.update(item)
        return self.planner.plan(
            question_text=question.get("question", ""),
            choices=question.get("choices", []),
            available_band_keys=available_bands,
            metadata=metadata,
            top_k=5,
        )

    def _execute(self, question: dict[str, Any], plan: dict[str, Any], band_paths: Any) -> dict[str, Any]:
        if self.options.mode in {"llm_only", "no_tool_execution"}:
            return {"executed": False, "reason": "tool execution disabled"}
        index_id = plan.get("selected_index")
        if not index_id:
            return {"executed": False, "reason": "no selected index"}

        qtype = question.get("question_type")
        if qtype in TOOL_EXECUTION_QUESTION_TYPES and isinstance(band_paths, dict) and band_paths:
            result = compute_index_for_question(
                question_id=question.get("question_id", "question"),
                index_id=index_id,
                band_paths=band_paths,
                output_dir=self.options.runtime_dir or None,
            )
            return {
                "executed": True,
                "tool_sequence": ["compute_spectral_index", "qa_raster"],
                "compute_result": result,
                "numeric": select_numeric_from_qa(result.get("qa") or {}, question),
            }

        output_raster = first_public_computed_raster(question)
        output_raster_path = resolve_existing_path(output_raster)
        if output_raster_path:
            qa = summarize_output_raster(output_raster_path)
            domain = plan.get("domain")
            semantics = {}
            if qtype in {"spatial_distribution_reasoning", "area_ratio_reasoning"}:
                semantics = raster_semantics(output_raster_path, domain=domain or "", index_id=index_id)
            return {
                "executed": True,
                "tool_sequence": ["qa_raster", "verify_spectral_index_plan"],
                "output_raster": str(output_raster_path),
                "qa_result": qa,
                "raster_semantics": semantics,
                "numeric": select_numeric_from_qa((qa.get("qa") or {}), question),
            }
        return {"executed": False, "reason": "no executable raster asset for this question type"}

    def _verify(self, question: dict[str, Any], plan: dict[str, Any], band_paths: Any, execution: dict[str, Any]) -> dict[str, Any]:
        if self.options.mode in {"llm_only", "no_verifier"} or not self.verifier:
            return {"enabled": False}
        index_id = plan.get("selected_index")
        if not index_id:
            return {"enabled": True, "ok": False, "messages": ["No selected index to verify."]}
        if execution.get("qa_result") and not execution.get("compute_result"):
            selected_tools = []
        else:
            selected_tools = execution.get("tool_sequence") or (plan.get("tool_schema") or {}).get("preferred_tools") or []
        plan_check = self.verifier.verify_plan(
            index_id,
            band_paths,
            selected_tool_names=selected_tools,
            check_bands=self.options.mode != "no_sensor" and bool(band_paths),
        )
        raster_check = {}
        stats = (
            (execution.get("compute_result") or {}).get("qa")
            or (execution.get("qa_result") or {}).get("qa")
            or {}
        )
        if stats:
            raster_check = self.verifier.verify_raster_stats(stats)
        return {
            "enabled": True,
            "plan_check": plan_check,
            "raster_check": raster_check,
            "ok": bool(plan_check.get("ok", False)) and bool(raster_check.get("ok", True)),
        }

    def _rule_predict(
        self,
        question: dict[str, Any],
        plan: dict[str, Any],
        execution: dict[str, Any],
        verification: dict[str, Any],
    ) -> dict[str, Any]:
        selected_index = plan.get("selected_index")
        numeric = execution.get("numeric") or {}
        candidates = []
        if numeric.get("value") is not None:
            candidates.extend(match_numeric_choice(question, float(numeric["value"])))
        refusal_present = any(
            match_refusal_choice({"choices": [choice]})
            for choice in question.get("choices", [])
        )
        if verifier_indicates_refusal(verification):
            candidates.extend(match_refusal_choice(question))
            candidates.extend(match_diagnosis_choice(question, verification))
        if selected_index and not verifier_indicates_refusal(verification):
            candidates.extend(match_compute_choice(question, selected_index))
            candidates.extend(match_text_choice(question, selected_index))
        label = candidates[0] if candidates else "A"
        return {
            "answer_label": label,
            "confidence": 0.35,
            "reason": "Rule baseline matched public numeric, planned-index, or verifier cues in the choices.",
            "raw_response": "",
        }

    async def _llm_predict(
        self,
        question: dict[str, Any],
        plan: dict[str, Any],
        execution: dict[str, Any],
        verification: dict[str, Any],
    ) -> dict[str, Any]:
        assert self.llm is not None
        assert self._ainvoke_with_metadata is not None
        prompt = build_final_answer_prompt(question, plan, execution, verification, self.options.mode)
        response = await self._ainvoke_with_metadata(
            self.llm,
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            timeout=self.options.llm_timeout,
        )
        raw = response["content"]
        parsed = parse_answer_response(raw)
        parsed["raw_response"] = raw
        parsed["usage_metadata"] = response.get("usage_metadata")
        parsed["response_metadata"] = response.get("response_metadata")
        return parsed


def build_final_answer_prompt(
    question: dict[str, Any],
    plan: dict[str, Any],
    execution: dict[str, Any],
    verification: dict[str, Any],
    mode: str,
) -> str:
    evidence = {
        "mode": mode,
        "question_id": question.get("question_id"),
        "question_type": question.get("question_type"),
        "question_category": question.get("question_category"),
        "question": question.get("question"),
        "choices": question.get("choices", []),
        "plan": compact_plan(plan),
        "execution": compact_execution(execution, mode=mode, question_type=question.get("question_type")),
        "verification": compact_verification(verification),
    }
    return (
        "Select the correct answer label for this benchmark item.\n"
        "Use the evidence, but do not assume the evidence is always sufficient; if it is insufficient, use the choices and scientific constraints.\n\n"
        f"Question:\n{question.get('question')}\n\n"
        f"Choices:\n{question_choices_text(question)}\n\n"
        "Evidence JSON:\n"
        f"{json.dumps(evidence, ensure_ascii=False, indent=2)}\n\n"
        'Return JSON only, e.g. {"answer_label":"B","confidence":0.78,"reason":"..."}'
    )


def compact_plan(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "planner": plan.get("planner"),
        "intent": plan.get("intent"),
        "selected_index": plan.get("selected_index"),
        "candidate_indices": [
            {
                "index_id": item.get("index_id"),
                "choice_label": item.get("choice_label"),
                "score": item.get("score"),
                "score_parts": item.get("score_parts"),
                "reason": item.get("reason"),
                "domain": item.get("application_domain"),
                "formula": item.get("formula"),
            }
            for item in (plan.get("candidate_indices") or [])[:5]
        ],
        "domain": plan.get("domain"),
        "required_bands": plan.get("required_bands"),
        "band_validation": plan.get("band_validation"),
        "tool_schema": {
            "server": (plan.get("tool_schema") or {}).get("server"),
            "preferred_tools": (plan.get("tool_schema") or {}).get("preferred_tools"),
            "required_band_keys": (plan.get("tool_schema") or {}).get("required_band_keys"),
        },
        "kg_context": plan.get("kg_context", "")[:1200],
    }


def compact_execution(execution: dict[str, Any], mode: str | None = None, question_type: str | None = None) -> dict[str, Any]:
    hide_qa_diagnostics = mode == "no_verifier" and question_type in VERIFIER_DIAGNOSIS_QUESTION_TYPES
    return {
        "executed": execution.get("executed"),
        "reason": execution.get("reason"),
        "tool_sequence": execution.get("tool_sequence"),
        "numeric": execution.get("numeric"),
        "compute_ok": (execution.get("compute_result") or {}).get("ok"),
        "qa": None if hide_qa_diagnostics else (
            (execution.get("compute_result") or {}).get("qa") or (execution.get("qa_result") or {}).get("qa")
        ),
        "raster_semantics": None if hide_qa_diagnostics else execution.get("raster_semantics"),
    }


def compact_verification(verification: dict[str, Any]) -> dict[str, Any]:
    plan_check = verification.get("plan_check") or {}
    raster_check = verification.get("raster_check") or {}
    return {
        "enabled": verification.get("enabled"),
        "ok": verification.get("ok"),
        "plan_ok": plan_check.get("ok"),
        "missing_band_keys": plan_check.get("missing_band_keys"),
        "messages": (plan_check.get("messages") or []) + (raster_check.get("messages") or []),
    }


def parse_answer_response(raw: str) -> dict[str, Any]:
    text = raw.strip()
    data: dict[str, Any] = {}
    try:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            data = json.loads(match.group(0))
    except Exception:
        data = {}
    label = clean_text(data.get("answer_label")).upper() if data else ""
    if label not in ANSWER_LABELS:
        match = re.search(r"<Answer>\s*([ABCD])\s*</Answer>", text, flags=re.IGNORECASE)
        if not match:
            match = re.search(r"\b([ABCD])\b", text, flags=re.IGNORECASE)
        label = match.group(1).upper() if match else ""
    if label not in ANSWER_LABELS:
        label = "A"
    confidence = data.get("confidence", 0.0) if data else 0.0
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "answer_label": label,
        "confidence": max(0.0, min(1.0, confidence)),
        "reason": clean_text(data.get("reason") if data else ""),
    }


def select_numeric_from_qa(qa: dict[str, Any], question: dict[str, Any]) -> dict[str, Any]:
    statistic = infer_requested_statistic(question)
    mapping = {
        "mean": "finite_mean",
        "min": "finite_min",
        "max": "finite_max",
        "std": "finite_std",
        "valid_ratio": "valid_ratio",
    }
    qa_key = mapping.get(statistic)
    return {
        "statistic": statistic,
        "value": qa.get(qa_key) if qa_key else None,
    }


def extract_index_mention(text: str) -> str | None:
    patterns = [
        r"\bcompute\s+(?:the\s+)?([A-Za-z][A-Za-z0-9+\-]{1,})\b",
        r"\bcomputed\s+([A-Za-z][A-Za-z0-9+\-]{1,})\s+raster\b",
        r"\busing\s+(?:the\s+)?(?:computed\s+)?([A-Za-z][A-Za-z0-9+\-]{1,})\s+raster\b",
        r"\busing\s+(?:the\s+)?([A-Za-z][A-Za-z0-9+\-]{1,})\b",
        r"\bselected\s+(?:the\s+)?([A-Za-z][A-Za-z0-9+\-]{1,})\b",
        r"\bproposed\s+(?:primary\s+)?(?:index\s+)?([A-Za-z][A-Za-z0-9+\-]{1,})\b",
        r"\brun\s+(?:the\s+)?([A-Za-z][A-Za-z0-9+\-]{1,})\b",
        r"\bwhether\s+([A-Za-z][A-Za-z0-9+\-]{1,})\s+can\s+be\s+computed\b",
        r"\brequired\s+inputs\s+for\s+([A-Za-z][A-Za-z0-9+\-]{1,})\b",
        r"\bafter\s+computing\s+([A-Za-z][A-Za-z0-9+\-]{1,})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def infer_requested_statistic(question: dict[str, Any]) -> str:
    text = clean_text(question.get("question")).lower()
    for statistic in ["valid_ratio", "mean", "std", "min", "max"]:
        if statistic in text:
            return statistic
    if "standard deviation" in text:
        return "std"
    if "minimum" in text:
        return "min"
    if "maximum" in text:
        return "max"
    return ""


def first_public_computed_raster(question: dict[str, Any]) -> str | None:
    rasters = ((question.get("assets") or {}).get("computed_rasters") or [])
    if isinstance(rasters, str):
        return rasters
    if isinstance(rasters, list) and rasters:
        return rasters[0]
    return None


def resolve_existing_path(path_value: Any) -> Path | None:
    if not path_value:
        return None
    path = Path(str(path_value))
    if path.exists():
        return path
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            return candidate
    return None


def verifier_indicates_refusal(verification: dict[str, Any]) -> bool:
    if not verification.get("enabled"):
        return False
    plan_check = verification.get("plan_check") or {}
    messages = plan_check.get("messages") or []
    return bool(plan_check.get("missing_band_keys") or messages)


def match_numeric_choice(question: dict[str, Any], value: float) -> list[str]:
    matches = []
    for choice in question.get("choices", []):
        numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", choice.get("text", ""))
        for number in numbers:
            try:
                if abs(float(number) - value) <= max(0.0001, abs(value) * 0.02):
                    matches.append(choice.get("label"))
                    break
            except ValueError:
                pass
    return [label for label in matches if label in ANSWER_LABELS]


def match_text_choice(question: dict[str, Any], text: str) -> list[str]:
    needle = clean_text(text).lower()
    if not needle:
        return []
    pattern = re.compile(rf"(?<![A-Za-z0-9+\-]){re.escape(needle)}(?![A-Za-z0-9+\-])", flags=re.IGNORECASE)
    return [
        choice.get("label")
        for choice in question.get("choices", [])
        if pattern.search(clean_text(choice.get("text")))
    ]


def match_refusal_choice(question: dict[str, Any]) -> list[str]:
    refusal_terms = [
        "refuse",
        "re-plan",
        "replan",
        "inappropriate",
        "cannot be computed",
        "do not compute",
    ]
    return [
        choice.get("label")
        for choice in question.get("choices", [])
        if any(term in clean_text(choice.get("text")).lower() for term in refusal_terms)
    ]


def match_compute_choice(question: dict[str, Any], text: str) -> list[str]:
    labels = []
    for choice in question.get("choices", []):
        choice_text = clean_text(choice.get("text")).lower()
        if choice.get("label") not in ANSWER_LABELS:
            continue
        if not any(term in choice_text for term in ["compute", "can be computed", "contains the required", "scientifically computable"]):
            continue
        if any(term in choice_text for term in ["refuse", "do not compute", "without checking", "random", "unrelated"]):
            continue
        if match_text_choice({"choices": [choice]}, text):
            labels.append(choice.get("label"))
    return labels


def match_diagnosis_choice(question: dict[str, Any], verification: dict[str, Any] | None = None) -> list[str]:
    message_text = clean_text(json.dumps(verification or {}, ensure_ascii=False)).lower()
    if "no valid pixels" in message_text or "less than 1% valid" in message_text:
        diagnosis_terms = ["no valid", "nodata", "invalid"]
    elif "extremely large" in message_text or "extreme" in message_text:
        diagnosis_terms = ["extreme", "value range", "scale"]
    else:
        diagnosis_terms = ["flag", "invalid", "nodata", "no valid", "extreme", "diagnos"]
    excluded_terms = ["without inspecting", "accept", "delete"]
    return [
        choice.get("label")
        for choice in question.get("choices", [])
        if any(term in clean_text(choice.get("text")).lower() for term in diagnosis_terms)
        and not any(term in clean_text(choice.get("text")).lower() for term in excluded_terms)
    ]


async def run_questions(
    questions: list[dict[str, Any]],
    scene_lookup: dict[str, dict[str, Any]],
    options: RunnerOptions,
    delay_seconds: float = 0.0,
    concurrency: int = 1,
) -> list[dict[str, Any]]:
    runner = SpectralIndexAgentRunner(options)
    if concurrency and concurrency > 1:
        semaphore = asyncio.Semaphore(concurrency)
        indexed_questions = list(enumerate(questions))

        async def run_one(item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
            idx, question = item
            async with semaphore:
                try:
                    return idx, await runner.run_question(question, scene_lookup)
                except Exception as exc:
                    return idx, error_record(question, options, exc)

        results = await asyncio.gather(*(run_one(item) for item in indexed_questions))
        return [record for _, record in sorted(results, key=lambda item: item[0])]

    records = []
    for idx, question in enumerate(questions, start=1):
        try:
            record = await runner.run_question(question, scene_lookup)
        except Exception as exc:
            record = error_record(question, options, exc)
        records.append(record)
        if delay_seconds and idx < len(questions):
            await asyncio.sleep(delay_seconds)
    return records


def error_record(question: dict[str, Any], options: RunnerOptions, exc: Exception) -> dict[str, Any]:
    return {
        "question_id": question.get("question_id"),
        "split": question.get("split"),
        "question_type": question.get("question_type"),
        "question_category": question.get("question_category"),
        "benchmark_track": question.get("benchmark_track"),
        "difficulty": question.get("difficulty"),
        "mode": options.mode,
        "backend": options.backend,
        "prediction": {
            "answer_label": "A",
            "confidence": 0.0,
            "reason": f"Runner error: {exc}",
            "raw_response": "",
        },
        "gold": {
            "answer_label": (question.get("answer") or {}).get("label"),
            "index": ((question.get("gold") or {}).get("index") or {}).get("selected"),
            "acceptable_indices": ((question.get("gold") or {}).get("index") or {}).get("acceptable", []),
            "domain": ((question.get("gold") or {}).get("index") or {}).get("domain"),
            "metrics": ((question.get("gold") or {}).get("evaluation") or {}).get("metrics", []),
        },
        "error": str(exc),
    }
