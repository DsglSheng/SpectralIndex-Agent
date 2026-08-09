from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.indices_agent.benchmark_io import load_questions, load_scene_lookup
from agent.indices_agent.runner import RunnerOptions, run_questions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the released SpectralIndex-Agent benchmark pipeline.")
    parser.add_argument("--questions", type=Path, default=ROOT / "benchmark/data/questions/formal_3000.json")
    parser.add_argument("--scene-manifest", type=Path, default=ROOT / "benchmark/data/scene_manifests/released_scenes.json")
    parser.add_argument("--mode", default="full", choices=["full", "no_kg", "no_sensor", "no_verifier", "no_tool_execution", "llm_only"])
    parser.add_argument("--backend", default="rule", choices=["oracle", "rule", "llm"])
    parser.add_argument("--config-path", type=Path)
    parser.add_argument("--model-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/predictions.json")
    args = parser.parse_args()

    questions = load_questions(args.questions, limit=args.limit)
    scenes = load_scene_lookup(args.scene_manifest)
    options = RunnerOptions(
        mode=args.mode,
        backend=args.backend,
        config_path=str(args.config_path) if args.config_path else None,
        model_index=args.model_index,
    )
    records = asyncio.run(run_questions(questions, scenes, options, concurrency=args.concurrency))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"records": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    correct = sum(record.get("prediction", {}).get("answer_label") == record.get("gold", {}).get("answer_label") for record in records)
    summary = {"n": len(records), "correct": correct, "accuracy": correct / len(records) if records else 0.0}
    args.output.with_name(args.output.stem + "_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Predictions written to: {args.output}")
    print(f"Final accuracy: {summary['accuracy']:.1%}")


if __name__ == "__main__":
    main()
