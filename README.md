# SpectralIndex-Agent

This release contains the public SI-KG data, Indices-Bench evaluation splits, and the principal code for SpectralIndex-Agent.

- `knowledge_graph/`: the final SI-KG JSON and data documentation.
- `benchmark/`: the final multiple-choice and open-ended benchmark splits with a portable scene manifest.
- `agent/`: the planner, sensor validator, raster runtime, scientific verifier, and released evaluation entry point.

The repository excludes API keys, provider configurations, experimental logs, construction prompts, PDF-mining traces, intermediate artifacts, and large raster files. Obtain the raster package separately as described in `benchmark/README.md`.

## Quick check

```powershell
python agent/scripts/run_benchmark.py --backend oracle --mode full --limit 3 --output outputs/smoke_predictions.json
```

Image-based runs require the separately distributed raster package to be extracted into the repository root.
