# Indices-Bench data

This directory contains the final benchmark data used in the manuscript.

| Evaluation setting | File | Records |
| --- | --- | ---: |
| Formal multiple-choice benchmark | `data/questions/formal_3000.json` | 3,000 |
| Module-hard multiple-choice benchmark | `data/questions/module_hard_600.json` | 600 |
| External blind holdout | `data/questions/external_holdout_300.json` | 300 |
| Open-ended workflow reports | `data/open_ended/open_ended_600.json` | 600 |

The multiple-choice files contain knowledge-QA, image-computation, and image-cognition questions. `data/scene_manifests/released_scenes.json` maps the released scenes to portable paths for their input bands. All paths stored in the released question files are relative to the repository root.

## Raster assets

Raster files are distributed separately to keep the GitHub repository lightweight. Download `raster_assets.zip` from [Baidu Netdisk](https://pan.baidu.com/s/1BY1x_ABI_v87J0oFm8aJlQ?pwd=pe4c) (extraction code: `pe4c`) and extract it into the repository root. The archive recreates `benchmark/raster_assets/`, including `source_chips/` for input bands and `computed_indices/` for index rasters used by numeric, raster-quality-assurance, and spatial-interpretation items.

Gold fields are included for evaluation and auditing. They are evaluator-only during agent inference and should not be passed to an evaluated system.
