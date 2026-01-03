# MONOSET: Modular Geometric Control in RL Post-Training

**Research Question:** How does RL post-training alter a model's internal geometry to improve task competence?

## Core Hypotheses

1. **Negative Suppression Hypothesis:** RL learns to identify and subtract "failure mode" features rather than amplifying success features.
2. **Natural LoRA Hypothesis:** RL weight updates (ΔW) are intrinsically low-rank.
3. **Geometric Modularity:** Different task competences live in orthogonal activation subspaces.

## Quick Start (Colab A100)

1. Upload this repository to Colab or mount from Google Drive
2. Open either notebook in Colab with **A100 GPU runtime**
3. Run cells in order

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `geometry_shards.ipynb` | Original competence shards analysis: near-boundary data, subspace geometry, causal ablation |
| `suppression_lowrank.ipynb` | **Main notebook:** Suppression hypothesis, weight geometry, causal sweep at multiple layers |

## Project Structure

```
MATS2/
├── notebooks/
│   ├── geometry_shards.ipynb         # Geometric modularity experiments
│   └── suppression_lowrank.ipynb     # Suppression & low-rank experiments
├── data/prompts/
│   ├── json_strict.jsonl          # Pre-made JSON constraint prompts
│   └── math_hard.jsonl            # Pre-made math multiplication prompts
├── artifacts/                     # Cache directory (auto-generated)
├── final_report/                  # Output plots and narrative
└── README.md
```

## Key Features

- **Self-Contained Notebooks:** All code is defined within notebook cells - no external imports needed
- **GPU Optimized:** Batched generation, batched activation collection, batched steering
- **Caching:** Intermediate results cached to disk for fast re-runs
- **FAST_MODE:** Toggle for quick exploratory runs vs. full analysis

## Models

| Model | ID |
|-------|-----|
| Base | `liquidai/LFM2-2.6B` |
| RL-Aligned | `liquidai/LFM2-2.6B-Exp` |

## Experiments

### Experiment A: Causal Steering (Suppression Hypothesis)
- Extract "failure mode" directions (syntax errors, constraint failures)
- Test inject (add failure feature) vs suppress (remove failure feature)
- **Patch J:** Steer at multiple layers (probe, causal, upstream)

### Experiment B: Natural LoRA (Weight Geometry)
- Compute stable rank of ΔW = W_RL - W_Base
- Compare against random matrices
- **Patch K:** Group layers into Early/Causal/Late windows

### Experiment C: Semantic Triangulation
- Build subspace shards for JSON, XML, Math
- Measure principal angles between subspaces
- Validate: syntax domains (JSON ↔ XML) closer than (JSON ↔ Math)

## Output

Results are saved to `final_report/`:
- `plots/` - Steering curves, spectrum plots, semantic heatmaps
- `data/` - JSON files with raw results
- `narrative.md` - Auto-generated research summary
