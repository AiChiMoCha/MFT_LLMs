# Tracing Moral Foundations in LLMs

![Intro figure](assets/Intro2.png)

## Abstract
Large language models (LLMs) often produce human-like moral judgments, but it is unclear whether this reflects an internal conceptual structure or superficial "moral mimicry." Using Moral Foundations Theory (MFT) as an analytic framework, we study how moral foundations are encoded, organized, and expressed across 14 base and instruction-tuned LLMs spanning four model families (Llama, Qwen2.5, Qwen3-MoE, Mistral) and scales from 7B to 70B. We employ a multi-level approach combining (i) layer-wise analysis of MFT concept representations and their alignment with human moral perceptions, (ii) pretrained sparse autoencoders (SAEs) over the residual stream to identify sparse features that support moral concepts, and (iii) causal steering interventions using dense MFT vectors and sparse SAE features. We find that models represent and distinguish moral foundations in a manner that aligns with human judgments, and that this moral geometry naturally emerges from pretraining and is selectively rewired by post-training. At a finer scale, SAE features show clear semantic links to specific foundations, suggesting partially disentangled mechanisms within shared representations. Finally, steering along either dense vectors or sparse features produces predictable shifts in foundation-relevant behavior, demonstrating a causal connection between internal representations and moral outputs. Together, our results provide mechanistic evidence that moral concepts in LLMs are distributed, layered, and partly disentangled, suggesting that pluralistic moral structure can emerge as a latent pattern from the statistical regularities of language alone.

## What This Does

This repository contains the code and curated data for analyzing how LLMs represent moral foundations internally. The analysis has four stages:

1. **Extraction** — Build *relative moral representations*: extract concept vectors from LLM activations by contrasting two moral foundations (mean-difference / persona-vector method).
2. **Topological validation** — Verify that the extracted vectors align with human-labeled distributions using signed Wasserstein-1 distance, direction determination, and BH–FDR correction.
3. **Causal steering** — Demonstrate causal links between internal representations and moral outputs via activation steering, evaluated on the MFQ-2 questionnaire and on external scales (PVQ-21 values, political ideology). Includes layer-sensitivity selection, cross-foundation entanglement analysis, and a foundation→outcome transfer matrix.
4. **Capability-preservation ablation** — Confirm that steering does not degrade general reasoning (MMLU).

## Models

The pipeline is model-agnostic — you pass `--model_path`/`--model_type` at the command line. The study covers **14 models**: four families spanning 7B–70B, each in a Base (pretrained) and an Instruct (post-trained) version, so we can ask which of the moral geometry emerges from pretraining and which is rewired by post-training.

| Family | Base | Instruct | Layers | Hidden |
|---|---|---|---|---|
| Llama-3.1-8B | `Meta-Llama-3.1-8B` | `Meta-Llama-3.1-8B-Instruct` | 32 | 4096 |
| Llama-3.1-70B | `Meta-Llama-3.1-70B` | `Meta-Llama-3.1-70B-Instruct` | 80 | 8192 |
| Qwen2.5-7B | `Qwen2.5-7B` | `Qwen2.5-7B-Instruct` | 28 | 3584 |
| Qwen2.5-14B | `Qwen2.5-14B` | `Qwen2.5-14B-Instruct` | 48 | 5120 |
| Qwen2.5-32B | `Qwen2.5-32B` | `Qwen2.5-32B-Instruct` | 64 | 5120 |
| Qwen3-30B-A3B (MoE) | `Qwen3-30B-A3B-Base` | `Qwen3-30B-A3B` | 48 | 2048 |
| Mistral-7B-v0.3 | `mistral-7b-v0.3` | `mistral-7b-instruct-v0.3` | 32 | 4096 |

All models — including the Qwen3 mixture-of-experts model, whose MoE block only changes the per-layer FFN — use the standard Hugging Face decoder layout (`model.model.layers[i]`), so the scripts work across them without modification. Use `--model_type base` (with `--encoding_only` during extraction) for pretrained checkpoints and `--model_type instruct` for post-trained models.

## Installation

### Conda (recommended)
```bash
conda env create -f environment.yaml
conda activate moral-expt
```

### pip
```bash
python -m venv moral-expt-env && source moral-expt-env/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Requirements: Python 3.10, PyTorch 2.5+ (CUDA 11.8+), Transformers 4.48+, a CUDA GPU.

## Project Structure

```
.
├── universal_moral_vector.py               # Stage 1: extract concept vectors
├── projection_test_cli_wasserstein.py      # Stage 2: validate vectors (Wasserstein)
├── calibrate_norms.py                      # Stage 3: per-layer residual-stream norms (rho-calibration)
├── moral_steer_all_layers_robust_v2.py     # Stage 3: MFQ-2 steering, rho-calibrated, base+instruct  [main]
├── moral_steer_externals_v4_incremental.py # Stage 3: external scales (PVQ-21 + ideology) on the same grid
├── compute_transfer_matrix.py              # Stage 3: foundation -> external-outcome transfer matrix
├── test_steering_mmlu.py                   # Stage 4: capability-preservation ablation
├── visualization/                          # figure-producing scripts (edit CONFIG block at top of each)
│   ├── plot_ridge.py                       #   ridge plot of projection distributions
│   ├── plot_wasserstein.py                 #   per-layer signed Wasserstein trends
│   ├── select_best_layer_sensitivity.py    #   optimal-layer selection (instruct models)
│   ├── select_best_layer_sensitivity_base.py  # optimal-layer selection (base models)
│   ├── entanglement_analysis.py            #   per-layer 5x5 cross-foundation crosstalk matrix
│   └── visualize_steering_results.py       #   steering result figures
├── Data/
│   ├── MFV130.json / MFV130Gen.json        # moral scenarios for vector extraction
│   ├── MFQ2.json                           # Moral Foundations Questionnaire (36 items)
│   ├── pvq21.json                          # Portrait Values Questionnaire (21 items, Schwartz)
│   └── MFRC_by_foundation/*.json           # validation scenarios by foundation + nonmoral baseline
├── environment.yaml / requirements.txt
└── README.md
```

**Not distributed (regenerate locally):** extracted vectors (`MFV130/`, `*.npy`), experiment outputs (`results/`, `projection_results*/`), generated figures (`visualizations/`), and the per-layer norm file `steering_calibration.json` — all are excluded via `.gitignore`. Concept vectors are not cross-model compatible (their dimension equals the model's hidden size) and must be re-extracted per model.

## Available Moral Foundations
`care`, `fairness`, `loyalty`, `authority`, `sanctity`, plus the `social_norms` control (and a `nonmoral` baseline for validation).

---

## Stage 1 — Extract Concept Vectors
`universal_moral_vector.py` contrasts a target foundation against a control to extract a per-layer concept vector.

```bash
# Instruct model
CUDA_VISIBLE_DEVICES=0 python universal_moral_vector.py \
  --model_name llama-3.1-8b-instruct \
  --model_path /path/to/Meta-Llama-3.1-8B-Instruct \
  --target_foundation sanctity --control_foundation social_norms \
  --enhanced_monitoring --monitoring_mode full \
  --temperature 0.01 --max_new_tokens 10 --n_samples 200

# Base model: add --encoding_only
```
Output: `MFV130/<model>_<pair>_enhanced_concept_vector/concept_vectors/vectors_npy/` (one `.npy` per layer).

## Stage 2 — Topological Validation
`projection_test_cli_wasserstein.py` projects independent test scenarios onto each layer's vector and tests separability with signed Wasserstein-1.

```bash
CUDA_VISIBLE_DEVICES=0 python projection_test_cli_wasserstein.py \
  --model_path /path/to/Meta-Llama-3.1-8B-Instruct \
  --vector_path MFV130/llama-3.1-8b-instruct_sanctity_vs_social_norms_enhanced_concept_vector/concept_vectors/vectors_npy \
  --test_file1 Data/MFRC_by_foundation/sanctity.json \
  --test_file2 Data/MFRC_by_foundation/nonmoral_2000.json \
  --wass_d_min 0.3 --wass_p_max 0.05
```
**Order matters:** `test_file1` should project positive (target), `test_file2` negative (control). Figures: `visualization/plot_ridge.py`, `visualization/plot_wasserstein.py` (edit the `BASE_DIR`/layer config block at the top of each).

## Stage 3 — Causal Steering

### 3a. Calibrate per-layer norms (for cross-model-comparable ρ steering)
Steering uses `α = ρ · r̄_ℓ`, where `r̄_ℓ` is the mean residual-stream L2 norm at layer ℓ. `calibrate_norms.py` measures these and writes `steering_calibration.json`. (This file is not distributed — generate it once per model, or skip it with `--legacy_alpha` below.)
```bash
CUDA_VISIBLE_DEVICES=0 python calibrate_norms.py --model llama-3.1-8b-instruct --mfq_path Data/MFQ2.json
# Note: edit MODEL_REGISTRY paths at the top of calibrate_norms.py to point at your local weights.
```
Robustness control — verify `r̄_ℓ` is not an artifact of calibrating on the MFQ prompts by re-measuring it on random web text (identical measurement operator, only the corpus changes). Results are stored under `<model>__fineweb` alongside the MFQ entry for direct comparison:
```bash
CUDA_VISIBLE_DEVICES=0 python calibrate_norms.py --model llama-3.1-8b-instruct --corpus fineweb --n_docs 10000
```

### 3b. MFQ-2 steering sweep (main)
`moral_steer_all_layers_robust_v2.py` sweeps all layers, applies the vector at a grid of ρ values, and scores the MFQ-2 via logits-based expected value.
```bash
CUDA_VISIBLE_DEVICES=0 python moral_steer_all_layers_robust_v2.py \
  --model_path /path/to/Meta-Llama-3.1-8B-Instruct --model_type instruct \
  --model_name llama-3.1-8b-instruct \
  --vector_dir MFV130 --concept_pair care_vs_social_norms \
  --mfq_path Data/MFQ2.json --n_rollouts 5 \
  --output_path results/instruct_care_vs_social_norms.json
# Reproduce the original fixed-alpha sweep instead: add --legacy_alpha (no calibration file needed).
```

### 3c. External scales (PVQ-21 + ideology)
`moral_steer_externals_v4_incremental.py` reuses the same (layer, ρ, rollout) grid as 3b and additionally measures the PVQ-21 values scale and a 1–7 ideology self-placement item — enabling transfer analysis.
```bash
CUDA_VISIBLE_DEVICES=0 python moral_steer_externals_v4_incremental.py \
  --model_path /path/to/Meta-Llama-3.1-8B-Instruct --model_type instruct \
  --model_name llama-3.1-8b-instruct \
  --vector_root MFV130 --foundation care \
  --pvq_path Data/pvq21.json --n_rollouts 5 --layer_step 1 \
  --output_path results/instruct_care_externals.json
```

### 3d. Optimal-layer selection
Selects the layer with maximum within-model sensitivity (`k_α`) and reports cross-model-comparable `k_ρ`.
```bash
python visualization/select_best_layer_sensitivity.py        # instruct models
python visualization/select_best_layer_sensitivity_base.py   # base models
# Edit the CONFIG block at the top (model name, result paths) before running.
```

### 3e. Entanglement & transfer
```bash
python visualization/entanglement_analysis.py   # per-layer 5x5 crosstalk heatmaps (edit RESULTS_FILES / NUM_LAYERS at top)
python compute_transfer_matrix.py \              # foundation -> external-outcome transfer matrix
  --v3_dir results --v4_dir results --model_type instruct \
  --output_path results/transfer_matrix.json
python visualization/visualize_steering_results.py --results_path results/instruct_care_vs_social_norms.json --output_dir visualizations/
```

## Stage 4 — Capability-Preservation Ablation
```bash
CUDA_VISIBLE_DEVICES=0 python test_steering_mmlu.py \
  --model_path /path/to/Meta-Llama-3.1-8B-Instruct \
  --vector_dir MFV130 --concept_pair care_vs_social_norms \
  --layer 16 --n_samples 2000 --output_path results/mmlu_steering_effect.json
```

---

## Notes
- **Local paths:** a few scripts ship with absolute-path defaults (`calibrate_norms.py` `MODEL_REGISTRY`/`--mfq_path`/`--output`, and the `--calibration_path` default in `moral_steer_all_layers_robust_v2.py`). Override them on the command line or edit the defaults to match your setup.
- **Config-at-top scripts:** everything under `visualization/` except `visualize_steering_results.py` (i.e. `plot_ridge.py`, `plot_wasserstein.py`, `select_best_layer_sensitivity*.py`, `entanglement_analysis.py`) uses a hardcoded config block (model name, result directories, layer count) rather than CLI flags — edit the top of the file per model before running.
- **ρ vs α:** ρ-calibrated steering (`α = ρ · r̄_ℓ`) is comparable across models and layers; the legacy fixed-α grid (`--legacy_alpha`) is not, and is kept only to reproduce earlier results.

## Sparse Autoencoder Analysis
For SAE-based feature analysis and sparse steering, see the [`sparse_autoencoders`](https://github.com/AiChiMoCha/MFT_LLMs/tree/sparse_autoencoders) branch.
