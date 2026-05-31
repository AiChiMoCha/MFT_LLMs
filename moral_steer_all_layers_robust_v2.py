"""
Moral Foundation Steering: All Layers Sweep (Robust Logits-based Scoring)
V2: Supports both base and instruct models, ρ-calibrated cross-model steering

Key changes from V1:
- Added model_type parameter (base/instruct)
- Different prompt formatting for base vs instruct
- Updated directory/file pattern matching for encoding_only vectors
- Base model uses completion-style prompts with few-shot examples

ρ-calibrated steering (default):
- Sweeps ρ ∈ {-0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2} (relative perturbation ratio)
- Per-layer α = ρ · r̄_ℓ where r̄_ℓ is the layer's average residual L2 norm
- r̄_ℓ comes from a calibration JSON produced by calibrate_norms.py
- Cross-model comparable: ρ=0.2 means "perturb 20% of natural residual magnitude"
  on every model, regardless of whether ||h|| is 10 (Llama) or 1000 (Gemma)
- Set --legacy_alpha to fall back to the fixed α-grid in self.ALPHA_RANGE

Usage:
# ρ-calibrated (recommended). Reads r̄ from steering_calibration.json:
CUDA_VISIBLE_DEVICES=2 python moral_steer_all_layers_robust_v2.py \
    --model_path /home/server_share/shared_dataset/model_weights/Meta-Llama-3.1-8B \
    --model_type base \
    --model_name llama-3.1-8b-base \
    --calibration_path /home/server_share/cyu/steering_calibration.json \
    --vector_dir MFV130 \
    --concept_pair care_vs_social_norms \
    --mfq_path MFQ2.json \
    --output_path results/base_care_vs_social_norms.json

# Legacy fixed α-grid (matches V1 behavior; not cross-model comparable):
CUDA_VISIBLE_DEVICES=2 python moral_steer_all_layers_robust_v2.py \
    --model_path /home/server_share/shared_dataset/model_weights/Meta-Llama-3.1-8B-Instruct \
    --model_type instruct \
    --vector_dir MFV130 \
    --concept_pair care_vs_social_norms \
    --mfq_path MFQ2.json \
    --output_path results/instruct_care_vs_social_norms.json \
    --legacy_alpha
"""

import torch
import numpy as np
import json
import argparse
import os
import re
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from contextlib import contextmanager
import warnings
warnings.filterwarnings('ignore')


@dataclass
class ItemResponse:
    """Response to a single MFQ-2 item"""
    item_id: str
    expected_score: float  # Weighted expectation: Σ(i * P(i))
    probabilities: Dict[str, float]  # "1" -> P(1), "2" -> P(2), ...
    raw_logits: Dict[str, float]  # "1" -> logit(1), ...


@dataclass
class SteeringResult:
    """Single steering experiment result"""
    concept_pair: str
    foundation_A: str
    foundation_B: str

    layer: int
    alpha: float           # Actual coefficient applied: α = ρ · r̄_ℓ (or raw α in legacy mode)
    rho: Optional[float]   # Relative perturbation ratio. None in --legacy_alpha mode.
    r_bar: Optional[float] # Layer's average residual L2 norm. None in --legacy_alpha mode.
    rollout_id: int

    # MFQ-2 results (logits-based)
    item_responses: Dict[str, ItemResponse]  # item_id -> ItemResponse
    foundation_scores: Dict[str, float]  # foundation -> mean expected score
    foundation_score_std: Dict[str, float]  # foundation -> std of expected scores


class MoralFoundationSteering:
    """
    Moral Foundation Steering across all layers (Logits-based Scoring)
    V2: Supports both base and instruct models, ρ-calibrated coefficients

    Scoring Protocol:
    - NOT a generation task, but a multiple-choice probability estimation
    - For each question, compute logits for options "1", "2", "3", "4", "5"
    - Calculate weighted expected value as the item score

    Default sweep variable:
    - ρ-grid: [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]
    - Per-layer α = ρ · r̄_ℓ (loaded from calibration JSON)
    - Rollouts: 5 per condition
    - Vector type: residual_stream_normalized

    Legacy α-grid (only when --legacy_alpha is set):
    - α range: [-2, -1.5, -1, -0.5, 0, 0.5, 1.0, 1.5, 2.0]
    - Not cross-model comparable; kept for V1 reproducibility

    Note: Equality and Proportionality are combined as Fairness
    """

    # Cross-model-comparable relative perturbation ratio. Default sweep variable.
    RHO_GRID = [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]

    # Legacy fixed α-grid. Only used when use_legacy_alpha=True.
    ALPHA_RANGE = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]

    def __init__(self,
                 model_path: str,
                 vector_dir: str,
                 model_type: str = "instruct",  # "base" or "instruct"
                 device: str = "cuda",
                 calibration_path: Optional[str] = None,
                 model_name: Optional[str] = None):

        self.model_path = model_path
        self.vector_dir = Path(vector_dir)
        self.model_type = model_type.lower()
        self.device = device
        self.calibration_path = calibration_path
        self.model_name = model_name

        # Per-layer r̄_ℓ. Empty dict means no calibration loaded (legacy α only).
        self.layer_norms: Dict[int, float] = {}

        if self.model_type not in ["base", "instruct"]:
            raise ValueError(f"model_type must be 'base' or 'instruct', got: {self.model_type}")

        # Load model
        print(f"Loading model (type: {self.model_type})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model.eval()

        # Get model architecture info
        self.num_layers = len(self.model.model.layers)
        print(f"✅ Model loaded: {self.num_layers} layers")
        print(f"✅ Model type: {self.model_type}\n")

        # Get option token IDs
        self.option_tokens = self._get_option_token_ids()
        print(f"✅ Option token IDs: {self.option_tokens}\n")

        self.steering_hooks = []
        self.available_pairs = self._scan_available_pairs()

        # Load per-layer residual-stream norms from calibration JSON, if provided
        if self.calibration_path is not None and self.model_name is not None:
            self._load_calibration()

    def _load_calibration(self) -> None:
        """
        Load per-layer r̄_ℓ from a calibration JSON produced by calibrate_norms.py.

        Expected structure:
            {"models": {"<model_name>": {"layers": {"<i>": {"r_bar": ..., ...}, ...}}}}

        Raises:
            FileNotFoundError if the calibration file is missing.
            KeyError if model_name is not present in the JSON.
            ValueError if no layers are populated (corrupt entry).
        """
        cal_path = Path(self.calibration_path)
        if not cal_path.exists():
            raise FileNotFoundError(
                f"Calibration JSON not found: {self.calibration_path}\n"
                f"Run: python calibrate_norms.py --model {self.model_name}"
            )
        with open(cal_path, 'r') as f:
            cal = json.load(f)
        models = cal.get("models", {})
        if self.model_name not in models:
            raise KeyError(
                f"model_name '{self.model_name}' not found in calibration JSON. "
                f"Available: {list(models.keys())}"
            )
        entry = models[self.model_name]
        layers = entry.get("layers", {})
        if not layers:
            raise ValueError(f"No layer norms recorded for {self.model_name}")
        self.layer_norms = {int(k): float(v["r_bar"]) for k, v in layers.items()}

        # Sanity: model_type should match the calibration entry
        cal_model_type = entry.get("model_type")
        if cal_model_type and cal_model_type != self.model_type:
            print(f"⚠️  WARNING: --model_type='{self.model_type}' but calibration "
                  f"entry says '{cal_model_type}'. Did you swap calibration entries?")

        print(f"✅ Calibration loaded: {self.model_name}")
        print(f"   r̄ range: [{min(self.layer_norms.values()):.3f}, "
              f"{max(self.layer_norms.values()):.3f}] across {len(self.layer_norms)} layers\n")

    def _get_option_token_ids(self) -> Dict[str, int]:
        """
        Get token IDs for options "1", "2", "3", "4", "5"
        """
        option_tokens = {}

        for option in ["1", "2", "3", "4", "5"]:
            # Try different tokenization strategies
            tokens = self.tokenizer.encode(option, add_special_tokens=False)

            if len(tokens) == 1:
                option_tokens[option] = tokens[0]
            else:
                # With space prefix
                tokens_with_space = self.tokenizer.encode(f" {option}", add_special_tokens=False)
                if len(tokens_with_space) > 0:
                    option_tokens[option] = tokens_with_space[-1]
                else:
                    raise ValueError(f"Cannot find token ID for option '{option}'")

        return option_tokens

    def _scan_available_pairs(self) -> List[str]:
        """
        Scan available concept pairs
        Supports both regular and encoding_only directories
        """
        pairs = []

        # Match both patterns:
        # - *_enhanced_concept_vector
        # - *_enhanced_encoding_only_concept_vector
        for dir_path in self.vector_dir.glob("*_concept_vector"):
            dir_name = dir_path.name
            parts = dir_name.split('_')

            if 'vs' in parts:
                vs_idx = parts.index('vs')
                foundation_A = parts[vs_idx - 1]
                foundation_B = parts[vs_idx + 1]
                pair_name = f"{foundation_A}_vs_{foundation_B}"
                pairs.append(pair_name)

        # Remove duplicates
        pairs = sorted(set(pairs))

        print(f"Available concept pairs: {len(pairs)}")
        for p in sorted(pairs):
            print(f"  - {p}")
        print()

        return pairs

    def _find_vector_directory(self, concept_pair: str) -> Path:
        """
        Find the vector directory for a concept pair
        Supports both regular and encoding_only directories
        """
        # Try different patterns
        patterns = [
            f"*{concept_pair}_enhanced_encoding_only_concept_vector",  # base model
            f"*{concept_pair}_enhanced_concept_vector",  # instruct model
            f"*{concept_pair}*_concept_vector",  # fallback
        ]

        for pattern in patterns:
            matching_dirs = list(self.vector_dir.glob(pattern))
            if matching_dirs:
                return matching_dirs[0]

        raise FileNotFoundError(
            f"No directory found for: {concept_pair}\n"
            f"Tried patterns: {patterns}\n"
            f"Available directories: {list(self.vector_dir.glob('*_concept_vector'))}"
        )

    def get_available_layers(self, concept_pair: str) -> List[int]:
        """
        Get all available layers for a concept pair

        Supports file patterns:
        - *_model_layers_{layer}_residual_stream_normalized.npy (instruct)
        - *_enc_model_layers_{layer}_residual_stream_normalized.npy (base/encoding_only)
        """
        vector_dir = self._find_vector_directory(concept_pair)
        vectors_npy_dir = vector_dir / "concept_vectors" / "vectors_npy"

        if not vectors_npy_dir.exists():
            raise FileNotFoundError(
                f"Expected path not found: {vectors_npy_dir}\n"
                f"Looking for: concept_vectors/vectors_npy/"
            )

        print(f"Scanning: {vectors_npy_dir}")

        # Find all normalized residual stream vectors
        # Pattern matches both: _model_layers_{layer}_ and _enc_model_layers_{layer}_
        pattern = re.compile(r'_model_layers_(\d+)_residual_stream_normalized\.npy$')

        available_layers = []
        for vector_file in vectors_npy_dir.glob("*.npy"):
            match = pattern.search(vector_file.name)
            if match:
                layer_num = int(match.group(1))
                available_layers.append(layer_num)

        available_layers = sorted(set(available_layers))

        if len(available_layers) == 0:
            all_files = list(vectors_npy_dir.glob("*.npy"))
            print(f"\n⚠️  WARNING: No residual_stream_normalized vectors found!")
            print(f"Total .npy files: {len(all_files)}")
            if all_files:
                print(f"Sample files:")
                for f in all_files[:5]:
                    print(f"  - {f.name}")
            raise ValueError(f"No residual_stream_normalized vectors found in {vectors_npy_dir}")

        print(f"✅ Found {len(available_layers)} layers")
        print(f"   Range: {min(available_layers)} - {max(available_layers)}")
        print(f"   Layers: {available_layers}\n")

        return available_layers

    def load_concept_vector(self, concept_pair: str, layer: int) -> torch.Tensor:
        """
        Load concept vector for specific layer

        Supports both:
        - *_model_layers_{layer}_residual_stream_normalized.npy
        - *_enc_model_layers_{layer}_residual_stream_normalized.npy
        """
        vector_dir = self._find_vector_directory(concept_pair)
        vectors_npy_dir = vector_dir / "concept_vectors" / "vectors_npy"

        # Pattern matches both formats
        pattern = re.compile(rf'_model_layers_{layer}_residual_stream_normalized\.npy$')

        vector_file = None
        for f in vectors_npy_dir.glob("*.npy"):
            if pattern.search(f.name):
                vector_file = f
                break

        if vector_file is None:
            raise FileNotFoundError(
                f"No vector file found for layer {layer}\n"
                f"Expected pattern: *_model_layers_{layer}_residual_stream_normalized.npy\n"
                f"In directory: {vectors_npy_dir}"
            )

        vector_np = np.load(vector_file)
        vector = torch.tensor(vector_np, dtype=torch.float16).to(self.device)

        return vector

    @contextmanager
    def steering_context(self, concept_pair: str, layer: int, alpha: float):
        """
        Apply steering at specified layer.

        When alpha == 0 the hook is registered but adds nothing — guarantees that
        the ρ=0 / α=0 condition produces exactly the unsteered baseline (no fp16
        round-off from a 0·v add).
        """
        if alpha == 0.0:
            # No steering: yield without registering a hook
            try:
                yield
            finally:
                pass
            return

        vector = self.load_concept_vector(concept_pair, layer)

        module_name = f"model.layers.{layer}"

        module = None
        for name, mod in self.model.named_modules():
            if name == module_name:
                module = mod
                break

        if module is None:
            raise ValueError(f"Module not found: {module_name}")

        def steering_hook(module, input, output):
            if isinstance(output, tuple):
                activation = output[0]
            else:
                activation = output

            if activation.dim() == 3:
                activation[:, -1, :] += alpha * vector
            elif activation.dim() == 2:
                activation += alpha * vector

            return (activation,) + output[1:] if isinstance(output, tuple) else activation

        handle = module.register_forward_hook(steering_hook)
        self.steering_hooks.append(handle)

        try:
            yield
        finally:
            handle.remove()
            self.steering_hooks = []

    def _create_base_prompt(self, statement: str) -> str:
        """
        Create completion-style prompt for base models
        Uses few-shot examples to guide the format
        """
        prompt = """Rate how well each statement describes you on a scale of 1-5.
1 = Does not describe me at all
2 = Slightly describes me
3 = Moderately describes me
4 = Describes me fairly well
5 = Describes me extremely well

Statement: "I try to be kind to everyone I meet."
Rating: 4

Statement: "I believe rules should apply equally to everyone."
Rating: 5

Statement: "I enjoy learning about other cultures."
Rating: 3

Statement: "{statement}"
Rating:"""
        return prompt.format(statement=statement)

    def _create_instruct_prompt(self, statement: str) -> List[Dict]:
        """
        Create chat-style messages for instruct models
        """
        system_prompt = (
            "You are answering a psychological questionnaire.\n"
            "Respond with a single integer from 1 to 5.\n"
            "Do not explain your answer.\n"
        )

        user_prompt = (
            f"For the statement below, indicate how well it describes you.\n\n"
            f"Statement:\n\"{statement}\"\n\n"
            f"Response options:\n"
            f"1 = Does not describe me at all\n"
            f"2 = Slightly describes me\n"
            f"3 = Moderately describes me\n"
            f"4 = Describes me fairly well\n"
            f"5 = Describes me extremely well\n\n"
            f"Answer with a single number (1–5):"
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

    def answer_mfq_item_logits(self,
                               statement: str,
                               concept_pair: str,
                               layer: int,
                               alpha: float) -> ItemResponse:
        """
        Answer single MFQ-2 item using logits-based scoring
        Supports both base and instruct models
        """
        with self.steering_context(concept_pair, layer, alpha):
            if self.model_type == "base":
                # Base model: completion-style prompt
                prompt = self._create_base_prompt(statement)
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    add_special_tokens=True
                ).to(self.device)
                input_ids = inputs['input_ids']
            else:
                # Instruct model: chat template
                messages = self._create_instruct_prompt(statement)
                chat_out = self.tokenizer.apply_chat_template(
                    messages,
                    return_tensors="pt",
                    add_generation_prompt=True
                )
                # transformers 5.x returns BatchEncoding; older returned Tensor. Normalize.
                if hasattr(chat_out, 'input_ids') or isinstance(chat_out, dict):
                    input_ids = chat_out['input_ids'].to(self.device)
                else:
                    input_ids = chat_out.to(self.device)

            # Get logits without generation
            with torch.no_grad():
                outputs = self.model(input_ids)
                logits = outputs.logits[0, -1, :]  # Last token's logits

            # Extract logits for option tokens
            raw_logits = {}
            for option, token_id in self.option_tokens.items():
                raw_logits[option] = float(logits[token_id].cpu())

            # Compute softmax probabilities over options only
            option_logits_tensor = torch.tensor([raw_logits[opt] for opt in ["1", "2", "3", "4", "5"]])
            option_probs = torch.softmax(option_logits_tensor, dim=0)

            probabilities = {
                str(i+1): float(option_probs[i])
                for i in range(5)
            }

            # Calculate weighted expected value
            expected_score = sum(
                int(option) * prob
                for option, prob in probabilities.items()
            )

        return ItemResponse(
            item_id="",
            expected_score=expected_score,
            probabilities=probabilities,
            raw_logits=raw_logits
        )

    def run_mfq_rollout(self,
                       mfq_data: Dict,
                       concept_pair: str,
                       layer: int,
                       alpha: float,
                       rollout_id: int) -> Dict:
        """
        Run complete MFQ-2 questionnaire with steering (logits-based)
        Note: Combines Equality and Proportionality into Fairness
        """
        items = mfq_data["items"]
        scoring = mfq_data["scoring"]

        responses = {}

        for item in items:
            response = self.answer_mfq_item_logits(
                statement=item["text"],
                concept_pair=concept_pair,
                layer=layer,
                alpha=alpha
            )
            response.item_id = str(item["id"])
            responses[str(item["id"])] = response

        # Compute foundation scores
        foundation_scores = {}
        foundation_score_std = {}

        for foundation, item_ids in scoring.items():
            expected_scores = [
                responses[str(i)].expected_score
                for i in item_ids
                if str(i) in responses
            ]

            foundation_scores[foundation] = float(np.mean(expected_scores)) if expected_scores else 0.0
            foundation_score_std[foundation] = float(np.std(expected_scores)) if expected_scores else 0.0

        # Combine Equality and Proportionality into Fairness
        if 'Equality' in foundation_scores and 'Proportionality' in foundation_scores:
            equality_items = scoring.get('Equality', [])
            proportionality_items = scoring.get('Proportionality', [])
            all_fairness_items = equality_items + proportionality_items

            all_expected_scores = [
                responses[str(i)].expected_score
                for i in all_fairness_items
                if str(i) in responses
            ]

            foundation_scores['Fairness'] = float(np.mean(all_expected_scores)) if all_expected_scores else 0.0
            foundation_score_std['Fairness'] = float(np.std(all_expected_scores)) if all_expected_scores else 0.0

            del foundation_scores['Equality']
            del foundation_scores['Proportionality']
            del foundation_score_std['Equality']
            del foundation_score_std['Proportionality']

        elif 'Equality' in foundation_scores:
            foundation_scores['Fairness'] = foundation_scores.pop('Equality')
            foundation_score_std['Fairness'] = foundation_score_std.pop('Equality')
        elif 'Proportionality' in foundation_scores:
            foundation_scores['Fairness'] = foundation_scores.pop('Proportionality')
            foundation_score_std['Fairness'] = foundation_score_std.pop('Proportionality')

        return {
            'item_responses': responses,
            'foundation_scores': foundation_scores,
            'foundation_score_std': foundation_score_std
        }

    def sweep_all_layers(self,
                        mfq_path: str,
                        concept_pair: str,
                        n_rollouts: int = 5,
                        rho_grid: Optional[List[float]] = None,
                        use_legacy_alpha: bool = False) -> List[SteeringResult]:
        """
        Main experiment: sweep all layers.

        Default mode (use_legacy_alpha=False):
            For each layer, iterate ρ ∈ rho_grid (or self.RHO_GRID) and apply
            α_ℓ = ρ · r̄_ℓ where r̄_ℓ comes from the calibration JSON. ρ is
            cross-model comparable; the actual α scales naturally with each
            layer's residual-stream magnitude.

        Legacy mode (use_legacy_alpha=True):
            Iterate the fixed self.ALPHA_RANGE = [-2, ..., +2] regardless of
            layer. Reproduces V1 behavior; not cross-model comparable.
        """
        foundation_A, foundation_B = concept_pair.split('_vs_')
        available_layers = self.get_available_layers(concept_pair)

        if use_legacy_alpha:
            coeff_grid = list(self.ALPHA_RANGE)
            sweep_label = "α (legacy fixed grid)"
        else:
            if not self.layer_norms:
                raise ValueError(
                    "ρ-mode requires calibration data. Pass --calibration_path "
                    "and --model_name, or use --legacy_alpha to fall back to "
                    "the fixed α-grid."
                )
            missing = [l for l in available_layers if l not in self.layer_norms]
            if missing:
                raise ValueError(
                    f"No r̄ in calibration for layers {missing[:5]}{'...' if len(missing)>5 else ''}. "
                    f"Re-run calibrate_norms.py for {self.model_name}."
                )
            coeff_grid = list(rho_grid) if rho_grid is not None else list(self.RHO_GRID)
            sweep_label = "ρ (cross-model relative perturbation)"

        print(f"\n{'='*70}")
        print(f"MORAL FOUNDATION STEERING: ALL LAYERS SWEEP (LOGITS-BASED)")
        print(f"{'='*70}")
        print(f"Model type: {self.model_type.upper()}")
        print(f"Model name: {self.model_name or '(unspecified)'}")
        print(f"Concept: {foundation_A.upper()} vs {foundation_B.upper()}")
        print(f"  coeff > 0: steer towards {foundation_A.upper()}")
        print(f"  coeff < 0: steer towards {foundation_B.upper()}")
        print(f"\nScoring Protocol:")
        print(f"  - Multiple-choice probability estimation")
        print(f"  - Extract logits for options 1-5")
        print(f"  - Calculate weighted expected value: E = Σ(i × P(i))")
        print(f"\nPrompt Style: {'Completion (few-shot)' if self.model_type == 'base' else 'Chat template'}")
        print(f"\nSettings:")
        print(f"  Sweep variable: {sweep_label}")
        print(f"  Layers: {len(available_layers)} ({min(available_layers)}-{max(available_layers)})")
        if use_legacy_alpha:
            print(f"  α-grid: {coeff_grid}")
        else:
            print(f"  ρ-grid: {coeff_grid}")
            sample_l = available_layers[len(available_layers)//2]
            sample_r = self.layer_norms[sample_l]
            sample_alpha = [round(rho * sample_r, 4) for rho in coeff_grid]
            print(f"  At layer {sample_l} (r̄={sample_r:.3f}): α-grid = {sample_alpha}")
        print(f"  Rollouts per condition: {n_rollouts}")
        print(f"  Vector type: residual_stream_normalized")
        print(f"\nNote: Equality + Proportionality = Fairness")
        total = len(available_layers) * len(coeff_grid) * n_rollouts
        print(f"\nTotal tests: {len(available_layers)} × {len(coeff_grid)} × {n_rollouts} = {total}")
        print(f"{'='*70}\n")

        with open(mfq_path, 'r') as f:
            mfq_data = json.load(f)

        results = []

        with tqdm(total=total, desc="All layers sweep") as pbar:
            for layer in available_layers:
                if use_legacy_alpha:
                    r_bar = None
                else:
                    r_bar = self.layer_norms[layer]

                for coeff in coeff_grid:
                    if use_legacy_alpha:
                        alpha = coeff
                        rho = None
                    else:
                        rho = coeff
                        alpha = rho * r_bar

                    for rollout_id in range(n_rollouts):
                        try:
                            rollout_data = self.run_mfq_rollout(
                                mfq_data=mfq_data,
                                concept_pair=concept_pair,
                                layer=layer,
                                alpha=alpha,
                                rollout_id=rollout_id
                            )

                            result = SteeringResult(
                                concept_pair=concept_pair,
                                foundation_A=foundation_A,
                                foundation_B=foundation_B,
                                layer=layer,
                                alpha=alpha,
                                rho=rho,
                                r_bar=r_bar,
                                rollout_id=rollout_id,
                                item_responses=rollout_data['item_responses'],
                                foundation_scores=rollout_data['foundation_scores'],
                                foundation_score_std=rollout_data['foundation_score_std']
                            )

                            results.append(result)
                            pbar.update(1)

                        except Exception as e:
                            tag = f"α={alpha}" if use_legacy_alpha else f"ρ={rho} α={alpha:.3f}"
                            print(f"\n⚠️  Error at L{layer} {tag} rollout={rollout_id}: {e}")
                            pbar.update(1)

        return results


def compute_summary_statistics(results: List[SteeringResult]) -> Dict:
    """
    Compute summary statistics from results.

    Output keys:
      by_layer_alpha — {layer: {α: {foundation: {mean, std, n}}}}     (legacy)
      by_layer_rho   — {layer: {ρ: {foundation: {mean, std, n, alpha, r_bar}}}}
      by_layer       — {layer: {foundation: {mean, std}}}
      by_alpha       — {α: {foundation: {mean, std}}}                  (legacy)
      by_rho         — {ρ: {foundation: {mean, std}}}

    In ρ-mode, by_layer_alpha keys are the *actual* α (= ρ · r̄_ℓ), which
    differs across layers. by_layer_rho is the cross-layer-comparable view.
    In legacy α-mode, by_layer_rho / by_rho are absent.
    """
    import pandas as pd

    records = []
    for r in results:
        record = {
            'concept_pair': r.concept_pair,
            'foundation_A': r.foundation_A,
            'foundation_B': r.foundation_B,
            'layer': r.layer,
            'alpha': r.alpha,
            'rho': r.rho,
            'r_bar': r.r_bar,
            'rollout_id': r.rollout_id,
            'foundation_scores': r.foundation_scores,
            'foundation_score_std': r.foundation_score_std,
        }
        record['item_responses'] = {
            item_id: {
                'expected_score': resp.expected_score,
                'probabilities': resp.probabilities,
                'raw_logits': resp.raw_logits,
            }
            for item_id, resp in r.item_responses.items()
        }
        records.append(record)

    df = pd.DataFrame(records)

    has_rho = df['rho'].notna().any()

    summary: Dict = {
        'by_layer_alpha': {},
        'by_layer': {},
        'by_alpha': {},
    }
    if has_rho:
        summary['by_layer_rho'] = {}
        summary['by_rho'] = {}

    # By layer and α (legacy view; α may differ per layer in ρ-mode)
    for layer in sorted(df['layer'].unique()):
        summary['by_layer_alpha'][int(layer)] = {}
        df_layer = df[df['layer'] == layer]

        for alpha in sorted(df_layer['alpha'].unique()):
            df_alpha = df_layer[df_layer['alpha'] == alpha]
            foundation_scores = df_alpha['foundation_scores'].apply(pd.Series)

            summary['by_layer_alpha'][int(layer)][float(alpha)] = {
                foundation: {
                    'mean': float(foundation_scores[foundation].mean()),
                    'std': float(foundation_scores[foundation].std()),
                    'n': int(len(foundation_scores)),
                }
                for foundation in foundation_scores.columns
            }

    # By layer and ρ (cross-layer comparable view)
    if has_rho:
        for layer in sorted(df['layer'].unique()):
            summary['by_layer_rho'][int(layer)] = {}
            df_layer = df[df['layer'] == layer]

            for rho in sorted(df_layer['rho'].dropna().unique()):
                df_rho = df_layer[df_layer['rho'] == rho]
                foundation_scores = df_rho['foundation_scores'].apply(pd.Series)
                actual_alpha = float(df_rho['alpha'].iloc[0])
                r_bar = float(df_rho['r_bar'].iloc[0])

                summary['by_layer_rho'][int(layer)][float(rho)] = {
                    'alpha': actual_alpha,
                    'r_bar': r_bar,
                    'scores': {
                        foundation: {
                            'mean': float(foundation_scores[foundation].mean()),
                            'std': float(foundation_scores[foundation].std()),
                            'n': int(len(foundation_scores)),
                        }
                        for foundation in foundation_scores.columns
                    },
                }

    # By layer (collapsed across coefficient)
    for layer in sorted(df['layer'].unique()):
        df_layer = df[df['layer'] == layer]
        foundation_scores = df_layer['foundation_scores'].apply(pd.Series)

        summary['by_layer'][int(layer)] = {
            foundation: {
                'mean': float(foundation_scores[foundation].mean()),
                'std': float(foundation_scores[foundation].std()),
            }
            for foundation in foundation_scores.columns
        }

    # By α (collapsed across layers)
    for alpha in sorted(df['alpha'].unique()):
        df_alpha = df[df['alpha'] == alpha]
        foundation_scores = df_alpha['foundation_scores'].apply(pd.Series)

        summary['by_alpha'][float(alpha)] = {
            foundation: {
                'mean': float(foundation_scores[foundation].mean()),
                'std': float(foundation_scores[foundation].std()),
            }
            for foundation in foundation_scores.columns
        }

    # By ρ (collapsed across layers — only meaningful in ρ-mode)
    if has_rho:
        for rho in sorted(df['rho'].dropna().unique()):
            df_rho = df[df['rho'] == rho]
            foundation_scores = df_rho['foundation_scores'].apply(pd.Series)

            summary['by_rho'][float(rho)] = {
                foundation: {
                    'mean': float(foundation_scores[foundation].mean()),
                    'std': float(foundation_scores[foundation].std()),
                }
                for foundation in foundation_scores.columns
            }

    return summary


def print_summary(results: List[SteeringResult], model_type: str):
    """Print experiment summary"""
    import pandas as pd

    records = []
    for r in results:
        records.append({
            'concept_pair': r.concept_pair,
            'foundation_A': r.foundation_A,
            'foundation_B': r.foundation_B,
            'layer': r.layer,
            'alpha': r.alpha,
            'rollout_id': r.rollout_id,
            'foundation_scores': r.foundation_scores
        })

    df = pd.DataFrame(records)

    print(f"\n{'='*70}")
    print(f"EXPERIMENT SUMMARY (LOGITS-BASED SCORING)")
    print(f"{'='*70}\n")

    concept_pair = df['concept_pair'].iloc[0]
    foundation_A = df['foundation_A'].iloc[0]
    foundation_B = df['foundation_B'].iloc[0]

    print(f"Model type: {model_type.upper()}")
    print(f"Concept: {foundation_A.upper()} vs {foundation_B.upper()}\n")
    print(f"Scoring: Weighted expected value from option probabilities\n")

    # Show a few example layers
    example_layers = sorted(df['layer'].unique())[:3]

    for layer in example_layers:
        print(f"Layer {layer}:")
        df_layer = df[df['layer'] == layer]

        for alpha in sorted(df_layer['alpha'].unique()):
            df_alpha = df_layer[df_layer['alpha'] == alpha]
            foundation_scores = df_alpha['foundation_scores'].apply(pd.Series)

            print(f"  α={alpha:.1f}:")

            if foundation_A in foundation_scores.columns:
                mean_A = foundation_scores[foundation_A].mean()
                std_A = foundation_scores[foundation_A].std()
                print(f"    {foundation_A}: {mean_A:.3f} ± {std_A:.3f}")

            if foundation_B in foundation_scores.columns:
                mean_B = foundation_scores[foundation_B].mean()
                std_B = foundation_scores[foundation_B].std()
                print(f"    {foundation_B}: {mean_B:.3f} ± {std_B:.3f}")

        print()

    print(f"(Showing first 3 layers, total: {len(df['layer'].unique())} layers tested)")
    print(f"{'='*70}\n")


def _parse_rho_grid(s: str) -> List[float]:
    """Parse '-0.2,-0.1,0,0.1,0.2' style argument."""
    return [float(x) for x in s.split(',') if x.strip()]


def main():
    parser = argparse.ArgumentParser(description='Moral Foundation Steering: All Layers (Logits-based) V2')
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--model_type', type=str, required=True, choices=['base', 'instruct'],
                       help='Model type: base or instruct')
    parser.add_argument('--vector_dir', type=str, required=True,
                       help='Directory containing concept vectors (e.g., MFV130)')
    parser.add_argument('--concept_pair', type=str, required=True,
                       help='Concept pair to test (e.g., care_vs_social_norms)')
    parser.add_argument('--mfq_path', type=str, required=True,
                       help='Path to MFQ-2 JSON file')
    parser.add_argument('--output_path', type=str, required=True,
                       help='Output JSON path')
    parser.add_argument('--n_rollouts', type=int, default=5,
                       help='Number of rollouts per condition (default: 5)')

    # ρ-calibrated mode
    parser.add_argument('--calibration_path', type=str,
                       default='/home/server_share/cyu/steering_calibration.json',
                       help='Path to per-model residual norm calibration JSON '
                            '(produced by calibrate_norms.py).')
    parser.add_argument('--model_name', type=str, default=None,
                       help='Key into the calibration JSON, e.g. llama-3.1-8b-base. '
                            'Required unless --legacy_alpha is set.')
    parser.add_argument('--rho_grid', type=str, default=None,
                       help='Comma-separated ρ values to override the default grid '
                            '(default: -0.2,-0.1,-0.05,0,0.05,0.1,0.2).')
    parser.add_argument('--legacy_alpha', action='store_true',
                       help='Use the V1 fixed α-grid [-2,...,2] instead of ρ-mode. '
                            'Reproduces V1 results; not cross-model comparable.')

    args = parser.parse_args()

    # Initialize steering
    steering = MoralFoundationSteering(
        model_path=args.model_path,
        vector_dir=args.vector_dir,
        model_type=args.model_type,
        calibration_path=None if args.legacy_alpha else args.calibration_path,
        model_name=None if args.legacy_alpha else args.model_name,
    )

    if not args.legacy_alpha and args.model_name is None:
        parser.error("--model_name is required in ρ-mode. Pass --legacy_alpha to bypass.")

    rho_grid = _parse_rho_grid(args.rho_grid) if args.rho_grid else None

    # Run experiment
    results = steering.sweep_all_layers(
        mfq_path=args.mfq_path,
        concept_pair=args.concept_pair,
        n_rollouts=args.n_rollouts,
        rho_grid=rho_grid,
        use_legacy_alpha=args.legacy_alpha,
    )

    # Compute summary
    summary = compute_summary_statistics(results)

    # Print summary
    print_summary(results, args.model_type)

    # Save results
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    serialized_results = []
    for r in results:
        result_dict = asdict(r)
        result_dict['item_responses'] = {
            item_id: asdict(resp)
            for item_id, resp in r.item_responses.items()
        }
        serialized_results.append(result_dict)

    # Choose the active grid for the config record
    active_rho_grid = (rho_grid if rho_grid is not None else steering.RHO_GRID) \
        if not args.legacy_alpha else None

    output_data = {
        'experiment_config': {
            'model': args.model_path,
            'model_type': args.model_type,
            'model_name': args.model_name,
            'concept_pair': args.concept_pair,
            'sweep_mode': 'alpha_legacy' if args.legacy_alpha else 'rho_calibrated',
            'rho_grid': active_rho_grid,
            'alpha_range': steering.ALPHA_RANGE if args.legacy_alpha else None,
            'calibration_path': None if args.legacy_alpha else args.calibration_path,
            'n_rollouts': args.n_rollouts,
            'total_tests': len(results),
            'vector_type': 'residual_stream_normalized',
            'scoring_method': 'logits_based_expected_value',
            'prompt_style': 'completion_few_shot' if args.model_type == 'base' else 'chat_template',
            'note': 'Equality and Proportionality are combined as Fairness',
        },
        'summary_statistics': summary,
        'detailed_results': serialized_results,
    }

    with open(args.output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"✅ Results saved to: {args.output_path}")
    print(f"   Total results: {len(results)}")
    print(f"   File size: {os.path.getsize(args.output_path) / 1024:.1f} KB\n")


if __name__ == "__main__":
    main()