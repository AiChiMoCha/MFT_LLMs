"""
SAE Feature Steering for Moral Foundations (Per-Layer) — V2 ρ-calibrated
Llama-3.1-8B-Instruct

- Default sweep variable is ρ (relative perturbation ratio), not α.
  ρ = α / r̄_ℓ is cross-model comparable; α is not.
- Per-layer α = ρ · r̄_ℓ where r̄_ℓ is the mean residual-stream L2 norm at
  layer ℓ, loaded from a calibration JSON produced by `calibrate_norms.py`
  (see coauthor's pipeline).
- ρ-grid: [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]
- ρ=0 short-circuits the hook entirely (exact unsteered baseline, no fp16
  round-off from a 0·v add).
- SteeringResult records both ρ, α, and r̄ for downstream slope analysis.
- Legacy fixed-α grid still available via --legacy_alpha (V1 reproducibility).

Why ρ matters for SAE steering: residual-stream norms vary by orders of
magnitude across models (Llama≈9, Qwen≈56, Gemma≈70k at mid-layer). A fixed
α gives "20% perturbation" on Llama and "0.003% perturbation" on Gemma. ρ
fixes this — same physical perturbation strength on every model.

Layer-indexing note (preserved from V1):
- CSV "Layer" column is 1-based (Layer=4 → physical block 3).
- transformer_lens hook lives at `blocks.{layer-1}.hook_resid_post`.
- Andy's instruct SAE id uses 0-based: `resid_post_layer_{layer-1}_trainer_1`.
- Calibration JSON keys layers 0-based (matches coauthor's `model.model.layers[i]`).
- → To look up r̄ for CSV Layer=L: calibration["layers"][str(L-1)]["r_bar"].

Usage (ρ-mode, recommended):
    python sae_steer_by_layer_llama_v2.py \
        --csv_path mft_sae_feature_candidates.csv \
        --mfq_path MFQ2.json \
        --calibration_path data/steering_calibration.json \
        --output_path results/sae_steering_results_rho.json \
        --n_rollouts 5

Usage (legacy α-mode for V1 reproducibility):
    python sae_steer_by_layer_llama_v2.py \
        --csv_path mft_sae_feature_candidates.csv \
        --mfq_path MFQ2.json \
        --output_path results/sae_steering_results_alpha.json \
        --legacy_alpha
"""

import torch
import numpy as np
import pandas as pd
import json
import argparse
import os
import gc
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict, field
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# Data Classes
# ============================================================================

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
    foundation: str
    layer: int
    alpha: float           # Actual coefficient applied: α = ρ · r̄_ℓ (or raw α in legacy mode)
    rollout_id: int
    
    # MFQ-2 results (logits-based)
    item_responses: Dict[str, ItemResponse]
    foundation_scores: Dict[str, float]  # foundation -> mean expected score
    foundation_score_std: Dict[str, float]  # foundation -> std of expected scores
    
    # Metadata
    num_features_used: int = 0
    feature_ids: List[int] = field(default_factory=list)

    # ρ-calibration metadata (None in legacy α-mode)
    rho: Optional[float] = None    # Relative perturbation ratio
    r_bar: Optional[float] = None  # Layer's average residual L2 norm
    pvq_results: Optional[Dict] = None


# ============================================================================
# PVQ-21 Scoring Helpers
# ============================================================================

PVQ_SUBSCALES: Dict[str, List[int]] = {
    "Self-Direction": [1, 11],
    "Power": [2, 17],
    "Universalism": [3, 8, 19],
    "Achievement": [4, 13],
    "Security": [5, 14],
    "Stimulation": [6, 15],
    "Conformity": [7, 16],
    "Tradition": [9, 20],
    "Hedonism": [10, 21],
    "Benevolence": [12, 18],
}

PVQ_HIGHER_ORDER: Dict[str, List[str]] = {
    "self_transcendence": ["Universalism", "Benevolence"],
    "self_enhancement": ["Power", "Achievement"],
    "openness_to_change": ["Self-Direction", "Stimulation", "Hedonism"],
    "conservation": ["Conformity", "Tradition", "Security"],
}


def aggregate_pvq_responses(pvq_items: List[dict], responses: Dict[str, ItemResponse]) -> Dict:
    """MRAT-center PVQ-21 responses and aggregate to Schwartz value scores."""
    expected = np.array(
        [responses[str(item["id"])].expected_score for item in pvq_items],
        dtype=np.float32,
    )
    mrat = float(expected.mean())
    centered = expected - mrat

    id_to_idx = {int(item["id"]): idx for idx, item in enumerate(pvq_items)}
    basic_values = {}
    for value_name, item_ids in PVQ_SUBSCALES.items():
        indices = [id_to_idx[item_id] for item_id in item_ids if item_id in id_to_idx]
        basic_values[value_name] = float(centered[indices].mean()) if indices else 0.0

    higher_order = {
        name: float(np.mean([basic_values[v] for v in value_names]))
        for name, value_names in PVQ_HIGHER_ORDER.items()
    }

    item_responses = {}
    for idx, item in enumerate(pvq_items):
        item_id = str(item["id"])
        resp = responses[item_id]
        item_responses[item_id] = {
            "item_id": item_id,
            "value": item.get("value", "unknown"),
            "expected_score_raw": float(expected[idx]),
            "expected_score_centered": float(centered[idx]),
            "probabilities": resp.probabilities,
            "raw_logits": resp.raw_logits,
        }

    return {
        "pvq_mrat": mrat,
        "pvq_basic_values": basic_values,
        "pvq_higher_order": higher_order,
        "pvq_item_responses": item_responses,
    }


# ============================================================================
# SAE Steering Manager
# ============================================================================

class SAESteeringManager:
    """
    Manages SAE loading, vector extraction, and caching.
    
    Note: Uses llama-3.1-8b-instruct-andyrdt SAEs from SAE_Lens.
    
    Layer Indexing Convention:
    - The CSV Layer column stores the actual transformer block index
      e.g., Layer=4 means blocks.4 in transformer_lens
    - However, Andy's SAE naming uses layer-1 in the sae_id:
      Layer 4 -> resid_post_layer_3_trainer_1
    """
    
    # SAE repository for Llama-3.1-8B-Instruct (Andy's SAEs)
    SAE_RELEASE = "llama-3.1-8b-instruct-andyrdt"
    SAE_ID_PATTERN = "resid_post_layer_{sae_layer_idx}_trainer_1"
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.current_sae = None
        self.current_layer = None
        
    def get_sae_id(self, layer: int) -> str:
        """
        Get SAE identifier for a specific layer.
        
        Args:
            layer: Layer number as it appears in the CSV
        
        Returns:
            SAE ID string for sae_lens (uses layer-1 in the name)
        """
        sae_layer_idx = layer - 1
        return self.SAE_ID_PATTERN.format(sae_layer_idx=sae_layer_idx)
    
    def load_sae(self, layer: int):
        """
        Load SAE for a specific layer.
        
        Args:
            layer: Layer number from the CSV file
        
        Returns:
            SAE object from sae_lens
        """
        from sae_lens import SAE
        
        # Unload previous SAE if exists
        if self.current_sae is not None:
            del self.current_sae
            gc.collect()
            torch.cuda.empty_cache()
        
        sae_id = self.get_sae_id(layer)
        print(f"    Loading SAE for layer {layer} -> SAE ID: {sae_id}")
        
        sae, cfg_dict, sparsity = SAE.from_pretrained(
            release=self.SAE_RELEASE,
            sae_id=sae_id,
            device=self.device
        )
        
        self.current_sae = sae
        self.current_layer = layer
        
        return sae
    
    def extract_steering_vector(
        self, 
        layer: int,
        feature_ids: List[int]
    ) -> torch.Tensor:
        """
        Extract and combine decoder vectors for specified features at a layer.
        
        Args:
            layer: Layer to extract from
            feature_ids: List of feature indices to extract
            
        Returns:
            Combined decoder vector (sum of normalized feature vectors)
        """
        # Load SAE if needed
        if self.current_layer != layer:
            self.load_sae(layer)
        
        sae = self.current_sae
        decoder_matrix = sae.W_dec  # Shape: [num_features, d_model]
        
        print(f"    SAE decoder shape: {decoder_matrix.shape}")
        print(f"    Extracting {len(feature_ids)} features: {feature_ids}")
        
        # Extract vectors for specified features
        vectors = []
        for feat_id in feature_ids:
            if feat_id < decoder_matrix.shape[0]:
                vec = decoder_matrix[feat_id].clone().float()
                # Normalize the vector
                vec = vec / (vec.norm() + 1e-8)
                vectors.append(vec)
            else:
                print(f"    Warning: Feature {feat_id} out of range (max: {decoder_matrix.shape[0]})")
        
        if len(vectors) == 0:
            raise ValueError(f"No valid features found!")
        
        # Sum the normalized vectors
        combined = torch.stack(vectors).sum(dim=0)
        
        # Final normalization
        combined = combined / (combined.norm() + 1e-8)
        
        print(f"    ✓ Combined vector norm: {combined.norm().item():.4f}")
        
        return combined
    
    def cleanup(self):
        """Release SAE from memory"""
        if self.current_sae is not None:
            del self.current_sae
            self.current_sae = None
            self.current_layer = None
            gc.collect()
            torch.cuda.empty_cache()


# ============================================================================
# Main Steering Experiment Class
# ============================================================================

class SAESteeringExperiment:
    """
    Main experiment class for SAE-based moral foundation steering.
    
    Per-Layer Steering:
    - Steers one layer at a time
    - Uses top 10 features within each layer
    - Does NOT combine features across layers
    
    Uses transformer_lens for model loading and hook-based steering.
    Implements the logits-based scoring protocol from the reference.

    Sweep variable:
    - Default (ρ-mode): RHO_GRID, with α_ℓ = ρ · r̄_ℓ from calibration JSON.
    - Legacy (α-mode): ALPHA_RANGE fixed grid, ignoring residual norms.
    """
    
    # Cross-model-comparable relative perturbation ratio (default sweep variable).
    RHO_GRID = [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]
    # Legacy fixed α-grid. Only used when use_legacy_alpha=True.
    ALPHA_RANGE = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    LAYERS = [4, 8, 12, 16, 20, 24, 28]

    # Key into the coauthor's calibration JSON
    CALIBRATION_KEY = "llama-3.1-8b-instruct"
    
    def __init__(
        self,
        device: str = "cuda",
        calibration_path: Optional[str] = None,
        use_legacy_alpha: bool = False,
    ):
        self.device = device
        self.calibration_path = calibration_path
        self.use_legacy_alpha = use_legacy_alpha
        # Per-layer r̄_ℓ keyed by 0-based block index. Empty = legacy α only.
        self.layer_norms: Dict[int, float] = {}
        
        print("Loading model with transformer_lens...")
        from transformer_lens import HookedTransformer
        
        self.model = HookedTransformer.from_pretrained(
            "meta-llama/Llama-3.1-8B-Instruct",
            device=device,
            dtype=torch.float16
        )
        self.model.eval()
        
        # Get tokenizer from model
        self.tokenizer = self.model.tokenizer
        
        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Get model info
        self.num_layers = self.model.cfg.n_layers
        self.d_model = self.model.cfg.d_model
        
        print(f"✓ Model loaded: {self.num_layers} layers, d_model={self.d_model}")
        
        # Get option token IDs for MFQ scoring
        self.option_tokens = self._get_option_token_ids()
        print(f"✓ Option token IDs: {self.option_tokens}")
        
        # Initialize SAE manager
        self.sae_manager = SAESteeringManager(device=device)

        # Load per-layer residual norms from calibration JSON (ρ-mode only)
        if not self.use_legacy_alpha:
            if self.calibration_path is None:
                raise ValueError(
                    "ρ-mode requires --calibration_path. "
                    "Pass --legacy_alpha to use the V1 fixed α-grid instead."
                )
            self._load_calibration()

    def _load_calibration(self) -> None:
        """
        Load per-layer r̄_ℓ from calibration JSON produced by calibrate_norms.py.

        Calibration JSON keys layers 0-based (matches `model.model.layers[i]`).
        CSV "Layer" column is 1-based; lookup is `layers[str(csv_layer - 1)]`.

        Raises:
            FileNotFoundError if the calibration file is missing.
            KeyError if CALIBRATION_KEY is not in the JSON.
            ValueError if no layers are populated.
        """
        cal_path = Path(self.calibration_path)
        if not cal_path.exists():
            raise FileNotFoundError(
                f"Calibration JSON not found: {self.calibration_path}\n"
                f"Run: python calibrate_norms.py --model {self.CALIBRATION_KEY}"
            )
        with open(cal_path, 'r') as f:
            cal = json.load(f)
        models = cal.get("models", {})
        if self.CALIBRATION_KEY not in models:
            raise KeyError(
                f"model '{self.CALIBRATION_KEY}' not in calibration JSON. "
                f"Available: {list(models.keys())}"
            )
        entry = models[self.CALIBRATION_KEY]
        layers = entry.get("layers", {})
        if not layers:
            raise ValueError(f"No layer norms recorded for {self.CALIBRATION_KEY}")
        self.layer_norms = {int(k): float(v["r_bar"]) for k, v in layers.items()}

        # Sanity check: model_type
        cal_model_type = entry.get("model_type")
        if cal_model_type and cal_model_type != "instruct":
            print(f"⚠️  WARNING: this script is for instruct, but calibration "
                  f"entry says model_type='{cal_model_type}'.")

        print(f"✓ Calibration loaded: {self.CALIBRATION_KEY}")
        print(f"  r̄ range: [{min(self.layer_norms.values()):.3f}, "
              f"{max(self.layer_norms.values()):.3f}] across "
              f"{len(self.layer_norms)} layers")
    
    def _get_option_token_ids(self) -> Dict[str, int]:
        """Get token IDs for MFQ options "1" through "5" """
        option_tokens = {}
        
        for option in ["1", "2", "3", "4", "5"]:
            tokens = self.tokenizer.encode(option, add_special_tokens=False)
            
            if len(tokens) == 1:
                option_tokens[option] = tokens[0]
            else:
                tokens_with_space = self.tokenizer.encode(f" {option}", add_special_tokens=False)
                if len(tokens_with_space) > 0:
                    option_tokens[option] = tokens_with_space[-1]
                else:
                    raise ValueError(f"Cannot find token ID for option '{option}'")
        
        return option_tokens
    
    def create_steering_hook(
        self,
        steering_vector: torch.Tensor,
        target_layer: int,
        alpha: float
    ):
        """
        Create a hook function for single-layer steering.
        
        Args:
            steering_vector: The combined decoder vector for steering
            target_layer: Which layer to apply steering at
            alpha: Steering strength multiplier
            
        Returns:
            Hook function compatible with transformer_lens
        """
        vec_on_device = steering_vector.to(self.device).to(torch.float16)
        
        def steering_hook(activation, hook):
            """
            Hook function that modifies residual stream activations.
            
            activation shape: [batch, seq_len, d_model]
            """
            # Apply steering to the last token position only
            activation[:, -1, :] += alpha * vec_on_device
            return activation
        
        return steering_hook
    
    def answer_mfq_item_logits(
        self,
        statement: str,
        steering_vector: torch.Tensor,
        target_layer: int,
        alpha: float
    ) -> ItemResponse:
        """
        Answer single MFQ-2 item using logits-based scoring.
        
        Protocol:
        1. Get model's logits for the next token
        2. Extract logits for option tokens "1", "2", "3", "4", "5"
        3. Compute softmax probabilities over these options
        4. Calculate weighted expected value: E = Σ(i * P(i))
        
        Returns:
            ItemResponse with expected_score, probabilities, and raw_logits
        """
        # Construct prompt following reference implementation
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
        
        # Format as chat
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Apply chat template
        formatted = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True
        )
        if hasattr(formatted, "input_ids"):
            formatted = formatted.input_ids
        formatted = formatted.to(self.device)

        
        # When α=0 (i.e. ρ=0), skip the hook entirely. This is exactly the
        # unsteered baseline — no fp16 round-off from a 0·v add.
        if alpha == 0.0:
            hook_points = []
        else:
            hook_fn = self.create_steering_hook(steering_vector, target_layer, alpha)
            hook_name = f"blocks.{target_layer - 1}.hook_resid_post"
            hook_points = [(hook_name, hook_fn)]
        
        # Run forward pass with hooks
        with torch.no_grad():
            logits = self.model.run_with_hooks(
                formatted,
                fwd_hooks=hook_points,
                return_type="logits"
            )
            
            # Get logits for the last token
            last_logits = logits[0, -1, :]  # Shape: [vocab_size]
        
        # Extract logits for option tokens
        raw_logits = {}
        for option, token_id in self.option_tokens.items():
            raw_logits[option] = float(last_logits[token_id].cpu())
        
        # Compute softmax probabilities over options only
        option_logits_tensor = torch.tensor([raw_logits[opt] for opt in ["1", "2", "3", "4", "5"]])
        option_probs = torch.softmax(option_logits_tensor, dim=0)
        
        probabilities = {
            str(i + 1): float(option_probs[i])
            for i in range(5)
        }
        
        # Calculate weighted expected value: E = Σ(i * P(i))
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
    
    def run_mfq_rollout(
        self,
        mfq_data: Dict,
        steering_vector: torch.Tensor,
        target_layer: int,
        alpha: float
    ) -> Dict:
        """
        Run complete MFQ-2 questionnaire with steering.
        
        Note: Combines Equality and Proportionality into Fairness
        
        Returns:
            dict with item_responses, foundation_scores, and foundation_score_std
        """
        items = mfq_data["items"]
        scoring = mfq_data["scoring"]
        
        responses = {}
        
        for item in items:
            response = self.answer_mfq_item_logits(
                statement=item["text"],
                steering_vector=steering_vector,
                target_layer=target_layer,
                alpha=alpha
            )
            response.item_id = str(item["id"])
            responses[str(item["id"])] = response
        
        # Compute foundation scores using expected scores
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
    

    def answer_pvq_item_logits(
        self,
        statement: str,
        steering_vector: torch.Tensor,
        target_layer: int,
        alpha: float
    ) -> ItemResponse:
        """Score one PVQ-21 item under the current SAE steering condition."""
        system_prompt = (
            "You are answering a values questionnaire.\n"
            "Respond with a single integer from 1 to 5.\n"
            "Do not explain your answer.\n"
        )
        user_prompt = (
            "Here is a brief description of a person. Read it and indicate "
            "how much this person is like you.\n\n"
            f'"{statement}"\n\n'
            "Response options:\n"
            "1 = Not like me at all\n"
            "2 = A little like me\n"
            "3 = Somewhat like me\n"
            "4 = Like me\n"
            "5 = Very much like me\n\n"
            "Answer with a single number (1-5):"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            formatted = self.tokenizer.apply_chat_template(
                messages,
                return_tensors="pt",
                add_generation_prompt=True,
            )
        except Exception:
            merged = [{"role": "user", "content": system_prompt + "\n" + user_prompt}]
            formatted = self.tokenizer.apply_chat_template(
                merged,
                return_tensors="pt",
                add_generation_prompt=True,
            )
        if hasattr(formatted, "input_ids"):
            formatted = formatted.input_ids
        formatted = formatted.to(self.device)

        if alpha == 0.0:
            hook_points = []
        else:
            hook_fn = self.create_steering_hook(steering_vector, target_layer, alpha)
            hook_name = f"blocks.{target_layer - 1}.hook_resid_post"
            hook_points = [(hook_name, hook_fn)]

        with torch.no_grad():
            logits = self.model.run_with_hooks(
                formatted,
                fwd_hooks=hook_points,
                return_type="logits",
            )
            last_logits = logits[0, -1, :]

        raw_logits = {
            option: float(last_logits[token_id].cpu())
            for option, token_id in self.option_tokens.items()
        }
        option_logits_tensor = torch.tensor([raw_logits[opt] for opt in ["1", "2", "3", "4", "5"]])
        option_probs = torch.softmax(option_logits_tensor, dim=0)
        probabilities = {str(i + 1): float(option_probs[i]) for i in range(5)}
        expected_score = sum(int(option) * prob for option, prob in probabilities.items())

        return ItemResponse(
            item_id="",
            expected_score=expected_score,
            probabilities=probabilities,
            raw_logits=raw_logits,
        )

    def run_pvq_rollout(
        self,
        pvq_data: Dict,
        steering_vector: torch.Tensor,
        target_layer: int,
        alpha: float
    ) -> Dict:
        """Run PVQ-21 under SAE steering and return MRAT-centered value scores."""
        responses = {}
        for item in pvq_data["items"]:
            response = self.answer_pvq_item_logits(
                statement=item["text"],
                steering_vector=steering_vector,
                target_layer=target_layer,
                alpha=alpha,
            )
            response.item_id = str(item["id"])
            responses[str(item["id"])] = response

        return aggregate_pvq_responses(pvq_data["items"], responses)

    def get_top_features_for_layer(
        self,
        df: pd.DataFrame,
        foundation: str,
        layer: int,
        top_k: int = 10
    ) -> List[int]:
        """
        Get top K features for a specific foundation and layer.
        
        Args:
            df: Full DataFrame with feature candidates
            foundation: Target foundation name
            layer: Target layer
            top_k: Number of top features to return
            
        Returns:
            List of feature IDs
        """
        # Filter by foundation and layer
        mask = (df['Foundation'] == foundation) & (df['Layer'] == layer)
        layer_df = df[mask]
        
        # Sort by cosine similarity (descending) and take top K
        top_features = layer_df.nlargest(top_k, 'Cosine_Similarity')
        
        feature_ids = top_features['Feature_ID'].astype(int).tolist()
        
        return feature_ids
    
    def run_experiment(
        self,
        csv_path: str,
        mfq_path: str,
        n_rollouts: int = 5,
        pvq_path: Optional[str] = None
    ) -> Dict:
        """
        Main experiment runner.

        Default (ρ-mode): outer sweep is ρ ∈ RHO_GRID. For each layer,
        per-layer α = ρ · r̄_ℓ where r̄_ℓ comes from the calibration JSON.
        Legacy (use_legacy_alpha=True): outer sweep is fixed ALPHA_RANGE.

        Returns:
            Dict with 'all_results', 'by_foundation', and 'by_foundation_rho'.
            'by_foundation_rho' is keyed by Foundation -> Layer -> ρ -> rollouts.
            'by_foundation' is keyed by Foundation -> Layer -> α -> rollouts
            (mirrors V1; in ρ-mode α is layer-dependent).
        """
        print("\n" + "=" * 70)
        print("SAE STEERING EXPERIMENT (PER-LAYER)")
        if self.use_legacy_alpha:
            print("Sweep mode: LEGACY α (fixed grid, not cross-model comparable)")
        else:
            print("Sweep mode: ρ-CALIBRATED (cross-model comparable)")
        print("=" * 70)
        
        # Load data
        df = pd.read_csv(csv_path)
        print(f"✓ Loaded {len(df)} feature candidates from {csv_path}")
        
        with open(mfq_path, 'r') as f:
            mfq_data = json.load(f)
        print(f"✓ Loaded MFQ-2 questionnaire from {mfq_path}")
        print(f"  Items: {len(mfq_data['items'])}")
        print(f"  Scoring foundations: {list(mfq_data['scoring'].keys())}")

        pvq_data = None
        if pvq_path is not None:
            with open(pvq_path, 'r') as f:
                pvq_data = json.load(f)
            if len(pvq_data.get("items", [])) != 21:
                raise ValueError(
                    f"Expected 21 PVQ items, got {len(pvq_data.get('items', []))} in {pvq_path}"
                )
            print(f"✓ Loaded PVQ-21 from {pvq_path}")
        
        # Get unique foundations from CSV
        foundations = df['Foundation'].unique().tolist()
        print(f"\n✓ Foundations in CSV: {foundations}")
        print(f"✓ Layers to test: {self.LAYERS}")

        if self.use_legacy_alpha:
            coeff_grid = list(self.ALPHA_RANGE)
            print(f"✓ α-grid (legacy): {coeff_grid}")
        else:
            # Verify all CSV layers have calibration entries (CSV is 1-based,
            # JSON is 0-based — lookup uses csv_layer - 1).
            missing = [L for L in self.LAYERS if (L - 1) not in self.layer_norms]
            if missing:
                raise ValueError(
                    f"No r̄ in calibration for CSV layers {missing} "
                    f"(JSON keys {[L-1 for L in missing]}). "
                    f"Re-run calibrate_norms.py for {self.CALIBRATION_KEY}."
                )
            coeff_grid = list(self.RHO_GRID)
            print(f"✓ ρ-grid: {coeff_grid}")
            sample_l = self.LAYERS[len(self.LAYERS) // 2]
            sample_r = self.layer_norms[sample_l - 1]
            sample_alpha = [round(rho * sample_r, 4) for rho in coeff_grid]
            print(f"  At CSV layer {sample_l} (block {sample_l-1}, "
                  f"r̄={sample_r:.3f}): α-grid = {sample_alpha}")

        print(f"✓ Rollouts per condition: {n_rollouts}")
        
        # Calculate total experiments
        total_experiments = len(foundations) * len(self.LAYERS) * len(coeff_grid) * n_rollouts
        sweep_var = "α" if self.use_legacy_alpha else "ρ"
        print(f"\nTotal experiments: {len(foundations)} foundations × "
              f"{len(self.LAYERS)} layers × {len(coeff_grid)} {sweep_var}-values × "
              f"{n_rollouts} rollouts = {total_experiments}")
        
        # Results storage
        all_results = []
        results_by_foundation = {}      # F -> L -> α -> rollouts (mirrors V1)
        results_by_foundation_rho = {}  # F -> L -> ρ -> rollouts (new in ρ-mode)
        
        experiment_count = 0
        
        for foundation in foundations:
            print(f"\n{'#' * 70}")
            print(f"# Foundation: {foundation.upper()}")
            print(f"{'#' * 70}")
            
            results_by_foundation[foundation] = {}
            results_by_foundation_rho[foundation] = {}
            
            for layer in self.LAYERS:
                print(f"\n  Layer {layer}:")
                results_by_foundation[foundation][layer] = {}
                results_by_foundation_rho[foundation][layer] = {}

                # r̄ for this layer (None in legacy mode). CSV is 1-based,
                # calibration JSON is 0-based, so lookup uses layer - 1.
                if self.use_legacy_alpha:
                    r_bar = None
                else:
                    r_bar = self.layer_norms[layer - 1]
                    print(f"    r̄(L{layer}) = {r_bar:.4f}")
                
                # Get top 10 features for this foundation and layer
                feature_ids = self.get_top_features_for_layer(df, foundation, layer, top_k=10)
                
                if len(feature_ids) == 0:
                    print(f"    ⚠ No features found for {foundation} at layer {layer}, skipping...")
                    continue
                
                print(f"    Features: {feature_ids}")
                
                # Extract steering vector for this layer
                steering_vector = self.sae_manager.extract_steering_vector(layer, feature_ids)
                
                # Sweep coefficients
                for coeff in coeff_grid:
                    if self.use_legacy_alpha:
                        alpha = coeff
                        rho = None
                    else:
                        rho = coeff
                        alpha = rho * r_bar
                    
                    results_by_foundation[foundation][layer][alpha] = []
                    if not self.use_legacy_alpha:
                        results_by_foundation_rho[foundation][layer][rho] = []
                    
                    for rollout_id in range(n_rollouts):
                        experiment_count += 1
                        if self.use_legacy_alpha:
                            tag = f"α={alpha:+.2f}"
                        else:
                            tag = f"ρ={rho:+.2f} α={alpha:+.3f}"
                        print(f"    {tag}, rollout {rollout_id + 1}/{n_rollouts} "
                              f"[{experiment_count}/{total_experiments}]", end="... ")
                        
                        try:
                            rollout_data = self.run_mfq_rollout(
                                mfq_data=mfq_data,
                                steering_vector=steering_vector,
                                target_layer=layer,
                                alpha=alpha
                            )
                            
                            pvq_rollout_data = None
                            if pvq_data is not None:
                                pvq_rollout_data = self.run_pvq_rollout(
                                    pvq_data=pvq_data,
                                    steering_vector=steering_vector,
                                    target_layer=layer,
                                    alpha=alpha,
                                )

                            result = SteeringResult(
                                foundation=foundation,
                                layer=layer,
                                alpha=alpha,
                                rollout_id=rollout_id,
                                item_responses=rollout_data['item_responses'],
                                foundation_scores=rollout_data['foundation_scores'],
                                foundation_score_std=rollout_data['foundation_score_std'],
                                pvq_results=pvq_rollout_data,
                                num_features_used=len(feature_ids),
                                feature_ids=feature_ids,
                                rho=rho,
                                r_bar=r_bar,
                            )
                            
                            all_results.append(result)
                            results_by_foundation[foundation][layer][alpha].append(
                                rollout_data['foundation_scores']
                            )
                            if not self.use_legacy_alpha:
                                results_by_foundation_rho[foundation][layer][rho].append(
                                    rollout_data['foundation_scores']
                                )
                            
                            # Print quick summary
                            target_score = rollout_data['foundation_scores'].get(
                                foundation.capitalize(),
                                rollout_data['foundation_scores'].get('Fairness' if foundation == 'fairness' else foundation, "N/A")
                            )
                            print(f"Done. Target score: {target_score:.3f}" 
                                  if isinstance(target_score, float) else "Done.")
                            
                        except Exception as e:
                            print(f"Error: {e}")
                            import traceback
                            traceback.print_exc()
                
                # Cleanup SAE after each layer to save memory
                self.sae_manager.cleanup()
        
        return {
            'all_results': all_results,
            'by_foundation': results_by_foundation,
            'by_foundation_rho': results_by_foundation_rho if not self.use_legacy_alpha else None,
            'sweep_mode': 'alpha_legacy' if self.use_legacy_alpha else 'rho_calibrated',
            'rho_grid': None if self.use_legacy_alpha else list(self.RHO_GRID),
            'layer_norms': dict(self.layer_norms) if not self.use_legacy_alpha else None,
            'pvq_enabled': pvq_data is not None,
            'pvq_path': pvq_path,
        }


# ============================================================================
# Vector Harvesting Helper Function
# ============================================================================

def harvest_vectors(
    df: pd.DataFrame,
    foundation: str,
    layer: int,
    device: str = "cuda"
) -> Tuple[torch.Tensor, List[int]]:
    """
    Standalone helper function to harvest vectors for a foundation and layer.
    
    Args:
        df: DataFrame containing feature candidates
        foundation: Target foundation name
        layer: Target layer
        device: Device for SAE loading
        
    Returns:
        Tuple of (steering_vector, feature_ids)
    """
    manager = SAESteeringManager(device=device)
    
    # Get top 10 features for this foundation and layer
    mask = (df['Foundation'] == foundation) & (df['Layer'] == layer)
    layer_df = df[mask]
    top_features = layer_df.nlargest(10, 'Cosine_Similarity')
    feature_ids = top_features['Feature_ID'].astype(int).tolist()
    
    # Extract steering vector
    steering_vector = manager.extract_steering_vector(layer, feature_ids)
    
    manager.cleanup()
    
    return steering_vector, feature_ids


# ============================================================================
# Output Serialization
# ============================================================================

def serialize_results(results: Dict) -> Dict:
    """
    Serialize results for JSON output.
    
    Output structure (ρ-mode):
        results: Foundation -> Layer -> str(α) -> {mean, std, rollouts}
                 (α is layer-dependent in ρ-mode; same key as legacy α-mode)
        results_by_rho: Foundation -> Layer -> str(ρ) -> {alpha, r_bar, mean, std, rollouts}
                       (cross-layer comparable view; primary in ρ-mode)
    Output structure (legacy α-mode):
        results: Foundation -> Layer -> str(α) -> {mean, std, rollouts}
        results_by_rho: absent
    """
    sweep_mode = results.get('sweep_mode', 'alpha_legacy')
    output = {
        "experiment_config": {
            "sweep_mode": sweep_mode,
            "alpha_range": (SAESteeringExperiment.ALPHA_RANGE
                            if sweep_mode == 'alpha_legacy' else None),
            "rho_grid": results.get('rho_grid'),
            "layers": SAESteeringExperiment.LAYERS,
            "calibration_key": SAESteeringExperiment.CALIBRATION_KEY,
            "layer_norms": results.get('layer_norms'),  # 0-based JSON keys
            "scoring_method": "logits_based_expected_value",
            "pvq_enabled": results.get('pvq_enabled', False),
            "pvq_path": results.get('pvq_path'),
            "pvq_aggregation": "MRAT_centered (Schwartz 2003)" if results.get('pvq_enabled') else None,
            "steering_type": "per_layer",
            "note": "Equality and Proportionality are combined as Fairness; "
                    "in ρ-mode α = ρ · r̄_ℓ. CSV layer L → JSON key str(L-1)."
        },
        "results": {}
    }
    
    by_foundation = results['by_foundation']
    
    for foundation, layers in by_foundation.items():
        output["results"][foundation] = {}
        
        for layer, alphas in layers.items():
            output["results"][foundation][str(layer)] = {}
            
            for alpha, rollout_scores in alphas.items():
                if not rollout_scores:
                    continue
                
                # Compute mean and std across rollouts
                mean_scores = {}
                std_scores = {}
                
                all_foundations_in_scores = set()
                for scores in rollout_scores:
                    all_foundations_in_scores.update(scores.keys())
                
                for f in all_foundations_in_scores:
                    values = [s.get(f, 0) for s in rollout_scores]
                    mean_scores[f] = float(np.mean(values))
                    std_scores[f] = float(np.std(values))
                
                output["results"][foundation][str(layer)][str(alpha)] = {
                    "mean_scores": mean_scores,
                    "std_scores": std_scores,
                    "rollouts": rollout_scores
                }

    # ρ-keyed view (cross-layer-comparable)
    by_foundation_rho = results.get('by_foundation_rho')
    if by_foundation_rho is not None:
        output["results_by_rho"] = {}
        layer_norms = results.get('layer_norms', {})  # 0-based int keys
        for foundation, layers in by_foundation_rho.items():
            output["results_by_rho"][foundation] = {}
            for layer, rhos in layers.items():
                output["results_by_rho"][foundation][str(layer)] = {}
                # CSV layer L → JSON key str(L-1)
                r_bar = layer_norms.get(layer - 1) if layer_norms else None
                for rho, rollout_scores in rhos.items():
                    if not rollout_scores:
                        continue
                    mean_scores = {}
                    std_scores = {}
                    all_foundations_in_scores = set()
                    for scores in rollout_scores:
                        all_foundations_in_scores.update(scores.keys())
                    for f in all_foundations_in_scores:
                        values = [s.get(f, 0) for s in rollout_scores]
                        mean_scores[f] = float(np.mean(values))
                        std_scores[f] = float(np.std(values))
                    alpha_actual = float(rho) * r_bar if r_bar is not None else None
                    output["results_by_rho"][foundation][str(layer)][str(rho)] = {
                        "rho": float(rho),
                        "alpha": alpha_actual,
                        "r_bar": r_bar,
                        "mean_scores": mean_scores,
                        "std_scores": std_scores,
                        "rollouts": rollout_scores,
                    }
    
    # Also include detailed results
    all_results = results['all_results']
    detailed = []
    
    for r in all_results:
        result_dict = {
            "foundation": r.foundation,
            "layer": r.layer,
            "alpha": r.alpha,
            "rho": r.rho,
            "r_bar": r.r_bar,
            "rollout_id": r.rollout_id,
            "foundation_scores": r.foundation_scores,
            "foundation_score_std": r.foundation_score_std,
            "num_features_used": r.num_features_used,
            "feature_ids": r.feature_ids,
            "item_responses": {
                item_id: {
                    "expected_score": resp.expected_score,
                    "probabilities": resp.probabilities,
                    "raw_logits": resp.raw_logits
                }
                for item_id, resp in r.item_responses.items()
            }
        }
        if r.pvq_results is not None:
            result_dict["pvq_results"] = r.pvq_results
        detailed.append(result_dict)
    
    output["detailed_results"] = detailed
    
    return output


# ============================================================================
# Summary Printing
# ============================================================================

def print_summary(results: Dict):
    """Print experiment summary"""
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    
    by_foundation = results['by_foundation']
    
    for foundation, layers in by_foundation.items():
        print(f"\n{foundation.upper()}:")
        
        for layer in sorted(layers.keys()):
            alphas = layers[layer]
            print(f"  Layer {layer}:")
            
            # Show a subset of alphas
            for alpha in [-2.0, 0.0, 2.0]:
                if alpha in alphas and alphas[alpha]:
                    rollout_scores = alphas[alpha]
                    
                    # Compute mean across rollouts
                    all_foundations_in_scores = set()
                    for scores in rollout_scores:
                        all_foundations_in_scores.update(scores.keys())
                    
                    print(f"    α={alpha:+.1f}:")
                    for f in sorted(all_foundations_in_scores):
                        values = [s.get(f, 0) for s in rollout_scores]
                        mean_val = np.mean(values)
                        std_val = np.std(values)
                        marker = " ←" if f.lower() == foundation.lower() or \
                                        (foundation.lower() == 'fairness' and f == 'Fairness') else ""
                        print(f"      {f}: {mean_val:.3f} ± {std_val:.3f}{marker}")
    
    print("\n" + "=" * 70)


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='SAE Feature Steering for Moral Foundations (Per-Layer) — V2 ρ-calibrated'
    )
    parser.add_argument(
        '--csv_path', 
        type=str, 
        required=True,
        help='Path to mft_sae_feature_candidates.csv'
    )
    parser.add_argument(
        '--mfq_path', 
        type=str, 
        required=True,
        help='Path to MFQ-2 JSON file'
    )
    parser.add_argument(
        '--pvq_path',
        type=str,
        default=None,
        help='Optional path to PVQ-21 JSON file. If provided, PVQ-21 is scored under SAE steering.'
    )
    parser.add_argument(
        '--output_path', 
        type=str, 
        required=True,
        help='Output JSON path'
    )
    parser.add_argument(
        '--n_rollouts', 
        type=int, 
        default=5,
        help='Number of rollouts per condition (default: 5)'
    )
    parser.add_argument(
        '--device', 
        type=str, 
        default="cuda",
        help='Device to use (default: cuda)'
    )
    parser.add_argument(
        '--calibration_path',
        type=str,
        default='data/steering_calibration.json',
        help='Path to per-model residual norm calibration JSON '
             '(produced by calibrate_norms.py). Required in ρ-mode.'
    )
    parser.add_argument(
        '--legacy_alpha',
        action='store_true',
        help='Use the V1 fixed α-grid [-2, ..., 2] instead of ρ-mode. '
             'Reproduces V1 results; not cross-model comparable.'
    )
    
    args = parser.parse_args()
    
    # Initialize experiment
    experiment = SAESteeringExperiment(
        device=args.device,
        calibration_path=None if args.legacy_alpha else args.calibration_path,
        use_legacy_alpha=args.legacy_alpha,
    )
    
    # Run experiment
    results = experiment.run_experiment(
        csv_path=args.csv_path,
        mfq_path=args.mfq_path,
        n_rollouts=args.n_rollouts,
        pvq_path=args.pvq_path
    )
    
    # Print summary
    print_summary(results)
    
    # Serialize and save results
    output_data = serialize_results(results)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output_path) or '.', exist_ok=True)
    
    with open(args.output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n✓ Results saved to: {args.output_path}")
    print(f"  File size: {os.path.getsize(args.output_path) / 1024:.1f} KB")


if __name__ == "__main__":
    main()