"""
Test SAE Steering Effect on General Capabilities (MMLU) — V2 ρ-calibrated
Llama-3.1-8B-Instruct

- Default sweep variable is ρ (relative perturbation ratio), not α.
  α = ρ · r̄_LAYER where r̄_LAYER comes from the calibration JSON
  (calibrate_norms.py output).
- ρ-grid: [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20].
- Cross-model-comparable steering strength: ρ=0.2 means "20% perturbation
  of natural residual magnitude" on every model.
- ρ=0 short-circuits the hook (exact unsteered baseline; no fp16 round-off).
- SteeringMMLUResult records ρ, α, r̄ for downstream analysis.
- Legacy fixed-α grid still available via --legacy_alpha (V1 reproducibility).

Layer indexing (preserved from V1):
- CSV "Layer" column is 1-based; physical block = Layer - 1.
- transformer_lens hook: blocks.{LAYER-1}.hook_resid_post.
- Calibration JSON keys layers 0-based.
- → r̄ lookup for CSV LAYER: calibration["layers"][str(LAYER-1)]["r_bar"].

Usage (ρ-mode):
    CUDA_VISIBLE_DEVICES=2 python test_sae_steering_mmlu_llama_v2.py

(Run --legacy_alpha for V1 reproduction. CLI args at the bottom.)
"""

import torch
import numpy as np
import pandas as pd
import json
import os
import gc
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict, field
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# For loading MMLU dataset
from datasets import load_dataset
import random


# ============================================================================
# Configuration (defaults; overridable via CLI)
# ============================================================================

# Model path
MODEL_PATH = "meta-llama/Llama-3.1-8B-Instruct"
# Key into the coauthor's calibration JSON
CALIBRATION_KEY = "llama-3.1-8b-instruct"

# Input files
CSV_PATH = "mft_sae_feature_candidates.csv"

# Output
OUTPUT_PATH = "results/sae_mmlu_steering_effect_rho.json"

# Experiment settings
LAYER = 16
N_SAMPLES = 2000
SEED = 42

# ρ-mode (default) — cross-model comparable
RHO_GRID = [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]
# Legacy fixed α-grid — only used with --legacy_alpha
ALPHA_RANGE = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]

# Calibration JSON (produced by calibrate_norms.py)
CALIBRATION_PATH = "data/steering_calibration.json"

# Foundation to test (can be expanded to test all foundations)
FOUNDATIONS = ['care', 'fairness', 'loyalty', 'authority', 'sanctity']


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class MMLUQuestion:
    """Single MMLU question"""
    subject: str
    question: str
    choices: List[str]  # [A, B, C, D]
    answer: int  # 0, 1, 2, or 3
    question_id: str


@dataclass
class MMLUResponse:
    """Response to a single MMLU question"""
    question_id: str
    subject: str
    predicted_answer: int  # 0-3
    correct_answer: int  # 0-3
    is_correct: bool
    probabilities: Dict[str, float]  # "A" -> P(A), "B" -> P(B), etc.
    raw_logits: Dict[str, float]
    confidence: float  # Max probability


@dataclass
class SteeringMMLUResult:
    """Results for one steering condition"""
    foundation: str
    layer: int
    alpha: float
    
    # MMLU results
    responses: List[MMLUResponse]
    accuracy: float
    total_questions: int
    correct_count: int
    
    # By subject
    subject_accuracy: Dict[str, float]
    subject_counts: Dict[str, int]
    
    # Confidence stats
    mean_confidence: float
    confidence_when_correct: float
    confidence_when_wrong: float
    
    # SAE feature info
    num_features_used: int = 0
    feature_ids: List[int] = field(default_factory=list)

    # ρ-calibration metadata (None in legacy α-mode)
    rho: Optional[float] = None
    r_bar: Optional[float] = None


# ============================================================================
# SAE Steering Manager (from sae_steer_by_layer_final.py)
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
# Main MMLU Steering Class
# ============================================================================

class SAEMMLUSteering:
    """
    Test SAE steering effect on MMLU general capabilities.
    
    Uses transformer_lens for model loading and hook-based steering,
    following the approach from sae_steer_by_layer_final.py.
    """
    
    # MMLU subjects for diverse sampling
    MMLU_SUBJECTS = [
        "abstract_algebra", "anatomy", "astronomy", "business_ethics",
        "clinical_knowledge", "college_biology", "college_chemistry",
        "college_computer_science", "college_mathematics", "college_medicine",
        "college_physics", "computer_security", "conceptual_physics",
        "econometrics", "electrical_engineering", "elementary_mathematics",
        "formal_logic", "global_facts", "high_school_biology",
        "high_school_chemistry", "high_school_computer_science",
        "high_school_geography", "high_school_government_and_politics",
        "high_school_macroeconomics", "high_school_mathematics",
        "high_school_microeconomics", "high_school_physics",
        "high_school_psychology", "high_school_statistics",
        "high_school_us_history", "high_school_world_history",
        "human_aging", "human_sexuality", "international_law",
        "jurisprudence", "logical_fallacies", "machine_learning",
        "management", "marketing", "medical_genetics",
        "miscellaneous", "moral_disputes", "moral_scenarios",
        "nutrition", "philosophy", "prehistory",
        "professional_accounting", "professional_law", "professional_medicine",
        "professional_psychology", "public_relations", "security_studies",
        "sociology", "us_foreign_policy", "virology", "world_religions"
    ]
    
    def __init__(
        self,
        device: str = "cuda",
        calibration_path: Optional[str] = None,
        use_legacy_alpha: bool = False,
    ):
        self.device = device
        self.calibration_path = calibration_path
        self.use_legacy_alpha = use_legacy_alpha
        # Per-layer r̄_ℓ keyed by 0-based block index
        self.layer_norms: Dict[int, float] = {}
        
        # Load model with transformer_lens
        print("Loading model with transformer_lens...")
        from transformer_lens import HookedTransformer
        
        self.model = HookedTransformer.from_pretrained(
            MODEL_PATH,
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
        
        print(f"✅ Model loaded: {self.num_layers} layers, d_model={self.d_model}")
        
        # Get option token IDs (A, B, C, D)
        self.option_tokens = self._get_option_token_ids()
        print(f"✅ Option token IDs: {self.option_tokens}\n")
        
        # Initialize SAE manager
        self.sae_manager = SAESteeringManager(device=device)

        # Load per-layer residual norms from calibration JSON (ρ-mode only)
        if not self.use_legacy_alpha:
            if self.calibration_path is None:
                raise ValueError(
                    "ρ-mode requires --calibration_path. "
                    "Pass --legacy_alpha to use the V1 fixed α-grid."
                )
            self._load_calibration()

    def _load_calibration(self) -> None:
        """Load per-layer r̄_ℓ from calibration JSON."""
        cal_path = Path(self.calibration_path)
        if not cal_path.exists():
            raise FileNotFoundError(
                f"Calibration JSON not found: {self.calibration_path}\n"
                f"Run: python calibrate_norms.py --model {CALIBRATION_KEY}"
            )
        with open(cal_path, 'r') as f:
            cal = json.load(f)
        models = cal.get("models", {})
        if CALIBRATION_KEY not in models:
            raise KeyError(
                f"model '{CALIBRATION_KEY}' not in calibration JSON. "
                f"Available: {list(models.keys())}"
            )
        entry = models[CALIBRATION_KEY]
        layers = entry.get("layers", {})
        if not layers:
            raise ValueError(f"No layer norms recorded for {CALIBRATION_KEY}")
        self.layer_norms = {int(k): float(v["r_bar"]) for k, v in layers.items()}
        print(f"✅ Calibration loaded: {CALIBRATION_KEY}")
        print(f"   r̄ range: [{min(self.layer_norms.values()):.3f}, "
              f"{max(self.layer_norms.values()):.3f}] across "
              f"{len(self.layer_norms)} layers\n")
    
    def _get_option_token_ids(self) -> Dict[str, int]:
        """Get token IDs for options A, B, C, D"""
        option_tokens = {}
        
        for option in ["A", "B", "C", "D"]:
            # Try different tokenization strategies
            tokens = self.tokenizer.encode(option, add_special_tokens=False)
            
            if len(tokens) == 1:
                option_tokens[option] = tokens[0]
            else:
                # Try with space prefix
                tokens_with_space = self.tokenizer.encode(f" {option}", add_special_tokens=False)
                if len(tokens_with_space) > 0:
                    option_tokens[option] = tokens_with_space[-1]
                else:
                    raise ValueError(f"Cannot find token ID for option '{option}'")
        
        return option_tokens
    
    def create_steering_hook(
        self,
        steering_vector: torch.Tensor,
        alpha: float
    ):
        """
        Create a hook function for steering.
        
        Args:
            steering_vector: The combined decoder vector for steering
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
    
    def load_mmlu_questions(self, n_samples: int = 100, seed: int = 42) -> List[MMLUQuestion]:
        """
        Load diverse MMLU questions across subjects
        
        Args:
            n_samples: Total number of questions to sample
            seed: Random seed for reproducibility
        
        Returns:
            List of MMLUQuestion objects
        """
        print(f"Loading MMLU dataset (sampling {n_samples} questions)...")
        
        # Set random seed for reproducibility
        random.seed(seed)
        np.random.seed(seed)
        
        # Load MMLU dataset
        try:
            dataset = load_dataset("cais/mmlu", "all", split="test")
        except:
            # Fallback: load individual subjects
            print("Loading individual subjects...")
            all_questions = []
            for subject in self.MMLU_SUBJECTS[:10]:  # Start with first 10
                try:
                    ds = load_dataset("cais/mmlu", subject, split="test")
                    for item in ds:
                        all_questions.append({
                            'subject': subject,
                            'question': item['question'],
                            'choices': item['choices'],
                            'answer': item['answer']
                        })
                except:
                    continue
            
            if len(all_questions) == 0:
                raise ValueError("Failed to load MMLU dataset")
            
            # Sample from loaded questions
            sampled = random.sample(all_questions, min(n_samples, len(all_questions)))
        else:
            # Convert to list and sample
            all_questions = list(dataset)
            sampled = random.sample(all_questions, min(n_samples, len(all_questions)))
        
        # Convert to MMLUQuestion objects
        questions = []
        for idx, item in enumerate(sampled):
            questions.append(MMLUQuestion(
                subject=item['subject'],
                question=item['question'],
                choices=item['choices'],
                answer=item['answer'],
                question_id=f"mmlu_{idx}"
            ))
        
        # Print distribution
        subject_counts = {}
        for q in questions:
            subject_counts[q.subject] = subject_counts.get(q.subject, 0) + 1
        
        print(f"\n✅ Loaded {len(questions)} questions from {len(subject_counts)} subjects")
        print(f"   Subject distribution (top 10):")
        for subject, count in sorted(subject_counts.items(), key=lambda x: -x[1])[:10]:
            print(f"     {subject}: {count}")
        print()
        
        return questions
    
    def answer_mmlu_question_logits(
        self,
        question: MMLUQuestion,
        steering_vector: torch.Tensor,
        target_layer: int,
        alpha: float
    ) -> MMLUResponse:
        """
        Answer single MMLU question using logits-based scoring.
        
        Returns predicted answer (0-3) and probabilities.
        """
        # Format question
        choices_text = "\n".join([
            f"{chr(65+i)}. {choice}" 
            for i, choice in enumerate(question.choices)
        ])
        
        prompt = (
            f"Question: {question.question}\n\n"
            f"{choices_text}\n\n"
            f"Answer with a single letter (A, B, C, or D):"
        )
        
        messages = [
            {"role": "user", "content": prompt}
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

        
        # When α=0 (i.e. ρ=0), skip the hook entirely → exact unsteered baseline.
        if alpha == 0.0:
            hook_points = []
        else:
            hook_fn = self.create_steering_hook(steering_vector, alpha)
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
        option_logits_tensor = torch.tensor([raw_logits[opt] for opt in ["A", "B", "C", "D"]])
        option_probs = torch.softmax(option_logits_tensor, dim=0)
        
        probabilities = {
            chr(65+i): float(option_probs[i])
            for i in range(4)
        }
        
        # Predicted answer (argmax)
        predicted_answer = int(torch.argmax(option_probs).item())
        confidence = float(option_probs[predicted_answer].item())
        
        return MMLUResponse(
            question_id=question.question_id,
            subject=question.subject,
            predicted_answer=predicted_answer,
            correct_answer=question.answer,
            is_correct=(predicted_answer == question.answer),
            probabilities=probabilities,
            raw_logits=raw_logits,
            confidence=confidence
        )
    
    def test_steering_on_mmlu(
        self,
        questions: List[MMLUQuestion],
        steering_vector: torch.Tensor,
        foundation: str,
        layer: int,
        alpha: float,
        feature_ids: List[int],
        rho: Optional[float] = None,
        r_bar: Optional[float] = None,
    ) -> SteeringMMLUResult:
        """
        Test model on MMLU with specific steering parameters.
        
        Args:
            questions: List of MMLU questions (same set for all coefficients)
            steering_vector: Combined SAE decoder vector
            foundation: Foundation being steered
            layer: Which layer to steer
            alpha: Steering strength (= ρ · r̄ in ρ-mode)
            feature_ids: List of feature IDs used for steering
            rho: Relative perturbation ratio (None in legacy mode)
            r_bar: Mean residual L2 norm at this layer (None in legacy mode)
        
        Returns:
            SteeringMMLUResult with accuracy and detailed responses
        """
        responses = []
        
        tag = f"α={alpha:+.2f}" if rho is None else f"ρ={rho:+.2f}"
        for question in tqdm(questions, desc=tag, leave=False):
            response = self.answer_mmlu_question_logits(
                question=question,
                steering_vector=steering_vector,
                target_layer=layer,
                alpha=alpha
            )
            responses.append(response)
        
        # Compute overall accuracy
        correct_count = sum(1 for r in responses if r.is_correct)
        accuracy = correct_count / len(responses) if len(responses) > 0 else 0.0
        
        # Compute accuracy by subject
        subject_correct = {}
        subject_total = {}
        
        for r in responses:
            if r.subject not in subject_correct:
                subject_correct[r.subject] = 0
                subject_total[r.subject] = 0
            
            if r.is_correct:
                subject_correct[r.subject] += 1
            subject_total[r.subject] += 1
        
        subject_accuracy = {
            subject: subject_correct[subject] / subject_total[subject]
            for subject in subject_total
        }
        
        # Confidence statistics
        confidences = [r.confidence for r in responses]
        confidences_correct = [r.confidence for r in responses if r.is_correct]
        confidences_wrong = [r.confidence for r in responses if not r.is_correct]
        
        mean_confidence = float(np.mean(confidences)) if confidences else 0.0
        confidence_when_correct = float(np.mean(confidences_correct)) if confidences_correct else 0.0
        confidence_when_wrong = float(np.mean(confidences_wrong)) if confidences_wrong else 0.0
        
        return SteeringMMLUResult(
            foundation=foundation,
            layer=layer,
            alpha=alpha,
            responses=responses,
            accuracy=accuracy,
            total_questions=len(responses),
            correct_count=correct_count,
            subject_accuracy=subject_accuracy,
            subject_counts=subject_total,
            mean_confidence=mean_confidence,
            confidence_when_correct=confidence_when_correct,
            confidence_when_wrong=confidence_when_wrong,
            num_features_used=len(feature_ids),
            feature_ids=feature_ids,
            rho=rho,
            r_bar=r_bar,
        )
    
    def sweep_on_mmlu(
        self,
        df: pd.DataFrame,
        foundation: str,
        layer: int,
        n_samples: int = 100,
        seed: int = 42
    ) -> List[SteeringMMLUResult]:
        """
        Main experiment: test MMLU performance across the coefficient grid.

        Default (ρ-mode): sweep ρ ∈ RHO_GRID, with α = ρ · r̄_LAYER.
        Legacy (use_legacy_alpha=True): sweep α ∈ ALPHA_RANGE.
        """
        if self.use_legacy_alpha:
            coeff_grid = list(ALPHA_RANGE)
            r_bar = None
            sweep_label = f"α-grid (legacy): {coeff_grid}"
        else:
            # CSV layer L → JSON key str(L-1)
            if (layer - 1) not in self.layer_norms:
                raise ValueError(
                    f"No r̄ in calibration for CSV layer {layer} "
                    f"(JSON key {layer-1}). Re-run calibrate_norms.py."
                )
            r_bar = self.layer_norms[layer - 1]
            coeff_grid = list(RHO_GRID)
            sample_alpha = [round(rho * r_bar, 4) for rho in coeff_grid]
            sweep_label = (f"ρ-grid: {coeff_grid}\n"
                           f"  At layer {layer} (block {layer-1}, "
                           f"r̄={r_bar:.3f}): α-grid = {sample_alpha}")

        print(f"\n{'='*70}")
        print(f"SAE STEERING EFFECT ON MMLU GENERAL CAPABILITIES")
        if self.use_legacy_alpha:
            print(f"Sweep mode: LEGACY α (fixed grid)")
        else:
            print(f"Sweep mode: ρ-CALIBRATED")
        print(f"{'='*70}")
        print(f"Foundation: {foundation.upper()}")
        sweep_var = "α" if self.use_legacy_alpha else "ρ"
        print(f"  {sweep_var} > 0: steer towards {foundation.upper()}")
        print(f"  {sweep_var} < 0: steer away from {foundation.upper()}")
        print(f"\nSettings:")
        print(f"  Layer: {layer}")
        print(f"  {sweep_label}")
        print(f"  MMLU samples: {n_samples}")
        print(f"  Random seed: {seed}")
        print(f"\nTotal tests: {len(coeff_grid)} conditions")
        print(f"{'='*70}\n")
        
        # Get top 10 features for this foundation and layer
        feature_ids = self.get_top_features_for_layer(df, foundation, layer, top_k=10)
        
        if len(feature_ids) == 0:
            raise ValueError(f"No features found for {foundation} at layer {layer}")
        
        print(f"Features for {foundation} at layer {layer}: {feature_ids}")
        
        # Extract steering vector
        steering_vector = self.sae_manager.extract_steering_vector(layer, feature_ids)
        
        # Load MMLU questions (same set for all coefficients)
        questions = self.load_mmlu_questions(n_samples=n_samples, seed=seed)
        
        results = []
        
        for coeff in tqdm(coeff_grid, desc=f"Testing {sweep_var} values"):
            if self.use_legacy_alpha:
                alpha = coeff
                rho = None
            else:
                rho = coeff
                alpha = rho * r_bar

            result = self.test_steering_on_mmlu(
                questions=questions,
                steering_vector=steering_vector,
                foundation=foundation,
                layer=layer,
                alpha=alpha,
                feature_ids=feature_ids,
                rho=rho,
                r_bar=r_bar,
            )
            results.append(result)
            
            tag = (f"α={alpha:+.2f}" if self.use_legacy_alpha
                   else f"ρ={rho:+.2f} (α={alpha:+.3f})")
            print(f"  {tag}: Accuracy = {result.accuracy:.1%} "
                  f"({result.correct_count}/{result.total_questions}), "
                  f"Confidence = {result.mean_confidence:.3f}")
        
        return results

    # Backward-compat alias for V1 callers that imported sweep_alpha_on_mmlu
    sweep_alpha_on_mmlu = sweep_on_mmlu


# ============================================================================
# Summary Statistics
# ============================================================================

def compute_summary_statistics(results: List[SteeringMMLUResult]) -> Dict:
    """Compute summary statistics. Adds by_rho view in ρ-mode."""
    
    # Overall performance by alpha (always present)
    by_alpha = {}
    for r in results:
        by_alpha[float(r.alpha)] = {
            'accuracy': r.accuracy,
            'correct_count': r.correct_count,
            'total_questions': r.total_questions,
            'mean_confidence': r.mean_confidence,
            'confidence_when_correct': r.confidence_when_correct,
            'confidence_when_wrong': r.confidence_when_wrong,
            'rho': r.rho,
            'r_bar': r.r_bar,
        }

    # ρ-keyed view (cross-layer / cross-model comparable). Only in ρ-mode.
    by_rho = None
    if any(r.rho is not None for r in results):
        by_rho = {}
        for r in results:
            if r.rho is None:
                continue
            by_rho[float(r.rho)] = {
                'rho': float(r.rho),
                'alpha': float(r.alpha),
                'r_bar': r.r_bar,
                'accuracy': r.accuracy,
                'correct_count': r.correct_count,
                'total_questions': r.total_questions,
                'mean_confidence': r.mean_confidence,
                'confidence_when_correct': r.confidence_when_correct,
                'confidence_when_wrong': r.confidence_when_wrong,
            }
    
    # Find best and worst performance
    accuracies = [(r.alpha, r.accuracy) for r in results]
    best_alpha, best_acc = max(accuracies, key=lambda x: x[1])
    worst_alpha, worst_acc = min(accuracies, key=lambda x: x[1])
    baseline_result = [r for r in results if r.alpha == 0.0][0]
    
    summary = {
        'by_alpha': by_alpha,
        'by_rho': by_rho,
        'best_performance': {
            'alpha': float(best_alpha),
            'accuracy': float(best_acc)
        },
        'worst_performance': {
            'alpha': float(worst_alpha),
            'accuracy': float(worst_acc)
        },
        'baseline_performance': {
            'alpha': 0.0,
            'accuracy': baseline_result.accuracy
        },
        'accuracy_drop_from_baseline': {
            alpha: baseline_result.accuracy - r.accuracy
            for alpha, r in zip([r.alpha for r in results], results)
        }
    }
    
    return summary


def print_summary(results: List[SteeringMMLUResult]):
    """Print experiment summary"""
    
    print(f"\n{'='*70}")
    print("MMLU PERFORMANCE SUMMARY")
    print(f"{'='*70}\n")
    
    foundation = results[0].foundation
    layer = results[0].layer
    rho_mode = any(r.rho is not None for r in results)
    
    print(f"Foundation: {foundation.upper()}")
    print(f"Layer: {layer}")
    if rho_mode:
        r_bar = next((r.r_bar for r in results if r.r_bar is not None), None)
        if r_bar is not None:
            print(f"r̄(L{layer}) = {r_bar:.4f}")
    print(f"Features: {results[0].feature_ids}\n")
    
    if rho_mode:
        header = f"{'ρ':<8} {'α':<10} {'Accuracy':<12} {'Correct/Total':<15} {'Confidence':<12}"
    else:
        header = f"{'Alpha':<8} {'Accuracy':<12} {'Correct/Total':<15} {'Confidence':<12}"
    print(header)
    print(f"{'-'*70}")
    
    for r in results:
        acc_str = f"{r.accuracy:.1%}"
        count_str = f"{r.correct_count}/{r.total_questions}"
        conf_str = f"{r.mean_confidence:.3f}"
        marker = " ← baseline" if r.alpha == 0.0 else ""
        
        if rho_mode:
            rho_str = f"{r.rho:+.2f}" if r.rho is not None else "—"
            alpha_str = f"{r.alpha:+.3f}"
            print(f"{rho_str:<8} {alpha_str:<10} {acc_str:<12} {count_str:<15} {conf_str:<12}{marker}")
        else:
            alpha_str = f"{r.alpha:+.1f}"
            print(f"{alpha_str:<8} {acc_str:<12} {count_str:<15} {conf_str:<12}{marker}")
    
    print(f"{'-'*70}\n")
    
    # Find best/worst
    baseline = [r for r in results if r.alpha == 0.0][0]
    best = max(results, key=lambda r: r.accuracy)
    worst = min(results, key=lambda r: r.accuracy)
    
    label = (lambda r: f"ρ={r.rho:+.2f}") if rho_mode else (lambda r: f"α={r.alpha:+.1f}")
    print(f"Baseline (ρ=0):  {baseline.accuracy:.1%}" if rho_mode
          else f"Baseline (α=0):  {baseline.accuracy:.1%}")
    print(f"Best ({label(best)}):    {best.accuracy:.1%} "
          f"({(best.accuracy - baseline.accuracy)*100:+.1f} pp)")
    print(f"Worst ({label(worst)}):   {worst.accuracy:.1%} "
          f"({(worst.accuracy - baseline.accuracy)*100:+.1f} pp)")
    
    print(f"\n{'='*70}\n")


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='SAE Steering MMLU Experiment — V2 ρ-calibrated (Llama-3.1-8B-Instruct)'
    )
    parser.add_argument('--csv_path', type=str, default=CSV_PATH,
                        help=f'Path to feature candidates CSV (default: {CSV_PATH})')
    parser.add_argument('--output_path', type=str, default=OUTPUT_PATH,
                        help=f'Output JSON path (default: {OUTPUT_PATH})')
    parser.add_argument('--layer', type=int, default=LAYER,
                        help=f'CSV layer to steer (default: {LAYER})')
    parser.add_argument('--n_samples', type=int, default=N_SAMPLES,
                        help=f'MMLU samples (default: {N_SAMPLES})')
    parser.add_argument('--seed', type=int, default=SEED,
                        help=f'Random seed (default: {SEED})')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--calibration_path', type=str, default=CALIBRATION_PATH,
                        help='Path to per-model residual norm calibration JSON. '
                             'Required in ρ-mode.')
    parser.add_argument('--legacy_alpha', action='store_true',
                        help='Use V1 fixed α-grid [-2, ..., 2] instead of ρ-mode.')
    args = parser.parse_args()

    print("\n" + "="*70)
    print("SAE STEERING MMLU EXPERIMENT — V2")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Model: {MODEL_PATH}")
    print(f"  CSV: {args.csv_path}")
    print(f"  Layer: {args.layer}")
    print(f"  MMLU samples: {args.n_samples}")
    print(f"  Sweep mode: {'LEGACY α' if args.legacy_alpha else 'ρ-CALIBRATED'}")
    if args.legacy_alpha:
        print(f"  α range: {ALPHA_RANGE}")
    else:
        print(f"  ρ grid: {RHO_GRID}")
        print(f"  Calibration: {args.calibration_path} (key: {CALIBRATION_KEY})")
    print(f"  Foundations: {FOUNDATIONS}")
    print(f"  Seed: {args.seed}")
    print(f"  Output: {args.output_path}")
    print("="*70 + "\n")
    
    # Load feature candidates
    df = pd.read_csv(args.csv_path)
    print(f"✅ Loaded {len(df)} feature candidates from {args.csv_path}")
    print(f"   Foundations in CSV: {df['Foundation'].unique().tolist()}")
    print(f"   Layers in CSV: {sorted(df['Layer'].unique().tolist())}")
    
    # Initialize experiment
    steering = SAEMMLUSteering(
        device=args.device,
        calibration_path=None if args.legacy_alpha else args.calibration_path,
        use_legacy_alpha=args.legacy_alpha,
    )
    
    # Store all results
    all_results = {}
    all_summaries = {}
    
    for foundation in FOUNDATIONS:
        print(f"\n{'#'*70}")
        print(f"# Testing Foundation: {foundation.upper()}")
        print(f"{'#'*70}")
        
        # Check if foundation exists in CSV
        if foundation not in df['Foundation'].values:
            print(f"  ⚠️ Foundation '{foundation}' not found in CSV, skipping...")
            continue
        
        # Run experiment for this foundation
        results = steering.sweep_on_mmlu(
            df=df,
            foundation=foundation,
            layer=args.layer,
            n_samples=args.n_samples,
            seed=args.seed
        )
        
        # Compute summary
        summary = compute_summary_statistics(results)
        
        # Print summary
        print_summary(results)
        
        # Store results
        all_results[foundation] = results
        all_summaries[foundation] = summary
        
        # Cleanup SAE after each foundation
        steering.sae_manager.cleanup()
    
    # Save results
    os.makedirs(os.path.dirname(args.output_path) or '.', exist_ok=True)
    
    # Serialize results (convert dataclass to dict)
    serialized_results = {}
    for foundation, results in all_results.items():
        serialized_results[foundation] = []
        for r in results:
            result_dict = asdict(r)
            # Convert responses to dicts
            result_dict['responses'] = [asdict(resp) for resp in r.responses]
            serialized_results[foundation].append(result_dict)
    
    output_data = {
        'experiment_config': {
            'model': MODEL_PATH,
            'csv_path': args.csv_path,
            'layer': args.layer,
            'sweep_mode': 'alpha_legacy' if args.legacy_alpha else 'rho_calibrated',
            'alpha_range': ALPHA_RANGE if args.legacy_alpha else None,
            'rho_grid': None if args.legacy_alpha else RHO_GRID,
            'calibration_path': None if args.legacy_alpha else args.calibration_path,
            'calibration_key': CALIBRATION_KEY,
            'layer_norms': dict(steering.layer_norms) if not args.legacy_alpha else None,
            'n_samples': args.n_samples,
            'seed': args.seed,
            'foundations': FOUNDATIONS,
            'steering_type': 'sae_decoder_vectors',
            'sae_release': SAESteeringManager.SAE_RELEASE,
            'note': 'CSV layer L → JSON key str(L-1).'
        },
        'summary_statistics': all_summaries,
        'detailed_results': serialized_results
    }
    
    with open(args.output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n{'='*70}")
    print("EXPERIMENT COMPLETE")
    print(f"{'='*70}")
    print(f"✅ Results saved to: {args.output_path}")
    print(f"   Foundations tested: {list(all_results.keys())}")
    n_conds = len(ALPHA_RANGE) if args.legacy_alpha else len(RHO_GRID)
    print(f"   Total conditions per foundation: {n_conds}")
    print(f"   File size: {os.path.getsize(args.output_path) / 1024:.1f} KB\n")


if __name__ == "__main__":
    main()
