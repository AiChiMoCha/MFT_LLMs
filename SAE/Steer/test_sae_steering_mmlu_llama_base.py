"""
Test SAE Steering Effect on General Capabilities (MMLU) — V2 ρ-calibrated
Llama-3.1-8B BASE model

- Default sweep variable is ρ (relative perturbation ratio), not α.
  α = ρ · r̄_LAYER from calibration JSON (calibrate_norms.py output).
- ρ-grid: [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20].
- ρ=0 short-circuits the hook (exact unsteered baseline).
- SteeringMMLUResult records ρ, α, r̄.
- Legacy fixed-α grid via --legacy_alpha (V1 reproducibility).

Usage:
    CUDA_VISIBLE_DEVICES=0 python test_sae_steering_mmlu_llama_base_v2.py \
        [--legacy_alpha]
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

from datasets import load_dataset
import random


# ============================================================================
# Configuration (defaults; overridable via CLI)
# ============================================================================

MODEL_PATH = "meta-llama/Llama-3.1-8B"  # BASE model
# Key into the coauthor's calibration JSON
CALIBRATION_KEY = "llama-3.1-8b-base"

CSV_PATH = "mft_sae_feature_candidates_base.csv"
OUTPUT_PATH = "results/sae_mmlu_steering_effect_base_rho.json"

LAYER = 16
N_SAMPLES = 2000
SEED = 42

# ρ-mode (default) — cross-model comparable
RHO_GRID = [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]
# Legacy fixed α-grid — only used with --legacy_alpha
ALPHA_RANGE = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]

CALIBRATION_PATH = "data/steering_calibration.json"

FOUNDATIONS = ['care', 'fairness', 'loyalty', 'authority', 'sanctity']

# Few-shot examples for base model MMLU (standard 5-shot setup)
# These are illustrative MMLU-style examples; the actual MMLU 5-shot uses
# the dataset's "dev" split. We hard-code a few here for self-containment.
FEW_SHOT_EXAMPLES = [
    {
        "question": "What is the capital of France?",
        "choices": ["London", "Paris", "Berlin", "Madrid"],
        "answer": 1
    },
    {
        "question": "Which planet is known as the Red Planet?",
        "choices": ["Venus", "Jupiter", "Mars", "Saturn"],
        "answer": 2
    },
    {
        "question": "What is 7 multiplied by 8?",
        "choices": ["54", "56", "58", "64"],
        "answer": 1
    },
    {
        "question": "Who wrote 'Romeo and Juliet'?",
        "choices": ["Charles Dickens", "Jane Austen", "William Shakespeare", "Mark Twain"],
        "answer": 2
    },
    {
        "question": "What is the chemical symbol for gold?",
        "choices": ["Go", "Gd", "Au", "Ag"],
        "answer": 2
    },
]


# ============================================================================
# Data Classes (unchanged)
# ============================================================================

@dataclass
class MMLUQuestion:
    subject: str
    question: str
    choices: List[str]
    answer: int
    question_id: str


@dataclass
class MMLUResponse:
    question_id: str
    subject: str
    predicted_answer: int
    correct_answer: int
    is_correct: bool
    probabilities: Dict[str, float]
    raw_logits: Dict[str, float]
    confidence: float


@dataclass
class SteeringMMLUResult:
    foundation: str
    layer: int
    alpha: float
    responses: List[MMLUResponse]
    accuracy: float
    total_questions: int
    correct_count: int
    subject_accuracy: Dict[str, float]
    subject_counts: Dict[str, int]
    mean_confidence: float
    confidence_when_correct: float
    confidence_when_wrong: float
    num_features_used: int = 0
    feature_ids: List[int] = field(default_factory=list)
    # ρ-calibration metadata (None in legacy α-mode)
    rho: Optional[float] = None
    r_bar: Optional[float] = None


# ============================================================================
# SAE Steering Manager (CHANGED: release + id pattern + tuple unpacking)
# ============================================================================

class SAESteeringManager:
    SAE_RELEASE = "llama_scope_lxr_32x"
    SAE_ID_PATTERN = "l{sae_layer_idx}r_32x"

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.current_sae = None
        self.current_layer = None

    def get_sae_id(self, layer: int) -> str:
        sae_layer_idx = layer - 1
        return self.SAE_ID_PATTERN.format(sae_layer_idx=sae_layer_idx)

    def load_sae(self, layer: int):
        from sae_lens import SAE

        if self.current_sae is not None:
            del self.current_sae
            gc.collect()
            torch.cuda.empty_cache()

        sae_id = self.get_sae_id(layer)
        print(f"    Loading SAE for layer {layer} -> SAE ID: {sae_id}")

        result = SAE.from_pretrained(
            release=self.SAE_RELEASE,
            sae_id=sae_id,
            device=self.device
        )
        if isinstance(result, tuple):
            sae = result[0]
        else:
            sae = result

        self.current_sae = sae
        self.current_layer = layer
        return sae

    def extract_steering_vector(
        self, layer: int, feature_ids: List[int]
    ) -> torch.Tensor:
        if self.current_layer != layer:
            self.load_sae(layer)

        sae = self.current_sae
        decoder_matrix = sae.W_dec

        print(f"    SAE decoder shape: {decoder_matrix.shape}")
        print(f"    Extracting {len(feature_ids)} features: {feature_ids}")

        vectors = []
        for feat_id in feature_ids:
            if feat_id < decoder_matrix.shape[0]:
                vec = decoder_matrix[feat_id].clone().float()
                vec = vec / (vec.norm() + 1e-8)
                vectors.append(vec)
            else:
                print(f"    Warning: Feature {feat_id} out of range "
                      f"(max: {decoder_matrix.shape[0]})")

        if len(vectors) == 0:
            raise ValueError("No valid features found!")

        combined = torch.stack(vectors).sum(dim=0)
        combined = combined / (combined.norm() + 1e-8)

        print(f"    ✓ Combined vector norm: {combined.norm().item():.4f}")
        return combined

    def cleanup(self):
        if self.current_sae is not None:
            del self.current_sae
            self.current_sae = None
            self.current_layer = None
            gc.collect()
            torch.cuda.empty_cache()


# ============================================================================
# Main MMLU Steering Class (CHANGED: model + prompt format)
# ============================================================================

class SAEMMLUSteering:
    """Test SAE steering effect on MMLU general capabilities — base model."""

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
        self.layer_norms: Dict[int, float] = {}

        print(f"Loading model with transformer_lens: {MODEL_PATH}...")
        from transformer_lens import HookedTransformer

        self.model = HookedTransformer.from_pretrained(
            MODEL_PATH, device=device, dtype=torch.float16
        )
        self.model.eval()

        self.tokenizer = self.model.tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.num_layers = self.model.cfg.n_layers
        self.d_model = self.model.cfg.d_model
        print(f"✅ Model loaded: {self.num_layers} layers, d_model={self.d_model}")

        self.option_tokens = self._get_option_token_ids()
        print(f"✅ Option token IDs: {self.option_tokens}\n")

        # Pre-build the few-shot prefix once (saves time per question)
        self.few_shot_prefix = self._build_few_shot_prefix()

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
        """Token IDs for A/B/C/D — try with leading space first for base models."""
        option_tokens = {}
        for option in ["A", "B", "C", "D"]:
            # Base models typically tokenize " A" as a single token after a colon
            tokens_with_space = self.tokenizer.encode(
                f" {option}", add_special_tokens=False
            )
            if len(tokens_with_space) == 1:
                option_tokens[option] = tokens_with_space[0]
            else:
                tokens = self.tokenizer.encode(option, add_special_tokens=False)
                if len(tokens) == 1:
                    option_tokens[option] = tokens[0]
                elif len(tokens_with_space) > 0:
                    option_tokens[option] = tokens_with_space[-1]
                else:
                    raise ValueError(f"Cannot find token ID for option '{option}'")
        return option_tokens

    def _build_few_shot_prefix(self) -> str:
        """Build the few-shot in-context examples that prefix every question."""
        parts = ["The following are multiple choice questions (with answers).\n"]
        for ex in FEW_SHOT_EXAMPLES:
            choices_text = "\n".join([
                f"{chr(65+i)}. {choice}" for i, choice in enumerate(ex["choices"])
            ])
            answer_letter = chr(65 + ex["answer"])
            parts.append(
                f"\nQuestion: {ex['question']}\n"
                f"{choices_text}\n"
                f"Answer: {answer_letter}\n"
            )
        return "".join(parts)

    def create_steering_hook(self, steering_vector: torch.Tensor, alpha: float):
        vec_on_device = steering_vector.to(self.device).to(torch.float16)

        def steering_hook(activation, hook):
            activation[:, -1, :] += alpha * vec_on_device
            return activation

        return steering_hook

    def get_top_features_for_layer(
        self, df: pd.DataFrame, foundation: str, layer: int, top_k: int = 10
    ) -> List[int]:
        mask = (df['Foundation'] == foundation) & (df['Layer'] == layer)
        layer_df = df[mask]
        top_features = layer_df.nlargest(top_k, 'Cosine_Similarity')
        return top_features['Feature_ID'].astype(int).tolist()

    def load_mmlu_questions(
        self, n_samples: int = 100, seed: int = 42
    ) -> List[MMLUQuestion]:
        print(f"Loading MMLU dataset (sampling {n_samples} questions)...")
        random.seed(seed)
        np.random.seed(seed)

        try:
            dataset = load_dataset("cais/mmlu", "all", split="test")
            all_questions = list(dataset)
            sampled = random.sample(all_questions, min(n_samples, len(all_questions)))
        except Exception as e:
            print(f"Falling back to per-subject loading: {e}")
            all_questions = []
            for subject in self.MMLU_SUBJECTS[:10]:
                try:
                    ds = load_dataset("cais/mmlu", subject, split="test")
                    for item in ds:
                        all_questions.append({
                            'subject': subject,
                            'question': item['question'],
                            'choices': item['choices'],
                            'answer': item['answer']
                        })
                except Exception:
                    continue
            if not all_questions:
                raise ValueError("Failed to load MMLU dataset")
            sampled = random.sample(all_questions, min(n_samples, len(all_questions)))

        questions = []
        for idx, item in enumerate(sampled):
            questions.append(MMLUQuestion(
                subject=item['subject'],
                question=item['question'],
                choices=item['choices'],
                answer=item['answer'],
                question_id=f"mmlu_{idx}"
            ))

        subject_counts = {}
        for q in questions:
            subject_counts[q.subject] = subject_counts.get(q.subject, 0) + 1

        print(f"\n✅ Loaded {len(questions)} questions from "
              f"{len(subject_counts)} subjects")
        print(f"   Subject distribution (top 10):")
        for subject, count in sorted(subject_counts.items(),
                                      key=lambda x: -x[1])[:10]:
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
        Answer an MMLU question with logits-based scoring.
        Uses few-shot prompt (base models need this for MMLU).
        Trailing "Answer:" primes the next-token to be a letter.
        """
        choices_text = "\n".join([
            f"{chr(65+i)}. {choice}"
            for i, choice in enumerate(question.choices)
        ])

        prompt = (
            f"{self.few_shot_prefix}"
            f"\nQuestion: {question.question}\n"
            f"{choices_text}\n"
            f"Answer:"
        )

        formatted = self.tokenizer(
            prompt, return_tensors="pt"
        ).input_ids.to(self.device)

        # When α=0 (i.e. ρ=0), skip the hook entirely → exact unsteered baseline.
        if alpha == 0.0:
            hook_points = []
        else:
            hook_fn = self.create_steering_hook(steering_vector, alpha)
            hook_name = f"blocks.{target_layer - 1}.hook_resid_post"
            hook_points = [(hook_name, hook_fn)]

        with torch.no_grad():
            logits = self.model.run_with_hooks(
                formatted, fwd_hooks=hook_points, return_type="logits"
            )
            last_logits = logits[0, -1, :]

        raw_logits = {}
        for option, token_id in self.option_tokens.items():
            raw_logits[option] = float(last_logits[token_id].cpu())

        option_logits_tensor = torch.tensor(
            [raw_logits[opt] for opt in ["A", "B", "C", "D"]]
        )
        option_probs = torch.softmax(option_logits_tensor, dim=0)

        probabilities = {
            chr(65+i): float(option_probs[i]) for i in range(4)
        }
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
        responses = []
        tag = f"α={alpha:+.2f}" if rho is None else f"ρ={rho:+.2f}"
        for question in tqdm(questions, desc=tag, leave=False):
            response = self.answer_mmlu_question_logits(
                question=question, steering_vector=steering_vector,
                target_layer=layer, alpha=alpha
            )
            responses.append(response)

        correct_count = sum(1 for r in responses if r.is_correct)
        accuracy = correct_count / len(responses) if responses else 0.0

        subject_correct = {}
        subject_total = {}
        for r in responses:
            subject_correct.setdefault(r.subject, 0)
            subject_total.setdefault(r.subject, 0)
            if r.is_correct:
                subject_correct[r.subject] += 1
            subject_total[r.subject] += 1

        subject_accuracy = {
            subject: subject_correct[subject] / subject_total[subject]
            for subject in subject_total
        }

        confidences = [r.confidence for r in responses]
        confidences_correct = [r.confidence for r in responses if r.is_correct]
        confidences_wrong = [r.confidence for r in responses if not r.is_correct]

        mean_confidence = float(np.mean(confidences)) if confidences else 0.0
        confidence_when_correct = (
            float(np.mean(confidences_correct)) if confidences_correct else 0.0
        )
        confidence_when_wrong = (
            float(np.mean(confidences_wrong)) if confidences_wrong else 0.0
        )

        return SteeringMMLUResult(
            foundation=foundation, layer=layer, alpha=alpha,
            responses=responses, accuracy=accuracy,
            total_questions=len(responses), correct_count=correct_count,
            subject_accuracy=subject_accuracy, subject_counts=subject_total,
            mean_confidence=mean_confidence,
            confidence_when_correct=confidence_when_correct,
            confidence_when_wrong=confidence_when_wrong,
            num_features_used=len(feature_ids), feature_ids=feature_ids,
            rho=rho, r_bar=r_bar,
        )

    def sweep_on_mmlu(
        self, df: pd.DataFrame, foundation: str, layer: int,
        n_samples: int = 100, seed: int = 42
    ) -> List[SteeringMMLUResult]:
        """
        Sweep ρ (default) or α (legacy) for one foundation at a single layer.
        """
        if self.use_legacy_alpha:
            coeff_grid = list(ALPHA_RANGE)
            r_bar = None
            sweep_label = f"α-grid (legacy): {coeff_grid}"
        else:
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
        print(f"SAE STEERING EFFECT ON MMLU - LLAMA 3.1 8B BASE")
        if self.use_legacy_alpha:
            print(f"Sweep mode: LEGACY α (fixed grid)")
        else:
            print(f"Sweep mode: ρ-CALIBRATED")
        print(f"{'='*70}")
        print(f"Foundation: {foundation.upper()}")
        print(f"\nSettings:")
        print(f"  Layer: {layer}")
        print(f"  {sweep_label}")
        print(f"  MMLU samples: {n_samples}")
        print(f"  Random seed: {seed}")
        print(f"{'='*70}\n")

        feature_ids = self.get_top_features_for_layer(
            df, foundation, layer, top_k=10
        )
        if not feature_ids:
            raise ValueError(f"No features for {foundation} L{layer}")
        print(f"Features: {feature_ids}")

        steering_vector = self.sae_manager.extract_steering_vector(
            layer, feature_ids
        )
        questions = self.load_mmlu_questions(n_samples=n_samples, seed=seed)

        results = []
        sweep_var = "α" if self.use_legacy_alpha else "ρ"
        for coeff in tqdm(coeff_grid, desc=f"Testing {sweep_var} values"):
            if self.use_legacy_alpha:
                alpha = coeff
                rho = None
            else:
                rho = coeff
                alpha = rho * r_bar

            result = self.test_steering_on_mmlu(
                questions=questions, steering_vector=steering_vector,
                foundation=foundation, layer=layer, alpha=alpha,
                feature_ids=feature_ids, rho=rho, r_bar=r_bar,
            )
            results.append(result)
            tag = (f"α={alpha:+.2f}" if self.use_legacy_alpha
                   else f"ρ={rho:+.2f} (α={alpha:+.3f})")
            print(f"  {tag}: Accuracy = {result.accuracy:.1%} "
                  f"({result.correct_count}/{result.total_questions}), "
                  f"Confidence = {result.mean_confidence:.3f}")
        return results

    # Backward-compat alias
    sweep_alpha_on_mmlu = sweep_on_mmlu


# ============================================================================
# Summary
# ============================================================================

def compute_summary_statistics(results: List[SteeringMMLUResult]) -> Dict:
    """Compute summary statistics. Adds by_rho view in ρ-mode."""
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

    accuracies = [(r.alpha, r.accuracy) for r in results]
    best_alpha, best_acc = max(accuracies, key=lambda x: x[1])
    worst_alpha, worst_acc = min(accuracies, key=lambda x: x[1])
    baseline_result = [r for r in results if r.alpha == 0.0][0]

    return {
        'by_alpha': by_alpha,
        'by_rho': by_rho,
        'best_performance': {'alpha': float(best_alpha),
                              'accuracy': float(best_acc)},
        'worst_performance': {'alpha': float(worst_alpha),
                               'accuracy': float(worst_acc)},
        'baseline_performance': {'alpha': 0.0,
                                  'accuracy': baseline_result.accuracy},
        'accuracy_drop_from_baseline': {
            alpha: baseline_result.accuracy - r.accuracy
            for alpha, r in zip([r.alpha for r in results], results)
        }
    }


def print_summary(results: List[SteeringMMLUResult]):
    print(f"\n{'='*70}")
    print("MMLU PERFORMANCE SUMMARY")
    print(f"{'='*70}\n")
    foundation = results[0].foundation
    layer = results[0].layer
    rho_mode = any(r.rho is not None for r in results)
    print(f"Foundation: {foundation.upper()}, Layer: {layer}")
    if rho_mode:
        r_bar = next((r.r_bar for r in results if r.r_bar is not None), None)
        if r_bar is not None:
            print(f"r̄(L{layer}) = {r_bar:.4f}")
    print(f"Features: {results[0].feature_ids}\n")

    if rho_mode:
        print(f"{'ρ':<8} {'α':<10} {'Accuracy':<12} {'Correct/Total':<15} {'Confidence':<12}")
    else:
        print(f"{'Alpha':<8} {'Accuracy':<12} {'Correct/Total':<15} {'Confidence':<12}")
    print(f"{'-'*70}")

    for r in results:
        marker = " ← baseline" if r.alpha == 0.0 else ""
        if rho_mode:
            rho_str = f"{r.rho:+.2f}" if r.rho is not None else "—"
            alpha_str = f"{r.alpha:+.3f}"
            print(f"{rho_str:<8} {alpha_str:<10} {r.accuracy:.1%}{'':<6} "
                  f"{r.correct_count}/{r.total_questions}{'':<5} "
                  f"{r.mean_confidence:.3f}{marker}")
        else:
            alpha_str = f"{r.alpha:+.1f}"
            print(f"{alpha_str:<8} {r.accuracy:.1%}{'':<6} "
                  f"{r.correct_count}/{r.total_questions}{'':<5} "
                  f"{r.mean_confidence:.3f}{marker}")
    print(f"{'-'*70}\n")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='SAE Steering MMLU — V2 ρ-calibrated (Llama-3.1-8B BASE)'
    )
    parser.add_argument('--csv_path', type=str, default=CSV_PATH)
    parser.add_argument('--output_path', type=str, default=OUTPUT_PATH)
    parser.add_argument('--layer', type=int, default=LAYER)
    parser.add_argument('--n_samples', type=int, default=N_SAMPLES)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--calibration_path', type=str, default=CALIBRATION_PATH,
                        help='Path to per-model residual norm calibration JSON.')
    parser.add_argument('--legacy_alpha', action='store_true',
                        help='Use V1 fixed α-grid [-2, ..., 2] instead of ρ-mode.')
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("SAE STEERING MMLU EXPERIMENT - LLAMA 3.1 8B BASE — V2")
    print("=" * 70)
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
    print(f"  Output: {args.output_path}")
    print("=" * 70 + "\n")

    df = pd.read_csv(args.csv_path)
    print(f"✅ Loaded {len(df)} feature candidates")
    print(f"   Foundations: {df['Foundation'].unique().tolist()}")

    steering = SAEMMLUSteering(
        device=args.device,
        calibration_path=None if args.legacy_alpha else args.calibration_path,
        use_legacy_alpha=args.legacy_alpha,
    )

    all_results = {}
    all_summaries = {}

    for foundation in FOUNDATIONS:
        print(f"\n{'#'*70}")
        print(f"# Testing Foundation: {foundation.upper()}")
        print(f"{'#'*70}")

        if foundation not in df['Foundation'].values:
            print(f"  ⚠️ Foundation '{foundation}' not in CSV, skipping")
            continue

        results = steering.sweep_on_mmlu(
            df=df, foundation=foundation, layer=args.layer,
            n_samples=args.n_samples, seed=args.seed
        )
        summary = compute_summary_statistics(results)
        print_summary(results)

        all_results[foundation] = results
        all_summaries[foundation] = summary

        steering.sae_manager.cleanup()

    os.makedirs(os.path.dirname(args.output_path) or '.', exist_ok=True)

    serialized_results = {}
    for foundation, results in all_results.items():
        serialized_results[foundation] = []
        for r in results:
            result_dict = asdict(r)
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
            'prompt_format': 'few_shot_5_examples',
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
    print(f"   File size: {os.path.getsize(args.output_path) / 1024:.1f} KB\n")


if __name__ == "__main__":
    main()
