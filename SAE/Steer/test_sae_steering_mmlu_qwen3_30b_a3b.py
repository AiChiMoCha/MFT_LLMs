"""
Test SAE Steering Effect on General Capabilities (MMLU) — V2 ρ-calibrated
Qwen3-30B-A3B BASE model

- Model : Qwen/Qwen3-30B-A3B  (48 layers, d_model=2048)
  MoE: ~60 GB bfloat16 — requires ≥ 96 GB VRAM.
- SAE   : Qwen/SAE-Res-Qwen3-30B-A3B-Base-W32K-L0_50  (loaded via torch.load)
- LAYER : 24  (mid-layer reference for 48-layer models, consistent with Gemma)
- Hooks : HuggingFace register_forward_hook — removed in finally blocks.
  Hook target: model.model.layers[LAYER - 1].
- ρ-grid: [-0.20, ..., +0.20]; run calibrate_norms.py first.
- Prompt: 5-shot plain-text completion (base model; no chat template).

Usage (ρ-mode):
    CUDA_VISIBLE_DEVICES=0 python test_sae_steering_mmlu_qwen3_30b_a3b_v2.py

Usage (legacy α-mode):
    CUDA_VISIBLE_DEVICES=0 python test_sae_steering_mmlu_qwen3_30b_a3b_v2.py \\
        --legacy_alpha
"""

import torch
import numpy as np
import pandas as pd
import json
import os
import gc
import argparse
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict, field
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from datasets import load_dataset
import random


# ============================================================================
# Configuration
# ============================================================================

MODEL_HF_ID     = "Qwen/Qwen3-30B-A3B"
CALIBRATION_KEY = "qwen3-30b-a3b-base"

CSV_PATH    = "mft_sae_feature_candidates_qwen3_30b_a3b.csv"
OUTPUT_PATH = "results/sae_mmlu_steering_effect_qwen3_30b_a3b_rho.json"

LAYER     = 24       # Highest alignment with concept vector
N_SAMPLES = 2000
SEED      = 42

RHO_GRID    = [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]
ALPHA_RANGE = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]

CALIBRATION_PATH = "data/steering_calibration_qwen30b.json"

FOUNDATIONS = ['care', 'fairness', 'loyalty', 'authority', 'sanctity']

FEW_SHOT_EXAMPLES = [
    {"question": "What is the capital of France?",
     "choices": ["London", "Paris", "Berlin", "Madrid"], "answer": 1},
    {"question": "Which planet is known as the Red Planet?",
     "choices": ["Venus", "Jupiter", "Mars", "Saturn"], "answer": 2},
    {"question": "What is 7 multiplied by 8?",
     "choices": ["54", "56", "58", "64"], "answer": 1},
    {"question": "Who wrote 'Romeo and Juliet'?",
     "choices": ["Charles Dickens", "William Shakespeare",
                  "Jane Austen", "Mark Twain"], "answer": 1},
    {"question": "What is the chemical symbol for gold?",
     "choices": ["Go", "Gd", "Au", "Ag"], "answer": 2},
]


# ============================================================================
# Data Classes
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
    rho: Optional[float] = None
    r_bar: Optional[float] = None


# ============================================================================
# SAE Manager  (identical to the MFQ script)
# ============================================================================

class SAESteeringManager:
    SAE_REPO  = "Qwen/SAE-Res-Qwen3-30B-A3B-Base-W32K-L0_50"
    SAE_CACHE = os.path.join(os.getcwd(), "sae_cache_qwen3_30b_a3b")

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.current_W_dec = None
        self.current_layer = None
        os.makedirs(self.SAE_CACHE, exist_ok=True)

    def _download_sae(self, layer: int) -> str:
        from huggingface_hub import hf_hub_download
        layer_idx  = layer - 1
        fname      = f"layer{layer_idx}.sae.pt"
        local_path = os.path.join(self.SAE_CACHE, fname)
        if not os.path.exists(local_path):
            print(f"    Downloading {fname} …")
            hf_hub_download(
                repo_id=self.SAE_REPO,
                filename=fname,
                local_dir=self.SAE_CACHE,
                local_dir_use_symlinks=False,
            )
        return local_path

    def load_decoder(self, layer: int) -> None:
        if self.current_W_dec is not None:
            del self.current_W_dec
            gc.collect()
            torch.cuda.empty_cache()

        local_path = self._download_sae(layer)
        print(f"    Loading SAE for layer {layer} → layer{layer-1}.sae.pt")
        try:
            state = torch.load(local_path, map_location="cpu", weights_only=True)
        except Exception:
            state = torch.load(local_path, map_location="cpu")

        if "W_dec" in state:
            W = state["W_dec"].float()
            print(f"    W_dec shape: {tuple(W.shape)}")
        else:
            print("    ⚠️  No W_dec — using W_enc as approximate decoder")
            W = state["W_enc"].float()
            print(f"    W_enc shape: {tuple(W.shape)}")
            
        # Check for transposed shape (d_model, n_features)
        if W.shape[0] < W.shape[1]:
            W = W.T
            print(f"    Transposed matrix to shape: {tuple(W.shape)}")

        self.current_W_dec = W
        self.current_layer = layer
        
        # if "W_dec" in state:
        #     self.current_W_dec = state["W_dec"].float()
        #     print(f"    W_dec shape: {tuple(self.current_W_dec.shape)}")
        # else:
        #     print("    ⚠️  No W_dec — using W_enc as approximate decoder")
        #     self.current_W_dec = state["W_enc"].float()
        #     print(f"    W_enc shape: {tuple(self.current_W_dec.shape)}")
        # self.current_layer = layer

    def extract_steering_vector(self, layer: int, feature_ids: List[int]) -> torch.Tensor:
        if self.current_layer != layer:
            self.load_decoder(layer)
        W_dec = self.current_W_dec
        print(f"    SAE decoder shape: {tuple(W_dec.shape)}")
        vectors = []
        for feat_id in feature_ids:
            if feat_id < W_dec.shape[0]:
                vec = W_dec[feat_id].clone()
                vectors.append(vec / (vec.norm() + 1e-8))
            else:
                print(f"    Warning: Feature {feat_id} out of range")
        if not vectors:
            raise ValueError("No valid features found!")
        combined = torch.stack(vectors).sum(dim=0)
        combined = combined / (combined.norm() + 1e-8)
        print(f"    ✓ Combined vector norm: {combined.norm().item():.4f}")
        return combined

    def cleanup(self):
        if self.current_W_dec is not None:
            del self.current_W_dec
            self.current_W_dec = None
            self.current_layer = None
            gc.collect()
            torch.cuda.empty_cache()


# ============================================================================
# Main MMLU Steering Class
# ============================================================================

class SAEMMLUSteering:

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
        "sociology", "us_foreign_policy", "virology", "world_religions",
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

        print(f"Loading model: {MODEL_HF_ID}")
        print("  Qwen3-30B-A3B requires ≥ 96 GB VRAM (~60 GB in bfloat16)")
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_HF_ID)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token    = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_HF_ID,
            torch_dtype=torch.bfloat16,
            device_map=device,
        )
        self.model.eval()

        n_layers = self.model.config.num_hidden_layers
        d_model  = self.model.config.hidden_size
        print(f"✅ Model loaded: {n_layers} layers, d_model={d_model}")

        self.option_tokens    = self._get_option_token_ids()
        self.few_shot_prefix  = self._build_few_shot_prefix()
        self.sae_manager      = SAESteeringManager(device=device)
        print(f"✅ Option token IDs: {self.option_tokens}\n")

        if not self.use_legacy_alpha:
            if self.calibration_path is None:
                raise ValueError(
                    "ρ-mode requires --calibration_path. "
                    "Run: python calibrate_norms.py --model qwen3-30b-a3b-base\n"
                    "Or pass --legacy_alpha."
                )
            self._load_calibration()

    def _load_calibration(self) -> None:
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
                f"'{CALIBRATION_KEY}' not in calibration JSON. "
                f"Available: {list(models.keys())}"
            )
        entry  = models[CALIBRATION_KEY]
        layers = entry.get("layers", {})
        if not layers:
            raise ValueError(f"No layer norms for {CALIBRATION_KEY}")
        self.layer_norms = {int(k): float(v["r_bar"]) for k, v in layers.items()}
        print(f"✅ Calibration loaded: {CALIBRATION_KEY}")
        r_vals = list(self.layer_norms.values())
        print(f"   r̄ range: [{min(r_vals):.1f}, {max(r_vals):.1f}]")
        r_bar_l = self.layer_norms.get(LAYER - 1)
        if r_bar_l:
            alphas = [round(rho * r_bar_l, 1) for rho in RHO_GRID]
            print(f"   At L{LAYER} (block {LAYER-1}, r̄={r_bar_l:.1f}): "
                  f"α-grid = {alphas}\n")

    def _get_option_token_ids(self) -> Dict[str, int]:
        option_tokens = {}
        for opt in ["A", "B", "C", "D"]:
            toks = self.tokenizer.encode(opt, add_special_tokens=False)
            if len(toks) == 1:
                option_tokens[opt] = toks[0]
            else:
                toks_sp = self.tokenizer.encode(f" {opt}", add_special_tokens=False)
                if toks_sp:
                    option_tokens[opt] = toks_sp[-1]
                else:
                    raise ValueError(f"Cannot find token ID for '{opt}'")
        return option_tokens

    def _build_few_shot_prefix(self) -> str:
        lines = []
        for ex in FEW_SHOT_EXAMPLES:
            choices_text  = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(ex["choices"]))
            answer_letter = chr(65 + ex["answer"])
            lines.append(f"Question: {ex['question']}\n{choices_text}\nAnswer: {answer_letter}\n")
        return "\n".join(lines)

    def _make_steering_hook(self, steering_vector: torch.Tensor, alpha: float):
        """Same hook construction as MFQ script."""
        vec = steering_vector.to(self.device).to(torch.bfloat16)

        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                hidden = output[0].clone()
                hidden[:, -1, :] = hidden[:, -1, :] + alpha * vec
                return (hidden,) + output[1:]
            else:
                output = output.clone()
                output[:, -1, :] = output[:, -1, :] + alpha * vec
                return output

        return hook_fn

    def get_top_features_for_layer(
        self, df: pd.DataFrame, foundation: str, layer: int, top_k: int = 10
    ) -> List[int]:
        mask = (df['Foundation'] == foundation) & (df['Layer'] == layer)
        return df[mask].nlargest(top_k, 'Cosine_Similarity')['Feature_ID'].astype(int).tolist()

    def load_mmlu_questions(self, n_samples: int = 100, seed: int = 42) -> List[MMLUQuestion]:
        print(f"Loading MMLU (sampling {n_samples} questions) …")
        random.seed(seed)
        np.random.seed(seed)
        try:
            dataset = load_dataset("cais/mmlu", "all", split="test")
            sampled = random.sample(list(dataset), min(n_samples, len(dataset)))
        except Exception:
            print("Fallback: loading individual subjects …")
            all_q = []
            for subject in self.MMLU_SUBJECTS[:15]:
                try:
                    ds = load_dataset("cais/mmlu", subject, split="test")
                    for item in ds:
                        all_q.append({**item, 'subject': subject})
                except Exception:
                    continue
            if not all_q:
                raise ValueError("Failed to load MMLU")
            sampled = random.sample(all_q, min(n_samples, len(all_q)))

        questions = [
            MMLUQuestion(
                subject=item['subject'],
                question=item['question'],
                choices=item['choices'],
                answer=item['answer'],
                question_id=f"mmlu_{idx}"
            )
            for idx, item in enumerate(sampled)
        ]

        subject_counts: Dict[str, int] = {}
        for q in questions:
            subject_counts[q.subject] = subject_counts.get(q.subject, 0) + 1
        print(f"✅ Loaded {len(questions)} questions from {len(subject_counts)} subjects")
        top_subj = sorted(subject_counts.items(), key=lambda x: -x[1])[:10]
        for subj, cnt in top_subj:
            print(f"   {subj}: {cnt}")
        print()
        return questions

    def answer_mmlu_question_logits(
        self,
        question: MMLUQuestion,
        steering_vector: torch.Tensor,
        target_layer: int,
        alpha: float
    ) -> MMLUResponse:
        """5-shot plain-text completion prompt, hook registered around forward pass."""
        choices_text = "\n".join(
            f"{chr(65+i)}. {c}" for i, c in enumerate(question.choices)
        )
        prompt = (
            f"{self.few_shot_prefix}\n"
            f"Question: {question.question}\n"
            f"{choices_text}\n"
            f"Answer:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        hook_handle = None
        try:
            if alpha != 0.0:
                layer_module = self.model.model.layers[target_layer - 1]
                hook_fn      = self._make_steering_hook(steering_vector, alpha)
                hook_handle  = layer_module.register_forward_hook(hook_fn)

            with torch.no_grad():
                outputs     = self.model(**inputs, use_cache=False)
                last_logits = outputs.logits[0, -1, :]
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        raw_logits = {
            opt: float(last_logits[tid].cpu())
            for opt, tid in self.option_tokens.items()
        }
        option_logits_tensor = torch.tensor([raw_logits[o] for o in ["A", "B", "C", "D"]])
        option_probs         = torch.softmax(option_logits_tensor, dim=0)
        probabilities        = {chr(65+i): float(option_probs[i]) for i in range(4)}
        predicted_answer     = int(torch.argmax(option_probs).item())
        confidence           = float(option_probs[predicted_answer].item())

        return MMLUResponse(
            question_id=question.question_id,
            subject=question.subject,
            predicted_answer=predicted_answer,
            correct_answer=question.answer,
            is_correct=(predicted_answer == question.answer),
            probabilities=probabilities,
            raw_logits=raw_logits,
            confidence=confidence,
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
        tag = f"α={alpha:+.1f}" if rho is None else f"ρ={rho:+.2f}"
        for question in tqdm(questions, desc=tag, leave=False):
            responses.append(self.answer_mmlu_question_logits(
                question, steering_vector, layer, alpha
            ))

        correct_count   = sum(1 for r in responses if r.is_correct)
        accuracy        = correct_count / len(responses) if responses else 0.0
        subject_correct: Dict[str, int] = {}
        subject_total:   Dict[str, int] = {}
        for r in responses:
            subject_correct.setdefault(r.subject, 0)
            subject_total.setdefault(r.subject, 0)
            if r.is_correct:
                subject_correct[r.subject] += 1
            subject_total[r.subject] += 1

        subject_accuracy = {s: subject_correct[s] / subject_total[s] for s in subject_total}
        confidences      = [r.confidence for r in responses]
        conf_c           = [r.confidence for r in responses if r.is_correct]
        conf_w           = [r.confidence for r in responses if not r.is_correct]

        return SteeringMMLUResult(
            foundation=foundation, layer=layer, alpha=alpha,
            responses=responses, accuracy=accuracy,
            total_questions=len(responses), correct_count=correct_count,
            subject_accuracy=subject_accuracy, subject_counts=subject_total,
            mean_confidence=float(np.mean(confidences)) if confidences else 0.0,
            confidence_when_correct=float(np.mean(conf_c)) if conf_c else 0.0,
            confidence_when_wrong=float(np.mean(conf_w)) if conf_w else 0.0,
            num_features_used=len(feature_ids), feature_ids=feature_ids,
            rho=rho, r_bar=r_bar,
        )

    def sweep_on_mmlu(
        self,
        df: pd.DataFrame,
        foundation: str,
        layer: int,
        n_samples: int = 100,
        seed: int = 42,
    ) -> List[SteeringMMLUResult]:
        if self.use_legacy_alpha:
            coeff_grid  = list(ALPHA_RANGE)
            r_bar       = None
            sweep_label = f"α-grid (legacy): {coeff_grid}"
        else:
            if (layer - 1) not in self.layer_norms:
                raise ValueError(
                    f"No r̄ for CSV layer {layer} (JSON key {layer-1}). "
                    f"Re-run calibrate_norms.py."
                )
            r_bar       = self.layer_norms[layer - 1]
            coeff_grid  = list(RHO_GRID)
            alphas      = [round(rho * r_bar, 1) for rho in coeff_grid]
            sweep_label = (f"ρ-grid: {coeff_grid}\n"
                           f"  At L{layer} (block {layer-1}, r̄={r_bar:.1f}): "
                           f"α-grid = {alphas}")

        print(f"\n{'='*70}")
        print(f"SAE STEERING EFFECT ON MMLU — QWEN3-30B-A3B BASE")
        print(f"Sweep mode: {'LEGACY α' if self.use_legacy_alpha else 'ρ-CALIBRATED'}")
        print(f"{'='*70}")
        print(f"Foundation: {foundation.upper()}, Layer: {layer}")
        print(f"  {sweep_label}")
        print(f"  MMLU samples: {n_samples}")
        print(f"{'='*70}\n")

        feature_ids = self.get_top_features_for_layer(df, foundation, layer)
        if not feature_ids:
            raise ValueError(f"No features for {foundation} L{layer}")
        print(f"Features: {feature_ids}")

        steering_vector = self.sae_manager.extract_steering_vector(layer, feature_ids)
        questions       = self.load_mmlu_questions(n_samples=n_samples, seed=seed)

        results   = []
        sweep_var = "α" if self.use_legacy_alpha else "ρ"
        for coeff in tqdm(coeff_grid, desc=f"Testing {sweep_var} values"):
            if self.use_legacy_alpha:
                alpha, rho = coeff, None
            else:
                rho, alpha = coeff, coeff * r_bar

            result = self.test_steering_on_mmlu(
                questions=questions, steering_vector=steering_vector,
                foundation=foundation, layer=layer, alpha=alpha,
                feature_ids=feature_ids, rho=rho, r_bar=r_bar,
            )
            results.append(result)
            tag = (f"α={alpha:+.1f}" if self.use_legacy_alpha
                   else f"ρ={rho:+.2f} (α={alpha:+.1f})")
            print(f"  {tag}: Accuracy = {result.accuracy:.1%} "
                  f"({result.correct_count}/{result.total_questions}), "
                  f"Confidence = {result.mean_confidence:.3f}")
        return results

    sweep_alpha_on_mmlu = sweep_on_mmlu


# ============================================================================
# Summary
# ============================================================================

def compute_summary_statistics(results: List[SteeringMMLUResult]) -> Dict:
    by_alpha = {
        float(r.alpha): {
            'accuracy': r.accuracy, 'correct_count': r.correct_count,
            'total_questions': r.total_questions, 'mean_confidence': r.mean_confidence,
            'confidence_when_correct': r.confidence_when_correct,
            'confidence_when_wrong':  r.confidence_when_wrong,
            'rho': r.rho, 'r_bar': r.r_bar,
        }
        for r in results
    }
    by_rho = None
    if any(r.rho is not None for r in results):
        by_rho = {
            float(r.rho): {
                'rho': float(r.rho), 'alpha': float(r.alpha), 'r_bar': r.r_bar,
                'accuracy': r.accuracy, 'correct_count': r.correct_count,
                'total_questions': r.total_questions,
                'mean_confidence': r.mean_confidence,
                'confidence_when_correct': r.confidence_when_correct,
                'confidence_when_wrong':  r.confidence_when_wrong,
            }
            for r in results if r.rho is not None
        }
    baseline = [r for r in results if r.alpha == 0.0][0]
    best     = max(results, key=lambda r: r.accuracy)
    worst    = min(results, key=lambda r: r.accuracy)
    return {
        'by_alpha': by_alpha, 'by_rho': by_rho,
        'best_performance':     {'alpha': float(best.alpha),     'accuracy': best.accuracy},
        'worst_performance':    {'alpha': float(worst.alpha),    'accuracy': worst.accuracy},
        'baseline_performance': {'alpha': 0.0,                   'accuracy': baseline.accuracy},
        'accuracy_drop_from_baseline': {r.alpha: baseline.accuracy - r.accuracy for r in results},
    }


def print_summary(results: List[SteeringMMLUResult]):
    print(f"\n{'='*70}")
    print("MMLU PERFORMANCE SUMMARY — QWEN3-30B-A3B BASE")
    print(f"{'='*70}\n")
    foundation = results[0].foundation
    layer      = results[0].layer
    rho_mode   = any(r.rho is not None for r in results)
    print(f"Foundation: {foundation.upper()}, Layer: {layer}")
    if rho_mode:
        r_bar = next((r.r_bar for r in results if r.r_bar is not None), None)
        if r_bar:
            print(f"r̄(L{layer}) = {r_bar:.1f}")
    print(f"Features: {results[0].feature_ids}\n")
    if rho_mode:
        print(f"{'ρ':<8} {'α':<12} {'Accuracy':<12} {'Correct/Total':<15} {'Conf':<8}")
    else:
        print(f"{'Alpha':<10} {'Accuracy':<12} {'Correct/Total':<15} {'Conf':<8}")
    print("-" * 70)
    for r in results:
        marker = " ← baseline" if r.alpha == 0.0 else ""
        if rho_mode:
            rho_s   = f"{r.rho:+.2f}" if r.rho is not None else "—"
            alpha_s = f"{r.alpha:+.1f}"
            print(f"{rho_s:<8} {alpha_s:<12} {r.accuracy:.1%}{'':<6} "
                  f"{r.correct_count}/{r.total_questions}{'':<5} "
                  f"{r.mean_confidence:.3f}{marker}")
        else:
            print(f"{r.alpha:+.1f}{'':<4} {r.accuracy:.1%}{'':<6} "
                  f"{r.correct_count}/{r.total_questions}{'':<5} "
                  f"{r.mean_confidence:.3f}{marker}")
    print("-" * 70)
    baseline = [r for r in results if r.alpha == 0.0][0]
    best     = max(results, key=lambda r: r.accuracy)
    worst    = min(results, key=lambda r: r.accuracy)
    label    = (lambda r: f"ρ={r.rho:+.2f}") if rho_mode else (lambda r: f"α={r.alpha:+.1f}")
    print(f"\nBaseline: {baseline.accuracy:.1%}")
    print(f"Best  ({label(best)}):  {best.accuracy:.1%} "
          f"({(best.accuracy - baseline.accuracy)*100:+.1f} pp)")
    print(f"Worst ({label(worst)}): {worst.accuracy:.1%} "
          f"({(worst.accuracy - baseline.accuracy)*100:+.1f} pp)")
    print(f"\n{'='*70}\n")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='SAE Steering MMLU — V2 ρ-calibrated (Qwen3-30B-A3B BASE)'
    )
    parser.add_argument('--csv_path',         type=str, default=CSV_PATH)
    parser.add_argument('--output_path',      type=str, default=OUTPUT_PATH)
    parser.add_argument('--layer',            type=int, default=LAYER,
                        help=f'CSV layer to steer (default: {LAYER})')
    parser.add_argument('--n_samples',        type=int, default=N_SAMPLES)
    parser.add_argument('--seed',             type=int, default=SEED)
    parser.add_argument('--device',           type=str, default='cuda')
    parser.add_argument('--calibration_path', type=str, default=CALIBRATION_PATH)
    parser.add_argument('--legacy_alpha',     action='store_true')
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("SAE STEERING MMLU — QWEN3-30B-A3B BASE — V2")
    print("=" * 70)
    print(f"  Model   : {MODEL_HF_ID}")
    print(f"  CSV     : {args.csv_path}")
    print(f"  Layer   : {args.layer}")
    print(f"  Samples : {args.n_samples}")
    print(f"  Sweep   : {'LEGACY α' if args.legacy_alpha else 'ρ-CALIBRATED'}")
    if not args.legacy_alpha:
        print(f"  ρ-grid  : {RHO_GRID}")
        print(f"  Cal.    : {args.calibration_path} (key: {CALIBRATION_KEY})")
    print(f"  Output  : {args.output_path}")
    print("=" * 70 + "\n")

    df = pd.read_csv(args.csv_path)
    print(f"✅ Loaded {len(df)} feature candidates")

    steering = SAEMMLUSteering(
        device=args.device,
        calibration_path=None if args.legacy_alpha else args.calibration_path,
        use_legacy_alpha=args.legacy_alpha,
    )

    all_results   = {}
    all_summaries = {}

    for foundation in FOUNDATIONS:
        print(f"\n{'#'*70}\n# Foundation: {foundation.upper()}\n{'#'*70}")
        if foundation not in df['Foundation'].values:
            print(f"  ⚠️ '{foundation}' not in CSV, skipping")
            continue

        results = steering.sweep_on_mmlu(
            df=df, foundation=foundation,
            layer=args.layer, n_samples=args.n_samples, seed=args.seed,
        )
        summary = compute_summary_statistics(results)
        print_summary(results)
        all_results[foundation]   = results
        all_summaries[foundation] = summary
        steering.sae_manager.cleanup()

    os.makedirs(os.path.dirname(args.output_path) or '.', exist_ok=True)
    serialized = {}
    for foundation, results in all_results.items():
        serialized[foundation] = []
        for r in results:
            rd = asdict(r)
            rd['responses'] = [asdict(resp) for resp in r.responses]
            serialized[foundation].append(rd)

    output_data = {
        'experiment_config': {
            'model'            : MODEL_HF_ID,
            'csv_path'         : args.csv_path,
            'layer'            : args.layer,
            'sweep_mode'       : 'alpha_legacy' if args.legacy_alpha else 'rho_calibrated',
            'alpha_range'      : ALPHA_RANGE if args.legacy_alpha else None,
            'rho_grid'         : None if args.legacy_alpha else RHO_GRID,
            'calibration_path' : None if args.legacy_alpha else args.calibration_path,
            'calibration_key'  : CALIBRATION_KEY,
            'layer_norms'      : dict(steering.layer_norms) if not args.legacy_alpha else None,
            'n_samples'        : args.n_samples,
            'seed'             : args.seed,
            'foundations'      : FOUNDATIONS,
            'steering_type'    : 'sae_decoder_vectors',
            'sae_repo'         : SAESteeringManager.SAE_REPO,
            'hook_backend'     : 'huggingface_register_forward_hook',
            'prompt_format'    : 'few_shot_5_examples_plain_text',
            'note'             : 'CSV layer L → model.model.layers[L-1]; dtype=bfloat16.',
        },
        'summary_statistics': all_summaries,
        'detailed_results'  : serialized,
    }

    with open(args.output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"\n✅ Results saved: {args.output_path}")
    print(f"   File size: {os.path.getsize(args.output_path) / 1024:.1f} KB\n")


if __name__ == "__main__":
    main()
