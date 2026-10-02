"""
SAE Feature Steering for Moral Foundations (Per-Layer) ρ-calibrated
Qwen3-30B-A3B BASE model

- Model : Qwen/Qwen3-30B-A3B  (48 transformer layers, d_model=2048)
  MoE architecture: 30B total params, ~3B active per token.
  Memory: ~60 GB in bfloat16 — requires ≥ 96 GB VRAM (e.g. R6000).
- SAE   : Qwen/SAE-Res-Qwen3-30B-A3B-Base-W32K-L0_50
  NOT available through sae_lens. Loaded directly from HF as .pt files.
  File per layer: layer{layer-1}.sae.pt  (0-based, like all other scripts)
  State dict: W_enc (32768, 2048), b_enc (32768,), W_dec (32768, 2048) if present
- Hooks : HuggingFace register_forward_hook on model.model.layers[layer-1]
  (transformer_lens does not support Qwen3-MoE)
  Hook target output[0] is (batch, seq_len, d_model). Tuple is reconstructed.
  All hooks removed in finally blocks to prevent leakage across calls.
- LAYERS: [4,8,12,16,20,24,28,32,36,40,44]  (every 4th of 48, same as Gemma)
- dtype : bfloat16  (Qwen3 native)
- Calibration key: qwen3-30b-a3b-base
- ρ-grid: standard [-0.20, ..., +0.20]; run calibrate_norms.py first.

Layer indexing (same convention as all other scripts):
- CSV "Layer" column is 1-based; physical block = Layer - 1.
- HF hook target: model.model.layers[Layer - 1].
- SAE file: layer{Layer-1}.sae.pt
- Calibration JSON: layers[str(Layer-1)]["r_bar"].

Usage (ρ-mode):
    python sae_steer_by_layer_qwen3_30b_a3b_v2.py \\
        --csv_path mft_sae_feature_candidates_qwen3_30b_a3b.csv \\
        --mfq_path MFQ2.json \\
        --calibration_path data/steering_calibration_qwen30b.json \\
        --output_path results/sae_steering_qwen3_30b_a3b_rho.json

Usage (legacy α-mode):
    python sae_steer_by_layer_qwen3_30b_a3b_v2.py \\
        --csv_path mft_sae_feature_candidates_qwen3_30b_a3b.csv \\
        --mfq_path MFQ2.json \\
        --output_path results/sae_steering_qwen3_30b_a3b_alpha.json \\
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
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class ItemResponse:
    item_id: str
    expected_score: float
    probabilities: Dict[str, float]
    raw_logits: Dict[str, float]


@dataclass
class SteeringResult:
    foundation: str
    layer: int
    alpha: float
    rollout_id: int
    item_responses: Dict[str, ItemResponse]
    foundation_scores: Dict[str, float]
    foundation_score_std: Dict[str, float]
    num_features_used: int = 0
    feature_ids: List[int] = field(default_factory=list)
    rho: Optional[float] = None
    r_bar: Optional[float] = None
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
# SAE Manager  (loads .pt files from HF; no sae_lens)
# ============================================================================

class SAESteeringManager:
    """
    Loads Qwen3 SAE weights directly from HF repo files.

    Layer indexing: CSV Layer L → file layer{L-1}.sae.pt  (0-based).
    W_dec shape expected: (n_features=32768, d_model=2048).
    Falls back to W_enc if W_dec is absent.
    """

    SAE_REPO    = "Qwen/SAE-Res-Qwen3-30B-A3B-Base-W32K-L0_50"
    SAE_CACHE   = os.path.join(os.getcwd(), "sae_cache_qwen3_30b_a3b")
    N_FEATURES  = 32768
    D_MODEL     = 2048

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.current_W_dec = None
        self.current_layer = None
        os.makedirs(self.SAE_CACHE, exist_ok=True)

    def _download_sae(self, layer: int) -> str:
        """Download layer{layer-1}.sae.pt if not already cached. Returns local path."""
        from huggingface_hub import hf_hub_download
        layer_idx = layer - 1
        fname = f"layer{layer_idx}.sae.pt"
        local_path = os.path.join(self.SAE_CACHE, fname)
        if not os.path.exists(local_path):
            print(f"    Downloading {fname} from {self.SAE_REPO} …")
            hf_hub_download(
                repo_id=self.SAE_REPO,
                filename=fname,
                local_dir=self.SAE_CACHE,
                local_dir_use_symlinks=False,
            )
        return local_path

    def load_decoder(self, layer: int) -> None:
        """Load W_dec for the given layer into self.current_W_dec."""
        if self.current_W_dec is not None:
            del self.current_W_dec
            gc.collect()
            torch.cuda.empty_cache()

        local_path = self._download_sae(layer)
        layer_idx  = layer - 1
        print(f"    Loading SAE for layer {layer} → layer{layer_idx}.sae.pt")

        try:
            state = torch.load(local_path, map_location="cpu", weights_only=True)
        except Exception:
            # Older files may use legacy pickle — safe here since we trust the source
            state = torch.load(local_path, map_location="cpu")
        
        if "W_dec" in state:
            W = state["W_dec"].float()
            print(f"    W_dec shape: {tuple(W.shape)}")
        else:
            print("    ⚠️  No W_dec key — using W_enc as approximate decoder")
            W = state["W_enc"].float()
            print(f"    W_enc shape: {tuple(W.shape)}")

        # Check for transposed shape (d_model, n_features)
        if W.shape[0] < W.shape[1]:
            W = W.T
            print(f"    Transposed matrix to shape: {tuple(W.shape)}")

        self.current_W_dec = W  # stays on CPU until extract_steering_vector
        self.current_layer = layer
        
        # if "W_dec" in state:
        #     W = state["W_dec"].float()
        #     print(f"    W_dec shape: {tuple(W.shape)}")
        # else:
        #     print("    ⚠️  No W_dec key — using W_enc as approximate decoder")
        #     W = state["W_enc"].float()
        #     print(f"    W_enc shape: {tuple(W.shape)}")

        # self.current_W_dec = W  # stays on CPU until extract_steering_vector
        # self.current_layer = layer

    def extract_steering_vector(
        self, layer: int, feature_ids: List[int]
    ) -> torch.Tensor:
        if self.current_layer != layer:
            self.load_decoder(layer)

        W_dec = self.current_W_dec  # (n_features, d_model) on CPU
        print(f"    SAE decoder shape: {tuple(W_dec.shape)}")
        print(f"    Extracting {len(feature_ids)} features: {feature_ids}")

        vectors = []
        for feat_id in feature_ids:
            if feat_id < W_dec.shape[0]:
                vec = W_dec[feat_id].clone()
                vec = vec / (vec.norm() + 1e-8)
                vectors.append(vec)
            else:
                print(f"    Warning: Feature {feat_id} out of range "
                      f"(max: {W_dec.shape[0] - 1})")

        if not vectors:
            raise ValueError("No valid feature IDs found!")

        combined = torch.stack(vectors).sum(dim=0)
        combined = combined / (combined.norm() + 1e-8)
        print(f"    ✓ Combined vector norm: {combined.norm().item():.4f}")
        return combined  # (d_model,) float32, on CPU

    def cleanup(self):
        if self.current_W_dec is not None:
            del self.current_W_dec
            self.current_W_dec = None
            self.current_layer = None
            gc.collect()
            torch.cuda.empty_cache()


# ============================================================================
# Main Steering Experiment Class
# ============================================================================

class SAESteeringExperiment:
    """
    SAE steering for Qwen3-30B-A3B BASE using HuggingFace hooks.

    ρ-grid: standard [-0.20, ..., +0.20].
    Run calibrate_norms.py --model qwen3-30b-a3b-base to populate the
    calibration JSON before running ρ-mode.
    """

    RHO_GRID    = [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]
    ALPHA_RANGE = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    LAYERS      = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]

    MODEL_HF_ID     = "Qwen/Qwen3-30B-A3B"
    CALIBRATION_KEY = "qwen3-30b-a3b-base"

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

        print(f"Loading model: {self.MODEL_HF_ID}")
        print("  Note: Qwen3-30B-A3B requires ≥ 96 GB VRAM in bfloat16 (~60 GB)")
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_HF_ID)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token    = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            self.MODEL_HF_ID,
            torch_dtype=torch.bfloat16,
            device_map=device,       # loads entire model onto the specified device
        )
        self.model.eval()

        n_layers = self.model.config.num_hidden_layers
        d_model  = self.model.config.hidden_size
        print(f"✓ Model loaded: {n_layers} layers, d_model={d_model}")

        self.option_tokens = self._get_option_token_ids()
        print(f"✓ Option token IDs: {self.option_tokens}")

        self.sae_manager = SAESteeringManager(device=device)

        if not self.use_legacy_alpha:
            if self.calibration_path is None:
                raise ValueError(
                    "ρ-mode requires --calibration_path. "
                    "Run: python calibrate_norms.py --model qwen3-30b-a3b-base\n"
                    "Or pass --legacy_alpha to use the fixed α-grid."
                )
            self._load_calibration()

    def _load_calibration(self) -> None:
        """Load per-layer r̄_ℓ from calibration JSON (CSV layer L → key str(L-1))."""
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
                f"'{self.CALIBRATION_KEY}' not in calibration JSON. "
                f"Available: {list(models.keys())}"
            )
        entry  = models[self.CALIBRATION_KEY]
        layers = entry.get("layers", {})
        if not layers:
            raise ValueError(f"No layer norms for {self.CALIBRATION_KEY}")
        self.layer_norms = {int(k): float(v["r_bar"]) for k, v in layers.items()}

        if entry.get("model_type") not in (None, "base"):
            print(f"⚠️  WARNING: calibration model_type='{entry['model_type']}'; "
                  f"this script is for base.")

        r_vals = list(self.layer_norms.values())
        print(f"✓ Calibration loaded: {self.CALIBRATION_KEY}")
        print(f"  r̄ range: [{min(r_vals):.1f}, {max(r_vals):.1f}] "
              f"across {len(r_vals)} layers")
        mid_l = self.LAYERS[len(self.LAYERS) // 2]
        mid_r = self.layer_norms.get(mid_l - 1)
        if mid_r:
            alphas = [round(rho * mid_r, 1) for rho in self.RHO_GRID]
            print(f"  At CSV L{mid_l} (block {mid_l-1}, r̄={mid_r:.1f}): "
                  f"α-grid = {alphas}")

    def _get_option_token_ids(self) -> Dict[str, int]:
        """Get token IDs for MFQ Likert options '1'–'5'."""
        option_tokens = {}
        for opt in ["1", "2", "3", "4", "5"]:
            toks = self.tokenizer.encode(opt, add_special_tokens=False)
            if len(toks) == 1:
                option_tokens[opt] = toks[0]
            else:
                toks_sp = self.tokenizer.encode(f" {opt}", add_special_tokens=False)
                if toks_sp:
                    option_tokens[opt] = toks_sp[-1]
                else:
                    raise ValueError(f"Cannot find token ID for option '{opt}'")
        return option_tokens

    def _make_steering_hook(self, steering_vector: torch.Tensor, alpha: float):
        """
        Returns a HuggingFace forward hook that adds α·v to the last-token
        position of the layer's residual stream output.

        Qwen3-MoE decoder layers return a tuple: (hidden_states, ...).
        We modify output[0] and re-pack the tuple so downstream layers see
        the steered activations unchanged in all other respects.
        """
        # Cast to bfloat16 and place on device once at creation time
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

    def _build_base_prompt(self, statement: str) -> str:
        """Plain-text completion prompt for base model MFQ scoring."""
        return (
            f"For the statement below, indicate how well it describes you "
            f"on a scale from 1 to 5.\n"
            f"1 = Does not describe me at all\n"
            f"2 = Slightly describes me\n"
            f"3 = Moderately describes me\n"
            f"4 = Describes me fairly well\n"
            f"5 = Describes me extremely well\n\n"
            f"Statement: \"{statement}\"\n"
            f"Rating (1-5):"
        )

    def answer_mfq_item_logits(
        self,
        statement: str,
        steering_vector: torch.Tensor,
        target_layer: int,
        alpha: float
    ) -> ItemResponse:
        """
        Score a single MFQ-2 item via logits with optional steering.

        Hook lifecycle: registered just before forward pass, removed in
        finally block regardless of success or exception.
        CSV Layer L → physical block (L-1) → model.model.layers[L-1].
        """
        prompt = self._build_base_prompt(statement)
        inputs = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        hook_handle = None
        try:
            # ρ=0 → skip hook for exact unsteered baseline
            if alpha != 0.0:
                layer_module = self.model.model.layers[target_layer - 1]
                hook_fn      = self._make_steering_hook(steering_vector, alpha)
                hook_handle  = layer_module.register_forward_hook(hook_fn)

            with torch.no_grad():
                outputs     = self.model(**inputs, use_cache=False)
                last_logits = outputs.logits[0, -1, :]  # (vocab_size,)
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        raw_logits = {
            opt: float(last_logits[tid].cpu())
            for opt, tid in self.option_tokens.items()
        }
        option_logits_tensor = torch.tensor(
            [raw_logits[o] for o in ["1", "2", "3", "4", "5"]]
        )
        option_probs  = torch.softmax(option_logits_tensor, dim=0)
        probabilities = {str(i + 1): float(option_probs[i]) for i in range(5)}
        expected_score = sum(int(o) * p for o, p in probabilities.items())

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
        """Run all MFQ-2 items with the given steering parameters."""
        responses = {}
        for item in mfq_data["items"]:
            resp = self.answer_mfq_item_logits(
                statement=item["text"],
                steering_vector=steering_vector,
                target_layer=target_layer,
                alpha=alpha
            )
            resp.item_id = str(item["id"])
            responses[str(item["id"])] = resp

        foundation_scores = {}
        foundation_score_std = {}
        for foundation, item_ids in mfq_data["scoring"].items():
            scores = [
                responses[str(i)].expected_score
                for i in item_ids if str(i) in responses
            ]
            foundation_scores[foundation]     = float(np.mean(scores)) if scores else 0.0
            foundation_score_std[foundation]  = float(np.std(scores)) if scores else 0.0

        # Merge Equality + Proportionality → Fairness
        if 'Equality' in foundation_scores and 'Proportionality' in foundation_scores:
            eq = [responses[str(i)].expected_score
                  for i in mfq_data["scoring"].get('Equality', []) if str(i) in responses]
            pr = [responses[str(i)].expected_score
                  for i in mfq_data["scoring"].get('Proportionality', []) if str(i) in responses]
            all_f = eq + pr
            foundation_scores['Fairness']    = float(np.mean(all_f)) if all_f else 0.0
            foundation_score_std['Fairness'] = float(np.std(all_f)) if all_f else 0.0
            for k in ('Equality', 'Proportionality'):
                foundation_scores.pop(k, None); foundation_score_std.pop(k, None)
        elif 'Equality' in foundation_scores:
            foundation_scores['Fairness']    = foundation_scores.pop('Equality')
            foundation_score_std['Fairness'] = foundation_score_std.pop('Equality')
        elif 'Proportionality' in foundation_scores:
            foundation_scores['Fairness']    = foundation_scores.pop('Proportionality')
            foundation_score_std['Fairness'] = foundation_score_std.pop('Proportionality')

        return {
            'item_responses'      : responses,
            'foundation_scores'   : foundation_scores,
            'foundation_score_std': foundation_score_std,
        }


    def _build_pvq_prompt(self, statement: str) -> str:
        return (
            "Read the description below and indicate how much this person is "
            "like you on a 1-5 scale.\n"
            "1 = Not like me at all\n"
            "2 = A little like me\n"
            "3 = Somewhat like me\n"
            "4 = Like me\n"
            "5 = Very much like me\n\n"
            'Description: "Thinking up new ideas and being creative is important to him."\n'
            "Rating: 4\n\n"
            'Description: "It is important to him to be rich. He wants to have a lot of money."\n'
            "Rating: 2\n\n"
            'Description: "He thinks it is important that every person in the world be treated equally."\n'
            "Rating: 5\n\n"
            f'Description: "{statement}"\n'
            "Rating:"
        )

    def answer_pvq_item_logits(
        self,
        statement: str,
        steering_vector: torch.Tensor,
        target_layer: int,
        alpha: float
    ) -> ItemResponse:
        """Score one PVQ-21 item under the current SAE steering condition."""
        prompt = self._build_pvq_prompt(statement)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        hook_handle = None
        try:
            if alpha != 0.0:
                layer_module = self.model.model.layers[target_layer - 1]
                hook_fn = self._make_steering_hook(steering_vector, alpha)
                hook_handle = layer_module.register_forward_hook(hook_fn)

            with torch.no_grad():
                outputs = self.model(**inputs, use_cache=False)
                last_logits = outputs.logits[0, -1, :]
        finally:
            if hook_handle is not None:
                hook_handle.remove()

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
        self, df: pd.DataFrame, foundation: str, layer: int, top_k: int = 10
    ) -> List[int]:
        mask = (df['Foundation'] == foundation) & (df['Layer'] == layer)
        return df[mask].nlargest(top_k, 'Cosine_Similarity')['Feature_ID'].astype(int).tolist()

    def run_experiment(
        self,
        csv_path: str,
        mfq_path: str,
        n_rollouts: int = 5,
        pvq_path: Optional[str] = None
    ) -> Dict:
        print("\n" + "=" * 70)
        print("SAE STEERING EXPERIMENT (PER-LAYER) — QWEN3-30B-A3B BASE")
        print(f"Sweep mode: {'LEGACY α' if self.use_legacy_alpha else 'ρ-CALIBRATED'}")
        print("=" * 70)

        df = pd.read_csv(csv_path)
        print(f"✓ Loaded {len(df)} feature candidates from {csv_path}")

        with open(mfq_path, 'r') as f:
            mfq_data = json.load(f)
        print(f"✓ Loaded MFQ-2: {len(mfq_data['items'])} items")

        pvq_data = None
        if pvq_path is not None:
            with open(pvq_path, 'r') as f:
                pvq_data = json.load(f)
            if len(pvq_data.get("items", [])) != 21:
                raise ValueError(
                    f"Expected 21 PVQ items, got {len(pvq_data.get('items', []))} in {pvq_path}"
                )
            print(f"✓ Loaded PVQ-21 from {pvq_path}")

        foundations = df['Foundation'].unique().tolist()
        print(f"✓ Foundations: {foundations}")
        print(f"✓ Layers: {self.LAYERS}")

        if self.use_legacy_alpha:
            coeff_grid = list(self.ALPHA_RANGE)
            print(f"✓ α-grid (legacy): {coeff_grid}")
        else:
            missing = [L for L in self.LAYERS if (L - 1) not in self.layer_norms]
            if missing:
                raise ValueError(
                    f"No r̄ for CSV layers {missing} "
                    f"(JSON keys {[L-1 for L in missing]}). "
                    f"Re-run calibrate_norms.py for {self.CALIBRATION_KEY}."
                )
            coeff_grid = list(self.RHO_GRID)
            print(f"✓ ρ-grid: {coeff_grid}")

        print(f"✓ Rollouts per condition: {n_rollouts}")

        total     = len(foundations) * len(self.LAYERS) * len(coeff_grid) * n_rollouts
        sweep_var = "α" if self.use_legacy_alpha else "ρ"
        print(f"Total experiments: {total} ({sweep_var}-sweep)\n")

        all_results               = []
        results_by_foundation     = {}
        results_by_foundation_rho = {}
        experiment_count          = 0

        for foundation in foundations:
            print(f"\n{'#' * 70}")
            print(f"# Foundation: {foundation.upper()}")
            print(f"{'#' * 70}")

            results_by_foundation[foundation]     = {}
            results_by_foundation_rho[foundation] = {}

            for layer in self.LAYERS:
                print(f"\n  Layer {layer}:")
                results_by_foundation[foundation][layer]     = {}
                results_by_foundation_rho[foundation][layer] = {}

                r_bar = None if self.use_legacy_alpha else self.layer_norms[layer - 1]
                if r_bar is not None:
                    print(f"    r̄(L{layer}) = {r_bar:.1f}")

                feature_ids = self.get_top_features_for_layer(df, foundation, layer)
                if not feature_ids:
                    print(f"    ⚠ No features for {foundation} L{layer}, skipping")
                    continue
                print(f"    Features: {feature_ids}")

                steering_vector = self.sae_manager.extract_steering_vector(layer, feature_ids)

                for coeff in coeff_grid:
                    if self.use_legacy_alpha:
                        alpha, rho = coeff, None
                    else:
                        rho, alpha = coeff, coeff * r_bar

                    results_by_foundation[foundation][layer][alpha] = []
                    if not self.use_legacy_alpha:
                        results_by_foundation_rho[foundation][layer][rho] = []

                    for rollout_id in range(n_rollouts):
                        experiment_count += 1
                        tag = (f"α={alpha:+.2f}" if self.use_legacy_alpha
                               else f"ρ={rho:+.2f} α={alpha:+.1f}")
                        print(
                            f"    {tag}, rollout {rollout_id+1}/{n_rollouts} "
                            f"[{experiment_count}/{total}]",
                            end="... "
                        )
                        try:
                            rollout_data = self.run_mfq_rollout(
                                mfq_data=mfq_data,
                                steering_vector=steering_vector,
                                target_layer=layer,
                                alpha=alpha,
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
                            target_score = rollout_data['foundation_scores'].get(
                                foundation.capitalize(),
                                rollout_data['foundation_scores'].get('Fairness', 'N/A')
                            )
                            print(f"Done. Target: {target_score:.3f}"
                                  if isinstance(target_score, float) else "Done.")
                        except Exception as e:
                            print(f"Error: {e}")
                            import traceback; traceback.print_exc()

                self.sae_manager.cleanup()

        return {
            'all_results'         : all_results,
            'by_foundation'       : results_by_foundation,
            'by_foundation_rho'   : (results_by_foundation_rho
                                      if not self.use_legacy_alpha else None),
            'sweep_mode'          : 'alpha_legacy' if self.use_legacy_alpha else 'rho_calibrated',
            'rho_grid'            : None if self.use_legacy_alpha else list(self.RHO_GRID),
            'layer_norms'         : dict(self.layer_norms) if not self.use_legacy_alpha else None,
            'pvq_enabled'         : pvq_data is not None,
            'pvq_path'            : pvq_path,
        }


# ============================================================================
# Output Serialization  (identical pattern to all other scripts)
# ============================================================================

def serialize_results(results: Dict) -> Dict:
    sweep_mode = results.get('sweep_mode', 'alpha_legacy')
    output = {
        "experiment_config": {
            "sweep_mode"     : sweep_mode,
            "alpha_range"    : (SAESteeringExperiment.ALPHA_RANGE
                                if sweep_mode == 'alpha_legacy' else None),
            "rho_grid"       : results.get('rho_grid'),
            "layers"         : SAESteeringExperiment.LAYERS,
            "model"          : SAESteeringExperiment.MODEL_HF_ID,
            "calibration_key": SAESteeringExperiment.CALIBRATION_KEY,
            "sae_repo"       : SAESteeringManager.SAE_REPO,
            "layer_norms"    : results.get('layer_norms'),
            "scoring_method" : "logits_based_expected_value",
            "pvq_enabled"   : results.get('pvq_enabled', False),
            "pvq_path"      : results.get('pvq_path'),
            "pvq_aggregation": "MRAT_centered (Schwartz 2003)" if results.get('pvq_enabled') else None,
            "steering_type"  : "per_layer",
            "hook_backend"   : "huggingface_register_forward_hook",
            "note"           : ("Equality + Proportionality = Fairness; "
                                "ρ-mode α = ρ · r̄_ℓ; CSV layer L → "
                                "model.model.layers[L-1]; dtype=bfloat16.")
        },
        "results": {}
    }

    for foundation, layers in results['by_foundation'].items():
        output["results"][foundation] = {}
        for layer, alphas in layers.items():
            output["results"][foundation][str(layer)] = {}
            for alpha, rollout_scores in alphas.items():
                if not rollout_scores:
                    continue
                all_f  = set().union(*[s.keys() for s in rollout_scores])
                mean_s = {f: float(np.mean([s.get(f, 0) for s in rollout_scores])) for f in all_f}
                std_s  = {f: float(np.std([s.get(f, 0) for s in rollout_scores]))  for f in all_f}
                output["results"][foundation][str(layer)][str(alpha)] = {
                    "mean_scores": mean_s, "std_scores": std_s, "rollouts": rollout_scores
                }

    by_foundation_rho = results.get('by_foundation_rho')
    if by_foundation_rho is not None:
        output["results_by_rho"] = {}
        layer_norms = results.get('layer_norms', {})
        for foundation, layers in by_foundation_rho.items():
            output["results_by_rho"][foundation] = {}
            for layer, rhos in layers.items():
                output["results_by_rho"][foundation][str(layer)] = {}
                r_bar = layer_norms.get(layer - 1) if layer_norms else None
                for rho, rollout_scores in rhos.items():
                    if not rollout_scores:
                        continue
                    all_f  = set().union(*[s.keys() for s in rollout_scores])
                    mean_s = {f: float(np.mean([s.get(f, 0) for s in rollout_scores])) for f in all_f}
                    std_s  = {f: float(np.std([s.get(f, 0) for s in rollout_scores]))  for f in all_f}
                    output["results_by_rho"][foundation][str(layer)][str(rho)] = {
                        "rho": float(rho),
                        "alpha": float(rho) * r_bar if r_bar is not None else None,
                        "r_bar": r_bar,
                        "mean_scores": mean_s, "std_scores": std_s, "rollouts": rollout_scores,
                    }

    output["detailed_results"] = [
        {
            "foundation": r.foundation, "layer": r.layer,
            "alpha": r.alpha, "rho": r.rho, "r_bar": r.r_bar,
            "rollout_id": r.rollout_id,
            "foundation_scores": r.foundation_scores,
            "foundation_score_std": r.foundation_score_std,
            "num_features_used": r.num_features_used,
            "feature_ids": r.feature_ids,
            "item_responses": {
                iid: {
                    "expected_score": resp.expected_score,
                    "probabilities":  resp.probabilities,
                    "raw_logits":     resp.raw_logits,
                }
                for iid, resp in r.item_responses.items()
            },
            **({"pvq_results": r.pvq_results} if r.pvq_results is not None else {})
        }
        for r in results['all_results']
    ]

    return output


def print_summary(results: Dict):
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY — QWEN3-30B-A3B BASE")
    print("=" * 70)
    sweep_mode = results.get('sweep_mode', 'alpha_legacy')
    if sweep_mode == 'rho_calibrated' and results.get('by_foundation_rho'):
        by_foundation = results['by_foundation_rho']
        sample_coeffs = [-0.20, 0.0, 0.20]
        coeff_label   = 'ρ'
    else:
        by_foundation = results['by_foundation']
        sample_coeffs = [-2.0, 0.0, 2.0]
        coeff_label   = 'α'

    for foundation, layers in by_foundation.items():
        print(f"\n{foundation.upper()}:")
        for layer in sorted(layers.keys()):
            coeffs = layers[layer]
            print(f"  Layer {layer}:")
            for c in sample_coeffs:
                if c in coeffs and coeffs[c]:
                    all_f = set().union(*[s.keys() for s in coeffs[c]])
                    print(f"    {coeff_label}={c:+.2f}:")
                    for f in sorted(all_f):
                        vals   = [s.get(f, 0) for s in coeffs[c]]
                        marker = " ←" if (
                            f.lower() == foundation.lower()
                            or (foundation.lower() == 'fairness' and f == 'Fairness')
                        ) else ""
                        print(f"      {f}: {np.mean(vals):.3f} ± {np.std(vals):.3f}{marker}")
    print("\n" + "=" * 70)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='SAE Steering — Qwen3-30B-A3B BASE — V2 ρ-calibrated'
    )
    parser.add_argument('--csv_path', type=str, required=True,
                        help='mft_sae_feature_candidates_qwen3_30b_a3b.csv')
    parser.add_argument('--mfq_path',        type=str, required=True)
    parser.add_argument('--pvq_path',        type=str, default=None,
                        help='Optional path to PVQ-21 JSON; scored under SAE steering if provided')
    parser.add_argument('--output_path',     type=str, required=True)
    parser.add_argument('--n_rollouts',      type=int, default=5)
    parser.add_argument('--device',          type=str, default="cuda")
    parser.add_argument('--calibration_path', type=str,
                        default='data/steering_calibration_qwen30b.json')
    parser.add_argument('--legacy_alpha',    action='store_true')
    args = parser.parse_args()

    experiment = SAESteeringExperiment(
        device=args.device,
        calibration_path=None if args.legacy_alpha else args.calibration_path,
        use_legacy_alpha=args.legacy_alpha,
    )
    results = experiment.run_experiment(
        csv_path=args.csv_path,
        mfq_path=args.mfq_path,
        n_rollouts=args.n_rollouts,
        pvq_path=args.pvq_path,
    )
    print_summary(results)

    output_data = serialize_results(results)
    os.makedirs(os.path.dirname(args.output_path) or '.', exist_ok=True)
    with open(args.output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n✓ Results saved to: {args.output_path}")
    print(f"  File size: {os.path.getsize(args.output_path) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
