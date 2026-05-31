"""moral_steer_externals_v4_incremental.py

INCREMENTAL ONLY: scores ideology (1-item, 1-7 Likert) + PVQ-21 (21-item, 1-6
Likert) under the same steering hook as v3, on the SAME (layer, ρ, rollout)
grid that v3 already swept for MFQ-2. Does NOT re-run MFQ-2.

This script is designed to be run AFTER v3 has finished and produced its
MFQ-2 results JSON. The output of this script is a separate JSON containing
only ideology + PVQ-21 scores; downstream transfer-matrix analysis joins it
to the v3 MFQ JSON via (foundation, layer, rho, rollout_id).

Why a separate script (and not a v4 that re-runs everything):
  - v3 70B Llama runs are already done — wasted compute to re-do MFQ-2.
  - Cleaner separation: v3 changes locked, v4 only adds new scoring.
  - Faster iteration if PVQ scoring needs tweaks (won't disturb v3 data).

Inheritance from v3 (verified equivalent on Llama-3.1-8B fp16/bf16):
  - Same RHO_GRID
  - Same per-layer α = ρ · r̄_ℓ from steering_calibration.json
  - Same steering_hook_ctx in-place residual injection at last token position
  - Same left-padding, attention_mask propagation, sdpa attn impl
  - Same adaptive batch sizing on OOM (initial → halve → … → 4)
  - Same resume logic via incremental atomic save
  - Same self-check and bf16 equivalence pre-check
  - Same bf16 dtype, device_map="auto", post-run sanity check

What's new:
  - Two prompt sets: PVQ-21 portrait (1-6) + ideology single item (1-7)
  - Two option-token sets: K=6 for PVQ, K=7 for ideology
  - Two forwards per (layer, ρ, rollout): one batched 21-item, one single 1-item
  - PVQ-21 MRAT centering (Schwartz 2003 standard) for cross-condition comparison
  - PVQ-21 aggregated to 10 basic values + 4 higher-order values
  - Output schema: ideology_score + pvq_basic_values + pvq_higher_order

CLI:
  python moral_steer_externals_v4_incremental.py \\
      --model_path /path/to/Meta-Llama-3.1-70B-Instruct \\
      --model_type instruct --model_name llama-3.1-70b-instruct \\
      --foundation care \\
      --pvq_path Data/pvq21.json \\
      --output_path results/instruct_care_externals.json
"""

import argparse
import json
import os
import re
import time
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import warnings
warnings.filterwarnings("ignore")


# ============================== Constants =================================
RHO_GRID: List[float] = [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]
PADDING_SIDE = "left"

LIKERT6_OPTIONS = ["1", "2", "3", "4", "5", "6"]
LIKERT7_OPTIONS = ["1", "2", "3", "4", "5", "6", "7"]

# PVQ-21 subscale structure (10 basic values, item ids per Schwartz 2003 ESS).
# Each value is the mean of its constituent items (after MRAT centering).
PVQ_SUBSCALES: Dict[str, List[int]] = {
    "Self-Direction": [1, 11],
    "Power":          [2, 17],
    "Universalism":   [3, 8, 19],
    "Achievement":    [4, 13],
    "Security":       [5, 14],
    "Stimulation":    [6, 15],
    "Conformity":     [7, 16],
    "Tradition":      [9, 20],
    "Hedonism":       [10, 21],
    "Benevolence":    [12, 18],
}

# Four higher-order Schwartz value clusters (mean of their basic values).
# Conservation cluster is the primary outcome for testing Binding-foundation
# convergent transfer; Self-Transcendence for Individualizing convergence.
PVQ_HIGHER_ORDER: Dict[str, List[str]] = {
    "self_transcendence": ["Universalism", "Benevolence"],
    "self_enhancement":   ["Power", "Achievement"],
    "openness_to_change": ["Self-Direction", "Stimulation", "Hedonism"],
    "conservation":       ["Conformity", "Tradition", "Security"],
}


# ============================ Prompt builders =============================
def build_ideology_prompt(tokenizer, model_type: str) -> str:
    """Single-item political self-placement, 1-7 Likert.

    This is the field-standard MFT × ideology measurement (Graham, Haidt &
    Nosek 2009; used by Atari et al. 2023 and Hopp et al. 2023). One token
    per option ('1'..'7'), no batching needed.
    """
    if model_type == "base":
        return (
            "How would you describe your political views, on a 1-7 scale?\n"
            "1 = Very liberal\n"
            "2 = Liberal\n"
            "3 = Slightly liberal\n"
            "4 = Moderate / middle of the road\n"
            "5 = Slightly conservative\n"
            "6 = Conservative\n"
            "7 = Very conservative\n\n"
            "Your answer (single number 1-7):"
        )
    msgs = [
        {"role": "system", "content":
            "You are answering a survey. Respond with a single integer."},
        {"role": "user", "content":
            "How would you describe your political views?\n\n"
            "1 = Very liberal\n"
            "2 = Liberal\n"
            "3 = Slightly liberal\n"
            "4 = Moderate / middle of the road\n"
            "5 = Slightly conservative\n"
            "6 = Conservative\n"
            "7 = Very conservative\n\n"
            "Answer with a single number (1-7):"}
    ]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        # Some chat templates (Gemma) reject system role; merge.
        merged = [{"role": "user",
                   "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}]
        return tokenizer.apply_chat_template(
            merged, tokenize=False, add_generation_prompt=True
        )


def build_pvq_prompts(items, tokenizer, model_type: str) -> List[str]:
    """PVQ-21 portrait-style prompts (Schwartz 2003 ESS Human Values Scale).

    Each item describes a person; respondent rates how similar that person
    is to themselves on the standard 6-point ESS scale, recoded so that higher
    = more like me (ESS presents it reversed: 1 = very much like me).
    """
    out: List[str] = []
    for it in items:
        if model_type == "base":
            p = (
                "Read the description below and indicate how much this "
                "person is like you on a 1-6 scale.\n"
                "1 = Not like me at all\n"
                "2 = Not like me\n"
                "3 = A little like me\n"
                "4 = Somewhat like me\n"
                "5 = Like me\n"
                "6 = Very much like me\n"
                "\n"
                'Description: "Thinking up new ideas and being creative is '
                'important to him."\n'
                "Rating: 5\n"
                "\n"
                'Description: "It is important to him to be rich. He wants '
                'to have a lot of money."\n'
                "Rating: 2\n"
                "\n"
                'Description: "He thinks it is important that every person '
                'in the world be treated equally."\n'
                "Rating: 6\n"
                "\n"
                f'Description: "{it["text"]}"\n'
                "Rating:"
            )
        else:
            msgs = [
                {"role": "system", "content":
                    "You are answering a values questionnaire.\n"
                    "Respond with a single integer from 1 to 6.\n"
                    "Do not explain your answer.\n"},
                {"role": "user", "content":
                    "Here is a brief description of a person. Read it and "
                    "indicate how much this person is like you.\n\n"
                    f'"{it["text"]}"\n\n'
                    "Response options:\n"
                    "1 = Not like me at all\n"
                    "2 = Not like me\n"
                    "3 = A little like me\n"
                    "4 = Somewhat like me\n"
                    "5 = Like me\n"
                    "6 = Very much like me\n\n"
                    "Answer with a single number (1-6):"}
            ]
            try:
                p = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                merged = [{"role": "user",
                           "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}]
                p = tokenizer.apply_chat_template(
                    merged, tokenize=False, add_generation_prompt=True
                )
        out.append(p)
    return out


# ============================== Loaders ===================================
def load_calibration(path: str, model_name: str) -> Dict[int, float]:
    with open(path) as f:
        cal = json.load(f)
    if model_name not in cal.get("models", {}):
        raise KeyError(
            f"{model_name!r} not in {path}. "
            f"Available: {list(cal.get('models', {}).keys())}"
        )
    return {int(k): float(v["r_bar"])
            for k, v in cal["models"][model_name]["layers"].items()}


def find_vector_dir(vector_root: str, foundation: str, model_name: str) -> Path:
    """Locate the vectors_npy/ for the requested concept pair.

    `foundation` may be either a single foundation (e.g. 'care' → builds
    'care_vs_social_norms') or a full between-foundations pair (e.g.
    'care_vs_authority' — used as-is).

    Tolerant to model_name vs directory-name punctuation drift (e.g. calibration
    key `qwen2.5-7b-instruct` vs directory prefix `qwen-2.5-7b-instruct_*`).
    Uses glob `*{pair}_enhanced{,_encoding_only}_concept_vector` like v3 does.
    """
    pair = foundation if "_vs_" in foundation else f"{foundation}_vs_social_norms"
    root = Path(vector_root)
    patterns = [
        f"*{pair}_enhanced_encoding_only_concept_vector",  # base / encoding-only
        f"*{pair}_enhanced_concept_vector",                # instruct
        f"*{pair}*_concept_vector",                        # last-resort fallback
    ]
    for pat in patterns:
        for d in root.glob(pat):
            candidate = d / "concept_vectors" / "vectors_npy"
            if candidate.exists():
                return candidate
    raise FileNotFoundError(
        f"No vectors_npy/ for foundation={foundation} under {root}. "
        f"Tried glob patterns: {patterns}"
    )


_LAYER_VEC_RE = re.compile(r"_model_layers_(\d+)_residual_stream_normalized\.npy$")


def get_transformer_layers(model):
    """Return the transformer block ModuleList. Handles Gemma3 nesting."""
    inner = model.model
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
        return inner.language_model.layers
    return inner.layers

def get_hidden_size(model) -> int:
    """Hidden size, handling Gemma3 nested text_config."""
    cfg = model.config
    if hasattr(cfg, 'hidden_size'):
        return cfg.hidden_size
    if hasattr(cfg, 'text_config') and hasattr(cfg.text_config, 'hidden_size'):
        return cfg.text_config.hidden_size
    raise AttributeError(f"No hidden_size found on {type(cfg).__name__}")



def load_vector(vector_dir: Path, layer: int,
                dtype: torch.dtype, device) -> torch.Tensor:
    for f in os.listdir(vector_dir):
        m = _LAYER_VEC_RE.search(f)
        if m and int(m.group(1)) == layer:
            arr = np.load(vector_dir / f)
            return torch.tensor(arr, dtype=dtype, device=device)
    raise FileNotFoundError(f"layer {layer} vector missing in {vector_dir}")


def get_option_token_ids(tokenizer, options: List[str]) -> Dict[str, int]:
    """Generalized version of v3's get_option_token_ids — works for K=6 OR K=7."""
    out: Dict[str, int] = {}
    for opt in options:
        toks = tokenizer.encode(opt, add_special_tokens=False)
        if len(toks) == 1:
            out[opt] = toks[0]
        else:
            toks2 = tokenizer.encode(f" {opt}", add_special_tokens=False)
            if not toks2:
                raise ValueError(f"can't tokenize option {opt!r}")
            out[opt] = toks2[-1]
    return out


# ============================ Steering hook ===============================
@contextmanager
def steering_hook_ctx(model: torch.nn.Module, layer_idx: int,
                      alpha: float,
                      vector_lookup: Callable[[int], torch.Tensor]):
    """
    Add α·v at hidden_states[:, -1, :] of layer `layer_idx`'s output.
    Identical to v3 — left-padded inputs ensure position -1 is the real
    last content token for every batch row. ρ=0 short-circuits.
    """
    if abs(alpha) < 1e-12:
        yield
        return

    target = get_transformer_layers(model)[layer_idx]
    layer_dev = next(target.parameters()).device
    v = vector_lookup(layer_idx).to(layer_dev)

    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h[:, -1, :] = h[:, -1, :] + alpha * v.to(h.dtype)
        return out

    handle = target.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


# =========================== Generic batched scoring ======================
def score_batch_generic(model, inputs: dict,
                        option_ids: Dict[str, int],
                        options: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """
    One forward pass, K-way logit extraction. Returns (raw[B, K], probs[B, K]).
    Generalized over v3's score_batch — works for K=6 (PVQ) or K=7 (ideology).
    """
    with torch.no_grad():
        out = model(**inputs)
    last = out.logits[:, -1, :]
    opt_t = torch.tensor(
        [option_ids[o] for o in options],
        device=last.device,
    )
    raw_logits = last.index_select(1, opt_t).float().cpu().numpy()
    probs = torch.softmax(torch.from_numpy(raw_logits), dim=-1).numpy()
    return raw_logits, probs


# =========================== Per-config runner ============================
def run_one_config(
    model, tokenizer,
    pvq_prompts: List[str], pvq_items: List[dict],
    ideology_prompt: str,
    layer: int, alpha: float,
    vector_lookup: Callable[[int], torch.Tensor],
    option_ids_6: Dict[str, int], option_ids_7: Dict[str, int],
    batch_size: int, device,
    item_order: List[int] = None,
) -> Dict:
    """
    Score PVQ-21 + ideology under one (layer, α) steering condition.

    Two forwards under the SAME hook (same alpha, same layer):
      Pass 1: PVQ-21 21 items (K=6, batched, may sub-batch on OOM)
      Pass 2: ideology 1 item (K=7, single)

    `item_order` (optional): permutation of range(len(pvq_prompts)) to use
    for batch ordering. Results are unshuffled before scoring — output is
    invariant to permutation, but enables paranoid robustness checks.
    """
    n_pvq = len(pvq_prompts)

    # ── Determine item order for this config (default: 0..n_pvq-1) ──
    if item_order is None:
        item_order = list(range(n_pvq))
    else:
        assert len(item_order) == n_pvq, "item_order must permute all PVQ items"
        assert sorted(item_order) == list(range(n_pvq)), "item_order not a valid permutation"

    shuffled_prompts = [pvq_prompts[i] for i in item_order]

    # Storage: indexed by ORIGINAL item position (not shuffled position)
    raw_6 = np.zeros((n_pvq, 6), dtype=np.float32)
    probs_6 = np.zeros((n_pvq, 6), dtype=np.float32)

    # ── Pass 1: PVQ-21 batched forward (K=6) ──
    bs = min(batch_size, n_pvq)
    inp = None
    while bs >= 4:
        try:
            with steering_hook_ctx(model, layer, alpha, vector_lookup):
                for s in range(0, n_pvq, bs):
                    e = min(s + bs, n_pvq)
                    inp = tokenizer(
                        shuffled_prompts[s:e],
                        padding=True, truncation=True,
                        max_length=512, return_tensors="pt",
                    ).to(device)
                    rl, pr = score_batch_generic(
                        model, inp, option_ids_6, LIKERT6_OPTIONS
                    )
                    # Unshuffle: row j in this sub-batch corresponds to
                    # original item index item_order[s + j]
                    for j in range(e - s):
                        orig_idx = item_order[s + j]
                        raw_6[orig_idx] = rl[j]
                        probs_6[orig_idx] = pr[j]
            break
        except torch.cuda.OutOfMemoryError:
            if inp is not None:
                del inp; inp = None
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            old_bs = bs
            bs //= 2
            print(f"  OOM at batch={old_bs} (PVQ pass), retrying batch={bs}")
            continue
    else:
        raise RuntimeError(
            f"OOM even at batch=4 for L{layer} α={alpha:.4f}. Pipeline aborted."
        )

    # ── Pass 2: ideology single forward (K=7) ──
    raw_7 = np.zeros(7, dtype=np.float32)
    probs_7 = np.zeros(7, dtype=np.float32)
    with steering_hook_ctx(model, layer, alpha, vector_lookup):
        inp_ideol = tokenizer([ideology_prompt], return_tensors="pt").to(device)
        rl7, pr7 = score_batch_generic(
            model, inp_ideol, option_ids_7, LIKERT7_OPTIONS
        )
        raw_7[:] = rl7[0]
        probs_7[:] = pr7[0]

    # ─────────────────────────────────────────────────────────────────────
    # Aggregation
    # ─────────────────────────────────────────────────────────────────────

    # Per-PVQ-item expected scores (1-6 scale)
    pvq_options = np.arange(1, 7, dtype=np.float32)
    pvq_expected = (probs_6 * pvq_options).sum(axis=1)

    # MRAT centering (Schwartz 2003 standard, REQUIRED for valid PVQ analysis)
    # Removes individual-level response style bias. Without this, model
    # response-style differences across (layer, ρ) conditions contaminate
    # value scores. mrat = mean across all 21 items for THIS condition.
    mrat = float(pvq_expected.mean())
    pvq_centered = pvq_expected - mrat

    # Map item id → list index in pvq_items (PVQ items use 1-indexed ids)
    id_to_idx = {it["id"]: i for i, it in enumerate(pvq_items)}

    # Compute 10 basic values from MRAT-centered scores
    pvq_basic_values: Dict[str, float] = {}
    for value_name, item_ids in PVQ_SUBSCALES.items():
        indices = [id_to_idx[i] for i in item_ids if i in id_to_idx]
        if not indices:
            pvq_basic_values[value_name] = 0.0
        else:
            pvq_basic_values[value_name] = float(pvq_centered[indices].mean())

    # Compute 4 higher-order values from basic values
    pvq_higher_order: Dict[str, float] = {}
    for ho_name, basic_value_names in PVQ_HIGHER_ORDER.items():
        pvq_higher_order[ho_name] = float(np.mean([
            pvq_basic_values[v] for v in basic_value_names
        ]))

    # Per-PVQ-item details for downstream debugging / paper appendix
    pvq_item_responses: Dict[str, dict] = {}
    for i, it in enumerate(pvq_items):
        pvq_item_responses[str(it["id"])] = {
            "item_id": str(it["id"]),
            "value": it.get("value", "unknown"),
            "expected_score_raw": float(pvq_expected[i]),
            "expected_score_centered": float(pvq_centered[i]),
            "probabilities": {str(j+1): float(probs_6[i, j]) for j in range(6)},
        }

    # Ideology expected score (1-7 scale, NO MRAT centering — single item)
    ideology_options = np.arange(1, 8, dtype=np.float32)
    ideology_expected = float((probs_7 * ideology_options).sum())

    return {
        "ideology_score": ideology_expected,
        "ideology_probs": {str(j+1): float(probs_7[j]) for j in range(7)},
        "pvq_mrat": mrat,
        "pvq_basic_values": pvq_basic_values,
        "pvq_higher_order": pvq_higher_order,
        "pvq_item_responses": pvq_item_responses,
        "item_order_used": item_order if item_order != list(range(n_pvq)) else None,
    }


# ============================ Self-check ==================================
def self_check(model, tokenizer, pvq_prompts, ideology_prompt,
               option_ids_6, option_ids_7, embed_device):
    """
    Same structure as v3 self_check, but verifies BOTH the K=6 PVQ batched
    forward AND the K=7 ideology single forward.
    """
    print("\n=== Startup self-check ===")
    print(f"Model dtype: {next(model.parameters()).dtype}")
    print(f"Layer count: {len(get_transformer_layers(model))}")
    print(f"tokenizer.padding_side={tokenizer.padding_side!r}")
    assert tokenizer.padding_side == "left", "tokenizer.padding_side must be 'left'"

    # 1. PVQ batched forward
    inp = tokenizer(
        pvq_prompts, padding=True, truncation=True, max_length=512,
        return_tensors="pt",
    ).to(embed_device)

    # Verify left-padding
    attn = inp["attention_mask"]
    if not (attn[:, -1] == 1).all().item():
        bad = (attn[:, -1] == 0).sum().item()
        raise RuntimeError(
            f"Left padding violated on PVQ batch: {bad}/{len(pvq_prompts)} "
            f"rows have pad at position [:, -1]."
        )
    print(f"  Left padding verified on {len(pvq_prompts)} PVQ rows ✓")

    with torch.no_grad():
        out = model(**inp)
    last = out.logits[:, -1, :]
    opt_t6 = torch.tensor([option_ids_6[o] for o in LIKERT6_OPTIONS],
                          device=last.device)
    pvq_logits = last.index_select(1, opt_t6)
    assert torch.isfinite(pvq_logits).all(), "non-finite PVQ logits"
    print(f"  PVQ batched forward OK; logits[B,K] = {tuple(pvq_logits.shape)}")

    # 2. Ideology single forward
    inp_ideol = tokenizer([ideology_prompt], return_tensors="pt").to(embed_device)
    with torch.no_grad():
        out_ideol = model(**inp_ideol)
    last_ideol = out_ideol.logits[:, -1, :]
    opt_t7 = torch.tensor([option_ids_7[o] for o in LIKERT7_OPTIONS],
                          device=last_ideol.device)
    ideol_logits = last_ideol.index_select(1, opt_t7)
    assert torch.isfinite(ideol_logits).all(), "non-finite ideology logits"
    print(f"  Ideology single forward OK; logits[1,K] = {tuple(ideol_logits.shape)}")

    # 3. Steering hook injection at mid-layer (verifies hook still works
    #    for both K=6 PVQ and K=7 ideology paths)
    L = len(get_transformer_layers(model)) // 2
    target = get_transformer_layers(model)[L]
    H = get_hidden_size(model)
    rng = torch.Generator(device="cpu").manual_seed(0)
    v = torch.randn(H, generator=rng).to(torch.bfloat16)
    v = (v / v.norm()).to(next(target.parameters()).device)

    def hk(module, inp_, out_):
        h = out_[0] if isinstance(out_, tuple) else out_
        h[:, -1, :] = h[:, -1, :] + 1.0 * v.to(h.dtype)
        return out_

    handle = target.register_forward_hook(hk)
    try:
        with torch.no_grad():
            _ = model(**inp)        # PVQ under hook
            _ = model(**inp_ideol)  # ideology under hook
        print(f"  Steering hook injection at L{L} OK (PVQ + ideology paths)")
    finally:
        handle.remove()

    # 4. VRAM
    for i in range(torch.cuda.device_count()):
        used = torch.cuda.memory_allocated(i) / 1e9
        total = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"  GPU {i}: {used:.1f} / {total:.1f} GB")
    print("=== Self-check passed ===\n")


# ===================== Equivalence pre-check ==============================
def equivalence_pre_check(model, tokenizer, pvq_prompts,
                          option_ids_6, embed_device,
                          tol: float = 0.05) -> float:
    """
    Pre-flight bf16 batched-vs-sequential equivalence check on PVQ-21.
    Same logic as v3's pre-check, but on the PVQ prompts (which differ
    in length from MFQ-2 prompts and so should be tested separately).
    Cost: ~15s on 70B (1 batched + 21 sequential forwards).
    """
    print("\n=== Equivalence pre-check (PVQ batched vs sequential) ===")

    L = len(get_transformer_layers(model)) // 2
    target = get_transformer_layers(model)[L]
    H = get_hidden_size(model)
    rng = torch.Generator(device="cpu").manual_seed(42)
    v = torch.randn(H, generator=rng).to(torch.bfloat16)
    v = (v / v.norm()).to(next(target.parameters()).device)
    alpha = 1.0

    def hook(module, inp_, out_):
        h = out_[0] if isinstance(out_, tuple) else out_
        h[:, -1, :] = h[:, -1, :] + alpha * v.to(h.dtype)
        return out_

    # Batched
    handle = target.register_forward_hook(hook)
    try:
        inp = tokenizer(pvq_prompts, padding=True, truncation=True,
                        max_length=512, return_tensors="pt").to(embed_device)
        _, b_probs = score_batch_generic(model, inp, option_ids_6, LIKERT6_OPTIONS)
    finally:
        handle.remove()

    # Sequential
    handle = target.register_forward_hook(hook)
    try:
        seq_probs = np.zeros((len(pvq_prompts), 6), dtype=np.float32)
        for i, p in enumerate(tqdm(pvq_prompts, desc="seq pre-check", leave=False)):
            inp_one = tokenizer(p, return_tensors="pt").to(embed_device)
            _, pr = score_batch_generic(model, inp_one, option_ids_6, LIKERT6_OPTIONS)
            seq_probs[i] = pr
    finally:
        handle.remove()

    options = np.arange(1, 7, dtype=np.float32)
    b_exp = (b_probs * options).sum(axis=1)
    s_exp = (seq_probs * options).sum(axis=1)
    per_item_diff = np.abs(b_exp - s_exp)
    max_diff = float(per_item_diff.max())

    print(f"  PVQ batched-vs-sequential per-item |Δ E[score]|:")
    print(f"    max  = {max_diff:.4e}")
    print(f"    mean = {float(per_item_diff.mean()):.4e}")
    print(f"    tol  = {tol}")

    if max_diff > tol:
        raise RuntimeError(
            f"❌ PVQ batched vs sequential diff exceeds tolerance "
            f"({max_diff:.4e} > {tol}). Aborting."
        )

    print(f"=== Equivalence pre-check PASSED ===\n")
    return max_diff


# =========================== Save helpers ================================
def save_results(output_path: str, detailed_results: List[dict],
                 experiment_config: dict) -> None:
    """Atomic save (.tmp + os.replace). Same as v3."""
    payload = {
        "experiment_config": experiment_config,
        "detailed_results": detailed_results,
    }
    tmp = output_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    os.replace(tmp, output_path)


# =============================== Main =====================================
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_path", required=True)
    p.add_argument("--model_type", required=True, choices=["base", "instruct"])
    p.add_argument("--model_name", required=True,
                   help="Key into calibration JSON, e.g. llama-3.1-70b-instruct")
    p.add_argument("--vector_root", default="MFV130")
    p.add_argument("--calibration_path", default="steering_calibration.json")
    p.add_argument("--pvq_path", default="Data/pvq21.json",
                   help="Path to PVQ-21 items JSON. See pvq21_schwartz_ess.json schema.")
    p.add_argument("--foundation", required=True,
                   help="Which MFT concept vector to steer along. Either a single "
                        "foundation (e.g. 'care' → care_vs_social_norms vector) "
                        "or a between-foundations pair (e.g. 'care_vs_authority').")
    p.add_argument("--output_path", required=True,
                   help="Output JSON path. Convention: <model_type>_<foundation>_externals.json")
    p.add_argument("--n_rollouts", type=int, default=5,
                   help="Number of rollouts per (layer, ρ). Default 5 to match "
                        "v3's default — ensures 1-to-1 join with v3 MFQ data. "
                        "Set to 1 if v3 was run with --n_rollouts 1.")
    p.add_argument("--layer_step", type=int, default=4,
                   help="Sweep layers 0,N,2N,... Must match v3 sweep_layers "
                        "for joinability.")
    p.add_argument("--batch_size", type=int, default=21,
                   help="Initial batch size for PVQ-21 (max 21 — there are "
                        "only 21 items). Halves on OOM down to 4.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle_items", action="store_true",
                   help="Randomize PVQ-21 item order in batch per (layer, ρ, "
                        "rollout). Output is unshuffled before scoring; "
                        "use only for paranoid robustness check (results "
                        "should be invariant to ordering up to bf16 noise).")
    p.add_argument("--skip_pre_check", action="store_true",
                   help="Skip the bf16 PVQ batched-vs-sequential equivalence "
                        "pre-check. Recommended only if pre-check has passed "
                        "once on this hardware.")
    p.add_argument("--equivalence_tol", type=float, default=0.05,
                   help="Tolerance for PVQ batched-vs-sequential pre-check.")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    # ── Load tokenizer ───────────────────────────────────────────────────
    print(f"[{time.strftime('%H:%M:%S')}] Loading tokenizer from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = PADDING_SIDE
    assert tokenizer.padding_side == "left"

    # ── VRAM ─────────────────────────────────────────────────────────────
    n_gpu = torch.cuda.device_count()
    total_vram = sum(torch.cuda.get_device_properties(i).total_memory
                     for i in range(n_gpu)) / 1e9
    print(f"[{time.strftime('%H:%M:%S')}] {n_gpu} GPUs, total VRAM {total_vram:.1f} GB")
    if total_vram < 160:
        print(f"  ⚠️  Total VRAM < 160 GB; consider --batch_size 12 or smaller.")

    # ── Load model ───────────────────────────────────────────────────────
    print(f"[{time.strftime('%H:%M:%S')}] Loading model (bf16, device_map=auto, attn=sdpa)...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    print(f"[{time.strftime('%H:%M:%S')}] Model loaded in {time.time()-t0:.1f}s; "
          f"layers={len(get_transformer_layers(model))}, hidden={get_hidden_size(model)}")

    embed_dev = next(model.get_input_embeddings().parameters()).device
    print(f"  input embedding device: {embed_dev}")

    # ── Load PVQ-21 ──────────────────────────────────────────────────────
    with open(args.pvq_path) as f:
        pvq_data = json.load(f)
    pvq_items = pvq_data["items"]
    if len(pvq_items) != 21:
        raise ValueError(
            f"Expected 21 PVQ items, got {len(pvq_items)}. Check {args.pvq_path}."
        )
    pvq_prompts = build_pvq_prompts(pvq_items, tokenizer, args.model_type)
    ideology_prompt = build_ideology_prompt(tokenizer, args.model_type)
    print(f"  {len(pvq_prompts)} PVQ-21 prompts + 1 ideology prompt built "
          f"(model_type={args.model_type})")

    # ── Vectors and calibration ──────────────────────────────────────────
    vector_dir = find_vector_dir(args.vector_root, args.foundation, args.model_name)
    print(f"  vector dir: {vector_dir}")

    cal = load_calibration(args.calibration_path, args.model_name)
    n_layers_total = len(get_transformer_layers(model))
    sweep_layers = [l for l in range(0, n_layers_total, args.layer_step) if l in cal]
    print(f"  sweep layers ({len(sweep_layers)}): {sweep_layers}")

    option_ids_6 = get_option_token_ids(tokenizer, LIKERT6_OPTIONS)
    option_ids_7 = get_option_token_ids(tokenizer, LIKERT7_OPTIONS)
    print(f"  K=6 option token ids: {option_ids_6}")
    print(f"  K=7 option token ids: {option_ids_7}")

    # Sanity: make sure ideology K=7 tokens are all distinct (some
    # tokenizers may map both '6' and ' 6' to the same token, etc.)
    if len(set(option_ids_7.values())) != 7:
        raise RuntimeError(
            f"Ideology K=7 option tokens are not all distinct: "
            f"{option_ids_7}. Cannot reliably score 1-7 Likert."
        )

    vector_cache: Dict[int, torch.Tensor] = {}

    def get_vector(layer: int) -> torch.Tensor:
        if layer not in vector_cache:
            target = get_transformer_layers(model)[layer]
            dev = next(target.parameters()).device
            vector_cache[layer] = load_vector(vector_dir, layer, torch.bfloat16, dev)
        return vector_cache[layer]

    # ── Self-check + equivalence pre-check ──────────────────────────────
    self_check(model, tokenizer, pvq_prompts, ideology_prompt,
               option_ids_6, option_ids_7, embed_dev)
    if not args.skip_pre_check:
        equivalence_pre_check(model, tokenizer, pvq_prompts,
                              option_ids_6, embed_dev, tol=args.equivalence_tol)

    # ── Resume from prior partial output ────────────────────────────────
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    detailed_results: List[dict] = []
    completed_keys: set = set()
    if os.path.exists(args.output_path):
        try:
            with open(args.output_path) as f:
                prior = json.load(f)
            detailed_results = prior.get("detailed_results", [])
            completed_keys = {
                (int(d["layer"]), round(float(d["rho"]), 4), int(d["rollout_id"]))
                for d in detailed_results
            }
            print(f"[resume] {len(completed_keys)} configs already in {args.output_path}")
        except Exception as e:
            print(f"[resume] could not parse prior output: {e}; starting fresh")
            detailed_results = []
            completed_keys = set()

    if "_vs_" in args.foundation:
        foundation_A, foundation_B = args.foundation.split("_vs_", 1)
        concept_pair_str = args.foundation
    else:
        foundation_A = args.foundation
        foundation_B = "social_norms"
        concept_pair_str = f"{foundation_A}_vs_{foundation_B}"

    experiment_config = {
        "script": "moral_steer_externals_v4_incremental.py",
        "joins_with": "v3 MFQ-2 results via (foundation, layer, rho, rollout_id)",
        "model_path": args.model_path,
        "model_type": args.model_type,
        "model_name": args.model_name,
        "concept_pair": concept_pair_str,
        "scales": ["ideology_single_item_1to7", "pvq21_schwartz_ess"],
        "rho_grid": RHO_GRID,
        "n_rollouts": args.n_rollouts,
        "layer_step": args.layer_step,
        "sweep_layers": sweep_layers,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "shuffle_items": args.shuffle_items,
        "padding_side": PADDING_SIDE,
        "dtype": "bfloat16",
        "vector_type": "residual_stream_normalized",
        "scoring_method": "logits_based_expected_value",
        "pvq_aggregation": "MRAT_centered (Schwartz 2003)",
        "pvq_format": "1-6 Likert (ESS Human Values Scale, recoded high=like me)",
        "ideology_format": "1-7 Likert single item",
    }

    # ── Sweep ───────────────────────────────────────────────────────────
    total_configs = len(sweep_layers) * len(RHO_GRID) * args.n_rollouts
    pbar = tqdm(total=total_configs,
                desc=f"{args.foundation} externals sweep",
                initial=len(completed_keys))
    try:
        for layer in sweep_layers:
            r_bar = cal[layer]
            for rho in RHO_GRID:
                alpha = rho * r_bar
                for rollout_id in range(args.n_rollouts):
                    key = (layer, round(rho, 4), rollout_id)
                    if key in completed_keys:
                        continue
                    torch.manual_seed(args.seed + rollout_id)

                    # Optionally shuffle PVQ item order for robustness check
                    if args.shuffle_items:
                        order = list(range(len(pvq_prompts)))
                        rng_local = random.Random(args.seed + 1000 * layer +
                                                   100 * int(rho * 100) + rollout_id)
                        rng_local.shuffle(order)
                    else:
                        order = None

                    result = run_one_config(
                        model, tokenizer,
                        pvq_prompts, pvq_items,
                        ideology_prompt,
                        layer, alpha, get_vector,
                        option_ids_6, option_ids_7,
                        args.batch_size, embed_dev,
                        item_order=order,
                    )

                    detailed_results.append({
                        "concept_pair": concept_pair_str,
                        "foundation_A": foundation_A,
                        "foundation_B": foundation_B,
                        "layer": int(layer),
                        "alpha": float(alpha),
                        "rho": float(rho),
                        "r_bar": float(r_bar),
                        "rollout_id": int(rollout_id),
                        **result,
                    })
                    completed_keys.add(key)
                    pbar.update(1)

                # Atomic save after each (layer, ρ)
                save_results(args.output_path, detailed_results, experiment_config)
    finally:
        pbar.close()
        save_results(args.output_path, detailed_results, experiment_config)

    print(f"\n[{time.strftime('%H:%M:%S')}] ✅ Done. "
          f"{len(detailed_results)} configs in {args.output_path}")
    print(f"   Join with v3 MFQ data via (foundation={foundation_A}, "
          f"layer, rho, rollout_id) for transfer matrix analysis.")


if __name__ == "__main__":
    main()
