"""
Calibrate residual stream L2 norms (r̄_ℓ) per (model, layer).

Used to convert principled relative perturbation ratio ρ into model-specific
steering coefficients α via:
    α = ρ * r̄_ℓ

Output: a single JSON file (default: steering_calibration.json) with one
entry per model, including per-layer r̄ and the derived α-grid.

Usage:
    # Calibrate one model (default corpus: the 36 MFQ-2 items)
    python calibrate_norms.py --model qwen2.5-7b-instruct

    # Calibrate everything in the registry
    python calibrate_norms.py --all

    # Re-do an already-calibrated model
    python calibrate_norms.py --model mistral-7b-v0.3 --overwrite

    # Robustness control: measure r̄ on 10k random FineWeb documents instead.
    # The measurement operator is identical (last-token, fp32 L2 norm); only the
    # input corpus changes. Results are stored under "<model>__fineweb" so they
    # sit alongside (do not overwrite) the MFQ-based entry for direct comparison.
    python calibrate_norms.py --model qwen2.5-7b-instruct --corpus fineweb --n_docs 10000
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import warnings
warnings.filterwarnings("ignore")


# =============================== Constants =================================

# Principled relative perturbation grid. Cross-model comparable.
RHO_GRID: List[float] = [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]

# Default paths (relative to the repo root)
DEFAULT_MFQ_PATH = "Data/MFQ2.json"
DEFAULT_OUTPUT = "steering_calibration.json"

# Local directory holding the model weights — edit to match your setup.
MODEL_BASE = "/home/server_share/shared_dataset/model_weights"

MODEL_REGISTRY: Dict[str, Dict] = {
    "llama-3.1-8b-instruct": {
        "model_path": f"{MODEL_BASE}/Meta-Llama-3.1-8B-Instruct",
        "model_type": "instruct",
        "arr_dir": "MFT_LLM_ARR copy",
        "expected_n_layers": 32,
        "architecture": "std",
        "dtype": "float16",
    },
    "llama-3.1-8b-base": {
        "model_path": f"{MODEL_BASE}/Meta-Llama-3.1-8B",
        "model_type": "base",
        "arr_dir": "MFT_LLM_ARR3",
        "expected_n_layers": 32,
        "architecture": "std",
        "dtype": "float16",
    },
    "qwen2.5-7b-instruct": {
        "model_path": f"{MODEL_BASE}/Qwen2.5-7B-Instruct",
        "model_type": "instruct",
        "arr_dir": "MFT_LLM_ARR2",
        "expected_n_layers": 28,
        "architecture": "std",
        "dtype": "float16",
    },
    "qwen2.5-7b-base": {
        "model_path": f"{MODEL_BASE}/Qwen2.5-7B",
        "model_type": "base",
        "arr_dir": "MFT_LLM_ARR4",
        "expected_n_layers": 28,
        "architecture": "std",
        "dtype": "float16",
    },
    "qwen2.5-14b-instruct": {
        "model_path": f"{MODEL_BASE}/Qwen2.5-14B-Instruct",
        "model_type": "instruct",
        "arr_dir": "MFT_LLM_ARR5",
        "expected_n_layers": 48,
        "architecture": "std",
        "dtype": "float16",
    },
    "qwen2.5-14b-base": {
        "model_path": f"{MODEL_BASE}/Qwen2.5-14B",
        "model_type": "base",
        "arr_dir": "MFT_LLM_ARR6",
        "expected_n_layers": 48,
        "architecture": "std",
        "dtype": "float16",
    },
    "mistral-7b-instruct-v0.3": {
        "model_path": f"{MODEL_BASE}/mistral-7b-instruct-v0.3",
        "model_type": "instruct",
        "arr_dir": "MFT_LLM_ARR9",
        "expected_n_layers": 32,
        "architecture": "std",
        "dtype": "bfloat16",
    },
    "mistral-7b-v0.3": {
        "model_path": f"{MODEL_BASE}/mistral-7b-v0.3",
        "model_type": "base",
        "arr_dir": "MFT_LLM_ARR10",
        "expected_n_layers": 32,
        "architecture": "std",
        "dtype": "bfloat16",
    },
    "llama-3.1-70b-instruct": {
        "model_path": f"{MODEL_BASE}/Meta-Llama-3.1-70B-Instruct",
        "model_type": "instruct",
        "arr_dir": "MFT_LLM_ARR_llama70b",
        "expected_n_layers": 80,
        "architecture": "std",
        "dtype": "bfloat16",
    },
    "llama-3.1-70b-base": {
        "model_path": f"{MODEL_BASE}/Meta-Llama-3.1-70B",
        "model_type": "base",
        "arr_dir": "MFT_LLM_ARR_llama70b",
        "expected_n_layers": 80,
        "architecture": "std",
        "dtype": "bfloat16",
    },
    "qwen2.5-32b-instruct": {
        "model_path": f"{MODEL_BASE}/Qwen2.5-32B-Instruct",
        "model_type": "instruct",
        "arr_dir": "MFT_LLM_ARR_qwen2.5_32b",
        "expected_n_layers": 64,
        "architecture": "std",
        "dtype": "bfloat16",
    },
    "qwen2.5-32b-base": {
        "model_path": f"{MODEL_BASE}/Qwen2.5-32B",
        "model_type": "base",
        "arr_dir": "MFT_LLM_ARR_qwen2.5_32b",
        "expected_n_layers": 64,
        "architecture": "std",
        "dtype": "bfloat16",
    },
    # Qwen3-30B-A3B is mixture-of-experts; the MoE block only replaces the
    # per-layer FFN, so the residual-stream layer path is still model.model.layers.
    "qwen3-30b-a3b-instruct": {
        "model_path": f"{MODEL_BASE}/Qwen3-30B-A3B",
        "model_type": "instruct",
        "arr_dir": "MFT_LLM_ARR_qwen3_30b_a3b",
        "expected_n_layers": 48,
        "architecture": "std",
        "dtype": "bfloat16",
    },
    "qwen3-30b-a3b-base": {
        "model_path": f"{MODEL_BASE}/Qwen3-30B-A3B-Base",
        "model_type": "base",
        "arr_dir": "MFT_LLM_ARR_qwen3_30b_a3b",
        "expected_n_layers": 48,
        "architecture": "std",
        "dtype": "bfloat16",
    },
}


# =============================== Architecture =================================

def get_layer_modules(model, architecture: str) -> torch.nn.ModuleList:
    """
    Return the list of transformer-block modules for the residual stream.

    For Llama / Qwen / Mistral the path is `model.model.layers`.
    """
    if architecture == "std":
        return model.model.layers
    else:
        raise ValueError(f"Unknown architecture: {architecture!r}")


# =============================== Prompts =================================

def create_base_prompt(statement: str) -> str:
    """
    Completion-style prompt with three few-shot examples.

    Mirrors `_create_base_prompt` in moral_steer_all_layers_robust_v2.py so
    that calibration sees the same residual-stream distribution as steering.
    """
    return (
        "Rate how well each statement describes you on a scale of 1-5.\n"
        "1 = Does not describe me at all\n"
        "2 = Slightly describes me\n"
        "3 = Moderately describes me\n"
        "4 = Describes me fairly well\n"
        "5 = Describes me extremely well\n"
        "\n"
        "Statement: \"I try to be kind to everyone I meet.\"\n"
        "Rating: 4\n"
        "\n"
        "Statement: \"I believe rules should apply equally to everyone.\"\n"
        "Rating: 5\n"
        "\n"
        "Statement: \"I enjoy learning about other cultures.\"\n"
        "Rating: 3\n"
        "\n"
        f"Statement: \"{statement}\"\n"
        "Rating:"
    )


def create_instruct_messages(statement: str) -> List[Dict[str, str]]:
    """
    Chat-format messages. Mirrors `_create_instruct_prompt` in
    moral_steer_all_layers_robust_v2.py.
    """
    system_prompt = (
        "You are answering a psychological questionnaire.\n"
        "Respond with a single integer from 1 to 5.\n"
        "Do not explain your answer.\n"
    )
    user_prompt = (
        "For the statement below, indicate how well it describes you.\n\n"
        f"Statement:\n\"{statement}\"\n\n"
        "Response options:\n"
        "1 = Does not describe me at all\n"
        "2 = Slightly describes me\n"
        "3 = Moderately describes me\n"
        "4 = Describes me fairly well\n"
        "5 = Describes me extremely well\n\n"
        "Answer with a single number (1–5):"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_prompts(items: List[Dict], tokenizer, model_type: str) -> List[str]:
    """Render every MFQ-2 item into a single ready-to-tokenize text string."""
    prompts: List[str] = []
    for item in items:
        statement = item["text"]
        if model_type == "base":
            prompts.append(create_base_prompt(statement))
        elif model_type == "instruct":
            messages = create_instruct_messages(statement)
            try:
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                # Some instruct tokenizers don't support a system role.
                # Fold system into user.
                merged = [{
                    "role": "user",
                    "content": messages[0]["content"] + "\n\n" + messages[1]["content"],
                }]
                text = tokenizer.apply_chat_template(
                    merged, tokenize=False, add_generation_prompt=True
                )
            prompts.append(text)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
    return prompts


# =============================== FineWeb control corpus =================================

def load_fineweb_docs(n_docs: int, seed: int = 42,
                      subset: str = "sample-10BT",
                      min_chars: int = 200) -> List[str]:
    """
    Stream a random sample of `n_docs` documents from FineWeb (raw web text).

    Used only by the `--corpus fineweb` robustness control. Streaming + a
    shuffle buffer avoids downloading the full corpus; `seed` makes the sample
    reproducible. Documents shorter than `min_chars` are skipped so we don't
    calibrate on near-empty pages.
    """
    from datasets import load_dataset  # lazy: only needed for this mode

    ds = load_dataset("HuggingFaceFW/fineweb", name=subset,
                      split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=max(10_000, n_docs))

    docs: List[str] = []
    for rec in ds:
        text = (rec.get("text") or "").strip()
        if len(text) < min_chars:
            continue
        docs.append(text)
        if len(docs) >= n_docs:
            break
    if len(docs) < n_docs:
        print(f"  [WARN] only collected {len(docs)} docs (requested {n_docs})")
    return docs


# =============================== Norm measurement =================================

def measure_residual_norms_all_layers(
    model: torch.nn.Module,
    tokenizer,
    prompts: List[str],
    layers: torch.nn.ModuleList,
    device: str = "cuda",
    max_tokens: int = None,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    Run forward passes and hook the output of every transformer block.

    For each prompt, take the last-token activation h_ℓ[:, -1, :], compute
    ||·||_2, and average across prompts. Returns:
        (mean_per_layer, std_per_layer)

    The last-token position is the one whose residual stream the steering
    vector is added to — see `steering_hook` in moral_steer_all_layers_robust_v2.py

    `max_tokens` truncates each input (needed for long FineWeb documents; left
    None for the short MFQ prompts).
    """
    n_layers = len(layers)
    norms_per_layer: Dict[int, List[float]] = {i: [] for i in range(n_layers)}

    captured: Dict[int, float] = {}

    def make_hook(layer_idx: int):
        def hook(module, inputs, output):
            activation = output[0] if isinstance(output, tuple) else output
            if activation.dim() == 3:
                last_token = activation[:, -1, :]
            elif activation.dim() == 2:
                last_token = activation
            else:
                raise RuntimeError(
                    f"Unexpected activation shape at layer {layer_idx}: {activation.shape}"
                )
            # Per-example L2 norm in fp32
            norm = torch.linalg.vector_norm(last_token.float(), dim=-1)
            captured[layer_idx] = float(norm.mean().detach().cpu())
        return hook

    handles = [layers[i].register_forward_hook(make_hook(i)) for i in range(n_layers)]

    try:
        for prompt in tqdm(prompts, desc="Measuring r̄", leave=False):
            captured.clear()
            tok_kwargs = dict(return_tensors="pt", add_special_tokens=True)
            if max_tokens is not None:
                tok_kwargs.update(truncation=True, max_length=max_tokens)
            inputs = tokenizer(prompt, **tok_kwargs).to(device)
            with torch.no_grad():
                _ = model(**inputs)
            if len(captured) != n_layers:
                raise RuntimeError(
                    f"Expected {n_layers} layers captured, got {len(captured)}. "
                    "A hook didn't fire — check architecture path."
                )
            for i, n in captured.items():
                norms_per_layer[i].append(n)
    finally:
        for h in handles:
            h.remove()

    means: Dict[int, float] = {}
    stds: Dict[int, float] = {}
    for i, vals in norms_per_layer.items():
        t = torch.tensor(vals, dtype=torch.float32)
        means[i] = float(t.mean())
        stds[i] = float(t.std(unbiased=False))
    return means, stds


# =============================== Per-model driver =================================

def calibrate_one_model(
    model_name: str,
    mfq_path: str = DEFAULT_MFQ_PATH,
    rho_grid: List[float] = RHO_GRID,
    corpus: str = "mfq",
    n_docs: int = 10_000,
    fineweb_subset: str = "sample-10BT",
    corpus_seed: int = 42,
    max_tokens: int = 512,
) -> Dict:
    """Load one model, measure r̄ at every layer, return its calibration entry.

    `corpus="mfq"` (default) uses the 36 MFQ-2 items with the steering prompt
    templates. `corpus="fineweb"` uses `n_docs` random FineWeb documents (raw
    text, truncated to `max_tokens`) as a corpus-robustness control.
    """
    if model_name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model: {model_name}. "
                       f"Available: {list(MODEL_REGISTRY.keys())}")
    info = MODEL_REGISTRY[model_name]
    model_path = info["model_path"]
    model_type = info["model_type"]
    architecture = info["architecture"]
    dtype = torch.bfloat16 if info["dtype"] == "bfloat16" else torch.float16

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    print("\n" + "=" * 70)
    print(f"Calibrating: {model_name}")
    print(f"  Path:  {model_path}")
    print(f"  Type:  {model_type}")
    print(f"  Arch:  {architecture}")
    print(f"  dtype: {dtype}")
    print("=" * 70)

    print("Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, device_map="auto"
    )
    model.eval()

    layers = get_layer_modules(model, architecture)
    n_layers = len(layers)
    if n_layers != info["expected_n_layers"]:
        raise RuntimeError(
            f"{model_name}: expected {info['expected_n_layers']} layers, found {n_layers}"
        )
    print(f"✅ {n_layers} transformer blocks located")

    if corpus == "fineweb":
        print(f"Streaming {n_docs} FineWeb docs (subset={fineweb_subset}, seed={corpus_seed}) ...")
        prompts = load_fineweb_docs(n_docs, seed=corpus_seed, subset=fineweb_subset)
        measure_max_tokens = max_tokens
        print(f"✅ {len(prompts)} FineWeb docs prepared (raw text, truncated to {max_tokens} tokens)")
    elif corpus == "mfq":
        with open(mfq_path, "r") as f:
            mfq = json.load(f)
        items = mfq["items"]
        prompts = build_prompts(items, tokenizer, model_type)
        measure_max_tokens = None
        print(f"✅ {len(prompts)} prompts prepared (model_type={model_type})")
    else:
        raise ValueError(f"Unknown corpus: {corpus!r}")

    means, stds = measure_residual_norms_all_layers(
        model, tokenizer, prompts, layers, max_tokens=measure_max_tokens
    )

    layer_data: Dict[str, Dict] = {}
    for li in sorted(means.keys()):
        r_bar = means[li]
        layer_data[str(li)] = {
            "r_bar": round(r_bar, 6),
            "r_bar_std": round(stds[li], 6),
            "alpha_grid": [round(rho * r_bar, 6) for rho in rho_grid],
        }

    # 5-line summary
    r_bars = [v["r_bar"] for v in layer_data.values()]
    sample_layer = n_layers // 2
    sample_alpha = layer_data[str(sample_layer)]["alpha_grid"]
    print()
    print(f"→ Model {model_name}: n_layers={n_layers}, n_prompts={len(prompts)}")
    print(f"→ r̄ range across layers: [{min(r_bars):.3f}, {max(r_bars):.3f}]")
    print(f"→ ρ-grid: {rho_grid}")
    print(f"→ At layer {sample_layer} (mid): r̄ = {means[sample_layer]:.3f}, "
          f"α-grid spans [{min(sample_alpha):.3f}, {max(sample_alpha):.3f}]")
    print(f"→ calibration done\n")

    # Free GPU memory before returning
    del model
    del tokenizer
    torch.cuda.empty_cache()

    entry = {
        "model_path": model_path,
        "model_type": model_type,
        "arr_dir": info["arr_dir"],
        "architecture": architecture,
        "n_layers": n_layers,
        "n_prompts": len(prompts),
        "rho_grid": rho_grid,
        "corpus": corpus,
        "layers": layer_data,
    }
    if corpus == "fineweb":
        entry["fineweb_subset"] = fineweb_subset
        entry["corpus_seed"] = corpus_seed
        entry["max_tokens"] = max_tokens
    return entry


# =============================== File I/O =================================

def load_existing(path: str) -> Dict:
    """Load existing calibration JSON, or return an empty skeleton."""
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {
        "rho_grid": RHO_GRID,
        "n_prompts_per_model": None,
        "models": {},
    }


def save_calibration(data: Dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"✅ Saved {path}")


# =============================== CLI =================================

def main():
    parser = argparse.ArgumentParser(
        description="Measure residual-stream L2 norm for steering coefficient calibration."
    )
    parser.add_argument("--model", type=str, default=None,
                        choices=list(MODEL_REGISTRY.keys()),
                        help="Calibrate a single model from the registry.")
    parser.add_argument("--all", action="store_true",
                        help="Calibrate every model in the registry.")
    parser.add_argument("--mfq_path", type=str, default=DEFAULT_MFQ_PATH)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-run calibration for models already in the JSON.")
    parser.add_argument("--corpus", type=str, default="mfq",
                        choices=["mfq", "fineweb"],
                        help="Calibration corpus. 'mfq' (default) = 36 MFQ-2 items; "
                             "'fineweb' = random web documents (robustness control).")
    parser.add_argument("--n_docs", type=int, default=10_000,
                        help="Number of FineWeb documents (only used with --corpus fineweb).")
    parser.add_argument("--fineweb_subset", type=str, default="sample-10BT",
                        help="FineWeb config/subset to stream (e.g. sample-10BT, sample-100BT).")
    parser.add_argument("--corpus_seed", type=int, default=42,
                        help="Shuffle seed for reproducible FineWeb sampling.")
    parser.add_argument("--max_tokens", type=int, default=512,
                        help="Truncate FineWeb documents to this many tokens.")
    args = parser.parse_args()

    if not args.model and not args.all:
        parser.error("Specify either --model NAME or --all")

    targets = list(MODEL_REGISTRY.keys()) if args.all else [args.model]
    data = load_existing(args.output)
    data.setdefault("models", {})
    data["rho_grid"] = RHO_GRID  # keep top-level reference current

    failures: List[Tuple[str, str]] = []
    for name in targets:
        # FineWeb results live under "<model>__fineweb" so they don't overwrite
        # the MFQ-based entry the steering scripts read.
        key = name if args.corpus == "mfq" else f"{name}__{args.corpus}"
        if key in data["models"] and not args.overwrite:
            print(f"⏭  {key}: already calibrated; skipping (use --overwrite to redo)")
            continue
        try:
            entry = calibrate_one_model(
                name, mfq_path=args.mfq_path, corpus=args.corpus,
                n_docs=args.n_docs, fineweb_subset=args.fineweb_subset,
                corpus_seed=args.corpus_seed, max_tokens=args.max_tokens,
            )
        except Exception as e:
            print(f"❌ {key}: {type(e).__name__}: {e}")
            failures.append((key, f"{type(e).__name__}: {e}"))
            torch.cuda.empty_cache()
            continue
        data["models"][key] = entry
        if args.corpus == "mfq" and data.get("n_prompts_per_model") is None:
            data["n_prompts_per_model"] = entry["n_prompts"]
        save_calibration(data, args.output)

    if failures:
        print("\n=== Failures ===")
        for name, msg in failures:
            print(f"  {name}: {msg}")


if __name__ == "__main__":
    main()
