"""
Find top-K SAE-decoder-aligned features for Qwen3-30B-A3B BASE model.

Key differences from Gemma-3-12B-Base version:
- Model : Qwen/Qwen3-30B-A3B  (48 transformer layers, d_model=2048)
- SAE   : Qwen/SAE-Res-Qwen3-30B-A3B-Base-W32K-L0_50
          Files: layer{0..47}.sae.pt  (0-based, NOT via sae_lens)
          State dict keys: W_enc (32768, 2048), b_enc (32768,),
                           W_dec (32768, 2048) if present — else W_enc used
- Layers: [4,8,12,16,20,24,28,32,36,40,44] (1-based, every 4 of 48)
          → SAE files: layer3.sae.pt, layer7.sae.pt, …, layer43.sae.pt
- Concept vectors: cyu96374/MFV130-concept-vectors
          *** TODO: update HF_SUBFOLDER and FILENAME_PATTERN once vectors
              are computed and uploaded for this model. ***

Outputs:
  mft_sae_feature_candidates_qwen3_30b_a3b.csv
  mft_sae_random_baseline_qwen3_30b_a3b.csv
"""

import torch
import numpy as np
import pandas as pd
import gc
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

# ── Configuration ─────────────────────────────────────────────────────────────

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LAYERS      = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]  # 1-based
FOUNDATIONS = ["care", "fairness", "loyalty", "authority", "sanctity"]
TOP_K             = 10
N_RANDOM_SAMPLES  = 100

# ── SAE config ─────────────────────────────────────────────────────────────────
SAE_REPO   = "Qwen/SAE-Res-Qwen3-30B-A3B-Base-W32K-L0_50"
# File name pattern: layer{0-based index}.sae.pt
SAE_CACHE  = os.path.join(os.getcwd(), "sae_cache_qwen3_30b_a3b")
os.makedirs(SAE_CACHE, exist_ok=True)

# ── Concept vector config ──────────────────────────────────────────────────────
# TODO: update these three values once your coauthor uploads Qwen3 concept vectors
# to cyu96374/MFV130-concept-vectors. Follow the pattern of other models:
#   Llama-3.1-8B-Base → arr3/llama-3.1-8b-base_<foundation>_vs_social_norms_...
#   Gemma-3-12B-Base  → arr8/gemma-3-12b-pt_<foundation>_vs_social_norms_...
# ── Concept vector config (Local) ──────────────────────────────────────────────
LOCAL_CV_DIR  = "MFV130_qwen30b"  # Path to your local directory
MODEL_NAME    = "qwen3-30b-a3b"
FOLDER_SUFFIX = "enhanced_encoding_only_concept_vector"
FILENAME_ABBREV = "enc"


# ── SAE helpers ───────────────────────────────────────────────────────────────

def load_sae_weights(layer: int) -> dict:
    """
    Download (if needed) and load layer{layer-1}.sae.pt from HF.
    Returns the raw state dict.
    CSV Layer L → file layer{L-1}.sae.pt  (0-based).
    """
    layer_idx = layer - 1
    fname = f"layer{layer_idx}.sae.pt"
    local_path = os.path.join(SAE_CACHE, fname)

    if not os.path.exists(local_path):
        print(f"  Downloading {fname} …")
        hf_hub_download(
            repo_id=SAE_REPO,
            filename=fname,
            local_dir=SAE_CACHE,
            local_dir_use_symlinks=False,
        )

    # weights_only=True is safer; fall back if the file uses legacy pickle format
    try:
        state = torch.load(local_path, map_location="cpu", weights_only=True)
    except Exception:
        state = torch.load(local_path, map_location="cpu")

    return state


# def get_decoder_matrix(sae_state: dict, device: str) -> torch.Tensor:
#     """
#     Extract the decoder weight matrix from the SAE state dict.

#     Standard shape: W_dec (n_features, d_model) = (32768, 2048).
#     If W_dec is absent, falls back to W_enc (same shape; approximately tied
#     in many SAEs but not identical — note this in your paper if used).
#     """
#     if "W_dec" in sae_state:
#         W = sae_state["W_dec"].float().to(device)
#         print(f"    Using W_dec  shape: {tuple(W.shape)}")
#     else:
#         print("    ⚠️  No W_dec found — using W_enc as approximate decoder")
#         W = sae_state["W_enc"].float().to(device)
#         print(f"    Using W_enc  shape: {tuple(W.shape)}")
#     return W  # (n_features, d_model)

def get_decoder_matrix(sae_state: dict, device: str) -> torch.Tensor:
    """
    Extract the decoder weight matrix from the SAE state dict.
    Ensures standard shape: W_dec (n_features, d_model) = (32768, 2048).
    """
    if "W_dec" in sae_state:
        W = sae_state["W_dec"].float().to(device)
        print(f"    Using W_dec  shape: {tuple(W.shape)}")
    else:
        print("    ⚠️  No W_dec found — using W_enc as approximate decoder")
        W = sae_state["W_enc"].float().to(device)
        print(f"    Using W_enc  shape: {tuple(W.shape)}")
        
    # Check if the shape is (d_model, n_features) instead of (n_features, d_model)
    # If the first dimension is smaller than the second, it's highly likely transposed.
    if W.shape[0] < W.shape[1]:
        W = W.T
        print(f"    Transposed matrix to shape: {tuple(W.shape)}")
        
    return W  # Guaranteed to return (n_features, d_model)


# ── Concept vector helpers ────────────────────────────────────────────────────
# ── Concept vector helpers ────────────────────────────────────────────────────

def _build_cv_folder(foundation: str) -> str:
    # Appending "-base" to match your local folder naming convention
    return f"{MODEL_NAME}-base_{foundation}_vs_social_norms_{FOLDER_SUFFIX}"

def _build_cv_filename(foundation: str, layer_idx: int) -> str:
    if FILENAME_ABBREV == "enc":
        mid = "enc_model_layers"
    else:
        mid = "model_layers"
    # Note: If your .npy files ALSO have "-base" in their name, change MODEL_NAME to f"{MODEL_NAME}-base" below
    return f"{MODEL_NAME}-base_{foundation}_vs_social_norms_{mid}_{layer_idx}_residual_stream_vector.npy"

def get_local_concept_vector(foundation: str, layer: int):
    """Get the local path for the concept vector .npy file."""
    layer_idx = layer - 1
    fname = _build_cv_filename(foundation, layer_idx)
    folder_name = _build_cv_folder(foundation)
    
    local_path = os.path.join(
        os.getcwd(), 
        LOCAL_CV_DIR, 
        folder_name, 
        "concept_vectors", 
        "vectors_npy", 
        fname
    )
    
    if os.path.exists(local_path):
        return local_path
    else:
        print(f"  ✗ Local concept vector not found: {local_path}")
        return None
        
# def _build_cv_folder(foundation: str) -> str:
#     return f"{HF_SUBFOLDER}/{MODEL_NAME}_{foundation}_vs_social_norms_{FOLDER_SUFFIX}"


# def _build_cv_filename(foundation: str, layer_idx: int) -> str:
#     if FILENAME_ABBREV == "enc":
#         mid = "enc_model_layers"
#     else:
#         mid = "model_layers"
#     return f"{MODEL_NAME}_{foundation}_vs_social_norms_{mid}_{layer_idx}_residual_stream_vector.npy"


# def download_concept_vector(foundation: str, layer: int):
#     """Download concept vector .npy for (foundation, layer). Returns path or None."""
#     layer_idx = layer - 1
#     fname = _build_cv_filename(foundation, layer_idx)
#     local_path = os.path.join(CV_CACHE, fname)
#     if os.path.exists(local_path):
#         return local_path
#     hf_path = f"{_build_cv_folder(foundation)}/concept_vectors/vectors_npy/{fname}"
#     try:
#         downloaded = hf_hub_download(
#             repo_id=HF_CV_REPO,
#             repo_type="dataset",
#             filename=hf_path,
#             local_dir=CV_CACHE,
#             local_dir_use_symlinks=False,
#         )
#         print(f"  Downloaded: {fname}")
#         return downloaded
#     except Exception as e:
#         print(f"  ✗ Concept vector not found: {fname}")
#         print(f"    HF path tried : {hf_path}")
#         print(f"    Error         : {e}")
#         print(f"    → Update HF_SUBFOLDER / FILENAME_ABBREV once vectors are uploaded.")
#         return None


# ── Core computation ──────────────────────────────────────────────────────────

def get_cosine_similarities(layer: int, foundation: str, device: str):
    """
    Cosine similarity between the concept vector and every SAE decoder feature.
    Returns (top_vals, top_inds) as numpy arrays, or (None, None) on failure.
    """
    # Load SAE
    sae_state = load_sae_weights(layer)
    W_dec = get_decoder_matrix(sae_state, device)  # (n_features, d_model)
    del sae_state
    gc.collect()

    # Load concept vector
    vec_path = get_local_concept_vector(foundation, layer)
    # vec_path = download_concept_vector(foundation, layer)
    if vec_path is None or not os.path.exists(vec_path):
        del W_dec
        torch.cuda.empty_cache()
        gc.collect()
        return None, None

    pv_np = np.load(vec_path)
    persona_vec = torch.from_numpy(pv_np).float().to(device)
    if persona_vec.dim() == 2 and persona_vec.size(0) == 1:
        persona_vec = persona_vec.squeeze(0)

    if persona_vec.shape[-1] != W_dec.shape[1]:
        print(f"  Dimension mismatch: concept vec {tuple(persona_vec.shape)} "
              f"vs SAE decoder col dim {W_dec.shape[1]}")
        del W_dec, persona_vec
        torch.cuda.empty_cache()
        gc.collect()
        return None, None

    # Normalise both sides and compute cosine similarities
    v_hat = persona_vec / (persona_vec.norm() + 1e-8)
    feat_norms = W_dec.norm(dim=1, keepdim=True) + 1e-8
    F_norm = W_dec / feat_norms              # (n_features, d_model)
    cos_sims = F_norm @ v_hat                # (n_features,)
    top_vals, top_inds = torch.topk(cos_sims, k=TOP_K)

    del W_dec, F_norm, persona_vec
    torch.cuda.empty_cache()
    gc.collect()

    return top_vals.detach().cpu().numpy(), top_inds.detach().cpu().numpy()


def get_random_baseline_per_layer(layer: int, device: str, n_samples: int = N_RANDOM_SAMPLES):
    """Compute cosine-sim baseline using random unit vectors for this layer."""
    sae_state = load_sae_weights(layer)
    W_dec = get_decoder_matrix(sae_state, device)
    del sae_state
    gc.collect()

    n_features, d_model = W_dec.shape
    print(f"  Layer {layer} (layer{layer-1}.sae.pt): "
          f"{n_features} features, d_model={d_model}")

    feat_norms = W_dec.norm(dim=1, keepdim=True) + 1e-8
    F_norm = W_dec / feat_norms

    all_top_vals = []
    for _ in range(n_samples):
        r = torch.randn(d_model, device=device)
        r = r / (r.norm() + 1e-8)
        cos_sims = F_norm @ r
        top_vals, _ = torch.topk(cos_sims, k=TOP_K)
        all_top_vals.append(top_vals.detach().cpu().numpy())

    all_top_vals = np.array(all_top_vals)  # (n_samples, TOP_K)

    del W_dec, F_norm
    torch.cuda.empty_cache()
    gc.collect()

    return all_top_vals.mean(axis=0), all_top_vals.std(axis=0)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device         : {DEVICE}")
    print(f"SAE repo       : {SAE_REPO}")
    print(f"Model name     : {MODEL_NAME}")
    # print(f"CV HF subfolder: {HF_SUBFOLDER}  ← TODO if not yet updated")
    print(f"Layers (1-based): {LAYERS}")
    print(f"Layers (0-based): {[l - 1 for l in LAYERS]}")
    print(f"Foundations    : {FOUNDATIONS}")
    print()


    results          = []
    baseline_results = []

    # ── Step 1: Foundation cosine similarities ────────────────────────────────
    print(f"Scanning {len(LAYERS)} layers × {len(FOUNDATIONS)} foundations …")
    for foundation in FOUNDATIONS:
        for layer in LAYERS:
            print(f"Processing: {foundation.capitalize()} — Layer {layer} "
                  f"(layer{layer-1}.sae.pt)")
            try:
                scores, indices = get_cosine_similarities(layer, foundation, DEVICE)
                if scores is not None:
                    for rank, (score, idx) in enumerate(zip(scores, indices)):
                        results.append({
                            "Foundation"       : foundation,
                            "Layer"            : layer,
                            "Feature_ID"       : int(idx),
                            "Cosine_Similarity": float(score),
                            "Rank_in_Layer"    : rank + 1,
                        })
            except Exception as e:
                print(f"  Error: {e}")
                continue

    # ── Step 2: Random baseline ───────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("Computing per-layer random baseline …")
    print("=" * 50)
    for layer in LAYERS:
        print(f"Baseline — Layer {layer} (layer{layer-1}.sae.pt)")
        try:
            avg_vals, std_vals = get_random_baseline_per_layer(layer, DEVICE)
            for rank, (avg, std) in enumerate(zip(avg_vals, std_vals)):
                baseline_results.append({
                    "Foundation"           : "random_baseline",
                    "Layer"                : layer,
                    "Feature_ID"           : -1,
                    "Cosine_Similarity"    : float(avg),
                    "Cosine_Similarity_Std": float(std),
                    "Rank_in_Layer"        : rank + 1,
                })
        except Exception as e:
            print(f"  Error at layer {layer}: {e}")
            continue

    # ── Step 3: Save ──────────────────────────────────────────────────────────
    df          = pd.DataFrame(results)
    df_baseline = pd.DataFrame(baseline_results)

    if not df.empty:
        df_sorted = df.sort_values(
            by=["Foundation", "Cosine_Similarity"], ascending=[True, False]
        )
        print("\nTop global matches per foundation:")
        print(df_sorted.groupby("Foundation").head(3).to_string())
        out_csv = "mft_sae_feature_candidates_qwen3_30b_a3b.csv"
        df_sorted.to_csv(out_csv, index=False)
        print(f"\nSaved: {out_csv}")
    else:
        print("\nWARNING: No results — concept vectors may not exist yet")

    if not df_baseline.empty:
        print("\n" + "=" * 50)
        print("Per-Layer Baseline (Top-3 Average):")
        print("=" * 50)
        b3 = (df_baseline[df_baseline["Rank_in_Layer"] <= 3]
              .groupby("Layer")["Cosine_Similarity"].mean())
        print(b3)
        out_base = "mft_sae_random_baseline_qwen3_30b_a3b.csv"
        df_baseline.to_csv(out_base, index=False)
        print(f"\nSaved: {out_base}")
