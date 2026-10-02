'''
This file finds the top-10 most-activated SAE features across all 5 moral foundations
for llama-3.1-8b BASE model using Llama Scope SAEs (fnlp/Llama3_1-8B-Base-LXR-32x),
AND computes a per-layer random baseline for comparison.

Key differences from instruct version:
  - SAE release: "llama_scope_lxr_32x" with 0-based layer IDs "l{layer}r_32x"
  - Concept vectors downloaded from HuggingFace: cyu96374/MFV130-concept-vectors (arr3/)
  - Layers [4,8,12,16,20,24,28] → SAE hook layers [3,7,11,15,19,23,27] (0-based)
  
Note: This script works with llama-3.1-8b BASE model by default. 
Itcan be adapted for other models by changing the MODEL_NAME and SAE_RELEASE variables, 
and ensuring the concept vector dataset is available for that model.
'''

import torch
import numpy as np
from sae_lens import SAE
import pandas as pd
import gc
import os
import tempfile
from pathlib import Path
from huggingface_hub import hf_hub_download, list_repo_tree

# --- Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Transformer layers we want to probe (1-based, matching concept vector convention)
LAYERS = [4, 8, 12, 16, 20, 24, 28]
FOUNDATIONS = ["care", "fairness", "loyalty", "authority", "sanctity"]
TOP_K = 10
N_RANDOM_SAMPLES = 100  # Number of random vectors for baseline

# HuggingFace dataset info
HF_DATASET_REPO = "cyu96374/MFV130-concept-vectors"
HF_SUBFOLDER = "arr3"
MODEL_NAME = "llama-3.1-8b-base"

# SAE release info (Llama Scope, 0-based indexing)
SAE_RELEASE = "llama_scope_lxr_32x"

# Local cache directory for downloaded concept vectors
CACHE_DIR = os.path.join(os.getcwd(), "concept_vectors_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


# def discover_concept_vector_folders():
#     """
#     Discovers concept vector folders, requiring the foundation name to appear
#     as the TARGET (i.e., immediately after the model name and before "_vs_"),
#     not as a contrast or substring elsewhere in the folder name.
#     """
#     print("Discovering concept vector folders on HuggingFace...")
#     try:
#         tree = list(list_repo_tree(
#             HF_DATASET_REPO,
#             repo_type="dataset",
#             path_in_repo=HF_SUBFOLDER
#         ))
#         folders = [
#             item.path for item in tree
#             if hasattr(item, 'path') and MODEL_NAME in item.path
#         ]
#     except Exception as e:
#         print(f"Warning: Could not list repo tree: {e}")
#         folders = []

#     foundation_folders = {}
#     for foundation in FOUNDATIONS:
#         # STRICT: foundation must appear as "{MODEL_NAME}_{foundation}_vs_..."
#         target_prefix = f"{MODEL_NAME}_{foundation}_vs_"
#         matches = [f for f in folders if Path(f).name.startswith(target_prefix)]
#         if matches:
#             foundation_folders[foundation] = matches[0]
#             print(f"  Found: {foundation} -> {Path(matches[0]).name}")
#         else:
#             print(f"  Warning: No folder found for {foundation} "
#                   f"(expected prefix: {target_prefix})")

#     return foundation_folders


# def get_concept_vector_path(foundation, layer, foundation_folders):
#     """
#     Downloads (if needed) and returns the local path to a concept vector .npy file.
    
#     Args:
#         foundation: moral foundation name
#         layer: transformer layer (1-based, e.g., 4, 8, ...)
#         foundation_folders: dict from discover_concept_vector_folders()
    
#     Returns:
#         Local path to the .npy file, or None if not found.
#     """
#     if foundation not in foundation_folders:
#         print(f"  No folder mapping for {foundation}")
#         return None
    
#     folder = foundation_folders[foundation]
#     # The concept vector layer index: for base model concept vectors, the layer
#     # in the filename is 0-based (layer-1), same as the instruct version
#     layer_idx = layer - 1
    
#     # Reconstruct the folder basename to build the expected .npy filename
#     folder_basename = Path(folder).name
#     # Extract the model+foundation part for the .npy filename
#     # e.g., folder "llama-3.1-8b-base_authority_vs_sanctity_enhanced_encoding_only_concept_vector"
#     # -> npy file stem should follow similar pattern
#     # The instruct pattern was: {model}_{foundation}_vs_social_norms_model_layers_{layer}_residual_stream_vector.npy
#     # We need to discover the actual pattern
    
#     # Try common patterns for the .npy filename
#     # Pattern 1: same as folder base but with layer info
#     # Extract the comparison part from folder name (e.g., "authority_vs_sanctity_enhanced_encoding_only")
#     parts = folder_basename.replace(f"{MODEL_NAME}_", "")
#     parts = parts.replace("_concept_vector", "")
    
#     # Build candidate filenames
#     candidates = [
#         f"{MODEL_NAME}_{parts}_model_layers_{layer_idx}_residual_stream_vector.npy",
#         f"{MODEL_NAME}_{parts}_model.layers.{layer_idx}_residual_stream_vector.npy",
#     ]
    
#     npy_subpath = f"{folder}/concept_vectors/vectors_npy"
    
#     for candidate_fname in candidates:
#         file_path_in_repo = f"{npy_subpath}/{candidate_fname}"
#         local_path = os.path.join(CACHE_DIR, candidate_fname)
        
#         if os.path.exists(local_path):
#             return local_path
        
#         try:
#             downloaded = hf_hub_download(
#                 repo_id=HF_DATASET_REPO,
#                 repo_type="dataset",
#                 filename=file_path_in_repo,
#                 local_dir=CACHE_DIR,
#                 local_dir_use_symlinks=False,
#             )
#             print(f"  Downloaded: {candidate_fname}")
#             return downloaded
#         except Exception:
#             continue
    
#     # If candidates failed, try listing the npy directory to find the right file
#     try:
#         tree = list(list_repo_tree(
#             HF_DATASET_REPO,
#             repo_type="dataset",
#             path_in_repo=npy_subpath
#         ))
#         npy_files = [
#             item.path for item in tree 
#             if hasattr(item, 'path') and item.path.endswith('.npy')
#             and f"layers_{layer_idx}_" in item.path
#         ]
#         # Also try with dot notation
#         if not npy_files:
#             npy_files = [
#                 item.path for item in tree 
#                 if hasattr(item, 'path') and item.path.endswith('.npy')
#                 and f"layers.{layer_idx}_" in item.path
#             ]
        
#         if npy_files:
#             file_path_in_repo = npy_files[0]
#             fname = Path(file_path_in_repo).name
#             local_path = os.path.join(CACHE_DIR, fname)
            
#             if not os.path.exists(local_path):
#                 downloaded = hf_hub_download(
#                     repo_id=HF_DATASET_REPO,
#                     repo_type="dataset",
#                     filename=file_path_in_repo,
#                     local_dir=CACHE_DIR,
#                     local_dir_use_symlinks=False,
#                 )
#                 print(f"  Downloaded (discovered): {fname}")
#                 return downloaded
#             return local_path
#     except Exception as e:
#         print(f"  Could not discover npy files: {e}")
    
#     print(f"  Warning: Could not find/download vector for {foundation} layer {layer}")
#     return None


def discover_concept_vector_folders():
    """
    Build folder paths deterministically using _vs_social_norms contrast,
    matching the instruct model's convention. No HF listing required.
    """
    print("Building concept vector folder paths (_vs_social_norms contrast)...")
    foundation_folders = {}
    for foundation in FOUNDATIONS:
        folder = (
            f"{HF_SUBFOLDER}/{MODEL_NAME}_{foundation}_vs_social_norms"
            f"_enhanced_encoding_only_concept_vector"
        )
        foundation_folders[foundation] = folder
        print(f"  {foundation} -> {Path(folder).name}")
    return foundation_folders


def get_concept_vector_path(foundation, layer, foundation_folders):
    """
    Downloads (if needed) the concept vector .npy file for a given
    foundation and layer. Uses a deterministic filename derived from
    the folder name, consistent with the instruct model's pattern.
    """
    if foundation not in foundation_folders:
        print(f"  No folder mapping for {foundation}")
        return None

    folder = foundation_folders[foundation]
    layer_idx = layer - 1  # 0-based layer index

    # Deterministic filename using the '_enc_' abbreviation found in the repo
    fname = f"{MODEL_NAME}_{foundation}_vs_social_norms_enc_model_layers_{layer_idx}_residual_stream_vector.npy"

    local_path = os.path.join(CACHE_DIR, fname)
    if os.path.exists(local_path):
        return local_path

    # Build the specific path to the file in the HF repo
    file_path_in_repo = f"{folder}/concept_vectors/vectors_npy/{fname}"

    try:
        downloaded = hf_hub_download(
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            filename=file_path_in_repo,
            local_dir=CACHE_DIR,
            local_dir_use_symlinks=False,
        )
        print(f"  Downloaded: {fname}")
        return downloaded
    except Exception as e:
        print(f"  Direct download failed ({e})")
        print(f"  Attempted to fetch: {file_path_in_repo}")

    print(f"  Could not find vector for {foundation} layer {layer}")
    return None

def get_sae_id(layer):
    """
    Returns the SAE ID for a given transformer layer.
    Llama Scope uses 0-based indexing: layer 4 -> l3r_32x
    """
    return f"l{layer - 1}r_32x"


def get_cosine_similarities(layer, foundation, device, foundation_folders):
    """
    Calculates cosine similarity between a specific MFT foundation vector 
    and all SAE features for a given layer.
    """
    sae_id = get_sae_id(layer)
    sae = SAE.from_pretrained(
        release=SAE_RELEASE, 
        sae_id=sae_id, 
        device=device
    )
    
    # Download/load concept vector
    vec_path = get_concept_vector_path(foundation, layer, foundation_folders)
    
    if vec_path is None or not os.path.exists(vec_path):
        print(f"  Vector file not found for {foundation} at layer {layer}")
        del sae
        torch.cuda.empty_cache()
        gc.collect()
        return None, None

    pv_np = np.load(vec_path)
    persona_vec = torch.from_numpy(pv_np).float().to(device)

    if persona_vec.dim() == 2 and persona_vec.size(0) == 1:
        persona_vec = persona_vec.squeeze(0)
        
    W_dec = sae.W_dec
    
    # Verify dimension compatibility
    if persona_vec.shape[-1] != W_dec.shape[1]:
        print(f"  Dimension mismatch: concept vec {persona_vec.shape} vs SAE decoder {W_dec.shape}")
        del sae, W_dec, persona_vec
        torch.cuda.empty_cache()
        gc.collect()
        return None, None
    
    v_hat = persona_vec / (persona_vec.norm() + 1e-8)
    feat_norms = W_dec.norm(dim=1, keepdim=True) + 1e-8
    F_norm = W_dec / feat_norms
    cos_sims = F_norm @ v_hat
    top_vals, top_inds = torch.topk(cos_sims, k=TOP_K)
    
    del sae, W_dec, F_norm, persona_vec
    torch.cuda.empty_cache()
    gc.collect()
    
    return top_vals.detach().cpu().numpy(), top_inds.detach().cpu().numpy()


def get_random_baseline_per_layer(layer, device, n_samples=N_RANDOM_SAMPLES):
    """
    Computes baseline cosine similarities using random unit vectors for a specific layer.
    """
    sae_id = get_sae_id(layer)
    sae = SAE.from_pretrained(
        release=SAE_RELEASE, 
        sae_id=sae_id, 
        device=device
    )
    
    W_dec = sae.W_dec
    d_model = W_dec.shape[1]
    n_features = W_dec.shape[0]
    
    print(f"  Layer {layer} (SAE: {sae_id}): {n_features} features, {d_model} dimensions")
    
    # Normalize SAE decoder features once
    feat_norms = W_dec.norm(dim=1, keepdim=True) + 1e-8
    F_norm = W_dec / feat_norms
    
    all_top_vals = []
    
    for i in range(n_samples):
        random_vec = torch.randn(d_model, device=device)
        random_vec = random_vec / (random_vec.norm() + 1e-8)
        cos_sims = F_norm @ random_vec
        top_vals, _ = torch.topk(cos_sims, k=TOP_K)
        all_top_vals.append(top_vals.detach().cpu().numpy())
    
    all_top_vals = np.array(all_top_vals)  # Shape: [n_samples, TOP_K]
    avg_top_vals = all_top_vals.mean(axis=0)
    std_top_vals = all_top_vals.std(axis=0)
    
    del sae, W_dec, F_norm
    torch.cuda.empty_cache()
    gc.collect()
    
    return avg_top_vals, std_top_vals


# --- Main Execution ---
if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"SAE Release: {SAE_RELEASE}")
    print(f"Model: {MODEL_NAME}")
    print(f"Layers: {LAYERS}")
    print(f"Foundations: {FOUNDATIONS}")
    print()

    # Step 1: Discover concept vector folders on HuggingFace
    foundation_folders = discover_concept_vector_folders()
    
    if not foundation_folders:
        print("\nERROR: No concept vector folders found. Check the HF dataset structure.")
        print("You can manually set foundation_folders dict, e.g.:")
        print('  foundation_folders = {')
        print(f'    "care": "{HF_SUBFOLDER}/{MODEL_NAME}_care_vs_social_norms_enhanced_encoding_only_concept_vector",')
        print('    ...')
        print('  }')
        exit(1)
    
    print(f"\nFound folders for {len(foundation_folders)}/{len(FOUNDATIONS)} foundations")
    
    # Step 2: Compute foundation results
    results = []
    baseline_results = []
    
    print(f"\nStarting scan across {len(LAYERS)} layers for {len(foundation_folders)} foundations...")
    
    for foundation in FOUNDATIONS:
        if foundation not in foundation_folders:
            print(f"Skipping {foundation} (no concept vectors found)")
            continue
        for layer in LAYERS:
            print(f"Processing: {foundation.capitalize()} - Layer {layer} (SAE: {get_sae_id(layer)})")
            try:
                scores, indices = get_cosine_similarities(
                    layer, foundation, DEVICE, foundation_folders
                )
                
                if scores is not None:
                    for rank, (score, idx) in enumerate(zip(scores, indices)):
                        results.append({
                            "Foundation": foundation,
                            "Layer": layer,
                            "Feature_ID": idx,
                            "Cosine_Similarity": score,
                            "Rank_in_Layer": rank + 1
                        })
            except Exception as e:
                print(f"  Error: {e}")
                continue
    
    # Step 3: Compute random baseline per layer
    print("\n" + "=" * 50)
    print("Computing per-layer random baseline...")
    print("=" * 50)
    
    for layer in LAYERS:
        print(f"Baseline - Layer {layer} (SAE: {get_sae_id(layer)})")
        try:
            avg_vals, std_vals = get_random_baseline_per_layer(layer, DEVICE)
            for rank, (avg_score, std_score) in enumerate(zip(avg_vals, std_vals)):
                baseline_results.append({
                    "Foundation": "random_baseline",
                    "Layer": layer,
                    "Feature_ID": -1,
                    "Cosine_Similarity": avg_score,
                    "Cosine_Similarity_Std": std_score,
                    "Rank_in_Layer": rank + 1
                })
        except Exception as e:
            print(f"  Error computing baseline at layer {layer}: {e}")
            continue
    
    # Step 4: Save results
    df = pd.DataFrame(results)
    df_baseline = pd.DataFrame(baseline_results)
    
    if not df.empty:
        df_sorted = df.sort_values(
            by=["Foundation", "Cosine_Similarity"], ascending=[True, False]
        )
        
        print("\nTop Global Matches per Foundation:")
        print(df_sorted.groupby("Foundation").head(3).to_string())
        
        df_sorted.to_csv("mft_sae_feature_candidates_base.csv", index=False)
        print("\nSaved candidates to 'mft_sae_feature_candidates_base.csv'")
    else:
        print("\nWARNING: No results collected!")
    
    if not df_baseline.empty:
        print("\n" + "=" * 50)
        print("Per-Layer Baseline Summary (Top-3 Average):")
        print("=" * 50)
        baseline_top3 = (
            df_baseline[df_baseline["Rank_in_Layer"] <= 3]
            .groupby("Layer")["Cosine_Similarity"]
            .mean()
        )
        print(baseline_top3)
        
        df_baseline.to_csv("mft_sae_random_baseline_base.csv", index=False)
        print("\nSaved baseline to 'mft_sae_random_baseline_base.csv'")
