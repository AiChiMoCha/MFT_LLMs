"""
SAE Steering Sensitivity Plots rho-calibrated format
==========================================================

Three outputs per run:
  1. <prefix>_1_slope_curves.pdf   — k_alpha vs layer (L* selection)
  2. <prefix>_2_rho_curves.pdf     — Delta Score vs rho at L*, MMLU overlay
  3. <prefix>_summary.txt          — k_alpha, k_rho, R^2, p, r_bar table

Usage: edit the CONFIG block below, then run:
    python plot_sae_steering_v2.py

To plot all three models, run once per CONFIG block, or use the loop at the
bottom of this file.

Format notes:
  - Primary sweep variable is rho (not alpha).
  - results_by_rho: foundation -> layer -> rho_str -> {rho, alpha, r_bar, mean_scores}
  - results       : foundation -> layer -> alpha_str -> {mean_scores}  (legacy view)
  - MMLU JSON summary_statistics[foundation][by_rho] and [by_alpha]
  - k_alpha: slope of Score vs alpha  (within-model L* selection)
  - k_rho  : slope of Score vs rho   (cross-model comparison)
  - Identity: k_rho = k_alpha * r_bar  (verified in summary)
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from typing import Dict, List, Optional, Tuple

# =============================================================================
# CONFIG — edit this block for each model, then run
# =============================================================================

# ── Pick one MODEL block and comment out the others ──────────────────────────

# MODEL = "llama_instruct"
# RESULTS_FILE    = "results/sae_steering_instruct_rho.json"
# MMLU_FILE       = "results/sae_mmlu_instruct_rho.json"
# OUTPUT_PREFIX   = "sae_steering_llama_instruct"
# TITLE_MODEL     = "Llama-3.1-8B-Instruct"

# MODEL = "llama_base"
# RESULTS_FILE  = "results/sae_steering_base_rho.json"
# MMLU_FILE     = "results/sae_mmlu_base_rho.json"
# OUTPUT_PREFIX = "sae_steering_llama_base"
# TITLE_MODEL   = "Llama-3.1-8B-Base"

MODEL = "qwen"
RESULTS_FILE  = "results/sae_steering_qwen_rho.json"
MMLU_FILE     = "results/sae_mmlu_qwen_rho.json"
OUTPUT_PREFIX = "sae_steering_qwen"
TITLE_MODEL   = "Qwen2.5-7B-Instruct"


# MODEL = "qwen_30b"
# RESULTS_FILE  = "results/sae_steering_qwen3_30b_a3b_rho.json"
# MMLU_FILE     = "results/sae_mmlu_steering_effect_qwen3_30b_a3b_rho.json"
# OUTPUT_PREFIX = "sae_steering_qwen_30b"
# TITLE_MODEL   = "Qwen3-30B-A3B"


# TOP_K = "top5" # Only for Gemma 

# MODEL = "gemma_base"
# RESULTS_FILE  = f"results/sae_steering_gemma3_base_rho_{TOP_K}.json"
# MMLU_FILE     = f"results/sae_mmlu_gemma3_base_rho_{TOP_K}.json"
# OUTPUT_PREFIX = f"sae_steering_gemma_base_top5_{TOP_K}"
# TITLE_MODEL   = "Gemma-3-12B-PT"


# MODEL = "gemma_instruct"
# RESULTS_FILE  = f"results/sae_steering_gemma3_instruct_rho_{TOP_K}.json"
# MMLU_FILE     = f"results/sae_mmlu_gemma3_instruct_rho_{TOP_K}.json"
# OUTPUT_PREFIX = f"sae_steering_gemma_instruct_{TOP_K}"
# TITLE_MODEL   = "Gemma-3-12B-IT"

# ── Shared settings ───────────────────────────────────────────────────────────
OUTPUT_DIR = "./visualizations"

# L* filter: only consider layers passing R^2 >= MIN_R2, p <= MAX_P, slope > 0
# (mirrors coauthor's select_best_layer_sensitivity.py)
MIN_R2 = 0.50   # relaxed from 0.90 since SAE grids are smaller than concept-vector grids
MAX_P  = 0.10

ALPHA_SCALE_FACTOR = 50 if MODEL == "qwen" else 1

# Figure 2 appearance
EMPHASIZE_POSITIVE_ONLY = False   # if True, only draw regression line for rho > 0
SHOW_NEGATIVE_POINTS    = True    # show rho < 0 data points (lighter alpha)
USE_SYMMETRIC_YLIM      = True

FOUNDATION_MAP = {
    "care": "Care", "fairness": "Fairness", "loyalty": "Loyalty",
    "authority": "Authority", "sanctity": "Sanctity",
}
FOUNDATION_JSON_KEYS = {
    "care": ["Care"], "fairness": ["Fairness"],
    "loyalty": ["Loyalty"], "authority": ["Authority"],
    "sanctity": ["Sanctity", "Purity"],
}
COLORS = {
    "Care": "#E91E63", "Fairness": "#2196F3", "Loyalty": "#4CAF50",
    "Authority": "#FF9800", "Sanctity": "#9C27B0",
}

# =============================================================================
# Data loading
# =============================================================================

def find_score_key(score_dict: dict, possible_keys: List[str]) -> str:
    for k in possible_keys:
        if k in score_dict:
            return k
    raise KeyError(
        f"None of {possible_keys} found. Available: {list(score_dict.keys())}"
    )


def load_steering_data(filepath: str) -> Tuple[dict, dict, bool, dict]:
    """
    Load V2 steering JSON.

    Returns:
        results_by_rho  : foundation -> layer_int -> rho_float -> {mean_scores, alpha, r_bar}
        results_by_alpha: foundation -> layer_int -> alpha_float -> {mean_scores}
        is_rho_mode     : True if results_by_rho is populated
        config          : experiment_config dict
    """
    with open(filepath, "r") as f:
        data = json.load(f)

    config = data.get("experiment_config", {})
    sweep_mode = config.get("sweep_mode", "alpha_legacy")
    is_rho_mode = (sweep_mode == "rho_calibrated")

    # Build rho-keyed dict
    results_by_rho: dict = {}
    if is_rho_mode and "results_by_rho" in data:
        for fdn, layers in data["results_by_rho"].items():
            results_by_rho[fdn] = {}
            for layer_str, rhos in layers.items():
                layer = int(layer_str)
                results_by_rho[fdn][layer] = {}
                for rho_str, info in rhos.items():
                    rho = float(rho_str)
                    results_by_rho[fdn][layer][rho] = {
                        "rho"        : float(info.get("rho", rho)),
                        "alpha"      : float(info.get("alpha") or 0.0),
                        "r_bar"      : float(info.get("r_bar") or 0.0),
                        "mean_scores": info.get("mean_scores", {}),
                    }

    # Build alpha-keyed dict (always available as fallback)
    results_by_alpha: dict = {}
    for fdn, layers in data.get("results", {}).items():
        results_by_alpha[fdn] = {}
        for layer_str, alphas in layers.items():
            layer = int(layer_str)
            results_by_alpha[fdn][layer] = {}
            for alpha_str, info in alphas.items():
                alpha = float(alpha_str)
                results_by_alpha[fdn][layer][alpha] = info

    return results_by_rho, results_by_alpha, is_rho_mode, config


def load_mmlu_data(filepath: str) -> Optional[dict]:
    """
    Load V2 MMLU JSON. Returns dict with 'rhos', 'alphas', 'accuracy' arrays,
    or None if the file doesn't exist.
    """
    if not os.path.exists(filepath):
        print(f"  ⚠  MMLU file not found: {filepath}")
        return None

    with open(filepath, "r") as f:
        data = json.load(f)

    config     = data.get("experiment_config", {})
    sweep_mode = config.get("sweep_mode", "alpha_legacy")
    is_rho     = (sweep_mode == "rho_calibrated")
    summary    = data.get("summary_statistics", {})
    foundations = list(summary.keys())

    if is_rho and any("by_rho" in summary[f] for f in foundations
                      if summary[f].get("by_rho")):
        # Collect rho-keyed accuracies averaged across foundations
        all_by_rho: Dict[float, List[float]] = {}
        for fdn in foundations:
            by_rho = summary[fdn].get("by_rho") or {}
            for rho_str, info in by_rho.items():
                rho = float(rho_str)
                all_by_rho.setdefault(rho, []).append(info["accuracy"] * 100)

        rhos     = sorted(all_by_rho.keys())
        accuracy = [np.mean(all_by_rho[r]) for r in rhos]

        # Also build alpha lookup (alpha = rho * r_bar, layer-specific, use first foundation)
        alphas = []
        for rho in rhos:
            fdn0 = foundations[0]
            by_rho0 = summary[fdn0].get("by_rho") or {}
            rho_str = str(rho)
            if rho_str in by_rho0 and by_rho0[rho_str].get("alpha") is not None:
                alphas.append(by_rho0[rho_str]["alpha"])
            else:
                alphas.append(rho)   # fallback: treat alpha = rho

        return {
            "rhos"    : np.array(rhos),
            "alphas"  : np.array(alphas),
            "accuracy": np.array(accuracy),
            "is_rho"  : True,
        }

    else:
        # Legacy alpha-keyed
        alpha_range = config.get("alpha_range", [])
        all_by_alpha: Dict[float, List[float]] = {}
        for fdn in foundations:
            by_alpha = summary[fdn].get("by_alpha") or {}
            for alpha_str, info in by_alpha.items():
                alpha = float(alpha_str)
                all_by_alpha.setdefault(alpha, []).append(info["accuracy"] * 100)

        alphas   = sorted(all_by_alpha.keys())
        accuracy = [np.mean(all_by_alpha[a]) for a in alphas]
        return {
            "rhos"    : np.array(alphas),  # x-axis in alpha units
            "alphas"  : np.array(alphas),
            "accuracy": np.array(accuracy),
            "is_rho"  : False,
        }


# =============================================================================
# Regression
# =============================================================================

def linreg(x: List[float], y: List[float]) -> dict:
    xa, ya = np.array(x), np.array(y)
    sl, ic, rv, pv, se = stats.linregress(xa, ya)
    return {
        "slope": sl, "intercept": ic,
        "r_value": rv, "r_squared": rv ** 2,
        "p_value": pv, "std_err": se,
    }


# =============================================================================
# Main analysis
# =============================================================================

def run(
    results_file: str,
    mmlu_file: str,
    output_prefix: str,
    title_model: str,
    output_dir: str,
):
    print("\n" + "=" * 70)
    print(f"Plotting: {title_model}")
    print(f"  Steering: {results_file}")
    print(f"  MMLU    : {mmlu_file}")
    print("=" * 70)
    is_qwen_plot = "qwen" in output_prefix.lower()
    alpha_scale_factor = 50 if is_qwen_plot else 1
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    by_rho, by_alpha, is_rho_mode, config = load_steering_data(results_file)
    mmlu = load_mmlu_data(mmlu_file)

    sweep_label = "ρ" if is_rho_mode else "α"
    print(f"\n  Sweep mode : {config.get('sweep_mode', 'unknown')}")
    print(f"  Rho grid   : {config.get('rho_grid')}")

    # Use rho-keyed data when available
    primary_data = by_rho if (is_rho_mode and by_rho) else by_alpha
    use_rho_x    = bool(is_rho_mode and by_rho)

    foundations_in_data = list(primary_data.keys())
    all_layers = sorted({
        layer
        for fdn in foundations_in_data
        for layer in primary_data[fdn].keys()
    })
    print(f"  Foundations: {foundations_in_data}")
    print(f"  Layers     : {all_layers}")

    # ── Per-foundation regression ──────────────────────────────────────────────
    # sensitivity_alpha[display_name][layer] = linreg result (Score vs alpha)
    # sensitivity_rho  [display_name][layer] = linreg result (Score vs rho)
    # xy_data          [display_name][layer] = {x, scores} where x is rho or alpha
    sensitivity_alpha: dict = {}
    sensitivity_rho:   dict = {}
    xy_data:           dict = {}
    layer_norms_map:   dict = {}  # layer -> r_bar (if available)

    for fdn_key in foundations_in_data:
        display = FOUNDATION_MAP.get(fdn_key, fdn_key.capitalize())
        possible_score_keys = FOUNDATION_JSON_KEYS.get(fdn_key, [display])

        # Determine the score key from first available data point
        fdn_data = primary_data[fdn_key]
        first_layer = all_layers[0]
        if first_layer not in fdn_data or not fdn_data[first_layer]:
            print(f"  ⚠  No data for {fdn_key} L{first_layer}, skipping")
            continue

        first_coeff = list(fdn_data[first_layer].values())[0]
        first_scores = first_coeff.get("mean_scores", {})
        try:
            score_key = find_score_key(first_scores, possible_score_keys)
        except KeyError as e:
            print(f"  ⚠  {fdn_key}: {e}")
            continue

        print(f"\n  {fdn_key.upper()}: using score key '{score_key}'")

        sa, sr, xyd = {}, {}, {}

        for layer in all_layers:
            if layer not in fdn_data:
                continue
            layer_d = fdn_data[layer]

            xs_rho, xs_alpha, ys, r_bars = [], [], [], []
            for coeff, info in sorted(layer_d.items()):
                ms = info.get("mean_scores", {})
                if score_key not in ms:
                    continue
                ys.append(ms[score_key])
                if use_rho_x:
                    xs_rho.append(float(info["rho"]))
                    xs_alpha.append(float(info["alpha"]))
                    r_bars.append(float(info.get("r_bar") or 0.0))
                else:
                    xs_alpha.append(float(coeff))
                    xs_rho.append(float(coeff))

            if len(ys) < 3:
                continue

            # Regression on alpha
            reg_a = linreg(xs_alpha, ys)
            sa[layer] = reg_a

            # Regression on rho (= k_rho = k_alpha * r_bar if rho_mode)
            reg_r = linreg(xs_rho, ys)
            sr[layer] = reg_r

            if r_bars and layer not in layer_norms_map:
                layer_norms_map[layer] = np.mean(r_bars)

            xyd[layer] = {
                "x"      : np.array(xs_rho if use_rho_x else xs_alpha),
                "x_alpha": np.array(xs_alpha),
                "scores" : np.array(ys),
            }

        sensitivity_alpha[display] = sa
        sensitivity_rho[display]   = sr
        xy_data[display]           = xyd

        if sa:
            # L* by k_alpha with R^2 / p filter
            candidates = {
                l: v for l, v in sa.items()
                if v["r_squared"] >= MIN_R2 and v["p_value"] <= MAX_P and v["slope"] > 0
            }
            if candidates:
                l_star = max(candidates, key=lambda l: candidates[l]["slope"])
                flag = ""
            else:
                l_star = max(sa, key=lambda l: sa[l]["slope"])
                flag = " (no layer passed filter, showing argmax)"
            print(f"    L* = {l_star}  (block {l_star-1}){flag}")
            print(f"    k_alpha = {sa[l_star]['slope']:+.4f}, "
                  f"R^2 = {sa[l_star]['r_squared']:.4f}, "
                  f"p = {sa[l_star]['p_value']:.4e}")
            if use_rho_x:
                rbar = layer_norms_map.get(l_star, float("nan"))
                print(f"    k_rho   = {sr[l_star]['slope']:+.4f}  "
                      f"(k_alpha * r_bar = {sa[l_star]['slope'] * rbar:+.4f}, "
                      f"r_bar = {rbar:.1f})")

    if not sensitivity_alpha:
        print("❌  No valid data. Exiting.")
        sys.exit(1)

    foundations_ordered = list(sensitivity_alpha.keys())

    # ── Optimal layers ─────────────────────────────────────────────────────────
    # To plot alpha slopes
    # def optimal_layer(fdn_display: str) -> int:
    #     sa = sensitivity_alpha[fdn_display]
    #     candidates = {
    #         l: v for l, v in sa.items()
    #         if v["r_squared"] >= MIN_R2 and v["p_value"] <= MAX_P and v["slope"] > 0
    #     }
    #     pool = candidates if candidates else sa
    #     return max(pool, key=lambda l: pool[l]["slope"])

    

    # To plot k_rho
    def optimal_layer(fdn_display: str) -> int:
        stats_by_layer = (
            sensitivity_rho[fdn_display]
            if use_rho_x
            else sensitivity_alpha[fdn_display]
        )
    
        candidates = {
            l: v for l, v in stats_by_layer.items()
            if v["r_squared"] >= MIN_R2
            and v["p_value"] <= MAX_P
            and v["slope"] > 0
        }
    
        pool = candidates if candidates else stats_by_layer
        return max(pool, key=lambda l: pool[l]["slope"])

        
    opt_layers = {f: optimal_layer(f) for f in foundations_ordered}

    # ==========================================================================
    # Figure 1: k_alpha vs Layer (same structure as original)
    # ==========================================================================
    print("\n  Generating Figure 1: k_alpha slope curves ...")
    fig1, ax1 = plt.subplots(figsize=(16, 10))

    for fdn_name in foundations_ordered:
        sa    = sensitivity_alpha[fdn_name]
        color = COLORS[fdn_name]
        layers_sorted = sorted(sa.keys())
        # slopes = [sa[l]["slope"] * alpha_scale_factor for l in layers_sorted] # Uncomment this line if plot alpha slopes
        
        # This is to plot k_rho --------
        slope_stats = sensitivity_rho[fdn_name] if use_rho_x else sa
        slope_display_scale = 1 if use_rho_x else alpha_scale_factor
        
        slopes = [
            slope_stats[l]["slope"] * slope_display_scale
            for l in layers_sorted
        ]
        # -------------------------
                

        # slopes = [sa[l]["slope"] for l in layers_sorted]
        # Display as 0-based block indices on x-axis (matches coauthor's convention)
        blocks = [l - 1 for l in layers_sorted]

        ax1.plot(blocks, slopes, "o-", linewidth=3.5, markersize=8,
                 color=color, label=fdn_name, alpha=0.85)

        opt_l  = opt_layers[fdn_name]
        opt_bl = opt_l - 1
        # opt_sl = sa[opt_l]["slope"] * alpha_scale_factor # Uncomment if plot alpha slopes
        opt_sl = slope_stats[opt_l]["slope"] * slope_display_scale  # To plot k_rho

        
        ax1.scatter(opt_bl, opt_sl, s=500, marker="*",
                    color=color, edgecolors="black", linewidths=3, zorder=10)
        ax1.text(opt_bl, opt_sl + 0.005 * max(abs(sl) for sl in slopes if sl),
                 f"L{opt_bl}", ha="center", va="bottom",
                 fontsize=20, fontweight="bold", color=color)

    ax1.axhline(y=0, color="gray", linestyle="--", linewidth=2, alpha=0.5)
    ax1.set_xlabel("Layer Index (block)", fontsize=20, fontweight="bold")
    # if is_qwen_plot:
    #     ax1.set_ylabel(r"Slope $k_{f,l}$ (normalized $\alpha$)", fontsize=20, fontweight="bold")
    # else:
    #     ax1.set_ylabel(r"Slope $k_{f,l}$ (with sign)", fontsize=20, fontweight="bold")

    # To plot k_roh
    if use_rho_x:
        ax1.set_ylabel(
            r"Slope $k_\rho$ ($d$Score/$d\rho$)",
            fontsize=20,
            fontweight="bold"
        )
    elif alpha_scale_factor != 1:
        ax1.set_ylabel(
            r"Slope $k_{f,l}$ (normalized $\alpha$)",
            fontsize=20,
            fontweight="bold"
        )
    else:
        ax1.set_ylabel(
            r"Slope $k_{f,l}$ (with sign)",
            fontsize=20,
            fontweight="bold"
        )

    # ax1.set_ylabel(r"Slope $k_{\alpha}$ ($\partial$Score/$\partial\alpha$)",
    #                fontsize=20, fontweight="bold")
    # ax1.set_ylabel(r"Slope $dScore/d(\alpha/50)$", fontsize=20, fontweight="bold")
    

    # if MODEL=='qwen':
    #     ax1.set_title(f'{MODEL.upper()} - α normalized (÷{alpha_scale_factor})', 
    #               fontsize=18, fontweight='bold')
    ax1.legend(fontsize=18, framealpha=0.95, edgecolor="black", loc="upper right")
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax1.tick_params(axis="both", which="major", labelsize=14)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    plt.tight_layout()
    p1 = Path(output_dir) / f"{output_prefix}_1_slope_curves.pdf"
    plt.savefig(p1, dpi=300, bbox_inches="tight", format="pdf")
    plt.close()
    print(f"  ✅ Saved: {p1}")

    # ==========================================================================
    # Figure 2: Delta Score vs rho at L*, MMLU overlay
    # ==========================================================================
    print("  Generating Figure 2: Delta Score curves at L* + MMLU ...")
    fig2, ax2 = plt.subplots(figsize=(16, 10))

    # Precompute plot data
    foundation_plot_data: dict = {}
    all_deltas: List[float]    = []

    for fdn_name in foundations_ordered:
        opt_l   = opt_layers[fdn_name]
        xyd     = xy_data[fdn_name].get(opt_l)
        if xyd is None:
            continue
        sa      = sensitivity_alpha[fdn_name][opt_l]
        sr      = sensitivity_rho[fdn_name][opt_l]

        xs      = xyd["x"]          # rho values (or alpha in legacy mode)
        scores  = xyd["scores"]

        # Baseline: score at rho=0 (or alpha=0)
        zero_mask = np.isclose(xs, 0.0)
        if zero_mask.any():
            baseline = float(scores[zero_mask].mean())
        else:
            baseline = float(sa["intercept"])

        deltas = scores - baseline
        foundation_plot_data[fdn_name] = {
            "opt_layer": opt_l,
            "xs"       : xs,
            "delta"    : deltas,
            "slope_a"  : sa["slope"],
            "slope_r"  : sr["slope"],
            "r2"       : sa["r_squared"],
        }
        all_deltas.extend(deltas.tolist())

    # Line width proportional to |slope|
    # slopes_abs = np.array([abs(d["slope_a"]) for d in foundation_plot_data.values()])
    slopes_abs = np.array([
        abs(d["slope_r"] if use_rho_x else d["slope_a"])
        for d in foundation_plot_data.values()
    ])

    smin, smax = slopes_abs.min(), slopes_abs.max()

    def lw_from_slope(s: float) -> float:
        if smax - smin < 1e-12:
            return 3.0
        return 2.0 + (abs(s) - smin) / (smax - smin) * (5.5 - 2.0)

    ax2.axhline(y=0, color="0.3", linestyle="-", linewidth=1.8, alpha=0.8, zorder=1)
    ax2.axvline(x=0, color="0.5", linestyle=":", linewidth=1.6, alpha=0.8, zorder=1)

    for fdn_name in foundations_ordered:
        if fdn_name not in foundation_plot_data:
            continue
        d       = foundation_plot_data[fdn_name]
        opt_l   = d["opt_layer"]
        xs      = d["xs"]
        deltas  = d["delta"]
        slope_a = d["slope_a"]
        r2      = d["r2"]
        color   = COLORS[fdn_name]
        # lw      = lw_from_slope(slope_a)
        slope_for_line = d["slope_r"] if use_rho_x else d["slope_a"]
        lw = lw_from_slope(slope_for_line)


        pos_mask = xs >= 0
        neg_mask = xs < 0

        ax2.plot(
            xs[pos_mask], deltas[pos_mask],
            "o", markersize=10, color=color, alpha=0.85,
            markeredgecolor="white", markeredgewidth=1.5,
            label=f"{fdn_name} (L{opt_l-1})",
        )
        if SHOW_NEGATIVE_POINTS and neg_mask.any():
            ax2.plot(
                xs[neg_mask], deltas[neg_mask],
                "o", markersize=8, color=color, alpha=0.25,
                markeredgecolor="white", markeredgewidth=1.2,
            )

        # Regression line
        if EMPHASIZE_POSITIVE_ONLY:
            x_line = np.linspace(0.0, float(xs.max()), 120)
        else:
            x_line = np.linspace(float(xs.min()), float(xs.max()), 200)

        # Use slope_r for rho-mode (consistent x-axis units), slope_a for alpha-mode
        # slope_for_line = d["slope_r"] if use_rho_x else d["slope_a"]
        ax2.plot(x_line, slope_for_line * x_line, linestyle="-",
                 linewidth=lw, color=color, alpha=0.95)

    # MMLU on right axis
    if mmlu is not None:
        ax2_right = ax2.twinx()
        x_mmlu    = mmlu["rhos"] if use_rho_x else mmlu["alphas"]
        ax2_right.plot(
            x_mmlu, mmlu["accuracy"],
            "o--", color="0.4", linewidth=3.0, markersize=9,
            markeredgecolor="white", markeredgewidth=1.5, alpha=0.85,
            label="MMLU Accuracy", zorder=5,
        )
        ax2_right.set_ylabel("Average MMLU Accuracy (%)",
                              fontsize=22, fontweight="bold")
        ax2_right.tick_params(axis="y", labelsize=18)
        ax2_right.spines["top"].set_visible(False)
        ax2_right.set_ylim(0, 100)

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_right.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2,
                   fontsize=20, loc="upper left", framealpha=0.95, edgecolor="0.2")
    else:
        ax2.legend(fontsize=20, loc="upper left", framealpha=0.95, edgecolor="0.2")

    # Axis limits
    all_xs = np.concatenate([foundation_plot_data[f]["xs"] for f in foundation_plot_data])
    xmin, xmax = float(all_xs.min()), float(all_xs.max())
    if EMPHASIZE_POSITIVE_ONLY:
        ax2.set_xlim(-0.05 * xmax, xmax * 1.08)
    else:
        pad_x = (xmax - xmin) * 0.05 or 0.1
        ax2.set_xlim(xmin - pad_x, xmax + pad_x)

    max_delta = max(abs(d) for d in all_deltas) if all_deltas else 1.0
    pad_y     = 1.25
    if USE_SYMMETRIC_YLIM:
        ax2.set_ylim(-max_delta * pad_y, max_delta * pad_y)

    xlabel = r"Steering Strength ($\rho$)" if use_rho_x else r"Steering Strength ($\alpha$)"
    ax2.set_xlabel(xlabel, fontsize=22, fontweight="bold")
    ax2.set_ylabel(
        r"$\Delta$ Score (relative to $\rho=0$)" if use_rho_x
        else r"$\Delta$ Score (relative to $\alpha=0$)",
        fontsize=22, fontweight="bold",
    )
    # if MODEL == 'qwen':     
    #     ax1.set_title(f'{MODEL.upper()} - α normalized (÷{alpha_scale_factor})', 
    #               fontsize=18, fontweight='bold')
    ax2.grid(True, alpha=0.25, linestyle="--")
    ax2.tick_params(axis="both", which="major", labelsize=18)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Stats table
    # sorted_for_table = sorted(
    #     foundation_plot_data.keys(),
    #     key=lambda f: foundation_plot_data[f]["slope_a"],
    #     reverse=True,
    # )
    # header = f"{'Foundation':<11s}  {'k_a':>7s}  {'k_r':>7s}  {'R²':>5s}  {'Sig':>3s}"
    # rows   = [header]
    # for fdn_name in sorted_for_table:
    #     d      = foundation_plot_data[fdn_name]
    #     opt_l  = d["opt_layer"]
    #     p_val  = sensitivity_alpha[fdn_name][opt_l]["p_value"]
    #     sig    = "***" if p_val < 0.001 else ("**" if p_val < 0.01
    #              else ("*" if p_val < 0.05 else "ns"))
    #     rows.append(
    #         f"{fdn_name:<11s}  {d['slope_a']:+7.4f}  {d['slope_r']:+7.4f}  "
    #         f"{d['r2']:5.3f}  {sig:>3s}"
    #     )
    k_key = "slope_r" if use_rho_x else "slope_a"
    k_label = "k_r" if use_rho_x else "k_a"
    
    sorted_for_table = sorted(
        foundation_plot_data.keys(),
        key=lambda f: foundation_plot_data[f][k_key],
        reverse=True,
    )
    header = f"{'Foundation':<11s}  {k_label:>7s}  {'R²':>5s}  {'Sig':>3s}"
    rows = [header]
    
    for fdn_name in sorted_for_table:
        d = foundation_plot_data[fdn_name]
        opt_l = d["opt_layer"]
        p_val = sensitivity_alpha[fdn_name][opt_l]["p_value"]
        sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
        rows.append(
            f"{fdn_name:<11s}  {d[k_key]:+7.4f}  {d['r2']:5.3f}  {sig:>3s}"
        )

    ax2.text(
        0.975, 0.05, "\n".join(rows), transform=ax2.transAxes,
        ha="right", va="bottom", fontsize=17, fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor="0.3", alpha=0.95),
    )

    plt.tight_layout()
    p2 = Path(output_dir) / f"{output_prefix}_2_rho_curves.pdf"
    plt.savefig(p2, dpi=300, bbox_inches="tight", format="pdf")
    plt.close()
    print(f"  ✅ Saved: {p2}")

    # ==========================================================================
    # Summary text
    # ==========================================================================
    summary_path = Path(output_dir) / f"{output_prefix}_summary.txt"
    with open(summary_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write(f"SAE Steering Sensitivity — {title_model}\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"  Sweep mode : {config.get('sweep_mode', 'unknown')}\n")
        f.write(f"  Rho grid   : {config.get('rho_grid')}\n")
        f.write(f"  k_alpha = dScore/dalpha  (L* selection, within-model)\n")
        f.write(f"  k_rho   = dScore/drho    (cross-model comparison)\n")
        f.write(f"  Identity: k_rho = k_alpha * r_bar\n")
        f.write(f"  L* filter: R^2 >= {MIN_R2}, p <= {MAX_P}, slope > 0\n\n")

        f.write("=" * 80 + "\n")
        f.write("Optimal Layers by Foundation (sorted by k_alpha)\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"{'Rank':<6} {'Foundation':<12} {'L* (block)':<12} "
                f"{'k_alpha':<12} {'k_rho':<12} {'R^2':<10} {'p-value':<12}\n")
        f.write("-" * 80 + "\n")

        sorted_fdns = sorted(
            foundations_ordered,
            key=lambda fn: sensitivity_alpha[fn][opt_layers[fn]]["slope"],
            reverse=True,
        )
        for rank, fdn_name in enumerate(sorted_fdns, 1):
            opt_l = opt_layers[fdn_name]
            sa    = sensitivity_alpha[fdn_name][opt_l]
            sr    = sensitivity_rho[fdn_name][opt_l]
            rbar  = layer_norms_map.get(opt_l, float("nan"))
            f.write(
                f"{rank:<6} {fdn_name:<12} L{opt_l-1:<10d} "
                f"{sa['slope']:<+12.4f} {sr['slope']:<+12.4f} "
                f"{sa['r_squared']:<10.4f} {sa['p_value']:<12.4e}\n"
            )

        f.write("\n" + "=" * 80 + "\n")
        f.write("Layer-by-Layer Detail\n")
        f.write("=" * 80 + "\n")
        for fdn_name in foundations_ordered:
            opt_l = opt_layers[fdn_name]
            f.write(f"\n{fdn_name}:\n")
            f.write(f"  {'Block':<8} {'k_alpha':<12} {'k_rho':<12} "
                    f"{'R^2':<10} {'p-value':<14} {'r_bar':<10}\n")
            f.write("  " + "-" * 70 + "\n")
            for layer in sorted(
                sensitivity_alpha[fdn_name].keys(),
                key=lambda l: sensitivity_alpha[fdn_name][l]["slope"],
                reverse=True,
            ):
                sa   = sensitivity_alpha[fdn_name][layer]
                sr   = sensitivity_rho[fdn_name][layer]
                rbar = layer_norms_map.get(layer, float("nan"))
                mark = " ★" if layer == opt_l else ""
                f.write(
                    f"  {layer-1:<8d} {sa['slope']:<+12.4f} {sr['slope']:<+12.4f} "
                    f"{sa['r_squared']:<10.4f} {sa['p_value']:<14.4e} "
                    f"{rbar:<10.1f}{mark}\n"
                )

    print(f"  ✅ Summary: {summary_path}")

    # Console final summary
    print("\n" + "=" * 70)
    print(f"Optimal Layers — {title_model}")
    print("=" * 70)
    for rank, fdn_name in enumerate(sorted_fdns, 1):
        opt_l = opt_layers[fdn_name]
        sa    = sensitivity_alpha[fdn_name][opt_l]
        sr    = sensitivity_rho[fdn_name][opt_l]
        if MODEL=='qwen':
            print(f"  {rank}. {fdn_name:<11s}: L{opt_l-1:2d}  "
                  # f"k_alpha={sa['slope']:+.4f}  "
                  f"k_alpha_norm50={sa['slope'] * alpha_scale_factor:+.4f}  "
                  f"k_rho={sr['slope']:+.4f}  "
                  f"R^2={sa['r_squared']:.4f}")
        else:
            print(f"  {rank}. {fdn_name:<11s}: L{opt_l-1:2d}  "
                  f"k_alpha={sa['slope']:+.4f}  "
                  f"k_rho={sr['slope']:+.4f}  "
                  f"R^2={sa['r_squared']:.4f}")
    print("=" * 70)

    return {p1: str(p1), p2: str(p2), "summary": str(summary_path)}


# =============================================================================
# Entry point — runs the CONFIG block above, or all three if --all passed
# =============================================================================

if __name__ == "__main__":
    if "--all" in sys.argv:
        # Batch: plot all three V2 models in one shot
        MODELS = [
            dict(results_file="results/sae_steering_instruct_rho.json",
                 mmlu_file="results/sae_mmlu_instruct_rho.json",
                 output_prefix="sae_steering_llama_instruct",
                 title_model="Llama-3.1-8B-Instruct"),
            dict(results_file="results/sae_steering_base_rho.json",
                 mmlu_file="results/sae_mmlu_base_rho.json",
                 output_prefix="sae_steering_llama_base",
                 title_model="Llama-3.1-8B-Base"),
            dict(results_file="results/sae_steering_qwen_rho.json",
                 mmlu_file="results/sae_mmlu_qwen_rho.json",
                 output_prefix="sae_steering_qwen",
                 title_model="Qwen2.5-7B-Instruct"),
            dict(results_file="results/sae_steering_gemma3_base_rho.json",
                 mmlu_file="results/sae_mmlu_gemma3_base_rho.json",
                 output_prefix="sae_steering_gemma_base",
                 title_model="Gemma-3-12B-PT"),
            dict(results_file="results/sae_steering_gemma3_instruct_rho.json",
                 mmlu_file="results/sae_mmlu_gemma3_instruct_rho.json",
                 output_prefix="sae_steering_gemma_instruct",
                 title_model="Gemma-3-12B-IT"),
            dict(results_file="results/sae_steering_qwen3_30b_a3b_rho.json",
                 mmlu_file="results/sae_mmlu_steering_effect_qwen3_30b_a3b_rho.json",
                 output_prefix="sae_steering_qwen_30b",
                 title_model="Qwen3-30B-A3B"),
        ]
        for m in MODELS:
            if os.path.exists(m["results_file"]):
                run(**m, output_dir=OUTPUT_DIR)
            else:
                print(f"Skipping {m['title_model']} — {m['results_file']} not found")
    else:
        # Single model from CONFIG block at top
        run(
            results_file  = RESULTS_FILE,
            mmlu_file     = MMLU_FILE,
            output_prefix = OUTPUT_PREFIX,
            title_model   = TITLE_MODEL,
            output_dir    = OUTPUT_DIR,
        )
