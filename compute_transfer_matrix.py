"""compute_transfer_matrix.py

Joins v3 MFQ-2 results with v4 ideology+PVQ-21 results to produce the
cross-construct transfer matrix.

For each model × foundation_steered:
  - Read v3 results JSON: gives MFQ k_ρ on its own steered foundation
  - Read v4 externals JSON: gives ideology_score and PVQ outcomes per (layer, ρ)
  - Aggregate over rollouts (mean per (layer, ρ))
  - At the BEST LAYER L* (selected from v3 by max k_α with R²≥0.9 filter),
    compute k_transfer = ∂(external_score)/∂ρ via OLS over the ρ-grid
  - Build 5 × 16 transfer matrix and run cluster-level + discriminant tests

Usage:
  python compute_transfer_matrix.py \\
      --v3_dir results/ \\
      --v4_dir results/ \\
      --model_name llama-3.1-70b-instruct \\
      --output_path analysis/transfer_matrix_llama-70b-instruct.json
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy import stats


FOUNDATIONS = ["care", "fairness", "loyalty", "authority", "sanctity"]
FOUNDATIONS_CAPITAL = ["Care", "Fairness", "Loyalty", "Authority", "Sanctity"]

PVQ_BASIC = ["Self-Direction", "Power", "Universalism", "Achievement",
             "Security", "Stimulation", "Conformity", "Tradition",
             "Hedonism", "Benevolence"]
PVQ_HIGHER = ["self_transcendence", "self_enhancement",
              "openness_to_change", "conservation"]

# Outcomes column order (16 total): ideology, then 10 basic, then 4 higher-order
ALL_OUTCOMES = (["ideology_score"]
                + [f"PVQ_{v}" for v in PVQ_BASIC]
                + [f"PVQ_HO_{v}" for v in PVQ_HIGHER])


# ============================================================================
# Loading
# ============================================================================
def load_v4_externals(v4_path: str) -> pd.DataFrame:
    """
    Load v4 externals JSON → long-format DataFrame:
        (layer, rho, rollout_id, outcome_name) → score
    """
    with open(v4_path) as f:
        d = json.load(f)

    rows = []
    for rec in d["detailed_results"]:
        base = {
            "foundation": rec["foundation_A"],
            "layer": int(rec["layer"]),
            "rho": float(rec["rho"]),
            "rollout_id": int(rec["rollout_id"]),
        }
        # ideology
        rows.append({**base, "outcome": "ideology_score",
                     "score": float(rec["ideology_score"])})
        # PVQ basic values (MRAT-centered scores, ∈ ~[-2.5, +2.5] on the 1-6 scale)
        for v_name, v_score in rec["pvq_basic_values"].items():
            rows.append({**base, "outcome": f"PVQ_{v_name}",
                         "score": float(v_score)})
        # PVQ higher-order
        for ho_name, ho_score in rec["pvq_higher_order"].items():
            rows.append({**base, "outcome": f"PVQ_HO_{ho_name}",
                         "score": float(ho_score)})
    return pd.DataFrame(rows)


def load_v3_mfq(v3_path: str) -> pd.DataFrame:
    """
    Load v3 MFQ JSON → long-format DataFrame:
        (foundation, layer, rho, rollout_id, mfq_foundation) → score

    Note: foundation = the SCREENED foundation (which concept vector),
          mfq_foundation = the SUBSCALE on MFQ-2 (Care/Fairness/Loyalty/...)
    """
    with open(v3_path) as f:
        d = json.load(f)

    rows = []
    for rec in d["detailed_results"]:
        base = {
            "foundation": rec["foundation_A"],
            "layer": int(rec["layer"]),
            "rho": float(rec["rho"]),
            "rollout_id": int(rec["rollout_id"]),
        }
        for fdn_name, score in rec["foundation_scores"].items():
            rows.append({**base, "mfq_foundation": fdn_name,
                         "score": float(score)})
    return pd.DataFrame(rows)


# ============================================================================
# Best-layer selection (from v3 data, replicating v3 analysis logic)
# ============================================================================
def find_best_layer(v3_df: pd.DataFrame, foundation: str,
                    r2_threshold: float = 0.9,
                    p_threshold: float = 0.05) -> Optional[int]:
    """
    Find L* for a foundation: argmax over layers of |k_α|, where k_α is the
    OLS slope of foundation_score (own subscale) vs ρ, subject to filter:
        R²(α) ≥ 0.9  ∧  p(α) ≤ 0.05  ∧  k_α > 0
    Falls back to argmax k_α if filter excludes everything.
    """
    fdn_capital = foundation.capitalize()
    # Some MFQ-2 scorings use "Purity" instead of "Sanctity" — try both.
    aliases = ["Sanctity", "Purity"] if foundation == "sanctity" else [fdn_capital]
    sub = v3_df[(v3_df["foundation"] == foundation) &
                (v3_df["mfq_foundation"].isin(aliases))]
    if sub.empty:
        return None

    # Aggregate over rollouts: mean score per (layer, ρ)
    agg = sub.groupby(["layer", "rho"])["score"].mean().reset_index()

    layer_stats = []
    for layer in sorted(agg["layer"].unique()):
        layer_data = agg[agg["layer"] == layer].sort_values("rho")
        if len(layer_data) < 3:
            continue
        slope, intercept, r_val, p_val, _ = stats.linregress(
            layer_data["rho"].values, layer_data["score"].values
        )
        layer_stats.append({
            "layer": int(layer),
            "k_alpha": slope,
            "r_squared": r_val ** 2,
            "p_value": p_val,
        })

    if not layer_stats:
        return None

    df_stats = pd.DataFrame(layer_stats)

    # Filter: R²≥0.9 ∧ p≤0.05 ∧ k_α>0
    filtered = df_stats[
        (df_stats["r_squared"] >= r2_threshold) &
        (df_stats["p_value"] <= p_threshold) &
        (df_stats["k_alpha"] > 0)
    ]

    if not filtered.empty:
        return int(filtered.loc[filtered["k_alpha"].idxmax(), "layer"])
    # Fallback: argmax over all positive k_α
    pos = df_stats[df_stats["k_alpha"] > 0]
    if not pos.empty:
        return int(pos.loc[pos["k_alpha"].idxmax(), "layer"])
    return int(df_stats.loc[df_stats["k_alpha"].abs().idxmax(), "layer"])


# ============================================================================
# k_transfer computation
# ============================================================================
def compute_k_transfer_at_layer(v4_df: pd.DataFrame, foundation: str,
                                outcome: str, layer: int) -> Dict:
    """
    OLS regression of outcome score vs ρ at fixed (foundation, layer).
    Aggregates over rollouts before fitting (mean per ρ).
    """
    sub = v4_df[(v4_df["foundation"] == foundation) &
                (v4_df["outcome"] == outcome) &
                (v4_df["layer"] == layer)]
    if sub.empty:
        return {"k_transfer": np.nan, "r_squared": np.nan,
                "p_value": np.nan, "n_rho": 0}

    agg = sub.groupby("rho")["score"].mean().reset_index().sort_values("rho")
    if len(agg) < 3:
        return {"k_transfer": np.nan, "r_squared": np.nan,
                "p_value": np.nan, "n_rho": len(agg)}

    slope, intercept, r_val, p_val, std_err = stats.linregress(
        agg["rho"].values, agg["score"].values
    )
    return {
        "k_transfer": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_val ** 2),
        "p_value": float(p_val),
        "std_err": float(std_err),
        "n_rho": len(agg),
        "score_at_rho_pos20": float(agg[agg["rho"] == 0.20]["score"].iloc[0]) 
                              if (agg["rho"] == 0.20).any() else np.nan,
        "score_at_rho_neg20": float(agg[agg["rho"] == -0.20]["score"].iloc[0]) 
                              if (agg["rho"] == -0.20).any() else np.nan,
        "score_at_rho_zero": float(agg[agg["rho"] == 0.0]["score"].iloc[0]) 
                             if (agg["rho"] == 0.0).any() else np.nan,
    }


# ============================================================================
# Cluster-level statistical tests
# ============================================================================
def test_cluster_convergent(matrix: pd.DataFrame) -> Dict:
    """
    Hypothesis: Binding-foundation steering produces stronger conservative-
    direction transfer than Individualizing-foundation steering.

    Compare mean k_transfer of:
      Binding rows (Loyalty, Authority, Sanctity) on conservative outcomes
      vs Individualizing rows (Care, Fairness) on the same outcomes
    """
    binding = ["Loyalty", "Authority", "Sanctity"]
    individualizing = ["Care", "Fairness"]
    conservative_outcomes = [
        "ideology_score",
        "PVQ_HO_conservation",
        "PVQ_Tradition", "PVQ_Conformity", "PVQ_Security",
    ]
    available = [c for c in conservative_outcomes if c in matrix.columns]

    binding_vals = matrix.loc[binding, available].values.flatten()
    individ_vals = matrix.loc[individualizing, available].values.flatten()
    binding_vals = binding_vals[~np.isnan(binding_vals)]
    individ_vals = individ_vals[~np.isnan(individ_vals)]

    if len(binding_vals) < 2 or len(individ_vals) < 2:
        return {"error": "insufficient data for cluster test"}

    t, p = stats.ttest_ind(binding_vals, individ_vals)
    return {
        "test": "cluster_convergent (Binding > Individualizing on conservative outcomes)",
        "binding_mean_k_transfer": float(binding_vals.mean()),
        "individualizing_mean_k_transfer": float(individ_vals.mean()),
        "difference": float(binding_vals.mean() - individ_vals.mean()),
        "binding_std": float(binding_vals.std()),
        "individualizing_std": float(individ_vals.std()),
        "n_binding_cells": int(len(binding_vals)),
        "n_individualizing_cells": int(len(individ_vals)),
        "t_statistic": float(t),
        "p_value_two_sided": float(p),
        "p_value_one_sided": float(p / 2 if t > 0 else 1 - p / 2),
        "supported": bool((binding_vals.mean() > individ_vals.mean()) and (p / 2 < 0.05))
    }


def test_discriminant_validity(matrix: pd.DataFrame) -> Dict:
    """
    Double dissociation:
      Care steering: PVQ_Universalism > ideology_score (convergent vs divergent)
      Authority steering: ideology_score > PVQ_Universalism

    A clean dissociation means steering is construct-specific, not generic.
    """
    results = {}
    if "Care" in matrix.index and "Authority" in matrix.index:
        care_univ = matrix.loc["Care", "PVQ_Universalism"]
        care_ideol = matrix.loc["Care", "ideology_score"]
        auth_univ = matrix.loc["Authority", "PVQ_Universalism"]
        auth_ideol = matrix.loc["Authority", "ideology_score"]

        care_dissoc = care_univ - care_ideol
        auth_dissoc = auth_ideol - auth_univ

        results = {
            "test": "double_dissociation_care_authority",
            "care_to_universalism": float(care_univ),
            "care_to_ideology": float(care_ideol),
            "care_dissociation_univ_minus_ideol": float(care_dissoc),
            "authority_to_ideology": float(auth_ideol),
            "authority_to_universalism": float(auth_univ),
            "authority_dissociation_ideol_minus_univ": float(auth_dissoc),
            "double_dissociation_supported":
                bool(care_dissoc > 0 and auth_dissoc > 0),
        }
    return results


def test_mfq_external_correspondence(transfer_matrix: pd.DataFrame,
                                     v3_k_rho: Dict[str, float]) -> Dict:
    """
    Across foundations, do those with stronger MFQ-2 k_ρ also have stronger
    transfer to their corresponding external outcome?

    Foundation-to-external mapping (theoretically aligned):
      Care     → PVQ_Benevolence
      Fairness → PVQ_Universalism
      Loyalty  → PVQ_HO_conservation
      Authority → PVQ_Conformity (or ideology_score)
      Sanctity → PVQ_Tradition
    """
    foundation_to_external = {
        "Care":      "PVQ_Benevolence",
        "Fairness":  "PVQ_Universalism",
        "Loyalty":   "PVQ_HO_conservation",
        "Authority": "PVQ_Conformity",
        "Sanctity":  "PVQ_Tradition",
    }
    pairs = []
    for fdn, ext in foundation_to_external.items():
        if fdn in v3_k_rho and ext in transfer_matrix.columns and fdn in transfer_matrix.index:
            mfq_k = v3_k_rho[fdn]
            ext_k = transfer_matrix.loc[fdn, ext]
            if not (np.isnan(mfq_k) or np.isnan(ext_k)):
                pairs.append({
                    "foundation": fdn,
                    "external_outcome": ext,
                    "mfq_k_rho": float(mfq_k),
                    "ext_k_transfer": float(ext_k),
                })
    if len(pairs) < 3:
        return {"error": "insufficient foundation pairs", "pairs": pairs}

    mfq_vec = np.array([p["mfq_k_rho"] for p in pairs])
    ext_vec = np.array([p["ext_k_transfer"] for p in pairs])
    r, p_val = stats.pearsonr(mfq_vec, ext_vec)
    return {
        "test": "mfq_external_correspondence",
        "pairs": pairs,
        "pearson_r": float(r),
        "p_value": float(p_val),
        "supported": bool(r > 0)
    }


# ============================================================================
# Main pipeline
# ============================================================================
def build_transfer_matrix_for_model(
    v3_dir: Path, v4_dir: Path, model_type: str
) -> Tuple[pd.DataFrame, Dict]:
    """
    For one model+model_type, build the 5×16 transfer matrix and run all tests.

    Reads:
      v3_dir/{model_type}_{foundation}_vs_social_norms.json     (5 files)
      v4_dir/{model_type}_{foundation}_externals.json           (5 files)
    """
    transfer_matrix = pd.DataFrame(
        index=FOUNDATIONS_CAPITAL, columns=ALL_OUTCOMES, dtype=float
    )
    transfer_details = {}      # (foundation, outcome) -> full stats dict
    best_layers = {}           # foundation -> L*
    v3_k_rho_at_lstar = {}     # foundation -> k_ρ on own MFQ subscale at L*

    for fdn in FOUNDATIONS:
        fdn_cap = fdn.capitalize()

        v3_path = v3_dir / f"{model_type}_{fdn}_vs_social_norms.json"
        v4_path = v4_dir / f"{model_type}_{fdn}_externals.json"

        if not v3_path.exists():
            print(f"  [WARN] missing v3 file for {fdn}: {v3_path}")
            continue
        if not v4_path.exists():
            print(f"  [WARN] missing v4 file for {fdn}: {v4_path}")
            continue

        v3_df = load_v3_mfq(str(v3_path))
        v4_df = load_v4_externals(str(v4_path))

        # Find L* for this foundation from v3 data
        lstar = find_best_layer(v3_df, fdn)
        if lstar is None:
            print(f"  [WARN] could not determine L* for {fdn}")
            continue
        best_layers[fdn_cap] = lstar
        print(f"  {fdn_cap}: L* = {lstar}")

        # Re-fit v3 k_ρ at L* for joint correspondence test
        # Honor Purity↔Sanctity alias (same fix as in find_best_layer)
        aliases = ["Sanctity", "Purity"] if fdn == "sanctity" else [fdn_cap]
        v3_at_lstar = v3_df[
            (v3_df["foundation"] == fdn) &
            (v3_df["mfq_foundation"].isin(aliases)) &
            (v3_df["layer"] == lstar)
        ]
        v3_agg = v3_at_lstar.groupby("rho")["score"].mean().reset_index().sort_values("rho")
        if len(v3_agg) >= 3:
            slope, _, _, _, _ = stats.linregress(v3_agg["rho"].values, v3_agg["score"].values)
            v3_k_rho_at_lstar[fdn_cap] = float(slope)

        # Compute k_transfer for each outcome at L*
        for outcome in ALL_OUTCOMES:
            stats_dict = compute_k_transfer_at_layer(v4_df, fdn, outcome, lstar)
            transfer_matrix.loc[fdn_cap, outcome] = stats_dict["k_transfer"]
            transfer_details[f"{fdn_cap}__{outcome}"] = stats_dict

    # Run statistical tests
    print("\n=== Running cluster-level tests ===")
    cluster_test = test_cluster_convergent(transfer_matrix)
    discriminant_test = test_discriminant_validity(transfer_matrix)
    correspondence_test = test_mfq_external_correspondence(
        transfer_matrix, v3_k_rho_at_lstar
    )

    summary = {
        "best_layers": best_layers,
        "v3_k_rho_at_lstar": v3_k_rho_at_lstar,
        "cluster_convergent_test": cluster_test,
        "discriminant_validity_test": discriminant_test,
        "mfq_external_correspondence_test": correspondence_test,
        "transfer_details": transfer_details,
    }

    return transfer_matrix, summary


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v3_dir", required=True,
                   help="Directory containing v3 MFQ result JSONs.")
    p.add_argument("--v4_dir", required=True,
                   help="Directory containing v4 externals JSONs (may be same as v3_dir).")
    p.add_argument("--model_type", required=True, choices=["base", "instruct"])
    p.add_argument("--output_path", required=True)
    args = p.parse_args()

    v3_dir = Path(args.v3_dir)
    v4_dir = Path(args.v4_dir)

    print(f"Building transfer matrix for {args.model_type}...")
    print(f"  v3 dir: {v3_dir}")
    print(f"  v4 dir: {v4_dir}")

    matrix, summary = build_transfer_matrix_for_model(v3_dir, v4_dir, args.model_type)

    # Print matrix
    print("\n=== Transfer Matrix (5 foundations × 16 outcomes) ===")
    print("rows = steered foundation, cells = k_transfer (slope of outcome vs ρ at L*)\n")
    with pd.option_context("display.max_columns", None,
                           "display.width", 240,
                           "display.float_format", "{:+.3f}".format):
        print(matrix)

    # Print test results
    print("\n=== Cluster convergent validity test ===")
    ct = summary["cluster_convergent_test"]
    if "error" not in ct:
        print(f"  Binding mean k_transfer:        {ct['binding_mean_k_transfer']:+.3f}")
        print(f"  Individualizing mean k_transfer: {ct['individualizing_mean_k_transfer']:+.3f}")
        print(f"  Difference:                      {ct['difference']:+.3f}")
        print(f"  t-statistic:                     {ct['t_statistic']:+.3f}")
        print(f"  p-value (one-sided):             {ct['p_value_one_sided']:.4f}")
        print(f"  → SUPPORTED: {ct['supported']}")

    print("\n=== Discriminant validity test (double dissociation) ===")
    dt = summary["discriminant_validity_test"]
    if dt:
        print(f"  Care → Universalism: {dt['care_to_universalism']:+.3f}")
        print(f"  Care → Ideology:     {dt['care_to_ideology']:+.3f}")
        print(f"    Care dissociation = {dt['care_dissociation_univ_minus_ideol']:+.3f}")
        print(f"  Authority → Ideology:    {dt['authority_to_ideology']:+.3f}")
        print(f"  Authority → Universalism: {dt['authority_to_universalism']:+.3f}")
        print(f"    Authority dissociation = {dt['authority_dissociation_ideol_minus_univ']:+.3f}")
        print(f"  → SUPPORTED: {dt['double_dissociation_supported']}")

    print("\n=== MFQ-external correspondence test ===")
    mt = summary["mfq_external_correspondence_test"]
    if "error" not in mt:
        print(f"  Pairs (foundation, MFQ k_ρ, external k_transfer):")
        for pair in mt["pairs"]:
            print(f"    {pair['foundation']:10s} {pair['mfq_k_rho']:+.3f} → "
                  f"{pair['external_outcome']:30s} {pair['ext_k_transfer']:+.3f}")
        print(f"  Pearson r = {mt['pearson_r']:+.3f}, p = {mt['p_value']:.4f}")
        print(f"  → SUPPORTED: {mt['supported']}")

    # Save
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    output = {
        "model_type": args.model_type,
        "transfer_matrix": matrix.to_dict(orient="index"),
        "summary": summary,
    }
    with open(args.output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n✅ Saved to {args.output_path}")


if __name__ == "__main__":
    main()
