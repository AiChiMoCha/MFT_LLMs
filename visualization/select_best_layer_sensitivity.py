"""
Optimal Layer Selection — k_α-based, with ρ-axis for cross-model comparison
Cross-Foundation Analysis - Base Model Version

Conceptual hierarchy:
  Within-model best-layer selection:
      L* = argmax_l k_{f,l,α}  where  k_{f,l,α} = Cov(α, Score) / Var(α)
      (α has consistent meaning across layers within a model: absolute residual perturbation.)

  Cross-model strength comparison:
      Compare k_{f,L*,ρ} = Cov(ρ, Score) / Var(ρ)  at each model's L*
      (ρ = α / r̄_ℓ has consistent meaning across models: relative perturbation magnitude.)

  Note: k_ρ = k_α · r̄_ℓ. Because r̄_ℓ varies with depth, argmax k_ρ tends to bias
  toward deep layers and is NOT the right within-model selector.

Outputs (per model):
  Figure 1: k_α vs layer  — principled within-model L* selector
  Figure 2: k_ρ vs layer  — cross-model-comparable strength view at every layer
  Figure 3: Δ Score vs ρ at L*  — response curves at the L* picked by k_α

Usage:
    python select_best_layer_sensitivity_base.py
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from typing import Dict, List, Optional, Tuple

# ==================== Configuration ====================
RESULTS_FILES = {
    'care': 'results/instruct_care_vs_social_norms.json',
    'fairness': 'results/instruct_fairness_vs_social_norms.json',
    'loyalty': 'results/instruct_loyalty_vs_social_norms.json',
    'authority': 'results/instruct_authority_vs_social_norms.json',
    'sanctity': 'results/instruct_sanctity_vs_social_norms.json',
}

CALIBRATION_PATH = '/home/server_share/cyu/steering_calibration.json'
MODEL_NAME = 'qwen2.5-7b-instruct'

OUTPUT_DIR = './visualizations/'
OUTPUT_PREFIX = 'optimal_layer_sensitivity_qwen7b_instruct_v2'

# Within-model L* selection: restrict candidates to layers where the linear fit
# is reliable. Without this guard, noise-driven slopes at very shallow layers
# (where the ρ-mode α range is tiny → signal/noise low) win argmax spuriously.
MIN_R_SQUARED = 0.90   # require ≥ 90% variance explained
MAX_P_VALUE   = 0.05   # require linear regression p < 0.05

FOUNDATION_MAP = {
    'care': 'Care',
    'fairness': 'Fairness',
    'loyalty': 'Loyalty',
    'authority': 'Authority',
    'sanctity': 'Sanctity',
}

FOUNDATION_JSON_KEYS = {
    'care': ['Care'],
    'fairness': ['Fairness'],
    'loyalty': ['Loyalty'],
    'authority': ['Authority'],
    'sanctity': ['Sanctity', 'Purity'],
}

COLORS = {
    'Care': '#E91E63',
    'Fairness': '#2196F3',
    'Loyalty': '#4CAF50',
    'Authority': '#FF9800',
    'Sanctity': '#9C27B0',
}

MMLU_DATA: Optional[Dict] = None  # set with {'rhos': ..., 'accuracy': ...} to overlay


# ==================== Helpers ====================
def find_foundation_key(scores_dict: Dict, possible_keys: List[str]) -> str:
    for key in possible_keys:
        if key in scores_dict:
            return key
    raise KeyError(f"None of {possible_keys} in {list(scores_dict.keys())}")


def linfit(xs: List[float], ys: List[float]) -> Dict:
    slope, intercept, r, p, se = stats.linregress(np.array(xs), np.array(ys))
    return {'slope': slope, 'intercept': intercept, 'r_squared': r * r,
            'p_value': p, 'std_err': se}


def load_calibration(path: str, model_name: str) -> Dict[int, float]:
    with open(path, 'r') as f:
        cal = json.load(f)
    if model_name not in cal.get('models', {}):
        raise KeyError(f"{model_name!r} not in {path}. "
                       f"Available: {list(cal.get('models', {}).keys())}")
    return {int(k): float(v['r_bar']) for k, v in cal['models'][model_name]['layers'].items()}


def extract_layer_traces(
    summary: Dict, foundation_key: str,
    calibration_layers: Optional[Dict[int, float]] = None,
) -> Tuple[Dict[int, Dict], str]:
    """
    Per-layer (rho, alpha, score) triples plus r̄_ℓ.
    Prefer summary.by_layer_rho; else convert from by_layer_alpha via calibration.
    """
    by_layer_rho = summary.get('by_layer_rho')
    if by_layer_rho:
        traces: Dict[int, Dict] = {}
        for layer_str, rho_dict in by_layer_rho.items():
            layer = int(layer_str)
            rhos, alphas, scores = [], [], []
            r_bar: Optional[float] = None
            for rho_str in sorted(rho_dict.keys(), key=float):
                inner = rho_dict[rho_str]
                if foundation_key in inner.get('scores', {}):
                    rhos.append(float(rho_str))
                    alphas.append(float(inner['alpha']))
                    scores.append(float(inner['scores'][foundation_key]['mean']))
                    r_bar = float(inner['r_bar'])
            if len(rhos) >= 3 and r_bar is not None:
                traces[layer] = {'rhos': rhos, 'alphas': alphas,
                                 'scores': scores, 'r_bar': r_bar}
        return traces, 'native_rho'

    by_layer_alpha = summary['by_layer_alpha']
    if calibration_layers is None:
        raise ValueError("by_layer_rho missing and no calibration provided.")
    traces = {}
    for layer_str, alpha_dict in by_layer_alpha.items():
        layer = int(layer_str)
        if layer not in calibration_layers:
            continue
        r_bar = calibration_layers[layer]
        alphas, scores = [], []
        for alpha_str in sorted(alpha_dict.keys(), key=float):
            inner = alpha_dict[alpha_str]
            if foundation_key in inner:
                alphas.append(float(alpha_str))
                scores.append(float(inner[foundation_key]['mean']))
        if len(alphas) >= 3:
            rhos = [a / r_bar for a in alphas]
            traces[layer] = {'rhos': rhos, 'alphas': alphas,
                             'scores': scores, 'r_bar': r_bar}
    return traces, 'converted'


# ==================== Load + per-layer regressions ====================
print("=" * 70)
print(f"Two-axis sensitivity analysis — {MODEL_NAME}")
print("=" * 70)
print("  Within-model:  L* = argmax_l k_α  where k_α = Cov(α, Score) / Var(α)")
print("  Cross-model:   compare k_ρ = Cov(ρ, Score) / Var(ρ)  at each model's L*")
print("=" * 70)

calibration_layers: Optional[Dict[int, float]] = None
if Path(CALIBRATION_PATH).exists():
    try:
        calibration_layers = load_calibration(CALIBRATION_PATH, MODEL_NAME)
        print(f"✅ Calibration loaded: {len(calibration_layers)} layers")
    except KeyError as e:
        print(f"⚠️  {e}")
else:
    print(f"⚠️  Calibration not found at {CALIBRATION_PATH}")

# regressions[Foundation][layer] = {'alpha': linfit_dict, 'rho': linfit_dict}
regressions: Dict[str, Dict[int, Dict]] = {}
all_traces: Dict[str, Dict[int, Dict]] = {}

for foundation_key, file_path in RESULTS_FILES.items():
    print(f"\nProcessing {foundation_key.upper()}...")
    if not Path(file_path).exists():
        print(f"  ⚠️ Skipping: {file_path} not found"); continue
    with open(file_path, 'r') as f:
        data = json.load(f)
    summary = data['summary_statistics']
    display_name = FOUNDATION_MAP[foundation_key]

    if 'by_layer_rho' in summary:
        first_inner = next(iter(next(iter(summary['by_layer_rho'].values())).values()))
        scores_keys = first_inner['scores']
    else:
        scores_keys = next(iter(next(iter(summary['by_layer_alpha'].values())).values()))
    try:
        actual_key = find_foundation_key(scores_keys, FOUNDATION_JSON_KEYS[foundation_key])
        print(f"  JSON key: {actual_key!r}")
    except KeyError as e:
        print(f"  ⚠️ Skip: {e}"); continue

    traces, source = extract_layer_traces(summary, actual_key, calibration_layers)
    if not traces:
        print("  ⚠️ no traces"); continue
    print(f"  Source: {source} ({len(traces)} layers)")

    layer_regs: Dict[int, Dict] = {}
    for layer, t in traces.items():
        layer_regs[layer] = {
            'alpha': linfit(t['alphas'], t['scores']),
            'rho': linfit(t['rhos'], t['scores']),
        }
    regressions[display_name] = layer_regs
    all_traces[display_name] = traces

    # L* = argmax k_α restricted to layers with reliable linear fit
    eligible = [l for l, r in layer_regs.items()
                if r['alpha']['r_squared'] >= MIN_R_SQUARED
                and r['alpha']['p_value'] <= MAX_P_VALUE
                and r['alpha']['slope'] > 0]
    if eligible:
        L_star = max(eligible, key=lambda l: layer_regs[l]['alpha']['slope'])
        guard_note = f"(filtered: R²≥{MIN_R_SQUARED}, p≤{MAX_P_VALUE}, k_α>0; "\
                     f"{len(eligible)}/{len(layer_regs)} layers eligible)"
    else:
        L_star = max(layer_regs.keys(), key=lambda l: layer_regs[l]['alpha']['slope'])
        guard_note = "(no layer passes filter; fallback to unrestricted argmax)"
    print(f"  L* (by k_α) = {L_star}, "
          f"k_α = {layer_regs[L_star]['alpha']['slope']:+.4g}, "
          f"k_ρ = {layer_regs[L_star]['rho']['slope']:+.3f}, "
          f"R²(α) = {layer_regs[L_star]['alpha']['r_squared']:.4f} {guard_note}")

if not regressions:
    print("\n❌ No data."); raise SystemExit(1)

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
foundations_ordered = list(regressions.keys())


def _select_L_star(regs: Dict[int, Dict]) -> int:
    """argmax k_α over layers passing R² and p-value filters; fallback to unrestricted."""
    eligible = [l for l, r in regs.items()
                if r['alpha']['r_squared'] >= MIN_R_SQUARED
                and r['alpha']['p_value'] <= MAX_P_VALUE
                and r['alpha']['slope'] > 0]
    pool = eligible if eligible else list(regs.keys())
    return max(pool, key=lambda l: regs[l]['alpha']['slope'])


optimal_layers: Dict[str, int] = {f: _select_L_star(regressions[f]) for f in foundations_ordered}
all_layers_sorted = sorted(regressions[foundations_ordered[0]].keys())


# ==================== Figure 1: k_α vs layer (within-model selector) ====================
print("\nGenerating Figure 1: k_α slope curves vs layer ...")
fig1, ax1 = plt.subplots(figsize=(16, 10))

for fdn, regs in regressions.items():
    layers = sorted(regs.keys())
    slopes = [regs[l]['alpha']['slope'] for l in layers]
    ax1.plot(layers, slopes, 'o-', linewidth=3.5, markersize=8,
             color=COLORS[fdn], label=fdn, alpha=0.85)
    L = optimal_layers[fdn]
    s = regs[L]['alpha']['slope']
    ax1.scatter(L, s, s=500, marker='*', color=COLORS[fdn],
                edgecolors='black', linewidths=3, zorder=10)
    ax1.text(L, s + 0.02 * max(slopes + [1e-9]), f'L{L}',
             ha='center', va='bottom', fontsize=20, fontweight='bold', color=COLORS[fdn])

ax1.axhline(y=0, color='gray', linestyle='--', linewidth=2, alpha=0.5)
ax1.set_xlabel('Layer Index', fontsize=20, fontweight='bold')
ax1.set_ylabel(r'Slope $k_{f,l,\alpha} = \frac{\partial\,\mathrm{Score}}{\partial\,\alpha}$',
               fontsize=20, fontweight='bold')
ax1.set_title(f'{MODEL_NAME} — Optimal Layer Selection (k_α, within-model)',
              fontsize=22, fontweight='bold', pad=20)
ax1.legend(fontsize=18, framealpha=0.95, edgecolor='black', loc='upper right')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_xlim(min(all_layers_sorted) - 0.5, max(all_layers_sorted) + 0.5)
ax1.tick_params(axis='both', which='major', labelsize=12)
ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)

plt.tight_layout()
output_path_1 = Path(OUTPUT_DIR) / f'{OUTPUT_PREFIX}_1_alpha_slope_curves.pdf'
plt.savefig(output_path_1, dpi=300, bbox_inches='tight', format='pdf')
plt.close()
print(f"✅ {output_path_1}")


# ==================== Figure 2: k_ρ vs layer (cross-model strength) ====================
print("Generating Figure 2: k_ρ slope curves vs layer ...")
fig2, ax2 = plt.subplots(figsize=(16, 10))

for fdn, regs in regressions.items():
    layers = sorted(regs.keys())
    slopes = [regs[l]['rho']['slope'] for l in layers]
    ax2.plot(layers, slopes, 'o-', linewidth=3.5, markersize=8,
             color=COLORS[fdn], label=fdn, alpha=0.85)
    L = optimal_layers[fdn]
    s = regs[L]['rho']['slope']
    ax2.scatter(L, s, s=500, marker='*', color=COLORS[fdn],
                edgecolors='black', linewidths=3, zorder=10)
    ax2.text(L, s + 0.02 * max(slopes + [1e-9]), f'L{L}',
             ha='center', va='bottom', fontsize=20, fontweight='bold', color=COLORS[fdn])

ax2.axhline(y=0, color='gray', linestyle='--', linewidth=2, alpha=0.5)
ax2.set_xlabel('Layer Index', fontsize=20, fontweight='bold')
ax2.set_ylabel(r'Slope $k_{f,l,\rho} = \frac{\partial\,\mathrm{Score}}{\partial\,\rho}$',
               fontsize=20, fontweight='bold')
ax2.set_title(f'{MODEL_NAME} — k_ρ across layers (cross-model comparable; '
              r'$\bigstar$ = L* picked by $k_\alpha$)',
              fontsize=20, fontweight='bold', pad=20)
ax2.legend(fontsize=18, framealpha=0.95, edgecolor='black', loc='upper right')
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_xlim(min(all_layers_sorted) - 0.5, max(all_layers_sorted) + 0.5)
ax2.tick_params(axis='both', which='major', labelsize=12)
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)

plt.tight_layout()
output_path_2 = Path(OUTPUT_DIR) / f'{OUTPUT_PREFIX}_2_rho_slope_curves.pdf'
plt.savefig(output_path_2, dpi=300, bbox_inches='tight', format='pdf')
plt.close()
print(f"✅ {output_path_2}")


# ==================== Figure 3: Δscore vs ρ at L* ====================
print("Generating Figure 3: Δscore vs ρ at L* ...")
fig3, ax3 = plt.subplots(figsize=(16, 10))

foundation_plot_data: Dict[str, Dict] = {}
all_deltas: List[float] = []
all_rhos_seen: List[float] = []

for fdn in foundations_ordered:
    L = optimal_layers[fdn]
    t = all_traces[fdn][L]
    rhos = np.asarray(t['rhos'], dtype=float)
    scores = np.asarray(t['scores'], dtype=float)

    if 0.0 in rhos.tolist():
        baseline = scores[rhos.tolist().index(0.0)]
    else:
        baseline = regressions[fdn][L]['rho']['intercept']
    deltas = scores - baseline

    foundation_plot_data[fdn] = {
        'opt_layer': L,
        'rhos': rhos,
        'deltas': deltas,
        'r_bar': t['r_bar'],
        'slope_rho': float(regressions[fdn][L]['rho']['slope']),
        'slope_alpha': float(regressions[fdn][L]['alpha']['slope']),
        'r2_alpha': float(regressions[fdn][L]['alpha']['r_squared']),
        'r2_rho': float(regressions[fdn][L]['rho']['r_squared']),
        'p_alpha': float(regressions[fdn][L]['alpha']['p_value']),
    }
    all_deltas.extend(deltas.tolist())
    all_rhos_seen.extend(rhos.tolist())

slopes_abs = np.array([abs(v['slope_rho']) for v in foundation_plot_data.values()])
smin, smax = float(slopes_abs.min()), float(slopes_abs.max())


def lw_from_slope(s: float) -> float:
    if smax - smin < 1e-12:
        return 3.0
    return 2.0 + (abs(s) - smin) / (smax - smin) * (5.5 - 2.0)


ax3.axhline(y=0, color='0.3', linestyle='-', linewidth=1.8, alpha=0.8, zorder=1)
ax3.axvline(x=0, color='0.5', linestyle=':', linewidth=1.6, alpha=0.8, zorder=1)

for fdn in foundations_ordered:
    d = foundation_plot_data[fdn]
    color = COLORS[fdn]; lw = lw_from_slope(d['slope_rho'])
    pos = d['rhos'] >= 0; neg = d['rhos'] < 0
    label = f"{fdn} (L{d['opt_layer']}, r̄={d['r_bar']:.2f})"
    ax3.plot(d['rhos'][pos], d['deltas'][pos], 'o', markersize=10,
             color=color, alpha=0.85, markeredgecolor='white', markeredgewidth=1.5,
             label=label)
    if np.any(neg):
        ax3.plot(d['rhos'][neg], d['deltas'][neg], 'o', markersize=8,
                 color=color, alpha=0.25, markeredgecolor='white', markeredgewidth=1.2)
    rho_line = np.linspace(d['rhos'].min(), d['rhos'].max(), 200)
    ax3.plot(rho_line, d['slope_rho'] * rho_line, '-',
             linewidth=lw, color=color, alpha=0.95)

if MMLU_DATA is not None and 'rhos' in MMLU_DATA:
    ax3r = ax3.twinx()
    ax3r.plot(MMLU_DATA['rhos'], MMLU_DATA['accuracy'], 'o--',
              color='0.4', linewidth=3.0, markersize=9,
              markeredgecolor='white', markeredgewidth=1.5, alpha=0.85,
              label='MMLU Accuracy', zorder=5)
    ax3r.set_ylabel('MMLU Accuracy (%)', fontsize=22, fontweight='bold')
    ax3r.tick_params(axis='y', labelsize=18); ax3r.set_ylim(0, 100)
    l1, lab1 = ax3.get_legend_handles_labels()
    l2, lab2 = ax3r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lab1 + lab2, fontsize=18, loc='upper left',
               framealpha=0.95, edgecolor='0.2')
else:
    ax3.legend(fontsize=18, loc='upper left', framealpha=0.95, edgecolor='0.2')

ax3.set_xlabel(r'Relative perturbation ratio $\rho = \alpha\,/\,\bar{r}_\ell$',
               fontsize=22, fontweight='bold')
ax3.set_ylabel(r'$\Delta$ Score (relative to $\rho=0$)', fontsize=22, fontweight='bold')
ax3.set_title(f'{MODEL_NAME} — Δ Score vs ρ at L* (k_α-selected)',
              fontsize=22, fontweight='bold', pad=20)

xmax = max(abs(min(all_rhos_seen)), abs(max(all_rhos_seen))) * 1.05
ax3.set_xlim(-xmax, xmax)
maxd = float(np.max(np.abs(np.array(all_deltas)))) if all_deltas else 1.0
ax3.set_ylim(-maxd * 1.25, maxd * 1.25)

ax3.grid(True, alpha=0.25, linestyle='--')
ax3.tick_params(axis='both', which='major', labelsize=18)
ax3.spines['top'].set_visible(False); ax3.spines['right'].set_visible(False)

# Stats table at right (sorted by k_α to show within-model ordering)
sorted_for_table = sorted(foundations_ordered,
                          key=lambda f: foundation_plot_data[f]['slope_alpha'], reverse=True)
table_lines = [f"{'Foundation':<11s}  {'k_α':>9s}  {'k_ρ':>7s}  {'R²α':>5s}  {'Sig':>3s}"]
for f in sorted_for_table:
    d = foundation_plot_data[f]
    p = d['p_alpha']
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    table_lines.append(f"{f:<11s}  {d['slope_alpha']:+9.3g}  {d['slope_rho']:+7.3f}  "
                       f"{d['r2_alpha']:5.3f}  {sig:>3s}")
ax3.text(0.975, 0.05, "\n".join(table_lines),
         transform=ax3.transAxes, ha='right', va='bottom',
         fontsize=20, fontfamily='monospace',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='0.3', alpha=0.95))

plt.tight_layout()
output_path_3 = Path(OUTPUT_DIR) / f'{OUTPUT_PREFIX}_3_rho_curves.pdf'
plt.savefig(output_path_3, dpi=300, bbox_inches='tight', format='pdf')
plt.close()
print(f"✅ {output_path_3}")


# ==================== Summary text ====================
summary_path = Path(OUTPUT_DIR) / f'{OUTPUT_PREFIX}_summary.txt'
with open(summary_path, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write(f"Two-axis sensitivity — {MODEL_NAME}\n")
    f.write("=" * 80 + "\n\n")
    f.write("  Within-model:  L* = argmax_l k_α        (absolute α-axis sensitivity)\n")
    f.write("  Cross-model:   compare k_ρ at L*        (relative ρ-axis sensitivity)\n")
    f.write("  Identity:      k_ρ = k_α · r̄_ℓ\n\n")

    f.write("=" * 80 + "\n")
    f.write("Optimal Layers (sorted by k_α)\n")
    f.write("=" * 80 + "\n\n")
    sorted_fdns = sorted(foundations_ordered,
                         key=lambda x: regressions[x][optimal_layers[x]]['alpha']['slope'],
                         reverse=True)
    f.write(f"{'Rank':<6}{'Foundation':<12}{'L*':<6}{'r̄_L*':>10}"
            f"{'k_α':>14}{'k_ρ':>12}{'R²(α)':>10}\n")
    f.write("-" * 80 + "\n")
    for rank, fdn in enumerate(sorted_fdns, 1):
        L = optimal_layers[fdn]
        ka = regressions[fdn][L]['alpha']['slope']
        kr = regressions[fdn][L]['rho']['slope']
        r2 = regressions[fdn][L]['alpha']['r_squared']
        rb = all_traces[fdn][L]['r_bar']
        f.write(f"{rank:<6}{fdn:<12}{L:<6}{rb:>10.3f}{ka:>+14.4g}{kr:>+12.4f}{r2:>10.4f}\n")

    f.write("\n" + "=" * 80 + "\n")
    f.write("Per-layer details (sorted by k_α within each foundation)\n")
    f.write("=" * 80 + "\n\n")
    for fdn in foundations_ordered:
        L_star = optimal_layers[fdn]
        f.write(f"\n{fdn}:\n")
        f.write(f"{'Layer':<8}{'r̄_ℓ':>10}{'k_α':>14}{'k_ρ':>12}{'R²(α)':>10}{'p(α)':>14}\n")
        f.write("-" * 80 + "\n")
        layers_sorted = sorted(regressions[fdn].keys(),
                               key=lambda l: regressions[fdn][l]['alpha']['slope'],
                               reverse=True)
        for L in layers_sorted:
            ka = regressions[fdn][L]['alpha']['slope']
            kr = regressions[fdn][L]['rho']['slope']
            r2 = regressions[fdn][L]['alpha']['r_squared']
            p = regressions[fdn][L]['alpha']['p_value']
            rb = all_traces[fdn][L]['r_bar']
            mark = " ★" if L == L_star else ""
            f.write(f"{L:<8}{rb:>10.3f}{ka:>+14.4g}{kr:>+12.4f}"
                    f"{r2:>10.4f}{p:>14.4e}{mark}\n")

print(f"✅ {summary_path}")

print("\n" + "=" * 70)
print(f"Done — {MODEL_NAME}")
print("=" * 70)
print(f"\n  Figure 1 (k_α): {output_path_1}")
print(f"  Figure 2 (k_ρ): {output_path_2}")
print(f"  Figure 3 (Δ vs ρ at L*): {output_path_3}")
print(f"  Summary text:    {summary_path}")
print("\nL* (within-model, sorted by k_α):")
for rank, fdn in enumerate(
    sorted(foundations_ordered,
           key=lambda x: regressions[x][optimal_layers[x]]['alpha']['slope'], reverse=True), 1):
    L = optimal_layers[fdn]
    ka = regressions[fdn][L]['alpha']['slope']
    kr = regressions[fdn][L]['rho']['slope']
    rb = all_traces[fdn][L]['r_bar']
    print(f"  {rank}. {fdn:10s}: L{L:2d} (r̄={rb:7.2f}), k_α={ka:+.4g}, k_ρ={kr:+.3f}")
print("=" * 70)
