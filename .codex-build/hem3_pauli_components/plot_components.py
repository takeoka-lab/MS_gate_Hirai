"""Extract saved Pauli probabilities and draw the requested seven-temperature plots."""
from pathlib import Path
import csv
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/chi_error_element_fit/advanced_publication_validation/cptp_projection"
OUT = ROOT / "outputs/hem3_pauli_components"
NBAR = np.array([0.01, 2, 3, 4, 5, 10, 20], dtype=float)
LABELS = ["".join(p) for p in itertools.product("IXYZ", repeat=2)]
WEIGHT = np.array([sum(c != "I" for c in p) for p in LABELS])
CHIS, provenance = [], []
for n in NBAR:
    tag = str(float(n)).replace(".", "p")
    file = SOURCE / f"cptp_chi_nbar_{tag}.npz"
    data = np.load(file)
    chi = data["chi_trace_normalized"]
    # Verify the Pauli ordering against the original saved reconstruction.
    original = ROOT / "results/chi_error_element_fit/exact_full_chi" / f"error_chi_nbar_{tag}.npz"
    raw = np.load(original)
    assert list(raw["pauli_labels"]) == LABELS
    assert np.isclose(float(data["n_bar"]), n)
    assert np.allclose(chi, chi.conj().T, atol=1e-10)
    assert abs(np.trace(chi) - 1) < 1e-10
    assert np.diag(chi).real.min() >= 0
    CHIS.append(chi)
    provenance.append({"nbar": float(n), "source": str(file.relative_to(ROOT)),
                       "projection_status": json.loads(str(data["projection_status_json"]))})

PROBS = np.array([np.diag(c).real for c in CHIS])
TOTAL = PROBS[:, 1:].sum(axis=1)
W1 = PROBS[:, WEIGHT == 1].sum(axis=1)
W2 = PROBS[:, WEIGHT == 2].sum(axis=1)
INFIDELITY = 4 / 5 * TOTAL
assert np.allclose(TOTAL, 1 - PROBS[:, 0], atol=1e-14)
assert np.allclose(TOTAL, W1 + W2, atol=1e-14)

# Machine-readable probabilities use probability units, never percentages.
with (OUT / "pauli_probabilities_7points.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["nbar", *LABELS, "p_error_total", "p_weight_1", "p_weight_2", "average_gate_infidelity"])
    for i, n in enumerate(NBAR):
        writer.writerow([format(n, ".12g"), *[format(v, ".16g") for v in PROBS[i]],
                         *[format(v[i], ".16g") for v in [TOTAL, W1, W2, INFIDELITY]]])

metadata = {
    "definition": "p_P = Re(chi_PP), Tr chi = 1; p_error = sum(P != II) p_P; r = (4/5) p_error",
    "model": "Single-mode first-sideband model including the finite-eta coupling correction; uncalibrated rectangular pulse",
    "parameters": {"gate_time_s": 1e-4, "eta": 0.1, "A": 0.125, "delta": 0.5,
                   "heating_rate_per_s": 10, "motional_dephasing_rate_per_s": 18,
                   "T2_star_s": 0.3, "rayleigh_rate_per_s": 3, "raman_rate_per_s": 1},
    "probability_columns": LABELS, "data": provenance,
    "notes": ["II is the probability of no Pauli error and is omitted from component plots.",
              "Saved CPTP-projected channels are used, consistently with the previous presentation graph.",
              "Very small 1e-8 to 1e-7 components are sensitive to numerical corrections; avoid assigning physical significance to their small variation."]}
(OUT / "data_provenance.json").write_text(json.dumps(metadata, indent=2))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.facecolor": "white", "axes.titlepad": 13})
XTICKS = ["0.01", "2", "3", "4", "5", "10", "20"]
NAVY = "#1F5575"

def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=180)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)

# Every individual component is shown separately, even when the values coincide.
order = [LABELS.index(p) for p in ["IX", "XI", "IY", "YI", "IZ", "ZI", "XX", "XY", "YX", "XZ", "ZX", "YY", "YZ", "ZY", "ZZ"]]
matrix = PROBS[:, order].T
fig, ax = plt.subplots(figsize=(11.4, 8.2), layout="constrained")
im = ax.imshow(matrix, norm=LogNorm(3e-8, 0.15), cmap="Blues", aspect="auto")
ax.set_xticks(range(7), XTICKS)
ax.set_yticks(range(15), [LABELS[i] for i in order])
ax.set_xlabel(r"Initial mean phonon number $\bar n$")
ax.set_ylabel("Pauli component P")
ax.set_title(r"Pauli error probabilities $p_P = \chi_{PP}$", loc="left", fontsize=17)
ax.tick_params(which="both", length=0, pad=7)
for y in range(15):
    for x in range(7):
        v = matrix[y, x]
        ax.text(x, y, f"{v:.2e}", ha="center", va="center", fontsize=10.5,
                color="white" if im.norm(v) > 0.61 else "#202020")
ax.axhline(5.5, color="#E53935", lw=1.2)
bar = fig.colorbar(im, ax=ax, fraction=0.037, pad=0.025)
bar.set_label("Probability (log color scale)")
fig.get_layout_engine().set(rect=(0, 0.07, 1, 0.93))
fig.text(0.09, 0.035, r"100 $\mu$s rectangular pulse; $\eta=0.1$; fixed drive and noise rates.  II (no Pauli error) is omitted.",
         color="#555F6B", fontsize=10)
fig.text(0.09, 0.012, "Above the red line: weight 1.  Below: weight 2.  Values near 1e-8 to 1e-7 are sensitive to numerical corrections.",
         color="#555F6B", fontsize=9.5)
save(fig, "pauli_components_7points")

# Individual curves, split by Pauli weight. Symmetry partners nearly overlap.
fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), layout="constrained")
colors = ["#1f77b4", "#d95f02", "#2ca02c", "#9467bd", "#e15759", "#17becf", "#bc9b00", "#7f7f7f", "#8c564b"]
for ax, weight in zip(axes, [1, 2]):
    inds = np.where(WEIGHT == weight)[0]
    for k, idx in enumerate(inds):
        # Alternating solid/dashed and open markers make equal curves identifiable.
        ax.plot(NBAR, PROBS[:, idx], color=colors[k], ls="-" if k % 2 == 0 else "--",
                marker=["o", "s", "^", "v", "D", "P", "X", "<", ">"][k],
                markerfacecolor="none", ms=6.5, lw=1.7, label=LABELS[idx])
    ax.set_yscale("log")
    ax.set_xticks(NBAR, XTICKS, rotation=35)
    ax.set_xlim(-0.5, 20.8)
    ax.set_xlabel(r"Initial mean phonon number $\bar n$")
    ax.set_ylabel(r"Pauli probability $p_P$")
    ax.set_title(f"Weight {weight}: " + ("single-qubit errors" if weight == 1 else "two-qubit errors"), loc="left")
    ax.grid(True, which="major", color="#d9dee3", lw=.8)
    ax.grid(True, which="minor", axis="y", color="#eef0f2", lw=.5)
    if weight == 1:
        ax.set_ylim(5e-5, 1e-2)
        ax.legend(loc="upper left", ncol=3, fontsize=10, framealpha=.95)
    else:
        ax.set_ylim(2e-8, .2)
        ax.legend(loc="center right", ncol=3, fontsize=10, framealpha=.95)
fig.get_layout_engine().set(rect=(0, .07, 1, .93))
fig.text(.07, .02, "All 15 non-identity components are included. Several symmetry-related curves overlap; see the numeric heatmap for each value.",
         fontsize=10, color="#555F6B")
save(fig, "pauli_component_curves_7points")

# Preserve the original log probability presentation and the two reference lines.
fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.1), layout="constrained")
ax = axes[0]
for vals, label, color in [(TOTAL, "Total Pauli error", NAVY), (W1, "Weight 1", "#F18F4D"), (W2, "Weight 2", "#38944D")]:
    ax.plot(NBAR, vals, "o-", color=color, ms=5, lw=2, label=label)
ax.set_title("Pauli error probability", loc="left", fontsize=16)
ax.set_ylabel("Probability")
ax.legend(loc="lower right", fontsize=10.5)
ax.set_ylim(5e-4, 0.2)
ax = axes[1]
ax.plot(NBAR, INFIDELITY, "o-", color=NAVY, ms=5, lw=2, label="Average gate infidelity")
ax.axhline(1e-2, color="#E53935", ls="--", lw=1.6, label=r"Reference $10^{-2}$ (99% fidelity)")
ax.axhline(1e-3, color="#2A8C36", ls=":", lw=1.8, label=r"Reference $10^{-3}$ (99.9% fidelity)")
ax.set_ylim(7.5e-4, 0.16)
ax.set_title("Average gate infidelity", loc="left", fontsize=16)
ax.set_ylabel(r"$1-F_{\mathrm{avg}}$")
ax.legend(loc="lower right", fontsize=10)
for ax in axes:
    ax.set_yscale("log")
    ax.set_xticks(NBAR, XTICKS, rotation=35)
    ax.set_xlim(-.5, 20.8)
    ax.set_xlabel(r"Initial mean phonon number $\bar n$")
    ax.grid(True, which="major", color="#d9dee3", lw=.8)
    ax.grid(True, which="minor", axis="y", color="#eef0f2", lw=.5)
fig.get_layout_engine().set(rect=(0, .08, 1, .92))
fig.text(.07, .025, r"$1-F_{\mathrm{avg}}=\frac{4}{5}\,p_{\mathrm{error}}$  (two qubits).   100 $\mu$s rectangular pulse; $\eta=0.1$; fixed drive and noise rates.",
         color="#555F6B", fontsize=11)
save(fig, "pauli_totals_and_infidelity_7points")

# User preference: one full graph per image, without splitting by weight.
fig, ax = plt.subplots(figsize=(10.4, 6.4), layout="constrained")
styles = {
    "IX": ("#1F5575", "-", "o"), "XI": ("#1F5575", "--", "s"),
    "IY": ("#E58225", "-", "o"), "YI": ("#E58225", "--", "s"),
    "IZ": ("#38944D", "-", "o"), "ZI": ("#38944D", "--", "s"),
    "XX": ("#D83232", "-", "D"),
    "XY": ("#8751B1", "-", "^"), "YX": ("#8751B1", "--", "v"),
    "XZ": ("#16A2A0", "-", "^"), "ZX": ("#16A2A0", "--", "v"),
    "YY": ("#93633C", "-", "D"), "YZ": ("#D663A5", "--", "x"),
    "ZY": ("#727B84", "-.", "+"), "ZZ": ("#969625", ":", "^"),
}
for label in ["IX", "XI", "IY", "YI", "IZ", "ZI", "XX", "XY", "YX", "XZ", "ZX", "YY", "YZ", "ZY", "ZZ"]:
    color, ls, marker = styles[label]
    ax.plot(NBAR, PROBS[:, LABELS.index(label)], label=label, color=color, ls=ls,
            marker=marker, markerfacecolor="none", ms=7, lw=2.3 if label == "XX" else 1.8)
ax.set_yscale("log")
ax.set_xticks(NBAR, XTICKS, rotation=0)
ax.set_xlim(-.7, 20.7)
ax.set_ylim(2e-8, .2)
ax.grid(True, which="major", color="#d9dee3", lw=.8)
ax.grid(True, which="minor", axis="y", color="#eef0f2", lw=.45)
ax.legend(bbox_to_anchor=(1.015, 1), loc="upper left",
          fontsize=11, frameon=False, borderaxespad=0)
save(fig, "pauli_components_single_graph_clean")

# Keep every data series at its true value and identify overlapping components
# through one shared color and one probability label per near-degenerate group.
fig, ax = plt.subplots(figsize=(11.8, 6.4), layout="constrained")
groups = [
    (["XX"], "#D83232", "D", "-", r"$p_{XX}$"),
    (["IX", "XI"], "#1F5575", "s", "-", r"$p_{IX}\simeq p_{XI}$"),
    (["IZ", "ZI", "XY", "YX"], "#8751B1", "v", "-",
     r"$p_{IZ}\simeq p_{ZI}\simeq p_{XY}\simeq p_{YX}$"),
    (["IY", "YI", "XZ", "ZX"], "#16A2A0", "^", "-",
     r"$p_{IY}\simeq p_{YI}\simeq p_{XZ}\simeq p_{ZX}$"),
    (["YY"], "#93633C", "D", "-", r"$p_{YY}$"),
    (["YZ"], "#D663A5", "x", "--", r"$p_{YZ}$"),
    (["ZY"], "#727B84", "+", "-.", r"$p_{ZY}$"),
    (["ZZ"], "#969625", "^", ":", r"$p_{ZZ}$"),
]
for members, color, marker, linestyle, legend_label in groups:
    for j, member in enumerate(members):
        ax.plot(NBAR, PROBS[:, LABELS.index(member)],
                label=legend_label if j == 0 else "_nolegend_",
                color=color, ls=linestyle, marker=marker,
                markerfacecolor="none", ms=7,
                lw=2.3 if member == "XX" else 1.8)
assert len(ax.lines) == 15
ax.set_yscale("log")
ax.set_xticks(NBAR, XTICKS)
ax.set_xlim(-.7, 20.7)
ax.set_ylim(2e-8, .2)
ax.grid(True, which="major", color="#d9dee3", lw=.8)
ax.grid(True, which="minor", axis="y", color="#eef0f2", lw=.45)
ax.legend(bbox_to_anchor=(1.015, 1), loc="upper left", fontsize=12,
          labelspacing=1.0, handlelength=2.0, frameon=False, borderaxespad=0)
save(fig, "pauli_components_overlap_labeled")

fig, ax = plt.subplots(figsize=(8.8, 5.6), layout="constrained")
ax.plot(NBAR, INFIDELITY, "o-", color="#1F77B4", ms=7, lw=2.3, label="Infidelity")
ax.axhline(1e-2, color="#E53935", ls="--", lw=1.8, label=r"Reference $10^{-2}$ (99% fidelity)")
ax.axhline(1e-3, color="#2A8C36", ls=":", lw=2, label=r"Reference $10^{-3}$ (99.9% fidelity)")
ax.set_yscale("log")
ax.set_xticks(NBAR, XTICKS)
ax.set_xlim(-.7, 20.7)
ax.set_ylim(7.5e-4, .16)
ax.grid(True, which="major", color="#d9dee3", lw=.8)
ax.grid(True, which="minor", axis="y", color="#eef0f2", lw=.6)
ax.legend(loc="center right", fontsize=10.5, framealpha=.95)
save(fig, "infidelity_single_graph_7points_clean")

print("nbar,total,weight1,weight2,infidelity (all in percent)")
for i, n in enumerate(NBAR):
    print(f"{n:g}," + ",".join(f"{100*v[i]:.6f}" for v in [TOTAL, W1, W2, INFIDELITY]))
print("largest non-II at nbar20", LABELS[1+PROBS[-1, 1:].argmax()])
print("XX fraction of total at nbar20", PROBS[-1, LABELS.index("XX")]/TOTAL[-1])
print("Saved in", OUT)
