"""Plot saved 100-us error-channel chi matrices before and after pulse shaping.

The saved trace-one QuTiP/Pauli convention is retained, as in Results.ipynb.
Only the displayed II,II entry is masked. No QPT or projection is rerun.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/matched_pulse_calibration_sweep/100us"
LABELS = [p + q for p in "IXYZ" for q in "IXYZ"]


def read_condition(condition, nbar):
    path = SOURCE / f"{condition}_{nbar:g}.npz"
    with np.load(path, allow_pickle=False) as saved:
        chi = saved["chi"].copy()
        scale = float(saved["scale"])
        duration = float(saved["gate_time_s"])
    assert chi.shape == (16, 16) and np.isfinite(chi).all()
    assert np.isclose(duration, 100e-6, rtol=0, atol=1e-12)
    assert np.isclose(np.trace(chi), 1, rtol=0, atol=1e-10)
    assert np.allclose(chi, chi.conj().T, rtol=0, atol=1e-10)
    assert np.linalg.eigvalsh(chi).min() >= -1e-10
    with (SOURCE / "summary.csv").open() as stream:
        row, = [r for r in csv.DictReader(stream)
                if r["condition"] == condition and float(r["n_bar"]) == nbar]
    assert np.isclose(scale, float(row["amplitude_scale"]), rtol=0, atol=1e-12)
    assert abs(80 * (1 - chi[0, 0].real) - float(row["infidelity_percent"])) < 1e-7
    if condition != "standard_nominal":
        assert abs(float(row["hxx"])) <= 2e-3
    return chi, {
        "source": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "amplitude_scale": scale,
        "chi_II_II": float(chi[0, 0].real),
        "hxx": float(row["hxx"]),
        "infidelity_percent": float(row["infidelity_percent"]),
        "real_chi_II_XX": float(chi[0, 5].real),
        "imag_chi_II_XX": float(chi[0, 5].imag),
        "hermiticity_error": float(np.linalg.norm(chi - chi.conj().T)),
        "minimum_eigenvalue": float(np.linalg.eigvalsh(chi).min()),
    }


def draw_comparison(before, after, metadata, nbar, calibrated_baseline, output_dir,
                    no_headings=False, no_annotations=False):
    axis_fontsize = 20 if no_headings else 11
    tick_fontsize = 16 if no_headings else 9
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.titlesize": 13, "pdf.fonttype": 42})
    shown = [matrix.copy() for matrix in (before, after)]
    for matrix in shown:
        matrix[0, 0] = 0
    largest = max(max(np.abs(m.real).max(), np.abs(m.imag).max()) for m in shown)
    limit = float(10 ** np.ceil(np.log10(largest)))
    norm = SymLogNorm(linthresh=1e-6, vmin=-limit, vmax=limit, base=10)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e4e7eb")
    mask = np.zeros((16, 16), dtype=bool)
    mask[0, 0] = True

    fig = plt.figure(figsize=(13.8 if no_headings else 12.2, 11.6), facecolor="white")
    grid = fig.add_gridspec(
        2, 3, left=.085 if no_headings else .075,
        right=.91 if no_annotations else (.87 if no_headings else .91),
        bottom=.095 if no_annotations else (.14 if no_headings else .13),
        top=.97 if no_headings else .86, width_ratios=[1, 1, .045],
        wspace=.26 if no_headings else .22,
        hspace=.25 if no_annotations else (.36 if no_headings else .48))
    row_names = [
        "Before: rectangular pulse (amplitude calibrated)" if calibrated_baseline
        else "Before: rectangular pulse (nominal amplitude)",
        "After: Hughes-shaped pulse + amplitude calibration",
    ]
    for i, (matrix, name, info) in enumerate(zip(shown, row_names, metadata)):
        axes = []
        for j, (part, label) in enumerate([(matrix.real, "Real part"),
                                           (matrix.imag, "Imaginary part")]):
            ax = fig.add_subplot(grid[i, j])
            axes.append(ax)
            im = ax.imshow(np.ma.array(part, mask=mask), cmap=cmap, norm=norm,
                           interpolation="nearest", origin="upper")
            ax.set_xticks(range(16), LABELS, rotation=90, fontsize=tick_fontsize)
            ax.set_yticks(range(16), LABELS, fontsize=tick_fontsize)
            ax.tick_params(length=0, pad=4)
            if not no_headings:
                ax.set_title(label, pad=10)
            ax.set_xlabel("Pauli index n", labelpad=7, fontsize=axis_fontsize)
            if j == 0:
                ax.set_ylabel("Pauli index m", labelpad=7, fontsize=axis_fontsize)
            for border in (3.5, 7.5, 11.5):
                ax.axhline(border, color="#666666", alpha=.22, linewidth=.55)
                ax.axvline(border, color="#666666", alpha=.22, linewidth=.55)
            ax.text(0, 0, "–", ha="center", va="center", color="#6b7280", fontsize=9)
        position = axes[0].get_position()
        if not no_headings:
            fig.text(position.x0, position.y1 + .052, name, fontsize=15,
                     weight="bold", color="#16283b", va="bottom")
        if not no_annotations:
            fig.text(position.x0, position.y0 - (.088 if no_headings else .066),
                     rf"$A/A_0={info['amplitude_scale']:.6f}$"
                     + rf"     $\chi_{{II,II}}={info['chi_II_II']:.6f}$"
                     + f"     Average infidelity = {info['infidelity_percent']:.4f}%",
                     fontsize=10.5, color="#374151")

    cax = fig.add_subplot(grid[:, 2])
    cb = fig.colorbar(im, cax=cax)
    powers = 10.0 ** np.arange(-5, int(round(np.log10(limit))) + 1)
    cb.set_ticks(np.r_[-powers[::-1], 0, powers])
    cb.ax.tick_params(labelsize=tick_fontsize)
    if not no_annotations:
        cb.set_label(r"Signed $\chi^{\mathrm{err}}_{mn}$  (common symmetric-log scale)",
                     fontsize=axis_fontsize, labelpad=13)
    if not no_headings:
        fig.suptitle(r"Error-channel $\chi$: before and after pulse shaping",
                     x=.49, y=.983, fontsize=20, weight="bold")
        fig.text(.49, .947, rf"$\bar n={nbar:g}$   |   $T=100\,\mu\mathrm{{s}}$   |   All nominal noise sources",
                 ha="center", fontsize=13)
    if not no_annotations:
        fig.text(.075, .017, r"$\mathcal{N}_{\mathrm{post}}=\mathcal{S}_{\mathrm{actual}}\mathcal{S}_{\mathrm{ideal}}^{-1}$"
                 + r".  Grey cell: $\chi_{II,II}$ hidden for display only.  Linear colour scale for $|\chi|\leq10^{-6}$.",
                 fontsize=10, color="#374151")
    baseline = "calibrated_rect" if calibrated_baseline else "nominal_rect"
    stem = f"chi_error_{baseline}_vs_calibrated_hughes_nbar_{nbar:g}_100us"
    if no_headings:
        stem += "_no_headings_large_labels"
    if no_annotations:
        stem += "_clean"
    for extension in ("png", "pdf"):
        destination = output_dir / f"{stem}.{extension}"
        fig.savefig(destination, dpi=180, facecolor="white")
        print(destination)
    plt.close(fig)
    return {"stem": stem, "colour_limit": limit, "linear_threshold": 1e-6,
            "headings": not no_headings, "axis_label_fontsize": axis_fontsize,
            "tick_label_fontsize": tick_fontsize, "annotations": not no_annotations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nbar", type=float, default=4.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--no-headings", action="store_true",
                        help="Remove all headings and enlarge axis labels and ticks.")
    parser.add_argument("--no-annotations", action="store_true",
                        help="Remove row metrics, footer, and colour-bar description.")
    parser.add_argument("--baseline", choices=("all", "standard_nominal", "standard"),
                        default="all")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    channels, metadata = {}, {}
    for condition in ("standard_nominal", "standard", "smooth_detuning"):
        channels[condition], metadata[condition] = read_condition(condition, args.nbar)
    plots = []
    baselines = ("standard_nominal", "standard") if args.baseline == "all" else (args.baseline,)
    for baseline in baselines:
        plots.append(draw_comparison(
            channels[baseline], channels["smooth_detuning"],
            [metadata[baseline], metadata["smooth_detuning"]], args.nbar,
            baseline == "standard", args.output_dir, no_headings=args.no_headings,
            no_annotations=args.no_annotations))
    provenance = {
        "n_bar": args.nbar, "gate_time_us": 100, "pauli_labels": LABELS,
        "convention": "Saved trace-one QuTiP Pauli convention, as in Results.ipynb",
        "channel": "N_post = S_actual @ inverse(S_ideal)",
        "display": "II,II masked; remaining matrix entries unchanged; shared scale within each figure",
        "conditions": metadata, "plots": plots,
    }
    suffix = "_no_headings_large_labels" if args.no_headings else ""
    if args.no_annotations:
        suffix += "_clean"
    path = args.output_dir / f"chi_error_pulse_shaping_nbar_{args.nbar:g}_100us{suffix}.json"
    path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
