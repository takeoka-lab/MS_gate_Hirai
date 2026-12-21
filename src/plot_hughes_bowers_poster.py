"""Plot the notebook's calibrated controls on a 20.51 x 14.7 cm canvas.

Only waveform definitions are loaded from the notebook; no QPT cells are run.
The reference-detuning search is repeated before applying saved nbar=4 scales.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import jv

import smooth_detuning_analysis as controls
from laser_pulse_optimization import (
    analytic_ms_average_gate_fidelity,
    ms_magnus_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/bowers_ramped_ms_gate.ipynb"
RESULTS = ROOT / "results/bowers_hughes_optimized"
STEM = ROOT / "figures/rectangular_hughes_bowers_waveforms_100us_nbar4_20p51x14p7cm"
WIDTH_CM, HEIGHT_CM = 20.51, 14.7
CONDITIONS = (("rect", "Rectangular"), ("hughes", "Hughes"), ("ramp", "Bowers"))


def reconstruct_controls():
    """Reuse the exact reference search and waveform functions from the notebook."""
    wanted = {
        "blackman_harris_rise", "reciprocal_progress", "bowers_reference",
        "infidelity", "optimize_references", "make_controls",
    }
    definitions = []
    notebook = json.loads(NOTEBOOK.read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        definitions.extend(node for node in tree.body
                           if isinstance(node, ast.FunctionDef) and node.name in wanted)
    if {node.name for node in definitions} != wanted:
        raise ValueError("Notebook waveform definitions have changed.")
    namespace = dict(
        np=np, jv=jv, controls=controls, replace=replace,
        ThreadPoolExecutor=ThreadPoolExecutor, minimize_scalar=minimize_scalar,
        analytic_ms_average_gate_fidelity=analytic_ms_average_gate_fidelity,
        ms_magnus_metrics=ms_magnus_metrics,
        points=20001, workers=1, target=np.pi / 4,
        search_bounds_hz=(8000., 80000.), search_grid_size=241,
    )
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(NOTEBOOK), "exec"), namespace)
    references = namespace["optimize_references"]()
    namespace["reference_pulses"] = references
    _, pulses = namespace["make_controls"](100.)
    summary = pd.read_csv(RESULTS / "summary.csv")
    metadata = {}
    for key, label in CONDITIONS:
        cache_path = RESULTS / f"T100_n4_{key}_calibrated.npz"
        with np.load(cache_path, allow_pickle=False) as cache:
            scale = float(cache["scale"])
        row = summary.loc[(summary.T_us == 100.) & (summary.n_bar == 4.)
                          & (summary.condition == key + "_calibrated")].squeeze()
        np.testing.assert_allclose(scale, row.scale, rtol=1e-12)
        pulse = pulses[key]
        pulse["A_rad_s"] = pulse["A_rad_s"] * scale
        assert np.isfinite(np.concatenate(list(pulse.values()))).all()
        np.testing.assert_allclose(pulse["time_s"][[0, -1]], [0., 100e-6], atol=1e-15)
        peak_khz = np.max(np.abs(pulse["A_rad_s"])) / (2 * np.pi * 1000)
        np.testing.assert_allclose(peak_khz, row.peak_kHz, rtol=1e-9)
        reference = references.get(key, pulse)
        metadata[label] = dict(
            calibration_file=str(cache_path.relative_to(ROOT)), scale=scale,
            peak_drive_khz=float(peak_khz),
            detuning_min_khz=float(np.min(pulse["delta_rad_s"]) / (2 * np.pi * 1000)),
            detuning_max_khz=float(np.max(pulse["delta_rad_s"]) / (2 * np.pi * 1000)),
            reference_duration_us=float(reference["time_s"][-1] * 1e6),
            reference_detuning_min_hz=float(np.min(reference["delta_rad_s"]) / (2 * np.pi)),
        )
    np.testing.assert_allclose(pulses["hughes"]["time_s"], pulses["ramp"]["time_s"], atol=1e-15)
    np.testing.assert_allclose(pulses["hughes"]["time_s"], pulses["rect"]["time_s"], atol=1e-15)
    return pulses, metadata


def main():
    pulses, metadata = reconstruct_controls()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 16,
        "axes.labelsize": 18, "xtick.labelsize": 16, "ytick.labelsize": 16,
        "legend.fontsize": 17, "axes.linewidth": 1.1,
        "xtick.direction": "out", "ytick.direction": "out",
        "svg.fonttype": "path", "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 1, sharex=True,
                             figsize=(WIDTH_CM / 2.54, HEIGHT_CM / 2.54))
    fig.subplots_adjust(left=.205, right=.97, bottom=.13, top=.86, hspace=.20)
    for key, label, color, style in (
        ("rect", "Rectangular", "#0072B2", (0, (5, 2, 1, 2))),
        ("hughes", "Hughes", "#008C69", "-"),
        ("ramp", "Bowers", "#D55E00", (0, (5, 2.3))),
    ):
        pulse = pulses[key]
        time_us = pulse["time_s"] * 1e6
        for ax, field in zip(axes, ("A_rad_s", "delta_rad_s")):
            ax.plot(time_us, pulse[field] / (2 * np.pi * 1000),
                    label=label, color=color, lw=2.7, ls=style,
                    solid_capstyle="round", dash_capstyle="round")
    axes[0].axhline(0, color="0.55", lw=.8, zorder=0)
    axes[0].set(ylabel="Effective drive\n" + r"$A(t)/(2\pi)$ (kHz)",
                ylim=(-14, 14), yticks=[-10, 0, 10])
    axes[1].set(ylabel="Detuning\n" + r"$\Delta(t)/(2\pi)$ (kHz)",
                xlabel=r"Time ($\mu$s)", ylim=(-60, 1750), yticks=[0, 500, 1000, 1500])
    for ax in axes:
        ax.set_xlim(0, 100)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=5, width=1.1, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5E7EB", lw=.7)
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.55, .995),
                        ncol=3, frameon=False, handlelength=2.5, columnspacing=1.2,
                        fontsize=16)
    fig.text(.575, .895, r"$T=100\,\mu\mathrm{s}$   $\bar n=4$   amplitude calibrated",
             ha="center", va="center", fontsize=12, color="#555555")
    STEM.parent.mkdir(exist_ok=True)
    fig.canvas.draw()
    legend_bounds = legend.get_window_extent().transformed(fig.transFigure.inverted())
    if not (0 <= legend_bounds.x0 < legend_bounds.x1 <= 1):
        raise ValueError("Legend extends beyond the fixed-size canvas.")
    # Deliberately retain the full canvas: tight cropping changes physical size.
    for extension in ("png", "svg"):
        fig.savefig(STEM.with_suffix("." + extension), dpi=600)
    fig.savefig(STEM.with_name(STEM.name + "_preview").with_suffix(".png"), dpi=150)
    plt.close(fig)

    samples = {"time_us": pulses["hughes"]["time_s"] * 1e6}
    for key, label in CONDITIONS:
        for field, column in (("A_rad_s", "drive_khz"), ("delta_rad_s", "detuning_khz")):
            samples[label.lower() + "_" + column] = pulses[key][field] / (2 * np.pi * 1000)
    pd.DataFrame(samples).to_csv(STEM.with_suffix(".csv"), index=False)
    metadata.update(dict(
        width_cm=WIDTH_CM, height_cm=HEIGHT_CM, png_dpi=600,
        gate_time_us=100, n_bar=4,
        waveform_source=str(NOTEBOOK.relative_to(ROOT)),
        conventions=[
            "Signed effective drive A in the repository optical MS Hamiltonian.",
            "Positive detuning; all three waveforms have a duration of 100 us.",
            "Rectangular drive is calibrated at nbar=4; detuning remains 10 kHz.",
            "Bowers ideal spin echo represented by the second-arm force sign reversal.",
            "Bowers endpoint smoothing uses the notebook's 10% reciprocal-ramp caps.",
            "Saved amplitude calibrations are applied; no QPT simulations rerun.",
        ],
        references=["https://arxiv.org/html/2510.17286", "https://arxiv.org/html/2511.14364"],
    ))
    STEM.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    print("Saved:", STEM)


if __name__ == "__main__":
    main()
