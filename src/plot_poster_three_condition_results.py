"""Poster plots of infidelity, generator components, and the full diamond norm.

Use one matched 100-us dataset for all three panels. No QPT is rerun.
The stored diamond *distances* are checked against the same channels, and
multiplied by two to display ||E - E_P||_diamond without a factor of 1/2.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.linalg import expm, logm

from drive_calibration_qpt_analysis import project_trace_normalized_chi_to_cptp
from ms_gate_functions import superoperator_to_ptm
from noise_error_structure import _decompose_generator_taxonomy
from pauli_channel_distance import (
    chi_to_choi, diamond_bounds, diamond_distance_sdp,
    pauli_basis, pauli_twirl_chi, qutip_chi_to_canonical,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/matched_pulse_calibration_sweep/100us"
OUTPUT = ROOT / "figures/poster_three_conditions"
WIDTH_CM, HEIGHT_CM = 20.51, 14.7
NBARS = [0.01, 1., 2., 3., 4.]
CONDITIONS = ("standard_nominal", "standard", "smooth_detuning")
LABELS = ("Normal", "Calibrated", "Pulse Shaping & Calibrated")
COLORS = ("#68737B", "#0072B2", "#008C69")
MARKERS = ("o", "s", "^")
TERMS = ("H:XX", "S:XX", "S:IX", "S:XI", "C:IX,XI")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_results():
    summary = pd.read_csv(SOURCE / "summary.csv")
    distances = pd.read_csv(SOURCE / "diamond_distances.csv")
    labels, paulis = pauli_basis()
    rows, coefficients, diagnostics = [], [], []
    for condition, display in zip(CONDITIONS, LABELS):
        selected = summary.loc[summary.condition == condition].sort_values("n_bar")
        assert selected.n_bar.tolist() == NBARS
        assert distances.loc[distances.condition == condition].sort_values("n_bar").n_bar.tolist() == NBARS
        for point in selected.itertuples(index=False):
            path = SOURCE / f"{condition}_{point.n_bar:g}.npz"
            with np.load(path, allow_pickle=False) as saved:
                raw = saved["chi"]
                np.testing.assert_allclose(saved["gate_time_s"], 100e-6, atol=1e-15)
                np.testing.assert_allclose(saved["scale"], point.amplitude_scale, atol=1e-12)
            assert raw.shape == (16, 16) and np.isfinite(raw).all()
            np.testing.assert_allclose(raw, raw.conj().T, atol=1e-10)
            np.testing.assert_allclose(np.trace(raw), 1., atol=1e-10)
            superop, chi, status = project_trace_normalized_chi_to_cptp(raw)
            assert status["min_choi_eigenvalue"] >= -1e-11
            assert status["tp_frobenius_error"] <= 1e-11
            infidelity = 80 * (1 - chi[0, 0].real)
            np.testing.assert_allclose(infidelity, point.infidelity_percent, atol=1e-9, rtol=0)
            ptm = superoperator_to_ptm(superop)
            generator = logm(ptm)
            assert np.linalg.norm(generator.imag) < 1e-8
            fit = _decompose_generator_taxonomy(generator.real)
            residual = np.linalg.norm(fit["residual"]) / np.linalg.norm(generator)
            exp_residual = np.linalg.norm(expm(generator) - ptm) / np.linalg.norm(ptm)
            assert residual < 1e-8 and exp_residual < 1e-10
            values = {f"{sector}:{term}": float(value)
                      for (sector, term), value in zip(fit["metadata"], fit["coefficients"])}
            np.testing.assert_allclose(values["H:XX"], point.hxx, atol=1e-8, rtol=0)
            if condition != "standard_nominal":
                assert abs(values["H:XX"]) <= 2e-3
            for term, value in values.items():
                coefficients.append(dict(condition=condition, label=display,
                                         n_bar=point.n_bar, term=term, coefficient=value))

            cached = distances.loc[(distances.condition == condition)
                                   & (distances.n_bar == point.n_bar)].squeeze()
            assert bool(cached.sdp_accepted)
            canonical = qutip_chi_to_canonical(chi, labels)
            delta_choi = chi_to_choi(canonical - pauli_twirl_chi(canonical), paulis)
            bounds = diamond_bounds(delta_choi, 4)
            estimate = float(cached.diamond_distance_estimate)
            assert bounds["diamond_lower_choi"] - 1e-9 <= estimate
            assert estimate <= bounds["diamond_upper_abs_choi"] + 1e-9
            assert cached.diamond_sdp_lower - 1e-12 <= estimate <= cached.diamond_sdp_upper + 1e-12
            fresh = None
            # Recheck the three highlighted nbar=4 endpoints with the SDP.
            if point.n_bar == 4.:
                fresh = diamond_distance_sdp(delta_choi, 4)
                assert fresh["sdp_accepted"]
                np.testing.assert_allclose(fresh["diamond_distance_estimate"], estimate,
                                           rtol=2e-5, atol=2e-9)
            rows.append(dict(condition=condition, label=display, n_bar=point.n_bar,
                             infidelity_percent=float(infidelity),
                             amplitude_scale=float(point.amplitude_scale),
                             hxx=values["H:XX"],
                             diamond_norm=2 * estimate,
                             diamond_norm_lower=2 * float(cached.diamond_sdp_lower),
                             diamond_norm_upper=2 * float(cached.diamond_sdp_upper),
                             diamond_distance=estimate))
            diagnostics.append(dict(source=str(path.relative_to(ROOT)), sha256=sha256(path),
                                    projection=status, generator_fit_relative_residual=float(residual),
                                    generator_exponential_relative_residual=float(exp_residual),
                                    diamond_distance_bounds=bounds,
                                    fresh_endpoint_diamond_sdp=fresh))
        print("Verified:", display, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(coefficients), diagnostics


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 16,
        "axes.labelsize": 19, "xtick.labelsize": 16, "ytick.labelsize": 16,
        "legend.fontsize": 14, "axes.linewidth": 1.1,
        "xtick.direction": "out", "ytick.direction": "out",
        "svg.fonttype": "path", "savefig.facecolor": "white",
    })


def finish_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=5, width=1.1, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5E7EB", linewidth=.7)


def figure():
    return plt.figure(figsize=(WIDTH_CM / 2.54, HEIGHT_CM / 2.54), facecolor="white")


def save(fig, name, output_dir=OUTPUT):
    # Preserve exact canvas dimensions; never use bbox_inches="tight".
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        box = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        if box.x0 < -.001 or box.y0 < -.001 or box.x1 > 1.001 or box.y1 > 1.001:
            raise ValueError(f"Clipped axis content in {name}: {box}")
    for extension in ("png", "svg"):
        fig.savefig(output_dir / f"{name}.{extension}", dpi=600)
    fig.savefig(output_dir / f"{name}_preview.png", dpi=150)
    plt.close(fig)


def draw_curves(data, field, name, ylabel, logarithmic=False):
    fig = figure()
    ax = fig.add_axes([.17, .16, .79, .80])
    for condition, label, color, marker in zip(CONDITIONS, LABELS, COLORS, MARKERS):
        points = data.loc[data.condition == condition].sort_values("n_bar")
        ax.plot(points.n_bar, points[field], label=label, color=color,
                marker=marker, lw=2.5, ms=8, mfc="white", mew=1.9)
        if logarithmic:
            error = np.maximum(0., np.vstack([
                points[field] - points.diamond_norm_lower,
                points.diamond_norm_upper - points[field],
            ]))
            ax.errorbar(points.n_bar, points[field], yerr=error, fmt="none",
                        color=color, elinewidth=1, capsize=2)
    ax.set(xlabel=r"Initial mean phonon number $\bar n$", ylabel=ylabel,
           xlim=(-.14, 4.16))
    ax.set_xticks(NBARS, ["0.01", "1", "2", "3", "4"])
    if logarithmic:
        ax.set(yscale="log", ylim=(4e-4, .5))
        ax.set_yticks([1e-3, 1e-2, 1e-1])
    else:
        ax.set(ylim=(0, 1.42), yticks=np.arange(0, 1.41, .2))
    ax.legend(loc="upper left", frameon=False, handlelength=2.5, labelspacing=.55)
    ax.text(.98, .98, r"$t_g=100\,\mu\mathrm{s}$", transform=ax.transAxes,
            ha="right", va="top", fontsize=14, color="#555555")
    finish_axis(ax)
    save(fig, name)


def draw_generator(coefficients):
    snapshot = coefficients.loc[coefficients.n_bar == 4.].pivot(
        index="term", columns="condition", values="coefficient")
    # Display the five largest terms across all three conditions at nbar=4.
    selected = snapshot[list(CONDITIONS)].abs().max(axis=1).nlargest(5).index
    assert set(selected) == set(TERMS)
    fig = figure()
    top = fig.add_axes([.15, .62, .81, .21])
    bottom = fig.add_axes([.15, .15, .81, .32])
    legend_labels = ["Normal", "Calibrated", "Pulse Shaping\n& Calibrated"]
    legend = fig.legend([Patch(facecolor=color) for color in COLORS], legend_labels,
                       loc="upper center", bbox_to_anchor=(.53, .995), ncol=3,
                       frameon=False, fontsize=14, handlelength=1.6, columnspacing=1.6)
    fig.text(.55, .855, r"$t_g=100\,\mu\mathrm{s}$,  $\bar n=4$", ha="center", fontsize=13,
             color="#555555")
    hxx = snapshot.loc["H:XX", list(CONDITIONS)].to_numpy() * 1000
    top.bar(np.arange(3), hxx, width=.50, color=COLORS)
    for index, value in enumerate(hxx):
        top.scatter(index, value, color=COLORS[index], marker=MARKERS[index], s=35, zorder=4)
        top.annotate(f"{value:+.3f}", (index, max(value, 0)), xytext=(0, 5),
                     textcoords="offset points", ha="center",
                     va="bottom", fontsize=13)
    top.axhline(0, color="0.5", lw=.8)
    top.set(xlim=(-.7, 2.7), ylim=(-17, 90), yticks=[0, 40, 80], xticks=[],
            ylabel=r"$10^3 h_{XX}$")
    top.set_title("Coherent rotation", loc="left", fontsize=15, pad=7)
    names = TERMS[1:]
    for index, (condition, color) in enumerate(zip(CONDITIONS, COLORS)):
        values = snapshot.loc[list(names), condition].to_numpy() * 1000
        bottom.bar(np.arange(len(names)) + (index - 1) * .23, values,
                   width=.21, color=color)
    bottom.set_xticks(np.arange(4), [r"$s_{XX}$", r"$s_{IX}$", r"$s_{XI}$", r"$c_{IX,XI}$"])
    bottom.set(ylim=(0, 6.1), yticks=[0, 2, 4, 6], ylabel=r"$10^3\times$ coefficient",
               xlabel="Generator component")
    bottom.set_title("Stochastic and correlated terms", loc="left", fontsize=15, pad=8)
    for ax in (top, bottom):
        finish_axis(ax)
    fig.canvas.draw()
    box = legend.get_window_extent().transformed(fig.transFigure.inverted())
    assert 0 <= box.x0 < box.x1 <= 1 and 0 <= box.y0 < box.y1 <= 1
    save(fig, "generator_components_nbar4_100us")
    snapshot.loc[list(TERMS), list(CONDITIONS)].to_csv(OUTPUT / "generator_displayed_terms_nbar4.csv")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results, coefficients, diagnostics = load_verified_results()
    style()
    draw_curves(results, "infidelity_percent", "infidelity_100us",
                "Average gate infidelity (%)")
    draw_curves(results, "diamond_norm", "diamond_norm_to_pauli_100us",
                "Diamond norm\n" + r"$\|\mathcal{E}-\mathcal{E}_{\mathrm{P}}\|_{\diamond}$", True)
    draw_generator(coefficients)
    results.to_csv(OUTPUT / "metrics_all_nbar.csv", index=False)
    coefficients.to_csv(OUTPUT / "generator_all_240_components_all_nbar.csv", index=False)
    endpoint = results.loc[results.n_bar == 4.].copy()
    endpoint.to_csv(OUTPUT / "metrics_nbar4.csv", index=False)
    metadata = dict(
        width_cm=WIDTH_CM, height_cm=HEIGHT_CM, png_dpi=600,
        gate_time_us=100., pulse_shaping="Hughes-type smooth detuning",
        conditions=dict(zip(CONDITIONS, LABELS)),
        condition_meanings={
            "Normal": "Rectangular pulse, nominal amplitude",
            "Calibrated": "Rectangular pulse, amplitude calibrated separately at each nbar",
            "Pulse Shaping & Calibrated": "Hughes-type pulse, amplitude calibrated separately at each nbar",
        },
        noise="All nominal noise sources; fixed scattering rates",
        error_channel="E = G composed with inverse ideal gate (post-gate noise)",
        infidelity_definition="100 * (1-F_avg) = 80*(1-chi_II_II), in percent",
        generator_definition="K = log(R_error), full 240-element H/S/C/A decomposition; signed coefficients per gate",
        generator_display="Five largest coefficients by maximum absolute value across the three nbar=4 channels",
        diamond_norm_definition="||E - PauliTwirl(E)||_diamond = 2 * stored diamond distance",
        diamond_estimate_note="Stored accepted SDP estimates; Choi bounds checked at all 15 points and SDP rerun at the three nbar=4 endpoints",
        source_summary_sha256=sha256(SOURCE / "summary.csv"),
        source_diamond_sha256=sha256(SOURCE / "diamond_distances.csv"),
        validation=diagnostics,
    )
    (OUTPUT / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(endpoint[["label", "infidelity_percent", "hxx", "diamond_norm"]].to_string(index=False))
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
