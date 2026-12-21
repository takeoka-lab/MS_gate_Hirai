"""Compare rectangular, calibrated, Hughes and optimized Bowers gate results.

All four conditions come from the same optimized-waveform sweep. Compute the
Pauli-twirl diamond norm directly from each saved channel; do not rerun QPT.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.linalg import expm, logm

from drive_calibration_qpt_analysis import project_trace_normalized_chi_to_cptp
from ms_gate_functions import superoperator_to_ptm
from noise_error_structure import _decompose_generator_taxonomy
from pauli_channel_distance import (
    chi_to_choi, diamond_distance_sdp, pauli_basis,
    pauli_twirl_chi, qutip_chi_to_canonical,
)
from plot_hughes_bowers_poster import reconstruct_controls
from plot_poster_three_condition_results import (
    WIDTH_CM, HEIGHT_CM, NBARS, TERMS, figure, finish_axis, save, style,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/bowers_hughes_optimized"
OUTPUT = ROOT / "figures/poster_four_conditions"
CONDITIONS = ("rect_nominal", "rect_calibrated", "hughes_calibrated", "ramp_calibrated")
LABELS = ("Normal", "Calibrated", "Hughes + Calibrated", "Bowers (opt.) + Calibrated")
COLORS = ("#68737B", "#0072B2", "#008C69", "#D55E00")
MARKERS = ("o", "s", "^", "D")
STYLES = ("-", "-", "-", (0, (4, 2)))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_results():
    summary = pd.read_csv(SOURCE / "summary.csv")
    stored_coefficients = pd.read_csv(SOURCE / "hsca.csv").set_index(
        ["T_us", "n_bar", "condition", "term"])["coefficient"].sort_index()
    labels, paulis = pauli_basis()
    metrics, coefficients, diagnostics = [], [], []
    # The optimized sweep uses one shared phonon cutoff for each occupation.
    assert summary.groupby(["T_us", "n_bar"]).phonon_dim.nunique().eq(1).all()
    for condition, display in zip(CONDITIONS, LABELS):
        selected = summary.loc[(summary.condition == condition) & (summary.T_us == 100.)].sort_values("n_bar")
        assert selected.n_bar.tolist() == NBARS
        for point in selected.itertuples(index=False):
            path = SOURCE / f"T100_n{point.n_bar:g}_{condition}.npz"
            with np.load(path, allow_pickle=False) as saved:
                raw = saved["chi"]
                np.testing.assert_allclose(saved["scale"], point.scale, atol=1e-12, rtol=0)
                signature = str(saved["signature"]) if "signature" in saved else None
            assert raw.shape == (16, 16) and np.isfinite(raw).all()
            np.testing.assert_allclose(raw, raw.conj().T, atol=1e-10)
            np.testing.assert_allclose(np.trace(raw), 1., atol=1e-10)
            superop, chi, status = project_trace_normalized_chi_to_cptp(raw)
            assert status["min_choi_eigenvalue"] >= -1e-11
            assert status["tp_frobenius_error"] <= 1e-11
            infidelity = float(80 * (1 - chi[0, 0].real))
            np.testing.assert_allclose(infidelity, point.infidelity_percent, atol=1e-9, rtol=0)
            ptm = superoperator_to_ptm(superop)
            generator = logm(ptm)
            assert np.linalg.norm(generator.imag) < 1e-8
            fit = _decompose_generator_taxonomy(generator.real)
            residual = float(np.linalg.norm(fit["residual"]) / np.linalg.norm(generator))
            exp_residual = float(np.linalg.norm(expm(generator) - ptm) / np.linalg.norm(ptm))
            assert residual < 1e-8 and exp_residual < 1e-10
            values = {f"{sector}:{term}": float(value)
                      for (sector, term), value in zip(fit["metadata"], fit["coefficients"])}
            np.testing.assert_allclose(values["H:XX"], point.hxx, atol=1e-8, rtol=0)
            if condition != "rect_nominal":
                assert abs(values["H:XX"]) <= 2e-3
            expected = stored_coefficients.loc[(100., point.n_bar, condition)]
            np.testing.assert_allclose([values[t] for t in expected.index], expected.to_numpy(),
                                       atol=1e-10, rtol=1e-7)
            for term, value in values.items():
                coefficients.append(dict(condition=condition, label=display, n_bar=point.n_bar,
                                         term=term, coefficient=value))
            canonical = qutip_chi_to_canonical(chi, labels)
            delta = chi_to_choi(canonical - pauli_twirl_chi(canonical), paulis)
            sdp = diamond_distance_sdp(delta, 4)
            if not sdp["sdp_accepted"]:
                raise RuntimeError(f"Diamond SDP bracket did not pass: {condition}, {point.n_bar}")
            metrics.append(dict(
                condition=condition, label=display, n_bar=point.n_bar,
                gate_time_us=100., phonon_dim=int(point.phonon_dim),
                infidelity_percent=infidelity, amplitude_scale=float(point.scale),
                hxx=values["H:XX"],
                diamond_norm=2 * sdp["diamond_distance_estimate"],
                diamond_norm_lower=2 * sdp["diamond_sdp_lower"],
                diamond_norm_upper=2 * sdp["diamond_sdp_upper"],
                diamond_distance=sdp["diamond_distance_estimate"],
            ))
            diagnostics.append(dict(
                source=str(path.relative_to(ROOT)), sha256=sha256(path), signature=signature,
                projection=status, generator_fit_relative_residual=residual,
                generator_exponential_relative_residual=exp_residual, diamond_sdp=sdp,
            ))
            print(f"Verified {display}, nbar={point.n_bar:g}", flush=True)
    return pd.DataFrame(metrics), pd.DataFrame(coefficients), diagnostics


def add_legend(fig, bars=False):
    if bars:
        handles = [Patch(facecolor=c) for c in COLORS]
    else:
        handles = [Line2D([], [], color=c, marker=m, ls=s, lw=2.5, ms=7,
                          mfc="white", mew=1.8)
                   for c, m, s in zip(COLORS, MARKERS, STYLES)]
    legend = fig.legend(handles, LABELS, loc="upper center", bbox_to_anchor=(.53, .995),
                        ncol=2, frameon=False, fontsize=13.5, handlelength=2.1,
                        columnspacing=1.8, labelspacing=.5)
    fig.canvas.draw()
    box = legend.get_window_extent().transformed(fig.transFigure.inverted())
    assert 0 <= box.x0 < box.x1 <= 1 and 0 <= box.y0 < box.y1 <= 1


def draw_curves(data, field, name, ylabel, logarithmic=False):
    fig = figure()
    ax = fig.add_axes([.17, .16, .79, .65])
    add_legend(fig)
    fig.text(.57, .84, r"$t_g=100\,\mu\mathrm{s}$", ha="center", fontsize=14, color="#555555")
    for condition, color, marker, linestyle in zip(CONDITIONS, COLORS, MARKERS, STYLES):
        points = data.loc[data.condition == condition].sort_values("n_bar")
        ax.plot(points.n_bar, points[field], color=color, ls=linestyle, marker=marker,
                lw=2.5, ms=8, mfc="white", mew=1.8)
        if logarithmic:
            error = np.maximum(0., np.vstack([
                points[field] - points.diamond_norm_lower,
                points.diamond_norm_upper - points[field],
            ]))
            ax.errorbar(points.n_bar, points[field], yerr=error, fmt="none",
                        color=color, elinewidth=1, capsize=2)
    ax.set(xlabel=r"Initial mean phonon number $\bar n$", ylabel=ylabel, xlim=(-.14, 4.16))
    ax.set_xticks(NBARS, ["0.01", "1", "2", "3", "4"])
    if logarithmic:
        ax.set(yscale="log", ylim=(4e-4, .21), yticks=[1e-3, 1e-2, 1e-1])
    else:
        ax.set(ylim=(0, 1.35), yticks=np.arange(0, 1.21, .2))
    finish_axis(ax)
    save(fig, name, output_dir=OUTPUT)


def draw_generator(coefficients):
    snapshot = coefficients.loc[coefficients.n_bar == 4.].pivot(
        index="term", columns="condition", values="coefficient")
    selected = snapshot[list(CONDITIONS)].abs().max(axis=1).nlargest(5).index
    assert set(selected) == set(TERMS)
    fig = figure()
    add_legend(fig, bars=True)
    fig.text(.57, .825, r"$t_g=100\,\mu\mathrm{s}$,  $\bar n=4$", ha="center", fontsize=13,
             color="#555555")
    top = fig.add_axes([.15, .60, .81, .18])
    bottom = fig.add_axes([.15, .15, .81, .31])
    hxx = snapshot.loc["H:XX", list(CONDITIONS)].to_numpy() * 1000
    top.bar(np.arange(4), hxx, width=.52, color=COLORS)
    for index, value in enumerate(hxx):
        top.scatter(index, value, color=COLORS[index], marker=MARKERS[index], s=35, zorder=4)
        top.annotate(f"{value:+.3f}", (index, max(value, 0)), xytext=(0, 5),
                     textcoords="offset points", ha="center", va="bottom", fontsize=13)
    top.axhline(0, color="0.5", lw=.8)
    top.set(xlim=(-.7, 3.7), ylim=(-17, 95), yticks=[0, 40, 80], xticks=[],
            ylabel=r"$10^3 h_{XX}$")
    top.set_title("Coherent rotation", loc="left", fontsize=15, pad=7)
    names = TERMS[1:]
    for index, (condition, color) in enumerate(zip(CONDITIONS, COLORS)):
        bottom.bar(np.arange(4) + (index - 1.5) * .19,
                   snapshot.loc[list(names), condition].to_numpy() * 1000,
                   width=.175, color=color)
    bottom.set_xticks(np.arange(4), [r"$s_{XX}$", r"$s_{IX}$", r"$s_{XI}$", r"$c_{IX,XI}$"])
    bottom.set(ylim=(0, 6.1), yticks=[0, 2, 4, 6], ylabel=r"$10^3\times$ coefficient",
               xlabel="Generator component")
    bottom.set_title("Stochastic and correlated terms", loc="left", fontsize=15, pad=8)
    for ax in (top, bottom):
        finish_axis(ax)
    save(fig, "generator_components_nbar4_100us", output_dir=OUTPUT)
    snapshot.loc[list(TERMS), list(CONDITIONS)].to_csv(OUTPUT / "generator_displayed_terms_nbar4.csv")


def draw_all(metrics, coefficients):
    style()
    draw_curves(metrics, "infidelity_percent", "infidelity_100us", "Average gate infidelity (%)")
    draw_curves(metrics, "diamond_norm", "diamond_norm_to_pauli_100us",
                "Diamond norm\n" + r"$\|\mathcal{E}-\mathcal{E}_{\mathrm{P}}\|_{\diamond}$", True)
    draw_generator(coefficients)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Reconstruct the notebook's optimized controls, without running QPT cells.
    # This also verifies calibrated amplitudes against the same sweep summary.
    _, waveform_metadata = reconstruct_controls()
    results, coefficients, diagnostics = load_verified_results()
    results.to_csv(OUTPUT / "metrics_all_nbar.csv", index=False)
    coefficients.to_csv(OUTPUT / "generator_all_240_components_all_nbar.csv", index=False)
    endpoint = results.loc[results.n_bar == 4.]
    endpoint.to_csv(OUTPUT / "metrics_nbar4.csv", index=False)
    metadata = dict(
        width_cm=WIDTH_CM, height_cm=HEIGHT_CM, png_dpi=600, gate_time_us=100.,
        source_dataset=str(SOURCE.relative_to(ROOT)),
        conditions=dict(zip(CONDITIONS, LABELS)),
        pulse_shaping_conditions=["hughes_calibrated", "ramp_calibrated"],
        waveform_parameters_at_nbar4=waveform_metadata,
        optimization="Reference minimum detuning optimized at nbar=0.01 in the first-order, noise-free Magnus model with fixed peak drive; compressed to 100 us, then amplitude calibrated by noisy QPT at each nbar",
        bowers_echo="Ideal echo represented by the second-arm effective-force sign reversal",
        noise="All nominal noise sources; fixed scattering rates",
        error_channel="E = G composed with inverse ideal gate (post-gate noise)",
        infidelity_definition="100*(1-F_avg) = 80*(1-chi_II_II), percent",
        generator_definition="K = log(R_error), full H/S/C/A decomposition; signed coefficients per gate",
        generator_display="Five largest terms by maximum absolute coefficient across all four nbar=4 channels",
        diamond_norm_definition="||E - PauliTwirl(E)||_diamond, no factor of 1/2",
        diamond_estimate_note="Fresh primal/dual SDP at all 20 points, with accepted numerical bounds",
        source_summary_sha256=sha256(SOURCE / "summary.csv"),
        source_hsca_sha256=sha256(SOURCE / "hsca.csv"),
        validation=diagnostics,
    )
    (OUTPUT / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    draw_all(results, coefficients)
    print(endpoint[["label", "infidelity_percent", "hxx", "diamond_norm"]].to_string(index=False))
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
