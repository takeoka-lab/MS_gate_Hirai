"""Add calibrated Hughes infidelity to the original all-noise-on curve."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drive_calibration_qpt_analysis import project_trace_normalized_chi_to_cptp


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "results/noise_rate_nbar_sweep/sensitivity_vs_nominal.csv"
OUTPUT = ROOT / "figures/infidelity_nominal_rect_vs_calibrated_hughes_100us_clean"
MATCHED = ROOT / "results/matched_pulse_calibration_sweep/100us"


def verified_point(condition, nbar, summary):
    path = MATCHED / f"{condition}_{nbar:g}.npz"
    with np.load(path, allow_pickle=False) as data:
        raw = data["chi"]
        scale = float(data["scale"])
        assert np.isclose(float(data["gate_time_s"]), 100e-6, rtol=0, atol=1e-12)
    assert raw.shape == (16, 16) and np.isfinite(raw).all()
    assert np.allclose(raw, raw.conj().T, rtol=0, atol=1e-10)
    _, chi, status = project_trace_normalized_chi_to_cptp(raw)
    assert status["min_choi_eigenvalue"] >= -1e-11
    assert status["tp_frobenius_error"] <= 1e-11
    value = 80 * (1 - chi[0, 0].real)
    record = summary[condition, nbar]
    assert abs(value - float(record["infidelity_percent"])) < 1e-9
    assert np.isclose(scale, float(record["amplitude_scale"]), rtol=0, atol=1e-12)
    if condition == "smooth_detuning":
        assert abs(float(record["hxx"])) <= 2e-3
    return {"source": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "amplitude_scale": scale, "infidelity_percent": value,
            "projection_status": status}


def main():
    with ORIGINAL.open() as stream:
        original = {
            float(row["nbar"]): float(row["infidelity"])
            for row in csv.DictReader(stream)
            if row["noise_source"] == "motional_heating" and float(row["multiplier"]) == 1
        }
    occupations = [0.01, 1., 2., 3., 4.]
    assert sorted(original) == occupations
    with (MATCHED / "summary.csv").open() as stream:
        summary = {(r["condition"], float(r["n_bar"])): r for r in csv.DictReader(stream)}
    rows, provenance = [], []
    for nbar in occupations:
        nominal = verified_point("standard_nominal", nbar, summary)
        shaped = verified_point("smooth_detuning", nbar, summary)
        # Preserve the source values of the attached blue curve. The separate
        # matched-pulse cache agrees within 2e-6 in absolute infidelity.
        difference = original[nbar] - nominal["infidelity_percent"] / 100
        assert abs(difference) < 2e-6
        before, after = 100 * original[nbar], shaped["infidelity_percent"]
        rows.append({"n_bar": nbar, "before_infidelity_percent": before,
                     "after_infidelity_percent": after,
                     "relative_reduction_percent": 100 * (1 - after / before),
                     "original_minus_matched_infidelity": difference})
        provenance.append({"n_bar": nbar, "matched_nominal": nominal,
                           "calibrated_hughes": shaped})

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16,
                         "axes.labelsize": 20, "xtick.labelsize": 16,
                         "ytick.labelsize": 16, "legend.fontsize": 15,
                         "pdf.fonttype": 42, "axes.linewidth": 1.1})
    fig, ax = plt.subplots(figsize=(9.0, 6.2), layout="constrained")
    ax.plot(occupations, [row["before_infidelity_percent"] for row in rows],
            "o-", color="#1f77b4", lw=2.4, ms=7,
            label="Before: rectangular")
    ax.plot(occupations, [row["after_infidelity_percent"] for row in rows],
            "s-", color="#d95f02", lw=2.4, ms=7,
            label="After: Hughes + calibration")
    ax.set_xlabel(r"Initial mean phonon number $\bar n$", labelpad=9)
    ax.set_ylabel("Average gate infidelity (%)", labelpad=10)
    ax.set_xticks(occupations, ["0.01", "1", "2", "3", "4"])
    ax.set_yticks(np.arange(0, 1.21, .2))
    ax.set_ylim(0, 1.3)
    ax.set_xlim(-.18, 4.2)
    ax.tick_params(length=5, pad=6)
    ax.legend(loc="upper left", frameon=False, handlelength=2.2)
    for extension in ("png", "pdf"):
        destination = OUTPUT.with_suffix("." + extension)
        fig.savefig(destination, dpi=220, facecolor="white")
        print(destination)
    plt.close(fig)
    with OUTPUT.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    OUTPUT.with_suffix(".json").write_text(json.dumps({
        "gate_time_us": 100,
        "noise": "All four nominal noise sources on; fixed photon-scattering rates",
        "before_source": str(ORIGINAL.relative_to(ROOT)),
        "before_selection": "noise_source == motional_heating and multiplier == 1",
        "after_source": "results/matched_pulse_calibration_sweep/100us/smooth_detuning_*.npz",
        "calibration": "Hughes amplitude calibrated separately at each n_bar",
        "definition": "infidelity_percent = 100*(1-F_avg)",
        "sources_and_validation": provenance,
    }, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
