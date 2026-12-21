"""Reaggregate completed LER runs and make comparisons; no quantum simulation."""

import hashlib
import json
import os
from pathlib import Path
from statistics import NormalDist

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/ms_gate_ler_analysis_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
ROOT = next(p for p in RUN.parents if (p / "src/pauli_channel_distance.py").is_file())
ORDER = ["nominal_rectangular", "calibrated_rectangular", "calibrated_hughes"]
LABELS = ["Uncalibrated rectangular", "Calibrated rectangular", "Calibrated Hughes"]
MODELS = ["full", "twirled_stim"]
Z = NormalDist().inv_cdf(0.975)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(k, n):
    p = k / n
    center = (p + Z**2 / (2*n)) / (1 + Z**2/n)
    radius = Z*np.sqrt(p*(1-p)/n + Z**2/(4*n*n)) / (1 + Z**2/n)
    return max(0., center-radius), min(1., center+radius)


def compare(a, b):
    p, q = a.ler, b.ler
    low_a, high_a = wilson(a.failures, a.shots)
    low_b, high_b = wilson(b.failures, b.shots)
    delta = p-q
    lo = max(-1., delta - np.hypot(p-low_a, high_b-q))
    hi = min(1., delta + np.hypot(high_a-p, q-low_b))
    ratio = p/q
    log_se = np.sqrt(1/a.failures - 1/a.shots + 1/b.failures - 1/b.shots)
    ratio_low, ratio_high = np.exp(np.log(ratio) + np.array([-1, 1])*Z*log_se)
    p_value = fisher_exact([[int(a.failures), int(a.shots-a.failures)],
                           [int(b.failures), int(b.shots-b.failures)]]).pvalue
    return dict(left_shots=int(a.shots), right_shots=int(b.shots),
                left_ler=p, right_ler=q, delta=delta, delta_ci95_low=lo,
                delta_ci95_high=hi, risk_ratio=ratio,
                risk_ratio_log_ci95_low=ratio_low, risk_ratio_log_ci95_high=ratio_high,
                relative_reduction=1-ratio, fisher_p=p_value, fisher_p_underflow=bool(p_value == 0),
                difference_resolved_95=bool(lo > 0 or hi < 0))


def holm(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


manifest = json.loads((RUN / "manifest.json").read_text())
metadata = json.loads((RUN / "metadata.json").read_text())
assert metadata["complete"] is True
assert metadata["settings"] == manifest
source = ROOT / manifest["source_run"]
for name, expected in manifest["source_sha256"].items():
    assert sha(source / name) == expected, name
for condition, spec in manifest["conditions"].items():
    assert sha(ROOT / spec["input"]) == spec["input_sha256"], condition
    with np.load(RUN / condition / "channels.npz", allow_pickle=False) as arrays:
        for key, expected in spec["channel_sha256"].items():
            assert hashlib.sha256(np.ascontiguousarray(arrays[key]).tobytes()).hexdigest() == expected
    assert sha(RUN / condition / "z_decoder.dem") == spec["dem_sha256"]
    assert sha(RUN / condition / "z_ideal.stim") == manifest["ideal_circuit_sha256"]

tasks = {task["task_id"]: task for task in manifest["tasks"]}
checkpoints = {}
for path in RUN.glob("batch_*.json"):
    record = json.loads(path.read_text())
    task_id = record["task_id"]
    assert task_id not in checkpoints and task_id in tasks
    assert path.name == f"batch_{task_id}.json"
    assert all(record[k] == v for k, v in tasks[task_id].items())
    assert type(record["failures"]) is int and 0 <= record["failures"] <= record["shots"]
    assert all(np.isfinite(record[k]) and record[k] >= 0 for k in ("sampling_s", "postprocess_s", "compile_s"))
    checkpoints[task_id] = record
assert len(checkpoints) == len(tasks) == 334
batches = pd.read_csv(RUN / "batches.csv")
assert len(batches) == 501 and not batches.seed.duplicated().any()
new = batches[batches.provenance == "new_independent"]
assert len(new) == len(checkpoints) and new.task_id.is_unique
for _, row in new.iterrows():
    record = checkpoints[row.task_id]
    for key in list(tasks[row.task_id]) + ["failures"]:
        assert row[key] == record[key], (row.task_id, key)
baseline = batches[batches.provenance == "reused_completed_baseline"]
source_batches = pd.read_csv(source / "batches.csv")
assert len(baseline) == len(source_batches) == 167
assert set(baseline.condition) == {"calibrated_rectangular"}
pd.testing.assert_frame_equal(
    baseline.set_index("seed")[["shots", "failures", "model"]].sort_index(),
    source_batches.set_index("seed")[["shots", "failures", "model"]].sort_index(),
    check_dtype=False,
)
source_metadata = json.loads((source / "metadata.json").read_text())
historical = ROOT / source_metadata["source_run"]
old = set(source_batches.seed) | set(pd.read_csv(historical / "batches.csv").seed)
old.update(source_metadata["settings"]["validation_seeds"].values())
old_settings = json.loads((historical / "metadata.json").read_text())["settings"]
for basis in range(len(old_settings["bases"])):
    for stage, model in ((0, 0), (1, 0), (1, 1)):
        old.add(int(np.random.SeedSequence([old_settings["seed"], stage, basis, model, 0])
                    .generate_state(1, dtype=np.uint32)[0]))
new_seeds = list(map(int, new.seed)) + [s for v in manifest["validation_seeds"].values() for s in v.values()]
assert len(set(new_seeds)) == len(new_seeds) == 338 and not (set(new_seeds) & old)
assert all(v["passed"] for v in metadata["validation"].values())

summary = batches.groupby(["condition", "model"])[["shots", "failures"]].sum()
summary["ler"] = summary.failures / summary.shots
summary[["ci95_low", "ci95_high"]] = [wilson(int(row.failures), int(row.shots)) for _, row in summary.iterrows()]
saved = pd.read_csv(RUN / "ler_summary.csv").set_index(["condition", "model"])
assert saved.complete.all()
for condition in ORDER:
    for model, shots in (("full", 10_000), ("twirled_stim", 1_000_000)):
        row = summary.loc[(condition, model)]
        assert row.shots == shots
        for key in ("shots", "failures", "ler", "ci95_low", "ci95_high"):
            np.testing.assert_allclose(row[key], saved.loc[(condition, model), key], atol=1e-14, rtol=0)

within = pd.DataFrame([dict(condition=c, **compare(summary.loc[(c, "full")], summary.loc[(c, "twirled_stim")]))
                       for c in ORDER])
within["fisher_p_holm_three_conditions"] = holm(within.fisher_p)
saved_within = pd.read_csv(RUN / "full_minus_twirled.csv").set_index("condition")
for _, row in within.iterrows():
    np.testing.assert_allclose(row[["delta", "delta_ci95_low", "delta_ci95_high"]].to_numpy(dtype=float),
                              saved_within.loc[row.condition, ["delta", "delta_ci95_low", "delta_ci95_high"]].to_numpy(dtype=float),
                              atol=1e-14, rtol=0)
variance = []
for c in ORDER:
    full, pauli = summary.loc[(c, "full")], summary.loc[(c, "twirled_stim")]
    vf, vp = full.ler*(1-full.ler)/full.shots, pauli.ler*(1-pauli.ler)/pauli.shots
    variance.append(dict(condition=c, full_variance=vf, pauli_variance=vp,
                         full_fraction_of_difference_variance=vf/(vf+vp)))
variance = pd.DataFrame(variance)

pairs = [(ORDER[1], ORDER[0]), (ORDER[2], ORDER[0]), (ORDER[2], ORDER[1])]
between = pd.DataFrame([dict(left_condition=a, right_condition=b, model=model,
                            **compare(summary.loc[(a, model)], summary.loc[(b, model)]))
                        for a, b in pairs for model in MODELS])
between["fisher_p_holm_three_pairs_per_model"] = between.groupby("model").fisher_p.transform(holm)
saved_between = pd.read_csv(RUN / "condition_comparisons.csv").set_index(["left_condition", "right_condition", "model"])
for _, row in between.iterrows():
    np.testing.assert_allclose(row[["delta", "delta_ci95_low", "delta_ci95_high"]].to_numpy(dtype=float),
        saved_between.loc[(row.left_condition, row.right_condition, row.model), ["delta", "delta_ci95_low", "delta_ci95_high"]].to_numpy(dtype=float),
        atol=1e-14, rtol=0)

# Differences between the within-condition full-Pauli gaps: independent-groups Wald approximation.
gap_changes = []
w = within.set_index("condition")
v = variance.set_index("condition")
for a, b in pairs:
    change = w.loc[a, "delta"]-w.loc[b, "delta"]
    se = np.sqrt(v.loc[[a, b], ["full_variance", "pauli_variance"]].to_numpy().sum())
    gap_changes.append(dict(left_condition=a, right_condition=b, gap_change=change,
                           approx_wald_ci95_low=change-Z*se, approx_wald_ci95_high=change+Z*se))

summary.reset_index().to_csv(OUT / "verified_ler_summary.csv", index=False)
within.to_csv(OUT / "verified_full_minus_pauli.csv", index=False)
between.to_csv(OUT / "verified_condition_comparisons.csv", index=False)
variance.to_csv(OUT / "variance_contributions.csv", index=False)
pd.DataFrame(gap_changes).to_csv(OUT / "gap_change_approximate_intervals.csv", index=False)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.fonttype": "none"})
fig, (left, right) = plt.subplots(1, 2, figsize=(12.3, 4.8), sharey=True,
                                  gridspec_kw={"width_ratios": [1.15, 1]})
positions = np.arange(3)[::-1]
for model, offset, color, label in (("full", 0.10, "#2378a5", "Full / Aer (10,000 shots)"),
                                  ("twirled_stim", -0.10, "#d87832", "Pauli / Stim (1,000,000 shots)")):
    group = summary.xs(model, level="model").loc[ORDER]
    x, lo, hi = (100*group[k].to_numpy() for k in ("ler", "ci95_low", "ci95_high"))
    left.errorbar(x, positions+offset, xerr=[x-lo, hi-x], fmt="o", capsize=4,
                  color=color, ms=6, label=label)
    for y, value, end in zip(positions+offset, x, hi):
        left.text(end+0.07, y, f"{value:.3f}%", va="center", fontsize=9, color=color)
left.set_yticks(positions, LABELS)
left.set(xlim=(0, 5.9), ylim=(-0.45, 2.5), xlabel="Logical Z failure probability (%)",
         title="Calibration and shaping reduce LER")
left.legend(loc="upper right", bbox_to_anchor=(1.02, -0.20), frameon=False, fontsize=9)
delta, lo, hi = (100*within[k].to_numpy() for k in ("delta", "delta_ci95_low", "delta_ci95_high"))
right.errorbar(delta, positions, xerr=[delta-lo, hi-delta], fmt="o", capsize=5,
               color="#71539b", ms=6)
right.axvline(0, color="#666666", linestyle="--", lw=1)
right.set(xlim=(-0.56, 0.70), xlabel="Full - Pauli (percentage points)",
          title="All full-Pauli intervals include zero")
for y, d, a, b in zip(positions, delta, lo, hi):
    right.text(-0.53, y+0.23, f"{d:+.3f} pp  [ {a:+.3f}, {b:+.3f} ]", fontsize=9)
for ax in (left, right):
    ax.grid(axis="x", alpha=0.22)
fig.suptitle("Distance-3 surface code | Z memory, 3 rounds | nbar = 4, gate time = 100 us", fontsize=12)
fig.text(0.5, 0.025, "95% intervals: Wilson for LER; Newcombe for differences. Calibrated rectangular results reused.",
         ha="center", fontsize=9, color="#555555")
fig.subplots_adjust(left=0.19, right=0.985, top=0.82, bottom=0.27, wspace=0.16)
fig.savefig(OUT / "three_condition_ler_analysis.png", dpi=180)
fig.savefig(OUT / "three_condition_ler_analysis.svg")
plt.close(fig)

channel_summary = pd.read_csv(RUN / "channel_summary.csv").set_index("condition")
report = dict(
    audit=dict(complete=True, checkpoint_batches=334, reused_batches=167,
               total_batches=501, new_seeds_including_validation=338,
               all_source_input_channel_and_circuit_hashes_match=True,
               saved_counts_and_intervals_reproduced=True, reused_baseline_counted_once=True),
    conditions=dict(distance=3, rounds=3, basis="z", n_bar=4., gate_time_s=100e-6,
                    full_shots_each=10_000, stim_shots_each=1_000_000),
    ler=summary.reset_index().to_dict("records"), full_minus_pauli=within.to_dict("records"),
    condition_comparisons=between.to_dict("records"), variance=variance.to_dict("records"),
    gap_changes_approximate_wald=gap_changes,
    channel_diagnostics=channel_summary[["chi_offdiagonal_frobenius_norm", "single_gate_average_infidelity"]].reset_index().to_dict("records"),
    timing_hours={c: float(saved.loc[(c, "full"), "total_s"])/3600 for c in ORDER},
    methods=dict(rate_ci="Wilson 95%", difference_ci="Newcombe 95% (independent groups)",
                 risk_ratio_ci="Approximate log risk-ratio 95% CI",
                 tests="Two-sided Fisher exact; Holm within each stated three-test family",
                 zero_p_values="Numerical underflow for extremely small p-values, not an exactly zero probability",
                 gap_change_ci="Independent four-group Wald approximation; exploratory"),
    limitations=["Z readout for d=3 and 3 rounds only; not a logical channel metric or threshold study",
                 "Different conditions use condition-specific Pauli-derived MWPM weights; same decoder within each full/Pauli pair",
                 "Failure to reject full=Pauli is not equivalence; no equivalence margin was specified",
                 "Mechanism of reduced non-Pauli contribution cannot be inferred from these LERs alone",
                 "Baseline was extended after inspecting earlier data; inference is exploratory"],
    inputs_sha256={name: sha(RUN/name) for name in ("manifest.json", "metadata.json", "batches.csv", "ler_summary.csv", "full_minus_twirled.csv", "condition_comparisons.csv", "channel_summary.csv")},
)
(OUT / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
print("Audit passed: all 334 new checkpoints, 167 reused batches, seeds, hashes, counts and intervals.")
print("LER (probability), failures/shots:")
print(summary.to_string())
print("FULL - PAULI:")
print(within.to_string(index=False))
print("CONDITION COMPARISONS:")
print(between.to_string(index=False))
print("VARIANCE FRACTIONS:")
print(variance.to_string(index=False))
print("GAP CHANGES (approximate):")
print(pd.DataFrame(gap_changes).to_string(index=False))
print("SAVED:", OUT)
