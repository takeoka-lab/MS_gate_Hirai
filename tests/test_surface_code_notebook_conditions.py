"""Planning, reuse, checkpoint and statistics checks; no notebook execution or shots."""

import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/surface_code_d3_full_vs_pauli.ipynb"
SOURCE = ROOT / "results/surface_code_d3_full_vs_pauli/z_full_10000_stim_1000000_seed_20261211"
OLD_SOURCE = ROOT / "results/surface_code_d3_full_vs_pauli/20261211_102046_765731_calibrated_rectangular"
NEW_IDS = {"nominal_rectangular": 10, "calibrated_hughes": 30}
REUSED = "calibrated_rectangular"


@pytest.fixture
def helpers():
    names = {"make_condition_plan", "select_completed_baseline", "validate_checkpoint",
             "read_checkpoints", "atomic_json", "initialize_checkpoints", "save_checkpoint",
             "summarize_group", "compare_rows", "wilson", "difference_interval"}
    definitions = []
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] == "code":
            definitions.extend(node for node in ast.parse("".join(cell["source"])).body
                               if isinstance(node, ast.FunctionDef) and node.name in names)
    assert {node.name for node in definitions} == names
    namespace = dict(np=np, pd=pd, norm=norm, Path=Path, json=json, os=os)
    # Only standalone helper definitions. No notebook cells, circuits, Aer, or sampling.
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace


def plan(helpers, old_seeds=(), ids=None):
    return helpers["make_condition_plan"](
        NEW_IDS if ids is None else ids, REUSED, 20261219, 10_000, 64, 1_000_000, 100_000, old_seeds)


def test_plan_has_exact_counts_and_never_resamples_baseline(helpers):
    tasks, validation = plan(helpers)
    assert len(tasks) == 334
    assert len({t["task_id"] for t in tasks}) == 334
    assert {t["condition"] for t in tasks} == set(NEW_IDS)
    assert set(validation) == set(NEW_IDS)
    for condition in NEW_IDS:
        full = [t for t in tasks if t["condition"] == condition and t["model"] == "full"]
        stim = [t for t in tasks if t["condition"] == condition and t["model"] == "twirled_stim"]
        assert [t["shots"] for t in full] == [64] * 156 + [16]
        assert [t["shots"] for t in stim] == [100_000] * 10
    assert all(t["model"] == "twirled_stim" for t in tasks[:20])


def test_condition_order_does_not_change_seeds_and_collisions_fail(helpers):
    tasks, validation = plan(helpers)
    reordered, other_validation = plan(helpers, ids=dict(reversed(list(NEW_IDS.items()))))
    assert {t["task_id"]: t["seed"] for t in tasks} == {t["task_id"]: t["seed"] for t in reordered}
    assert validation == other_validation
    seeds = [t["seed"] for t in tasks] + [s for value in validation.values() for s in value.values()]
    assert len(set(seeds)) == len(seeds) == 338
    for seed in (seeds[0], seeds[-1]):
        with pytest.raises(ValueError, match="Seed collision"):
            plan(helpers, old_seeds={seed})
    with pytest.raises(ValueError, match="only the new conditions"):
        plan(helpers, ids={REUSED: 20})


def test_new_seeds_do_not_overlap_any_historical_run(helpers):
    if not (SOURCE / "manifest.json").exists():
        pytest.skip("Saved research runs unavailable")
    old = set(pd.read_csv(SOURCE / "batches.csv").seed) | set(pd.read_csv(OLD_SOURCE / "batches.csv").seed)
    old.update(json.loads((SOURCE / "manifest.json").read_text())["validation_seeds"].values())
    settings = json.loads((OLD_SOURCE / "metadata.json").read_text())["settings"]
    for basis in range(len(settings["bases"])):
        for stage, model in ((0, 0), (1, 0), (1, 1)):
            old.add(int(np.random.SeedSequence([settings["seed"], stage, basis, model, 0])
                        .generate_state(1, dtype=np.uint32)[0]))
    plan(helpers, old_seeds=old)


@pytest.fixture
def baseline():
    if not (SOURCE / "batches.csv").exists():
        pytest.skip("Saved research run unavailable")
    return pd.read_csv(SOURCE / "batches.csv"), pd.read_csv(SOURCE / "ler_summary.csv")


def test_completed_baseline_reused_once_including_original_2048(helpers, baseline):
    groups = helpers["select_completed_baseline"](*baseline, 10_000, 1_000_000)
    assert sum(r["shots"] for r in groups["full"]) == 10_000
    assert sum(r["failures"] for r in groups["full"]) == 228
    assert sum(r["shots"] for r in groups["twirled_stim"]) == 1_000_000
    assert sum(r["failures"] for r in groups["twirled_stim"]) == 24_690
    assert len(groups["full"]) == 157  # 32 original + 125 continuation batches
    assert len(groups["twirled_stim"]) == 10


@pytest.mark.parametrize("change", ["duplicate", "missing", "wrong_failure", "fractional", "pilot"])
def test_baseline_corruption_is_rejected(helpers, baseline, change):
    batches, summary = (frame.copy() for frame in baseline)
    if change == "duplicate":
        batches = pd.concat([batches, batches.iloc[[0]]])
    elif change == "missing":
        batches = batches.iloc[1:]
    elif change == "wrong_failure":
        batches.loc[0, "failures"] += 1
    elif change == "fractional":
        batches["shots"] = batches.shots.astype(float)
        batches.loc[0, "shots"] += 0.5
    else:
        batches.loc[0, "model"] = "twirled"
    with pytest.raises(ValueError):
        helpers["select_completed_baseline"](batches, summary, 10_000, 1_000_000)


def test_resume_only_skips_saved_tasks_and_rejects_wrong_condition(helpers, tmp_path):
    tasks, _ = plan(helpers)
    manifest = {"tasks": tasks, "workflow": "test"}
    directory = tmp_path / "checkpoints"
    assert helpers["read_checkpoints"](directory, manifest) == {}
    helpers["initialize_checkpoints"](directory, manifest)
    task = tasks[0]
    record = dict(task, failures=2, sampling_s=1.2, postprocess_s=0.1, compile_s=0.01)
    helpers["save_checkpoint"](directory, record, task)
    saved = helpers["read_checkpoints"](directory, manifest)
    assert saved == {task["task_id"]: record}
    pending = [t for t in tasks if t["task_id"] not in saved]
    assert len(pending) == 333 and task not in pending
    with pytest.raises(ValueError, match="already saved"):
        helpers["save_checkpoint"](directory, record, task)
    with pytest.raises(ValueError, match="does not match plan"):
        helpers["validate_checkpoint"](dict(record, condition="calibrated_hughes"), task)
    with pytest.raises(ValueError, match="configuration/source/environment changed"):
        helpers["read_checkpoints"](directory, dict(manifest, workflow="different"))


def test_missing_and_partial_results_are_not_reported_as_complete(helpers, baseline):
    groups = helpers["select_completed_baseline"](*baseline, 10_000, 1_000_000)
    summarize = helpers["summarize_group"]
    full = pd.Series(summarize(REUSED, "full", groups["full"], 10_000, True))
    twirl = pd.Series(summarize(REUSED, "twirled_stim", groups["twirled_stim"], 1_000_000, True))
    comparison = helpers["compare_rows"](full, twirl)
    assert comparison["delta"] == pytest.approx(-0.00189)
    assert comparison["delta_ci95_low"] == pytest.approx(-0.004654461732896608)
    assert comparison["delta_ci95_high"] == pytest.approx(0.0012386059956199036)
    assert comparison["complete"] and not comparison["difference_resolved_95"]
    missing = pd.Series(summarize("calibrated_hughes", "full", [], 10_000, False))
    assert missing.shots == 0 and np.isnan(missing.ler) and not missing.complete
    no_comparison = helpers["compare_rows"](missing, full)
    assert np.isnan(no_comparison["delta"])
    assert not no_comparison["complete"] and no_comparison["difference_resolved_95"] is None
    partial = pd.Series(summarize("calibrated_hughes", "full", groups["full"][:1], 10_000, False))
    assert partial.shots == 64 and not partial.complete
    assert helpers["compare_rows"](partial, full)["difference_resolved_95"] is None


@pytest.mark.parametrize("condition,input_file", [
    ("nominal_rectangular", "standard_nominal_4.npz"),
    ("calibrated_rectangular", "standard_4.npz"),
    ("calibrated_hughes", "smooth_detuning_4.npz"),
])
def test_each_saved_chi_builds_a_valid_channel_and_decoder_without_sampling(condition, input_file):
    """Small channel matrices and symbolic DEM construction only, never Aer.run/sample."""
    qp = pytest.importorskip("qutip")
    stim = pytest.importorskip("stim")
    pymatching = pytest.importorskip("pymatching")
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Kraus, SuperOp
    from pauli_channel_distance import (
        pauli_basis, qutip_chi_to_canonical, chi_to_choi, channel_diagnostics,
    )
    from drive_calibration_qpt_analysis import project_trace_normalized_chi_to_cptp

    input_path = ROOT / "results/matched_pulse_calibration_sweep/100us" / input_file
    if not input_path.is_file():
        pytest.skip("Saved input chi unavailable")
    namespace = dict(np=np, ROOT=ROOT, N_BAR=4., GATE_TIME_S=100e-6, hashlib=hashlib,
                     qp=qp, stim=stim, QuantumCircuit=QuantumCircuit, Kraus=Kraus, SuperOp=SuperOp,
                     pauli_basis=pauli_basis, qutip_chi_to_canonical=qutip_chi_to_canonical,
                     chi_to_choi=chi_to_choi, channel_diagnostics=channel_diagnostics,
                     project_trace_normalized_chi_to_cptp=project_trace_normalized_chi_to_cptp)
    names = {"kraus_to_chi", "stable_kraus", "load_native_channel", "map_channel_to_cx",
             "superoperator", "add_pauli_noise"}
    # Read matrix constants plus helper definitions; no top-level channel/circuit loops.
    constants = {"labels", "paulis", "I2", "X", "Y", "Z", "I4", "H", "S", "RX90",
                 "A", "B", "U_MS", "CX", "SWAP", "rotated_paulis", "overlaps", "permutation"}
    selected = []
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                selected.append(node)
            elif isinstance(node, ast.Assign):
                assigned = {n.id for target in node.targets for n in ast.walk(target) if isinstance(n, ast.Name)}
                if assigned and assigned <= constants:
                    selected.append(node)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    channel = namespace["load_native_channel"](condition, input_path)
    namespace["map_channel_to_cx"](channel)
    assert channel["metadata"]["cptp_within_tolerance"]
    assert channel["metadata"]["chi_offdiagonal_frobenius_norm"] > 0
    np.testing.assert_allclose(np.diag(channel["full_native_chi"]), np.diag(channel["twirled_native_chi"]))
    probabilities = channel["twirled_cx_probabilities"]
    assert np.all(probabilities >= 0)
    assert probabilities.sum() == pytest.approx(1.)
    ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
    circuit = namespace["add_pauli_noise"](ideal, probabilities)
    noise = [inst for inst in circuit if inst.name == "PAULI_CHANNEL_2"]
    assert len(noise) == 72
    for instruction in noise:
        np.testing.assert_array_equal(instruction.gate_args_copy(), probabilities[1:])
    dem = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True,
                                      ignore_decomposition_failures=False)
    matching = pymatching.Matching.from_detector_error_model(dem)
    assert matching.num_detectors == ideal.num_detectors == 24
    assert matching.num_fault_ids == ideal.num_observables == 1
    assert np.isfinite(matching.edges()[0][2]["weight"])
    # Check that channel metadata remains serializable for the final result save.
    json.dumps(channel["metadata"], allow_nan=False)
