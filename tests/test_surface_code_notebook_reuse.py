"""Regression checks for saved Stim circuit precision; no circuit sampling."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

stim = pytest.importorskip("stim")
ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/surface_code_d3_full_vs_pauli.ipynb"
SOURCE = ROOT / "results/surface_code_d3_full_vs_pauli/20261211_102046_765731_calibrated_rectangular"


@pytest.fixture
def helpers():
    notebook = json.loads(NOTEBOOK.read_text())
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if "def validate_pauli_reuse" in "".join(cell["source"]))
    definitions = [node for node in ast.parse(source).body
                   if isinstance(node, ast.FunctionDef)
                   and node.name in {"validate_pauli_reuse", "add_pauli_noise"}]
    namespace = {"stim": stim}
    # Load only the two helper definitions, not notebook cells or Aer setup/run calls.
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace


def tiny_circuit(probability):
    circuit = stim.Circuit("R 0 1\nCX 0 1")
    circuit.append("PAULI_CHANNEL_2", [0, 1], [probability] + [0.] * 14)
    circuit += stim.Circuit("M 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]")
    return circuit


def decoder(circuit):
    return circuit.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True,
        ignore_decomposition_failures=False,
    )


def test_stim_text_rounding_is_accepted_without_changing_sampling_probabilities(helpers):
    probability = 0.0027856816195116654
    rebuilt = tiny_circuit(probability)
    saved = stim.Circuit(str(rebuilt))
    saved_dem = stim.DetectorErrorModel(str(decoder(rebuilt)))
    before = rebuilt[2].gate_args_copy()
    result = helpers["validate_pauli_reuse"](rebuilt, saved, saved_dem)
    assert rebuilt[2].gate_args_copy() == before
    assert rebuilt[2].gate_args_copy()[0] == probability
    assert result.approx_equals(decoder(rebuilt), atol=0)


@pytest.mark.parametrize("change", ["probability", "targets", "gate"])
def test_actual_circuit_changes_are_still_rejected(helpers, change):
    rebuilt = tiny_circuit(0.0027856816195116654)
    saved = stim.Circuit(str(rebuilt))
    dem = stim.DetectorErrorModel(str(decoder(rebuilt)))
    changed = stim.Circuit()
    for index, instruction in enumerate(saved):
        if index == 2 and change == "probability":
            args = instruction.gate_args_copy()
            args[0] += 1e-5
            changed.append(instruction.name, instruction.targets_copy(), args)
        elif index == 2 and change == "targets":
            changed.append(instruction.name, [1, 0], instruction.gate_args_copy())
        elif index == 1 and change == "gate":
            changed.append("CZ", [0, 1])
        else:
            changed.append(instruction)
    with pytest.raises(ValueError, match="Pauli circuit differs"):
        helpers["validate_pauli_reuse"](rebuilt, changed, dem)


def test_different_decoder_is_rejected(helpers):
    rebuilt = tiny_circuit(0.0027856816195116654)
    with pytest.raises(ValueError, match="Decoder model changed"):
        helpers["validate_pauli_reuse"](
            rebuilt, stim.Circuit(str(rebuilt)), stim.DetectorErrorModel("error(0.1) D0"))


def test_saved_research_run_rebuilds_with_npz_precision(helpers):
    if not (SOURCE / "channels.npz").is_file():
        pytest.skip("Saved research run is not available in this checkout")
    with np.load(SOURCE / "channels.npz", allow_pickle=False) as channels:
        probabilities = channels["twirled_cx_probabilities"].copy()
    ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
    rebuilt = helpers["add_pauli_noise"](ideal, probabilities)
    saved = stim.Circuit((SOURCE / "z_twirled.stim").read_text())
    saved_dem = stim.DetectorErrorModel((SOURCE / "z_decoder.dem").read_text())
    result = helpers["validate_pauli_reuse"](rebuilt, saved, saved_dem)
    assert result.approx_equals(saved_dem, atol=1e-12)
    noise = [instruction for instruction in rebuilt if instruction.name == "PAULI_CHANNEL_2"]
    assert len(noise) == 72
    for instruction in noise:
        np.testing.assert_array_equal(instruction.gate_args_copy(), probabilities[1:])
