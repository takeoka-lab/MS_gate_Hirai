# 解析ノートブック

主要な結果は [Results.ipynb](../Results.ipynb) を参照してください。各ノートブックは先頭の準備セルから実行します。

- [angle_calibration_channel_comparison](angle_calibration_channel_comparison.ipynb)
- [bowers_ramped_ms_gate](bowers_ramped_ms_gate.ipynb)
- [calibrated_channel_convergence_nbar4](calibrated_channel_convergence_nbar4.ipynb)
- [chi_error_element_nbar_fit](chi_error_element_nbar_fit.ipynb)
- [com_stretch_ms_gate](com_stretch_ms_gate.ipynb)
- [drive_amplitude_chi_before_after](drive_amplitude_chi_before_after.ipynb)
- [error_generator_rate_nbar](error_generator_rate_nbar.ipynb)
- [kirchhoff_fidelity_channel_comparison](kirchhoff_fidelity_channel_comparison.ipynb)
- [ld_second_order_rwa_vs_corrected_sideband](ld_second_order_rwa_vs_corrected_sideband.ipynb)
- [main](main.ipynb)
- [motional_dephasing_polynomial_analysis](motional_dephasing_polynomial_analysis.ipynb)
- [noise_rate_nbar_sweep](noise_rate_nbar_sweep.ipynb)
- [pauli_twirl_channel_distance](pauli_twirl_channel_distance.ipynb)
- [repeated_gate_pauli_twirl_comparison](repeated_gate_pauli_twirl_comparison.ipynb)
- [run_stim_pauli_noise](run_stim_pauli_noise.ipynb)
- [single_mode_ms_gate_infidelity](single_mode_ms_gate_infidelity.ipynb)
- [smooth_detuning_laser_MS_comparison](smooth_detuning_laser_MS_comparison.ipynb)
- [smooth_detuning_noise_ablation](smooth_detuning_noise_ablation.ipynb)
- [surface_code_d3_full_vs_pauli](surface_code_d3_full_vs_pauli.ipynb) — 距離3・3ラウンドのZメモリ、nbar=4・100 µs。校正なし矩形と較正済みHughesに、それぞれfull 1万shots／Pauli twirl（Stim）100万shotsを新規計算し、較正済み矩形の完了済み同数shotsを再利用して3条件を比較します。条件内ではfull／Pauliに同じデコーダを使用し、条件間では各Pauli確率に合わせたMWPM重みを使います。3条件版は未実行で、`RUN_NEW_CONDITIONS=True`で開始・batch保存から再開できます。
