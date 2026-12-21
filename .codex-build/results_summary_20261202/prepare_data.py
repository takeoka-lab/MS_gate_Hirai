import ast
import csv
import itertools
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

def source_functions(path, names, env):
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    exec(compile(tree, str(path), 'exec'), env)

env = dict(np=np, warnings=warnings, dataclass=dataclass, product=itertools.product)
source_functions(ROOT/'src/drive_calibration_qpt_analysis.py', {
    '_choi_partial_trace_over_output', '_project_to_tp_affine', '_project_to_psd_cone', 'nearest_cptp_choi_dykstra'}, env)
source_functions(ROOT/'src/pauli_channel_distance.py', {
    'pauli_basis', 'qutip_chi_to_canonical', '_basis_vectors', 'chi_to_choi', 'choi_to_chi'}, env)
source_functions(ROOT/'src/smooth_detuning_analysis.py', {
    'SmoothDetuningConfigSI', '_smooth_detuning_down', 'build_smooth_pulse_si'}, env)

base=ROOT/'results/matched_pulse_calibration_sweep/100us'
summary=list(csv.DictReader((base/'summary.csv').open()))
conditions=['standard_nominal','standard','smooth_detuning']
data={'nbar':[0.01,1,2,3,4], 'series':{}}
labels,paulis=env['pauli_basis']()
chi={}
for name in conditions:
    rows=sorted([r for r in summary if r['condition']==name],key=lambda r:float(r['n_bar']))
    data['series'][name]={k:[float(r[k]) for r in rows] for k in ['infidelity_percent','amplitude_scale','hxx']}
    raw=np.load(base/f'{name}_4.npz')['chi']
    canonical=env['qutip_chi_to_canonical'](raw,labels)
    choi=env['chi_to_choi'](canonical,paulis)
    projected,status=env['nearest_cptp_choi_dykstra'](choi)
    chi[name]=env['choi_to_chi'](projected,paulis)
    assert abs(80*(1-chi[name][0,0].real)-data['series'][name]['infidelity_percent'][-1])<1e-7
    data['series'][name]['projection_status']=status

terms=list(csv.DictReader((ROOT/'figures/pulse_shaping_generator_coefficients_100us.csv').open()))
data['generators']={r['term']:{k:float(r[k]) for k in ['rectangular','shaped','change']} for r in terms}
data['chi_labels']=['II','IX','XI','XX']
ix=[labels.index(s) for s in data['chi_labels']]
data['chi_rect']=chi['standard'][np.ix_(ix,ix)].real.tolist()
data['chi_shaped']=chi['smooth_detuning'][np.ix_(ix,ix)].real.tolist()
data['w_rect']=float((chi['standard'][1,4].real-chi['standard'][0,5].real)/2)
data['w_shaped']=float((chi['smooth_detuning'][1,4].real-chi['smooth_detuning'][0,5].real)/2)

cfg=env['SmoothDetuningConfigSI'](delta_min_hz=22245.459873243974)
pulse=env['build_smooth_pulse_si'](cfg,1501)
ratio=cfg.gate_time_s/100e-6
keep=np.unique(np.r_[np.arange(0,1501,15),np.arange(0,50,3),np.arange(1450,1501,3),1500])
scale=data['series']['smooth_detuning']['amplitude_scale'][-1]
data['waveform']={
    'time_us':(pulse['time_s'][keep]/ratio*1e6).tolist(),
    'amplitude_khz':(pulse['A_rad_s'][keep]*ratio*scale/(2*np.pi*1000)).tolist(),
    'detuning_khz':(pulse['delta_rad_s'][keep]*ratio/(2*np.pi*1000)).tolist(),
    'rect_amplitude_khz':2.5*data['series']['standard']['amplitude_scale'][-1],
    'rect_detuning_khz':10,
}
data['metrics']={
    'infidelity_reduction_percent':100*(1-data['series']['smooth_detuning']['infidelity_percent'][-1]/data['series']['standard']['infidelity_percent'][-1]),
    'collective_reduction_percent':100*(1-abs(data['generators']['C:IX,XI']['shaped']/data['generators']['C:IX,XI']['rectangular'])),
    'peak_ratio':max(data['waveform']['amplitude_khz'])/data['waveform']['rect_amplitude_khz'],
    'hxx_suppression':data['series']['standard_nominal']['hxx'][-1]/data['series']['standard']['hxx'][-1],
}
data['sources']=['Results.ipynb, cells 19–23, 30–34, 37–43',
    'docs/manuscript.tex, Methods and Results',
    'results/matched_pulse_calibration_sweep/100us/summary.csv',
    'results/matched_pulse_calibration_sweep/100us/{standard_nominal,standard,smooth_detuning}_4.npz',
    'figures/pulse_shaping_generator_coefficients_100us.csv',
    'figures/pulse_shaping_figures.tex',
    'src/smooth_detuning_analysis.py, build_smooth_pulse_si']
(OUT/'data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
print(json.dumps({'metrics':data['metrics'],'waveform_peak_khz':max(data['waveform']['amplitude_khz']),
    'chi_cross':[data['w_rect'],data['w_shaped']], 'data':str(OUT/'data.json')},ensure_ascii=False,indent=2))
