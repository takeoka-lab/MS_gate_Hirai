"""Matched first-sideband LD1/LD3 generator comparison, saved channels only."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import qutip as qt
from scipy.linalg import logm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from drive_calibration_qpt_analysis import project_trace_normalized_chi_to_cptp, TWO_QUBIT_SUPER_DIMS
from ms_gate_functions import superoperator_to_ptm
from noise_error_structure import _decompose_generator_taxonomy
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'results/ld_second_order_rwa_vs_corrected_sideband/e046c7f302df0832'
out=ROOT/'figures';out.mkdir(exist_ok=True)
paulis=[qt.qeye(2),qt.sigmax(),qt.sigmay(),qt.sigmaz()]
B=np.column_stack([qt.tensor(p,q).full().reshape(-1,order='F')/2 for p in paulis for q in paulis])
records=[];diagnostics=[]
with np.load(src/'channels.npz') as d:
    for idx,(model,case,nb) in enumerate(zip(d['model'],d['case'],d['nbar'])):
        if case not in ('all_noise','no_noise'):continue
        R=d['ptm_error'][idx]
        S=qt.Qobj(B@R@B.conj().T,dims=TWO_QUBIT_SUPER_DIMS,superrep='super')
        assert np.max(np.abs(superoperator_to_ptm(S)-R))<1e-10
        chi=qt.to_chi(S).full()/16
        channel,_,status=project_trace_normalized_chi_to_cptp(chi)
        RP=superoperator_to_ptm(channel)
        K=logm(RP);Kraw=logm(R)
        assert np.linalg.norm(K.imag)<1e-8
        fit=_decompose_generator_taxonomy(K.real)
        rawfit=_decompose_generator_taxonomy(Kraw.real)
        residual=np.linalg.norm(fit['residual'])/max(np.linalg.norm(K.real),1e-16)
        assert residual<1e-8
        for (sector,mode),v,raw in zip(fit['metadata'],fit['coefficients'],rawfit['coefficients']):
            records.append(dict(model='LD1' if model=='A' else 'LD3',case=str(case),nbar=float(nb),
                sector=sector,mode=mode,coefficient=float(v),raw_coefficient=float(raw)))
        diagnostics.append(dict(model=str(model),case=str(case),nbar=float(nb),
            projection_ptm_fro=float(np.linalg.norm(RP-R)),reconstruction_relative=float(residual),
            max_coefficient_projection_change=float(np.max(np.abs(fit['coefficients']-rawfit['coefficients'])))))
table=pd.DataFrame(records)
table.to_csv(out/'ld1_ld3_generator_coefficients.csv',index=False)
pd.DataFrame(diagnostics).to_csv(out/'ld1_ld3_generator_diagnostics.csv',index=False)
selected=[('H','XX'),('S','XX'),('C','IX,XI'),('S','IX'),('S','XI'),('S','IZ')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,
 'legend.fontsize':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.8,
 'xtick.direction':'in','ytick.direction':'in'})
fig,axes=plt.subplots(2,3,figsize=(7.2,4.7),sharex=True,layout='constrained')
for j,(ax,(sec,mode)) in enumerate(zip(axes.flat,selected)):
    for model,color,marker,style in [('LD1','#0072B2','o','--'),('LD3','#D55E00','s','-')]:
        rows=table[(table.model==model)&(table.case=='all_noise')&(table.sector==sec)&(table['mode']==mode)].sort_values('nbar')
        assert rows.nbar.tolist()==[.01,1.,2.,3.,4.]
        ax.plot(rows.nbar,rows.coefficient*1e3,label=model,color=color,marker=marker,ls=style,lw=1.4,ms=4,mfc='white')
    ax.set_ylabel(rf'$10^3\,{sec.lower()}_{{{mode}}}$ per gate')
    ax.text(.04,.95,f'({chr(97+j)})',transform=ax.transAxes,va='top',fontweight='bold')
    ax.axhline(0,color='.6',lw=.6,zorder=0)
    ax.grid(axis='y',color='.9',lw=.6);ax.set_axisbelow(True)
    ax.set_xticks([0,1,2,3,4]);ax.set_xlim(-.1,4.1);ax.margins(y=.16)
    if j>=3:ax.set_xlabel(r'Mean phonon number $\bar n$')
handles,labels=axes.flat[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside upper center',ncol=2,frameon=False,
           title=r'All noise sources on; $T=100\,\mu\mathrm{s}$, $\eta=0.1$')
for ext in ['pdf','png']:fig.savefig(out/f'ld1_ld3_generator_comparison.{ext}',dpi=220,bbox_inches='tight',pad_inches=.05)
plt.close(fig)
(out/'ld1_ld3_generator_provenance.json').write_text(json.dumps(dict(
 source=str(src.relative_to(ROOT)),sha256=hashlib.sha256((src/'channels.npz').read_bytes()).hexdigest(),
 LD1='a_eff=a; first-sideband model after motional RWA',
 LD3='a_eff=a - eta^2/2*(N+1)*a; cubic correction to first sideband only',
 processing='Saved residual PTM -> superoperator -> common CPTP projection -> real logm -> complete H/S/C/A',
 scope='No new dynamics or convergence sweep; all-on plot; raw/projected diagnostics saved.'),indent=2)+'\n')
print(table[(table.case=='all_noise')&(table.nbar==4)&table.apply(lambda r:(r.sector,r['mode']) in selected,axis=1)].to_string(index=False))
print('Max CPTP projection coefficient shift',max(r['max_coefficient_projection_change'] for r in diagnostics))
