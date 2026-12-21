import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {FileBlob,PresentationFile} from '@oai/artifact-tool';
const ROOT=process.cwd(), BUILD=path.join(ROOT,'.codex-build/hem3_two_slides');
const SOURCE='/Users/hirainoa/Downloads/hem3_template_for_hirai/THeatA_HEM3_deck_template.pptx';
const rows=JSON.parse(await fs.readFile(path.join(BUILD,'plot_data.json'),'utf8'));
const p=await PresentationFile.importPptx(await FileBlob.load(SOURCE));
// Reuse the actual template's pipeline and two-column slides, including chrome.
p.slides.keep([8,13]);
p.slides.getItem(1).moveTo(0);
const s1=p.slides.getItem(0),s2=p.slides.getItem(1);
const C={navy:'#1F5575',dark:'#202020',muted:'#555F6B',red:'#E53935',orange:'#F18F4D'};
function text(s,name,value,x,y,w,h,pt=24,color=C.dark,bold=false,align='left'){
 const q=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 q.text=value;q.text.style={fontSize:`${pt}pt`,typeface:'Segoe UI',color,bold,alignment:align,verticalAlignment:'middle',wrap:'none',autoFit:'none',insets:0};return q;
}
function chrome(s,title,page){
 s.shapes.items.find(x=>x.name==='TextBox 2').text=title;
 s.shapes.items.find(x=>x.name==='TextBox 6').text=String(page);
}
chrome(s1,'MS-gate error-channel reconstruction',1);
chrome(s2,'Thermal errors and Pauli twirling',2);
const pipeline=s1.shapes.items.filter(q=>q.position.top>95&&q.position.top<260&&q.text.toString().length>0);
const stages=['16 spin inputs\n+ thermal motion','Master equation\nspin + motion','Trace out\nmotion','Numerical QPT\nreconstruct G','Error channel χ\nremove ideal MS'];
pipeline.forEach((q,i)=>{q.text=stages[i];q.fill=i===4?C.red:C.navy;q.text.style={fontSize:'16pt',typeface:'Segoe UI',color:'#FFFFFF',bold:true,alignment:'center',verticalAlignment:'middle',wrap:'none',insets:4};});
for (const q of [...s1.shapes.items]) if(q.position.top>=260&&q.position.top<675)q.delete();
for (const q of [...s2.shapes.items]) if(q.position.top>95&&q.position.top<675)q.delete();
text(s1,'dynamics-heading','Spin–motion dynamics',56.69,278,550,45,24,C.navy,true);
text(s1,'initial-state','ϱ(0) = ρᵢₙ ⊗ ρₜₕ(n̄)',56.69,332,550,45);
text(s1,'master-equation-1','dϱ/dt = −i[H(t), ϱ]/ℏ',56.69,385,550,45);
text(s1,'master-equation-2','             + ∑ₖ D[Lₖ](ϱ)',56.69,427,550,45);
text(s1,'dynamics-detail','Two qubits and one motional mode\nHeating, motional / spin dephasing,\nRayleigh and Raman scattering',56.69,493,550,100,16,C.muted);
text(s1,'model-scope','First-sideband model with a finite-η correction',56.69,614,560,32,16,C.muted);
text(s1,'qpt-heading','Two-qubit process tomography',658.90,278,565,45,24,C.navy,true);
text(s1,'trace-equation','G(ρᵢₙ) = Trₘₒₜ[ϱ(tg)]',658.90,332,565,45);
text(s1,'error-convention','E = G ∘ U⁻¹MS',658.90,385,565,45);
text(s1,'chi-expansion','E(ρ) = ∑ₚ,ᵩ χ(P,Q) PρQ',658.90,438,565,45);
text(s1,'qpt-detail','16 inputs: { |0⟩, |1⟩, |+⟩, |+i⟩ }⊗²\nP, Q ∈ {I, X, Y, Z}⊗²,   Tr χ = 1\nPost-gate noise convention: G = E ∘ UMS',658.90,501,565,100,16,C.muted);
text(s1,'qpt-result','Full χ retains coherent and stochastic errors',658.90,614,565,32,16,C.muted);
s1.speakerNotes.text=`MSゲートの温度依存ノイズを、マスター方程式から再構成します。2量子ビットと1つの運動モードを扱い、初期状態は量子ビット入力と熱状態の直積です。初期平均フォノン数 n̄ が温度のパラメータです。\n\n運動加熱、運動位相緩和、スピン位相緩和、Rayleigh / Raman 散乱をLindblad演算子L_kに含めます。D[L](ϱ)=LϱL†−(L†Lϱ+ϱL†L)/2。H(t)=ℏ A Sx⊗[B exp(−iδt)+B† exp(iδt)]、B=a−η²(N+1)a/2。有限ηによる第一側帯結合の補正を含む単一モードの有効モデルであり、全次数の光学Hamiltonianではありません。\n\n|0>,|1>,|+>,|+i>のテンソル積で得られる16入力をそれぞれ時間発展させます。運動自由度を跡消去し、出力密度行列から数値QPTでチャネルGを再構成します。測定ショットノイズやSPAMを含む実験QPTではありません。S_G=M_out M_in^{-1}です。\n\nU_MS(ρ)=U*ρU*†、U*=exp(iπ XX/4)です。E=G∘U_MS^{-1}と定義して、理想ゲートの後ろに作用するノイズを抽出します。Pauli基底は非規格化のI,X,Y,Zのテンソル積でTr(P†Q)=4δ_PQ。χはTrχ=1に規格化しています。表示式のχ(P,Q)は通常のχ_{PQ}の意味です。\n\nSources:\n${ROOT}/methods_draft.tex, sections 2.1–2.3\n${ROOT}/ms_gate_functions.py, _ms_gate_static_operators, _build_ms_hamiltonian, _build_c_ops\n${ROOT}/chi_error_nbar_workflow.py, default_simulation_params`;
text(s2,'infidelity-heading','Infidelity increases with n̄',56.69,110,650,43,24,C.navy,true);
text(s2,'twirl-heading','Pauli twirling',780,110,443,43,24,C.navy,true);
const chart=s2.charts.add('scatter',{
 name:'Infidelity versus mean phonon number',position:{left:56.69,top:162,width:676,height:408},
 series:[{name:'Master equation + QPT',xValues:rows.map(r=>r.nbar),values:rows.map(r=>r.infidelity),valuesFormatCode:'0.000%',xValuesFormatCode:'0.00',line:{fill:C.navy,width:3},marker:{symbol:'circle',size:5,fill:C.navy},dataLabelOverrides:[{idx:0,showValue:true,position:'top'},{idx:rows.length-1,showValue:true,position:'top'}]}],
 scatterOptions:{style:'lineWithMarkers'},hasLegend:false,
 xAxis:{title:{text:'Initial mean phonon number n̄',textStyle:{typeface:'Segoe UI',fontSize:'16pt',fill:C.dark}},min:0,max:4.4,majorUnit:1,numberFormatCode:'0',textStyle:{typeface:'Segoe UI',fontSize:'16pt',fill:C.dark},line:{fill:C.dark,width:1},majorGridlines:null},
 yAxis:{title:{text:'Average gate infidelity',textStyle:{typeface:'Segoe UI',fontSize:'16pt',fill:C.dark}},min:0,max:0.014,majorUnit:0.002,numberFormatCode:'0.0%',textStyle:{typeface:'Segoe UI',fontSize:'16pt',fill:C.dark},line:{fill:C.dark,width:1},majorGridlines:{fill:'#DFE4E8',width:0.7}},
 dataLabels:{showValue:false,numberFormatCode:'0.000%',textStyle:{typeface:'Segoe UI',fontSize:'16pt',fill:C.navy,bold:false}},
 chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF',chartLine:{fill:'none',width:0},plotAreaLine:{fill:'none',width:0}
});
text(s2,'conditions','100 μs rectangular pulse, η = 0.1\nFixed drive amplitude and noise rates',56.69,579,676,60,16,C.muted);
text(s2,'temperature-relation','n̄ = [exp(ℏω / kBT) − 1]⁻¹',56.69,638,676,28,16,C.muted);
text(s2,'twirl-diagonal','χPT = diag(χ)',780,171,443,45,24);
text(s2,'pauli-channel','EPT(ρ) = ∑ₚ p(P) PρP',780,229,443,45,24);
text(s2,'pauli-probabilities','p(P; n̄) = χ(P,P; n̄)',780,278,443,45,24);
text(s2,'twirl-action','Retains the Pauli probabilities\nRemoves off-diagonal coherences',780,342,443,64,16,C.muted);
text(s2,'infidelity-formula','1 − Favg = ⅘ [1 − p(II)]',780,438,443,45,24);
text(s2,'twirl-caveat','Average infidelity is unchanged\nby Pauli twirling.',780,494,443,64,16,C.muted);
text(s2,'output-message','Temperature-dependent\nPauli error probabilities',780,594,443,67,24,C.red,false);
s2.speakerNotes.text=`左は保存済みの数値QPT結果です。初期平均フォノン数 n̄ を0.01から4まで、17点で比較しています。平均ゲートInfidelityはn̄=0.01で0.1946531507%、n̄=4で1.2280799535%です。ゲート時間100 μs、η=0.1、矩形パルス、公称振幅A=0.125、δ=0.5を固定しています。温度ごとの振幅較正は行っていません。\n\n初期平均フォノン数n̄はモード角周波数ωに対してn̄=[exp(ℏω/k_B T)−1]^{-1}と温度に対応します。ここでの温度は初期運動状態の温度で、散逸率は独立の固定パラメータです。加熱率10 s^{-1}、運動位相緩和18 s^{-1}、T2*=0.3 s、Rayleigh率3 s^{-1}、Raman率1 s^{-1}、追加の準静的レーザー揺らぎはゼロです。\n\n右は再構成したエラーチャネルEのPauli twirlingです。2量子ビットPauli集合P2={I,X,Y,Z}^{⊗2}に対して E_PT(ρ)=(1/16)Σ_{Q∈P2} Q E(QρQ)Q と平均すると、χの非対角成分が消え、対角成分χ_PPがそのまま各Pauliエラーの確率p_Pになります。表示式のχ(P,P)はχ_PP、χPTはχ_PT、EPTはE_PTの意味です。\n\n2量子ビット（d=4）では平均ゲートInfidelity r=1−F_avg(G,U_MS)=1−F_avg(E,I)=4(1−χ_{II,II})/5です。Pauli twirlingはχ_{II,II}を変えないので、単一ゲートの平均Infidelityは保存します。ただし、非対角成分が捨てられるため、元のチャネルとすべての入力や反復回路で等価であるとは限りません。ここでは温度依存の確率的Pauliチャネルを構成するところまでを示します。\n\nData sources:\n${ROOT}/results/chi_error_element_fit/advanced_publication_validation/cptp_projection/cptp_chi_nbar_*.npz (0.01 ≤ n̄ ≤ 4, 17 points), chi_trace_normalized[0,0].\nTrace normalization: Tr χ=1. CPTP projection is included in saved data; numerical corrections in the displayed range are negligible.\nModel: ${ROOT}/chi_error_nbar_workflow.py and ${ROOT}/methods_draft.tex\nAverage gate fidelity: M. A. Nielsen, Phys. Lett. A 303, 249 (2002), https://arxiv.org/abs/quant-ph/0205035\nPauli twirling: Z. K. Minev, Primer on Pauli Twirling, https://boulderschool.yale.edu/sites/default/files/files/Minev%20-%20Bonus%20-%20Pauli%20Twirling%20Tutorial%20-%20Part%20II.pdf`;
for(const [i,s]of p.slides.items.entries()){
 const image=await s.export({format:'png',scale:1.5});
 await fs.writeFile(path.join(BUILD,`slide-${i+1}.png`),new Uint8Array(await image.arrayBuffer()));
 await fs.writeFile(path.join(BUILD,`slide-${i+1}.layout.json`),await (await s.export({format:'layout'})).text());
}
await (await PresentationFile.exportPptx(p)).save(path.join(BUILD,'candidate.pptx'));
await fs.writeFile(path.join(BUILD,'content.ndjson'),(await p.inspect({kind:'slide,textbox,chart,notes',maxChars:70000})).ndjson);
console.log('Built 2 slides');
