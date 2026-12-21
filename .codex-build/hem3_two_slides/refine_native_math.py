from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from pathlib import Path
B=Path('.codex-build/hem3_two_slides')
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
A=NS['a'];P=NS['p']
def sub(t):return (t,-25000,1700)
def sup(t):return (t,30000,1700)
M={
'initial-state':['ϱ(0) = ρ',sub('in'),' ⊗ ρ',sub('th'),'(n̄)'],
'master-equation-2':['             + ∑',sub('k'),' D[L',sub('k'),'](ϱ)'],
'trace-equation':['G(ρ',sub('in'),') = Tr',sub('mot'),'[ϱ(t',sub('g'),')]'],
'error-convention':['E = G ∘ U',sub('MS'),sup('−1')],
'chi-expansion':['E(ρ) = ∑',sub('μν'),' χ',sub('μν'),' P',sub('μ'),'ρP',sub('ν')],
'qpt-detail':[
 ['16 inputs: { |0⟩, |1⟩, |+⟩, |+i⟩ }',('⊗2',30000,1150)],
 ['P',('μ',-25000,1150),', P',('ν',-25000,1150),' ∈ {I, X, Y, Z}',('⊗2',30000,1150),',   Tr χ = 1'],
 ['G = E ∘ U',('MS',-25000,1150),'   (U',('MS',-25000,1150),': ideal MS channel)']],
 'twirl-diagonal':['χ',sub('PT'),' = diag(χ)'],
 'pauli-channel':['E',sub('PT'),'(ρ) = ∑',sub('P'),' p',sub('P'),' PρP'],
 'pauli-probabilities':['p',sub('P'),'(n̄) = χ',sub('PP'),'(n̄)'],
 'infidelity-formula':['1 − F',sub('avg'),' = ⅘ (1 − p',sub('II'),')'],
 'temperature-relation':['n̄ = [exp(ℏω / k',('B',-25000,1150),'T) − 1]',('−1',30000,1150)]}
with ZipFile(B/'candidate.pptx') as z: parts={n:z.read(n) for n in z.namelist()}
for i in (1,2):
 file=f'ppt/slides/slide{i}.xml';r=E.fromstring(parts[file])
 for s in r.findall('.//p:sp',NS):
  nv=s.find('./p:nvSpPr/p:cNvPr',NS);name=nv.get('name')
  tb=s.find('p:txBody',NS)
  if tb is None:continue
  if name=='TextBox 2':
   tb.find('a:bodyPr',NS).set('anchor','ctr')
   for pa in tb.findall('a:p',NS):
    pp=pa.find('a:pPr',NS)
    if pp is not None:
     for el in list(pp):
      if E.QName(el).localname in ('spcBef','spcAft'):pp.remove(el)
  if name=='TextBox 6':
   for pa in tb.findall('a:p',NS):
    pp=pa.find('a:pPr',NS)
    if pp is None:pp=E.Element(f'{{{A}}}pPr');pa.insert(0,pp)
    pp.set('algn','r')
  if name not in M:continue
  pt=1600 if name in ('qpt-detail','temperature-relation') else 2400
  col='555F6B' if pt==1600 else '202020'
  for pa in list(tb.findall('a:p',NS)):tb.remove(pa)
  lines=M[name] if isinstance(M[name][0],list) else [M[name]]
  for line in lines:
   pa=E.SubElement(tb,f'{{{A}}}p')
   pp=E.SubElement(pa,f'{{{A}}}pPr',algn='l')
   E.SubElement(pp,f'{{{A}}}buNone')
   for token in line:
    if isinstance(token,tuple):txt,base,size=token
    else:txt,base,size=token,0,pt
    rr=E.SubElement(pa,f'{{{A}}}r')
    rp=E.SubElement(rr,f'{{{A}}}rPr',lang='en-US',sz=str(size),b='0',baseline=str(base))
    E.SubElement(E.SubElement(rp,f'{{{A}}}solidFill'),f'{{{A}}}srgbClr',val=col)
    E.SubElement(rp,f'{{{A}}}latin',typeface='Segoe UI')
    E.SubElement(rp,f'{{{A}}}ea',typeface='Meiryo')
    E.SubElement(rr,f'{{{A}}}t').text=txt
   E.SubElement(pa,f'{{{A}}}endParaRPr',sz=str(pt),lang='en-US')
 parts[file]=E.tostring(r,xml_declaration=True,encoding='UTF-8',standalone=True)
# Keep the speaker narrative, removing temporary notation explanations.
for n,data in list(parts.items()):
 if n.startswith('ppt/notesSlides/notesSlide') and n.endswith('.xml'):
  ss=data.decode('utf8').replace('表示式のχ(P,Q)は通常のχ_{PQ}の意味です。','').replace('表示式のχ(P,P)はχ_PP、χPTはχ_PT、EPTはE_PTの意味です。','')
  parts[n]=ss.encode('utf8')
with ZipFile(B/'candidate_math.pptx','w',ZIP_DEFLATED) as z:
 for n,data in parts.items():z.writestr(n,data)
print('Formatted native editable subscripts and superscripts')
