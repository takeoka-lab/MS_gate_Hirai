from pathlib import Path
from pypdf import PdfReader, PdfWriter
import json
import subprocess

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
specs={
    'infidelity':('figures/infidelity_all_nominal.pdf',None),
    'chi_real':('results/calibration_channel_comparison/post_gate_noise_chi_after_nbar_4p0.pdf',(0,0,365,315)),
    'generator':('figures/nominal_generator_vs_nbar.pdf',(0,0,395.75952,235)),
    'drive_rect':('figures/bowers_hughes_waveforms_n4.pdf',(0,0,336,414)),
    'drive_hughes':('figures/bowers_hughes_waveforms_n4.pdf',(634,0,936,414)),
    'pulse_infidelity':('figures/pulse_shaping_residual_errors_100us.pdf',(0,222,519.054233,411.617565)),
}
manifest={}
for name,(source,box) in specs.items():
    reader=PdfReader(ROOT/source)
    page=reader.pages[0]
    if box:
        page.cropbox.lower_left=box[:2]
        page.cropbox.upper_right=box[2:]
    writer=PdfWriter()
    writer.add_page(page)
    target=OUT/f'{name}.pdf'
    writer.write(target)
    subprocess.run(['pdftoppm','-f','1','-singlefile','-cropbox','-r','240','-png',str(target),str(OUT/name)],check=True,capture_output=True)
    manifest[name]={'source':source,'crop_box':box,'path':str(OUT/f'{name}.png'),
                    'width':float(page.cropbox.width),'height':float(page.cropbox.height)}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps(manifest,ensure_ascii=False,indent=2))
