import fs from 'node:fs/promises';
import {FileBlob,PresentationFile} from '@oai/artifact-tool';
const p=await PresentationFile.importPptx(await FileBlob.load('.codex-build/hem3_two_slides/candidate_math.pptx'));
for(const [i,s]of p.slides.items.entries())await fs.writeFile(`.codex-build/hem3_two_slides/refined-${i+1}.png`,new Uint8Array(await(await s.export({format:'png',scale:1.5})).arrayBuffer()));
console.log('Rendered refined equations');
