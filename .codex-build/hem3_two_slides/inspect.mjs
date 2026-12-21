import fs from 'node:fs/promises';
import {FileBlob,PresentationFile} from '@oai/artifact-tool';
const p=await PresentationFile.importPptx(await FileBlob.load('/Users/hirainoa/Downloads/hem3_template_for_hirai/THeatA_HEM3_deck_template.pptx'));
await fs.writeFile('.codex-build/hem3_two_slides/template_inspect.ndjson',(await p.inspect({kind:'slide,layout,shape',maxChars:250000})).ndjson);
for (const i of [8,13,15]) {
 const s=p.slides.getItem(i);
 await fs.writeFile(`.codex-build/hem3_two_slides/template_${i+1}.png`,new Uint8Array(await (await s.export({format:'png',scale:1})).arrayBuffer()));
}
console.log(JSON.stringify({slides:p.slides.items.length,shapes:p.slides.getItem(8).shapes.items.map(s=>({id:s.id,name:s.name,text:s.text.toString(),pos:s.position}))}));
