import {Presentation} from '@oai/artifact-tool';
let p=Presentation.create();
console.log(p.help('*',{search:'shape.delete|math|equation',include:['index','examples','notes'],maxChars:3500}).ndjson);
