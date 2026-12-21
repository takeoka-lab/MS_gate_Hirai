import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {finalizePresentation} from '/Users/hirainoa/.codex/plugins/cache/openai-primary-runtime/presentations/26.1119.11507/skills/presentations/container_tools/artifact_tool_utils.mjs';
const workspaceDir=process.cwd();
const skill='/Users/hirainoa/.codex/plugins/cache/openai-primary-runtime/presentations/26.1119.11507/skills/presentations';
const ref='/Users/hirainoa/Downloads/hem3_template_for_hirai/THeatA_HEM3_deck_template.pptx';
const r=await finalizePresentation({
workspaceDir,
candidatePath:path.join(workspaceDir,'.codex-build/hem3_two_slides/candidate_math.pptx'),
finalPath:path.join(workspaceDir,'outputs/hem3_two_slides/HEM3_MS_Gate_QPT_Pauli_Twirling.pptx'),
pythonExecutable:'/Users/hirainoa/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
layoutArgs:['--expected-slide-size-emu','12192119,6858000','--validate-bullet-geometry','--validate-heading-fit'],
explicitTotalSlideCount:2,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[2],
materializeLiteralChartWorkbooks:true,
fontPolicy:{basis:'reference',families:['Segoe UI'],referencePath:ref,referenceSha256:crypto.createHash('sha256').update(await fs.readFile(ref)).digest('hex')},
verifyArtifactToolImport:true,
receiptPath:path.join(workspaceDir,'.codex-build/hem3_two_slides/validation.json')
});
console.log(JSON.stringify(r));
