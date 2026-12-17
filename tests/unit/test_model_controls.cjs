const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const source = fs.readFileSync('prototype/live.js', 'utf8');
const nodes = new Map();
function node(id) {
  if (!nodes.has(id)) nodes.set(id, {value: '', disabled: false, textContent:'', children:[],
    replaceChildren(){this.children=[];}, appendChild(x){this.children.push(x);}, addEventListener(){}, closest(){return node(id+"-field");}, querySelector(){return node(id+"-option");}});
  return nodes.get(id);
}
const context = vm.createContext({$:node,document:{createElement(){return {};},querySelector:node},serverReady:false,busy:false,run:node('#run'),setHealth(){},preflight(){},setText(id,text){node('#'+id).textContent=text;}});
vm.runInContext(source.slice(source.indexOf('let modelCatalog = []'), source.indexOf('// Backend preflight and inference lifecycle')),context);
node('#model').value='nnunet';
context.catalog={default_model:'nnunet',modality:'CT',models:[{id:'pansegai',name:'PanSegAI',available:false,reason:'Evaluation pending'},{id:'nnunet',name:'nnU-Net',available:true,reason:'Ready',binding:{fold:2}},{id:'totalsegmentator',name:'TotalSegmentator',available:false,reason:'Web pending'}]};
vm.runInContext('configureModels(catalog)',context);
assert.equal(node('#model').children.length,3);
assert.equal(node('#run').disabled,false);
node('#model').value='pansegai';vm.runInContext('updateModelSelection()',context);
assert.equal(node('#run').disabled,true);
assert.equal(node('#modelHelp').textContent,'Evaluation pending');
context.catalog={...context.catalog,modality:'MRI_T2',models:context.catalog.models.map(m=>({...m,available:false,reason:'MRI pending',binding:undefined}))};
node('#model').value='nnunet';vm.runInContext('configureModels(catalog)',context);
assert.equal(node('#run').disabled,true);
assert.equal(node('#device').disabled,true);
assert(node('#modalityHelp').textContent.includes('CT model will not be used'));
node('#model').value='totalsegmentator';
context.catalog.models[2].available=true;
vm.runInContext('configureModels(catalog)',context);
assert.equal(node('#tta').disabled,true);
assert.equal(node('#uploadMode').value,'general');
assert.equal(node('#totalsegSettings').hidden,false);
console.log('PASS: inspectable pending options, CT readiness and MRI run blocking');

// TotalSegmentator auto must resolve independently of nnU-Net's Apple MPS support.
context.configureDevices = data => { context.deviceData = data; };
context.devices = {devices:[
  {value:'auto',available:true,resolved:'mps'},
  {value:'cuda',available:false},
  {value:'mps',available:true},
  {value:'cpu',available:true},
]};
node('#device').value='auto';
vm.runInContext('runtimeDevices = devices; updateModelSelection()',context);
assert.equal(context.deviceData.devices.find(d=>d.value==='auto').resolved,'cpu');
assert(!context.deviceData.devices.some(d=>d.value==='mps'));
context.devices.devices.find(d=>d.value==='cuda').available=true;
vm.runInContext('updateModelSelection()',context);
assert.equal(context.deviceData.devices.find(d=>d.value==='auto').resolved,'cuda');
console.log('PASS: TotalSegmentator automatic CPU/CUDA resolution');

context.catalog={default_model:'nnunet',modality:'MRI_T2',models:[{id:'nnunet',name:'nnU-Net',available:true,review_only:true,reason:'MRI development review',binding:{fold:0,planned_training_epochs:100},devices:['cpu','cuda']}]};
node('#model').value='nnunet';node('#modality').value='MRI_T2';
vm.runInContext('configureModels(catalog)',context);
assert.equal(node('#run').disabled,false);
assert.equal(node('#uploadMode').value,'verified');
assert.equal(node('#imageLabel').textContent,'Open your MRI T2 volume');
assert(node('#modelBinding').textContent.includes('MRI T2 · fold 0'));
assert(node('#modalityHelp').textContent.includes('development review only'));
assert(node('#referenceHelp').textContent.includes('0 background, 1 pancreas'));
assert.equal(node('.tradeoff-comparison').hidden,true);
console.log('PASS: MRI review labels, held-out mode and no CT timing claims');

context.catalog.models=[{id:'totalsegmentator',name:'TotalSegmentator',available:true,review_only:true,devices:['cpu','cuda']}];
node('#model').value='totalsegmentator';node('#totalsegFast').value='true';
vm.runInContext('configureModels(catalog)',context);
assert.equal(node('#uploadMode').value,'verified');
assert.equal(node('#totalsegSettings').hidden,true);
assert.equal(node('#totalsegFast').value,'false');
assert(node('#modelBinding').textContent.includes('MRI T2 · full scan'));
assert(!node('#modelBinding').textContent.includes('fold'));
console.log('PASS: MRI comparator uses verified review/full scan and hides CT settings');

context.catalog={default_model:'nnunet',modality:'MRI_T2',models:[{id:'nnunet',name:'nnU-Net',available:true,review_only:false,research_release:true,strategies:['single','ensemble'],binding:{fold:0,planned_training_epochs:100}}]};
node('#model').value='nnunet';vm.runInContext('configureModels(catalog)',context);
assert.equal(node('#uploadMode').value,'general');
assert(node('#uploadModelScope').textContent.includes('RESEARCH INFERENCE'));
assert.equal(node('#inferenceStrategy').disabled,false);
console.log('PASS: explicitly configured MRI research mode exposes the ensemble and general-upload flow');
context.catalog.default_strategy='ensemble';
vm.runInContext('configureModels(catalog)',context);
assert.equal(node('#inferenceStrategy').value,'ensemble');
console.log('PASS: configured MRI ensemble recipe is also the web default');

context.catalog={default_model:'nnunet',default_strategy:'single',modality:'MRI_T2',models:[{id:'nnunet',name:'nnU-Net',available:true,research_release:true,frozen_recipe:true,strategies:['single'],binding:{fold:1,planned_training_epochs:100}}]};
node('#tta').value='false';node('#inferenceStrategy').value='ensemble';
vm.runInContext('configureModels(catalog)',context);
assert.equal(node('#tta').value,'true');assert.equal(node('#tta').disabled,true);
assert.equal(node('#inferenceStrategy').value,'single');assert.equal(node('#inferenceStrategy').disabled,true);
assert.equal(node('#uploadMode').value,'general');
assert(node('#modelBinding').textContent.includes('fold 1'));
assert(node('#ttaHelp').textContent.includes('frozen model recipe'));
console.log('PASS: frozen single-checkpoint controls cannot change TTA or ensemble recipe');
context.catalog.modality='CT';context.catalog.models[0].modality='CT';node('#modality').value='CT';
vm.runInContext('configureModels(catalog)',context);
assert(!context.deviceData.devices.some(d=>d.value==='mps'));
console.log('PASS: frozen CT also restricts device selection to its sealed CPU/CUDA support');

// The packaged comparator has a sealed CPU recipe and distinct component hashes.
node('#device').options=[{value:'cpu',disabled:false},{value:'cuda',disabled:false},{value:'auto',disabled:false}];
context.catalog={default_model:'totalsegmentator',modality:'CT',models:[{id:'totalsegmentator',name:'TotalSegmentator',modality:'CT',available:true,research_release:true,packaged_comparator:true,strategies:['single'],binding:{task:'total',checkpoint_hashes:{'Dataset291/fold_0/checkpoint_final.pth':'a'.repeat(64)}}}]};
node('#model').value='totalsegmentator';node('#modality').value='CT';node('#totalsegFast').value='true';node('#device').value='cuda';
vm.runInContext('configureModels(catalog)',context);
assert.equal(node('#device').value,'cpu');
assert(node('#device').options.filter(o=>o.value!=='cpu').every(o=>o.disabled));
assert.equal(node('#totalsegFast').value,'false');assert.equal(node('#totalsegFast').disabled,true);
assert.equal(node('#totalsegSettings').hidden,true);
assert(node('#modelBinding').textContent.includes('task total'));
assert(node('#modelBinding').textContent.includes('a'.repeat(64)));
assert(node('#modelBinding').textContent.includes('components fold 0'));
assert.equal(node('#uploadMode').value,'general');
console.log('PASS: packaged comparator locks CPU/standard resolution and exposes actual upstream component identities');
