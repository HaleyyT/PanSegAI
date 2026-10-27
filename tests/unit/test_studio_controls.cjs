const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('prototype/live.js', 'utf8');
const nodes = new Map();
const node = id => { if (!nodes.has(id)) nodes.set(id, {textContent:'',hidden:false,disabled:false,value:'',files:[],dataset:{},focus(){},setAttribute(k,v){this[k]=v;},removeAttribute(k){delete this[k];}}); return nodes.get(id); };
const steps = ['upload','configure','run','review'].map(step=>({...node('step-'+step),dataset:{step}}));
const panels = ['upload','configure','run','review'].map(panel=>({dataset:{panel},hidden:panel!=='upload'}));
const context = vm.createContext({
 $:node, $$:selector=>selector==='[data-step]'?steps:selector==='[data-panel]'?panels:[],
 document:{documentElement:{dataset:{}}},window:{scrollTo(){}},
 busy:false,completedRun:null,API_BASE:'',sliceStack:null,sliceRequest:0,sliceSlider:node('#sliceSlider'),
 setHealth(){},mountSliceStack(){},updateLayers(){},showToast(){},
});
vm.runInContext(source.slice(source.indexOf('function setText('),source.indexOf('function clearResult()')),context);
vm.runInContext(source.slice(source.indexOf("let currentStep = 'upload'"),source.indexOf("$$('[data-step]').forEach(button => button.addEventListener")),context);
vm.runInContext('updateFlowNavigation(); goToStep("configure")',context);
assert.equal(vm.runInContext('currentStep',context),'upload');
assert(node('#nextConfigure').disabled);
node('#image').files=[{name:'synthetic.nii'}];
vm.runInContext('goToStep("configure")',context);
assert.equal(vm.runInContext('currentStep',context),'configure');
context.busy=true;
vm.runInContext('goToStep("run", true); goToStep("upload")',context);
assert.equal(vm.runInContext('currentStep',context),'run');
assert(steps.find(x=>x.dataset.step==='configure').disabled);
context.busy=false;
context.result={case_id:'synthetic',reference_present:false,result_kind:'fresh',metrics:{prediction_volume_ml:0,predicted_foreground_voxels:0,predicted_component_count:0},slice_stack:{},provenance:{backend:{test_time_augmentation_enabled:false}}};
vm.runInContext('showServerResult(result)',context);
assert.equal(vm.runInContext('currentStep',context),'review');
for (const id of ['#dice','#hd95','#precision','#iou','#referenceVolume']) assert.equal(node(id).textContent,'Not evaluated');
assert.equal(node('#predictionVolume').textContent,'0.00 mL');
assert.equal(node('#headlineMetric').textContent,'0.00 mL');
assert.equal(node('#voxels').textContent,'0');
assert.equal(node('#components').textContent,'0');
assert.equal(node('#runTta').textContent,'Off · faster inference');
context.result={...context.result,reference_present:true,metrics:{dice:0.8,hd95_mm:1.5,prediction_volume_ml:12},provenance:{backend:{test_time_augmentation_enabled:true}}};
vm.runInContext('showServerResult(result)',context);
assert.equal(node('#headlineMetric').textContent,'0.8000');
assert.equal(node('#runTta').textContent,'On · full augmentation');
assert(node('#diceComparisonRow').hidden);
const ids=[...fs.readFileSync('prototype/live.html','utf8').matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
assert.equal(new Set(ids).size,ids.length,'duplicate control IDs');
console.log('PASS: guided-state guards, reference-free measurements, real result settings and unique controls');

// macOS can grey out valid compound-extension files with an accept filter.
const uploadHtml = fs.readFileSync('prototype/live.html', 'utf8');
for (const id of ['image','reference']) {
  const input = uploadHtml.match(new RegExp('<input id="' + id + '"[^>]*>'))[0];
  assert(!/\baccept=/.test(input), 'Native picker must allow NIfTI selection on macOS');
}

context.result={...context.result, reference_present:false, upload_context:{training_exposure:'HELD_OUT_BY_CONFIGURED_FOLD',fold:0}, provenance:{model_selection:{id:'nnunet',name:'nnU-Net',modality:'MRI_T2',fold:0},backend:{fold:0,modality:'MRI_T2',test_time_augmentation_enabled:false}}};
vm.runInContext('showServerResult(result)',context);
assert.equal(node('#topExposure').textContent,'Held out by fold 0');
assert.equal(node('#selectedLane').textContent,'nnU-Net · fold 0');
assert(!node('#percentile').textContent.includes('tumour'));
console.log('PASS: MRI saved-result model/fold and source-pancreas wording');

context.result={...context.result, upload_context:{training_exposure:'TWO_MEMBERS_TRAINED_ON_CASE'}, provenance:{model_selection:{id:'nnunet',name:'nnU-Net',modality:'MRI_T2',fold:null,folds:[0,1,2],inference_strategy:'ensemble'},backend:{modality:'MRI_T2'}}};
vm.runInContext('showServerResult(result)',context);
assert.equal(node('#selectedLane').textContent,'nnU-Net · ensemble folds 0, 1, 2');
assert.equal(node('#topModel').textContent,'nnU-Net / Three-fold ensemble');
assert(node('#topExposure').textContent.includes('not held-out evaluation'));
context.result.upload_context.training_exposure='UNVERIFIED_TRAINING_EXPOSURE';
vm.runInContext('showServerResult(result)',context);
assert.equal(node('#topExposure').textContent,'Unknown — unseen status not verified');
console.log('PASS: ensemble identities and training exposure are not mistaken for fold-2 held-out results');
const viewerCss=require('node:fs').readFileSync('prototype/live.css','utf8');
const zIndex=id=>Number([...viewerCss.matchAll(new RegExp('#'+id+'\\s*\\{[^}]*z-index:\\s*(\\d+)','g'))].at(-1)[1]);
assert(zIndex('viewerOverlay')>zIndex('viewerReference'));
assert(zIndex('viewerReference')>zIndex('viewerBase'));
console.log('PASS: reference is below prediction in the live viewer');
