const fs=require('fs'),vm=require('vm'),assert=require('assert');
const elements=new Map();
function element(){return {textContent:'',value:'42',checked:true,hidden:false,disabled:false,style:{setProperty(){}},classList:{toggle(){}},dataset:{},children:[],replaceChildren(){this.children=[]},appendChild(c){this.children.push(c)},addEventListener(){},setAttribute(){}}}
const $=id=>{if(!elements.has(id))elements.set(id,element());return elements.get(id)};
const markers=[element(),element(),element()];
const $$=s=>s==='.range-markers span'?markers:s==='.profile-bar'?$('#profile').children:[];
const pending=[];
class Img{set src(v){this.url=v;pending.push(this)}get src(){return this.url}}
const ctx=vm.createContext({$, $$,Image:Img,API_BASE:'',document:{createElement:element},showToast:()=>{},setText:(id,v)=>$('#'+id).textContent=v});
const src=fs.readFileSync('prototype/live.js','utf8');
vm.runInContext(src.slice(src.indexOf("const profile = $('#profile');"),src.indexOf("const imageFrame = $('#imageFrame');")),ctx);
const flush=async()=>{pending.splice(0).reverse().forEach(i=>i.onload());await new Promise(r=>setImmediate(r));};
(async()=>{vm.runInContext("mountSliceStack({count:3,initial_index:0,display_aspect:1,spacing_mm:[1,1,2],base_url:'/slices',prediction_voxels_by_slice:[0,3,1],reference_present:true},'test')",ctx);await flush();assert.equal($('#sliceValue').textContent,1);assert.equal($('#displayWindow').textContent,'WINDOW 40 / 400 HU');vm.runInContext("mountSliceStack({count:3,initial_index:0,display_aspect:1,spacing_mm:[1,1,2],base_url:'/slices',prediction_voxels_by_slice:[0,3,1],reference_present:true,modality:'MRI_T2'},'mri')",ctx);await flush();assert.equal($('#displayWindow').textContent,'MRI · 1–99% INTENSITY');assert($('#previousSlice').disabled);vm.runInContext('setSlice(2);setSlice(3)',ctx);await flush();assert.equal($('#sliceValue').textContent,3);assert($('#viewerBase').src.endsWith('0002_ct.png'));assert($('#viewerReference').src.endsWith('0002_reference.png'));assert($('#nextSlice').disabled);$('#showPrediction').checked=false;vm.runInContext('updateLayers()',ctx);assert($('#viewerOverlay').hidden);assert(!$('#viewerReference').hidden);vm.runInContext(src.slice(src.indexOf('function clearResult()'),src.indexOf('async function refreshSavedResults()')),ctx);vm.runInContext('clearResult()',ctx);assert.equal($('#sliceValue').textContent,'—');assert.equal(markers[0].textContent,'—');assert.equal($('#metadataCase').textContent,'Not evaluated');assert($('#viewerBase').hidden);assert($('#exportButton').disabled);console.log('PASS: actual JS controls, bounds, atomic layer selection, rapid-navigation stale request protection, independent overlay toggle')})().catch(e=>{console.error(e);process.exit(1)});

require('./test_studio_controls.cjs');
