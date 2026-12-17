const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const pending=[];
class Image {constructor(){this.style={};}set src(value){this.url=value;pending.push(this);}get src(){return this.url;}}
const context=vm.createContext({Image});
vm.runInContext(fs.readFileSync('prototype/report.js','utf8'),context);
const Viewer=context.PanSegAIOffline.OfflineSliceViewer;
function fixture(reference=true){
 const nodes=new Map();
 const find=selector=>{if(!nodes.has(selector))nodes.set(selector,{value:'42',checked:true,style:{setProperty(){}},listeners:{},addEventListener(name,fn){this.listeners[name]=fn;},replaceChildren(...children){this.children=children;}});return nodes.get(selector);};
 const data={manifest:{count:3,initial_index:0,display_aspect:1.4,reference_present:reference,modality:'MRI_T2'},frames:Array.from({length:3},(_,i)=>Object.fromEntries(['scan','prediction','reference'].map(k=>[k,'data:image/png;base64,'+k+i])))};
 const viewer=new Viewer({querySelector:find},data);return {viewer,find,data};
}
const flush=async()=>{pending.splice(0).reverse().forEach(image=>image.onload());await new Promise(resolve=>setImmediate(resolve));};
(async()=>{
 const {viewer,find}=fixture();await flush();await viewer.ready;
 assert.equal(find('[data-slice-position]').textContent,'Slice 1 of 3');assert(find('[data-slice-previous]').disabled);
 assert.equal(viewer.images[0].style.zIndex,'0');assert.equal(viewer.images[2].style.zIndex,'1');assert.equal(viewer.images[1].style.zIndex,'2');
 assert.equal(find('[data-slice-frame]').children.at(-1),viewer.images[1],'Prediction must be last in DOM order too');
 viewer.setSlice(1);viewer.setSlice(999);await flush();
 assert.equal(find('[data-slice-position]').textContent,'Slice 3 of 3');assert(find('[data-slice-next]').disabled);
 assert(viewer.images.every(image=>image.src.endsWith('2')),'Rapid navigation must commit all layers from one slice');
 assert.equal(find('[data-slice-frame]').children.at(-1),viewer.images[1],'Navigation must retain prediction on top');
 find('[data-slice-prediction]').checked=false;find('[data-slice-prediction]').listeners.input();
 assert(viewer.images[1].hidden);assert(!viewer.images[2].hidden);
 find('[data-slice-opacity]').value='20';find('[data-slice-opacity]').listeners.input();assert.equal(viewer.images[2].style.opacity,.2);
 find('[data-slice-prediction]').checked=true;find('[data-slice-opacity]').value='100';find('[data-slice-opacity]').listeners.input();
 assert.equal(viewer.images[1].style.opacity,1);assert.equal(viewer.images[2].style.opacity,1);
 assert.equal(find('[data-slice-frame]').children.at(-1),viewer.images[1],'Opaque reference must remain below opaque prediction');
 let prevented=false;find('[data-slice-stage]').listeners.keydown({key:'Home',preventDefault(){prevented=true;}});await flush();
 assert(prevented);assert.equal(viewer.index,0);
 const absent=fixture(false);await flush();assert(absent.find('[data-slice-reference]').disabled);
 assert(absent.find('[data-slice-status]').textContent.includes('accuracy not evaluated'));
 absent.data.frames[1].scan='https://example.com/scan.png';await absent.viewer.setSlice(1);
 assert(absent.find('[data-slice-status]').textContent.includes('Only embedded PNG'));
 assert.equal(absent.find('[data-slice-frame]').children.length,0);
 pending.splice(0);
 console.log('PASS: offline slice bounds, atomic rapid navigation, keyboard controls, overlays, opacity, missing reference and external-image rejection');
})().catch(error=>{console.error(error);process.exitCode=1;});
