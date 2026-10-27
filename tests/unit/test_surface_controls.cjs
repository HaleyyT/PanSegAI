const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const context = vm.createContext({Float32Array, AbortController});
vm.runInContext(fs.readFileSync('prototype/surface.js', 'utf8'), context);
const {rotation, transform, normalizePositions, validateMesh, SurfaceViewer} = context.PanSegAISurface;
const near = (a,b) => assert(Math.abs(a-b) < 1e-6, `${a} != ${b}`);

// Physical RAS orientation, not array-index directions, controls the camera.
const anterior = rotation(0,0);
assert.deepEqual(Array.from(transform(anterior,[1,0,0])),[-1,0,0]);
assert.deepEqual(Array.from(transform(anterior,[0,1,0])),[0,0,1]);
assert.deepEqual(Array.from(transform(anterior,[0,0,1])),[0,1,0]);
for (const matrix of [anterior, rotation(.8,.5)]) {
  const x=transform(matrix,[1,0,0]), y=transform(matrix,[0,1,0]), z=transform(matrix,[0,0,1]);
  for (const v of [x,y,z]) near(Math.hypot(...v),1);
  near(x.reduce((sum,v,i)=>sum+v*y[i],0),0);
  near(x[0]*(y[1]*z[2]-y[2]*z[1])-x[1]*(y[0]*z[2]-y[2]*z[0])+x[2]*(y[0]*z[1]-y[1]*z[0]),1);
}
// Fit uses one common scale, preserving anisotropy and aspect ratio.
const positions = normalizePositions([100,10,0,104,12,1]);
near((positions[3]-positions[0])/(positions[4]-positions[1]),2);
near((positions[3]+positions[0]),0);

const triangle = {schema_version:1,coordinate_system:'RAS',display_only:true,foreground_voxels:1,
  positions:[0,0,0,1,0,0,0,1,0],normals:[0,0,1,0,0,1,0,0,1],indices:[0,1,2],bounds:[[0,0,0],[1,1,0]]};
assert.equal(validateMesh(triangle),triangle);
for (const change of [{indices:[0,1,3]}, {positions:[NaN,0,0]}, {normals:[]}, {coordinate_system:'LPS'}, {foreground_voxels:0}]) {
  assert.throws(()=>validateMesh({...triangle,...change}));
}

const node = () => ({hidden:false, disabled:false, textContent:'', removeAttribute(k){delete this[k];}});
function viewer() {
  const v = Object.create(SurfaceViewer.prototype);
  Object.assign(v, {request:0,status:node(),stage:node(),controls:node(),loadButton:node(),download:node(),find:()=>node(),
    dispose(){this.disposed=(this.disposed||0)+1;this.gl=null;},scheduleDraw(){},setupGraphics(mesh){this.loaded=mesh;this.gl={};}});
  v.resetCamera(); return v;
}

(async () => {
  const v=viewer(); v.setResult({url:'/ct/api/results/one/surface',downloadUrl:'/ct/api/results/one/surface.html'});
  await v.load(triangle);
  assert.equal(v.loaded,triangle); assert.equal(v.stage.hidden,false); assert.equal(v.controls.hidden,false);
  v.action('front'); near(v.yaw,0); near(v.pitch,0);
  for (let i=0;i<50;i++) v.action('in'); assert.equal(v.zoom,8);
  v.action('reset'); near(v.zoom,1);
  await v.load({...triangle,foreground_voxels:0,positions:[],normals:[],indices:[],bounds:null});
  assert(v.status.textContent.includes('Empty prediction')); assert.equal(v.stage.hidden,true);
  assert.equal(v.controls.hidden,true);

  let resolve;
  context.fetch = () => new Promise(done => {resolve=done;});
  v.setResult({url:'/ct/api/results/old/surface'});
  const pending=v.load();
  v.setResult({url:'/mri/api/results/new/surface'});
  resolve({ok:true,json:async()=>triangle}); await pending;
  assert.equal(v.stage.hidden,true,'A late surface must not replace the newly selected result');
  assert.equal(v.loadButton.disabled,false);
  context.fetch=async()=>({ok:false,json:async()=>({detail:'Saved mask SHA-256 differs'})});
  await v.load();
  assert(v.status.textContent.includes('SHA-256'));
  assert.equal(v.stage.hidden,true); assert.equal(v.loadButton.disabled,false);
  v.setResult(null);
  assert.equal(v.download.hidden,true); assert.equal(v.loadButton.disabled,true);
  assert.equal(v.download.href,undefined);
  console.log('PASS: RAS camera, physical proportions, invalid geometry, camera controls, empty masks, stale requests and recoverable errors');
})().catch(error=>{console.error(error);process.exitCode=1;});
