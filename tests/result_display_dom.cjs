// Run with Node and jsdom available: node tests/result_display_dom.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM } = require('jsdom');
const root = path.resolve(__dirname, '..');
const job = 'b759c762f7e2486c81ad0e356dc996d9';
const result = {
  job_id: job, viewer: { slice_count: 83, initial_slice: 41, url_prefix: `/api/volume/${job}` },
  metrics: { case_id: 'pancreas_028', prediction_fold: 0, reference_available: false,
    dice: null, iou: null, prediction_foreground_voxels: 12345, prediction_foreground_volume_ml: 19.6 },
  provenance: { input: { orientation: ['R','A','S'], voxel_spacing: { values: [0.796875,0.796875,2.5], spatial_unit: 'mm' } },
    backend: { model_id: 'saved-model', checkpoint_name: 'checkpoint_final.pth', target: 'pancreas_parenchyma', requested_device: 'cuda', trainer: 'saved-trainer' },
    runtime_seconds: { inference: 1602.3 } },
  prediction_url: `/api/results/${job}/prediction.nii.gz`, provenance_url: `/api/results/${job}/prediction.json`,
};
(async () => {
  const dom = new JSDOM(fs.readFileSync(path.join(root,'prototype/live.html'),'utf8'), {
    url: `http://localhost:8001/?job=${job}`, runScripts: 'outside-only', pretendToBeVisual: true,
  });
  const w = dom.window;
  w.scrollTo = () => {};
  const calls = [];
  w.fetch = async (url, options) => {
    calls.push([url, options]);
    return { ok: true, json: async () => url === '/healthz' ? {
      inference_ready: true, inference_endpoint: '/api/infer',
      deployment: { model_id: 'current-model', display_name: 'Current model' },
    } : result };
  };
  w.eval(fs.readFileSync(path.join(root,'prototype/live.js'),'utf8'));
  await new Promise(resolve => setTimeout(resolve, 30));
  const text = id => w.document.getElementById(id).textContent.trim();
  assert.equal(text('segmentation-title'), 'pancreas_028');
  assert.equal(text('metadataCase'), 'pancreas_028');
  assert.equal(text('sliceTotal'), '83');
  assert.equal(text('sliceValue'), '42');
  assert.equal(w.document.getElementById('sliceSlider').max, '82');
  assert.equal(text('modelCheckpoint'), 'checkpoint_final.pth');
  assert.equal(text('selectedLane'), 'saved-model');
  assert.equal(text('runtime'), '1602.3 s (inference)');
  assert.equal(text('dice'), 'Not evaluated');
  assert.equal(text('predictionVolume'), '19.600 mL');
  assert.equal(text('errorVolume'), 'Not evaluated');
  assert.equal(text('components'), 'Not evaluated');
  assert.equal(text('volumeError'), 'Not evaluated');
  assert.equal(w.document.querySelector('.insight').hidden, true);
  assert.equal(w.document.getElementById('openCasesButton').hidden, true);
  assert.equal(w.document.getElementById('reference').required, false);
  assert.equal(w.document.getElementById('provenanceExport').closest('.setup-actions') !== null, true);
  assert.equal(calls.length, 2);
  assert.equal(calls.every(([,options]) => !options?.method || options.method === 'GET'), true);
  w.eval('showServerResult({metrics: {case_id: "second_scan", reference_available: false}})');
  assert.equal(text('runtime'), 'Not recorded');
  assert.equal(text('modelCheckpoint'), 'Not recorded');
  assert.equal(text('metadataSpacing'), 'Not evaluated');
  assert.equal(text('segmentation-title'), 'second_scan');
  dom.window.close();
  console.log('PASS: saved-job restore, actual metadata, no-reference fields, stale-field reset; no POST.');
})().catch(error => { console.error(error); process.exitCode = 1; });
