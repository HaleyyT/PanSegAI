/*
 * PanSegAI Week 8 research console interactions.
 * Backend contract: GET /healthz and POST /api/demo.
 * Model selection is a comparison lane until model-specific bundles are connected.
 */

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const toast = $('#toast');
let toastTimer;

function showToast(message) {
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 3400);
}

// ---------------------------------------------------------------------------
// Screen navigation
// ---------------------------------------------------------------------------

function setView(view) {
  if (document.body.dataset.deployment === 'true' && view !== 'segmentation') return;
  $$('.screen').forEach((screen) => {
    screen.classList.toggle('active', screen.dataset.screen === view);
  });

  $$('.nav-button').forEach((button) => {
    button.setAttribute('aria-current', button.dataset.view === view ? 'page' : 'false');
  });

  window.scrollTo({ top: 0, behavior: 'smooth' });
}

$$('[data-view]').forEach((button) => {
  button.addEventListener('click', () => setView(button.dataset.view));
});

$('#openCasesButton').addEventListener('click', () => setView('cases'));

$('#focusRunButton').addEventListener('click', () => {
  setView('segmentation');
  $('#inferenceSetup').scrollIntoView({ behavior: 'smooth', block: 'center' });
});

$('.brand-mark').addEventListener('click', (event) => {
  event.preventDefault();
  setView('segmentation');
});

// ---------------------------------------------------------------------------
// Slice profile and viewer controls
// ---------------------------------------------------------------------------

const profile = $('#profile');

for (let index = 1; index <= 56; index += 1) {
  const bar = document.createElement('span');
  const flaggedSlices = [9, 10, 11, 31, 32, 33, 45];

  bar.className = `profile-bar${flaggedSlices.includes(index) ? ' flagged' : ''}`;
  bar.dataset.profileIndex = index;
  profile.appendChild(bar);
}

const sliceSlider = $('#sliceSlider');
let activeVolume = null;
let sliceRequest = 0;
let sliceTimer;

function showVolumeSlice(index) {
  const request = ++sliceRequest;
  const picture = new Image();
  picture.onload = () => {
    if (request !== sliceRequest) return;
    $('#viewerBase').src = picture.src;
    $('#viewerBase').alt = 'Axial CT slice with saved PanSegAI prediction';
    $('#viewerBase').hidden = false;
    $('#viewerOverlay').hidden = true;
    $('#viewerSubtitle').textContent =
      `Axial slice ${index + 1} of ${activeVolume.slice_count} / CT + prediction`;
  };
  picture.onerror = () => {
    if (request === sliceRequest) {
      $('#viewerBase').hidden = true;
      $('#viewerSubtitle').textContent = 'Slice could not be loaded.';
    }
  };
  picture.src = `${activeVolume.url_prefix}/${index}`;
}

function setSlice(value) {
  const slice = Number(value);
  if (activeVolume) {
    const index = Math.max(0, Math.min(activeVolume.slice_count - 1, slice));
    $('#sliceValue').textContent = index + 1;
    ++sliceRequest;
    clearTimeout(sliceTimer);
    $('#viewerBase').hidden = true;
    $('#viewerSubtitle').textContent = `Loading axial slice ${index + 1}…`;
    sliceTimer = setTimeout(() => showVolumeSlice(index), 120);
    return;
  }

  $('#sliceValue').textContent = slice;
  $('#viewerSubtitle').textContent = `Slice ${slice} of ${sliceSlider.max} / prediction overlay`;

  $$('.profile-bar').forEach((bar) => {
    const barSlice = Math.round((Number(bar.dataset.profileIndex) / 56) * 113);
    bar.classList.toggle('selected', barSlice === slice);
  });
}

sliceSlider.addEventListener('input', (event) => setSlice(event.target.value));

$$('.profile-bar').forEach((bar) => {
  bar.addEventListener('click', () => {
    const slice = Math.max(1, Math.round((Number(bar.dataset.profileIndex) / 56) * 113));
    sliceSlider.value = slice;
    setSlice(slice);
  });
});

setSlice(sliceSlider.value);

const imageFrame = $('#imageFrame');
const viewerStage = $('#viewerStage');

$$('.viewer-tool').forEach((button) => {
  button.addEventListener('click', () => {
    const action = button.dataset.viewerAction;

    if (action === 'zoom') {
      imageFrame.classList.toggle('zoomed');
      button.classList.toggle('active');
    }

    if (action === 'crosshair') {
      viewerStage.classList.toggle('crosshair');
      button.classList.toggle('active');
    }

    if (action === 'measure') {
      imageFrame.classList.toggle('measure');
      button.classList.toggle('active');
    }

    if (action === 'reset') {
      imageFrame.classList.remove('zoomed', 'measure');
      viewerStage.classList.remove('crosshair');
      $$('.viewer-tool').forEach((tool) => tool.classList.remove('active'));
      showToast('Viewer reset to the default slice view.');
    }

    if (action === 'window') {
      showToast('Window and level controls are available in the connected volume viewer.');
    }

    if (action === 'fullscreen') {
      if (viewerStage.requestFullscreen) {
        viewerStage.requestFullscreen();
      } else {
        showToast('Full screen is not available in this browser.');
      }
    }
  });
});

$$('.segment-button').forEach((button) => {
  button.addEventListener('click', () => {
    $$('.segment-button').forEach((item) => item.classList.remove('active'));
    button.classList.add('active');
    showToast(`${button.textContent} distribution selected.`);
  });
});

// ---------------------------------------------------------------------------
// Input bundle and model comparison lane
// ---------------------------------------------------------------------------

function updateFileControl(input, nameSelector, controlSelector) {
  const name = input.files && input.files[0]
    ? input.files[0].name
    : 'Choose .nii or .nii.gz';

  $(nameSelector).textContent = name;
  $(controlSelector).classList.toggle('has-file', Boolean(input.files && input.files.length));
}

$('#image').addEventListener('change', () => {
  updateFileControl($('#image'), '#imageName', '#imageControl');
});

$('#reference').addEventListener('change', () => {
  updateFileControl($('#reference'), '#referenceName', '#referenceControl');
});

const MODEL_LABELS = {
  totalsegmentator: 'TotalSegmentator',
  nnunet: 'Standard nnU-Net',
  pansegai: 'PanSegAI improvement',
};

const modelSelect = $('#model');

modelSelect.addEventListener('change', () => {
  const label = MODEL_LABELS[modelSelect.value];

  $('#selectedLane').textContent = label;
  $('#topModel').textContent = `${label} / Fold 0`;
  showToast(`${label} selected for this research comparison.`);
});

// Keep the execution boundary visible beside the comparison selector.
$('#model').closest('.field').querySelector('.field-help').textContent =
  'Comparison lane only. The current server runs its configured model bundle.';

// ---------------------------------------------------------------------------
// Backend preflight and inference lifecycle
// ---------------------------------------------------------------------------

const health = $('#health');
const healthText = $('#healthText');
const run = $('#run');
let inferenceEndpoint = '/api/demo';
let latestResult = null;

function configureDeployment(data) {
  inferenceEndpoint = data.inference_endpoint || '/api/demo';
  if (!data.deployment) return;
  const model = data.deployment;
  document.body.dataset.deployment = 'true';
  setView('segmentation');
  $$('[data-view]').forEach(button => { button.hidden = button.dataset.view !== 'segmentation'; });
  $('#openCasesButton').hidden = true;
  $('#searchButton').hidden = true;
  const predictionDownload = $('#exportButton');
  predictionDownload.className = 'button';
  predictionDownload.textContent = 'Download prediction mask';
  predictionDownload.setAttribute('aria-label', 'Download prediction mask');
  predictionDownload.title = 'Download prediction mask';
  $('.setup-actions').appendChild(predictionDownload);
  $('.setup-actions').appendChild($('#provenanceExport'));
  $('#provenanceExport').textContent = 'Download provenance';
  setText('setup-title', 'Run CT inference');
  $('#inferenceSetup .card-head p').textContent = 'Upload a CT scan; a binary parenchyma reference is optional.';
  setText('run', 'Run segmentation');
  $('.notice-meta').textContent = 'EXPLORATORY · DEVELOPMENT_ONLY';
  $('#case').closest('.field').querySelector('.field-help').textContent =
    'Recognised MSD filenames are checked against the selected validation fold.';

  $('label[for="image"]').textContent = 'CT image';
  $('label[for="reference"]').textContent = 'Binary reference (optional)';
  $('.page-description').textContent = 'Inspect the saved CT prediction and its recorded provenance.';
  $('#viewerLegend').textContent = 'Red: PanSegAI prediction (45% opacity). Reference overlay is not displayed.';
  setText('overlayState', '45% opacity');
  $$('.legend-swatch.prediction').forEach(el => { el.style.background = 'rgb(255, 65, 65)'; });
  $('.profile-legend').hidden = true;
  $('.range-markers span:nth-child(2)').textContent = 'Axial slices';
  $$('[data-screen="segmentation"] .insight').forEach(el => { el.hidden = true; });
  $$('.context-pill').forEach(el => { el.hidden = !el.querySelector('#topModel'); });
  $$('.metric-context').forEach(el => { Array.from(el.childNodes).filter(node => node.nodeType === 3).forEach(node => { node.textContent = ''; }); });
  // The other research screens contain sample cohort data, not this job's results.
  $$('.viewer-tool').forEach(button => {
    if (['window', 'measure'].includes(button.dataset.viewerAction)) button.disabled = true;
  });
  clearResultFields();
  $('#model').replaceChildren(new Option(model.display_name, model.model_id));
  $('#model').disabled = true;
  $('#model').closest('.field').querySelector('.field-help').textContent =
    'The server runs this exact configured model version.';
  $('#selectedLane').textContent = model.display_name;
  $('#topModel').textContent = model.display_name;
  $('#case').required = false;
  $('#case').disabled = true;
  $('#case').value = '';
  $('#case').placeholder = 'Determined from uploaded file';
  $('#reference').required = false;
  $('#reference').closest('.field').querySelector('.field-help').textContent =
    'Optional binary parenchyma reference for Dice and IoU.';
  $('#image').closest('.field').querySelector('.field-help').textContent =
    'Upload a compatible 3D abdominal CT NIfTI.';
  $('#viewerBase').hidden = true;
  $('#viewerOverlay').hidden = true;
  $('#sliceSlider').disabled = true;
  $('#profile').hidden = true;
  $$('.segment-button').forEach(button => { button.disabled = true; });
  $('#viewerSubtitle').textContent = 'No prediction displayed yet.';
  ['dice', 'iou', 'hd95', 'nsd', 'referenceVolume',
   'predictionVolume', 'volumeError'].forEach(id => setText(id, 'Not evaluated'));
}


function setHealth(kind, message) {
  health.className = `preflight ${kind}`;
  healthText.textContent = message;
}

async function preflight() {
  if (window.location.protocol === 'file:') {
    setHealth('preview', 'Static preview. Start the local web server to enable inference.');
    return;
  }

  try {
    const response = await fetch('/healthz');
    const data = await response.json();

    configureDeployment(data);
    if (data.inference_ready) {
      setHealth(
        'ready',
        `Ready. Run ${data.run_id || 'configured'} with ${data.target_version || 'locked target'}.`,
      );
      run.disabled = false;
      await restoreSavedResult();
    } else {
      setHealth(
        'bad',
        data.configuration_error ||
          'UI-only mode. Configure a model bundle and split manifest to enable inference.',
      );
    }
  } catch (error) {
    setHealth('bad', error.message || 'Backend unavailable.');
  }
}

const loadingPanel = $('#loadingPanel');
const loadingStatus = $('#loadingStatus');

function setLoadingStep(activeStep) {
  const steps = ['Preprocess', 'Inference', 'Postprocess'];

  steps.forEach((name, index) => {
    const element = $(`#step${name}`);
    element.classList.toggle('complete', index < activeStep);
    element.classList.toggle('active', index === activeStep);
    $('.step-mark', element).textContent = index < activeStep ? '✓' : String(index + 1);
  });

  loadingStatus.textContent = activeStep === 0
    ? 'Validating input bundle'
    : activeStep === 1
      ? 'Running assigned OOF fold'
      : 'Writing evidence pack';
}

function setText(id, value) {
  const element = $(`#${id}`);
  if (element) element.textContent = value;
}

function formatNumber(value, digits = 3) {
  if (value == null || value === '') return 'Not evaluated';
  return Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : 'Not evaluated';
}


const resultFieldIds = [
  'dice', 'iou', 'hd95', 'nsd', 'referenceVolume', 'predictionVolume',
  'volumeError', 'components', 'voxels', 'errorVolume', 'largestFp', 'largestFn',
  'metadataCase', 'metadataDataset', 'metadataSpacing', 'metadataOrientation',
  'metadataSplit', 'modelCheckpoint', 'modelArchitecture', 'modelTarget',
  'modelDevice', 'runtime', 'sliceValue', 'sliceTotal',
];
function clearResultFields() {
  resultFieldIds.forEach(id => setText(id, 'Not evaluated'));
  setText('segmentation-title', 'No completed scan');
  setText('resultBadge', 'Awaiting inference');
  setText('metricState', 'Not evaluated');
  setText('percentile', 'No reference metrics available.');
  $('.range-markers span:last-child').textContent = '—';
}

async function restoreSavedResult() {
  const job = new URLSearchParams(window.location.search).get('job');
  if (!job) return;
  if (!/^[0-9a-f]{32}$/.test(job)) throw new Error('Invalid saved job ID.');
  const response = await fetch(`/api/jobs/${job}`);
  if (!response.ok) throw new Error('Saved result is unavailable. No inference was started.');
  showServerResult(await response.json());
}

function showServerResult(data) {
  ++sliceRequest;
  clearTimeout(sliceTimer);
  activeVolume = null;
  sliceSlider.disabled = true;
  $('#viewerBase').hidden = true;
  $('#viewerOverlay').hidden = true;
  clearResultFields();
  latestResult = data;
  const metrics = data.metrics || {};
  if (data.viewer) {
    activeVolume = data.viewer;
    sliceSlider.min = 0;
    sliceSlider.max = activeVolume.slice_count - 1;
    sliceSlider.step = 1;
    sliceSlider.value = activeVolume.initial_slice;
    sliceSlider.disabled = false;
    setText('sliceTotal', activeVolume.slice_count);
    $('.range-markers span:last-child').textContent = activeVolume.slice_count;
    setSlice(activeVolume.initial_slice);
  }

  setText('metricState', 'Server result');
  setText('dice', formatNumber(metrics.dice, 4));
  setText(
    'hd95',
    metrics.hd95_mm_display ||
      (metrics.hd95_mm == null ? 'Not evaluated' : `${formatNumber(metrics.hd95_mm, 2)} mm`),
  );
  setText('nsd', 'Not evaluated');
  setText('iou', formatNumber(metrics.iou, 4));
  setText(
    'referenceVolume',
    metrics.reference_foreground_volume_ml == null
      ? 'Not evaluated'
      : `${formatNumber(metrics.reference_foreground_volume_ml, 3)} mL`,
  );
  setText(
    'predictionVolume',
    metrics.prediction_foreground_volume_ml == null
      ? 'Not evaluated'
      : `${formatNumber(metrics.prediction_foreground_volume_ml, 3)} mL`,
  );
  setText('volumeError', 'Not evaluated');
  setText('metadataCase', metrics.case_id || $('#case').value);
  setText('percentile', metrics.reference_available === false ? 'No reference supplied; overlap metrics are not evaluated.' : 'Measured values only; unavailable metrics are not evaluated.');
  setText('segmentation-title', metrics.case_id || 'Uploaded scan');
  setText('resultBadge', 'Completed result');
  setText('voxels', metrics.prediction_foreground_voxels == null ? 'Not evaluated' : Number(metrics.prediction_foreground_voxels).toLocaleString());
  const provenance = data.provenance || {};
  const input = provenance.input || {};
  const backend = provenance.backend || {};
  const spacing = input.voxel_spacing;
  if (spacing?.values) setText('metadataSpacing', `${spacing.values.map(v => Number(v).toFixed(4)).join(' × ')} ${spacing.spatial_unit || 'unknown units'}`);
  if (input.orientation) setText('metadataOrientation', input.orientation.join(''));
  setText('metadataDataset', 'Not independently verified');
  setText('metadataSplit', metrics.prediction_fold != null && /^pancreas_[0-9]{3}$/.test(metrics.case_id || '') ? `Fold ${metrics.prediction_fold} validation (filename check)` : 'Not verified');
  setText('modelCheckpoint', backend.checkpoint_name || 'Not recorded');
  setText('modelArchitecture', backend.trainer || backend.name || 'Not recorded');
  setText('modelTarget', backend.target || 'Not recorded');
  setText('modelDevice', backend.requested_device || 'Not recorded');
  if (backend.model_id) setText('selectedLane', backend.model_id);
  if (backend.model_id) setText('topModel', backend.model_id);
  const seconds = provenance.runtime_seconds?.inference;
  setText('runtime', seconds == null ? 'Not recorded' : `${Number(seconds).toFixed(1)} s (inference)`);
  if (data.provenance && data.job_id) {
    const url = new URL(window.location.href);
    url.searchParams.set('job', data.job_id);
    window.history.replaceState(null, '', url);
  }
  setHealth('ready', 'Inference and evidence generation completed.');

  if (data.overlays && data.overlays.axial) {
    $('#viewerBase').src = `${data.overlays.axial}?v=${Date.now()}`;
    $('#viewerBase').hidden = false;
    $('#viewerBase').alt = `Axial evidence overlay for ${metrics.case_id || 'development case'}`;
    $('#viewerOverlay').hidden = true;
    $('#viewerSubtitle').textContent =
      `${metrics.case_id || 'Development case'} / deterministic evidence overlay`;
  }

  showToast('Evidence pack generated. Metrics and overlays are now linked to the run.');
}

$('#form').addEventListener('submit', async (event) => {
  event.preventDefault();
  run.disabled = true;
  loadingPanel.hidden = false;
  setLoadingStep(0);
  loadingStatus.textContent = 'Processing scan — waiting for the server result.';
  loadingPanel.scrollIntoView({ behavior: 'smooth', block: 'center' });

  try {
    clearResultFields();
    const cleanUrl = new URL(window.location.href);
    cleanUrl.searchParams.delete('job');
    window.history.replaceState(null, '', cleanUrl);
    latestResult = null;
    activeVolume = null;
    ++sliceRequest;
    clearTimeout(sliceTimer);
    sliceSlider.disabled = true;
    $('#viewerBase').hidden = true;
    $('#viewerOverlay').hidden = true;
    $('#viewerSubtitle').textContent = 'Inference in progress.';
    const formData = new FormData(event.currentTarget);
    if (inferenceEndpoint === '/api/infer' && !$('#reference').files.length) {
      formData.delete('reference');
    }
    const response = await fetch(inferenceEndpoint, {
      method: 'POST',
      body: formData,
    });

    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Inference failed.');

    showServerResult(data);
    await new Promise((resolve) => setTimeout(resolve, 240));
    loadingPanel.hidden = true;
  } catch (error) {
    loadingPanel.hidden = true;
    setHealth('bad', error.message || 'Inference failed.');
    showToast(error.message || 'Inference failed.');
  } finally {
    run.disabled = false;
  }
});

// ---------------------------------------------------------------------------
// Case explorer
// ---------------------------------------------------------------------------

$$('#caseTable tbody tr').forEach((row) => {
  row.addEventListener('click', () => {
    if (document.body.dataset.deployment === 'true') return;
    const caseId = row.dataset.case;
    $('#case').value = caseId;
    setText('metadataCase', caseId);
    setView('segmentation');
    showToast(`${caseId} opened in the segmentation workbench.`);
  });
});

$('#caseSearch').addEventListener('input', (event) => {
  const query = event.target.value.toLowerCase().trim();

  $$('#caseTable tbody tr').forEach((row) => {
    row.hidden = query && !row.dataset.case.includes(query);
  });
});

$('#clearFilters').addEventListener('click', () => {
  $('#caseSearch').value = '';
  $$('#caseTable tbody tr').forEach((row) => {
    row.hidden = false;
  });
  showToast('Case filters cleared.');
});

// ---------------------------------------------------------------------------
// Utility actions
// ---------------------------------------------------------------------------

$('#searchButton').addEventListener('click', () => {
  setView('cases');
  setTimeout(() => $('#caseSearch').focus(), 120);
});

$('#helpButton').addEventListener('click', () => {
  showToast('Choose a CT image to run inference, or inspect a saved result using the slice slider and download controls.');
});

$('#exportButton').addEventListener('click', () => {
  if (latestResult?.prediction_url) {
    window.location.assign(latestResult.prediction_url);
  } else {
    showToast('Complete an inference run first.');
  }
});

$('#provenanceExport').addEventListener('click', () => {
  if (latestResult?.provenance_url) {
    window.location.assign(latestResult.provenance_url);
  } else {
    showToast('No provenance download is available yet.');
  }
});

preflight();
