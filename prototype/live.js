/*
 * PanSegAI Week 8 research console interactions.
 * Backend contract: GET /healthz and POST /api/demo.
 * Model selection is a comparison lane until model-specific bundles are connected.
 */

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
// The console runs from the FastAPI server on port 8020. It also supports the
// static port-4173 preview during development by calling that local service.
const API_BASE = window.location.port === '8020' ? '' : 'http://127.0.0.1:8020';
const DEMO_CASE_ID = 'pancreas_004';
let completedRun = null;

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

function setSlice(value) {
  const slice = Number(value);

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
  $('#topModel').textContent = `${label} / Fold 2`;
  showToast(`${label} selected for this research comparison.`);
});

// Keep the execution boundary visible beside the comparison selector.
$('#model').closest('.field').querySelector('.field-help').textContent =
  'Display choice only. This server runs the validated fold-2 model bundle selected at startup.';

// ---------------------------------------------------------------------------
// Backend preflight and inference lifecycle
// ---------------------------------------------------------------------------

const health = $('#health');
const healthText = $('#healthText');
const run = $('#run');

function setHealth(kind, message) {
  health.className = `preflight ${kind}`;
  healthText.textContent = message;
}

async function preflight() {
  try {
    const response = await fetch(API_BASE + '/healthz');
    const data = await response.json();

    if (data.ready) {
      setHealth(
        'ready',
        `Ready. ${data.target_version || 'Configured target'} on ${data.evidence_status || 'development evidence'}.`,
      );
      run.disabled = false;
    } else {
      setHealth(
        'bad',
        data.error || 'The local model bundle is not ready.',
      );
    }
  } catch (error) {
    setHealth('bad', 'Backend unavailable. Start the PanSegAI local server, then refresh this page.');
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
  return Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : 'Not evaluated';
}

function formatMillilitres(value, digits = 2) {
  return Number.isFinite(Number(value)) ? `${Number(value).toFixed(digits)} mL` : 'Not evaluated';
}

function formatSignedPercent(value, digits = 1) {
  return Number.isFinite(Number(value))
    ? `${Number(value) >= 0 ? '+' : ''}${Number(value).toFixed(digits)}%`
    : 'Not evaluated';
}

function showServerResult(data) {
  const metrics = data.metrics || {};
  const perClassDice = metrics.per_class_dice || {};
  const foregroundDice = perClassDice['1'];

  setText('metricState', 'Live result');
  setText('dice', formatNumber(foregroundDice, 4));
  setText('hd95', Number.isFinite(Number(metrics.hd95_mm)) ? `${formatNumber(metrics.hd95_mm, 2)} mm` : 'Undefined');
  setText('precision', formatNumber(metrics.precision, 4));
  setText('iou', formatNumber(metrics.iou, 4));
  setText('referenceVolume', formatMillilitres(metrics.reference_volume_ml));
  setText('predictionVolume', formatMillilitres(metrics.prediction_volume_ml));
  setText(
    'volumeError',
    Number.isFinite(Number(metrics.absolute_volume_error_ml))
      ? `${formatMillilitres(metrics.absolute_volume_error_ml)} (${formatSignedPercent(metrics.relative_volume_error_pct)})`
      : 'Not evaluated',
  );
  setText('components', formatNumber(metrics.predicted_component_count, 0));
  setText('voxels', formatNumber(metrics.predicted_foreground_voxels, 0));
  setText('errorVolume', formatMillilitres(metrics.symmetric_difference_volume_ml));
  setText('largestFp', formatMillilitres(metrics.largest_false_positive_component_ml));
  setText('largestFn', formatMillilitres(metrics.largest_false_negative_component_ml));
  setText('metadataCase', $('#case').value);
  setText('percentile', 'Fresh fold-2 result');
  setHealth('ready', 'Inference and evidence generation completed.');

  if (data.axial) {
    $('#viewerBase').src = `${API_BASE}${data.axial}?v=${Date.now()}`;
    $('#viewerBase').alt = `Fresh axial evidence overlay for ${$('#case').value}`;
    $('#viewerOverlay').hidden = true;
    $('#viewerSubtitle').textContent =
      `${$('#case').value} / fresh model prediction overlay`;
  }

  completedRun = data;

  showToast('Fresh prediction, mask and multi-plane viewer are ready.');
}

$('#form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if ($('#case').value !== DEMO_CASE_ID) {
    setHealth('bad', `This guarded live demo accepts ${DEMO_CASE_ID} only. Choose that exact CT and matching label.`);
    return;
  }
  run.disabled = true;
  loadingPanel.hidden = false;
  setLoadingStep(0);
  loadingPanel.scrollIntoView({ behavior: 'smooth', block: 'center' });

  try {
    const response = await fetch(API_BASE + '/api/infer', {
      method: 'POST',
      body: new FormData(event.currentTarget),
    });

    setLoadingStep(1);
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Inference failed.');

    setLoadingStep(2);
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
  showToast('Use the slice profile to jump to disagreement review slices. Metrics remain tied to the current protocol.');
});

$('#exportButton').addEventListener('click', () => {
  if (!completedRun) {
    showToast('Run inference first. The mask and viewer are created only after a successful run.');
    return;
  }
  window.open(`${API_BASE}${completedRun.viewer}`, '_blank', 'noopener');
});

$('#provenanceExport').addEventListener('click', () => {
  showToast('Provenance export is available from the connected evidence endpoint.');
});

preflight();
