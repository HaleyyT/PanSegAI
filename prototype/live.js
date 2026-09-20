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

    if (data.inference_ready) {
      setHealth(
        'ready',
        `Ready. Run ${data.run_id || 'configured'} with ${data.target_version || 'locked target'}.`,
      );
      run.disabled = false;
    } else {
      setHealth(
        'bad',
        data.configuration_error ||
          'UI-only mode. Configure a model bundle and split manifest to enable inference.',
      );
    }
  } catch (error) {
    setHealth('bad', 'Backend unavailable. Start the PanSegAI local server to run inference.');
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

function showServerResult(data) {
  const metrics = data.metrics || {};

  setText('metricState', 'Server result');
  setText('dice', formatNumber(metrics.dice, 4));
  setText(
    'hd95',
    metrics.hd95_mm_display ||
      (metrics.hd95_mm == null ? 'Not evaluated' : `${formatNumber(metrics.hd95_mm, 2)} mm`),
  );
  setText('nsd', 'Not evaluated');
  setText('iou', 'Not evaluated');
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
  setText('volumeError', 'Calculated in evidence pack');
  setText('metadataCase', metrics.case_id || $('#case').value);
  setText('percentile', 'Server result');
  setHealth('ready', 'Inference and evidence generation completed.');

  if (data.overlays && data.overlays.axial) {
    $('#viewerBase').src = `${data.overlays.axial}?v=${Date.now()}`;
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
  loadingPanel.scrollIntoView({ behavior: 'smooth', block: 'center' });

  try {
    const response = await fetch('/api/demo', {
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
  showToast('Export becomes available after a completed inference run.');
});

$('#provenanceExport').addEventListener('click', () => {
  showToast('Provenance export is available from the connected evidence endpoint.');
});

preflight();
