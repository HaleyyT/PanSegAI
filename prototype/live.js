/*
 * PanSegAI Week 8 research console interactions.
 * Backend contract: GET /healthz and POST /api/infer.
 * One verified standard nnU-Net fold; saved results are explicitly labelled.
 */

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
// The console runs from the FastAPI server on port 8020. It also supports the
// static port-4173 preview during development by calling that local service.
const API_ORIGIN = window.location.port === '4173' ? 'http://127.0.0.1:8020' : '';
let API_BASE = API_ORIGIN;
let completedRun = null;
let serverReady = false;
let busy = false;
let activeRunToken = null;
let cancelRequested = false;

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

let currentStep = 'upload';
function updateFlowNavigation() {
  const hasImage = Boolean($('#image').files?.length);
  $('#nextConfigure').disabled = busy || !hasImage;
  setText('uploadSelection', hasImage ? 'Scan selected · ready to configure' : 'Choose a scan to continue');
  $$('[data-step]').forEach(button => {
    const step = button.dataset.step;
    button.disabled = busy ? step !== 'run' : step === 'run' || (step === 'configure' && !hasImage) || (step === 'review' && !completedRun);
    if (step === currentStep) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  });
}
function goToStep(step, internal = false) {
  if (busy && !internal && step !== 'run') return;
  if (step === 'configure' && !$('#image').files?.length) step = 'upload';
  if (step === 'review' && !completedRun) return;
  if (step === 'run' && !busy) return;
  currentStep = step;
  document.documentElement.dataset.currentStep = step;
  $$('[data-panel]').forEach(panel => panel.hidden = panel.dataset.panel !== step);
  setText('selectedFileSummary', ($('#image').files?.[0]?.name || 'No scan chosen') + ($('#reference').files?.length ? ' · reference included' : ' · no reference; prediction measurements only'));
  updateFlowNavigation();
  const heading = $('[data-panel="' + step + '"] h1');
  if (heading) { heading.setAttribute('tabindex', '-1'); heading.focus({preventScroll: true}); }
  window.scrollTo({top: 0, behavior: 'instant'});
}
$$('[data-step]').forEach(button => button.addEventListener('click', () => goToStep(button.dataset.step)));
$('#nextConfigure').addEventListener('click', () => goToStep('configure'));
$('#backUpload').addEventListener('click', () => goToStep('upload'));
$('#focusRunButton').addEventListener('click', () => {
  if (busy) return;
  clearResult();
  $('#image').value = ''; $('#reference').value = '';
  updateFileControl($('#image'), '#imageName', '#imageControl');
  updateFileControl($('#reference'), '#referenceName', '#referenceControl');
  $('#case').value = 'scan';
  $('#uploadMode').value = 'general';
  setText('caseHelp', 'A display label, not proof of dataset membership or unseen status.');
  goToStep('upload');
});
$('.brand-mark').addEventListener('click', event => { event.preventDefault(); goToStep('upload'); });

// ---------------------------------------------------------------------------
// Slice profile and viewer controls
// ---------------------------------------------------------------------------

const profile = $('#profile');
const sliceSlider = $('#sliceSlider');
let sliceStack = null;
let sliceRequest = 0;
let displayedSlice = 1;
sliceSlider.disabled = true;
profile.replaceChildren();
$('#sliceValue').textContent = '—';
$('#sliceTotal').textContent = '—';
$$('.range-markers span').filter((_, index) => index !== 1).forEach(el => el.textContent = '—');
$('#viewerSubtitle').textContent = 'No scan loaded · run inference or restore a saved result';

function loadSliceImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('Could not load slice. Try again.'));
    image.src = url;
  });
}

async function setSlice(value) {
  if (!sliceStack) return;
  const slice = Math.max(1, Math.min(sliceStack.count, Number(value)));
  const token = ++sliceRequest;
  const prefix = `${API_BASE}${sliceStack.base_url}/${String(slice - 1).padStart(4, '0')}`;
  try {
    const layers = await Promise.all([
      loadSliceImage(`${prefix}_ct.png`),
      loadSliceImage(`${prefix}_prediction.png`),
      sliceStack.reference_present ? loadSliceImage(`${prefix}_reference.png`) : Promise.resolve(null),
    ]);
    if (token !== sliceRequest) return;
    $('#viewerBase').src = layers[0].src;
    $('#viewerBase').hidden = false;
    $('#viewerOverlay').src = layers[1].src;
    if (layers[2]) $('#viewerReference').src = layers[2].src;
    displayedSlice = slice;
    sliceSlider.value = slice;
    $('#sliceValue').textContent = slice;
    $('#viewerSubtitle').textContent = `${sliceStack.case_id} · axial slice ${slice} of ${sliceStack.count}`;
    $('#viewerBase').alt = `${sliceStack.case_id}, axial ${sliceStack.modality === 'MRI_T2' ? 'MRI T2' : 'CT'} slice ${slice}`;
    $('#previousSlice').disabled = slice === 1;
    $('#nextSlice').disabled = slice === sliceStack.count;
    $$('.profile-bar').forEach(bar => bar.classList.toggle('selected', Number(bar.dataset.slice) === slice));
    updateLayers();
  } catch (error) {
    if (token !== sliceRequest) return;
    sliceSlider.value = displayedSlice;
    showToast(error.message);
  }
}

function updateLayers() {
  $('#viewerOverlay').hidden = !sliceStack || !$('#showPrediction').checked;
  $('#viewerReference').hidden = !sliceStack?.reference_present || !$('#showReference').checked;
  $('#imageFrame').style.setProperty('--mask-opacity', Number($('#maskOpacity').value) / 100);
  $('#overlayState').textContent = `${$('#maskOpacity').value}% opacity`;
}

function mountSliceStack(stack, caseId) {
  sliceStack = {...stack, case_id: caseId};
  setText('displayWindow', stack.modality === 'MRI_T2' ? 'MRI · 1–99% INTENSITY' : 'WINDOW 40 / 400 HU');
  sliceRequest++;
  sliceSlider.max = stack.count;
  sliceSlider.disabled = false;
  $('#sliceTotal').textContent = stack.count;
  setText('scanSpacing', stack.spacing_mm.map(x => x.toFixed(2)).join(' × ') + ' mm');
  $('#sliceInsight').hidden = true;
  const markers = $$('.range-markers span');
  markers[0].textContent = '1';
  markers[markers.length - 1].textContent = stack.count;
  $('#imageFrame').style.aspectRatio = String(stack.display_aspect);
  $('#showPrediction').disabled = false;
  $('#showReference').disabled = !stack.reference_present;
  $('#maskOpacity').disabled = false;
  const referenceLegend = $$('.legend-row', $('#viewerLegend'))[1];
  if (referenceLegend) referenceLegend.hidden = !stack.reference_present;
  profile.replaceChildren();
  const maximum = Math.max(1, ...stack.prediction_voxels_by_slice);
  stack.prediction_voxels_by_slice.forEach((area, index) => {
    const bar = document.createElement('button');
    bar.type = 'button';
    bar.className = 'profile-bar';
    bar.dataset.slice = index + 1;
    bar.style.height = `${Math.max(3, area / maximum * 100)}%`;
    bar.title = `Slice ${index + 1}: ${area} predicted voxels`;
    bar.setAttribute('aria-label', bar.title);
    bar.addEventListener('click', () => setSlice(index + 1));
    profile.appendChild(bar);
  });
  setSlice(stack.initial_index + 1);
}

sliceSlider.addEventListener('input', event => setSlice(event.target.value));
$('#previousSlice').addEventListener('click', () => setSlice(displayedSlice - 1));
$('#nextSlice').addEventListener('click', () => setSlice(displayedSlice + 1));
['showPrediction', 'showReference', 'maskOpacity'].forEach(id => {
  $(`#${id}`).addEventListener('input', updateLayers);
});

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

    if (action === 'measure') showToast('Distance measurement is not implemented.');

    if (action === 'reset') {
      imageFrame.classList.remove('zoomed', 'measure');
      viewerStage.classList.remove('crosshair');
      $$('.viewer-tool').forEach((tool) => tool.classList.remove('active'));
      if (sliceStack) setSlice(sliceStack.initial_index + 1);
      showToast('Viewer reset to the default slice view.');
    }

    if (action === 'window') {
      showToast(sliceStack?.modality === 'MRI_T2' ? 'MRI display uses the volume’s nonzero 1st–99th intensity percentiles. This affects display only.' : 'CT display uses a fixed window: level 40 HU, width 400 HU.');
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

  if (input.files?.length && !/\.nii(\.gz)?$/i.test(name)) {
    input.value = '';
    $(nameSelector).textContent = 'Unsupported file — choose .nii or .nii.gz';
    $(controlSelector).classList.remove('has-file');
    updateFlowNavigation();
    showToast('Choose a NIfTI file ending in .nii or .nii.gz.');
    return;
  }
  $(nameSelector).textContent = name;
  $(controlSelector).classList.toggle('has-file', Boolean(input.files && input.files.length));
  updateFlowNavigation();
}

$('#image').addEventListener('change', () => {
  updateFileControl($('#image'), '#imageName', '#imageControl');
});

$('#reference').addEventListener('change', () => {
  updateFileControl($('#reference'), '#referenceName', '#referenceControl');
});

let modelCatalog = [];
let modelRequest = 0;
let runtimeDevices = null;
let serverModalityInitialized = false;

function modelIdentityText(selected) {
  const binding = selected?.binding;
  if (!binding) return selected?.name || 'Model unavailable';
  if (selected.id === 'totalsegmentator') {
    const hashes = Object.entries(binding.checkpoint_hashes || {}).map(([name, hash]) => name + ': ' + hash).join(' · ');
    return `${selected.name} 2.18.0 · task ${binding.task || 'upstream'} · CPU · upstream components fold 0 · ${hashes} · training overlap unknown`;
  }
  return `${(selected.modality || $('#modality').value) === 'MRI_T2' ? 'MRI T2' : 'CT'} · fold ${binding.fold ?? 'not recorded'} · ${selected.name} · ${binding.trainer || 'trainer not recorded'} · ${binding.planned_training_epochs ?? 'not recorded'} epochs · single checkpoint · SHA-256 ${binding.checkpoint_final_sha256 || 'not recorded'}`;
}

function updateModelSelection() {
  const selected = modelCatalog.find(item => item.id === $('#model').value);
  serverReady = Boolean(selected?.available);
  setText('modelHeading', selected?.name || 'Choose a model');
  setText('modelHelp', selected?.reason || 'No model is configured for this modality.');
  const epochs = selected?.binding?.planned_training_epochs;
  const isTotal = selected?.id === 'totalsegmentator';
  const isMri = $('#modality').value === 'MRI_T2';
  const reviewOnly = Boolean(selected?.review_only);
  const researchRelease = Boolean(selected?.research_release);
  const frozenRecipe = Boolean(selected?.frozen_recipe);
  const packagedComparator = Boolean(selected?.packaged_comparator);
  const cpuCudaOnly = isTotal || isMri || frozenRecipe;
  const strategy = $('#inferenceStrategy');
  if (strategy) {
    strategy.closest('.field').hidden = !selected?.strategies?.includes('ensemble');
    strategy.disabled = busy || !serverReady || !researchRelease || isTotal;
    if (!researchRelease || isTotal) strategy.value = 'single';
    if (frozenRecipe) { strategy.value = 'single'; strategy.disabled = true; }
  }
  setText('modelBinding', selected?.binding ? `${isMri ? 'MRI T2' : 'CT'} · fold ${selected.binding.fold ?? 2}${epochs ? ' · ' + epochs + ' epochs' : ''} · ${reviewOnly ? 'development review' : 'frozen checkpoint'}` : 'Awaiting deployment');
  setText('uploadModelScope', isMri ? (isTotal ? `MRI T2 / PRETRAINED COMPARATOR / ${researchRelease ? 'RESEARCH' : 'DEVELOPMENT REVIEW'}` : `MRI T2 / ${researchRelease ? 'RESEARCH INFERENCE' : 'DEVELOPMENT REVIEW'} / FOLD ${selected?.binding?.fold ?? 'PENDING'}`) : 'PANCREAS INTELLIGENCE / CT');
  $('#uploadMode').querySelector('option[value="general"]').textContent = isMri ? (researchRelease ? 'General MRI T2 upload' : 'General MRI upload · pending') : 'General CT upload';
  $('#uploadMode').querySelector('option[value="verified"]').textContent = isMri ? 'Verified held-out development review' : 'Verified held-out evaluation';
  setText('imageLabel', isMri ? 'Open your MRI T2 volume' : 'Open your CT volume');
  setText('imageHelp', isMri && researchRelease ? '3D T2 NIfTI only. Confirm that your scan is T2-weighted. Other sequences, DICOM and 4D images are unsupported.' : isMri ? '3D T2 NIfTI only. This development-review server accepts verified derived scans, not general MRI uploads. DICOM, other MRI sequences and 4D scans are unsupported.' : 'Choose .nii or .nii.gz. 3D CT in Hounsfield units only; DICOM, MRI and 4D scans are unsupported.');
  setText('referenceHelp', isMri ? 'Optional matching binary reference: 0 background, 1 pancreas. No CT label-2 merging. Prediction measurements appear without a reference; comparison scores show Not evaluated.' : 'Same scan and geometry. Labels 0/1/2 or binary whole pancreas. Without a reference, prediction measurements still appear; comparison scores show Not evaluated.');
  setText('uploadIntro', isMri ? 'Your MRI T2. A new perspective.' : 'Your CT. A new perspective.');
  if (runtimeDevices) {
    const prior = $('#device').value;
    configureDevices({...runtimeDevices, device: prior, ready: serverReady,
      devices: runtimeDevices.devices.filter(item => !cpuCudaOnly || item.value !== 'mps').map(item => cpuCudaOnly && item.value === 'auto' ? {
        ...item, label:'Automatic · CUDA or CPU',
        available: runtimeDevices.devices.some(device => ['cuda', 'cpu'].includes(device.value) && device.available),
        resolved: runtimeDevices.devices.find(device => device.value === 'cuda' && device.available) ? 'cuda' : 'cpu',
      } : item)});
  }
  $('#tta').closest('.field').hidden = isTotal;
  document.querySelector('.tradeoff-comparison').hidden = isTotal || isMri;
  document.querySelector('.comparison-note').hidden = isTotal || isMri;
  $('#totalsegSettings').hidden = !isTotal || isMri || packagedComparator;
  if (isTotal && (isMri || packagedComparator)) $('#totalsegFast').value = 'false';
  $('#totalsegFast').disabled = !serverReady || busy || !isTotal || packagedComparator;
  $('#uploadMode').querySelector('option[value="verified"]').disabled = isTotal && !isMri;
  $('#uploadMode').querySelector('option[value="general"]').disabled = reviewOnly;
  if (reviewOnly) { $('#uploadMode').value = 'verified'; setText('caseHelp', isTotal ? 'Enter an allowlisted MRI development case ID. Upstream pretraining exposure is unknown; general MRI uploads remain pending.' : 'Enter the verified MRI development case ID held out by this configured fold. General MRI uploads remain pending.'); }
  if ((isTotal && !isMri) || researchRelease) { $('#uploadMode').value = 'general'; setText('caseHelp', 'Choose a scan name. Training exposure of an unfamiliar upload is unverified.'); }
  if (isTotal) setText('modelBinding', `${isMri ? 'MRI T2 · full scan' : 'CT'} · upstream pretrained · training overlap unknown`);
  $('#tta').disabled = !serverReady || busy || isTotal || frozenRecipe;
  if (frozenRecipe) {
    $('#tta').value = 'true';
    $('#uploadMode').value = 'general';
    $('#uploadMode').querySelector('option[value="verified"]').disabled = true;
    setText('modelBinding', `${isMri ? 'MRI T2' : 'CT'} · fold ${selected.binding.fold} · ${epochs} epochs · frozen checkpoint`);
    setText('ttaHelp', 'TTA is enabled in this frozen model recipe.');
    setText('caseHelp', 'Choose a scan name. Training exposure of an unfamiliar upload is unverified.');
  }
  if (packagedComparator) {
    for (const option of $('#device').options) option.disabled = option.value !== 'cpu';
    $('#device').value = 'cpu';
  }
  if (selected?.binding) setText('modelBinding', modelIdentityText(selected));
  $('#device').disabled = !serverReady || busy;
  run.disabled = !serverReady || busy;
  if (!busy) setHealth(serverReady ? 'ready' : 'bad', selected?.reason || 'Model unavailable.');
}

function configureModels(data) {
  if (['single', 'ensemble'].includes(data.default_strategy) && $('#inferenceStrategy')) $('#inferenceStrategy').value = data.default_strategy;
  modelCatalog = data.models || [];
  const select = $('#model');
  const previous = select.value;
  select.replaceChildren();
  for (const item of modelCatalog) {
    const option = document.createElement('option');
    option.value = item.id;
    option.textContent = item.name + (item.stage === 'experimental' ? ' · experimental' : '') + (item.available ? '' : ' · pending');
    // Pending entries can be inspected, but the server refuses execution.
    select.appendChild(option);
  }
  select.value = modelCatalog.some(item => item.id === previous) ? previous : data.default_model;
  select.disabled = busy || modelCatalog.length === 0;
  setText('modalityHelp', data.modality === 'MRI_T2' ? (modelCatalog.some(item => item.review_only) ? 'MRI T2 development review only; final deployment selection is pending.' : modelCatalog.some(item => item.research_release) ? 'MRI T2 research inference. General upload identity and training exposure are unverified.' : 'MRI T2 integration is pending. The CT model will not be used for MRI.') : 'CT adapter configured for whole-pancreas segmentation.');
  updateModelSelection();
}

$('#model').addEventListener('change', updateModelSelection);
$('#modality').addEventListener('change', preflight);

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

function configureDevices(data) {
  const select = $('#device');
  const help = select.closest('.field').querySelector('.field-help');
  if (!Array.isArray(data.devices)) {
    select.disabled = true;
    help.textContent = 'Device selection unavailable on this server (or saved-result preview).';
    return;
  }
  select.replaceChildren();
  for (const item of data.devices) {
    const option = document.createElement('option');
    option.value = item.value;
    option.textContent = item.label + (item.available ? '' : ' — unavailable');
    option.disabled = !item.available;
    option.title = item.reason || '';
    select.appendChild(option);
  }
  const available = data.devices.filter(item => item.available);
  select.value = available.some(item => item.value === data.device) ? data.device : (available[0]?.value || 'cpu');
  select.disabled = !data.ready || !available.length;
  function describe() {
    const selected = data.devices.find(item => item.value === select.value);
    help.textContent = `Runs on the server. ${selected?.resolved ? 'Selected runtime: ' + selected.resolved + '.' : ''}${selected?.resolved === 'cpu' ? ' CPU runs may take substantially longer.' : ''}`;
  }
  select.onchange = describe;
  describe();
}

function apiBaseForModality(origin, routes, modality) {
  if (!routes) return origin;
  const expected = {CT:'/ct', MRI_T2:'/mri'}[modality];
  if (!expected || routes[modality] !== expected) throw new Error('No supported route configured for this modality.');
  return origin + expected;
}

async function preflight() {
  const request = ++modelRequest;
  serverReady = false;
  run.disabled = true;
  $('#model').disabled = true;
  try {
    const response = await fetch(API_ORIGIN + '/healthz');
    if (!response.ok) throw new Error('Backend health unavailable.');
    const rootHealth = await response.json();
    if (request !== modelRequest || busy) return;
    if (!serverModalityInitialized) { $('#modality').value = rootHealth.default_modality || 'CT'; serverModalityInitialized = true; }
    const nextBase = apiBaseForModality(API_ORIGIN, rootHealth.modality_routes, $('#modality').value);
    if (API_BASE !== nextBase) { clearResult(); API_BASE = nextBase; await refreshSavedResults(); }
    const data = rootHealth.modality_routes ? await (await fetch(API_BASE + '/healthz')).json() : rootHealth;
    const modelsResponse = await fetch(API_BASE + '/api/models?modality=' + encodeURIComponent($('#modality').value));
    if (!modelsResponse.ok) throw new Error('Model registry unavailable.');
    const models = await modelsResponse.json();
    if (request !== modelRequest || busy) return;
    runtimeDevices = data;
    configureDevices(data);
    $('#tta').value = data.test_time_augmentation_enabled === false ? 'false' : 'true';
    $('#tta').disabled = !data.ready || busy;
    describeTta();
    configureModels(models);
    run.disabled = !serverReady || busy;

    if (serverReady) {
      setHealth(
        'ready',
        modelCatalog.find(item => item.id === $('#model').value)?.reason || 'Model ready.',
      );
      run.disabled = busy;
    } else {
      setHealth(
        'bad',
        modelCatalog.find(item => item.id === $('#model').value)?.reason || data.error || 'The local model bundle is not ready.',
      );
    }
  } catch (error) {
    if (request !== modelRequest) return;
    serverReady = false;
    run.disabled = true;
    setHealth('bad', 'Backend unavailable. Start the PanSegAI local server, then refresh this page.');
  }
}

const loadingPanel = $('#loadingPanel');
const loadingStatus = $('#loadingStatus');

function setText(id, value) {
  const element = $(`#${id}`);
  if (element) element.textContent = value;
}

function formatNumber(value, digits = 3) {
  return value != null && Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : 'Not evaluated';
}

function formatMillilitres(value, digits = 2) {
  return value != null && Number.isFinite(Number(value)) ? `${Number(value).toFixed(digits)} mL` : 'Not evaluated';
}

function formatSignedPercent(value, digits = 1) {
  return value != null && Number.isFinite(Number(value))
    ? `${Number(value) >= 0 ? '+' : ''}${Number(value).toFixed(digits)}%`
    : 'Not evaluated';
}

function showServerResult(data) {
  const metrics = data.metrics || {};
  const foregroundDice = metrics.dice;
  const hasReference = data.reference_present ?? metrics.dice != null;
  const saved = data.result_kind !== "fresh";
  const backend = data.provenance?.backend || {};
  const context = data.upload_context || data.provenance?.upload_context || {};
  const exposure = {HELD_OUT_BY_ALL_CONFIGURED_FOLDS: 'Not used in any recorded training/validation fold', HELD_OUT_BY_CONFIGURED_FOLD: `Held out by fold ${context.fold ?? backend.fold ?? 'not recorded'}`, HELD_OUT_BY_FOLD_2: 'Held out by fold 2', SEEN_BY_FOLD_2: 'Seen in fold-2 training', HELD_OUT_BY_FOLD_0: 'Held out by fold 0', TWO_MEMBERS_TRAINED_ON_CASE: 'Two ensemble members trained on this case · not held-out evaluation', UNVERIFIED_TRAINING_EXPOSURE: 'Unknown — unseen status not verified', UNKNOWN_PRETRAINING_EXPOSURE: 'Unknown pretraining overlap', UNKNOWN: 'Unknown — unseen status not verified'}[context.training_exposure] || 'Not recorded';
  for (const id of ['topExposure', 'metadataExposure']) setText(id, exposure);
  for (const id of ['topDataset', 'metadataDataset']) setText(id, context.dataset || 'Not recorded');

  setText('metricState', saved ? 'Saved result' : 'Fresh inference');
  setText('resultBadge', saved ? 'SAVED RESULT · NO NEW INFERENCE' : 'FRESH INFERENCE COMPLETE');
  const checkpointText = backend.members?.length ? backend.members.map(member => `Fold ${member.fold}: ${member.checkpoint_sha256}`).join('\n') : backend.checkpoint_sha256 || backend.checkpoint || 'Not recorded';
  setText('runCheckpoint', checkpointText);
  setText('runDevice', data.device || 'Not recorded');
  const ttaLabel = backend.name === 'totalsegmentator' ? (backend.settings?.task === 'total_mr' ? 'Standard resolution · full MRI scan' : backend.settings?.fast ? 'Fast · coarser resolution' : 'Standard resolution') : backend.test_time_augmentation_enabled === true ? 'On · full augmentation' : backend.test_time_augmentation_enabled === false ? 'Off · faster inference' : 'Not recorded';
  setText('runTta', ttaLabel);
  setText('runtime', data.runtime_seconds != null ? formatNumber(data.runtime_seconds, 1) + ' s (total)' : 'Not recorded');
  const selection = data.provenance?.model_selection;
  const recordedName = selection?.name || 'Standard nnU-Net';
  const isEnsemble = selection?.inference_strategy === 'ensemble' || backend.inference_strategy === 'ensemble';
  const recordedFold = selection?.id === 'totalsegmentator' || isEnsemble ? null : selection?.fold ?? backend.fold ?? 2;
  setText('selectedLane', isEnsemble ? `${recordedName} · ensemble folds ${(selection?.folds || [0,1,2]).join(', ')}` : recordedFold === null ? `${recordedName} · upstream pretrained` : `${recordedName} · fold ${recordedFold}`);
  setText('topModel', isEnsemble ? `${recordedName} / Three-fold ensemble` : recordedFold === null ? recordedName : `${recordedName} / Fold ${recordedFold}`);
  setText('segmentation-title', data.case_id);
  for (const [id, url] of [['maskDownload', data.mask], ['metadataDownload', data.metadata], ['surface3dLink', data.surface3d], ['surfaceMeshLink', data.surface_mesh]]) {
    const link = $('#' + id); link.hidden = !url; if (url) link.href = API_BASE + url;
  }
  $('#exportButton').disabled = !data.viewer;
  setText('dice', formatNumber(foregroundDice, 4));
  setText('headlineLabel', hasReference ? 'Overlap with reference' : 'Predicted volume');
  setText('headlineMetric', hasReference ? formatNumber(foregroundDice, 4) : formatMillilitres(metrics.prediction_volume_ml));
  setText('headlineMetricUnit', hasReference ? 'Dice' : 'mask volume');
  $('#diceComparisonRow').hidden = hasReference;
  setText('hd95', metrics.hd95_mm != null && Number.isFinite(Number(metrics.hd95_mm)) ? `${formatNumber(metrics.hd95_mm, 2)} mm` : (hasReference ? 'Undefined' : 'Not evaluated'));
  setText('precision', formatNumber(metrics.precision, 4));
  setText('iou', formatNumber(metrics.iou, 4));
  setText('referenceVolume', formatMillilitres(metrics.reference_volume_ml));
  setText('predictionVolume', formatMillilitres(metrics.prediction_volume_ml));
  setText(
    'volumeError',
    metrics.absolute_volume_error_ml != null && Number.isFinite(Number(metrics.absolute_volume_error_ml))
      ? `${formatMillilitres(metrics.absolute_volume_error_ml)} (${formatSignedPercent(metrics.relative_volume_error_pct)})`
      : 'Not evaluated',
  );
  setText('components', formatNumber(metrics.predicted_component_count, 0));
  setText('voxels', formatNumber(metrics.predicted_foreground_voxels, 0));
  setText('errorVolume', formatMillilitres(metrics.symmetric_difference_volume_ml));
  setText('largestFp', formatMillilitres(metrics.largest_false_positive_component_ml));
  setText('largestFn', formatMillilitres(metrics.largest_false_negative_component_ml));
  setText('metadataCase', data.case_id);
  setText('percentile', (saved ? 'Restored saved result. ' : 'Fresh inference result. ') + (hasReference ? (selection?.modality === 'MRI_T2' ? 'Whole-volume source-pancreas reference metrics.' : 'Whole-volume pancreas metrics.') : 'No reference supplied. Prediction measurements are available; comparison metrics are not evaluated.'));
  setText('percentile', $('#percentile').textContent + ' ' + exposure + '. Inference setting: ' + ttaLabel + (context.mode === 'general' && hasReference ? '. Reference supplied by user; identity unverified.' : '.'));
  setHealth('ready', saved ? 'Saved result restored. No new inference performed.' : `Inference and evidence generation completed${data.device ? ' on ' + data.device : ''}.`);

  if (data.slice_stack) {
    mountSliceStack(data.slice_stack, data.case_id || $('#case').value);
  } else {
    sliceStack = null;
    sliceRequest++;
    sliceSlider.disabled = true;
    $('#previousSlice').disabled = true;
    $('#nextSlice').disabled = true;
    $('#viewerBase').src = `${API_BASE}${data.axial}`;
    updateLayers();
    $('#viewerSubtitle').textContent = 'Static evidence report · slice navigation unavailable';
  }

  completedRun = data;
  globalThis.PanSegAISurface?.setResult(data.surface_url ? {
    url: API_BASE + data.surface_url,
    downloadUrl: data.surface_download_url ? API_BASE + data.surface_download_url : null,
  } : null);
  goToStep('review', true);

  showToast(saved ? 'Saved result restored.' : 'Fresh prediction, mask and evidence are ready.');
}

function clearResult() {
  for (const id of ['surface3dLink', 'surfaceMeshLink']) $('#' + id).hidden = true;
  completedRun = null;
  globalThis.PanSegAISurface?.setResult(null);
  sliceStack = null;
  sliceRequest++;
  profile.replaceChildren();
  for (const id of ['viewerBase', 'viewerOverlay', 'viewerReference', 'maskDownload', 'metadataDownload']) $('#' + id).hidden = true;
  for (const id of ['sliceSlider', 'previousSlice', 'nextSlice', 'showPrediction', 'showReference', 'maskOpacity', 'exportButton']) $('#' + id).disabled = true;
  for (const id of ['dice','hd95','precision','iou','referenceVolume','predictionVolume','volumeError','components','voxels','errorVolume','largestFp','largestFn','runtime','metadataCase','scanSpacing','runCheckpoint','runDevice','runTta','headlineMetric']) setText(id, 'Not evaluated');
  setText('sliceValue', '—'); setText('sliceTotal', '—');
  $$('.range-markers span').filter((_, index) => index !== 1).forEach(el => el.textContent = '—');
  setText('metricState', 'No result'); setText('resultBadge', 'NO RESULT LOADED');
  for (const id of ['topExposure', 'metadataExposure', 'topDataset', 'metadataDataset']) setText(id, 'Not established');
  setText('segmentation-title', 'Pancreas segmentation');
  setText('percentile', 'Upload a scan or restore a saved result.');
  setText('viewerSubtitle', 'No scan loaded');
}

async function refreshSavedResults() {
  try {
    const response = await fetch(API_BASE + '/api/results');
    if (!response.ok) return;
    const results = await response.json();
    const select = $('#savedResult'); select.replaceChildren();
    for (const item of results) {
      const option = document.createElement('option'); option.value = item.url; option.textContent = item.label; select.appendChild(option);
    }
    if (!results.length) { const option = document.createElement('option'); option.value = ''; option.textContent = 'No saved results available'; select.appendChild(option); }
    $('#restoreResult').disabled = busy || !results.length;
  } catch (_) { $('#restoreResult').disabled = true; }
}

$('#restoreResult').addEventListener('click', async () => {
  if (busy || !$('#savedResult').value) return;
  try {
    const response = await fetch(API_BASE + $('#savedResult').value);
    if (!response.ok) throw new Error('Saved result could not be loaded.');
    const data = await response.json();
    clearResult(); showServerResult({...data, result_kind: 'saved'});
  } catch (error) { setHealth('bad', error.message); }
});

$('#form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (busy || !serverReady) return;
  if (!$('#image').files?.length) { goToStep('upload'); $('#image').reportValidity(); return; }
  if (!$('#case').checkValidity()) { goToStep('configure'); $('#case').reportValidity(); return; }
  const formData = new FormData(event.currentTarget);
  activeRunToken = crypto.randomUUID();
  formData.set('run_token', activeRunToken);
  formData.set('inference_strategy', $('#inferenceStrategy')?.value || 'single');
  cancelRequested = false;
  $('#cancelRun').disabled = true;
  $('#cancelRun').textContent = 'Waiting for upload…';
  setText('cancelStatus', 'Cancellation becomes available when the server receives the upload.');
  clearResult(); busy = true; run.disabled = true;
  if ($('#inferenceStrategy')) $('#inferenceStrategy').disabled = true;
  for (const id of ['image', 'reference', 'device', 'restoreResult', 'case', 'uploadMode', 'tta', 'model', 'modality', 'totalsegFast']) $('#' + id).disabled = true;
  loadingPanel.hidden = false;
  setText('runningSummary', modelIdentityText(modelCatalog.find(item => item.id === $('#model').value)) + ' · ' + $('#case').value + ' · ' + ($('#model').value === 'totalsegmentator' ? ($('#totalsegFast').value === 'true' ? 'Fast resolution' : 'Standard resolution') : ($('#tta').value === 'true' ? 'Full augmentation' : 'Faster inference')) + ' · ' + $('#device').selectedOptions[0].textContent);
  goToStep('run', true);
  setText('resultBadge', 'INFERENCE RUNNING');
  setHealth('ready', 'Request submitted. Inference can take many minutes; keep this tab open.');
  const started = Date.now();
  const reportWait = () => { loadingStatus.textContent = 'Waiting for server · ' + Math.floor((Date.now() - started) / 1000) + ' s elapsed. Stage progress is not available.'; };
  reportWait(); const timer = setInterval(reportWait, 1000);
  let checkingStatus = false;
  const cancellationPoll = setInterval(async () => {
    if (checkingStatus || !activeRunToken) return;
    checkingStatus = true;
    const token = activeRunToken;
    try {
      const response = await fetch(API_BASE + '/api/infer/' + token + '/status');
      const data = await response.json();
      if (!busy || token !== activeRunToken || cancelRequested) return;
      $('#cancelRun').disabled = !data.active;
      if (data.active) { $('#cancelRun').textContent = 'Cancel inference'; setText('cancelStatus', 'Stop this run to change settings or choose another scan.'); }
    } catch (_) { /* The original request remains authoritative. */ }
    finally { checkingStatus = false; }
  }, 1000);
  try {
    const response = await fetch(API_BASE + '/api/infer', {method: 'POST', body: formData});
    const data = await response.json();
    if (response.status === 499) {
      setText('resultBadge', 'CANCELLED · NO RESULT');
      setHealth('ready', data.detail);
      showToast('Inference stopped. Change settings or go back to choose a new scan.');
      return;
    }
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Inference failed.');
    showServerResult(data);
  } catch (error) {
    setText('resultBadge', 'REQUEST FAILED · NO RESULT');
    setHealth('bad', (error.message || 'Inference failed.') + (error instanceof TypeError ? ' A lost connection does not cancel server work. Check server logs before retrying.' : ''));
    showToast(error.message || 'Inference failed.');
  } finally {
    clearInterval(timer); clearInterval(cancellationPoll); activeRunToken = null; busy = false; loadingPanel.hidden = true;
    $('#image').disabled = false; $('#reference').disabled = false;
    $('#case').disabled = false; $('#uploadMode').disabled = false;
    $('#modality').disabled = false; $('#model').disabled = false;
    updateModelSelection();
    $('#device').disabled = !serverReady; run.disabled = !serverReady;
    goToStep(completedRun ? 'review' : 'configure', true);
    refreshSavedResults();
  }
});

// ---------------------------------------------------------------------------
// Utility actions
// ---------------------------------------------------------------------------

$('#helpButton').addEventListener('click', () => {
  showToast('Use the slider, Previous/Next or area profile to browse axial slices. Metrics describe the whole volume.');
});

$('#exportButton').addEventListener('click', () => {
  if (!completedRun) {
    showToast('Run inference first. The mask and viewer are created only after a successful run.');
    return;
  }
  window.open(`${API_BASE}${completedRun.viewer}`, '_blank', 'noopener');
});

$('#uploadMode').addEventListener('change', () => {
  const verified = $('#uploadMode').value === 'verified';
  setText('caseHelp', verified ? 'Enter the exact frozen development case ID. Image hash and configured held-out fold membership must match.' : 'A display label, not proof of dataset membership or unseen status.');
});
clearResult();
preflight().then(refreshSavedResults);

function describeTta() {
  setText('ttaHelp', $('#tta').value === 'true' ? 'Combines mirrored predictions. Slower; may improve segmentation. Applies to the next run.' : 'Skips mirrored predictions to reduce computation; segmentation may be less accurate. Applies to the next run.');
}
$('#tta').addEventListener('change', describeTta);

function applyTheme(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  $('#themeToggle').setAttribute('aria-pressed', String(dark));
  $('#themeToggle').textContent = dark ? 'Light mode' : 'Dark mode';
}
let preferredTheme;
try { preferredTheme = localStorage.getItem('pansegai-theme'); } catch (_) {}
applyTheme(preferredTheme ? preferredTheme === 'dark' : true);
$('#themeToggle').addEventListener('click', () => {
  const dark = document.documentElement.dataset.theme !== 'dark';
  applyTheme(dark);
  try { localStorage.setItem('pansegai-theme', dark ? 'dark' : 'light'); } catch (_) {}
});

updateFlowNavigation();

// Cancellation never aborts only the browser request: wait for server cleanup.
$('#cancelRun').addEventListener('click', async () => {
  if (!busy || !activeRunToken || cancelRequested) return;
  const token = activeRunToken;
  cancelRequested = true;
  $('#cancelRun').disabled = true;
  $('#cancelRun').textContent = 'Stopping…';
  setText('cancelStatus', 'Stopping model workers and removing incomplete output. Please wait.');
  try {
    const response = await fetch(API_BASE + '/api/infer/' + token + '/cancel', {method: 'POST'});
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Cancellation could not be requested.');
  } catch (error) {
    if (activeRunToken !== token || !busy) return;
    cancelRequested = false;
    $('#cancelRun').disabled = false;
    $('#cancelRun').textContent = 'Retry cancellation';
    setText('cancelStatus', error.message + ' The run may still be active.');
  }
});

// Colour studies affect the studio only; CT and segmentation colours stay fixed.
function applyPalette(value) {
  if (!['ion', 'aurora', 'solar'].includes(value)) value = 'ion';
  document.documentElement.dataset.palette = value;
  $$('[data-palette]').filter(el => el.tagName === 'BUTTON').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.palette === value)));
}
let savedPalette;
try { savedPalette = localStorage.getItem('pansegai-palette'); } catch (_) {}
applyPalette(savedPalette || 'ion');
$$('button[data-palette]').forEach(button => button.addEventListener('click', () => {
  applyPalette(button.dataset.palette);
  try { localStorage.setItem('pansegai-palette', button.dataset.palette); } catch (_) {}
}));
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
let motionAllowed = true;
try { motionAllowed = localStorage.getItem('pansegai-motion') !== 'off'; } catch (_) {}
let scrollFrame = null;
function updateScrollFocus() {
  scrollFrame = null;
  const moving = motionAllowed && !reducedMotion.matches;
  document.documentElement.dataset.motion = moving ? 'on' : 'off';
  $('#motionToggle').setAttribute('aria-pressed', String(moving));
  $('#motionToggle').textContent = moving ? 'Motion on' : 'Motion off';
  $$('[data-scroll-focus]').forEach(element => {
    const rect = element.getBoundingClientRect();
    const distance = Math.min(1, Math.abs(rect.top + rect.height / 2 - innerHeight * .46) / (innerHeight * .75));
    element.style.setProperty('--focus-scale', moving ? String(1 - distance * .12) : '1');
    element.style.setProperty('--focus-opacity', moving ? String(1 - distance * .38) : '1');
    element.style.setProperty('--focus-blur', moving ? (distance * 1.3).toFixed(2) + 'px' : '0px');
  });
}
function scheduleScrollFocus() { if (scrollFrame === null) scrollFrame = requestAnimationFrame(updateScrollFocus); }
window.addEventListener('scroll', scheduleScrollFocus, {passive: true});
window.addEventListener('resize', scheduleScrollFocus, {passive: true});
reducedMotion.addEventListener('change', scheduleScrollFocus);
$('#motionToggle').addEventListener('click', () => {
  motionAllowed = !motionAllowed;
  try { localStorage.setItem('pansegai-motion', motionAllowed ? 'on' : 'off'); } catch (_) {}
  scheduleScrollFocus();
});
scheduleScrollFocus();
