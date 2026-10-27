/* Embedded PNG slices only: no fetch, external assets or server. */
(function (global) {
  'use strict';
  class OfflineSliceViewer {
    constructor(root, data) {
      this.find = selector => root.querySelector(selector);
      this.data = data;
      this.manifest = data.manifest;
      this.count = data.frames.length;
      if (!this.count || this.manifest.count !== this.count) throw new Error('Invalid embedded slice count.');
      this.index = Math.max(0, Math.min(this.count - 1, this.manifest.initial_index));
      this.request = 0;
      this.slider = this.find('[data-slice-slider]');
      this.previous = this.find('[data-slice-previous]');
      this.next = this.find('[data-slice-next]');
      this.frame = this.find('[data-slice-frame]');
      this.status = this.find('[data-slice-status]');
      this.prediction = this.find('[data-slice-prediction]');
      this.reference = this.find('[data-slice-reference]');
      this.opacity = this.find('[data-slice-opacity]');
      this.reference.disabled = !this.manifest.reference_present;
      this.reference.checked = Boolean(this.manifest.reference_present);
      this.frame.style.setProperty('--slice-aspect', this.manifest.display_aspect);
      this.slider.max = String(this.count);
      this.slider.addEventListener('input', () => this.setSlice(Number(this.slider.value) - 1));
      this.previous.addEventListener('click', () => this.setSlice(this.index - 1));
      this.next.addEventListener('click', () => this.setSlice(this.index + 1));
      for (const control of [this.prediction, this.reference, this.opacity]) control.addEventListener('input', () => this.updateLayers());
      this.find('[data-slice-stage]').addEventListener('keydown', event => {
        const target = {ArrowLeft:this.index-1, ArrowRight:this.index+1, Home:0, End:this.count-1}[event.key];
        if (target !== undefined) { event.preventDefault(); this.setSlice(target); }
      });
      this.find('[data-slice-window]').textContent = this.manifest.modality === 'MRI_T2' ? 'MRI T2 · 1–99% intensity display' : 'CT · window 40 / 400 HU';
      this.ready = this.setSlice(this.index);
    }
    async loadImage(source, label) {
      if (typeof source !== 'string' || !source.startsWith('data:image/png;base64,')) throw new Error('Only embedded PNG slices are supported.');
      return new Promise((resolve, reject) => {
        const image = new global.Image();
        image.alt = label;
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error('An embedded slice could not be decoded.'));
        image.src = source;
      });
    }
    async setSlice(value) {
      if (!Number.isFinite(value)) return;
      const index = Math.max(0, Math.min(this.count - 1, Math.round(value)));
      const token = ++this.request;
      this.index = index;
      this.slider.value = String(index + 1);
      this.previous.disabled = index === 0;
      this.next.disabled = index === this.count - 1;
      this.status.textContent = 'Loading slice…';
      try {
        const source = this.data.frames[index];
        const images = await Promise.all([
          this.loadImage(source.scan, `Scan, axial slice ${index + 1}`),
          this.loadImage(source.prediction, `Prediction, axial slice ${index + 1}`),
          ...(this.manifest.reference_present ? [this.loadImage(source.reference, `Reference, axial slice ${index + 1}`)] : []),
        ]);
        if (token !== this.request) return;
        this.images = images;
        images[0].className = 'offline-layer-scan';
        images[1].className = 'offline-layer-prediction';
        if (images[2]) images[2].className = 'offline-layer-reference';
        // Put prediction last as well as above reference in CSS and inline style.
        this.frame.replaceChildren(images[0], ...(images[2] ? [images[2]] : []), images[1]);
        this.updateLayers();
        this.find('[data-slice-position]').textContent = `Slice ${index + 1} of ${this.count}`;
        this.status.textContent = this.manifest.reference_present ? 'Prediction and reference on the scan.' : 'Prediction on the scan. Reference not provided; accuracy not evaluated.';
      } catch (error) {
        if (token !== this.request) return;
        this.frame.replaceChildren(); this.images = null;
        this.status.textContent = error.message;
      }
    }
    updateLayers() {
      if (!this.images) return;
      const alpha = Math.max(0, Math.min(1, Number(this.opacity.value) / 100));
      this.images[0].style.zIndex = '0';
      this.images[1].style.zIndex = '2';
      this.images[1].hidden = !this.prediction.checked;
      this.images[1].style.opacity = alpha;
      if (this.images[2]) {
        this.images[2].style.zIndex = '1';
        this.images[2].hidden = !this.reference.checked;
        this.images[2].style.opacity = alpha;
      }
    }
  }
  global.PanSegAIOffline = {OfflineSliceViewer};
  if (typeof document !== 'undefined') {
    const root = document.querySelector('[data-offline-slices]');
    if (root) {
      try { new OfflineSliceViewer(root, JSON.parse(document.getElementById('slice-data').textContent)); }
      catch (_) { root.querySelector('[data-slice-status]').textContent = 'Could not read embedded slices.'; }
    }
  }
})(typeof window !== 'undefined' ? window : globalThis);
