/* Display-only offline WebGL mask viewer. No animation loop or external assets. */
(function (global) {
  'use strict';
  const MAX_TRIANGLES = 250000;

  // Column-major physical RAS -> camera matrix. Anterior view: R at screen left,
  // S at screen top. Orbit rotates the physical object, including its axis key.
  function rotation(yaw, pitch) {
    const c = Math.cos(yaw), s = Math.sin(yaw), a = Math.cos(pitch), b = Math.sin(pitch);
    return new Float32Array([-c, -b*s, a*s, s, -b*c, a*c, 0, a, b]);
  }
  function transform(matrix, point) {
    return [0, 1, 2].map(i => matrix[i]*point[0] + matrix[i+3]*point[1] + matrix[i+6]*point[2]);
  }
  function validateMesh(mesh) {
    if (!mesh || mesh.schema_version !== 1 || mesh.coordinate_system !== 'RAS' || mesh.display_only !== true ||
        !Array.isArray(mesh.positions) || !Array.isArray(mesh.normals) || !Array.isArray(mesh.indices) ||
        mesh.positions.length % 3 || mesh.indices.length % 3 || mesh.normals.length !== mesh.positions.length ||
        mesh.indices.length > MAX_TRIANGLES*3 || mesh.positions.length > MAX_TRIANGLES*9 ||
        !Number.isInteger(mesh.foreground_voxels) || mesh.foreground_voxels < 0) {
      throw new Error('Unsupported or oversized 3D surface. The slice viewer remains available.');
    }
    const vertices = mesh.positions.length/3;
    if (!mesh.positions.every(Number.isFinite) || !mesh.normals.every(Number.isFinite) ||
        !mesh.indices.every(i => Number.isInteger(i) && i >= 0 && i < vertices) ||
        (mesh.foreground_voxels > 0 && (!vertices || !mesh.indices.length)) ||
        (mesh.foreground_voxels === 0 && (vertices || mesh.indices.length))) {
      throw new Error('Invalid 3D geometry. The slice viewer remains available.');
    }
    return mesh;
  }
  function normalizePositions(positions) {
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    for (let i=0; i<positions.length; i++) {
      const axis = i%3; low[axis] = Math.min(low[axis], positions[i]); high[axis] = Math.max(high[axis], positions[i]);
    }
    const center = low.map((v, i) => (v+high[i])/2);
    const radius = Math.max(1e-9, Math.hypot(...high.map((v, i) => (v-low[i])/2)));
    return new Float32Array(positions.map((v, i) => (v-center[i%3])/radius));
  }

  class SurfaceViewer {
    constructor(root) {
      this.root = root;
      this.find = selector => root.querySelector(selector);
      this.canvas = this.find('[data-surface-canvas]');
      this.status = this.find('[data-surface-status]');
      this.mode = this.find('[data-surface-mode]');
      this.loadButton = this.find('[data-surface-load]');
      this.stage = this.find('[data-surface-stage]');
      this.controls = this.find('[data-surface-controls]');
      this.find('[data-surface-smooth]').addEventListener('change', () => {
        if (!this.mesh) return;
        this.dispose(); this.setupGraphics(this.mesh); this.updateSurfaceStatus(); this.scheduleDraw();
      });
      this.download = this.find('[data-surface-download]');
      this.request = 0;
      this.resetCamera();
      this.loadButton.addEventListener('click', () => this.load(this.embedded));
      this.controls.addEventListener('click', event => {
        const action = event.target.closest('[data-surface-action]')?.dataset.surfaceAction;
        if (action) this.action(action);
      });
      this.canvas.addEventListener('keydown', event => {
        const action = {ArrowLeft:'left', ArrowRight:'right', ArrowUp:'up', ArrowDown:'down', '+':'in', '=':'in', '-':'out', Home:'reset'}[event.key];
        if (action && this.gl) { event.preventDefault(); this.action(action); }
      });
      this.canvas.addEventListener('pointerdown', event => {
        if (!this.gl || !event.isPrimary || event.button !== 0) return;
        this.drag = {x:event.clientX, y:event.clientY, id:event.pointerId};
        this.canvas.setPointerCapture(event.pointerId);
        this.canvas.focus({preventScroll:true});
      });
      this.canvas.addEventListener('pointermove', event => {
        if (!this.drag || this.drag.id !== event.pointerId) return;
        this.yaw += (event.clientX-this.drag.x)*0.008;
        this.pitch = Math.max(-Math.PI/2, Math.min(Math.PI/2, this.pitch+(event.clientY-this.drag.y)*0.008));
        this.drag.x = event.clientX; this.drag.y = event.clientY;
        this.scheduleDraw();
      });
      for (const name of ['pointerup','pointercancel','lostpointercapture']) {
        this.canvas.addEventListener(name, () => { this.drag = null; });
      }
      this.canvas.addEventListener('wheel', event => {
        if (!this.gl) return;
        event.preventDefault(); this.zoom = Math.max(0.35, Math.min(8, this.zoom*Math.exp(-Math.sign(event.deltaY)*0.12)));
        this.scheduleDraw();
      }, {passive:false});
      this.canvas.addEventListener('webglcontextlost', event => {
        event.preventDefault(); this.dispose(); this.stage.hidden = true; this.controls.hidden = true;
        this.status.textContent = '3D graphics context was lost. Reload the 3D view; the slices and mask are unchanged.';
        this.loadButton.disabled = false; this.loadButton.hidden = false;
      });
      if (global.ResizeObserver) {
        this.observer = new global.ResizeObserver(() => this.scheduleDraw());
        this.observer.observe(this.stage);
      }
      if (global.MutationObserver) {
        this.themeObserver = new global.MutationObserver(() => this.scheduleDraw());
        this.themeObserver.observe(document.documentElement, {attributes:true, attributeFilter:['data-theme']});
      }
    }
    resetCamera() { this.yaw = -0.3; this.pitch = 0.18; this.zoom = 1; }
    setResult(source) {
      this.request++;
      this.abort?.abort(); this.dispose(); this.source = source; this.drag = null; this.embedded = null; this.mesh = null;
      this.stage.hidden = true; this.controls.hidden = true;
      if (this.mode) this.mode.hidden = true;
      this.find('[data-surface-help]').hidden = true;
      this.loadButton.disabled = !source; this.loadButton.hidden = false;
      this.loadButton.textContent = 'Load 3D view';
      this.status.textContent = source ? 'Load the prediction surface when you are ready. No inference is repeated.' : 'Run inference or open a saved result to view its mask in 3D.';
      this.download.hidden = !source?.downloadUrl;
      if (source?.downloadUrl) this.download.href = source.downloadUrl;
      else this.download.removeAttribute('href');
    }
    async load(embedded) {
      if (embedded) this.embedded = embedded;
      const token = ++this.request;
      this.abort?.abort(); this.abort = new AbortController();
      this.loadButton.disabled = true;
      this.status.textContent = 'Preparing the complete mask surface…';
      try {
        let mesh = embedded;
        if (!mesh) {
          if (!this.source?.url) throw new Error('No saved mask is available for 3D viewing.');
          const response = await fetch(this.source.url, {signal:this.abort.signal});
          if (!response.ok) {
            const failure = await response.json().catch(() => ({}));
            throw new Error(failure.detail || 'Could not load the 3D view. Try again.');
          }
          mesh = await response.json();
        }
        if (token !== this.request) return;
        validateMesh(mesh); this.mesh = mesh; this.dispose(); this.resetCamera();
        if (!mesh.foreground_voxels) {
          this.status.textContent = 'Empty prediction: there is no surface to display. The mask contains zero foreground voxels.';
          this.stage.hidden = true; this.controls.hidden = true; this.loadButton.hidden = true;
          if (this.mode) this.mode.hidden = true;
          return;
        }
        this.stage.hidden = false;
        this.setupGraphics(mesh);
        this.controls.hidden = false; this.loadButton.hidden = true;
        this.find('[data-surface-help]').hidden = false;
        const unit = mesh.spatial_unit === 'mm' ? 'mm' : 'unspecified physical units';
        const span = mesh.bounds ? mesh.bounds[1].map((v,i) => (v-mesh.bounds[0][i]).toFixed(1)).join(' × ') : '';
        this.surfaceDescription = `${(mesh.indices.length/3).toLocaleString()} triangles · complete prediction · extent ${span} ${unit}.`;
        this.updateSurfaceStatus();
        this.scheduleDraw();
      } catch (error) {
        if (token !== this.request || error.name === 'AbortError') return;
        this.dispose(); this.stage.hidden = true; this.controls.hidden = true;
        this.status.textContent = `${error.message} Slices and mask download remain available.`;
        this.loadButton.disabled = false; this.loadButton.hidden = false; this.loadButton.textContent = 'Retry 3D view';
      }
    }
    updateSurfaceStatus() {
      const control = this.find('[data-surface-smooth]');
      const smooth = control.checked && !control.disabled;
      if (this.mode) {
        this.mode.hidden = false;
        this.mode.textContent = smooth ? 'Smoothed surface' : 'Original surface';
        this.mode.title = smooth ? 'Display smoothing only. The saved mask and measurements are unchanged.' : 'Original surface from the saved mask. No display smoothing.';
        if (this.mode.dataset) this.mode.dataset.state = smooth ? 'smoothed' : 'original';
        this.status.textContent = this.surfaceDescription;
      } else {
        this.status.textContent = `${this.surfaceDescription} ${smooth ? 'Smoothed display.' : 'Original surface.'}`;
      }
    }
    setupGraphics(mesh) {
      const gl = this.canvas.getContext('webgl', {antialias:true, alpha:false});
      if (!gl || gl.isContextLost()) throw new Error('WebGL is unavailable in this browser.');
      this.gl = gl; this.buffers = [];
      const program = gl.createProgram(); this.program = program;
      const shaders = [];
      try {
        for (const [type, source] of [
          [gl.VERTEX_SHADER, 'attribute vec3 position; attribute vec3 normal; uniform mat3 rotation; uniform vec2 scale; varying vec3 n; void main(){vec3 p=rotation*position; n=rotation*normal; gl_Position=vec4(p.xy*scale,-p.z/4.0,1.0);}'],
          [gl.FRAGMENT_SHADER, 'precision mediump float; varying vec3 n; void main(){vec3 v=normalize(n); float light=0.3+0.7*abs(dot(v,normalize(vec3(-0.4,0.6,1.0)))); gl_FragColor=vec4(vec3(0.66,0.47,0.96)*light,1.0);}'],
        ]) {
          const shader = gl.createShader(type); shaders.push(shader);
          gl.shaderSource(shader, source); gl.compileShader(shader);
          if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error('The browser could not compile the 3D renderer.');
          gl.attachShader(program, shader);
        }
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('The browser could not start the 3D renderer.');
      } finally {
        shaders.forEach(shader => { gl.detachShader(program, shader); gl.deleteShader(shader); });
      }
      gl.useProgram(program);
      const control = this.find('[data-surface-smooth]');
      control.disabled = mesh.smooth_positions?.length !== mesh.positions.length || mesh.smooth_normals?.length !== mesh.normals.length;
      control.title = control.disabled ? 'Smoothing is unavailable for this saved surface. Reload the updated viewer.' : '';
      const smooth = control.checked && !control.disabled;
      let positions = normalizePositions(smooth ? mesh.smooth_positions : mesh.positions);
      let normals = new Float32Array(smooth ? mesh.smooth_normals : mesh.normals);
      const useIndices = Boolean(gl.getExtension('OES_element_index_uint'));
      if (!useIndices) {
        const expandedPositions = new Float32Array(mesh.indices.length*3);
        const expandedNormals = new Float32Array(mesh.indices.length*3);
        for (let i=0; i<mesh.indices.length; i++) {
          const offset = mesh.indices[i]*3;
          for (let axis=0; axis<3; axis++) {
            expandedPositions[i*3+axis] = positions[offset+axis];
            expandedNormals[i*3+axis] = normals[offset+axis];
          }
        }
        positions = expandedPositions; normals = expandedNormals;
      }
      for (const [name, data] of [['position',positions],['normal',normals]]) {
        const buffer = gl.createBuffer(); this.buffers.push(buffer);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        const location = gl.getAttribLocation(program, name);
        gl.enableVertexAttribArray(location); gl.vertexAttribPointer(location, 3, gl.FLOAT, false, 0, 0);
      }
      if (useIndices) {
        const buffer = gl.createBuffer(); this.buffers.push(buffer);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(mesh.indices), gl.STATIC_DRAW);
      }
      this.useIndices = useIndices; this.count = mesh.indices.length;
      this.rotationLocation = gl.getUniformLocation(program, 'rotation');
      this.scaleLocation = gl.getUniformLocation(program, 'scale');
      gl.enable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE);
    }
    action(action) {
      if (!this.gl) return;
      if (action === 'left') this.yaw -= 0.2;
      if (action === 'right') this.yaw += 0.2;
      if (action === 'up') this.pitch -= 0.2;
      if (action === 'down') this.pitch += 0.2;
      if (action === 'in') this.zoom = Math.min(8, this.zoom*1.2);
      if (action === 'out') this.zoom = Math.max(0.35, this.zoom/1.2);
      if (action === 'front') { this.yaw = 0; this.pitch = 0; this.zoom = 1; }
      if (action === 'reset') this.resetCamera();
      this.pitch = Math.max(-Math.PI/2, Math.min(Math.PI/2, this.pitch));
      this.scheduleDraw();
    }
    scheduleDraw() {
      if (!this.gl || this.frame) return;
      this.frame = global.requestAnimationFrame(() => { this.frame = null; this.draw(); });
    }
    draw() {
      const gl = this.gl;
      if (!gl || this.stage.hidden) return;
      const box = this.canvas.getBoundingClientRect();
      if (!box.width || !box.height) return;
      const ratio = Math.min(global.devicePixelRatio || 1, 2);
      const width = Math.round(box.width*ratio), height = Math.round(box.height*ratio);
      if (this.canvas.width !== width || this.canvas.height !== height) { this.canvas.width = width; this.canvas.height = height; }
      gl.viewport(0, 0, width, height); gl.clearColor(0.063,0.106,0.125,1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(this.program);
      const matrix = rotation(this.yaw, this.pitch), aspect = width/height;
      gl.uniformMatrix3fv(this.rotationLocation, false, matrix);
      gl.uniform2f(this.scaleLocation, this.zoom*0.85/Math.max(1,aspect), this.zoom*0.85*Math.min(1,aspect));
      if (this.useIndices) gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
      else gl.drawArrays(gl.TRIANGLES, 0, this.count);
      this.drawAxes(matrix);
    }
    drawAxes(matrix) {
      const canvas = this.find('[data-surface-axes]'), ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.clearRect(0,0,120,120); ctx.font = 'bold 12px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      const axes = [[[1,0,0],'R','L','#ffaca9'],[[0,1,0],'A','P','#7de4ce'],[[0,0,1],'S','I','#a9c9ff']];
      const ends = axes.flatMap(([vector, positive, negative, color]) => [1,-1].map(sign => ({point:transform(matrix,vector.map(x => x*sign)), label:sign>0?positive:negative, color})));
      ends.sort((a,b) => a.point[2]-b.point[2]);
      for (const {point, label, color} of ends) {
        ctx.globalAlpha = point[2] < -0.2 ? 0.45 : 1;
        ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(60,60); ctx.lineTo(60+point[0]*32,60-point[1]*32); ctx.stroke();
        ctx.fillText(label,60+point[0]*46,60-point[1]*46);
      }
      ctx.globalAlpha = 1;
    }
    dispose() {
      if (this.mode) this.mode.hidden = true;
      if (this.frame) { global.cancelAnimationFrame(this.frame); this.frame = null; }
      if (this.gl) {
        for (const buffer of this.buffers || []) this.gl.deleteBuffer(buffer);
        if (this.program) this.gl.deleteProgram(this.program);
      }
      this.gl = null; this.buffers = []; this.program = null;
    }
  }
  const api = {SurfaceViewer, rotation, transform, validateMesh, normalizePositions};
  global.PanSegAISurface = api;
  if (typeof document !== 'undefined') {
    const root = document.querySelector('[data-surface-viewer]');
    if (root) {
      const viewer = new SurfaceViewer(root);
      api.setResult = source => viewer.setResult(source);
      global.addEventListener('pagehide', () => { viewer.request++; viewer.abort?.abort(); viewer.dispose(); });
      const embedded = document.getElementById('surface-data');
      if (embedded) {
        viewer.loadButton.hidden = true;
        try { viewer.load(JSON.parse(embedded.textContent)); }
        catch (_) { viewer.status.textContent = 'Could not read the embedded surface.'; }
      }
    }
  }
})(typeof window !== 'undefined' ? window : globalThis);
