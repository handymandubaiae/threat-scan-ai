/* THREAT SCAN AI
 * Pipeline: Camera > Frame > Object AI (YOLO11, COCO) + Threat AI (custom YOLO11n) > Decide > Alert
 * Everything runs inside the browser with ONNX Runtime Web. Video never leaves the device.
 */
(() => {
  'use strict';

  // ================= SETTINGS =================
  const MODELS = {
    threat: { url: 'models/threat.onnx', size: 416, mb: 5.2 },
    fast: { url: 'models/objects-fast.onnx', size: 640, mb: 5.4 },
    accurate: { url: 'models/objects-accurate.onnx', size: 640, mb: 19.1 }
  };
  const THREAT_NAMES = ['pistol', 'smartphone', 'knife', 'purse', 'banknote', 'card'];
  const COCO = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie',
    'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
    'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut',
    'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'];
  const PRETTY = { 'cell phone': 'Mobile Phone', tv: 'TV / Monitor', 'dining table': 'Table', couch: 'Sofa',
    'potted plant': 'Plant', 'hair drier': 'Hair Dryer', 'sports ball': 'Ball', remote: 'Remote', mouse: 'Mouse' };
  // per class minimum confidence for the object model (default OBJ_CONF)
  const OBJ_CONF = 0.45;
  const OBJ_CONF_CLASS = { toothbrush: 0.8, 'hair drier': 0.8, 'baseball bat': 0.5, scissors: 0.5, tie: 0.55, kite: 0.6, frisbee: 0.6 };
  // caution objects (amber, no siren)
  const CAUTION = { scissors: 'Scissors', 'baseball bat': 'Baseball Bat' };
  // sensitivity: threat confidence and how many of the last N cycles must contain the weapon
  const SENS = {
    high: { conf: 0.30, need: 2, of: 5, objKnife: 0.50 },
    medium: { conf: 0.42, need: 3, of: 6, objKnife: 0.58 },
    low: { conf: 0.58, need: 4, of: 6, objKnife: 0.70 }
  };
  const IOU_NMS = 0.6;
  const ALARM_HOLD_MS = 2500;     // alarm stays on this long after the weapon was last seen
  const SIREN_MIN_MS = 3000;      // siren plays at least this long
  const NEW_INCIDENT_GAP_MS = 8000;
  const CLIP_PRE_S = 5, CLIP_POST_S = 5, CLIP_FPS = 8, CLIP_W = 640;
  const FPS_SMOOTHING = 0.9;
  const C = { cyan: '#00ffff', green: '#39ff14', red: '#ff2a2a', amber: '#ffb000', white: '#f0f0f0', grey: '#a8a8a8',
    panel: 'rgba(8, 12, 20, 0.62)' };
  const FONT_TITLE = 'Orbitron, "Segoe UI", sans-serif';
  const FONT_HUD = 'Rajdhani, "Segoe UI", sans-serif';
  const SAMPLES = ['samples/demo-pistol.jpg', 'samples/demo-knife.jpg', 'samples/demo-phone.jpg'];

  // ============ CLASS COLOURS (fixed, clearly different) ============
  function hsv(h, s, v) {
    const i = Math.floor(h * 6), f = h * 6 - i, p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
    const [r, g, b] = [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][i % 6];
    return `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
  }
  const colourCache = {};
  function colourFor(label) {
    if (label === 'Person') return C.green;
    if (!colourCache[label]) {
      let hsh = 0; for (const ch of label) hsh = (hsh * 31 + ch.charCodeAt(0)) >>> 0;
      let h = (hsh % 1000) / 1000;
      if (h < 0.08 || h > 0.94) h = (h + 0.5) % 1;             // keep pure red for threats only
      colourCache[label] = hsv(h, 0.75, 1);
    }
    return colourCache[label];
  }
  const titleCase = (n) => PRETTY[n] || n.replace(/\b\w/g, (c) => c.toUpperCase());

  // ================= DOM =================
  const $ = (id) => document.getElementById(id);
  const view = $('view'), ctx = view.getContext('2d');
  const video = $('video'), fileVideo = $('filevideo');
  const overlay = $('overlay'), ovTitle = $('ov-title'), ovText = $('ov-text'), ovList = $('ov-list');
  const ovBtn = $('ov-btn'), ovBtn2 = $('ov-btn2'), bar = $('bar'), barFill = $('bar-fill');
  const btnStart = $('btn-start'), btnShot = $('btn-shot'), btnPause = $('btn-pause'), btnArm = $('btn-arm');
  const btnMute = $('btn-mute'), btnDemo = $('btn-demo'), fileInput = $('file'), btnReport = $('btn-report');
  const selRes = $('sel-res'), selCam = $('sel-cam'), selSens = $('sel-sens'), selModel = $('sel-model');
  const selEngine = $('sel-engine');
  const chkMirror = $('chk-mirror'), chkPrivacy = $('chk-privacy'), vol = $('vol');
  const infoBackend = $('info-backend'), infoMs = $('info-ms'), infoRes = $('info-res');

  const frameCanvas = document.createElement('canvas');   // latest source frame (mirrored if needed)
  const fctx = frameCanvas.getContext('2d', { willReadFrequently: false });
  const pixCanvas = document.createElement('canvas');     // helper for privacy pixelation
  const pctx = pixCanvas.getContext('2d');

  function makeInput(size) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    return { size, canvas: c, ctx: c.getContext('2d', { willReadFrequently: true }), data: new Float32Array(3 * size * size) };
  }

  const S = {
    ort: null, backend: '', sessions: {}, inputs: {}, bytes: {}, modelKey: selModel.value,
    running: false, paused: false, starting: false, stream: null, source: 'camera', fileKind: '', fileImg: null,
    dets: [], objDets: [], threatDets: [], counts: {}, fps: 0, lastDet: 0, aiMs: 0, busy: false, cycle: 0, objEvery: 1,
    toast: '', toastUntil: 0, wantShot: false,
    armed: true, muted: false,
    history: [], alarm: false, alarmStart: 0, lastHit: 0, lastAlarmEnd: -1e9, top: null, caution: null,
    incidents: [], currentIncident: null, ring: [], ringIdx: 0, lastRing: 0, post: null
  };

  // ================= OVERLAY (start screen / errors) =================
  function showOverlay(title, text, steps, btnLabel, onClick, btn2Label, onClick2) {
    ovTitle.textContent = title;
    ovText.textContent = text || '';
    ovList.innerHTML = '';
    (steps || []).forEach((s) => { const li = document.createElement('li'); li.textContent = s; ovList.appendChild(li); });
    ovList.hidden = !(steps && steps.length);
    ovBtn.hidden = !btnLabel;
    if (btnLabel) { ovBtn.textContent = btnLabel; ovBtn.onclick = onClick; }
    ovBtn2.hidden = !btn2Label;
    if (btn2Label) { ovBtn2.textContent = btn2Label; ovBtn2.onclick = onClick2; }
    bar.hidden = true;
    overlay.hidden = false;
  }
  function hideOverlay() { overlay.hidden = true; }

  // ================= ONNX RUNTIME (pick GPU or CPU build) =================
  function loadScript(src) {
    return new Promise((res, rej) => {
      const s = document.createElement('script'); s.src = src; s.onload = res;
      s.onerror = () => rej(new Error('Could not load ' + src)); document.head.appendChild(s);
    });
  }
  async function hasRealGpu() {
    if (!navigator.gpu) return false;
    try {
      const ad = await navigator.gpu.requestAdapter();
      return !!ad && !((ad.info && ad.info.isFallbackAdapter) || ad.isFallbackAdapter);   // skip slow software GPUs
    } catch (e) { return false; }
  }
  async function initOrt() {
    if (S.ort) return;
    let pref = 'cpu';
    try { pref = localStorage.getItem('tsai-engine') || 'cpu'; } catch (e) { /* storage blocked */ }
    S.gpu = pref === 'gpu' && await hasRealGpu();
    await loadScript(S.gpu ? 'ort/ort.webgpu.min.js' : 'ort/ort.wasm.min.js');
    if (typeof ort === 'undefined') throw new Error('ONNX Runtime script did not load');
    S.ort = ort;
    ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? ((navigator.hardwareConcurrency || 2) <= 2 ? (navigator.hardwareConcurrency || 1) : Math.min(6, navigator.hardwareConcurrency - 1)) : 1;
    // run the AI in a background worker, so the camera picture stays smooth while the AI thinks
    ort.env.wasm.proxy = !S.gpu;
  }

  // ================= MODELS =================
  // download with up to 3 tries, so one dropped connection does not stop the demo
  async function fetchModel(key, label, from, to) {
    let last;
    for (let i = 0; i < 3; i++) {
      try { return await fetchModelOnce(key, label, from, to); } catch (e) {
        last = e; console.warn('Download failed, retrying', e);
        ovText.textContent = `Connection problem, trying again (${i + 2}/3) …`;
        await new Promise((r) => setTimeout(r, 1500 * (i + 1)));
      }
    }
    last.network = true;
    throw last;
  }
  async function fetchModelOnce(key, label, from, to) {
    const m = MODELS[key];
    const res = await fetch(m.url);
    if (!res.ok) throw new Error(`HTTP ${res.status} while downloading ${m.url}`);
    const total = +res.headers.get('content-length') || m.mb * 1048576;
    if (!res.body || !res.body.getReader) return new Uint8Array(await res.arrayBuffer());
    const reader = res.body.getReader();
    const chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      const p = from + (to - from) * Math.min(1, got / total);
      barFill.style.width = p.toFixed(1) + '%';
      ovText.textContent = `${label} … ${(got / 1048576).toFixed(1)} MB`;
    }
    const out = new Uint8Array(got); let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.length; }
    return out;
  }

  function cpuName() {
    const n = S.ort.env.wasm.numThreads;
    return `CPU (WebAssembly, ${n} thread${n > 1 ? 's' : ''})`;
  }
  async function runOnce(s, size) {
    const x = new Float32Array(3 * size * size);
    for (let i = 0; i < x.length; i++) x[i] = ((i * 2654435761) % 1000) / 1000;   // fixed test pattern
    const r = await s.run({ [s.inputNames[0]]: new S.ort.Tensor('float32', x, [1, 3, size, size]) });
    return r[s.outputNames[0]].data;
  }
  // Some graphics cards (many phones, some laptops) give wrong results or crash with WebGPU.
  // The GPU session is only used if it gives the same answer as the CPU on a test pattern.
  async function createSession(key, bytes) {
    const ort = S.ort, size = MODELS[key].size;
    const cpu = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    const ref = await runOnce(cpu, size);
    if (S.gpu) {
      try {
        const gpu = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
        const out = await runOnce(gpu, size);
        let diff = 0;
        for (let i = 0; i < ref.length; i++) { const d = Math.abs(ref[i] - out[i]); if (!(d <= diff)) diff = isNaN(d) ? Infinity : Math.max(diff, d); }
        const scale = ref.reduce((m, v) => Math.max(m, Math.abs(v)), 1);
        if (diff / scale < 0.02) { S.backend = 'WebGPU (graphics card)'; return gpu; }
        console.warn('WebGPU gives different results, using CPU', diff, scale);
      } catch (e) { console.warn('WebGPU not usable, using CPU', e); }
      S.gpu = false; S.gpuRejected = true;
    }
    S.backend = cpuName();
    return cpu;
  }

  // if the graphics card fails while running, rebuild every model on the CPU and keep going
  async function fallbackToCpu() {
    if (S.fallingBack) return;
    S.fallingBack = true;
    try {
      S.gpu = false; S.gpuRejected = true;
      for (const k of Object.keys(S.bytes)) S.sessions[k] = await S.ort.InferenceSession.create(S.bytes[k], { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      S.backend = cpuName(); infoBackend.textContent = S.backend;
      try { localStorage.setItem('tsai-engine', 'cpu'); } catch (e) { /* ignore */ }
      selEngine.value = 'cpu';
      toast('Graphics card failed, switched to CPU');
    } finally { S.fallingBack = false; }
  }

  async function loadModels() {
    const objKey = selModel.value;
    if (S.sessions.threat && S.sessions[objKey]) { S.modelKey = objKey; return true; }
    showOverlay('Loading AI', 'Preparing the AI engine …');
    bar.hidden = false; barFill.style.width = '0%';
    try {
      await initOrt();
      if (!S.sessions.threat) {
        const b = await fetchModel('threat', 'Downloading threat model', 0, 45);
        ovText.textContent = 'Starting the threat AI …';
        S.bytes.threat = b;
        S.sessions.threat = await createSession('threat', b);
        S.inputs.threat = makeInput(MODELS.threat.size);
      }
      if (!S.sessions[objKey]) {
        const b = await fetchModel(objKey, 'Downloading object model', 45, 95);
        ovText.textContent = 'Starting the object AI …';
        S.bytes[objKey] = b;
        S.sessions[objKey] = await createSession(objKey, b);
        S.inputs[objKey] = makeInput(MODELS[objKey].size);
      }
      S.modelKey = objKey;
      barFill.style.width = '100%';
      infoBackend.textContent = S.backend;
      if (S.gpuRejected && !S.gpuToastShown) { S.gpuToastShown = true; setTimeout(() => toast('Graphics card not reliable here, using CPU'), 500); }
      return true;
    } catch (e) {
      console.error(e);
      // engine problem (graphics card driver, etc.): try once more on the plain CPU engine
      if (!e.network && !S.cpuRetry && S.ort) {
        S.cpuRetry = true; S.gpu = false; S.gpuRejected = true;
        S.sessions = {}; S.inputs = {};
        try { localStorage.setItem('tsai-engine', 'cpu'); } catch (e2) { /* ignore */ }
        selEngine.value = 'cpu';
        return loadModels();
      }
      const offline = !navigator.onLine;
      const steps = e.network
        ? [offline ? 'This device is offline and the AI is not saved on it yet. Connect to the internet once, then it works offline.' : 'The download was interrupted. Press Try again.',
          'If it keeps failing, press Repair and reload.']
        : ['Press Repair and reload: it clears the saved copy of the site and loads a fresh one.',
          'Use a recent Chrome or Edge. Set AI engine to "CPU (stable)" in the settings.'];
      showOverlay(e.network ? 'Could not download the AI' : 'AI engine could not start', `Detail: ${String(e.message || e).slice(0, 160)}`,
        steps, 'Try again', () => { S.cpuRetry = false; startCamera(); }, 'Repair and reload', repairAndReload);
      return false;
    }
  }

  // remove the saved offline copy and the service worker, then load everything fresh
  async function repairAndReload() {
    try {
      const regs = navigator.serviceWorker ? await navigator.serviceWorker.getRegistrations() : [];
      await Promise.all(regs.map((r) => r.unregister()));
      const keys = window.caches ? await caches.keys() : [];
      await Promise.all(keys.map((k) => caches.delete(k)));
    } catch (e) { console.warn(e); }
    location.reload();
  }

  // ================= CAMERA =================
  function cameraHelp(err) {
    const name = (err && err.name) || '';
    if (name === 'NotAllowedError' || name === 'SecurityError') {
      return ['Camera permission was blocked', [
        'Click the camera icon in the address bar and choose "Allow", then press Try again.',
        'Windows: Settings > Privacy & security > Camera > turn ON "Camera access" and "Let apps access your camera".',
        'No camera? Use Demo mode to test with a photo or video file.'
      ]];
    }
    if (name === 'NotReadableError' || name === 'TrackStartError' || name === 'AbortError') {
      return ['Camera is busy', [
        'Close other apps using the camera (Zoom, Teams, Camera app, other browser tabs).',
        'Then press Try again, or pick another camera in the settings below.'
      ]];
    }
    if (name === 'NotFoundError' || name === 'OverconstrainedError' || name === 'DevicesNotFoundError') {
      return ['No camera found', [
        'Check that the webcam is connected and not disabled in Device Manager.',
        'Some laptops have a privacy shutter or a camera key (often F8 / F10).',
        'No camera? Use Demo mode to test with a photo or video file.'
      ]];
    }
    return ['Could not open the webcam', [
      'Close other apps using the camera and press Try again.',
      'Windows: Settings > Privacy & security > Camera > allow camera access for apps.',
      `Technical detail: ${name} ${(err && err.message) || ''}`.trim()
    ]];
  }

  async function openCamera() {
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showOverlay('Camera needs a secure page', 'Open this site with https:// (or on localhost).', [], 'Try again', startCamera, 'Use Demo mode', pickFile);
      return false;
    }
    const [w, h] = selRes.value.split('x').map(Number);
    const vc = { width: { ideal: w }, height: { ideal: h } };
    if (selCam.value) vc.deviceId = { exact: selCam.value }; else vc.facingMode = 'user';
    let stream, err;
    try { stream = await navigator.mediaDevices.getUserMedia({ video: vc, audio: false }); } catch (e) { err = e; }
    if (!stream && err && err.name === 'OverconstrainedError') {
      try { stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false }); } catch (e2) { err = e2; }
    }
    if (!stream) {
      const [title, steps] = cameraHelp(err);
      showOverlay(title, 'The camera could not start.', steps, 'Try again', startCamera, 'Use Demo mode', pickFile);
      return false;
    }
    S.stream = stream;
    video.srcObject = stream;
    try { await video.play(); } catch (e) { /* muted autoplay is allowed */ }
    await new Promise((r) => (video.videoWidth ? r() : video.addEventListener('loadedmetadata', r, { once: true })));
    const track = stream.getVideoTracks()[0];
    track.addEventListener('ended', () => { if (S.source === 'camera') stopSystem('Camera stopped sending frames', ['The camera was unplugged, disabled or taken by another app.', 'Press Start camera to open it again.']); });
    const set = track.getSettings ? track.getSettings() : {};
    if (!selCam.value && set.facingMode === 'environment') chkMirror.checked = false;
    setSize(video.videoWidth, video.videoHeight);
    infoRes.textContent = `Camera ${video.videoWidth} x ${video.videoHeight}`;
    listCameras(set.deviceId);
    return true;
  }

  function setSize(w, h) {
    view.width = frameCanvas.width = w;
    view.height = frameCanvas.height = h;
    document.documentElement.style.setProperty('--ar', `${w} / ${h}`);
    S.ring = []; S.ringIdx = 0;
  }

  async function listCameras(activeId) {
    try {
      const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
      const keep = selCam.value || activeId || '';
      selCam.innerHTML = '';
      devs.forEach((d, i) => {
        const o = document.createElement('option');
        o.value = d.deviceId; o.textContent = d.label || `Camera ${i + 1}`;
        selCam.appendChild(o);
      });
      if (keep && devs.some((d) => d.deviceId === keep)) selCam.value = keep;
      selCam.disabled = devs.length < 2;
    } catch (e) { /* not critical */ }
  }

  function releaseSource() {
    if (S.stream) S.stream.getTracks().forEach((t) => t.stop());
    S.stream = null;
    video.srcObject = null;
    fileVideo.pause();
    if (fileVideo.src) { URL.revokeObjectURL(fileVideo.src); fileVideo.removeAttribute('src'); fileVideo.load(); }
    S.fileImg = null;
  }

  // ================= DEMO MODE (image or video file) =================
  function pickFile() { fileInput.value = ''; fileInput.click(); }

  async function openFile(file) {
    const url = URL.createObjectURL(file);
    if (file.type.startsWith('video/')) {
      fileVideo.src = url;
      await new Promise((res, rej) => { fileVideo.onloadedmetadata = res; fileVideo.onerror = () => rej(new Error('This video format is not supported by the browser')); });
      try { await fileVideo.play(); } catch (e) { /* will play on next click */ }
      S.fileKind = 'video';
      fitSize(fileVideo.videoWidth, fileVideo.videoHeight);
      infoRes.textContent = `Video file ${view.width} x ${view.height}`;
    } else {
      const img = await loadImage(url);
      S.fileImg = img; S.fileKind = 'image';
      fitSize(img.naturalWidth, img.naturalHeight);
      infoRes.textContent = `Image ${view.width} x ${view.height}`;
    }
  }
  function loadImage(src) {
    return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = () => rej(new Error('Could not open this image')); i.src = src; });
  }
  function fitSize(w, h) {
    const r = Math.min(1, 1280 / w, 1280 / h);
    setSize(Math.round(w * r), Math.round(h * r));
  }

  async function startFile(file, sampleUrl) {
    if (S.starting) return;
    S.starting = true;
    try {
      siren.unlock();
      if (!(await loadModels())) return;
      S.running = false;
      releaseSource();
      S.source = 'file';
      chkMirror.checked = false;
      try {
        if (sampleUrl) {
          const img = await loadImage(sampleUrl);
          S.fileImg = img; S.fileKind = 'image'; fitSize(img.naturalWidth, img.naturalHeight);
          infoRes.textContent = `Demo image ${view.width} x ${view.height}`;
        } else await openFile(file);
      } catch (e) {
        showOverlay('Could not open the file', e.message || String(e), ['Use a JPG, PNG or WEBP image, or an MP4 or WEBM video.'], 'Choose another file', pickFile, 'Start camera', startCamera);
        return;
      }
      begin();
    } finally { S.starting = false; }
  }

  // ================= START / STOP =================
  async function startCamera() {
    if (S.starting) return;
    S.starting = true;
    try {
      siren.unlock();
      if (!(await loadModels())) return;
      showOverlay('Opening webcam', 'Allow camera access if the browser asks.');
      S.running = false;
      releaseSource();
      S.source = 'camera';
      chkMirror.checked = true;
      if (!(await openCamera())) return;
      begin();
    } finally { S.starting = false; }
  }

  function begin() {
    hideOverlay();
    S.running = true; S.paused = false; S.dets = []; S.objDets = []; S.threatDets = []; S.counts = {};
    S.fps = 0; S.lastDet = 0; S.history = []; S.cycle = 0;
    endAlarm(true);
    updateButtons(); updateStatus();
    if (!S.loopOn) { S.loopOn = true; requestAnimationFrame(loop); }
  }

  function stopSystem(title, steps) {
    S.running = false; S.paused = false;
    endAlarm(true);
    releaseSource();
    updateButtons(); updateStatus();
    showOverlay(title || 'System stopped', title ? '' : 'Camera released. Press Start to scan again.', steps || [], 'Start camera', startCamera, 'Demo mode', pickFile);
  }

  function updateButtons() {
    btnStart.textContent = S.running ? 'Stop' : 'Start camera';
    btnStart.classList.toggle('primary', !S.running);
    btnShot.disabled = btnPause.disabled = !S.running;
    btnPause.innerHTML = (S.paused ? 'Resume' : 'Pause') + ' <kbd>P</kbd>';
    btnArm.setAttribute('aria-pressed', String(S.armed));
    btnArm.textContent = S.armed ? 'ARMED' : 'DISARMED';
    btnMute.setAttribute('aria-pressed', String(S.muted));
    btnMute.textContent = S.muted ? 'Siren muted' : 'Siren on';
  }

  // ================= DETECTION =================
  function preprocess(inp, src, w, h) {
    const N = inp.size, r = Math.min(N / w, N / h);
    const nw = Math.round(w * r), nh = Math.round(h * r);
    const dx = Math.floor((N - nw) / 2), dy = Math.floor((N - nh) / 2);
    inp.ctx.fillStyle = 'rgb(114,114,114)';
    inp.ctx.fillRect(0, 0, N, N);
    inp.ctx.drawImage(src, 0, 0, w, h, dx, dy, nw, nh);
    // a new buffer every time: the AI worker takes ownership of the one it is given
    const d = inp.ctx.getImageData(0, 0, N, N).data, A = N * N, out = inp.data = new Float32Array(3 * A);
    for (let i = 0, p = 0; i < A; i++, p += 4) {
      out[i] = d[p] / 255; out[i + A] = d[p + 1] / 255; out[i + 2 * A] = d[p + 2] / 255;
    }
    return { r, dx, dy };
  }

  function iou(a, b) {
    const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1), x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return u > 0 ? inter / u : 0;
  }
  const area = (a) => Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  function interOver(a, b) {           // part of box a that lies inside box b
    const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1), x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    return area(a) > 0 ? inter / area(a) : 0;
  }

  // decode [1, 4 + nc, N] YOLO output, minConf(cls) gives the threshold per class
  function decode(out, meta, w, h, minConf, agnostic) {
    const d = out.data, N = out.dims[2], nc = out.dims[1] - 4, { r, dx, dy } = meta;
    const cands = [];
    for (let i = 0; i < N; i++) {
      let best = 0, cls = -1;
      for (let c = 0; c < nc; c++) { const v = d[(4 + c) * N + i]; if (v > best) { best = v; cls = c; } }
      if (best < 0.25 || best < minConf(cls)) continue;
      const cx = d[i], cy = d[N + i], bw = d[2 * N + i], bh = d[3 * N + i];
      const x1 = Math.max(0, (cx - bw / 2 - dx) / r), y1 = Math.max(0, (cy - bh / 2 - dy) / r);
      const x2 = Math.min(w - 1, (cx + bw / 2 - dx) / r), y2 = Math.min(h - 1, (cy + bh / 2 - dy) / r);
      if (x2 > x1 + 2 && y2 > y1 + 2) cands.push({ x1, y1, x2, y2, score: best, cls });
    }
    cands.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const c of cands) {
      if (keep.length >= 100) break;
      if (!keep.some((k) => (agnostic || k.cls === c.cls) && iou(k, c) > IOU_NMS)) keep.push(c);
    }
    return keep;
  }

  async function runModel(key, w, h, minConf, agnostic) {
    const inp = S.inputs[key], s = S.sessions[key];
    const meta = preprocess(inp, frameCanvas, w, h);
    const res = await s.run({ [s.inputNames[0]]: new S.ort.Tensor('float32', inp.data, [1, 3, inp.size, inp.size]) });
    return decode(res[s.outputNames[0]], meta, w, h, minConf, agnostic);
  }

  async function detect() {
    S.busy = true;
    const t0 = performance.now();
    try {
      const w = frameCanvas.width, h = frameCanvas.height, sens = SENS[selSens.value];
      // 1) threat model on every cycle (class agnostic NMS: a phone and a pistol cannot be the same object)
      const tRaw = await runModel('threat', w, h, (c) => (c === 0 || c === 2 ? sens.conf : 0.5), true);
      // 2) object model on every cycle, or every second cycle on slow devices
      const objKey = S.modelKey;
      if (S.cycle % S.objEvery === 0 || !S.objDets.length) {
        S.objDets = await runModel(objKey, w, h, (c) => {
          const n = COCO[c];
          return n === 'knife' ? sens.objKnife : (OBJ_CONF_CLASS[n] || OBJ_CONF);
        }, false);
      }
      S.cycle++;
      if (!S.running || S.paused) return;
      fuse(tRaw, S.objDets, sens);
      const now = performance.now();
      if (S.lastDet) {
        const inst = 1000 / (now - S.lastDet);
        S.fps = S.fps ? FPS_SMOOTHING * S.fps + (1 - FPS_SMOOTHING) * inst : inst;
      }
      S.lastDet = now;
      const ms = now - t0;
      S.aiMs = S.aiMs ? 0.9 * S.aiMs + 0.1 * ms : ms;
      S.objEvery = S.aiMs > 220 ? 2 : 1;
      infoMs.textContent = `${S.aiMs.toFixed(0)} ms per scan`;
      updateThreat(now);
    } catch (e) {
      console.error('Detection error', e);
      if (S.gpu) await fallbackToCpu();
    } finally { S.busy = false; }
  }

  // combine both models into one list of detections
  function fuse(tRaw, oRaw, sens) {
    const dets = [];
    const threats = [];
    for (const k of tRaw) {
      const n = THREAT_NAMES[k.cls];
      if (n === 'pistol' || n === 'knife') {
        threats.push({ ...k, label: n === 'pistol' ? 'Gun' : 'Knife', level: 3, src: 't' });
      } else if (n !== 'smartphone') {
        dets.push({ ...k, label: { purse: 'Wallet', banknote: 'Cash', card: 'Card' }[n], level: 0, src: 't' });
      } else dets.push({ ...k, label: 'Mobile Phone', level: 0, src: 't' });
    }
    for (const k of oRaw) {
      const n = COCO[k.cls];
      if (n === 'knife') threats.push({ ...k, label: 'Knife', level: 3, src: 'o' });
      else if (CAUTION[n]) dets.push({ ...k, label: CAUTION[n], level: 1, src: 'o' });
      else dets.push({ ...k, label: titleCase(n), level: 0, src: 'o' });
    }
    // a threat is dropped if the object model is much more sure the same box is a harmless object (phone, remote ...)
    const keptThreats = [];
    threats.sort((a, b) => b.score - a.score);
    for (const t of threats) {
      if (keptThreats.some((k) => k.label === t.label && iou(k, t) > 0.35)) continue;
      const harmless = dets.find((d) => d.label !== 'Person' && d.level === 0 && iou(d, t) > 0.5 && d.score > t.score + 0.2);
      if (harmless) continue;
      keptThreats.push(t);
    }
    // remove harmless boxes that sit on a weapon, and duplicates from the two models
    const kept = [];
    dets.sort((a, b) => b.score - a.score);
    for (const d of dets) {
      if (d.label !== 'Person' && keptThreats.some((t) => iou(d, t) > 0.45 || interOver(d, t) > 0.6)) continue;
      if (kept.some((k) => k.label === d.label && iou(k, d) > 0.5)) continue;
      kept.push(d);
    }
    // armed person linking: weapon inside (or touching) a person box
    const persons = kept.filter((d) => d.label === 'Person');
    for (const t of keptThreats) {
      let best = null, bestScore = 0;
      const cx = (t.x1 + t.x2) / 2, cy = (t.y1 + t.y2) / 2;
      for (const p of persons) {
        const pw = p.x2 - p.x1, ph = p.y2 - p.y1;
        const grown = { x1: p.x1 - pw * 0.15, y1: p.y1 - ph * 0.05, x2: p.x2 + pw * 0.15, y2: p.y2 + ph * 0.05 };
        let sc = interOver(t, grown);
        if (cx >= grown.x1 && cx <= grown.x2 && cy >= grown.y1 && cy <= grown.y2) sc = Math.max(sc, 0.5);
        if (sc > bestScore) { bestScore = sc; best = p; }
      }
      if (best && bestScore >= 0.3) { best.armed = true; best.weapon = t.label; t.owner = best; }
    }
    S.threatDets = keptThreats;
    S.dets = kept.concat(keptThreats);
    const counts = {};
    for (const k of S.dets) {
      const key = k.armed ? 'Armed Person' : k.label;
      if (!counts[key]) counts[key] = { n: 0, level: k.armed ? 3 : k.level, colour: k.armed || k.level === 3 ? C.red : k.level === 1 ? C.amber : colourFor(k.label) };
      counts[key].n++;
    }
    S.counts = counts;
  }

  // ================= THREAT DECISION + ALARM =================
  function updateThreat(now) {
    const sens = SENS[selSens.value];
    const top = S.threatDets[0] || null;
    S.top = top;
    S.caution = S.dets.find((d) => d.level === 1) || null;
    S.history.push(!!top);
    while (S.history.length > sens.of) S.history.shift();
    const hits = S.history.reduce((n, v) => n + (v ? 1 : 0), 0);
    if (top) S.lastHit = now;
    if (S.armed && !S.alarm && hits >= sens.need && top) startAlarm(now, top);
    else if (S.alarm) {
      if (top && S.currentIncident && top.score > S.currentIncident.conf) {
        S.currentIncident.conf = top.score; S.currentIncident.label = top.label; renderIncidents();
      }
      if (now - S.lastHit > ALARM_HOLD_MS && now - S.alarmStart > SIREN_MIN_MS) endAlarm(false);
    }
    updateStatus();
  }

  function startAlarm(now, top) {
    S.alarm = true; S.alarmStart = now;
    document.body.classList.add('alarm');
    if (!S.muted) siren.start(+vol.value / 100);
    if (navigator.vibrate) try { navigator.vibrate([400, 200, 400, 200, 400]); } catch (e) { /* ignore */ }
    const newOne = !S.currentIncident || now - S.lastAlarmEnd > NEW_INCIDENT_GAP_MS;
    if (newOne) S.wantIncident = { label: top.label, conf: top.score, armedPerson: !!top.owner };
  }

  function endAlarm(silent) {
    if (S.alarm) S.lastAlarmEnd = performance.now();
    S.alarm = false;
    document.body.classList.remove('alarm');
    siren.stop();
    if (silent) S.history = [];
  }

  // ================= MAIN LOOP =================
  function sourceReady() {
    if (S.source === 'camera') return video.readyState >= 2;
    if (S.fileKind === 'video') return fileVideo.readyState >= 2;
    return !!S.fileImg;
  }
  function loop() {
    if (!S.running) { S.loopOn = false; return; }
    requestAnimationFrame(loop);
    const w = view.width, h = view.height;
    if (!S.paused && sourceReady()) {
      const src = S.source === 'camera' ? video : S.fileKind === 'video' ? fileVideo : S.fileImg;
      fctx.save();
      if (chkMirror.checked) { fctx.translate(w, 0); fctx.scale(-1, 1); }
      fctx.drawImage(src, 0, 0, w, h);
      fctx.restore();
      if (!S.busy) detect();
    }
    ctx.drawImage(frameCanvas, 0, 0);
    const lay = layout(w, h);
    if (chkPrivacy.checked) applyPrivacy();
    for (const k of S.dets) if (k.label === 'Person') drawDetection(k, lay);
    for (const k of S.dets) if (k.label !== 'Person') drawDetection(k, lay);
    drawHud(lay);
    const now = performance.now();
    // evidence: keep a rolling buffer of what is on screen
    if (!S.paused && now - S.lastRing >= 1000 / CLIP_FPS) { S.lastRing = now; pushRing(); }
    if (S.wantIncident) { const inc = S.wantIncident; S.wantIncident = null; createIncident(inc); }
    if (S.wantShot) { S.wantShot = false; saveScreenshot(); }    // saved BEFORE toast / PAUSED are drawn
    if (S.paused) drawPaused(lay);
    if (now < S.toastUntil) drawToast(lay, S.toast);
    if (now - (S.lastSide || 0) > 250) { S.lastSide = now; renderSide(); }
  }

  // ================= PRIVACY (pixelate faces of people who are not armed) =================
  function applyPrivacy() {
    for (const p of S.dets) {
      if (p.label !== 'Person' || p.armed) continue;
      const x = Math.max(0, Math.round(p.x1)), y = Math.max(0, Math.round(p.y1));
      const w = Math.round(p.x2 - p.x1), h = Math.round(Math.min(p.y2 - p.y1, (p.x2 - p.x1) * 1.3, (p.y2 - p.y1) * 0.45));
      if (w < 4 || h < 4) continue;
      const bw = Math.max(1, Math.round(w / 14)), bh = Math.max(1, Math.round(h / 14));
      pixCanvas.width = bw; pixCanvas.height = bh;
      pctx.imageSmoothingEnabled = true;
      pctx.drawImage(frameCanvas, x, y, w, h, 0, 0, bw, bh);
      ctx.save(); ctx.imageSmoothingEnabled = false;
      ctx.drawImage(pixCanvas, 0, 0, bw, bh, x, y, w, h);
      ctx.restore();
    }
  }

  // ================= EVIDENCE (snapshot + 10 second clip) =================
  function pushRing() {
    const n = CLIP_PRE_S * CLIP_FPS;
    const ch = Math.round(CLIP_W * view.height / view.width);
    let c = S.ring[S.ringIdx];
    if (!c || c.width !== CLIP_W || c.height !== ch) { c = document.createElement('canvas'); c.width = CLIP_W; c.height = ch; S.ring[S.ringIdx] = c; }
    c.getContext('2d').drawImage(view, 0, 0, CLIP_W, ch);
    S.ringIdx = (S.ringIdx + 1) % n;
    if (S.post) {
      const pc = document.createElement('canvas'); pc.width = CLIP_W; pc.height = ch;
      pc.getContext('2d').drawImage(view, 0, 0, CLIP_W, ch);
      S.post.frames.push(pc);
      if (S.post.frames.length >= CLIP_POST_S * CLIP_FPS) { const p = S.post; S.post = null; encodeClip(p.inc, p.frames); }
    }
  }

  function createIncident(info) {
    const d = new Date();
    const inc = { id: S.incidents.length + 1, time: d, label: info.label, conf: info.conf, armedPerson: info.armedPerson,
      snapshot: view.toDataURL('image/jpeg', 0.85), clip: null, clipState: 'recording' };
    S.incidents.unshift(inc);
    S.currentIncident = inc;
    // frames from before the alert, oldest first
    const n = CLIP_PRE_S * CLIP_FPS, pre = [];
    for (let i = 0; i < n; i++) { const c = S.ring[(S.ringIdx + i) % n]; if (c) pre.push(cloneCanvas(c)); }
    if (!window.MediaRecorder || !HTMLCanvasElement.prototype.captureStream) inc.clipState = 'unsupported';
    else if (S.post) inc.clipState = 'busy';
    else S.post = { inc, frames: pre };
    renderIncidents();
  }
  function cloneCanvas(c) { const n = document.createElement('canvas'); n.width = c.width; n.height = c.height; n.getContext('2d').drawImage(c, 0, 0); return n; }

  function pickMime() {
    const types = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'];
    return types.find((t) => MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(t)) || '';
  }
  function encodeClip(inc, frames) {
    if (!frames.length) { inc.clipState = 'failed'; renderIncidents(); return; }
    inc.clipState = 'encoding'; renderIncidents();
    const c = document.createElement('canvas'); c.width = frames[0].width; c.height = frames[0].height;
    const cx = c.getContext('2d'); cx.drawImage(frames[0], 0, 0);
    let rec, chunks = [];
    try {
      const stream = c.captureStream(CLIP_FPS);
      const mime = pickMime();
      rec = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 1500000 } : undefined);
    } catch (e) { inc.clipState = 'failed'; renderIncidents(); return; }
    rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
    rec.onstop = () => {
      inc.clip = new Blob(chunks, { type: rec.mimeType || 'video/webm' });
      inc.clipState = inc.clip.size ? 'ready' : 'failed';
      renderIncidents();
    };
    rec.start();
    let i = 0;
    const step = () => {
      if (i >= frames.length) { setTimeout(() => rec.state !== 'inactive' && rec.stop(), 150); return; }
      cx.drawImage(frames[i++], 0, 0);
      setTimeout(step, 1000 / CLIP_FPS);
    };
    step();
  }

  // ================= SIREN (Web Audio, no sound file needed) =================
  const siren = (() => {
    let ac = null, nodes = null;
    function unlock() {
      try {
        if (!ac) ac = new (window.AudioContext || window.webkitAudioContext)();
        if (ac.state === 'suspended') ac.resume();
      } catch (e) { /* audio not available */ }
    }
    function curve(k) {
      const n = 1024, c = new Float32Array(n);
      for (let i = 0; i < n; i++) { const x = (i * 2) / n - 1; c[i] = ((1 + k) * x) / (1 + k * Math.abs(x)); }
      return c;
    }
    function start(volume) {
      unlock();
      if (!ac || nodes) { if (nodes) nodes.master.gain.setTargetAtTime(volume, ac.currentTime, 0.02); return; }
      const t = ac.currentTime;
      const master = ac.createGain(); master.gain.value = 0;
      const comp = ac.createDynamicsCompressor();
      comp.threshold.value = -8; comp.knee.value = 4; comp.ratio.value = 6; comp.attack.value = 0.003; comp.release.value = 0.1;
      const shaper = ac.createWaveShaper(); shaper.curve = curve(30); shaper.oversample = '4x';
      const pre = ac.createGain(); pre.gain.value = 0.7;
      // two horns sweeping up and down (wail), slightly detuned for a harsh police tone
      const o1 = ac.createOscillator(), o2 = ac.createOscillator();
      o1.type = 'sawtooth'; o2.type = 'square';
      o1.frequency.value = 950; o2.frequency.value = 955;
      const lfo = ac.createOscillator(); lfo.type = 'triangle'; lfo.frequency.value = 1.6;
      const depth = ac.createGain(); depth.gain.value = 430;
      lfo.connect(depth); depth.connect(o1.frequency); depth.connect(o2.frequency);
      const g2 = ac.createGain(); g2.gain.value = 0.6;
      o1.connect(pre); o2.connect(g2); g2.connect(pre);
      pre.connect(shaper); shaper.connect(comp); comp.connect(master); master.connect(ac.destination);
      o1.start(t); o2.start(t); lfo.start(t);
      master.gain.setTargetAtTime(volume, t, 0.02);
      nodes = { master, oscs: [o1, o2, lfo] };
    }
    function stop() {
      if (!ac || !nodes) return;
      const n = nodes; nodes = null;
      const t = ac.currentTime;
      n.master.gain.setTargetAtTime(0, t, 0.05);
      n.oscs.forEach((o) => { try { o.stop(t + 0.4); } catch (e) { /* already stopped */ } });
    }
    function setVolume(v) { if (ac && nodes) nodes.master.gain.setTargetAtTime(v, ac.currentTime, 0.02); }
    return { unlock, start, stop, setVolume, get on() { return !!nodes; } };
  })();

  // ================= SIDE PANEL + STATUS =================
  function updateStatus() {
    const pill = $('pill'), pt = $('pill-text'), st = $('threat-state'), det = $('threat-detail'), fill = $('meter-fill');
    let cls, text, state, detail, meter;
    if (!S.running) { cls = 'off'; text = 'SYSTEM OFF'; state = 'OFFLINE'; detail = 'Start the camera or Demo mode to begin scanning.'; meter = 0; }
    else if (S.alarm) {
      const t = S.top || S.currentIncident || { label: 'Weapon', score: 0 };
      cls = 'danger'; text = 'THREAT DETECTED'; state = 'DANGER';
      detail = `${t.label}${t.score ? ' ' + Math.round(t.score * 100) + '%' : ''}${t.owner ? ' · armed person' : ''}`;
      meter = 100;
    } else if (S.top) {
      cls = 'caution'; text = S.armed ? 'VERIFYING…' : 'WEAPON (DISARMED)'; state = S.armed ? 'CHECKING' : 'DANGER';
      detail = `${S.top.label} ${Math.round(S.top.score * 100)}% · ${S.armed ? 'confirming over several frames' : 'system disarmed, no siren'}`;
      meter = 55 + 30 * S.top.score;
    } else if (S.caution) {
      cls = 'caution'; text = S.armed ? 'ARMED · CAUTION' : 'DISARMED'; state = 'CAUTION';
      detail = `${S.caution.label} in view (not counted as a weapon)`; meter = 45;
    } else {
      cls = S.armed ? 'safe' : 'off'; text = S.armed ? 'ARMED · SCANNING' : 'DISARMED'; state = 'SAFE';
      detail = S.paused ? 'Paused' : 'No weapon in view'; meter = 8;
    }
    pill.className = 'pill ' + cls; pt.textContent = text;
    st.className = cls === 'danger' ? 'danger' : cls === 'caution' ? 'caution' : cls === 'off' && !S.running ? 'off' : 'safe';
    if (state === 'DANGER') st.className = 'danger';
    st.textContent = state; det.textContent = detail; fill.style.width = meter + '%';
  }

  function renderSide() {
    const ul = $('objlist');
    const rows = Object.entries(S.counts).sort((a, b) => b[1].level - a[1].level || b[1].n - a[1].n || a[0].localeCompare(b[0]));
    $('obj-total').textContent = rows.reduce((n, r) => n + r[1].n, 0);
    const html = rows.length ? rows.map(([n, v]) => `<li class="t${v.level}"><i style="background:${v.colour}"></i>${esc(n)}<b>${v.n}</b></li>`).join('')
      : `<li class="empty">${S.running ? 'Scanning…' : 'Nothing yet'}</li>`;
    if (ul.innerHTML !== html) ul.innerHTML = html;
  }
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const stamp = (d) => { const p = (n) => String(n).padStart(2, '0'); return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`; };

  function renderIncidents() {
    const ul = $('incidents');
    btnReport.disabled = !S.incidents.length;
    if (!S.incidents.length) { ul.innerHTML = '<li class="empty">No incidents. Alerts with a snapshot and a 10 second evidence clip appear here.</li>'; return; }
    ul.innerHTML = '';
    for (const inc of S.incidents) {
      const li = document.createElement('li');
      const clipTxt = { recording: 'Recording clip…', encoding: 'Saving clip…', failed: 'Clip failed', unsupported: 'Clip not supported', busy: 'Clip skipped' }[inc.clipState];
      li.innerHTML = `<img alt="Snapshot of incident ${inc.id}" src="${inc.snapshot}">
        <div><div class="t">#${inc.id} ${esc(inc.label.toUpperCase())} ${Math.round(inc.conf * 100)}%</div>
        <div class="m">${inc.time.toLocaleTimeString()} · ${inc.time.toLocaleDateString()}<br>${inc.armedPerson ? 'Armed person detected' : 'Weapon in view'}</div>
        <div class="a"><a class="btn" download="threatscan_incident${inc.id}_${stamp(inc.time)}.jpg" href="${inc.snapshot}">Photo</a>
        ${inc.clipState === 'ready' ? `<a class="btn" data-clip="${inc.id}" href="#">Clip</a>` : `<span class="m">${clipTxt || ''}</span>`}</div></div>`;
      li.querySelector('img').onclick = () => { $('dlg-img').src = inc.snapshot; $('dlg').showModal(); };
      const a = li.querySelector('[data-clip]');
      if (a) a.onclick = (e) => { e.preventDefault(); download(inc.clip, `threatscan_incident${inc.id}_${stamp(inc.time)}.${inc.clip.type.includes('mp4') ? 'mp4' : 'webm'}`); };
      ul.appendChild(li);
    }
  }

  function download(blob, name) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }

  function exportReport() {
    const rows = S.incidents.slice().reverse().map((i) => `<tr><td>#${i.id}</td><td>${i.time.toLocaleString()}</td><td>${esc(i.label)}</td><td>${Math.round(i.conf * 100)}%</td><td>${i.armedPerson ? 'Yes' : 'No'}</td><td><img src="${i.snapshot}" width="320"></td></tr>`).join('');
    const html = `<!DOCTYPE html><html><head><meta charset="utf-8"><title>THREAT SCAN AI incident report</title><style>body{font:15px Segoe UI,Arial,sans-serif;margin:24px;color:#111}h1{margin:0 0 4px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbb;padding:6px;text-align:left;vertical-align:top}th{background:#eee}</style></head><body><h1>THREAT SCAN AI · Incident report</h1><p>Generated ${new Date().toLocaleString()} · ${S.incidents.length} incident(s) · Sensitivity: ${selSens.value}</p><table><tr><th>#</th><th>Time</th><th>Weapon</th><th>Confidence</th><th>Armed person</th><th>Snapshot</th></tr>${rows}</table><p style="color:#666">Automatic detections. Please verify each incident.</p></body></html>`;
    download(new Blob([html], { type: 'text/html' }), `threatscan_report_${stamp(new Date())}.html`);
  }

  function saveScreenshot() {
    view.toBlob((blob) => { if (blob) download(blob, `threatscan_${stamp(new Date())}.png`); }, 'image/png');
    toast('Screenshot saved');
  }
  function toast(msg) { S.toast = msg; S.toastUntil = performance.now() + 2000; }

  // ================= DRAWING =================
  function layout(w, h) {
    // bigger HUD when the video is shown small (phones), so the text stays readable
    const shown = view.clientWidth || w;
    const s = Math.max(0.55, Math.min(w / 1280, h / 720)) * Math.min(2.2, Math.max(1, (w / shown) * 0.55));
    const m = 10 * s, titleH = 50 * s;
    const title = [m, m, w - m, m + titleH];
    return { w, h, s, m, title, counter: [m, title[3] + m, h - m] };
  }
  const font = (px, fam = FONT_HUD, wt = 600) => `${wt} ${Math.round(px)}px ${fam}`;
  function text(str, x, y, colour, f, outline = true) {
    ctx.font = f; ctx.textBaseline = 'alphabetic';
    if (outline) { ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(0,0,0,0.85)'; ctx.lineJoin = 'round'; ctx.strokeText(str, x, y); }
    ctx.fillStyle = colour; ctx.fillText(str, x, y);
  }
  const tw = (str, f) => { ctx.font = f; return ctx.measureText(str).width; };
  function panel(x1, y1, x2, y2, border = C.cyan, bg = C.panel, lw = 1) {
    ctx.fillStyle = bg; ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    if (border) { ctx.lineWidth = lw; ctx.strokeStyle = border; ctx.strokeRect(x1 + 0.5, y1 + 0.5, x2 - x1 - 1, y2 - y1 - 1); }
  }
  const flashOn = () => Math.floor(performance.now() / 300) % 2 === 0;

  function drawDetection(k, lay) {
    const s = lay.s, danger = k.level === 3 || k.armed;
    const col = danger ? C.red : k.level === 1 ? C.amber : colourFor(k.label);
    const x1 = Math.round(k.x1), y1 = Math.round(k.y1), x2 = Math.round(k.x2), y2 = Math.round(k.y2);
    ctx.lineWidth = danger ? Math.max(2, 3 * s) : Math.max(1, s); ctx.strokeStyle = col;
    if (k.armed) ctx.setLineDash([10 * s, 6 * s]);
    ctx.strokeRect(x1 + 0.5, y1 + 0.5, x2 - x1, y2 - y1);
    ctx.setLineDash([]);
    if (k.level === 3) { ctx.fillStyle = flashOn() ? 'rgba(255,42,42,0.22)' : 'rgba(255,42,42,0.08)'; ctx.fillRect(x1, y1, x2 - x1, y2 - y1); }
    const L = Math.max(4, Math.min((danger ? 28 : 22) * s, (x2 - x1) * 0.3, (y2 - y1) * 0.3));
    ctx.lineWidth = Math.max(2, (danger ? 5 : 3) * s); ctx.lineCap = 'square';
    ctx.beginPath();
    [[x1, y1, 1, 1], [x2, y1, -1, 1], [x1, y2, 1, -1], [x2, y2, -1, -1]].forEach(([x, y, sx, sy]) => {
      ctx.moveTo(x + sx * L, y); ctx.lineTo(x, y); ctx.lineTo(x, y + sy * L);
    });
    ctx.stroke(); ctx.lineCap = 'butt';
    let label;
    if (k.level === 3) label = `⚠ ${k.label.toUpperCase()} ${Math.round(k.score * 100)}%`;
    else if (k.armed) label = `ARMED PERSON · ${k.weapon.toUpperCase()}`;
    else label = `${k.label} ${Math.round(k.score * 100)}%`;
    const f = font((danger ? 18 : 16) * s, FONT_HUD, danger ? 700 : 600), pad = 4 * s, lh = (danger ? 18 : 16) * s + 2 * pad;
    const w = tw(label, f) + 2 * pad;
    const lx = Math.min(Math.max(0, x1), Math.max(0, lay.w - w));
    let ly2 = y1;
    if (ly2 - lh < lay.title[3]) ly2 = Math.max(y1, lay.title[3]) + lh;   // keep it visible under the title bar
    ctx.fillStyle = col; ctx.fillRect(lx, ly2 - lh, w, lh);
    const dark = !danger && k.level !== 1 ? isLight(col) : k.level === 1;
    text(label, lx + pad, ly2 - pad - 3 * s, danger ? '#fff' : dark ? '#000' : '#fff', f, false);
  }
  function isLight(rgb) {
    const m = rgb.match(/\d+/g); if (!m) return true;
    return 0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2] > 140;
  }

  function drawTitleBar(lay) {
    const [x1, y1, x2, y2] = lay.title, s = lay.s, bh = y2 - y1, cy = y1 + bh / 2;
    const alarm = S.alarm;
    panel(x1, y1, x2, y2, alarm ? C.red : C.cyan, alarm ? 'rgba(70,0,0,0.75)' : C.panel, alarm ? 2 : 1);
    const status = S.paused ? 'PAUSED' : S.alarm ? 'ALERT' : S.armed ? 'ARMED' : 'LIVE';
    const sc = S.paused ? '#ffd000' : S.alarm ? C.red : C.green;
    const fs = font(17 * s, FONT_HUD, 700);
    if (!S.alarm || flashOn()) { ctx.fillStyle = sc; ctx.beginPath(); ctx.arc(x1 + 14 * s, cy, 5 * s, 0, Math.PI * 2); ctx.fill(); }
    text(status, x1 + 25 * s, cy + 6 * s, sc, fs);
    const left = 25 * s + tw('PAUSED', fs);
    const right = tw('FPS: 000.0', font(18 * s)) + 28 * s;
    const side = Math.max(left, right) + 12 * s;
    const title = 'THREAT SCAN AI';
    let size = 25 * s, f;
    do { f = font(size, FONT_TITLE, 800); size -= 1; } while (size > 9 && tw(title, f) > (x2 - x1) - 2 * side);
    const w = tw(title, f), tx = x1 + ((x2 - x1) - w) / 2;
    ctx.save(); ctx.shadowColor = alarm ? C.red : C.cyan; ctx.shadowBlur = 10 * s;
    text(title, tx, cy + size * 0.38, alarm ? '#ff6b6b' : C.cyan, f, false);
    ctx.restore();
  }

  function drawFps(lay) {
    const [, y1, x2, y2] = lay.title, s = lay.s;
    const f = font(18 * s), t = `FPS: ${S.fps.toFixed(1).padStart(5, ' ')}`;
    const pad = 8 * s, bx2 = x2 - 8 * s, bx1 = bx2 - tw('FPS: 000.0', f) - 2 * pad;
    panel(bx1, y1 + 8 * s, bx2, y2 - 8 * s, C.green, 'rgba(8,12,20,0.5)');
    text(t, bx1 + pad, (y1 + y2) / 2 + 6 * s, C.green, f);
  }

  function drawCounter(lay) {
    const s = lay.s, [x1, top, bottom] = lay.counter;
    const hf = font(15 * s, FONT_HUD, 700), rf = font(16 * s);
    const rowH = 24 * s, pad = 10 * s, sw = 10 * s;
    let rows = Object.entries(S.counts).sort((a, b) => b[1].level - a[1].level || b[1].n - a[1].n || a[0].localeCompare(b[0]));
    const total = rows.reduce((n, r) => n + r[1].n, 0);
    const avail = bottom - top - (S.alarm ? 120 * s : 0);
    const maxRows = Math.max(0, Math.floor((avail - (2 * pad + 2 * rowH + 6 * s)) / rowH));
    let hidden = 0;
    if (rows.length > maxRows) { const keep = Math.max(0, maxRows - 1); hidden = rows.length - keep; rows = rows.slice(0, keep); }
    const lines = rows.map(([n, v]) => `${n}: ${v.n}`);
    const extra = rows.length ? (hidden ? [`+${hidden} more`] : []) : ['Scanning…'];
    const all = lines.concat(extra);
    const width = Math.min(Math.max(tw('OBJECTS IN VIEW', hf), tw(`TOTAL: ${total}`, rf),
      ...lines.map((t) => tw(t, rf) + sw + 8 * s), ...extra.map((t) => tw(t, rf))) + 2 * pad, lay.w * 0.36);
    const y2 = Math.min(top + pad + rowH + 6 * s + all.length * rowH + rowH + pad, bottom);
    if (y2 - top < rowH * 2) return;
    panel(x1, top, x1 + width, y2);
    let y = top + pad + rowH * 0.7;
    text('OBJECTS IN VIEW', x1 + pad, y, C.cyan, hf);
    y += 8 * s;
    ctx.strokeStyle = C.cyan; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x1 + pad, y); ctx.lineTo(x1 + width - pad, y); ctx.stroke();
    all.forEach((t, i) => {
      y += rowH;
      if (i < rows.length) {
        const v = rows[i][1];
        ctx.fillStyle = v.colour; ctx.fillRect(x1 + pad, y - sw - 2 * s, sw, sw);
        text(t, x1 + pad + sw + 8 * s, y, v.level === 3 ? '#ff6b6b' : v.level === 1 ? C.amber : C.white, rf);
      } else text(t, x1 + pad, y, C.grey, rf);
    });
    text(`TOTAL: ${total}`, x1 + pad, y + rowH, C.green, font(16 * s, FONT_HUD, 700));
  }

  function drawAlarm(lay) {
    if (!S.alarm && !(S.top && !S.armed)) return;
    const s = lay.s, on = flashOn();
    if (S.alarm) {
      // red frame around the whole view
      ctx.lineWidth = 10 * s; ctx.strokeStyle = on ? 'rgba(255,42,42,0.95)' : 'rgba(255,42,42,0.35)';
      ctx.strokeRect(5 * s, 5 * s, lay.w - 10 * s, lay.h - 10 * s);
    }
    const t = S.top || S.currentIncident;
    const line1 = S.alarm ? '⚠ THREAT DETECTED ⚠' : 'WEAPON IN VIEW (SYSTEM DISARMED)';
    const line2 = t ? `${t.label.toUpperCase()}${t.score ? ' ' + Math.round(t.score * 100) + '%' : ''}${t.owner ? '  ·  ARMED PERSON' : ''}` : '';
    const f1 = font(30 * s, FONT_TITLE, 800), f2 = font(22 * s, FONT_HUD, 700);
    const w = Math.max(tw(line1, f1), tw(line2, f2)) + 48 * s;
    const bh = 92 * s, x1 = (lay.w - w) / 2, y2 = lay.h - 22 * s, y1 = y2 - bh;
    panel(x1, y1, x1 + w, y2, C.red, on ? 'rgba(150,0,0,0.85)' : 'rgba(70,0,0,0.85)', Math.max(2, 3 * s));
    ctx.save(); ctx.shadowColor = C.red; ctx.shadowBlur = 14 * s;
    text(line1, (lay.w - tw(line1, f1)) / 2, y1 + 40 * s, '#fff', f1, false);
    ctx.restore();
    text(line2, (lay.w - tw(line2, f2)) / 2, y1 + 74 * s, '#ffd0d0', f2, false);
  }

  function drawToast(lay, msg) {
    const s = lay.s, f = font(19 * s), w = tw(msg, f), pad = 12 * s;
    const y1 = lay.title[3] + lay.m, x1 = (lay.w - w) / 2 - pad;
    panel(x1, y1, x1 + w + 2 * pad, y1 + 19 * s + 2 * pad, C.green, 'rgba(8,12,20,0.8)');
    text(msg, x1 + pad, y1 + pad + 15 * s, C.green, f);
  }

  function drawPaused(lay) {
    const s = lay.s, f = font(60 * s, FONT_TITLE, 800), w = tw('PAUSED', f), pad = 26 * s;
    const bh = 60 * s + 2 * pad, x1 = (lay.w - w) / 2 - pad, y1 = (lay.h - bh) / 2;
    panel(x1, y1, x1 + w + 2 * pad, y1 + bh, C.cyan, 'rgba(8,12,20,0.72)', Math.max(2, 2 * s));
    ctx.save(); ctx.shadowColor = C.cyan; ctx.shadowBlur = 16 * s;
    text('PAUSED', (lay.w - w) / 2, y1 + pad + 48 * s, C.cyan, f, false);
    ctx.restore();
  }

  function drawHud(lay) { drawTitleBar(lay); drawFps(lay); drawCounter(lay); drawAlarm(lay); }

  // ================= CONTROLS =================
  function togglePause() {
    if (!S.running) return;
    S.paused = !S.paused;
    if (S.paused) { endAlarm(true); if (S.fileKind === 'video') fileVideo.pause(); }
    else { S.lastDet = 0; if (S.source === 'file' && S.fileKind === 'video') fileVideo.play().catch(() => {}); }
    updateButtons(); updateStatus();
  }
  function toggleArm() {
    S.armed = !S.armed;
    if (!S.armed) endAlarm(true);
    updateButtons(); updateStatus();
    toast(S.armed ? 'System ARMED' : 'System DISARMED');
  }
  function toggleMute() {
    S.muted = !S.muted;
    if (S.muted) siren.stop(); else if (S.alarm) siren.start(+vol.value / 100);
    updateButtons();
  }
  function screenshot() { if (S.running) S.wantShot = true; }

  window.addEventListener('keydown', (e) => {
    if (e.target && /^(SELECT|INPUT|TEXTAREA)$/.test(e.target.tagName)) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === 's') { e.preventDefault(); screenshot(); }
    else if (k === 'p') { e.preventDefault(); togglePause(); }
    else if (k === 'm') { e.preventDefault(); toggleMute(); }
    else if (k === 'a') { e.preventDefault(); toggleArm(); }
    else if (k === 'q' || k === 'escape') { if (S.running && !$('dlg').open) { e.preventDefault(); stopSystem(); } }
  });
  btnStart.addEventListener('click', () => (S.running ? stopSystem() : startCamera()));
  btnShot.addEventListener('click', screenshot);
  btnPause.addEventListener('click', togglePause);
  btnArm.addEventListener('click', toggleArm);
  btnMute.addEventListener('click', () => { siren.unlock(); toggleMute(); });
  btnDemo.addEventListener('click', pickFile);
  btnReport.addEventListener('click', exportReport);
  fileInput.addEventListener('change', () => { const f = fileInput.files && fileInput.files[0]; if (f) startFile(f); });
  vol.addEventListener('input', () => siren.setVolume(+vol.value / 100));
  $('btn-test-siren').addEventListener('click', () => {
    if (siren.on) return;
    siren.start(+vol.value / 100);
    setTimeout(() => { if (!S.alarm) siren.stop(); }, 2000);
  });
  selRes.addEventListener('change', () => { if (S.running && S.source === 'camera') { S.running = false; startCamera(); } });
  selCam.addEventListener('change', () => { if (S.running && S.source === 'camera') { S.running = false; startCamera(); } });
  selSens.addEventListener('change', () => { S.history = []; });
  try { selEngine.value = localStorage.getItem('tsai-engine') || 'cpu'; } catch (e) { /* ignore */ }
  selEngine.addEventListener('change', () => {
    try { localStorage.setItem('tsai-engine', selEngine.value); } catch (e) { /* ignore */ }
    location.reload();   // the AI engine is chosen when the page loads
  });
  selModel.addEventListener('change', async () => {
    if (!S.running) return;
    const wasCam = S.source === 'camera';
    S.running = false;
    if (!(await loadModels())) return;
    hideOverlay(); S.running = true; S.objDets = [];
    if (!S.loopOn) { S.loopOn = true; requestAnimationFrame(loop); }
    toast(`Object model: ${selModel.value === 'fast' ? 'Fast' : 'Accurate'}`);
    if (!wasCam) { /* file keeps playing */ }
  });

  // drag and drop a file onto the video area
  const stageEl = $('stage');
  stageEl.addEventListener('dragover', (e) => { e.preventDefault(); });
  stageEl.addEventListener('drop', (e) => { e.preventDefault(); const f = e.dataTransfer.files && e.dataTransfer.files[0]; if (f) startFile(f); });

  // ================= OFFLINE (service worker) + INSTALL =================
  const netState = $('net-state');
  function setNet(t, ok) { netState.textContent = t; netState.style.color = ok ? '' : 'var(--amber)'; }
  async function registerSW() {
    if (!('serviceWorker' in navigator)) { setNet('not supported', false); return; }
    try {
      const hadController = !!navigator.serviceWorker.controller;
      navigator.serviceWorker.addEventListener('controllerchange', () => {
        // a new version of the site was just installed: load it once, but never in the middle of a scan
        if (hadController && !S.running && !S.reloading) { S.reloading = true; location.reload(); }
      });
      await navigator.serviceWorker.register('sw.js');
      if (!navigator.serviceWorker.controller) {
        // first visit: wait (max 4 s) until the worker controls the page, so the models are saved while they download
        await new Promise((res) => { navigator.serviceWorker.addEventListener('controllerchange', res, { once: true }); setTimeout(res, 4000); });
      }
      refreshNet();
    } catch (e) { console.warn('Service worker failed', e); setNet('unavailable', false); }
  }
  async function refreshNet() {
    try {
      const have = await Promise.all([MODELS.threat.url, MODELS.fast.url].map((u) => caches.match(u).then(Boolean)));
      if (have.every(Boolean)) setNet(navigator.onLine ? 'ready ✓' : 'running offline ✓', true);
      else setNet(navigator.onLine ? 'saved after first start' : 'offline, not saved yet', false);
    } catch (e) { setNet('unavailable', false); }
  }
  window.addEventListener('online', refreshNet);
  window.addEventListener('offline', refreshNet);
  let installEvt = null;
  window.addEventListener('beforeinstallprompt', (e) => { e.preventDefault(); installEvt = e; $('btn-install').hidden = false; });
  $('btn-install').addEventListener('click', async () => { if (!installEvt) return; installEvt.prompt(); try { await installEvt.userChoice; } catch (e) { /* ignore */ } installEvt = null; $('btn-install').hidden = true; });

  // ================= FIRST SCREEN =================
  view.width = 1280; view.height = 720;
  updateButtons(); updateStatus();
  const demoSample = () => startFile(null, SAMPLES[Math.floor(Math.random() * SAMPLES.length)]);
  const startScreen = () => showOverlay('THREAT SCAN AI', 'Point the camera at the room. When a gun or knife appears, the siren sounds and the incident is saved. Video never leaves this device.', [], 'Start camera', startCamera, 'Try a demo image', demoSample);
  const ready = registerSW();
  const fontsReady = document.fonts && document.fonts.load ? Promise.all([document.fonts.load('800 20px Orbitron'), document.fonts.load('600 20px Rajdhani')]).catch(() => {}) : Promise.resolve();
  Promise.all([ready, fontsReady]).finally(() => { startScreen(); setInterval(refreshNet, 5000); });

  // test hook (used by the automated browser tests only)
  window.__tsai = { S, siren, SENS };
})();
