// Build for Vercel (and local use): copy the site, the ONNX Runtime files and the AI models into public/,
// check the model checksums and write the offline service worker with the list of app files.
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

const OUT = 'public';
const ORT_FILES = [
  'ort.wasm.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm',              // CPU engine
  'ort.webgpu.min.js', 'ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm' // graphics card engine
];
const sha256 = (buf) => crypto.createHash('sha256').update(buf).digest('hex');

function copyDir(src, dst, list, rel = '') {
  fs.mkdirSync(dst, { recursive: true });
  for (const e of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, e.name), d = path.join(dst, e.name), r = rel ? rel + '/' + e.name : e.name;
    if (e.isDirectory()) copyDir(s, d, list, r);
    else { fs.copyFileSync(s, d); list.push(r); }
  }
}

fs.rmSync(OUT, { recursive: true, force: true });
const files = [];
copyDir('src', OUT, files);

const dist = path.join('node_modules', 'onnxruntime-web', 'dist');
fs.mkdirSync(path.join(OUT, 'ort'), { recursive: true });
for (const f of ORT_FILES) fs.copyFileSync(path.join(dist, f), path.join(OUT, 'ort', f));

// models: checked against models/models.json so a broken upload never goes live
const manifest = JSON.parse(fs.readFileSync(path.join('models', 'models.json'), 'utf8'));
fs.mkdirSync(path.join(OUT, 'models'), { recursive: true });
for (const [name, info] of Object.entries(manifest)) {
  const buf = fs.readFileSync(path.join('models', name));
  const sum = sha256(buf);
  if (sum !== info.sha256) throw new Error(`Checksum mismatch for ${name}: ${sum}`);
  fs.writeFileSync(path.join(OUT, 'models', name), buf);
  console.log('Model', name, (buf.length / 1048576).toFixed(1), 'MB ok');
}

// offline service worker: small app files are saved on install, models and engine when first used
const core = [...new Set(['./', 'index.html'].concat(files.filter((f) => f !== 'sw.js')))];
// version changes whenever an app file OR a model changes, so returning visitors get the new files
const version = sha256(Buffer.concat(core.filter((f) => f !== './').map((f) => fs.readFileSync(path.join(OUT, f)))
  .concat([Buffer.from(JSON.stringify(manifest))]))).slice(0, 12);
const sw = fs.readFileSync(path.join(OUT, 'sw.js'), 'utf8')
  .replace('__VERSION__', version).replace('__CORE__', JSON.stringify(core));
fs.writeFileSync(path.join(OUT, 'sw.js'), sw);
console.log('Build done. Version', version, '·', core.length, 'app files');
