/* THREAT SCAN AI service worker: makes the site work without internet.
 * App files are saved when the worker installs. ONNX Runtime and the AI models are saved
 * the first time they are downloaded (cache first), so nothing is downloaded twice.
 */
const VERSION = '__VERSION__';
const CACHE = 'threatscan-' + VERSION;
const CORE = __CORE__;

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(CORE)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
  e.waitUntil((async () => {
    const keep = new Set([CACHE]);
    const old = (await caches.keys()).filter((k) => k.startsWith('threatscan-') && !keep.has(k));
    // move big files (models, AI engine) that did not change into the new cache instead of downloading them again
    const now = await caches.open(CACHE);
    for (const k of old) {
      const c = await caches.open(k);
      for (const req of await c.keys()) {
        if (/\/ort\//.test(req.url) && !(await now.match(req))) {   // models may have changed: never reuse old ones
          const res = await c.match(req);
          if (res) await now.put(req, res);
        }
      }
      await caches.delete(k);
    }
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (req.mode === 'navigate') {
    // page: network first (fresh version when online), saved copy when offline
    e.respondWith(fetch(req).then((res) => {
      if (res.ok) { const copy = res.clone(); caches.open(CACHE).then((c) => c.put('index.html', copy)); }
      return res;
    }).catch(() => caches.match('index.html', { ignoreSearch: true })));
    return;
  }
  // big files that never change (AI models, AI engine, fonts, images): saved copy first, fast and offline
  // app code (app.js, manifest ...): fresh from the internet when online, saved copy when offline,
  // so a new version is used on the very next visit
  const big = /\/(models|ort|fonts|samples|icons)\//.test(url.pathname);
  e.respondWith((async () => {
    if (big) {
      const hit = await caches.match(req, { ignoreSearch: true });
      if (hit) return hit;
    }
    try {
      const res = await fetch(req, big ? undefined : { cache: 'no-cache' });
      if (res.ok && res.status === 200) {
        const copy = res.clone();
        caches.open(CACHE).then((c) => c.put(req, copy));
      }
      return res;
    } catch (err) {
      const hit = await caches.match(req, { ignoreSearch: true });
      if (hit) return hit;
      throw err;
    }
  })());
});
