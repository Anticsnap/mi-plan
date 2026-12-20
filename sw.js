// Con internet usa siempre la versión más nueva; sin señal (o muy lenta), la última guardada.
const CACHE = 'mi-plan-v3';
const FILES = ['./', 'manifest.webmanifest', 'icono-192.png', 'icono-512.png', 'lector.js', 'lector.wasm', 'tabla.js'];
// Motor que lee las tablas nutricionales: versiones fijas, se descarga una vez y queda guardado
const ENGINE = 'mi-plan-motor-1';
const ENGINE_URLS = /^https:\/\/cdn\.jsdelivr\.net\/npm\/(onnxruntime-web@1\.31\.1|@gutenye\/ocr-models@1\.4\.2)\//;

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys()
    .then((ks) => Promise.all(ks.filter((k) => k.startsWith('mi-plan-') && k !== CACHE && k !== ENGINE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method === 'GET' && ENGINE_URLS.test(req.url)) {
    e.respondWith(caches.open(ENGINE).then(async (c) => {
      const saved = await c.match(req.url);
      if (saved) return saved;
      const res = await fetch(req);
      if (res.ok) c.put(req.url, res.clone());
      return res;
    }));
    return;
  }
  // Open Food Facts, Drive y demás sitios externos no pasan por aquí
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  const key = req.mode === 'navigate' ? './' : req;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const saved = await cache.match(key);
    const online = fetch(req).then((res) => {
      if (res.ok) cache.put(key, res.clone());
      return res;
    });
    if (!saved) return online;
    const slow = new Promise((ok) => setTimeout(() => ok(saved), 4000));
    return Promise.race([online.catch(() => saved), slow]);
  })());
});
