// GitHub Pages can't send the two headers that let a page use several CPU cores, so this service
// worker adds them to every response. Without them Whisper runs on one core.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (e) => {
  const r = e.request;
  if (r.cache === "only-if-cached" && r.mode !== "same-origin") return;
  e.respondWith(fetch(r).then((res) => {
    if (res.status === 0) return res;
    const headers = new Headers(res.headers);
    headers.set("Cross-Origin-Embedder-Policy", "require-corp");
    headers.set("Cross-Origin-Opener-Policy", "same-origin");
    headers.set("Cross-Origin-Resource-Policy", "cross-origin");
    const empty = [204, 205, 304].includes(res.status);
    return new Response(empty ? null : res.body, { status: res.status, statusText: res.statusText, headers });
  }));
});
