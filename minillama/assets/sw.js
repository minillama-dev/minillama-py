/* MiniLlama PWA service worker: network-first shell, never caches API/auth. */
const CACHE_NAME = "minillama-shell-v3";
const STATIC_SHELL = [
  "/",
  "/manifest.json",
  "/favicon.ico",
  "/apple-touch-icon.png",
  "/assets/minillama.png",
  "/assets/icon-192.png",
  "/assets/icon-512.png",
  "/assets/icon-maskable-512.png",
  "/assets/apple-touch-icon.png"
];

const BYPASS_PREFIXES = ["/api/", "/v1/", "/minillama/", "/auth/"];

function isBypassRequest(request, url) {
  if (request.method !== "GET") return true;
  if (url.origin !== self.location.origin) return true;
  if (BYPASS_PREFIXES.some((prefix) => url.pathname.startsWith(prefix))) return true;
  if (url.searchParams.has("token") || url.searchParams.has("pin")) return true;
  if (request.headers.has("Authorization") || request.headers.has("X-MiniLlama-Token")) return true;
  return false;
}

function isCacheableAsset(url) {
  if (url.search) return false;
  return (
    url.pathname.startsWith("/assets/") ||
    url.pathname === "/manifest.json" ||
    url.pathname === "/favicon.ico" ||
    url.pathname === "/apple-touch-icon.png"
  );
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) =>
        Promise.all(
          STATIC_SHELL.map((url) =>
            cache.add(new Request(url, { cache: "reload" })).catch(() => undefined)
          )
        )
      )
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key.startsWith("minillama-") && key !== CACHE_NAME)
            .map((key) => caches.delete(key))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  const url = new URL(request.url);
  if (isBypassRequest(request, url)) return;

  if (isCacheableAsset(url)) {
    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response && response.ok && response.type === "basic") {
            const copy = response.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(request, copy)).catch(() => undefined);
          }
          return response;
        })
        .catch(() => caches.match(request))
    );
    return;
  }

  if (request.mode === "navigate") {
    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response && response.ok && !url.searchParams.has("token") && url.pathname === "/") {
            const copy = response.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put("/", copy)).catch(() => undefined);
          }
          return response;
        })
        .catch(async () => {
          const cached = await caches.match("/");
          if (cached) return cached;
          return new Response(
            "<!doctype html><meta charset=utf-8><title>MiniLlama Offline</title>" +
              "<body style='margin:0;background:#0e1015;color:#eceff4;font-family:system-ui,sans-serif;" +
              "display:grid;place-items:center;height:100vh;text-align:center;padding:24px'>" +
              "<div><h1>MiniLlama is unreachable</h1><p>Check that your computer is awake and on the same Wi-Fi network, then retry.</p></div></body>",
            { status: 503, headers: { "Content-Type": "text/html; charset=utf-8" } }
          );
        })
    );
  }
});
