# MiniLlama HTTP API Reference

MiniLlama exposes a unified local HTTP server (default `http://127.0.0.1:11434`, configurable via `minillama config set port <N>`) combining:

1. **OpenAI-compatible inference & image API** (`/v1/*`)
2. **Ollama-compatible API** (`/api/tags`, `/api/chat`, `/api/generate`, `/api/ps`, `/api/version`, `/api/show`)
3. **Media Generation & Persistent Gallery API** (`/api/media/*`)
4. **MiniLlama Control, Engine Updater, Model Puller, Performance & Phone Link API** (`/minillama/*`)

---

## Authentication & Security Model

- **Loopback (`127.0.0.1` / `[::1]`)**:
  - OpenAI, Ollama, Media, Health, and PWA endpoints are open on localhost.
  - Administrative `/minillama/*` endpoints and `DELETE /api/media/gallery/<id>` require:
    - A loopback `Host` header (`127.0.0.1:<port>` or `[::1]:<port>`), **and**
    - Header `X-MiniLlama: 1` (CSRF protection against browser drive-by requests).
- **Phone Link / LAN Mode** (off by default):
  - When enabled (`minillama lan on` or `POST /minillama/lan`), non-loopback requests must authenticate using the LAN access token via any of:
    - Cookie: `minillama_token=<token>` (automatically set on `?token=<token>` or successful 6-digit pairing)
    - Header: `Authorization: Bearer <token>` or `X-MiniLlama-Token: <token>`
    - Query param: `?token=<token>`
  - When `rotation` is `"daily"` (default), tokens auto-rotate every 24 hours / on a new calendar day, invalidating prior cookies until re-paired.
  - Public bootstrap routes allowed while LAN is enabled (for PWA install & re-pairing): `GET /healthz`, `GET /manifest.json`, `GET /sw.js`, `GET /assets/minillama.png`, and `POST /minillama/lan/pair`.
- **Errors**: JSON responses with `{"error": {"message": "...", "type": "minillama_error"}, "message": "..."}`.

---

## Health, Dashboard & PWA

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/healthz` | Returns `{"service": "minillama", "status": "ok", "port": 11434}`. |
| `GET` | `/` | Serves the web dashboard / PWA shell (`text/html`). Supports `?view=chat\|music\|image\|video\|overview\|models\|performance\|engine\|phone`. |
| `GET` | `/manifest.json` | PWA Web App Manifest (`application/manifest+json`). |
| `GET` | `/sw.js` | Service Worker (`application/javascript`, `Service-Worker-Allowed: /`). |
| `GET` | `/assets/minillama.png` | Application icon (`image/png`). |

---

## OpenAI-Compatible API (`/v1/*`)

Any `/v1/*` route (other than `/v1/models` and `/v1/images/generations`) proxies directly to the active inference engine, auto-loading the requested `model` if needed (and freeing ComfyUI VRAM first).

### `GET /v1/models` (or `GET /models`)
Lists local GGUF models in OpenAI format.

### `POST /v1/chat/completions`
Standard OpenAI chat completions (supports `stream: true`, vision `image_url` parts when `mmproj` is present, and `keep_alive: 0` to unload immediately after).

```bash
curl http://127.0.0.1:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "your-model-name",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": false
  }'
```

### `POST /v1/completions`, `POST /v1/embeddings`
Proxied to the running LLM backend.

### `POST /v1/images/generations`
OpenAI-compatible image generation backed by local ComfyUI (`media.start_job`). Automatically unloads any loaded LLM before running ComfyUI.

**Request JSON:**
```json
{
  "prompt": "A cozy cabin in snowy mountains at dusk",
  "model": "optional-sdxl-or-flux-name",
  "negative": "blurry, watermark",
  "n": 1,
  "size": "1024x1024",
  "response_format": "b64_json",
  "steps": 28,
  "cfg": 6.0,
  "seed": 42
}
```
- `n`: `1` to `4` (default `1`).
- `response_format`: `"b64_json"` (default) or `"url"` (returns `/api/media/jobs/<id>/files/<n>`).

**Response (`200`):**
```json
{
  "created": 1796070000,
  "data": [{ "b64_json": "..." }]
}
```

---

## Ollama-Compatible API (`/api/*`)

Drop-in endpoints for tools expecting an Ollama server on port `11434`:

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/version` | Returns `{"version": "0.18.0"}` (configured `ollama_compat_version`). |
| `GET` | `/api/tags` | Lists local GGUF models in Ollama format. |
| `GET` | `/api/ps` | Shows the currently loaded model, VRAM usage, and context length. |
| `POST` | `/api/chat` | Ollama chat completion (streaming or non-streaming; supports `keep_alive`). |
| `POST` | `/api/generate` | Ollama text completion. |
| `POST` | `/api/show` | Model metadata and capabilities (`completion`, `vision`, `tools`). |

---

## Media Generation & Gallery API (`/api/media/*`)

MiniLlama automatically unloads the active LLM via `unload_for_load()` before running any image, video, or music job on ComfyUI.

### `GET /api/media/models`
Optional query: `?type=image|video|music` (or `?kind=`).

Returns ComfyUI availability, discovered models (`image`, `video`, `music`), LoRAs, samplers, schedulers, and defaults:
- `installed`, `running`, `models` (`[{name, file, dir, path, family, kind, gb}]`)
- `samplers` (all 45 ComfyUI samplers), `schedulers` (all 9 ComfyUI schedulers)
- `image_loras`, `default_image_loras`, `video_loras`, `default_video_loras`, `video_loras_by_family`
- `default_image_model`, `default_video_model`, `default_music_model`
- `music_cover_available` (true when SheetSage2 audio encoder is installed), `has_image_upscaler`

### `POST /api/media/upload`
Multipart form-data upload for images (PNG, JPEG, WebP; max 25 MB, validated by magic bytes).
Returns `201`:
```json
{ "id": "a1b2c3d4e5f67890", "name": "a1b2c3d4e5f67890.png", "url": "/api/media/uploads/a1b2c3d4e5f67890", "bytes": 123456 }
```

### `POST /api/media/upload-audio`
Multipart form-data upload for reference audio (`.mp3`, `.wav`, `.flac`, `.ogg`, `.opus`, `.m4a`, `.webm`; max 50 MB).
Returns `201`:
```json
{ "id": "f1e2d3c4b5a67890", "name": "f1e2d3c4b5a67890.mp3", "url": "/api/media/uploads/f1e2d3c4b5a67890", "bytes": 987654, "kind": "audio" }
```

### `GET /api/media/uploads/<id>`
Serves an uploaded image or audio file with `Accept-Ranges: bytes` (`200` / `206`).

### `POST /api/media/generate`
Starts an asynchronous media generation job (`202 Accepted`). Accepts `application/json` or `multipart/form-data`.

**1. Image (`type: "image"`):**
```json
{
  "type": "image",
  "model": "optional-model-name",
  "prompt": "Cyberpunk street market in rain",
  "negative": "blurry, watermark",
  "aspect": "16:9",
  "image_id": "optional-upload-id-for-img2img",
  "loras": ["style_lora.safetensors"],
  "params": { "sampler": "dpmpp_2m", "scheduler": "karras", "steps": 28, "cfg": 6.0, "denoise": 0.6, "seed": 1234, "upscale_to": 1080 }
}
```

**2. Video (`type: "video"`, Wan 2.2 / LTX-Video):**
```json
{
  "type": "video",
  "mode": "t2v",
  "model": "wan2.2_ti2v_5B_fp16",
  "prompt": "Waves crashing against cliffs at golden hour",
  "negative": "blurry, distorted",
  "aspect": "9:16",
  "resolution": "720",
  "image_id": "required-when-mode-is-i2v",
  "source_job": "optional-image-job-id",
  "source_index": 0,
  "loras": [],
  "params": { "width": 544, "height": 960, "frames": 121, "fps": 24, "steps": 20, "seed": 42 }
}
```
- `aspect`: `"auto"` or any `W:H` ratio (`16:9`, `9:16`, `1:1`, `21:9`, custom `5:4`, etc.). Base video dimensions are capped at max 780p (short side ≤ 768px, multiple of 32).

**3. Music & Covers (`type: "music"`, YuE2 / ACE-Step):**
```json
{
  "type": "music",
  "mode": "text",
  "model": "yue2_3b_bf16",
  "prompt": "English, warm female vocal, melodic piano pop, 96 BPM",
  "lyrics": "[Verse]\nMorning light...\n\n[Chorus]\nTake me there...",
  "planning": "full",
  "duration": 120,
  "audio_format": "mp3",
  "audio_id": "optional-uploaded-audio-id-for-cover-mode",
  "params": { "steps": 32, "temperature": 1.0, "top_p": 0.95, "top_k": 100, "repetition_penalty": 1.2, "bpm": 120, "seed": 42 }
}
```
- `planning`: `"full"` (melody + chords), `"melody"`, or `"off"` (direct generation).
- `audio_format`: `"mp3"` (320 kbps) or `"flac"`.
- For **YuE2 Music Covers**, provide `audio_id` (from `/api/media/upload-audio`) and `mode: "cover"` (requires `sheetsage2*` in ComfyUI `models/audio_encoders`).

### `POST /api/media/batch` & `GET /api/media/batches/<id>`
Requires `X-MiniLlama: 1` and explicit `"consent": true`. Executes a multi-item heterogeneous batch (`1..20` items of `image`, `video`, and/or `music`), **always unloading any loaded LLM first** to free VRAM before starting ComfyUI.
```json
{
  "consent": true,
  "reload_llm": false,
  "items": [
    { "type": "image", "prompt": "Neon samurai in rain", "aspect": "16:9", "sampler": "dpmpp_2m", "scheduler": "karras" },
    { "type": "video", "prompt": "Camera pans over futuristic harbor", "aspect": "9:16" }
  ]
}
```
Poll `GET /api/media/batches/<id>` for `status`, `progress`, `step`, `llm_unloaded`, and per-item `items[].files[].url` (`/api/media/batches/<id>/items/<i>/files/<j>`).

### `GET /api/media/jobs` & `GET /api/media/jobs/<id>`
Lists recent jobs or polls a single job (`status`: `queued` | `running` | `done` | `error`, `progress`: `0..100`, `step`, `files`: `[{index, name, url}]`, `warning`, `error`).

### `GET /api/media/jobs/<id>/files/<index>`
Serves generated images, videos, or audio with MIME detection and HTTP `Range` (`206 Partial Content`) support for browser/mobile scrubbing.

### `GET /api/media/gallery`
Query: `?kind=image|video|music&limit=60`.
Scans MiniLlama and ComfyUI output directories on disk and returns `{ "items": [{ "id", "name", "kind", "rel", "root", "size", "mtime", "url" }] }`, newest first.

### `GET /api/media/gallery/<id>`
Serves a saved gallery file with HTTP `Range` support.

### `DELETE /api/media/gallery/<id>`
Requires `X-MiniLlama: 1`. Deletes the verified gallery file from disk and returns `{"deleted": true, "id": "...", "name": "..."}`.

### `GET /api/media/prompts`
Query: `?kind=image|video|music` (optional).
Returns saved prompts (newest first) and the automatically recorded last prompt per studio:
`{"items": [{"id", "kind", "name", "prompt", "negative", "lyrics", "model", "params", "created", "updated"}], "last": ...}`.

### `POST /api/media/prompts`
Requires `X-MiniLlama: 1`. Saves (or updates if `id` is supplied) a prompt preset:
`{"kind": "image", "name": "Neon portrait", "prompt": "...", "negative": "...", "model": "...", "params": {...}}` → `201 Created`.

### `DELETE /api/media/prompts/<id>`
Requires `X-MiniLlama: 1`. Deletes a saved prompt preset and returns `{"deleted": true, "id": "..."}`.

### `POST /api/media/extract-prompt`
Extracts Stable Diffusion (`A1111`/`Forge`/`Civitai` PNG `parameters` or JPEG/WebP EXIF `UserComment`), ComfyUI (`prompt` graph JSON), or NovelAI prompt metadata from an image.
- **Multipart upload**: `POST` `multipart/form-data` with field `image` (PNG, JPEG, or WebP).
- **JSON reference**: `{"gallery_id": "..."}`, `{"upload_id": "..."}`, or `{"job_id": "...", "index": 0}`.
- **Response**: `{"found": true, "source": "a1111"|"comfyui"|"novelai"|null, "prompt": "...", "negative": "...", "model": "...", "params": {"steps", "cfg", "seed", "sampler", "scheduler", "width", "height", "denoise", "loras"}, "raw": "..."}`.
- **Automatic SD Embedding**: All generated PNG images written by MiniLlama/ComfyUI automatically include standard Stable Diffusion `parameters` text metadata (while preserving ComfyUI `prompt`/`workflow` chunks).

---

## Control Room, Models, Engines & Performance (`/minillama/*`)

All endpoints below require `X-MiniLlama: 1` (and loopback `Host` when local, or valid LAN auth when Phone Link is enabled).

### Runtime & Models
| Method | Path | Body / Query | Description |
| --- | --- | --- | --- |
| `GET` | `/minillama/ps` | — | Live runtime status: loaded model, context, GPUs, stats, load/boot progress, pending engine/tune prompts. |
| `GET` | `/minillama/models` | — | Lists local GGUF models (`name`, `arch`, `max_ctx`, `size`, `is_moe`, `mmproj`, `loop`). |
| `POST` | `/minillama/load` | `{"model": "...", "ctx": 8192}` | Loads a GGUF model (unloads ComfyUI models first if active). `ctx` is optional. |
| `POST` | `/minillama/unload` | `{}` | Unloads the active LLM and frees VRAM/RAM. |
| `POST` | `/minillama/restart` | `{}` | Restarts and reloads the currently active model. |
| `POST` | `/minillama/stop` | `{}` | Unloads the model and shuts down the MiniLlama daemon. |
| `POST` | `/minillama/models/pull` | `{"spec": "user/repo:Q4_K_M", "mmproj": true}` | Starts a background Hugging Face GGUF pull (`202`). |
| `GET` | `/minillama/models/pull-status` | — | Returns `{state, spec, progress, downloaded, total, message, model, error}`. |

### Multi-Engine Manager & Auto-Updater
| Method | Path | Body / Query | Description |
| --- | --- | --- | --- |
| `GET` | `/minillama/engines` | — | Returns current `llama.cpp` build and retained versions (`keep: 2`). |
| `GET` | `/minillama/engines/all` | `?online=1` | Returns status for all engines (`llamacpp`, `strata`, `koboldcpp`, `ik_llama`, `comfyui`), `auto_update` mode, and `update` state. |
| `POST` | `/minillama/engines/update` | `{"engine": "all" \| "<id>"}` | Starts background update for one engine or all installed engines (`202`). |
| `GET` | `/minillama/engines/update-status` | — | Returns `{state, current_engine, progress, message, results, error}`. |
| `POST` | `/minillama/engines/auto-update` | `{"mode": "off" \| "check" \| "auto"}` | Saves the engine auto-update preference. |
| `POST` | `/minillama/update` | `{}` | Starts legacy `llama.cpp`-only background update (`202`). |
| `GET` | `/minillama/update-status` | — | Polls `llama.cpp` update status. |
| `GET` / `POST` | `/minillama/engine-question`, `/minillama/engine-answer` | `{"model", "engine", "yes"}` | Inspect or answer alternate-engine recommendations. |
| `GET` / `POST` | `/minillama/tune-question`, `/minillama/tune-answer` | `{"model", "yes"}` | Inspect or answer Strata tuning prompts. |

### Performance Lab, Telemetry & Diagnostics
| Method | Path | Body / Query | Description |
| --- | --- | --- | --- |
| `GET` | `/minillama/performance` | — | Host CPU/RAM, GPU VRAM, llama.cpp tok/s counters, active profile, tuning settings, loop placement, benchmark history, and Auto-Tune status. |
| `POST` | `/minillama/performance` | `{"profile": "turbo"\|"balanced"\|"ram_safe", ...}` | Updates profile and advanced tuning (`threads`, `threads_batch`, `batch_size`, `ubatch_size`, `cache_reuse`, `speculation_mode`, `backend_sampling`, `process_priority`, `numa_mode`, `loop_gpu_placement`) and reloads if running. |
| `POST` | `/minillama/benchmark` | `{"tokens": 128, "workload": "general"\|"code"\|"repetitive"}` | Runs an exclusive deterministic benchmark on the loaded model. |
| `POST` | `/minillama/autotune` | `{}` | Starts background Auto-Tune (`202`) across speed profiles and speculation modes. |
| `GET` | `/minillama/stats` | `?model=<name>` | Peak and last tokens/sec records. |
| `GET` | `/minillama/boot` | — | Startup progress payload. |
| `GET` | `/minillama/notices` | — | Recent runtime notifications. |
| `POST` | `/minillama/notify` | `{"text": "..."}` | Triggers a local tray/dashboard notification. |

### Phone Link / LAN & Web Search
| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/minillama/lan` | Control | Returns `{enabled, url, mdns_url, mdns_host, rotation, token_expires_at, pairing_code, firewall}`. |
| `POST` | `/minillama/lan` | Control | Enable/disable LAN (`{"enabled": true}`), rotate token (`"rotate_token": true`), or set `"rotation": "daily"\|"manual"`. |
| `GET` | `/minillama/lan/qr` | Authorized | QR code PNG containing the authenticated Phone Link URL. |
| `GET` | `/minillama/lan/code` | Control | Returns the current 6-digit pairing code (`?refresh=1` generates a new one). |
| `POST` | `/minillama/lan/pair` | Public when LAN is on | Verifies `{"code": "123456"}` (rate-limited), sets the `minillama_token` cookie, and returns `{"ok": true, "expires_at", "rotation"}`. |
| `POST` | `/minillama/web-search` | Control | Explicit DuckDuckGo web search: `{"query": "...", "max_results": 5}` -> `{"query", "results": [{"title", "url", "snippet"}]}`. Only called on user request. |

---

## Vibecode V1, Cloud Providers, MCP & Universal Extensions (`/api/code/*`, `/api/providers`, `/api/mcp/*`, `/api/extensions/*`)

All endpoints below require `X-MiniLlama: 1`.

| Method | Path | Body / Query | Description |
| --- | --- | --- | --- |
| `GET` | `/api/providers` | — | Lists configured/preset Cloud + Local providers (`gemini`, `anthropic`, `openai`, `openrouter`, `deepseek`, `groq`, `xai`, `custom`) and unified selectable models. |
| `POST` | `/api/providers` | `{"id", "api_key", "base_url", "models", "enabled"}` | Saves a provider locally and whitelists its API host when enabled. |
| `DELETE` | `/api/providers/<id>` | — | Removes a custom/saved provider entry. |
| `GET` | `/api/mcp/servers` | — | Lists configured stdio & Streamable HTTP MCP servers and tool counts. |
| `POST` | `/api/mcp/servers` | `{"id", "transport": "stdio"\|"http", "command", "args", "url", "headers"}` | Registers or updates an MCP server. |
| `POST` | `/api/mcp/servers/<id>/refresh` | `{}` | Connects to the MCP server and refreshes its `tools/list`. |
| `DELETE` | `/api/mcp/servers/<id>` | — | Disconnects and deletes an MCP server. |
| `GET` | `/api/extensions` | `?workspace=...` | Summarizes MCP servers, native Python/JS plugins, `SKILL.md` skills, workspace rules, and detected external harnesses. |
| `POST` | `/api/extensions/import` | `{"workspace": "..."}` | Imports MCP servers & `SKILL.md` skills from Claude Code, Cursor, OpenCode, Pi, Codex, Cline, and Gemini CLI. |
| `GET` / `POST` | `/api/code/sessions` | `{"workspace", "model", "permission_mode": "smart"\|"strict"\|"yolo"}` | Lists or creates a Vibecode V1 coding session. |
| `GET` / `POST` / `DELETE` | `/api/code/sessions/<id>` | `{"workspace", "model", "permission_mode"}` | Gets, updates, or deletes a Vibecode session. |
| `GET` | `/api/code/sessions/<id>/files` | — | Lists workspace files (respecting ignore directories). |
| `GET` / `POST` | `/api/code/sessions/<id>/file` | `?path=...` or `{"path", "content"}` | Reads or writes a file inside the session workspace. |
| `POST` | `/api/code/sessions/<id>/run` | `{"prompt": "...", "model": "...", "max_steps": 12}` | Streams SSE events (`reasoning`, `text`, `tool_call`, `approval_required`, `tool_result`, `checkpoint`, `done`). |
| `POST` | `/api/code/approve` | `{"approval_id": "...", "decision": "allow"\|"always"\|"deny"}` | Resolves a paused tool approval request. |
| `POST` | `/api/code/sessions/<id>/rollback` | `{"checkpoint_id": "optional"}` | Restores files from the specified or latest pre-edit checkpoint. |
| `GET` | `/api/modules` | — | Lists all MiniLlama modules (`core`, `llm`, `vibecode`, `comfyui`, `desktop_app`) with install status and disk space estimates. |
| `POST` | `/api/modules/install` | `{"module": "llm"\|"vibecode"\|"comfyui"\|"desktop_app"}` | Starts background installation of an optional module (`202`). Poll `GET /api/modules/install-status`. |
| `GET` | `/api/media/civitai/search` | `?q=...&type=checkpoint\|lora\|vae\|upscaler` | Searches Civitai models/LoRAs/VAEs/upscalers. |
| `POST` | `/api/media/pull` | `{"source": "civitai:12345\|hf:user/repo:file.safetensors\|https://...", "target_type": "checkpoint"\|"lora"\|"vae"\|"upscaler"\|"diffusion_model"}` | Downloads a Stable Diffusion / ComfyUI model directly into the matching ComfyUI `models/<folder>/` (`202`). Poll `GET /api/media/pull-status`. |
