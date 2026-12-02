# MiniLlama Android App (APK)

Self-contained Android app for MiniLlama — runs 100% standalone on your phone with bundled UI and native Vulkan GPU + ARM64 CPU inference (GGUF LLMs + Vision + Stable Diffusion 1.5 / Illustrious / SDXL up to 2048px), AND optionally links to your MiniLlama PC over LAN HTTP/HTTPS via QR code whenever you want PC compute, Music, Video, and PC model transfers.

## 100% Standalone Phone-First Mode + Optional PC Link
1. Install and launch **MiniLlama.apk** — it boots straight into standalone **Phone Mode** immediately with zero PC installation required!
2. Download GGUF LLMs (including vision `mmproj`) and Stable Diffusion checkpoints directly on your phone (Hugging Face, Civitai, or direct URL) and run them using **GPU + CPU (Hybrid)**, **GPU Only**, **CPU Only**, or **NPU** acceleration.
3. Want PC compute, Music, Video, ComfyUI LoRAs, or PC ↔ Phone LAN model transfers? Open the **Scan PC-Link QR** tab and scan the QR code from **Phone link** on your MiniLlama PC.
4. **Dynamic Offline / Connected UI**: Whenever your phone is standalone or your PC is offline, all PC-only options automatically disappear. Whenever your PC connects, all PC tabs and controls appear automatically, and the app checks for both UI and APK auto-updates!

## Hidden Auto-Downloaded Local Media Vault & Save Anywhere
- Auto-downloaded **chats, images, videos, and music** are stored inside private app storage (`filesDir/local_media/`) with `.nomedia` files so they stay hidden from Android Photo/Gallery/Music apps.
- Open the **Local Media** tab inside the app to browse or play cached chats, images, videos, and music offline, and tap **Save to Storage…** (`ACTION_CREATE_DOCUMENT`) to export any file to any folder you choose.
- In **Local Media** or **APK Settings**, you can toggle **Auto-download media & chats offline** on or off at any time (UI & APK auto-updates always remain active when connected to PC).

## On-Device Accelerator Modes
- **GPU + CPU (Hybrid)**: Vulkan GPU + ARM64 CPU together with automatic memory fit for fast generation and large models.
- **GPU Only**: Dedicated Vulkan GPU execution.
- **CPU Only**: Dedicated ARM64 NEON/dotprod CPU execution.
- **NPU**: Detects device Hexagon/QNN/NNAPI NPU hardware and uses direct NPU execution where supported (with automatic Vulkan GPU fallback).

## Build Signed Release APK Locally (Optional, Consent-Gated)
1. Consent to installing MiniLlama's portable **Gradle 8.10.2 + JDK 17** module from the installer (`--interactive` or `--modules android_apk`), CLI (`minillama modules install android_apk --consent`), or dashboard (**Phone link → Install Gradle & JDK 17**).
2. Build via Phone link (**Build MiniLlama.apk**) or CLI (`minillama apk build`). The generated APK is v3-signed with your persistent local release key and served at `/api/android/minillama.apk` for in-app auto-updates.
