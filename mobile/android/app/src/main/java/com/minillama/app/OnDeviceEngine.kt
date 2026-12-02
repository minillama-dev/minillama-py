package com.minillama.app

import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.util.Base64
import android.util.Log
import com.llamatik.core.platform.GenStream
import com.llamatik.core.platform.LlamaBridge
import com.llamatik.core.platform.MultimodalBridge
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.FileOutputStream
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.ServerSocket
import java.net.URL
import java.net.URLEncoder
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * On-device Android inference & model downloader:
 * - GGUF LLMs (text + vision via mmproj) powered by isolated native llama.cpp (libminillama_llm.so,
 *   Vulkan GPU + CPU hybrid with --fit on, Flash Attention, and Q8_0 KV cache) with com.llamatik fallback.
 * - Stable Diffusion checkpoints (SD 1.5, Illustrious, SDXL) powered by isolated native
 *   official stable-diffusion.cpp (libminillama_sd.so, Vulkan GPU + CPU hybrid with --auto-fit on).
 */
class OnDeviceEngine(
    private val context: Context,
    private val vault: LocalMediaVault,
    private val localOriginProvider: () -> String = { "" },
    private val localConnectionOpener: ((String) -> HttpURLConnection)? = null,
    private val crashReporter: CrashReporter? = null,
) {
    val modelsDir: File = File(context.filesDir, "local_models")
    private val llmDir: File = File(modelsDir, "llm")
    private val sdDir: File = File(modelsDir, "sd")
    private val manifestFile: File = File(modelsDir, "models_manifest.json")
    private val manifestLock = Any()
    private val nativeLock = Any()
    private val tag = "MiniLlamaOnDevice"

    private fun diag(level: String, msg: String, t: Throwable? = null) {
        val rep = crashReporter
        if (rep != null) {
            rep.log(level, tag, msg, t)
        } else {
            when (level.uppercase(Locale.ROOT)) {
                "E" -> if (t != null) Log.e(tag, msg, t) else Log.e(tag, msg)
                "W" -> if (t != null) Log.w(tag, msg, t) else Log.w(tag, msg)
                else -> Log.i(tag, msg)
            }
        }
    }

    private val busy = AtomicBoolean(false)
    private val downloading = AtomicBoolean(false)

    @Volatile
    private var pendingType: String = ""

    @Volatile
    private var activeType: String = "" // "llm" | "vlm" | "sd" | ""

    @Volatile
    private var activeModelPath: String = ""

    @Volatile
    private var activeMmprojPath: String = ""

    @Volatile
    private var activeSdProcess: Process? = null

    @Volatile
    private var activeSdPort: Int = 0

    @Volatile
    private var activeSdBackend: String = ""

    @Volatile
    private var activeSdAccelMode: String = ""

    @Volatile
    private var activeSdProfile: String = ""

    @Volatile
    private var activeSdQuantType: String = ""

    @Volatile
    private var activeSdDisableCoopmat: Boolean = false

    @Volatile
    private var preferSdDisableCoopmat: Boolean = false

    @Volatile
    private var activeSdJobId: String = ""

    private val vkPipelineCacheDir: File by lazy {
        File(context.cacheDir, "vk_pipeline_cache").apply { mkdirs() }
    }

    @Volatile
    private var activeLlmProcess: Process? = null

    @Volatile
    private var activeLlmPort: Int = 0

    @Volatile
    private var activeLlmBackend: String = ""

    @Volatile
    private var activeLlmAccelMode: String = ""

    @Volatile
    private var preferLlmSafeGpu: Boolean = false

    @Volatile
    private var activeLlmConn: HttpURLConnection? = null

    @Volatile
    private var sdCancelled: Boolean = false

    @Volatile
    private var chatCancelled: Boolean = false

    private val enginePrefs by lazy {
        context.getSharedPreferences("minillama_prefs", Context.MODE_PRIVATE)
    }

    @Volatile
    private var cachedVulkanId: String? = null

    @Volatile
    private var cachedVulkanName: String? = null

    @Volatile
    private var cachedNpuDeviceId: String? = null

    @Volatile
    private var cachedNpuHardwareName: String? = null

    @Volatile
    private var hardwareProbed: Boolean = false

    init {
        ensureDirs()
    }

    fun getAcceleratorMode(): String {
        val raw = (enginePrefs.getString("phone_accelerator", "hybrid") ?: "hybrid").lowercase(Locale.ROOT)
        return if (raw in listOf("hybrid", "gpu", "cpu", "npu")) raw else "hybrid"
    }

    fun setAcceleratorMode(mode: String): String {
        val clean = mode.trim().lowercase(Locale.ROOT).let {
            if (it in listOf("hybrid", "gpu", "cpu", "npu")) it else "hybrid"
        }
        val prev = getAcceleratorMode()
        enginePrefs.edit().putString("phone_accelerator", clean).apply()
        if (prev != clean && (activeType == "llm_server" || activeType == "sd_server")) {
            // Restart warm resident server with the newly chosen accelerator on next turn.
            unloadAll()
        }
        return clean
    }

    fun getSdProfile(): String {
        val raw = (enginePrefs.getString("phone_sd_profile", "balanced") ?: "balanced").lowercase(Locale.ROOT)
        return if (raw in listOf("turbo", "balanced", "quality")) raw else "balanced"
    }

    fun setSdProfile(profile: String): String {
        val clean = profile.trim().lowercase(Locale.ROOT).let {
            if (it in listOf("turbo", "balanced", "quality")) it else "balanced"
        }
        val prev = getSdProfile()
        enginePrefs.edit().putString("phone_sd_profile", clean).apply()
        if (prev != clean && activeType == "sd_server") {
            // Restart warm SD server if weight precision / profile changed.
            unloadAll()
        }
        return clean
    }

    private fun probeHardwareDevices() {
        if (hardwareProbed) return
        synchronized(this) {
            if (hardwareProbed) return
            hardwareProbed = true
            try {
                val bin = File(context.applicationInfo.nativeLibraryDir, "libminillama_sd.so")
                if (bin.isFile) {
                    if (!bin.canExecute()) bin.setExecutable(true, false)
                    val proc = ProcessBuilder(bin.absolutePath, "--list-devices")
                        .directory(context.cacheDir)
                        .redirectErrorStream(true)
                        .start()
                    val out = proc.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
                    proc.waitFor()
                    for (line in out.lineSequence()) {
                        val trimmed = line.trim()
                        if (trimmed.isEmpty()) continue
                        val parts = trimmed.split('\t', limit = 2)
                        val devId = parts[0].trim()
                        val devDesc = (if (parts.size > 1) parts[1].trim() else devId).ifBlank { devId }
                        val lowId = devId.lowercase(Locale.ROOT)
                        if (cachedVulkanId == null && lowId.startsWith("vulkan")) {
                            cachedVulkanId = devId
                            cachedVulkanName = devDesc
                        }
                        if (cachedNpuDeviceId == null && (lowId.startsWith("htp") || lowId.contains("hexagon") || lowId.contains("npu") || lowId.startsWith("qnn"))) {
                            cachedNpuDeviceId = devId
                            cachedNpuHardwareName = devDesc
                        }
                    }
                }
            } catch (t: Throwable) {
                diag("W", "Hardware device probe skipped: ${t.message}")
            }

            if (cachedNpuHardwareName == null) {
                val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    Build.SOC_MODEL.trim()
                } else ""
                val hasQnnHtp = File("/vendor/lib64/libQnnHtp.so").exists() ||
                    File("/vendor/lib64/libQnnSystem.so").exists()
                val hasCdsprpc = File("/vendor/lib64/libcdsprpc.so").exists()
                val hasNnapi = File("/system/lib64/libneuralnetworks.so").exists() ||
                    File("/apex/com.android.neuralnetworks/lib64/libneuralnetworks.so").exists()
                cachedNpuHardwareName = when {
                    hasQnnHtp -> if (soc.isNotEmpty()) "Qualcomm Hexagon NPU ($soc · QNN)" else "Qualcomm Hexagon NPU (QNN)"
                    hasCdsprpc -> if (soc.isNotEmpty()) "Qualcomm Hexagon DSP/NPU ($soc)" else "Qualcomm Hexagon DSP/NPU"
                    hasNnapi -> if (soc.isNotEmpty()) "Android NNAPI NPU ($soc)" else "Android NNAPI NPU"
                    else -> null
                }
            }
        }
    }

    fun detectVulkanGpuName(): String? {
        probeHardwareDevices()
        return cachedVulkanName
    }

    fun detectVulkanDeviceId(): String? {
        probeHardwareDevices()
        return cachedVulkanId
    }

    fun detectNpuDeviceId(): String? {
        probeHardwareDevices()
        return cachedNpuDeviceId
    }

    fun detectNpuHardwareName(): String? {
        probeHardwareDevices()
        return cachedNpuHardwareName
    }

    fun getHardwareInfoJson(): String {
        val gpu = detectVulkanGpuName()
        val npuId = detectNpuDeviceId()
        val npuHw = detectNpuHardwareName()
        val cores = Runtime.getRuntime().availableProcessors()
        val totalMb = totalRamMb()
        val availMb = availableRamMb()
        val mode = getAcceleratorMode()
        val hasLlmBin = File(context.applicationInfo.nativeLibraryDir, "libminillama_llm.so").isFile
        val hasSdBin = File(context.applicationInfo.nativeLibraryDir, "libminillama_sd.so").isFile
        val npuNote = when {
            npuId != null -> "Direct NPU backend active ($npuId)."
            npuHw != null && gpu != null -> "$npuHw detected — open Android build accelerates NPU mode on Vulkan GPU ($gpu)."
            npuHw != null -> "$npuHw detected — running via ARM64 CPU."
            else -> "No dedicated NPU runtime detected — accelerates via Vulkan GPU / CPU."
        }
        val activeLabel = when (mode) {
            "cpu" -> "CPU Only ($cores cores)"
            "gpu" -> if (gpu != null) "GPU Only · Vulkan ($gpu)" else "GPU Only (Vulkan unavailable)"
            "npu" -> when {
                npuId != null -> "NPU Only · ${npuHw ?: npuId}"
                npuHw != null && gpu != null -> "NPU ($npuHw · Vulkan GPU accel)"
                gpu != null -> "NPU → Vulkan GPU ($gpu)"
                else -> "NPU → CPU ($cores cores)"
            }
            else -> if (gpu != null) "GPU + CPU Hybrid · Vulkan ($gpu) + $cores cores" else "CPU ($cores cores · Vulkan unavailable)"
        }
        return JSONObject().apply {
            put("mode", mode)
            put("sd_profile", getSdProfile())
            put("vulkan_available", gpu != null)
            put("gpu_name", gpu ?: "")
            put("gpu_device_id", detectVulkanDeviceId() ?: "")
            put("npu_available", npuHw != null || npuId != null)
            put("npu_direct", npuId != null)
            put("npu_name", npuHw ?: "")
            put("npu_note", npuNote)
            put("cpu_cores", cores)
            put("total_ram_mb", totalMb)
            put("avail_ram_mb", availMb)
            put("model_loaded", activeModelPath.isNotEmpty() || activeLlmProcess != null || activeSdProcess != null)
            put("llm_vulkan_engine", hasLlmBin)
            put("sd_vulkan_engine", hasSdBin)
            put("summary", activeLabel)
        }.toString()
    }

    fun formatEta(seconds: Double): String {
        if (!seconds.isFinite() || seconds <= 0.0) return ""
        val sec = seconds.toLong().coerceAtLeast(1L)
        if (sec < 60L) return "~${sec}s"
        val mins = sec / 60L
        val rem = sec % 60L
        if (mins < 60L) return String.format(Locale.US, "~%dm %02ds", mins, rem)
        val hrs = mins / 60L
        val rMin = mins % 60L
        return String.format(Locale.US, "~%dh %02dm", hrs, rMin)
    }

    private fun totalRamMb(): Long {
        return try {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return -1L
            val mi = ActivityManager.MemoryInfo()
            am.getMemoryInfo(mi)
            mi.totalMem / (1024L * 1024L)
        } catch (_: Throwable) {
            -1L
        }
    }

    private fun startNativeThread(name: String, block: () -> Unit) {
        Thread(null, Runnable { block() }, name, 8L * 1024L * 1024L).start()
    }

    private fun availableRamMb(): Long {
        return try {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return -1L
            val mi = ActivityManager.MemoryInfo()
            am.getMemoryInfo(mi)
            mi.availMem / (1024L * 1024L)
        } catch (_: Throwable) {
            -1L
        }
    }

    private fun writeScaledInitPng(rawBytes: ByteArray, targetW: Int, targetH: Int, destPng: File) {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, bounds)
        var sample = 1
        if (bounds.outWidth > 0 && bounds.outHeight > 0) {
            while ((bounds.outWidth / sample) >= targetW * 2 && (bounds.outHeight / sample) >= targetH * 2) {
                sample *= 2
            }
        }
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        var decoded: Bitmap? = null
        var scaled: Bitmap? = null
        try {
            decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, opts)
                ?: throw IllegalArgumentException("Could not decode start image")
            scaled = if (decoded.width == targetW && decoded.height == targetH) {
                decoded
            } else {
                Bitmap.createScaledBitmap(decoded, targetW, targetH, true)
            }
            FileOutputStream(destPng).use { out ->
                scaled.compress(Bitmap.CompressFormat.PNG, 95, out)
            }
        } finally {
            if (scaled != null && scaled !== decoded) scaled.recycle()
            if (decoded != null) decoded.recycle()
        }
    }

    private fun ensureDirs() {
        listOf(modelsDir, llmDir, sdDir).forEach { dir ->
            if (!dir.exists()) dir.mkdirs()
            val nm = File(dir, ".nomedia")
            if (!nm.exists()) {
                try {
                    nm.createNewFile()
                } catch (_: Exception) {
                }
            }
        }
    }

    data class ResolvedDownload(
        val url: String,
        val filename: String,
        val authHeader: String? = null,
    )

    fun validateSupportedPhoneModel(family: String, filename: String): String {
        val fam = family.trim().lowercase(Locale.ROOT)
        val fn = filename.trim().lowercase(Locale.ROOT)
        val combined = "$fam $fn"

        val unsupportedTokens = listOf("wan", "ltx", "yue2", "acestep", "ace_step", "ace-step", "flux", "sd3", "lora", "controlnet", "upscal", "esrgan", "seedvr2")
        if (unsupportedTokens.any { combined.contains(it) }) {
            throw IllegalArgumentException(
                "Not supported locally on phone: only GGUF LLMs (with optional vision mmproj) and Stable Diffusion (SD 1.5, Illustrious, SDXL) models run locally on Android."
            )
        }

        if (fam in listOf("gguf", "gguf_llm", "gguf_vlm", "llm", "vlm") || (fam.isEmpty() && fn.endsWith(".gguf"))) {
            if (!fn.endsWith(".gguf")) {
                throw IllegalArgumentException("Local phone LLMs must be in .gguf format.")
            }
            return if (fam == "gguf_vlm" || fam == "vlm") "gguf_vlm" else "gguf_llm"
        }

        if (fam in listOf("sd10", "sd1.0", "sd15", "illustrious", "sdxl", "sd")) {
            if (!(fn.endsWith(".safetensors") || fn.endsWith(".ckpt") || fn.endsWith(".gguf"))) {
                throw IllegalArgumentException("Stable Diffusion phone checkpoints must be .safetensors, .ckpt, or .gguf.")
            }
            return when {
                fam == "illustrious" || fn.contains("illustrious") -> "illustrious"
                fam == "sdxl" || fn.contains("sdxl") || fn.contains("sd_xl") || fn.contains("pony") -> "sdxl"
                fam == "sd10" || fam == "sd1.0" || fn.contains("sd-v1-0") || fn.contains("sd1.0") -> "sd10"
                else -> "sd15"
            }
        }

        if (fn.endsWith(".safetensors") || fn.endsWith(".ckpt")) {
            return when {
                fn.contains("illustrious") -> "illustrious"
                fn.contains("sdxl") || fn.contains("sd_xl") || fn.contains("pony") -> "sdxl"
                else -> "sd15"
            }
        }

        throw IllegalArgumentException(
            "Not supported locally on phone: only GGUF LLMs (with image capabilities) and Stable Diffusion (SD 1.5, Illustrious, SDXL) models run locally on phone."
        )
    }

    private fun readManifestArray(): JSONArray {
        if (!manifestFile.isFile) return JSONArray()
        return try {
            JSONArray(manifestFile.readText(Charsets.UTF_8))
        } catch (_: Exception) {
            JSONArray()
        }
    }

    private fun writeManifestArray(arr: JSONArray) {
        ensureDirs()
        val tmp = File(manifestFile.parentFile, "models_manifest.json.tmp")
        tmp.writeText(arr.toString(), Charsets.UTF_8)
        if (!tmp.renameTo(manifestFile)) {
            manifestFile.writeText(arr.toString(), Charsets.UTF_8)
            tmp.delete()
        }
    }

    fun presetsJson(): JSONArray {
        return JSONArray().apply {
            put(JSONObject().apply {
                put("id", "preset_smolvlm_256m")
                put("name", "SmolVLM 256M Vision (Q8_0)")
                put("family", "gguf_vlm")
                put("source", "hf:ggml-org/SmolVLM-256M-Instruct-GGUF:SmolVLM-256M-Instruct-Q8_0.gguf")
                put("mmproj_source", "hf:ggml-org/SmolVLM-256M-Instruct-GGUF:mmproj-SmolVLM-256M-Instruct-Q8_0.gguf")
                put("size_label", "~280 MB")
                put("note", "Fast offline vision + text GGUF")
            })
            put(JSONObject().apply {
                put("id", "preset_smolvlm2_500m")
                put("name", "SmolVLM2 500M Vision (Q8_0)")
                put("family", "gguf_vlm")
                put("source", "hf:ggml-org/SmolVLM2-500M-Video-Instruct-GGUF:SmolVLM2-500M-Video-Instruct-Q8_0.gguf")
                put("mmproj_source", "hf:ggml-org/SmolVLM2-500M-Video-Instruct-GGUF:mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf")
                put("size_label", "~550 MB")
                put("note", "Higher quality phone vision GGUF")
            })
            put(JSONObject().apply {
                put("id", "preset_qwen25_15b")
                put("name", "Qwen 2.5 1.5B Instruct (Q4_K_M)")
                put("family", "gguf_llm")
                put("source", "hf:Qwen/Qwen2.5-1.5B-Instruct-GGUF:qwen2.5-1.5b-instruct-q4_k_m.gguf")
                put("size_label", "~1.1 GB")
                put("note", "Fast local text chat GGUF")
            })
            put(JSONObject().apply {
                put("id", "preset_sd15_fp16")
                put("name", "Stable Diffusion 1.5 (FP16)")
                put("family", "sd15")
                put("source", "hf:Comfy-Org/stable-diffusion-v1-5-archive:v1-5-pruned-emaonly-fp16.safetensors")
                put("size_label", "~2.1 GB")
                put("note", "SD 1.5 checkpoint for phone image gen")
            })
            put(JSONObject().apply {
                put("id", "preset_sdxl_turbo")
                put("name", "SDXL Turbo 1.0 (FP16)")
                put("family", "sdxl")
                put("source", "hf:stabilityai/sdxl-turbo:sd_xl_turbo_1.0_fp16.safetensors")
                put("size_label", "~6.9 GB")
                put("note", "Fast 1-4 step SDXL on high-RAM phones")
            })
        }
    }

    fun listModelsPayload(): String {
        synchronized(manifestLock) {
            ensureDirs()
            val arr = readManifestArray()
            val clean = JSONArray()
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                val f = File(obj.optString("file_path", ""))
                if (!f.isFile) continue
                val copy = JSONObject(obj.toString())
                val mmPath = copy.optString("mmproj_path", "")
                val mmOk = mmPath.isNotEmpty() && File(mmPath).isFile
                if (mmPath.isNotEmpty() && !mmOk) {
                    copy.put("mmproj_path", "")
                    if (copy.optString("family") == "gguf_vlm") copy.put("family", "gguf_llm")
                }
                copy.put("vision", mmOk)
                copy.put("size_bytes", f.length())
                clean.put(copy)
            }
            return JSONObject().apply {
                put("models", clean)
                put("presets", presetsJson())
                put("downloading", downloading.get())
                put("supported_note", "Phone local mode supports GGUF LLMs (with vision mmproj) and Stable Diffusion checkpoints (SD 1.5, Illustrious, SDXL) only.")
            }.toString()
        }
    }

    private fun isPcOriginUrl(urlStr: String): Boolean {
        val pcOrigin = localOriginProvider().trim().trimEnd('/')
        if (pcOrigin.isEmpty()) return false
        val pcHost = Uri.parse(pcOrigin).host?.lowercase(Locale.ROOT) ?: return false
        val uHost = Uri.parse(urlStr).host?.lowercase(Locale.ROOT) ?: return false
        return pcHost.isNotEmpty() && uHost == pcHost
    }

    private fun resolveSourceUrl(rawSource: String, keyOverride: String, explicitFilename: String = ""): ResolvedDownload {
        val raw = rawSource.trim()
        if (raw.isEmpty()) throw IllegalArgumentException("Model source URL/spec is required")
        val token = keyOverride.trim()

        if (raw.startsWith("/")) {
            val origin = localOriginProvider().trim().trimEnd('/')
            if (origin.isEmpty() || !origin.startsWith("http")) {
                throw IllegalStateException("No MiniLlama PC connection configured yet. Connect or scan QR code first.")
            }
            val fullUrl = "$origin$raw"
            val parsedPc = Uri.parse(fullUrl)
            val qName = parsedPc.getQueryParameter("file")?.substringAfterLast('/')?.substringAfterLast('\\')
                ?: parsedPc.getQueryParameter("name")?.let { "$it.gguf" }
            val qFmt = (parsedPc.getQueryParameter("format") ?: "").trim().lowercase(Locale.ROOT)
            val derivedName = if (!qName.isNullOrBlank() && qFmt in listOf("fp8", "fp4", "q8_0") && qName.endsWith(".safetensors", ignoreCase = true)) {
                val stem = qName.substringBeforeLast('.')
                when (qFmt) {
                    "fp8" -> "${stem}_fp8.safetensors"
                    "fp4" -> "${stem}_q4_0.gguf"
                    "q8_0" -> "${stem}_q8_0.gguf"
                    else -> qName
                }
            } else {
                qName
            }
            val fn = explicitFilename.ifBlank { derivedName ?: "pc_model.bin" }
            return ResolvedDownload(fullUrl, fn, null)
        }

        val civMatch = Regex("^(?:civitai:|https?://(?:www\\.)?civitai\\.com/models/)(\\d+)", RegexOption.IGNORE_CASE).find(raw)
        if (civMatch != null) {
            val modelId = civMatch.groupValues[1]
            val apiUrl = "https://civitai.com/api/v1/models/$modelId"
            val conn = (URL(apiUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = 15000
                readTimeout = 20000
                useCaches = false
                setRequestProperty("User-Agent", "Mozilla/5.0")
                setRequestProperty("Accept", "application/json")
                if (token.isNotEmpty() && !token.startsWith("hf_")) {
                    setRequestProperty("Authorization", "Bearer $token")
                }
            }
            try {
                if (conn.responseCode !in 200..299) {
                    throw java.io.IOException("Civitai lookup failed: HTTP ${conn.responseCode}")
                }
                val json = JSONObject(conn.inputStream.bufferedReader().use { it.readText() })
                val versions = json.optJSONArray("modelVersions") ?: throw IllegalStateException("Civitai model has no versions")
                val ver = versions.optJSONObject(0) ?: throw IllegalStateException("Civitai model has no versions")
                val files = ver.optJSONArray("files") ?: throw IllegalStateException("Civitai version has no files")
                var primary = files.optJSONObject(0)
                for (i in 0 until files.length()) {
                    val f = files.optJSONObject(i) ?: continue
                    if (f.optBoolean("primary", false)) {
                        primary = f
                        break
                    }
                }
                val pObj = primary ?: throw IllegalStateException("No downloadable file found on Civitai")
                var dlUrl = pObj.optString("downloadUrl", ver.optString("downloadUrl", ""))
                val fn = pObj.optString("name", "civitai_$modelId.safetensors")
                if (token.isNotEmpty() && !token.startsWith("hf_") && !dlUrl.contains("token=")) {
                    val sep = if (dlUrl.contains("?")) "&" else "?"
                    dlUrl = "$dlUrl${sep}token=${URLEncoder.encode(token, "UTF-8")}"
                }
                val modelType = json.optString("type", "Checkpoint").lowercase(Locale.ROOT)
                val baseModel = ver.optString("baseModel", "").lowercase(Locale.ROOT)
                if (modelType.contains("lora") || modelType.contains("controlnet") || modelType.contains("upscal")) {
                    throw IllegalArgumentException("Not supported locally on phone: Civitai $modelType cannot run standalone on phone. Only full SD 1.5, Illustrious, and SDXL checkpoints run locally.")
                }
                if (baseModel.contains("flux") || baseModel.contains("sd3") || baseModel.contains("wan") || baseModel.contains("ltx") || baseModel.contains("hunyuan")) {
                    throw IllegalArgumentException("Not supported locally on phone: base model '$baseModel' is too large or unsupported. Use SD 1.5, Illustrious, or SDXL.")
                }
                return ResolvedDownload(dlUrl, fn, if (token.isNotEmpty() && !token.startsWith("hf_")) "Bearer $token" else null)
            } finally {
                conn.disconnect()
            }
        }

        if (raw.lowercase(Locale.ROOT).startsWith("hf:")) {
            val parts = raw.split(":", limit = 3)
            if (parts.size < 3) throw IllegalArgumentException("Hugging Face shorthand must be hf:owner/repo:path/to/file")
            val repo = parts[1].trim().trim('/')
            val fpath = parts[2].trim().trimStart('/')
            val encodedPath = fpath.split("/").joinToString("/") { URLEncoder.encode(it, "UTF-8").replace("+", "%20") }
            val dlUrl = "https://huggingface.co/$repo/resolve/main/$encodedPath"
            val fname = fpath.substringAfterLast('/')
            val auth = if (token.isNotEmpty()) "Bearer $token" else null
            return ResolvedDownload(dlUrl, fname, auth)
        }

        val normalizedUrl = if (raw.lowercase(Locale.ROOT).contains("huggingface.co/") && raw.contains("/blob/")) {
            raw.replace("/blob/", "/resolve/")
        } else {
            raw
        }
        if (!normalizedUrl.startsWith("http://") && !normalizedUrl.startsWith("https://")) {
            throw IllegalArgumentException("Enter hf:owner/repo:file, civitai:<id>, or an https:// URL")
        }
        val parsed = Uri.parse(normalizedUrl)
        val urlName = explicitFilename.ifBlank { parsed.lastPathSegment?.takeIf { it.isNotBlank() } ?: "model.safetensors" }
        val isHf = (parsed.host ?: "").lowercase(Locale.ROOT).let { it.endsWith("huggingface.co") || it.endsWith("hf.co") }
        val auth = if (token.isNotEmpty() && isHf) "Bearer $token" else null
        return ResolvedDownload(normalizedUrl, urlName, auth)
    }

    private fun downloadFileWithResume(
        dl: ResolvedDownload,
        destFile: File,
        pctStart: Int,
        pctEnd: Int,
        label: String,
        onProgress: (Int, String, String) -> Unit,
    ) {
        destFile.parentFile?.mkdirs()
        val partFile = File(destFile.parentFile, "${destFile.name}.part")
        var attempt = 0
        while (attempt < 2) {
            attempt++
            val existing = if (partFile.isFile) partFile.length() else 0L
            var currentUrl = dl.url
            var conn: HttpURLConnection? = null
            try {
                var redirects = 0
                while (true) {
                    val isPcTransfer = isPcOriginUrl(currentUrl)
                    val pcFmt = if (isPcTransfer) (Uri.parse(currentUrl).getQueryParameter("format") ?: "").lowercase(Locale.ROOT) else ""
                    if (isPcTransfer && pcFmt in listOf("fp8", "fp4", "q8_0") && existing == 0L) {
                        val fmtName = when (pcFmt) {
                            "fp8" -> "FP8"
                            "fp4" -> "4-bit GGUF"
                            "q8_0" -> "8-bit GGUF"
                            else -> pcFmt.uppercase(Locale.ROOT)
                        }
                        onProgress(pctStart, "Converting $label to $fmtName on PC…", "converting")
                    }
                    val c = (if (isPcTransfer && localConnectionOpener != null) {
                        localConnectionOpener.invoke(currentUrl)
                    } else {
                        URL(currentUrl).openConnection() as HttpURLConnection
                    }).apply {
                        instanceFollowRedirects = false
                        connectTimeout = 15000
                        readTimeout = if (isPcTransfer) 300000 else 120000
                        if (!isPcTransfer) {
                            useCaches = false
                            setRequestProperty("User-Agent", "Mozilla/5.0")
                        }
                        if (existing > 0L && redirects == 0) {
                            setRequestProperty("Range", "bytes=$existing-")
                        }
                        val curHost = URL(currentUrl).host
                        val origHost = URL(dl.url).host
                        if (dl.authHeader != null && curHost.equals(origHost, ignoreCase = true)) {
                            setRequestProperty("Authorization", dl.authHeader)
                        }
                    }
                    val code = c.responseCode
                    if (code in 300..399) {
                        val loc = c.getHeaderField("Location") ?: throw java.io.IOException("Redirect missing Location")
                        currentUrl = URL(URL(currentUrl), loc).toString()
                        c.disconnect()
                        if (++redirects > 8) throw java.io.IOException("Too many redirects")
                        continue
                    }
                    conn = c
                    break
                }

                val activeConn = conn
                val code = activeConn.responseCode
                if (code == 416 && existing > 0L && attempt == 1) {
                    partFile.delete()
                    continue
                }
                val resumeOffset = if (code == 206 && existing > 0L) existing else 0L
                if (code !in 200..299 && code != 206) {
                    throw java.io.IOException("Download failed: HTTP $code")
                }
                val contentLen = activeConn.contentLengthLong
                val totalBytes = if (contentLen > 0L) contentLen + resumeOffset else 0L

                var downloaded = resumeOffset
                val startMs = System.currentTimeMillis()
                var lastEmit = 0L
                val buf = ByteArray(262144)
                FileOutputStream(partFile, resumeOffset > 0L).use { out ->
                    activeConn.inputStream.use { inp ->
                        while (true) {
                            val read = inp.read(buf)
                            if (read <= 0) break
                            out.write(buf, 0, read)
                            downloaded += read
                            val now = System.currentTimeMillis()
                            if (now - lastEmit >= 250L) {
                                lastEmit = now
                                val mb = String.format(Locale.US, "%.1f MB", downloaded / (1024.0 * 1024.0))
                                val pct = if (totalBytes > 0L) {
                                    pctStart + (((downloaded * (pctEnd - pctStart)) / totalBytes).toInt()).coerceIn(0, pctEnd - pctStart)
                                } else {
                                    (pctStart + pctEnd) / 2
                                }
                                val totStr = if (totalBytes > 0L) String.format(Locale.US, " / %.1f MB", totalBytes / (1024.0 * 1024.0)) else ""
                                val dtSec = ((now - startMs) / 1000.0).coerceAtLeast(0.2)
                                val deltaBytes = (downloaded - resumeOffset).coerceAtLeast(0L)
                                val rateBps = deltaBytes / dtSec
                                val rateMb = rateBps / (1024.0 * 1024.0)
                                val rateStr = if (rateMb >= 0.1) String.format(Locale.US, " · %.1f MB/s", rateMb) else ""
                                val etaStr = if (totalBytes > downloaded && rateBps > 4096.0) {
                                    " · ${formatEta((totalBytes - downloaded) / rateBps)} left"
                                } else ""
                                onProgress(pct, "$label ($mb$totStr$rateStr$etaStr)", "running")
                            }
                        }
                    }
                }
                if (destFile.exists()) destFile.delete()
                if (!partFile.renameTo(destFile)) {
                    partFile.copyTo(destFile, overwrite = true)
                    partFile.delete()
                }
                return
            } finally {
                conn?.disconnect()
            }
        }
    }

    fun startDownload(specJson: String, onProgress: (Int, String, String) -> Unit) {
        if (!downloading.compareAndSet(false, true)) {
            onProgress(0, "Another phone model download is already running.", "error")
            return
        }
        Thread {
            try {
                val spec = JSONObject(specJson)
                val source = spec.optString("source", "").trim()
                val mmSource = spec.optString("mmproj_source", "").trim()
                val familyReq = spec.optString("family", "").trim()
                val customName = spec.optString("name", "").trim()
                val apiKey = spec.optString("key", "").trim()
                val explicitFn = spec.optString("filename", "").trim()
                val explicitMmFn = spec.optString("mmproj_filename", "").trim()

                onProgress(2, "Resolving model URL...", "running")
                val mainDl = resolveSourceUrl(source, apiKey, explicitFn)
                val family = validateSupportedPhoneModel(familyReq, mainDl.filename)
                val isLlm = family == "gguf_llm" || family == "gguf_vlm"
                val safeFn = mainDl.filename.replace(Regex("[^A-Za-z0-9._-]"), "_")
                val targetDir = if (isLlm) llmDir else sdDir
                val destMain = File(targetDir, safeFn)

                val hasMmproj = isLlm && mmSource.isNotEmpty()
                val actionWord = if (isPcOriginUrl(mainDl.url)) "Transferring from PC" else "Downloading"
                downloadFileWithResume(
                    mainDl,
                    destMain,
                    3,
                    if (hasMmproj) 74 else 98,
                    "$actionWord $safeFn",
                    onProgress,
                )

                var destMmPath = ""
                var finalFamily = family
                if (hasMmproj) {
                    onProgress(76, "Resolving vision mmproj file...", "running")
                    val mmDl = resolveSourceUrl(mmSource, apiKey, explicitMmFn)
                    if (!mmDl.filename.lowercase(Locale.ROOT).endsWith(".gguf")) {
                        throw IllegalArgumentException("Vision mmproj file must be .gguf")
                    }
                    val safeMm = mmDl.filename.replace(Regex("[^A-Za-z0-9._-]"), "_")
                    val destMm = File(llmDir, safeMm)
                    val mmWord = if (isPcOriginUrl(mmDl.url)) "Transferring vision from PC" else "Downloading vision"
                    downloadFileWithResume(mmDl, destMm, 77, 98, "$mmWord $safeMm", onProgress)
                    destMmPath = destMm.absolutePath
                    finalFamily = "gguf_vlm"
                }

                val id = (if (isLlm) "llm_" else "sd_") + safeFn.lowercase(Locale.ROOT)
                val displayName = customName.ifBlank { safeFn.substringBeforeLast('.') }
                val entry = JSONObject().apply {
                    put("id", id)
                    put("name", displayName)
                    put("kind", if (isLlm) "llm" else "sd")
                    put("family", finalFamily)
                    put("file_path", destMain.absolutePath)
                    put("mmproj_path", destMmPath)
                    put("size_bytes", destMain.length() + (if (destMmPath.isNotEmpty()) File(destMmPath).length() else 0L))
                    put("downloaded_at", System.currentTimeMillis() / 1000.0)
                }
                synchronized(manifestLock) {
                    val arr = readManifestArray()
                    val next = JSONArray()
                    next.put(entry)
                    for (i in 0 until arr.length()) {
                        val old = arr.optJSONObject(i) ?: continue
                        if (old.optString("id") != id) next.put(old)
                    }
                    writeManifestArray(next)
                }
                onProgress(100, "Saved $displayName on phone", "done")
            } catch (t: Throwable) {
                Log.e(tag, "startDownload failed", t)
                onProgress(0, t.message ?: t.javaClass.simpleName, "error")
            } finally {
                downloading.set(false)
            }
        }.start()
    }

    private fun uploadFileToPc(
        uploadUrl: String,
        srcFile: File,
        pctStart: Int,
        pctEnd: Int,
        label: String,
        onProgress: (Int, String, String) -> Unit,
    ) {
        if (!srcFile.isFile) throw IllegalStateException("Missing local file: ${srcFile.name}")
        val totalBytes = srcFile.length().coerceAtLeast(1L)
        val conn = (if (localConnectionOpener != null) {
            localConnectionOpener.invoke(uploadUrl)
        } else {
            URL(uploadUrl).openConnection() as HttpURLConnection
        }).apply {
            requestMethod = "POST"
            doOutput = true
            doInput = true
            useCaches = false
            setFixedLengthStreamingMode(totalBytes)
            setRequestProperty("Content-Type", "application/octet-stream")
            setRequestProperty("X-MiniLlama", "1")
        }
        try {
            var uploaded = 0L
            val startMs = System.currentTimeMillis()
            var lastEmit = 0L
            val buf = ByteArray(262144)
            conn.outputStream.use { out ->
                srcFile.inputStream().use { inp ->
                    while (true) {
                        val read = inp.read(buf)
                        if (read <= 0) break
                        out.write(buf, 0, read)
                        uploaded += read
                        val now = System.currentTimeMillis()
                        if (now - lastEmit >= 250L) {
                            lastEmit = now
                            val mb = String.format(Locale.US, "%.1f MB", uploaded / (1024.0 * 1024.0))
                            val totStr = String.format(Locale.US, " / %.1f MB", totalBytes / (1024.0 * 1024.0))
                            val pct = pctStart + (((uploaded * (pctEnd - pctStart)) / totalBytes).toInt()).coerceIn(0, pctEnd - pctStart)
                            val dtSec = ((now - startMs) / 1000.0).coerceAtLeast(0.2)
                            val rateBps = uploaded / dtSec
                            val rateMb = rateBps / (1024.0 * 1024.0)
                            val rateStr = if (rateMb >= 0.1) String.format(Locale.US, " · %.1f MB/s", rateMb) else ""
                            val etaStr = if (totalBytes > uploaded && rateBps > 4096.0) {
                                " · ${formatEta((totalBytes - uploaded) / rateBps)} left"
                            } else ""
                            onProgress(pct, "$label ($mb$totStr$rateStr$etaStr)", "running")
                        }
                    }
                }
                out.flush()
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                val errBody = (conn.errorStream ?: conn.inputStream)?.bufferedReader()?.use { it.readText() } ?: ""
                throw java.io.IOException("PC upload failed (HTTP $code): ${errBody.take(200)}")
            }
        } finally {
            conn.disconnect()
        }
    }

    fun uploadModelToPc(modelId: String, onProgress: (Int, String, String) -> Unit) {
        if (!downloading.compareAndSet(false, true)) {
            onProgress(0, "Another model transfer is already running.", "error")
            return
        }
        Thread {
            try {
                val origin = localOriginProvider().trim().trimEnd('/')
                if (origin.isEmpty() || !origin.startsWith("http")) {
                    throw IllegalStateException("Connect to your MiniLlama PC or scan QR code before transferring to PC.")
                }
                val meta = findModel(modelId) ?: throw IllegalStateException("Phone model not found: $modelId")
                val kind = if (meta.optString("kind") == "sd") "sd" else "llm"
                val mainFile = File(meta.optString("file_path", ""))
                val mmPath = meta.optString("mmproj_path", "")
                val mmFile = if (mmPath.isNotEmpty() && File(mmPath).isFile) File(mmPath) else null
                val hasMm = kind == "llm" && mmFile != null

                val qFile = URLEncoder.encode(mainFile.name, "UTF-8")
                val mainUrl = "$origin/api/android/pc-models/upload?kind=$kind&filename=$qFile"
                onProgress(2, "Starting Phone → PC transfer for ${mainFile.name}...", "running")
                uploadFileToPc(
                    mainUrl,
                    mainFile,
                    3,
                    if (hasMm) 74 else 98,
                    "Sending ${mainFile.name} to PC",
                    onProgress,
                )

                if (hasMm) {
                    val mm = mmFile
                    val qMm = URLEncoder.encode(mm.name, "UTF-8")
                    val mmUrl = "$origin/api/android/pc-models/upload?kind=mmproj&filename=$qMm&main_filename=$qFile"
                    onProgress(76, "Sending vision ${mm.name} to PC...", "running")
                    uploadFileToPc(
                        mmUrl,
                        mm,
                        77,
                        98,
                        "Sending vision ${mm.name} to PC",
                        onProgress,
                    )
                }

                val displayName = meta.optString("name", mainFile.nameWithoutExtension)
                onProgress(100, "Transferred $displayName to PC!", "done")
            } catch (t: Throwable) {
                Log.e(tag, "uploadModelToPc failed", t)
                onProgress(0, t.message ?: t.javaClass.simpleName, "error")
            } finally {
                downloading.set(false)
            }
        }.start()
    }

    private fun findModel(id: String): JSONObject? {
        synchronized(manifestLock) {
            val arr = readManifestArray()
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                if (obj.optString("id") == id) return obj
            }
        }
        return null
    }

    fun deleteModel(id: String): Boolean {
        val obj = findModel(id) ?: return false
        val fp = obj.optString("file_path", "")
        if (fp == activeModelPath) {
            if (busy.get()) return false
            unloadAll()
        }
        File(fp).delete()
        val mp = obj.optString("mmproj_path", "")
        if (mp.isNotEmpty()) File(mp).delete()
        synchronized(manifestLock) {
            val arr = readManifestArray()
            val next = JSONArray()
            for (i in 0 until arr.length()) {
                val it = arr.optJSONObject(i) ?: continue
                if (it.optString("id") != id) next.put(it)
            }
            writeManifestArray(next)
        }
        return true
    }

    private fun stopLlmServerUnsafe() {
        activeLlmConn?.let { c ->
            try { c.disconnect() } catch (_: Throwable) {}
        }
        activeLlmConn = null
        activeLlmProcess?.let { proc ->
            try { proc.destroyForcibly() } catch (_: Throwable) {}
        }
        activeLlmProcess = null
        activeLlmPort = 0
        activeLlmBackend = ""
        activeLlmAccelMode = ""
    }

    private fun stopSdServerUnsafe() {
        activeSdJobId = ""
        activeSdProcess?.let { proc ->
            try { proc.destroyForcibly() } catch (_: Throwable) {}
        }
        activeSdProcess = null
        activeSdPort = 0
        activeSdBackend = ""
        activeSdAccelMode = ""
        activeSdProfile = ""
        activeSdQuantType = ""
        activeSdDisableCoopmat = false
    }

    private fun releaseNativeUnsafe() {
        try {
            stopSdServerUnsafe()
            stopLlmServerUnsafe()
            when (activeType) {
                "llm" -> LlamaBridge.shutdown()
                "vlm" -> MultimodalBridge.release()
            }
        } catch (t: Throwable) {
            Log.w(tag, "releaseNativeUnsafe ignored error", t)
        } finally {
            activeType = ""
            activeModelPath = ""
            activeMmprojPath = ""
        }
    }

    fun unloadAll() {
        synchronized(nativeLock) {
            releaseNativeUnsafe()
        }
    }

    fun releaseAsync() {
        cancelChat()
        Thread {
            unloadAll()
        }.apply {
            isDaemon = true
            start()
        }
    }

    fun cancelChat() {
        try {
            sdCancelled = true
            chatCancelled = true
            val jobId = activeSdJobId
            val sdPort = activeSdPort
            if (jobId.isNotEmpty() && sdPort > 0) {
                Thread {
                    try {
                        val c = (URL("http://127.0.0.1:$sdPort/sdcpp/v1/jobs/$jobId/cancel").openConnection() as HttpURLConnection).apply {
                            requestMethod = "POST"
                            connectTimeout = 2000
                            readTimeout = 2000
                        }
                        try { c.responseCode } finally { c.disconnect() }
                    } catch (_: Throwable) {
                    }
                }.start()
            } else if (pendingType == "sd") {
                activeSdProcess?.let { proc ->
                    try { proc.destroyForcibly() } catch (_: Throwable) {}
                }
            }
            activeLlmConn?.let { c ->
                try {
                    c.disconnect()
                } catch (_: Throwable) {
                }
            }
            val t = activeType.ifEmpty { pendingType }
            if (t == "vlm") MultimodalBridge.cancelAnalysis()
            else if (t == "llm") LlamaBridge.nativeCancelGenerate()
        } catch (_: Throwable) {
        }
    }

    private fun recommendedThreads(): Int {
        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(2)
        // PocketPal targets 6 threads on 8+ core Snapdragon SoCs (Prime + Performance clusters).
        return if (cores >= 8) 6 else (cores - 1).coerceIn(2, 6)
    }

    private fun pickFreeLoopbackPort(): Int {
        return ServerSocket(0).use { sock ->
            sock.reuseAddress = true
            sock.localPort
        }
    }

    private fun locateLlmServerBinary(): File? {
        val nativeDir = File(context.applicationInfo.nativeLibraryDir)
        val bin = File(nativeDir, "libminillama_llm.so")
        if (!bin.isFile) return null
        if (!bin.canExecute()) bin.setExecutable(true, false)
        return bin
    }

    private fun startLlamaServerProcess(
        bin: File,
        modelPath: String,
        mmprojPath: String,
        accelMode: String,
        modelLabel: String,
        onStatus: ((String) -> Unit)?,
        safeGpuMode: Boolean = false,
    ): Int {
        stopLlmServerUnsafe()
        val port = pickFreeLoopbackPort()
        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(2)
        val threads = recommendedThreads()
        val totalMb = totalRamMb()
        val ctxSize = when {
            totalMb >= 11000L -> 8192
            totalMb >= 7000L -> 4096
            else -> 2048
        }
        val gpuName = detectVulkanGpuName()
        val gpuId = detectVulkanDeviceId() ?: "Vulkan0"
        val npuId = detectNpuDeviceId()
        val npuHw = detectNpuHardwareName()

        val cmd = mutableListOf(
            bin.absolutePath,
            "--host", "127.0.0.1",
            "--port", port.toString(),
            "-m", modelPath,
            "-c", ctxSize.toString(),
            "-t", threads.toString(),
            "--threads-batch", cores.coerceIn(2, 8).toString(),
            "-b", if (safeGpuMode) "128" else "256",
            "-ub", if (safeGpuMode) "64" else "128",
            "-fa", if (safeGpuMode) "off" else "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--mmap",
            "--no-webui",
        )
        if (mmprojPath.isNotEmpty() && File(mmprojPath).isFile) {
            cmd += listOf("--mmproj", mmprojPath)
        }

        val backendTag = when (accelMode) {
            "cpu" -> {
                cmd += listOf("--device", "none", "-ngl", "0")
                "CPU Only ($threads threads)"
            }
            "gpu" -> {
                if (gpuName == null) {
                    throw IllegalStateException("GPU Only mode selected, but no Vulkan GPU was detected on this device. Switch to CPU Only or GPU + CPU.")
                }
                cmd += listOf("--device", gpuId, "-ngl", "99", "--fit", "off")
                "GPU Only · Vulkan ($gpuName)"
            }
            "npu" -> {
                when {
                    npuId != null -> {
                        cmd += listOf("--device", npuId, "-ngl", "99", "--fit", "off")
                        "NPU (${npuHw ?: npuId})"
                    }
                    gpuName != null -> {
                        cmd += listOf("--device", gpuId, "-ngl", "99", "--fit", "on")
                        "NPU (${npuHw ?: "Device"} · Vulkan GPU)"
                    }
                    else -> {
                        cmd += listOf("--device", "none", "-ngl", "0")
                        "NPU (${npuHw ?: "Device"} · CPU)"
                    }
                }
            }
            else -> {
                if (gpuName != null) {
                    // Hybrid GPU + CPU: offload as many layers as fit onto Vulkan GPU and keep the rest in CPU RAM.
                    cmd += listOf("--device", gpuId, "-ngl", "99", "--fit", "on")
                    "Vulkan GPU ($gpuName) + CPU"
                } else {
                    cmd += listOf("--device", "none", "-ngl", "0")
                    "CPU ($threads threads)"
                }
            }
        }

        val finalTag = if (safeGpuMode) "$backendTag (Safe GPU)" else backendTag
        diag("I", "llama-server start backend=$finalTag ctx=$ctxSize safeGpu=$safeGpuMode port=$port model=${File(modelPath).name}")
        val logTail = ArrayDeque<String>(40)
        val proc = ProcessBuilder(cmd).apply {
            directory(context.cacheDir)
            environment()["GGML_VK_PIPELINE_CACHE_DIR"] = vkPipelineCacheDir.absolutePath
            // Keep Android GPU submissions serialized and bounded so KGSL never triggers ErrorDeviceLost
            // and the UI compositor stays responsive during fast Vulkan GPU inference.
            environment()["GGML_VK_SERIALIZE_SUBMISSIONS"] = "1"
            environment()["GGML_VK_MAX_NODES_PER_SUBMIT"] = "24"
            if (safeGpuMode) {
                environment()["GGML_VK_DISABLE_COOPMAT"] = "1"
            }
            redirectErrorStream(true)
        }.start()
        activeLlmProcess = proc
        activeLlmPort = port
        activeLlmBackend = finalTag
        activeLlmAccelMode = accelMode

        Thread({
            try {
                BufferedReader(InputStreamReader(proc.inputStream, Charsets.UTF_8)).use { br ->
                    while (true) {
                        val line = br.readLine() ?: break
                        val trimmed = line.trim()
                        if (trimmed.isEmpty()) continue
                        synchronized(logTail) {
                            if (logTail.size >= 40) logTail.removeFirst()
                            logTail.addLast(trimmed)
                        }
                        val low = trimmed.lowercase(Locale.ROOT)
                        if (low.contains("offloaded") || low.contains("ggml_vulkan") || low.contains("error") || low.contains("failed")) {
                            diag("I", "llama-server: ${trimmed.take(200)}")
                        }
                    }
                }
            } catch (_: Throwable) {
            }
        }, "minillama-llm-stderr").apply {
            isDaemon = true
            start()
        }

        val t0 = System.currentTimeMillis()
        val maxWaitMs = 90_000L
        var lastStatusMs = 0L
        while (System.currentTimeMillis() - t0 < maxWaitMs) {
            if (chatCancelled) {
                stopLlmServerUnsafe()
                throw IllegalStateException("Cancelled while loading model.")
            }
            if (!proc.isAlive) {
                val rc = proc.exitValue()
                val tailTxt = synchronized(logTail) { logTail.takeLast(10).joinToString(" | ") }
                diag("E", "llama-server exited early rc=$rc tail=$tailTxt")
                stopLlmServerUnsafe()
                throw IllegalStateException("LLM engine exited (code $rc): ${tailTxt.take(180)}")
            }
            val now = System.currentTimeMillis()
            if (now - lastStatusMs >= 600L) {
                lastStatusMs = now
                val sec = ((now - t0) / 1000L).coerceAtLeast(1L)
                onStatus?.invoke("Loading $modelLabel on $backendTag… (${sec}s)")
            }
            try {
                val hc = (URL("http://127.0.0.1:$port/health").openConnection() as HttpURLConnection).apply {
                    connectTimeout = 500
                    readTimeout = 500
                    requestMethod = "GET"
                }
                try {
                    val code = hc.responseCode
                    if (code == 200) {
                        val loadSec = (System.currentTimeMillis() - t0) / 1000.0
                        diag("I", "llama-server ready in ${String.format(Locale.US, "%.1f", loadSec)}s ($backendTag)")
                        return port
                    }
                } finally {
                    hc.disconnect()
                }
            } catch (_: Throwable) {
            }
            Thread.sleep(200L)
        }
        stopLlmServerUnsafe()
        throw IllegalStateException("Timed out loading $modelLabel on phone.")
    }

    private fun runChatViaLlamaServer(
        bin: File,
        meta: JSONObject,
        modelPath: String,
        mmprojPath: String,
        msgs: JSONArray,
        imageBase64: String?,
        useTemp: Float,
        useMaxTok: Int,
        onDelta: (String) -> Unit,
        onStatus: ((String) -> Unit)?,
        onDone: () -> Unit,
    ) {
        val modelLabel = meta.optString("name", File(modelPath).nameWithoutExtension)
        val accelMode = getAcceleratorMode()
        val wantMm = if (!imageBase64.isNullOrBlank()) mmprojPath else if (mmprojPath.isNotEmpty() && File(mmprojPath).isFile) mmprojPath else ""

        val needsStart = activeType != "llm_server" ||
            activeModelPath != modelPath ||
            activeMmprojPath != wantMm ||
            activeLlmAccelMode != accelMode ||
            activeLlmProcess == null ||
            activeLlmProcess?.isAlive != true ||
            activeLlmPort <= 0

        if (needsStart) {
            releaseNativeUnsafe()
            System.gc()
            try {
                startLlamaServerProcess(bin, modelPath, wantMm, accelMode, modelLabel, onStatus, safeGpuMode = preferLlmSafeGpu)
            } catch (vkErr: Throwable) {
                val isVulkanMode = accelMode != "cpu" && detectVulkanGpuName() != null
                if (isVulkanMode && !preferLlmSafeGpu && !chatCancelled) {
                    diag("W", "$accelMode llama-server failed (${vkErr.message}); retrying on Vulkan GPU in safe mode")
                    preferLlmSafeGpu = true
                    onStatus?.invoke("Vulkan GPU safe retry → loading $modelLabel…")
                    try {
                        startLlamaServerProcess(bin, modelPath, wantMm, accelMode, modelLabel, onStatus, safeGpuMode = true)
                    } catch (retryErr: Throwable) {
                        if ((accelMode == "hybrid" || accelMode == "npu") && !chatCancelled) {
                            diag("W", "$accelMode safe GPU llama-server failed (${retryErr.message}); retrying on CPU")
                            onStatus?.invoke("Accelerator fallback → loading $modelLabel on CPU…")
                            startLlamaServerProcess(bin, modelPath, wantMm, "cpu", modelLabel, onStatus, safeGpuMode = false)
                        } else if (accelMode == "gpu" && !chatCancelled) {
                            throw IllegalStateException("GPU Only mode failed (${retryErr.message}). Try switching accelerator to GPU + CPU (Hybrid) for large models.")
                        } else {
                            throw retryErr
                        }
                    }
                } else if ((accelMode == "hybrid" || accelMode == "npu") && !chatCancelled) {
                    diag("W", "$accelMode llama-server failed (${vkErr.message}); retrying on CPU")
                    onStatus?.invoke("Accelerator fallback → loading $modelLabel on CPU…")
                    startLlamaServerProcess(bin, modelPath, wantMm, "cpu", modelLabel, onStatus, safeGpuMode = false)
                } else if (accelMode == "gpu" && !chatCancelled) {
                    throw IllegalStateException("GPU Only mode failed (${vkErr.message}). Try switching accelerator to GPU + CPU (Hybrid) for large models.")
                } else {
                    throw vkErr
                }
            }
            activeType = "llm_server"
            activeModelPath = modelPath
            activeMmprojPath = wantMm
        }

        val port = activeLlmPort
        val backendTag = activeLlmBackend.ifBlank { "Vulkan GPU + CPU" }

        // Build OpenAI chat messages payload (including multimodal image_url when attached).
        val apiMsgs = JSONArray()
        var lastUserIdx = -1
        for (i in 0 until msgs.length()) {
            val m = msgs.optJSONObject(i) ?: continue
            val role = m.optString("role", "user")
            val content = m.optString("content", "")
            if (content.isNotEmpty()) {
                if (role == "user") lastUserIdx = apiMsgs.length()
                apiMsgs.put(JSONObject().put("role", role).put("content", content))
            }
        }
        if (!imageBase64.isNullOrBlank()) {
            val dataUrl = if (imageBase64.startsWith("data:")) imageBase64 else "data:image/jpeg;base64,$imageBase64"
            val parts = JSONArray()
                .put(JSONObject().put("type", "image_url").put("image_url", JSONObject().put("url", dataUrl)))
            if (lastUserIdx >= 0) {
                val uText = apiMsgs.getJSONObject(lastUserIdx).optString("content", "Describe this image.")
                parts.put(JSONObject().put("type", "text").put("text", uText))
                apiMsgs.getJSONObject(lastUserIdx).put("content", parts)
            } else {
                parts.put(JSONObject().put("type", "text").put("text", "Describe this image."))
                apiMsgs.put(JSONObject().put("role", "user").put("content", parts))
            }
        }

        val payload = JSONObject().apply {
            put("model", modelLabel)
            put("messages", apiMsgs)
            put("temperature", useTemp.toDouble())
            put("max_tokens", useMaxTok)
            put("stream", true)
            put("timings_per_token", false)
        }

        val reqStartMs = System.currentTimeMillis()
        onStatus?.invoke("$backendTag · Prefilling prompt…")

        val conn = (URL("http://127.0.0.1:$port/v1/chat/completions").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            doInput = true
            connectTimeout = 10_000
            readTimeout = 300_000
            setRequestProperty("Content-Type", "application/json")
        }
        activeLlmConn = conn
        try {
            conn.outputStream.use { out ->
                out.write(payload.toString().toByteArray(Charsets.UTF_8))
                out.flush()
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                val errBody = (conn.errorStream ?: conn.inputStream)?.bufferedReader()?.use { it.readText() } ?: ""
                throw java.io.IOException("Local LLM HTTP $code: ${errBody.take(200)}")
            }
            var firstTokMs = 0L
            var genTokens = 0
            var lastMetricMs = 0L
            BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { br ->
                while (true) {
                    if (chatCancelled) break
                    val line = br.readLine() ?: break
                    val trimmed = line.trim()
                    if (!trimmed.startsWith("data:")) continue
                    val dataStr = trimmed.removePrefix("data:").trim()
                    if (dataStr == "[DONE]" || dataStr.isEmpty()) break
                    val obj = try { JSONObject(dataStr) } catch (_: Throwable) { continue }
                    val choices = obj.optJSONArray("choices")
                    val deltaObj = choices?.optJSONObject(0)?.optJSONObject("delta")
                    val piece = deltaObj?.optString("content", "") ?: ""
                    val reasoning = deltaObj?.optString("reasoning_content", "") ?: ""
                    val combined = if (reasoning.isNotEmpty() && piece.isEmpty()) reasoning else piece
                    if (combined.isNotEmpty()) {
                        val now = System.currentTimeMillis()
                        if (firstTokMs == 0L) firstTokMs = now
                        genTokens++
                        onDelta(combined)
                        if (now - lastMetricMs >= 260L) {
                            lastMetricMs = now
                            val genSec = ((now - firstTokMs) / 1000.0).coerceAtLeast(0.1)
                            val tps = genTokens / genSec
                            val etaPart = if (useMaxTok > genTokens && tps > 0.5 && genTokens >= 8) {
                                " · max ETA ${formatEta((useMaxTok - genTokens) / tps)}"
                            } else ""
                            onStatus?.invoke(String.format(Locale.US, "%s · %.1f tok/s · %d tok%s", backendTag, tps, genTokens, etaPart))
                        }
                    }
                    val timings = obj.optJSONObject("timings")
                    if (timings != null) {
                        val predTps = timings.optDouble("predicted_per_second", 0.0)
                        val promptTps = timings.optDouble("prompt_per_second", 0.0)
                        val predN = timings.optInt("predicted_n", genTokens)
                        if (predTps > 0.0) {
                            onStatus?.invoke(
                                String.format(
                                    Locale.US,
                                    "%s · %.1f tok/s (prefill %.0f tok/s) · %d tok",
                                    backendTag, predTps, promptTps, predN,
                                )
                            )
                        }
                    }
                }
            }
            if (firstTokMs > 0L && genTokens > 0) {
                val totalSec = ((System.currentTimeMillis() - reqStartMs) / 1000.0).coerceAtLeast(0.1)
                val genSec = ((System.currentTimeMillis() - firstTokMs) / 1000.0).coerceAtLeast(0.1)
                val tps = genTokens / genSec
                diag("I", "llama-server stream done tok=$genTokens tps=${String.format(Locale.US, "%.1f", tps)} total=${String.format(Locale.US, "%.1f", totalSec)}s")
            }
            onDone()
        } finally {
            activeLlmConn = null
            conn.disconnect()
        }
    }

    fun runChat(
        modelId: String,
        messagesJson: String,
        imageBase64: String?,
        temperature: Float = 0.7f,
        maxTokens: Int = 1024,
        onDelta: (String) -> Unit,
        onDone: () -> Unit,
        onError: (String) -> Unit,
        onStatus: ((String) -> Unit)? = null,
    ) {
        if (!busy.compareAndSet(false, true)) {
            onError("Phone inference engine is busy. Wait or press Stop first.")
            return
        }
        chatCancelled = false
        startNativeThread("minillama-llm-worker") {
            try {
                synchronized(nativeLock) {
                    val meta = findModel(modelId)
                        ?: throw IllegalStateException("No local phone LLM downloaded. Open Models tab to download a GGUF model.")
                    if (meta.optString("kind") != "llm") {
                        throw IllegalArgumentException("Selected model is Stable Diffusion, not a GGUF LLM.")
                    }
                    val modelPath = meta.optString("file_path")
                    val mmprojPath = meta.optString("mmproj_path", "")
                    if (!File(modelPath).isFile) throw IllegalStateException("Model file missing on device.")

                    val msgs = JSONArray(messagesJson)
                    var lastUserText = "Describe this image."
                    val pairs = mutableListOf<Pair<String, String>>()
                    for (i in 0 until msgs.length()) {
                        val m = msgs.optJSONObject(i) ?: continue
                        val role = m.optString("role", "user")
                        val content = m.optString("content", "")
                        if (content.isNotEmpty()) {
                            pairs.add(role to content)
                            if (role == "user") lastUserText = content
                        }
                    }

                    val hasImage = !imageBase64.isNullOrBlank()
                    val useTemp = temperature.takeIf { it.isFinite() }?.coerceIn(0.0f, 2.0f) ?: 0.7f
                    val useMaxTok = if (maxTokens > 0) maxTokens.coerceIn(16, 4096) else 1024
                    diag("I", "runChat start model=${meta.optString("name")} file=${File(modelPath).name} hasImage=$hasImage availMb=${availableRamMb()} accel=${getAcceleratorMode()} temp=$useTemp maxTok=$useMaxTok")

                    if (hasImage && (mmprojPath.isEmpty() || !File(mmprojPath).isFile)) {
                        throw IllegalArgumentException("Not supported by this model: attach a Vision GGUF (with mmproj) on Phone or switch to PC / Cloud.")
                    }

                    val llmBin = locateLlmServerBinary()
                    if (llmBin != null) {
                        pendingType = "llm_server"
                        runChatViaLlamaServer(
                            llmBin,
                            meta,
                            modelPath,
                            mmprojPath,
                            msgs,
                            imageBase64,
                            useTemp,
                            useMaxTok,
                            onDelta,
                            onStatus,
                            onDone,
                        )
                        return@synchronized
                    }

                    // Fallback to in-process com.llamatik if libminillama_llm.so is not present.
                    if (hasImage) {
                        pendingType = "vlm"
                        if (activeType != "vlm" || activeModelPath != modelPath || activeMmprojPath != mmprojPath) {
                            releaseNativeUnsafe()
                            diag("I", "MultimodalBridge.initModel start: ${File(modelPath).name}")
                            val ok = MultimodalBridge.initModel(modelPath, mmprojPath)
                            diag("I", "MultimodalBridge.initModel done: ok=$ok")
                            if (!ok) throw IllegalStateException("Failed to initialize vision GGUF model on phone.")
                            activeType = "vlm"
                            activeModelPath = modelPath
                            activeMmprojPath = mmprojPath
                        }
                        val imgBytes = Base64.decode(imageBase64.substringAfter("base64,", imageBase64), Base64.DEFAULT)
                        diag("I", "MultimodalBridge.analyzeImageBytesStream start bytes=${imgBytes.size}")
                        MultimodalBridge.analyzeImageBytesStream(
                            imgBytes,
                            lastUserText,
                            object : GenStream {
                                override fun onDelta(text: String) = onDelta(text)
                                override fun onComplete() {
                                    diag("I", "MultimodalBridge.analyzeImageBytesStream complete")
                                    onDone()
                                }
                                override fun onError(message: String) {
                                    diag("E", "MultimodalBridge stream error: $message")
                                    onError(message)
                                }
                            },
                        )
                    } else {
                        pendingType = "llm"
                        val threads = recommendedThreads()
                        val applyParams = {
                            LlamaBridge.updateGenerateParams(
                                useTemp,
                                useMaxTok,
                                0.9f,
                                40,
                                1.1f,
                                2048,
                                threads,
                                false,
                                false,
                                512,
                                99,
                            )
                        }
                        applyParams()
                        diag("I", "LlamaBridge params: threads=$threads useMmap=false batch=512 gpuLayers=99")
                        if (activeType != "llm" || activeModelPath != modelPath) {
                            releaseNativeUnsafe()
                            diag("I", "LlamaBridge.initGenerateModel start: ${File(modelPath).name}")
                            val ok = LlamaBridge.initGenerateModel(modelPath)
                            diag("I", "LlamaBridge.initGenerateModel done: ok=$ok")
                            if (!ok) throw IllegalStateException("Failed to initialize GGUF model on phone.")
                            activeType = "llm"
                            activeModelPath = modelPath
                            activeMmprojPath = ""
                        }
                        applyParams()
                        val formatted = try {
                            LlamaBridge.applyChatTemplate(pairs, true)
                        } catch (_: Throwable) {
                            null
                        } ?: buildString {
                            pairs.forEach { (r, c) -> append(r).append('\n').append(c).append('\n') }
                            append("assistant\n")
                        }
                        diag("I", "LlamaBridge.generateStream start promptChars=${formatted.length}")
                        LlamaBridge.generateStream(
                            formatted,
                            object : GenStream {
                                override fun onDelta(text: String) = onDelta(text)
                                override fun onComplete() {
                                    diag("I", "LlamaBridge.generateStream complete")
                                    onDone()
                                }
                                override fun onError(message: String) {
                                    diag("E", "LlamaBridge stream error: $message")
                                    onError(message)
                                }
                            },
                        )
                    }
                }
            } catch (t: Throwable) {
                if (chatCancelled) {
                    onDone()
                } else {
                    diag("E", "runChat failed: ${t.message}", t)
                    synchronized(nativeLock) {
                        releaseNativeUnsafe()
                    }
                    onError(t.message ?: t.javaClass.simpleName)
                }
            } finally {
                pendingType = ""
                busy.set(false)
            }
        }
    }

    private fun readLittleEndianU64(buf: ByteArray): Long {
        var v = 0L
        for (i in 0 until 8) {
            v = v or ((buf[i].toLong() and 0xFFL) shl (i * 8))
        }
        return v
    }

    private fun inspectSafetensorsHeader(file: File): String {
        if (!file.name.endsWith(".safetensors", ignoreCase = true)) {
            return "non-safetensors (${file.extension})"
        }
        return try {
            file.inputStream().use { inp ->
                val lenBuf = ByteArray(8)
                var read = 0
                while (read < 8) {
                    val n = inp.read(lenBuf, read, 8 - read)
                    if (n <= 0) break
                    read += n
                }
                if (read < 8) return "header-err: truncated length"
                val headerLen = readLittleEndianU64(lenBuf)
                if (headerLen !in 16L..(16L * 1024L * 1024L)) {
                    return "header-err: invalid headerLen=$headerLen"
                }
                val hdrBytes = ByteArray(headerLen.toInt())
                var off = 0
                while (off < hdrBytes.size) {
                    val n = inp.read(hdrBytes, off, hdrBytes.size - off)
                    if (n <= 0) break
                    off += n
                }
                if (off < hdrBytes.size) return "header-err: truncated json ($off/${hdrBytes.size})"
                val hdr = JSONObject(String(hdrBytes, Charsets.UTF_8))
                val dtypes = LinkedHashMap<String, Int>()
                var tensorCount = 0
                var hasClipG = false
                var hasVae = false
                var hasUnet = false
                val keys = hdr.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    if (k == "__metadata__") continue
                    tensorCount++
                    if (!hasClipG && k.contains("conditioner.embedders.1")) hasClipG = true
                    if (!hasVae && k.startsWith("first_stage_model")) hasVae = true
                    if (!hasUnet && k.startsWith("model.diffusion_model")) hasUnet = true
                    val dt = hdr.optJSONObject(k)?.optString("dtype", "?")?.takeIf { it.isNotBlank() } ?: "?"
                    dtypes[dt] = (dtypes[dt] ?: 0) + 1
                }
                "tensors=$tensorCount dtypes=$dtypes hasClipG=$hasClipG hasVae=$hasVae hasUnet=$hasUnet"
            }
        } catch (t: Throwable) {
            "header-err: ${t.message ?: t.javaClass.simpleName}"
        }
    }

    private fun locateSdCliBinary(): File {
        val nativeDir = File(context.applicationInfo.nativeLibraryDir)
        val bin = File(nativeDir, "libminillama_sd.so")
        if (!bin.isFile) {
            throw IllegalStateException(
                "On-device Stable Diffusion engine binary missing (${bin.absolutePath}). Reinstall the latest MiniLlama APK."
            )
        }
        if (!bin.canExecute()) {
            bin.setExecutable(true, false)
        }
        return bin
    }

    private val sdServerLogTail = ArrayDeque<String>(64)

    private fun startSdServerProcess(
        sdBin: File,
        modelFile: File,
        modelLabel: String,
        accelMode: String,
        sdProfile: String,
        quantType: String,
        threads: Int,
        disableCoopmat: Boolean = false,
        onProgress: (Int, String) -> Unit,
    ): Int {
        stopSdServerUnsafe()
        synchronized(sdServerLogTail) { sdServerLogTail.clear() }
        val port = pickFreeLoopbackPort()
        val gpuName = detectVulkanGpuName()
        val gpuId = detectVulkanDeviceId() ?: "Vulkan0"
        val npuId = detectNpuDeviceId()
        val npuHw = detectNpuHardwareName()

        val cmd = mutableListOf(
            sdBin.absolutePath,
            "--listen-ip", "127.0.0.1",
            "--listen-port", port.toString(),
            "-m", modelFile.absolutePath,
            "-t", threads.toString(),
            "--flash-attn", if (disableCoopmat) "off" else "on",
            "--conv-direct", "off",
            "--mmap",
            "--verbose",
        )
        if (quantType.isNotEmpty()) {
            cmd += listOf("--type", quantType)
        }
        val backendLabel = when (accelMode) {
            "cpu" -> {
                cmd += listOf("--backend", "cpu", "--auto-fit", "off")
                "CPU Only"
            }
            "gpu" -> {
                if (gpuName == null) {
                    throw IllegalStateException("GPU Only mode selected, but no Vulkan GPU was detected on this phone. Switch accelerator to CPU Only or GPU + CPU.")
                }
                cmd += listOf("--backend", gpuId, "--auto-fit", "off")
                "GPU Only · Vulkan ($gpuName)"
            }
            "npu" -> {
                when {
                    npuId != null -> {
                        cmd += listOf("--backend", npuId, "--auto-fit", "off")
                        "NPU (${npuHw ?: npuId})"
                    }
                    gpuName != null -> {
                        cmd += listOf("--backend", gpuId, "--auto-fit", "on")
                        "NPU (${npuHw ?: "Device"} · Vulkan GPU)"
                    }
                    else -> {
                        cmd += listOf("--backend", "cpu", "--auto-fit", "off")
                        "NPU (${npuHw ?: "Device"} · CPU)"
                    }
                }
            }
            else -> {
                if (gpuName != null) {
                    cmd += listOf("--backend", gpuId, "--auto-fit", "on")
                    "Vulkan GPU ($gpuName) + CPU"
                } else {
                    cmd += listOf("--backend", "cpu", "--auto-fit", "off")
                    "CPU"
                }
            }
        }

        val profileTag = when (sdProfile) {
            "turbo" -> "Turbo"
            "quality" -> "Max Quality"
            else -> "Balanced"
        }
        val fullTag = if (disableCoopmat) "$backendLabel · $profileTag (Safe GPU)" else "$backendLabel · $profileTag"
        diag("I", "MiniLlamaSD(sd-server) start port=$port backend=$fullTag quant=${quantType.ifEmpty { "native" }} safeGpu=$disableCoopmat threads=$threads model=${modelFile.name}")
        onProgress(5, "$fullTag · Warming up $modelLabel…")

        val proc = ProcessBuilder(cmd).apply {
            directory(context.cacheDir)
            environment()["GGML_VK_PIPELINE_CACHE_DIR"] = vkPipelineCacheDir.absolutePath
            // Serialize bounded Vulkan GPU submissions (~16 GFLOP / 24 nodes) so Android KGSL
            // never trips ErrorDeviceLost and HWUI stays smooth at full mobile GPU throughput.
            environment()["GGML_VK_SERIALIZE_SUBMISSIONS"] = "1"
            environment()["GGML_VK_MAX_NODES_PER_SUBMIT"] = "24"
            if (disableCoopmat) {
                environment()["GGML_VK_DISABLE_COOPMAT"] = "1"
            }
            redirectErrorStream(true)
        }.start()
        activeSdProcess = proc
        activeSdPort = port
        activeSdBackend = fullTag
        activeSdAccelMode = accelMode
        activeSdProfile = sdProfile
        activeSdQuantType = quantType
        activeSdDisableCoopmat = disableCoopmat

        Thread({
            try {
                BufferedReader(InputStreamReader(proc.inputStream, Charsets.UTF_8)).use { br ->
                    while (true) {
                        val line = br.readLine() ?: break
                        val trimmed = line.trim()
                        if (trimmed.isEmpty()) continue
                        synchronized(sdServerLogTail) {
                            if (sdServerLogTail.size >= 60) sdServerLogTail.removeFirst()
                            sdServerLogTail.addLast(trimmed)
                        }
                        val low = trimmed.lowercase(Locale.ROOT)
                        if (low.contains("detected model family") || low.contains("initializing backend") ||
                            low.contains("recovered pipeline") || low.contains("error") || low.contains("failed") ||
                            low.startsWith("[e]") || low.contains("loading tensors completed")
                        ) {
                            diag(if (low.startsWith("[e]") || low.contains("failed") || low.contains("error")) "E" else "I", "sd-server: ${trimmed.take(220)}")
                        }
                    }
                }
            } catch (_: Throwable) {
            }
        }, "minillama-sd-stderr").apply {
            isDaemon = true
            start()
        }

        val t0 = System.currentTimeMillis()
        val maxWaitMs = 90_000L
        var lastEmit = 0L
        while (System.currentTimeMillis() - t0 < maxWaitMs) {
            if (sdCancelled) {
                stopSdServerUnsafe()
                throw IllegalStateException("Image generation cancelled.")
            }
            if (!proc.isAlive) {
                val rc = proc.exitValue()
                val tailTxt = synchronized(sdServerLogTail) { sdServerLogTail.takeLast(10).joinToString(" | ") }
                diag("E", "sd-server exited early rc=$rc tail=$tailTxt")
                stopSdServerUnsafe()
                throw IllegalStateException("SD engine exited (code $rc): ${tailTxt.take(200)}")
            }
            val now = System.currentTimeMillis()
            if (now - lastEmit >= 450L) {
                lastEmit = now
                val sec = ((now - t0) / 1000L).coerceAtLeast(1L)
                onProgress(8, "$fullTag · Loading $modelLabel… (${sec}s)")
            }
            try {
                val hc = (URL("http://127.0.0.1:$port/sdcpp/v1/capabilities").openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 500
                    readTimeout = 500
                }
                try {
                    if (hc.responseCode == 200) {
                        val readySec = (System.currentTimeMillis() - t0) / 1000.0
                        diag("I", "MiniLlamaSD ready in ${String.format(Locale.US, "%.1f", readySec)}s ($fullTag)")
                        return port
                    }
                } finally {
                    hc.disconnect()
                }
            } catch (_: Throwable) {
            }
            Thread.sleep(160L)
        }
        stopSdServerUnsafe()
        throw IllegalStateException("Timed out starting MiniLlama SD engine for $modelLabel.")
    }

    fun runStableDiffusion(
        modelId: String,
        prompt: String,
        negativePrompt: String?,
        width: Int,
        height: Int,
        steps: Int,
        cfg: Float,
        seed: Long,
        initImageBase64: String?,
        strength: Float,
        onProgress: (Int, String) -> Unit,
        onDone: (String, String) -> Unit,
        onError: (String) -> Unit,
    ) {
        if (!busy.compareAndSet(false, true)) {
            onError("Phone inference engine is busy.")
            return
        }
        sdCancelled = false
        startNativeThread("minillama-sd-worker") {
            var tmpOutPng: File? = null
            var tmpInitPng: File? = null
            try {
                synchronized(nativeLock) {
                    val meta = findModel(modelId)
                        ?: throw IllegalStateException("No local Stable Diffusion checkpoint downloaded. Download SD 1.0, SD 1.5, Illustrious, or SDXL first.")
                    val family = meta.optString("family", "")
                    if (family !in listOf("sd10", "sd15", "illustrious", "sdxl", "flux", "sd3")) {
                        throw IllegalArgumentException("Not supported locally on phone: only SD 1.0, SD 1.5, Illustrious, and SDXL run locally on phone.")
                    }
                    val modelPath = meta.optString("file_path")
                    val modelFile = File(modelPath)
                    if (!modelFile.isFile) throw IllegalStateException("Checkpoint file missing on phone.")

                    val sdBin = locateSdCliBinary()
                    val modelLabel = meta.optString("name", modelFile.nameWithoutExtension)
                    val nameBlob = (modelLabel + " " + modelFile.name).lowercase(Locale.ROOT)
                    val isTurboModel = nameBlob.contains("turbo") || nameBlob.contains("lcm") || nameBlob.contains("lightning")
                    val isSd1 = family == "sd10" || family == "sd15"
                    val totalMb = totalRamMb()
                    val sizeMb = modelFile.length() / (1024L * 1024L)
                    val availMb = availableRamMb()
                    val accelMode = getAcceleratorMode()
                    val sdProfile = getSdProfile()
                    val gpuName = detectVulkanGpuName()
                    val npuId = detectNpuDeviceId()
                    val npuHw = detectNpuHardwareName()

                    val maxSide = if (isSd1) 1024 else 2048
                    val defSize = if (isSd1) 512 else if (totalMb >= 11000L) 768 else 512
                    val w = ((if (width > 0) width else defSize).coerceIn(256, maxSide) / 64) * 64
                    val h = ((if (height > 0) height else defSize).coerceIn(256, maxSide) / 64) * 64
                    val defaultSteps = when {
                        isTurboModel -> 4
                        sdProfile == "turbo" -> 12
                        sdProfile == "quality" -> 20
                        else -> 16
                    }
                    val useSteps = if (steps > 0) steps.coerceIn(1, 50) else defaultSteps
                    val useCfg = if (cfg.isFinite() && cfg > 0f) cfg.coerceIn(1.0f, 20.0f) else if (isTurboModel) 1.0f else 6.0f
                    val useStrength = strength.takeIf { it.isFinite() }?.coerceIn(0.05f, 1.0f) ?: 0.7f
                    val threads = recommendedThreads()

                    if (accelMode == "gpu" && gpuName == null) {
                        throw IllegalStateException("GPU Only mode selected, but no Vulkan GPU was detected on this phone. Switch accelerator to CPU Only or GPU + CPU.")
                    }
                    if (sizeMb > 3500L && availMb in 1L..2200L && activeType != "sd_server") {
                        throw IllegalStateException(
                            "Not enough free RAM (${availMb} MB available) for ${sizeMb} MB checkpoint. Close background apps or use an SD 1.5 checkpoint."
                        )
                    }

                    // Mobile weight precision: pre-quantized GGUF checkpoints run natively with zero
                    // conversion; large FP16/FP8 safetensors use Q4_0 in Turbo mode (4x smaller memory
                    // bandwidth, native dp4a Vulkan speed!) and Q8_0 in Balanced mode.
                    val isSafetensors = modelFile.name.endsWith(".safetensors", ignoreCase = true) ||
                        modelFile.name.endsWith(".ckpt", ignoreCase = true)
                    val highResHeadroomNeeded = (w.toLong() * h.toLong()) > (1280L * 1280L)
                    val quantType = if (!isSafetensors) {
                        ""
                    } else when (sdProfile) {
                        "turbo" -> if (sizeMb > 2800L) "q4_0" else "q8_0"
                        "quality" -> if (sizeMb > 4200L && availMb in 1L..(if (highResHeadroomNeeded) 7500L else 4800L)) "q8_0" else ""
                        else -> if (sizeMb > 2800L || (highResHeadroomNeeded && sizeMb > 1800L)) "q8_0" else ""
                    }

                    val headerSummary = inspectSafetensorsHeader(modelFile)
                    diag("I", "MiniLlamaSD start file=${modelFile.name} family=$family profile=$sdProfile quant=${quantType.ifEmpty { "native" }} sizeMb=$sizeMb availMb=$availMb totalMb=$totalMb ${w}x${h} steps=$useSteps cfg=$useCfg threads=$threads accel=$accelMode gpu=${gpuName ?: "none"} npu=${npuId ?: npuHw ?: "none"} initImg=${!initImageBase64.isNullOrBlank()}")
                    diag("I", "SD header: $headerSummary")

                    var initDataB64: String? = null
                    if (!initImageBase64.isNullOrBlank()) {
                        val rawBytes = Base64.decode(initImageBase64.substringAfter("base64,", initImageBase64), Base64.DEFAULT)
                        val tmpPng = File(context.cacheDir, "sd_init_${System.currentTimeMillis()}.png")
                        tmpInitPng = tmpPng
                        writeScaledInitPng(rawBytes, w, h, tmpPng)
                        initDataB64 = Base64.encodeToString(tmpPng.readBytes(), Base64.NO_WRAP)
                    }

                    val sampleMethod = when {
                        isTurboModel -> "euler"
                        sdProfile == "turbo" -> "dpm++2m"
                        else -> "euler_a"
                    }
                    val scheduler = when {
                        isTurboModel -> "sgm_uniform"
                        else -> "karras"
                    }
                    val (cacheMode, cacheOpt) = when {
                        isTurboModel || useSteps <= 6 || sdProfile == "quality" -> "disabled" to ""
                        sdProfile == "turbo" -> "ucache" to "threshold=0.25,start=0.15,end=0.92"
                        else -> "ucache" to "threshold=0.12,start=0.20,end=0.88"
                    }
                    val needVaeTiling = (w.toLong() * h.toLong()) > (768L * 768L) || totalMb < 7000L
                    val vaeTilePx = if (totalMb >= 10000L) 512 else 384

                    fun submitAndPollOnWarmServer(attemptAccel: String, disableCoopmat: Boolean = false): ByteArray {
                        val needsServerStart = activeType != "sd_server" ||
                            activeModelPath != modelPath ||
                            activeSdAccelMode != attemptAccel ||
                            activeSdQuantType != quantType ||
                            activeSdDisableCoopmat != disableCoopmat ||
                            activeSdProcess == null ||
                            activeSdProcess?.isAlive != true ||
                            activeSdPort <= 0

                        if (needsServerStart) {
                            pendingType = "sd"
                            releaseNativeUnsafe()
                            System.gc()
                            startSdServerProcess(
                                sdBin, modelFile, modelLabel, attemptAccel, sdProfile, quantType, threads, disableCoopmat, onProgress,
                            )
                            activeType = "sd_server"
                            activeModelPath = modelPath
                            activeMmprojPath = ""
                        } else {
                            onProgress(10, "${activeSdBackend.ifBlank { "MiniLlama SD" }} · Warm engine ready — starting…")
                        }

                        val port = activeSdPort
                        val backendLabel = activeSdBackend.ifBlank { "MiniLlama SD" }
                        val reqBody = JSONObject().apply {
                            put("prompt", prompt)
                            put("negative_prompt", (negativePrompt ?: "").trim())
                            put("width", w)
                            put("height", h)
                            put("seed", if (seed >= 0L) seed else -1L)
                            put("batch_count", 1)
                            put("output_format", "png")
                            put("preview", "none")
                            put("cache_mode", cacheMode)
                            if (cacheOpt.isNotEmpty()) put("cache_option", cacheOpt)
                            if (initDataB64 != null) {
                                put("init_image", initDataB64)
                                put("strength", useStrength.toDouble())
                            }
                            put("sample_params", JSONObject().apply {
                                put("sample_method", sampleMethod)
                                put("scheduler", scheduler)
                                put("sample_steps", useSteps)
                                put("guidance", JSONObject().apply {
                                    put("txt_cfg", useCfg.toDouble())
                                })
                            })
                            put("vae_tiling_params", JSONObject().apply {
                                put("enabled", needVaeTiling)
                                if (needVaeTiling) {
                                    put("tile_size_w", vaeTilePx)
                                    put("tile_size_h", vaeTilePx)
                                    put("target_overlap", 0.25)
                                }
                            })
                        }

                        val submitConn = (URL("http://127.0.0.1:$port/sdcpp/v1/img_gen").openConnection() as HttpURLConnection).apply {
                            requestMethod = "POST"
                            doOutput = true
                            doInput = true
                            connectTimeout = 10_000
                            readTimeout = 30_000
                            setRequestProperty("Content-Type", "application/json")
                        }
                        val jobId = try {
                            submitConn.outputStream.use { out ->
                                out.write(reqBody.toString().toByteArray(Charsets.UTF_8))
                                out.flush()
                            }
                            val code = submitConn.responseCode
                            val respTxt = (if (code in 200..299) submitConn.inputStream else submitConn.errorStream)
                                ?.bufferedReader(Charsets.UTF_8)?.use { it.readText() } ?: ""
                            if (code !in 200..299) {
                                throw java.io.IOException("MiniLlama SD submit failed (HTTP $code): ${respTxt.take(220)}")
                            }
                            JSONObject(respTxt).optString("id", "").also {
                                if (it.isEmpty()) throw java.io.IOException("MiniLlama SD did not return a job ID")
                            }
                        } finally {
                            submitConn.disconnect()
                        }

                        activeSdJobId = jobId
                        val jobStartMs = System.currentTimeMillis()
                        var lastPct = 10
                        try {
                            while (true) {
                                if (sdCancelled) {
                                    throw IllegalStateException("Image generation cancelled.")
                                }
                                if (activeSdProcess?.isAlive != true) {
                                    val rc = try { activeSdProcess?.exitValue() ?: -1 } catch (_: Throwable) { -1 }
                                    val tailTxt = synchronized(sdServerLogTail) { sdServerLogTail.takeLast(8).joinToString(" | ") }
                                    throw IllegalStateException("MiniLlama SD exited unexpectedly (code $rc): ${tailTxt.take(200)}")
                                }
                                val pollConn = (URL("http://127.0.0.1:$port/sdcpp/v1/jobs/$jobId").openConnection() as HttpURLConnection).apply {
                                    requestMethod = "GET"
                                    connectTimeout = 5000
                                    readTimeout = 10_000
                                }
                                val jobJson = try {
                                    val code = pollConn.responseCode
                                    val txt = (if (code in 200..299) pollConn.inputStream else pollConn.errorStream)
                                        ?.bufferedReader(Charsets.UTF_8)?.use { it.readText() } ?: ""
                                    if (code !in 200..299) {
                                        throw java.io.IOException("MiniLlama SD poll HTTP $code: ${txt.take(180)}")
                                    }
                                    JSONObject(txt)
                                } finally {
                                    pollConn.disconnect()
                                }

                                val status = jobJson.optString("status", "")
                                val prog = jobJson.optJSONObject("progress")
                                if (prog != null && status == "generating") {
                                    val stage = prog.optString("stage", "").lowercase(Locale.ROOT)
                                    val detail = prog.optString("detail", "")
                                    val done = prog.optInt("completed", 0)
                                    val tot = prog.optInt("total", 0)
                                    val stageMs = prog.optLong("stage_elapsed_ms", 0L)
                                    val stageSec = (stageMs / 1000.0).coerceAtLeast(0.1)
                                    val frac = if (tot > 0) (done.toFloat() / tot.toFloat()).coerceIn(0f, 1f) else 0f
                                    val speedAndEta = if (done > 0 && tot > done && stageSec >= 0.3) {
                                        val sPerIt = stageSec / done.toDouble()
                                        val etaSec = sPerIt * (tot - done).toDouble()
                                        val spd = if (sPerIt >= 1.0) String.format(Locale.US, "%.2fs/it", sPerIt)
                                        else String.format(Locale.US, "%.1fit/s", 1.0 / sPerIt)
                                        " · $spd · ETA ${formatEta(etaSec)}"
                                    } else ""

                                    when {
                                        stage.contains("load") || stage.contains("init") -> {
                                            val pct = (10 + (frac * 12f).toInt()).coerceIn(10, 22)
                                            lastPct = maxOf(lastPct, pct)
                                            val cnt = if (tot > 0) " ($done/$tot)" else ""
                                            onProgress(lastPct, "$backendLabel · Loading weights$cnt$speedAndEta")
                                        }
                                        stage.contains("cond") || stage.contains("prompt") || stage.contains("encode") -> {
                                            lastPct = maxOf(lastPct, 23)
                                            onProgress(lastPct, "$backendLabel · Encoding prompt…")
                                        }
                                        stage.contains("sampl") || stage.contains("denois") -> {
                                            val pct = (25 + (frac * 59f).toInt()).coerceIn(25, 84)
                                            lastPct = maxOf(lastPct, pct)
                                            val stepTxt = if (tot > 0) "Step $done/$tot" else (detail.ifBlank { "Sampling…" })
                                            onProgress(lastPct, "$backendLabel · $stepTxt$speedAndEta")
                                        }
                                        stage.contains("vae") || stage.contains("decod") -> {
                                            val pct = (85 + (frac * 11f).toInt()).coerceIn(85, 96)
                                            lastPct = maxOf(lastPct, pct)
                                            val tileTxt = if (tot > 1) "VAE tile $done/$tot" else "Decoding VAE…"
                                            onProgress(lastPct, "$backendLabel · $tileTxt$speedAndEta")
                                        }
                                        else -> {
                                            val elSec = ((System.currentTimeMillis() - jobStartMs) / 1000L).coerceAtLeast(1L)
                                            val label = detail.ifBlank { stage.ifBlank { "Working" } }
                                            onProgress(lastPct, "$backendLabel · $label (${elSec}s)")
                                        }
                                    }
                                }

                                when (status) {
                                    "completed" -> {
                                        val imgs = jobJson.optJSONObject("result")?.optJSONArray("images")
                                        val b64 = imgs?.optJSONObject(0)?.optString("b64_json", "") ?: ""
                                        if (b64.isEmpty()) throw IllegalStateException("MiniLlama SD returned empty image output.")
                                        val totalSec = (System.currentTimeMillis() - jobStartMs) / 1000.0
                                        diag("I", "MiniLlamaSD job $jobId completed in ${String.format(Locale.US, "%.1f", totalSec)}s (${w}x${h}, $useSteps steps, $sampleMethod/$scheduler, cache=$cacheMode)")
                                        return Base64.decode(b64.substringAfter("base64,", b64), Base64.DEFAULT)
                                    }
                                    "cancelled" -> {
                                        throw IllegalStateException("Image generation cancelled.")
                                    }
                                    "failed" -> {
                                        val errMsg = jobJson.optJSONObject("error")?.optString("message", "")
                                            ?.ifBlank { null }
                                            ?: synchronized(sdServerLogTail) { sdServerLogTail.takeLast(6).joinToString(" | ") }
                                        throw IllegalStateException(errMsg.ifBlank { "Generation failed inside MiniLlama SD" })
                                    }
                                }
                                Thread.sleep(220L)
                            }
                        } finally {
                            activeSdJobId = ""
                        }
                    }

                    val pngBytes = try {
                        submitAndPollOnWarmServer(accelMode, disableCoopmat = preferSdDisableCoopmat)
                    } catch (primaryErr: Throwable) {
                        val isVulkanMode = accelMode != "cpu" && gpuName != null
                        val logsBlob = synchronized(sdServerLogTail) { sdServerLogTail.joinToString(" ") }.lowercase(Locale.ROOT)
                        val isGpuFault = logsBlob.contains("devicelost") || logsBlob.contains("device lost") || logsBlob.contains("createcomputepipeline")
                        if (isVulkanMode && !preferSdDisableCoopmat && isGpuFault && !sdCancelled) {
                            // Retry on Vulkan GPU with cooperative matrices disabled (avoids Adreno driver hangs
                            // while keeping full Vulkan GPU + dp4a INT8 acceleration!).
                            diag("W", "MiniLlamaSD $accelMode hit Vulkan GPU fault; retrying on Vulkan GPU in safe shader mode")
                            preferSdDisableCoopmat = true
                            stopSdServerUnsafe()
                            onProgress(6, "Vulkan GPU safe retry → warming up $modelLabel…")
                            try {
                                submitAndPollOnWarmServer(accelMode, disableCoopmat = true)
                            } catch (retryErr: Throwable) {
                                if ((accelMode == "hybrid" || accelMode == "npu") && !sdCancelled) {
                                    diag("W", "MiniLlamaSD $accelMode safe GPU retry failed (${retryErr.message}); falling back to CPU")
                                    stopSdServerUnsafe()
                                    onProgress(6, "Accelerator fallback → running $modelLabel on CPU…")
                                    submitAndPollOnWarmServer("cpu", disableCoopmat = false)
                                } else if (accelMode == "gpu" && !sdCancelled) {
                                    stopSdServerUnsafe()
                                    throw IllegalStateException("GPU Only generation failed: ${retryErr.message}. Try switching accelerator to GPU + CPU (Hybrid).")
                                } else {
                                    throw retryErr
                                }
                            }
                        } else if ((accelMode == "hybrid" || accelMode == "npu") && !sdCancelled) {
                            diag("W", "MiniLlamaSD $accelMode attempt failed (${primaryErr.message}); retrying on CPU")
                            stopSdServerUnsafe()
                            onProgress(6, "Accelerator fallback → running $modelLabel on CPU…")
                            submitAndPollOnWarmServer("cpu", disableCoopmat = false)
                        } else if (accelMode == "gpu" && !sdCancelled) {
                            stopSdServerUnsafe()
                            throw IllegalStateException("GPU Only generation failed: ${primaryErr.message}. Try switching accelerator to GPU + CPU (Hybrid).")
                        } else {
                            throw primaryErr
                        }
                    }

                    val ts = System.currentTimeMillis()
                    val outName = "phone_sd_${ts}.png"
                    val outPng = File(context.cacheDir, outName).apply { writeBytes(pngBytes) }
                    tmpOutPng = outPng

                    onProgress(97, "Saving to hidden Local Media vault...")
                    val entry = vault.upsertDownloadedItem(
                        "phone_sd_${ts}",
                        outName,
                        "image",
                        System.currentTimeMillis() / 1000.0,
                        outPng,
                    )
                    diag("I", "MiniLlamaSD generation saved=${entry.optString("name")} bytes=${outPng.length()}")
                    onProgress(100, "Done!")
                    onDone(entry.optString("local_url"), entry.optString("name"))
                }
            } catch (t: Throwable) {
                diag("E", "runStableDiffusion failed: ${t.message}", t)
                if (activeSdProcess?.isAlive != true) {
                    synchronized(nativeLock) { stopSdServerUnsafe() }
                }
                onError(t.message ?: t.javaClass.simpleName)
            } finally {
                try { tmpOutPng?.delete() } catch (_: Throwable) {}
                try { tmpInitPng?.delete() } catch (_: Throwable) {}
                pendingType = ""
                busy.set(false)
            }
        }
    }

    @Volatile private var cachedHfTrendingTs: Long = 0L
    @Volatile private var cachedHfGgufJson: String = ""
    @Volatile private var cachedHfImgJson: String = ""

    private fun fetchAnonymousPublicJson(staticUrl: String): String {
        val conn = (URL(staticUrl).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            instanceFollowRedirects = false
            useCaches = false
            connectTimeout = 5000
            readTimeout = 6000
            // Strictly generic headers: zero phone model, Android build, RAM, GPU, or cookies ever sent
            setRequestProperty("User-Agent", "Mozilla/5.0")
            setRequestProperty("Accept", "application/json")
        }
        return try {
            if (conn.responseCode in 200..299) {
                conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            } else {
                ""
            }
        } catch (_: Throwable) {
            ""
        } finally {
            conn.disconnect()
        }
    }

    private fun round1(v: Double): Double = kotlin.math.round(v * 10.0) / 10.0

    fun fetchPhoneRecommendationsAsync(forceRefresh: Boolean, onDone: (JSONObject) -> Unit) {
        Thread {
            // STEP 1: Check real-time AVAILABLE memory on the phone FIRST
            val totalMb = totalRamMb()
            val availMb = availableRamMb()
            val modelLoaded = activeModelPath.isNotEmpty() || activeLlmProcess != null || activeSdProcess != null
            val hasVulkan = detectVulkanGpuName() != null

            val totalGb = round1((totalMb.coerceAtLeast(1024L)) / 1024.0)
            val availGb = round1((availMb.coerceAtLeast(256L)) / 1024.0)
            val usedGb = round1((totalGb - availGb).coerceAtLeast(0.0))
            // Reserve 1.0 GB safety margin for Android OS & WebView out of currently AVAILABLE memory
            val budgetGb = round1((availGb - 1.0).coerceAtLeast(0.0))

            // Installed phone models check (100% local)
            val installedFiles = mutableSetOf<String>()
            synchronized(manifestLock) {
                val arr = readManifestArray()
                for (i in 0 until arr.length()) {
                    val o = arr.optJSONObject(i) ?: continue
                    installedFiles.add(File(o.optString("file_path", "")).name.lowercase(Locale.ROOT))
                    installedFiles.add(o.optString("name", "").lowercase(Locale.ROOT))
                }
            }

            // STEP 2: Fetch static anonymous public Hugging Face trending feeds (zero phone data sent)
            val now = System.currentTimeMillis()
            var ggufRaw = cachedHfGgufJson
            var imgRaw = cachedHfImgJson
            if (forceRefresh || ggufRaw.isEmpty() || (now - cachedHfTrendingTs) > 600_000L) {
                val gFetched = fetchAnonymousPublicJson(
                    "https://huggingface.co/api/models?filter=gguf&sort=trendingScore&direction=-1&limit=48&expand[]=gguf&expand[]=likes&expand[]=siblings&expand[]=pipeline_tag"
                )
                val iFetched = fetchAnonymousPublicJson(
                    "https://huggingface.co/api/models?pipeline_tag=text-to-image&sort=trendingScore&direction=-1&limit=20&expand[]=siblings&expand[]=likes"
                )
                if (gFetched.isNotEmpty()) {
                    ggufRaw = gFetched
                    cachedHfGgufJson = gFetched
                    cachedHfTrendingTs = now
                }
                if (iFetched.isNotEmpty()) {
                    imgRaw = iFetched
                    cachedHfImgJson = iFetched
                }
            }

            val liveOk = ggufRaw.isNotEmpty()
            val llmOut = JSONArray()
            val imgOut = JSONArray()
            val seenLlm = mutableSetOf<String>()
            val seenImg = mutableSetOf<String>()
            val paramRegex = Regex("(?:^|[-_/ ])(\\d+(?:\\.\\d+)?)\\s*[bB](?:[-_/. ]|$)")
            val splitRegex = Regex("-\\d{5}-of-\\d{5}\\.(?:gguf|safetensors)$", RegexOption.IGNORE_CASE)
            val badLlmKw = listOf(
                "embed", "rerank", "bge-", "whisper", "kokoro", "orpheus", "parakeet", "canary",
                "flux", "sdxl", "stable-diffusion", "illustrious", "wan", "ltx", "hunyuan", "mochi", "cogvideo", "ace-step", "acestep"
            )

            // STEP 3: Filter 100% locally against available memory budgetGb
            if (ggufRaw.isNotEmpty()) {
                try {
                    val rows = JSONArray(ggufRaw)
                    for (idx in 0 until rows.length()) {
                        if (llmOut.length() >= 8) break
                        val row = rows.optJSONObject(idx) ?: continue
                        val repoId = row.optString("id", "").trim()
                        val lowId = repoId.lowercase(Locale.ROOT)
                        if (!repoId.contains("/")) continue
                        if (badLlmKw.any { lowId.contains(it) }) continue
                        val ptag = row.optString("pipeline_tag", "").lowercase(Locale.ROOT)
                        if (ptag.isNotEmpty() && ptag !in listOf("text-generation", "image-text-to-text", "conversational", "any-to-any")) continue

                        var paramsB = 0.0
                        val ggufObj = row.optJSONObject("gguf")
                        if (ggufObj != null && ggufObj.optDouble("total", 0.0) > 5e7) {
                            paramsB = ggufObj.optDouble("total", 0.0) / 1e9
                        } else {
                            val m = paramRegex.find(repoId)
                            if (m != null) paramsB = m.groupValues[1].toDoubleOrNull() ?: 0.0
                        }
                        if (paramsB <= 0.05) continue

                        val sibs = row.optJSONArray("siblings")
                        var hasVision = false
                        var mmprojFile = ""
                        val files = mutableListOf<String>()
                        if (sibs != null) {
                            for (sIdx in 0 until sibs.length()) {
                                val rfn = sibs.optJSONObject(sIdx)?.optString("rfilename", "") ?: ""
                                val low = rfn.lowercase(Locale.ROOT)
                                if (low.contains("mmproj") && low.endsWith(".gguf")) {
                                    hasVision = true
                                    if (mmprojFile.isEmpty() || low.contains("q8_0") || low.contains("f16")) mmprojFile = rfn
                                    continue
                                }
                                if (!low.endsWith(".gguf") || splitRegex.containsMatchIn(low)) continue
                                files.add(rfn)
                            }
                        }
                        if (files.isEmpty()) continue

                        val prefs = listOf("Q4_K_M" to 0.62, "Q4_K_S" to 0.58, "IQ4_XS" to 0.55, "Q4_0" to 0.58, "Q8_0" to 1.10)
                        var chosenFile = ""
                        var quant = "Q4_K_M"
                        var bpp = 0.62
                        for ((qName, qBpp) in prefs) {
                            val hit = files.firstOrNull { it.uppercase(Locale.ROOT).contains(qName) }
                            if (hit != null) {
                                chosenFile = hit
                                quant = qName
                                bpp = qBpp
                                break
                            }
                        }
                        if (chosenFile.isEmpty()) chosenFile = files.first()

                        val estGb = round1((paramsB * bpp + (if (hasVision) 0.45 else 0.30)).coerceAtLeast(0.4))
                        if (estGb > budgetGb) continue
                        if (!seenLlm.add(lowId)) continue

                        val cleanName = repoId.substringAfter('/').replace(Regex("[-_]?GGUF$", RegexOption.IGNORE_CASE), "")
                        val safeFn = chosenFile.substringAfterLast('/').replace(Regex("[^A-Za-z0-9._-]"), "_").lowercase(Locale.ROOT)
                        val isInst = installedFiles.contains(safeFn) || installedFiles.contains(cleanName.lowercase(Locale.ROOT))

                        val tags = JSONArray().put("Trending #${idx + 1}").put(quant)
                        if (hasVision) tags.put("Vision")

                        llmOut.put(JSONObject().apply {
                            put("id", repoId)
                            put("name", cleanName)
                            put("spec", "$repoId:$chosenFile")
                            put("mmproj_source", if (mmprojFile.isNotEmpty()) "hf:$repoId:$mmprojFile" else "")
                            put("quant", quant)
                            put("params_b", round1(paramsB))
                            put("est_gb", estGb)
                            put("vision", hasVision)
                            put("trending", true)
                            put("installed", isInst)
                            put("fits", true)
                            put("desc", "Trending on Hugging Face · ~${estGb} GB $quant GGUF (fits ${availGb} GB free memory).")
                            put("tags", tags)
                        })
                    }
                } catch (_: Throwable) {}
            }

            // Curated phone GGUF fallbacks strictly filtered by est_gb <= budgetGb
            data class CurLlm(val id: String, val name: String, val spec: String, val mm: String, val quant: String, val est: Double, val vis: Boolean, val desc: String)
            val curLlms = listOf(
                CurLlm("Qwen/Qwen3-4B-GGUF", "Qwen3 4B", "Qwen/Qwen3-4B-GGUF:Qwen3-4B-Q4_K_M.gguf", "", "Q4_K_M", 2.9, false, "Strong 4B hybrid thinking + chat GGUF for phones with ≥ 4 GB free memory."),
                CurLlm("bartowski/Llama-3.2-3B-Instruct-GGUF", "Llama 3.2 3B Instruct", "bartowski/Llama-3.2-3B-Instruct-GGUF:Llama-3.2-3B-Instruct-Q4_K_M.gguf", "", "Q4_K_M", 2.1, false, "Crisp 3B local assistant for phones with ≥ 3.1 GB free memory."),
                CurLlm("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "Qwen2.5 1.5B Instruct", "Qwen/Qwen2.5-1.5B-Instruct-GGUF:qwen2.5-1.5b-instruct-q4_k_m.gguf", "", "Q4_K_M", 1.1, false, "Fast everyday on-device chat model (~1.1 GB)."),
                CurLlm("Qwen/Qwen3-0.6B-GGUF", "Qwen3 0.6B", "Qwen/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q8_0.gguf", "", "Q8_0", 0.7, false, "Ultra-light instant reasoning & chat GGUF (~700 MB)."),
                CurLlm("ggml-org/SmolVLM-256M-Instruct-GGUF", "SmolVLM 256M Vision", "ggml-org/SmolVLM-256M-Instruct-GGUF:SmolVLM-256M-Instruct-Q8_0.gguf", "hf:ggml-org/SmolVLM-256M-Instruct-GGUF:mmproj-SmolVLM-256M-Instruct-Q8_0.gguf", "Q8_0", 0.5, true, "Tiny fast Vision + Chat GGUF (~350 MB) for camera & image Q&A.")
            )
            for (c in curLlms) {
                if (llmOut.length() >= 8) break
                if (c.est > budgetGb) continue
                if (!seenLlm.add(c.id.lowercase(Locale.ROOT))) continue
                val fn = c.spec.substringAfterLast(':').lowercase(Locale.ROOT)
                val tags = JSONArray().put(c.quant)
                if (c.vis) tags.put("Vision")
                llmOut.put(JSONObject().apply {
                    put("id", c.id)
                    put("name", c.name)
                    put("spec", c.spec)
                    put("mmproj_source", c.mm)
                    put("quant", c.quant)
                    put("est_gb", c.est)
                    put("vision", c.vis)
                    put("trending", false)
                    put("installed", installedFiles.contains(fn))
                    put("fits", true)
                    put("desc", c.desc)
                    put("tags", tags)
                })
            }

            // Live HF trending phone-compatible SD 1.5 / Illustrious / SDXL image models
            if (imgRaw.isNotEmpty()) {
                try {
                    val iRows = JSONArray(imgRaw)
                    for (idx in 0 until iRows.length()) {
                        if (imgOut.length() >= 4) break
                        val r = iRows.optJSONObject(idx) ?: continue
                        if (r.optBoolean("gated", false)) continue
                        val rid = r.optString("id", "").trim()
                        val lowR = rid.lowercase(Locale.ROOT)
                        if (!rid.contains("/")) continue
                        if (listOf("flux", "sd3", "wan", "ltx", "lora", "controlnet", "upscal", "hunyuan").any { lowR.contains(it) }) continue
                        val isIllustrious = lowR.contains("illustrious")
                        val isSdxl = isIllustrious || lowR.contains("sdxl") || lowR.contains("xl")
                        val isSd15 = lowR.contains("1.5") || lowR.contains("1-5") || lowR.contains("dreamshaper")
                        if (!isSdxl && !isSd15) continue

                        val sibs = r.optJSONArray("siblings") ?: continue
                        var weightFn = ""
                        for (sIdx in 0 until sibs.length()) {
                            val rfn = sibs.optJSONObject(sIdx)?.optString("rfilename", "") ?: ""
                            val low = rfn.lowercase(Locale.ROOT)
                            if (!rfn.contains("/") && (low.endsWith(".safetensors") || low.endsWith(".gguf")) && !splitRegex.containsMatchIn(low)) {
                                weightFn = rfn
                                if (low.contains("fp8") || low.contains("q4") || low.contains("fp16") || low.contains("pruned")) break
                            }
                        }
                        if (weightFn.isEmpty()) continue
                        val estGb = if (isSd15) 2.1 else (if (weightFn.lowercase(Locale.ROOT).contains("fp8") || weightFn.lowercase(Locale.ROOT).contains("q4")) 3.6 else 6.6)
                        if (estGb > budgetGb) continue
                        if (!seenImg.add(lowR)) continue

                        imgOut.put(JSONObject().apply {
                            put("id", rid)
                            put("name", rid.substringAfter('/'))
                            put("source", "hf:$rid:$weightFn")
                            put("family", if (isIllustrious) "illustrious" else if (isSdxl) "sdxl" else "sd15")
                            put("target_type", "checkpoint")
                            put("category", "image")
                            put("est_gb", estGb)
                            put("phone_ok", true)
                            put("trending", true)
                            put("fits", true)
                            put("desc", "Trending on Hugging Face · $weightFn (~$estGb GB).")
                            put("tags", JSONArray().put("Trending #${idx + 1}").put("Phone Ready"))
                        })
                    }
                } catch (_: Throwable) {}
            }

            data class CurImg(val id: String, val name: String, val src: String, val fam: String, val est: Double, val desc: String)
            val curImgs = listOf(
                CurImg("Comfy-Org/stable-diffusion-v1-5-archive", "Stable Diffusion 1.5 (FP16)", "hf:Comfy-Org/stable-diffusion-v1-5-archive:v1-5-pruned-emaonly-fp16.safetensors", "sd15", 2.1, "Fast on-device phone SD 1.5 image generation (~2.1 GB)."),
                CurImg("Lykon/dreamshaper-8", "DreamShaper 8 (SD 1.5)", "https://huggingface.co/Lykon/dreamshaper-8/resolve/main/DreamShaper_8_pruned.safetensors", "sd15", 2.1, "Artistic & photorealistic SD 1.5 checkpoint for Android Vulkan/CPU."),
                CurImg("OnomaAIResearch/Illustrious-xl-early-release-v0", "Illustrious XL v0.1", "https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0/resolve/main/Illustrious-XL-v0.1.safetensors", "illustrious", 6.5, "High-res illustration SDXL checkpoint (requires ≥ 7.5 GB free phone memory)."),
                CurImg("stabilityai/sdxl-turbo", "SDXL Turbo 1.0 (FP16)", "hf:stabilityai/sdxl-turbo:sd_xl_turbo_1.0_fp16.safetensors", "sdxl", 6.9, "1–4 step fast SDXL synthesis for high-RAM phones (or convert to FP8/4-bit via PC).")
            )
            for (ci in curImgs) {
                if (ci.est > budgetGb) continue
                if (!seenImg.add(ci.id.lowercase(Locale.ROOT))) continue
                imgOut.put(JSONObject().apply {
                    put("id", ci.id)
                    put("name", ci.name)
                    put("source", ci.src)
                    put("family", ci.fam)
                    put("target_type", "checkpoint")
                    put("category", "image")
                    put("est_gb", ci.est)
                    put("phone_ok", true)
                    put("trending", false)
                    put("fits", true)
                    put("desc", ci.desc)
                    put("tags", JSONArray().put("Phone Ready").put("~${ci.est} GB"))
                })
            }

            val result = JSONObject().apply {
                put("ok", true)
                put("live_hf", liveOk)
                put("hardware", JSONObject().apply {
                    put("gpu_name", if (hasVulkan) "On-Device Vulkan GPU" else "On-Device ARM64 CPU")
                    put("backend", if (hasVulkan) "vulkan" else "cpu")
                    put("vram_gb", totalGb)
                    put("vram_total_gb", totalGb)
                    put("vram_avail_gb", availGb)
                    put("vram_used_gb", usedGb)
                    put("ram_total_gb", totalGb)
                    put("ram_avail_gb", availGb)
                    put("budget_gb", budgetGb)
                    put("free_measured", true)
                    put("model_loaded", modelLoaded)
                    put("mode", "phone")
                })
                put("llm", llmOut)
                put("image", imgOut)
                put("music", JSONArray())
                put("video", JSONArray())
            }
            onDone(result)
        }.start()
    }
}
