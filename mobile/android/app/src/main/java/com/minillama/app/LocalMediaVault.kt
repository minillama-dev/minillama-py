package com.minillama.app

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale

/**
 * Private offline UI bundle cache + hidden (.nomedia) media vault inside app filesDir.
 * Keeps auto-downloaded chats, images, videos, and music completely hidden from Android Gallery/Photos.
 */
class LocalMediaVault(context: Context) {
    val uiCacheDir: File = File(context.filesDir, "ui_cache")
    val mediaDir: File = File(context.filesDir, "local_media")
    private val imagesDir: File = File(mediaDir, "images")
    private val videosDir: File = File(mediaDir, "videos")
    private val musicDir: File = File(mediaDir, "music")
    private val chatsDir: File = File(mediaDir, "chats")
    private val manifestFile: File = File(mediaDir, "manifest.json")
    private val chatsFile: File = File(chatsDir, "chats.json")
    private val uiMetaFile: File = File(uiCacheDir, "meta.json")
    private val lock = Any()

    init {
        ensureDirs()
    }

    private fun ensureDirs() {
        uiCacheDir.mkdirs()
        listOf(mediaDir, imagesDir, videosDir, musicDir, chatsDir).forEach { dir ->
            if (!dir.exists()) dir.mkdirs()
            val nomedia = File(dir, ".nomedia")
            if (!nomedia.exists()) {
                try {
                    nomedia.createNewFile()
                } catch (_: Exception) {
                }
            }
        }
    }

    fun hasCachedUi(): Boolean {
        val f = File(uiCacheDir, "index.html")
        return f.isFile && f.length() > 0L
    }

    fun readCachedHtml(): String? {
        val f = File(uiCacheDir, "index.html")
        return if (f.isFile) {
            try {
                f.readText(Charsets.UTF_8)
            } catch (_: Exception) {
                null
            }
        } else {
            null
        }
    }

    fun readCachedAsset(filename: String): ByteArray? {
        val clean = filename.trim().trimStart('/')
        if (clean.contains("..") || clean.contains('/')) return null
        val f = File(uiCacheDir, clean)
        return if (f.isFile) {
            try {
                f.readBytes()
            } catch (_: Exception) {
                null
            }
        } else {
            null
        }
    }

    fun cachedVersion(): String {
        if (!uiMetaFile.isFile) return ""
        return try {
            JSONObject(uiMetaFile.readText(Charsets.UTF_8)).optString("version", "")
        } catch (_: Exception) {
            ""
        }
    }

    private fun writeBytesAtomic(target: File, data: ByteArray) {
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile, "${target.name}.tmp")
        tmp.writeBytes(data)
        if (!tmp.renameTo(target)) {
            target.writeBytes(data)
            tmp.delete()
        }
    }

    private fun writeTextAtomic(target: File, text: String) {
        writeBytesAtomic(target, text.toByteArray(Charsets.UTF_8))
    }

    fun saveUiBundle(
        html: String,
        version: String,
        origin: String,
        manifestJson: String? = null,
        iconBytes: ByteArray? = null,
    ) {
        synchronized(lock) {
            ensureDirs()
            writeTextAtomic(File(uiCacheDir, "index.html"), html)
            if (!manifestJson.isNullOrBlank()) {
                writeTextAtomic(File(uiCacheDir, "manifest.json"), manifestJson)
            }
            if (iconBytes != null && iconBytes.isNotEmpty()) {
                writeBytesAtomic(File(uiCacheDir, "icon-192.png"), iconBytes)
            }
            val meta = JSONObject().apply {
                put("version", version)
                put("origin", origin)
                put("updated_at", System.currentTimeMillis() / 1000.0)
            }
            writeTextAtomic(uiMetaFile, meta.toString())
        }
    }

    fun saveChatsSnapshot(json: String) {
        synchronized(lock) {
            ensureDirs()
            val trimmed = json.trim()
            if (trimmed.startsWith("[")) {
                writeTextAtomic(chatsFile, trimmed)
            }
        }
    }

    fun readChatsSnapshot(): String {
        synchronized(lock) {
            return if (chatsFile.isFile) {
                try {
                    chatsFile.readText(Charsets.UTF_8).ifBlank { "[]" }
                } catch (_: Exception) {
                    "[]"
                }
            } else {
                "[]"
            }
        }
    }

    fun guessMime(filename: String, kind: String): String {
        val low = filename.lowercase(Locale.ROOT)
        return when {
            low.endsWith(".png") -> "image/png"
            low.endsWith(".jpg") || low.endsWith(".jpeg") -> "image/jpeg"
            low.endsWith(".webp") -> "image/webp"
            low.endsWith(".mp4") -> "video/mp4"
            low.endsWith(".webm") -> "video/webm"
            low.endsWith(".mkv") -> "video/x-matroska"
            low.endsWith(".mp3") -> "audio/mpeg"
            low.endsWith(".flac") -> "audio/flac"
            low.endsWith(".wav") -> "audio/wav"
            low.endsWith(".ogg") -> "audio/ogg"
            low.endsWith(".opus") -> "audio/opus"
            low.endsWith(".json") -> "application/json"
            kind == "image" -> "image/png"
            kind == "video" -> "video/mp4"
            kind == "music" -> "audio/mpeg"
            else -> "application/octet-stream"
        }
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
        writeTextAtomic(manifestFile, arr.toString())
    }

    fun hasItem(id: String): Boolean {
        synchronized(lock) {
            val arr = readManifestArray()
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                if (obj.optString("id") == id) {
                    val rel = obj.optString("local_rel", "")
                    if (rel.isNotEmpty() && resolveLocalFile(rel)?.isFile == true) {
                        return true
                    }
                }
            }
            return false
        }
    }

    private fun kindSubdir(kind: String): Pair<String, File> {
        return when (kind.lowercase(Locale.ROOT)) {
            "image" -> "images" to imagesDir
            "video" -> "videos" to videosDir
            else -> "music" to musicDir
        }
    }

    fun upsertDownloadedItem(
        id: String,
        name: String,
        kind: String,
        mtime: Double,
        tempFile: File,
    ): JSONObject {
        synchronized(lock) {
            ensureDirs()
            val (subName, subDir) = kindSubdir(kind)
            val safeName = name.replace(Regex("[^A-Za-z0-9._-]"), "_").ifBlank { "media.bin" }
            val shortHash = id.replace(Regex("[^A-Za-z0-9_-]"), "").takeLast(12).ifBlank { "item" }
            val destName = "${shortHash}_$safeName"
            val destFile = File(subDir, destName)
            if (tempFile.absolutePath != destFile.absolutePath) {
                if (!tempFile.renameTo(destFile)) {
                    tempFile.copyTo(destFile, overwrite = true)
                    tempFile.delete()
                }
            }
            val rel = "$subName/$destName"
            val entry = JSONObject().apply {
                put("id", id)
                put("name", name)
                put("kind", kind)
                put("local_rel", rel)
                put("local_url", "/__local_media__/$rel")
                put("size", destFile.length())
                put("mtime", mtime)
                put("mime", guessMime(name, kind))
                put("saved_at", System.currentTimeMillis() / 1000.0)
            }
            val arr = readManifestArray()
            val next = JSONArray()
            next.put(entry)
            for (i in 0 until arr.length()) {
                val old = arr.optJSONObject(i) ?: continue
                if (old.optString("id") != id) next.put(old)
            }
            writeManifestArray(next)
            return entry
        }
    }

    fun resolveLocalFile(relPath: String): File? {
        val clean = relPath.trim().trimStart('/')
        if (clean.isEmpty() || clean.contains("..")) return null
        return try {
            val root = mediaDir.canonicalFile
            val target = File(root, clean).canonicalFile
            if (target.path.startsWith(root.path + File.separator) && target.isFile) target else null
        } catch (_: Exception) {
            null
        }
    }

    fun findItemById(id: String): Pair<JSONObject, File>? {
        synchronized(lock) {
            val arr = readManifestArray()
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                if (obj.optString("id") == id) {
                    val file = resolveLocalFile(obj.optString("local_rel", ""))
                    if (file != null) return obj to file
                }
            }
            return null
        }
    }

    fun deleteItem(id: String): Boolean {
        synchronized(lock) {
            val arr = readManifestArray()
            val next = JSONArray()
            var removed = false
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                if (obj.optString("id") == id) {
                    resolveLocalFile(obj.optString("local_rel", ""))?.delete()
                    removed = true
                } else {
                    next.put(obj)
                }
            }
            if (removed) writeManifestArray(next)
            return removed
        }
    }

    fun listPayload(autoDownload: Boolean, offline: Boolean): String {
        synchronized(lock) {
            ensureDirs()
            val arr = readManifestArray()
            val items = JSONArray()
            var images = 0
            var videos = 0
            var music = 0
            var totalBytes = 0L

            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                val rel = obj.optString("local_rel", "")
                val f = resolveLocalFile(rel) ?: continue
                val size = f.length()
                val copy = JSONObject(obj.toString())
                copy.put("size", size)
                copy.put("local_url", "/__local_media__/$rel")
                items.put(copy)
                totalBytes += size
                when (copy.optString("kind")) {
                    "image" -> images++
                    "video" -> videos++
                    "music" -> music++
                }
            }

            val chatsCount = try {
                JSONArray(readChatsSnapshot()).length()
            } catch (_: Exception) {
                0
            }

            val stats = JSONObject().apply {
                put("images", images)
                put("videos", videos)
                put("music", music)
                put("total_bytes", totalBytes)
                put("chats_count", chatsCount)
            }
            return JSONObject().apply {
                put("items", items)
                put("stats", stats)
                put("auto_download", autoDownload)
                put("offline", offline)
                put("ui_version", cachedVersion())
            }.toString()
        }
    }
}
