package com.minillama.app

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Captures Java/Kotlin uncaught exceptions, on-device inference breadcrumbs, and Android R+
 * historical process exit reasons (native SIGSEGV/SIGABRT tombstones & lmkd OOM kills), then
 * ships them to the MiniLlama PC over LAN so bugs can be diagnosed without USB ADB.
 */
class CrashReporter(private val context: Context) {
    companion object {
        private val handlerInstalled = AtomicBoolean(false)
    }

    private val prefsName = "minillama_prefs"
    private val prefLastExitTs = "last_exit_ts_v2"
    private val diagFile = File(context.filesDir, "android_diag.log")
    private val pendingCrashFile = File(context.filesDir, "pending_crash.json")
    private val lock = Any()
    private val uploading = AtomicBoolean(false)

    private val isoFmt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US)

    fun log(level: String, tag: String, msg: String, t: Throwable? = null) {
        when (level.uppercase(Locale.ROOT)) {
            "E" -> if (t != null) Log.e(tag, msg, t) else Log.e(tag, msg)
            "W" -> if (t != null) Log.w(tag, msg, t) else Log.w(tag, msg)
            else -> Log.i(tag, msg)
        }
        val ts = synchronized(isoFmt) { isoFmt.format(Date()) }
        val line = buildString {
            append('[').append(ts).append("] ").append(level).append('/').append(tag).append(": ").append(msg)
            if (t != null) {
                append('\n').append(stackTraceOf(t))
            }
            append('\n')
        }
        appendDiag(line)
    }

    private fun appendDiag(text: String) {
        synchronized(lock) {
            try {
                diagFile.parentFile?.mkdirs()
                diagFile.appendText(text, Charsets.UTF_8)
                val len = diagFile.length()
                if (len > 128L * 1024L) {
                    val all = diagFile.readText(Charsets.UTF_8)
                    val trimmed = if (all.length > 96 * 1024) all.takeLast(96 * 1024) else all
                    diagFile.writeText(trimmed, Charsets.UTF_8)
                }
            } catch (_: Throwable) {
            }
        }
    }

    private fun stackTraceOf(t: Throwable): String {
        val sw = StringWriter()
        val pw = PrintWriter(sw)
        t.printStackTrace(pw)
        pw.flush()
        return sw.toString().take(24 * 1024)
    }

    private fun memSnapshot(): Pair<Long, Long> {
        return try {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return -1L to -1L
            val mi = ActivityManager.MemoryInfo()
            am.getMemoryInfo(mi)
            (mi.totalMem / (1024L * 1024L)) to (mi.availMem / (1024L * 1024L))
        } catch (_: Throwable) {
            -1L to -1L
        }
    }

    fun installUncaughtHandler() {
        if (!handlerInstalled.compareAndSet(false, true)) return
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler(object : Thread.UncaughtExceptionHandler {
            override fun uncaughtException(thread: Thread, throwable: Throwable) {
                try {
                    val (totMb, availMb) = memSnapshot()
                    val obj = JSONObject().apply {
                        put("timestamp_ms", System.currentTimeMillis())
                        put("thread", thread.name)
                        put("exception", throwable.javaClass.name)
                        put("message", throwable.message ?: "")
                        put("stacktrace", stackTraceOf(throwable))
                        put("total_ram_mb", totMb)
                        put("avail_ram_mb", availMb)
                    }
                    synchronized(lock) {
                        pendingCrashFile.writeText(obj.toString(), Charsets.UTF_8)
                    }
                    log("E", "UncaughtException", "Thread=${thread.name}: ${throwable.message}", throwable)
                } catch (_: Throwable) {
                } finally {
                    prev?.uncaughtException(thread, throwable)
                }
            }
        })
    }

    private fun exitReasonName(reason: Int): String {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return "UNKNOWN($reason)"
        return when (reason) {
            ApplicationExitInfo.REASON_CRASH -> "REASON_CRASH"
            ApplicationExitInfo.REASON_CRASH_NATIVE -> "REASON_CRASH_NATIVE"
            ApplicationExitInfo.REASON_LOW_MEMORY -> "REASON_LOW_MEMORY"
            ApplicationExitInfo.REASON_ANR -> "REASON_ANR"
            ApplicationExitInfo.REASON_SIGNALED -> "REASON_SIGNALED"
            ApplicationExitInfo.REASON_USER_REQUESTED -> "REASON_USER_REQUESTED"
            ApplicationExitInfo.REASON_EXIT_SELF -> "REASON_EXIT_SELF"
            ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "REASON_INITIALIZATION_FAILURE"
            ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "REASON_EXCESSIVE_RESOURCE_USAGE"
            ApplicationExitInfo.REASON_DEPENDENCY_DIED -> "REASON_DEPENDENCY_DIED"
            else -> "REASON_$reason"
        }
    }

    private class ProtoReader(
        private val buf: ByteArray,
        private var pos: Int = 0,
        private val end: Int = buf.size,
    ) {
        fun hasRemaining(): Boolean = pos < end

        fun readVarint(): Long {
            var result = 0L
            var shift = 0
            while (pos < end && shift < 64) {
                val b = buf[pos++].toInt() and 0xFF
                result = result or ((b and 0x7F).toLong() shl shift)
                if ((b and 0x80) == 0) return result
                shift += 7
            }
            pos = end
            return 0L
        }

        fun readSlice(): Pair<Int, Int>? {
            val len = readVarint()
            if (len < 0L || len > (end - pos).toLong()) {
                pos = end
                return null
            }
            val start = pos
            pos += len.toInt()
            return start to pos
        }

        fun readString(): String {
            val slice = readSlice() ?: return ""
            val len = slice.second - slice.first
            return if (len <= 0) "" else String(buf, slice.first, len, Charsets.UTF_8)
        }

        fun skip(wireType: Int): Boolean {
            when (wireType) {
                0 -> readVarint()
                1 -> {
                    if (pos + 8 > end) {
                        pos = end
                        return false
                    }
                    pos += 8
                }
                2 -> if (readSlice() == null) return false
                5 -> {
                    if (pos + 4 > end) {
                        pos = end
                        return false
                    }
                    pos += 4
                }
                else -> {
                    pos = end
                    return false
                }
            }
            return true
        }
    }

    private class TbFrame {
        var relPc: Long = 0L
        var fn: String = ""
        var fnOffset: Long = 0L
        var file: String = ""
        var mapping: String = ""
    }

    private class TbThread {
        var id: Int = 0
        var name: String = ""
        val frames = mutableListOf<TbFrame>()
        val notes = mutableListOf<String>()
    }

    private class TbLog {
        var bufName: String = ""
        var ts: String = ""
        var pid: Int = 0
        var tid: Int = 0
        var prio: Int = 0
        var tag: String = ""
        var msg: String = ""
    }

    internal fun decodeTombstoneProto(raw: ByteArray): String {
        if (raw.size < 8) return ""
        return try {
            var fingerprint = ""
            var ts = ""
            var pid = 0
            var crashTid = 0
            val cmdLine = mutableListOf<String>()
            var sigNum = 0
            var sigName = ""
            var sigCodeName = ""
            var hasFaultAddr = false
            var faultAddr = 0L
            var abortMsg = ""
            val causes = mutableListOf<String>()
            val threads = LinkedHashMap<Int, TbThread>()
            val logs = mutableListOf<TbLog>()

            val root = ProtoReader(raw)
            while (root.hasRemaining()) {
                val tag = root.readVarint()
                if (tag == 0L) break
                val field = (tag ushr 3).toInt()
                val wt = (tag and 0x7L).toInt()
                when {
                    field == 2 && wt == 2 -> fingerprint = root.readString()
                    field == 4 && wt == 2 -> ts = root.readString()
                    field == 5 && wt == 0 -> pid = root.readVarint().toInt()
                    field == 6 && wt == 0 -> crashTid = root.readVarint().toInt()
                    field == 9 && wt == 2 -> cmdLine.add(root.readString())
                    field == 10 && wt == 2 -> {
                        val s = root.readSlice() ?: break
                        val sr = ProtoReader(raw, s.first, s.second)
                        while (sr.hasRemaining()) {
                            val st = sr.readVarint()
                            if (st == 0L) break
                            val sf = (st ushr 3).toInt()
                            val swt = (st and 0x7L).toInt()
                            when {
                                sf == 1 && swt == 0 -> sigNum = sr.readVarint().toInt()
                                sf == 2 && swt == 2 -> sigName = sr.readString()
                                sf == 4 && swt == 2 -> sigCodeName = sr.readString()
                                sf == 8 && swt == 0 -> hasFaultAddr = sr.readVarint() != 0L
                                sf == 9 && swt == 0 -> faultAddr = sr.readVarint()
                                else -> if (!sr.skip(swt)) break
                            }
                        }
                    }
                    field == 14 && wt == 2 -> abortMsg = root.readString()
                    field == 15 && wt == 2 -> {
                        val s = root.readSlice() ?: break
                        val cr = ProtoReader(raw, s.first, s.second)
                        while (cr.hasRemaining()) {
                            val ct = cr.readVarint()
                            if (ct == 0L) break
                            val cf = (ct ushr 3).toInt()
                            val cwt = (ct and 0x7L).toInt()
                            if (cf == 2 && cwt == 2) {
                                val hr = cr.readString()
                                if (hr.isNotBlank()) causes.add(hr)
                            } else if (!cr.skip(cwt)) break
                        }
                    }
                    field == 16 && wt == 2 -> {
                        val ms = root.readSlice() ?: break
                        val mr = ProtoReader(raw, ms.first, ms.second)
                        var keyTid = 0
                        var thObj: TbThread? = null
                        while (mr.hasRemaining()) {
                            val mt = mr.readVarint()
                            if (mt == 0L) break
                            val mf = (mt ushr 3).toInt()
                            val mwt = (mt and 0x7L).toInt()
                            when {
                                mf == 1 && mwt == 0 -> keyTid = mr.readVarint().toInt()
                                mf == 2 && mwt == 2 -> {
                                    val tsSlice = mr.readSlice() ?: break
                                    val tr = ProtoReader(raw, tsSlice.first, tsSlice.second)
                                    val th = TbThread()
                                    while (tr.hasRemaining()) {
                                        val tt = tr.readVarint()
                                        if (tt == 0L) break
                                        val tf = (tt ushr 3).toInt()
                                        val twt = (tt and 0x7L).toInt()
                                        when {
                                            tf == 1 && twt == 0 -> th.id = tr.readVarint().toInt()
                                            tf == 2 && twt == 2 -> th.name = tr.readString()
                                            tf == 4 && twt == 2 -> {
                                                val fsSlice = tr.readSlice() ?: break
                                                val frReader = ProtoReader(raw, fsSlice.first, fsSlice.second)
                                                val fr = TbFrame()
                                                while (frReader.hasRemaining()) {
                                                    val ft = frReader.readVarint()
                                                    if (ft == 0L) break
                                                    val ff = (ft ushr 3).toInt()
                                                    val fwt = (ft and 0x7L).toInt()
                                                    when {
                                                        ff == 1 && fwt == 0 -> fr.relPc = frReader.readVarint()
                                                        ff == 4 && fwt == 2 -> fr.fn = frReader.readString()
                                                        ff == 5 && fwt == 0 -> fr.fnOffset = frReader.readVarint()
                                                        ff == 6 && fwt == 2 -> fr.file = frReader.readString()
                                                        ff == 9 && fwt == 2 -> fr.mapping = frReader.readString()
                                                        else -> if (!frReader.skip(fwt)) break
                                                    }
                                                }
                                                th.frames.add(fr)
                                            }
                                            tf == 7 && twt == 2 -> th.notes.add(tr.readString())
                                            else -> if (!tr.skip(twt)) break
                                        }
                                    }
                                    thObj = th
                                }
                                else -> if (!mr.skip(mwt)) break
                            }
                        }
                        if (thObj != null) {
                            if (thObj.id == 0 && keyTid != 0) thObj.id = keyTid
                            threads[thObj.id] = thObj
                        }
                    }
                    field == 18 && wt == 2 -> {
                        val lsSlice = root.readSlice() ?: break
                        val lr = ProtoReader(raw, lsSlice.first, lsSlice.second)
                        var bufName = ""
                        while (lr.hasRemaining()) {
                            val lt = lr.readVarint()
                            if (lt == 0L) break
                            val lf = (lt ushr 3).toInt()
                            val lwt = (lt and 0x7L).toInt()
                            when {
                                lf == 1 && lwt == 2 -> bufName = lr.readString()
                                lf == 2 && lwt == 2 -> {
                                    val msgSlice = lr.readSlice() ?: break
                                    val msgReader = ProtoReader(raw, msgSlice.first, msgSlice.second)
                                    val entry = TbLog().apply { this.bufName = bufName }
                                    while (msgReader.hasRemaining()) {
                                        val gt = msgReader.readVarint()
                                        if (gt == 0L) break
                                        val gf = (gt ushr 3).toInt()
                                        val gwt = (gt and 0x7L).toInt()
                                        when {
                                            gf == 1 && gwt == 2 -> entry.ts = msgReader.readString()
                                            gf == 2 && gwt == 0 -> entry.pid = msgReader.readVarint().toInt()
                                            gf == 3 && gwt == 0 -> entry.tid = msgReader.readVarint().toInt()
                                            gf == 4 && gwt == 0 -> entry.prio = msgReader.readVarint().toInt()
                                            gf == 5 && gwt == 2 -> entry.tag = msgReader.readString()
                                            gf == 6 && gwt == 2 -> entry.msg = msgReader.readString()
                                            else -> if (!msgReader.skip(gwt)) break
                                        }
                                    }
                                    logs.add(entry)
                                }
                                else -> if (!lr.skip(lwt)) break
                            }
                        }
                    }
                    else -> if (!root.skip(wt)) break
                }
            }

            if (sigName.isEmpty() && sigNum == 0 && abortMsg.isEmpty() && causes.isEmpty() && threads.isEmpty() && logs.isEmpty()) {
                return ""
            }

            val out = StringBuilder()
            out.append("Tombstone pid=").append(pid).append(" tid=").append(crashTid)
            if (ts.isNotBlank()) out.append(" ts=").append(ts)
            if (cmdLine.isNotEmpty()) out.append(" cmd=").append(cmdLine.joinToString(" "))
            if (fingerprint.isNotBlank()) out.append("\nBuild: ").append(fingerprint)
            if (sigName.isNotBlank() || sigNum != 0) {
                out.append("\nSignal: ").append(sigName.ifBlank { "SIG$sigNum" })
                    .append(" (").append(sigNum).append(')')
                if (sigCodeName.isNotBlank()) out.append(" code=").append(sigCodeName)
                if (hasFaultAddr) out.append(" fault=0x").append(java.lang.Long.toHexString(faultAddr))
            }
            if (abortMsg.isNotBlank()) {
                out.append("\nAbort message: ").append(abortMsg)
            }
            if (causes.isNotEmpty()) {
                out.append("\nCauses:")
                for (c in causes) out.append("\n  - ").append(c)
            }

            fun appendThread(th: TbThread, maxFrames: Int) {
                out.append("\n\nThread ").append(th.id).append(" (").append(th.name.ifBlank { "?" }).append("):")
                for (note in th.notes) out.append("\n  note: ").append(note)
                val frames = th.frames.take(maxFrames)
                for ((idx, fr) in frames.withIndex()) {
                    val pcHex = java.lang.Long.toHexString(fr.relPc).padStart(16, '0')
                    val bin = fr.file.ifBlank { fr.mapping }.ifBlank { "<unknown>" }
                    out.append("\n  #").append(idx.toString().padStart(2, '0'))
                        .append(" pc ").append(pcHex).append("  ").append(bin)
                    if (fr.fn.isNotBlank()) {
                        out.append(" (").append(fr.fn)
                        if (fr.fnOffset != 0L) out.append('+').append(fr.fnOffset)
                        out.append(')')
                    }
                }
            }

            val crashing = threads[crashTid]
            if (crashing != null) {
                appendThread(crashing, 48)
            }
            val workerKeys = listOf("minillama", "sd-worker", "llm", "vlm", "ggml")
            for (th in threads.values) {
                if (th.id == crashTid) continue
                val lowName = th.name.lowercase(Locale.ROOT)
                if (workerKeys.any { lowName.contains(it) }) {
                    appendThread(th, 24)
                }
            }

            if (logs.isNotEmpty()) {
                out.append("\n\nTombstone Log Buffers (tail):")
                for (l in logs.takeLast(80)) {
                    val pCh = when (l.prio) {
                        2 -> "V"; 3 -> "D"; 4 -> "I"; 5 -> "W"; 6 -> "E"; 7 -> "F"; else -> l.prio.toString()
                    }
                    out.append('\n')
                    if (l.bufName.isNotBlank()) out.append('[').append(l.bufName).append("] ")
                    if (l.ts.isNotBlank()) out.append(l.ts).append(' ')
                    out.append(pCh).append('/').append(l.tag).append('(').append(l.pid).append('/').append(l.tid).append("): ").append(l.msg)
                }
            }
            out.toString().take(48 * 1024)
        } catch (_: Throwable) {
            ""
        }
    }

    private fun sanitizeHeadTrace(raw: ByteArray): String {
        if (raw.isEmpty()) return ""
        val headLen = minOf(raw.size, 48 * 1024)
        val rawStr = String(raw, 0, headLen, Charsets.UTF_8)
        val sb = StringBuilder(rawStr.length)
        for (ch in rawStr) {
            if (ch == '\n' || ch == '\r' || ch == '\t' || (ch >= ' ' && ch != '\uFFFD')) {
                sb.append(ch)
            } else {
                sb.append(' ')
            }
        }
        return sb.toString().trim()
    }

    fun collectExitReasons(): JSONArray {
        val out = JSONArray()
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return out
        try {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return out
            val infos = am.getHistoricalProcessExitReasons(context.packageName, 0, 8)
            for (info in infos) {
                val traceText = try {
                    info.traceInputStream?.use { inp ->
                        val raw = inp.readBytes()
                        val decoded = if (info.reason == ApplicationExitInfo.REASON_CRASH_NATIVE) {
                            decodeTombstoneProto(raw)
                        } else {
                            ""
                        }
                        decoded.ifEmpty { sanitizeHeadTrace(raw) }
                    } ?: ""
                } catch (_: Throwable) {
                    ""
                }
                out.put(JSONObject().apply {
                    put("timestamp", info.timestamp)
                    put("reason", info.reason)
                    put("reason_name", exitReasonName(info.reason))
                    put("status", info.status)
                    put("description", info.description ?: "")
                    put("pss_kb", info.pss)
                    put("rss_kb", info.rss)
                    put("importance", info.importance)
                    if (traceText.isNotEmpty()) put("trace", traceText)
                })
            }
        } catch (_: Throwable) {
        }
        return out
    }

    fun hasNewAbnormalExit(exits: JSONArray): Boolean {
        if (pendingCrashFile.isFile) return true
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return false
        val lastTs = context.getSharedPreferences(prefsName, Context.MODE_PRIVATE).getLong(prefLastExitTs, 0L)
        for (i in 0 until exits.length()) {
            val item = exits.optJSONObject(i) ?: continue
            val ts = item.optLong("timestamp", 0L)
            val reason = item.optInt("reason", -1)
            val isAbnormal = reason in listOf(
                ApplicationExitInfo.REASON_CRASH,
                ApplicationExitInfo.REASON_CRASH_NATIVE,
                ApplicationExitInfo.REASON_LOW_MEMORY,
                ApplicationExitInfo.REASON_ANR,
                ApplicationExitInfo.REASON_SIGNALED,
            )
            if (isAbnormal && ts > lastTs) return true
        }
        return false
    }

    fun collectSelfLogcat(): String {
        return try {
            val proc = Runtime.getRuntime().exec(arrayOf("logcat", "-d", "-t", "250", "-v", "time"))
            val text = proc.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            if (text.length > 48 * 1024) text.takeLast(48 * 1024) else text
        } catch (_: Throwable) {
            ""
        }
    }

    fun buildReport(
        trigger: String,
        errorMsg: String?,
        modelsManifest: String,
        precollectedExits: JSONArray? = null,
    ): JSONObject {
        val exits = precollectedExits ?: collectExitReasons()
        val (totMb, availMb) = memSnapshot()
        val pendingCrash = synchronized(lock) {
            if (pendingCrashFile.isFile) {
                try {
                    JSONObject(pendingCrashFile.readText(Charsets.UTF_8))
                } catch (_: Throwable) {
                    null
                }
            } else null
        }
        val diagTail = synchronized(lock) {
            if (diagFile.isFile) {
                try {
                    val txt = diagFile.readText(Charsets.UTF_8)
                    if (txt.length > 48 * 1024) txt.takeLast(48 * 1024) else txt
                } catch (_: Throwable) {
                    ""
                }
            } else ""
        }
        return JSONObject().apply {
            put("trigger", trigger)
            put("created_at", System.currentTimeMillis() / 1000.0)
            put("device", "${Build.MANUFACTURER} ${Build.MODEL}".trim())
            put("sdk_int", Build.VERSION.SDK_INT)
            put("release", Build.VERSION.RELEASE ?: "")
            put("abi", Build.SUPPORTED_ABIS.firstOrNull() ?: "")
            put("total_ram_mb", totMb)
            put("avail_ram_mb", availMb)
            put("error", errorMsg ?: "")
            if (pendingCrash != null) put("pending_crash", pendingCrash)
            put("exit_reasons", exits)
            put("diag_log", diagTail)
            put("app_logcat", collectSelfLogcat())
            put("models_manifest", modelsManifest.take(16 * 1024))
        }
    }

    fun uploadToPcAsync(
        origin: String,
        trigger: String,
        errorMsg: String? = null,
        modelsManifest: String = "",
        force: Boolean = false,
        connectionOpener: (String) -> HttpURLConnection,
        onResult: ((Boolean, String) -> Unit)? = null,
    ) {
        val cleanOrigin = origin.trim().trimEnd('/')
        if (!cleanOrigin.startsWith("http")) {
            onResult?.invoke(false, "PC URL not configured yet")
            return
        }
        if (!uploading.compareAndSet(false, true)) {
            onResult?.invoke(false, "Log upload already in progress")
            return
        }
        Thread {
            try {
                val exits = collectExitReasons()
                if (!force && !hasNewAbnormalExit(exits)) {
                    onResult?.invoke(true, "No new abnormal exit to report")
                    return@Thread
                }
                val report = buildReport(trigger, errorMsg, modelsManifest, precollectedExits = exits)
                val payload = report.toString().toByteArray(Charsets.UTF_8)
                val conn = connectionOpener("$cleanOrigin/api/android/crash-logs").apply {
                    requestMethod = "POST"
                    doOutput = true
                    setFixedLengthStreamingMode(payload.size)
                    setRequestProperty("Content-Type", "application/json; charset=utf-8")
                    setRequestProperty("X-MiniLlama", "1")
                }
                try {
                    conn.outputStream.use { it.write(payload) }
                    val code = conn.responseCode
                    if (code !in 200..299) {
                        onResult?.invoke(false, "PC rejected crash report (HTTP $code)")
                        return@Thread
                    }
                } finally {
                    conn.disconnect()
                }
                synchronized(lock) {
                    if (pendingCrashFile.isFile) pendingCrashFile.delete()
                }
                var maxTs = context.getSharedPreferences(prefsName, Context.MODE_PRIVATE).getLong(prefLastExitTs, 0L)
                for (i in 0 until exits.length()) {
                    val ts = exits.optJSONObject(i)?.optLong("timestamp", 0L) ?: 0L
                    if (ts > maxTs) maxTs = ts
                }
                if (maxTs > 0L) {
                    context.getSharedPreferences(prefsName, Context.MODE_PRIVATE)
                        .edit().putLong(prefLastExitTs, maxTs).apply()
                }
                onResult?.invoke(true, "Sent crash & diagnostic logs to PC")
            } catch (t: Throwable) {
                onResult?.invoke(false, t.message ?: t.javaClass.simpleName)
            } finally {
                uploading.set(false)
            }
        }.apply {
            isDaemon = true
            start()
        }
    }
}
