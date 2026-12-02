package com.minillama.app

import android.Manifest
import android.annotation.SuppressLint
import android.app.AlertDialog
import android.app.DownloadManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.net.http.SslCertificate
import android.net.http.SslError
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.provider.Settings
import android.view.Gravity
import android.view.View
import android.webkit.*
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import com.journeyapps.barcodescanner.ScanContract
import com.journeyapps.barcodescanner.ScanOptions
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.KeyStore
import java.security.MessageDigest
import java.security.SecureRandom
import java.security.cert.CertificateFactory
import java.security.cert.X509Certificate
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import javax.net.ssl.HostnameVerifier
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.SSLContext
import javax.net.ssl.SSLSocketFactory
import javax.net.ssl.TrustManager
import javax.net.ssl.TrustManagerFactory
import javax.net.ssl.X509TrustManager

class MainActivity : AppCompatActivity() {
    companion object {
        private const val PREFS_NAME = "minillama_prefs"
        private const val PREF_SERVER_URL = "server_url"
        private const val PREF_STRICT_CA = "strict_ca"
        private const val PREF_CUSTOM_CA_PEM = "custom_ca_pem"
        private const val PREF_AUTO_DOWNLOAD_MEDIA = "auto_download_media"
        private const val PREF_COMPUTE_TARGET = "compute_target"
        private const val PREF_DISMISSED_APK_SHA = "dismissed_apk_sha"
        private const val STANDALONE_ORIGIN = "https://app.minillama.local"
        private const val GITHUB_RELEASES_API_PRIMARY = "https://api.github.com/repos/minillama-dev/minillama-cpp/releases/latest"
        private const val GITHUB_RELEASES_API_FALLBACK = "https://api.github.com/repos/minillama-dev/minillama-py/releases/latest"
        private const val EXTERNAL_USER_AGENT = "Mozilla/5.0"
    }

    private data class ApkUpdateInfo(
        val origin: String,
        val versionCode: Long,
        val versionName: String,
        val sha256: String,
        val sizeBytes: Long,
        val downloadUrl: String,
        val source: String = "GitHub Releases",
        val isExternalHttps: Boolean = false,
    )

    @Volatile
    private var cachedInstalledApkSha256: String? = null

    private lateinit var webView: WebView
    private lateinit var vault: LocalMediaVault
    private lateinit var crashReporter: CrashReporter
    private lateinit var onDevice: OnDeviceEngine
    private lateinit var syncOverlay: LinearLayout
    private lateinit var syncLogoView: ImageView
    private lateinit var syncTitleView: TextView
    private lateinit var syncDetailView: TextView
    private lateinit var syncProgressBar: ProgressBar
    private lateinit var syncOfflineBtn: Button

    private val mainHandler = Handler(Looper.getMainLooper())
    private var fileCallback: ValueCallback<Array<Uri>>? = null
    private var pendingExportFile: File? = null
    private var pendingExportBytes: ByteArray? = null
    private var pendingExportName: String = "minillama-export"

    @Volatile
    private var offlineMode: Boolean = true

    @Volatile
    private var pcConnected: Boolean = false

    private val pcProbing = AtomicBoolean(false)
    private val mediaSyncing = AtomicBoolean(false)
    private val apkUpdating = AtomicBoolean(false)

    @Volatile
    private var pendingApkUpdate: ApkUpdateInfo? = null

    @Volatile
    private var pendingInstallApkFile: File? = null

    private val prefs by lazy { getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE) }

    private val installPermissionLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) {
        val apk = pendingInstallApkFile
        if (apk != null && apk.isFile && packageManager.canRequestPackageInstalls()) {
            pendingInstallApkFile = null
            launchApkInstaller(apk)
        } else if (apk != null) {
            Toast.makeText(this, "Allow 'Install unknown apps' for MiniLlama to complete the APK update.", Toast.LENGTH_LONG).show()
        }
    }

    private val filePicker = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
        val uris = WebChromeClient.FileChooserParams.parseResult(res.resultCode, res.data)
        fileCallback?.onReceiveValue(uris)
        fileCallback = null
    }

    private val qrLauncher = registerForActivityResult(ScanContract()) { result ->
        val raw = result.contents?.trim()
        if (raw.isNullOrBlank()) {
            return@registerForActivityResult
        }
        if (raw.startsWith("http://") || raw.startsWith("https://")) {
            prefs.edit().putString(PREF_SERVER_URL, raw).apply()
            bootstrapAndSync(raw, isFirstSync = !vault.hasCachedUi())
        } else {
            Toast.makeText(this, "QR code did not contain an http:// or https:// MiniLlama link", Toast.LENGTH_LONG).show()
        }
    }

    private val exportLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
        val uri = res.data?.data
        val srcFile = pendingExportFile
        val srcBytes = pendingExportBytes
        val outName = pendingExportName
        pendingExportFile = null
        pendingExportBytes = null
        if (res.resultCode != RESULT_OK || uri == null) return@registerForActivityResult

        Thread {
            try {
                contentResolver.openOutputStream(uri)?.use { out ->
                    when {
                        srcFile != null && srcFile.isFile -> FileInputStream(srcFile).use { it.copyTo(out) }
                        srcBytes != null -> out.write(srcBytes)
                        else -> throw java.io.IOException("Nothing to export")
                    }
                } ?: throw java.io.IOException("Could not open destination URI")
                runOnUiThread {
                    Toast.makeText(this, "Saved $outName to chosen folder", Toast.LENGTH_SHORT).show()
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, "Save failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }.start()
    }

    private fun isStrictCa(): Boolean = prefs.getBoolean(PREF_STRICT_CA, false)

    private fun isAutoDownloadEnabled(): Boolean = prefs.getBoolean(PREF_AUTO_DOWNLOAD_MEDIA, true)

    private fun currentComputeTarget(): String {
        val def = if (pcConnected) "pc" else "phone"
        val raw = (prefs.getString(PREF_COMPUTE_TARGET, def) ?: def).lowercase(Locale.ROOT)
        val clean = if (raw in listOf("pc", "phone", "cloud")) raw else def
        return if (!pcConnected && clean == "pc") "phone" else clean
    }

    private fun originOf(urlStr: String): String {
        val uri = Uri.parse(urlStr)
        val scheme = uri.scheme ?: "http"
        val host = uri.host ?: return urlStr
        val port = if (uri.port != -1) ":${uri.port}" else ""
        return "$scheme://$host$port"
    }

    private fun savedOriginOrDefault(): String {
        val saved = prefs.getString(PREF_SERVER_URL, null)
        return if (!saved.isNullOrBlank()) originOf(saved) else STANDALONE_ORIGIN
    }

    private fun readBundledAssetBytes(name: String): ByteArray? {
        return try {
            assets.open("ui/$name").use { it.readBytes() }
        } catch (_: Throwable) {
            null
        }
    }

    private fun readBundledHtml(): String? {
        return readBundledAssetBytes("index.html")?.toString(Charsets.UTF_8)
    }

    private fun hasAnyOfflineUi(): Boolean = vault.hasCachedUi() || readBundledAssetBytes("index.html") != null

    private fun notifyPcConnectionChanged() {
        val saved = prefs.getString(PREF_SERVER_URL, null)
        emitWebEvent(
            "minillama-pc-connection-changed",
            JSONObject()
                .put("connected", pcConnected)
                .put("paired", !saved.isNullOrBlank())
                .put("origin", if (!saved.isNullOrBlank()) originOf(saved) else ""),
        )
    }

    private fun savedHost(): String {
        val raw = prefs.getString(PREF_SERVER_URL, null) ?: return ""
        return Uri.parse(raw).host?.lowercase(Locale.ROOT)?.trim('[', ']') ?: ""
    }

    private fun isPrivateOrConfiguredHost(rawHost: String?): Boolean {
        val host = (rawHost ?: "").trim().lowercase(Locale.ROOT).trim('[', ']')
        if (host.isEmpty()) return false
        val configured = savedHost()
        if (configured.isNotEmpty() && host == configured) return true
        if (host == "localhost" || host == "127.0.0.1" || host == "::1" || host.startsWith("127.")) return true
        if (host.endsWith(".local") || host.endsWith(".lan") || host.endsWith(".home") || host.endsWith(".internal")) return true
        if (host.startsWith("10.") || host.startsWith("192.168.")) return true
        if (host.contains(":")) {
            return host.startsWith("fe80:") || host.startsWith("fc") || host.startsWith("fd")
        }
        val parts = host.split(".")
        if (parts.size == 1) return true
        if (parts.size == 4) {
            val a = parts[0].toIntOrNull()
            val b = parts[1].toIntOrNull()
            if (a == 172 && b != null && b in 16..31) return true
            if (a == 100 && b != null && b in 64..127) return true
        }
        return false
    }

    private fun loadCustomCaCert(): X509Certificate? {
        val pem = prefs.getString(PREF_CUSTOM_CA_PEM, null)?.trim() ?: return null
        if (pem.isEmpty()) return null
        return try {
            val cf = CertificateFactory.getInstance("X.509")
            ByteArrayInputStream(pem.toByteArray(Charsets.UTF_8)).use { input ->
                cf.generateCertificate(input) as? X509Certificate
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun certFingerprint(cert: X509Certificate): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(cert.encoded)
        return digest.take(8).joinToString(":") { b -> "%02X".format(b) }
    }

    @Suppress("DEPRECATION")
    private fun extractLeafX509(sslCert: SslCertificate?): X509Certificate? {
        if (sslCert == null) return null
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            sslCert.x509Certificate?.let { return it }
        }
        return try {
            val bundle = SslCertificate.saveState(sslCert)
            val bytes = bundle?.getByteArray("x509-certificate") ?: return null
            val cf = CertificateFactory.getInstance("X.509")
            ByteArrayInputStream(bytes).use { cf.generateCertificate(it) as? X509Certificate }
        } catch (_: Exception) {
            null
        }
    }

    private fun verifyAgainstCustomCa(sslCert: SslCertificate?): Boolean {
        val ca = loadCustomCaCert() ?: return false
        val leaf = extractLeafX509(sslCert) ?: return false
        return try {
            if (leaf.encoded.contentEquals(ca.encoded)) {
                true
            } else {
                leaf.verify(ca.publicKey)
                true
            }
        } catch (_: Exception) {
            false
        }
    }

    private fun buildLocalSslSocketFactory(trustAnyLocal: Boolean): Pair<SSLSocketFactory, HostnameVerifier> {
        if (trustAnyLocal) {
            val trustAll = arrayOf<TrustManager>(object : X509TrustManager {
                override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) {}
                override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) {}
                override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
            })
            val ctx = SSLContext.getInstance("TLS")
            ctx.init(null, trustAll, SecureRandom())
            val hv = HostnameVerifier { hostname, _ -> isPrivateOrConfiguredHost(hostname) }
            return ctx.socketFactory to hv
        }

        val sysTmf = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm()).apply {
            init(null as KeyStore?)
        }
        val sysTm = sysTmf.trustManagers.filterIsInstance<X509TrustManager>().firstOrNull()
        val ca = loadCustomCaCert()
        val customTm = if (ca != null) {
            val ks = KeyStore.getInstance(KeyStore.getDefaultType()).apply {
                load(null, null)
                setCertificateEntry("minillama-ca", ca)
            }
            TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm()).run {
                init(ks)
                trustManagers.filterIsInstance<X509TrustManager>().firstOrNull()
            }
        } else null

        val combined = arrayOf<TrustManager>(object : X509TrustManager {
            override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                sysTm?.checkClientTrusted(chain, authType)
            }
            override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                if (sysTm != null) {
                    try {
                        sysTm.checkServerTrusted(chain, authType)
                        return
                    } catch (_: Exception) {
                    }
                }
                if (customTm != null) {
                    customTm.checkServerTrusted(chain, authType)
                    return
                }
                throw java.security.cert.CertificateException("No trusted CA verified server certificate")
            }
            override fun getAcceptedIssuers(): Array<X509Certificate> {
                val list = mutableListOf<X509Certificate>()
                sysTm?.acceptedIssuers?.let { list.addAll(it) }
                customTm?.acceptedIssuers?.let { list.addAll(it) }
                return list.toTypedArray()
            }
        })
        val ctx = SSLContext.getInstance("TLS")
        ctx.init(null, combined, SecureRandom())
        return ctx.socketFactory to HttpsURLConnection.getDefaultHostnameVerifier()
    }

    private fun savedToken(): String? {
        val raw = prefs.getString(PREF_SERVER_URL, null) ?: return null
        return Uri.parse(raw).getQueryParameter("token")?.takeIf { it.isNotBlank() }
    }

    private fun openLocalConnection(urlStr: String, connectTimeoutMs: Int = 8000, readTimeoutMs: Int = 20000): HttpURLConnection {
        val cookie = CookieManager.getInstance().getCookie(urlStr)
        val uriHost = Uri.parse(urlStr).host
        val tok = savedToken()
        return (URL(urlStr).openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = true
            connectTimeout = connectTimeoutMs
            readTimeout = readTimeoutMs
            if (!cookie.isNullOrBlank()) setRequestProperty("Cookie", cookie)
            if (!tok.isNullOrBlank() && isPrivateOrConfiguredHost(uriHost)) {
                setRequestProperty("Authorization", "Bearer $tok")
            }
            if (this is HttpsURLConnection) {
                val (factory, verifier) = buildLocalSslSocketFactory(trustAnyLocal = !isStrictCa())
                sslSocketFactory = factory
                hostnameVerifier = verifier
            }
        }
    }

    private fun captureCookies(conn: HttpURLConnection, urlStr: String) {
        val cm = CookieManager.getInstance()
        val origin = originOf(urlStr)
        conn.headerFields?.forEach { (k, values) ->
            if (k != null && k.equals("Set-Cookie", ignoreCase = true) && values != null) {
                values.forEach { v -> cm.setCookie(origin, v) }
            }
        }
        cm.flush()
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun buildSyncOverlay(): LinearLayout {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setBackgroundColor(Color.argb(246, 10, 12, 18))
            setPadding(dp(28), dp(28), dp(28), dp(28))
            visibility = View.GONE
            isClickable = true
            isFocusable = true
        }
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(dp(26), dp(28), dp(26), dp(24))
            background = GradientDrawable().apply {
                setColor(Color.rgb(19, 22, 31))
                cornerRadius = dp(24).toFloat()
                setStroke(dp(1), Color.argb(40, 255, 255, 255))
            }
        }
        syncLogoView = ImageView(this).apply {
            setImageResource(R.drawable.minillama_logo)
            contentDescription = "MiniLlama"
        }
        syncTitleView = TextView(this).apply {
            text = "MiniLlama"
            setTextColor(Color.WHITE)
            textSize = 18.5f
            setTypeface(Typeface.DEFAULT, Typeface.BOLD)
            gravity = Gravity.CENTER
            setPadding(0, dp(14), 0, dp(6))
        }
        syncDetailView = TextView(this).apply {
            text = "Searching for MiniLlama PC..."
            setTextColor(Color.argb(200, 198, 208, 226))
            textSize = 13f
            gravity = Gravity.CENTER
            setPadding(0, 0, 0, dp(18))
        }
        syncProgressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 15
            isIndeterminate = true
            progressTintList = ColorStateList.valueOf(Color.rgb(110, 168, 254))
            indeterminateTintList = ColorStateList.valueOf(Color.rgb(110, 168, 254))
            progressBackgroundTintList = ColorStateList.valueOf(Color.argb(55, 255, 255, 255))
        }
        syncOfflineBtn = styledPillButton("Open Phone Mode", primary = false).apply {
            visibility = View.GONE
            setOnClickListener {
                loadStandaloneUi(savedOriginOrDefault(), showToast = false)
            }
        }
        card.addView(syncLogoView, LinearLayout.LayoutParams(dp(58), dp(58)))
        card.addView(syncTitleView)
        card.addView(syncDetailView)
        card.addView(syncProgressBar, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(6)))
        card.addView(syncOfflineBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = dp(18)
        })
        root.addView(card, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT))
        return root
    }

    private fun styledPillButton(label: String, primary: Boolean): Button {
        return Button(this).apply {
            text = label
            isAllCaps = false
            textSize = 13.5f
            setTypeface(Typeface.DEFAULT, if (primary) Typeface.BOLD else Typeface.NORMAL)
            setTextColor(if (primary) Color.rgb(10, 14, 22) else Color.rgb(228, 234, 245))
            setPadding(dp(18), dp(11), dp(18), dp(11))
            minHeight = dp(42)
            background = GradientDrawable().apply {
                setColor(if (primary) Color.rgb(110, 168, 254) else Color.rgb(32, 37, 50))
                cornerRadius = dp(14).toFloat()
                if (!primary) setStroke(dp(1), Color.argb(46, 255, 255, 255))
            }
        }
    }

    private fun currentAppVersionCode(): Long {
        return try {
            val pi = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                packageManager.getPackageInfo(packageName, PackageManager.PackageInfoFlags.of(0))
            } else {
                @Suppress("DEPRECATION")
                packageManager.getPackageInfo(packageName, 0)
            }
            pi.longVersionCode
        } catch (_: Throwable) {
            1L
        }
    }

    private fun currentAppVersionName(): String {
        return try {
            val pi = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                packageManager.getPackageInfo(packageName, PackageManager.PackageInfoFlags.of(0))
            } else {
                @Suppress("DEPRECATION")
                packageManager.getPackageInfo(packageName, 0)
            }
            pi.versionName ?: "0.2.1"
        } catch (_: Throwable) {
            "0.2.1"
        }
    }

    private fun currentInstalledApkSha256(): String {
        cachedInstalledApkSha256?.let { return it }
        return try {
            val srcPath = applicationInfo.sourceDir ?: return ""
            val md = MessageDigest.getInstance("SHA-256")
            FileInputStream(File(srcPath)).use { fis ->
                val buf = ByteArray(131072)
                while (true) {
                    val n = fis.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
            val hex = md.digest().joinToString("") { "%02x".format(it) }
            cachedInstalledApkSha256 = hex
            hex
        } catch (_: Throwable) {
            ""
        }
    }

    private fun parseSemverParts(raw: String): List<Int> {
        val cleaned = raw.trim().removePrefix("v").removePrefix("V").substringBefore("-").substringBefore("+")
        return cleaned.split(".").map { seg -> seg.filter { it.isDigit() }.toIntOrNull() ?: 0 }
    }

    private fun compareSemver(a: String, b: String): Int {
        val pa = parseSemverParts(a)
        val pb = parseSemverParts(b)
        val n = maxOf(pa.size, pb.size, 3)
        for (i in 0 until n) {
            val va = pa.getOrElse(i) { 0 }
            val vb = pb.getOrElse(i) { 0 }
            if (va != vb) return va.compareTo(vb)
        }
        return 0
    }

    private fun openExternalHttpsConnection(
        urlStr: String,
        connectTimeoutMs: Int = 10000,
        readTimeoutMs: Int = 20000,
        accept: String? = null,
    ): HttpURLConnection {
        var currentUrl = urlStr
        for (hop in 0 until 6) {
            val parsed = URL(currentUrl)
            if (!parsed.protocol.equals("https", ignoreCase = true)) {
                throw java.io.IOException("Blocked non-HTTPS external update URL")
            }
            val conn = (parsed.openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = connectTimeoutMs
                readTimeout = readTimeoutMs
                setRequestProperty("User-Agent", EXTERNAL_USER_AGENT)
                if (!accept.isNullOrBlank()) setRequestProperty("Accept", accept)
            }
            val code = conn.responseCode
            if (code in listOf(301, 302, 303, 307, 308)) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) throw java.io.IOException("Empty redirect location")
                currentUrl = URL(parsed, loc).toString()
                continue
            }
            return conn
        }
        throw java.io.IOException("Too many redirects while fetching GitHub release")
    }

    private fun fetchExternalText(urlStr: String, accept: String? = null, readTimeoutMs: Int = 12000): String {
        val conn = openExternalHttpsConnection(urlStr, 8000, readTimeoutMs, accept)
        try {
            val code = conn.responseCode
            if (code !in 200..299) throw java.io.IOException("HTTP $code")
            return conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
        } finally {
            conn.disconnect()
        }
    }

    private fun fetchGitHubReleaseApkInfo(): ApkUpdateInfo? {
        val endpoints = listOf(GITHUB_RELEASES_API_PRIMARY, GITHUB_RELEASES_API_FALLBACK)
        var lastError: Exception? = null
        for (apiUrl in endpoints) {
            try {
                val raw = fetchExternalText(apiUrl, accept = "application/vnd.github+json", readTimeoutMs = 10000)
                val rel = JSONObject(raw)
                val tag = rel.optString("tag_name", "").trim()
                val versionClean = tag.removePrefix("v").removePrefix("V").ifBlank { continue }
                val assets = rel.optJSONArray("assets") ?: continue
                var apkAsset: JSONObject? = null
                var sumsUrl: String? = null
                for (i in 0 until assets.length()) {
                    val item = assets.optJSONObject(i) ?: continue
                    val name = item.optString("name", "")
                    if (name.equals("MiniLlama.apk", ignoreCase = true) || (apkAsset == null && name.endsWith(".apk", ignoreCase = true))) {
                        apkAsset = item
                    } else if (name.equals("SHA256SUMS.txt", ignoreCase = true)) {
                        sumsUrl = item.optString("browser_download_url", "").takeIf { it.startsWith("https://") }
                    }
                }
                if (apkAsset == null) continue
                val dlUrl = apkAsset.optString("browser_download_url", "")
                if (!dlUrl.startsWith("https://")) continue
                val sizeBytes = apkAsset.optLong("size", 0L)
                var sha = apkAsset.optString("digest", "").trim()
                if (sha.startsWith("sha256:", ignoreCase = true)) {
                    sha = sha.substringAfter(":").trim().lowercase(Locale.US)
                } else if (sha.length != 64) {
                    sha = ""
                }
                if (sha.isEmpty() && !sumsUrl.isNullOrBlank()) {
                    try {
                        val sumsText = fetchExternalText(sumsUrl, accept = "text/plain", readTimeoutMs = 8000)
                        for (line in sumsText.lineSequence()) {
                            val parts = line.trim().split(Regex("\\s+"))
                            if (parts.size >= 2 && parts[0].length == 64 && parts.last().equals("MiniLlama.apk", ignoreCase = true)) {
                                sha = parts[0].lowercase(Locale.US)
                                break
                            }
                        }
                    } catch (_: Throwable) {
                    }
                }
                return ApkUpdateInfo(
                    origin = apiUrl,
                    versionCode = currentAppVersionCode() + 1L,
                    versionName = versionClean,
                    sha256 = sha,
                    sizeBytes = sizeBytes,
                    downloadUrl = dlUrl,
                    source = "GitHub Releases",
                    isExternalHttps = true,
                )
            } catch (e: Exception) {
                lastError = e
            }
        }
        if (lastError != null) throw lastError
        return null
    }

    private fun presentApkUpdateIfNewer(info: ApkUpdateInfo, promptUser: Boolean, manualCheck: Boolean): Boolean {
        val curName = currentAppVersionName()
        val curCode = currentAppVersionCode()
        val isNewer = if (info.isExternalHttps) {
            val cmp = compareSemver(info.versionName, curName)
            if (cmp > 0) {
                true
            } else if (cmp == 0 && info.sha256.isNotEmpty()) {
                val installedSha = currentInstalledApkSha256()
                installedSha.isNotEmpty() && !installedSha.equals(info.sha256, ignoreCase = true)
            } else {
                false
            }
        } else {
            info.versionCode > curCode
        }
        if (!isNewer) return false

        pendingApkUpdate = info
        val payload = JSONObject()
            .put("available", true)
            .put("current_version_code", curCode)
            .put("current_version_name", curName)
            .put("version_code", info.versionCode)
            .put("version_name", info.versionName)
            .put("size_bytes", info.sizeBytes)
            .put("sha256", info.sha256)
            .put("source", info.source)
        emitWebEvent("minillama-apk-update-available", payload)
        emitWebEvent("minillama-apk-update-status", payload)

        val dismissedSha = prefs.getString(PREF_DISMISSED_APK_SHA, "") ?: ""
        val dismissKey = info.sha256.ifBlank { info.versionName }
        if (promptUser && (manualCheck || dismissKey != dismissedSha)) {
            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    showApkUpdateDialog(info)
                }
            }
        }
        return true
    }

    private fun evaluateRemoteApkJson(
        origin: String,
        apkObj: JSONObject?,
        promptUser: Boolean,
        manualCheck: Boolean = false,
    ) {
        if (apkObj == null || !apkObj.optBoolean("built", false)) {
            if (manualCheck) {
                runOnUiThread {
                    Toast.makeText(this, "MiniLlama v${currentAppVersionName()} is up to date.", Toast.LENGTH_SHORT).show()
                }
            }
            emitWebEvent(
                "minillama-apk-update-status",
                JSONObject()
                    .put("available", false)
                    .put("current_version_code", currentAppVersionCode())
                    .put("current_version_name", currentAppVersionName()),
            )
            return
        }
        val remoteCode = apkObj.optLong("version_code", 0L)
        val remoteName = apkObj.optString("version_name", "").ifBlank { "v$remoteCode" }
        val remoteSha = apkObj.optString("sha256", "")
        val remoteSize = apkObj.optLong("size_bytes", 0L)
        val relUrl = apkObj.optString("download_url", "/api/android/minillama.apk").ifBlank { "/api/android/minillama.apk" }
        val fullUrl = if (relUrl.startsWith("http")) relUrl else origin.trimEnd('/') + "/" + relUrl.trimStart('/')
        val curCode = currentAppVersionCode()

        val info = ApkUpdateInfo(
            origin = origin,
            versionCode = remoteCode,
            versionName = remoteName,
            sha256 = remoteSha,
            sizeBytes = remoteSize,
            downloadUrl = fullUrl,
            source = "MiniLlama PC",
            isExternalHttps = false,
        )
        if (!presentApkUpdateIfNewer(info, promptUser = promptUser, manualCheck = manualCheck)) {
            pendingApkUpdate = null
            emitWebEvent(
                "minillama-apk-update-status",
                JSONObject()
                    .put("available", false)
                    .put("current_version_code", curCode)
                    .put("current_version_name", currentAppVersionName())
                    .put("remote_version_code", remoteCode)
                    .put("remote_version_name", remoteName),
            )
            if (manualCheck) {
                runOnUiThread {
                    Toast.makeText(this, "MiniLlama v${currentAppVersionName()} (build $curCode) is up to date.", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    private fun checkForApkUpdate(origin: String, manualCheck: Boolean) {
        Thread {
            var githubChecked = false
            var githubError: Exception? = null
            try {
                val ghInfo = fetchGitHubReleaseApkInfo()
                if (ghInfo != null) {
                    githubChecked = true
                    if (presentApkUpdateIfNewer(ghInfo, promptUser = true, manualCheck = manualCheck)) {
                        return@Thread
                    }
                }
            } catch (e: Exception) {
                githubError = e
            }

            // Optional fallback to paired local MiniLlama PC (e.g., offline LAN or local dev build)
            val hasPairedPc = origin.isNotBlank() && origin.startsWith("http") && !origin.startsWith(STANDALONE_ORIGIN)
            if (hasPairedPc) {
                try {
                    val apkJson = fetchJsonObject("$origin/api/android/apk-version", 4000, 8000)
                    evaluateRemoteApkJson(origin, apkJson, promptUser = true, manualCheck = manualCheck)
                    return@Thread
                } catch (_: Exception) {
                }
            }

            val curCode = currentAppVersionCode()
            val curName = currentAppVersionName()
            if (githubChecked) {
                pendingApkUpdate = null
                emitWebEvent(
                    "minillama-apk-update-status",
                    JSONObject()
                        .put("available", false)
                        .put("current_version_code", curCode)
                        .put("current_version_name", curName)
                        .put("source", "GitHub Releases"),
                )
                if (manualCheck) {
                    runOnUiThread {
                        Toast.makeText(this, "MiniLlama v$curName is up to date (GitHub Releases).", Toast.LENGTH_SHORT).show()
                    }
                }
            } else if (manualCheck) {
                runOnUiThread {
                    val msg = githubError?.message ?: "Could not reach GitHub Releases"
                    Toast.makeText(this, "Update check failed: $msg", Toast.LENGTH_LONG).show()
                }
            }
        }.start()
    }

    private fun showApkUpdateDialog(info: ApkUpdateInfo) {
        val mb = if (info.sizeBytes > 0) String.format(Locale.US, "%.1f MB", info.sizeBytes / (1024.0 * 1024.0)) else ""
        val sizeLine = if (mb.isNotEmpty()) " ($mb)" else ""
        val availLine = if (info.isExternalHttps) {
            "Available: v${info.versionName}$sizeLine"
        } else {
            "Available: v${info.versionName} (build ${info.versionCode})$sizeLine"
        }
        AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
            .setTitle("MiniLlama Update Available")
            .setMessage(
                "A newer MiniLlama Android app is available from ${info.source}:\n\n" +
                    "Installed: v${currentAppVersionName()} (build ${currentAppVersionCode()})\n" +
                    "$availLine\n\n" +
                    "Download and install it now? Your local models, chats, and vault are preserved."
            )
            .setPositiveButton("Update Now") { _, _ ->
                downloadAndInstallApkUpdate(info)
            }
            .setNegativeButton("Later") { _, _ ->
                val key = info.sha256.ifBlank { info.versionName }
                if (key.isNotEmpty()) {
                    prefs.edit().putString(PREF_DISMISSED_APK_SHA, key).apply()
                }
            }
            .show()
    }

    private fun downloadAndInstallApkUpdate(info: ApkUpdateInfo) {
        if (!apkUpdating.compareAndSet(false, true)) {
            runOnUiThread { Toast.makeText(this, "APK update download is already in progress.", Toast.LENGTH_SHORT).show() }
            return
        }
        showSyncProgress(
            "Updating MiniLlama App",
            "Downloading v${info.versionName}...",
            4,
            indeterminate = false,
            allowOffline = false,
        )
        Thread {
            try {
                val updatesDir = File(cacheDir, "apk_updates").apply { mkdirs() }
                val destApk = File(updatesDir, "MiniLlama-update.apk")
                val partApk = File(updatesDir, "MiniLlama-update.apk.part")
                val conn = if (info.isExternalHttps) {
                    openExternalHttpsConnection(info.downloadUrl, 12000, 60000, accept = "application/octet-stream")
                } else {
                    openLocalConnection(info.downloadUrl, 10000, 60000)
                }
                val md = MessageDigest.getInstance("SHA-256")
                try {
                    val code = conn.responseCode
                    if (code !in 200..299) throw java.io.IOException("HTTP $code")
                    val total = conn.contentLengthLong.takeIf { it > 0L } ?: info.sizeBytes
                    val buf = ByteArray(131072)
                    val startMs = System.currentTimeMillis()
                    var done = 0L
                    var lastEmit = 0L
                    conn.inputStream.use { inp ->
                        FileOutputStream(partApk).use { out ->
                            while (true) {
                                val n = inp.read(buf)
                                if (n <= 0) break
                                out.write(buf, 0, n)
                                md.update(buf, 0, n)
                                done += n
                                val now = System.currentTimeMillis()
                                if (now - lastEmit >= 180L) {
                                    lastEmit = now
                                    val pct = if (total > 0L) ((done * 95L) / total).toInt().coerceIn(5, 95) else 50
                                    val doneMb = String.format(Locale.US, "%.1f MB", done / (1024.0 * 1024.0))
                                    val totMb = if (total > 0L) String.format(Locale.US, " / %.1f MB", total / (1024.0 * 1024.0)) else ""
                                    val dtSec = ((now - startMs) / 1000.0).coerceAtLeast(0.2)
                                    val bps = done / dtSec
                                    val rateMb = bps / (1024.0 * 1024.0)
                                    val ratePart = if (rateMb >= 0.1) String.format(Locale.US, " · %.1f MB/s", rateMb) else ""
                                    val etaPart = if (total > done && bps > 4096.0) " · ${onDevice.formatEta((total - done) / bps)} left" else ""
                                    val statusMsg = "Downloading v${info.versionName} ($doneMb$totMb$ratePart$etaPart)"
                                    showSyncProgress("Updating MiniLlama App", statusMsg, pct, indeterminate = false, allowOffline = false)
                                    emitWebEvent(
                                        "minillama-apk-update-progress",
                                        JSONObject().put("progress", pct).put("message", statusMsg).put("state", "running"),
                                    )
                                }
                            }
                        }
                    }
                } finally {
                    conn.disconnect()
                }
                val actualSha = md.digest().joinToString("") { "%02x".format(it) }
                if (info.sha256.isNotEmpty() && !actualSha.equals(info.sha256, ignoreCase = true)) {
                    partApk.delete()
                    throw java.io.IOException("APK checksum mismatch — download interrupted. Please retry.")
                }
                if (destApk.exists()) destApk.delete()
                if (!partApk.renameTo(destApk)) {
                    partApk.copyTo(destApk, overwrite = true)
                    partApk.delete()
                }
                hideSyncProgress()
                emitWebEvent(
                    "minillama-apk-update-progress",
                    JSONObject().put("progress", 100).put("message", "Launching Android installer...").put("state", "done"),
                )
                runOnUiThread {
                    triggerApkInstall(destApk)
                }
            } catch (e: Exception) {
                hideSyncProgress()
                emitWebEvent(
                    "minillama-apk-update-progress",
                    JSONObject().put("progress", 0).put("message", e.message ?: "Update failed").put("state", "error"),
                )
                runOnUiThread {
                    Toast.makeText(this, "APK update failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            } finally {
                apkUpdating.set(false)
            }
        }.start()
    }

    private fun triggerApkInstall(apkFile: File) {
        if (!packageManager.canRequestPackageInstalls()) {
            pendingInstallApkFile = apkFile
            AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Allow App Updates")
                .setMessage("Enable 'Allow from this source' for MiniLlama so it can install its own updates directly from your PC.")
                .setPositiveButton("Open Setting") { _, _ ->
                    val intent = Intent(
                        Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                        Uri.parse("package:$packageName"),
                    )
                    installPermissionLauncher.launch(intent)
                }
                .setNegativeButton("Cancel", null)
                .show()
            return
        }
        launchApkInstaller(apkFile)
    }

    private fun launchApkInstaller(apkFile: File) {
        try {
            val contentUri = FileProvider.getUriForFile(this, "$packageName.fileprovider", apkFile)
            val intent = Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(contentUri, "application/vnd.android.package-archive")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            startActivity(intent)
        } catch (e: Exception) {
            Toast.makeText(this, "Could not launch installer: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun showSyncProgress(
        title: String,
        detail: String,
        progress: Int,
        indeterminate: Boolean = false,
        allowOffline: Boolean = hasAnyOfflineUi(),
    ) {
        runOnUiThread {
            if (!isFinishing && !isDestroyed) {
                syncTitleView.text = title
                syncDetailView.text = detail
                syncProgressBar.isIndeterminate = indeterminate
                syncProgressBar.progress = progress.coerceIn(0, 100)
                syncOfflineBtn.visibility = if (allowOffline) View.VISIBLE else View.GONE
                syncOverlay.visibility = View.VISIBLE
            }
        }
    }

    private fun hideSyncProgress() {
        runOnUiThread {
            if (!isFinishing && !isDestroyed) {
                syncOverlay.visibility = View.GONE
            }
        }
    }

    private fun emitWebEvent(eventName: String, jsonDetail: JSONObject) {
        val quoted = JSONObject.quote(jsonDetail.toString())
        val js = "window.dispatchEvent(new CustomEvent('$eventName', { detail: JSON.parse($quoted) }));"
        runOnUiThread {
            if (!isFinishing && !isDestroyed) {
                webView.evaluateJavascript(js, null)
            }
        }
    }

    private fun loadStandaloneUi(baseOrigin: String = savedOriginOrDefault(), showToast: Boolean = false) {
        val html = vault.readCachedHtml() ?: readBundledHtml()
        if (html.isNullOrBlank()) {
            hideSyncProgress()
            promptServerSettings(cancelable = true)
            return
        }
        offlineMode = true
        pcConnected = false
        if ((prefs.getString(PREF_COMPUTE_TARGET, "phone") ?: "phone").equals("pc", ignoreCase = true)) {
            prefs.edit().putString(PREF_COMPUTE_TARGET, "phone").apply()
        }
        val cleanOrigin = if (baseOrigin.startsWith("http://") || baseOrigin.startsWith("https://")) {
            baseOrigin.trimEnd('/')
        } else {
            STANDALONE_ORIGIN
        }
        showSyncProgress("MiniLlama", "Starting On-Device Phone Mode...", 85, indeterminate = false, allowOffline = false)
        runOnUiThread {
            webView.loadDataWithBaseURL("$cleanOrigin/", html, "text/html", "UTF-8", cleanOrigin)
            mainHandler.postDelayed({
                hideSyncProgress()
                notifyPcConnectionChanged()
            }, 900)
            if (showToast) {
                Toast.makeText(this, "PC offline · Phone Mode ready", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun probePcStatusAsync(silent: Boolean = true) {
        val savedUrl = prefs.getString(PREF_SERVER_URL, null)
        if (savedUrl.isNullOrBlank()) {
            val wasConnected = pcConnected
            pcConnected = false
            offlineMode = true
            if (wasConnected) notifyPcConnectionChanged()
            return
        }
        if (!pcProbing.compareAndSet(false, true)) return
        val origin = originOf(savedUrl)
        Thread {
            try {
                val verJson = fetchJsonObject("$origin/api/app/ui-version", 2500, 3500)
                val wasConnected = pcConnected
                pcConnected = true
                if (!wasConnected || offlineMode) {
                    val remoteApk = verJson.optJSONObject("apk")
                    offlineMode = false
                    runOnUiThread {
                        Toast.makeText(this, "Connected to MiniLlama PC ($origin)", Toast.LENGTH_SHORT).show()
                        webView.loadUrl(savedUrl)
                        mainHandler.postDelayed({
                            notifyPcConnectionChanged()
                            evaluateRemoteApkJson(origin, remoteApk, promptUser = true, manualCheck = false)
                        }, 1600)
                    }
                    syncLocalMediaInBackground(origin)
                }
            } catch (_: Throwable) {
                val wasConnected = pcConnected
                pcConnected = false
                if (wasConnected || !offlineMode) {
                    offlineMode = true
                    if ((prefs.getString(PREF_COMPUTE_TARGET, "phone") ?: "phone").equals("pc", ignoreCase = true)) {
                        prefs.edit().putString(PREF_COMPUTE_TARGET, "phone").apply()
                    }
                    notifyPcConnectionChanged()
                    if (!silent) {
                        runOnUiThread {
                            Toast.makeText(this, "MiniLlama PC is offline · switched to Phone Mode", Toast.LENGTH_SHORT).show()
                        }
                    }
                }
            } finally {
                pcProbing.set(false)
            }
        }.start()
    }

    private fun launchQrScanner() {
        val opts = ScanOptions().apply {
            setDesiredBarcodeFormats(ScanOptions.QR_CODE)
            setPrompt("Scan MiniLlama Phone Link QR code")
            setBeepEnabled(false)
            setOrientationLocked(false)
        }
        qrLauncher.launch(opts)
    }

    private fun launchSaveAnywhere(filename: String, mime: String, file: File?, rawBytes: ByteArray?) {
        pendingExportFile = file
        pendingExportBytes = rawBytes
        pendingExportName = filename
        val intent = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = mime.ifBlank { "application/octet-stream" }
            putExtra(Intent.EXTRA_TITLE, filename)
        }
        exportLauncher.launch(intent)
    }

    inner class AndroidBridge {
        @JavascriptInterface
        fun isNativeApp(): Boolean = true

        @JavascriptInterface
        fun isOfflineMode(): Boolean = offlineMode

        @JavascriptInterface
        fun isPcConnected(): Boolean = pcConnected

        @JavascriptInterface
        fun isPcPaired(): Boolean = !prefs.getString(PREF_SERVER_URL, null).isNullOrBlank()

        @JavascriptInterface
        fun getSavedPcOrigin(): String {
            val saved = prefs.getString(PREF_SERVER_URL, null)
            return if (!saved.isNullOrBlank()) originOf(saved) else ""
        }

        @JavascriptInterface
        fun disconnectPc() {
            prefs.edit()
                .remove(PREF_SERVER_URL)
                .putString(PREF_COMPUTE_TARGET, "phone")
                .apply()
            pcConnected = false
            offlineMode = true
            pendingApkUpdate = null
            runOnUiThread {
                Toast.makeText(this@MainActivity, "Unlinked from MiniLlama PC · Standalone Phone Mode", Toast.LENGTH_SHORT).show()
                loadStandaloneUi(STANDALONE_ORIGIN, showToast = false)
            }
        }

        @JavascriptInterface
        fun reconnectPc() {
            val saved = prefs.getString(PREF_SERVER_URL, null)
            if (saved.isNullOrBlank()) {
                runOnUiThread { launchQrScanner() }
            } else {
                checkAndBoot(saved)
            }
        }

        @JavascriptInterface
        fun probePcStatus() {
            probePcStatusAsync(silent = true)
        }

        @JavascriptInterface
        fun isStrictCa(): Boolean = this@MainActivity.isStrictCa()

        @JavascriptInterface
        fun hasCustomCa(): Boolean = loadCustomCaCert() != null

        @JavascriptInterface
        fun isAutoDownloadEnabled(): Boolean = this@MainActivity.isAutoDownloadEnabled()

        @JavascriptInterface
        fun setAutoDownloadEnabled(enabled: Boolean) {
            prefs.edit().putBoolean(PREF_AUTO_DOWNLOAD_MEDIA, enabled).apply()
            if (enabled && !offlineMode) {
                val url = prefs.getString(PREF_SERVER_URL, null)
                if (!url.isNullOrBlank()) {
                    syncLocalMediaInBackground(originOf(url))
                }
            }
            runOnUiThread {
                webView.evaluateJavascript("window.dispatchEvent(new CustomEvent('minillama-local-media-updated'));", null)
            }
        }

        @JavascriptInterface
        fun getComputeTarget(): String = currentComputeTarget()

        @JavascriptInterface
        fun setComputeTarget(target: String) {
            val clean = target.trim().lowercase(Locale.ROOT)
            if (clean in listOf("pc", "phone", "cloud")) {
                prefs.edit().putString(PREF_COMPUTE_TARGET, clean).apply()
                emitWebEvent("minillama-compute-target-changed", JSONObject().put("target", clean))
            }
        }

        @JavascriptInterface
        fun listPhoneModels(): String = onDevice.listModelsPayload()

        @JavascriptInterface
        fun listPcModels(): String {
            val savedUrl = prefs.getString(PREF_SERVER_URL, null)
            if (savedUrl.isNullOrBlank()) {
                return JSONObject().put("models", org.json.JSONArray()).put("ok", false).put("error", "Not paired to PC yet").toString()
            }
            val origin = originOf(savedUrl)
            return try {
                val conn = openLocalConnection("$origin/api/android/pc-models", 5000, 12000)
                try {
                    val code = conn.responseCode
                    if (code !in 200..299) {
                        JSONObject().put("models", org.json.JSONArray()).put("ok", false).put("error", "HTTP $code").toString()
                    } else {
                        val txt = conn.inputStream.bufferedReader().use { it.readText() }
                        JSONObject(txt).put("ok", true).toString()
                    }
                } finally {
                    conn.disconnect()
                }
            } catch (e: Exception) {
                JSONObject().put("models", org.json.JSONArray()).put("ok", false).put("error", e.message ?: "PC unreachable").toString()
            }
        }

        @JavascriptInterface
        fun downloadPhoneModel(specJson: String) {
            onDevice.startDownload(specJson) { pct, msg, st ->
                emitWebEvent(
                    "minillama-phone-model-progress",
                    JSONObject().apply {
                        put("progress", pct)
                        put("message", msg)
                        put("state", st)
                    },
                )
            }
        }

        @JavascriptInterface
        fun deletePhoneModel(id: String): Boolean = onDevice.deleteModel(id)

        @JavascriptInterface
        fun uploadModelToPc(modelId: String) {
            onDevice.uploadModelToPc(modelId) { pct, msg, st ->
                emitWebEvent(
                    "minillama-phone-model-progress",
                    JSONObject().apply {
                        put("progress", pct)
                        put("message", msg)
                        put("state", st)
                        put("direction", "upload")
                    },
                )
                if (st == "done") {
                    runOnUiThread {
                        webView.evaluateJavascript("window.dispatchEvent(new CustomEvent('minillama-pc-models-updated'));", null)
                    }
                }
            }
        }

        @JavascriptInterface
        fun phoneChatStart(reqJson: String) {
            var reqId = ""
            try {
                val req = JSONObject(reqJson)
                reqId = req.optString("request_id", "")
                val modelId = req.optString("model_id", "")
                val messages = req.optJSONArray("messages")?.toString() ?: "[]"
                val imageB64 = req.optString("image_base64", "").takeIf { it.isNotBlank() }
                val temp = req.optDouble("temperature", 0.7).toFloat().takeIf { it.isFinite() } ?: 0.7f
                val maxTok = req.optInt("max_tokens", 1024)
                val deltaLock = Any()
                val deltaBuf = StringBuilder()
                val flushScheduled = AtomicBoolean(false)
                val drainDelta = {
                    val chunk = synchronized(deltaLock) {
                        if (deltaBuf.isEmpty()) "" else deltaBuf.toString().also { deltaBuf.setLength(0) }
                    }
                    if (chunk.isNotEmpty()) {
                        emitWebEvent("minillama-phone-llm-event", JSONObject().put("type", "delta").put("text", chunk).put("request_id", reqId))
                    }
                }
                val flushRunnable = Runnable {
                    flushScheduled.set(false)
                    drainDelta()
                }
                onDevice.runChat(
                    modelId,
                    messages,
                    imageB64,
                    temperature = temp,
                    maxTokens = maxTok,
                    onDelta = { delta ->
                        synchronized(deltaLock) { deltaBuf.append(delta) }
                        if (flushScheduled.compareAndSet(false, true)) {
                            mainHandler.postDelayed(flushRunnable, 35L)
                        }
                    },
                    onDone = {
                        mainHandler.removeCallbacks(flushRunnable)
                        flushScheduled.set(false)
                        drainDelta()
                        emitWebEvent("minillama-phone-llm-event", JSONObject().put("type", "done").put("request_id", reqId))
                    },
                    onError = { err ->
                        mainHandler.removeCallbacks(flushRunnable)
                        flushScheduled.set(false)
                        drainDelta()
                        emitWebEvent("minillama-phone-llm-event", JSONObject().put("type", "error").put("error", err).put("request_id", reqId))
                        uploadCrashLogsToPc("llm_error", errorMsg = err, force = true)
                    },
                    onStatus = { st ->
                        emitWebEvent("minillama-phone-llm-event", JSONObject().put("type", "status").put("text", st).put("request_id", reqId))
                    },
                )
            } catch (t: Throwable) {
                val err = t.message ?: t.javaClass.simpleName
                emitWebEvent("minillama-phone-llm-event", JSONObject().put("type", "error").put("error", err).put("request_id", reqId))
                uploadCrashLogsToPc("llm_error", errorMsg = err, force = true)
            }
        }

        @JavascriptInterface
        fun phoneChatCancel() {
            onDevice.cancelChat()
        }

        @JavascriptInterface
        fun phoneSdGenerate(reqJson: String) {
            var reqId = ""
            try {
                val req = JSONObject(reqJson)
                reqId = req.optString("request_id", "")
                val modelId = req.optString("model_id", "")
                val prompt = req.optString("prompt", "")
                val neg = req.optString("negative_prompt", "").takeIf { it.isNotBlank() }
                val w = req.optInt("width", 0)
                val h = req.optInt("height", 0)
                val steps = req.optInt("steps", 0)
                val cfg = req.optDouble("cfg", 0.0).toFloat().takeIf { it.isFinite() } ?: 0f
                val seed = req.optLong("seed", -1L)
                val imgB64 = req.optString("init_image_base64", "").takeIf { it.isNotBlank() }
                val strength = req.optDouble("strength", 0.7).toFloat().takeIf { it.isFinite() } ?: 0.7f
                onDevice.runStableDiffusion(
                    modelId, prompt, neg, w, h, steps, cfg, seed, imgB64, strength,
                    onProgress = { pct, msg ->
                        emitWebEvent("minillama-phone-sd-event", JSONObject().put("type", "progress").put("pct", pct).put("message", msg).put("request_id", reqId))
                    },
                    onDone = { url, name ->
                        emitWebEvent("minillama-phone-sd-event", JSONObject().put("type", "done").put("url", url).put("filename", name).put("request_id", reqId))
                        runOnUiThread {
                            webView.evaluateJavascript("window.dispatchEvent(new CustomEvent('minillama-local-media-updated'));", null)
                        }
                    },
                    onError = { err ->
                        emitWebEvent("minillama-phone-sd-event", JSONObject().put("type", "error").put("error", err).put("request_id", reqId))
                        uploadCrashLogsToPc("sd_error", errorMsg = err, force = true)
                    },
                )
            } catch (t: Throwable) {
                val err = t.message ?: t.javaClass.simpleName
                emitWebEvent("minillama-phone-sd-event", JSONObject().put("type", "error").put("error", err).put("request_id", reqId))
                uploadCrashLogsToPc("sd_error", errorMsg = err, force = true)
            }
        }

        @JavascriptInterface
        fun listLocalMedia(): String = vault.listPayload(isAutoDownloadEnabled(), offlineMode)

        @JavascriptInterface
        fun exportLocalMedia(id: String) {
            val found = vault.findItemById(id)
            if (found == null) {
                runOnUiThread { Toast.makeText(this@MainActivity, "Local file not found", Toast.LENGTH_SHORT).show() }
                return
            }
            val (meta, file) = found
            val name = meta.optString("name", file.name)
            val mime = meta.optString("mime", vault.guessMime(name, meta.optString("kind", "")))
            runOnUiThread {
                launchSaveAnywhere(name, mime, file, null)
            }
        }

        @JavascriptInterface
        fun exportChatsJson() {
            val raw = vault.readChatsSnapshot().toByteArray(Charsets.UTF_8)
            runOnUiThread {
                launchSaveAnywhere("minillama-chats.json", "application/json", null, raw)
            }
        }

        @JavascriptInterface
        fun deleteLocalMedia(id: String): Boolean {
            val ok = vault.deleteItem(id)
            if (ok) {
                runOnUiThread {
                    webView.evaluateJavascript("window.dispatchEvent(new CustomEvent('minillama-local-media-updated'));", null)
                }
            }
            return ok
        }

        @JavascriptInterface
        fun syncNow() {
            val url = prefs.getString(PREF_SERVER_URL, null)
            if (url.isNullOrBlank()) {
                runOnUiThread { Toast.makeText(this@MainActivity, "No MiniLlama PC URL configured", Toast.LENGTH_SHORT).show() }
                return
            }
            Thread {
                try {
                    val origin = originOf(url)
                    val verJson = fetchJsonObject("$origin/api/app/ui-version", 4000, 6000)
                    val remoteVer = verJson.optString("version", "")
                    if (remoteVer.isNotEmpty() && remoteVer != vault.cachedVersion()) {
                        downloadUiBundle(url, origin, remoteVer, verJson.optInt("html_bytes", 0)) { pct, msg ->
                            showSyncProgress("Updating MiniLlama UI...", msg, pct, indeterminate = false, allowOffline = true)
                        }
                    }
                    syncLocalMedia(origin) { pct, msg ->
                        showSyncProgress("Syncing Local Media...", msg, pct, indeterminate = false, allowOffline = true)
                    }
                    hideSyncProgress()
                    runOnUiThread {
                        Toast.makeText(this@MainActivity, "Sync complete", Toast.LENGTH_SHORT).show()
                        webView.evaluateJavascript("window.dispatchEvent(new CustomEvent('minillama-local-media-updated'));", null)
                    }
                } catch (e: Exception) {
                    hideSyncProgress()
                    runOnUiThread {
                        Toast.makeText(this@MainActivity, "PC offline: ${e.message}", Toast.LENGTH_SHORT).show()
                    }
                }
            }.start()
        }

        @JavascriptInterface
        fun scanQrCode() {
            runOnUiThread { launchQrScanner() }
        }

        @JavascriptInterface
        fun saveChatsSnapshot(json: String) {
            vault.saveChatsSnapshot(json)
        }

        @JavascriptInterface
        fun getChatsSnapshot(): String = vault.readChatsSnapshot()

        @JavascriptInterface
        fun openSettings() {
            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    promptServerSettings(cancelable = true)
                }
            }
        }

        @JavascriptInterface
        fun sendCrashLogsToPc() {
            uploadCrashLogsToPc("manual", force = true, notifyUser = true)
        }

        @JavascriptInterface
        fun getAppVersion(): String {
            val out = JSONObject()
                .put("version_code", currentAppVersionCode())
                .put("version_name", currentAppVersionName())
            pendingApkUpdate?.let { u ->
                out.put(
                    "pending_update",
                    JSONObject()
                        .put("version_code", u.versionCode)
                        .put("version_name", u.versionName)
                        .put("size_bytes", u.sizeBytes)
                        .put("sha256", u.sha256),
                )
            }
            return out.toString()
        }

        @JavascriptInterface
        fun checkApkUpdate() {
            checkForApkUpdate(savedOriginOrDefault(), manualCheck = true)
        }

        @JavascriptInterface
        fun installApkUpdate() {
            val upd = pendingApkUpdate
            if (upd != null) {
                downloadAndInstallApkUpdate(upd)
            } else {
                checkForApkUpdate(savedOriginOrDefault(), manualCheck = true)
            }
        }

        @JavascriptInterface
        fun getPhoneAccelerator(): String = onDevice.getAcceleratorMode()

        @JavascriptInterface
        fun setPhoneAccelerator(mode: String): String {
            val applied = onDevice.setAcceleratorMode(mode)
            emitWebEvent("minillama-phone-accel-changed", JSONObject().put("mode", applied))
            return applied
        }

        @JavascriptInterface
        fun getPhoneHardwareInfo(): String = onDevice.getHardwareInfoJson()

        @JavascriptInterface
        fun getPhoneSdProfile(): String = onDevice.getSdProfile()

        @JavascriptInterface
        fun setPhoneSdProfile(profile: String): String {
            val applied = onDevice.setSdProfile(profile)
            emitWebEvent("minillama-phone-accel-changed", JSONObject().put("sd_profile", applied))
            return applied
        }

        @JavascriptInterface
        fun requestPhoneRecommendations(requestId: String, forceRefresh: Boolean) {
            onDevice.fetchPhoneRecommendationsAsync(forceRefresh) { payload ->
                payload.put("request_id", requestId)
                emitWebEvent("minillama-phone-recommendations", payload)
            }
        }

        @JavascriptInterface
        fun unloadPhoneModels(): Boolean {
            return try {
                onDevice.unloadAll()
                true
            } catch (_: Throwable) {
                false
            }
        }
    }

    private fun uploadCrashLogsToPc(
        trigger: String,
        errorMsg: String? = null,
        force: Boolean = false,
        notifyUser: Boolean = false,
    ) {
        if (!::crashReporter.isInitialized) return
        val origin = savedOriginOrDefault()
        val manifest = try {
            if (::onDevice.isInitialized) onDevice.listModelsPayload() else ""
        } catch (_: Throwable) {
            ""
        }
        crashReporter.uploadToPcAsync(
            origin = origin,
            trigger = trigger,
            errorMsg = errorMsg,
            modelsManifest = manifest,
            force = force,
            connectionOpener = { url -> openLocalConnection(url, 6000, 15000) },
        ) { ok, msg ->
            runOnUiThread {
                if (notifyUser) {
                    Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
                }
                if (ok) {
                    emitWebEvent("minillama-crash-logs-updated", JSONObject().put("message", msg))
                }
            }
        }
    }

    @Suppress("DEPRECATION")
    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.statusBarColor = Color.TRANSPARENT
        window.navigationBarColor = Color.TRANSPARENT
        WindowCompat.getInsetsController(window, window.decorView).apply {
            isAppearanceLightStatusBars = false
            isAppearanceLightNavigationBars = false
        }

        vault = LocalMediaVault(this)
        crashReporter = CrashReporter(this)
        crashReporter.installUncaughtHandler()
        onDevice = OnDeviceEngine(
            this,
            vault,
            localOriginProvider = { savedOriginOrDefault() },
            localConnectionOpener = { url -> openLocalConnection(url, 15000, 120000) },
            crashReporter = crashReporter,
        )

        val container = FrameLayout(this).apply {
            setBackgroundColor(Color.parseColor("#0E1015"))
        }
        ViewCompat.setOnApplyWindowInsetsListener(container) { v, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars()
                    or WindowInsetsCompat.Type.displayCutout()
                    or WindowInsetsCompat.Type.ime()
            )
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            WindowInsetsCompat.CONSUMED
        }
        webView = WebView(this)
        syncOverlay = buildSyncOverlay()
        container.addView(webView, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        container.addView(syncOverlay, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        setContentView(container)
        ViewCompat.requestApplyInsets(container)

        CookieManager.getInstance().setAcceptCookie(true)
        CookieManager.getInstance().setAcceptThirdPartyCookies(webView, true)

        val s = webView.settings
        s.javaScriptEnabled = true
        s.domStorageEnabled = true
        s.allowFileAccess = true
        s.mediaPlaybackRequiresUserGesture = false
        s.mixedContentMode = WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE
        // Privacy: strip exact phone model & OS build number from WebView User-Agent (Chrome Reduced UA format)
        s.userAgentString = "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Mobile Safari/537.36"

        webView.addJavascriptInterface(AndroidBridge(), "MiniLlamaAndroid")

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (webView.canGoBack()) {
                    webView.goBack()
                } else {
                    isEnabled = false
                    onBackPressedDispatcher.onBackPressed()
                }
            }
        })

        webView.webViewClient = object : WebViewClient() {
            override fun shouldInterceptRequest(view: WebView?, request: WebResourceRequest?): WebResourceResponse? {
                val path = request?.url?.path ?: return null
                if (path.startsWith("/__local_media__/")) {
                    val rel = path.removePrefix("/__local_media__/")
                    val file = vault.resolveLocalFile(rel) ?: return null
                    val mime = vault.guessMime(file.name, "")
                    return try {
                        WebResourceResponse(
                            mime,
                            null,
                            200,
                            "OK",
                            mapOf("Cache-Control" to "no-store", "Access-Control-Allow-Origin" to "*"),
                            FileInputStream(file),
                        )
                    } catch (_: Exception) {
                        null
                    }
                }
                if (offlineMode) {
                    if (path == "/manifest.json" || path == "/assets/manifest.json") {
                        (vault.readCachedAsset("manifest.json") ?: readBundledAssetBytes("manifest.json"))?.let { bytes ->
                            return WebResourceResponse("application/manifest+json", "utf-8", ByteArrayInputStream(bytes))
                        }
                    }
                    if (path == "/assets/icon-192.png") {
                        (vault.readCachedAsset("icon-192.png") ?: readBundledAssetBytes("icon-192.png"))?.let { bytes ->
                            return WebResourceResponse("image/png", null, ByteArrayInputStream(bytes))
                        }
                    }
                    if (path == "/assets/minillama.png") {
                        (vault.readCachedAsset("minillama.png") ?: readBundledAssetBytes("minillama.png"))?.let { bytes ->
                            return WebResourceResponse("image/png", null, ByteArrayInputStream(bytes))
                        }
                    }
                    if (path.startsWith("/api/") || path.startsWith("/v1/")) {
                        val body = """{"offline":true,"pc_connected":false,"message":"MiniLlama PC is not connected."}""".toByteArray(Charsets.UTF_8)
                        return WebResourceResponse(
                            "application/json",
                            "utf-8",
                            503,
                            "Service Unavailable",
                            mapOf("Cache-Control" to "no-store"),
                            ByteArrayInputStream(body),
                        )
                    }
                }
                return super.shouldInterceptRequest(view, request)
            }

            override fun onPageFinished(view: WebView?, url: String?) {
                super.onPageFinished(view, url)
                hideSyncProgress()
                notifyPcConnectionChanged()
            }

            override fun onReceivedSslError(view: WebView?, handler: SslErrorHandler?, error: SslError?) {
                val host = Uri.parse(error?.url ?: "").host ?: ""
                val isLocal = isPrivateOrConfiguredHost(host)
                if (!isStrictCa() && isLocal) {
                    handler?.proceed()
                    return
                }
                if (isStrictCa() && isLocal && verifyAgainstCustomCa(error?.certificate)) {
                    handler?.proceed()
                    return
                }
                handler?.cancel()
                if (isLocal && !isFinishing && !isDestroyed) {
                    runOnUiThread { showStrictCaBlockedDialog(host) }
                }
            }

            override fun onReceivedError(view: WebView?, request: WebResourceRequest?, error: WebResourceError?) {
                if (request?.isForMainFrame == true && !offlineMode && !isFinishing && !isDestroyed) {
                    loadStandaloneUi(savedOriginOrDefault(), showToast = true)
                    return
                }
            }
        }

        webView.webChromeClient = object : WebChromeClient() {
            override fun onPermissionRequest(request: PermissionRequest) {
                val perms = mutableListOf<String>()
                if (request.resources.contains(PermissionRequest.RESOURCE_AUDIO_CAPTURE)) {
                    perms.add(Manifest.permission.RECORD_AUDIO)
                }
                if (request.resources.contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE)) {
                    perms.add(Manifest.permission.CAMERA)
                }
                if (perms.any { ContextCompat.checkSelfPermission(this@MainActivity, it) != PackageManager.PERMISSION_GRANTED }) {
                    ActivityCompat.requestPermissions(this@MainActivity, perms.toTypedArray(), 101)
                }
                request.grant(request.resources)
            }

            override fun onShowFileChooser(
                webView: WebView?,
                filePathCallback: ValueCallback<Array<Uri>>?,
                fileChooserParams: FileChooserParams?
            ): Boolean {
                fileCallback?.onReceiveValue(null)
                fileCallback = filePathCallback
                val intent = fileChooserParams?.createIntent() ?: Intent(Intent.ACTION_GET_CONTENT).apply { type = "*/*" }
                filePicker.launch(intent)
                return true
            }
        }

        webView.setDownloadListener { url, userAgent, contentDisposition, mimeType, _ ->
            val parsed = Uri.parse(url)
            val path = parsed.path ?: ""
            if (path.startsWith("/__local_media__/")) {
                val file = vault.resolveLocalFile(path.removePrefix("/__local_media__/"))
                if (file != null) {
                    val fn = URLUtil.guessFileName(url, contentDisposition, mimeType)
                    launchSaveAnywhere(fn, vault.guessMime(fn, ""), file, null)
                }
                return@setDownloadListener
            }
            val filename = URLUtil.guessFileName(url, contentDisposition, mimeType)
            if (isPrivateOrConfiguredHost(parsed.host)) {
                downloadLocalFile(url, userAgent, mimeType, filename)
            } else {
                val req = DownloadManager.Request(parsed)
                req.setMimeType(mimeType)
                req.addRequestHeader("User-Agent", userAgent)
                req.setTitle(filename)
                req.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
                req.setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, filename)
                val dm = getSystemService(Context.DOWNLOAD_SERVICE) as DownloadManager
                dm.enqueue(req)
                Toast.makeText(this, "Downloading $filename", Toast.LENGTH_SHORT).show()
            }
        }

        val savedUrl = prefs.getString(PREF_SERVER_URL, null)
        if (savedUrl.isNullOrBlank()) {
            // Standalone Phone-First launch: boot immediately with bundled UI & zero PC required.
            loadStandaloneUi(STANDALONE_ORIGIN, showToast = false)
        } else {
            checkAndBoot(savedUrl)
        }

        // Quietly check GitHub Releases for a newer MiniLlama.apk shortly after startup
        mainHandler.postDelayed({
            if (!isFinishing && !isDestroyed) {
                checkForApkUpdate(savedOriginOrDefault(), manualCheck = false)
            }
        }, 3500L)
    }

    override fun onResume() {
        super.onResume()
        if (!prefs.getString(PREF_SERVER_URL, null).isNullOrBlank()) {
            mainHandler.postDelayed({
                if (!isFinishing && !isDestroyed) {
                    probePcStatusAsync(silent = true)
                }
            }, 1200L)
        }
    }

    override fun onDestroy() {
        try {
            onDevice.releaseAsync()
        } catch (_: Throwable) {
        }
        super.onDestroy()
    }

    private fun fetchJsonObject(urlStr: String, connectTimeoutMs: Int, readTimeoutMs: Int): JSONObject {
        val conn = openLocalConnection(urlStr, connectTimeoutMs, readTimeoutMs)
        try {
            val code = conn.responseCode
            if (code !in 200..299) throw java.io.IOException("HTTP $code")
            captureCookies(conn, urlStr)
            val body = conn.inputStream.bufferedReader().use { it.readText() }
            return JSONObject(body)
        } finally {
            conn.disconnect()
        }
    }

    private fun fetchBytes(urlStr: String, onProgress: ((Int, Int) -> Unit)? = null): ByteArray {
        val conn = openLocalConnection(urlStr, 8000, 30000)
        try {
            val code = conn.responseCode
            if (code !in 200..299) throw java.io.IOException("HTTP $code")
            captureCookies(conn, urlStr)
            val total = conn.contentLength
            val out = ByteArrayOutputStream()
            val buf = ByteArray(16384)
            var done = 0
            conn.inputStream.use { input ->
                while (true) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    out.write(buf, 0, read)
                    done += read
                    onProgress?.invoke(done, total)
                }
            }
            return out.toByteArray()
        } finally {
            conn.disconnect()
        }
    }

    private fun downloadUiBundle(
        fullUrl: String,
        origin: String,
        version: String,
        expectedBytes: Int,
        onStep: (Int, String) -> Unit,
    ) {
        onStep(10, "Connecting to $origin...")
        val htmlBytes = fetchBytes(fullUrl) { done, total ->
            val denom = if (total > 0) total else expectedBytes
            val pct = if (denom > 0) 15 + ((done * 55L) / denom).toInt().coerceIn(0, 55) else 45
            onStep(pct, "Downloading MiniLlama UI (${done / 1024} KB)...")
        }
        val html = htmlBytes.toString(Charsets.UTF_8)
        onStep(72, "Caching offline app manifest & icons...")
        val manifestJson = try {
            fetchBytes("$origin/manifest.json").toString(Charsets.UTF_8)
        } catch (_: Exception) {
            null
        }
        val iconBytes = try {
            fetchBytes("$origin/assets/icon-192.png")
        } catch (_: Exception) {
            null
        }
        onStep(78, "Saving offline UI bundle...")
        vault.saveUiBundle(html, version, origin, manifestJson, iconBytes)
    }

    private fun syncLocalMedia(origin: String, onStep: ((Int, String) -> Unit)? = null) {
        if (!isAutoDownloadEnabled()) return
        if (!mediaSyncing.compareAndSet(false, true)) return
        try {
            onStep?.invoke(80, "Checking generated media gallery...")
            val gallery = fetchJsonObject("$origin/api/media/gallery?limit=200", 5000, 15000)
            val arr = gallery.optJSONArray("items") ?: return
            val missing = mutableListOf<JSONObject>()
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                val id = obj.optString("id", "")
                if (id.isNotEmpty() && !vault.hasItem(id)) {
                    missing.add(obj)
                }
            }
            if (missing.isEmpty()) {
                onStep?.invoke(98, "Local media vault up to date")
                return
            }
            val totalCount = missing.size
            for ((idx, item) in missing.withIndex()) {
                val id = item.optString("id")
                val name = item.optString("name", "media_$idx")
                val kind = item.optString("kind", "image")
                val mtime = item.optDouble("mtime", 0.0)
                val relUrl = item.optString("url", "")
                val fullUrl = if (relUrl.startsWith("http")) relUrl else origin.trimEnd('/') + "/" + relUrl.trimStart('/')
                val pct = 80 + (((idx + 1) * 18) / totalCount)
                onStep?.invoke(pct, "Caching ${idx + 1}/$totalCount: $name...")
                val tmp = File(cacheDir, "vault_tmp_${System.currentTimeMillis()}_$idx")
                try {
                    val conn = openLocalConnection(fullUrl, 8000, 60000)
                    try {
                        if (conn.responseCode !in 200..299) continue
                        conn.inputStream.use { inp ->
                            FileOutputStream(tmp).use { out -> inp.copyTo(out) }
                        }
                    } finally {
                        conn.disconnect()
                    }
                    vault.upsertDownloadedItem(id, name, kind, mtime, tmp)
                } catch (_: Exception) {
                    tmp.delete()
                }
            }
            runOnUiThread {
                webView.evaluateJavascript("window.dispatchEvent(new CustomEvent('minillama-local-media-updated'));", null)
            }
        } catch (_: Exception) {
        } finally {
            mediaSyncing.set(false)
        }
    }

    private fun syncLocalMediaInBackground(origin: String) {
        if (!isAutoDownloadEnabled()) return
        Thread { syncLocalMedia(origin, null) }.start()
    }

    private fun bootstrapAndSync(serverUrl: String, isFirstSync: Boolean) {
        val origin = originOf(serverUrl)
        offlineMode = false
        showSyncProgress(
            if (isFirstSync) "Linking MiniLlama PC" else "Updating MiniLlama UI",
            "Connecting to MiniLlama PC ($origin)...",
            10,
            indeterminate = true,
            allowOffline = hasAnyOfflineUi(),
        )
        Thread {
            try {
                val verJson = fetchJsonObject("$origin/api/app/ui-version", 4500, 8000)
                val remoteVer = verJson.optString("version", "")
                val htmlBytesHint = verJson.optInt("html_bytes", 0)
                val remoteApk = verJson.optJSONObject("apk")
                downloadUiBundle(serverUrl, origin, remoteVer, htmlBytesHint) { pct, msg ->
                    showSyncProgress(
                        if (isFirstSync) "Linking MiniLlama PC" else "Updating MiniLlama UI",
                        msg,
                        pct,
                        indeterminate = false,
                        allowOffline = hasAnyOfflineUi(),
                    )
                }
                if (isFirstSync && isAutoDownloadEnabled()) {
                    syncLocalMedia(origin) { pct, msg ->
                        showSyncProgress("Syncing Offline Media Vault", msg, pct, indeterminate = false, allowOffline = true)
                    }
                }
                pcConnected = true
                offlineMode = false
                showSyncProgress("MiniLlama PC Linked", "Opening full interface...", 96, indeterminate = false, allowOffline = false)
                runOnUiThread {
                    webView.loadUrl(serverUrl)
                    mainHandler.postDelayed({
                        hideSyncProgress()
                        notifyPcConnectionChanged()
                        evaluateRemoteApkJson(origin, remoteApk, promptUser = true, manualCheck = false)
                    }, 1800)
                    if (!isFirstSync) syncLocalMediaInBackground(origin)
                }
            } catch (e: Exception) {
                pcConnected = false
                runOnUiThread {
                    Toast.makeText(this, "Could not reach PC (${e.message}) — staying in Phone Mode", Toast.LENGTH_LONG).show()
                }
                loadStandaloneUi(origin, showToast = false)
            }
        }.start()
    }

    private fun checkAndBoot(serverUrl: String) {
        val origin = originOf(serverUrl)
        showSyncProgress(
            "MiniLlama",
            "Checking MiniLlama PC ($origin)...",
            15,
            indeterminate = true,
            allowOffline = hasAnyOfflineUi(),
        )
        Thread {
            try {
                val verJson = fetchJsonObject("$origin/api/app/ui-version", 2500, 3500)
                val remoteVer = verJson.optString("version", "")
                val remoteApk = verJson.optJSONObject("apk")
                val needsUiDownload = !vault.hasCachedUi() || (remoteVer.isNotEmpty() && remoteVer != vault.cachedVersion())
                if (needsUiDownload) {
                    val firstTime = !vault.hasCachedUi()
                    showSyncProgress(
                        if (firstTime) "Syncing MiniLlama UI" else "Auto-Updating MiniLlama UI",
                        "Fetching latest UI from $origin...",
                        12,
                        indeterminate = false,
                        allowOffline = hasAnyOfflineUi(),
                    )
                    downloadUiBundle(serverUrl, origin, remoteVer, verJson.optInt("html_bytes", 0)) { pct, msg ->
                        showSyncProgress(
                            if (firstTime) "Syncing MiniLlama UI" else "Auto-Updating MiniLlama UI",
                            msg,
                            pct,
                            indeterminate = false,
                            allowOffline = hasAnyOfflineUi(),
                        )
                    }
                    if (firstTime && isAutoDownloadEnabled()) {
                        syncLocalMedia(origin) { pct, msg ->
                            showSyncProgress("Syncing Offline Media Vault", msg, pct, indeterminate = false, allowOffline = true)
                        }
                    }
                }
                pcConnected = true
                offlineMode = false
                showSyncProgress("MiniLlama", "Connected to MiniLlama PC — loading interface...", 90, indeterminate = false, allowOffline = false)
                uploadCrashLogsToPc("startup", force = false)
                runOnUiThread {
                    webView.loadUrl(serverUrl)
                    mainHandler.postDelayed({
                        hideSyncProgress()
                        notifyPcConnectionChanged()
                        evaluateRemoteApkJson(origin, remoteApk, promptUser = true, manualCheck = false)
                    }, 1800)
                    syncLocalMediaInBackground(origin)
                }
            } catch (_: Exception) {
                loadStandaloneUi(origin, showToast = true)
            }
        }.start()
    }

    private fun downloadLocalFile(urlStr: String, userAgent: String, mimeType: String?, filename: String) {
        val cookie = CookieManager.getInstance().getCookie(urlStr)
        Toast.makeText(this, "Downloading $filename...", Toast.LENGTH_SHORT).show()
        Thread {
            try {
                val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = true
                    connectTimeout = 15000
                    readTimeout = 60000
                    setRequestProperty("User-Agent", userAgent)
                    if (!cookie.isNullOrBlank()) setRequestProperty("Cookie", cookie)
                    if (this is HttpsURLConnection) {
                        val (factory, verifier) = buildLocalSslSocketFactory(trustAnyLocal = !isStrictCa())
                        sslSocketFactory = factory
                        hostnameVerifier = verifier
                    }
                }
                conn.connect()
                val code = conn.responseCode
                if (code !in 200..299) {
                    throw java.io.IOException("HTTP $code")
                }
                val resolvedMime = mimeType ?: conn.contentType ?: "application/octet-stream"
                conn.inputStream.use { input ->
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        val cv = ContentValues().apply {
                            put(MediaStore.Downloads.DISPLAY_NAME, filename)
                            put(MediaStore.Downloads.MIME_TYPE, resolvedMime)
                            put(MediaStore.Downloads.IS_PENDING, 1)
                        }
                        val uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv)
                            ?: throw java.io.IOException("Failed to create download entry")
                        contentResolver.openOutputStream(uri)?.use { out ->
                            input.copyTo(out)
                        } ?: throw java.io.IOException("Failed to open download stream")
                        cv.clear()
                        cv.put(MediaStore.Downloads.IS_PENDING, 0)
                        contentResolver.update(uri, cv, null, null)
                    } else {
                        val hasWrite = ContextCompat.checkSelfPermission(
                            this,
                            Manifest.permission.WRITE_EXTERNAL_STORAGE
                        ) == PackageManager.PERMISSION_GRANTED
                        val dir = if (hasWrite) {
                            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
                        } else {
                            getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS) ?: filesDir
                        }
                        if (!dir.exists()) dir.mkdirs()
                        val target = File(dir, filename)
                        FileOutputStream(target).use { out -> input.copyTo(out) }
                    }
                }
                runOnUiThread {
                    Toast.makeText(this, "Saved $filename to Downloads", Toast.LENGTH_SHORT).show()
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, "Download failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }.start()
    }

    private fun showStrictCaBlockedDialog(host: String) {
        AlertDialog.Builder(this)
            .setTitle("Strict CA Verification Blocked Connection")
            .setMessage(
                "Strict CA mode is enabled, and $host presented a local certificate that is not trusted by Android or a fetched CA.\n\n" +
                    "Switch to No-CA Mode to connect without installing a CA certificate, or open Connection Settings to fetch MiniLlama's optional CA."
            )
            .setPositiveButton("Use No-CA Mode") { _, _ ->
                prefs.edit().putBoolean(PREF_STRICT_CA, false).apply()
                webView.reload()
            }
            .setNeutralButton("Connection Settings") { _, _ ->
                promptServerSettings(cancelable = true)
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun updateCaStatusLabel(caLabel: TextView) {
        val cert = loadCustomCaCert()
        caLabel.text = if (cert != null) {
            "Saved CA: MiniLlama CA (${certFingerprint(cert)})"
        } else {
            "Saved CA: None (optional — not required unless Strict TLS is enabled)"
        }
    }

    private fun promptServerSettings(cancelable: Boolean) {
        lateinit var dialogRef: AlertDialog
        val txtPrimary = Color.rgb(236, 240, 248)
        val txtMuted = Color.rgb(156, 168, 190)

        val versionBadge = TextView(this).apply {
            text = "MiniLlama Android v${currentAppVersionName()} (build ${currentAppVersionCode()})"
            setTextColor(txtMuted)
            textSize = 12f
            setPadding(0, 0, 0, dp(12))
        }
        val qrBtn = styledPillButton("Scan Phone Link QR Code", primary = true).apply {
            setOnClickListener {
                dialogRef.dismiss()
                launchQrScanner()
            }
        }
        val checkUpdateBtn = styledPillButton("Check for APK Update", primary = false).apply {
            setOnClickListener {
                val base = prefs.getString(PREF_SERVER_URL, null)
                val targetOrigin = if (!base.isNullOrBlank()) originOf(base) else savedOriginOrDefault()
                checkForApkUpdate(targetOrigin, manualCheck = true)
            }
        }
        val input = EditText(this).apply {
            hint = "http://192.168.1.10:11434/?token=..."
            setText(prefs.getString(PREF_SERVER_URL, "http://192.168.1.10:11434/"))
            setTextColor(txtPrimary)
            setHintTextColor(txtMuted)
            textSize = 13.5f
            setPadding(dp(14), dp(12), dp(14), dp(12))
            background = GradientDrawable().apply {
                setColor(Color.rgb(14, 17, 25))
                cornerRadius = dp(12).toFloat()
                setStroke(dp(1), Color.argb(55, 255, 255, 255))
            }
        }
        val autoDlBox = CheckBox(this).apply {
            text = "Auto-download media & chats offline (hidden vault)"
            setTextColor(txtPrimary)
            buttonTintList = ColorStateList.valueOf(Color.rgb(110, 168, 254))
            textSize = 13f
            isChecked = isAutoDownloadEnabled()
        }
        val uiNote = TextView(this).apply {
            text = "Both the UI and APK auto-check for updates from your PC whenever connected."
            setTextColor(txtMuted)
            textSize = 12f
            setPadding(0, dp(2), 0, dp(10))
        }
        val strictBox = CheckBox(this).apply {
            text = "Require CA certificate (Strict TLS)"
            setTextColor(txtPrimary)
            buttonTintList = ColorStateList.valueOf(Color.rgb(110, 168, 254))
            textSize = 13f
            isChecked = isStrictCa()
        }
        val hintText = TextView(this).apply {
            text = "Off by default: connects over LAN HTTP or HTTPS without installing any CA."
            setTextColor(txtMuted)
            textSize = 12f
            setPadding(0, dp(2), 0, dp(8))
        }
        val caLabel = TextView(this).apply {
            setTextColor(txtMuted)
            textSize = 11.5f
            setPadding(0, 0, 0, dp(10))
        }
        updateCaStatusLabel(caLabel)

        val btnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.START
        }
        val fetchCaBtn = styledPillButton("Fetch CA (optional)", primary = false).apply {
            setOnClickListener {
                val base = input.text.toString().trim()
                val uri = Uri.parse(base)
                val scheme = uri.scheme
                val host = uri.host
                if ((scheme != "http" && scheme != "https") || host.isNullOrBlank()) {
                    Toast.makeText(this@MainActivity, "Enter a valid http:// or https:// server URL first", Toast.LENGTH_SHORT).show()
                    return@setOnClickListener
                }
                val portPart = if (uri.port != -1) ":${uri.port}" else ""
                val caUrl = "$scheme://$host$portPart/minillama/lan/ca.crt"
                isEnabled = false
                text = "Fetching CA..."
                Thread {
                    try {
                        val conn = (URL(caUrl).openConnection() as HttpURLConnection).apply {
                            connectTimeout = 8000
                            readTimeout = 8000
                            if (this is HttpsURLConnection) {
                                val (factory, verifier) = buildLocalSslSocketFactory(trustAnyLocal = true)
                                sslSocketFactory = factory
                                hostnameVerifier = verifier
                            }
                        }
                        val pem = conn.inputStream.bufferedReader().use { it.readText() }
                        val cf = CertificateFactory.getInstance("X.509")
                        val parsed = ByteArrayInputStream(pem.toByteArray(Charsets.UTF_8)).use {
                            cf.generateCertificate(it) as X509Certificate
                        }
                        prefs.edit().putString(PREF_CUSTOM_CA_PEM, pem).apply()
                        runOnUiThread {
                            isEnabled = true
                            text = "Fetch CA (optional)"
                            updateCaStatusLabel(caLabel)
                            Toast.makeText(
                                this@MainActivity,
                                "Saved CA (${certFingerprint(parsed)})",
                                Toast.LENGTH_SHORT
                            ).show()
                        }
                    } catch (e: Exception) {
                        runOnUiThread {
                            isEnabled = true
                            text = "Fetch CA (optional)"
                            Toast.makeText(
                                this@MainActivity,
                                "Could not fetch CA: ${e.message}",
                                Toast.LENGTH_LONG
                            ).show()
                        }
                    }
                }.start()
            }
        }
        val clearCaBtn = styledPillButton("Clear CA", primary = false).apply {
            setOnClickListener {
                prefs.edit().remove(PREF_CUSTOM_CA_PEM).apply()
                updateCaStatusLabel(caLabel)
                Toast.makeText(this@MainActivity, "Cleared saved CA certificate", Toast.LENGTH_SHORT).show()
            }
        }
        btnRow.addView(fetchCaBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            marginEnd = dp(8)
        })
        btnRow.addView(clearCaBtn)

        val topActions = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(qrBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            })
            addView(checkUpdateBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(14)
            })
        }

        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.rgb(19, 22, 31))
            setPadding(dp(22), dp(14), dp(22), dp(10))
            addView(versionBadge)
            addView(topActions)
            addView(input, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(12)
            })
            addView(autoDlBox)
            addView(uiNote)
            addView(strictBox)
            addView(hintText)
            addView(caLabel)
            addView(btnRow)
        }
        val scroll = ScrollView(this).apply {
            setBackgroundColor(Color.rgb(19, 22, 31))
            addView(box)
        }

        val builder = AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
            .setTitle("MiniLlama Connection")
            .setView(scroll)
            .setCancelable(cancelable)
            .setPositiveButton("Connect & Sync") { _, _ ->
                val url = input.text.toString().trim()
                if (url.startsWith("http://") || url.startsWith("https://")) {
                    prefs.edit()
                        .putString(PREF_SERVER_URL, url)
                        .putBoolean(PREF_STRICT_CA, strictBox.isChecked)
                        .putBoolean(PREF_AUTO_DOWNLOAD_MEDIA, autoDlBox.isChecked)
                        .apply()
                    bootstrapAndSync(url, isFirstSync = !vault.hasCachedUi())
                } else {
                    Toast.makeText(this, "Enter a valid http:// or https:// URL", Toast.LENGTH_SHORT).show()
                    promptServerSettings(cancelable)
                }
            }
        if (hasAnyOfflineUi()) {
            builder.setNeutralButton("Phone Mode") { _, _ ->
                loadStandaloneUi(savedOriginOrDefault(), showToast = false)
            }
        }
        if (cancelable) {
            builder.setNegativeButton("Cancel", null)
        }
        dialogRef = builder.create()
        dialogRef.show()
    }
}
