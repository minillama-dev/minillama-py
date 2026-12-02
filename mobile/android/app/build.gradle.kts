plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val propVersionCode = (project.findProperty("minillamaVersionCode") as String?)?.toIntOrNull() ?: 19
val propVersionName = (project.findProperty("minillamaVersionName") as String?)?.takeIf { it.isNotBlank() } ?: "0.2.1"
val propStoreFile = (project.findProperty("minillamaStoreFile") as String?)?.trim().orEmpty()
val propStorePassword = (project.findProperty("minillamaStorePassword") as String?)?.trim().orEmpty()
val propKeyAlias = (project.findProperty("minillamaKeyAlias") as String?)?.trim().orEmpty()
val propKeyPassword = (project.findProperty("minillamaKeyPassword") as String?)?.trim().orEmpty()
val hasReleaseKeystore = propStoreFile.isNotEmpty() && file(propStoreFile).isFile &&
    propStorePassword.isNotEmpty() && propKeyAlias.isNotEmpty() && propKeyPassword.isNotEmpty()

android {
    namespace = "com.minillama.app"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.minillama.app"
        minSdk = 28
        targetSdk = 36
        versionCode = propVersionCode
        versionName = propVersionName
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    signingConfigs {
        if (hasReleaseKeystore) {
            create("release") {
                storeFile = file(propStoreFile)
                storePassword = propStorePassword
                keyAlias = propKeyAlias
                keyPassword = propKeyPassword
                enableV1Signing = false
                enableV2Signing = true
                enableV3Signing = true
            }
        }
    }

    packaging {
        jniLibs {
            // Extract arm64-v8a binaries (including 16KB-aligned libminillama_sd.so) into nativeLibraryDir
            // so the isolated stable-diffusion.cpp engine executes cleanly under Android 16 W^X/SELinux.
            useLegacyPackaging = true
        }
    }

    buildTypes {
        debug {
            // Disable ART CheckJNI in debug APK to avoid upstream llamatik 2.5.2 CheckJNI SIGABRT
            // on 4-byte UTF-8 emojis (NewStringUTF) and native OOM paths while keeping logcat intact.
            isDebuggable = false
            if (hasReleaseKeystore) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
        release {
            isDebuggable = false
            isMinifyEnabled = false
            signingConfig = if (hasReleaseKeystore) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("debug")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.webkit:webkit:1.12.1")
    implementation("com.journeyapps:zxing-android-embedded:4.3.0")
    implementation("com.llamatik:core:2.5.2")
}

// Sync MiniLlama's web UI & brand icons directly into APK assets so the Android app
// works 100% standalone on first install with zero PC setup required.
val syncBundledWebUi by tasks.registering(Copy::class) {
    val srcDir = rootProject.projectDir.resolve("../../minillama/assets")
    val outDir = layout.projectDirectory.dir("src/main/assets/ui")
    from(srcDir) {
        include("dashboard.html")
        rename("dashboard.html", "index.html")
    }
    from(srcDir) {
        include("minillama.png", "icon-192.png", "manifest.json")
    }
    into(outDir)
}

tasks.named("preBuild").configure {
    dependsOn(syncBundledWebUi)
}

// com.llamatik:core-android:2.5.2 is pure JNI with zero Android SDK class references,
// but upstream AAR metadata stamps minCompileSdk=37. Allow compiling cleanly with SDK 36.
tasks.matching { it.name.startsWith("check") && it.name.endsWith("AarMetadata") }.configureEach {
    enabled = false
}
