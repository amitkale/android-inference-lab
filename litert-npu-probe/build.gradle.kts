plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.example.litertnpuprobe"
    compileSdk { version = release(37) }
    defaultConfig {
        applicationId = "com.example.litertnpuprobe"
        minSdk = 31
        targetSdk = 37
        ndk { abiFilters += "arm64-v8a" }
    }
    packaging {
        jniLibs {
            useLegacyPackaging = true
            // This probe loads an ahead-of-time compiled bundle.
            excludes += "**/libLiteRtCompilerPlugin_MediaTek.so"
        }
    }
}

kotlin {
    compilerOptions {
        // The published 0.18.1 AAR uses Kotlin 2.4 metadata.
        freeCompilerArgs.add("-Xskip-metadata-version-check")
    }
}

dependencies {
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.18.1")
    implementation("com.google.ai.edge.litert:litert-npu-runtime-mediatek:2.3.2")
}
