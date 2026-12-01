pluginManagement {
    repositories {
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        mavenCentral()
        gradlePluginPortal()
    }
}
plugins {
    id("org.gradle.toolchains.foojay-resolver-convention") version "1.0.0"
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
        ivy {
            name = "ExecuTorchAndroidReleases"
            url = uri("https://ossci-android.s3.amazonaws.com/executorch/release/")
            patternLayout { artifact("[revision]-xnnpack/[artifact].[ext]") }
            metadataSources { artifact() }
            content { includeModule("org.pytorch", "executorch") }
        }
    }
}

rootProject.name = "QwenExecuTorch"
include(":app")
if (providers.gradleProperty("enableLiteRtNpuProbe").orNull == "true") {
    include(":litert-npu-probe")
}
 