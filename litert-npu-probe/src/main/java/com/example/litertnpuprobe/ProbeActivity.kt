// Copyright (C) 2026, Amit Kale.
// SPDX-License-Identifier: Apache-2.0

package com.example.litertnpuprobe

import android.app.Activity
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.widget.TextView
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import java.io.File
import kotlin.concurrent.thread

class ProbeActivity : Activity() {
    private lateinit var status: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        status = TextView(this).apply {
            setPadding(32, 96, 32, 32)
            text = "Starting LiteRT NPU probe…"
        }
        setContentView(status)
        if (savedInstanceState != null) return

        status.keepScreenOn = true
        val modelDir = getExternalFilesDir(null) ?: filesDir
        thread(name = "litert-npu-probe") {
            try {
                runProbe(File(modelDir, MODEL_NAME))
            } catch (error: Exception) {
                Log.e(TAG, "NPU probe failed", error)
                runOnUiThread { status.text = error.message }
            } catch (error: LinkageError) {
                Log.e(TAG, "Native runtime could not be loaded", error)
                runOnUiThread { status.text = error.message }
            } finally {
                runOnUiThread { status.keepScreenOn = false }
            }
        }
    }

    @OptIn(ExperimentalApi::class)
    private fun runProbe(model: File) {
        check(model.isFile) { "Model missing at ${model.absolutePath}" }
        val libraryDir = applicationInfo.nativeLibraryDir
        val libraries = File(libraryDir).list().orEmpty()
        Log.i(TAG, "model=${model.name} bytes=${model.length()} backend=NPU libraries=${libraries.sorted()}")
        check(libraries.any { it.startsWith("libLiteRtDispatch_MediaTek") }) {
            "MediaTek dispatch library missing from $libraryDir"
        }
        ExperimentalFlags.enableBenchmark = true
        val options = EngineConfig(
            modelPath = model.absolutePath,
            backend = Backend.NPU(nativeLibraryDir = libraryDir),
            cacheDir = cacheDir.absolutePath,
            maxNumTokens = 256,
        )
        Engine(options).use { engine ->
            val initStart = SystemClock.elapsedRealtime()
            engine.initialize()
            Log.i(TAG, "Initialized in ${SystemClock.elapsedRealtime() - initStart} ms")
            engine.createConversation().use { conversation ->
                val start = SystemClock.elapsedRealtime()
                val output = conversation.sendMessage(PROMPT, maxOutputToken = 8)
                val elapsed = SystemClock.elapsedRealtime() - start
                val summary = buildString {
                    appendLine("Generation wall time: $elapsed ms")
                    runCatching { conversation.getBenchmarkInfo() }.onSuccess { stats ->
                        appendLine("First token: ${stats.timeToFirstTokenInSecond} s")
                        appendLine("Prefill: ${stats.lastPrefillTokenCount} tokens at ${stats.lastPrefillTokensPerSecond} tok/s")
                        appendLine("Decode: ${stats.lastDecodeTokenCount} tokens at ${stats.lastDecodeTokensPerSecond} tok/s")
                    }.onFailure { Log.w(TAG, "Token metrics unavailable", it) }
                    append(output)
                }
                Log.i(TAG, summary)
                runOnUiThread { status.text = summary }
            }
        }
    }

    private companion object {
        const val TAG = "LiteRtNpuProbe"
        const val MODEL_NAME = "gemma-4-e4b-it-mt6991-c512-p32-emb4-8.litertlm"
        const val PROMPT = "Explain ELSS in two short sentences."
    }
}
