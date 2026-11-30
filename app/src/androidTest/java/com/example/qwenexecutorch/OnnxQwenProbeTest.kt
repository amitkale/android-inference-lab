// Copyright (C) 2026, Amit Kale.

package com.example.qwenexecutorch

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.EnumSet

@RunWith(AndroidJUnit4::class)
class OnnxQwenProbeTest {
    @Test
    fun runQwen() {
        val args = InstrumentationRegistry.getArguments()
        val mode = args.getString("onnxMode")
        assumeTrue(mode in setOf("cpu", "nnapi", "strict"))
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val directory = File(context.noBackupFilesDir, "onnx-qwen")
        val model = File(directory, "model.onnx")
        val tokenizerFile = File(directory, "tokenizer.json")
        assertTrue("Provision model.onnx, external weights if any, and tokenizer.json",
            model.isFile && tokenizerFile.isFile)
        val tokenizer = QwenTokenizer(tokenizerFile)
        val prompt = tokenizer.encodePrompt(QwenTokenizer.DEFAULT_PROMPT)
        assertArrayEquals(QwenTokenizer.DEFAULT_IDS, prompt)
        val limit = args.getString("onnxTokens", "4").toInt()
        require(limit in 1..(256 - prompt.size))

        val env = OrtEnvironment.getEnvironment()
        Log.i(TAG, "mode=$mode available=${OrtEnvironment.getAvailableProviders()}")
        OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(4)
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
            options.setSessionLogLevel(ai.onnxruntime.OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE)
            if (mode != "cpu") {
                options.addNnapi(EnumSet.of(NNAPIFlags.CPU_DISABLED))
            }
            if (mode == "strict") options.addConfigEntry("session.disable_cpu_ep_fallback", "1")
            if (mode == "nnapi") options.enableProfiling(File(context.cacheDir, "qwen-nnapi").path)
            val start = System.nanoTime()
            val session = try {
                env.createSession(model.path, options)
            } catch (error: OrtException) {
                Log.e(TAG, "mode=$mode session initialization failed", error)
                throw error
            }
            session.use {
                Log.i(TAG, "mode=$mode load_seconds=${secondsSince(start)}")
                val generation = System.nanoTime()
                val ids = generate(env, session, prompt, limit)
                val output = tokenizer.decode(ids)
                Log.i(TAG, "mode=$mode tokens=${ids.size} generation_seconds=${secondsSince(generation)} output=$output")
                assertTrue("The default prompt produced no visible text", output.isNotEmpty())
                if (mode == "nnapi") {
                    val path = session.endProfiling()
                    val events = JSONArray(File(path).readText())
                    val counts = sortedMapOf<String, Int>()
                    for (index in 0 until events.length()) {
                        val event = events.getJSONObject(index)
                        if (event.optString("cat") != "Node") continue
                        val provider = event.optJSONObject("args")?.optString("provider").orEmpty()
                        if (provider.isNotEmpty()) counts[provider] = (counts[provider] ?: 0) + 1
                    }
                    Log.i(TAG, "mode=$mode profile=$path executed_kernel_events=$counts")
                }
            }
        }
    }

    private fun generate(
        env: OrtEnvironment,
        session: OrtSession,
        prompt: LongArray,
        limit: Int
    ): List<Int> {
        val result = ArrayList<Int>(limit)
        val cacheNames = session.inputNames.filter { it.startsWith("past_key_values.") }
        check(cacheNames.size == 48) { "Expected 24 Qwen key/value pairs, found ${cacheNames.size}" }
        var cached: OrtSession.Result? = null
        var offset = 0
        var ids = prompt
        try {
            while (result.size < limit) {
                val owned = mutableListOf<OnnxTensor>()
                val inputs = mutableMapOf<String, OnnxTensor>()
                fun addIds(name: String, values: LongArray) {
                    if (name !in session.inputNames) return
                    val shape = if (name == "cache_position") longArrayOf(values.size.toLong())
                        else longArrayOf(1, values.size.toLong())
                    val tensor = OnnxTensor.createTensor(env, LongBuffer.wrap(values), shape)
                    owned.add(tensor)
                    inputs[name] = tensor
                }
                val next = try {
                    addIds("input_ids", ids)
                    addIds("attention_mask", LongArray(offset + ids.size) { 1 })
                    val positions = LongArray(ids.size) { (offset + it).toLong() }
                    addIds("position_ids", positions)
                    addIds("cache_position", positions)
                    for (name in cacheNames) {
                        val past = cached
                        inputs[name] = if (past == null) {
                            OnnxTensor.createTensor(env, FloatBuffer.allocate(0), longArrayOf(1, 2, 0, 64))
                                .also(owned::add)
                        } else {
                            past.get(name.replace("past_key_values.", "present.")).orElseThrow() as OnnxTensor
                        }
                    }
                    session.run(inputs)
                } finally {
                    owned.forEach { it.close() }
                }
                cached?.close()
                cached = next
                val logits = (next.get("logits").orElseThrow() as OnnxTensor).floatBuffer
                val start = (ids.size - 1) * VOCAB_SIZE
                var token = 0
                for (candidate in 1 until VOCAB_SIZE) {
                    if (logits.get(start + candidate) > logits.get(start + token)) token = candidate
                }
                result.add(token)
                if (token == EOS_ID) break
                offset += ids.size
                ids = longArrayOf(token.toLong())
            }
        } finally {
            cached?.close()
        }
        return result
    }

    private fun secondsSince(start: Long) = (System.nanoTime() - start) / 1e9

    private companion object {
        const val TAG = "OnnxQwen"
        const val VOCAB_SIZE = 151936
        const val EOS_ID = 151645
    }
}
