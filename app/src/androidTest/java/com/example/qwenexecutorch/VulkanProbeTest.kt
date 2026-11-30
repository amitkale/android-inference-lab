// Copyright (C) 2026, Amit Kale.

package com.example.qwenexecutorch

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import java.io.File

@RunWith(AndroidJUnit4::class)
class VulkanProbeTest {
    @Test
    fun prepareQwenWithNativeDebugger() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        assumeTrue(context.packageName.endsWith(".vulkanprobe"))
        assumeTrue(InstrumentationRegistry.getArguments().getString("nativeDebug") == "true")
        val artifact = File(context.noBackupFilesDir, "vulkan-qwen.pte")
        val gate = File(context.noBackupFilesDir, "prepare-vulkan-qwen")
        assertTrue("Provision the Vulkan Qwen PTE", artifact.isFile)
        Module.load(artifact.absolutePath, Module.LOAD_MODE_MMAP).use { module ->
            Log.i("VulkanProbe", "Ready for the native debugger. PID ${android.os.Process.myPid()}")
            val deadline = android.os.SystemClock.elapsedRealtime() + 180_000L
            while (!gate.isDirectory && android.os.SystemClock.elapsedRealtime() < deadline) {
                android.os.SystemClock.sleep(200)
            }
            assertTrue("Native debugger gate was not opened", gate.isDirectory)
            module.loadMethod("forward")
            Log.i("VulkanProbe", "Qwen forward method prepared successfully")
        }
    }

    @Test
    fun qwenGenerationUsesVulkanDelegate() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        assumeTrue(context.packageName.endsWith(".vulkanprobe"))
        val arguments = InstrumentationRegistry.getArguments()
        assumeTrue(arguments.getString("vulkanQwen") == "true")
        val modelFile = if (arguments.getString("vulkanEmbedding") == "true") {
            "vulkan-qwen-embedding.pte"
        } else {
            "vulkan-qwen.pte"
        }
        val artifact = File(context.noBackupFilesDir, modelFile)
        Log.i("VulkanProbe", "Testing ${artifact.name}")
        val tokenizerFile = File(context.noBackupFilesDir, "tokenizer.json")
        assertTrue("Provision the Vulkan Qwen PTE and tokenizer", artifact.isFile && tokenizerFile.isFile)

        val tokenizer = QwenTokenizer(tokenizerFile)
        assertArrayEquals(QwenTokenizer.DEFAULT_IDS, tokenizer.encodePrompt(QwenTokenizer.DEFAULT_PROMPT))

        val start = System.nanoTime()
        QwenModel(artifact).use { model ->
            val load = (System.nanoTime() - start) / 1e9
            val backends = model.backends
            assertTrue("VulkanBackend missing: $backends", "VulkanBackend" in backends)
            Log.i("VulkanProbe", "Qwen backends: $backends. Load: ${load}s")
            for (limit in listOf(4, 64)) {
                val generation = System.nanoTime()
                val input = tokenizer.encodePrompt(QwenTokenizer.DEFAULT_PROMPT)
                val ids = model.generate(input, limit) { false }
                val output = tokenizer.decode(ids)
                val elapsed = (System.nanoTime() - generation) / 1e9
                Log.i("VulkanProbe", "Qwen limit $limit: ${ids.size} tokens in ${elapsed}s. Output: $output")
                assertTrue("Qwen produced no visible text", output.isNotEmpty())
                assertTrue("Generated past the token limit", ids.size <= limit)
            }
        }
    }

    @Test
    fun benchmarkFullQwenGeneration() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val arguments = InstrumentationRegistry.getArguments()
        assumeTrue(arguments.getString("benchmarkQwen") == "true")
        val context = instrumentation.targetContext
        val vulkan = context.packageName.endsWith(".vulkanprobe")
        val directory = if (vulkan) context.noBackupFilesDir else File(context.noBackupFilesDir, "qwen")
        val modelFile = when {
            !vulkan -> "model.pte"
            arguments.getString("vulkanEmbedding") == "true" -> "vulkan-qwen-embedding.pte"
            else -> "vulkan-qwen.pte"
        }
        Log.i("QwenBenchmark", "Testing $modelFile")
        val tokenizer = QwenTokenizer(File(directory, "tokenizer.json"))
        assertArrayEquals(QwenTokenizer.DEFAULT_IDS, tokenizer.encodePrompt(QwenTokenizer.DEFAULT_PROMPT))

        val start = System.nanoTime()
        QwenModel(File(directory, modelFile)).use { model ->
            val loadSeconds = (System.nanoTime() - start) / 1e9
            val expectedBackend = if (vulkan) "VulkanBackend" else "XnnpackBackend"
            assertTrue("Expected $expectedBackend, found ${model.backends}", expectedBackend in model.backends)
            Log.i("QwenBenchmark", "Backends=${model.backends} load_seconds=$loadSeconds")
            var expectedIds: List<Int>? = null
            for ((run, limit) in listOf(4, 64, 64, 64).withIndex()) {
                val generationStart = System.nanoTime()
                val prompt = tokenizer.encodePrompt(QwenTokenizer.DEFAULT_PROMPT)
                val ids = model.generate(prompt, limit) { false }
                val output = tokenizer.decode(ids)
                val seconds = (System.nanoTime() - generationStart) / 1e9
                assertTrue("Unexpected generated length", ids.size == if (limit == 4) 4 else 60)
                if (limit == 64) {
                    expectedIds?.let { assertTrue("Generated token IDs changed between runs", it == ids) }
                    expectedIds = ids
                }
                Log.i("QwenBenchmark", "run=$run limit=$limit tokens=${ids.size} seconds=$seconds output=$output")
            }
        }
    }

    @Test
    fun delegatedFp32ReluMatchesExpectedValues() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        assumeTrue(context.packageName.endsWith(".vulkanprobe"))
        val artifact = File(context.noBackupFilesDir, "vulkan-relu.pte")
        assertTrue("Provision the Vulkan probe PTE before running this test", artifact.isFile)

        Module.load(artifact.absolutePath, Module.LOAD_MODE_MMAP).use { module ->
            module.loadMethod("forward")
            val backends = requireNotNull(module.getMethodMetadata("forward")).backends
            requireNotNull(backends)
            assertArrayEquals(arrayOf("VulkanBackend"), backends)
            val input = Tensor.fromBlob(floatArrayOf(-2f, 0.5f, 3f, -4f), longArrayOf(1, 4))
            val result = module.forward(EValue.from(input)).single().toTensor().dataAsFloatArray
            assertArrayEquals(floatArrayOf(0f, 0.5f, 3f, 0f), result, 0f)
            Log.i("VulkanProbe", "Backends: ${backends.joinToString()}. Output: ${result.contentToString()}")
        }
    }
}
