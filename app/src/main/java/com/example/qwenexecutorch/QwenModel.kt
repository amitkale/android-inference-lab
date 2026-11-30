// Copyright (C) 2026, Amit Kale.

package com.example.qwenexecutorch

import android.util.Log
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import java.io.File
import java.nio.FloatBuffer

/** Runs the Optimum export directly, using its (input_ids, cache_position) forward contract. */
internal class QwenModel(file: File) : AutoCloseable {
    private val module = withRuntimeDiagnostics("load") {
        val candidate = Module.load(file.absolutePath, Module.LOAD_MODE_MMAP)
        try {
            candidate.loadMethod("forward")
            candidate
        } catch (error: Throwable) {
            candidate.close()
            throw error
        }
    }

    val backends: List<String>
        get() = module.getMethodMetadata("forward").backends.toList()

    fun generate(prompt: LongArray, maxNewTokens: Int, isClosed: () -> Boolean): List<Int> =
        withRuntimeDiagnostics("execute forward") {
            val result = ArrayList<Int>(maxNewTokens)
            var next = predict(prompt, LongArray(prompt.size) { it.toLong() })
            while (!isClosed()) {
                result += next
                if (next == EOS_ID || result.size == maxNewTokens) break
                val position = prompt.size + result.size - 1
                next = predict(longArrayOf(next.toLong()), longArrayOf(position.toLong()))
            }
            result
        }

    private fun predict(ids: LongArray, positions: LongArray): Int {
        val count = ids.size.toLong()
        val output = module.forward(
            EValue.from(Tensor.fromBlob(ids, longArrayOf(1, count))),
            EValue.from(Tensor.fromBlob(positions, longArrayOf(count)))
        ).single().toTensor()
        val shape = output.shape()
        check(shape.contentEquals(longArrayOf(1, count, VOCAB_SIZE.toLong()))) {
            "Unexpected logits shape ${shape.contentToString()} for $count input tokens."
        }
        val logits = output.getRawDataBuffer() as FloatBuffer
        val start = (ids.size - 1) * VOCAB_SIZE
        var best = 0
        var bestValue = logits.get(start)
        for (id in 1 until VOCAB_SIZE) {
            val value = logits.get(start + id)
            if (value > bestValue) {
                best = id
                bestValue = value
            }
        }
        return best
    }

    override fun close() = module.close()

    private companion object {
        const val EOS_ID = 151645
        const val VOCAB_SIZE = 151936
        const val TAG = "QwenExperiment"

        inline fun <T> withRuntimeDiagnostics(operation: String, block: () -> T): T {
            try {
                return block()
            } catch (error: Exception) {
                val log = runCatching { Module.readLogBufferStatic().orEmpty().takeLast(12).joinToString("\n") }
                    .getOrDefault("")
                Log.e(TAG, "ExecuTorch native log:\n$log", error)
                val details = "${error.message.orEmpty()}\n$log"
                val diagnosis = when {
                    details.contains("allocat", ignoreCase = true) ||
                        details.contains("out of memory", ignoreCase = true) ->
                        "Native allocation failed. Free memory and retry the original float32 model."
                    details.contains("kernel", ignoreCase = true) ||
                        details.contains("operator", ignoreCase = true) ->
                        "A required operator or kernel failed. Verify the pinned XNNPACK runtime and original export."
                    else -> "Check the original export and ExecuTorch 1.6.0 compatibility."
                }
                throw IllegalStateException(
                    "ExecuTorch could not $operation. $diagnosis\n${error.message.orEmpty()}\n$log".trim(),
                    error
                )
            }
        }
    }
}
