// Copyright (C) 2026, Amit Kale.

package com.example.qwenexecutorch

import android.app.Application
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.lifecycle.AndroidViewModel
import com.example.qwenexecutorch.ui.theme.QwenExecuTorchTheme
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private val experiment by viewModels<ExperimentViewModel>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            QwenExecuTorchTheme {
                val state by experiment.state.collectAsState()
                var prompt by rememberSaveable { mutableStateOf(QwenTokenizer.DEFAULT_PROMPT) }
                var limit by rememberSaveable { mutableStateOf("64") }
                Scaffold { insets ->
                    Column(
                        modifier = Modifier.fillMaxSize().padding(insets).imePadding()
                            .verticalScroll(rememberScrollState()).padding(20.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Text("Qwen on device", style = MaterialTheme.typography.headlineSmall)
                        Text("Qwen2.5-0.5B-Instruct · XNNPACK CPU · float32 · 256-token context")
                        OutlinedTextField(
                            value = prompt,
                            onValueChange = { prompt = it },
                            label = { Text("Prompt") },
                            modifier = Modifier.fillMaxWidth(),
                            minLines = 2,
                            enabled = !state.busy
                        )
                        OutlinedTextField(
                            value = limit,
                            onValueChange = { limit = it },
                            label = { Text("Maximum new tokens") },
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                            modifier = Modifier.fillMaxWidth(),
                            singleLine = true,
                            enabled = !state.busy
                        )
                        Button(onClick = experiment::load, enabled = !state.busy && !state.loaded) {
                            Text("Load Model")
                        }
                        Button(
                            onClick = { experiment.generate(prompt, limit) },
                            enabled = state.loaded && !state.busy
                        ) { Text("Generate") }
                        TextButton(
                            onClick = experiment::checkTokenizer,
                            enabled = !state.busy
                        ) { Text("Check default prompt token IDs") }
                        if (state.busy) LinearProgressIndicator(Modifier.fillMaxWidth())
                        SelectionContainer {
                            Text(state.status, color = if (state.error) MaterialTheme.colorScheme.error
                                else MaterialTheme.colorScheme.onSurface)
                        }
                        state.loadSeconds?.let { Text("Model load: ${seconds(it)}") }
                        state.generationSeconds?.let { Text("Generation wall time: ${seconds(it)}") }
                        state.answer?.let {
                            Text("Generated text", style = MaterialTheme.typography.titleMedium)
                            SelectionContainer { Text(it.ifEmpty { "(No visible text)" }) }
                        }
                    }
                }
            }
        }
    }
}

private fun seconds(value: Double): String = String.format(Locale.ROOT, "%.3f s", value)

internal data class ExperimentState(
    val busy: Boolean = false,
    val loaded: Boolean = false,
    val status: String = "Provision the experiment files over ADB, then tap Load Model.",
    val error: Boolean = false,
    val loadSeconds: Double? = null,
    val generationSeconds: Double? = null,
    val answer: String? = null
)

internal class ExperimentViewModel(application: Application) : AndroidViewModel(application) {
    private val mutableState = MutableStateFlow(ExperimentState())
    val state = mutableState.asStateFlow()
    private val executor = Executors.newSingleThreadExecutor()
    private val directory = File(application.noBackupFilesDir, "qwen")
    private var tokenizer: QwenTokenizer? = null
    private var model: QwenModel? = null
    @Volatile private var closed = false

    fun checkTokenizer() = submit("Checking tokenizer…") { prior ->
        val ids = tokenizer().encodePrompt(QwenTokenizer.DEFAULT_PROMPT)
        check(ids.contentEquals(QwenTokenizer.DEFAULT_IDS)) {
            "Tokenizer differs from Python. Android IDs: ${ids.joinToString()}"
        }
        val result = "Matched Python's ${ids.size} prompt IDs: ${ids.joinToString()}"
        Log.i(TAG, result)
        prior.copy(status = result)
    }

    fun load() = submit("Loading model…") { prior ->
        val artifact = artifact("model.pte")
        require(artifact.length() == 2_521_036_672L) {
            "Expected the original 2,521,036,672-byte model.pte. Check the source and transfer."
        }
        tokenizer()
        val start = System.nanoTime()
        model = QwenModel(artifact)
        val elapsed = (System.nanoTime() - start) / 1e9
        Log.i(TAG, "Model loaded in ${seconds(elapsed)}")
        prior.copy(loaded = true, loadSeconds = elapsed, status = "Model loaded.")
    }

    fun generate(prompt: String, limit: String) {
        submit("Generating…", clearAnswer = true) { prior ->
            val newTokens = limit.trim().toIntOrNull()
            require(newTokens != null && newTokens in 1..QwenTokenizer.CONTEXT_LENGTH) {
                "Enter a maximum new-token count between 1 and 256."
            }
            val start = System.nanoTime()
            val tokenizer = tokenizer()
            val input = tokenizer.encodePrompt(prompt)
            require(input.size + newTokens <= QwenTokenizer.CONTEXT_LENGTH) {
                "Formatted prompt has ${input.size} tokens. With $newTokens new tokens, " +
                    "the request exceeds the 256-token context. Shorten either."
            }
            val tokens = checkNotNull(model).generate(input, newTokens) { closed }
            val decoded = tokenizer.decode(tokens)
            val elapsed = (System.nanoTime() - start) / 1e9
            val result = "${input.size} prompt tokens · ${tokens.size} generated tokens"
            Log.i(TAG, "$result in ${seconds(elapsed)}")
            prior.copy(answer = decoded, generationSeconds = elapsed, status = result)
        }
    }

    private fun tokenizer(): QwenTokenizer =
        tokenizer ?: QwenTokenizer(artifact("tokenizer.json")).also { tokenizer = it }

    private fun artifact(name: String): File = File(directory, name).also {
        require(it.isFile && it.canRead() && it.length() > 0L) {
            "Missing $name. Transfer it to no_backup/qwen using the README commands."
        }
    }

    private fun submit(
        status: String,
        clearAnswer: Boolean = false,
        operation: (ExperimentState) -> ExperimentState
    ) {
        val state = mutableState.value
        if (state.busy || closed) return
        val prior = state.copy(error = false).let {
            if (clearAnswer) it.copy(answer = null, generationSeconds = null) else it
        }
        mutableState.value = prior.copy(busy = true, status = status)
        executor.execute {
            val result = try {
                operation(prior)
            } catch (error: OutOfMemoryError) {
                failed(prior, "Insufficient memory for the float32 experiment.", error)
            } catch (error: LinkageError) {
                failed(prior, "ExecuTorch 1.6.0 native runtime could not start. Check the phone ABI.", error)
            } catch (error: Exception) {
                failed(prior, error.message ?: "Experiment failed. See Logcat.", error)
            }
            if (!closed) mutableState.value = result.copy(busy = false)
        }
    }

    private fun failed(prior: ExperimentState, message: String, error: Throwable): ExperimentState {
        Log.e(TAG, message, error)
        return prior.copy(status = message, error = true)
    }

    override fun onCleared() {
        closed = true
        executor.execute {
            model?.close()
            model = null
            tokenizer = null
        }
        executor.shutdown()
        super.onCleared()
    }

    private companion object {
        const val TAG = "QwenExperiment"
    }
}
