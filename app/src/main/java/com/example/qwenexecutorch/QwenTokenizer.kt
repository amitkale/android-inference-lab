// Copyright (C) 2026, Amit Kale.

package com.example.qwenexecutorch

import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.text.Normalizer

/** Byte-level BPE for the saved Qwen2.5 tokenizer and the experiment's single-user template. */
internal class QwenTokenizer(file: File) {
    private val vocab = HashMap<String, Int>()
    private val pieces = HashMap<Int, String>()
    private val ranks = HashMap<Pair<Int, Int>, Merge>()
    private val added = HashMap<String, Int>()
    private val special = HashSet<Int>()
    private val addedPattern: Regex
    private val alphabet = CharArray(256)
    private val bytes = HashMap<Char, Int>()

    init {
        val json = JSONObject(file.readText())
        val model = json.getJSONObject("model")
        require(model.getString("type") == "BPE" &&
            json.getJSONObject("normalizer").getString("type") == "NFC"
        ) { "Expected the original Qwen2.5 byte-level BPE tokenizer." }
        val pre = json.getJSONObject("pre_tokenizer").getJSONArray("pretokenizers")
        require(pre.getJSONObject(0).getJSONObject("pattern").getString("Regex") == QWEN_PATTERN &&
            !pre.getJSONObject(1).getBoolean("add_prefix_space") &&
            !pre.getJSONObject(1).getBoolean("use_regex")
        ) { "Unexpected Qwen2.5 pre-tokenizer configuration." }

        val tokens = model.getJSONObject("vocab")
        for (piece in tokens.keys()) {
            val id = tokens.getInt(piece)
            vocab[piece] = id
            pieces[id] = piece
        }
        val merges = model.getJSONArray("merges")
        for (rank in 0 until merges.length()) {
            val pair = merges.getJSONArray(rank)
            val left = pair.getString(0)
            val right = pair.getString(1)
            ranks[vocab.getValue(left) to vocab.getValue(right)] =
                Merge(rank, vocab.getValue(left + right))
        }
        val extras = json.getJSONArray("added_tokens")
        for (index in 0 until extras.length()) {
            val token = extras.getJSONObject(index)
            require(!token.getBoolean("single_word") && !token.getBoolean("lstrip") &&
                !token.getBoolean("rstrip") && !token.getBoolean("normalized") &&
                token.getBoolean("special")
            ) { "Unexpected Qwen2.5 added token configuration." }
            val id = token.getInt("id")
            added[token.getString("content")] = id
            special += id
        }
        require(added["<|im_end|>"] == 151645 && added["<|endoftext|>"] == 151643)
        addedPattern = Regex(added.keys.sortedByDescending { it.length }.joinToString("|", transform = Regex::escape))

        var extra = 256
        for (byte in alphabet.indices) {
            val codePoint = when (byte) {
                in 33..126, in 161..172, in 174..255 -> byte
                else -> extra++
            }
            alphabet[byte] = codePoint.toChar()
            bytes[alphabet[byte]] = byte
        }
    }

    fun encodePrompt(prompt: String): LongArray {
        val formatted = "<|im_start|>system\n" +
            "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n" +
            "<|im_start|>user\n$prompt<|im_end|>\n<|im_start|>assistant\n"
        val ids = mutableListOf<Long>()
        var offset = 0
        for (match in addedPattern.findAll(formatted)) {
            encodeText(formatted.substring(offset, match.range.first), ids)
            ids += added.getValue(match.value).toLong()
            offset = match.range.last + 1
        }
        encodeText(formatted.substring(offset), ids)
        return ids.toLongArray()
    }

    fun decode(ids: List<Int>): String {
        val output = ByteArrayOutputStream()
        for (id in ids) {
            if (id in special) continue
            val piece = requireNotNull(pieces[id]) { "Model returned unknown tokenizer ID $id." }
            for (char in piece) output.write(bytes.getValue(char))
        }
        return output.toString(Charsets.UTF_8.name())
    }

    private fun encodeText(text: String, output: MutableList<Long>) {
        val normalized = Normalizer.normalize(text, Normalizer.Form.NFC)
        for (match in PRETOKENIZER.findAll(normalized)) {
            val tokens = match.value.toByteArray(Charsets.UTF_8)
                .map { vocab.getValue(alphabet[it.toInt() and 255].toString()) }
                .toMutableList()
            // Apply the highest-priority adjacent merge. The leftmost pair wins ties.
            while (tokens.size > 1) {
                var best: Merge? = null
                var position = 0
                for (index in 0 until tokens.lastIndex) {
                    val candidate = ranks[tokens[index] to tokens[index + 1]] ?: continue
                    if (candidate.rank < (best?.rank ?: Int.MAX_VALUE)) {
                        best = candidate
                        position = index
                    }
                }
                val merge = best ?: break
                tokens[position] = merge.id
                tokens.removeAt(position + 1)
            }
            output.addAll(tokens.map(Int::toLong))
            require(output.size <= CONTEXT_LENGTH) { "Formatted prompt exceeds $CONTEXT_LENGTH tokens." }
        }
    }

    private data class Merge(val rank: Int, val id: Int)

    companion object {
        private const val QWEN_PATTERN =
            """(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
        // Spell out Unicode White_Space so the expression also matches on the host JVM.
        private const val WHITE_SPACE = """\p{Z}\x{0009}-\x{000D}\x{0085}"""
        private val PRETOKENIZER = Regex(
            QWEN_PATTERN.replace("""[^\s""", "[^$WHITE_SPACE")
                .replace("""\s""", "[$WHITE_SPACE]")
                .replace("""\S""", "[^$WHITE_SPACE]")
        )
        const val CONTEXT_LENGTH = 256
        const val DEFAULT_PROMPT = "Explain ELSS in two short sentences."
        val DEFAULT_IDS = longArrayOf(
            151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817,
            13, 1446, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198,
            840, 20772, 17258, 1220, 304, 1378, 2805, 22870, 13, 151645, 198, 151644, 77091, 198
        )
    }
}
