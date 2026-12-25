# MT6991 LiteRT AOT probe

From the repository root on Linux x86-64 with Python 3.12, create a fresh environment using public PyPI packages. The MediaTek package builds a wheel from its source distribution. No separate NeuroPilot installation is needed.

```sh
python3.12 -m venv build/mt6991-aot
py=build/mt6991-aot/bin/python
"$py" -m pip install -r tools/mt6991/requirements.txt
"$py" -m pip check
"$py" -I tools/mt6991/compile.py build/phone-artifacts/neuropilot/poco-neuron-projection.tflite build/mt6991-aot/projection.tflite
```

The input is a local Qwen projection fixture excluded from Git. Substitute an existing uncompiled TFLite graph if needed. Choose a fresh output path on each run.

The [four flags](https://jcwtw.github.io/private-intelligence/recipes/aot-flags/) were measured by the author on MT6989 with Gemma 4 E2B. This probe targets MT6991. LiteRT 2.4.0 opens external/neuro_pilot/v8_latest/host/lib/libneuron_adapter.so relative to the working directory. The script creates a temporary link to the public package's v8 libraries and checks for a referenced DISPATCH_OP before saving the result.

The local single fully connected operator became one dispatch operation. This checks host compilation only. The script preserves the input quantization and accepts individual TFLite graphs. Gemma calibration, A16W4 conversion, LiteRT-LM packaging and device benchmarking are separate steps.

## Gemma 4 12B IT text experiment

The source is [Google's checkpoint at revision 43c9d01](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d). Put its JSON files, chat template and model.safetensors in build/gemma-probe/checkpoint. The existing export environment uses Python 3.12, LiteRT Torch 0.10.0 and LiteRT-LM Builder 0.18.1. Keep the public compiler environment separate. Use fresh output directories. Allow about 100 GiB free before downloading the checkpoint. The temporary unquantized main graph alone occupies 45 GiB.

```sh
set -e
p=build/gemma-probe/ctx512
mkdir -p "$p"
test -e "$p/checkpoint" || ln -s ../checkpoint "$p/checkpoint"
export GEMMA_SHAPE=512x32
exporter=build/phone-artifacts/litert-qwen/venv/bin/python
py=build/gemma-probe/public312/bin/python
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
echo "5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d  $p/checkpoint/model.safetensors" | sha256sum -c -
"$exporter" tools/mt6991/export_gemma.py "$p/checkpoint" "$p/full" raw
# After successful export the *_intermediates/params.bin files are redundant.
"$exporter" tools/mt6991/reference_ranges.py "$p"
"$py" tools/mt6991/quantize_gemma.py "$p/full/model.tflite" "$p/full/ranges.json" "$p/full/a16w4.tflite"
"$py" -I tools/mt6991/compile.py "$p/full/a16w4.tflite" "$p/full/mt6991.tflite"
"$exporter" tools/mt6991/package_gemma.py "$p/checkpoint" "$p/full" "$p/full/mt6991.tflite" "$p/bundle"
```

The default graph uses 32-token prefill, 512 context and split KV cache. Set GEMMA_SHAPE=4096x128 for both export and packaging to reproduce the earlier graph in a separate directory. The Android probe targets the 512-token build. The checkpoint uses BF16. Conversion traces in FP16 and produces FP32 constant matrices. The reference script matches their sampled values and shapes to the original linear layers and records ranges from four short prompts plus four decode steps each. Ranges are shared by corresponding prefill and decode projections. This is a small calibration set for a compatibility test. The projection-only test uses synthetic inputs and does not supply the full model's calibration.

The graph rewrite replaces constant matrix products with quantize, fully connected and dequantize operations. It uses symmetric per-output-channel INT4 weights and INT16 activations. Attention between variable tensors, caches, auxiliary functions and the external embedding table remain outside the rewrite. A dispatch count alone cannot establish full delegation or generation quality.

### POCO runtime test

The earlier 4096-token run's 10,196,543,120-byte bundle (SHA-256 6d5eeb8b99981db017a40b344bf3a243e414039d03224530f7acd00722119b23) failed during Neuron deserialization. Its 879 dispatch operations reference a shared 2,965,424,868-byte Neuron container. The experimental prefix generator resolves the named buffers in that container and addresses each compiled network directly. It preserves the bytecode, the graph size and the original bundle. Use the prefix only with the exact input bundle that produced it.

```sh
"$py" tools/mt6991/direct_dispatch.py "$p/full/mt6991.tflite" "$p/bundle/model.litertlm" "$p/bundle/direct.prefix"
./gradlew -PenableLiteRtNpuProbe=true :litert-npu-probe:assembleDebug
adb install -r litert-npu-probe/build/outputs/apk/debug/litert-npu-probe-debug.apk
pkg=com.example.litertnpuprobe
dir=/sdcard/Android/data/$pkg/files
adb shell "mkdir -p $dir"
size=$(stat -c %s "$p/bundle/direct.prefix")
{ cat "$p/bundle/direct.prefix"; tail -c "+$((size+1))" "$p/bundle/model.litertlm"; } | adb shell -T "cat > $dir/gemma-4-12b-it-a16w4-mt6991-c512-p32-direct.litertlm"
adb shell am start -W -S -n "$pkg/.ProbeActivity"
adb logcat -s LiteRtNpuProbe
```

The probe uses LiteRT-LM Android 0.20.1 and the MediaTek dispatch runtime 2.4.0. In the 4096-token run, the runtime delegated 458 decode nodes and 421 prefill nodes. 153 decode and 188 prefill fully connected operations remain in the graph outside those dispatches. Token rates are valid only after generation completes.

### Device result on 24 December 2026

The POCO X8 Pro Max (MT6991, Neuron 8.2.26, 11,539,412 KiB reported RAM) accepted the per-partition references. Android terminated both runs during setup with exit reason 3 (LOW_MEMORY). The background run lasted about 96 seconds. The unlocked foreground retry (importance 100) started at 10:21:55 and exited at 10:22:18. Logs show delegate selection for both signatures. No prompt completed, so there is no measured generation rate or quality result. Local evidence is under build/gemma-probe in exit.log, fg-exit.log and fg.log.

The main quantized graph is 6,014,830,672 bytes. The compiled graph is 8,177,436,328 bytes. The bundle adds a separate floating-point embedding table and metadata. File sizes do not measure peak resident memory. A smaller prefill shape and cache would be a separate experiment requiring re-export and compilation.

## Qwen2.5-7B-Instruct A16W4 on MT6991

Use the compiler environment above and the LiteRT Torch export environment from the Gemma section. The Qwen export uses a 512-token cache and 32-token prefill. Calibration collects projection ranges from prompts run on the BF16 checkpoint. The compiler uses the MediaTek v8 SDK, L1 cache optimizations, turbo boost and the low-latency hint. The Qwen invocation disables the Gemma-specific optimization.

```sh
set -e
out=build/qwen25-7b
exporter=build/phone-artifacts/litert-qwen/venv/bin/python
compiler=build/mt6991-aot/bin/python
export HF_HUB_OFFLINE=1 GEMMA_SHAPE=512x32 OMP_NUM_THREADS=8
mkdir -p "$out/full"
test -e "$out/checkpoint" || ln -s ../phone-artifacts/neuropilot/qwen25-7b-a16w4/Qwen2.5-7B-Instruct "$out/checkpoint"
"$exporter" tools/mt6991/export_qwen.py "$out/checkpoint" "$out/full"
"$exporter" tools/mt6991/reference_qwen.py "$out"
"$compiler" tools/mt6991/quantize_gemma.py "$out/full/model.tflite" "$out/full/ranges.json" "$out/full/a16w4.tflite"
"$compiler" -I tools/mt6991/compile.py --qwen "$out/full/a16w4.tflite" "$out/full/mt6991.tflite"
"$exporter" tools/mt6991/package_gemma.py "$out/checkpoint" "$out/full" "$out/full/mt6991.tflite" "$out/bundle"
```

## Gemma 4 E4B IT text experiment

Use [Google's E4B checkpoint](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) under build/e4b/checkpoint. Include the JSON files and chat template. The commands below assume the export and compiler environments above, a fresh output directory and sufficient space for intermediates. Use a disk-backed working directory. Keep the memory cap on a 61 GiB host without swap.

```bash
set -e
p=$PWD/build/e4b
e=$PWD/build/phone-artifacts/litert-qwen/venv/bin/python
c=$PWD/build/mt6991-aot/bin/python
export GEMMA_SHAPE=512x32 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TMPDIR="$p"
echo "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503  $p/checkpoint/model.safetensors" | sha256sum -c -
systemd-run --user --scope -p MemoryMax=46G "$e" tools/mt6991/export_gemma.py "$p/checkpoint" "$p/full" raw
"$e" tools/mt6991/reference_ranges.py "$p"
"$c" tools/mt6991/quantize_gemma.py "$p/full/model.tflite" "$p/full/ranges.json" "$p/full/a16w4.tflite"
systemd-run --user --scope -p MemoryMax=46G "$c" -I tools/mt6991/compile.py "$p/full/a16w4.tflite" "$p/full/mt6991.tflite"
"$e" tools/mt6991/package_gemma.py "$p/checkpoint" "$p/full" "$p/full/mt6991.tflite" "$p/bundle"
"$c" tools/mt6991/direct_dispatch.py "$p/full/mt6991.tflite" "$p/bundle/model.litertlm" "$p/bundle/direct.prefix"
```

E4B has a separate per-layer embedding graph. Keep it alongside the regular embedder and auxiliary graph when packaging. A16W4 applies to calibrated constant projection matrices in the decoder. The two embedding tables remain in the exporter's original precision. The direct prefix replaces the same number of bytes at the start of the bundle as described for 12B. Host dispatch counts alone do not demonstrate on-device execution.

### E4B with quantized embeddings

See the [POCO results and limitations](../../README.md#gemma-4-e4b-on-the-poco-x8-pro-max). The commands below reuse the E4B variables and compiled decoder above. Run them from the repository root in Bash with fresh output directories. The embedding script checks sampled decode and prefill outputs against FP16 before packaging.

```bash
set -euo pipefail
mkdir "$p/emb48"
for table in embedder per_layer_embedder; do
    bits=4
    if [ "$table" = per_layer_embedder ]; then bits=8; fi
    "$c" tools/mt6991/quantize_embeddings.py "$p/full/$table.tflite" "$p/emb48/$table.tflite" "$bits"
done
ln -s ../full/tokenizer.json ../full/auxiliary.tflite "$p/emb48/"
"$e" tools/mt6991/package_gemma.py "$p/checkpoint" "$p/emb48" "$p/full/mt6991.tflite" "$p/bundle48"
"$c" tools/mt6991/direct_dispatch.py "$p/full/mt6991.tflite" "$p/bundle48/model.litertlm" "$p/bundle48/direct.prefix"
name=gemma-4-e4b-it-mt6991-c512-p32-emb4-8.litertlm
file="$p/bundle48/$name"
dd if="$p/bundle48/direct.prefix" of="$p/bundle48/model.litertlm" conv=notrunc bs=1M
mv "$p/bundle48/model.litertlm" "$file"
```

The prefix is specific to this bundle. Apply it once. The measured build was 5,961,962,052 bytes. Check that the probe's `MODEL_NAME` matches the filename and `maxOutputToken` is 8. Connect one authorized phone, unlock it and leave the probe in the foreground during generation.

```bash
./gradlew -PenableLiteRtNpuProbe=true :litert-npu-probe:assembleDebug
adb install -r litert-npu-probe/build/outputs/apk/debug/litert-npu-probe-debug.apk
pkg=com.example.litertnpuprobe
dir=/sdcard/Android/data/$pkg/files
adb shell "mkdir -p $dir"
adb shell -T "cat > $dir/$name.part" < "$file"
test "$(sha256sum "$file" | cut -d' ' -f1)" = "$(adb shell "sha256sum $dir/$name.part" | cut -d' ' -f1)"
adb shell "mv $dir/$name.part $dir/$name"
adb shell am start -W -S -n "$pkg/.ProbeActivity"
adb logcat --pid="$(adb shell pidof "$pkg")" -s LiteRtNpuProbe tflite litert native
```
