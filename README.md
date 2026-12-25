# Qwen2.5 on Android with ExecuTorch

This app uses Qwen/Qwen2.5-0.5B-Instruct on the CPU with XNNPACK, float32 weights, custom SDPA and KV-cache operators, and a 256-token context. The default prompt is “Explain ELSS in two short sentences.” The default output limit is 64 tokens.

## Build and provision

These setup instructions assume an x86-64 Linux development machine. Use Android Studio with Android SDK 37 installed. For terminal builds, set `JAVA_HOME` to the JDK configured in Android Studio and `ANDROID_HOME` to your Android SDK directory. Enable USB debugging and authorize the development computer on the phone. The commands below target one USB-connected device.

```sh
export PATH="$ANDROID_HOME/platform-tools:$PATH"
./gradlew :app:assembleDebug
adb devices -l
adb -d install -r app/build/outputs/apk/debug/app-debug.apk
```

Download the pinned Qwen checkpoint and tokenizer using the instructions below. Export the checkpoint with Optimum ExecuTorch using the `xnnpack` recipe, FP32, a 256-token context, `use_custom_sdpa=True`, and `use_custom_kv_cache=True`. Place the resulting `model.pte` and the original `tokenizer.json` in `build/phone-artifacts/qwen-xnnpack`, or adjust `artifacts` in the command below. See the [Optimum export guide](https://huggingface.co/docs/optimum-executorch/guides/export). Stream them into private app storage with the debug build’s `run-as` access. Close the app before replacing files and allow at least 2.54 GB of free storage, plus room for any previous copy during replacement.

```sh
set -euo pipefail
artifacts=build/phone-artifacts/qwen-xnnpack
app=com.example.qwenexecutorch
adb -d shell am force-stop "$app"
adb -d shell run-as "$app" mkdir -p no_backup/qwen
for file in tokenizer.json model.pte; do
    dd if="$artifacts/$file" bs=1M status=none |
        adb -d shell -T run-as "$app" dd of="no_backup/qwen/$file.part" bs=1M
    local_size=$(stat -c %s "$artifacts/$file")
    remote_size=$(adb -d shell run-as "$app" stat -c %s "no_backup/qwen/$file.part")
    test "$local_size" = "$remote_size"
    adb -d shell run-as "$app" mv "no_backup/qwen/$file.part" "no_backup/qwen/$file"
done
adb -d shell am start -n "$app/.MainActivity"
```

`model.pte` is 2,521,036,672 bytes and `tokenizer.json` is 11,421,884 bytes. The Android app reads the saved tokenizer vocabulary and merges and implements the no-tools, one-user branch of the saved template. Both inference inputs are local and inference can run offline.

## Compatibility

- The installed reference environment uses ExecuTorch 1.6.0, Torch 2.15.0+cu132, Transformers 5.0.0rc1, tokenizers 0.22.2, and Optimum ExecuTorch 0.2.0.dev0. The Optimum checkout was installed from the main-branch ZIP with SHA-256 `39184870d04c8326c37ed1027c4e932e3066752a54361ec32754bc4311a06784`. These are the observed environment versions.
- The Android build uses the official **ExecuTorch 1.6.0 XNNPACK AAR** from the release bucket, with SoLoader 0.10.5 and fbjni 0.7.0 as specified for direct AAR integration. Maven Central did not publish the matching 1.6.0 Android artifact when checked. The downloaded AAR matched the published SHA-256 `e7b396227f0911938d4e6e3a6d1fbb1a4c2cffb243faf7a513d7d3f9c96a1cc7`. [ExecuTorch Android integration](https://docs.pytorch.org/executorch/stable/using-executorch-android.html) · [Pinned XNNPACK AAR](https://ossci-android.s3.amazonaws.com/executorch/release/1.6.0-xnnpack/executorch.aar)
- The saved PTE exposes `forward(input_ids, cache_position)`. On the host, the input tensor bounds were `int64[1,255]` and `int64[255]` and the output bound was `float32[1,255,151936]`. Android uses the generic `Module` API and mirrors the Optimum tensor loop with parallel prefill, single-token decode, greedy argmax and EOS ID 151645. Tokenization and decoding use the supplied Hugging Face JSON, including NFC, Qwen's pre-tokenization, byte-level BPE, and special-token handling. [Optimum export guide](https://huggingface.co/docs/optimum-executorch/guides/export) · [Optimum runtime source](https://github.com/huggingface/optimum-executorch/blob/main/optimum/executorch/modeling.py)

## Run and troubleshoot

1. Tap **Check default prompt token IDs**. It compares Android's token IDs against the 38 IDs produced by the Python tokenizer with `apply_chat_template(..., tokenize=False, add_generation_prompt=True)` followed by `encode`.
2. Tap **Load Model**. The model-load timer covers the mmap and preparation of `forward`. Tokenizer initialization is outside this timer.
3. Set **Maximum new tokens** to `4` and tap **Generate** for a smoke run. Set it back to `64` and generate again for the default run. The generation timer includes tokenization, model execution, and decoding, and generation may end before the limit at EOS.

For a missing file, rerun provisioning and check both sizes with `adb -d shell run-as com.example.qwenexecutorch stat -c %s no_backup/qwen/model.pte no_backup/qwen/tokenizer.json`. For an operator, backend, or JNI error, use `adb -d logcat -d -s QwenExperiment AndroidRuntime` and confirm the original PTE and pinned AAR. For a native allocation failure or process termination, check available RAM and the exit reason with `adb -d shell dumpsys activity exit-info com.example.qwenexecutorch`. The memory-mapped file size is only part of the RAM demand because XNNPACK also allocates working memory and packed weights.

## Verified results

The debug APK built successfully, installed over USB, and ran on a Motorola razr 50 with Android 16 (API 36) and ABI `arm64-v8a`. ADB reported 7,596,288 KiB total RAM, around 3,174,260 KiB free including reclaimable cache after loading, and 105 GB free on `/data` before transfer. After generation, the app used about 2.17 GiB PSS in a single `dumpsys meminfo` snapshot. That is a point-in-time measurement.

Both transferred artifacts matched the host SHA-256 hashes. The PTE references `llama::custom_sdpa` and `llama::update_cache`. Both names are present in the downloaded ARM64 runtime, and the successful phone runs exercised the existing export. The APK declared no Internet permission. The app matched all 38 Python prompt IDs and loaded the original model in **4.351 s**.

| Run | Requested new tokens | Generated tokens | Generation wall time |
| --- | ---: | ---: | ---: |
| Android smoke test | 4 | 4 | 1.765 s |
| Android default, repeated after smoke test | 64 | 60, stopped at EOS | 11.151 s |
| Python host reference | 64 | 60, stopped at EOS | 28.69 s |

The four-token output was `ELSS stands for`. The default output matched the Python host run exactly:

> ELSS stands for "Elusive, Long, Short, and Slow." It is a term used in the context of the Chinese language, particularly in the field of artificial intelligence, to describe a situation where a task or problem is extremely difficult to solve, but it is not impossible to achieve.

The experiment reproduces the model's erroneous answer. The Python script reported 0.00 s for its model-load call, which leaves deferred native preparation in its generation time. The Android timer explicitly includes forward-method preparation. The existing export ran as-is after the ADB transfer. The debug app and both verified artifacts are installed on the phone.

## Vulkan GPU smoke test

The Qwen measurements above are **CPU-only XNNPACK**. The Vulkan probe uses a separate debug application ID (`com.example.qwenexecutorch.vulkanprobe`) and a dedicated test model.

On 21 November 2026, ADB reported a Mali-G615 MC2 device with Vulkan 1.3.247. A float32 ReLU graph executed successfully with ExecuTorch 1.6.0 Vulkan. The serialized forward method contained one `VulkanBackend` delegate and zero portable operators. On the phone, the runtime reported `VulkanBackend` and returned the exact expected values `[0.0, 0.5, 3.0, 0.0]` from `[-2.0, 0.5, 3.0, -4.0]`. This verifies GPU execution for the probe graph. [ExecuTorch Vulkan backend](https://docs.pytorch.org/executorch/stable/backends/vulkan/vulkan-overview.html)

Reproduce the probe from the project root with the Android toolchain and a Python environment containing PyTorch and ExecuTorch 1.6.0.

```sh
mkdir -p build/phone-artifacts/vulkan-probe
probe_aar="$PWD/build/phone-artifacts/vulkan-probe/executorch-1.6.0.aar"
curl -fsSL https://ossci-android.s3.amazonaws.com/executorch/release/1.6.0-vulkan/executorch.aar -o "$probe_aar"
sha256sum "$probe_aar"
# Expected: c2c15d39d6f33f01444671c1bfcec55b2c88b1f93de0c11f11b46ffece610d9f

CUDA_VISIBLE_DEVICES= python -c '
import torch
from pathlib import Path
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
inputs = (torch.tensor([[-2.0, 0.5, 3.0, -4.0]]),)
graph = torch.export.export(torch.nn.ReLU(), inputs)
program = to_edge_transform_and_lower(graph, partitioner=[VulkanPartitioner()]).to_executorch()
plan = program.executorch_program.execution_plan[0]
assert [delegate.id for delegate in plan.delegates] == ["VulkanBackend"] and not plan.operators
Path("build/phone-artifacts/vulkan-probe/vulkan-relu.pte").write_bytes(program.buffer)
'
./gradlew -PvulkanProbeAar="$probe_aar" :app:assembleDebug :app:assembleDebugAndroidTest
adb -d install -r app/build/outputs/apk/debug/app-debug.apk
adb -d install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
app=com.example.qwenexecutorch.vulkanprobe
adb -d shell run-as "$app" mkdir -p no_backup
dd if=build/phone-artifacts/vulkan-probe/vulkan-relu.pte status=none |
    adb -d shell -T run-as "$app" dd of=no_backup/vulkan-relu.pte
adb -d shell am instrument -w -r -e class com.example.qwenexecutorch.VulkanProbeTest "$app.test/androidx.test.runner.AndroidJUnitRunner"
adb -d logcat -d -s VulkanProbe
```

ExecuTorch selects delegates when it lowers a model. The original XNNPACK Qwen artifact therefore requires a fresh export to exercise Vulkan. For Qwen, check which forward operators remain outside Vulkan before claiming full GPU coverage. The Android generation loop still uses the CPU for tokenization, greedy token selection, and scheduling.

### Full Qwen export attempt

The earlier memory-limited export stopped during PTE writing. The subsequent laptop export completed and produced a 2,521,050,628-byte float32 PTE. Its serialized forward plan contains one `VulkanBackend` delegate and one portable operator, `aten::embedding.out`. This is a mixed GPU/CPU graph.

The completed PTE and original tokenizer were transferred to the Vulkan probe app and verified against their host SHA-256 hashes. On the razr 50, the original tokenizer matched all 38 reference prompt IDs, then ExecuTorch 1.6.0 aborted during `Module.loadMethod("forward")` on two runs. Android recorded a native `SIGABRT` with message `ptr` in fbjni's C++ exception translation. Both runs stopped before generation. The delegated ReLU control passed between the two Qwen attempts.

A native LLDB breakpoint on the razr 50 caught the same PTE's original `vkcompute::vkapi::Error` before fbjni translated it. The exception came from `sdpa_impl` at [ExecuTorch 1.6.0 SDPA.cpp:698](https://github.com/pytorch/executorch/blob/4776f71b6f0daa5dfc7d758d5836fc1cc0d40154/backends/vulkan/runtime/graph/ops/impl/SDPA.cpp#L698). Vulkan requires the attention scale argument to be absent (`None`), but this export supplied an explicit scale. The failed check explains the repeatable model-preparation abort. The tested artifact retained its original precision and contents.

For a native debugger session, run the instrumentation method `VulkanProbeTest#prepareQwenWithNativeDebugger` with `-e nativeDebug true`. It opens the PTE and waits up to three minutes. Attach a debugger before creating the `no_backup/prepare-vulkan-qwen` directory inside the probe app with `adb shell run-as com.example.qwenexecutorch.vulkanprobe mkdir no_backup/prepare-vulkan-qwen`. The gate releases forward preparation. Remove the empty gate directory with `rmdir` before a repeat session.

After building and installing the Vulkan debug and instrumentation APKs as above, provision the completed artifact and run the targeted Qwen test.

```sh
qwen_pte=build/phone-artifacts/vulkan-mixed/model.pte
tokenizer=build/phone-artifacts/qwen-hf/tokenizer.json
app=com.example.qwenexecutorch.vulkanprobe
adb -d shell run-as "$app" mkdir -p no_backup
dd if="$tokenizer" bs=1M status=none |
    adb -d shell -T run-as "$app" dd of=no_backup/tokenizer.json bs=1M
dd if="$qwen_pte" bs=1M status=none |
    adb -d shell -T run-as "$app" dd of=no_backup/vulkan-qwen.pte bs=1M
sha256sum "$tokenizer" "$qwen_pte"
adb -d shell run-as "$app" sha256sum no_backup/tokenizer.json no_backup/vulkan-qwen.pte
adb -d shell am instrument -w -r -e vulkanQwen true \
    -e class 'com.example.qwenexecutorch.VulkanProbeTest#qwenGenerationUsesVulkanDelegate' \
    "$app.test/androidx.test.runner.AndroidJUnitRunner"
adb -d logcat -d -b crash
```

Check the instrumentation result text. A crashed target may still leave the `adb shell am instrument` command with exit status zero.

### Mainline Vulkan result

On 21 November 2026, an ARM64 Release native runtime from ExecuTorch commit `c1ab845be19a341330ad3f0ae2883ba6655db168` passed the ReLU control and the Qwen instrumentation test on the Motorola razr 50. This commit handles explicit attention scale. The Vulkan PTE retained SHA-256 `70a2003812d5ae79de97b011f431a936877951a8561424b07a5ca8d11004fe84`, and all 38 prompt IDs matched the CPU reference. The runtime reported `VulkanBackend`, with the input embedding still running as a portable CPU operator. [Mainline attention change](https://github.com/pytorch/executorch/blob/c1ab845be19a341330ad3f0ae2883ba6655db168/backends/vulkan/runtime/graph/ops/impl/SDPA.cpp#L777-L790)

| Measurement | Mainline Vulkan + CPU | XNNPACK CPU baseline |
| --- | ---: | ---: |
| Model load and forward preparation | 8.926 s | 4.351 s |
| Four-token generation | 2.798 s | 1.765 s |
| Default generation, 60 tokens through EOS | 14.247 s | 11.151 s |

The four-token result was `ELSS stands for`, and the default output matched the CPU baseline above. These are single-run wall times. The mainline test used instrumentation and the CPU baseline used the app UI.

The locally built AAR is at `.gradle/executorch-main-build/aar/executorch.aar` with SHA-256 `f542bc3e3f563b67467815fd8e91a499662d287562427df245d16001ac603843`. To repeat the build, check out the pinned commit with recursive submodules and run the upstream Android build script with `ANDROID_ABIS=arm64-v8a EXECUTORCH_BUILD_VULKAN=ON EXECUTORCH_CMAKE_BUILD_TYPE=Release`. This build used NDK r28c, Android SDK Platform 34, Temurin 17, CMake 3.31.10, and shaderc 2026.1. To repeat the phone validation, use this AAR as `-PvulkanProbeAar` in the probe commands above. [Upstream Android build guide](https://github.com/pytorch/executorch/blob/c1ab845be19a341330ad3f0ae2883ba6655db168/docs/source/using-executorch-android.md#building-from-source)

### Embedding delegated to Vulkan

The raised-limit float32 export is 1,976,517,124 bytes, about 519 MiB smaller than the mixed Vulkan/CPU PTE. SHA-256 is `e95b101e5cf5d627635c23f59a0402ae44602e4134c9eac461ced396f6d6a097`. Its forward plan contains one `VulkanBackend` delegate and zero portable operators. Tokenization and greedy token selection still execute on the CPU outside the forward graph.

Both tests passed on the razr 50 with the same mainline AAR. All 38 prompt IDs and both 60-token outputs matched the CPU reference. The default request took 15.423 s on the first run and 12.914 s on the second run. The second run loaded in 8.876 s and generated the four-token output `ELSS stands for` in 2.543 s. These default times bracket the 14.247 s mixed run and both exceed the single 11.151 s XNNPACK baseline. The measurements leave the effect of moving embedding to Vulkan inconclusive.

Provision the artifact as `no_backup/vulkan-qwen-embedding.pte` in the same probe app and add `-e vulkanEmbedding true` to the Qwen instrumentation command. The original mixed PTE is selected when this argument is omitted.

## MediaTek FP16 projection test

The Motorola razr 50 reports platform `MT6878`. Its public NNAPI exposes `mtk-mdla_shim` and `mtk-neuron_shim`, both version 7.2.4 and both reported as accelerators. The native probe compiled a single fully connected operator for one selected MediaTek device at a time. FP16 inputs, weights, bias, and outputs were used. The Android CPU reference device was excluded from compilation.

The fixture came from Qwen2.5-0.5B-Instruct snapshot `7ae557604adf67be50417f59c2c2f167def9a775`. It contains the first attention layer's 896 × 896 query projection and bias, with the normalized embedding for token 840 as input. Both selected devices produced all 896 outputs with zero absolute error against the FP16-rounded host reference.

Full Qwen generation through ExecuTorch NeuroPilot remains blocked. The MediaTek preprocessing code in both v1.6.0 and the checked mainline source accepts `mt6989`, `mt6991`, and `mt6993`; this phone reports `mt6878`. A compatible vendor compiler and Android runtime kit are also needed. [ExecuTorch MediaTek backend](https://docs.pytorch.org/executorch/stable/backends-mediatek.html)

## Motorola Edge 70 Pro full Qwen benchmark

On 26 November 2026, the Edge 70 Pro (`mt6899`, Android 16, `arm64-v8a`, Mali-G720 MC8) ran the original FP32 XNNPACK model and both FP32 Vulkan exports. The Vulkan exports were regenerated on the desktop from Qwen snapshot `7ae557604adf67be50417f59c2c2f167def9a775`. Both matched the earlier razr 50 SHA-256 hashes. XNNPACK used ExecuTorch 1.6.0. Vulkan used the mainline AAR pinned above.

The same instrumentation test validated all 38 prompt IDs, timed model load and forward preparation, ran a four-token warm-up, then timed three generations with a 64-token limit. Each complete generation stopped at EOS after 60 tokens and reproduced the baseline text.

| Backend | Load and preparation | Four-token warm-up | Default runs | Median |
| --- | ---: | ---: | --- | ---: |
| XNNPACK CPU | 1.944 s | 1.306 s | 5.898, 5.683, 5.737 s | 5.737 s |
| Vulkan with CPU embedding | 6.440 s | 1.813 s | 7.353, 7.176, 7.128 s | 7.176 s |
| Vulkan with delegated embedding | 8.632 s | 1.191 s | 6.593, 6.532, 6.699 s | 6.593 s |

The fully delegated Vulkan forward graph reduced median generation time by about 8% relative to the mixed graph. XNNPACK had the shortest median generation time and the shortest load time. Tokenization and greedy token selection still ran on the CPU for both Vulkan exports. Full Qwen inference on the NPU had no measurement because the stock NeuroPilot exporter rejects `mt6899`.

After provisioning the relevant artifact, target `VulkanProbeTest#benchmarkFullQwenGeneration` with `-e benchmarkQwen true`. Use the baseline package for XNNPACK or the probe package for Vulkan. Add `-e vulkanEmbedding true` to select the fully delegated Vulkan artifact. The benchmark logs timings under `QwenBenchmark`.

## Edge 70 Pro ONNX Runtime NNAPI probe

Qwen2.5-0.5B-Instruct snapshot `7ae557604adf67be50417f59c2c2f167def9a775` was exported with Optimum ONNX 0.1.0 and Transformers 4.57.6 as an FP32 opset 18 decoder with past key/value inputs. The ONNX checker accepted the graph and external data. The artifacts are `build/phone-artifacts/qwen-onnx/model.onnx` (1,125,455 bytes) and `model.onnx_data` (1,976,131,200 bytes). The Android test uses ONNX Runtime 1.32.0.

On the Edge 70 Pro (`mt6899`), the strict session failed to initialize because ONNX Runtime assigned nodes to its CPU provider while fallback was disabled. Allowing CPU fallback returned the expected four-token response in 1.562 s after 9.002 s of session setup. Profiling recorded 11,792 CPU kernel events and zero NNAPI kernel events. The CPU-only control returned the same four tokens in 1.128 s after 5.115 s of setup. These are diagnostic single runs, and profiling was enabled for the fallback run. The tested export provided no NPU execution through ONNX Runtime. ONNX Runtime also reported zero eligible NNAPI partitions and zero of 2,948 graph nodes supported. The separate 64-token CPU request loaded in 4.746 s and generated the same baseline response in 7.690 s, stopping at EOS after 60 tokens.

Build and install the baseline app and instrumentation APKs. Stream `model.onnx`, `model.onnx_data`, and the original Qwen `tokenizer.json` into `no_backup/onnx-qwen/` using the same `run-as` transfer pattern as above. Keep the weights filename alongside the graph. Run `OnnxQwenProbeTest` with `-e onnxMode strict`, `-e onnxMode nnapi`, or `-e onnxMode cpu`. Set `-e onnxTokens 64` for the full default request. The test logs timings and provider counts under `OnnxQwen`.

## POCO X8 Pro Max source-only setup

Use a POCO X8 Pro Max with Android 16 and USB debugging enabled. In HyperOS, enable **Install via USB** for Android Studio deployments. Confirm the target before compiling for NeuroPilot.

```sh
adb devices -l
adb shell getprop ro.board.platform  # Expected: mt6991
adb shell getprop ro.product.cpu.abi # Expected: arm64-v8a
```

### Download the original Qwen checkpoint

Use the Hugging Face CLI to fetch the exact checkpoint and tokenizer used for the POCO experiment. Keep these in a local artifact directory such as `build/phone-artifacts/qwen-hf`.

```sh
hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --local-dir build/phone-artifacts/qwen-hf
```

Use these weights for local CPU, Vulkan, and NeuroPilot exports. Keep the tokenizer from the same revision. The Hugging Face checkpoint itself cannot be loaded by the current Android runners. Each backend needs its own export.

### Obtain the MediaTek SDK

Download **NeuroPilot Express SDK 8.0.8, build 20250925** from the [official MediaTek portal](https://neuropilot.mediatek.com/resources/public/npexpress/en/docs/npexpress). Follow MediaTek’s account and access instructions if prompted. Extract your copy under `build/phone-artifacts/neuropilot/sdk`. The kit used for the benchmark contained:

- Linux x86-64 `mtk_neuron` 8.2.23 and `mtk_converter` 8.13.0+public Python wheels.
- The SDK's `api/NeuronAdapter.h` header.
- Android arm64 `libneuronusdk_adapter.mtk.so` and `libneuron_buffer_allocator.so`.

Install both wheels in a dedicated **Python 3.10** environment. The converter wheel is tagged `cp310`. The working exporter also used PyTorch 2.14.1+cpu, ExecuTorch 1.5.1, and Transformers 4.57.6. On Linux, the SDK's weight-sharing step needed `libc++.so.1` and its matching C++ ABI library available to the compiler process. The Android build used NDK r28c. Keep the SDK archive, headers, libraries, model weights, and compiled artifacts under local ignored directories.

### Reproduce the NeuroPilot export and runner

Check out upstream ExecuTorch at `c1ab845be19a341330ad3f0ae2883ba6655db168` with its recursive submodules and apply [the local exporter and runner patch](patches/executorch-mt6991-qwen.patch) from that checkout using `git apply` with the path to the patch in this project. Follow the [upstream MediaTek build guide](https://github.com/pytorch/executorch/blob/c1ab845be19a341330ad3f0ae2883ba6655db168/backends/mediatek/README.md) to build the backend and example runner. Use the SDK header from your own download.

Use the example's Qwen2.5-0.5B-Instruct configuration and the downloaded checkpoint and tokenizer. Preserve the example's `config.json` in the directory passed to the exporter. From `examples/mediatek`, run:

```sh
python model_export_scripts/qwen.py \
  models/llm_models/weights/Qwen2.5-0.5B-Instruct/config.json \
  -p FP16 --num_chunks 4 -shapes 38t256c 1t256c --platform DX4
```

In this patch, `FP16` selects the unquantized export and Neuron’s relaxed FP32 compiler mode. The runner's tensors use FP32, and the accelerator's internal arithmetic precision was unverified. The export produces four target-specific `.pte` chunks and an FP32 embedding table. Follow the [upstream deployment guide](https://github.com/pytorch/executorch/blob/c1ab845be19a341330ad3f0ae2883ba6655db168/examples/mediatek/README.md) to stage them alongside the tokenizer and your Android runtime libraries with ADB.

The verified POCO run used the standalone MediaTek runner. Gradle integration for launching NeuroPilot from the Android app and clean-clone validation remain pending.

### A16W8 compile and generation check

On 14 December 2026, the DX4 (`mt6991`) export compiled with `-p A16W8` (INT16 activations and INT8 weights), four chunks, and shapes `38t256c` and `1t256c`. The exporter used dummy calibration. The four `.pte` chunks totaled 513 MiB and used a separate 519 MiB FP32 embedding table. SHA-256 checks matched the host files on the POCO.

The standalone NeuroPilot runner loaded the model and generated 64 tokens for “Explain ELSS in two short sentences.” Model setup took 2.407 s, generation took 3.625 s wall time, and 64 decode calls took 2.996 s. The response was incoherent and repetitive and reached the output cap. This single run establishes compile and on-device generation feasibility. Output quality with representative calibration remains untested.

### A16W4 compile and generation check

On 14 December 2026, `-p A16W4` compiled for DX4 (`mt6991`) with INT16 activations, 4-bit weights, dummy calibration, four chunks, and shapes `38t256c` and `1t256c`. The four `.pte` chunks totaled 279 MiB, 46% smaller than the 513 MiB A16W8 chunks. The run reused the separate 519 MiB FP32 embedding table. SHA-256 checks matched the host copies for all four chunks and the embedding table.

On the POCO X8 Pro Max, the standalone NeuroPilot runner processed the same 38-token ELSS prompt and exited successfully after reaching the 64-token output cap. Setup took 1.683 s and generation took 2.211 s wall time, including 1.765 s for 64 decode calls. The response was incoherent and repetitive. These are single-run timings, and output quality with representative calibration remains untested.

The A16W8 rerun reproduced all 64 generated token IDs from its first run. The FP32 XNNPACK baseline generated readable text but misdefined ELSS. The incoherent A16W8 and A16W4 outputs raise a separate concern about whether the quantized export preserves the model’s behavior. Both exports used dummy calibration, so the observations do not isolate a compiler defect from calibration or runtime behavior.

The Qwen2.5-0.5B-Instruct FP32 XNNPACK and unquantized NeuroPilot exports both compiled and generated readable text on their tested phones. The FP32 Android output matched the Python reference across all 60 generated tokens. On the POCO, the NeuroPilot `-p FP16` control reproduced “ELSS stands for ‘End-to-End Security Service’.” on 14 December 2026 and stopped at EOS after 13 tokens. The rerun took 2.026 s for setup and 1.657 s for generation. Both outputs misdefined ELSS. The `FP16` label selects unquantized lowering with Neuron’s relaxed FP32 compilation and FP32 runner tensors. The accelerator’s internal precision remains unverified.

### Qwen2.5-3B-Instruct decode benchmark

On 20 December 2026, the POCO X8 Pro Max (`mt6991`) ran the nine-chunk ExecuTorch NeuroPilot `FP16` export. The runner measured **1.65 tokens/s** during decode (40 calls including EOS in 24.293555 s). Generation took 30.872561 s including prefill, excluding 18.177372 s of model setup. This single run used a 38-token prompt and a 256-token cache. The nine PTEs totaled 6,175,308,544 bytes plus a separate 1,244,659,712-byte FP32 embedding table. The export mode does not verify internal arithmetic precision. The local log is at `build/phone-artifacts/neuropilot/qwen25-3b-fp16/poco-run.log`.

**INT4 estimate only.** Scaling the rounded rate by four gives 6.6 tokens/s if packed weight reads account for all decode time, effective bandwidth stays constant, and unpacking adds no cost. If weight reads account for 80% of decode time and the rest stays fixed, the same model predicts about 4.1 tokens/s. Neither assumption has been measured. A comparable 3B run needs both a timing check and a generation quality check.

### NeuroPilot quantization results

On 14 December 2026, the POCO X8 Pro Max (`mt6991`) ran the Qwen2.5-0.5B unquantized control and three INT16-activation variants. The unquantized control generated readable text and misdefined ELSS. The quantized variants produced incoherent output with dummy calibration.

| Model and mode | DX4 export | POCO result |
| --- | --- | --- |
| Qwen2.5-0.5B A16W16, A16W8, A16W4 | All four chunks compiled in each mode | Incoherent output at the 64-token cap. A16W8 reproduced its exact token sequence on rerun. |
| Qwen2.5-0.5B A8W8, A8W4 | Three of four chunks compiled in each mode | The Neuron compiler service exited while lowering the final chunk. Neither build reached generation. |
| Qwen2.5-7B A16W4 | All seven chunks compiled after splitting the vocabulary projection and upgrading the host to 64 GB RAM | Generated 64 incoherent tokens in 42.312 s with dummy calibration. |
| Qwen3-1.7B A16W8, published 2K build | Used the publisher’s four calibrated MT6991 chunks | Got Paris right amid repeated characters and gave a malformed, incorrect ELSS answer. Both runs reached the 64-token cap. |

The results distinguish successful deployment from output quality. A16W16 also degraded, so 4-bit weights alone cannot account for the incoherence. The tests leave activation quantization, compiler lowering, and runtime handling as possible causes.

The Qwen CPU and Vulkan controls used unquantized FP32 graphs. The MediaTek exporter's `FP16` label selects relaxed FP32 lowering with FP32 runner tensors. The public NeuroPilot path exposes INT4 weights with integer activations, and we haven’t verified a native MT6991 path that combines INT4 weights with FP16 or BF16 activations. LiteRT and ExecuTorch have separate compressed-weight paths for mobile CPU or GPU execution. See the [detailed phone experiment notes](Fintech_AI_Pipeline_Lab_Phone_Experiments.md). [ExecuTorch MediaTek precision modes](https://docs.pytorch.org/executorch/stable/android-mediatek.html#quantizer-api) · [LiteRT quantizer recipes](https://github.com/google-ai-edge/LiteRT/blob/main/litert_quantizer/README.md)

## POCO LiteRT-LM experiment

The first candidate is the LiteRT Community artifact [Gemma3-1B-IT_q4_ekv1280_mt6991.litertlm](https://huggingface.co/litert-community/Gemma3-1B-IT/blob/main/Gemma3-1B-IT_q4_ekv1280_mt6991.litertlm). The filename identifies the Q4 variant, 1280-token KV-cache configuration, and MT6991 target. The model repository requires accepting the Gemma terms before downloading through Hugging Face. The exact file revision and checksum are pending download.

ADB verified `mt6991` on the POCO and confirmed Google AI Edge Gallery 1.0.23 (52) with its arm64 `mediatek_runtime_v8` split installed. The [Gallery 1.0.23 source](https://github.com/google-ai-edge/gallery/blob/1.0.23/Android/src/gradle/libs.versions.toml) pins LiteRT-LM Android 0.18.1. The Gallery path uses its packaged runtime.

Open **AI Edge Gallery → AI Chat** and choose the Gemma 3 1B NPU card for the device. Download the model if prompted, then tap **Run**. Record the selected artifact and its revision where available, app version, initialization result, and the runtime logs that identify MediaTek dispatch or fallback. If generation succeeds, record setup time, time to first token, decode rate, output tokens, and the output for a fixed prompt. A CPU or GPU run should use the same prompt and comparable model settings. Gemma deployment results should be kept separate from the Qwen performance comparison.

On 1 December 2026, the POCO reached the AI Chat screen with the standard Gemma3-1B-IT model selected. LiteRT reported that the NPU accelerator could not be registered (`kLiteRtStatusErrorNotFound`) for that session. The logs showed the `LITERT_CL` OpenCL GPU delegate taking all 1,330 nodes in the decode subgraph. This verifies GPU initialization for the selected model. The NPU card was absent from the POCO’s Gallery catalog. Gallery also supports importing a `.litertlm` from a Hugging Face file link or a local file. The gated MT6991 artifact still needs to be downloaded and tested. If the imported model only offers CPU or GPU, use an explicit NPU runner to test the artifact. HyperOS rejected ADB touch injection with an `INJECT_EVENTS` permission error, so model selection and prompt submission require a touch on the phone.

Prompt Lab GPU control. The visible selection was `Gemma3-1B-IT`. After NPU registration reported `kLiteRtStatusErrorNotFound`, initialization logs showed `LITERT_CL` taking all 1,330 decode nodes and all 1,373 nodes in each logged prefill graph. The prompt `Explain ELSS in two short sentences` generated a response defining ELSS as “Extended Legal Services.” No timings or token counts were visible. The active artifact and dispatch logs did not establish a successful MT6991 NPU run.

Prompt Lab NPU run. After choosing the downloaded `Gemma3-1B-IT NPU` entry in **Prompt Lab**, it initialized and answered the same prompt on the POCO. LiteRT logged MediaTek dispatch tensor bindings and identified the backend as `LiteRT NPU Compiled Model` in both prefill and decode. It did not expose profile summaries for that backend. Setup time, time to first token, decode rate, and output token count were not captured. The NPU response defined ELSS as “Extended Length Sales,” while the GPU response defined it as “Extended Legal Services.” Both answers were incorrect for the intended financial meaning. The artifact revision and checksum were not captured from Gallery, so this verifies NPU deployment rather than a matched speed comparison.

### Custom Qwen export for the POCO NPU

The [experimental LiteRT Torch export](https://github.com/google-ai-edge/litert-torch/blob/main/litert_torch/generative/export_hf/experimental/npu_export/litert_lm_npu_export.ipynb) starts from the pinned Hugging Face checkpoint above. LiteRT generated its own prefill/decode graphs with a 128-token prefill signature, a 256-token cache, and a separate embedding graph.

The Linux host used Python 3.12, CPU PyTorch 2.14.1, LiteRT Torch 0.10.0, LiteRT 2.3.0, TensorFlow CPU 2.22.0, LiteRT-LM Builder 0.18.1, and the MediaTek compiler wheel `ai-edge-litert-sdk-mediatek==2.4.1`. Builder 0.20.0 dropped the `TfLiteModelType` API expected by this exporter. Use separate input and output bundles for compilation. The combined export/compile command passes the same path as both input and output, and the compiler's overwrite step deletes its input.

The `dynamic_wi8_afp32` recipe produced a 647,363,232-byte bundle. The host plugin accepted `mt6991` and loaded Neuron 8.2.30. It rejected multiple `FULLY_CONNECTED` layers during prefill/decode compilation with `Bias should be floating point type`. A second export with `--model_dtype=float32 --quantization_recipe=none` compiled successfully using the same plugin and target. The raw bundle was 2,525,067,936 bytes and the compiled `qwen2.5-0.5b-mt6991.litertlm` was 2,226,649,760 bytes (SHA-256 `1f3099ae83b1f080a60fdd7a12278b1407fa1fb45c03e6f15e1a30b732b0190a`). The export settings describe the source graph. The compiler's internal arithmetic precision and on-device delegation coverage require separate verification.

To reproduce from the project root after preparing the pinned checkpoint and Python environment, export the raw bundle first, then invoke the compiler with a separate destination.

```sh
checkpoint=build/phone-artifacts/qwen-hf
out=build/phone-artifacts/litert-qwen/float-output
litert-torch export_hf "$checkpoint" "$out" \
  --split_cache=True --externalize_embedder=True \
  --prefill_lengths=128 --cache_length=256 \
  --model_dtype=float32 --quantization_recipe=none
python -c 'from litert_torch.generative.export_hf.experimental.litert_lm_npu_compiler.litert_lm_npu_compiler import compile_litertlm; import sys; compile_litertlm(input_litertlm=sys.argv[1], output_litertlm=sys.argv[2], backend="mediatek", soc_model="mt6991", model_name="qwen2")' "$out/model.litertlm" "$out/qwen2.5-0.5b-mt6991.litertlm"
```

On 1 December 2026, the compiled Qwen bundle was imported into Gallery 1.0.23 and selected in Prompt Lab on the POCO. During initialization, LiteRT logged `kLiteRtStatusErrorNotFound` for NPU accelerator registration. The executor then stopped with `FAILED_PRECONDITION: Input positions not found`. The logs show CPU and GPU accelerator registration for that session. Initialization failed before generation, so there are no Qwen dispatch or timing measurements.

The raw and compiled prefill/decode graphs expose the same `prefill_128` and `decode` inputs. Both take `pos_emb_cos` and `pos_emb_sin` from the auxiliary graph, whose RoPE signatures accept `input_pos`. The compiled graph adds `DISPATCH_OP`. LiteRT-LM 0.18.1's general executor looks for `positions` or `input_pos` in the main graph, which explains the observed error. Gallery 1.0.23 selects its NPU backend explicitly from the model's active accelerator setting. The failed run had no MediaTek dispatch, and the release logs did not report the requested accelerator. A second import with NPU selected and CPU disabled reproduced both errors in a new Gallery process at 13:52:55. The session registered CPU and GPU accelerators and showed no MediaTek dispatch. Gallery's effective backend request remains unverified. An independent runner that explicitly requests `Backend.NPU` and supplies the MediaTek dispatch libraries would isolate Gallery's backend selection.

### Standalone NPU probe

The following Qwen commands describe an earlier probe configuration. The [current E4B experiment](#gemma-4-e4b-on-the-poco-x8-pro-max) uses a different model filename, runtime and output limit.

Build the optional app with `./gradlew -PenableLiteRtNpuProbe=true :litert-npu-probe:assembleDebug`. It uses LiteRT-LM Android 0.18.1 to match Gallery and pins the MediaTek runtime AAR to 2.3.2. The module skips Kotlin metadata validation because the published AAR uses Kotlin 2.4 metadata and the project compiler is Kotlin 2.2.

Install the debug APK with ADB and launch it once to create its external files directory. Copy the compiled bundle into that directory and relaunch the probe.

```sh
adb install -r litert-npu-probe/build/outputs/apk/debug/litert-npu-probe-debug.apk
adb shell am start -W -n com.example.litertnpuprobe/.ProbeActivity
adb push build/phone-artifacts/litert-qwen/float-output/qwen2.5-0.5b-mt6991.litertlm \
  /sdcard/Android/data/com.example.litertnpuprobe/files/
adb shell am force-stop com.example.litertnpuprobe
adb shell am start -W -n com.example.litertnpuprobe/.ProbeActivity
adb logcat -d -s LiteRtNpuProbe litert native tflite
```

The probe explicitly requests `Backend.NPU`, passes the extracted native-library directory, and runs the default prompt with a 64-token output limit if initialization succeeds. The debug APK built successfully. The first install on the POCO returned `INSTALL_FAILED_USER_RESTRICTED`. A retry installed and launched the APK successfully. The probe opened the 2,226,649,760-byte compiled Qwen bundle and registered the MediaTek NPU accelerator. Both `prefill_128` and `decode` initialized their dispatch delegates, and the version check accepted Neuron 8.2.30 bytecode with the phone's Neuron 8.2.26 runtime. Engine initialization then crashed with a null-pointer `SIGSEGV` in the phone's `libneuronusdk_adapter.mtk.so`. The stack passes through `NeuronCompilation_getSupportedOperations` and `LiteRtCompilerPluginPartition`. No tokens or timings were recorded.

For the precompiled bundle, the probe now packages the MediaTek dispatch library and excludes the MediaTek compiler plugin. The rebuilt APK initialized the same bundle on the POCO in 3,702 ms with dispatch delegates for both prefill and decode. The vendor crash did not recur. The first generation request then failed at the Qwen chat template, where LiteRT-LM’s template engine reported a string-plus-sequence type error at line 23. Generation performance remains unmeasured.

### Qwen text template compatibility

The [adapted template](litert-npu-probe/qwen2.5-text-chat-template.jinja) accepts strings and LiteRT-LM text blocks. With the default prompt, the original template given a string and the adapted template given a text block produced byte-identical rendered prompts and the same 38 token IDs in the pinned Hugging Face tokenizer.

With the export virtual environment active and LiteRT-LM Builder 0.18.1 installed, repack only the chat template metadata from the project root.

```sh
out=build/phone-artifacts/litert-qwen/float-output
litert-lm-builder unpack --input "$out/qwen2.5-0.5b-mt6991.litertlm" --output "$out/unpacked"
python -c 'from litert_lm_builder import LitertLmFileBuilder; import sys; LitertLmFileBuilder.from_toml_file(sys.argv[1], jinja_prompt_template_path=sys.argv[2]).build(open(sys.argv[3], "wb"))' \
  "$out/unpacked/model.toml" litert-npu-probe/qwen2.5-text-chat-template.jinja \
  "$out/qwen2.5-0.5b-mt6991-chat.litertlm"
adb push "$out/qwen2.5-0.5b-mt6991-chat.litertlm" \
  /sdcard/Android/data/com.example.litertnpuprobe/files/qwen2.5-0.5b-mt6991.litertlm
```

On the POCO, the repacked bundle initialized in 2,510 ms and generated a response in 1,850 ms wall time with a 64-token output cap. The logs show MediaTek dispatch for the main prefill and decode graphs and CPU XNNPACK delegation in the RoPE, mask, and embedding graphs. The response incorrectly expanded ELSS as “Elusive, Long, Short, and Slow.” The synchronous probe did not measure time to first token or output token count, so the run provides no decode-rate measurement.

## Gemma 4 E4B on the POCO X8 Pro Max

On 25 December 2026, the optional [LiteRT-LM probe](litert-npu-probe/src/main/java/com/example/litertnpuprobe/ProbeActivity.kt) completed an eight-token request on the MediaTek MT6991. **The response was incoherent and decode averaged 0.071 tokens/s** (about 14 seconds per token). Quantizing the embedding tables reduced the bundle by 39%. Initialization still took about 2 minutes 24 seconds.

### How we got here

1. **Select a model and compiler.** The previous Gemma 4 12B build compiled, but Android killed it during setup on the 12 GB phone. Qwen2.5-7B failed during MediaTek compilation, and the experimental upstream Qwen calibration stalled under host memory pressure. For E4B we used the public LiteRT 2.4.0 AOT compiler and MediaTek package on Linux, then LiteRT-LM Android 0.20.1 with the 2.4.0 MediaTek dispatch runtime on the phone. No standalone NeuroPilot SDK installation was needed.
2. **Export the text model.** A reduced, randomly initialized model first verified the pipeline with 162 dispatch operations. We then verified [Google’s full E4B IT checkpoint](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) by SHA-256 and exported with LiteRT Torch v2, FP16 tracing, a split 512-token KV cache and 32-token prefill. E4B requires both a token embedder and a per-layer embedder. We excluded vision and audio.
3. **Calibrate and compile.** We ran four prompts and four decode steps per prompt on the BF16 source model. We mapped 947 activation ranges to the exported graph and converted 344 constant projection buffers to A16W4 (16-bit activations, 4-bit weights). The 2.2 GiB decoder compiled with MediaTek v8, L1 cache optimization, turbo boost, low latency and Gemma optimizations. We packaged it with the tokenizer, auxiliary graph and embedders, then patched the dispatch references to point to individual Neuron payloads.
4. **Reduce embedding storage.** The first run used two FP16 tables totaling 6.5 GiB. We kept the compiled decoder unchanged and quantized each embedding row independently. The main INT4 table scored 0.988 on the sampled decode input and 0.984 on prefill against FP16. The per-layer INT4 table scored 0.945 on the decode sample, below our 0.95 screening threshold. INT8 scored above 0.9998 on both samples, so we used INT8 for that table. These checks cover sampled embedding outputs only.

### Foreground benchmark

Both runs used the prompt “Explain ELSS in two short sentences.” We verified each transferred bundle by SHA-256, launched the probe in the foreground and requested `Backend.NPU`. The engine token budget was 256. Each column represents one run.

| Measurement | FP16 token and per-layer tables | INT4 token and INT8 per-layer tables |
|---|---:|---:|
| Bundle size | 9.10 GiB | 5.55 GiB |
| Output limit | 64 tokens | 8 tokens |
| Engine initialization | 142.676 s | 143.727 s |
| Request outcome | 10-minute session deadline exceeded | 8 tokens returned |
| Generation wall time, excluding initialization | Unavailable | 227.156 s |
| Time to first token | Unavailable | 127.891 s |
| Prefill | Unavailable | 17 tokens at 0.149 tokens/s |
| Decode | Unavailable | 8 tokens at 0.071 tokens/s |

The eight-token response was `article choseeyededingeyedapozent`. The first request returned `DEADLINE_EXCEEDED` and produced no usable response or throughput measurement. Android kept the process alive.

The MediaTek delegate took 375 decode nodes and 238 prefill nodes. XNNPACK also took 3,083 decode nodes and 2,062 prefill nodes. Execution therefore used both the NPU and CPU. Node counts do not measure time spent on either processor.

**What remains unresolved.** The output limit changed between runs, so we cannot attribute completion or a speed improvement to smaller embeddings. The FP16 run returned no text to compare. Repeat it with the same eight-token limit and compare first-token logits against the BF16 reference and the uncompiled A16W4 graph to isolate where the output diverges.

See the [MT6991 build and deployment instructions](tools/mt6991/README.md#gemma-4-e4b-it-text-experiment). Local evidence under `build/e4b/` includes `cal.log`, `quant.log`, `compile.log`, `poco-init.log`, `poco.log` and `poco48.log`. These generated files are outside version control.
