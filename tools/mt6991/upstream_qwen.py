"""Run the upstream LiteRT Torch experimental NPU stages on local Qwen 7B."""
import argparse
import json
import tempfile
from pathlib import Path

from litert_torch.generative.export_hf.experimental.npu_export import stages
from litert_torch.generative.export_hf.experimental.npu_export.config_manager import build_pipeline_config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("stage", choices=["export", "calibrate", "quantize", "compile"])
args = parser.parse_args()
root = args.output.resolve()
root.mkdir(parents=True, exist_ok=True)
# /tmp is tmpfs on this host. Keep the unpacked model on disk.
scratch = root / "scratch"
scratch.mkdir(exist_ok=True)
tempfile.tempdir = str(scratch)
cfg = build_pipeline_config(
    use_profiler_based_calibration=False,
    model_id=str(args.checkpoint.resolve(strict=True)),
    target_vendor="mediatek", target_soc="mt6991",
    prefill_lengths=[32], cache_length=512, max_calibration_decode_steps=8,
    weight_quantization_recipe="dynamic_wi8_afp32",
)
cfg.print_summary()
exported = root / "exported/model.litertlm"
bounds = root / "bounds"
quantized = root / "model-srq.litertlm"

if args.stage == "export":
    stages.npu_export(cfg, str(exported.parent), use_v2=True,
                      delete_in_memory_params=True, quantization_recipe="none")
elif args.stage == "calibrate":
    # Avoid copying 26 GiB into bytes and packing a second copy in XNNPACK.
    from ai_edge_quantizer.utils import tfl_interpreter_utils as utils

    def file_interpreter(tflite_model, allocate_tensors=True, use_xnnpack=True,
                         num_threads=16, preserve_all_tensors=True,
                         disable_delegate_node_fusion=False,
                         force_delegate_node_profiling=False):
        tfl = utils.tfl
        source = (dict(model_path=tflite_model) if isinstance(tflite_model, str)
                  else dict(model_content=bytes(tflite_model)))
        interpreter = tfl.Interpreter(
            **source, num_threads=num_threads,
            experimental_op_resolver_type=tfl.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            experimental_preserve_all_tensors=preserve_all_tensors,
        )
        if allocate_tensors:
            interpreter.allocate_tensors()
        return interpreter

    utils.create_tfl_interpreter = file_interpreter
    prompts = json.loads(Path(stages.__file__).with_name("sample_calibration_prompts.json").read_text())
    dataset = root / "dataset"
    dataset.mkdir(exist_ok=True)
    (dataset / "ALL.jsonl").write_text("".join(json.dumps({"text": p}) + "\n" for p in prompts[:4]))
    stages.npu_calibrate(cfg, str(exported), str(dataset), str(bounds))
elif args.stage == "quantize":
    stages.npu_quantize(cfg, str(exported), str(quantized), str(bounds))
else:
    stages.npu_compile(cfg, str(quantized), str(root / "qwen25-7b-mt6991.litertlm"))
