"""Calibrate split-cache Gemma text graphs on the exporter's sample prompts."""
from pathlib import Path
import sys
from litert_torch.generative.export_hf.experimental.calib import calibrate
from litert_torch.generative.export_hf.experimental import npu_export

import numpy as np
from litert_torch.generative.export_hf.experimental.calib import sampling_executor

from ai_edge_quantizer.utils import tfl_interpreter_utils
from ai_edge_litert import interpreter as tfl

create = tfl_interpreter_utils.create_tfl_interpreter

def mapped(path, **kwargs):
    if not isinstance(path, str):
        return create(path, **kwargs)
    interp = tfl.Interpreter(
        model_path=path, num_threads=4,
        experimental_op_resolver_type=tfl.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        experimental_preserve_all_tensors=kwargs.get("preserve_all_tensors", False),
        experimental_force_delegate_node_profiling=kwargs.get("force_delegate_node_profiling", False),
    )
    if kwargs.get("allocate_tensors", True):
        interp.allocate_tensors()
    return interp

tfl_interpreter_utils.create_tfl_interpreter = mapped
prepare = sampling_executor.try_get_quantized_input

def cast_inputs(inputs, runner):
    values = prepare(inputs, runner)
    for key, detail in runner.get_input_details().items():
        if key in values and detail["dtype"] == np.float16:
            values[key] = values[key].astype(np.float16, copy=False)
    return values

sampling_executor.try_get_quantized_input = cast_inputs
root = Path(sys.argv[1]).resolve()
source = dict(input_litertlm=str(root / "model.litertlm"))
if (root / "model.tflite").exists():
    source = dict(model_path=str(root / "model.tflite"),
                  embedder_model_path=str(root / "embedder.tflite"),
                  auxiliary_model_path=str(root / "auxiliary.tflite"),
                  transformers_model_path=str(root.parent / "checkpoint"))
calibrate.calibrate(
    **source,
    calibration_dataset_dir=str(Path(npu_export.__file__).parent),
    calibration_dataset_format="json",
    calibration_eval_task_names="sample_calibration_prompts",
    calibration_result_save_dir=str(root / "calibration"),
    max_examples=int(sys.argv[2]), max_calibration_decode_steps=4,
    kv_cache_max_len=4096,
)
