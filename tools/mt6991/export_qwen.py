"""Export text graphs for subsequent calibration and static quantization."""
import sys
from shapes import CACHE_LENGTH, PREFILL_LENGTH
from litert_torch.generative.export_hf.export import export
import torch
from litert_torch.generative.export_hf.core import exportable_module_config as config
config._DTYPE_ALIASES["float16"] = torch.float16
raw = True
export(model=sys.argv[1], output_dir=sys.argv[2], model_dtype="float16",
       bundle_litert_lm=not raw, keep_temporary_files=raw,
       prefill_lengths=[PREFILL_LENGTH], cache_length=CACHE_LENGTH, split_cache=True,
       k_ts_idx=2, v_ts_idx=3, externalize_embedder=True,
       export_vision_encoder=False, export_audio_encoder=False,
       use_sdpa_composite=False, quantization_recipe="none",
       use_v2=True, delete_in_memory_params=True)
