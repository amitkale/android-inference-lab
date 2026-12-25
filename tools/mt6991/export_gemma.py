"""Export text graphs for subsequent calibration and static quantization."""
import sys
from shapes import CACHE_LENGTH, PREFILL_LENGTH
from transformers.activations import ACT2FN, GELUTanh
# Decompose GELU to avoid unsupported VHLO fused multiply-add.
ACT2FN["gelu_pytorch_tanh"] = (GELUTanh, {"use_gelu_tanh_python": True})
from litert_torch.generative.export_hf.export import export

from litert_torch.generative.export_hf.core.weights_loader import HFCheckpointWeightsLoader

# Transformers maps this stored name to embed_vision during load.
original = HFCheckpointWeightsLoader.__call__
def resolve(self, name):
    for prefix in ("vision", "audio"):
        marker = f".embed_{prefix}."
        if marker in name:
            suffix = name.split(marker)[1].removeprefix("multimodal_embedder.")
            for key in (f"model.embed_{prefix}.{suffix}", f"model.{prefix}_embedder.{suffix}"):
                if key in self._weight_map:
                    return original(self, key)
    return original(self, name)

HFCheckpointWeightsLoader.__call__ = resolve
from litert_torch.generative.export_hf.model_ext.gemma4_unified.patch import Gemma4UnifiedRMSNorm
from litert_torch.generative.export_hf.model_ext.gemma4.patch import Gemma4RMSNorm
from litert_torch.generative.export_hf.core import exportable_module_config as config
import torch
config._DTYPE_ALIASES["float16"] = torch.float16

def rms(self, x):
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.variance_epsilon)
    if self.with_scale:
        y = y * self.weight.float()
    return y.to(x.dtype)

Gemma4UnifiedRMSNorm.forward = rms
Gemma4RMSNorm.forward = rms
raw = sys.argv[3:] == ["raw"]
export(model=sys.argv[1], output_dir=sys.argv[2], model_dtype="float16",
       bundle_litert_lm=not raw, keep_temporary_files=raw,
       prefill_lengths=[PREFILL_LENGTH], cache_length=CACHE_LENGTH, split_cache=True,
       k_ts_idx=2, v_ts_idx=3, externalize_embedder=True,
       export_vision_encoder=False, export_audio_encoder=False,
       use_sdpa_composite=False, quantization_recipe="none",
       use_v2=True, delete_in_memory_params=True)
