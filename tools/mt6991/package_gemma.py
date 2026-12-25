"""Package the compiled text graph with the checkpoint's tokenizer and metadata."""
from pathlib import Path
import sys
from shapes import CACHE_LENGTH, PREFILL_LENGTH
from litert_torch.generative.export_hf.core import export_lib, litert_lm_builder
from litert_torch.generative.export_hf.core.exportable_module_config import ExportableModuleConfig

checkpoint, raw, compiled, output = map(lambda value: Path(value).resolve(), sys.argv[1:])
output.mkdir(exist_ok=True)
if (output / "model.litertlm").exists():
    raise FileExistsError(output / "model.litertlm")
config = ExportableModuleConfig(
    model=str(checkpoint), work_dir=str(output), output_dir=str(output),
    task=export_lib.ExportTask.TEXT_GENERATION, use_v2=True,
    split_cache=True, k_ts_idx=2, v_ts_idx=3, prefill_lengths=[PREFILL_LENGTH],
    cache_length=CACHE_LENGTH, externalize_embedder=True, use_sdpa_composite=False,
    export_vision_encoder=False, export_audio_encoder=False,
)
source = export_lib.load_model(str(checkpoint), config)
extra = {}
if getattr(source.text_model_config, "hidden_size_per_layer_input", 0):
    extra["per_layer_embedder"] = str((raw / "per_layer_embedder.tflite").resolve(strict=True))
graphs = export_lib.ExportedModelArtifacts(
    additional_model_paths=extra,
    tokenizer_model_path=str(raw / "tokenizer.json"),
    prefill_decode_model_path=str(compiled),
    embedder_model_path=str(raw / "embedder.tflite"),
    auxiliary_model_path=str(raw / "auxiliary.tflite"),
)
litert_lm_builder.package_model(source, config, graphs)
