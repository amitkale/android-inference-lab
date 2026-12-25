"""Shape selection shared by the Gemma exporter and LiteRT-LM packager."""
import os

CACHE_LENGTH, PREFILL_LENGTH = {
    "512x32": (512, 32),
    "4096x128": (4096, 128),
}[os.environ.get("GEMMA_SHAPE", "512x32")]
