"""Exercise a Gemma 4 12B projection with synthetic calibration for compiler testing."""
from pathlib import Path

import json
import numpy as np
import tensorflow as tf
from ai_edge_litert import schema_py_generated as schema
from ai_edge_quantizer import quantizer

work = Path("build/gemma-probe")
with (work / "checkpoint/model.safetensors").open("rb") as checkpoint:
    header = json.loads(checkpoint.read(int.from_bytes(checkpoint.read(8), "little")))
    entry = header["model.language_model.layers.0.self_attn.q_proj.weight"]
    if entry["dtype"] != "BF16" or entry["shape"] != [4096, 3840]:
        raise ValueError("Unexpected Gemma query projection")
    checkpoint.seek(entry["data_offsets"][0], 1)
    weights = np.fromfile(checkpoint, dtype="<u2", count=4096 * 3840).reshape(4096, 3840)
matrix = tf.constant((weights.astype(np.uint32) << 16).view(np.float32))


class Projection(tf.Module):
    @tf.function(input_signature=[tf.TensorSpec([1, 3840], tf.float32, name="x")])
    def project(self, x):
        return {"q": tf.matmul(x, matrix, transpose_b=True)}


module = Projection()
converter = tf.lite.TFLiteConverter.from_concrete_functions(
    [module.project.get_concrete_function()], module
)
q = quantizer.Quantizer(bytearray(converter.convert()))
q.add_static_config(".*", quantizer.qtyping.TFLOperationName.FULLY_CONNECTED,
                    activation_num_bits=16, weight_num_bits=4)
rng = np.random.default_rng(42)
samples = [{"x": rng.standard_normal((1, 3840), dtype=np.float32)} for _ in range(32)]
result = q.quantize(q.calibrate({"serving_default": samples})).quantized_model
graph = schema.Model.GetRootAsModel(result, 0).Subgraphs(0)
for i in range(graph.OperatorsLength()):
    op = graph.Operators(i)
    if op.InputsLength() >= 2:
        types = [graph.Tensors(j).Type() for j in (op.Inputs(0), op.Inputs(1), op.Outputs(0))]
        print("FC tensor types", types)
        if types == [schema.TensorType.INT16, schema.TensorType.INT4, schema.TensorType.INT16]:
            (work / "q4.tflite").write_bytes(result)
            break
else:
    raise ValueError("Missing INT16 x INT4 projection")
