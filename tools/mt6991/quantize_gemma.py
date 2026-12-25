"""Stream calibrated, constant RHS matmuls into per-channel A16W4 projections."""
import copy
import json
import mmap
from pathlib import Path
import sys

from ai_edge_litert import schema_py_generated as s
import flatbuffers
import numpy as np


def packed(model):
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    return builder.Output()


def quant_params(scales):
    q = s.QuantizationParametersT()
    q.scale = np.asarray(scales, dtype=np.float32)
    q.zeroPoint = np.zeros(len(scales), dtype=np.int64)
    return q


def activation(graph, idx, stats):
    tensor = copy.copy(graph.tensors[idx])
    bounds = stats[tensor.name.decode()]
    peak = max(abs(float(bounds[k][0])) for k in ("min", "max"))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f"Invalid range for {tensor.name}")
    tensor.quantization = quant_params([peak / 32767])
    tensor.type = s.TensorType.INT16
    tensor.name += b"_a16_" + str(len(graph.tensors)).encode()
    graph.tensors.append(tensor)
    return len(graph.tensors) - 1


def convert(data, stats, output):
    model = s.ModelT.InitFromObj(s.Model.GetRootAsModel(data, 0))
    original = [(b.offset, b.size) for b in model.buffers]
    codes = {}
    for code in (s.BuiltinOperator.QUANTIZE, s.BuiltinOperator.FULLY_CONNECTED,
                 s.BuiltinOperator.DEQUANTIZE):
        item = s.OperatorCodeT()
        item.deprecatedBuiltinCode = item.builtinCode = code
        codes[code] = len(model.operatorCodes)
        model.operatorCodes.append(item)

    def op(code, inputs, dst):
        item = s.OperatorT()
        item.opcodeIndex = codes[code]
        item.inputs, item.outputs = inputs, [dst]
        return item

    weights = {}
    for graph in model.subgraphs:
        ops = []
        for item in graph.operators:
            if model.operatorCodes[item.opcodeIndex].builtinCode != s.BuiltinOperator.BATCH_MATMUL:
                ops.append(item)
                continue
            x, w = item.inputs
            y = item.outputs[0]
            t = graph.tensors[w]
            buf = model.buffers[t.buffer]
            if len(t.shape) != 2 or not buf.size:
                ops.append(item)
                continue
            if item.builtinOptions.adjX or item.builtinOptions.adjY or t.type != s.TensorType.FLOAT32:
                raise ValueError(f"Unexpected weight layout {t.name}")
            rows, cols = map(int, t.shape)
            if rows % 2 or original[t.buffer][1] != rows * cols * 4:
                raise ValueError("Unsupported weight size")
            if t.buffer not in weights:
                scales = np.empty(cols, dtype=np.float32)
                matrix = np.ndarray((rows, cols), "<f4", data, original[t.buffer][0])
                for start in range(0, cols, 1024):
                    scales[start:start+1024] = np.maximum(
                        np.abs(matrix[:, start:start+1024]).max(axis=0) / 7, 1e-12)
                weights[t.buffer] = (rows, cols, scales)
            t.shape = [cols, rows]
            t.shapeSignature = None
            t.type = s.TensorType.INT4
            t.quantization = quant_params(weights[t.buffer][2])
            a, b = activation(graph, x, stats), activation(graph, y, stats)
            fc = op(9, [a, w, -1], b)
            fc.builtinOptionsType = s.BuiltinOptions.FullyConnectedOptions
            fc.builtinOptions = s.FullyConnectedOptionsT()
            fc.builtinOptions.keepNumDims = True
            ops.extend([op(114, [x], a), fc, op(6, [b], y)])
        graph.operators = ops
    if not weights:
        raise ValueError("No constant projections")
    offset = len(packed(model))
    for idx, buf in enumerate(model.buffers):
        if buf.size:
            if idx in weights:
                buf.size //= 8
            buf.offset = (offset + 63) & ~63
            offset = buf.offset + buf.size
    with output.open("xb") as f:
        f.write(packed(model))
        for idx, buf in enumerate(model.buffers):
            if not buf.size:
                continue
            if f.tell() > buf.offset:
                raise ValueError("Overlapping buffers")
            f.seek(buf.offset)
            start, size = original[idx]
            if idx not in weights:
                f.write(memoryview(data)[start:start+size])
                continue
            rows, cols, scales = weights[idx]
            matrix = np.ndarray((rows, cols), "<f4", data, start)
            for col in range(0, cols, 1024):
                block = matrix[:, col:col+1024].T.copy()
                block /= scales[col:col+1024, None]
                signed = np.rint(block).clip(-7, 7).astype(np.int8).view(np.uint8)
                f.write(((signed[:, ::2] & 15) | (signed[:, 1::2] << 4)).tobytes())
    print(len(weights), "projection buffers written to", output)


if __name__ == "__main__":
    source, ranges, target = map(Path, sys.argv[1:])
    with source.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        convert(data, json.loads(ranges.read_text())["model_qsvs"], target)
