"""Pack FP16 LiteRT embedding tables row-wise and validate both signatures."""
import copy
import mmap
from pathlib import Path
import sys

import numpy as np
from ai_edge_litert import schema_py_generated as s
from ai_edge_litert.interpreter import Interpreter
from quantize_gemma import packed, quant_params


def convert(data, target, bits):
    model = s.ModelT.InitFromObj(s.Model.GetRootAsModel(data, 0))
    original = [(b.offset, b.size) for b in model.buffers]
    cast = s.OperatorCodeT()
    cast.builtinCode = cast.deprecatedBuiltinCode = s.BuiltinOperator.CAST
    model.operatorCodes.append(cast)
    tables = {}
    limit = (1 << (bits - 1)) - 1
    for graph in model.subgraphs:
        ops = []
        for op in graph.operators:
            ops.append(op)
            code = model.operatorCodes[op.opcodeIndex]
            if code.builtinCode != s.BuiltinOperator.EMBEDDING_LOOKUP:
                continue
            weight = graph.tensors[op.inputs[1]]
            idx = weight.buffer
            rows, cols = map(int, weight.shape)
            start, size = original[idx]
            if weight.type != s.TensorType.FLOAT16 or size != rows * cols * 2 or cols % 2:
                raise ValueError(weight.name)
            if idx not in tables:
                matrix = np.ndarray((rows, cols), '<f2', data, start)
                scales = np.empty(rows, np.float32)
                for i in range(0, rows, 512):
                    x = matrix[i:i+512].astype(np.float32)
                    scales[i:i+512] = np.max(np.abs(x), axis=1) / limit
                if not np.isfinite(scales).all():
                    raise ValueError("Nonfinite embedding")
                scales[scales == 0] = 1
                tables[idx] = matrix, scales
            weight.type = s.TensorType.INT4 if bits == 4 else s.TensorType.INT8
            weight.quantization = quant_params(tables[idx][1])
            weight.quantization.quantizedDimension = 0
            code.version = 4 if bits == 4 else 3
            old = int(op.outputs[0])
            tmp = copy.copy(graph.tensors[old])
            tmp.name += b'_lookup_float'
            tmp.type = s.TensorType.FLOAT32
            tmp.buffer = 0
            op.outputs = [len(graph.tensors)]
            graph.tensors.append(tmp)
            down = s.OperatorT()
            down.opcodeIndex = len(model.operatorCodes) - 1
            down.inputs, down.outputs = op.outputs, [old]
            down.builtinOptionsType = s.BuiltinOptions.CastOptions
            down.builtinOptions = s.CastOptionsT()
            down.builtinOptions.inDataType = s.TensorType.FLOAT32
            down.builtinOptions.outDataType = s.TensorType.FLOAT16
            ops.append(down)
        graph.operators = ops
    if not tables:
        raise ValueError("Missing embedding lookup")
    pos = len(packed(model)) + 64
    for idx, buf in enumerate(model.buffers):
        if buf.size:
            if idx in tables:
                buf.size = buf.size * bits // 16
            buf.offset = (pos + 63) & ~63
            pos = buf.offset + buf.size
    with target.open("xb") as f:
        f.write(packed(model))
        for idx, buf in enumerate(model.buffers):
            if not buf.size:
                continue
            if f.tell() > buf.offset:
                raise ValueError("Overlapping buffers")
            f.seek(buf.offset)
            start, size = original[idx]
            if idx not in tables:
                f.write(memoryview(data)[start:start+size])
                continue
            matrix, scales = tables[idx]
            for i in range(0, len(scales), 512):
                x = matrix[i:i+512].astype(np.float32)
                q = np.rint(x / scales[i:i+512, None]).clip(-limit, limit).astype(np.int8).view(np.uint8)
                if bits == 4:
                    q = (q[:, ::2] & 15) | (q[:, 1::2] << 4)
                f.write(q.tobytes())


def check(source, target):
    models = [Interpreter(model_path=str(p)) for p in (source, target)]
    for key in models[0].get_signature_list():
        runners = [m.get_signature_runner(key) for m in models]
        name, spec = next(iter(runners[0].get_input_details().items()))
        ids = np.linspace(234, 262143, np.prod(spec['shape']), dtype=spec['dtype']).reshape(spec['shape'])
        a, b = [next(iter(r(**{name: ids}).values())).astype(np.float32).ravel() for r in runners]
        score = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        print(key, "cosine", score)
        if not score > 0.95:
            raise ValueError("Embedding mismatch")


if __name__ == '__main__':
    source, target = map(Path, sys.argv[1:3])
    bits = int(sys.argv[3])
    if bits not in (4, 8):
        raise ValueError(bits)
    with source.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        convert(data, target, bits)
    check(source, target)
