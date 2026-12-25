"""Collect projection ranges on the source checkpoint and map to both LiteRT signatures."""
import json
import mmap
from pathlib import Path
import sys

from ai_edge_litert import schema_py_generated as s
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText

base = Path(sys.argv[1])
checkpoint = base / "checkpoint"
raw = base / "full"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForImageTextToText.from_pretrained(
    checkpoint, dtype=torch.bfloat16, attn_implementation="eager"
).eval()
ranges = {}
matched = set()


def update(name, x):
    lo, hi = torch.aminmax(x.detach())
    lo, hi = float(lo), float(hi)
    if not np.isfinite([lo, hi]).all():
        raise ValueError(name)
    prev = ranges.setdefault(name, {"min": [lo], "max": [hi]})
    prev["min"][0] = min(lo, prev["min"][0])
    prev["max"][0] = max(hi, prev["max"][0])


def hook(keys):
    def collect(module, inputs, output):
        for x, y in keys:
            update(x, inputs[0])
            update(y, output)
    return collect


def fingerprint(matrix):
    return (tuple(matrix.shape), matrix[:32, 0].astype(np.float16).tobytes())


layers = {}
for name, layer in model.named_modules():
    if isinstance(layer, torch.nn.Linear) and ("language_model" in name or name == "lm_head"):
        w = layer.weight
        key = (tuple(w.shape), w[:32, 0].float().numpy(force=True).astype(np.float16).tobytes())
        if key in layers:
            raise ValueError(f"Ambiguous projection {name}")
        layers[key] = (layer, [])

with (raw / "model.tflite").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
    m = s.Model.GetRootAsModel(data, 0)
    for idx in range(m.SubgraphsLength()):
        g = m.Subgraphs(idx)
        for j in range(g.OperatorsLength()):
            op = g.Operators(j)
            if m.OperatorCodes(op.OpcodeIndex()).BuiltinCode() != s.BuiltinOperator.BATCH_MATMUL:
                continue
            w = g.Tensors(op.Inputs(1))
            buf = m.Buffers(w.Buffer())
            if w.ShapeLength() != 2 or not buf.Size():
                continue
            mat = np.ndarray(tuple(w.ShapeAsNumpy()), "<f4", data, buf.Offset()).T
            layer, keys = layers[fingerprint(mat)]
            if not np.array_equal(mat[-8:, -8:].astype(np.float16),
                                  layer.weight[-8:, -8:].float().numpy(force=True).astype(np.float16)):
                raise ValueError(w.Name())
            keys.append((g.Tensors(op.Inputs(0)).Name().decode(), g.Tensors(op.Outputs(0)).Name().decode()))
            matched.add(w.Buffer())
print("Matched", len(matched), "buffers", sum(len(v[1]) for v in layers.values()), "uses")
for layer, keys in layers.values():
    if keys:
        layer.register_forward_hook(hook(keys))
prompts = ["Explain ELSS in two short sentences.", "What is the capital of France?",
           "Explain how solar panels work and why cloudy weather changes their output.",
           "Write a Python function that returns the sum of the squares of integers in a list."]
with torch.inference_mode():
    for prompt in prompts:
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                             tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
        result = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        answer = []
        for _ in range(4):
            token = result.logits[:, -1].argmax(-1, keepdim=True)
            answer.append(token.item())
            result = model(input_ids=token, past_key_values=result.past_key_values,
                           use_cache=True, logits_to_keep=1)
        print(len(ranges), "ranges", tokenizer.decode(answer))
        (raw / "ranges.json").write_text(json.dumps({"model_qsvs": ranges}))
