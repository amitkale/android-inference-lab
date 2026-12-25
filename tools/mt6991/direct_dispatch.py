"""Create a bundle prefix with dispatch options addressing individual Neuron cache payloads."""
import mmap
from pathlib import Path
import struct
import sys

from ai_edge_litert import schema_py_generated as schema
from flatbuffers import flexbuffers
from flatbuffers.table import Table

graph, bundle, output = map(Path, sys.argv[1:])
with graph.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
    model = schema.Model.GetRootAsModel(data, 0)
    edits = {}
    payloads = {}
    for gi in range(model.SubgraphsLength()):
        sub = model.Subgraphs(gi)
        for j in range(sub.OperatorsLength()):
            op = sub.Operators(j)
            if model.OperatorCodes(op.OpcodeIndex()).CustomCode() != b"DISPATCH_OP":
                continue
            raw = bytearray(op.CustomOptionsAsNumpy())
            opts = flexbuffers.GetRoot(raw).AsMap
            base = opts["bytecode_offset"].AsInt
            size = opts["bytecode_size"].AsInt
            if base not in payloads:
                # NeuronSchema.Graphs.data is a vector of named Buffer tables.
                root = Table(data, base + struct.unpack_from("<I", data, base)[0])
                field = root.Offset(8)
                entries = {}
                for i in range(root.VectorLen(field)):
                    buf = Table(data, root.Indirect(root.Vector(field) + i * 4))
                    # Shared vtable distances in this >2 GiB file wrap signed int32.
                    vt = (buf.Pos - base - struct.unpack_from("<i", data, buf.Pos)[0]) % (1 << 32)
                    if vt >= size:
                        raise ValueError("Invalid vtable")
                    _, _, ident, payload = struct.unpack_from("<4H", data, base + vt)
                    name = buf.String(buf.Pos + ident).decode()
                    start = buf.Vector(payload)
                    length = buf.VectorLen(payload)
                    if not base <= start < start + length <= base + size or name in entries:
                        raise ValueError(name)
                    entries[name] = start, length
                payloads[base] = entries
            start, length = payloads[base][opts["name"].AsString]
            if not (opts["bytecode_offset"].MutateInt(start) and opts["bytecode_size"].MutateInt(length)):
                raise OverflowError("Dispatch option does not fit")
            pos = op._tab.Vector(op._tab.Offset(14))
            if data[pos:pos+len(raw)] != bytes(op.CustomOptionsAsNumpy()):
                raise ValueError("Unexpected custom option layout")
            edits[pos] = raw
    with bundle.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as original:
        offset = original.find(data[:256])
        if offset < 0 or not edits:
            raise ValueError("No matching compiled graph")
        print(len(edits), "dispatch references", offset, "graph offset")
        with output.open("xb") as dst:
            end = offset + max(pos + len(raw) for pos, raw in edits.items())
            dst.write(original[:end])
            for pos, raw in edits.items():
                dst.seek(offset + pos)
                dst.write(raw)
