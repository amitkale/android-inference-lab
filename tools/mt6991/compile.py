"""Compile a LiteRT flatbuffer with the public MediaTek v8 plugin on Linux."""
import argparse
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import ai_edge_litert
import ai_edge_litert_sdk_mediatek as sdk
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.aot.core.apply_plugin import ApplyPlugin, aot_types


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--qwen", action="store_true", help="Disable Gemma-specific optimizations")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new output file to preserve existing artifacts")
    output.parent.mkdir(parents=True, exist_ok=True)
    plugin = Path(ai_edge_litert.__file__).parent / "vendors/mediatek/compiler"
    libs = Path(sdk.path_to_sdk_libs("v8")).resolve(strict=True)
    with TemporaryDirectory(dir=output.parent) as work, chdir(work):
        # LiteRT 2.4.0 opens this relative path even with sdk_libs_path set.
        link = Path("external/neuro_pilot/v8_latest/host/lib")
        link.parent.mkdir(parents=True)
        link.symlink_to(libs, target_is_directory=True)
        result = Path(work) / "compiled.tflite"
        ApplyPlugin()(
            aot_types.Model(source), aot_types.Model(result), "MediaTek", "mt6991",
            libs=str(plugin), sdk_libs_path=str(libs),
            mediatek_sdk_version_type="version8",
            mediatek_enable_l1_cache_optimizations="true",
            mediatek_performance_mode_type="turbo_boost",
            mediatek_optimization_hint="low_latency",
            mediatek_enable_gemma_compiler_optimizations="false" if args.qwen else "true",
        )
        model = schema.Model.GetRootAsModel(result.read_bytes(), 0)
        count = sum(
            model.OperatorCodes(graph.Operators(i).OpcodeIndex()).CustomCode() == b"DISPATCH_OP"
            for j in range(model.SubgraphsLength())
            for graph in [model.Subgraphs(j)]
            for i in range(graph.OperatorsLength())
        )
        if not count:
            raise RuntimeError("Compiler produced no NPU dispatch operations")
        result.rename(output)
        print(f"{count} dispatch operation(s) in {output}")


if __name__ == "__main__":
    main()
