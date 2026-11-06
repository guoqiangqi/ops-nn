# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Audit every TTK row, frozen input, plugin loading mode and GE graph."""

import argparse
import ast
from collections import Counter
import csv
import hashlib
import importlib
import json
from pathlib import Path
import sys

from google.protobuf import text_format
from onnx import AttributeProto, ModelProto
from fusion_evidence import check_plugin


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(graph):
    sinks = [n for n in graph["nodes"] if n["op_type"] == "ge:NetOutput"]
    assert len(sinks) == 1, "expected one explicit NetOutput"
    sink = sinks[0]
    return [
        {key: sink[key]["input:" + str(i)] for key in ("shape", "dtype", "format")}
        for i in range(len(sink["inputs"]))
    ]


def operator_types(graph):
    result = Counter(n["op_type"] for n in graph["nodes"])
    for child in graph.get("subgraphs", []):
        result.update(operator_types(child))
    return result


def check_low_precision_rounding(graph):
    nodes = graph["nodes"]
    norms = [n for n in nodes if n["op_type"] == "ge:RmsNorm"]
    casts = [n for n in nodes if n["op_type"] == "ge:Cast"]
    multiplies = [n for n in nodes if n["op_type"] == "ge:Mul"]
    assert len(norms) == 1 and len(casts) == 1 and len(multiplies) == 2, (
        "T1 rounding chain missing"
    )

    def source(edge):
        return edge.get("from_node"), edge.get("from_port")

    norm, cast = norms[0], casts[0]
    assert len(norm["inputs"]) == 2 and len(cast["inputs"]) == 1, "T1 input arity"
    assert source(cast["inputs"][0]) == (norm["id"], 1), "T1 must use rstd"
    expected = {source(norm["inputs"][0]), (cast["id"], 0)}
    normalized = [
        n
        for n in multiplies
        if len(n["inputs"]) == 2 and {source(e) for e in n["inputs"]} == expected
    ]
    assert len(normalized) == 1, "T1 normalization inputs differ"
    final = next(n for n in multiplies if n is not normalized[0])
    assert len(final["inputs"]) == 2 and {source(e) for e in final["inputs"]} == {
        (normalized[0]["id"], 0),
        source(norm["inputs"][1]),
    }, "T1 gamma inputs differ"
    sinks = [n for n in nodes if n["op_type"] == "ge:NetOutput"]
    assert (
        len(sinks) == 1
        and len(sinks[0]["inputs"]) == 1
        and source(sinks[0]["inputs"][0]) == (final["id"], 0)
    ), "T1 output bypasses rounding"


def check_statistics_removed(graph, residual=False, low_precision=False):
    statistical_ops = {
        "Square",
        "ReduceMean",
        "ReduceSum",
        "ReduceMeanD",
        "ReduceSumD",
        "Rsqrt",
        "Sqrt",
        "Reciprocal",
        "Pow",
        "Div",
        "RealDiv",
        "Mul",
        "Adds",
    }
    types = operator_types(graph)
    if low_precision:
        statistical_ops.remove("Mul")
        check_low_precision_rounding(graph)
    assert not ({"ge:" + op for op in statistical_ops} & set(types)), (
        "statistical chain survived"
    )
    adds = [n for n in graph["nodes"] if n["op_type"] in {"ge:Add", "ge:AddV2"}]
    total = types["ge:Add"] + types["ge:AddV2"]
    assert total == (1 if residual else 0), (
        "unexpected Add outside the statistical chain"
    )
    if not residual:
        return
    assert len(adds) == 1, "residual Add must remain in the root graph"
    nodes = {n["id"]: n for n in graph["nodes"]}

    def from_norm(edge):
        seen = set()
        while edge.get("from_node") in nodes and edge.get("from_port") == 0:
            node = nodes[edge["from_node"]]
            if node["id"] in seen:
                return False
            seen.add(node["id"])
            if node["op_type"] == "ge:RmsNorm":
                return True
            if node["op_type"] != "ge:Cast" or len(node["inputs"]) != 1:
                return False
            edge = node["inputs"][0]
        return False

    assert any(from_norm(edge) for edge in adds[0]["inputs"]), (
        "residual Add disconnected from RmsNorm"
    )


def normalize(path, evidence):
    result = evidence._load_graph(path)
    assert not evidence._graph_integrity(result), "invalid data/control edge in graph"
    model = ModelProto()
    text_format.Parse(path.read_text(), model)
    records = {node.name: node for node in model.graph.node}
    result["subgraphs"] = []
    for node in result["nodes"]:
        raw = records[node["name"]]
        for attr in raw.attribute:
            # An explicit empty INTS shape is rank zero, unlike a missing shape.
            for direction in ("input", "output"):
                prefix = direction + "_desc_shape:"
                if attr.name.startswith(prefix):
                    assert attr.type == AttributeProto.INTS, "invalid shape attribute"
                    port = direction + ":" + attr.name[len(prefix) :]
                    node["shape"][port] = list(attr.ints)
            children = ([attr.g] if attr.HasField("g") else []) + list(attr.graphs)
            for child in children:
                index = len(result["subgraphs"])
                child_path = path.with_name(path.stem + f"_subgraph_{index}.pbtxt")
                child_model = ModelProto()
                child_model.graph.CopyFrom(child)
                child_path.write_text(text_format.MessageToString(child_model))
                result["subgraphs"].append(normalize(child_path, evidence))
    return result


def graph(directory, phase, evidence):
    paths = list(directory.glob("*" + phase + ".pbtxt"))
    assert len(paths) == 1, "missing or ambiguous graph dump: " + str(directory / phase)
    result = normalize(paths[0], evidence)
    (directory / (phase + ".json")).write_text(json.dumps(result, indent=2))
    return result


def audit(arguments):
    scripts = arguments.skill_root.resolve() / "scripts"
    assert (scripts / "validate_evidence.py").is_file(), (
        "GE fusion skill root is required"
    )
    sys.path.insert(0, str(scripts))
    evidence = importlib.import_module("validate_evidence")
    expected = list(csv.DictReader(arguments.input.open()))
    rows = list(csv.DictReader(arguments.result.open()))
    assert len({row["testcase_name"] for row in expected}) == len(expected), (
        "duplicate requested case"
    )
    assert len({row["testcase_name"] for row in rows}) == len(rows), (
        "duplicate result case"
    )
    assert {row["testcase_name"] for row in expected} == {
        row["testcase_name"] for row in rows
    }, "incomplete TTK coverage"
    row_by_name = {row["testcase_name"]: row for row in rows}
    executions = {}
    servers = {}
    server_devices = {}
    for manifest in arguments.artifacts.glob("server_*/process.json"):
        server = manifest.parent
        assert (server / "finished").is_file(), "GEFinalize did not complete: " + str(
            server
        )
        metadata = json.loads(manifest.read_text())
        server_devices[str(server.resolve())] = metadata["device"]
        runner = Path(metadata["command"][0])
        assert sha256(runner) == metadata["runner_sha256"], "runner binary changed"
        assert (
            sha256(runner.parent / "librms_norm_fusion.so") == metadata["pass_sha256"]
        ), "pass binary changed"
        check_plugin(
            server, runner.parent / "librms_norm_fusion.so", metadata["enabled"]
        )
        servers[str(server.resolve())] = metadata
        for path in server.glob("*/execution.json"):
            execution = json.loads(path.read_text())
            key = (execution["case"]["name"], execution["values"])
            mode = execution["enabled"]
            assert mode not in executions.setdefault(key, {}), (
                "duplicate graph execution"
            )
            executions[key][mode] = (path.parent, execution)
    results = []
    for requested in expected:
        name = requested["testcase_name"]
        attrs = ast.literal_eval(requested["attributes"])
        key = (attrs["case_name"], attrs.get("values", "normal"))
        result = {"name": name, "status": "PASSED", "evidence": []}
        errors = []
        row = row_by_name[name]
        result["precision_status"] = row.get(
            "precision_status", row.get("eager_precision")
        )
        if result["precision_status"] != "PASS":
            errors.append("TTK precision/execution did not pass")
        if row.get("precision_metrics"):
            result["precision_metrics"] = ast.literal_eval(row["precision_metrics"])
        try:
            modes = executions[key]
            assert set(modes) == {0, 1}, "missing enabled/disabled execution"
            base_dir, baseline = modes[0]
            fused_dir, fused = modes[1]
            result["evidence"] = [str(base_dir), str(fused_dir)]
            assert baseline["input_sha256"] == fused["input_sha256"], "different inputs"
            assert baseline["device"] == fused["device"], "different devices"
            for directory, execution in modes.values():
                assert execution["device"] == server_devices[execution["server"]], (
                    "runner device mismatch"
                )
                for i, expected_hash in enumerate(execution["input_sha256"]):
                    assert (
                        sha256(directory / ("input" + str(i) + ".bin")) == expected_hash
                    ), "input file changed"
                assert (
                    execution["enabled"] == servers[execution["server"]]["enabled"]
                ), "request sent to wrong plugin process"
                count = (
                    execution["case"]["expected_fusions"] if execution["enabled"] else 0
                )
                stage = graph(directory, "RunCustomPass_AfterInferShape", evidence)
                assert operator_types(stage)["ge:RmsNorm"] == count, (
                    "unexpected stage fusion count"
                )
            base_outputs = json.loads((base_dir / "outputs.json").read_text())
            fused_outputs = json.loads((fused_dir / "outputs.json").read_text())
            assert base_outputs == fused_outputs, "external output metadata changed"
            base_graph = graph(base_dir, "PreRunAfterBuild", evidence)
            fused_graph = graph(fused_dir, "PreRunAfterBuild", evidence)
            assert signature(base_graph) == signature(fused_graph), (
                "external NetOutput signature changed"
            )
            base_types = operator_types(base_graph)
            fused_types = operator_types(fused_graph)
            count = fused["case"]["expected_fusions"]
            assert (
                base_types["ge:RmsNorm"] == 0 and fused_types["ge:RmsNorm"] == count
            ), "unexpected compiled RmsNorm count (including subgraphs)"
            if count:
                check_statistics_removed(
                    fused_graph,
                    fused["case"]["extra"] == "residual",
                    low_precision=fused["case"]["name"].startswith("compat_")
                    and fused["case"]["casts"] == 0,
                )
            else:
                assert base_types == fused_types, (
                    "rejected graph operator inventory changed"
                )
            result.update(
                expected_fusions=count,
                graph_status="PASSED",
                plugin_isolation="PASSED",
                fusion_stage="PASSED",
                baseline_ops=dict(base_types),
                optimized_ops=dict(fused_types),
                output_signature=signature(fused_graph),
            )
        except (AssertionError, KeyError, OSError, ValueError, RuntimeError) as error:
            errors.append(str(error))
        if errors:
            result.update(status="FAILED", errors=errors)
        results.append(result)
    summary = {
        "status": "PASSED"
        if all(r["status"] == "PASSED" for r in results)
        else "FAILED",
        "requested_cases": len(expected),
        "passed": sum(r["status"] == "PASSED" for r in results),
        "failed": sum(r["status"] != "PASSED" for r in results),
        "executed_graphs": sum(len(modes) for modes in executions.values()),
        "finalized_servers": len(servers),
        "auditor_sha256": sha256(Path(__file__)),
        "normalizer_sha256": sha256(scripts / "validate_evidence.py"),
        "cases": results,
    }
    arguments.report.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
    return 0 if summary["status"] == "PASSED" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--skill-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    sys.exit(audit(parser.parse_args()))
