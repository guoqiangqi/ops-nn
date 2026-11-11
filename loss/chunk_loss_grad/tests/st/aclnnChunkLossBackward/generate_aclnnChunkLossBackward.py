# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""ATK input constraints and directed-case assembly; ranges live in YAML."""

import argparse
import copy
import itertools
import json
from collections import defaultdict, deque
from pathlib import Path

import yaml
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.configs.case_config import CaseConfig

ROOT = Path(__file__).resolve().parent


@GENERATOR_REGISTRY.register("generate_aclnn_chunk_loss_backward")
class ChunkLossBackwardGenerator(CaseGenerator):
    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        parameters = {value.name: value for value in case_config.inputs}
        num_tokens, hidden_dim = parameters["hidden"].shape
        vocab_size = parameters["weight"].shape[0]
        parameters["weight"].shape = [vocab_size, hidden_dim]
        parameters["weight"].dtype = parameters["hidden"].dtype
        parameters["labels"].shape = [num_tokens]
        parameters["labels"].range_values = [0, vocab_size - 1]
        parameters["softmaxMax"].shape = [num_tokens]
        parameters["softmaxSum"].shape = [num_tokens]
        parameters["gradOutput"].shape = [1]
        case_config.strategy = {}
        return case_config


def tensor(name, dtype, shape, bounds):
    return dict(
        name=name,
        type="tensor",
        required=True,
        dtype=dtype,
        shape=shape,
        range_values=bounds,
        backward=False,
    )


def make_case(config, shape, dtype, alpha=None, grad=0.75, ignore=-100, **options):
    num_tokens, hidden_dim, vocab_size = shape
    return dict(
        name=config["name"],
        aclnn_name=config["aclnn_name"],
        api=config["api"],
        api_type=config["api_type"],
        aclnn_api_type=config["aclnn_api_type"],
        default_seed=42,
        standard=copy.deepcopy(config["standard"]),
        strategy={"chunk_loss_grad": options},
        inputs=[
            tensor("hidden", dtype, [num_tokens, hidden_dim], [-0.125, 0.125]),
            tensor("weight", dtype, [vocab_size, hidden_dim], [-0.125, 0.125]),
            tensor("labels", "int64", [num_tokens], [0, vocab_size - 1]),
            dict(
                name="alpha",
                type="attr",
                required=True,
                dtype="float",
                shape=None,
                range_values=1.0 / num_tokens if alpha is None else alpha,
                backward=False,
            ),
            tensor("softmaxMax", "fp32", [num_tokens], [0.0, 0.0]),
            tensor("softmaxSum", "fp32", [num_tokens], [1.0, 1.0]),
            tensor("gradOutput", "fp32", [1], [grad, grad]),
            dict(
                name="ignoreIndex",
                type="attr",
                required=True,
                dtype="int",
                shape=None,
                range_values=ignore,
                backward=False,
            ),
        ],
    )


def case_features(case):
    parameters = {value["name"]: value for value in case["inputs"]}
    dtype = parameters["hidden"]["dtype"]
    group = case.get("strategy", {}).get("chunk_loss_grad", {}).get("group", "random")
    features = {(dtype, "group", group)}
    if group == "shape":
        num_tokens, hidden_dim = parameters["hidden"]["shape"]
        vocab_size = parameters["weight"]["shape"][0]
        features.update(
            (dtype, axis, value)
            for axis, value in zip(
                ("N", "H", "V"), (num_tokens, hidden_dim, vocab_size)
            )
        )
    elif group == "attributes":
        for name in ("alpha", "gradOutput", "ignoreIndex"):
            value = parameters[name]["range_values"]
            features.add(
                (dtype, name, tuple(value) if isinstance(value, list) else value)
            )
    return features


def select_cases(cases, count):
    """Retain numerical/layout regressions, then cover factors without a Cartesian product."""
    if count == 0 or len(cases) <= count:
        return cases
    features = [case_features(case) for case in cases]
    selected = {
        index
        for index, case in enumerate(cases)
        if case.get("strategy", {}).get("chunk_loss_grad", {}).get("group", "random")
        not in ("random", "shape", "attributes")
    }
    uncovered = set().union(*features) - set().union(
        *(features[index] for index in selected)
    )
    if len(selected) > count:
        raise ValueError("用例数不足以保留数值边界和视图回归")
    while uncovered and len(selected) < count:
        index = max(
            (index for index in range(len(cases)) if index not in selected),
            key=lambda index: len(features[index] & uncovered),
        )
        selected.add(index)
        uncovered.difference_update(features[index])
    if uncovered:
        raise ValueError("用例数不足以覆盖两种 dtype 的 shape 和属性取值")
    buckets = defaultdict(deque)
    for index, case in enumerate(cases):
        if index not in selected:
            parameters = {value["name"]: value for value in case["inputs"]}
            group = (
                case.get("strategy", {})
                .get("chunk_loss_grad", {})
                .get("group", "random")
            )
            buckets[(parameters["hidden"]["dtype"], group)].append(index)
    while len(selected) < count:
        for bucket in buckets.values():
            if bucket and len(selected) < count:
                selected.add(bucket.popleft())
    return [case for index, case in enumerate(cases) if index in selected]


def write_cases(path, cases):
    for index, case in enumerate(cases):
        # Preserve seeds derived from case IDs in the already verified full set.
        case.setdefault("id", index)
        CaseConfig(**case)
    path.write_text(
        json.dumps(cases, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--merge", type=Path, required=True, help="atk case 生成的 JSON"
    )
    parser.add_argument(
        "--count", type=int, default=200, help="双标杆用例数，默认200；0表示全部"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="JSON输出目录")
    args = parser.parse_args()
    if args.count < 0:
        parser.error("--count不能为负数")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "aclnnChunkLossBackward.yaml").read_text())
    directed_config = yaml.safe_load(
        (ROOT / "cases_aclnnChunkLossBackward.yaml").read_text()
    )
    directed = directed_config["directed"]
    cases = json.loads(args.merge.read_text())
    for case in cases:
        case["strategy"] = {}
    for dtype in directed["dtypes"]:
        for shape in directed["shapes"]:
            cases.append(
                make_case(config, shape, dtype, labels="endpoints", group="shape")
            )
        attributes = directed["attributes"]
        for alpha, grad, ignore in itertools.product(
            attributes["alpha"], attributes["grad_output"], attributes["ignore_index"]
        ):
            cases.append(
                make_case(
                    config,
                    attributes["shape"],
                    dtype,
                    alpha,
                    grad,
                    ignore,
                    labels="mixed_ignore",
                    group="attributes",
                )
            )
        for pattern in directed["label_patterns"]:
            cases.append(
                make_case(
                    config, attributes["shape"], dtype, labels=pattern, group="labels"
                )
            )
        for pattern in directed["data_patterns"]:
            cases.append(
                make_case(
                    config, attributes["shape"], dtype, data=pattern, group="data"
                )
            )
        for values in directed["input_values"]:
            cases.append(
                make_case(
                    config,
                    attributes["shape"],
                    dtype,
                    input_values=values,
                    group="data",
                )
            )
        for item in directed["special_cases"]:
            options = dict(item)
            if options.pop("dtype", dtype) != dtype:
                continue
            shape = options.pop("shape")
            cases.append(make_case(config, shape, dtype, **options, group="numerical"))
        for shape, kind in itertools.product(
            directed["input_views"]["shapes"], directed["input_views"]["kinds"]
        ):
            cases.append(
                make_case(config, shape, dtype, input_view=kind, group="input_view")
            )
        for shape, kind in itertools.product(
            directed["output_views"]["shapes"], directed["output_views"]["kinds"]
        ):
            cases.append(
                make_case(config, shape, dtype, output_view=kind, group="output_view")
            )
        # These deliberately perturbed caches exercise the BF16 precise-division fallback.
        for item in directed["cache_cases"]:
            options = dict(item)
            if options.pop("dtype", dtype) == dtype:
                cases.append(
                    make_case(config, [129, 129, 4098], dtype, **options, group="cache")
                )
    for index, case in enumerate(cases):
        case["id"] = index
    cases = select_cases(cases, args.count)
    write_cases(args.output_dir / "atk_aclnnChunkLossBackward.json", cases)
    invalid = []
    negative = directed_config["negative"]
    for alpha in negative["alpha"]:
        invalid.append(
            make_case(
                config,
                attributes["shape"],
                directed["dtypes"][0],
                alpha,
                reject="alpha",
            )
        )
    for mutation in negative["metadata"]:
        case = make_case(
            config, attributes["shape"], directed["dtypes"][0], reject=mutation["name"]
        )
        for value in case["inputs"]:
            if value["name"] == mutation["name"]:
                value[mutation["field"]] = copy.deepcopy(mutation["value"])
        invalid.append(case)
    for case in invalid:
        case["expected_error_msg"] = "161002"
        case["standard"]["acc"] = "single_bm"
    write_cases(args.output_dir / "atk_aclnnChunkLossBackward_abn.json", invalid)
    print(f"生成双标杆 {len(cases)} 条，异常 {len(invalid)} 条")


if __name__ == "__main__":
    main()
