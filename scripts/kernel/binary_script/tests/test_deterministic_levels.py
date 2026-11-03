# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Exercise production packaging paths with level and legacy compiler outputs."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gen_output_json as operator_index
import gen_binary_info_config as global_index
from binary_util.deterministic_levels import index_list_name


def support(levels=None):
    data = {
        "simplifiedKeyMode": 0,
        "inputs": [
            {
                "name": "x",
                "index": 0,
                "dtype": "float32",
                "format": "ND",
                "paramType": "required",
            }
        ],
        "outputs": [
            {
                "name": "y",
                "index": 0,
                "dtype": "float32",
                "format": "ND",
                "paramType": "required",
            }
        ],
        "attrs": [],
        "simplifiedKey": ["LpNormV2/d=0,p=1/0,2/0,2"],
    }
    if levels is not None:
        data["deterministicLevels"] = levels
        data["simplifiedKey"] = [
            f"LpNormV2/d={int(x != 0)},p=1,dt={x}/0,2/0,2" for x in levels
        ]
    return data


LEVEL_BUILD = [("_level0", [0]), ("_level1_2", [1, 2]), ("_level3", [3])]
COMPAT_BASENAMES = ["LpNormV2_fp32", "LpNormV2_fp32_deterministic"]


def write_level_build(directory, legacy=None):
    """Create a declared three-group build; ``legacy`` is the declared list."""
    kernels = Path(directory) / "bin/ascend950/lp_norm_v2"
    kernels.mkdir(parents=True)
    source = Path(directory) / "task.json"
    source.write_text(
        json.dumps(
            {
                "op_type": "LpNormV2",
                "op_list": [{"bin_filename": "LpNormV2_fp32"}],
            }
        )
    )
    for suffix, levels in LEVEL_BUILD:
        name = "LpNormV2_fp32" + suffix
        descriptor = {
            "binFileName": name,
            "binFileSuffix": ".o",
            "coreType": "VectorCore",
            "deterministicLevelGroups": [[0], [1, 2], [3]],
            "supportInfo": support(levels),
        }
        if legacy is not None:
            descriptor["legacyCompatibilityOutputs"] = legacy
        (kernels / (name + ".json")).write_text(json.dumps(descriptor))
    return kernels, Path(directory) / "bin", source


def write_legacy_descriptor(kernels, basename, mode, keys):
    data = support(None)
    data["simplifiedKey"] = keys
    if mode is not None:
        data["deterministic"] = mode
    (kernels / (basename + ".json")).write_text(
        json.dumps(
            {
                "binFileName": basename,
                "binFileSuffix": ".o",
                "coreType": "VectorCore",
                "supportInfo": data,
            }
        )
    )
    (kernels / (basename + ".o")).write_bytes(b"legacy boolean object")


class PackagingLevels(unittest.TestCase):
    def test_full_production_indexes_split_local_and_unify_global(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "bin"
            kernels = root / "ascend950/lp_norm_v2"
            config = root / "config/ascend950"
            kernels.mkdir(parents=True)
            config.mkdir(parents=True)
            source = Path(directory) / "task.json"
            source.write_text(
                json.dumps(
                    {
                        "op_type": "LpNormV2",
                        "op_list": [
                            {
                                "bin_filename": "LpNormV2_fp32",
                            }
                        ],
                    }
                )
            )
            for suffix, levels in [
                ("_level0", [0]),
                ("_level1_2", [1, 2]),
                ("_level3", [3]),
            ]:
                name = "LpNormV2_fp32" + suffix
                (kernels / (name + ".json")).write_text(
                    json.dumps(
                        {
                            "binFileName": name,
                            "binFileSuffix": ".o",
                            "coreType": "VectorCore",
                            "supportInfo": support(levels),
                        }
                    )
                )
            target = config / "lp_norm_v2_apt.json"
            operator_index.main(str(source), str(kernels) + "/", str(target), 0)
            global_index.gen_binary_info_config(str(root), "ascend950")
            op = json.loads(target.read_text())
            glob = json.loads((config / "binary_info_config.json").read_text())[
                "LpNormV2"
            ]
            # The per-op index keeps level products in a separate list.
            self.assertEqual(len(op["binList"]), 0)
            self.assertEqual(len(op["levelBinList"]), 3)
            self.assertTrue(
                all(",dt=" not in k for x in op["binList"] for k in x["simplifiedKey"])
            )
            self.assertEqual(
                {
                    k.split(",dt=")[1].split("/")[0]
                    for x in op["levelBinList"]
                    for k in x["simplifiedKey"]
                },
                {"0", "1", "2", "3"},
            )
            # The global index is one unified binaryList without a level list.
            self.assertNotIn("levelBinaryList", glob)
            self.assertEqual(len(glob["binaryList"]), 3)
            self.assertEqual(
                {
                    k.split(",dt=")[1].split("/")[0]
                    for x in glob["binaryList"]
                    for k in x["simplifiedKey"]
                },
                {"0", "1", "2", "3"},
            )
            self.assertEqual(len(glob["binaryList"][1]["simplifiedKey"]), 2)

    def test_two_groups_keep_each_dt_and_legacy_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "bin"
            kernels = root / "ascend950/lp_norm_v2"
            config = root / "config/ascend950"
            kernels.mkdir(parents=True)
            config.mkdir(parents=True)
            source = Path(directory) / "task.json"
            source.write_text(
                json.dumps(
                    {
                        "op_type": "LpNormV2",
                        "op_list": [{"bin_filename": "LpNormV2_fp32"}],
                    }
                )
            )
            for suffix, levels in [
                ("_level0_1_2", [0, 1, 2]),
                ("_level3", [3]),
            ]:
                name = "LpNormV2_fp32" + suffix
                (kernels / (name + ".json")).write_text(
                    json.dumps(
                        {
                            "binFileName": name,
                            "binFileSuffix": ".o",
                            "coreType": "VectorCore",
                            "deterministicLevelGroups": [[0, 1, 2], [3]],
                            "supportInfo": support(levels),
                        }
                    )
                )
            target = config / "lp_norm_v2_apt.json"
            operator_index.main(str(source), str(kernels) + "/", str(target), 0)
            global_index.gen_binary_info_config(str(root), "ascend950")
            op = json.loads(target.read_text())
            glob = json.loads((config / "binary_info_config.json").read_text())[
                "LpNormV2"
            ]
            # The per-op index keeps level products in a separate list.
            self.assertEqual(len(op["binList"]), 0)
            self.assertEqual(len(op["levelBinList"]), 2)
            shared = next(x for x in op["levelBinList"] if len(x["simplifiedKey"]) == 3)
            self.assertEqual(
                shared["simplifiedKey"], support([0, 1, 2])["simplifiedKey"]
            )
            # The global index is one unified binaryList without a level list.
            self.assertNotIn("levelBinaryList", glob)
            self.assertEqual(len(glob["binaryList"]), 2)
            shared = next(x for x in glob["binaryList"] if len(x["simplifiedKey"]) == 3)
            self.assertEqual(
                shared["simplifiedKey"], support([0, 1, 2])["simplifiedKey"]
            )
            (kernels / "LpNormV2_fp32_level3.json").unlink()
            with self.assertRaises(FileNotFoundError):
                operator_index.generate_operator_json_content(
                    str(source), str(kernels) + "/", {"binList": []}
                )

    def test_mixed_op_reconciles_legacy_and_appends_levels_unified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "bin"
            kernels = root / "ascend950/lp_norm_v2"
            config = root / "config/ascend950"
            kernels.mkdir(parents=True)
            config.mkdir(parents=True)
            legacy_name = "LpNormV2_fp32"
            level_name = "LpNormV2_fp32_level0"
            for name, sup in ((legacy_name, support(None)), (level_name, support([0]))):
                (kernels / (name + ".json")).write_text(
                    json.dumps(
                        {
                            "binFileName": name,
                            "binFileSuffix": ".o",
                            "coreType": "VectorCore",
                            "supportInfo": sup,
                        }
                    )
                )
            legacy_entry = dict(support(None))
            legacy_entry["binInfo"] = {
                "jsonFilePath": f"ascend950/lp_norm_v2/{legacy_name}.json"
            }
            # Same jsonPath with a different simplifiedKey mirrors the dtype
            # reuse entries binary_dtype_reuse writes into the per-op config.
            legacy_alias = dict(legacy_entry)
            legacy_alias["simplifiedKey"] = ["LpNormV2/d=0,p=1/1,2/0,2"]
            level_entry = dict(support([0]))
            level_entry["binInfo"] = {
                "jsonFilePath": f"ascend950/lp_norm_v2/{level_name}.json"
            }
            level_extra = dict(level_entry)
            level_extra["simplifiedKey"] = ["LpNormV2/d=0,p=1,dt=0,alias=1/0,2/0,2"]
            # The per-op config json must be named after the op dir for
            # modify_binary_list_with_config to pick it up.
            (config / "lp_norm_v2.json").write_text(
                json.dumps(
                    {
                        "binList": [legacy_entry, legacy_alias],
                        "levelBinList": [level_entry, level_extra],
                    }
                )
            )
            global_index.gen_binary_info_config(str(root), "ascend950")
            glob = json.loads((config / "binary_info_config.json").read_text())[
                "LpNormV2"
            ]
            # One unified list: legacy entries keep their dtype reuse
            # reconciliation, then the level entries follow. gen_output_json.py
            # never writes alias entries for level products, so the extra
            # levelBinList entry must not leak into the unified binaryList.
            self.assertNotIn("levelBinaryList", glob)
            self.assertEqual(
                [x["simplifiedKey"] for x in glob["binaryList"]],
                [
                    support(None)["simplifiedKey"],
                    ["LpNormV2/d=0,p=1/1,2/0,2"],
                    support([0])["simplifiedKey"],
                ],
            )

    def test_incomplete_split_fails_instead_of_packaging_partial(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "task.json"
            source.write_text(
                json.dumps(
                    {
                        "op_type": "LpNormV2",
                        "op_list": [
                            {
                                "bin_filename": "LpNormV2_fp32",
                            }
                        ],
                    }
                )
            )
            # A discovered level output proves this is a split task; missing
            # remaining groups/legacy entries must fail without a config flag.
            (Path(d) / "LpNormV2_fp32_level0.json").write_text("{}")
            with self.assertRaises(FileNotFoundError):
                operator_index.generate_operator_json_content(
                    str(source), d + "/", {"binList": []}
                )

    def test_declared_groups_reject_missing_outputs_without_level_files(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "task.json"
            source.write_text(
                json.dumps(
                    {
                        "op_type": "LpNormV2",
                        "op_list": [{"bin_filename": "LpNormV2_fp32"}],
                    }
                )
            )
            # Even if all level outputs are missing, the first descriptor records
            # that groups were declared; packaging must not silently accept it.
            (Path(d) / "LpNormV2_fp32.json").write_text(
                json.dumps({"deterministicLevelGroups": [[0], [1, 2], [3]]})
            )
            with self.assertRaises(FileNotFoundError):
                operator_index.generate_operator_json_content(
                    str(source), d + "/", {"binList": []}
                )

    def test_level_output_with_mismatched_levels_fails(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "task.json"
            source.write_text(
                json.dumps(
                    {
                        "op_type": "LpNormV2",
                        "op_list": [{"bin_filename": "LpNormV2_fp32"}],
                    }
                )
            )
            # The level0 product declaring [3] contradicts its own file group;
            # packaging must reject it instead of indexing wrong level data.
            for suffix, levels in [
                ("_level0", [3]),
                ("_level1_2", [1, 2]),
                ("_level3", [3]),
            ]:
                name = "LpNormV2_fp32" + suffix
                (Path(d) / (name + ".json")).write_text(
                    json.dumps(
                        {
                            "binFileName": name,
                            "binFileSuffix": ".o",
                            "coreType": "VectorCore",
                            "supportInfo": support(levels),
                        }
                    )
                )
            with self.assertRaises(ValueError):
                operator_index.generate_operator_json_content(
                    str(source), d + "/", {"binList": []}
                )

    def test_level_output_without_levels_fails_instead_of_legacy_bin(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "task.json"
            source.write_text(
                json.dumps(
                    {
                        "op_type": "LpNormV2",
                        "op_list": [{"bin_filename": "LpNormV2_fp32"}],
                    }
                )
            )
            # A confirmed level build must not let a product missing
            # supportInfo.deterministicLevels fall back to the legacy binList.
            for suffix, levels in [
                ("_level0", None),
                ("_level1_2", [1, 2]),
                ("_level3", [3]),
            ]:
                name = "LpNormV2_fp32" + suffix
                (Path(d) / (name + ".json")).write_text(
                    json.dumps(
                        {
                            "binFileName": name,
                            "binFileSuffix": ".o",
                            "coreType": "VectorCore",
                            "supportInfo": support(levels),
                        }
                    )
                )
            with self.assertRaises(ValueError):
                operator_index.generate_operator_json_content(
                    str(source), d + "/", {"binList": []}
                )

    def test_other_legal_groups_keep_legacy_packaging(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "task.json"
            source.write_text(
                json.dumps(
                    {
                        "op_type": "LpNormV2",
                        "op_list": [{"bin_filename": "LpNormV2_fp32"}],
                    }
                )
            )
            (Path(d) / "LpNormV2_fp32.json").write_text(
                json.dumps(
                    {"deterministicLevelGroups": [[3]], "supportInfo": support(None)}
                )
            )
            result = {"binList": []}
            operator_index.generate_operator_json_content(str(source), d + "/", result)
            self.assertEqual(len(result["binList"]), 1)
            self.assertNotIn("levelBinList", result)

    def test_index_selection_does_not_validate_simplified_keys(self):
        variants = []
        data = support([1, 2])
        data["simplifiedKey"] = data["simplifiedKey"][:1]
        variants.append(data)
        data = support([0])
        data["simplifiedKey"][0] = data["simplifiedKey"][0].replace("d=0", "d=1")
        variants.append(data)
        data = support([1])
        del data["deterministicLevels"]
        variants.append(data)
        data = support([1])
        data["simplifiedKey"][0] = data["simplifiedKey"][0].replace(",dt=1", ",l=1")
        variants.append(data)
        for data in variants:
            with self.subTest(data=data):
                has_levels = "deterministicLevels" in data
                self.assertEqual(
                    index_list_name(copy.deepcopy(data), "binList"),
                    "levelBinList" if has_levels else "binList",
                )
                # The global index stays one unified binaryList.
                self.assertEqual(
                    index_list_name(copy.deepcopy(data), "binaryList"), "binaryList"
                )

    def test_alternate_generator_splits_local_and_unifies_global(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "util"))
        import ascendc_ops_config as alternate

        config = {"binary_info_config.json": {}}
        for levels in (None, [0], [1, 2], [3]):
            info = support(levels)
            alternate.add_simplified_config(
                "LpNormV2", info, 2, None, "ascend950/lp_norm_v2/test.o", config
            )
            alternate.add_op_config("lp_norm_v2_apt", info, config)
        # The per-op index isolates level products in levelBinList.
        self.assertEqual(len(config["lp_norm_v2_apt"]["binList"]), 1)
        self.assertEqual(len(config["lp_norm_v2_apt"]["levelBinList"]), 3)
        # The global index is one unified binaryList without a level list.
        self.assertNotIn(
            "levelBinaryList", config["binary_info_config.json"]["LpNormV2"]
        )
        self.assertEqual(
            len(config["binary_info_config.json"]["LpNormV2"]["binaryList"]), 4
        )

    def test_legacy_unchanged(self):
        self.assertEqual(index_list_name(support(), "binList"), "binList")
        self.assertEqual(index_list_name(support([0]), "binaryList"), "binaryList")


class LegacyCompatibility(unittest.TestCase):
    def run_generate(self, kernels, source):
        result = {"binList": []}
        operator_index.generate_operator_json_content(
            str(source), str(kernels) + "/", result
        )
        return result

    def test_declared_legacy_compatibility_records_both_lists(self):
        with tempfile.TemporaryDirectory() as directory:
            kernels, root, source = write_level_build(
                directory, legacy=COMPAT_BASENAMES
            )
            write_legacy_descriptor(
                kernels, COMPAT_BASENAMES[0], "false", ["LpNormV2/d=0,p=1/0,2/0,2"]
            )
            write_legacy_descriptor(
                kernels, COMPAT_BASENAMES[1], "true", ["LpNormV2/d=1,p=1/0,2/0,2"]
            )
            config = root / "config/ascend950"
            config.mkdir(parents=True)
            target = config / "lp_norm_v2_apt.json"
            operator_index.main(str(source), str(kernels) + "/", str(target), 0)
            global_index.gen_binary_info_config(str(root), "ascend950")
            op = json.loads(target.read_text())
            glob = json.loads((config / "binary_info_config.json").read_text())[
                "LpNormV2"
            ]
            self.assertEqual(len(op["levelBinList"]), 3)
            self.assertEqual(len(op["binList"]), 2)
            # The global index unifies both: legacy entries first, then levels.
            self.assertNotIn("levelBinaryList", glob)
            self.assertEqual(len(glob["binaryList"]), 5)
            for entry in op["binList"]:
                self.assertNotIn("deterministicLevels", entry)
                self.assertTrue(
                    all(",dt=" not in key for key in entry["simplifiedKey"])
                )
            self.assertEqual(
                {
                    entry["binPath"].rsplit("/", 1)[-1]
                    for entry in glob["binaryList"][:2]
                },
                {"LpNormV2_fp32.o", "LpNormV2_fp32_deterministic.o"},
            )

    def test_confirmed_ignore_single_legacy_object_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            kernels, _, source = write_level_build(directory, legacy=["LpNormV2_fp32"])
            write_legacy_descriptor(
                kernels,
                "LpNormV2_fp32",
                "ignore",
                ["LpNormV2/d=0,p=1/0,2/0,2", "LpNormV2/d=1,p=1/0,2/0,2"],
            )
            result = self.run_generate(kernels, source)
            self.assertEqual(len(result["binList"]), 1)
            self.assertEqual(len(result["levelBinList"]), 3)

    def test_legacy_objects_without_mode_field_cover_boolean_via_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            kernels, _, source = write_level_build(directory, legacy=COMPAT_BASENAMES)
            write_legacy_descriptor(
                kernels, COMPAT_BASENAMES[0], None, ["LpNormV2/d=0,p=1/0,2/0,2"]
            )
            write_legacy_descriptor(
                kernels, COMPAT_BASENAMES[1], None, ["LpNormV2/d=1,p=1/0,2/0,2"]
            )
            result = self.run_generate(kernels, source)
            self.assertEqual(len(result["binList"]), 2)
            self.assertEqual(len(result["levelBinList"]), 3)

    def test_inconsistent_legacy_declarations_are_rejected(self):
        for scenario in ("conflicting", "partial"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as d:
                legacy = ["LpNormV2_fp32"] if scenario == "conflicting" else None
                kernels, _, source = write_level_build(d, legacy=legacy)
                path = kernels / (
                    "LpNormV2_fp32_level1_2.json"
                    if scenario == "conflicting"
                    else "LpNormV2_fp32_level0.json"
                )
                data = json.loads(path.read_text())
                data["legacyCompatibilityOutputs"] = COMPAT_BASENAMES
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    self.run_generate(kernels, source)

    def test_missing_legacy_outputs_are_rejected(self):
        for missing in ("LpNormV2_fp32.o", "LpNormV2_fp32_deterministic.json"):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as d:
                kernels, _, source = write_level_build(d, legacy=COMPAT_BASENAMES)
                write_legacy_descriptor(
                    kernels, COMPAT_BASENAMES[0], "false", ["LpNormV2/d=0,p=1/0,2/0,2"]
                )
                write_legacy_descriptor(
                    kernels, COMPAT_BASENAMES[1], "true", ["LpNormV2/d=1,p=1/0,2/0,2"]
                )
                (kernels / missing).unlink()
                with self.assertRaises(FileNotFoundError):
                    self.run_generate(kernels, source)

    def test_legacy_descriptor_with_level_metadata_is_rejected(self):
        for scenario in ("levels", "key", "groups"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as d:
                kernels, _, source = write_level_build(d, legacy=["LpNormV2_fp32"])
                write_legacy_descriptor(
                    kernels, "LpNormV2_fp32", "false", ["LpNormV2/d=0,p=1/0,2/0,2"]
                )
                path = kernels / "LpNormV2_fp32.json"
                data = json.loads(path.read_text())
                if scenario == "levels":
                    data["supportInfo"]["deterministicLevels"] = [0]
                elif scenario == "key":
                    data["supportInfo"]["simplifiedKey"] = [
                        "LpNormV2/d=1,p=1,dt=3/0,2/0,2"
                    ]
                else:
                    data["deterministicLevelGroups"] = [[0], [1, 2], [3]]
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    self.run_generate(kernels, source)

    def test_legacy_outputs_without_both_boolean_modes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            kernels, _, source = write_level_build(directory, legacy=["LpNormV2_fp32"])
            write_legacy_descriptor(
                kernels, "LpNormV2_fp32", "false", ["LpNormV2/d=0,p=1/0,2/0,2"]
            )
            with self.assertRaises(ValueError):
                self.run_generate(kernels, source)


if __name__ == "__main__":
    unittest.main()
