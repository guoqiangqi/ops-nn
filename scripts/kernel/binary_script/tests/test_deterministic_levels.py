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


class PackagingLevels(unittest.TestCase):
    def test_full_production_indexes_keep_legacy_separate(self):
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
            for data, old, new in [
                (op, "binList", "levelBinList"),
                (glob, "binaryList", "levelBinaryList"),
            ]:
                self.assertEqual(len(data[old]), 0)
                self.assertEqual(len(data[new]), 3)
                self.assertTrue(
                    all(",dt=" not in k for x in data[old] for k in x["simplifiedKey"])
                )
                self.assertEqual(
                    {
                        k.split(",dt=")[1].split("/")[0]
                        for x in data[new]
                        for k in x["simplifiedKey"]
                    },
                    {"0", "1", "2", "3"},
                )
            self.assertEqual(len(glob["levelBinaryList"][1]["simplifiedKey"]), 2)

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

    def test_conflicting_or_incomplete_dt_is_rejected(self):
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
            with self.subTest(data=data), self.assertRaises(ValueError):
                index_list_name(copy.deepcopy(data), "binaryList")

    def test_alternate_index_generator_also_isolates_levels(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "util"))
        import ascendc_ops_config as alternate

        config = {"binary_info_config.json": {}}
        for levels in (None, [0], [1, 2], [3]):
            info = support(levels)
            alternate.add_simplified_config(
                "LpNormV2", info, 2, None, "ascend950/lp_norm_v2/test.o", config
            )
            alternate.add_op_config("lp_norm_v2_apt", info, config)
        self.assertEqual(len(config["lp_norm_v2_apt"]["binList"]), 1)
        self.assertEqual(len(config["lp_norm_v2_apt"]["levelBinList"]), 3)
        self.assertEqual(
            len(config["binary_info_config.json"]["LpNormV2"]["binaryList"]), 1
        )
        self.assertEqual(
            len(config["binary_info_config.json"]["LpNormV2"]["levelBinaryList"]), 3
        )

    def test_legacy_unchanged(self):
        self.assertEqual(index_list_name(support(), "binList"), "binList")


class LegacyCompatibilityPackage(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "bin"
        self.kernels = self.root / "ascend950/lp_norm_v2"
        self.config = self.root / "config/ascend950"
        self.kernels.mkdir(parents=True)
        self.config.mkdir(parents=True)
        self.task = Path(self.directory.name) / "task.json"
        self.task.write_text(
            json.dumps(
                {"op_type": "LpNormV2", "op_list": [{"bin_filename": "LpNormV2_fp32"}]}
            )
        )

    def descriptor(self, name, levels=None, flag="ignore", required=None):
        info = support(levels)
        info["deterministic"] = flag
        if levels is None:
            modes = (0, 1) if flag == "ignore" else (int(flag == "true"),)
            info["simplifiedKey"] = [f"LpNormV2/d={mode},p=1/0,2/0,2" for mode in modes]
        value = {
            "binFileName": name,
            "binFileSuffix": ".o",
            "coreType": "VectorCore",
            "supportInfo": info,
        }
        if required is not None:
            value["legacyCompatibilityOutputs"] = required
        (self.kernels / (name + ".json")).write_text(json.dumps(value))
        # Descriptor-level integration fixture; this is not device machine code.
        (self.kernels / (name + ".o")).write_bytes(b"fixture")

    def levels(self, required):
        for suffix, group in [("level0", [0]), ("level1_2", [1, 2]), ("level3", [3])]:
            self.descriptor(
                "LpNormV2_fp32_" + suffix,
                group,
                "false" if group == [0] else "true",
                required,
            )

    def package(self):
        target = self.config / "lp_norm_v2_apt.json"
        operator_index.main(str(self.task), str(self.kernels) + "/", str(target), 0)
        global_index.gen_binary_info_config(str(self.root), "ascend950")
        return json.loads(target.read_text()), json.loads(
            (self.config / "binary_info_config.json").read_text()
        )["LpNormV2"]

    def test_dual_protocol_package_for_old_and_new_consumers(self):
        required = ["LpNormV2_fp32", "LpNormV2_fp32_deterministic"]
        self.levels(required)
        self.descriptor(required[0], flag="false")
        self.descriptor(required[1], flag="true")
        op, glob = self.package()
        for data, old, new in [
            (op, "binList", "levelBinList"),
            (glob, "binaryList", "levelBinaryList"),
        ]:
            self.assertEqual(len(data[old]), 2)
            self.assertEqual(len(data[new]), 3)
            self.assertTrue(
                all(
                    ",dt=" not in key
                    for item in data[old]
                    for key in item["simplifiedKey"]
                )
            )
            self.assertEqual(
                {
                    int(key.split(",dt=")[1].split("/")[0])
                    for item in data[new]
                    for key in item["simplifiedKey"]
                },
                {0, 1, 2, 3},
            )
            self.assertEqual(
                {
                    key.split("/", 2)[1]
                    for item in data[old]
                    for key in item["simplifiedKey"]
                },
                {"d=0,p=1", "d=1,p=1"},
            )

    def test_one_ignore_legacy_object_covers_both_boolean_modes(self):
        self.levels(["LpNormV2_fp32"])
        self.descriptor("LpNormV2_fp32", flag="ignore")
        op, glob = self.package()
        self.assertEqual(len(op["binList"]), 1)
        self.assertEqual(len(glob["binaryList"]), 1)
        self.assertEqual(len(glob["binaryList"][0]["simplifiedKey"]), 2)

    def test_missing_legacy_object_rejects_partial_new_package(self):
        self.levels(["LpNormV2_fp32"])
        self.descriptor("LpNormV2_fp32")
        (self.kernels / "LpNormV2_fp32.o").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing legacy"):
            self.package()

    def test_global_index_cannot_bypass_missing_legacy_check(self):
        self.levels(["LpNormV2_fp32"])
        with self.assertRaisesRegex(FileNotFoundError, "Missing legacy"):
            global_index.gen_binary_info_config(str(self.root), "ascend950")

    def test_legacy_must_cover_true_and_false(self):
        self.levels(["LpNormV2_fp32"])
        self.descriptor("LpNormV2_fp32", flag="false")
        with self.assertRaisesRegex(ValueError, "both boolean"):
            self.package()

    def test_legacy_descriptor_cannot_contain_level_metadata(self):
        self.levels(["LpNormV2_fp32"])
        self.descriptor("LpNormV2_fp32", [0])
        with self.assertRaisesRegex(ValueError, "deterministicLevels"):
            self.package()

    def test_legacy_key_cannot_contain_dt(self):
        self.levels(["LpNormV2_fp32"])
        self.descriptor("LpNormV2_fp32")
        target = self.kernels / "LpNormV2_fp32.json"
        value = json.loads(target.read_text())
        value["supportInfo"]["simplifiedKey"] = ["LpNormV2/d=0,p=1,dt=0/0,2/0,2"]
        target.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "contains dt"):
            self.package()


if __name__ == "__main__":
    unittest.main()
