# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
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
from binary_util.deterministic_levels import (
    finalize_binary_list,
    index_list_name,
    is_level_entry,
    validate_operator_index,
)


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
    def test_local_dual_lists_and_global_unified_list(self):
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
            legacy = support()
            legacy["deterministic"] = "ignore"
            legacy["simplifiedKey"] = [
                f"LpNormV2/d={mode},p=1/0,2/0,2" for mode in (0, 1)
            ]
            (kernels / "LpNormV2_fp32.json").write_text(
                json.dumps(
                    {
                        "binFileName": "LpNormV2_fp32",
                        "binFileSuffix": ".o",
                        "coreType": "VectorCore",
                        "supportInfo": legacy,
                    }
                )
            )
            (kernels / "LpNormV2_fp32.o").write_bytes(b"fixture")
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
            self.assertEqual(len(op["binList"]), 1)
            self.assertEqual(len(op["binListWithLoadPriority"]), 3)
            self.assertTrue(all(not is_level_entry(x) for x in op["binList"]))
            self.assertTrue(
                all(is_level_entry(x) for x in op["binListWithLoadPriority"])
            )
            self.assertEqual(
                [
                    sorted(
                        {
                            int(key.split(",dt=")[1].split("/")[0])
                            for key in entry["simplifiedKey"]
                        }
                    )
                    for entry in op["binListWithLoadPriority"]
                ],
                [[0], [1, 2], [3]],
            )
            self.assertEqual(op["binList"][0]["deterministic"], "ignore")
            self.assertNotIn("deterministicLevelBinInfo", op["binList"][0])
            for data, name in [(glob, "binaryList")]:
                self.assertNotIn("levelBinaryList", data)
                self.assertNotIn("binListWithLoadPriority", data)
                entries = data[name]
                legacy = [x for x in entries if not is_level_entry(x)]
                grades = [x for x in entries if is_level_entry(x)]
                self.assertEqual(len(legacy), 1)
                self.assertEqual(len(grades), 3)
                self.assertEqual(entries, legacy + grades)
                self.assertTrue(
                    all(",dt=" not in k for x in legacy for k in x["simplifiedKey"])
                )
                self.assertEqual(
                    {
                        k.split(",dt=")[1].split("/")[0]
                        for x in grades
                        for k in x["simplifiedKey"]
                    },
                    {"0", "1", "2", "3"},
                )
                self.assertEqual(
                    sorted(len(x["simplifiedKey"]) for x in grades), [1, 1, 2]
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
            # One level output exists while the other group outputs are
            # missing; packaging must fail.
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
            # Groups are declared while all level outputs are missing;
            # packaging must fail.
            (Path(d) / "LpNormV2_fp32.json").write_text(
                json.dumps({"deterministicLevelGroups": [[0], [1, 2], [3]]})
            )
            with self.assertRaises(FileNotFoundError):
                operator_index.generate_operator_json_content(
                    str(source), d + "/", {"binList": []}
                )

    def test_unsupported_groups_are_rejected(self):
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
            with self.assertRaisesRegex(
                ValueError, "Unsupported deterministic level layout"
            ):
                operator_index.generate_operator_json_content(
                    str(source), d + "/", result
                )

    def test_obsolete_level_output_name_is_rejected(self):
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
            (Path(d) / "LpNormV2_fp32_level0_1_2.json").write_text("{}")
            with self.assertRaisesRegex(
                ValueError, "Unsupported deterministic level output layout"
            ):
                operator_index.generate_operator_json_content(
                    str(source), d + "/", {"binList": []}
                )

    def test_obsolete_declared_layout_is_rejected(self):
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
                json.dumps({"deterministicLevelGroups": [[0, 1, 2], [3]]})
            )
            with self.assertRaisesRegex(
                ValueError, "Unsupported deterministic level layout"
            ):
                operator_index.generate_operator_json_content(
                    str(source), d + "/", {"binList": []}
                )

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

    def test_alternate_generator_unifies_only_global_list(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "util"))
        import ascendc_ops_config as alternate

        config = {"binary_info_config.json": {}}
        for levels in (None, [0], [1, 2], [3]):
            info = support(levels)
            if levels is None:
                info["simplifiedKey"] = [
                    f"LpNormV2/d={mode},p=1/0,2/0,2" for mode in (0, 1)
                ]
            alternate.add_simplified_config(
                "LpNormV2", info, 2, None, "ascend950/lp_norm_v2/test.o", config
            )
            alternate.add_op_config("lp_norm_v2_apt", info, config)
        local = config["lp_norm_v2_apt"]
        self.assertEqual(len(local["binList"]), 1)
        self.assertEqual(len(local["binListWithLoadPriority"]), 3)
        self.assertTrue(all(not is_level_entry(x) for x in local["binList"]))
        self.assertTrue(
            all(is_level_entry(x) for x in local["binListWithLoadPriority"])
        )
        for data, name in [
            (config["binary_info_config.json"]["LpNormV2"], "binaryList"),
        ]:
            # These APIs collect intermediates; gen_all_config finalizes them.
            self.assertEqual(len(data[name]), 4)
            self.assertEqual(sum(is_level_entry(x) for x in data[name]), 3)
            self.assertNotIn("binListWithLoadPriority", data)
            self.assertNotIn("levelBinaryList", data)

    def test_local_lists_keep_separation_without_changing_layout(self):
        legacy = support()
        legacy["simplifiedKey"] += ["LpNormV2/d=1,p=1/0,2/0,2"]
        config = {
            "binList": [legacy],
            "binListWithLoadPriority": [support([3]), support([0])],
        }
        before = copy.deepcopy(config)
        validate_operator_index(config)
        self.assertEqual(config, before)
        self.assertEqual(
            index_list_name(support([3]), "binList"), "binListWithLoadPriority"
        )
        self.assertEqual(index_list_name(support([3]), "binaryList"), "binaryList")

    def test_local_lists_reject_contamination_and_invalid_types(self):
        for config in (
            {"binList": [support([3])], "binListWithLoadPriority": []},
            {"binList": [support()], "binListWithLoadPriority": [support()]},
            {"binList": {}, "binListWithLoadPriority": []},
            {"binList": [], "binListWithLoadPriority": {}},
            {"binList": [support([3])]},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_operator_index(config)

    def test_local_legacy_only_preserves_existing_order(self):
        config = {"binList": [support(), support()]}
        before = copy.deepcopy(config)
        validate_operator_index(config)
        self.assertEqual(config, before)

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
        self.assertEqual(len(op["binList"]), 2)
        self.assertEqual(len(op["binListWithLoadPriority"]), 3)
        self.assertTrue(all(not is_level_entry(x) for x in op["binList"]))
        self.assertTrue(all(is_level_entry(x) for x in op["binListWithLoadPriority"]))
        self.assertEqual(
            [entry["deterministic"] for entry in op["binList"]], ["false", "true"]
        )
        for entry in op["binList"] + op["binListWithLoadPriority"]:
            self.assertNotIn("deterministicLevelBinInfo", entry)
        for data, name in [(glob, "binaryList")]:
            entries = data[name]
            legacy = [x for x in entries if not is_level_entry(x)]
            grades = [x for x in entries if is_level_entry(x)]
            self.assertEqual(len(legacy), 2)
            self.assertEqual(len(grades), 3)
            self.assertEqual(entries, legacy + grades)
            self.assertNotIn("binListWithLoadPriority", data)
            self.assertNotIn("levelBinaryList", data)
            self.assertTrue(
                all(
                    ",dt=" not in key
                    for item in legacy
                    for key in item["simplifiedKey"]
                )
            )
            self.assertEqual(
                {
                    int(key.split(",dt=")[1].split("/")[0])
                    for item in grades
                    for key in item["simplifiedKey"]
                },
                {0, 1, 2, 3},
            )
            self.assertEqual(
                {
                    key.split("/", 2)[1]
                    for item in legacy
                    for key in item["simplifiedKey"]
                },
                {"d=0,p=1", "d=1,p=1"},
            )

    def test_one_ignore_legacy_object_covers_both_boolean_modes(self):
        self.levels(["LpNormV2_fp32"])
        self.descriptor("LpNormV2_fp32", flag="ignore")
        op, glob = self.package()
        self.assertEqual(len(op["binList"]), 1)
        self.assertEqual(len(op["binListWithLoadPriority"]), 3)
        self.assertEqual(op["binList"][0]["deterministic"], "ignore")
        self.assertEqual(len(op["binList"][0]["simplifiedKey"]), 2)
        self.assertNotIn("deterministicLevelBinInfo", op["binList"][0])
        self.assertEqual(
            [
                sorted(
                    {
                        int(key.split(",dt=")[1].split("/")[0])
                        for key in entry["simplifiedKey"]
                    }
                )
                for entry in op["binListWithLoadPriority"]
            ],
            [[0], [1, 2], [3]],
        )
        for entries in (glob["binaryList"],):
            self.assertEqual(len(entries), 4)
            self.assertEqual(sum(not is_level_entry(x) for x in entries), 1)
            self.assertFalse(is_level_entry(entries[0]))
            self.assertEqual(len(entries[0]["simplifiedKey"]), 2)

    def test_published_indexes_omit_compiler_metadata_and_preserve_descriptors(self):
        self.levels(["LpNormV2_fp32"])
        self.descriptor("LpNormV2_fp32", flag="ignore")
        for path in self.kernels.glob("*_level*.json"):
            data = json.loads(path.read_text())
            data["deterministicLevelGroups"] = [[0], [1, 2], [3]]
            data["supportInfo"]["deterministicLevelGroups"] = [[0], [1, 2], [3]]
            data["supportInfo"]["legacyCompatibilityOutputs"] = ["LpNormV2_fp32"]
            path.write_text(json.dumps(data))
        before = {path: path.read_bytes() for path in self.kernels.iterdir()}
        op, glob = self.package()

        def check(value, local=False):
            if isinstance(value, dict):
                self.assertTrue(
                    {
                        "deterministicLevelGroups",
                        "legacyCompatibilityOutputs",
                    }.isdisjoint(value)
                )
                if not local:
                    self.assertNotIn("deterministicLevels", value)
                for item in value.values():
                    check(item, local)
            elif isinstance(value, list):
                for item in value:
                    check(item, local)

        check(op, local=True)
        check(glob)
        self.assertEqual(len(op["binList"]), 1)
        self.assertEqual(len(op["binListWithLoadPriority"]), 3)
        self.assertEqual(len(glob["binaryList"]), 4)
        self.assertEqual(
            [entry["deterministicLevels"] for entry in op["binListWithLoadPriority"]],
            [[0], [1, 2], [3]],
        )
        self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_alternate_publication_omits_compiler_metadata(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "util"))
        import ascendc_ops_config as alternate

        self.levels(["LpNormV2_fp32"])
        self.descriptor("LpNormV2_fp32", flag="ignore")
        alternate.gen_all_config(
            str(self.root / "ascend950"), "ascend950", str(self.config), False
        )
        local = json.loads((self.config / "lp_norm_v2.json").read_text())
        glob = json.loads((self.config / "binary_info_config.json").read_text())
        self.assertEqual(len(local["binList"]), 1)
        self.assertEqual(len(local["binListWithLoadPriority"]), 3)
        self.assertEqual(len(glob["LpNormV2"]["binaryList"]), 4)
        self.assertEqual(
            [
                entry["deterministicLevels"]
                for entry in local["binListWithLoadPriority"]
            ],
            [[0], [1, 2], [3]],
        )
        for field in (
            "deterministicLevelGroups",
            "legacyCompatibilityOutputs",
        ):
            self.assertNotIn('"' + field + '"', json.dumps(local))
            self.assertNotIn('"' + field + '"', json.dumps(glob))
        self.assertNotIn("deterministicLevels", json.dumps(glob))
        self.assertEqual(
            {
                int(key.split(",dt=")[1].split("/")[0])
                for entry in local["binListWithLoadPriority"]
                for key in entry["simplifiedKey"]
            },
            {0, 1, 2, 3},
        )
        for path in self.kernels.glob("*_level*.json"):
            self.assertIn(
                "deterministicLevels", json.loads(path.read_text())["supportInfo"]
            )

    def test_repeated_local_production_is_idempotent(self):
        self.levels(["LpNormV2_fp32"])
        self.descriptor("LpNormV2_fp32", flag="ignore")
        target = self.config / "lp_norm_v2_apt.json"
        operator_index.main(str(self.task), str(self.kernels) + "/", str(target), 0)
        before = json.loads(target.read_text())
        operator_index.main(str(self.task), str(self.kernels) + "/", str(target), 0)
        self.assertEqual(json.loads(target.read_text()), before)

    def test_missing_legacy_object_rejects_partial_new_package(self):
        self.levels(["LpNormV2_fp32"])
        self.descriptor("LpNormV2_fp32")
        (self.kernels / "LpNormV2_fp32.o").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing legacy"):
            self.package()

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


class GlobalUnifiedListOrder(unittest.TestCase):
    def entry(self, levels=None):
        value = support(levels)
        value["coreType"] = 2
        if levels is None:
            value["simplifiedKey"] = [
                f"LpNormV2/d={mode},p=1/0,2/0,2" for mode in (0, 1)
            ]
        return value

    def test_grade_first_is_stably_partitioned_without_mutating_input(self):
        legacy1, legacy2 = self.entry(), self.entry()
        grades = [self.entry([3]), self.entry([0]), self.entry([1, 2])]
        entries = [grades[0], legacy1, grades[1], legacy2, grades[2]]
        before = copy.deepcopy(entries)
        self.assertEqual(finalize_binary_list(entries), [legacy1, legacy2] + grades)
        self.assertEqual(entries, before)

    def test_level_metadata_must_stay_canonical_in_unified_list(self):
        legacy = self.entry()
        conflicting = self.entry([3])
        conflicting["simplifiedKey"] = ["LpNormV2/d=0,p=1,dt=3/0,2/0,2"]
        with self.assertRaisesRegex(ValueError, "Conflicting boolean"):
            finalize_binary_list([legacy, conflicting])
        mismatched = self.entry([3])
        mismatched["deterministicLevels"] = [1]
        with self.assertRaisesRegex(ValueError, "must agree"):
            finalize_binary_list([legacy, mismatched])
        mixed = self.entry()
        mixed["deterministicLevels"] = [1, 2]
        mixed["simplifiedKey"] = [
            "LpNormV2/d=1,p=1,dt=1/0,2/0,2",
            "LpNormV2/d=1,p=1/0,2/0,2",
        ]
        with self.assertRaisesRegex(ValueError, "canonical d,p,dt"):
            finalize_binary_list([mixed])

    def test_opaque_custom_tail_dt_is_not_a_level_declaration(self):
        legacy = self.entry()
        legacy["simplifiedKey"] = ["LpNormV2/d=1,p=1/custom,dt=3/tail"]
        self.assertFalse(is_level_entry(legacy))
        self.assertEqual(index_list_name(legacy, "binaryList"), "binaryList")
        self.assertEqual(finalize_binary_list([legacy]), [legacy])


if __name__ == "__main__":
    unittest.main()
