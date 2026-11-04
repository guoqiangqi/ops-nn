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
from binary_util.deterministic_levels import (
    finalize_binary_list,
    index_list_name,
    is_level_entry,
    validate_operator_index,
    finalize_operator_index,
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
    def test_global_unified_list_preserves_local_separate_lists(self):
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
            self.assertEqual(len(op["binList"]), 2)
            self.assertNotIn("levelBinList", op)
            self.assertTrue(all(not is_level_entry(x) for x in op["binList"]))
            self.assertEqual(op["binList"][0]["deterministic"], "false")
            self.assertEqual(
                [
                    child["levels"]
                    for child in op["binList"][1]["deterministicLevelBinInfo"]
                ],
                [[1, 2], [3]],
            )
            for data, name in [(glob, "binaryList")]:
                self.assertNotIn("levelBinaryList", data)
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
        self.assertEqual(len(local["levelBinList"]), 3)
        self.assertTrue(all(not is_level_entry(x) for x in local["binList"]))
        self.assertTrue(all(is_level_entry(x) for x in local["levelBinList"]))
        for data, name in [
            (config["binary_info_config.json"]["LpNormV2"], "binaryList"),
        ]:
            # These APIs collect intermediates; gen_all_config finalizes them.
            self.assertEqual(len(data[name]), 4)
            self.assertEqual(sum(is_level_entry(x) for x in data[name]), 3)
            self.assertNotIn("levelBinList", data)
            self.assertNotIn("levelBinaryList", data)

    def test_local_lists_validate_companions_without_changing_layout(self):
        legacy = support()
        legacy["simplifiedKey"] += ["LpNormV2/d=1,p=1/0,2/0,2"]
        config = {"binList": [legacy], "levelBinList": [support([3]), support([0])]}
        before = copy.deepcopy(config)
        validate_operator_index(config)
        self.assertEqual(config, before)
        self.assertEqual(index_list_name(support([3]), "binList"), "levelBinList")
        self.assertEqual(index_list_name(support([3]), "binaryList"), "binaryList")

    def test_local_lists_reject_missing_or_incompatible_legacy(self):
        platform_legacy = support()
        platform_legacy["simplifiedKey"] = ["LpNormV2/d=1,p=1/0,2/0,2"]
        platform_legacy["coreType"] = 1
        for legacy in ([], [support()], [platform_legacy]):
            with (
                self.subTest(legacy=legacy),
                self.assertRaisesRegex(ValueError, "companion"),
            ):
                validate_operator_index(
                    {"binList": legacy, "levelBinList": [support([3])]}
                )
        legacy = support()
        legacy["simplifiedKey"] = ["LpNormV2/d=1,p=1/1,2/1,2"]
        with self.assertRaisesRegex(ValueError, "companion"):
            validate_operator_index(
                {"binList": [legacy], "levelBinList": [support([3])]}
            )

    def test_local_lists_reject_contamination_and_invalid_types(self):
        for config in (
            {"binList": [support([3])], "levelBinList": []},
            {"binList": [support()], "levelBinList": [support()]},
            {"binList": {}, "levelBinList": []},
            {"binList": [], "levelBinList": {}},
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


class NestedOperatorIndex(unittest.TestCase):
    def staging(self):
        legacy = support()
        legacy.update(
            deterministic="ignore", binInfo={"jsonFilePath": "soc/op/legacy.json"}
        )
        legacy["simplifiedKey"] += ["LpNormV2/d=1,p=1/0,2/0,2"]
        grades = []
        for group in ([0], [1, 2], [3]):
            grade = support(group)
            grade["binInfo"] = {
                "jsonFilePath": "soc/op/level" + "_".join(map(str, group)) + ".json"
            }
            grades.append(grade)
        return {"binList": [legacy], "levelBinList": grades}

    def test_nested_publication_splits_ignore_and_partitions_old_keys(self):
        config = self.staging()
        finalize_operator_index(config)
        self.assertNotIn("levelBinList", config)
        off, on = config["binList"]
        self.assertEqual(off["deterministic"], "false")
        self.assertEqual(on["deterministic"], "true")
        self.assertEqual(off["binInfo"], on["binInfo"])
        self.assertTrue(all("/d=0," in key for key in off["simplifiedKey"]))
        self.assertTrue(all("/d=1," in key for key in on["simplifiedKey"]))
        self.assertEqual(
            off["deterministicLevelBinInfo"],
            [{"levels": [0], "jsonFilePath": "soc/op/level0.json"}],
        )
        self.assertEqual(
            [child["levels"] for child in on["deterministicLevelBinInfo"]],
            [[1, 2], [3]],
        )
        self.assertTrue(
            all(
                "dt=" not in key
                for entry in config["binList"]
                for key in entry["simplifiedKey"]
            )
        )
        before = copy.deepcopy(config)
        finalize_operator_index(config)
        self.assertEqual(config, before)

    def test_level_zero_only_keeps_both_legacy_boolean_entries(self):
        config = self.staging()
        config["levelBinList"] = config["levelBinList"][:1]
        finalize_operator_index(config)
        off, on = config["binList"]
        self.assertEqual(off["deterministicLevelBinInfo"][0]["levels"], [0])
        self.assertNotIn("deterministicLevelBinInfo", on)
        self.assertEqual(off["binInfo"], on["binInfo"])

    def test_false_parent_rejects_positive_or_mixed_child_levels_atomically(self):
        for levels in ([1], [0, 1], [0, 0], [True], [-1]):
            config = self.staging()
            finalize_operator_index(config)
            config["binList"][0]["deterministicLevelBinInfo"][0]["levels"] = levels
            before = copy.deepcopy(config)
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                finalize_operator_index(config)
            self.assertEqual(config, before)

    def test_matching_legacy_key_is_not_enough_if_support_domain_differs(self):
        for field, value in (
            ("attrs", [{"name": "p", "value": 2}]),
            ("implMode", "high_precision"),
            ("inputs", [{"name": "different"}]),
        ):
            config = self.staging()
            config["levelBinList"][1][field] = value
            before = copy.deepcopy(config)
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "support domain"),
            ):
                finalize_operator_index(config)
            self.assertEqual(config, before)

    def test_nested_invalid_children_and_parents_are_rejected(self):
        base = self.staging()
        finalize_operator_index(base)
        variants = []
        for levels in ([], [0], [4], [True], [1, 1]):
            config = copy.deepcopy(base)
            config["binList"][1]["deterministicLevelBinInfo"][0]["levels"] = levels
            variants.append(config)
        for flag in ("false", "ignore"):
            config = copy.deepcopy(base)
            config["binList"][1]["deterministic"] = flag
            variants.append(config)
        config = copy.deepcopy(base)
        config["binList"][1]["deterministicLevelBinInfo"][1]["levels"] = [2, 3]
        variants.append(config)
        config = copy.deepcopy(base)
        del config["binList"][1]["binInfo"]
        variants.append(config)
        config = copy.deepcopy(base)
        config["binList"][1]["deterministicLevelBinInfo"][0]["jsonFilePath"] = "bad"
        variants.append(config)
        config = copy.deepcopy(base)
        config["binList"][1]["deterministicLevelBinInfo"] = []
        variants.append(config)
        for config in variants:
            with self.subTest(config=config), self.assertRaises(ValueError):
                finalize_operator_index(config)

    def test_custom_mode_anywhere_in_nested_operator_is_rejected(self):
        config = self.staging()
        finalize_operator_index(config)
        config["binList"][0]["simplifiedKeyMode"] = 2
        with self.assertRaisesRegex(ValueError, "mode 2"):
            finalize_operator_index(config)

    def test_incomplete_nested_coverage_is_kept_for_runtime_fallback(self):
        config = self.staging()
        finalize_operator_index(config)
        config["binList"][1]["deterministicLevelBinInfo"] = [
            {"levels": [3], "jsonFilePath": "soc/op/l3.json"}
        ]
        before = copy.deepcopy(config)
        finalize_operator_index(config)
        self.assertEqual(config, before)

    def test_staged_recollection_preserves_existing_nested_index(self):
        original = self.staging()
        config = copy.deepcopy(original)
        finalize_operator_index(config)
        before = copy.deepcopy(config)
        config["binList"] += original["binList"]
        config["levelBinList"] = original["levelBinList"]
        finalize_operator_index(config)
        self.assertEqual(config, before)

    def test_legacy_without_new_fields_remains_identical(self):
        config = {"binList": [support()]}
        before = copy.deepcopy(config)
        finalize_operator_index(config)
        self.assertEqual(config, before)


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
        self.assertNotIn("levelBinList", op)
        self.assertTrue(all(not is_level_entry(x) for x in op["binList"]))
        self.assertEqual(
            [
                child["levels"]
                for child in op["binList"][1]["deterministicLevelBinInfo"]
            ],
            [[1, 2], [3]],
        )
        for data, name in [(glob, "binaryList")]:
            entries = data[name]
            legacy = [x for x in entries if not is_level_entry(x)]
            grades = [x for x in entries if is_level_entry(x)]
            self.assertEqual(len(legacy), 2)
            self.assertEqual(len(grades), 3)
            self.assertEqual(entries, legacy + grades)
            self.assertNotIn("levelBinList", data)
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
        self.assertEqual(len(op["binList"]), 2)
        self.assertNotIn("levelBinList", op)
        self.assertTrue(all(not is_level_entry(x) for x in op["binList"]))
        self.assertEqual(len(op["binList"][0]["simplifiedKey"]), 1)
        self.assertEqual(len(op["binList"][1]["simplifiedKey"]), 1)
        self.assertEqual(
            op["binList"][0]["deterministicLevelBinInfo"],
            [
                {
                    "levels": [0],
                    "jsonFilePath": "ascend950/lp_norm_v2/LpNormV2_fp32_level0.json",
                }
            ],
        )
        self.assertEqual(op["binList"][0]["binInfo"], op["binList"][1]["binInfo"])
        self.assertEqual(
            [
                child["levels"]
                for child in op["binList"][1]["deterministicLevelBinInfo"]
            ],
            [[1, 2], [3]],
        )
        for entries in (glob["binaryList"],):
            self.assertEqual(len(entries), 4)
            self.assertEqual(sum(not is_level_entry(x) for x in entries), 1)
            self.assertFalse(is_level_entry(entries[0]))
            self.assertEqual(len(entries[0]["simplifiedKey"]), 2)

    def test_local_output_rejects_mismatched_companion_before_global_generation(self):
        self.levels(None)
        self.descriptor("LpNormV2_fp32", flag="ignore")
        legacy_path = self.kernels / "LpNormV2_fp32.json"
        descriptor = json.loads(legacy_path.read_text())
        descriptor["supportInfo"]["simplifiedKey"] = [
            key.replace("/0,2", "/1,2")
            for key in descriptor["supportInfo"]["simplifiedKey"]
        ]
        legacy_path.write_text(json.dumps(descriptor))
        target = self.config / "lp_norm_v2_apt.json"
        with self.assertRaisesRegex(ValueError, "companion"):
            operator_index.main(str(self.task), str(self.kernels) + "/", str(target), 0)
        self.assertFalse(target.exists())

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


class GlobalUnifiedListClosure(unittest.TestCase):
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

    def test_every_grade_key_requires_exact_legacy_companion(self):
        legacy, grade = self.entry(), self.entry([1, 2])
        legacy["simplifiedKey"] = ["LpNormV2/d=0,p=1/0,2/0,2"]
        with self.assertRaisesRegex(ValueError, "legacy companion"):
            finalize_binary_list([legacy, grade])
        legacy = self.entry()
        legacy["simplifiedKey"][1] = "LpNormV2/d=1,p=1/1,2/0,2"
        with self.assertRaisesRegex(ValueError, "legacy companion"):
            finalize_binary_list([legacy, grade])
        with self.assertRaisesRegex(ValueError, "legacy companion"):
            finalize_binary_list([grade])

    def test_core_and_platform_modes_must_match(self):
        for field, value in [
            ("coreType", 1),
            ("multiKernelType", 1),
            ("opMode", "dynamic"),
        ]:
            with self.subTest(field=field):
                legacy, grade = self.entry(), self.entry([3])
                grade[field] = value
                with self.assertRaisesRegex(ValueError, "legacy companion"):
                    finalize_binary_list([legacy, grade])

    def test_tiling_key_mix_legacy_covers_vector_children(self):
        legacy = self.entry()
        legacy.update(coreType=0, multiKernelType=1, jsonPath="legacy.json")
        grades = [self.entry([0]), self.entry([1, 2])]
        descriptions = {
            "legacy.json": {
                "binFileName": "legacy",
                "coreType": "MIX",
                "taskRation": "tilingKey",
                "kernelList": [
                    {"tilingKey": 13, "kernelType": "MIX_AIC", "taskRation": "0:1"},
                    {"tilingKey": 15, "kernelType": "MIX_AIC", "taskRation": "0:1"},
                ],
            },
        }
        for index, grade in enumerate(grades):
            grade["jsonPath"] = f"grade{index}.json"
            descriptions[grade["jsonPath"]] = {
                "coreType": "VectorCore",
                "legacyCompatibilityOutputs": ["legacy"],
                "kernelList": [{"kernelName": f"grade{index}_13"}],
            }
        self.assertEqual(
            finalize_binary_list(
                grades + [legacy], lambda entry: descriptions[entry["jsonPath"]]
            ),
            [legacy] + grades,
        )
        with self.assertRaisesRegex(ValueError, "legacy companion"):
            finalize_binary_list([legacy] + grades)

        for mutation in ("cube_ratio", "missing_key", "wrong_parent", "empty_child"):
            with self.subTest(mutation=mutation):
                changed = copy.deepcopy(descriptions)
                if mutation == "cube_ratio":
                    changed["legacy.json"]["kernelList"][0]["taskRation"] = "1:1"
                elif mutation == "missing_key":
                    changed["legacy.json"]["kernelList"].pop(0)
                elif mutation == "wrong_parent":
                    changed["grade0.json"]["legacyCompatibilityOutputs"] = ["other"]
                else:
                    changed["grade0.json"]["kernelList"] = []
                with self.assertRaisesRegex(ValueError, "legacy companion"):
                    finalize_binary_list(
                        [legacy] + grades, lambda entry: changed[entry["jsonPath"]]
                    )

    def test_mix_companion_is_directional_and_requires_dispatch_metadata(self):
        for legacy_core, legacy_multi, grade_core, grade_multi in [
            (0, None, 2, None),
            (0, 0, 2, None),
            (2, None, 0, 1),
            (0, 1, 1, None),
            (0, 1, 2, 1),
        ]:
            with self.subTest(
                legacy=(legacy_core, legacy_multi), grade=(grade_core, grade_multi)
            ):
                legacy, grade = self.entry(), self.entry([3])
                legacy.update(coreType=legacy_core)
                grade.update(coreType=grade_core)
                if legacy_multi is not None:
                    legacy["multiKernelType"] = legacy_multi
                if grade_multi is not None:
                    grade["multiKernelType"] = grade_multi
                with self.assertRaisesRegex(ValueError, "legacy companion"):
                    finalize_binary_list([legacy, grade])

    def test_mix_companion_still_requires_exact_key_and_mode(self):
        for mismatch in ("key", "mode"):
            with self.subTest(mismatch=mismatch):
                legacy, grade = self.entry(), self.entry([3])
                legacy.update(coreType=0, multiKernelType=1)
                descriptions = {
                    "legacy": {
                        "binFileName": "legacy",
                        "coreType": "MIX",
                        "taskRation": "tilingKey",
                        "kernelList": [
                            {
                                "tilingKey": 13,
                                "kernelType": "MIX_AIC",
                                "taskRation": "0:1",
                            }
                        ],
                    },
                    "grade": {
                        "coreType": "VectorCore",
                        "legacyCompatibilityOutputs": ["legacy"],
                        "kernelList": [{"kernelName": "grade_13"}],
                    },
                }

                def loader(entry):
                    return descriptions["legacy" if entry is legacy else "grade"]

                self.assertEqual(
                    finalize_binary_list([legacy, grade], loader), [legacy, grade]
                )
                if mismatch == "key":
                    legacy["simplifiedKey"] = ["LpNormV2/d=0,p=1/0,2/0,2"]
                else:
                    legacy["opMode"] = "dynamic"
                with self.assertRaisesRegex(ValueError, "legacy companion"):
                    finalize_binary_list([legacy, grade], loader)

    def test_static_grade_is_rejected(self):
        legacy, grade = self.entry(), self.entry([3])
        legacy["opMode"] = grade["opMode"] = "static"
        with self.assertRaisesRegex(ValueError, "ordinary dynamic"):
            finalize_binary_list([legacy, grade])

    def test_opaque_custom_tail_dt_is_not_a_level_declaration(self):
        legacy = self.entry()
        legacy["simplifiedKey"] = ["LpNormV2/d=1,p=1/custom,dt=3/tail"]
        self.assertFalse(is_level_entry(legacy))
        self.assertEqual(index_list_name(legacy, "binaryList"), "binaryList")
        self.assertEqual(finalize_binary_list([legacy]), [legacy])


if __name__ == "__main__":
    unittest.main()
