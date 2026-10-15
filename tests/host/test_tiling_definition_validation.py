# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The replay parser must accept actual wrapped macro calls already in NN headers."""

import importlib.util
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "text,message",
    [
        ("TILING_DATA_FIELD_DEF(uint32_t, n)", "Field outside"),
        ("END_TILING_DATA_DEF", "END without"),
        (
            "BEGIN_TILING_DATA_DEF(Broken)\nTILING_DATA_FIELD_DEF(uint8_t, n)",
            "Unterminated",
        ),
    ],
)
def test_invalid_definition_does_not_replace_existing_output(
    tmp_path, monkeypatch, text, message
):
    root = Path(__file__).resolve().parents[2]
    source = root / "scripts/util/tiling_data_def_build.py"
    monkeypatch.syspath_prepend(str(source.parent))
    spec = importlib.util.spec_from_file_location("actual_tiling_generator", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    header = tmp_path / "broken.h"
    header.write_text(text, encoding="utf-8")
    output = tmp_path / "generated.h"
    output.write_text("previous valid output", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        module.gen_tiling(str(header), str(output))
    assert output.read_text(encoding="utf-8") == "previous valid output"


@pytest.fixture
def generator(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    source = root / "scripts/util/tiling_data_def_build.py"
    monkeypatch.syspath_prepend(str(source.parent))
    spec = importlib.util.spec_from_file_location("actual_tiling_generator", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "diagnostic",
    [
        'constexpr auto message = "TILING_DATA_FIELD_DEF";',
        'constexpr auto message = "/* TILING_DATA_FIELD_DEF(";',
        r'constexpr auto message = "// END_TILING_DATA_DEF\n";',
        r'constexpr auto message = "quoted \"TILING_DATA_FIELD_DEF\"";',
        'constexpr auto message = R"tag(END_TILING_DATA_DEF\n"/* TILING_DATA_FIELD_DEF)tag";',
        'constexpr auto message = u8R"custom(TILING_DATA_FIELD_DEF(\n//)custom";',
        "constexpr auto character = 'TILING_DATA_FIELD_DEF';",
        "constexpr auto message = u\"BEGIN_TILING_DATA_DEF\"; constexpr auto end = L')';",
        'constexpr auto message = """TILING_DATA_FIELD_DEF";',
        "constexpr auto number = 1'024;",
        "// continued diagnostic \\\nTILING_DATA_FIELD_DEF\n",
        "/* TILING_DATA_FIELD_DEF */ // END_TILING_DATA_DEF\n",
    ],
)
def test_diagnostic_literals_do_not_form_macros(tmp_path, generator, diagnostic):
    header = tmp_path / "valid.h"
    header.write_text(
        diagnostic
        + "\nBEGIN_TILING_DATA_DEF(Actual)\n"
        + "TILING_DATA_FIELD_DEF(uint32_t, value)\nEND_TILING_DATA_DEF\n",
        encoding="utf-8",
    )
    output = tmp_path / "generated.h"
    generator.gen_tiling(str(header), str(output))
    result = output.read_text(encoding="utf-8")
    assert result.count("struct Actual {") == 1
    assert "uint32_t value = 0;" in result
    assert "InitActual" in result


def test_literal_delimiters_inside_macro_arguments_are_preserved(tmp_path, generator):
    header = tmp_path / "literal_size.h"
    header.write_text(
        "BEGIN_TILING_DATA_DEF(Actual)\n"
        'TILING_DATA_FIELD_DEF_ARR(uint8_t, sizeof("), /* TILING_DATA_FIELD_DEF"), data)\n'
        'TILING_DATA_FIELD_DEF_ARR(uint8_t, sizeof(R"tag(), END_TILING_DATA_DEF)tag"), raw)\n'
        "END_TILING_DATA_DEF\n",
        encoding="utf-8",
    )
    output = tmp_path / "generated.h"
    generator.gen_tiling(str(header), str(output))
    result = output.read_text(encoding="utf-8")
    assert 'data[sizeof("), /* TILING_DATA_FIELD_DEF")] = {};' in result
    assert 'raw[sizeof(R"tag(), END_TILING_DATA_DEF)tag")] = {};' in result


@pytest.mark.parametrize(
    "text,message",
    [
        ('"TILING_DATA_FIELD_DEF"\nTILING_DATA_FIELD_DEF', "Missing arguments"),
        (
            'R"tag(TILING_DATA_FIELD_DEF)tag"\nBEGIN_TILING_DATA_DEF(Broken',
            "Unclosed arguments",
        ),
        (
            '"BEGIN_TILING_DATA_DEF"\nBEGIN_TILING_DATA_DEF(Outer)\nBEGIN_TILING_DATA_DEF(Inner)',
            "Nested",
        ),
    ],
)
def test_real_macros_after_diagnostics_preserve_existing_output(
    tmp_path, generator, text, message
):
    header = tmp_path / "broken.h"
    header.write_text(text, encoding="utf-8")
    output = tmp_path / "generated.h"
    output.write_text("previous valid output", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        generator.gen_tiling(str(header), str(output))
    assert output.read_text(encoding="utf-8") == "previous valid output"


@pytest.mark.parametrize(
    "directive",
    [
        "#define OPTIONAL_TILING_FIELD(name) TILING_DATA_FIELD_DEF(uint32_t, name)",
        "/* leading comment */ #define OPTIONAL TILING_DATA_FIELD_DEF(uint32_t, unused)",
        "/* leading\ncomment */\t#define OPTIONAL END_TILING_DATA_DEF",
        "\t#define OPTIONAL(name) \\\nTILING_DATA_FIELD_DEF(uint32_t, name)",
        "#define OPTIONAL(name) \\\r\nTILING_DATA_FIELD_DEF(uint32_t, name)\r\n",
        "#define OPTIONAL(name) \\\nTILING_DATA_FIELD_DEF(uint32_t, name) \\\nEND_TILING_DATA_DEF",
        "#define OPTIONAL 1 /* multiline\ncomment */ TILING_DATA_FIELD_DEF(uint32_t, unused)",
        '#define OPTIONAL R"tag(multiline\ntext)tag" TILING_DATA_FIELD_DEF(uint32_t, unused)',
        '#define OPTIONAL "continued\\\ntext" TILING_DATA_FIELD_DEF(uint32_t, unused)',
        "#define OPTIONAL 1 // continued comment \\\nTILING_DATA_FIELD_DEF(uint32_t, unused)",
        "#if defined(TILING_DATA_FIELD_DEF)\n#endif",
        "#define OPTIONAL BEGIN_TILING_DATA_DEF(Unexpanded) END_TILING_DATA_DEF",
    ],
)
def test_unexpanded_preprocessing_text_does_not_form_macros(
    tmp_path, generator, directive
):
    header = tmp_path / "preprocessing.h"
    header.write_text(
        "BEGIN_TILING_DATA_DEF(Actual)\n"
        "TILING_DATA_FIELD_DEF(uint32_t, value)\nEND_TILING_DATA_DEF\n"
        + directive
        + "\nBEGIN_TILING_DATA_DEF(Following)\n"
        "TILING_DATA_FIELD_DEF(uint8_t, tail)\nEND_TILING_DATA_DEF\n",
        encoding="utf-8",
    )
    output = tmp_path / "generated.h"
    generator.gen_tiling(str(header), str(output))
    result = output.read_text(encoding="utf-8")
    assert result.count("struct ") == 2
    assert "struct Actual {\n    uint32_t value = 0;" in result
    assert "struct Following {\n    uint8_t tail = 0;" in result
    assert "InitActual" in result
    assert "InitFollowing" in result
    assert "unused" not in result
    assert "Unexpanded" not in result


@pytest.mark.parametrize(
    "prefix",
    [
        "#define OPTIONAL TILING_DATA_FIELD_DEF(uint32_t, unused)\n",
        "#define OPTIONAL \\\nTILING_DATA_FIELD_DEF(uint32_t, unused)\n",
        "#define OPTIONAL \\\r\nTILING_DATA_FIELD_DEF(uint32_t, unused)\r\n",
        'constexpr auto message = R"tag(\n#define OPTIONAL anything\n)tag";\n',
    ],
)
def test_real_field_after_preprocessing_still_rejects_output(
    tmp_path, generator, prefix
):
    header = tmp_path / "broken.h"
    header.write_text(
        prefix + "TILING_DATA_FIELD_DEF(uint32_t, orphan)\n", encoding="utf-8"
    )
    output = tmp_path / "generated.h"
    output.write_text("previous valid output", encoding="utf-8")
    with pytest.raises(ValueError, match="Field outside"):
        generator.gen_tiling(str(header), str(output))
    assert output.read_text(encoding="utf-8") == "previous valid output"
