#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read archive URL/hash pairs without executing downloaded CMake code."""

import re
import shlex


def cmake_commands(content):
    content = re.sub(r"#\[(=*)\[.*?\]\1\]", "", content, flags=re.S)
    lexer = shlex.shlex(content, posix=True, punctuation_chars="()")
    lexer.whitespace_split = True
    lexer.commenters = "#"
    tokens = []
    for token in lexer:
        tokens.extend(token if token and set(token) <= {"(", ")"} else [token])
    index = 0
    while index + 1 < len(tokens):
        name = tokens[index].lower()
        if tokens[index + 1] != "(":
            index += 1
            continue
        index += 2
        depth, arguments = 1, []
        while index < len(tokens) and depth:
            token = tokens[index]
            depth += (token == "(") - (token == ")")
            if depth:
                arguments.append(token)
            index += 1
        if depth:
            raise RuntimeError("Unclosed CMake command")
        yield name, arguments


def expand_arguments(arguments, variables):
    result = []
    for value in arguments:
        match = re.fullmatch(r"\$\{(\w+)\}", value)
        if match and match[1] in variables:
            result.extend(variables[match[1]])
        else:
            value = re.sub(
                r"\$\{(\w+)\}", lambda m: ";".join(variables.get(m[1], [m[0]])), value
            )
            result.extend(value.split(";"))
    return result


def field_value(arguments, key):
    keys = [value.upper() for value in arguments]
    if key not in keys:
        return None
    index = keys.index(key) + 1
    if index >= len(arguments):
        raise RuntimeError(f"Missing value after {key}")
    return arguments[index]


def bind_archive(url, expected, archives):
    if not url or not url.startswith("https://"):
        return
    if "${" in url:
        raise RuntimeError(f"Unresolved archive URL: {url}")
    if not expected or not re.fullmatch(
        r"SHA256=[a-fA-F0-9]{64}|SHA512=[a-fA-F0-9]{128}", expected
    ):
        raise RuntimeError(f"Missing or unsupported URL_HASH/EXPECTED_HASH for {url}")
    expected = expected.lower()
    if url in archives and archives[url] != expected:
        raise RuntimeError(f"Conflicting archive hashes for {url}")
    archives[url] = expected


def extract_downloads(content):
    """Resolve literal/set-based online fallback metadata, including argument lists.

    This is not a CMake evaluator: commands and conditions are never executed.
    Metadata that cannot resolve to an explicit HTTPS URL and strong hash fails
    closed. Hashes belong to their download command, never to an entire file.
    """
    variables, archives, repositories = {}, {}, []
    for name, raw in cmake_commands(content):
        args = expand_arguments(raw, variables)
        if name == "set" and args:
            variables[args[0]] = args[1:]
        elif name in {"externalproject_add", "fetchcontent_declare"}:
            bind_archive(
                field_value(args, "URL"), field_value(args, "URL_HASH"), archives
            )
            repository = field_value(args, "GIT_REPOSITORY")
            if repository and repository.startswith("https://"):
                if "${" in repository:
                    raise RuntimeError(f"Unresolved Git repository: {repository}")
                repositories.append(repository)
        elif name == "file" and args and args[0].upper() == "DOWNLOAD":
            if len(args) < 3:
                raise RuntimeError("Incomplete file(DOWNLOAD) command")
            bind_archive(args[1], field_value(args, "EXPECTED_HASH"), archives)
    return archives, list(dict.fromkeys(repositories))
