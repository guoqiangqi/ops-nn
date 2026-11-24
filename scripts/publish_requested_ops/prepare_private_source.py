# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Prepare dependency Host sources without publishing their execution registrations."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys


TYPED_REGISTRATIONS = {
    "OP_ADD",
    "REG_OP",
    "IMPL_OP",
    "IMPL_OP_INFERSHAPE",
    "IMPL_OP_OPTILING",
    "IMPL_OP_OPTILING_LEGACY",
    "REGISTER_TILING_TEMPLATE",
    "REGISTER_TILING_TEMPLATE_NEW",
    "REGISTER_TILING_TEMPLATE_WITH_ARCH",
    "REGISTER_TILING_TEMPLATE_WITH_SOCVERSION",
    "REGISTER_OPS_TILING_TEMPLATE",
    "REGISTER_POOL_TILING_TEMPLATE",
    "REGISTER_OPS_POOL_TILING_TEMPLATE",
    "CONV_REGISTER_TILING_TEMPLATE",
    "MM_REGISTER_TILING_TEMPLATE",
    "REGISTER_POOL_TILING_TEMPLATE_NEW",
    "REGISTER_POOL_TILING_TEMPLATE_WITH_SOCVERSION",
    "REGISTER_CUSTOM_OP",
    "REGISTER_TUNING_TILING_CLASS",
    "REGISTER_TILING_DATA_CLASS",
}
UNTYPED_REGISTRATIONS = {
    "REG_FUSION_PASS",
    "REG_DECOMPOSE_PASS",
    "REGISTER_CUSTOM_PASS",
}
REGISTRATION = re.compile(
    r"(?<![\w.>])(?P<macro>"
    + "|".join(sorted(TYPED_REGISTRATIONS | UNTYPED_REGISTRATIONS))
    + r")[ \t\r\n]*\("
)
COMMENT_OR_LITERAL = re.compile(
    r'//(?:\\\n|[^\n])*|/\*[\s\S]*?\*/|R"(?P<delimiter>[^()\s\\]{0,16})\([\s\S]*?\)(?P=delimiter)"'
    r'|"(?:\\[\s\S]|[^"\\\n])*"|(?<![0-9A-Fa-f])\'(?:\\[\s\S]|[^\'\\\n])*\''
)


DIRECTIVE = re.compile(r"(?m)^[ \t]*#[^\n]*(?:(?<=\\)\n[^\n]*)*")
DEFINE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(?:\([^)\n]*\))?[ \t]*")
REGISTRATION_NAMES = TYPED_REGISTRATIONS | UNTYPED_REGISTRATIONS
REGISTRATION_LIKE = re.compile(
    r"\b(IMPL_OP_\w+|\w*REGISTER_\w*TILING\w*TEMPLATE\w*)\s*\("
)


def blank(text):
    return re.sub(r"[^\n]", " ", text)


def mask_comments(text):
    return COMMENT_OR_LITERAL.sub(
        lambda match: blank(match[0])
        if match[0].startswith(("//", "/*"))
        else match[0],
        text,
    )


def registration_pattern(source):
    # A local #define alias is resolved to the registration it wraps. Reject
    # wrappers with embedded arguments because the invocation no longer carries
    # the original OpType in a provable position.
    names = {name: name for name in REGISTRATION_NAMES}
    masked = COMMENT_OR_LITERAL.sub(lambda match: blank(match[0]), source)
    definitions = list(DIRECTIVE.finditer(masked))
    aliases = {}
    for directive in definitions:
        declaration = DEFINE.match(directive[0])
        if declaration and declaration[1] not in REGISTRATION_NAMES:
            aliases[declaration[1]] = (
                directive[0][declaration.end() :].replace("\\\n", " ").strip()
            )
    for _ in range(len(aliases)):
        previous = len(names)
        for name, body in aliases.items():
            if name not in names and body in names:
                names[name] = names[body]
        if len(names) == previous:
            break
    for name, body in aliases.items():
        target = re.match(r"([A-Za-z_]\w*)\s*\(", body)
        if target and target[1] in names:
            raise ValueError(
                f"registration macro wrapper {name} needs explicit OpType classification"
            )
    masked = DIRECTIVE.sub(lambda match: blank(match[0]), masked)
    for candidate in REGISTRATION_LIKE.finditer(masked):
        if candidate[1] not in names:
            raise ValueError(f"unknown execution registration macro {candidate[1]}")
    if len(names) == len(REGISTRATION_NAMES):
        return REGISTRATION, names, masked
    pattern = re.compile(r"(?<![\w.>])(?P<macro>" + "|".join(sorted(names)) + r")\s*\(")
    return pattern, names, masked


def remove_registrations(source, allowed, events=None):
    pattern, names, masked = registration_pattern(source)
    uncommented = mask_comments(source)
    spans = []
    for match in pattern.finditer(masked):
        if spans and match.start() < spans[-1][1]:
            continue
        depth, end = 1, match.end()
        while depth and end < len(masked):
            depth += (masked[end] == "(") - (masked[end] == ")")
            end += 1
        if depth:
            raise ValueError(f"Unterminated {match['macro']} registration")
        macro = names[match["macro"]]
        argument = (
            uncommented[match.end() : end - 1].split(",", 1)[0].strip().strip('"')
        )
        keep = macro in TYPED_REGISTRATIONS and (
            argument in allowed
            or (
                macro == "REGISTER_TILING_DATA_CLASS"
                and re.sub(r"_\d+$", "", argument) in allowed
            )
        )
        after = end
        while True:
            chain = re.match(r"\s*\.\s*\w+(?:\s*<[^;()]*>)?\s*\(", masked[after:])
            if not chain:
                break
            depth, after = 1, after + chain.end()
            while depth and after < len(masked):
                depth += (masked[after] == "(") - (masked[after] == ")")
                after += 1
            if depth:
                raise ValueError(f"Unterminated {match['macro']} registration chain")
        semicolon = re.match(r"\s*;", masked[after:])
        if semicolon:
            after += semicolon.end()
        if macro == "REG_OP" and not re.search(
            r"\.\s*OP_END_FACTORY_REG\s*\(\s*" + re.escape(argument) + r"\s*\)",
            masked[end:after],
        ):
            raise ValueError(
                f"REG_OP({argument}) is missing a matching OP_END_FACTORY_REG"
            )
        if events is not None:
            events.append(
                {
                    "macro": macro,
                    "type": argument,
                    "line": source.count("\n", 0, match.start()) + 1,
                    "action": "keep" if keep else "remove",
                }
            )
        if not keep:
            spans.append((match.start(), after))
    for start, end in reversed(spans):
        source = (
            source[:start] + re.sub(r"[^\n]", " ", source[start:end]) + source[end:]
        )
    return source


INCLUDE = re.compile(r'(?m)^([ \t]*#[ \t]*include[ \t]*)(["<])([^">\r\n]+)[">]')


def write_source(destination, source):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.read_text(encoding="utf-8") != source:
        destination.write_text(source, encoding="utf-8")


def prepare_source(
    original,
    output,
    root,
    mirror,
    include_dirs,
    scope,
    allowed,
    categories,
    manifest=None,
):
    visited = {}
    entries = []

    def render(path, destination, source_scope):
        if path in visited:
            return visited[path]
        visited[path] = destination
        original_bytes = path.read_bytes()
        source = original_bytes.decode("utf-8").replace("\r\n", "\n")
        events = []
        if source_scope != "public":
            source = remove_registrations(
                source, allowed if source_scope != "dependency" else set(), events
            )

        def redirect(match):
            directories = (
                [path.parent, *include_dirs] if match[2] == '"' else include_dirs
            )
            for directory in directories:
                candidate = directory / match[3]
                if not candidate.is_file():
                    continue
                candidate = candidate.resolve()
                try:
                    relative = candidate.relative_to(root)
                except ValueError:
                    break
                if relative.parts[0] not in categories:
                    break
                copy = render(candidate, mirror / relative, "header")
                return f'{match[1]}"{copy.as_posix()}"'
            return match[0]

        # Match real directives only. Mask comments and literals while preserving
        # source offsets so an apparent directive in a raw string stays untouched.
        masked = COMMENT_OR_LITERAL.sub(
            lambda match: re.sub(r"[^\n]", " ", match[0]), source
        )
        includes = list(INCLUDE.finditer(source))
        for match in reversed(includes):
            if (
                masked[match.start() : match.start() + len(match[1])]
                .lstrip()
                .startswith("#")
            ):
                source = (
                    source[: match.start()] + redirect(match) + source[match.end() :]
                )
        write_source(destination, source)
        entries.append(
            {
                "source": path.as_posix(),
                "copy": destination.as_posix(),
                "scope": source_scope,
                "source_sha256": hashlib.sha256(original_bytes).hexdigest(),
                "copy_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "registration_actions": events,
            }
        )
        return destination

    render(original, output, scope)
    if manifest is not None:
        write_source(
            manifest,
            json.dumps({"schema": 1, "entries": entries}, ensure_ascii=False, indent=2)
            + "\n",
        )
    return visited.keys()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-op", action="append", default=[])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--mirror", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--category", action="append", default=[])
    parser.add_argument("--include-dir", action="append", type=Path, default=[])
    parser.add_argument(
        "--scope", choices=("public", "dependency", "common"), default="common"
    )
    args = parser.parse_args()
    try:
        if args.source.resolve() == args.output.resolve():
            raise ValueError("output must be separate from the original source")
        if args.root is None:
            output = remove_registrations(
                args.source.read_text(encoding="utf-8"), set(args.allow_op)
            )
            write_source(args.output, output)
        else:
            visited = prepare_source(
                args.source.resolve(),
                args.output.resolve(),
                args.root.resolve(),
                args.mirror.resolve(),
                args.include_dir,
                args.scope,
                set(args.allow_op),
                set(args.category),
                args.manifest,
            )
            for path in visited:
                print(path.as_posix())
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.source}: {error}\n")


if __name__ == "__main__":
    main()
