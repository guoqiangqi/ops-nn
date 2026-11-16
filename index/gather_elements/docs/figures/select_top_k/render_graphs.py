# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""根据已核对的 L2 分支生成参数场景图；用户提供的标准模式 SVG 保持原样。"""

import argparse
from html import escape
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
WIDTH = 1320
SCALE = 1
FONT_SIZE = 23
FONT = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
NODE_WIDTH = 500
NODE_HEIGHT = 76
ROW_STEP = 112
MAIN_X = WIDTH // 2
FIRST_Y = 182
MAX_FUSED_INNER = 256
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1

SCENARIOS = [
    dict(
        name="fused",
        title="非末轴融合输入与输出",
        shape=(2, 17, 7),
        k=5,
        dim=1,
        mode="BOTH",
    ),
    dict(
        name="values",
        title="仅 values：非末轴恢复",
        shape=(2, 17, 7),
        k=5,
        dim=1,
        mode="VALUES",
    ),
    dict(
        name="indices_cast",
        title="仅 indices：转置后扩宽",
        shape=(2, 17, 7),
        k=5,
        dim=1,
        mode="INDICES",
        bounds=True,
        offset=7,
    ),
    dict(
        name="indices_int32",
        title="仅 indices：直接 INT32",
        shape=(2, 17, 7),
        k=5,
        dim=1,
        mode="INDICES",
        bounds=True,
        offset=7,
        indices="INT32",
    ),
    dict(
        name="wide_offset",
        title="双输出：大偏移保留 INT64",
        shape=(2, 17, 7),
        k=5,
        dim=1,
        mode="BOTH",
        bounds=True,
        offset=2**33,
    ),
    dict(
        name="last_bounds",
        title="末轴区间：无需轴转置",
        shape=(3, 17),
        k=5,
        dim=1,
        mode="BOTH",
        bounds=True,
    ),
    dict(
        name="singleton_padding",
        title="N=1 且 K>N：输入不转置，输出需恢复",
        shape=(2, 1, 3),
        k=4,
        dim=1,
        mode="BOTH",
    ),
    dict(
        name="empty_axis",
        title="N=0 且有输出：仍执行填充",
        shape=(2, 0, 3),
        k=4,
        dim=1,
        mode="BOTH",
    ),
    dict(
        name="empty_output",
        title="K=0 或 rows=0：没有 L0 计算",
        shape=(3, 17),
        k=0,
        dim=1,
        mode="BOTH",
    ),
]


class Canvas:
    """同步输出 SVG 和供人工检查的 PNG，保证两者使用同一节点和连线布局。"""

    def __init__(self, height, title):
        self.height = height
        self.image = Image.new("RGB", (WIDTH * SCALE, height * SCALE), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}">',
            f"<title>{escape(title)}</title>",
            "<desc>按 aclnnSelectTopK 实际 L2 分支展开的 L0 组合图；每幅图的参数见文档。</desc>",
            '<rect width="100%" height="100%" fill="white"/>',
        ]

    def text(self, x, y, text, size=FONT_SIZE):
        """居中绘制中文或英文标签，保留 SVG 的可检索文本。"""
        font = ImageFont.truetype(FONT, size * SCALE)
        box = self.draw.textbbox((0, 0), text, font=font)
        px = x * SCALE - (box[2] - box[0]) / 2
        py = y * SCALE - (box[3] - box[1]) / 2 - box[1]
        self.draw.text((px, py), text, font=font, fill="#17232f")
        self.svg.append(
            f'<text x="{x}" y="{y}" text-anchor="middle" dominant-baseline="central" '
            f'font-family="WenQuanYi Micro Hei, Noto Sans CJK SC, sans-serif" '
            f'font-size="{size}" fill="#17232f">{escape(text)}</text>'
        )

    def node(self, x, y, label, width=NODE_WIDTH, highlight=False):
        """绘制固定高度节点，并检查所有文字能放入对应框。"""
        fill = "#e7f1fc" if highlight else "white"
        left, top = x - width / 2, y - NODE_HEIGHT / 2
        self.draw.rectangle(
            (
                left * SCALE,
                top * SCALE,
                (left + width) * SCALE,
                (top + NODE_HEIGHT) * SCALE,
            ),
            fill=fill,
            outline="#374d61",
            width=2 * SCALE,
        )
        self.svg.append(
            f'<rect x="{left}" y="{top}" width="{width}" height="{NODE_HEIGHT}" '
            f'fill="{fill}" stroke="#374d61" stroke-width="2"/>'
        )
        lines = label.split("\n")
        font = ImageFont.truetype(FONT, FONT_SIZE * SCALE)
        for index, line in enumerate(lines):
            assert self.draw.textlength(line, font=font) <= (width - 16) * SCALE, label
            self.text(x, y + (index - (len(lines) - 1) / 2) * 29, line)

    def edge(self, points):
        """绘制正交连线及终点箭头，连接节点边缘而非穿过标签。"""
        self.draw.line(
            [(x * SCALE, y * SCALE) for x, y in points], fill="#374d61", width=2 * SCALE
        )
        self.svg.append(
            '<polyline points="'
            + " ".join(f"{x},{y}" for x, y in points)
            + '" fill="none" stroke="#374d61" stroke-width="2"/>'
        )
        x, y = points[-1]
        px, py = points[-2]
        angle = math.atan2(y - py, x - px)
        arrow = [(x, y)] + [
            (
                x - 11 * math.cos(angle) + side * 5 * math.sin(angle),
                y - 11 * math.sin(angle) - side * 5 * math.cos(angle),
            )
            for side in (-1, 1)
        ]
        self.draw.polygon([(a * SCALE, b * SCALE) for a, b in arrow], fill="#374d61")
        self.svg.append(
            '<polygon points="'
            + " ".join(f"{a},{b}" for a, b in arrow)
            + '" fill="#374d61"/>'
        )

    def chain(self, x, start, labels, width=NODE_WIDTH):
        """绘制一条顺序调用链，返回末节点中心位置。"""
        for index, label in enumerate(labels):
            y = start + index * ROW_STEP
            if index:
                self.edge(
                    [(x, y - ROW_STEP + NODE_HEIGHT / 2), (x, y - NODE_HEIGHT / 2)]
                )
            self.node(x, y, label, width, label.startswith("l0op::SelectTopK"))
        return start + (len(labels) - 1) * ROW_STEP

    def save(self, name, preview):
        """提交可缩放 SVG；PNG 仅按需写入独立预览目录。"""
        (ROOT / f"topk_l0_{name}.svg").write_text(
            "\n".join(self.svg + ["</svg>"]) + "\n"
        )
        if preview:
            preview.mkdir(parents=True, exist_ok=True)
            self.image.save(preview / f"topk_l0_{name}.png")


def render(scene, preview):
    """依据 F/Tin/Tout/W 条件展开一组具体入参，框表示 L0 调用而非必然启动的 kernel。"""
    shape, k, dim, mode = scene["shape"], scene["k"], scene["dim"], scene["mode"]
    axis, inner, outer = shape[dim], math.prod(shape[dim + 1 :]), math.prod(shape[:dim])
    offset, bounds = scene.get("offset", 0), scene.get("bounds", False)
    indices = scene.get("indices", "INT64")
    fused = (
        mode == "BOTH"
        and not bounds
        and offset == 0
        and 1 < inner <= MAX_FUSED_INNER
        and 1 < k <= axis
    )
    transpose_in = inner > 1 and axis > 1 and not (fused and axis > 1)
    transpose_out = not fused and inner > 1 and k > 1
    widen = (
        transpose_out
        and mode != "VALUES"
        and indices == "INT64"
        and INT32_MIN <= offset <= INT32_MAX - max(0, axis - 1)
    )
    empty = outer * inner == 0 or k == 0
    before = ["self"]
    if empty:
        before += [
            "参数 / 产品校验",
            "CREATE_EXECUTOR",
            "workspaceSize = 0\n返回空执行器",
        ]
    elif axis == 0:
        before += [
            "executor::CreateView\n[rows, 0, 1]（非 L0）",
            "l0op::ReFormat\nND 空视图",
        ]
    else:
        before += ["l0op::Contiguous"]
        if transpose_in:
            before += [
                "l0op::Reshape\n[outer, N, inner]",
                "l0op::Transpose\nperm = [0, 2, 1]",
            ]
        before += [
            "l0op::Reshape\n" + ("[outer, N, inner]" if fused else "[rows, N, 1]")
        ]
    if not empty:
        before += [
            f"l0op::SelectTopK\n{mode} / 内部索引 {'INT32' if widen else indices}"
        ]
    branches = []
    if not empty:
        for output in ("values", "indices"):
            if (output == "values" and mode == "INDICES") or (
                output == "indices" and mode == "VALUES"
            ):
                continue
            chain = []
            if transpose_out:
                chain += [
                    "l0op::Reshape\n[outer, inner, K]",
                    "l0op::Transpose\nperm = [0, 2, 1]",
                ]
            chain += ["l0op::Reshape\n恢复原轴输出形状"]
            if output == "indices" and widen:
                chain += ["l0op::Cast\nINT32 → INT64"]
            chain += ["l0op::ViewCopy", output + "Out"]
            branches.append(chain)
    topk_y = FIRST_Y + (len(before) - 1) * ROW_STEP
    height = topk_y + (max(map(len, branches), default=0) + 1) * ROW_STEP + 90
    canvas = Canvas(height, "aclnnSelectTopK · " + scene["title"])
    canvas.text(MAIN_X, 42, scene["title"], size=30)
    canvas.text(
        MAIN_X, 88, f"shape={list(shape)}  dim={dim}  K={k}  mode={mode}", size=22
    )
    canvas.text(
        MAIN_X,
        120,
        f"indices={indices}  offset={offset}  begin/end={'非空' if bounds else 'nullptr'}",
        size=22,
    )
    canvas.chain(MAIN_X, FIRST_Y, before, width=590)
    if bounds and not empty:
        for side_x, name, target_x in (
            (170, "beginOptional", MAIN_X - 295),
            (1150, "endOptional", MAIN_X + 295),
        ):
            canvas.chain(
                side_x, topk_y - 2 * ROW_STEP, [name, "l0op::Contiguous"], width=300
            )
            canvas.edge(
                [
                    (side_x, topk_y - ROW_STEP + NODE_HEIGHT / 2),
                    (side_x, topk_y),
                    (target_x, topk_y),
                ]
            )
    for index, chain in enumerate(branches):
        x = MAIN_X if len(branches) == 1 else (330 if index == 0 else 990)
        start_y = topk_y + ROW_STEP
        midway = topk_y + ROW_STEP / 2
        canvas.edge(
            [
                (MAIN_X, topk_y + NODE_HEIGHT / 2),
                (MAIN_X, midway),
                (x, midway),
                (x, start_y - NODE_HEIGHT / 2),
            ]
        )
        canvas.chain(x, start_y, chain)
    canvas.text(
        MAIN_X, height - 70, "框表示 L0 组合调用；视图操作不一定启动设备计算。", size=22
    )
    canvas.text(
        MAIN_X,
        height - 34,
        "SelectTopK 内部 tiling 分支不展开为独立 L0 算子。",
        size=22,
    )
    canvas.save(scene["name"], preview)


def main():
    """生成全部附加场景，不改写 topk_l0_standard.svg。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    for scene in SCENARIOS:
        render(scene, args.preview_dir)


if __name__ == "__main__":
    main()
